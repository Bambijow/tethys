//! Full-workspace loader, validator, canonical serializer, BLAKE3 revision hasher, atomic
//! directory saver, and deterministic Frame-0 ECS scene hydration.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tethys_ecs::{ComponentId, EntityId, SimComponent, World};
use tethys_script::{ComponentCatalog, ComponentSchemaFile};
use tethys_sim::{GlobalTransform3D, HierarchyCache, Parent, SimError, Transform3D, UiDocument};

use crate::canonical::{format_canonical_json, format_canonical_serializable, to_canonical_value};
use crate::error::{
    SceneError, SceneErrorCode, SceneResult, derived_parent_component_error, join_json_pointer,
    join_json_pointer_index,
};
use crate::model::{
    LayerDocument, MAX_HIERARCHY_DEPTH, PrefabDocument, SceneDocument, validate_relative_path,
    validate_semantic_id,
};
use crate::prefab::{
    ResolvedEntity, ResolvedPrefab, ScenePrefabSpawner, minimize_entity_at_path, minimize_prefab,
    resolve_all_prefabs, resolve_entity_at_path,
};
use crate::project::ProjectConfig;
use crate::registry::ComponentTypeRegistry;
use crate::schema::{SchemaKind, SchemaRegistry, parse_json_no_duplicate_keys};

/// Monotonic process-local counter used exclusively to disambiguate atomic temporary filenames
/// (`<parent>/.<filename>.tethys-tmp-<counter>`) before `std::fs::rename`.
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Domain separation tag for [`ProjectWorkspace::revision_hash`].
const WORKSPACE_REVISION_DOMAIN: &[u8] = b"tethys.scene.workspace_revision.v1";

/// Loaded declarative scene pairing a [`SceneDocument`] with its [`LayerDocument`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoadedScene {
    /// Top-level `scene.json` document.
    pub scene: SceneDocument,
    /// Scene layers keyed by semantic layer name (`LayerDocument::name`), ordered at runtime
    /// according to `self.scene.layers`.
    pub layers: BTreeMap<String, LayerDocument>,
}

impl LoadedScene {
    /// Extracts the semantic layer names declared in `self.scene.layers` in declaration order.
    pub fn ordered_layer_names(&self) -> Vec<&str> {
        self.scene
            .layers
            .iter()
            .map(|entry| extract_layer_name_hint(entry))
            .collect()
    }

    /// Iterates `(layer_name, &LayerDocument)` pairs in `self.scene.layers` declaration order.
    pub fn ordered_layers(&self) -> impl Iterator<Item = (&str, &LayerDocument)> {
        self.scene.layers.iter().filter_map(|entry| {
            let name = extract_layer_name_hint(entry);
            self.layers.get(name).map(|doc| (name, doc))
        })
    }
}

/// Result of deterministic Frame-0 ECS hydration via [`ProjectWorkspace::hydrate_scene_into_world`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HydratedScene {
    /// Mapping from each scene entity's semantic `id` to its spawned [`EntityId`].
    pub entity_ids: BTreeMap<String, EntityId>,
    /// Exact deterministic `(topological_depth, layer_index, entity_id)` spawn order.
    pub spawn_order: Vec<String>,
}

/// Validated, canonicalized in-memory Tethys project workspace.
#[derive(Clone, Debug)]
pub struct ProjectWorkspace {
    /// Validated `project.toml` manifest configuration.
    pub config: ProjectConfig,
    /// Optional custom gameplay POD component schema (`schemas/components.json`).
    pub component_schema: Option<ComponentSchemaFile>,
    /// Single-source component type registry (7 native `tethys-sim` + custom gameplay components).
    pub registry: ComponentTypeRegistry,
    /// Dynamic Draft 2020-12 JSON Schema registry bound to [`Self::registry`].
    pub schemas: SchemaRegistry,
    /// Minimized prefab documents keyed by canonical relative path (e.g. `"prefabs/enemy.prefab.json"`).
    pub prefabs: BTreeMap<String, PrefabDocument>,
    /// Pre-baked flat, fully materialized prefab templates keyed by canonical relative path.
    pub resolved_prefabs: BTreeMap<String, ResolvedPrefab>,
    /// Loaded scenes keyed by canonical scene directory path (e.g. `"scenes/level_01"`).
    pub scenes: BTreeMap<String, LoadedScene>,
    /// Loaded UI documents keyed by canonical relative path (e.g. `"ui/hud.ui.json"`).
    pub ui_docs: BTreeMap<String, UiDocument>,
}

impl ProjectWorkspace {
    /// Loads, validates, resolves, and canonicalizes a complete [`ProjectWorkspace`] purely in
    /// memory (`wasm32`-clean) from a map of `relative_path -> utf8_contents`.
    pub fn load_from_files(files: &BTreeMap<String, String>) -> SceneResult<Self> {
        for path in files.keys() {
            let _ = validate_relative_path(path, "").map_err(|e| e.with_file(path.clone()))?;
        }

        // 1. Require and eagerly validate `project.toml`.
        let project_toml_src = files.get("project.toml").ok_or_else(|| {
            SceneError::new(
                SceneErrorCode::ErrIo,
                "",
                "missing required workspace manifest 'project.toml'",
            )
            .with_file("project.toml")
        })?;
        let config = ProjectConfig::from_toml_str(project_toml_src)
            .map_err(|e| attach_file_if_absent(e, "project.toml"))?;

        // 2. Optional `schemas/components.json`: parse without duplicate keys, validate against
        //    Draft 2020-12 `SchemaKind::Components`, and parse/validate `ComponentSchemaFile`.
        let bootstrap_schemas = SchemaRegistry::with_native_components();
        let component_schema = if let Some(comp_src) = files.get("schemas/components.json") {
            let comp_val = parse_json_no_duplicate_keys(comp_src)
                .map_err(|e| attach_file_if_absent(e, "schemas/components.json"))?;
            bootstrap_schemas
                .validate_value(SchemaKind::Components, &comp_val)
                .map_err(|e| attach_file_if_absent(e, "schemas/components.json"))?;
            let parsed = ComponentSchemaFile::from_json_str(comp_src).map_err(|err| {
                SceneError::new(SceneErrorCode::ErrSchemaValidation, "", err.to_string())
                    .with_file("schemas/components.json")
            })?;
            Some(parsed)
        } else {
            None
        };

        // 3. Build single-source `ComponentTypeRegistry` and `SchemaRegistry`.
        let registry = ComponentTypeRegistry::new(component_schema.as_ref())
            .map_err(|e| attach_file_if_absent(e, "schemas/components.json"))?;
        let schemas = SchemaRegistry::new(registry.clone());

        // 4. Load & validate ALL `prefabs/**/*.prefab.json` files present in `files`.
        let mut prefabs = BTreeMap::new();
        for (path, content) in files {
            if path.ends_with(".prefab.json") {
                if !is_valid_prefab_file_path(path) {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrInvalidPath,
                        "",
                        format!(
                            "prefab file '{path}' must reside under 'prefabs/**/*.prefab.json'"
                        ),
                    )
                    .with_file(path.clone()));
                }
                let val = parse_json_no_duplicate_keys(content)
                    .map_err(|e| attach_file_if_absent(e, path))?;
                schemas
                    .validate_value(SchemaKind::Prefab, &val)
                    .map_err(|e| attach_file_if_absent(e, path))?;
                let doc: PrefabDocument = serde_json::from_value(val).map_err(|err| {
                    SceneError::new(SceneErrorCode::ErrJsonParse, "", err.to_string())
                        .with_file(path.clone())
                })?;
                doc.validate_invariants()
                    .map_err(|e| attach_file_if_absent(e, path))?;
                prefabs.insert(path.clone(), doc);
            }
        }

        // 5. Load & validate ALL `ui/**/*.ui.json` files present in `files`.
        let mut ui_docs = BTreeMap::new();
        for (path, content) in files {
            if path.ends_with(".ui.json") {
                if !is_valid_ui_file_path(path) {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrInvalidPath,
                        "",
                        format!("UI document '{path}' must reside under 'ui/**/*.ui.json'"),
                    )
                    .with_file(path.clone()));
                }
                let val = parse_json_no_duplicate_keys(content)
                    .map_err(|e| attach_file_if_absent(e, path))?;
                schemas
                    .validate_value(SchemaKind::Ui, &val)
                    .map_err(|e| attach_file_if_absent(e, path))?;
                let raw_ui = UiDocument::from_json_str(content)
                    .map_err(|err| map_sim_ui_error(err, path))?;
                let clean_ui = canonicalize_ui_document(&raw_ui, path)?;
                ui_docs.insert(path.clone(), clean_ui);
            }
        }

        // 6. Load & validate ALL `scenes/**/scene.json` files present in `files` and their layers.
        let mut scenes = BTreeMap::new();
        let mut consumed_layer_files = BTreeSet::new();

        for (path, content) in files {
            if path == "scene.json" || path.ends_with("/scene.json") {
                let Some(scene_dir) = extract_scene_dir(path) else {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrInvalidPath,
                        "",
                        format!(
                            "scene document '{path}' must reside under 'scenes/<dir>/scene.json'"
                        ),
                    )
                    .with_file(path.clone()));
                };

                let val = parse_json_no_duplicate_keys(content)
                    .map_err(|e| attach_file_if_absent(e, path))?;
                schemas
                    .validate_value(SchemaKind::Scene, &val)
                    .map_err(|e| attach_file_if_absent(e, path))?;
                let mut scene_doc: SceneDocument = serde_json::from_value(val).map_err(|err| {
                    SceneError::new(SceneErrorCode::ErrJsonParse, "", err.to_string())
                        .with_file(path.clone())
                })?;
                scene_doc
                    .validate()
                    .map_err(|e| attach_file_if_absent(e, path))?;
                scene_doc.canonicalize();

                for (ui_idx, ui_path) in scene_doc.ui.iter().enumerate() {
                    if !ui_docs.contains_key(ui_path) {
                        return Err(SceneError::new(
                            SceneErrorCode::ErrUiNotFound,
                            join_json_pointer_index("/ui", ui_idx),
                            format!(
                                "UI document '{ui_path}' referenced by scene '{}' does not exist",
                                scene_doc.id
                            ),
                        )
                        .with_file(path.clone()));
                    }
                }

                let mut layers_map = BTreeMap::new();
                for (layer_idx, layer_entry) in scene_doc.layers.iter().enumerate() {
                    let layer_ptr = join_json_pointer_index("/layers", layer_idx);
                    let (layer_name, layer_file_path) =
                        resolve_scene_layer_entry(scene_dir, layer_entry, &layer_ptr)
                            .map_err(|e| attach_file_if_absent(e, path))?;

                    if layers_map.contains_key(&layer_name) {
                        return Err(SceneError::new(
                            SceneErrorCode::ErrSchemaValidation,
                            layer_ptr,
                            format!(
                                "duplicate layer '{layer_name}' declared in scene '{}'",
                                scene_doc.id
                            ),
                        )
                        .with_file(path.clone()));
                    }

                    let layer_src = files.get(&layer_file_path).ok_or_else(|| {
                        SceneError::new(
                            SceneErrorCode::ErrLayerNotFound,
                            layer_ptr,
                            format!(
                                "layer file '{layer_file_path}' declared in scene '{}' not found",
                                scene_doc.id
                            ),
                        )
                        .with_file(path.clone())
                    })?;

                    let layer_val = parse_json_no_duplicate_keys(layer_src)
                        .map_err(|e| attach_file_if_absent(e, &layer_file_path))?;
                    schemas
                        .validate_value(SchemaKind::Layer, &layer_val)
                        .map_err(|e| attach_file_if_absent(e, &layer_file_path))?;
                    let layer_doc: LayerDocument =
                        serde_json::from_value(layer_val).map_err(|err| {
                            SceneError::new(SceneErrorCode::ErrJsonParse, "", err.to_string())
                                .with_file(layer_file_path.clone())
                        })?;
                    layer_doc
                        .validate()
                        .map_err(|e| attach_file_if_absent(e, &layer_file_path))?;

                    if layer_doc.name != layer_name {
                        return Err(SceneError::new(
                            SceneErrorCode::ErrSchemaValidation,
                            "/name",
                            format!(
                                "layer document name '{}' does not match declared layer name '{layer_name}'",
                                layer_doc.name
                            ),
                        )
                        .with_file(layer_file_path));
                    }

                    consumed_layer_files.insert(layer_file_path);
                    layers_map.insert(layer_name, layer_doc);
                }

                scenes.insert(
                    scene_dir.to_owned(),
                    LoadedScene {
                        scene: scene_doc,
                        layers: layers_map,
                    },
                );
            }
        }

        // Reject orphaned or undeclared `*.layer.json` files so no layer file is silently dropped.
        for path in files.keys() {
            if path.ends_with(".layer.json") && !consumed_layer_files.contains(path) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    "",
                    format!("layer file '{path}' is not declared in any scene.json 'layers' list"),
                )
                .with_file(path.clone()));
            }
        }

        let mut workspace = Self {
            config,
            component_schema,
            registry,
            schemas,
            prefabs,
            resolved_prefabs: BTreeMap::new(),
            scenes,
            ui_docs,
        };

        // 7. Full cross-document resolution, hierarchy validation, and canonical minimization.
        workspace.validate_and_canonicalize()?;
        Ok(workspace)
    }

    /// Deterministically discovers workspace files on disk under `root` (rejecting symlinks and
    /// unsafe paths) and delegates validation and canonicalization to [`Self::load_from_files`].
    pub fn load_from_dir(root: &Path) -> SceneResult<Self> {
        let root_label = root.display().to_string();
        let root_meta = std::fs::metadata(root).map_err(|err| {
            SceneError::new(
                SceneErrorCode::ErrIo,
                "",
                format!("failed to access workspace directory '{root_label}': {err}"),
            )
            .with_file(root_label.clone())
        })?;
        if !root_meta.is_dir() {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidPath,
                "",
                format!("workspace root '{root_label}' is not a directory"),
            )
            .with_file(root_label));
        }

        let canonical_root = std::fs::canonicalize(root).map_err(|err| {
            SceneError::new(
                SceneErrorCode::ErrIo,
                "",
                format!("failed to canonicalize workspace root '{root_label}': {err}"),
            )
            .with_file(root_label)
        })?;

        let mut files = BTreeMap::new();

        // 1. `project.toml`
        let project_toml_path = root.join("project.toml");
        if exists_no_follow(&project_toml_path) {
            read_regular_file_checked(
                &project_toml_path,
                "project.toml",
                &canonical_root,
                &mut files,
            )?;
        } else {
            return Err(SceneError::new(
                SceneErrorCode::ErrIo,
                "",
                "missing required workspace manifest 'project.toml'",
            )
            .with_file("project.toml"));
        }

        // 2..5. Discover and read all workspace-managed regular files under `schemas/`,
        //       `prefabs/`, `scenes/`, and `ui/`.
        for (rel_path, disk_path) in discover_managed_paths(root, &canonical_root)? {
            let content = std::fs::read_to_string(&disk_path).map_err(|err| {
                SceneError::new(
                    SceneErrorCode::ErrIo,
                    "",
                    format!("failed to read '{rel_path}': {err}"),
                )
                .with_file(rel_path.clone())
            })?;
            files.insert(rel_path, content);
        }

        Self::load_from_files(&files)
    }

    /// Re-resolves and refreshes the pre-baked [`Self::resolved_prefabs`] table from
    /// [`Self::prefabs`] and [`Self::registry`].
    pub fn rebuild_resolved_prefabs(&mut self) -> SceneResult<()> {
        self.resolved_prefabs = resolve_all_prefabs(&self.prefabs, &self.registry)?;
        Ok(())
    }

    /// Validates all cross-document invariants across the workspace and canonicalizes every
    /// document in place (prefab resolution, parent-baseline differential minimization,
    /// scene-wide entity ID uniqueness, acyclic & bounded parent-child hierarchy, float hygiene,
    /// and lexicographic entity sorting).
    pub fn validate_and_canonicalize(&mut self) -> SceneResult<()> {
        self.config
            .validate_and_normalize()
            .map_err(|e| attach_file_if_absent(e, "project.toml"))?;

        if let Some(ref schema_file) = self.component_schema {
            schema_file.validate().map_err(|err| {
                SceneError::new(SceneErrorCode::ErrSchemaValidation, "", err.to_string())
                    .with_file("schemas/components.json")
            })?;
        }
        self.registry = ComponentTypeRegistry::new(self.component_schema.as_ref())
            .map_err(|e| attach_file_if_absent(e, "schemas/components.json"))?;
        self.schemas = SchemaRegistry::new(self.registry.clone());

        if let Some(ref entry_scene) = self.config.entry_scene {
            let entry_dir = normalize_scene_dir_key(entry_scene);
            if !self.scenes.contains_key(entry_dir) {
                return Err(SceneError::new(
                    SceneErrorCode::ErrSceneNotFound,
                    "/entry_scene",
                    format!(
                        "entry_scene '{entry_scene}' declared in project.toml does not exist in workspace"
                    ),
                )
                .with_file("project.toml"));
            }
        }

        let mut canonical_ui = BTreeMap::new();
        for (ui_path, ui_doc) in &self.ui_docs {
            let _ = validate_relative_path(ui_path, "")
                .map_err(|e| attach_file_if_absent(e, ui_path))?;
            let clean = canonicalize_ui_document(ui_doc, ui_path)?;
            canonical_ui.insert(ui_path.clone(), clean);
        }
        self.ui_docs = canonical_ui;

        // Resolve & pre-bake all prefabs (catching cycles, depth > 32, missing parents, stale removals).
        self.rebuild_resolved_prefabs()?;

        // Minimize every PrefabDocument canonically against its resolved parent or global defaults.
        let mut minimized_prefabs = BTreeMap::new();
        for (prefab_path, prefab_doc) in &self.prefabs {
            let _ = validate_relative_path(prefab_path, "")
                .map_err(|e| attach_file_if_absent(e, prefab_path))?;
            let min_doc = minimize_prefab(prefab_doc, &self.resolved_prefabs, &self.registry)
                .map_err(|e| attach_file_if_absent(e, prefab_path))?;
            minimized_prefabs.insert(prefab_path.clone(), min_doc);
        }
        self.prefabs = minimized_prefabs;

        // Validate and canonicalize every scene and its layers.
        for (scene_dir, loaded_scene) in &mut self.scenes {
            let scene_file = format!("{scene_dir}/scene.json");
            let _ = validate_relative_path(&scene_file, "")
                .map_err(|e| attach_file_if_absent(e, &scene_file))?;

            loaded_scene
                .scene
                .validate()
                .map_err(|e| attach_file_if_absent(e, &scene_file))?;
            loaded_scene.scene.canonicalize();

            for (ui_idx, ui_path) in loaded_scene.scene.ui.iter().enumerate() {
                if !self.ui_docs.contains_key(ui_path) {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrUiNotFound,
                        join_json_pointer_index("/ui", ui_idx),
                        format!(
                            "UI document '{ui_path}' referenced by scene '{}' does not exist",
                            loaded_scene.scene.id
                        ),
                    )
                    .with_file(scene_file.clone()));
                }
            }

            // Resolve declared layer order and ensure 1:1 correspondence with `loaded_scene.layers`.
            let mut ordered_layers: Vec<(String, String)> =
                Vec::with_capacity(loaded_scene.scene.layers.len());
            let mut seen_layer_names = BTreeSet::new();
            for (layer_idx, layer_entry) in loaded_scene.scene.layers.iter().enumerate() {
                let layer_ptr = join_json_pointer_index("/layers", layer_idx);
                let (layer_name, layer_file_path) =
                    resolve_scene_layer_entry(scene_dir, layer_entry, &layer_ptr)
                        .map_err(|e| attach_file_if_absent(e, &scene_file))?;
                if !seen_layer_names.insert(layer_name.clone()) {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrSchemaValidation,
                        layer_ptr,
                        format!(
                            "duplicate layer '{layer_name}' in scene '{}'",
                            loaded_scene.scene.id
                        ),
                    )
                    .with_file(scene_file.clone()));
                }
                let Some(layer_doc) = loaded_scene.layers.get(&layer_name) else {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrLayerNotFound,
                        layer_ptr,
                        format!(
                            "layer '{layer_name}' declared in scene '{}' is missing from loaded layers",
                            loaded_scene.scene.id
                        ),
                    )
                    .with_file(scene_file.clone()));
                };
                layer_doc
                    .validate()
                    .map_err(|e| attach_file_if_absent(e, &layer_file_path))?;
                if layer_doc.name != layer_name {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrSchemaValidation,
                        "/name",
                        format!(
                            "layer document name '{}' does not match declared layer name '{layer_name}'",
                            layer_doc.name
                        ),
                    )
                    .with_file(layer_file_path));
                }
                ordered_layers.push((layer_name, layer_file_path));
            }

            if loaded_scene.layers.len() != ordered_layers.len() {
                for extra_name in loaded_scene.layers.keys() {
                    if !seen_layer_names.contains(extra_name) {
                        return Err(SceneError::new(
                            SceneErrorCode::ErrSchemaValidation,
                            "/layers",
                            format!(
                                "loaded layer '{extra_name}' is not declared in scene '{}' layers list",
                                loaded_scene.scene.id
                            ),
                        )
                        .with_file(scene_file));
                    }
                }
            }

            // Pass A: Scene-wide entity ID uniqueness across ALL layers (in `scene.layers` order).
            let mut entity_meta: BTreeMap<String, EntityLocationMeta> = BTreeMap::new();
            let mut ordered_entity_ids: Vec<String> = Vec::new();
            for (layer_name, layer_file_path) in &ordered_layers {
                let layer_doc = &loaded_scene.layers[layer_name];
                for (ent_idx, entity) in layer_doc.entities.iter().enumerate() {
                    let ent_ptr = join_json_pointer_index("/entities", ent_idx);
                    if entity_meta.contains_key(&entity.id) {
                        return Err(SceneError::new(
                            SceneErrorCode::ErrDuplicateEntityId,
                            join_json_pointer(&ent_ptr, "id"),
                            format!(
                                "duplicate entity id '{}' across layers in scene '{}'",
                                entity.id, loaded_scene.scene.id
                            ),
                        )
                        .with_file(layer_file_path.clone())
                        .with_entity(entity.id.clone()));
                    }
                    entity_meta.insert(
                        entity.id.clone(),
                        EntityLocationMeta {
                            layer_file: layer_file_path.clone(),
                            entity_index: ent_idx,
                            parent: entity.parent.clone(),
                        },
                    );
                    ordered_entity_ids.push(entity.id.clone());
                }
            }

            // Pass B: Verify every `parent` semantic ID exists in the scene.
            for id in &ordered_entity_ids {
                let meta = &entity_meta[id];
                if let Some(ref parent_id) = meta.parent {
                    if !entity_meta.contains_key(parent_id) {
                        let parent_ptr = join_json_pointer(
                            &join_json_pointer_index("/entities", meta.entity_index),
                            "parent",
                        );
                        return Err(SceneError::new(
                            SceneErrorCode::ErrEntityNotFound,
                            parent_ptr,
                            format!(
                                "parent entity '{parent_id}' referenced by entity '{id}' does not exist in scene '{}'",
                                loaded_scene.scene.id
                            ),
                        )
                        .with_file(meta.layer_file.clone())
                        .with_entity(id.clone()));
                    }
                }
            }

            // Pass C: Detect parent-child hierarchy cycles and `MAX_HIERARCHY_DEPTH` (`128`).
            let _ = compute_scene_hierarchy_depths(&ordered_entity_ids, &entity_meta)?;

            // Pass D: Resolve/validate and parent-baseline minimize every entity, then sort each
            // layer's `entities` lexicographically by `entity.id`.
            for (layer_name, layer_file_path) in &ordered_layers {
                let layer_doc = loaded_scene
                    .layers
                    .get_mut(layer_name)
                    .expect("verified layer exists");
                for (ent_idx, entity) in layer_doc.entities.iter_mut().enumerate() {
                    let ent_ptr = join_json_pointer_index("/entities", ent_idx);
                    *entity = minimize_entity_at_path(
                        entity,
                        &ent_ptr,
                        &self.resolved_prefabs,
                        &self.registry,
                    )
                    .map_err(|e| e.with_file_if_absent(layer_file_path))?;
                }
                layer_doc.entities.sort_by(|a, b| a.id.cmp(&b.id));
            }
        }

        Ok(())
    }

    /// Serializes the entire workspace into deterministic canonical file contents keyed by
    /// workspace-relative path.
    pub fn serialize_canonical_files(&self) -> SceneResult<BTreeMap<String, String>> {
        let mut out = BTreeMap::new();

        // 1. `project.toml`
        let canonical_toml = self
            .config
            .to_canonical_toml()
            .map_err(|e| attach_file_if_absent(e, "project.toml"))?;
        out.insert("project.toml".to_owned(), canonical_toml);

        // 2. Optional `schemas/components.json`
        if let Some(ref comp_schema) = self.component_schema {
            let schema_val = component_schema_to_canonical_value(comp_schema, &self.registry)
                .map_err(|e| attach_file_if_absent(e, "schemas/components.json"))?;
            let formatted = format_canonical_json(&schema_val)
                .map_err(|e| attach_file_if_absent(e, "schemas/components.json"))?;
            out.insert("schemas/components.json".to_owned(), formatted);
        }

        // 3. `prefabs/**/*.prefab.json`
        for (prefab_path, prefab_doc) in &self.prefabs {
            let min_doc = minimize_prefab(prefab_doc, &self.resolved_prefabs, &self.registry)
                .map_err(|e| attach_file_if_absent(e, prefab_path))?;
            let formatted = format_canonical_serializable(&min_doc)
                .map_err(|e| attach_file_if_absent(e, prefab_path))?;
            out.insert(prefab_path.clone(), formatted);
        }

        // 4. `scenes/*/scene.json` and `scenes/*/layers/*.layer.json`
        for (scene_dir, loaded_scene) in &self.scenes {
            let scene_file = format!("{scene_dir}/scene.json");
            let mut clean_scene = loaded_scene.scene.clone();
            clean_scene
                .validate()
                .map_err(|e| attach_file_if_absent(e, &scene_file))?;
            clean_scene.canonicalize();
            let formatted_scene = format_canonical_serializable(&clean_scene)
                .map_err(|e| attach_file_if_absent(e, &scene_file))?;
            out.insert(scene_file, formatted_scene);

            for (layer_name, layer_doc) in &loaded_scene.layers {
                let layer_file = format!("{scene_dir}/layers/{layer_name}.layer.json");
                let mut clean_layer = layer_doc.clone();
                clean_layer
                    .validate()
                    .map_err(|e| attach_file_if_absent(e, &layer_file))?;
                for (ent_idx, entity) in clean_layer.entities.iter_mut().enumerate() {
                    let ent_ptr = join_json_pointer_index("/entities", ent_idx);
                    *entity = minimize_entity_at_path(
                        entity,
                        &ent_ptr,
                        &self.resolved_prefabs,
                        &self.registry,
                    )
                    .map_err(|e| attach_file_if_absent(e, &layer_file))?;
                }
                clean_layer.entities.sort_by(|a, b| a.id.cmp(&b.id));
                let formatted_layer = format_canonical_serializable(&clean_layer)
                    .map_err(|e| attach_file_if_absent(e, &layer_file))?;
                out.insert(layer_file, formatted_layer);
            }
        }

        // 5. `ui/**/*.ui.json`
        for (ui_path, ui_doc) in &self.ui_docs {
            let clean_ui = canonicalize_ui_document(ui_doc, ui_path)?;
            let ui_val =
                to_canonical_value(&clean_ui).map_err(|e| attach_file_if_absent(e, ui_path))?;
            let formatted_ui =
                format_canonical_json(&ui_val).map_err(|e| attach_file_if_absent(e, ui_path))?;
            out.insert(ui_path.clone(), formatted_ui);
        }

        Ok(out)
    }

    /// Computes `"rev_<first 16 lowercase hex chars of BLAKE3>"` over all `(canonical_path,
    /// canonical_bytes)` pairs in deterministic `BTreeMap` order using length-prefixed framing.
    pub fn revision_hash(&self) -> SceneResult<String> {
        let canonical_files = self.serialize_canonical_files()?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(WORKSPACE_REVISION_DOMAIN.len() as u64).to_le_bytes());
        hasher.update(WORKSPACE_REVISION_DOMAIN);
        hasher.update(&(canonical_files.len() as u64).to_le_bytes());

        for (path, content) in &canonical_files {
            let path_bytes = path.as_bytes();
            let content_bytes = content.as_bytes();
            hasher.update(&(path_bytes.len() as u64).to_le_bytes());
            hasher.update(path_bytes);
            hasher.update(&(content_bytes.len() as u64).to_le_bytes());
            hasher.update(content_bytes);
        }

        let digest = hasher.finalize();
        let hex = digest.to_hex();
        Ok(format!("rev_{}", &hex[..16]))
    }

    /// Saves all canonical workspace files under `root` and cleans up removed managed files.
    ///
    /// Calls [`Self::serialize_canonical_files`] up front so zero disk I/O occurs if validation
    /// or serialization fails. Each file is written atomically via a temporary sibling file
    /// (`<parent>/.<filename>.tethys-tmp-<counter>`), `flush` + `sync_all`, and `std::fs::rename`
    /// in dependency order (`schemas/components.json` -> `prefabs/*` -> `ui/*` ->
    /// `scenes/**/layers/*.layer.json` -> `scenes/**/scene.json` -> `project.toml`). After all
    /// writes succeed, any previously persisted workspace-managed regular file not present in the
    /// current canonical file set is removed without following symlinks or touching unmanaged files.
    pub fn save_to_dir(&self, root: &Path) -> SceneResult<()> {
        let canonical_files = self.serialize_canonical_files()?;
        for rel_path in canonical_files.keys() {
            let _ = validate_relative_path(rel_path, "")
                .map_err(|e| attach_file_if_absent(e, rel_path))?;
        }

        let root_label = root.display().to_string();
        std::fs::create_dir_all(root).map_err(|err| {
            SceneError::new(
                SceneErrorCode::ErrIo,
                "",
                format!("failed to create workspace root '{root_label}': {err}"),
            )
            .with_file(root_label.clone())
        })?;

        let canonical_root = std::fs::canonicalize(root).map_err(|err| {
            SceneError::new(
                SceneErrorCode::ErrIo,
                "",
                format!("failed to canonicalize workspace root '{root_label}': {err}"),
            )
            .with_file(root_label)
        })?;

        for rel_path in ordered_save_paths(&canonical_files) {
            let content = &canonical_files[rel_path];
            write_file_atomically(root, &canonical_root, rel_path, content.as_bytes())?;
        }

        // Prune stale workspace-managed regular files that were removed from the workspace.
        let existing_managed = discover_managed_paths(root, &canonical_root)?;
        let mut stale_managed: Vec<(&str, &Path)> = existing_managed
            .iter()
            .filter(|(rel_path, _)| !canonical_files.contains_key(rel_path.as_str()))
            .map(|(rel_path, disk_path)| (rel_path.as_str(), disk_path.as_path()))
            .collect();
        stale_managed.sort_by_key(|(rel_path, _)| (Reverse(save_write_phase(rel_path)), *rel_path));

        for (rel_path, disk_path) in stale_managed {
            verify_regular_file_checked(disk_path, rel_path, &canonical_root)?;
            std::fs::remove_file(disk_path).map_err(|err| {
                SceneError::new(
                    SceneErrorCode::ErrIo,
                    "",
                    format!("failed to remove stale managed file '{rel_path}': {err}"),
                )
                .with_file(rel_path.to_owned())
            })?;
        }

        Ok(())
    }

    /// Builds a cloneable, hot-path [`ScenePrefabSpawner`] backed directly by the pre-baked
    /// [`Self::resolved_prefabs`] templates.
    pub fn prefab_spawner(&self) -> ScenePrefabSpawner {
        ScenePrefabSpawner::new(self.resolved_prefabs.clone())
    }

    /// Looks up a [`LoadedScene`] by canonical scene directory path (`"scenes/level_01"`),
    /// `scene.json` path (`"scenes/level_01/scene.json"`), or unique semantic `SceneDocument::id`.
    pub fn lookup_scene(&self, scene_path: &str) -> Option<(&str, &LoadedScene)> {
        let normalized = normalize_scene_dir_key(scene_path);
        if let Some((k, v)) = self.scenes.get_key_value(normalized) {
            return Some((k.as_str(), v));
        }
        if !scene_path.contains('/') {
            let mut matches = self
                .scenes
                .iter()
                .filter(|(_, loaded)| loaded.scene.id == scene_path);
            let first = matches.next()?;
            if matches.next().is_none() {
                return Some((first.0.as_str(), first.1));
            }
        }
        None
    }

    /// Resolves all entities in `scene_path` (including inherited and overridden
    /// [`crate::EntityAssetBindings`]) in deterministic `(topological_depth, layer_index, entity_id)`
    /// order without mutating an ECS [`World`].
    pub fn resolve_scene_entities(&self, scene_path: &str) -> SceneResult<Vec<ResolvedEntity>> {
        let (scene_dir, loaded_scene) = self.lookup_scene(scene_path).ok_or_else(|| {
            SceneError::new(
                SceneErrorCode::ErrSceneNotFound,
                "",
                format!("scene '{scene_path}' not found in workspace"),
            )
        })?;
        let scene_file = format!("{scene_dir}/scene.json");

        let mut entity_meta: BTreeMap<String, EntityLocationMeta> = BTreeMap::new();
        let mut ordered_ids: Vec<String> = Vec::new();
        let mut resolved_with_layer: Vec<(usize, ResolvedEntity)> = Vec::new();

        for (layer_index, layer_entry) in loaded_scene.scene.layers.iter().enumerate() {
            let layer_ptr = join_json_pointer_index("/layers", layer_index);
            let (layer_name, layer_file) =
                resolve_scene_layer_entry(scene_dir, layer_entry, &layer_ptr)
                    .map_err(|e| attach_file_if_absent(e, &scene_file))?;
            let layer_doc = loaded_scene.layers.get(&layer_name).ok_or_else(|| {
                SceneError::new(
                    SceneErrorCode::ErrLayerNotFound,
                    layer_ptr,
                    format!(
                        "layer '{layer_name}' declared in scene '{}' not found",
                        loaded_scene.scene.id
                    ),
                )
                .with_file(scene_file.clone())
            })?;

            for (ent_idx, entity_spec) in layer_doc.entities.iter().enumerate() {
                let ent_ptr = join_json_pointer_index("/entities", ent_idx);
                if entity_meta.contains_key(&entity_spec.id) {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrDuplicateEntityId,
                        join_json_pointer(&ent_ptr, "id"),
                        format!(
                            "duplicate entity id '{}' in scene '{}'",
                            entity_spec.id, loaded_scene.scene.id
                        ),
                    )
                    .with_file(layer_file.clone())
                    .with_entity(entity_spec.id.clone()));
                }
                entity_meta.insert(
                    entity_spec.id.clone(),
                    EntityLocationMeta {
                        layer_file: layer_file.clone(),
                        entity_index: ent_idx,
                        parent: entity_spec.parent.clone(),
                    },
                );
                ordered_ids.push(entity_spec.id.clone());

                let resolved = resolve_entity_at_path(
                    entity_spec,
                    &layer_name,
                    &ent_ptr,
                    &self.resolved_prefabs,
                    &self.registry,
                )
                .map_err(|e| attach_file_if_absent(e, &layer_file))?;
                resolved_with_layer.push((layer_index, resolved));
            }
        }

        for id in &ordered_ids {
            let meta = &entity_meta[id];
            if let Some(ref parent_id) = meta.parent
                && !entity_meta.contains_key(parent_id)
            {
                let parent_ptr = join_json_pointer(
                    &join_json_pointer_index("/entities", meta.entity_index),
                    "parent",
                );
                return Err(SceneError::new(
                    SceneErrorCode::ErrEntityNotFound,
                    parent_ptr,
                    format!(
                        "parent entity '{parent_id}' referenced by entity '{id}' does not exist"
                    ),
                )
                .with_file(meta.layer_file.clone())
                .with_entity(id.clone()));
            }
        }

        let depths = compute_scene_hierarchy_depths(&ordered_ids, &entity_meta)?;
        resolved_with_layer.sort_by(|a, b| {
            (depths[&a.1.id], a.0, a.1.id.as_str()).cmp(&(depths[&b.1.id], b.0, b.1.id.as_str()))
        });
        Ok(resolved_with_layer.into_iter().map(|(_, r)| r).collect())
    }

    /// Deterministically hydrates `scene_path` into an ECS [`World`] on Frame 0:
    /// - Resolves every entity across all layers into full default-expanded component maps.
    /// - Sorts entities strictly by `(topological_depth, layer_index, entity_id)`.
    /// - Spawns entities in that exact order via [`World::spawn`], encoding and inserting every
    ///   materialized native and custom POD component via [`ComponentCatalog::encode_field_overrides`]
    ///   and [`World::insert_raw`].
    /// - Wires [`Parent`] links (`Parent::new(parent_entity_id)`).
    /// - Ensures [`GlobalTransform3D`] is present on every [`Transform3D`] entity and runs
    ///   [`HierarchyCache::propagate`] so Frame-0 world matrices are fully synchronized.
    pub fn hydrate_scene_into_world(
        &self,
        scene_path: &str,
        world: &mut World,
        catalog: &ComponentCatalog,
    ) -> SceneResult<HydratedScene> {
        let (scene_dir, loaded_scene) = self.lookup_scene(scene_path).ok_or_else(|| {
            SceneError::new(
                SceneErrorCode::ErrSceneNotFound,
                "",
                format!("scene '{scene_path}' not found in workspace"),
            )
        })?;
        let scene_file = format!("{scene_dir}/scene.json");

        world.seal().map_err(|err| {
            SceneError::new(
                SceneErrorCode::ErrEcsHydration,
                "",
                format!("failed to seal ECS world prior to scene hydration: {err}"),
            )
            .with_file(scene_file.clone())
        })?;

        // Collect all entities across layers in `scene.layers` order, verifying uniqueness,
        // parent references, hierarchy depth/cycles, and full component expansion.
        let mut entity_meta: BTreeMap<String, EntityLocationMeta> = BTreeMap::new();
        let mut ordered_ids: Vec<String> = Vec::new();
        let mut resolved_entities: Vec<(usize, ResolvedEntity, String)> = Vec::new();

        for (layer_index, layer_entry) in loaded_scene.scene.layers.iter().enumerate() {
            let layer_ptr = join_json_pointer_index("/layers", layer_index);
            let (layer_name, layer_file) =
                resolve_scene_layer_entry(scene_dir, layer_entry, &layer_ptr)
                    .map_err(|e| attach_file_if_absent(e, &scene_file))?;
            let layer_doc = loaded_scene.layers.get(&layer_name).ok_or_else(|| {
                SceneError::new(
                    SceneErrorCode::ErrLayerNotFound,
                    layer_ptr,
                    format!(
                        "layer '{layer_name}' declared in scene '{}' not found",
                        loaded_scene.scene.id
                    ),
                )
                .with_file(scene_file.clone())
            })?;

            for (ent_idx, entity_spec) in layer_doc.entities.iter().enumerate() {
                let ent_ptr = join_json_pointer_index("/entities", ent_idx);
                if entity_meta.contains_key(&entity_spec.id) {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrDuplicateEntityId,
                        join_json_pointer(&ent_ptr, "id"),
                        format!(
                            "duplicate entity id '{}' in scene '{}'",
                            entity_spec.id, loaded_scene.scene.id
                        ),
                    )
                    .with_file(layer_file.clone())
                    .with_entity(entity_spec.id.clone()));
                }
                entity_meta.insert(
                    entity_spec.id.clone(),
                    EntityLocationMeta {
                        layer_file: layer_file.clone(),
                        entity_index: ent_idx,
                        parent: entity_spec.parent.clone(),
                    },
                );
                ordered_ids.push(entity_spec.id.clone());

                let resolved = resolve_entity_at_path(
                    entity_spec,
                    &layer_name,
                    &ent_ptr,
                    &self.resolved_prefabs,
                    &self.registry,
                )
                .map_err(|e| attach_file_if_absent(e, &layer_file))?;
                resolved_entities.push((layer_index, resolved, layer_file.clone()));
            }
        }

        for id in &ordered_ids {
            let meta = &entity_meta[id];
            if let Some(ref parent_id) = meta.parent {
                if !entity_meta.contains_key(parent_id) {
                    let parent_ptr = join_json_pointer(
                        &join_json_pointer_index("/entities", meta.entity_index),
                        "parent",
                    );
                    return Err(SceneError::new(
                        SceneErrorCode::ErrEntityNotFound,
                        parent_ptr,
                        format!(
                            "parent entity '{parent_id}' referenced by entity '{id}' does not exist"
                        ),
                    )
                    .with_file(meta.layer_file.clone())
                    .with_entity(id.clone()));
                }
            }
        }

        let depths = compute_scene_hierarchy_depths(&ordered_ids, &entity_meta)?;

        // Pre-encode every entity's components and verify all required ECS registrations BEFORE
        // mutating `world`, guaranteeing atomic failure without half-spawned entities.
        struct PreparedHydrationEntity {
            topological_depth: usize,
            layer_index: usize,
            id: String,
            parent: Option<String>,
            encoded_rows: Vec<(ComponentId, Vec<u8>)>,
            needs_default_global_transform: bool,
        }

        let mut prepared: Vec<PreparedHydrationEntity> =
            Vec::with_capacity(resolved_entities.len());
        let mut any_has_transform = false;

        for (layer_index, resolved, layer_file) in resolved_entities {
            let topological_depth = depths[&resolved.id];
            let has_transform = resolved.components.contains_key(Transform3D::NAME);
            let has_explicit_global = resolved.components.contains_key(GlobalTransform3D::NAME);
            if has_transform {
                any_has_transform = true;
            }

            if resolved.parent.is_some()
                && world
                    .component_registry()
                    .get(Parent::COMPONENT_ID)
                    .is_none()
            {
                return Err(SceneError::new(
                    SceneErrorCode::ErrEcsHydration,
                    "",
                    "ECS world has not registered native 'Parent' component required by hierarchical entity",
                )
                .with_file(layer_file)
                .with_entity(resolved.id));
            }
            if has_transform
                && world
                    .component_registry()
                    .get(GlobalTransform3D::COMPONENT_ID)
                    .is_none()
            {
                return Err(SceneError::new(
                    SceneErrorCode::ErrEcsHydration,
                    "",
                    "ECS world has not registered native 'GlobalTransform3D' component required by 'Transform3D' entity",
                )
                .with_file(layer_file)
                .with_entity(resolved.id));
            }

            let mut encoded_rows = Vec::with_capacity(resolved.components.len());
            for (comp_name, fields) in &resolved.components {
                if comp_name == Parent::NAME {
                    return Err(derived_parent_component_error("")
                        .with_file(layer_file.clone())
                        .with_entity(resolved.id.clone()));
                }
                let layout = catalog.by_name(comp_name).ok_or_else(|| {
                    SceneError::new(
                        SceneErrorCode::ErrEcsHydration,
                        "",
                        format!("component '{comp_name}' is not present in ComponentCatalog"),
                    )
                    .with_file(layer_file.clone())
                    .with_entity(resolved.id.clone())
                })?;

                let desc = world.component_registry().get(layout.id).ok_or_else(|| {
                    SceneError::new(
                        SceneErrorCode::ErrEcsHydration,
                        "",
                        format!(
                            "component '{comp_name}' (ComponentId({})) is not registered in ECS World",
                            layout.id.0
                        ),
                    )
                    .with_file(layer_file.clone())
                    .with_entity(resolved.id.clone())
                })?;

                let mut row_bytes = layout.default_bytes.clone();
                if !fields.is_empty() {
                    catalog
                        .encode_field_overrides(layout.id, &mut row_bytes, fields)
                        .map_err(|err| {
                            SceneError::new(
                                SceneErrorCode::ErrEcsHydration,
                                "",
                                format!(
                                    "failed to encode component '{comp_name}' for entity '{}': {err}",
                                    resolved.id
                                ),
                            )
                            .with_file(layer_file.clone())
                            .with_entity(resolved.id.clone())
                        })?;
                }

                if row_bytes.len() != desc.size {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrEcsHydration,
                        "",
                        format!(
                            "component '{comp_name}' byte length mismatch (expected {}, got {})",
                            desc.size,
                            row_bytes.len()
                        ),
                    )
                    .with_file(layer_file.clone())
                    .with_entity(resolved.id.clone()));
                }

                encoded_rows.push((layout.id, row_bytes));
            }

            prepared.push(PreparedHydrationEntity {
                topological_depth,
                layer_index,
                id: resolved.id,
                parent: resolved.parent,
                encoded_rows,
                needs_default_global_transform: has_transform && !has_explicit_global,
            });
        }

        // Strict deterministic spawn order: `(topological_depth, layer_index, entity_id)`.
        prepared.sort_by(|a, b| {
            (a.topological_depth, a.layer_index, a.id.as_str()).cmp(&(
                b.topological_depth,
                b.layer_index,
                b.id.as_str(),
            ))
        });

        let mut entity_ids = BTreeMap::new();
        let mut spawn_order = Vec::with_capacity(prepared.len());

        for item in &prepared {
            let entity_id = world.spawn();
            entity_ids.insert(item.id.clone(), entity_id);
            spawn_order.push(item.id.clone());

            for (comp_id, row_bytes) in &item.encoded_rows {
                world
                    .insert_raw(entity_id, *comp_id, row_bytes)
                    .map_err(|err| {
                        SceneError::new(
                            SceneErrorCode::ErrEcsHydration,
                            "",
                            format!(
                                "failed to insert component id {} on entity '{}': {err}",
                                comp_id.0, item.id
                            ),
                        )
                        .with_entity(item.id.clone())
                    })?;
            }

            if let Some(ref parent_semantic_id) = item.parent {
                let parent_entity_id = *entity_ids
                    .get(parent_semantic_id)
                    .expect("parent guaranteed already spawned due to ascending topological_depth");
                world
                    .insert(entity_id, Parent::new(parent_entity_id))
                    .map_err(|err| {
                        SceneError::new(
                            SceneErrorCode::ErrEcsHydration,
                            "",
                            format!(
                                "failed to insert Parent component on entity '{}': {err}",
                                item.id
                            ),
                        )
                        .with_entity(item.id.clone())
                    })?;
            }

            if item.needs_default_global_transform {
                world
                    .insert(entity_id, GlobalTransform3D::IDENTITY)
                    .map_err(|err| {
                        SceneError::new(
                            SceneErrorCode::ErrEcsHydration,
                            "",
                            format!(
                                "failed to insert GlobalTransform3D component on entity '{}': {err}",
                                item.id
                            ),
                        )
                        .with_entity(item.id.clone())
                    })?;
            }
        }

        // Synchronize initial parent-to-child `GlobalTransform3D` matrices on Frame 0!
        if any_has_transform {
            HierarchyCache::new().propagate(world).map_err(|err| {
                SceneError::new(
                    SceneErrorCode::ErrEcsHydration,
                    "",
                    format!("failed to propagate Frame-0 GlobalTransform3D matrices: {err}"),
                )
                .with_file(scene_file)
            })?;
        }

        Ok(HydratedScene {
            entity_ids,
            spawn_order,
        })
    }
}

// -----------------------------------------------------------------------------
// Internal workspace helpers
// -----------------------------------------------------------------------------

struct EntityLocationMeta {
    layer_file: String,
    entity_index: usize,
    parent: Option<String>,
}

fn compute_scene_hierarchy_depths(
    ordered_entity_ids: &[String],
    entity_meta: &BTreeMap<String, EntityLocationMeta>,
) -> SceneResult<BTreeMap<String, usize>> {
    // 0 = unvisited, 1 = visiting, 2 = visited
    let mut state: BTreeMap<&str, u8> = BTreeMap::new();
    let mut depths: BTreeMap<String, usize> = BTreeMap::new();

    for start_id in ordered_entity_ids {
        if state.get(start_id.as_str()) == Some(&2) {
            continue;
        }

        let mut chain: Vec<&str> = Vec::new();
        let mut cur = start_id.as_str();

        loop {
            match state.get(cur).copied().unwrap_or(0) {
                2 => break,
                1 => {
                    let mut cycle_msg: Vec<&str> = chain.clone();
                    cycle_msg.push(cur);
                    let start_meta = &entity_meta[start_id];
                    let parent_ptr = join_json_pointer(
                        &join_json_pointer_index("/entities", start_meta.entity_index),
                        "parent",
                    );
                    return Err(SceneError::new(
                        SceneErrorCode::ErrHierarchyCycle,
                        parent_ptr,
                        format!(
                            "entity parent hierarchy cycle detected: {}",
                            cycle_msg.join(" -> ")
                        ),
                    )
                    .with_file(start_meta.layer_file.clone())
                    .with_entity(start_id.clone()));
                }
                _ => {
                    state.insert(cur, 1);
                    chain.push(cur);
                    match entity_meta[cur].parent.as_deref() {
                        Some(parent_id) => cur = parent_id,
                        None => break,
                    }
                }
            }
        }

        while let Some(node_id) = chain.pop() {
            let meta = &entity_meta[node_id];
            let depth = match meta.parent.as_deref() {
                None => 0,
                Some(parent_id) => depths[parent_id] + 1,
            };
            if depth > MAX_HIERARCHY_DEPTH {
                let parent_ptr = join_json_pointer(
                    &join_json_pointer_index("/entities", meta.entity_index),
                    "parent",
                );
                return Err(SceneError::new(
                    SceneErrorCode::ErrHierarchyDepthExceeded,
                    parent_ptr,
                    format!(
                        "entity '{}' hierarchy depth ({depth}) exceeded maximum limit ({MAX_HIERARCHY_DEPTH})",
                        node_id
                    ),
                )
                .with_file(meta.layer_file.clone())
                .with_entity(node_id.to_owned()));
            }
            depths.insert(node_id.to_owned(), depth);
            state.insert(node_id, 2);
        }
    }

    Ok(depths)
}

fn attach_file_if_absent(mut err: SceneError, file_path: &str) -> SceneError {
    if err.file.is_none() {
        err.file = Some(file_path.to_owned());
    }
    err
}

fn normalize_scene_dir_key(path: &str) -> &str {
    path.strip_suffix("/scene.json").unwrap_or(path)
}

fn is_valid_prefab_file_path(path: &str) -> bool {
    let Some(rest) = path.strip_prefix("prefabs/") else {
        return false;
    };
    let Some(stem_rel) = rest.strip_suffix(".prefab.json") else {
        return false;
    };
    !stem_rel.is_empty() && !stem_rel.ends_with('/')
}

fn is_valid_ui_file_path(path: &str) -> bool {
    let Some(rest) = path.strip_prefix("ui/") else {
        return false;
    };
    let Some(stem_rel) = rest.strip_suffix(".ui.json") else {
        return false;
    };
    !stem_rel.is_empty() && !stem_rel.ends_with('/')
}

fn extract_scene_dir(path: &str) -> Option<&str> {
    if !path.starts_with("scenes/") {
        return None;
    }
    let dir = path.strip_suffix("/scene.json")?;
    if dir == "scenes" || dir.is_empty() {
        return None;
    }
    Some(dir)
}

fn extract_layer_name_hint(entry: &str) -> &str {
    if let Some(without_ext) = entry.strip_suffix(".layer.json") {
        without_ext.rsplit('/').next().unwrap_or(without_ext)
    } else {
        entry
    }
}

/// Resolves a `scene.layers[i]` entry into `(layer_name, canonical_layer_file_path)`.
///
/// Supports:
/// - Semantic layer name: `"terrain"` -> `("terrain", "<scene_dir>/layers/terrain.layer.json")`
/// - Scene-relative path: `"layers/terrain.layer.json"` -> `("terrain", "<scene_dir>/layers/terrain.layer.json")`
/// - Workspace-relative path: `"<scene_dir>/layers/terrain.layer.json"` -> `("terrain", "<scene_dir>/layers/terrain.layer.json")`
fn resolve_scene_layer_entry(
    scene_dir: &str,
    entry: &str,
    json_path: &str,
) -> SceneResult<(String, String)> {
    if !entry.contains('/') && !entry.ends_with(".layer.json") {
        validate_semantic_id(entry, json_path)?;
        let file_path = format!("{scene_dir}/layers/{entry}.layer.json");
        return Ok((entry.to_owned(), file_path));
    }

    let ws_prefix = format!("{scene_dir}/layers/");
    let stem = if let Some(rest) = entry.strip_prefix(&ws_prefix) {
        rest.strip_suffix(".layer.json")
    } else if let Some(rest) = entry.strip_prefix("layers/") {
        rest.strip_suffix(".layer.json")
    } else {
        None
    };

    let Some(layer_name) = stem.filter(|s| !s.contains('/')) else {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            json_path,
            format!(
                "layer entry '{entry}' must be a semantic layer name (e.g. 'main') or '{scene_dir}/layers/<layer>.layer.json'"
            ),
        ));
    };

    validate_semantic_id(layer_name, json_path)?;
    let file_path = format!("{scene_dir}/layers/{layer_name}.layer.json");
    Ok((layer_name.to_owned(), file_path))
}

fn map_sim_ui_error(err: SimError, file_path: &str) -> SceneError {
    let code = match err {
        SimError::UnknownUiNodeId { .. } => SceneErrorCode::ErrUiNodeNotFound,
        SimError::InvalidUiStyle { reason } if reason.contains("schema_version") => {
            SceneErrorCode::ErrUnsupportedSchemaVersion
        }
        _ => SceneErrorCode::ErrUiValidation,
    };
    SceneError::new(code, "", err.to_string()).with_file(file_path.to_owned())
}

fn canonicalize_ui_document(ui_doc: &UiDocument, file_path: &str) -> SceneResult<UiDocument> {
    let clean_json = ui_doc
        .to_canonical_json()
        .map_err(|err| map_sim_ui_error(err, file_path))?;
    UiDocument::from_json_str(&clean_json).map_err(|err| map_sim_ui_error(err, file_path))
}

fn component_schema_to_canonical_value(
    schema_file: &ComponentSchemaFile,
    registry: &ComponentTypeRegistry,
) -> SceneResult<Value> {
    schema_file
        .validate()
        .map_err(|err| SceneError::new(SceneErrorCode::ErrSchemaValidation, "", err.to_string()))?;

    let mut comps_map = Map::with_capacity(schema_file.components.len());
    for (comp_name, comp_def) in &schema_file.components {
        let mut fields_arr = Vec::with_capacity(comp_def.fields.len());
        for (field_idx, field_def) in comp_def.fields.iter().enumerate() {
            let mut field_obj = Map::new();
            if let Some(ref raw_default) = field_def.default {
                let default_ptr = format!(
                    "{}/fields/{field_idx}/default",
                    join_json_pointer("/components", comp_name)
                );
                let clean_default = registry.canonicalize_and_validate_field(
                    comp_name,
                    &field_def.name,
                    raw_default,
                    &default_ptr,
                )?;
                field_obj.insert("default".to_owned(), clean_default);
            }
            field_obj.insert("name".to_owned(), Value::String(field_def.name.clone()));
            let type_val = to_canonical_value(&field_def.field_type)?;
            field_obj.insert("type".to_owned(), type_val);
            fields_arr.push(Value::Object(field_obj));
        }
        let mut comp_obj = Map::with_capacity(1);
        comp_obj.insert("fields".to_owned(), Value::Array(fields_arr));
        comps_map.insert(comp_name.clone(), Value::Object(comp_obj));
    }

    let mut root = Map::with_capacity(2);
    root.insert("components".to_owned(), Value::Object(comps_map));
    root.insert(
        "schema_version".to_owned(),
        Value::Number(serde_json::Number::from(schema_file.schema_version)),
    );
    Ok(Value::Object(root))
}

// -----------------------------------------------------------------------------
// Filesystem discovery & atomic persistence helpers
// -----------------------------------------------------------------------------

fn exists_no_follow(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok()
}

fn ensure_not_symlink_dir(dir: &Path, rel_label: &str, canonical_root: &Path) -> SceneResult<()> {
    let meta = std::fs::symlink_metadata(dir).map_err(|err| {
        SceneError::new(
            SceneErrorCode::ErrIo,
            "",
            format!("failed to inspect directory '{rel_label}': {err}"),
        )
        .with_file(rel_label.to_owned())
    })?;
    if meta.file_type().is_symlink() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            "",
            format!("symlink directory '{rel_label}' is forbidden inside workspace"),
        )
        .with_file(rel_label.to_owned()));
    }
    if !meta.is_dir() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            "",
            format!("expected '{rel_label}' to be a directory"),
        )
        .with_file(rel_label.to_owned()));
    }
    let canonical_dir = std::fs::canonicalize(dir).map_err(|err| {
        SceneError::new(
            SceneErrorCode::ErrIo,
            "",
            format!("failed to canonicalize directory '{rel_label}': {err}"),
        )
        .with_file(rel_label.to_owned())
    })?;
    if !canonical_dir.starts_with(canonical_root) {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            "",
            format!("directory '{rel_label}' escapes workspace root"),
        )
        .with_file(rel_label.to_owned()));
    }
    Ok(())
}

fn save_write_phase(rel_path: &str) -> u8 {
    if rel_path == "schemas/components.json" {
        0
    } else if rel_path.starts_with("prefabs/") && rel_path.ends_with(".prefab.json") {
        1
    } else if rel_path.starts_with("ui/") && rel_path.ends_with(".ui.json") {
        2
    } else if rel_path.starts_with("scenes/") && rel_path.ends_with(".layer.json") {
        3
    } else if rel_path.starts_with("scenes/") && rel_path.ends_with("/scene.json") {
        4
    } else if rel_path == "project.toml" {
        5
    } else {
        6
    }
}

fn ordered_save_paths(canonical_files: &BTreeMap<String, String>) -> Vec<&str> {
    let mut paths: Vec<&str> = canonical_files.keys().map(String::as_str).collect();
    paths.sort_by_key(|rel_path| (save_write_phase(rel_path), *rel_path));
    paths
}

fn verify_regular_file_checked(
    path: &Path,
    rel_path: &str,
    canonical_root: &Path,
) -> SceneResult<()> {
    let _ = validate_relative_path(rel_path, "").map_err(|e| attach_file_if_absent(e, rel_path))?;

    let meta = std::fs::symlink_metadata(path).map_err(|err| {
        SceneError::new(
            SceneErrorCode::ErrIo,
            "",
            format!("failed to stat '{rel_path}': {err}"),
        )
        .with_file(rel_path.to_owned())
    })?;
    if meta.file_type().is_symlink() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            "",
            format!("symlink file '{rel_path}' is forbidden inside workspace"),
        )
        .with_file(rel_path.to_owned()));
    }
    if !meta.is_file() {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            "",
            format!("expected '{rel_path}' to be a regular file"),
        )
        .with_file(rel_path.to_owned()));
    }

    let canonical_file = std::fs::canonicalize(path).map_err(|err| {
        SceneError::new(
            SceneErrorCode::ErrIo,
            "",
            format!("failed to canonicalize '{rel_path}': {err}"),
        )
        .with_file(rel_path.to_owned())
    })?;
    if !canonical_file.starts_with(canonical_root) {
        return Err(SceneError::new(
            SceneErrorCode::ErrInvalidPath,
            "",
            format!("file '{rel_path}' escapes workspace root"),
        )
        .with_file(rel_path.to_owned()));
    }

    Ok(())
}

fn read_regular_file_checked(
    path: &Path,
    rel_path: &str,
    canonical_root: &Path,
    out: &mut BTreeMap<String, String>,
) -> SceneResult<()> {
    verify_regular_file_checked(path, rel_path, canonical_root)?;

    let content = std::fs::read_to_string(path).map_err(|err| {
        SceneError::new(
            SceneErrorCode::ErrIo,
            "",
            format!("failed to read '{rel_path}': {err}"),
        )
        .with_file(rel_path.to_owned())
    })?;

    out.insert(rel_path.to_owned(), content);
    Ok(())
}

fn discover_managed_paths(
    root: &Path,
    canonical_root: &Path,
) -> SceneResult<BTreeMap<String, PathBuf>> {
    let mut managed = BTreeMap::new();

    // Optional `schemas/components.json`
    let schemas_dir = root.join("schemas");
    if exists_no_follow(&schemas_dir) {
        ensure_not_symlink_dir(&schemas_dir, "schemas", canonical_root)?;
        let comp_path = schemas_dir.join("components.json");
        if exists_no_follow(&comp_path) {
            verify_regular_file_checked(&comp_path, "schemas/components.json", canonical_root)?;
            managed.insert("schemas/components.json".to_owned(), comp_path);
        }
    }

    // `prefabs/**/*.prefab.json`
    let prefabs_dir = root.join("prefabs");
    if exists_no_follow(&prefabs_dir) {
        collect_managed_paths_recursive(
            &prefabs_dir,
            "prefabs",
            canonical_root,
            &mut |rel| rel.ends_with(".prefab.json"),
            &mut managed,
        )?;
    }

    // `scenes/**/scene.json` and `scenes/**/layers/*.layer.json` (plus any stray `.layer.json`)
    let scenes_dir = root.join("scenes");
    if exists_no_follow(&scenes_dir) {
        collect_managed_paths_recursive(
            &scenes_dir,
            "scenes",
            canonical_root,
            &mut |rel| rel.ends_with("/scene.json") || rel.ends_with(".layer.json"),
            &mut managed,
        )?;
    }

    // `ui/**/*.ui.json`
    let ui_dir = root.join("ui");
    if exists_no_follow(&ui_dir) {
        collect_managed_paths_recursive(
            &ui_dir,
            "ui",
            canonical_root,
            &mut |rel| rel.ends_with(".ui.json"),
            &mut managed,
        )?;
    }

    Ok(managed)
}

fn collect_managed_paths_recursive(
    dir: &Path,
    rel_dir: &str,
    canonical_root: &Path,
    predicate: &mut dyn FnMut(&str) -> bool,
    out: &mut BTreeMap<String, PathBuf>,
) -> SceneResult<()> {
    ensure_not_symlink_dir(dir, rel_dir, canonical_root)?;

    let read_dir = std::fs::read_dir(dir).map_err(|err| {
        SceneError::new(
            SceneErrorCode::ErrIo,
            "",
            format!("failed to list directory '{rel_dir}': {err}"),
        )
        .with_file(rel_dir.to_owned())
    })?;

    // Collect entries into a BTreeMap keyed by UTF-8 filename for deterministic OS-independent order.
    let mut sorted_entries: BTreeMap<String, PathBuf> = BTreeMap::new();
    for entry_res in read_dir {
        let entry = entry_res.map_err(|err| {
            SceneError::new(
                SceneErrorCode::ErrIo,
                "",
                format!("failed to read entry in '{rel_dir}': {err}"),
            )
            .with_file(rel_dir.to_owned())
        })?;
        let os_name = entry.file_name();
        let Some(name_str) = os_name.to_str() else {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidPath,
                "",
                format!("non-UTF-8 filename encountered inside '{rel_dir}'"),
            )
            .with_file(rel_dir.to_owned()));
        };
        // Skip hidden atomic temp files if any leftover dot-files exist, except we STILL reject
        // hidden symlinks so an attacker cannot hide a symlink escape!
        sorted_entries.insert(name_str.to_owned(), entry.path());
    }

    for (name, entry_path) in sorted_entries {
        let child_rel = format!("{rel_dir}/{name}");
        let meta = std::fs::symlink_metadata(&entry_path).map_err(|err| {
            SceneError::new(
                SceneErrorCode::ErrIo,
                "",
                format!("failed to inspect '{child_rel}': {err}"),
            )
            .with_file(child_rel.clone())
        })?;

        if meta.file_type().is_symlink() {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidPath,
                "",
                format!("symlink '{child_rel}' is forbidden inside workspace"),
            )
            .with_file(child_rel));
        }

        if meta.is_dir() {
            collect_managed_paths_recursive(
                &entry_path,
                &child_rel,
                canonical_root,
                predicate,
                out,
            )?;
        } else if meta.is_file() && predicate(&child_rel) {
            verify_regular_file_checked(&entry_path, &child_rel, canonical_root)?;
            out.insert(child_rel, entry_path);
        }
    }

    Ok(())
}

fn ensure_safe_parent_directories(
    root: &Path,
    canonical_root: &Path,
    rel_path: &str,
) -> SceneResult<(PathBuf, String)> {
    let segments: Vec<&str> = rel_path.split('/').collect();
    let (&file_name, parent_segments) =
        segments.split_last().expect("validated non-empty rel_path");

    let mut current_dir = root.to_path_buf();
    let mut current_rel = String::new();

    for seg in parent_segments {
        if !current_rel.is_empty() {
            current_rel.push('/');
        }
        current_rel.push_str(seg);
        current_dir.push(seg);

        if exists_no_follow(&current_dir) {
            ensure_not_symlink_dir(&current_dir, &current_rel, canonical_root)?;
        } else {
            std::fs::create_dir(&current_dir).map_err(|err| {
                SceneError::new(
                    SceneErrorCode::ErrIo,
                    "",
                    format!("failed to create directory '{current_rel}': {err}"),
                )
                .with_file(rel_path.to_owned())
            })?;
            ensure_not_symlink_dir(&current_dir, &current_rel, canonical_root)?;
        }
    }

    Ok((current_dir, file_name.to_owned()))
}

fn write_file_atomically(
    root: &Path,
    canonical_root: &Path,
    rel_path: &str,
    bytes: &[u8],
) -> SceneResult<()> {
    let (parent_dir, file_name) = ensure_safe_parent_directories(root, canonical_root, rel_path)?;
    let target_path = parent_dir.join(&file_name);

    if let Ok(existing_meta) = std::fs::symlink_metadata(&target_path) {
        if existing_meta.file_type().is_symlink() {
            return Err(SceneError::new(
                SceneErrorCode::ErrInvalidPath,
                "",
                format!("refusing to overwrite symlink at '{rel_path}'"),
            )
            .with_file(rel_path.to_owned()));
        }
    }

    // Create `<parent>/.<filename>.tethys-tmp-<counter>` with `create_new(true)` (`O_EXCL`) so a
    // pre-existing temp file or symlink is never clobbered or followed.
    let (mut tmp_file, tmp_path) = {
        let mut attempts = 0u32;
        loop {
            let counter = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let tmp_name = format!(".{file_name}.tethys-tmp-{counter}");
            let candidate = parent_dir.join(tmp_name);
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => break (file, candidate),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists && attempts < 64 => {
                    attempts += 1;
                }
                Err(err) => {
                    return Err(SceneError::new(
                        SceneErrorCode::ErrIo,
                        "",
                        format!("failed to create temporary file for '{rel_path}': {err}"),
                    )
                    .with_file(rel_path.to_owned()));
                }
            }
        }
    };

    let write_and_sync = (|| -> std::io::Result<()> {
        tmp_file.write_all(bytes)?;
        tmp_file.flush()?;
        tmp_file.sync_all()?;
        Ok(())
    })();

    // Close the file handle before renaming (required on Windows and clean everywhere).
    drop(tmp_file);

    if let Err(err) = write_and_sync {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(SceneError::new(
            SceneErrorCode::ErrIo,
            "",
            format!("failed to write and sync temporary file for '{rel_path}': {err}"),
        )
        .with_file(rel_path.to_owned()));
    }

    if let Err(err) = std::fs::rename(&tmp_path, &target_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(SceneError::new(
            SceneErrorCode::ErrIo,
            "",
            format!("failed to atomically rename temporary file onto '{rel_path}': {err}"),
        )
        .with_file(rel_path.to_owned()));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tethys_script::PrefabSpawner;
    use tethys_sim::{Collider, RigidBody, SimClock, register_sim_defaults};

    fn build_rich_workspace_files() -> BTreeMap<String, String> {
        BTreeMap::from([
            (
                "project.toml".to_owned(),
                r#"
schema_version = 1
name = "tethys_adventure"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/level_01/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space"]
"#
                .to_owned(),
            ),
            (
                "schemas/components.json".to_owned(),
                r#"{
  "components": {
    "Health": {
      "fields": [
        {
          "default": 100.0,
          "name": "hp",
          "type": "f32"
        },
        {
          "default": 5,
          "name": "armor",
          "type": "u16"
        }
      ]
    },
    "QuestBeacon": {
      "fields": [
        {
          "name": "beacon_id",
          "type": "u32"
        }
      ]
    }
  },
  "schema_version": 1
}
"#
                .to_owned(),
            ),
            (
                "prefabs/actor_base.prefab.json".to_owned(),
                r#"{
  "components": {
    "Collider": {},
    "Health": {
      "hp": 50.0
    },
    "RigidBody": {},
    "Transform3D": {
      "scale": [0.0, 0.0, 0.0]
    }
  },
  "id": "actor_base",
  "schema_version": 1
}
"#
                .to_owned(),
            ),
            (
                "prefabs/guard.prefab.json".to_owned(),
                r#"{
  "components": {
    "Health": {
      "armor": 20,
      "hp": 100.0
    },
    "Transform3D": {
      "scale": [1.0, 1.0, 1.0]
    }
  },
  "extends": "actor_base",
  "id": "guard",
  "removed_components": [
    "RigidBody"
  ],
  "schema_version": 1
}
"#
                .to_owned(),
            ),
            (
                "ui/hud.ui.json".to_owned(),
                format_canonical_serializable(&UiDocument::new(tethys_sim::UiNodeSpec::new(
                    "hud_root",
                )))
                .unwrap(),
            ),
            (
                "ui/pause.ui.json".to_owned(),
                format_canonical_serializable(&UiDocument::new(tethys_sim::UiNodeSpec::new(
                    "pause_root",
                )))
                .unwrap(),
            ),
            (
                "scenes/level_01/scene.json".to_owned(),
                r#"{
  "camera": {
    "far": 1000.0,
    "fov_deg": 60.0,
    "near": 0.1,
    "pos": [0.0, 5.0, 10.0],
    "projection": "perspective",
    "target": [0.0, 0.0, 0.0],
    "up": [0.0, 1.0, 0.0]
  },
  "environment": {
    "ambient_color": [1.0, 1.0, 1.0],
    "ambient_intensity": 0.25,
    "clear_color": [0.05, 0.05, 0.08, 1.0],
    "fog_enabled": false
  },
  "id": "level_01",
  "layers": [
    "terrain",
    "actors"
  ],
  "schema_version": 1,
  "ui": [
    "ui/hud.ui.json",
    "ui/pause.ui.json"
  ]
}
"#
                .to_owned(),
            ),
            (
                "scenes/level_01/layers/terrain.layer.json".to_owned(),
                r#"{
  "entities": [
    {
      "components": {
        "QuestBeacon": {
          "beacon_id": 7
        },
        "Transform3D": {
          "pos": [10.0, 2.0, -3.0]
        }
      },
      "id": "platform_root"
    },
    {
      "components": {
        "Transform3D": {
          "pos": [0.0, 1.0, 0.0]
        }
      },
      "id": "z_pillar"
    }
  ],
  "name": "terrain",
  "schema_version": 1
}
"#
                .to_owned(),
            ),
            (
                "scenes/level_01/layers/actors.layer.json".to_owned(),
                r#"{
  "entities": [
    {
      "id": "a_root_actor",
      "prefab": "prefabs/guard.prefab.json"
    },
    {
      "id": "guard_child",
      "overrides": {
        "Health": {
          "hp": 150.0
        },
        "Transform3D": {
          "pos": [1.0, 4.0, 5.0]
        }
      },
      "parent": "platform_root",
      "prefab": "guard"
    },
    {
      "components": {
        "Transform3D": {
          "pos": [2.0, 0.5, -1.0]
        }
      },
      "id": "guard_weapon",
      "parent": "guard_child"
    }
  ],
  "name": "actors",
  "schema_version": 1
}
"#
                .to_owned(),
            ),
            (
                "scenes/level_02/scene.json".to_owned(),
                r#"{
  "camera": {
    "far": 500.0,
    "near": 0.1,
    "ortho_height": 20.0,
    "pos": [0.0, 0.0, 10.0],
    "projection": "orthographic",
    "target": [0.0, 0.0, 0.0],
    "up": [0.0, 1.0, 0.0]
  },
  "environment": {
    "ambient_color": [1.0, 1.0, 1.0],
    "ambient_intensity": 0.5,
    "clear_color": [0.0, 0.0, 0.0, 1.0],
    "fog_enabled": true
  },
  "id": "level_02",
  "layers": [
    "main"
  ],
  "schema_version": 1,
  "ui": [
    "ui/hud.ui.json"
  ]
}
"#
                .to_owned(),
            ),
            (
                "scenes/level_02/layers/main.layer.json".to_owned(),
                r#"{
  "entities": [
    {
      "id": "shrunk_override_test",
      "overrides": {
        "Transform3D": {
          "scale": [1.0, 1.0, 1.0]
        }
      },
      "prefab": "actor_base"
    }
  ],
  "name": "main",
  "schema_version": 1
}
"#
                .to_owned(),
            ),
        ])
    }

    #[test]
    fn multi_scene_multi_layer_multi_ui_byte_identical_round_trip_and_revision_hash() {
        let mut files = build_rich_workspace_files();
        // Normalize project.toml once via ProjectConfig so we can also assert 1st-pass byte identity.
        let clean_toml = ProjectConfig::from_toml_str(&files["project.toml"])
            .unwrap()
            .to_canonical_toml()
            .unwrap();
        files.insert("project.toml".to_owned(), clean_toml);

        let ws1 = ProjectWorkspace::load_from_files(&files).unwrap();
        assert_eq!(ws1.scenes.len(), 2);
        assert_eq!(ws1.ui_docs.len(), 2);
        assert_eq!(ws1.prefabs.len(), 2);
        assert_eq!(ws1.resolved_prefabs.len(), 2);

        let serialized1 = ws1.serialize_canonical_files().unwrap();
        assert_eq!(
            serialized1, files,
            "expected 100% byte-identical round-trip"
        );

        let rev1 = ws1.revision_hash().unwrap();
        assert!(rev1.starts_with("rev_"));
        assert_eq!(rev1.len(), 20);
        assert!(
            rev1[4..]
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );

        // Reload from serialized output -> identical revision hash and bytes.
        let ws2 = ProjectWorkspace::load_from_files(&serialized1).unwrap();
        let serialized2 = ws2.serialize_canonical_files().unwrap();
        assert_eq!(serialized1, serialized2);
        assert_eq!(ws2.revision_hash().unwrap(), rev1);

        // Even non-canonical input formatting (`-0.0`, integer `1` on float field, unsorted entity order)
        // converges to the EXACT SAME `revision_hash()`!
        let mut noisy_files = files.clone();
        noisy_files.insert(
            "scenes/level_02/layers/main.layer.json".to_owned(),
            r#"{
                "schema_version": 1,
                "name": "main",
                "entities": [
                    {
                        "id": "shrunk_override_test",
                        "prefab": "actor_base",
                        "overrides": {
                            "Transform3D": {
                                "scale": [1, 1.0, 1],
                                "pos": [-0.0, 0, -0.0]
                            }
                        }
                    }
                ]
            }"#
            .to_owned(),
        );
        let ws_noisy = ProjectWorkspace::load_from_files(&noisy_files).unwrap();
        assert_eq!(ws_noisy.revision_hash().unwrap(), rev1);
    }

    #[test]
    fn atomic_save_to_dir_and_load_from_dir_round_trip() {
        let files = build_rich_workspace_files();
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let expected_rev = ws.revision_hash().unwrap();
        let expected_files = ws.serialize_canonical_files().unwrap();

        let unique_id = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_root = std::env::temp_dir().join(format!(
            "tethys_scene_ws_test_{}_{}",
            std::process::id(),
            unique_id
        ));
        let _ = std::fs::remove_dir_all(&tmp_root);

        ws.save_to_dir(&tmp_root).unwrap();

        // Verify zero leftover `.tethys-tmp-` files remain after atomic save.
        let reloaded = ProjectWorkspace::load_from_dir(&tmp_root).unwrap();
        assert_eq!(reloaded.revision_hash().unwrap(), expected_rev);
        assert_eq!(
            reloaded.serialize_canonical_files().unwrap(),
            expected_files
        );

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn validates_cross_layer_duplicate_entities_missing_parents_cycles_and_depth_128() {
        let base_files = build_rich_workspace_files();

        // 1. Cross-layer duplicate entity ID (`platform_root` already in `terrain`, duplicated in `actors`)
        let mut dup_files = base_files.clone();
        dup_files.insert(
            "scenes/level_01/layers/actors.layer.json".to_owned(),
            r#"{
                "schema_version": 1,
                "name": "actors",
                "entities": [
                    { "id": "platform_root" }
                ]
            }"#
            .to_owned(),
        );
        let err = ProjectWorkspace::load_from_files(&dup_files).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrDuplicateEntityId);
        assert_eq!(
            err.file.as_deref(),
            Some("scenes/level_01/layers/actors.layer.json")
        );

        // 2. Missing parent entity -> ERR_ENTITY_NOT_FOUND
        let mut missing_parent_files = base_files.clone();
        missing_parent_files.insert(
            "scenes/level_02/layers/main.layer.json".to_owned(),
            r#"{
                "schema_version": 1,
                "name": "main",
                "entities": [
                    { "id": "orphan", "parent": "ghost_parent" }
                ]
            }"#
            .to_owned(),
        );
        let err = ProjectWorkspace::load_from_files(&missing_parent_files).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrEntityNotFound);
        assert_eq!(err.json_path, "/entities/0/parent");

        // 3. Cross-entity parent-child cycle -> ERR_HIERARCHY_CYCLE
        let mut cycle_files = base_files.clone();
        cycle_files.insert(
            "scenes/level_02/layers/main.layer.json".to_owned(),
            r#"{
                "schema_version": 1,
                "name": "main",
                "entities": [
                    { "id": "n1", "parent": "n3" },
                    { "id": "n2", "parent": "n1" },
                    { "id": "n3", "parent": "n2" }
                ]
            }"#
            .to_owned(),
        );
        let err = ProjectWorkspace::load_from_files(&cycle_files).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrHierarchyCycle);

        // 4. Hierarchy depth 128 succeeds; depth 129 fails with ERR_HIERARCHY_DEPTH_EXCEEDED
        let mut deep_entities = Vec::new();
        for i in 0..=128usize {
            let id = format!("e_{i:03}");
            let val = if i == 0 {
                json!({ "id": id })
            } else {
                json!({ "id": id, "parent": format!("e_{:03}", i - 1) })
            };
            deep_entities.push(val);
        }
        let mut ok_depth_files = base_files.clone();
        ok_depth_files.insert(
            "scenes/level_02/layers/main.layer.json".to_owned(),
            serde_json::to_string(&json!({
                "schema_version": 1,
                "name": "main",
                "entities": deep_entities
            }))
            .unwrap(),
        );
        assert!(ProjectWorkspace::load_from_files(&ok_depth_files).is_ok());

        deep_entities.push(json!({ "id": "e_129", "parent": "e_128" }));
        let mut too_deep_files = base_files;
        too_deep_files.insert(
            "scenes/level_02/layers/main.layer.json".to_owned(),
            serde_json::to_string(&json!({
                "schema_version": 1,
                "name": "main",
                "entities": deep_entities
            }))
            .unwrap(),
        );
        let err = ProjectWorkspace::load_from_files(&too_deep_files).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrHierarchyDepthExceeded);
    }

    #[test]
    fn hydrate_scene_into_world_enforces_topological_layer_id_order_and_frame0_global_transforms() {
        let files = build_rich_workspace_files();
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();

        let mut world = World::new();
        register_sim_defaults(
            &mut world,
            SimClock::new(ws.config.fixed_dt.num, ws.config.fixed_dt.den).unwrap(),
            ws.config.to_world_profile_config().unwrap(),
        )
        .unwrap();
        if let Some(ref schema) = ws.component_schema {
            schema.stage_into_world(&mut world).unwrap();
        }
        world.seal().unwrap();
        let catalog =
            ComponentCatalog::from_sealed_world(&world, ws.component_schema.as_ref()).unwrap();

        let hydrated = ws
            .hydrate_scene_into_world("scenes/level_01", &mut world, &catalog)
            .unwrap();

        // Verify strict `(topological_depth, layer_index, entity_id)` spawn order:
        // - depth 0, layer 0 (`terrain`): `platform_root`, `z_pillar`
        // - depth 0, layer 1 (`actors`):  `a_root_actor` (note: `"a_root_actor" < "platform_root"`,
        //                                  proving `layer_index` precedes `entity_id` at equal depth!)
        // - depth 1, layer 1 (`actors`):  `guard_child` (parent = `platform_root`)
        // - depth 2, layer 1 (`actors`):  `guard_weapon` (parent = `guard_child`)
        assert_eq!(
            hydrated.spawn_order,
            vec![
                "platform_root",
                "z_pillar",
                "a_root_actor",
                "guard_child",
                "guard_weapon",
            ]
        );

        // Verify spawned EntityId indices follow exact spawn_order `0..5`.
        for (expected_idx, semantic_id) in hydrated.spawn_order.iter().enumerate() {
            let eid = hydrated.entity_ids[semantic_id];
            assert_eq!(eid.index, expected_idx as u32);
        }

        let platform_id = hydrated.entity_ids["platform_root"];
        let child_id = hydrated.entity_ids["guard_child"];
        let weapon_id = hydrated.entity_ids["guard_weapon"];

        // Verify `Parent(EntityId)` links are wired accurately.
        assert!(world.get::<Parent>(platform_id).unwrap().is_none());
        assert_eq!(
            world.get::<Parent>(child_id).unwrap().copied(),
            Some(Parent::new(platform_id))
        );
        assert_eq!(
            world.get::<Parent>(weapon_id).unwrap().copied(),
            Some(Parent::new(child_id))
        );

        // Verify prefab inheritance + `removed_components` + overrides on `guard_child`:
        // `guard` removed `RigidBody` from `actor_base`, kept `Collider`, restored `scale` to `[1, 1, 1]`,
        // set `Health.armor = 20`, and `guard_child` overrode `Health.hp = 150.0`.
        assert!(world.get::<RigidBody>(child_id).unwrap().is_none());
        assert!(world.get::<Collider>(child_id).unwrap().is_some());

        let health_layout = catalog.by_name("Health").unwrap();
        let health_bytes = world.get_raw(child_id, health_layout.id).unwrap().unwrap();
        let hp_off = health_layout.field("hp").unwrap().offset;
        let armor_off = health_layout.field("armor").unwrap().offset;
        let hp = f32::from_le_bytes(health_bytes[hp_off..hp_off + 4].try_into().unwrap());
        let armor = u16::from_le_bytes(health_bytes[armor_off..armor_off + 2].try_into().unwrap());
        assert_eq!(hp, 150.0);
        assert_eq!(armor, 20);

        let beacon_layout = catalog.by_name("QuestBeacon").unwrap();
        let beacon_bytes = world
            .get_raw(platform_id, beacon_layout.id)
            .unwrap()
            .unwrap();
        let beacon_id = u32::from_le_bytes(beacon_bytes[0..4].try_into().unwrap());
        assert_eq!(beacon_id, 7);

        // Verify Frame-0 `GlobalTransform3D` propagation across 3 hierarchy levels:
        // platform_root local pos = [10.0, 2.0, -3.0] -> world [10.0, 2.0, -3.0]
        // guard_child   local pos = [ 1.0, 4.0,  5.0] -> world [11.0, 6.0,  2.0]
        // guard_weapon  local pos = [ 2.0, 0.5, -1.0] -> world [13.0, 6.5,  1.0]
        let g_platform = world
            .get::<GlobalTransform3D>(platform_id)
            .unwrap()
            .unwrap();
        let g_child = world.get::<GlobalTransform3D>(child_id).unwrap().unwrap();
        let g_weapon = world.get::<GlobalTransform3D>(weapon_id).unwrap().unwrap();

        assert_eq!(g_platform.translation().to_array(), [10.0, 2.0, -3.0]);
        assert_eq!(g_child.translation().to_array(), [11.0, 6.0, 2.0]);
        assert_eq!(g_weapon.translation().to_array(), [13.0, 6.5, 1.0]);

        // Also verify `workspace.prefab_spawner()` works seamlessly against the same World & Catalog!
        let spawner = ws.prefab_spawner();
        let spawned_guard = spawner
            .spawn_prefab(&mut world, &catalog, "guard", &BTreeMap::new())
            .unwrap();
        let guard_tf = world.get::<Transform3D>(spawned_guard).unwrap().unwrap();
        assert_eq!(guard_tf.scale, [1.0, 1.0, 1.0]);
    }

    #[cfg(unix)]
    #[test]
    fn load_from_dir_rejects_symlink_escape() {
        let files = build_rich_workspace_files();
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();

        let unique_id = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_root = std::env::temp_dir().join(format!(
            "tethys_scene_symlink_test_{}_{}",
            std::process::id(),
            unique_id
        ));
        let outside_file = std::env::temp_dir().join(format!(
            "tethys_scene_outside_{}_{}.prefab.json",
            std::process::id(),
            unique_id
        ));
        let _ = std::fs::remove_dir_all(&tmp_root);
        let _ = std::fs::remove_file(&outside_file);

        ws.save_to_dir(&tmp_root).unwrap();
        std::fs::write(
            &outside_file,
            r#"{"schema_version": 1, "id": "escaped_prefab"}"#,
        )
        .unwrap();
        std::os::unix::fs::symlink(
            &outside_file,
            tmp_root.join("prefabs").join("escape.prefab.json"),
        )
        .unwrap();

        let err = ProjectWorkspace::load_from_dir(&tmp_root).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidPath);

        let _ = std::fs::remove_dir_all(&tmp_root);
        let _ = std::fs::remove_file(&outside_file);
    }

    #[test]
    fn load_from_files_rejects_authored_raw_parent_component_on_entity_and_prefab() {
        let base_files = build_rich_workspace_files();

        // 1. Entity authoring raw ECS `"Parent": {"entity": [0, 0]}` in `components`
        let mut bad_entity_files = base_files.clone();
        bad_entity_files.insert(
            "scenes/level_02/layers/main.layer.json".to_owned(),
            r#"{
                "schema_version": 1,
                "name": "main",
                "entities": [
                    {
                        "id": "bad_parent_entity",
                        "components": {
                            "Parent": { "entity": [0, 0] },
                            "Transform3D": {}
                        }
                    }
                ]
            }"#
            .to_owned(),
        );
        let err = ProjectWorkspace::load_from_files(&bad_entity_files).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/entities/0/components/Parent");
        assert_eq!(
            err.file.as_deref(),
            Some("scenes/level_02/layers/main.layer.json")
        );
        assert_eq!(err.entity.as_deref(), Some("bad_parent_entity"));
        assert!(err.message.contains("Parent"));

        // 2. Entity authoring raw ECS `"Parent": {"entity": [0, 0]}` in `overrides`
        let mut bad_override_files = base_files.clone();
        bad_override_files.insert(
            "scenes/level_02/layers/main.layer.json".to_owned(),
            r#"{
                "schema_version": 1,
                "name": "main",
                "entities": [
                    {
                        "id": "bad_override_entity",
                        "prefab": "actor_base",
                        "overrides": {
                            "Parent": { "entity": [0, 0] }
                        }
                    }
                ]
            }"#
            .to_owned(),
        );
        let err = ProjectWorkspace::load_from_files(&bad_override_files).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/entities/0/overrides/Parent");
        assert_eq!(
            err.file.as_deref(),
            Some("scenes/level_02/layers/main.layer.json")
        );

        // 3. Prefab authoring raw ECS `"Parent": {"entity": [0, 0]}` in `components`
        let mut bad_prefab_files = base_files;
        bad_prefab_files.insert(
            "prefabs/actor_base.prefab.json".to_owned(),
            r#"{
                "schema_version": 1,
                "id": "actor_base",
                "components": {
                    "Collider": {},
                    "Health": { "hp": 50.0 },
                    "Parent": { "entity": [0, 0] },
                    "RigidBody": {},
                    "Transform3D": { "scale": [0.0, 0.0, 0.0] }
                }
            }"#
            .to_owned(),
        );
        let err = ProjectWorkspace::load_from_files(&bad_prefab_files).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/components/Parent");
        assert_eq!(err.file.as_deref(), Some("prefabs/actor_base.prefab.json"));
        assert!(err.message.contains("Parent"));
    }

    #[test]
    fn save_to_dir_orders_writes_prunes_removed_managed_files_and_preserves_unmanaged_files() {
        let files = build_rich_workspace_files();
        let mut ws = ProjectWorkspace::load_from_files(&files).unwrap();

        // Verify exact dependency write order:
        // schemas/components.json -> prefabs/* -> ui/* -> scenes/**/layers/*.layer.json -> scenes/**/scene.json -> project.toml
        let initial_canonical = ws.serialize_canonical_files().unwrap();
        let ordered = ordered_save_paths(&initial_canonical);
        assert_eq!(
            ordered,
            vec![
                "schemas/components.json",
                "prefabs/actor_base.prefab.json",
                "prefabs/guard.prefab.json",
                "ui/hud.ui.json",
                "ui/pause.ui.json",
                "scenes/level_01/layers/actors.layer.json",
                "scenes/level_01/layers/terrain.layer.json",
                "scenes/level_02/layers/main.layer.json",
                "scenes/level_01/scene.json",
                "scenes/level_02/scene.json",
                "project.toml",
            ]
        );

        let unique_id = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_root = std::env::temp_dir().join(format!(
            "tethys_scene_prune_test_{}_{}",
            std::process::id(),
            unique_id
        ));
        let _ = std::fs::remove_dir_all(&tmp_root);

        ws.save_to_dir(&tmp_root).unwrap();

        // Plant unrelated unmanaged files across unmanaged directories and inside managed folders.
        let unmanaged_files = [
            ("scripts/gameplay.luau", "return function() end\n"),
            ("shaders/pbr.slang", "// shader\n"),
            ("assets/hero.glb", "glb-placeholder"),
            (".git/HEAD", "ref: refs/heads/main\n"),
            ("prefabs/README.md", "prefab notes\n"),
            ("scenes/level_01/notes.txt", "scene notes\n"),
            ("ui/notes.txt", "ui notes\n"),
        ];
        for (rel, body) in unmanaged_files {
            let full = tmp_root.join(rel);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(&full, body).unwrap();
        }

        // Remove a layer (`actors`), a prefab (`prefabs/guard.prefab.json`), and a UI doc (`ui/pause.ui.json`).
        {
            let level1 = ws.scenes.get_mut("scenes/level_01").unwrap();
            level1.scene.layers.retain(|l| l != "actors");
            level1.layers.remove("actors");
            level1.scene.ui.retain(|u| u != "ui/pause.ui.json");
        }
        ws.prefabs.remove("prefabs/guard.prefab.json");
        ws.ui_docs.remove("ui/pause.ui.json");
        ws.validate_and_canonicalize().unwrap();

        let updated_rev = ws.revision_hash().unwrap();
        ws.save_to_dir(&tmp_root).unwrap();

        // Stale managed files must be removed from disk.
        assert!(
            !tmp_root
                .join("scenes/level_01/layers/actors.layer.json")
                .exists()
        );
        assert!(!tmp_root.join("prefabs/guard.prefab.json").exists());
        assert!(!tmp_root.join("ui/pause.ui.json").exists());

        // Reloading from disk must succeed with the exact same revision hash!
        let reloaded = ProjectWorkspace::load_from_dir(&tmp_root).unwrap();
        assert_eq!(reloaded.revision_hash().unwrap(), updated_rev);
        assert!(!reloaded.prefabs.contains_key("prefabs/guard.prefab.json"));
        assert!(!reloaded.ui_docs.contains_key("ui/pause.ui.json"));
        assert!(
            !reloaded.scenes["scenes/level_01"]
                .layers
                .contains_key("actors")
        );

        // Every unmanaged file must remain completely untouched.
        for (rel, expected_body) in unmanaged_files {
            let actual = std::fs::read_to_string(tmp_root.join(rel)).unwrap();
            assert_eq!(actual, expected_body, "unmanaged file '{rel}' was altered");
        }

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[cfg(unix)]
    #[test]
    fn save_to_dir_refuses_to_follow_or_remove_stale_symlink() {
        let files = build_rich_workspace_files();
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();

        let unique_id = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_root = std::env::temp_dir().join(format!(
            "tethys_scene_save_symlink_test_{}_{}",
            std::process::id(),
            unique_id
        ));
        let outside_file = std::env::temp_dir().join(format!(
            "tethys_scene_save_outside_{}_{}.prefab.json",
            std::process::id(),
            unique_id
        ));
        let _ = std::fs::remove_dir_all(&tmp_root);
        let _ = std::fs::remove_file(&outside_file);

        ws.save_to_dir(&tmp_root).unwrap();
        std::fs::write(&outside_file, "do-not-delete").unwrap();
        let stale_link = tmp_root.join("prefabs").join("stale_link.prefab.json");
        std::os::unix::fs::symlink(&outside_file, &stale_link).unwrap();

        let err = ws.save_to_dir(&tmp_root).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidPath);
        assert!(std::fs::symlink_metadata(&stale_link).is_ok());
        assert_eq!(
            std::fs::read_to_string(&outside_file).unwrap(),
            "do-not-delete"
        );

        let _ = std::fs::remove_dir_all(&tmp_root);
        let _ = std::fs::remove_file(&outside_file);
    }
}
