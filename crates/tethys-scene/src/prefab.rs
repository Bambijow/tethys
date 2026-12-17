//! Prefab single-inheritance resolution, Rev 1 parent-baseline differential override minimization,
//! and pre-baked hot-path [`ScenePrefabSpawner`] (`tethys_script::PrefabSpawner`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tethys_ecs::{ComponentId, EntityId, SimComponent, World};
use tethys_script::{
    ComponentCatalog, ComponentOverrideMap, PrefabSpawner, PreparedSpawn, ScriptError, ScriptResult,
};
use tethys_sim::Parent;

use crate::error::{
    SceneError, SceneErrorCode, SceneResult, derived_parent_component_error, join_json_pointer,
};
use crate::model::{
    ComponentMap, EntityAssetBindings, EntitySpec, MAX_PREFAB_DEPTH, PREFAB_SCHEMA_VERSION,
    PrefabDocument, validate_prefab_ref, validate_semantic_id,
};
use crate::registry::ComponentTypeRegistry;

/// Flat, fully materialized prefab template with `extends` inheritance resolved,
/// `removed_components` applied, and every present component populated with all canonical field
/// values from [`ComponentTypeRegistry`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedPrefab {
    /// Canonical workspace-relative path key of this prefab (e.g. `"prefabs/enemy.prefab.json"`).
    pub path: String,
    /// Semantic prefab identifier (`PrefabDocument::id`).
    pub id: String,
    /// Ordered inheritance chain of prefab path keys from root ancestor (`[0]`) to `self.path`.
    pub inheritance_chain: Vec<String>,
    /// Fully materialized component -> field -> canonical JSON value map.
    pub components: ComponentMap,
    /// Inherited and path-normalized entity asset bindings.
    #[serde(default, skip_serializing_if = "EntityAssetBindings::is_empty")]
    pub assets: EntityAssetBindings,
}

/// Flat, fully materialized scene entity with prefab inheritance, component removals, field
/// overrides, and all component defaults from [`ComponentTypeRegistry`] applied.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedEntity {
    /// Scene-unique semantic entity identifier.
    pub id: String,
    /// Semantic name of the layer containing this entity.
    pub layer: String,
    /// Optional semantic identifier of this entity's parent entity.
    pub parent: Option<String>,
    /// Canonical path key of the instantiated prefab, if any.
    pub prefab: Option<String>,
    /// Fully materialized component -> field -> canonical JSON value map.
    pub components: ComponentMap,
    /// Inherited, overridden, and path-normalized entity asset bindings.
    #[serde(default, skip_serializing_if = "EntityAssetBindings::is_empty")]
    pub assets: EntityAssetBindings,
}

/// Deterministic lookup index mapping uniquely occurring semantic prefab IDs to their canonical
/// path keys, while tracking colliding IDs for diagnostic hints.
struct PrefabIdIndex<'a> {
    unique: BTreeMap<&'a str, &'a str>,
    ambiguous: BTreeMap<&'a str, Vec<&'a str>>,
}

impl<'a> PrefabIdIndex<'a> {
    fn from_documents(prefabs: &'a BTreeMap<String, PrefabDocument>) -> Self {
        let mut counts: BTreeMap<&'a str, Vec<&'a str>> = BTreeMap::new();
        for (path, doc) in prefabs {
            counts
                .entry(doc.id.as_str())
                .or_default()
                .push(path.as_str());
        }
        Self::from_grouped(counts)
    }

    fn from_resolved(resolved_prefabs: &'a BTreeMap<String, ResolvedPrefab>) -> Self {
        let mut counts: BTreeMap<&'a str, Vec<&'a str>> = BTreeMap::new();
        for (path, resolved) in resolved_prefabs {
            counts
                .entry(resolved.id.as_str())
                .or_default()
                .push(path.as_str());
        }
        Self::from_grouped(counts)
    }

    fn from_grouped(grouped: BTreeMap<&'a str, Vec<&'a str>>) -> Self {
        let mut unique = BTreeMap::new();
        let mut ambiguous = BTreeMap::new();
        for (id, paths) in grouped {
            if paths.len() == 1 {
                unique.insert(id, paths[0]);
            } else if paths.len() > 1 {
                ambiguous.insert(id, paths);
            }
        }
        Self { unique, ambiguous }
    }

    fn resolve_document<'b>(
        &self,
        reference: &str,
        prefabs: &'b BTreeMap<String, PrefabDocument>,
    ) -> Result<(&'b str, &'b PrefabDocument), Option<String>> {
        if let Some((path, doc)) = prefabs.get_key_value(reference) {
            return Ok((path.as_str(), doc));
        }
        if let Some(&path) = self.unique.get(reference) {
            if let Some((k, doc)) = prefabs.get_key_value(path) {
                return Ok((k.as_str(), doc));
            }
        }
        if let Some(paths) = self.ambiguous.get(reference) {
            return Err(Some(format!(
                "prefab id '{reference}' is ambiguous across {}; reference by explicit relative path instead",
                paths.join(", ")
            )));
        }
        Err(None)
    }

    fn resolve_resolved<'b>(
        &self,
        reference: &str,
        resolved_prefabs: &'b BTreeMap<String, ResolvedPrefab>,
    ) -> Result<&'b ResolvedPrefab, Option<String>> {
        if let Some(resolved) = resolved_prefabs.get(reference) {
            return Ok(resolved);
        }
        if let Some(&path) = self.unique.get(reference) {
            if let Some(resolved) = resolved_prefabs.get(path) {
                return Ok(resolved);
            }
        }
        if let Some(paths) = self.ambiguous.get(reference) {
            return Err(Some(format!(
                "prefab id '{reference}' is ambiguous across {}; reference by explicit relative path instead",
                paths.join(", ")
            )));
        }
        Err(None)
    }
}

/// Looks up a [`ResolvedPrefab`] in `resolved_prefabs` by exact relative path key or uniquely
/// indexed semantic `id`.
pub fn lookup_resolved_prefab<'a>(
    prefab_ref: &str,
    resolved_prefabs: &'a BTreeMap<String, ResolvedPrefab>,
) -> Option<&'a ResolvedPrefab> {
    if let Some(found) = resolved_prefabs.get(prefab_ref) {
        return Some(found);
    }
    let index = PrefabIdIndex::from_resolved(resolved_prefabs);
    index.resolve_resolved(prefab_ref, resolved_prefabs).ok()
}

/// Resolves a single prefab (identified by relative path key or uniquely indexed semantic `id`)
/// into a flat, fully default-expanded [`ResolvedPrefab`].
///
/// Enforces:
/// - Acyclic `extends` chains ([`SceneErrorCode::ErrPrefabCycle`] at `"/extends"`).
/// - [`MAX_PREFAB_DEPTH`] limit ([`SceneErrorCode::ErrPrefabDepthExceeded`] at `"/extends"`).
/// - Parent prefab existence ([`SceneErrorCode::ErrPrefabNotFound`] at `"/extends"`).
/// - Non-stale `removed_components` ([`SceneErrorCode::ErrUnknownComponent`] /
///   [`SceneErrorCode::ErrComponentNotPresent`] at `"/removed_components"`).
/// - Full POD field validation and numeric canonicalization via [`ComponentTypeRegistry`].
pub fn resolve_prefab(
    prefab_path: &str,
    prefabs: &BTreeMap<String, PrefabDocument>,
    registry: &ComponentTypeRegistry,
) -> SceneResult<ResolvedPrefab> {
    let id_index = PrefabIdIndex::from_documents(prefabs);
    resolve_prefab_with_index(prefab_path, prefabs, &id_index, registry)
}

/// Resolves and pre-bakes all prefabs in `prefabs` into a deterministic `path -> ResolvedPrefab`
/// map.
pub fn resolve_all_prefabs(
    prefabs: &BTreeMap<String, PrefabDocument>,
    registry: &ComponentTypeRegistry,
) -> SceneResult<BTreeMap<String, ResolvedPrefab>> {
    let id_index = PrefabIdIndex::from_documents(prefabs);
    let mut out = BTreeMap::new();
    for path in prefabs.keys() {
        let resolved = resolve_prefab_with_index(path, prefabs, &id_index, registry)?;
        out.insert(path.clone(), resolved);
    }
    Ok(out)
}

fn resolve_prefab_with_index(
    prefab_ref: &str,
    prefabs: &BTreeMap<String, PrefabDocument>,
    id_index: &PrefabIdIndex<'_>,
    registry: &ComponentTypeRegistry,
) -> SceneResult<ResolvedPrefab> {
    let (start_path, start_doc) = match id_index.resolve_document(prefab_ref, prefabs) {
        Ok(pair) => pair,
        Err(hint) => {
            let mut err = SceneError::new(
                SceneErrorCode::ErrPrefabNotFound,
                "",
                format!("prefab '{prefab_ref}' not found"),
            );
            if let Some(h) = hint {
                err = err.with_hint(h);
            }
            return Err(err);
        }
    };

    // Walk `extends` from `start_path` upward to root ancestor, detecting cycles and depth > 32.
    let mut chain_derived_to_root: Vec<&str> = vec![start_path];
    let mut visited: BTreeMap<&str, usize> = BTreeMap::from([(start_path, 0usize)]);
    let mut cur_path = start_path;
    let mut cur_doc = start_doc;

    loop {
        validate_prefab_header(cur_doc, cur_path)?;

        let Some(parent_ref) = cur_doc.extends.as_deref() else {
            if !cur_doc.removed_components.is_empty() {
                return Err(SceneError::new(
                    SceneErrorCode::ErrSchemaValidation,
                    "/removed_components",
                    format!(
                        "prefab '{}' cannot specify 'removed_components' without 'extends'",
                        cur_doc.id
                    ),
                )
                .with_file(cur_path));
            }
            break;
        };

        validate_prefab_ref(parent_ref, "/extends").map_err(|e| e.with_file(cur_path))?;

        // Direct self-cycle check (`extends == id` or `extends == path`) even before index lookup
        // so duplicate-ID edge cases cannot mask a self-cycle as ambiguous/not-found.
        if parent_ref == cur_doc.id || parent_ref == cur_path {
            let mut cycle = chain_derived_to_root.clone();
            cycle.push(cur_path);
            return Err(SceneError::new(
                SceneErrorCode::ErrPrefabCycle,
                "/extends",
                format!("prefab inheritance cycle detected: {}", cycle.join(" -> ")),
            )
            .with_file(start_path));
        }

        let (parent_path, parent_doc) = match id_index.resolve_document(parent_ref, prefabs) {
            Ok(pair) => pair,
            Err(hint) => {
                let mut err = SceneError::new(
                    SceneErrorCode::ErrPrefabNotFound,
                    "/extends",
                    format!(
                        "parent prefab '{parent_ref}' extended by '{}' not found",
                        cur_doc.id
                    ),
                )
                .with_file(cur_path);
                if let Some(h) = hint {
                    err = err.with_hint(h);
                }
                return Err(err);
            }
        };

        if visited.contains_key(parent_path) {
            let mut cycle = chain_derived_to_root.clone();
            cycle.push(parent_path);
            return Err(SceneError::new(
                SceneErrorCode::ErrPrefabCycle,
                "/extends",
                format!("prefab inheritance cycle detected: {}", cycle.join(" -> ")),
            )
            .with_file(start_path));
        }

        let hops = chain_derived_to_root.len();
        if hops > MAX_PREFAB_DEPTH {
            return Err(SceneError::new(
                SceneErrorCode::ErrPrefabDepthExceeded,
                "/extends",
                format!(
                    "prefab inheritance depth ({hops}) exceeded maximum limit ({MAX_PREFAB_DEPTH})"
                ),
            )
            .with_file(start_path));
        }

        visited.insert(parent_path, hops);
        chain_derived_to_root.push(parent_path);
        cur_path = parent_path;
        cur_doc = parent_doc;
    }

    // Materialize from root ancestor down to `start_path`.
    let mut inheritance_chain: Vec<String> = Vec::with_capacity(chain_derived_to_root.len());
    let mut materialized = ComponentMap::new();
    let mut materialized_assets = EntityAssetBindings::default();

    for (step_idx, &step_path) in chain_derived_to_root.iter().rev().enumerate() {
        let doc = &prefabs[step_path];
        inheritance_chain.push(step_path.to_owned());

        if step_idx > 0 {
            apply_removed_components(
                &mut materialized,
                &doc.removed_components,
                "/removed_components",
                registry,
            )
            .map_err(|e| e.with_file(step_path))?;
        }

        reject_derived_parent_in_map(&doc.components, "/components")
            .map_err(|e| e.with_file(step_path))?;

        let canonical_overrides = registry
            .validate_and_canonicalize_component_map(&doc.components, "/components")
            .map_err(|e| e.with_file(step_path))?;

        layer_components_onto_materialized(&mut materialized, canonical_overrides, registry)
            .map_err(|e| e.with_file(step_path))?;

        if !doc.assets.is_empty() {
            let clean_assets = doc
                .assets
                .validate_and_canonicalize("/assets")
                .map_err(|e| e.with_file(step_path))?;
            materialized_assets =
                EntityAssetBindings::inherit_from(&materialized_assets, &clean_assets);
        }
    }

    Ok(ResolvedPrefab {
        path: start_path.to_owned(),
        id: start_doc.id.clone(),
        inheritance_chain,
        components: materialized,
        assets: materialized_assets,
    })
}

fn validate_prefab_header(doc: &PrefabDocument, file_path: &str) -> SceneResult<()> {
    if doc.schema_version != PREFAB_SCHEMA_VERSION {
        return Err(SceneError::new(
            SceneErrorCode::ErrUnsupportedSchemaVersion,
            "/schema_version",
            format!(
                "unsupported prefab schema_version {} (expected {PREFAB_SCHEMA_VERSION})",
                doc.schema_version
            ),
        )
        .with_file(file_path));
    }
    validate_semantic_id(&doc.id, "/id").map_err(|e| e.with_file(file_path))?;
    Ok(())
}

fn reject_derived_parent_in_map(
    components: &ComponentMap,
    base_json_path: &str,
) -> SceneResult<()> {
    if components.contains_key(Parent::NAME) {
        return Err(derived_parent_component_error(join_json_pointer(
            base_json_path,
            Parent::NAME,
        )));
    }
    Ok(())
}

fn reject_derived_parent_in_removed(
    removed_components: &BTreeSet<String>,
    removed_base_path: &str,
) -> SceneResult<()> {
    if removed_components.contains(Parent::NAME) {
        return Err(derived_parent_component_error(removed_base_path));
    }
    Ok(())
}

fn apply_removed_components(
    materialized: &mut ComponentMap,
    removed_components: &BTreeSet<String>,
    removed_base_path: &str,
    registry: &ComponentTypeRegistry,
) -> SceneResult<()> {
    reject_derived_parent_in_removed(removed_components, removed_base_path)?;
    for comp_name in removed_components {
        if registry.get(comp_name).is_none() {
            return Err(SceneError::new(
                SceneErrorCode::ErrUnknownComponent,
                removed_base_path,
                format!("unknown component '{comp_name}' in removed_components"),
            )
            .with_hint(registry.known_components_hint()));
        }
        if !materialized.contains_key(comp_name) {
            return Err(SceneError::new(
                SceneErrorCode::ErrComponentNotPresent,
                removed_base_path,
                format!(
                    "cannot remove component '{comp_name}': component is not present on parent prefab"
                ),
            ));
        }
        materialized.remove(comp_name);
    }
    Ok(())
}

fn layer_components_onto_materialized(
    materialized: &mut ComponentMap,
    canonical_overrides: ComponentMap,
    registry: &ComponentTypeRegistry,
) -> SceneResult<()> {
    for (comp_name, field_overrides) in canonical_overrides {
        if let Some(existing) = materialized.get_mut(&comp_name) {
            for (field_name, val) in field_overrides {
                existing.insert(field_name, val);
            }
        } else {
            let mut full_fields = registry.default_component_json(&comp_name)?;
            for (field_name, val) in field_overrides {
                full_fields.insert(field_name, val);
            }
            materialized.insert(comp_name, full_fields);
        }
    }
    Ok(())
}

/// Resolves a scene [`EntitySpec`] into a flat, fully default-expanded [`ResolvedEntity`] against
/// `resolved_prefabs` and `registry`.
pub fn resolve_entity(
    entity: &EntitySpec,
    layer: &str,
    resolved_prefabs: &BTreeMap<String, ResolvedPrefab>,
    registry: &ComponentTypeRegistry,
) -> SceneResult<ResolvedEntity> {
    resolve_entity_at_path(entity, layer, "", resolved_prefabs, registry)
}

/// Resolves a scene [`EntitySpec`] at RFC 6901 `base_json_path` (e.g. `"/entities/0"`) into a
/// flat, fully default-expanded [`ResolvedEntity`].
pub fn resolve_entity_at_path(
    entity: &EntitySpec,
    layer: &str,
    base_json_path: &str,
    resolved_prefabs: &BTreeMap<String, ResolvedPrefab>,
    registry: &ComponentTypeRegistry,
) -> SceneResult<ResolvedEntity> {
    entity
        .validate_invariants(base_json_path)
        .map_err(|e| e.with_entity_if_absent(&entity.id))?;

    let clean_entity_assets = if entity.assets.is_empty() {
        EntityAssetBindings::default()
    } else {
        entity
            .assets
            .validate_and_canonicalize(&join_json_pointer(base_json_path, "assets"))
            .map_err(|e| e.with_entity_if_absent(&entity.id))?
    };

    let mut materialized = ComponentMap::new();
    let (resolved_prefab_path, resolved_assets) = if let Some(prefab_ref) = &entity.prefab {
        let id_index = PrefabIdIndex::from_resolved(resolved_prefabs);
        let parent_prefab = match id_index.resolve_resolved(prefab_ref, resolved_prefabs) {
            Ok(p) => p,
            Err(hint) => {
                let mut err = SceneError::new(
                    SceneErrorCode::ErrPrefabNotFound,
                    join_json_pointer(base_json_path, "prefab"),
                    format!(
                        "prefab '{prefab_ref}' referenced by entity '{}' not found",
                        entity.id
                    ),
                )
                .with_entity(entity.id.clone());
                if let Some(h) = hint {
                    err = err.with_hint(h);
                }
                return Err(err);
            }
        };

        materialized.clone_from(&parent_prefab.components);

        let removed_path = join_json_pointer(base_json_path, "removed_components");
        apply_removed_components(
            &mut materialized,
            &entity.removed_components,
            &removed_path,
            registry,
        )
        .map_err(|e| e.with_entity_if_absent(&entity.id))?;

        let overrides_path = join_json_pointer(base_json_path, "overrides");
        reject_derived_parent_in_map(&entity.overrides, &overrides_path)
            .map_err(|e| e.with_entity_if_absent(&entity.id))?;
        let canonical_overrides = registry
            .validate_and_canonicalize_component_map(&entity.overrides, &overrides_path)
            .map_err(|e| e.with_entity_if_absent(&entity.id))?;

        layer_components_onto_materialized(&mut materialized, canonical_overrides, registry)
            .map_err(|e| e.with_entity_if_absent(&entity.id))?;

        if materialized.contains_key(Parent::NAME) {
            return Err(derived_parent_component_error(join_json_pointer(
                base_json_path,
                "prefab",
            ))
            .with_entity_if_absent(&entity.id));
        }

        let merged_assets =
            EntityAssetBindings::inherit_from(&parent_prefab.assets, &clean_entity_assets);
        (Some(parent_prefab.path.clone()), merged_assets)
    } else {
        let comps_path = join_json_pointer(base_json_path, "components");
        reject_derived_parent_in_map(&entity.components, &comps_path)
            .map_err(|e| e.with_entity_if_absent(&entity.id))?;
        let canonical_comps = registry
            .validate_and_canonicalize_component_map(&entity.components, &comps_path)
            .map_err(|e| e.with_entity_if_absent(&entity.id))?;

        layer_components_onto_materialized(&mut materialized, canonical_comps, registry)
            .map_err(|e| e.with_entity_if_absent(&entity.id))?;

        let resolved_standalone_assets = EntityAssetBindings::inherit_from(
            &EntityAssetBindings::default(),
            &clean_entity_assets,
        );
        (None, resolved_standalone_assets)
    };

    Ok(ResolvedEntity {
        id: entity.id.clone(),
        layer: layer.to_owned(),
        parent: entity.parent.clone(),
        prefab: resolved_prefab_path,
        components: materialized,
        assets: resolved_assets,
    })
}

/// Computes the Rev 1 parent-baseline differential representation `(minimized_map, minimized_removed)`
/// from a fully materialized `target` component map and an optional materialized `parent` prefab
/// component map.
fn diff_against_baseline(
    target: &ComponentMap,
    parent: Option<&ComponentMap>,
    registry: &ComponentTypeRegistry,
) -> SceneResult<(ComponentMap, BTreeSet<String>)> {
    let mut min_map = ComponentMap::new();
    let mut min_removed = BTreeSet::new();

    if let Some(parent_comps) = parent {
        for parent_comp_name in parent_comps.keys() {
            if !target.contains_key(parent_comp_name) {
                min_removed.insert(parent_comp_name.clone());
            }
        }
    }

    for (comp_name, full_fields) in target {
        let comp_spec = registry.get(comp_name).ok_or_else(|| {
            SceneError::new(
                SceneErrorCode::ErrUnknownComponent,
                "",
                format!("unknown component '{comp_name}'"),
            )
            .with_hint(registry.known_components_hint())
        })?;

        if let Some(parent_fields) = parent.and_then(|p| p.get(comp_name)) {
            // Inherited component: compare STRICTLY against the resolved parent prefab's field
            // values (NEVER against global schema defaults!). If every field matches the parent,
            // omit the component key completely.
            let mut diff_fields = BTreeMap::new();
            for (field_name, field_val) in full_fields {
                let baseline_val = parent_fields.get(field_name).or_else(|| {
                    comp_spec
                        .fields
                        .get(field_name)
                        .map(|spec| &spec.default_json)
                });
                if baseline_val != Some(field_val) {
                    diff_fields.insert(field_name.clone(), field_val.clone());
                }
            }
            if !diff_fields.is_empty() {
                min_map.insert(comp_name.clone(), diff_fields);
            }
        } else {
            // Standalone entity, root prefab, or component newly added on top of parent prefab:
            // omit fields equal to global schema defaults, but preserve `{}` if all fields match
            // defaults so component presence is never lost.
            let mut non_default_fields = BTreeMap::new();
            for (field_name, field_val) in full_fields {
                let default_val = comp_spec
                    .fields
                    .get(field_name)
                    .map(|spec| &spec.default_json);
                if default_val != Some(field_val) {
                    non_default_fields.insert(field_name.clone(), field_val.clone());
                }
            }
            min_map.insert(comp_name.clone(), non_default_fields);
        }
    }

    Ok((min_map, min_removed))
}

/// Validates, numerically canonicalizes, and minimizes a [`PrefabDocument`] using Rev 1
/// parent-baseline differential override minimization.
///
/// - For root prefabs (`extends: None`), omits fields equal to [`ComponentTypeRegistry`] global
///   defaults while preserving `{}` for all-default components.
/// - For derived prefabs (`extends: Some(_)`), compares inherited components strictly against the
///   resolved parent prefab in `resolved_prefabs` (retaining overrides back to global defaults when
///   the parent prefab set a non-default value, and omitting inherited components whose fields all
///   match the parent).
pub fn minimize_prefab(
    prefab: &PrefabDocument,
    resolved_prefabs: &BTreeMap<String, ResolvedPrefab>,
    registry: &ComponentTypeRegistry,
) -> SceneResult<PrefabDocument> {
    prefab.validate_invariants()?;

    if let Some(parent_ref) = &prefab.extends {
        let id_index = PrefabIdIndex::from_resolved(resolved_prefabs);
        let parent_resolved = match id_index.resolve_resolved(parent_ref, resolved_prefabs) {
            Ok(p) => p,
            Err(hint) => {
                let mut err = SceneError::new(
                    SceneErrorCode::ErrPrefabNotFound,
                    "/extends",
                    format!(
                        "parent prefab '{parent_ref}' extended by '{}' not found",
                        prefab.id
                    ),
                );
                if let Some(h) = hint {
                    err = err.with_hint(h);
                }
                return Err(err);
            }
        };

        // Materialize this derived prefab against `parent_resolved` to validate `removed_components`
        // and canonicalize all field values before computing the exact parent-baseline diff.
        let mut materialized = parent_resolved.components.clone();
        apply_removed_components(
            &mut materialized,
            &prefab.removed_components,
            "/removed_components",
            registry,
        )?;
        reject_derived_parent_in_map(&prefab.components, "/components")?;
        let canonical_comps =
            registry.validate_and_canonicalize_component_map(&prefab.components, "/components")?;
        layer_components_onto_materialized(&mut materialized, canonical_comps, registry)?;

        let clean_assets = if prefab.assets.is_empty() {
            EntityAssetBindings::default()
        } else {
            prefab
                .assets
                .validate_and_canonicalize("/assets")?
                .minimize_against_parent(None)
        };
        let merged_assets =
            EntityAssetBindings::inherit_from(&parent_resolved.assets, &clean_assets);
        let min_assets = merged_assets.minimize_against_parent(Some(&parent_resolved.assets));

        let (min_components, min_removed) =
            diff_against_baseline(&materialized, Some(&parent_resolved.components), registry)?;

        Ok(PrefabDocument {
            schema_version: prefab.schema_version,
            id: prefab.id.clone(),
            extends: prefab.extends.clone(),
            components: min_components,
            removed_components: min_removed,
            assets: min_assets,
        })
    } else {
        let mut materialized = ComponentMap::new();
        reject_derived_parent_in_map(&prefab.components, "/components")?;
        let canonical_comps =
            registry.validate_and_canonicalize_component_map(&prefab.components, "/components")?;
        layer_components_onto_materialized(&mut materialized, canonical_comps, registry)?;

        let clean_assets = if prefab.assets.is_empty() {
            EntityAssetBindings::default()
        } else {
            prefab
                .assets
                .validate_and_canonicalize("/assets")?
                .minimize_against_parent(None)
        };

        let (min_components, _) = diff_against_baseline(&materialized, None, registry)?;

        Ok(PrefabDocument {
            schema_version: prefab.schema_version,
            id: prefab.id.clone(),
            extends: None,
            components: min_components,
            removed_components: BTreeSet::new(),
            assets: clean_assets,
        })
    }
}

/// Validates, numerically canonicalizes, and minimizes an [`EntitySpec`] using Rev 1
/// parent-baseline differential override minimization.
///
/// - Standalone entities (`prefab: None`) omit fields matching global defaults while preserving
///   `{}` for all-default components.
/// - Prefab instances (`prefab: Some(_)`) minimize `overrides` and `removed_components` strictly
///   against the resolved parent prefab in `resolved_prefabs` (preserving overrides that reset a
///   non-default parent field back to the engine's global default!).
pub fn minimize_entity(
    entity: &EntitySpec,
    resolved_prefabs: &BTreeMap<String, ResolvedPrefab>,
    registry: &ComponentTypeRegistry,
) -> SceneResult<EntitySpec> {
    minimize_entity_at_path(entity, "", resolved_prefabs, registry)
}

/// Minimizes an [`EntitySpec`] located at RFC 6901 `base_json_path` (e.g. `"/entities/0"`).
pub fn minimize_entity_at_path(
    entity: &EntitySpec,
    base_json_path: &str,
    resolved_prefabs: &BTreeMap<String, ResolvedPrefab>,
    registry: &ComponentTypeRegistry,
) -> SceneResult<EntitySpec> {
    let resolved = resolve_entity_at_path(
        entity,
        "_minimize",
        base_json_path,
        resolved_prefabs,
        registry,
    )?;

    if let Some(resolved_prefab_path) = &resolved.prefab {
        let parent_resolved = &resolved_prefabs[resolved_prefab_path];
        let (min_overrides, min_removed) = diff_against_baseline(
            &resolved.components,
            Some(&parent_resolved.components),
            registry,
        )?;
        let min_assets = resolved
            .assets
            .minimize_against_parent(Some(&parent_resolved.assets));
        Ok(EntitySpec {
            id: entity.id.clone(),
            parent: entity.parent.clone(),
            prefab: entity.prefab.clone(),
            components: ComponentMap::new(),
            overrides: min_overrides,
            removed_components: min_removed,
            assets: min_assets,
        })
    } else {
        let (min_components, _) = diff_against_baseline(&resolved.components, None, registry)?;
        Ok(EntitySpec {
            id: entity.id.clone(),
            parent: entity.parent.clone(),
            prefab: None,
            components: min_components,
            overrides: ComponentMap::new(),
            removed_components: BTreeSet::new(),
            assets: resolved.assets.minimize_against_parent(None),
        })
    }
}

/// Hot-path [`PrefabSpawner`] backed by pre-baked, flat [`ResolvedPrefab`] templates.
///
/// Performs direct `O(log N)` template lookup by relative path or uniquely indexed prefab `id`
/// with zero `extends`-chain walking and zero JSON Schema re-validation during simulation ticks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScenePrefabSpawner {
    templates: BTreeMap<String, ResolvedPrefab>,
    by_id: BTreeMap<String, String>,
}

impl ScenePrefabSpawner {
    /// Builds a [`ScenePrefabSpawner`] from a pre-baked `path -> ResolvedPrefab` table, indexing
    /// all uniquely occurring semantic prefab IDs for `O(log N)` lookup.
    pub fn new(templates: BTreeMap<String, ResolvedPrefab>) -> Self {
        let mut id_counts: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (path, resolved) in &templates {
            id_counts
                .entry(resolved.id.clone())
                .or_default()
                .push(path.clone());
        }
        let mut by_id = BTreeMap::new();
        for (id, mut paths) in id_counts {
            if paths.len() == 1 {
                by_id.insert(id, paths.pop().expect("checked len == 1"));
            }
        }
        Self { templates, by_id }
    }

    /// Looks up a pre-baked [`ResolvedPrefab`] by relative path key or uniquely indexed `id`.
    pub fn get(&self, prefab: &str) -> Option<&ResolvedPrefab> {
        self.templates
            .get(prefab)
            .or_else(|| self.by_id.get(prefab).and_then(|p| self.templates.get(p)))
    }

    /// Returns `true` if `prefab` resolves to a pre-baked template in this spawner.
    pub fn contains(&self, prefab: &str) -> bool {
        self.get(prefab).is_some()
    }

    /// Returns the number of pre-baked prefab templates.
    pub fn len(&self) -> usize {
        self.templates.len()
    }

    /// Returns `true` if no prefab templates are registered.
    pub fn is_empty(&self) -> bool {
        self.templates.is_empty()
    }

    /// Returns a read-only view of all pre-baked templates keyed by canonical relative path.
    pub fn templates(&self) -> &BTreeMap<String, ResolvedPrefab> {
        &self.templates
    }

    /// Returns the deterministic map of uniquely indexed semantic prefab IDs to relative paths.
    pub fn by_id(&self) -> &BTreeMap<String, String> {
        &self.by_id
    }
}

impl PrefabSpawner for ScenePrefabSpawner {
    fn prepare_spawn(
        &self,
        catalog: &ComponentCatalog,
        prefab: &str,
        overrides: &ComponentOverrideMap,
    ) -> ScriptResult<PreparedSpawn> {
        let template = self.get(prefab).ok_or_else(|| ScriptError::RuntimeError {
            script: "<scene_prefab_spawner>".to_owned(),
            message: format!("unknown prefab '{prefab}'"),
        })?;

        let mut all_component_names: BTreeSet<&str> = BTreeSet::new();
        for name in template.components.keys() {
            all_component_names.insert(name.as_str());
        }
        for name in overrides.keys() {
            all_component_names.insert(name.as_str());
        }

        let mut prepared_rows: Vec<(ComponentId, Vec<u8>)> =
            Vec::with_capacity(all_component_names.len());
        for comp_name in all_component_names {
            if comp_name == Parent::NAME {
                return Err(ScriptError::InvalidFieldLayout(
                    "component 'Parent' is derived from the semantic 'parent' field and cannot be authored directly"
                        .to_owned(),
                ));
            }
            let layout = catalog
                .by_name(comp_name)
                .ok_or_else(|| ScriptError::UnknownComponent(comp_name.to_owned()))?;
            let mut row_bytes = layout.default_bytes.clone();
            if let Some(prefab_fields) = template.components.get(comp_name) {
                if !prefab_fields.is_empty() {
                    catalog.encode_field_overrides(layout.id, &mut row_bytes, prefab_fields)?;
                }
            }
            if let Some(call_fields) = overrides.get(comp_name) {
                if !call_fields.is_empty() {
                    catalog.encode_field_overrides(layout.id, &mut row_bytes, call_fields)?;
                }
            }
            prepared_rows.push((layout.id, row_bytes));
        }

        Ok(PreparedSpawn::EncodedRows(prepared_rows))
    }

    fn spawn_prefab(
        &self,
        world: &mut World,
        catalog: &ComponentCatalog,
        prefab: &str,
        overrides: &ComponentOverrideMap,
    ) -> ScriptResult<EntityId> {
        let PreparedSpawn::EncodedRows(prepared_rows) =
            self.prepare_spawn(catalog, prefab, overrides)?
        else {
            unreachable!("ScenePrefabSpawner::prepare_spawn always returns EncodedRows");
        };

        world.seal()?;
        for (comp_id, row_bytes) in &prepared_rows {
            let layout = catalog.by_id(*comp_id).ok_or_else(|| {
                ScriptError::UnknownComponent(format!("ComponentId({})", comp_id.0))
            })?;
            world
                .component_registry()
                .verify_layout(*comp_id, row_bytes.len(), layout.align)?;
        }

        let entity = world.spawn();
        for (comp_id, row_bytes) in &prepared_rows {
            if let Err(err) = world.insert_raw(entity, *comp_id, row_bytes) {
                let _ = world.despawn(entity);
                return Err(err.into());
            }
        }
        Ok(entity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::format_canonical_serializable;
    use crate::schema::parse_json_no_duplicate_keys;
    use serde_json::json;
    use tethys_script::ComponentSchemaFile;
    use tethys_sim::{
        Collider, RigidBody, SimClock, Transform3D, WorldProfileConfig, register_sim_defaults,
    };

    const CUSTOM_SCHEMA_JSON: &str = r#"{
        "schema_version": 1,
        "components": {
            "Stats": {
                "fields": [
                    { "name": "hp", "type": "f32", "default": 1.0 },
                    { "name": "level", "type": "i32", "default": 1 }
                ]
            },
            "Marker": {
                "fields": [
                    { "name": "active", "type": "bool", "default": true }
                ]
            }
        }
    }"#;

    fn test_registry_and_schema() -> (ComponentTypeRegistry, ComponentSchemaFile) {
        let schema = ComponentSchemaFile::from_json_str(CUSTOM_SCHEMA_JSON).unwrap();
        let reg = ComponentTypeRegistry::new(Some(&schema)).unwrap();
        (reg, schema)
    }

    #[test]
    fn resolves_multi_level_inheritance_and_validates_removed_components() {
        let (reg, _) = test_registry_and_schema();

        let base = PrefabDocument {
            schema_version: 1,
            id: "actor_base".to_owned(),
            extends: None,
            components: BTreeMap::from([
                (
                    "Transform3D".to_owned(),
                    BTreeMap::from([("pos".to_owned(), json!([0, 2, 0]))]),
                ),
                ("RigidBody".to_owned(), BTreeMap::new()),
                ("Collider".to_owned(), BTreeMap::new()),
                (
                    "Stats".to_owned(),
                    BTreeMap::from([("hp".to_owned(), json!(50)), ("level".to_owned(), json!(2))]),
                ),
            ]),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };

        let ghost = PrefabDocument {
            schema_version: 1,
            id: "enemy_ghost".to_owned(),
            extends: Some("actor_base".to_owned()),
            components: BTreeMap::from([(
                "Stats".to_owned(),
                BTreeMap::from([("hp".to_owned(), json!(25.5))]),
            )]),
            removed_components: BTreeSet::from(["Collider".to_owned()]),
            assets: EntityAssetBindings::default(),
        };

        let prefabs = BTreeMap::from([
            ("prefabs/actor_base.prefab.json".to_owned(), base),
            ("prefabs/enemy_ghost.prefab.json".to_owned(), ghost),
        ]);

        let resolved = resolve_all_prefabs(&prefabs, &reg).unwrap();
        let ghost_res = &resolved["prefabs/enemy_ghost.prefab.json"];
        assert_eq!(
            ghost_res.inheritance_chain,
            vec![
                "prefabs/actor_base.prefab.json".to_owned(),
                "prefabs/enemy_ghost.prefab.json".to_owned(),
            ]
        );
        assert!(!ghost_res.components.contains_key("Collider"));
        assert!(ghost_res.components.contains_key("RigidBody"));
        assert_eq!(
            ghost_res.components["Transform3D"]["pos"],
            json!([0.0, 2.0, 0.0])
        );
        assert_eq!(
            ghost_res.components["Transform3D"]["scale"],
            json!([1.0, 1.0, 1.0])
        );
        assert_eq!(
            ghost_res.components["Transform3D"]["rot"],
            json!([0.0, 0.0, 0.0, 1.0])
        );
        assert_eq!(ghost_res.components["Stats"]["hp"], json!(25.5));
        assert_eq!(ghost_res.components["Stats"]["level"], json!(2));

        // Stale removed_component (Collider was already removed by enemy_ghost!) -> ERR_COMPONENT_NOT_PRESENT
        let stale_child = PrefabDocument {
            schema_version: 1,
            id: "ghost_boss".to_owned(),
            extends: Some("prefabs/enemy_ghost.prefab.json".to_owned()),
            components: BTreeMap::new(),
            removed_components: BTreeSet::from(["Collider".to_owned()]),
            assets: EntityAssetBindings::default(),
        };
        let mut bad_prefabs = prefabs;
        bad_prefabs.insert("prefabs/ghost_boss.prefab.json".to_owned(), stale_child);
        let err = resolve_prefab("prefabs/ghost_boss.prefab.json", &bad_prefabs, &reg).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrComponentNotPresent);
        assert_eq!(err.json_path, "/removed_components");
        assert!(err.message.contains("Collider"));
        assert_eq!(err.file.as_deref(), Some("prefabs/ghost_boss.prefab.json"));
    }

    #[test]
    fn detects_one_hop_two_hop_and_three_hop_prefab_cycles_and_depth_over_32() {
        let (reg, _) = test_registry_and_schema();

        // 1-hop self-cycle via relative path
        let self_path_cycle = BTreeMap::from([(
            "prefabs/self.prefab.json".to_owned(),
            PrefabDocument {
                schema_version: 1,
                id: "self_p".to_owned(),
                extends: Some("prefabs/self.prefab.json".to_owned()),
                components: ComponentMap::new(),
                removed_components: BTreeSet::new(),
                assets: EntityAssetBindings::default(),
            },
        )]);
        let err = resolve_prefab("prefabs/self.prefab.json", &self_path_cycle, &reg).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrPrefabCycle);
        assert_eq!(err.json_path, "/extends");
        assert_eq!(err.file.as_deref(), Some("prefabs/self.prefab.json"));
        assert!(
            err.message
                .contains("prefabs/self.prefab.json -> prefabs/self.prefab.json")
        );

        // 2-hop cycle A -> B -> A
        let two_hop = BTreeMap::from([
            (
                "prefabs/a.prefab.json".to_owned(),
                PrefabDocument {
                    schema_version: 1,
                    id: "a".to_owned(),
                    extends: Some("b".to_owned()),
                    components: ComponentMap::new(),
                    removed_components: BTreeSet::new(),
                    assets: EntityAssetBindings::default(),
                },
            ),
            (
                "prefabs/b.prefab.json".to_owned(),
                PrefabDocument {
                    schema_version: 1,
                    id: "b".to_owned(),
                    extends: Some("a".to_owned()),
                    components: ComponentMap::new(),
                    removed_components: BTreeSet::new(),
                    assets: EntityAssetBindings::default(),
                },
            ),
        ]);
        let err = resolve_prefab("prefabs/a.prefab.json", &two_hop, &reg).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrPrefabCycle);
        assert_eq!(err.json_path, "/extends");
        assert_eq!(err.file.as_deref(), Some("prefabs/a.prefab.json"));
        assert!(
            err.message.contains(
                "prefabs/a.prefab.json -> prefabs/b.prefab.json -> prefabs/a.prefab.json"
            ),
            "unexpected message: {}",
            err.message
        );

        // 3-hop cycle A -> B -> C -> A
        let three_hop = BTreeMap::from([
            (
                "prefabs/a.prefab.json".to_owned(),
                PrefabDocument {
                    schema_version: 1,
                    id: "a".to_owned(),
                    extends: Some("b".to_owned()),
                    components: ComponentMap::new(),
                    removed_components: BTreeSet::new(),
                    assets: EntityAssetBindings::default(),
                },
            ),
            (
                "prefabs/b.prefab.json".to_owned(),
                PrefabDocument {
                    schema_version: 1,
                    id: "b".to_owned(),
                    extends: Some("c".to_owned()),
                    components: ComponentMap::new(),
                    removed_components: BTreeSet::new(),
                    assets: EntityAssetBindings::default(),
                },
            ),
            (
                "prefabs/c.prefab.json".to_owned(),
                PrefabDocument {
                    schema_version: 1,
                    id: "c".to_owned(),
                    extends: Some("a".to_owned()),
                    components: ComponentMap::new(),
                    removed_components: BTreeSet::new(),
                    assets: EntityAssetBindings::default(),
                },
            ),
        ]);
        let err = resolve_prefab("prefabs/a.prefab.json", &three_hop, &reg).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrPrefabCycle);
        assert_eq!(err.json_path, "/extends");
        assert_eq!(err.file.as_deref(), Some("prefabs/a.prefab.json"));
        assert!(err.message.contains(
            "prefabs/a.prefab.json -> prefabs/b.prefab.json -> prefabs/c.prefab.json -> prefabs/a.prefab.json"
        ));

        // Depth 32 succeeds; depth 33 fails with ERR_PREFAB_DEPTH_EXCEEDED
        let mut chain_prefabs = BTreeMap::new();
        for i in 0..=33usize {
            let id = format!("p_{i:02}");
            let extends = if i == 0 {
                None
            } else {
                Some(format!("p_{:02}", i - 1))
            };
            chain_prefabs.insert(
                format!("prefabs/{id}.prefab.json"),
                PrefabDocument {
                    schema_version: 1,
                    id,
                    extends,
                    components: ComponentMap::new(),
                    removed_components: BTreeSet::new(),
                    assets: EntityAssetBindings::default(),
                },
            );
        }

        let ok_32 = resolve_prefab("prefabs/p_32.prefab.json", &chain_prefabs, &reg).unwrap();
        assert_eq!(ok_32.inheritance_chain.len(), MAX_PREFAB_DEPTH + 1);

        let err_33 = resolve_prefab("prefabs/p_33.prefab.json", &chain_prefabs, &reg).unwrap_err();
        assert_eq!(err_33.code, SceneErrorCode::ErrPrefabDepthExceeded);
        assert_eq!(err_33.json_path, "/extends");
        assert_eq!(err_33.file.as_deref(), Some("prefabs/p_33.prefab.json"));
    }

    #[test]
    fn parent_baseline_minimization_preserves_override_back_to_global_default_and_coerces_numbers()
    {
        let (reg, _) = test_registry_and_schema();

        // Base prefab sets Transform3D.scale = [0.0, 0.0, 0.0] (non-default!) and Stats.hp = 0.0
        // (non-default, since Stats.hp schema default is 1.0!).
        let base_raw = PrefabDocument {
            schema_version: 1,
            id: "shrunk_base".to_owned(),
            extends: None,
            components: BTreeMap::from([
                (
                    "Transform3D".to_owned(),
                    BTreeMap::from([
                        ("pos".to_owned(), json!([-0.0, 0, 0.0])), // equals global default -> omitted
                        ("scale".to_owned(), json!([0, 0.0, -0.0])), // non-default -> kept as [0.0, 0.0, 0.0]
                    ]),
                ),
                (
                    "Stats".to_owned(),
                    BTreeMap::from([
                        ("hp".to_owned(), json!(0)), // non-default (default is 1.0) -> kept as 0.0
                        ("level".to_owned(), json!(1)), // equals default 1 -> omitted
                    ]),
                ),
                (
                    "Marker".to_owned(),
                    BTreeMap::from([("active".to_owned(), json!(true))]), // all default -> `{}` kept!
                ),
            ]),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };

        let base_min = minimize_prefab(&base_raw, &BTreeMap::new(), &reg).unwrap();
        assert_eq!(
            base_min.components["Transform3D"],
            BTreeMap::from([("scale".to_owned(), json!([0.0, 0.0, 0.0]))])
        );
        assert_eq!(
            base_min.components["Stats"],
            BTreeMap::from([("hp".to_owned(), json!(0.0))])
        );
        // Marker must remain present with `{}` even though all fields matched global defaults!
        assert_eq!(base_min.components.get("Marker"), Some(&BTreeMap::new()));

        let prefabs = BTreeMap::from([("prefabs/shrunk_base.prefab.json".to_owned(), base_min)]);
        let resolved_prefabs = resolve_all_prefabs(&prefabs, &reg).unwrap();

        // Derived prefab overrides Stats.hp back to 1 (global default 1.0) and matches Transform3D.scale = [0, 0, 0]
        let derived_raw = PrefabDocument {
            schema_version: 1,
            id: "restored_child".to_owned(),
            extends: Some("shrunk_base".to_owned()),
            components: BTreeMap::from([
                (
                    "Transform3D".to_owned(),
                    BTreeMap::from([("scale".to_owned(), json!([0, 0, 0]))]),
                ),
                (
                    "Stats".to_owned(),
                    BTreeMap::from([("hp".to_owned(), json!(1))]), // integer 1 coerced to 1.0, differs from parent 0.0!
                ),
            ]),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };
        let derived_min = minimize_prefab(&derived_raw, &resolved_prefabs, &reg).unwrap();
        // Transform3D matches parent -> omitted completely from derived prefab's components!
        assert!(!derived_min.components.contains_key("Transform3D"));
        // Stats.hp = 1.0 differs from parent's 0.0 -> MUST BE KEPT even though 1.0 is global default!
        assert_eq!(
            derived_min.components["Stats"],
            BTreeMap::from([("hp".to_owned(), json!(1.0))])
        );

        // Entity instance of `shrunk_base` overrides Transform3D.scale back to [1.0, 1.0, 1.0]
        // and Stats.hp back to 1.0 (using integer `1` vs float `1.0`), and adds Collider with defaults.
        let entity_int = EntitySpec {
            id: "hero_inst".to_owned(),
            parent: None,
            prefab: Some("prefabs/shrunk_base.prefab.json".to_owned()),
            components: ComponentMap::new(),
            overrides: BTreeMap::from([
                (
                    "Transform3D".to_owned(),
                    BTreeMap::from([("scale".to_owned(), json!([1, 1, 1]))]),
                ),
                (
                    "Stats".to_owned(),
                    BTreeMap::from([("hp".to_owned(), json!(1))]),
                ),
                ("Collider".to_owned(), BTreeMap::new()),
            ]),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };
        let entity_float = EntitySpec {
            overrides: BTreeMap::from([
                (
                    "Transform3D".to_owned(),
                    BTreeMap::from([("scale".to_owned(), json!([1.0, 1.0, 1.0]))]),
                ),
                (
                    "Stats".to_owned(),
                    BTreeMap::from([("hp".to_owned(), json!(1.0))]),
                ),
                (
                    "Collider".to_owned(),
                    BTreeMap::from([("friction".to_owned(), json!(0.5))]), // Collider::default().friction == 0.5
                ),
            ]),
            ..entity_int.clone()
        };

        let min_from_int = minimize_entity(&entity_int, &resolved_prefabs, &reg).unwrap();
        let min_from_float = minimize_entity(&entity_float, &resolved_prefabs, &reg).unwrap();
        assert_eq!(min_from_int, min_from_float);
        assert_eq!(
            min_from_int.overrides["Transform3D"]["scale"],
            json!([1.0, 1.0, 1.0])
        );
        assert_eq!(min_from_int.overrides["Stats"]["hp"], json!(1.0));
        // Newly added Collider keeps `{}` when all fields equal global defaults!
        assert_eq!(
            min_from_int.overrides.get("Collider"),
            Some(&BTreeMap::new())
        );

        // Verify full round-trip: minimize -> serialize -> parse -> resolve preserves 1.0!
        let serialized = format_canonical_serializable(&min_from_int).unwrap();
        let parsed_val = parse_json_no_duplicate_keys(&serialized).unwrap();
        let reparsed: EntitySpec = serde_json::from_value(parsed_val).unwrap();
        let resolved_entity =
            resolve_entity(&reparsed, "gameplay", &resolved_prefabs, &reg).unwrap();
        assert_eq!(
            resolved_entity.components["Transform3D"]["scale"],
            json!([1.0, 1.0, 1.0])
        );
        assert_eq!(resolved_entity.components["Stats"]["hp"], json!(1.0));
        assert!(resolved_entity.components.contains_key("Collider"));

        // Fractional float on integer field -> rejected with ERR_INVALID_FIELD_VALUE
        let bad_int_entity = EntitySpec {
            id: "bad_level".to_owned(),
            parent: None,
            prefab: None,
            components: BTreeMap::from([(
                "Stats".to_owned(),
                BTreeMap::from([("level".to_owned(), json!(2.5))]),
            )]),
            overrides: ComponentMap::new(),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };
        let err = minimize_entity(&bad_int_entity, &resolved_prefabs, &reg).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/components/Stats/level");
    }

    #[test]
    fn scene_prefab_spawner_materializes_native_and_custom_components_with_call_site_overrides() {
        let (reg, custom_schema) = test_registry_and_schema();

        let prefabs = BTreeMap::from([
            (
                "prefabs/base.prefab.json".to_owned(),
                PrefabDocument {
                    schema_version: 1,
                    id: "base".to_owned(),
                    extends: None,
                    components: BTreeMap::from([
                        (
                            "Transform3D".to_owned(),
                            BTreeMap::from([
                                ("pos".to_owned(), json!([1.0, 2.0, 3.0])),
                                ("scale".to_owned(), json!([2.0, 2.0, 2.0])),
                            ]),
                        ),
                        (
                            "RigidBody".to_owned(),
                            BTreeMap::from([("gravity_scale".to_owned(), json!(0.5))]),
                        ),
                        ("Collider".to_owned(), BTreeMap::new()),
                        (
                            "Stats".to_owned(),
                            BTreeMap::from([
                                ("hp".to_owned(), json!(80.0)),
                                ("level".to_owned(), json!(4)),
                            ]),
                        ),
                    ]),
                    removed_components: BTreeSet::new(),
                    assets: EntityAssetBindings::default(),
                },
            ),
            (
                "prefabs/flying.prefab.json".to_owned(),
                PrefabDocument {
                    schema_version: 1,
                    id: "flying_unit".to_owned(),
                    extends: Some("base".to_owned()),
                    components: BTreeMap::from([(
                        "RigidBody".to_owned(),
                        BTreeMap::from([("gravity_scale".to_owned(), json!(0.0))]),
                    )]),
                    removed_components: BTreeSet::from(["Collider".to_owned()]),
                    assets: EntityAssetBindings::default(),
                },
            ),
        ]);

        let resolved = resolve_all_prefabs(&prefabs, &reg).unwrap();
        let spawner = ScenePrefabSpawner::new(resolved);
        assert_eq!(spawner.len(), 2);
        assert!(spawner.contains("flying_unit"));
        assert!(spawner.contains("prefabs/flying.prefab.json"));

        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        custom_schema.stage_into_world(&mut world).unwrap();
        world.seal().unwrap();
        let catalog = ComponentCatalog::from_sealed_world(&world, Some(&custom_schema)).unwrap();

        let call_overrides: ComponentOverrideMap = BTreeMap::from([
            (
                "Transform3D".to_owned(),
                BTreeMap::from([("pos".to_owned(), json!([10.0, 20.0, 30.0]))]),
            ),
            (
                "Stats".to_owned(),
                BTreeMap::from([("hp".to_owned(), json!(120.0))]),
            ),
        ]);

        // Spawn by semantic prefab id ("flying_unit")
        let e = spawner
            .spawn_prefab(&mut world, &catalog, "flying_unit", &call_overrides)
            .unwrap();

        let tf = world.get::<Transform3D>(e).unwrap().unwrap();
        assert_eq!(tf.pos, [10.0, 20.0, 30.0]);
        assert_eq!(tf.scale, [2.0, 2.0, 2.0]);
        assert_eq!(tf.rot, [0.0, 0.0, 0.0, 1.0]);

        let rb = world.get::<RigidBody>(e).unwrap().unwrap();
        assert_eq!(rb.gravity_scale, 0.0);

        assert!(world.get::<Collider>(e).unwrap().is_none());

        let stats_layout = catalog.by_name("Stats").unwrap();
        let stats_bytes = world.get_raw(e, stats_layout.id).unwrap().unwrap();
        let hp_off = stats_layout.field("hp").unwrap().offset;
        let lvl_off = stats_layout.field("level").unwrap().offset;
        let hp = f32::from_le_bytes(stats_bytes[hp_off..hp_off + 4].try_into().unwrap());
        let level = i32::from_le_bytes(stats_bytes[lvl_off..lvl_off + 4].try_into().unwrap());
        assert_eq!(hp, 120.0);
        assert_eq!(level, 4);
    }

    #[test]
    fn rejects_authored_raw_parent_component_in_prefabs_entities_and_spawner() {
        let (reg, custom_schema) = test_registry_and_schema();

        let valid_base = PrefabDocument {
            schema_version: 1,
            id: "base".to_owned(),
            extends: None,
            components: BTreeMap::from([("Transform3D".to_owned(), BTreeMap::new())]),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };
        let valid_prefabs = BTreeMap::from([("prefabs/base.prefab.json".to_owned(), valid_base)]);
        let resolved_valid = resolve_all_prefabs(&valid_prefabs, &reg).unwrap();

        let expected_msg = "component 'Parent' is derived from the semantic 'parent' field and cannot be authored directly";
        let expected_hint = "set the entity-level 'parent' semantic ID instead of authoring a raw ECS 'Parent' component";

        // 1. Root prefab authoring `"Parent": {"entity": [0, 0]}` in `components`
        let bad_root_prefab = PrefabDocument {
            schema_version: 1,
            id: "bad_root".to_owned(),
            extends: None,
            components: BTreeMap::from([(
                "Parent".to_owned(),
                BTreeMap::from([("entity".to_owned(), json!([0, 0]))]),
            )]),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };
        let bad_root_map = BTreeMap::from([(
            "prefabs/bad_root.prefab.json".to_owned(),
            bad_root_prefab.clone(),
        )]);
        let err = resolve_prefab("prefabs/bad_root.prefab.json", &bad_root_map, &reg).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/components/Parent");
        assert_eq!(err.file.as_deref(), Some("prefabs/bad_root.prefab.json"));
        assert_eq!(err.message, expected_msg);
        assert_eq!(err.hint.as_deref(), Some(expected_hint));

        let err = minimize_prefab(&bad_root_prefab, &resolved_valid, &reg).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/components/Parent");
        assert_eq!(err.message, expected_msg);
        assert_eq!(err.hint.as_deref(), Some(expected_hint));

        // 2. Derived prefab authoring `"Parent"` in `removed_components`
        let bad_derived_removed = PrefabDocument {
            schema_version: 1,
            id: "bad_derived".to_owned(),
            extends: Some("base".to_owned()),
            components: ComponentMap::new(),
            removed_components: BTreeSet::from(["Parent".to_owned()]),
            assets: EntityAssetBindings::default(),
        };
        let mut derived_map = valid_prefabs.clone();
        derived_map.insert(
            "prefabs/bad_derived.prefab.json".to_owned(),
            bad_derived_removed.clone(),
        );
        let err =
            resolve_prefab("prefabs/bad_derived.prefab.json", &derived_map, &reg).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/removed_components");
        assert_eq!(err.file.as_deref(), Some("prefabs/bad_derived.prefab.json"));
        assert_eq!(err.message, expected_msg);
        assert_eq!(err.hint.as_deref(), Some(expected_hint));

        let err = minimize_prefab(&bad_derived_removed, &resolved_valid, &reg).unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/removed_components");

        // 3. Standalone entity authoring `"Parent": {"entity": [0, 0]}` in `components`
        let bad_entity_comps = EntitySpec {
            id: "rogue_entity".to_owned(),
            parent: None,
            prefab: None,
            components: BTreeMap::from([(
                "Parent".to_owned(),
                BTreeMap::from([("entity".to_owned(), json!([0, 0]))]),
            )]),
            overrides: ComponentMap::new(),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };
        let err = resolve_entity_at_path(
            &bad_entity_comps,
            "gameplay",
            "/entities/0",
            &resolved_valid,
            &reg,
        )
        .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/entities/0/components/Parent");
        assert_eq!(err.entity.as_deref(), Some("rogue_entity"));
        assert_eq!(err.message, expected_msg);
        assert_eq!(err.hint.as_deref(), Some(expected_hint));

        let err = minimize_entity_at_path(&bad_entity_comps, "/entities/0", &resolved_valid, &reg)
            .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/entities/0/components/Parent");

        // 4. Prefab-instance entity authoring `"Parent"` in `overrides`
        let bad_entity_overrides = EntitySpec {
            id: "rogue_override".to_owned(),
            parent: None,
            prefab: Some("base".to_owned()),
            components: ComponentMap::new(),
            overrides: BTreeMap::from([(
                "Parent".to_owned(),
                BTreeMap::from([("entity".to_owned(), json!([0, 0]))]),
            )]),
            removed_components: BTreeSet::new(),
            assets: EntityAssetBindings::default(),
        };
        let err = resolve_entity_at_path(
            &bad_entity_overrides,
            "gameplay",
            "/entities/1",
            &resolved_valid,
            &reg,
        )
        .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/entities/1/overrides/Parent");
        assert_eq!(err.entity.as_deref(), Some("rogue_override"));

        let err =
            minimize_entity_at_path(&bad_entity_overrides, "/entities/1", &resolved_valid, &reg)
                .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/entities/1/overrides/Parent");

        // 5. Prefab-instance entity authoring `"Parent"` in `removed_components`
        let bad_entity_removed = EntitySpec {
            id: "rogue_removed".to_owned(),
            parent: None,
            prefab: Some("base".to_owned()),
            components: ComponentMap::new(),
            overrides: ComponentMap::new(),
            removed_components: BTreeSet::from(["Parent".to_owned()]),
            assets: EntityAssetBindings::default(),
        };
        let err = resolve_entity_at_path(
            &bad_entity_removed,
            "gameplay",
            "/entities/2",
            &resolved_valid,
            &reg,
        )
        .unwrap_err();
        assert_eq!(err.code, SceneErrorCode::ErrInvalidFieldValue);
        assert_eq!(err.json_path, "/entities/2/removed_components");
        assert_eq!(err.entity.as_deref(), Some("rogue_removed"));

        // 6. ScenePrefabSpawner defensively rejects `"Parent"` in call-site overrides & templates
        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        custom_schema.stage_into_world(&mut world).unwrap();
        world.seal().unwrap();
        let catalog = ComponentCatalog::from_sealed_world(&world, Some(&custom_schema)).unwrap();

        let spawner = ScenePrefabSpawner::new(resolved_valid);
        let parent_override: ComponentOverrideMap = BTreeMap::from([(
            "Parent".to_owned(),
            BTreeMap::from([("entity".to_owned(), json!([0, 0]))]),
        )]);
        let err = spawner
            .prepare_spawn(&catalog, "base", &parent_override)
            .unwrap_err();
        assert!(matches!(err, ScriptError::InvalidFieldLayout(_)));

        let handcrafted_parent_spawner = ScenePrefabSpawner::new(BTreeMap::from([(
            "prefabs/tampered.prefab.json".to_owned(),
            ResolvedPrefab {
                path: "prefabs/tampered.prefab.json".to_owned(),
                id: "tampered".to_owned(),
                inheritance_chain: vec!["prefabs/tampered.prefab.json".to_owned()],
                components: BTreeMap::from([(
                    "Parent".to_owned(),
                    BTreeMap::from([("entity".to_owned(), json!([0, 0]))]),
                )]),
                assets: EntityAssetBindings::default(),
            },
        )]));
        let err = handcrafted_parent_spawner
            .prepare_spawn(&catalog, "tampered", &BTreeMap::new())
            .unwrap_err();
        assert!(matches!(err, ScriptError::InvalidFieldLayout(_)));
    }

    #[test]
    fn failed_spawn_prefab_leaves_world_entity_count_unchanged() {
        let (reg, custom_schema) = test_registry_and_schema();
        let prefabs = BTreeMap::from([(
            "prefabs/unit.prefab.json".to_owned(),
            PrefabDocument {
                schema_version: 1,
                id: "unit".to_owned(),
                extends: None,
                components: BTreeMap::from([
                    ("Transform3D".to_owned(), BTreeMap::new()),
                    (
                        "Stats".to_owned(),
                        BTreeMap::from([("hp".to_owned(), json!(42.0))]),
                    ),
                ]),
                removed_components: BTreeSet::new(),
                assets: EntityAssetBindings::default(),
            },
        )]);
        let resolved = resolve_all_prefabs(&prefabs, &reg).unwrap();
        let spawner = ScenePrefabSpawner::new(resolved);

        // Build catalog from a world that DOES register `Stats`.
        let mut catalog_world = World::new();
        register_sim_defaults(
            &mut catalog_world,
            SimClock::HZ_60,
            WorldProfileConfig::full_3d(),
        )
        .unwrap();
        custom_schema.stage_into_world(&mut catalog_world).unwrap();
        catalog_world.seal().unwrap();
        let catalog =
            ComponentCatalog::from_sealed_world(&catalog_world, Some(&custom_schema)).unwrap();

        // Target world lacks `Stats` registration: `Transform3D` would succeed, `Stats` fails.
        let mut missing_comp_world = World::new();
        register_sim_defaults(
            &mut missing_comp_world,
            SimClock::HZ_60,
            WorldProfileConfig::full_3d(),
        )
        .unwrap();
        missing_comp_world.seal().unwrap();
        let existing = missing_comp_world.spawn();
        assert_eq!(missing_comp_world.entity_count(), 1);

        let err = spawner
            .spawn_prefab(&mut missing_comp_world, &catalog, "unit", &BTreeMap::new())
            .unwrap_err();
        assert!(matches!(
            err,
            ScriptError::Ecs(tethys_ecs::EcsError::UnregisteredComponent { .. })
        ));
        assert_eq!(missing_comp_world.entity_count(), 1);
        assert!(missing_comp_world.is_alive(existing));

        // Target world has a DIFFERENT layout size for `Stats` at the same ComponentId.
        let mismatched_schema = ComponentSchemaFile::from_json_str(
            r#"{
                "schema_version": 1,
                "components": {
                    "Marker": {
                        "fields": [
                            { "name": "active", "type": "bool", "default": true }
                        ]
                    },
                    "Stats": {
                        "fields": [
                            { "name": "hp", "type": "f32", "default": 1.0 },
                            { "name": "level", "type": "i32", "default": 1 },
                            { "name": "extra", "type": "u64", "default": 0 }
                        ]
                    }
                }
            }"#,
        )
        .unwrap();
        let mut mismatched_world = World::new();
        register_sim_defaults(
            &mut mismatched_world,
            SimClock::HZ_60,
            WorldProfileConfig::full_3d(),
        )
        .unwrap();
        mismatched_schema
            .stage_into_world(&mut mismatched_world)
            .unwrap();
        mismatched_world.seal().unwrap();
        assert_eq!(mismatched_world.entity_count(), 0);

        let err = spawner
            .spawn_prefab(&mut mismatched_world, &catalog, "unit", &BTreeMap::new())
            .unwrap_err();
        assert!(matches!(
            err,
            ScriptError::Ecs(tethys_ecs::EcsError::ComponentLayoutMismatch { .. })
        ));
        assert_eq!(mismatched_world.entity_count(), 0);
    }
}
