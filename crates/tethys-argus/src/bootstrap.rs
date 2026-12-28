//! Deterministic scene-to-[`SimWorld`] bootstrap, shared `Arc<StaticColliders>` builder/cache,
//! and static + dynamic [`SceneGeometrySummary`] extraction for Open-Argus.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use rapier3d::geometry::SharedShape as SharedShape3D;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tethys_assets::{
    AssetCatalog, CookedAnimSet, CookedSkeleton, normalize_and_validate_asset_path,
};
use tethys_core::math::{
    Quat, Vec2, Vec3, canonicalize_zero_f32, ensure_finite_f32, ensure_finite_vec3,
    ensure_unit_quat,
};
use tethys_ecs::{EntityId, SimComponent, World};
use tethys_scene::{
    ComponentTypeRegistry, EntityAssetBindings, EntitySpec, HydratedScene, LAYER_SCHEMA_VERSION,
    LoadedScene, MAX_HIERARCHY_DEPTH, ProjectWorkspace, ResolvedPrefab, is_valid_semantic_id,
    resolve_entity,
};
use tethys_script::{
    ComponentCatalog, PodFieldType, ScriptPhase, ScriptRuntime, ScriptVmConfig,
    register_script_events,
};
use tethys_sim::{
    AnimClip, AnimLibrary, Camera3D, Collider, ColliderFlags, ColliderShapeKind, FixedMainSchedule,
    GlobalTransform3D, NavAgent, NavGrid2D, NavGrid2DConfig, NavMesh3D, NavMesh3DConfig,
    NavQueryConfig, NavWorld, Parent, PhysicsPlane, PointLight, RigidBody, RigidBodyType,
    Rotation2D, SimAnimChannel, SimAnimInterpolation, SimAnimMarker, SimAnimProperty, SimClock,
    SimError, SimJointIbmInput, SimResult, SimSkeleton, SimWorld, SimWorldBuilder,
    StaticColliderSet2D, StaticColliderSet3D, StaticColliderSpec2D, StaticColliderSpec3D,
    StaticColliders, Transform3D, WorldProfile, WorldProfileConfig, anim_clip_id,
    decompose_quat_2d, register_sim_defaults,
};

use crate::error::{ArgusError, ArgusResult};

/// Canonical shape label for [`SceneColliderSummary`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColliderShapeSummary {
    /// Box / rectangle with half-extents `[hx, hy, hz]`.
    Cuboid,
    /// Sphere (3D) or circle (2D) with radius `half_extents[0]`.
    Ball,
    /// Y-aligned capsule (`half_height = half_extents[1]`, `radius = half_extents[0]`).
    CapsuleY,
    /// X-aligned capsule (`half_height = half_extents[0]`, `radius = half_extents[1]`).
    CapsuleX,
}

impl From<ColliderShapeKind> for ColliderShapeSummary {
    fn from(kind: ColliderShapeKind) -> Self {
        match kind {
            ColliderShapeKind::Cuboid => Self::Cuboid,
            ColliderShapeKind::Ball => Self::Ball,
            ColliderShapeKind::CapsuleY => Self::CapsuleY,
            ColliderShapeKind::CapsuleX => Self::CapsuleX,
        }
    }
}

/// Deterministic summary of a single static or dynamic scene collider extracted at Frame 0 for
/// `critic.check` and `diagnose_failure`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneColliderSummary {
    /// Semantic entity identifier from the scene layer.
    pub entity_name: String,
    /// Frame-0 generational ECS [`EntityId`] (`[index, generation]`).
    pub entity_index: u32,
    /// Frame-0 generational ECS generation (`>= 1`).
    pub entity_generation: u32,
    /// Primitive collider geometry discriminant.
    pub shape: ColliderShapeSummary,
    /// Raw 3D collider half-extents `[hx, hy, hz]` (canonicalized `-0.0 -> +0.0`).
    pub half_extents: [f32; 3],
    /// Local collider offset `[ox, oy, oz]` relative to entity transform.
    pub local_offset: [f32; 3],
    /// Propagated Frame-0 world-space collider center `[x, y, z]`.
    pub world_position: [f32; 3],
    /// Propagated Frame-0 world-space unit rotation quaternion `[x, y, z, w]`.
    pub world_rotation: [f32; 4],
    /// Raw [`tethys_sim::ColliderFlags`] bitmask.
    pub flags: u8,
    /// `true` when [`tethys_sim::ColliderFlags::STATIC`] is set.
    pub is_static: bool,
    /// `true` when [`tethys_sim::ColliderFlags::SENSOR`] is set.
    pub is_sensor: bool,
    /// `true` when [`tethys_sim::ColliderFlags::ONE_WAY`] is set.
    pub is_one_way: bool,
    /// Collision membership bitmask.
    pub collision_groups: u32,
    /// Collision interaction filter bitmask.
    pub collision_mask: u32,
}

impl SceneColliderSummary {
    /// Reconstructs the generational [`EntityId`] of this collider's owning entity.
    #[inline]
    pub const fn entity_id(&self) -> EntityId {
        EntityId {
            index: self.entity_index,
            generation: self.entity_generation,
        }
    }
}

/// Deterministic summary of all static and dynamic collider geometry in a hydrated scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneGeometrySummary {
    /// Canonical workspace-relative scene directory (e.g. `"scenes/level_01"`).
    pub scene_dir: String,
    /// Semantic scene document identifier (`SceneDocument::id`).
    pub scene_id: String,
    /// Static terrain colliders (`ColliderFlags::STATIC`) in deterministic Frame-0 spawn order.
    pub static_colliders: Vec<SceneColliderSummary>,
    /// Non-static colliders in deterministic Frame-0 spawn order.
    pub dynamic_colliders: Vec<SceneColliderSummary>,
}

type StaticCacheKey = (String, u64, String);
type StaticCacheMap = BTreeMap<StaticCacheKey, (Arc<StaticColliders>, SceneGeometrySummary)>;

/// Thread-safe cache of `Arc<StaticColliders>` and [`SceneGeometrySummary`] keyed by
/// `(workspace_revision_hex, catalog_rev, canonical_scene_dir)` so parallel `rayon` simulation
/// sweeps share static terrain geometry while asset re-ingestion (`catalog_rev` bump) cleanly
/// invalidates stale static sets and unrelated `scene.patch` edits reuse memoized [`AssetCatalog`]
/// `SharedShape`s.
#[derive(Clone, Debug, Default)]
pub struct StaticCollidersCache {
    entries: Arc<Mutex<StaticCacheMap>>,
}

impl StaticCollidersCache {
    /// Creates an empty [`StaticCollidersCache`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Looks up or builds the shared `Arc<StaticColliders>` for `(workspace, scene_path)`.
    pub fn get_or_build(
        &self,
        workspace: &ProjectWorkspace,
        scene_path: &str,
    ) -> ArgusResult<Arc<StaticColliders>> {
        self.get_or_build_with_assets(workspace, scene_path, None)
    }

    /// Looks up or builds the shared `Arc<StaticColliders>` for `(workspace, scene_path)` with an
    /// optional [`AssetCatalog`] for memoized scale-aware `.tcol` hydration.
    pub fn get_or_build_with_assets(
        &self,
        workspace: &ProjectWorkspace,
        scene_path: &str,
        assets: Option<&AssetCatalog>,
    ) -> ArgusResult<Arc<StaticColliders>> {
        Ok(self
            .get_or_build_with_geometry_and_assets(workspace, scene_path, assets)?
            .0)
    }

    /// Looks up or builds both the shared `Arc<StaticColliders>` and [`SceneGeometrySummary`]
    /// for `(workspace, scene_path)`.
    pub fn get_or_build_with_geometry(
        &self,
        workspace: &ProjectWorkspace,
        scene_path: &str,
    ) -> ArgusResult<(Arc<StaticColliders>, SceneGeometrySummary)> {
        self.get_or_build_with_geometry_and_assets(workspace, scene_path, None)
    }

    /// Looks up or builds both the shared `Arc<StaticColliders>` and [`SceneGeometrySummary`]
    /// for `(workspace, scene_path)` keyed by `(workspace_revision_hex, catalog_rev,
    /// canonical_scene_dir)`.
    pub fn get_or_build_with_geometry_and_assets(
        &self,
        workspace: &ProjectWorkspace,
        scene_path: &str,
        assets: Option<&AssetCatalog>,
    ) -> ArgusResult<(Arc<StaticColliders>, SceneGeometrySummary)> {
        let (scene_dir, _) =
            workspace
                .lookup_scene(scene_path)
                .ok_or_else(|| ArgusError::SceneNotFound {
                    scene: scene_path.to_owned(),
                })?;
        let catalog_rev = assets.map_or(0, AssetCatalog::catalog_rev);
        let key = (
            workspace.revision_hash()?,
            catalog_rev,
            scene_dir.to_owned(),
        );
        {
            let guard = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(found) = guard.get(&key) {
                return Ok(found.clone());
            }
        }
        let built = build_static_colliders_and_geometry_with_assets(workspace, scene_dir, assets)?;
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.entry(key).or_insert_with(|| built.clone());
        Ok(entry.clone())
    }

    /// Clears all cached entries.
    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

/// Resolves all entities in `scene_path` (including propagated world transforms for parented
/// static entities) and builds an immutable, `Arc`-shareable [`StaticColliders`] matching
/// `workspace.config.to_world_profile_config()`.
pub fn build_static_colliders(
    workspace: &ProjectWorkspace,
    scene_path: &str,
) -> ArgusResult<Arc<StaticColliders>> {
    build_static_colliders_with_assets(workspace, scene_path, None)
}

/// Resolves all entities in `scene_path` and builds an immutable, `Arc`-shareable
/// [`StaticColliders`], hydrating any bound cooked `.tcol` colliders from `assets` in `Full3D`
/// mode with `(content_hash, quantized_world_scale)` memoization.
pub fn build_static_colliders_with_assets(
    workspace: &ProjectWorkspace,
    scene_path: &str,
    assets: Option<&AssetCatalog>,
) -> ArgusResult<Arc<StaticColliders>> {
    Ok(build_static_colliders_and_geometry_with_assets(workspace, scene_path, assets)?.0)
}

/// Extracts a deterministic [`SceneGeometrySummary`] (all static and dynamic colliders with
/// Frame-0 propagated poses, flags, and entity names) for `scene_path`.
pub fn extract_scene_geometry(
    workspace: &ProjectWorkspace,
    scene_path: &str,
) -> ArgusResult<SceneGeometrySummary> {
    extract_scene_geometry_with_assets(workspace, scene_path, None)
}

/// Extracts a deterministic [`SceneGeometrySummary`] for `scene_path`, including any bound cooked
/// `.tcol` colliders hydrated from `assets` in `Full3D` mode.
pub fn extract_scene_geometry_with_assets(
    workspace: &ProjectWorkspace,
    scene_path: &str,
    assets: Option<&AssetCatalog>,
) -> ArgusResult<SceneGeometrySummary> {
    if let Some((_, summary)) =
        try_build_static_colliders_and_geometry_fast(workspace, scene_path, false, assets)?
    {
        return Ok(summary);
    }
    Ok(build_static_colliders_and_geometry_slow(workspace, scene_path, assets)?.1)
}

/// Builds both the shared `Arc<StaticColliders>` and the deterministic [`SceneGeometrySummary`]
/// from a single Frame-0 pass over `scene_path`.
pub fn build_static_colliders_and_geometry(
    workspace: &ProjectWorkspace,
    scene_path: &str,
) -> ArgusResult<(Arc<StaticColliders>, SceneGeometrySummary)> {
    build_static_colliders_and_geometry_with_assets(workspace, scene_path, None)
}

/// Builds both the shared `Arc<StaticColliders>` and the deterministic [`SceneGeometrySummary`]
/// from a single Frame-0 pass over `scene_path`, hydrating bound cooked `.tcol` colliders from
/// `assets` in `Full3D` mode.
pub fn build_static_colliders_and_geometry_with_assets(
    workspace: &ProjectWorkspace,
    scene_path: &str,
    assets: Option<&AssetCatalog>,
) -> ArgusResult<(Arc<StaticColliders>, SceneGeometrySummary)> {
    if let Some((Some(statics), summary)) =
        try_build_static_colliders_and_geometry_fast(workspace, scene_path, true, assets)?
    {
        return Ok((statics, summary));
    }
    build_static_colliders_and_geometry_slow(workspace, scene_path, assets)
}

const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0;
const ALLOWED_STATIC_FLAGS_MASK: u8 =
    ColliderFlags::STATIC | ColliderFlags::SENSOR | ColliderFlags::ONE_WAY;

/// Pre-indexed zero-clone lookup over resolved prefabs by canonical path or unique semantic ID.
pub(crate) struct FastPrefabIndex<'a> {
    resolved: &'a BTreeMap<String, ResolvedPrefab>,
    unique_by_id: BTreeMap<&'a str, &'a ResolvedPrefab>,
}

impl<'a> FastPrefabIndex<'a> {
    pub(crate) fn new(resolved: &'a BTreeMap<String, ResolvedPrefab>) -> Self {
        let mut unique_by_id: BTreeMap<&'a str, &'a ResolvedPrefab> = BTreeMap::new();
        let mut ambiguous: BTreeSet<&'a str> = BTreeSet::new();
        for prefab in resolved.values() {
            let id = prefab.id.as_str();
            if ambiguous.contains(id) {
                continue;
            }
            if unique_by_id.remove(id).is_some() {
                ambiguous.insert(id);
            } else {
                unique_by_id.insert(id, prefab);
            }
        }
        Self {
            resolved,
            unique_by_id,
        }
    }

    #[inline]
    pub(crate) fn lookup(&self, prefab_ref: &str) -> Option<&'a ResolvedPrefab> {
        self.resolved
            .get(prefab_ref)
            .or_else(|| self.unique_by_id.get(prefab_ref).copied())
    }
}

/// Native geometry-relevant POD components extracted directly from an [`EntitySpec`] and its
/// optional [`ResolvedPrefab`] without cloning or materializing `ComponentMap`s.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct ExtractedEntityGeometry {
    pub(crate) local_transform: Option<Transform3D>,
    pub(crate) explicit_global: Option<GlobalTransform3D>,
    pub(crate) collider: Option<Collider>,
    pub(crate) rigid_body_type: Option<u8>,
}

/// Single validated entity slot ready for topological Frame-0 pose propagation and geometry checks.
#[derive(Clone, Debug)]
pub(crate) struct ValidatedEntitySlot<'a> {
    pub(crate) id: &'a str,
    pub(crate) layer_idx: usize,
    pub(crate) parent_slot: Option<usize>,
    pub(crate) depth: usize,
    pub(crate) geom: ExtractedEntityGeometry,
    pub(crate) assets: Option<Cow<'a, EntityAssetBindings>>,
}

/// Resolves the effective cooked collider asset path bound by `assets` according to Rev 1
/// precedence:
/// 1. `assets.collider_mesh` when `Some(path)`.
/// 2. Else `assets.mesh` when `assets.uses_mesh_collider()` is `true`.
/// 3. Else `None`.
#[inline]
pub(crate) fn effective_collider_asset(assets: &EntityAssetBindings) -> Option<&str> {
    if let Some(ref path) = assets.collider_mesh {
        Some(path.as_str())
    } else if assets.uses_mesh_collider() {
        assets.mesh.as_deref()
    } else {
        None
    }
}

/// Returns `true` if a bound cooked collider on an entity with `rigid_body_type` and `assets`
/// participates in the static scene collider set (`StaticColliderSet3D`) rather than belonging to
/// a dynamic/kinematic body.
#[inline]
pub(crate) fn is_effective_asset_collider_static(
    rigid_body_type: Option<u8>,
    assets: &EntityAssetBindings,
) -> bool {
    let has_non_fixed_rb = rigid_body_type.is_some_and(|bt| bt != RigidBodyType::Fixed as u8);
    let explicit_static = assets
        .collider_flags
        .is_some_and(|f| (f & ColliderFlags::STATIC) != 0);
    !has_non_fixed_rb || explicit_static
}

#[inline]
pub(crate) fn is_valid_relative_path_str(path: &str) -> bool {
    if path.is_empty()
        || path.starts_with('/')
        || path.contains('\\')
        || path.contains(':')
        || path.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return false;
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return false;
        }
    }
    true
}

#[inline]
pub(crate) fn is_valid_prefab_ref_str(reference: &str) -> bool {
    if reference.is_empty() {
        return false;
    }
    if reference.contains('/')
        || reference.contains('\\')
        || reference.contains(':')
        || reference == "."
        || reference == ".."
    {
        is_valid_relative_path_str(reference)
    } else {
        is_valid_semantic_id(reference)
    }
}

#[inline]
pub(crate) fn is_entity_invariants_fast_valid(entity: &EntitySpec) -> bool {
    if !is_valid_semantic_id(&entity.id) {
        return false;
    }
    if let Some(ref parent) = entity.parent
        && (!is_valid_semantic_id(parent) || parent == &entity.id)
    {
        return false;
    }
    if let Some(ref prefab) = entity.prefab {
        is_valid_prefab_ref_str(prefab) && entity.components.is_empty()
    } else {
        entity.overrides.is_empty() && entity.removed_components.is_empty()
    }
}

#[inline]
fn decode_f32_json(value: &Value) -> Option<f32> {
    let raw = value.as_f64()?;
    if !raw.is_finite() {
        return None;
    }
    let narrowed = raw as f32;
    if !narrowed.is_finite() {
        return None;
    }
    Some(canonicalize_zero_f32(narrowed))
}

#[inline]
fn is_valid_f32_json(value: &Value) -> bool {
    decode_f32_json(value).is_some()
}

#[inline]
fn decode_signed_int_json(value: &Value, min: i64, max: i64) -> Option<i64> {
    let Value::Number(num) = value else {
        return None;
    };
    let parsed = if let Some(v) = num.as_i64() {
        v
    } else if let Some(u) = num.as_u64() {
        i64::try_from(u).ok()?
    } else {
        let f = num.as_f64()?;
        if !f.is_finite() || f.fract() != 0.0 || f.abs() > MAX_EXACT_F64_INT {
            return None;
        }
        let v = f as i64;
        if (v as f64) != f {
            return None;
        }
        v
    };
    (parsed >= min && parsed <= max).then_some(parsed)
}

#[inline]
fn decode_unsigned_int_json(value: &Value, max: u64) -> Option<u64> {
    let Value::Number(num) = value else {
        return None;
    };
    let parsed = if let Some(v) = num.as_u64() {
        v
    } else if num.as_i64().is_some() {
        return None;
    } else {
        let f = num.as_f64()?;
        if !f.is_finite() || f < 0.0 || f.fract() != 0.0 || f > MAX_EXACT_F64_INT {
            return None;
        }
        let v = f as u64;
        if (v as f64) != f {
            return None;
        }
        v
    };
    (parsed <= max).then_some(parsed)
}

#[inline]
fn decode_u8_json(value: &Value) -> Option<u8> {
    decode_unsigned_int_json(value, u64::from(u8::MAX)).and_then(|v| u8::try_from(v).ok())
}

#[inline]
fn decode_u32_json(value: &Value) -> Option<u32> {
    decode_unsigned_int_json(value, u64::from(u32::MAX)).and_then(|v| u32::try_from(v).ok())
}

#[inline]
fn decode_vec3_json(value: &Value) -> Option<[f32; 3]> {
    let arr = value.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some([
        decode_f32_json(&arr[0])?,
        decode_f32_json(&arr[1])?,
        decode_f32_json(&arr[2])?,
    ])
}

#[inline]
fn decode_vec4_json(value: &Value) -> Option<[f32; 4]> {
    let arr = value.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    Some([
        decode_f32_json(&arr[0])?,
        decode_f32_json(&arr[1])?,
        decode_f32_json(&arr[2])?,
        decode_f32_json(&arr[3])?,
    ])
}

/// Zero-allocation POD value validator matching `ComponentTypeRegistry::canonicalize_and_validate_field`.
pub(crate) fn is_valid_pod_value(field_type: PodFieldType, value: &Value) -> bool {
    match field_type {
        PodFieldType::F32 => is_valid_f32_json(value),
        PodFieldType::F64 => value.as_f64().is_some_and(f64::is_finite),
        PodFieldType::I8 => {
            decode_signed_int_json(value, i64::from(i8::MIN), i64::from(i8::MAX)).is_some()
        }
        PodFieldType::U8 => decode_unsigned_int_json(value, u64::from(u8::MAX)).is_some(),
        PodFieldType::I16 => {
            decode_signed_int_json(value, i64::from(i16::MIN), i64::from(i16::MAX)).is_some()
        }
        PodFieldType::U16 => decode_unsigned_int_json(value, u64::from(u16::MAX)).is_some(),
        PodFieldType::I32 => {
            decode_signed_int_json(value, i64::from(i32::MIN), i64::from(i32::MAX)).is_some()
        }
        PodFieldType::U32 => decode_unsigned_int_json(value, u64::from(u32::MAX)).is_some(),
        PodFieldType::I64 => decode_signed_int_json(value, i64::MIN, i64::MAX).is_some(),
        PodFieldType::U64 => decode_unsigned_int_json(value, u64::MAX).is_some(),
        PodFieldType::Bool => value.is_boolean(),
        PodFieldType::Vec2 => value
            .as_array()
            .is_some_and(|a| a.len() == 2 && is_valid_f32_json(&a[0]) && is_valid_f32_json(&a[1])),
        PodFieldType::Vec3 => decode_vec3_json(value).is_some(),
        PodFieldType::Vec4 | PodFieldType::Quat => decode_vec4_json(value).is_some(),
        PodFieldType::Entity => match value {
            Value::Null => true,
            Value::Array(arr) => {
                arr.len() == 2
                    && decode_u32_json(&arr[0]).is_some()
                    && decode_u32_json(&arr[1]).is_some()
            }
            Value::Object(map) => {
                map.len() == 2
                    && map.get("index").and_then(decode_u32_json).is_some()
                    && map.get("generation").and_then(decode_u32_json).is_some()
            }
            _ => false,
        },
        PodFieldType::Handle => match value {
            Value::Null => true,
            other => decode_u32_json(other).is_some(),
        },
    }
}

type ComponentSources<'a> = (
    Option<&'a BTreeMap<String, Value>>,
    Option<&'a BTreeMap<String, Value>>,
);

#[inline]
fn resolve_component_sources<'a>(
    comp_name: &str,
    entity: &'a EntitySpec,
    parent_prefab: Option<&'a ResolvedPrefab>,
) -> Option<ComponentSources<'a>> {
    if entity.prefab.is_some() {
        let prefab = parent_prefab?;
        let inherited = if entity.removed_components.contains(comp_name) {
            None
        } else {
            prefab.components.get(comp_name)
        };
        let overrides = entity.overrides.get(comp_name);
        if overrides.is_none() && inherited.is_none() {
            None
        } else {
            Some((overrides, inherited))
        }
    } else {
        entity
            .components
            .get(comp_name)
            .map(|direct| (Some(direct), None))
    }
}

#[inline]
fn lookup_source_field<'a>(sources: ComponentSources<'a>, field: &str) -> Option<&'a Value> {
    sources
        .0
        .and_then(|m| m.get(field))
        .or_else(|| sources.1.and_then(|m| m.get(field)))
}

/// Validates an [`EntitySpec`] in place against `registry` and `prefab_index` with zero heap
/// allocations and simultaneously extracts [`ExtractedEntityGeometry`].
///
/// Returns `Err(())` if any structural, prefab, `removed_components`, derived-`Parent`, or POD
/// field invariant fails so the caller can invoke `tethys_scene::resolve_entity_at_path` on the
/// cold error path for exact diagnostic parity.
pub(crate) fn validate_and_extract_entity_fast<'a>(
    entity: &'a EntitySpec,
    registry: &ComponentTypeRegistry,
    prefab_index: &FastPrefabIndex<'a>,
) -> Result<
    (
        ExtractedEntityGeometry,
        Option<Cow<'a, EntityAssetBindings>>,
    ),
    (),
> {
    if !is_entity_invariants_fast_valid(entity) {
        return Err(());
    }

    let parent_prefab = if let Some(ref prefab_ref) = entity.prefab {
        let Some(resolved) = prefab_index.lookup(prefab_ref) else {
            return Err(());
        };
        if entity.removed_components.contains(Parent::NAME) {
            return Err(());
        }
        for removed in &entity.removed_components {
            if registry.get(removed).is_none() || !resolved.components.contains_key(removed) {
                return Err(());
            }
        }
        if resolved.components.contains_key(Parent::NAME)
            && !entity.removed_components.contains(Parent::NAME)
        {
            return Err(());
        }
        Some(resolved)
    } else {
        None
    };

    let resolved_assets = if entity.assets.is_empty() {
        parent_prefab
            .filter(|p| !p.assets.is_empty())
            .map(|p| Cow::Borrowed(&p.assets))
    } else {
        let clean = entity
            .assets
            .validate_and_canonicalize("")
            .map_err(|_| ())?;
        let merged = match parent_prefab {
            Some(p) if !p.assets.is_empty() => EntityAssetBindings::inherit_from(&p.assets, &clean),
            _ => EntityAssetBindings::inherit_from(&EntityAssetBindings::default(), &clean),
        };
        (!merged.is_empty()).then_some(Cow::Owned(merged))
    };

    let active_map = if entity.prefab.is_some() {
        &entity.overrides
    } else {
        &entity.components
    };
    if active_map.contains_key(Parent::NAME) {
        return Err(());
    }

    for (comp_name, fields) in active_map {
        let Some(comp_spec) = registry.get(comp_name) else {
            return Err(());
        };
        for (field_name, field_val) in fields {
            let Some(field_spec) = comp_spec.fields.get(field_name) else {
                return Err(());
            };
            if !is_valid_pod_value(field_spec.field_type, field_val) {
                return Err(());
            }
        }
    }

    let local_transform =
        if let Some(src) = resolve_component_sources(Transform3D::NAME, entity, parent_prefab) {
            let mut tf = Transform3D::IDENTITY;
            if let Some(v) = lookup_source_field(src, "pos") {
                tf.pos = decode_vec3_json(v).ok_or(())?;
            }
            if let Some(v) = lookup_source_field(src, "rot") {
                tf.rot = decode_vec4_json(v).ok_or(())?;
            }
            if let Some(v) = lookup_source_field(src, "scale") {
                tf.scale = decode_vec3_json(v).ok_or(())?;
            }
            Some(tf)
        } else {
            None
        };

    let explicit_global = if let Some(src) =
        resolve_component_sources(GlobalTransform3D::NAME, entity, parent_prefab)
    {
        let mut gt = GlobalTransform3D::IDENTITY;
        if let Some(v) = lookup_source_field(src, "col0") {
            gt.cols[0] = decode_vec4_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "col1") {
            gt.cols[1] = decode_vec4_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "col2") {
            gt.cols[2] = decode_vec4_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "col3") {
            gt.cols[3] = decode_vec4_json(v).ok_or(())?;
        }
        Some(gt)
    } else {
        None
    };

    let collider =
        if let Some(src) = resolve_component_sources(Collider::NAME, entity, parent_prefab) {
            let mut col = Collider::default();
            if let Some(v) = lookup_source_field(src, "shape_kind") {
                col.shape_kind = decode_u8_json(v).ok_or(())?;
            }
            if let Some(v) = lookup_source_field(src, "flags") {
                col.flags = decode_u8_json(v).ok_or(())?;
            }
            if let Some(v) = lookup_source_field(src, "half_extents") {
                col.half_extents = decode_vec3_json(v).ok_or(())?;
            }
            if let Some(v) = lookup_source_field(src, "offset") {
                col.offset = decode_vec3_json(v).ok_or(())?;
            }
            if let Some(v) = lookup_source_field(src, "friction") {
                col.friction = decode_f32_json(v).ok_or(())?;
            }
            if let Some(v) = lookup_source_field(src, "restitution") {
                col.restitution = decode_f32_json(v).ok_or(())?;
            }
            if let Some(v) = lookup_source_field(src, "density") {
                col.density = decode_f32_json(v).ok_or(())?;
            }
            if let Some(v) = lookup_source_field(src, "collision_groups") {
                col.collision_groups = decode_u32_json(v).ok_or(())?;
            }
            if let Some(v) = lookup_source_field(src, "collision_mask") {
                col.collision_mask = decode_u32_json(v).ok_or(())?;
            }
            Some(col)
        } else {
            None
        };

    let rigid_body_type =
        if let Some(src) = resolve_component_sources(RigidBody::NAME, entity, parent_prefab) {
            if let Some(v) = lookup_source_field(src, "body_type") {
                Some(decode_u8_json(v).ok_or(())?)
            } else {
                Some(RigidBodyType::Dynamic as u8)
            }
        } else {
            None
        };

    if let Some(src) = resolve_component_sources(Camera3D::NAME, entity, parent_prefab) {
        let mut cam = Camera3D::default();
        if let Some(v) = lookup_source_field(src, "target") {
            cam.target = decode_vec3_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "up") {
            cam.up = decode_vec3_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "fov_deg") {
            cam.fov_deg = decode_f32_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "near") {
            cam.near = decode_f32_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "far") {
            cam.far = decode_f32_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "flags") {
            cam.flags = decode_u32_json(v).ok_or(())?;
        }
        cam.canonicalize();
        cam.validate().map_err(|_| ())?;
    }

    if let Some(src) = resolve_component_sources(PointLight::NAME, entity, parent_prefab) {
        let mut light = PointLight::default();
        if let Some(v) = lookup_source_field(src, "color") {
            light.color = decode_vec3_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "intensity") {
            light.intensity = decode_f32_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "range") {
            light.range = decode_f32_json(v).ok_or(())?;
        }
        if let Some(v) = lookup_source_field(src, "flags") {
            light.flags = decode_u32_json(v).ok_or(())?;
        }
        light.canonicalize();
        light.validate().map_err(|_| ())?;
    }

    Ok((
        ExtractedEntityGeometry {
            local_transform,
            explicit_global,
            collider,
            rigid_body_type,
        },
        resolved_assets,
    ))
}

fn validate_static_material_and_flags(collider: &Collider) -> SimResult<()> {
    let friction =
        canonicalize_zero_f32(ensure_finite_f32(collider.friction, "Collider::friction")?);
    let restitution = canonicalize_zero_f32(ensure_finite_f32(
        collider.restitution,
        "Collider::restitution",
    )?);
    if friction < 0.0 {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "collider friction must be non-negative",
        });
    }
    if restitution < 0.0 {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "collider restitution must be non-negative",
        });
    }
    let normalized_flags = collider.flags | ColliderFlags::STATIC;
    if (normalized_flags & !ALLOWED_STATIC_FLAGS_MASK) != 0 {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "unknown flag bits in static collider specification",
        });
    }
    Ok(())
}

pub(crate) fn validate_static_collider_2d(
    collider: &Collider,
    shape_kind: ColliderShapeKind,
    entity_pos3: [f32; 3],
    entity_rot3: Quat,
    plane: PhysicsPlane,
) -> SimResult<()> {
    let (rot2d, _) = decompose_quat_2d(entity_rot3, plane)?;
    let _ = rot2d.validate()?;
    let (p0, p1) = match plane {
        PhysicsPlane::XY => (entity_pos3[0], entity_pos3[1]),
        PhysicsPlane::XZ => (entity_pos3[0], entity_pos3[2]),
    };
    let (ox, oy) = match plane {
        PhysicsPlane::XY => (collider.offset[0], collider.offset[1]),
        PhysicsPlane::XZ => (collider.offset[0], collider.offset[2]),
    };
    let rot_ox = rot2d.cos * ox - rot2d.sin * oy;
    let rot_oy = rot2d.sin * ox + rot2d.cos * oy;
    let _ = ensure_finite_f32(p0 + rot_ox, "StaticColliderSpec2D::x")?;
    let _ = ensure_finite_f32(p1 + rot_oy, "StaticColliderSpec2D::y")?;
    validate_static_material_and_flags(collider)?;

    match shape_kind {
        ColliderShapeKind::Cuboid => {
            let hx = ensure_finite_f32(collider.half_extents[0], "cuboid hx")?;
            let raw_hy = match plane {
                PhysicsPlane::XY => collider.half_extents[1],
                PhysicsPlane::XZ => {
                    if collider.half_extents[2] > 0.0 {
                        collider.half_extents[2]
                    } else {
                        collider.half_extents[1]
                    }
                }
            };
            let hy = ensure_finite_f32(raw_hy, "cuboid hy")?;
            if hx <= 0.0 || hy <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "2D cuboid half-extents must be strictly positive",
                });
            }
        }
        ColliderShapeKind::Ball => {
            let r = ensure_finite_f32(collider.ball_radius(), "ball radius")?;
            if r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "2D ball radius must be strictly positive",
                });
            }
        }
        ColliderShapeKind::CapsuleY => match plane {
            PhysicsPlane::XY => {
                let hh = ensure_finite_f32(collider.capsule_half_height(), "capsule half_height")?;
                let r = ensure_finite_f32(collider.capsule_radius(), "capsule radius")?;
                if hh < 0.0 || r <= 0.0 {
                    return Err(SimError::InvalidPhysicsConfig {
                        reason: "2D capsule requires half_height >= 0 and radius > 0",
                    });
                }
            }
            PhysicsPlane::XZ => {
                let r = ensure_finite_f32(collider.capsule_radius(), "ball radius")?;
                if r <= 0.0 {
                    return Err(SimError::InvalidPhysicsConfig {
                        reason: "2D ball radius must be strictly positive",
                    });
                }
            }
        },
        ColliderShapeKind::CapsuleX => {
            let hh = ensure_finite_f32(collider.capsule_half_height(), "capsule half_height")?;
            let r = ensure_finite_f32(collider.capsule_radius(), "capsule radius")?;
            if hh < 0.0 || r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "2D capsule requires half_height >= 0 and radius > 0",
                });
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_static_collider_3d(
    collider: &Collider,
    shape_kind: ColliderShapeKind,
    world_center3: Vec3,
    world_rot3: Quat,
) -> SimResult<()> {
    let _ = ensure_finite_vec3(world_center3, "StaticColliderSpec3D::pos")?;
    let _ = ensure_unit_quat(world_rot3)?;
    validate_static_material_and_flags(collider)?;

    match shape_kind {
        ColliderShapeKind::Cuboid => {
            let hx = ensure_finite_f32(collider.half_extents[0], "cuboid hx")?;
            let hy = ensure_finite_f32(collider.half_extents[1], "cuboid hy")?;
            let hz = ensure_finite_f32(collider.half_extents[2], "cuboid hz")?;
            if hx <= 0.0 || hy <= 0.0 || hz <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "3D cuboid half-extents must be strictly positive",
                });
            }
        }
        ColliderShapeKind::Ball => {
            let r = ensure_finite_f32(collider.ball_radius(), "ball radius")?;
            if r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "3D ball radius must be strictly positive",
                });
            }
        }
        ColliderShapeKind::CapsuleY | ColliderShapeKind::CapsuleX => {
            let hh = ensure_finite_f32(collider.capsule_half_height(), "capsule half_height")?;
            let r = ensure_finite_f32(collider.capsule_radius(), "capsule radius")?;
            if hh < 0.0 || r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "3D capsule requires half_height >= 0 and radius > 0",
                });
            }
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn resolve_slot_world_pose_3d(
    slot_idx: usize,
    slots: &[ValidatedEntitySlot<'_>],
    globals: &[Option<GlobalTransform3D>],
) -> ([f32; 3], Quat) {
    let (pos, rot, _) = resolve_slot_world_pose_and_scale_3d(slot_idx, slots, globals);
    (pos, rot)
}

#[inline]
pub(crate) fn resolve_slot_world_pose_and_scale_3d(
    slot_idx: usize,
    slots: &[ValidatedEntitySlot<'_>],
    globals: &[Option<GlobalTransform3D>],
) -> ([f32; 3], Quat, Vec3) {
    let slot = &slots[slot_idx];
    let has_parent_transform = slot
        .parent_slot
        .is_some_and(|p_idx| slots[p_idx].geom.local_transform.is_some());
    let propagated_global = globals.get(slot_idx).and_then(Option::as_ref);
    resolve_pose_and_scale_from_parts(
        has_parent_transform,
        propagated_global,
        slot.geom.local_transform,
        slot.geom.explicit_global.as_ref(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_cooked_asset_collider_3d(
    entity_name: &str,
    entity_id: EntityId,
    entity_pos3: [f32; 3],
    entity_rot3: Quat,
    entity_scale3: Vec3,
    rigid_body_type: Option<u8>,
    fallback_collider: Option<&Collider>,
    bindings: &EntityAssetBindings,
    target_asset: &str,
    catalog: &AssetCatalog,
    build_static_spec: bool,
) -> ArgusResult<(
    SceneColliderSummary,
    SharedShape3D,
    Option<StaticColliderSpec3D>,
)> {
    let pos_vec = ensure_finite_vec3(Vec3::from_array(entity_pos3), "StaticColliderSpec3D::pos")
        .map_err(SimError::from)?;
    let _ = ensure_unit_quat(entity_rot3).map_err(SimError::from)?;
    let shared_shape = catalog
        .get_or_hydrate_collider(target_asset, entity_scale3)
        .map_err(|err| ArgusError::InvalidConfig {
            reason: err.to_string(),
        })?;

    let is_static = is_effective_asset_collider_static(rigid_body_type, bindings);
    let raw_flags = if is_static {
        bindings.collider_flags.unwrap_or(ColliderFlags::STATIC) | ColliderFlags::STATIC
    } else {
        bindings.collider_flags.unwrap_or(0)
    };
    if is_static && (raw_flags & !ALLOWED_STATIC_FLAGS_MASK) != 0 {
        return Err(ArgusError::Sim(SimError::InvalidPhysicsConfig {
            reason: "unknown flag bits in static collider specification",
        }));
    }

    let groups = bindings
        .collision_groups
        .or_else(|| fallback_collider.map(|c| c.collision_groups))
        .unwrap_or(u32::MAX);
    let mask = bindings
        .collision_mask
        .or_else(|| fallback_collider.map(|c| c.collision_mask))
        .unwrap_or(u32::MAX);

    let canonical_pos = [
        canonicalize_zero_f32(pos_vec.x),
        canonicalize_zero_f32(pos_vec.y),
        canonicalize_zero_f32(pos_vec.z),
    ];
    let canonical_rot = [
        canonicalize_zero_f32(entity_rot3.x),
        canonicalize_zero_f32(entity_rot3.y),
        canonicalize_zero_f32(entity_rot3.z),
        canonicalize_zero_f32(entity_rot3.w),
    ];

    let unit_quat = rapier3d::na::UnitQuaternion::new_unchecked(rapier3d::na::Quaternion::new(
        canonical_rot[3],
        canonical_rot[0],
        canonical_rot[1],
        canonical_rot[2],
    ));
    let iso = rapier3d::math::Isometry::from_parts(
        rapier3d::na::Translation3::new(canonical_pos[0], canonical_pos[1], canonical_pos[2]),
        unit_quat,
    );
    let aabb = shared_shape.compute_aabb(&iso);
    let aabb_center = [
        canonicalize_zero_f32((aabb.mins.x + aabb.maxs.x) * 0.5),
        canonicalize_zero_f32((aabb.mins.y + aabb.maxs.y) * 0.5),
        canonicalize_zero_f32((aabb.mins.z + aabb.maxs.z) * 0.5),
    ];
    let aabb_half_extents = [
        canonicalize_zero_f32(((aabb.maxs.x - aabb.mins.x) * 0.5).max(1.0e-4)),
        canonicalize_zero_f32(((aabb.maxs.y - aabb.mins.y) * 0.5).max(1.0e-4)),
        canonicalize_zero_f32(((aabb.maxs.z - aabb.mins.z) * 0.5).max(1.0e-4)),
    ];

    let summary = SceneColliderSummary {
        entity_name: entity_name.to_owned(),
        entity_index: entity_id.index,
        entity_generation: entity_id.generation,
        shape: ColliderShapeSummary::Cuboid,
        half_extents: aabb_half_extents,
        local_offset: [
            canonicalize_zero_f32(aabb_center[0] - canonical_pos[0]),
            canonicalize_zero_f32(aabb_center[1] - canonical_pos[1]),
            canonicalize_zero_f32(aabb_center[2] - canonical_pos[2]),
        ],
        world_position: aabb_center,
        world_rotation: canonical_rot,
        flags: raw_flags,
        is_static,
        is_sensor: (raw_flags & ColliderFlags::SENSOR) != 0,
        is_one_way: (raw_flags & ColliderFlags::ONE_WAY) != 0,
        collision_groups: groups,
        collision_mask: mask,
    };

    let spec_opt = if is_static && build_static_spec {
        let mut spec = StaticColliderSpec3D::custom_shape(
            Vec3::from_array(canonical_pos),
            shared_shape.clone(),
        )
        .with_entity(Some(entity_id))
        .with_rotation(entity_rot3)
        .with_groups(groups, mask)
        .with_flags(raw_flags);
        if let Some(col) = fallback_collider {
            validate_static_material_and_flags(col)?;
            spec = spec
                .with_friction(col.friction)
                .with_restitution(col.restitution);
        }
        Some(spec)
    } else {
        if is_static && let Some(col) = fallback_collider {
            validate_static_material_and_flags(col)?;
        }
        None
    };

    Ok((summary, shared_shape, spec_opt))
}

/// Propagates world transforms across pre-validated `slots` in deterministic `(depth, layer_idx, id)`
/// Frame-0 order and builds [`SceneGeometrySummary`] plus optional `Arc<StaticColliders>`.
pub(crate) fn build_geometry_and_optional_statics(
    scene_dir: &str,
    scene_id: &str,
    profile: WorldProfileConfig,
    slots: &[ValidatedEntitySlot<'_>],
    has_any_parent: bool,
    build_static_arc: bool,
    assets: Option<&AssetCatalog>,
) -> ArgusResult<(Option<Arc<StaticColliders>>, SceneGeometrySummary)> {
    let mut spawn_order_slots: Vec<usize> = (0..slots.len()).collect();
    spawn_order_slots.sort_by(|&a, &b| {
        (slots[a].depth, slots[a].layer_idx, slots[a].id).cmp(&(
            slots[b].depth,
            slots[b].layer_idx,
            slots[b].id,
        ))
    });

    let mut globals: Vec<Option<GlobalTransform3D>> = if has_any_parent {
        vec![None; slots.len()]
    } else {
        Vec::new()
    };
    if has_any_parent {
        for &slot_idx in &spawn_order_slots {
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
    }

    let mut static_summaries = Vec::new();
    let mut dynamic_summaries = Vec::new();

    match profile.world_profile()? {
        WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
            let plane = profile.plane()?;
            let mut builder_2d = build_static_arc.then(StaticColliderSet2D::builder);

            for (rank, &slot_idx) in spawn_order_slots.iter().enumerate() {
                let slot = &slots[slot_idx];
                let Some(collider) = slot.geom.collider else {
                    continue;
                };
                let entity_id = EntityId {
                    index: u32::try_from(rank).unwrap_or(u32::MAX),
                    generation: 1,
                };
                let shape_kind = collider.kind()?;
                let (entity_pos3, entity_rot3) =
                    resolve_slot_world_pose_3d(slot_idx, slots, &globals);
                let offset3 = Vec3::from_array(collider.offset);
                let world_center3 = Vec3::from_array(entity_pos3) + (entity_rot3 * offset3);
                let canonical_center3 = [
                    canonicalize_zero_f32(world_center3.x),
                    canonicalize_zero_f32(world_center3.y),
                    canonicalize_zero_f32(world_center3.z),
                ];
                let canonical_rot = [
                    canonicalize_zero_f32(entity_rot3.x),
                    canonicalize_zero_f32(entity_rot3.y),
                    canonicalize_zero_f32(entity_rot3.z),
                    canonicalize_zero_f32(entity_rot3.w),
                ];

                let summary = SceneColliderSummary {
                    entity_name: slot.id.to_owned(),
                    entity_index: entity_id.index,
                    entity_generation: entity_id.generation,
                    shape: ColliderShapeSummary::from(shape_kind),
                    half_extents: collider.half_extents,
                    local_offset: collider.offset,
                    world_position: canonical_center3,
                    world_rotation: canonical_rot,
                    flags: collider.flags,
                    is_static: collider.is_static(),
                    is_sensor: collider.is_sensor(),
                    is_one_way: collider.is_one_way(),
                    collision_groups: collider.collision_groups,
                    collision_mask: collider.collision_mask,
                };

                if collider.is_static() {
                    if let Some(ref mut b2d) = builder_2d {
                        let spec_2d = build_static_spec_2d(
                            entity_id,
                            &collider,
                            shape_kind,
                            entity_pos3,
                            entity_rot3,
                            plane,
                        )?;
                        b2d.add_collider(spec_2d);
                    } else {
                        validate_static_collider_2d(
                            &collider,
                            shape_kind,
                            entity_pos3,
                            entity_rot3,
                            plane,
                        )?;
                    }
                    static_summaries.push(summary);
                } else {
                    dynamic_summaries.push(summary);
                }
            }

            let static_colliders = match builder_2d {
                Some(b2d) => {
                    if b2d.is_empty() {
                        Some(Arc::new(StaticColliders::None))
                    } else {
                        Some(Arc::new(StaticColliders::from(b2d.build_arc()?)))
                    }
                }
                None => None,
            };
            Ok((
                static_colliders,
                SceneGeometrySummary {
                    scene_dir: scene_dir.to_owned(),
                    scene_id: scene_id.to_owned(),
                    static_colliders: static_summaries,
                    dynamic_colliders: dynamic_summaries,
                },
            ))
        }
        WorldProfile::Full3D => {
            let mut builder_3d = build_static_arc.then(StaticColliderSet3D::builder);

            for (rank, &slot_idx) in spawn_order_slots.iter().enumerate() {
                let slot = &slots[slot_idx];
                let entity_id = EntityId {
                    index: u32::try_from(rank).unwrap_or(u32::MAX),
                    generation: 1,
                };

                if let (Some(catalog), Some(bindings)) = (assets, slot.assets.as_deref())
                    && let Some(target_asset) = effective_collider_asset(bindings)
                {
                    let (entity_pos3, entity_rot3, entity_scale3) =
                        resolve_slot_world_pose_and_scale_3d(slot_idx, slots, &globals);
                    let (summary, _shape, spec_opt) = build_cooked_asset_collider_3d(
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
                        builder_3d.is_some(),
                    )?;
                    if summary.is_static {
                        if let (Some(b3d), Some(spec_3d)) = (builder_3d.as_mut(), spec_opt) {
                            b3d.add_collider(spec_3d);
                        }
                        static_summaries.push(summary);
                    } else {
                        dynamic_summaries.push(summary);
                    }
                    continue;
                }

                let Some(collider) = slot.geom.collider else {
                    continue;
                };
                let shape_kind = collider.kind()?;
                let (entity_pos3, entity_rot3) =
                    resolve_slot_world_pose_3d(slot_idx, slots, &globals);
                let offset3 = Vec3::from_array(collider.offset);
                let world_center3 = Vec3::from_array(entity_pos3) + (entity_rot3 * offset3);
                let canonical_center3 = [
                    canonicalize_zero_f32(world_center3.x),
                    canonicalize_zero_f32(world_center3.y),
                    canonicalize_zero_f32(world_center3.z),
                ];
                let canonical_rot = [
                    canonicalize_zero_f32(entity_rot3.x),
                    canonicalize_zero_f32(entity_rot3.y),
                    canonicalize_zero_f32(entity_rot3.z),
                    canonicalize_zero_f32(entity_rot3.w),
                ];

                let summary = SceneColliderSummary {
                    entity_name: slot.id.to_owned(),
                    entity_index: entity_id.index,
                    entity_generation: entity_id.generation,
                    shape: ColliderShapeSummary::from(shape_kind),
                    half_extents: collider.half_extents,
                    local_offset: collider.offset,
                    world_position: canonical_center3,
                    world_rotation: canonical_rot,
                    flags: collider.flags,
                    is_static: collider.is_static(),
                    is_sensor: collider.is_sensor(),
                    is_one_way: collider.is_one_way(),
                    collision_groups: collider.collision_groups,
                    collision_mask: collider.collision_mask,
                };

                if collider.is_static() {
                    if let Some(ref mut b3d) = builder_3d {
                        let spec_3d = build_static_spec_3d(
                            entity_id,
                            &collider,
                            shape_kind,
                            world_center3,
                            entity_rot3,
                        );
                        b3d.add_collider(spec_3d);
                    } else {
                        validate_static_collider_3d(
                            &collider,
                            shape_kind,
                            world_center3,
                            entity_rot3,
                        )?;
                    }
                    static_summaries.push(summary);
                } else {
                    dynamic_summaries.push(summary);
                }
            }

            let static_colliders = match builder_3d {
                Some(b3d) => {
                    if b3d.is_empty() {
                        Some(Arc::new(StaticColliders::None))
                    } else {
                        Some(Arc::new(StaticColliders::from(b3d.build_arc()?)))
                    }
                }
                None => None,
            };
            Ok((
                static_colliders,
                SceneGeometrySummary {
                    scene_dir: scene_dir.to_owned(),
                    scene_id: scene_id.to_owned(),
                    static_colliders: static_summaries,
                    dynamic_colliders: dynamic_summaries,
                },
            ))
        }
    }
}

fn extract_fast_layer_short_name(layer_entry: &str) -> Option<&str> {
    if !is_valid_relative_path_str(layer_entry) {
        return None;
    }
    let trimmed = layer_entry.trim_end_matches(".layer.json");
    let short = trimmed.rsplit('/').next().unwrap_or(trimmed);
    is_valid_semantic_id(short).then_some(short)
}

fn collect_validated_scene_slots<'a>(
    loaded_scene: &'a LoadedScene,
    registry: &ComponentTypeRegistry,
    prefab_index: &FastPrefabIndex<'a>,
) -> Option<(Vec<ValidatedEntitySlot<'a>>, bool)> {
    let mut seen_layers: BTreeSet<&'a str> = BTreeSet::new();
    let mut ordered_docs = Vec::with_capacity(loaded_scene.scene.layers.len());
    for entry in &loaded_scene.scene.layers {
        let short_name = extract_fast_layer_short_name(entry)?;
        if !seen_layers.insert(short_name) {
            return None;
        }
        let doc = loaded_scene.layers.get(short_name)?;
        if doc.schema_version != LAYER_SCHEMA_VERSION || doc.name != short_name {
            return None;
        }
        ordered_docs.push(doc);
    }

    let total_entities: usize = ordered_docs.iter().map(|d| d.entities.len()).sum();
    let mut id_to_slot: BTreeMap<&'a str, usize> = BTreeMap::new();
    let mut raw_parents: Vec<Option<&'a str>> = Vec::with_capacity(total_entities);
    let mut slots: Vec<ValidatedEntitySlot<'a>> = Vec::with_capacity(total_entities);
    let mut has_any_parent = false;

    for (layer_idx, doc) in ordered_docs.iter().enumerate() {
        for entity_spec in &doc.entities {
            let (geom, resolved_assets) =
                validate_and_extract_entity_fast(entity_spec, registry, prefab_index).ok()?;
            let slot_idx = slots.len();
            if id_to_slot
                .insert(entity_spec.id.as_str(), slot_idx)
                .is_some()
            {
                return None;
            }
            if entity_spec.parent.is_some() {
                has_any_parent = true;
            }
            raw_parents.push(entity_spec.parent.as_deref());
            slots.push(ValidatedEntitySlot {
                id: entity_spec.id.as_str(),
                layer_idx,
                parent_slot: None,
                depth: 0,
                geom,
                assets: resolved_assets,
            });
        }
    }

    if has_any_parent {
        for (slot_idx, parent_name) in raw_parents.iter().enumerate() {
            if let Some(p_name) = *parent_name {
                let &p_idx = id_to_slot.get(p_name)?;
                slots[slot_idx].parent_slot = Some(p_idx);
            }
        }

        let n = slots.len();
        let mut state = vec![0u8; n];
        let mut chain: Vec<usize> = Vec::new();
        for start in 0..n {
            if state[start] == 2 {
                continue;
            }
            chain.clear();
            let mut cursor = start;
            loop {
                match state[cursor] {
                    2 => break,
                    1 => return None,
                    _ => {
                        state[cursor] = 1;
                        chain.push(cursor);
                        match slots[cursor].parent_slot {
                            Some(p_idx) => cursor = p_idx,
                            None => break,
                        }
                    }
                }
            }
            for &node in chain.iter().rev() {
                let depth = match slots[node].parent_slot {
                    None => 0,
                    Some(p_idx) => slots[p_idx].depth + 1,
                };
                if depth > MAX_HIERARCHY_DEPTH {
                    return None;
                }
                slots[node].depth = depth;
                state[node] = 2;
            }
        }
    }

    Some((slots, has_any_parent))
}

fn try_build_static_colliders_and_geometry_fast(
    workspace: &ProjectWorkspace,
    scene_path: &str,
    build_static_arc: bool,
    assets: Option<&AssetCatalog>,
) -> ArgusResult<Option<(Option<Arc<StaticColliders>>, SceneGeometrySummary)>> {
    let (scene_dir, loaded_scene) =
        workspace
            .lookup_scene(scene_path)
            .ok_or_else(|| ArgusError::SceneNotFound {
                scene: scene_path.to_owned(),
            })?;

    let tick = workspace.config.to_fixed_tick()?;
    let _ = SimClock::from_fixed_tick(tick)?;
    let profile = workspace.config.to_world_profile_config()?;
    if let Some(ref schema) = workspace.component_schema
        && schema.validate().is_err()
    {
        return Ok(None);
    }

    let prefab_index = FastPrefabIndex::new(&workspace.resolved_prefabs);
    let Some((slots, has_any_parent)) =
        collect_validated_scene_slots(loaded_scene, &workspace.registry, &prefab_index)
    else {
        return Ok(None);
    };

    let built = build_geometry_and_optional_statics(
        scene_dir,
        &loaded_scene.scene.id,
        profile,
        &slots,
        has_any_parent,
        build_static_arc,
        assets,
    )?;
    Ok(Some(built))
}

fn build_static_colliders_and_geometry_slow(
    workspace: &ProjectWorkspace,
    scene_path: &str,
    assets: Option<&AssetCatalog>,
) -> ArgusResult<(Arc<StaticColliders>, SceneGeometrySummary)> {
    let (scene_dir_ref, loaded_scene) =
        workspace
            .lookup_scene(scene_path)
            .ok_or_else(|| ArgusError::SceneNotFound {
                scene: scene_path.to_owned(),
            })?;
    let scene_dir = scene_dir_ref.to_owned();
    let scene_id = loaded_scene.scene.id.clone();

    let tick = workspace.config.to_fixed_tick()?;
    let profile = workspace.config.to_world_profile_config()?;

    let mut probe_world = World::with_seed(0);
    register_sim_defaults(&mut probe_world, SimClock::from_fixed_tick(tick)?, profile)?;
    register_script_events(&mut probe_world)?;
    if let Some(ref schema) = workspace.component_schema {
        schema.stage_into_world(&mut probe_world)?;
    }
    probe_world.seal()?;

    let catalog =
        ComponentCatalog::from_sealed_world(&probe_world, workspace.component_schema.as_ref())?;
    let hydrated = workspace.hydrate_scene_into_world(&scene_dir, &mut probe_world, &catalog)?;
    validate_and_canonicalize_hydrated_components(&mut probe_world, &hydrated)?;

    let mut static_summaries = Vec::new();
    let mut dynamic_summaries = Vec::new();

    match profile.world_profile()? {
        WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
            let plane = profile.plane()?;
            let mut builder_2d = StaticColliderSet2D::builder();

            for semantic_id in &hydrated.spawn_order {
                let entity_id = hydrated.entity_ids[semantic_id];
                let Some(&collider) = probe_world.get::<Collider>(entity_id)? else {
                    continue;
                };
                let shape_kind = collider.kind()?;
                let (entity_pos3, entity_rot3) = resolve_world_pose_3d(&probe_world, entity_id)?;
                let offset3 = Vec3::from_array(collider.offset);
                let world_center3 = Vec3::from_array(entity_pos3) + (entity_rot3 * offset3);
                let canonical_center3 = [
                    canonicalize_zero_f32(world_center3.x),
                    canonicalize_zero_f32(world_center3.y),
                    canonicalize_zero_f32(world_center3.z),
                ];
                let canonical_rot = [
                    canonicalize_zero_f32(entity_rot3.x),
                    canonicalize_zero_f32(entity_rot3.y),
                    canonicalize_zero_f32(entity_rot3.z),
                    canonicalize_zero_f32(entity_rot3.w),
                ];

                let summary = SceneColliderSummary {
                    entity_name: semantic_id.clone(),
                    entity_index: entity_id.index,
                    entity_generation: entity_id.generation,
                    shape: ColliderShapeSummary::from(shape_kind),
                    half_extents: collider.half_extents,
                    local_offset: collider.offset,
                    world_position: canonical_center3,
                    world_rotation: canonical_rot,
                    flags: collider.flags,
                    is_static: collider.is_static(),
                    is_sensor: collider.is_sensor(),
                    is_one_way: collider.is_one_way(),
                    collision_groups: collider.collision_groups,
                    collision_mask: collider.collision_mask,
                };

                if collider.is_static() {
                    let spec_2d = build_static_spec_2d(
                        entity_id,
                        &collider,
                        shape_kind,
                        entity_pos3,
                        entity_rot3,
                        plane,
                    )?;
                    builder_2d.add_collider(spec_2d);
                    static_summaries.push(summary);
                } else {
                    dynamic_summaries.push(summary);
                }
            }

            let static_colliders = if builder_2d.is_empty() {
                Arc::new(StaticColliders::None)
            } else {
                Arc::new(StaticColliders::from(builder_2d.build_arc()?))
            };
            Ok((
                static_colliders,
                SceneGeometrySummary {
                    scene_dir,
                    scene_id,
                    static_colliders: static_summaries,
                    dynamic_colliders: dynamic_summaries,
                },
            ))
        }
        WorldProfile::Full3D => {
            let mut resolved_assets_by_id: BTreeMap<String, EntityAssetBindings> = BTreeMap::new();
            if assets.is_some() {
                for (layer_name, layer_doc) in loaded_scene.ordered_layers() {
                    for entity_spec in &layer_doc.entities {
                        let resolved = resolve_entity(
                            entity_spec,
                            layer_name,
                            &workspace.resolved_prefabs,
                            &workspace.registry,
                        )?;
                        if !resolved.assets.is_empty() {
                            resolved_assets_by_id.insert(resolved.id, resolved.assets);
                        }
                    }
                }
            }

            let mut builder_3d = StaticColliderSet3D::builder();

            for semantic_id in &hydrated.spawn_order {
                let entity_id = hydrated.entity_ids[semantic_id];

                if let (Some(asset_cat), Some(bindings)) =
                    (assets, resolved_assets_by_id.get(semantic_id))
                    && let Some(target_asset) = effective_collider_asset(bindings)
                {
                    let (entity_pos3, entity_rot3, entity_scale3) =
                        resolve_world_pose_and_scale_3d(&probe_world, entity_id)?;
                    let rb_type = probe_world
                        .get::<RigidBody>(entity_id)?
                        .map(|rb| rb.body_type);
                    let fallback_col = probe_world.get::<Collider>(entity_id)?;
                    let (summary, _shape, spec_opt) = build_cooked_asset_collider_3d(
                        semantic_id,
                        entity_id,
                        entity_pos3,
                        entity_rot3,
                        entity_scale3,
                        rb_type,
                        fallback_col,
                        bindings,
                        target_asset,
                        asset_cat,
                        true,
                    )?;
                    if summary.is_static {
                        if let Some(spec_3d) = spec_opt {
                            builder_3d.add_collider(spec_3d);
                        }
                        static_summaries.push(summary);
                    } else {
                        dynamic_summaries.push(summary);
                    }
                    continue;
                }

                let Some(&collider) = probe_world.get::<Collider>(entity_id)? else {
                    continue;
                };
                let shape_kind = collider.kind()?;
                let (entity_pos3, entity_rot3) = resolve_world_pose_3d(&probe_world, entity_id)?;
                let offset3 = Vec3::from_array(collider.offset);
                let world_center3 = Vec3::from_array(entity_pos3) + (entity_rot3 * offset3);
                let canonical_center3 = [
                    canonicalize_zero_f32(world_center3.x),
                    canonicalize_zero_f32(world_center3.y),
                    canonicalize_zero_f32(world_center3.z),
                ];
                let canonical_rot = [
                    canonicalize_zero_f32(entity_rot3.x),
                    canonicalize_zero_f32(entity_rot3.y),
                    canonicalize_zero_f32(entity_rot3.z),
                    canonicalize_zero_f32(entity_rot3.w),
                ];

                let summary = SceneColliderSummary {
                    entity_name: semantic_id.clone(),
                    entity_index: entity_id.index,
                    entity_generation: entity_id.generation,
                    shape: ColliderShapeSummary::from(shape_kind),
                    half_extents: collider.half_extents,
                    local_offset: collider.offset,
                    world_position: canonical_center3,
                    world_rotation: canonical_rot,
                    flags: collider.flags,
                    is_static: collider.is_static(),
                    is_sensor: collider.is_sensor(),
                    is_one_way: collider.is_one_way(),
                    collision_groups: collider.collision_groups,
                    collision_mask: collider.collision_mask,
                };

                if collider.is_static() {
                    let spec_3d = build_static_spec_3d(
                        entity_id,
                        &collider,
                        shape_kind,
                        world_center3,
                        entity_rot3,
                    );
                    builder_3d.add_collider(spec_3d);
                    static_summaries.push(summary);
                } else {
                    dynamic_summaries.push(summary);
                }
            }

            let static_colliders = if builder_3d.is_empty() {
                Arc::new(StaticColliders::None)
            } else {
                Arc::new(StaticColliders::from(builder_3d.build_arc()?))
            };
            Ok((
                static_colliders,
                SceneGeometrySummary {
                    scene_dir,
                    scene_id,
                    static_colliders: static_summaries,
                    dynamic_colliders: dynamic_summaries,
                },
            ))
        }
    }
}

/// Complete Frame-0 bootstrapped simulation bundle pairing a sealed [`SimWorld`], loaded
/// [`ScriptRuntime`], [`ComponentCatalog`], [`HydratedScene`], shared `Arc<StaticColliders>`, and
/// workspace revision digest.
#[derive(Debug)]
pub struct BootstrappedSim {
    /// Sealed 9-phase deterministic simulation world hydrated at Tick 0.
    pub sim: SimWorld,
    /// Sandboxed Luau script runtime wired to [`ProjectWorkspace::prefab_spawner`] with all
    /// `pre_physics` and `post_physics` scripts loaded in `project.toml` declaration order.
    pub scripts: ScriptRuntime,
    /// Sealed POD component catalog covering all native `tethys-sim` and gameplay components.
    pub catalog: ComponentCatalog,
    /// Frame-0 scene hydration mapping (`semantic_id -> EntityId` and deterministic `spawn_order`).
    pub hydrated: HydratedScene,
    /// Canonical workspace-relative scene directory (e.g. `"scenes/level_01"`).
    pub scene_dir: String,
    /// Shared immutable static terrain collider set (`Arc`-reusable across parallel runs).
    pub static_colliders: Arc<StaticColliders>,
    /// Workspace revision identifier (`ProjectWorkspace::revision_hash()`, e.g. `"rev_..."`).
    pub base_rev: String,
}

impl BootstrappedSim {
    /// Constructs a sealed empty scratch [`World`] with the exact same component, resource, and
    /// event schema as [`Self::sim`] for zero-resim [`crate::recorder::FlightRecorder::reconstruct_ecs_at`]
    /// queries.
    pub fn build_scratch_world(&self, workspace: &ProjectWorkspace) -> ArgusResult<World> {
        let tick = workspace.config.to_fixed_tick()?;
        let profile = workspace.config.to_world_profile_config()?;
        let mut scratch = World::with_seed(0);
        register_sim_defaults(&mut scratch, SimClock::from_fixed_tick(tick)?, profile)?;
        register_script_events(&mut scratch)?;
        if let Some(ref schema) = workspace.component_schema {
            schema.stage_into_world(&mut scratch)?;
        }
        scratch.seal()?;
        Ok(scratch)
    }
}

/// Optional pre-built simulation-plane runtime resources injected into [`SimWorld`] during scene
/// bootstrap.
#[derive(Clone, Debug, Default)]
pub struct BootstrapRuntimeResources {
    /// Optional pre-built immutable [`AnimLibrary`]. When `Some`, skips decoding `.tskel`/`.tanim`
    /// artifacts from [`AssetCatalog`].
    pub anim_library: Option<Arc<AnimLibrary>>,
    /// Optional pre-built immutable [`NavWorld`] (`NavGrid2D` or `NavMesh3D`) attached to
    /// [`SimWorld`]. When `None`, a default navigation world is constructed from static colliders
    /// only when the scene declares a [`NavAgent`] component or loaded scripts reference
    /// `tethys.nav`.
    pub nav_world: Option<NavWorld>,
    /// Optional [`NavQueryConfig`] applied to [`SimWorld`].
    pub nav_query_config: Option<NavQueryConfig>,
}

/// Decodes all cooked `.tskel` ([`CookedSkeleton`]) and `.tanim` ([`CookedAnimSet`]) artifacts
/// referenced by resolved scene entities (and workspace prefabs) in `scene_path` from `assets`
/// into an immutable, `Arc`-shareable simulation-plane [`AnimLibrary`].
///
/// Preserves every `is_socket` bone flag via [`SimSkeleton::from_joint_ibms`], preserves clip
/// markers and joint channels, and computes `duration_ticks = clip.ticks_60hz.max(max_marker_tick)`
/// so marker-only clips hydrate cleanly without a renderer.
pub fn build_anim_library_with_assets(
    workspace: &ProjectWorkspace,
    scene_path: &str,
    assets: &AssetCatalog,
) -> ArgusResult<Arc<AnimLibrary>> {
    let (scene_dir_ref, _) =
        workspace
            .lookup_scene(scene_path)
            .ok_or_else(|| ArgusError::SceneNotFound {
                scene: scene_path.to_owned(),
            })?;
    let scene_dir = scene_dir_ref.to_owned();

    let mut mesh_refs: Vec<String> = Vec::new();
    for resolved in workspace.resolve_scene_entities(&scene_dir)? {
        if let Some(mesh) = resolved.assets.mesh {
            mesh_refs.push(mesh);
        }
    }
    for prefab in workspace.resolved_prefabs.values() {
        if let Some(ref mesh) = prefab.assets.mesh {
            mesh_refs.push(mesh.clone());
        }
    }

    let mut builder = AnimLibrary::builder();
    let mut seen_hashes: BTreeSet<String> = BTreeSet::new();
    let mut used_skeleton_ids: BTreeSet<u32> = BTreeSet::new();
    let mut seen_global_clips: BTreeMap<u32, RegisteredClipCheck> = BTreeMap::new();

    for mesh_ref in &mesh_refs {
        let Some(entry) = assets.get_entry(mesh_ref) else {
            continue;
        };
        if !seen_hashes.insert(entry.manifest.content_hash.clone()) {
            continue;
        }

        let skel_rel = entry.manifest.cooked_artifacts.get("skeleton");
        let anim_rel = entry.manifest.cooked_artifacts.get("animations");
        if skel_rel.is_none() && anim_rel.is_none() {
            continue;
        }

        let root = assets.project_root().ok_or_else(|| ArgusError::InvalidConfig {
            reason: format!(
                "cannot decode cooked skeleton/animation artifacts for asset '{}' because AssetCatalog has no project_root",
                entry.manifest.asset_id
            ),
        })?;

        let mut skel_id_opt: Option<u32> = None;
        let mut skel_joints_opt: Option<Vec<SimJointIbmInput>> = None;
        if let Some(rel) = skel_rel {
            let full_path = resolve_cooked_artifact_path(root, rel, &entry.manifest.asset_id)?;
            let cooked_skel = CookedSkeleton::read_from_file(&full_path).map_err(|err| {
                ArgusError::InvalidConfig {
                    reason: format!(
                        "failed to decode cooked skeleton '{}' for asset '{}': {err}",
                        rel, entry.manifest.asset_id
                    ),
                }
            })?;

            let mut skel_id = deterministic_skeleton_id(&entry.manifest.content_hash);
            while !used_skeleton_ids.insert(skel_id) {
                skel_id = skel_id.wrapping_add(1);
                if skel_id == 0 {
                    skel_id = 1;
                }
            }

            let socket_names: BTreeSet<&str> =
                cooked_skel.sockets.iter().map(String::as_str).collect();
            let joint_inputs: Vec<SimJointIbmInput> = cooked_skel
                .joints
                .iter()
                .map(|j| SimJointIbmInput {
                    name: j.name.clone(),
                    parent: j.parent,
                    inverse_bind_matrix: j.inverse_bind_matrix,
                    is_socket: j.is_socket || socket_names.contains(j.name.as_str()),
                })
                .collect();

            let sim_skel = SimSkeleton::from_joint_ibms(
                skel_id,
                entry.manifest.asset_id.clone(),
                &joint_inputs,
            )?;
            builder.add_skeleton(sim_skel)?;
            skel_id_opt = Some(skel_id);
            skel_joints_opt = Some(joint_inputs);
        }

        if let Some(rel) = anim_rel {
            let full_path = resolve_cooked_artifact_path(root, rel, &entry.manifest.asset_id)?;
            let cooked_anims = CookedAnimSet::read_from_file(&full_path).map_err(|err| {
                ArgusError::InvalidConfig {
                    reason: format!(
                        "failed to decode cooked animations '{}' for asset '{}': {err}",
                        rel, entry.manifest.asset_id
                    ),
                }
            })?;

            let mut seen_local_clip_handles: BTreeSet<u32> = BTreeSet::new();
            for cooked_clip in &cooked_anims.clips {
                let handle = anim_clip_id(&cooked_clip.name);
                if !seen_local_clip_handles.insert(handle) {
                    return Err(ArgusError::Sim(SimError::InvalidAnimation {
                        reason: format!(
                            "duplicate AnimClip '{}' (handle 0x{handle:08x}) inside '{}'",
                            cooked_clip.name, rel
                        ),
                    }));
                }

                let markers: Vec<SimAnimMarker> = cooked_clip
                    .markers
                    .iter()
                    .map(|m| SimAnimMarker::new(m.tick, m.name.clone()))
                    .collect();
                let max_marker_tick = markers.iter().map(|m| m.tick).max().unwrap_or(0);
                let duration_ticks = cooked_clip.ticks_60hz.max(max_marker_tick);

                let mut channels = Vec::with_capacity(cooked_clip.channels.len());
                for ch in &cooked_clip.channels {
                    if ch.times_s.is_empty() {
                        continue;
                    }
                    let property = match ch.property {
                        tethys_assets::AnimTargetProperty::Translation => {
                            SimAnimProperty::Translation
                        }
                        tethys_assets::AnimTargetProperty::Rotation => SimAnimProperty::Rotation,
                        tethys_assets::AnimTargetProperty::Scale => SimAnimProperty::Scale,
                    };
                    let interpolation = match ch.interpolation {
                        tethys_assets::AnimInterpolation::Linear => SimAnimInterpolation::Linear,
                        tethys_assets::AnimInterpolation::Step => SimAnimInterpolation::Step,
                        tethys_assets::AnimInterpolation::CubicSpline => {
                            SimAnimInterpolation::CubicSpline
                        }
                    };
                    channels.push(SimAnimChannel {
                        joint_index: ch.joint_index,
                        property,
                        interpolation,
                        times_s: ch.times_s.clone(),
                        values: ch.values.clone(),
                    });
                }

                if let Some(prev) = seen_global_clips.get(&handle) {
                    if prev.matches(
                        duration_ticks,
                        cooked_clip.duration_s,
                        cooked_clip.looping,
                        &markers,
                        &channels,
                        skel_joints_opt.as_deref(),
                    ) {
                        continue;
                    }
                    return Err(ArgusError::Sim(SimError::InvalidAnimation {
                        reason: format!(
                            "conflicting AnimClip '{}' (handle 0x{handle:08x}) between assets '{}' and '{}'; rename one clip or use identical clip+skeleton data",
                            cooked_clip.name, prev.asset_id, entry.manifest.asset_id
                        ),
                    }));
                }

                let check_entry = RegisteredClipCheck {
                    asset_id: entry.manifest.asset_id.clone(),
                    duration_ticks,
                    duration_s_bits: cooked_clip.duration_s.to_bits(),
                    looping: cooked_clip.looping,
                    markers: markers.clone(),
                    channels: channels.clone(),
                    skeleton_joints: skel_joints_opt.clone(),
                };

                let sim_clip = AnimClip::new(
                    cooked_clip.name.clone(),
                    duration_ticks,
                    cooked_clip.duration_s,
                    cooked_clip.looping,
                    skel_id_opt,
                    markers,
                    channels,
                )?;
                builder.add_clip(sim_clip)?;
                seen_global_clips.insert(handle, check_entry);
            }
        }
    }

    Ok(builder.build_arc()?)
}

struct RegisteredClipCheck {
    asset_id: String,
    duration_ticks: u32,
    duration_s_bits: u32,
    looping: bool,
    markers: Vec<SimAnimMarker>,
    channels: Vec<SimAnimChannel>,
    skeleton_joints: Option<Vec<SimJointIbmInput>>,
}

impl RegisteredClipCheck {
    fn matches(
        &self,
        duration_ticks: u32,
        duration_s: f32,
        looping: bool,
        markers: &[SimAnimMarker],
        channels: &[SimAnimChannel],
        skeleton_joints: Option<&[SimJointIbmInput]>,
    ) -> bool {
        if self.duration_ticks != duration_ticks
            || self.duration_s_bits != duration_s.to_bits()
            || self.looping != looping
            || self.markers != markers
            || self.channels.len() != channels.len()
        {
            return false;
        }
        let channels_match = self.channels.iter().zip(channels.iter()).all(|(a, b)| {
            a.joint_index == b.joint_index
                && a.property == b.property
                && a.interpolation == b.interpolation
                && a.times_s.len() == b.times_s.len()
                && a.times_s
                    .iter()
                    .zip(b.times_s.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                && a.values.len() == b.values.len()
                && a.values
                    .iter()
                    .zip(b.values.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        });
        if !channels_match {
            return false;
        }
        match (self.skeleton_joints.as_deref(), skeleton_joints) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.len() == b.len()
                    && a.iter().zip(b.iter()).all(|(ja, jb)| {
                        ja.name == jb.name
                            && ja.parent == jb.parent
                            && ja.is_socket == jb.is_socket
                            && ja
                                .inverse_bind_matrix
                                .iter()
                                .zip(jb.inverse_bind_matrix.iter())
                                .all(|(x, y)| x.to_bits() == y.to_bits())
                    })
            }
            _ => false,
        }
    }
}

fn deterministic_skeleton_id(content_hash: &str) -> u32 {
    let digest = blake3::hash(content_hash.as_bytes());
    let b = digest.as_bytes();
    let raw = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if raw == 0 { 1 } else { raw }
}

fn resolve_cooked_artifact_path(
    root: &Path,
    rel_path: &str,
    asset_id: &str,
) -> ArgusResult<PathBuf> {
    let norm =
        normalize_and_validate_asset_path(rel_path).map_err(|err| ArgusError::InvalidConfig {
            reason: format!(
                "invalid cooked artifact path '{rel_path}' on asset '{asset_id}': {err}"
            ),
        })?;
    let mut cur = root.to_path_buf();
    for comp in Path::new(&norm).components() {
        match comp {
            Component::Normal(seg) => {
                cur.push(seg);
                let meta = std::fs::symlink_metadata(&cur).map_err(|err| {
                    ArgusError::InvalidConfig {
                        reason: format!(
                            "cooked artifact '{}' for asset '{asset_id}' could not be accessed: {err}",
                            norm
                        ),
                    }
                })?;
                if meta.file_type().is_symlink() {
                    return Err(ArgusError::InvalidConfig {
                        reason: format!(
                            "cooked artifact '{}' for asset '{asset_id}' traverses a symlink",
                            norm
                        ),
                    });
                }
            }
            _ => {
                return Err(ArgusError::InvalidConfig {
                    reason: format!(
                        "cooked artifact '{}' for asset '{asset_id}' contains non-normal path component",
                        norm
                    ),
                });
            }
        }
    }
    Ok(cur)
}

/// Builds a default deterministic [`NavWorld`] matching `profile` from `static_colliders`.
///
/// - 2D profiles (`Pure2D`, `Side25D`, `Hd2D`) construct a [`NavGrid2D`] on `profile.plane()`.
/// - `Full3D` constructs a [`NavMesh3D`].
/// - Returns [`NavWorld::None`] when `static_colliders` is [`StaticColliders::None`].
pub fn build_default_nav_world(
    static_colliders: &StaticColliders,
    profile: WorldProfileConfig,
) -> ArgusResult<NavWorld> {
    match profile.world_profile()? {
        WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
            let plane = profile.plane()?;
            let StaticColliders::Dim2(set2) = static_colliders else {
                return Ok(NavWorld::None);
            };
            let cfg = NavGrid2DConfig {
                plane,
                ..NavGrid2DConfig::default()
            };
            let grid = NavGrid2D::from_static_colliders(set2, cfg)?;
            Ok(NavWorld::Grid2D(Arc::new(grid)))
        }
        WorldProfile::Full3D => {
            let StaticColliders::Dim3(set3) = static_colliders else {
                return Ok(NavWorld::None);
            };
            let mesh = NavMesh3D::from_static_colliders(set3, NavMesh3DConfig::default())?;
            Ok(NavWorld::Mesh3D(Arc::new(mesh)))
        }
    }
}

/// Returns `true` when any loaded workspace script references `tethys.nav` or any entity/prefab in
/// `scene_dir` declares a [`NavAgent`] component, indicating that a default [`NavWorld`] should be
/// automatically attached when none was explicitly injected.
pub(crate) fn scene_needs_default_nav(
    workspace: &ProjectWorkspace,
    scene_dir: &str,
    scripts_map: &BTreeMap<String, String>,
) -> bool {
    let script_uses_nav = workspace
        .config
        .scripts
        .pre_physics
        .iter()
        .chain(workspace.config.scripts.post_physics.iter())
        .any(|path| {
            scripts_map
                .get(path)
                .is_some_and(|src| src.contains("tethys.nav"))
        });
    if script_uses_nav {
        return true;
    }
    if let Ok(resolved) = workspace.resolve_scene_entities(scene_dir)
        && resolved
            .iter()
            .any(|ent| ent.components.contains_key(NavAgent::NAME))
    {
        return true;
    }
    workspace
        .resolved_prefabs
        .values()
        .any(|p| p.components.contains_key(NavAgent::NAME))
}

/// Bootstraps a complete Frame-0 [`BootstrappedSim`] from `workspace`, `scripts_map`, and
/// `scene_path`.
///
/// # Static Collider Dedup Invariant
/// Static terrain entities (`ColliderFlags::STATIC`) are pre-built into `Arc<StaticColliders>`
/// (sharing `shared_static` when supplied) and ALSO retain their ECS `Collider` component row for
/// inspection and [`crate::decode::decode_entity_components`]. Both `tethys_sim::PhysicsBackend2D`
/// and `tethys_sim::PhysicsBackend3D` filter ECS `Collider` rows via `!collider.is_static()`, so
/// static terrain is registered in Rapier's static collider set **exactly once** without duplicate
/// bodies or per-tick physics snapshot overhead.
pub fn build_scene_sim(
    workspace: &ProjectWorkspace,
    scripts_map: &BTreeMap<String, String>,
    scene_path: &str,
    seed: u64,
    shared_static: Option<Arc<StaticColliders>>,
    checkpoint_slots: usize,
    vm_config: Option<ScriptVmConfig>,
) -> ArgusResult<BootstrappedSim> {
    build_scene_sim_with_assets(
        workspace,
        scripts_map,
        scene_path,
        seed,
        shared_static,
        None,
        checkpoint_slots,
        vm_config,
    )
}

/// Bootstraps a complete Frame-0 [`BootstrappedSim`] from `workspace`, `scripts_map`, and
/// `scene_path`, hydrating bound cooked `.tcol` static colliders and `.tskel`/`.tanim` animation
/// libraries from `assets` when provided.
#[allow(clippy::too_many_arguments)]
pub fn build_scene_sim_with_assets(
    workspace: &ProjectWorkspace,
    scripts_map: &BTreeMap<String, String>,
    scene_path: &str,
    seed: u64,
    shared_static: Option<Arc<StaticColliders>>,
    assets: Option<&AssetCatalog>,
    checkpoint_slots: usize,
    vm_config: Option<ScriptVmConfig>,
) -> ArgusResult<BootstrappedSim> {
    build_scene_sim_with_resources(
        workspace,
        scripts_map,
        scene_path,
        seed,
        shared_static,
        assets,
        &BootstrapRuntimeResources::default(),
        checkpoint_slots,
        vm_config,
    )
}

/// Bootstraps a complete Frame-0 [`BootstrappedSim`] from `workspace`, `scripts_map`, and
/// `scene_path`, allowing optional pre-built [`AnimLibrary`], [`NavWorld`], and [`NavQueryConfig`]
/// injection via [`BootstrapRuntimeResources`].
#[allow(clippy::too_many_arguments)]
pub fn build_scene_sim_with_resources(
    workspace: &ProjectWorkspace,
    scripts_map: &BTreeMap<String, String>,
    scene_path: &str,
    seed: u64,
    shared_static: Option<Arc<StaticColliders>>,
    assets: Option<&AssetCatalog>,
    resources: &BootstrapRuntimeResources,
    checkpoint_slots: usize,
    vm_config: Option<ScriptVmConfig>,
) -> ArgusResult<BootstrappedSim> {
    build_scene_sim_internal(
        workspace,
        scripts_map,
        scene_path,
        seed,
        shared_static,
        assets,
        resources,
        None,
        checkpoint_slots,
        vm_config,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_scene_sim_internal(
    workspace: &ProjectWorkspace,
    scripts_map: &BTreeMap<String, String>,
    scene_path: &str,
    seed: u64,
    shared_static: Option<Arc<StaticColliders>>,
    assets: Option<&AssetCatalog>,
    resources: &BootstrapRuntimeResources,
    schedule: Option<FixedMainSchedule>,
    checkpoint_slots: usize,
    vm_config: Option<ScriptVmConfig>,
) -> ArgusResult<BootstrappedSim> {
    let (scene_dir_ref, loaded_scene) =
        workspace
            .lookup_scene(scene_path)
            .ok_or_else(|| ArgusError::SceneNotFound {
                scene: scene_path.to_owned(),
            })?;
    let scene_dir = scene_dir_ref.to_owned();

    let static_colliders = match shared_static {
        Some(shared) => shared,
        None => build_static_colliders_with_assets(workspace, &scene_dir, assets)?,
    };

    let fixed_tick = workspace.config.to_fixed_tick()?;
    let profile: WorldProfileConfig = workspace.config.to_world_profile_config()?;
    let action_map = workspace.config.to_input_action_map()?;

    let anim_library = match &resources.anim_library {
        Some(lib) => Some(Arc::clone(lib)),
        None => match assets {
            Some(catalog) => {
                let hydrated_lib = build_anim_library_with_assets(workspace, &scene_dir, catalog)?;
                (!hydrated_lib.is_empty()).then_some(hydrated_lib)
            }
            None => None,
        },
    };

    let nav_world = match &resources.nav_world {
        Some(nw) => nw.clone(),
        None if scene_needs_default_nav(workspace, &scene_dir, scripts_map) => {
            build_default_nav_world(&static_colliders, profile)?
        }
        None => NavWorld::None,
    };

    let mut builder = SimWorldBuilder::new()
        .seed(seed)
        .clock(SimClock::from_fixed_tick(fixed_tick)?)
        .profile(profile)
        .input_action_map(action_map)
        .static_colliders((*static_colliders).clone())
        .nav_world(nav_world)
        .checkpoint_slots(checkpoint_slots);

    if let Some(lib) = anim_library {
        builder = builder.anim_library(lib);
    }
    if let Some(cfg) = resources.nav_query_config {
        builder = builder.nav_query_config(cfg);
    }
    if let Some(sched) = schedule {
        builder = builder.schedule(sched);
    }

    if let Some(first_ui_path) = loaded_scene.scene.ui.first() {
        let ui_doc = workspace.ui_docs.get(first_ui_path).ok_or_else(|| {
            ArgusError::InvalidConfig {
                reason: format!(
                    "UI document '{first_ui_path}' referenced by scene '{scene_dir}' not loaded in workspace"
                ),
            }
        })?;
        builder = builder.ui_document(ui_doc.clone());
    }

    let mut sim = builder.build_unsealed()?;
    register_script_events(sim.world_mut())?;
    if let Some(ref schema) = workspace.component_schema {
        schema.stage_into_world(sim.world_mut())?;
    }
    sim.seal()?;

    let catalog =
        ComponentCatalog::from_sealed_world(sim.world(), workspace.component_schema.as_ref())?;
    let hydrated = workspace.hydrate_scene_into_world(&scene_dir, sim.world_mut(), &catalog)?;
    validate_and_canonicalize_hydrated_components(sim.world_mut(), &hydrated)?;

    for semantic_id in &hydrated.spawn_order {
        let entity_id = hydrated.entity_ids[semantic_id];
        sim.world_mut()
            .set_stable_name(entity_id, semantic_id.as_str())?;
    }

    let mut scripts = ScriptRuntime::new(catalog.clone(), vm_config.unwrap_or_default())?;
    scripts.set_prefab_spawner(Box::new(workspace.prefab_spawner()));
    scripts.sync_nav_from_sim(&sim);

    for script_path in &workspace.config.scripts.pre_physics {
        let source = scripts_map
            .get(script_path)
            .ok_or_else(|| ArgusError::ScriptNotFound {
                script: script_path.clone(),
            })?;
        scripts.load_script(script_path, ScriptPhase::PrePhysics, source)?;
    }

    for script_path in &workspace.config.scripts.post_physics {
        let source = scripts_map
            .get(script_path)
            .ok_or_else(|| ArgusError::ScriptNotFound {
                script: script_path.clone(),
            })?;
        scripts.load_script(script_path, ScriptPhase::PostPhysics, source)?;
    }

    Ok(BootstrappedSim {
        sim,
        scripts,
        catalog,
        hydrated,
        scene_dir,
        static_colliders,
        base_rev: workspace.revision_hash()?,
    })
}

fn validate_and_canonicalize_hydrated_components(
    world: &mut World,
    hydrated: &HydratedScene,
) -> ArgusResult<()> {
    for semantic_id in &hydrated.spawn_order {
        let entity_id = hydrated.entity_ids[semantic_id];
        if let Some(cam) = world.get_mut::<Camera3D>(entity_id)? {
            cam.canonicalize();
            cam.validate()?;
        }
        if let Some(light) = world.get_mut::<PointLight>(entity_id)? {
            light.canonicalize();
            light.validate()?;
        }
    }
    Ok(())
}

fn build_static_spec_2d(
    entity_id: EntityId,
    collider: &Collider,
    shape_kind: ColliderShapeKind,
    entity_pos3: [f32; 3],
    entity_rot3: Quat,
    plane: PhysicsPlane,
) -> ArgusResult<StaticColliderSpec2D> {
    let (rot2d, _residual_tilt) = decompose_quat_2d(entity_rot3, plane)?;
    let (p0, p1) = match plane {
        PhysicsPlane::XY => (entity_pos3[0], entity_pos3[1]),
        PhysicsPlane::XZ => (entity_pos3[0], entity_pos3[2]),
    };
    let (ox, oy) = match plane {
        PhysicsPlane::XY => (collider.offset[0], collider.offset[1]),
        PhysicsPlane::XZ => (collider.offset[0], collider.offset[2]),
    };
    // Rotate 2D local offset by `rot2d` (`cos * ox - sin * oy`, `sin * ox + cos * oy`), matching
    // `PhysicsBackend2D` collider offset placement.
    let rot_ox = rot2d.cos * ox - rot2d.sin * oy;
    let rot_oy = rot2d.sin * ox + rot2d.cos * oy;
    let center2 = Vec2::new(
        canonicalize_zero_f32(p0 + rot_ox),
        canonicalize_zero_f32(p1 + rot_oy),
    );

    let spec = match shape_kind {
        ColliderShapeKind::Cuboid => {
            let hx = collider.half_extents[0];
            let hy = match plane {
                PhysicsPlane::XY => collider.half_extents[1],
                PhysicsPlane::XZ => {
                    if collider.half_extents[2] > 0.0 {
                        collider.half_extents[2]
                    } else {
                        collider.half_extents[1]
                    }
                }
            };
            StaticColliderSpec2D::cuboid(center2, Vec2::new(hx, hy)).with_rotation(rot2d)
        }
        ColliderShapeKind::Ball => {
            StaticColliderSpec2D::ball(center2, collider.ball_radius()).with_rotation(rot2d)
        }
        ColliderShapeKind::CapsuleY => match plane {
            PhysicsPlane::XY => StaticColliderSpec2D::capsule_y(
                center2,
                collider.capsule_half_height(),
                collider.capsule_radius(),
            )
            .with_rotation(rot2d),
            // On the XZ plane, a vertical Y-aligned 3D capsule projects to a circle of `radius`.
            PhysicsPlane::XZ => StaticColliderSpec2D::ball(center2, collider.capsule_radius())
                .with_rotation(Rotation2D::IDENTITY),
        },
        ColliderShapeKind::CapsuleX => StaticColliderSpec2D::capsule_x(
            center2,
            collider.capsule_half_height(),
            collider.capsule_radius(),
        )
        .with_rotation(rot2d),
    };

    Ok(spec
        .with_entity(Some(entity_id))
        .with_friction(collider.friction)
        .with_restitution(collider.restitution)
        .with_groups(collider.collision_groups, collider.collision_mask)
        .with_flags(collider.flags))
}

fn build_static_spec_3d(
    entity_id: EntityId,
    collider: &Collider,
    shape_kind: ColliderShapeKind,
    world_center3: Vec3,
    world_rot3: Quat,
) -> StaticColliderSpec3D {
    let spec = match shape_kind {
        ColliderShapeKind::Cuboid => {
            StaticColliderSpec3D::cuboid(world_center3, Vec3::from_array(collider.half_extents))
        }
        ColliderShapeKind::Ball => {
            StaticColliderSpec3D::ball(world_center3, collider.ball_radius())
        }
        ColliderShapeKind::CapsuleY => StaticColliderSpec3D::capsule_y(
            world_center3,
            collider.capsule_half_height(),
            collider.capsule_radius(),
        ),
        ColliderShapeKind::CapsuleX => StaticColliderSpec3D::capsule_x(
            world_center3,
            collider.capsule_half_height(),
            collider.capsule_radius(),
        ),
    };
    spec.with_entity(Some(entity_id))
        .with_rotation(world_rot3)
        .with_friction(collider.friction)
        .with_restitution(collider.restitution)
        .with_groups(collider.collision_groups, collider.collision_mask)
        .with_flags(collider.flags)
}

pub(crate) fn resolve_world_pose_3d(
    world: &World,
    entity: EntityId,
) -> ArgusResult<([f32; 3], Quat)> {
    let (pos, rot, _) = resolve_world_pose_and_scale_3d(world, entity)?;
    Ok((pos, rot))
}

pub(crate) fn resolve_world_pose_and_scale_3d(
    world: &World,
    entity: EntityId,
) -> ArgusResult<([f32; 3], Quat, Vec3)> {
    let has_parent_transform = if let Some(parent) = world.get::<Parent>(entity)? {
        world.is_alive(parent.entity) && world.get::<Transform3D>(parent.entity)?.is_some()
    } else {
        false
    };
    let global_tf = world.get::<GlobalTransform3D>(entity)?;
    let local_tf = world.get::<Transform3D>(entity)?.copied();
    Ok(resolve_pose_and_scale_from_parts(
        has_parent_transform,
        global_tf,
        local_tf,
        global_tf,
    ))
}

#[inline]
fn resolve_pose_and_scale_from_parts(
    has_parent_transform: bool,
    propagated_global: Option<&GlobalTransform3D>,
    local_transform: Option<Transform3D>,
    explicit_global: Option<&GlobalTransform3D>,
) -> ([f32; 3], Quat, Vec3) {
    if has_parent_transform && let Some(gt) = propagated_global {
        return extract_pose_and_scale_from_global_matrix(&gt.cols);
    }

    if let Some(tf) = local_transform {
        let pos = [
            canonicalize_zero_f32(tf.pos[0]),
            canonicalize_zero_f32(tf.pos[1]),
            canonicalize_zero_f32(tf.pos[2]),
        ];
        let scale = Vec3::new(
            canonicalize_zero_f32(tf.scale[0]),
            canonicalize_zero_f32(tf.scale[1]),
            canonicalize_zero_f32(tf.scale[2]),
        );
        return (pos, quat_normalize_algebraic(tf.rotation()), scale);
    }

    if let Some(gt) = explicit_global {
        return extract_pose_and_scale_from_global_matrix(&gt.cols);
    }

    ([0.0, 0.0, 0.0], Quat::IDENTITY, Vec3::ONE)
}

#[inline]
pub(crate) fn quat_normalize_algebraic(q: Quat) -> Quat {
    let len_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if len_sq <= 1e-24 {
        return Quat::IDENTITY;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    Quat::from_xyzw(
        canonicalize_zero_f32(q.x * inv_len),
        canonicalize_zero_f32(q.y * inv_len),
        canonicalize_zero_f32(q.z * inv_len),
        canonicalize_zero_f32(q.w * inv_len),
    )
}

/// Extracts world-space `(translation, proper_unit_rotation, signed_scale)` from a column-major
/// 4x4 transform matrix using strictly algebraic IEEE-754 operations (`+`, `-`, `*`, `/`, `sqrt`
/// via Shepperd's method), preserving negative determinant reflection sign on `scale.x` so
/// `T * R * S` reproduces the exact upper-3x3 matrix and triggers mirrored triangle winding
/// inversion when `det < 0`.
fn extract_pose_and_scale_from_global_matrix(cols: &[[f32; 4]; 4]) -> ([f32; 3], Quat, Vec3) {
    let pos = [
        canonicalize_zero_f32(cols[3][0]),
        canonicalize_zero_f32(cols[3][1]),
        canonicalize_zero_f32(cols[3][2]),
    ];

    let c0 = [cols[0][0], cols[0][1], cols[0][2]];
    let c1 = [cols[1][0], cols[1][1], cols[1][2]];
    let c2 = [cols[2][0], cols[2][1], cols[2][2]];

    let len0 = (c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]).sqrt();
    let len1 = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]).sqrt();
    let len2 = (c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]).sqrt();

    if !len0.is_finite()
        || !len1.is_finite()
        || !len2.is_finite()
        || len0 <= 1e-6
        || len1 <= 1e-6
        || len2 <= 1e-6
    {
        return (
            pos,
            Quat::IDENTITY,
            Vec3::new(
                canonicalize_zero_f32(len0),
                canonicalize_zero_f32(len1),
                canonicalize_zero_f32(len2),
            ),
        );
    }

    let mut m00 = c0[0] / len0;
    let mut m10 = c0[1] / len0;
    let mut m20 = c0[2] / len0;

    let m01 = c1[0] / len1;
    let m11 = c1[1] / len1;
    let m21 = c1[2] / len1;

    let m02 = c2[0] / len2;
    let m12 = c2[1] / len2;
    let m22 = c2[2] / len2;

    let cross_x = m11 * m22 - m21 * m12;
    let cross_y = m21 * m02 - m01 * m22;
    let cross_z = m01 * m12 - m11 * m02;
    let det = m00 * cross_x + m10 * cross_y + m20 * cross_z;
    let sx = if det < 0.0 {
        m00 = -m00;
        m10 = -m10;
        m20 = -m20;
        -len0
    } else {
        len0
    };

    let trace = m00 + m11 + m22;
    let raw_quat = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        Quat::from_xyzw((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        Quat::from_xyzw(0.25 * s, (m10 + m01) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        Quat::from_xyzw((m10 + m01) / s, 0.25 * s, (m21 + m12) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        Quat::from_xyzw((m02 + m20) / s, (m21 + m12) / s, 0.25 * s, (m10 - m01) / s)
    };

    let scale = Vec3::new(
        canonicalize_zero_f32(sx),
        canonicalize_zero_f32(len1),
        canonicalize_zero_f32(len2),
    );
    (pos, quat_normalize_algebraic(raw_quat), scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_geometry_and_statics_match_full_ecs_probe_hydration_bit_for_bit() {
        for (profile, plane) in [("Pure2D", "XY"), ("Hd2D", "XZ"), ("Full3D", "XY")] {
            let project_toml = format!(
                r#"
schema_version = 1
name = "bootstrap_parity"
profile = "{profile}"
physics_plane = "{plane}"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#
            );

            let base_prefab = format!(
                r#"{{
                    "schema_version": 1,
                    "id": "BaseBox",
                    "components": {{
                        "Transform3D": {{ "pos": [1.0, 2.0, 3.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {},
                            "half_extents": [2.0, 0.5, 1.5],
                            "offset": [0.25, -0.1, 0.0],
                            "friction": 0.7
                        }}
                    }}
                }}"#,
                ColliderFlags::STATIC
            );

            let scene_json = r#"{
                "schema_version": 1,
                "id": "arena",
                "camera": {
                    "projection": "perspective",
                    "pos": [0.0, 5.0, 15.0],
                    "target": [0.0, 0.0, 0.0],
                    "fov_deg": 60.0
                },
                "layers": ["terrain", "actors"],
                "ui": []
            }"#;

            let terrain_layer = r#"{
                "schema_version": 1,
                "name": "terrain",
                "entities": [
                    {
                        "id": "root_anchor",
                        "components": {
                            "Transform3D": {
                                "pos": [4.0, -1.0, 2.0],
                                "scale": [1.0, 1.0, 1.0]
                            }
                        }
                    },
                    {
                        "id": "child_ledge",
                        "parent": "root_anchor",
                        "prefab": "prefabs/base.prefab.json",
                        "overrides": {
                            "Transform3D": { "pos": [-1.5, 0.5, 0.25] }
                        }
                    },
                    {
                        "id": "folder_no_tf",
                        "parent": "root_anchor"
                    },
                    {
                        "id": "detached_under_folder",
                        "parent": "folder_no_tf",
                        "prefab": "BaseBox",
                        "overrides": {
                            "Transform3D": { "pos": [10.0, 0.0, -3.0] }
                        }
                    }
                ]
            }"#;

            let actors_layer = r#"{
                "schema_version": 1,
                "name": "actors",
                "entities": [
                    {
                        "id": "readded_collider_actor",
                        "parent": "child_ledge",
                        "prefab": "prefabs/base.prefab.json",
                        "removed_components": ["Collider"],
                        "overrides": {
                            "Transform3D": { "pos": [0.0, 3.0, 0.0] },
                            "RigidBody": { "body_type": 0 },
                            "Collider": {
                                "shape_kind": 2,
                                "half_extents": [0.35, 0.6, 0.35]
                            }
                        }
                    }
                ]
            }"#;

            let files = BTreeMap::from([
                ("project.toml".to_owned(), project_toml),
                ("prefabs/base.prefab.json".to_owned(), base_prefab),
                ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
                (
                    "scenes/arena/layers/terrain.layer.json".to_owned(),
                    terrain_layer.to_owned(),
                ),
                (
                    "scenes/arena/layers/actors.layer.json".to_owned(),
                    actors_layer.to_owned(),
                ),
            ]);
            let ws = ProjectWorkspace::load_from_files(&files).unwrap();

            let (fast_statics, fast_geom) =
                try_build_static_colliders_and_geometry_fast(&ws, "scenes/arena", true, None)
                    .unwrap()
                    .expect("fast path must handle valid hierarchical scene");
            let fast_statics = fast_statics.expect("requested static colliders arc");
            let (_, fast_geom_only) =
                try_build_static_colliders_and_geometry_fast(&ws, "scenes/arena", false, None)
                    .unwrap()
                    .expect("fast geometry-only path must succeed");

            let (slow_statics, slow_geom) =
                build_static_colliders_and_geometry_slow(&ws, "scenes/arena", None).unwrap();

            assert_eq!(
                fast_geom, slow_geom,
                "profile {profile}/{plane} geometry mismatch"
            );
            assert_eq!(fast_geom_only, slow_geom);
            match (&*fast_statics, &*slow_statics) {
                (StaticColliders::Dim2(f), StaticColliders::Dim2(s)) => {
                    assert_eq!(
                        f.topology_hash(),
                        s.topology_hash(),
                        "profile {profile}/{plane} 2D StaticColliders topology hash mismatch"
                    );
                }
                (StaticColliders::Dim3(f), StaticColliders::Dim3(s)) => {
                    assert_eq!(
                        f.topology_hash(),
                        s.topology_hash(),
                        "profile {profile}/{plane} 3D StaticColliders topology hash mismatch"
                    );
                }
                other => panic!("unexpected StaticColliders pair: {other:?}"),
            }
        }
    }

    #[test]
    fn cooked_trimesh_static_hydration_unit_scaled_mirrored_memoization_and_critic_play() {
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicU64, Ordering};
        use tethys_assets::{
            AssetKind, AssetManifest, Bounds3M, ColliderManifest, ColliderMode, CookQuality,
            CookedCollider, CookedColliderShape, LodSummary,
        };
        use tethys_scene::ScenePatch;

        use crate::play::{PlayInvariant, PlayRequest, PlayScenario, critic_play_with_assets};

        static NONCE: AtomicU64 = AtomicU64::new(0);
        struct TempDir(PathBuf);
        impl TempDir {
            fn new(prefix: &str) -> Self {
                let n = NONCE.fetch_add(1, Ordering::Relaxed);
                let p = std::env::temp_dir().join(format!(
                    "tethys_argus_bootstrap_{prefix}_{}_{n}",
                    std::process::id()
                ));
                let _ = std::fs::remove_dir_all(&p);
                std::fs::create_dir_all(&p).unwrap();
                Self(p)
            }
        }
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let tmp = TempDir::new("trimesh_memo");
        let root = &tmp.0;

        // Write a cooked 2-triangle XZ floor quad `[-5, 5] x [-5, 5]` at `y = 0` with +Y normal:
        // v0=(-5,0,-5), v1=(-5,0,5), v2=(5,0,5), v3=(5,0,-5)
        // tri0=[0,1,2]: (0,0,10) x (10,0,10) = (0, +100, 0) -> +Y!
        // tri1=[0,2,3]: (10,0,10) x (10,0,0) = (0, +100, 0) -> +Y!
        let floor_tcol_rel = ".tethys/cooked/floor/collider.tcol";
        let floor_tmesh_rel = ".tethys/cooked/floor/mesh.tmesh";
        std::fs::create_dir_all(root.join(".tethys/cooked/floor")).unwrap();
        std::fs::write(root.join(floor_tmesh_rel), b"tmesh_stub").unwrap();
        let floor_col = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: vec![
                    [-5.0, 0.0, -5.0],
                    [-5.0, 0.0, 5.0],
                    [5.0, 0.0, 5.0],
                    [5.0, 0.0, -5.0],
                ],
                indices: vec![[0, 1, 2], [0, 2, 3]],
            },
        };
        floor_col.write_to_file(&root.join(floor_tcol_rel)).unwrap();

        // Also register an override collider_mesh (`env/alt_floor.glb`) at half size `[-2, 2]` to
        // verify `collider_mesh` precedence over `mesh`!
        let alt_tcol_rel = ".tethys/cooked/alt_floor/collider.tcol";
        let alt_tmesh_rel = ".tethys/cooked/alt_floor/mesh.tmesh";
        std::fs::create_dir_all(root.join(".tethys/cooked/alt_floor")).unwrap();
        std::fs::write(root.join(alt_tmesh_rel), b"tmesh_stub").unwrap();
        let alt_col = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: vec![
                    [-2.0, 0.0, -2.0],
                    [-2.0, 0.0, 2.0],
                    [2.0, 0.0, 2.0],
                    [2.0, 0.0, -2.0],
                ],
                indices: vec![[0, 1, 2], [0, 2, 3]],
            },
        };
        alt_col.write_to_file(&root.join(alt_tcol_rel)).unwrap();

        let floor_hash = "b3_1111222233334444555566667777888811112222333344445555666677778888";
        let alt_hash = "b3_9999aaaabbbbccccddddeeeeffff00009999aaaabbbbccccddddeeeeffff0000";

        let make_trimesh_manifest =
            |id: &str, hash: &str, tmesh: &str, tcol: &str, half: f32| AssetManifest {
                asset_id: id.to_owned(),
                content_hash: hash.to_owned(),
                kind: AssetKind::MeshStatic,
                cook_quality: CookQuality::Final,
                bounds_m: Some(Bounds3M::from_min_max(
                    [-half, 0.0, -half],
                    [half, 0.0, half],
                )),
                pivot: Some("bottom_center".to_owned()),
                lods: vec![LodSummary {
                    level: 0,
                    triangles: 2,
                }],
                collider: Some(ColliderManifest {
                    mode: ColliderMode::TrimeshStatic,
                    shape: Some("trimesh".to_owned()),
                    triangles: Some(2),
                    vertices: Some(4),
                    hull_count: None,
                    volumetric_error_ratio: None,
                    half_extents_m: None,
                    radius_m: None,
                    half_height_m: None,
                    center_m: None,
                }),
                materials: vec!["stone".to_owned()],
                skeleton: None,
                animations: Vec::new(),
                sprite: None,
                texture: None,
                audio: None,
                cooked_artifacts: BTreeMap::from([
                    ("mesh".to_owned(), tmesh.to_owned()),
                    ("collider".to_owned(), tcol.to_owned()),
                ]),
                warnings: Vec::new(),
            };

        let mut catalog = AssetCatalog::new(Some(root.clone()));
        catalog
            .upsert(make_trimesh_manifest(
                "env/floor.glb",
                floor_hash,
                floor_tmesh_rel,
                floor_tcol_rel,
                5.0,
            ))
            .unwrap();
        catalog
            .upsert(make_trimesh_manifest(
                "env/alt_floor.glb",
                alt_hash,
                alt_tmesh_rel,
                alt_tcol_rel,
                2.0,
            ))
            .unwrap();

        let project_toml = r#"
schema_version = 1
name = "argus_tcol_hydration"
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
                "pos": [0.0, 5.0, 15.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 60.0
            },
            "layers": ["terrain", "actors"],
            "ui": []
        }"#;

        // 4 static cooked-collider entities:
        // - `floor_unit`: unit scale `[1, 1, 1]` at `[0, 0, 0]` (supports hero in `critic.play`!)
        // - `floor_scaled`: `[2, 1, 1]` at `[30, 0, 0]` -> X extents `[-10, 10]` around `30`
        // - `floor_mirrored`: `[-1, 1, 1]` at `[-30, 0, 0]` -> winding inverted to `[0, 2, 1]`!
        // - `parent_scale_root` (`[2, 1, 1]`) -> `child_override` (both `mesh` & `collider_mesh`,
        //   verifying `collider_mesh` precedence AND parent-child scale composition `[2, 1, 1]`)!
        let terrain_layer = r#"{
            "schema_version": 1,
            "name": "terrain",
            "entities": [
                {
                    "id": "floor_unit",
                    "components": {
                        "Transform3D": { "pos": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0] }
                    },
                    "assets": {
                        "mesh": "env/floor.glb",
                        "use_mesh_collider": true
                    }
                },
                {
                    "id": "floor_scaled",
                    "components": {
                        "Transform3D": { "pos": [30.0, 0.0, 0.0], "scale": [2.0, 1.0, 1.0] }
                    },
                    "assets": {
                        "mesh": "env/floor.glb",
                        "use_mesh_collider": true
                    }
                },
                {
                    "id": "floor_mirrored",
                    "components": {
                        "Transform3D": { "pos": [-30.0, 0.0, 0.0], "scale": [-1.0, 1.0, 1.0] }
                    },
                    "assets": {
                        "mesh": "env/floor.glb",
                        "use_mesh_collider": true,
                        "collider_flags": 3,
                        "collision_groups": 7,
                        "collision_mask": 15
                    }
                },
                {
                    "id": "parent_scale_root",
                    "components": {
                        "Transform3D": { "pos": [60.0, 0.0, 0.0], "scale": [2.0, 1.0, 1.0] }
                    }
                },
                {
                    "id": "child_override",
                    "parent": "parent_scale_root",
                    "components": {
                        "Transform3D": { "pos": [0.0, 0.0, 0.0], "scale": [1.5, 1.0, 1.0] }
                    },
                    "assets": {
                        "mesh": "env/floor.glb",
                        "collider_mesh": "env/alt_floor.glb",
                        "use_mesh_collider": true
                    }
                }
            ]
        }"#;

        let actors_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "hero",
                    "components": {
                        "Transform3D": { "pos": [0.0, 2.0, 0.0] },
                        "RigidBody": { "body_type": 0 },
                        "Collider": {
                            "shape_kind": 1,
                            "half_extents": [0.5, 0.5, 0.5]
                        }
                    }
                }
            ]
        }"#;

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/arena/layers/terrain.layer.json".to_owned(),
                terrain_layer.to_owned(),
            ),
            (
                "scenes/arena/layers/actors.layer.json".to_owned(),
                actors_layer.to_owned(),
            ),
        ]);
        let mut ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let cache = StaticCollidersCache::new();

        // Also verify fast path matches slow ECS probe path bit-for-bit WITH cooked colliders!
        let (statics_v1, geom_v1) = cache
            .get_or_build_with_geometry_and_assets(&ws, "scenes/arena", Some(&catalog))
            .unwrap();
        let (slow_statics, slow_geom) =
            build_static_colliders_and_geometry_slow(&ws, "scenes/arena", Some(&catalog)).unwrap();
        assert_eq!(geom_v1, slow_geom);

        let StaticColliders::Dim3(set_v1) = &*statics_v1 else {
            panic!("expected Dim3 static colliders");
        };
        let StaticColliders::Dim3(set_slow) = &*slow_statics else {
            panic!("expected Dim3 slow static colliders");
        };
        assert_eq!(set_v1.topology_hash(), set_slow.topology_hash());
        assert_eq!(set_v1.len(), 4);
        // 4 distinct `(content_hash, quantized_scale)` entries cached in `catalog`.
        assert_eq!(catalog.cached_shape_count(), 4);

        // Locate entries by X coordinate to verify unit, scaled, mirrored, and parented-override!
        let unit_entry = set_v1
            .entries()
            .iter()
            .find(|e| (e.position[0] - 0.0).abs() < 1e-4)
            .unwrap();
        let scaled_entry = set_v1
            .entries()
            .iter()
            .find(|e| (e.position[0] - 30.0).abs() < 1e-4)
            .unwrap();
        let mirrored_entry = set_v1
            .entries()
            .iter()
            .find(|e| (e.position[0] - (-30.0)).abs() < 1e-4)
            .unwrap();
        let child_entry = set_v1
            .entries()
            .iter()
            .find(|e| (e.position[0] - 60.0).abs() < 1e-4)
            .unwrap();

        // 1. Unit `[1,1,1]`: half_extent.x == 5.0, winding `[0, 1, 2]`.
        assert!((unit_entry.half_extents[0] - 5.0).abs() < 1e-4);
        let unit_tm = unit_entry.shape.as_trimesh().unwrap();
        assert_eq!(unit_tm.indices()[0], [0, 1, 2]);

        // 2. Scaled `[2,1,1]`: half_extent.x == 10.0, winding `[0, 1, 2]`.
        assert!((scaled_entry.half_extents[0] - 10.0).abs() < 1e-4);
        let scaled_tm = scaled_entry.shape.as_trimesh().unwrap();
        assert_eq!(scaled_tm.indices()[0], [0, 1, 2]);

        // 3. Mirrored `[-1,1,1]`: winding inverted to `[0, 2, 1]` preserving +Y normal, plus flags & groups!
        let mir_tm = mirrored_entry.shape.as_trimesh().unwrap();
        assert_eq!(mir_tm.indices()[0], [0, 2, 1]);
        let idx = mir_tm.indices()[0];
        let e1 = mir_tm.vertices()[idx[1] as usize] - mir_tm.vertices()[idx[0] as usize];
        let e2 = mir_tm.vertices()[idx[2] as usize] - mir_tm.vertices()[idx[0] as usize];
        assert!(e1.cross(&e2).y > 0.0);
        assert!(mirrored_entry.is_sensor());
        assert_eq!(mirrored_entry.collision_groups, 7);
        assert_eq!(mirrored_entry.collision_mask, 15);

        // 4. Parent `[2,1,1]` * Child `[1.5,1,1]` = `[3,1,1]` applied to `alt_floor.glb` (base half=2.0 -> 6.0)!
        assert!(
            (child_entry.half_extents[0] - 6.0).abs() < 1e-4,
            "collider_mesh (half=2.0) * composed world scale 3.0 must equal 6.0, got {}",
            child_entry.half_extents[0]
        );

        // 5. Delete `.tcol` files from disk, then apply an unrelated `scene.patch` bumping
        //    `workspace_rev`: rebuilding `StaticColliders` MUST reuse memoized `Arc<SharedShape>`
        //    from `catalog` with ZERO disk re-reads!
        std::fs::remove_file(root.join(floor_tcol_rel)).unwrap();
        std::fs::remove_file(root.join(alt_tcol_rel)).unwrap();

        let rev_before = ws.revision_hash().unwrap();
        let patch: ScenePatch = serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "scene": "scenes/arena",
            "ops": [
                {
                    "op": "update_component",
                    "entity": "hero",
                    "component": "Transform3D",
                    "fields": {
                        "pos": [0.5, 2.5, 0.0]
                    }
                }
            ]
        }))
        .unwrap();
        ws.apply_patch(&patch).unwrap();
        assert_ne!(ws.revision_hash().unwrap(), rev_before);

        let statics_v2 = cache
            .get_or_build_with_assets(&ws, "scenes/arena", Some(&catalog))
            .unwrap();
        let StaticColliders::Dim3(set_v2) = &*statics_v2 else {
            panic!("expected Dim3 static colliders after patch");
        };
        let unit_v2 = set_v2
            .entries()
            .iter()
            .find(|e| (e.position[0] - 0.0).abs() < 1e-4)
            .unwrap();
        assert!(
            Arc::ptr_eq(&unit_entry.shape.0, &unit_v2.shape.0),
            "memoized SharedShape must share exact Arc pointer across workspace_rev bumps with zero disk reads"
        );

        // 6. Verify `critic_play_with_assets` hydrates `trimesh_static` into Rapier3D so `hero`
        //    lands on top of `floor_unit` (`y ~= 0.5`) instead of falling into the abyss!
        let play_req = PlayRequest {
            scene: Some("scenes/arena".to_owned()),
            scenario: PlayScenario::Timeline {
                entries: Vec::new(),
            },
            seeds: vec![1],
            max_ticks: 90,
            invariants: vec![PlayInvariant::StayWithinBounds {
                id: "supported_by_cooked_trimesh".to_owned(),
                entity: "hero".to_owned(),
                aabb: crate::play::Aabb3::new([-2.0, 0.2, -2.0], [2.0, 4.0, 2.0]),
            }],
            budgets: Default::default(),
            recorder_config: None,
            limits: None,
            network_sim: None,
        };
        let outcome =
            critic_play_with_assets(&ws, &BTreeMap::new(), &play_req, None, Some(&catalog), None)
                .unwrap();
        assert!(
            outcome.report.passed,
            "hero fell through cooked trimesh_static floor: {:?}",
            outcome.report
        );
    }

    #[test]
    fn bootstrap_hydrates_camera3d_skeletal_anim_point_light_and_rejects_invalid_camera3d() {
        use tethys_sim::{
            CAMERA3D_FLAG_ACTIVE, POINT_LIGHT_FLAG_ACTIVE, SKELETAL_ANIM_FLAG_LOOP,
            SkeletalAnimState, anim_clip_id,
        };

        let project_toml = r#"
schema_version = 1
name = "bootstrap_3d_pods"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/main/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
        let scene_json = r#"{
            "schema_version": 1,
            "id": "main",
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 5.0, 10.0],
                "target": [0.0, 0.0, 0.0],
                "fov_deg": 50.0
            },
            "layers": ["actors"],
            "ui": []
        }"#;
        let run_hash = anim_clip_id("run");
        let valid_layer = format!(
            r#"{{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {{
                    "id": "main_cam",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, 4.0, 8.0] }},
                        "Camera3D": {{
                            "target": [-0.0, 1.0, -0.0],
                            "up": [-0.0, 1.0, -0.0],
                            "fov_deg": 55.0,
                            "near": 0.25,
                            "far": 250.0,
                            "flags": {CAMERA3D_FLAG_ACTIVE}
                        }}
                    }}
                }},
                {{
                    "id": "hero",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, 0.0, 0.0] }},
                        "SkeletalAnimState": {{
                            "start_tick": 12,
                            "clip_hash": {run_hash},
                            "flags": {SKELETAL_ANIM_FLAG_LOOP}
                        }}
                    }},
                    "assets": {{
                        "mesh": "characters/hero.glb",
                        "shading": "toon"
                    }}
                }},
                {{
                    "id": "torch",
                    "components": {{
                        "Transform3D": {{ "pos": [2.0, 3.0, -1.0] }},
                        "PointLight": {{
                            "color": [-0.0, 0.75, 0.25],
                            "intensity": -0.0,
                            "range": 14.0,
                            "flags": {POINT_LIGHT_FLAG_ACTIVE}
                        }}
                    }}
                }}
            ]
        }}"#
        );

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            ("scenes/main/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/main/layers/actors.layer.json".to_owned(),
                valid_layer,
            ),
        ]);
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let boot = build_scene_sim(&ws, &BTreeMap::new(), "scenes/main", 1, None, 4, None).unwrap();

        let cam_id = boot.hydrated.entity_ids["main_cam"];
        let cam = *boot.sim.world().get::<Camera3D>(cam_id).unwrap().unwrap();
        assert_eq!(cam.target[0].to_bits(), 0);
        assert_eq!(cam.target[1], 1.0);
        assert_eq!(cam.target[2].to_bits(), 0);
        assert_eq!(cam.up[0].to_bits(), 0);
        assert_eq!(cam.up[1], 1.0);
        assert_eq!(cam.up[2].to_bits(), 0);
        assert_eq!(cam.fov_deg, 55.0);
        assert_eq!(cam.near, 0.25);
        assert_eq!(cam.far, 250.0);
        assert!(cam.is_active());

        let hero_id = boot.hydrated.entity_ids["hero"];
        let anim = *boot
            .sim
            .world()
            .get::<SkeletalAnimState>(hero_id)
            .unwrap()
            .unwrap();
        assert_eq!(anim.start_tick, 12);
        assert_eq!(anim.clip_hash, run_hash);
        assert!(anim.is_looping());

        let torch_id = boot.hydrated.entity_ids["torch"];
        let light = *boot
            .sim
            .world()
            .get::<PointLight>(torch_id)
            .unwrap()
            .unwrap();
        assert_eq!(light.color[0].to_bits(), 0);
        assert_eq!(light.color[1], 0.75);
        assert_eq!(light.color[2], 0.25);
        assert_eq!(light.intensity.to_bits(), 0);
        assert_eq!(light.range, 14.0);
        assert!(light.is_active());

        // Cross-prefab invalid Camera3D (`prefab.far = 50.0`, `override.near = 60.0`) must be
        // rejected cleanly during bootstrap with a structured error!
        let cam_prefab = r#"{
            "schema_version": 1,
            "id": "CamPrefab",
            "components": {
                "Camera3D": {
                    "near": 0.1,
                    "far": 50.0
                }
            }
        }"#;
        let bad_override_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "bad_cam",
                    "prefab": "CamPrefab",
                    "overrides": {
                        "Camera3D": {
                            "near": 60.0
                        }
                    }
                }
            ]
        }"#;
        let bad_files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml.to_owned()),
            ("prefabs/cam.prefab.json".to_owned(), cam_prefab.to_owned()),
            ("scenes/main/scene.json".to_owned(), scene_json.to_owned()),
            (
                "scenes/main/layers/actors.layer.json".to_owned(),
                bad_override_layer.to_owned(),
            ),
        ]);
        let bad_ws = ProjectWorkspace::load_from_files(&bad_files).unwrap();
        let err = build_scene_sim(&bad_ws, &BTreeMap::new(), "scenes/main", 1, None, 4, None)
            .unwrap_err();
        assert_eq!(err.code(), "ARGUS_SIM_ERROR");

        // Also reject when `shared_static` is passed (bypassing static collider rebuild).
        let err_shared = build_scene_sim(
            &bad_ws,
            &BTreeMap::new(),
            "scenes/main",
            1,
            Some(Arc::new(StaticColliders::None)),
            4,
            None,
        )
        .unwrap_err();
        assert_eq!(err_shared.code(), "ARGUS_SIM_ERROR");
    }
}
