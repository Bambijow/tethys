//! Deterministic scene-to-[`SimWorld`] bootstrap, shared `Arc<StaticColliders>` builder/cache,
//! and static + dynamic [`SceneGeometrySummary`] extraction for Open-Argus.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tethys_core::math::{
    Quat, Vec2, Vec3, canonicalize_zero_f32, ensure_finite_f32, ensure_finite_vec3,
    ensure_unit_quat,
};
use tethys_ecs::{EntityId, SimComponent, World};
use tethys_scene::{
    ComponentTypeRegistry, EntitySpec, HydratedScene, LAYER_SCHEMA_VERSION, LoadedScene,
    MAX_HIERARCHY_DEPTH, ProjectWorkspace, ResolvedPrefab, is_valid_semantic_id,
};
use tethys_script::{
    ComponentCatalog, PodFieldType, ScriptPhase, ScriptRuntime, ScriptVmConfig,
    register_script_events,
};
use tethys_sim::{
    Collider, ColliderFlags, ColliderShapeKind, GlobalTransform3D, Parent, PhysicsPlane,
    Rotation2D, SimClock, SimError, SimResult, SimWorld, SimWorldBuilder, StaticColliderSet2D,
    StaticColliderSet3D, StaticColliderSpec2D, StaticColliderSpec3D, StaticColliders, Transform3D,
    WorldProfile, WorldProfileConfig, decompose_quat_2d, register_sim_defaults,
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

type StaticCacheMap = BTreeMap<(String, String), (Arc<StaticColliders>, SceneGeometrySummary)>;

/// Thread-safe cache of `Arc<StaticColliders>` and [`SceneGeometrySummary`] keyed by
/// `(workspace_revision_hex, canonical_scene_dir)` so parallel `rayon` simulation sweeps share
/// static terrain geometry without rebuilding Rapier `SharedShape`s.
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
        Ok(self.get_or_build_with_geometry(workspace, scene_path)?.0)
    }

    /// Looks up or builds both the shared `Arc<StaticColliders>` and [`SceneGeometrySummary`]
    /// for `(workspace, scene_path)`.
    pub fn get_or_build_with_geometry(
        &self,
        workspace: &ProjectWorkspace,
        scene_path: &str,
    ) -> ArgusResult<(Arc<StaticColliders>, SceneGeometrySummary)> {
        let (scene_dir, _) =
            workspace
                .lookup_scene(scene_path)
                .ok_or_else(|| ArgusError::SceneNotFound {
                    scene: scene_path.to_owned(),
                })?;
        let key = (workspace.revision_hash()?, scene_dir.to_owned());
        {
            let guard = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(found) = guard.get(&key) {
                return Ok(found.clone());
            }
        }
        let built = build_static_colliders_and_geometry(workspace, scene_dir)?;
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
    Ok(build_static_colliders_and_geometry(workspace, scene_path)?.0)
}

/// Extracts a deterministic [`SceneGeometrySummary`] (all static and dynamic colliders with
/// Frame-0 propagated poses, flags, and entity names) for `scene_path`.
pub fn extract_scene_geometry(
    workspace: &ProjectWorkspace,
    scene_path: &str,
) -> ArgusResult<SceneGeometrySummary> {
    if let Some((_, summary)) =
        try_build_static_colliders_and_geometry_fast(workspace, scene_path, false)?
    {
        return Ok(summary);
    }
    Ok(build_static_colliders_and_geometry_slow(workspace, scene_path)?.1)
}

/// Builds both the shared `Arc<StaticColliders>` and the deterministic [`SceneGeometrySummary`]
/// from a single Frame-0 pass over `scene_path`.
pub fn build_static_colliders_and_geometry(
    workspace: &ProjectWorkspace,
    scene_path: &str,
) -> ArgusResult<(Arc<StaticColliders>, SceneGeometrySummary)> {
    if let Some((Some(statics), summary)) =
        try_build_static_colliders_and_geometry_fast(workspace, scene_path, true)?
    {
        return Ok((statics, summary));
    }
    build_static_colliders_and_geometry_slow(workspace, scene_path)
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
}

/// Single validated entity slot ready for topological Frame-0 pose propagation and geometry checks.
#[derive(Copy, Clone, Debug)]
pub(crate) struct ValidatedEntitySlot<'a> {
    pub(crate) id: &'a str,
    pub(crate) layer_idx: usize,
    pub(crate) parent_slot: Option<usize>,
    pub(crate) depth: usize,
    pub(crate) geom: ExtractedEntityGeometry,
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
) -> Result<ExtractedEntityGeometry, ()> {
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

    Ok(ExtractedEntityGeometry {
        local_transform,
        explicit_global,
        collider,
    })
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
    let slot = &slots[slot_idx];
    let has_parent_transform = slot
        .parent_slot
        .is_some_and(|p_idx| slots[p_idx].geom.local_transform.is_some());

    if has_parent_transform && let Some(Some(gt)) = globals.get(slot_idx) {
        return extract_pose_from_global_matrix(&gt.cols);
    }

    if let Some(tf) = slot.geom.local_transform {
        let pos = [
            canonicalize_zero_f32(tf.pos[0]),
            canonicalize_zero_f32(tf.pos[1]),
            canonicalize_zero_f32(tf.pos[2]),
        ];
        return (pos, quat_normalize_algebraic(tf.rotation()));
    }

    if let Some(gt) = slot.geom.explicit_global {
        return extract_pose_from_global_matrix(&gt.cols);
    }

    ([0.0, 0.0, 0.0], Quat::IDENTITY)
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
            let geom =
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
    )?;
    Ok(Some(built))
}

fn build_static_colliders_and_geometry_slow(
    workspace: &ProjectWorkspace,
    scene_path: &str,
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
            let mut builder_3d = StaticColliderSet3D::builder();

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
    let (scene_dir_ref, loaded_scene) =
        workspace
            .lookup_scene(scene_path)
            .ok_or_else(|| ArgusError::SceneNotFound {
                scene: scene_path.to_owned(),
            })?;
    let scene_dir = scene_dir_ref.to_owned();

    let static_colliders = match shared_static {
        Some(shared) => shared,
        None => build_static_colliders(workspace, &scene_dir)?,
    };

    let fixed_tick = workspace.config.to_fixed_tick()?;
    let profile: WorldProfileConfig = workspace.config.to_world_profile_config()?;
    let action_map = workspace.config.to_input_action_map()?;

    let mut builder = SimWorldBuilder::new()
        .seed(seed)
        .clock(SimClock::from_fixed_tick(fixed_tick)?)
        .profile(profile)
        .input_action_map(action_map)
        .static_colliders((*static_colliders).clone())
        .checkpoint_slots(checkpoint_slots);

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

    for semantic_id in &hydrated.spawn_order {
        let entity_id = hydrated.entity_ids[semantic_id];
        sim.world_mut()
            .set_stable_name(entity_id, semantic_id.as_str())?;
    }

    let mut scripts = ScriptRuntime::new(catalog.clone(), vm_config.unwrap_or_default())?;
    scripts.set_prefab_spawner(Box::new(workspace.prefab_spawner()));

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
    let has_parent_transform = if let Some(parent) = world.get::<Parent>(entity)? {
        world.is_alive(parent.entity) && world.get::<Transform3D>(parent.entity)?.is_some()
    } else {
        false
    };

    if has_parent_transform && let Some(gt) = world.get::<GlobalTransform3D>(entity)? {
        return Ok(extract_pose_from_global_matrix(&gt.cols));
    }

    if let Some(tf) = world.get::<Transform3D>(entity)? {
        let pos = [
            canonicalize_zero_f32(tf.pos[0]),
            canonicalize_zero_f32(tf.pos[1]),
            canonicalize_zero_f32(tf.pos[2]),
        ];
        return Ok((pos, quat_normalize_algebraic(tf.rotation())));
    }

    if let Some(gt) = world.get::<GlobalTransform3D>(entity)? {
        return Ok(extract_pose_from_global_matrix(&gt.cols));
    }

    Ok(([0.0, 0.0, 0.0], Quat::IDENTITY))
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

/// Extracts world-space `(translation, unit_rotation)` from a column-major 4x4 transform matrix
/// using strictly algebraic IEEE-754 operations (`+`, `-`, `*`, `/`, `sqrt` via Shepperd's method),
/// matching `tethys-sim`'s internal parented-collider pose extraction.
fn extract_pose_from_global_matrix(cols: &[[f32; 4]; 4]) -> ([f32; 3], Quat) {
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

    if len0 <= 1e-6 || len1 <= 1e-6 || len2 <= 1e-6 {
        return (pos, Quat::IDENTITY);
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
    if det < 0.0 {
        m00 = -m00;
        m10 = -m10;
        m20 = -m20;
    }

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

    (pos, quat_normalize_algebraic(raw_quat))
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
                try_build_static_colliders_and_geometry_fast(&ws, "scenes/arena", true)
                    .unwrap()
                    .expect("fast path must handle valid hierarchical scene");
            let fast_statics = fast_statics.expect("requested static colliders arc");
            let (_, fast_geom_only) =
                try_build_static_colliders_and_geometry_fast(&ws, "scenes/arena", false)
                    .unwrap()
                    .expect("fast geometry-only path must succeed");

            let (slow_statics, slow_geom) =
                build_static_colliders_and_geometry_slow(&ws, "scenes/arena").unwrap();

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
}
