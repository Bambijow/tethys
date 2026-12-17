//! Deterministic scene-to-[`SimWorld`] bootstrap, shared `Arc<StaticColliders>` builder/cache,
//! and static + dynamic [`SceneGeometrySummary`] extraction for Open-Argus.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tethys_core::math::{Quat, Vec2, Vec3, canonicalize_zero_f32};
use tethys_ecs::{EntityId, World};
use tethys_scene::{HydratedScene, ProjectWorkspace};
use tethys_script::{
    ComponentCatalog, ScriptPhase, ScriptRuntime, ScriptVmConfig, register_script_events,
};
use tethys_sim::{
    Collider, ColliderShapeKind, GlobalTransform3D, Parent, PhysicsPlane, Rotation2D, SimClock,
    SimWorld, SimWorldBuilder, StaticColliderSet2D, StaticColliderSet3D, StaticColliderSpec2D,
    StaticColliderSpec3D, StaticColliders, Transform3D, WorldProfile, WorldProfileConfig,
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
    Ok(build_static_colliders_and_geometry(workspace, scene_path)?.1)
}

/// Builds both the shared `Arc<StaticColliders>` and the deterministic [`SceneGeometrySummary`]
/// from a single Frame-0 probe hydration of `scene_path`.
pub fn build_static_colliders_and_geometry(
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

fn resolve_world_pose_3d(world: &World, entity: EntityId) -> ArgusResult<([f32; 3], Quat)> {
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
fn quat_normalize_algebraic(q: Quat) -> Quat {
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
