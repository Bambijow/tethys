//! Single shared pure world-to-render 3D extraction module (camera, punctual lights, skeletal
//! pose palette population, and stylized Toon / PBR material resolution).
//!
//! Consumed by both `tethys-player::SceneRenderBridge` and `tethys-mcp::OffscreenScreenshotEngine`
//! so interactive windowed rendering, headless player rendering, and offscreen MCP screenshots
//! stay bit-identical with zero bridge duplication and full `wasm32-unknown-unknown` portability.

use std::collections::BTreeMap;
use std::sync::Arc;

use tethys_assets::{CookedAnimSet, CookedSkeleton};
use tethys_core::Handle;
use tethys_core::math::{Vec3, canonicalize_zero_f32};
use tethys_ecs::{EntityId, World};
use tethys_sim::{
    Camera3D, GlobalTransform3D, PointLight, SimClock, SkeletalAnimState, Transform3D,
};

use crate::error::{RenderError, RenderResult};
use crate::presentation::{
    AnimationPoseRef, MaterialTag, PresentationAuxInputs, PunctualLight, PunctualLightKind,
    RenderMaterial, ShadingModel, TextureTag,
};
use crate::scene::camera::{CameraProjectionMode, RenderCamera, safe_orthonormal_look_basis};
use crate::scene::gpu_assets::GpuResourceRegistry;
use crate::scene::skinning::sample_skeletal_pose;

/// Minimum squared look-direction distance required for a valid [`Camera3D`] component.
const MIN_CAMERA_LOOK_LEN_SQ: f32 = 1e-12;

/// Default fallback fixed simulation timestep in seconds (`1 / 60 s`) when a world lacks a valid
/// [`SimClock`] resource.
const DEFAULT_FIXED_DT_S: f32 = 1.0 / 60.0;

#[inline]
fn canonical_arr3(v: [f32; 3]) -> [f32; 3] {
    [
        canonicalize_zero_f32(v[0]),
        canonicalize_zero_f32(v[1]),
        canonicalize_zero_f32(v[2]),
    ]
}

#[inline]
fn canonical_vec3_arr(v: Vec3) -> [f32; 3] {
    canonical_arr3([v.x, v.y, v.z])
}

#[inline]
const fn canonical_entity_key(entity: EntityId) -> (u32, u32) {
    (entity.index, entity.generation)
}

#[inline]
const fn canonical_entity_u64(entity: EntityId) -> u64 {
    ((entity.index as u64) << 32) | (entity.generation as u64)
}

/// Resolves an entity's world-space position from [`GlobalTransform3D`] when present, falling back
/// to [`Transform3D::pos`], requiring that the entity carries [`Transform3D`].
#[inline]
fn resolve_entity_world_pos(world: &World, entity: EntityId) -> Option<Vec3> {
    let tf = world.get::<Transform3D>(entity).ok().flatten()?;
    let pos = world
        .get::<GlobalTransform3D>(entity)
        .ok()
        .flatten()
        .map(|gt| gt.to_mat4().w_axis.truncate())
        .unwrap_or_else(|| Vec3::from_array(tf.pos));
    pos.is_finite().then_some(pos)
}

/// Collinearity-guarded active [`Camera3D`] resolved from an ECS [`World`].
///
/// The orthonormal basis `(forward, right, up)` is computed via [`safe_orthonormal_look_basis`]
/// and canonicalized (`-0.0 -> +0.0`), making it directly usable for both [`RenderCamera`] and
/// spatial `AudioListener` construction even for vertical Top-Down cameras.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResolvedCamera3D {
    /// Winning canonical [`EntityId`] owning the active [`Camera3D`] component.
    pub entity: EntityId,
    /// Validated, collinearity-guarded [`RenderCamera`] ready for matrix computation.
    pub render_camera: RenderCamera,
    /// Canonicalized world-space eye position `[x, y, z]` in meters.
    pub eye: [f32; 3],
    /// Canonicalized world-space look-at target `[x, y, z]` in meters.
    pub target: [f32; 3],
    /// Canonicalized unit world-space forward direction `[x, y, z]`.
    pub forward: [f32; 3],
    /// Canonicalized unit world-space right direction `[x, y, z]`.
    pub right: [f32; 3],
    /// Canonicalized unit world-space true up direction `[x, y, z]` (guaranteed orthogonal to `forward`).
    pub up: [f32; 3],
}

/// Deterministically resolves the winning active [`Camera3D`] entity in `world`, breaking ties
/// by lowest canonical [`EntityId`] (`(entity.index, entity.generation)`).
///
/// Entities missing [`Transform3D`], with inactive or invalid [`Camera3D`] parameters (e.g.
/// `near <= 0`, `far <= near`, `fov_deg` outside `(0, 180)`, non-finite `eye`/`target`), or with
/// coincident `eye` and `target` (`(target - eye).length_squared() <= 1e-12`) are skipped cleanly
/// so invalid script writes fall back safely to the scene's default camera.
pub fn resolve_active_camera_3d(world: &World) -> Option<ResolvedCamera3D> {
    let mut best: Option<((u32, u32), ResolvedCamera3D)> = None;

    for entity in world.iter_entities() {
        let Some(cam) = world.get::<Camera3D>(entity).ok().flatten() else {
            continue;
        };
        if !cam.is_active() || cam.validate().is_err() {
            continue;
        }
        let Some(eye_vec) = resolve_entity_world_pos(world, entity) else {
            continue;
        };
        let target_vec = Vec3::from_array(cam.target);
        if !target_vec.is_finite() {
            continue;
        }
        let delta = target_vec - eye_vec;
        let delta_len_sq = delta.length_squared();
        if !delta.is_finite() || !delta_len_sq.is_finite() || delta_len_sq <= MIN_CAMERA_LOOK_LEN_SQ
        {
            continue;
        }

        let (forward, right, true_up) =
            safe_orthonormal_look_basis(eye_vec, target_vec, Vec3::from_array(cam.up));

        let eye = canonical_vec3_arr(eye_vec);
        let target = canonical_vec3_arr(target_vec);
        let forward_arr = canonical_vec3_arr(forward);
        let right_arr = canonical_vec3_arr(right);
        let up_arr = canonical_vec3_arr(true_up);

        let render_camera = RenderCamera {
            position: eye,
            target,
            up: up_arr,
            near: cam.near,
            far: cam.far,
            projection: CameraProjectionMode::Perspective {
                fov_y_rad: cam.fov_deg.to_radians(),
            },
        }
        .canonicalized();

        if render_camera.validate().is_err() {
            continue;
        }

        let key = canonical_entity_key(entity);
        let candidate = ResolvedCamera3D {
            entity,
            render_camera,
            eye,
            target,
            forward: forward_arr,
            right: right_arr,
            up: up_arr,
        };

        match best {
            Some((best_key, _)) if key >= best_key => {}
            _ => best = Some((key, candidate)),
        }
    }

    best.map(|(_, resolved)| resolved)
}

/// Deterministically extracts all active, valid, positive-intensity [`PointLight`] entities from
/// `world`, sorted by ascending canonical [`EntityId`] (`(entity.index, entity.generation)`).
pub fn extract_active_point_lights(world: &World) -> Vec<PunctualLight> {
    let mut entries: Vec<((u32, u32), PunctualLight)> = Vec::new();

    for entity in world.iter_entities() {
        let Some(light) = world.get::<PointLight>(entity).ok().flatten() else {
            continue;
        };
        if !light.is_active()
            || light.validate().is_err()
            || light.intensity <= 0.0
            || light.range <= 0.0
        {
            continue;
        }
        let Some(pos) = resolve_entity_world_pos(world, entity) else {
            continue;
        };

        let punctual = PunctualLight {
            id: canonical_entity_u64(entity),
            priority: 0,
            position: canonical_vec3_arr(pos),
            color: canonical_arr3(light.color),
            intensity: canonicalize_zero_f32(light.intensity),
            range: canonicalize_zero_f32(light.range),
            kind: PunctualLightKind::Point,
        }
        .canonicalized();

        entries.push((canonical_entity_key(entity), punctual));
    }

    entries.sort_by_key(|(key, _)| *key);
    entries.into_iter().map(|(_, light)| light).collect()
}

/// Deterministic material binding description derived from an entity's `materials` slot map and
/// optional `shading` override (`"pbr"` or `"toon"`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedMaterialBindingSpec {
    /// Optional albedo texture asset ID (`"albedo"`, then `"*"`, then first non-`"normal"` /
    /// non-`"emissive"` entry in deterministic [`BTreeMap`] order).
    pub albedo_asset: Option<String>,
    /// Optional linear tangent-space normal map asset ID (`"normal"`).
    pub normal_asset: Option<String>,
    /// Optional sRGB emissive texture asset ID (`"emissive"`).
    pub emissive_asset: Option<String>,
    /// `true` when stylized Toon shading is enabled (`shading == Some("toon")`).
    pub is_toon: bool,
    /// Deterministic cache key encoding `(shading, albedo, normal, emissive)`.
    pub cache_key: String,
}

/// Deterministically resolves albedo/normal/emissive texture slots, shading mode, and a canonical
/// cache key from an entity's `materials` map and optional `shading` string.
pub fn resolve_material_binding_spec(
    materials: &BTreeMap<String, String>,
    shading: Option<&str>,
) -> ResolvedMaterialBindingSpec {
    let albedo_asset = materials
        .get("albedo")
        .or_else(|| materials.get("*"))
        .or_else(|| {
            materials
                .iter()
                .find(|(slot, _)| slot.as_str() != "normal" && slot.as_str() != "emissive")
                .map(|(_, val)| val)
        })
        .cloned();
    let normal_asset = materials.get("normal").cloned();
    let emissive_asset = materials.get("emissive").cloned();
    let is_toon = shading == Some("toon");

    let shading_tag = if is_toon { "toon" } else { "pbr" };
    let a = albedo_asset.as_deref().unwrap_or("");
    let n = normal_asset.as_deref().unwrap_or("");
    let e = emissive_asset.as_deref().unwrap_or("");
    let cache_key = format!(
        "mat:{shading_tag}|a:{}:{a}|n:{}:{n}|e:{}:{e}",
        a.len(),
        n.len(),
        e.len(),
    );

    ResolvedMaterialBindingSpec {
        albedo_asset,
        normal_asset,
        emissive_asset,
        is_toon,
        cache_key,
    }
}

/// Builds a canonical [`RenderMaterial`] for a 3D entity using either stylized Toon shading or
/// standard PBR shading with optional albedo, normal, and emissive texture handles.
pub fn build_entity_render_material(
    is_toon: bool,
    albedo: Option<Handle<TextureTag>>,
    normal: Option<Handle<TextureTag>>,
    emissive: Option<Handle<TextureTag>>,
) -> RenderMaterial {
    let albedo = albedo.filter(|h| h.is_valid());
    let normal = normal.filter(|h| h.is_valid());
    let emissive = emissive.filter(|h| h.is_valid());

    let (shading_model, albedo_color, metallic, roughness) = if is_toon {
        (
            ShadingModel::Toon {
                bands: 3,
                shadow_tint: [0.35, 0.38, 0.52],
                specular_step: 0.55,
                rim_strength: 0.30,
                rim_color: [0.95, 0.98, 1.0],
            },
            if albedo.is_some() {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.78, 0.80, 0.85, 1.0]
            },
            0.0,
            0.55,
        )
    } else {
        (
            ShadingModel::Pbr,
            if albedo.is_some() {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [0.76, 0.79, 0.84, 1.0]
            },
            0.05,
            0.62,
        )
    };

    RenderMaterial {
        albedo_color,
        albedo_texture: albedo.unwrap_or(Handle::INVALID),
        normal_texture: normal.unwrap_or(Handle::INVALID),
        emissive_color: if emissive.is_some() {
            [1.0, 1.0, 1.0]
        } else {
            [0.0, 0.0, 0.0]
        },
        emissive_texture: emissive.unwrap_or(Handle::INVALID),
        metallic,
        roughness,
        shading_model,
        ..RenderMaterial::default()
    }
    .canonicalized()
}

#[inline]
fn format_opt_texture_handle(handle: Option<Handle<TextureTag>>) -> String {
    match handle.and_then(|h| h.index().zip(h.generation())) {
        Some((idx, generation)) => format!("{idx}:{generation}"),
        None => "none".to_owned(),
    }
}

/// Resolves or registers a cached [`RenderMaterial`] in `registry` and `material_cache` for a
/// [`ResolvedMaterialBindingSpec`] and its resolved optional KTX2 texture handles.
///
/// Keying the cache by both `spec.cache_key` and the active texture handles guarantees cache hits
/// across frames while safely re-registering a fresh material if an underlying texture was evicted
/// and re-uploaded under a new handle.
pub fn get_or_register_entity_material(
    registry: &mut GpuResourceRegistry,
    material_cache: &mut BTreeMap<String, Handle<MaterialTag>>,
    spec: &ResolvedMaterialBindingSpec,
    albedo: Option<Handle<TextureTag>>,
    normal: Option<Handle<TextureTag>>,
    emissive: Option<Handle<TextureTag>>,
) -> RenderResult<Handle<MaterialTag>> {
    let albedo = albedo.filter(|h| h.is_valid());
    let normal = normal.filter(|h| h.is_valid());
    let emissive = emissive.filter(|h| h.is_valid());

    let key = format!(
        "{}|h:{},{},{}",
        spec.cache_key,
        format_opt_texture_handle(albedo),
        format_opt_texture_handle(normal),
        format_opt_texture_handle(emissive),
    );
    if let Some(&handle) = material_cache.get(&key) {
        return Ok(handle);
    }

    let material = build_entity_render_material(spec.is_toon, albedo, normal, emissive);
    let handle = registry.register_material(material)?;
    material_cache.insert(key, handle);
    Ok(handle)
}

/// Reads the fixed simulation timestep in seconds from `world`'s [`SimClock`] resource, falling
/// back deterministically to `1.0 / 60.0` when absent or invalid.
pub fn resolve_world_fixed_dt_s(world: &World) -> f32 {
    world
        .resource::<SimClock>()
        .ok()
        .and_then(|clock| clock.dt_secs_f32().ok())
        .filter(|dt| dt.is_finite() && *dt > 0.0)
        .unwrap_or(DEFAULT_FIXED_DT_S)
}

/// Samples `entity`'s skeletal animation state from `(world, skeleton, anim_set)` at
/// `(current_tick, fixed_dt_s)`, appends its validated skinning matrices to `aux.joint_palettes`,
/// and inserts the resulting [`AnimationPoseRef`] into `aux.animation_poses`.
#[allow(clippy::too_many_arguments)]
pub fn append_entity_skeletal_pose(
    world: &World,
    entity: EntityId,
    skeleton: &CookedSkeleton,
    anim_set: &CookedAnimSet,
    fallback_clip_name: Option<&str>,
    current_tick: u64,
    fixed_dt_s: f32,
    aux: &mut PresentationAuxInputs,
) -> RenderResult<AnimationPoseRef> {
    let state = world
        .get::<SkeletalAnimState>(entity)
        .ok()
        .flatten()
        .copied();
    let sampled = sample_skeletal_pose(
        skeleton,
        anim_set,
        state,
        fallback_clip_name,
        current_tick,
        fixed_dt_s,
    )?;

    let joint_palette_offset = u32::try_from(aux.joint_palettes.len()).map_err(|_| {
        RenderError::invalid_skeleton("joint_palettes buffer offset exceeded u32::MAX")
    })?;
    let joint_count = u16::try_from(sampled.skin_matrices.len()).map_err(|_| {
        RenderError::invalid_skeleton("sampled skeletal pose joint count exceeded u16::MAX")
    })?;

    aux.joint_palettes.extend_from_slice(&sampled.skin_matrices);
    let pose_ref = AnimationPoseRef {
        clip_hash: u64::from(sampled.clip_hash),
        normalized_time: sampled.normalized_time,
        joint_palette_offset,
        joint_count,
    }
    .canonicalized();
    aux.animation_poses.insert(entity, pose_ref);
    Ok(pose_ref)
}

/// Pure per-entity 3D mesh material and animation binding descriptors handed to
/// [`populate_3d_world_aux`].
#[derive(Copy, Clone, Debug)]
pub struct Entity3DBindingInput<'a> {
    /// Target ECS entity carrying a bound 3D mesh.
    pub entity: EntityId,
    /// Bound mesh asset identifier (e.g. `"assets/characters/hero.glb"`).
    pub mesh_asset_id: &'a str,
    /// Material slot overrides (`"albedo"`, `"normal"`, `"emissive"`, `"*"`, etc.).
    pub materials: &'a BTreeMap<String, String>,
    /// Optional surface shading override (`Some("toon")` or `Some("pbr")`).
    pub shading: Option<&'a str>,
    /// Optional fallback skeletal animation clip name from scene `assets.anim_clip`.
    pub fallback_clip_name: Option<&'a str>,
}

/// Camera selection policy for [`populate_3d_world_aux`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum WorldCameraPolicy {
    /// Prefer the active ECS [`Camera3D`] component when valid, falling back to `fallback`.
    PreferWorldCamera {
        /// Fallback camera used when `world` contains no valid active [`Camera3D`].
        fallback: RenderCamera,
    },
    /// Use an explicitly validated [`RenderCamera`] (e.g. MCP screenshot camera override).
    Explicit(RenderCamera),
}

/// Bridge-supplied asset adapter invoked by [`populate_3d_world_aux`] to resolve cached GPU
/// materials and cooked skeletal rigs without duplicating world extraction logic across crates.
pub trait World3DAssetResolver {
    /// Resolves or registers a [`Handle<MaterialTag>`] for `spec`.
    fn resolve_material(
        &mut self,
        spec: &ResolvedMaterialBindingSpec,
    ) -> Option<Handle<MaterialTag>>;

    /// Resolves the cooked `(CookedSkeleton, CookedAnimSet)` pair for `mesh_asset_id` when the
    /// mesh manifest carries both `"skeleton"` and `"animations"` artifacts.
    fn resolve_rig(&mut self, mesh_asset_id: &str) -> Option<Arc<(CookedSkeleton, CookedAnimSet)>>;
}

/// Single shared world-to-render 3D population helper that populates `aux.camera`,
/// `aux.punctual_lights`, per-entity stylized/PBR `aux.material_handles`, and per-entity skeletal
/// `aux.joint_palettes` + `aux.animation_poses` in deterministic canonical [`EntityId`] order.
///
/// Returns the resolved active [`ResolvedCamera3D`] if `world` contains one.
pub fn populate_3d_world_aux<R: World3DAssetResolver>(
    world: &World,
    tick: u64,
    camera_policy: WorldCameraPolicy,
    mesh_bindings: &[Entity3DBindingInput<'_>],
    resolver: &mut R,
    aux: &mut PresentationAuxInputs,
) -> Option<ResolvedCamera3D> {
    let resolved_camera = resolve_active_camera_3d(world);
    aux.camera = match camera_policy {
        WorldCameraPolicy::PreferWorldCamera { fallback } => {
            resolved_camera.map_or(fallback, |c| c.render_camera)
        }
        WorldCameraPolicy::Explicit(camera) => camera,
    };

    aux.punctual_lights = extract_active_point_lights(world);

    let fixed_dt_s = resolve_world_fixed_dt_s(world);

    let mut ordered_indices: Vec<usize> = (0..mesh_bindings.len()).collect();
    ordered_indices.sort_by_key(|&i| canonical_entity_key(mesh_bindings[i].entity));

    for idx in ordered_indices {
        let binding = mesh_bindings[idx];
        let mat_spec = resolve_material_binding_spec(binding.materials, binding.shading);
        if let Some(mat_handle) = resolver.resolve_material(&mat_spec) {
            aux.material_handles.insert(binding.entity, mat_handle);
        }

        if let Some(rig) = resolver.resolve_rig(binding.mesh_asset_id) {
            let _ = append_entity_skeletal_pose(
                world,
                binding.entity,
                &rig.0,
                &rig.1,
                binding.fallback_clip_name,
                tick,
                fixed_dt_s,
                aux,
            );
        }
    }

    resolved_camera
}

#[cfg(test)]
mod tests {
    use tethys_core::math::{Mat4, Quat, Vec3};
    use tethys_sim::{
        CAMERA3D_FLAG_ACTIVE, Camera3D, GlobalTransform3D, POINT_LIGHT_FLAG_ACTIVE, PointLight,
        SimClock, Transform3D, WorldProfile, WorldProfileConfig, register_sim_defaults,
    };

    use super::*;

    fn new_test_world() -> World {
        let mut world = World::with_seed(1);
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d())
            .expect("register sim defaults");
        world.seal().expect("seal world");
        world
    }

    #[test]
    fn resolve_active_camera_3d_tie_breaks_skips_invalid_and_guards_top_down() {
        let mut world = new_test_world();

        // Empty world -> None.
        assert!(resolve_active_camera_3d(&world).is_none());

        // Spawn an entity that will carry invalid cameras (near <= 0, far <= near, fov >= 180, coincident).
        let e_invalid = world.spawn();
        world
            .insert(
                e_invalid,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.0, 5.0, 5.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                ),
            )
            .unwrap();
        for bad_cam in [
            Camera3D {
                near: 0.0,
                ..Camera3D::default()
            },
            Camera3D {
                near: 10.0,
                far: 10.0,
                ..Camera3D::default()
            },
            Camera3D {
                fov_deg: 180.0,
                ..Camera3D::default()
            },
            Camera3D {
                target: [0.0, 5.0, 5.0], // coincident with eye
                ..Camera3D::default()
            },
            Camera3D {
                flags: 0, // inactive
                ..Camera3D::default()
            },
        ] {
            world.insert(e_invalid, bad_cam).unwrap();
            assert!(
                resolve_active_camera_3d(&world).is_none(),
                "invalid/inactive camera should yield None: {bad_cam:?}"
            );
        }

        // Spawn two valid active cameras: e_low (vertical Top-Down with up=[0,1,0]) and e_high.
        let e_low = world.spawn();
        let e_high = world.spawn();
        assert!(e_low.index < e_high.index);

        // Give e_low a GlobalTransform3D that overrides Transform3D.pos.
        world
            .insert(
                e_low,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(1.0, 1.0, 1.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                ),
            )
            .unwrap();
        world
            .insert(
                e_low,
                GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 12.0, 0.0))),
            )
            .unwrap();
        world
            .insert(
                e_low,
                Camera3D {
                    target: [0.0, 0.0, 0.0],
                    up: [0.0, 1.0, 0.0], // collinear with vertical look!
                    fov_deg: 55.0,
                    near: 0.2,
                    far: 150.0,
                    flags: CAMERA3D_FLAG_ACTIVE,
                },
            )
            .unwrap();

        world
            .insert(
                e_high,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.0, 3.0, 8.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                ),
            )
            .unwrap();
        world
            .insert(
                e_high,
                Camera3D {
                    target: [0.0, 0.0, 0.0],
                    up: [0.0, 1.0, 0.0],
                    fov_deg: 60.0,
                    near: 0.1,
                    far: 100.0,
                    flags: CAMERA3D_FLAG_ACTIVE,
                },
            )
            .unwrap();

        // Lowest canonical EntityId (`e_low`) must win, use GlobalTransform3D eye, and guard Top-Down up!
        let resolved = resolve_active_camera_3d(&world).expect("active camera");
        assert_eq!(resolved.entity, e_low);
        assert_eq!(resolved.eye, [0.0, 12.0, 0.0]);
        assert_eq!(resolved.up, [0.0, 0.0, -1.0]);
        let mats = resolved
            .render_camera
            .compute_camera_matrices([640, 360], WorldProfile::Full3D)
            .expect("Top-Down camera matrices must be valid and NaN-free");
        assert!(mats.view_proj.is_finite());

        // Deactivate e_low -> e_high takes over cleanly.
        world
            .insert(
                e_low,
                Camera3D {
                    flags: 0,
                    ..Camera3D::default()
                },
            )
            .unwrap();
        let next = resolve_active_camera_3d(&world).expect("fallback active camera");
        assert_eq!(next.entity, e_high);
        assert_eq!(next.eye, [0.0, 3.0, 8.0]);
    }

    #[test]
    fn extract_active_point_lights_sorts_by_entity_id_and_filters_inactive_or_zero() {
        let mut world = new_test_world();

        let e0 = world.spawn();
        let e1 = world.spawn();
        let e2 = world.spawn();
        let e3 = world.spawn();

        // Insert out of order (e2 first, then e0) and add inactive/zero lights on e1/e3.
        world
            .insert(
                e2,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(2.0, 3.0, 4.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                ),
            )
            .unwrap();
        world
            .insert(
                e2,
                PointLight {
                    color: [1.0, 0.5, 0.2],
                    intensity: 8.0,
                    range: 10.0,
                    flags: POINT_LIGHT_FLAG_ACTIVE,
                },
            )
            .unwrap();

        world
            .insert(
                e0,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.0, 1.0, 0.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                ),
            )
            .unwrap();
        world
            .insert(
                e0,
                GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(-3.0, 2.0, 1.0))),
            )
            .unwrap();
        world
            .insert(
                e0,
                PointLight {
                    color: [0.2, 0.8, 1.0],
                    intensity: 12.0,
                    range: 15.0,
                    flags: POINT_LIGHT_FLAG_ACTIVE,
                },
            )
            .unwrap();

        // Inactive light on e1 -> ignored.
        world
            .insert(
                e1,
                Transform3D::from_pos_rot_scale(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
            )
            .unwrap();
        world
            .insert(
                e1,
                PointLight {
                    flags: 0,
                    ..PointLight::default()
                },
            )
            .unwrap();

        // Zero-intensity light on e3 -> ignored.
        world
            .insert(
                e3,
                Transform3D::from_pos_rot_scale(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
            )
            .unwrap();
        world
            .insert(
                e3,
                PointLight {
                    intensity: 0.0,
                    flags: POINT_LIGHT_FLAG_ACTIVE,
                    ..PointLight::default()
                },
            )
            .unwrap();

        let lights = extract_active_point_lights(&world);
        assert_eq!(lights.len(), 2);
        assert_eq!(lights[0].id, canonical_entity_u64(e0));
        assert_eq!(lights[0].position, [-3.0, 2.0, 1.0]);
        assert_eq!(lights[1].id, canonical_entity_u64(e2));
        assert_eq!(lights[1].position, [2.0, 3.0, 4.0]);
        assert!(lights[0].id < lights[1].id);
    }

    #[test]
    fn resolve_material_binding_spec_and_build_entity_render_material_are_deterministic() {
        let mut slots = BTreeMap::new();
        slots.insert("normal".to_owned(), "assets/nrm.png".to_owned());
        slots.insert("emissive".to_owned(), "assets/emi.png".to_owned());
        slots.insert("body".to_owned(), "assets/body.png".to_owned());

        let spec_fallback = resolve_material_binding_spec(&slots, Some("toon"));
        assert_eq!(
            spec_fallback.albedo_asset.as_deref(),
            Some("assets/body.png")
        );
        assert_eq!(
            spec_fallback.normal_asset.as_deref(),
            Some("assets/nrm.png")
        );
        assert_eq!(
            spec_fallback.emissive_asset.as_deref(),
            Some("assets/emi.png")
        );
        assert!(spec_fallback.is_toon);

        slots.insert("*".to_owned(), "assets/star.png".to_owned());
        let spec_star = resolve_material_binding_spec(&slots, Some("pbr"));
        assert_eq!(spec_star.albedo_asset.as_deref(), Some("assets/star.png"));
        assert!(!spec_star.is_toon);
        assert_ne!(spec_fallback.cache_key, spec_star.cache_key);

        slots.insert("albedo".to_owned(), "assets/albedo.png".to_owned());
        let spec_albedo = resolve_material_binding_spec(&slots, Some("toon"));
        assert_eq!(
            spec_albedo.albedo_asset.as_deref(),
            Some("assets/albedo.png")
        );

        let toon_untex = build_entity_render_material(true, None, None, None);
        assert!(matches!(
            toon_untex.shading_model,
            ShadingModel::Toon { bands: 3, .. }
        ));
        assert_eq!(toon_untex.albedo_color, [0.78, 0.80, 0.85, 1.0]);
        assert_eq!(toon_untex.emissive_color, [0.0, 0.0, 0.0]);

        let fake_tex = Handle::<TextureTag>::new(1, 1).expect("valid texture handle");
        let pbr_tex = build_entity_render_material(false, Some(fake_tex), None, Some(fake_tex));
        assert_eq!(pbr_tex.shading_model, ShadingModel::Pbr);
        assert_eq!(pbr_tex.albedo_color, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(pbr_tex.emissive_color, [1.0, 1.0, 1.0]);
    }
}
