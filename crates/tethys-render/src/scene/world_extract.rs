//! Single shared pure world-to-render 3D extraction module (camera, punctual lights, skeletal
//! pose palette population, and stylized Toon / PBR material resolution).
//!
//! Consumed by both `tethys-player::SceneRenderBridge` and `tethys-mcp::OffscreenScreenshotEngine`
//! so interactive windowed rendering, headless player rendering, and offscreen MCP screenshots
//! stay bit-identical with zero bridge duplication and full `wasm32-unknown-unknown` portability.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use tethys_assets::{
    AssetCatalog, AssetManifest, CookedMeshSdf, KTX2_SUPERCOMPRESSION_NONE,
    KTX2_SUPERCOMPRESSION_ZSTD, Ktx2HeaderSummary, TextureColorSpace, TextureFilter,
    normalize_and_validate_asset_path,
};
use tethys_assets::{AssetResult, CookQuality, CookedAnimSet, CookedSkeleton};
use tethys_core::Handle;
use tethys_core::math::{Vec3, canonicalize_zero_f32};
use tethys_ecs::{EntityId, World};
#[cfg(not(target_arch = "wasm32"))]
use tethys_sim::WorldProfile;
use tethys_sim::{
    Camera3D, GlobalTransform3D, PointLight, SimClock, SkeletalAnimState, Transform3D,
};

#[cfg(not(target_arch = "wasm32"))]
use crate::RenderProfile;
use crate::error::{RenderError, RenderResult};
#[cfg(not(target_arch = "wasm32"))]
use crate::gi3d::Gi3dMode;
use crate::presentation::frame::SdfTag;
use crate::presentation::{
    AnimationPoseRef, MaterialTag, PresentationAuxInputs, PunctualLight, PunctualLightKind,
    RenderMaterial, ShaderTag, ShadingModel, TextureTag,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::rhi::RenderDevice;
use crate::scene::camera::{CameraProjectionMode, RenderCamera, safe_orthonormal_look_basis};
use crate::scene::gpu_assets::GpuResourceRegistry;
use crate::scene::skinning::sample_skeletal_pose;
#[cfg(not(target_arch = "wasm32"))]
use crate::scene::skinning::validate_skeletal_clip_hashes;

/// Default maximum number of content-addressed GPU textures retained in [`Shared3DAssetCache`].
pub const DEFAULT_MAX_CACHED_TEXTURES: usize = 128;

/// Default maximum number of content-addressed registered materials retained in
/// [`Shared3DAssetCache`].
pub const DEFAULT_MAX_CACHED_MATERIALS: usize = 256;

/// Default maximum number of cooked skeletal rigs retained in [`Shared3DAssetCache`].
pub const DEFAULT_MAX_CACHED_RIGS: usize = 128;

/// Default maximum number of content-addressed GPU mesh SDFs retained in [`Shared3DAssetCache`].
pub const DEFAULT_MAX_CACHED_SDFS: usize = 128;

/// Default maximum estimated uploaded GPU asset VRAM retained before LRU eviction (`128 MiB`).
pub const DEFAULT_MAX_CACHED_VRAM_BYTES: u64 = 128 * 1024 * 1024;

/// Optional runtime decoder callback expanding a Zstd-supercompressed KTX2 byte stream into an
/// uncompressed KTX2 byte stream (e.g. `tethys_assets::decode_ktx2_zstd_to_uncompressed`).
pub type Ktx2ZstdDecoder = fn(&[u8]) -> AssetResult<Vec<u8>>;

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

/// Deterministic material binding description derived from an entity's `materials` slot map,
/// optional `shading` override (`"pbr"` or `"toon"`), and optional custom shader handle.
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
    /// Optional registered custom Forward+ shader handle (`None` uses built-in Forward+ pipeline).
    pub custom_shader: Option<Handle<ShaderTag>>,
    /// Deterministic cache key encoding `(shading, albedo, normal, emissive, custom_shader)`.
    pub cache_key: String,
}

#[inline]
fn format_opt_shader_handle(handle: Option<Handle<ShaderTag>>) -> String {
    match handle.and_then(|h| h.index().zip(h.generation())) {
        Some((idx, generation)) => format!("{idx}:{generation}"),
        None => "none".to_owned(),
    }
}

/// Deterministically resolves albedo/normal/emissive texture slots, shading mode, and a canonical
/// cache key from an entity's `materials` map and optional `shading` string (with `custom_shader: None`).
pub fn resolve_material_binding_spec(
    materials: &BTreeMap<String, String>,
    shading: Option<&str>,
) -> ResolvedMaterialBindingSpec {
    resolve_material_binding_spec_with_shader(materials, shading, None)
}

/// Deterministically resolves albedo/normal/emissive texture slots, shading mode, optional custom
/// shader handle, and a canonical cache key from an entity's `materials` map, optional `shading`
/// string, and optional `custom_shader` handle.
pub fn resolve_material_binding_spec_with_shader(
    materials: &BTreeMap<String, String>,
    shading: Option<&str>,
    custom_shader: Option<Handle<ShaderTag>>,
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
    let custom_shader = custom_shader.filter(|h| h.is_valid());

    let shading_tag = if is_toon { "toon" } else { "pbr" };
    let a = albedo_asset.as_deref().unwrap_or("");
    let n = normal_asset.as_deref().unwrap_or("");
    let e = emissive_asset.as_deref().unwrap_or("");
    let s = format_opt_shader_handle(custom_shader);
    let cache_key = format!(
        "mat:{shading_tag}|a:{}:{a}|n:{}:{n}|e:{}:{e}|s:{s}",
        a.len(),
        n.len(),
        e.len(),
    );

    ResolvedMaterialBindingSpec {
        albedo_asset,
        normal_asset,
        emissive_asset,
        is_toon,
        custom_shader,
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
    build_entity_render_material_with_shader(is_toon, albedo, normal, emissive, None)
}

/// Builds a canonical [`RenderMaterial`] for a 3D entity with optional albedo, normal, emissive
/// texture handles and an optional registered [`Handle<ShaderTag>`] custom shader override.
pub fn build_entity_render_material_with_shader(
    is_toon: bool,
    albedo: Option<Handle<TextureTag>>,
    normal: Option<Handle<TextureTag>>,
    emissive: Option<Handle<TextureTag>>,
    custom_shader: Option<Handle<ShaderTag>>,
) -> RenderMaterial {
    let albedo = albedo.filter(|h| h.is_valid());
    let normal = normal.filter(|h| h.is_valid());
    let emissive = emissive.filter(|h| h.is_valid());
    let custom_shader = custom_shader.filter(|h| h.is_valid());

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
        custom_shader,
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

/// Moves `key` to the most-recently-used back position of `lru` when present.
pub fn touch_lru(lru: &mut VecDeque<String>, key: &str) {
    if let Some(pos) = lru.iter().position(|k| k == key)
        && let Some(moved) = lru.remove(pos)
    {
        lru.push_back(moved);
    }
}

/// Safely resolves a cooked asset path `cooked_rel` inside `project_root`, rejecting invalid
/// asset paths, missing files, and canonicalized symlink or traversal escapes outside
/// `project_root`.
#[cfg(not(target_arch = "wasm32"))]
pub fn resolve_safe_cooked_path(project_root: &Path, cooked_rel: &str) -> Option<PathBuf> {
    let norm_rel = normalize_and_validate_asset_path(cooked_rel).ok()?;
    let candidate = project_root.join(norm_rel);
    let canonical_root = std::fs::canonicalize(project_root).ok()?;
    let canonical_file = std::fs::canonicalize(&candidate).ok()?;
    if !canonical_file.starts_with(&canonical_root) {
        return None;
    }
    Some(canonical_file)
}

/// Content-addressed uploaded GPU texture handle and dimensions retained in [`Shared3DAssetCache`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CachedGpuTexture {
    /// Uploaded [`GpuResourceRegistry`] texture handle.
    pub handle: Handle<TextureTag>,
    /// Texture pixel width.
    pub width: u32,
    /// Texture pixel height.
    pub height: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct CachedEntityMaterial {
    handle: Handle<MaterialTag>,
    textures: [Option<Handle<TextureTag>>; 3],
    custom_shader: Option<Handle<ShaderTag>>,
}

#[derive(Clone, Debug)]
struct CachedGpuSdf {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    asset_id: String,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    content_hash: String,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    sdf_rel_path: String,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    cook_quality: CookQuality,
    handle: Handle<SdfTag>,
}

/// Shared bounded LRU asset cache for GPU textures, stylized/PBR materials, cooked skeletal rigs,
/// and GPU mesh SDFs.
///
/// Consumed by both `tethys-player::SceneRenderBridge` and
/// `tethys-mcp::OffscreenScreenshotEngine` so interactive rendering and offscreen screenshots share
/// identical caching, bounded eviction, stale-material pruning, SDF hot-swap/unload symmetry, and
/// KTX2/rig loading semantics.
#[derive(Debug)]
pub struct Shared3DAssetCache {
    texture_cache: BTreeMap<String, CachedGpuTexture>,
    texture_lru: VecDeque<String>,
    protected_textures: BTreeSet<String>,

    material_cache: BTreeMap<String, CachedEntityMaterial>,
    material_lru: VecDeque<String>,
    protected_materials: BTreeSet<String>,

    rig_cache: BTreeMap<String, Arc<(CookedSkeleton, CookedAnimSet)>>,
    rig_lru: VecDeque<String>,

    sdf_cache: BTreeMap<String, CachedGpuSdf>,
    sdf_lru: VecDeque<String>,
    sdf_asset_active_key: BTreeMap<String, String>,
    protected_sdfs: BTreeSet<String>,
    failed_sdfs: BTreeSet<(String, String, String)>,

    max_textures: usize,
    max_materials: usize,
    max_rigs: usize,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    max_sdfs: usize,
    max_vram_bytes: u64,
}

impl Default for Shared3DAssetCache {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_CACHED_TEXTURES,
            DEFAULT_MAX_CACHED_MATERIALS,
            DEFAULT_MAX_CACHED_RIGS,
            DEFAULT_MAX_CACHED_VRAM_BYTES,
        )
    }
}

impl Shared3DAssetCache {
    /// Creates an empty bounded [`Shared3DAssetCache`] with explicit texture, material, rig, and
    /// VRAM eviction limits.
    #[must_use]
    pub fn new(
        max_textures: usize,
        max_materials: usize,
        max_rigs: usize,
        max_vram_bytes: u64,
    ) -> Self {
        Self {
            texture_cache: BTreeMap::new(),
            texture_lru: VecDeque::new(),
            protected_textures: BTreeSet::new(),
            material_cache: BTreeMap::new(),
            material_lru: VecDeque::new(),
            protected_materials: BTreeSet::new(),
            rig_cache: BTreeMap::new(),
            rig_lru: VecDeque::new(),
            sdf_cache: BTreeMap::new(),
            sdf_lru: VecDeque::new(),
            sdf_asset_active_key: BTreeMap::new(),
            protected_sdfs: BTreeSet::new(),
            failed_sdfs: BTreeSet::new(),
            max_textures,
            max_materials,
            max_rigs,
            max_sdfs: DEFAULT_MAX_CACHED_SDFS,
            max_vram_bytes,
        }
    }

    /// Clears per-frame eviction protections (call at the start of each frame and on timeline
    /// discontinuities).
    pub fn clear_frame_protections(&mut self) {
        self.protected_textures.clear();
        self.protected_materials.clear();
        self.protected_sdfs.clear();
    }

    /// Returns the number of cached content-addressed GPU textures.
    #[must_use]
    pub fn cached_texture_count(&self) -> usize {
        self.texture_cache.len()
    }

    /// Returns the number of cached content-addressed registered materials.
    #[must_use]
    pub fn cached_material_count(&self) -> usize {
        self.material_cache.len()
    }

    /// Returns the number of cached cooked skeletal rigs.
    #[must_use]
    pub fn cached_rig_count(&self) -> usize {
        self.rig_cache.len()
    }

    /// Returns the number of cached content-addressed GPU mesh SDFs currently resident in the
    /// global SDF slab.
    #[must_use]
    pub fn cached_sdf_count(&self) -> usize {
        self.sdf_cache.len()
    }

    /// Returns the active [`Handle<SdfTag>`] currently uploaded for `asset_id`, if any.
    #[must_use]
    pub fn cached_sdf_handle(&self, asset_id: &str) -> Option<Handle<SdfTag>> {
        let key = self.sdf_asset_active_key.get(asset_id)?;
        self.sdf_cache.get(key).map(|entry| entry.handle)
    }

    /// Returns `true` if `(asset_id, content_hash, sdf_rel_path)` is currently negative-cached
    /// after a failed load or upload attempt.
    #[must_use]
    pub fn has_failed_sdf(&self, asset_id: &str, content_hash: &str, sdf_rel_path: &str) -> bool {
        self.failed_sdfs.contains(&(
            asset_id.to_owned(),
            content_hash.to_owned(),
            sdf_rel_path.to_owned(),
        ))
    }

    /// Unloads the cached GPU mesh SDF for `asset_id` via
    /// [`GpuResourceRegistry::unload_mesh_sdf`], reclaiming its global SDF slab VRAM immediately.
    pub fn unload_mesh_sdf_for_asset(
        &mut self,
        registry: &mut GpuResourceRegistry,
        asset_id: &str,
    ) -> bool {
        let Some(key) = self.sdf_asset_active_key.remove(asset_id) else {
            return false;
        };
        if let Some(pos) = self.sdf_lru.iter().position(|k| k == &key) {
            self.sdf_lru.remove(pos);
        }
        self.protected_sdfs.remove(&key);
        if let Some(entry) = self.sdf_cache.remove(&key) {
            return registry.unload_mesh_sdf(entry.handle);
        }
        false
    }

    /// Unloads all cached GPU mesh SDFs whose `asset_id` is absent from `active_asset_ids`,
    /// returning the number of reclaimed SDF handles.
    pub fn unload_scene_sdfs(
        &mut self,
        registry: &mut GpuResourceRegistry,
        active_asset_ids: &BTreeSet<String>,
    ) -> usize {
        let stale_assets: Vec<String> = self
            .sdf_asset_active_key
            .keys()
            .filter(|asset_id| !active_asset_ids.contains(*asset_id))
            .cloned()
            .collect();
        let mut unloaded = 0usize;
        for asset_id in stale_assets {
            if self.unload_mesh_sdf_for_asset(registry, &asset_id) {
                unloaded += 1;
            }
        }
        unloaded
    }

    /// Unloads every cached GPU mesh SDF in this cache, returning SDF slab VRAM back to baseline.
    pub fn clear_sdfs(&mut self, registry: &mut GpuResourceRegistry) -> usize {
        let assets: Vec<String> = self.sdf_asset_active_key.keys().cloned().collect();
        let mut unloaded = 0usize;
        for asset_id in assets {
            if self.unload_mesh_sdf_for_asset(registry, &asset_id) {
                unloaded += 1;
            }
        }
        unloaded
    }

    /// Returns the configured `(max_textures, max_materials, max_rigs, max_vram_bytes)` bounds.
    #[must_use]
    pub const fn limits(&self) -> (usize, usize, usize, u64) {
        (
            self.max_textures,
            self.max_materials,
            self.max_rigs,
            self.max_vram_bytes,
        )
    }

    /// Clears all cached textures, materials, rigs, and per-frame protection sets without unloading
    /// externally managed registry resources.
    pub fn clear_entries(&mut self) {
        self.texture_cache.clear();
        self.texture_lru.clear();
        self.protected_textures.clear();
        self.material_cache.clear();
        self.material_lru.clear();
        self.protected_materials.clear();
        self.rig_cache.clear();
        self.rig_lru.clear();
        self.sdf_cache.clear();
        self.sdf_lru.clear();
        self.sdf_asset_active_key.clear();
        self.protected_sdfs.clear();
        self.failed_sdfs.clear();
    }

    /// Resolves or registers a bounded, LRU-tracked [`RenderMaterial`] in `registry` for `spec`
    /// and its resolved optional texture handles.
    pub fn register_or_get_material(
        &mut self,
        registry: &mut GpuResourceRegistry,
        spec: &ResolvedMaterialBindingSpec,
        albedo: Option<Handle<TextureTag>>,
        normal: Option<Handle<TextureTag>>,
        emissive: Option<Handle<TextureTag>>,
    ) -> RenderResult<Handle<MaterialTag>> {
        let albedo = albedo.filter(|h| h.is_valid());
        let normal = normal.filter(|h| h.is_valid());
        let emissive = emissive.filter(|h| h.is_valid());
        let custom_shader = spec
            .custom_shader
            .filter(|h| h.is_valid() && registry.custom_shader(*h).is_some());

        let key = format!(
            "{}|h:{},{},{}|sh:{}",
            spec.cache_key,
            format_opt_texture_handle(albedo),
            format_opt_texture_handle(normal),
            format_opt_texture_handle(emissive),
            format_opt_shader_handle(custom_shader),
        );

        if let Some(&entry) = self.material_cache.get(&key) {
            let shader_still_valid = entry
                .custom_shader
                .is_none_or(|sh| registry.custom_shader(sh).is_some());
            if registry.material(entry.handle).is_some()
                && entry.custom_shader == custom_shader
                && shader_still_valid
            {
                touch_lru(&mut self.material_lru, &key);
                self.protected_materials.insert(key);
                return Ok(entry.handle);
            }
            self.material_cache.remove(&key);
            if let Some(pos) = self.material_lru.iter().position(|k| k == &key) {
                self.material_lru.remove(pos);
            }
        }

        let material = build_entity_render_material_with_shader(
            spec.is_toon,
            albedo,
            normal,
            emissive,
            custom_shader,
        );
        let handle = registry.register_material(material)?;
        self.material_cache.insert(
            key.clone(),
            CachedEntityMaterial {
                handle,
                textures: [albedo, normal, emissive],
                custom_shader,
            },
        );
        self.material_lru.push_back(key.clone());
        self.protected_materials.insert(key);
        self.evict_materials_if_needed(registry);
        Ok(handle)
    }

    fn evict_materials_if_needed(&mut self, registry: &mut GpuResourceRegistry) {
        while self.material_cache.len() > self.max_materials {
            let Some(pos) = self
                .material_lru
                .iter()
                .position(|k| !self.protected_materials.contains(k))
            else {
                break;
            };
            if let Some(evict_key) = self.material_lru.remove(pos)
                && let Some(entry) = self.material_cache.remove(&evict_key)
            {
                let _ = registry.unload_material(entry.handle);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Shared3DAssetCache {
    /// Loads and caches a cooked KTX2 artifact from `catalog` into `registry`, decoding
    /// Zstd-supercompressed payloads via `zstd_decoder` when provided, and enforcing bounded LRU
    /// and VRAM eviction.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load_cached_ktx2_artifact(
        &mut self,
        device: &RenderDevice,
        registry: &mut GpuResourceRegistry,
        catalog: &AssetCatalog,
        manifest: &AssetManifest,
        rel_tex: &str,
        role_name: &str,
        color_space: TextureColorSpace,
        world_profile: WorldProfile,
        zstd_decoder: Option<Ktx2ZstdDecoder>,
    ) -> Option<CachedGpuTexture> {
        let norm_rel = normalize_and_validate_asset_path(rel_tex).ok()?;
        let cs_tag = match color_space {
            TextureColorSpace::Srgb => "srgb",
            TextureColorSpace::Linear => "linear",
        };
        let key = format!("ktx2:{}:{}:{}", manifest.content_hash, norm_rel, cs_tag);

        if let Some(&cached) = self.texture_cache.get(&key) {
            touch_lru(&mut self.texture_lru, &key);
            self.protected_textures.insert(key);
            return Some(cached);
        }

        let root = catalog.project_root()?;
        let full_path = resolve_safe_cooked_path(root, &norm_rel)?;
        let bytes = std::fs::read(&full_path).ok()?;
        let header = Ktx2HeaderSummary::parse_bytes(&bytes).ok()?;

        // Decode Zstd-supercompressed final cooked `.ktx2` artifacts to uncompressed KTX2 in
        // memory via the caller-supplied runtime decoder callback so `tethys-render` stays free
        // of Zstd dependencies.
        let decoded_owned: Vec<u8>;
        let upload_bytes: &[u8] = if header.supercompression_scheme == KTX2_SUPERCOMPRESSION_NONE {
            &bytes
        } else if header.supercompression_scheme == KTX2_SUPERCOMPRESSION_ZSTD {
            let decoder = zstd_decoder?;
            decoded_owned = decoder(&bytes).ok()?;
            &decoded_owned
        } else {
            return None;
        };

        let filter = if world_profile == WorldProfile::Pure2D {
            TextureFilter::Nearest
        } else {
            TextureFilter::Linear
        };
        let label = format!("{}:{role_name}", manifest.asset_id);
        let handle = registry
            .upload_ktx2_texture(
                device.device(),
                device.queue(),
                &label,
                upload_bytes,
                Some(color_space),
                filter,
            )
            .ok()?;
        let tex_meta = registry.texture(handle)?;
        let cached = CachedGpuTexture {
            handle,
            width: tex_meta.width,
            height: tex_meta.height,
        };
        self.texture_cache.insert(key.clone(), cached);
        self.texture_lru.push_back(key.clone());
        self.protected_textures.insert(key);
        self.evict_textures_if_needed(registry);
        Some(cached)
    }

    /// Resolves and uploads a material texture asset (`"texture"` or `preferred_role`) via
    /// [`Self::try_load_cached_ktx2_artifact`].
    #[allow(clippy::too_many_arguments)]
    pub fn try_load_material_texture(
        &mut self,
        device: &RenderDevice,
        registry: &mut GpuResourceRegistry,
        catalog: &AssetCatalog,
        asset_id: &str,
        preferred_role: &str,
        color_space: TextureColorSpace,
        world_profile: WorldProfile,
        zstd_decoder: Option<Ktx2ZstdDecoder>,
    ) -> Option<Handle<TextureTag>> {
        let manifest = catalog.get(asset_id)?;
        let (role_name, rel_tex) = if let Some(rel) = manifest.cooked_artifacts.get("texture") {
            ("texture", rel)
        } else {
            let rel = manifest.cooked_artifacts.get(preferred_role)?;
            (preferred_role, rel)
        };
        self.try_load_cached_ktx2_artifact(
            device,
            registry,
            catalog,
            manifest,
            rel_tex,
            role_name,
            color_space,
            world_profile,
            zstd_decoder,
        )
        .map(|t| t.handle)
    }

    /// Resolves optional albedo, normal, and emissive KTX2 textures for `spec` and returns the
    /// bounded cached [`Handle<MaterialTag>`] registered in `registry`.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_entity_material(
        &mut self,
        device: &RenderDevice,
        registry: &mut GpuResourceRegistry,
        catalog: &AssetCatalog,
        spec: &ResolvedMaterialBindingSpec,
        world_profile: WorldProfile,
        zstd_decoder: Option<Ktx2ZstdDecoder>,
    ) -> Option<Handle<MaterialTag>> {
        let albedo = spec.albedo_asset.as_deref().and_then(|id| {
            self.try_load_material_texture(
                device,
                registry,
                catalog,
                id,
                "albedo",
                TextureColorSpace::Srgb,
                world_profile,
                zstd_decoder,
            )
        });
        let normal = spec.normal_asset.as_deref().and_then(|id| {
            self.try_load_material_texture(
                device,
                registry,
                catalog,
                id,
                "normal",
                TextureColorSpace::Linear,
                world_profile,
                zstd_decoder,
            )
        });
        let emissive = spec.emissive_asset.as_deref().and_then(|id| {
            self.try_load_material_texture(
                device,
                registry,
                catalog,
                id,
                "emissive",
                TextureColorSpace::Srgb,
                world_profile,
                zstd_decoder,
            )
        });
        self.register_or_get_material(registry, spec, albedo, normal, emissive)
            .ok()
    }

    /// Loads and LRU-caches the cooked `(CookedSkeleton, CookedAnimSet)` rig pair for `mesh_id`
    /// when its manifest exposes both `"skeleton"` and `"animations"` artifacts.
    pub fn try_load_cached_rig(
        &mut self,
        catalog: &AssetCatalog,
        mesh_id: &str,
    ) -> Option<Arc<(CookedSkeleton, CookedAnimSet)>> {
        let manifest = catalog.get(mesh_id)?;
        let skel_rel = manifest.cooked_artifacts.get("skeleton")?;
        let anim_rel = manifest.cooked_artifacts.get("animations")?;
        let norm_skel = normalize_and_validate_asset_path(skel_rel).ok()?;
        let norm_anim = normalize_and_validate_asset_path(anim_rel).ok()?;
        let key = format!("rig:{}:{norm_skel}:{norm_anim}", manifest.content_hash);
        if let Some(cached) = self.rig_cache.get(&key) {
            let arc = Arc::clone(cached);
            touch_lru(&mut self.rig_lru, &key);
            return Some(arc);
        }
        let root = catalog.project_root()?;
        let skel_path = resolve_safe_cooked_path(root, &norm_skel)?;
        let anim_path = resolve_safe_cooked_path(root, &norm_anim)?;
        let skeleton = CookedSkeleton::read_from_file(&skel_path).ok()?;
        let anim_set = CookedAnimSet::read_from_file(&anim_path).ok()?;
        validate_skeletal_clip_hashes(&anim_set).ok()?;
        let arc = Arc::new((skeleton, anim_set));
        self.rig_cache.insert(key.clone(), Arc::clone(&arc));
        self.rig_lru.push_back(key);
        self.evict_rigs_if_needed();
        Some(arc)
    }

    fn evict_textures_if_needed(&mut self, registry: &mut GpuResourceRegistry) {
        while self.texture_cache.len() > self.max_textures
            || registry.uploaded_vram_bytes() > self.max_vram_bytes
        {
            let Some(pos) = self
                .texture_lru
                .iter()
                .position(|k| !self.protected_textures.contains(k))
            else {
                break;
            };
            if let Some(evict_key) = self.texture_lru.remove(pos)
                && let Some(entry) = self.texture_cache.remove(&evict_key)
            {
                let _ = registry.unload_texture(entry.handle);
                self.prune_materials_referencing_texture(registry, entry.handle);
            }
        }
    }

    fn prune_materials_referencing_texture(
        &mut self,
        registry: &mut GpuResourceRegistry,
        evicted_tex: Handle<TextureTag>,
    ) {
        let stale_keys: Vec<String> = self
            .material_cache
            .iter()
            .filter(|(_, entry)| entry.textures.contains(&Some(evicted_tex)))
            .map(|(k, _)| k.clone())
            .collect();
        if stale_keys.is_empty() {
            return;
        }
        let stale_set: BTreeSet<&str> = stale_keys.iter().map(String::as_str).collect();
        self.material_lru
            .retain(|k| !stale_set.contains(k.as_str()));
        for key in stale_keys {
            self.protected_materials.remove(&key);
            if let Some(entry) = self.material_cache.remove(&key) {
                let _ = registry.unload_material(entry.handle);
            }
        }
    }

    fn evict_rigs_if_needed(&mut self) {
        while self.rig_cache.len() > self.max_rigs {
            let Some(evict_key) = self.rig_lru.pop_front() else {
                break;
            };
            self.rig_cache.remove(&evict_key);
        }
    }

    /// Applies an asynchronous [`CookedMeshSdf`] completion only if GI3D is active, `asset_id` is
    /// still in `active_scene_assets`, present in `catalog` with matching `expected_content_hash`,
    /// and advertises a `"sdf"` cooked artifact. Stale completions for evicted, unloaded, or
    /// superseded assets are cleanly ignored (`Ok(None)`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_async_sdf_completion(
        &mut self,
        device: &RenderDevice,
        registry: &mut GpuResourceRegistry,
        catalog: &AssetCatalog,
        asset_id: &str,
        expected_content_hash: &str,
        active_scene_assets: &BTreeSet<String>,
        sdf: &CookedMeshSdf,
        gi3d_mode: Gi3dMode,
    ) -> RenderResult<Option<Handle<SdfTag>>> {
        if device.profile() == RenderProfile::WebLite || gi3d_mode == Gi3dMode::Disabled {
            return Ok(None);
        }
        if !active_scene_assets.contains(asset_id) {
            return Ok(None);
        }
        let Some(manifest) = catalog.get(asset_id) else {
            return Ok(None);
        };
        if manifest.content_hash != expected_content_hash {
            return Ok(None);
        }
        let Some(rel_sdf) = manifest.cooked_artifacts.get("sdf") else {
            return Ok(None);
        };
        let norm_rel = normalize_and_validate_asset_path(rel_sdf)
            .map_err(|err| RenderError::asset_upload(format!("invalid SDF path: {err}")))?;
        let key = format!(
            "tsdf:{}:{}:{norm_rel}",
            manifest.asset_id, manifest.content_hash
        );
        if let Some(existing) = self.sdf_cache.get(&key)
            && existing.content_hash == manifest.content_hash
            && existing.sdf_rel_path == norm_rel
            && existing.cook_quality == manifest.cook_quality
        {
            touch_lru(&mut self.sdf_lru, &key);
            return Ok(Some(existing.handle));
        }

        let handle =
            registry.upload_mesh_sdf(device.device(), device.queue(), &manifest.asset_id, sdf)?;
        let failed_key = (
            manifest.asset_id.clone(),
            manifest.content_hash.clone(),
            norm_rel.clone(),
        );
        self.failed_sdfs.remove(&failed_key);
        self.replace_cached_sdf(
            registry,
            &manifest.asset_id,
            key.clone(),
            CachedGpuSdf {
                asset_id: manifest.asset_id.clone(),
                content_hash: manifest.content_hash.clone(),
                sdf_rel_path: norm_rel,
                cook_quality: manifest.cook_quality,
                handle,
            },
        );
        self.protected_sdfs.insert(key);
        self.evict_sdfs_if_needed(registry);
        Ok(Some(handle))
    }

    /// Loads or retrieves a cached GPU mesh SDF for `mesh_id`, enforcing `WebLite`/non-`Full3D`
    /// zero-SDF-VRAM bypass, `Preview` invalidation, negative caching of failed loads, and bounded
    /// LRU + VRAM eviction.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load_bound_sdf(
        &mut self,
        device: &RenderDevice,
        registry: &mut GpuResourceRegistry,
        catalog: &AssetCatalog,
        mesh_id: &str,
        world_profile: WorldProfile,
        render_profile: RenderProfile,
        gi3d_mode: Gi3dMode,
    ) -> Handle<SdfTag> {
        if world_profile != WorldProfile::Full3D
            || render_profile == RenderProfile::WebLite
            || gi3d_mode == Gi3dMode::Disabled
        {
            if !self.sdf_cache.is_empty() {
                let _ = self.clear_sdfs(registry);
            }
            return Handle::INVALID;
        }
        let Some(manifest) = catalog.get(mesh_id) else {
            let _ = self.unload_mesh_sdf_for_asset(registry, mesh_id);
            return Handle::INVALID;
        };
        let Some(rel_sdf) = manifest.cooked_artifacts.get("sdf") else {
            // While `Preview` (`cooked_artifacts["sdf"]` absent), keep `Handle::INVALID` so the
            // hollow-bounds AABB guard prevents single-mesh rooms from blacking out interior
            // probes, and reclaim any superseded SDF handle if the asset was downgraded.
            let _ = self.unload_mesh_sdf_for_asset(registry, &manifest.asset_id);
            return Handle::INVALID;
        };
        let Ok(norm_rel) = normalize_and_validate_asset_path(rel_sdf) else {
            let _ = self.unload_mesh_sdf_for_asset(registry, &manifest.asset_id);
            return Handle::INVALID;
        };
        let failed_key = (
            manifest.asset_id.clone(),
            manifest.content_hash.clone(),
            norm_rel.clone(),
        );
        if self.failed_sdfs.contains(&failed_key) {
            let _ = self.unload_mesh_sdf_for_asset(registry, &manifest.asset_id);
            return Handle::INVALID;
        }
        let key = format!(
            "tsdf:{}:{}:{norm_rel}",
            manifest.asset_id, manifest.content_hash
        );

        if let Some(cached) = self.sdf_cache.get(&key)
            && cached.content_hash == manifest.content_hash
            && cached.sdf_rel_path == norm_rel
            && cached.cook_quality == manifest.cook_quality
        {
            let handle = cached.handle;
            touch_lru(&mut self.sdf_lru, &key);
            self.protected_sdfs.insert(key);
            return handle;
        }

        let Ok(cooked_sdf) = catalog.load_cooked_sdf(&manifest.asset_id) else {
            let _ = self.unload_mesh_sdf_for_asset(registry, &manifest.asset_id);
            self.failed_sdfs.insert(failed_key);
            return Handle::INVALID;
        };
        let Ok(handle) = registry.upload_mesh_sdf(
            device.device(),
            device.queue(),
            &manifest.asset_id,
            &cooked_sdf,
        ) else {
            let _ = self.unload_mesh_sdf_for_asset(registry, &manifest.asset_id);
            self.failed_sdfs.insert(failed_key);
            return Handle::INVALID;
        };

        self.failed_sdfs.remove(&failed_key);
        self.replace_cached_sdf(
            registry,
            &manifest.asset_id,
            key.clone(),
            CachedGpuSdf {
                asset_id: manifest.asset_id.clone(),
                content_hash: manifest.content_hash.clone(),
                sdf_rel_path: norm_rel,
                cook_quality: manifest.cook_quality,
                handle,
            },
        );
        self.protected_sdfs.insert(key);
        self.evict_sdfs_if_needed(registry);
        handle
    }

    /// Reclaims any cached GPU SDF whose asset was removed from `catalog` or reverted to a
    /// `Preview` manifest lacking `"sdf"`.
    pub fn prune_catalog_removed_sdfs(
        &mut self,
        registry: &mut GpuResourceRegistry,
        catalog: &AssetCatalog,
    ) {
        let stale: Vec<String> = self
            .sdf_asset_active_key
            .keys()
            .filter(|asset_id| {
                catalog
                    .get(asset_id)
                    .is_none_or(|m| !m.cooked_artifacts.contains_key("sdf"))
            })
            .cloned()
            .collect();
        for asset_id in stale {
            let _ = self.unload_mesh_sdf_for_asset(registry, &asset_id);
        }
    }

    fn replace_cached_sdf(
        &mut self,
        registry: &mut GpuResourceRegistry,
        asset_id: &str,
        new_key: String,
        entry: CachedGpuSdf,
    ) {
        if let Some(old_key) = self
            .sdf_asset_active_key
            .insert(asset_id.to_owned(), new_key.clone())
        {
            if let Some(pos) = self.sdf_lru.iter().position(|k| k == &old_key) {
                self.sdf_lru.remove(pos);
            }
            if let Some(old_entry) = self.sdf_cache.remove(&old_key)
                && old_entry.handle != entry.handle
            {
                let _ = registry.unload_mesh_sdf(old_entry.handle);
            }
        }
        self.sdf_cache.insert(new_key.clone(), entry);
        self.sdf_lru.push_back(new_key);
    }

    fn evict_sdfs_if_needed(&mut self, registry: &mut GpuResourceRegistry) {
        while self.sdf_cache.len() > self.max_sdfs
            || registry.uploaded_vram_bytes() > self.max_vram_bytes
        {
            let Some(pos) = self
                .sdf_lru
                .iter()
                .position(|k| !self.protected_sdfs.contains(k))
            else {
                break;
            };
            if let Some(evict_key) = self.sdf_lru.remove(pos)
                && let Some(entry) = self.sdf_cache.remove(&evict_key)
            {
                if self
                    .sdf_asset_active_key
                    .get(&entry.asset_id)
                    .is_some_and(|k| k == &evict_key)
                {
                    self.sdf_asset_active_key.remove(&entry.asset_id);
                }
                let _ = registry.unload_mesh_sdf(entry.handle);
            }
        }
    }
}

/// Shared host-side [`World3DAssetResolver`] adapter pairing [`Shared3DAssetCache`] with a
/// [`GpuResourceRegistry`], [`RenderDevice`], and [`AssetCatalog`].
#[cfg(not(target_arch = "wasm32"))]
pub struct Shared3DAssetResolver<'a> {
    cache: &'a mut Shared3DAssetCache,
    registry: &'a mut GpuResourceRegistry,
    device: &'a RenderDevice,
    catalog: &'a AssetCatalog,
    world_profile: WorldProfile,
    zstd_decoder: Option<Ktx2ZstdDecoder>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> Shared3DAssetResolver<'a> {
    /// Creates a shared [`World3DAssetResolver`] delegating material and rig resolution to
    /// [`Shared3DAssetCache`].
    #[must_use]
    pub fn new(
        cache: &'a mut Shared3DAssetCache,
        registry: &'a mut GpuResourceRegistry,
        device: &'a RenderDevice,
        catalog: &'a AssetCatalog,
        world_profile: WorldProfile,
        zstd_decoder: Option<Ktx2ZstdDecoder>,
    ) -> Self {
        Self {
            cache,
            registry,
            device,
            catalog,
            world_profile,
            zstd_decoder,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl World3DAssetResolver for Shared3DAssetResolver<'_> {
    fn resolve_material(
        &mut self,
        spec: &ResolvedMaterialBindingSpec,
    ) -> Option<Handle<MaterialTag>> {
        self.cache.resolve_entity_material(
            self.device,
            self.registry,
            self.catalog,
            spec,
            self.world_profile,
            self.zstd_decoder,
        )
    }

    fn resolve_rig(&mut self, mesh_asset_id: &str) -> Option<Arc<(CookedSkeleton, CookedAnimSet)>> {
        self.cache.try_load_cached_rig(self.catalog, mesh_asset_id)
    }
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
    populate_3d_world_aux_with_shaders(
        world,
        tick,
        camera_policy,
        mesh_bindings,
        None,
        None,
        resolver,
        aux,
    )
}

/// Shared world-to-render 3D population helper supporting optional per-entity custom shader path
/// bindings (`entity_shader_paths`) resolved against registered shader handles (`shader_handles`).
///
/// Entities with `None` shader paths or unresolved/unloaded shader paths gracefully resolve
/// `RenderMaterial::custom_shader = None` (rendering via the built-in Forward+ pipeline) and
/// automatically bind `Some(handle)` once the shader path is registered.
#[allow(clippy::too_many_arguments)]
pub fn populate_3d_world_aux_with_shaders<R: World3DAssetResolver>(
    world: &World,
    tick: u64,
    camera_policy: WorldCameraPolicy,
    mesh_bindings: &[Entity3DBindingInput<'_>],
    entity_shader_paths: Option<&BTreeMap<EntityId, String>>,
    shader_handles: Option<&BTreeMap<String, Handle<ShaderTag>>>,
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
        let custom_shader = entity_shader_paths
            .and_then(|paths| paths.get(&binding.entity))
            .and_then(|shader_path| {
                shader_handles.and_then(|handles| handles.get(shader_path).copied())
            })
            .filter(|h| h.is_valid());
        let mat_spec = resolve_material_binding_spec_with_shader(
            binding.materials,
            binding.shading,
            custom_shader,
        );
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

    #[test]
    fn touch_lru_moves_existing_key_to_back_and_ignores_missing() {
        let mut lru = VecDeque::from(["a".to_owned(), "b".to_owned(), "c".to_owned()]);
        touch_lru(&mut lru, "a");
        assert_eq!(
            lru.iter().map(String::as_str).collect::<Vec<_>>(),
            vec!["b", "c", "a"]
        );
        touch_lru(&mut lru, "missing");
        assert_eq!(
            lru.iter().map(String::as_str).collect::<Vec<_>>(),
            vec!["b", "c", "a"]
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn resolve_safe_cooked_path_allows_in_root_and_rejects_escape() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NONCE: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let n = NONCE.fetch_add(1, Ordering::Relaxed);
        let base = std::env::temp_dir().join(format!("tethys_world_extract_path_{pid}_{n}"));
        let root = base.join("project");
        let outside = base.join("outside.txt");
        let cooked = root.join(".tethys/cooked/a.ktx2");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(cooked.parent().unwrap()).expect("create cooked dir");
        std::fs::write(&cooked, b"ok").expect("write cooked file");
        std::fs::write(&outside, b"secret").expect("write outside file");

        // In-root valid cooked path succeeds.
        let resolved =
            resolve_safe_cooked_path(&root, ".tethys/cooked/a.ktx2").expect("valid cooked path");
        assert_eq!(resolved, std::fs::canonicalize(&cooked).unwrap());

        // Traversal, absolute path, and missing path are all rejected.
        assert!(resolve_safe_cooked_path(&root, "../outside.txt").is_none());
        assert!(resolve_safe_cooked_path(&root, "/etc/passwd").is_none());
        assert!(resolve_safe_cooked_path(&root, ".tethys/cooked/missing.ktx2").is_none());

        #[cfg(unix)]
        {
            let link = root.join(".tethys/cooked/escape.ktx2");
            std::os::unix::fs::symlink(&outside, &link).expect("create escaping symlink");
            assert!(
                resolve_safe_cooked_path(&root, ".tethys/cooked/escape.ktx2").is_none(),
                "symlink escaping project root must be rejected"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn shared_3d_asset_cache_bounds_materials_rigs_and_prunes_evicted_texture_materials() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use tethys_assets::{AssetKind, CookQuality, CookedAnimClip, CookedJoint, KTX2_IDENTIFIER};

        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };

        static NONCE: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let n = NONCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("tethys_world_extract_cache_{pid}_{n}"));
        let _ = std::fs::remove_dir_all(&root);
        let cooked_dir = root.join(".tethys/cooked");
        std::fs::create_dir_all(&cooked_dir).expect("create cooked dir");

        let make_ktx2 = |supercompression: u32, fill: u8| -> Vec<u8> {
            let mut ktx2 = vec![0_u8; 80 + 24 + 16];
            ktx2[..12].copy_from_slice(&KTX2_IDENTIFIER);
            ktx2[12..16].copy_from_slice(&43_u32.to_le_bytes()); // VK_FORMAT_R8G8B8A8_SRGB
            ktx2[16..20].copy_from_slice(&1_u32.to_le_bytes());
            ktx2[20..24].copy_from_slice(&2_u32.to_le_bytes());
            ktx2[24..28].copy_from_slice(&2_u32.to_le_bytes());
            ktx2[36..40].copy_from_slice(&1_u32.to_le_bytes());
            ktx2[40..44].copy_from_slice(&1_u32.to_le_bytes());
            ktx2[44..48].copy_from_slice(&supercompression.to_le_bytes());
            ktx2[80..88].copy_from_slice(&104_u64.to_le_bytes());
            ktx2[88..96].copy_from_slice(&16_u64.to_le_bytes());
            ktx2[96..104].copy_from_slice(&16_u64.to_le_bytes());
            ktx2[104..120].fill(fill);
            ktx2
        };

        let tex1_rel = ".tethys/cooked/t1.ktx2";
        let tex2_rel = ".tethys/cooked/t2.ktx2";
        let tex_zstd_rel = ".tethys/cooked/tz.ktx2";
        std::fs::write(
            root.join(tex1_rel),
            make_ktx2(KTX2_SUPERCOMPRESSION_NONE, 200),
        )
        .expect("write t1");
        std::fs::write(
            root.join(tex2_rel),
            make_ktx2(KTX2_SUPERCOMPRESSION_NONE, 100),
        )
        .expect("write t2");
        std::fs::write(
            root.join(tex_zstd_rel),
            make_ktx2(KTX2_SUPERCOMPRESSION_ZSTD, 50),
        )
        .expect("write tz");

        let make_tex_manifest = |id: &str, hash: &str, rel: &str| AssetManifest {
            asset_id: id.to_owned(),
            content_hash: hash.to_owned(),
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
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([("texture".to_owned(), rel.to_owned())]),
            warnings: Vec::new(),
        };

        let mut catalog = AssetCatalog::new(Some(root.clone()));
        catalog
            .upsert(make_tex_manifest(
                "textures/t1.png",
                "b3_1111111111111111111111111111111111111111111111111111111111111111",
                tex1_rel,
            ))
            .unwrap();
        catalog
            .upsert(make_tex_manifest(
                "textures/t2.png",
                "b3_2222222222222222222222222222222222222222222222222222222222222222",
                tex2_rel,
            ))
            .unwrap();
        catalog
            .upsert(make_tex_manifest(
                "textures/tz.png",
                "b3_3333333333333333333333333333333333333333333333333333333333333333",
                tex_zstd_rel,
            ))
            .unwrap();

        let mut reg = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut cache = Shared3DAssetCache::new(1, 2, 2, DEFAULT_MAX_CACHED_VRAM_BYTES);

        // 1. Zstd callback plumbing: `None` rejects Zstd KTX2; `Some(decoder)` decodes & uploads.
        let tz_manifest = catalog.get("textures/tz.png").unwrap();
        assert!(
            cache
                .try_load_cached_ktx2_artifact(
                    &dev,
                    &mut reg,
                    &catalog,
                    tz_manifest,
                    tex_zstd_rel,
                    "texture",
                    TextureColorSpace::Srgb,
                    WorldProfile::Full3D,
                    None,
                )
                .is_none(),
            "Zstd KTX2 must fail cleanly when no zstd_decoder callback is supplied"
        );
        fn fake_zstd_to_none(input: &[u8]) -> AssetResult<Vec<u8>> {
            let mut out = input.to_vec();
            out[44..48].copy_from_slice(&KTX2_SUPERCOMPRESSION_NONE.to_le_bytes());
            Ok(out)
        }
        let tz_loaded = cache
            .try_load_cached_ktx2_artifact(
                &dev,
                &mut reg,
                &catalog,
                tz_manifest,
                tex_zstd_rel,
                "texture",
                TextureColorSpace::Srgb,
                WorldProfile::Full3D,
                Some(fake_zstd_to_none),
            )
            .expect("Zstd KTX2 must succeed via caller-supplied callback");
        assert_eq!((tz_loaded.width, tz_loaded.height), (2, 2));

        // 2. Evicting a texture across frames MUST prune cached materials referencing it.
        cache.clear_frame_protections();
        let spec_t1 = resolve_material_binding_spec(
            &BTreeMap::from([("albedo".to_owned(), "textures/t1.png".to_owned())]),
            Some("toon"),
        );
        let mat_t1 = cache
            .resolve_entity_material(
                &dev,
                &mut reg,
                &catalog,
                &spec_t1,
                WorldProfile::Full3D,
                None,
            )
            .expect("register mat_t1");
        assert_eq!(cache.cached_texture_count(), 1);
        assert_eq!(cache.cached_material_count(), 1);
        assert!(reg.material(mat_t1).is_some());

        // Next frame: load t2 (max_textures = 1) -> evicts t1 AND prunes mat_t1 from cache & registry!
        cache.clear_frame_protections();
        let spec_t2 = resolve_material_binding_spec(
            &BTreeMap::from([("albedo".to_owned(), "textures/t2.png".to_owned())]),
            Some("pbr"),
        );
        let mat_t2 = cache
            .resolve_entity_material(
                &dev,
                &mut reg,
                &catalog,
                &spec_t2,
                WorldProfile::Full3D,
                None,
            )
            .expect("register mat_t2");
        assert_eq!(cache.cached_texture_count(), 1);
        assert_eq!(cache.cached_material_count(), 1);
        assert!(
            reg.material(mat_t1).is_none(),
            "stale material referencing evicted texture must be unloaded"
        );
        assert!(reg.material(mat_t2).is_some());

        // 3. Bounded material_cache LRU eviction (max_materials = 2).
        cache.clear_frame_protections();
        let spec_a = resolve_material_binding_spec(&BTreeMap::new(), Some("toon"));
        let mat_a = cache
            .register_or_get_material(&mut reg, &spec_a, None, None, None)
            .expect("mat_a");
        assert_eq!(cache.cached_material_count(), 2); // [mat_t2, mat_a]

        // Touch mat_t2 so mat_a becomes LRU; next frame adding mat_b must evict mat_a, keeping mat_t2.
        cache.clear_frame_protections();
        let mat_t2_hit = cache
            .resolve_entity_material(
                &dev,
                &mut reg,
                &catalog,
                &spec_t2,
                WorldProfile::Full3D,
                None,
            )
            .expect("touch mat_t2");
        assert_eq!(mat_t2_hit, mat_t2);
        assert_eq!(cache.cached_material_count(), 2);
        cache.clear_frame_protections();
        let spec_b = resolve_material_binding_spec(&BTreeMap::new(), Some("pbr"));
        let mat_b = cache
            .register_or_get_material(&mut reg, &spec_b, None, None, None)
            .expect("mat_b");
        assert_eq!(cache.cached_material_count(), 2);
        assert!(reg.material(mat_b).is_some());
        assert!(
            reg.material(mat_a).is_none(),
            "least-recently-used unprotected material mat_a must be evicted when exceeding max_materials"
        );
        assert!(
            reg.material(mat_t2).is_some(),
            "recently touched mat_t2 must remain resident in registry"
        );

        // 4. Bounded LRU rig_cache (max_rigs = 2).
        let make_rig_files = |tag: &str| -> (String, String) {
            let skel = CookedSkeleton {
                joints: vec![CookedJoint {
                    name: format!("root_{tag}"),
                    parent: None,
                    inverse_bind_matrix: [
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                        1.0,
                    ],
                    is_socket: false,
                }],
                sockets: Vec::new(),
                hierarchy_compact: format!("root_{tag}"),
            };
            let anim = CookedAnimSet {
                clips: vec![CookedAnimClip {
                    name: "idle".to_owned(),
                    duration_s: 0.5,
                    ticks_60hz: 30,
                    looping: true,
                    markers: Vec::new(),
                    channels: Vec::new(),
                }],
            };
            let s_rel = format!(".tethys/cooked/{tag}.tskel");
            let a_rel = format!(".tethys/cooked/{tag}.tanim");
            skel.write_to_file(&root.join(&s_rel)).unwrap();
            anim.write_to_file(&root.join(&a_rel)).unwrap();
            (s_rel, a_rel)
        };
        for (idx, tag) in ["r1", "r2", "r3"].iter().enumerate() {
            let (s_rel, a_rel) = make_rig_files(tag);
            let hash = format!(
                "b3_{}",
                char::from(b'a' + (idx as u8)).to_string().repeat(64)
            );
            catalog
                .upsert(AssetManifest {
                    asset_id: format!("meshes/{tag}.glb"),
                    content_hash: hash,
                    kind: AssetKind::MeshRigged,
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
                    audio: None,
                    cooked_artifacts: BTreeMap::from([
                        ("skeleton".to_owned(), s_rel),
                        ("animations".to_owned(), a_rel),
                    ]),
                    warnings: Vec::new(),
                })
                .unwrap();
        }

        let r1_first = cache
            .try_load_cached_rig(&catalog, "meshes/r1.glb")
            .expect("load r1");
        let _r2 = cache
            .try_load_cached_rig(&catalog, "meshes/r2.glb")
            .expect("load r2");
        assert_eq!(cache.cached_rig_count(), 2);
        // Touch r1 so r2 becomes LRU.
        let r1_hit = cache
            .try_load_cached_rig(&catalog, "meshes/r1.glb")
            .expect("hit r1");
        assert!(Arc::ptr_eq(&r1_first, &r1_hit));
        // Loading r3 evicts r2 (LRU) while retaining r1 and r3.
        let _r3 = cache
            .try_load_cached_rig(&catalog, "meshes/r3.glb")
            .expect("load r3");
        assert_eq!(cache.cached_rig_count(), 2);
        let r1_still = cache
            .try_load_cached_rig(&catalog, "meshes/r1.glb")
            .expect("r1 still cached");
        assert!(
            Arc::ptr_eq(&r1_first, &r1_still),
            "recently touched r1 must survive eviction of r2"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn populate_3d_world_aux_with_shaders_resolves_fallback_registration_and_clear() {
        use crate::pipeline::{
            GROUP0_FRAME_LIGHTING_WGSL, GROUP1_MATERIAL_WGSL, GROUP2_MESH_INSTANCE_WGSL,
            SHARED_ABI_WGSL, SharedPipelineLayouts,
        };
        use crate::shader::{
            CompiledShaderArtifact, ReflectedEntryPoint, ShaderPipelineProfile, ShaderReflection,
            ShaderStageKind,
        };

        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };

        let mut world = new_test_world();
        let e = world.spawn();
        let layouts = SharedPipelineLayouts::new(dev.device()).expect("layouts");
        let mut reg = GpuResourceRegistry::new(dev.device(), dev.queue());
        let mut cache = Shared3DAssetCache::default();
        let catalog = AssetCatalog::new(None);

        let slots = BTreeMap::new();
        let bindings = [Entity3DBindingInput {
            entity: e,
            mesh_asset_id: "meshes/hero.glb",
            materials: &slots,
            shading: Some("pbr"),
            fallback_clip_name: None,
        }];
        let entity_shaders = BTreeMap::from([(e, "shaders/water.slang".to_owned())]);

        // 1. Unresolved shader path -> resolves cleanly with custom_shader = None.
        let mut aux1 = PresentationAuxInputs::default();
        {
            let mut resolver = Shared3DAssetResolver::new(
                &mut cache,
                &mut reg,
                &dev,
                &catalog,
                WorldProfile::Full3D,
                None,
            );
            populate_3d_world_aux_with_shaders(
                &world,
                1,
                WorldCameraPolicy::Explicit(RenderCamera::default()),
                &bindings,
                Some(&entity_shaders),
                Some(&BTreeMap::new()),
                &mut resolver,
                &mut aux1,
            );
        }
        let mat_unresolved = *aux1.material_handles.get(&e).expect("unresolved material");
        assert_eq!(reg.material(mat_unresolved).unwrap().custom_shader, None);

        // 2. Register shader -> same entity now automatically binds Some(shader_handle) on a distinct cached material!
        let wgsl = format!(
            "{SHARED_ABI_WGSL}\n{GROUP0_FRAME_LIGHTING_WGSL}\n{GROUP1_MATERIAL_WGSL}\n{GROUP2_MESH_INSTANCE_WGSL}\n\
             struct V {{ @builtin(position) p: vec4<f32> }};\n\
             @vertex fn vs_forward_mesh(v: GpuVertexInput) -> V {{ return V(frame.view_proj * instance.model * vec4<f32>(v.pos, 1.0)); }}\n\
             @fragment fn fs_forward_opaque(in: V) -> @location(0) vec4<f32> {{ return material.albedo_color; }}"
        );
        let artifact = CompiledShaderArtifact {
            path: "shaders/water.slang".to_owned(),
            content_hash: blake3::hash(wgsl.as_bytes()).to_hex().to_string(),
            profile: ShaderPipelineProfile::ForwardMesh,
            spirv: Vec::new(),
            wgsl,
            reflection: ShaderReflection {
                entry_points: vec![
                    ReflectedEntryPoint {
                        name: "vs_forward_mesh".to_owned(),
                        stage: ShaderStageKind::Vertex,
                        workgroup_size: None,
                    },
                    ReflectedEntryPoint {
                        name: "fs_forward_opaque".to_owned(),
                        stage: ShaderStageKind::Fragment,
                        workgroup_size: None,
                    },
                ],
                bindings: Vec::new(),
                vertex_inputs: Vec::new(),
            },
        };
        let (shader_handle, _) = reg
            .stage_and_hot_reload_custom_shader(dev.device(), &layouts, &artifact)
            .expect("stage custom shader");
        let shader_paths_snapshot = reg.custom_shader_paths().clone();

        cache.clear_frame_protections();
        let mut aux2 = PresentationAuxInputs::default();
        {
            let mut resolver = Shared3DAssetResolver::new(
                &mut cache,
                &mut reg,
                &dev,
                &catalog,
                WorldProfile::Full3D,
                None,
            );
            populate_3d_world_aux_with_shaders(
                &world,
                2,
                WorldCameraPolicy::Explicit(RenderCamera::default()),
                &bindings,
                Some(&entity_shaders),
                Some(&shader_paths_snapshot),
                &mut resolver,
                &mut aux2,
            );
        }
        let mat_bound = *aux2.material_handles.get(&e).expect("bound material");
        assert_ne!(mat_bound, mat_unresolved);
        assert_eq!(
            reg.material(mat_bound).unwrap().custom_shader,
            Some(shader_handle)
        );

        // 3. Clearing the entity shader reverts cleanly to custom_shader = None without stale cache!
        cache.clear_frame_protections();
        let mut aux3 = PresentationAuxInputs::default();
        {
            let mut resolver = Shared3DAssetResolver::new(
                &mut cache,
                &mut reg,
                &dev,
                &catalog,
                WorldProfile::Full3D,
                None,
            );
            populate_3d_world_aux_with_shaders(
                &world,
                3,
                WorldCameraPolicy::Explicit(RenderCamera::default()),
                &bindings,
                None,
                Some(&shader_paths_snapshot),
                &mut resolver,
                &mut aux3,
            );
        }
        let mat_cleared = *aux3.material_handles.get(&e).expect("cleared material");
        assert_eq!(mat_cleared, mat_unresolved);
        assert_eq!(reg.material(mat_cleared).unwrap().custom_shader, None);
    }
}
