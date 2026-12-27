//! Lazy offscreen `wgpu` screenshot engine, reconstructed-world overlay & collider-proxy
//! derivation, content-addressed bounded GPU asset caching, and dynamic resolution
//! reconfiguration for MCP tool #16 (`argus.screenshot`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use base64::Engine as _;
use serde::Deserialize;
use tethys_argus::{
    ColliderShapeSummary, RecordedSceneSnapshot, SceneColliderSummary, SceneGeometrySummary,
};
use tethys_assets::{
    AssetCatalog, AssetManifest, CookedAtlas, CookedFlipbook, CookedMesh, CookedMeshSdf,
    TextureColorSpace, decode_ktx2_zstd_to_uncompressed, normalize_and_validate_asset_path,
};
use tethys_core::math::{Mat4, Quat, Vec2, Vec3, canonicalize_zero_f32};
use tethys_core::{Handle, StateHash, StateHasher};
use tethys_ecs::{EntityId, World};
use tethys_render::{
    AdapterPreference, AlphaMode, ArgusOverlayInput, ArgusOverlayKind, BillboardMode,
    CachedGpuTexture, CameraProjectionMode, ColliderOverlayCategory, ColliderOverlayItem,
    ColliderOverlayShape, CompiledShaderArtifact, DEFAULT_MAX_CACHED_MATERIALS, DebugView,
    DirectionalLight, Entity3DBindingInput, ForwardPlusPipeline, FrameCounters, Gi3dConfig,
    Gi3dMode, Gi3dProbeGrid, GpuResourceRegistry, MAX_NAVMESH_OVERLAY_SEGMENTS, MaterialTag,
    MeshTag, NavmeshOverlaySegment, OffscreenTarget, PresentationAuxInputs, PresentationExtractor,
    RenderCamera, RenderDevice, RenderDeviceConfig, RenderEnvironment, RenderMaterial,
    RenderProfile, ScreenshotFormat, SdfTag, SetOfMarkTable, SetOfMarkTarget, ShaderDiagnostic,
    ShaderPipelineProfile, ShaderTag, Shared3DAssetCache, Shared3DAssetResolver,
    SpriteCardInstance, TemporalUpscalerMode, TextureTag, VelocityOverlayItem, WorldCameraPolicy,
    blake3_rgba8_digest, build_collider_proxy_cooked_mesh, decompose_signed_trs, encode_rgba8,
    populate_3d_world_aux_with_shaders, resolve_active_camera_3d, resolve_safe_cooked_path,
    touch_lru,
};
use tethys_scene::{CameraProjection, CameraSpec, EntityAssetBindings};
use tethys_sim::{
    CharacterController2D, CharacterController3D, Collider, ColliderFlags, ColliderShapeKind,
    DeterministicMonospaceMetrics, FlipbookState, GlobalTransform3D, NavGrid2D, NavGrid2DConfig,
    NavMesh3D, NavMesh3DConfig, NavWorld, PhysicsPlane, RigidBody, Rotation2D, SimClock,
    StaticColliderSet2D, StaticColliderSet3D, StaticColliderSpec2D, StaticColliderSpec3D,
    Transform3D, UiTree, WorldProfile, decompose_quat_2d,
};

use crate::error::{McpError, McpResult};

/// Default offscreen screenshot width in physical pixels (`640`).
pub const DEFAULT_SCREENSHOT_WIDTH: u32 = 640;

/// Default offscreen screenshot height in physical pixels (`360`).
pub const DEFAULT_SCREENSHOT_HEIGHT: u32 = 360;

/// Maximum allowed screenshot width or height in physical pixels (`2048`).
pub const MAX_SCREENSHOT_DIMENSION: u32 = 2048;

/// Maximum number of content-addressed GPU meshes retained in [`OffscreenScreenshotEngine`].
pub const MAX_CACHED_GPU_MESHES: usize = 128;

/// Maximum number of content-addressed GPU textures retained in [`OffscreenScreenshotEngine`].
pub const MAX_CACHED_GPU_TEXTURES: usize = 128;

/// Maximum number of content-addressed GPU mesh SDFs retained in [`OffscreenScreenshotEngine`].
pub const MAX_CACHED_GPU_SDFS: usize = 128;

/// Maximum estimated uploaded GPU asset VRAM retained before FIFO/LRU eviction (`128 MiB`).
pub const MAX_CACHED_VRAM_BYTES: u64 = 128 * 1024 * 1024;

/// Canonical offscreen target pixel format used by [`OffscreenScreenshotEngine`].
const SCREENSHOT_TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Default fallback half-extent (in meters) used for Set-of-Mark anchor AABBs on entities that
/// have neither a bound visual asset nor a collider.
const DEFAULT_ANCHOR_HALF_EXTENT_M: f32 = 0.25;

/// Minimum non-zero linear speed (m/s) required to emit a [`VelocityOverlayItem`].
const MIN_VELOCITY_OVERLAY_LEN: f32 = 1e-4;

/// Optional per-call camera override fields accepted by `argus.screenshot`.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScreenshotCameraOverride {
    /// Optional projection override (`"perspective"` or `"orthographic"`).
    #[serde(default)]
    pub projection: Option<CameraProjection>,
    /// Optional world-space eye position `[x, y, z]` in meters.
    #[serde(default)]
    pub pos: Option<[f32; 3]>,
    /// Optional world-space look-at target `[x, y, z]` in meters.
    #[serde(default)]
    pub target: Option<[f32; 3]>,
    /// Optional world-space reference up vector `[x, y, z]`.
    #[serde(default)]
    pub up: Option<[f32; 3]>,
    /// Optional vertical field of view in degrees for perspective projection (`(0, 180)`).
    #[serde(default)]
    pub fov_deg: Option<f32>,
    /// Optional vertical orthographic frustum height in meters (`> 0`).
    #[serde(default)]
    pub ortho_height: Option<f32>,
    /// Optional near clip plane distance in meters (`> 0`).
    #[serde(default)]
    pub near: Option<f32>,
    /// Optional far clip plane distance in meters (`> near`).
    #[serde(default)]
    pub far: Option<f32>,
}

impl ScreenshotCameraOverride {
    /// Performs fast stateless finiteness and numeric-range validation prior to locking any
    /// simulation session or initializing any GPU device.
    pub fn validate_raw(&self) -> McpResult<()> {
        if let Some(pos) = self.pos
            && !pos.iter().all(|v| v.is_finite())
        {
            return Err(McpError::InvalidParams {
                reason: "camera.pos values must all be finite".to_owned(),
            });
        }
        if let Some(target) = self.target
            && !target.iter().all(|v| v.is_finite())
        {
            return Err(McpError::InvalidParams {
                reason: "camera.target values must all be finite".to_owned(),
            });
        }
        if let Some(up) = self.up {
            if !up.iter().all(|v| v.is_finite()) {
                return Err(McpError::InvalidParams {
                    reason: "camera.up values must all be finite".to_owned(),
                });
            }
            let len_sq = up[0] * up[0] + up[1] * up[1] + up[2] * up[2];
            if !len_sq.is_finite() || len_sq <= 1e-12 {
                return Err(McpError::InvalidParams {
                    reason: "camera.up vector must be non-zero".to_owned(),
                });
            }
        }
        if let Some(fov) = self.fov_deg
            && (!fov.is_finite() || fov <= 0.0 || fov >= 180.0)
        {
            return Err(McpError::InvalidParams {
                reason: format!("camera.fov_deg ({fov}) must be finite and within (0.0, 180.0)"),
            });
        }
        if let Some(ortho) = self.ortho_height
            && (!ortho.is_finite() || ortho <= 0.0)
        {
            return Err(McpError::InvalidParams {
                reason: format!("camera.ortho_height ({ortho}) must be finite and > 0.0"),
            });
        }
        if let Some(near) = self.near
            && (!near.is_finite() || near <= 0.0)
        {
            return Err(McpError::InvalidParams {
                reason: format!("camera.near ({near}) must be finite and > 0.0"),
            });
        }
        if let Some(far) = self.far
            && (!far.is_finite() || far <= 0.0)
        {
            return Err(McpError::InvalidParams {
                reason: format!("camera.far ({far}) must be finite and > 0.0"),
            });
        }
        if let (Some(near), Some(far)) = (self.near, self.far)
            && far <= near
        {
            return Err(McpError::InvalidParams {
                reason: format!("camera.far ({far}) must be strictly greater than near ({near})"),
            });
        }
        Ok(())
    }
}

/// Merges an optional per-call [`ScreenshotCameraOverride`] onto the recorded play-time
/// [`CameraSpec`], converts it to a [`RenderCamera`], and validates both camera geometry and
/// projection matrices prior to any GPU initialization.
pub fn build_and_validate_render_camera(
    base: &CameraSpec,
    override_cam: Option<&ScreenshotCameraOverride>,
    resolution: [u32; 2],
    world_profile: WorldProfile,
) -> McpResult<RenderCamera> {
    let mut spec = base.clone();
    if let Some(ov) = override_cam {
        if let Some(proj) = ov.projection {
            spec.projection = proj;
        }
        if let Some(pos) = ov.pos {
            spec.pos = pos;
        }
        if let Some(target) = ov.target {
            spec.target = target;
        }
        if let Some(up) = ov.up {
            spec.up = up;
        }
        if let Some(fov_deg) = ov.fov_deg {
            spec.fov_deg = Some(fov_deg);
        }
        if let Some(ortho_height) = ov.ortho_height {
            spec.ortho_height = Some(ortho_height);
        }
        if let Some(near) = ov.near {
            spec.near = near;
        }
        if let Some(far) = ov.far {
            spec.far = far;
        }
    }
    spec.canonicalize();
    spec.validate("/camera")
        .map_err(|err| McpError::InvalidParams {
            reason: format!("invalid screenshot camera: {}", err.message),
        })?;

    let projection = match spec.projection {
        CameraProjection::Perspective => {
            let fov_deg = spec.fov_deg.unwrap_or(60.0);
            if !fov_deg.is_finite() || fov_deg <= 0.0 || fov_deg >= 180.0 {
                return Err(McpError::InvalidParams {
                    reason: format!(
                        "invalid perspective camera fov_deg ({fov_deg}); must be in (0.0, 180.0)"
                    ),
                });
            }
            CameraProjectionMode::Perspective {
                fov_y_rad: fov_deg.to_radians(),
            }
        }
        CameraProjection::Orthographic => {
            let ortho_height = spec.ortho_height.unwrap_or(10.0);
            if !ortho_height.is_finite() || ortho_height <= 0.0 {
                return Err(McpError::InvalidParams {
                    reason: format!(
                        "invalid orthographic camera ortho_height ({ortho_height}); must be > 0.0"
                    ),
                });
            }
            let pixels_per_unit = (resolution[1] as f32) / ortho_height;
            CameraProjectionMode::Orthographic {
                ortho_height,
                pixels_per_unit,
                pixel_snap: world_profile == WorldProfile::Pure2D,
            }
        }
    };

    let render_camera = RenderCamera {
        position: spec.pos,
        target: spec.target,
        up: spec.up,
        near: spec.near,
        far: spec.far,
        projection,
    }
    .canonicalized();

    // Validate orthonormal view basis, near/far ordering, and projection matrix construction
    // strictly BEFORE lazily initializing the offscreen GPU device.
    render_camera
        .validate()
        .and_then(|()| render_camera.compute_camera_matrices(resolution, world_profile))
        .map_err(|err| McpError::InvalidParams {
            reason: format!("invalid screenshot camera: {err}"),
        })?;

    Ok(render_camera)
}

/// Resolves and validates the screenshot [`RenderCamera`] for a reconstructed ECS `world`:
///
/// 1. When `camera_override` is `Some(_)`, layers the override on top of the active ECS
///    [`tethys_sim::Camera3D`] (when present and valid) or `scene_cam` with highest precedence.
/// 2. Otherwise, when [`resolve_active_camera_3d`] finds a valid active [`tethys_sim::Camera3D`]
///    in `world`, validates and returns its collinearity-guarded [`RenderCamera`].
/// 3. Otherwise, falls back to [`build_and_validate_render_camera`] over `scene_cam`.
pub fn build_and_validate_render_camera_for_world(
    world: &World,
    scene_cam: &CameraSpec,
    camera_override: Option<&ScreenshotCameraOverride>,
    resolution: [u32; 2],
    world_profile: WorldProfile,
) -> McpResult<RenderCamera> {
    let resolved_world_cam = resolve_active_camera_3d(world);

    if let Some(ov) = camera_override {
        let base_spec = if let Some(resolved) = resolved_world_cam {
            let fov_deg = match resolved.render_camera.projection {
                CameraProjectionMode::Perspective { fov_y_rad } => Some(fov_y_rad.to_degrees()),
                CameraProjectionMode::Orthographic { .. } => None,
            };
            CameraSpec {
                projection: CameraProjection::Perspective,
                pos: resolved.eye,
                target: resolved.target,
                up: resolved.up,
                fov_deg,
                ortho_height: None,
                near: resolved.render_camera.near,
                far: resolved.render_camera.far,
            }
        } else {
            scene_cam.clone()
        };
        return build_and_validate_render_camera(&base_spec, Some(ov), resolution, world_profile);
    }

    if let Some(resolved) = resolved_world_cam {
        resolved
            .render_camera
            .validate()
            .and_then(|()| {
                resolved
                    .render_camera
                    .compute_camera_matrices(resolution, world_profile)
            })
            .map_err(|err| McpError::InvalidParams {
                reason: format!("invalid screenshot camera: {err}"),
            })?;
        return Ok(resolved.render_camera);
    }

    build_and_validate_render_camera(scene_cam, None, resolution, world_profile)
}

/// Deterministic prefix frame strictly prior to [`ScreenshotRequestData::tick`] used to
/// establish previous-frame transforms/flipbook state (`MotionVectors`/`ReactiveMask`) or
/// warm up GPU temporal history ping-pong (`MitTsr`).
pub struct TemporalScreenshotPrefixFrame {
    /// Reconstructed simulation tick (strictly `< ScreenshotRequestData::tick`, ordered ascending).
    pub tick: u64,
    /// Reconstructed ECS [`World`] at [`Self::tick`].
    pub world: World,
    /// Validated [`RenderCamera`] resolved for [`Self::world`] at [`Self::tick`].
    pub camera: RenderCamera,
}

/// Self-contained reconstructed world + play-time snapshot input handed to
/// [`OffscreenScreenshotEngine::capture_screenshot`] strictly after releasing any `SimSession`
/// lock.
pub struct ScreenshotRequestData {
    /// Reconstructed simulation tick.
    pub tick: u64,
    /// Canonical scene directory recorded on the [`tethys_argus::RecordedRun`].
    pub scene: String,
    /// Reconstructed ECS [`World`] at [`Self::tick`].
    pub world: World,
    /// Immutable play-time presentation metadata snapshot from [`tethys_argus::RecordedRun`].
    pub scene_snapshot: RecordedSceneSnapshot,
    /// Frame-0 scene geometry summary (consulted ONLY for cooked `.tcol` static colliders without
    /// ECS `Collider` rows; never live `SimSession` state).
    pub geometry: SceneGeometrySummary,
    /// Immutable published [`AssetCatalog`] snapshot for content-addressed cooked asset lookup.
    pub catalog: Arc<AssetCatalog>,
    /// Validated [`RenderCamera`] merged from play-time scene camera + optional call override.
    pub camera: RenderCamera,
    /// Requested output width in physical pixels (`1..=2048`).
    pub width: u32,
    /// Requested output height in physical pixels (`1..=2048`).
    pub height: u32,
    /// Enabled diagnostic overlay layers.
    pub overlays: BTreeSet<ArgusOverlayKind>,
    /// Active visual inspection render mode (`Final`, `Albedo`, `Normals`, `Depth`,
    /// `MotionVectors`, `ReactiveMask`).
    pub debug_view: DebugView,
    /// Encoded output image format (`Png` or `Webp`).
    pub format: ScreenshotFormat,
    /// Ordered ascending prefix frames strictly prior to [`Self::tick`] for temporal extraction
    /// (`MotionVectors`/`ReactiveMask`) or bounded `MitTsr` GPU history warmup.
    pub temporal_prefix: Vec<TemporalScreenshotPrefixFrame>,
    /// Active temporal upscaler mode (`Passthrough` or `MitTsr`).
    pub upscaler_mode: TemporalUpscalerMode,
    /// Optional immutable navigation world active during the recorded run.
    pub nav_world: Option<NavWorld>,
    /// Optional recorded world-space bot trajectory polyline (`PlayScenario::NavBot`).
    pub bot_path: Vec<[f32; 3]>,
}

/// Completed offscreen screenshot capture returned by [`OffscreenScreenshotEngine`].
#[derive(Clone, Debug)]
pub struct ScreenshotCapture {
    /// Captured image width in pixels.
    pub width: u32,
    /// Captured image height in pixels.
    pub height: u32,
    /// Encoded output format (`Png` or `Webp`).
    pub format: ScreenshotFormat,
    /// Encoded PNG or WebP byte stream.
    pub encoded_bytes: Vec<u8>,
    /// Deterministic 64-character lowercase hex BLAKE3 digest of [`Self::encoded_bytes`].
    pub image_blake3: String,
    /// Standard base64 encoding of [`Self::encoded_bytes`].
    pub base64_data: String,
    /// Active `wgpu` adapter name.
    pub adapter_name: String,
    /// Active `wgpu` graphics backend identifier.
    pub adapter_backend: String,
    /// Whether the active adapter is a software/CPU rasterizer (e.g. Vulkan Lavapipe).
    pub adapter_is_software: bool,
    /// Post-cull Set-of-Mark legend and bounding-box table.
    pub set_of_mark: SetOfMarkTable,
    /// Deterministic architectural render-graph frame counters.
    pub frame_counters: FrameCounters,
}

pub use tethys_render::ResolvedSpriteUv;

/// Validates that every tag in `flipbook.tags` hashes to a non-zero, strictly distinct 32-bit
/// [`tethys_sim::flipbook_clip_id`] identifier.
pub fn validate_flipbook_clip_hashes(flipbook: &CookedFlipbook) -> McpResult<()> {
    tethys_render::validate_flipbook_clip_hashes(flipbook).map_err(|err| McpError::InvalidParams {
        reason: err.to_string(),
    })
}

/// Pure, phase-anchored flipbook frame resolver matching `tethys-player`'s deterministic selection
/// logic bit-for-bit.
pub fn select_flipbook_frame(
    flipbook: &CookedFlipbook,
    atlas: &CookedAtlas,
    flipbook_state: Option<FlipbookState>,
    anim_clip: Option<&str>,
    tick: u64,
) -> McpResult<Option<ResolvedSpriteUv>> {
    tethys_render::select_flipbook_frame(flipbook, atlas, flipbook_state, anim_clip, tick).map_err(
        |err| McpError::InvalidParams {
            reason: err.to_string(),
        },
    )
}

/// Deterministically resolves the active sprite/flipbook UV rectangle and frame dimensions for
/// `entity` from a read-only [`World`] snapshot at the world's current [`SimClock`] tick.
pub fn resolve_flipbook_uv_for_entity(
    world: &World,
    entity: EntityId,
    catalog: &AssetCatalog,
    bindings: &EntityAssetBindings,
) -> McpResult<Option<ResolvedSpriteUv>> {
    let tick = world.resource::<SimClock>().ok().map_or(0, |c| c.tick());
    resolve_flipbook_uv_for_entity_at_tick(world, entity, catalog, bindings, tick)
}

/// Deterministically resolves the active sprite/flipbook UV rectangle and frame dimensions for
/// `entity` from a read-only [`World`] snapshot at an explicit simulation `tick`.
pub fn resolve_flipbook_uv_for_entity_at_tick(
    world: &World,
    entity: EntityId,
    catalog: &AssetCatalog,
    bindings: &EntityAssetBindings,
    tick: u64,
) -> McpResult<Option<ResolvedSpriteUv>> {
    let Some(asset_id) = bindings.flipbook.as_deref().or(bindings.sprite.as_deref()) else {
        return Ok(None);
    };
    let Some(manifest) = catalog.get(asset_id) else {
        return Ok(None);
    };
    let Some(root) = catalog.project_root() else {
        return Ok(None);
    };

    if let Some(fb_rel) = manifest.cooked_artifacts.get("flipbook") {
        let norm_fb = normalize_and_validate_asset_path(fb_rel)?;
        let fb_path =
            resolve_safe_cooked_path(root, &norm_fb).ok_or_else(|| McpError::InvalidParams {
                reason: format!(
                    "cooked flipbook artifact path '{norm_fb}' could not be safely resolved inside project root"
                ),
            })?;
        let flipbook = CookedFlipbook::read_from_file(&fb_path)?;
        validate_flipbook_clip_hashes(&flipbook)?;

        let atlas_rel = manifest
            .cooked_artifacts
            .get("atlas")
            .map(String::as_str)
            .unwrap_or(flipbook.atlas_ref.as_str());
        let norm_atlas = normalize_and_validate_asset_path(atlas_rel)?;
        let atlas_path =
            resolve_safe_cooked_path(root, &norm_atlas).ok_or_else(|| McpError::InvalidParams {
                reason: format!(
                    "cooked atlas artifact path '{norm_atlas}' could not be safely resolved inside project root"
                ),
            })?;
        let atlas = CookedAtlas::read_from_file(&atlas_path)?;
        let flipbook_state = world
            .get::<FlipbookState>(entity)
            .map_err(map_ecs_err)?
            .copied();

        return select_flipbook_frame(
            &flipbook,
            &atlas,
            flipbook_state,
            bindings.anim_clip.as_deref(),
            tick,
        );
    }

    if let Some(atlas_rel) = manifest.cooked_artifacts.get("atlas") {
        let norm_atlas = normalize_and_validate_asset_path(atlas_rel)?;
        let atlas_path =
            resolve_safe_cooked_path(root, &norm_atlas).ok_or_else(|| McpError::InvalidParams {
                reason: format!(
                    "cooked atlas artifact path '{norm_atlas}' could not be safely resolved inside project root"
                ),
            })?;
        let atlas = CookedAtlas::read_from_file(&atlas_path)?;
        return Ok(atlas.sprites.first().map(|frame0| ResolvedSpriteUv {
            uv_rect: [
                frame0.uv_min[0],
                frame0.uv_min[1],
                frame0.uv_max[0],
                frame0.uv_max[1],
            ],
            frame_width: frame0.w,
            frame_height: frame0.h,
            sprite_index: 0,
        }));
    }

    Ok(None)
}

#[derive(Copy, Clone, Debug)]
struct CachedGpuMesh {
    handle: Handle<MeshTag>,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

#[derive(Copy, Clone, Debug)]
struct BoundSpriteResources {
    albedo: CachedGpuTexture,
    normal_handle: Handle<TextureTag>,
    emissive_handle: Handle<TextureTag>,
    uv_rect: [f32; 4],
    frame_width: u32,
    frame_height: u32,
}

#[derive(Clone, Debug)]
struct CachedNavmeshEdges {
    topology_hash: StateHash,
    static_edges: Vec<NavmeshOverlaySegment>,
}

/// Lazily initialized offscreen `wgpu` rendering engine owned by [`crate::SessionPool`].
///
/// Maintains a persistent `RenderDevice`, `ForwardPlusPipeline`, bounded content-addressed
/// `GpuResourceRegistry` asset caches, and dynamically resizable `OffscreenTarget`.
#[derive(Debug)]
pub struct OffscreenScreenshotEngine {
    device: RenderDevice,
    pipeline: ForwardPlusPipeline,
    registry: GpuResourceRegistry,
    target: OffscreenTarget,

    mat_default: Handle<MaterialTag>,
    mat_proxy_static: Handle<MaterialTag>,
    mat_proxy_dynamic: Handle<MaterialTag>,
    mat_proxy_trigger: Handle<MaterialTag>,

    mesh_cache: BTreeMap<String, CachedGpuMesh>,
    mesh_lru: VecDeque<String>,
    mesh_asset_active_key: BTreeMap<String, String>,
    asset_cache: Shared3DAssetCache,
    atlas_cache: BTreeMap<String, CookedAtlas>,
    flipbook_cache: BTreeMap<String, CookedFlipbook>,
    navmesh_edge_cache: Option<CachedNavmeshEdges>,
    navmesh_cache_rebuilds: u64,
}

struct PreparedWorldAux {
    aux: PresentationAuxInputs,
    proxy_local_offsets: BTreeMap<EntityId, [f32; 3]>,
    overlay_input: Option<ArgusOverlayInput>,
}

impl OffscreenScreenshotEngine {
    /// Initializes an offscreen `wgpu` device (hardware GPU or automatic Lavapipe software
    /// fallback), unified Clustered Forward+ pipeline, built-in proxy materials, and initial
    /// `width x height` [`OffscreenTarget`].
    pub fn new(width: u32, height: u32) -> McpResult<Self> {
        Self::new_with_preference(width, height, AdapterPreference::Auto)
    }

    /// Initializes an offscreen `wgpu` device honoring an explicit [`AdapterPreference`] (e.g.
    /// [`AdapterPreference::SoftwareFallback`] for Lavapipe-only headless CLI verification).
    pub fn new_with_preference(
        width: u32,
        height: u32,
        preference: AdapterPreference,
    ) -> McpResult<Self> {
        let device =
            RenderDevice::new_offscreen(RenderDeviceConfig::default().with_preference(preference))?;
        let mut pipeline = ForwardPlusPipeline::new(&device, SCREENSHOT_TARGET_FORMAT)?;
        pipeline.set_gi3d_config(Gi3dConfig {
            temporal_hysteresis: 1.0,
            ..Gi3dConfig::default()
        })?;
        let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

        let mat_default = registry.register_material(RenderMaterial {
            albedo_color: [0.76, 0.79, 0.84, 1.0],
            metallic: 0.05,
            roughness: 0.62,
            ..RenderMaterial::default()
        })?;
        let mat_proxy_static = registry.register_material(RenderMaterial {
            albedo_color: [0.46, 0.54, 0.49, 1.0],
            metallic: 0.0,
            roughness: 0.82,
            ..RenderMaterial::default()
        })?;
        let mat_proxy_dynamic = registry.register_material(RenderMaterial {
            albedo_color: [0.36, 0.65, 0.79, 1.0],
            metallic: 0.08,
            roughness: 0.48,
            ..RenderMaterial::default()
        })?;
        let mat_proxy_trigger = registry.register_material(RenderMaterial {
            albedo_color: [0.85, 0.70, 0.24, 0.45],
            metallic: 0.0,
            roughness: 0.40,
            alpha_mode: AlphaMode::Blend,
            cast_shadows: false,
            receive_shadows: false,
            double_sided: true,
            ..RenderMaterial::default()
        })?;

        let target = OffscreenTarget::new(&device, width, height, SCREENSHOT_TARGET_FORMAT)?;

        Ok(Self {
            device,
            pipeline,
            registry,
            target,
            mat_default,
            mat_proxy_static,
            mat_proxy_dynamic,
            mat_proxy_trigger,
            mesh_cache: BTreeMap::new(),
            mesh_lru: VecDeque::new(),
            mesh_asset_active_key: BTreeMap::new(),
            asset_cache: Shared3DAssetCache::new(
                MAX_CACHED_GPU_TEXTURES,
                DEFAULT_MAX_CACHED_MATERIALS,
                MAX_CACHED_GPU_MESHES,
                MAX_CACHED_VRAM_BYTES,
            ),
            atlas_cache: BTreeMap::new(),
            flipbook_cache: BTreeMap::new(),
            navmesh_edge_cache: None,
            navmesh_cache_rebuilds: 0,
        })
    }

    /// Returns the number of times static navmesh overlay wireframe edges were rebuilt in this
    /// engine (useful for verifying cross-capture static edge cache reuse).
    #[must_use]
    pub const fn navmesh_cache_rebuilds(&self) -> u64 {
        self.navmesh_cache_rebuilds
    }

    /// Reconfigures the internal [`OffscreenTarget`] and evicts pooled transient render-graph
    /// targets whenever `(width, height)` differs from the currently allocated target dimensions.
    pub fn ensure_resolution(&mut self, width: u32, height: u32) -> McpResult<()> {
        if self.target.width() != width || self.target.height() != height {
            self.target =
                OffscreenTarget::new(&self.device, width, height, SCREENSHOT_TARGET_FORMAT)?;
            self.pipeline.on_surface_resize();
        }
        Ok(())
    }

    /// Returns the number of cached custom shader render pipelines currently retained by the
    /// underlying [`ForwardPlusPipeline`].
    #[inline]
    pub fn custom_pipeline_cache_len(&self) -> usize {
        self.pipeline.custom_pipeline_cache_len()
    }

    /// Returns the active GPU hot-reload generation counter (`>= 1`) for a registered custom
    /// shader path, if present.
    #[inline]
    pub fn custom_shader_generation(&self, path: &str) -> Option<u32> {
        self.registry.custom_shader_generation(path)
    }

    /// Transactionally validates and stages a precompiled [`CompiledShaderArtifact`] inside a
    /// `wgpu::ErrorFilter::Validation` error scope, swapping the active custom pipeline in-place
    /// (`O(1)`) only on zero validation errors.
    ///
    /// On failure, returns a structured [`McpError::ShaderCompile`] while leaving both
    /// `GpuResourceRegistry` and the active GPU render pipeline 100% untouched.
    pub fn stage_and_hot_reload_custom_shader(
        &mut self,
        artifact: &CompiledShaderArtifact,
    ) -> McpResult<(Handle<ShaderTag>, u32)> {
        self.pipeline
            .stage_and_hot_reload_custom_shader(&self.device, &mut self.registry, artifact)
            .map_err(|err| {
                let code = err.error_code().as_str().to_owned();
                let msg = err.to_string();
                McpError::from_shader_diagnostics(
                    artifact.path.clone(),
                    vec![ShaderDiagnostic::error(
                        code,
                        artifact.path.clone(),
                        None,
                        msg,
                        Some(
                            "Ensure the compiled WGSL shader satisfies WebGPU Core and SharedPipelineLayouts validation."
                                .to_owned(),
                        ),
                    )],
                )
            })
    }

    /// Synchronizes a session's committed `ForwardMesh` [`CompiledShaderArtifact`] overlay into
    /// this engine's GPU registry and pipeline cache, returning a session-scoped map of
    /// `canonical_path -> Handle<ShaderTag>`.
    ///
    /// Shaders whose active `content_hash` already matches the registered GPU artifact are reused
    /// with zero GPU work. Shaders omitted from `compiled_shaders` are excluded from the returned
    /// map so concurrent sessions remain strictly isolated.
    pub fn sync_session_shaders(
        &mut self,
        compiled_shaders: &BTreeMap<String, Arc<CompiledShaderArtifact>>,
    ) -> McpResult<BTreeMap<String, Handle<ShaderTag>>> {
        let mut handles = BTreeMap::new();
        for (path, artifact) in compiled_shaders {
            if artifact.profile != ShaderPipelineProfile::ForwardMesh {
                continue;
            }
            if let Some(existing_handle) = self.registry.custom_shader_handle(path)
                && self
                    .registry
                    .custom_shader(existing_handle)
                    .is_some_and(|reg| reg.content_hash == artifact.content_hash)
            {
                handles.insert(path.clone(), existing_handle);
                continue;
            }
            let (handle, _gen) = self.stage_and_hot_reload_custom_shader(artifact)?;
            handles.insert(path.clone(), handle);
        }
        Ok(handles)
    }

    /// Returns the number of cached content-addressed GPU mesh SDFs currently retained in the
    /// offscreen engine.
    #[inline]
    pub fn cached_sdf_count(&self) -> usize {
        self.asset_cache.cached_sdf_count()
    }

    /// Returns the active [`Handle<SdfTag>`] currently uploaded for `asset_id`, if any.
    #[inline]
    pub fn cached_sdf_handle(&self, asset_id: &str) -> Option<Handle<SdfTag>> {
        self.asset_cache.cached_sdf_handle(asset_id)
    }

    /// Returns the estimated GPU VRAM bytes currently occupied by uploaded mesh, texture, and SDF
    /// resources in [`GpuResourceRegistry`].
    #[inline]
    pub fn uploaded_vram_bytes(&self) -> u64 {
        self.registry.uploaded_vram_bytes()
    }

    /// Returns the most recently placed [`Gi3dProbeGrid`] from the underlying
    /// [`ForwardPlusPipeline`], if GI3D executed.
    #[inline]
    pub fn gi3d_probe_grid(&self) -> Option<&Gi3dProbeGrid> {
        self.pipeline.gi3d_probe_grid()
    }

    /// Unloads the cached GPU mesh SDF for `asset_id` via
    /// [`GpuResourceRegistry::unload_mesh_sdf`], reclaiming its global SDF slab VRAM immediately.
    pub fn unload_mesh_sdf_for_asset(&mut self, asset_id: &str) -> bool {
        self.asset_cache
            .unload_mesh_sdf_for_asset(&mut self.registry, asset_id)
    }

    /// Unloads all cached GPU mesh SDFs whose `asset_id` is absent from `active_asset_ids`,
    /// returning the number of reclaimed SDF handles.
    pub fn unload_scene_sdfs(&mut self, active_asset_ids: &BTreeSet<String>) -> usize {
        self.asset_cache
            .unload_scene_sdfs(&mut self.registry, active_asset_ids)
    }

    /// Unloads every cached GPU mesh SDF in this offscreen engine, reclaiming all SDF slab VRAM
    /// back to baseline.
    pub fn clear_sdf_cache(&mut self) -> usize {
        self.asset_cache.clear_sdfs(&mut self.registry)
    }

    /// Applies an asynchronous [`CookedMeshSdf`] completion only if `asset_id` is still active in
    /// `active_scene_assets`, present in `catalog` with matching `expected_content_hash`, and
    /// advertises a `"sdf"` cooked artifact. Stale completions for evicted, unloaded, or superseded
    /// assets are cleanly ignored (`Ok(None)`).
    pub fn apply_async_sdf_completion(
        &mut self,
        catalog: &AssetCatalog,
        asset_id: &str,
        expected_content_hash: &str,
        active_scene_assets: &BTreeSet<String>,
        sdf: &CookedMeshSdf,
    ) -> McpResult<Option<Handle<SdfTag>>> {
        Ok(self.asset_cache.apply_async_sdf_completion(
            &self.device,
            &mut self.registry,
            catalog,
            asset_id,
            expected_content_hash,
            active_scene_assets,
            sdf,
            self.pipeline.gi3d_config().mode,
        )?)
    }

    /// Renders a single frame from reconstructed ECS state + play-time presentation metadata and
    /// encodes the resulting RGBA8 pixels into PNG or lossless WebP.
    pub fn capture_screenshot(
        &mut self,
        req: &ScreenshotRequestData,
    ) -> McpResult<ScreenshotCapture> {
        let registered = self.registry.custom_shader_paths().clone();
        self.capture_screenshot_inner(req, &registered, None)
    }

    /// Synchronizes `compiled_shaders` for the calling session and renders a single frame from
    /// reconstructed ECS state + play-time presentation metadata.
    pub fn capture_screenshot_with_shaders(
        &mut self,
        req: &ScreenshotRequestData,
        compiled_shaders: &BTreeMap<String, Arc<CompiledShaderArtifact>>,
    ) -> McpResult<ScreenshotCapture> {
        let session_handles = self.sync_session_shaders(compiled_shaders)?;
        self.capture_screenshot_inner(req, &session_handles, None)
    }

    /// Synchronizes `compiled_shaders` for the calling session, optionally injects a prebuilt
    /// [`StaticColliderSet3D`] for GI3D probe placement, and renders a single frame from
    /// reconstructed ECS state + play-time presentation metadata.
    pub fn capture_screenshot_with_shaders_and_colliders(
        &mut self,
        req: &ScreenshotRequestData,
        compiled_shaders: &BTreeMap<String, Arc<CompiledShaderArtifact>>,
        static_colliders_3d: Option<Arc<StaticColliderSet3D>>,
    ) -> McpResult<ScreenshotCapture> {
        let session_handles = self.sync_session_shaders(compiled_shaders)?;
        self.capture_screenshot_inner(req, &session_handles, static_colliders_3d)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_world_aux(
        &mut self,
        req: &ScreenshotRequestData,
        world: &World,
        tick: u64,
        camera: RenderCamera,
        world_profile: WorldProfile,
        physics_plane: PhysicsPlane,
        directional_light: Option<DirectionalLight>,
        shader_handles: &BTreeMap<String, Handle<ShaderTag>>,
        explicit_static_colliders_3d: Option<&Arc<StaticColliderSet3D>>,
        collect_overlays: bool,
    ) -> McpResult<PreparedWorldAux> {
        let env_spec = &req.scene_snapshot.environment;
        let mut aux = PresentationAuxInputs {
            camera,
            environment: RenderEnvironment {
                ambient_color: env_spec.ambient_color,
                ambient_intensity: env_spec.ambient_intensity,
                clear_color: env_spec.clear_color,
            },
            directional_light,
            render_profile: self.device.profile(),
            debug_view: req.debug_view,
            static_colliders_3d: explicit_static_colliders_3d.cloned(),
            ..PresentationAuxInputs::default()
        };

        let mut protected_meshes = BTreeSet::new();
        self.asset_cache.clear_frame_protections();
        let gi3d_mode = self.pipeline.gi3d_config().mode;
        let sdf_gi_enabled = world_profile == WorldProfile::Full3D
            && aux.render_profile != RenderProfile::WebLite
            && gi3d_mode != Gi3dMode::Disabled;
        if !sdf_gi_enabled && self.asset_cache.cached_sdf_count() > 0 {
            let _ = self.clear_sdf_cache();
        }
        let mut collider_items: Vec<ColliderOverlayItem> = Vec::new();
        let mut velocity_items: Vec<VelocityOverlayItem> = Vec::new();
        let mut som_targets: Vec<SetOfMarkTarget> = Vec::new();
        let mut proxy_local_offsets: BTreeMap<EntityId, [f32; 3]> = BTreeMap::new();
        let mut ecs_collider_entities: BTreeSet<EntityId> = BTreeSet::new();
        let mut ecs_collider_names: BTreeSet<String> = BTreeSet::new();
        let mut static_collider_specs_3d: Vec<StaticColliderSpec3D> = Vec::new();
        let mut world_scale_by_name: BTreeMap<String, Vec3> = BTreeMap::new();
        let build_static_colliders_3d =
            world_profile == WorldProfile::Full3D && aux.static_colliders_3d.is_none();
        let mut sprite_sort_counter: u64 = 1;
        let mut mesh_3d_bindings: Vec<Entity3DBindingInput<'_>> = Vec::new();
        let mut entity_shader_paths: BTreeMap<EntityId, String> = BTreeMap::new();

        let static_by_name: BTreeMap<&str, &SceneColliderSummary> = req
            .geometry
            .static_colliders
            .iter()
            .map(|s| (s.entity_name.as_str(), s))
            .collect();

        for entity in world.iter_entities() {
            let Some(world_mat) = resolve_entity_world_mat(world, entity)? else {
                continue;
            };
            let (world_pos, world_rot, world_scale) = decompose_signed_trs(world_mat).unwrap_or((
                world_mat.w_axis.truncate(),
                Quat::IDENTITY,
                Vec3::ONE,
            ));
            let abs_scale = Vec3::new(
                world_scale.x.abs().max(1e-4),
                world_scale.y.abs().max(1e-4),
                world_scale.z.abs().max(1e-4),
            );

            let label = world
                .stable_name(entity)
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{}:{}", entity.index, entity.generation));

            if build_static_colliders_3d {
                world_scale_by_name.insert(label.clone(), world_scale);
            }

            let mut bound_mesh_bounds: Option<([f32; 3], [f32; 3])> = None;
            let mut bound_sprite_bounds: Option<([f32; 3], [f32; 3])> = None;

            if let Some(asset_bindings) = req.scene_snapshot.entity_assets.get(&label) {
                if let Some(ref shader_path) = asset_bindings.shader {
                    entity_shader_paths.insert(entity, shader_path.clone());
                }
                if let Some(ref mesh_id) = asset_bindings.mesh
                    && let Some(cached) =
                        self.try_load_bound_mesh(&req.catalog, mesh_id, &mut protected_meshes)
                {
                    aux.mesh_handles.insert(entity, cached.handle);
                    aux.material_handles.insert(entity, self.mat_default);
                    let sdf_handle = self.asset_cache.try_load_bound_sdf(
                        &self.device,
                        &mut self.registry,
                        &req.catalog,
                        mesh_id,
                        world_profile,
                        aux.render_profile,
                        gi3d_mode,
                    );
                    aux.sdf_handles.insert(entity, sdf_handle);
                    bound_mesh_bounds = Some((cached.bounds_min, cached.bounds_max));
                    mesh_3d_bindings.push(Entity3DBindingInput {
                        entity,
                        mesh_asset_id: mesh_id.as_str(),
                        materials: &asset_bindings.materials,
                        shading: asset_bindings.shading.as_deref(),
                        fallback_clip_name: asset_bindings.anim_clip.as_deref(),
                    });
                }

                if bound_mesh_bounds.is_none()
                    && let Some(sprite_id) = asset_bindings
                        .flipbook
                        .as_deref()
                        .or(asset_bindings.sprite.as_deref())
                {
                    let flipbook_state = world
                        .get::<FlipbookState>(entity)
                        .map_err(map_ecs_err)?
                        .copied();
                    if let Some(sprite) = self.try_load_bound_sprite(
                        &req.catalog,
                        sprite_id,
                        flipbook_state,
                        asset_bindings.anim_clip.as_deref(),
                        tick,
                        world_profile,
                    ) {
                        let aspect =
                            (sprite.frame_width as f32) / (sprite.frame_height.max(1) as f32);
                        let card_size = [aspect.max(0.1), 1.0];
                        let has_collider = world
                            .get::<Collider>(entity)
                            .map_err(map_ecs_err)?
                            .is_some();
                        aux.sprite_cards.push(SpriteCardInstance {
                            sort_id: sprite_sort_counter,
                            entity_id: Some(entity),
                            world_transform: GlobalTransform3D::from_mat4(world_mat),
                            size: card_size,
                            pivot: [0.5, 0.5],
                            uv_rect: sprite.uv_rect,
                            albedo_texture: sprite.albedo.handle,
                            normal_texture: sprite.normal_handle,
                            emissive_texture: sprite.emissive_handle,
                            alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                            billboard: BillboardMode::None,
                            pixel_perfect: world_profile == WorldProfile::Pure2D,
                            pixel_art_aa: world_profile != WorldProfile::Pure2D,
                            cast_shadows: world_profile != WorldProfile::Pure2D && has_collider,
                            receive_shadows: world_profile != WorldProfile::Pure2D,
                            lit: world_profile != WorldProfile::Pure2D,
                            ..SpriteCardInstance::default()
                        });
                        sprite_sort_counter = sprite_sort_counter.saturating_add(1);
                        let hw = card_size[0] * 0.5;
                        let hh = card_size[1] * 0.5;
                        bound_sprite_bounds = Some(([-hw, -hh, -0.05], [hw, hh, 0.05]));
                    }
                }
            }

            let mut collider_world_aabb: Option<([f32; 3], [f32; 3])> = None;

            if let Some(col) = world.get::<Collider>(entity).map_err(map_ecs_err)?
                && let Ok(shape_kind) = col.kind()
            {
                let category = classify_collider(col);
                let local_shape = collider_to_local_overlay_shape(col, shape_kind);
                if collect_overlays || build_static_colliders_3d {
                    ecs_collider_entities.insert(entity);
                    ecs_collider_names.insert(label.clone());
                }
                if build_static_colliders_3d && col.is_static() {
                    let scaled_shape = collider_to_scaled_overlay_shape(col, shape_kind, abs_scale);
                    let world_center = world_mat.transform_point3(Vec3::from_array(col.offset));
                    static_collider_specs_3d.push(scaled_shape.to_static_spec_3d(
                        world_center,
                        world_rot,
                        Some(entity),
                        col.flags,
                        col.collision_groups,
                        col.collision_mask,
                    ));
                }
                if collect_overlays {
                    let scaled_shape = collider_to_scaled_overlay_shape(col, shape_kind, abs_scale);
                    let world_center = world_mat.transform_point3(Vec3::from_array(col.offset));

                    collider_items.push(ColliderOverlayItem {
                        world_position: canonical_vec3_arr(world_center),
                        world_rotation: canonical_quat_arr(world_rot),
                        shape: scaled_shape,
                        category,
                    });

                    collider_world_aabb = Some(compute_collider_world_aabb(
                        world_center,
                        world_rot,
                        scaled_shape,
                    ));
                }

                if bound_mesh_bounds.is_none() && bound_sprite_bounds.is_none() {
                    let proxy =
                        self.get_or_upload_proxy_mesh(local_shape, &mut protected_meshes)?;
                    aux.mesh_handles.insert(entity, proxy.handle);
                    aux.material_handles
                        .insert(entity, self.material_for_category(category));
                    if col.offset != [0.0, 0.0, 0.0] {
                        proxy_local_offsets.insert(entity, col.offset);
                    }
                    if let Some(asset_bindings) = req.scene_snapshot.entity_assets.get(&label)
                        && asset_bindings
                            .shader
                            .as_deref()
                            .is_some_and(|p| shader_handles.contains_key(p))
                    {
                        mesh_3d_bindings.push(Entity3DBindingInput {
                            entity,
                            mesh_asset_id: "",
                            materials: &asset_bindings.materials,
                            shading: asset_bindings.shading.as_deref(),
                            fallback_clip_name: None,
                        });
                    }
                }
            } else if collect_overlays && let Some(summary) = static_by_name.get(label.as_str()) {
                // Entity has no valid ECS `Collider` component but has a cooked `.tcol` static
                // summary captured at play-time.
                let summary_shape = summary_to_overlay_shape(summary);
                let summary_rot = decode_unit_quat(summary.world_rotation);
                let summary_center = Vec3::from_array(summary.world_position);
                collider_world_aabb = Some(compute_collider_world_aabb(
                    summary_center,
                    summary_rot,
                    summary_shape,
                ));
            }

            if collect_overlays {
                if let Some(vel) = resolve_entity_velocity(world, entity, physics_plane)? {
                    velocity_items.push(VelocityOverlayItem::new(
                        canonical_vec3_arr(world_pos),
                        canonical_arr3(vel),
                    ));
                }

                let (aabb_min, aabb_max) = if let Some((lmin, lmax)) = bound_mesh_bounds {
                    transform_local_aabb_to_world(world_mat, lmin, lmax)
                } else if let Some((lmin, lmax)) = bound_sprite_bounds {
                    transform_local_aabb_to_world(world_mat, lmin, lmax)
                } else if let Some(caabb) = collider_world_aabb {
                    caabb
                } else {
                    let d = Vec3::splat(DEFAULT_ANCHOR_HALF_EXTENT_M);
                    (
                        canonical_vec3_arr(world_pos - d),
                        canonical_vec3_arr(world_pos + d),
                    )
                };

                som_targets.push(SetOfMarkTarget {
                    entity_id: entity,
                    label,
                    world_aabb_min: aabb_min,
                    world_aabb_max: aabb_max,
                });
            }
        }

        if collect_overlays || build_static_colliders_3d {
            // Fall back to play-time `RecordedRun::geometry.static_colliders` ONLY for cooked `.tcol`
            // static colliders that have no ECS `Collider` row in `scratch_world`.
            for summary in &req.geometry.static_colliders {
                if ecs_collider_entities.contains(&summary.entity_id())
                    || ecs_collider_names.contains(&summary.entity_name)
                {
                    continue;
                }
                let rot = decode_unit_quat(summary.world_rotation);
                let shape = summary_to_overlay_shape(summary);
                if collect_overlays {
                    let category = if summary.is_sensor {
                        ColliderOverlayCategory::Trigger
                    } else if summary.is_static {
                        ColliderOverlayCategory::Static
                    } else {
                        ColliderOverlayCategory::Dynamic
                    };
                    collider_items.push(ColliderOverlayItem {
                        world_position: canonical_arr3(summary.world_position),
                        world_rotation: canonical_quat_arr(rot),
                        shape,
                        category,
                    });
                }
                if build_static_colliders_3d && summary.is_static {
                    let spec = hydrate_static_collider_spec_from_summary(
                        summary,
                        rot,
                        shape,
                        req.scene_snapshot.entity_assets.get(&summary.entity_name),
                        world_scale_by_name
                            .get(&summary.entity_name)
                            .copied()
                            .unwrap_or(Vec3::ONE),
                        &req.catalog,
                    );
                    static_collider_specs_3d.push(spec);
                }
            }
        }

        if build_static_colliders_3d && !static_collider_specs_3d.is_empty() {
            let mut builder = StaticColliderSet3D::builder();
            for spec in static_collider_specs_3d {
                builder.add_collider(spec);
            }
            if let Ok(built_set) = builder.build_arc() {
                aux.static_colliders_3d = Some(built_set);
            }
        }

        {
            let mut resolver = Shared3DAssetResolver::new(
                &mut self.asset_cache,
                &mut self.registry,
                &self.device,
                &req.catalog,
                world_profile,
                Some(decode_ktx2_zstd_to_uncompressed),
            );
            let _ = populate_3d_world_aux_with_shaders(
                world,
                tick,
                WorldCameraPolicy::Explicit(camera),
                &mesh_3d_bindings,
                Some(&entity_shader_paths),
                Some(shader_handles),
                &mut resolver,
                &mut aux,
            );
        }

        let overlay_input = if !collect_overlays || req.overlays.is_empty() {
            None
        } else {
            let navmesh_segments = if req.overlays.contains(&ArgusOverlayKind::Navmesh) {
                self.collect_navmesh_overlay_segments(
                    req.nav_world.as_ref(),
                    &req.bot_path,
                    world_profile,
                    physics_plane,
                    &req.geometry.static_colliders,
                    aux.static_colliders_3d.as_deref(),
                )
            } else {
                Vec::new()
            };
            Some(ArgusOverlayInput {
                enabled: req.overlays.clone(),
                set_of_mark_targets: som_targets,
                colliders: collider_items,
                velocities: velocity_items,
                navmesh_segments,
            })
        };

        Ok(PreparedWorldAux {
            aux,
            proxy_local_offsets,
            overlay_input,
        })
    }

    fn collect_navmesh_overlay_segments(
        &mut self,
        nav_world: Option<&NavWorld>,
        bot_path: &[[f32; 3]],
        world_profile: WorldProfile,
        physics_plane: PhysicsPlane,
        static_colliders: &[SceneColliderSummary],
        static_colliders_3d: Option<&StaticColliderSet3D>,
    ) -> Vec<NavmeshOverlaySegment> {
        let path_segment_count = bot_path
            .len()
            .saturating_sub(1)
            .min(MAX_NAVMESH_OVERLAY_SEGMENTS);
        let static_budget = MAX_NAVMESH_OVERLAY_SEGMENTS.saturating_sub(path_segment_count);

        let static_edges: &[NavmeshOverlaySegment] =
            if let Some(nw) = nav_world.filter(|nw| !nw.is_none()) {
                if let Some(topology_hash) = nw.topology_hash() {
                    let cache_hit = self
                        .navmesh_edge_cache
                        .as_ref()
                        .is_some_and(|c| c.topology_hash == topology_hash);
                    if !cache_hit {
                        let rebuilt: Vec<NavmeshOverlaySegment> = nw
                            .debug_edges()
                            .into_iter()
                            .take(MAX_NAVMESH_OVERLAY_SEGMENTS)
                            .map(|(a, b)| NavmeshOverlaySegment::edge(a, b))
                            .collect();
                        self.navmesh_edge_cache = Some(CachedNavmeshEdges {
                            topology_hash,
                            static_edges: rebuilt,
                        });
                        self.navmesh_cache_rebuilds = self.navmesh_cache_rebuilds.saturating_add(1);
                    }
                    self.navmesh_edge_cache
                        .as_ref()
                        .map_or(&[], |c| c.static_edges.as_slice())
                } else {
                    &[]
                }
            } else {
                let fallback_hash = hash_fallback_navmesh_inputs(
                    world_profile,
                    physics_plane,
                    static_colliders,
                    static_colliders_3d,
                );
                let cache_hit = self
                    .navmesh_edge_cache
                    .as_ref()
                    .is_some_and(|c| c.topology_hash == fallback_hash);
                if !cache_hit {
                    let rebuilt = build_fallback_navmesh_edges(
                        world_profile,
                        physics_plane,
                        static_colliders,
                        static_colliders_3d,
                    );
                    self.navmesh_edge_cache = Some(CachedNavmeshEdges {
                        topology_hash: fallback_hash,
                        static_edges: rebuilt,
                    });
                    self.navmesh_cache_rebuilds = self.navmesh_cache_rebuilds.saturating_add(1);
                }
                self.navmesh_edge_cache
                    .as_ref()
                    .map_or(&[], |c| c.static_edges.as_slice())
            };

        let static_take = static_edges.len().min(static_budget);
        let mut out = Vec::with_capacity(static_take + path_segment_count);
        out.extend_from_slice(&static_edges[..static_take]);
        for window in bot_path.windows(2).take(path_segment_count) {
            out.push(NavmeshOverlaySegment::path(window[0], window[1]));
        }
        out
    }

    fn apply_proxy_local_offsets(
        frame: &mut tethys_render::PresentationFrame,
        proxy_local_offsets: &BTreeMap<EntityId, [f32; 3]>,
    ) {
        if proxy_local_offsets.is_empty() {
            return;
        }
        for ext in &mut frame.entities {
            if let Some(&offset) = proxy_local_offsets.get(&ext.entity) {
                let shift = Mat4::from_translation(Vec3::from_array(offset));
                ext.world_transform =
                    GlobalTransform3D::from_mat4(ext.world_transform.to_mat4() * shift);
                ext.prev_world_transform =
                    GlobalTransform3D::from_mat4(ext.prev_world_transform.to_mat4() * shift);
            }
        }
    }

    fn capture_screenshot_inner(
        &mut self,
        req: &ScreenshotRequestData,
        shader_handles: &BTreeMap<String, Handle<ShaderTag>>,
        explicit_static_colliders_3d: Option<Arc<StaticColliderSet3D>>,
    ) -> McpResult<ScreenshotCapture> {
        self.ensure_resolution(req.width, req.height)?;

        let world_profile = req
            .scene_snapshot
            .world_profile
            .world_profile()
            .map_err(tethys_render::RenderError::from)?;
        let physics_plane = req
            .scene_snapshot
            .world_profile
            .plane()
            .map_err(tethys_render::RenderError::from)?;

        let ui_tree = match req.scene_snapshot.ui_document {
            Some(ref doc) => Some(
                UiTree::from_document_with_metrics(
                    doc,
                    [req.width as f32, req.height as f32],
                    Arc::new(DeterministicMonospaceMetrics::default()),
                )
                .map_err(tethys_render::RenderError::from)?,
            ),
            None => None,
        };

        let directional_light = if world_profile == WorldProfile::Pure2D {
            None
        } else {
            let key_dir = Vec3::new(-0.4, -0.8, -0.45).normalize();
            Some(DirectionalLight {
                direction: [
                    canonicalize_zero_f32(key_dir.x),
                    canonicalize_zero_f32(key_dir.y),
                    canonicalize_zero_f32(key_dir.z),
                ],
                color: [1.0, 0.98, 0.95],
                intensity: 1.4,
                cast_shadows: true,
                ..DirectionalLight::default()
            })
        };

        // Configure deterministic per-call upscaler and GI3D settings (`temporal_hysteresis = 1.0`)
        // and always reset GPU temporal history so every offscreen capture is 100% isolated and
        // byte-reproducible regardless of prior calls.
        let effective_upscaler_mode = if world_profile == WorldProfile::Pure2D {
            TemporalUpscalerMode::Passthrough
        } else {
            req.upscaler_mode
        };
        self.pipeline.set_gi3d_config(Gi3dConfig {
            temporal_hysteresis: 1.0,
            ..Gi3dConfig::default()
        })?;
        self.pipeline
            .set_temporal_upscaler_mode(effective_upscaler_mode)?;
        self.pipeline.reset_temporal_history();

        let warmup_gpu_tsr = req.debug_view == DebugView::Final
            && matches!(effective_upscaler_mode, TemporalUpscalerMode::MitTsr(_));
        let run_prefix = warmup_gpu_tsr || req.debug_view.requires_prepass();

        let mut extractor = PresentationExtractor::new();
        if run_prefix {
            for prefix in &req.temporal_prefix {
                let prepared_prefix = self.prepare_world_aux(
                    req,
                    &prefix.world,
                    prefix.tick,
                    prefix.camera,
                    world_profile,
                    physics_plane,
                    directional_light,
                    shader_handles,
                    explicit_static_colliders_3d.as_ref(),
                    false,
                )?;
                let mut prefix_frame = extractor.extract_from_world(
                    &prefix.world,
                    prefix.tick,
                    world_profile,
                    physics_plane,
                    ui_tree.as_ref(),
                    1.0,
                    &prepared_prefix.aux,
                )?;
                Self::apply_proxy_local_offsets(
                    &mut prefix_frame,
                    &prepared_prefix.proxy_local_offsets,
                );
                if warmup_gpu_tsr {
                    let _ = self.pipeline.render_offscreen(
                        &self.device,
                        &self.registry,
                        &prefix_frame,
                        &self.target,
                    )?;
                }
            }
        }

        let prepared = self.prepare_world_aux(
            req,
            &req.world,
            req.tick,
            req.camera,
            world_profile,
            physics_plane,
            directional_light,
            shader_handles,
            explicit_static_colliders_3d.as_ref(),
            !req.overlays.is_empty(),
        )?;

        let mut frame = extractor.extract_from_world(
            &req.world,
            req.tick,
            world_profile,
            physics_plane,
            ui_tree.as_ref(),
            1.0,
            &prepared.aux,
        )?;
        Self::apply_proxy_local_offsets(&mut frame, &prepared.proxy_local_offsets);

        let (frame_counters, set_of_mark) = self.pipeline.render_offscreen_with_overlays(
            &self.device,
            &self.registry,
            &frame,
            &self.target,
            prepared.overlay_input.as_ref(),
        )?;

        // Restore neutral Passthrough state & clean history after capture so subsequent calls on
        // the shared offscreen engine never inherit stale mode or GPU history.
        let _ = self
            .pipeline
            .set_temporal_upscaler_mode(TemporalUpscalerMode::Passthrough);
        self.pipeline.reset_temporal_history();

        let rgba = self.target.readback_rgba8(&self.device)?;
        let encoded_bytes = encode_rgba8(req.format, req.width, req.height, &rgba)?;
        let digest = blake3_rgba8_digest(&encoded_bytes);
        let image_blake3 = encode_hex_lower_32(&digest);
        let base64_data = base64::engine::general_purpose::STANDARD.encode(&encoded_bytes);

        let adapter_info = self.device.adapter_info();
        Ok(ScreenshotCapture {
            width: req.width,
            height: req.height,
            format: req.format,
            encoded_bytes,
            image_blake3,
            base64_data,
            adapter_name: adapter_info.name.clone(),
            adapter_backend: adapter_info.backend.to_str().to_owned(),
            adapter_is_software: adapter_info.is_software,
            set_of_mark,
            frame_counters,
        })
    }

    #[inline]
    const fn material_for_category(
        &self,
        category: ColliderOverlayCategory,
    ) -> Handle<MaterialTag> {
        match category {
            ColliderOverlayCategory::Static => self.mat_proxy_static,
            ColliderOverlayCategory::Dynamic => self.mat_proxy_dynamic,
            ColliderOverlayCategory::Trigger => self.mat_proxy_trigger,
        }
    }

    fn try_load_bound_mesh(
        &mut self,
        catalog: &AssetCatalog,
        mesh_id: &str,
        protected_meshes: &mut BTreeSet<String>,
    ) -> Option<CachedGpuMesh> {
        let manifest = catalog.get(mesh_id)?;
        let rel_tmesh = manifest.cooked_artifacts.get("mesh")?;
        let norm_rel = normalize_and_validate_asset_path(rel_tmesh).ok()?;
        let key = format!("tmesh:{}:{}", manifest.content_hash, norm_rel);

        if let Some(&cached) = self.mesh_cache.get(&key) {
            touch_lru(&mut self.mesh_lru, &key);
            protected_meshes.insert(key);
            return Some(cached);
        }

        let root = catalog.project_root()?;
        let full_path = resolve_safe_cooked_path(root, &norm_rel)?;
        let cooked = CookedMesh::read_from_file(&full_path).ok()?;

        let handle = self
            .registry
            .upload_mesh(
                self.device.device(),
                self.device.queue(),
                &manifest.asset_id,
                &cooked,
            )
            .ok()?;
        let cached = CachedGpuMesh {
            handle,
            bounds_min: cooked.bounds_min,
            bounds_max: cooked.bounds_max,
        };
        if let Some(old_key) = self
            .mesh_asset_active_key
            .insert(manifest.asset_id.clone(), key.clone())
            && old_key != key
        {
            if let Some(pos) = self.mesh_lru.iter().position(|k| k == &old_key) {
                self.mesh_lru.remove(pos);
            }
            if let Some(old_mesh) = self.mesh_cache.remove(&old_key)
                && old_mesh.handle != handle
            {
                let _ = self.registry.unload_mesh(old_mesh.handle);
            }
        }
        self.mesh_cache.insert(key.clone(), cached);
        self.mesh_lru.push_back(key.clone());
        protected_meshes.insert(key);
        self.evict_meshes_if_needed(protected_meshes);
        Some(cached)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_load_bound_sprite(
        &mut self,
        catalog: &AssetCatalog,
        sprite_id: &str,
        flipbook_state: Option<FlipbookState>,
        anim_clip: Option<&str>,
        tick: u64,
        world_profile: WorldProfile,
    ) -> Option<BoundSpriteResources> {
        let manifest = catalog.get(sprite_id)?;

        // Resolve flipbook / atlas UV frame BEFORE uploading textures so a malformed or
        // clip-hash-colliding flipbook is rejected cleanly without silently picking a wrong tag.
        let resolved_frame: Option<ResolvedSpriteUv> =
            if let Some(fb_rel) = manifest.cooked_artifacts.get("flipbook") {
                let flipbook = self.try_load_cached_flipbook(catalog, manifest, fb_rel)?;
                let atlas_rel = manifest
                    .cooked_artifacts
                    .get("atlas")
                    .map(String::as_str)
                    .unwrap_or(flipbook.atlas_ref.as_str());
                let atlas = self.try_load_cached_atlas(catalog, manifest, atlas_rel)?;
                match select_flipbook_frame(&flipbook, &atlas, flipbook_state, anim_clip, tick) {
                    Ok(Some(uv)) => Some(uv),
                    Ok(None) | Err(_) => return None,
                }
            } else if let Some(atlas_rel) = manifest.cooked_artifacts.get("atlas") {
                self.try_load_cached_atlas(catalog, manifest, atlas_rel)
                    .and_then(|atlas| {
                        atlas.sprites.first().map(|frame0| ResolvedSpriteUv {
                            uv_rect: [
                                frame0.uv_min[0],
                                frame0.uv_min[1],
                                frame0.uv_max[0],
                                frame0.uv_max[1],
                            ],
                            frame_width: frame0.w,
                            frame_height: frame0.h,
                            sprite_index: 0,
                        })
                    })
            } else {
                None
            };

        let (albedo_role, albedo_rel) = if let Some(rel) = manifest.cooked_artifacts.get("texture")
        {
            ("texture", rel)
        } else {
            let rel = manifest.cooked_artifacts.get("albedo")?;
            ("albedo", rel)
        };

        let albedo = self.asset_cache.try_load_cached_ktx2_artifact(
            &self.device,
            &mut self.registry,
            catalog,
            manifest,
            albedo_rel,
            albedo_role,
            TextureColorSpace::Srgb,
            world_profile,
            Some(decode_ktx2_zstd_to_uncompressed),
        )?;

        let normal_handle = manifest
            .cooked_artifacts
            .get("normal")
            .and_then(|rel| {
                self.asset_cache.try_load_cached_ktx2_artifact(
                    &self.device,
                    &mut self.registry,
                    catalog,
                    manifest,
                    rel,
                    "normal",
                    TextureColorSpace::Linear,
                    world_profile,
                    Some(decode_ktx2_zstd_to_uncompressed),
                )
            })
            .map_or(Handle::INVALID, |t| t.handle);

        let emissive_handle = manifest
            .cooked_artifacts
            .get("emissive")
            .and_then(|rel| {
                self.asset_cache.try_load_cached_ktx2_artifact(
                    &self.device,
                    &mut self.registry,
                    catalog,
                    manifest,
                    rel,
                    "emissive",
                    TextureColorSpace::Srgb,
                    world_profile,
                    Some(decode_ktx2_zstd_to_uncompressed),
                )
            })
            .map_or(Handle::INVALID, |t| t.handle);

        let (uv_rect, frame_width, frame_height) = match resolved_frame {
            Some(frame) => (frame.uv_rect, frame.frame_width, frame.frame_height),
            None => ([0.0, 0.0, 1.0, 1.0], albedo.width, albedo.height),
        };

        Some(BoundSpriteResources {
            albedo,
            normal_handle,
            emissive_handle,
            uv_rect,
            frame_width,
            frame_height,
        })
    }

    fn try_load_cached_atlas(
        &mut self,
        catalog: &AssetCatalog,
        manifest: &AssetManifest,
        rel_atlas: &str,
    ) -> Option<CookedAtlas> {
        let norm_rel = normalize_and_validate_asset_path(rel_atlas).ok()?;
        let key = format!("tatlas:{}:{norm_rel}", manifest.content_hash);
        if let Some(cached) = self.atlas_cache.get(&key) {
            return Some(cached.clone());
        }
        let root = catalog.project_root()?;
        let full_path = resolve_safe_cooked_path(root, &norm_rel)?;
        let atlas = CookedAtlas::read_from_file(&full_path).ok()?;
        if self.atlas_cache.len() >= MAX_CACHED_GPU_TEXTURES {
            self.atlas_cache.clear();
        }
        self.atlas_cache.insert(key, atlas.clone());
        Some(atlas)
    }

    fn try_load_cached_flipbook(
        &mut self,
        catalog: &AssetCatalog,
        manifest: &AssetManifest,
        rel_fb: &str,
    ) -> Option<CookedFlipbook> {
        let norm_rel = normalize_and_validate_asset_path(rel_fb).ok()?;
        let key = format!("tflipbook:{}:{norm_rel}", manifest.content_hash);
        if let Some(cached) = self.flipbook_cache.get(&key) {
            return Some(cached.clone());
        }
        let root = catalog.project_root()?;
        let full_path = resolve_safe_cooked_path(root, &norm_rel)?;
        let flipbook = CookedFlipbook::read_from_file(&full_path).ok()?;
        validate_flipbook_clip_hashes(&flipbook).ok()?;
        if self.flipbook_cache.len() >= MAX_CACHED_GPU_TEXTURES {
            self.flipbook_cache.clear();
        }
        self.flipbook_cache.insert(key, flipbook.clone());
        Some(flipbook)
    }

    fn get_or_upload_proxy_mesh(
        &mut self,
        shape: ColliderOverlayShape,
        protected_meshes: &mut BTreeSet<String>,
    ) -> McpResult<CachedGpuMesh> {
        let key = proxy_shape_cache_key(shape);
        if let Some(&cached) = self.mesh_cache.get(&key) {
            touch_lru(&mut self.mesh_lru, &key);
            protected_meshes.insert(key);
            return Ok(cached);
        }

        let cooked = build_collider_proxy_cooked_mesh(shape);
        let handle =
            self.registry
                .upload_mesh(self.device.device(), self.device.queue(), &key, &cooked)?;
        let cached = CachedGpuMesh {
            handle,
            bounds_min: cooked.bounds_min,
            bounds_max: cooked.bounds_max,
        };
        self.mesh_cache.insert(key.clone(), cached);
        self.mesh_lru.push_back(key.clone());
        protected_meshes.insert(key);
        self.evict_meshes_if_needed(protected_meshes);
        Ok(cached)
    }

    fn evict_meshes_if_needed(&mut self, protected: &BTreeSet<String>) {
        while self.mesh_cache.len() > MAX_CACHED_GPU_MESHES
            || self.registry.uploaded_vram_bytes() > MAX_CACHED_VRAM_BYTES
        {
            let Some(pos) = self.mesh_lru.iter().position(|k| !protected.contains(k)) else {
                break;
            };
            if let Some(evict_key) = self.mesh_lru.remove(pos)
                && let Some(entry) = self.mesh_cache.remove(&evict_key)
            {
                let _ = self.registry.unload_mesh(entry.handle);
            }
        }
    }
}

fn hydrate_static_collider_spec_from_summary(
    summary: &SceneColliderSummary,
    rot: Quat,
    fallback_shape: ColliderOverlayShape,
    bindings: Option<&EntityAssetBindings>,
    world_scale: Vec3,
    catalog: &AssetCatalog,
) -> StaticColliderSpec3D {
    let aabb_center = Vec3::from_array(summary.world_position);
    let entity_pos = aabb_center - Vec3::from_array(summary.local_offset);
    if let Some(asset_bindings) = bindings
        && let Some(target_asset) = asset_bindings.collider_mesh.as_deref().or_else(|| {
            (asset_bindings.use_mesh_collider == Some(true))
                .then_some(asset_bindings.mesh.as_deref())
                .flatten()
        })
        && let Ok(shared_shape) = catalog.get_or_hydrate_collider(target_asset, world_scale)
    {
        return StaticColliderSpec3D::custom_shape(entity_pos, shared_shape)
            .with_entity(Some(summary.entity_id()))
            .with_rotation(rot)
            .with_flags(summary.flags | ColliderFlags::STATIC)
            .with_groups(summary.collision_groups, summary.collision_mask);
    }

    fallback_shape.to_static_spec_3d(
        aabb_center,
        rot,
        Some(summary.entity_id()),
        summary.flags,
        summary.collision_groups,
        summary.collision_mask,
    )
}

fn quantize_extent_i32(v: f32) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    (f64::from(v.clamp(-100_000.0, 100_000.0)) * 10_000.0).round() as i32
}

fn proxy_shape_cache_key(shape: ColliderOverlayShape) -> String {
    match shape {
        ColliderOverlayShape::Cuboid { half_extents } => format!(
            "proxy:cuboid:{}:{}:{}",
            quantize_extent_i32(half_extents[0]),
            quantize_extent_i32(half_extents[1]),
            quantize_extent_i32(half_extents[2]),
        ),
        ColliderOverlayShape::Ball { radius } => {
            format!("proxy:ball:{}", quantize_extent_i32(radius))
        }
        ColliderOverlayShape::CapsuleY {
            half_height,
            radius,
        } => format!(
            "proxy:caps_y:{}:{}",
            quantize_extent_i32(half_height),
            quantize_extent_i32(radius),
        ),
        ColliderOverlayShape::CapsuleX {
            half_height,
            radius,
        } => format!(
            "proxy:caps_x:{}:{}",
            quantize_extent_i32(half_height),
            quantize_extent_i32(radius),
        ),
    }
}

#[inline]
fn map_ecs_err<E: Into<tethys_sim::SimError>>(err: E) -> McpError {
    McpError::Render(Box::new(tethys_render::RenderError::from(err.into())))
}

fn resolve_entity_world_mat(world: &World, entity: EntityId) -> McpResult<Option<Mat4>> {
    if let Some(gt) = world
        .get::<GlobalTransform3D>(entity)
        .map_err(map_ecs_err)?
    {
        return Ok(Some(gt.to_mat4()));
    }
    if let Some(tf) = world.get::<Transform3D>(entity).map_err(map_ecs_err)? {
        return Ok(Some(tf.to_mat4()));
    }
    Ok(None)
}

#[inline]
fn is_significant_velocity(vel: [f32; 3]) -> bool {
    let speed_sq = vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2];
    speed_sq.is_finite() && speed_sq >= MIN_VELOCITY_OVERLAY_LEN * MIN_VELOCITY_OVERLAY_LEN
}

fn resolve_entity_velocity(
    world: &World,
    entity: EntityId,
    plane: PhysicsPlane,
) -> McpResult<Option<[f32; 3]>> {
    if let Some(rb) = world.get::<RigidBody>(entity).map_err(map_ecs_err)?
        && is_significant_velocity(rb.linear_velocity)
    {
        return Ok(Some(rb.linear_velocity));
    }
    if let Some(cc3) = world
        .get::<CharacterController3D>(entity)
        .map_err(map_ecs_err)?
        && is_significant_velocity(cc3.velocity)
    {
        return Ok(Some(cc3.velocity));
    }
    if let Some(cc2) = world
        .get::<CharacterController2D>(entity)
        .map_err(map_ecs_err)?
    {
        let mapped = match plane {
            PhysicsPlane::XY => [cc2.velocity[0], cc2.velocity[1], 0.0],
            PhysicsPlane::XZ => [cc2.velocity[0], 0.0, cc2.velocity[1]],
        };
        if is_significant_velocity(mapped) {
            return Ok(Some(mapped));
        }
    }
    Ok(None)
}

#[inline]
const fn classify_collider(col: &Collider) -> ColliderOverlayCategory {
    // Check `SENSOR` BEFORE `STATIC` so static trigger zones still highlight yellow!
    if col.is_sensor() {
        ColliderOverlayCategory::Trigger
    } else if col.is_static() {
        ColliderOverlayCategory::Static
    } else {
        ColliderOverlayCategory::Dynamic
    }
}

fn collider_to_local_overlay_shape(
    col: &Collider,
    kind: ColliderShapeKind,
) -> ColliderOverlayShape {
    match kind {
        ColliderShapeKind::Cuboid => ColliderOverlayShape::Cuboid {
            half_extents: canonical_arr3(col.half_extents),
        },
        ColliderShapeKind::Ball => ColliderOverlayShape::Ball {
            radius: canonicalize_zero_f32(col.ball_radius()),
        },
        ColliderShapeKind::CapsuleY => ColliderOverlayShape::CapsuleY {
            half_height: canonicalize_zero_f32(col.capsule_half_height()),
            radius: canonicalize_zero_f32(col.capsule_radius()),
        },
        ColliderShapeKind::CapsuleX => ColliderOverlayShape::CapsuleX {
            half_height: canonicalize_zero_f32(col.capsule_half_height()),
            radius: canonicalize_zero_f32(col.capsule_radius()),
        },
    }
}

fn collider_to_scaled_overlay_shape(
    col: &Collider,
    kind: ColliderShapeKind,
    abs_scale: Vec3,
) -> ColliderOverlayShape {
    match kind {
        ColliderShapeKind::Cuboid => ColliderOverlayShape::Cuboid {
            half_extents: [
                canonicalize_zero_f32(col.half_extents[0] * abs_scale.x),
                canonicalize_zero_f32(col.half_extents[1] * abs_scale.y),
                canonicalize_zero_f32(col.half_extents[2] * abs_scale.z),
            ],
        },
        ColliderShapeKind::Ball => {
            let max_s = abs_scale.x.max(abs_scale.y).max(abs_scale.z);
            ColliderOverlayShape::Ball {
                radius: canonicalize_zero_f32(col.ball_radius() * max_s),
            }
        }
        ColliderShapeKind::CapsuleY => {
            let radial_s = abs_scale.x.max(abs_scale.z);
            ColliderOverlayShape::CapsuleY {
                half_height: canonicalize_zero_f32(col.capsule_half_height() * abs_scale.y),
                radius: canonicalize_zero_f32(col.capsule_radius() * radial_s),
            }
        }
        ColliderShapeKind::CapsuleX => {
            let radial_s = abs_scale.y.max(abs_scale.z);
            ColliderOverlayShape::CapsuleX {
                half_height: canonicalize_zero_f32(col.capsule_half_height() * abs_scale.x),
                radius: canonicalize_zero_f32(col.capsule_radius() * radial_s),
            }
        }
    }
}

fn summary_to_overlay_shape(summary: &SceneColliderSummary) -> ColliderOverlayShape {
    match summary.shape {
        ColliderShapeSummary::Cuboid => ColliderOverlayShape::Cuboid {
            half_extents: canonical_arr3(summary.half_extents),
        },
        ColliderShapeSummary::Ball => ColliderOverlayShape::Ball {
            radius: canonicalize_zero_f32(summary.half_extents[0]),
        },
        ColliderShapeSummary::CapsuleY => ColliderOverlayShape::CapsuleY {
            half_height: canonicalize_zero_f32(summary.half_extents[1]),
            radius: canonicalize_zero_f32(summary.half_extents[0]),
        },
        ColliderShapeSummary::CapsuleX => ColliderOverlayShape::CapsuleX {
            half_height: canonicalize_zero_f32(summary.half_extents[0]),
            radius: canonicalize_zero_f32(summary.half_extents[1]),
        },
    }
}

fn transform_local_aabb_to_world(
    world_mat: Mat4,
    lmin: [f32; 3],
    lmax: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let xs = [lmin[0], lmax[0]];
    let ys = [lmin[1], lmax[1]];
    let zs = [lmin[2], lmax[2]];
    let mut wmin = Vec3::splat(f32::INFINITY);
    let mut wmax = Vec3::splat(f32::NEG_INFINITY);
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let p = world_mat.transform_point3(Vec3::new(x, y, z));
                wmin = wmin.min(p);
                wmax = wmax.max(p);
            }
        }
    }
    (canonical_vec3_arr(wmin), canonical_vec3_arr(wmax))
}

fn compute_collider_world_aabb(
    world_center: Vec3,
    world_rot: Quat,
    shape: ColliderOverlayShape,
) -> ([f32; 3], [f32; 3]) {
    match shape {
        ColliderOverlayShape::Cuboid { half_extents } => {
            let hx = half_extents[0].abs();
            let hy = half_extents[1].abs();
            let hz = half_extents[2].abs();
            let mut wmin = Vec3::splat(f32::INFINITY);
            let mut wmax = Vec3::splat(f32::NEG_INFINITY);
            for sx in [-hx, hx] {
                for sy in [-hy, hy] {
                    for sz in [-hz, hz] {
                        let p = world_center + (world_rot * Vec3::new(sx, sy, sz));
                        wmin = wmin.min(p);
                        wmax = wmax.max(p);
                    }
                }
            }
            (canonical_vec3_arr(wmin), canonical_vec3_arr(wmax))
        }
        ColliderOverlayShape::Ball { radius } => {
            let r = Vec3::splat(radius.abs());
            (
                canonical_vec3_arr(world_center - r),
                canonical_vec3_arr(world_center + r),
            )
        }
        ColliderOverlayShape::CapsuleY {
            half_height,
            radius,
        } => {
            let axis = world_rot * Vec3::new(0.0, half_height.abs(), 0.0);
            let a = world_center - axis;
            let b = world_center + axis;
            let r = Vec3::splat(radius.abs());
            (
                canonical_vec3_arr(a.min(b) - r),
                canonical_vec3_arr(a.max(b) + r),
            )
        }
        ColliderOverlayShape::CapsuleX {
            half_height,
            radius,
        } => {
            let axis = world_rot * Vec3::new(half_height.abs(), 0.0, 0.0);
            let a = world_center - axis;
            let b = world_center + axis;
            let r = Vec3::splat(radius.abs());
            (
                canonical_vec3_arr(a.min(b) - r),
                canonical_vec3_arr(a.max(b) + r),
            )
        }
    }
}

fn decode_unit_quat(raw: [f32; 4]) -> Quat {
    let q = Quat::from_xyzw(raw[0], raw[1], raw[2], raw[3]);
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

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
fn canonical_quat_arr(q: Quat) -> [f32; 4] {
    [
        canonicalize_zero_f32(q.x),
        canonicalize_zero_f32(q.y),
        canonicalize_zero_f32(q.z),
        canonicalize_zero_f32(q.w),
    ]
}

fn encode_hex_lower_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hash_fallback_navmesh_inputs(
    world_profile: WorldProfile,
    physics_plane: PhysicsPlane,
    static_colliders: &[SceneColliderSummary],
    static_colliders_3d: Option<&StaticColliderSet3D>,
) -> StateHash {
    let mut hasher = StateHasher::new();
    hasher.update_bytes(b"tethys.mcp.fallback_navmesh_colliders.v1");
    let profile_tag: u8 = match world_profile {
        WorldProfile::Pure2D => 1,
        WorldProfile::Side25D => 2,
        WorldProfile::Hd2D => 3,
        WorldProfile::Full3D => 4,
    };
    let plane_tag: u8 = match physics_plane {
        PhysicsPlane::XY => 1,
        PhysicsPlane::XZ => 2,
    };
    hasher.update_u8(profile_tag);
    hasher.update_u8(plane_tag);
    match static_colliders_3d {
        Some(set3) => {
            hasher.update_u8(1);
            hasher.update_bytes(set3.topology_hash().as_bytes());
        }
        None => {
            hasher.update_u8(0);
        }
    }
    hasher.update_u64(static_colliders.len() as u64);
    for summary in static_colliders {
        hasher.update_u8(u8::from(summary.is_static));
        hasher.update_u8(u8::from(summary.is_sensor));
        let shape_tag: u8 = match summary.shape {
            ColliderShapeSummary::Cuboid => 1,
            ColliderShapeSummary::Ball => 2,
            ColliderShapeSummary::CapsuleY => 3,
            ColliderShapeSummary::CapsuleX => 4,
        };
        hasher.update_u8(shape_tag);
        for &c in &summary.world_position {
            hasher.update_f32_canonical(c);
        }
        for &c in &summary.world_rotation {
            hasher.update_f32_canonical(c);
        }
        for &c in &summary.half_extents {
            hasher.update_f32_canonical(c);
        }
    }
    hasher.finalize()
}

fn build_fallback_static_set_2d(
    physics_plane: PhysicsPlane,
    static_colliders: &[SceneColliderSummary],
) -> Option<StaticColliderSet2D> {
    let mut builder = StaticColliderSet2D::builder();
    let mut added_any = false;
    for summary in static_colliders {
        if !summary.is_static || summary.is_sensor {
            continue;
        }
        let rot2d = decompose_quat_2d(Quat::from_array(summary.world_rotation), physics_plane)
            .map_or(Rotation2D::IDENTITY, |(rot, _)| rot);
        let pos = match physics_plane {
            PhysicsPlane::XY => Vec2::new(
                canonicalize_zero_f32(summary.world_position[0]),
                canonicalize_zero_f32(summary.world_position[1]),
            ),
            PhysicsPlane::XZ => Vec2::new(
                canonicalize_zero_f32(summary.world_position[0]),
                canonicalize_zero_f32(summary.world_position[2]),
            ),
        };
        let spec = match summary.shape {
            ColliderShapeSummary::Cuboid => {
                let hx = summary.half_extents[0].max(1e-3);
                let hy = match physics_plane {
                    PhysicsPlane::XY => summary.half_extents[1],
                    PhysicsPlane::XZ => {
                        if summary.half_extents[2] > 0.0 {
                            summary.half_extents[2]
                        } else {
                            summary.half_extents[1]
                        }
                    }
                }
                .max(1e-3);
                StaticColliderSpec2D::cuboid(pos, Vec2::new(hx, hy)).with_rotation(rot2d)
            }
            ColliderShapeSummary::Ball => {
                StaticColliderSpec2D::ball(pos, summary.half_extents[0].max(1e-3))
                    .with_rotation(rot2d)
            }
            ColliderShapeSummary::CapsuleY => match physics_plane {
                PhysicsPlane::XY => StaticColliderSpec2D::capsule_y(
                    pos,
                    summary.half_extents[1].max(1e-3),
                    summary.half_extents[0].max(1e-3),
                )
                .with_rotation(rot2d),
                // On the XZ plane, a vertical Y-aligned 3D capsule projects to a circle of `radius`.
                PhysicsPlane::XZ => {
                    StaticColliderSpec2D::ball(pos, summary.half_extents[0].max(1e-3))
                        .with_rotation(Rotation2D::IDENTITY)
                }
            },
            ColliderShapeSummary::CapsuleX => StaticColliderSpec2D::capsule_x(
                pos,
                summary.half_extents[0].max(1e-3),
                summary.half_extents[1].max(1e-3),
            )
            .with_rotation(rot2d),
        };
        builder.add_collider(spec);
        added_any = true;
    }
    if !added_any {
        return None;
    }
    builder.build().ok()
}

fn build_fallback_navmesh_edges(
    world_profile: WorldProfile,
    physics_plane: PhysicsPlane,
    static_colliders: &[SceneColliderSummary],
    static_colliders_3d: Option<&StaticColliderSet3D>,
) -> Vec<NavmeshOverlaySegment> {
    match world_profile {
        WorldProfile::Full3D => {
            let Some(set3) = static_colliders_3d else {
                return Vec::new();
            };
            let Ok(mesh) = NavMesh3D::from_static_colliders(set3, NavMesh3DConfig::default())
            else {
                return Vec::new();
            };
            mesh.debug_edges()
                .into_iter()
                .take(MAX_NAVMESH_OVERLAY_SEGMENTS)
                .map(|(a, b)| NavmeshOverlaySegment::edge(a, b))
                .collect()
        }
        WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
            let Some(set2) = build_fallback_static_set_2d(physics_plane, static_colliders) else {
                return Vec::new();
            };
            let cfg = NavGrid2DConfig {
                plane: physics_plane,
                ..NavGrid2DConfig::default()
            };
            let Ok(grid) = NavGrid2D::from_static_colliders(&set2, cfg) else {
                return Vec::new();
            };
            grid.debug_edges()
                .into_iter()
                .take(MAX_NAVMESH_OVERLAY_SEGMENTS)
                .map(|(a, b)| NavmeshOverlaySegment::edge(a, b))
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use tethys_assets::{AtlasSpriteEntry, FlipbookFrame, FlipbookTag};

    use super::*;

    fn sample_atlas_and_flipbook() -> (CookedAtlas, CookedFlipbook) {
        let atlas = CookedAtlas {
            width: 128,
            height: 32,
            padding: 0,
            channels: vec!["albedo".to_owned()],
            sprites: vec![
                AtlasSpriteEntry {
                    name: "f0".to_owned(),
                    x: 0,
                    y: 0,
                    w: 32,
                    h: 32,
                    pivot_px: [16.0, 32.0],
                    uv_min: [0.0, 0.0],
                    uv_max: [0.25, 1.0],
                },
                AtlasSpriteEntry {
                    name: "f1".to_owned(),
                    x: 32,
                    y: 0,
                    w: 32,
                    h: 32,
                    pivot_px: [16.0, 32.0],
                    uv_min: [0.25, 0.0],
                    uv_max: [0.5, 1.0],
                },
                AtlasSpriteEntry {
                    name: "f2".to_owned(),
                    x: 64,
                    y: 0,
                    w: 32,
                    h: 32,
                    pivot_px: [16.0, 32.0],
                    uv_min: [0.5, 0.0],
                    uv_max: [0.75, 1.0],
                },
                AtlasSpriteEntry {
                    name: "f3".to_owned(),
                    x: 96,
                    y: 0,
                    w: 32,
                    h: 32,
                    pivot_px: [16.0, 32.0],
                    uv_min: [0.75, 0.0],
                    uv_max: [1.0, 1.0],
                },
            ],
        };
        let flipbook = CookedFlipbook {
            atlas_ref: ".tethys/cooked/hero/hero.tatlas".to_owned(),
            tags: vec![
                FlipbookTag {
                    name: "idle".to_owned(),
                    direction: "forward".to_owned(),
                    looping: true,
                    frames: vec![
                        FlipbookFrame {
                            sprite_index: 0,
                            duration_ms: 100,
                            duration_ticks_60hz: 6,
                        },
                        FlipbookFrame {
                            sprite_index: 1,
                            duration_ms: 100,
                            duration_ticks_60hz: 6,
                        },
                    ],
                },
                FlipbookTag {
                    name: "jump".to_owned(),
                    direction: "forward".to_owned(),
                    looping: false,
                    frames: vec![
                        FlipbookFrame {
                            sprite_index: 2,
                            duration_ms: 83,
                            duration_ticks_60hz: 5,
                        },
                        FlipbookFrame {
                            sprite_index: 3,
                            duration_ms: 83,
                            duration_ticks_60hz: 5,
                        },
                    ],
                },
            ],
        };
        (atlas, flipbook)
    }

    #[test]
    fn screenshot_flipbook_selection_matches_phase_anchored_looping_and_oneshot_rules() {
        let (atlas, flipbook) = sample_atlas_and_flipbook();

        let f0 = select_flipbook_frame(&flipbook, &atlas, None, Some("idle"), 0)
            .expect("idle tick 0")
            .expect("some uv");
        assert_eq!(f0.sprite_index, 0);
        assert_eq!(f0.uv_rect, [0.0, 0.0, 0.25, 1.0]);

        let f1 = select_flipbook_frame(&flipbook, &atlas, None, Some("idle"), 6)
            .expect("idle tick 6")
            .expect("some uv");
        assert_eq!(f1.sprite_index, 1);

        let wrapped = select_flipbook_frame(&flipbook, &atlas, None, Some("idle"), 12)
            .expect("idle tick 12")
            .expect("some uv");
        assert_eq!(wrapped.sprite_index, 0);

        let jump_state = FlipbookState {
            start_tick: 20,
            clip_hash: tethys_sim::flipbook_clip_id("jump"),
            flags: 0,
        };
        let j0 = select_flipbook_frame(&flipbook, &atlas, Some(jump_state), Some("idle"), 20)
            .expect("jump tick 20")
            .expect("some uv");
        assert_eq!(j0.sprite_index, 2);

        let j_clamped =
            select_flipbook_frame(&flipbook, &atlas, Some(jump_state), Some("idle"), 200)
                .expect("jump tick 200")
                .expect("some uv");
        assert_eq!(j_clamped.sprite_index, 3);
    }

    #[test]
    fn screenshot_flipbook_rejects_duplicate_clip_hashes() {
        let (atlas, mut flipbook) = sample_atlas_and_flipbook();
        flipbook.tags.push(FlipbookTag {
            name: " idle ".to_owned(),
            direction: "forward".to_owned(),
            looping: true,
            frames: vec![FlipbookFrame {
                sprite_index: 0,
                duration_ms: 100,
                duration_ticks_60hz: 6,
            }],
        });

        let err = select_flipbook_frame(&flipbook, &atlas, None, Some("idle"), 0)
            .expect_err("colliding clip hashes must be rejected");
        assert!(
            err.to_string()
                .contains("duplicate 32-bit flipbook clip hash")
        );
    }

    fn make_static_summary(
        name: &str,
        shape: ColliderShapeSummary,
        pos: [f32; 3],
        rot: Quat,
        half_extents: [f32; 3],
    ) -> SceneColliderSummary {
        SceneColliderSummary {
            entity_name: name.to_owned(),
            entity_index: 1,
            entity_generation: 1,
            shape,
            half_extents,
            local_offset: [0.0; 3],
            world_position: pos,
            world_rotation: rot.to_array(),
            flags: ColliderFlags::STATIC,
            is_static: true,
            is_sensor: false,
            is_one_way: false,
            collision_groups: u32::MAX,
            collision_mask: u32::MAX,
        }
    }

    #[test]
    fn fallback_navmesh_hash_includes_static_colliders_3d_topology() {
        let mut b1 = StaticColliderSet3D::builder();
        b1.add_collider(StaticColliderSpec3D::cuboid(
            Vec3::new(0.0, -0.5, 0.0),
            Vec3::new(6.0, 0.5, 6.0),
        ));
        let set1 = b1.build().expect("set1");

        let mut b2 = StaticColliderSet3D::builder();
        b2.add_collider(StaticColliderSpec3D::cuboid(
            Vec3::new(0.0, -0.5, 0.0),
            Vec3::new(6.0, 0.5, 6.0),
        ));
        b2.add_collider(StaticColliderSpec3D::cuboid(
            Vec3::new(1.5, 0.5, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
        ));
        let set2 = b2.build().expect("set2");

        let hash_none =
            hash_fallback_navmesh_inputs(WorldProfile::Full3D, PhysicsPlane::XZ, &[], None);
        let hash_set1 =
            hash_fallback_navmesh_inputs(WorldProfile::Full3D, PhysicsPlane::XZ, &[], Some(&set1));
        let hash_set2 =
            hash_fallback_navmesh_inputs(WorldProfile::Full3D, PhysicsPlane::XZ, &[], Some(&set2));

        assert_ne!(hash_none, hash_set1, "None vs Some(set1) must differ");
        assert_ne!(
            hash_set1, hash_set2,
            "distinct StaticColliderSet3D topologies must produce distinct fallback cache hashes"
        );

        let require_lavapipe = std::env::var("TETHYS_REQUIRE_LAVAPIPE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let engine = OffscreenScreenshotEngine::new_with_preference(
            64,
            64,
            AdapterPreference::SoftwareFallback,
        );
        let Ok(mut engine) = engine else {
            assert!(
                !require_lavapipe,
                "TETHYS_REQUIRE_LAVAPIPE=1 requires software adapter for cache invalidation test"
            );
            return;
        };

        let segs1 = engine.collect_navmesh_overlay_segments(
            None,
            &[],
            WorldProfile::Full3D,
            PhysicsPlane::XZ,
            &[],
            Some(&set1),
        );
        assert_eq!(engine.navmesh_cache_rebuilds(), 1);
        assert!(!segs1.is_empty());

        // Same StaticColliderSet3D must hit the cache (no rebuild).
        let _ = engine.collect_navmesh_overlay_segments(
            None,
            &[],
            WorldProfile::Full3D,
            PhysicsPlane::XZ,
            &[],
            Some(&set1),
        );
        assert_eq!(engine.navmesh_cache_rebuilds(), 1);

        // Switching to a different StaticColliderSet3D must invalidate and rebuild once.
        let segs2 = engine.collect_navmesh_overlay_segments(
            None,
            &[],
            WorldProfile::Full3D,
            PhysicsPlane::XZ,
            &[],
            Some(&set2),
        );
        assert_eq!(
            engine.navmesh_cache_rebuilds(),
            2,
            "changing static_colliders_3d must invalidate Full3D fallback navmesh cache"
        );
        assert_ne!(segs1, segs2);
    }

    #[test]
    fn fallback_navmesh_2d_projection_matches_bootstrap_rules() {
        // 1. Rotated 2D cuboid on XY plane preserves in-plane rotation matching `decompose_quat_2d`.
        let rot_z = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
        let unrotated_wall = make_static_summary(
            "wall",
            ColliderShapeSummary::Cuboid,
            [0.0, 0.0, 0.0],
            Quat::IDENTITY,
            [2.0, 0.5, 0.5],
        );
        let rotated_wall = make_static_summary(
            "wall",
            ColliderShapeSummary::Cuboid,
            [0.0, 0.0, 0.0],
            rot_z,
            [2.0, 0.5, 0.5],
        );
        let set_unrot = build_fallback_static_set_2d(PhysicsPlane::XY, &[unrotated_wall])
            .expect("unrotated set");
        let set_rot =
            build_fallback_static_set_2d(PhysicsPlane::XY, &[rotated_wall]).expect("rotated set");
        assert_ne!(
            set_unrot.topology_hash(),
            set_rot.topology_hash(),
            "rotated 2D cuboid must not drop its in-plane rotation"
        );
        let (expected_rot2d, _) = decompose_quat_2d(rot_z, PhysicsPlane::XY).expect("decompose");
        let mut expected_builder = StaticColliderSet2D::builder();
        expected_builder.add_collider(
            StaticColliderSpec2D::cuboid(Vec2::ZERO, Vec2::new(2.0, 0.5))
                .with_rotation(expected_rot2d),
        );
        let expected_set = expected_builder.build().expect("expected rotated set");
        assert_eq!(set_rot.topology_hash(), expected_set.topology_hash());

        // 2. On XZ plane:
        //    - CapsuleY pillar projects to Ball(radius = half_extents[0]) with Rotation2D::IDENTITY.
        //    - 2D-authored Cuboid with half_extents = [hx, hy, 0.0] falls back to hy.
        let rot_y = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
        let xz_pillar = make_static_summary(
            "pillar",
            ColliderShapeSummary::CapsuleY,
            [2.0, 1.0, -1.5],
            rot_y,
            [0.6, 2.0, 0.6],
        );
        let xz_2d_cuboid = make_static_summary(
            "flat_box",
            ColliderShapeSummary::Cuboid,
            [-2.0, 0.0, 1.0],
            rot_y,
            [1.5, 0.75, 0.0],
        );
        let set_xz = build_fallback_static_set_2d(
            PhysicsPlane::XZ,
            &[xz_pillar.clone(), xz_2d_cuboid.clone()],
        )
        .expect("xz set");

        let (expected_xz_rot, _) = decompose_quat_2d(rot_y, PhysicsPlane::XZ).expect("decompose");
        let mut expected_xz_builder = StaticColliderSet2D::builder();
        expected_xz_builder.add_collider(
            StaticColliderSpec2D::ball(Vec2::new(2.0, -1.5), 0.6)
                .with_rotation(Rotation2D::IDENTITY),
        );
        expected_xz_builder.add_collider(
            StaticColliderSpec2D::cuboid(Vec2::new(-2.0, 1.0), Vec2::new(1.5, 0.75))
                .with_rotation(expected_xz_rot),
        );
        let expected_xz_set = expected_xz_builder.build().expect("expected xz set");
        assert_eq!(
            set_xz.topology_hash(),
            expected_xz_set.topology_hash(),
            "XZ CapsuleY pillar and [hx, hy, 0] cuboid must match bootstrap build_static_spec_2d"
        );

        let fallback_edges = build_fallback_navmesh_edges(
            WorldProfile::Hd2D,
            PhysicsPlane::XZ,
            &[xz_pillar, xz_2d_cuboid],
            None,
        );
        let expected_grid = NavGrid2D::from_static_colliders(
            &expected_xz_set,
            NavGrid2DConfig {
                plane: PhysicsPlane::XZ,
                ..NavGrid2DConfig::default()
            },
        )
        .expect("expected grid");
        let expected_edges: Vec<NavmeshOverlaySegment> = expected_grid
            .debug_edges()
            .into_iter()
            .take(MAX_NAVMESH_OVERLAY_SEGMENTS)
            .map(|(a, b)| NavmeshOverlaySegment::edge(a, b))
            .collect();
        assert!(!fallback_edges.is_empty());
        assert_eq!(fallback_edges, expected_edges);
    }
}
