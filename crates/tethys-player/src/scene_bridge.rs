//! GPU scene & Argus debug overlay bridge ([`SceneRenderBridge`], [`DebugToggles`],
//! [`RenderSceneContext`]) connecting reconstructed or live ECS worlds to
//! [`tethys_render::ForwardPlusPipeline`] with bounded content-addressed GPU asset caches and
//! collider-proxy fallback synthesis.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use tethys_argus::{ColliderShapeSummary, SceneColliderSummary, SceneGeometrySummary};
use tethys_assets::{
    AssetCatalog, AssetManifest, CookedAtlas, CookedFlipbook, CookedMesh, CookedMeshSdf,
    TextureColorSpace, decode_ktx2_zstd_to_uncompressed, normalize_and_validate_asset_path,
};
use tethys_core::math::{Mat4, Quat, Vec3, canonicalize_zero_f32};
use tethys_core::{Handle, StateHash};
use tethys_ecs::{EntityId, World};
use tethys_render::{
    AlphaMode, ArgusOverlayInput, ArgusOverlayKind, BillboardMode, CachedGpuTexture,
    CameraProjectionMode, ColliderOverlayCategory, ColliderOverlayItem, ColliderOverlayShape,
    CompiledShaderArtifact, DEFAULT_MAX_CACHED_MATERIALS, DebugView, DirectionalLight,
    Entity3DBindingInput, ForwardPlusPipeline, FrameCounters, Gi3dConfig, Gi3dMode, Gi3dPass,
    Gi3dProbeGrid, GpuResourceRegistry, MAX_NAVMESH_OVERLAY_SEGMENTS, MaterialTag, MeshTag,
    NavmeshOverlaySegment, PresentationAuxInputs, PresentationExtractor, RadianceCascades2DConfig,
    RenderCamera, RenderDevice, RenderEnvironment, RenderMaterial, RenderProfile, SdfTag,
    SetOfMarkTable, SetOfMarkTarget, ShaderPipelineProfile, ShaderTag, Shared3DAssetCache,
    Shared3DAssetResolver, SpriteCardInstance, TemporalUpscalerMode, TextureTag, TsrConfig,
    VelocityOverlayItem, WorldCameraPolicy, build_collider_proxy_cooked_mesh, decompose_signed_trs,
    populate_3d_world_aux_with_shaders, resolve_active_camera_3d, resolve_safe_cooked_path,
    touch_lru,
};
use tethys_scene::{CameraProjection, CameraSpec, EntityAssetBindings, EnvironmentSpec};
use tethys_sim::{
    CharacterController2D, CharacterController3D, Collider, ColliderFlags, ColliderShapeKind,
    FlipbookState, GlobalTransform3D, NavRuntimeState, NavWorld, PhysicsPlane, RigidBody, SimClock,
    SimWorld, StaticColliderSet3D, StaticColliderSpec3D, Transform3D, UiTree, WorldProfile,
};

use crate::error::{PlayerError, PlayerResult};

/// Maximum number of content-addressed GPU meshes retained in [`SceneRenderBridge`].
pub const MAX_CACHED_GPU_MESHES: usize = 128;

/// Maximum number of content-addressed GPU textures retained in [`SceneRenderBridge`].
pub const MAX_CACHED_GPU_TEXTURES: usize = 128;

/// Maximum number of content-addressed GPU mesh SDFs retained in [`SceneRenderBridge`].
pub const MAX_CACHED_GPU_SDFS: usize = 128;

/// Maximum estimated uploaded GPU asset VRAM retained before LRU eviction (`128 MiB`).
pub const MAX_CACHED_VRAM_BYTES: u64 = 128 * 1024 * 1024;

/// Default fallback half-extent (in meters) used for Set-of-Mark anchor AABBs on entities that
/// have neither a bound visual asset nor a collider.
const DEFAULT_ANCHOR_HALF_EXTENT_M: f32 = 0.25;

/// Minimum non-zero linear speed (m/s) required to emit a [`VelocityOverlayItem`].
const MIN_VELOCITY_OVERLAY_LEN: f32 = 1e-4;

/// Interactive visualization and Argus diagnostic overlay toggles controlled by the player UI or
/// hotkeys.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DebugToggles {
    /// Draw color-coded collider wireframes (static green, dynamic cyan, trigger yellow).
    pub show_colliders: bool,
    /// Draw entity linear velocity arrows.
    pub show_velocity: bool,
    /// Draw post-cull Set-of-Mark bounding boxes and numeric entity badges.
    pub show_set_of_mark: bool,
    /// Draw navigation mesh wireframe edges and active [`tethys_sim::NavAgent`] paths.
    pub show_navmesh: bool,
    /// Active visual inspection mode (`Final`, `Albedo`, `Normals`, `Depth`, `MotionVectors`,
    /// `ReactiveMask`).
    pub debug_view: DebugView,
    /// Show the performance & telemetry HUD metrics readout.
    pub show_metrics: bool,
    /// Enable the 100% MIT Temporal Super-Resolution (`MitTsr`) upscaler on non-`Pure2D` scenes.
    pub tsr_enabled: bool,
}

impl Default for DebugToggles {
    fn default() -> Self {
        Self {
            show_colliders: false,
            show_velocity: false,
            show_set_of_mark: false,
            show_navmesh: false,
            debug_view: DebugView::Final,
            show_metrics: true,
            tsr_enabled: false,
        }
    }
}

impl DebugToggles {
    /// Returns the deterministic set of active [`ArgusOverlayKind`] layers enabled by `self`.
    #[must_use]
    pub fn active_overlay_kinds(&self) -> BTreeSet<ArgusOverlayKind> {
        let mut set = BTreeSet::new();
        if self.show_colliders {
            set.insert(ArgusOverlayKind::Colliders);
        }
        if self.show_velocity {
            set.insert(ArgusOverlayKind::Velocities);
        }
        if self.show_set_of_mark {
            set.insert(ArgusOverlayKind::SetOfMark);
        }
        if self.show_navmesh {
            set.insert(ArgusOverlayKind::Navmesh);
        }
        set
    }
}

/// Borrowed scene-level presentation metadata handed to [`SceneRenderBridge`] each frame.
#[derive(Clone, Copy, Debug)]
pub struct RenderSceneContext<'a> {
    /// Declarative scene camera specification.
    pub camera_spec: &'a CameraSpec,
    /// Declarative scene lighting and backdrop environment specification.
    pub environment: &'a EnvironmentSpec,
    /// Active simulation dimensionality profile (`Pure2D`, `Side25D`, `Hd2D`, `Full3D`).
    pub world_profile: WorldProfile,
    /// Active 2D physics projection plane (`XY` or `XZ`).
    pub physics_plane: PhysicsPlane,
    /// Resolved entity-name -> [`EntityAssetBindings`] map for the active scene.
    pub entity_assets: &'a BTreeMap<String, EntityAssetBindings>,
    /// Frame-0 scene geometry summary (used for `.tcol` static colliders lacking ECS rows).
    pub geometry: &'a SceneGeometrySummary,
    /// Runtime-only published [`AssetCatalog`] snapshot (zero ingest).
    pub catalog: &'a AssetCatalog,
    /// Optional headless [`UiTree`] for in-game HUD compositing (`DebugView::Final`).
    pub ui_tree: Option<&'a UiTree>,
    /// Physical-to-logical UI scale factor (`>= 0.25`, default `1.0`).
    pub scale_factor: f32,
    /// Optional immutable navigation world for [`ArgusOverlayKind::Navmesh`] debug wireframes.
    pub nav_world: Option<&'a NavWorld>,
    /// Optional live navigation runtime state for active [`tethys_sim::NavAgent`] path polylines.
    pub nav_runtime: Option<&'a NavRuntimeState>,
}

/// Converts and validates a declarative [`CameraSpec`] into a canonical [`RenderCamera`] for the
/// given physical `resolution` and `world_profile` (enabling orthographic pixel-snapping under
/// [`WorldProfile::Pure2D`]).
pub fn build_render_camera(
    base: &CameraSpec,
    resolution: [u32; 2],
    world_profile: WorldProfile,
) -> PlayerResult<RenderCamera> {
    if resolution[0] == 0 || resolution[1] == 0 {
        return Err(PlayerError::Config {
            reason: format!(
                "render target dimensions must be non-zero (got {}x{})",
                resolution[0], resolution[1]
            ),
        });
    }

    let mut spec = base.clone();
    spec.canonicalize();
    spec.validate("/camera")?;

    let projection = match spec.projection {
        CameraProjection::Perspective => {
            let fov_deg = spec.fov_deg.unwrap_or(60.0);
            if !fov_deg.is_finite() || fov_deg <= 0.0 || fov_deg >= 180.0 {
                return Err(PlayerError::Config {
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
                return Err(PlayerError::Config {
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

    render_camera.validate()?;
    let _ = render_camera.compute_camera_matrices(resolution, world_profile)?;
    Ok(render_camera)
}

pub use tethys_render::ResolvedSpriteUv;

/// Validates that every tag in `flipbook.tags` hashes to a non-zero, strictly distinct 32-bit
/// [`tethys_sim::flipbook_clip_id`] identifier.
///
/// Returns `Err(PlayerError::Config)` if any tag produces `0` or if two tags collide on the same
/// 32-bit clip hash so runtime playback never silently picks the wrong tag.
pub fn validate_flipbook_clip_hashes(flipbook: &CookedFlipbook) -> PlayerResult<()> {
    tethys_render::validate_flipbook_clip_hashes(flipbook).map_err(|err| PlayerError::Config {
        reason: err.to_string(),
    })
}

/// Pure, phase-anchored flipbook frame resolver over `(flipbook, atlas, flipbook_state, anim_clip,
/// tick)`.
///
/// Rejects flipbooks with duplicate 32-bit clip hashes via [`validate_flipbook_clip_hashes`].
pub fn select_flipbook_frame(
    flipbook: &CookedFlipbook,
    atlas: &CookedAtlas,
    flipbook_state: Option<FlipbookState>,
    anim_clip: Option<&str>,
    tick: u64,
) -> PlayerResult<Option<ResolvedSpriteUv>> {
    tethys_render::select_flipbook_frame(flipbook, atlas, flipbook_state, anim_clip, tick).map_err(
        |err| PlayerError::Config {
            reason: err.to_string(),
        },
    )
}

/// Deterministically resolves the active sprite/flipbook UV rectangle and frame dimensions for
/// `entity` from a read-only [`World`] snapshot at the world's current [`SimClock`] tick.
///
/// Asset lookup resolves `bindings.flipbook.as_deref().or(bindings.sprite.as_deref())`, enforces
/// safe path containment under `catalog.project_root()`, and validates distinct 32-bit flipbook
/// clip hashes.
pub fn resolve_flipbook_uv_for_entity(
    world: &World,
    entity: EntityId,
    catalog: &AssetCatalog,
    bindings: &EntityAssetBindings,
) -> PlayerResult<Option<ResolvedSpriteUv>> {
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
) -> PlayerResult<Option<ResolvedSpriteUv>> {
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
            resolve_safe_cooked_path(root, &norm_fb).ok_or_else(|| PlayerError::PathEscape {
                path: norm_fb.clone(),
                reason:
                    "cooked flipbook artifact path could not be safely resolved inside project root"
                        .to_owned(),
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
            resolve_safe_cooked_path(root, &norm_atlas).ok_or_else(|| PlayerError::PathEscape {
                path: norm_atlas.clone(),
                reason:
                    "cooked atlas artifact path could not be safely resolved inside project root"
                        .to_owned(),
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
            resolve_safe_cooked_path(root, &norm_atlas).ok_or_else(|| PlayerError::PathEscape {
                path: norm_atlas.clone(),
                reason:
                    "cooked atlas artifact path could not be safely resolved inside project root"
                        .to_owned(),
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
    nav_world_ptr: usize,
    topology_hash: StateHash,
    static_edges: Vec<NavmeshOverlaySegment>,
}

/// Persistent GPU scene & Argus debug overlay bridge owning [`ForwardPlusPipeline`],
/// [`GpuResourceRegistry`], built-in proxy materials, bounded LRU GPU asset caches, and reusable
/// per-frame extraction scratch buffers.
#[derive(Debug)]
pub struct SceneRenderBridge {
    pipeline: ForwardPlusPipeline,
    registry: GpuResourceRegistry,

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

    // Optional explicit 3D static collider set override (takes precedence over geometry summary).
    static_colliders_3d_override: Option<Arc<StaticColliderSet3D>>,

    // Cross-frame cache for static navmesh wireframe edges (rebuilt only on NavWorld change).
    cached_navmesh_edges: Option<CachedNavmeshEdges>,
    navmesh_cache_rebuilds: u64,

    // Lightweight per-frame read-only inspection snapshots.
    last_resolved_camera: Option<RenderCamera>,
    last_joint_palettes: Vec<Mat4>,
    last_punctual_light_count: usize,

    // Reusable per-frame transient scratch buffers (cleared on every discontinuity & frame).
    scratch_protected_meshes: BTreeSet<String>,
    scratch_collider_items: Vec<ColliderOverlayItem>,
    scratch_velocity_items: Vec<VelocityOverlayItem>,
    scratch_som_targets: Vec<SetOfMarkTarget>,
    scratch_navmesh_segments: Vec<NavmeshOverlaySegment>,
    scratch_proxy_local_offsets: BTreeMap<EntityId, [f32; 3]>,
    scratch_ecs_collider_entities: BTreeSet<EntityId>,
    scratch_ecs_collider_names: BTreeSet<String>,

    tsr_config: TsrConfig,
    last_discontinuity_generation: u64,
}

impl SceneRenderBridge {
    /// Initializes [`ForwardPlusPipeline`], [`GpuResourceRegistry`], and built-in default and
    /// collider-proxy PBR materials for `target_format`.
    pub fn new(device: &RenderDevice, target_format: wgpu::TextureFormat) -> PlayerResult<Self> {
        let pipeline = ForwardPlusPipeline::new(device, target_format)?;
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

        Ok(Self {
            pipeline,
            registry,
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
            static_colliders_3d_override: None,
            cached_navmesh_edges: None,
            navmesh_cache_rebuilds: 0,
            last_resolved_camera: None,
            last_joint_palettes: Vec::new(),
            last_punctual_light_count: 0,
            scratch_protected_meshes: BTreeSet::new(),
            scratch_collider_items: Vec::new(),
            scratch_velocity_items: Vec::new(),
            scratch_som_targets: Vec::new(),
            scratch_navmesh_segments: Vec::new(),
            scratch_proxy_local_offsets: BTreeMap::new(),
            scratch_ecs_collider_entities: BTreeSet::new(),
            scratch_ecs_collider_names: BTreeSet::new(),
            tsr_config: TsrConfig::default(),
            last_discontinuity_generation: 0,
        })
    }

    /// Returns the number of times static navmesh overlay edges were rebuilt in this bridge.
    #[must_use]
    pub const fn navmesh_cache_rebuild_count(&self) -> u64 {
        self.navmesh_cache_rebuilds
    }

    /// Returns the configured [`TsrConfig`] used whenever [`DebugToggles::tsr_enabled`] activates
    /// [`TemporalUpscalerMode::MitTsr`].
    #[must_use]
    pub const fn tsr_config(&self) -> TsrConfig {
        self.tsr_config
    }

    /// Returns the active [`TemporalUpscalerMode`] currently configured on the underlying
    /// [`ForwardPlusPipeline`].
    #[must_use]
    pub const fn temporal_upscaler_mode(&self) -> TemporalUpscalerMode {
        self.pipeline.temporal_upscaler_mode()
    }

    /// Updates the validated [`TsrConfig`] used when [`DebugToggles::tsr_enabled`] is active.
    ///
    /// If the pipeline is currently in [`TemporalUpscalerMode::MitTsr`], the new configuration is
    /// immediately propagated to [`ForwardPlusPipeline::set_temporal_upscaler_mode`].
    pub fn set_tsr_config(&mut self, config: TsrConfig) -> PlayerResult<()> {
        let canon = config.canonicalized();
        canon.validate()?;
        self.tsr_config = canon;
        if matches!(
            self.pipeline.temporal_upscaler_mode(),
            TemporalUpscalerMode::MitTsr(_)
        ) {
            self.pipeline
                .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(canon))?;
        }
        Ok(())
    }

    /// Returns the active [`RadianceCascades2DConfig`] currently configured on the underlying
    /// [`ForwardPlusPipeline`].
    #[must_use]
    pub const fn radiance_cascades_2d_config(&self) -> RadianceCascades2DConfig {
        self.pipeline.radiance_cascades_2d_config()
    }

    /// Updates the validated [`RadianceCascades2DConfig`] on the underlying
    /// [`ForwardPlusPipeline`].
    pub fn set_radiance_cascades_2d_config(
        &mut self,
        config: RadianceCascades2DConfig,
    ) -> PlayerResult<()> {
        self.pipeline.set_radiance_cascades_2d_config(config)?;
        Ok(())
    }

    /// Returns the active [`Gi3dConfig`] currently configured on the underlying
    /// [`ForwardPlusPipeline`].
    #[must_use]
    pub const fn gi3d_config(&self) -> Gi3dConfig {
        self.pipeline.gi3d_config()
    }

    /// Updates the validated [`Gi3dConfig`] on the underlying [`ForwardPlusPipeline`].
    pub fn set_gi3d_config(&mut self, config: Gi3dConfig) -> PlayerResult<()> {
        self.pipeline.set_gi3d_config(config)?;
        Ok(())
    }

    /// Returns the currently placed [`Gi3dProbeGrid`] cached in [`ForwardPlusPipeline`], if any.
    #[must_use]
    pub fn gi3d_probe_grid(&self) -> Option<&Gi3dProbeGrid> {
        self.pipeline.gi3d_probe_grid()
    }

    /// Returns a read-only reference to the underlying [`Gi3dPass`].
    #[must_use]
    pub fn gi3d_pass(&self) -> &Gi3dPass {
        self.pipeline.gi3d_pass()
    }

    /// Sets or clears an explicit 3D [`StaticColliderSet3D`] override used for GI3D probe
    /// placement during [`Self::render_world_to_target`] and [`Self::render_sim_to_target`].
    pub fn set_static_colliders_3d(&mut self, static_colliders: Option<Arc<StaticColliderSet3D>>) {
        self.static_colliders_3d_override = static_colliders;
    }

    /// Returns the number of cached content-addressed GPU mesh SDFs currently resident in the
    /// global SDF slab.
    #[must_use]
    pub fn cached_sdf_count(&self) -> usize {
        self.asset_cache.cached_sdf_count()
    }

    /// Returns the active [`Handle<SdfTag>`] currently uploaded for `asset_id`, if any.
    #[must_use]
    pub fn cached_sdf_handle(&self, asset_id: &str) -> Option<Handle<SdfTag>> {
        self.asset_cache.cached_sdf_handle(asset_id)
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

    /// Unloads every cached GPU mesh SDF in this bridge, returning SDF slab VRAM back to baseline.
    pub fn clear_cached_sdfs(&mut self) -> usize {
        self.asset_cache.clear_sdfs(&mut self.registry)
    }

    /// Applies an asynchronous [`CookedMeshSdf`] completion only if `asset_id` is still active in
    /// `active_scene_assets`, present in `catalog` with matching `expected_content_hash`, and
    /// advertises a `"sdf"` cooked artifact. Stale completions for evicted, unloaded, or superseded
    /// assets are cleanly ignored (`Ok(None)`).
    pub fn apply_async_sdf_completion(
        &mut self,
        device: &RenderDevice,
        catalog: &AssetCatalog,
        asset_id: &str,
        expected_content_hash: &str,
        active_scene_assets: &BTreeSet<String>,
        sdf: &CookedMeshSdf,
    ) -> PlayerResult<Option<Handle<SdfTag>>> {
        Ok(self.asset_cache.apply_async_sdf_completion(
            device,
            &mut self.registry,
            catalog,
            asset_id,
            expected_content_hash,
            active_scene_assets,
            sdf,
            self.pipeline.gi3d_config().mode,
        )?)
    }

    /// Evicts pooled transient render-graph targets on swapchain or viewport resize.
    #[inline]
    pub fn on_surface_resize(&mut self) {
        self.pipeline.on_surface_resize();
    }

    /// Transactionally validates and hot-reloads a precompiled [`CompiledShaderArtifact`] (pure
    /// WGSL only; zero `slang-compiler` or `libslang` dependency) into [`GpuResourceRegistry`] and
    /// [`ForwardPlusPipeline`] inside a `wgpu::ErrorFilter::Validation` error scope.
    ///
    /// On failure, returns `Err(PlayerError::Render(_))` while leaving the previous active shader
    /// generation and cached custom pipeline 100% intact.
    pub fn hot_reload_shader_artifact(
        &mut self,
        device: &RenderDevice,
        artifact: &CompiledShaderArtifact,
    ) -> PlayerResult<(Handle<ShaderTag>, u32)> {
        let reloaded = self.pipeline.stage_and_hot_reload_custom_shader(
            device,
            &mut self.registry,
            artifact,
        )?;
        self.pipeline.reset_temporal_history();
        Ok(reloaded)
    }

    /// Synchronizes a map of precompiled [`CompiledShaderArtifact`]s into this bridge, skipping
    /// any shader whose registered `content_hash` already matches the active GPU module and
    /// unloading any previously registered custom shader absent from `compiled` (or no longer
    /// using [`ShaderPipelineProfile::ForwardMesh`]) so removed shaders immediately revert
    /// entities back to the built-in Forward+ pipeline.
    pub fn sync_compiled_shaders(
        &mut self,
        device: &RenderDevice,
        compiled: &BTreeMap<String, CompiledShaderArtifact>,
    ) -> PlayerResult<()> {
        let mut active_keys = BTreeSet::new();
        for (path, artifact) in compiled {
            if artifact.profile != ShaderPipelineProfile::ForwardMesh {
                continue;
            }
            active_keys.insert(path.clone());
            if let Some(existing) = self.registry.custom_shader_handle(path)
                && self
                    .registry
                    .custom_shader(existing)
                    .is_some_and(|reg| reg.content_hash == artifact.content_hash)
            {
                continue;
            }
            let _ = self.hot_reload_shader_artifact(device, artifact)?;
        }

        let stale_paths: Vec<String> = self
            .registry
            .custom_shader_paths()
            .keys()
            .filter(|path| !active_keys.contains(*path))
            .cloned()
            .collect();
        let mut unloaded_any = false;
        for stale_path in stale_paths {
            if self.registry.unload_custom_shader_by_path(&stale_path) {
                unloaded_any = true;
            }
        }
        if unloaded_any {
            self.pipeline.reset_temporal_history();
        }

        Ok(())
    }

    /// Returns the number of cached custom shader render pipelines currently retained by
    /// [`ForwardPlusPipeline`].
    #[must_use]
    pub fn custom_pipeline_cache_len(&self) -> usize {
        self.pipeline.custom_pipeline_cache_len()
    }

    /// Returns the deterministic path-to-handle map of all registered precompiled custom shaders.
    #[must_use]
    pub fn custom_shader_handles(&self) -> &BTreeMap<String, Handle<ShaderTag>> {
        self.registry.custom_shader_paths()
    }

    /// Returns the active hot-reload generation counter (`>= 1`) for a registered custom shader
    /// path, if present.
    #[must_use]
    pub fn custom_shader_generation(&self, path: &str) -> Option<u32> {
        self.registry.custom_shader_generation(path)
    }

    /// Evicts transient entity-specific proxy/draw caches and resets GPU temporal history cleanly
    /// on a timeline discontinuity (pause, scrub, step-back, take-control, replay load, or
    /// ChangeSet transition) without dropping reusable content-addressed cooked GPU assets.
    pub fn on_timeline_discontinuity(&mut self) {
        self.pipeline.reset_temporal_history();
        self.scratch_protected_meshes.clear();
        self.asset_cache.clear_frame_protections();
        self.scratch_collider_items.clear();
        self.scratch_velocity_items.clear();
        self.scratch_som_targets.clear();
        self.scratch_navmesh_segments.clear();
        self.scratch_proxy_local_offsets.clear();
        self.scratch_ecs_collider_entities.clear();
        self.scratch_ecs_collider_names.clear();
    }

    /// Synchronizes with a [`crate::PlayerSession::discontinuity_generation`] counter, invoking
    /// [`Self::on_timeline_discontinuity`] whenever the session's discontinuity generation has
    /// advanced.
    pub fn sync_discontinuity_generation(&mut self, generation: u64) {
        if generation != self.last_discontinuity_generation {
            self.on_timeline_discontinuity();
            self.last_discontinuity_generation = generation;
        }
    }

    /// Returns the estimated GPU VRAM bytes currently occupied by uploaded mesh and texture
    /// resources in [`GpuResourceRegistry`].
    #[must_use]
    pub fn uploaded_vram_bytes(&self) -> u64 {
        self.registry.uploaded_vram_bytes()
    }

    /// Returns the number of cached content-addressed GPU meshes (including collider proxies).
    #[must_use]
    pub fn cached_mesh_count(&self) -> usize {
        self.mesh_cache.len()
    }

    /// Returns the number of cached content-addressed GPU textures.
    #[must_use]
    pub fn cached_texture_count(&self) -> usize {
        self.asset_cache.cached_texture_count()
    }

    /// Returns the most recently resolved active [`RenderCamera`] (from ECS [`tethys_sim::Camera3D`]
    /// or scene fallback).
    #[must_use]
    pub const fn last_resolved_camera(&self) -> Option<RenderCamera> {
        self.last_resolved_camera
    }

    /// Returns the flat skeletal skinning matrix palette produced for the most recent rendered frame.
    #[must_use]
    pub fn last_joint_palettes(&self) -> &[Mat4] {
        &self.last_joint_palettes
    }

    /// Returns the number of active [`tethys_sim::PointLight`] instances extracted on the most
    /// recent rendered frame.
    #[must_use]
    pub const fn last_punctual_light_count(&self) -> usize {
        self.last_punctual_light_count
    }

    /// Renders a live [`SimWorld`] (with interpolated `alpha`) into the externally managed target
    /// texture/view, using [`PresentationExtractor::extract_with_aux`] and
    /// [`ForwardPlusPipeline::render_to_target_with_overlays`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_sim_to_target(
        &mut self,
        device: &RenderDevice,
        sim: &SimWorld,
        scene_ctx: &RenderSceneContext<'_>,
        extractor: &mut PresentationExtractor,
        alpha: f32,
        toggles: &DebugToggles,
        target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> PlayerResult<(FrameCounters, SetOfMarkTable)> {
        let tick = sim.tick()?;
        let sim_static_3d = sim.backend_3d().map(|b| Arc::clone(b.static_set()));
        let aux = self.prepare_aux_and_overlays(
            device,
            sim.world(),
            tick,
            scene_ctx,
            [width, height],
            toggles,
            sim_static_3d,
        )?;
        let mut frame = extractor.extract_with_aux(sim, alpha, &aux)?;
        self.apply_proxy_local_offsets(&mut frame);
        self.submit_frame_with_overlays(
            device,
            &frame,
            toggles,
            target_texture,
            target_view,
            width,
            height,
            format,
        )
    }

    /// Renders any read-only ECS [`World`] (either live `SimWorld::world()` with `alpha =
    /// accumulator / fixed_dt` or paused/scrubbed `scratch_world` with `alpha = 0.0`) into the
    /// externally managed target texture/view via [`PresentationExtractor::extract_from_world`]
    /// and [`ForwardPlusPipeline::render_to_target_with_overlays`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_world_to_target(
        &mut self,
        device: &RenderDevice,
        world: &World,
        scene_ctx: &RenderSceneContext<'_>,
        extractor: &mut PresentationExtractor,
        tick: u64,
        alpha: f32,
        toggles: &DebugToggles,
        target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> PlayerResult<(FrameCounters, SetOfMarkTable)> {
        let aux = self.prepare_aux_and_overlays(
            device,
            world,
            tick,
            scene_ctx,
            [width, height],
            toggles,
            None,
        )?;
        let mut frame = extractor.extract_from_world(
            world,
            tick,
            scene_ctx.world_profile,
            scene_ctx.physics_plane,
            scene_ctx.ui_tree,
            alpha,
            &aux,
        )?;
        self.apply_proxy_local_offsets(&mut frame);
        self.submit_frame_with_overlays(
            device,
            &frame,
            toggles,
            target_texture,
            target_view,
            width,
            height,
            format,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_aux_and_overlays(
        &mut self,
        device: &RenderDevice,
        world: &World,
        tick: u64,
        scene_ctx: &RenderSceneContext<'_>,
        resolution: [u32; 2],
        toggles: &DebugToggles,
        sim_static_3d: Option<Arc<StaticColliderSet3D>>,
    ) -> PlayerResult<PresentationAuxInputs> {
        let desired_upscaler_mode =
            if toggles.tsr_enabled && scene_ctx.world_profile != WorldProfile::Pure2D {
                TemporalUpscalerMode::MitTsr(self.tsr_config)
            } else {
                TemporalUpscalerMode::Passthrough
            };
        if self.pipeline.temporal_upscaler_mode() != desired_upscaler_mode {
            self.pipeline
                .set_temporal_upscaler_mode(desired_upscaler_mode)?;
        }

        let fallback_camera = if resolve_active_camera_3d(world).is_some() {
            RenderCamera::default()
        } else {
            build_render_camera(scene_ctx.camera_spec, resolution, scene_ctx.world_profile)?
        };

        let directional_light = if scene_ctx.world_profile == WorldProfile::Pure2D {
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

        let explicit_static_3d = self.static_colliders_3d_override.clone().or(sim_static_3d);
        let build_static_colliders_3d =
            scene_ctx.world_profile == WorldProfile::Full3D && explicit_static_3d.is_none();

        let mut aux = PresentationAuxInputs {
            camera: fallback_camera,
            environment: RenderEnvironment {
                ambient_color: scene_ctx.environment.ambient_color,
                ambient_intensity: scene_ctx.environment.ambient_intensity,
                clear_color: scene_ctx.environment.clear_color,
            },
            directional_light,
            render_profile: device.profile(),
            debug_view: toggles.debug_view,
            scale_factor: scene_ctx.scale_factor,
            static_colliders_3d: explicit_static_3d,
            ..PresentationAuxInputs::default()
        };

        self.scratch_protected_meshes.clear();
        self.asset_cache.clear_frame_protections();
        let gi3d_mode = self.pipeline.gi3d_config().mode;
        let sdf_gi_enabled = scene_ctx.world_profile == WorldProfile::Full3D
            && aux.render_profile != RenderProfile::WebLite
            && gi3d_mode != Gi3dMode::Disabled;
        if !sdf_gi_enabled && self.asset_cache.cached_sdf_count() > 0 {
            let _ = self.clear_cached_sdfs();
        }
        self.scratch_collider_items.clear();
        self.scratch_velocity_items.clear();
        self.scratch_som_targets.clear();
        self.scratch_navmesh_segments.clear();
        self.scratch_proxy_local_offsets.clear();
        self.scratch_ecs_collider_entities.clear();
        self.scratch_ecs_collider_names.clear();

        if toggles.show_navmesh {
            self.populate_navmesh_segments(scene_ctx.nav_world, scene_ctx.nav_runtime);
        }

        let static_by_name: BTreeMap<&str, &SceneColliderSummary> = scene_ctx
            .geometry
            .static_colliders
            .iter()
            .map(|s| (s.entity_name.as_str(), s))
            .collect();

        let mut sprite_sort_counter: u64 = 1;
        let mut mesh_3d_bindings: Vec<Entity3DBindingInput<'_>> = Vec::new();
        let mut entity_shader_paths: BTreeMap<EntityId, String> = BTreeMap::new();
        let mut static_collider_specs_3d: Vec<StaticColliderSpec3D> = Vec::new();
        let mut world_scale_by_name: BTreeMap<String, Vec3> = BTreeMap::new();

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

            if let Some(asset_bindings) = scene_ctx.entity_assets.get(&label) {
                if let Some(ref shader_path) = asset_bindings.shader {
                    entity_shader_paths.insert(entity, shader_path.clone());
                }
                if let Some(ref mesh_id) = asset_bindings.mesh
                    && let Some(cached) =
                        self.try_load_bound_mesh(device, scene_ctx.catalog, mesh_id)
                {
                    aux.mesh_handles.insert(entity, cached.handle);
                    aux.material_handles.insert(entity, self.mat_default);
                    let sdf_handle = self.asset_cache.try_load_bound_sdf(
                        device,
                        &mut self.registry,
                        scene_ctx.catalog,
                        mesh_id,
                        scene_ctx.world_profile,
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
                        device,
                        scene_ctx.catalog,
                        sprite_id,
                        flipbook_state,
                        asset_bindings.anim_clip.as_deref(),
                        tick,
                        scene_ctx.world_profile,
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
                            pixel_perfect: scene_ctx.world_profile == WorldProfile::Pure2D,
                            pixel_art_aa: scene_ctx.world_profile != WorldProfile::Pure2D,
                            cast_shadows: scene_ctx.world_profile != WorldProfile::Pure2D
                                && has_collider,
                            receive_shadows: scene_ctx.world_profile != WorldProfile::Pure2D,
                            lit: scene_ctx.world_profile != WorldProfile::Pure2D,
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
                self.scratch_ecs_collider_entities.insert(entity);
                self.scratch_ecs_collider_names.insert(label.clone());

                let category = classify_collider(col);
                let local_shape = collider_to_local_overlay_shape(col, shape_kind);
                let scaled_shape = collider_to_scaled_overlay_shape(col, shape_kind, abs_scale);
                let world_center = world_mat.transform_point3(Vec3::from_array(col.offset));

                if build_static_colliders_3d && col.is_static() {
                    static_collider_specs_3d.push(scaled_shape.to_static_spec_3d(
                        world_center,
                        world_rot,
                        Some(entity),
                        col.flags,
                        col.collision_groups,
                        col.collision_mask,
                    ));
                }

                self.scratch_collider_items.push(ColliderOverlayItem {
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

                if bound_mesh_bounds.is_none() && bound_sprite_bounds.is_none() {
                    let proxy = self.get_or_upload_proxy_mesh(device, local_shape)?;
                    aux.mesh_handles.insert(entity, proxy.handle);
                    aux.material_handles
                        .insert(entity, self.material_for_category(category));
                    if col.offset != [0.0, 0.0, 0.0] {
                        self.scratch_proxy_local_offsets.insert(entity, col.offset);
                    }
                    if let Some(asset_bindings) = scene_ctx.entity_assets.get(&label)
                        && asset_bindings
                            .shader
                            .as_deref()
                            .is_some_and(|p| self.registry.custom_shader_handle(p).is_some())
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
            } else if let Some(summary) = static_by_name.get(label.as_str()) {
                let summary_shape = summary_to_overlay_shape(summary);
                let summary_rot = decode_unit_quat(summary.world_rotation);
                let summary_center = Vec3::from_array(summary.world_position);
                collider_world_aabb = Some(compute_collider_world_aabb(
                    summary_center,
                    summary_rot,
                    summary_shape,
                ));
            }

            if let Some(vel) = resolve_entity_velocity(world, entity, scene_ctx.physics_plane)? {
                self.scratch_velocity_items.push(VelocityOverlayItem::new(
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

            self.scratch_som_targets.push(SetOfMarkTarget {
                entity_id: entity,
                label,
                world_aabb_min: aabb_min,
                world_aabb_max: aabb_max,
            });
        }

        // Fallback to Frame-0 `SceneGeometrySummary::static_colliders` ONLY for cooked `.tcol`
        // static colliders without an ECS `Collider` row.
        for summary in &scene_ctx.geometry.static_colliders {
            if self
                .scratch_ecs_collider_entities
                .contains(&summary.entity_id())
                || self
                    .scratch_ecs_collider_names
                    .contains(&summary.entity_name)
            {
                continue;
            }
            let category = if summary.is_sensor {
                ColliderOverlayCategory::Trigger
            } else if summary.is_static {
                ColliderOverlayCategory::Static
            } else {
                ColliderOverlayCategory::Dynamic
            };
            let rot = decode_unit_quat(summary.world_rotation);
            let shape = summary_to_overlay_shape(summary);
            self.scratch_collider_items.push(ColliderOverlayItem {
                world_position: canonical_arr3(summary.world_position),
                world_rotation: canonical_quat_arr(rot),
                shape,
                category,
            });
            if build_static_colliders_3d && summary.is_static {
                static_collider_specs_3d.push(hydrate_static_collider_spec_from_summary(
                    summary,
                    rot,
                    shape,
                    scene_ctx.entity_assets.get(&summary.entity_name),
                    world_scale_by_name
                        .get(&summary.entity_name)
                        .copied()
                        .unwrap_or(Vec3::ONE),
                    scene_ctx.catalog,
                ));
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

        // Reclaim any cached GPU SDF whose asset was removed from the live `AssetCatalog` or
        // reverted to a `Preview` manifest lacking `"sdf"`.
        self.asset_cache
            .prune_catalog_removed_sdfs(&mut self.registry, scene_ctx.catalog);

        {
            let shader_handles = self.registry.custom_shader_paths().clone();
            let mut resolver = Shared3DAssetResolver::new(
                &mut self.asset_cache,
                &mut self.registry,
                device,
                scene_ctx.catalog,
                scene_ctx.world_profile,
                Some(decode_ktx2_zstd_to_uncompressed),
            );
            let _ = populate_3d_world_aux_with_shaders(
                world,
                tick,
                WorldCameraPolicy::PreferWorldCamera {
                    fallback: fallback_camera,
                },
                &mesh_3d_bindings,
                Some(&entity_shader_paths),
                Some(&shader_handles),
                &mut resolver,
                &mut aux,
            );
        }

        // Validate non-zero viewport and matrix constructibility for the winning active camera.
        let _ = aux
            .camera
            .compute_camera_matrices(resolution, scene_ctx.world_profile)?;

        self.last_resolved_camera = Some(aux.camera);
        self.last_joint_palettes.clear();
        self.last_joint_palettes
            .extend_from_slice(&aux.joint_palettes);
        self.last_punctual_light_count = aux.punctual_lights.len();

        Ok(aux)
    }

    fn apply_proxy_local_offsets(&self, frame: &mut tethys_render::PresentationFrame) {
        if self.scratch_proxy_local_offsets.is_empty() {
            return;
        }
        for ext in &mut frame.entities {
            if let Some(&offset) = self.scratch_proxy_local_offsets.get(&ext.entity) {
                let shift = Mat4::from_translation(Vec3::from_array(offset));
                let shifted_curr =
                    GlobalTransform3D::from_mat4(ext.world_transform.to_mat4() * shift);
                let shifted_prev =
                    GlobalTransform3D::from_mat4(ext.prev_world_transform.to_mat4() * shift);
                ext.world_transform = shifted_curr;
                ext.prev_world_transform = shifted_prev;
            }
        }
    }

    fn populate_navmesh_segments(
        &mut self,
        nav_world: Option<&NavWorld>,
        nav_runtime: Option<&NavRuntimeState>,
    ) {
        self.scratch_navmesh_segments.clear();

        // Count dynamic path segments first so active NavAgent paths are never truncated by dense
        // static navmesh wireframes.
        let mut dynamic_path_count: usize = 0;
        if let Some(runtime) = nav_runtime {
            for agent_state in runtime.agents().values() {
                if agent_state.waypoint_cursor < agent_state.waypoints.len() {
                    let start_idx = agent_state.waypoint_cursor.saturating_sub(1);
                    let remaining = &agent_state.waypoints[start_idx..];
                    dynamic_path_count =
                        dynamic_path_count.saturating_add(remaining.len().saturating_sub(1));
                }
            }
        }
        let path_budget = dynamic_path_count.min(MAX_NAVMESH_OVERLAY_SEGMENTS);
        let static_budget = MAX_NAVMESH_OVERLAY_SEGMENTS.saturating_sub(path_budget);

        if let Some(nw) = nav_world.filter(|nw| !nw.is_none())
            && let Some((nav_world_ptr, topology_hash)) = nav_world_cache_key(nw)
        {
            let cache_hit = self.cached_navmesh_edges.as_ref().is_some_and(|c| {
                c.nav_world_ptr == nav_world_ptr && c.topology_hash == topology_hash
            });
            if !cache_hit {
                let rebuilt: Vec<NavmeshOverlaySegment> = nw
                    .debug_edges()
                    .into_iter()
                    .take(MAX_NAVMESH_OVERLAY_SEGMENTS)
                    .map(|(a, b)| NavmeshOverlaySegment::edge(a, b))
                    .collect();
                self.cached_navmesh_edges = Some(CachedNavmeshEdges {
                    nav_world_ptr,
                    topology_hash,
                    static_edges: rebuilt,
                });
                self.navmesh_cache_rebuilds = self.navmesh_cache_rebuilds.saturating_add(1);
            }
            if let Some(cached) = self.cached_navmesh_edges.as_ref() {
                let take_n = cached.static_edges.len().min(static_budget);
                self.scratch_navmesh_segments
                    .extend_from_slice(&cached.static_edges[..take_n]);
            }
        } else {
            self.cached_navmesh_edges = None;
        }

        if let Some(runtime) = nav_runtime {
            let mut emitted_paths: usize = 0;
            'agents: for agent_state in runtime.agents().values() {
                if agent_state.waypoint_cursor >= agent_state.waypoints.len() {
                    continue;
                }
                let start_idx = agent_state.waypoint_cursor.saturating_sub(1);
                for window in agent_state.waypoints[start_idx..].windows(2) {
                    if emitted_paths >= path_budget {
                        break 'agents;
                    }
                    self.scratch_navmesh_segments
                        .push(NavmeshOverlaySegment::path(window[0], window[1]));
                    emitted_paths += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_frame_with_overlays(
        &mut self,
        device: &RenderDevice,
        frame: &tethys_render::PresentationFrame,
        toggles: &DebugToggles,
        target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> PlayerResult<(FrameCounters, SetOfMarkTable)> {
        let active_overlays = toggles.active_overlay_kinds();
        let overlay_input = if active_overlays.is_empty() {
            None
        } else {
            Some(ArgusOverlayInput {
                enabled: active_overlays,
                set_of_mark_targets: core::mem::take(&mut self.scratch_som_targets),
                colliders: core::mem::take(&mut self.scratch_collider_items),
                velocities: core::mem::take(&mut self.scratch_velocity_items),
                navmesh_segments: core::mem::take(&mut self.scratch_navmesh_segments),
            })
        };

        let result = self.pipeline.render_to_target_with_overlays(
            device,
            &self.registry,
            frame,
            target_texture,
            target_view,
            width,
            height,
            format,
            overlay_input.as_ref(),
        )?;

        // Recycle overlay scratch Vec allocations across frames.
        if let Some(mut used) = overlay_input {
            used.set_of_mark_targets.clear();
            used.colliders.clear();
            used.velocities.clear();
            used.navmesh_segments.clear();
            self.scratch_som_targets = used.set_of_mark_targets;
            self.scratch_collider_items = used.colliders;
            self.scratch_velocity_items = used.velocities;
            self.scratch_navmesh_segments = used.navmesh_segments;
        }

        Ok(result)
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
        device: &RenderDevice,
        catalog: &AssetCatalog,
        mesh_id: &str,
    ) -> Option<CachedGpuMesh> {
        let manifest = catalog.get(mesh_id)?;
        let rel_tmesh = manifest.cooked_artifacts.get("mesh")?;
        let norm_rel = normalize_and_validate_asset_path(rel_tmesh).ok()?;
        let key = format!("tmesh:{}:{}", manifest.content_hash, norm_rel);

        if let Some(&cached) = self.mesh_cache.get(&key) {
            touch_lru(&mut self.mesh_lru, &key);
            self.scratch_protected_meshes.insert(key);
            return Some(cached);
        }

        let root = catalog.project_root()?;
        let full_path = resolve_safe_cooked_path(root, &norm_rel)?;
        let cooked = CookedMesh::read_from_file(&full_path).ok()?;

        let handle = self
            .registry
            .upload_mesh(device.device(), device.queue(), &manifest.asset_id, &cooked)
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
        self.scratch_protected_meshes.insert(key);
        self.evict_meshes_if_needed();
        Some(cached)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_load_bound_sprite(
        &mut self,
        device: &RenderDevice,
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
            device,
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
                    device,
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
                    device,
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
        device: &RenderDevice,
        shape: ColliderOverlayShape,
    ) -> PlayerResult<CachedGpuMesh> {
        let key = proxy_shape_cache_key(shape);
        if let Some(&cached) = self.mesh_cache.get(&key) {
            touch_lru(&mut self.mesh_lru, &key);
            self.scratch_protected_meshes.insert(key);
            return Ok(cached);
        }

        let cooked = build_collider_proxy_cooked_mesh(shape);
        let handle = self
            .registry
            .upload_mesh(device.device(), device.queue(), &key, &cooked)?;
        let cached = CachedGpuMesh {
            handle,
            bounds_min: cooked.bounds_min,
            bounds_max: cooked.bounds_max,
        };
        self.mesh_cache.insert(key.clone(), cached);
        self.mesh_lru.push_back(key.clone());
        self.scratch_protected_meshes.insert(key);
        self.evict_meshes_if_needed();
        Ok(cached)
    }

    fn evict_meshes_if_needed(&mut self) {
        while self.mesh_cache.len() > MAX_CACHED_GPU_MESHES
            || self.registry.uploaded_vram_bytes() > MAX_CACHED_VRAM_BYTES
        {
            let Some(pos) = self
                .mesh_lru
                .iter()
                .position(|k| !self.scratch_protected_meshes.contains(k))
            else {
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
fn map_ecs_err<E: Into<tethys_sim::SimError>>(err: E) -> PlayerError {
    PlayerError::Sim(err.into())
}

fn resolve_entity_world_mat(world: &World, entity: EntityId) -> PlayerResult<Option<Mat4>> {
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
) -> PlayerResult<Option<[f32; 3]>> {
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

#[inline]
fn nav_world_cache_key(nav_world: &NavWorld) -> Option<(usize, StateHash)> {
    let topology_hash = nav_world.topology_hash()?;
    let ptr = match nav_world {
        NavWorld::None => return None,
        NavWorld::Grid2D(grid) => Arc::as_ptr(grid) as usize,
        NavWorld::Mesh3D(mesh) => Arc::as_ptr(mesh) as usize,
    };
    Some((ptr, topology_hash))
}

#[cfg(test)]
mod tests {
    use tethys_assets::CookQuality;
    use tethys_render::{OffscreenTarget, RenderDeviceConfig};
    use tethys_sim::{ColliderFlags, SimClock, WorldProfileConfig, register_sim_defaults};

    use super::*;

    #[test]
    fn lavapipe_offscreen_render_produces_non_blank_pixels_overlays_and_som_table() {
        let _lavapipe_guard = crate::LAVAPIPE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let device = RenderDevice::new_offscreen(RenderDeviceConfig::default())
            .expect("offscreen RenderDevice (GPU or Lavapipe)");
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let width = 320;
        let height = 180;
        let target =
            OffscreenTarget::new(&device, width, height, format).expect("offscreen target");
        let mut bridge = SceneRenderBridge::new(&device, format).expect("SceneRenderBridge");

        let mut world = World::with_seed(7);
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d())
            .expect("register sim defaults");
        world.seal().expect("seal world");

        // Spawn a static floor and a moving dynamic hero with collider proxy meshes.
        let floor = world.spawn();
        world.set_stable_name(floor, "floor").expect("name floor");
        world
            .insert(
                floor,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.0, -1.5, 0.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                ),
            )
            .expect("floor tf");
        world
            .insert(
                floor,
                GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, -1.5, 0.0))),
            )
            .expect("floor gt");
        world
            .insert(
                floor,
                Collider {
                    shape_kind: ColliderShapeKind::Cuboid as u8,
                    flags: ColliderFlags::STATIC,
                    half_extents: [5.0, 0.5, 5.0],
                    ..Collider::default()
                },
            )
            .expect("floor col");

        let hero = world.spawn();
        world.set_stable_name(hero, "hero").expect("name hero");
        world
            .insert(
                hero,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.0, 0.5, 0.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                ),
            )
            .expect("hero tf");
        world
            .insert(
                hero,
                GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0))),
            )
            .expect("hero gt");
        world
            .insert(
                hero,
                RigidBody::dynamic().with_linear_velocity(Vec3::new(3.0, 1.5, 0.0)),
            )
            .expect("hero rb");
        world
            .insert(
                hero,
                Collider {
                    shape_kind: ColliderShapeKind::Ball as u8,
                    flags: 0,
                    half_extents: [0.8, 0.8, 0.8],
                    ..Collider::default()
                },
            )
            .expect("hero col");

        let camera_spec = CameraSpec {
            projection: CameraProjection::Perspective,
            pos: [0.0, 2.5, 7.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: Some(60.0),
            ortho_height: None,
            near: 0.1,
            far: 200.0,
        };
        let environment = EnvironmentSpec::default();
        let entity_assets = BTreeMap::new();
        let geometry = SceneGeometrySummary {
            scene_dir: "scenes/test".to_owned(),
            scene_id: "test".to_owned(),
            static_colliders: Vec::new(),
            dynamic_colliders: Vec::new(),
        };
        let catalog = AssetCatalog::default();
        let scene_ctx = RenderSceneContext {
            camera_spec: &camera_spec,
            environment: &environment,
            world_profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XY,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: &catalog,
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: None,
            nav_runtime: None,
        };

        let mut extractor = PresentationExtractor::new();
        let toggles = DebugToggles {
            show_colliders: true,
            show_velocity: true,
            show_set_of_mark: true,
            debug_view: DebugView::Albedo,
            show_metrics: true,
            ..DebugToggles::default()
        };

        let (counters, som) = bridge
            .render_world_to_target(
                &device,
                &world,
                &scene_ctx,
                &mut extractor,
                0,
                0.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render_world_to_target");

        assert!(
            counters.draw_calls > 0,
            "expected non-zero draw_calls, got {}",
            counters.draw_calls
        );
        assert!(
            !som.entries.is_empty(),
            "expected non-empty SetOfMarkTable with show_set_of_mark enabled"
        );
        assert!(
            som.entries.iter().any(|e| e.entity == "hero"),
            "expected 'hero' in SetOfMarkTable: {:?}",
            som.entries
        );

        let rgba = target.readback_rgba8(&device).expect("readback_rgba8");
        assert_eq!(rgba.len(), (width * height * 4) as usize);

        // Verify pixels are not uniform/blank (multiple distinct RGB colors across geometry + overlays).
        let first_px = [rgba[0], rgba[1], rgba[2], rgba[3]];
        let non_bg_pixels = rgba.chunks_exact(4).filter(|px| *px != first_px).count();
        assert!(
            non_bg_pixels > 50,
            "expected non-blank rendered image with visible proxy meshes and overlays, found only {non_bg_pixels} differing pixels"
        );

        // Discontinuity barrier clears transient caches without evicting content-addressed meshes.
        let cached_before = bridge.cached_mesh_count();
        assert!(cached_before >= 2);
        bridge.on_timeline_discontinuity();
        assert_eq!(bridge.cached_mesh_count(), cached_before);
    }

    #[test]
    fn flipbook_phase_anchored_selection_looping_oneshot_and_tag_resolution() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use tethys_assets::{
            AssetKind, AtlasSpriteEntry, CookQuality, FlipbookFrame, FlipbookTag, SpriteManifest,
            SpriteTagManifest,
        };

        static NONCE: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let n = NONCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("tethys_player_fb_test_{pid}_{n}"));
        let _ = std::fs::remove_dir_all(&root);
        let cooked_dir = root.join(".tethys/cooked/hero");
        std::fs::create_dir_all(&cooked_dir).expect("create cooked dir");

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
        let atlas_rel = ".tethys/cooked/hero/hero.tatlas";
        atlas
            .write_to_file(&root.join(atlas_rel))
            .expect("write atlas");

        let flipbook = CookedFlipbook {
            atlas_ref: atlas_rel.to_owned(),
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
        let fb_rel = ".tethys/cooked/hero/hero.tflipbook";
        flipbook
            .write_to_file(&root.join(fb_rel))
            .expect("write flipbook");

        let manifest = AssetManifest {
            asset_id: "sprites/hero.aseprite".to_owned(),
            content_hash: "b3_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                .to_owned(),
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
                atlas_width: 128,
                atlas_height: 32,
                frames: 4,
                layers: vec!["albedo".to_owned()],
                tags: vec![
                    SpriteTagManifest {
                        name: "idle".to_owned(),
                        frames: 2,
                        duration_ms: 200,
                        looping: true,
                    },
                    SpriteTagManifest {
                        name: "jump".to_owned(),
                        frames: 2,
                        duration_ms: 166,
                        looping: false,
                    },
                ],
            }),
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([
                ("atlas".to_owned(), atlas_rel.to_owned()),
                ("flipbook".to_owned(), fb_rel.to_owned()),
            ]),
            warnings: Vec::new(),
        };
        let mut catalog = AssetCatalog::new(Some(root.clone()));
        catalog.upsert(manifest).expect("upsert sprite manifest");

        let mut world = World::with_seed(1);
        register_sim_defaults(
            &mut world,
            SimClock::HZ_60,
            WorldProfileConfig::pure_2d(PhysicsPlane::XY),
        )
        .expect("register defaults");
        world.seal().expect("seal world");
        let entity = world.spawn();

        // Bind via `flipbook` (not `sprite`) to verify `.flipbook.or(.sprite)` resolution!
        let bindings = EntityAssetBindings {
            flipbook: Some("sprites/hero.aseprite".to_owned()),
            anim_clip: Some("idle".to_owned()),
            ..EntityAssetBindings::default()
        };

        // Looping `idle` tag (6 + 6 = 12 ticks): tick 0 -> f0, tick 6 -> f1, tick 12 -> wraps to f0.
        let r0 = resolve_flipbook_uv_for_entity_at_tick(&world, entity, &catalog, &bindings, 0)
            .expect("resolve tick 0")
            .expect("some uv");
        assert_eq!(r0.sprite_index, 0);
        assert_eq!(r0.uv_rect, [0.0, 0.0, 0.25, 1.0]);
        assert_eq!((r0.frame_width, r0.frame_height), (32, 32));

        let r6 = resolve_flipbook_uv_for_entity_at_tick(&world, entity, &catalog, &bindings, 6)
            .expect("resolve tick 6")
            .expect("some uv");
        assert_eq!(r6.sprite_index, 1);
        assert_eq!(r6.uv_rect, [0.25, 0.0, 0.5, 1.0]);

        let r12 = resolve_flipbook_uv_for_entity_at_tick(&world, entity, &catalog, &bindings, 12)
            .expect("resolve tick 12")
            .expect("some uv");
        assert_eq!(r12.sprite_index, 0);
        assert_eq!(r12.uv_rect, [0.0, 0.0, 0.25, 1.0]);

        // Phase-anchored one-shot `jump` via `FlipbookState` starting at tick 10 (5 + 5 = 10 ticks).
        world
            .insert(
                entity,
                FlipbookState {
                    start_tick: 10,
                    clip_hash: tethys_sim::flipbook_clip_id("jump"),
                    flags: 0,
                },
            )
            .expect("insert FlipbookState");

        // Tick 10 (elapsed 0) -> f2; tick 15 (elapsed 5) -> f3; tick 99 (elapsed 89 >= 10) -> clamps to f3!
        let j0 = resolve_flipbook_uv_for_entity_at_tick(&world, entity, &catalog, &bindings, 10)
            .expect("jump tick 10")
            .expect("some uv");
        assert_eq!(j0.sprite_index, 2);
        assert_eq!(j0.uv_rect, [0.5, 0.0, 0.75, 1.0]);

        let j5 = resolve_flipbook_uv_for_entity_at_tick(&world, entity, &catalog, &bindings, 15)
            .expect("jump tick 15")
            .expect("some uv");
        assert_eq!(j5.sprite_index, 3);
        assert_eq!(j5.uv_rect, [0.75, 0.0, 1.0, 1.0]);

        let j_clamped =
            resolve_flipbook_uv_for_entity_at_tick(&world, entity, &catalog, &bindings, 99)
                .expect("jump tick 99")
                .expect("some uv");
        assert_eq!(j_clamped.sprite_index, 3);
        assert_eq!(j_clamped.uv_rect, [0.75, 0.0, 1.0, 1.0]);

        // Also verify `resolve_flipbook_uv_for_entity` reads `SimClock::tick()` directly from `&World`.
        for _ in 0..15 {
            world
                .resource_mut::<SimClock>()
                .expect("clock")
                .advance_in_place()
                .expect("advance");
        }
        let from_clock = resolve_flipbook_uv_for_entity(&world, entity, &catalog, &bindings)
            .expect("resolve from SimClock")
            .expect("some uv");
        assert_eq!(from_clock, j5);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn flipbook_duplicate_clip_hash_guard_rejects_colliding_tags() {
        use tethys_assets::{AtlasSpriteEntry, FlipbookFrame, FlipbookTag};

        let atlas = CookedAtlas {
            width: 64,
            height: 32,
            padding: 0,
            channels: vec!["albedo".to_owned()],
            sprites: vec![AtlasSpriteEntry {
                name: "f0".to_owned(),
                x: 0,
                y: 0,
                w: 32,
                h: 32,
                pivot_px: [16.0, 32.0],
                uv_min: [0.0, 0.0],
                uv_max: [0.5, 1.0],
            }],
        };

        // Duplicate tag names (and whitespace-trimmed equivalents) share the exact same 32-bit
        // `flipbook_clip_id` hash and must be rejected cleanly instead of silently picking one.
        let colliding = CookedFlipbook {
            atlas_ref: ".tethys/cooked/hero/hero.tatlas".to_owned(),
            tags: vec![
                FlipbookTag {
                    name: "run".to_owned(),
                    direction: "forward".to_owned(),
                    looping: true,
                    frames: vec![FlipbookFrame {
                        sprite_index: 0,
                        duration_ms: 100,
                        duration_ticks_60hz: 6,
                    }],
                },
                FlipbookTag {
                    name: " run ".to_owned(),
                    direction: "forward".to_owned(),
                    looping: true,
                    frames: vec![FlipbookFrame {
                        sprite_index: 0,
                        duration_ms: 100,
                        duration_ticks_60hz: 6,
                    }],
                },
            ],
        };

        let err = validate_flipbook_clip_hashes(&colliding)
            .expect_err("colliding clip hashes must be rejected");
        assert!(
            err.to_string()
                .contains("duplicate 32-bit flipbook clip hash"),
            "unexpected error: {err}"
        );

        let sel_err = select_flipbook_frame(&colliding, &atlas, None, Some("run"), 0)
            .expect_err("select_flipbook_frame must reject colliding flipbooks");
        assert!(
            sel_err
                .to_string()
                .contains("duplicate 32-bit flipbook clip hash")
        );
    }

    #[test]
    fn hot_reload_shader_artifact_changes_rendered_frame_and_rolls_back_on_error() {
        if crate::standalone_runtime_enabled() {
            assert!(
                !tethys_render::slang_compiler_enabled(),
                "tethys-player hot-reload must operate solely on precompiled WGSL without slang-compiler"
            );
        }

        let _lavapipe_guard = crate::LAVAPIPE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let device = match RenderDevice::new_offscreen(RenderDeviceConfig::default()) {
            Ok(dev) => dev,
            Err(err) => {
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1") {
                    panic!("Lavapipe required but RenderDevice::new_offscreen failed: {err}");
                }
                return;
            }
        };

        let width = 64u32;
        let height = 64u32;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target =
            OffscreenTarget::new(&device, width, height, format).expect("offscreen target");
        let mut bridge = SceneRenderBridge::new(&device, format).expect("SceneRenderBridge::new");

        let mut world = World::with_seed(7);
        register_sim_defaults(
            &mut world,
            SimClock::default(),
            WorldProfileConfig::full_3d(),
        )
        .expect("register_sim_defaults");
        world.seal().expect("seal");

        let hero = world.spawn_named("hero").expect("spawn hero");
        world
            .insert(
                hero,
                Transform3D {
                    pos: [0.0, 0.0, 0.0],
                    ..Transform3D::IDENTITY
                },
            )
            .expect("insert Transform3D");
        world
            .insert(
                hero,
                Collider {
                    shape_kind: ColliderShapeKind::Cuboid as u8,
                    flags: ColliderFlags::STATIC,
                    half_extents: [1.5, 1.5, 0.5],
                    ..Collider::default()
                },
            )
            .expect("insert Collider");

        let camera_spec = CameraSpec {
            projection: CameraProjection::Perspective,
            pos: [0.0, 0.0, 5.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: Some(60.0),
            ortho_height: None,
            near: 0.1,
            far: 200.0,
        };
        let environment = EnvironmentSpec::default();
        let entity_assets = BTreeMap::from([(
            "hero".to_owned(),
            EntityAssetBindings {
                shader: Some("shaders/custom.slang".to_owned()),
                ..EntityAssetBindings::default()
            },
        )]);
        let geometry = SceneGeometrySummary {
            scene_dir: "scenes/test".to_owned(),
            scene_id: "test".to_owned(),
            static_colliders: Vec::new(),
            dynamic_colliders: Vec::new(),
        };
        let catalog = AssetCatalog::default();
        let scene_ctx = RenderSceneContext {
            camera_spec: &camera_spec,
            environment: &environment,
            world_profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XY,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: &catalog,
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: None,
            nav_runtime: None,
        };

        let mut extractor = PresentationExtractor::new();
        let toggles = DebugToggles::default();

        // 0. Baseline render before any custom shader is registered (falls back to built-in Forward+).
        let _ = bridge
            .render_world_to_target(
                &device,
                &world,
                &scene_ctx,
                &mut extractor,
                0,
                0.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("baseline render");
        let baseline_digest =
            tethys_render::blake3_rgba8_digest(&target.readback_rgba8(&device).expect("readback"));

        let make_artifact = |rgb: [f32; 3]| -> CompiledShaderArtifact {
            let wgsl = format!(
                r#"
@vertex
fn vs_forward_mesh(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {{
    return vec4<f32>(pos.x * 0.6, pos.y * 0.6, 0.5, 1.0);
}}

@fragment
fn fs_forward_opaque() -> @location(0) vec4<f32> {{
    return vec4<f32>({:.4}, {:.4}, {:.4}, 1.0);
}}
"#,
                rgb[0], rgb[1], rgb[2]
            );
            let content_hash = blake3::hash(wgsl.as_bytes()).to_hex().to_string();
            let mut reflection = tethys_render::ShaderReflection {
                entry_points: vec![
                    tethys_render::ReflectedEntryPoint {
                        name: "vs_forward_mesh".to_owned(),
                        stage: tethys_render::ShaderStageKind::Vertex,
                        workgroup_size: None,
                    },
                    tethys_render::ReflectedEntryPoint {
                        name: "fs_forward_opaque".to_owned(),
                        stage: tethys_render::ShaderStageKind::Fragment,
                        workgroup_size: None,
                    },
                ],
                bindings: Vec::new(),
                vertex_inputs: vec![tethys_render::ReflectedVertexInput {
                    location: 0,
                    name: "pos".to_owned(),
                }],
            };
            reflection.canonicalize();
            CompiledShaderArtifact {
                path: "shaders/custom.slang".to_owned(),
                content_hash,
                profile: ShaderPipelineProfile::ForwardMesh,
                spirv: Vec::new(),
                wgsl,
                reflection,
            }
        };

        // 1. Hot-reload precompiled WGSL v1 (bright red).
        let art_v1 = make_artifact([0.95, 0.05, 0.05]);
        let (_handle1, gen1) = bridge
            .hot_reload_shader_artifact(&device, &art_v1)
            .expect("hot_reload v1");
        assert_eq!(gen1, 1);
        assert_eq!(
            bridge.custom_shader_generation("shaders/custom.slang"),
            Some(1)
        );
        assert_eq!(bridge.custom_pipeline_cache_len(), 1);

        let _ = bridge
            .render_world_to_target(
                &device,
                &world,
                &scene_ctx,
                &mut extractor,
                1,
                0.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render v1");
        let digest_v1 =
            tethys_render::blake3_rgba8_digest(&target.readback_rgba8(&device).expect("readback"));
        assert_ne!(digest_v1, baseline_digest);

        // 2. Failed hot-reload with invalid WGSL rolls back cleanly and preserves v1 pixels!
        let mut bad_art = art_v1.clone();
        bad_art.content_hash = "invalid_wgsl".to_owned();
        bad_art.wgsl = "not valid wgsl syntax !!!".to_owned();
        assert!(
            bridge
                .hot_reload_shader_artifact(&device, &bad_art)
                .is_err()
        );
        assert_eq!(
            bridge.custom_shader_generation("shaders/custom.slang"),
            Some(1)
        );
        assert_eq!(bridge.custom_pipeline_cache_len(), 1);

        let _ = bridge
            .render_world_to_target(
                &device,
                &world,
                &scene_ctx,
                &mut extractor,
                2,
                0.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render after rollback");
        let digest_rollback =
            tethys_render::blake3_rgba8_digest(&target.readback_rgba8(&device).expect("readback"));
        assert_eq!(digest_rollback, digest_v1);

        // 3. Hot-reload precompiled WGSL v2 (bright green) visibly changes rendered digest and
        //    5+ repeated reloads keep `custom_pipeline_cache_len() == 1`.
        let art_v2 = make_artifact([0.05, 0.95, 0.05]);
        let (_handle2, gen2) = bridge
            .hot_reload_shader_artifact(&device, &art_v2)
            .expect("hot_reload v2");
        assert_eq!(gen2, 2);
        assert_eq!(bridge.custom_pipeline_cache_len(), 1);

        let _ = bridge
            .render_world_to_target(
                &device,
                &world,
                &scene_ctx,
                &mut extractor,
                3,
                0.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render v2");
        let digest_v2 =
            tethys_render::blake3_rgba8_digest(&target.readback_rgba8(&device).expect("readback"));
        assert_ne!(digest_v2, digest_v1);

        for rev in 3..=7u32 {
            let art = make_artifact([0.1, (rev as f32) * 0.1, 0.8]);
            let (_, g) = bridge
                .hot_reload_shader_artifact(&device, &art)
                .expect("repeated hot_reload");
            assert_eq!(g, rev);
            assert_eq!(bridge.custom_pipeline_cache_len(), 1);
        }

        // 4. Syncing an empty compiled-shader map unloads the removed custom shader and reverts
        //    rendering bit-identically back to the built-in Forward+ pipeline!
        bridge
            .sync_compiled_shaders(&device, &BTreeMap::new())
            .expect("sync empty compiled shaders");
        assert!(bridge.custom_shader_handles().is_empty());
        assert_eq!(
            bridge.custom_shader_generation("shaders/custom.slang"),
            None
        );

        let _ = bridge
            .render_world_to_target(
                &device,
                &world,
                &scene_ctx,
                &mut extractor,
                4,
                0.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render after shader removal");
        let digest_reverted =
            tethys_render::blake3_rgba8_digest(&target.readback_rgba8(&device).expect("readback"));
        assert_eq!(
            digest_reverted, baseline_digest,
            "syncing empty compiled_shaders must revert rendered frame bit-identically to baseline Forward+"
        );
        assert_eq!(bridge.custom_pipeline_cache_len(), 0);
    }

    #[test]
    fn scene_bridge_tsr_debug_views_and_discontinuity_reset() {
        let _lavapipe_guard = crate::LAVAPIPE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let device = match RenderDevice::new_offscreen(
            RenderDeviceConfig::default()
                .with_preference(tethys_render::AdapterPreference::SoftwareFallback),
        ) {
            Ok(d) => d,
            Err(err) => {
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1") {
                    panic!("Lavapipe unavailable with TETHYS_REQUIRE_LAVAPIPE=1: {err}");
                }
                return;
            }
        };

        let width = 64u32;
        let height = 64u32;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target = OffscreenTarget::new(&device, width, height, format).expect("OffscreenTarget");
        let mut bridge = SceneRenderBridge::new(&device, format).expect("SceneRenderBridge");

        // Validate set_tsr_config bounds checking.
        assert!(
            bridge
                .set_tsr_config(TsrConfig {
                    render_scale: 0.25,
                    ..TsrConfig::default()
                })
                .is_err()
        );
        let tsr_cfg = TsrConfig {
            render_scale: 0.7,
            ..TsrConfig::default()
        };
        bridge
            .set_tsr_config(tsr_cfg)
            .expect("valid TsrConfig accepted");
        assert_eq!(bridge.tsr_config(), tsr_cfg.canonicalized());

        let mut world = World::with_seed(42);
        tethys_sim::register_sim_defaults(
            &mut world,
            SimClock::default(),
            tethys_sim::WorldProfileConfig::full_3d(),
        )
        .expect("register_sim_defaults");
        world.seal().expect("seal");

        let hero = world.spawn_named("hero").expect("spawn hero");
        world
            .insert(hero, Transform3D::from_translation(Vec3::ZERO))
            .unwrap();
        world
            .insert(
                hero,
                GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::ZERO)),
            )
            .unwrap();
        world.insert(hero, Collider::cuboid(1.2, 1.2, 0.5)).unwrap();

        let camera_spec = CameraSpec {
            projection: CameraProjection::Perspective,
            pos: [0.0, 0.0, 4.5],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: Some(60.0),
            ortho_height: None,
            near: 0.1,
            far: 50.0,
        };
        let environment = EnvironmentSpec::default();
        let entity_assets = BTreeMap::new();
        let geometry = SceneGeometrySummary {
            scene_dir: "scenes/tsr_test".to_owned(),
            scene_id: "tsr_test".to_owned(),
            static_colliders: Vec::new(),
            dynamic_colliders: Vec::new(),
        };
        let catalog = AssetCatalog::default();
        let scene_ctx = RenderSceneContext {
            camera_spec: &camera_spec,
            environment: &environment,
            world_profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XY,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: &catalog,
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: None,
            nav_runtime: None,
        };

        let mut extractor = PresentationExtractor::new();

        // 1. Render Final with TSR enabled -> pipeline activates MitTsr(tsr_cfg).
        let tsr_final = DebugToggles {
            tsr_enabled: true,
            debug_view: DebugView::Final,
            ..DebugToggles::default()
        };
        let (counters_final, _) = bridge
            .render_world_to_target(
                &device,
                &world,
                &scene_ctx,
                &mut extractor,
                0,
                1.0,
                &tsr_final,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render Final + TSR");
        assert!(counters_final.draw_calls > 0);
        assert_eq!(
            bridge.temporal_upscaler_mode(),
            TemporalUpscalerMode::MitTsr(tsr_cfg.canonicalized())
        );

        // 2. Move hero on tick 1 and render MotionVectors & ReactiveMask debug views.
        let pos_t1 = Vec3::new(0.6, 0.0, 0.0);
        world
            .insert(hero, Transform3D::from_translation(pos_t1))
            .unwrap();
        world
            .insert(
                hero,
                GlobalTransform3D::from_mat4(Mat4::from_translation(pos_t1)),
            )
            .unwrap();

        let mv_toggles = DebugToggles {
            tsr_enabled: true,
            debug_view: DebugView::MotionVectors,
            ..DebugToggles::default()
        };
        let (counters_mv, _) = bridge
            .render_world_to_target(
                &device,
                &world,
                &scene_ctx,
                &mut extractor,
                1,
                1.0,
                &mv_toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render MotionVectors");
        assert!(counters_mv.draw_calls > 0);
        let mv_pixels = target.readback_rgba8(&device).expect("readback MV");
        let has_nonzero_mv = mv_pixels.chunks_exact(4).any(|px| {
            !(px[0] == 0 && px[1] == 0 && px[2] == 0)
                && (!(127..=128).contains(&px[0]) || !(127..=128).contains(&px[1]))
        });
        assert!(
            has_nonzero_mv,
            "moving entity on tick 1 must produce non-zero motion vector pixels"
        );

        let reactive_toggles = DebugToggles {
            tsr_enabled: true,
            debug_view: DebugView::ReactiveMask,
            ..DebugToggles::default()
        };
        let (counters_reactive, _) = bridge
            .render_world_to_target(
                &device,
                &world,
                &scene_ctx,
                &mut extractor,
                1,
                1.0,
                &reactive_toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render ReactiveMask");
        assert!(counters_reactive.draw_calls > 0);

        // 3. Timeline discontinuity resets both bridge pipeline temporal history and extractor ->
        //    next MotionVectors render shows strictly static foreground (128, 128, 0) / sky (0, 0, 0).
        bridge.on_timeline_discontinuity();
        extractor.reset();
        let pos_t2 = Vec3::new(-0.6, 0.0, 0.0);
        world
            .insert(hero, Transform3D::from_translation(pos_t2))
            .unwrap();
        world
            .insert(
                hero,
                GlobalTransform3D::from_mat4(Mat4::from_translation(pos_t2)),
            )
            .unwrap();
        let _ = bridge
            .render_world_to_target(
                &device,
                &world,
                &scene_ctx,
                &mut extractor,
                2,
                1.0,
                &mv_toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render MotionVectors after discontinuity");
        let reset_mv_pixels = target.readback_rgba8(&device).expect("readback reset MV");
        let mut static_fg_count = 0usize;
        for px in reset_mv_pixels.chunks_exact(4) {
            let is_sky = px[0] == 0 && px[1] == 0 && px[2] == 0;
            let is_static_fg =
                (127..=128).contains(&px[0]) && (127..=128).contains(&px[1]) && px[2] == 0;
            assert!(
                is_sky || is_static_fg,
                "post-discontinuity MotionVectors must have zero motion, got pixel {px:?}"
            );
            if is_static_fg {
                static_fg_count += 1;
            }
        }
        assert!(
            static_fg_count > 0,
            "expected visible static foreground pixels after discontinuity reset"
        );

        // 4. Pure2D always enforces Passthrough even when `tsr_enabled == true`.
        let pure2d_ctx = RenderSceneContext {
            world_profile: WorldProfile::Pure2D,
            ..scene_ctx
        };
        let _ = bridge
            .render_world_to_target(
                &device,
                &world,
                &pure2d_ctx,
                &mut extractor,
                3,
                1.0,
                &tsr_final,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render Pure2D with tsr_enabled");
        assert_eq!(
            bridge.temporal_upscaler_mode(),
            TemporalUpscalerMode::Passthrough
        );
    }

    #[test]
    fn scene_bridge_preview_to_final_sdf_hot_swap_unload_symmetry_and_stale_fence() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use tethys_assets::{AssetKind, CookedMeshLod, CookedSubmesh, CookedVertex};

        let _lavapipe_guard = crate::LAVAPIPE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let device = match RenderDevice::new_offscreen(
            RenderDeviceConfig::default()
                .with_preference(tethys_render::AdapterPreference::SoftwareFallback),
        ) {
            Ok(d) => d,
            Err(err) => {
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1") {
                    panic!("Lavapipe unavailable with TETHYS_REQUIRE_LAVAPIPE=1: {err}");
                }
                return;
            }
        };

        static NONCE: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let n = NONCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("tethys_player_sdf_hotswap_{pid}_{n}"));
        let _ = std::fs::remove_dir_all(&root);
        let cooked_dir = root.join(".tethys/cooked/cube");
        std::fs::create_dir_all(&cooked_dir).expect("create cooked dir");

        // Build a closed unit cube CookedMesh and bake its CookedMeshSdf.
        let half = 0.5_f32;
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [0.0, 0.0, 1.0],
                [
                    [-half, -half, half],
                    [half, -half, half],
                    [half, half, half],
                    [-half, half, half],
                ],
            ),
            (
                [0.0, 0.0, -1.0],
                [
                    [half, -half, -half],
                    [-half, -half, -half],
                    [-half, half, -half],
                    [half, half, -half],
                ],
            ),
            (
                [1.0, 0.0, 0.0],
                [
                    [half, -half, half],
                    [half, -half, -half],
                    [half, half, -half],
                    [half, half, half],
                ],
            ),
            (
                [-1.0, 0.0, 0.0],
                [
                    [-half, -half, -half],
                    [-half, -half, half],
                    [-half, half, half],
                    [-half, half, -half],
                ],
            ),
            (
                [0.0, 1.0, 0.0],
                [
                    [-half, half, half],
                    [half, half, half],
                    [half, half, -half],
                    [-half, half, -half],
                ],
            ),
            (
                [0.0, -1.0, 0.0],
                [
                    [-half, -half, -half],
                    [half, -half, -half],
                    [half, -half, half],
                    [-half, -half, half],
                ],
            ),
        ];
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for (normal, corners) in faces {
            let base = vertices.len() as u32;
            for pos in corners {
                vertices.push(CookedVertex {
                    pos,
                    normal,
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [0.0, 0.0],
                    joints: None,
                    weights: None,
                });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        let cooked_mesh = CookedMesh {
            lods: vec![CookedMeshLod {
                level: 0,
                vertices,
                indices,
                submeshes: vec![CookedSubmesh {
                    material: "default".to_owned(),
                    first_index: 0,
                    index_count: 36,
                }],
            }],
            materials: vec!["default".to_owned()],
            bounds_min: [-half, -half, -half],
            bounds_max: [half, half, half],
        };
        let mesh_rel = ".tethys/cooked/cube/cube.tmesh";
        cooked_mesh
            .write_to_file(&root.join(mesh_rel))
            .expect("write cooked mesh");

        let dims = [16_u32, 16, 16];
        let bmin = [-0.75_f32, -0.75, -0.75];
        let bmax = [0.75_f32, 0.75, 0.75];
        let max_dist = 1.0_f32;
        let half_v = Vec3::splat(half);
        let mut voxels_i16 = Vec::with_capacity((dims[0] * dims[1] * dims[2]) as usize);
        for z in 0..dims[2] {
            let pz = bmin[2] + ((z as f32 + 0.5) / (dims[2] as f32)) * (bmax[2] - bmin[2]);
            for y in 0..dims[1] {
                let py = bmin[1] + ((y as f32 + 0.5) / (dims[1] as f32)) * (bmax[1] - bmin[1]);
                for x in 0..dims[0] {
                    let px = bmin[0] + ((x as f32 + 0.5) / (dims[0] as f32)) * (bmax[0] - bmin[0]);
                    let q = Vec3::new(px.abs(), py.abs(), pz.abs()) - half_v;
                    let dist = q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0);
                    let norm = (dist / max_dist).clamp(-1.0, 1.0);
                    voxels_i16.push((norm * (i16::MAX as f32)).round() as i16);
                }
            }
        }
        let cooked_sdf = CookedMeshSdf {
            dims,
            bounds_min: bmin,
            bounds_max: bmax,
            max_distance_m: max_dist,
            is_closed_manifold: true,
            voxels_i16,
        };
        let sdf_rel = ".tethys/cooked/cube/sdf.tsdf";
        cooked_sdf
            .write_to_file(&root.join(sdf_rel))
            .expect("write cooked sdf");

        let asset_id = "meshes/cube.glb";
        let hash_v1 = "b3_1111111111111111111111111111111111111111111111111111111111111111";
        let hash_v2 = "b3_2222222222222222222222222222222222222222222222222222222222222222";

        let preview_manifest = AssetManifest {
            asset_id: asset_id.to_owned(),
            content_hash: hash_v1.to_owned(),
            kind: AssetKind::MeshStatic,
            cook_quality: CookQuality::Preview,
            bounds_m: None,
            pivot: None,
            lods: Vec::new(),
            collider: None,
            materials: vec!["default".to_owned()],
            skeleton: None,
            animations: Vec::new(),
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([("mesh".to_owned(), mesh_rel.to_owned())]),
            warnings: Vec::new(),
        };

        let mut catalog = AssetCatalog::new(Some(root.clone()));
        catalog
            .upsert(preview_manifest.clone())
            .expect("upsert preview manifest");

        let mut world = World::with_seed(9);
        register_sim_defaults(
            &mut world,
            SimClock::default(),
            WorldProfileConfig::full_3d(),
        )
        .expect("register defaults");
        world.seal().expect("seal");
        let wall = world.spawn_named("wall").expect("spawn wall");
        world
            .insert(
                wall,
                Transform3D::from_translation(Vec3::new(0.0, 0.0, 0.0)),
            )
            .unwrap();
        world
            .insert(
                wall,
                GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::ZERO)),
            )
            .unwrap();

        let camera_spec = CameraSpec {
            projection: CameraProjection::Perspective,
            pos: [0.0, 1.0, 4.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: Some(60.0),
            ortho_height: None,
            near: 0.1,
            far: 50.0,
        };
        let environment = EnvironmentSpec::default();
        let entity_assets = BTreeMap::from([(
            "wall".to_owned(),
            EntityAssetBindings {
                mesh: Some(asset_id.to_owned()),
                ..EntityAssetBindings::default()
            },
        )]);
        let geometry = SceneGeometrySummary {
            scene_dir: "scenes/sdf_hotswap".to_owned(),
            scene_id: "sdf_hotswap".to_owned(),
            static_colliders: Vec::new(),
            dynamic_colliders: Vec::new(),
        };

        let width = 64u32;
        let height = 64u32;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target = OffscreenTarget::new(&device, width, height, format).expect("OffscreenTarget");
        let mut bridge = SceneRenderBridge::new(&device, format).expect("SceneRenderBridge");
        let mut extractor = PresentationExtractor::new();
        let toggles = DebugToggles::default();

        // 1. Render while `Preview` (no `"sdf"` artifact) -> 0 SDFs cached, handle absent.
        let preview_ctx = RenderSceneContext {
            camera_spec: &camera_spec,
            environment: &environment,
            world_profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XZ,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: &catalog,
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: None,
            nav_runtime: None,
        };
        bridge
            .render_world_to_target(
                &device,
                &world,
                &preview_ctx,
                &mut extractor,
                0,
                1.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render Preview frame");
        assert_eq!(bridge.cached_sdf_count(), 0);
        assert_eq!(bridge.cached_sdf_handle(asset_id), None);
        let vram_without_sdf = bridge.uploaded_vram_bytes();

        // 2. Publish upgraded `Final` manifest with `cooked_artifacts["sdf"]` -> next frame
        //    automatically uploads `CookedMeshSdf` and hot-swaps `Handle<SdfTag>`!
        let mut final_manifest = preview_manifest.clone();
        final_manifest.cook_quality = CookQuality::Final;
        final_manifest
            .cooked_artifacts
            .insert("sdf".to_owned(), sdf_rel.to_owned());
        catalog
            .upsert(final_manifest.clone())
            .expect("upsert Final manifest");

        let final_ctx = RenderSceneContext {
            camera_spec: &camera_spec,
            environment: &environment,
            world_profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XZ,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: &catalog,
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: None,
            nav_runtime: None,
        };
        bridge
            .render_world_to_target(
                &device,
                &world,
                &final_ctx,
                &mut extractor,
                1,
                1.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render Final frame");
        assert_eq!(bridge.cached_sdf_count(), 1);
        let handle_v1 = bridge
            .cached_sdf_handle(asset_id)
            .expect("SDF handle uploaded on Final upgrade");
        assert!(handle_v1.is_valid());
        let vram_with_sdf = bridge.uploaded_vram_bytes();
        assert!(
            vram_with_sdf > vram_without_sdf,
            "uploading CookedMeshSdf must increase uploaded_vram_bytes ({vram_with_sdf} > {vram_without_sdf})"
        );

        // 3. Re-ingesting with a newer `content_hash` hot-swaps to a fresh handle and unloads
        //    the superseded handle cleanly without leaking VRAM!
        let mut final_v2 = final_manifest.clone();
        final_v2.content_hash = hash_v2.to_owned();
        catalog.upsert(final_v2).expect("upsert Final v2 manifest");
        let final_v2_ctx = RenderSceneContext {
            camera_spec: &camera_spec,
            environment: &environment,
            world_profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XZ,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: &catalog,
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: None,
            nav_runtime: None,
        };
        bridge
            .render_world_to_target(
                &device,
                &world,
                &final_v2_ctx,
                &mut extractor,
                2,
                1.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render Final v2 frame");
        assert_eq!(bridge.cached_sdf_count(), 1);
        let handle_v2 = bridge
            .cached_sdf_handle(asset_id)
            .expect("SDF handle upgraded for v2");
        assert_ne!(handle_v2, handle_v1);
        assert_eq!(
            bridge.uploaded_vram_bytes(),
            vram_with_sdf,
            "replacing SDF for same asset must unload superseded handle and keep VRAM flat"
        );

        // 4. Stale async completion for old `hash_v1` OR for an unloaded/removed scene asset
        //    must be ignored with zero GPU upload!
        let active_assets = BTreeSet::from([asset_id.to_owned()]);
        let stale_hash_res = bridge
            .apply_async_sdf_completion(
                &device,
                &catalog,
                asset_id,
                hash_v1,
                &active_assets,
                &cooked_sdf,
            )
            .expect("stale hash check");
        assert_eq!(stale_hash_res, None);
        assert_eq!(bridge.cached_sdf_handle(asset_id), Some(handle_v2));

        let empty_active = BTreeSet::new();
        let unloaded_scene_res = bridge
            .apply_async_sdf_completion(
                &device,
                &catalog,
                asset_id,
                hash_v2,
                &empty_active,
                &cooked_sdf,
            )
            .expect("unloaded scene check");
        assert_eq!(unloaded_scene_res, None);

        // 5. Scene unload symmetry (`unload_scene_sdfs` / `unload_mesh_sdf_for_asset`) returns
        //    `uploaded_vram_bytes()` to exact baseline (`vram_without_sdf`)!
        assert_eq!(bridge.unload_scene_sdfs(&empty_active), 1);
        assert_eq!(bridge.cached_sdf_count(), 0);
        assert_eq!(bridge.cached_sdf_handle(asset_id), None);
        assert_eq!(
            bridge.uploaded_vram_bytes(),
            vram_without_sdf,
            "unloading scene SDFs must reclaim 100% of SDF slab VRAM back to baseline"
        );

        // 6. Corrupt `.tsdf` load failure unloads any prior SDF and negative-caches the failed
        //    `(asset_id, content_hash, sdf_rel_path)` key until the manifest key changes.
        let mut corrupt_manifest = final_manifest.clone();
        corrupt_manifest.content_hash =
            "b3_3333333333333333333333333333333333333333333333333333333333333333".to_owned();
        let corrupt_sdf_rel = ".tethys/cooked/cube/corrupt.tsdf";
        std::fs::write(root.join(corrupt_sdf_rel), b"not-a-valid-tsdf").expect("write corrupt sdf");
        corrupt_manifest
            .cooked_artifacts
            .insert("sdf".to_owned(), corrupt_sdf_rel.to_owned());
        catalog
            .upsert(corrupt_manifest)
            .expect("upsert corrupt sdf manifest");
        let corrupt_ctx = RenderSceneContext {
            camera_spec: &camera_spec,
            environment: &environment,
            world_profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XZ,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: &catalog,
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: None,
            nav_runtime: None,
        };
        bridge
            .render_world_to_target(
                &device,
                &world,
                &corrupt_ctx,
                &mut extractor,
                3,
                1.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render frame with corrupt .tsdf gracefully falls back");
        assert_eq!(bridge.cached_sdf_count(), 0);
        assert_eq!(bridge.uploaded_vram_bytes(), vram_without_sdf);
        assert!(
            bridge.asset_cache.has_failed_sdf(
                asset_id,
                "b3_3333333333333333333333333333333333333333333333333333333333333333",
                corrupt_sdf_rel,
            ),
            "corrupt .tsdf key must be negative-cached"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn scene_bridge_weblite_and_non_full3d_bypass_upload_zero_sdf_vram() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use tethys_assets::{AssetKind, CookedMeshLod, CookedSubmesh, CookedVertex};

        let _lavapipe_guard = crate::LAVAPIPE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let weblite_device = match RenderDevice::new_offscreen(
            RenderDeviceConfig::default()
                .with_profile(RenderProfile::WebLite)
                .with_preference(tethys_render::AdapterPreference::SoftwareFallback),
        ) {
            Ok(d) => d,
            Err(err) => {
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1") {
                    panic!("Lavapipe unavailable with TETHYS_REQUIRE_LAVAPIPE=1: {err}");
                }
                return;
            }
        };

        static NONCE: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let n = NONCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("tethys_player_weblite_sdf_{pid}_{n}"));
        let _ = std::fs::remove_dir_all(&root);
        let cooked_dir = root.join(".tethys/cooked/cube");
        std::fs::create_dir_all(&cooked_dir).expect("create cooked dir");

        let cooked_mesh = CookedMesh {
            lods: vec![CookedMeshLod {
                level: 0,
                vertices: vec![
                    CookedVertex {
                        pos: [-0.5, -0.5, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [0.0, 0.0],
                        joints: None,
                        weights: None,
                    },
                    CookedVertex {
                        pos: [0.5, -0.5, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [1.0, 0.0],
                        joints: None,
                        weights: None,
                    },
                    CookedVertex {
                        pos: [0.0, 0.5, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [0.5, 1.0],
                        joints: None,
                        weights: None,
                    },
                ],
                indices: vec![0, 1, 2],
                submeshes: vec![CookedSubmesh {
                    material: "default".to_owned(),
                    first_index: 0,
                    index_count: 3,
                }],
            }],
            materials: vec!["default".to_owned()],
            bounds_min: [-0.5, -0.5, -0.5],
            bounds_max: [0.5, 0.5, 0.5],
        };
        let mesh_rel = ".tethys/cooked/cube/mesh.tmesh";
        cooked_mesh
            .write_to_file(&root.join(mesh_rel))
            .expect("write mesh.tmesh");

        let cooked_sdf = CookedMeshSdf {
            dims: [8, 8, 8],
            bounds_min: [-0.75, -0.75, -0.75],
            bounds_max: [0.75, 0.75, 0.75],
            max_distance_m: 1.0,
            is_closed_manifold: true,
            voxels_i16: vec![1000; 8 * 8 * 8],
        };
        let sdf_rel = ".tethys/cooked/cube/sdf.tsdf";
        cooked_sdf
            .write_to_file(&root.join(sdf_rel))
            .expect("write sdf.tsdf");

        let asset_id = "meshes/weblite_cube.glb";
        let hash = "b3_4444444444444444444444444444444444444444444444444444444444444444";

        let preview_manifest = AssetManifest {
            asset_id: asset_id.to_owned(),
            content_hash: hash.to_owned(),
            kind: AssetKind::MeshStatic,
            cook_quality: CookQuality::Preview,
            bounds_m: None,
            pivot: None,
            lods: Vec::new(),
            collider: None,
            materials: vec!["default".to_owned()],
            skeleton: None,
            animations: Vec::new(),
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([("mesh".to_owned(), mesh_rel.to_owned())]),
            warnings: Vec::new(),
        };
        let mut final_manifest = preview_manifest.clone();
        final_manifest.cook_quality = CookQuality::Final;
        final_manifest
            .cooked_artifacts
            .insert("sdf".to_owned(), sdf_rel.to_owned());

        let mut preview_catalog = AssetCatalog::new(Some(root.clone()));
        preview_catalog
            .upsert(preview_manifest)
            .expect("upsert preview manifest");
        let mut final_catalog = AssetCatalog::new(Some(root.clone()));
        final_catalog
            .upsert(final_manifest)
            .expect("upsert final manifest");

        let mut world = World::with_seed(11);
        register_sim_defaults(
            &mut world,
            SimClock::default(),
            WorldProfileConfig::full_3d(),
        )
        .expect("register defaults");
        world.seal().expect("seal");
        let ent = world.spawn_named("wall").expect("spawn wall");
        world.insert(ent, Transform3D::IDENTITY).unwrap();
        world.insert(ent, GlobalTransform3D::IDENTITY).unwrap();

        let camera_spec = CameraSpec {
            projection: CameraProjection::Perspective,
            pos: [0.0, 1.0, 4.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: Some(60.0),
            ortho_height: None,
            near: 0.1,
            far: 50.0,
        };
        let environment = EnvironmentSpec::default();
        let entity_assets = BTreeMap::from([(
            "wall".to_owned(),
            EntityAssetBindings {
                mesh: Some(asset_id.to_owned()),
                ..EntityAssetBindings::default()
            },
        )]);
        let geometry = SceneGeometrySummary {
            scene_dir: "scenes/weblite_sdf".to_owned(),
            scene_id: "weblite_sdf".to_owned(),
            static_colliders: Vec::new(),
            dynamic_colliders: Vec::new(),
        };

        let width = 64u32;
        let height = 64u32;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target =
            OffscreenTarget::new(&weblite_device, width, height, format).expect("OffscreenTarget");
        let mut bridge =
            SceneRenderBridge::new(&weblite_device, format).expect("SceneRenderBridge");
        let mut extractor = PresentationExtractor::new();
        let toggles = DebugToggles::default();

        // Render without SDF artifact to establish baseline mesh-only VRAM.
        let preview_ctx = RenderSceneContext {
            camera_spec: &camera_spec,
            environment: &environment,
            world_profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XZ,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: &preview_catalog,
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: None,
            nav_runtime: None,
        };
        bridge
            .render_world_to_target(
                &weblite_device,
                &world,
                &preview_ctx,
                &mut extractor,
                0,
                1.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render WebLite preview");
        let vram_without_sdf = bridge.uploaded_vram_bytes();
        assert_eq!(bridge.cached_sdf_count(), 0);

        // Render with Final catalog containing cooked `sdf.tsdf` under `RenderProfile::WebLite`:
        // MUST upload 0 SDFs and allocate 0 SDF slab VRAM bytes!
        let final_ctx = RenderSceneContext {
            catalog: &final_catalog,
            ..preview_ctx
        };
        bridge
            .render_world_to_target(
                &weblite_device,
                &world,
                &final_ctx,
                &mut extractor,
                1,
                1.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("render WebLite final");
        assert_eq!(
            bridge.cached_sdf_count(),
            0,
            "WebLite must upload 0 GPU SDFs even when bound meshes have cooked sdf.tsdf"
        );
        assert_eq!(bridge.cached_sdf_handle(asset_id), None);
        assert_eq!(
            bridge.uploaded_vram_bytes(),
            vram_without_sdf,
            "WebLite must allocate 0 SDF slab VRAM bytes"
        );
        assert_eq!(bridge.gi3d_pass().persistent_vram_bytes(), 0);

        // Verify switching an IndieStandard bridge from Full3D -> Pure2D immediately frees cached
        // SDF slab VRAM!
        let standard_device = RenderDevice::new_offscreen(
            RenderDeviceConfig::default()
                .with_profile(RenderProfile::IndieStandard)
                .with_preference(tethys_render::AdapterPreference::SoftwareFallback),
        )
        .expect("IndieStandard Lavapipe device");
        let std_target =
            OffscreenTarget::new(&standard_device, width, height, format).expect("OffscreenTarget");
        let mut std_bridge =
            SceneRenderBridge::new(&standard_device, format).expect("SceneRenderBridge");
        let mut std_extractor = PresentationExtractor::new();
        std_bridge
            .render_world_to_target(
                &standard_device,
                &world,
                &final_ctx,
                &mut std_extractor,
                0,
                1.0,
                &toggles,
                std_target.texture(),
                std_target.view(),
                width,
                height,
                format,
            )
            .expect("render IndieStandard Full3D with SDF");
        assert_eq!(std_bridge.cached_sdf_count(), 1);
        let vram_with_sdf = std_bridge.uploaded_vram_bytes();
        assert!(vram_with_sdf > vram_without_sdf);

        let pure2d_ctx = RenderSceneContext {
            world_profile: WorldProfile::Pure2D,
            physics_plane: PhysicsPlane::XY,
            ..final_ctx
        };
        std_bridge
            .render_world_to_target(
                &standard_device,
                &world,
                &pure2d_ctx,
                &mut std_extractor,
                1,
                1.0,
                &toggles,
                std_target.texture(),
                std_target.view(),
                width,
                height,
                format,
            )
            .expect("render IndieStandard Pure2D frees SDF VRAM");
        assert_eq!(std_bridge.cached_sdf_count(), 0);
        assert_eq!(std_bridge.cached_sdf_handle(asset_id), None);
        assert_eq!(
            std_bridge.uploaded_vram_bytes(),
            vram_without_sdf,
            "switching to Pure2D must immediately release 100% of SDF slab VRAM"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn debug_toggles_show_navmesh_maps_to_argus_overlay_kind() {
        let mut toggles = DebugToggles::default();
        assert!(!toggles.show_navmesh);
        assert!(
            !toggles
                .active_overlay_kinds()
                .contains(&ArgusOverlayKind::Navmesh)
        );
        toggles.show_navmesh = true;
        assert!(
            toggles
                .active_overlay_kinds()
                .contains(&ArgusOverlayKind::Navmesh)
        );
    }

    #[test]
    fn scene_render_bridge_caches_static_navmesh_edges_and_appends_dynamic_paths() {
        let _lavapipe_guard = crate::LAVAPIPE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let device = match RenderDevice::new_offscreen(
            RenderDeviceConfig::default()
                .with_preference(tethys_render::AdapterPreference::SoftwareFallback),
        ) {
            Ok(d) => d,
            Err(err) => {
                if std::env::var("TETHYS_REQUIRE_LAVAPIPE").ok().as_deref() == Some("1") {
                    panic!("Lavapipe required but unavailable: {err}");
                }
                return;
            }
        };

        let (width, height) = (160, 120);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target = OffscreenTarget::new(&device, width, height, format).expect("OffscreenTarget");
        let mut bridge = SceneRenderBridge::new(&device, format).expect("SceneRenderBridge");
        let mut extractor = PresentationExtractor::new();
        assert_eq!(bridge.navmesh_cache_rebuild_count(), 0);

        use tethys_core::math::Vec2;
        use tethys_sim::{
            NavAgent, NavAgentFlags, NavGrid2D, NavGrid2DConfig, NavQueryConfig,
            StaticColliderSet2D, StaticColliderSpec2D, step_navigation_tick,
        };

        let mut b1 = StaticColliderSet2D::builder();
        b1.add_collider(StaticColliderSpec2D::cuboid(
            Vec2::new(0.0, 0.0),
            Vec2::new(0.5, 0.5),
        ));
        let nav1 = NavWorld::from(
            NavGrid2D::from_static_colliders(
                &b1.build().unwrap(),
                NavGrid2DConfig {
                    cell_size: 1.0,
                    plane: PhysicsPlane::XY,
                    bounds_min: Some([-4.0, -4.0]),
                    bounds_max: Some([4.0, 4.0]),
                    ..NavGrid2DConfig::default()
                },
            )
            .unwrap(),
        );

        let mut b2 = StaticColliderSet2D::builder();
        b2.add_collider(StaticColliderSpec2D::cuboid(
            Vec2::new(1.5, 0.5),
            Vec2::new(0.75, 0.5),
        ));
        let nav2 = NavWorld::from(
            NavGrid2D::from_static_colliders(
                &b2.build().unwrap(),
                NavGrid2DConfig {
                    cell_size: 1.0,
                    plane: PhysicsPlane::XY,
                    bounds_min: Some([-4.0, -4.0]),
                    bounds_max: Some([4.0, 4.0]),
                    ..NavGrid2DConfig::default()
                },
            )
            .unwrap(),
        );

        let mut world = World::with_seed(0);
        register_sim_defaults(
            &mut world,
            SimClock::new(1, 60).unwrap(),
            WorldProfileConfig::pure_2d(PhysicsPlane::XY),
        )
        .unwrap();
        let agent_entity = world.spawn_named("agent").unwrap();
        world
            .insert(
                agent_entity,
                Transform3D::from_translation(Vec3::new(-3.0, -2.0, 0.0)),
            )
            .unwrap();
        world
            .insert(
                agent_entity,
                NavAgent {
                    target: [3.0, -2.0, 0.0],
                    desired_velocity: [0.0; 3],
                    max_speed: 4.0,
                    arrival_radius: 0.35,
                    repath_interval_ticks: 15,
                    ticks_until_repath: 0,
                    flags: NavAgentFlags::ACTIVE | NavAgentFlags::HAS_TARGET,
                },
            )
            .unwrap();
        world.seal().unwrap();

        let mut nav_runtime = NavRuntimeState::new();
        step_navigation_tick(
            &mut world,
            &nav1,
            NavQueryConfig::default(),
            &mut nav_runtime,
        )
        .unwrap();
        assert!(!nav_runtime.is_empty());

        let camera_spec = CameraSpec {
            projection: CameraProjection::Orthographic,
            pos: [0.0, 0.0, 10.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: None,
            ortho_height: Some(10.0),
            near: 0.1,
            far: 50.0,
        };
        let environment = EnvironmentSpec::default();
        let entity_assets = BTreeMap::new();
        let geometry = SceneGeometrySummary {
            scene_dir: "scenes/test".to_owned(),
            scene_id: "test".to_owned(),
            static_colliders: Vec::new(),
            dynamic_colliders: Vec::new(),
        };
        let catalog = AssetCatalog::default();

        let ctx_nav1 = RenderSceneContext {
            camera_spec: &camera_spec,
            environment: &environment,
            world_profile: WorldProfile::Pure2D,
            physics_plane: PhysicsPlane::XY,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: &catalog,
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: Some(&nav1),
            nav_runtime: Some(&nav_runtime),
        };

        // Frame 0 with show_navmesh = false -> 0 rebuilds.
        let toggles_off = DebugToggles::default();
        bridge
            .render_world_to_target(
                &device,
                &world,
                &ctx_nav1,
                &mut extractor,
                0,
                1.0,
                &toggles_off,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .unwrap();
        assert_eq!(bridge.navmesh_cache_rebuild_count(), 0);
        let rgba_off = target.readback_rgba8(&device).unwrap();

        // Frame 1 with show_navmesh = true -> 1 rebuild, visible overlay pixels.
        let toggles_on = DebugToggles {
            show_navmesh: true,
            ..DebugToggles::default()
        };
        bridge
            .render_world_to_target(
                &device,
                &world,
                &ctx_nav1,
                &mut extractor,
                1,
                1.0,
                &toggles_on,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .unwrap();
        assert_eq!(bridge.navmesh_cache_rebuild_count(), 1);
        let rgba_nav_path1 = target.readback_rgba8(&device).unwrap();
        assert_ne!(
            rgba_off, rgba_nav_path1,
            "show_navmesh=true must visibly render navmesh overlay"
        );

        // Update agent target -> replan dynamic path while keeping the exact same NavWorld!
        world
            .get_mut::<NavAgent>(agent_entity)
            .unwrap()
            .unwrap()
            .target = [3.0, 2.5, 0.0];
        step_navigation_tick(
            &mut world,
            &nav1,
            NavQueryConfig::default(),
            &mut nav_runtime,
        )
        .unwrap();
        let ctx_nav1_path2 = RenderSceneContext {
            camera_spec: &camera_spec,
            environment: &environment,
            world_profile: WorldProfile::Pure2D,
            physics_plane: PhysicsPlane::XY,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: &catalog,
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: Some(&nav1),
            nav_runtime: Some(&nav_runtime),
        };
        bridge
            .render_world_to_target(
                &device,
                &world,
                &ctx_nav1_path2,
                &mut extractor,
                2,
                1.0,
                &toggles_on,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .unwrap();
        assert_eq!(
            bridge.navmesh_cache_rebuild_count(),
            1,
            "same NavWorld across frames must NOT rebuild static navmesh edges"
        );
        let rgba_nav_path2 = target.readback_rgba8(&device).unwrap();
        assert_ne!(
            rgba_nav_path1, rgba_nav_path2,
            "updated dynamic NavAgent path must reflect immediately on the next frame"
        );

        // Switch to nav2 -> static edge cache must rebuild once (count == 2).
        let ctx_nav2 = RenderSceneContext {
            nav_world: Some(&nav2),
            ..ctx_nav1_path2
        };
        bridge
            .render_world_to_target(
                &device,
                &world,
                &ctx_nav2,
                &mut extractor,
                3,
                1.0,
                &toggles_on,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .unwrap();
        assert_eq!(
            bridge.navmesh_cache_rebuild_count(),
            2,
            "switching NavWorld must rebuild static navmesh edge cache"
        );
        assert!(bridge.cached_navmesh_edges.is_some());

        // Transition to NavWorld::None -> cached static navmesh edges must be released immediately.
        let nav_none = NavWorld::None;
        let ctx_none = RenderSceneContext {
            nav_world: Some(&nav_none),
            ..ctx_nav1_path2
        };
        bridge
            .render_world_to_target(
                &device,
                &world,
                &ctx_none,
                &mut extractor,
                4,
                1.0,
                &toggles_on,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .unwrap();
        assert!(
            bridge.cached_navmesh_edges.is_none(),
            "transitioning to NavWorld::None must release cached static navmesh edges"
        );
        assert_eq!(bridge.navmesh_cache_rebuild_count(), 2);

        // Switch back to nav2 -> static edge cache must rebuild cleanly (count == 3).
        bridge
            .render_world_to_target(
                &device,
                &world,
                &ctx_nav2,
                &mut extractor,
                5,
                1.0,
                &toggles_on,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .unwrap();
        assert!(bridge.cached_navmesh_edges.is_some());
        assert_eq!(
            bridge.navmesh_cache_rebuild_count(),
            3,
            "switching back from NavWorld::None to a populated NavWorld must rebuild cleanly"
        );
    }
}
