//! End-to-End Offscreen Lavapipe & Live `Slang-Core` Acceptance Suite for Issue #21
//! (`T-21`: Real-Time 3D SDF + Irradiance Probe Global Illumination for `Full3D` Worlds).
//!
//! Proves ALL 5 acceptance criteria (`AC-1..AC-5`) against real offscreen Lavapipe GPU execution,
//! Rapier3D static colliders, `AssetPipeline`, `critic.check`, `SceneRenderBridge`, `argus.screenshot`,
//! and live Khronos `slangc`:
//! - **AC-1**: Zero trapped active probes across primitive `Cuboid`, cooked `trimesh_static` `.glb`,
//!   and open single-sided wall static colliders (`is_point_inside_static_colliders == false` and
//!   `min_clearance_m >= 0.10 m` for 100% of active probes), transform-aware `Gi3dProbeCacheKey`
//!   invalidation, and valid `DebugView::GiProbes` PNG distinct from `DebugView::Final`.
//! - **AC-2**: `critic.check` geometric wall guard emits `OPEN_NON_MANIFOLD_WALL` for single-sided
//!   quad walls and `WARN_THIN_STATIC_WALL` for `0.02 m` inline `Cuboid` and cooked `.glb` walls
//!   (including 45°-rotated / scaled), while closed `0.20 m` walls produce 0 wall warnings.
//! - **AC-3**: Real-time dynamic GI with a non-uniformly scaled thin door `(2.0, 2.5, 0.12)`
//!   (zero light leak when closed, immediate indirect radiance increase on Room B shaded wall when
//!   opened in both `Final` and `GiProbes` captures) and moving punctual light color bounce.
//! - **AC-4**: `fast_preview: true` deferred `*.tsdf` cooking, hollow-bounds AABB non-blackout guard
//!   on single-mesh rooms prior to `.tsdf` completion, async `Preview -> Final` GPU `Handle<SdfTag>`
//!   hot-swap on the next frame, stale-completion fencing, and VRAM unload symmetry.
//! - **AC-5**: `RenderProfile::WebLite` strict bypass (0 GI3D passes, 0 GI3D VRAM), all 20 canonical
//!   `Slang-Core` shaders portability + `naga 25` (`Capabilities::empty()`) + live `slangc` parity,
//!   `standalone-runtime` isolation, and end-to-end `argus.screenshot` `debug_view: "gi_probes"`.

#![deny(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::json;
use tethys_argus::{CheckOptions, CheckSeverity, SceneGeometrySummary, critic_check_with_assets};
use tethys_assets::{
    AssetCatalog, AssetPipeline, ColliderMode, CookQuality, CookedMesh, CookedMeshLod,
    CookedMeshSdf, CookedSubmesh, CookedVertex, IngestOptions,
};
use tethys_core::Handle;
use tethys_core::math::{Mat4, Quat, Vec3};
use tethys_ecs::{EntityId, World};
use tethys_mcp::{SessionPool, SharedProjectBase, call_tool, call_tool_with_attachments};
use tethys_player::{DebugToggles, RenderSceneContext, SceneRenderBridge};
use tethys_render::{
    AdapterPreference, BloomConfig, CameraProjectionMode, DebugView, ExtractedEntity,
    ForwardPlusPipeline, GI3D_MIN_PROBE_CLEARANCE_M, Gi3dConfig, Gi3dMode, Gi3dProbeCacheKey,
    Gi3dProbeGridSpec, GpuResourceRegistry, LibSlangCliBackend, MaterialTag, MeshTag,
    OffscreenTarget, PASS_GI3D_PROBE_DEBUG, PASS_GI3D_PROBE_UPDATE, PostProcessConfig,
    PresentationExtractor, PresentationFrame, PunctualLight, PunctualLightKind, RenderCamera,
    RenderDevice, RenderDeviceConfig, RenderEnvironment, RenderMaterial, RenderProfile,
    SPIRV_MAGIC, ScreenshotFormat, SdfTag, TiltShiftDofConfig, TiltShiftDofMode, TonemapOperator,
    encode_rgba8, is_point_inside_static_colliders, normalize_shader_line_endings,
    place_gi_probes_from_static_colliders, scan_slang_core_portability, validate_spirv_webgpu_core,
    validate_wgsl_webgpu_core,
};
use tethys_scene::{
    CameraProjection, CameraSpec, EntityAssetBindings, EnvironmentSpec, ProjectWorkspace,
};
use tethys_sim::{
    GlobalTransform3D, PhysicsPlane, PointLight, SimClock, StaticColliderSet3D,
    StaticColliderSpec3D, Transform3D, WorldProfile, WorldProfileConfig, register_sim_defaults,
};

/// File-local lock serializing Lavapipe GPU tests so Mesa/Lavapipe driver teardown never races.
static LAVAPIPE_TEST_LOCK: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static NONCE: AtomicU64 = AtomicU64::new(0);
        let n = NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_gi3d_acceptance_{tag}_{}_{}",
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp acceptance dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn acquire_lavapipe_device() -> Option<RenderDevice> {
    let require = std::env::var("TETHYS_REQUIRE_LAVAPIPE")
        .ok()
        .is_some_and(|v| v == "1");
    match RenderDevice::new_offscreen(
        RenderDeviceConfig::default().with_preference(AdapterPreference::SoftwareFallback),
    ) {
        Ok(dev) => Some(dev),
        Err(err) if require => {
            panic!("TETHYS_REQUIRE_LAVAPIPE=1 but Lavapipe RenderDevice failed: {err}")
        }
        Err(_) => RenderDevice::new_offscreen(RenderDeviceConfig::default()).ok(),
    }
}

fn require_slangc_or_skip() -> Option<LibSlangCliBackend> {
    let require = std::env::var("TETHYS_REQUIRE_SLANG")
        .ok()
        .is_some_and(|v| v == "1");
    match LibSlangCliBackend::discover() {
        Ok(backend) => Some(backend),
        Err(err) if require => {
            panic!("TETHYS_REQUIRE_SLANG=1 but real Khronos slangc discovery failed: {err:?}")
        }
        Err(_) => None,
    }
}

fn decode_png_rgba8(png_bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    let mut reader = decoder.read_info().expect("read png info");
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("decode png frame");
    assert_eq!(info.color_type, png::ColorType::Rgba);
    buf.truncate(info.buffer_size());
    (info.width, info.height, buf)
}

fn mean_box_luma(rgba: &[u8], width: u32, height: u32, cx: u32, cy: u32, half: u32) -> f32 {
    let x0 = cx.saturating_sub(half);
    let x1 = (cx + half).min(width.saturating_sub(1));
    let y0 = cy.saturating_sub(half);
    let y1 = (cy + half).min(height.saturating_sub(1));
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let idx = ((y * width + x) * 4) as usize;
            let luma = 0.2126 * f64::from(rgba[idx])
                + 0.7152 * f64::from(rgba[idx + 1])
                + 0.0722 * f64::from(rgba[idx + 2]);
            sum += luma;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / (count as f64)) as f32
    }
}

fn mean_box_rgb(rgba: &[u8], width: u32, height: u32, cx: u32, cy: u32, half: u32) -> [f32; 3] {
    let x0 = cx.saturating_sub(half);
    let x1 = (cx + half).min(width.saturating_sub(1));
    let y0 = cy.saturating_sub(half);
    let y1 = (cy + half).min(height.saturating_sub(1));
    let mut sum = [0.0_f64; 3];
    let mut count = 0_u64;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let idx = ((y * width + x) * 4) as usize;
            sum[0] += f64::from(rgba[idx]);
            sum[1] += f64::from(rgba[idx + 1]);
            sum[2] += f64::from(rgba[idx + 2]);
            count += 1;
        }
    }
    if count == 0 {
        [0.0; 3]
    } else {
        let inv = 1.0 / (count as f64);
        [
            (sum[0] * inv) as f32,
            (sum[1] * inv) as f32,
            (sum[2] * inv) as f32,
        ]
    }
}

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
        "nodes": [{ "name": "MeshNode", "mesh": 0 }],
        "materials": [{ "name": "default" }],
        "meshes": [{
            "name": "Mesh",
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

/// Builds a single-mesh inward-facing hollow room enclosure `[-hx..hx, -hy..hy, -hz..hz]`
/// whose world AABB completely encloses the interior cavity (exercises the hollow-bounds AABB
/// guard during `fast_preview: true` before `.tsdf` finishes baking!).
fn build_hollow_room_glb(hx: f32, hy: f32, hz: f32) -> Vec<u8> {
    let positions = [
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
    ];
    // Reversed winding so faces point inward into the room cavity.
    let indices: [u32; 36] = [
        0, 1, 2, 0, 2, 3, // -Z (inward +Z)
        4, 6, 5, 4, 7, 6, // +Z (inward -Z)
        0, 7, 4, 0, 3, 7, // -X (inward +X)
        1, 6, 2, 1, 5, 6, // +X (inward -X)
        0, 5, 1, 0, 4, 5, // -Y (inward +Y)
        3, 6, 7, 3, 2, 6, // +Y (inward -Y)
    ];
    build_glb(&positions, &indices)
}

fn build_unit_box_mesh() -> CookedMesh {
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
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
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
    CookedMesh {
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
    }
}

fn bake_unit_box_sdf() -> CookedMeshSdf {
    let dims = [24_u32, 24, 24];
    let bounds_min = [-0.75_f32, -0.75, -0.75];
    let bounds_max = [0.75_f32, 0.75, 0.75];
    let max_distance_m = 1.0_f32;
    let half = Vec3::splat(0.5);
    let mut voxels_i16 = Vec::with_capacity((dims[0] * dims[1] * dims[2]) as usize);
    for z in 0..dims[2] {
        let pz =
            bounds_min[2] + ((z as f32 + 0.5) / (dims[2] as f32)) * (bounds_max[2] - bounds_min[2]);
        for y in 0..dims[1] {
            let py = bounds_min[1]
                + ((y as f32 + 0.5) / (dims[1] as f32)) * (bounds_max[1] - bounds_min[1]);
            for x in 0..dims[0] {
                let px = bounds_min[0]
                    + ((x as f32 + 0.5) / (dims[0] as f32)) * (bounds_max[0] - bounds_min[0]);
                let q = Vec3::new(px.abs(), py.abs(), pz.abs()) - half;
                let outside = q.max(Vec3::ZERO).length();
                let inside = q.x.max(q.y.max(q.z)).min(0.0);
                let dist = outside + inside;
                let norm = (dist / max_distance_m).clamp(-1.0, 1.0);
                voxels_i16.push((norm * (i16::MAX as f32)).round() as i16);
            }
        }
    }
    CookedMeshSdf {
        dims,
        bounds_min,
        bounds_max,
        max_distance_m,
        is_closed_manifold: true,
        voxels_i16,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_entity_3d(
    id: u32,
    mesh_handle: Handle<MeshTag>,
    sdf_handle: Handle<SdfTag>,
    material_handle: Handle<MaterialTag>,
    pos: [f32; 3],
    rot: Quat,
    scale: [f32; 3],
    cast_shadows: bool,
) -> ExtractedEntity {
    let tf = GlobalTransform3D::from_mat4(Mat4::from_scale_rotation_translation(
        Vec3::from_array(scale),
        rot,
        Vec3::from_array(pos),
    ));
    ExtractedEntity {
        entity: EntityId {
            index: id,
            generation: 1,
        },
        stable_name: None,
        sim_prev_transform: tf,
        sim_curr_transform: tf,
        world_transform: tf,
        prev_world_transform: tf,
        mesh_handle,
        material_handle,
        sdf_handle,
        visible: true,
        cast_shadows,
        receive_shadows: true,
        flipbook: None,
        animation_pose: None,
        prev_animation_pose: None,
        reactive_weight: 0.0,
    }
}

fn disable_post_for_gi_measurement(pipeline: &mut ForwardPlusPipeline) {
    pipeline
        .set_post_process_config(PostProcessConfig {
            tonemap: TonemapOperator::Neutral,
            bloom: BloomConfig {
                enabled: false,
                ..BloomConfig::default()
            },
            dof: TiltShiftDofConfig {
                mode: TiltShiftDofMode::Disabled,
                ..TiltShiftDofConfig::default()
            },
        })
        .expect("disable bloom/dof for deterministic GI3D measurement");
}

#[test]
fn ac1_zero_trapped_active_probes_transform_aware_cache_and_debug_view() {
    let tmp = TempDirGuard::new("ac1");
    let root = tmp.path();
    std::fs::create_dir_all(root.join("walls")).expect("create walls dir");

    // Ingest BOTH a closed `trimesh_static` wall `.glb` AND an open single-sided quad wall `.glb`.
    std::fs::write(
        root.join("walls/closed_wall.glb"),
        build_box_glb(4.0, 3.0, 0.4),
    )
    .expect("write closed_wall.glb");
    std::fs::write(
        root.join("walls/open_quad.glb"),
        build_open_quad_glb(3.0, 3.0),
    )
    .expect("write open_quad.glb");

    let pipeline = AssetPipeline::open(root).expect("open AssetPipeline");
    let trimesh_opts = IngestOptions {
        collider_mode: Some(ColliderMode::TrimeshStatic),
        fast_preview: false,
        ..IngestOptions::default()
    };
    pipeline
        .ingest_asset("walls/closed_wall.glb", &trimesh_opts)
        .expect("ingest closed_wall.glb");
    pipeline
        .ingest_asset("walls/open_quad.glb", &trimesh_opts)
        .expect("ingest open_quad.glb");
    let catalog = AssetCatalog::load_from_project_root(root).expect("load catalog");

    let trimesh_shape = catalog
        .get_or_hydrate_collider("walls/closed_wall.glb", Vec3::ONE)
        .expect("hydrate closed_wall trimesh_static");
    let open_quad_shape = catalog
        .get_or_hydrate_collider("walls/open_quad.glb", Vec3::ONE)
        .expect("hydrate open_quad trimesh_static");

    // Build a multi-room corridor + doorway + L-corner combining primitive Cuboids, cooked
    // `trimesh_static` `.glb`, and an open single-sided wall.
    let build_scene_colliders = |trimesh_wall_z: f32| -> Arc<StaticColliderSet3D> {
        let mut b = StaticColliderSet3D::builder();
        // Floor & ceiling (primitive Cuboids)
        b.add_collider(StaticColliderSpec3D::cuboid(
            Vec3::new(0.0, -0.25, 0.0),
            Vec3::new(4.5, 0.25, 4.5),
        ));
        b.add_collider(StaticColliderSpec3D::cuboid(
            Vec3::new(0.0, 3.25, 0.0),
            Vec3::new(4.5, 0.25, 4.5),
        ));
        // L-corner primitive static Cuboid walls
        b.add_collider(StaticColliderSpec3D::cuboid(
            Vec3::new(-4.2, 1.5, 0.0),
            Vec3::new(0.3, 1.5, 4.5),
        ));
        b.add_collider(StaticColliderSpec3D::cuboid(
            Vec3::new(4.2, 1.5, 0.0),
            Vec3::new(0.3, 1.5, 4.5),
        ));
        // Interior doorway divider walls (left & right jambs around x in [-1, 1])
        b.add_collider(StaticColliderSpec3D::cuboid(
            Vec3::new(-2.6, 1.5, 0.0),
            Vec3::new(1.5, 1.5, 0.25),
        ));
        b.add_collider(StaticColliderSpec3D::cuboid(
            Vec3::new(2.6, 1.5, 0.0),
            Vec3::new(1.5, 1.5, 0.25),
        ));
        // Cooked closed `trimesh_static` `.glb` back wall
        b.add_collider(StaticColliderSpec3D::custom_shape(
            Vec3::new(0.0, 0.0, trimesh_wall_z),
            trimesh_shape.clone(),
        ));
        // Cooked open single-sided `.glb` partition wall
        b.add_collider(StaticColliderSpec3D::custom_shape(
            Vec3::new(0.0, 0.0, 3.8),
            open_quad_shape.clone(),
        ));
        b.build_arc().expect("build StaticColliderSet3D")
    };

    // Place the closed `0.4 m`-thick `trimesh_static` `.glb` wall centered at `z = -3.5`
    // (spanning `z in [-3.7, -3.3]`, `x in [-2.0, 2.0]`, `y in [0.0, 3.0]`), directly ON the raw
    // probe lattice plane `z = -3.5`!
    let static_set_a = build_scene_colliders(-3.5);
    let spec = Gi3dProbeGridSpec {
        origin: [-3.5, 0.4, -3.5],
        dims: [6, 3, 6],
        spacing: [1.35, 1.35, 1.35],
        min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M.max(0.10),
        max_offset_m: 0.75 * 1.35,
    };

    let in_trimesh_wall_aabb = |p: Vec3| -> bool {
        p.x > -2.0 && p.x < 2.0 && p.y > 0.0 && p.y < 3.0 && p.z > -3.7 && p.z < -3.3
    };

    // BEFORE placement: prove >= 1 raw grid point lies strictly inside BOTH the trimesh wall's
    // known geometric AABB AND `is_point_inside_static_colliders`.
    let mut raw_inside_trimesh_indices = Vec::new();
    for iz in 0..spec.dims[2] {
        for iy in 0..spec.dims[1] {
            for ix in 0..spec.dims[0] {
                let raw_pt = Vec3::new(
                    spec.origin[0] + (ix as f32) * spec.spacing[0],
                    spec.origin[1] + (iy as f32) * spec.spacing[1],
                    spec.origin[2] + (iz as f32) * spec.spacing[2],
                );
                if in_trimesh_wall_aabb(raw_pt)
                    && is_point_inside_static_colliders(&static_set_a, raw_pt)
                {
                    let flat_idx =
                        (iz * spec.dims[1] * spec.dims[0] + iy * spec.dims[0] + ix) as usize;
                    raw_inside_trimesh_indices.push(flat_idx);
                }
            }
        }
    }
    assert!(
        !raw_inside_trimesh_indices.is_empty(),
        "AC-1 setup must place >= 1 raw probe lattice point strictly inside the closed trimesh_static wall"
    );

    let grid =
        place_gi_probes_from_static_colliders(&static_set_a, &spec).expect("place GI3D probes");

    assert!(
        grid.active_count > 0,
        "room interiors must contain active GI3D probes"
    );
    let mut trapped_active = 0_usize;
    let mut trapped_in_trimesh_aabb = 0_usize;
    for probe in &grid.probes {
        if !probe.active {
            continue;
        }
        let pos = Vec3::from_array(probe.resolved_pos);
        if is_point_inside_static_colliders(&static_set_a, pos) {
            trapped_active += 1;
        }
        if in_trimesh_wall_aabb(pos) {
            trapped_in_trimesh_aabb += 1;
        }
        assert!(
            probe.min_clearance_m >= 0.10 - 1.0e-4,
            "active probe {:?} violated min_clearance_m >= 0.10 m (got {})",
            probe.resolved_pos,
            probe.min_clearance_m
        );
    }
    assert_eq!(
        trapped_active, 0,
        "AC-1 requires 0 active probes trapped inside any static wall collider"
    );
    assert_eq!(
        trapped_in_trimesh_aabb, 0,
        "AC-1 requires 0 active probes inside the closed trimesh_static wall AABB"
    );
    let mut resolved_trimesh_trapped_count = 0_usize;
    for &idx in &raw_inside_trimesh_indices {
        let probe = &grid.probes[idx];
        let pushed_cleanly =
            probe.active && probe.was_offset && probe.min_clearance_m >= 0.10 - 1.0e-4;
        let deactivated = !probe.active;
        assert!(
            pushed_cleanly || deactivated,
            "raw probe {idx} inside trimesh_static wall must be pushed out (was_offset && clearance >= 0.10 m) or deactivated: {probe:?}"
        );
        resolved_trimesh_trapped_count += 1;
    }
    assert!(
        resolved_trimesh_trapped_count >= 1,
        "at least one raw probe inside the trimesh_static wall must have been pushed out or deactivated"
    );

    // Mutating a static wall transform MUST invalidate `Gi3dProbeCacheKey`!
    let key_a = Gi3dProbeCacheKey::new(&static_set_a, &spec);
    let static_set_b = build_scene_colliders(-2.6);
    let key_b = Gi3dProbeCacheKey::new(&static_set_b, &spec);
    assert_ne!(
        key_a, key_b,
        "mutating a static wall transform must invalidate Gi3dProbeCacheKey"
    );

    // Offscreen Lavapipe PNG capture in `DebugView::GiProbes` vs `DebugView::Final`.
    let _gpu_guard = LAVAPIPE_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let Some(dev) = acquire_lavapipe_device() else {
        return;
    };

    let width = 128_u32;
    let height = 96_u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = OffscreenTarget::new(&dev, width, height, format).expect("OffscreenTarget");
    let mut render_pipeline = ForwardPlusPipeline::new(&dev, format).expect("ForwardPlusPipeline");
    render_pipeline
        .set_gi3d_config(Gi3dConfig {
            temporal_hysteresis: 1.0,
            ..Gi3dConfig::default()
        })
        .expect("set gi3d config");
    render_pipeline
        .set_gi3d_probe_grid_spec(Some(spec))
        .expect("set explicit probe grid spec");

    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let box_mesh = registry
        .upload_mesh(dev.device(), dev.queue(), "ac1_box", &build_unit_box_mesh())
        .expect("upload box");
    let box_sdf = registry
        .upload_mesh_sdf(
            dev.device(),
            dev.queue(),
            "ac1_box_sdf",
            &bake_unit_box_sdf(),
        )
        .expect("upload sdf");
    let wall_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.75, 0.76, 0.78, 1.0],
            roughness: 0.85,
            ..RenderMaterial::default()
        })
        .expect("wall mat");

    let camera = RenderCamera {
        position: [0.0, 1.5, 3.0],
        target: [0.0, 1.3, -3.5],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 40.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
    }
    .canonicalized();

    let entities = vec![
        make_entity_3d(
            1,
            box_mesh,
            box_sdf,
            wall_mat,
            [0.0, -0.25, 0.0],
            Quat::IDENTITY,
            [9.0, 0.5, 9.0],
            true,
        ),
        make_entity_3d(
            2,
            box_mesh,
            box_sdf,
            wall_mat,
            [0.0, 1.5, -3.5],
            Quat::IDENTITY,
            [4.0, 3.0, 0.4],
            true,
        ),
    ];

    let build_frame = |debug_view: DebugView,
                       tick: u64,
                       colliders: &Arc<StaticColliderSet3D>|
     -> PresentationFrame {
        PresentationFrame {
            tick,
            prev_tick: tick.saturating_sub(1),
            alpha: 1.0,
            reset_history: true,
            profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XZ,
            viewport: [width as f32, height as f32],
            render_profile: RenderProfile::IndieStandard,
            debug_view,
            scale_factor: 1.0,
            camera,
            environment: RenderEnvironment {
                ambient_color: [0.15, 0.18, 0.22],
                ambient_intensity: 0.35,
                clear_color: [0.04, 0.05, 0.08, 1.0],
            },
            punctual_lights: vec![PunctualLight {
                id: 1,
                priority: 10,
                position: [0.0, 2.0, -1.5],
                color: [1.0, 0.85, 0.55],
                intensity: 30.0,
                range: 8.0,
                kind: PunctualLightKind::Point,
            }],
            entities: entities.clone(),
            temporal_frame_index: tick,
            static_colliders_3d: Some(Arc::clone(colliders)),
            ..PresentationFrame::default()
        }
    };

    let final_frame = build_frame(DebugView::Final, 1, &static_set_a);
    render_pipeline
        .render_offscreen(&dev, &registry, &final_frame, &target)
        .expect("render AC-1 Final");
    let placements_1 = render_pipeline.gi3d_pass().placement_count();
    assert_eq!(placements_1, 1);
    let final_rgba = target.readback_rgba8(&dev).expect("readback Final");
    let final_png =
        encode_rgba8(ScreenshotFormat::Png, width, height, &final_rgba).expect("encode Final PNG");

    let probes_frame = build_frame(DebugView::GiProbes, 2, &static_set_a);
    render_pipeline
        .render_offscreen(&dev, &registry, &probes_frame, &target)
        .expect("render AC-1 GiProbes");
    assert_eq!(
        render_pipeline.gi3d_pass().placement_count(),
        placements_1,
        "identical static colliders must reuse cached Gi3dProbeGrid"
    );
    assert!(
        render_pipeline
            .last_executed_pass_names()
            .iter()
            .any(|p| p == PASS_GI3D_PROBE_DEBUG),
        "DebugView::GiProbes must execute PASS_GI3D_PROBE_DEBUG"
    );
    let probes_rgba = target.readback_rgba8(&dev).expect("readback GiProbes");
    let probes_png = encode_rgba8(ScreenshotFormat::Png, width, height, &probes_rgba)
        .expect("encode GiProbes PNG");
    let (pw, ph, decoded) = decode_png_rgba8(&probes_png);
    assert_eq!((pw, ph), (width, height));
    assert!(!decoded.is_empty());
    assert_ne!(
        probes_png, final_png,
        "DebugView::GiProbes PNG must visibly differ from DebugView::Final PNG"
    );

    // Mutated static wall set invalidates cached placement on the pipeline as well.
    let moved_frame = build_frame(DebugView::GiProbes, 3, &static_set_b);
    render_pipeline
        .render_offscreen(&dev, &registry, &moved_frame, &target)
        .expect("render AC-1 moved static wall");
    assert_eq!(
        render_pipeline.gi3d_pass().placement_count(),
        placements_1 + 1,
        "transform-mutated static collider set must trigger probe re-placement"
    );
}

#[test]
fn ac2_critic_check_geometric_wall_guard() {
    let tmp = TempDirGuard::new("ac2");
    let root = tmp.path();
    std::fs::create_dir_all(root.join("walls")).expect("create walls dir");
    std::fs::create_dir_all(root.join("scenes/guard/layers")).expect("create scene layers dir");

    // 1. Single-sided planar quad wall (`OPEN_NON_MANIFOLD_WALL`)
    std::fs::write(
        root.join("walls/open_quad.glb"),
        build_open_quad_glb(3.0, 2.5),
    )
    .expect("write open_quad.glb");
    // 2. Thin `0.02 m` cooked closed box wall (`WARN_THIN_STATIC_WALL`)
    std::fs::write(
        root.join("walls/thin_cooked.glb"),
        build_box_glb(3.0, 2.5, 0.02),
    )
    .expect("write thin_cooked.glb");
    // 3. Thick `0.20 m` cooked closed box wall (clean on its own; thin when scaled by 0.1 + 45 deg rotated!)
    std::fs::write(
        root.join("walls/thick_cooked.glb"),
        build_box_glb(3.0, 2.5, 0.20),
    )
    .expect("write thick_cooked.glb");

    let pipeline = AssetPipeline::open(root).expect("open AssetPipeline");
    let trimesh_opts = IngestOptions {
        collider_mode: Some(ColliderMode::TrimeshStatic),
        fast_preview: false,
        ..IngestOptions::default()
    };
    pipeline
        .ingest_asset("walls/open_quad.glb", &trimesh_opts)
        .expect("ingest open_quad.glb");
    pipeline
        .ingest_asset("walls/thin_cooked.glb", &trimesh_opts)
        .expect("ingest thin_cooked.glb");
    pipeline
        .ingest_asset("walls/thick_cooked.glb", &trimesh_opts)
        .expect("ingest thick_cooked.glb");

    let rot_45 = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);

    let project_toml = r#"
schema_version = 1
name = "ac2-wall-guard"
profile = "Full3D"
physics_plane = "XZ"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/guard/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
    std::fs::write(root.join("project.toml"), project_toml).expect("write project.toml");
    std::fs::write(
        root.join("scenes/guard/scene.json"),
        json!({
            "schema_version": 1,
            "id": "guard",
            "layers": ["main"],
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 2.0, 6.0],
                "target": [0.0, 1.0, 0.0],
                "up": [0.0, 1.0, 0.0],
                "fov_deg": 60.0,
                "near": 0.1,
                "far": 100.0
            }
        })
        .to_string(),
    )
    .expect("write scene.json");
    std::fs::write(
        root.join("scenes/guard/layers/main.layer.json"),
        json!({
            "schema_version": 1,
            "name": "main",
            "entities": [
                {
                    "id": "open_quad_wall",
                    "components": {
                        "Transform3D": { "pos": [-6.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] }
                    },
                    "assets": {
                        "mesh": "walls/open_quad.glb",
                        "use_mesh_collider": true
                    }
                },
                {
                    "id": "inline_thin_cuboid",
                    "components": {
                        "Transform3D": { "pos": [-2.0, 1.25, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                        "Collider": { "shape_kind": 0, "half_extents": [1.5, 1.25, 0.01], "flags": 1 }
                    }
                },
                {
                    "id": "cooked_thin_wall",
                    "components": {
                        "Transform3D": { "pos": [2.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] }
                    },
                    "assets": {
                        "mesh": "walls/thin_cooked.glb",
                        "use_mesh_collider": true
                    }
                },
                {
                    "id": "cooked_rotated_scaled_thin_wall",
                    "components": {
                        "Transform3D": {
                            "pos": [6.0, 0.0, 0.0],
                            "rot": [rot_45.x, rot_45.y, rot_45.z, rot_45.w],
                            "scale": [1.0, 1.0, 0.1]
                        }
                    },
                    "assets": {
                        "mesh": "walls/thick_cooked.glb",
                        "use_mesh_collider": true
                    }
                },
                {
                    "id": "closed_thick_wall",
                    "components": {
                        "Transform3D": { "pos": [10.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] }
                    },
                    "assets": {
                        "mesh": "walls/thick_cooked.glb",
                        "use_mesh_collider": true
                    }
                }
            ]
        })
        .to_string(),
    )
    .expect("write main.layer.json");

    let workspace = ProjectWorkspace::load_from_dir(root).expect("load workspace");
    let catalog = AssetCatalog::load_from_project_root(root).expect("load catalog");
    let report = critic_check_with_assets(
        &workspace,
        &BTreeMap::new(),
        &CheckOptions::default(),
        Some(&catalog),
    );

    assert!(
        report.ok,
        "advisory geometric wall warnings must keep report.ok == true; diagnostics: {:?}",
        report.diagnostics
    );

    let count_diag = |entity: &str, code: &str| -> usize {
        report
            .diagnostics
            .iter()
            .filter(|d| {
                d.entity.as_deref() == Some(entity)
                    && d.code == code
                    && d.severity == CheckSeverity::Warning
            })
            .count()
    };

    assert_eq!(
        count_diag("open_quad_wall", "OPEN_NON_MANIFOLD_WALL"),
        1,
        "single-sided planar quad wall must emit OPEN_NON_MANIFOLD_WALL Warning: {:?}",
        report.diagnostics
    );
    assert_eq!(
        count_diag("inline_thin_cuboid", "WARN_THIN_STATIC_WALL"),
        1,
        "0.02 m inline static Cuboid wall must emit WARN_THIN_STATIC_WALL Warning: {:?}",
        report.diagnostics
    );
    assert_eq!(
        count_diag("cooked_thin_wall", "WARN_THIN_STATIC_WALL"),
        1,
        "0.02 m cooked .glb static wall must emit WARN_THIN_STATIC_WALL Warning: {:?}",
        report.diagnostics
    );
    assert_eq!(
        count_diag("cooked_rotated_scaled_thin_wall", "WARN_THIN_STATIC_WALL"),
        1,
        "45-deg rotated & scaled 0.02 m cooked .glb static wall must emit WARN_THIN_STATIC_WALL Warning: {:?}",
        report.diagnostics
    );
    assert_eq!(
        count_diag("closed_thick_wall", "WARN_THIN_STATIC_WALL"),
        0,
        "closed 0.20 m wall must emit 0 WARN_THIN_STATIC_WALL warnings"
    );
    assert_eq!(
        count_diag("closed_thick_wall", "OPEN_NON_MANIFOLD_WALL"),
        0,
        "closed 0.20 m wall must emit 0 OPEN_NON_MANIFOLD_WALL warnings"
    );
}

#[test]
fn ac3_realtime_dynamic_gi_moving_light_and_non_uniform_thin_door() {
    let _gpu_guard = LAVAPIPE_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let Some(dev) = acquire_lavapipe_device() else {
        return;
    };

    let width = 96_u32;
    let height = 64_u32;
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let target = OffscreenTarget::new(&dev, width, height, format).expect("OffscreenTarget");
    let mut pipeline = ForwardPlusPipeline::new(&dev, format).expect("ForwardPlusPipeline");
    disable_post_for_gi_measurement(&mut pipeline);
    pipeline
        .set_gi3d_config(Gi3dConfig {
            temporal_hysteresis: 1.0,
            gi_intensity: 2.0,
            probe_spacing_m: 1.4,
            rays_per_probe: 48,
            sdf_step_limit: 24,
            ..Gi3dConfig::default()
        })
        .expect("set deterministic GI3D config");

    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let box_mesh = registry
        .upload_mesh(dev.device(), dev.queue(), "ac3_box", &build_unit_box_mesh())
        .expect("upload box");
    let box_sdf = registry
        .upload_mesh_sdf(
            dev.device(),
            dev.queue(),
            "ac3_box_sdf",
            &bake_unit_box_sdf(),
        )
        .expect("upload box sdf");

    let white_wall_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.92, 0.92, 0.92, 1.0],
            roughness: 0.85,
            ..RenderMaterial::default()
        })
        .expect("white_wall_mat");
    let dark_door_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.06, 0.06, 0.08, 1.0],
            roughness: 0.85,
            ..RenderMaterial::default()
        })
        .expect("dark_door_mat");

    // Part A: Two-room scene separated by a doorway fitted with a non-uniformly scaled thin door
    // `(2.0, 2.5, 0.12)` with uploaded `CookedMeshSdf`. Room A has a bright punctual light
    // (`range = 3.2 m` at `z = -2.0`, so zero direct light reaches Room B's shaded wall at `z = +2.8`).
    let mut static_builder = StaticColliderSet3D::builder();
    for (pos, half) in [
        ([0.0, -0.25, 0.0], [3.5, 0.25, 3.2]),  // floor
        ([0.0, 3.25, 0.0], [3.5, 0.25, 3.2]),   // ceiling
        ([-3.4, 1.5, 0.0], [0.2, 1.5, 3.2]),    // west wall
        ([3.4, 1.5, 0.0], [0.2, 1.5, 3.2]),     // east wall
        ([0.0, 1.5, -3.0], [3.5, 1.5, 0.2]),    // room A back wall
        ([0.0, 1.5, 3.0], [3.5, 1.5, 0.2]),     // room B shaded back wall
        ([-2.15, 1.5, 0.0], [1.25, 1.5, 0.18]), // divider left
        ([2.15, 1.5, 0.0], [1.25, 1.5, 0.18]),  // divider right
        ([0.0, 2.85, 0.0], [1.1, 0.35, 0.18]),  // lintel above doorway
    ] {
        static_builder.add_collider(StaticColliderSpec3D::cuboid(
            Vec3::from_array(pos),
            Vec3::from_array(half),
        ));
    }
    let static_colliders = static_builder.build_arc().expect("build room colliders");

    // Camera in Room B looking at the shaded wall at `z = +2.8`.
    let room_b_camera = RenderCamera {
        position: [0.0, 1.4, 1.0],
        target: [0.0, 1.4, 2.8],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 20.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: 55.0_f32.to_radians(),
        },
    }
    .canonicalized();

    let build_door_frame = |door_x: f32, debug_view: DebugView, tick: u64| -> PresentationFrame {
        let entities = vec![
            make_entity_3d(
                1,
                box_mesh,
                box_sdf,
                white_wall_mat,
                [0.0, -0.25, 0.0],
                Quat::IDENTITY,
                [7.0, 0.5, 6.4],
                true,
            ),
            make_entity_3d(
                2,
                box_mesh,
                box_sdf,
                white_wall_mat,
                [0.0, 3.25, 0.0],
                Quat::IDENTITY,
                [7.0, 0.5, 6.4],
                true,
            ),
            make_entity_3d(
                3,
                box_mesh,
                box_sdf,
                white_wall_mat,
                [-3.4, 1.5, 0.0],
                Quat::IDENTITY,
                [0.4, 3.0, 6.4],
                true,
            ),
            make_entity_3d(
                4,
                box_mesh,
                box_sdf,
                white_wall_mat,
                [3.4, 1.5, 0.0],
                Quat::IDENTITY,
                [0.4, 3.0, 6.4],
                true,
            ),
            make_entity_3d(
                5,
                box_mesh,
                box_sdf,
                white_wall_mat,
                [0.0, 1.5, -2.8],
                Quat::IDENTITY,
                [6.8, 3.0, 0.4],
                true,
            ),
            make_entity_3d(
                6,
                box_mesh,
                box_sdf,
                white_wall_mat,
                [-2.15, 1.5, 0.0],
                Quat::IDENTITY,
                [2.5, 3.0, 0.36],
                true,
            ),
            make_entity_3d(
                7,
                box_mesh,
                box_sdf,
                white_wall_mat,
                [2.15, 1.5, 0.0],
                Quat::IDENTITY,
                [2.5, 3.0, 0.36],
                true,
            ),
            make_entity_3d(
                8,
                box_mesh,
                box_sdf,
                white_wall_mat,
                [0.0, 2.85, 0.0],
                Quat::IDENTITY,
                [2.2, 0.7, 0.36],
                true,
            ),
            // Room B shaded target wall (`z = +2.8`, strictly outside Room A light's `3.2 m` range!)
            make_entity_3d(
                9,
                box_mesh,
                box_sdf,
                white_wall_mat,
                [0.0, 1.5, 2.8],
                Quat::IDENTITY,
                [6.8, 3.0, 0.4],
                true,
            ),
            // Non-uniformly scaled thin door `(2.0, 2.5, 0.12)`!
            make_entity_3d(
                10,
                box_mesh,
                box_sdf,
                dark_door_mat,
                [door_x, 1.25, 0.0],
                Quat::IDENTITY,
                [2.0, 2.5, 0.12],
                true,
            ),
        ];

        PresentationFrame {
            tick,
            prev_tick: tick.saturating_sub(1),
            alpha: 1.0,
            reset_history: false,
            profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XZ,
            viewport: [width as f32, height as f32],
            render_profile: RenderProfile::IndieStandard,
            debug_view,
            scale_factor: 1.0,
            camera: room_b_camera,
            environment: RenderEnvironment {
                ambient_color: [0.0, 0.0, 0.0],
                ambient_intensity: 0.0,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            },
            punctual_lights: vec![PunctualLight {
                id: 1,
                priority: 10,
                position: [0.0, 1.5, -2.0],
                color: [1.0, 0.86, 0.68],
                intensity: 48.0,
                range: 3.2,
                kind: PunctualLightKind::Point,
            }],
            entities,
            temporal_frame_index: tick,
            static_colliders_3d: Some(Arc::clone(&static_colliders)),
            ..PresentationFrame::default()
        }
    };

    // 1. Door CLOSED (`door_x = 0.0`) -> zero sphere-tracing light leak through `(2.0, 2.5, 0.12)`!
    let closed_final = build_door_frame(0.0, DebugView::Final, 1);
    pipeline
        .render_offscreen(&dev, &registry, &closed_final, &target)
        .expect("render closed door Final");
    let closed_final_rgba = target.readback_rgba8(&dev).expect("readback closed Final");
    let closed_luma = mean_box_luma(&closed_final_rgba, width, height, width / 2, height / 2, 10);

    let closed_probes = build_door_frame(0.0, DebugView::GiProbes, 2);
    pipeline
        .render_offscreen(&dev, &registry, &closed_probes, &target)
        .expect("render closed door GiProbes");
    let closed_probes_rgba = target
        .readback_rgba8(&dev)
        .expect("readback closed GiProbes");
    let closed_probes_png = encode_rgba8(ScreenshotFormat::Png, width, height, &closed_probes_rgba)
        .expect("encode closed GiProbes PNG");

    // 2. Door OPEN (`door_x = 2.4`) -> immediate indirect radiance increase on Room B shaded wall!
    let open_final = build_door_frame(2.4, DebugView::Final, 3);
    pipeline
        .render_offscreen(&dev, &registry, &open_final, &target)
        .expect("render open door Final");
    let open_final_rgba = target.readback_rgba8(&dev).expect("readback open Final");
    let open_luma = mean_box_luma(&open_final_rgba, width, height, width / 2, height / 2, 10);

    let open_probes = build_door_frame(2.4, DebugView::GiProbes, 4);
    pipeline
        .render_offscreen(&dev, &registry, &open_probes, &target)
        .expect("render open door GiProbes");
    let open_probes_rgba = target.readback_rgba8(&dev).expect("readback open GiProbes");
    let open_probes_png = encode_rgba8(ScreenshotFormat::Png, width, height, &open_probes_rgba)
        .expect("encode open GiProbes PNG");

    assert!(
        closed_luma < 8.0,
        "closed (2.0, 2.5, 0.12) thin door must prevent sphere-tracing light leak (got closed luma {closed_luma:.2})"
    );
    assert!(
        open_luma > closed_luma + 20.0,
        "opening thin door must measurably increase Room B indirect radiance immediately (closed={closed_luma:.2}, open={open_luma:.2})"
    );
    assert_ne!(
        closed_probes_png, open_probes_png,
        "DebugView::GiProbes capture must also visibly reflect dynamic door opening"
    );

    // Part B: Moving a punctual light immediately shifts indirect bounce color with zero baking!
    let red_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.95, 0.08, 0.05, 1.0],
            roughness: 0.85,
            ..RenderMaterial::default()
        })
        .expect("red_mat");
    let blue_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.05, 0.12, 0.95, 1.0],
            roughness: 0.85,
            ..RenderMaterial::default()
        })
        .expect("blue_mat");

    let bounce_camera = RenderCamera {
        position: [0.0, 1.2, 2.2],
        target: [0.0, 1.2, -1.8],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 25.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: 55.0_f32.to_radians(),
        },
    }
    .canonicalized();

    let bounce_entities = vec![
        // Red left wall (`x = -3.0`)
        make_entity_3d(
            20,
            box_mesh,
            box_sdf,
            red_mat,
            [-3.0, 1.5, 0.0],
            Quat::IDENTITY,
            [0.4, 3.2, 6.0],
            true,
        ),
        // Blue right wall (`x = +3.0`)
        make_entity_3d(
            21,
            box_mesh,
            box_sdf,
            blue_mat,
            [3.0, 1.5, 0.0],
            Quat::IDENTITY,
            [0.4, 3.2, 6.0],
            true,
        ),
        // White center receiver wall (`z = -1.8`)
        make_entity_3d(
            22,
            box_mesh,
            box_sdf,
            white_wall_mat,
            [0.0, 1.5, -1.8],
            Quat::IDENTITY,
            [6.4, 3.2, 0.4],
            true,
        ),
    ];

    let build_light_frame = |light_x: f32, tick: u64| -> PresentationFrame {
        PresentationFrame {
            tick,
            prev_tick: tick.saturating_sub(1),
            alpha: 1.0,
            reset_history: false,
            profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XZ,
            viewport: [width as f32, height as f32],
            render_profile: RenderProfile::IndieStandard,
            debug_view: DebugView::Final,
            scale_factor: 1.0,
            camera: bounce_camera,
            environment: RenderEnvironment {
                ambient_color: [0.0, 0.0, 0.0],
                ambient_intensity: 0.0,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            },
            punctual_lights: vec![PunctualLight {
                id: 99,
                priority: 10,
                position: [light_x, 1.5, -0.5],
                color: [1.0, 1.0, 1.0],
                intensity: 36.0,
                range: 1.7,
                kind: PunctualLightKind::Point,
            }],
            entities: bounce_entities.clone(),
            temporal_frame_index: tick,
            static_colliders_3d: None,
            ..PresentationFrame::default()
        }
    };

    let red_side = build_light_frame(-2.2, 5);
    pipeline
        .render_offscreen(&dev, &registry, &red_side, &target)
        .expect("render moving light near red wall");
    let red_rgb = mean_box_rgb(
        &target.readback_rgba8(&dev).expect("readback red bounce"),
        width,
        height,
        width / 2,
        height / 2,
        10,
    );

    let blue_side = build_light_frame(2.2, 6);
    pipeline
        .render_offscreen(&dev, &registry, &blue_side, &target)
        .expect("render moving light near blue wall");
    let blue_rgb = mean_box_rgb(
        &target.readback_rgba8(&dev).expect("readback blue bounce"),
        width,
        height,
        width / 2,
        height / 2,
        10,
    );

    assert!(
        red_rgb[0] > red_rgb[2] + 5.0,
        "light near red wall must produce warm red indirect bounce on white wall (got RGB {red_rgb:?})"
    );
    assert!(
        blue_rgb[2] > blue_rgb[0] + 5.0,
        "moving light near blue wall must immediately shift indirect bounce to blue (got RGB {blue_rgb:?})"
    );
}

#[test]
fn ac4_fast_preview_deferred_sdf_hollow_bounds_non_blackout_hotswap_and_unload_symmetry() {
    let _gpu_guard = LAVAPIPE_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let Some(dev) = acquire_lavapipe_device() else {
        return;
    };

    let tmp = TempDirGuard::new("ac4");
    let root = tmp.path();
    std::fs::create_dir_all(root.join("rooms")).expect("create rooms dir");

    let glb_rel = "rooms/hollow_room.glb";
    std::fs::write(root.join(glb_rel), build_hollow_room_glb(3.5, 2.5, 3.5))
        .expect("write hollow_room.glb");

    let asset_pipeline = AssetPipeline::open(root).expect("open AssetPipeline");
    let preview_opts = IngestOptions {
        collider_mode: Some(ColliderMode::None),
        fast_preview: true,
        ..IngestOptions::default()
    };

    // 1. Immediate foreground `Preview` MUST skip SDF baking and omit `"sdf"`.
    let preview_out = asset_pipeline
        .ingest_asset(glb_rel, &preview_opts)
        .expect("fast_preview ingest");
    assert_eq!(preview_out.cook_quality, CookQuality::Preview);
    assert!(
        !preview_out.cooked_artifacts.contains_key("sdf"),
        "fast_preview foreground manifest must omit 'sdf' artifact"
    );

    // Build an isolated `Preview` AssetCatalog snapshot BEFORE background jobs publish `Final`.
    let mut preview_catalog = AssetCatalog::new(Some(root.to_path_buf()));
    preview_catalog
        .upsert(preview_out.clone())
        .expect("upsert Preview manifest");

    // Set up a `World` containing the single-mesh hollow room + an interior PointLight.
    let mut world = World::with_seed(21);
    register_sim_defaults(
        &mut world,
        SimClock::default(),
        WorldProfileConfig::full_3d(),
    )
    .expect("register sim defaults");
    world.seal().expect("seal world");

    let room_ent = world.spawn_named("hollow_room").expect("spawn hollow_room");
    world
        .insert(room_ent, Transform3D::IDENTITY)
        .expect("room tf");
    world
        .insert(room_ent, GlobalTransform3D::IDENTITY)
        .expect("room gt");

    // Place a short-range punctual light near the `-X` side wall (`x = -3.5`) whose `2.8 m` range
    // does NOT reach the sampled `+Z` back wall (`z = +3.5`, distance > 5.0 m). The `+Z` wall's
    // inward normal `(0, 0, -1)` also faces away from the bridge's synthesized directional key
    // light (`-key_dir = (+0.4, +0.8, +0.45)`), and ambient is `[0, 0, 0]`, so the sampled back
    // wall receives ZERO direct light and can only be illuminated by indirect GI!
    let light_ent = world
        .spawn_named("interior_light")
        .expect("spawn interior_light");
    world
        .insert(
            light_ent,
            Transform3D::from_translation(Vec3::new(-2.6, 0.5, -1.0)),
        )
        .expect("light tf");
    world
        .insert(
            light_ent,
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(-2.6, 0.5, -1.0))),
        )
        .expect("light gt");
    world
        .insert(
            light_ent,
            PointLight {
                color: [1.0, 0.90, 0.72],
                intensity: 55.0,
                range: 2.8,
                flags: 0,
            },
        )
        .expect("insert PointLight");

    let camera_spec = CameraSpec {
        projection: CameraProjection::Perspective,
        pos: [0.0, 0.5, -2.2],
        target: [0.0, 0.5, 3.5],
        up: [0.0, 1.0, 0.0],
        fov_deg: Some(65.0),
        ortho_height: None,
        near: 0.1,
        far: 30.0,
    };
    let environment = EnvironmentSpec {
        ambient_color: [0.0, 0.0, 0.0],
        ambient_intensity: 0.0,
        clear_color: [0.0, 0.0, 0.0, 1.0],
        ..EnvironmentSpec::default()
    };
    let entity_assets = BTreeMap::from([(
        "hollow_room".to_owned(),
        EntityAssetBindings {
            mesh: Some(glb_rel.to_owned()),
            ..EntityAssetBindings::default()
        },
    )]);
    let geometry = SceneGeometrySummary {
        scene_dir: "scenes/hollow_room".to_owned(),
        scene_id: "hollow_room".to_owned(),
        static_colliders: Vec::new(),
        dynamic_colliders: Vec::new(),
    };

    let width = 96_u32;
    let height = 64_u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = OffscreenTarget::new(&dev, width, height, format).expect("OffscreenTarget");
    let mut bridge = SceneRenderBridge::new(&dev, format).expect("SceneRenderBridge");
    bridge
        .set_gi3d_config(Gi3dConfig {
            temporal_hysteresis: 1.0,
            gi_intensity: 1.8,
            ..Gi3dConfig::default()
        })
        .expect("set gi3d config");
    let mut extractor = PresentationExtractor::new();
    let toggles = DebugToggles::default();

    // 2a. Reference frame with `Gi3dMode::Disabled` on the EXACT same scene proves the sampled
    //     back wall receives zero direct light (ambient=0, short-range light out of range, back
    //     wall facing away from directional key light).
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
        .set_gi3d_config(Gi3dConfig {
            mode: Gi3dMode::Disabled,
            temporal_hysteresis: 1.0,
            gi_intensity: 1.8,
            ..Gi3dConfig::default()
        })
        .expect("disable GI3D for reference frame");
    bridge
        .render_world_to_target(
            &dev,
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
        .expect("render hollow room with Gi3dMode::Disabled");
    let disabled_rgba = target
        .readback_rgba8(&dev)
        .expect("readback Gi3dMode::Disabled room");
    let disabled_luma = mean_box_luma(&disabled_rgba, width, height, width / 2, height / 2, 16);
    assert!(
        disabled_luma < 2.0,
        "sampled back wall must receive zero direct light when GI3D is Disabled (got luma {disabled_luma:.2})"
    );

    // 2b. Re-enable GI3D and render BEFORE `.tsdf` finishes -> `cached_sdf_count() == 0`,
    //     hollow-bounds AABB guard prevents single-mesh room interior blackout so indirect GI
    //     visibly illuminates the zero-direct-light back wall!
    bridge
        .set_gi3d_config(Gi3dConfig {
            mode: Gi3dMode::Enabled,
            temporal_hysteresis: 1.0,
            gi_intensity: 2.2,
            ..Gi3dConfig::default()
        })
        .expect("re-enable GI3D for Preview frame");
    bridge
        .render_world_to_target(
            &dev,
            &world,
            &preview_ctx,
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
        .expect("render hollow room during Preview");
    assert_eq!(bridge.cached_sdf_count(), 0);
    assert_eq!(bridge.cached_sdf_handle(glb_rel), None);
    let preview_rgba = target.readback_rgba8(&dev).expect("readback Preview room");
    let preview_luma = mean_box_luma(&preview_rgba, width, height, width / 2, height / 2, 16);
    assert!(
        preview_luma > disabled_luma + 10.0,
        "hollow-bounds AABB guard must keep indirect GI active before .tsdf finishes (disabled={disabled_luma:.2}, preview={preview_luma:.2})"
    );
    let vram_before_sdf = bridge.uploaded_vram_bytes();

    // 3. Wait for generation-fenced background Final upgrade -> reload catalog, assert `sdf.tsdf`,
    //    and verify `SceneRenderBridge` hot-swaps `Handle<SdfTag>` cleanly on the very next frame!
    asset_pipeline.wait_background_jobs();
    assert_eq!(asset_pipeline.pending_background_jobs(), 0);

    let final_catalog = AssetCatalog::load_from_project_root(root).expect("load Final catalog");
    let final_manifest = final_catalog
        .get(glb_rel)
        .expect("Final manifest in catalog");
    assert_eq!(final_manifest.cook_quality, CookQuality::Final);
    let sdf_rel = final_manifest
        .cooked_artifacts
        .get("sdf")
        .expect("Final manifest must contain cooked_artifacts['sdf']");
    assert!(
        sdf_rel.ends_with(".tsdf"),
        "expected .tsdf artifact path, got {sdf_rel}"
    );
    assert!(
        root.join(sdf_rel).is_file(),
        "background upgrade must persist sdf.tsdf on disk"
    );

    let final_ctx = RenderSceneContext {
        catalog: &final_catalog,
        ..preview_ctx
    };
    bridge
        .render_world_to_target(
            &dev,
            &world,
            &final_ctx,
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
        .expect("render hollow room after Final SDF hot-swap");

    assert_eq!(bridge.cached_sdf_count(), 1);
    let swapped_handle = bridge
        .cached_sdf_handle(glb_rel)
        .expect("SceneRenderBridge must hot-swap Handle<SdfTag> on Final upgrade");
    assert!(swapped_handle.is_valid());
    let vram_with_sdf = bridge.uploaded_vram_bytes();
    assert!(
        vram_with_sdf > vram_before_sdf,
        "uploading sdf.tsdf must increase uploaded_vram_bytes ({vram_with_sdf} > {vram_before_sdf})"
    );
    let final_rgba = target
        .readback_rgba8(&dev)
        .expect("readback Final SDF hot-swapped room");
    let final_luma = mean_box_luma(&final_rgba, width, height, width / 2, height / 2, 16);
    assert!(
        final_luma > disabled_luma + 10.0,
        "upgraded Final SDF room must remain cleanly lit by indirect GI with no blackout (disabled={disabled_luma:.2}, final={final_luma:.2})"
    );

    // 4. Unload/eviction symmetry returns `uploaded_vram_bytes()` to exact baseline and stale
    //    completions for unloaded assets are ignored!
    let empty_scene_assets = BTreeSet::new();
    assert_eq!(bridge.unload_scene_sdfs(&empty_scene_assets), 1);
    assert_eq!(bridge.cached_sdf_count(), 0);
    assert_eq!(bridge.cached_sdf_handle(glb_rel), None);
    assert_eq!(
        bridge.uploaded_vram_bytes(),
        vram_before_sdf,
        "unloading scene SDFs must return uploaded_vram_bytes() to exact baseline"
    );

    let cooked_sdf = final_catalog
        .load_cooked_sdf(glb_rel)
        .expect("load_cooked_sdf");
    let stale_res = bridge
        .apply_async_sdf_completion(
            &dev,
            &final_catalog,
            glb_rel,
            &final_manifest.content_hash,
            &empty_scene_assets,
            &cooked_sdf,
        )
        .expect("stale completion fenced");
    assert_eq!(
        stale_res, None,
        "stale async SDF completion for an unloaded scene asset must be ignored"
    );
    assert_eq!(bridge.uploaded_vram_bytes(), vram_before_sdf);
}

#[test]
fn ac5_weblite_strict_bypass_20_shader_slang_core_parity_and_mcp_gi_probes() {
    // Part A: Verify all 20 canonical `Slang-Core` shaders + checked-in WGSL + optional live slangc.
    let root = repo_root();
    let slang_dir = root.join("crates/tethys-render/shaders/slang");
    let generated_dir = root.join("crates/tethys-render/src/shaders/generated");

    let mut stems: Vec<String> = std::fs::read_dir(&slang_dir)
        .expect("read crates/tethys-render/shaders/slang")
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if path.extension().and_then(|e| e.to_str()) == Some("slang") {
                path.file_stem().and_then(|s| s.to_str()).map(str::to_owned)
            } else {
                None
            }
        })
        .collect();
    stems.sort();

    let expected_21 = vec![
        "bloom_downsample".to_owned(),
        "bloom_upsample".to_owned(),
        "dof_bokeh".to_owned(),
        "dof_coc".to_owned(),
        "gi3d_probe_debug".to_owned(),
        "gi3d_probe_update".to_owned(),
        "lighting_audit".to_owned(),
        "pixel_art_aa".to_owned(),
        "post_tonemap".to_owned(),
        "prepass_mesh".to_owned(),
        "prepass_sprite".to_owned(),
        "rc2d_cascade".to_owned(),
        "rc2d_jfa_distance".to_owned(),
        "rc2d_jfa_seed".to_owned(),
        "rc2d_jfa_step".to_owned(),
        "rc2d_scene_mesh".to_owned(),
        "rc2d_scene_sprite".to_owned(),
        "sdsm_build_cascades".to_owned(),
        "sdsm_depth_reduce".to_owned(),
        "tsr_resolve".to_owned(),
        "tsr_sharpen".to_owned(),
    ];
    assert_eq!(stems.len(), 21);
    assert_eq!(
        stems, expected_21,
        "expected all 21 canonical Slang-Core shaders"
    );

    // Always validate portability pre-scan and checked-in WGSL WebGPU Core (`Capabilities::empty()`)
    // even when `slangc` is not installed.
    for stem in &stems {
        let slang_path = slang_dir.join(format!("{stem}.slang"));
        let wgsl_path = generated_dir.join(format!("{stem}.wgsl"));
        let canonical_rel = format!("crates/tethys-render/shaders/slang/{stem}.slang");

        let slang_src = std::fs::read_to_string(&slang_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", slang_path.display()));
        let scan_diags = scan_slang_core_portability(&canonical_rel, &slang_src);
        assert!(
            scan_diags.is_empty(),
            "Slang-Core portability pre-scan failed for {canonical_rel}: {scan_diags:?}"
        );

        let checked_in_wgsl = std::fs::read_to_string(&wgsl_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", wgsl_path.display()));
        validate_wgsl_webgpu_core(&checked_in_wgsl).unwrap_or_else(|e| {
            panic!("naga 25 Capabilities::empty() WGSL validation failed for {stem}: {e:?}")
        });
    }

    // Live `slangc` WGSL & SPIR-V dual parity whenever `slangc` is installed.
    if let Some(backend) = require_slangc_or_skip() {
        let temp_dir = TempDirGuard::new("ac5_slang_20");
        for stem in &stems {
            let slang_path = slang_dir.join(format!("{stem}.slang"));
            let checked_in_wgsl_path = generated_dir.join(format!("{stem}.wgsl"));
            let out_wgsl = temp_dir.path().join(format!("{stem}.wgsl"));
            let out_spv = temp_dir.path().join(format!("{stem}.spv"));

            let wgsl_out = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args(["-target", "wgsl", "-matrix-layout-column-major", "-o"])
                .arg(&out_wgsl)
                .output()
                .expect("run slangc for WGSL");
            assert!(
                wgsl_out.status.success(),
                "slangc WGSL compile failed for {stem}: {}",
                String::from_utf8_lossy(&wgsl_out.stderr)
            );

            let spv_out = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args([
                    "-target",
                    "spirv",
                    "-emit-spirv-directly",
                    "-fvk-use-entrypoint-name",
                    "-matrix-layout-column-major",
                    "-o",
                ])
                .arg(&out_spv)
                .output()
                .expect("run slangc for SPIR-V");
            assert!(
                spv_out.status.success(),
                "slangc SPIR-V compile failed for {stem}: {}",
                String::from_utf8_lossy(&spv_out.stderr)
            );

            let compiled_wgsl = std::fs::read_to_string(&out_wgsl).expect("read compiled WGSL");
            let checked_in_wgsl =
                std::fs::read_to_string(&checked_in_wgsl_path).expect("read checked-in WGSL");
            assert_eq!(
                normalize_shader_line_endings(&compiled_wgsl),
                normalize_shader_line_endings(&checked_in_wgsl),
                "checked-in WGSL drifted from live slangc output for {stem}"
            );

            let spv_bytes = std::fs::read(&out_spv).expect("read compiled SPIR-V");
            assert!(spv_bytes.len() >= 4 && spv_bytes.len() % 4 == 0);
            let spv_words: Vec<u32> = spv_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(spv_words[0], SPIRV_MAGIC);
            validate_spirv_webgpu_core(&spv_words).unwrap_or_else(|e| {
                panic!("naga 25 Capabilities::empty() SPIR-V validation failed for {stem}: {e:?}")
            });
        }
    }

    // Verify `standalone-runtime` isolation for `tethys-render`.
    let tree_out = Command::new("cargo")
        .current_dir(&root)
        .args([
            "tree",
            "-p",
            "tethys-render",
            "--no-default-features",
            "--features",
            "standalone-runtime",
            "--locked",
        ])
        .output()
        .expect("run cargo tree for tethys-render standalone-runtime");
    assert!(
        tree_out.status.success(),
        "cargo tree failed: {}",
        String::from_utf8_lossy(&tree_out.stderr)
    );
    let tree = String::from_utf8_lossy(&tree_out.stdout);
    for forbidden in ["winit", "rfd", "slang"] {
        assert!(
            !tree.lines().any(|line| {
                let trimmed = line.trim_start_matches(|c: char| !c.is_ascii_alphanumeric());
                trimmed.starts_with(&format!("{forbidden} "))
                    || trimmed.starts_with(&format!("{forbidden}-"))
            }),
            "forbidden crate `{forbidden}` leaked into tethys-render standalone-runtime:\n{tree}"
        );
    }

    // Part B: `RenderProfile::WebLite` strict bypass (0 GI3D passes, 0 GI3D VRAM).
    let _gpu_guard = LAVAPIPE_TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let Some(dev) = acquire_lavapipe_device() else {
        return;
    };

    let width = 96_u32;
    let height = 64_u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = OffscreenTarget::new(&dev, width, height, format).expect("OffscreenTarget");
    let mut pipeline = ForwardPlusPipeline::new(&dev, format).expect("ForwardPlusPipeline");
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let box_mesh = registry
        .upload_mesh(dev.device(), dev.queue(), "wl_box", &build_unit_box_mesh())
        .expect("upload wl_box");
    let box_sdf = registry
        .upload_mesh_sdf(dev.device(), dev.queue(), "wl_sdf", &bake_unit_box_sdf())
        .expect("upload wl_sdf");
    let wall_mat = registry
        .register_material(RenderMaterial::default())
        .expect("register wall_mat");

    let weblite_frame = PresentationFrame {
        tick: 1,
        prev_tick: 0,
        alpha: 1.0,
        reset_history: true,
        profile: WorldProfile::Full3D,
        physics_plane: PhysicsPlane::XZ,
        viewport: [width as f32, height as f32],
        render_profile: RenderProfile::WebLite,
        debug_view: DebugView::Final,
        scale_factor: 1.0,
        camera: RenderCamera {
            position: [0.0, 1.5, 4.0],
            target: [0.0, 0.5, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 40.0,
            projection: CameraProjectionMode::Perspective {
                fov_y_rad: 60.0_f32.to_radians(),
            },
        }
        .canonicalized(),
        entities: vec![make_entity_3d(
            1,
            box_mesh,
            box_sdf,
            wall_mat,
            [0.0, 0.0, 0.0],
            Quat::IDENTITY,
            [2.0, 2.0, 2.0],
            true,
        )],
        ..PresentationFrame::default()
    };
    pipeline
        .render_offscreen(&dev, &registry, &weblite_frame, &target)
        .expect("render WebLite Full3D");
    assert!(
        !pipeline
            .last_executed_pass_names()
            .iter()
            .any(|p| p == PASS_GI3D_PROBE_UPDATE || p == PASS_GI3D_PROBE_DEBUG),
        "RenderProfile::WebLite must execute 0 GI3D passes on Full3D"
    );
    assert_eq!(
        pipeline.gi3d_pass().persistent_vram_bytes(),
        0,
        "RenderProfile::WebLite must allocate 0 GI3D VRAM bytes on Full3D"
    );

    // Bridge-level WebLite 0-SDF-VRAM bypass check even when a bound mesh has a cooked `sdf.tsdf`.
    let wl_tmp = TempDirGuard::new("ac5_weblite_bridge");
    let wl_root = wl_tmp.path();
    std::fs::create_dir_all(wl_root.join("meshes")).expect("create wl meshes dir");
    let wl_glb = "meshes/box.glb";
    std::fs::write(wl_root.join(wl_glb), build_box_glb(2.0, 2.0, 2.0)).expect("write wl box.glb");
    let wl_pipe = AssetPipeline::open(wl_root).expect("open wl AssetPipeline");
    let wl_manifest = wl_pipe
        .ingest_asset(
            wl_glb,
            &IngestOptions {
                collider_mode: Some(ColliderMode::None),
                fast_preview: false,
                ..IngestOptions::default()
            },
        )
        .expect("ingest wl box.glb");
    assert!(
        wl_manifest.cooked_artifacts.contains_key("sdf"),
        "expected cooked sdf.tsdf for WebLite bypass verification"
    );
    let wl_final_catalog = AssetCatalog::load_from_project_root(wl_root).expect("load wl catalog");
    let mut wl_no_sdf_manifest = wl_manifest.clone();
    wl_no_sdf_manifest.cooked_artifacts.remove("sdf");
    let mut wl_no_sdf_catalog = AssetCatalog::new(Some(wl_root.to_path_buf()));
    wl_no_sdf_catalog
        .upsert(wl_no_sdf_manifest)
        .expect("upsert no-sdf manifest");

    let wl_dev = RenderDevice::new_offscreen(
        RenderDeviceConfig::default()
            .with_profile(RenderProfile::WebLite)
            .with_preference(AdapterPreference::SoftwareFallback),
    )
    .expect("WebLite Lavapipe device");
    let wl_target = OffscreenTarget::new(&wl_dev, width, height, format).expect("wl target");
    let mut wl_bridge = SceneRenderBridge::new(&wl_dev, format).expect("wl SceneRenderBridge");
    let mut wl_extractor = PresentationExtractor::new();
    let mut wl_world = World::with_seed(5);
    register_sim_defaults(
        &mut wl_world,
        SimClock::default(),
        WorldProfileConfig::full_3d(),
    )
    .expect("register defaults");
    wl_world.seal().expect("seal wl_world");
    let wl_ent = wl_world.spawn_named("wl_box").expect("spawn wl_box");
    wl_world
        .insert(wl_ent, Transform3D::IDENTITY)
        .expect("wl tf");
    wl_world
        .insert(wl_ent, GlobalTransform3D::IDENTITY)
        .expect("wl gt");
    let wl_camera = CameraSpec {
        projection: CameraProjection::Perspective,
        pos: [0.0, 1.5, 4.0],
        target: [0.0, 0.5, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: Some(60.0),
        ortho_height: None,
        near: 0.1,
        far: 40.0,
    };
    let wl_env = EnvironmentSpec::default();
    let wl_assets = BTreeMap::from([(
        "wl_box".to_owned(),
        EntityAssetBindings {
            mesh: Some(wl_glb.to_owned()),
            ..EntityAssetBindings::default()
        },
    )]);
    let wl_geom = SceneGeometrySummary {
        scene_dir: "scenes/wl".to_owned(),
        scene_id: "wl".to_owned(),
        static_colliders: Vec::new(),
        dynamic_colliders: Vec::new(),
    };
    let wl_toggles = DebugToggles::default();
    let wl_no_sdf_ctx = RenderSceneContext {
        camera_spec: &wl_camera,
        environment: &wl_env,
        world_profile: WorldProfile::Full3D,
        physics_plane: PhysicsPlane::XZ,
        entity_assets: &wl_assets,
        geometry: &wl_geom,
        catalog: &wl_no_sdf_catalog,
        ui_tree: None,
        scale_factor: 1.0,
        nav_world: None,
        nav_runtime: None,
    };
    wl_bridge
        .render_world_to_target(
            &wl_dev,
            &wl_world,
            &wl_no_sdf_ctx,
            &mut wl_extractor,
            0,
            1.0,
            &wl_toggles,
            wl_target.texture(),
            wl_target.view(),
            width,
            height,
            format,
        )
        .expect("render WebLite bridge without sdf");
    let wl_baseline_vram = wl_bridge.uploaded_vram_bytes();
    let wl_final_ctx = RenderSceneContext {
        catalog: &wl_final_catalog,
        ..wl_no_sdf_ctx
    };
    wl_bridge
        .render_world_to_target(
            &wl_dev,
            &wl_world,
            &wl_final_ctx,
            &mut wl_extractor,
            1,
            1.0,
            &wl_toggles,
            wl_target.texture(),
            wl_target.view(),
            width,
            height,
            format,
        )
        .expect("render WebLite bridge with cooked sdf");
    assert_eq!(
        wl_bridge.cached_sdf_count(),
        0,
        "SceneRenderBridge on WebLite must cache 0 GPU SDFs"
    );
    assert_eq!(wl_bridge.cached_sdf_handle(wl_glb), None);
    assert_eq!(
        wl_bridge.uploaded_vram_bytes(),
        wl_baseline_vram,
        "SceneRenderBridge on WebLite must allocate 0 SDF slab VRAM bytes"
    );
    assert_eq!(wl_bridge.gi3d_pass().persistent_vram_bytes(), 0);

    // Part C: End-to-end `argus.screenshot` MCP tool with `debug_view: "gi_probes"` on Lavapipe.
    let mcp_tmp = TempDirGuard::new("ac5_mcp");
    let mcp_root = mcp_tmp.path();
    std::fs::create_dir_all(mcp_root.join("scenes/demo/layers")).expect("create mcp scene dir");
    let mcp_project_toml = r#"
schema_version = 1
name = "ac5-mcp-gi-probes"
profile = "Full3D"
physics_plane = "XZ"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/demo/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
    std::fs::write(mcp_root.join("project.toml"), mcp_project_toml).expect("write project.toml");
    std::fs::write(
        mcp_root.join("scenes/demo/scene.json"),
        json!({
            "schema_version": 1,
            "id": "demo",
            "layers": ["main"],
            "camera": {
                "projection": "perspective",
                "pos": [0.0, 2.0, 4.5],
                "target": [0.0, 1.0, 0.0],
                "up": [0.0, 1.0, 0.0],
                "fov_deg": 60.0,
                "near": 0.1,
                "far": 100.0
            }
        })
        .to_string(),
    )
    .expect("write scene json");
    std::fs::write(
        mcp_root.join("scenes/demo/layers/main.layer.json"),
        json!({
            "schema_version": 1,
            "name": "main",
            "entities": [
                {
                    "id": "floor",
                    "components": {
                        "Transform3D": { "pos": [0.0, -0.25, 0.0], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                        "Collider": { "shape_kind": 0, "half_extents": [4.0, 0.25, 4.0], "flags": 1 }
                    }
                },
                {
                    "id": "wall",
                    "components": {
                        "Transform3D": { "pos": [0.0, 1.5, -2.5], "rot": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                        "Collider": { "shape_kind": 0, "half_extents": [4.0, 1.5, 0.25], "flags": 1 }
                    }
                }
            ]
        })
        .to_string(),
    )
    .expect("write main.layer.json");

    let base = SharedProjectBase::load_from_dir(mcp_root).expect("load SharedProjectBase");
    let pool = SessionPool::new(base);
    let forked = call_tool(&pool, None, "session.fork", json!({})).expect("session.fork");
    let sid = forked["session_id"].as_str().unwrap().to_owned();
    let play = call_tool(
        &pool,
        None,
        "critic.play",
        json!({
            "session_id": sid,
            "scenario": { "kind": "timeline", "entries": [] },
            "seeds": [1],
            "max_ticks": 3
        }),
    )
    .expect("critic.play");
    let run_id = play["run_id"].as_str().unwrap().to_owned();

    let shot_probes = call_tool_with_attachments(
        &pool,
        None,
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 0,
            "resolution": [96, 64],
            "debug_view": "gi_probes",
            "format": "png"
        }),
    )
    .expect("argus.screenshot gi_probes");
    assert_eq!(shot_probes.structured["debug_view"], "gi_probes");
    let img = shot_probes.image.expect("gi_probes PNG attachment");
    assert_eq!(img.mime_type, "image/png");
    let png_bytes =
        base64::Engine::decode(&base64::engine::general_purpose::STANDARD, &img.base64_data)
            .expect("decode base64 PNG");
    let (pw, ph, rgba) = decode_png_rgba8(&png_bytes);
    assert_eq!((pw, ph), (96, 64));
    assert_eq!(rgba.len(), (96 * 64 * 4) as usize);

    let shot_final = call_tool_with_attachments(
        &pool,
        None,
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 0,
            "resolution": [96, 64],
            "debug_view": "final",
            "format": "png"
        }),
    )
    .expect("argus.screenshot final");
    assert_ne!(
        shot_probes.structured["image_blake3"], shot_final.structured["image_blake3"],
        "argus.screenshot gi_probes must render probe overlay distinct from final"
    );
}
