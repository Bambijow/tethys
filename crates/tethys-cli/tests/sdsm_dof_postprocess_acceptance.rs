//! End-to-End Offscreen Lavapipe & Live `Slang-Core` Acceptance Suite for Issue #19
//! (`T-19`: Auto-Calibrated SDSM Shadows, Resolution-Normalized Tilt-Shift Bokeh DoF,
//! Energy-Conserving Jimenez Bloom, and Filmic AgX/ACES/Neutral Post-Processing).
//!
//! Proves ALL 5 acceptance criteria (AC-1..AC-5) against real offscreen Lavapipe GPU execution
//! and live Khronos `slangc` (`TETHYS_REQUIRE_LAVAPIPE=1`, `TETHYS_REQUIRE_SLANG=1`):
//! - **AC-1**: Zero manual `shadow_bias` / `cascade_splits` required in `scene.json` or
//!   `tethys-scene` schema; 4-cascade GPU SDSM executes with `256`-byte dynamic uniform stride
//!   and zero WebGPU Core validation errors, tightens cascades over narrow visible depth, and
//!   handles empty/all-sky frames cleanly.
//! - **AC-2**: Analytical normal-offset auto-bias eliminates shadow acne on diagonal off-axis
//!   sloped receivers and peter-panning at ground-contact bases; alpha-cutout HD-2D sprites keep
//!   transparent silhouette texels from occluding background geometry under `LoadOp::Load`
//!   depth reuse; both real Vertical Slices (`examples/slice-hd2d` and `examples/slice-3d`)
//!   render cleanly offscreen with zero `wgpu` validation errors.
//! - **AC-3**: HD-2D Tilt-Shift Bokeh DoF executes automatically under `TiltShiftDofMode::AutoHd2D`,
//!   preserves center focal sharpness while progressively blurring top and bottom bands, composes
//!   cleanly with `MitTsr` (`0.7x`) + SDSM + Bloom using TSR's `R32Float` linear depth, and is
//!   strictly bypassed on `Full3D` (default), `Pure2D`, and non-`Final` `DebugView`s.
//! - **AC-4**: `TonemapOperator::{AgX, AcesFilmic, Neutral}` produce distinct finite outputs;
//!   `BloomConfig::default()` produces measurable radial HDR glow around bright emissive geometry
//!   without washing out SDR surfaces and culls `PASS_BLOOM_*` when disabled; `WorldProfile::Pure2D`
//!   bypasses SDSM, DoF, Bloom, and filmic tonemapping with a 0-delta 256-value IEC sRGB round-trip.
//! - **AC-5**: All 12 canonical `Slang-Core` shaders (5 T-18 + 7 T-19) pass portability pre-scan,
//!   live `slangc` WGSL/SPIR-V dual parity against checked-in WGSL, and `naga 25`
//!   (`Capabilities::empty()`) audit, plus `cargo tree` `standalone-runtime` isolation.

#![deny(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll, Waker};

use tethys_assets::{
    CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex, TextureColorSpace, TextureFilter,
};
use tethys_core::Handle;
use tethys_core::math::{Mat4, Vec3};
use tethys_ecs::EntityId;
use tethys_player::{PlayerSession, PlayerSessionConfig, SceneRenderBridge};
use tethys_render::{
    AdapterPreference, AlphaMode, BillboardMode, BloomConfig, CameraProjectionMode, DebugView,
    DirectionalLight, ExtractedEntity, ForwardPlusPipeline, GpuResourceRegistry,
    LibSlangCliBackend, MaterialTag, MeshTag, OffscreenTarget, PASS_BLOOM_DOWNSAMPLE,
    PASS_BLOOM_UPSAMPLE, PASS_CSM_SHADOW, PASS_DEPTH_PREPASS, PASS_FORWARD_PLUS, PASS_PREPASS,
    PASS_SDSM_BUILD_CASCADES, PASS_SDSM_DEPTH_REDUCE, PASS_TILT_SHIFT_DOF_BOKEH,
    PASS_TILT_SHIFT_DOF_COC, PASS_TONEMAP_RESOLVE, PASS_TSR_RESOLVE, PASS_TSR_SHARPEN,
    PostProcessConfig, PresentationFrame, RenderCamera, RenderDevice, RenderDeviceConfig,
    RenderEnvironment, RenderMaterial, RenderProfile, SDSM_BOUNDS_BUFFER_BYTES,
    SDSM_CASCADE_PASS_STRIDE_BYTES, SPIRV_MAGIC, SdsmConfig, SpriteCardInstance,
    TemporalUpscalerMode, TiltShiftDofConfig, TiltShiftDofMode, TonemapOperator, TsrConfig,
    blake3_rgba8_digest, decode_sdsm_bounds, normalize_shader_line_endings,
    scan_slang_core_portability, validate_spirv_webgpu_core, validate_wgsl_webgpu_core,
};
use tethys_sim::{GlobalTransform3D, PhysicsPlane, WorldProfile};

/// Process-local lock serializing Lavapipe GPU tests so Mesa/Lavapipe driver teardown never races
/// across parallel `cargo test` threads.
static LAVAPIPE_MUTEX: Mutex<()> = Mutex::new(());
static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_sdsm_dof_postprocess_acceptance_{prefix}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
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

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn require_lavapipe_enabled() -> bool {
    std::env::var("TETHYS_REQUIRE_LAVAPIPE")
        .ok()
        .is_some_and(|v| v == "1")
}

fn acquire_offscreen_device() -> Option<RenderDevice> {
    match RenderDevice::new_offscreen(
        RenderDeviceConfig::default().with_preference(AdapterPreference::SoftwareFallback),
    ) {
        Ok(dev) => Some(dev),
        Err(err) if require_lavapipe_enabled() => {
            panic!("TETHYS_REQUIRE_LAVAPIPE=1 but RenderDevice::new_offscreen failed: {err}")
        }
        Err(_) => None,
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

fn rgba_pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn luma_u8(px: [u8; 4]) -> f64 {
    0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2])
}

/// Test-only diagnostic GPU buffer readback of the 16-byte SDSM atomic bounds storage buffer.
fn readback_sdsm_bounds_u32(device: &RenderDevice, src: &wgpu::Buffer) -> [u32; 4] {
    let size = SDSM_BOUNDS_BUFFER_BYTES;
    let staging = device.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("ac1-sdsm-bounds-readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ac1-sdsm-bounds-readback-enc"),
        });
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    device.queue().submit(core::iter::once(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .device()
        .poll(wgpu::PollType::Wait)
        .expect("poll wait for SDSM bounds readback");
    rx.recv()
        .expect("receive SDSM bounds map_async callback")
        .expect("map_async SDSM bounds staging buffer");
    let mapped = slice.get_mapped_range();
    let mut out = [0_u32; 4];
    for (dst, chunk) in out.iter_mut().zip(mapped.chunks_exact(4)) {
        *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    drop(mapped);
    staging.unmap();
    out
}

/// Converts a standard WebGPU `[0, 1]` perspective depth sample into positive view-space `z`.
fn linearize_perspective_depth(raw_depth: f32, near: f32, far: f32) -> f32 {
    (near * far) / (far - raw_depth * (far - near))
}

fn count_distinct_rgba_colors(rgba: &[u8]) -> usize {
    let mut colors: BTreeSet<[u8; 3]> = BTreeSet::new();
    for px in rgba.chunks_exact(4) {
        colors.insert([px[0], px[1], px[2]]);
    }
    colors.len()
}

fn spatial_luma_gradient_energy(
    rgba: &[u8],
    width: u32,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
) -> f64 {
    let mut total = 0.0_f64;
    let mut count = 0_u64;
    for y in y0..(y1 - 1) {
        for x in x0..(x1 - 1) {
            let c = luma_u8(rgba_pixel(rgba, width, x, y));
            let r = luma_u8(rgba_pixel(rgba, width, x + 1, y));
            let d = luma_u8(rgba_pixel(rgba, width, x, y + 1));
            total += (r - c).abs() + (d - c).abs();
            count += 1;
        }
    }
    assert!(count > 0);
    total / (count as f64)
}

fn make_xz_plane_mesh(half_w: f32, half_d: f32, uv_repeat: f32) -> CookedMesh {
    let vertices = vec![
        CookedVertex {
            pos: [-half_w, 0.0, half_d],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, uv_repeat],
            joints: None,
            weights: None,
        },
        CookedVertex {
            pos: [half_w, 0.0, half_d],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [uv_repeat, uv_repeat],
            joints: None,
            weights: None,
        },
        CookedVertex {
            pos: [half_w, 0.0, -half_d],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [uv_repeat, 0.0],
            joints: None,
            weights: None,
        },
        CookedVertex {
            pos: [-half_w, 0.0, -half_d],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            joints: None,
            weights: None,
        },
    ];
    CookedMesh {
        lods: vec![CookedMeshLod {
            level: 0,
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            submeshes: vec![CookedSubmesh {
                first_index: 0,
                index_count: 6,
                material: "default".to_owned(),
            }],
        }],
        materials: vec!["default".to_owned()],
        bounds_min: [-half_w, -0.01, -half_d],
        bounds_max: [half_w, 0.01, half_d],
    }
}

fn make_xy_quad_mesh(half_w: f32, half_h: f32, uv_repeat: f32) -> CookedMesh {
    let vertices = vec![
        CookedVertex {
            pos: [-half_w, -half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, uv_repeat],
            joints: None,
            weights: None,
        },
        CookedVertex {
            pos: [half_w, -half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [uv_repeat, uv_repeat],
            joints: None,
            weights: None,
        },
        CookedVertex {
            pos: [half_w, half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [uv_repeat, 0.0],
            joints: None,
            weights: None,
        },
        CookedVertex {
            pos: [-half_w, half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            joints: None,
            weights: None,
        },
    ];
    CookedMesh {
        lods: vec![CookedMeshLod {
            level: 0,
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            submeshes: vec![CookedSubmesh {
                first_index: 0,
                index_count: 6,
                material: "default".to_owned(),
            }],
        }],
        materials: vec!["default".to_owned()],
        bounds_min: [-half_w, -half_h, -0.01],
        bounds_max: [half_w, half_h, 0.01],
    }
}

fn make_box_mesh(hx: f32, hy: f32, hz: f32) -> CookedMesh {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
                [hx, hy, -hz],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
                [-hx, hy, -hz],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, -hy, hz],
                [-hx, -hy, hz],
            ],
        ),
    ];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        for (corner, uv) in corners.into_iter().zip(uvs) {
            vertices.push(CookedVertex {
                pos: corner,
                normal,
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv0: uv,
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
                first_index: 0,
                index_count: 36,
                material: "default".to_owned(),
            }],
        }],
        materials: vec!["default".to_owned()],
        bounds_min: [-hx, -hy, -hz],
        bounds_max: [hx, hy, hz],
    }
}

fn make_checkerboard_rgba8(size: u32, cell_px: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let dark = ((x / cell_px) + (y / cell_px)) % 2 == 0;
            let v = if dark { 24_u8 } else { 235_u8 };
            let idx = ((y * size + x) * 4) as usize;
            rgba[idx..idx + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    rgba
}

fn make_entity(
    id: u32,
    mesh_handle: Handle<MeshTag>,
    material_handle: Handle<MaterialTag>,
    tf: GlobalTransform3D,
    cast_shadows: bool,
    receive_shadows: bool,
) -> ExtractedEntity {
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
        sdf_handle: Handle::INVALID,
        visible: true,
        cast_shadows,
        receive_shadows,
        flipbook: None,
        animation_pose: None,
        prev_animation_pose: None,
        reactive_weight: 0.0,
    }
}

fn base_frame(
    width: u32,
    height: u32,
    profile: WorldProfile,
    camera: RenderCamera,
) -> PresentationFrame {
    PresentationFrame {
        tick: 1,
        prev_tick: 0,
        alpha: 0.0,
        reset_history: true,
        profile,
        physics_plane: PhysicsPlane::XY,
        viewport: [width as f32, height as f32],
        render_profile: RenderProfile::IndieStandard,
        debug_view: DebugView::Final,
        scale_factor: 1.0,
        camera,
        prev_camera: None,
        environment: RenderEnvironment {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.2,
            clear_color: [0.08, 0.10, 0.16, 1.0],
        },
        directional_light: None,
        punctual_lights: Vec::new(),
        entities: Vec::new(),
        sprite_cards: Vec::new(),
        joint_palettes: Vec::new(),
        prev_joint_palettes: Vec::new(),
        temporal_frame_index: 0,
        ui_primitives: Vec::new(),
        ui_visuals: BTreeMap::new(),
        audio_commands: Vec::new(),
        static_colliders_3d: None,
    }
}

fn assert_zero_validation_errors(device: &RenderDevice, context: &str) {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = pin!(device.device().pop_error_scope());
    let err = loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => break val,
            Poll::Pending => {
                let _ = device.device().poll(wgpu::PollType::Wait);
            }
        }
    };
    assert!(
        err.is_none(),
        "{context}: unexpected wgpu validation error: {err:?}"
    );
}

#[test]
fn ac1_sdsm_zero_manual_scene_json_and_4cascade_webgpu_validation() {
    let _guard = LAVAPIPE_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    // 1. Verify neither vertical slice scene.json nor tethys-scene schema requires manual
    //    `shadow_bias` or `cascade_splits` authoring.
    let root = repo_root();
    for rel in [
        "examples/slice-hd2d/scenes/diorama/scene.json",
        "examples/slice-3d/scenes/arena/scene.json",
    ] {
        let path = root.join(rel);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        assert!(
            !text.contains("shadow_bias") && !text.contains("cascade_splits"),
            "{rel} must not require manual shadow_bias or cascade_splits fields"
        );
    }
    let scene_src_dir = root.join("crates/tethys-scene/src");
    for entry in std::fs::read_dir(&scene_src_dir).expect("read crates/tethys-scene/src") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let text = std::fs::read_to_string(&path).expect("read tethys-scene source");
            assert!(
                !text.contains("shadow_bias") && !text.contains("cascade_splits"),
                "{} must not require manual shadow_bias or cascade_splits fields",
                path.display()
            );
        }
    }

    let Some(dev) = acquire_offscreen_device() else {
        return;
    };

    let (w, h) = (160_u32, 160_u32);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline = ForwardPlusPipeline::new(&dev, format).expect("init pipeline");
    let target = OffscreenTarget::new(&dev, w, h, format).expect("offscreen target");

    // Disable Bloom & DoF so shadow-edge comparison measures pure shadow-map resolution.
    pipeline
        .set_post_process_config(PostProcessConfig {
            tonemap: TonemapOperator::AgX,
            bloom: BloomConfig {
                enabled: false,
                ..BloomConfig::default()
            },
            dof: TiltShiftDofConfig {
                mode: TiltShiftDofMode::Disabled,
                ..TiltShiftDofConfig::default()
            },
        })
        .expect("set postprocess config");

    let ground_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac1_ground",
            &make_xz_plane_mesh(3.0, 3.0, 1.0),
        )
        .expect("upload ground");
    let caster_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac1_caster",
            &make_box_mesh(1.0, 0.35, 1.0),
        )
        .expect("upload caster");
    let ground_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.85, 0.85, 0.85, 1.0],
            roughness: 0.9,
            metallic: 0.0,
            ..RenderMaterial::default()
        })
        .expect("register ground mat");
    let caster_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.7, 0.3, 0.25, 1.0],
            roughness: 0.7,
            metallic: 0.0,
            ..RenderMaterial::default()
        })
        .expect("register caster mat");

    // Narrow visible depth [~19m..~26m] inside a deep camera frustum [0.1m..200m].
    // Under full-frustum PSSM, cascade 0 is wasted on empty [0.1..~10m] space and the receiver
    // lands in a coarse mid-range cascade, whereas GPU SDSM tightens all 4 cascades onto [19..26m].
    let cam = RenderCamera {
        position: [0.0, 14.0, 18.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 200.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: 26.0_f32.to_radians(),
        },
    }
    .canonicalized();

    let dir_light = DirectionalLight {
        direction: Vec3::new(-0.35, -0.85, -0.35).normalize().to_array(),
        color: [1.0, 1.0, 1.0],
        intensity: 3.0,
        cast_shadows: true,
        shadow_map_size: 256,
        cascade_count: Some(4),
        ..DirectionalLight::default()
    };

    let mut frame = base_frame(w, h, WorldProfile::Full3D, cam);
    frame.environment.ambient_intensity = 0.05;
    frame.directional_light = Some(dir_light);
    frame.entities = vec![
        make_entity(
            1,
            ground_mesh,
            ground_mat,
            GlobalTransform3D::IDENTITY,
            false,
            true,
        ),
        make_entity(
            2,
            caster_mesh,
            caster_mat,
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0))),
            true,
            true,
        ),
    ];

    // 2. Render with GPU SDSM enabled (default) under validation error scope.
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &frame, &target)
        .expect("render narrow-depth scene with GPU SDSM");
    assert_zero_validation_errors(&dev, "AC-1 SDSM 4-cascade render");

    let exec = pipeline.last_executed_pass_names();
    assert!(
        exec.iter().any(|n| n == PASS_DEPTH_PREPASS),
        "expected PASS_DEPTH_PREPASS under Passthrough + SDSM, got {exec:?}"
    );
    assert!(
        exec.iter().any(|n| n == PASS_SDSM_DEPTH_REDUCE),
        "expected PASS_SDSM_DEPTH_REDUCE, got {exec:?}"
    );
    assert!(
        exec.iter().any(|n| n == PASS_SDSM_BUILD_CASCADES),
        "expected PASS_SDSM_BUILD_CASCADES, got {exec:?}"
    );
    assert!(
        exec.iter().any(|n| n == PASS_CSM_SHADOW),
        "expected PASS_CSM_SHADOW, got {exec:?}"
    );
    assert!(
        exec.iter().any(|n| n == PASS_FORWARD_PLUS),
        "expected PASS_FORWARD_PLUS, got {exec:?}"
    );
    assert!(
        !exec.iter().any(|n| n == PASS_PREPASS),
        "PASS_PREPASS must remain culled under Passthrough, got {exec:?}"
    );
    assert_eq!(pipeline.last_shadow_cascade_count(), 4);
    assert_eq!(
        pipeline.shadow_pass().cascade_pass_stride_bytes(),
        SDSM_CASCADE_PASS_STRIDE_BYTES
    );

    // Read back the GPU SDSM bounds buffer after rendering through ForwardPlusPipeline and prove
    // `PASS_SDSM_DEPTH_REDUCE` tightly brackets the foreground [~19..26m] span vs [0.1..200.0].
    let bounds_raw = readback_sdsm_bounds_u32(&dev, pipeline.sdsm_pass().sdsm_bounds_buffer());
    let (min_d, max_d, valid_count) = decode_sdsm_bounds(bounds_raw)
        .expect("SDSM bounds buffer must record non-empty scene depth");
    let min_z = linearize_perspective_depth(min_d, cam.near, cam.far);
    let max_z = linearize_perspective_depth(max_d, cam.near, cam.far);
    assert!(
        valid_count > 0,
        "expected valid_count > 0 in SDSM bounds buffer"
    );
    assert!(
        min_z > 5.0 && max_z < 60.0 && min_z < max_z,
        "expected SDSM recovered depth [{min_z:.2}, {max_z:.2}] to tightly bracket foreground vs [{}, {}] (valid_count={valid_count})",
        cam.near,
        cam.far
    );

    let sdsm_rgba = target.readback_rgba8(&dev).expect("readback SDSM frame");

    // 3. Render with GPU SDSM disabled (full-frustum PSSM [0.1..200.0]) and compare shadow sharpness.
    pipeline
        .set_sdsm_config(SdsmConfig {
            enabled: false,
            ..SdsmConfig::default()
        })
        .expect("disable SDSM");
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &frame, &target)
        .expect("render narrow-depth scene with full-frustum PSSM");
    assert_zero_validation_errors(&dev, "AC-1 full-frustum PSSM render");
    let pssm_exec = pipeline.last_executed_pass_names();
    assert!(!pssm_exec.iter().any(|n| n == PASS_SDSM_DEPTH_REDUCE));
    assert!(!pssm_exec.iter().any(|n| n == PASS_SDSM_BUILD_CASCADES));
    assert!(!pssm_exec.iter().any(|n| n == PASS_DEPTH_PREPASS));

    let pssm_rgba = target.readback_rgba8(&dev).expect("readback PSSM frame");

    assert_ne!(
        sdsm_rgba, pssm_rgba,
        "tightened GPU SDSM must measurably change shadow rendering vs full-frustum PSSM"
    );

    // Both renders must contain lit and shadowed receiver pixels, and SDSM's tightened cascades
    // must achieve strictly sharper shadow-edge fidelity than full-frustum PSSM on the flat
    // neutral-gray receiver (excluding caster & sky geometric silhouettes).
    let is_receiver_gray = |px: [u8; 4]| -> bool {
        px[0].abs_diff(px[1]) <= 4 && px[1].abs_diff(px[2]) <= 4 && px[0].abs_diff(px[2]) <= 4
    };
    let mut sdsm_max_edge = 0.0_f64;
    let mut pssm_max_edge = 0.0_f64;
    let mut sdsm_min_luma = 255.0_f64;
    let mut sdsm_max_luma = 0.0_f64;
    for y in 4..(h - 4) {
        for x in 4..(w - 5) {
            let s0 = rgba_pixel(&sdsm_rgba, w, x, y);
            let s1 = rgba_pixel(&sdsm_rgba, w, x + 1, y);
            let p0 = rgba_pixel(&pssm_rgba, w, x, y);
            let p1 = rgba_pixel(&pssm_rgba, w, x + 1, y);
            if is_receiver_gray(s0) && is_receiver_gray(p0) {
                let l_s = luma_u8(s0);
                sdsm_min_luma = sdsm_min_luma.min(l_s);
                sdsm_max_luma = sdsm_max_luma.max(l_s);
                if is_receiver_gray(s1) && is_receiver_gray(p1) {
                    let l_s_r = luma_u8(s1);
                    sdsm_max_edge = sdsm_max_edge.max((l_s_r - l_s).abs());

                    let l_p = luma_u8(p0);
                    let l_p_r = luma_u8(p1);
                    pssm_max_edge = pssm_max_edge.max((l_p_r - l_p).abs());
                }
            }
        }
    }
    assert!(
        sdsm_max_luma > 130.0 && sdsm_min_luma < 95.0,
        "expected clear lit & shadowed receiver contrast under SDSM (min={sdsm_min_luma:.1}, max={sdsm_max_luma:.1})"
    );
    assert!(
        sdsm_max_edge > pssm_max_edge && sdsm_max_edge > 20.0,
        "expected strictly sharper SDSM shadow boundary than full-frustum PSSM (sdsm_max_edge={sdsm_max_edge:.2}, pssm_max_edge={pssm_max_edge:.2})"
    );

    // 4. Empty / all-sky scene with SDSM active must render cleanly with zero validation errors
    //    and uniform sky pixels (no NaN / black corruption).
    pipeline
        .set_sdsm_config(SdsmConfig::default())
        .expect("re-enable SDSM");
    let mut sky_frame = base_frame(w, h, WorldProfile::Full3D, cam);
    sky_frame.directional_light = Some(dir_light);
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &sky_frame, &target)
        .expect("render empty all-sky scene with SDSM");
    assert_zero_validation_errors(&dev, "AC-1 empty all-sky SDSM render");

    let sky_rgba = target.readback_rgba8(&dev).expect("readback all-sky frame");
    let ref_px = rgba_pixel(&sky_rgba, w, 0, 0);
    assert!(
        ref_px[2] > ref_px[0] && ref_px[3] == 255,
        "expected blue-tinted sky clear color, got {ref_px:?}"
    );
    for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
            let px = rgba_pixel(&sky_rgba, w, x, y);
            assert_eq!(
                px, ref_px,
                "all-sky SDSM frame must be uniform at ({x},{y}), got {px:?} vs {ref_px:?}"
            );
        }
    }
}

#[test]
fn ac2_analytical_bias_offaxis_zero_acne_zero_peter_panning_and_both_vertical_slices() {
    let _guard = LAVAPIPE_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(dev) = acquire_offscreen_device() else {
        return;
    };

    let (w, h) = (160_u32, 160_u32);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline = ForwardPlusPipeline::new(&dev, format).expect("init pipeline");
    let target = OffscreenTarget::new(&dev, w, h, format).expect("offscreen target");

    pipeline
        .set_post_process_config(PostProcessConfig {
            tonemap: TonemapOperator::AgX,
            bloom: BloomConfig {
                enabled: false,
                ..BloomConfig::default()
            },
            dof: TiltShiftDofConfig {
                mode: TiltShiftDofMode::Disabled,
                ..TiltShiftDofConfig::default()
            },
        })
        .expect("set postprocess config");

    let plane_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac2_plane",
            &make_xz_plane_mesh(5.5, 5.5, 1.0),
        )
        .expect("upload plane");
    let pillar_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac2_pillar",
            &make_box_mesh(0.55, 1.2, 0.55),
        )
        .expect("upload pillar");
    let receiver_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.85, 0.85, 0.85, 1.0],
            roughness: 0.92,
            metallic: 0.0,
            ..RenderMaterial::default()
        })
        .expect("register receiver mat");
    let pillar_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.35, 0.45, 0.85, 1.0],
            roughness: 0.7,
            metallic: 0.0,
            ..RenderMaterial::default()
        })
        .expect("register pillar mat");

    let offaxis_light = DirectionalLight {
        direction: Vec3::new(-0.55, -0.72, -0.42).normalize().to_array(),
        color: [1.0, 1.0, 1.0],
        intensity: 3.0,
        cast_shadows: true,
        shadow_map_size: 1024,
        cascade_count: Some(4),
        ..DirectionalLight::default()
    };

    let cam = RenderCamera {
        position: [0.0, 4.6, 6.2],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
        },
    }
    .canonicalized();

    // 1. Diagonal off-axis sloped receiver probe: self-shadowing enabled -> ZERO shadow acne!
    let sloped_tf = GlobalTransform3D::from_mat4(Mat4::from_rotation_x(24.0_f32.to_radians()));
    let mut slope_frame = base_frame(w, h, WorldProfile::Full3D, cam);
    slope_frame.directional_light = Some(offaxis_light);
    slope_frame.entities = vec![make_entity(
        1,
        plane_mesh,
        receiver_mat,
        sloped_tf,
        true,
        true,
    )];

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &slope_frame, &target)
        .expect("render sloped off-axis receiver");
    assert_zero_validation_errors(&dev, "AC-2 sloped off-axis receiver");

    let slope_rgba = target.readback_rgba8(&dev).expect("readback sloped probe");
    let mut min_luma = 255.0_f64;
    let mut max_luma = 0.0_f64;
    for y in 52..108_u32 {
        for x in 52..108_u32 {
            let l = luma_u8(rgba_pixel(&slope_rgba, w, x, y));
            min_luma = min_luma.min(l);
            max_luma = max_luma.max(l);
        }
    }
    assert!(
        min_luma > 100.0 && (max_luma - min_luma) < 35.0,
        "diagonal off-axis sloped receiver must have zero shadow acne banding (min={min_luma:.1}, max={max_luma:.1})"
    );

    // 2. Ground-contact pillar resting flush on y = 0.0 -> ZERO peter-panning gap at base!
    let mut contact_frame = base_frame(w, h, WorldProfile::Full3D, cam);
    contact_frame.directional_light = Some(offaxis_light);
    contact_frame.entities = vec![
        make_entity(
            1,
            plane_mesh,
            receiver_mat,
            GlobalTransform3D::IDENTITY,
            true,
            true,
        ),
        make_entity(
            2,
            pillar_mesh,
            pillar_mat,
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 1.2, 0.0))),
            true,
            true,
        ),
    ];

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &contact_frame, &target)
        .expect("render ground-contact pillar");
    assert_zero_validation_errors(&dev, "AC-2 ground-contact pillar");

    let contact_rgba = target
        .readback_rgba8(&dev)
        .expect("readback contact pillar");
    // Lit floor well to the right (+X) of the pillar vs shadowed floor immediately left (-X) of
    // the pillar's ground contact.
    let lit_luma = luma_u8(rgba_pixel(&contact_rgba, w, 128, 92));
    let mut min_base_shadow_luma = 255.0_f64;
    for y in 74..98_u32 {
        for x in 42..68_u32 {
            let px = rgba_pixel(&contact_rgba, w, x, y);
            // Exclude blue pillar pixels; inspect neutral gray ground pixels only.
            if (i32::from(px[2]) - i32::from(px[0])).abs() < 20 {
                min_base_shadow_luma = min_base_shadow_luma.min(luma_u8(px));
            }
        }
    }
    assert!(
        lit_luma > 130.0 && min_base_shadow_luma + 35.0 < lit_luma,
        "ground-contact pillar shadow must anchor cleanly with zero peter-panning (lit={lit_luma:.1}, base_shadow={min_base_shadow_luma:.1})"
    );

    // 3. Alpha-cutout HD-2D sprite + PASS_DEPTH_PREPASS reuse under Passthrough + SDSM:
    //    transparent outer ring must NOT occlude the green background in ForwardPass (LoadOp::Load)!
    let mut cutout_rgba = vec![0u8; 16 * 16 * 4];
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            let idx = ((y * 16 + x) * 4) as usize;
            let opaque_center = (4..12).contains(&x) && (4..12).contains(&y);
            if opaque_center {
                cutout_rgba[idx..idx + 4].copy_from_slice(&[20, 40, 240, 255]);
            } else {
                cutout_rgba[idx..idx + 4].copy_from_slice(&[240, 20, 20, 0]);
            }
        }
    }
    let cutout_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "ac2_cutout_sprite",
            16,
            16,
            &cutout_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload cutout sprite");
    let bg_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac2_bg_quad",
            &make_xy_quad_mesh(4.0, 4.0, 1.0),
        )
        .expect("upload bg quad");
    let bg_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.1, 0.9, 0.1, 1.0],
            roughness: 0.9,
            metallic: 0.0,
            ..RenderMaterial::default()
        })
        .expect("register bg mat");

    let sprite_cam = RenderCamera {
        position: [0.0, 0.0, 4.5],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: 50.0_f32.to_radians(),
        },
    }
    .canonicalized();

    let mut cutout_frame = base_frame(w, h, WorldProfile::Hd2D, sprite_cam);
    cutout_frame.environment.ambient_intensity = 0.8;
    cutout_frame.directional_light = Some(offaxis_light);
    cutout_frame.entities = vec![make_entity(
        10,
        bg_mesh,
        bg_mat,
        GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.0, -2.0))),
        false,
        true,
    )];
    cutout_frame.sprite_cards = vec![SpriteCardInstance {
        sort_id: 1,
        world_transform: GlobalTransform3D::IDENTITY,
        prev_world_transform: GlobalTransform3D::IDENTITY,
        size: [2.6, 2.6],
        albedo_texture: cutout_tex,
        alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
        billboard: BillboardMode::None,
        lit: false,
        cast_shadows: true,
        receive_shadows: false,
        ..SpriteCardInstance::default()
    }];

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &cutout_frame, &target)
        .expect("render alpha-cutout sprite with depth prepass reuse");
    assert_zero_validation_errors(&dev, "AC-2 alpha-cutout sprite depth prepass reuse");

    let cutout_exec = pipeline.last_executed_pass_names();
    assert!(cutout_exec.iter().any(|n| n == PASS_DEPTH_PREPASS));
    assert!(cutout_exec.iter().any(|n| n == PASS_SDSM_DEPTH_REDUCE));
    assert!(cutout_exec.iter().any(|n| n == PASS_FORWARD_PLUS));

    let cutout_out = target
        .readback_rgba8(&dev)
        .expect("readback alpha-cutout sprite");
    let center_px = rgba_pixel(&cutout_out, w, w / 2, h / 2);
    // Transparent outer ring of the 2.6x2.6 sprite sits around ~36px from center at 160x160.
    let ring_px = rgba_pixel(&cutout_out, w, w / 2 - 36, h / 2);
    assert!(
        center_px[2] > center_px[1] + 50,
        "opaque sprite center must be bright blue, got {center_px:?}"
    );
    assert!(
        ring_px[1] > ring_px[0] + 40 && ring_px[1] > ring_px[2] + 40,
        "transparent sprite silhouette must show green background (zero depth-prepass occlusion), got {ring_px:?}"
    );

    // 4. Both real Vertical Slices (`examples/slice-hd2d` and `examples/slice-3d`) render cleanly
    //    offscreen through `PlayerSession` + `SceneRenderBridge` with default T-19 passes active
    //    and zero `wgpu` validation errors.
    let root = repo_root();
    let slice_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let slice_target =
        OffscreenTarget::new(&dev, 320, 180, slice_format).expect("slice offscreen target");

    for rel in ["examples/slice-hd2d", "examples/slice-3d"] {
        let project_dir = root.join(rel);
        let mut cfg = PlayerSessionConfig::new(&project_dir);
        cfg.prefer_silent_audio = true;
        let mut session = PlayerSession::open(cfg, None)
            .unwrap_or_else(|e| panic!("open {rel} in PlayerSession: {e}"));
        let mut bridge =
            SceneRenderBridge::new(&dev, slice_format).expect("create SceneRenderBridge");

        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
        let (counters, _som) = session
            .render_to_target(
                &mut bridge,
                &dev,
                slice_target.texture(),
                slice_target.view(),
                320,
                180,
                slice_format,
                1.0,
            )
            .unwrap_or_else(|e| panic!("render {rel} offscreen: {e}"));
        assert_zero_validation_errors(&dev, &format!("AC-2 real vertical slice {rel}"));
        assert!(
            counters.draw_calls > 0,
            "{rel} must record non-zero draw calls"
        );

        let rgba = slice_target
            .readback_rgba8(&dev)
            .unwrap_or_else(|e| panic!("readback {rel}: {e}"));
        let distinct = count_distinct_rgba_colors(&rgba);
        assert!(
            distinct >= 16,
            "{rel} must render colorful non-degenerate output, found only {distinct} distinct RGB colors"
        );
    }
}

#[test]
fn ac3_hd2d_tilt_shift_bokeh_dof_progressive_blur_and_tsr_combined() {
    let _guard = LAVAPIPE_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(dev) = acquire_offscreen_device() else {
        return;
    };

    let (w, h) = (256_u32, 256_u32);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline = ForwardPlusPipeline::new(&dev, format).expect("init pipeline");
    let target = OffscreenTarget::new(&dev, w, h, format).expect("offscreen target");

    let checker_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "ac3_checker",
            64,
            64,
            &make_checkerboard_rgba8(64, 4),
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload checker");
    let checker_mat = registry
        .register_material(RenderMaterial {
            albedo_texture: checker_tex,
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.9,
            metallic: 0.0,
            ..RenderMaterial::default()
        })
        .expect("register checker mat");
    let quad_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac3_diorama_plane",
            &make_xy_quad_mesh(6.0, 6.0, 4.0),
        )
        .expect("upload diorama plane");

    let cam = RenderCamera {
        position: [0.0, 0.0, 5.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 80.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: 50.0_f32.to_radians(),
        },
    }
    .canonicalized();

    let mut frame = base_frame(w, h, WorldProfile::Hd2D, cam);
    frame.environment.ambient_intensity = 1.0;
    frame.entities = vec![make_entity(
        1,
        quad_mesh,
        checker_mat,
        GlobalTransform3D::IDENTITY,
        false,
        false,
    )];

    // 1. AutoHd2D Tilt-Shift DoF ON vs Disabled on high-frequency HD-2D scene.
    pipeline
        .set_post_process_config(PostProcessConfig {
            tonemap: TonemapOperator::AgX,
            bloom: BloomConfig {
                enabled: false,
                ..BloomConfig::default()
            },
            dof: TiltShiftDofConfig {
                mode: TiltShiftDofMode::AutoHd2D,
                max_blur_radius_px: 16.0,
                tilt_strength: 1.5,
                ..TiltShiftDofConfig::default()
            },
        })
        .expect("enable AutoHd2D DoF");

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &frame, &target)
        .expect("render HD-2D with AutoHd2D DoF");
    assert_zero_validation_errors(&dev, "AC-3 AutoHd2D DoF");

    let dof_exec = pipeline.last_executed_pass_names();
    assert!(
        dof_exec.iter().any(|n| n == PASS_TILT_SHIFT_DOF_COC),
        "expected PASS_TILT_SHIFT_DOF_COC on Hd2D, got {dof_exec:?}"
    );
    assert!(
        dof_exec.iter().any(|n| n == PASS_TILT_SHIFT_DOF_BOKEH),
        "expected PASS_TILT_SHIFT_DOF_BOKEH on Hd2D, got {dof_exec:?}"
    );
    let dof_rgba = target.readback_rgba8(&dev).expect("readback DoF ON");

    pipeline
        .set_post_process_config(PostProcessConfig {
            tonemap: TonemapOperator::AgX,
            bloom: BloomConfig {
                enabled: false,
                ..BloomConfig::default()
            },
            dof: TiltShiftDofConfig {
                mode: TiltShiftDofMode::Disabled,
                ..TiltShiftDofConfig::default()
            },
        })
        .expect("disable DoF");
    pipeline
        .render_offscreen(&dev, &registry, &frame, &target)
        .expect("render HD-2D with DoF disabled");
    let disabled_exec = pipeline.last_executed_pass_names();
    assert!(!disabled_exec.iter().any(|n| n == PASS_TILT_SHIFT_DOF_COC));
    assert!(!disabled_exec.iter().any(|n| n == PASS_TILT_SHIFT_DOF_BOKEH));
    let no_dof_rgba = target.readback_rgba8(&dev).expect("readback DoF OFF");

    let dof_top = spatial_luma_gradient_energy(&dof_rgba, w, 24, w - 24, 8, 56);
    let dof_mid = spatial_luma_gradient_energy(&dof_rgba, w, 24, w - 24, 108, 148);
    let dof_bot = spatial_luma_gradient_energy(&dof_rgba, w, 24, w - 24, 200, 248);

    let off_top = spatial_luma_gradient_energy(&no_dof_rgba, w, 24, w - 24, 8, 56);
    let off_bot = spatial_luma_gradient_energy(&no_dof_rgba, w, 24, w - 24, 200, 248);

    assert!(
        dof_top < off_top * 0.85,
        "top strip must blur under Tilt-Shift DoF (dof_top={dof_top:.2}, off_top={off_top:.2})"
    );
    assert!(
        dof_bot < off_bot * 0.85,
        "bottom strip must blur under Tilt-Shift DoF (dof_bot={dof_bot:.2}, off_bot={off_bot:.2})"
    );
    assert!(
        dof_mid > dof_top * 1.15 && dof_mid > dof_bot * 1.15,
        "center focal band must stay sharper than top/bottom (top={dof_top:.2}, mid={dof_mid:.2}, bot={dof_bot:.2})"
    );

    // 2. Real `examples/slice-hd2d` camera geometry DoF comparison (AutoHd2D vs Disabled).
    let slice_scene_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(repo_root().join("examples/slice-hd2d/scenes/diorama/scene.json"))
            .expect("read slice-hd2d scene.json"),
    )
    .expect("parse slice-hd2d scene.json");
    let cam_obj = &slice_scene_json["camera"];
    let arr3 = |v: &serde_json::Value| -> [f32; 3] {
        [
            v[0].as_f64().unwrap() as f32,
            v[1].as_f64().unwrap() as f32,
            v[2].as_f64().unwrap() as f32,
        ]
    };
    let slice_cam = RenderCamera {
        position: arr3(&cam_obj["pos"]),
        target: arr3(&cam_obj["target"]),
        up: arr3(&cam_obj["up"]),
        near: cam_obj["near"].as_f64().unwrap() as f32,
        far: cam_obj["far"].as_f64().unwrap() as f32,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: (cam_obj["fov_deg"].as_f64().unwrap() as f32).to_radians(),
        },
    }
    .canonicalized();
    let floor_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac3_slice_floor",
            &make_xz_plane_mesh(24.0, 24.0, 12.0),
        )
        .expect("upload slice floor");
    let mut slice_diorama_frame = base_frame(w, h, WorldProfile::Hd2D, slice_cam);
    slice_diorama_frame.environment.ambient_intensity = 1.0;
    slice_diorama_frame.entities = vec![
        make_entity(
            20,
            floor_mesh,
            checker_mat,
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(4.8, 0.0, 0.0))),
            false,
            false,
        ),
        make_entity(
            21,
            quad_mesh,
            checker_mat,
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(4.8, 3.0, -5.0))),
            false,
            false,
        ),
    ];
    pipeline
        .set_post_process_config(PostProcessConfig {
            tonemap: TonemapOperator::AgX,
            bloom: BloomConfig {
                enabled: false,
                ..BloomConfig::default()
            },
            dof: TiltShiftDofConfig {
                mode: TiltShiftDofMode::AutoHd2D,
                max_blur_radius_px: 16.0,
                tilt_strength: 1.5,
                ..TiltShiftDofConfig::default()
            },
        })
        .expect("enable AutoHd2D for slice diorama");
    pipeline
        .render_offscreen(&dev, &registry, &slice_diorama_frame, &target)
        .expect("render slice diorama DoF ON");
    let sd_on = target.readback_rgba8(&dev).expect("readback slice DoF ON");

    pipeline
        .set_post_process_config(PostProcessConfig {
            tonemap: TonemapOperator::AgX,
            bloom: BloomConfig {
                enabled: false,
                ..BloomConfig::default()
            },
            dof: TiltShiftDofConfig {
                mode: TiltShiftDofMode::Disabled,
                ..TiltShiftDofConfig::default()
            },
        })
        .expect("disable DoF for slice diorama");
    pipeline
        .render_offscreen(&dev, &registry, &slice_diorama_frame, &target)
        .expect("render slice diorama DoF OFF");
    let sd_off = target.readback_rgba8(&dev).expect("readback slice DoF OFF");

    let sd_on_bot = spatial_luma_gradient_energy(&sd_on, w, 24, w - 24, 200, 248);
    let sd_off_bot = spatial_luma_gradient_energy(&sd_off, w, 24, w - 24, 200, 248);
    assert!(
        sd_on_bot < sd_off_bot * 0.90,
        "slice-hd2d camera foreground must blur progressively with AutoHd2D vs Disabled (on={sd_on_bot:.2}, off={sd_off_bot:.2})"
    );

    // 3. Combined MitTsr (0.7x) + SDSM + Tilt-Shift DoF + Bloom on WorldProfile::Hd2D!
    pipeline
        .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(TsrConfig {
            render_scale: 0.7,
            ..TsrConfig::default()
        }))
        .expect("enable MitTsr 0.7x");
    pipeline
        .set_sdsm_config(SdsmConfig::default())
        .expect("enable SDSM");
    pipeline
        .set_post_process_config(PostProcessConfig::default())
        .expect("enable default AgX + Bloom + AutoHd2D DoF");

    let mut combo_frame = frame.clone();
    combo_frame.directional_light = Some(DirectionalLight {
        direction: Vec3::new(-0.4, -0.8, -0.4).normalize().to_array(),
        color: [1.0, 1.0, 1.0],
        intensity: 2.0,
        cast_shadows: true,
        shadow_map_size: 512,
        cascade_count: Some(4),
        ..DirectionalLight::default()
    });

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    for idx in 0..3_u64 {
        combo_frame.tick = idx + 1;
        combo_frame.temporal_frame_index = idx;
        combo_frame.reset_history = idx == 0;
        combo_frame.prev_camera = (idx > 0).then_some(combo_frame.camera);
        pipeline
            .render_offscreen(&dev, &registry, &combo_frame, &target)
            .expect("render combined MitTsr + SDSM + DoF + Bloom");
    }
    assert_zero_validation_errors(&dev, "AC-3 combined MitTsr + SDSM + DoF + Bloom");

    let combo_exec = pipeline.last_executed_pass_names();
    for expected in [
        PASS_PREPASS,
        PASS_SDSM_DEPTH_REDUCE,
        PASS_SDSM_BUILD_CASCADES,
        PASS_CSM_SHADOW,
        PASS_FORWARD_PLUS,
        PASS_TSR_RESOLVE,
        PASS_TSR_SHARPEN,
        PASS_TILT_SHIFT_DOF_COC,
        PASS_TILT_SHIFT_DOF_BOKEH,
        PASS_BLOOM_DOWNSAMPLE,
        PASS_BLOOM_UPSAMPLE,
        PASS_TONEMAP_RESOLVE,
    ] {
        assert!(
            combo_exec.iter().any(|n| n == expected),
            "expected {expected} in combined Hd2D+TSR+SDSM+DoF+Bloom graph, got {combo_exec:?}"
        );
    }
    assert!(
        !combo_exec.iter().any(|n| n == PASS_DEPTH_PREPASS),
        "PASS_DEPTH_PREPASS must be skipped when PASS_PREPASS supplies depth, got {combo_exec:?}"
    );
    let combo_rgba = target.readback_rgba8(&dev).expect("readback combined");
    assert!(count_distinct_rgba_colors(&combo_rgba) >= 16);

    // 4. Bypass verification: Full3D (AutoHd2D), Pure2D, and all non-Final DebugViews strictly
    //    omit DoF passes, and with a real shadow-casting DirectionalLight attached, all non-Final
    //    DebugViews also omit depth prepass, SDSM, CSM shadow, DoF, and Bloom passes.
    pipeline
        .set_temporal_upscaler_mode(TemporalUpscalerMode::Passthrough)
        .expect("reset to Passthrough");
    for (label, profile, debug_view) in [
        ("Full3D-Final", WorldProfile::Full3D, DebugView::Final),
        ("Pure2D-Final", WorldProfile::Pure2D, DebugView::Final),
        ("Hd2D-Albedo", WorldProfile::Hd2D, DebugView::Albedo),
        ("Hd2D-Normals", WorldProfile::Hd2D, DebugView::Normals),
        ("Hd2D-Depth", WorldProfile::Hd2D, DebugView::Depth),
        (
            "Hd2D-MotionVectors",
            WorldProfile::Hd2D,
            DebugView::MotionVectors,
        ),
        (
            "Hd2D-ReactiveMask",
            WorldProfile::Hd2D,
            DebugView::ReactiveMask,
        ),
    ] {
        let mut f = frame.clone();
        f.profile = profile;
        f.debug_view = debug_view;
        f.directional_light = combo_frame.directional_light;
        pipeline
            .render_offscreen(&dev, &registry, &f, &target)
            .unwrap_or_else(|e| panic!("render {label}: {e}"));
        let exec = pipeline.last_executed_pass_names();
        assert!(
            !exec.iter().any(|n| n == PASS_TILT_SHIFT_DOF_COC)
                && !exec.iter().any(|n| n == PASS_TILT_SHIFT_DOF_BOKEH),
            "{label} must bypass DoF passes, got {exec:?}"
        );
        if debug_view != DebugView::Final {
            for forbidden in [
                PASS_DEPTH_PREPASS,
                PASS_SDSM_DEPTH_REDUCE,
                PASS_SDSM_BUILD_CASCADES,
                PASS_CSM_SHADOW,
                PASS_TILT_SHIFT_DOF_COC,
                PASS_TILT_SHIFT_DOF_BOKEH,
                PASS_BLOOM_DOWNSAMPLE,
                PASS_BLOOM_UPSAMPLE,
            ] {
                assert!(
                    !exec.iter().any(|n| n == forbidden),
                    "{label} must bypass {forbidden} even with shadow-casting light, got {exec:?}"
                );
            }
        }
    }
}

#[test]
fn ac4_tonemap_agx_aces_neutral_bloom_and_pure2d_bypass() {
    let _guard = LAVAPIPE_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(dev) = acquire_offscreen_device() else {
        return;
    };

    let (w, h) = (160_u32, 160_u32);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline = ForwardPlusPipeline::new(&dev, format).expect("init pipeline");
    let target = OffscreenTarget::new(&dev, w, h, format).expect("offscreen target");

    let hdr_cube_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac4_hdr_cube",
            &make_box_mesh(0.45, 0.45, 0.45),
        )
        .expect("upload hdr cube");
    let sdr_cube_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac4_sdr_cube",
            &make_box_mesh(0.55, 0.55, 0.55),
        )
        .expect("upload sdr cube");

    let hdr_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.0, 0.0, 0.0, 1.0],
            emissive_color: [10.0, 4.0, 1.0],
            roughness: 1.0,
            metallic: 0.0,
            ..RenderMaterial::default()
        })
        .expect("register hdr mat");
    let sdr_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.65, 0.25, 0.15, 1.0],
            emissive_color: [0.0, 0.0, 0.0],
            roughness: 0.9,
            metallic: 0.0,
            ..RenderMaterial::default()
        })
        .expect("register sdr mat");

    let cam = RenderCamera {
        position: [0.0, 0.0, 6.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: 45.0_f32.to_radians(),
        },
    }
    .canonicalized();

    let mut frame = base_frame(w, h, WorldProfile::Full3D, cam);
    frame.environment = RenderEnvironment {
        ambient_color: [1.0, 1.0, 1.0],
        ambient_intensity: 0.8,
        clear_color: [0.0, 0.0, 0.0, 1.0],
    };
    frame.entities = vec![
        make_entity(
            1,
            hdr_cube_mesh,
            hdr_mat,
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(-1.0, 0.0, 0.0))),
            false,
            false,
        ),
        make_entity(
            2,
            sdr_cube_mesh,
            sdr_mat,
            GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(1.3, 0.0, 0.0))),
            false,
            false,
        ),
    ];

    // 1. Compare TonemapOperator::{AgX, AcesFilmic, Neutral} with Bloom disabled.
    let mut digests = Vec::new();
    for op in [
        TonemapOperator::AgX,
        TonemapOperator::AcesFilmic,
        TonemapOperator::Neutral,
    ] {
        pipeline
            .set_post_process_config(PostProcessConfig {
                tonemap: op,
                bloom: BloomConfig {
                    enabled: false,
                    ..BloomConfig::default()
                },
                dof: TiltShiftDofConfig {
                    mode: TiltShiftDofMode::Disabled,
                    ..TiltShiftDofConfig::default()
                },
            })
            .expect("set tonemap operator");
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
        pipeline
            .render_offscreen(&dev, &registry, &frame, &target)
            .expect("render tonemap operator");
        assert_zero_validation_errors(&dev, &format!("AC-4 tonemap {op}"));

        let exec = pipeline.last_executed_pass_names();
        assert!(!exec.iter().any(|n| n == PASS_BLOOM_DOWNSAMPLE));
        assert!(!exec.iter().any(|n| n == PASS_BLOOM_UPSAMPLE));

        let rgba = target.readback_rgba8(&dev).expect("readback tonemap");
        digests.push((op, blake3_rgba8_digest(&rgba), rgba));
    }
    assert_ne!(
        digests[0].1, digests[1].1,
        "AgX must differ from AcesFilmic"
    );
    assert_ne!(digests[0].1, digests[2].1, "AgX must differ from Neutral");
    assert_ne!(
        digests[1].1, digests[2].1,
        "AcesFilmic must differ from Neutral"
    );
    let no_bloom_rgba = &digests[0].2;

    // 2. Enable BloomConfig::default() and verify radial glow around bright HDR cube while
    //    SDR surface stays un-washed-out.
    pipeline
        .set_post_process_config(PostProcessConfig {
            tonemap: TonemapOperator::AgX,
            bloom: BloomConfig::default(),
            dof: TiltShiftDofConfig {
                mode: TiltShiftDofMode::Disabled,
                ..TiltShiftDofConfig::default()
            },
        })
        .expect("enable default bloom");
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &frame, &target)
        .expect("render with default bloom");
    assert_zero_validation_errors(&dev, "AC-4 default bloom");

    let bloom_exec = pipeline.last_executed_pass_names();
    assert!(bloom_exec.iter().any(|n| n == PASS_BLOOM_DOWNSAMPLE));
    assert!(bloom_exec.iter().any(|n| n == PASS_BLOOM_UPSAMPLE));

    let bloom_rgba = target.readback_rgba8(&dev).expect("readback bloom");
    // Sample halo ring in black sky pixels surrounding the bright left HDR cube.
    let mut halo_sum_off = 0.0_f64;
    let mut halo_sum_on = 0.0_f64;
    let mut halo_count = 0_u32;
    for y in 44..116_u32 {
        for x in 16..88_u32 {
            let p_off = rgba_pixel(no_bloom_rgba, w, x, y);
            if p_off[0] == 0 && p_off[1] == 0 && p_off[2] == 0 {
                halo_sum_off += luma_u8(p_off);
                halo_sum_on += luma_u8(rgba_pixel(&bloom_rgba, w, x, y));
                halo_count += 1;
            }
        }
    }
    assert!(halo_count > 100);
    let mean_halo_on = halo_sum_on / f64::from(halo_count);
    let mean_halo_off = halo_sum_off / f64::from(halo_count);
    assert!(
        mean_halo_on > mean_halo_off + 2.0,
        "Bloom must produce measurable radial glow around bright HDR cube (on={mean_halo_on:.2}, off={mean_halo_off:.2})"
    );

    // Distant SDR cube center must remain close to its un-bloomed value (not washed out).
    let sdr_off = rgba_pixel(no_bloom_rgba, w, 122, 80);
    let sdr_on = rgba_pixel(&bloom_rgba, w, 122, 80);
    assert!(
        (luma_u8(sdr_on) - luma_u8(sdr_off)).abs() < 15.0,
        "Bloom must not wash out distant SDR surface (off={sdr_off:?}, on={sdr_on:?})"
    );

    // 3. WorldProfile::Pure2D bypasses SDSM, DoF, Bloom, and filmic tonemapping completely
    //    with a 0-delta exact 256-value IEC 61966-2-1 sRGB round-trip!
    let ramp_w = 256_u32;
    let ramp_h = 16_u32;
    let ramp_target = OffscreenTarget::new(&dev, ramp_w, ramp_h, format).expect("ramp target");
    let mut ramp_rgba = vec![0u8; (ramp_w * ramp_h * 4) as usize];
    for y in 0..ramp_h {
        for x in 0..ramp_w {
            let v = x as u8;
            let idx = ((y * ramp_w + x) * 4) as usize;
            ramp_rgba[idx..idx + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let ramp_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "ac4_pure2d_ramp",
            ramp_w,
            ramp_h,
            &ramp_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload 256-value ramp");

    pipeline
        .set_sdsm_config(SdsmConfig::default())
        .expect("enable SDSM");
    pipeline
        .set_post_process_config(PostProcessConfig {
            tonemap: TonemapOperator::AgX,
            bloom: BloomConfig::default(),
            dof: TiltShiftDofConfig {
                mode: TiltShiftDofMode::Enabled,
                ..TiltShiftDofConfig::default()
            },
        })
        .expect("enable all post-process");

    let ortho_cam = RenderCamera {
        position: [0.0, 0.0, 10.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjectionMode::Orthographic {
            ortho_height: ramp_h as f32,
            pixels_per_unit: 1.0,
            pixel_snap: true,
        },
    }
    .canonicalized();

    let mut pure2d_frame = base_frame(ramp_w, ramp_h, WorldProfile::Pure2D, ortho_cam);
    pure2d_frame.directional_light = Some(DirectionalLight {
        cast_shadows: true,
        ..DirectionalLight::default()
    });
    pure2d_frame.sprite_cards = vec![SpriteCardInstance {
        sort_id: 1,
        world_transform: GlobalTransform3D::IDENTITY,
        prev_world_transform: GlobalTransform3D::IDENTITY,
        size: [ramp_w as f32, ramp_h as f32],
        albedo_texture: ramp_tex,
        alpha_mode: AlphaMode::Opaque,
        billboard: BillboardMode::None,
        pixel_perfect: true,
        lit: false,
        cast_shadows: false,
        receive_shadows: false,
        ..SpriteCardInstance::default()
    }];

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &pure2d_frame, &ramp_target)
        .expect("render Pure2D 256-value sRGB ramp");
    assert_zero_validation_errors(&dev, "AC-4 Pure2D bypass");

    let pure2d_exec = pipeline.last_executed_pass_names();
    for forbidden in [
        PASS_PREPASS,
        PASS_DEPTH_PREPASS,
        PASS_SDSM_DEPTH_REDUCE,
        PASS_SDSM_BUILD_CASCADES,
        PASS_CSM_SHADOW,
        PASS_TSR_RESOLVE,
        PASS_TSR_SHARPEN,
        PASS_TILT_SHIFT_DOF_COC,
        PASS_TILT_SHIFT_DOF_BOKEH,
        PASS_BLOOM_DOWNSAMPLE,
        PASS_BLOOM_UPSAMPLE,
    ] {
        assert!(
            !pure2d_exec.iter().any(|n| n == forbidden),
            "Pure2D must strictly bypass {forbidden}, got {pure2d_exec:?}"
        );
    }

    let out_ramp = ramp_target
        .readback_rgba8(&dev)
        .expect("readback Pure2D ramp");
    for x in 0..ramp_w {
        let px = rgba_pixel(&out_ramp, ramp_w, x, ramp_h / 2);
        let expected = x as u8;
        assert_eq!(
            [px[0], px[1], px[2]],
            [expected, expected, expected],
            "Pure2D must preserve exact 0-delta IEC 61966-2-1 sRGB value {expected} at x={x}, got {px:?}"
        );
    }
}

#[test]
fn ac5_all_12_slang_core_shaders_parity_and_standalone_runtime_isolation() {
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
    assert_eq!(
        stems,
        vec![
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
        ],
        "expected all 21 canonical T-18 + T-19 + T-20 + T-21 + T-22 Slang-Core shaders"
    );

    if let Some(backend) = require_slangc_or_skip() {
        let temp_dir = TempDirGuard::new("ac5_slang_12");
        for stem in &stems {
            let slang_path = slang_dir.join(format!("{stem}.slang"));
            let checked_in_wgsl_path = generated_dir.join(format!("{stem}.wgsl"));
            let canonical_rel = format!("crates/tethys-render/shaders/slang/{stem}.slang");

            let slang_src = std::fs::read_to_string(&slang_path)
                .unwrap_or_else(|e| panic!("read {}: {e}", slang_path.display()));
            let scan_diags = scan_slang_core_portability(&canonical_rel, &slang_src);
            assert!(
                scan_diags.is_empty(),
                "Slang-Core portability scan failed for {canonical_rel}: {scan_diags:?}"
            );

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

            validate_wgsl_webgpu_core(&compiled_wgsl).unwrap_or_else(|e| {
                panic!("naga 25 Capabilities::empty() WGSL validation failed for {stem}: {e:?}")
            });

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

    // Verify `standalone-runtime` isolation via `cargo tree --depth 1` for both `tethys-render`
    // and `tethys-player` (zero direct `naga` or `slang-compiler` / `libslang` deps).
    for pkg in ["tethys-render", "tethys-player"] {
        let output = Command::new("cargo")
            .current_dir(&root)
            .args([
                "tree",
                "-p",
                pkg,
                "--no-default-features",
                "--features",
                "standalone-runtime",
                "--depth",
                "1",
                "--locked",
            ])
            .output()
            .expect("run cargo tree");
        assert!(
            output.status.success(),
            "cargo tree failed for {pkg}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            !stdout.contains("naga "),
            "{pkg} standalone-runtime must not directly depend on naga:\n{stdout}"
        );
        assert!(
            !stdout.contains("slang"),
            "{pkg} standalone-runtime must not depend on slang:\n{stdout}"
        );
    }
}
