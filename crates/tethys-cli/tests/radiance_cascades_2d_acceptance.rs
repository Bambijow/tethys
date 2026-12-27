//! End-to-End Offscreen Lavapipe & Live `Slang-Core` Acceptance Suite for Issue #20
//! (`T-20`: Real-Time 2D Radiance Cascades Global Illumination for 2D / HD-2D Worlds).
//!
//! Proves ALL 5 acceptance criteria (AC-1..AC-5) against real offscreen Lavapipe GPU execution
//! and live Khronos `slangc`:
//! - Software CI enforcement: `TETHYS_REQUIRE_LAVAPIPE=1` and `TETHYS_REQUIRE_SLANG=1`.
//! - Hardware-GPU-only benchmark enforcement: `TETHYS_REQUIRE_GPU_BENCH=1` (requires a hardware
//!   GPU adapter supporting `TIMESTAMP_QUERY`; do not combine with Lavapipe software runs).
//! - **AC-1**: HD-2D soft penumbra (`direct > penumbra > umbra`) and zero thin-wall light leak
//!   across BOTH `IndieStandard` (`0.5x`) and `WebLite` (`0.25x`, `normal_sample_bias_texels <= 0.35`)
//!   with zero baked lightmaps; automatic lit `Pure2D` GI under `Auto2D`; tiny/odd viewport safety
//!   (`1x1`, `17x13`, `320x180`) and isotropic non-stretched illumination on wide `320x180`.
//! - **AC-2**: Normal-mapped sprite lighting response across horizontal bevels (`-X` vs `+X`) with
//!   `flip_x`, vertical bevels (`+Y` vs `-Y`) with `flip_y` (explicit `+Y` up vs `+V` down Y-flip),
//!   and `AlphaMode::Mask` cutout occluders blocking flanks while transmitting GI through windows.
//! - **AC-3**: Profile parity (`WebLite` `0.25x` / 4 cascades vs `IndieStandard` `0.5x` / 5 cascades)
//!   with zero steady-state target VRAM and compute/sample bind-group churn; real
//!   `examples/slice-hd2d` vertical slice rendered
//!   cleanly with RC2D + SDSM + Tilt-Shift DoF + Bloom + AgX; inactive short-circuit preserving
//!   `culled_passes == 2` and 0-delta 256-value sRGB round-trip on zero-emitter `Pure2D`, bypass on
//!   `Full3D`, non-`Final` `DebugView`s, `Disabled` VRAM eviction, and custom `ForwardMesh`
//!   `@group(0..=2)` coexistence alongside active `@group(3)` RC2D.
//! - **AC-4**: 1080p (`1920x1080`) `WebLite` (`480x270` -> `480x288`) & `IndieStandard` (`960x540`
//!   -> `960x576`) dispatch, bounded cached VRAM, zero steady-state target VRAM and compute/sample
//!   bind-group churn, GPU timestamp budget (`<= 1.0 ms` on
//!   hardware GPU / `TETHYS_REQUIRE_GPU_BENCH=1`), non-blocking `render_offscreen` contract, and
//!   zero-double-count persistent VRAM accounting.
//! - **AC-5**: All 18 canonical `Slang-Core` shaders pass portability pre-scan, live `slangc`
//!   WGSL/SPIR-V dual parity against checked-in WGSL, and `naga 25` (`Capabilities::empty()`)
//!   validation, plus `cargo tree` `standalone-runtime` isolation.

#![deny(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use tethys_argus::RecordedSceneSnapshot;
use tethys_assets::{
    CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex, TextureColorSpace, TextureFilter,
};
use tethys_core::Handle;
use tethys_core::math::{Mat4, Quat, Vec3};
use tethys_ecs::EntityId;
use tethys_mcp::OffscreenScreenshotEngine;
use tethys_mcp::screenshot::{ScreenshotRequestData, build_and_validate_render_camera_for_world};
use tethys_player::{
    DebugToggles, PlayerSession, PlayerSessionConfig, RenderSceneContext, SceneRenderBridge,
};
use tethys_render::pipeline::rc2d::Rc2dPrepareParams;
use tethys_render::{
    AdapterPreference, AlphaMode, BillboardMode, BloomConfig, CameraProjectionMode,
    CompiledShaderArtifact, DebugView, DirectionalLight, ExtractedEntity, ForwardPlusPipeline,
    FrameCounters, GpuResourceRegistry, LibSlangCliBackend, MaterialTag, MeshTag, OffscreenTarget,
    PASS_BLOOM_DOWNSAMPLE, PASS_BLOOM_UPSAMPLE, PASS_CLUSTER_LIGHT_CULL, PASS_CSM_SHADOW,
    PASS_DEPTH_PREPASS, PASS_FORWARD_PLUS, PASS_RC2D_CASCADE_MERGE, PASS_RC2D_JFA_DISTANCE,
    PASS_RC2D_SCENE_MAP, PASS_SDSM_BUILD_CASCADES, PASS_SDSM_DEPTH_REDUCE,
    PASS_TILT_SHIFT_DOF_BOKEH, PASS_TILT_SHIFT_DOF_COC, PASS_TONEMAP_RESOLVE, PostProcessConfig,
    PresentationExtractor, PresentationFrame, RC2D_INDIE_STANDARD_CASCADES,
    RC2D_INDIE_STANDARD_RAY_STEPS, RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS, RC2D_WEB_LITE_CASCADES,
    RC2D_WEB_LITE_RAY_STEPS, RC2D_WORKGROUP_SIZE, RadianceCascades2DConfig, RadianceCascades2DMode,
    RadianceCascades2DPass, ReflectedBinding, ReflectedBindingKind, ReflectedEntryPoint,
    ReflectedVertexInput, RenderCamera, RenderDevice, RenderDeviceConfig, RenderEnvironment,
    RenderMaterial, RenderProfile, SPIRV_MAGIC, ScreenshotFormat, SdsmConfig,
    ShaderPipelineProfile, ShaderReflection, ShaderStageKind, SharedPipelineLayouts,
    SpriteCardInstance, TemporalUpscalerMode, TiltShiftDofConfig, TiltShiftDofMode,
    TonemapOperator, blake3_rgba8_digest, estimate_texture_bytes, normalize_shader_line_endings,
    scan_slang_core_portability, srgb_u8_to_linear, validate_spirv_webgpu_core,
    validate_wgsl_webgpu_core,
};
use tethys_sim::{GlobalTransform3D, PhysicsPlane, WorldProfile, WorldProfileConfig};

/// Process-local lock serializing Lavapipe GPU tests so Mesa/Lavapipe driver teardown never races
/// across parallel `cargo test` threads.
static LAVAPIPE_MUTEX: Mutex<()> = Mutex::new(());
static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_rc2d_acceptance_{prefix}_{}_{seq}",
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

fn require_gpu_bench_enabled() -> bool {
    std::env::var("TETHYS_REQUIRE_GPU_BENCH")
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

fn acquire_bench_device() -> Option<RenderDevice> {
    let require_gpu = require_gpu_bench_enabled();
    if require_gpu {
        let dev = RenderDevice::new_offscreen(
            RenderDeviceConfig::default()
                .with_preference(AdapterPreference::HardwareOnly)
                .with_required_features(wgpu::Features::TIMESTAMP_QUERY),
        )
        .expect("TETHYS_REQUIRE_GPU_BENCH=1 requires a hardware GPU with TIMESTAMP_QUERY");
        return Some(dev);
    }
    if let Ok(dev) = RenderDevice::new_offscreen(
        RenderDeviceConfig::default()
            .with_preference(AdapterPreference::SoftwareFallback)
            .with_required_features(wgpu::Features::TIMESTAMP_QUERY),
    ) {
        return Some(dev);
    }
    acquire_offscreen_device()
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

fn rgba_pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn luma_u8(px: [u8; 4]) -> f64 {
    0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2])
}

fn mean_luma_region(
    rgba: &[u8],
    width: u32,
    height: u32,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
) -> f64 {
    let x_end = x1.min(width);
    let y_end = y1.min(height);
    assert!(x0 < x_end && y0 < y_end, "empty sample region");
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for y in y0..y_end {
        for x in x0..x_end {
            sum += luma_u8(rgba_pixel(rgba, width, x, y));
            count += 1;
        }
    }
    sum / (count as f64)
}

fn mean_linear_luma_region(
    rgba: &[u8],
    width: u32,
    height: u32,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
) -> f64 {
    let x_end = x1.min(width);
    let y_end = y1.min(height);
    assert!(x0 < x_end && y0 < y_end, "empty sample region");
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for y in y0..y_end {
        for x in x0..x_end {
            let px = rgba_pixel(rgba, width, x, y);
            let r = f64::from(srgb_u8_to_linear(px[0]));
            let g = f64::from(srgb_u8_to_linear(px[1]));
            let b = f64::from(srgb_u8_to_linear(px[2]));
            sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            count += 1;
        }
    }
    sum / (count as f64)
}

fn count_distinct_rgba_colors(rgba: &[u8]) -> usize {
    let mut colors: BTreeSet<[u8; 3]> = BTreeSet::new();
    for px in rgba.chunks_exact(4) {
        colors.insert([px[0], px[1], px[2]]);
    }
    colors.len()
}

fn make_unit_quad_mesh() -> CookedMesh {
    CookedMesh {
        lods: vec![CookedMeshLod {
            level: 0,
            vertices: vec![
                CookedVertex {
                    pos: [-0.5, -0.5, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [0.0, 1.0],
                    joints: None,
                    weights: None,
                },
                CookedVertex {
                    pos: [0.5, -0.5, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [1.0, 1.0],
                    joints: None,
                    weights: None,
                },
                CookedVertex {
                    pos: [0.5, 0.5, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [1.0, 0.0],
                    joints: None,
                    weights: None,
                },
                CookedVertex {
                    pos: [-0.5, 0.5, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [0.0, 0.0],
                    joints: None,
                    weights: None,
                },
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            submeshes: vec![CookedSubmesh {
                material: "default".to_owned(),
                first_index: 0,
                index_count: 6,
            }],
        }],
        materials: vec!["default".to_owned()],
        bounds_min: [-0.5, -0.5, 0.0],
        bounds_max: [0.5, 0.5, 0.0],
    }
}

fn make_entity(
    id: u32,
    mesh_handle: Handle<MeshTag>,
    material_handle: Handle<MaterialTag>,
    pos: [f32; 3],
    scale: [f32; 3],
    cast_shadows: bool,
) -> ExtractedEntity {
    let tf = GlobalTransform3D::from_mat4(Mat4::from_scale_rotation_translation(
        Vec3::from_array(scale),
        Quat::IDENTITY,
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
        sdf_handle: Handle::INVALID,
        visible: true,
        cast_shadows,
        receive_shadows: true,
        flipbook: None,
        animation_pose: None,
        prev_animation_pose: None,
        reactive_weight: 0.0,
    }
}

fn make_ortho_camera(ortho_height: f32, ppu: f32, pixel_snap: bool) -> RenderCamera {
    RenderCamera {
        position: [0.0, 0.0, 10.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjectionMode::Orthographic {
            ortho_height,
            pixels_per_unit: ppu,
            pixel_snap,
        },
    }
    .canonicalized()
}

fn base_frame(
    width: u32,
    height: u32,
    profile: WorldProfile,
    render_profile: RenderProfile,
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
        render_profile,
        debug_view: DebugView::Final,
        scale_factor: 1.0,
        camera,
        prev_camera: None,
        environment: RenderEnvironment {
            ambient_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            clear_color: [0.0, 0.0, 0.0, 1.0],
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
        .expect("configure clean postprocess for GI measurement");
}

fn readback_timestamps_6(device: &RenderDevice, staging: &wgpu::Buffer) -> [u64; 6] {
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .device()
        .poll(wgpu::PollType::Wait)
        .expect("poll wait for timestamp readback");
    rx.recv()
        .expect("receive timestamp readback callback")
        .expect("map_async timestamp staging buffer");
    let mapped = slice.get_mapped_range();
    let mut out = [0_u64; 6];
    for (dst, chunk) in out.iter_mut().zip(mapped.chunks_exact(8)) {
        *dst = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
    }
    drop(mapped);
    staging.unmap();
    out
}

fn solid_color_forward_wgsl(rgb: [f32; 3]) -> String {
    let shared = tethys_render::SHARED_ABI_WGSL;
    let g0 = tethys_render::pipeline::uniforms::GROUP0_FRAME_LIGHTING_WGSL;
    let g1 = tethys_render::pipeline::uniforms::GROUP1_MATERIAL_WGSL;
    let g2 = tethys_render::pipeline::uniforms::GROUP2_MESH_INSTANCE_WGSL;
    format!(
        r#"{shared}
{g0}
{g1}
{g2}

struct VsOut {{
    @builtin(position) clip_pos: vec4<f32>,
}};

@vertex
fn vs_forward_mesh(v: GpuVertexInput) -> VsOut {{
    var out: VsOut;
    let world_pos = instance.model * vec4<f32>(v.pos, 1.0);
    out.clip_pos = frame.view_proj * world_pos;
    return out;
}}

@fragment
fn fs_forward_opaque(in: VsOut) -> @location(0) vec4<f32> {{
    let _touch = material.albedo_color.a;
    return vec4<f32>({:.4}, {:.4}, {:.4}, 1.0);
}}
"#,
        rgb[0], rgb[1], rgb[2]
    )
}

fn minimal_forward_mesh_reflection() -> ShaderReflection {
    let mut refl = ShaderReflection {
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
        bindings: vec![
            ReflectedBinding {
                group: 0,
                binding: 0,
                name: "frame".to_owned(),
                kind: ReflectedBindingKind::UniformBuffer,
                min_binding_size: Some(416),
                visibility: vec![ShaderStageKind::Vertex, ShaderStageKind::Fragment],
            },
            ReflectedBinding {
                group: 1,
                binding: 0,
                name: "material".to_owned(),
                kind: ReflectedBindingKind::UniformBuffer,
                min_binding_size: Some(96),
                visibility: vec![ShaderStageKind::Fragment],
            },
            ReflectedBinding {
                group: 2,
                binding: 0,
                name: "instance".to_owned(),
                kind: ReflectedBindingKind::UniformBuffer,
                min_binding_size: Some(128),
                visibility: vec![ShaderStageKind::Vertex],
            },
        ],
        vertex_inputs: vec![
            ReflectedVertexInput {
                location: 0,
                name: "pos".to_owned(),
            },
            ReflectedVertexInput {
                location: 1,
                name: "normal".to_owned(),
            },
        ],
    };
    refl.canonicalize();
    refl
}

#[test]
fn ac1_soft_penumbra_zero_thin_wall_leak_and_isotropic_tiny_viewports() {
    let _guard = LAVAPIPE_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(dev) = acquire_offscreen_device() else {
        return;
    };

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (w, h) = (512_u32, 256_u32);
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline = ForwardPlusPipeline::new(&dev, format).expect("init pipeline");
    disable_post_for_gi_measurement(&mut pipeline);
    let target = OffscreenTarget::new(&dev, w, h, format).expect("offscreen target");

    let quad = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac1_quad",
            &make_unit_quad_mesh(),
        )
        .expect("upload quad");
    let floor_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.85, 0.85, 0.85, 1.0],
            roughness: 1.0,
            metallic: 0.0,
            cast_shadows: false,
            ..RenderMaterial::default()
        })
        .expect("floor mat");
    let emitter_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            emissive_color: [8.0, 4.0, 1.0],
            roughness: 1.0,
            metallic: 0.0,
            cast_shadows: true,
            ..RenderMaterial::default()
        })
        .expect("emitter mat");
    let wall_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.05, 0.05, 0.05, 1.0],
            roughness: 1.0,
            metallic: 0.0,
            cast_shadows: true,
            ..RenderMaterial::default()
        })
        .expect("wall mat");

    // Verify zero baked lightmap / GI textures are uploaded in the registry (uploaded VRAM
    // equals the single unit-quad mesh alone).
    let quad_vram = registry.mesh(quad).expect("uploaded quad").vram_bytes;
    assert_eq!(
        registry.uploaded_vram_bytes(),
        quad_vram,
        "AC-1 requires zero offline lightmaps or baked GI textures in GpuResourceRegistry"
    );

    // Orthographic camera: X in [-8, 8], Y in [-4, 4] on 512x256 (32 px / world unit).
    // - Emitter on left: x in [-6.5, -5.0] (px 48..96), y in [-1.5, 1.5] (px 80..176)
    // - Thin opaque wall at center anchored to bottom: x in [-0.25, 0.25] (px 248..264, only
    //   4 active texels wide at WebLite 0.25x!), y in [-4.0, 1.2] (px 90..256), leaving an open
    //   aperture above (y in [1.2, 4.0], px 0..90) so soft penumbra spreads cleanly behind the top
    //   edge while deep umbra sits behind the lower-mid wall.
    // - Lit diffuse sprite receiver on the direct side at x = -2.6 (px ~173).
    let cam = make_ortho_camera(8.0, 32.0, false);

    for render_profile in [RenderProfile::IndieStandard, RenderProfile::WebLite] {
        let rc2d_cfg = RadianceCascades2DConfig {
            gi_intensity: 1.0,
            ..RadianceCascades2DConfig::default()
        };
        assert!(
            rc2d_cfg.normal_sample_bias_texels <= RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS,
            "normal_sample_bias_texels must stay <= 0.35"
        );
        pipeline
            .set_radiance_cascades_2d_config(rc2d_cfg)
            .expect("set RC2D config");

        let mut frame = base_frame(w, h, WorldProfile::Hd2D, render_profile, cam);
        frame.entities = vec![
            make_entity(
                1,
                quad,
                floor_mat,
                [0.0, 0.0, -2.0],
                [16.0, 8.0, 1.0],
                false,
            ),
            make_entity(
                2,
                quad,
                emitter_mat,
                [-5.75, 0.0, 0.0],
                [1.5, 3.0, 1.0],
                true,
            ),
            make_entity(3, quad, wall_mat, [0.0, -1.4, 0.0], [0.5, 5.2, 1.0], true),
        ];
        // Include a lit diffuse sprite receiver in the direct GI zone as well.
        frame.sprite_cards = vec![SpriteCardInstance {
            sort_id: 1,
            world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                -2.6, 0.0, -0.5,
            ))),
            prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                -2.6, 0.0, -0.5,
            ))),
            size: [1.0, 1.0],
            tint: [0.9, 0.9, 0.9, 1.0],
            alpha_mode: AlphaMode::Opaque,
            billboard: BillboardMode::None,
            lit: true,
            cast_shadows: false,
            receive_shadows: false,
            ..SpriteCardInstance::default()
        }];

        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
        pipeline
            .render_offscreen(&dev, &registry, &frame, &target)
            .unwrap_or_else(|e| panic!("render HD-2D penumbra ({render_profile:?}): {e}"));
        assert_zero_validation_errors(&dev, &format!("AC-1 HD-2D {render_profile:?}"));

        let exec = pipeline.last_executed_pass_names();
        assert!(exec.iter().any(|n| n == PASS_RC2D_SCENE_MAP));
        assert!(exec.iter().any(|n| n == PASS_RC2D_JFA_DISTANCE));
        assert!(exec.iter().any(|n| n == PASS_RC2D_CASCADE_MERGE));

        let rgba = target
            .readback_rgba8(&dev)
            .expect("readback HD-2D penumbra");

        // Direct lit floor & sprite on emitter side: x in [148..198], y in [104..152]
        let direct_luma = mean_luma_region(&rgba, w, h, 148, 198, 104, 152);
        let direct_linear = mean_linear_luma_region(&rgba, w, h, 148, 198, 104, 152);
        // Penumbra behind wall near top opening: x in [304..360], y in [36..72]
        let penumbra_luma = mean_luma_region(&rgba, w, h, 304, 360, 36, 72);
        // Deep umbra right behind thin opaque wall (wall right edge is x=264): x in [268..288], y in [168..212]
        let umbra_luma = mean_luma_region(&rgba, w, h, 268, 288, 168, 212);
        let umbra_linear = mean_linear_luma_region(&rgba, w, h, 268, 288, 168, 212);

        assert!(
            direct_luma > 70.0,
            "{render_profile:?}: direct GI region must be brightly lit (direct={direct_luma:.2})"
        );
        assert!(
            penumbra_luma > umbra_luma + 10.0 && direct_luma > penumbra_luma + 10.0,
            "{render_profile:?}: expected smooth penumbra gradient direct ({direct_luma:.2}) > penumbra ({penumbra_luma:.2}) > umbra ({umbra_luma:.2})"
        );
        assert!(
            umbra_luma < direct_luma * 0.25 && umbra_linear < direct_linear * 0.08,
            "{render_profile:?}: thin opaque wall must block light leakage (umbra_srgb={umbra_luma:.2}, direct_srgb={direct_luma:.2}, umbra_lin={umbra_linear:.4}, direct_lin={direct_linear:.4})"
        );
    }

    // Part B: Lit `WorldProfile::Pure2D` GI automatically activates under `Auto2D` when an
    // emissive sprite is present and casts soft GI + wall occlusion onto lit sprite receivers.
    let white_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "ac1_white_1x1",
            1,
            1,
            &[255, 255, 255, 255],
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload white tex");

    let mut pure2d_frame = base_frame(
        w,
        h,
        WorldProfile::Pure2D,
        RenderProfile::IndieStandard,
        cam,
    );
    pure2d_frame.sprite_cards = vec![
        // Lit sprite receiver on unoccluded side of wall (left-center)
        SpriteCardInstance {
            sort_id: 1,
            world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                -2.6, 0.0, -1.0,
            ))),
            prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                -2.6, 0.0, -1.0,
            ))),
            size: [2.0, 2.0],
            albedo_texture: white_tex,
            tint: [0.9, 0.9, 0.9, 1.0],
            alpha_mode: AlphaMode::Opaque,
            billboard: BillboardMode::None,
            lit: true,
            cast_shadows: false,
            receive_shadows: false,
            ..SpriteCardInstance::default()
        },
        // Lit sprite receiver immediately behind opaque wall (right-center)
        SpriteCardInstance {
            sort_id: 2,
            world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                2.0, 0.0, -1.0,
            ))),
            prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                2.0, 0.0, -1.0,
            ))),
            size: [2.0, 2.0],
            albedo_texture: white_tex,
            tint: [0.9, 0.9, 0.9, 1.0],
            alpha_mode: AlphaMode::Opaque,
            billboard: BillboardMode::None,
            lit: true,
            cast_shadows: false,
            receive_shadows: false,
            ..SpriteCardInstance::default()
        },
        // Emissive sprite on far left
        SpriteCardInstance {
            sort_id: 3,
            world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                -5.75, 0.0, 0.0,
            ))),
            prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                -5.75, 0.0, 0.0,
            ))),
            size: [1.5, 3.0],
            albedo_texture: white_tex,
            emissive_texture: white_tex,
            emissive_factor: [10.0, 6.0, 2.0],
            alpha_mode: AlphaMode::Opaque,
            billboard: BillboardMode::None,
            lit: false,
            cast_shadows: true,
            receive_shadows: false,
            ..SpriteCardInstance::default()
        },
        // Opaque occluder wall sprite in center
        SpriteCardInstance {
            sort_id: 4,
            world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                0.0, 0.0, 0.0,
            ))),
            prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                0.0, 0.0, 0.0,
            ))),
            size: [0.7, 5.0],
            albedo_texture: white_tex,
            tint: [0.05, 0.05, 0.05, 1.0],
            alpha_mode: AlphaMode::Opaque,
            billboard: BillboardMode::None,
            lit: false,
            cast_shadows: true,
            receive_shadows: false,
            occludes_gi: true,
            ..SpriteCardInstance::default()
        },
    ];

    pipeline
        .set_radiance_cascades_2d_config(RadianceCascades2DConfig {
            mode: RadianceCascades2DMode::Auto2D,
            gi_intensity: 2.0,
            ..RadianceCascades2DConfig::default()
        })
        .expect("set Auto2D config");

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &pure2d_frame, &target)
        .expect("render lit Pure2D GI");
    assert_zero_validation_errors(&dev, "AC-1 lit Pure2D GI");

    let pure2d_exec = pipeline.last_executed_pass_names();
    assert!(pure2d_exec.iter().any(|n| n == PASS_RC2D_SCENE_MAP));
    assert!(pure2d_exec.iter().any(|n| n == PASS_RC2D_JFA_DISTANCE));
    assert!(pure2d_exec.iter().any(|n| n == PASS_RC2D_CASCADE_MERGE));

    let pure2d_rgba = target.readback_rgba8(&dev).expect("readback lit Pure2D GI");
    // Unoccluded lit sprite center: x ~ 173, y ~ 128; Occluded lit sprite center: x ~ 320, y ~ 128.
    let pure2d_lit = mean_luma_region(&pure2d_rgba, w, h, 158, 188, 112, 144);
    let pure2d_occluded = mean_luma_region(&pure2d_rgba, w, h, 304, 336, 112, 144);
    assert!(
        pure2d_lit > 60.0 && pure2d_lit > pure2d_occluded * 3.0,
        "lit Pure2D sprite must receive strong GI ({pure2d_lit:.2}) while occluded sprite behind wall stays dark ({pure2d_occluded:.2})"
    );

    // Part C: Tiny / odd viewports (`1x1`, `17x13`) and wide `320x180` isotropic symmetry.
    for (vw, vh) in [(1_u32, 1_u32), (17, 13)] {
        let tiny_target = OffscreenTarget::new(&dev, vw, vh, format).expect("tiny target");
        let mut tiny_frame = base_frame(
            vw,
            vh,
            WorldProfile::Hd2D,
            RenderProfile::IndieStandard,
            cam,
        );
        tiny_frame.entities = vec![
            make_entity(
                1,
                quad,
                floor_mat,
                [0.0, 0.0, -2.0],
                [16.0, 8.0, 1.0],
                false,
            ),
            make_entity(2, quad, emitter_mat, [0.0, 0.0, 0.0], [1.2, 1.2, 1.0], true),
        ];
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
        pipeline
            .render_offscreen(&dev, &registry, &tiny_frame, &tiny_target)
            .unwrap_or_else(|e| panic!("render tiny viewport {vw}x{vh}: {e}"));
        assert_zero_validation_errors(&dev, &format!("AC-1 tiny viewport {vw}x{vh}"));
    }

    // Wide `320x180` (16:9) isotropic test: centered square emitter -> equal distance probes
    // horizontally (+dx px) vs vertically (+dy px) must receive symmetric GI!
    let (iw, ih) = (320_u32, 180_u32);
    let iso_target = OffscreenTarget::new(&dev, iw, ih, format).expect("320x180 target");
    // ortho_height = 9.0 -> 20 px / world unit (X in [-8, 8], Y in [-4.5, 4.5]).
    let iso_cam = make_ortho_camera(9.0, 20.0, false);
    let mut iso_frame = base_frame(
        iw,
        ih,
        WorldProfile::Hd2D,
        RenderProfile::IndieStandard,
        iso_cam,
    );
    iso_frame.entities = vec![
        make_entity(
            1,
            quad,
            floor_mat,
            [0.0, 0.0, -2.0],
            [18.0, 10.0, 1.0],
            false,
        ),
        make_entity(2, quad, emitter_mat, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], true),
    ];

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &iso_frame, &iso_target)
        .expect("render 320x180 isotropic frame");
    assert_zero_validation_errors(&dev, "AC-1 320x180 isotropic frame");

    let iso_rgba = iso_target.readback_rgba8(&dev).expect("readback 320x180");
    // Center is (160, 90); sample at exact +/-40 px offset horizontally and vertically.
    let horiz_probe = mean_luma_region(&iso_rgba, iw, ih, 196, 204, 86, 94);
    let vert_probe = mean_luma_region(&iso_rgba, iw, ih, 156, 164, 126, 134);
    let max_probe = horiz_probe.max(vert_probe).max(1.0);
    let rel_diff = (horiz_probe - vert_probe).abs() / max_probe;
    assert!(
        horiz_probe > 40.0 && vert_probe > 40.0 && rel_diff < 0.25,
        "320x180 RC2D illumination must be isotropic without atlas-padding stretch (horiz={horiz_probe:.2}, vert={vert_probe:.2}, rel_diff={rel_diff:.3})"
    );
}

#[test]
fn ac2_normal_mapped_sprite_horizontal_vertical_flip_and_alpha_mask_occluder() {
    let _guard = LAVAPIPE_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(dev) = acquire_offscreen_device() else {
        return;
    };

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (w, h) = (192_u32, 192_u32);
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline = ForwardPlusPipeline::new(&dev, format).expect("init pipeline");
    disable_post_for_gi_measurement(&mut pipeline);
    pipeline
        .set_radiance_cascades_2d_config(RadianceCascades2DConfig {
            gi_intensity: 2.5,
            ..RadianceCascades2DConfig::default()
        })
        .expect("set RC2D config");
    let target = OffscreenTarget::new(&dev, w, h, format).expect("offscreen target");

    let quad = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac2_quad",
            &make_unit_quad_mesh(),
        )
        .expect("upload quad");
    let emitter_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            emissive_color: [16.0, 16.0, 16.0],
            cast_shadows: true,
            ..RenderMaterial::default()
        })
        .expect("emitter mat");
    let floor_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.85, 0.85, 0.85, 1.0],
            roughness: 1.0,
            metallic: 0.0,
            cast_shadows: false,
            ..RenderMaterial::default()
        })
        .expect("floor mat");

    let white_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "ac2_white",
            1,
            1,
            &[235, 235, 235, 255],
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload white");

    // 1. Horizontal bevel normal map: left half (-X) = (18, 128, 195), right half (+X) = (238, 128, 195).
    let mut h_bevel = vec![0_u8; 16 * 16 * 4];
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            let idx = ((y * 16 + x) * 4) as usize;
            let px = if x < 8 {
                [18_u8, 128, 195, 255]
            } else {
                [238_u8, 128, 195, 255]
            };
            h_bevel[idx..idx + 4].copy_from_slice(&px);
        }
    }
    let h_bevel_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "ac2_h_bevel_normal",
            16,
            16,
            &h_bevel,
            TextureColorSpace::Linear,
            TextureFilter::Nearest,
        )
        .expect("upload h_bevel");

    // Uniform -X tilted normal map to prove `flip_x: true` inverts horizontal normal direction.
    let uniform_neg_x_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "ac2_uniform_neg_x_normal",
            1,
            1,
            &[18, 128, 195, 255],
            TextureColorSpace::Linear,
            TextureFilter::Nearest,
        )
        .expect("upload uniform -X");

    // 2. Vertical bevel normal map: top half (+Y, y < 8) = (128, 238, 195),
    //    bottom half (-Y, y >= 8) = (128, 18, 195).
    let mut v_bevel = vec![0_u8; 16 * 16 * 4];
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            let idx = ((y * 16 + x) * 4) as usize;
            let px = if y < 8 {
                [128_u8, 238, 195, 255]
            } else {
                [128_u8, 18, 195, 255]
            };
            v_bevel[idx..idx + 4].copy_from_slice(&px);
        }
    }
    let v_bevel_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "ac2_v_bevel_normal",
            16,
            16,
            &v_bevel,
            TextureColorSpace::Linear,
            TextureFilter::Nearest,
        )
        .expect("upload v_bevel");

    // Uniform +Y tilted normal map to prove `flip_y: true` inverts vertical normal direction.
    let uniform_pos_y_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "ac2_uniform_pos_y_normal",
            1,
            1,
            &[128, 238, 195, 255],
            TextureColorSpace::Linear,
            TextureFilter::Nearest,
        )
        .expect("upload uniform +Y");

    // Orthographic camera: X in [-4, 4], Y in [-4, 4] on 192x192 (24 px / world unit).
    let cam = make_ortho_camera(8.0, 24.0, false);

    let mut render_normal_case = |emitter_pos: [f32; 3],
                                  normal_tex: Handle<tethys_render::TextureTag>,
                                  flip_x: bool,
                                  flip_y: bool,
                                  cast_shadows: bool|
     -> Vec<u8> {
        let mut frame = base_frame(w, h, WorldProfile::Hd2D, RenderProfile::IndieStandard, cam);
        frame.entities = vec![make_entity(
            1,
            quad,
            emitter_mat,
            emitter_pos,
            [1.0, 1.0, 1.0],
            true,
        )];
        let card = SpriteCardInstance {
            sort_id: 1,
            world_transform: GlobalTransform3D::IDENTITY,
            prev_world_transform: GlobalTransform3D::IDENTITY,
            size: [2.5, 2.5],
            albedo_texture: white_tex,
            normal_texture: normal_tex,
            alpha_mode: AlphaMode::Opaque,
            billboard: BillboardMode::None,
            flip_x,
            flip_y,
            lit: true,
            cast_shadows,
            receive_shadows: false,
            ..SpriteCardInstance::default()
        };
        assert!(
            !card.occludes_gi,
            "SpriteCardInstance::default().occludes_gi must be false so lit sprites never self-occlude"
        );
        frame.sprite_cards = vec![card];
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
        pipeline
            .render_offscreen(&dev, &registry, &frame, &target)
            .expect("render normal-mapped sprite");
        assert_zero_validation_errors(&dev, "AC-2 normal-mapped sprite");
        target.readback_rgba8(&dev).expect("readback sprite")
    };

    // Sprite spans x in [66..126], y in [66..126] (center = 96, 96).
    // Horizontal bevel: left emitter -> left half > right half; right emitter -> right half > left half.
    let h_left_emit = render_normal_case([-3.0, 0.0, 0.0], h_bevel_tex, false, false, false);
    let hl_left = mean_luma_region(&h_left_emit, w, h, 72, 92, 76, 116);
    let hl_right = mean_luma_region(&h_left_emit, w, h, 100, 120, 76, 116);
    assert!(
        hl_left > hl_right + 12.0,
        "horizontal bevel with left emitter: left half ({hl_left:.2}) must be brighter than right half ({hl_right:.2})"
    );

    let h_right_emit = render_normal_case([3.0, 0.0, 0.0], h_bevel_tex, false, false, false);
    let hr_left = mean_luma_region(&h_right_emit, w, h, 72, 92, 76, 116);
    let hr_right = mean_luma_region(&h_right_emit, w, h, 100, 120, 76, 116);
    assert!(
        hr_right > hr_left + 12.0,
        "horizontal bevel with right emitter: right half ({hr_right:.2}) must be brighter than left half ({hr_left:.2})"
    );

    // `flip_x: true` preserves convex bevel orientation AND inverts uniform -X normal response!
    let h_bevel_flipped = render_normal_case([-3.0, 0.0, 0.0], h_bevel_tex, true, false, false);
    let hbf_left = mean_luma_region(&h_bevel_flipped, w, h, 72, 92, 76, 116);
    let hbf_right = mean_luma_region(&h_bevel_flipped, w, h, 100, 120, 76, 116);
    assert!(
        hbf_left > hbf_right + 12.0,
        "flip_x on symmetric convex bevel must preserve left-facing normal on screen-left (left={hbf_left:.2}, right={hbf_right:.2})"
    );

    let ux_left_normal =
        render_normal_case([-3.0, 0.0, 0.0], uniform_neg_x_tex, false, false, false);
    let ux_left_flipped =
        render_normal_case([-3.0, 0.0, 0.0], uniform_neg_x_tex, true, false, false);
    let ux_right_normal =
        render_normal_case([3.0, 0.0, 0.0], uniform_neg_x_tex, false, false, false);
    let ux_right_flipped =
        render_normal_case([3.0, 0.0, 0.0], uniform_neg_x_tex, true, false, false);
    let luma_ux_ln = mean_luma_region(&ux_left_normal, w, h, 76, 116, 76, 116);
    let luma_ux_lf = mean_luma_region(&ux_left_flipped, w, h, 76, 116, 76, 116);
    let luma_ux_rn = mean_luma_region(&ux_right_normal, w, h, 76, 116, 76, 116);
    let luma_ux_rf = mean_luma_region(&ux_right_flipped, w, h, 76, 116, 76, 116);
    assert!(
        luma_ux_ln > luma_ux_lf + 12.0 && luma_ux_rf > luma_ux_rn + 12.0,
        "flip_x: true must invert horizontal normal lighting response (left: {luma_ux_ln:.2} -> {luma_ux_lf:.2}; right: {luma_ux_rn:.2} -> {luma_ux_rf:.2})"
    );

    // Vertical bevel: top emitter -> top half > bottom half; bottom emitter -> bottom half > top half.
    // Explicitly proves view-space (+Y up) vs WebGPU UV (+V down) Y-flip!
    let v_top_emit = render_normal_case([0.0, 3.0, 0.0], v_bevel_tex, false, false, false);
    let vt_top = mean_luma_region(&v_top_emit, w, h, 76, 116, 72, 92);
    let vt_bot = mean_luma_region(&v_top_emit, w, h, 76, 116, 100, 120);
    assert!(
        vt_top > vt_bot + 12.0,
        "vertical bevel with top emitter: top half ({vt_top:.2}) must be brighter than bottom half ({vt_bot:.2})"
    );

    let v_bot_emit = render_normal_case([0.0, -3.0, 0.0], v_bevel_tex, false, false, false);
    let vb_top = mean_luma_region(&v_bot_emit, w, h, 76, 116, 72, 92);
    let vb_bot = mean_luma_region(&v_bot_emit, w, h, 76, 116, 100, 120);
    assert!(
        vb_bot > vb_top + 12.0,
        "vertical bevel with bottom emitter: bottom half ({vb_bot:.2}) must be brighter than top half ({vb_top:.2})"
    );

    // `flip_y: true` preserves convex bevel orientation AND inverts uniform +Y normal response!
    let v_bevel_flipped = render_normal_case([0.0, 3.0, 0.0], v_bevel_tex, false, true, false);
    let vbf_top = mean_luma_region(&v_bevel_flipped, w, h, 76, 116, 72, 92);
    let vbf_bot = mean_luma_region(&v_bevel_flipped, w, h, 76, 116, 100, 120);
    assert!(
        vbf_top > vbf_bot + 12.0,
        "flip_y on symmetric convex bevel must preserve up-facing normal on screen-top (top={vbf_top:.2}, bot={vbf_bot:.2})"
    );

    let uy_top_normal = render_normal_case([0.0, 3.0, 0.0], uniform_pos_y_tex, false, false, false);
    let uy_top_flipped = render_normal_case([0.0, 3.0, 0.0], uniform_pos_y_tex, false, true, false);
    let uy_bot_normal =
        render_normal_case([0.0, -3.0, 0.0], uniform_pos_y_tex, false, false, false);
    let uy_bot_flipped =
        render_normal_case([0.0, -3.0, 0.0], uniform_pos_y_tex, false, true, false);
    let luma_uy_tn = mean_luma_region(&uy_top_normal, w, h, 76, 116, 76, 116);
    let luma_uy_tf = mean_luma_region(&uy_top_flipped, w, h, 76, 116, 76, 116);
    let luma_uy_bn = mean_luma_region(&uy_bot_normal, w, h, 76, 116, 76, 116);
    let luma_uy_bf = mean_luma_region(&uy_bot_flipped, w, h, 76, 116, 76, 116);
    assert!(
        luma_uy_tn > luma_uy_tf + 12.0 && luma_uy_bf > luma_uy_bn + 12.0,
        "flip_y: true must invert vertical normal lighting response (top: {luma_uy_tn:.2} -> {luma_uy_tf:.2}; bottom: {luma_uy_bn:.2} -> {luma_uy_bf:.2})"
    );

    // 2b. Decoupled `occludes_gi`: a normal-mapped character/prop sprite with `cast_shadows: true`
    //     and default `occludes_gi: false` receives full directional normal-mapped GI across its
    //     interior (both horizontal and vertical bevel contrast) without self-occluding!
    let h_shadow_caster_left =
        render_normal_case([-3.0, 0.0, 0.0], h_bevel_tex, false, false, true);
    let hscl_left = mean_luma_region(&h_shadow_caster_left, w, h, 72, 92, 76, 116);
    let hscl_right = mean_luma_region(&h_shadow_caster_left, w, h, 100, 120, 76, 116);
    let hscl_interior = mean_luma_region(&h_shadow_caster_left, w, h, 86, 106, 86, 106);
    assert!(
        hscl_left > hscl_right + 12.0 && hscl_interior > 40.0,
        "cast_shadows: true sprite with default occludes_gi: false must receive full horizontal normal-mapped GI across its interior without self-occluding (left={hscl_left:.2}, right={hscl_right:.2}, interior={hscl_interior:.2})"
    );

    let v_shadow_caster_top = render_normal_case([0.0, 3.0, 0.0], v_bevel_tex, false, false, true);
    let vsct_top = mean_luma_region(&v_shadow_caster_top, w, h, 76, 116, 72, 92);
    let vsct_bot = mean_luma_region(&v_shadow_caster_top, w, h, 76, 116, 100, 120);
    let vsct_interior = mean_luma_region(&v_shadow_caster_top, w, h, 86, 106, 86, 106);
    assert!(
        vsct_top > vsct_bot + 12.0 && vsct_interior > 40.0,
        "cast_shadows: true sprite with default occludes_gi: false must receive full vertical normal-mapped GI across its interior without self-occluding (top={vsct_top:.2}, bot={vsct_bot:.2}, interior={vsct_interior:.2})"
    );

    // 3. `AlphaMode::Mask` cutout sprite occluder: opaque upper & lower flanks block GI while
    //    the transparent central window transmits bright GI onto the floor behind it!
    let mut window_wall_rgba = vec![0_u8; 16 * 32 * 4];
    for y in 0..32_u32 {
        for x in 0..16_u32 {
            let idx = ((y * 16 + x) * 4) as usize;
            let in_window = (12..20).contains(&y);
            if in_window {
                window_wall_rgba[idx..idx + 4].copy_from_slice(&[0, 0, 0, 0]);
            } else {
                window_wall_rgba[idx..idx + 4].copy_from_slice(&[20, 20, 20, 255]);
            }
        }
    }
    let window_wall_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "ac2_alpha_mask_window_wall",
            16,
            32,
            &window_wall_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload window wall");

    let mut mask_frame = base_frame(w, h, WorldProfile::Hd2D, RenderProfile::IndieStandard, cam);
    mask_frame.entities = vec![
        make_entity(1, quad, floor_mat, [0.0, 0.0, -2.0], [8.0, 8.0, 1.0], false),
        make_entity(
            2,
            quad,
            emitter_mat,
            [-2.8, 0.0, 0.0],
            [1.0, 4.5, 1.0],
            true,
        ),
    ];
    mask_frame.sprite_cards = vec![SpriteCardInstance {
        sort_id: 1,
        world_transform: GlobalTransform3D::IDENTITY,
        prev_world_transform: GlobalTransform3D::IDENTITY,
        size: [0.6, 7.5],
        albedo_texture: window_wall_tex,
        alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
        billboard: BillboardMode::None,
        lit: false,
        cast_shadows: true,
        receive_shadows: false,
        occludes_gi: true,
        ..SpriteCardInstance::default()
    }];

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &mask_frame, &target)
        .expect("render AlphaMode::Mask cutout occluder");
    assert_zero_validation_errors(&dev, "AC-2 AlphaMode::Mask cutout occluder");

    let mask_rgba = target.readback_rgba8(&dev).expect("readback mask wall");
    // Behind the wall (x in [114..136]):
    // - Transparent central window: y in [86..106]
    // - Opaque upper flank shadow:  y in [26..50]
    // - Opaque lower flank shadow:  y in [142..166]
    let behind_window = mean_luma_region(&mask_rgba, w, h, 114, 136, 86, 106);
    let behind_top_flank = mean_luma_region(&mask_rgba, w, h, 114, 136, 26, 50);
    let behind_bot_flank = mean_luma_region(&mask_rgba, w, h, 114, 136, 142, 166);
    assert!(
        behind_window > 60.0
            && behind_window > behind_top_flank + 25.0
            && behind_window > behind_bot_flank + 25.0,
        "AlphaMode::Mask wall must transmit GI through central window ({behind_window:.2}) while blocking upper ({behind_top_flank:.2}) and lower ({behind_bot_flank:.2}) opaque flanks"
    );
}

#[test]
fn ac3_profiles_zero_churn_slice_hd2d_and_bypass_contracts() {
    let _guard = LAVAPIPE_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(dev) = acquire_offscreen_device() else {
        return;
    };

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (w, h) = (256_u32, 144_u32);
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline = ForwardPlusPipeline::new(&dev, format).expect("init pipeline");
    let target = OffscreenTarget::new(&dev, w, h, format).expect("offscreen target");

    let quad = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "ac3_quad",
            &make_unit_quad_mesh(),
        )
        .expect("upload quad");
    let floor_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.7, 0.7, 0.7, 1.0],
            cast_shadows: false,
            ..RenderMaterial::default()
        })
        .expect("floor mat");
    let emitter_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            emissive_color: [10.0, 5.0, 2.0],
            cast_shadows: true,
            ..RenderMaterial::default()
        })
        .expect("emitter mat");

    let cam = make_ortho_camera(8.0, 18.0, false);
    let mut hd2d_frame = base_frame(w, h, WorldProfile::Hd2D, RenderProfile::WebLite, cam);
    hd2d_frame.entities = vec![
        make_entity(
            1,
            quad,
            floor_mat,
            [0.0, 0.0, -2.0],
            [16.0, 9.0, 1.0],
            false,
        ),
        make_entity(
            2,
            quad,
            emitter_mat,
            [-2.5, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            true,
        ),
    ];

    // 1. Profile parity & zero steady-state target VRAM and compute/sample bind-group churn across
    //    WebLite -> IndieStandard -> resize.
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    for tick in 1..=4_u64 {
        hd2d_frame.tick = tick;
        pipeline
            .render_offscreen(&dev, &registry, &hd2d_frame, &target)
            .expect("render WebLite frame");
        assert_eq!(
            pipeline
                .radiance_cascades_2d_pass()
                .target_allocation_count(),
            1,
            "WebLite steady-state frame {tick} must keep target_allocation_count == 1"
        );
    }
    assert_eq!(
        pipeline
            .radiance_cascades_2d_pass()
            .targets()
            .expect("WebLite targets")
            .cascade_count(),
        RC2D_WEB_LITE_CASCADES
    );

    hd2d_frame.render_profile = RenderProfile::IndieStandard;
    for tick in 5..=8_u64 {
        hd2d_frame.tick = tick;
        pipeline
            .render_offscreen(&dev, &registry, &hd2d_frame, &target)
            .expect("render IndieStandard frame");
        assert_eq!(
            pipeline
                .radiance_cascades_2d_pass()
                .target_allocation_count(),
            2,
            "IndieStandard steady-state frame {tick} must keep target_allocation_count == 2"
        );
    }
    assert_eq!(
        pipeline
            .radiance_cascades_2d_pass()
            .targets()
            .expect("IndieStandard targets")
            .cascade_count(),
        RC2D_INDIE_STANDARD_CASCADES
    );

    pipeline.on_surface_resize();
    assert!(pipeline.radiance_cascades_2d_pass().targets().is_none());
    hd2d_frame.tick = 9;
    pipeline
        .render_offscreen(&dev, &registry, &hd2d_frame, &target)
        .expect("render after surface resize");
    assert_eq!(
        pipeline
            .radiance_cascades_2d_pass()
            .target_allocation_count(),
        3,
        "post-resize render must reallocate RC2D targets exactly once (count == 3)"
    );
    assert_zero_validation_errors(&dev, "AC-3 profile parity & zero churn");

    // 2. Real `examples/slice-hd2d` vertical slice via `PlayerSession` + `SceneRenderBridge` with
    //    default RC2D + SDSM + Tilt-Shift DoF + Bloom + AgX enabled.
    let root = repo_root();
    let slice_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let slice_target =
        OffscreenTarget::new(&dev, 320, 180, slice_format).expect("slice-hd2d target");
    let mut cfg = PlayerSessionConfig::new(root.join("examples/slice-hd2d"));
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open examples/slice-hd2d");
    let mut bridge = SceneRenderBridge::new(&dev, slice_format).expect("create SceneRenderBridge");

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    let (slice_counters, _som) = session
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
        .expect("render examples/slice-hd2d");
    assert_zero_validation_errors(&dev, "AC-3 examples/slice-hd2d vertical slice");
    assert!(slice_counters.draw_calls > 0);
    // Exact active pass count on `examples/slice-hd2d` (`WorldProfile::Hd2D`, default SDSM +
    // RC2D + Tilt-Shift DoF + Bloom + AgX + `ui/hud.ui.json`, no punctual lights, no TSR, no
    // Argus debug overlays):
    //   1. `PASS_DEPTH_PREPASS`
    //   2. `PASS_SDSM_DEPTH_REDUCE`
    //   3. `PASS_SDSM_BUILD_CASCADES`
    //   4. `PASS_CSM_SHADOW`
    //   5. `PASS_RC2D_SCENE_MAP`
    //   6. `PASS_RC2D_JFA_DISTANCE`
    //   7. `PASS_RC2D_CASCADE_MERGE`
    //   8. `PASS_FORWARD_PLUS`
    //   9. `PASS_TILT_SHIFT_DOF_COC`
    //  10. `PASS_TILT_SHIFT_DOF_BOKEH`
    //  11. `PASS_BLOOM_DOWNSAMPLE`
    //  12. `PASS_BLOOM_UPSAMPLE`
    //  13. `PASS_TONEMAP_RESOLVE`
    //  14. `PASS_UI_OVERLAY`
    assert_eq!(
        slice_counters.executed_passes, 14,
        "expected all 14 active passes (including PASS_RC2D_SCENE_MAP, PASS_RC2D_JFA_DISTANCE, and PASS_RC2D_CASCADE_MERGE) on examples/slice-hd2d, got {}",
        slice_counters.executed_passes
    );
    assert_eq!(
        bridge.radiance_cascades_2d_config().mode,
        RadianceCascades2DMode::Auto2D
    );
    let slice_on_rgba = slice_target
        .readback_rgba8(&dev)
        .expect("readback slice-hd2d (RC2D enabled)");
    assert!(
        count_distinct_rgba_colors(&slice_on_rgba) >= 16,
        "examples/slice-hd2d must render colorful non-blank output"
    );

    // Cross-bridge parity on `examples/slice-hd2d`: verify `SceneRenderBridge` and
    // `OffscreenScreenshotEngine` produce bit-identical RGBA8 BLAKE3 digests (proving matching
    // `has_collider` sprite shadow gating and RC2D GI on non-Pure2D scenes with decor sprites).
    let parity_tick = session.current_display_tick();
    let mut mcp_world = session
        .booted()
        .build_scratch_world(session.active_workspace())
        .expect("build scratch world for slice-hd2d parity");
    let parity_kf = session
        .booted()
        .sim
        .world()
        .capture_keyframe(parity_tick)
        .expect("capture slice-hd2d keyframe");
    mcp_world
        .restore_keyframe(&parity_kf)
        .expect("restore slice-hd2d keyframe");
    let parity_scene_ctx = RenderSceneContext {
        camera_spec: session.scene_camera(),
        environment: session.scene_environment(),
        world_profile: session.world_profile(),
        physics_plane: session.physics_plane(),
        entity_assets: session.entity_assets(),
        geometry: session.scene_geometry(),
        catalog: session.asset_catalog(),
        ui_tree: None,
        scale_factor: 1.0,
        nav_world: None,
        nav_runtime: None,
    };
    let mut parity_extractor = PresentationExtractor::new();
    let parity_toggles = DebugToggles::default();
    let _ = bridge
        .render_world_to_target(
            &dev,
            &mcp_world,
            &parity_scene_ctx,
            &mut parity_extractor,
            parity_tick,
            1.0,
            &parity_toggles,
            slice_target.texture(),
            slice_target.view(),
            320,
            180,
            slice_format,
        )
        .expect("SceneRenderBridge slice-hd2d parity render");
    let bridge_parity_rgba = slice_target
        .readback_rgba8(&dev)
        .expect("readback SceneRenderBridge slice-hd2d parity RGBA8");
    let bridge_parity_digest = blake3_rgba8_digest(&bridge_parity_rgba);

    let mcp_camera = build_and_validate_render_camera_for_world(
        &mcp_world,
        session.scene_camera(),
        None,
        [320, 180],
        session.world_profile(),
    )
    .expect("build_and_validate_render_camera_for_world (slice-hd2d)");
    let mcp_req = ScreenshotRequestData {
        tick: parity_tick,
        scene: session.scene_dir().to_owned(),
        world: mcp_world,
        scene_snapshot: RecordedSceneSnapshot {
            camera: session.scene_camera().clone(),
            environment: session.scene_environment().clone(),
            world_profile: WorldProfileConfig::hd_2d(session.physics_plane()),
            entity_assets: session.entity_assets().clone(),
            ui_document: None,
        },
        geometry: session.scene_geometry().clone(),
        catalog: Arc::new(session.asset_catalog().clone()),
        camera: mcp_camera,
        width: 320,
        height: 180,
        overlays: BTreeSet::new(),
        debug_view: DebugView::Final,
        format: ScreenshotFormat::Png,
        temporal_prefix: Vec::new(),
        upscaler_mode: TemporalUpscalerMode::Passthrough,
        nav_world: None,
        bot_path: Vec::new(),
    };
    let mut screenshot_engine = OffscreenScreenshotEngine::new_with_preference(
        320,
        180,
        AdapterPreference::SoftwareFallback,
    )
    .expect("OffscreenScreenshotEngine (slice-hd2d)");
    let mcp_capture = screenshot_engine
        .capture_screenshot(&mcp_req)
        .expect("OffscreenScreenshotEngine slice-hd2d capture");
    let decoder = png::Decoder::new(mcp_capture.encoded_bytes.as_slice());
    let mut reader = decoder.read_info().expect("slice-hd2d parity png info");
    let mut mcp_rgba = vec![0_u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut mcp_rgba)
        .expect("slice-hd2d parity png frame");
    mcp_rgba.truncate(info.buffer_size());
    let mcp_parity_digest = blake3_rgba8_digest(&mcp_rgba);
    assert_eq!(
        bridge_parity_digest, mcp_parity_digest,
        "SceneRenderBridge and OffscreenScreenshotEngine must produce bit-identical RGBA8 BLAKE3 digests on examples/slice-hd2d"
    );

    // Disable RC2D on SceneRenderBridge and render the exact same frame to prove propagated RC2D
    // GI produces a real, measurable brightness increase across `examples/slice-hd2d`!
    bridge
        .set_radiance_cascades_2d_config(RadianceCascades2DConfig {
            mode: RadianceCascades2DMode::Disabled,
            ..RadianceCascades2DConfig::default()
        })
        .expect("disable RC2D on SceneRenderBridge");
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    let (slice_off_counters, _som_off) = session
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
        .expect("render examples/slice-hd2d (RC2D disabled)");
    assert_zero_validation_errors(
        &dev,
        "AC-3 examples/slice-hd2d vertical slice (RC2D disabled)",
    );
    assert_eq!(
        slice_off_counters.executed_passes, 11,
        "disabling RC2D on examples/slice-hd2d must omit the 3 RC2D passes (14 - 3 = 11), got {}",
        slice_off_counters.executed_passes
    );
    let slice_off_rgba = slice_target
        .readback_rgba8(&dev)
        .expect("readback slice-hd2d (RC2D disabled)");
    let changed_pixels = slice_on_rgba
        .chunks_exact(4)
        .zip(slice_off_rgba.chunks_exact(4))
        .filter(|(a, b)| a[0] != b[0] || a[1] != b[1] || a[2] != b[2])
        .count();
    let mean_luma_on = mean_luma_region(&slice_on_rgba, 320, 180, 0, 320, 0, 180);
    let mean_luma_off = mean_luma_region(&slice_off_rgba, 320, 180, 0, 320, 0, 180);
    assert!(
        changed_pixels > 100 && mean_luma_on > mean_luma_off + 0.5,
        "RC2D must produce a real, measurable GI brightness increase on examples/slice-hd2d (changed_pixels={changed_pixels}, mean_luma_on={mean_luma_on:.3}, mean_luma_off={mean_luma_off:.3})"
    );

    // Also verify full combined Hd2D pass graph directly on `ForwardPlusPipeline` with RC2D +
    // SDSM + Tilt-Shift DoF + Bloom + AgX enabled.
    pipeline
        .set_sdsm_config(SdsmConfig::default())
        .expect("enable SDSM");
    pipeline
        .set_post_process_config(PostProcessConfig::default())
        .expect("enable AgX + Bloom + AutoHd2D DoF");
    pipeline
        .set_radiance_cascades_2d_config(RadianceCascades2DConfig::default())
        .expect("enable Auto2D RC2D");

    let mut full_hd2d = hd2d_frame.clone();
    full_hd2d.directional_light = Some(DirectionalLight {
        direction: Vec3::new(-0.3, -0.8, -0.4).normalize().to_array(),
        color: [1.0, 1.0, 1.0],
        intensity: 2.0,
        cast_shadows: true,
        shadow_map_size: 256,
        cascade_count: Some(4),
        ..DirectionalLight::default()
    });
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &full_hd2d, &target)
        .expect("render combined Hd2D RC2D+SDSM+DoF+Bloom+AgX");
    assert_zero_validation_errors(&dev, "AC-3 combined Hd2D RC2D+SDSM+DoF+Bloom+AgX");

    let full_exec = pipeline.last_executed_pass_names();
    for expected in [
        PASS_DEPTH_PREPASS,
        PASS_SDSM_DEPTH_REDUCE,
        PASS_SDSM_BUILD_CASCADES,
        PASS_CSM_SHADOW,
        PASS_RC2D_SCENE_MAP,
        PASS_RC2D_JFA_DISTANCE,
        PASS_RC2D_CASCADE_MERGE,
        PASS_FORWARD_PLUS,
        PASS_TILT_SHIFT_DOF_COC,
        PASS_TILT_SHIFT_DOF_BOKEH,
        PASS_BLOOM_DOWNSAMPLE,
        PASS_BLOOM_UPSAMPLE,
        PASS_TONEMAP_RESOLVE,
    ] {
        assert!(
            full_exec.iter().any(|n| n == expected),
            "expected {expected} in combined Hd2D pass list, got {full_exec:?}"
        );
    }
    let idx_of = |name: &str| {
        full_exec
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("missing pass {name} in {full_exec:?}"))
    };
    assert!(idx_of(PASS_RC2D_SCENE_MAP) < idx_of(PASS_RC2D_JFA_DISTANCE));
    assert!(idx_of(PASS_RC2D_JFA_DISTANCE) < idx_of(PASS_RC2D_CASCADE_MERGE));
    assert!(idx_of(PASS_RC2D_CASCADE_MERGE) < idx_of(PASS_FORWARD_PLUS));

    // 3. Inactive short-circuit & ABI preservation:
    // (a) Zero-emitter Pure2D (`Auto2D`): zero PASS_RC2D_*, exact culled_passes == 2,
    //     and exact 0-delta 256-value IEC 61966-2-1 sRGB round-trip.
    let ramp_w = 256_u32;
    let ramp_h = 16_u32;
    let ramp_target = OffscreenTarget::new(&dev, ramp_w, ramp_h, format).expect("ramp target");
    let mut ramp_rgba = vec![0_u8; (ramp_w * ramp_h * 4) as usize];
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
            "ac3_pure2d_ramp",
            ramp_w,
            ramp_h,
            &ramp_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload ramp");
    let ramp_cam = make_ortho_camera(ramp_h as f32, 1.0, true);
    let mut pure2d_zero_emit = base_frame(
        ramp_w,
        ramp_h,
        WorldProfile::Pure2D,
        RenderProfile::IndieStandard,
        ramp_cam,
    );
    pure2d_zero_emit.directional_light = Some(DirectionalLight {
        cast_shadows: true,
        ..DirectionalLight::default()
    });
    pure2d_zero_emit.sprite_cards = vec![SpriteCardInstance {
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
    let pure2d_counters = pipeline
        .render_offscreen(&dev, &registry, &pure2d_zero_emit, &ramp_target)
        .expect("render zero-emitter Pure2D");
    assert_zero_validation_errors(&dev, "AC-3 zero-emitter Pure2D short-circuit");
    assert_eq!(
        pure2d_counters.culled_passes, 2,
        "zero-emitter Pure2D must preserve exact culled_passes == 2"
    );
    assert_eq!(pipeline.last_culled_pass_names().len(), 2);
    assert!(
        pipeline
            .last_culled_pass_names()
            .iter()
            .any(|p| p == PASS_CSM_SHADOW)
    );
    assert!(
        pipeline
            .last_culled_pass_names()
            .iter()
            .any(|p| p == PASS_CLUSTER_LIGHT_CULL)
    );
    for forbidden in [
        PASS_RC2D_SCENE_MAP,
        PASS_RC2D_JFA_DISTANCE,
        PASS_RC2D_CASCADE_MERGE,
    ] {
        assert!(
            !pipeline
                .last_executed_pass_names()
                .iter()
                .any(|p| p == forbidden)
        );
        assert!(
            !pipeline
                .last_culled_pass_names()
                .iter()
                .any(|p| p == forbidden)
        );
    }
    let ramp_out = ramp_target
        .readback_rgba8(&dev)
        .expect("readback Pure2D ramp");
    for x in 0..ramp_w {
        let px = rgba_pixel(&ramp_out, ramp_w, x, ramp_h / 2);
        let expected = x as u8;
        assert_eq!(
            [px[0], px[1], px[2]],
            [expected, expected, expected],
            "zero-emitter Pure2D must preserve exact 0-delta sRGB value {expected} at x={x}"
        );
    }

    // (b) `Full3D` (`Auto2D`) and all non-`Final` `DebugView`s strictly omit RC2D passes.
    for (label, profile, debug_view) in [
        ("Full3D-Final", WorldProfile::Full3D, DebugView::Final),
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
        let mut f = full_hd2d.clone();
        f.profile = profile;
        f.debug_view = debug_view;
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
        pipeline
            .render_offscreen(&dev, &registry, &f, &target)
            .unwrap_or_else(|e| panic!("render {label}: {e}"));
        assert_zero_validation_errors(&dev, &format!("AC-3 bypass {label}"));
        let exec = pipeline.last_executed_pass_names();
        for forbidden in [
            PASS_RC2D_SCENE_MAP,
            PASS_RC2D_JFA_DISTANCE,
            PASS_RC2D_CASCADE_MERGE,
        ] {
            assert!(
                !exec.iter().any(|n| n == forbidden),
                "{label} must short-circuit {forbidden}, got {exec:?}"
            );
        }
    }

    // (c) `RadianceCascades2DMode::Disabled` releases cached targets immediately and omits RC2D.
    pipeline
        .set_radiance_cascades_2d_config(RadianceCascades2DConfig {
            mode: RadianceCascades2DMode::Disabled,
            ..RadianceCascades2DConfig::default()
        })
        .expect("disable RC2D");
    assert!(
        pipeline.radiance_cascades_2d_pass().targets().is_none(),
        "Disabled mode must release cached RC2D targets immediately"
    );
    pipeline
        .render_offscreen(&dev, &registry, &full_hd2d, &target)
        .expect("render with RC2D disabled");
    assert!(pipeline.radiance_cascades_2d_pass().targets().is_none());
    for forbidden in [
        PASS_RC2D_SCENE_MAP,
        PASS_RC2D_JFA_DISTANCE,
        PASS_RC2D_CASCADE_MERGE,
    ] {
        assert!(
            !pipeline
                .last_executed_pass_names()
                .iter()
                .any(|n| n == forbidden)
        );
    }

    // (d) Custom `ForwardMesh` `@group(0..=2)` shader coexists cleanly in the SAME frame with
    //     active `@group(3)` RC2D on built-in passes!
    pipeline
        .set_radiance_cascades_2d_config(RadianceCascades2DConfig {
            mode: RadianceCascades2DMode::Auto2D,
            gi_intensity: 2.0,
            ..RadianceCascades2DConfig::default()
        })
        .expect("re-enable RC2D");
    disable_post_for_gi_measurement(&mut pipeline);

    let custom_wgsl = solid_color_forward_wgsl([0.05, 0.92, 0.25]);
    let custom_hash: String = blake3_rgba8_digest(custom_wgsl.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let custom_artifact = CompiledShaderArtifact {
        path: "shaders/ac3_custom_green.slang".to_owned(),
        content_hash: custom_hash,
        profile: ShaderPipelineProfile::ForwardMesh,
        spirv: Vec::new(),
        wgsl: custom_wgsl,
        reflection: minimal_forward_mesh_reflection(),
    };
    let (custom_shader_handle, _gen) = pipeline
        .stage_and_hot_reload_custom_shader(&dev, &mut registry, &custom_artifact)
        .expect("stage custom ForwardMesh shader");
    let custom_mat = registry
        .register_material(RenderMaterial {
            custom_shader: Some(custom_shader_handle),
            cast_shadows: false,
            ..RenderMaterial::default()
        })
        .expect("register custom material");

    let mut coexist_frame = base_frame(w, h, WorldProfile::Hd2D, RenderProfile::IndieStandard, cam);
    coexist_frame.entities = vec![
        make_entity(
            1,
            quad,
            floor_mat,
            [0.0, 0.0, -2.0],
            [16.0, 9.0, 1.0],
            false,
        ),
        make_entity(
            2,
            quad,
            emitter_mat,
            [-3.5, 0.0, 0.0],
            [1.2, 1.8, 1.0],
            true,
        ),
        make_entity(3, quad, custom_mat, [3.2, 0.0, 0.2], [2.0, 2.0, 1.0], false),
    ];

    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);
    pipeline
        .render_offscreen(&dev, &registry, &coexist_frame, &target)
        .expect("render custom @group(0..=2) shader alongside active @group(3) RC2D");
    assert_zero_validation_errors(
        &dev,
        "AC-3 custom ForwardMesh @group(0..=2) alongside active RC2D @group(3)",
    );
    assert!(
        pipeline
            .last_executed_pass_names()
            .iter()
            .any(|n| n == PASS_RC2D_CASCADE_MERGE)
    );
    let coexist_rgba = target.readback_rgba8(&dev).expect("readback coexist frame");
    // Custom green quad on right side (x ~ 185, y ~ 72).
    let custom_px = rgba_pixel(&coexist_rgba, w, 185, 72);
    assert!(
        custom_px[1] > custom_px[0] + 60 && custom_px[1] > custom_px[2] + 40,
        "custom @group(0..=2) shader must render bright green alongside active RC2D, got {custom_px:?}"
    );
    // Built-in diffuse floor near emitter (x ~ 108, y ~ 72) must receive warm RC2D GI.
    let gi_floor_luma = mean_luma_region(&coexist_rgba, w, h, 96, 120, 62, 82);
    assert!(
        gi_floor_luma > 40.0,
        "built-in floor must still receive RC2D GI alongside custom shader, got luma={gi_floor_luma:.2}"
    );
}

#[test]
fn ac4_1080p_profile_dispatch_vram_and_timestamp_budget() {
    let _guard = LAVAPIPE_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(dev) = acquire_bench_device() else {
        return;
    };

    let raw_device = dev.device();
    let raw_queue = dev.queue();
    let info = dev.adapter_info();
    let is_software = info.device_type == wgpu::DeviceType::Cpu;
    let has_timestamps = raw_device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY);
    let require_gpu_bench = require_gpu_bench_enabled();

    let layouts = SharedPipelineLayouts::new(raw_device).expect("SharedPipelineLayouts");
    let mut registry = GpuResourceRegistry::new(raw_device, raw_queue);
    let quad = registry
        .upload_mesh(
            raw_device,
            raw_queue,
            "ac4_1080p_quad",
            &make_unit_quad_mesh(),
        )
        .expect("upload quad");
    let emitter_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            emissive_color: [12.0, 7.0, 2.0],
            cast_shadows: true,
            ..RenderMaterial::default()
        })
        .expect("emitter mat");
    let wall_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.2, 0.2, 0.2, 1.0],
            cast_shadows: true,
            ..RenderMaterial::default()
        })
        .expect("wall mat");

    let size_1080p = [1920_u32, 1080];
    let cam = make_ortho_camera(9.0, 120.0, false);
    let cam_mats = cam
        .compute_camera_matrices(size_1080p, WorldProfile::Hd2D)
        .expect("camera matrices 1080p");

    for (profile, expected_active, expected_atlas, expected_cascades, expected_steps, vram_cap) in [
        (
            RenderProfile::WebLite,
            [480_u32, 270],
            [480_u32, 288],
            RC2D_WEB_LITE_CASCADES,
            RC2D_WEB_LITE_RAY_STEPS,
            8 * 1024 * 1024_u64,
        ),
        (
            RenderProfile::IndieStandard,
            [960_u32, 540],
            [960_u32, 576],
            RC2D_INDIE_STANDARD_CASCADES,
            RC2D_INDIE_STANDARD_RAY_STEPS,
            24 * 1024 * 1024_u64,
        ),
    ] {
        let mut frame = base_frame(
            size_1080p[0],
            size_1080p[1],
            WorldProfile::Hd2D,
            profile,
            cam,
        );
        frame.entities = vec![
            make_entity(
                1,
                quad,
                emitter_mat,
                [-4.0, 0.0, 0.0],
                [1.0, 2.0, 1.0],
                true,
            ),
            make_entity(2, quad, wall_mat, [0.0, 0.0, 0.0], [0.4, 3.0, 1.0], true),
        ];

        let params = RadianceCascades2DConfig::default().effective_params(profile);
        assert_eq!(params.cascade_count, expected_cascades);
        assert_eq!(params.ray_step_limit, expected_steps);

        let mut pass = RadianceCascades2DPass::new(raw_device, raw_queue, &layouts);
        let prepare_params = Rc2dPrepareParams {
            frame: &frame,
            camera_matrices: &cam_mats,
            render_size: size_1080p,
            params,
            registry: &registry,
            layouts: &layouts,
        };

        raw_device.push_error_scope(wgpu::ErrorFilter::Validation);
        let prepared = pass
            .prepare_frame(raw_device, raw_queue, &prepare_params)
            .expect("prepare 1080p RC2D");
        assert_eq!(prepared.dims().active_size, expected_active);
        assert_eq!(prepared.dims().atlas_size, expected_atlas);
        assert_eq!(pass.target_allocation_count(), 1);
        assert_eq!(
            prepared.dims().atlas_size[0].div_ceil(RC2D_WORKGROUP_SIZE),
            expected_atlas[0] / RC2D_WORKGROUP_SIZE
        );
        assert_eq!(
            prepared.dims().atlas_size[1].div_ceil(RC2D_WORKGROUP_SIZE),
            expected_atlas[1] / RC2D_WORKGROUP_SIZE
        );

        if has_timestamps {
            let qs = raw_device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("ac4-1080p-timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 6,
            });
            let resolve_buf = raw_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ac4-1080p-ts-resolve"),
                size: 48,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = raw_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ac4-1080p-ts-staging"),
                size: 48,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let compute_ts_writes = [
                wgpu::ComputePassTimestampWrites {
                    query_set: &qs,
                    beginning_of_pass_write_index: Some(2),
                    end_of_pass_write_index: Some(3),
                },
                wgpu::ComputePassTimestampWrites {
                    query_set: &qs,
                    beginning_of_pass_write_index: Some(4),
                    end_of_pass_write_index: Some(5),
                },
            ];

            // 1 warm-up dispatch (discarded) followed by 3 measured dispatches; take median
            // `total_ms` across Scene Map + JFA + Cascades.
            const WARMUP_ITERS: usize = 1;
            const MEASURED_ITERS: usize = 3;
            let mut total_samples_ms = Vec::with_capacity(MEASURED_ITERS);
            for iter in 0..(WARMUP_ITERS + MEASURED_ITERS) {
                let iter_prepared = pass
                    .prepare_frame(raw_device, raw_queue, &prepare_params)
                    .expect("prepare steady-state 1080p RC2D");
                let mut encoder =
                    raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ac4-1080p-rc2d-encoder"),
                    });
                let mut counters = FrameCounters::default();
                let scene_map_ts = wgpu::RenderPassTimestampWrites {
                    query_set: &qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                };
                pass.encode_all_passes_with_timestamps(
                    &mut encoder,
                    &registry,
                    &iter_prepared,
                    Some(scene_map_ts),
                    Some(&compute_ts_writes),
                    Some(&mut counters),
                )
                .expect("encode 1080p RC2D with timestamps");
                encoder.resolve_query_set(&qs, 0..6, &resolve_buf, 0);
                encoder.copy_buffer_to_buffer(&resolve_buf, 0, &staging_buf, 0, 48);
                raw_queue.submit(core::iter::once(encoder.finish()));

                let ts = readback_timestamps_6(&dev, &staging_buf);
                if iter >= WARMUP_ITERS {
                    let period_ns = f64::from(raw_queue.get_timestamp_period());
                    let scene_ms = (ts[1].saturating_sub(ts[0]) as f64) * period_ns * 1e-6;
                    let jfa_ms = (ts[3].saturating_sub(ts[2]) as f64) * period_ns * 1e-6;
                    let cas_ms = (ts[5].saturating_sub(ts[4]) as f64) * period_ns * 1e-6;
                    total_samples_ms.push(scene_ms + jfa_ms + cas_ms);
                }
            }
            total_samples_ms.sort_by(f64::total_cmp);
            let total_ms = total_samples_ms[total_samples_ms.len() / 2];
            if !is_software || require_gpu_bench {
                assert!(
                    total_ms <= 1.0,
                    "1080p {profile:?} RC2D median total time (Scene Map + JFA + Cascades) {total_ms:.4} ms exceeded 1.0 ms hardware budget (samples={total_samples_ms:?})"
                );
            }
        } else {
            assert!(
                !require_gpu_bench,
                "TETHYS_REQUIRE_GPU_BENCH=1 requires TIMESTAMP_QUERY"
            );
            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ac4-1080p-rc2d-encoder"),
            });
            let mut counters = FrameCounters::default();
            pass.encode_all_passes_with_timestamps(
                &mut encoder,
                &registry,
                &prepared,
                None,
                None,
                Some(&mut counters),
            )
            .expect("encode 1080p RC2D");
            raw_queue.submit(core::iter::once(encoder.finish()));
            raw_device
                .poll(wgpu::PollType::Wait)
                .expect("poll wait 1080p RC2D");
        }

        // Second steady-state prepare confirms zero reallocation churn.
        let _ = pass
            .prepare_frame(raw_device, raw_queue, &prepare_params)
            .expect("second prepare 1080p RC2D");
        assert_eq!(pass.target_allocation_count(), 1);
        assert_zero_validation_errors(&dev, &format!("AC-4 1080p {profile:?}"));

        let cached_vram = pass.targets().expect("targets").estimated_vram_bytes();
        assert!(
            cached_vram > 0 && cached_vram <= vram_cap,
            "{profile:?} 1080p cached RC2D VRAM ({cached_vram} B) must be > 0 and <= {vram_cap} B"
        );
    }

    // Verify ForwardPlusPipeline::render_offscreen remains strictly non-blocking and accounts
    // for RC2D persistent VRAM accurately without double-counting!
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (w, h) = (160_u32, 90_u32);
    let mut pipeline = ForwardPlusPipeline::new(&dev, format).expect("init pipeline");
    let target = OffscreenTarget::new(&dev, w, h, format).expect("target");
    let mut frame = base_frame(w, h, WorldProfile::Hd2D, RenderProfile::IndieStandard, cam);
    frame.entities = vec![make_entity(
        1,
        quad,
        emitter_mat,
        [-2.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        true,
    )];

    let counters_active = pipeline
        .render_offscreen(&dev, &registry, &frame, &target)
        .expect("render active RC2D via ForwardPlusPipeline");
    assert_eq!(
        counters_active.cluster_light_overflows, None,
        "ForwardPlusPipeline::render_offscreen must remain strictly non-blocking"
    );

    // Static source guard: production RC2D code (`rc2d.rs` before `#[cfg(test)]`) and the body of
    // `ForwardPlusPipeline::render_to_target_with_overlays` (`unified.rs`) must never introduce
    // blocking GPU readbacks (`map_async` or `.poll(`).
    let root = repo_root();
    let rc2d_src = std::fs::read_to_string(root.join("crates/tethys-render/src/pipeline/rc2d.rs"))
        .expect("read crates/tethys-render/src/pipeline/rc2d.rs");
    let (rc2d_prod, _rc2d_tests) = rc2d_src
        .split_once("#[cfg(test)]")
        .expect("rc2d.rs should contain #[cfg(test)]");
    assert!(
        !rc2d_prod.contains("map_async") && !rc2d_prod.contains(".poll("),
        "production crates/tethys-render/src/pipeline/rc2d.rs must never call map_async or .poll("
    );

    let unified_src =
        std::fs::read_to_string(root.join("crates/tethys-render/src/pipeline/unified.rs"))
            .expect("read crates/tethys-render/src/pipeline/unified.rs");
    let render_fn_start = unified_src
        .find("pub fn render_to_target_with_overlays(")
        .expect("find ForwardPlusPipeline::render_to_target_with_overlays in unified.rs");
    let render_fn_tail = &unified_src[render_fn_start..];
    let render_fn_end = render_fn_tail
        .find("pub async fn read_cluster_overflow_count_async(")
        .expect("find end of render_to_target_with_overlays in unified.rs");
    let render_fn_body = &render_fn_tail[..render_fn_end];
    assert!(
        !render_fn_body.contains("map_async") && !render_fn_body.contains(".poll("),
        "ForwardPlusPipeline::render_to_target_with_overlays must never call map_async or .poll("
    );

    let rc2d_targets_vram = pipeline
        .radiance_cascades_2d_pass()
        .targets()
        .expect("active RC2D targets")
        .estimated_vram_bytes();
    let final_output_vram = estimate_texture_bytes(w, h, 1, 1, 1, format);
    let expected_persistent = pipeline
        .persistent_vram_bytes()
        .saturating_add(registry.estimated_vram_bytes())
        .saturating_add(final_output_vram);
    assert_eq!(
        counters_active.persistent_vram_bytes, expected_persistent,
        "counters.persistent_vram_bytes ({}) must match pipeline + registry + external output ({expected_persistent}) with zero double-counting of RC2D targets ({rc2d_targets_vram})",
        counters_active.persistent_vram_bytes
    );

    // Also render an inactive frame (`WorldProfile::Full3D`) on the same pipeline while its cached
    // RC2D targets remain allocated, proving zero double-counting or under-counting on inactive
    // frames with resident cached targets.
    let mut inactive_frame = frame.clone();
    inactive_frame.profile = WorldProfile::Full3D;
    inactive_frame.tick = 2;
    let counters_inactive = pipeline
        .render_offscreen(&dev, &registry, &inactive_frame, &target)
        .expect("render inactive Full3D frame with cached RC2D targets resident");
    assert_eq!(
        counters_inactive.cluster_light_overflows, None,
        "inactive ForwardPlusPipeline::render_offscreen must remain strictly non-blocking"
    );
    assert!(
        pipeline.radiance_cascades_2d_pass().targets().is_some(),
        "cached RC2D targets must remain resident across an inactive Full3D frame"
    );
    let expected_inactive_persistent = pipeline
        .persistent_vram_bytes()
        .saturating_add(registry.estimated_vram_bytes())
        .saturating_add(final_output_vram);
    assert_eq!(
        counters_inactive.persistent_vram_bytes, expected_inactive_persistent,
        "inactive-frame counters.persistent_vram_bytes ({}) must match pipeline + registry + external output ({expected_inactive_persistent}) while cached RC2D targets ({rc2d_targets_vram}) remain resident",
        counters_inactive.persistent_vram_bytes
    );
}

#[test]
fn ac5_all_18_slang_core_shaders_parity_and_standalone_runtime_isolation() {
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
        let temp_dir = TempDirGuard::new("ac5_slang_18");
        for stem in &stems {
            let slang_path = slang_dir.join(format!("{stem}.slang"));
            let checked_in_wgsl_path = generated_dir.join(format!("{stem}.wgsl"));
            let canonical_rel = format!("crates/tethys-render/shaders/slang/{stem}.slang");

            let slang_src = std::fs::read_to_string(&slang_path)
                .unwrap_or_else(|e| panic!("read {}: {e}", slang_path.display()));
            let scan_diags = scan_slang_core_portability(&canonical_rel, &slang_src);
            assert!(
                scan_diags.is_empty(),
                "Slang-Core portability pre-scan failed for {canonical_rel}: {scan_diags:?}"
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

    // Verify `standalone-runtime` dependency isolation for `tethys-render`.
    let output = Command::new("cargo")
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
        output.status.success(),
        "cargo tree failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let tree = String::from_utf8_lossy(&output.stdout);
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
}
