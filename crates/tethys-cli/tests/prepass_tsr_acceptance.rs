//! End-to-End Multi-Frame Offscreen Lavapipe & Live `Slang-Core` Acceptance Suite for Issue #18
//! (`T-18`: Prepass, Pixel-Art AA & TSR Maison 100 % MIT, Revision 2).
//!
//! Proves ALL acceptance criteria (AC-1..AC-6) against real offscreen Lavapipe GPU execution and
//! real Khronos `slangc` (`TETHYS_REQUIRE_LAVAPIPE=1`, `TETHYS_REQUIRE_SLANG=1`):
//! - **AC-1**: HD-2D animated flipbook sprite in front of 3D scenery under `MitTsr` (`0.7x` & `1.0x`)
//!   with zero ghosting on frame transitions (`reactive_mask == 255` on transition tick, `0` on
//!   `SameTickSubStep` and steady frames) and sub-pixel stability + zero atlas neighbor bleeding
//!   with resolution-aware `pixel_art_aa_uv`.
//! - **AC-2**: `WorldProfile::Pure2D` zero-jitter and true zero-cost bypass (`PASS_PREPASS`,
//!   `PASS_TSR_RESOLVE`, `PASS_TSR_SHARPEN` absent; bit-for-bit identical RGBA8 output to
//!   `TemporalUpscalerMode::Passthrough`).
//! - **AC-3**: Entity despawn + immediate generational ID slot reuse under active `MitTsr` produces
//!   `prev_world_transform == world_transform`, `reactive_weight == 1.0`, static `(128, 128, 0)`
//!   motion vectors (zero velocity streaks), `reactive_mask == 255`, and zero ghosting.
//! - **AC-4a**: Multi-frame camera rotation over uncovered skybox (`valid == 0.0`) yields `(0, 0, 0)`
//!   sky motion vectors and clean, finite, smear-free skybox under `MitTsr`.
//! - **AC-4b**: 8-frame Halton(2, 3) NDC-to-UV X & Y jitter cancellation at `render_scale = 0.7`
//!   (`< 0.25 px` edge centroid shift after warmup) and strictly sharper mipmapped 3D detail with
//!   negative mip LOD bias (`log2(0.7)`) than an un-biased `0.7x` bilinear upscale.
//! - **AC-5**: Real `tethys-mcp` `SessionPool` (`critic.play` -> `argus.screenshot`) proving
//!   `motion_vectors` (`tick == 0` static vs `tick > 0` moving), `reactive_mask` (flipbook
//!   transitions `255` AND transparent VFX `255`), byte-identical `image_blake3` warmup
//!   reproducibility for `MitTsr` `0.7x`, active `"overdraw"` heatmap rendering, and
//!   `InvalidParams` rejection for unknown debug views.
//! - **AC-6**: Live `Slang-Core` -> WGSL byte-parity + SPIR-V compilation for all 5 canonical T-18
//!   shaders and `standalone-runtime` `cargo tree` audit for `tethys-render` & `tethys-player`.

#![deny(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use serde_json::{Value, json};
use tethys_assets::{
    AssetKind, AssetManifest, AtlasSpriteEntry, CookQuality, CookedAtlas, CookedFlipbook,
    CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex, FlipbookFrame,
    FlipbookTag as AssetFlipbookTag, SpriteManifest, SpriteTagManifest, TextureColorSpace,
    TextureFilter,
};
use tethys_core::Handle;
use tethys_core::math::{Mat4, Quat, Vec3};
use tethys_mcp::{DispatchOutcome, SessionPool, SharedProjectBase, dispatch_json_rpc_value};
use tethys_render::{
    AdapterPreference, AlphaMode, BillboardMode, CameraProjectionMode, DebugView, DirectionalLight,
    ForwardPlusPipeline, GpuResourceRegistry, LibSlangCliBackend, MaterialTag, MeshTag,
    OffscreenTarget, PASS_PREPASS, PASS_TSR_RESOLVE, PASS_TSR_SHARPEN, PresentationAuxInputs,
    PresentationExtractor, RenderCamera, RenderDevice, RenderDeviceConfig, RenderEnvironment,
    RenderMaterial, RenderProfile, SPIRV_MAGIC, SpriteCardInstance, TemporalUpscaler as _,
    TemporalUpscalerMode, TextureTag, TsrConfig, blake3_rgba8_digest, camera_jitter_for_profile,
    normalize_shader_line_endings, scan_slang_core_portability, validate_spirv_webgpu_core,
    validate_wgsl_webgpu_core,
};
use tethys_sim::{
    GlobalTransform3D, PhysicsPlane, SimWorld, Transform3D, WorldProfile, WorldProfileConfig,
};

/// Process-local lock serializing Lavapipe GPU tests so Mesa/Lavapipe driver teardown never races
/// across parallel `cargo test` threads.
static LAVAPIPE_MUTEX: Mutex<()> = Mutex::new(());
static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_prepass_tsr_acceptance_{prefix}_{}_{seq}",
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

fn write_file_atomic(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent dirs");
    }
    std::fs::write(path, bytes).expect("write temp file");
}

fn perspective_camera(position: [f32; 3], target: [f32; 3], fov_y_deg: f32) -> RenderCamera {
    RenderCamera {
        position,
        target,
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: fov_y_deg.to_radians(),
        },
    }
    .canonicalized()
}

fn translation_global(pos: [f32; 3]) -> GlobalTransform3D {
    GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::from_array(pos)))
}

/// Builds a front-facing unit quad centered at origin in the XY plane (`[-half_w, +half_w] x
/// [-half_h, +half_h]`), normal `+Z`, with tiled UV range `[0, uv_repeat]`.
fn make_quad_mesh(half_w: f32, half_h: f32, uv_repeat: f32) -> CookedMesh {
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
    let indices = vec![0, 1, 2, 0, 2, 3];
    CookedMesh {
        lods: vec![CookedMeshLod {
            level: 0,
            vertices,
            indices,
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

/// Builds a 32x16 2-frame packed RGBA8 sprite atlas with high-contrast multi-texel patterns:
/// - Frame 0 (`x in 0..16`, `u in [0.0, 0.5]`):
///   - Left half (`x in 0..8`): deep dark red `[90, 15, 15, 255]`
///   - Right half (`x in 8..16`, directly bordering `u = 0.5` seam): bright red `[245, 20, 20, 255]`
/// - Frame 1 (`x in 16..32`, `u in [0.5, 1.0]`):
///   - Left seam columns (`x in 16..20`, all `y`, directly bordering red frame 0 at `u = 0.5`):
///     bright cyan `[20, 235, 245, 255]`
///   - Middle-left columns (`x in 20..24`): dark teal `[15, 55, 65, 255]` on top (`y < 8`) and
///     bright cyan `[20, 235, 245, 255]` on bottom (`y >= 8`), creating sharp internal vertical
///     AND horizontal high-contrast texel boundaries inside the sprite interior
///   - Right half (`x in 24..32`, all `y`): dark teal `[15, 55, 65, 255]`
fn make_red_cyan_flipbook_atlas_rgba8() -> (u32, u32, Vec<u8>) {
    let w = 32u32;
    let h = 16u32;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let px = if x < 8 {
                [90, 15, 15, 255]
            } else if x < 16 {
                [245, 20, 20, 255]
            } else if x < 20 || (x < 24 && y >= 8) {
                [20, 235, 245, 255]
            } else {
                [15, 55, 65, 255]
            };
            rgba[idx..idx + 4].copy_from_slice(&px);
        }
    }
    (w, h, rgba)
}

fn rgba_pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn luma_u8(px: [u8; 4]) -> f64 {
    0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2])
}

/// Computes the vertical (Y) and horizontal (X) centroid of bright pixels (`luma > threshold`)
/// within the given inclusive-exclusive rectangle `[x0..x1, y0..y1]`.
fn bright_region_centroid(
    rgba: &[u8],
    width: u32,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    luma_threshold: f64,
) -> (f64, f64) {
    let mut sum_w = 0.0_f64;
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for y in y0..y1 {
        for x in x0..x1 {
            let l = luma_u8(rgba_pixel(rgba, width, x, y));
            if l > luma_threshold {
                let w = l - luma_threshold;
                sum_w += w;
                sum_x += (f64::from(x) + 0.5) * w;
                sum_y += (f64::from(y) + 0.5) * w;
            }
        }
    }
    assert!(
        sum_w > 1e-3,
        "expected non-empty bright region in [{x0}..{x1}, {y0}..{y1}]"
    );
    (sum_x / sum_w, sum_y / sum_w)
}

/// Computes mean neighbor luma gradient energy (horizontal + vertical) inside `[x0..x1, y0..y1]`.
fn spatial_luma_gradient_energy(
    rgba: &[u8],
    width: u32,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
) -> f64 {
    let mut total = 0.0_f64;
    let mut count = 0u64;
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

/// CPU bilinear upscale of an RGBA8 image from `(src_w, src_h)` to `(dst_w, dst_h)`.
fn bilinear_upscale_rgba8(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (dst_w * dst_h * 4) as usize];
    for dy in 0..dst_h {
        let v = ((dy as f32 + 0.5) / (dst_h as f32)) * (src_h as f32) - 0.5;
        let y0 = v.floor().clamp(0.0, (src_h - 1) as f32) as u32;
        let y1 = (y0 + 1).min(src_h - 1);
        let ty = (v - (y0 as f32)).clamp(0.0, 1.0);
        for dx in 0..dst_w {
            let u = ((dx as f32 + 0.5) / (dst_w as f32)) * (src_w as f32) - 0.5;
            let x0 = u.floor().clamp(0.0, (src_w - 1) as f32) as u32;
            let x1 = (x0 + 1).min(src_w - 1);
            let tx = (u - (x0 as f32)).clamp(0.0, 1.0);

            let p00 = rgba_pixel(src, src_w, x0, y0);
            let p10 = rgba_pixel(src, src_w, x1, y0);
            let p01 = rgba_pixel(src, src_w, x0, y1);
            let p11 = rgba_pixel(src, src_w, x1, y1);

            let dst_idx = ((dy * dst_w + dx) * 4) as usize;
            for c in 0..4 {
                let top = f32::from(p00[c]) * (1.0 - tx) + f32::from(p10[c]) * tx;
                let bot = f32::from(p01[c]) * (1.0 - tx) + f32::from(p11[c]) * tx;
                let val = top * (1.0 - ty) + bot * ty;
                out[dst_idx + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn rpc_call_raw(pool: &Arc<SessionPool>, req_id: u64, tool_name: &str, arguments: Value) -> Value {
    let payload = json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": arguments,
        }
    });
    let outcome = dispatch_json_rpc_value(pool, None, payload);
    let DispatchOutcome::Response(resp) = outcome else {
        panic!("expected JSON-RPC Response for tool '{tool_name}'");
    };
    resp
}

fn rpc_call_ok(
    pool: &Arc<SessionPool>,
    req_id: u64,
    tool_name: &str,
    arguments: Value,
) -> (Value, Vec<Value>) {
    let resp = rpc_call_raw(pool, req_id, tool_name, arguments);
    assert!(
        resp.get("error").is_none(),
        "unexpected JSON-RPC error for '{tool_name}': {resp}"
    );
    let result = resp
        .get("result")
        .unwrap_or_else(|| panic!("missing result for '{tool_name}': {resp}"));
    assert_eq!(
        result.get("isError").and_then(Value::as_bool),
        Some(false),
        "tool '{tool_name}' returned isError=true: {result}"
    );
    let structured = result
        .get("structuredContent")
        .cloned()
        .unwrap_or_else(|| panic!("missing structuredContent for '{tool_name}': {result}"));
    let content = result
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    (structured, content)
}

fn decode_png_rgba8(png_bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut decoder = png::Decoder::new(Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = decoder.read_info().expect("read PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    buf.truncate(info.buffer_size());
    (info.width, info.height, buf)
}

fn extract_screenshot_rgba8(content: &[Value]) -> (u32, u32, Vec<u8>) {
    let img_item = content
        .iter()
        .find(|item| item.get("type").and_then(Value::as_str) == Some("image"))
        .expect("screenshot response must include an image attachment");
    let b64 = img_item
        .get("data")
        .and_then(Value::as_str)
        .expect("image attachment must carry base64 data");
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("decode screenshot base64 PNG");
    decode_png_rgba8(&png_bytes)
}

// =============================================================================
// AC-1: HD-2D Animated Flipbook Zero Ghosting & Sub-Pixel Stability
// =============================================================================

#[test]
fn ac1_hd2d_animated_flipbook_zero_ghosting_and_subpixel_stability() {
    let _gpu_guard = LAVAPIPE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = acquire_offscreen_device() else {
        return;
    };

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (width, height) = (128u32, 128u32);
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

    let (atlas_w, atlas_h, atlas_rgba) = make_red_cyan_flipbook_atlas_rgba8();
    let atlas_tex: Handle<TextureTag> = registry
        .upload_rgba8_texture(
            device.device(),
            device.queue(),
            "hd2d_flipbook_atlas",
            atlas_w,
            atlas_h,
            &atlas_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Linear,
        )
        .expect("upload flipbook atlas");
    let backdrop_mesh: Handle<MeshTag> = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "backdrop_quad",
            &make_quad_mesh(4.0, 4.0, 1.0),
        )
        .expect("upload backdrop quad");
    let backdrop_mat: Handle<MaterialTag> = registry
        .register_material(RenderMaterial {
            albedo_color: [0.35, 0.35, 0.40, 1.0],
            metallic: 0.0,
            roughness: 0.8,
            ..RenderMaterial::default()
        })
        .expect("register backdrop material");

    let camera = perspective_camera([0.0, 0.0, 4.0], [0.0, 0.0, 0.0], 45.0);
    let dir_light = DirectionalLight {
        direction: [0.0, -0.3, -0.95],
        color: [1.0, 1.0, 1.0],
        intensity: 1.5,
        cast_shadows: false,
        ..DirectionalLight::default()
    };

    for render_scale in [0.7_f32, 1.0_f32] {
        let mut sim = SimWorld::builder()
            .seed(18)
            .profile(WorldProfileConfig::hd_2d(PhysicsPlane::XY))
            .build()
            .expect("build HD-2D SimWorld");
        let backdrop_entity = sim
            .world_mut()
            .spawn_named("backdrop")
            .expect("spawn backdrop");
        sim.world_mut()
            .insert(
                backdrop_entity,
                Transform3D {
                    pos: [0.0, 0.0, -1.0],
                    ..Transform3D::IDENTITY
                },
            )
            .expect("insert backdrop Transform3D");
        let sprite_entity = sim
            .world_mut()
            .spawn_named("hero_flipbook")
            .expect("spawn hero_flipbook");
        sim.world_mut()
            .insert(
                sprite_entity,
                Transform3D {
                    pos: [0.0, 0.0, 0.0],
                    ..Transform3D::IDENTITY
                },
            )
            .expect("insert sprite Transform3D");

        let mut extractor_final = PresentationExtractor::new();
        let mut extractor_reactive = PresentationExtractor::new();
        let mut pipeline_final = ForwardPlusPipeline::new(&device, format).expect("final pipeline");
        let mut pipeline_reactive =
            ForwardPlusPipeline::new(&device, format).expect("reactive pipeline");
        let tsr_mode = TemporalUpscalerMode::MitTsr(TsrConfig {
            render_scale,
            sharpening: 0.0,
            ..TsrConfig::default()
        });
        pipeline_final
            .set_temporal_upscaler_mode(tsr_mode)
            .expect("enable MitTsr");
        pipeline_reactive
            .set_temporal_upscaler_mode(tsr_mode)
            .expect("enable MitTsr on reactive pipeline");
        let target_final =
            OffscreenTarget::new(&device, width, height, format).expect("final target");
        let target_reactive =
            OffscreenTarget::new(&device, width, height, format).expect("reactive target");

        let build_aux = |uv_rect: [f32; 4], debug_view: DebugView| -> PresentationAuxInputs {
            let mut aux = PresentationAuxInputs {
                camera,
                environment: RenderEnvironment {
                    ambient_color: [1.0, 1.0, 1.0],
                    ambient_intensity: 0.4,
                    clear_color: [0.08, 0.08, 0.12, 1.0],
                },
                directional_light: Some(dir_light),
                render_profile: RenderProfile::IndieStandard,
                debug_view,
                ..PresentationAuxInputs::default()
            };
            aux.mesh_handles.insert(backdrop_entity, backdrop_mesh);
            aux.material_handles.insert(backdrop_entity, backdrop_mat);
            aux.sprite_cards.push(SpriteCardInstance {
                sort_id: 10,
                entity_id: Some(sprite_entity),
                world_transform: translation_global([0.0, 0.0, 0.0]),
                size: [1.5, 1.5],
                pivot: [0.5, 0.5],
                uv_rect,
                albedo_texture: atlas_tex,
                alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                billboard: BillboardMode::None,
                lit: false,
                pixel_art_aa: true,
                ..SpriteCardInstance::default()
            });
            aux
        };

        let uv_frame_0 = [0.0, 0.0, 0.5, 1.0];
        let uv_frame_1 = [0.5, 0.0, 1.0, 1.0];

        // 1. Warm up 3 steady ticks on frame 0 (bright red) so TSR history is strongly red.
        for _ in 0..3 {
            sim.step().expect("step warmup");
            let frame_f = extractor_final
                .extract_with_aux(&sim, 1.0, &build_aux(uv_frame_0, DebugView::Final))
                .expect("extract final warmup");
            pipeline_final
                .render_offscreen(&device, &registry, &frame_f, &target_final)
                .expect("render final warmup");
            let frame_r = extractor_reactive
                .extract_with_aux(&sim, 1.0, &build_aux(uv_frame_0, DebugView::ReactiveMask))
                .expect("extract reactive warmup");
            pipeline_reactive
                .render_offscreen(&device, &registry, &frame_r, &target_reactive)
                .expect("render reactive warmup");
        }

        // Confirm frame 0 warmed up to its patterned red halves (bright red right, deep red left).
        let rgba_before = target_final
            .readback_rgba8(&device)
            .expect("readback before transition");
        let right_before = rgba_pixel(&rgba_before, width, 72, height / 2);
        let left_before = rgba_pixel(&rgba_before, width, 54, height / 2);
        assert!(
            right_before[0] > 180
                && right_before[0] > right_before[1].saturating_add(100)
                && right_before[0] > right_before[2].saturating_add(100),
            "render_scale={render_scale}: expected bright red frame 0 right half before transition, got {right_before:?}"
        );
        assert!(
            left_before[0] > 60
                && left_before[0] < right_before[0].saturating_sub(40)
                && left_before[0] > left_before[1].saturating_add(30),
            "render_scale={render_scale}: expected contrasting deep red frame 0 left half before transition, got {left_before:?}"
        );

        // 2. Transition tick: flipbook switches from frame 0 (red) -> frame 1 (cyan)!
        sim.step().expect("step transition");
        let frame_trans_final = extractor_final
            .extract_with_aux(&sim, 1.0, &build_aux(uv_frame_1, DebugView::Final))
            .expect("extract transition final");
        assert!(
            frame_trans_final.sprite_cards[0].flipbook_changed_this_frame,
            "render_scale={render_scale}: transition frame must set flipbook_changed_this_frame=true"
        );
        assert!(
            (frame_trans_final.sprite_cards[0].reactive_weight - 1.0).abs() < 1e-6,
            "render_scale={render_scale}: transition frame must stamp reactive_weight=1.0"
        );
        pipeline_final
            .render_offscreen(&device, &registry, &frame_trans_final, &target_final)
            .expect("render transition final");
        let rgba_trans = target_final
            .readback_rgba8(&device)
            .expect("readback transition final");

        let frame_trans_reactive = extractor_reactive
            .extract_with_aux(&sim, 1.0, &build_aux(uv_frame_1, DebugView::ReactiveMask))
            .expect("extract transition reactive");
        pipeline_reactive
            .render_offscreen(&device, &registry, &frame_trans_reactive, &target_reactive)
            .expect("render transition reactive");
        let rgba_trans_reactive = target_reactive
            .readback_rgba8(&device)
            .expect("readback transition reactive");

        // Verify reactive mask == 255 across the sprite interior and ZERO red ghost pixels even
        // right across the high-contrast internal cyan/dark-teal boundary (where 3x3 YCoCg
        // variance is wide and reactive-mask rejection is genuinely required).
        for y in 50..78 {
            for x in 50..78 {
                let r_px = rgba_pixel(&rgba_trans_reactive, width, x, y);
                assert_eq!(
                    r_px[0], 255,
                    "render_scale={render_scale}: expected reactive_mask==255 at sprite interior ({x},{y}), got {r_px:?}"
                );
                let c_px = rgba_pixel(&rgba_trans, width, x, y);
                assert!(
                    c_px[0] < 110 && c_px[1] >= c_px[0] && c_px[2] >= c_px[0],
                    "render_scale={render_scale}: ZERO red ghost pixels allowed on transition frame at ({x},{y}), got {c_px:?}"
                );
            }
        }
        // Confirm both patterned halves of frame 1 (bright cyan + dark teal) rendered cleanly on
        // the transition frame.
        let trans_cyan = rgba_pixel(&rgba_trans, width, 52, 72);
        assert!(
            trans_cyan[0] < 110
                && trans_cyan[1] > 160
                && trans_cyan[2] > 160
                && trans_cyan[1] > trans_cyan[0] + 75,
            "render_scale={render_scale}: expected bright cyan region on transition frame, got {trans_cyan:?}"
        );
        let trans_teal = rgba_pixel(&rgba_trans, width, 72, 56);
        assert!(
            trans_teal[0] < 60 && trans_teal[1] < 120 && trans_teal[2] < 130,
            "render_scale={render_scale}: expected dark teal region on transition frame, got {trans_teal:?}"
        );

        // Dynamically detect the leftmost covered sprite column (`x_left`, where `u = 0.5` borders
        // frame 0's bright red texels) from the exact reactive-mask footprint.
        let mut seam_columns: Vec<(u32, u32)> = Vec::new();
        for y in 48..80 {
            if let Some(x_left) =
                (20..64).find(|&x| rgba_pixel(&rgba_trans_reactive, width, x, y)[0] == 255)
            {
                seam_columns.push((y, x_left));
            }
        }
        assert!(
            seam_columns.len() >= 28,
            "render_scale={render_scale}: expected >= 28 covered sprite rows in y=48..80, found {}",
            seam_columns.len()
        );
        let min_x_left = seam_columns.iter().map(|&(_, x)| x).min().unwrap();
        assert!(
            (32..=40).contains(&min_x_left),
            "render_scale={render_scale}: expected leftmost covered sprite column near 35..37, got {min_x_left}"
        );

        // 3. SameTickSubStep (same sim tick, alpha=0.5) MUST clear reactive mask to 0!
        let frame_substep_reactive = extractor_reactive
            .extract_with_aux(&sim, 0.5, &build_aux(uv_frame_1, DebugView::ReactiveMask))
            .expect("extract SameTickSubStep reactive");
        assert!(
            !frame_substep_reactive.sprite_cards[0].flipbook_changed_this_frame,
            "render_scale={render_scale}: SameTickSubStep must clear flipbook_changed_this_frame"
        );
        assert_eq!(
            frame_substep_reactive.sprite_cards[0].reactive_weight, 0.0,
            "render_scale={render_scale}: SameTickSubStep must clear reactive_weight to 0.0"
        );
        pipeline_reactive
            .render_offscreen(
                &device,
                &registry,
                &frame_substep_reactive,
                &target_reactive,
            )
            .expect("render SameTickSubStep reactive");
        let rgba_substep_reactive = target_reactive
            .readback_rgba8(&device)
            .expect("readback SameTickSubStep reactive");
        for y in 50..78 {
            for x in 50..78 {
                let r_px = rgba_pixel(&rgba_substep_reactive, width, x, y);
                assert_eq!(
                    r_px[0], 0,
                    "render_scale={render_scale}: expected reactive_mask==0 on SameTickSubStep at ({x},{y}), got {r_px:?}"
                );
            }
        }

        // 4. Multi-frame Halton jitter on steady frame 1: reactive_mask == 0, zero atlas neighbor
        //    red bleed right on the `u = 0.5` seam, and sub-pixel internal texel boundary
        //    stability (< 0.25 px centroid shift).
        let mut steady_internal_centroids = Vec::new();
        for steady_idx in 0..6 {
            sim.step().expect("step steady");
            let frame_s_final = extractor_final
                .extract_with_aux(&sim, 1.0, &build_aux(uv_frame_1, DebugView::Final))
                .expect("extract steady final");
            assert!(!frame_s_final.sprite_cards[0].flipbook_changed_this_frame);
            assert_eq!(frame_s_final.sprite_cards[0].reactive_weight, 0.0);
            pipeline_final
                .render_offscreen(&device, &registry, &frame_s_final, &target_final)
                .expect("render steady final");
            let rgba_s = target_final
                .readback_rgba8(&device)
                .expect("readback steady final");

            if steady_idx == 0 {
                let frame_s_reactive = extractor_reactive
                    .extract_with_aux(&sim, 1.0, &build_aux(uv_frame_1, DebugView::ReactiveMask))
                    .expect("extract steady reactive");
                pipeline_reactive
                    .render_offscreen(&device, &registry, &frame_s_reactive, &target_reactive)
                    .expect("render steady reactive");
                let rgba_sr = target_reactive
                    .readback_rgba8(&device)
                    .expect("readback steady reactive");
                let center_r = rgba_pixel(&rgba_sr, width, width / 2, height / 2);
                assert_eq!(
                    center_r[0], 0,
                    "render_scale={render_scale}: expected reactive_mask==0 on steady frame, got {center_r:?}"
                );
            }

            // Assert zero atlas neighbor bleeding right on the dynamically detected `u = 0.5`
            // leftmost covered sprite seam (`x_seam = x_left + 1`, ~1px inside the silhouette so
            // Halton sub-pixel jitter never mixes the grey backdrop, yet still strictly inside the
            // half-texel `0.5 / 32` seam zone where frame 0's bright red texels border frame 1's
            // cyan texels): disabling half-texel `uv_rect` clamping in `pixel_art_aa_uv` causes
            // immediate red contamination on these seam pixels!
            for &(y, x_left) in &seam_columns {
                let x_seam = x_left + 1;
                let seam_px = rgba_pixel(&rgba_s, width, x_seam, y);
                assert!(
                    seam_px[0] < 110
                        && seam_px[1] > 150
                        && seam_px[2] > 150
                        && seam_px[1] > seam_px[0] + 70,
                    "render_scale={render_scale}: atlas-edge red bleed at leftmost u=0.5 seam ({x_seam},{y}) on steady frame {steady_idx}: {seam_px:?}"
                );
            }

            // Also scan the full sprite footprint for any red-dominant atlas neighbor bleed.
            for y in 32..96 {
                for x in 32..96 {
                    let px = rgba_pixel(&rgba_s, width, x, y);
                    assert!(
                        !(px[0] > px[1].saturating_add(40) && px[0] > px[2].saturating_add(40)),
                        "render_scale={render_scale}: detected red atlas neighbor bleed at ({x},{y}) on steady frame {steady_idx}: {px:?}"
                    );
                }
            }

            // Track the sub-pixel centroid of the internal cyan/dark-teal texel boundary strictly
            // inside the sprite interior [46..82, 46..82] (excluding outer silhouette edges).
            steady_internal_centroids.push(bright_region_centroid(
                &rgba_s, width, 46, 82, 46, 82, 120.0,
            ));
        }

        // Compare consecutive internal-boundary centroids across settled steady frames (2..6).
        for win in steady_internal_centroids[2..].windows(2) {
            let dx = (win[1].0 - win[0].0).abs();
            let dy = (win[1].1 - win[0].1).abs();
            assert!(
                dx < 0.25 && dy < 0.25,
                "render_scale={render_scale}: pixel_art_aa internal texel boundary shimmer exceeded 0.25 px (dx={dx:.4}, dy={dy:.4})"
            );
        }
    }
}

// =============================================================================
// AC-2: Pure2D Zero-Jitter & Zero-Cost Bypass
// =============================================================================

#[test]
fn ac2_pure2d_zero_jitter_and_zero_cost_bypass() {
    let _gpu_guard = LAVAPIPE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = acquire_offscreen_device() else {
        return;
    };

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (width, height) = (96u32, 96u32);
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());
    let (atlas_w, atlas_h, atlas_rgba) = make_red_cyan_flipbook_atlas_rgba8();
    let atlas_tex = registry
        .upload_rgba8_texture(
            device.device(),
            device.queue(),
            "pure2d_atlas",
            atlas_w,
            atlas_h,
            &atlas_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload pure2d atlas");

    let mut sim = SimWorld::builder()
        .seed(2)
        .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
        .build()
        .expect("build Pure2D SimWorld");
    let sprite_ent = sim.world_mut().spawn_named("p2d_sprite").expect("spawn");
    sim.world_mut()
        .insert(sprite_ent, Transform3D::IDENTITY)
        .expect("insert Transform3D");

    let mut extractor_tsr = PresentationExtractor::new();
    let mut extractor_pass = PresentationExtractor::new();
    let mut pipeline_tsr = ForwardPlusPipeline::new(&device, format).expect("tsr pipeline");
    let mut pipeline_pass = ForwardPlusPipeline::new(&device, format).expect("pass pipeline");

    let tsr_cfg = TsrConfig {
        render_scale: 0.7,
        ..TsrConfig::default()
    };
    pipeline_tsr
        .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(tsr_cfg))
        .expect("configure MitTsr on Pure2D pipeline");
    pipeline_pass
        .set_temporal_upscaler_mode(TemporalUpscalerMode::Passthrough)
        .expect("configure Passthrough");

    let target_tsr = OffscreenTarget::new(&device, width, height, format).expect("target_tsr");
    let target_pass = OffscreenTarget::new(&device, width, height, format).expect("target_pass");

    let camera = RenderCamera::orthographic_2d([0.0, 0.0], 5.0, 2.0, 32.0, 0.1, 100.0, true);

    for step_idx in 0..4u64 {
        sim.step().expect("step Pure2D");
        let x_pos = (step_idx as f32) * 0.15 - 0.2;
        let aux = PresentationAuxInputs {
            camera,
            environment: RenderEnvironment {
                clear_color: [0.1, 0.12, 0.16, 1.0],
                ..RenderEnvironment::default()
            },
            sprite_cards: vec![SpriteCardInstance {
                sort_id: 1,
                entity_id: Some(sprite_ent),
                world_transform: translation_global([x_pos, 0.0, 0.0]),
                size: [1.0, 1.0],
                pivot: [0.5, 0.5],
                uv_rect: [0.0, 0.0, 0.5, 1.0],
                albedo_texture: atlas_tex,
                alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                pixel_perfect: true,
                lit: false,
                pixel_art_aa: true,
                ..SpriteCardInstance::default()
            }],
            ..PresentationAuxInputs::default()
        };

        let frame_tsr = extractor_tsr
            .extract_with_aux(&sim, 1.0, &aux)
            .expect("extract Pure2D tsr");
        let frame_pass = extractor_pass
            .extract_with_aux(&sim, 1.0, &aux)
            .expect("extract Pure2D pass");

        // Verify Pure2D hard-forces exact [0.0, 0.0] jitter and native display_size.
        let phases = tsr_cfg.jitter_phase_count([width, height], [width, height]);
        assert_eq!(
            camera_jitter_for_profile(WorldProfile::Pure2D, frame_tsr.temporal_frame_index, phases),
            [0.0, 0.0]
        );
        assert_eq!(
            pipeline_tsr
                .mit_tsr_upscaler()
                .jitter_for_frame(WorldProfile::Pure2D, frame_tsr.temporal_frame_index),
            [0.0, 0.0]
        );
        assert_eq!(
            pipeline_tsr
                .mit_tsr_upscaler()
                .render_size_for_display([width, height], WorldProfile::Pure2D),
            [width, height]
        );

        pipeline_tsr
            .render_offscreen(&device, &registry, &frame_tsr, &target_tsr)
            .expect("render Pure2D with MitTsr configured");
        pipeline_pass
            .render_offscreen(&device, &registry, &frame_pass, &target_pass)
            .expect("render Pure2D with Passthrough");

        let executed = pipeline_tsr.last_executed_pass_names();
        for forbidden_pass in [PASS_PREPASS, PASS_TSR_RESOLVE, PASS_TSR_SHARPEN] {
            assert!(
                !executed.iter().any(|p| p == forbidden_pass),
                "Pure2D must bypass '{forbidden_pass}', but executed passes were: {executed:?}"
            );
        }

        let rgba_tsr = target_tsr.readback_rgba8(&device).expect("readback tsr");
        let rgba_pass = target_pass.readback_rgba8(&device).expect("readback pass");
        assert_eq!(
            rgba_tsr, rgba_pass,
            "Pure2D RGBA8 output with MitTsr configured must be bit-for-bit identical to Passthrough on frame {step_idx}"
        );
        assert_eq!(
            blake3_rgba8_digest(&rgba_tsr),
            blake3_rgba8_digest(&rgba_pass)
        );
    }
}

// =============================================================================
// AC-3: Entity Despawn & Immediate ID Reuse -> Zero Velocity Streaks & Reactive 255
// =============================================================================

#[test]
fn ac3_entity_despawn_and_immediate_id_reuse_zero_velocity_streaks_and_reactive_255() {
    let _gpu_guard = LAVAPIPE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = acquire_offscreen_device() else {
        return;
    };

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (width, height) = (128u32, 128u32);
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

    let quad_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "entity_quad",
            &make_quad_mesh(0.55, 0.55, 1.0),
        )
        .expect("upload entity quad");
    let mat_red = registry
        .register_material(RenderMaterial {
            albedo_color: [0.95, 0.08, 0.08, 1.0],
            emissive_color: [0.95, 0.08, 0.08],
            roughness: 1.0,
            ..RenderMaterial::default()
        })
        .expect("register red mat");
    let mat_green = registry
        .register_material(RenderMaterial {
            albedo_color: [0.0, 0.85, 0.0, 1.0],
            emissive_color: [0.0, 0.85, 0.0],
            roughness: 1.0,
            ..RenderMaterial::default()
        })
        .expect("register green mat");

    let mut sim = SimWorld::builder()
        .seed(3)
        .profile(WorldProfileConfig::full_3d())
        .build()
        .expect("build Full3D SimWorld");
    let entity_a = sim.world_mut().spawn_named("entity_a").expect("spawn A");
    sim.world_mut()
        .insert(
            entity_a,
            Transform3D {
                pos: [-1.1, 0.0, 0.0],
                ..Transform3D::IDENTITY
            },
        )
        .expect("insert A Transform3D");

    let camera = perspective_camera([0.0, 0.0, 5.0], [0.0, 0.0, 0.0], 45.0);
    let env = RenderEnvironment {
        ambient_color: [1.0, 1.0, 1.0],
        ambient_intensity: 0.2,
        clear_color: [0.05, 0.05, 0.10, 1.0],
    };

    let mut extractor_final = PresentationExtractor::new();
    let mut extractor_mv = PresentationExtractor::new();
    let mut extractor_reactive = PresentationExtractor::new();

    let mut pipeline_final = ForwardPlusPipeline::new(&device, format).expect("final pipeline");
    let mut pipeline_mv = ForwardPlusPipeline::new(&device, format).expect("mv pipeline");
    let mut pipeline_reactive =
        ForwardPlusPipeline::new(&device, format).expect("reactive pipeline");
    let tsr_mode = TemporalUpscalerMode::MitTsr(TsrConfig {
        render_scale: 1.0,
        sharpening: 0.0,
        ..TsrConfig::default()
    });
    pipeline_final
        .set_temporal_upscaler_mode(tsr_mode)
        .expect("enable MitTsr");
    pipeline_mv
        .set_temporal_upscaler_mode(tsr_mode)
        .expect("enable MitTsr");
    pipeline_reactive
        .set_temporal_upscaler_mode(tsr_mode)
        .expect("enable MitTsr");

    let target_final = OffscreenTarget::new(&device, width, height, format).expect("final target");
    let target_mv = OffscreenTarget::new(&device, width, height, format).expect("mv target");
    let target_reactive =
        OffscreenTarget::new(&device, width, height, format).expect("reactive target");

    let make_aux = |ent: tethys_ecs::EntityId,
                    mat: Handle<MaterialTag>,
                    debug_view: DebugView|
     -> PresentationAuxInputs {
        let mut aux = PresentationAuxInputs {
            camera,
            environment: env,
            debug_view,
            ..PresentationAuxInputs::default()
        };
        aux.mesh_handles.insert(ent, quad_mesh);
        aux.material_handles.insert(ent, mat);
        aux
    };

    // Tick 0: Entity A at x = -1.1
    sim.step().expect("step 0");
    for (ext, pipe, tgt, view) in [
        (
            &mut extractor_final,
            &mut pipeline_final,
            &target_final,
            DebugView::Final,
        ),
        (
            &mut extractor_mv,
            &mut pipeline_mv,
            &target_mv,
            DebugView::MotionVectors,
        ),
        (
            &mut extractor_reactive,
            &mut pipeline_reactive,
            &target_reactive,
            DebugView::ReactiveMask,
        ),
    ] {
        let frame = ext
            .extract_with_aux(&sim, 1.0, &make_aux(entity_a, mat_red, view))
            .expect("extract tick 0");
        pipe.render_offscreen(&device, &registry, &frame, tgt)
            .expect("render tick 0");
    }

    // Tick 1: Entity A moves to x = -0.3
    sim.world_mut()
        .get_mut::<Transform3D>(entity_a)
        .expect("get_mut A")
        .expect("A Transform3D")
        .pos = [-0.3, 0.0, 0.0];
    sim.step().expect("step 1");
    for (ext, pipe, tgt, view) in [
        (
            &mut extractor_final,
            &mut pipeline_final,
            &target_final,
            DebugView::Final,
        ),
        (
            &mut extractor_mv,
            &mut pipeline_mv,
            &target_mv,
            DebugView::MotionVectors,
        ),
        (
            &mut extractor_reactive,
            &mut pipeline_reactive,
            &target_reactive,
            DebugView::ReactiveMask,
        ),
    ] {
        let frame = ext
            .extract_with_aux(&sim, 1.0, &make_aux(entity_a, mat_red, view))
            .expect("extract tick 1");
        pipe.render_offscreen(&device, &registry, &frame, tgt)
            .expect("render tick 1");
    }

    // Tick 2: Despawn Entity A and IMMEDIATELY spawn Entity B (reusing the same ECS index slot
    // with incremented generation!) at a distant position x = +0.9.
    sim.world_mut().despawn(entity_a).expect("despawn A");
    let entity_b = sim.world_mut().spawn_named("entity_b").expect("spawn B");
    assert_eq!(
        entity_b.index, entity_a.index,
        "expected ECS to reuse Entity A's index slot immediately"
    );
    assert!(
        entity_b.generation > entity_a.generation,
        "expected Entity B to have incremented generation over Entity A"
    );
    sim.world_mut()
        .insert(
            entity_b,
            Transform3D {
                pos: [0.9, 0.0, 0.0],
                ..Transform3D::IDENTITY
            },
        )
        .expect("insert B Transform3D");
    sim.step().expect("step 2");

    let frame_b_final = extractor_final
        .extract_with_aux(&sim, 1.0, &make_aux(entity_b, mat_green, DebugView::Final))
        .expect("extract tick 2 final");
    let extracted_b = frame_b_final
        .entities
        .iter()
        .find(|e| e.entity == entity_b)
        .expect("Entity B present in extracted entities");
    assert_eq!(
        extracted_b.prev_world_transform, extracted_b.world_transform,
        "recycled/newly-spawned Entity B must have prev_world_transform == world_transform"
    );
    assert!(
        (extracted_b.reactive_weight - 1.0).abs() < 1e-6,
        "recycled/newly-spawned Entity B must have reactive_weight == 1.0, got {}",
        extracted_b.reactive_weight
    );

    pipeline_final
        .render_offscreen(&device, &registry, &frame_b_final, &target_final)
        .expect("render tick 2 final");
    let rgba_b_final = target_final
        .readback_rgba8(&device)
        .expect("readback tick 2 final");

    let frame_b_mv = extractor_mv
        .extract_with_aux(
            &sim,
            1.0,
            &make_aux(entity_b, mat_green, DebugView::MotionVectors),
        )
        .expect("extract tick 2 mv");
    pipeline_mv
        .render_offscreen(&device, &registry, &frame_b_mv, &target_mv)
        .expect("render tick 2 mv");
    let rgba_b_mv = target_mv
        .readback_rgba8(&device)
        .expect("readback tick 2 mv");

    let frame_b_reactive = extractor_reactive
        .extract_with_aux(
            &sim,
            1.0,
            &make_aux(entity_b, mat_green, DebugView::ReactiveMask),
        )
        .expect("extract tick 2 reactive");
    pipeline_reactive
        .render_offscreen(&device, &registry, &frame_b_reactive, &target_reactive)
        .expect("render tick 2 reactive");
    let rgba_b_reactive = target_reactive
        .readback_rgba8(&device)
        .expect("readback tick 2 reactive");

    // Find all pixels covered by Entity B (where reactive_mask > 0 or mv != sky).
    let mut b_pixel_count = 0usize;
    let mut b_green_interior = 0usize;
    for y in 0..height {
        for x in 0..width {
            let mv = rgba_pixel(&rgba_b_mv, width, x, y);
            let is_sky = mv[0] == 0 && mv[1] == 0 && mv[2] == 0;
            if !is_sky {
                b_pixel_count += 1;
                // Motion vector MUST be static (127..=128, 127..=128, 0) — ZERO velocity spike!
                assert!(
                    (127..=128).contains(&mv[0]) && (127..=128).contains(&mv[1]) && mv[2] == 0,
                    "Entity B pixel ({x},{y}) emitted non-zero velocity spike: mv={mv:?}"
                );
                // Reactive mask MUST be 255!
                let react = rgba_pixel(&rgba_b_reactive, width, x, y);
                assert_eq!(
                    react[0], 255,
                    "Entity B pixel ({x},{y}) must have reactive_mask==255, got {react:?}"
                );
                // Final color MUST be clean green Entity B with zero red ghosting!
                let col = rgba_pixel(&rgba_b_final, width, x, y);
                assert!(
                    col[1] > col[0].saturating_add(100),
                    "Entity B pixel ({x},{y}) is not clean green (possible ghosting): {col:?}"
                );
                if col[1] > 160 && col[1] > col[0].saturating_add(100) {
                    b_green_interior += 1;
                }
            }
        }
    }
    assert!(
        b_pixel_count >= 100 && b_green_interior >= 80,
        "expected clearly visible Entity B (covered={b_pixel_count}, green_interior={b_green_interior})"
    );
}

// =============================================================================
// AC-4a: Skybox Camera Rotation Analytical Velocity & Zero Smearing
// =============================================================================

#[test]
fn ac4a_skybox_camera_rotation_analytical_velocity_zero_smearing() {
    let _gpu_guard = LAVAPIPE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = acquire_offscreen_device() else {
        return;
    };

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (width, height) = (128u32, 128u32);
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

    let fg_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "fg_ref_quad",
            &make_quad_mesh(0.4, 0.4, 1.0),
        )
        .expect("upload fg quad");
    let fg_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.95, 0.45, 0.05, 1.0],
            emissive_color: [0.95, 0.45, 0.05],
            roughness: 1.0,
            ..RenderMaterial::default()
        })
        .expect("register fg mat");

    let mut sim = SimWorld::builder()
        .seed(41)
        .profile(WorldProfileConfig::full_3d())
        .build()
        .expect("build Full3D SimWorld");
    let fg_ent = sim.world_mut().spawn_named("fg_marker").expect("spawn fg");
    sim.world_mut()
        .insert(
            fg_ent,
            Transform3D {
                pos: [0.0, 0.0, -4.0],
                ..Transform3D::IDENTITY
            },
        )
        .expect("insert fg Transform3D");

    let sky_env = RenderEnvironment {
        ambient_color: [1.0, 1.0, 1.0],
        ambient_intensity: 0.2,
        clear_color: [0.12, 0.30, 0.72, 1.0],
    };

    let mut extractor_final = PresentationExtractor::new();
    let mut extractor_mv = PresentationExtractor::new();
    let mut pipeline_final = ForwardPlusPipeline::new(&device, format).expect("final pipeline");
    let mut pipeline_mv = ForwardPlusPipeline::new(&device, format).expect("mv pipeline");
    let tsr_mode = TemporalUpscalerMode::MitTsr(TsrConfig {
        render_scale: 1.0,
        sharpening: 0.0,
        ..TsrConfig::default()
    });
    pipeline_final
        .set_temporal_upscaler_mode(tsr_mode)
        .expect("enable MitTsr");
    pipeline_mv
        .set_temporal_upscaler_mode(tsr_mode)
        .expect("enable MitTsr");

    let target_final = OffscreenTarget::new(&device, width, height, format).expect("final target");
    let target_mv = OffscreenTarget::new(&device, width, height, format).expect("mv target");

    // Expected sky RGB in Rgba8Unorm after ACES + sRGB encode is blue-dominant (B >> R).
    // Smoothly yaw-rotate camera across 8 frames so the foreground orange marker sweeps across the sky!
    let mut last_rgba_final = Vec::new();
    let mut last_rgba_mv = Vec::new();
    let mut baseline_sky_rgb = [0u8; 3];

    for step_idx in 0..8usize {
        sim.step().expect("step sky rotation");
        let yaw = -0.28 + (step_idx as f32) * 0.08; // smooth yaw sweep in radians
        let look_dir = Quat::from_rotation_y(yaw) * Vec3::new(0.0, 0.0, -1.0);
        let cam = perspective_camera([0.0, 0.0, 0.0], look_dir.to_array(), 50.0);

        let mut aux_final = PresentationAuxInputs {
            camera: cam,
            environment: sky_env,
            debug_view: DebugView::Final,
            ..PresentationAuxInputs::default()
        };
        aux_final.mesh_handles.insert(fg_ent, fg_mesh);
        aux_final.material_handles.insert(fg_ent, fg_mat);

        let mut aux_mv = aux_final.clone();
        aux_mv.debug_view = DebugView::MotionVectors;

        let frame_f = extractor_final
            .extract_with_aux(&sim, 1.0, &aux_final)
            .expect("extract final");
        pipeline_final
            .render_offscreen(&device, &registry, &frame_f, &target_final)
            .expect("render final");
        last_rgba_final = target_final
            .readback_rgba8(&device)
            .expect("readback final");

        let frame_m = extractor_mv
            .extract_with_aux(&sim, 1.0, &aux_mv)
            .expect("extract mv");
        pipeline_mv
            .render_offscreen(&device, &registry, &frame_m, &target_mv)
            .expect("render mv");
        last_rgba_mv = target_mv.readback_rgba8(&device).expect("readback mv");

        if step_idx == 0 {
            let corner = rgba_pixel(&last_rgba_final, width, 4, 4);
            baseline_sky_rgb = [corner[0], corner[1], corner[2]];
        }
    }

    // On the final frame:
    // 1. Sky pixels in MotionVectors MUST be exact (0, 0, 0) (`valid == 0.0` encoding).
    // 2. Foreground pixels in MotionVectors MUST have non-zero camera-rotation velocity.
    // 3. Sky pixels in Final (including the path just swept by the orange marker along y=height/2!)
    //    MUST remain clean blue sky matching baseline_sky_rgb with ZERO orange smear/ghost trail!
    let mut sky_count = 0usize;
    let mut moving_fg_count = 0usize;
    let mut swept_sky_checked = 0usize;
    for y in 0..height {
        for x in 0..width {
            let mv = rgba_pixel(&last_rgba_mv, width, x, y);
            let is_sky = mv[0] == 0 && mv[1] == 0 && mv[2] == 0;
            if is_sky {
                sky_count += 1;
                // Check interior sky pixels outside the 3-px Catmull-Rom/3x3 dilation silhouette
                // footprint of the live orange marker (the swept trail spans ~40+ px behind it).
                let is_far_from_fg = (x >= 4 && x + 4 < width && y >= 4 && y + 4 < height)
                    && (-3i32..=3).all(|dy| {
                        (-3i32..=3).all(|dx| {
                            let nb = rgba_pixel(
                                &last_rgba_mv,
                                width,
                                (x as i32 + dx) as u32,
                                (y as i32 + dy) as u32,
                            );
                            nb[0] == 0 && nb[1] == 0 && nb[2] == 0
                        })
                    });
                if is_far_from_fg {
                    let col = rgba_pixel(&last_rgba_final, width, x, y);
                    let dr = (i32::from(col[0]) - i32::from(baseline_sky_rgb[0])).abs();
                    let dg = (i32::from(col[1]) - i32::from(baseline_sky_rgb[1])).abs();
                    let db = (i32::from(col[2]) - i32::from(baseline_sky_rgb[2])).abs();
                    assert!(
                        dr <= 6 && dg <= 6 && db <= 6,
                        "skybox smear/ghost trail detected at ({x},{y}): got {col:?}, expected ~{baseline_sky_rgb:?}"
                    );
                    if (height / 2 - 4..=height / 2 + 4).contains(&y) {
                        swept_sky_checked += 1;
                    }
                }
            } else if !(127..=128).contains(&mv[0]) || !(127..=128).contains(&mv[1]) {
                moving_fg_count += 1;
            }
        }
    }
    assert!(sky_count > 10_000, "expected mostly uncovered skybox");
    assert!(
        moving_fg_count > 30,
        "expected non-zero camera-rotation motion vectors on foreground marker, got {moving_fg_count}"
    );
    assert!(
        swept_sky_checked > 400,
        "expected swept horizontal skyband to be checked for trails, checked {swept_sky_checked}"
    );
}

// =============================================================================
// AC-4b: NDC-to-UV Y & X Jitter Cancellation & Mip Sharpness at 0.7x
// =============================================================================

#[test]
fn ac4b_ndc_to_uv_y_and_x_jitter_cancellation_and_mip_sharpness_at_0_7x() {
    let _gpu_guard = LAVAPIPE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = acquire_offscreen_device() else {
        return;
    };

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (display_w, display_h) = (160u32, 160u32);
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

    // 1. Upload a 256x256 high-contrast checkerboard texture with full mipmap chain via KTX2.
    let tex_dim = 256u32;
    let mut checker_rgba = vec![0u8; (tex_dim * tex_dim * 4) as usize];
    for y in 0..tex_dim {
        for x in 0..tex_dim {
            let idx = ((y * tex_dim + x) * 4) as usize;
            let cell = ((x / 4) + (y / 4)) % 2;
            let v = if cell == 0 { 240u8 } else { 20u8 };
            checker_rgba[idx..idx + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let (checker_ktx2, _) = tethys_assets::ingest::texture::encode_rgba_to_ktx2(
        tex_dim,
        tex_dim,
        &checker_rgba,
        TextureColorSpace::Srgb,
        true, // generate full mipmap chain!
        true, // fast_preview=true -> uncompressed KTX2 (supercompressionScheme=0)
    )
    .expect("encode mipmapped checkerboard ktx2");
    let checker_tex = registry
        .upload_ktx2_texture(
            device.device(),
            device.queue(),
            "mip_checker",
            &checker_ktx2,
            Some(TextureColorSpace::Srgb),
            TextureFilter::Linear,
        )
        .expect("upload mipmapped checkerboard");

    // 2. Scene: a large mipmapped 3D textured quad on the left + a sharp bright white solid square
    //    on the right for measuring X and Y edge centroid jitter cancellation!
    let checker_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "checker_quad",
            &make_quad_mesh(0.9, 0.9, 2.0),
        )
        .expect("upload checker quad");
    let edge_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "edge_quad",
            &make_quad_mesh(0.45, 0.45, 1.0),
        )
        .expect("upload edge quad");

    let checker_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            albedo_texture: checker_tex,
            metallic: 0.0,
            roughness: 0.9,
            ..RenderMaterial::default()
        })
        .expect("register checker mat");
    let white_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.95, 0.95, 0.95, 1.0],
            emissive_color: [0.95, 0.95, 0.95],
            roughness: 1.0,
            ..RenderMaterial::default()
        })
        .expect("register white mat");

    let mut sim = SimWorld::builder()
        .seed(42)
        .profile(WorldProfileConfig::hd_2d(PhysicsPlane::XY))
        .build()
        .expect("build HD-2D SimWorld");
    let checker_ent = sim
        .world_mut()
        .spawn_named("checker_plane")
        .expect("spawn checker");
    sim.world_mut()
        .insert(
            checker_ent,
            Transform3D {
                pos: [-0.85, 0.0, 0.0],
                ..Transform3D::IDENTITY
            },
        )
        .expect("insert checker Transform3D");
    let edge_ent = sim.world_mut().spawn_named("edge_box").expect("spawn edge");
    sim.world_mut()
        .insert(
            edge_ent,
            Transform3D {
                pos: [0.95, 0.0, 0.0],
                ..Transform3D::IDENTITY
            },
        )
        .expect("insert edge Transform3D");

    let camera = perspective_camera([0.0, 0.0, 4.5], [0.0, 0.0, 0.0], 45.0);
    let dir_light = DirectionalLight {
        direction: [0.0, 0.0, -1.0],
        color: [1.0, 1.0, 1.0],
        intensity: 1.6,
        cast_shadows: false,
        ..DirectionalLight::default()
    };
    let mut aux = PresentationAuxInputs {
        camera,
        environment: RenderEnvironment {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.5,
            clear_color: [0.02, 0.02, 0.03, 1.0],
        },
        directional_light: Some(dir_light),
        debug_view: DebugView::Final,
        ..PresentationAuxInputs::default()
    };
    aux.mesh_handles.insert(checker_ent, checker_mesh);
    aux.material_handles.insert(checker_ent, checker_mat);
    aux.mesh_handles.insert(edge_ent, edge_mesh);
    aux.material_handles.insert(edge_ent, white_mat);

    // 3. Run 8-frame Halton(2, 3) sequence at render_scale = 0.7 with sharpening = 0.0.
    let tsr_unsharpened = TsrConfig {
        render_scale: 0.7,
        sharpening: 0.0,
        ..TsrConfig::default()
    };
    let mut extractor_tsr = PresentationExtractor::new();
    let mut pipeline_tsr = ForwardPlusPipeline::new(&device, format).expect("tsr pipeline");
    pipeline_tsr
        .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(tsr_unsharpened))
        .expect("enable 0.7x MitTsr");
    let target_tsr =
        OffscreenTarget::new(&device, display_w, display_h, format).expect("tsr target");

    let mut centroids = Vec::new();
    let mut final_tsr_rgba = Vec::new();
    for _ in 0..8 {
        sim.step().expect("step static scene");
        let frame = extractor_tsr
            .extract_with_aux(&sim, 1.0, &aux)
            .expect("extract static");
        pipeline_tsr
            .render_offscreen(&device, &registry, &frame, &target_tsr)
            .expect("render 0.7x MitTsr");
        let rgba = target_tsr.readback_rgba8(&device).expect("readback tsr");
        // White square sits in the right half of the image [90..155, 45..115].
        centroids.push(bright_region_centroid(
            &rgba, display_w, 90, 155, 45, 115, 80.0,
        ));
        final_tsr_rgba = rgba;
    }

    // Assert post-warmup (frames 4..8) X and Y edge centroid shift < 0.25 px!
    let mut max_dx = 0.0_f64;
    let mut max_dy = 0.0_f64;
    for win in centroids[4..8].windows(2) {
        max_dx = max_dx.max((win[1].0 - win[0].0).abs());
        max_dy = max_dy.max((win[1].1 - win[0].1).abs());
    }
    assert!(
        max_dx < 0.25 && max_dy < 0.25,
        "0.7x MitTsr Halton jitter cancellation failed (max_dx={max_dx:.4} px, max_dy={max_dy:.4} px; centroids={centroids:?})"
    );

    // 4. Compare spatial high-frequency contrast on the mipmapped checkerboard region [14..70, 46..114]
    //    against an un-biased 0.7x Passthrough render bilinearly upscaled to display_size.
    let render_size =
        tsr_unsharpened.render_size_for_display([display_w, display_h], WorldProfile::Hd2D);
    let mut extractor_low = PresentationExtractor::new();
    let mut pipeline_low = ForwardPlusPipeline::new(&device, format).expect("low pipeline");
    pipeline_low
        .set_temporal_upscaler_mode(TemporalUpscalerMode::Passthrough)
        .expect("passthrough");
    let target_low = OffscreenTarget::new(&device, render_size[0], render_size[1], format)
        .expect("low-res target");
    let frame_low = extractor_low
        .extract_with_aux(&sim, 1.0, &aux)
        .expect("extract low-res");
    pipeline_low
        .render_offscreen(&device, &registry, &frame_low, &target_low)
        .expect("render low-res");
    let rgba_low = target_low
        .readback_rgba8(&device)
        .expect("readback low-res");
    let rgba_bilinear = bilinear_upscale_rgba8(
        &rgba_low,
        render_size[0],
        render_size[1],
        display_w,
        display_h,
    );

    let tsr_energy = spatial_luma_gradient_energy(&final_tsr_rgba, display_w, 14, 70, 46, 114);
    let bilinear_energy = spatial_luma_gradient_energy(&rgba_bilinear, display_w, 14, 70, 46, 114);
    assert!(
        tsr_energy > bilinear_energy,
        "0.7x MitTsr with negative mip LOD bias must be strictly sharper than un-biased 0.7x bilinear upscale (tsr_energy={tsr_energy:.3} <= bilinear_energy={bilinear_energy:.3})"
    );

    // 5. Also verify default sharpening (0.25) at 0.7x produces clean, sharp output.
    let mut extractor_sharp = PresentationExtractor::new();
    let mut pipeline_sharp = ForwardPlusPipeline::new(&device, format).expect("sharp pipeline");
    pipeline_sharp
        .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(TsrConfig {
            render_scale: 0.7,
            ..TsrConfig::default()
        }))
        .expect("enable default-sharpened 0.7x MitTsr");
    let target_sharp =
        OffscreenTarget::new(&device, display_w, display_h, format).expect("sharp target");
    let mut sharp_rgba = Vec::new();
    for _ in 0..6 {
        sim.step().expect("step sharp");
        let frame = extractor_sharp
            .extract_with_aux(&sim, 1.0, &aux)
            .expect("extract sharp");
        pipeline_sharp
            .render_offscreen(&device, &registry, &frame, &target_sharp)
            .expect("render default-sharpened MitTsr");
        sharp_rgba = target_sharp
            .readback_rgba8(&device)
            .expect("readback sharp");
    }
    let sharp_energy = spatial_luma_gradient_energy(&sharp_rgba, display_w, 14, 70, 46, 114);
    assert!(
        sharp_energy > bilinear_energy,
        "default-sharpened 0.7x MitTsr must remain sharper than un-biased 0.7x bilinear (sharp_energy={sharp_energy:.3} <= bilinear_energy={bilinear_energy:.3})"
    );
}

// =============================================================================
// AC-5: argus.screenshot Temporal Views & MitTsr Warmup Reproducibility
// =============================================================================

#[test]
fn ac5_argus_screenshot_temporal_views_and_mit_tsr_warmup_reproducibility() {
    let _gpu_guard = LAVAPIPE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(_dev_check) = acquire_offscreen_device() else {
        return;
    };

    let tmp = TempDirGuard::new("ac5_mcp");
    let root = tmp.path();

    // Workspace with:
    // 1. `mover`: moving 3D cuboid (left)
    // 2. `hero_sprite`: 2-frame animated flipbook sprite (right, transitions f0 -> f1 at tick 2)
    // 3. `vfx_trigger`: transparent VFX sensor collider (`flags: 2` = ColliderFlags::SENSOR ->
    //    AlphaMode::Blend `mat_proxy_trigger`, positioned at bottom-center)
    let project_toml = r#"schema_version = 1
name = "ac5_temporal_acceptance"
profile = "Hd2D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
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
    "pos": [0.0, 0.0, 5.0],
    "target": [0.0, 0.0, 0.0],
    "fov_deg": 55.0
  },
  "layers": ["actors"]
}"#;
    let actors_layer = r#"{
  "schema_version": 1,
  "name": "actors",
  "entities": [
    {
      "id": "mover",
      "components": {
        "Transform3D": { "pos": [-1.2, 0.7, 0.0] },
        "RigidBody": {
          "body_type": 0,
          "linear_velocity": [6.0, 0.0, 0.0],
          "gravity_scale": 0.0
        },
        "Collider": {
          "shape_kind": 0,
          "half_extents": [0.5, 0.5, 0.4]
        }
      }
    },
    {
      "id": "hero_sprite",
      "assets": {
        "flipbook": "sprites/hero.aseprite",
        "anim_clip": "idle"
      },
      "components": {
        "Transform3D": { "pos": [1.1, 0.6, 0.1] },
        "FlipbookState": {
          "clip_hash": 0,
          "start_tick": 0,
          "flags": 1
        }
      }
    },
    {
      "id": "vfx_trigger",
      "components": {
        "Transform3D": { "pos": [0.0, -1.0, 0.0] },
        "Collider": {
          "shape_kind": 0,
          "flags": 2,
          "half_extents": [0.7, 0.45, 0.3]
        }
      }
    }
  ]
}"#;

    write_file_atomic(&root.join("project.toml"), project_toml.as_bytes());
    write_file_atomic(&root.join("scenes/arena/scene.json"), scene_json.as_bytes());
    write_file_atomic(
        &root.join("scenes/arena/layers/actors.layer.json"),
        actors_layer.as_bytes(),
    );

    // Cooked 64x32 2-frame sprite atlas + flipbook (2 ticks/frame) + manifest.
    let mut atlas_rgba = vec![0u8; 64 * 32 * 4];
    for y in 0..32usize {
        for x in 0..64usize {
            let idx = (y * 64 + x) * 4;
            if x < 32 {
                atlas_rgba[idx..idx + 4].copy_from_slice(&[240, 30, 30, 255]);
            } else {
                atlas_rgba[idx..idx + 4].copy_from_slice(&[30, 230, 240, 255]);
            }
        }
    }
    let (ktx2_bytes, _) = tethys_assets::ingest::texture::encode_rgba_to_ktx2(
        64,
        32,
        &atlas_rgba,
        TextureColorSpace::Srgb,
        false,
        true,
    )
    .expect("encode hero atlas ktx2");
    let tex_rel = ".tethys/cooked/hero/hero.ktx2";
    write_file_atomic(&root.join(tex_rel), &ktx2_bytes);

    let atlas = CookedAtlas {
        width: 64,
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
                pivot_px: [16.0, 16.0],
                uv_min: [0.0, 0.0],
                uv_max: [0.5, 1.0],
            },
            AtlasSpriteEntry {
                name: "f1".to_owned(),
                x: 32,
                y: 0,
                w: 32,
                h: 32,
                pivot_px: [16.0, 16.0],
                uv_min: [0.5, 0.0],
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
        tags: vec![AssetFlipbookTag {
            name: "idle".to_owned(),
            direction: "forward".to_owned(),
            looping: true,
            frames: vec![
                FlipbookFrame {
                    sprite_index: 0,
                    duration_ms: 33,
                    duration_ticks_60hz: 2,
                },
                FlipbookFrame {
                    sprite_index: 1,
                    duration_ms: 33,
                    duration_ticks_60hz: 2,
                },
            ],
        }],
    };
    let fb_rel = ".tethys/cooked/hero/hero.tflipbook";
    flipbook
        .write_to_file(&root.join(fb_rel))
        .expect("write flipbook");

    let manifest = AssetManifest {
        asset_id: "sprites/hero.aseprite".to_owned(),
        content_hash: "b3_2222222222222222222222222222222222222222222222222222222222222222"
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
            atlas_width: 64,
            atlas_height: 32,
            frames: 2,
            layers: vec!["albedo".to_owned()],
            tags: vec![SpriteTagManifest {
                name: "idle".to_owned(),
                frames: 2,
                duration_ms: 66,
                looping: true,
            }],
        }),
        texture: None,
        audio: None,
        cooked_artifacts: BTreeMap::from([
            ("texture".to_owned(), tex_rel.to_owned()),
            ("atlas".to_owned(), atlas_rel.to_owned()),
            ("flipbook".to_owned(), fb_rel.to_owned()),
        ]),
        warnings: Vec::new(),
    };
    write_file_atomic(
        &root.join(".tethys/manifests/sprites/hero.aseprite.manifest.json"),
        serde_json::to_string_pretty(&manifest)
            .expect("serialize manifest")
            .as_bytes(),
    );

    let base = SharedProjectBase::load_from_dir(root).expect("load project base");
    let pool = SessionPool::new(base);
    let mut req_id = 1u64;
    let next_id = |id: &mut u64| {
        let cur = *id;
        *id += 1;
        cur
    };

    let (fork_out, _) = rpc_call_ok(&pool, next_id(&mut req_id), "session.fork", json!({}));
    let sid = fork_out["session_id"].as_str().unwrap().to_owned();
    let (play_out, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.play",
        json!({
            "session_id": sid,
            "max_ticks": 10,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] }
        }),
    );
    let run_id = play_out["run_id"].as_str().unwrap().to_owned();

    // 1. `motion_vectors` at tick == 0 -> static (127..=128, 127..=128, 0) on foreground, (0,0,0) on sky.
    let (mv0_struct, mv0_content) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 0,
            "resolution": [96, 96],
            "debug_view": "motion_vectors"
        }),
    );
    assert_eq!(mv0_struct["debug_view"], "motion_vectors");
    let (w0, h0, rgba_mv0) = extract_screenshot_rgba8(&mv0_content);
    let mut fg_static_count = 0usize;
    for y in 0..h0 {
        for x in 0..w0 {
            let px = rgba_pixel(&rgba_mv0, w0, x, y);
            let is_sky = px[0] == 0 && px[1] == 0 && px[2] == 0;
            let is_static =
                (127..=128).contains(&px[0]) && (127..=128).contains(&px[1]) && px[2] == 0;
            assert!(
                is_sky || is_static,
                "tick 0 motion_vectors must only contain sky or static foreground, got {px:?}"
            );
            if is_static {
                fg_static_count += 1;
            }
        }
    }
    assert!(
        fg_static_count > 50,
        "expected visible foreground at tick 0"
    );

    // 2. `motion_vectors` at tick == 4 -> moving cuboid produces non-zero velocity pixels!
    let (_mv4_struct, mv4_content) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 4,
            "resolution": [96, 96],
            "debug_view": "motion_vectors"
        }),
    );
    let (_w4, _h4, rgba_mv4) = extract_screenshot_rgba8(&mv4_content);
    let moving_pixels = rgba_mv4
        .chunks_exact(4)
        .filter(|px| {
            !(px[0] == 0 && px[1] == 0 && px[2] == 0)
                && (!(127..=128).contains(&px[0]) || !(127..=128).contains(&px[1]))
        })
        .count();
    assert!(
        moving_pixels > 30,
        "tick 4 motion_vectors must contain non-zero velocity pixels, got {moving_pixels}"
    );

    // 3. `reactive_mask` at tick == 1 (steady flipbook, transparent VFX still reactive = 255 in bottom half)
    //    and tick == 2 (flipbook transitions f0 -> f1 -> reactive = 255 in upper-right quadrant too!).
    let (_r1_struct, r1_content) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 1,
            "resolution": [96, 96],
            "debug_view": "reactive_mask"
        }),
    );
    let (rw, rh, rgba_r1) = extract_screenshot_rgba8(&r1_content);
    let count_255_in = |rgba: &[u8], x0: u32, x1: u32, y0: u32, y1: u32| -> usize {
        let mut n = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let px = rgba_pixel(rgba, rw, x, y);
                if px[0] == 255 && px[1] == 255 && px[2] == 255 {
                    n += 1;
                }
            }
        }
        n
    };
    let vfx_reactive_t1 = count_255_in(&rgba_r1, 0, rw, rh / 2, rh);
    let sprite_reactive_t1 = count_255_in(&rgba_r1, rw / 2, rw, 0, rh / 2);
    assert!(
        vfx_reactive_t1 > 30,
        "transparent VFX (AlphaMode::Blend) must stamp reactive_mask==255 even on steady tick 1 (got {vfx_reactive_t1})"
    );
    assert_eq!(
        sprite_reactive_t1, 0,
        "steady flipbook sprite on tick 1 must have 0 reactive_mask==255 pixels"
    );

    let (r2_struct, r2_content) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 2,
            "resolution": [96, 96],
            "debug_view": "reactive_mask"
        }),
    );
    assert_eq!(r2_struct["debug_view"], "reactive_mask");
    let (_rw2, _rh2, rgba_r2) = extract_screenshot_rgba8(&r2_content);
    let vfx_reactive_t2 = count_255_in(&rgba_r2, 0, rw, rh / 2, rh);
    let sprite_reactive_t2 = count_255_in(&rgba_r2, rw / 2, rw, 0, rh / 2);
    assert!(
        vfx_reactive_t2 > 30,
        "transparent VFX must remain reactive_mask==255 on tick 2 (got {vfx_reactive_t2})"
    );
    assert!(
        sprite_reactive_t2 > 20,
        "flipbook transition (f0 -> f1) at tick 2 must stamp reactive_mask==255 in sprite region (got {sprite_reactive_t2})"
    );

    // 4. Two independent `argus.screenshot` calls with `debug_view: "final"`, `upscaler: "mit_tsr"`,
    //    `render_scale: 0.7` (with an intervening `passthrough` call at the exact same `tick: 8`)
    //    must produce byte-identical `image_blake3`, differ from `passthrough` (proving `mit_tsr`
    //    actually executed rather than silently falling back), and decode to non-blank pixels!
    let (tsr_a, tsr_a_content) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 8,
            "resolution": [96, 96],
            "debug_view": "final",
            "upscaler": "mit_tsr",
            "render_scale": 0.7
        }),
    );
    let (passthrough_t8, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 8,
            "resolution": [96, 96],
            "debug_view": "final",
            "upscaler": "passthrough"
        }),
    );
    let (tsr_b, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 8,
            "resolution": [96, 96],
            "debug_view": "final",
            "upscaler": "mit_tsr",
            "render_scale": 0.7
        }),
    );
    assert_eq!(
        tsr_a["image_blake3"], tsr_b["image_blake3"],
        "two independent MitTsr 0.7x warmup argus.screenshot calls must produce byte-identical image_blake3"
    );
    assert_ne!(
        tsr_a["image_blake3"], passthrough_t8["image_blake3"],
        "MitTsr 0.7x at tick 8 must differ from passthrough at tick 8 (proving TSR actually executed)"
    );
    let (tw, th, tsr_rgba) = extract_screenshot_rgba8(&tsr_a_content);
    assert_eq!((tw, th), (96, 96), "MitTsr screenshot must be 96x96");
    let first_px = rgba_pixel(&tsr_rgba, tw, 0, 0);
    let non_uniform_count = (0..th)
        .flat_map(|y| (0..tw).map(move |x| (x, y)))
        .filter(|&(x, y)| rgba_pixel(&tsr_rgba, tw, x, y) != first_px)
        .count();
    let bright_count = (0..th)
        .flat_map(|y| (0..tw).map(move |x| (x, y)))
        .filter(|&(x, y)| luma_u8(rgba_pixel(&tsr_rgba, tw, x, y)) > 40.0)
        .count();
    assert!(
        non_uniform_count > 100 && bright_count > 100,
        "MitTsr 0.7x screenshot must decode to non-blank rendered pixels (non_uniform={non_uniform_count}, bright={bright_count})"
    );

    // 5. `"overdraw"` is now an active `DebugView` rendering a deterministic non-blank heatmap PNG,
    //    while unknown debug views continue to return InvalidParams (-32602).
    {
        let (ov_a_struct, ov_a_content) = rpc_call_ok(
            &pool,
            next_id(&mut req_id),
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 0,
                "resolution": [96, 96],
                "debug_view": "overdraw"
            }),
        );
        assert_eq!(ov_a_struct["debug_view"], "overdraw");
        let (ov_b_struct, _) = rpc_call_ok(
            &pool,
            next_id(&mut req_id),
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 0,
                "resolution": [96, 96],
                "debug_view": "overdraw"
            }),
        );
        assert_eq!(
            ov_a_struct["image_blake3"], ov_b_struct["image_blake3"],
            "two overdraw heatmap screenshots on the same tick must be byte-identical"
        );
        let (ow, oh, ov_rgba) = extract_screenshot_rgba8(&ov_a_content);
        assert_eq!((ow, oh), (96, 96), "overdraw screenshot must be 96x96");
        let non_black_heatmap_px = ov_rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
            .count();
        assert!(
            non_black_heatmap_px > 50,
            "overdraw heatmap screenshot must decode to non-blank colored pixels (got {non_black_heatmap_px})"
        );

        let unknown = "unknown_debug_view";
        let resp = rpc_call_raw(
            &pool,
            next_id(&mut req_id),
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 0,
                "debug_view": unknown
            }),
        );
        let code = resp
            .get("error")
            .and_then(|e| e["code"].as_i64())
            .or_else(|| {
                let res = resp.get("result")?;
                if res.get("isError").and_then(Value::as_bool) != Some(true) {
                    return None;
                }
                res.get("structuredContent")?["json_rpc_code"].as_i64()
            });
        assert_eq!(
            code,
            Some(-32602),
            "expected InvalidParams (-32602) for unknown debug_view '{unknown}', got: {resp}"
        );
    }
}

// =============================================================================
// AC-6: Standalone Runtime Dependency Audit & Slang-Core Parity Smoke
// =============================================================================

#[test]
fn ac6_standalone_runtime_and_slang_parity_smoke() {
    let root = repo_root();
    let slang_dir = root.join("crates/tethys-render/shaders/slang");
    let generated_dir = root.join("crates/tethys-render/src/shaders/generated");

    // Negative self-check: prove `validate_wgsl_webgpu_core` unconditionally rejects unsupported
    // WebGPU capabilities (`enable f16;`) and out-of-range bind groups (`@group(4)`).
    let f16_wgsl = r#"
enable f16;
@group(0) @binding(0) var<storage, read_write> buf: array<f16>;
@compute @workgroup_size(1)
fn main() { buf[0] = 1.0h; }
"#;
    assert!(
        validate_wgsl_webgpu_core(f16_wgsl).is_err(),
        "validate_wgsl_webgpu_core must reject unsupported WebGPU capability `enable f16;`"
    );
    let group4_wgsl = r#"
@group(4) @binding(0) var<storage, read_write> buf: array<u32>;
@compute @workgroup_size(1)
fn main() { buf[0] = 1u; }
"#;
    assert!(
        validate_wgsl_webgpu_core(group4_wgsl).is_err(),
        "validate_wgsl_webgpu_core must reject @group(4) bind group"
    );

    let expected_shaders = [
        "pixel_art_aa",
        "prepass_mesh",
        "prepass_sprite",
        "tsr_resolve",
        "tsr_sharpen",
    ];

    for stem in expected_shaders {
        let slang_path = slang_dir.join(format!("{stem}.slang"));
        let wgsl_path = generated_dir.join(format!("{stem}.wgsl"));
        assert!(
            slang_path.is_file(),
            "missing canonical Slang-Core shader: {}",
            slang_path.display()
        );
        assert!(
            wgsl_path.is_file(),
            "missing checked-in generated WGSL: {}",
            wgsl_path.display()
        );
        let slang_src = std::fs::read_to_string(&slang_path).expect("read slang source");
        let diags = scan_slang_core_portability(
            &format!("crates/tethys-render/shaders/slang/{stem}.slang"),
            &slang_src,
        );
        assert!(
            diags.is_empty(),
            "Slang-Core portability scan failed for {stem}.slang: {diags:?}"
        );

        // Unconditional `naga` (`Capabilities::empty()`) WebGPU Core WGSL validation.
        let checked_in_wgsl = std::fs::read_to_string(&wgsl_path).expect("read checked-in wgsl");
        let checked_in_eps = validate_wgsl_webgpu_core(&checked_in_wgsl).unwrap_or_else(|err| {
            panic!("naga WebGPU Core WGSL validation failed for {stem}.wgsl: {err}")
        });
        assert!(
            !checked_in_eps.is_empty(),
            "expected at least one validated entry point in {stem}.wgsl"
        );
    }

    // Live `slangc` parity check + dual `naga` WGSL/SPIR-V validation (enforced when TETHYS_REQUIRE_SLANG=1).
    if let Some(backend) = require_slangc_or_skip() {
        let tmp = TempDirGuard::new("ac6_slang_parity");
        for stem in expected_shaders {
            let slang_path = slang_dir.join(format!("{stem}.slang"));
            let wgsl_path = generated_dir.join(format!("{stem}.wgsl"));
            let out_wgsl = tmp.path().join(format!("{stem}.wgsl"));
            let out_spv = tmp.path().join(format!("{stem}.spv"));

            let wgsl_out = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args(["-target", "wgsl", "-matrix-layout-column-major", "-o"])
                .arg(&out_wgsl)
                .output()
                .expect("run slangc WGSL");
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
                .expect("run slangc SPIR-V");
            assert!(
                spv_out.status.success(),
                "slangc SPIR-V compile failed for {stem}: {}",
                String::from_utf8_lossy(&spv_out.stderr)
            );
            let spv_bytes = std::fs::read(&out_spv).expect("read compiled spv");
            assert!(
                spv_bytes.len() >= 4
                    && spv_bytes.len() % 4 == 0
                    && u32::from_le_bytes([spv_bytes[0], spv_bytes[1], spv_bytes[2], spv_bytes[3]])
                        == SPIRV_MAGIC,
                "compiled SPIR-V for {stem} must be 4-byte aligned and start with SPIRV_MAGIC"
            );
            let spv_words: Vec<u32> = spv_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            let live_wgsl = std::fs::read_to_string(&out_wgsl).expect("read live wgsl");
            let checked_in_wgsl =
                std::fs::read_to_string(&wgsl_path).expect("read checked-in wgsl");
            assert_eq!(
                normalize_shader_line_endings(&live_wgsl),
                normalize_shader_line_endings(&checked_in_wgsl),
                "checked-in {}.wgsl drifted from live slangc output",
                stem
            );

            // Unconditional dual `naga` (`Capabilities::empty()`) validation on live WGSL + SPIR-V.
            let wgsl_eps = validate_wgsl_webgpu_core(&live_wgsl).unwrap_or_else(|err| {
                panic!("naga WebGPU Core live WGSL validation failed for {stem}: {err}")
            });
            let spv_eps = validate_spirv_webgpu_core(&spv_words).unwrap_or_else(|err| {
                panic!("naga WebGPU Core live SPIR-V validation failed for {stem}: {err}")
            });
            assert!(
                !wgsl_eps.is_empty(),
                "expected at least one validated entry point for {stem}"
            );
            assert_eq!(
                wgsl_eps, spv_eps,
                "WGSL and SPIR-V entry points diverged for {stem}: wgsl={wgsl_eps:?}, spv={spv_eps:?}"
            );
        }
    }

    // Standalone-runtime dependency graph audit via `cargo tree --color never --prefix none`.
    let forbidden_crates = ["slang", "libslang", "shader-slang", "slang-compiler"];
    for pkg in ["tethys-render", "tethys-player"] {
        let out = Command::new("cargo")
            .current_dir(&root)
            .env("CARGO_TERM_COLOR", "never")
            .args([
                "tree",
                "-p",
                pkg,
                "--no-default-features",
                "--features",
                "standalone-runtime",
                "--locked",
                "--edges",
                "normal,build",
                "--prefix",
                "none",
                "--color",
                "never",
                "--format",
                "{p} [{f}]",
            ])
            .output()
            .unwrap_or_else(|e| panic!("failed to run cargo tree for {pkg}: {e}"));
        assert!(
            out.status.success(),
            "cargo tree failed for {pkg}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let resolved_names: BTreeSet<String> = stdout
            .lines()
            .filter_map(|line| line.split_whitespace().next())
            .map(str::to_owned)
            .collect();
        for banned in forbidden_crates {
            assert!(
                !resolved_names.contains(banned),
                "standalone-runtime tree for '{pkg}' must NOT contain '{banned}':\n{stdout}"
            );
        }
        for line in stdout.lines() {
            if line.starts_with("tethys-render ") {
                assert!(
                    !line.contains("slang-compiler"),
                    "tethys-render in '{pkg}' standalone-runtime must NOT enable slang-compiler: {line}"
                );
            }
        }
    }

    // Direct dependency check: `naga` must NOT be a direct dependency of `tethys-render` or
    // `tethys-player` under standalone-runtime.
    for pkg in ["tethys-render", "tethys-player"] {
        let depth1 = Command::new("cargo")
            .current_dir(&root)
            .env("CARGO_TERM_COLOR", "never")
            .args([
                "tree",
                "-p",
                pkg,
                "--no-default-features",
                "--features",
                "standalone-runtime",
                "--locked",
                "--depth",
                "1",
                "--edges",
                "normal,build",
                "--prefix",
                "none",
                "--color",
                "never",
            ])
            .output()
            .unwrap_or_else(|e| panic!("run cargo tree --depth 1 for {pkg}: {e}"));
        assert!(
            depth1.status.success(),
            "cargo tree --depth 1 failed for {pkg}:\n{}",
            String::from_utf8_lossy(&depth1.stderr)
        );
        let direct_deps: BTreeSet<String> = String::from_utf8_lossy(&depth1.stdout)
            .lines()
            .skip(1)
            .filter_map(|line| line.split_whitespace().next())
            .map(str::to_owned)
            .collect();
        assert!(
            !direct_deps.contains("naga"),
            "naga must NOT be a direct dependency of {pkg} under standalone-runtime: {direct_deps:?}"
        );
    }
}
