//! End-to-end Lavapipe (software Vulkan) acceptance and failure-mode verification suites for the
//! unified Clustered Forward+ v1 pipeline ([`tethys_render::ForwardPlusPipeline`]).
//!
//! Covers:
//! - **AC-1** (`ac1_unified_multi_genre_scene_reproducible_and_visual_sanity`):
//!   Read-only `&SimWorld` + `taffy` `UiTree` extraction (`state_hash` invariant), unified 3D PBR
//!   ground, GPU-skinned Toon 3D character, HD-2D normal-mapped/emissive/shadow-casting
//!   Sprite-Card (`.tatlas` + `.tflipbook`), clustered point & spot lights, semi-transparent 3D
//!   quad, 9-slice HUD + crisp `glyphon` text, and bit-exact BLAKE3 reproducibility across
//!   repeated runs on the same Lavapipe software driver.
//! - **AC-2 + Failure-Mode Test 6** (`ac2_pure2d_pixel_perfect_ortho_and_dual_format_256_byte_identity`):
//!   `WorldProfile::Pure2D` pixel-perfect snapping under simultaneous fractional camera + sprite
//!   offsets, 0-byte-delta identity across all `0..=255` values on BOTH `Rgba8Unorm` and
//!   `Rgba8UnormSrgb`, and automatic dead-pass culling of `csm_shadow_pass` and
//!   `cluster_light_cull_pass`.
//! - **Failure-Mode Test 1** (`ac3_multi_skeleton_slicing_and_static_mesh_safety`)
//! - **Failure-Mode Test 2** (`ac3_cluster_overflow_spot_culling_and_n_to_0_ghost_light_guard`)
//! - **Failure-Mode Test 3** (`ac3_csm_rotation_stability_backlit_sprite_shadow_and_none_light_skip`)
//! - **Failure-Mode Test 4** (`ac3_unified_transparent_interleaving_3d_and_sprite`)
//! - **Failure-Mode Test 5** (`ac3_ui_hazards_scissor_reset_modal_occlusion_9slice_and_hidpi`)
//!
//! Set `TETHYS_REQUIRE_LAVAPIPE=1` to fail hard when Lavapipe is unavailable.
//! Optionally set `TETHYS_RENDER_DUMP_DIR=<dir>` to emit RGBA8 PNG visual evidence.

use core::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_4, PI};
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use tethys_assets::{
    AtlasSpriteEntry, CookedAtlas, CookedFlipbook, CookedJoint, CookedMesh, CookedMeshLod,
    CookedSkeleton, CookedSubmesh, CookedVertex, FlipbookFrame, FlipbookTag as AssetFlipbookTag,
    TextureColorSpace, TextureFilter,
};
use tethys_core::math::{Mat4, Quat, Vec3, Vec4};
use tethys_ecs::EntityId;
use tethys_render::{
    AdapterPreference, AlphaMode, AnimationPoseRef, BillboardMode, CameraMatrices,
    CameraProjectionMode, DebugView, DirectionalLight, ForwardPlusPipeline, GpuResourceRegistry,
    NineSliceInsets, OffscreenTarget, PASS_BLOOM_DOWNSAMPLE, PASS_BLOOM_UPSAMPLE,
    PASS_CLUSTER_LIGHT_CULL, PASS_CSM_SHADOW, PASS_DEPTH_PREPASS, PASS_FORWARD_PLUS,
    PASS_GI3D_PROBE_UPDATE, PASS_SDSM_BUILD_CASCADES, PASS_SDSM_DEPTH_REDUCE, PASS_TONEMAP_RESOLVE,
    PASS_UI_OVERLAY, PresentationAuxInputs, PresentationExtractor, PresentationFrame,
    PunctualLight, PunctualLightKind, RenderCamera, RenderDevice, RenderDeviceConfig,
    RenderEnvironment, RenderMaterial, RenderProfile, ShadingModel, SpriteCardInstance,
    UiRenderPrimitive, UiVisualStyle, blake3_rgba8_digest, compute_skinning_matrices,
};
use tethys_sim::{
    GlobalTransform3D, PhysicsPlane, SimWorld, Transform3D, UiDimension, UiDocument, UiEdges,
    UiFlexDirection, UiLengthPercent, UiLengthPercentAuto, UiNodeIndex, UiNodeSpec, UiPosition,
    UiRect, UiStyleSpec, UiTextSpec, WorldProfile, WorldProfileConfig, hash_ui_node_id,
};

static LAVAPIPE_MUTEX: Mutex<()> = Mutex::new(());

fn acquire_lavapipe_device() -> Option<(MutexGuard<'static, ()>, RenderDevice)> {
    let guard = match LAVAPIPE_MUTEX.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let require_lavapipe = std::env::var("TETHYS_REQUIRE_LAVAPIPE")
        .ok()
        .is_some_and(|v| v == "1");

    let config = RenderDeviceConfig {
        preference: AdapterPreference::SoftwareFallback,
        ..RenderDeviceConfig::default()
    };

    match RenderDevice::new_offscreen(config) {
        Ok(device) => Some((guard, device)),
        Err(err) => {
            if require_lavapipe {
                panic!(
                    "TETHYS_REQUIRE_LAVAPIPE=1 is set, but software fallback adapter initialization failed: {err}"
                );
            }
            eprintln!(
                "skipping Lavapipe E2E test (set TETHYS_REQUIRE_LAVAPIPE=1 to fail hard): {err}"
            );
            None
        }
    }
}

fn maybe_dump_png(name: &str, width: u32, height: u32, rgba: &[u8]) {
    let Ok(dir) = std::env::var("TETHYS_RENDER_DUMP_DIR") else {
        return;
    };
    if dir.trim().is_empty() {
        return;
    }
    let dir_path = std::path::Path::new(&dir);
    std::fs::create_dir_all(dir_path).expect("create TETHYS_RENDER_DUMP_DIR");
    let path = dir_path.join(format!("{name}.png"));
    let file = std::fs::File::create(&path).expect("create PNG dump file");
    let writer = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder.write_header().expect("write PNG header");
    png_writer
        .write_image_data(rgba)
        .expect("write PNG image data");
}

fn rgba_pixel_at(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [
        pixels[idx],
        pixels[idx + 1],
        pixels[idx + 2],
        pixels[idx + 3],
    ]
}

fn avg_luma_in_box(pixels: &[u8], width: u32, height: u32, cx: u32, cy: u32, radius: u32) -> f32 {
    let x0 = cx.saturating_sub(radius);
    let y0 = cy.saturating_sub(radius);
    let x1 = (cx + radius + 1).min(width);
    let y1 = (cy + radius + 1).min(height);
    let mut sum = 0.0_f32;
    let mut count = 0_u32;
    for y in y0..y1 {
        for x in x0..x1 {
            let [r, g, b, _] = rgba_pixel_at(pixels, width, x, y);
            sum += 0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b);
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / (count as f32)
    }
}

fn avg_rgb_in_box(
    pixels: &[u8],
    width: u32,
    height: u32,
    cx: u32,
    cy: u32,
    radius: u32,
) -> [f32; 3] {
    let x0 = cx.saturating_sub(radius);
    let y0 = cy.saturating_sub(radius);
    let x1 = (cx + radius + 1).min(width);
    let y1 = (cy + radius + 1).min(height);
    let mut sum = [0.0_f32; 3];
    let mut count = 0_u32;
    for y in y0..y1 {
        for x in x0..x1 {
            let [r, g, b, _] = rgba_pixel_at(pixels, width, x, y);
            sum[0] += f32::from(r);
            sum[1] += f32::from(g);
            sum[2] += f32::from(b);
            count += 1;
        }
    }
    if count == 0 {
        [0.0; 3]
    } else {
        let inv = 1.0 / (count as f32);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    }
}

fn project_world_to_pixel(
    cam: &CameraMatrices,
    world: Vec3,
    width: u32,
    height: u32,
) -> (u32, u32) {
    let clip = cam.view_proj * Vec4::new(world.x, world.y, world.z, 1.0);
    let ndc = clip.truncate() / clip.w;
    let sx = ((ndc.x + 1.0) * 0.5 * (width as f32)).clamp(0.0, (width - 1) as f32);
    let sy = ((1.0 - ndc.y) * 0.5 * (height as f32)).clamp(0.0, (height - 1) as f32);
    (sx.floor() as u32, sy.floor() as u32)
}

fn spawn_entity_at(sim: &mut SimWorld, name: &str, tf: Transform3D) -> EntityId {
    let entity = sim.world_mut().spawn_named(name).expect("spawn named");
    sim.world_mut().insert(entity, tf).expect("insert tf");
    sim.world_mut()
        .insert(entity, GlobalTransform3D::from_mat4(tf.to_mat4()))
        .expect("insert global tf");
    entity
}

fn build_ground_plane_mesh(half_w: f32, half_d: f32) -> CookedMesh {
    let vertices = vec![
        CookedVertex {
            pos: [-half_w, 0.0, half_d],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
            joints: None,
            weights: None,
        },
        CookedVertex {
            pos: [half_w, 0.0, half_d],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            joints: None,
            weights: None,
        },
        CookedVertex {
            pos: [half_w, 0.0, -half_d],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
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
    let indices = vec![0, 1, 2, 0, 2, 3];
    CookedMesh {
        lods: vec![CookedMeshLod {
            level: 0,
            vertices,
            indices,
            submeshes: vec![CookedSubmesh {
                material: "ground".to_owned(),
                first_index: 0,
                index_count: 6,
            }],
        }],
        materials: vec!["ground".to_owned()],
        bounds_min: [-half_w, -0.01, -half_d],
        bounds_max: [half_w, 0.01, half_d],
    }
}

fn build_vertical_quad_mesh(half_w: f32, half_h: f32) -> CookedMesh {
    let vertices = vec![
        CookedVertex {
            pos: [-half_w, -half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
            joints: None,
            weights: None,
        },
        CookedVertex {
            pos: [half_w, -half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            joints: None,
            weights: None,
        },
        CookedVertex {
            pos: [half_w, half_h, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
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
                material: "quad".to_owned(),
                first_index: 0,
                index_count: 6,
            }],
        }],
        materials: vec!["quad".to_owned()],
        bounds_min: [-half_w, -half_h, -0.01],
        bounds_max: [half_w, half_h, 0.01],
    }
}

/// Appends an axis-aligned box `[x0..x1, y0..y1, z0..z1]` with outward CCW faces and optional skinning.
fn append_box_geometry(
    vertices: &mut Vec<CookedVertex>,
    indices: &mut Vec<u32>,
    min: [f32; 3],
    max: [f32; 3],
    joint_idx: Option<u16>,
) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let joints = joint_idx.map(|j| [j, 0, 0, 0]);
    let weights = joint_idx.map(|_| [1.0, 0.0, 0.0, 0.0]);

    type BoxFace = ([[f32; 3]; 4], [f32; 3], [f32; 4]);
    let faces: [BoxFace; 6] = [
        // +Z front
        (
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
        ),
        // -Z back
        (
            [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0, 1.0],
        ),
        // +X right
        (
            [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
        ),
        // -X left
        (
            [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ),
        // +Y top
        (
            [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
        ),
        // -Y bottom
        (
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
        ),
    ];

    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    for (corners, normal, tangent) in faces {
        let base = vertices.len() as u32;
        for (pos, uv0) in corners.into_iter().zip(uvs) {
            vertices.push(CookedVertex {
                pos,
                normal,
                tangent,
                uv0,
                joints,
                weights,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Builds a two-bone GPU-skinned character mesh (base torso bound to joint 0, upper torso/head
/// bound to joint 1 at `y = 1.0`) together with its matching [`CookedSkeleton`].
fn build_skinned_two_bone_character() -> (CookedMesh, CookedSkeleton, Mat4, Mat4) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    // Lower torso [y = 0.0..1.0], joint 0
    append_box_geometry(
        &mut vertices,
        &mut indices,
        [-0.38, 0.0, -0.35],
        [0.38, 1.0, 0.35],
        Some(0),
    );
    // Upper torso/head [y = 1.0..2.2], joint 1
    append_box_geometry(
        &mut vertices,
        &mut indices,
        [-0.32, 1.0, -0.32],
        [0.32, 2.2, 0.32],
        Some(1),
    );

    let index_count = indices.len() as u32;
    let mesh = CookedMesh {
        lods: vec![CookedMeshLod {
            level: 0,
            vertices,
            indices,
            submeshes: vec![CookedSubmesh {
                material: "hero".to_owned(),
                first_index: 0,
                index_count,
            }],
        }],
        materials: vec!["hero".to_owned()],
        bounds_min: [-0.38, 0.0, -0.35],
        bounds_max: [0.38, 2.2, 0.35],
    };

    let root_bind = Mat4::IDENTITY;
    let child_local_bind = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
    let child_world_bind = root_bind * child_local_bind;

    let skeleton = CookedSkeleton {
        joints: vec![
            CookedJoint {
                name: "root".to_owned(),
                parent: None,
                inverse_bind_matrix: root_bind.inverse().to_cols_array(),
                is_socket: false,
            },
            CookedJoint {
                name: "upper".to_owned(),
                parent: Some(0),
                inverse_bind_matrix: child_world_bind.inverse().to_cols_array(),
                is_socket: true,
            },
        ],
        sockets: vec!["upper".to_owned()],
        hierarchy_compact: "root>upper".to_owned(),
    };

    (mesh, skeleton, root_bind, child_local_bind)
}

fn build_static_cube_mesh(half_extent: f32) -> CookedMesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    append_box_geometry(
        &mut vertices,
        &mut indices,
        [-half_extent, -half_extent, -half_extent],
        [half_extent, half_extent, half_extent],
        None,
    );
    let index_count = indices.len() as u32;
    CookedMesh {
        lods: vec![CookedMeshLod {
            level: 0,
            vertices,
            indices,
            submeshes: vec![CookedSubmesh {
                material: "cube".to_owned(),
                first_index: 0,
                index_count,
            }],
        }],
        materials: vec!["cube".to_owned()],
        bounds_min: [-half_extent; 3],
        bounds_max: [half_extent; 3],
    }
}

fn make_empty_frame(
    profile: WorldProfile,
    viewport: [f32; 2],
    camera: RenderCamera,
) -> PresentationFrame {
    PresentationFrame {
        tick: 1,
        prev_tick: 0,
        alpha: 1.0,
        reset_history: true,
        profile,
        physics_plane: PhysicsPlane::XZ,
        viewport,
        entities: Vec::new(),
        ui_primitives: Vec::new(),
        audio_commands: Vec::new(),
        camera,
        prev_camera: None,
        environment: RenderEnvironment::default(),
        directional_light: None,
        punctual_lights: Vec::new(),
        sprite_cards: Vec::new(),
        joint_palettes: Vec::new(),
        prev_joint_palettes: Vec::new(),
        temporal_frame_index: 0,
        ui_visuals: BTreeMap::new(),
        debug_view: DebugView::Final,
        scale_factor: 1.0,
        render_profile: RenderProfile::IndieStandard,
        static_colliders_3d: None,
    }
}

fn make_ui_primitive(
    id: &str,
    paint_order: u32,
    z_index: i32,
    rect: UiRect,
    clip_rect: UiRect,
    text: Option<UiTextSpec>,
) -> UiRenderPrimitive {
    UiRenderPrimitive {
        node_index: UiNodeIndex(paint_order),
        node_id_hash: hash_ui_node_id(id),
        id: id.to_owned(),
        rect,
        clip_rect,
        effective_z_index: z_index,
        paint_order,
        text,
    }
}

fn count_matching_pixels(
    pixels: &[u8],
    width: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    pred: impl Fn([u8; 4]) -> bool,
) -> u32 {
    let mut count = 0_u32;
    for y in y0..y1 {
        for x in x0..x1 {
            if pred(rgba_pixel_at(pixels, width, x, y)) {
                count += 1;
            }
        }
    }
    count
}

struct Ac1SceneBundle {
    sim: SimWorld,
    registry: GpuResourceRegistry,
    aux: PresentationAuxInputs,
    cam_mats: CameraMatrices,
    sun_dir: Vec3,
    bind_palette: Vec<Mat4>,
}

fn build_ac1_scene(device: &RenderDevice, width: u32, height: u32) -> Ac1SceneBundle {
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

    // 1. Build a real `taffy` UiDocument inside a real `SimWorld` (9-slice HUD bar + crisp text).
    let mut hud_hp = UiNodeSpec::new("hud_hp");
    hud_hp.text = Some(UiTextSpec {
        content: "HP 100/100".to_owned(),
        font_size: 13.0,
        wrap: false,
        ..UiTextSpec::default()
    });
    hud_hp.style.width = UiDimension::Px(148.0);
    hud_hp.style.height = UiDimension::Px(18.0);

    let mut hud_title = UiNodeSpec::new("hud_title");
    hud_title.text = Some(UiTextSpec {
        content: "TETHYS V1".to_owned(),
        font_size: 11.0,
        wrap: false,
        ..UiTextSpec::default()
    });
    hud_title.style.width = UiDimension::Px(148.0);
    hud_title.style.height = UiDimension::Px(14.0);

    let mut hud_bar = UiNodeSpec::new("hud_bar");
    hud_bar.style = UiStyleSpec {
        position: UiPosition::Absolute,
        flex_direction: UiFlexDirection::Column,
        width: UiDimension::Px(164.0),
        height: UiDimension::Px(42.0),
        inset: UiEdges {
            left: UiLengthPercentAuto::Px(6.0),
            top: UiLengthPercentAuto::Px(6.0),
            right: UiLengthPercentAuto::Auto,
            bottom: UiLengthPercentAuto::Auto,
        },
        padding: UiEdges::all(UiLengthPercent::Px(4.0)),
        ..UiStyleSpec::default()
    };
    hud_bar.children = vec![hud_hp, hud_title];

    let mut root = UiNodeSpec::new("hud_root");
    root.style.width = UiDimension::Px(width as f32);
    root.style.height = UiDimension::Px(height as f32);
    root.children = vec![hud_bar];

    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::full_3d())
        .ui_viewport(width as f32, height as f32)
        .ui_document(UiDocument::new(root))
        .build()
        .expect("build SimWorld");

    // 2. Upload 3D PBR ground, GPU-skinned Toon character, semi-transparent 3D quad,
    //    and HD-2D normal-mapped/emissive/shadow-casting Sprite-Card (.tatlas + .tflipbook).
    let ground_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "ac1-ground",
            &build_ground_plane_mesh(12.0, 12.0),
        )
        .expect("upload ground mesh");
    let ground_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.58, 0.58, 0.60, 1.0],
            metallic: 0.05,
            roughness: 0.55,
            shading_model: ShadingModel::Pbr,
            alpha_mode: AlphaMode::Opaque,
            cast_shadows: false,
            receive_shadows: true,
            ..RenderMaterial::default()
        })
        .expect("register ground material");

    let (hero_cooked_mesh, hero_skeleton, root_bind, child_local_bind) =
        build_skinned_two_bone_character();
    let hero_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "ac1-toon-hero",
            &hero_cooked_mesh,
        )
        .expect("upload hero mesh");
    let hero_skel_handle = registry
        .register_skeleton(hero_skeleton.clone())
        .expect("register hero skeleton");
    let _ = registry
        .skeleton(hero_skel_handle)
        .expect("skeleton lookup");
    let hero_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.88, 0.32, 0.24, 1.0],
            metallic: 0.0,
            roughness: 0.45,
            shading_model: ShadingModel::Toon {
                bands: 3,
                shadow_tint: [0.22, 0.26, 0.52],
                specular_step: 0.72,
                rim_strength: 0.55,
                rim_color: [0.92, 0.96, 1.0],
            },
            alpha_mode: AlphaMode::Opaque,
            cast_shadows: true,
            receive_shadows: true,
            ..RenderMaterial::default()
        })
        .expect("register hero material");

    let glass_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "ac1-glass-quad",
            &build_vertical_quad_mesh(0.85, 0.75),
        )
        .expect("upload glass quad");
    let glass_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.12, 0.45, 0.96, 0.52],
            metallic: 0.0,
            roughness: 0.2,
            shading_model: ShadingModel::Pbr,
            alpha_mode: AlphaMode::Blend,
            cast_shadows: false,
            receive_shadows: false,
            double_sided: true,
            ..RenderMaterial::default()
        })
        .expect("register glass material");

    // HD-2D 32x16 sprite atlas (two 16x16 frames) with cutout albedo, bevel normal map, and emissive visor.
    let atlas_w = 32_u32;
    let atlas_h = 16_u32;
    let mut albedo_rgba = vec![0_u8; (atlas_w * atlas_h * 4) as usize];
    let mut normal_rgba = vec![0_u8; (atlas_w * atlas_h * 4) as usize];
    let mut emissive_rgba = vec![0_u8; (atlas_w * atlas_h * 4) as usize];

    for frame_idx in 0..2_u32 {
        let base_x = frame_idx * 16;
        for ly in 0..16_u32 {
            for lx in 0..16_u32 {
                let idx = (((ly * atlas_w) + (base_x + lx)) * 4) as usize;
                // Cutout character/shield silhouette: transparent corners/border, opaque interior.
                let in_body = (2..14).contains(&lx) && (1..15).contains(&ly);
                let in_corner = (lx <= 3 || lx >= 12) && (ly <= 2 || ly >= 13);
                let opaque = in_body && !in_corner;
                if opaque {
                    albedo_rgba[idx..idx + 4].copy_from_slice(&[225, 215, 205, 255]);
                } else {
                    albedo_rgba[idx..idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                }
                // Left half tilts normal strongly toward -X; right half tilts normal strongly toward +X.
                if lx < 8 {
                    normal_rgba[idx..idx + 4].copy_from_slice(&[18, 128, 195, 255]);
                } else {
                    normal_rgba[idx..idx + 4].copy_from_slice(&[238, 128, 195, 255]);
                }
                // Glowing visor core near upper-center of the silhouette.
                if (6..10).contains(&lx) && (4..7).contains(&ly) {
                    emissive_rgba[idx..idx + 4].copy_from_slice(&[255, 230, 50, 255]);
                } else {
                    emissive_rgba[idx..idx + 4].copy_from_slice(&[0, 0, 0, 255]);
                }
            }
        }
    }

    let sprite_albedo_tex = registry
        .upload_rgba8_texture(
            device.device(),
            device.queue(),
            "ac1-hd2d-albedo",
            atlas_w,
            atlas_h,
            &albedo_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload sprite albedo");
    let sprite_normal_tex = registry
        .upload_rgba8_texture(
            device.device(),
            device.queue(),
            "ac1-hd2d-normal",
            atlas_w,
            atlas_h,
            &normal_rgba,
            TextureColorSpace::Linear,
            TextureFilter::Nearest,
        )
        .expect("upload sprite normal");
    let sprite_emissive_tex = registry
        .upload_rgba8_texture(
            device.device(),
            device.queue(),
            "ac1-hd2d-emissive",
            atlas_w,
            atlas_h,
            &emissive_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload sprite emissive");

    let cooked_atlas = CookedAtlas {
        width: atlas_w,
        height: atlas_h,
        padding: 0,
        channels: vec![
            "albedo".to_owned(),
            "normal".to_owned(),
            "emissive".to_owned(),
        ],
        sprites: vec![
            AtlasSpriteEntry {
                name: "idle_0".to_owned(),
                x: 0,
                y: 0,
                w: 16,
                h: 16,
                pivot_px: [8.0, 0.0],
                uv_min: [0.0, 0.0],
                uv_max: [0.5, 1.0],
            },
            AtlasSpriteEntry {
                name: "idle_1".to_owned(),
                x: 16,
                y: 0,
                w: 16,
                h: 16,
                pivot_px: [8.0, 0.0],
                uv_min: [0.5, 0.0],
                uv_max: [1.0, 1.0],
            },
        ],
    };
    let atlas_handle = registry
        .register_atlas(cooked_atlas)
        .expect("register cooked atlas");
    let cooked_flipbook = CookedFlipbook {
        atlas_ref: "sprites/hero.tatlas".to_owned(),
        tags: vec![AssetFlipbookTag {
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
        }],
    };
    let flipbook_handle = registry
        .register_flipbook(cooked_flipbook, atlas_handle)
        .expect("register flipbook");
    let resolved_frame = registry
        .resolve_flipbook_frame(flipbook_handle, Some("idle"), 0, false)
        .expect("resolve flipbook frame 0");

    // 9-slice HUD frame texture (16x16 with crisp gold border and dark slate fill).
    let mut hud_tex_rgba = vec![0_u8; 16 * 16 * 4];
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            let idx = ((y * 16 + x) * 4) as usize;
            let border = !(2..14).contains(&x) || !(2..14).contains(&y);
            let px = if border {
                [215, 175, 65, 255]
            } else {
                [24, 34, 58, 235]
            };
            hud_tex_rgba[idx..idx + 4].copy_from_slice(&px);
        }
    }
    let hud_panel_tex = registry
        .upload_rgba8_texture(
            device.device(),
            device.queue(),
            "ac1-hud-9slice",
            16,
            16,
            &hud_tex_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload hud 9-slice texture");

    // 3. Spawn entities in SimWorld and advance one deterministic simulation tick.
    let e_ground = spawn_entity_at(&mut sim, "ground", Transform3D::IDENTITY);
    let e_hero = spawn_entity_at(
        &mut sim,
        "toon_hero",
        Transform3D::from_translation(Vec3::new(-2.1, 0.0, -0.3)),
    );
    let e_glass = spawn_entity_at(
        &mut sim,
        "glass_panel",
        Transform3D::from_translation(Vec3::new(-0.15, 0.95, 1.5)),
    );
    let _ = sim.step().expect("sim step 1");

    // Non-identity posed skinning palette (upper torso bent +42 deg around Z).
    let child_posed = Mat4::from_scale_rotation_translation(
        Vec3::ONE,
        Quat::from_rotation_z(42.0_f32.to_radians()),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let posed_palette =
        compute_skinning_matrices(&hero_skeleton, &[root_bind, child_posed]).expect("posed skin");
    let bind_palette = compute_skinning_matrices(&hero_skeleton, &[root_bind, child_local_bind])
        .expect("bind skin");

    let sun_dir = Vec3::new(-0.68, -0.68, -0.28).normalize();
    let camera = RenderCamera {
        position: [0.0, 4.0, 7.2],
        target: [0.0, 0.7, -0.3],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 60.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: FRAC_PI_4,
        },
    };
    let cam_mats = camera
        .compute_camera_matrices([width, height], WorldProfile::Full3D)
        .expect("camera matrices");

    let mut aux = PresentationAuxInputs {
        camera,
        environment: RenderEnvironment {
            ambient_color: [0.65, 0.72, 0.85],
            ambient_intensity: 0.14,
            clear_color: [0.04, 0.05, 0.09, 1.0],
        },
        directional_light: Some(DirectionalLight {
            direction: sun_dir.to_array(),
            color: [1.0, 0.96, 0.90],
            intensity: 2.3,
            cast_shadows: true,
            cascade_count: Some(4),
            shadow_map_size: 1024,
            caster_near_margin: 20.0,
            normal_bias: 0.015,
            constant_bias: 0.0005,
        }),
        punctual_lights: vec![
            // Warm orange-red point light in the upper-left ground quadrant (tests top-left Y tile).
            PunctualLight {
                id: 1,
                priority: 10,
                position: [-3.4, 0.75, -2.6],
                color: [1.0, 0.22, 0.05],
                intensity: 16.0,
                range: 3.4,
                kind: PunctualLightKind::Point,
            },
            // Vivid green downward spot light in the lower-right ground quadrant.
            PunctualLight {
                id: 2,
                priority: 10,
                position: [3.2, 2.0, 1.8],
                color: [0.10, 1.0, 0.22],
                intensity: 28.0,
                range: 6.0,
                kind: PunctualLightKind::Spot {
                    direction: [0.0, -1.0, 0.0],
                    inner_cone_cos: 0.92,
                    outer_cone_cos: 0.78,
                },
            },
        ],
        sprite_cards: vec![SpriteCardInstance {
            sort_id: 10,
            world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                1.9, 0.0, 0.1,
            ))),
            size: [1.8, 1.8],
            pivot: resolved_frame.normalized_pivot,
            uv_rect: resolved_frame.uv_rect,
            albedo_texture: sprite_albedo_tex,
            normal_texture: sprite_normal_tex,
            emissive_texture: sprite_emissive_tex,
            tint: [1.0, 1.0, 1.0, 1.0],
            emissive_factor: [1.8, 1.8, 1.8],
            alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
            billboard: BillboardMode::None,
            cast_shadows: true,
            receive_shadows: true,
            lit: true,
            ..SpriteCardInstance::default()
        }],
        joint_palettes: posed_palette,
        scale_factor: 1.0,
        render_profile: RenderProfile::IndieStandard,
        ..PresentationAuxInputs::default()
    };

    aux.mesh_handles.insert(e_ground, ground_mesh);
    aux.material_handles.insert(e_ground, ground_mat);
    aux.cast_shadows.insert(e_ground, false);

    aux.mesh_handles.insert(e_hero, hero_mesh);
    aux.material_handles.insert(e_hero, hero_mat);
    aux.animation_poses.insert(
        e_hero,
        AnimationPoseRef {
            clip_hash: 0xDEAD_BEEF,
            normalized_time: 0.5,
            joint_palette_offset: 0,
            joint_count: 2,
        },
    );

    aux.mesh_handles.insert(e_glass, glass_mesh);
    aux.material_handles.insert(e_glass, glass_mat);
    aux.cast_shadows.insert(e_glass, false);

    aux.ui_visuals.insert(
        hash_ui_node_id("hud_bar"),
        UiVisualStyle {
            background_color: [1.0, 1.0, 1.0, 1.0],
            texture: hud_panel_tex,
            nine_slice: Some(NineSliceInsets {
                left: 3.0,
                right: 3.0,
                top: 3.0,
                bottom: 3.0,
            }),
            ..UiVisualStyle::default()
        },
    );
    aux.ui_visuals.insert(
        hash_ui_node_id("hud_hp"),
        UiVisualStyle {
            text_color: [1.0, 1.0, 1.0, 1.0],
            ..UiVisualStyle::default()
        },
    );
    aux.ui_visuals.insert(
        hash_ui_node_id("hud_title"),
        UiVisualStyle {
            text_color: [0.95, 0.85, 0.35, 1.0],
            ..UiVisualStyle::default()
        },
    );

    Ac1SceneBundle {
        sim,
        registry,
        aux,
        cam_mats,
        sun_dir,
        bind_palette,
    }
}

#[test]
fn ac1_unified_multi_genre_scene_reproducible_and_visual_sanity() {
    let Some((_lavapipe_guard, device)) = acquire_lavapipe_device() else {
        return;
    };
    device
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 320_u32;
    let height = 180_u32;
    let target_format = wgpu::TextureFormat::Rgba8Unorm;
    let target =
        OffscreenTarget::new(&device, width, height, target_format).expect("offscreen target");

    let mut pipeline =
        ForwardPlusPipeline::new(&device, target_format).expect("init ForwardPlusPipeline");
    let scene = build_ac1_scene(&device, width, height);
    let registry = &scene.registry;
    let cam_mats = scene.cam_mats;
    let sun_dir = scene.sun_dir;

    // 4. Verify strictly read-only SimWorld extraction preserves `state_hash()` bit-for-bit!
    let hash_before = scene.sim.state_hash();
    let mut extractor = PresentationExtractor::new();
    let frame = extractor
        .extract_with_aux(&scene.sim, 0.5, &scene.aux)
        .expect("extract unified PresentationFrame");
    let hash_after = scene.sim.state_hash();
    assert_eq!(
        hash_before, hash_after,
        "PresentationExtractor must never mutate SimWorld state_hash"
    );

    // 5. Render TWICE consecutively on the same Lavapipe software Vulkan backend/driver,
    //    AND once on a freshly created ForwardPlusPipeline + GpuResourceRegistry instance.
    //    Bit-exact reproducibility is verified across repeated runs on the same software
    //    backend/driver (Lavapipe), not across heterogeneous GPU hardware vendors.
    let counters_1 = pipeline
        .render_offscreen(&device, registry, &frame, &target)
        .expect("render AC-1 pass 1");
    let pixels_1 = target
        .readback_rgba8(&device)
        .expect("readback AC-1 pass 1");
    let digest_1 = blake3_rgba8_digest(&pixels_1);

    let counters_2 = pipeline
        .render_offscreen(&device, registry, &frame, &target)
        .expect("render AC-1 pass 2");
    let pixels_2 = target
        .readback_rgba8(&device)
        .expect("readback AC-1 pass 2");
    let digest_2 = blake3_rgba8_digest(&pixels_2);

    assert_eq!(
        pixels_1, pixels_2,
        "repeated Lavapipe renders of AC-1 must produce bit-exact RGBA8 bytes"
    );
    assert_eq!(
        digest_1, digest_2,
        "repeated Lavapipe renders of AC-1 must produce bit-exact BLAKE3 digest"
    );
    assert_eq!(counters_1, counters_2);

    // Fresh pipeline + fresh GpuResourceRegistry reproducibility check (eliminates warm-cache coincidence).
    let mut fresh_pipeline =
        ForwardPlusPipeline::new(&device, target_format).expect("init fresh ForwardPlusPipeline");
    let fresh_scene = build_ac1_scene(&device, width, height);
    let mut fresh_extractor = PresentationExtractor::new();
    let fresh_frame = fresh_extractor
        .extract_with_aux(&fresh_scene.sim, 0.5, &fresh_scene.aux)
        .expect("extract fresh AC-1 PresentationFrame");
    let fresh_target = OffscreenTarget::new(&device, width, height, target_format)
        .expect("fresh offscreen target");
    let counters_fresh = fresh_pipeline
        .render_offscreen(&device, &fresh_scene.registry, &fresh_frame, &fresh_target)
        .expect("render AC-1 fresh pipeline");
    let pixels_fresh = fresh_target
        .readback_rgba8(&device)
        .expect("readback AC-1 fresh pipeline");
    let digest_fresh = blake3_rgba8_digest(&pixels_fresh);

    assert_eq!(
        pixels_1, pixels_fresh,
        "fresh ForwardPlusPipeline + GpuResourceRegistry must produce bit-exact RGBA8 bytes"
    );
    assert_eq!(
        digest_1, digest_fresh,
        "fresh ForwardPlusPipeline + GpuResourceRegistry must produce bit-exact BLAKE3 digest"
    );
    assert_eq!(counters_1, counters_fresh);

    // Verify deterministic FrameCounters and exact Render-Graph pass execution.
    assert!(counters_1.draw_calls > 0);
    assert!(counters_1.triangles > 0);
    assert_eq!(counters_1.cluster_light_overflows, None);
    assert_eq!(counters_1.executed_passes, 11);
    assert_eq!(counters_1.culled_passes, 0);
    assert_eq!(
        pipeline.last_executed_pass_names(),
        &[
            PASS_DEPTH_PREPASS,
            PASS_SDSM_DEPTH_REDUCE,
            PASS_SDSM_BUILD_CASCADES,
            PASS_CLUSTER_LIGHT_CULL,
            PASS_CSM_SHADOW,
            PASS_GI3D_PROBE_UPDATE,
            PASS_FORWARD_PLUS,
            PASS_BLOOM_DOWNSAMPLE,
            PASS_BLOOM_UPSAMPLE,
            PASS_TONEMAP_RESOLVE,
            PASS_UI_OVERLAY,
        ]
    );

    maybe_dump_png("ac1_unified_scene", width, height, &pixels_1);

    // 6. Visual sanity checks via exact world-to-screen projection:
    // (a) Clustered warm orange-red point light illuminates upper-left ground quadrant.
    let (pt_x, pt_y) = project_world_to_pixel(&cam_mats, Vec3::new(-3.4, 0.0, -2.6), width, height);
    let pt_rgb = avg_rgb_in_box(&pixels_1, width, height, pt_x, pt_y, 2);
    assert!(
        pt_rgb[0] > pt_rgb[2] + 25.0,
        "clustered red-orange point light in top-left quadrant must warm ground at ({pt_x},{pt_y}): {pt_rgb:?}"
    );

    // (b) Clustered green spot light illuminates lower-right ground quadrant.
    let (sp_x, sp_y) = project_world_to_pixel(&cam_mats, Vec3::new(3.2, 0.0, 1.8), width, height);
    let sp_rgb = avg_rgb_in_box(&pixels_1, width, height, sp_x, sp_y, 2);
    assert!(
        sp_rgb[1] > sp_rgb[0] + 35.0,
        "clustered green spot light in right quadrant must tint ground green at ({sp_x},{sp_y}): {sp_rgb:?}"
    );

    // (c) HD-2D Sprite-Card normal-map contrast: right half (+X normal facing sun) brighter than left half (-X).
    let (spr_left_x, spr_left_y) =
        project_world_to_pixel(&cam_mats, Vec3::new(1.55, 0.75, 0.1), width, height);
    let (spr_right_x, spr_right_y) =
        project_world_to_pixel(&cam_mats, Vec3::new(2.25, 0.75, 0.1), width, height);
    let spr_left_luma = avg_luma_in_box(&pixels_1, width, height, spr_left_x, spr_left_y, 1);
    let spr_right_luma = avg_luma_in_box(&pixels_1, width, height, spr_right_x, spr_right_y, 1);
    assert!(
        spr_right_luma > spr_left_luma + 25.0,
        "HD-2D Sprite-Card normal-map right bevel ({spr_right_luma:.1}) must be significantly brighter than left bevel ({spr_left_luma:.1})"
    );

    // (d) HD-2D Sprite-Card emissive visor glows brightly with a warm yellow tint,
    //     and A/B control with emissive_factor = [0, 0, 0] drops significantly.
    let (vis_x, vis_y) =
        project_world_to_pixel(&cam_mats, Vec3::new(1.9, 1.25, 0.1), width, height);
    let vis_rgb = avg_rgb_in_box(&pixels_1, width, height, vis_x, vis_y, 1);
    let vis_luma = avg_luma_in_box(&pixels_1, width, height, vis_x, vis_y, 1);
    assert!(
        vis_rgb[0] > 180.0 && vis_rgb[1] > 150.0 && vis_rgb[0] > vis_rgb[2] + 35.0,
        "HD-2D Sprite-Card emissive visor at ({vis_x},{vis_y}) must glow with a distinct warm yellow tint: {vis_rgb:?}"
    );

    let mut no_emissive_frame = frame.clone();
    no_emissive_frame.sprite_cards[0].emissive_factor = [0.0, 0.0, 0.0];
    pipeline
        .render_offscreen(&device, registry, &no_emissive_frame, &target)
        .expect("render AC-1 emissive A/B control");
    let no_emissive_pixels = target
        .readback_rgba8(&device)
        .expect("readback AC-1 emissive A/B control");
    let no_emissive_vis_rgb = avg_rgb_in_box(&no_emissive_pixels, width, height, vis_x, vis_y, 1);
    let no_emissive_vis_luma = avg_luma_in_box(&no_emissive_pixels, width, height, vis_x, vis_y, 1);
    assert!(
        vis_luma > no_emissive_vis_luma + 25.0,
        "zeroing emissive_factor must significantly drop visor luma (emissive={vis_luma:.1}, off={no_emissive_vis_luma:.1}, rgb_on={vis_rgb:?}, rgb_off={no_emissive_vis_rgb:?})"
    );
    assert!(
        (vis_rgb[0] - vis_rgb[2]) > (no_emissive_vis_rgb[0] - no_emissive_vis_rgb[2]) + 30.0,
        "zeroing emissive_factor must remove warm yellow visor tint (rgb_on={vis_rgb:?}, rgb_off={no_emissive_vis_rgb:?})"
    );

    // (e) HD-2D Sprite-Card casts a measurable dark shadow onto the 3D PBR ground along sun_dir,
    //     and A/B control with cast_shadows = false brightens the exact shadow hit point by >= 20 luma.
    // Ray from sprite center (1.9, 0.9, 0.1) along sun_dir hits y=0 at t = -0.9 / sun_dir.y.
    let t_shadow = -0.9 / sun_dir.y;
    let shadow_hit = Vec3::new(1.9, 0.9, 0.1) + sun_dir * t_shadow;
    let lit_ref = shadow_hit + Vec3::new(0.0, 0.0, 2.0);
    let (sh_x, sh_y) = project_world_to_pixel(&cam_mats, shadow_hit, width, height);
    let (lit_x, lit_y) = project_world_to_pixel(&cam_mats, lit_ref, width, height);
    let shadow_luma = avg_luma_in_box(&pixels_1, width, height, sh_x, sh_y, 2);
    let lit_luma = avg_luma_in_box(&pixels_1, width, height, lit_x, lit_y, 2);
    assert!(
        lit_luma > shadow_luma + 30.0,
        "HD-2D Sprite-Card must cast dark shadow on 3D ground: shadowed ({sh_x},{sh_y}) luma={shadow_luma:.1} vs lit ({lit_x},{lit_y}) luma={lit_luma:.1}"
    );

    let mut no_shadow_frame = frame.clone();
    no_shadow_frame.sprite_cards[0].cast_shadows = false;
    pipeline
        .render_offscreen(&device, registry, &no_shadow_frame, &target)
        .expect("render AC-1 shadow A/B control");
    let no_shadow_pixels = target
        .readback_rgba8(&device)
        .expect("readback AC-1 shadow A/B control");
    let no_shadow_luma = avg_luma_in_box(&no_shadow_pixels, width, height, sh_x, sh_y, 2);
    assert!(
        no_shadow_luma >= shadow_luma + 20.0,
        "disabling cast_shadows on HD-2D Sprite-Card must lift shadow hit luma by >= 20 (with_shadow={shadow_luma:.1}, without_shadow={no_shadow_luma:.1})"
    );

    // (f) Semi-transparent blue 3D quad blends visibly over background ground.
    let (gl_x, gl_y) =
        project_world_to_pixel(&cam_mats, Vec3::new(-0.15, 0.95, 1.5), width, height);
    let gl_rgb = avg_rgb_in_box(&pixels_1, width, height, gl_x, gl_y, 2);
    assert!(
        gl_rgb[2] > gl_rgb[0] + 25.0 && gl_rgb[0] > 15.0,
        "translucent blue quad at ({gl_x},{gl_y}) must blend foreground blue with background: {gl_rgb:?}"
    );

    // (g) HUD 9-slice panel border/interior AND crisp glyphon text inside top-left HUD bar.
    let hud_border_px = rgba_pixel_at(&pixels_1, width, 7, 7);
    assert!(
        hud_border_px[0] > 160 && hud_border_px[1] > 120,
        "HUD 9-slice gold border must render at (7, 7): {hud_border_px:?}"
    );
    let hud_text_bright_px =
        count_matching_pixels(&pixels_1, width, 10, 10, 166, 46, |[r, g, b, _]| {
            r > 180 && g > 170 && b > 80
        });
    assert!(
        hud_text_bright_px > 40,
        "crisp glyphon HUD text ('HP 100/100' / 'TETHYS V1') must render inside HUD bar (got {hud_text_bright_px} bright pixels)"
    );

    // 7. Auxiliary GPU skinning deformation check: re-render with bind pose and verify pixels
    //    around the skinned character's upper torso visibly differ!
    let mut bind_frame = frame.clone();
    bind_frame.joint_palettes = scene.bind_palette;
    pipeline
        .render_offscreen(&device, registry, &bind_frame, &target)
        .expect("render AC-1 bind pose check");
    let bind_pixels = target
        .readback_rgba8(&device)
        .expect("readback AC-1 bind pose");

    let (hero_x, hero_y) =
        project_world_to_pixel(&cam_mats, Vec3::new(-2.1, 1.6, -0.3), width, height);
    let mut changed_hero_pixels = 0_u32;
    let hx0 = hero_x.saturating_sub(28);
    let hy0 = hero_y.saturating_sub(24);
    let hx1 = (hero_x + 28).min(width);
    let hy1 = (hero_y + 24).min(height);
    for y in hy0..hy1 {
        for x in hx0..hx1 {
            let p_posed = rgba_pixel_at(&pixels_1, width, x, y);
            let p_bind = rgba_pixel_at(&bind_pixels, width, x, y);
            let diff = (i32::from(p_posed[0]) - i32::from(p_bind[0])).abs()
                + (i32::from(p_posed[1]) - i32::from(p_bind[1])).abs()
                + (i32::from(p_posed[2]) - i32::from(p_bind[2])).abs();
            if diff > 30 {
                changed_hero_pixels += 1;
            }
        }
    }
    assert!(
        changed_hero_pixels > 25,
        "GPU skeletal skinning pose must visibly deform character vs bind pose (only {changed_hero_pixels} pixels changed)"
    );

    let validation_err = pollster::block_on(device.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error in AC-1: {validation_err:?}"
    );
}

#[test]
fn ac2_pure2d_pixel_perfect_ortho_and_dual_format_256_byte_identity() {
    let Some((_lavapipe_guard, device)) = acquire_lavapipe_device() else {
        return;
    };
    device
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);

    let mut pipeline = ForwardPlusPipeline::new(&device, wgpu::TextureFormat::Rgba8Unorm)
        .expect("init ForwardPlusPipeline");
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

    // Part A: Pure2D pixel-perfect snapping under simultaneous fractional camera + sprite offsets.
    let width = 64_u32;
    let height = 64_u32;
    let ppu = 16.0_f32;
    let palette: [[u8; 4]; 4] = [
        [240, 32, 48, 255],
        [24, 200, 72, 255],
        [36, 96, 248, 255],
        [250, 220, 40, 255],
    ];
    let mut sprite_rgba = Vec::with_capacity(8 * 8 * 4);
    for y in 0..8_usize {
        for x in 0..8_usize {
            let color = if x == 0 || x == 7 || y == 0 || y == 7 {
                palette[3]
            } else {
                palette[(x + y) % 3]
            };
            sprite_rgba.extend_from_slice(&color);
        }
    }
    let sprite_tex = registry
        .upload_rgba8_texture(
            device.device(),
            device.queue(),
            "ac2-pixel-art-8x8",
            8,
            8,
            &sprite_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Linear, // Deliberately Linear to prove Pure2D enforces Nearest!
        )
        .expect("upload 8x8 pixel-art sprite");

    let cam_a =
        RenderCamera::orthographic_2d([-0.29 / ppu, 0.29 / ppu], 10.0, 4.0, ppu, 0.1, 50.0, true);
    let mut frame_a = make_empty_frame(WorldProfile::Pure2D, [width as f32, height as f32], cam_a);
    frame_a.environment.clear_color = [0.0, 0.0, 0.0, 1.0];
    // Attach directional + punctual lights to verify Pure2D STILL culls shadow & cluster passes!
    frame_a.directional_light = Some(DirectionalLight::default());
    frame_a.punctual_lights.push(PunctualLight {
        id: 77,
        priority: 1,
        position: [0.0, 0.0, 2.0],
        color: [1.0, 1.0, 1.0],
        intensity: 10.0,
        range: 10.0,
        kind: PunctualLightKind::Point,
    });
    frame_a.sprite_cards.push(SpriteCardInstance {
        sort_id: 1,
        world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
            0.37 / ppu,
            -0.37 / ppu,
            0.0,
        ))),
        size: [8.0 / ppu, 8.0 / ppu],
        pivot: [0.5, 0.5],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        albedo_texture: sprite_tex,
        alpha_mode: AlphaMode::Opaque,
        pixel_perfect: true,
        lit: true,
        ..SpriteCardInstance::default()
    });

    let target_a = OffscreenTarget::new(&device, width, height, wgpu::TextureFormat::Rgba8Unorm)
        .expect("target 64x64");
    let counters_a = pipeline
        .render_offscreen(&device, &registry, &frame_a, &target_a)
        .expect("render Pure2D pixel-perfect");
    assert_eq!(counters_a.culled_passes, 2);
    assert!(
        pipeline
            .last_culled_pass_names()
            .iter()
            .any(|p| p == PASS_CSM_SHADOW),
        "Pure2D must cull csm_shadow_pass"
    );
    assert!(
        pipeline
            .last_culled_pass_names()
            .iter()
            .any(|p| p == PASS_CLUSTER_LIGHT_CULL),
        "Pure2D must cull cluster_light_cull_pass"
    );

    let pixels_a = target_a.readback_rgba8(&device).expect("readback Part A");
    maybe_dump_png("ac2_pure2d_pixel_perfect", width, height, &pixels_a);

    let mut min_x = width;
    let mut max_x = 0_u32;
    let mut min_y = height;
    let mut max_y = 0_u32;
    let mut sprite_pixel_count = 0_u32;
    for y in 0..height {
        for x in 0..width {
            let px = rgba_pixel_at(&pixels_a, width, x, y);
            if px == [0, 0, 0, 255] {
                continue;
            }
            assert!(
                palette.contains(&px),
                "pixel ({x},{y}) = {px:?} is a blurred/intermediate color not in exact source palette!"
            );
            sprite_pixel_count += 1;
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    assert_eq!(
        sprite_pixel_count, 64,
        "8x8 pixel-perfect sprite must occupy exactly 64 pixels"
    );
    assert_eq!(max_x - min_x + 1, 8, "sprite width must be exactly 8 px");
    assert_eq!(max_y - min_y + 1, 8, "sprite height must be exactly 8 px");

    // Verify exact 1:1 texel layout inside the snapped 8x8 bounding box.
    for ly in 0..8_u32 {
        for lx in 0..8_u32 {
            let expected =
                &sprite_rgba[((ly * 8 + lx) * 4) as usize..((ly * 8 + lx) * 4 + 4) as usize];
            let actual = rgba_pixel_at(&pixels_a, width, min_x + lx, min_y + ly);
            assert_eq!(
                actual, expected,
                "exact texel mismatch at local ({lx},{ly})"
            );
        }
    }

    // Part B: Dual-format 256-value `0..=255` identity on BOTH `Rgba8Unorm` and `Rgba8UnormSrgb`.
    let ramp_w = 256_u32;
    let ramp_h = 4_u32;
    let mut ramp_rgba = Vec::with_capacity((ramp_w * ramp_h * 4) as usize);
    for _row in 0..ramp_h {
        for i in 0_u32..256 {
            let r = i as u8;
            let g = (255 - i) as u8;
            let b = ((i * 53 + 17) & 0xFF) as u8;
            ramp_rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
    let ramp_tex = registry
        .upload_rgba8_texture(
            device.device(),
            device.queue(),
            "ac2-256-ramp",
            ramp_w,
            ramp_h,
            &ramp_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload 256x4 ramp");

    let cam_b = RenderCamera::orthographic_2d([0.0, 0.0], 10.0, 4.0, ppu, 0.1, 50.0, true);
    let mut frame_b = make_empty_frame(WorldProfile::Pure2D, [ramp_w as f32, ramp_h as f32], cam_b);
    frame_b.environment.clear_color = [0.0, 0.0, 0.0, 1.0];
    frame_b.sprite_cards.push(SpriteCardInstance {
        sort_id: 2,
        world_transform: GlobalTransform3D::IDENTITY,
        size: [ramp_w as f32 / ppu, ramp_h as f32 / ppu],
        pivot: [0.5, 0.5],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        albedo_texture: ramp_tex,
        alpha_mode: AlphaMode::Opaque,
        pixel_perfect: true,
        lit: true,
        ..SpriteCardInstance::default()
    });

    pipeline.on_surface_resize();
    for fmt in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ] {
        let target_b =
            OffscreenTarget::new(&device, ramp_w, ramp_h, fmt).expect("create 256x4 target");
        let counters_b = pipeline
            .render_offscreen(&device, &registry, &frame_b, &target_b)
            .expect("render 256-value identity ramp");
        assert_eq!(counters_b.culled_passes, 2);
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

        let out_bytes = target_b.readback_rgba8(&device).expect("readback ramp");
        for x in 0..ramp_w {
            let expected_r = x as u8;
            let expected_g = (255 - x) as u8;
            let expected_b = ((x * 53 + 17) & 0xFF) as u8;
            let actual = rgba_pixel_at(&out_bytes, ramp_w, x, 2);
            assert_eq!(
                actual,
                [expected_r, expected_g, expected_b, 255],
                "Pure2D 0-byte-delta mismatch on {fmt:?} at ramp x={x}"
            );
        }
    }

    let validation_err = pollster::block_on(device.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error in AC-2: {validation_err:?}"
    );
}

#[test]
fn ac3_multi_skeleton_slicing_and_static_mesh_safety() {
    let Some((_lavapipe_guard, device)) = acquire_lavapipe_device() else {
        return;
    };
    device
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 256_u32;
    let height = 144_u32;
    let target = OffscreenTarget::new(&device, width, height, wgpu::TextureFormat::Rgba8Unorm)
        .expect("offscreen target");
    let mut pipeline = ForwardPlusPipeline::new(&device, target.format()).expect("pipeline");
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

    let (skel_mesh_cooked, skeleton, root_bind, _child_bind) = build_skinned_two_bone_character();
    let skel_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "fm1-skinned",
            &skel_mesh_cooked,
        )
        .expect("upload skinned mesh");
    let static_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "fm1-static-cube",
            &build_static_cube_mesh(0.45),
        )
        .expect("upload static cube");

    let red_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [1.0, 0.02, 0.02, 1.0],
            emissive_color: [0.6, 0.0, 0.0],
            ..RenderMaterial::default()
        })
        .expect("red mat");
    let blue_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.02, 0.05, 1.0, 1.0],
            emissive_color: [0.0, 0.0, 0.6],
            ..RenderMaterial::default()
        })
        .expect("blue mat");
    let yellow_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [1.0, 0.95, 0.02, 1.0],
            emissive_color: [0.6, 0.55, 0.0],
            ..RenderMaterial::default()
        })
        .expect("yellow mat");

    // Left hero bends strongly LEFT (+60 deg around Z -> upper torso shifts toward -X).
    // Right hero bends strongly RIGHT (-60 deg around Z -> upper torso shifts toward +X).
    let left_child = Mat4::from_scale_rotation_translation(
        Vec3::ONE,
        Quat::from_rotation_z(60.0_f32.to_radians()),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let right_child = Mat4::from_scale_rotation_translation(
        Vec3::ONE,
        Quat::from_rotation_z(-60.0_f32.to_radians()),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let left_palette =
        compute_skinning_matrices(&skeleton, &[root_bind, left_child]).expect("left palette");
    let right_palette =
        compute_skinning_matrices(&skeleton, &[root_bind, right_child]).expect("right palette");

    let mut combined_palettes = Vec::with_capacity(4);
    combined_palettes.extend_from_slice(&left_palette);
    combined_palettes.extend_from_slice(&right_palette);

    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::full_3d())
        .build()
        .expect("build sim");
    let e_left = spawn_entity_at(
        &mut sim,
        "hero_left",
        Transform3D::from_translation(Vec3::new(-2.0, 0.0, 0.0)),
    );
    let e_right = spawn_entity_at(
        &mut sim,
        "hero_right",
        Transform3D::from_translation(Vec3::new(2.0, 0.0, 0.0)),
    );
    let e_static = spawn_entity_at(
        &mut sim,
        "static_center",
        Transform3D::from_translation(Vec3::new(0.0, 1.2, 0.0)),
    );

    let camera = RenderCamera {
        position: [0.0, 1.4, 7.5],
        target: [0.0, 1.1, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 40.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: FRAC_PI_4,
        },
    };
    let cam_mats = camera
        .compute_camera_matrices([width, height], WorldProfile::Full3D)
        .expect("cam mats");

    let mut aux = PresentationAuxInputs {
        camera,
        environment: RenderEnvironment {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.4,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        },
        joint_palettes: combined_palettes,
        ..PresentationAuxInputs::default()
    };
    aux.mesh_handles.insert(e_left, skel_mesh);
    aux.material_handles.insert(e_left, red_mat);
    aux.animation_poses.insert(
        e_left,
        AnimationPoseRef {
            clip_hash: 1,
            normalized_time: 0.0,
            joint_palette_offset: 0,
            joint_count: 2,
        },
    );

    aux.mesh_handles.insert(e_right, skel_mesh);
    aux.material_handles.insert(e_right, blue_mat);
    aux.animation_poses.insert(
        e_right,
        AnimationPoseRef {
            clip_hash: 2,
            normalized_time: 0.0,
            joint_palette_offset: 2,
            joint_count: 2,
        },
    );

    aux.mesh_handles.insert(e_static, static_mesh);
    aux.material_handles.insert(e_static, yellow_mat);

    let mut extractor = PresentationExtractor::new();
    let frame = extractor
        .extract_with_aux(&sim, 1.0, &aux)
        .expect("extract");

    pipeline
        .render_offscreen(&device, &registry, &frame, &target)
        .expect("render multi-skeleton + static");
    let pixels = target.readback_rgba8(&device).expect("readback");

    // Left bent upper tip sits around (-2.0 - 0.8 * sin(60°), 1.0 + 0.8 * cos(60°), 0) ≈ (-2.69, 1.4, 0)
    let (lt_x, lt_y) = project_world_to_pixel(&cam_mats, Vec3::new(-2.69, 1.4, 0.0), width, height);
    let left_tip_rgb = avg_rgb_in_box(&pixels, width, height, lt_x, lt_y, 2);
    assert!(
        left_tip_rgb[0] > 120.0
            && left_tip_rgb[2] < 80.0
            && left_tip_rgb[0] > left_tip_rgb[2] + 100.0,
        "left skinned character bent tip must render red at ({lt_x},{lt_y}): {left_tip_rgb:?}"
    );
    // Opposite (+X) side of left hero must remain dark background (no collision with right pose!).
    let (lo_x, lo_y) = project_world_to_pixel(&cam_mats, Vec3::new(-1.31, 1.4, 0.0), width, height);
    let left_opp_rgb = avg_rgb_in_box(&pixels, width, height, lo_x, lo_y, 1);
    assert!(
        left_opp_rgb[0] < 20.0,
        "opposite side of left hero must remain background (got {left_opp_rgb:?})"
    );

    // Right bent upper tip sits around (+2.69, 1.4, 0)
    let (rt_x, rt_y) = project_world_to_pixel(&cam_mats, Vec3::new(2.69, 1.4, 0.0), width, height);
    let right_tip_rgb = avg_rgb_in_box(&pixels, width, height, rt_x, rt_y, 2);
    assert!(
        right_tip_rgb[2] > 120.0 && right_tip_rgb[2] > right_tip_rgb[0] + 80.0,
        "right skinned character bent tip must render blue at ({rt_x},{rt_y}): {right_tip_rgb:?}"
    );

    // Static unskinned cube at (0, 1.2, 0) must render brightly yellow (never collapsed to origin!).
    let (st_x, st_y) = project_world_to_pixel(&cam_mats, Vec3::new(0.0, 1.2, 0.0), width, height);
    let static_rgb = avg_rgb_in_box(&pixels, width, height, st_x, st_y, 2);
    assert!(
        static_rgb[0] > 140.0
            && static_rgb[1] > 130.0
            && static_rgb[0] > static_rgb[2] + 80.0
            && static_rgb[1] > static_rgb[2] + 80.0,
        "static unskinned mesh must render brightly at world transform ({st_x},{st_y}): {static_rgb:?}"
    );

    let validation_err = pollster::block_on(device.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error in Failure-Mode Test 1: {validation_err:?}"
    );
}

#[test]
fn ac3_cluster_overflow_spot_culling_and_n_to_0_ghost_light_guard() {
    let Some((_lavapipe_guard, device)) = acquire_lavapipe_device() else {
        return;
    };
    device
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 160_u32;
    let height = 90_u32;
    let target = OffscreenTarget::new(&device, width, height, wgpu::TextureFormat::Rgba8Unorm)
        .expect("offscreen target");
    let mut pipeline = ForwardPlusPipeline::new(&device, target.format()).expect("pipeline");
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

    let wall_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "fm2-wall",
            &build_vertical_quad_mesh(6.0, 4.0),
        )
        .expect("upload wall");
    let white_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.95, 0.95, 0.95, 1.0],
            roughness: 0.7,
            metallic: 0.0,
            ..RenderMaterial::default()
        })
        .expect("white mat");

    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::full_3d())
        .build()
        .expect("sim");
    let e_wall = spawn_entity_at(&mut sim, "wall", Transform3D::IDENTITY);

    let camera = RenderCamera {
        position: [0.0, 0.0, 5.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 30.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: FRAC_PI_4,
        },
    };

    // Frame 1: 80 overlapping point & spot lights illuminating the center cluster (> 64 capacity!).
    let mut lights = Vec::with_capacity(80);
    for i in 0..68_u64 {
        lights.push(PunctualLight {
            id: i + 1,
            priority: 10,
            position: [0.0, 0.0, 1.2],
            color: [0.08, 0.05, 0.02],
            intensity: 0.5,
            range: 3.5,
            kind: PunctualLightKind::Point,
        });
    }
    for i in 0..12_u64 {
        lights.push(PunctualLight {
            id: 100 + i,
            priority: 5,
            position: [0.0, 0.0, 1.6],
            color: [0.02, 0.06, 0.12],
            intensity: 0.6,
            range: 4.0,
            kind: PunctualLightKind::Spot {
                direction: [0.0, 0.0, -1.0],
                inner_cone_cos: 0.90,
                outer_cone_cos: 0.75,
            },
        });
    }

    let mut aux = PresentationAuxInputs {
        camera,
        environment: RenderEnvironment {
            ambient_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        },
        directional_light: None,
        punctual_lights: lights,
        ..PresentationAuxInputs::default()
    };
    aux.mesh_handles.insert(e_wall, wall_mesh);
    aux.material_handles.insert(e_wall, white_mat);

    let mut extractor = PresentationExtractor::new();
    let frame_lit = extractor
        .extract_with_aux(&sim, 1.0, &aux)
        .expect("extract lit frame");

    let counters_1 = pipeline
        .render_offscreen(&device, &registry, &frame_lit, &target)
        .expect("render 80-light frame 1");
    let pixels_1 = target.readback_rgba8(&device).expect("readback frame 1");
    let digest_1 = blake3_rgba8_digest(&pixels_1);

    assert_eq!(
        counters_1.cluster_light_overflows, None,
        "render_offscreen must NEVER perform synchronous overflow readback"
    );

    // Opt-in diagnostic readback must report overflow_count > 0 for 80 overlapping lights.
    let overflow_count = pipeline
        .read_cluster_overflow_count(&device)
        .expect("opt-in overflow readback");
    assert!(
        overflow_count > 0,
        "80 overlapping lights in one cluster must report overflow_count > 0 (got 0)"
    );

    // Second identical render must be bit-exact deterministic (zero atomic flicker!).
    pipeline
        .render_offscreen(&device, &registry, &frame_lit, &target)
        .expect("render 80-light frame 2");
    let pixels_2 = target.readback_rgba8(&device).expect("readback frame 2");
    let digest_2 = blake3_rgba8_digest(&pixels_2);
    assert_eq!(
        digest_1, digest_2,
        "cluster overflow must be bit-exact deterministic with zero flicker"
    );

    let center_lit = avg_luma_in_box(&pixels_1, width, height, width / 2, height / 2, 3);
    assert!(
        center_lit > 60.0,
        "80 overlapping lights must brightly illuminate center wall (luma={center_lit:.1})"
    );

    // Frame 2 (on the SAME ForwardPlusPipeline instance!): N -> 0 transition!
    let mut frame_zero = frame_lit.clone();
    frame_zero.punctual_lights.clear();
    let counters_zero = pipeline
        .render_offscreen(&device, &registry, &frame_zero, &target)
        .expect("render 0-light transition frame");
    assert!(
        pipeline
            .last_culled_pass_names()
            .iter()
            .any(|p| p == PASS_CLUSTER_LIGHT_CULL),
        "N -> 0 light transition must cull cluster_light_cull_pass"
    );
    assert!(
        !pipeline
            .last_executed_pass_names()
            .iter()
            .any(|p| p == PASS_CLUSTER_LIGHT_CULL)
    );
    assert_eq!(counters_zero.cluster_light_overflows, None);

    let pixels_zero = target.readback_rgba8(&device).expect("readback 0-light");
    let center_dark = avg_luma_in_box(&pixels_zero, width, height, width / 2, height / 2, 10);
    assert!(
        center_dark < 1.0,
        "N -> 0 transition must drop to ambient-only darkness with zero stale ghost lights (got luma={center_dark:.2})"
    );

    let validation_err = pollster::block_on(device.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error in Failure-Mode Test 2: {validation_err:?}"
    );
}

#[test]
fn ac3_csm_rotation_stability_backlit_sprite_shadow_and_none_light_skip() {
    let Some((_lavapipe_guard, device)) = acquire_lavapipe_device() else {
        return;
    };
    device
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 200_u32;
    let height = 120_u32;
    let target = OffscreenTarget::new(&device, width, height, wgpu::TextureFormat::Rgba8Unorm)
        .expect("offscreen target");
    let mut pipeline = ForwardPlusPipeline::new(&device, target.format()).expect("pipeline");
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

    let ground_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "fm3-ground",
            &build_ground_plane_mesh(12.0, 12.0),
        )
        .expect("upload ground");
    let ground_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.75, 0.75, 0.75, 1.0],
            roughness: 0.65,
            metallic: 0.0,
            cast_shadows: false,
            receive_shadows: true,
            ..RenderMaterial::default()
        })
        .expect("ground mat");

    // 16x16 cutout sprite: outer 4px border transparent (alpha=0), inner 8x8 square opaque!
    let mut cutout_rgba = vec![0_u8; 16 * 16 * 4];
    for y in 0..16_u32 {
        for x in 0..16_u32 {
            let idx = ((y * 16 + x) * 4) as usize;
            if (4..12).contains(&x) && (4..12).contains(&y) {
                cutout_rgba[idx..idx + 4].copy_from_slice(&[200, 190, 180, 255]);
            } else {
                cutout_rgba[idx..idx + 4].copy_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    let cutout_tex = registry
        .upload_rgba8_texture(
            device.device(),
            device.queue(),
            "fm3-cutout",
            16,
            16,
            &cutout_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload cutout tex");

    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::full_3d())
        .build()
        .expect("sim");
    let e_ground = spawn_entity_at(&mut sim, "ground", Transform3D::IDENTITY);

    // Directional light travels toward (+Z, -Y) — entering the BACK (-Z) face of the sprite
    // facing +Z, so the sprite is strictly BACKLIT!
    let light_dir = Vec3::new(0.0, -FRAC_1_SQRT_2, FRAC_1_SQRT_2).normalize();
    let base_cam = RenderCamera {
        position: [0.0, 4.5, 6.5],
        target: [0.0, 0.0, 0.5],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 45.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: FRAC_PI_4,
        },
    };

    let mut aux = PresentationAuxInputs {
        camera: base_cam,
        environment: RenderEnvironment {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.12,
            clear_color: [0.05, 0.05, 0.08, 1.0],
        },
        directional_light: Some(DirectionalLight {
            direction: light_dir.to_array(),
            color: [1.0, 1.0, 1.0],
            intensity: 2.4,
            cast_shadows: true,
            cascade_count: Some(4),
            shadow_map_size: 1024,
            caster_near_margin: 15.0,
            normal_bias: 0.01,
            constant_bias: 0.0005,
        }),
        sprite_cards: vec![SpriteCardInstance {
            sort_id: 1,
            // Sprite centered at (0, 1.0, -1.0), size 2.4 x 2.4, facing +Z (backlit by +Z light).
            world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                0.0, 1.0, -1.0,
            ))),
            size: [2.4, 2.4],
            pivot: [0.5, 0.5],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            albedo_texture: cutout_tex,
            alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
            billboard: BillboardMode::None,
            cast_shadows: true,
            receive_shadows: false,
            lit: true,
            ..SpriteCardInstance::default()
        }],
        ..PresentationAuxInputs::default()
    };
    aux.mesh_handles.insert(e_ground, ground_mesh);
    aux.material_handles.insert(e_ground, ground_mat);

    let mut extractor = PresentationExtractor::new();
    let frame_1 = extractor
        .extract_with_aux(&sim, 1.0, &aux)
        .expect("extract frame 1");

    // Frame 1: Backlit sprite casts cutout shadow onto y = 0 at z = -1.0 + 1.0 = 0.0!
    // Opaque center projects to x in [-0.6, 0.6], z in [-0.6, 0.6].
    // Transparent side border (x = +0.95) projects to (0.95, 0.0, 0.0) and MUST stay lit!
    pipeline
        .render_offscreen(&device, &registry, &frame_1, &target)
        .expect("render backlit sprite shadow");
    let pixels_1 = target.readback_rgba8(&device).expect("readback frame 1");
    maybe_dump_png("ac3_csm_backlit_shadow", width, height, &pixels_1);
    let cam_mats_1 = base_cam
        .compute_camera_matrices([width, height], WorldProfile::Full3D)
        .expect("cam mats 1");

    let (sh_x, sh_y) = project_world_to_pixel(&cam_mats_1, Vec3::new(0.0, 0.0, 0.0), width, height);
    let (border_x, border_y) =
        project_world_to_pixel(&cam_mats_1, Vec3::new(0.95, 0.0, 0.0), width, height);
    let (lit_x, lit_y) =
        project_world_to_pixel(&cam_mats_1, Vec3::new(2.5, 0.0, 0.0), width, height);

    let shadow_luma_1 = avg_luma_in_box(&pixels_1, width, height, sh_x, sh_y, 2);
    let border_luma_1 = avg_luma_in_box(&pixels_1, width, height, border_x, border_y, 1);
    let lit_luma_1 = avg_luma_in_box(&pixels_1, width, height, lit_x, lit_y, 2);
    assert!(
        lit_luma_1 > shadow_luma_1 + 45.0,
        "backlit Sprite-Card must cast dark shadow onto ground (shadow={shadow_luma_1:.1}, lit={lit_luma_1:.1})"
    );
    assert!(
        border_luma_1 > shadow_luma_1 + 40.0,
        "transparent Sprite-Card border must NOT cast a solid rectangle shadow (border={border_luma_1:.1}, shadow={shadow_luma_1:.1})"
    );

    // Frame 2: Evaluate CSM rotation stability across multiple small camera yaw rotations
    // (0.0°, +1.0°, +2.5°), sampling a dense world-space grid across BOTH shadow interior and
    // shadow edges to verify shadowed-area ratio and world-space edge boundaries stay tightly
    // bounded under texel-snapped cascade matrices.
    let measure_shadow_footprint = |pixels: &[u8], cam_mats: &CameraMatrices, threshold: f32| {
        let grid_n = 21_u32;
        let mut shadowed_count = 0_u32;
        for iz in 0..grid_n {
            let wz = -1.0 + (iz as f32) * 0.1;
            for ix in 0..grid_n {
                let wx = -1.0 + (ix as f32) * 0.1;
                let (px, py) =
                    project_world_to_pixel(cam_mats, Vec3::new(wx, 0.0, wz), width, height);
                let [r, g, b, _] = rgba_pixel_at(pixels, width, px, py);
                let luma = 0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b);
                if luma < threshold {
                    shadowed_count += 1;
                }
            }
        }
        let area_ratio = (shadowed_count as f32) / ((grid_n * grid_n) as f32);

        // Fine 1D world-space edge probes along z = 0.0 and x = 0.0 (step = 0.05 world units).
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for i in 0..=40_u32 {
            let coord = -1.0 + (i as f32) * 0.05;
            let (px_x, py_x) =
                project_world_to_pixel(cam_mats, Vec3::new(coord, 0.0, 0.0), width, height);
            let [rx, gx, bx, _] = rgba_pixel_at(pixels, width, px_x, py_x);
            let luma_x = 0.2126 * f32::from(rx) + 0.7152 * f32::from(gx) + 0.0722 * f32::from(bx);
            if luma_x < threshold {
                min_x = min_x.min(coord);
                max_x = max_x.max(coord);
            }

            let (px_z, py_z) =
                project_world_to_pixel(cam_mats, Vec3::new(0.0, 0.0, coord), width, height);
            let [rz, gz, bz, _] = rgba_pixel_at(pixels, width, px_z, py_z);
            let luma_z = 0.2126 * f32::from(rz) + 0.7152 * f32::from(gz) + 0.0722 * f32::from(bz);
            if luma_z < threshold {
                min_z = min_z.min(coord);
                max_z = max_z.max(coord);
            }
        }
        (shadowed_count, area_ratio, [min_x, max_x, min_z, max_z])
    };

    let base_threshold = 0.5 * (shadow_luma_1 + lit_luma_1);
    let (base_count, base_area_ratio, base_edges) =
        measure_shadow_footprint(&pixels_1, &cam_mats_1, base_threshold);
    assert!(
        (0.24..=0.50).contains(&base_area_ratio),
        "baseline shadow area ratio on 2x2 ground grid must match ~1.2x1.2 cutout footprint (got {base_area_ratio:.3}, count={base_count})"
    );
    assert!(
        (-0.75..=-0.45).contains(&base_edges[0])
            && (0.45..=0.75).contains(&base_edges[1])
            && (-0.75..=-0.45).contains(&base_edges[2])
            && (0.45..=0.75).contains(&base_edges[3]),
        "baseline world-space shadow edges must match theoretical [-0.6, 0.6]x[-0.6, 0.6] footprint: {base_edges:?}"
    );

    let base_offset = Vec3::from_array(base_cam.position) - Vec3::from_array(base_cam.target);
    for yaw_deg in [1.0_f32, 2.5_f32] {
        let rotated_pos = Vec3::from_array(base_cam.target)
            + Quat::from_rotation_y(yaw_deg.to_radians()) * base_offset;
        let rotated_cam = RenderCamera {
            position: rotated_pos.to_array(),
            ..base_cam
        };
        let mut frame_rot = frame_1.clone();
        frame_rot.camera = rotated_cam;
        pipeline
            .render_offscreen(&device, &registry, &frame_rot, &target)
            .expect("render yaw CSM stability frame");
        let pixels_rot = target.readback_rgba8(&device).expect("readback rot");
        let cam_mats_rot = rotated_cam
            .compute_camera_matrices([width, height], WorldProfile::Full3D)
            .expect("cam mats rot");
        let (rsh_x, rsh_y) =
            project_world_to_pixel(&cam_mats_rot, Vec3::new(0.0, 0.0, 0.0), width, height);
        let (rlit_x, rlit_y) =
            project_world_to_pixel(&cam_mats_rot, Vec3::new(2.5, 0.0, 0.0), width, height);
        let shadow_luma_rot = avg_luma_in_box(&pixels_rot, width, height, rsh_x, rsh_y, 2);
        let lit_luma_rot = avg_luma_in_box(&pixels_rot, width, height, rlit_x, rlit_y, 2);
        assert!(
            lit_luma_rot > shadow_luma_rot + 45.0,
            "CSM shadow must stay stably anchored at +{yaw_deg} deg yaw (shadow={shadow_luma_rot:.1}, lit={lit_luma_rot:.1})"
        );
        assert!(
            (shadow_luma_rot - shadow_luma_1).abs() < 12.0,
            "CSM shadow center luma must stay bounded at +{yaw_deg} deg yaw ({shadow_luma_1:.1} vs {shadow_luma_rot:.1})"
        );

        let rot_threshold = 0.5 * (shadow_luma_rot + lit_luma_rot);
        let (rot_count, rot_area_ratio, rot_edges) =
            measure_shadow_footprint(&pixels_rot, &cam_mats_rot, rot_threshold);
        assert!(
            (rot_area_ratio - base_area_ratio).abs() <= 0.06,
            "CSM shadow area ratio must stay tightly bounded at +{yaw_deg} deg yaw (base={base_area_ratio:.3} [{base_count}], rot={rot_area_ratio:.3} [{rot_count}])"
        );
        for (axis, (base_e, rot_e)) in ["min_x", "max_x", "min_z", "max_z"]
            .into_iter()
            .zip(base_edges.into_iter().zip(rot_edges))
        {
            assert!(
                (rot_e - base_e).abs() <= 0.12,
                "CSM shadow world-space edge {axis} drifted too far at +{yaw_deg} deg yaw (base={base_e:.2}, rot={rot_e:.2})"
            );
        }
    }

    // Frame 3: directional_light: None -> csm_shadow_pass culled cleanly, 4-layer dummy bound, zero errors!
    let mut frame_none = frame_1.clone();
    frame_none.directional_light = None;
    pipeline
        .render_offscreen(&device, &registry, &frame_none, &target)
        .expect("render directional_light: None");
    assert!(
        pipeline
            .last_culled_pass_names()
            .iter()
            .any(|p| p == PASS_CSM_SHADOW),
        "directional_light: None must cull csm_shadow_pass"
    );
    let pixels_none = target
        .readback_rgba8(&device)
        .expect("readback directional_light: None");
    let shadow_luma_none = avg_luma_in_box(&pixels_none, width, height, sh_x, sh_y, 2);
    let lit_luma_none = avg_luma_in_box(&pixels_none, width, height, lit_x, lit_y, 2);
    assert!(
        (shadow_luma_none - lit_luma_none).abs() < 4.0,
        "with directional_light: None, shadow must disappear cleanly ({shadow_luma_none:.1} vs {lit_luma_none:.1})"
    );

    // Frame 4: Active directional_light with cast_shadows: false + shadow-casting sprite ->
    // csm_shadow_pass is culled, ground is brightly lit by the sun, and would-be shadow spot
    // matches lit reference luma (proves directional_shadow_enabled == 0 + 4-layer D2Array dummy).
    let mut frame_no_shadow = frame_1.clone();
    if let Some(dir_light) = frame_no_shadow.directional_light.as_mut() {
        dir_light.cast_shadows = false;
    }
    pipeline
        .render_offscreen(&device, &registry, &frame_no_shadow, &target)
        .expect("render active directional_light with cast_shadows: false");
    assert!(
        pipeline
            .last_culled_pass_names()
            .iter()
            .any(|p| p == PASS_CSM_SHADOW),
        "directional_light with cast_shadows: false must cull csm_shadow_pass"
    );
    let pixels_no_shadow = target
        .readback_rgba8(&device)
        .expect("readback cast_shadows: false");
    let shadow_luma_no_shadow = avg_luma_in_box(&pixels_no_shadow, width, height, sh_x, sh_y, 2);
    let lit_luma_no_shadow = avg_luma_in_box(&pixels_no_shadow, width, height, lit_x, lit_y, 2);
    assert!(
        lit_luma_no_shadow > lit_luma_none + 45.0,
        "active directional light with cast_shadows: false must brightly light ground vs ambient-only None (sun={lit_luma_no_shadow:.1}, none={lit_luma_none:.1})"
    );
    assert!(
        (shadow_luma_no_shadow - lit_luma_no_shadow).abs() < 4.0,
        "with directional_light cast_shadows: false, would-be shadow spot must match lit ground ({shadow_luma_no_shadow:.1} vs {lit_luma_no_shadow:.1})"
    );

    let validation_err = pollster::block_on(device.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error in Failure-Mode Test 3: {validation_err:?}"
    );
}

#[test]
fn ac3_unified_transparent_interleaving_3d_and_sprite() {
    let Some((_lavapipe_guard, device)) = acquire_lavapipe_device() else {
        return;
    };
    device
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 96_u32;
    let height = 96_u32;
    let target = OffscreenTarget::new(&device, width, height, wgpu::TextureFormat::Rgba8Unorm)
        .expect("offscreen target");
    let mut pipeline = ForwardPlusPipeline::new(&device, target.format()).expect("pipeline");
    let mut registry = GpuResourceRegistry::new(device.device(), device.queue());

    let quad_mesh = registry
        .upload_mesh(
            device.device(),
            device.queue(),
            "fm4-red-quad",
            &build_vertical_quad_mesh(1.2, 1.2),
        )
        .expect("upload quad");
    let red_blend_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [1.0, 0.0, 0.0, 0.65],
            emissive_color: [0.2, 0.0, 0.0],
            alpha_mode: AlphaMode::Blend,
            double_sided: true,
            cast_shadows: false,
            receive_shadows: false,
            ..RenderMaterial::default()
        })
        .expect("red blend mat");

    let camera = RenderCamera {
        position: [0.0, 0.0, 5.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 20.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: PI / 3.0,
        },
    };

    let render_case = |pipeline: &mut ForwardPlusPipeline, mesh_z: f32, sprite_z: f32| -> [u8; 4] {
        let mut sim = SimWorld::builder()
            .profile(WorldProfileConfig::full_3d())
            .build()
            .expect("sim");
        let e_quad = spawn_entity_at(
            &mut sim,
            "red_3d_quad",
            Transform3D::from_translation(Vec3::new(0.0, 0.0, mesh_z)),
        );
        let mut aux = PresentationAuxInputs {
            camera,
            environment: RenderEnvironment {
                ambient_color: [1.0, 1.0, 1.0],
                ambient_intensity: 1.0,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            },
            sprite_cards: vec![SpriteCardInstance {
                sort_id: 1,
                world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                    0.0, 0.0, sprite_z,
                ))),
                size: [2.4, 2.4],
                pivot: [0.5, 0.5],
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                tint: [0.0, 0.0, 1.0, 0.65],
                emissive_factor: [0.0, 0.0, 0.0],
                alpha_mode: AlphaMode::Blend,
                billboard: BillboardMode::None,
                cast_shadows: false,
                receive_shadows: false,
                lit: false,
                ..SpriteCardInstance::default()
            }],
            ..PresentationAuxInputs::default()
        };
        aux.mesh_handles.insert(e_quad, quad_mesh);
        aux.material_handles.insert(e_quad, red_blend_mat);

        let mut extractor = PresentationExtractor::new();
        let frame = extractor
            .extract_with_aux(&sim, 1.0, &aux)
            .expect("extract");
        pipeline
            .render_offscreen(&device, &registry, &frame, &target)
            .expect("render blend case");
        let pixels = target.readback_rgba8(&device).expect("readback");
        rgba_pixel_at(&pixels, width, width / 2, height / 2)
    };

    // Case A: Red 3D mesh in front (z = +0.5) of Blue Sprite-Card (z = -0.5) -> red-dominant!
    let px_red_front = render_case(&mut pipeline, 0.5, -0.5);
    assert!(
        px_red_front[0] > px_red_front[2] + 30 && px_red_front[2] > 30,
        "Case A (red 3D mesh in front of blue sprite) must blend red-dominant: {px_red_front:?}"
    );

    // Case B: Blue Sprite-Card in front (z = +0.5) of Red 3D mesh (z = -0.5) -> blue-dominant!
    let px_blue_front = render_case(&mut pipeline, -0.5, 0.5);
    assert!(
        px_blue_front[2] > px_blue_front[0] + 30 && px_blue_front[0] > 30,
        "Case B (blue sprite in front of red 3D mesh) must flip to blue-dominant: {px_blue_front:?}"
    );

    let validation_err = pollster::block_on(device.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error in Failure-Mode Test 4: {validation_err:?}"
    );
}

#[test]
fn ac3_ui_hazards_scissor_reset_modal_occlusion_9slice_and_hidpi() {
    let Some((_lavapipe_guard, device)) = acquire_lavapipe_device() else {
        return;
    };
    device
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 320_u32;
    let height = 160_u32;
    let target = OffscreenTarget::new(&device, width, height, wgpu::TextureFormat::Rgba8Unorm)
        .expect("offscreen target");
    let mut pipeline = ForwardPlusPipeline::new(&device, target.format()).expect("pipeline");
    let registry = GpuResourceRegistry::new(device.device(), device.queue());

    let full = UiRect::new(0.0, 0.0, width as f32, height as f32, 0);
    let mut frame = make_empty_frame(
        WorldProfile::Pure2D,
        [width as f32, height as f32],
        RenderCamera::orthographic_2d([0.0, 0.0], 10.0, 4.0, 16.0, 0.1, 50.0, true),
    );
    frame.environment.clear_color = [0.02, 0.03, 0.08, 1.0];

    frame.ui_primitives = vec![
        // 1. QuadRun #1: bright red panel clipped to tiny top-left corner [0..32, 0..32]
        make_ui_primitive(
            "corner_panel",
            0,
            0,
            UiRect::new(0.0, 0.0, 56.0, 56.0, 0),
            UiRect::new(0.0, 0.0, 32.0, 32.0, 0),
            None,
        ),
        // 2a. TextRun #1 (visible): crisp green text OUTSIDE the corner clip (x=76, y=18)
        make_ui_primitive(
            "text_outside_clip",
            1,
            0,
            UiRect::new(76.0, 18.0, 110.0, 34.0, 0),
            full,
            Some(UiTextSpec {
                content: "SCISSOR".to_owned(),
                font_size: 18.0,
                wrap: false,
                ..UiTextSpec::default()
            }),
        ),
        // 2b. TextRun #1 (occluded): crisp green text inside the upcoming modal footprint
        make_ui_primitive(
            "text_under_modal",
            2,
            0,
            UiRect::new(192.0, 18.0, 110.0, 34.0, 0),
            full,
            Some(UiTextSpec {
                content: "HIDDEN".to_owned(),
                font_size: 18.0,
                wrap: false,
                ..UiTextSpec::default()
            }),
        ),
        // 3. QuadRun #2: opaque gray modal covering [184..312, 10..112] (higher Z = 10)
        make_ui_primitive(
            "modal_backdrop",
            3,
            10,
            UiRect::new(184.0, 10.0, 128.0, 102.0, 10),
            full,
            None,
        ),
        // 4. TextRun #2: bright white modal title on top of QuadRun #2 (Z = 10)
        make_ui_primitive(
            "modal_title",
            4,
            10,
            UiRect::new(194.0, 62.0, 112.0, 36.0, 10),
            full,
            Some(UiTextSpec {
                content: "MODAL".to_owned(),
                font_size: 18.0,
                wrap: false,
                ..UiTextSpec::default()
            }),
        ),
        // 5a. Out-of-bounds clip_rect widget (must skip with ZERO panic)
        make_ui_primitive(
            "oob_clip",
            5,
            20,
            UiRect::new(400.0, 400.0, 40.0, 40.0, 20),
            UiRect::new(400.0, 400.0, 40.0, 40.0, 20),
            None,
        ),
        // 5b. Zero-area clip_rect widget (must skip with ZERO panic)
        make_ui_primitive(
            "zero_clip",
            6,
            20,
            UiRect::new(10.0, 80.0, 40.0, 40.0, 20),
            UiRect::new(10.0, 80.0, 0.0, 0.0, 20),
            None,
        ),
        // 5c. Degenerate 9-slice (w=12 < left+right=40, must render with ZERO panic)
        make_ui_primitive(
            "degenerate_9slice",
            7,
            20,
            UiRect::new(12.0, 120.0, 12.0, 12.0, 20),
            full,
            None,
        ),
    ];

    frame.ui_visuals.insert(
        hash_ui_node_id("corner_panel"),
        UiVisualStyle {
            background_color: [1.0, 0.05, 0.05, 1.0],
            ..UiVisualStyle::default()
        },
    );
    frame.ui_visuals.insert(
        hash_ui_node_id("text_outside_clip"),
        UiVisualStyle {
            text_color: [0.0, 1.0, 0.0, 1.0],
            ..UiVisualStyle::default()
        },
    );
    frame.ui_visuals.insert(
        hash_ui_node_id("text_under_modal"),
        UiVisualStyle {
            text_color: [0.0, 1.0, 0.0, 1.0],
            ..UiVisualStyle::default()
        },
    );
    frame.ui_visuals.insert(
        hash_ui_node_id("modal_backdrop"),
        UiVisualStyle {
            background_color: [0.22, 0.24, 0.28, 1.0],
            ..UiVisualStyle::default()
        },
    );
    frame.ui_visuals.insert(
        hash_ui_node_id("modal_title"),
        UiVisualStyle {
            text_color: [1.0, 1.0, 1.0, 1.0],
            ..UiVisualStyle::default()
        },
    );
    frame.ui_visuals.insert(
        hash_ui_node_id("oob_clip"),
        UiVisualStyle {
            background_color: [1.0, 0.0, 1.0, 1.0],
            ..UiVisualStyle::default()
        },
    );
    frame.ui_visuals.insert(
        hash_ui_node_id("zero_clip"),
        UiVisualStyle {
            background_color: [0.0, 1.0, 1.0, 1.0],
            ..UiVisualStyle::default()
        },
    );
    frame.ui_visuals.insert(
        hash_ui_node_id("degenerate_9slice"),
        UiVisualStyle {
            background_color: [1.0, 0.65, 0.0, 1.0],
            nine_slice: Some(NineSliceInsets {
                left: 20.0,
                right: 20.0,
                top: 20.0,
                bottom: 20.0,
            }),
            ..UiVisualStyle::default()
        },
    );

    let counters = pipeline
        .render_offscreen(&device, &registry, &frame, &target)
        .expect("render UI hazards frame");
    assert!(counters.draw_calls >= 5);
    assert!(
        pipeline
            .last_executed_pass_names()
            .iter()
            .any(|p| p == PASS_UI_OVERLAY)
    );

    let pixels = target.readback_rgba8(&device).expect("readback UI hazards");
    maybe_dump_png("ac3_ui_hazards", width, height, &pixels);

    // 1. QuadRun #1 survived disjoint buffer packing inside [0..32, 0..32] and was clipped outside.
    let inside_corner = rgba_pixel_at(&pixels, width, 16, 16);
    assert!(
        inside_corner[0] > 235 && inside_corner[1] < 30,
        "QuadRun #1 corner panel must remain intact: {inside_corner:?}"
    );
    let outside_corner = rgba_pixel_at(&pixels, width, 40, 16);
    assert!(
        outside_corner[0] < 40,
        "QuadRun #1 must be scissored outside x=32: {outside_corner:?}"
    );

    // 2. TextRun #1 renders green glyphs OUTSIDE corner scissor (proves mandatory scissor reset!).
    let scissor_reset_px =
        count_matching_pixels(&pixels, width, 76, 16, 178, 52, |[r, g, b, _]| {
            g > 150 && r < 40 && b < 60
        });
    assert!(
        scissor_reset_px > 20,
        "TextRun #1 outside corner scissor must render visibly (got {scissor_reset_px} green pixels)"
    );

    // 3. QuadRun #2 opaque modal completely occludes TextRun #1's "HIDDEN" text.
    let leaked_hidden_px =
        count_matching_pixels(&pixels, width, 192, 16, 304, 52, |[r, g, b, _]| {
            g > 120 && r < 40 && b < 40
        });
    assert_eq!(
        leaked_hidden_px, 0,
        "opaque modal QuadRun #2 must completely occlude lower-Z TextRun #1"
    );

    // 4. TextRun #2 ("MODAL") renders bright white glyphs on top of QuadRun #2.
    let modal_text_px = count_matching_pixels(&pixels, width, 194, 60, 306, 100, |[r, g, b, _]| {
        r > 180 && g > 180 && b > 180
    });
    assert!(
        modal_text_px > 20,
        "TextRun #2 above modal must render visibly (got {modal_text_px} bright pixels)"
    );

    // 4b. Falsifiable pixel assertions for oob_clip, zero_clip, and degenerate 9-slice:
    //     - ZERO bright magenta (oob_clip) or bright cyan (zero_clip) pixels anywhere in framebuffer.
    //     - Degenerate 9-slice amber pixels exist inside (12..24, 120..132) with ZERO spill outside.
    let leaked_oob_magenta_px =
        count_matching_pixels(&pixels, width, 0, 0, width, height, |[r, g, b, _]| {
            r > 180 && g < 50 && b > 180
        });
    assert_eq!(
        leaked_oob_magenta_px, 0,
        "out-of-bounds clip_rect widget (magenta) must produce ZERO pixels in framebuffer"
    );

    let leaked_zero_cyan_px =
        count_matching_pixels(&pixels, width, 0, 0, width, height, |[r, g, b, _]| {
            r < 50 && g > 180 && b > 180
        });
    assert_eq!(
        leaked_zero_cyan_px, 0,
        "zero-area clip_rect widget (cyan) must produce ZERO pixels in framebuffer"
    );

    let is_amber = |[r, g, b, _]: [u8; 4]| r > 200 && g > 120 && b < 40;
    let amber_inside_9slice = count_matching_pixels(&pixels, width, 12, 120, 24, 132, is_amber);
    let amber_total_frame = count_matching_pixels(&pixels, width, 0, 0, width, height, is_amber);
    assert!(
        amber_inside_9slice > 100,
        "degenerate 9-slice (w < left+right) must render colored pixels inside (12..24, 120..132), got {amber_inside_9slice}"
    );
    assert_eq!(
        amber_total_frame, amber_inside_9slice,
        "degenerate 9-slice must have ZERO colored pixels spilling outside (12..24, 120..132) (total={amber_total_frame}, inside={amber_inside_9slice})"
    );

    // 5. HiDPI scale_factor = 2.0 on 2x physical target doubles HUD panel pixel footprint cleanly!
    let mut hidpi_frame = make_empty_frame(
        WorldProfile::Pure2D,
        [160.0, 90.0],
        RenderCamera::orthographic_2d([0.0, 0.0], 10.0, 4.0, 16.0, 0.1, 50.0, true),
    );
    hidpi_frame.environment.clear_color = [0.0, 0.0, 0.0, 1.0];
    hidpi_frame.ui_primitives = vec![make_ui_primitive(
        "hidpi_panel",
        0,
        0,
        UiRect::new(10.0, 10.0, 50.0, 20.0, 0),
        UiRect::new(0.0, 0.0, 160.0, 90.0, 0),
        None,
    )];
    hidpi_frame.ui_visuals.insert(
        hash_ui_node_id("hidpi_panel"),
        UiVisualStyle {
            background_color: [0.0, 1.0, 1.0, 1.0],
            ..UiVisualStyle::default()
        },
    );

    // 1x render on 160x90 -> physical [10..60, 10..30]
    let target_1x =
        OffscreenTarget::new(&device, 160, 90, wgpu::TextureFormat::Rgba8Unorm).expect("1x target");
    hidpi_frame.scale_factor = 1.0;
    pipeline.on_surface_resize();
    pipeline
        .render_offscreen(&device, &registry, &hidpi_frame, &target_1x)
        .expect("render 1x HiDPI");
    let px_1x = target_1x.readback_rgba8(&device).expect("readback 1x");
    let cyan_1x = count_matching_pixels(&px_1x, 160, 0, 0, 160, 90, |[r, g, b, _]| {
        r < 20 && g > 230 && b > 230
    });
    assert_eq!(cyan_1x, 50 * 20, "1x HUD panel must span 50x20 = 1000 px");

    // 2x render on 320x180 -> physical [20..120, 20..60] (4x pixel area = 2x width * 2x height)
    let target_2x = OffscreenTarget::new(&device, 320, 180, wgpu::TextureFormat::Rgba8Unorm)
        .expect("2x target");
    hidpi_frame.scale_factor = 2.0;
    pipeline.on_surface_resize();
    pipeline
        .render_offscreen(&device, &registry, &hidpi_frame, &target_2x)
        .expect("render 2x HiDPI");
    let px_2x = target_2x.readback_rgba8(&device).expect("readback 2x");
    let cyan_2x = count_matching_pixels(&px_2x, 320, 0, 0, 320, 180, |[r, g, b, _]| {
        r < 20 && g > 230 && b > 230
    });
    assert_eq!(
        cyan_2x,
        100 * 40,
        "2x HiDPI HUD panel must double cleanly to 100x40 = 4000 px"
    );
    assert!(rgba_pixel_at(&px_2x, 320, 19, 30)[1] < 10);
    assert!(rgba_pixel_at(&px_2x, 320, 20, 20)[1] > 230);
    assert!(rgba_pixel_at(&px_2x, 320, 119, 59)[1] > 230);
    assert!(rgba_pixel_at(&px_2x, 320, 120, 59)[1] < 10);

    let validation_err = pollster::block_on(device.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error in Failure-Mode Test 5: {validation_err:?}"
    );
}
