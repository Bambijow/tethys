//! Lavapipe end-to-end integration tests for [`tethys_render::ArgusOverlayPass`]
//! (`PASS_ARGUS_OVERLAY`), dedicated `glyphon::TextRenderer` isolation alongside
//! `PASS_UI_OVERLAY`, 12-edge near-plane clipping & off-screen culling, collider/velocity
//! wireframes, procedural collider proxy meshes, and `DebugView` UI suppression.
//!
//! Set `TETHYS_REQUIRE_LAVAPIPE=1` to fail hard when Lavapipe is unavailable.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard};

use tethys_assets::{TextureColorSpace, TextureFilter};
use tethys_core::math::{Mat4, Quat, Vec3};
use tethys_ecs::EntityId;
use tethys_render::{
    AdapterPreference, AlphaMode, ArgusOverlayInput, ArgusOverlayKind, BillboardMode,
    CameraProjectionMode, ColliderOverlayCategory, ColliderOverlayItem, ColliderOverlayShape,
    DebugView, DirectionalLight, ForwardPlusPipeline, GpuResourceRegistry, NavmeshOverlaySegment,
    OffscreenTarget, PASS_ARGUS_OVERLAY, PASS_UI_OVERLAY, PresentationAuxInputs,
    PresentationExtractor, PresentationFrame, RenderCamera, RenderDevice, RenderDeviceConfig,
    RenderEnvironment, RenderMaterial, ScreenshotFormat, SetOfMarkTarget, SpriteCardInstance,
    UiVisualStyle, VelocityOverlayItem, blake3_rgba8_digest, build_collider_proxy_cooked_mesh,
    encode_rgba8,
};
use tethys_sim::{
    GlobalTransform3D, SimWorld, Transform3D, UiDimension, UiDocument, UiEdges, UiFlexDirection,
    UiLengthPercent, UiLengthPercentAuto, UiNodeSpec, UiPosition, UiStyleSpec, UiTextSpec,
    WorldProfile, WorldProfileConfig, hash_ui_node_id,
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
                "skipping Lavapipe Argus overlay test (set TETHYS_REQUIRE_LAVAPIPE=1 to fail hard): {err}"
            );
            None
        }
    }
}

fn spawn_named_entity(sim: &mut SimWorld, name: &str, tf: Transform3D) -> EntityId {
    let entity = sim.world_mut().spawn_named(name).expect("spawn named");
    sim.world_mut().insert(entity, tf).expect("insert tf");
    sim.world_mut()
        .insert(entity, GlobalTransform3D::from_mat4(tf.to_mat4()))
        .expect("insert global tf");
    entity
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

fn extract_region_rgba(pixels: &[u8], width: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(((x1 - x0) * (y1 - y0) * 4) as usize);
    for y in y0..y1 {
        for x in x0..x1 {
            out.extend_from_slice(&rgba_pixel_at(pixels, width, x, y));
        }
    }
    out
}

fn count_bright_pixels_in_region(
    pixels: &[u8],
    width: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    luma_threshold: u8,
) -> usize {
    let mut count = 0;
    for y in y0..y1 {
        for x in x0..x1 {
            let [r, g, b, _] = rgba_pixel_at(pixels, width, x, y);
            let max_c = r.max(g).max(b);
            if max_c >= luma_threshold {
                count += 1;
            }
        }
    }
    count
}

fn build_top_left_hud_document(
    width: u32,
    height: u32,
    text: &str,
) -> (UiDocument, BTreeMap<u64, UiVisualStyle>) {
    let mut banner = UiNodeSpec::new("hud_score_banner");
    banner.text = Some(UiTextSpec {
        content: text.to_owned(),
        font_size: 14.0,
        line_height_ratio: Some(1.2),
        wrap: false,
        ..UiTextSpec::default()
    });
    banner.z_index = Some(10);
    banner.style = UiStyleSpec {
        position: UiPosition::Absolute,
        width: UiDimension::Px(136.0),
        height: UiDimension::Px(28.0),
        inset: UiEdges {
            left: UiLengthPercentAuto::Px(8.0),
            top: UiLengthPercentAuto::Px(8.0),
            right: UiLengthPercentAuto::Auto,
            bottom: UiLengthPercentAuto::Auto,
        },
        padding: UiEdges::all(UiLengthPercent::Px(4.0)),
        ..UiStyleSpec::default()
    };

    let mut root = UiNodeSpec::new("hud_root");
    root.style.flex_direction = UiFlexDirection::Column;
    root.style.width = UiDimension::Px(width as f32);
    root.style.height = UiDimension::Px(height as f32);
    root.children = vec![banner];

    let mut ui_visuals = BTreeMap::new();
    ui_visuals.insert(
        hash_ui_node_id("hud_score_banner"),
        UiVisualStyle {
            background_color: [0.08, 0.12, 0.28, 0.95],
            border_color: [0.25, 0.55, 0.95, 1.0],
            border_width: 1.0,
            text_color: [1.0, 0.98, 0.35, 1.0],
            ..UiVisualStyle::default()
        },
    );

    (UiDocument::new(root), ui_visuals)
}

#[test]
fn simultaneous_ui_and_set_of_mark_preserve_both_texts() {
    let Some((_guard, dev)) = acquire_lavapipe_device() else {
        return;
    };
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 320_u32;
    let height = 240_u32;
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline =
        ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("create pipeline");

    let box_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "door-box",
            &build_collider_proxy_cooked_mesh(ColliderOverlayShape::Cuboid {
                half_extents: [0.45, 0.7, 0.25],
            }),
        )
        .expect("upload box mesh");
    let box_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.35, 0.42, 0.5, 1.0],
            ..RenderMaterial::default()
        })
        .expect("register material");

    let (hud_doc, hud_visuals) = build_top_left_hud_document(width, height, "HUD SCORE 99");
    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::full_3d())
        .ui_viewport(width as f32, height as f32)
        .ui_document(hud_doc)
        .build()
        .expect("build SimWorld with HUD");

    let door_pos = Vec3::new(1.1, -0.35, -5.0);
    let door_entity =
        spawn_named_entity(&mut sim, "door_14", Transform3D::from_translation(door_pos));

    let camera = RenderCamera {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, -5.0],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 100.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: core::f32::consts::FRAC_PI_3,
        },
    };

    let mut aux_with_ui = PresentationAuxInputs {
        camera,
        environment: RenderEnvironment {
            ambient_color: [0.3, 0.3, 0.35],
            ambient_intensity: 0.4,
            clear_color: [0.05, 0.05, 0.08, 1.0],
        },
        directional_light: Some(DirectionalLight {
            direction: [-0.3, -0.8, -0.5],
            color: [1.0, 1.0, 1.0],
            intensity: 1.4,
            cast_shadows: false,
            ..DirectionalLight::default()
        }),
        ui_visuals: hud_visuals,
        ..PresentationAuxInputs::default()
    };
    aux_with_ui.mesh_handles.insert(door_entity, box_mesh);
    aux_with_ui.material_handles.insert(door_entity, box_mat);

    let mut extractor = PresentationExtractor::new();
    let frame_with_ui = extractor
        .extract_with_aux(&sim, 1.0, &aux_with_ui)
        .expect("extract frame with UI");
    assert!(
        !frame_with_ui.ui_primitives.is_empty(),
        "HUD UI primitives must be extracted"
    );

    let mut frame_without_ui: PresentationFrame = frame_with_ui.clone();
    frame_without_ui.ui_primitives.clear();

    let som_overlay = ArgusOverlayInput {
        enabled: BTreeSet::from([ArgusOverlayKind::SetOfMark]),
        set_of_mark_targets: vec![SetOfMarkTarget {
            entity_id: door_entity,
            label: "door_14".to_owned(),
            world_aabb_min: [door_pos.x - 0.45, door_pos.y - 0.7, door_pos.z - 0.25],
            world_aabb_max: [door_pos.x + 0.45, door_pos.y + 0.7, door_pos.z + 0.25],
        }],
        ..ArgusOverlayInput::default()
    };

    let target_unorm = OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
        .expect("create unorm target");

    // 1. Solo UI-only capture
    let (_c_ui, som_empty) = pipeline
        .render_offscreen_with_overlays(&dev, &registry, &frame_with_ui, &target_unorm, None)
        .expect("render solo UI");
    assert!(som_empty.entries.is_empty());
    let px_ui_only = target_unorm.readback_rgba8(&dev).expect("readback solo UI");

    // 2. Solo Set-of-Mark capture (no UI primitives)
    let (_c_som, som_solo) = pipeline
        .render_offscreen_with_overlays(
            &dev,
            &registry,
            &frame_without_ui,
            &target_unorm,
            Some(&som_overlay),
        )
        .expect("render solo Set-of-Mark");
    assert_eq!(som_solo.entries.len(), 1);
    let door_bbox = som_solo.entries[0].bbox_px;
    let px_som_only = target_unorm
        .readback_rgba8(&dev)
        .expect("readback solo Set-of-Mark");

    // 3. Simultaneous UI + Set-of-Mark in the SAME unsubmitted CommandEncoder frame!
    let (_c_both, som_both) = pipeline
        .render_offscreen_with_overlays(
            &dev,
            &registry,
            &frame_with_ui,
            &target_unorm,
            Some(&som_overlay),
        )
        .expect("render simultaneous UI + Set-of-Mark");
    assert_eq!(som_both, som_solo);

    let executed = pipeline.last_executed_pass_names();
    let ui_pos = executed
        .iter()
        .position(|p| p == PASS_UI_OVERLAY)
        .expect("PASS_UI_OVERLAY must execute");
    let overlay_pos = executed
        .iter()
        .position(|p| p == PASS_ARGUS_OVERLAY)
        .expect("PASS_ARGUS_OVERLAY must execute");
    assert!(
        ui_pos < overlay_pos,
        "PASS_ARGUS_OVERLAY must execute after PASS_UI_OVERLAY: {executed:?}"
    );

    let px_both = target_unorm
        .readback_rgba8(&dev)
        .expect("readback simultaneous UI + Set-of-Mark");

    // Verify top-left HUD region [8..144, 8..36] contains yellow/white rendered glyph pixels AND
    // matches solo UI-only pixel-for-pixel (proving zero intra-frame glyphon clobbering!).
    let hud_region_solo = extract_region_rgba(&px_ui_only, width, 8, 8, 144, 36);
    let hud_region_both = extract_region_rgba(&px_both, width, 8, 8, 144, 36);
    let hud_bright_px = count_bright_pixels_in_region(&px_both, width, 10, 10, 140, 34, 210);
    assert!(
        hud_bright_px >= 40,
        "top-left HUD text must contain visible rendered glyphs (got {hud_bright_px} bright px)"
    );
    assert_eq!(
        hud_region_both, hud_region_solo,
        "simultaneous Set-of-Mark pass must NOT clobber PASS_UI_OVERLAY HUD text pixels"
    );

    // Verify Set-of-Mark badge region above `door_bbox` contains crisp white rendered glyph pixels
    // AND matches solo Set-of-Mark pixel-for-pixel!
    let badge_x0 = door_bbox[0].min(width.saturating_sub(1));
    let badge_x1 = (badge_x0 + 110).min(width);
    let badge_y0 = door_bbox[1].saturating_sub(24);
    let badge_y1 = door_bbox[1].min(height);
    assert!(
        badge_x0 >= 150 || badge_y0 >= 40,
        "badge region [{badge_x0}..{badge_x1}, {badge_y0}..{badge_y1}] must be disjoint from top-left HUD"
    );
    let badge_region_solo =
        extract_region_rgba(&px_som_only, width, badge_x0, badge_y0, badge_x1, badge_y1);
    let badge_region_both =
        extract_region_rgba(&px_both, width, badge_x0, badge_y0, badge_x1, badge_y1);
    let badge_bright_px =
        count_bright_pixels_in_region(&px_both, width, badge_x0, badge_y0, badge_x1, badge_y1, 220);
    assert!(
        badge_bright_px >= 40,
        "Set-of-Mark badge '[#1 door_14]' must contain visible rendered glyphs (got {badge_bright_px} bright px)"
    );
    assert_eq!(
        badge_region_both, badge_region_solo,
        "PASS_UI_OVERLAY must NOT clobber PASS_ARGUS_OVERLAY Set-of-Mark badge pixels"
    );

    // 4. Switch to hardware sRGB target (`Rgba8UnormSrgb`) on the SAME pipeline and verify both
    //    texts render cleanly with rebuilt dedicated `TextRenderer` and zero validation errors!
    let target_srgb =
        OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8UnormSrgb)
            .expect("create srgb target");
    let (_c_srgb, som_srgb) = pipeline
        .render_offscreen_with_overlays(
            &dev,
            &registry,
            &frame_with_ui,
            &target_srgb,
            Some(&som_overlay),
        )
        .expect("render simultaneous UI + Set-of-Mark on sRGB target");
    assert_eq!(som_srgb, som_solo);
    let px_srgb = target_srgb
        .readback_rgba8(&dev)
        .expect("readback sRGB target");
    assert!(
        count_bright_pixels_in_region(&px_srgb, width, 10, 10, 140, 34, 200) >= 40,
        "HUD text must remain visible after sRGB target format switch"
    );
    assert!(
        count_bright_pixels_in_region(&px_srgb, width, badge_x0, badge_y0, badge_x1, badge_y1, 200)
            >= 40,
        "Set-of-Mark badge text must remain visible after sRGB target format switch"
    );

    let validation_err = pollster::block_on(dev.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error: {validation_err:?}"
    );
}

#[test]
fn offscreen_culled_and_near_plane_straddling_included() {
    let Some((_guard, dev)) = acquire_lavapipe_device() else {
        return;
    };
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 320_u32;
    let height = 240_u32;
    let registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline =
        ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("create pipeline");

    let sim = SimWorld::builder()
        .profile(WorldProfileConfig::full_3d())
        .build()
        .expect("build SimWorld");
    let camera = RenderCamera {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, -5.0],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 100.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: core::f32::consts::FRAC_PI_3,
        },
    };
    let aux = PresentationAuxInputs {
        camera,
        environment: RenderEnvironment {
            ambient_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            clear_color: [0.02, 0.03, 0.05, 1.0],
        },
        ..PresentationAuxInputs::default()
    };
    let mut extractor = PresentationExtractor::new();
    let frame = extractor
        .extract_with_aux(&sim, 1.0, &aux)
        .expect("extract frame");
    let target =
        OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm).expect("target");

    // Give off-screen and behind-camera entities LOWER EntityId indices (1, 2, 3) than the
    // visible entities (10, 20) to verify culling happens BEFORE sequential "1", "2" assignment!
    let offscreen_left = SetOfMarkTarget {
        entity_id: EntityId {
            index: 1,
            generation: 1,
        },
        label: "offscreen_left".to_owned(),
        world_aabb_min: [-30.0, -0.5, -5.0],
        world_aabb_max: [-28.0, 0.5, -4.0],
    };
    let offscreen_right = SetOfMarkTarget {
        entity_id: EntityId {
            index: 2,
            generation: 1,
        },
        label: "offscreen_right".to_owned(),
        world_aabb_min: [28.0, -0.5, -5.0],
        world_aabb_max: [30.0, 0.5, -4.0],
    };
    let behind_camera = SetOfMarkTarget {
        entity_id: EntityId {
            index: 3,
            generation: 1,
        },
        label: "behind_camera".to_owned(),
        world_aabb_min: [-0.5, -0.5, 2.5],
        world_aabb_max: [0.5, 0.5, 4.5],
    };
    let door_14 = SetOfMarkTarget {
        entity_id: EntityId {
            index: 10,
            generation: 1,
        },
        label: "door_14".to_owned(),
        world_aabb_min: [0.6, -0.5, -5.0],
        world_aabb_max: [1.4, 0.5, -4.2],
    };
    // Straddles the camera near plane (z = -0.5): front face at z = -2.0, back face behind eye at z = +0.5.
    let near_straddler = SetOfMarkTarget {
        entity_id: EntityId {
            index: 20,
            generation: 1,
        },
        label: "near_straddler".to_owned(),
        world_aabb_min: [-0.35, -0.25, -2.0],
        world_aabb_max: [0.05, 0.25, 0.5],
    };

    // 1. Render overlay-free baseline
    pipeline
        .render_offscreen_with_overlays(&dev, &registry, &frame, &target, None)
        .expect("render baseline");
    let px_baseline = target.readback_rgba8(&dev).expect("readback baseline");

    // 2. Render with ONLY off-screen + behind-camera targets: MUST produce empty SetOfMarkTable
    //    and bit-identical framebuffer (ZERO ghost badges along viewport borders!).
    let only_culled = ArgusOverlayInput {
        enabled: BTreeSet::from([ArgusOverlayKind::SetOfMark]),
        set_of_mark_targets: vec![
            offscreen_left.clone(),
            offscreen_right.clone(),
            behind_camera.clone(),
        ],
        ..ArgusOverlayInput::default()
    };
    let (_c_culled, som_culled) = pipeline
        .render_offscreen_with_overlays(&dev, &registry, &frame, &target, Some(&only_culled))
        .expect("render only-culled targets");
    assert!(
        som_culled.entries.is_empty() && som_culled.mapping.is_empty(),
        "all off-screen and behind-camera targets must be culled: {som_culled:?}"
    );
    assert!(
        !pipeline
            .last_executed_pass_names()
            .iter()
            .any(|p| p == PASS_ARGUS_OVERLAY),
        "fully culled overlays should not emit ghost draws"
    );
    let px_culled = target.readback_rgba8(&dev).expect("readback culled");
    assert_eq!(
        px_culled, px_baseline,
        "off-screen & behind-camera targets must emit ZERO ghost badge pixels along viewport borders"
    );

    // 3. Render with all 5 targets mixed together in unsorted input order
    let mixed = ArgusOverlayInput {
        enabled: BTreeSet::from([ArgusOverlayKind::SetOfMark]),
        set_of_mark_targets: vec![
            near_straddler,
            offscreen_right,
            door_14,
            behind_camera,
            offscreen_left,
        ],
        ..ArgusOverlayInput::default()
    };
    let (_c_mixed, som_mixed) = pipeline
        .render_offscreen_with_overlays(&dev, &registry, &frame, &target, Some(&mixed))
        .expect("render mixed targets");

    assert_eq!(som_mixed.entries.len(), 2);
    assert_eq!(som_mixed.mapping.len(), 2);
    assert_eq!(som_mixed.entries[0].id, "1");
    assert_eq!(som_mixed.entries[0].entity, "door_14");
    assert_eq!(som_mixed.entries[1].id, "2");
    assert_eq!(som_mixed.entries[1].entity, "near_straddler");
    assert_eq!(
        som_mixed.mapping.get("1").map(String::as_str),
        Some("door_14")
    );
    assert_eq!(
        som_mixed.mapping.get("2").map(String::as_str),
        Some("near_straddler")
    );

    for entry in &som_mixed.entries {
        let [x, y, w, h] = entry.bbox_px;
        assert!(w >= 1 && h >= 1, "bbox must have non-zero area: {entry:?}");
        assert!(x + w <= width, "bbox x+w exceeds width: {entry:?}");
        assert!(y + h <= height, "bbox y+h exceeds height: {entry:?}");
    }

    // Verify near_straddler expanded via 12-edge clipping (much wider/taller than door_14 at z=-4.5)
    assert!(
        som_mixed.entries[1].bbox_px[2] > som_mixed.entries[0].bbox_px[2]
            && som_mixed.entries[1].bbox_px[3] > som_mixed.entries[0].bbox_px[3],
        "near-plane-straddling entity bbox must not collapse inward: {:?}",
        som_mixed.entries
    );

    let px_mixed = target.readback_rgba8(&dev).expect("readback mixed");
    assert_ne!(
        blake3_rgba8_digest(&px_mixed),
        blake3_rgba8_digest(&px_baseline),
        "visible Set-of-Mark targets must modify rendered output"
    );

    let validation_err = pollster::block_on(dev.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error: {validation_err:?}"
    );
}

#[test]
fn overlays_render_visible_colliders_velocities_and_set_of_mark_deltas() {
    let Some((_guard, dev)) = acquire_lavapipe_device() else {
        return;
    };
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 320_u32;
    let height = 240_u32;
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline =
        ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("create pipeline");

    // Upload procedural collider proxy meshes through GpuResourceRegistry::upload_mesh!
    let static_shape = ColliderOverlayShape::Cuboid {
        half_extents: [0.65, 0.55, 0.5],
    };
    let dynamic_shape = ColliderOverlayShape::Ball { radius: 0.55 };
    let trigger_shape = ColliderOverlayShape::CapsuleX {
        half_height: 0.45,
        radius: 0.35,
    };
    let capsule_y_shape = ColliderOverlayShape::CapsuleY {
        half_height: 0.4,
        radius: 0.25,
    };

    let static_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "proxy-cuboid",
            &build_collider_proxy_cooked_mesh(static_shape),
        )
        .expect("upload proxy cuboid");
    let dynamic_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "proxy-ball",
            &build_collider_proxy_cooked_mesh(dynamic_shape),
        )
        .expect("upload proxy ball");
    let trigger_mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "proxy-capsule-x",
            &build_collider_proxy_cooked_mesh(trigger_shape),
        )
        .expect("upload proxy capsule_x");
    let dark_mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.12, 0.12, 0.14, 1.0],
            ..RenderMaterial::default()
        })
        .expect("register dark material");

    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::full_3d())
        .build()
        .expect("build SimWorld");
    let p_static = Vec3::new(-1.8, 0.0, -5.0);
    let p_dynamic = Vec3::new(0.0, -0.2, -5.0);
    let p_trigger = Vec3::new(1.8, 0.0, -5.0);

    let e_static = spawn_named_entity(
        &mut sim,
        "wall_static",
        Transform3D::from_translation(p_static),
    );
    let e_dynamic = spawn_named_entity(
        &mut sim,
        "crate_dynamic",
        Transform3D::from_translation(p_dynamic),
    );
    let e_trigger = spawn_named_entity(
        &mut sim,
        "goal_trigger",
        Transform3D::from_translation(p_trigger),
    );

    let camera = RenderCamera {
        position: [0.0, 0.4, 0.0],
        target: [0.0, 0.0, -5.0],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 100.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: core::f32::consts::FRAC_PI_3,
        },
    };
    let mut aux = PresentationAuxInputs {
        camera,
        environment: RenderEnvironment {
            ambient_color: [0.15, 0.15, 0.18],
            ambient_intensity: 0.3,
            clear_color: [0.04, 0.04, 0.06, 1.0],
        },
        directional_light: Some(DirectionalLight {
            direction: [-0.2, -0.7, -0.6],
            color: [1.0, 1.0, 1.0],
            intensity: 0.8,
            cast_shadows: false,
            ..DirectionalLight::default()
        }),
        ..PresentationAuxInputs::default()
    };
    aux.mesh_handles.insert(e_static, static_mesh);
    aux.mesh_handles.insert(e_dynamic, dynamic_mesh);
    aux.mesh_handles.insert(e_trigger, trigger_mesh);
    aux.material_handles.insert(e_static, dark_mat);
    aux.material_handles.insert(e_dynamic, dark_mat);
    aux.material_handles.insert(e_trigger, dark_mat);

    let mut extractor = PresentationExtractor::new();
    let frame = extractor
        .extract_with_aux(&sim, 1.0, &aux)
        .expect("extract frame");
    let target =
        OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm).expect("target");

    // 1. Overlay-free baseline
    pipeline
        .render_offscreen_with_overlays(&dev, &registry, &frame, &target, None)
        .expect("render baseline");
    let px_base = target.readback_rgba8(&dev).expect("readback baseline");

    // 2. Full overlays: SetOfMark + Colliders (Static green, Dynamic cyan, Trigger yellow) + Velocities (orange)
    let overlays = ArgusOverlayInput {
        enabled: BTreeSet::from([
            ArgusOverlayKind::SetOfMark,
            ArgusOverlayKind::Colliders,
            ArgusOverlayKind::Velocities,
        ]),
        set_of_mark_targets: vec![SetOfMarkTarget {
            entity_id: e_dynamic,
            label: "crate_dynamic".to_owned(),
            world_aabb_min: [p_dynamic.x - 0.55, p_dynamic.y - 0.55, p_dynamic.z - 0.55],
            world_aabb_max: [p_dynamic.x + 0.55, p_dynamic.y + 0.55, p_dynamic.z + 0.55],
        }],
        colliders: vec![
            ColliderOverlayItem {
                world_position: p_static.to_array(),
                world_rotation: Quat::IDENTITY.to_array(),
                shape: static_shape,
                category: ColliderOverlayCategory::Static,
            },
            ColliderOverlayItem {
                world_position: p_dynamic.to_array(),
                world_rotation: Quat::IDENTITY.to_array(),
                shape: dynamic_shape,
                category: ColliderOverlayCategory::Dynamic,
            },
            ColliderOverlayItem {
                world_position: [0.0, -1.1, -5.0],
                world_rotation: Quat::IDENTITY.to_array(),
                shape: capsule_y_shape,
                category: ColliderOverlayCategory::Dynamic,
            },
            ColliderOverlayItem {
                world_position: p_trigger.to_array(),
                world_rotation: Quat::IDENTITY.to_array(),
                shape: trigger_shape,
                category: ColliderOverlayCategory::Trigger,
            },
        ],
        velocities: vec![VelocityOverlayItem::new(
            [p_dynamic.x, p_dynamic.y + 0.55, p_dynamic.z],
            [4.0, 5.0, 0.0],
        )],
        ..ArgusOverlayInput::default()
    };

    let (_counters, som_table) = pipeline
        .render_offscreen_with_overlays(&dev, &registry, &frame, &target, Some(&overlays))
        .expect("render full overlays");
    assert_eq!(som_table.entries.len(), 1);
    assert_eq!(som_table.entries[0].id, "1");
    assert_eq!(som_table.entries[0].entity, "crate_dynamic");

    let px_over = target.readback_rgba8(&dev).expect("readback overlays");
    assert_ne!(
        blake3_rgba8_digest(&px_base),
        blake3_rgba8_digest(&px_over),
        "overlays must produce measurable visual deltas"
    );

    let mut static_green_px = 0_usize;
    let mut dynamic_cyan_px = 0_usize;
    let mut trigger_yellow_px = 0_usize;
    let mut velocity_orange_px = 0_usize;
    let mut som_magenta_px = 0_usize;

    for px in px_over.chunks_exact(4) {
        let [r, g, b, _] = [px[0], px[1], px[2], px[3]];
        if g > 150 && g > r.saturating_add(80) && g > b.saturating_add(40) {
            static_green_px += 1;
        }
        if g > 140 && b > 160 && r < 70 {
            dynamic_cyan_px += 1;
        }
        if r > 180 && g > 140 && b < 60 {
            trigger_yellow_px += 1;
        }
        if r > 200 && (80..=150).contains(&g) && b < 60 {
            velocity_orange_px += 1;
        }
        if r > 180 && b > 110 && g < 100 {
            som_magenta_px += 1;
        }
    }

    assert!(
        static_green_px >= 40,
        "expected visible Static green (#22C55E) collider pixels, got {static_green_px}"
    );
    assert!(
        dynamic_cyan_px >= 40,
        "expected visible Dynamic cyan (#06B6D4) collider pixels, got {dynamic_cyan_px}"
    );
    assert!(
        trigger_yellow_px >= 40,
        "expected visible Trigger yellow (#EAB308) collider pixels, got {trigger_yellow_px}"
    );
    assert!(
        velocity_orange_px >= 20,
        "expected visible Velocity orange arrow pixels, got {velocity_orange_px}"
    );
    assert!(
        som_magenta_px >= 40,
        "expected visible Set-of-Mark border pixels, got {som_magenta_px}"
    );

    // Verify both PNG and WebP screenshot encodings succeed cleanly on the overlaid capture.
    let png_bytes =
        encode_rgba8(ScreenshotFormat::Png, width, height, &px_over).expect("encode overlay PNG");
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
    let decoder = png::Decoder::new(png_bytes.as_slice());
    let mut reader = decoder.read_info().expect("decode overlay PNG header");
    let mut decoded_png = vec![0_u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut decoded_png)
        .expect("decode overlay PNG");
    assert_eq!(info.width, width);
    assert_eq!(info.height, height);
    assert_eq!(&decoded_png[..info.buffer_size()], px_over.as_slice());

    let webp_bytes =
        encode_rgba8(ScreenshotFormat::Webp, width, height, &px_over).expect("encode overlay WebP");
    assert_eq!(&webp_bytes[0..4], b"RIFF");
    assert_eq!(&webp_bytes[8..16], b"WEBPVP8L");
    assert_eq!(webp_bytes[20], 0x2F);
    let riff_size = u32::from_le_bytes(webp_bytes[4..8].try_into().expect("riff u32"));
    assert_eq!(riff_size as usize + 8, webp_bytes.len());

    let validation_err = pollster::block_on(dev.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error: {validation_err:?}"
    );
}

#[test]
fn debug_views_suppress_ui_and_distinguish_final_albedo_normals_and_depth() {
    let Some((_guard, dev)) = acquire_lavapipe_device() else {
        return;
    };
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 160_u32;
    let height = 120_u32;
    let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline =
        ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("create pipeline");

    let mesh = registry
        .upload_mesh(
            dev.device(),
            dev.queue(),
            "debug-view-box",
            &build_collider_proxy_cooked_mesh(ColliderOverlayShape::Cuboid {
                half_extents: [0.55, 0.55, 0.55],
            }),
        )
        .expect("upload mesh");
    // Green albedo + strong blue emissive so Final (blue-tinted lit) != Albedo (pure green).
    let mat = registry
        .register_material(RenderMaterial {
            albedo_color: [0.0, 1.0, 0.0, 1.0],
            emissive_color: [0.0, 0.0, 3.0],
            ..RenderMaterial::default()
        })
        .expect("register material");

    // 4x4 alpha-cutout sprite texture: inner 2x2 opaque red, outer 1px border fully transparent.
    let mut sprite_rgba = vec![0_u8; 4 * 4 * 4];
    for y in 0..4_usize {
        for x in 0..4_usize {
            let off = (y * 4 + x) * 4;
            if (1..=2).contains(&x) && (1..=2).contains(&y) {
                sprite_rgba[off..off + 4].copy_from_slice(&[255, 0, 0, 255]);
            } else {
                sprite_rgba[off..off + 4].copy_from_slice(&[255, 255, 0, 0]);
            }
        }
    }
    let sprite_tex = registry
        .upload_rgba8_texture(
            dev.device(),
            dev.queue(),
            "debug-sprite-alpha-cutout",
            4,
            4,
            &sprite_rgba,
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload sprite texture");

    // Attach a bright top-left HUD banner to verify non-Final DebugViews suppress PASS_UI_OVERLAY!
    let (hud_doc, hud_visuals) = build_top_left_hud_document(width, height, "HUD ACTIVE");
    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::full_3d())
        .ui_viewport(width as f32, height as f32)
        .ui_document(hud_doc)
        .build()
        .expect("build SimWorld with HUD");
    let mesh_entity = spawn_named_entity(
        &mut sim,
        "debug_box",
        Transform3D::from_translation(Vec3::new(-1.05, -0.1, -5.0)),
    );

    let camera = RenderCamera {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, -5.0],
        up: [0.0, 1.0, 0.0],
        near: 1.0,
        far: 11.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: core::f32::consts::FRAC_PI_3,
        },
    };
    let cam_mats = camera
        .compute_camera_matrices([width, height], WorldProfile::Full3D)
        .expect("camera matrices");

    let mut aux = PresentationAuxInputs {
        camera,
        environment: RenderEnvironment {
            ambient_color: [0.5, 0.5, 0.5],
            ambient_intensity: 0.4,
            // Bright cyan sky clear so non-Final black clear isolation is unmistakable.
            clear_color: [0.0, 0.5, 0.85, 1.0],
        },
        directional_light: Some(DirectionalLight {
            direction: [0.0, 0.0, -1.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.4,
            cast_shadows: false,
            ..DirectionalLight::default()
        }),
        sprite_cards: vec![SpriteCardInstance {
            sort_id: 1,
            world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                1.05, -0.1, -3.5,
            ))),
            size: [1.8, 1.8],
            pivot: [0.5, 0.5],
            albedo_texture: sprite_tex,
            alpha_mode: AlphaMode::Blend,
            billboard: BillboardMode::None,
            ..SpriteCardInstance::default()
        }],
        ui_visuals: hud_visuals,
        ..PresentationAuxInputs::default()
    };
    aux.mesh_handles.insert(mesh_entity, mesh);
    aux.material_handles.insert(mesh_entity, mat);

    let target =
        OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm).expect("target");
    let mut extractor = PresentationExtractor::new();

    let mut render_view = |view: DebugView| -> (Vec<u8>, Vec<String>) {
        let mut frame = extractor
            .extract_with_aux(&sim, 1.0, &aux)
            .expect("extract frame");
        frame.debug_view = view;
        pipeline
            .render_offscreen_with_overlays(&dev, &registry, &frame, &target, None)
            .expect("render debug view");
        let pixels = target.readback_rgba8(&dev).expect("readback debug view");
        (pixels, pipeline.last_executed_pass_names().to_vec())
    };

    let (px_final, passes_final) = render_view(DebugView::Final);
    let (px_albedo, passes_albedo) = render_view(DebugView::Albedo);
    let (px_normals, passes_normals) = render_view(DebugView::Normals);
    let (px_depth, passes_depth) = render_view(DebugView::Depth);

    // 1. PASS_UI_OVERLAY runs ONLY on DebugView::Final, suppressed on Albedo/Normals/Depth!
    assert!(
        passes_final.iter().any(|p| p == PASS_UI_OVERLAY),
        "DebugView::Final must execute PASS_UI_OVERLAY"
    );
    for (label, passes, pixels) in [
        ("Albedo", &passes_albedo, &px_albedo),
        ("Normals", &passes_normals, &px_normals),
        ("Depth", &passes_depth, &px_depth),
    ] {
        assert!(
            !passes.iter().any(|p| p == PASS_UI_OVERLAY),
            "DebugView::{label} must suppress PASS_UI_OVERLAY (got {passes:?})"
        );
        // Verify top-left HUD region [8..120, 8..30] is strictly pure black `[0, 0, 0, 255]`!
        for y in 8..30_u32 {
            for x in 8..120_u32 {
                let px = rgba_pixel_at(pixels, width, x, y);
                assert_eq!(
                    px,
                    [0, 0, 0, 255],
                    "DebugView::{label} leaked UI or non-black background at ({x}, {y}): {px:?}"
                );
            }
        }
    }
    // Conversely, DebugView::Final MUST contain bright HUD pixels in [8..120, 8..30]!
    assert!(
        count_bright_pixels_in_region(&px_final, width, 8, 8, 120, 30, 180) >= 30,
        "DebugView::Final must render visible HUD pixels in top-left region"
    );

    // 2. All 4 DebugViews produce pairwise distinct images!
    let digests = [
        blake3_rgba8_digest(&px_final),
        blake3_rgba8_digest(&px_albedo),
        blake3_rgba8_digest(&px_normals),
        blake3_rgba8_digest(&px_depth),
    ];
    for i in 0..digests.len() {
        for j in (i + 1)..digests.len() {
            assert_ne!(
                digests[i], digests[j],
                "DebugView outputs {i} and {j} must be visually distinct"
            );
        }
    }

    // 3. Sprite alpha-cutout pre-gate: inner opaque core renders non-black normals/depth, while
    //    transparent outer ring stays strictly `[0, 0, 0, 255]` black!
    let project_pt = |world: Vec3| -> (u32, u32) {
        let clip = cam_mats.view_proj * world.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        let sx = ((ndc.x * 0.5 + 0.5) * width as f32).clamp(0.0, (width - 1) as f32) as u32;
        let sy = ((0.5 - ndc.y * 0.5) * height as f32).clamp(0.0, (height - 1) as f32) as u32;
        (sx, sy)
    };

    let (core_x, core_y) = project_pt(Vec3::new(1.05, -0.1, -3.5));
    // Outer transparent corner of the 1.8x1.8 sprite card (offset +0.75 in X and Y from center)
    let (border_x, border_y) = project_pt(Vec3::new(1.05 + 0.75, -0.1 + 0.75, -3.5));

    let core_albedo = rgba_pixel_at(&px_albedo, width, core_x, core_y);
    let core_normals = rgba_pixel_at(&px_normals, width, core_x, core_y);
    let core_depth = rgba_pixel_at(&px_depth, width, core_x, core_y);
    assert!(
        core_albedo[0] > 180 && core_albedo[1] < 30 && core_albedo[2] < 30,
        "opaque sprite core must show red albedo, got {core_albedo:?}"
    );
    assert!(
        core_normals[2] > 200,
        "opaque sprite core must emit front-facing +Z normal (blue > 200), got {core_normals:?}"
    );
    assert!(
        core_depth[0] > 40 && core_depth[0] == core_depth[1] && core_depth[1] == core_depth[2],
        "opaque sprite core must emit positive grayscale linearized depth, got {core_depth:?}"
    );

    assert_eq!(
        rgba_pixel_at(&px_albedo, width, border_x, border_y),
        [0, 0, 0, 255],
        "transparent sprite border must stay pure black in Albedo"
    );
    assert_eq!(
        rgba_pixel_at(&px_normals, width, border_x, border_y),
        [0, 0, 0, 255],
        "transparent sprite border must stay pure black in Normals (alpha-cutout pre-gate)"
    );
    assert_eq!(
        rgba_pixel_at(&px_depth, width, border_x, border_y),
        [0, 0, 0, 255],
        "transparent sprite border must stay pure black in Depth (alpha-cutout pre-gate)"
    );

    let validation_err = pollster::block_on(dev.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error: {validation_err:?}"
    );
}

#[test]
fn navmesh_overlay_renders_distinct_edges_and_paths_deterministically() {
    let Some((_guard, dev)) = acquire_lavapipe_device() else {
        return;
    };
    dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

    let width = 320_u32;
    let height = 240_u32;
    let registry = GpuResourceRegistry::new(dev.device(), dev.queue());
    let mut pipeline =
        ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("create pipeline");

    let sim = SimWorld::builder()
        .profile(WorldProfileConfig::full_3d())
        .build()
        .expect("build SimWorld");
    let camera = RenderCamera {
        position: [0.0, 2.2, 0.5],
        target: [0.0, -0.5, -4.5],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 100.0,
        projection: CameraProjectionMode::Perspective {
            fov_y_rad: core::f32::consts::FRAC_PI_3,
        },
    };
    let aux = PresentationAuxInputs {
        camera,
        environment: RenderEnvironment {
            ambient_color: [0.0, 0.0, 0.0],
            ambient_intensity: 0.0,
            clear_color: [0.03, 0.03, 0.05, 1.0],
        },
        ..PresentationAuxInputs::default()
    };
    let mut extractor = PresentationExtractor::new();
    let frame = extractor
        .extract_with_aux(&sim, 1.0, &aux)
        .expect("extract frame");
    let target =
        OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm).expect("target");

    // 1. Baseline capture with no overlays.
    pipeline
        .render_offscreen_with_overlays(&dev, &registry, &frame, &target, None)
        .expect("render baseline");
    let px_base = target.readback_rgba8(&dev).expect("readback baseline");

    // 2. Navmesh-only overlay with violet wireframe edges + lime active path segments.
    let mut navmesh_segments = Vec::new();
    let floor_y = -0.5_f32;
    for i in -2..=2 {
        let x = i as f32 * 0.8;
        navmesh_segments.push(NavmeshOverlaySegment::edge(
            [x, floor_y, -2.5],
            [x, floor_y, -6.5],
        ));
    }
    for j in 0..=4 {
        let z = -2.5 - j as f32 * 1.0;
        navmesh_segments.push(NavmeshOverlaySegment::edge(
            [-1.6, floor_y, z],
            [1.6, floor_y, z],
        ));
    }
    // Active path polyline raised slightly above the grid.
    let path_y = -0.35_f32;
    navmesh_segments.push(NavmeshOverlaySegment::path(
        [-1.4, path_y, -3.0],
        [0.0, path_y, -4.5],
    ));
    navmesh_segments.push(NavmeshOverlaySegment::path(
        [0.0, path_y, -4.5],
        [1.4, path_y, -6.0],
    ));

    let navmesh_overlay = ArgusOverlayInput {
        enabled: BTreeSet::from([ArgusOverlayKind::Navmesh]),
        navmesh_segments,
        ..ArgusOverlayInput::default()
    };

    let (_c1, som1) = pipeline
        .render_offscreen_with_overlays(&dev, &registry, &frame, &target, Some(&navmesh_overlay))
        .expect("render navmesh overlay pass 1");
    assert!(som1.entries.is_empty());
    assert!(
        pipeline
            .last_executed_pass_names()
            .iter()
            .any(|p| p == PASS_ARGUS_OVERLAY),
        "enabling ONLY ArgusOverlayKind::Navmesh must execute PASS_ARGUS_OVERLAY"
    );
    let px_nav_1 = target
        .readback_rgba8(&dev)
        .expect("readback navmesh overlay pass 1");

    let base_digest = blake3_rgba8_digest(&px_base);
    let nav_digest_1 = blake3_rgba8_digest(&px_nav_1);
    assert_ne!(
        base_digest, nav_digest_1,
        "navmesh overlay must produce measurable visual deltas over overlay-free baseline"
    );

    let mut violet_edge_px = 0_usize;
    let mut lime_path_px = 0_usize;
    for px in px_nav_1.chunks_exact(4) {
        let [r, g, b, _] = [px[0], px[1], px[2], px[3]];
        // OVERLAY_COLOR_NAVMESH_EDGE (#8B5CF6: ~139, 92, 246) blended over dark background
        if b > 170 && r > 90 && b > g.saturating_add(80) {
            violet_edge_px += 1;
        }
        // OVERLAY_COLOR_NAVMESH_PATH (#A3E635: ~163, 230, 53) blended over dark background
        if g > 170 && r > 110 && g > b.saturating_add(100) {
            lime_path_px += 1;
        }
    }
    assert!(
        violet_edge_px >= 80,
        "expected visible navmesh violet (#8B5CF6) edge pixels, got {violet_edge_px}"
    );
    assert!(
        lime_path_px >= 40,
        "expected visible navmesh lime (#A3E635) path pixels, got {lime_path_px}"
    );

    // 3. Second consecutive capture must produce an identical RGBA8 BLAKE3 digest.
    let (_c2, som2) = pipeline
        .render_offscreen_with_overlays(&dev, &registry, &frame, &target, Some(&navmesh_overlay))
        .expect("render navmesh overlay pass 2");
    assert!(som2.entries.is_empty());
    let px_nav_2 = target
        .readback_rgba8(&dev)
        .expect("readback navmesh overlay pass 2");
    assert_eq!(
        blake3_rgba8_digest(&px_nav_2),
        nav_digest_1,
        "consecutive navmesh overlay captures must be bit-identical"
    );

    let validation_err = pollster::block_on(dev.device().pop_error_scope());
    assert!(
        validation_err.is_none(),
        "unexpected wgpu validation error: {validation_err:?}"
    );
}
