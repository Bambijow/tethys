//! Standalone 1080p (`1920x1080`) benchmark for Real-Time 3D SDF + Irradiance Probe Global
//! Illumination (`Gi3dPass` inside [`tethys_render::ForwardPlusPipeline`]) across both
//! [`RenderProfile::IndieStandard`] (active GI3D passes, zero steady-state bind-group/VRAM churn,
//! `<= 16.6 ms` / `>= 60 FPS` hardware frame budget) and [`RenderProfile::WebLite`] (strict bypass:
//! 0 GI3D passes executed and 0 GI3D VRAM allocated).
//!
//! Run with:
//! ```bash
//! cargo run --release -p tethys-render --example bench_gi3d_1080p --locked
//! ```
//!
//! Set `TETHYS_REQUIRE_GPU_BENCH=1` to fail hard when no hardware GPU is available or if steady-
//! state 1080p `IndieStandard` frame time exceeds `16.6 ms` (`< 60 FPS`).

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    native::run_benchmark();
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::sync::Arc;

    use tethys_assets::{CookedMesh, CookedMeshLod, CookedMeshSdf, CookedSubmesh, CookedVertex};
    use tethys_core::Handle;
    use tethys_core::math::{Mat4, Quat, Vec3};
    use tethys_ecs::EntityId;
    use tethys_render::{
        AdapterPreference, CameraProjectionMode, DebugView, DirectionalLight, ExtractedEntity,
        ForwardPlusPipeline, Gi3dConfig, GpuResourceRegistry, MaterialTag, MeshTag,
        OffscreenTarget, PASS_GI3D_PROBE_DEBUG, PASS_GI3D_PROBE_UPDATE, PresentationFrame,
        PunctualLight, PunctualLightKind, RenderCamera, RenderDevice, RenderDeviceConfig,
        RenderEnvironment, RenderMaterial, RenderProfile, SdfTag,
    };
    use tethys_sim::{
        GlobalTransform3D, PhysicsPlane, StaticColliderSet3D, StaticColliderSpec3D, WorldProfile,
    };

    const TARGET_SIZE_1080P: [u32; 2] = [1920, 1080];
    const FRAME_BUDGET_MS: f64 = 16.6;

    /// Scoped host wall-clock timing helper for benchmark frame telemetry.
    #[allow(clippy::disallowed_types)]
    fn measure_wall_ms<T>(f: impl FnOnce() -> T) -> (T, f64) {
        let start = std::time::Instant::now();
        let out = f();
        (out, start.elapsed().as_secs_f64() * 1000.0)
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
            let pz = bounds_min[2]
                + ((z as f32 + 0.5) / (dims[2] as f32)) * (bounds_max[2] - bounds_min[2]);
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

    fn acquire_bench_device(require_gpu_bench: bool) -> RenderDevice {
        if require_gpu_bench {
            return RenderDevice::new_offscreen(
                RenderDeviceConfig::default().with_preference(AdapterPreference::HardwareOnly),
            )
            .expect("TETHYS_REQUIRE_GPU_BENCH=1 requires a hardware GPU adapter");
        }
        if let Ok(dev) = RenderDevice::new_offscreen(
            RenderDeviceConfig::default().with_preference(AdapterPreference::Auto),
        ) {
            return dev;
        }
        RenderDevice::new_offscreen(
            RenderDeviceConfig::default().with_preference(AdapterPreference::SoftwareFallback),
        )
        .expect("failed to initialize offscreen RenderDevice for GI3D 1080p benchmark")
    }

    struct CorridorSceneAssets {
        box_mesh: Handle<MeshTag>,
        box_sdf: Handle<SdfTag>,
        sdf_slab_vram_bytes: u64,
        wall_mat: Handle<MaterialTag>,
        accent_mat: Handle<MaterialTag>,
        floor_mat: Handle<MaterialTag>,
        door_mat: Handle<MaterialTag>,
        static_colliders: Arc<StaticColliderSet3D>,
    }

    fn setup_corridor_scene(
        device: &RenderDevice,
        registry: &mut GpuResourceRegistry,
    ) -> CorridorSceneAssets {
        let box_mesh = registry
            .upload_mesh(
                device.device(),
                device.queue(),
                "bench_gi3d_box",
                &build_unit_box_mesh(),
            )
            .expect("upload box mesh");
        let vram_before_sdf = registry.uploaded_vram_bytes();
        let box_sdf = registry
            .upload_mesh_sdf(
                device.device(),
                device.queue(),
                "bench_gi3d_box_sdf",
                &bake_unit_box_sdf(),
            )
            .expect("upload box sdf");
        let vram_after_sdf = registry.uploaded_vram_bytes();
        let sdf_slab_vram_bytes = vram_after_sdf.saturating_sub(vram_before_sdf);

        let wall_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.82, 0.80, 0.76, 1.0],
                roughness: 0.85,
                metallic: 0.0,
                ..RenderMaterial::default()
            })
            .expect("register wall_mat");
        let accent_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.85, 0.25, 0.16, 1.0],
                roughness: 0.75,
                metallic: 0.0,
                ..RenderMaterial::default()
            })
            .expect("register accent_mat");
        let floor_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.42, 0.44, 0.48, 1.0],
                roughness: 0.72,
                metallic: 0.05,
                ..RenderMaterial::default()
            })
            .expect("register floor_mat");
        let door_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.22, 0.34, 0.48, 1.0],
                roughness: 0.60,
                metallic: 0.15,
                ..RenderMaterial::default()
            })
            .expect("register door_mat");

        let mut static_builder = StaticColliderSet3D::builder();
        let static_boxes: [([f32; 3], [f32; 3]); 8] = [
            ([0.0, -0.25, 0.0], [5.0, 0.25, 6.0]), // floor
            ([0.0, 3.25, 0.0], [5.0, 0.25, 6.0]),  // ceiling
            ([-4.8, 1.5, 0.0], [0.2, 1.5, 6.0]),   // west wall
            ([4.8, 1.5, 0.0], [0.2, 1.5, 6.0]),    // east wall
            ([0.0, 1.5, -5.8], [5.0, 1.5, 0.2]),   // north wall
            ([0.0, 1.5, 5.8], [5.0, 1.5, 0.2]),    // south wall
            ([-2.9, 1.5, 0.0], [1.9, 1.5, 0.2]),   // divider left
            ([2.9, 1.5, 0.0], [1.9, 1.5, 0.2]),    // divider right
        ];
        for (pos, half) in static_boxes {
            static_builder.add_collider(StaticColliderSpec3D::cuboid(
                Vec3::from_array(pos),
                Vec3::from_array(half),
            ));
        }
        let static_colliders = static_builder.build_arc().expect("build static colliders");

        CorridorSceneAssets {
            box_mesh,
            box_sdf,
            sdf_slab_vram_bytes,
            wall_mat,
            accent_mat,
            floor_mat,
            door_mat,
            static_colliders,
        }
    }

    fn build_corridor_frame(
        assets: &CorridorSceneAssets,
        render_profile: RenderProfile,
        tick: u64,
        door_x: f32,
    ) -> PresentationFrame {
        let camera = RenderCamera {
            position: [0.0, 1.65, 4.4],
            target: [0.0, 1.35, -3.5],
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
                assets.box_mesh,
                assets.box_sdf,
                assets.floor_mat,
                [0.0, -0.25, 0.0],
                [10.0, 0.5, 12.0],
                true,
            ),
            make_entity_3d(
                2,
                assets.box_mesh,
                assets.box_sdf,
                assets.wall_mat,
                [0.0, 3.25, 0.0],
                [10.0, 0.5, 12.0],
                true,
            ),
            make_entity_3d(
                3,
                assets.box_mesh,
                assets.box_sdf,
                assets.accent_mat,
                [-4.8, 1.5, 0.0],
                [0.4, 3.0, 12.0],
                true,
            ),
            make_entity_3d(
                4,
                assets.box_mesh,
                assets.box_sdf,
                assets.wall_mat,
                [4.8, 1.5, 0.0],
                [0.4, 3.0, 12.0],
                true,
            ),
            make_entity_3d(
                5,
                assets.box_mesh,
                assets.box_sdf,
                assets.wall_mat,
                [0.0, 1.5, -5.8],
                [10.0, 3.0, 0.4],
                true,
            ),
            make_entity_3d(
                6,
                assets.box_mesh,
                assets.box_sdf,
                assets.wall_mat,
                [0.0, 1.5, 5.8],
                [10.0, 3.0, 0.4],
                true,
            ),
            make_entity_3d(
                7,
                assets.box_mesh,
                assets.box_sdf,
                assets.wall_mat,
                [-2.9, 1.5, 0.0],
                [3.8, 3.0, 0.4],
                true,
            ),
            make_entity_3d(
                8,
                assets.box_mesh,
                assets.box_sdf,
                assets.wall_mat,
                [2.9, 1.5, 0.0],
                [3.8, 3.0, 0.4],
                true,
            ),
            // Dynamic non-uniformly scaled thin door `(2.0, 2.5, 0.12)` sliding along X.
            make_entity_3d(
                9,
                assets.box_mesh,
                assets.box_sdf,
                assets.door_mat,
                [door_x, 1.25, 0.0],
                [2.0, 2.5, 0.12],
                true,
            ),
        ];

        PresentationFrame {
            tick,
            prev_tick: tick.saturating_sub(1),
            alpha: 1.0,
            reset_history: tick <= 1,
            profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XZ,
            viewport: [TARGET_SIZE_1080P[0] as f32, TARGET_SIZE_1080P[1] as f32],
            render_profile,
            debug_view: DebugView::Final,
            scale_factor: 1.0,
            camera,
            environment: RenderEnvironment {
                ambient_color: [0.08, 0.10, 0.14],
                ambient_intensity: 0.15,
                clear_color: [0.04, 0.05, 0.08, 1.0],
            },
            directional_light: Some(DirectionalLight {
                direction: [-0.35, -0.82, -0.45],
                color: [1.0, 0.96, 0.90],
                intensity: 1.6,
                cast_shadows: true,
                ..DirectionalLight::default()
            }),
            punctual_lights: vec![
                PunctualLight {
                    id: 1,
                    priority: 10,
                    position: [-2.2, 2.1, -3.0],
                    color: [1.0, 0.78, 0.45],
                    intensity: 28.0,
                    range: 7.5,
                    kind: PunctualLightKind::Point,
                },
                PunctualLight {
                    id: 2,
                    priority: 8,
                    position: [2.2, 1.8, 2.8],
                    color: [0.45, 0.75, 1.0],
                    intensity: 18.0,
                    range: 6.5,
                    kind: PunctualLightKind::Point,
                },
            ],
            entities,
            temporal_frame_index: tick,
            static_colliders_3d: Some(Arc::clone(&assets.static_colliders)),
            ..PresentationFrame::default()
        }
    }

    fn benchmark_indie_standard(device: &RenderDevice, require_gpu_bench: bool) {
        let info = device.adapter_info();
        let is_software = info.is_software;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target =
            OffscreenTarget::new(device, TARGET_SIZE_1080P[0], TARGET_SIZE_1080P[1], format)
                .expect("create 1080p OffscreenTarget");
        let mut pipeline =
            ForwardPlusPipeline::new(device, format).expect("create ForwardPlusPipeline");
        pipeline
            .set_gi3d_config(Gi3dConfig::default())
            .expect("configure default Gi3dConfig");

        let mut registry = GpuResourceRegistry::new(device.device(), device.queue());
        let assets = setup_corridor_scene(device, &mut registry);

        device
            .device()
            .push_error_scope(wgpu::ErrorFilter::Validation);

        // Two warmup frames establish both ping-pong bind groups so steady-state iterations have
        // zero bind-group creation, zero probe re-placement, and zero VRAM churn.
        let warmup_iters = 2_u64;
        let measured_iters = if is_software { 2_u64 } else { 10_u64 };

        for i in 1..=warmup_iters {
            let door_x = if i % 2 == 0 { 0.8 } else { 0.0 };
            let frame = build_corridor_frame(&assets, RenderProfile::IndieStandard, i, door_x);
            let _ = pipeline
                .render_offscreen(device, &registry, &frame, &target)
                .expect("warmup IndieStandard 1080p render");
            device
                .device()
                .poll(wgpu::PollType::Wait)
                .expect("poll wait warmup");
        }

        let placements_after_warmup = pipeline.gi3d_pass().placement_count();
        let sample_bgs_after_warmup = pipeline.gi3d_pass().sample_bind_group_creation_count();
        let gi3d_vram_after_warmup = pipeline.gi3d_pass().persistent_vram_bytes();
        assert_eq!(
            placements_after_warmup, 1,
            "static corridor must place probes exactly once"
        );
        assert!(
            gi3d_vram_after_warmup > 0,
            "IndieStandard GI3D must allocate GPU probe & SDF buffers"
        );

        let mut frame_times_ms = Vec::with_capacity(measured_iters as usize);
        let mut last_executed_gi3d = false;
        for m in 0..measured_iters {
            let tick = warmup_iters + m + 1;
            let door_x = 0.25 * (m as f32);
            let frame = build_corridor_frame(&assets, RenderProfile::IndieStandard, tick, door_x);

            let (_, elapsed_ms) = measure_wall_ms(|| {
                let _counters = pipeline
                    .render_offscreen(device, &registry, &frame, &target)
                    .expect("measured IndieStandard 1080p render");
                device
                    .device()
                    .poll(wgpu::PollType::Wait)
                    .expect("poll wait measured frame");
            });
            frame_times_ms.push(elapsed_ms);

            last_executed_gi3d = pipeline
                .last_executed_pass_names()
                .iter()
                .any(|p| p == PASS_GI3D_PROBE_UPDATE);
            assert!(
                last_executed_gi3d,
                "PASS_GI3D_PROBE_UPDATE must execute on every IndieStandard Full3D frame"
            );
            assert_eq!(
                pipeline.gi3d_pass().placement_count(),
                placements_after_warmup,
                "steady-state frames must incur zero probe re-placement churn"
            );
            assert_eq!(
                pipeline.gi3d_pass().sample_bind_group_creation_count(),
                sample_bgs_after_warmup,
                "steady-state frames must incur zero @group(3) bind-group creation churn"
            );
            assert_eq!(
                pipeline.gi3d_pass().persistent_vram_bytes(),
                gi3d_vram_after_warmup,
                "steady-state frames must incur zero GI3D VRAM churn"
            );
        }

        let validation_err = pollster::block_on(device.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error during IndieStandard 1080p benchmark: {validation_err:?}"
        );

        frame_times_ms.sort_by(f64::total_cmp);
        let median_ms = frame_times_ms[frame_times_ms.len() / 2];
        let fps = if median_ms > 0.0 {
            1000.0 / median_ms
        } else {
            0.0
        };
        let active_probes = pipeline
            .gi3d_probe_grid()
            .map_or(0, |grid| grid.active_count);
        let total_probes = pipeline
            .gi3d_probe_grid()
            .map_or(0, |grid| grid.probes.len());

        println!(
            "profile=IndieStandard render={}x{} active_probes={}/{} gi3d_pass_active={} gi3d_vram_bytes={} sdf_slab_vram_bytes={} registry_vram_bytes={} placements={} sample_bg_creations={} median_frame_ms={median_ms:.3} fps={fps:.1}",
            TARGET_SIZE_1080P[0],
            TARGET_SIZE_1080P[1],
            active_probes,
            total_probes,
            last_executed_gi3d,
            gi3d_vram_after_warmup,
            assets.sdf_slab_vram_bytes,
            registry.uploaded_vram_bytes(),
            placements_after_warmup,
            sample_bgs_after_warmup,
        );

        if !is_software || require_gpu_bench {
            assert!(
                median_ms <= FRAME_BUDGET_MS,
                "IndieStandard 1080p median frame time {median_ms:.3} ms ({fps:.1} FPS) exceeded {FRAME_BUDGET_MS:.1} ms (60 FPS) budget on hardware adapter '{}'",
                info.name
            );
        } else {
            println!(
                "note: software CPU rasterizer '{}' ({:?}); hardware <= {FRAME_BUDGET_MS:.1} ms (>= 60 FPS) timing budget requires a hardware GPU",
                info.name, info.device_type
            );
        }
    }

    fn benchmark_weblite_bypass(device: &RenderDevice) {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target =
            OffscreenTarget::new(device, TARGET_SIZE_1080P[0], TARGET_SIZE_1080P[1], format)
                .expect("create 1080p WebLite OffscreenTarget");
        let mut pipeline =
            ForwardPlusPipeline::new(device, format).expect("create WebLite ForwardPlusPipeline");
        let mut registry = GpuResourceRegistry::new(device.device(), device.queue());
        let assets = setup_corridor_scene(device, &mut registry);

        device
            .device()
            .push_error_scope(wgpu::ErrorFilter::Validation);

        let frame = build_corridor_frame(&assets, RenderProfile::WebLite, 1, 0.0);
        let (_, elapsed_ms) = measure_wall_ms(|| {
            let _counters = pipeline
                .render_offscreen(device, &registry, &frame, &target)
                .expect("render WebLite 1080p frame");
            device
                .device()
                .poll(wgpu::PollType::Wait)
                .expect("poll wait WebLite");
        });

        let gi3d_passes_executed = pipeline
            .last_executed_pass_names()
            .iter()
            .filter(|p| p.as_str() == PASS_GI3D_PROBE_UPDATE || p.as_str() == PASS_GI3D_PROBE_DEBUG)
            .count();
        let gi3d_vram_bytes = pipeline.gi3d_pass().persistent_vram_bytes();
        assert_eq!(
            gi3d_passes_executed, 0,
            "WebLite must execute 0 GI3D passes on Full3D"
        );
        assert_eq!(
            gi3d_vram_bytes, 0,
            "WebLite must allocate 0 GI3D VRAM bytes on Full3D"
        );

        let validation_err = pollster::block_on(device.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error during WebLite 1080p benchmark: {validation_err:?}"
        );

        println!(
            "profile=WebLite render={}x{} gi3d_passes_executed={} gi3d_vram_bytes={} frame_ms={elapsed_ms:.3}",
            TARGET_SIZE_1080P[0], TARGET_SIZE_1080P[1], gi3d_passes_executed, gi3d_vram_bytes,
        );
    }

    pub fn run_benchmark() {
        let require_gpu_bench = std::env::var("TETHYS_REQUIRE_GPU_BENCH")
            .ok()
            .is_some_and(|v| v == "1");
        let device = acquire_bench_device(require_gpu_bench);
        let info = device.adapter_info();
        println!(
            "GI3D 1080p Benchmark adapter='{}' backend={:?} device_type={:?} is_software={}",
            info.name, info.backend, info.device_type, info.is_software
        );

        benchmark_indie_standard(&device, require_gpu_bench);
        benchmark_weblite_bypass(&device);
    }
}
