//! Standalone 1080p (`1920x1080`) GPU timestamp benchmark for 2D Radiance Cascades
//! (`RadianceCascades2DPass`) across both [`RenderProfile::WebLite`] (`480x270` active, `480x288`
//! atlas, 4 cascades, 12 ray steps) and [`RenderProfile::IndieStandard`] (`960x540` active,
//! `960x576` atlas, 5 cascades, 16 ray steps).
//!
//! Run with:
//! ```bash
//! cargo run --release -p tethys-render --example bench_rc2d_1080p --locked
//! ```
//!
//! Set `TETHYS_REQUIRE_GPU_BENCH=1` to fail hard when no hardware GPU with `TIMESTAMP_QUERY` is
//! available or if total RC2D time (Scene Map + JFA + Cascades) exceeds `1.0 ms`.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    native::run_benchmark();
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::collections::BTreeMap;

    use tethys_assets::{
        CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex, TextureColorSpace, TextureFilter,
    };
    use tethys_core::Handle;
    use tethys_core::math::{Mat4, Quat, Vec3};
    use tethys_ecs::EntityId;
    use tethys_render::pipeline::rc2d::Rc2dPrepareParams;
    use tethys_render::{
        AdapterPreference, AlphaMode, BillboardMode, CameraProjectionMode, DebugView,
        ExtractedEntity, FrameCounters, GpuResourceRegistry, MaterialTag, MeshTag,
        PresentationFrame, RC2D_INDIE_STANDARD_CASCADES, RC2D_INDIE_STANDARD_RAY_STEPS,
        RC2D_WEB_LITE_CASCADES, RC2D_WEB_LITE_RAY_STEPS, RC2D_WORKGROUP_SIZE,
        RadianceCascades2DConfig, RadianceCascades2DPass, RenderCamera, RenderDevice,
        RenderDeviceConfig, RenderEnvironment, RenderMaterial, RenderProfile,
        SharedPipelineLayouts, SpriteCardInstance,
    };
    use tethys_sim::{GlobalTransform3D, PhysicsPlane, WorldProfile};

    const TARGET_SIZE_1080P: [u32; 2] = [1920, 1080];
    const BUDGET_MS: f64 = 1.0;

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

    fn acquire_bench_device(require_gpu_bench: bool) -> RenderDevice {
        if require_gpu_bench {
            return RenderDevice::new_offscreen(
                RenderDeviceConfig::default()
                    .with_preference(AdapterPreference::HardwareOnly)
                    .with_required_features(wgpu::Features::TIMESTAMP_QUERY),
            )
            .expect(
                "TETHYS_REQUIRE_GPU_BENCH=1 requires a hardware GPU supporting TIMESTAMP_QUERY",
            );
        }

        if let Ok(dev) = RenderDevice::new_offscreen(
            RenderDeviceConfig::default()
                .with_preference(AdapterPreference::Auto)
                .with_required_features(wgpu::Features::TIMESTAMP_QUERY),
        ) {
            return dev;
        }
        if let Ok(dev) = RenderDevice::new_offscreen(
            RenderDeviceConfig::default().with_preference(AdapterPreference::Auto),
        ) {
            return dev;
        }
        RenderDevice::new_offscreen(
            RenderDeviceConfig::default().with_preference(AdapterPreference::SoftwareFallback),
        )
        .expect("failed to initialize offscreen RenderDevice for RC2D 1080p benchmark")
    }

    fn build_hd2d_scene(
        device: &RenderDevice,
        registry: &mut GpuResourceRegistry,
        render_profile: RenderProfile,
    ) -> PresentationFrame {
        let quad = registry
            .upload_mesh(
                device.device(),
                device.queue(),
                "bench_rc2d_quad",
                &make_unit_quad_mesh(),
            )
            .expect("upload quad mesh");

        let crystal_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.25, 0.85, 1.0, 1.0],
                emissive_color: [10.0, 16.0, 22.0],
                cast_shadows: true,
                ..RenderMaterial::default()
            })
            .expect("register crystal mat");
        let torch_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [1.0, 0.65, 0.2, 1.0],
                emissive_color: [18.0, 8.0, 2.0],
                cast_shadows: true,
                ..RenderMaterial::default()
            })
            .expect("register torch mat");
        let wall_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.22, 0.24, 0.28, 1.0],
                emissive_color: [0.0, 0.0, 0.0],
                cast_shadows: true,
                ..RenderMaterial::default()
            })
            .expect("register wall mat");
        let floor_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.45, 0.45, 0.48, 1.0],
                emissive_color: [0.0, 0.0, 0.0],
                cast_shadows: false,
                ..RenderMaterial::default()
            })
            .expect("register floor mat");

        // Alpha-masked cutout foliage/archway occluder sprite texture (16x16 with central cutout).
        let mut mask_rgba = vec![0_u8; 16 * 16 * 4];
        for y in 0..16_u32 {
            for x in 0..16_u32 {
                let idx = ((y * 16 + x) * 4) as usize;
                let in_window = (5..11).contains(&x) && (4..12).contains(&y);
                if in_window {
                    mask_rgba[idx..idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    mask_rgba[idx..idx + 4].copy_from_slice(&[90, 100, 110, 255]);
                }
            }
        }
        let cutout_tex = registry
            .upload_rgba8_texture(
                device.device(),
                device.queue(),
                "bench_rc2d_cutout",
                16,
                16,
                &mask_rgba,
                TextureColorSpace::Srgb,
                TextureFilter::Nearest,
            )
            .expect("upload cutout tex");

        // Emissive lantern sprite texture.
        let lantern_rgba = [255_u8, 210, 100, 255];
        let lantern_tex = registry
            .upload_rgba8_texture(
                device.device(),
                device.queue(),
                "bench_rc2d_lantern",
                1,
                1,
                &lantern_rgba,
                TextureColorSpace::Srgb,
                TextureFilter::Nearest,
            )
            .expect("upload lantern tex");

        let camera = RenderCamera {
            position: [0.0, 0.0, 12.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 60.0,
            projection: CameraProjectionMode::Orthographic {
                ortho_height: 9.0,
                pixels_per_unit: 120.0,
                pixel_snap: false,
            },
        }
        .canonicalized();

        let entities = vec![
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
                crystal_mat,
                [-5.5, 1.8, 0.0],
                [0.9, 1.4, 1.0],
                true,
            ),
            make_entity(3, quad, torch_mat, [5.2, -1.6, 0.0], [0.8, 1.2, 1.0], true),
            make_entity(4, quad, torch_mat, [0.0, 2.8, 0.0], [1.1, 0.7, 1.0], true),
            make_entity(5, quad, wall_mat, [-2.2, 0.5, 0.0], [0.35, 3.6, 1.0], true),
            make_entity(6, quad, wall_mat, [2.4, -0.4, 0.0], [0.35, 3.2, 1.0], true),
            make_entity(7, quad, wall_mat, [0.0, -2.2, 0.0], [4.2, 0.35, 1.0], true),
        ];

        let sprite_cards = vec![
            SpriteCardInstance {
                sort_id: 1,
                world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                    -4.0, -2.1, 0.2,
                ))),
                prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                    Vec3::new(-4.0, -2.1, 0.2),
                )),
                size: [0.7, 0.7],
                albedo_texture: lantern_tex,
                emissive_texture: lantern_tex,
                emissive_factor: [12.0, 7.0, 2.0],
                alpha_mode: AlphaMode::Opaque,
                billboard: BillboardMode::None,
                lit: false,
                cast_shadows: true,
                receive_shadows: false,
                ..SpriteCardInstance::default()
            },
            SpriteCardInstance {
                sort_id: 2,
                world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                    0.2, 0.0, 0.1,
                ))),
                prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                    Vec3::new(0.2, 0.0, 0.1),
                )),
                size: [1.6, 2.6],
                albedo_texture: cutout_tex,
                alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                billboard: BillboardMode::None,
                lit: true,
                cast_shadows: true,
                receive_shadows: false,
                occludes_gi: true,
                ..SpriteCardInstance::default()
            },
            SpriteCardInstance {
                sort_id: 3,
                world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                    4.1, 2.0, 0.1,
                ))),
                prev_world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(
                    Vec3::new(4.1, 2.0, 0.1),
                )),
                size: [1.4, 2.2],
                albedo_texture: cutout_tex,
                alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                billboard: BillboardMode::None,
                lit: true,
                cast_shadows: true,
                receive_shadows: false,
                occludes_gi: true,
                ..SpriteCardInstance::default()
            },
        ];

        PresentationFrame {
            tick: 1,
            prev_tick: 0,
            alpha: 0.0,
            reset_history: true,
            profile: WorldProfile::Hd2D,
            physics_plane: PhysicsPlane::XY,
            viewport: [TARGET_SIZE_1080P[0] as f32, TARGET_SIZE_1080P[1] as f32],
            render_profile,
            debug_view: DebugView::Final,
            scale_factor: 1.0,
            camera,
            prev_camera: None,
            environment: RenderEnvironment::default(),
            directional_light: None,
            punctual_lights: Vec::new(),
            entities,
            sprite_cards,
            joint_palettes: Vec::new(),
            prev_joint_palettes: Vec::new(),
            temporal_frame_index: 0,
            ui_primitives: Vec::new(),
            ui_visuals: BTreeMap::new(),
            audio_commands: Vec::new(),
            static_colliders_3d: None,
        }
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

    struct ProfileExpectation {
        profile: RenderProfile,
        active: [u32; 2],
        atlas: [u32; 2],
        cascades: u32,
        ray_steps: u32,
    }

    fn benchmark_profile(
        device: &RenderDevice,
        layouts: &SharedPipelineLayouts,
        expect: ProfileExpectation,
        require_gpu_bench: bool,
    ) {
        let profile = expect.profile;
        let expected_active = expect.active;
        let expected_atlas = expect.atlas;
        let expected_cascades = expect.cascades;
        let expected_ray_steps = expect.ray_steps;
        let raw_device = device.device();
        let raw_queue = device.queue();
        let info = device.adapter_info();
        let is_software = info.device_type == wgpu::DeviceType::Cpu;
        let has_timestamps = raw_device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY);

        let mut registry = GpuResourceRegistry::new(raw_device, raw_queue);
        let frame = build_hd2d_scene(device, &mut registry, profile);
        let camera_matrices = frame
            .camera
            .compute_camera_matrices(TARGET_SIZE_1080P, frame.profile)
            .expect("compute camera matrices");

        let config = RadianceCascades2DConfig::default();
        let params = config.effective_params(profile);
        assert_eq!(params.cascade_count, expected_cascades);
        assert_eq!(params.ray_step_limit, expected_ray_steps);

        let mut pass = RadianceCascades2DPass::new(raw_device, raw_queue, layouts);
        let prepare_params = Rc2dPrepareParams {
            frame: &frame,
            camera_matrices: &camera_matrices,
            render_size: TARGET_SIZE_1080P,
            params,
            registry: &registry,
            layouts,
        };

        raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

        let warmup_iters = if is_software { 1_usize } else { 3_usize };
        let measured_iters = if is_software { 2_usize } else { 8_usize };

        let query_resources = if has_timestamps {
            let query_set = raw_device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("bench-rc2d-1080p-timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 6,
            });
            let resolve_buffer = raw_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bench-rc2d-1080p-ts-resolve"),
                size: 48,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buffer = raw_device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bench-rc2d-1080p-ts-staging"),
                size: 48,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Some((query_set, resolve_buffer, staging_buffer))
        } else {
            None
        };

        let mut last_dims = None;
        let mut last_total_compute_passes = 0_usize;
        let mut scene_map_samples_ms = Vec::with_capacity(measured_iters);
        let mut jfa_samples_ms = Vec::with_capacity(measured_iters);
        let mut cascade_samples_ms = Vec::with_capacity(measured_iters);

        for iter in 0..(warmup_iters + measured_iters) {
            let prepared = pass
                .prepare_frame(raw_device, raw_queue, &prepare_params)
                .expect("prepare_frame 1080p");
            last_dims = Some(prepared.dims());
            last_total_compute_passes = prepared.total_compute_pass_count();

            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench-rc2d-1080p-encoder"),
            });
            let mut counters = FrameCounters::default();

            if let Some((ref qs, ref resolve_buf, ref staging_buf)) = query_resources {
                let scene_map_ts = wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                };
                let compute_ts_writes = [
                    wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(2),
                        end_of_pass_write_index: Some(3),
                    },
                    wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(4),
                        end_of_pass_write_index: Some(5),
                    },
                ];
                pass.encode_all_passes_with_timestamps(
                    &mut encoder,
                    &registry,
                    &prepared,
                    Some(scene_map_ts),
                    Some(&compute_ts_writes),
                    Some(&mut counters),
                )
                .expect("encode RC2D passes with timestamps");

                encoder.resolve_query_set(qs, 0..6, resolve_buf, 0);
                encoder.copy_buffer_to_buffer(resolve_buf, 0, staging_buf, 0, 48);
                raw_queue.submit(core::iter::once(encoder.finish()));

                let ts = readback_timestamps_6(device, staging_buf);
                if iter >= warmup_iters {
                    let period_ns = f64::from(raw_queue.get_timestamp_period());
                    let scene_ms = (ts[1].saturating_sub(ts[0]) as f64) * period_ns * 1e-6;
                    let jfa_ms = (ts[3].saturating_sub(ts[2]) as f64) * period_ns * 1e-6;
                    let cas_ms = (ts[5].saturating_sub(ts[4]) as f64) * period_ns * 1e-6;
                    scene_map_samples_ms.push(scene_ms);
                    jfa_samples_ms.push(jfa_ms);
                    cascade_samples_ms.push(cas_ms);
                }
            } else {
                pass.encode_all_passes_with_timestamps(
                    &mut encoder,
                    &registry,
                    &prepared,
                    None,
                    None,
                    Some(&mut counters),
                )
                .expect("encode RC2D passes");
                raw_queue.submit(core::iter::once(encoder.finish()));
                raw_device
                    .poll(wgpu::PollType::Wait)
                    .expect("poll wait for RC2D 1080p execution");
            }
        }

        let validation_err = pollster::block_on(raw_device.pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error during {profile:?} 1080p benchmark: {validation_err:?}"
        );

        let dims = last_dims.expect("at least one iteration executed");
        assert_eq!(dims.active_size, expected_active);
        assert_eq!(dims.atlas_size, expected_atlas);
        assert_eq!(
            pass.target_allocation_count(),
            1,
            "steady-state 1080p iterations must incur zero target reallocation churn"
        );

        let targets = pass.targets().expect("cached RC2D targets allocated");
        let cached_vram_bytes = targets.estimated_vram_bytes();
        let dispatch_x = dims.atlas_size[0].div_ceil(RC2D_WORKGROUP_SIZE);
        let dispatch_y = dims.atlas_size[1].div_ceil(RC2D_WORKGROUP_SIZE);

        if !jfa_samples_ms.is_empty() {
            scene_map_samples_ms.sort_by(f64::total_cmp);
            jfa_samples_ms.sort_by(f64::total_cmp);
            cascade_samples_ms.sort_by(f64::total_cmp);
            let mid = jfa_samples_ms.len() / 2;
            let scene_map_ms = scene_map_samples_ms[mid];
            let jfa_ms = jfa_samples_ms[mid];
            let cascade_ms = cascade_samples_ms[mid];
            let total_ms = scene_map_ms + jfa_ms + cascade_ms;

            println!(
                "profile={profile:?} render={}x{} active={}x{} atlas={}x{} cascades={} ray_steps={} workgroups={}x{} compute_passes={} cached_vram_bytes={} scene_map_ms={scene_map_ms:.4} jfa_ms={jfa_ms:.4} cascade_ms={cascade_ms:.4} total_ms={total_ms:.4}",
                TARGET_SIZE_1080P[0],
                TARGET_SIZE_1080P[1],
                dims.active_size[0],
                dims.active_size[1],
                dims.atlas_size[0],
                dims.atlas_size[1],
                params.cascade_count,
                params.ray_step_limit,
                dispatch_x,
                dispatch_y,
                last_total_compute_passes,
                cached_vram_bytes,
            );

            if !is_software || require_gpu_bench {
                assert!(
                    total_ms <= BUDGET_MS,
                    "{profile:?} 1080p RC2D total time {total_ms:.4} ms (scene_map={scene_map_ms:.4}, jfa={jfa_ms:.4}, cascade={cascade_ms:.4}) exceeded {BUDGET_MS:.2} ms budget on hardware adapter '{}'",
                    info.name
                );
            } else {
                println!(
                    "note: software CPU rasterizer '{}' ({:?}); hardware <= {BUDGET_MS:.1} ms timing budget requires a hardware GPU with TIMESTAMP_QUERY",
                    info.name, info.device_type
                );
            }
        } else {
            println!(
                "profile={profile:?} render={}x{} active={}x{} atlas={}x{} cascades={} ray_steps={} workgroups={}x{} compute_passes={} cached_vram_bytes={} timestamps=unsupported",
                TARGET_SIZE_1080P[0],
                TARGET_SIZE_1080P[1],
                dims.active_size[0],
                dims.active_size[1],
                dims.atlas_size[0],
                dims.atlas_size[1],
                params.cascade_count,
                params.ray_step_limit,
                dispatch_x,
                dispatch_y,
                last_total_compute_passes,
                cached_vram_bytes,
            );
            println!(
                "note: adapter '{}' ({:?}) lacks TIMESTAMP_QUERY; hardware <= {BUDGET_MS:.1} ms timing budget requires a hardware GPU with TIMESTAMP_QUERY",
                info.name, info.device_type
            );
            assert!(
                !require_gpu_bench,
                "TETHYS_REQUIRE_GPU_BENCH=1 requires TIMESTAMP_QUERY support"
            );
        }
    }

    pub fn run_benchmark() {
        let require_gpu_bench = std::env::var("TETHYS_REQUIRE_GPU_BENCH")
            .ok()
            .is_some_and(|v| v == "1");
        let device = acquire_bench_device(require_gpu_bench);
        let info = device.adapter_info();
        println!(
            "RC2D 1080p Benchmark adapter='{}' backend={:?} device_type={:?} timestamp_query={}",
            info.name,
            info.backend,
            info.device_type,
            device
                .device()
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY)
        );

        let layouts = SharedPipelineLayouts::new(device.device())
            .expect("create SharedPipelineLayouts for benchmark");

        benchmark_profile(
            &device,
            &layouts,
            ProfileExpectation {
                profile: RenderProfile::WebLite,
                active: [480, 270],
                atlas: [480, 288],
                cascades: RC2D_WEB_LITE_CASCADES,
                ray_steps: RC2D_WEB_LITE_RAY_STEPS,
            },
            require_gpu_bench,
        );
        benchmark_profile(
            &device,
            &layouts,
            ProfileExpectation {
                profile: RenderProfile::IndieStandard,
                active: [960, 540],
                atlas: [960, 576],
                cascades: RC2D_INDIE_STANDARD_CASCADES,
                ray_steps: RC2D_INDIE_STANDARD_RAY_STEPS,
            },
            require_gpu_bench,
        );
    }
}
