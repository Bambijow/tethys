//! End-to-end Lavapipe (software Vulkan) offscreen rendering, render-graph execution,
//! non-256-aligned RGBA8 readback, and generation-bounded pool eviction integration tests.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use tethys_render::{
    AdapterPreference, BufferDesc, DEFAULT_POOL_TTL_FRAMES, ExternalBindings, OffscreenTarget,
    PassCallback, PassId, RenderDevice, RenderDeviceConfig, RenderGraphBuilder,
    RenderGraphExecutor, TextureDesc, blake3_rgba8_digest, padded_bytes_per_row,
};

const TRIANGLE_SHADER_WGSL: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-0.6, -0.6),
        vec2<f32>(0.6, -0.6),
        vec2<f32>(0.0, 0.6),
    );
    let pos = positions[idx];
    return vec4<f32>(pos, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

static LAVAPIPE_MUTEX: Mutex<()> = Mutex::new(());

fn acquire_lavapipe_device() -> Option<(MutexGuard<'static, ()>, RenderDevice)> {
    let guard = LAVAPIPE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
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

fn rgba_pixel_at(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let offset = ((y * width + x) * 4) as usize;
    [
        pixels[offset],
        pixels[offset + 1],
        pixels[offset + 2],
        pixels[offset + 3],
    ]
}

#[test]
fn lavapipe_offscreen_render_graph_reproducible_and_culls_dead_pass() {
    let Some((_lavapipe_guard, device)) = acquire_lavapipe_device() else {
        return;
    };

    let width = 64;
    let height = 64;
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let target = OffscreenTarget::new(&device, width, height, format)
        .expect("allocate 64x64 offscreen target");

    let mut builder = RenderGraphBuilder::new();
    let tri_target = builder
        .create_transient_texture(TextureDesc::new_2d(
            "tri_target",
            width,
            height,
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        ))
        .expect("create tri_target");
    let dead_target = builder
        .create_transient_texture(TextureDesc::new_2d(
            "dead_target",
            width,
            height,
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        ))
        .expect("create dead_target");
    let final_output = builder
        .import_external_texture(target.texture_desc("final_output"))
        .expect("import final_output");
    let aliased_post = builder
        .create_transient_texture(TextureDesc::new_2d(
            "aliased_post",
            width,
            height,
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        ))
        .expect("create aliased_post");

    let triangle_pass = builder
        .add_pass("triangle_pass", |p| {
            p.write(tri_target);
        })
        .expect("add triangle_pass");
    let dead_pass = builder
        .add_pass("dead_pass", |p| {
            p.write(dead_target);
        })
        .expect("add dead_pass");
    let copy_pass = builder
        .add_pass("copy_pass", |p| {
            p.read(tri_target).write(final_output);
        })
        .expect("add copy_pass");
    let post_marker_pass = builder
        .add_pass("post_marker_pass", |p| {
            p.write(aliased_post)
                .after(copy_pass)
                .with_side_effects(true);
        })
        .expect("add post_marker_pass");

    builder.pin_output(final_output).expect("pin final_output");

    let compiled = builder.compile().expect("compile render graph");

    // Verify dead-pass culling and topological order.
    let surviving_names: Vec<&str> = compiled
        .compiled_passes
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(
        surviving_names,
        vec!["triangle_pass", "copy_pass", "post_marker_pass"]
    );
    assert_eq!(compiled.culled_pass_ids, vec![dead_pass]);

    // Verify tri_target and aliased_post alias into ONE PhysicalSlotId with unioned usages
    // and first-write discard handoff on the reused slot.
    let tri_slot_id = compiled.resource_to_slot[&tri_target];
    let aliased_slot_id = compiled.resource_to_slot[&aliased_post];
    assert_eq!(
        tri_slot_id, aliased_slot_id,
        "tri_target and aliased_post must alias into one physical slot"
    );
    let shared_slot = compiled
        .physical_slot(tri_slot_id)
        .expect("shared physical slot");
    assert_eq!(
        shared_slot.kind.texture_usage(),
        Some(
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING
        )
    );
    assert_eq!(compiled.physical_slots.len(), 1);
    assert_eq!(compiled.aliased_resource_slots, 1);

    let post_handoff = compiled.compiled_passes[2]
        .first_write_discards
        .iter()
        .find(|h| h.resource == aliased_post)
        .expect("post_marker_pass must declare first_write_discard handoff for aliased_post");
    assert!(post_handoff.first_write_discard);
    assert!(post_handoff.is_reused_slot);
    assert_eq!(post_handoff.physical_slot, tri_slot_id);

    // Build triangle render pipeline.
    let shader = device
        .device()
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-test-triangle-shader"),
            source: wgpu::ShaderSource::Wgsl(TRIANGLE_SHADER_WGSL.into()),
        });
    let pipeline_layout = device
        .device()
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-test-triangle-layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });
    let pipeline = device
        .device()
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tethys-test-triangle-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

    let dead_pass_ran = Arc::new(AtomicBool::new(false));
    let mut executor = RenderGraphExecutor::new();
    let mut externals = ExternalBindings::new();
    externals.bind_offscreen_target(final_output, &target);

    let mut run_once = || {
        let dead_flag = Arc::clone(&dead_pass_ran);
        let mut callbacks: BTreeMap<PassId, PassCallback<'_>> = BTreeMap::new();

        callbacks.insert(
            triangle_pass,
            Box::new(|ctx| {
                assert!(
                    ctx.should_discard_on_write(tri_target),
                    "triangle_pass must receive first_write_discard for tri_target"
                );
                let view = ctx.texture_view(tri_target)?;
                {
                    let mut rpass = ctx
                        .encoder()
                        .begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("triangle_pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color {
                                        r: 0.0,
                                        g: 0.0,
                                        b: 1.0,
                                        a: 1.0,
                                    }),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                    rpass.set_pipeline(&pipeline);
                    rpass.draw(0..3, 0..1);
                }
                ctx.counters.record_draw(3, 1);
                Ok(())
            }),
        );

        callbacks.insert(
            dead_pass,
            Box::new(move |_ctx| {
                dead_flag.store(true, Ordering::SeqCst);
                Ok(())
            }),
        );

        callbacks.insert(
            copy_pass,
            Box::new(|ctx| {
                let src = ctx.texture(tri_target)?;
                let dst = ctx.texture(final_output)?;
                ctx.encoder().copy_texture_to_texture(
                    src.as_image_copy(),
                    dst.as_image_copy(),
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                Ok(())
            }),
        );

        callbacks.insert(
            post_marker_pass,
            Box::new(|ctx| {
                assert!(
                    ctx.should_discard_on_write(aliased_post),
                    "post_marker_pass must receive first_write_discard for aliased_post"
                );
                let handoff = ctx
                    .first_write_discards()
                    .iter()
                    .find(|h| h.resource == aliased_post)
                    .expect("aliased_post handoff");
                assert!(handoff.is_reused_slot);

                let view = ctx.texture_view(aliased_post)?;
                let _rpass = ctx
                    .encoder()
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("post_marker_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.0,
                                    g: 1.0,
                                    b: 0.0,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                Ok(())
            }),
        );

        let counters = executor
            .execute(&device, &compiled, &externals, &mut callbacks)
            .expect("execute render graph");
        let pixels = target
            .readback_rgba8(&device)
            .expect("readback 64x64 RGBA8 pixels");
        let digest = blake3_rgba8_digest(&pixels);
        (counters, pixels, digest)
    };

    let (counters_1, pixels_1, digest_1) = run_once();
    let (counters_2, pixels_2, digest_2) = run_once();

    // Bit-for-bit reproducibility across runs.
    assert_eq!(pixels_1.len(), (width * height * 4) as usize);
    assert_eq!(pixels_1, pixels_2);
    assert_eq!(digest_1, digest_2);
    assert_eq!(counters_1, counters_2);

    // Center pixel hits the red triangle; top-left corner preserves the blue clear color.
    assert_eq!(rgba_pixel_at(&pixels_1, width, 32, 32), [255, 0, 0, 255]);
    assert_eq!(rgba_pixel_at(&pixels_1, width, 0, 0), [0, 0, 255, 255]);

    // Culled dead_pass callback must never execute.
    assert!(
        !dead_pass_ran.load(Ordering::SeqCst),
        "culled dead_pass callback must never run"
    );

    // Deterministic architectural counters & VRAM aliasing accounting.
    assert_eq!(counters_1.draw_calls, 1);
    assert_eq!(counters_1.triangles, 1);
    assert_eq!(counters_1.executed_passes, 3);
    assert_eq!(counters_1.culled_passes, 1);
    assert!(
        counters_1.transient_vram_aliased_bytes < counters_1.transient_vram_unaliased_bytes,
        "aliased transient VRAM ({}) must be strictly less than unaliased ({})",
        counters_1.transient_vram_aliased_bytes,
        counters_1.transient_vram_unaliased_bytes
    );
    assert_eq!(
        counters_1.vram_estimate_bytes,
        counters_1.persistent_vram_bytes + counters_1.transient_vram_aliased_bytes
    );
}

#[test]
fn lavapipe_non_256_aligned_readback_strips_row_padding() {
    let Some((_lavapipe_guard, device)) = acquire_lavapipe_device() else {
        return;
    };

    let width = 37_u32;
    let height = 19_u32;
    assert_eq!(width * 4, 148);
    assert_ne!((width * 4) % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    assert_eq!(padded_bytes_per_row(width, 4), 256);

    let target = OffscreenTarget::new(&device, width, height, wgpu::TextureFormat::Rgba8Unorm)
        .expect("allocate 37x19 offscreen target");

    let mut encoder = device
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("non-256-aligned-clear-encoder"),
        });
    {
        let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("solid_clear_37x19"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target.view(),
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 64.0 / 255.0,
                        g: 128.0 / 255.0,
                        b: 192.0 / 255.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
    }
    device.queue().submit(core::iter::once(encoder.finish()));

    let pixels = target
        .readback_rgba8(&device)
        .expect("readback 37x19 RGBA8 pixels");
    assert_eq!(pixels.len(), (width * height * 4) as usize);

    let expected_pixel = [64_u8, 128, 192, 255];
    for (idx, chunk) in pixels.chunks_exact(4).enumerate() {
        assert_eq!(
            chunk, expected_pixel,
            "pixel {idx} mismatch after stripping 256-byte row padding"
        );
    }
}

#[test]
fn executor_pool_evicts_after_ttl_and_on_surface_resize() {
    let Some((_lavapipe_guard, device)) = acquire_lavapipe_device() else {
        return;
    };

    let mut builder = RenderGraphBuilder::new();
    let scratch_tex = builder
        .create_transient_texture(TextureDesc::new_2d(
            "scratch_tex",
            32,
            32,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        ))
        .expect("create scratch_tex");
    let scratch_buf = builder
        .create_transient_buffer(BufferDesc::new(
            "scratch_buf",
            256,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ))
        .expect("create scratch_buf");

    let alloc_pass = builder
        .add_pass("alloc_pass", |p| {
            p.write(scratch_tex)
                .write(scratch_buf)
                .with_side_effects(true);
        })
        .expect("add alloc_pass");

    let alloc_graph = builder.compile().expect("compile allocating graph");
    let empty_graph = RenderGraphBuilder::new()
        .compile()
        .expect("compile empty graph");

    let mut executor = RenderGraphExecutor::new();
    assert_eq!(executor.ttl_frames(), DEFAULT_POOL_TTL_FRAMES);
    assert_eq!(executor.pooled_resource_count(), 0);
    assert_eq!(executor.frame_generation(), 0);

    let externals = ExternalBindings::new();

    // Frame 1: allocates 1 pooled transient texture + 1 pooled transient buffer.
    {
        let mut callbacks: BTreeMap<PassId, PassCallback<'_>> = BTreeMap::new();
        callbacks.insert(
            alloc_pass,
            Box::new(|ctx| {
                let _view = ctx.texture_view(scratch_tex)?;
                let _buf = ctx.buffer(scratch_buf)?;
                Ok(())
            }),
        );
        executor
            .execute(&device, &alloc_graph, &externals, &mut callbacks)
            .expect("execute frame 1");
    }
    assert_eq!(executor.frame_generation(), 1);
    assert_eq!(executor.pooled_resource_count(), 2);

    // Frames 2..=3: unused frames within DEFAULT_POOL_TTL_FRAMES (2) retain pooled resources.
    let mut empty_callbacks: BTreeMap<PassId, PassCallback<'_>> = BTreeMap::new();
    for expected_gen in 2..=(1 + DEFAULT_POOL_TTL_FRAMES) {
        executor
            .execute(&device, &empty_graph, &externals, &mut empty_callbacks)
            .expect("execute empty frame within TTL");
        assert_eq!(executor.frame_generation(), expected_gen);
        assert_eq!(executor.pooled_resource_count(), 2);
    }

    // Frame 4: age (4 - 1 = 3) exceeds TTL (2) -> pooled resources are evicted and destroyed.
    executor
        .execute(&device, &empty_graph, &externals, &mut empty_callbacks)
        .expect("execute empty frame past TTL");
    assert_eq!(executor.frame_generation(), 2 + DEFAULT_POOL_TTL_FRAMES);
    assert_eq!(executor.pooled_resource_count(), 0);

    // Re-populate the pool, then verify on_surface_resize() drops pooled_resource_count() to 0 immediately.
    {
        let mut callbacks: BTreeMap<PassId, PassCallback<'_>> = BTreeMap::new();
        callbacks.insert(
            alloc_pass,
            Box::new(|ctx| {
                let _view = ctx.texture_view(scratch_tex)?;
                let _buf = ctx.buffer(scratch_buf)?;
                Ok(())
            }),
        );
        executor
            .execute(&device, &alloc_graph, &externals, &mut callbacks)
            .expect("re-allocate transient pool");
    }
    assert_eq!(executor.pooled_resource_count(), 2);

    executor.on_surface_resize();
    assert_eq!(executor.pooled_resource_count(), 0);
}
