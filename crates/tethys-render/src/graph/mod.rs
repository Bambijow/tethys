//! Declarative render-graph pass scheduling, dead-pass culling, and usage-unioned transient
//! resource aliasing.

pub mod aliasing;
pub mod builder;
pub mod compiler;
pub mod executor;

pub use aliasing::{
    PhysicalSlotDesc, PhysicalSlotKind, ResourceLifetimeInterval, TransientResourceHandoff,
};
pub use builder::{
    GraphResourceDesc, GraphResourceNode, PassBuilder, PassId, PassNode, PassResourceAccess,
    PhysicalSlotId, RenderGraphBuilder, ResourceAccessMode,
};
pub use compiler::{CompiledPass, CompiledRenderGraph, compile_graph};
pub use executor::{
    DEFAULT_POOL_TTL_FRAMES, ExternalBindings, PassCallback, PassExecutionContext,
    RenderGraphExecutor,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderErrorCode;
    use crate::resource::{BufferDesc, ResourceId, TextureDesc};

    fn rgba16f_desc(label: &str, usage: wgpu::TextureUsages) -> TextureDesc {
        TextureDesc::new_2d(label, 1280, 720, wgpu::TextureFormat::Rgba16Float, usage)
    }

    fn swapchain_desc(label: &str) -> TextureDesc {
        TextureDesc::new_2d(
            label,
            1280,
            720,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
    }

    #[test]
    fn dead_pass_culling_eliminates_unconsumed_branches_and_disconnected_passes() {
        let mut builder = RenderGraphBuilder::new();
        let gbuffer = builder
            .create_transient_texture(rgba16f_desc(
                "gbuffer",
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ))
            .unwrap();
        let hdr = builder
            .create_transient_texture(rgba16f_desc(
                "hdr",
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ))
            .unwrap();
        let dead_branch_tex = builder
            .create_transient_texture(rgba16f_desc(
                "dead_branch_tex",
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ))
            .unwrap();
        let disconnected_tex = builder
            .create_transient_texture(rgba16f_desc(
                "disconnected_tex",
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ))
            .unwrap();
        let backbuffer = builder
            .import_external_texture(swapchain_desc("backbuffer"))
            .unwrap();

        // Declare out-of-topological order as well to verify Kahn topological scheduling.
        let p_tonemap = builder
            .add_pass("tonemap", |p| {
                p.read(hdr).write(backbuffer);
            })
            .unwrap();
        let p_dead_branch = builder
            .add_pass("dead_debug_bloom", |p| {
                p.read(gbuffer).write(dead_branch_tex);
            })
            .unwrap();
        let p_lighting = builder
            .add_pass("lighting", |p| {
                p.read(gbuffer).write(hdr);
            })
            .unwrap();
        let p_gbuffer = builder
            .add_pass("gbuffer_prepass", |p| {
                p.write(gbuffer);
            })
            .unwrap();
        let p_disconnected = builder
            .add_pass("disconnected_unused", |p| {
                p.write(disconnected_tex);
            })
            .unwrap();

        builder.pin_output(backbuffer).unwrap();

        let compiled = builder.compile().expect("render graph must compile");
        let surviving_names: Vec<&str> = compiled
            .compiled_passes
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(
            surviving_names,
            vec!["gbuffer_prepass", "lighting", "tonemap"]
        );
        let surviving_ids: Vec<PassId> =
            compiled.compiled_passes.iter().map(|p| p.pass_id).collect();
        assert_eq!(surviving_ids, vec![p_gbuffer, p_lighting, p_tonemap]);

        // Culled passes preserve deterministic declaration order.
        assert_eq!(
            compiled.culled_pass_ids,
            vec![p_dead_branch, p_disconnected]
        );
        assert_eq!(
            compiled.culled_pass_names,
            vec![
                "dead_debug_bloom".to_string(),
                "disconnected_unused".to_string()
            ]
        );

        // Culled transient outputs allocate zero physical transient slots.
        assert!(!compiled.resource_to_slot.contains_key(&dead_branch_tex));
        assert!(!compiled.resource_to_slot.contains_key(&disconnected_tex));
        assert!(compiled.resource_to_slot.contains_key(&gbuffer));
        assert!(compiled.resource_to_slot.contains_key(&hdr));

        let counters = compiled.initial_counters();
        assert_eq!(counters.executed_passes, 3);
        assert_eq!(counters.culled_passes, 2);
        assert_eq!(
            counters.vram_estimate_bytes,
            counters.persistent_vram_bytes + counters.transient_vram_aliased_bytes
        );
    }

    #[test]
    fn side_effect_pass_survives_without_pinned_outputs_and_keeps_producers_alive() {
        let mut builder = RenderGraphBuilder::new();
        let depth = builder
            .create_transient_texture(TextureDesc::new_2d(
                "linear_depth",
                640,
                360,
                wgpu::TextureFormat::R32Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ))
            .unwrap();
        let histogram = builder
            .create_transient_buffer(BufferDesc::new(
                "sdsm_histogram",
                256,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ))
            .unwrap();
        let dead_buf = builder
            .create_transient_buffer(BufferDesc::new(
                "unused_scratch",
                256,
                wgpu::BufferUsages::COPY_DST,
            ))
            .unwrap();
        let readback_staging = builder
            .import_external_buffer(BufferDesc::new(
                "readback_staging",
                256,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ))
            .unwrap();

        builder
            .add_pass("depth_prepass", |p| {
                p.write(depth);
            })
            .unwrap();
        builder
            .add_pass("sdsm_reduce", |p| {
                p.read(depth).write(histogram);
            })
            .unwrap();
        builder
            .add_pass("audit_copy_side_effect", |p| {
                p.read(histogram)
                    .write(readback_staging)
                    .with_side_effects(true);
            })
            .unwrap();
        builder
            .add_pass("dead_scratch_writer", |p| {
                p.write(dead_buf);
            })
            .unwrap();

        // Notice: zero pinned_outputs! Side-effect pass alone anchors the chain.
        let compiled = builder.compile().unwrap();
        let names: Vec<&str> = compiled
            .compiled_passes
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(
            names,
            vec!["depth_prepass", "sdsm_reduce", "audit_copy_side_effect"]
        );
        assert_eq!(compiled.culled_pass_names, vec!["dead_scratch_writer"]);
    }

    #[test]
    fn cycle_detection_catches_2_node_3_node_self_and_unpinned_branch_cycles() {
        let tex_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;

        // 1. 2-node resource cycle.
        {
            let mut builder = RenderGraphBuilder::new();
            let a = builder
                .create_transient_texture(rgba16f_desc("a", tex_usage))
                .unwrap();
            let b = builder
                .create_transient_texture(rgba16f_desc("b", tex_usage))
                .unwrap();
            builder
                .add_pass("pass_a", |p| {
                    p.read(b).write(a);
                })
                .unwrap();
            builder
                .add_pass("pass_b", |p| {
                    p.read(a).write(b);
                })
                .unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(err.error_code(), RenderErrorCode::ErrRenderGraphCycle);
            assert_eq!(err.code(), "ERR_RENDER_GRAPH_CYCLE");
        }

        // 2. 3-node cycle.
        {
            let mut builder = RenderGraphBuilder::new();
            let a = builder
                .create_transient_texture(rgba16f_desc("a", tex_usage))
                .unwrap();
            let b = builder
                .create_transient_texture(rgba16f_desc("b", tex_usage))
                .unwrap();
            let c = builder
                .create_transient_texture(rgba16f_desc("c", tex_usage))
                .unwrap();
            builder
                .add_pass("p1", |p| {
                    p.read(c).write(a);
                })
                .unwrap();
            builder
                .add_pass("p2", |p| {
                    p.read(a).write(b);
                })
                .unwrap();
            builder
                .add_pass("p3", |p| {
                    p.read(b).write(c);
                })
                .unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(err.error_code(), RenderErrorCode::ErrRenderGraphCycle);
        }

        // 3. Explicit self-dependency (`pass.after(self_id)`).
        {
            let mut builder = RenderGraphBuilder::new();
            let out = builder
                .import_external_texture(swapchain_desc("out"))
                .unwrap();
            builder
                .add_pass("self_loop", |p| {
                    p.write(out).after(PassId::new(0));
                })
                .unwrap();
            builder.pin_output(out).unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(err.error_code(), RenderErrorCode::ErrRenderGraphCycle);
        }

        // 4. Cycle hidden inside an unpinned dead branch must still fail compilation.
        {
            let mut builder = RenderGraphBuilder::new();
            let live_out = builder
                .import_external_texture(swapchain_desc("live_out"))
                .unwrap();
            let dead_a = builder
                .create_transient_texture(rgba16f_desc("dead_a", tex_usage))
                .unwrap();
            let dead_b = builder
                .create_transient_texture(rgba16f_desc("dead_b", tex_usage))
                .unwrap();

            builder
                .add_pass("live_clear", |p| {
                    p.write(live_out);
                })
                .unwrap();
            builder
                .add_pass("dead_cycle_1", |p| {
                    p.read(dead_b).write(dead_a);
                })
                .unwrap();
            builder
                .add_pass("dead_cycle_2", |p| {
                    p.read(dead_a).write(dead_b);
                })
                .unwrap();
            builder.pin_output(live_out).unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(err.error_code(), RenderErrorCode::ErrRenderGraphCycle);
        }
    }

    #[test]
    fn unproduced_transient_read_and_read_write_without_prior_write_are_rejected() {
        let tex_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;

        // Pure Read of transient resource with zero writers.
        {
            let mut builder = RenderGraphBuilder::new();
            let unproduced = builder
                .create_transient_texture(rgba16f_desc("unproduced", tex_usage))
                .unwrap();
            let out = builder
                .import_external_texture(swapchain_desc("out"))
                .unwrap();
            builder
                .add_pass("consumer", |p| {
                    p.read(unproduced).write(out);
                })
                .unwrap();
            builder.pin_output(out).unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderGraphUnproducedRead
            );
            assert_eq!(err.code(), "ERR_RENDER_GRAPH_UNPRODUCED_READ");
        }

        // ReadWrite of transient resource with no prior pure Write producer.
        {
            let mut builder = RenderGraphBuilder::new();
            let accum = builder
                .create_transient_texture(rgba16f_desc("accum", tex_usage))
                .unwrap();
            builder
                .add_pass("in_place_only", |p| {
                    p.read_write(accum).with_side_effects(true);
                })
                .unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderGraphUnproducedRead
            );
        }

        // Valid single producer + ordered ReadWrite chain + downstream Read succeeds!
        {
            let mut builder = RenderGraphBuilder::new();
            let hdr = builder
                .create_transient_texture(rgba16f_desc("hdr", tex_usage))
                .unwrap();
            let out = builder
                .import_external_texture(swapchain_desc("out"))
                .unwrap();

            // Declare consumer, modifier, producer in reverse order to test dependency inference.
            builder
                .add_pass("tonemap", |p| {
                    p.read(hdr).write(out);
                })
                .unwrap();
            let p_overlay = builder
                .add_pass("transparent_overlay", |p| {
                    p.read_write(hdr);
                })
                .unwrap();
            builder
                .add_pass("debug_wireframe", |p| {
                    p.read_write(hdr).after(p_overlay);
                })
                .unwrap();
            builder
                .add_pass("base_lighting", |p| {
                    p.write(hdr);
                })
                .unwrap();
            builder.pin_output(out).unwrap();

            let compiled = builder
                .compile()
                .expect("ordered ReadWrite chain must succeed");
            let order: Vec<&str> = compiled
                .compiled_passes
                .iter()
                .map(|p| p.name.as_str())
                .collect();
            assert_eq!(
                order,
                vec![
                    "base_lighting",
                    "transparent_overlay",
                    "debug_wireframe",
                    "tonemap"
                ]
            );
        }
    }

    #[test]
    fn ambiguous_duplicate_writes_are_rejected() {
        let tex_usage =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;

        // Two unordered pure Write passes targeting the same transient resource.
        {
            let mut builder = RenderGraphBuilder::new();
            let hdr = builder
                .create_transient_texture(rgba16f_desc("hdr", tex_usage))
                .unwrap();
            builder
                .add_pass("writer_a", |p| {
                    p.write(hdr);
                })
                .unwrap();
            builder
                .add_pass("writer_b", |p| {
                    p.write(hdr);
                })
                .unwrap();
            builder.pin_output(hdr).unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderGraphDuplicateWrite
            );
            assert_eq!(err.code(), "ERR_RENDER_GRAPH_DUPLICATE_WRITE");
        }

        // Two unordered ReadWrite passes targeting the same resource without `.after(...)`.
        {
            let mut builder = RenderGraphBuilder::new();
            let hdr = builder
                .create_transient_texture(rgba16f_desc("hdr", tex_usage))
                .unwrap();
            builder
                .add_pass("producer", |p| {
                    p.write(hdr);
                })
                .unwrap();
            builder
                .add_pass("rw_a", |p| {
                    p.read_write(hdr);
                })
                .unwrap();
            builder
                .add_pass("rw_b", |p| {
                    p.read_write(hdr);
                })
                .unwrap();
            builder.pin_output(hdr).unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderGraphDuplicateWrite
            );
        }
    }

    #[test]
    fn builder_rejects_zero_extent_descriptors_and_invalid_pass_or_resource_handles() {
        let mut builder = RenderGraphBuilder::new();

        // Zero-width transient texture rejected at builder time.
        let zero_tex = TextureDesc::new_2d(
            "zero_tex",
            0,
            720,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        assert_eq!(
            builder
                .create_transient_texture(zero_tex)
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderInvalidResourceDesc
        );

        // Zero-size transient buffer rejected at builder time.
        let zero_buf = BufferDesc::new("zero_buf", 0, wgpu::BufferUsages::STORAGE);
        assert_eq!(
            builder
                .create_transient_buffer(zero_buf)
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderInvalidResourceDesc
        );

        // Empty and duplicate pass names rejected at builder time.
        assert_eq!(
            builder.add_pass("   ", |_| {}).unwrap_err().error_code(),
            RenderErrorCode::ErrRenderGraphInvalidPass
        );
        let valid_tex = builder
            .import_external_texture(swapchain_desc("swapchain"))
            .unwrap();
        builder
            .add_pass("main_pass", |p| {
                p.write(valid_tex);
            })
            .unwrap();
        assert_eq!(
            builder
                .add_pass("main_pass", |_| {})
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderGraphInvalidPass
        );

        // Pinning an unregistered ResourceId rejected.
        assert_eq!(
            builder
                .pin_output(ResourceId::new(99))
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderGraphInvalidResource
        );

        // Pass referencing unknown ResourceId rejected at compile time.
        {
            let mut bad_res_graph = RenderGraphBuilder::new();
            bad_res_graph
                .add_pass("bad_res_pass", |p| {
                    p.read(ResourceId::new(42));
                })
                .unwrap();
            assert_eq!(
                bad_res_graph.compile().unwrap_err().error_code(),
                RenderErrorCode::ErrRenderGraphInvalidResource
            );
        }

        // Pass referencing unknown PassId in `.after(...)` rejected at compile time.
        {
            let mut bad_pass_graph = RenderGraphBuilder::new();
            bad_pass_graph
                .add_pass("bad_dep_pass", |p| {
                    p.after(PassId::new(77));
                })
                .unwrap();
            assert_eq!(
                bad_pass_graph.compile().unwrap_err().error_code(),
                RenderErrorCode::ErrRenderGraphInvalidPass
            );
        }
    }

    #[test]
    fn usage_unioned_transient_aliasing_merges_disjoint_textures_and_annotates_first_write_discards()
     {
        let mut builder = RenderGraphBuilder::new();

        let usage_a = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let usage_b = wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC;

        let tex_a = builder
            .create_transient_texture(rgba16f_desc("tex_a", usage_a))
            .unwrap();
        let bridge_buf = builder
            .create_transient_buffer(BufferDesc::new(
                "bridge_buf",
                1024,
                wgpu::BufferUsages::STORAGE,
            ))
            .unwrap();
        let tex_b = builder
            .create_transient_texture(rgba16f_desc("tex_b", usage_b))
            .unwrap();
        let final_out = builder
            .import_external_texture(swapchain_desc("final_out"))
            .unwrap();

        // Pass 0: writes tex_a (tex_a first_use = 0)
        builder
            .add_pass("p0_write_a", |p| {
                p.write(tex_a);
            })
            .unwrap();
        // Pass 1: reads tex_a (tex_a last_use = 1), writes bridge_buf
        builder
            .add_pass("p1_consume_a", |p| {
                p.read(tex_a).write(bridge_buf);
            })
            .unwrap();
        // Pass 2: reads bridge_buf, writes tex_b (tex_b first_use = 2 > 1 -> strictly disjoint!)
        builder
            .add_pass("p2_write_b", |p| {
                p.read(bridge_buf).write(tex_b);
            })
            .unwrap();
        // Pass 3: reads tex_b (tex_b last_use = 3), writes pinned final_out
        builder
            .add_pass("p3_consume_b", |p| {
                p.read(tex_b).write(final_out);
            })
            .unwrap();

        builder.pin_output(final_out).unwrap();

        let compiled = builder.compile().expect("aliasing graph must compile");
        assert_eq!(compiled.compiled_passes.len(), 4);

        // tex_a [0, 1] and tex_b [2, 3] must share the exact same PhysicalSlotId!
        assert_eq!(
            compiled.lifetime_for_resource(tex_a),
            Some(ResourceLifetimeInterval::new(0, 1))
        );
        assert_eq!(
            compiled.lifetime_for_resource(tex_b),
            Some(ResourceLifetimeInterval::new(2, 3))
        );

        let slot_a = compiled.resource_to_slot[&tex_a];
        let slot_b = compiled.resource_to_slot[&tex_b];
        assert_eq!(slot_a, slot_b);

        let shared_slot = compiled.physical_slot(slot_a).unwrap();
        assert_eq!(shared_slot.assigned_resources, vec![tex_a, tex_b]);
        assert_eq!(
            shared_slot.kind.texture_usage(),
            Some(
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
            )
        );

        assert!(compiled.transient_vram_aliased_bytes < compiled.transient_vram_unaliased_bytes);
        assert_eq!(compiled.aliased_resource_slots, 1);

        // Verify first-write discard handoffs on Pass 0 (fresh slot) and Pass 2 (reused slot).
        assert_eq!(
            compiled.compiled_passes[0].first_write_discards,
            vec![TransientResourceHandoff {
                resource: tex_a,
                physical_slot: slot_a,
                first_write_discard: true,
                is_reused_slot: false,
            }]
        );
        assert_eq!(
            compiled.compiled_passes[2].first_write_discards,
            vec![TransientResourceHandoff {
                resource: tex_b,
                physical_slot: slot_b,
                first_write_discard: true,
                is_reused_slot: true,
            }]
        );
        assert!(compiled.compiled_passes[3].first_write_discards.is_empty());
    }

    #[test]
    fn overlapping_and_inclusive_endpoint_lifetimes_never_alias() {
        let mut builder = RenderGraphBuilder::new();
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;

        let tex_a = builder
            .create_transient_texture(rgba16f_desc("tex_a", usage))
            .unwrap();
        let tex_b = builder
            .create_transient_texture(rgba16f_desc("tex_b", usage))
            .unwrap();
        let tex_c = builder
            .create_transient_texture(rgba16f_desc("tex_c", usage))
            .unwrap();
        let out = builder
            .import_external_texture(swapchain_desc("out"))
            .unwrap();

        // Pass 0 writes tex_a and tex_c (simultaneous overlap [0, 1] vs [0, 2]).
        builder
            .add_pass("p0", |p| {
                p.write(tex_a).write(tex_c);
            })
            .unwrap();
        // Pass 1 reads tex_a (last_use = 1) AND writes tex_b (first_use = 1) -> inclusive endpoint overlap!
        builder
            .add_pass("p1", |p| {
                p.read(tex_a).write(tex_b);
            })
            .unwrap();
        // Pass 2 reads tex_b (last_use = 2) and tex_c (last_use = 2), writes pinned out.
        builder
            .add_pass("p2", |p| {
                p.read(tex_b).read(tex_c).write(out);
            })
            .unwrap();

        builder.pin_output(out).unwrap();

        let compiled = builder.compile().unwrap();
        assert_eq!(
            compiled.lifetime_for_resource(tex_a),
            Some(ResourceLifetimeInterval::new(0, 1))
        );
        assert_eq!(
            compiled.lifetime_for_resource(tex_b),
            Some(ResourceLifetimeInterval::new(1, 2))
        );
        assert_eq!(
            compiled.lifetime_for_resource(tex_c),
            Some(ResourceLifetimeInterval::new(0, 2))
        );

        let slot_a = compiled.resource_to_slot[&tex_a];
        let slot_b = compiled.resource_to_slot[&tex_b];
        let slot_c = compiled.resource_to_slot[&tex_c];
        assert_ne!(
            slot_a, slot_b,
            "inclusive endpoint overlap [0,1] vs [1,2] must not alias"
        );
        assert_ne!(slot_a, slot_c);
        assert_ne!(slot_b, slot_c);
        assert_eq!(compiled.physical_slots.len(), 3);
        assert_eq!(compiled.aliased_resource_slots, 0);
        assert_eq!(
            compiled.transient_vram_aliased_bytes,
            compiled.transient_vram_unaliased_bytes
        );
    }

    #[test]
    fn incompatible_buffer_usages_never_alias_while_compatible_buffers_union_usages() {
        let mut builder = RenderGraphBuilder::new();

        // buf_a uses MAP_READ | COPY_DST; buf_b uses UNIFORM | COPY_DST (incompatible union!).
        // buf_c uses STORAGE | COPY_SRC (compatible union with buf_b: UNIFORM | COPY_DST | STORAGE | COPY_SRC!).
        let buf_a = builder
            .create_transient_buffer(BufferDesc::new(
                "buf_a_map_read",
                4096,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ))
            .unwrap();
        let sync_1 = builder
            .create_transient_buffer(BufferDesc::new("sync_1", 64, wgpu::BufferUsages::VERTEX))
            .unwrap();
        let buf_b = builder
            .create_transient_buffer(BufferDesc::new(
                "buf_b_uniform",
                4096,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ))
            .unwrap();
        let sync_2 = builder
            .create_transient_buffer(BufferDesc::new("sync_2", 128, wgpu::BufferUsages::INDEX))
            .unwrap();
        let buf_c = builder
            .create_transient_buffer(BufferDesc::new(
                "buf_c_storage",
                4096,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ))
            .unwrap();
        let out = builder
            .import_external_texture(swapchain_desc("out"))
            .unwrap();

        // Pass 0..1: buf_a live [0, 1]
        builder
            .add_pass("p0", |p| {
                p.write(buf_a);
            })
            .unwrap();
        builder
            .add_pass("p1", |p| {
                p.read(buf_a).write(sync_1);
            })
            .unwrap();
        // Pass 2..3: buf_b live [2, 3] (strictly disjoint from buf_a, but MAP_READ | UNIFORM is illegal!)
        builder
            .add_pass("p2", |p| {
                p.read(sync_1).write(buf_b);
            })
            .unwrap();
        builder
            .add_pass("p3", |p| {
                p.read(buf_b).write(sync_2);
            })
            .unwrap();
        // Pass 4..5: buf_c live [4, 5] (strictly disjoint from buf_b, and compatible with buf_b!)
        builder
            .add_pass("p4", |p| {
                p.read(sync_2).write(buf_c);
            })
            .unwrap();
        builder
            .add_pass("p5", |p| {
                p.read(buf_c).write(out);
            })
            .unwrap();

        builder.pin_output(out).unwrap();

        let compiled = builder.compile().unwrap();
        let slot_a = compiled.resource_to_slot[&buf_a];
        let slot_b = compiled.resource_to_slot[&buf_b];
        let slot_c = compiled.resource_to_slot[&buf_c];

        assert_ne!(
            slot_a, slot_b,
            "MAP_READ | COPY_DST must never alias with UNIFORM | COPY_DST"
        );
        assert_ne!(
            slot_a, slot_c,
            "MAP_READ | COPY_DST must never alias with STORAGE | COPY_SRC"
        );
        assert_eq!(
            slot_b, slot_c,
            "compatible non-overlapping 4096-byte buffers must alias"
        );

        let bc_slot = compiled.physical_slot(slot_b).unwrap();
        assert_eq!(bc_slot.assigned_resources, vec![buf_b, buf_c]);
        assert_eq!(
            bc_slot.kind.buffer_usage(),
            Some(
                wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
            )
        );
    }

    #[test]
    fn war_intermediate_reader_and_tsr_external_history_feedback_schedule_cleanly() {
        let mut builder = RenderGraphBuilder::new();
        let depth = builder
            .create_transient_texture(TextureDesc::new_2d(
                "depth",
                1280,
                720,
                wgpu::TextureFormat::Depth32Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ))
            .unwrap();
        let cascades = builder
            .create_transient_buffer(BufferDesc::new(
                "sdsm_cascades",
                256,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
            ))
            .unwrap();
        let hdr = builder
            .create_transient_texture(rgba16f_desc(
                "hdr",
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ))
            .unwrap();
        let tsr_resolved = builder
            .create_transient_texture(rgba16f_desc(
                "tsr_resolved",
                wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            ))
            .unwrap();
        let external_history = builder
            .import_external_texture(rgba16f_desc(
                "tsr_history",
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            ))
            .unwrap();
        let backbuffer = builder
            .import_external_texture(swapchain_desc("backbuffer"))
            .unwrap();

        builder
            .add_pass("prepass", |p| {
                p.write(depth);
            })
            .unwrap();
        builder
            .add_pass("sdsm_minmax", |p| {
                p.read(depth).write(cascades);
            })
            .unwrap();
        builder
            .add_pass("forward_plus", |p| {
                p.read(cascades).read_write(depth).write(hdr);
            })
            .unwrap();
        builder
            .add_pass("tsr_resolve", |p| {
                p.read(hdr)
                    .read(depth)
                    .read(external_history)
                    .write(tsr_resolved);
            })
            .unwrap();
        builder
            .add_pass("tsr_history_feedback", |p| {
                p.read(tsr_resolved)
                    .write(external_history)
                    .with_side_effects(true);
            })
            .unwrap();
        builder
            .add_pass("tonemap", |p| {
                p.read(tsr_resolved).write(backbuffer);
            })
            .unwrap();

        builder.pin_output(backbuffer).unwrap();

        let compiled = builder.compile().expect("SDSM + TSR graph must compile");
        let order: Vec<&str> = compiled
            .compiled_passes
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(
            order,
            vec![
                "prepass",
                "sdsm_minmax",
                "forward_plus",
                "tsr_resolve",
                "tsr_history_feedback",
                "tonemap",
            ]
        );
        assert_eq!(
            compiled.lifetime_for_resource(depth),
            Some(ResourceLifetimeInterval::new(0, 3))
        );
        assert_eq!(
            compiled.persistent_vram_bytes,
            compiled
                .resource(external_history)
                .unwrap()
                .estimated_bytes()
                + compiled.resource(backbuffer).unwrap().estimated_bytes()
        );
    }

    #[test]
    fn kahn_tie_breaking_is_deterministic_and_pinned_transients_are_protected_until_frame_end() {
        // Empty graph compiles cleanly with zeroed counters.
        let empty = RenderGraphBuilder::new().compile().unwrap();
        assert!(empty.compiled_passes.is_empty());
        assert_eq!(empty.initial_counters().vram_estimate_bytes, 0);

        let mut builder = RenderGraphBuilder::new();
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let pinned_transient = builder
            .create_transient_texture(rgba16f_desc("pinned_transient", usage))
            .unwrap();
        let late_scratch = builder
            .create_transient_texture(rgba16f_desc("late_scratch", usage))
            .unwrap();

        // Independent parallel passes tie-break deterministically by PassId declaration order.
        builder
            .add_pass("branch_alpha", |p| {
                p.write(pinned_transient);
            })
            .unwrap();
        builder
            .add_pass("branch_beta", |p| {
                p.write(late_scratch).with_side_effects(true);
            })
            .unwrap();
        builder
            .add_pass("branch_gamma", |p| {
                p.read(late_scratch).with_side_effects(true);
            })
            .unwrap();

        builder.pin_output(pinned_transient).unwrap();

        let compiled = builder.compile().unwrap();
        let order: Vec<&str> = compiled
            .compiled_passes
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(order, vec!["branch_alpha", "branch_beta", "branch_gamma"]);

        // Pinned transient written in pass 0 stays live until final pass 2 so late_scratch [1, 2]
        // never clobbers its physical slot!
        assert_eq!(
            compiled.lifetime_for_resource(pinned_transient),
            Some(ResourceLifetimeInterval::new(0, 2))
        );
        assert_ne!(
            compiled.resource_to_slot[&pinned_transient],
            compiled.resource_to_slot[&late_scratch]
        );
    }

    #[test]
    fn deferred_reader_scheduling_is_independent_of_resource_creation_order() {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;

        // Ambiguous mutual external read/write: swapping resource creation order must yield the
        // exact same explicit cycle error rather than silently flipping pass order.
        for swap_resources in [false, true] {
            let mut builder = RenderGraphBuilder::new();
            let (r1, r2) = if swap_resources {
                let r2 = builder
                    .import_external_texture(rgba16f_desc("r2", usage))
                    .unwrap();
                let r1 = builder
                    .import_external_texture(rgba16f_desc("r1", usage))
                    .unwrap();
                (r1, r2)
            } else {
                let r1 = builder
                    .import_external_texture(rgba16f_desc("r1", usage))
                    .unwrap();
                let r2 = builder
                    .import_external_texture(rgba16f_desc("r2", usage))
                    .unwrap();
                (r1, r2)
            };

            builder
                .add_pass("pass_a", |p| {
                    p.write(r1).read(r2);
                })
                .unwrap();
            builder
                .add_pass("pass_b", |p| {
                    p.read(r1).write(r2);
                })
                .unwrap();
            builder.pin_output(r1).unwrap();
            builder.pin_output(r2).unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderGraphCycle,
                "swap_resources={swap_resources} must fail with explicit cycle"
            );
        }

        // Explicitly disambiguated via `.after(...)`: both resource creation orders must yield the
        // identical compiled pass schedule.
        let mut schedules = Vec::new();
        for swap_resources in [false, true] {
            let mut builder = RenderGraphBuilder::new();
            let (r1, r2) = if swap_resources {
                let r2 = builder
                    .import_external_texture(rgba16f_desc("r2", usage))
                    .unwrap();
                let r1 = builder
                    .import_external_texture(rgba16f_desc("r1", usage))
                    .unwrap();
                (r1, r2)
            } else {
                let r1 = builder
                    .import_external_texture(rgba16f_desc("r1", usage))
                    .unwrap();
                let r2 = builder
                    .import_external_texture(rgba16f_desc("r2", usage))
                    .unwrap();
                (r1, r2)
            };

            let pass_a = builder
                .add_pass("pass_a", |p| {
                    p.write(r1).read(r2);
                })
                .unwrap();
            builder
                .add_pass("pass_b", |p| {
                    p.read(r1).write(r2).after(pass_a);
                })
                .unwrap();
            builder.pin_output(r1).unwrap();
            builder.pin_output(r2).unwrap();

            let compiled = builder
                .compile()
                .expect("explicitly ordered mutual external read/write must compile");
            let names: Vec<String> = compiled
                .compiled_passes
                .iter()
                .map(|p| p.name.clone())
                .collect();
            schedules.push(names);
        }
        assert_eq!(schedules[0], vec!["pass_a", "pass_b"]);
        assert_eq!(schedules[0], schedules[1]);
    }

    #[test]
    fn explicit_order_before_sole_transient_producer_returns_unproduced_read() {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;

        // ReadWrite pass explicitly ordered before the sole pure Write producer of a transient.
        {
            let mut builder = RenderGraphBuilder::new();
            let hdr = builder
                .create_transient_texture(rgba16f_desc("hdr", usage))
                .unwrap();
            let rw = builder
                .add_pass("early_rw", |p| {
                    p.read_write(hdr);
                })
                .unwrap();
            builder
                .add_pass("sole_writer", |p| {
                    p.write(hdr).after(rw);
                })
                .unwrap();
            builder.pin_output(hdr).unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderGraphUnproducedRead
            );
            assert_eq!(err.code(), "ERR_RENDER_GRAPH_UNPRODUCED_READ");
        }

        // Pure Read pass explicitly ordered before the sole pure Write producer of a transient.
        {
            let mut builder = RenderGraphBuilder::new();
            let hdr = builder
                .create_transient_texture(rgba16f_desc("hdr", usage))
                .unwrap();
            let out = builder
                .import_external_texture(swapchain_desc("out"))
                .unwrap();
            let reader = builder
                .add_pass("early_reader", |p| {
                    p.read(hdr).write(out);
                })
                .unwrap();
            builder
                .add_pass("sole_writer", |p| {
                    p.write(hdr).after(reader);
                })
                .unwrap();
            builder.pin_output(out).unwrap();

            let err = builder.compile().unwrap_err();
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderGraphUnproducedRead
            );
            assert_eq!(err.code(), "ERR_RENDER_GRAPH_UNPRODUCED_READ");
        }
    }

    #[test]
    fn cpu_mappable_transient_buffers_never_alias_across_physical_slots() {
        let mut builder = RenderGraphBuilder::new();

        // Identical 1024-byte buffers with strictly disjoint lifetimes:
        // - map_read_a & map_read_b: MAP_READ | COPY_DST (must never alias each other)
        // - copy_only: COPY_DST (WebGPU-valid union with MAP_READ | COPY_DST, still must not alias!)
        // - map_write_a & map_write_b: MAP_WRITE | COPY_SRC (must never alias each other)
        let map_read_a = builder
            .create_transient_buffer(BufferDesc::new(
                "map_read_a",
                1024,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ))
            .unwrap();
        let copy_only = builder
            .create_transient_buffer(BufferDesc::new(
                "copy_only",
                1024,
                wgpu::BufferUsages::COPY_DST,
            ))
            .unwrap();
        let map_read_b = builder
            .create_transient_buffer(BufferDesc::new(
                "map_read_b",
                1024,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ))
            .unwrap();
        let map_write_a = builder
            .create_transient_buffer(BufferDesc::new(
                "map_write_a",
                1024,
                wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            ))
            .unwrap();
        let map_write_b = builder
            .create_transient_buffer(BufferDesc::new(
                "map_write_b",
                1024,
                wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            ))
            .unwrap();

        let p0 = builder
            .add_pass("p0_map_read_a", |p| {
                p.write(map_read_a).with_side_effects(true);
            })
            .unwrap();
        let p1 = builder
            .add_pass("p1_copy_only", |p| {
                p.write(copy_only).after(p0).with_side_effects(true);
            })
            .unwrap();
        let p2 = builder
            .add_pass("p2_map_read_b", |p| {
                p.write(map_read_b).after(p1).with_side_effects(true);
            })
            .unwrap();
        let p3 = builder
            .add_pass("p3_map_write_a", |p| {
                p.write(map_write_a).after(p2).with_side_effects(true);
            })
            .unwrap();
        builder
            .add_pass("p4_map_write_b", |p| {
                p.write(map_write_b).after(p3).with_side_effects(true);
            })
            .unwrap();

        let compiled = builder.compile().unwrap();
        let slots: std::collections::BTreeSet<PhysicalSlotId> =
            [map_read_a, copy_only, map_read_b, map_write_a, map_write_b]
                .into_iter()
                .map(|res| compiled.resource_to_slot[&res])
                .collect();

        assert_eq!(
            slots.len(),
            5,
            "every CPU-mappable buffer (and adjacent COPY_DST) must receive a fresh physical slot"
        );
        assert_eq!(compiled.aliased_resource_slots, 0);
    }
}
