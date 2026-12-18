//! Generation-bounded physical resource pool and render-graph execution runtime.
//!
//! [`RenderGraphExecutor`] materializes each compiled [`crate::graph::PhysicalSlotDesc`] using its
//! unioned GPU usage flags, executes only surviving compiled passes in topological order, exposes
//! first-write discard handoff metadata to pass callbacks, and deterministically evicts (`.destroy()`)
//! unused pooled GPU textures and buffers after `ttl_frames` frames or immediately on surface resize.

use std::collections::BTreeMap;

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::graph::aliasing::{PhysicalSlotKind, TransientResourceHandoff};
use crate::graph::builder::{GraphResourceDesc, PassId, PhysicalSlotId};
use crate::graph::compiler::CompiledRenderGraph;
use crate::resource::{ResourceId, TextureFootprint};
use crate::rhi::device::RenderDevice;
use crate::rhi::offscreen::OffscreenTarget;

/// Default frame time-to-live (TTL) before an unused pooled transient GPU resource is evicted
/// and destroyed (`frame_generation - last_used_generation > ttl_frames`).
pub const DEFAULT_POOL_TTL_FRAMES: u64 = 2;

/// Type-erased pass execution callback invoked by [`RenderGraphExecutor::execute`] for each
/// surviving compiled pass.
pub type PassCallback<'a> =
    Box<dyn FnMut(&mut PassExecutionContext<'_, '_>) -> RenderResult<()> + 'a>;

#[derive(Copy, Clone, Debug)]
struct ExternalTextureBinding<'a> {
    texture: &'a wgpu::Texture,
    view: &'a wgpu::TextureView,
}

/// Borrowed external GPU texture and buffer bindings supplied to [`RenderGraphExecutor::execute`]
/// for [`crate::resource::ResourceLifetimeKind::External`] graph resources.
#[derive(Clone, Debug, Default)]
pub struct ExternalBindings<'a> {
    textures: BTreeMap<ResourceId, ExternalTextureBinding<'a>>,
    buffers: BTreeMap<ResourceId, &'a wgpu::Buffer>,
}

impl<'a> ExternalBindings<'a> {
    /// Creates an empty set of external resource bindings.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds an external `wgpu::Texture` and its `wgpu::TextureView` to `resource`.
    pub fn bind_texture(
        &mut self,
        resource: ResourceId,
        texture: &'a wgpu::Texture,
        view: &'a wgpu::TextureView,
    ) -> &mut Self {
        self.textures
            .insert(resource, ExternalTextureBinding { texture, view });
        self
    }

    /// Convenience helper binding an [`OffscreenTarget`]'s texture and view to `resource`.
    pub fn bind_offscreen_target(
        &mut self,
        resource: ResourceId,
        target: &'a OffscreenTarget,
    ) -> &mut Self {
        self.bind_texture(resource, target.texture(), target.view())
    }

    /// Binds an external `wgpu::Buffer` to `resource`.
    pub fn bind_buffer(&mut self, resource: ResourceId, buffer: &'a wgpu::Buffer) -> &mut Self {
        self.buffers.insert(resource, buffer);
        self
    }

    /// Looks up the bound external `wgpu::Texture` for `resource`, if any.
    #[inline]
    pub fn texture(&self, resource: ResourceId) -> Option<&'a wgpu::Texture> {
        self.textures.get(&resource).map(|binding| binding.texture)
    }

    /// Looks up the bound external `wgpu::TextureView` for `resource`, if any.
    #[inline]
    pub fn texture_view(&self, resource: ResourceId) -> Option<&'a wgpu::TextureView> {
        self.textures.get(&resource).map(|binding| binding.view)
    }

    /// Looks up the bound external `wgpu::Buffer` for `resource`, if any.
    #[inline]
    pub fn buffer(&self, resource: ResourceId) -> Option<&'a wgpu::Buffer> {
        self.buffers.get(&resource).copied()
    }
}

/// Execution context handed to each surviving render-graph pass callback.
///
/// Immutable resource getters return references tied to the frame's resource lifetime (`'res`)
/// rather than `&self`, allowing callers to borrow [`Self::encoder`] while holding resolved
/// `wgpu::Texture` / `wgpu::TextureView` / `wgpu::Buffer` references without borrow conflicts.
pub struct PassExecutionContext<'res, 'enc> {
    device: &'res RenderDevice,
    encoder: &'enc mut wgpu::CommandEncoder,
    textures: &'res BTreeMap<ResourceId, (&'res wgpu::Texture, &'res wgpu::TextureView)>,
    buffers: &'res BTreeMap<ResourceId, &'res wgpu::Buffer>,
    first_write_discards: &'res [TransientResourceHandoff],
    /// Mutable per-frame deterministic architectural counters.
    pub counters: &'enc mut FrameCounters,
}

impl<'res, 'enc> PassExecutionContext<'res, 'enc> {
    /// Returns the active logical `wgpu::Device`.
    #[inline]
    pub fn device(&self) -> &'res wgpu::Device {
        self.device.device()
    }

    /// Returns the active `wgpu::Queue`.
    #[inline]
    pub fn queue(&self) -> &'res wgpu::Queue {
        self.device.queue()
    }

    /// Returns the owning [`RenderDevice`].
    #[inline]
    pub fn render_device(&self) -> &'res RenderDevice {
        self.device
    }

    /// Returns a mutable reference to the frame's `wgpu::CommandEncoder`.
    #[inline]
    pub fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.encoder
    }

    /// Resolves the physical `wgpu::Texture` backing virtual `resource`.
    ///
    /// Returns [`crate::error::RenderErrorCode::ErrRenderGraphInvalidResource`] if `resource` is
    /// not a bound or pooled texture for this frame.
    pub fn texture(&self, resource: ResourceId) -> RenderResult<&'res wgpu::Texture> {
        self.textures
            .get(&resource)
            .map(|(tex, _)| *tex)
            .ok_or_else(|| {
                RenderError::graph_invalid_resource(format!(
                    "resource {resource} is not resolved to a texture in this execution context"
                ))
            })
    }

    /// Resolves the physical `wgpu::TextureView` backing virtual `resource`.
    ///
    /// Returns [`crate::error::RenderErrorCode::ErrRenderGraphInvalidResource`] if `resource` is
    /// not a bound or pooled texture for this frame.
    pub fn texture_view(&self, resource: ResourceId) -> RenderResult<&'res wgpu::TextureView> {
        self.textures
            .get(&resource)
            .map(|(_, view)| *view)
            .ok_or_else(|| {
                RenderError::graph_invalid_resource(format!(
                    "resource {resource} is not resolved to a texture view in this execution context"
                ))
            })
    }

    /// Resolves the physical `wgpu::Buffer` backing virtual `resource`.
    ///
    /// Returns [`crate::error::RenderErrorCode::ErrRenderGraphInvalidResource`] if `resource` is
    /// not a bound or pooled buffer for this frame.
    pub fn buffer(&self, resource: ResourceId) -> RenderResult<&'res wgpu::Buffer> {
        self.buffers.get(&resource).copied().ok_or_else(|| {
            RenderError::graph_invalid_resource(format!(
                "resource {resource} is not resolved to a buffer in this execution context"
            ))
        })
    }

    /// Returns the sorted slice of [`TransientResourceHandoff`] records for transient resources
    /// entering their first write on the current pass.
    #[inline]
    pub fn first_write_discards(&self) -> &'res [TransientResourceHandoff] {
        self.first_write_discards
    }

    /// Returns `true` when `resource` is a transient resource entering its first write on this
    /// pass and its prior physical slot contents may be discarded (`LoadOp::Clear` / overwrite).
    #[inline]
    pub fn should_discard_on_write(&self, resource: ResourceId) -> bool {
        self.first_write_discards
            .iter()
            .any(|handoff| handoff.resource == resource && handoff.first_write_discard)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
struct TexturePoolKey {
    footprint: TextureFootprint,
    usage_bits: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
struct BufferPoolKey {
    size: u64,
    usage_bits: u32,
}

#[derive(Debug)]
struct PooledTextureEntry {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    last_used_generation: u64,
}

#[derive(Debug)]
struct PooledBufferEntry {
    buffer: wgpu::Buffer,
    last_used_generation: u64,
}

/// Generation-bounded `BTreeMap`-backed render-graph executor and transient physical resource pool.
///
/// Reuses physical `wgpu::Texture` and `wgpu::Buffer` allocations across frames by deterministic
/// `(descriptor, per_key_index)` keys, stamps each active entry with the current `frame_generation`,
/// and destroys stale entries once `frame_generation - last_used_generation > ttl_frames` or
/// immediately upon [`Self::on_surface_resize`] / [`Self::evict_all`].
///
/// Tracks the owning `wgpu::Device` and automatically invokes [`Self::evict_all`] if executed on
/// a different [`RenderDevice`] so pooled GPU handles are never shared across devices.
#[derive(Debug)]
pub struct RenderGraphExecutor {
    owning_device: Option<wgpu::Device>,
    texture_pool: BTreeMap<(TexturePoolKey, usize), PooledTextureEntry>,
    buffer_pool: BTreeMap<(BufferPoolKey, usize), PooledBufferEntry>,
    frame_generation: u64,
    ttl_frames: u64,
}

impl Default for RenderGraphExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for RenderGraphExecutor {
    fn drop(&mut self) {
        self.evict_all();
    }
}

impl RenderGraphExecutor {
    /// Creates a [`RenderGraphExecutor`] using [`DEFAULT_POOL_TTL_FRAMES`].
    #[inline]
    pub fn new() -> Self {
        Self::with_ttl_frames(DEFAULT_POOL_TTL_FRAMES)
    }

    /// Creates a [`RenderGraphExecutor`] with an explicit transient pool eviction TTL in frames.
    #[inline]
    pub fn with_ttl_frames(ttl_frames: u64) -> Self {
        Self {
            owning_device: None,
            texture_pool: BTreeMap::new(),
            buffer_pool: BTreeMap::new(),
            frame_generation: 0,
            ttl_frames,
        }
    }

    /// Returns the configured pool eviction TTL in frames.
    #[inline]
    pub const fn ttl_frames(&self) -> u64 {
        self.ttl_frames
    }

    /// Returns the monotonic generation counter incremented on each [`Self::execute`] call.
    #[inline]
    pub const fn frame_generation(&self) -> u64 {
        self.frame_generation
    }

    /// Returns the total number of live pooled physical transient textures and buffers.
    #[inline]
    pub fn pooled_resource_count(&self) -> usize {
        self.texture_pool.len() + self.buffer_pool.len()
    }

    /// Returns the number of live pooled physical transient textures.
    #[inline]
    pub fn pooled_texture_count(&self) -> usize {
        self.texture_pool.len()
    }

    /// Returns the number of live pooled physical transient buffers.
    #[inline]
    pub fn pooled_buffer_count(&self) -> usize {
        self.buffer_pool.len()
    }

    /// Immediately destroys and clears all pooled physical transient textures and buffers.
    pub fn evict_all(&mut self) {
        let textures = core::mem::take(&mut self.texture_pool);
        for (_, entry) in textures {
            entry.texture.destroy();
        }
        let buffers = core::mem::take(&mut self.buffer_pool);
        for (_, entry) in buffers {
            entry.buffer.destroy();
        }
        self.owning_device = None;
    }

    /// Evicts and destroys all pooled transient resources immediately in response to a swapchain
    /// or viewport resize so stale-extent allocations never linger in VRAM.
    #[inline]
    pub fn on_surface_resize(&mut self) {
        self.evict_all();
    }

    /// Executes a [`CompiledRenderGraph`] on `device` using bound `externals` and per-pass
    /// `callbacks`, returning deterministic [`FrameCounters`].
    ///
    /// # Execution steps
    /// 1. Validates external resource bindings and surviving pass callbacks.
    /// 2. Increments `frame_generation`.
    /// 3. Resolves or allocates one physical `wgpu::Texture` / `wgpu::Buffer` per
    ///    `PhysicalSlotDesc` using its unioned usage flags, stamping `last_used_generation`.
    /// 4. Executes ONLY surviving `compiled.compiled_passes` in topological order (culled passes'
    ///    callbacks are never invoked).
    /// 5. Submits the finished command buffer to `device.queue()`.
    /// 6. Evicts and calls `.destroy()` on any pooled entry where
    ///    `frame_generation.saturating_sub(entry.last_used_generation) > ttl_frames`.
    pub fn execute(
        &mut self,
        device: &RenderDevice,
        compiled: &CompiledRenderGraph,
        externals: &ExternalBindings<'_>,
        callbacks: &mut BTreeMap<PassId, PassCallback<'_>>,
    ) -> RenderResult<FrameCounters> {
        validate_execution_inputs(compiled, externals, callbacks)?;

        if self
            .owning_device
            .as_ref()
            .is_some_and(|owner| owner != device.device())
        {
            self.evict_all();
        }
        if self.owning_device.is_none() {
            self.owning_device = Some(device.device().clone());
        }

        self.frame_generation = self.frame_generation.saturating_add(1);
        let current_gen = self.frame_generation;

        // Resolve or allocate one physical GPU resource per compiled physical slot.
        let mut texture_key_counts: BTreeMap<TexturePoolKey, usize> = BTreeMap::new();
        let mut buffer_key_counts: BTreeMap<BufferPoolKey, usize> = BTreeMap::new();
        let mut slot_to_tex_key: BTreeMap<PhysicalSlotId, (TexturePoolKey, usize)> =
            BTreeMap::new();
        let mut slot_to_buf_key: BTreeMap<PhysicalSlotId, (BufferPoolKey, usize)> = BTreeMap::new();

        for slot in &compiled.physical_slots {
            match slot.kind {
                PhysicalSlotKind::Texture { footprint, usage } => {
                    let key = TexturePoolKey {
                        footprint,
                        usage_bits: usage.bits(),
                    };
                    let count = texture_key_counts.entry(key).or_insert(0);
                    let idx = *count;
                    *count += 1;

                    let pool_key = (key, idx);
                    if let Some(entry) = self.texture_pool.get_mut(&pool_key) {
                        entry.last_used_generation = current_gen;
                    } else {
                        let label = format!("tethys-rg-transient-tex-{}", slot.slot_id);
                        let texture = device.device().create_texture(&wgpu::TextureDescriptor {
                            label: Some(&label),
                            size: wgpu::Extent3d {
                                width: footprint.width,
                                height: footprint.height,
                                depth_or_array_layers: footprint.depth_or_array_layers,
                            },
                            mip_level_count: footprint.mip_level_count,
                            sample_count: footprint.sample_count,
                            dimension: footprint.dimension,
                            format: footprint.format,
                            usage,
                            view_formats: &[],
                        });
                        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                        self.texture_pool.insert(
                            pool_key,
                            PooledTextureEntry {
                                texture,
                                view,
                                last_used_generation: current_gen,
                            },
                        );
                    }
                    slot_to_tex_key.insert(slot.slot_id, pool_key);
                }
                PhysicalSlotKind::Buffer { size, usage } => {
                    let key = BufferPoolKey {
                        size,
                        usage_bits: usage.bits(),
                    };
                    let count = buffer_key_counts.entry(key).or_insert(0);
                    let idx = *count;
                    *count += 1;

                    let pool_key = (key, idx);
                    if let Some(entry) = self.buffer_pool.get_mut(&pool_key) {
                        entry.last_used_generation = current_gen;
                    } else {
                        let label = format!("tethys-rg-transient-buf-{}", slot.slot_id);
                        let buffer = device.device().create_buffer(&wgpu::BufferDescriptor {
                            label: Some(&label),
                            size,
                            usage,
                            mapped_at_creation: false,
                        });
                        self.buffer_pool.insert(
                            pool_key,
                            PooledBufferEntry {
                                buffer,
                                last_used_generation: current_gen,
                            },
                        );
                    }
                    slot_to_buf_key.insert(slot.slot_id, pool_key);
                }
            }
        }

        let mut counters = compiled.initial_counters();

        // Scope immutable pool borrows during pass recording so stale entries can be evicted
        // immediately after submission.
        let execution_result: RenderResult<wgpu::CommandBuffer> = {
            let mut resolved_textures: BTreeMap<ResourceId, (&wgpu::Texture, &wgpu::TextureView)> =
                BTreeMap::new();
            let mut resolved_buffers: BTreeMap<ResourceId, &wgpu::Buffer> = BTreeMap::new();

            for node in &compiled.resources {
                if node.is_external() {
                    match &node.desc {
                        GraphResourceDesc::Texture(_) => {
                            if let (Some(tex), Some(view)) =
                                (externals.texture(node.id), externals.texture_view(node.id))
                            {
                                resolved_textures.insert(node.id, (tex, view));
                            }
                        }
                        GraphResourceDesc::Buffer(_) => {
                            if let Some(buf) = externals.buffer(node.id) {
                                resolved_buffers.insert(node.id, buf);
                            }
                        }
                    }
                } else if let Some(&slot_id) = compiled.resource_to_slot.get(&node.id) {
                    if let Some(pool_key) = slot_to_tex_key.get(&slot_id) {
                        if let Some(entry) = self.texture_pool.get(pool_key) {
                            resolved_textures.insert(node.id, (&entry.texture, &entry.view));
                        }
                    } else if let Some(pool_key) = slot_to_buf_key.get(&slot_id)
                        && let Some(entry) = self.buffer_pool.get(pool_key)
                    {
                        resolved_buffers.insert(node.id, &entry.buffer);
                    }
                }
            }

            let mut encoder =
                device
                    .device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("tethys-render-graph-encoder"),
                    });

            let mut pass_error: Option<RenderError> = None;
            for pass in &compiled.compiled_passes {
                let Some(callback) = callbacks.get_mut(&pass.pass_id) else {
                    pass_error = Some(RenderError::graph_invalid_pass(format!(
                        "missing execution callback for surviving pass '{}' ({})",
                        pass.name, pass.pass_id
                    )));
                    break;
                };

                let mut ctx = PassExecutionContext {
                    device,
                    encoder: &mut encoder,
                    textures: &resolved_textures,
                    buffers: &resolved_buffers,
                    first_write_discards: &pass.first_write_discards,
                    counters: &mut counters,
                };

                if let Err(err) = callback(&mut ctx) {
                    pass_error = Some(err);
                    break;
                }
            }

            match pass_error {
                Some(err) => Err(err),
                None => Ok(encoder.finish()),
            }
        };

        let command_buffer = match execution_result {
            Ok(cmd) => cmd,
            Err(err) => {
                self.evict_stale(current_gen);
                return Err(err);
            }
        };

        device.queue().submit(core::iter::once(command_buffer));
        self.evict_stale(current_gen);
        counters.recompute_vram_total();

        Ok(counters)
    }

    fn evict_stale(&mut self, current_gen: u64) {
        let ttl = self.ttl_frames;

        let stale_textures: Vec<(TexturePoolKey, usize)> = self
            .texture_pool
            .iter()
            .filter(|(_, entry)| current_gen.saturating_sub(entry.last_used_generation) > ttl)
            .map(|(key, _)| *key)
            .collect();
        for key in stale_textures {
            if let Some(entry) = self.texture_pool.remove(&key) {
                entry.texture.destroy();
            }
        }

        let stale_buffers: Vec<(BufferPoolKey, usize)> = self
            .buffer_pool
            .iter()
            .filter(|(_, entry)| current_gen.saturating_sub(entry.last_used_generation) > ttl)
            .map(|(key, _)| *key)
            .collect();
        for key in stale_buffers {
            if let Some(entry) = self.buffer_pool.remove(&key) {
                entry.buffer.destroy();
            }
        }

        if self.texture_pool.is_empty() && self.buffer_pool.is_empty() {
            self.owning_device = None;
        }
    }
}

fn validate_execution_inputs(
    compiled: &CompiledRenderGraph,
    externals: &ExternalBindings<'_>,
    callbacks: &BTreeMap<PassId, PassCallback<'_>>,
) -> RenderResult<()> {
    for pass in &compiled.compiled_passes {
        if !callbacks.contains_key(&pass.pass_id) {
            return Err(RenderError::graph_invalid_pass(format!(
                "missing execution callback for surviving pass '{}' ({})",
                pass.name, pass.pass_id
            )));
        }

        for access in &pass.accesses {
            let node = compiled.resource(access.resource).ok_or_else(|| {
                RenderError::graph_invalid_resource(format!(
                    "compiled pass '{}' ({}) references unknown resource {}",
                    pass.name, pass.pass_id, access.resource
                ))
            })?;
            if node.is_external() {
                match &node.desc {
                    GraphResourceDesc::Texture(_) => {
                        if externals.texture(node.id).is_none()
                            || externals.texture_view(node.id).is_none()
                        {
                            return Err(RenderError::graph_invalid_resource(format!(
                                "missing external texture binding for '{}' ({}) used by pass '{}'",
                                node.label(),
                                node.id,
                                pass.name
                            )));
                        }
                    }
                    GraphResourceDesc::Buffer(_) => {
                        if externals.buffer(node.id).is_none() {
                            return Err(RenderError::graph_invalid_resource(format!(
                                "missing external buffer binding for '{}' ({}) used by pass '{}'",
                                node.label(),
                                node.id,
                                pass.name
                            )));
                        }
                    }
                }
            }
        }
    }

    Ok(())
}
