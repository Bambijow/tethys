//! Usage-unioned transient GPU memory aliasing and first-write discard handoff planner.
//!
//! Computes exact inclusive pass liveness intervals `[first_use_pass_idx, last_use_pass_idx]` over
//! surviving compiled passes and assigns non-overlapping transient resources with compatible
//! footprints and WebGPU-legal unioned usages to shared [`PhysicalSlotId`] pool entries.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{RenderError, RenderResult};
use crate::graph::builder::{GraphResourceDesc, GraphResourceNode, PhysicalSlotId};
use crate::graph::compiler::CompiledPass;
use crate::resource::{
    ResourceId, TextureFootprint, validate_buffer_usage, validate_texture_format_usage,
};

/// Inclusive execution interval `[first_use_pass_idx, last_use_pass_idx]` over
/// [`crate::graph::compiler::CompiledRenderGraph::compiled_passes`] during which a surviving
/// transient resource is live.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct ResourceLifetimeInterval {
    /// Zero-based index into `compiled_passes` where the transient resource is first written.
    pub first_use_pass_idx: usize,
    /// Zero-based index into `compiled_passes` where the transient resource is last accessed (inclusive).
    pub last_use_pass_idx: usize,
}

impl ResourceLifetimeInterval {
    /// Constructs an inclusive lifetime interval `[first_use_pass_idx, last_use_pass_idx]`.
    #[inline]
    pub const fn new(first_use_pass_idx: usize, last_use_pass_idx: usize) -> Self {
        Self {
            first_use_pass_idx,
            last_use_pass_idx,
        }
    }

    /// Returns `true` if `self` and `other` share at least one pass index (inclusive endpoints).
    #[inline]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.first_use_pass_idx <= other.last_use_pass_idx
            && other.first_use_pass_idx <= self.last_use_pass_idx
    }

    /// Returns `true` if `self` ends strictly before `next` begins (`self.last < next.first`).
    #[inline]
    pub const fn precedes_strictly(&self, next: &Self) -> bool {
        self.last_use_pass_idx < next.first_use_pass_idx
    }
}

/// Per-pass handoff annotation emitted when a surviving transient resource enters its first write.
///
/// Signals to the RHI executor that prior physical slot contents may be discarded (`LoadOp::Clear`
/// or uninitialized overwrite) rather than preserved across aliased virtual lifetimes.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct TransientResourceHandoff {
    /// Virtual transient resource starting its lifetime on this pass.
    pub resource: ResourceId,
    /// Physical pool slot backing `resource`.
    pub physical_slot: PhysicalSlotId,
    /// `true` indicating the pass overwrites/initializes `resource` and prior slot data is dead.
    pub first_write_discard: bool,
    /// `true` when `physical_slot` was already used earlier in the frame by another virtual resource.
    pub is_reused_slot: bool,
}

/// Concrete GPU resource allocation kind for a pooled physical transient slot.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum PhysicalSlotKind {
    /// Pooled physical texture sharing an identical [`TextureFootprint`] and unioned usage flags.
    Texture {
        /// Shared physical dimensions, format, mip count, and sample count.
        footprint: TextureFootprint,
        /// Bitwise union of `wgpu::TextureUsages` across all virtual textures assigned to this slot.
        usage: wgpu::TextureUsages,
    },
    /// Pooled physical buffer sharing byte capacity `size` and unioned usage flags.
    Buffer {
        /// Physical buffer capacity in bytes.
        size: u64,
        /// Bitwise union of `wgpu::BufferUsages` across all virtual buffers assigned to this slot.
        usage: wgpu::BufferUsages,
    },
}

impl PhysicalSlotKind {
    /// Returns the estimated physical VRAM byte footprint of this slot kind.
    #[inline]
    pub fn estimated_bytes(&self) -> u64 {
        match self {
            Self::Texture { footprint, .. } => footprint.estimated_bytes(),
            Self::Buffer { size, .. } => *size,
        }
    }

    /// Returns the [`TextureFootprint`] if this slot backs transient textures.
    #[inline]
    pub const fn texture_footprint(&self) -> Option<TextureFootprint> {
        match self {
            Self::Texture { footprint, .. } => Some(*footprint),
            Self::Buffer { .. } => None,
        }
    }

    /// Returns the unioned `wgpu::TextureUsages` if this slot backs transient textures.
    #[inline]
    pub const fn texture_usage(&self) -> Option<wgpu::TextureUsages> {
        match self {
            Self::Texture { usage, .. } => Some(*usage),
            Self::Buffer { .. } => None,
        }
    }

    /// Returns the physical byte size if this slot backs transient buffers.
    #[inline]
    pub const fn buffer_size(&self) -> Option<u64> {
        match self {
            Self::Texture { .. } => None,
            Self::Buffer { size, .. } => Some(*size),
        }
    }

    /// Returns the unioned `wgpu::BufferUsages` if this slot backs transient buffers.
    #[inline]
    pub const fn buffer_usage(&self) -> Option<wgpu::BufferUsages> {
        match self {
            Self::Texture { .. } => None,
            Self::Buffer { usage, .. } => Some(*usage),
        }
    }
}

/// Pooled physical transient GPU memory slot produced by render-graph lifetime aliasing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PhysicalSlotDesc {
    /// Zero-based identifier of this slot in `CompiledRenderGraph::physical_slots`.
    pub slot_id: PhysicalSlotId,
    /// Concrete texture or buffer allocation parameters (including unioned usage flags).
    pub kind: PhysicalSlotKind,
    /// Estimated physical VRAM byte size of this slot.
    pub estimated_bytes: u64,
    /// Virtual transient resources assigned to this slot in execution lifetime order.
    pub assigned_resources: Vec<ResourceId>,
}

pub(crate) struct AliasingAllocation {
    pub(crate) physical_slots: Vec<PhysicalSlotDesc>,
    pub(crate) resource_to_slot: BTreeMap<ResourceId, PhysicalSlotId>,
    pub(crate) resource_lifetimes: BTreeMap<ResourceId, ResourceLifetimeInterval>,
    pub(crate) transient_vram_unaliased_bytes: u64,
    pub(crate) transient_vram_aliased_bytes: u64,
    pub(crate) persistent_vram_bytes: u64,
    pub(crate) aliased_resource_slots: u32,
}

#[inline]
fn can_alias_texture_usage(footprint: &TextureFootprint, union_usage: wgpu::TextureUsages) -> bool {
    if footprint.sample_count > 1 {
        if !union_usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
            return false;
        }
        if union_usage
            .intersects(wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::STORAGE_ATOMIC)
        {
            return false;
        }
    }
    validate_texture_format_usage(footprint.format, union_usage).is_ok()
}

pub(crate) fn allocate_transient_slots(
    resources: &[GraphResourceNode],
    pinned_outputs: &BTreeSet<ResourceId>,
    compiled_passes: &mut [CompiledPass],
) -> RenderResult<AliasingAllocation> {
    let persistent_vram_bytes = resources
        .iter()
        .filter(|node| node.is_external())
        .fold(0_u64, |acc, node| {
            acc.saturating_add(node.estimated_bytes())
        });

    let mut resource_lifetimes: BTreeMap<ResourceId, ResourceLifetimeInterval> = BTreeMap::new();
    for (pass_idx, pass) in compiled_passes.iter().enumerate() {
        for access in &pass.accesses {
            let node = &resources[access.resource.as_usize()];
            if node.is_transient() {
                resource_lifetimes
                    .entry(access.resource)
                    .and_modify(|interval| interval.last_use_pass_idx = pass_idx)
                    .or_insert_with(|| ResourceLifetimeInterval::new(pass_idx, pass_idx));
            }
        }
    }

    // Any pinned transient output must remain intact through the final compiled pass so its
    // physical slot cannot be reused and overwritten later in the frame.
    if let Some(final_pass_idx) = compiled_passes.len().checked_sub(1) {
        for (&res_id, interval) in &mut resource_lifetimes {
            if pinned_outputs.contains(&res_id) && interval.last_use_pass_idx < final_pass_idx {
                interval.last_use_pass_idx = final_pass_idx;
            }
        }
    }

    let transient_vram_unaliased_bytes = resource_lifetimes.keys().fold(0_u64, |acc, res_id| {
        acc.saturating_add(resources[res_id.as_usize()].estimated_bytes())
    });

    // Deterministic interval scan order: (first_use_pass_idx, last_use_pass_idx, resource_id).
    let mut candidates: Vec<(usize, usize, ResourceId)> = resource_lifetimes
        .iter()
        .map(|(&res_id, interval)| {
            (
                interval.first_use_pass_idx,
                interval.last_use_pass_idx,
                res_id,
            )
        })
        .collect();
    candidates.sort_unstable();

    let mut physical_slots: Vec<PhysicalSlotDesc> = Vec::new();
    let mut slot_last_use: Vec<usize> = Vec::new();
    let mut resource_to_slot: BTreeMap<ResourceId, PhysicalSlotId> = BTreeMap::new();

    for (first_use, last_use, res_id) in candidates {
        let node = &resources[res_id.as_usize()];
        match &node.desc {
            GraphResourceDesc::Texture(tex_desc) => {
                let candidate_fp = tex_desc.footprint();
                let chosen_slot = select_texture_slot(
                    &physical_slots,
                    &slot_last_use,
                    &candidate_fp,
                    tex_desc.usage,
                    first_use,
                );

                if let Some(slot_idx) = chosen_slot {
                    let slot = &mut physical_slots[slot_idx];
                    if let PhysicalSlotKind::Texture { usage, .. } = &mut slot.kind {
                        *usage |= tex_desc.usage;
                    }
                    slot.assigned_resources.push(res_id);
                    slot_last_use[slot_idx] = last_use;
                    let slot_id = slot.slot_id;
                    resource_to_slot.insert(res_id, slot_id);
                    compiled_passes[first_use].first_write_discards.push(
                        TransientResourceHandoff {
                            resource: res_id,
                            physical_slot: slot_id,
                            first_write_discard: true,
                            is_reused_slot: true,
                        },
                    );
                } else {
                    let raw_slot = u32::try_from(physical_slots.len()).map_err(|_| {
                        RenderError::graph_invalid_resource(
                            "render graph exceeded u32::MAX physical transient slots",
                        )
                    })?;
                    let slot_id = PhysicalSlotId::new(raw_slot);
                    let estimated_bytes = candidate_fp.estimated_bytes();
                    physical_slots.push(PhysicalSlotDesc {
                        slot_id,
                        kind: PhysicalSlotKind::Texture {
                            footprint: candidate_fp,
                            usage: tex_desc.usage,
                        },
                        estimated_bytes,
                        assigned_resources: vec![res_id],
                    });
                    slot_last_use.push(last_use);
                    resource_to_slot.insert(res_id, slot_id);
                    compiled_passes[first_use].first_write_discards.push(
                        TransientResourceHandoff {
                            resource: res_id,
                            physical_slot: slot_id,
                            first_write_discard: true,
                            is_reused_slot: false,
                        },
                    );
                }
            }
            GraphResourceDesc::Buffer(buf_desc) => {
                let chosen_slot = select_buffer_slot(
                    &physical_slots,
                    &slot_last_use,
                    buf_desc.size,
                    buf_desc.usage,
                    first_use,
                );

                if let Some(slot_idx) = chosen_slot {
                    let slot = &mut physical_slots[slot_idx];
                    if let PhysicalSlotKind::Buffer { usage, .. } = &mut slot.kind {
                        *usage |= buf_desc.usage;
                    }
                    slot.assigned_resources.push(res_id);
                    slot_last_use[slot_idx] = last_use;
                    let slot_id = slot.slot_id;
                    resource_to_slot.insert(res_id, slot_id);
                    compiled_passes[first_use].first_write_discards.push(
                        TransientResourceHandoff {
                            resource: res_id,
                            physical_slot: slot_id,
                            first_write_discard: true,
                            is_reused_slot: true,
                        },
                    );
                } else {
                    let raw_slot = u32::try_from(physical_slots.len()).map_err(|_| {
                        RenderError::graph_invalid_resource(
                            "render graph exceeded u32::MAX physical transient slots",
                        )
                    })?;
                    let slot_id = PhysicalSlotId::new(raw_slot);
                    physical_slots.push(PhysicalSlotDesc {
                        slot_id,
                        kind: PhysicalSlotKind::Buffer {
                            size: buf_desc.size,
                            usage: buf_desc.usage,
                        },
                        estimated_bytes: buf_desc.size,
                        assigned_resources: vec![res_id],
                    });
                    slot_last_use.push(last_use);
                    resource_to_slot.insert(res_id, slot_id);
                    compiled_passes[first_use].first_write_discards.push(
                        TransientResourceHandoff {
                            resource: res_id,
                            physical_slot: slot_id,
                            first_write_discard: true,
                            is_reused_slot: false,
                        },
                    );
                }
            }
        }
    }

    for pass in compiled_passes.iter_mut() {
        pass.first_write_discards
            .sort_unstable_by_key(|handoff| handoff.resource);
    }

    let transient_vram_aliased_bytes = physical_slots
        .iter()
        .fold(0_u64, |acc, slot| acc.saturating_add(slot.estimated_bytes));

    let shared_slot_count = physical_slots
        .iter()
        .filter(|slot| slot.assigned_resources.len() > 1)
        .count();
    let aliased_resource_slots = u32::try_from(shared_slot_count).unwrap_or(u32::MAX);

    Ok(AliasingAllocation {
        physical_slots,
        resource_to_slot,
        resource_lifetimes,
        transient_vram_unaliased_bytes,
        transient_vram_aliased_bytes,
        persistent_vram_bytes,
        aliased_resource_slots,
    })
}

fn select_texture_slot(
    physical_slots: &[PhysicalSlotDesc],
    slot_last_use: &[usize],
    candidate_fp: &TextureFootprint,
    candidate_usage: wgpu::TextureUsages,
    candidate_first_use: usize,
) -> Option<usize> {
    let mut first_compatible = None;
    for (slot_idx, slot) in physical_slots.iter().enumerate() {
        if slot_last_use[slot_idx] >= candidate_first_use {
            continue;
        }
        let PhysicalSlotKind::Texture { footprint, usage } = &slot.kind else {
            continue;
        };
        if footprint != candidate_fp {
            continue;
        }
        let unioned = *usage | candidate_usage;
        if !can_alias_texture_usage(footprint, unioned) {
            continue;
        }
        if usage.contains(candidate_usage) {
            return Some(slot_idx);
        }
        if first_compatible.is_none() {
            first_compatible = Some(slot_idx);
        }
    }
    first_compatible
}

fn select_buffer_slot(
    physical_slots: &[PhysicalSlotDesc],
    slot_last_use: &[usize],
    candidate_size: u64,
    candidate_usage: wgpu::BufferUsages,
    candidate_first_use: usize,
) -> Option<usize> {
    let mut first_compatible = None;
    for (slot_idx, slot) in physical_slots.iter().enumerate() {
        if slot_last_use[slot_idx] >= candidate_first_use {
            continue;
        }
        let PhysicalSlotKind::Buffer { size, usage } = &slot.kind else {
            continue;
        };
        if *size != candidate_size {
            continue;
        }
        let unioned = *usage | candidate_usage;
        if validate_buffer_usage(unioned).is_err() {
            continue;
        }
        if usage.contains(candidate_usage) {
            return Some(slot_idx);
        }
        if first_compatible.is_none() {
            first_compatible = Some(slot_idx);
        }
    }
    first_compatible
}
