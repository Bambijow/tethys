//! Declarative render-graph dependency validator, dead-pass culler, and deterministic Kahn
//! topological compiler.

use core::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::graph::aliasing::{
    PhysicalSlotDesc, ResourceLifetimeInterval, TransientResourceHandoff, allocate_transient_slots,
};
use crate::graph::builder::{
    GraphResourceNode, PassId, PassNode, PassResourceAccess, PhysicalSlotId, RenderGraphBuilder,
    ResourceAccessMode,
};
use crate::resource::ResourceId;

/// Surviving render-graph pass scheduled in deterministic topological execution order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompiledPass {
    /// Original declaration-time pass identifier.
    pub pass_id: PassId,
    /// Human-readable unique pass name.
    pub name: String,
    /// Virtual resource read/write accesses declared by this pass.
    pub accesses: Vec<PassResourceAccess>,
    /// Whether this pass was marked as having observable external side effects.
    pub has_side_effects: bool,
    /// Transient resources entering their first write on this pass (sorted by [`ResourceId`]).
    pub first_write_discards: Vec<TransientResourceHandoff>,
}

/// Immutable compiled render-graph execution plan produced by [`compile_graph`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompiledRenderGraph {
    /// All virtual resources registered in the builder in declaration order.
    pub resources: Vec<GraphResourceNode>,
    /// Surviving passes after dead-pass culling in deterministic topological order.
    pub compiled_passes: Vec<CompiledPass>,
    /// Eliminated dead pass identifiers in deterministic declaration order.
    pub culled_pass_ids: Vec<PassId>,
    /// Eliminated dead pass names in deterministic declaration order.
    pub culled_pass_names: Vec<String>,
    /// Pooled physical transient resource slots with unioned GPU usage flags.
    pub physical_slots: Vec<PhysicalSlotDesc>,
    /// Mapping from surviving virtual transient [`ResourceId`] to pooled [`PhysicalSlotId`].
    pub resource_to_slot: BTreeMap<ResourceId, PhysicalSlotId>,
    /// Inclusive `[first_use_pass_idx, last_use_pass_idx]` liveness intervals over `compiled_passes`.
    pub resource_lifetimes: BTreeMap<ResourceId, ResourceLifetimeInterval>,
    /// Sum of logical byte footprints across surviving transient resources prior to aliasing.
    pub transient_vram_unaliased_bytes: u64,
    /// Physical transient VRAM bytes required after usage-unioned lifetime aliasing.
    pub transient_vram_aliased_bytes: u64,
    /// Sum of estimated byte footprints across imported external resources.
    pub persistent_vram_bytes: u64,
    /// Number of physical transient resource pool slots shared across two or more virtual resources.
    pub aliased_resource_slots: u32,
}

impl CompiledRenderGraph {
    /// Seeds deterministic [`FrameCounters`] reflecting pass culling, physical VRAM estimates,
    /// and transient memory aliasing prior to RHI draw submission.
    pub fn initial_counters(&self) -> FrameCounters {
        let mut counters = FrameCounters {
            draw_calls: 0,
            triangles: 0,
            vram_estimate_bytes: 0,
            transient_vram_aliased_bytes: self.transient_vram_aliased_bytes,
            transient_vram_unaliased_bytes: self.transient_vram_unaliased_bytes,
            persistent_vram_bytes: self.persistent_vram_bytes,
            executed_passes: u32::try_from(self.compiled_passes.len()).unwrap_or(u32::MAX),
            culled_passes: u32::try_from(self.culled_pass_ids.len()).unwrap_or(u32::MAX),
            aliased_resource_slots: self.aliased_resource_slots,
            overdraw_ratio: None,
        };
        counters.recompute_vram_total();
        counters
    }

    /// Looks up a registered virtual resource node by [`ResourceId`].
    #[inline]
    pub fn resource(&self, id: ResourceId) -> Option<&GraphResourceNode> {
        self.resources.get(id.as_usize())
    }

    /// Looks up a pooled physical slot descriptor by [`PhysicalSlotId`].
    #[inline]
    pub fn physical_slot(&self, id: PhysicalSlotId) -> Option<&PhysicalSlotDesc> {
        self.physical_slots.get(id.as_usize())
    }

    /// Looks up the pooled [`PhysicalSlotDesc`] assigned to a surviving transient `resource`.
    #[inline]
    pub fn physical_slot_for_resource(&self, resource: ResourceId) -> Option<&PhysicalSlotDesc> {
        let slot_id = self.resource_to_slot.get(&resource).copied()?;
        self.physical_slot(slot_id)
    }

    /// Looks up the compiled-pass liveness interval of a surviving transient `resource`.
    #[inline]
    pub fn lifetime_for_resource(&self, resource: ResourceId) -> Option<ResourceLifetimeInterval> {
        self.resource_lifetimes.get(&resource).copied()
    }
}

/// Validates pass/resource handles and write hazards, detects dependency cycles across all passes,
/// culls dead unreferenced passes, topologically orders surviving passes via Kahn's algorithm, and
/// plans usage-unioned transient memory aliasing.
pub fn compile_graph(builder: &RenderGraphBuilder) -> RenderResult<CompiledRenderGraph> {
    let resources = builder.resources();
    let passes = builder.passes();
    let pinned_outputs = builder.pinned_outputs();

    validate_references(resources, passes, pinned_outputs)?;

    // Build explicit `.after(...)` ordering graph and verify it is acyclic first so explicit
    // transitive reachability forms a strict partial order for multi-writer disambiguation.
    let pass_count = passes.len();
    let mut explicit_preds: Vec<BTreeSet<PassId>> = vec![BTreeSet::new(); pass_count];
    let mut explicit_succs: Vec<BTreeSet<PassId>> = vec![BTreeSet::new(); pass_count];
    for pass in passes {
        for &pred_id in &pass.explicit_after {
            explicit_preds[pass.id.as_usize()].insert(pred_id);
            explicit_succs[pred_id.as_usize()].insert(pass.id);
        }
    }

    let explicit_topo = kahn_topological_sort(passes, &explicit_preds, &explicit_succs)?;
    let explicit_reachable =
        compute_transitive_reachability(pass_count, &explicit_topo, &explicit_succs);

    // Build full directed pass dependency graph (explicit `.after(...)` + resource producer/hazard edges).
    let mut predecessors = explicit_preds;
    let mut successors = explicit_succs;

    build_resource_dependency_edges(
        resources,
        passes,
        &explicit_reachable,
        &mut predecessors,
        &mut successors,
    )?;

    // Run Kahn's algorithm across ALL declared passes (catching cycles even inside unpinned branches).
    let full_topo_order = kahn_topological_sort(passes, &predecessors, &successors)?;

    // Backward liveness propagation from side-effect passes and writers of pinned outputs.
    let live_passes = compute_live_passes(passes, pinned_outputs, &predecessors);

    let mut compiled_passes: Vec<CompiledPass> = Vec::with_capacity(live_passes.len());
    for pass_id in full_topo_order {
        if live_passes.contains(&pass_id) {
            let node = &passes[pass_id.as_usize()];
            compiled_passes.push(CompiledPass {
                pass_id: node.id,
                name: node.name.clone(),
                accesses: node.accesses.clone(),
                has_side_effects: node.has_side_effects,
                first_write_discards: Vec::new(),
            });
        }
    }

    let mut culled_pass_ids = Vec::new();
    let mut culled_pass_names = Vec::new();
    for pass in passes {
        if !live_passes.contains(&pass.id) {
            culled_pass_ids.push(pass.id);
            culled_pass_names.push(pass.name.clone());
        }
    }

    // Enforce post-culling first-write invariant on every surviving transient resource.
    verify_surviving_transient_first_writes(resources, &compiled_passes)?;

    // Compute usage-unioned physical slot aliasing and first-write discard handoffs.
    let aliasing = allocate_transient_slots(resources, pinned_outputs, &mut compiled_passes)?;

    Ok(CompiledRenderGraph {
        resources: resources.to_vec(),
        compiled_passes,
        culled_pass_ids,
        culled_pass_names,
        physical_slots: aliasing.physical_slots,
        resource_to_slot: aliasing.resource_to_slot,
        resource_lifetimes: aliasing.resource_lifetimes,
        transient_vram_unaliased_bytes: aliasing.transient_vram_unaliased_bytes,
        transient_vram_aliased_bytes: aliasing.transient_vram_aliased_bytes,
        persistent_vram_bytes: aliasing.persistent_vram_bytes,
        aliased_resource_slots: aliasing.aliased_resource_slots,
    })
}

fn validate_references(
    resources: &[GraphResourceNode],
    passes: &[PassNode],
    pinned_outputs: &BTreeSet<ResourceId>,
) -> RenderResult<()> {
    for &pinned in pinned_outputs {
        if pinned.as_usize() >= resources.len() {
            return Err(RenderError::graph_invalid_resource(format!(
                "pinned output references unknown resource {pinned} (registered count: {})",
                resources.len()
            )));
        }
    }

    for pass in passes {
        for access in &pass.accesses {
            if access.resource.as_usize() >= resources.len() {
                return Err(RenderError::graph_invalid_resource(format!(
                    "pass '{}' ({}) references unknown resource {} (registered count: {})",
                    pass.name,
                    pass.id,
                    access.resource,
                    resources.len()
                )));
            }
        }
        for &dep_pass in &pass.explicit_after {
            if dep_pass == pass.id {
                return Err(RenderError::graph_cycle(format!(
                    "pass '{}' ({}) declares an explicit self-dependency",
                    pass.name, pass.id
                )));
            }
            if dep_pass.as_usize() >= passes.len() {
                return Err(RenderError::graph_invalid_pass(format!(
                    "pass '{}' ({}) references unknown predecessor pass {} (declared count: {})",
                    pass.name,
                    pass.id,
                    dep_pass,
                    passes.len()
                )));
            }
        }
    }

    Ok(())
}

fn compute_transitive_reachability(
    pass_count: usize,
    topo_order: &[PassId],
    succs: &[BTreeSet<PassId>],
) -> Vec<BTreeSet<PassId>> {
    let mut reachable = vec![BTreeSet::new(); pass_count];
    for &u in topo_order.iter().rev() {
        let mut set = BTreeSet::new();
        for &v in &succs[u.as_usize()] {
            set.insert(v);
            set.extend(reachable[v.as_usize()].iter().copied());
        }
        reachable[u.as_usize()] = set;
    }
    reachable
}

#[inline]
fn explicit_reaches(reachable: &[BTreeSet<PassId>], from: PassId, to: PassId) -> bool {
    reachable[from.as_usize()].contains(&to)
}

#[derive(Default)]
struct ResourceUsageBuckets {
    pure_writers: Vec<PassId>,
    read_writers: Vec<PassId>,
    pure_readers: Vec<PassId>,
}

struct DeferredReaderAttachment {
    resource_idx: usize,
    writer_chain: Vec<(PassId, ResourceAccessMode)>,
    pure_readers: Vec<PassId>,
}

fn build_resource_dependency_edges(
    resources: &[GraphResourceNode],
    passes: &[PassNode],
    explicit_reachable: &[BTreeSet<PassId>],
    predecessors: &mut [BTreeSet<PassId>],
    successors: &mut [BTreeSet<PassId>],
) -> RenderResult<()> {
    let mut buckets: Vec<ResourceUsageBuckets> = (0..resources.len())
        .map(|_| ResourceUsageBuckets::default())
        .collect();

    for pass in passes {
        for access in &pass.accesses {
            let bucket = &mut buckets[access.resource.as_usize()];
            match access.mode {
                ResourceAccessMode::Write => bucket.pure_writers.push(pass.id),
                ResourceAccessMode::ReadWrite => bucket.read_writers.push(pass.id),
                ResourceAccessMode::Read => bucket.pure_readers.push(pass.id),
            }
        }
    }

    let mut deferred_reader_attachments: Vec<DeferredReaderAttachment> = Vec::new();

    for (res_idx, mut bucket) in buckets.into_iter().enumerate() {
        let resource_node = &resources[res_idx];
        if bucket.pure_writers.is_empty()
            && bucket.read_writers.is_empty()
            && bucket.pure_readers.is_empty()
        {
            continue;
        }

        if resource_node.is_transient() && bucket.pure_writers.is_empty() {
            let first_consumer = bucket
                .read_writers
                .first()
                .or_else(|| bucket.pure_readers.first())
                .copied()
                .unwrap_or(PassId::new(0));
            let pass_name = &passes[first_consumer.as_usize()].name;
            return Err(RenderError::graph_unproduced_read(format!(
                "pass '{pass_name}' ({first_consumer}) reads or read-writes transient resource '{}' ({}) with no pure Write producer",
                resource_node.label(),
                resource_node.id
            )));
        }

        if bucket.pure_writers.len() > 1 {
            sort_explicit_pass_chain(
                &mut bucket.pure_writers,
                explicit_reachable,
                passes,
                resource_node,
            )?;
        }

        if bucket.read_writers.len() > 1 {
            sort_explicit_pass_chain(
                &mut bucket.read_writers,
                explicit_reachable,
                passes,
                resource_node,
            )?;
        }

        let writer_chain = assemble_writer_chain(
            resource_node,
            &bucket.pure_writers,
            &bucket.read_writers,
            explicit_reachable,
            passes,
        )?;

        for pair in writer_chain.windows(2) {
            add_dependency_edge(predecessors, successors, pair[0].0, pair[1].0);
        }

        if !writer_chain.is_empty() && !bucket.pure_readers.is_empty() {
            if resource_node.is_transient() {
                // Every reader of a transient resource unconditionally depends on at least its
                // initial pure-Write producer `writer_chain[0]`.
                let initial_producer = writer_chain[0].0;
                for &reader in &bucket.pure_readers {
                    add_dependency_edge(predecessors, successors, initial_producer, reader);
                }
            }

            if resource_node.is_external() || writer_chain.len() > 1 {
                deferred_reader_attachments.push(DeferredReaderAttachment {
                    resource_idx: res_idx,
                    writer_chain,
                    pure_readers: bucket.pure_readers,
                });
            }
        }
    }

    if !deferred_reader_attachments.is_empty() {
        let mut base_topo = kahn_topological_sort(passes, predecessors, successors)?;
        let mut known_reachable =
            compute_transitive_reachability(passes.len(), &base_topo, successors);

        for attachment in deferred_reader_attachments {
            let resource_node = &resources[attachment.resource_idx];
            let last_writer = attachment.writer_chain[attachment.writer_chain.len() - 1].0;
            let mut added_any = false;

            for reader in attachment.pure_readers {
                let first_writer_after_reader =
                    attachment.writer_chain.iter().position(|&(writer_id, _)| {
                        explicit_reaches(&known_reachable, reader, writer_id)
                    });

                match first_writer_after_reader {
                    None => {
                        if add_dependency_edge(predecessors, successors, last_writer, reader) {
                            added_any = true;
                        }
                    }
                    Some(0) => {
                        if resource_node.is_transient()
                            && add_dependency_edge(
                                predecessors,
                                successors,
                                attachment.writer_chain[0].0,
                                reader,
                            )
                        {
                            added_any = true;
                        }
                    }
                    Some(idx) => {
                        if add_dependency_edge(
                            predecessors,
                            successors,
                            attachment.writer_chain[idx - 1].0,
                            reader,
                        ) {
                            added_any = true;
                        }
                    }
                }
            }

            if added_any {
                base_topo = kahn_topological_sort(passes, predecessors, successors)?;
                known_reachable =
                    compute_transitive_reachability(passes.len(), &base_topo, successors);
            }
        }
    }

    Ok(())
}

fn sort_explicit_pass_chain(
    chain: &mut [PassId],
    explicit_reachable: &[BTreeSet<PassId>],
    passes: &[PassNode],
    resource_node: &GraphResourceNode,
) -> RenderResult<()> {
    for i in 0..chain.len() {
        for j in (i + 1)..chain.len() {
            let a = chain[i];
            let b = chain[j];
            if !explicit_reaches(explicit_reachable, a, b)
                && !explicit_reaches(explicit_reachable, b, a)
            {
                return Err(RenderError::graph_duplicate_write(format!(
                    "passes '{}' ({a}) and '{}' ({b}) both write resource '{}' ({}) without an explicit .after(...) ordering chain",
                    passes[a.as_usize()].name,
                    passes[b.as_usize()].name,
                    resource_node.label(),
                    resource_node.id
                )));
            }
        }
    }

    chain.sort_by(|&a, &b| {
        if a == b {
            Ordering::Equal
        } else if explicit_reaches(explicit_reachable, a, b) {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    });
    Ok(())
}

fn assemble_writer_chain(
    resource_node: &GraphResourceNode,
    pure_writers: &[PassId],
    read_writers: &[PassId],
    explicit_reachable: &[BTreeSet<PassId>],
    passes: &[PassNode],
) -> RenderResult<Vec<(PassId, ResourceAccessMode)>> {
    if pure_writers.is_empty() {
        return Ok(read_writers
            .iter()
            .map(|&id| (id, ResourceAccessMode::ReadWrite))
            .collect());
    }

    if read_writers.is_empty() {
        return Ok(pure_writers
            .iter()
            .map(|&id| (id, ResourceAccessMode::Write))
            .collect());
    }

    if pure_writers.len() == 1 {
        let w0 = pure_writers[0];
        if resource_node.is_transient() {
            let mut chain = Vec::with_capacity(1 + read_writers.len());
            chain.push((w0, ResourceAccessMode::Write));
            for &rw in read_writers {
                chain.push((rw, ResourceAccessMode::ReadWrite));
            }
            return Ok(chain);
        }

        let any_rw_before_w0 = read_writers
            .iter()
            .any(|&rw| explicit_reaches(explicit_reachable, rw, w0));
        if !any_rw_before_w0 {
            let mut chain = Vec::with_capacity(1 + read_writers.len());
            chain.push((w0, ResourceAccessMode::Write));
            for &rw in read_writers {
                chain.push((rw, ResourceAccessMode::ReadWrite));
            }
            return Ok(chain);
        }

        let all_rw_before_w0 = read_writers
            .iter()
            .all(|&rw| explicit_reaches(explicit_reachable, rw, w0));
        if all_rw_before_w0 {
            let mut chain = Vec::with_capacity(1 + read_writers.len());
            for &rw in read_writers {
                chain.push((rw, ResourceAccessMode::ReadWrite));
            }
            chain.push((w0, ResourceAccessMode::Write));
            return Ok(chain);
        }
    }

    // Multiple pure writers combined with read-writers (or split external writers): require all
    // writers to form a single explicit total chain.
    let mut combined: Vec<(PassId, ResourceAccessMode)> =
        Vec::with_capacity(pure_writers.len() + read_writers.len());
    for &w in pure_writers {
        combined.push((w, ResourceAccessMode::Write));
    }
    for &rw in read_writers {
        combined.push((rw, ResourceAccessMode::ReadWrite));
    }

    for i in 0..combined.len() {
        for j in (i + 1)..combined.len() {
            let a = combined[i].0;
            let b = combined[j].0;
            if !explicit_reaches(explicit_reachable, a, b)
                && !explicit_reaches(explicit_reachable, b, a)
            {
                return Err(RenderError::graph_duplicate_write(format!(
                    "passes '{}' ({a}) and '{}' ({b}) write resource '{}' ({}) without an explicit .after(...) ordering chain",
                    passes[a.as_usize()].name,
                    passes[b.as_usize()].name,
                    resource_node.label(),
                    resource_node.id
                )));
            }
        }
    }

    combined.sort_by(|&(a, _), &(b, _)| {
        if a == b {
            Ordering::Equal
        } else if explicit_reaches(explicit_reachable, a, b) {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    });

    if resource_node.is_transient() && combined[0].1 != ResourceAccessMode::Write {
        let first_id = combined[0].0;
        return Err(RenderError::graph_unproduced_read(format!(
            "pass '{}' ({first_id}) read-writes transient resource '{}' ({}) before any pure Write producer",
            passes[first_id.as_usize()].name,
            resource_node.label(),
            resource_node.id
        )));
    }

    Ok(combined)
}

#[inline]
fn add_dependency_edge(
    predecessors: &mut [BTreeSet<PassId>],
    successors: &mut [BTreeSet<PassId>],
    from: PassId,
    to: PassId,
) -> bool {
    if from != to {
        let inserted = predecessors[to.as_usize()].insert(from);
        successors[from.as_usize()].insert(to);
        inserted
    } else {
        false
    }
}

fn kahn_topological_sort(
    passes: &[PassNode],
    predecessors: &[BTreeSet<PassId>],
    successors: &[BTreeSet<PassId>],
) -> RenderResult<Vec<PassId>> {
    let pass_count = passes.len();
    let mut in_degree: Vec<usize> = predecessors.iter().map(BTreeSet::len).collect();
    let mut ready: BTreeSet<PassId> = BTreeSet::new();

    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            ready.insert(passes[idx].id);
        }
    }

    let mut sorted = Vec::with_capacity(pass_count);
    while let Some(pass_id) = ready.pop_first() {
        sorted.push(pass_id);
        for &succ in &successors[pass_id.as_usize()] {
            let deg = &mut in_degree[succ.as_usize()];
            *deg -= 1;
            if *deg == 0 {
                ready.insert(succ);
            }
        }
    }

    if sorted.len() < pass_count {
        let cyclic_names: Vec<String> = passes
            .iter()
            .filter(|p| in_degree[p.id.as_usize()] > 0)
            .map(|p| format!("'{}' ({})", p.name, p.id))
            .collect();
        return Err(RenderError::graph_cycle(format!(
            "cycle detected across {} pass(es): [{}]",
            cyclic_names.len(),
            cyclic_names.join(", ")
        )));
    }

    Ok(sorted)
}

fn compute_live_passes(
    passes: &[PassNode],
    pinned_outputs: &BTreeSet<ResourceId>,
    predecessors: &[BTreeSet<PassId>],
) -> BTreeSet<PassId> {
    let mut live = BTreeSet::new();
    let mut worklist = Vec::new();

    for pass in passes {
        let writes_pinned_output = pass
            .accesses
            .iter()
            .any(|access| access.mode.is_write() && pinned_outputs.contains(&access.resource));
        if (pass.has_side_effects || writes_pinned_output) && live.insert(pass.id) {
            worklist.push(pass.id);
        }
    }

    while let Some(pass_id) = worklist.pop() {
        for &pred in &predecessors[pass_id.as_usize()] {
            if live.insert(pred) {
                worklist.push(pred);
            }
        }
    }

    live
}

fn verify_surviving_transient_first_writes(
    resources: &[GraphResourceNode],
    compiled_passes: &[CompiledPass],
) -> RenderResult<()> {
    let mut initialized_transients = BTreeSet::new();
    for pass in compiled_passes {
        for access in &pass.accesses {
            let node = &resources[access.resource.as_usize()];
            if node.is_transient()
                && initialized_transients.insert(access.resource)
                && access.mode != ResourceAccessMode::Write
            {
                return Err(RenderError::graph_unproduced_read(format!(
                    "surviving pass '{}' ({}) first accesses transient resource '{}' ({}) with {:?} instead of Write",
                    pass.name,
                    pass.pass_id,
                    node.label(),
                    node.id,
                    access.mode
                )));
            }
        }
    }
    Ok(())
}
