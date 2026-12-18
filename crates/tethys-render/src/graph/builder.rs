//! Declarative render-graph resource and pass builder contracts.
//!
//! [`RenderGraphBuilder`] records virtual transient and imported external GPU resources alongside
//! pass read/write access declarations on the CPU without requiring a live `wgpu::Device`.

use core::fmt;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::{RenderError, RenderResult};
use crate::graph::compiler::{CompiledRenderGraph, compile_graph};
use crate::resource::{BufferDesc, ResourceId, ResourceLifetimeKind, TextureDesc};

/// Strongly-typed identifier referencing a declared pass inside a [`RenderGraphBuilder`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct PassId(pub u32);

impl PassId {
    /// Constructs a [`PassId`] from a zero-based `u32` declaration index.
    #[inline]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw zero-based `u32` pass index.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Converts the underlying `u32` pass index to `usize` for dense slice indexing.
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for PassId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "p{}", self.0)
    }
}

/// Strongly-typed identifier referencing a pooled physical transient memory slot in a
/// [`CompiledRenderGraph`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct PhysicalSlotId(pub u32);

impl PhysicalSlotId {
    /// Constructs a [`PhysicalSlotId`] from a zero-based `u32` pool slot index.
    #[inline]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw zero-based `u32` physical slot index.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Converts the underlying `u32` physical slot index to `usize` for dense slice indexing.
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for PhysicalSlotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "s{}", self.0)
    }
}

/// Read/write access semantics declared by a render-graph pass on a virtual resource.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceAccessMode {
    /// Read-only consumption (sampled texture, uniform/storage read, copy source).
    Read,
    /// Full-overwrite / initial producer write (render attachment clear/discard, copy destination).
    Write,
    /// Read-modify-write access requiring previously initialized resource contents.
    ReadWrite,
}

impl ResourceAccessMode {
    /// Returns `true` when this access reads prior resource contents (`Read` or `ReadWrite`).
    #[inline]
    pub const fn is_read(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }

    /// Returns `true` when this access mutates resource contents (`Write` or `ReadWrite`).
    #[inline]
    pub const fn is_write(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }

    /// Coalesces two access declarations made by the same pass on the same resource.
    #[inline]
    const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Read, Self::Read) => Self::Read,
            (Self::Write, Self::Write) => Self::Write,
            _ => Self::ReadWrite,
        }
    }
}

/// Validated GPU texture or buffer descriptor stored on a [`GraphResourceNode`].
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum GraphResourceDesc {
    /// Virtual GPU texture descriptor.
    Texture(TextureDesc),
    /// Virtual GPU buffer descriptor.
    Buffer(BufferDesc),
}

impl GraphResourceDesc {
    /// Returns the human-readable debug label attached to the underlying descriptor.
    #[inline]
    pub fn label(&self) -> &str {
        match self {
            Self::Texture(desc) => &desc.label,
            Self::Buffer(desc) => &desc.label,
        }
    }

    /// Estimates the logical VRAM byte size of this resource descriptor.
    #[inline]
    pub fn estimated_bytes(&self) -> u64 {
        match self {
            Self::Texture(desc) => desc.estimated_bytes(),
            Self::Buffer(desc) => desc.size,
        }
    }

    /// Validates descriptor extents, mip counts, sample counts, and format/usage rules.
    #[inline]
    pub fn validate(&self) -> RenderResult<()> {
        match self {
            Self::Texture(desc) => desc.validate(),
            Self::Buffer(desc) => desc.validate(),
        }
    }

    /// Returns the underlying [`TextureDesc`] if this resource is a texture.
    #[inline]
    pub const fn as_texture(&self) -> Option<&TextureDesc> {
        match self {
            Self::Texture(desc) => Some(desc),
            Self::Buffer(_) => None,
        }
    }

    /// Returns the underlying [`BufferDesc`] if this resource is a buffer.
    #[inline]
    pub const fn as_buffer(&self) -> Option<&BufferDesc> {
        match self {
            Self::Texture(_) => None,
            Self::Buffer(desc) => Some(desc),
        }
    }
}

/// Virtual GPU resource registered inside a [`RenderGraphBuilder`].
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct GraphResourceNode {
    /// Zero-based virtual resource handle within the graph.
    pub id: ResourceId,
    /// Ownership and aliasing lifetime classification (`Transient` or `External`).
    pub lifetime: ResourceLifetimeKind,
    /// Validated texture or buffer descriptor.
    pub desc: GraphResourceDesc,
}

impl GraphResourceNode {
    /// Returns the human-readable debug label of this virtual resource.
    #[inline]
    pub fn label(&self) -> &str {
        self.desc.label()
    }

    /// Returns the estimated byte footprint of this virtual resource.
    #[inline]
    pub fn estimated_bytes(&self) -> u64 {
        self.desc.estimated_bytes()
    }

    /// Returns `true` if this resource is frame-transient and eligible for memory aliasing.
    #[inline]
    pub const fn is_transient(&self) -> bool {
        matches!(self.lifetime, ResourceLifetimeKind::Transient)
    }

    /// Returns `true` if this resource is an imported persistent/external GPU resource.
    #[inline]
    pub const fn is_external(&self) -> bool {
        matches!(self.lifetime, ResourceLifetimeKind::External)
    }
}

/// Single resource access entry declared by a [`PassNode`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct PassResourceAccess {
    /// Referenced virtual resource handle.
    pub resource: ResourceId,
    /// Read, write, or read-modify-write access mode.
    pub mode: ResourceAccessMode,
}

/// Declarative render-graph pass node recorded in declaration order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PassNode {
    /// Unique zero-based pass identifier assigned at declaration time.
    pub id: PassId,
    /// Non-empty, unique human-readable pass name.
    pub name: String,
    /// Deduplicated virtual resource accesses declared by this pass.
    pub accesses: Vec<PassResourceAccess>,
    /// Explicit ordering dependencies (`self` executes after every listed [`PassId`]).
    pub explicit_after: Vec<PassId>,
    /// When `true`, this pass has observable side effects and is exempt from dead-pass culling.
    pub has_side_effects: bool,
}

/// Scoped pass configuration builder passed to [`RenderGraphBuilder::add_pass`].
#[derive(Clone, Debug, Default)]
pub struct PassBuilder {
    accesses: Vec<PassResourceAccess>,
    explicit_after: Vec<PassId>,
    has_side_effects: bool,
}

impl PassBuilder {
    /// Declares read-only access to `resource`.
    pub fn read(&mut self, resource: ResourceId) -> &mut Self {
        self.record_access(resource, ResourceAccessMode::Read)
    }

    /// Declares producer/overwrite write access to `resource`.
    pub fn write(&mut self, resource: ResourceId) -> &mut Self {
        self.record_access(resource, ResourceAccessMode::Write)
    }

    /// Declares read-modify-write access to `resource`.
    pub fn read_write(&mut self, resource: ResourceId) -> &mut Self {
        self.record_access(resource, ResourceAccessMode::ReadWrite)
    }

    /// Declares an explicit execution ordering edge requiring this pass to run after `pass`.
    pub fn after(&mut self, pass: PassId) -> &mut Self {
        if !self.explicit_after.contains(&pass) {
            self.explicit_after.push(pass);
        }
        self
    }

    /// Marks whether this pass produces external side effects and must survive dead-pass culling.
    pub fn with_side_effects(&mut self, has_side_effects: bool) -> &mut Self {
        self.has_side_effects = has_side_effects;
        self
    }

    fn record_access(&mut self, resource: ResourceId, mode: ResourceAccessMode) -> &mut Self {
        if let Some(existing) = self.accesses.iter_mut().find(|a| a.resource == resource) {
            existing.mode = existing.mode.merge(mode);
        } else {
            self.accesses.push(PassResourceAccess { resource, mode });
        }
        self
    }
}

/// Pure-CPU deterministic builder for declarative render graphs.
#[derive(Clone, Debug, Default)]
pub struct RenderGraphBuilder {
    resources: Vec<GraphResourceNode>,
    passes: Vec<PassNode>,
    pass_names: BTreeSet<String>,
    pinned_outputs: BTreeSet<ResourceId>,
}

impl RenderGraphBuilder {
    /// Constructs an empty [`RenderGraphBuilder`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a frame-local transient texture after validating `desc`.
    ///
    /// Returns [`crate::error::RenderErrorCode::ErrRenderInvalidResourceDesc`] if `desc` is invalid.
    pub fn create_transient_texture(&mut self, desc: TextureDesc) -> RenderResult<ResourceId> {
        self.register_resource(
            ResourceLifetimeKind::Transient,
            GraphResourceDesc::Texture(desc),
        )
    }

    /// Registers a frame-local transient buffer after validating `desc`.
    ///
    /// Returns [`crate::error::RenderErrorCode::ErrRenderInvalidResourceDesc`] if `desc` is invalid.
    pub fn create_transient_buffer(&mut self, desc: BufferDesc) -> RenderResult<ResourceId> {
        self.register_resource(
            ResourceLifetimeKind::Transient,
            GraphResourceDesc::Buffer(desc),
        )
    }

    /// Imports an externally managed persistent or swapchain texture after validating `desc`.
    ///
    /// Returns [`crate::error::RenderErrorCode::ErrRenderInvalidResourceDesc`] if `desc` is invalid.
    pub fn import_external_texture(&mut self, desc: TextureDesc) -> RenderResult<ResourceId> {
        self.register_resource(
            ResourceLifetimeKind::External,
            GraphResourceDesc::Texture(desc),
        )
    }

    /// Imports an externally managed persistent buffer after validating `desc`.
    ///
    /// Returns [`crate::error::RenderErrorCode::ErrRenderInvalidResourceDesc`] if `desc` is invalid.
    pub fn import_external_buffer(&mut self, desc: BufferDesc) -> RenderResult<ResourceId> {
        self.register_resource(
            ResourceLifetimeKind::External,
            GraphResourceDesc::Buffer(desc),
        )
    }

    /// Declares a named render-graph pass configured via `build`.
    ///
    /// Rejects empty (or whitespace-only) and duplicate pass names with
    /// [`crate::error::RenderErrorCode::ErrRenderGraphInvalidPass`].
    pub fn add_pass(
        &mut self,
        name: impl Into<String>,
        build: impl FnOnce(&mut PassBuilder),
    ) -> RenderResult<PassId> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(RenderError::graph_invalid_pass(
                "pass name must not be empty or whitespace-only",
            ));
        }
        if self.pass_names.contains(&name) {
            return Err(RenderError::graph_invalid_pass(format!(
                "duplicate pass name '{name}'"
            )));
        }

        let raw_id = u32::try_from(self.passes.len()).map_err(|_| {
            RenderError::graph_invalid_pass("render graph exceeded u32::MAX declared passes")
        })?;
        let id = PassId::new(raw_id);

        let mut pass_builder = PassBuilder::default();
        build(&mut pass_builder);

        self.pass_names.insert(name.clone());
        self.passes.push(PassNode {
            id,
            name,
            accesses: pass_builder.accesses,
            explicit_after: pass_builder.explicit_after,
            has_side_effects: pass_builder.has_side_effects,
        });

        Ok(id)
    }

    /// Pins `resource` as a required graph output so passes producing it survive dead-pass culling.
    ///
    /// Returns [`crate::error::RenderErrorCode::ErrRenderGraphInvalidResource`] if `resource` was
    /// not registered in this builder.
    pub fn pin_output(&mut self, resource: ResourceId) -> RenderResult<()> {
        if resource.as_usize() >= self.resources.len() {
            return Err(RenderError::graph_invalid_resource(format!(
                "cannot pin unknown resource {resource} (registered count: {})",
                self.resources.len()
            )));
        }
        self.pinned_outputs.insert(resource);
        Ok(())
    }

    /// Validates dependencies, culls dead passes, topologically sorts surviving passes, and
    /// computes usage-unioned transient memory aliasing.
    #[inline]
    pub fn compile(&self) -> RenderResult<CompiledRenderGraph> {
        compile_graph(self)
    }

    /// Returns the slice of all registered virtual resources in declaration order.
    #[inline]
    pub fn resources(&self) -> &[GraphResourceNode] {
        &self.resources
    }

    /// Looks up a registered virtual resource node by [`ResourceId`].
    #[inline]
    pub fn resource(&self, id: ResourceId) -> Option<&GraphResourceNode> {
        self.resources.get(id.as_usize())
    }

    /// Returns the slice of all declared pass nodes in declaration order.
    #[inline]
    pub fn passes(&self) -> &[PassNode] {
        &self.passes
    }

    /// Looks up a declared pass node by [`PassId`].
    #[inline]
    pub fn pass(&self, id: PassId) -> Option<&PassNode> {
        self.passes.get(id.as_usize())
    }

    /// Returns the deterministic ordered set of pinned output resources.
    #[inline]
    pub fn pinned_outputs(&self) -> &BTreeSet<ResourceId> {
        &self.pinned_outputs
    }

    fn register_resource(
        &mut self,
        lifetime: ResourceLifetimeKind,
        desc: GraphResourceDesc,
    ) -> RenderResult<ResourceId> {
        desc.validate()?;
        let raw_id = u32::try_from(self.resources.len()).map_err(|_| {
            RenderError::graph_invalid_resource(
                "render graph exceeded u32::MAX registered resources",
            )
        })?;
        let id = ResourceId::new(raw_id);
        self.resources
            .push(GraphResourceNode { id, lifetime, desc });
        Ok(id)
    }
}
