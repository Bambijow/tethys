//! Deterministic headless UI layout tree ([`UiTree`]), incremental Taffy resolution,
//! ancestor visibility/clip propagation, modal tracking, and bit-exact rollback snapshots.

use core::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tethys_core::math::canonicalize_zero_f32;
use tethys_core::{StateHash, StateHasher};

use crate::error::{SimError, SimResult};
use crate::ui::schema::{
    FocusDirection, MAX_UI_DEPTH, UiDisplay, UiDocument, UiNodeIndex, UiNodeSpec, UiOverflow,
    UiRect, UiStyleSpec, UiTextSpec, hash_ui_node_id,
};
use crate::ui::text_metrics::{DeterministicMonospaceMetrics, TextMetricsProvider};

/// Default logical viewport width (`1280.0`) used when constructing a [`UiTree`].
pub const DEFAULT_UI_VIEWPORT_WIDTH: f32 = 1280.0;

/// Default logical viewport height (`720.0`) used when constructing a [`UiTree`].
pub const DEFAULT_UI_VIEWPORT_HEIGHT: f32 = 720.0;

/// Single materialized node inside [`UiTree`], indexed by dense pre-order [`UiNodeIndex`].
#[derive(Clone, Debug)]
pub struct UiNodeRecord {
    /// Dense pre-order node index (`0..N`).
    pub index: UiNodeIndex,
    /// Deterministic 64-bit BLAKE3-LE hash of [`Self::id`].
    pub node_id_hash: u64,
    /// Unique document node identifier.
    pub id: String,
    /// Parent node index (`None` for the root).
    pub parent: Option<UiNodeIndex>,
    /// Ordered child node indices.
    pub children: Vec<UiNodeIndex>,
    /// Canonical document pre-order paint order (`0..N`).
    pub paint_order: u32,
    /// Optional explicit stacking level (`None` inherits parent's effective `z_index`).
    pub explicit_z_index: Option<i32>,
    /// Resolved effective stacking level propagated from root (`0`) / ancestors.
    pub effective_z_index: i32,
    /// Local visibility flag set on this node.
    pub visible: bool,
    /// Resolved visibility (`parent_effective_visible && visible && display != None`).
    pub effective_visible: bool,
    /// Whether this node participates in pointer hit-testing.
    pub interactive: bool,
    /// Whether this node acts as a modal barrier when active.
    pub modal: bool,
    /// Whether this node can receive keyboard/gamepad focus.
    pub focusable: bool,
    /// Optional explicit tab-order priority.
    pub tab_index: Option<i32>,
    /// Resolved explicit directional focus neighbors (`[Up, Down, Left, Right]`).
    pub focus_neighbors: [Option<UiNodeIndex>; 4],
    /// Declarative Flexbox/Grid/Block layout style.
    pub style: UiStyleSpec,
    /// Optional text content specification for intrinsic leaf measurement.
    pub text: Option<UiTextSpec>,
    /// Resolved absolute viewport-space bounding rectangle (`-0.0 -> +0.0` canonicalized).
    pub rect: UiRect,
    /// Resolved viewport- and ancestor-clipped hit-testable rectangle (`rect.intersect(&parent_clip)`).
    pub clip_rect: UiRect,
    /// Backing Taffy node identifier inside [`UiTree`].
    pub(crate) taffy_node: taffy::NodeId,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct UiNodeSnapshot {
    index: UiNodeIndex,
    node_id_hash: u64,
    id: String,
    parent: Option<UiNodeIndex>,
    children: Vec<UiNodeIndex>,
    paint_order: u32,
    explicit_z_index: Option<i32>,
    effective_z_index: i32,
    visible: bool,
    effective_visible: bool,
    interactive: bool,
    modal: bool,
    focusable: bool,
    tab_index: Option<i32>,
    focus_neighbors: [Option<UiNodeIndex>; 4],
    style: UiStyleSpec,
    text: Option<UiTextSpec>,
    rect: UiRect,
    clip_rect: UiRect,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct UiTreeWireSnapshot {
    pub(crate) viewport: [f32; 2],
    pub(crate) nodes: Vec<UiNodeSnapshot>,
    pub(crate) root: Option<UiNodeIndex>,
    pub(crate) hit_order: Vec<UiNodeIndex>,
    pub(crate) dirty: bool,
    pub(crate) layout_resolve_count: u64,
}

impl UiNodeSnapshot {
    fn from_record(rec: &UiNodeRecord) -> Self {
        Self {
            index: rec.index,
            node_id_hash: rec.node_id_hash,
            id: rec.id.clone(),
            parent: rec.parent,
            children: rec.children.clone(),
            paint_order: rec.paint_order,
            explicit_z_index: rec.explicit_z_index,
            effective_z_index: rec.effective_z_index,
            visible: rec.visible,
            effective_visible: rec.effective_visible,
            interactive: rec.interactive,
            modal: rec.modal,
            focusable: rec.focusable,
            tab_index: rec.tab_index,
            focus_neighbors: rec.focus_neighbors,
            style: rec.style.clone(),
            text: rec.text.clone(),
            rect: rec.rect,
            clip_rect: rec.clip_rect,
        }
    }

    fn copy_from_record(&mut self, rec: &UiNodeRecord) {
        self.index = rec.index;
        self.node_id_hash = rec.node_id_hash;
        self.id.clone_from(&rec.id);
        self.parent = rec.parent;
        self.children.clone_from(&rec.children);
        self.paint_order = rec.paint_order;
        self.explicit_z_index = rec.explicit_z_index;
        self.effective_z_index = rec.effective_z_index;
        self.visible = rec.visible;
        self.effective_visible = rec.effective_visible;
        self.interactive = rec.interactive;
        self.modal = rec.modal;
        self.focusable = rec.focusable;
        self.tab_index = rec.tab_index;
        self.focus_neighbors = rec.focus_neighbors;
        self.style.clone_from(&rec.style);
        self.text.clone_from(&rec.text);
        self.rect = rec.rect;
        self.clip_rect = rec.clip_rect;
    }

    fn apply_to_record(&self, rec: &mut UiNodeRecord, taffy_node: taffy::NodeId) {
        rec.index = self.index;
        rec.node_id_hash = self.node_id_hash;
        rec.id.clone_from(&self.id);
        rec.parent = self.parent;
        rec.children.clone_from(&self.children);
        rec.paint_order = self.paint_order;
        rec.explicit_z_index = self.explicit_z_index;
        rec.effective_z_index = self.effective_z_index;
        rec.visible = self.visible;
        rec.effective_visible = self.effective_visible;
        rec.interactive = self.interactive;
        rec.modal = self.modal;
        rec.focusable = self.focusable;
        rec.tab_index = self.tab_index;
        rec.focus_neighbors = self.focus_neighbors;
        rec.style.clone_from(&self.style);
        rec.text.clone_from(&self.text);
        rec.rect = self.rect;
        rec.clip_rect = self.clip_rect;
        rec.taffy_node = taffy_node;
    }

    fn to_record(&self, taffy_node: taffy::NodeId) -> UiNodeRecord {
        UiNodeRecord {
            index: self.index,
            node_id_hash: self.node_id_hash,
            id: self.id.clone(),
            parent: self.parent,
            children: self.children.clone(),
            paint_order: self.paint_order,
            explicit_z_index: self.explicit_z_index,
            effective_z_index: self.effective_z_index,
            visible: self.visible,
            effective_visible: self.effective_visible,
            interactive: self.interactive,
            modal: self.modal,
            focusable: self.focusable,
            tab_index: self.tab_index,
            focus_neighbors: self.focus_neighbors,
            style: self.style.clone(),
            text: self.text.clone(),
            rect: self.rect,
            clip_rect: self.clip_rect,
            taffy_node,
        }
    }
}

/// Reusable, allocation-amortized rollback checkpoint for [`UiTree`].
#[derive(Clone, Debug)]
pub struct UiTreeSnapshot {
    viewport: [f32; 2],
    metrics: Arc<dyn TextMetricsProvider>,
    nodes: Vec<UiNodeSnapshot>,
    root: Option<UiNodeIndex>,
    hit_order: Vec<UiNodeIndex>,
    dirty: bool,
    layout_resolve_count: u64,
}

impl Default for UiTreeSnapshot {
    fn default() -> Self {
        Self::new()
    }
}

impl UiTreeSnapshot {
    /// Creates an empty [`UiTreeSnapshot`] ready to be populated via
    /// [`UiTree::capture_snapshot_into`].
    pub fn new() -> Self {
        Self {
            viewport: [DEFAULT_UI_VIEWPORT_WIDTH, DEFAULT_UI_VIEWPORT_HEIGHT],
            metrics: Arc::new(DeterministicMonospaceMetrics::default()),
            nodes: Vec::new(),
            root: None,
            hit_order: Vec::new(),
            dirty: false,
            layout_resolve_count: 0,
        }
    }

    /// Returns the captured logical viewport dimensions `[width, height]`.
    #[inline]
    pub const fn viewport(&self) -> [f32; 2] {
        self.viewport
    }

    /// Returns the number of captured UI nodes.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if no UI nodes are stored in this snapshot.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns whether the captured tree had pending dirty layout changes.
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns the captured monotonic layout resolution count.
    #[inline]
    pub const fn layout_resolve_count(&self) -> u64 {
        self.layout_resolve_count
    }
}

#[derive(Copy, Clone, Debug)]
struct PropagateStackFrame {
    idx: UiNodeIndex,
    origin_x: f32,
    origin_y: f32,
    parent_vis: bool,
    parent_z: i32,
    parent_clip: UiRect,
}

/// Deterministic headless UI layout tree backed by `taffy::TaffyTree` with rounding disabled.
///
/// All floating-point coordinates are canonicalized (`-0.0 -> +0.0`), all node lookup structures
/// are deterministic (`BTreeMap` + dense pre-order `Vec`), and rollback restores rebuild Taffy's
/// cache cleanly with zero leaked speculative future entries.
pub struct UiTree {
    taffy: taffy::TaffyTree<Option<UiNodeIndex>>,
    viewport: [f32; 2],
    metrics: Arc<dyn TextMetricsProvider>,
    nodes: Vec<UiNodeRecord>,
    id_to_index: BTreeMap<String, UiNodeIndex>,
    root: Option<UiNodeIndex>,
    hit_order: Vec<UiNodeIndex>,
    dirty: bool,
    layout_resolve_count: u64,
    scratch_taffy_ids: Vec<taffy::NodeId>,
    scratch_child_buf: Vec<taffy::NodeId>,
    scratch_propagate_stack: Vec<PropagateStackFrame>,
}

impl core::fmt::Debug for UiTree {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("UiTree")
            .field("viewport", &self.viewport)
            .field("metrics", &self.metrics)
            .field("node_count", &self.nodes.len())
            .field("root", &self.root)
            .field("dirty", &self.dirty)
            .field("layout_resolve_count", &self.layout_resolve_count)
            .finish()
    }
}

impl Default for UiTree {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl UiTree {
    /// Creates an empty [`UiTree`] with default viewport `[1280.0, 720.0]` and
    /// [`DeterministicMonospaceMetrics`].
    pub fn new_empty() -> Self {
        let mut taffy = taffy::TaffyTree::new();
        taffy.disable_rounding();
        Self {
            taffy,
            viewport: [DEFAULT_UI_VIEWPORT_WIDTH, DEFAULT_UI_VIEWPORT_HEIGHT],
            metrics: Arc::new(DeterministicMonospaceMetrics::default()),
            nodes: Vec::new(),
            id_to_index: BTreeMap::new(),
            root: None,
            hit_order: Vec::new(),
            dirty: false,
            layout_resolve_count: 0,
            scratch_taffy_ids: Vec::new(),
            scratch_child_buf: Vec::new(),
            scratch_propagate_stack: Vec::new(),
        }
    }

    /// Parses a JSON string and constructs a validated [`UiTree`] with default viewport
    /// `[1280.0, 720.0]` and [`DeterministicMonospaceMetrics`].
    ///
    /// The returned tree starts dirty (`layout_resolve_count == 0`); call [`Self::resolve_if_dirty`]
    /// to compute resolved bounding and clip rectangles.
    pub fn from_json_str(json: &str) -> SimResult<Self> {
        let doc = UiDocument::from_json_str(json)?;
        Self::from_document(&doc)
    }

    /// Constructs a validated [`UiTree`] from a [`UiDocument`] using default viewport
    /// `[1280.0, 720.0]` and [`DeterministicMonospaceMetrics`].
    pub fn from_document(doc: &UiDocument) -> SimResult<Self> {
        Self::from_document_with_metrics(
            doc,
            [DEFAULT_UI_VIEWPORT_WIDTH, DEFAULT_UI_VIEWPORT_HEIGHT],
            Arc::new(DeterministicMonospaceMetrics::default()),
        )
    }

    /// Constructs a validated [`UiTree`] from a [`UiDocument`], explicit logical `viewport`,
    /// and custom [`TextMetricsProvider`].
    pub fn from_document_with_metrics(
        doc: &UiDocument,
        viewport: [f32; 2],
        metrics: Arc<dyn TextMetricsProvider>,
    ) -> SimResult<Self> {
        let viewport = validate_viewport(viewport[0], viewport[1])?;
        doc.validate()?;

        // Flatten nodes in canonical document pre-order using an explicit stack.
        let mut raw_specs: Vec<(&UiNodeSpec, Option<UiNodeIndex>)> = Vec::new();
        let mut id_to_index = BTreeMap::new();
        let mut children_lists: Vec<Vec<UiNodeIndex>> = Vec::new();

        let mut stack: Vec<(&UiNodeSpec, Option<UiNodeIndex>)> = vec![(&doc.root, None)];
        while let Some((spec, parent_idx)) = stack.pop() {
            let idx = UiNodeIndex(raw_specs.len() as u32);
            raw_specs.push((spec, parent_idx));
            children_lists.push(Vec::with_capacity(spec.children.len()));
            if let Some(p) = parent_idx {
                children_lists[p.as_usize()].push(idx);
            }
            id_to_index.insert(spec.id.clone(), idx);

            for child in spec.children.iter().rev() {
                stack.push((child, Some(idx)));
            }
        }

        let node_count = raw_specs.len();
        let mut taffy = taffy::TaffyTree::with_capacity(node_count);
        taffy.disable_rounding();

        let mut nodes = Vec::with_capacity(node_count);
        for (i, (spec, parent)) in raw_specs.iter().enumerate() {
            let index = UiNodeIndex(i as u32);
            let mut style = spec.style.clone();
            style.canonicalize();
            let mut text = spec.text.clone();
            if let Some(t) = &mut text {
                t.canonicalize();
            }

            let taffy_style = effective_taffy_style(spec.visible, &style);
            let taffy_node = taffy
                .new_leaf_with_context(taffy_style, Some(index))
                .map_err(|_| SimError::InvalidUiStyle {
                    reason: "failed to allocate taffy UI node",
                })?;

            let resolve_neighbor =
                |opt: &Option<String>| -> SimResult<Option<UiNodeIndex>> {
                    match opt {
                        None => Ok(None),
                        Some(target_id) => id_to_index
                            .get(target_id)
                            .copied()
                            .map(Some)
                            .ok_or_else(|| SimError::UnknownUiNodeId {
                                id: target_id.clone(),
                            }),
                    }
                };

            let focus_neighbors = [
                resolve_neighbor(&spec.focus_neighbors.up)?,
                resolve_neighbor(&spec.focus_neighbors.down)?,
                resolve_neighbor(&spec.focus_neighbors.left)?,
                resolve_neighbor(&spec.focus_neighbors.right)?,
            ];

            let (parent_z, parent_vis) = match parent {
                None => (0, true),
                Some(p) => {
                    let p_rec: &UiNodeRecord = &nodes[p.as_usize()];
                    (p_rec.effective_z_index, p_rec.effective_visible)
                }
            };
            let effective_z_index = spec.z_index.unwrap_or(parent_z);
            let effective_visible = parent_vis && spec.visible && style.display != UiDisplay::None;

            nodes.push(UiNodeRecord {
                index,
                node_id_hash: hash_ui_node_id(&spec.id),
                id: spec.id.clone(),
                parent: *parent,
                children: core::mem::take(&mut children_lists[i]),
                paint_order: i as u32,
                explicit_z_index: spec.z_index,
                effective_z_index,
                visible: spec.visible,
                effective_visible,
                interactive: spec.interactive,
                modal: spec.modal,
                focusable: spec.focusable,
                tab_index: spec.tab_index,
                focus_neighbors,
                style,
                text,
                rect: UiRect::zero_with_z(effective_z_index),
                clip_rect: UiRect::zero_with_z(effective_z_index),
                taffy_node,
            });
        }

        // Wire Taffy parent -> children hierarchy in canonical pre-order.
        let mut child_buf = Vec::new();
        for node in &nodes {
            if !node.children.is_empty() {
                child_buf.clear();
                child_buf.extend(node.children.iter().map(|c| nodes[c.as_usize()].taffy_node));
                taffy
                    .set_children(node.taffy_node, &child_buf)
                    .map_err(|_| SimError::InvalidUiStyle {
                        reason: "failed to attach taffy children",
                    })?;
            }
        }

        let mut hit_order: Vec<UiNodeIndex> =
            (0..node_count).map(|i| UiNodeIndex(i as u32)).collect();
        sort_hit_order(&mut hit_order, &nodes);

        child_buf.clear();
        Ok(Self {
            taffy,
            viewport,
            metrics,
            nodes,
            id_to_index,
            root: Some(UiNodeIndex(0)),
            hit_order,
            dirty: true,
            layout_resolve_count: 0,
            scratch_taffy_ids: Vec::new(),
            scratch_child_buf: child_buf,
            scratch_propagate_stack: Vec::new(),
        })
    }

    /// Returns the logical viewport dimensions `[width, height]`.
    #[inline]
    pub const fn viewport(&self) -> [f32; 2] {
        self.viewport
    }

    /// Returns a reference to the active [`TextMetricsProvider`].
    #[inline]
    pub fn metrics(&self) -> &Arc<dyn TextMetricsProvider> {
        &self.metrics
    }

    /// Returns the root [`UiNodeIndex`], or `None` if the tree is empty.
    #[inline]
    pub const fn root(&self) -> Option<UiNodeIndex> {
        self.root
    }

    /// Returns the number of nodes in this tree.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if this tree contains zero nodes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns `true` if pending mutations require a layout pass on the next [`Self::resolve_if_dirty`].
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns the total number of layout passes executed by [`Self::resolve_if_dirty`].
    #[inline]
    pub const fn layout_resolve_count(&self) -> u64 {
        self.layout_resolve_count
    }

    /// Returns the dense slice of all [`UiNodeRecord`]s in canonical pre-order (`0..N`).
    #[inline]
    pub fn nodes(&self) -> &[UiNodeRecord] {
        &self.nodes
    }

    /// Returns a node record by dense [`UiNodeIndex`].
    #[inline]
    pub fn node(&self, index: UiNodeIndex) -> Option<&UiNodeRecord> {
        self.nodes.get(index.as_usize())
    }

    /// Looks up a node's [`UiNodeIndex`] by its string ID.
    #[inline]
    pub fn index_of(&self, id: &str) -> Option<UiNodeIndex> {
        self.id_to_index.get(id).copied()
    }

    /// Returns a node record by its string ID.
    #[inline]
    pub fn node_by_id(&self, id: &str) -> Option<&UiNodeRecord> {
        self.index_of(id).and_then(|idx| self.node(idx))
    }

    /// Returns the resolved bounding [`UiRect`] for `index`.
    #[inline]
    pub fn rect(&self, index: UiNodeIndex) -> Option<UiRect> {
        self.node(index).map(|n| n.rect)
    }

    /// Returns the resolved bounding [`UiRect`] for string ID `id`.
    #[inline]
    pub fn rect_by_id(&self, id: &str) -> Option<UiRect> {
        self.node_by_id(id).map(|n| n.rect)
    }

    /// Returns the resolved clipped hit-testable [`UiRect`] for `index`.
    #[inline]
    pub fn clip_rect(&self, index: UiNodeIndex) -> Option<UiRect> {
        self.node(index).map(|n| n.clip_rect)
    }

    /// Returns the resolved clipped hit-testable [`UiRect`] for string ID `id`.
    #[inline]
    pub fn clip_rect_by_id(&self, id: &str) -> Option<UiRect> {
        self.node_by_id(id).map(|n| n.clip_rect)
    }

    /// Returns node indices ordered front-to-back by `(Reverse(effective_z_index), Reverse(paint_order))`.
    #[inline]
    pub fn hit_order(&self) -> &[UiNodeIndex] {
        &self.hit_order
    }

    /// Returns `true` if `idx` exists, is effectively visible, and has both non-empty `rect` and
    /// non-empty `clip_rect`.
    #[inline]
    pub fn is_node_active(&self, idx: UiNodeIndex) -> bool {
        let Some(node) = self.nodes.get(idx.as_usize()) else {
            return false;
        };
        node.effective_visible && !node.rect.is_empty() && !node.clip_rect.is_empty()
    }

    /// Returns `true` if `candidate` equals `ancestor` or has `ancestor` in its parent chain.
    pub fn is_descendant_or_self(&self, candidate: UiNodeIndex, ancestor: UiNodeIndex) -> bool {
        if candidate.as_usize() >= self.nodes.len() || ancestor.as_usize() >= self.nodes.len() {
            return false;
        }
        let mut current = Some(candidate);
        while let Some(idx) = current {
            if idx == ancestor {
                return true;
            }
            current = self.nodes[idx.as_usize()].parent;
        }
        false
    }

    /// Returns the topmost active modal node (highest `(effective_z_index, paint_order)` among
    /// active nodes with `modal == true`).
    pub fn active_modal(&self) -> Option<UiNodeIndex> {
        self.hit_order
            .iter()
            .copied()
            .find(|&idx| self.nodes[idx.as_usize()].modal && self.is_node_active(idx))
    }

    /// Resolves Taffy layout, propagates ancestor visibility/z-index/clipping, and rebuilds
    /// `hit_order` if and only if [`Self::is_dirty`] is `true`.
    ///
    /// Returns `Ok(false)` with zero Taffy calls when clean, or `Ok(true)` after performing a
    /// layout pass and incrementing [`Self::layout_resolve_count`].
    pub fn resolve_if_dirty(&mut self) -> SimResult<bool> {
        if !self.dirty {
            return Ok(false);
        }

        if let Some(root_idx) = self.root {
            self.compute_taffy_layout(root_idx)?;
            self.propagate_resolved_tree(root_idx)?;
            sort_hit_order(&mut self.hit_order, &self.nodes);
        } else {
            self.hit_order.clear();
        }

        self.layout_resolve_count = self.layout_resolve_count.saturating_add(1);
        self.dirty = false;
        Ok(true)
    }

    fn compute_taffy_layout(&mut self, root_idx: UiNodeIndex) -> SimResult<()> {
        let root_taffy = self.nodes[root_idx.as_usize()].taffy_node;
        let nodes = &self.nodes;
        let metrics = &self.metrics;
        let available = taffy::Size {
            width: taffy::AvailableSpace::Definite(self.viewport[0]),
            height: taffy::AvailableSpace::Definite(self.viewport[1]),
        };

        self.taffy
            .compute_layout_with_measure(
                root_taffy,
                available,
                |known_dimensions, available_space, _node_id, node_context, _style| {
                    let Some(Some(idx)) = node_context.as_deref() else {
                        return taffy::Size::ZERO;
                    };
                    let Some(record) = nodes.get(idx.as_usize()) else {
                        return taffy::Size::ZERO;
                    };
                    let Some(text) = record.text.as_ref() else {
                        return taffy::Size::ZERO;
                    };
                    let avail_w = match available_space.width {
                        taffy::AvailableSpace::Definite(w) => Some(w.max(0.0)),
                        taffy::AvailableSpace::MinContent => Some(0.0),
                        taffy::AvailableSpace::MaxContent => None,
                    };
                    let measured = metrics.measure(
                        text,
                        avail_w,
                        known_dimensions.width,
                        known_dimensions.height,
                    );
                    taffy::Size {
                        width: canonicalize_zero_f32(measured[0]),
                        height: canonicalize_zero_f32(measured[1]),
                    }
                },
            )
            .map_err(|_| SimError::InvalidUiStyle {
                reason: "taffy layout computation failed",
            })
    }

    fn propagate_resolved_tree(&mut self, root_idx: UiNodeIndex) -> SimResult<()> {
        let viewport_clip = UiRect::new(0.0, 0.0, self.viewport[0], self.viewport[1], 0);
        self.scratch_propagate_stack.clear();
        self.scratch_propagate_stack.push(PropagateStackFrame {
            idx: root_idx,
            origin_x: 0.0,
            origin_y: 0.0,
            parent_vis: true,
            parent_z: 0,
            parent_clip: viewport_clip,
        });

        while let Some(PropagateStackFrame {
            idx,
            origin_x,
            origin_y,
            parent_vis,
            parent_z,
            parent_clip,
        }) = self.scratch_propagate_stack.pop()
        {
            let (taffy_node, explicit_z, local_vis, display, overflow_x, overflow_y) = {
                let n = &self.nodes[idx.as_usize()];
                (
                    n.taffy_node,
                    n.explicit_z_index,
                    n.visible,
                    n.style.display,
                    n.style.overflow_x,
                    n.style.overflow_y,
                )
            };

            let effective_z = explicit_z.unwrap_or(parent_z);
            let effective_vis = parent_vis && local_vis && display != UiDisplay::None;

            let (abs_x, abs_y, rect, clip_rect, child_clip) = if effective_vis {
                let layout =
                    self.taffy
                        .layout(taffy_node)
                        .map_err(|_| SimError::InvalidUiStyle {
                            reason: "missing taffy layout for node",
                        })?;
                let ax = canonicalize_zero_f32(origin_x + layout.location.x);
                let ay = canonicalize_zero_f32(origin_y + layout.location.y);
                let w = canonicalize_zero_f32(layout.size.width);
                let h = canonicalize_zero_f32(layout.size.height);
                let r = UiRect::new(ax, ay, w, h, effective_z);
                let c = r.intersect(&parent_clip);
                let next_clip = compute_child_clip(parent_clip, r, overflow_x, overflow_y);
                (ax, ay, r, c, next_clip)
            } else {
                let z = UiRect::zero_with_z(effective_z);
                (origin_x, origin_y, z, z, z)
            };

            let node = &mut self.nodes[idx.as_usize()];
            node.effective_z_index = effective_z;
            node.effective_visible = effective_vis;
            node.rect = rect;
            node.clip_rect = clip_rect;

            for &child in node.children.iter().rev() {
                self.scratch_propagate_stack.push(PropagateStackFrame {
                    idx: child,
                    origin_x: abs_x,
                    origin_y: abs_y,
                    parent_vis: effective_vis,
                    parent_z: effective_z,
                    parent_clip: child_clip,
                });
            }
        }
        Ok(())
    }

    fn resolve_id(&self, id: &str) -> SimResult<UiNodeIndex> {
        self.id_to_index
            .get(id)
            .copied()
            .ok_or_else(|| SimError::UnknownUiNodeId { id: id.to_owned() })
    }

    fn check_index(&self, index: UiNodeIndex) -> SimResult<usize> {
        let i = index.as_usize();
        if i < self.nodes.len() {
            Ok(i)
        } else {
            Err(SimError::UnknownUiNodeId {
                id: format!("index:{}", index.0),
            })
        }
    }

    /// Sets local visibility on node `id`, syncing `taffy::Display::None` when hidden.
    ///
    /// No-op if the value is unchanged.
    pub fn set_visible(&mut self, id: &str, visible: bool) -> SimResult<()> {
        let idx = self.resolve_id(id)?;
        self.set_visible_by_index(idx, visible)
    }

    /// Sets local visibility on node `index`, syncing `taffy::Display::None` when hidden.
    ///
    /// No-op if the value is unchanged.
    pub fn set_visible_by_index(&mut self, index: UiNodeIndex, visible: bool) -> SimResult<()> {
        let i = self.check_index(index)?;
        if self.nodes[i].visible == visible {
            return Ok(());
        }
        self.nodes[i].visible = visible;
        let taffy_node = self.nodes[i].taffy_node;
        let taffy_style = effective_taffy_style(visible, &self.nodes[i].style);
        self.taffy
            .set_style(taffy_node, taffy_style)
            .map_err(|_| SimError::InvalidUiStyle {
                reason: "failed to update taffy visibility style",
            })?;
        self.dirty = true;
        Ok(())
    }

    /// Sets whether node `id` participates in pointer hit-testing.
    ///
    /// No-op if unchanged; does not dirty layout geometry.
    pub fn set_interactive(&mut self, id: &str, interactive: bool) -> SimResult<()> {
        let idx = self.resolve_id(id)?;
        self.set_interactive_by_index(idx, interactive)
    }

    /// Sets whether node `index` participates in pointer hit-testing.
    ///
    /// No-op if unchanged; does not dirty layout geometry.
    pub fn set_interactive_by_index(
        &mut self,
        index: UiNodeIndex,
        interactive: bool,
    ) -> SimResult<()> {
        let i = self.check_index(index)?;
        self.nodes[i].interactive = interactive;
        Ok(())
    }

    /// Sets whether node `id` acts as a modal input barrier when active.
    ///
    /// No-op if unchanged; does not dirty layout geometry.
    pub fn set_modal(&mut self, id: &str, modal: bool) -> SimResult<()> {
        let idx = self.resolve_id(id)?;
        self.set_modal_by_index(idx, modal)
    }

    /// Sets whether node `index` acts as a modal input barrier when active.
    ///
    /// No-op if unchanged; does not dirty layout geometry.
    pub fn set_modal_by_index(&mut self, index: UiNodeIndex, modal: bool) -> SimResult<()> {
        let i = self.check_index(index)?;
        self.nodes[i].modal = modal;
        Ok(())
    }

    /// Sets explicit `z_index` override on node `id` (`None` inherits parent's `effective_z_index`).
    ///
    /// No-op if unchanged.
    pub fn set_z_index(&mut self, id: &str, z_index: Option<i32>) -> SimResult<()> {
        let idx = self.resolve_id(id)?;
        self.set_z_index_by_index(idx, z_index)
    }

    /// Sets explicit `z_index` override on node `index`.
    ///
    /// No-op if unchanged.
    pub fn set_z_index_by_index(
        &mut self,
        index: UiNodeIndex,
        z_index: Option<i32>,
    ) -> SimResult<()> {
        let i = self.check_index(index)?;
        if self.nodes[i].explicit_z_index == z_index {
            return Ok(());
        }
        self.nodes[i].explicit_z_index = z_index;
        self.dirty = true;
        Ok(())
    }

    /// Replaces the text specification on node `id`, invalidating Taffy's layout cache on change.
    ///
    /// No-op if bit-for-bit identical.
    pub fn set_text(&mut self, id: &str, text: Option<UiTextSpec>) -> SimResult<()> {
        let idx = self.resolve_id(id)?;
        self.set_text_by_index(idx, text)
    }

    /// Replaces the text specification on node `index`, invalidating Taffy's layout cache on change.
    ///
    /// No-op if bit-for-bit identical.
    pub fn set_text_by_index(
        &mut self,
        index: UiNodeIndex,
        mut text: Option<UiTextSpec>,
    ) -> SimResult<()> {
        let i = self.check_index(index)?;
        if let Some(t) = &mut text {
            t.validate()?;
            t.canonicalize();
        }
        let unchanged = match (&self.nodes[i].text, &text) {
            (None, None) => true,
            (Some(a), Some(b)) => a.eq_bitwise(b),
            _ => false,
        };
        if unchanged {
            return Ok(());
        }
        self.nodes[i].text = text;
        let taffy_node = self.nodes[i].taffy_node;
        self.taffy
            .mark_dirty(taffy_node)
            .map_err(|_| SimError::InvalidUiStyle {
                reason: "failed to mark taffy node dirty after text mutation",
            })?;
        self.dirty = true;
        Ok(())
    }

    /// Updates `font_size` on node `id`'s text specification, invalidating Taffy's layout cache.
    ///
    /// Returns [`SimError::InvalidUiStyle`] if `font_size` is negative/non-finite or the node has
    /// no text specification. No-op if bit-for-bit identical.
    pub fn set_font_size(&mut self, id: &str, font_size: f32) -> SimResult<()> {
        let idx = self.resolve_id(id)?;
        self.set_font_size_by_index(idx, font_size)
    }

    /// Updates `font_size` on node `index`'s text specification, invalidating Taffy's layout cache.
    pub fn set_font_size_by_index(&mut self, index: UiNodeIndex, font_size: f32) -> SimResult<()> {
        let i = self.check_index(index)?;
        if !font_size.is_finite() || font_size < 0.0 {
            return Err(SimError::InvalidUiStyle {
                reason: "text font_size must be finite and non-negative",
            });
        }
        let canonical = canonicalize_zero_f32(font_size);
        let Some(text) = &mut self.nodes[i].text else {
            return Err(SimError::InvalidUiStyle {
                reason: "cannot set font_size on node without text specification",
            });
        };
        if text.font_size.to_bits() == canonical.to_bits() {
            return Ok(());
        }
        text.font_size = canonical;
        let taffy_node = self.nodes[i].taffy_node;
        self.taffy
            .mark_dirty(taffy_node)
            .map_err(|_| SimError::InvalidUiStyle {
                reason: "failed to mark taffy node dirty after font_size mutation",
            })?;
        self.dirty = true;
        Ok(())
    }

    /// Replaces the layout style on node `id`, syncing Taffy style and marking dirty on change.
    ///
    /// No-op if bit-for-bit identical.
    pub fn set_style(&mut self, id: &str, style: UiStyleSpec) -> SimResult<()> {
        let idx = self.resolve_id(id)?;
        self.set_style_by_index(idx, style)
    }

    /// Replaces the layout style on node `index`, syncing Taffy style and marking dirty on change.
    ///
    /// No-op if bit-for-bit identical.
    pub fn set_style_by_index(
        &mut self,
        index: UiNodeIndex,
        mut style: UiStyleSpec,
    ) -> SimResult<()> {
        let i = self.check_index(index)?;
        style.validate()?;
        style.canonicalize();
        if self.nodes[i].style.eq_bitwise(&style) {
            return Ok(());
        }
        let visible = self.nodes[i].visible;
        let taffy_node = self.nodes[i].taffy_node;
        let taffy_style = effective_taffy_style(visible, &style);
        self.nodes[i].style = style;
        self.taffy
            .set_style(taffy_node, taffy_style)
            .map_err(|_| SimError::InvalidUiStyle {
                reason: "failed to update taffy style",
            })?;
        self.dirty = true;
        Ok(())
    }

    /// Updates the logical viewport dimensions `[width, height]`, rejecting non-finite or
    /// negative values. No-op if bit-for-bit identical.
    pub fn set_viewport(&mut self, width: f32, height: f32) -> SimResult<()> {
        let next = validate_viewport(width, height)?;
        if self.viewport[0].to_bits() == next[0].to_bits()
            && self.viewport[1].to_bits() == next[1].to_bits()
        {
            return Ok(());
        }
        self.viewport = next;
        self.dirty = true;
        Ok(())
    }

    /// Replaces the pluggable [`TextMetricsProvider`], invalidating Taffy's cache for every node
    /// carrying text content so stale leaf measurements are never reused.
    pub fn set_text_metrics_provider(&mut self, metrics: Arc<dyn TextMetricsProvider>) {
        if Arc::ptr_eq(&self.metrics, &metrics) {
            return;
        }
        self.metrics = metrics;
        let mut had_text = false;
        for node in &self.nodes {
            if node.text.is_some() {
                had_text = true;
                let _ = self.taffy.mark_dirty(node.taffy_node);
            }
        }
        if had_text {
            self.dirty = true;
        }
    }

    /// Captures a bit-exact rollback snapshot into `dst`, reusing existing `Vec` / `String`
    /// capacities via `.clone_from(...)`.
    pub fn capture_snapshot_into(&self, dst: &mut UiTreeSnapshot) {
        dst.viewport = self.viewport;
        dst.metrics = Arc::clone(&self.metrics);
        dst.root = self.root;
        dst.dirty = self.dirty;
        dst.layout_resolve_count = self.layout_resolve_count;
        dst.hit_order.clone_from(&self.hit_order);

        let common = dst.nodes.len().min(self.nodes.len());
        for i in 0..common {
            dst.nodes[i].copy_from_record(&self.nodes[i]);
        }
        if dst.nodes.len() > self.nodes.len() {
            dst.nodes.truncate(self.nodes.len());
        } else {
            for rec in &self.nodes[common..] {
                dst.nodes.push(UiNodeSnapshot::from_record(rec));
            }
        }
    }

    /// Restores this tree in-place from `src` and deterministically rebuilds the backing
    /// `TaffyTree` (with `disable_rounding()`).
    ///
    /// When `!src.dirty`, Taffy's layout cache is freshly recomputed for the restored state
    /// without incrementing [`Self::layout_resolve_count`] so zero speculative future cache
    /// entries can leak across a rollback boundary.
    pub fn restore_snapshot(&mut self, src: &UiTreeSnapshot) -> SimResult<()> {
        let viewport = validate_viewport(src.viewport[0], src.viewport[1])?;
        let n = src.nodes.len();

        self.taffy.clear();
        self.taffy.disable_rounding();

        self.scratch_taffy_ids.clear();
        self.scratch_taffy_ids.reserve(n);
        for snap in &src.nodes {
            let taffy_style = effective_taffy_style(snap.visible, &snap.style);
            let tid = self
                .taffy
                .new_leaf_with_context(taffy_style, Some(snap.index))
                .map_err(|_| SimError::InvalidUiStyle {
                    reason: "failed to rebuild taffy node during snapshot restore",
                })?;
            self.scratch_taffy_ids.push(tid);
        }

        for (i, snap) in src.nodes.iter().enumerate() {
            if !snap.children.is_empty() {
                self.scratch_child_buf.clear();
                self.scratch_child_buf.extend(
                    snap.children
                        .iter()
                        .map(|c| self.scratch_taffy_ids[c.as_usize()]),
                );
                self.taffy
                    .set_children(self.scratch_taffy_ids[i], &self.scratch_child_buf)
                    .map_err(|_| SimError::InvalidUiStyle {
                        reason: "failed to wire taffy children during snapshot restore",
                    })?;
            }
        }

        // Check whether id_to_index needs rebuilding (skipped when node IDs match 1:1).
        let ids_unchanged = self.nodes.len() == n
            && self
                .nodes
                .iter()
                .zip(src.nodes.iter())
                .all(|(cur, snap)| cur.id == snap.id && cur.index == snap.index);

        let common = self.nodes.len().min(n);
        for i in 0..common {
            src.nodes[i].apply_to_record(&mut self.nodes[i], self.scratch_taffy_ids[i]);
        }
        if self.nodes.len() > n {
            self.nodes.truncate(n);
        } else {
            for i in common..n {
                self.nodes
                    .push(src.nodes[i].to_record(self.scratch_taffy_ids[i]));
            }
        }

        if !ids_unchanged {
            self.id_to_index.clear();
            for rec in &self.nodes {
                self.id_to_index.insert(rec.id.clone(), rec.index);
            }
        }

        self.viewport = viewport;
        self.metrics = Arc::clone(&src.metrics);
        self.root = src.root;
        self.hit_order.clone_from(&src.hit_order);
        self.dirty = src.dirty;
        self.layout_resolve_count = src.layout_resolve_count;

        if !src.dirty {
            if let Some(root_idx) = self.root {
                self.compute_taffy_layout(root_idx)?;
                self.propagate_resolved_tree(root_idx)?;
                sort_hit_order(&mut self.hit_order, &self.nodes);
            }
        }

        Ok(())
    }

    /// Builds a wire-serializable [`UiTreeWireSnapshot`] containing strictly deterministic
    /// simulation-owned UI state (excluding the host [`TextMetricsProvider`]).
    pub(crate) fn to_wire_snapshot(&self) -> UiTreeWireSnapshot {
        UiTreeWireSnapshot {
            viewport: self.viewport,
            nodes: self.nodes.iter().map(UiNodeSnapshot::from_record).collect(),
            root: self.root,
            hit_order: self.hit_order.clone(),
            dirty: self.dirty,
            layout_resolve_count: self.layout_resolve_count,
        }
    }

    /// Validates a deserialized [`UiTreeWireSnapshot`] and materializes a fresh [`UiTree`] using
    /// the receiver's preserved `metrics` provider without mutating any existing tree.
    pub(crate) fn from_wire_snapshot(
        wire: &UiTreeWireSnapshot,
        metrics: Arc<dyn TextMetricsProvider>,
    ) -> SimResult<Self> {
        let viewport = validate_viewport(wire.viewport[0], wire.viewport[1])?;
        let n = wire.nodes.len();

        if n == 0 {
            if wire.root.is_some() || !wire.hit_order.is_empty() {
                return Err(SimError::Serialization {
                    reason: "empty resync UiTree has non-empty root or hit_order",
                });
            }
            let mut taffy = taffy::TaffyTree::new();
            taffy.disable_rounding();
            return Ok(Self {
                taffy,
                viewport,
                metrics,
                nodes: Vec::new(),
                id_to_index: BTreeMap::new(),
                root: None,
                hit_order: Vec::new(),
                dirty: wire.dirty,
                layout_resolve_count: wire.layout_resolve_count,
                scratch_taffy_ids: Vec::new(),
                scratch_child_buf: Vec::new(),
                scratch_propagate_stack: Vec::new(),
            });
        }

        let Some(root_idx) = wire.root else {
            return Err(SimError::Serialization {
                reason: "non-empty resync UiTree is missing root node index",
            });
        };
        if root_idx.as_usize() >= n {
            return Err(SimError::Serialization {
                reason: "resync UiTree root node index out of bounds",
            });
        }
        if wire.hit_order.len() != n {
            return Err(SimError::Serialization {
                reason: "resync UiTree hit_order length mismatch",
            });
        }

        let mut seen_ids = BTreeSet::new();
        for (i, node) in wire.nodes.iter().enumerate() {
            if node.index.as_usize() != i {
                return Err(SimError::Serialization {
                    reason: "resync UiTree node index is not dense pre-order",
                });
            }
            if node.id.is_empty() || !seen_ids.insert(node.id.as_str()) {
                return Err(SimError::Serialization {
                    reason: "resync UiTree contains empty or duplicate node id",
                });
            }
            if node.node_id_hash != hash_ui_node_id(&node.id) {
                return Err(SimError::Serialization {
                    reason: "resync UiTree node_id_hash mismatch",
                });
            }
            if let Some(p) = node.parent {
                if p.as_usize() >= n || p == node.index {
                    return Err(SimError::Serialization {
                        reason: "resync UiTree parent index out of bounds or self-referential",
                    });
                }
            } else if node.index != root_idx {
                return Err(SimError::Serialization {
                    reason: "resync UiTree non-root node missing parent",
                });
            }
            for &child in &node.children {
                if child.as_usize() >= n || wire.nodes[child.as_usize()].parent != Some(node.index)
                {
                    return Err(SimError::Serialization {
                        reason: "resync UiTree child index invalid or inconsistent with parent",
                    });
                }
            }
            for neighbor in node.focus_neighbors.into_iter().flatten() {
                if neighbor.as_usize() >= n {
                    return Err(SimError::Serialization {
                        reason: "resync UiTree focus neighbor index out of bounds",
                    });
                }
            }
            node.style.validate()?;
            if let Some(text) = &node.text {
                text.validate()?;
            }
            for f in [
                node.rect.x,
                node.rect.y,
                node.rect.w,
                node.rect.h,
                node.clip_rect.x,
                node.clip_rect.y,
                node.clip_rect.w,
                node.clip_rect.h,
            ] {
                if !f.is_finite() {
                    return Err(SimError::Serialization {
                        reason: "resync UiTree contains non-finite rect coordinate",
                    });
                }
            }
        }

        // Verify hit_order is a bijection over 0..n.
        let mut seen_hit = vec![false; n];
        for &idx in &wire.hit_order {
            let pos = idx.as_usize();
            if pos >= n || seen_hit[pos] {
                return Err(SimError::Serialization {
                    reason: "resync UiTree hit_order is not a valid permutation",
                });
            }
            seen_hit[pos] = true;
        }

        // Verify tree is acyclic, connected from root, and within MAX_UI_DEPTH.
        let mut visited = vec![false; n];
        let mut stack: Vec<(UiNodeIndex, usize)> = vec![(root_idx, 0)];
        let mut visited_count = 0usize;
        while let Some((idx, depth)) = stack.pop() {
            if depth > MAX_UI_DEPTH {
                return Err(SimError::UiDepthExceeded {
                    max_depth: MAX_UI_DEPTH,
                });
            }
            let pos = idx.as_usize();
            if visited[pos] {
                return Err(SimError::Serialization {
                    reason: "resync UiTree contains cycle or shared child",
                });
            }
            visited[pos] = true;
            visited_count += 1;
            for &child in &wire.nodes[pos].children {
                stack.push((child, depth + 1));
            }
        }
        if visited_count != n {
            return Err(SimError::Serialization {
                reason: "resync UiTree contains disconnected nodes",
            });
        }

        let mut taffy = taffy::TaffyTree::with_capacity(n);
        taffy.disable_rounding();
        let mut taffy_ids = Vec::with_capacity(n);
        let mut nodes = Vec::with_capacity(n);
        let mut id_to_index = BTreeMap::new();

        for snap in &wire.nodes {
            let mut style = snap.style.clone();
            style.canonicalize();
            let mut text = snap.text.clone();
            if let Some(t) = &mut text {
                t.canonicalize();
            }
            let taffy_style = effective_taffy_style(snap.visible, &style);
            let tid = taffy
                .new_leaf_with_context(taffy_style, Some(snap.index))
                .map_err(|_| SimError::InvalidUiStyle {
                    reason: "failed to rebuild taffy node during wire restore",
                })?;
            taffy_ids.push(tid);
            id_to_index.insert(snap.id.clone(), snap.index);
            let mut rec = snap.to_record(tid);
            rec.style = style;
            rec.text = text;
            rec.rect.canonicalize();
            rec.clip_rect.canonicalize();
            nodes.push(rec);
        }

        let mut child_buf = Vec::new();
        for (i, node) in nodes.iter().enumerate() {
            if !node.children.is_empty() {
                child_buf.clear();
                child_buf.extend(node.children.iter().map(|c| taffy_ids[c.as_usize()]));
                taffy.set_children(taffy_ids[i], &child_buf).map_err(|_| {
                    SimError::InvalidUiStyle {
                        reason: "failed to wire taffy children during wire restore",
                    }
                })?;
            }
        }
        child_buf.clear();

        let mut tree = Self {
            taffy,
            viewport,
            metrics,
            nodes,
            id_to_index,
            root: Some(root_idx),
            hit_order: wire.hit_order.clone(),
            dirty: wire.dirty,
            layout_resolve_count: wire.layout_resolve_count,
            scratch_taffy_ids: Vec::new(),
            scratch_child_buf: child_buf,
            scratch_propagate_stack: Vec::new(),
        };

        if !tree.dirty {
            tree.compute_taffy_layout(root_idx)?;
            tree.propagate_resolved_tree(root_idx)?;
            sort_hit_order(&mut tree.hit_order, &tree.nodes);
        }

        Ok(tree)
    }

    /// Feeds canonical deterministic UI tree state into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_bytes(b"tethys.sim.ui_tree.v1");
        hasher.update_f32_canonical(self.viewport[0]);
        hasher.update_f32_canonical(self.viewport[1]);
        self.metrics.metrics_hash(hasher);
        hasher.update_bool(self.dirty);
        hasher.update_u64(self.layout_resolve_count);
        match self.root {
            None => hasher.update_bool(false),
            Some(r) => {
                hasher.update_bool(true);
                hasher.update_u32(r.0);
            }
        }
        hasher.update_u64(self.nodes.len() as u64);
        for node in &self.nodes {
            hasher.update_u32(node.index.0);
            hasher.update_u64(node.node_id_hash);
            hasher.update_bool(node.visible);
            hasher.update_bool(node.effective_visible);
            hasher.update_bool(node.interactive);
            hasher.update_bool(node.modal);
            hasher.update_bool(node.focusable);
            match node.explicit_z_index {
                None => hasher.update_bool(false),
                Some(z) => {
                    hasher.update_bool(true);
                    hasher.update_i32(z);
                }
            }
            hasher.update_i32(node.effective_z_index);
            hasher.update_u32(node.paint_order);
            match node.tab_index {
                None => hasher.update_bool(false),
                Some(t) => {
                    hasher.update_bool(true);
                    hasher.update_i32(t);
                }
            }
            for dir in [
                FocusDirection::Up,
                FocusDirection::Down,
                FocusDirection::Left,
                FocusDirection::Right,
            ] {
                match node.focus_neighbors[dir.as_index()] {
                    None => hasher.update_bool(false),
                    Some(n) => {
                        hasher.update_bool(true);
                        hasher.update_u32(n.0);
                    }
                }
            }
            node.rect.hash_state(hasher);
            node.clip_rect.hash_state(hasher);
            match &node.text {
                None => hasher.update_bool(false),
                Some(t) => {
                    hasher.update_bool(true);
                    t.hash_state(hasher);
                }
            }
            node.style.hash_state(hasher);
        }
    }

    /// Feeds platform-independent, deterministic cross-peer UI tree state into `hasher`.
    ///
    /// Excludes host-specific [`TextMetricsProvider::metrics_hash`] and host-metrics-dependent
    /// resolved layout rectangles (`rect`, `clip_rect`) so peers using distinct text metrics
    /// (for example native vs `wasm32`) produce bit-identical cross-peer state digests.
    pub fn hash_net_state(&self, hasher: &mut StateHasher) {
        hasher.update_bytes(b"tethys.sim.ui_tree_net.v1");
        hasher.update_f32_canonical(self.viewport[0]);
        hasher.update_f32_canonical(self.viewport[1]);
        hasher.update_bool(self.dirty);
        hasher.update_u64(self.layout_resolve_count);
        match self.root {
            None => hasher.update_bool(false),
            Some(r) => {
                hasher.update_bool(true);
                hasher.update_u32(r.0);
            }
        }
        hasher.update_u64(self.nodes.len() as u64);
        for node in &self.nodes {
            hasher.update_u32(node.index.0);
            hasher.update_u64(node.node_id_hash);
            match node.parent {
                None => hasher.update_bool(false),
                Some(p) => {
                    hasher.update_bool(true);
                    hasher.update_u32(p.0);
                }
            }
            hasher.update_u64(node.children.len() as u64);
            for &c in &node.children {
                hasher.update_u32(c.0);
            }
            hasher.update_bool(node.visible);
            hasher.update_bool(node.effective_visible);
            hasher.update_bool(node.interactive);
            hasher.update_bool(node.modal);
            hasher.update_bool(node.focusable);
            match node.explicit_z_index {
                None => hasher.update_bool(false),
                Some(z) => {
                    hasher.update_bool(true);
                    hasher.update_i32(z);
                }
            }
            hasher.update_i32(node.effective_z_index);
            hasher.update_u32(node.paint_order);
            match node.tab_index {
                None => hasher.update_bool(false),
                Some(t) => {
                    hasher.update_bool(true);
                    hasher.update_i32(t);
                }
            }
            for dir in [
                FocusDirection::Up,
                FocusDirection::Down,
                FocusDirection::Left,
                FocusDirection::Right,
            ] {
                match node.focus_neighbors[dir.as_index()] {
                    None => hasher.update_bool(false),
                    Some(n) => {
                        hasher.update_bool(true);
                        hasher.update_u32(n.0);
                    }
                }
            }
            match &node.text {
                None => hasher.update_bool(false),
                Some(t) => {
                    hasher.update_bool(true);
                    t.hash_state(hasher);
                }
            }
            node.style.hash_state(hasher);
        }
    }

    /// Computes a standalone 256-bit deterministic [`StateHash`] for this [`UiTree`].
    pub fn state_hash(&self) -> StateHash {
        let mut hasher = StateHasher::new();
        self.hash_state(&mut hasher);
        hasher.finish()
    }
}

fn validate_viewport(width: f32, height: f32) -> SimResult<[f32; 2]> {
    if !width.is_finite() || !height.is_finite() || width < 0.0 || height < 0.0 {
        return Err(SimError::InvalidUiStyle {
            reason: "viewport dimensions must be finite and non-negative",
        });
    }
    Ok([canonicalize_zero_f32(width), canonicalize_zero_f32(height)])
}

fn effective_taffy_style(visible: bool, style: &UiStyleSpec) -> taffy::Style {
    let mut taffy_style = style.to_taffy_style();
    if !visible {
        taffy_style.display = taffy::Display::None;
    }
    taffy_style
}

fn sort_hit_order(hit_order: &mut [UiNodeIndex], nodes: &[UiNodeRecord]) {
    hit_order.sort_by_key(|&idx| {
        let n = &nodes[idx.as_usize()];
        (Reverse(n.effective_z_index), Reverse(n.paint_order))
    });
}

fn compute_child_clip(
    parent_clip: UiRect,
    node_rect: UiRect,
    overflow_x: UiOverflow,
    overflow_y: UiOverflow,
) -> UiRect {
    let clips_x = overflow_x.clips();
    let clips_y = overflow_y.clips();
    if !clips_x && !clips_y {
        return parent_clip;
    }
    if clips_x && clips_y {
        return parent_clip.intersect(&node_rect);
    }
    if parent_clip.is_empty() {
        return UiRect::new(parent_clip.x, parent_clip.y, 0.0, 0.0, parent_clip.z_index);
    }

    let (x0, w) = if clips_x {
        if node_rect.w <= 0.0 {
            return UiRect::new(
                parent_clip.x.max(node_rect.x),
                parent_clip.y,
                0.0,
                0.0,
                parent_clip.z_index,
            );
        }
        let left = parent_clip.x.max(node_rect.x);
        let right = (parent_clip.x + parent_clip.w).min(node_rect.x + node_rect.w);
        (left, (right - left).max(0.0))
    } else {
        (parent_clip.x, parent_clip.w)
    };

    let (y0, h) = if clips_y {
        if node_rect.h <= 0.0 {
            return UiRect::new(
                x0,
                parent_clip.y.max(node_rect.y),
                0.0,
                0.0,
                parent_clip.z_index,
            );
        }
        let top = parent_clip.y.max(node_rect.y);
        let bottom = (parent_clip.y + parent_clip.h).min(node_rect.y + node_rect.h);
        (top, (bottom - top).max(0.0))
    } else {
        (parent_clip.y, parent_clip.h)
    };

    if w <= 0.0 || h <= 0.0 {
        UiRect::new(x0, y0, 0.0, 0.0, parent_clip.z_index)
    } else {
        UiRect::new(x0, y0, w, h, parent_clip.z_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::schema::{
        UiDimension, UiEdges, UiFlexDirection, UiGridLine, UiGridPlacement, UiGridTrack,
        UiGridTrackSize, UiLengthPercent, UiLengthPercentAuto, UiPosition, UiSize,
    };

    const _: () = {
        const fn assert_send<T: Send>() {}
        assert_send::<UiTree>();
        assert_send::<UiTreeSnapshot>();
        assert_send::<UiNodeRecord>();
    };

    fn assert_rect_no_neg_zero(r: UiRect) {
        for v in [r.x, r.y, r.w, r.h] {
            if v == 0.0 {
                assert_eq!(v.to_bits(), 0.0_f32.to_bits(), "UiRect contained -0.0");
            }
        }
    }

    #[test]
    fn flexbox_and_grid_layout_resolve_deterministically_without_rounding() {
        let mut root = UiNodeSpec::new("root");
        root.style.display = UiDisplay::Grid;
        root.style.width = UiDimension::Px(100.0);
        root.style.height = UiDimension::Px(60.0);
        root.style.grid_template_columns = vec![
            UiGridTrack::Single(UiGridTrackSize::Fr(1.0)),
            UiGridTrack::Single(UiGridTrackSize::Fr(1.0)),
            UiGridTrack::Single(UiGridTrackSize::Fr(1.0)),
        ];
        root.style.grid_template_rows = vec![UiGridTrack::Single(UiGridTrackSize::Px(60.0))];

        for name in ["c0", "c1", "c2"] {
            let mut cell = UiNodeSpec::new(name);
            cell.style.height = UiDimension::Percent(1.0);
            root.children.push(cell);
        }

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        assert!(tree.is_dirty());
        assert_eq!(tree.layout_resolve_count(), 0);

        assert!(tree.resolve_if_dirty().unwrap());
        assert!(!tree.is_dirty());
        assert_eq!(tree.layout_resolve_count(), 1);

        // Incremental skip: calling resolve_if_dirty when clean does nothing.
        assert!(!tree.resolve_if_dirty().unwrap());
        assert_eq!(tree.layout_resolve_count(), 1);

        // Unrounded fractional 100 / 3 = 33.333332 (must NOT be rounded to 33.0 / 34.0).
        let r0 = tree.rect_by_id("c0").unwrap();
        let r1 = tree.rect_by_id("c1").unwrap();
        let r2 = tree.rect_by_id("c2").unwrap();
        assert!((r0.w - (100.0 / 3.0)).abs() < 1e-4);
        assert!((r0.w - 33.0).abs() > 0.2, "taffy rounding must be disabled");
        assert!((r1.x - r0.w).abs() < 1e-4);
        assert!((r2.x - (r0.w + r1.w)).abs() < 1e-4);
        assert_rect_no_neg_zero(r0);
        assert_rect_no_neg_zero(r1);
        assert_rect_no_neg_zero(r2);
    }

    #[test]
    fn grid_explicit_placement_and_flexbox_column_gap_work() {
        let mut root = UiNodeSpec::new("root");
        root.style.display = UiDisplay::Flex;
        root.style.flex_direction = UiFlexDirection::Column;
        root.style.width = UiDimension::Px(400.0);
        root.style.height = UiDimension::Px(300.0);
        root.style.padding = UiEdges::all(UiLengthPercent::Px(10.0));
        root.style.gap = UiSize::new(UiLengthPercent::Px(0.0), UiLengthPercent::Px(20.0));

        let mut header = UiNodeSpec::new("header");
        header.style.height = UiDimension::Px(50.0);

        let mut grid = UiNodeSpec::new("grid");
        grid.style.display = UiDisplay::Grid;
        grid.style.flex_grow = 1.0;
        grid.style.grid_template_columns = vec![
            UiGridTrack::Single(UiGridTrackSize::Px(100.0)),
            UiGridTrack::Single(UiGridTrackSize::Fr(1.0)),
        ];
        grid.style.grid_template_rows = vec![
            UiGridTrack::Single(UiGridTrackSize::Px(40.0)),
            UiGridTrack::Single(UiGridTrackSize::Fr(1.0)),
        ];

        let mut span_item = UiNodeSpec::new("span");
        span_item.style.grid_column =
            UiGridLine::new(UiGridPlacement::Line(1), UiGridPlacement::Span(2));
        span_item.style.grid_row = UiGridLine::new(UiGridPlacement::Line(1), UiGridPlacement::Auto);
        grid.children.push(span_item);

        root.children.push(header);
        root.children.push(grid);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        tree.resolve_if_dirty().unwrap();

        let hr = tree.rect_by_id("header").unwrap();
        assert_eq!(hr, UiRect::new(10.0, 10.0, 380.0, 50.0, 0));

        let gr = tree.rect_by_id("grid").unwrap();
        assert_eq!(gr, UiRect::new(10.0, 80.0, 380.0, 210.0, 0));

        let sr = tree.rect_by_id("span").unwrap();
        assert_eq!(sr, UiRect::new(10.0, 80.0, 380.0, 40.0, 0));
    }

    #[test]
    fn visibility_propagates_to_descendants_and_collapses_layout_space() {
        let mut root = UiNodeSpec::new("root");
        root.style.display = UiDisplay::Flex;
        root.style.flex_direction = UiFlexDirection::Row;
        root.style.width = UiDimension::Px(300.0);
        root.style.height = UiDimension::Px(100.0);

        let mut panel = UiNodeSpec::new("panel");
        panel.style.width = UiDimension::Px(100.0);
        panel.style.height = UiDimension::Px(100.0);
        let mut child = UiNodeSpec::new("panel_child");
        child.style.width = UiDimension::Px(50.0);
        child.style.height = UiDimension::Px(50.0);
        panel.children.push(child);

        let mut sibling = UiNodeSpec::new("sibling");
        sibling.style.width = UiDimension::Px(100.0);
        sibling.style.height = UiDimension::Px(100.0);

        root.children.push(panel);
        root.children.push(sibling);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        tree.resolve_if_dirty().unwrap();

        assert_eq!(tree.rect_by_id("sibling").unwrap().x, 100.0);
        assert!(tree.is_node_active(tree.index_of("panel_child").unwrap()));

        // Hiding panel collapses its layout space so sibling shifts to x=0 and child becomes inactive.
        tree.set_visible("panel", false).unwrap();
        assert!(tree.resolve_if_dirty().unwrap());
        assert_eq!(tree.rect_by_id("sibling").unwrap().x, 0.0);
        assert!(!tree.node_by_id("panel").unwrap().effective_visible);
        assert!(!tree.node_by_id("panel_child").unwrap().effective_visible);
        assert_eq!(tree.rect_by_id("panel_child").unwrap(), UiRect::ZERO);
        assert_eq!(tree.clip_rect_by_id("panel_child").unwrap(), UiRect::ZERO);
        assert!(!tree.is_node_active(tree.index_of("panel_child").unwrap()));

        // No-op mutation does not dirty tree.
        tree.set_visible("panel", false).unwrap();
        assert!(!tree.is_dirty());
    }

    #[test]
    fn ancestor_overflow_clipping_and_modal_priority_work() {
        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Px(500.0);
        root.style.height = UiDimension::Px(500.0);

        let mut scroller = UiNodeSpec::new("scroller");
        scroller.style.position = UiPosition::Absolute;
        scroller.style.inset.left = UiLengthPercentAuto::Px(50.0);
        scroller.style.inset.top = UiLengthPercentAuto::Px(50.0);
        scroller.style.width = UiDimension::Px(100.0);
        scroller.style.height = UiDimension::Px(100.0);
        scroller.style.overflow_x = UiOverflow::Clip;
        scroller.style.overflow_y = UiOverflow::Clip;

        let mut wide_btn = UiNodeSpec::new("wide_btn");
        wide_btn.interactive = true;
        wide_btn.style.width = UiDimension::Px(200.0);
        wide_btn.style.height = UiDimension::Px(40.0);
        wide_btn.style.flex_shrink = 0.0;
        scroller.children.push(wide_btn);

        let mut modal_low = UiNodeSpec::new("modal_low");
        modal_low.modal = true;
        modal_low.z_index = Some(5);
        modal_low.style.width = UiDimension::Px(200.0);
        modal_low.style.height = UiDimension::Px(200.0);

        let mut modal_high = UiNodeSpec::new("modal_high");
        modal_high.modal = true;
        modal_high.z_index = Some(10);
        modal_high.style.width = UiDimension::Px(200.0);
        modal_high.style.height = UiDimension::Px(200.0);

        root.children.push(scroller);
        root.children.push(modal_low);
        root.children.push(modal_high);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        tree.resolve_if_dirty().unwrap();

        let btn_rect = tree.rect_by_id("wide_btn").unwrap();
        let btn_clip = tree.clip_rect_by_id("wide_btn").unwrap();
        assert_eq!(btn_rect, UiRect::new(50.0, 50.0, 200.0, 40.0, 0));
        assert_eq!(btn_clip, UiRect::new(50.0, 50.0, 100.0, 40.0, 0));
        assert!(btn_clip.contains_point(149.0, 60.0));
        assert!(!btn_clip.contains_point(150.0, 60.0));

        assert_eq!(tree.active_modal(), tree.index_of("modal_high"));
        assert!(tree.is_descendant_or_self(
            tree.index_of("wide_btn").unwrap(),
            tree.index_of("scroller").unwrap()
        ));
        assert!(!tree.is_descendant_or_self(
            tree.index_of("modal_low").unwrap(),
            tree.index_of("scroller").unwrap()
        ));

        // Hiding modal_high exposes modal_low as active modal.
        tree.set_visible("modal_high", false).unwrap();
        tree.resolve_if_dirty().unwrap();
        assert_eq!(tree.active_modal(), tree.index_of("modal_low"));
    }

    #[test]
    fn text_font_size_and_metrics_provider_mutations_invalidate_taffy_cache() {
        let mut root = UiNodeSpec::new("root");
        root.style.display = UiDisplay::Flex;
        root.style.align_items = Some(crate::ui::schema::UiAlignItems::FlexStart);
        root.style.width = UiDimension::Px(400.0);
        root.style.height = UiDimension::Px(200.0);

        let mut label = UiNodeSpec::new("label");
        label.text = Some(UiTextSpec {
            content: "Hello".to_owned(),
            font_size: 20.0,
            line_height_ratio: None,
            advance_ratio: None,
            wrap: true,
        });
        root.children.push(label);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        tree.resolve_if_dirty().unwrap();

        // 5 chars * (20 * 0.6) = 60.0, height = 20 * 1.2 = 24.0
        let r1 = tree.rect_by_id("label").unwrap();
        assert!((r1.w - 60.0).abs() < 1e-4);
        assert!((r1.h - 24.0).abs() < 1e-4);

        // Mutate text content -> cache must invalidate!
        tree.set_text(
            "label",
            Some(UiTextSpec {
                content: "Hello world!".to_owned(),
                font_size: 20.0,
                line_height_ratio: None,
                advance_ratio: None,
                wrap: true,
            }),
        )
        .unwrap();
        assert!(tree.resolve_if_dirty().unwrap());
        let r2 = tree.rect_by_id("label").unwrap();
        assert!((r2.w - 144.0).abs() < 1e-4); // 12 * 12.0

        // Mutate font_size -> cache must invalidate!
        tree.set_font_size("label", 40.0).unwrap();
        assert!(tree.resolve_if_dirty().unwrap());
        let r3 = tree.rect_by_id("label").unwrap();
        assert!((r3.w - 288.0).abs() < 1e-4);
        assert!((r3.h - 48.0).abs() < 1e-4);

        // Swap TextMetricsProvider -> cache must invalidate!
        let custom = Arc::new(DeterministicMonospaceMetrics::new(1.0, 2.0).unwrap());
        tree.set_text_metrics_provider(custom);
        assert!(tree.resolve_if_dirty().unwrap());
        let r4 = tree.rect_by_id("label").unwrap();
        // With advance_ratio=1.0, font_size=40.0 => char_advance=40.0, "Hello" (200) + "world!" (240)
        // wraps inside the 400px flex container -> width=400.0, 2 lines of 80px = 160.0 height.
        assert!((r4.w - 400.0).abs() < 1e-4);
        assert!((r4.h - 160.0).abs() < 1e-4);
    }

    #[test]
    fn snapshot_capture_and_restore_are_bit_exact_with_clean_taffy_cache() {
        let mut root = UiNodeSpec::new("root");
        root.style.display = UiDisplay::Flex;
        root.style.flex_direction = UiFlexDirection::Column;
        root.style.width = UiDimension::Px(320.0);
        root.style.height = UiDimension::Px(240.0);

        let mut title = UiNodeSpec::new("title");
        title.text = Some(UiTextSpec::new("Checkpoint Alpha"));
        let mut body = UiNodeSpec::new("body");
        body.style.flex_grow = 1.0;
        body.interactive = true;

        root.children.push(title);
        root.children.push(body);

        let doc = UiDocument::new(root);
        let mut tree_a = UiTree::from_document(&doc).unwrap();
        let mut tree_b = UiTree::from_document(&doc).unwrap();

        tree_a.resolve_if_dirty().unwrap();
        tree_b.resolve_if_dirty().unwrap();
        assert_eq!(tree_a.state_hash(), tree_b.state_hash());

        let mut snap = UiTreeSnapshot::new();
        tree_a.capture_snapshot_into(&mut snap);
        let checkpoint_hash = tree_a.state_hash();

        // Speculatively mutate tree_a across several resolves.
        tree_a.set_viewport(800.0, 600.0).unwrap();
        tree_a.set_font_size("title", 32.0).unwrap();
        tree_a.set_visible("body", false).unwrap();
        tree_a.resolve_if_dirty().unwrap();
        assert_ne!(tree_a.state_hash(), checkpoint_hash);

        // Restore tree_a to checkpoint -> must match checkpoint hash AND tree_b bit-for-bit!
        tree_a.restore_snapshot(&snap).unwrap();
        assert_eq!(tree_a.state_hash(), checkpoint_hash);
        assert_eq!(tree_a.state_hash(), tree_b.state_hash());
        assert_eq!(tree_a.layout_resolve_count(), tree_b.layout_resolve_count());

        // Apply identical post-rollback mutation to both tree_a and untouched tree_b -> must stay bit-exact!
        tree_a
            .set_text("title", Some(UiTextSpec::new("Post Rollback Branch")))
            .unwrap();
        tree_b
            .set_text("title", Some(UiTextSpec::new("Post Rollback Branch")))
            .unwrap();
        tree_a.resolve_if_dirty().unwrap();
        tree_b.resolve_if_dirty().unwrap();
        assert_eq!(tree_a.state_hash(), tree_b.state_hash());
        assert_eq!(
            tree_a.rect_by_id("title").unwrap(),
            tree_b.rect_by_id("title").unwrap()
        );
    }

    #[test]
    fn per_axis_overflow_clipping_and_z_index_inheritance_work() {
        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Px(400.0);
        root.style.height = UiDimension::Px(400.0);

        let mut x_clipper = UiNodeSpec::new("x_clipper");
        x_clipper.z_index = Some(4);
        x_clipper.style.position = UiPosition::Absolute;
        x_clipper.style.inset.left = UiLengthPercentAuto::Px(10.0);
        x_clipper.style.inset.top = UiLengthPercentAuto::Px(10.0);
        x_clipper.style.width = UiDimension::Px(100.0);
        x_clipper.style.height = UiDimension::Px(50.0);
        x_clipper.style.overflow_x = UiOverflow::Clip;
        x_clipper.style.overflow_y = UiOverflow::Visible;

        let mut child = UiNodeSpec::new("child");
        child.style.width = UiDimension::Px(200.0);
        child.style.height = UiDimension::Px(120.0);
        child.style.flex_shrink = 0.0;
        x_clipper.children.push(child);

        root.children.push(x_clipper);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        tree.resolve_if_dirty().unwrap();

        // Inherits parent's effective_z_index == 4.
        let r = tree.rect_by_id("child").unwrap();
        let c = tree.clip_rect_by_id("child").unwrap();
        assert_eq!(r, UiRect::new(10.0, 10.0, 200.0, 120.0, 4));
        // Clipped in X to 100px, unclipped in Y (remains 120px within 400px viewport).
        assert_eq!(c, UiRect::new(10.0, 10.0, 100.0, 120.0, 4));

        // Update z_index dynamically and verify hit_order + rect.z_index update.
        tree.set_z_index("x_clipper", Some(9)).unwrap();
        assert!(tree.resolve_if_dirty().unwrap());
        assert_eq!(tree.rect_by_id("child").unwrap().z_index, 9);
        assert_eq!(tree.clip_rect_by_id("child").unwrap().z_index, 9);
        assert_eq!(tree.hit_order()[0], tree.index_of("child").unwrap());
    }

    #[test]
    fn json_document_loads_focus_neighbors_and_mutators_validate_errors() {
        let json = r#"{
            "schema_version": 1,
            "root": {
                "id": "menu",
                "style": {
                    "display": "flex",
                    "flex_direction": "column",
                    "width": { "px": 300.0 },
                    "height": { "px": 200.0 },
                    "gap": { "width": { "px": 0.0 }, "height": { "px": 8.0 } }
                },
                "children": [
                    {
                        "id": "play",
                        "interactive": true,
                        "focusable": true,
                        "tab_index": 1,
                        "focus_neighbors": { "down": "quit" },
                        "text": { "content": "Play", "font_size": 18.0 },
                        "style": { "height": { "px": 40.0 } }
                    },
                    {
                        "id": "quit",
                        "interactive": true,
                        "focusable": true,
                        "tab_index": 2,
                        "focus_neighbors": { "up": "play" },
                        "text": { "content": "Quit", "font_size": 18.0 },
                        "style": { "height": { "px": 40.0 } }
                    }
                ]
            }
        }"#;

        let mut tree = UiTree::from_json_str(json).unwrap();
        tree.resolve_if_dirty().unwrap();

        let play_idx = tree.index_of("play").unwrap();
        let quit_idx = tree.index_of("quit").unwrap();
        assert_eq!(
            tree.node(play_idx).unwrap().focus_neighbors[FocusDirection::Down.as_index()],
            Some(quit_idx)
        );
        assert_eq!(
            tree.node(quit_idx).unwrap().focus_neighbors[FocusDirection::Up.as_index()],
            Some(play_idx)
        );
        assert_eq!(
            tree.rect(play_idx).unwrap(),
            UiRect::new(0.0, 0.0, 300.0, 40.0, 0)
        );
        assert_eq!(
            tree.rect(quit_idx).unwrap(),
            UiRect::new(0.0, 48.0, 300.0, 40.0, 0)
        );

        // Unknown IDs and invalid inputs return structured errors.
        assert_eq!(
            tree.set_visible("nope", false).unwrap_err().code(),
            "SIM_UNKNOWN_UI_NODE_ID"
        );
        assert_eq!(
            tree.set_visible_by_index(UiNodeIndex(999), false)
                .unwrap_err()
                .code(),
            "SIM_UNKNOWN_UI_NODE_ID"
        );
        assert_eq!(
            tree.set_viewport(f32::NAN, 720.0).unwrap_err().code(),
            "SIM_INVALID_UI_STYLE"
        );
        assert_eq!(
            tree.set_font_size("menu", 16.0).unwrap_err().code(),
            "SIM_INVALID_UI_STYLE"
        );
    }
}
