//! Declarative UI schema types, canonical POD [`UiRect`], deterministic node ID hashing,
//! validation, and `taffy::Style` conversion for the Simulation Plane.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use tethys_core::StateHasher;
use tethys_core::math::canonicalize_zero_f32;

use crate::error::{SimError, SimResult};

/// Maximum permitted nesting depth of a [`UiDocument`] node hierarchy (root has depth `0`).
pub const MAX_UI_DEPTH: usize = 64;

/// Maximum JSON bracket/brace nesting depth permitted before invoking `serde_json` with
/// `disable_recursion_limit()`.
///
/// Each `UiNodeSpec` level nests 2+ JSON levels (`node` object + `children` array, plus optional
/// `style` / `text` / `focus_neighbors` sub-objects), so a valid depth-64 UI tree easily exceeds
/// `serde_json`'s default 128-level cap while remaining well below this linear pre-scan ceiling.
const MAX_JSON_BRACKET_DEPTH: usize = MAX_UI_DEPTH * 4 + 32;

/// Linear, string-aware JSON `{`/`[` nesting pre-scanner so adversarial deep JSON cannot
/// overflow the stack when `serde_json`'s default 128-level recursion limit is disabled.
fn check_json_bracket_depth(json: &str) -> SimResult<()> {
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;
    for byte in json.bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > MAX_JSON_BRACKET_DEPTH {
                    return Err(SimError::UiDepthExceeded {
                        max_depth: MAX_UI_DEPTH,
                    });
                }
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    Ok(())
}

/// Supported declarative UI document schema version.
pub const UI_SCHEMA_VERSION: u32 = 1;

/// Dense pre-order index of a UI node inside a [`crate::ui::UiTree`].
///
/// Indices are assigned deterministically `0..N` in canonical document pre-order.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct UiNodeIndex(pub u32);

impl UiNodeIndex {
    /// Returns the raw `u32` node index.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns the node index widened to `usize` for slice indexing.
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Computes a deterministic 64-bit hash of a UI node string identifier.
///
/// Uses the first 8 bytes (little-endian) of `blake3::hash(id.as_bytes())`.
pub fn hash_ui_node_id(id: &str) -> u64 {
    let digest = blake3::hash(id.as_bytes());
    let bytes = digest.as_bytes();
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

/// Canonical plain-old-data (`bytemuck::Pod`) resolved UI bounding rectangle in viewport space.
///
/// All float fields normalize `-0.0` to `+0.0` via [`canonicalize_zero_f32`] when constructed
/// through [`UiRect`] helpers.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct UiRect {
    /// Left edge X coordinate in viewport pixels.
    pub x: f32,
    /// Top edge Y coordinate in viewport pixels.
    pub y: f32,
    /// Width in viewport pixels.
    pub w: f32,
    /// Height in viewport pixels.
    pub h: f32,
    /// Effective stacking level (`z_index`) inherited or explicitly assigned to the node.
    pub z_index: i32,
}

const _: () = {
    assert!(core::mem::size_of::<UiRect>() == 20);
    assert!(core::mem::align_of::<UiRect>() == 4);
};

impl Default for UiRect {
    fn default() -> Self {
        Self::ZERO
    }
}

impl UiRect {
    /// All-zero canonical [`UiRect`] with `z_index == 0`.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        w: 0.0,
        h: 0.0,
        z_index: 0,
    };

    /// Creates a canonicalized [`UiRect`], normalizing `-0.0` to `+0.0` on all float fields.
    #[inline]
    pub fn new(x: f32, y: f32, w: f32, h: f32, z_index: i32) -> Self {
        Self {
            x: canonicalize_zero_f32(x),
            y: canonicalize_zero_f32(y),
            w: canonicalize_zero_f32(w),
            h: canonicalize_zero_f32(h),
            z_index,
        }
    }

    /// Creates an all-zero [`UiRect`] preserving a specific `z_index`.
    #[inline]
    pub const fn zero_with_z(z_index: i32) -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
            z_index,
        }
    }

    /// Normalizes `-0.0` to `+0.0` in-place on all float fields.
    #[inline]
    pub fn canonicalize(&mut self) {
        self.x = canonicalize_zero_f32(self.x);
        self.y = canonicalize_zero_f32(self.y);
        self.w = canonicalize_zero_f32(self.w);
        self.h = canonicalize_zero_f32(self.h);
    }

    /// Returns a copy of `self` with `-0.0` normalized to `+0.0` on all float fields.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.canonicalize();
        self
    }

    /// Returns `true` if the rectangle has zero or negative area (`w <= 0.0 || h <= 0.0`).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.w <= 0.0 || self.h <= 0.0
    }

    /// Half-open point containment check (`[x, x + w) x [y, y + h)`).
    ///
    /// Returns `false` if [`Self::is_empty`] is `true` or any coordinate is non-finite.
    #[inline]
    pub fn contains_point(&self, px: f32, py: f32) -> bool {
        if self.is_empty()
            || !px.is_finite()
            || !py.is_finite()
            || !self.x.is_finite()
            || !self.y.is_finite()
            || !self.w.is_finite()
            || !self.h.is_finite()
        {
            return false;
        }
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }

    /// Returns the canonicalized center point `[x + w * 0.5, y + h * 0.5]`.
    #[inline]
    pub fn center(&self) -> [f32; 2] {
        [
            canonicalize_zero_f32(self.x + self.w * 0.5),
            canonicalize_zero_f32(self.y + self.h * 0.5),
        ]
    }

    /// Computes the canonicalized intersection of `self` with `clip`, preserving `self.z_index`.
    ///
    /// Empty or disjoint overlaps clamp cleanly to `w = 0.0, h = 0.0`.
    pub fn intersect(&self, clip: &UiRect) -> UiRect {
        if self.is_empty() || clip.is_empty() {
            return Self::new(
                self.x.max(clip.x),
                self.y.max(clip.y),
                0.0,
                0.0,
                self.z_index,
            );
        }
        let x0 = self.x.max(clip.x);
        let y0 = self.y.max(clip.y);
        let x1 = (self.x + self.w).min(clip.x + clip.w);
        let y1 = (self.y + self.h).min(clip.y + clip.h);
        let w = (x1 - x0).max(0.0);
        let h = (y1 - y0).max(0.0);
        if w <= 0.0 || h <= 0.0 {
            Self::new(x0, y0, 0.0, 0.0, self.z_index)
        } else {
            Self::new(x0, y0, w, h, self.z_index)
        }
    }

    /// Feeds the canonicalized rectangle fields into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_f32_canonical(self.x);
        hasher.update_f32_canonical(self.y);
        hasher.update_f32_canonical(self.w);
        hasher.update_f32_canonical(self.h);
        hasher.update_i32(self.z_index);
    }
}

fn default_schema_version() -> Option<u32> {
    Some(UI_SCHEMA_VERSION)
}

const fn default_true() -> bool {
    true
}

const fn default_font_size() -> f32 {
    16.0
}

const fn default_one() -> f32 {
    1.0
}

/// Top-level declarative `ui/*.ui.json` document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiDocument {
    /// Optional schema version (defaults to `Some(1)`).
    #[serde(default = "default_schema_version")]
    pub schema_version: Option<u32>,
    /// Root UI node specification.
    pub root: UiNodeSpec,
}

impl UiDocument {
    /// Creates a new version-1 [`UiDocument`] with the given root node.
    pub fn new(root: UiNodeSpec) -> Self {
        Self {
            schema_version: Some(UI_SCHEMA_VERSION),
            root,
        }
    }

    /// Parses and validates a [`UiDocument`] from a JSON string.
    pub fn from_json_str(json: &str) -> SimResult<Self> {
        check_json_bracket_depth(json)?;
        let mut de = serde_json::Deserializer::from_str(json);
        de.disable_recursion_limit();
        let doc = Self::deserialize(&mut de).map_err(|err| SimError::InvalidUiJson {
            reason: err.to_string(),
        })?;
        de.end().map_err(|err| SimError::InvalidUiJson {
            reason: err.to_string(),
        })?;
        doc.validate()?;
        Ok(doc)
    }

    /// Validates all structural, style, text, depth, and focus-neighbor invariants.
    pub fn validate(&self) -> SimResult<()> {
        if let Some(version) = self.schema_version {
            if version != UI_SCHEMA_VERSION {
                return Err(SimError::InvalidUiStyle {
                    reason: "unsupported UI schema_version",
                });
            }
        }

        // Pass 1: iterative DFS to check depth, non-empty unique IDs, styles, and text specs.
        let mut seen_ids = BTreeSet::new();
        let mut stack: Vec<(&UiNodeSpec, usize)> = vec![(&self.root, 0)];
        while let Some((node, depth)) = stack.pop() {
            if depth > MAX_UI_DEPTH {
                return Err(SimError::UiDepthExceeded {
                    max_depth: MAX_UI_DEPTH,
                });
            }
            if node.id.is_empty() {
                return Err(SimError::InvalidUiStyle {
                    reason: "UI node id must not be empty",
                });
            }
            if !seen_ids.insert(node.id.as_str()) {
                return Err(SimError::DuplicateUiNodeId {
                    id: node.id.clone(),
                });
            }
            node.style.validate()?;
            if let Some(text) = &node.text {
                text.validate()?;
            }
            for child in node.children.iter().rev() {
                stack.push((child, depth + 1));
            }
        }

        // Pass 2: verify every declared focus_neighbor targets a known node ID in this document.
        let mut check_stack: Vec<&UiNodeSpec> = vec![&self.root];
        while let Some(node) = check_stack.pop() {
            for target in node.focus_neighbors.iter_targets() {
                if !seen_ids.contains(target) {
                    return Err(SimError::UnknownUiNodeId {
                        id: target.to_owned(),
                    });
                }
            }
            for child in node.children.iter().rev() {
                check_stack.push(child);
            }
        }

        Ok(())
    }

    /// Serializes this document into deterministic canonical JSON after validating and
    /// normalizing `-0.0` floats to `+0.0`.
    pub fn to_canonical_json(&self) -> SimResult<String> {
        self.validate()?;
        let mut canonical = self.clone();
        canonical.canonicalize_in_place();
        serde_json::to_string(&canonical).map_err(|err| SimError::InvalidUiJson {
            reason: err.to_string(),
        })
    }

    fn canonicalize_in_place(&mut self) {
        let mut stack = vec![&mut self.root];
        while let Some(node) = stack.pop() {
            node.style.canonicalize();
            if let Some(text) = &mut node.text {
                text.canonicalize();
            }
            for child in node.children.iter_mut().rev() {
                stack.push(child);
            }
        }
    }
}

/// Cardinal focus navigation direction indexing `focus_neighbors: [Option<UiNodeIndex>; 4]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusDirection {
    /// Navigate upward (`index 0`).
    Up = 0,
    /// Navigate downward (`index 1`).
    Down = 1,
    /// Navigate leftward (`index 2`).
    Left = 2,
    /// Navigate rightward (`index 3`).
    Right = 3,
}

impl FocusDirection {
    /// Returns the canonical `[Up, Down, Left, Right]` array slot index (`0..4`).
    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

/// Optional explicit directional focus-navigation overrides referencing sibling/tree node IDs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FocusNeighborsSpec {
    /// Target node ID when navigating up.
    pub up: Option<String>,
    /// Target node ID when navigating down.
    pub down: Option<String>,
    /// Target node ID when navigating left.
    pub left: Option<String>,
    /// Target node ID when navigating right.
    pub right: Option<String>,
}

impl FocusNeighborsSpec {
    fn iter_targets(&self) -> impl Iterator<Item = &str> {
        [
            self.up.as_deref(),
            self.down.as_deref(),
            self.left.as_deref(),
            self.right.as_deref(),
        ]
        .into_iter()
        .flatten()
    }
}

/// Declarative text content and layout metrics overrides attached to a UI leaf node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiTextSpec {
    /// UTF-8 text content.
    pub content: String,
    /// Font size in logical pixels (must be finite and `>= 0.0`, default `16.0`).
    #[serde(default = "default_font_size")]
    pub font_size: f32,
    /// Optional line-height multiplier override (must be finite and `> 0.0` when `Some`).
    pub line_height_ratio: Option<f32>,
    /// Optional character advance multiplier override (must be finite and `> 0.0` when `Some`).
    pub advance_ratio: Option<f32>,
    /// Whether greedy word wrapping is enabled against constrained widths (default `true`).
    #[serde(default = "default_true")]
    pub wrap: bool,
}

impl Default for UiTextSpec {
    fn default() -> Self {
        Self {
            content: String::new(),
            font_size: default_font_size(),
            line_height_ratio: None,
            advance_ratio: None,
            wrap: true,
        }
    }
}

impl UiTextSpec {
    /// Creates a [`UiTextSpec`] with default metrics (`font_size = 16.0`, `wrap = true`).
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            ..Self::default()
        }
    }

    /// Validates numeric invariants on this text specification.
    pub fn validate(&self) -> SimResult<()> {
        if !self.font_size.is_finite() || self.font_size < 0.0 {
            return Err(SimError::InvalidUiStyle {
                reason: "text font_size must be finite and non-negative",
            });
        }
        if let Some(ratio) = self.line_height_ratio {
            if !ratio.is_finite() || ratio <= 0.0 {
                return Err(SimError::InvalidUiStyle {
                    reason: "text line_height_ratio must be finite and positive",
                });
            }
        }
        if let Some(ratio) = self.advance_ratio {
            if !ratio.is_finite() || ratio <= 0.0 {
                return Err(SimError::InvalidUiStyle {
                    reason: "text advance_ratio must be finite and positive",
                });
            }
        }
        Ok(())
    }

    /// Normalizes `-0.0` to `+0.0` on float fields in-place.
    pub fn canonicalize(&mut self) {
        self.font_size = canonicalize_zero_f32(self.font_size);
        if let Some(r) = &mut self.line_height_ratio {
            *r = canonicalize_zero_f32(*r);
        }
        if let Some(r) = &mut self.advance_ratio {
            *r = canonicalize_zero_f32(*r);
        }
    }

    /// Returns `true` if two [`UiTextSpec`] values are bit-for-bit identical.
    pub fn eq_bitwise(&self, other: &Self) -> bool {
        self.content == other.content
            && self.font_size.to_bits() == other.font_size.to_bits()
            && opt_f32_eq_bitwise(self.line_height_ratio, other.line_height_ratio)
            && opt_f32_eq_bitwise(self.advance_ratio, other.advance_ratio)
            && self.wrap == other.wrap
    }

    /// Feeds canonical text specification state into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_str(&self.content);
        hasher.update_f32_canonical(self.font_size);
        hash_opt_f32(self.line_height_ratio, hasher);
        hash_opt_f32(self.advance_ratio, hasher);
        hasher.update_bool(self.wrap);
    }
}

/// Declarative specification of a single UI node and its children.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiNodeSpec {
    /// Non-empty, document-unique node identifier.
    pub id: String,
    /// Optional explicit stacking level; `None` inherits parent's effective `z_index` (root `0`).
    #[serde(default)]
    pub z_index: Option<i32>,
    /// Visibility flag (defaults to `true`); hiding a node excludes it and its subtree from layout.
    #[serde(default = "default_true")]
    pub visible: bool,
    /// Whether the node participates in pointer hit-testing.
    #[serde(default)]
    pub interactive: bool,
    /// Whether the node acts as a modal input barrier when active.
    #[serde(default)]
    pub modal: bool,
    /// Whether the node can receive keyboard/gamepad focus.
    #[serde(default)]
    pub focusable: bool,
    /// Optional explicit tab-order priority.
    #[serde(default)]
    pub tab_index: Option<i32>,
    /// Optional explicit directional focus-navigation target IDs.
    #[serde(default)]
    pub focus_neighbors: FocusNeighborsSpec,
    /// Optional text content specification for intrinsic text measurement.
    #[serde(default)]
    pub text: Option<UiTextSpec>,
    /// Flexbox / CSS Grid / Block layout style specification.
    #[serde(default)]
    pub style: UiStyleSpec,
    /// Ordered child node specifications.
    #[serde(default)]
    pub children: Vec<UiNodeSpec>,
}

impl UiNodeSpec {
    /// Creates a visible, non-interactive [`UiNodeSpec`] with default style and no children.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            z_index: None,
            visible: true,
            interactive: false,
            modal: false,
            focusable: false,
            tab_index: None,
            focus_neighbors: FocusNeighborsSpec::default(),
            text: None,
            style: UiStyleSpec::default(),
            children: Vec::new(),
        }
    }
}

/// CSS `display` mode supported by the Simulation Plane UI layout engine.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiDisplay {
    /// Flexbox layout (default).
    #[default]
    Flex,
    /// CSS Grid layout.
    Grid,
    /// CSS Block layout.
    Block,
    /// Node and descendants generate no layout boxes.
    None,
}

impl UiDisplay {
    const fn to_taffy(self) -> taffy::Display {
        match self {
            Self::Flex => taffy::Display::Flex,
            Self::Grid => taffy::Display::Grid,
            Self::Block => taffy::Display::Block,
            Self::None => taffy::Display::None,
        }
    }

    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::Flex => 0,
            Self::Grid => 1,
            Self::Block => 2,
            Self::None => 3,
        }
    }
}

/// CSS `position` mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiPosition {
    /// Positioned relative to normal layout flow (default).
    #[default]
    Relative,
    /// Positioned relative to the containing block using `inset`.
    Absolute,
}

impl UiPosition {
    const fn to_taffy(self) -> taffy::Position {
        match self {
            Self::Relative => taffy::Position::Relative,
            Self::Absolute => taffy::Position::Absolute,
        }
    }

    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::Relative => 0,
            Self::Absolute => 1,
        }
    }
}

/// CSS `flex-direction` property.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiFlexDirection {
    /// Left-to-right main axis (default).
    #[default]
    Row,
    /// Top-to-bottom main axis.
    Column,
    /// Right-to-left main axis.
    RowReverse,
    /// Bottom-to-top main axis.
    ColumnReverse,
}

impl UiFlexDirection {
    const fn to_taffy(self) -> taffy::FlexDirection {
        match self {
            Self::Row => taffy::FlexDirection::Row,
            Self::Column => taffy::FlexDirection::Column,
            Self::RowReverse => taffy::FlexDirection::RowReverse,
            Self::ColumnReverse => taffy::FlexDirection::ColumnReverse,
        }
    }

    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::Row => 0,
            Self::Column => 1,
            Self::RowReverse => 2,
            Self::ColumnReverse => 3,
        }
    }
}

/// CSS `flex-wrap` property.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiFlexWrap {
    /// Single flex line (default).
    #[default]
    NoWrap,
    /// Wrap onto multiple lines.
    Wrap,
    /// Wrap onto multiple lines in reverse cross-axis direction.
    WrapReverse,
}

impl UiFlexWrap {
    const fn to_taffy(self) -> taffy::FlexWrap {
        match self {
            Self::NoWrap => taffy::FlexWrap::NoWrap,
            Self::Wrap => taffy::FlexWrap::Wrap,
            Self::WrapReverse => taffy::FlexWrap::WrapReverse,
        }
    }

    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::NoWrap => 0,
            Self::Wrap => 1,
            Self::WrapReverse => 2,
        }
    }
}

/// CSS `align-items` / `align-self` alignment values.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiAlignItems {
    /// Pack toward the start of the axis.
    Start,
    /// Pack toward the end of the axis.
    End,
    /// Pack toward the flex-relative start of the axis.
    FlexStart,
    /// Pack toward the flex-relative end of the axis.
    FlexEnd,
    /// Center along the axis.
    Center,
    /// Align baselines.
    Baseline,
    /// Stretch to fill the axis.
    Stretch,
}

/// CSS `align-self` alignment values (alias of [`UiAlignItems`]).
pub type UiAlignSelf = UiAlignItems;

impl UiAlignItems {
    const fn to_taffy(self) -> taffy::AlignItems {
        match self {
            Self::Start => taffy::AlignItems::Start,
            Self::End => taffy::AlignItems::End,
            Self::FlexStart => taffy::AlignItems::FlexStart,
            Self::FlexEnd => taffy::AlignItems::FlexEnd,
            Self::Center => taffy::AlignItems::Center,
            Self::Baseline => taffy::AlignItems::Baseline,
            Self::Stretch => taffy::AlignItems::Stretch,
        }
    }

    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::Start => 0,
            Self::End => 1,
            Self::FlexStart => 2,
            Self::FlexEnd => 3,
            Self::Center => 4,
            Self::Baseline => 5,
            Self::Stretch => 6,
        }
    }
}

/// CSS `align-content` / `justify-content` content-distribution values.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiAlignContent {
    /// Pack toward the start of the axis.
    Start,
    /// Pack toward the end of the axis.
    End,
    /// Pack toward the flex-relative start of the axis.
    FlexStart,
    /// Pack toward the flex-relative end of the axis.
    FlexEnd,
    /// Center along the axis.
    Center,
    /// Stretch to fill the axis.
    Stretch,
    /// Distribute space evenly between items with flush outer edges.
    SpaceBetween,
    /// Distribute equal space between and around items.
    SpaceEvenly,
    /// Distribute space around items with half-size outer margins.
    SpaceAround,
}

/// CSS `justify-content` distribution values (alias of [`UiAlignContent`]).
pub type UiJustifyContent = UiAlignContent;

impl UiAlignContent {
    const fn to_taffy(self) -> taffy::AlignContent {
        match self {
            Self::Start => taffy::AlignContent::Start,
            Self::End => taffy::AlignContent::End,
            Self::FlexStart => taffy::AlignContent::FlexStart,
            Self::FlexEnd => taffy::AlignContent::FlexEnd,
            Self::Center => taffy::AlignContent::Center,
            Self::Stretch => taffy::AlignContent::Stretch,
            Self::SpaceBetween => taffy::AlignContent::SpaceBetween,
            Self::SpaceEvenly => taffy::AlignContent::SpaceEvenly,
            Self::SpaceAround => taffy::AlignContent::SpaceAround,
        }
    }

    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::Start => 0,
            Self::End => 1,
            Self::FlexStart => 2,
            Self::FlexEnd => 3,
            Self::Center => 4,
            Self::Stretch => 5,
            Self::SpaceBetween => 6,
            Self::SpaceEvenly => 7,
            Self::SpaceAround => 8,
        }
    }
}

/// CSS `overflow-x` / `overflow-y` clipping behavior.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiOverflow {
    /// Children are not clipped to this node's bounds (default).
    #[default]
    Visible,
    /// Children are clipped to this node's bounds without changing minimum sizing.
    Clip,
    /// Children are clipped to this node's bounds and automatic min-size is `0`.
    Hidden,
    /// Children are clipped to this node's bounds as a scroll container.
    Scroll,
}

impl UiOverflow {
    /// Returns `true` when this overflow mode clips descendant hit/paint rectangles.
    #[inline]
    pub const fn clips(self) -> bool {
        !matches!(self, Self::Visible)
    }

    const fn to_taffy(self) -> taffy::Overflow {
        match self {
            Self::Visible => taffy::Overflow::Visible,
            Self::Clip => taffy::Overflow::Clip,
            Self::Hidden => taffy::Overflow::Hidden,
            Self::Scroll => taffy::Overflow::Scroll,
        }
    }

    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::Visible => 0,
            Self::Clip => 1,
            Self::Hidden => 2,
            Self::Scroll => 3,
        }
    }
}

/// Sizing dimension (`auto`, fixed pixels, or fractional percentage `[0.0, 1.0]`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiDimension {
    /// Automatic layout-computed dimension (default).
    #[default]
    Auto,
    /// Fixed length in logical pixels.
    Px(f32),
    /// Percentage relative to parent dimension expressed as a fraction (`0.5` = 50%).
    Percent(f32),
}

impl UiDimension {
    fn validate_non_negative(self, label: &'static str) -> SimResult<()> {
        match self {
            Self::Auto => Ok(()),
            Self::Px(v) | Self::Percent(v) => {
                if !v.is_finite() || v < 0.0 {
                    Err(SimError::InvalidUiStyle { reason: label })
                } else {
                    Ok(())
                }
            }
        }
    }

    fn canonicalize(&mut self) {
        match self {
            Self::Auto => {}
            Self::Px(v) | Self::Percent(v) => *v = canonicalize_zero_f32(*v),
        }
    }

    fn eq_bitwise(self, other: Self) -> bool {
        match (self, other) {
            (Self::Auto, Self::Auto) => true,
            (Self::Px(a), Self::Px(b)) | (Self::Percent(a), Self::Percent(b)) => {
                a.to_bits() == b.to_bits()
            }
            _ => false,
        }
    }

    fn to_taffy(self) -> taffy::Dimension {
        match self {
            Self::Auto => taffy::Dimension::Auto,
            Self::Px(v) => taffy::Dimension::Length(canonicalize_zero_f32(v)),
            Self::Percent(v) => taffy::Dimension::Percent(canonicalize_zero_f32(v)),
        }
    }

    fn hash_state(self, hasher: &mut StateHasher) {
        match self {
            Self::Auto => hasher.update_u8(0),
            Self::Px(v) => {
                hasher.update_u8(1);
                hasher.update_f32_canonical(v);
            }
            Self::Percent(v) => {
                hasher.update_u8(2);
                hasher.update_f32_canonical(v);
            }
        }
    }
}

/// Non-auto length or fractional percentage (`0.5` = 50%).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiLengthPercent {
    /// Fixed length in logical pixels.
    Px(f32),
    /// Percentage relative to parent dimension expressed as a fraction (`0.5` = 50%).
    Percent(f32),
}

impl Default for UiLengthPercent {
    fn default() -> Self {
        Self::Px(0.0)
    }
}

impl UiLengthPercent {
    /// Zero-pixel length.
    pub const ZERO: Self = Self::Px(0.0);

    fn validate_non_negative(self, label: &'static str) -> SimResult<()> {
        match self {
            Self::Px(v) | Self::Percent(v) => {
                if !v.is_finite() || v < 0.0 {
                    Err(SimError::InvalidUiStyle { reason: label })
                } else {
                    Ok(())
                }
            }
        }
    }

    fn canonicalize(&mut self) {
        match self {
            Self::Px(v) | Self::Percent(v) => *v = canonicalize_zero_f32(*v),
        }
    }

    fn eq_bitwise(self, other: Self) -> bool {
        match (self, other) {
            (Self::Px(a), Self::Px(b)) | (Self::Percent(a), Self::Percent(b)) => {
                a.to_bits() == b.to_bits()
            }
            _ => false,
        }
    }

    fn to_taffy(self) -> taffy::LengthPercentage {
        match self {
            Self::Px(v) => taffy::LengthPercentage::Length(canonicalize_zero_f32(v)),
            Self::Percent(v) => taffy::LengthPercentage::Percent(canonicalize_zero_f32(v)),
        }
    }

    fn hash_state(self, hasher: &mut StateHasher) {
        match self {
            Self::Px(v) => {
                hasher.update_u8(0);
                hasher.update_f32_canonical(v);
            }
            Self::Percent(v) => {
                hasher.update_u8(1);
                hasher.update_f32_canonical(v);
            }
        }
    }
}

/// Length, fractional percentage (`0.5` = 50%), or `auto` (allows negative values for margin/inset).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiLengthPercentAuto {
    /// Automatic edge offset (default).
    #[default]
    Auto,
    /// Fixed length in logical pixels.
    Px(f32),
    /// Percentage relative to parent dimension expressed as a fraction (`0.5` = 50%).
    Percent(f32),
}

impl UiLengthPercentAuto {
    /// Zero-pixel length.
    pub const ZERO: Self = Self::Px(0.0);

    fn validate_finite(self, label: &'static str) -> SimResult<()> {
        match self {
            Self::Auto => Ok(()),
            Self::Px(v) | Self::Percent(v) => {
                if !v.is_finite() {
                    Err(SimError::InvalidUiStyle { reason: label })
                } else {
                    Ok(())
                }
            }
        }
    }

    fn canonicalize(&mut self) {
        match self {
            Self::Auto => {}
            Self::Px(v) | Self::Percent(v) => *v = canonicalize_zero_f32(*v),
        }
    }

    fn eq_bitwise(self, other: Self) -> bool {
        match (self, other) {
            (Self::Auto, Self::Auto) => true,
            (Self::Px(a), Self::Px(b)) | (Self::Percent(a), Self::Percent(b)) => {
                a.to_bits() == b.to_bits()
            }
            _ => false,
        }
    }

    fn to_taffy(self) -> taffy::LengthPercentageAuto {
        match self {
            Self::Auto => taffy::LengthPercentageAuto::Auto,
            Self::Px(v) => taffy::LengthPercentageAuto::Length(canonicalize_zero_f32(v)),
            Self::Percent(v) => taffy::LengthPercentageAuto::Percent(canonicalize_zero_f32(v)),
        }
    }

    fn hash_state(self, hasher: &mut StateHasher) {
        match self {
            Self::Auto => hasher.update_u8(0),
            Self::Px(v) => {
                hasher.update_u8(1);
                hasher.update_f32_canonical(v);
            }
            Self::Percent(v) => {
                hasher.update_u8(2);
                hasher.update_f32_canonical(v);
            }
        }
    }
}

/// Four-sided box edges (`left`, `right`, `top`, `bottom`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiEdges<T> {
    /// Left edge value.
    pub left: T,
    /// Right edge value.
    pub right: T,
    /// Top edge value.
    pub top: T,
    /// Bottom edge value.
    pub bottom: T,
}

impl<T: Copy> UiEdges<T> {
    /// Constructs edges with the same value on all four sides.
    pub const fn all(v: T) -> Self {
        Self {
            left: v,
            right: v,
            top: v,
            bottom: v,
        }
    }

    /// Constructs edges with separate horizontal (`left`/`right`) and vertical (`top`/`bottom`) values.
    pub const fn axes(horizontal: T, vertical: T) -> Self {
        Self {
            left: horizontal,
            right: horizontal,
            top: vertical,
            bottom: vertical,
        }
    }
}

impl UiEdges<UiLengthPercent> {
    /// All four edges set to `0.0px`.
    pub const ZERO: Self = Self::all(UiLengthPercent::ZERO);
}

impl UiEdges<UiLengthPercentAuto> {
    /// All four edges set to `0.0px`.
    pub const ZERO: Self = Self::all(UiLengthPercentAuto::ZERO);
    /// All four edges set to `Auto`.
    pub const AUTO: Self = Self::all(UiLengthPercentAuto::Auto);
}

const fn default_margin_edges() -> UiEdges<UiLengthPercentAuto> {
    UiEdges::<UiLengthPercentAuto>::ZERO
}

const fn default_inset_edges() -> UiEdges<UiLengthPercentAuto> {
    UiEdges::<UiLengthPercentAuto>::AUTO
}

/// Two-axis size pair (`width`, `height`) used for container `gap`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiSize<T> {
    /// Horizontal / column gap.
    pub width: T,
    /// Vertical / row gap.
    pub height: T,
}

impl<T: Copy> UiSize<T> {
    /// Constructs a [`UiSize`] with explicit `width` and `height`.
    pub const fn new(width: T, height: T) -> Self {
        Self { width, height }
    }

    /// Constructs a [`UiSize`] with the same value on both axes.
    pub const fn splat(v: T) -> Self {
        Self {
            width: v,
            height: v,
        }
    }
}

impl UiSize<UiLengthPercent> {
    /// Zero gap on both axes.
    pub const ZERO: Self = Self::splat(UiLengthPercent::ZERO);
}

/// CSS `grid-auto-flow` placement algorithm.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiGridAutoFlow {
    /// Fill row by row (default).
    #[default]
    Row,
    /// Fill column by column.
    Column,
    /// Fill row by row using dense hole packing.
    RowDense,
    /// Fill column by column using dense hole packing.
    ColumnDense,
}

impl UiGridAutoFlow {
    const fn to_taffy(self) -> taffy::GridAutoFlow {
        match self {
            Self::Row => taffy::GridAutoFlow::Row,
            Self::Column => taffy::GridAutoFlow::Column,
            Self::RowDense => taffy::GridAutoFlow::RowDense,
            Self::ColumnDense => taffy::GridAutoFlow::ColumnDense,
        }
    }

    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::Row => 0,
            Self::Column => 1,
            Self::RowDense => 2,
            Self::ColumnDense => 3,
        }
    }
}

/// Minimum track sizing function for CSS Grid `minmax(min, max)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiMinTrackSize {
    /// Automatic minimum track size (default).
    #[default]
    Auto,
    /// Fixed length in logical pixels.
    Px(f32),
    /// Fractional percentage of container (`0.5` = 50%).
    Percent(f32),
    /// Content `min-content` sizing.
    MinContent,
    /// Content `max-content` sizing.
    MaxContent,
}

impl UiMinTrackSize {
    fn validate(self) -> SimResult<()> {
        match self {
            Self::Auto | Self::MinContent | Self::MaxContent => Ok(()),
            Self::Px(v) | Self::Percent(v) => {
                if !v.is_finite() || v < 0.0 {
                    Err(SimError::InvalidUiStyle {
                        reason: "grid min track size must be finite and non-negative",
                    })
                } else {
                    Ok(())
                }
            }
        }
    }

    fn canonicalize(&mut self) {
        if let Self::Px(v) | Self::Percent(v) = self {
            *v = canonicalize_zero_f32(*v);
        }
    }

    fn eq_bitwise(self, other: Self) -> bool {
        match (self, other) {
            (Self::Auto, Self::Auto)
            | (Self::MinContent, Self::MinContent)
            | (Self::MaxContent, Self::MaxContent) => true,
            (Self::Px(a), Self::Px(b)) | (Self::Percent(a), Self::Percent(b)) => {
                a.to_bits() == b.to_bits()
            }
            _ => false,
        }
    }

    fn to_taffy(self) -> taffy::MinTrackSizingFunction {
        match self {
            Self::Auto => taffy::MinTrackSizingFunction::Auto,
            Self::Px(v) => taffy::MinTrackSizingFunction::Fixed(taffy::LengthPercentage::Length(v)),
            Self::Percent(v) => {
                taffy::MinTrackSizingFunction::Fixed(taffy::LengthPercentage::Percent(v))
            }
            Self::MinContent => taffy::MinTrackSizingFunction::MinContent,
            Self::MaxContent => taffy::MinTrackSizingFunction::MaxContent,
        }
    }

    fn hash_state(self, hasher: &mut StateHasher) {
        match self {
            Self::Auto => hasher.update_u8(0),
            Self::Px(v) => {
                hasher.update_u8(1);
                hasher.update_f32_canonical(v);
            }
            Self::Percent(v) => {
                hasher.update_u8(2);
                hasher.update_f32_canonical(v);
            }
            Self::MinContent => hasher.update_u8(3),
            Self::MaxContent => hasher.update_u8(4),
        }
    }
}

/// Maximum track sizing function for CSS Grid `minmax(min, max)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiMaxTrackSize {
    /// Automatic maximum track size (default).
    #[default]
    Auto,
    /// Fixed length in logical pixels.
    Px(f32),
    /// Fractional percentage of container (`0.5` = 50%).
    Percent(f32),
    /// Flexible grid fraction (`fr`).
    Fr(f32),
    /// Content `min-content` sizing.
    MinContent,
    /// Content `max-content` sizing.
    MaxContent,
    /// `fit-content(limit)` sizing.
    FitContent(UiLengthPercent),
}

impl UiMaxTrackSize {
    fn validate(self) -> SimResult<()> {
        match self {
            Self::Auto | Self::MinContent | Self::MaxContent => Ok(()),
            Self::Px(v) | Self::Percent(v) | Self::Fr(v) => {
                if !v.is_finite() || v < 0.0 {
                    Err(SimError::InvalidUiStyle {
                        reason: "grid max track size must be finite and non-negative",
                    })
                } else {
                    Ok(())
                }
            }
            Self::FitContent(lp) => lp.validate_non_negative("grid fit_content must be finite"),
        }
    }

    fn canonicalize(&mut self) {
        match self {
            Self::Px(v) | Self::Percent(v) | Self::Fr(v) => *v = canonicalize_zero_f32(*v),
            Self::FitContent(lp) => lp.canonicalize(),
            Self::Auto | Self::MinContent | Self::MaxContent => {}
        }
    }

    fn eq_bitwise(self, other: Self) -> bool {
        match (self, other) {
            (Self::Auto, Self::Auto)
            | (Self::MinContent, Self::MinContent)
            | (Self::MaxContent, Self::MaxContent) => true,
            (Self::Px(a), Self::Px(b))
            | (Self::Percent(a), Self::Percent(b))
            | (Self::Fr(a), Self::Fr(b)) => a.to_bits() == b.to_bits(),
            (Self::FitContent(a), Self::FitContent(b)) => a.eq_bitwise(b),
            _ => false,
        }
    }

    fn to_taffy(self) -> taffy::MaxTrackSizingFunction {
        match self {
            Self::Auto => taffy::MaxTrackSizingFunction::Auto,
            Self::Px(v) => taffy::MaxTrackSizingFunction::Fixed(taffy::LengthPercentage::Length(v)),
            Self::Percent(v) => {
                taffy::MaxTrackSizingFunction::Fixed(taffy::LengthPercentage::Percent(v))
            }
            Self::Fr(v) => taffy::MaxTrackSizingFunction::Fraction(v),
            Self::MinContent => taffy::MaxTrackSizingFunction::MinContent,
            Self::MaxContent => taffy::MaxTrackSizingFunction::MaxContent,
            Self::FitContent(lp) => taffy::MaxTrackSizingFunction::FitContent(lp.to_taffy()),
        }
    }

    fn hash_state(self, hasher: &mut StateHasher) {
        match self {
            Self::Auto => hasher.update_u8(0),
            Self::Px(v) => {
                hasher.update_u8(1);
                hasher.update_f32_canonical(v);
            }
            Self::Percent(v) => {
                hasher.update_u8(2);
                hasher.update_f32_canonical(v);
            }
            Self::Fr(v) => {
                hasher.update_u8(3);
                hasher.update_f32_canonical(v);
            }
            Self::MinContent => hasher.update_u8(4),
            Self::MaxContent => hasher.update_u8(5),
            Self::FitContent(lp) => {
                hasher.update_u8(6);
                lp.hash_state(hasher);
            }
        }
    }
}

/// Non-repeated CSS Grid track sizing function (used in `grid_auto_*` and template tracks).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiGridTrackSize {
    /// Automatic track sizing (default).
    #[default]
    Auto,
    /// Fixed length in logical pixels.
    Px(f32),
    /// Fractional percentage of container (`0.5` = 50%).
    Percent(f32),
    /// Flexible grid fraction (`fr`).
    Fr(f32),
    /// Content `min-content` sizing.
    MinContent,
    /// Content `max-content` sizing.
    MaxContent,
    /// `fit-content(limit)` sizing.
    FitContent(UiLengthPercent),
    /// Explicit `minmax(min, max)` sizing.
    MinMax {
        /// Minimum track sizing function.
        min: UiMinTrackSize,
        /// Maximum track sizing function.
        max: UiMaxTrackSize,
    },
}

impl UiGridTrackSize {
    fn validate(self) -> SimResult<()> {
        match self {
            Self::Auto | Self::MinContent | Self::MaxContent => Ok(()),
            Self::Px(v) | Self::Percent(v) | Self::Fr(v) => {
                if !v.is_finite() || v < 0.0 {
                    Err(SimError::InvalidUiStyle {
                        reason: "grid track size must be finite and non-negative",
                    })
                } else {
                    Ok(())
                }
            }
            Self::FitContent(lp) => lp.validate_non_negative("grid fit_content must be finite"),
            Self::MinMax { min, max } => {
                min.validate()?;
                max.validate()
            }
        }
    }

    fn canonicalize(&mut self) {
        match self {
            Self::Px(v) | Self::Percent(v) | Self::Fr(v) => *v = canonicalize_zero_f32(*v),
            Self::FitContent(lp) => lp.canonicalize(),
            Self::MinMax { min, max } => {
                min.canonicalize();
                max.canonicalize();
            }
            Self::Auto | Self::MinContent | Self::MaxContent => {}
        }
    }

    fn eq_bitwise(self, other: Self) -> bool {
        match (self, other) {
            (Self::Auto, Self::Auto)
            | (Self::MinContent, Self::MinContent)
            | (Self::MaxContent, Self::MaxContent) => true,
            (Self::Px(a), Self::Px(b))
            | (Self::Percent(a), Self::Percent(b))
            | (Self::Fr(a), Self::Fr(b)) => a.to_bits() == b.to_bits(),
            (Self::FitContent(a), Self::FitContent(b)) => a.eq_bitwise(b),
            (
                Self::MinMax {
                    min: min_a,
                    max: max_a,
                },
                Self::MinMax {
                    min: min_b,
                    max: max_b,
                },
            ) => min_a.eq_bitwise(min_b) && max_a.eq_bitwise(max_b),
            _ => false,
        }
    }

    fn to_taffy(self) -> taffy::NonRepeatedTrackSizingFunction {
        use taffy::style_helpers::{
            FromFlex, FromLength, FromPercent, TaffyAuto, TaffyFitContent, TaffyMaxContent,
            TaffyMinContent,
        };
        match self {
            Self::Auto => taffy::NonRepeatedTrackSizingFunction::AUTO,
            Self::Px(v) => {
                taffy::NonRepeatedTrackSizingFunction::from_length(canonicalize_zero_f32(v))
            }
            Self::Percent(v) => {
                taffy::NonRepeatedTrackSizingFunction::from_percent(canonicalize_zero_f32(v))
            }
            Self::Fr(v) => {
                taffy::NonRepeatedTrackSizingFunction::from_flex(canonicalize_zero_f32(v))
            }
            Self::MinContent => taffy::NonRepeatedTrackSizingFunction::MIN_CONTENT,
            Self::MaxContent => taffy::NonRepeatedTrackSizingFunction::MAX_CONTENT,
            Self::FitContent(lp) => {
                taffy::NonRepeatedTrackSizingFunction::fit_content(lp.to_taffy())
            }
            Self::MinMax { min, max } => taffy::MinMax {
                min: min.to_taffy(),
                max: max.to_taffy(),
            },
        }
    }

    fn hash_state(self, hasher: &mut StateHasher) {
        match self {
            Self::Auto => hasher.update_u8(0),
            Self::Px(v) => {
                hasher.update_u8(1);
                hasher.update_f32_canonical(v);
            }
            Self::Percent(v) => {
                hasher.update_u8(2);
                hasher.update_f32_canonical(v);
            }
            Self::Fr(v) => {
                hasher.update_u8(3);
                hasher.update_f32_canonical(v);
            }
            Self::MinContent => hasher.update_u8(4),
            Self::MaxContent => hasher.update_u8(5),
            Self::FitContent(lp) => {
                hasher.update_u8(6);
                lp.hash_state(hasher);
            }
            Self::MinMax { min, max } => {
                hasher.update_u8(7);
                min.hash_state(hasher);
                max.hash_state(hasher);
            }
        }
    }
}

/// Repetition count or mode for CSS Grid `repeat(...)` track definitions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiGridTrackRepetition {
    /// CSS `repeat(auto-fill, ...)`.
    AutoFill,
    /// CSS `repeat(auto-fit, ...)`.
    AutoFit,
    /// Repeat exact count of tracks (must be `>= 1`).
    Count(u16),
}

impl UiGridTrackRepetition {
    const fn to_taffy(self) -> taffy::GridTrackRepetition {
        match self {
            Self::AutoFill => taffy::GridTrackRepetition::AutoFill,
            Self::AutoFit => taffy::GridTrackRepetition::AutoFit,
            Self::Count(n) => taffy::GridTrackRepetition::Count(n),
        }
    }

    fn hash_state(self, hasher: &mut StateHasher) {
        match self {
            Self::AutoFill => hasher.update_u8(0),
            Self::AutoFit => hasher.update_u8(1),
            Self::Count(n) => {
                hasher.update_u8(2);
                hasher.update_u16(n);
            }
        }
    }
}

/// CSS Grid template track definition (single track or `repeat(...)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiGridTrack {
    /// Single non-repeated track.
    Single(UiGridTrackSize),
    /// Repeated track list.
    Repeat {
        /// Repetition mode or count.
        repetition: UiGridTrackRepetition,
        /// Non-empty list of tracks to repeat.
        tracks: Vec<UiGridTrackSize>,
    },
}

impl UiGridTrack {
    fn validate(&self) -> SimResult<()> {
        match self {
            Self::Single(size) => size.validate(),
            Self::Repeat { repetition, tracks } => {
                if matches!(repetition, UiGridTrackRepetition::Count(0)) {
                    return Err(SimError::InvalidUiStyle {
                        reason: "grid repeat count must be positive",
                    });
                }
                if tracks.is_empty() {
                    return Err(SimError::InvalidUiStyle {
                        reason: "grid repeat track list must not be empty",
                    });
                }
                for track in tracks {
                    track.validate()?;
                }
                Ok(())
            }
        }
    }

    fn canonicalize(&mut self) {
        match self {
            Self::Single(size) => size.canonicalize(),
            Self::Repeat { tracks, .. } => {
                for track in tracks {
                    track.canonicalize();
                }
            }
        }
    }

    fn eq_bitwise(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Single(a), Self::Single(b)) => a.eq_bitwise(*b),
            (
                Self::Repeat {
                    repetition: rep_a,
                    tracks: tracks_a,
                },
                Self::Repeat {
                    repetition: rep_b,
                    tracks: tracks_b,
                },
            ) => {
                rep_a == rep_b
                    && tracks_a.len() == tracks_b.len()
                    && tracks_a
                        .iter()
                        .zip(tracks_b.iter())
                        .all(|(a, b)| a.eq_bitwise(*b))
            }
            _ => false,
        }
    }

    fn to_taffy(&self) -> taffy::TrackSizingFunction {
        match self {
            Self::Single(size) => taffy::TrackSizingFunction::Single(size.to_taffy()),
            Self::Repeat { repetition, tracks } => taffy::TrackSizingFunction::Repeat(
                repetition.to_taffy(),
                tracks.iter().map(|t| t.to_taffy()).collect(),
            ),
        }
    }

    fn hash_state(&self, hasher: &mut StateHasher) {
        match self {
            Self::Single(size) => {
                hasher.update_u8(0);
                size.hash_state(hasher);
            }
            Self::Repeat { repetition, tracks } => {
                hasher.update_u8(1);
                repetition.hash_state(hasher);
                hasher.update_u64(tracks.len() as u64);
                for track in tracks {
                    track.hash_state(hasher);
                }
            }
        }
    }
}

/// CSS Grid item line placement (`auto`, 1-based line index, or track span).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiGridPlacement {
    /// Automatic grid placement (default).
    #[default]
    Auto,
    /// Explicit CSS grid line index (positive from start or negative from end).
    Line(i16),
    /// Span across `n` tracks (must be `>= 1`).
    Span(u16),
}

impl UiGridPlacement {
    fn validate(self) -> SimResult<()> {
        if matches!(self, Self::Span(0)) {
            return Err(SimError::InvalidUiStyle {
                reason: "grid span must be positive",
            });
        }
        Ok(())
    }

    fn to_taffy(self) -> taffy::GridPlacement {
        use taffy::style_helpers::{TaffyAuto, TaffyGridLine, TaffyGridSpan};
        match self {
            Self::Auto => taffy::GridPlacement::AUTO,
            Self::Line(idx) => taffy::GridPlacement::from_line_index(idx),
            Self::Span(span) => taffy::GridPlacement::from_span(span),
        }
    }

    fn hash_state(self, hasher: &mut StateHasher) {
        match self {
            Self::Auto => hasher.update_u8(0),
            Self::Line(idx) => {
                hasher.update_u8(1);
                hasher.update_u16(idx as u16);
            }
            Self::Span(span) => {
                hasher.update_u8(2);
                hasher.update_u16(span);
            }
        }
    }
}

/// Start and end CSS Grid placement along a single axis (`grid_row` / `grid_column`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct UiGridLine {
    /// Start grid line placement.
    pub start: UiGridPlacement,
    /// End grid line placement.
    pub end: UiGridPlacement,
}

impl UiGridLine {
    /// Constructs a [`UiGridLine`] with explicit `start` and `end` placements.
    pub const fn new(start: UiGridPlacement, end: UiGridPlacement) -> Self {
        Self { start, end }
    }

    fn validate(self) -> SimResult<()> {
        self.start.validate()?;
        self.end.validate()
    }

    fn to_taffy(self) -> taffy::Line<taffy::GridPlacement> {
        taffy::Line {
            start: self.start.to_taffy(),
            end: self.end.to_taffy(),
        }
    }

    fn hash_state(self, hasher: &mut StateHasher) {
        self.start.hash_state(hasher);
        self.end.hash_state(hasher);
    }
}

/// Declarative Flexbox, CSS Grid, and Block layout style specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiStyleSpec {
    /// Box layout mode (`Flex` default, `Grid`, `Block`, `None`).
    pub display: UiDisplay,
    /// Positioning mode (`Relative` default, `Absolute`).
    pub position: UiPosition,
    /// Flexbox main-axis direction (`Row` default).
    pub flex_direction: UiFlexDirection,
    /// Flexbox line wrapping (`NoWrap` default).
    pub flex_wrap: UiFlexWrap,
    /// Content distribution along the main/inline axis.
    pub justify_content: Option<UiJustifyContent>,
    /// Default cross/block-axis alignment for children.
    pub align_items: Option<UiAlignItems>,
    /// Cross/block-axis alignment override for this node.
    pub align_self: Option<UiAlignSelf>,
    /// Multi-line distribution along the cross/block axis.
    pub align_content: Option<UiAlignContent>,
    /// Preferred width.
    pub width: UiDimension,
    /// Preferred height.
    pub height: UiDimension,
    /// Minimum width.
    pub min_width: UiDimension,
    /// Minimum height.
    pub min_height: UiDimension,
    /// Maximum width.
    pub max_width: UiDimension,
    /// Maximum height.
    pub max_height: UiDimension,
    /// Outer margin edges (defaults to `0.0px` on all sides).
    #[serde(default = "default_margin_edges")]
    pub margin: UiEdges<UiLengthPercentAuto>,
    /// Inner padding edges (defaults to `0.0px` on all sides).
    pub padding: UiEdges<UiLengthPercent>,
    /// Border thickness edges (defaults to `0.0px` on all sides).
    pub border: UiEdges<UiLengthPercent>,
    /// Positioned inset offsets (defaults to `Auto` on all sides).
    #[serde(default = "default_inset_edges")]
    pub inset: UiEdges<UiLengthPercentAuto>,
    /// Column (`width`) and row (`height`) gap between flex/grid items.
    pub gap: UiSize<UiLengthPercent>,
    /// Flex grow factor (`>= 0.0`, default `0.0`).
    pub flex_grow: f32,
    /// Flex shrink factor (`>= 0.0`, default `1.0`).
    #[serde(default = "default_one")]
    pub flex_shrink: f32,
    /// Initial main-axis flex basis (default `Auto`).
    pub flex_basis: UiDimension,
    /// Optional preferred `width / height` aspect ratio (`> 0.0` when `Some`).
    pub aspect_ratio: Option<f32>,
    /// Horizontal overflow / clipping mode (`Visible` default).
    pub overflow_x: UiOverflow,
    /// Vertical overflow / clipping mode (`Visible` default).
    pub overflow_y: UiOverflow,
    /// Explicit CSS Grid column track definitions.
    pub grid_template_columns: Vec<UiGridTrack>,
    /// Explicit CSS Grid row track definitions.
    pub grid_template_rows: Vec<UiGridTrack>,
    /// Implicit CSS Grid column track sizes.
    pub grid_auto_columns: Vec<UiGridTrackSize>,
    /// Implicit CSS Grid row track sizes.
    pub grid_auto_rows: Vec<UiGridTrackSize>,
    /// CSS Grid auto-placement algorithm (`Row` default).
    pub grid_auto_flow: UiGridAutoFlow,
    /// CSS Grid item row start/end placement.
    pub grid_row: UiGridLine,
    /// CSS Grid item column start/end placement.
    pub grid_column: UiGridLine,
}

impl Default for UiStyleSpec {
    fn default() -> Self {
        Self {
            display: UiDisplay::Flex,
            position: UiPosition::Relative,
            flex_direction: UiFlexDirection::Row,
            flex_wrap: UiFlexWrap::NoWrap,
            justify_content: None,
            align_items: None,
            align_self: None,
            align_content: None,
            width: UiDimension::Auto,
            height: UiDimension::Auto,
            min_width: UiDimension::Auto,
            min_height: UiDimension::Auto,
            max_width: UiDimension::Auto,
            max_height: UiDimension::Auto,
            margin: UiEdges::<UiLengthPercentAuto>::ZERO,
            padding: UiEdges::<UiLengthPercent>::ZERO,
            border: UiEdges::<UiLengthPercent>::ZERO,
            inset: UiEdges::<UiLengthPercentAuto>::AUTO,
            gap: UiSize::ZERO,
            flex_grow: 0.0,
            flex_shrink: 1.0,
            flex_basis: UiDimension::Auto,
            aspect_ratio: None,
            overflow_x: UiOverflow::Visible,
            overflow_y: UiOverflow::Visible,
            grid_template_columns: Vec::new(),
            grid_template_rows: Vec::new(),
            grid_auto_columns: Vec::new(),
            grid_auto_rows: Vec::new(),
            grid_auto_flow: UiGridAutoFlow::Row,
            grid_row: UiGridLine::default(),
            grid_column: UiGridLine::default(),
        }
    }
}

impl UiStyleSpec {
    /// Validates all numeric and structural style properties.
    pub fn validate(&self) -> SimResult<()> {
        self.width
            .validate_non_negative("style width must be finite and non-negative")?;
        self.height
            .validate_non_negative("style height must be finite and non-negative")?;
        self.min_width
            .validate_non_negative("style min_width must be finite and non-negative")?;
        self.min_height
            .validate_non_negative("style min_height must be finite and non-negative")?;
        self.max_width
            .validate_non_negative("style max_width must be finite and non-negative")?;
        self.max_height
            .validate_non_negative("style max_height must be finite and non-negative")?;
        self.flex_basis
            .validate_non_negative("style flex_basis must be finite and non-negative")?;

        for edge in [
            self.margin.left,
            self.margin.right,
            self.margin.top,
            self.margin.bottom,
        ] {
            edge.validate_finite("style margin must be finite")?;
        }
        for edge in [
            self.inset.left,
            self.inset.right,
            self.inset.top,
            self.inset.bottom,
        ] {
            edge.validate_finite("style inset must be finite")?;
        }
        for edge in [
            self.padding.left,
            self.padding.right,
            self.padding.top,
            self.padding.bottom,
        ] {
            edge.validate_non_negative("style padding must be finite and non-negative")?;
        }
        for edge in [
            self.border.left,
            self.border.right,
            self.border.top,
            self.border.bottom,
        ] {
            edge.validate_non_negative("style border must be finite and non-negative")?;
        }
        self.gap
            .width
            .validate_non_negative("style gap.width must be finite and non-negative")?;
        self.gap
            .height
            .validate_non_negative("style gap.height must be finite and non-negative")?;

        if !self.flex_grow.is_finite() || self.flex_grow < 0.0 {
            return Err(SimError::InvalidUiStyle {
                reason: "style flex_grow must be finite and non-negative",
            });
        }
        if !self.flex_shrink.is_finite() || self.flex_shrink < 0.0 {
            return Err(SimError::InvalidUiStyle {
                reason: "style flex_shrink must be finite and non-negative",
            });
        }
        if let Some(ratio) = self.aspect_ratio {
            if !ratio.is_finite() || ratio <= 0.0 {
                return Err(SimError::InvalidUiStyle {
                    reason: "style aspect_ratio must be finite and positive",
                });
            }
        }

        for track in &self.grid_template_columns {
            track.validate()?;
        }
        for track in &self.grid_template_rows {
            track.validate()?;
        }
        for track in &self.grid_auto_columns {
            track.validate()?;
        }
        for track in &self.grid_auto_rows {
            track.validate()?;
        }
        self.grid_row.validate()?;
        self.grid_column.validate()?;

        Ok(())
    }

    /// Normalizes `-0.0` to `+0.0` on all float fields in-place.
    pub fn canonicalize(&mut self) {
        self.width.canonicalize();
        self.height.canonicalize();
        self.min_width.canonicalize();
        self.min_height.canonicalize();
        self.max_width.canonicalize();
        self.max_height.canonicalize();
        self.margin.left.canonicalize();
        self.margin.right.canonicalize();
        self.margin.top.canonicalize();
        self.margin.bottom.canonicalize();
        self.padding.left.canonicalize();
        self.padding.right.canonicalize();
        self.padding.top.canonicalize();
        self.padding.bottom.canonicalize();
        self.border.left.canonicalize();
        self.border.right.canonicalize();
        self.border.top.canonicalize();
        self.border.bottom.canonicalize();
        self.inset.left.canonicalize();
        self.inset.right.canonicalize();
        self.inset.top.canonicalize();
        self.inset.bottom.canonicalize();
        self.gap.width.canonicalize();
        self.gap.height.canonicalize();
        self.flex_grow = canonicalize_zero_f32(self.flex_grow);
        self.flex_shrink = canonicalize_zero_f32(self.flex_shrink);
        self.flex_basis.canonicalize();
        if let Some(r) = &mut self.aspect_ratio {
            *r = canonicalize_zero_f32(*r);
        }
        for track in &mut self.grid_template_columns {
            track.canonicalize();
        }
        for track in &mut self.grid_template_rows {
            track.canonicalize();
        }
        for track in &mut self.grid_auto_columns {
            track.canonicalize();
        }
        for track in &mut self.grid_auto_rows {
            track.canonicalize();
        }
    }

    /// Returns `true` if two [`UiStyleSpec`] values are bit-for-bit identical.
    pub fn eq_bitwise(&self, other: &Self) -> bool {
        self.display == other.display
            && self.position == other.position
            && self.flex_direction == other.flex_direction
            && self.flex_wrap == other.flex_wrap
            && self.justify_content == other.justify_content
            && self.align_items == other.align_items
            && self.align_self == other.align_self
            && self.align_content == other.align_content
            && self.width.eq_bitwise(other.width)
            && self.height.eq_bitwise(other.height)
            && self.min_width.eq_bitwise(other.min_width)
            && self.min_height.eq_bitwise(other.min_height)
            && self.max_width.eq_bitwise(other.max_width)
            && self.max_height.eq_bitwise(other.max_height)
            && edges_auto_eq_bitwise(self.margin, other.margin)
            && edges_lp_eq_bitwise(self.padding, other.padding)
            && edges_lp_eq_bitwise(self.border, other.border)
            && edges_auto_eq_bitwise(self.inset, other.inset)
            && self.gap.width.eq_bitwise(other.gap.width)
            && self.gap.height.eq_bitwise(other.gap.height)
            && self.flex_grow.to_bits() == other.flex_grow.to_bits()
            && self.flex_shrink.to_bits() == other.flex_shrink.to_bits()
            && self.flex_basis.eq_bitwise(other.flex_basis)
            && opt_f32_eq_bitwise(self.aspect_ratio, other.aspect_ratio)
            && self.overflow_x == other.overflow_x
            && self.overflow_y == other.overflow_y
            && self.grid_template_columns.len() == other.grid_template_columns.len()
            && self
                .grid_template_columns
                .iter()
                .zip(other.grid_template_columns.iter())
                .all(|(a, b)| a.eq_bitwise(b))
            && self.grid_template_rows.len() == other.grid_template_rows.len()
            && self
                .grid_template_rows
                .iter()
                .zip(other.grid_template_rows.iter())
                .all(|(a, b)| a.eq_bitwise(b))
            && self.grid_auto_columns.len() == other.grid_auto_columns.len()
            && self
                .grid_auto_columns
                .iter()
                .zip(other.grid_auto_columns.iter())
                .all(|(a, b)| a.eq_bitwise(*b))
            && self.grid_auto_rows.len() == other.grid_auto_rows.len()
            && self
                .grid_auto_rows
                .iter()
                .zip(other.grid_auto_rows.iter())
                .all(|(a, b)| a.eq_bitwise(*b))
            && self.grid_auto_flow == other.grid_auto_flow
            && self.grid_row == other.grid_row
            && self.grid_column == other.grid_column
    }

    /// Converts this declarative style specification into a `taffy::Style`.
    pub fn to_taffy_style(&self) -> taffy::Style {
        taffy::Style {
            display: self.display.to_taffy(),
            position: self.position.to_taffy(),
            overflow: taffy::Point {
                x: self.overflow_x.to_taffy(),
                y: self.overflow_y.to_taffy(),
            },
            size: taffy::Size {
                width: self.width.to_taffy(),
                height: self.height.to_taffy(),
            },
            min_size: taffy::Size {
                width: self.min_width.to_taffy(),
                height: self.min_height.to_taffy(),
            },
            max_size: taffy::Size {
                width: self.max_width.to_taffy(),
                height: self.max_height.to_taffy(),
            },
            aspect_ratio: self.aspect_ratio.map(canonicalize_zero_f32),
            margin: taffy::Rect {
                left: self.margin.left.to_taffy(),
                right: self.margin.right.to_taffy(),
                top: self.margin.top.to_taffy(),
                bottom: self.margin.bottom.to_taffy(),
            },
            padding: taffy::Rect {
                left: self.padding.left.to_taffy(),
                right: self.padding.right.to_taffy(),
                top: self.padding.top.to_taffy(),
                bottom: self.padding.bottom.to_taffy(),
            },
            border: taffy::Rect {
                left: self.border.left.to_taffy(),
                right: self.border.right.to_taffy(),
                top: self.border.top.to_taffy(),
                bottom: self.border.bottom.to_taffy(),
            },
            inset: taffy::Rect {
                left: self.inset.left.to_taffy(),
                right: self.inset.right.to_taffy(),
                top: self.inset.top.to_taffy(),
                bottom: self.inset.bottom.to_taffy(),
            },
            gap: taffy::Size {
                width: self.gap.width.to_taffy(),
                height: self.gap.height.to_taffy(),
            },
            align_items: self.align_items.map(UiAlignItems::to_taffy),
            align_self: self.align_self.map(UiAlignSelf::to_taffy),
            align_content: self.align_content.map(UiAlignContent::to_taffy),
            justify_content: self.justify_content.map(UiJustifyContent::to_taffy),
            flex_direction: self.flex_direction.to_taffy(),
            flex_wrap: self.flex_wrap.to_taffy(),
            flex_basis: self.flex_basis.to_taffy(),
            flex_grow: canonicalize_zero_f32(self.flex_grow),
            flex_shrink: canonicalize_zero_f32(self.flex_shrink),
            grid_template_columns: self
                .grid_template_columns
                .iter()
                .map(UiGridTrack::to_taffy)
                .collect(),
            grid_template_rows: self
                .grid_template_rows
                .iter()
                .map(UiGridTrack::to_taffy)
                .collect(),
            grid_auto_columns: self
                .grid_auto_columns
                .iter()
                .map(|t| t.to_taffy())
                .collect(),
            grid_auto_rows: self.grid_auto_rows.iter().map(|t| t.to_taffy()).collect(),
            grid_auto_flow: self.grid_auto_flow.to_taffy(),
            grid_row: self.grid_row.to_taffy(),
            grid_column: self.grid_column.to_taffy(),
            ..taffy::Style::DEFAULT
        }
    }

    /// Feeds canonical style properties into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_u8(self.display.discriminant_u8());
        hasher.update_u8(self.position.discriminant_u8());
        hasher.update_u8(self.flex_direction.discriminant_u8());
        hasher.update_u8(self.flex_wrap.discriminant_u8());
        hash_opt_u8(
            self.justify_content.map(UiJustifyContent::discriminant_u8),
            hasher,
        );
        hash_opt_u8(self.align_items.map(UiAlignItems::discriminant_u8), hasher);
        hash_opt_u8(self.align_self.map(UiAlignSelf::discriminant_u8), hasher);
        hash_opt_u8(
            self.align_content.map(UiAlignContent::discriminant_u8),
            hasher,
        );
        self.width.hash_state(hasher);
        self.height.hash_state(hasher);
        self.min_width.hash_state(hasher);
        self.min_height.hash_state(hasher);
        self.max_width.hash_state(hasher);
        self.max_height.hash_state(hasher);
        self.margin.left.hash_state(hasher);
        self.margin.right.hash_state(hasher);
        self.margin.top.hash_state(hasher);
        self.margin.bottom.hash_state(hasher);
        self.padding.left.hash_state(hasher);
        self.padding.right.hash_state(hasher);
        self.padding.top.hash_state(hasher);
        self.padding.bottom.hash_state(hasher);
        self.border.left.hash_state(hasher);
        self.border.right.hash_state(hasher);
        self.border.top.hash_state(hasher);
        self.border.bottom.hash_state(hasher);
        self.inset.left.hash_state(hasher);
        self.inset.right.hash_state(hasher);
        self.inset.top.hash_state(hasher);
        self.inset.bottom.hash_state(hasher);
        self.gap.width.hash_state(hasher);
        self.gap.height.hash_state(hasher);
        hasher.update_f32_canonical(self.flex_grow);
        hasher.update_f32_canonical(self.flex_shrink);
        self.flex_basis.hash_state(hasher);
        hash_opt_f32(self.aspect_ratio, hasher);
        hasher.update_u8(self.overflow_x.discriminant_u8());
        hasher.update_u8(self.overflow_y.discriminant_u8());
        hasher.update_u64(self.grid_template_columns.len() as u64);
        for track in &self.grid_template_columns {
            track.hash_state(hasher);
        }
        hasher.update_u64(self.grid_template_rows.len() as u64);
        for track in &self.grid_template_rows {
            track.hash_state(hasher);
        }
        hasher.update_u64(self.grid_auto_columns.len() as u64);
        for track in &self.grid_auto_columns {
            track.hash_state(hasher);
        }
        hasher.update_u64(self.grid_auto_rows.len() as u64);
        for track in &self.grid_auto_rows {
            track.hash_state(hasher);
        }
        hasher.update_u8(self.grid_auto_flow.discriminant_u8());
        self.grid_row.hash_state(hasher);
        self.grid_column.hash_state(hasher);
    }
}

fn opt_f32_eq_bitwise(a: Option<f32>, b: Option<f32>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

fn edges_lp_eq_bitwise(a: UiEdges<UiLengthPercent>, b: UiEdges<UiLengthPercent>) -> bool {
    a.left.eq_bitwise(b.left)
        && a.right.eq_bitwise(b.right)
        && a.top.eq_bitwise(b.top)
        && a.bottom.eq_bitwise(b.bottom)
}

fn edges_auto_eq_bitwise(a: UiEdges<UiLengthPercentAuto>, b: UiEdges<UiLengthPercentAuto>) -> bool {
    a.left.eq_bitwise(b.left)
        && a.right.eq_bitwise(b.right)
        && a.top.eq_bitwise(b.top)
        && a.bottom.eq_bitwise(b.bottom)
}

fn hash_opt_u8(v: Option<u8>, hasher: &mut StateHasher) {
    match v {
        None => hasher.update_bool(false),
        Some(x) => {
            hasher.update_bool(true);
            hasher.update_u8(x);
        }
    }
}

fn hash_opt_f32(v: Option<f32>, hasher: &mut StateHasher) {
    match v {
        None => hasher.update_bool(false),
        Some(x) => {
            hasher.update_bool(true);
            hasher.update_f32_canonical(x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const _: () = {
        const fn assert_send<T: Send>() {}
        assert_send::<UiDocument>();
        assert_send::<UiNodeSpec>();
        assert_send::<UiStyleSpec>();
        assert_send::<UiRect>();
    };

    #[test]
    fn ui_rect_canonicalizes_neg_zero_and_half_open_containment() {
        let r = UiRect::new(-0.0, -0.0, 100.0, 50.0, 3);
        assert_eq!(r.x.to_bits(), 0.0_f32.to_bits());
        assert_eq!(r.y.to_bits(), 0.0_f32.to_bits());
        assert!(!r.is_empty());
        assert_eq!(r.center(), [50.0, 25.0]);

        // Half-open boundary semantics: [0, 100) x [0, 50)
        assert!(r.contains_point(0.0, 0.0));
        assert!(r.contains_point(99.999, 49.999));
        assert!(!r.contains_point(100.0, 25.0));
        assert!(!r.contains_point(50.0, 50.0));
        assert!(!r.contains_point(-0.001, 10.0));
        assert!(!r.contains_point(f32::NAN, 10.0));
        assert!(!r.contains_point(10.0, f32::INFINITY));

        let empty = UiRect::new(10.0, 10.0, 0.0, 20.0, 1);
        assert!(empty.is_empty());
        assert!(!empty.contains_point(10.0, 15.0));
    }

    #[test]
    fn ui_rect_intersect_clamps_disjoint_and_preserves_z_index() {
        let a = UiRect::new(10.0, 20.0, 100.0, 80.0, 7);
        let b = UiRect::new(50.0, 40.0, 100.0, 100.0, 1);
        let overlap = a.intersect(&b);
        assert_eq!(overlap, UiRect::new(50.0, 40.0, 60.0, 60.0, 7));

        let disjoint = UiRect::new(200.0, 200.0, 50.0, 50.0, 2);
        let none = a.intersect(&disjoint);
        assert!(none.is_empty());
        assert_eq!(none.w.to_bits(), 0.0_f32.to_bits());
        assert_eq!(none.h.to_bits(), 0.0_f32.to_bits());
        assert_eq!(none.z_index, 7);
    }

    #[test]
    fn hash_ui_node_id_is_deterministic_blake3_le64() {
        let h1 = hash_ui_node_id("hud.health_bar");
        let h2 = hash_ui_node_id("hud.health_bar");
        let h3 = hash_ui_node_id("hud.mana_bar");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);

        let raw = blake3::hash(b"hud.health_bar");
        let expected = u64::from_le_bytes(raw.as_bytes()[0..8].try_into().unwrap());
        assert_eq!(h1, expected);
    }

    #[test]
    fn document_validation_rejects_invalid_inputs() {
        // Invalid JSON
        let err = UiDocument::from_json_str("{not valid json").unwrap_err();
        assert_eq!(err.code(), "SIM_INVALID_UI_JSON");

        // Empty ID
        let empty_id = UiDocument::new(UiNodeSpec::new(""));
        assert_eq!(
            empty_id.validate().unwrap_err().code(),
            "SIM_INVALID_UI_STYLE"
        );

        // Duplicate ID
        let mut root = UiNodeSpec::new("root");
        root.children.push(UiNodeSpec::new("btn"));
        root.children.push(UiNodeSpec::new("btn"));
        let dup = UiDocument::new(root);
        assert_eq!(
            dup.validate().unwrap_err(),
            SimError::DuplicateUiNodeId {
                id: "btn".to_owned()
            }
        );

        // Unknown focus neighbor
        let mut root = UiNodeSpec::new("root");
        root.focus_neighbors.down = Some("missing".to_owned());
        let bad_focus = UiDocument::new(root);
        assert_eq!(
            bad_focus.validate().unwrap_err(),
            SimError::UnknownUiNodeId {
                id: "missing".to_owned()
            }
        );

        // Exceeds MAX_UI_DEPTH (depth 0..=65 -> 66 nodes)
        let mut deepest = UiNodeSpec::new("n65");
        for i in (0..=MAX_UI_DEPTH).rev() {
            let mut parent = UiNodeSpec::new(format!("n{i}"));
            parent.children.push(deepest);
            deepest = parent;
        }
        let too_deep = UiDocument::new(deepest);
        assert_eq!(
            too_deep.validate().unwrap_err(),
            SimError::UiDepthExceeded {
                max_depth: MAX_UI_DEPTH
            }
        );

        // Invalid floats / negative ratios
        let mut bad_style = UiNodeSpec::new("root");
        bad_style.style.flex_grow = -1.0;
        assert_eq!(
            UiDocument::new(bad_style).validate().unwrap_err().code(),
            "SIM_INVALID_UI_STYLE"
        );

        let mut bad_aspect = UiNodeSpec::new("root");
        bad_aspect.style.aspect_ratio = Some(0.0);
        assert_eq!(
            UiDocument::new(bad_aspect).validate().unwrap_err().code(),
            "SIM_INVALID_UI_STYLE"
        );

        let mut bad_text = UiNodeSpec::new("root");
        bad_text.text = Some(UiTextSpec {
            content: "hi".to_owned(),
            font_size: -2.0,
            ..UiTextSpec::default()
        });
        assert_eq!(
            UiDocument::new(bad_text).validate().unwrap_err().code(),
            "SIM_INVALID_UI_STYLE"
        );

        let mut bad_nan = UiNodeSpec::new("root");
        bad_nan.style.width = UiDimension::Px(f32::NAN);
        assert_eq!(
            UiDocument::new(bad_nan).validate().unwrap_err().code(),
            "SIM_INVALID_UI_STYLE"
        );
    }

    #[test]
    fn canonical_json_round_trips_and_normalizes_neg_zero() {
        let mut root_a = UiNodeSpec::new("root");
        root_a.style.flex_grow = -0.0;
        root_a.style.width = UiDimension::Px(1280.0);
        root_a.style.height = UiDimension::Px(720.0);

        let mut root_b = UiNodeSpec::new("root");
        root_b.style.flex_grow = 0.0;
        root_b.style.width = UiDimension::Px(1280.0);
        root_b.style.height = UiDimension::Px(720.0);

        let json_a = UiDocument::new(root_a).to_canonical_json().unwrap();
        let json_b = UiDocument::new(root_b).to_canonical_json().unwrap();
        assert_eq!(json_a, json_b);

        let parsed = UiDocument::from_json_str(&json_a).unwrap();
        assert_eq!(parsed.to_canonical_json().unwrap(), json_a);
    }

    fn build_nested_styled_json(max_depth: usize) -> String {
        let mut node = UiNodeSpec::new(format!("n{max_depth}"));
        node.style.width = UiDimension::Px(32.0);
        node.style.margin = UiEdges::all(UiLengthPercentAuto::Px(2.0));
        for depth in (0..max_depth).rev() {
            let mut parent = UiNodeSpec::new(format!("n{depth}"));
            parent.style.display = UiDisplay::Flex;
            parent.style.padding = UiEdges::all(UiLengthPercent::Px(1.0));
            parent.children.push(node);
            node = parent;
        }
        serde_json::to_string(&UiDocument::new(node)).unwrap()
    }

    #[test]
    fn from_json_str_accepts_max_ui_depth_with_styles() {
        let json = build_nested_styled_json(MAX_UI_DEPTH);
        let doc = UiDocument::from_json_str(&json).expect(
            "depth-64 styled UI tree must parse without hitting serde_json's 128-level cap",
        );
        assert_eq!(doc.root.id, "n0");
    }

    #[test]
    fn from_json_str_rejects_depth_65_with_ui_depth_exceeded() {
        let json = build_nested_styled_json(MAX_UI_DEPTH + 1);
        let err = UiDocument::from_json_str(&json).unwrap_err();
        assert_eq!(
            err,
            SimError::UiDepthExceeded {
                max_depth: MAX_UI_DEPTH
            }
        );
        assert_eq!(err.code(), "SIM_UI_DEPTH_EXCEEDED");
    }

    #[test]
    fn from_json_str_rejects_adversarial_500_level_json_without_stack_overflow() {
        let mut adversarial = String::with_capacity(1024);
        for _ in 0..500 {
            adversarial.push_str(r#"{"a":"#);
        }
        adversarial.push_str("null");
        for _ in 0..500 {
            adversarial.push('}');
        }

        let err = UiDocument::from_json_str(&adversarial).unwrap_err();
        assert_eq!(
            err,
            SimError::UiDepthExceeded {
                max_depth: MAX_UI_DEPTH
            }
        );
        assert_eq!(err.code(), "SIM_UI_DEPTH_EXCEEDED");
    }

    #[test]
    fn from_json_str_ignores_braces_in_strings_and_rejects_trailing_garbage() {
        let mut root = UiNodeSpec::new("root");
        let many_braces = format!(
            "{}\\\"\\\\{}",
            "{".repeat(MAX_JSON_BRACKET_DEPTH + 50),
            "}".repeat(MAX_JSON_BRACKET_DEPTH + 50)
        );
        root.text = Some(UiTextSpec::new(many_braces));
        let json = UiDocument::new(root).to_canonical_json().unwrap();
        assert!(UiDocument::from_json_str(&json).is_ok());

        let with_trailing = format!("{json} trailing");
        let err = UiDocument::from_json_str(&with_trailing).unwrap_err();
        assert_eq!(err.code(), "SIM_INVALID_UI_JSON");
    }
}
