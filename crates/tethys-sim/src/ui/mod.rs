//! Deterministic headless UI layout engine for the Simulation Plane.
//!
//! Provides:
//! - Canonical POD [`UiRect`], dense pre-order [`UiNodeIndex`], deterministic BLAKE3-LE node ID
//!   hashing ([`hash_ui_node_id`]), and validated declarative `ui/*.ui.json` schema types
//!   ([`UiDocument`], [`UiNodeSpec`], [`UiStyleSpec`], [`UiTextSpec`]).
//! - Pluggable pure-Rust text measurement ([`TextMetricsProvider`],
//!   [`DeterministicMonospaceMetrics`]).
//! - Incremental `taffy`-backed layout resolution with rounding disabled, ancestor visibility and
//!   clip propagation, modal tracking, canonical state hashing, and bit-exact rollback snapshots
//!   ([`UiTree`], [`UiNodeRecord`], [`UiTreeSnapshot`]).

pub mod layout;
pub mod schema;
pub mod text_metrics;

pub use layout::{
    DEFAULT_UI_VIEWPORT_HEIGHT, DEFAULT_UI_VIEWPORT_WIDTH, UiNodeRecord, UiTree, UiTreeSnapshot,
};
pub use schema::{
    FocusDirection, FocusNeighborsSpec, MAX_UI_DEPTH, UI_SCHEMA_VERSION, UiAlignContent,
    UiAlignItems, UiAlignSelf, UiDimension, UiDisplay, UiDocument, UiEdges, UiFlexDirection,
    UiFlexWrap, UiGridAutoFlow, UiGridLine, UiGridPlacement, UiGridTrack, UiGridTrackRepetition,
    UiGridTrackSize, UiJustifyContent, UiLengthPercent, UiLengthPercentAuto, UiMaxTrackSize,
    UiMinTrackSize, UiNodeIndex, UiNodeSpec, UiOverflow, UiPosition, UiRect, UiSize, UiStyleSpec,
    UiTextSpec, hash_ui_node_id,
};
pub use text_metrics::{
    DEFAULT_MONOSPACE_ADVANCE_RATIO, DEFAULT_MONOSPACE_LINE_HEIGHT_RATIO,
    DeterministicMonospaceMetrics, TextMetricsProvider,
};
