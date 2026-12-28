//! Deterministic headless UI layout engine and causal input router for the Simulation Plane.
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
//! - Deterministic input frames, `BTreeMap`-backed action bindings, pointer hit-testing,
//!   keyboard/gamepad focus navigation, modal focus trapping with held-input disarm,
//!   press-release pointer symmetry, and Open-Argus causal [`InputTrace`] emission
//!   ([`UiInputRouter`], [`UiRouterSnapshot`], [`ArgusUiStageTrace`]).

pub mod input;
pub mod layout;
pub mod router;
pub mod schema;
pub mod script_input;
pub mod text_metrics;

pub use input::{
    ACTION_POINTER_MIDDLE, ACTION_POINTER_MOVE, ACTION_POINTER_PRIMARY, ACTION_POINTER_SECONDARY,
    ACTION_UI_CANCEL, ACTION_UI_CONFIRM, ACTION_UI_DOWN, ACTION_UI_LEFT, ACTION_UI_NEXT,
    ACTION_UI_PREV, ACTION_UI_RIGHT, ACTION_UI_UP, ARGUS_UI_TAFFY_STAGE, ArgusUiStageTrace,
    GamepadButton, GameplayInputEvent, GameplayInputFrame, InputActionMap, InputButtonState,
    InputEvent, InputTrace, InputTraceOutcome, KeyCode, PointerButton, TickInputFrame, UiHitInfo,
    UiInputKind, UiInteractionEvent, is_canonical_ui_action,
};
pub use layout::{
    DEFAULT_UI_VIEWPORT_HEIGHT, DEFAULT_UI_VIEWPORT_WIDTH, UiNodeRecord, UiTree, UiTreeSnapshot,
};
pub use router::{UiInputRouter, UiRouterSnapshot, canonical_focus_score_bits};
pub use schema::{
    FocusDirection, FocusNeighborsSpec, MAX_UI_DEPTH, UI_SCHEMA_VERSION, UiAlignContent,
    UiAlignItems, UiAlignSelf, UiDimension, UiDisplay, UiDocument, UiEdges, UiFlexDirection,
    UiFlexWrap, UiGridAutoFlow, UiGridLine, UiGridPlacement, UiGridTrack, UiGridTrackRepetition,
    UiGridTrackSize, UiJustifyContent, UiLengthPercent, UiLengthPercentAuto, UiMaxTrackSize,
    UiMinTrackSize, UiNodeIndex, UiNodeSpec, UiOverflow, UiPosition, UiRect, UiSize, UiStyleSpec,
    UiTextSpec, hash_ui_node_id,
};
pub use script_input::ScriptInputState;
pub use text_metrics::{
    DEFAULT_MONOSPACE_ADVANCE_RATIO, DEFAULT_MONOSPACE_LINE_HEIGHT_RATIO,
    DeterministicMonospaceMetrics, TextMetricsProvider,
};
