//! Deterministic fixed-timestep simulation loop, spatial components, and physics foundations
//! for the Tethys Simulation Plane.
//!
//! `tethys-sim` provides:
//! - Structured simulation error types ([`SimError`], [`SimResult`]).
//! - Canonical plain-old-data (`bytemuck::Pod`) spatial, physics, and character-controller
//!   components, singleton resources, and pairwise collision events.
//! - A deterministic 9-phase [`FixedMainSchedule`] with cycle-first Kahn dependency validation.
//! - A cached topological [`HierarchyCache`] for allocation-amortized `Transform3D` ->
//!   `GlobalTransform3D` propagation.
//! - Frozen-prefix `Arc`-shared static collider sets ([`StaticColliderSet2D`],
//!   [`StaticColliderSet3D`]), dual `rapier2d` / `rapier3d` deterministic physics backends
//!   ([`PhysicsBackend2D`], [`PhysicsBackend3D`], [`PhysicsWorld`]), and exact-generation
//!   `.clone_from(...)` rollback pools ([`PhysicsSnapshotPool`]).
//! - The 9-phase [`SimWorld`] simulation facade with paired ECS + Physics + UI rollback checkpoints.
//! - Deterministic headless Flexbox/Grid/Block UI layout ([`ui::UiTree`], [`ui::UiRect`]),
//!   causal input routing ([`ui::UiInputRouter`], [`ui::InputActionMap`], [`ui::InputTrace`]),
//!   and 32-byte POD [`UiInputTraceEvent`] emission.

#![deny(missing_docs)]

pub mod anim;
pub mod audio;
pub mod character;
pub mod components;
pub mod error;
pub mod hierarchy;
pub mod nav;
pub mod physics;
pub mod resync;
pub mod schedule;
pub mod sim_world;
pub mod ui;

pub use anim::{
    AnimChannel, AnimClip, AnimInterpolation, AnimLibrary, AnimLibraryBuilder, AnimMarker,
    AnimTargetProperty, Q16_ONE, SimAnimChannel, SimAnimInterpolation, SimAnimMarker,
    SimAnimProperty, SimJoint, SimJointIbmInput, SimSkeleton, SocketChain, socket_world_transform,
    step_animation_tick,
};
pub use audio::{
    AUDIO_BUS_MASTER, AUDIO_BUS_MUSIC, AUDIO_BUS_SFX, AUDIO_BUS_UI, AUDIO_CMD_EVENT_ID, AudioBus,
    AudioCmd, AudioCmdFlags, SoundTag, normalize_lexical_asset_id, sound_cue_id,
    sound_handle_for_asset_id, sound_handle_from_cue_id,
};
pub use character::{
    CharacterMoveResult2D, CharacterMoveResult3D, MAX_SLIDE_ITERS, MIN_CONTACT_SKIN,
    solve_character_move_2d, solve_character_move_3d, sort_character_collision_events,
};
pub use components::{
    ANIM_PLAYER_FLAG_FINISHED, ANIM_PLAYER_FLAG_LOOP, ANIM_PLAYER_FLAG_PLAYING, AnimEvent,
    AnimPlayer, CAMERA3D_FLAG_ACTIVE, Camera3D, CharacterCollisionEvent, CharacterController2D,
    CharacterController2DFlags, CharacterController3D, CharacterController3DFlags, Collider,
    ColliderFlags, ColliderShapeKind, CollisionEvent, CollisionEventFlags, CollisionEventKind,
    DEFAULT_MAX_SLOPE_CLIMB_COS, DEFAULT_MIN_SLOPE_SLIDE_COS, FlipbookState, GlobalTransform3D,
    MAX_ATTACH_DEPTH, MAX_LOOPS_PER_TICK, NavAgent, NavAgentFlags, POINT_LIGHT_FLAG_ACTIVE, Parent,
    PhysicsPlane, PointLight, RigidBody, RigidBodyFlags, RigidBodyType, SKELETAL_ANIM_FLAG_LOOP,
    SOCKET_ATTACH_FLAG_ACTIVE, SimClock, SkeletalAnimState, SocketAttach, Transform3D,
    UI_TRACE_NODE_NONE, UI_TRACE_OUTCOME_CONSUMED, UI_TRACE_OUTCOME_PASS_THROUGH,
    UiInputTraceEvent, WorldProfile, WorldProfileConfig, anim_clip_id, anim_event_id,
    anim_socket_id, flipbook_clip_id, register_sim_defaults,
};
pub use error::{SimError, SimResult};
pub use hierarchy::{HierarchyCache, HierarchyNode};
pub use nav::{
    AStarKey, AStarSearchOutcome, AgentNavState, DEFAULT_MAX_EXPANDED_NODES, NavGrid2D,
    NavGrid2DConfig, NavMesh3D, NavMesh3DConfig, NavPathResult, NavPoly3D, NavPortal3D,
    NavPortalEdge, NavQueryConfig, NavRuntimeState, NavWorld, TARGET_DIRTY_EPSILON,
    float_to_ordered_u32, run_astar, step_navigation_tick, string_pull_3d,
};
pub use physics::{
    PhysicsBackend2D, PhysicsBackend3D, PhysicsSnapshotPool, PhysicsSnapshotPool2D,
    PhysicsSnapshotPool3D, PhysicsSnapshotSlot2D, PhysicsSnapshotSlot3D, PhysicsWorld, Rotation2D,
    StaticColliderEntry2D, StaticColliderEntry3D, StaticColliderSet2D, StaticColliderSet2DBuilder,
    StaticColliderSet3D, StaticColliderSet3DBuilder, StaticColliderSpec2D, StaticColliderSpec3D,
    StaticColliders, decode_entity_user_data, decompose_quat_2d, encode_entity_user_data,
    recompose_quat_2d, unit_complex_to_twist_quat,
};
pub use resync::{RESYNC_SNAPSHOT_MAGIC, RESYNC_SNAPSHOT_VERSION};
pub use schedule::{FixedMainSchedule, FixedMainScheduleBuilder, FnSystem, SimPhase, SimSystem};
pub use sim_world::{SimWorld, SimWorldBuilder};
pub use ui::{
    ACTION_POINTER_MIDDLE, ACTION_POINTER_MOVE, ACTION_POINTER_PRIMARY, ACTION_POINTER_SECONDARY,
    ACTION_UI_CANCEL, ACTION_UI_CONFIRM, ACTION_UI_DOWN, ACTION_UI_LEFT, ACTION_UI_NEXT,
    ACTION_UI_PREV, ACTION_UI_RIGHT, ACTION_UI_UP, ARGUS_UI_TAFFY_STAGE, ArgusUiStageTrace,
    DEFAULT_MONOSPACE_ADVANCE_RATIO, DEFAULT_MONOSPACE_LINE_HEIGHT_RATIO,
    DEFAULT_UI_VIEWPORT_HEIGHT, DEFAULT_UI_VIEWPORT_WIDTH, DeterministicMonospaceMetrics,
    FocusDirection, FocusNeighborsSpec, GamepadButton, GameplayInputEvent, GameplayInputFrame,
    InputActionMap, InputButtonState, InputEvent, InputTrace, InputTraceOutcome, KeyCode,
    MAX_UI_DEPTH, PointerButton, ScriptInputState, TextMetricsProvider, TickInputFrame,
    UI_SCHEMA_VERSION, UiAlignContent, UiAlignItems, UiAlignSelf, UiDimension, UiDisplay,
    UiDocument, UiEdges, UiFlexDirection, UiFlexWrap, UiGridAutoFlow, UiGridLine, UiGridPlacement,
    UiGridTrack, UiGridTrackRepetition, UiGridTrackSize, UiHitInfo, UiInputKind, UiInputRouter,
    UiInteractionEvent, UiJustifyContent, UiLengthPercent, UiLengthPercentAuto, UiMaxTrackSize,
    UiMinTrackSize, UiNodeIndex, UiNodeRecord, UiNodeSpec, UiOverflow, UiPosition, UiRect,
    UiRouterSnapshot, UiSize, UiStyleSpec, UiTextSpec, UiTree, UiTreeSnapshot,
    canonical_focus_score_bits, hash_ui_node_id, is_canonical_ui_action,
};
