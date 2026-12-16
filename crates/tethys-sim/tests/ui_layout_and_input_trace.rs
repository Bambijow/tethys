//! Comprehensive headless acceptance, determinism, rollback, parallel `rayon`,
//! and Rev 1 edge-case integration tests for deterministic UI layout (`UiTree`)
//! and causal input routing (`UiInputRouter` + `SimWorld`).

use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use tethys_core::StateHasher;
use tethys_sim::{
    FixedMainScheduleBuilder, FnSystem, FocusNeighborsSpec, GamepadButton, InputActionMap,
    InputTrace, InputTraceOutcome, KeyCode, MAX_UI_DEPTH, PointerButton, SimError, SimPhase,
    SimWorld, TextMetricsProvider, TickInputFrame, UI_TRACE_NODE_NONE, UI_TRACE_OUTCOME_CONSUMED,
    UI_TRACE_OUTCOME_PASS_THROUGH, UiDimension, UiDisplay, UiDocument, UiEdges, UiFlexDirection,
    UiGridTrack, UiGridTrackSize, UiInputKind, UiInputTraceEvent, UiInteractionEvent,
    UiLengthPercent, UiLengthPercentAuto, UiMaxTrackSize, UiMinTrackSize, UiNodeSpec, UiOverflow,
    UiPosition, UiRect, UiSize, UiTextSpec, canonical_focus_score_bits, hash_ui_node_id,
};

const NEG_ZERO_BITS: u32 = (-0.0_f32).to_bits();

fn assert_rect_canonical_no_neg_zero(rect: UiRect, label: &str) {
    assert!(rect.x.is_finite(), "{label}: x not finite");
    assert!(rect.y.is_finite(), "{label}: y not finite");
    assert!(rect.w.is_finite(), "{label}: w not finite");
    assert!(rect.h.is_finite(), "{label}: h not finite");
    assert_ne!(rect.x.to_bits(), NEG_ZERO_BITS, "{label}: x is -0.0");
    assert_ne!(rect.y.to_bits(), NEG_ZERO_BITS, "{label}: y is -0.0");
    assert_ne!(rect.w.to_bits(), NEG_ZERO_BITS, "{label}: w is -0.0");
    assert_ne!(rect.h.to_bits(), NEG_ZERO_BITS, "{label}: h is -0.0");
}

fn rect_bits(rect: UiRect) -> (u32, u32, u32, u32, i32) {
    (
        rect.x.to_bits(),
        rect.y.to_bits(),
        rect.w.to_bits(),
        rect.h.to_bits(),
        rect.z_index,
    )
}

fn rect_center(rect: UiRect) -> [f32; 2] {
    [rect.x + rect.w * 0.5, rect.y + rect.h * 0.5]
}

// =============================================================================
// 1. AC1: PauseModal pointer & gamepad consumed + blocks gameplay
// =============================================================================

#[test]
fn ac1_pause_modal_pointer_and_gamepad_consumed_and_blocks_gameplay() {
    let ui_json = r#"{
        "schema_version": 1,
        "root": {
            "id": "Root",
            "style": {
                "width": { "px": 1280.0 },
                "height": { "px": 720.0 }
            },
            "children": [
                {
                    "id": "HudBar",
                    "z_index": 10,
                    "style": {
                        "position": "absolute",
                        "inset": {
                            "left": { "px": 16.0 },
                            "top": { "px": 16.0 },
                            "right": "auto",
                            "bottom": "auto"
                        },
                        "width": { "px": 240.0 },
                        "height": { "px": 48.0 }
                    },
                    "children": [
                        {
                            "id": "HudPauseBtn",
                            "interactive": true,
                            "focusable": true,
                            "style": {
                                "width": { "px": 120.0 },
                                "height": { "px": 40.0 }
                            }
                        }
                    ]
                },
                {
                    "id": "PauseModal",
                    "z_index": 100,
                    "visible": true,
                    "interactive": true,
                    "modal": true,
                    "style": {
                        "position": "absolute",
                        "flex_direction": "column",
                        "inset": {
                            "left": { "px": 300.0 },
                            "top": { "px": 160.0 },
                            "right": "auto",
                            "bottom": "auto"
                        },
                        "width": { "px": 400.0 },
                        "height": { "px": 300.0 },
                        "padding": {
                            "left": { "px": 20.0 },
                            "right": { "px": 20.0 },
                            "top": { "px": 20.0 },
                            "bottom": { "px": 20.0 }
                        }
                    },
                    "children": [
                        {
                            "id": "ResumeButton",
                            "interactive": true,
                            "focusable": false,
                            "style": {
                                "width": { "px": 160.0 },
                                "height": { "px": 40.0 }
                            }
                        },
                        {
                            "id": "QuitButton",
                            "interactive": true,
                            "focusable": false,
                            "style": {
                                "width": { "px": 160.0 },
                                "height": { "px": 40.0 }
                            }
                        }
                    ]
                }
            ]
        }
    }"#;

    let observed_pod_traces: Arc<Mutex<Vec<UiInputTraceEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let observed_clone = Arc::clone(&observed_pod_traces);

    let mut sched_builder = FixedMainScheduleBuilder::new();
    sched_builder.add_system(
        SimPhase::ScriptPrePhysics,
        FnSystem::new("observe_ui_input_trace_events", move |world| {
            let events: Vec<UiInputTraceEvent> = world
                .events::<UiInputTraceEvent>()?
                .iter_current()
                .copied()
                .collect();
            observed_clone.lock().unwrap().extend(events);
            Ok(())
        }),
    );
    let schedule = sched_builder.build().unwrap();

    let mut action_map = InputActionMap::default();
    action_map.bind_gamepad(GamepadButton::South, "jump");

    let mut sim = SimWorld::builder()
        .ui_viewport(1280.0, 720.0)
        .ui_json(ui_json)
        .input_action_map(action_map)
        .schedule(schedule)
        .build()
        .unwrap();

    // Verify child buttons omitted explicit z_index and inherited 100 from PauseModal.
    let modal_rect = sim.ui_rect("PauseModal").unwrap();
    let resume_rect = sim.ui_rect("ResumeButton").unwrap();
    let quit_rect = sim.ui_rect("QuitButton").unwrap();
    assert_eq!(modal_rect.z_index, 100);
    assert_eq!(resume_rect.z_index, 100);
    assert_eq!(quit_rect.z_index, 100);

    // Click inside PauseModal's own panel area (below ResumeButton and QuitButton).
    let modal_panel_click = [modal_rect.x + 300.0, modal_rect.y + 240.0];
    assert!(modal_rect.contains_point(modal_panel_click[0], modal_panel_click[1]));
    assert!(!resume_rect.contains_point(modal_panel_click[0], modal_panel_click[1]));
    assert!(!quit_rect.contains_point(modal_panel_click[0], modal_panel_click[1]));

    // Tick 0: Pointer click on PauseModal -> consumed by PauseModal, z_index=100, gameplay blocked.
    sim.stage_input_frame(
        TickInputFrame::new(0).pointer_down(PointerButton::Primary, modal_panel_click),
    );
    assert_eq!(sim.step().unwrap(), 1);

    assert_eq!(sim.ui_traces().len(), 1);
    let ptr_trace = &sim.ui_traces()[0];
    assert_eq!(
        ptr_trace.outcome,
        InputTraceOutcome::ConsumedBy {
            node_id: "PauseModal".to_owned(),
            z_index: 100,
        }
    );
    assert_eq!(
        ptr_trace.outcome.to_string(),
        "ConsumedBy: PauseModal, z_index=100"
    );
    assert!(
        ptr_trace
            .to_summary_string()
            .ends_with("-> ConsumedBy: PauseModal, z_index=100")
    );
    assert_eq!(
        serde_json::to_value(ptr_trace.to_argus_stage()).unwrap(),
        serde_json::json!({
            "stage": "ui_taffy",
            "result": "consumed",
            "consumed_by": "PauseModal",
            "z_index": 100
        })
    );

    let pause_modal_idx = sim.ui_tree().index_of("PauseModal").unwrap().0;
    let pod_events: Vec<UiInputTraceEvent> = sim
        .world()
        .events::<UiInputTraceEvent>()
        .unwrap()
        .iter_current()
        .copied()
        .collect();
    assert_eq!(pod_events.len(), 1);
    assert_eq!(pod_events[0].outcome, UI_TRACE_OUTCOME_CONSUMED);
    assert_eq!(pod_events[0].z_index, 100);
    assert_eq!(pod_events[0].node_id_hash, hash_ui_node_id("PauseModal"));
    assert_eq!(pod_events[0].node_index, pause_modal_idx);
    assert_eq!(pod_events[0].input_kind, UiInputKind::PointerButton.as_u8());
    assert_eq!(pod_events[0]._pad, [0; 6]);
    assert!(sim.gameplay_inputs().events.is_empty());

    // Confirm ScriptPrePhysics observer saw the exact POD trace event.
    {
        let obs = observed_pod_traces.lock().unwrap();
        assert_eq!(obs.len(), 1);
        assert_eq!(obs[0], pod_events[0]);
    }

    // Tick 1: Gamepad South ("jump") while PauseModal is active (non-focusable fallback) ->
    // consumed by PauseModal, z_index=100, blocks "jump" from gameplay_inputs().
    assert_eq!(sim.ui_router().focused_node(), None);
    sim.stage_input_frame(TickInputFrame::new(1).gamepad_down(0, GamepadButton::South));
    assert_eq!(sim.step().unwrap(), 2);

    assert_eq!(sim.ui_traces().len(), 1);
    let gp_trace = &sim.ui_traces()[0];
    assert_eq!(gp_trace.action, "jump");
    assert_eq!(
        gp_trace.outcome,
        InputTraceOutcome::ConsumedBy {
            node_id: "PauseModal".to_owned(),
            z_index: 100,
        }
    );
    assert_eq!(
        gp_trace.outcome.to_string(),
        "ConsumedBy: PauseModal, z_index=100"
    );
    assert_eq!(
        serde_json::to_value(gp_trace.to_argus_stage()).unwrap(),
        serde_json::json!({
            "stage": "ui_taffy",
            "result": "consumed",
            "consumed_by": "PauseModal",
            "z_index": 100
        })
    );
    assert!(sim.gameplay_inputs().events.is_empty());

    let gp_pod: Vec<UiInputTraceEvent> = sim
        .world()
        .events::<UiInputTraceEvent>()
        .unwrap()
        .iter_current()
        .copied()
        .collect();
    assert_eq!(gp_pod.len(), 1);
    assert_eq!(gp_pod[0].outcome, UI_TRACE_OUTCOME_CONSUMED);
    assert_eq!(gp_pod[0].z_index, 100);
    assert_eq!(gp_pod[0].node_id_hash, hash_ui_node_id("PauseModal"));
    assert_eq!(gp_pod[0].input_kind, UiInputKind::GamepadButton.as_u8());
    assert_eq!(gp_pod[0]._pad, [0; 6]);

    // Hide PauseModal and step a tick to resolve layout and clear active modal.
    sim.ui_tree_mut().set_visible("PauseModal", false).unwrap();
    assert_eq!(sim.step().unwrap(), 3);
    assert_eq!(sim.ui_tree().active_modal(), None);

    // Tick 3: Pointer click on empty viewport + Gamepad South ("jump") -> both PassThrough,
    // and "jump" propagates to gameplay_inputs()!
    let empty_viewport_pos = [1100.0, 650.0];
    sim.stage_input_frame(
        TickInputFrame::new(3)
            .pointer_down(PointerButton::Primary, empty_viewport_pos)
            .gamepad_down(0, GamepadButton::South),
    );
    assert_eq!(sim.step().unwrap(), 4);

    assert_eq!(sim.ui_traces().len(), 2);
    assert_eq!(sim.ui_traces()[0].outcome, InputTraceOutcome::PassThrough);
    assert_eq!(sim.ui_traces()[0].outcome.to_string(), "PassThrough");
    assert_eq!(
        serde_json::to_value(sim.ui_traces()[0].to_argus_stage()).unwrap(),
        serde_json::json!({
            "stage": "ui_taffy",
            "result": "pass_through",
            "top_hit": {
                "node_id": "Root",
                "z_index": 0
            }
        })
    );

    assert_eq!(sim.ui_traces()[1].outcome, InputTraceOutcome::PassThrough);
    assert_eq!(sim.ui_traces()[1].outcome.to_string(), "PassThrough");
    assert_eq!(
        serde_json::to_value(sim.ui_traces()[1].to_argus_stage()).unwrap(),
        serde_json::json!({
            "stage": "ui_taffy",
            "result": "pass_through",
            "top_hit": null
        })
    );

    let pass_pods: Vec<UiInputTraceEvent> = sim
        .world()
        .events::<UiInputTraceEvent>()
        .unwrap()
        .iter_current()
        .copied()
        .collect();
    assert_eq!(pass_pods.len(), 2);
    for ev in &pass_pods {
        assert_eq!(ev.outcome, UI_TRACE_OUTCOME_PASS_THROUGH);
        assert_eq!(ev.node_id_hash, 0);
        assert_eq!(ev.node_index, UI_TRACE_NODE_NONE);
        assert_eq!(ev.z_index, 0);
        assert_eq!(ev._pad, [0; 6]);
    }

    assert_eq!(sim.gameplay_inputs().events.len(), 2);
    assert!(sim.gameplay_inputs().has_pressed_action("jump"));
    assert!(sim.ui_router().is_action_held("jump"));

    // ScriptPrePhysics observer accumulated all 4 routed trace events across the test.
    assert_eq!(observed_pod_traces.lock().unwrap().len(), 4);
}

// =============================================================================
// 2. AC2: Tick-0 pre-step hash, unrounded fractional layout, rollback cache
//    parity, and 32 parallel rayon SimWorlds
// =============================================================================

fn build_ac2_document() -> UiDocument {
    let mut root = UiNodeSpec::new("Root");
    root.style.display = UiDisplay::Flex;
    root.style.flex_direction = UiFlexDirection::Column;
    root.style.width = UiDimension::Px(300.0);
    root.style.height = UiDimension::Px(400.0);

    // 100.0px wide CSS Grid with 3 equal 1fr columns -> 100.0 / 3.0 = 33.333332 unrounded!
    let mut grid = UiNodeSpec::new("FractionalGrid");
    grid.style.display = UiDisplay::Grid;
    grid.style.width = UiDimension::Px(100.0);
    grid.style.height = UiDimension::Px(60.0);
    grid.style.grid_template_columns = vec![
        UiGridTrack::Single(UiGridTrackSize::MinMax {
            min: UiMinTrackSize::Px(0.0),
            max: UiMaxTrackSize::Fr(1.0),
        }),
        UiGridTrack::Single(UiGridTrackSize::MinMax {
            min: UiMinTrackSize::Px(0.0),
            max: UiMaxTrackSize::Fr(1.0),
        }),
        UiGridTrack::Single(UiGridTrackSize::MinMax {
            min: UiMinTrackSize::Px(0.0),
            max: UiMaxTrackSize::Fr(1.0),
        }),
    ];
    for i in 0..3 {
        let mut cell = UiNodeSpec::new(format!("GridCell{i}"));
        cell.interactive = true;
        cell.focusable = true;
        cell.style.height = UiDimension::Px(60.0);
        grid.children.push(cell);
    }

    // Wrapped text container (140px max width so text wraps across multiple lines).
    let mut text_box = UiNodeSpec::new("TextPanel");
    text_box.style.display = UiDisplay::Flex;
    text_box.style.width = UiDimension::Px(140.0);
    let mut label = UiNodeSpec::new("WrappedLabel");
    label.text = Some(UiTextSpec {
        content: "Deterministic headless simulation text wrapping check".to_owned(),
        font_size: 16.0,
        line_height_ratio: None,
        advance_ratio: None,
        wrap: true,
    });
    text_box.children.push(label);

    // Toggleable modal overlay.
    let mut modal = UiNodeSpec::new("OverlayModal");
    modal.z_index = Some(50);
    modal.visible = false;
    modal.interactive = true;
    modal.modal = true;
    modal.style.position = UiPosition::Absolute;
    modal.style.inset = UiEdges {
        left: UiLengthPercentAuto::Px(40.0),
        top: UiLengthPercentAuto::Px(80.0),
        right: UiLengthPercentAuto::Auto,
        bottom: UiLengthPercentAuto::Auto,
    };
    modal.style.width = UiDimension::Px(200.0);
    modal.style.height = UiDimension::Px(120.0);
    let mut modal_btn = UiNodeSpec::new("ModalOkBtn");
    modal_btn.interactive = true;
    modal_btn.focusable = true;
    modal_btn.style.width = UiDimension::Px(100.0);
    modal_btn.style.height = UiDimension::Px(40.0);
    modal.children.push(modal_btn);

    root.children.push(grid);
    root.children.push(text_box);
    root.children.push(modal);
    UiDocument::new(root)
}

fn build_ac2_world() -> SimWorld {
    let mut action_map = InputActionMap::default();
    action_map.bind_key(KeyCode::Space, "jump");

    SimWorld::builder()
        .seed(0xAC02_2026)
        .checkpoint_slots(4)
        .ui_viewport(300.0, 400.0)
        .ui_document(build_ac2_document())
        .input_action_map(action_map)
        .build()
        .unwrap()
}

fn execute_ac2_tick(sim: &mut SimWorld, tick: u64) {
    match tick {
        // Focus navigation via Tab & ArrowRight on grid cells.
        2 => sim.stage_input_frame(TickInputFrame::new(tick).key_down(KeyCode::Tab)),
        5 => sim.stage_input_frame(TickInputFrame::new(tick).key_down(KeyCode::ArrowRight)),
        // Text content mutation -> must trigger layout resolve and change measured rect.
        12 => {
            sim.ui_tree_mut()
                .set_text(
                    "WrappedLabel",
                    Some(UiTextSpec {
                        content: "Short".to_owned(),
                        font_size: 16.0,
                        line_height_ratio: None,
                        advance_ratio: None,
                        wrap: true,
                    }),
                )
                .unwrap();
        }
        // Font size mutation -> must trigger layout resolve and grow measured rect.
        20 => {
            sim.ui_tree_mut()
                .set_font_size("WrappedLabel", 28.0)
                .unwrap();
        }
        // Open modal + route gameplay input (consumed by modal).
        28 => {
            sim.ui_tree_mut().set_visible("OverlayModal", true).unwrap();
            sim.stage_input_frame(TickInputFrame::new(tick).key_down(KeyCode::Space));
        }
        // Click ModalOkBtn while modal is open.
        34 => {
            let center = rect_center(sim.ui_rect("ModalOkBtn").unwrap());
            sim.stage_input_frame(
                TickInputFrame::new(tick)
                    .pointer_down(PointerButton::Primary, center)
                    .pointer_up(PointerButton::Primary, center),
            );
        }
        // Close modal.
        42 => {
            sim.ui_tree_mut()
                .set_visible("OverlayModal", false)
                .unwrap();
        }
        // Text mutation back to multi-line wrapped string.
        50 => {
            sim.ui_tree_mut()
                .set_text(
                    "WrappedLabel",
                    Some(UiTextSpec {
                        content: "One two three four five six seven eight nine ten".to_owned(),
                        font_size: 18.0,
                        line_height_ratio: None,
                        advance_ratio: None,
                        wrap: true,
                    }),
                )
                .unwrap();
        }
        // Final input event on tick 63 so traces are non-empty at end of 64-tick run.
        63 => {
            sim.stage_input_frame(TickInputFrame::new(tick).key_down(KeyCode::Space));
        }
        _ => {}
    }

    let next_tick = sim.step().unwrap();
    assert_eq!(next_tick, tick + 1);
}

#[test]
fn ac2_tick0_pre_step_hash_rollback_cache_parity_and_32_rayon_worlds() {
    let mut continuous = build_ac2_world();

    // Immediately at Tick 0 BEFORE first step():
    assert_eq!(continuous.tick().unwrap(), 0);
    assert_eq!(continuous.ui_tree().layout_resolve_count(), 1);
    assert!(!continuous.ui_tree().is_dirty());

    // Verify unrounded fractional CSS Grid layout (taffy.disable_rounding()) and zero -0.0 bits.
    let cell0 = continuous.ui_rect("GridCell0").unwrap();
    let cell1 = continuous.ui_rect("GridCell1").unwrap();
    let cell2 = continuous.ui_rect("GridCell2").unwrap();
    let expected_third = 100.0_f32 / 3.0_f32;
    assert!(
        (cell0.w - expected_third).abs() < 1e-4,
        "expected unrounded 100/3 width, got {}",
        cell0.w
    );
    assert_ne!(cell0.w.fract(), 0.0, "taffy rounding must be disabled");
    assert!((cell1.x - expected_third).abs() < 1e-4);
    assert!((cell2.x - 2.0 * expected_third).abs() < 1e-4);

    let initial_label_rect = continuous.ui_rect("WrappedLabel").unwrap();
    assert!(initial_label_rect.w > 0.0 && initial_label_rect.h > 0.0);

    for node in continuous.ui_tree().nodes() {
        assert_rect_canonical_no_neg_zero(node.rect, &format!("{}.rect", node.id));
        assert_rect_canonical_no_neg_zero(node.clip_rect, &format!("{}.clip_rect", node.id));
        if node.effective_visible {
            assert!(
                node.rect.w > 0.0 && node.rect.h > 0.0,
                "visible node {} must have non-zero rect, got {:?}",
                node.id,
                node.rect
            );
        }
    }

    // Capture Tick-0 checkpoint before stepping.
    assert_eq!(continuous.capture_checkpoint(0).unwrap(), 0);
    let tick0_hash = continuous.state_hash();

    // Run continuous 64-tick simulation, verifying clean ticks do NOT increment layout_resolve_count
    // and text/font mutations DO update measured rect dimensions and state_hash.
    let mut hash_before_text_mut = tick0_hash;
    let mut rect_before_text_mut = initial_label_rect;
    let mut rect_before_font_mut = initial_label_rect;
    for tick in 0..64 {
        let resolves_before = continuous.ui_tree().layout_resolve_count();
        if tick == 12 {
            hash_before_text_mut = continuous.state_hash();
            rect_before_text_mut = continuous.ui_rect("WrappedLabel").unwrap();
        }
        if tick == 20 {
            rect_before_font_mut = continuous.ui_rect("WrappedLabel").unwrap();
        }
        execute_ac2_tick(&mut continuous, tick);
        let resolves_after = continuous.ui_tree().layout_resolve_count();

        if matches!(tick, 0 | 1 | 3 | 4 | 6..=11 | 15..=19 | 55..=62) {
            assert_eq!(
                resolves_after, resolves_before,
                "clean tick {tick} must not re-run Taffy layout"
            );
        }
        if tick == 12 {
            assert_eq!(resolves_after, resolves_before + 1);
            let rect_after = continuous.ui_rect("WrappedLabel").unwrap();
            assert_ne!(rect_bits(rect_after), rect_bits(rect_before_text_mut));
            assert_ne!(continuous.state_hash(), hash_before_text_mut);
        }
        if tick == 20 {
            assert_eq!(resolves_after, resolves_before + 1);
            let rect_after = continuous.ui_rect("WrappedLabel").unwrap();
            assert!(
                rect_after.h > rect_before_font_mut.h,
                "set_font_size must grow WrappedLabel height: before={rect_before_font_mut:?}, after={rect_after:?}"
            );
            assert!(
                rect_after.w >= rect_before_font_mut.w,
                "set_font_size must not shrink WrappedLabel width: before={rect_before_font_mut:?}, after={rect_after:?}"
            );
            assert_ne!(rect_bits(rect_after), rect_bits(rect_before_font_mut));
        }
    }

    let expected_final_hash = continuous.state_hash();
    let expected_resolve_count = continuous.ui_tree().layout_resolve_count();
    let expected_focused = continuous.ui_router().focused_node();
    let expected_traces: Vec<InputTrace> = continuous.ui_traces().to_vec();
    let expected_rects: Vec<(u32, u32, u32, u32, i32)> = continuous
        .ui_tree()
        .nodes()
        .iter()
        .map(|n| rect_bits(n.rect))
        .collect();

    #[derive(Debug, PartialEq)]
    struct Ac2RunOutcome {
        hash: tethys_core::StateHash,
        resolve_count: u64,
        focused: Option<tethys_sim::UiNodeIndex>,
        traces: Vec<InputTrace>,
        rects: Vec<(u32, u32, u32, u32, i32)>,
    }

    // Run rollback-interleaved simulation (including full restore back to Tick 0 and mid-run rollbacks).
    let run_rollback_interleaved = || -> Ac2RunOutcome {
        let mut sim = build_ac2_world();
        assert_eq!(sim.capture_checkpoint(0).unwrap(), 0);
        assert_eq!(sim.state_hash(), tick0_hash);
        assert_eq!(sim.ui_tree().layout_resolve_count(), 1);

        // Advance to tick 25, then rollback all the way to Tick 0!
        for tick in 0..25 {
            execute_ac2_tick(&mut sim, tick);
        }
        assert_eq!(sim.restore_checkpoint(0).unwrap(), 0);
        assert_eq!(sim.state_hash(), tick0_hash);
        assert_eq!(sim.ui_tree().layout_resolve_count(), 1);

        // Replay 0..16, capture slot 1 at tick 16, advance to 36, rollback to 16.
        for tick in 0..16 {
            execute_ac2_tick(&mut sim, tick);
        }
        assert_eq!(sim.capture_checkpoint(1).unwrap(), 16);
        let tick16_hash = sim.state_hash();
        for tick in 16..36 {
            execute_ac2_tick(&mut sim, tick);
        }
        assert_eq!(sim.restore_checkpoint(1).unwrap(), 16);
        assert_eq!(sim.state_hash(), tick16_hash);

        // Advance 16..48, capture slot 2 at tick 48, advance to 60, rollback to 48, finish to 64.
        for tick in 16..48 {
            execute_ac2_tick(&mut sim, tick);
        }
        assert_eq!(sim.capture_checkpoint(2).unwrap(), 48);
        let tick48_hash = sim.state_hash();
        for tick in 48..60 {
            execute_ac2_tick(&mut sim, tick);
        }
        assert_eq!(sim.restore_checkpoint(2).unwrap(), 48);
        assert_eq!(sim.state_hash(), tick48_hash);

        for tick in 48..64 {
            execute_ac2_tick(&mut sim, tick);
        }

        let rects = sim
            .ui_tree()
            .nodes()
            .iter()
            .map(|n| rect_bits(n.rect))
            .collect();
        Ac2RunOutcome {
            hash: sim.state_hash(),
            resolve_count: sim.ui_tree().layout_resolve_count(),
            focused: sim.ui_router().focused_node(),
            traces: sim.ui_traces().to_vec(),
            rects,
        }
    };

    let rb = run_rollback_interleaved();
    assert_eq!(rb.hash, expected_final_hash);
    assert_eq!(rb.resolve_count, expected_resolve_count);
    assert_eq!(rb.focused, expected_focused);
    assert_eq!(rb.traces, expected_traces);
    assert_eq!(rb.rects, expected_rects);

    // Execute across 32 parallel SimWorld instances on rayon.
    let parallel_results: Vec<Ac2RunOutcome> = (0..32)
        .into_par_iter()
        .map(|_| run_rollback_interleaved())
        .collect();

    assert_eq!(parallel_results.len(), 32);
    for (idx, outcome) in parallel_results.into_iter().enumerate() {
        assert_eq!(
            outcome.hash, expected_final_hash,
            "rayon worker {idx} hash diverged"
        );
        assert_eq!(
            outcome.resolve_count, expected_resolve_count,
            "rayon worker {idx} resolve count diverged"
        );
        assert_eq!(
            outcome.focused, expected_focused,
            "rayon worker {idx} focus diverged"
        );
        assert_eq!(
            outcome.traces, expected_traces,
            "rayon worker {idx} traces diverged"
        );
        assert_eq!(
            outcome.rects, expected_rects,
            "rayon worker {idx} rects diverged"
        );
    }
}

// =============================================================================
// 3. Rev 1: Hidden ancestor ghost button guard & Phase 7 focus reconciliation
// =============================================================================

fn build_ghost_button_doc(pause_modal_visible: bool) -> UiDocument {
    let mut root = UiNodeSpec::new("Root");
    root.style.width = UiDimension::Px(800.0);
    root.style.height = UiDimension::Px(600.0);

    let mut outside_btn = UiNodeSpec::new("OutsideBtn");
    outside_btn.interactive = true;
    outside_btn.focusable = true;
    outside_btn.focus_neighbors = FocusNeighborsSpec {
        right: Some("ResumeBtn".to_owned()),
        ..FocusNeighborsSpec::default()
    };
    outside_btn.style.position = UiPosition::Absolute;
    outside_btn.style.inset = UiEdges {
        left: UiLengthPercentAuto::Px(40.0),
        top: UiLengthPercentAuto::Px(100.0),
        right: UiLengthPercentAuto::Auto,
        bottom: UiLengthPercentAuto::Auto,
    };
    outside_btn.style.width = UiDimension::Px(120.0);
    outside_btn.style.height = UiDimension::Px(40.0);

    let mut pause_modal = UiNodeSpec::new("PauseModal");
    pause_modal.z_index = Some(100);
    pause_modal.visible = pause_modal_visible;
    pause_modal.interactive = true;
    pause_modal.modal = true;
    pause_modal.style.position = UiPosition::Absolute;
    pause_modal.style.inset = UiEdges {
        left: UiLengthPercentAuto::Px(260.0),
        top: UiLengthPercentAuto::Px(100.0),
        right: UiLengthPercentAuto::Auto,
        bottom: UiLengthPercentAuto::Auto,
    };
    pause_modal.style.width = UiDimension::Px(280.0);
    pause_modal.style.height = UiDimension::Px(200.0);

    let mut resume_btn = UiNodeSpec::new("ResumeBtn");
    resume_btn.visible = true;
    resume_btn.interactive = true;
    resume_btn.focusable = true;
    resume_btn.style.width = UiDimension::Px(160.0);
    resume_btn.style.height = UiDimension::Px(48.0);

    pause_modal.children.push(resume_btn);
    root.children.push(outside_btn);
    root.children.push(pause_modal);
    UiDocument::new(root)
}

#[test]
fn rev1_hidden_ancestor_ghost_button_guard_and_phase7_focus_reconciliation() {
    let mut sim = SimWorld::builder()
        .seed(77)
        .ui_viewport(800.0, 600.0)
        .ui_document(build_ghost_button_doc(true))
        .build()
        .unwrap();

    // Identical control world that does NOT hide PauseModal on tick 0.
    let mut still_visible_control = SimWorld::builder()
        .seed(77)
        .ui_viewport(800.0, 600.0)
        .ui_document(build_ghost_button_doc(true))
        .build()
        .unwrap();

    // Clean baseline world built with PauseModal.visible = false from Tick 0 (genuinely never focused).
    let mut clean_unfocused = SimWorld::builder()
        .seed(77)
        .ui_viewport(800.0, 600.0)
        .ui_document(build_ghost_button_doc(false))
        .build()
        .unwrap();

    let resume_idx = sim.ui_tree().index_of("ResumeBtn").unwrap();
    let outside_idx = sim.ui_tree().index_of("OutsideBtn").unwrap();

    // Focus ResumeBtn while PauseModal is visible and record its active coordinates.
    assert_eq!(sim.ui_router().focused_node(), Some(resume_idx));
    assert!(sim.ui_tree().is_node_active(resume_idx));
    assert_eq!(clean_unfocused.ui_router().focused_node(), None);
    let prev_resume_center = rect_center(sim.ui_rect("ResumeBtn").unwrap());

    // Hide PauseModal mid-tick inside ScriptPostPhysics while leaving ResumeBtn.visible == true.
    sim.step_with_phase_hook(|phase, _world, ui_tree, _ui_router| {
        if phase == SimPhase::ScriptPostPhysics {
            ui_tree.set_visible("PauseModal", false)?;
        }
        Ok(())
    })
    .unwrap();

    // Step the identical control world through tick 0 without hiding PauseModal.
    still_visible_control.step().unwrap();

    // Verify immediately after tick 0 ends (before next tick):
    assert_eq!(sim.ui_router().focused_node(), None);
    assert!(!sim.ui_tree().is_node_active(resume_idx));
    assert!(sim.ui_tree().node(resume_idx).unwrap().visible);
    assert!(!sim.ui_tree().node(resume_idx).unwrap().effective_visible);
    assert_ne!(
        sim.state_hash(),
        still_visible_control.state_hash(),
        "hiding PauseModal in Phase 7 must immediately change state_hash vs unhidden control"
    );

    // Step clean_unfocused through tick 0 with a harmless no-op dirty relayout so its
    // layout_resolve_count matches sim (PauseModal stays visible=false and never receives focus).
    clean_unfocused
        .step_with_phase_hook(|phase, _world, ui_tree, _ui_router| {
            if phase == SimPhase::ScriptPostPhysics {
                ui_tree.set_z_index("OutsideBtn", Some(1))?;
                ui_tree.set_z_index("OutsideBtn", None)?;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(clean_unfocused.ui_router().focused_node(), None);
    assert_eq!(
        sim.ui_tree().layout_resolve_count(),
        clean_unfocused.ui_tree().layout_resolve_count()
    );

    // Advance one clean tick (tick 1) so tick-0 transient FocusChanged clears, then verify
    // canonical state_hash parity against the genuinely never-focused world.
    sim.step().unwrap();
    clean_unfocused.step().unwrap();
    assert!(sim.ui_events().is_empty());
    assert!(clean_unfocused.ui_events().is_empty());
    assert_eq!(sim.state_hash(), clean_unfocused.state_hash());

    // Subsequent tick 2: Pointer click at ResumeBtn's previous coordinates -> PassThrough!
    sim.stage_input_frame(
        TickInputFrame::new(2).pointer_down(PointerButton::Primary, prev_resume_center),
    );
    sim.step().unwrap();
    assert_eq!(sim.ui_traces().len(), 1);
    assert_eq!(sim.ui_traces()[0].outcome, InputTraceOutcome::PassThrough);

    // Subsequent tick 3: Pressing Tab (ui_next) never focuses ResumeBtn (only OutsideBtn).
    sim.stage_input_frame(TickInputFrame::new(3).key_down(KeyCode::Tab));
    sim.step().unwrap();
    assert_eq!(sim.ui_router().focused_node(), Some(outside_idx));

    // Press Tab again -> stays on OutsideBtn, never visits hidden-ancestor ResumeBtn.
    sim.stage_input_frame(TickInputFrame::new(4).key_down(KeyCode::Tab));
    sim.step().unwrap();
    assert_eq!(sim.ui_router().focused_node(), Some(outside_idx));

    // Subsequent tick 5: With OutsideBtn focused, press ArrowRight (explicit focus_neighbors.right
    // targets ResumeBtn) -> must NOT move focus to ResumeBtn!
    sim.stage_input_frame(TickInputFrame::new(5).key_down(KeyCode::ArrowRight));
    sim.step().unwrap();
    assert_eq!(sim.ui_router().focused_node(), Some(outside_idx));
    assert_ne!(sim.ui_router().focused_node(), Some(resume_idx));
}

// =============================================================================
// 4. Rev 1: Modal stuck-input handoff & split-click rejection
// =============================================================================

fn build_modal_and_split_click_doc() -> UiDocument {
    let mut root = UiNodeSpec::new("Root");
    root.style.width = UiDimension::Px(800.0);
    root.style.height = UiDimension::Px(600.0);

    let mut hud_btn = UiNodeSpec::new("HudBtn");
    hud_btn.interactive = true;
    hud_btn.style.position = UiPosition::Absolute;
    hud_btn.style.inset = UiEdges {
        left: UiLengthPercentAuto::Px(20.0),
        top: UiLengthPercentAuto::Px(20.0),
        right: UiLengthPercentAuto::Auto,
        bottom: UiLengthPercentAuto::Auto,
    };
    hud_btn.style.width = UiDimension::Px(100.0);
    hud_btn.style.height = UiDimension::Px(40.0);

    let mut btn_a = UiNodeSpec::new("BtnA");
    btn_a.interactive = true;
    btn_a.style.position = UiPosition::Absolute;
    btn_a.style.inset = UiEdges {
        left: UiLengthPercentAuto::Px(20.0),
        top: UiLengthPercentAuto::Px(100.0),
        right: UiLengthPercentAuto::Auto,
        bottom: UiLengthPercentAuto::Auto,
    };
    btn_a.style.width = UiDimension::Px(100.0);
    btn_a.style.height = UiDimension::Px(40.0);

    let mut btn_b = UiNodeSpec::new("BtnB");
    btn_b.interactive = true;
    btn_b.style.position = UiPosition::Absolute;
    btn_b.style.inset = UiEdges {
        left: UiLengthPercentAuto::Px(150.0),
        top: UiLengthPercentAuto::Px(100.0),
        right: UiLengthPercentAuto::Auto,
        bottom: UiLengthPercentAuto::Auto,
    };
    btn_b.style.width = UiDimension::Px(100.0);
    btn_b.style.height = UiDimension::Px(40.0);

    let mut pause_modal = UiNodeSpec::new("PauseModal");
    pause_modal.z_index = Some(100);
    pause_modal.visible = false;
    pause_modal.interactive = true;
    pause_modal.modal = true;
    pause_modal.style.position = UiPosition::Absolute;
    pause_modal.style.inset = UiEdges {
        left: UiLengthPercentAuto::Px(200.0),
        top: UiLengthPercentAuto::Px(150.0),
        right: UiLengthPercentAuto::Auto,
        bottom: UiLengthPercentAuto::Auto,
    };
    pause_modal.style.width = UiDimension::Px(320.0);
    pause_modal.style.height = UiDimension::Px(200.0);

    root.children.push(hud_btn);
    root.children.push(btn_a);
    root.children.push(btn_b);
    root.children.push(pause_modal);
    UiDocument::new(root)
}

#[test]
fn rev1_modal_stuck_input_handoff_and_split_click_rejection() {
    let mut action_map = InputActionMap::default();
    action_map.bind_key(KeyCode::KeyD, "move_right");
    action_map.bind_gamepad(GamepadButton::North, "dash");

    let mut sim = SimWorld::builder()
        .ui_viewport(800.0, 600.0)
        .ui_document(build_modal_and_split_click_doc())
        .input_action_map(action_map)
        .build()
        .unwrap();

    // Tick 1 (tick index 0 -> 1, no modal): hold KeyD ("move_right") & Gamepad North ("dash").
    sim.stage_input_frame(
        TickInputFrame::new(0)
            .key_down(KeyCode::KeyD)
            .gamepad_down(0, GamepadButton::North),
    );
    assert_eq!(sim.step().unwrap(), 1);
    assert_eq!(sim.ui_traces().len(), 2);
    assert!(
        sim.ui_traces()
            .iter()
            .all(|t| t.outcome == InputTraceOutcome::PassThrough)
    );
    assert!(sim.ui_router().is_action_held("move_right"));
    assert!(sim.ui_router().is_action_held("dash"));

    // Tick 2: open PauseModal mid-tick (Phase 7) -> immediate disarm of held gameplay inputs!
    sim.step_with_phase_hook(|phase, _world, ui_tree, _ui_router| {
        if phase == SimPhase::UiLayoutResolve {
            ui_tree.set_visible("PauseModal", true)?;
        }
        Ok(())
    })
    .unwrap();
    assert!(sim.gameplay_inputs().capture_interrupted);
    assert!(sim.gameplay_inputs().released_keys.contains(&KeyCode::KeyD));
    assert!(
        sim.gameplay_inputs()
            .released_gamepad_buttons
            .contains(&(0, GamepadButton::North))
    );
    assert!(
        sim.gameplay_inputs()
            .released_actions
            .contains(&"move_right".to_owned())
    );
    assert!(
        sim.gameplay_inputs()
            .released_actions
            .contains(&"dash".to_owned())
    );
    assert!(sim.ui_router().held_actions().is_empty());

    // Tick 3 (modal open): physical KeyUp(KeyD) + GamepadUp(North) -> traced as ConsumedBy
    // PauseModal, z_index=100, and blocked from gameplay_inputs().events.
    sim.stage_input_frame(
        TickInputFrame::new(2)
            .key_up(KeyCode::KeyD)
            .gamepad_up(0, GamepadButton::North),
    );
    assert_eq!(sim.step().unwrap(), 3);
    assert_eq!(sim.ui_traces().len(), 2);
    for trace in sim.ui_traces() {
        assert_eq!(
            trace.outcome,
            InputTraceOutcome::ConsumedBy {
                node_id: "PauseModal".to_owned(),
                z_index: 100,
            }
        );
    }
    assert!(sim.gameplay_inputs().events.is_empty());
    // Phase-7 pending disarm from Tick 2 must be delivered across the tick boundary on Tick 3.
    assert!(sim.gameplay_inputs().capture_interrupted);
    assert!(sim.gameplay_inputs().released_keys.contains(&KeyCode::KeyD));
    assert!(
        sim.gameplay_inputs()
            .released_gamepad_buttons
            .contains(&(0, GamepadButton::North))
    );
    assert!(
        sim.gameplay_inputs()
            .released_actions
            .contains(&"move_right".to_owned())
    );
    assert!(
        sim.gameplay_inputs()
            .released_actions
            .contains(&"dash".to_owned())
    );

    // Tick 4 (modal still open, clean tick with empty input): no spurious duplicate disarm or
    // FocusChanged events!
    assert_eq!(sim.step().unwrap(), 4);
    assert!(sim.ui_events().is_empty());
    assert!(!sim.gameplay_inputs().capture_interrupted);

    // Tick 5: close PauseModal -> zero stuck gameplay inputs!
    sim.ui_tree_mut().set_visible("PauseModal", false).unwrap();
    assert_eq!(sim.step().unwrap(), 5);
    assert!(sim.ui_router().held_keys().is_empty());
    assert!(sim.ui_router().held_gamepad_buttons().is_empty());
    assert!(sim.ui_router().held_actions().is_empty());

    // Split-click rejection:
    let empty_pos = [700.0, 500.0];
    let hud_btn_center = rect_center(sim.ui_rect("HudBtn").unwrap());
    let btn_a_center = rect_center(sim.ui_rect("BtnA").unwrap());
    let btn_b_center = rect_center(sim.ui_rect("BtnB").unwrap());
    let btn_b_idx = sim.ui_tree().index_of("BtnB").unwrap();

    // Case A: PointerDown(Primary) outside HudBtn -> PointerUp(Primary) inside HudBtn => ZERO Clicked!
    sim.stage_input_frame(
        TickInputFrame::new(5)
            .pointer_down(PointerButton::Primary, empty_pos)
            .pointer_up(PointerButton::Primary, hud_btn_center),
    );
    sim.step().unwrap();
    assert!(
        !sim.ui_events()
            .iter()
            .any(|ev| matches!(ev, UiInteractionEvent::Clicked { .. })),
        "split click from empty space into HudBtn must not emit Clicked"
    );

    // Case B: PointerDown(Primary) inside BtnA -> PointerUp(Primary) inside BtnB => ZERO Clicked!
    sim.stage_input_frame(
        TickInputFrame::new(6)
            .pointer_down(PointerButton::Primary, btn_a_center)
            .pointer_up(PointerButton::Primary, btn_b_center),
    );
    sim.step().unwrap();
    assert!(
        !sim.ui_events()
            .iter()
            .any(|ev| matches!(ev, UiInteractionEvent::Clicked { .. })),
        "split click from BtnA into BtnB must not emit Clicked"
    );

    // Case C: PointerDown(Primary) inside BtnB -> PointerUp(Primary) inside BtnB => exact Clicked!
    sim.stage_input_frame(
        TickInputFrame::new(7)
            .pointer_down(PointerButton::Primary, btn_b_center)
            .pointer_up(PointerButton::Primary, btn_b_center),
    );
    sim.step().unwrap();
    assert!(sim.ui_events().contains(&UiInteractionEvent::Clicked {
        node_index: btn_b_idx,
        node_id: "BtnB".to_owned(),
        button: PointerButton::Primary,
    }));
}

#[test]
fn rev1_load_ui_json_while_holding_input_disarms_cleanly() {
    let visible_pause_modal_json = r#"{
        "schema_version": 1,
        "root": {
            "id": "Root",
            "style": {
                "width": { "px": 1280.0 },
                "height": { "px": 720.0 }
            },
            "children": [
                {
                    "id": "PauseModal",
                    "z_index": 100,
                    "visible": true,
                    "interactive": true,
                    "modal": true,
                    "style": {
                        "position": "absolute",
                        "inset": {
                            "left": { "px": 300.0 },
                            "top": { "px": 160.0 },
                            "right": "auto",
                            "bottom": "auto"
                        },
                        "width": { "px": 400.0 },
                        "height": { "px": 300.0 }
                    }
                }
            ]
        }
    }"#;

    let mut action_map = InputActionMap::default();
    action_map.bind_key(KeyCode::KeyD, "move_right");

    let mut sim = SimWorld::builder()
        .ui_viewport(1280.0, 720.0)
        .input_action_map(action_map)
        .build()
        .unwrap();

    // Tick 0: press & hold KeyD ("move_right") in gameplay.
    sim.stage_input_frame(TickInputFrame::new(0).key_down(KeyCode::KeyD));
    assert_eq!(sim.step().unwrap(), 1);
    assert!(sim.ui_router().is_action_held("move_right"));
    assert!(sim.ui_router().held_keys().contains(&KeyCode::KeyD));

    // Between ticks: host loads a UI document with a visible active modal via load_ui_json.
    sim.load_ui_json(visible_pause_modal_json).unwrap();

    // Immediately after load_ui_json: held gameplay input is disarmed cleanly.
    assert!(sim.gameplay_inputs().capture_interrupted);
    assert_eq!(sim.gameplay_inputs().released_keys, vec![KeyCode::KeyD]);
    assert!(
        sim.gameplay_inputs()
            .released_actions
            .contains(&"move_right".to_owned())
    );
    assert!(!sim.ui_router().is_action_held("move_right"));

    // Tick 1: step with physical KeyUp(KeyD) -> consumed by PauseModal, z_index=100,
    // blocked from gameplay events, AND pending disarm surfaced across the tick boundary.
    sim.stage_input_frame(TickInputFrame::new(1).key_up(KeyCode::KeyD));
    assert_eq!(sim.step().unwrap(), 2);
    assert_eq!(sim.ui_traces().len(), 1);
    assert_eq!(
        sim.ui_traces()[0].outcome.to_string(),
        "ConsumedBy: PauseModal, z_index=100"
    );
    assert!(sim.gameplay_inputs().events.is_empty());
    assert!(sim.gameplay_inputs().capture_interrupted);
    assert_eq!(sim.gameplay_inputs().released_keys, vec![KeyCode::KeyD]);
    assert!(
        sim.gameplay_inputs()
            .released_actions
            .contains(&"move_right".to_owned())
    );

    // Tick 2: hide PauseModal and step -> zero stuck held inputs and capture_interrupted cleared.
    sim.ui_tree_mut().set_visible("PauseModal", false).unwrap();
    assert_eq!(sim.step().unwrap(), 3);
    assert!(sim.ui_router().held_keys().is_empty());
    assert!(sim.ui_router().held_gamepad_buttons().is_empty());
    assert!(sim.ui_router().held_pointer_buttons().is_empty());
    assert!(sim.ui_router().held_actions().is_empty());
    assert!(!sim.gameplay_inputs().capture_interrupted);
}

// =============================================================================
// 5. Rev 1: Zero-offset / -0.0 geometric focus tie-break
// =============================================================================

#[test]
fn rev1_zero_offset_neg_zero_geometric_focus_tie_break() {
    // `-0.0 -> +0.0` bit canonicalization is proven directly via `canonical_focus_score_bits(-0.0)`,
    // while the end-to-end navigation check below proves strict half-plane exclusion (`primary > 0.0`)
    // and exact-axis preference over off-axis candidates.
    assert_eq!(canonical_focus_score_bits(-0.0), Some(0x0000_0000));
    assert_eq!(canonical_focus_score_bits(0.0), Some(0x0000_0000));
    assert_eq!(canonical_focus_score_bits(-0.001), None);
    assert_eq!(canonical_focus_score_bits(f32::NAN), None);
    assert_eq!(canonical_focus_score_bits(f32::INFINITY), None);

    let make_btn = |id: &str, x: f32, y: f32| {
        let mut btn = UiNodeSpec::new(id);
        btn.interactive = true;
        btn.focusable = true;
        btn.style.position = UiPosition::Absolute;
        btn.style.inset = UiEdges {
            left: UiLengthPercentAuto::Px(x),
            top: UiLengthPercentAuto::Px(y),
            right: UiLengthPercentAuto::Auto,
            bottom: UiLengthPercentAuto::Auto,
        };
        btn.style.width = UiDimension::Px(60.0);
        btn.style.height = UiDimension::Px(40.0);
        btn
    };

    let mut root = UiNodeSpec::new("Root");
    root.style.width = UiDimension::Px(800.0);
    root.style.height = UiDimension::Px(600.0);
    // Origin center: (130, 220)
    root.children.push(make_btn("Origin", 100.0, 200.0));
    // Overlapping identical-center target: center (130, 220), dx == 0.0 -> must be excluded!
    root.children
        .push(make_btn("OverlapSameCenter", 100.0, 200.0));
    // Off-axis candidate placed earlier in tree with slightly smaller dx (dx=90, dy=80).
    // Score = dx + 2*|dy| = 90 + 160 = 250.
    root.children
        .push(make_btn("OffAxisCloserDx", 190.0, 280.0));
    // Exact axis-aligned candidate (dx=100, dy=0.0 / -0.0).
    // Score = 100 + 0 = 100 -> strictly beats OffAxisCloserDx and excludes OverlapSameCenter!
    root.children
        .push(make_btn("ExactAxisTarget", 200.0, 200.0));

    let mut sim = SimWorld::builder()
        .ui_viewport(800.0, 600.0)
        .ui_document(UiDocument::new(root))
        .build()
        .unwrap();

    sim.stage_input_frame(TickInputFrame::new(0).key_down(KeyCode::Tab));
    sim.step().unwrap();
    assert_eq!(
        sim.ui_router().focused_node_id(sim.ui_tree()),
        Some("Origin")
    );

    sim.stage_input_frame(TickInputFrame::new(1).key_down(KeyCode::ArrowRight));
    sim.step().unwrap();

    assert_eq!(
        sim.ui_router().focused_node_id(sim.ui_tree()),
        Some("ExactAxisTarget")
    );
}

// =============================================================================
// 6. Edge cases: seams, overflow clip, stacked modals, metrics, invalid JSON
// =============================================================================

#[derive(Debug)]
struct CustomMetricsProvider {
    scale: f32,
}

impl TextMetricsProvider for CustomMetricsProvider {
    fn measure(
        &self,
        text: &UiTextSpec,
        _available_width: Option<f32>,
        known_width: Option<f32>,
        known_height: Option<f32>,
    ) -> [f32; 2] {
        let w = known_width.unwrap_or((text.content.chars().count() as f32) * self.scale);
        let h = known_height.unwrap_or(text.font_size * 2.0);
        [w, h]
    }

    fn metrics_hash(&self, hasher: &mut StateHasher) {
        hasher.update_bytes(b"custom.test.metrics.v1");
        hasher.update_f32_canonical(self.scale);
    }
}

#[test]
fn edge_cases_seams_overflow_clip_stacked_modals_metrics_and_invalid_json() {
    // --- A. Half-open rect seam: [0, 100) and [100, 200) clicked at exact x = 100.0 ---
    {
        let mut root = UiNodeSpec::new("Root");
        root.style.display = UiDisplay::Flex;
        root.style.flex_direction = UiFlexDirection::Row;
        root.style.width = UiDimension::Px(200.0);
        root.style.height = UiDimension::Px(60.0);

        let mut left = UiNodeSpec::new("LeftBtn");
        left.interactive = true;
        left.z_index = Some(10);
        left.style.width = UiDimension::Px(100.0);
        left.style.height = UiDimension::Px(60.0);

        let mut right = UiNodeSpec::new("RightBtn");
        right.interactive = true;
        right.z_index = Some(0);
        right.style.width = UiDimension::Px(100.0);
        right.style.height = UiDimension::Px(60.0);

        root.children.push(left);
        root.children.push(right);

        let mut sim = SimWorld::builder()
            .ui_viewport(200.0, 60.0)
            .ui_document(UiDocument::new(root))
            .build()
            .unwrap();

        // Confirm LeftBtn is checked FIRST in hit_order so seam hit at x = 100.0 genuinely
        // proves strict half-open exclusion (px < x + w) before falling through to RightBtn.
        let left_idx = sim.ui_tree().index_of("LeftBtn").unwrap();
        let right_idx = sim.ui_tree().index_of("RightBtn").unwrap();
        let hit_order = sim.ui_tree().hit_order();
        let left_pos = hit_order.iter().position(|&idx| idx == left_idx).unwrap();
        let right_pos = hit_order.iter().position(|&idx| idx == right_idx).unwrap();
        assert!(
            left_pos < right_pos,
            "LeftBtn must precede RightBtn in hit_order to prove half-open seam exclusion"
        );
        assert!(!sim.ui_rect("LeftBtn").unwrap().contains_point(100.0, 30.0));
        assert!(sim.ui_rect("RightBtn").unwrap().contains_point(100.0, 30.0));

        sim.stage_input_frame(
            TickInputFrame::new(0).pointer_down(PointerButton::Primary, [100.0, 30.0]),
        );
        sim.step().unwrap();
        assert_eq!(sim.ui_traces().len(), 1);
        assert_eq!(
            sim.ui_traces()[0].outcome,
            InputTraceOutcome::ConsumedBy {
                node_id: "RightBtn".to_owned(),
                z_index: 0,
            }
        );

        // Clicking exact outer edge [200.0, 30.0] must exclude RightBtn [100, 200) -> PassThrough.
        assert!(!sim.ui_rect("RightBtn").unwrap().contains_point(200.0, 30.0));
        sim.stage_input_frame(
            TickInputFrame::new(1).pointer_down(PointerButton::Primary, [200.0, 30.0]),
        );
        sim.step().unwrap();
        assert_eq!(sim.ui_traces().len(), 1);
        assert_eq!(sim.ui_traces()[0].outcome, InputTraceOutcome::PassThrough);
    }

    // --- B. Ancestor overflow: hidden clips child outside parent bounds ---
    {
        let mut root = UiNodeSpec::new("Root");
        root.style.width = UiDimension::Px(400.0);
        root.style.height = UiDimension::Px(200.0);

        let mut clip_box = UiNodeSpec::new("ClipBox");
        clip_box.style.position = UiPosition::Absolute;
        clip_box.style.inset = UiEdges {
            left: UiLengthPercentAuto::Px(20.0),
            top: UiLengthPercentAuto::Px(20.0),
            right: UiLengthPercentAuto::Auto,
            bottom: UiLengthPercentAuto::Auto,
        };
        clip_box.style.width = UiDimension::Px(100.0);
        clip_box.style.height = UiDimension::Px(60.0);
        clip_box.style.overflow_x = UiOverflow::Hidden;
        clip_box.style.overflow_y = UiOverflow::Hidden;

        let mut wide_child = UiNodeSpec::new("OverflowChildBtn");
        wide_child.interactive = true;
        wide_child.style.position = UiPosition::Absolute;
        wide_child.style.inset = UiEdges {
            left: UiLengthPercentAuto::Px(0.0),
            top: UiLengthPercentAuto::Px(0.0),
            right: UiLengthPercentAuto::Auto,
            bottom: UiLengthPercentAuto::Auto,
        };
        wide_child.style.width = UiDimension::Px(220.0);
        wide_child.style.height = UiDimension::Px(60.0);

        clip_box.children.push(wide_child);
        root.children.push(clip_box);

        let mut sim = SimWorld::builder()
            .ui_viewport(400.0, 200.0)
            .ui_document(UiDocument::new(root))
            .build()
            .unwrap();

        // Click outside ClipBox [20, 120) but inside OverflowChildBtn's unclipped rect [20, 240):
        // must PassThrough!
        sim.stage_input_frame(
            TickInputFrame::new(0).pointer_down(PointerButton::Primary, [180.0, 50.0]),
        );
        sim.step().unwrap();
        assert_eq!(sim.ui_traces()[0].outcome, InputTraceOutcome::PassThrough);

        // Click inside the intersection [20, 120) x [20, 80): must hit OverflowChildBtn!
        sim.stage_input_frame(
            TickInputFrame::new(1).pointer_down(PointerButton::Primary, [70.0, 50.0]),
        );
        sim.step().unwrap();
        assert_eq!(
            sim.ui_traces()[0].outcome,
            InputTraceOutcome::ConsumedBy {
                node_id: "OverflowChildBtn".to_owned(),
                z_index: 0,
            }
        );
    }

    // --- C. Stacked modals (ModalLow z=50, ModalHigh z=100) ---
    {
        let mut root = UiNodeSpec::new("Root");
        root.style.width = UiDimension::Px(800.0);
        root.style.height = UiDimension::Px(600.0);

        let mut modal_low = UiNodeSpec::new("ModalLow");
        modal_low.z_index = Some(50);
        modal_low.interactive = true;
        modal_low.modal = true;
        modal_low.style.position = UiPosition::Absolute;
        modal_low.style.inset = UiEdges {
            left: UiLengthPercentAuto::Px(20.0),
            top: UiLengthPercentAuto::Px(20.0),
            right: UiLengthPercentAuto::Auto,
            bottom: UiLengthPercentAuto::Auto,
        };
        modal_low.style.width = UiDimension::Px(200.0);
        modal_low.style.height = UiDimension::Px(200.0);
        let mut low_btn = UiNodeSpec::new("LowBtn");
        low_btn.interactive = true;
        low_btn.focusable = true;
        low_btn.style.width = UiDimension::Px(120.0);
        low_btn.style.height = UiDimension::Px(40.0);
        modal_low.children.push(low_btn);

        let mut modal_high = UiNodeSpec::new("ModalHigh");
        modal_high.z_index = Some(100);
        modal_high.interactive = true;
        modal_high.modal = true;
        modal_high.style.position = UiPosition::Absolute;
        modal_high.style.inset = UiEdges {
            left: UiLengthPercentAuto::Px(300.0),
            top: UiLengthPercentAuto::Px(100.0),
            right: UiLengthPercentAuto::Auto,
            bottom: UiLengthPercentAuto::Auto,
        };
        modal_high.style.width = UiDimension::Px(260.0);
        modal_high.style.height = UiDimension::Px(200.0);
        let mut high_btn = UiNodeSpec::new("HighBtn");
        high_btn.interactive = true;
        high_btn.focusable = true;
        high_btn.style.width = UiDimension::Px(120.0);
        high_btn.style.height = UiDimension::Px(40.0);
        modal_high.children.push(high_btn);

        root.children.push(modal_low);
        root.children.push(modal_high);

        let mut action_map = InputActionMap::default();
        action_map.bind_key(KeyCode::Space, "jump");
        action_map.bind_gamepad(GamepadButton::South, "jump");

        let mut sim = SimWorld::builder()
            .ui_viewport(800.0, 600.0)
            .ui_document(UiDocument::new(root))
            .input_action_map(action_map)
            .build()
            .unwrap();

        let low_btn_center = rect_center(sim.ui_rect("LowBtn").unwrap());
        assert_eq!(
            sim.ui_router().focused_node_id(sim.ui_tree()),
            Some("HighBtn")
        );

        // Pointer click on LowBtn, Space key, Gamepad South, and Tab all stay trapped in ModalHigh.
        sim.stage_input_frame(
            TickInputFrame::new(0)
                .pointer_down(PointerButton::Primary, low_btn_center)
                .key_down(KeyCode::Space)
                .gamepad_down(0, GamepadButton::South)
                .key_down(KeyCode::Tab),
        );
        sim.step().unwrap();

        assert_eq!(sim.ui_traces().len(), 4);
        assert_eq!(
            sim.ui_traces()[0].outcome,
            InputTraceOutcome::ConsumedBy {
                node_id: "ModalHigh".to_owned(),
                z_index: 100,
            }
        );
        for trace in &sim.ui_traces()[1..] {
            assert!(trace.is_consumed());
            if let InputTraceOutcome::ConsumedBy { node_id, z_index } = &trace.outcome {
                assert_eq!(*z_index, 100);
                assert!(node_id == "ModalHigh" || node_id == "HighBtn");
            }
        }
        assert!(sim.gameplay_inputs().events.is_empty());
        assert_eq!(
            sim.ui_router().focused_node_id(sim.ui_tree()),
            Some("HighBtn")
        );
    }

    // --- D. Custom ui_text_metrics preserved across subsequent load_ui_document ---
    {
        let custom_metrics = Arc::new(CustomMetricsProvider { scale: 25.0 });
        let mut initial_root = UiNodeSpec::new("InitRoot");
        initial_root.style.width = UiDimension::Px(400.0);
        initial_root.style.height = UiDimension::Px(200.0);

        let mut sim = SimWorld::builder()
            .ui_viewport(400.0, 200.0)
            .ui_text_metrics(custom_metrics)
            .ui_document(UiDocument::new(initial_root))
            .build()
            .unwrap();

        let mut second_root = UiNodeSpec::new("SecondRoot");
        second_root.style.width = UiDimension::Px(400.0);
        second_root.style.height = UiDimension::Px(200.0);
        second_root.style.align_items = Some(tethys_sim::UiAlignItems::FlexStart);
        let mut label = UiNodeSpec::new("CustomText");
        label.text = Some(UiTextSpec {
            content: "ABCD".to_owned(), // 4 chars * scale 25.0 = 100.0px width
            font_size: 16.0,            // 16.0 * 2.0 = 32.0px height
            ..UiTextSpec::default()
        });
        second_root.children.push(label);

        sim.load_ui_document(&UiDocument::new(second_root)).unwrap();
        let rect = sim.ui_rect("CustomText").unwrap();
        assert_eq!(rect.w, 100.0);
        assert_eq!(rect.h, 32.0);
    }

    // --- E. Validation errors & exact SimError::code() ---
    {
        // Invalid JSON syntax
        let err = UiDocument::from_json_str("{ not valid json").unwrap_err();
        assert_eq!(err.code(), "SIM_INVALID_UI_JSON");

        // Duplicate node ID
        let dup_json = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "children": [
                    { "id": "Dup" },
                    { "id": "Dup" }
                ]
            }
        }"#;
        let err = UiDocument::from_json_str(dup_json).unwrap_err();
        assert_eq!(err.code(), "SIM_DUPLICATE_UI_NODE_ID");

        // Empty node ID
        let empty_id_json = r#"{ "schema_version": 1, "root": { "id": "" } }"#;
        let err = UiDocument::from_json_str(empty_id_json).unwrap_err();
        assert_eq!(err.code(), "SIM_INVALID_UI_STYLE");

        // Unknown focus_neighbors reference
        let unknown_neighbor_json = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "focus_neighbors": { "right": "NonExistentNode" }
            }
        }"#;
        let err = UiDocument::from_json_str(unknown_neighbor_json).unwrap_err();
        assert_eq!(err.code(), "SIM_UNKNOWN_UI_NODE_ID");

        // NaN style dimension
        let mut nan_root = UiNodeSpec::new("Root");
        nan_root.style.width = UiDimension::Px(f32::NAN);
        let err = UiDocument::new(nan_root).validate().unwrap_err();
        assert_eq!(err.code(), "SIM_INVALID_UI_STYLE");

        // Negative style dimension
        let neg_dim_json = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "style": {
                    "height": { "px": -10.0 },
                    "gap": { "width": { "px": 0.0 }, "height": { "px": 0.0 } }
                }
            }
        }"#;
        let err = UiDocument::from_json_str(neg_dim_json).unwrap_err();
        assert_eq!(err.code(), "SIM_INVALID_UI_STYLE");

        // Depth-65 UI tree JSON
        let mut deep_node = UiNodeSpec::new(format!("n{}", MAX_UI_DEPTH + 1));
        deep_node.style.gap = UiSize::new(UiLengthPercent::Px(0.0), UiLengthPercent::Px(0.0));
        for d in (0..=MAX_UI_DEPTH).rev() {
            let mut parent = UiNodeSpec::new(format!("n{d}"));
            parent.children.push(deep_node);
            deep_node = parent;
        }
        let depth65_json = serde_json::to_string(&UiDocument::new(deep_node)).unwrap();
        let err = UiDocument::from_json_str(&depth65_json).unwrap_err();
        assert_eq!(
            err,
            SimError::UiDepthExceeded {
                max_depth: MAX_UI_DEPTH
            }
        );
        assert_eq!(err.code(), "SIM_UI_DEPTH_EXCEEDED");

        // Adversarial 500-deep JSON
        let mut adversarial = String::with_capacity(2048);
        for _ in 0..500 {
            adversarial.push_str(r#"{"a":"#);
        }
        adversarial.push_str("null");
        for _ in 0..500 {
            adversarial.push('}');
        }
        let err = UiDocument::from_json_str(&adversarial).unwrap_err();
        assert_eq!(err.code(), "SIM_UI_DEPTH_EXCEEDED");
    }
}
