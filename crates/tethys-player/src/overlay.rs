//! Feature-gated (`player-overlay`) native `egui 0.32` interactive time-travel, Argus debug HUD,
//! and ChangeSet review overlay for `tethys-player`.
//!
//! All layout and interaction logic is driven by a pure read-only [`OverlaySnapshot`] and emits
//! declarative [`OverlayAction`] values so the entire overlay can be exercised and layout-verified
//! headlessly via `egui::Context::run` without an OS window.

use egui::{Color32, Frame, Id, Margin, Rect, RichText, ScrollArea};
use tethys_render::DebugView;

use crate::changeset::{
    ChangeSetStatus, CriticCheckSummary, CriticPlaySummary, DocumentDiffKind, EntityDiffKind,
    FieldConflict, SemanticDiffReport,
};
use crate::input::OverlayInputGate;
use crate::scene_bridge::DebugToggles;
use crate::session::{PlaybackMode, PlayerMetrics, PlayerSession};

/// Outer margin (in logical points) separating floating overlay panels from viewport edges and
/// from one another.
const PANEL_MARGIN_PT: f32 = 8.0;

/// Computes an [`OverlayInputGate`] from the live [`egui::Context`] state and class-specific
/// event-consumption flags (`pointer_consumed` for pointer/scroll/touch events,
/// `keyboard_consumed` for keyboard/IME events), blocking pointer events whenever `egui`
/// consumed a pointer event, wants pointer input, or the pointer is hovering over an overlay
/// panel (`is_pointer_over_area()`), and blocking keyboard events only when `egui` consumed a
/// keyboard event or explicitly wants keyboard input (`wants_keyboard_input()`).
#[must_use]
pub fn overlay_input_gate_from_context(
    ctx: &egui::Context,
    pointer_consumed: bool,
    keyboard_consumed: bool,
) -> OverlayInputGate {
    OverlayInputGate::new(
        pointer_consumed || ctx.wants_pointer_input() || ctx.is_pointer_over_area(),
        keyboard_consumed || ctx.wants_keyboard_input(),
    )
}

/// Computes an [`OverlayInputGate`] for a specific `winit` [`winit::event::WindowEvent`],
/// applying `event_consumed` strictly to the matching input class (pointer/scroll/touch events
/// gate pointer; keyboard/IME events gate keyboard) so clicking an overlay control never drops
/// held gameplay movement keys unless `egui` specifically claims keyboard focus.
#[must_use]
pub fn overlay_input_gate_for_window_event(
    ctx: &egui::Context,
    event: &winit::event::WindowEvent,
    event_consumed: bool,
) -> OverlayInputGate {
    let pointer_consumed = event_consumed
        && matches!(
            event,
            winit::event::WindowEvent::MouseInput { .. }
                | winit::event::WindowEvent::CursorMoved { .. }
                | winit::event::WindowEvent::MouseWheel { .. }
                | winit::event::WindowEvent::CursorEntered { .. }
                | winit::event::WindowEvent::CursorLeft { .. }
                | winit::event::WindowEvent::Touch(_)
                | winit::event::WindowEvent::PinchGesture { .. }
                | winit::event::WindowEvent::DoubleTapGesture { .. }
                | winit::event::WindowEvent::PanGesture { .. }
                | winit::event::WindowEvent::RotationGesture { .. }
        );
    let keyboard_consumed = event_consumed
        && matches!(
            event,
            winit::event::WindowEvent::KeyboardInput { .. }
                | winit::event::WindowEvent::ModifiersChanged(_)
                | winit::event::WindowEvent::Ime(_)
        );
    overlay_input_gate_from_context(ctx, pointer_consumed, keyboard_consumed)
}

/// Declarative user interaction emitted by [`draw_overlay`] for application via
/// [`apply_overlay_actions`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OverlayAction {
    /// Toggle between [`PlaybackMode::Live`] and [`PlaybackMode::Paused`].
    TogglePlayPause,
    /// Step backward by one simulation tick along recorded history.
    StepBackward,
    /// Step forward by one simulation tick (replaying history or stepping live).
    StepForward,
    /// Scrub timeline inspection to the requested simulation tick.
    ScrubTo(u64),
    /// Branch live simulation from the currently paused tick inside the branchable window.
    TakeControl,
    /// Replace the active [`DebugToggles`] configuration.
    SetDebugToggles(DebugToggles),
    /// Toggle visibility of the expandable semantic `Diff` drawer.
    ToggleDiffDrawer,
    /// Atomically approve and persist the active staged ChangeSet to disk.
    ApproveChangeSet,
    /// Revert the active staged or approved ChangeSet.
    RevertChangeSet,
    /// Select a ChangeSet by identifier for clean-slate RAM preview and review.
    SelectChangeSet(String),
    /// Clear the active ChangeSet selection and return to the canonical disk workspace.
    ClearChangeSetSelection,
    /// Set or clear the secondary ChangeSet compared side-by-side against the active selection.
    SetCompareChangeSet(Option<String>),
    /// Atomically approve a specific ChangeSet by identifier (with 3-way merge + `critic.check`).
    ApproveChangeSetById(String),
    /// Reject a pending/conflicting ChangeSet or revert an approved ChangeSet by identifier.
    RejectChangeSetById(String),
}

/// Recorded logical-point layout rectangles of the rendered overlay panels for automated
/// non-overlap and non-clipping verification across aspect ratios and DPI scales.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OverlayLayoutReport {
    /// Full logical viewport rectangle (`[min_x, min_y, max_x, max_y]`).
    pub viewport_rect: [f32; 4],
    /// Rendered rectangle of the bottom Time-Travel bar, if drawn.
    pub time_travel_bar: Option<[f32; 4]>,
    /// Rendered rectangle of the top-left Debug & Metrics HUD, if drawn.
    pub debug_panel: Option<[f32; 4]>,
    /// Rendered rectangle of the top-right ChangeSet review panel, if drawn.
    pub changeset_panel: Option<[f32; 4]>,
    /// Rendered rectangle of the expandable semantic Diff drawer, if open.
    pub diff_drawer: Option<[f32; 4]>,
}

impl OverlayLayoutReport {
    /// Returns `true` if any rendered panel clips outside [`Self::viewport_rect`], has non-finite
    /// or degenerate bounds, or overlaps another rendered panel.
    #[must_use]
    pub fn has_overlap_or_clipping(&self) -> bool {
        let Some(viewport) = rect_from_array(self.viewport_rect) else {
            return true;
        };
        if viewport.width() <= 0.0 || viewport.height() <= 0.0 {
            return true;
        }

        let raw_panels = [
            self.time_travel_bar,
            self.debug_panel,
            self.changeset_panel,
            self.diff_drawer,
        ];
        let panels: Vec<Rect> = raw_panels
            .into_iter()
            .flatten()
            .filter_map(rect_from_array)
            .collect();
        let expected_count = raw_panels.into_iter().flatten().count();
        if panels.len() != expected_count {
            return true;
        }

        // Allow a 0.5 pt rounding tolerance on the viewport boundary for fractional DPI scaling.
        let tolerant_viewport = viewport.expand(0.5);
        for panel in &panels {
            if panel.width() <= 0.0 || panel.height() <= 0.0 {
                return true;
            }
            if !tolerant_viewport.contains_rect(*panel) {
                return true;
            }
        }

        for (i, a) in panels.iter().enumerate() {
            for b in panels.iter().skip(i + 1) {
                if a.intersects(*b) {
                    return true;
                }
            }
        }

        false
    }
}

/// Persistent UI interaction state for collapsible overlay panels and the most recent layout
/// telemetry report.
#[derive(Clone, Debug)]
pub struct OverlayUiState {
    /// Whether the top-left Debug & Metrics HUD is expanded to show full toggles and metrics.
    pub debug_expanded: bool,
    /// Whether the expandable top-right semantic `Diff` drawer is open.
    pub diff_drawer_open: bool,
    /// Layout rectangles captured during the most recent [`draw_overlay`] call.
    pub last_layout: OverlayLayoutReport,
    /// Optional transient error or action notice captured by [`apply_overlay_actions`].
    pub transient_notice: Option<String>,
}

impl Default for OverlayUiState {
    fn default() -> Self {
        Self {
            debug_expanded: true,
            diff_drawer_open: false,
            last_layout: OverlayLayoutReport::default(),
            transient_notice: None,
        }
    }
}

/// Read-only ChangeSet projection rendered in the top-right review bar and semantic diff drawer.
#[derive(Clone, Debug, PartialEq)]
pub struct ChangeSetOverlayView {
    /// Semantic identifier of the staged ChangeSet.
    pub changeset_id: String,
    /// Human-readable description of the proposed edits.
    pub summary: String,
    /// Current lifecycle status of the ChangeSet.
    pub status: ChangeSetStatus,
    /// Optional static `critic.check` verification summary.
    pub critic_check: Option<CriticCheckSummary>,
    /// Optional deterministic `critic.play` verification summary.
    pub critic_play: Option<CriticPlaySummary>,
    /// Optional semantic entity/document/script/shader diff report.
    pub diff: Option<SemanticDiffReport>,
    /// Whether the `Approve` button should be enabled.
    pub can_approve: bool,
    /// Whether the `Reject` / `Revert` button should be enabled.
    pub can_revert: bool,
}

/// Compact read-only summary of one entry in the multi-ChangeSet review queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangeSetQueueItemView {
    /// Semantic identifier of the ChangeSet.
    pub changeset_id: String,
    /// Optional swarm agent identifier that authored this ChangeSet.
    pub agent_id: Option<String>,
    /// Human-readable summary of proposed changes.
    pub summary: String,
    /// Current lifecycle status.
    pub status: ChangeSetStatus,
    /// Optional `critic.check` pass/fail result (`None` when absent).
    pub critic_check_passed: Option<bool>,
    /// Optional `critic.play` pass/fail result (`None` when absent).
    pub critic_play_passed: Option<bool>,
    /// Count of recorded or memoized 3-way merge conflicts for this entry.
    pub conflict_count: usize,
    /// `true` when this entry is currently selected for RAM preview and detail review.
    pub is_selected: bool,
    /// `true` when this entry is currently selected as the side-by-side comparison target.
    pub is_compared: bool,
}

/// Read-only projection of a memoized side-by-side comparison between two staged ChangeSets.
#[derive(Clone, Debug, PartialEq)]
pub struct ChangeSetComparisonView {
    /// Identifier of the left (selected) ChangeSet.
    pub left_id: String,
    /// Identifier of the right (compared) ChangeSet.
    pub right_id: String,
    /// Semantic diff report for `left_id` against the current disk head.
    pub left_diff: SemanticDiffReport,
    /// Semantic diff report for `right_id` against the current disk head.
    pub right_diff: SemanticDiffReport,
    /// Deterministically sorted canonical paths touched by both ChangeSets.
    pub overlapping_paths: Vec<String>,
    /// Deterministically sorted canonical paths that conflict when merging both ChangeSets.
    pub conflict_paths: Vec<String>,
}

/// Pure read-only overlay snapshot projected from [`PlayerSession`] for deterministic rendering
/// and headless testing.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlaySnapshot {
    /// Active playback timeline mode (`Live` or `Paused { view_tick }`).
    pub mode: PlaybackMode,
    /// Currently displayed simulation tick.
    pub current_tick: u64,
    /// Inclusive `(oldest, latest)` reconstructible tick window from [`tethys_argus::FlightRecorder`].
    pub tick_range: Option<(u64, u64)>,
    /// Inclusive `(oldest_checkpoint, latest)` window from which `Take Control` can branch.
    pub branchable_range: Option<(u64, u64)>,
    /// `true` iff paused and `current_tick` lies within `branchable_range`.
    pub can_take_control: bool,
    /// Active Argus visualization and HUD toggles.
    pub debug_toggles: DebugToggles,
    /// Live performance and memory telemetry snapshot.
    pub metrics: PlayerMetrics,
    /// Optional active selected ChangeSet review projection.
    pub changeset: Option<ChangeSetOverlayView>,
    /// Deterministic read-only view of all queued ChangeSets for swarm review.
    pub changeset_queue: Vec<ChangeSetQueueItemView>,
    /// Optional memoized side-by-side comparison between selected and compared ChangeSets.
    pub changeset_comparison: Option<ChangeSetComparisonView>,
    /// Structured 3-way merge conflicts for the active selected ChangeSet, if any.
    pub active_conflicts: Vec<FieldConflict>,
    /// Optional status, conflict, or error notice to display.
    pub notice: Option<String>,
}

impl OverlaySnapshot {
    /// Projects an [`OverlaySnapshot`] from a borrowed [`PlayerSession`] strictly in memory
    /// (`O(N)` queue read, `O(1)` cached diff/comparison read, ZERO filesystem I/O).
    #[must_use]
    pub fn from_session(session: &PlayerSession) -> Self {
        let mode = session.mode();
        let current_tick = session.current_display_tick();
        let tick_range = session.tick_range();
        let branchable_range = session.branchable_tick_range();
        let can_take_control = match (mode, branchable_range) {
            (PlaybackMode::Paused { view_tick }, Some((oldest_cp, latest))) => {
                view_tick >= oldest_cp && view_tick <= latest
            }
            _ => false,
        };

        let selected_id = session.selected_changeset_id();
        let compared_id = session.compared_changeset_id();
        let queue = session.changeset_queue();

        let changeset = session.changeset().map(|mgr| {
            let cs = mgr.changeset();
            let status = mgr.status();
            ChangeSetOverlayView {
                changeset_id: cs.changeset_id.clone(),
                summary: cs.summary.clone(),
                status,
                critic_check: cs.critic_check.clone(),
                critic_play: cs.critic_play.clone(),
                diff: session.changeset_diff().cloned(),
                can_approve: status == ChangeSetStatus::PendingReview,
                can_revert: matches!(
                    status,
                    ChangeSetStatus::PendingReview
                        | ChangeSetStatus::Approved
                        | ChangeSetStatus::Conflict
                ),
            }
        });

        let changeset_queue: Vec<ChangeSetQueueItemView> = queue
            .entries()
            .values()
            .map(|mgr| {
                let cs = mgr.changeset();
                let id = cs.changeset_id.as_str();
                ChangeSetQueueItemView {
                    changeset_id: cs.changeset_id.clone(),
                    agent_id: cs.agent_id.clone(),
                    summary: cs.summary.clone(),
                    status: mgr.status(),
                    critic_check_passed: cs.critic_check.as_ref().map(|c| c.passed),
                    critic_play_passed: cs.critic_play.as_ref().map(|p| p.passed),
                    conflict_count: queue.get_cached_conflicts(id).len(),
                    is_selected: selected_id == Some(id),
                    is_compared: compared_id == Some(id),
                }
            })
            .collect();

        let changeset_comparison =
            session
                .changeset_comparison()
                .map(|cmp| ChangeSetComparisonView {
                    left_id: cmp.left_id.clone(),
                    right_id: cmp.right_id.clone(),
                    left_diff: cmp.left_diff.clone(),
                    right_diff: cmp.right_diff.clone(),
                    overlapping_paths: cmp.overlapping_paths.clone(),
                    conflict_paths: cmp.conflict_paths.clone(),
                });

        let active_conflicts = session.active_changeset_conflicts().to_vec();

        Self {
            mode,
            current_tick,
            tick_range,
            branchable_range,
            can_take_control,
            debug_toggles: *session.debug_toggles(),
            metrics: *session.metrics(),
            changeset,
            changeset_queue,
            changeset_comparison,
            active_conflicts,
            notice: session.last_changeset_notice().map(str::to_owned),
        }
    }
}

/// Renders the complete Tethys interactive overlay into `ctx`, updates `ui_state.last_layout`,
/// and returns any [`OverlayAction`]s triggered during this frame.
pub fn draw_overlay(
    ctx: &egui::Context,
    snapshot: &OverlaySnapshot,
    ui_state: &mut OverlayUiState,
) -> Vec<OverlayAction> {
    let mut actions = Vec::new();
    let screen_rect = ctx.screen_rect();
    let screen_w = screen_rect.width().max(1.0);

    let mut layout = OverlayLayoutReport {
        viewport_rect: rect_to_array(screen_rect),
        ..OverlayLayoutReport::default()
    };

    // 1. Bottom Time-Travel Bar (always rendered first so top panels clamp strictly above it).
    let time_travel_resp = egui::TopBottomPanel::bottom("tethys_time_travel_bar")
        .resizable(false)
        .frame(Frame::side_top_panel(ctx.style().as_ref()).inner_margin(Margin::symmetric(10, 6)))
        .show(ctx, |ui| {
            draw_time_travel_bar(ui, snapshot, ui_state, &mut actions);
        });
    let time_travel_rect = time_travel_resp.response.rect;
    layout.time_travel_bar = Some(rect_to_array(time_travel_rect));

    let top_available_h =
        (time_travel_rect.top() - screen_rect.top() - PANEL_MARGIN_PT * 2.0).max(64.0);
    let max_combined_w = (screen_w - PANEL_MARGIN_PT * 3.0).max(320.0);
    let left_max_w = (screen_w * 0.34)
        .clamp(220.0, 340.0)
        .min((max_combined_w * 0.44).max(160.0));
    let right_max_w = (screen_w * 0.44)
        .clamp(260.0, 480.0)
        .min((max_combined_w - left_max_w).max(160.0));

    // 2. Top-Left Collapsible Debug & Metrics HUD.
    let debug_inner_w = (left_max_w - 16.0).max(120.0);
    let debug_bottom_limit = (screen_rect.top() + PANEL_MARGIN_PT + top_available_h)
        .min(time_travel_rect.top() - PANEL_MARGIN_PT);
    let debug_resp = egui::Area::new(Id::new("tethys_debug_hud"))
        .fixed_pos(egui::pos2(
            screen_rect.left() + PANEL_MARGIN_PT,
            screen_rect.top() + PANEL_MARGIN_PT,
        ))
        .constrain_to(screen_rect)
        .interactable(true)
        .show(ctx, |ui| {
            Frame::window(ctx.style().as_ref())
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(debug_inner_w);
                    ui.set_max_width(debug_inner_w);
                    ui.set_max_height((top_available_h - 16.0).max(40.0));
                    draw_debug_hud(ui, snapshot, ui_state, debug_bottom_limit, &mut actions);
                });
        });
    layout.debug_panel = Some(rect_to_array(debug_resp.response.rect));

    // 3. Top-Right Multi-ChangeSet Review Panel + Expandable Semantic Diff / Comparison Drawer.
    let show_changeset_panel = snapshot.changeset.is_some() || !snapshot.changeset_queue.is_empty();
    let show_drawer = show_changeset_panel
        && (ui_state.diff_drawer_open || snapshot.changeset_comparison.is_some());
    if show_changeset_panel {
        let cs_max_h = if show_drawer {
            (top_available_h * 0.45).clamp(110.0, top_available_h)
        } else {
            top_available_h
        };
        let cs_bottom_limit = (screen_rect.top() + PANEL_MARGIN_PT + cs_max_h)
            .min(time_travel_rect.top() - PANEL_MARGIN_PT);
        let right_inner_w = (right_max_w - 16.0).max(140.0);
        let right_x = (screen_rect.right() - PANEL_MARGIN_PT - right_max_w)
            .max(debug_resp.response.rect.right() + PANEL_MARGIN_PT);
        let cs_resp = egui::Area::new(Id::new("tethys_changeset_panel"))
            .fixed_pos(egui::pos2(right_x, screen_rect.top() + PANEL_MARGIN_PT))
            .constrain_to(screen_rect)
            .interactable(true)
            .show(ctx, |ui| {
                Frame::window(ctx.style().as_ref())
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_width(right_inner_w);
                        ui.set_max_width(right_inner_w);
                        ui.set_max_height((cs_max_h - 16.0).max(40.0));
                        draw_changeset_panel(
                            ui,
                            snapshot,
                            ui_state
                                .transient_notice
                                .as_deref()
                                .or(snapshot.notice.as_deref()),
                            show_drawer,
                            cs_bottom_limit,
                            &mut actions,
                        );
                    });
            });
        let cs_rect = cs_resp.response.rect;
        layout.changeset_panel = Some(rect_to_array(cs_rect));

        if show_drawer {
            let drawer_top = cs_rect.bottom() + PANEL_MARGIN_PT;
            let drawer_bottom_limit = time_travel_rect.top() - PANEL_MARGIN_PT;
            let drawer_available_h = (drawer_bottom_limit - drawer_top).max(40.0);
            let drawer_resp = egui::Area::new(Id::new("tethys_diff_drawer"))
                .fixed_pos(egui::pos2(right_x, drawer_top))
                .constrain_to(screen_rect)
                .interactable(true)
                .show(ctx, |ui| {
                    Frame::window(ctx.style().as_ref())
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(right_inner_w);
                            ui.set_max_width(right_inner_w);
                            ui.set_max_height((drawer_available_h - 16.0).max(24.0));
                            if let Some(ref cmp) = snapshot.changeset_comparison {
                                draw_comparison_drawer(ui, cmp, drawer_bottom_limit, &mut actions);
                            } else {
                                draw_diff_drawer(
                                    ui,
                                    snapshot.changeset.as_ref().and_then(|c| c.diff.as_ref()),
                                    drawer_bottom_limit,
                                );
                            }
                        });
                });
            layout.diff_drawer = Some(rect_to_array(drawer_resp.response.rect));
        }
    }

    ui_state.last_layout = layout;
    actions
}

/// Applies emitted [`OverlayAction`]s cleanly to `session` and `ui_state`, capturing any runtime
/// error (such as `StaleRevision`, `MergeConflict`, `CriticCheckFailed`, or `RollbackFailed`)
/// into `ui_state.transient_notice` without panicking.
pub fn apply_overlay_actions(
    session: &mut PlayerSession,
    actions: &[OverlayAction],
    ui_state: &mut OverlayUiState,
) {
    for action in actions {
        let result: Result<(), String> = match action {
            OverlayAction::TogglePlayPause => match session.mode() {
                PlaybackMode::Live => session.pause().map(|_| ()).map_err(|e| e.to_string()),
                PlaybackMode::Paused { .. } => session.resume().map_err(|e| e.to_string()),
            },
            OverlayAction::StepBackward => session
                .step_backward()
                .map(|_| ())
                .map_err(|e| e.to_string()),
            OverlayAction::StepForward => session
                .step_forward()
                .map(|_| ())
                .map_err(|e| e.to_string()),
            OverlayAction::ScrubTo(tick) => session
                .scrub_to(*tick)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            OverlayAction::TakeControl => session
                .take_control()
                .map(|_| ())
                .map_err(|e| e.to_string()),
            OverlayAction::SetDebugToggles(toggles) => {
                *session.debug_toggles_mut() = *toggles;
                Ok(())
            }
            OverlayAction::ToggleDiffDrawer => {
                ui_state.diff_drawer_open = !ui_state.diff_drawer_open;
                if !ui_state.diff_drawer_open {
                    let _ = session.set_compare_changeset(None);
                }
                Ok(())
            }
            OverlayAction::ApproveChangeSet => session
                .approve_changeset()
                .map(|_| ())
                .map_err(|e| e.to_string()),
            OverlayAction::RevertChangeSet => session
                .revert_changeset()
                .map(|_| ())
                .map_err(|e| e.to_string()),
            OverlayAction::SelectChangeSet(id) => session
                .select_changeset(Some(id))
                .map_err(|e| e.to_string()),
            OverlayAction::ClearChangeSetSelection => {
                session.select_changeset(None).map_err(|e| e.to_string())
            }
            OverlayAction::SetCompareChangeSet(opt_id) => {
                let res = session
                    .set_compare_changeset(opt_id.as_deref())
                    .map_err(|e| e.to_string());
                if res.is_ok() && opt_id.is_some() {
                    ui_state.diff_drawer_open = true;
                }
                res
            }
            OverlayAction::ApproveChangeSetById(id) => session
                .approve_changeset_by_id(id)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            OverlayAction::RejectChangeSetById(id) => session
                .reject_changeset_by_id(id)
                .map(|_| ())
                .map_err(|e| e.to_string()),
        };

        match result {
            Ok(()) => {
                if matches!(
                    action,
                    OverlayAction::ApproveChangeSet
                        | OverlayAction::RevertChangeSet
                        | OverlayAction::ApproveChangeSetById(_)
                        | OverlayAction::RejectChangeSetById(_)
                        | OverlayAction::SelectChangeSet(_)
                        | OverlayAction::ClearChangeSetSelection
                ) {
                    ui_state.transient_notice = None;
                }
            }
            Err(err_msg) => {
                ui_state.transient_notice = Some(err_msg);
            }
        }
    }
}

fn draw_time_travel_bar(
    ui: &mut egui::Ui,
    snapshot: &OverlaySnapshot,
    ui_state: &OverlayUiState,
    actions: &mut Vec<OverlayAction>,
) {
    ui.horizontal(|ui| {
        let play_pause_label = match snapshot.mode {
            PlaybackMode::Live => "Pause",
            PlaybackMode::Paused { .. } => "Play",
        };
        if ui.button(play_pause_label).clicked() {
            actions.push(OverlayAction::TogglePlayPause);
        }
        if ui.button("Step -1").clicked() {
            actions.push(OverlayAction::StepBackward);
        }
        if ui.button("Step +1").clicked() {
            actions.push(OverlayAction::StepForward);
        }

        let (oldest, latest) = snapshot.tick_range.unwrap_or((0, snapshot.current_tick));
        let mut scrub_tick = snapshot.current_tick.clamp(oldest, latest);

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let take_control_btn =
                ui.add_enabled(snapshot.can_take_control, egui::Button::new("Take Control"));
            if take_control_btn.clicked() {
                actions.push(OverlayAction::TakeControl);
            }

            let (mode_label, mode_color) = match snapshot.mode {
                PlaybackMode::Live => ("LIVE", Color32::from_rgb(76, 209, 122)),
                PlaybackMode::Paused { .. } => ("PAUSED", Color32::from_rgb(245, 194, 66)),
            };
            ui.label(
                RichText::new(format!("{mode_label} T:{}/{latest}", snapshot.current_tick))
                    .strong()
                    .color(mode_color),
            );

            let slider_width = (ui.available_width() - 12.0).max(80.0);
            ui.spacing_mut().slider_width = slider_width;
            let slider = egui::Slider::new(&mut scrub_tick, oldest..=latest)
                .show_value(false)
                .clamping(egui::SliderClamping::Always);
            if ui.add(slider).changed() && scrub_tick != snapshot.current_tick {
                actions.push(OverlayAction::ScrubTo(scrub_tick));
            }
        });
    });

    // If no ChangeSet panel is visible, surface any transient notice concisely in the bottom bar.
    if snapshot.changeset.is_none()
        && snapshot.changeset_queue.is_empty()
        && let Some(notice) = ui_state
            .transient_notice
            .as_deref()
            .or(snapshot.notice.as_deref())
    {
        ui.label(
            RichText::new(notice)
                .small()
                .color(Color32::from_rgb(245, 180, 90)),
        );
    }
}

fn draw_debug_hud(
    ui: &mut egui::Ui,
    snapshot: &OverlaySnapshot,
    ui_state: &mut OverlayUiState,
    panel_bottom_limit: f32,
    actions: &mut Vec<OverlayAction>,
) {
    ui.horizontal(|ui| {
        let toggle_label = if ui_state.debug_expanded {
            "[-] Debug & Metrics"
        } else {
            "[+] Debug & Metrics"
        };
        if ui.button(toggle_label).clicked() {
            ui_state.debug_expanded = !ui_state.debug_expanded;
        }
    });

    if !ui_state.debug_expanded {
        return;
    }

    let scroll_max_h = (panel_bottom_limit - ui.cursor().top() - 8.0).max(24.0);
    ScrollArea::vertical()
        .id_salt("tethys_debug_hud_scroll")
        .max_height(scroll_max_h)
        .show(ui, |ui| {
            let mut toggles = snapshot.debug_toggles;
            let mut changed = false;

            ui.separator();
            ui.horizontal_wrapped(|ui| {
                changed |= ui
                    .checkbox(&mut toggles.show_colliders, "Colliders")
                    .changed();
                changed |= ui
                    .checkbox(&mut toggles.show_velocity, "Velocity")
                    .changed();
                changed |= ui
                    .checkbox(&mut toggles.show_set_of_mark, "Set-of-Mark")
                    .changed();
                changed |= ui.checkbox(&mut toggles.show_navmesh, "Navmesh").changed();
                changed |= ui.checkbox(&mut toggles.show_metrics, "Metrics").changed();
                changed |= ui.checkbox(&mut toggles.tsr_enabled, "TSR").changed();
            });

            ui.horizontal_wrapped(|ui| {
                ui.label("View:");
                for (view, label) in [
                    (DebugView::Final, "Final"),
                    (DebugView::Albedo, "Albedo"),
                    (DebugView::Normals, "Normals"),
                    (DebugView::Depth, "Depth"),
                    (DebugView::MotionVectors, "Motion"),
                    (DebugView::ReactiveMask, "Reactive"),
                    (DebugView::GiProbes, "GI Probes"),
                    (DebugView::Overdraw, "Overdraw"),
                ] {
                    if ui
                        .selectable_label(toggles.debug_view == view, label)
                        .clicked()
                        && toggles.debug_view != view
                    {
                        toggles.debug_view = view;
                        changed = true;
                    }
                }
            });

            if changed {
                actions.push(OverlayAction::SetDebugToggles(toggles));
            }

            if toggles.show_metrics {
                ui.separator();
                let m = &snapshot.metrics;
                let vram_mib = (m.vram_estimate_bytes as f64) / (1024.0 * 1024.0);
                let rec_mib = (m.recorder_bytes as f64) / (1024.0 * 1024.0);
                ui.monospace(format!(
                    "FPS: {:.1} | Frame: {:.2} ms",
                    m.fps, m.frame_time_ms
                ));
                ui.monospace(format!(
                    "Tick: {:.1} us | Cold boot: {:.1} ms",
                    m.last_sim_tick_us, m.cold_boot_ms
                ));
                ui.monospace(format!("Draws: {} | Tris: {}", m.draw_calls, m.triangles));
                ui.monospace(format!(
                    "VRAM: {:.2} MiB | Rec: {:.2} MiB",
                    vram_mib, rec_mib
                ));
                ui.monospace(format!("Entities: {}", m.entity_count));
            }
        });
}

fn status_badge(status: ChangeSetStatus) -> (&'static str, Color32) {
    match status {
        ChangeSetStatus::PendingReview => ("PENDING", Color32::from_rgb(245, 194, 66)),
        ChangeSetStatus::Approved => ("APPROVED", Color32::from_rgb(76, 209, 122)),
        ChangeSetStatus::Reverted => ("REVERTED", Color32::from_rgb(160, 170, 185)),
        ChangeSetStatus::Conflict => ("CONFLICT", Color32::from_rgb(235, 87, 87)),
    }
}

fn draw_changeset_panel(
    ui: &mut egui::Ui,
    snapshot: &OverlaySnapshot,
    notice: Option<&str>,
    diff_drawer_open: bool,
    panel_bottom_limit: f32,
    actions: &mut Vec<OverlayAction>,
) {
    ui.horizontal_wrapped(|ui| {
        if let Some(ref cs) = snapshot.changeset {
            ui.label(RichText::new(format!("ChangeSet: {}", cs.changeset_id)).strong());
            let (status_text, status_color) = status_badge(cs.status);
            ui.label(RichText::new(status_text).strong().color(status_color));
        } else {
            ui.label(
                RichText::new(format!(
                    "ChangeSet Queue ({})",
                    snapshot.changeset_queue.len()
                ))
                .strong(),
            );
        }
    });

    let scroll_max_h = (panel_bottom_limit - ui.cursor().top() - 8.0).max(24.0);
    ScrollArea::vertical()
        .id_salt("tethys_changeset_summary_scroll")
        .max_height(scroll_max_h)
        .show(ui, |ui| {
            // Compact scrollable multi-ChangeSet queue list.
            if !snapshot.changeset_queue.is_empty() {
                ui.label(
                    RichText::new(format!("Queue ({})", snapshot.changeset_queue.len()))
                        .small()
                        .strong(),
                );
                for item in &snapshot.changeset_queue {
                    ui.horizontal_wrapped(|ui| {
                        let (st_text, st_color) = status_badge(item.status);
                        let sel_label = if item.is_selected {
                            format!("[*] {}", item.changeset_id)
                        } else {
                            item.changeset_id.clone()
                        };
                        if ui.selectable_label(item.is_selected, sel_label).clicked() {
                            if item.is_selected {
                                actions.push(OverlayAction::ClearChangeSetSelection);
                            } else {
                                actions.push(OverlayAction::SelectChangeSet(
                                    item.changeset_id.clone(),
                                ));
                            }
                        }

                        if let Some(ref agent) = item.agent_id {
                            ui.label(
                                RichText::new(format!("@{agent}"))
                                    .small()
                                    .color(Color32::from_rgb(130, 195, 255)),
                            );
                        }

                        ui.label(RichText::new(st_text).small().strong().color(st_color));

                        if let Some(passed) = item.critic_check_passed {
                            let (txt, col) = if passed {
                                ("chk:OK", Color32::from_rgb(76, 209, 122))
                            } else {
                                ("chk:FAIL", Color32::from_rgb(235, 87, 87))
                            };
                            ui.label(RichText::new(txt).small().color(col));
                        }
                        if let Some(passed) = item.critic_play_passed {
                            let (txt, col) = if passed {
                                ("play:OK", Color32::from_rgb(76, 209, 122))
                            } else {
                                ("play:FAIL", Color32::from_rgb(235, 87, 87))
                            };
                            ui.label(RichText::new(txt).small().color(col));
                        }
                        if item.conflict_count > 0 {
                            ui.label(
                                RichText::new(format!("{} conflict(s)", item.conflict_count))
                                    .small()
                                    .color(Color32::from_rgb(235, 87, 87)),
                            );
                        }

                        if snapshot.changeset.is_some() && !item.is_selected {
                            let cmp_label = if item.is_compared {
                                "Uncompare"
                            } else {
                                "Compare"
                            };
                            if ui.small_button(cmp_label).clicked() {
                                if item.is_compared {
                                    actions.push(OverlayAction::SetCompareChangeSet(None));
                                } else {
                                    actions.push(OverlayAction::SetCompareChangeSet(Some(
                                        item.changeset_id.clone(),
                                    )));
                                }
                            }
                        }
                    });
                }
                if snapshot.changeset.is_some() {
                    ui.separator();
                }
            }

            if let Some(ref cs) = snapshot.changeset {
                if !cs.summary.is_empty() {
                    ui.label(&cs.summary);
                }

                ui.horizontal_wrapped(|ui| {
                    if let Some(ref play) = cs.critic_play {
                        let (badge, color) = if play.passed {
                            ("PASS", Color32::from_rgb(76, 209, 122))
                        } else {
                            ("FAIL", Color32::from_rgb(235, 87, 87))
                        };
                        ui.label(
                            RichText::new(format!(
                                "critic.play: {badge} ({} pass / {} fail)",
                                play.assertions_passed, play.assertions_failed
                            ))
                            .strong()
                            .color(color),
                        );
                    }

                    if let Some(ref check) = cs.critic_check {
                        let (badge, color) = if check.passed {
                            ("PASS", Color32::from_rgb(76, 209, 122))
                        } else {
                            ("FAIL", Color32::from_rgb(235, 87, 87))
                        };
                        ui.label(
                            RichText::new(format!(
                                "critic.check: {badge} ({} err / {} warn)",
                                check.error_count, check.warning_count
                            ))
                            .color(color),
                        );
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(cs.can_approve, egui::Button::new("Approve"))
                        .clicked()
                    {
                        actions.push(OverlayAction::ApproveChangeSetById(cs.changeset_id.clone()));
                    }
                    let diff_label = if diff_drawer_open {
                        "Hide Diff"
                    } else {
                        "Diff"
                    };
                    if ui.button(diff_label).clicked() {
                        actions.push(OverlayAction::ToggleDiffDrawer);
                    }
                    let reject_label = match cs.status {
                        ChangeSetStatus::Approved => "Revert",
                        _ => "Reject",
                    };
                    if ui
                        .add_enabled(cs.can_revert, egui::Button::new(reject_label))
                        .clicked()
                    {
                        actions.push(OverlayAction::RejectChangeSetById(cs.changeset_id.clone()));
                    }
                    if !snapshot.changeset_queue.is_empty() && ui.button("Clear").clicked() {
                        actions.push(OverlayAction::ClearChangeSetSelection);
                    }
                });

                if !snapshot.active_conflicts.is_empty() {
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "Merge Conflicts ({})",
                            snapshot.active_conflicts.len()
                        ))
                        .strong()
                        .color(Color32::from_rgb(235, 87, 87)),
                    );
                    for conflict in &snapshot.active_conflicts {
                        ui.monospace(format!("! {}", conflict.path));
                        ui.monospace(format!("  base: {}", conflict.base));
                        ui.monospace(format!("  head: {}", conflict.head));
                        ui.monospace(format!("  incoming: {}", conflict.incoming));
                    }
                }
            }

            if let Some(msg) = notice {
                ui.separator();
                ui.label(
                    RichText::new(msg)
                        .small()
                        .color(Color32::from_rgb(245, 180, 90)),
                );
            }
        });
}

fn draw_comparison_drawer(
    ui: &mut egui::Ui,
    cmp: &ChangeSetComparisonView,
    panel_bottom_limit: f32,
    actions: &mut Vec<OverlayAction>,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("Compare: {} vs {}", cmp.left_id, cmp.right_id)).strong());
        if ui.small_button("Close Compare").clicked() {
            actions.push(OverlayAction::SetCompareChangeSet(None));
        }
    });
    ui.separator();

    let scroll_max_h = (panel_bottom_limit - ui.cursor().top() - 8.0).max(24.0);
    ScrollArea::both()
        .id_salt("tethys_comparison_drawer_scroll")
        .max_height(scroll_max_h)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            if cmp.conflict_paths.is_empty() && cmp.overlapping_paths.is_empty() {
                ui.label(
                    RichText::new("DISJOINT: Zero overlapping paths (auto-mergeable)")
                        .strong()
                        .color(Color32::from_rgb(76, 209, 122)),
                );
            } else if cmp.conflict_paths.is_empty() {
                ui.label(
                    RichText::new(format!(
                        "OVERLAPPING ({}) - Disjoint hunks (auto-mergeable)",
                        cmp.overlapping_paths.len()
                    ))
                    .strong()
                    .color(Color32::from_rgb(245, 194, 66)),
                );
                for path in &cmp.overlapping_paths {
                    ui.monospace(format!("  [~] {path}"));
                }
            } else {
                ui.label(
                    RichText::new(format!("CONFLICTS ({})", cmp.conflict_paths.len()))
                        .strong()
                        .color(Color32::from_rgb(235, 87, 87)),
                );
                for path in &cmp.conflict_paths {
                    ui.monospace(format!("  [!] {path}"));
                }
                if !cmp.overlapping_paths.is_empty() {
                    ui.label(
                        RichText::new(format!("Overlapping ({})", cmp.overlapping_paths.len()))
                            .small()
                            .color(Color32::from_rgb(245, 194, 66)),
                    );
                    for path in &cmp.overlapping_paths {
                        ui.monospace(format!("  [~] {path}"));
                    }
                }
            }

            ui.separator();
            ui.label(RichText::new(format!("Left: {}", cmp.left_id)).strong());
            draw_diff_report_contents(ui, &cmp.left_diff);

            ui.separator();
            ui.label(RichText::new(format!("Right: {}", cmp.right_id)).strong());
            draw_diff_report_contents(ui, &cmp.right_diff);
        });
}

fn draw_diff_drawer(ui: &mut egui::Ui, diff: Option<&SemanticDiffReport>, panel_bottom_limit: f32) {
    ui.label(RichText::new("Semantic Diff").strong());
    ui.separator();

    let scroll_max_h = (panel_bottom_limit - ui.cursor().top() - 8.0).max(24.0);
    ScrollArea::both()
        .id_salt("tethys_diff_drawer_scroll")
        .max_height(scroll_max_h)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            let Some(report) = diff else {
                ui.label("No semantic diff available.");
                return;
            };
            draw_diff_report_contents(ui, report);
        });
}

fn draw_diff_report_contents(ui: &mut egui::Ui, report: &SemanticDiffReport) {
    if report.is_empty() {
        ui.label("No changes in this ChangeSet.");
        return;
    }

    let mut rendered_section = false;

    if !report.entities.is_empty() {
        rendered_section = true;
        ui.label(RichText::new(format!("Entities ({})", report.entities.len())).strong());
        for entity in &report.entities {
            let kind_tag = match entity.kind {
                EntityDiffKind::Added => "+",
                EntityDiffKind::Removed => "-",
                EntityDiffKind::Modified => "~",
            };
            ui.monospace(format!(
                "[{kind_tag}] {}/{}/{}",
                entity.scene, entity.layer, entity.entity_id
            ));
            for fc in &entity.field_changes {
                let before = fc
                    .before
                    .as_ref()
                    .map_or_else(|| "<none>".to_owned(), ToString::to_string);
                let after = fc
                    .after
                    .as_ref()
                    .map_or_else(|| "<none>".to_owned(), ToString::to_string);
                ui.monospace(format!(
                    "  {}.{}: {before} -> {after}",
                    fc.component, fc.field_path
                ));
            }
        }
    }

    draw_document_diff_section(ui, "Prefabs", &report.prefabs, &mut rendered_section);
    draw_document_diff_section(ui, "UI Documents", &report.ui_docs, &mut rendered_section);

    if !report.scripts.is_empty() {
        if rendered_section {
            ui.separator();
        }
        rendered_section = true;
        ui.label(RichText::new(format!("Scripts ({})", report.scripts.len())).strong());
        for script in &report.scripts {
            ui.monospace(format!(
                "{} (+{} / -{})",
                script.path, script.added_lines, script.removed_lines
            ));
            for hunk in &script.unified_hunks {
                ui.monospace(hunk);
            }
        }
    }

    if !report.shaders.is_empty() {
        if rendered_section {
            ui.separator();
        }
        ui.label(RichText::new(format!("Shaders ({})", report.shaders.len())).strong());
        for shader in &report.shaders {
            ui.monospace(format!(
                "{} (+{} / -{})",
                shader.path, shader.added_lines, shader.removed_lines
            ));
            for hunk in &shader.unified_hunks {
                ui.monospace(hunk);
            }
        }
    }
}

fn draw_document_diff_section(
    ui: &mut egui::Ui,
    title: &str,
    docs: &[crate::changeset::DocumentDiffSummary],
    rendered_section: &mut bool,
) {
    if docs.is_empty() {
        return;
    }
    if *rendered_section {
        ui.separator();
    }
    *rendered_section = true;
    ui.label(RichText::new(format!("{title} ({})", docs.len())).strong());
    for doc in docs {
        let kind_tag = match doc.kind {
            DocumentDiffKind::Added => "+",
            DocumentDiffKind::Removed => "-",
            DocumentDiffKind::Modified => "~",
        };
        ui.monospace(format!("[{kind_tag}] {}", doc.path));
    }
}

#[inline]
const fn rect_to_array(rect: Rect) -> [f32; 4] {
    [rect.min.x, rect.min.y, rect.max.x, rect.max.y]
}

#[inline]
fn rect_from_array(arr: [f32; 4]) -> Option<Rect> {
    if arr.iter().all(|v| v.is_finite()) {
        Some(Rect::from_min_max(
            egui::pos2(arr[0], arr[1]),
            egui::pos2(arr[2], arr[3]),
        ))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::changeset::{
        DocumentDiffSummary, EntitySemanticDiff, FieldChange, ScriptDiffKind, ScriptSemanticDiff,
    };
    use egui::Vec2;
    use serde_json::json;

    fn collect_shape_texts(shape: &egui::Shape, out: &mut Vec<String>) {
        match shape {
            egui::Shape::Text(text) => out.push(text.galley.text().to_owned()),
            egui::Shape::Vec(children) => {
                for child in children {
                    collect_shape_texts(child, out);
                }
            }
            _ => {}
        }
    }

    fn sample_overlay_snapshot(mode: PlaybackMode, can_take_control: bool) -> OverlaySnapshot {
        let diff = SemanticDiffReport {
            entities: vec![EntitySemanticDiff {
                scene: "scenes/arena".to_owned(),
                layer: "actors".to_owned(),
                entity_id: "hero".to_owned(),
                kind: EntityDiffKind::Modified,
                field_changes: vec![FieldChange {
                    component: "Transform3D".to_owned(),
                    field_path: "position".to_owned(),
                    before: Some(json!([0.0, 1.0, 0.0])),
                    after: Some(json!([2.5, 1.0, 0.0])),
                }],
            }],
            prefabs: Vec::new(),
            ui_docs: Vec::new(),
            scripts: vec![ScriptSemanticDiff {
                path: "scripts/controller.luau".to_owned(),
                kind: ScriptDiffKind::Modified,
                added_lines: 2,
                removed_lines: 1,
                unified_hunks: vec![
                    "@@ -1,2 +1,3 @@\n-local speed = 4\n+local speed = 6\n+-- tuned".to_owned(),
                ],
            }],
            shaders: Vec::new(),
        };

        OverlaySnapshot {
            mode,
            current_tick: 42,
            tick_range: Some((0, 120)),
            branchable_range: Some((30, 120)),
            can_take_control,
            debug_toggles: DebugToggles {
                show_colliders: true,
                show_velocity: true,
                show_set_of_mark: false,
                debug_view: DebugView::Final,
                show_metrics: true,
                ..DebugToggles::default()
            },
            metrics: PlayerMetrics {
                fps: 60.0,
                frame_time_ms: 16.6,
                last_sim_tick_us: 145.0,
                draw_calls: 24,
                triangles: 14_200,
                vram_estimate_bytes: 16 * 1024 * 1024,
                entity_count: 18,
                recorder_bytes: 512 * 1024,
                cold_boot_ms: 112.4,
            },
            changeset: Some(ChangeSetOverlayView {
                changeset_id: "cs-jump-tune-01".to_owned(),
                summary: "Increase hero jump impulse and adjust spawn height".to_owned(),
                status: ChangeSetStatus::PendingReview,
                critic_check: Some(CriticCheckSummary {
                    passed: true,
                    error_count: 0,
                    warning_count: 1,
                    summary: "Static validation passed".to_owned(),
                }),
                critic_play: Some(CriticPlaySummary {
                    passed: true,
                    run_id: Some("run-001".to_owned()),
                    seeds_run: 3,
                    ticks_executed: 600,
                    assertions_passed: 9,
                    assertions_failed: 0,
                    summary: "All playtest assertions passed".to_owned(),
                    replay_path: None,
                }),
                diff: Some(diff),
                can_approve: true,
                can_revert: true,
            }),
            changeset_queue: Vec::new(),
            changeset_comparison: None,
            active_conflicts: Vec::new(),
            notice: Some("Previewing ChangeSet 'cs-jump-tune-01' in memory".to_owned()),
        }
    }

    #[test]
    fn overlay_layout_clamps_without_overlap_across_720p_ultrawide_and_4k_dpi() {
        let viewports = [
            ("720p", 1280.0_f32, 720.0_f32, 1.0_f32),
            ("ultrawide_21_9", 2560.0_f32, 1080.0_f32, 1.0_f32),
            ("4k_dpi_2x", 3840.0_f32, 2160.0_f32, 2.0_f32),
        ];

        let snapshot = sample_overlay_snapshot(PlaybackMode::Paused { view_tick: 42 }, true);

        for (label, phys_w, phys_h, ppp) in viewports {
            let ctx = egui::Context::default();
            ctx.set_fonts(crate::default_overlay_font_definitions());
            let mut ui_state = OverlayUiState {
                debug_expanded: true,
                diff_drawer_open: true,
                ..OverlayUiState::default()
            };

            let logical_w = phys_w / ppp;
            let logical_h = phys_h / ppp;

            // Run two passes so egui settles auto-sized area rects.
            for _ in 0..2 {
                let raw_input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        Vec2::new(logical_w, logical_h),
                    )),
                    ..Default::default()
                };
                ctx.set_pixels_per_point(ppp);
                let _ = ctx.run(raw_input, |ctx| {
                    let _ = draw_overlay(ctx, &snapshot, &mut ui_state);
                });
            }

            let report = ui_state.last_layout;
            assert!(
                report.time_travel_bar.is_some(),
                "{label}: time_travel_bar missing"
            );
            assert!(report.debug_panel.is_some(), "{label}: debug_panel missing");
            assert!(
                report.changeset_panel.is_some(),
                "{label}: changeset_panel missing"
            );
            assert!(report.diff_drawer.is_some(), "{label}: diff_drawer missing");
            assert!(
                !report.has_overlap_or_clipping(),
                "{label}: overlap or clipping detected in layout {report:?}"
            );
        }
    }

    #[test]
    fn overlay_emits_actions_and_gates_take_control_on_branchable_range() {
        let ctx = egui::Context::default();
        ctx.set_fonts(crate::default_overlay_font_definitions());
        let mut ui_state = OverlayUiState::default();

        // First settle layout on a 1280x720 viewport with Take Control disabled (`can_take_control = false`).
        let snapshot_blocked =
            sample_overlay_snapshot(PlaybackMode::Paused { view_tick: 10 }, false);
        let screen_rect = Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(1280.0, 720.0));
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen_rect),
                ..Default::default()
            },
            |ctx| {
                let actions = draw_overlay(ctx, &snapshot_blocked, &mut ui_state);
                assert!(actions.is_empty());
            },
        );

        // Locate the "Play" button inside the time-travel bar by clicking near the left edge of
        // the bottom bar and verify TogglePlayPause is emitted.
        let bar = ui_state
            .last_layout
            .time_travel_bar
            .expect("time_travel_bar rect");
        let play_click_pos = egui::pos2(bar[0] + 28.0, (bar[1] + bar[3]) * 0.5);

        let mut emitted = Vec::new();
        for pressed in [true, false] {
            let raw_input = egui::RawInput {
                screen_rect: Some(screen_rect),
                events: vec![
                    egui::Event::PointerMoved(play_click_pos),
                    egui::Event::PointerButton {
                        pos: play_click_pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            };
            let _ = ctx.run(raw_input, |ctx| {
                emitted.extend(draw_overlay(ctx, &snapshot_blocked, &mut ui_state));
            });
        }
        assert!(
            emitted.contains(&OverlayAction::TogglePlayPause),
            "expected TogglePlayPause action, got {emitted:?}"
        );

        // Clicking Take Control while `can_take_control == false` must NOT emit TakeControl.
        let take_ctrl_pos = egui::pos2(bar[2] - 48.0, (bar[1] + bar[3]) * 0.5);
        let mut blocked_emitted = Vec::new();
        for pressed in [true, false] {
            let raw_input = egui::RawInput {
                screen_rect: Some(screen_rect),
                events: vec![
                    egui::Event::PointerMoved(take_ctrl_pos),
                    egui::Event::PointerButton {
                        pos: take_ctrl_pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            };
            let _ = ctx.run(raw_input, |ctx| {
                blocked_emitted.extend(draw_overlay(ctx, &snapshot_blocked, &mut ui_state));
            });
        }
        assert!(
            !blocked_emitted.contains(&OverlayAction::TakeControl),
            "TakeControl must be gated when can_take_control == false, got {blocked_emitted:?}"
        );

        // Now enable `can_take_control == true`, run one settle frame so egui updates widget
        // hit-testing senses, and verify TakeControl is emitted when clicked.
        let snapshot_enabled =
            sample_overlay_snapshot(PlaybackMode::Paused { view_tick: 42 }, true);
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen_rect),
                ..Default::default()
            },
            |ctx| {
                let _ = draw_overlay(ctx, &snapshot_enabled, &mut ui_state);
            },
        );
        let mut enabled_emitted = Vec::new();
        for pressed in [true, false] {
            let raw_input = egui::RawInput {
                screen_rect: Some(screen_rect),
                events: vec![
                    egui::Event::PointerMoved(take_ctrl_pos),
                    egui::Event::PointerButton {
                        pos: take_ctrl_pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            };
            let _ = ctx.run(raw_input, |ctx| {
                enabled_emitted.extend(draw_overlay(ctx, &snapshot_enabled, &mut ui_state));
            });
        }
        assert!(
            enabled_emitted.contains(&OverlayAction::TakeControl),
            "expected TakeControl when can_take_control == true, got {enabled_emitted:?}"
        );
    }

    #[test]
    fn diff_drawer_renders_prefabs_and_ui_docs_without_entities_or_scripts() {
        let mut snapshot = sample_overlay_snapshot(PlaybackMode::Live, false);
        if let Some(ref mut cs) = snapshot.changeset {
            cs.diff = Some(SemanticDiffReport {
                entities: Vec::new(),
                prefabs: vec![DocumentDiffSummary {
                    path: "prefabs/enemy.prefab.json".to_owned(),
                    kind: DocumentDiffKind::Modified,
                }],
                ui_docs: vec![DocumentDiffSummary {
                    path: "ui/hud.ui.json".to_owned(),
                    kind: DocumentDiffKind::Added,
                }],
                scripts: Vec::new(),
                shaders: Vec::new(),
            });
        }

        let ctx = egui::Context::default();
        ctx.set_fonts(crate::default_overlay_font_definitions());
        let mut ui_state = OverlayUiState {
            debug_expanded: true,
            diff_drawer_open: true,
            ..OverlayUiState::default()
        };

        let mut last_texts = Vec::new();
        for _ in 0..2 {
            let raw_input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    Vec2::new(1280.0, 720.0),
                )),
                ..Default::default()
            };
            let full_output = ctx.run(raw_input, |ctx| {
                let _ = draw_overlay(ctx, &snapshot, &mut ui_state);
            });
            last_texts.clear();
            for clipped in &full_output.shapes {
                collect_shape_texts(&clipped.shape, &mut last_texts);
            }
        }

        assert!(
            ui_state.last_layout.diff_drawer.is_some(),
            "expected diff_drawer rect"
        );
        assert!(
            !ui_state.last_layout.has_overlap_or_clipping(),
            "unexpected overlap or clipping: {:?}",
            ui_state.last_layout
        );
        assert!(
            last_texts.iter().any(|t| t.contains("Prefabs (1)")),
            "expected Prefabs header in diff drawer, got {last_texts:?}"
        );
        assert!(
            last_texts
                .iter()
                .any(|t| t.contains("[~] prefabs/enemy.prefab.json")),
            "expected prefab entry in diff drawer, got {last_texts:?}"
        );
        assert!(
            last_texts.iter().any(|t| t.contains("UI Documents (1)")),
            "expected UI Documents header in diff drawer, got {last_texts:?}"
        );
        assert!(
            last_texts.iter().any(|t| t.contains("[+] ui/hud.ui.json")),
            "expected UI document entry in diff drawer, got {last_texts:?}"
        );
        assert!(
            !last_texts
                .iter()
                .any(|t| t.contains("No changes in this ChangeSet.")),
            "diff drawer should not report empty when prefabs/ui_docs are present"
        );
    }

    #[test]
    fn overlay_clamps_long_128_char_changeset_id_and_summary_without_overlap_on_720p() {
        let mut snapshot = sample_overlay_snapshot(PlaybackMode::Paused { view_tick: 42 }, true);
        let long_id = "cs-".to_owned() + &"segment-".repeat(15) + "end01";
        assert_eq!(long_id.len(), 128);
        let long_summary = "Detailed multi-line summary describing extensive physics tuning, camera framing, prefab adjustments, and deterministic verification results. ".repeat(12);
        let long_notice = "Warning: workspace revision conflict notice with detailed diagnostics for human review before approving or reverting staged changes. ".repeat(8);

        if let Some(ref mut cs) = snapshot.changeset {
            cs.changeset_id = long_id;
            cs.summary = long_summary;
        }
        snapshot.notice = Some(long_notice);

        for diff_drawer_open in [false, true] {
            let ctx = egui::Context::default();
            ctx.set_fonts(crate::default_overlay_font_definitions());
            let mut ui_state = OverlayUiState {
                debug_expanded: true,
                diff_drawer_open,
                ..OverlayUiState::default()
            };

            for _ in 0..3 {
                let raw_input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        Vec2::new(1280.0, 720.0),
                    )),
                    ..Default::default()
                };
                let _ = ctx.run(raw_input, |ctx| {
                    let _ = draw_overlay(ctx, &snapshot, &mut ui_state);
                });
            }

            let report = ui_state.last_layout;
            assert!(
                !report.has_overlap_or_clipping(),
                "diff_drawer_open={diff_drawer_open}: overlap or clipping detected in layout {report:?}"
            );
        }
    }

    #[test]
    fn debug_hud_renders_motion_reactive_gi_probes_and_tsr_controls_without_clipping() {
        let snapshot = sample_overlay_snapshot(PlaybackMode::Live, false);
        for (label, width, height) in [
            ("720p", 1280.0_f32, 720.0_f32),
            ("1080p", 1920.0_f32, 1080.0_f32),
        ] {
            let ctx = egui::Context::default();
            ctx.set_fonts(crate::default_overlay_font_definitions());
            let mut ui_state = OverlayUiState {
                debug_expanded: true,
                diff_drawer_open: false,
                ..OverlayUiState::default()
            };

            let mut last_texts = Vec::new();
            for _ in 0..2 {
                let raw_input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        Vec2::new(width, height),
                    )),
                    ..Default::default()
                };
                let full_output = ctx.run(raw_input, |ctx| {
                    let _ = draw_overlay(ctx, &snapshot, &mut ui_state);
                });
                last_texts.clear();
                for clipped in &full_output.shapes {
                    collect_shape_texts(&clipped.shape, &mut last_texts);
                }
            }

            assert!(
                !ui_state.last_layout.has_overlap_or_clipping(),
                "{label}: unexpected overlap or clipping with TSR/Motion/Reactive/GI Probes controls: {:?}",
                ui_state.last_layout
            );
            for expected in [
                "Navmesh",
                "TSR",
                "Motion",
                "Reactive",
                "GI Probes",
                "Overdraw",
            ] {
                assert!(
                    last_texts.iter().any(|t| t == expected),
                    "{label}: expected debug HUD control '{expected}' to be rendered, got {last_texts:?}"
                );
            }
        }
    }

    #[test]
    fn multi_changeset_queue_conflicts_and_comparison_layout_clamps_across_720p_ultrawide_4k() {
        let mut snapshot = sample_overlay_snapshot(PlaybackMode::Paused { view_tick: 42 }, true);
        snapshot.changeset_queue = vec![
            ChangeSetQueueItemView {
                changeset_id: "cs_agent_level_01".to_owned(),
                agent_id: Some("agent_level".to_owned()),
                summary: "Tune hero jump curve and spawn goal".to_owned(),
                status: ChangeSetStatus::PendingReview,
                critic_check_passed: Some(true),
                critic_play_passed: Some(true),
                conflict_count: 0,
                is_selected: true,
                is_compared: false,
            },
            ChangeSetQueueItemView {
                changeset_id: "cs_agent_lighting_02".to_owned(),
                agent_id: Some("agent_lighting".to_owned()),
                summary: "Adjust arena directional sun and toon shader".to_owned(),
                status: ChangeSetStatus::PendingReview,
                critic_check_passed: Some(true),
                critic_play_passed: None,
                conflict_count: 0,
                is_selected: false,
                is_compared: true,
            },
            ChangeSetQueueItemView {
                changeset_id: "cs_agent_ai_03".to_owned(),
                agent_id: Some("agent_ai".to_owned()),
                summary: "Modify hero patrol waypoint (conflicting)".to_owned(),
                status: ChangeSetStatus::Conflict,
                critic_check_passed: Some(false),
                critic_play_passed: Some(false),
                conflict_count: 1,
                is_selected: false,
                is_compared: false,
            },
            ChangeSetQueueItemView {
                changeset_id: "cs_agent_audio_04".to_owned(),
                agent_id: Some("agent_audio".to_owned()),
                summary: "Add ambient arena wind loop".to_owned(),
                status: ChangeSetStatus::Approved,
                critic_check_passed: Some(true),
                critic_play_passed: Some(true),
                conflict_count: 0,
                is_selected: false,
                is_compared: false,
            },
        ];
        snapshot.active_conflicts = vec![FieldConflict {
            path: "scenes/arena/layers/actors.layer.json::hero.Transform3D.pos".to_owned(),
            file: "scenes/arena/layers/actors.layer.json".to_owned(),
            entity_id: Some("hero".to_owned()),
            component_name: Some("Transform3D".to_owned()),
            field_path: Some("pos".to_owned()),
            base: json!([0.0, 1.0, 0.0]),
            head: json!([2.5, 1.0, 0.0]),
            incoming: json!([-3.0, 1.0, 0.0]),
        }];

        let cmp_view = ChangeSetComparisonView {
            left_id: "cs_agent_level_01".to_owned(),
            right_id: "cs_agent_lighting_02".to_owned(),
            left_diff: snapshot.changeset.as_ref().unwrap().diff.clone().unwrap(),
            right_diff: SemanticDiffReport {
                shaders: vec![ScriptSemanticDiff {
                    path: "shaders/toon.slang".to_owned(),
                    kind: ScriptDiffKind::Added,
                    added_lines: 3,
                    removed_lines: 0,
                    unified_hunks: vec!["@@ -0,0 +1,3 @@\n+// toon\n".to_owned()],
                }],
                ..SemanticDiffReport::default()
            },
            overlapping_paths: vec!["scripts/controller.luau".to_owned()],
            conflict_paths: vec![
                "scenes/arena/layers/actors.layer.json::hero.Transform3D.pos".to_owned(),
            ],
        };

        let viewports = [
            ("720p", 1280.0_f32, 720.0_f32, 1.0_f32),
            ("ultrawide_21_9", 2560.0_f32, 1080.0_f32, 1.0_f32),
            ("4k_dpi_2x", 3840.0_f32, 2160.0_f32, 2.0_f32),
        ];

        for show_compare in [false, true] {
            let mut snap = snapshot.clone();
            snap.changeset_comparison = show_compare.then(|| cmp_view.clone());

            for (label, phys_w, phys_h, ppp) in viewports {
                let ctx = egui::Context::default();
                ctx.set_fonts(crate::default_overlay_font_definitions());
                let mut ui_state = OverlayUiState {
                    debug_expanded: true,
                    diff_drawer_open: true,
                    ..OverlayUiState::default()
                };

                let logical_w = phys_w / ppp;
                let logical_h = phys_h / ppp;

                let mut last_texts = Vec::new();
                for _ in 0..3 {
                    let raw_input = egui::RawInput {
                        screen_rect: Some(Rect::from_min_size(
                            egui::pos2(0.0, 0.0),
                            Vec2::new(logical_w, logical_h),
                        )),
                        ..Default::default()
                    };
                    ctx.set_pixels_per_point(ppp);
                    let full_output = ctx.run(raw_input, |ctx| {
                        let _ = draw_overlay(ctx, &snap, &mut ui_state);
                    });
                    last_texts.clear();
                    for clipped in &full_output.shapes {
                        collect_shape_texts(&clipped.shape, &mut last_texts);
                    }
                }

                let report = ui_state.last_layout;
                assert!(
                    report.changeset_panel.is_some(),
                    "{label} (compare={show_compare}): changeset_panel missing"
                );
                assert!(
                    report.diff_drawer.is_some(),
                    "{label} (compare={show_compare}): diff_drawer missing"
                );
                assert!(
                    !report.has_overlap_or_clipping(),
                    "{label} (compare={show_compare}): overlap or clipping detected in {report:?}"
                );
                assert!(
                    last_texts.iter().any(|t| t.contains("Queue (4)")),
                    "{label}: expected Queue (4) header"
                );
                if show_compare {
                    assert!(
                        last_texts
                            .iter()
                            .any(|t| t
                                .contains("Compare: cs_agent_level_01 vs cs_agent_lighting_02")),
                        "{label}: expected comparison drawer header"
                    );
                }
            }
        }
    }

    #[test]
    fn clicking_overlay_with_pointer_consumed_preserves_held_gameplay_movement_key() {
        use crate::input::InputState;
        use tethys_sim::KeyCode as SimKeyCode;
        use winit::event::{ElementState, MouseButton, WindowEvent};
        use winit::keyboard::KeyCode as WinitKeyCode;

        let ctx = egui::Context::default();
        ctx.set_fonts(crate::default_overlay_font_definitions());
        let mut ui_state = OverlayUiState::default();
        let snapshot = sample_overlay_snapshot(PlaybackMode::Live, false);
        let screen_rect = Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(1280.0, 720.0));

        // Run a frame so overlay panels exist while `wants_keyboard_input == false`.
        for _ in 0..2 {
            let _ = ctx.run(
                egui::RawInput {
                    screen_rect: Some(screen_rect),
                    ..Default::default()
                },
                |ctx| {
                    let _ = draw_overlay(ctx, &snapshot, &mut ui_state);
                },
            );
        }
        assert!(
            !ctx.wants_keyboard_input(),
            "overlay without focused text box must not claim keyboard focus"
        );

        let mut input = InputState::new();
        let initial_gate = overlay_input_gate_from_context(&ctx, false, false);
        assert!(!initial_gate.egui_wants_keyboard);

        // Player holds KeyW to move in the game viewport.
        assert!(input.on_gated_key_event(WinitKeyCode::KeyW, true, initial_gate));
        assert!(input.held_keys().contains(&SimKeyCode::KeyW));
        let _ = input.drain_tick_input(0);

        // User clicks an overlay button: `egui_winit` reports `consumed = true` for `MouseInput`,
        // while `ctx.wants_keyboard_input()` remains `false`.
        let click_event = WindowEvent::MouseInput {
            device_id: winit::event::DeviceId::dummy(),
            state: ElementState::Pressed,
            button: MouseButton::Left,
        };
        let click_gate = overlay_input_gate_for_window_event(&ctx, &click_event, true);
        assert!(
            click_gate.egui_wants_pointer,
            "consumed MouseInput must gate pointer events"
        );
        assert!(
            !click_gate.egui_wants_keyboard,
            "consumed MouseInput must NOT gate keyboard events when wants_keyboard_input == false"
        );

        // Focus transition only affects pointer; held KeyW MUST remain latched!
        input.on_overlay_focus_changed(initial_gate, click_gate);
        assert!(
            input.held_keys().contains(&SimKeyCode::KeyW),
            "clicking overlay must NOT drop held gameplay movement key KeyW"
        );
        assert!(
            !input.has_pending_events(),
            "no spurious KeyW release should be queued"
        );
        // The pointer click itself is still blocked from reaching gameplay.
        assert!(!input.on_gated_mouse_button(MouseButton::Left, true, click_gate));
        assert!(input.held_buttons().is_empty());

        // When egui explicitly consumes a keyboard event (or claims keyboard focus), THEN the
        // held KeyW is cleanly released.
        let kb_gate = overlay_input_gate_from_context(&ctx, false, true);
        assert!(kb_gate.egui_wants_keyboard);
        input.on_overlay_focus_changed(click_gate, kb_gate);
        assert!(input.held_keys().is_empty());
    }
}
