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
    SemanticDiffReport,
};
use crate::scene_bridge::DebugToggles;
use crate::session::{PlaybackMode, PlayerMetrics, PlayerSession};

/// Outer margin (in logical points) separating floating overlay panels from viewport edges and
/// from one another.
const PANEL_MARGIN_PT: f32 = 8.0;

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
    /// Atomically approve and persist the staged ChangeSet to disk.
    ApproveChangeSet,
    /// Revert the staged or approved ChangeSet.
    RevertChangeSet,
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
    /// Optional semantic entity/document/script diff report.
    pub diff: Option<SemanticDiffReport>,
    /// Whether the `Approve` button should be enabled.
    pub can_approve: bool,
    /// Whether the `Revert` button should be enabled.
    pub can_revert: bool,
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
    /// Optional staged ChangeSet review projection.
    pub changeset: Option<ChangeSetOverlayView>,
    /// Optional status, conflict, or error notice to display.
    pub notice: Option<String>,
}

impl OverlaySnapshot {
    /// Projects an [`OverlaySnapshot`] from a borrowed [`PlayerSession`].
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
                    ChangeSetStatus::PendingReview | ChangeSetStatus::Approved
                ),
            }
        });

        Self {
            mode,
            current_tick,
            tick_range,
            branchable_range,
            can_take_control,
            debug_toggles: *session.debug_toggles(),
            metrics: *session.metrics(),
            changeset,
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

    // 3. Top-Right ChangeSet Review Bar + Expandable Semantic Diff Drawer.
    if let Some(ref cs) = snapshot.changeset {
        let cs_max_h = if ui_state.diff_drawer_open {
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
                            cs,
                            ui_state
                                .transient_notice
                                .as_deref()
                                .or(snapshot.notice.as_deref()),
                            ui_state.diff_drawer_open,
                            cs_bottom_limit,
                            &mut actions,
                        );
                    });
            });
        let cs_rect = cs_resp.response.rect;
        layout.changeset_panel = Some(rect_to_array(cs_rect));

        if ui_state.diff_drawer_open {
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
                            draw_diff_drawer(ui, cs.diff.as_ref(), drawer_bottom_limit);
                        });
                });
            layout.diff_drawer = Some(rect_to_array(drawer_resp.response.rect));
        }
    }

    ui_state.last_layout = layout;
    actions
}

/// Applies emitted [`OverlayAction`]s cleanly to `session` and `ui_state`, capturing any runtime
/// error (such as `StaleRevision` or `RollbackFailed`) into `ui_state.transient_notice` without
/// panicking.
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
        };

        match result {
            Ok(()) => {
                if matches!(
                    action,
                    OverlayAction::ApproveChangeSet | OverlayAction::RevertChangeSet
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

fn draw_changeset_panel(
    ui: &mut egui::Ui,
    cs: &ChangeSetOverlayView,
    notice: Option<&str>,
    diff_drawer_open: bool,
    panel_bottom_limit: f32,
    actions: &mut Vec<OverlayAction>,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("ChangeSet: {}", cs.changeset_id)).strong());
        let (status_text, status_color) = match cs.status {
            ChangeSetStatus::PendingReview => ("PENDING", Color32::from_rgb(245, 194, 66)),
            ChangeSetStatus::Approved => ("APPROVED", Color32::from_rgb(76, 209, 122)),
            ChangeSetStatus::Reverted => ("REVERTED", Color32::from_rgb(160, 170, 185)),
            ChangeSetStatus::Conflict => ("CONFLICT", Color32::from_rgb(235, 87, 87)),
        };
        ui.label(RichText::new(status_text).strong().color(status_color));
    });

    let scroll_max_h = (panel_bottom_limit - ui.cursor().top() - 8.0).max(24.0);
    ScrollArea::vertical()
        .id_salt("tethys_changeset_summary_scroll")
        .max_height(scroll_max_h)
        .show(ui, |ui| {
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

            ui.horizontal(|ui| {
                if ui
                    .add_enabled(cs.can_approve, egui::Button::new("Approve"))
                    .clicked()
                {
                    actions.push(OverlayAction::ApproveChangeSet);
                }
                let diff_label = if diff_drawer_open {
                    "Hide Diff"
                } else {
                    "Diff"
                };
                if ui.button(diff_label).clicked() {
                    actions.push(OverlayAction::ToggleDiffDrawer);
                }
                if ui
                    .add_enabled(cs.can_revert, egui::Button::new("Revert"))
                    .clicked()
                {
                    actions.push(OverlayAction::RevertChangeSet);
                }
            });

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
        });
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
}
