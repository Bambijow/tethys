//! Deterministic headless UI input router ([`UiInputRouter`]), hit-testing, modal focus trapping,
//! held gameplay input disarm, press-release pointer symmetry, and rollback snapshots
//! ([`UiRouterSnapshot`]).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use tethys_core::math::canonicalize_zero_f32;
use tethys_core::{StateHash, StateHasher};

use crate::error::{SimError, SimResult};
use crate::ui::input::{
    ACTION_UI_CANCEL, ACTION_UI_CONFIRM, ACTION_UI_DOWN, ACTION_UI_LEFT, ACTION_UI_NEXT,
    ACTION_UI_PREV, ACTION_UI_RIGHT, ACTION_UI_UP, GamepadButton, GameplayInputEvent,
    GameplayInputFrame, InputActionMap, InputButtonState, InputEvent, InputTrace,
    InputTraceOutcome, KeyCode, PointerButton, TickInputFrame, UiHitInfo, UiInteractionEvent,
    is_canonical_ui_action,
};
use crate::ui::layout::UiTree;
use crate::ui::schema::{FocusDirection, UiNodeIndex};

/// Converts a finite, non-negative geometric focus score into canonical IEEE-754 `u32` bits
/// suitable for deterministic integer ordering across `x86_64` and `aarch64`.
///
/// Returns `None` if `score` is NaN, infinite, or negative (`score < 0.0`).
/// Both `-0.0` (`0x8000_0000`) and `+0.0` (`0x0000_0000`) normalize to `Some(0x0000_0000)`.
#[inline]
pub fn canonical_focus_score_bits(score: f32) -> Option<u32> {
    if !score.is_finite() || score < 0.0 {
        return None;
    }
    Some(canonicalize_zero_f32(score).to_bits())
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct PendingDisarm {
    active: bool,
    keys: BTreeSet<KeyCode>,
    gamepad_buttons: BTreeSet<(u8, GamepadButton)>,
    pointer_buttons: BTreeSet<PointerButton>,
    actions: BTreeSet<String>,
}

impl PendingDisarm {
    fn clear(&mut self) {
        self.active = false;
        self.keys.clear();
        self.gamepad_buttons.clear();
        self.pointer_buttons.clear();
        self.actions.clear();
    }

    fn copy_from(&mut self, src: &Self) {
        self.active = src.active;
        self.keys.clone_from(&src.keys);
        self.gamepad_buttons.clone_from(&src.gamepad_buttons);
        self.pointer_buttons.clone_from(&src.pointer_buttons);
        self.actions.clone_from(&src.actions);
    }

    fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_bool(self.active);
        hasher.update_u64(self.keys.len() as u64);
        for &k in &self.keys {
            k.hash_state(hasher);
        }
        hasher.update_u64(self.gamepad_buttons.len() as u64);
        for &(gid, btn) in &self.gamepad_buttons {
            hasher.update_u8(gid);
            btn.hash_state(hasher);
        }
        hasher.update_u64(self.pointer_buttons.len() as u64);
        for &btn in &self.pointer_buttons {
            btn.hash_state(hasher);
        }
        hasher.update_u64(self.actions.len() as u64);
        for action in &self.actions {
            hasher.update_str(action);
        }
    }
}

/// Reusable, allocation-amortized rollback checkpoint for [`UiInputRouter`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UiRouterSnapshot {
    focused_node: Option<UiNodeIndex>,
    hovered_node: Option<UiNodeIndex>,
    pressed_pointer_target: Option<UiNodeIndex>,
    pressed_pointer_button: Option<PointerButton>,
    last_pointer_pos: Option<[f32; 2]>,
    held_keys: BTreeSet<KeyCode>,
    held_gamepad_buttons: BTreeSet<(u8, GamepadButton)>,
    held_pointer_buttons: BTreeSet<PointerButton>,
    held_direct_actions: BTreeSet<String>,
    held_actions: BTreeSet<String>,
    pending_disarm: PendingDisarm,
    last_traces: Vec<InputTrace>,
    last_ui_events: Vec<UiInteractionEvent>,
    last_just_pressed_ui_actions: BTreeSet<String>,
    last_gameplay_inputs: GameplayInputFrame,
}

impl UiRouterSnapshot {
    /// Creates an empty [`UiRouterSnapshot`] ready to be populated via
    /// [`UiInputRouter::capture_snapshot_into`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the captured focused node index, if any.
    #[inline]
    pub const fn focused_node(&self) -> Option<UiNodeIndex> {
        self.focused_node
    }

    /// Returns the captured hovered node index, if any.
    #[inline]
    pub const fn hovered_node(&self) -> Option<UiNodeIndex> {
        self.hovered_node
    }

    /// Returns the captured pressed pointer target node index, if any.
    #[inline]
    pub const fn pressed_pointer_target(&self) -> Option<UiNodeIndex> {
        self.pressed_pointer_target
    }

    /// Returns the captured pressed pointer button, if any.
    #[inline]
    pub const fn pressed_pointer_button(&self) -> Option<PointerButton> {
        self.pressed_pointer_button
    }

    /// Validates all node indices and float payloads in a deserialized wire snapshot and
    /// canonicalizes `-0.0` floats to `+0.0`.
    pub(crate) fn validate_and_canonicalize(&mut self, node_count: usize) -> SimResult<()> {
        let check_opt = |opt: Option<UiNodeIndex>| -> SimResult<()> {
            if let Some(idx) = opt
                && idx.as_usize() >= node_count
            {
                return Err(SimError::Serialization {
                    reason: "resync UiRouterSnapshot node index out of bounds",
                });
            }
            Ok(())
        };

        check_opt(self.focused_node)?;
        check_opt(self.hovered_node)?;
        check_opt(self.pressed_pointer_target)?;

        if let Some(pos) = &mut self.last_pointer_pos {
            if !pos[0].is_finite() || !pos[1].is_finite() {
                return Err(SimError::Serialization {
                    reason: "resync UiRouterSnapshot has non-finite last_pointer_pos",
                });
            }
            pos[0] = canonicalize_zero_f32(pos[0]);
            pos[1] = canonicalize_zero_f32(pos[1]);
        }

        for trace in &mut self.last_traces {
            check_opt(trace.node_index)?;
            if let Some(pos) = &mut trace.pointer_pos {
                if !pos[0].is_finite() || !pos[1].is_finite() {
                    return Err(SimError::Serialization {
                        reason: "resync UiRouterSnapshot trace has non-finite pointer_pos",
                    });
                }
                pos[0] = canonicalize_zero_f32(pos[0]);
                pos[1] = canonicalize_zero_f32(pos[1]);
            }
        }

        for ev in &self.last_ui_events {
            match ev {
                UiInteractionEvent::Clicked { node_index, .. }
                | UiInteractionEvent::Activated { node_index, .. } => {
                    check_opt(Some(*node_index))?;
                }
                UiInteractionEvent::FocusChanged { from, to }
                | UiInteractionEvent::HoverChanged { from, to } => {
                    check_opt(*from)?;
                    check_opt(*to)?;
                }
            }
        }

        self.last_gameplay_inputs.validate_and_canonicalize()?;
        Ok(())
    }
}

/// Deterministic headless UI input router, focus navigator, modal barrier, and Open-Argus
/// causal [`InputTrace`] producer.
///
/// Hot-path hit-testing, modal scope filtering, and geometric focus scoring operate exclusively
/// over dense [`UiNodeIndex`] handles inside `.clear()`-reused scratch buffers, materializing
/// `node_id: String` only at public trace and interaction event emission boundaries.
#[derive(Clone, Debug, Default)]
pub struct UiInputRouter {
    focused_node: Option<UiNodeIndex>,
    hovered_node: Option<UiNodeIndex>,
    pressed_pointer_target: Option<UiNodeIndex>,
    pressed_pointer_button: Option<PointerButton>,
    last_pointer_pos: Option<[f32; 2]>,
    held_keys: BTreeSet<KeyCode>,
    held_gamepad_buttons: BTreeSet<(u8, GamepadButton)>,
    held_pointer_buttons: BTreeSet<PointerButton>,
    held_direct_actions: BTreeSet<String>,
    held_actions: BTreeSet<String>,
    pending_disarm: PendingDisarm,
    last_traces: Vec<InputTrace>,
    last_ui_events: Vec<UiInteractionEvent>,
    last_just_pressed_ui_actions: BTreeSet<String>,
    last_gameplay_inputs: GameplayInputFrame,
    scratch_focusables: Vec<UiNodeIndex>,
}

impl UiInputRouter {
    /// Creates a new [`UiInputRouter`] with empty focus, hover, held-input, and trace buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears node-index handles and transient per-document UI event/trace buffers prior to
    /// swapping in a replacement [`UiTree`] while preserving physical held gameplay input state,
    /// pending disarm records, the latest [`GameplayInputFrame`], and [`Self::last_pointer_pos`].
    ///
    /// Callers should invoke [`Self::reconcile_with_tree`] immediately after installing the new
    /// tree so any active modal in the replacement document cleanly disarms held gameplay inputs.
    pub fn reset_node_handles(&mut self) {
        self.focused_node = None;
        self.hovered_node = None;
        self.pressed_pointer_target = None;
        self.pressed_pointer_button = None;
        self.last_traces.clear();
        self.last_ui_events.clear();
        self.last_just_pressed_ui_actions.clear();
        self.scratch_focusables.clear();
    }

    /// Returns the currently focused [`UiNodeIndex`], if any.
    #[inline]
    pub const fn focused_node(&self) -> Option<UiNodeIndex> {
        self.focused_node
    }

    /// Resolves the string identifier of the currently focused node inside `tree`, if any.
    #[inline]
    pub fn focused_node_id<'a>(&self, tree: &'a UiTree) -> Option<&'a str> {
        self.focused_node
            .and_then(|idx| tree.node(idx))
            .map(|n| n.id.as_str())
    }

    /// Returns the currently hovered interactive [`UiNodeIndex`], if any.
    #[inline]
    pub const fn hovered_node(&self) -> Option<UiNodeIndex> {
        self.hovered_node
    }

    /// Resolves the string identifier of the currently hovered node inside `tree`, if any.
    #[inline]
    pub fn hovered_node_id<'a>(&self, tree: &'a UiTree) -> Option<&'a str> {
        self.hovered_node
            .and_then(|idx| tree.node(idx))
            .map(|n| n.id.as_str())
    }

    /// Returns the active interactive node currently holding a pointer-down press, if any.
    #[inline]
    pub const fn pressed_pointer_target(&self) -> Option<UiNodeIndex> {
        self.pressed_pointer_target
    }

    /// Returns the [`PointerButton`] associated with [`Self::pressed_pointer_target`], if any.
    #[inline]
    pub const fn pressed_pointer_button(&self) -> Option<PointerButton> {
        self.pressed_pointer_button
    }

    /// Returns the most recently observed canonicalized pointer position `[x, y]`, if any.
    #[inline]
    pub const fn last_pointer_pos(&self) -> Option<[f32; 2]> {
        self.last_pointer_pos
    }

    /// Returns the deterministic set of currently held pass-through gameplay [`KeyCode`]s.
    #[inline]
    pub fn held_keys(&self) -> &BTreeSet<KeyCode> {
        &self.held_keys
    }

    /// Returns the deterministic set of currently held pass-through gameplay `(gamepad_id, button)` pairs.
    #[inline]
    pub fn held_gamepad_buttons(&self) -> &BTreeSet<(u8, GamepadButton)> {
        &self.held_gamepad_buttons
    }

    /// Returns the deterministic set of currently held pass-through gameplay [`PointerButton`]s.
    #[inline]
    pub fn held_pointer_buttons(&self) -> &BTreeSet<PointerButton> {
        &self.held_pointer_buttons
    }

    /// Returns the deterministic set of currently held pass-through logical gameplay action names.
    #[inline]
    pub fn held_actions(&self) -> &BTreeSet<String> {
        &self.held_actions
    }

    /// Returns `true` if logical gameplay `action` is currently held via pass-through input.
    #[inline]
    pub fn is_action_held(&self, action: &str) -> bool {
        self.held_actions.contains(action)
    }

    /// Returns the causal [`InputTrace`] entries recorded during the most recent [`Self::route_frame`].
    #[inline]
    pub fn last_traces(&self) -> &[InputTrace] {
        &self.last_traces
    }

    /// Returns the semantic [`UiInteractionEvent`]s emitted during the most recent tick
    /// (including any post-layout [`Self::reconcile_with_tree`] changes).
    #[inline]
    pub fn last_ui_events(&self) -> &[UiInteractionEvent] {
        &self.last_ui_events
    }

    /// Returns the deterministic set of canonical UI action names (`"ui_cancel"`, `"ui_confirm"`,
    /// `"ui_up"`, `"ui_down"`, `"ui_left"`, `"ui_right"`, `"ui_next"`, `"ui_prev"`) that received
    /// a [`InputButtonState::Pressed`] transition during the most recent [`Self::route_frame`],
    /// even when an active modal trapped gameplay inputs.
    #[inline]
    pub fn last_just_pressed_ui_actions(&self) -> &BTreeSet<String> {
        &self.last_just_pressed_ui_actions
    }

    /// Returns `true` if canonical UI `action` received a [`InputButtonState::Pressed`] event
    /// during the most recent [`Self::route_frame`].
    #[inline]
    pub fn ui_action_just_pressed(&self, action: &str) -> bool {
        self.last_just_pressed_ui_actions.contains(action)
    }

    /// Returns the filtered [`GameplayInputFrame`] produced for downstream gameplay systems.
    #[inline]
    pub fn last_gameplay_inputs(&self) -> &GameplayInputFrame {
        &self.last_gameplay_inputs
    }

    /// Deterministically requests focus on `target` (or clears focus when `target` is `None`).
    ///
    /// - Returns `Err(SimError::UnknownUiNodeId)` if `target` is out of bounds for `tree`.
    /// - Returns `Ok(false)` without changing focus if `target` is inactive, non-focusable, or
    ///   outside the active modal barrier (or if `target` is `None` while an active modal traps
    ///   focus on an active focusable descendant).
    /// - Returns `Ok(true)` when the focus assignment succeeds (emitting
    ///   [`UiInteractionEvent::FocusChanged`] if the focused node changed).
    pub fn set_focus(&mut self, tree: &UiTree, target: Option<UiNodeIndex>) -> SimResult<bool> {
        let active_modal = tree.active_modal();
        match target {
            None => {
                if let Some(modal_idx) = active_modal {
                    if self
                        .first_focusable_in_scope(tree, Some(modal_idx))
                        .is_some()
                    {
                        return Ok(false);
                    }
                }
                self.assign_focus(None);
                Ok(true)
            }
            Some(idx) => {
                let Some(node) = tree.node(idx) else {
                    return Err(SimError::UnknownUiNodeId {
                        id: format!("index:{}", idx.0),
                    });
                };
                if !node.focusable || !tree.is_node_active(idx) {
                    return Ok(false);
                }
                if let Some(modal_idx) = active_modal {
                    if !tree.is_descendant_or_self(idx, modal_idx) {
                        return Ok(false);
                    }
                }
                self.assign_focus(Some(idx));
                Ok(true)
            }
        }
    }

    /// Deterministically requests focus by string node `id` (or clears focus when `id` is `None`).
    pub fn set_focus_by_id(&mut self, tree: &UiTree, id: Option<&str>) -> SimResult<bool> {
        match id {
            None => self.set_focus(tree, None),
            Some(name) => {
                let idx = tree
                    .index_of(name)
                    .ok_or_else(|| SimError::UnknownUiNodeId {
                        id: name.to_owned(),
                    })?;
                self.set_focus(tree, Some(idx))
            }
        }
    }

    /// Reconciles focus, hover, pressed-pointer target, and held gameplay input disarm state
    /// against `tree` after layout/visibility mutations (such as Phase 7 `UiLayoutResolve`).
    ///
    /// If an active modal barrier is present while held gameplay inputs exist, those held inputs
    /// are immediately disarmed, surfaced on [`Self::last_gameplay_inputs`], and preserved across
    /// the tick boundary so the next [`Self::route_frame`] delivers the interruption to Phase 2
    /// gameplay systems before clearing the pending disarm.
    pub fn reconcile_with_tree(&mut self, tree: &UiTree) {
        self.reconcile_internal(tree, true);
    }

    /// Routes all events in `frame` for `frame.tick` against `tree` and `action_map`.
    ///
    /// Resolves pending dirty layout on `tree` first (`tree.resolve_if_dirty()`) so hitboxes,
    /// clipping rects, ancestor visibility, `hit_order`, and `active_modal` are never stale.
    pub fn route_frame(
        &mut self,
        tree: &mut UiTree,
        action_map: &InputActionMap,
        frame: &TickInputFrame,
    ) -> SimResult<()> {
        let _ = tree.resolve_if_dirty()?;

        self.last_traces.clear();
        self.last_ui_events.clear();
        self.last_just_pressed_ui_actions.clear();
        self.last_gameplay_inputs.clear_for_tick(frame.tick);

        // Drain any pending disarm recorded during the previous tick's post-layout Phase 7.
        self.consume_pending_disarm_into_current_frame();

        // Reconcile focus/hover/pressed state and disarm if a modal opened prior to routing.
        self.reconcile_internal(tree, false);

        for (raw_idx, raw_event) in frame.events.iter().enumerate() {
            let input_index = u32::try_from(raw_idx).map_err(|_| SimError::InvalidInputConfig {
                reason: "TickInputFrame exceeded u32::MAX events",
            })?;
            let event = raw_event.clone().canonicalized();
            let action = action_map.resolve_event_action(&event);
            self.route_single_event(tree, action_map, frame.tick, input_index, event, action);
        }

        Ok(())
    }

    fn route_single_event(
        &mut self,
        tree: &UiTree,
        action_map: &InputActionMap,
        tick: u64,
        input_index: u32,
        event: InputEvent,
        action: String,
    ) {
        let active_modal = tree.active_modal();
        let kind = event.kind();

        match &event {
            InputEvent::PointerMove { pos } => {
                let px = canonicalize_zero_f32(pos[0]);
                let py = canonicalize_zero_f32(pos[1]);
                self.last_pointer_pos = Some([px, py]);

                let (top_visual_hit, interactive_hit) =
                    Self::hit_test_pointer(tree, active_modal, px, py);
                self.assign_hover(interactive_hit);

                let consuming_idx = interactive_hit.or(active_modal);
                self.finalize_routed_event(
                    tree,
                    action_map,
                    RoutedEventContext {
                        tick,
                        input_index,
                        kind,
                        event,
                        action,
                        pointer_pos: Some([px, py]),
                        top_visual_hit,
                        consuming_idx,
                    },
                );
            }
            InputEvent::PointerButton { button, state, pos } => {
                let button = *button;
                let state = *state;
                let px = canonicalize_zero_f32(pos[0]);
                let py = canonicalize_zero_f32(pos[1]);
                self.last_pointer_pos = Some([px, py]);

                let (top_visual_hit, interactive_hit) =
                    Self::hit_test_pointer(tree, active_modal, px, py);
                self.assign_hover(interactive_hit);

                let consuming_idx = interactive_hit.or(active_modal);

                match state {
                    InputButtonState::Pressed => {
                        if let Some(hit_idx) = interactive_hit {
                            self.pressed_pointer_target = Some(hit_idx);
                            self.pressed_pointer_button = Some(button);
                            if tree.node(hit_idx).is_some_and(|n| n.focusable) {
                                self.assign_focus(Some(hit_idx));
                            }
                        } else {
                            // Either PassThrough to gameplay or non-interactive modal backdrop:
                            // clear pressed_pointer_target so a subsequent drag-release onto an
                            // interactive widget cannot synthesize a split click.
                            self.pressed_pointer_target = None;
                            self.pressed_pointer_button = None;
                        }
                    }
                    InputButtonState::Released => {
                        let clicked_idx = if self.pressed_pointer_button == Some(button) {
                            match (self.pressed_pointer_target, interactive_hit) {
                                (Some(down_idx), Some(up_idx))
                                    if down_idx == up_idx
                                        && tree.is_node_active(up_idx)
                                        && tree.node(up_idx).is_some_and(|n| n.interactive) =>
                                {
                                    Some(up_idx)
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        self.pressed_pointer_target = None;
                        self.pressed_pointer_button = None;

                        if let Some(hit_idx) = clicked_idx {
                            if let Some(node) = tree.node(hit_idx) {
                                self.last_ui_events.push(UiInteractionEvent::Clicked {
                                    node_index: hit_idx,
                                    node_id: node.id.clone(),
                                    button,
                                });
                            }
                        }
                    }
                    InputButtonState::Repeated => {}
                }

                self.finalize_routed_event(
                    tree,
                    action_map,
                    RoutedEventContext {
                        tick,
                        input_index,
                        kind,
                        event,
                        action,
                        pointer_pos: Some([px, py]),
                        top_visual_hit,
                        consuming_idx,
                    },
                );
            }
            InputEvent::Key { state, .. }
            | InputEvent::GamepadButton { state, .. }
            | InputEvent::Action { state, .. } => {
                let state = *state;
                if state.is_pressed() && is_canonical_ui_action(&action) {
                    self.last_just_pressed_ui_actions.insert(action.clone());
                }
                let consuming_idx =
                    self.route_non_pointer_action(tree, active_modal, &action, state);

                self.finalize_routed_event(
                    tree,
                    action_map,
                    RoutedEventContext {
                        tick,
                        input_index,
                        kind,
                        event,
                        action,
                        pointer_pos: None,
                        top_visual_hit: None,
                        consuming_idx,
                    },
                );
            }
        }
    }

    fn route_non_pointer_action(
        &mut self,
        tree: &UiTree,
        active_modal: Option<UiNodeIndex>,
        action: &str,
        state: InputButtonState,
    ) -> Option<UiNodeIndex> {
        if let Some(modal_idx) = active_modal {
            // Ensure focus is valid and strictly inside `modal_idx`.
            let current_valid = self.focused_node.filter(|&f| {
                tree.is_node_active(f)
                    && tree.node(f).is_some_and(|n| n.focusable)
                    && tree.is_descendant_or_self(f, modal_idx)
            });

            let base_focus = match current_valid {
                Some(f) => Some(f),
                None => {
                    let first = self.first_focusable_in_scope(tree, Some(modal_idx));
                    self.assign_focus(first);
                    first
                }
            };

            let target_idx = match base_focus {
                Some(focused_idx) => self.apply_ui_action_on_focused(
                    tree,
                    Some(modal_idx),
                    focused_idx,
                    action,
                    state,
                ),
                None => {
                    // Fallback when no node in `modal_idx` is focusable: `modal_idx` itself
                    // intercepts and consumes every keyboard/gamepad/action event.
                    if action == ACTION_UI_CONFIRM && state.is_pressed() {
                        if let Some(modal_node) = tree.node(modal_idx) {
                            self.last_ui_events.push(UiInteractionEvent::Activated {
                                node_index: modal_idx,
                                node_id: modal_node.id.clone(),
                                action: action.to_owned(),
                            });
                        }
                    }
                    modal_idx
                }
            };

            return Some(target_idx);
        }

        // Non-modal path (`active_modal == None`):
        let valid_focus = self
            .focused_node
            .filter(|&f| tree.is_node_active(f) && tree.node(f).is_some_and(|n| n.focusable));
        if self.focused_node != valid_focus {
            self.assign_focus(valid_focus);
        }

        if let Some(focused_idx) = valid_focus {
            if is_canonical_ui_action(action) {
                let consumer =
                    self.apply_ui_action_on_focused(tree, None, focused_idx, action, state);
                return Some(consumer);
            }
            return None;
        }

        // Unfocused non-modal path: `ui_next` / `ui_prev` on Pressed/Repeated enters focus order.
        if (action == ACTION_UI_NEXT || action == ACTION_UI_PREV) && state.is_pressed_or_repeated()
        {
            let entered = if action == ACTION_UI_NEXT {
                self.first_focusable_in_scope(tree, None)
            } else {
                self.last_focusable_in_scope(tree, None)
            };
            if let Some(target_idx) = entered {
                self.assign_focus(Some(target_idx));
                return Some(target_idx);
            }
        }

        None
    }

    fn apply_ui_action_on_focused(
        &mut self,
        tree: &UiTree,
        active_modal: Option<UiNodeIndex>,
        focused_idx: UiNodeIndex,
        action: &str,
        state: InputButtonState,
    ) -> UiNodeIndex {
        match action {
            ACTION_UI_UP | ACTION_UI_DOWN | ACTION_UI_LEFT | ACTION_UI_RIGHT => {
                if state.is_pressed_or_repeated() {
                    let dir = match action {
                        ACTION_UI_UP => FocusDirection::Up,
                        ACTION_UI_DOWN => FocusDirection::Down,
                        ACTION_UI_LEFT => FocusDirection::Left,
                        ACTION_UI_RIGHT => FocusDirection::Right,
                        _ => unreachable!(),
                    };
                    if let Some(next_idx) =
                        self.find_directional_focus_target(tree, focused_idx, dir, active_modal)
                    {
                        self.assign_focus(Some(next_idx));
                        return next_idx;
                    }
                }
                focused_idx
            }
            ACTION_UI_NEXT => {
                if state.is_pressed_or_repeated() {
                    if let Some(next_idx) =
                        self.step_sequential_focus(tree, focused_idx, active_modal, true)
                    {
                        self.assign_focus(Some(next_idx));
                        return next_idx;
                    }
                }
                focused_idx
            }
            ACTION_UI_PREV => {
                if state.is_pressed_or_repeated() {
                    if let Some(prev_idx) =
                        self.step_sequential_focus(tree, focused_idx, active_modal, false)
                    {
                        self.assign_focus(Some(prev_idx));
                        return prev_idx;
                    }
                }
                focused_idx
            }
            ACTION_UI_CONFIRM => {
                if state.is_pressed() {
                    if let Some(node) = tree.node(focused_idx) {
                        self.last_ui_events.push(UiInteractionEvent::Activated {
                            node_index: focused_idx,
                            node_id: node.id.clone(),
                            action: action.to_owned(),
                        });
                    }
                }
                focused_idx
            }
            ACTION_UI_CANCEL => {
                if state.is_pressed() && active_modal.is_none() {
                    // Release non-modal HUD focus back to gameplay while consuming this cancel press.
                    self.assign_focus(None);
                }
                focused_idx
            }
            _ => focused_idx,
        }
    }

    fn finalize_routed_event(
        &mut self,
        tree: &UiTree,
        action_map: &InputActionMap,
        ctx: RoutedEventContext,
    ) {
        let RoutedEventContext {
            tick,
            input_index,
            kind,
            event,
            action,
            pointer_pos,
            top_visual_hit,
            consuming_idx,
        } = ctx;
        let top_hit = top_visual_hit.and_then(|idx| {
            tree.node(idx)
                .map(|n| UiHitInfo::new(n.id.clone(), n.effective_z_index))
        });
        let focused_node_id = self
            .focused_node
            .and_then(|idx| tree.node(idx))
            .map(|n| n.id.clone());

        if let Some(consumer_idx) = consuming_idx {
            // If UI stole capture of an input currently held in gameplay, disarm it cleanly.
            self.disarm_stolen_input(action_map, &event, &action);

            let (node_id, z_index, node_id_hash) = match tree.node(consumer_idx) {
                Some(n) => (n.id.clone(), n.effective_z_index, n.node_id_hash),
                None => (String::new(), 0, 0),
            };

            self.last_traces.push(InputTrace {
                tick,
                input_index,
                kind,
                action,
                pointer_pos,
                focused_node: focused_node_id,
                node_index: Some(consumer_idx),
                node_id_hash,
                outcome: InputTraceOutcome::ConsumedBy { node_id, z_index },
                top_hit,
            });
        } else {
            self.update_held_gameplay_inputs(action_map, &event, &action);
            self.last_traces.push(InputTrace {
                tick,
                input_index,
                kind,
                action: action.clone(),
                pointer_pos,
                focused_node: focused_node_id,
                node_index: None,
                node_id_hash: 0,
                outcome: InputTraceOutcome::PassThrough,
                top_hit,
            });
            self.last_gameplay_inputs.events.push(GameplayInputEvent {
                input_index,
                action,
                event,
            });
        }
    }

    /// Scans `tree.hit_order()` front-to-back (`(effective_z_index DESC, paint_order DESC)`),
    /// returning `(top_visual_hit, interactive_hit)` using only [`UiNodeIndex`] handles.
    fn hit_test_pointer(
        tree: &UiTree,
        active_modal: Option<UiNodeIndex>,
        px: f32,
        py: f32,
    ) -> (Option<UiNodeIndex>, Option<UiNodeIndex>) {
        let nodes = tree.nodes();
        let mut top_visual_hit: Option<UiNodeIndex> = None;
        let mut interactive_hit: Option<UiNodeIndex> = None;

        for &idx in tree.hit_order() {
            if !tree.is_node_active(idx) {
                continue;
            }
            if let Some(modal_idx) = active_modal {
                if !tree.is_descendant_or_self(idx, modal_idx) {
                    continue;
                }
            }
            let node = &nodes[idx.as_usize()];
            if !node.clip_rect.contains_point(px, py) {
                continue;
            }
            if top_visual_hit.is_none() {
                top_visual_hit = Some(idx);
            }
            if node.interactive {
                interactive_hit = Some(idx);
                break;
            }
        }

        (top_visual_hit, interactive_hit)
    }

    fn populate_focusables_in_scope(&mut self, tree: &UiTree, active_modal: Option<UiNodeIndex>) {
        self.scratch_focusables.clear();
        for node in tree.nodes() {
            if !node.focusable || !tree.is_node_active(node.index) {
                continue;
            }
            if let Some(modal_idx) = active_modal {
                if !tree.is_descendant_or_self(node.index, modal_idx) {
                    continue;
                }
            }
            self.scratch_focusables.push(node.index);
        }
    }

    fn populate_sorted_tab_focusables(&mut self, tree: &UiTree, active_modal: Option<UiNodeIndex>) {
        self.populate_focusables_in_scope(tree, active_modal);
        let nodes = tree.nodes();
        // `(tab_index.unwrap_or(i32::MAX), paint_order)` is a strict total order because
        // `paint_order` (`0..N`) is unique per node, so `sort_unstable_by_key` produces the
        // exact canonical order in-place with zero scratch heap allocations.
        self.scratch_focusables.sort_unstable_by_key(|&idx| {
            let n = &nodes[idx.as_usize()];
            (n.tab_index.unwrap_or(i32::MAX), n.paint_order)
        });
    }

    fn first_focusable_in_scope(
        &mut self,
        tree: &UiTree,
        active_modal: Option<UiNodeIndex>,
    ) -> Option<UiNodeIndex> {
        self.populate_sorted_tab_focusables(tree, active_modal);
        self.scratch_focusables.first().copied()
    }

    fn last_focusable_in_scope(
        &mut self,
        tree: &UiTree,
        active_modal: Option<UiNodeIndex>,
    ) -> Option<UiNodeIndex> {
        self.populate_sorted_tab_focusables(tree, active_modal);
        self.scratch_focusables.last().copied()
    }

    fn step_sequential_focus(
        &mut self,
        tree: &UiTree,
        current: UiNodeIndex,
        active_modal: Option<UiNodeIndex>,
        forward: bool,
    ) -> Option<UiNodeIndex> {
        self.populate_sorted_tab_focusables(tree, active_modal);
        let len = self.scratch_focusables.len();
        if len == 0 {
            return None;
        }
        let pos = self
            .scratch_focusables
            .iter()
            .position(|&idx| idx == current);
        let next_pos = match pos {
            Some(i) => {
                if forward {
                    (i + 1) % len
                } else if i == 0 {
                    len - 1
                } else {
                    i - 1
                }
            }
            None => {
                if forward {
                    0
                } else {
                    len - 1
                }
            }
        };
        Some(self.scratch_focusables[next_pos])
    }

    fn find_directional_focus_target(
        &mut self,
        tree: &UiTree,
        origin: UiNodeIndex,
        dir: FocusDirection,
        active_modal: Option<UiNodeIndex>,
    ) -> Option<UiNodeIndex> {
        let origin_node = tree.node(origin)?;

        // 1. Check explicit `focus_neighbors[dir]` override first.
        if let Some(explicit_target) = origin_node.focus_neighbors[dir.as_index()] {
            let in_scope = active_modal
                .is_none_or(|modal_idx| tree.is_descendant_or_self(explicit_target, modal_idx));
            if in_scope
                && tree.is_node_active(explicit_target)
                && tree.node(explicit_target).is_some_and(|n| n.focusable)
            {
                return Some(explicit_target);
            }
        }

        // 2. Geometric open half-plane cone search over active in-scope focusables.
        let [ox, oy] = origin_node.rect.center();
        self.populate_focusables_in_scope(tree, active_modal);

        let nodes = tree.nodes();
        let mut best: Option<((u32, u32), UiNodeIndex)> = None;

        for &candidate_idx in &self.scratch_focusables {
            if candidate_idx == origin {
                continue;
            }
            let candidate = &nodes[candidate_idx.as_usize()];
            let [tx, ty] = candidate.rect.center();

            let (primary, perp) = match dir {
                FocusDirection::Up => (oy - ty, (tx - ox).abs()),
                FocusDirection::Down => (ty - oy, (tx - ox).abs()),
                FocusDirection::Left => (ox - tx, (ty - oy).abs()),
                FocusDirection::Right => (tx - ox, (ty - oy).abs()),
            };

            // Strictly open half-plane (`primary > +0.0`), excluding collinear perpendicular
            // or identical-center overlaps.
            if !primary.is_finite() || !perp.is_finite() || primary <= 0.0 {
                continue;
            }

            // Pure algebraic cone distance (`primary + 2.0 * perp`):
            // - Zero `libm` trig, zero `sqrt`, zero hardware FMA (`mul_add` unused).
            // - Exact axis alignment (`perp == 0.0`) strictly beats off-axis candidates under
            //   equal primary, equal Euclidean, and equal Manhattan distances.
            let raw_score = primary + (2.0_f32 * perp);
            let Some(score_bits) = canonical_focus_score_bits(raw_score) else {
                continue;
            };
            let key = (score_bits, candidate.paint_order);

            match best {
                None => best = Some((key, candidate_idx)),
                Some((best_key, _)) if key < best_key => best = Some((key, candidate_idx)),
                _ => {}
            }
        }

        best.map(|(_, idx)| idx)
    }

    fn reconcile_internal(&mut self, tree: &UiTree, record_pending_disarm: bool) {
        let active_modal = tree.active_modal();

        // 1. Reconcile focused_node.
        match active_modal {
            Some(modal_idx) => {
                let focus_valid = self.focused_node.is_some_and(|f| {
                    tree.is_node_active(f)
                        && tree.node(f).is_some_and(|n| n.focusable)
                        && tree.is_descendant_or_self(f, modal_idx)
                });
                if !focus_valid {
                    let next_focus = self.first_focusable_in_scope(tree, Some(modal_idx));
                    self.assign_focus(next_focus);
                }
            }
            None => {
                if let Some(f) = self.focused_node {
                    let valid = tree.is_node_active(f) && tree.node(f).is_some_and(|n| n.focusable);
                    if !valid {
                        self.assign_focus(None);
                    }
                }
            }
        }

        // 2. Reconcile hovered_node.
        if let Some(h) = self.hovered_node {
            let valid = tree.is_node_active(h)
                && tree.node(h).is_some_and(|n| n.interactive)
                && active_modal.is_none_or(|m| tree.is_descendant_or_self(h, m));
            if !valid {
                self.assign_hover(None);
            }
        }

        // 3. Reconcile pressed_pointer_target.
        if let Some(p) = self.pressed_pointer_target {
            let valid = tree.is_node_active(p)
                && tree.node(p).is_some_and(|n| n.interactive)
                && active_modal.is_none_or(|m| tree.is_descendant_or_self(p, m));
            if !valid {
                self.pressed_pointer_target = None;
                self.pressed_pointer_button = None;
            }
        }

        // 4. Disarm any held gameplay inputs whenever a modal barrier is active.
        if active_modal.is_some() && self.has_any_held_gameplay_input() {
            self.disarm_all_held_gameplay_inputs(record_pending_disarm);
        }
    }

    #[inline]
    fn assign_focus(&mut self, next: Option<UiNodeIndex>) {
        if self.focused_node != next {
            let prev = self.focused_node;
            self.focused_node = next;
            self.last_ui_events.push(UiInteractionEvent::FocusChanged {
                from: prev,
                to: next,
            });
        }
    }

    #[inline]
    fn assign_hover(&mut self, next: Option<UiNodeIndex>) {
        if self.hovered_node != next {
            let prev = self.hovered_node;
            self.hovered_node = next;
            self.last_ui_events.push(UiInteractionEvent::HoverChanged {
                from: prev,
                to: next,
            });
        }
    }

    #[inline]
    fn has_any_held_gameplay_input(&self) -> bool {
        !self.held_keys.is_empty()
            || !self.held_gamepad_buttons.is_empty()
            || !self.held_pointer_buttons.is_empty()
            || !self.held_direct_actions.is_empty()
            || !self.held_actions.is_empty()
    }

    fn consume_pending_disarm_into_current_frame(&mut self) {
        if !self.pending_disarm.active {
            return;
        }
        self.last_gameplay_inputs.capture_interrupted = true;
        for &k in &self.pending_disarm.keys {
            insert_sorted_unique(&mut self.last_gameplay_inputs.released_keys, k);
        }
        for &gb in &self.pending_disarm.gamepad_buttons {
            insert_sorted_unique(&mut self.last_gameplay_inputs.released_gamepad_buttons, gb);
        }
        for &pb in &self.pending_disarm.pointer_buttons {
            insert_sorted_unique(&mut self.last_gameplay_inputs.released_pointer_buttons, pb);
        }
        for act in &self.pending_disarm.actions {
            insert_sorted_unique(&mut self.last_gameplay_inputs.released_actions, act.clone());
        }
        self.pending_disarm.clear();
    }

    fn disarm_all_held_gameplay_inputs(&mut self, record_pending: bool) {
        self.last_gameplay_inputs.capture_interrupted = true;
        if record_pending {
            self.pending_disarm.active = true;
        }

        for &k in &self.held_keys {
            insert_sorted_unique(&mut self.last_gameplay_inputs.released_keys, k);
            if record_pending {
                self.pending_disarm.keys.insert(k);
            }
        }
        for &gb in &self.held_gamepad_buttons {
            insert_sorted_unique(&mut self.last_gameplay_inputs.released_gamepad_buttons, gb);
            if record_pending {
                self.pending_disarm.gamepad_buttons.insert(gb);
            }
        }
        for &pb in &self.held_pointer_buttons {
            insert_sorted_unique(&mut self.last_gameplay_inputs.released_pointer_buttons, pb);
            if record_pending {
                self.pending_disarm.pointer_buttons.insert(pb);
            }
        }
        for act in &self.held_actions {
            insert_sorted_unique(&mut self.last_gameplay_inputs.released_actions, act.clone());
            if record_pending {
                self.pending_disarm.actions.insert(act.clone());
            }
        }

        self.held_keys.clear();
        self.held_gamepad_buttons.clear();
        self.held_pointer_buttons.clear();
        self.held_direct_actions.clear();
        self.held_actions.clear();
    }

    fn disarm_stolen_input(
        &mut self,
        action_map: &InputActionMap,
        event: &InputEvent,
        action: &str,
    ) {
        match event {
            InputEvent::PointerMove { .. } => {}
            InputEvent::PointerButton { button, .. } => {
                if self.held_pointer_buttons.remove(button) {
                    self.last_gameplay_inputs.capture_interrupted = true;
                    insert_sorted_unique(
                        &mut self.last_gameplay_inputs.released_pointer_buttons,
                        *button,
                    );
                }
                self.maybe_disarm_action_if_unheld(action_map, action);
            }
            InputEvent::Key { code, .. } => {
                if self.held_keys.remove(code) {
                    self.last_gameplay_inputs.capture_interrupted = true;
                    insert_sorted_unique(&mut self.last_gameplay_inputs.released_keys, *code);
                }
                self.maybe_disarm_action_if_unheld(action_map, action);
            }
            InputEvent::GamepadButton {
                gamepad_id, button, ..
            } => {
                let pair = (*gamepad_id, *button);
                if self.held_gamepad_buttons.remove(&pair) {
                    self.last_gameplay_inputs.capture_interrupted = true;
                    insert_sorted_unique(
                        &mut self.last_gameplay_inputs.released_gamepad_buttons,
                        pair,
                    );
                }
                self.maybe_disarm_action_if_unheld(action_map, action);
            }
            InputEvent::Action { name, .. } => {
                self.held_direct_actions.remove(name);
                self.maybe_disarm_action_if_unheld(action_map, name);
            }
        }
    }

    fn maybe_disarm_action_if_unheld(&mut self, action_map: &InputActionMap, action: &str) {
        if !self.any_held_source_for_action(action_map, action) && self.held_actions.remove(action)
        {
            self.last_gameplay_inputs.capture_interrupted = true;
            insert_sorted_unique(
                &mut self.last_gameplay_inputs.released_actions,
                action.to_owned(),
            );
        }
    }

    fn update_held_gameplay_inputs(
        &mut self,
        action_map: &InputActionMap,
        event: &InputEvent,
        action: &str,
    ) {
        match event {
            InputEvent::PointerMove { .. } => {}
            InputEvent::PointerButton { button, state, .. } => {
                if state.is_pressed_or_repeated() {
                    self.held_pointer_buttons.insert(*button);
                    self.held_actions.insert(action.to_owned());
                } else {
                    self.held_pointer_buttons.remove(button);
                    if !self.any_held_source_for_action(action_map, action) {
                        self.held_actions.remove(action);
                    }
                }
            }
            InputEvent::Key { code, state } => {
                if state.is_pressed_or_repeated() {
                    self.held_keys.insert(*code);
                    self.held_actions.insert(action.to_owned());
                } else {
                    self.held_keys.remove(code);
                    if !self.any_held_source_for_action(action_map, action) {
                        self.held_actions.remove(action);
                    }
                }
            }
            InputEvent::GamepadButton {
                gamepad_id,
                button,
                state,
            } => {
                let pair = (*gamepad_id, *button);
                if state.is_pressed_or_repeated() {
                    self.held_gamepad_buttons.insert(pair);
                    self.held_actions.insert(action.to_owned());
                } else {
                    self.held_gamepad_buttons.remove(&pair);
                    if !self.any_held_source_for_action(action_map, action) {
                        self.held_actions.remove(action);
                    }
                }
            }
            InputEvent::Action { name, state, .. } => {
                if state.is_pressed_or_repeated() {
                    self.held_direct_actions.insert(name.clone());
                    self.held_actions.insert(name.clone());
                } else {
                    self.held_direct_actions.remove(name);
                    if !self.any_held_source_for_action(action_map, name) {
                        self.held_actions.remove(name);
                    }
                }
            }
        }
    }

    fn any_held_source_for_action(&self, action_map: &InputActionMap, target_action: &str) -> bool {
        if self.held_direct_actions.contains(target_action) {
            return true;
        }
        if self
            .held_keys
            .iter()
            .any(|&code| action_map.key_matches_action(code, target_action))
        {
            return true;
        }
        if self
            .held_gamepad_buttons
            .iter()
            .any(|&(_, btn)| action_map.gamepad_matches_action(btn, target_action))
        {
            return true;
        }
        self.held_pointer_buttons
            .iter()
            .any(|&btn| action_map.pointer_matches_action(btn, target_action))
    }

    /// Captures a bit-exact rollback snapshot of all router state into `dst`, reusing existing
    /// buffer allocations via `.clone_from(...)`.
    pub fn capture_snapshot_into(&self, dst: &mut UiRouterSnapshot) {
        dst.focused_node = self.focused_node;
        dst.hovered_node = self.hovered_node;
        dst.pressed_pointer_target = self.pressed_pointer_target;
        dst.pressed_pointer_button = self.pressed_pointer_button;
        dst.last_pointer_pos = self.last_pointer_pos;
        dst.held_keys.clone_from(&self.held_keys);
        dst.held_gamepad_buttons
            .clone_from(&self.held_gamepad_buttons);
        dst.held_pointer_buttons
            .clone_from(&self.held_pointer_buttons);
        dst.held_direct_actions
            .clone_from(&self.held_direct_actions);
        dst.held_actions.clone_from(&self.held_actions);
        dst.pending_disarm.copy_from(&self.pending_disarm);
        dst.last_traces.clone_from(&self.last_traces);
        dst.last_ui_events.clone_from(&self.last_ui_events);
        dst.last_just_pressed_ui_actions
            .clone_from(&self.last_just_pressed_ui_actions);
        dst.last_gameplay_inputs
            .copy_from(&self.last_gameplay_inputs);
    }

    /// Restores all router state in-place from `src`, reusing buffer allocations via
    /// `.clone_from(...)` and clearing transient scratch buffers.
    pub fn restore_snapshot(&mut self, src: &UiRouterSnapshot) {
        self.focused_node = src.focused_node;
        self.hovered_node = src.hovered_node;
        self.pressed_pointer_target = src.pressed_pointer_target;
        self.pressed_pointer_button = src.pressed_pointer_button;
        self.last_pointer_pos = src.last_pointer_pos;
        self.held_keys.clone_from(&src.held_keys);
        self.held_gamepad_buttons
            .clone_from(&src.held_gamepad_buttons);
        self.held_pointer_buttons
            .clone_from(&src.held_pointer_buttons);
        self.held_direct_actions
            .clone_from(&src.held_direct_actions);
        self.held_actions.clone_from(&src.held_actions);
        self.pending_disarm.copy_from(&src.pending_disarm);
        self.last_traces.clone_from(&src.last_traces);
        self.last_ui_events.clone_from(&src.last_ui_events);
        self.last_just_pressed_ui_actions
            .clone_from(&src.last_just_pressed_ui_actions);
        self.last_gameplay_inputs
            .copy_from(&src.last_gameplay_inputs);
        self.scratch_focusables.clear();
    }

    /// Feeds canonical deterministic UI router state (persistent fields, held gameplay sets,
    /// pending disarm state, traces, interaction events, and gameplay frame) into `hasher`.
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_bytes(b"tethys.sim.ui_router.v1");
        hash_opt_node(self.focused_node, hasher);
        hash_opt_node(self.hovered_node, hasher);
        hash_opt_node(self.pressed_pointer_target, hasher);
        match self.pressed_pointer_button {
            None => hasher.update_bool(false),
            Some(btn) => {
                hasher.update_bool(true);
                btn.hash_state(hasher);
            }
        }
        match self.last_pointer_pos {
            None => hasher.update_bool(false),
            Some(pos) => {
                hasher.update_bool(true);
                hasher.update_f32_canonical(pos[0]);
                hasher.update_f32_canonical(pos[1]);
            }
        }

        hasher.update_u64(self.held_keys.len() as u64);
        for &k in &self.held_keys {
            k.hash_state(hasher);
        }
        hasher.update_u64(self.held_gamepad_buttons.len() as u64);
        for &(gid, btn) in &self.held_gamepad_buttons {
            hasher.update_u8(gid);
            btn.hash_state(hasher);
        }
        hasher.update_u64(self.held_pointer_buttons.len() as u64);
        for &btn in &self.held_pointer_buttons {
            btn.hash_state(hasher);
        }
        hasher.update_u64(self.held_direct_actions.len() as u64);
        for act in &self.held_direct_actions {
            hasher.update_str(act);
        }
        hasher.update_u64(self.held_actions.len() as u64);
        for act in &self.held_actions {
            hasher.update_str(act);
        }

        self.pending_disarm.hash_state(hasher);

        hasher.update_u64(self.last_traces.len() as u64);
        for trace in &self.last_traces {
            trace.hash_state(hasher);
        }
        hasher.update_u64(self.last_ui_events.len() as u64);
        for ev in &self.last_ui_events {
            ev.hash_state(hasher);
        }
        hasher.update_u64(self.last_just_pressed_ui_actions.len() as u64);
        for act in &self.last_just_pressed_ui_actions {
            hasher.update_str(act);
        }
        self.last_gameplay_inputs.hash_state(hasher);
    }

    /// Computes a standalone 256-bit deterministic [`StateHash`] for this [`UiInputRouter`].
    pub fn state_hash(&self) -> StateHash {
        let mut hasher = StateHasher::new();
        self.hash_state(&mut hasher);
        hasher.finish()
    }
}

struct RoutedEventContext {
    tick: u64,
    input_index: u32,
    kind: crate::ui::input::UiInputKind,
    event: InputEvent,
    action: String,
    pointer_pos: Option<[f32; 2]>,
    top_visual_hit: Option<UiNodeIndex>,
    consuming_idx: Option<UiNodeIndex>,
}

#[inline]
fn hash_opt_node(opt: Option<UiNodeIndex>, hasher: &mut StateHasher) {
    match opt {
        None => hasher.update_bool(false),
        Some(idx) => {
            hasher.update_bool(true);
            hasher.update_u32(idx.0);
        }
    }
}

#[inline]
fn insert_sorted_unique<T: Ord>(vec: &mut Vec<T>, item: T) {
    if let Err(pos) = vec.binary_search(&item) {
        vec.insert(pos, item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::input::ArgusUiStageTrace;
    use crate::ui::schema::{
        UiDimension, UiDisplay, UiDocument, UiFlexDirection, UiLengthPercentAuto, UiNodeSpec,
        UiOverflow, UiPosition,
    };

    const _: () = {
        const fn assert_send<T: Send>() {}
        assert_send::<UiInputRouter>();
        assert_send::<UiRouterSnapshot>();
    };

    fn abs_box(
        id: &str,
        bounds: [f32; 4],
        z_index: Option<i32>,
        interactive: bool,
        focusable: bool,
    ) -> UiNodeSpec {
        let [x, y, w, h] = bounds;
        let mut node = UiNodeSpec::new(id);
        node.z_index = z_index;
        node.interactive = interactive;
        node.focusable = focusable;
        node.style.position = UiPosition::Absolute;
        node.style.inset.left = UiLengthPercentAuto::Px(x);
        node.style.inset.top = UiLengthPercentAuto::Px(y);
        node.style.width = UiDimension::Px(w);
        node.style.height = UiDimension::Px(h);
        node
    }

    #[test]
    fn pointer_hit_testing_respects_z_index_paint_order_half_open_seams_clipping_and_visibility() {
        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Px(800.0);
        root.style.height = UiDimension::Px(600.0);

        // Two overlapping interactive panels at identical z_index=10: later sibling (`front_same_z`)
        // has higher `paint_order` and must win on `[20, 120) x [20, 120)`.
        let back_same_z = abs_box(
            "back_same_z",
            [20.0, 20.0, 100.0, 100.0],
            Some(10),
            true,
            false,
        );
        let front_same_z = abs_box(
            "front_same_z",
            [20.0, 20.0, 100.0, 100.0],
            Some(10),
            true,
            false,
        );

        // Higher z_index=20 node declared earlier in tree still beats z_index=10 on `[20, 60) x [20, 60)`.
        let top_z = abs_box("top_z", [20.0, 20.0, 40.0, 40.0], Some(20), true, false);

        // Half-open seam pair: `left_tile` `[200, 300)` and `right_tile` `[300, 400)`.
        let left_tile = abs_box(
            "left_tile",
            [200.0, 20.0, 100.0, 50.0],
            Some(5),
            true,
            false,
        );
        let right_tile = abs_box(
            "right_tile",
            [300.0, 20.0, 100.0, 50.0],
            Some(5),
            true,
            false,
        );

        // Ancestor `overflow: hidden` container `[200, 200, 100, 100]` clipping `clipped_btn`
        // (`[200, 200, 220, 60]`, clipped to `[200, 300) x [200, 260)`).
        let mut clip_box = abs_box(
            "clip_box",
            [200.0, 200.0, 100.0, 100.0],
            Some(5),
            false,
            false,
        );
        clip_box.style.overflow_x = UiOverflow::Hidden;
        clip_box.style.overflow_y = UiOverflow::Hidden;
        let mut clipped_btn = UiNodeSpec::new("clipped_btn");
        clipped_btn.interactive = true;
        clipped_btn.style.width = UiDimension::Px(220.0);
        clipped_btn.style.height = UiDimension::Px(60.0);
        clipped_btn.style.flex_shrink = 0.0;
        clip_box.children.push(clipped_btn);

        // Hidden ancestor (`visible: false`) containing high-z interactive child -> must NOT intercept.
        let mut hidden_parent = abs_box(
            "hidden_parent",
            [0.0, 0.0, 800.0, 600.0],
            Some(999),
            false,
            false,
        );
        hidden_parent.visible = false;
        let hidden_btn = abs_box(
            "hidden_btn",
            [0.0, 0.0, 800.0, 600.0],
            Some(999),
            true,
            false,
        );
        hidden_parent.children.push(hidden_btn);

        root.children.push(top_z);
        root.children.push(back_same_z);
        root.children.push(front_same_z);
        root.children.push(left_tile);
        root.children.push(right_tile);
        root.children.push(clip_box);
        root.children.push(hidden_parent);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        let map = InputActionMap::default();
        let mut router = UiInputRouter::new();

        let frame = TickInputFrame::new(1)
            // 0: hits `top_z` (z=20 > z=10)
            .pointer_down(PointerButton::Primary, [30.0, 30.0])
            .pointer_up(PointerButton::Primary, [30.0, 30.0])
            // 2: outside `top_z`, hits `front_same_z` by paint_order tie-break over `back_same_z`
            .pointer_down(PointerButton::Primary, [80.0, 80.0])
            .pointer_up(PointerButton::Primary, [80.0, 80.0])
            // 4: exact half-open seam x == 300.0 -> belongs to `right_tile`, NOT `left_tile`
            .pointer_down(PointerButton::Primary, [300.0, 40.0])
            .pointer_up(PointerButton::Primary, [300.0, 40.0])
            // 6: inside `clipped_btn` visible clipped region (x=250 < 300) -> ConsumedBy clipped_btn
            .pointer_down(PointerButton::Primary, [250.0, 220.0])
            .pointer_up(PointerButton::Primary, [250.0, 220.0])
            // 8: inside `clipped_btn` unclipped rect (x=350) but clipped out by `overflow: hidden` -> PassThrough!
            .pointer_down(PointerButton::Primary, [350.0, 220.0])
            .pointer_up(PointerButton::Primary, [350.0, 220.0]);

        router.route_frame(&mut tree, &map, &frame).unwrap();
        let traces = router.last_traces();
        assert_eq!(traces.len(), 10);
        assert_eq!(
            traces[0].outcome.to_string(),
            "ConsumedBy: top_z, z_index=20"
        );
        assert_eq!(
            traces[2].outcome.to_string(),
            "ConsumedBy: front_same_z, z_index=10"
        );
        assert_eq!(
            traces[4].outcome.to_string(),
            "ConsumedBy: right_tile, z_index=5"
        );
        assert_eq!(
            traces[6].outcome.to_string(),
            "ConsumedBy: clipped_btn, z_index=5"
        );
        assert_eq!(traces[8].outcome, InputTraceOutcome::PassThrough);
        assert_eq!(traces[9].outcome, InputTraceOutcome::PassThrough);
        // Note: `[350, 220]` overlaps `root` (non-interactive, z_index=0), surfaced in `top_hit`.
        assert_eq!(
            traces[8].to_argus_stage(),
            ArgusUiStageTrace::PassThrough {
                top_hit: Some(UiHitInfo::new("root", 0)),
            }
        );

        // Only the two pass-through events (indices 8 and 9) reached gameplay.
        assert_eq!(router.last_gameplay_inputs().events.len(), 2);
        assert_eq!(router.last_gameplay_inputs().events[0].input_index, 8);
        assert_eq!(router.last_gameplay_inputs().events[1].input_index, 9);
    }

    #[test]
    fn pause_modal_z_index_100_intercepts_pointer_and_gamepad_and_blocks_gameplay() {
        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Px(1280.0);
        root.style.height = UiDimension::Px(720.0);

        let hud_btn = abs_box(
            "HudInventoryBtn",
            [20.0, 20.0, 160.0, 48.0],
            Some(10),
            true,
            true,
        );

        let mut pause_modal = abs_box(
            "PauseModal",
            [340.0, 180.0, 600.0, 360.0],
            Some(100),
            true,
            false,
        );
        pause_modal.modal = true;

        root.children.push(hud_btn);
        root.children.push(pause_modal);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        let mut map = InputActionMap::default();
        map.bind_key(KeyCode::Space, "jump");
        let mut router = UiInputRouter::new();

        // Click both directly on PauseModal AND on underlying HudInventoryBtn AND press Space + Gamepad South.
        let frame = TickInputFrame::new(42)
            .pointer_down(PointerButton::Primary, [500.0, 300.0])
            .pointer_up(PointerButton::Primary, [500.0, 300.0])
            .pointer_down(PointerButton::Primary, [40.0, 30.0])
            .pointer_up(PointerButton::Primary, [40.0, 30.0])
            .key_down(KeyCode::Space)
            .gamepad_down(0, GamepadButton::South);

        router.route_frame(&mut tree, &map, &frame).unwrap();

        for trace in router.last_traces() {
            assert_eq!(
                trace.outcome.to_string(),
                "ConsumedBy: PauseModal, z_index=100"
            );
            assert_eq!(
                trace.to_argus_stage().to_json_string().unwrap(),
                r#"{"stage":"ui_taffy","result":"consumed","consumed_by":"PauseModal","z_index":100}"#
            );
        }

        // Zero inputs leaked to gameplay!
        assert!(router.last_gameplay_inputs().events.is_empty());
    }

    #[test]
    fn held_gameplay_inputs_disarm_on_modal_open_in_phase_7_and_never_stick_after_close() {
        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Px(1280.0);
        root.style.height = UiDimension::Px(720.0);

        let mut pause_modal = abs_box(
            "PauseModal",
            [300.0, 150.0, 680.0, 420.0],
            Some(100),
            false,
            false,
        );
        pause_modal.modal = true;
        pause_modal.visible = false;
        let resume_btn = abs_box("ResumeBtn", [40.0, 40.0, 200.0, 50.0], None, true, true);
        pause_modal.children.push(resume_btn);
        root.children.push(pause_modal);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        let mut map = InputActionMap::default();
        map.bind_key(KeyCode::KeyW, "move_forward");
        map.bind_gamepad(GamepadButton::West, "attack");
        let mut router = UiInputRouter::new();

        // Tick 1: Hold `KeyW`, gamepad `West`, and primary mouse button in gameplay (modal hidden).
        let f1 = TickInputFrame::new(1)
            .key_down(KeyCode::KeyW)
            .gamepad_down(0, GamepadButton::West)
            .pointer_down(PointerButton::Primary, [900.0, 500.0]);
        router.route_frame(&mut tree, &map, &f1).unwrap();
        assert_eq!(router.last_gameplay_inputs().events.len(), 3);
        assert!(!router.last_gameplay_inputs().capture_interrupted);
        assert!(router.is_action_held("move_forward"));
        assert!(router.is_action_held("attack"));
        assert!(router.is_action_held("pointer_primary"));

        // Tick 1 Phase 7: Gameplay script opens PauseModal; UiLayoutResolve resolves & reconciles.
        tree.set_visible("PauseModal", true).unwrap();
        tree.resolve_if_dirty().unwrap();
        router.reconcile_with_tree(&tree);

        // Immediately disarmed in router AND surfaced on `last_gameplay_inputs`:
        assert!(router.held_keys().is_empty());
        assert!(router.held_gamepad_buttons().is_empty());
        assert!(router.held_pointer_buttons().is_empty());
        assert!(router.held_actions().is_empty());
        assert!(router.last_gameplay_inputs().capture_interrupted);
        assert_eq!(
            router.last_gameplay_inputs().released_keys,
            vec![KeyCode::KeyW]
        );
        assert_eq!(
            router.last_gameplay_inputs().released_gamepad_buttons,
            vec![(0, GamepadButton::West)]
        );
        assert_eq!(
            router.last_gameplay_inputs().released_pointer_buttons,
            vec![PointerButton::Primary]
        );
        assert_eq!(
            router.last_gameplay_inputs().released_actions,
            vec![
                "attack".to_owned(),
                "move_forward".to_owned(),
                "pointer_primary".to_owned()
            ]
        );
        // Focus auto-homed onto ResumeBtn inside PauseModal.
        assert_eq!(router.focused_node_id(&tree), Some("ResumeBtn"));

        // Tick 2 Phase 1: Physical releases happen while PauseModal is open.
        // Pending disarm from Tick 1 Phase 7 MUST be delivered to Tick 2's GameplayInputFrame,
        // while physical release events are ConsumedBy UI and blocked from GameplayInputFrame.events!
        let f2 = TickInputFrame::new(2)
            .key_up(KeyCode::KeyW)
            .gamepad_up(0, GamepadButton::West)
            .pointer_up(PointerButton::Primary, [900.0, 500.0]);
        router.route_frame(&mut tree, &map, &f2).unwrap();
        assert!(router.last_gameplay_inputs().events.is_empty());
        assert!(router.last_gameplay_inputs().capture_interrupted);
        assert_eq!(
            router.last_gameplay_inputs().released_keys,
            vec![KeyCode::KeyW]
        );
        assert!(router.last_traces().iter().all(InputTrace::is_consumed));

        // Tick 3: Modal remains open with no new inputs -> pending disarm was cleared on Tick 2!
        router
            .route_frame(&mut tree, &map, &TickInputFrame::new(3))
            .unwrap();
        assert!(!router.last_gameplay_inputs().capture_interrupted);
        assert!(router.last_gameplay_inputs().released_keys.is_empty());

        // Close PauseModal -> zero stuck gameplay actions!
        tree.set_visible("PauseModal", false).unwrap();
        tree.resolve_if_dirty().unwrap();
        router.reconcile_with_tree(&tree);
        assert_eq!(router.focused_node(), None);
        assert!(router.held_keys().is_empty());
        assert!(router.held_actions().is_empty());
    }

    #[test]
    fn press_release_pointer_symmetry_blocks_split_clicks_and_disarms_drag_onto_ui() {
        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Px(800.0);
        root.style.height = UiDimension::Px(600.0);

        let btn_a = abs_box("BtnA", [50.0, 50.0, 120.0, 40.0], Some(5), true, true);
        let btn_b = abs_box("BtnB", [50.0, 120.0, 120.0, 40.0], Some(5), true, true);
        root.children.push(btn_a);
        root.children.push(btn_b);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        let map = InputActionMap::default();
        let mut router = UiInputRouter::new();

        // 1. Press in gameplay (400, 400), drag-release onto BtnA (80, 60) -> NO Clicked, disarms Primary!
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(1).pointer_down(PointerButton::Primary, [400.0, 400.0]),
            )
            .unwrap();
        assert_eq!(router.pressed_pointer_target(), None);
        assert!(
            router
                .held_pointer_buttons()
                .contains(&PointerButton::Primary)
        );

        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(2).pointer_up(PointerButton::Primary, [80.0, 60.0]),
            )
            .unwrap();
        assert!(
            !router
                .last_ui_events()
                .iter()
                .any(|e| matches!(e, UiInteractionEvent::Clicked { .. })),
            "drag from gameplay onto BtnA must NOT emit Clicked"
        );
        assert!(router.held_pointer_buttons().is_empty());
        assert!(router.last_gameplay_inputs().capture_interrupted);
        assert_eq!(
            router.last_gameplay_inputs().released_pointer_buttons,
            vec![PointerButton::Primary]
        );

        // 2. Press on BtnA, drag-release onto BtnB -> NO Clicked on either button!
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(3)
                    .pointer_down(PointerButton::Primary, [80.0, 60.0])
                    .pointer_up(PointerButton::Primary, [80.0, 130.0]),
            )
            .unwrap();
        assert!(
            !router
                .last_ui_events()
                .iter()
                .any(|e| matches!(e, UiInteractionEvent::Clicked { .. })),
            "drag from BtnA onto BtnB must NOT emit Clicked"
        );
        assert_eq!(router.pressed_pointer_target(), None);

        // 3. Symmetric press + release on BtnB with Primary -> emits Clicked on BtnB!
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(4)
                    .pointer_down(PointerButton::Primary, [80.0, 130.0])
                    .pointer_up(PointerButton::Primary, [90.0, 140.0]),
            )
            .unwrap();
        let clicks: Vec<_> = router
            .last_ui_events()
            .iter()
            .filter(|e| matches!(e, UiInteractionEvent::Clicked { .. }))
            .collect();
        assert_eq!(
            clicks,
            vec![&UiInteractionEvent::Clicked {
                node_index: tree.index_of("BtnB").unwrap(),
                node_id: "BtnB".to_owned(),
                button: PointerButton::Primary,
            }]
        );
    }

    #[test]
    fn canonical_focus_score_bits_and_geometric_directional_focus_are_deterministic() {
        assert_eq!(canonical_focus_score_bits(-0.0), Some(0x0000_0000));
        assert_eq!(canonical_focus_score_bits(0.0), Some(0x0000_0000));
        assert_eq!(canonical_focus_score_bits(-1e-6), None);
        assert_eq!(canonical_focus_score_bits(f32::NAN), None);
        assert_eq!(canonical_focus_score_bits(f32::INFINITY), None);
        assert_eq!(canonical_focus_score_bits(f32::NEG_INFINITY), None);

        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Px(800.0);
        root.style.height = UiDimension::Px(600.0);

        // Origin at center (200, 200) [rect 180..220 x 180..220]
        let origin = abs_box("Origin", [180.0, 180.0, 40.0, 40.0], None, true, true);
        // Identical-center overlap -> must be excluded by open half-plane `primary > +0.0`!
        let overlap = abs_box(
            "OverlapSameCenter",
            [180.0, 180.0, 40.0, 40.0],
            None,
            true,
            true,
        );
        // Collinear horizontal sibling (`primary == 0.0` for Down) -> excluded!
        let collinear_right = abs_box(
            "CollinearRight",
            [300.0, 180.0, 40.0, 40.0],
            None,
            true,
            true,
        );
        // Off-axis candidate below at equal Euclidean radius 100 from (200, 200): center (260, 280)
        let off_axis = abs_box("OffAxis", [240.0, 260.0, 40.0, 40.0], None, true, true);
        // Exact on-axis candidate below at Euclidean radius 100 from (200, 200): center (200, 300)
        let mut on_axis = abs_box("OnAxis", [180.0, 280.0, 40.0, 40.0], None, true, true);
        // Explicit focus_neighbor override on `OnAxis`: pressing Right jumps explicitly to `Origin`.
        on_axis.focus_neighbors.right = Some("Origin".to_owned());

        root.children.push(origin);
        root.children.push(overlap);
        root.children.push(collinear_right);
        root.children.push(off_axis);
        root.children.push(on_axis);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        tree.resolve_if_dirty().unwrap();
        let map = InputActionMap::default();
        let mut router = UiInputRouter::new();

        assert!(router.set_focus_by_id(&tree, Some("Origin")).unwrap());
        assert_eq!(router.focused_node_id(&tree), Some("Origin"));

        // Pressing Down from Origin must pick OnAxis (`perp == 0.0`) over OffAxis and exclude Overlap/Collinear.
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(1).key_down(KeyCode::ArrowDown),
            )
            .unwrap();
        assert_eq!(router.focused_node_id(&tree), Some("OnAxis"));

        // Pressing Up when nothing is above Origin: first use explicit Right override back to Origin,
        // then press Up from Origin (empty open half-plane) -> stays on Origin!
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(2)
                    .key_down(KeyCode::ArrowRight)
                    .key_down(KeyCode::ArrowUp),
            )
            .unwrap();
        assert_eq!(router.focused_node_id(&tree), Some("Origin"));
    }

    #[test]
    fn stacked_modals_trap_focus_in_topmost_modal_and_reconcile_on_hide() {
        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Px(800.0);
        root.style.height = UiDimension::Px(600.0);

        let hud_btn = abs_box("HudBtn", [20.0, 20.0, 100.0, 40.0], Some(1), true, true);

        let mut modal_50 = abs_box(
            "Modal50",
            [100.0, 100.0, 500.0, 400.0],
            Some(50),
            false,
            false,
        );
        modal_50.modal = true;
        modal_50.style.display = UiDisplay::Flex;
        modal_50.style.flex_direction = UiFlexDirection::Column;
        let m50_btn1 = abs_box("M50_Btn1", [20.0, 20.0, 120.0, 40.0], None, true, true);
        let m50_btn2 = abs_box("M50_Btn2", [20.0, 80.0, 120.0, 40.0], None, true, true);
        modal_50.children.push(m50_btn1);
        modal_50.children.push(m50_btn2);

        let mut modal_100 = abs_box(
            "Modal100",
            [150.0, 150.0, 400.0, 300.0],
            Some(100),
            false,
            false,
        );
        modal_100.modal = true;
        let m100_yes = abs_box("M100_Yes", [20.0, 20.0, 120.0, 40.0], None, true, true);
        let m100_no = abs_box("M100_No", [20.0, 80.0, 120.0, 40.0], None, true, true);
        modal_100.children.push(m100_yes);
        modal_100.children.push(m100_no);

        root.children.push(hud_btn);
        root.children.push(modal_50);
        root.children.push(modal_100);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        tree.resolve_if_dirty().unwrap();
        let map = InputActionMap::default();
        let mut router = UiInputRouter::new();
        router.reconcile_with_tree(&tree);

        // Topmost modal is Modal100 (z=100 > z=50); focus starts trapped on M100_Yes.
        assert_eq!(router.focused_node_id(&tree), Some("M100_Yes"));
        // Attempting to force focus onto Modal50 or HudBtn is rejected cleanly.
        assert!(!router.set_focus_by_id(&tree, Some("M50_Btn1")).unwrap());
        assert!(!router.set_focus_by_id(&tree, Some("HudBtn")).unwrap());

        // Tabbing cycles strictly within Modal100 (M100_Yes -> M100_No -> M100_Yes).
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(1).key_down(KeyCode::Tab),
            )
            .unwrap();
        assert_eq!(router.focused_node_id(&tree), Some("M100_No"));
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(2).key_down(KeyCode::Tab),
            )
            .unwrap();
        assert_eq!(router.focused_node_id(&tree), Some("M100_Yes"));

        // Start a pointer press on M100_Yes, then hide Modal100 -> reconcile must clear
        // pressed_pointer_target AND re-home focus into Modal50 (`M50_Btn1`).
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(3).pointer_down(PointerButton::Primary, [180.0, 180.0]),
            )
            .unwrap();
        assert_eq!(router.pressed_pointer_target(), tree.index_of("M100_Yes"));

        tree.set_visible("Modal100", false).unwrap();
        tree.resolve_if_dirty().unwrap();
        router.reconcile_with_tree(&tree);
        assert_eq!(router.pressed_pointer_target(), None);
        assert_eq!(router.focused_node_id(&tree), Some("M50_Btn1"));

        // Hide Modal50 as well -> active_modal is now None, so focused_node MUST clear to None!
        tree.set_visible("Modal50", false).unwrap();
        tree.resolve_if_dirty().unwrap();
        router.reconcile_with_tree(&tree);
        assert_eq!(router.focused_node(), None);
    }

    #[test]
    fn router_snapshot_capture_restore_and_state_hash_are_bit_exact() {
        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Px(800.0);
        root.style.height = UiDimension::Px(600.0);
        let btn1 = abs_box("Btn1", [40.0, 40.0, 120.0, 40.0], Some(5), true, true);
        let btn2 = abs_box("Btn2", [40.0, 100.0, 120.0, 40.0], Some(5), true, true);
        let mut modal = abs_box("Modal", [200.0, 150.0, 400.0, 300.0], Some(100), true, true);
        modal.modal = true;
        modal.visible = false;
        root.children.push(btn1);
        root.children.push(btn2);
        root.children.push(modal);

        let doc = UiDocument::new(root);
        let mut tree_a = UiTree::from_document(&doc).unwrap();
        let mut tree_b = UiTree::from_document(&doc).unwrap();
        let mut map = InputActionMap::default();
        map.bind_key(KeyCode::KeyD, "move_right");

        let mut router_a = UiInputRouter::new();
        let mut router_b = UiInputRouter::new();

        let f1 = TickInputFrame::new(1)
            .key_down(KeyCode::Tab)
            .key_down(KeyCode::KeyD)
            .pointer_move([60.0, 60.0]);
        router_a.route_frame(&mut tree_a, &map, &f1).unwrap();
        router_b.route_frame(&mut tree_b, &map, &f1).unwrap();
        assert_eq!(router_a.state_hash(), router_b.state_hash());

        let mut router_snap = UiRouterSnapshot::new();
        let mut tree_snap = crate::ui::layout::UiTreeSnapshot::new();
        router_a.capture_snapshot_into(&mut router_snap);
        tree_a.capture_snapshot_into(&mut tree_snap);
        let checkpoint_hash = router_a.state_hash();

        // Speculative branch on `router_a` / `tree_a`: open modal, click, navigate, disarm held keys.
        tree_a.set_visible("Modal", true).unwrap();
        tree_a.resolve_if_dirty().unwrap();
        router_a.reconcile_with_tree(&tree_a);
        router_a
            .route_frame(
                &mut tree_a,
                &map,
                &TickInputFrame::new(2)
                    .pointer_down(PointerButton::Primary, [250.0, 200.0])
                    .key_down(KeyCode::Enter),
            )
            .unwrap();
        assert_ne!(router_a.state_hash(), checkpoint_hash);

        // Rollback both tree_a and router_a -> must match checkpoint_hash and router_b bit-for-bit!
        tree_a.restore_snapshot(&tree_snap).unwrap();
        router_a.restore_snapshot(&router_snap);
        assert_eq!(router_a.state_hash(), checkpoint_hash);
        assert_eq!(router_a.state_hash(), router_b.state_hash());

        // Post-rollback identical tick on both A and B -> must remain bit-for-bit identical!
        let f_post = TickInputFrame::new(2)
            .key_down(KeyCode::ArrowDown)
            .key_down(KeyCode::Enter)
            .key_up(KeyCode::KeyD);
        router_a.route_frame(&mut tree_a, &map, &f_post).unwrap();
        router_b.route_frame(&mut tree_b, &map, &f_post).unwrap();
        assert_eq!(router_a.state_hash(), router_b.state_hash());
        assert_eq!(router_a.focused_node_id(&tree_a), Some("Btn2"));
        assert!(!router_a.is_action_held("move_right"));
    }

    #[test]
    fn tab_index_ordering_child_label_click_bubble_non_modal_passthrough_and_set_focus_validation()
    {
        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Px(800.0);
        root.style.height = UiDimension::Px(600.0);

        // Three focusable HUD buttons with explicit & default tab_index values:
        // canonical tab order must be: `TabFirst` (-1) -> `TabSecond` (2) -> `TabDefault` (None).
        let mut btn_default = abs_box("TabDefault", [20.0, 20.0, 140.0, 48.0], Some(5), true, true);
        // Non-interactive text label child inside `TabDefault` (higher paint_order than parent):
        // clicking on the label text must still consume & emit `Clicked` on `TabDefault`!
        let mut label = UiNodeSpec::new("TabDefaultLabel");
        label.interactive = false;
        label.style.width = UiDimension::Px(100.0);
        label.style.height = UiDimension::Px(24.0);
        btn_default.children.push(label);

        let mut btn_second = abs_box("TabSecond", [20.0, 80.0, 140.0, 48.0], Some(5), true, true);
        btn_second.tab_index = Some(2);

        let mut btn_first = abs_box("TabFirst", [20.0, 140.0, 140.0, 48.0], Some(5), true, true);
        btn_first.tab_index = Some(-1);

        let non_focusable = abs_box(
            "DecorativePanel",
            [300.0, 20.0, 100.0, 100.0],
            Some(1),
            false,
            false,
        );

        root.children.push(btn_default);
        root.children.push(btn_second);
        root.children.push(btn_first);
        root.children.push(non_focusable);

        let mut tree = UiTree::from_document(&UiDocument::new(root)).unwrap();
        tree.resolve_if_dirty().unwrap();

        let mut map = InputActionMap::default();
        map.bind_key(KeyCode::KeyW, "move_forward");
        map.bind_key(KeyCode::Scancode(17), "move_forward");

        let mut router = UiInputRouter::new();

        // `set_focus` validation checks:
        assert!(router.set_focus(&tree, Some(UiNodeIndex(999))).is_err());
        assert!(router.set_focus_by_id(&tree, Some("MissingId")).is_err());
        assert!(
            !router
                .set_focus_by_id(&tree, Some("DecorativePanel"))
                .unwrap()
        );

        // Unfocused `ui_prev` (LeftBumper) enters at the LAST tab-ordered widget (`TabDefault`).
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(1).gamepad_down(0, GamepadButton::LeftBumper),
            )
            .unwrap();
        assert_eq!(router.focused_node_id(&tree), Some("TabDefault"));

        // `ui_next` wraps around to `TabFirst`, then advances to `TabSecond`.
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(2)
                    .key_down(KeyCode::Tab)
                    .key_repeat(KeyCode::Tab),
            )
            .unwrap();
        assert_eq!(router.focused_node_id(&tree), Some("TabSecond"));

        // While `TabSecond` is focused (non-modal), `ui_confirm` emits `Activated`, while
        // gameplay keys (`KeyW` + `Scancode(17)`) pass through cleanly!
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(3)
                    .key_down(KeyCode::Enter)
                    .key_down(KeyCode::KeyW)
                    .key_down(KeyCode::Scancode(17)),
            )
            .unwrap();
        assert_eq!(
            router.last_traces()[0].outcome.to_string(),
            "ConsumedBy: TabSecond, z_index=5"
        );
        assert_eq!(
            router.last_traces()[1].outcome,
            InputTraceOutcome::PassThrough
        );
        assert_eq!(
            router.last_traces()[2].outcome,
            InputTraceOutcome::PassThrough
        );
        assert!(
            router
                .last_gameplay_inputs()
                .has_pressed_action("move_forward")
        );
        assert!(router.last_gameplay_inputs().has_action("move_forward"));
        assert!(
            router
                .last_ui_events()
                .contains(&UiInteractionEvent::Activated {
                    node_index: tree.index_of("TabSecond").unwrap(),
                    node_id: "TabSecond".to_owned(),
                    action: ACTION_UI_CONFIRM.to_owned(),
                })
        );

        // Releasing only `KeyW` keeps `"move_forward"` held because `Scancode(17)` is still down.
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(4).key_up(KeyCode::KeyW),
            )
            .unwrap();
        assert!(router.is_action_held("move_forward"));
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(5).key_up(KeyCode::Scancode(17)),
            )
            .unwrap();
        assert!(!router.is_action_held("move_forward"));

        // `ui_cancel` (`Escape`) in non-modal mode releases HUD focus back to `None` while consuming Escape.
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(6).key_down(KeyCode::Escape),
            )
            .unwrap();
        assert_eq!(router.focused_node(), None);
        assert_eq!(
            router.last_traces()[0].outcome.to_string(),
            "ConsumedBy: TabSecond, z_index=5"
        );

        // Clicking inside `TabDefaultLabel` (non-interactive child at (40, 30)) hits `TabDefault`!
        router
            .route_frame(
                &mut tree,
                &map,
                &TickInputFrame::new(7)
                    .pointer_down(PointerButton::Primary, [40.0, 30.0])
                    .pointer_up(PointerButton::Primary, [40.0, 30.0]),
            )
            .unwrap();
        assert_eq!(router.focused_node_id(&tree), Some("TabDefault"));
        assert_eq!(router.hovered_node_id(&tree), Some("TabDefault"));
        assert!(
            router
                .last_ui_events()
                .contains(&UiInteractionEvent::Clicked {
                    node_index: tree.index_of("TabDefault").unwrap(),
                    node_id: "TabDefault".to_owned(),
                    button: PointerButton::Primary,
                })
        );
    }
}
