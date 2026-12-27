//! Stuck-key-safe `winit` -> [`tethys_sim::TickInputFrame`] input mapper for the Presentation
//! Plane.
//!
//! # Asymmetric `egui` Focus Hygiene
//! Whenever the interactive overlay (`egui`) claims keyboard or pointer focus (`egui_consumed ==
//! true`), new presses and cursor movements are suppressed from reaching the Simulation Plane,
//! while **releases** (`pressed == false`) for any key or pointer button already latched in
//! [`InputState`] are **always** processed and emitted as [`InputButtonState::Released`]. This
//! guarantees that pressing a movement key on the game viewport, hovering onto an overlay control,
//! and releasing the key can never leave a latched/stuck input in the simulation.

use std::collections::BTreeSet;

use tethys_core::math::canonicalize_zero_f32;
use tethys_sim::{
    GamepadButton, InputButtonState, InputEvent, KeyCode as SimKeyCode, PointerButton,
    TickInputFrame,
};
use winit::event::MouseButton;
use winit::keyboard::KeyCode as WinitKeyCode;

/// Defensive upper bound on queued non-coalesced pending input events between simulation ticks
/// (well below the replay wire cap of `16_384` events per frame).
pub const MAX_PENDING_INPUT_EVENTS: usize = 4096;

/// Maps a physical [`winit::keyboard::KeyCode`] to its canonical [`tethys_sim::KeyCode`].
///
/// Returns `None` for unmapped platform/media keys that have no canonical Simulation Plane
/// representation.
#[must_use]
pub const fn map_winit_key(key: WinitKeyCode) -> Option<SimKeyCode> {
    match key {
        WinitKeyCode::ArrowUp => Some(SimKeyCode::ArrowUp),
        WinitKeyCode::ArrowDown => Some(SimKeyCode::ArrowDown),
        WinitKeyCode::ArrowLeft => Some(SimKeyCode::ArrowLeft),
        WinitKeyCode::ArrowRight => Some(SimKeyCode::ArrowRight),
        WinitKeyCode::Tab => Some(SimKeyCode::Tab),
        WinitKeyCode::Enter => Some(SimKeyCode::Enter),
        WinitKeyCode::Space => Some(SimKeyCode::Space),
        WinitKeyCode::Escape => Some(SimKeyCode::Escape),
        WinitKeyCode::Backspace => Some(SimKeyCode::Backspace),
        WinitKeyCode::ShiftLeft => Some(SimKeyCode::ShiftLeft),
        WinitKeyCode::ShiftRight => Some(SimKeyCode::ShiftRight),
        WinitKeyCode::ControlLeft => Some(SimKeyCode::ControlLeft),
        WinitKeyCode::ControlRight => Some(SimKeyCode::ControlRight),
        WinitKeyCode::KeyA => Some(SimKeyCode::KeyA),
        WinitKeyCode::KeyB => Some(SimKeyCode::KeyB),
        WinitKeyCode::KeyC => Some(SimKeyCode::KeyC),
        WinitKeyCode::KeyD => Some(SimKeyCode::KeyD),
        WinitKeyCode::KeyE => Some(SimKeyCode::KeyE),
        WinitKeyCode::KeyF => Some(SimKeyCode::KeyF),
        WinitKeyCode::KeyG => Some(SimKeyCode::KeyG),
        WinitKeyCode::KeyH => Some(SimKeyCode::KeyH),
        WinitKeyCode::KeyI => Some(SimKeyCode::KeyI),
        WinitKeyCode::KeyJ => Some(SimKeyCode::KeyJ),
        WinitKeyCode::KeyK => Some(SimKeyCode::KeyK),
        WinitKeyCode::KeyL => Some(SimKeyCode::KeyL),
        WinitKeyCode::KeyM => Some(SimKeyCode::KeyM),
        WinitKeyCode::KeyN => Some(SimKeyCode::KeyN),
        WinitKeyCode::KeyO => Some(SimKeyCode::KeyO),
        WinitKeyCode::KeyP => Some(SimKeyCode::KeyP),
        WinitKeyCode::KeyQ => Some(SimKeyCode::KeyQ),
        WinitKeyCode::KeyR => Some(SimKeyCode::KeyR),
        WinitKeyCode::KeyS => Some(SimKeyCode::KeyS),
        WinitKeyCode::KeyT => Some(SimKeyCode::KeyT),
        WinitKeyCode::KeyU => Some(SimKeyCode::KeyU),
        WinitKeyCode::KeyV => Some(SimKeyCode::KeyV),
        WinitKeyCode::KeyW => Some(SimKeyCode::KeyW),
        WinitKeyCode::KeyX => Some(SimKeyCode::KeyX),
        WinitKeyCode::KeyY => Some(SimKeyCode::KeyY),
        WinitKeyCode::KeyZ => Some(SimKeyCode::KeyZ),
        WinitKeyCode::Digit0 => Some(SimKeyCode::Digit0),
        WinitKeyCode::Digit1 => Some(SimKeyCode::Digit1),
        WinitKeyCode::Digit2 => Some(SimKeyCode::Digit2),
        WinitKeyCode::Digit3 => Some(SimKeyCode::Digit3),
        WinitKeyCode::Digit4 => Some(SimKeyCode::Digit4),
        WinitKeyCode::Digit5 => Some(SimKeyCode::Digit5),
        WinitKeyCode::Digit6 => Some(SimKeyCode::Digit6),
        WinitKeyCode::Digit7 => Some(SimKeyCode::Digit7),
        WinitKeyCode::Digit8 => Some(SimKeyCode::Digit8),
        WinitKeyCode::Digit9 => Some(SimKeyCode::Digit9),
        _ => None,
    }
}

/// Maps a [`winit::event::MouseButton`] to its canonical [`tethys_sim::PointerButton`].
///
/// Maps `Back` -> `Aux(0)`, `Forward` -> `Aux(1)`, and `Other(n)` -> `Aux(n + 2)` (when
/// representable in `u8`) so distinct physical buttons never alias in the held-button set.
#[must_use]
pub fn map_winit_mouse_button(button: MouseButton) -> Option<PointerButton> {
    match button {
        MouseButton::Left => Some(PointerButton::Primary),
        MouseButton::Right => Some(PointerButton::Secondary),
        MouseButton::Middle => Some(PointerButton::Middle),
        MouseButton::Back => Some(PointerButton::Aux(0)),
        MouseButton::Forward => Some(PointerButton::Aux(1)),
        MouseButton::Other(n) => u8::try_from(n)
            .ok()
            .and_then(|v| v.checked_add(2))
            .map(PointerButton::Aux),
    }
}

/// Snapshot of whether the interactive overlay (`egui`) currently claims pointer or keyboard
/// focus, used to isolate gameplay/camera input events from UI interactions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverlayInputGate {
    /// `true` when `egui` wants pointer input, consumed the pointer event, or the pointer is
    /// hovering over an overlay panel area (`is_pointer_over_area()`).
    pub egui_wants_pointer: bool,
    /// `true` when `egui` wants keyboard input or consumed the keyboard event.
    pub egui_wants_keyboard: bool,
}

impl OverlayInputGate {
    /// Constructs a new [`OverlayInputGate`] with explicit pointer and keyboard flags.
    #[must_use]
    pub const fn new(egui_wants_pointer: bool, egui_wants_keyboard: bool) -> Self {
        Self {
            egui_wants_pointer,
            egui_wants_keyboard,
        }
    }

    /// Returns `true` when gameplay/camera pointer events (`CursorMoved`, `MouseInput`,
    /// `MouseWheel`) must be suppressed.
    #[must_use]
    pub const fn blocks_pointer(&self) -> bool {
        self.egui_wants_pointer
    }

    /// Returns `true` when gameplay/camera keyboard events (`KeyboardInput`) must be suppressed.
    #[must_use]
    pub const fn blocks_keyboard(&self) -> bool {
        self.egui_wants_keyboard
    }
}

/// Stuck-key-safe interactive input accumulator converting `winit` keyboard, pointer button, and
/// cursor motion events into canonical [`TickInputFrame`] batches.
///
/// Consecutive cursor moves are coalesced into at most one [`InputEvent::PointerMove`] per
/// drained tick frame, and non-coalesced pending events are defensively capped at
/// [`MAX_PENDING_INPUT_EVENTS`] (`4096`).
#[derive(Clone, Debug, Default)]
pub struct InputState {
    held_keys: BTreeSet<SimKeyCode>,
    held_buttons: BTreeSet<PointerButton>,
    cursor_pos: [f32; 2],
    pending_pointer_move: Option<[f32; 2]>,
    pending_scroll_delta: [f32; 2],
    pending_events: Vec<InputEvent>,
}

impl InputState {
    /// Creates an empty [`InputState`] with no held inputs and cursor position `[0.0, 0.0]`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the deterministic set of currently latched keyboard keys.
    #[must_use]
    pub fn held_keys(&self) -> &BTreeSet<SimKeyCode> {
        &self.held_keys
    }

    /// Returns the deterministic set of currently latched pointer buttons.
    #[must_use]
    pub fn held_buttons(&self) -> &BTreeSet<PointerButton> {
        &self.held_buttons
    }

    /// Returns the most recently accepted canonical cursor position `[x, y]`.
    #[must_use]
    pub const fn cursor_pos(&self) -> [f32; 2] {
        self.cursor_pos
    }

    /// Returns the accumulated gameplay/camera scroll wheel delta `[dx, dy]` accepted while
    /// `!egui_wants_pointer`.
    #[must_use]
    pub const fn pending_scroll_delta(&self) -> [f32; 2] {
        self.pending_scroll_delta
    }

    /// Takes and resets the accumulated gameplay/camera scroll wheel delta `[dx, dy]`.
    #[must_use]
    pub fn take_scroll_delta(&mut self) -> [f32; 2] {
        let delta = self.pending_scroll_delta;
        self.pending_scroll_delta = [0.0, 0.0];
        delta
    }

    /// Accumulates a mouse wheel scroll delta `[dx, dy]` for gameplay/camera controls when both
    /// components are finite and `!egui_consumed`.
    pub fn on_mouse_wheel(&mut self, delta: [f32; 2], egui_consumed: bool) -> bool {
        if egui_consumed || !delta[0].is_finite() || !delta[1].is_finite() {
            return false;
        }
        self.pending_scroll_delta[0] =
            canonicalize_zero_f32(self.pending_scroll_delta[0] + delta[0]);
        self.pending_scroll_delta[1] =
            canonicalize_zero_f32(self.pending_scroll_delta[1] + delta[1]);
        true
    }

    /// Handles a keyboard event gated by [`OverlayInputGate`], returning `true` if the event was
    /// forwarded to gameplay (or processed as a stuck-key release) and `false` if a new press was
    /// blocked by `gate.egui_wants_keyboard`.
    pub fn on_gated_key_event(
        &mut self,
        key: WinitKeyCode,
        pressed: bool,
        gate: OverlayInputGate,
    ) -> bool {
        self.on_key_event(key, pressed, gate.blocks_keyboard());
        !(pressed && gate.blocks_keyboard())
    }

    /// Handles a mouse button event gated by [`OverlayInputGate`], returning `true` if the event
    /// was forwarded to gameplay (or processed as a release) and `false` if a new press was
    /// blocked by `gate.egui_wants_pointer`.
    pub fn on_gated_mouse_button(
        &mut self,
        button: MouseButton,
        pressed: bool,
        gate: OverlayInputGate,
    ) -> bool {
        self.on_mouse_button(button, pressed, gate.blocks_pointer());
        !(pressed && gate.blocks_pointer())
    }

    /// Handles a cursor move event gated by [`OverlayInputGate`], returning `true` if accepted
    /// and `false` if suppressed by `gate.egui_wants_pointer` (or non-finite coordinates).
    pub fn on_gated_cursor_moved(&mut self, pos: [f32; 2], gate: OverlayInputGate) -> bool {
        if gate.blocks_pointer() || !pos[0].is_finite() || !pos[1].is_finite() {
            return false;
        }
        self.on_cursor_moved(pos, false);
        true
    }

    /// Handles a mouse wheel event gated by [`OverlayInputGate`], returning `true` if accepted
    /// and `false` if suppressed by `gate.egui_wants_pointer`.
    pub fn on_gated_mouse_wheel(&mut self, delta: [f32; 2], gate: OverlayInputGate) -> bool {
        self.on_mouse_wheel(delta, gate.blocks_pointer())
    }

    /// Releases latched keyboard keys when keyboard focus transitions to `egui` and releases
    /// latched pointer buttons when pointer focus transitions to `egui`, preventing stuck inputs
    /// when focus shifts from the game viewport to an overlay widget.
    pub fn on_overlay_focus_changed(&mut self, prev: OverlayInputGate, next: OverlayInputGate) {
        if !prev.egui_wants_keyboard && next.egui_wants_keyboard {
            self.clear_latched_keys();
        }
        if !prev.egui_wants_pointer && next.egui_wants_pointer {
            self.clear_latched_buttons();
        }
    }

    /// Releases all currently latched keyboard keys in deterministic order.
    pub fn clear_latched_keys(&mut self) {
        let keys = core::mem::take(&mut self.held_keys);
        for code in keys {
            self.push_release_event(InputEvent::Key {
                code,
                state: InputButtonState::Released,
            });
        }
    }

    /// Releases all currently latched pointer buttons in deterministic order.
    pub fn clear_latched_buttons(&mut self) {
        let buttons = core::mem::take(&mut self.held_buttons);
        let pos = self.cursor_pos;
        for button in buttons {
            self.push_release_event(InputEvent::PointerButton {
                button,
                state: InputButtonState::Released,
                pos,
            });
        }
    }

    /// Returns `true` if any input events are queued awaiting [`Self::drain_tick_input`].
    #[must_use]
    pub fn has_pending_events(&self) -> bool {
        !self.pending_events.is_empty() || self.pending_pointer_move.is_some()
    }

    /// Returns the total number of queued events (including the coalesced pointer move, if any).
    #[must_use]
    pub fn pending_event_count(&self) -> usize {
        self.pending_events.len() + usize::from(self.pending_pointer_move.is_some())
    }

    /// Records a keyboard key transition with asymmetric stuck-key prevention:
    ///
    /// - When `pressed == true`: only records [`InputButtonState::Pressed`] and inserts into
    ///   `held_keys` when `!egui_consumed`, the pending queue is below
    ///   [`MAX_PENDING_INPUT_EVENTS`], and the key is not already held (suppressing OS repeat).
    /// - When `pressed == false`: **always** removes the key from `held_keys` and records
    ///   [`InputButtonState::Released`] if it was currently held, regardless of `egui_consumed`.
    pub fn on_key_event(&mut self, key: WinitKeyCode, pressed: bool, egui_consumed: bool) {
        let Some(sim_key) = map_winit_key(key) else {
            return;
        };
        if pressed {
            if !egui_consumed
                && self.pending_events.len() < MAX_PENDING_INPUT_EVENTS
                && self.held_keys.insert(sim_key)
            {
                self.pending_events.push(InputEvent::Key {
                    code: sim_key,
                    state: InputButtonState::Pressed,
                });
            }
        } else if self.held_keys.remove(&sim_key) {
            self.push_release_event(InputEvent::Key {
                code: sim_key,
                state: InputButtonState::Released,
            });
        }
    }

    /// Records a mouse button transition with asymmetric stuck-key prevention:
    ///
    /// - When `pressed == true`: only records [`InputButtonState::Pressed`] and inserts into
    ///   `held_buttons` when `!egui_consumed`, the pending queue is below
    ///   [`MAX_PENDING_INPUT_EVENTS`], and the button is not already held.
    /// - When `pressed == false`: **always** removes the button from `held_buttons` and records
    ///   [`InputButtonState::Released`] if it was currently held, regardless of `egui_consumed`.
    pub fn on_mouse_button(&mut self, button: MouseButton, pressed: bool, egui_consumed: bool) {
        let Some(sim_btn) = map_winit_mouse_button(button) else {
            return;
        };
        if pressed {
            if !egui_consumed
                && self.pending_events.len() < MAX_PENDING_INPUT_EVENTS
                && self.held_buttons.insert(sim_btn)
            {
                self.pending_events.push(InputEvent::PointerButton {
                    button: sim_btn,
                    state: InputButtonState::Pressed,
                    pos: self.cursor_pos,
                });
            }
        } else if self.held_buttons.remove(&sim_btn) {
            self.push_release_event(InputEvent::PointerButton {
                button: sim_btn,
                state: InputButtonState::Released,
                pos: self.cursor_pos,
            });
        }
    }

    /// Updates [`Self::cursor_pos`] and coalesces [`InputEvent::PointerMove`] (replacing any
    /// previously queued pointer move so at most one is emitted per [`Self::drain_tick_input`])
    /// when both coordinates are finite and `!egui_consumed`, canonicalizing `-0.0 -> +0.0`.
    pub fn on_cursor_moved(&mut self, pos: [f32; 2], egui_consumed: bool) {
        if egui_consumed || !pos[0].is_finite() || !pos[1].is_finite() {
            return;
        }
        let canonical = [canonicalize_zero_f32(pos[0]), canonicalize_zero_f32(pos[1])];
        self.cursor_pos = canonical;
        self.pending_pointer_move = Some(canonical);
    }

    /// Releases all currently latched keys and pointer buttons in deterministic order, queuing
    /// corresponding [`InputButtonState::Released`] events so downstream [`tethys_sim::UiInputRouter`]
    /// state never retains stale held inputs across window focus loss (`WindowEvent::Focused(false)`)
    /// or timeline discontinuities.
    ///
    /// Calling `clear_latched` when nothing is held is an idempotent no-op.
    pub fn clear_latched(&mut self) {
        self.clear_latched_keys();
        self.clear_latched_buttons();
    }

    /// Queues synthetic [`InputButtonState::Released`] events for every key, pointer button, or
    /// gamepad button held inside a restored [`tethys_sim::UiInputRouter`] that is not currently
    /// held physically in [`InputState`].
    ///
    /// Iteration follows the deterministic [`BTreeSet`] ordering and suppresses duplicate release
    /// events already queued for the next live tick.
    pub fn reconcile_router_releases(
        &mut self,
        router_held_keys: &BTreeSet<SimKeyCode>,
        router_held_pointer_buttons: &BTreeSet<PointerButton>,
        router_held_gamepad_buttons: &BTreeSet<(u8, GamepadButton)>,
    ) {
        for &code in router_held_keys {
            if !self.held_keys.contains(&code) {
                let already_queued = self.pending_events.iter().any(|event| {
                    matches!(
                        event,
                        InputEvent::Key {
                            code: existing,
                            state: InputButtonState::Released,
                        } if *existing == code
                    )
                });
                if !already_queued {
                    self.push_release_event(InputEvent::Key {
                        code,
                        state: InputButtonState::Released,
                    });
                }
            }
        }

        let pos = self.cursor_pos;
        for &button in router_held_pointer_buttons {
            if !self.held_buttons.contains(&button) {
                let already_queued = self.pending_events.iter().any(|event| {
                    matches!(
                        event,
                        InputEvent::PointerButton {
                            button: existing,
                            state: InputButtonState::Released,
                            ..
                        } if *existing == button
                    )
                });
                if !already_queued {
                    self.push_release_event(InputEvent::PointerButton {
                        button,
                        state: InputButtonState::Released,
                        pos,
                    });
                }
            }
        }

        for &(gamepad_id, button) in router_held_gamepad_buttons {
            let already_queued = self.pending_events.iter().any(|event| {
                matches!(
                    event,
                    InputEvent::GamepadButton {
                        gamepad_id: existing_gid,
                        button: existing_btn,
                        state: InputButtonState::Released,
                    } if *existing_gid == gamepad_id && *existing_btn == button
                )
            });
            if !already_queued {
                self.push_release_event(InputEvent::GamepadButton {
                    gamepad_id,
                    button,
                    state: InputButtonState::Released,
                });
            }
        }
    }

    /// Discards queued pointer motion and non-release input events while preserving any queued
    /// [`InputButtonState::Released`] events so stale paused pointer motion or presses are never
    /// dumped into the first live tick on `resume()` or `take_control()`.
    pub fn discard_pending_non_release_events(&mut self) {
        self.pending_pointer_move = None;
        self.pending_scroll_delta = [0.0, 0.0];
        self.pending_events
            .retain(|event| matches!(event.button_state(), Some(InputButtonState::Released)));
    }

    /// Discards any queued pending events without modifying cursor coordinates (used when
    /// resetting into a brand-new simulation timeline after full scene reload).
    pub fn discard_pending(&mut self) {
        self.pending_pointer_move = None;
        self.pending_scroll_delta = [0.0, 0.0];
        self.pending_events.clear();
    }

    /// Drains all queued input events (emitting at most one coalesced [`InputEvent::PointerMove`])
    /// into a canonicalized [`TickInputFrame`] stamped with `tick`.
    #[must_use]
    pub fn drain_tick_input(&mut self, tick: u64) -> TickInputFrame {
        let mut frame = TickInputFrame::new(tick);
        if let Some(pos) = self.pending_pointer_move.take() {
            frame.push(InputEvent::PointerMove { pos });
        }
        for event in self.pending_events.drain(..) {
            frame.push(event);
        }
        frame
    }

    fn push_release_event(&mut self, event: InputEvent) {
        if self.pending_events.len() >= MAX_PENDING_INPUT_EVENTS
            && let Some(idx) = self
                .pending_events
                .iter()
                .position(|e| !matches!(e.button_state(), Some(InputButtonState::Released)))
        {
            self.pending_events.remove(idx);
        }
        self.pending_events.push(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_key_release_across_egui_consumed_clears_held_keys_and_emits_key_up() {
        let mut input = InputState::new();

        // Press Space while game canvas has focus (`egui_consumed == false`).
        input.on_key_event(WinitKeyCode::Space, true, false);
        assert!(input.held_keys().contains(&SimKeyCode::Space));

        // OS key-repeat while already held must NOT emit a duplicate Pressed event.
        input.on_key_event(WinitKeyCode::Space, true, false);
        let frame0 = input.drain_tick_input(0);
        assert_eq!(
            frame0.events,
            vec![InputEvent::Key {
                code: SimKeyCode::Space,
                state: InputButtonState::Pressed,
            }]
        );

        // User moves cursor onto an egui widget (`egui_consumed == true`) and releases Space:
        // release MUST still clear `held_keys` and emit `Key::Released`!
        input.on_key_event(WinitKeyCode::Space, false, true);
        assert!(input.held_keys().is_empty());

        let frame1 = input.drain_tick_input(1);
        assert_eq!(
            frame1.events,
            vec![InputEvent::Key {
                code: SimKeyCode::Space,
                state: InputButtonState::Released,
            }]
        );

        // Releasing an unheld key while egui owns focus emits nothing.
        input.on_key_event(WinitKeyCode::Space, false, true);
        assert!(!input.has_pending_events());
    }

    #[test]
    fn new_press_and_pointer_move_blocked_when_egui_consumed_and_release_unblocked() {
        let mut input = InputState::new();

        // New key press and mouse press while egui owns focus are blocked.
        input.on_key_event(WinitKeyCode::KeyW, true, true);
        input.on_mouse_button(MouseButton::Left, true, true);
        input.on_cursor_moved([120.0, 240.0], true);
        assert!(input.held_keys().is_empty());
        assert!(input.held_buttons().is_empty());
        assert_eq!(input.cursor_pos(), [0.0, 0.0]);
        assert!(!input.has_pending_events());

        // Press mouse button on game canvas, then release while egui claims pointer.
        input.on_cursor_moved([-0.0, 42.5], false);
        assert_eq!(input.cursor_pos()[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(input.cursor_pos()[1], 42.5);
        input.on_mouse_button(MouseButton::Left, true, false);
        assert!(input.held_buttons().contains(&PointerButton::Primary));
        let _ = input.drain_tick_input(0);

        input.on_mouse_button(MouseButton::Left, false, true);
        assert!(input.held_buttons().is_empty());
        let frame1 = input.drain_tick_input(1);
        assert_eq!(
            frame1.events,
            vec![InputEvent::PointerButton {
                button: PointerButton::Primary,
                state: InputButtonState::Released,
                pos: [0.0, 42.5],
            }]
        );
    }

    #[test]
    fn non_finite_cursor_coordinates_are_ignored_and_neg_zero_is_canonicalized() {
        let mut input = InputState::new();
        input.on_cursor_moved([f32::NAN, 10.0], false);
        input.on_cursor_moved([10.0, f32::INFINITY], false);
        input.on_cursor_moved([f32::NEG_INFINITY, 0.0], false);
        assert!(!input.has_pending_events());
        assert_eq!(input.cursor_pos(), [0.0, 0.0]);

        input.on_cursor_moved([-0.0, -0.0], false);
        let frame = input.drain_tick_input(5);
        assert_eq!(frame.tick, 5);
        assert_eq!(frame.events.len(), 1);
        match &frame.events[0] {
            InputEvent::PointerMove { pos } => {
                assert_eq!(pos[0].to_bits(), 0.0_f32.to_bits());
                assert_eq!(pos[1].to_bits(), 0.0_f32.to_bits());
            }
            other => panic!("expected PointerMove, got {other:?}"),
        }
    }

    #[test]
    fn clear_latched_releases_all_held_keys_and_buttons_deterministically() {
        let mut input = InputState::new();
        input.on_cursor_moved([320.0, 180.0], false);
        input.on_key_event(WinitKeyCode::KeyD, true, false);
        input.on_key_event(WinitKeyCode::KeyA, true, false);
        input.on_mouse_button(MouseButton::Right, true, false);
        input.on_mouse_button(MouseButton::Left, true, false);
        let _ = input.drain_tick_input(10);

        assert_eq!(input.held_keys().len(), 2);
        assert_eq!(input.held_buttons().len(), 2);

        input.clear_latched();
        assert!(input.held_keys().is_empty());
        assert!(input.held_buttons().is_empty());

        let frame = input.drain_tick_input(11);
        assert_eq!(
            frame.events,
            vec![
                InputEvent::Key {
                    code: SimKeyCode::KeyA,
                    state: InputButtonState::Released,
                },
                InputEvent::Key {
                    code: SimKeyCode::KeyD,
                    state: InputButtonState::Released,
                },
                InputEvent::PointerButton {
                    button: PointerButton::Primary,
                    state: InputButtonState::Released,
                    pos: [320.0, 180.0],
                },
                InputEvent::PointerButton {
                    button: PointerButton::Secondary,
                    state: InputButtonState::Released,
                    pos: [320.0, 180.0],
                },
            ]
        );

        // Second clear_latched is idempotent.
        input.clear_latched();
        assert!(!input.has_pending_events());
    }

    #[test]
    fn map_winit_key_covers_all_named_sim_keycodes() {
        let samples = [
            (WinitKeyCode::ArrowUp, SimKeyCode::ArrowUp),
            (WinitKeyCode::ArrowDown, SimKeyCode::ArrowDown),
            (WinitKeyCode::ArrowLeft, SimKeyCode::ArrowLeft),
            (WinitKeyCode::ArrowRight, SimKeyCode::ArrowRight),
            (WinitKeyCode::Tab, SimKeyCode::Tab),
            (WinitKeyCode::Enter, SimKeyCode::Enter),
            (WinitKeyCode::Space, SimKeyCode::Space),
            (WinitKeyCode::Escape, SimKeyCode::Escape),
            (WinitKeyCode::Backspace, SimKeyCode::Backspace),
            (WinitKeyCode::ShiftLeft, SimKeyCode::ShiftLeft),
            (WinitKeyCode::ShiftRight, SimKeyCode::ShiftRight),
            (WinitKeyCode::ControlLeft, SimKeyCode::ControlLeft),
            (WinitKeyCode::ControlRight, SimKeyCode::ControlRight),
            (WinitKeyCode::KeyA, SimKeyCode::KeyA),
            (WinitKeyCode::KeyZ, SimKeyCode::KeyZ),
            (WinitKeyCode::Digit0, SimKeyCode::Digit0),
            (WinitKeyCode::Digit9, SimKeyCode::Digit9),
        ];
        for (winit_k, sim_k) in samples {
            assert_eq!(map_winit_key(winit_k), Some(sim_k));
        }
        assert_eq!(map_winit_key(WinitKeyCode::F12), None);
    }

    #[test]
    fn cursor_moved_coalesces_20000_events_and_discard_non_release_preserves_releases() {
        let mut input = InputState::new();

        for i in 0..20_000u32 {
            input.on_cursor_moved([i as f32, (i as f32) * 0.5], false);
        }
        assert_eq!(input.pending_event_count(), 1);

        let frame = input.drain_tick_input(1);
        let move_events: Vec<&InputEvent> = frame
            .events
            .iter()
            .filter(|e| matches!(e, InputEvent::PointerMove { .. }))
            .collect();
        assert_eq!(move_events.len(), 1);
        assert_eq!(
            move_events[0],
            &InputEvent::PointerMove {
                pos: [19_999.0, 9_999.5]
            }
        );

        // Pump more cursor moves alongside a press + release and verify
        // `discard_pending_non_release_events` drops pointer moves & presses while preserving
        // the release.
        input.on_cursor_moved([10.0, 20.0], false);
        input.on_key_event(WinitKeyCode::KeyW, true, false);
        input.on_key_event(WinitKeyCode::KeyW, false, false);
        input.discard_pending_non_release_events();
        let cleaned = input.drain_tick_input(2);
        assert_eq!(
            cleaned.events,
            vec![InputEvent::Key {
                code: SimKeyCode::KeyW,
                state: InputButtonState::Released,
            }]
        );
    }

    #[test]
    fn pending_events_defensive_cap_prevents_unbounded_growth() {
        let mut input = InputState::new();
        for _ in 0..(MAX_PENDING_INPUT_EVENTS + 500) {
            input.on_key_event(WinitKeyCode::Space, true, false);
            input.on_key_event(WinitKeyCode::Space, false, false);
        }
        assert!(input.pending_event_count() <= MAX_PENDING_INPUT_EVENTS);
        let frame = input.drain_tick_input(0);
        assert!(frame.events.len() <= MAX_PENDING_INPUT_EVENTS);
    }

    #[test]
    fn reconcile_router_releases_emits_only_unheld_inputs_without_duplicates() {
        let mut input = InputState::new();
        input.on_cursor_moved([50.0, 60.0], false);
        input.on_key_event(WinitKeyCode::KeyA, true, false);
        let _ = input.drain_tick_input(0);

        let router_keys = BTreeSet::from([SimKeyCode::KeyA, SimKeyCode::KeyW]);
        let router_buttons = BTreeSet::from([PointerButton::Primary]);
        let router_gamepads = BTreeSet::from([(0u8, GamepadButton::South)]);

        input.reconcile_router_releases(&router_keys, &router_buttons, &router_gamepads);
        // Calling twice must not duplicate pending releases.
        input.reconcile_router_releases(&router_keys, &router_buttons, &router_gamepads);

        let frame = input.drain_tick_input(1);
        assert_eq!(
            frame.events,
            vec![
                InputEvent::Key {
                    code: SimKeyCode::KeyW,
                    state: InputButtonState::Released,
                },
                InputEvent::PointerButton {
                    button: PointerButton::Primary,
                    state: InputButtonState::Released,
                    pos: [50.0, 60.0],
                },
                InputEvent::GamepadButton {
                    gamepad_id: 0,
                    button: GamepadButton::South,
                    state: InputButtonState::Released,
                },
            ]
        );
    }

    #[test]
    fn overlay_input_gate_blocks_pointer_wheel_keyboard_and_releases_latched_on_focus_shift() {
        let mut input = InputState::new();
        let blocked_ptr = OverlayInputGate::new(true, false);
        let blocked_both = OverlayInputGate::new(true, true);
        let open = OverlayInputGate::default();

        // Pointer & wheel blocked when egui wants pointer; keyboard still open.
        assert!(!input.on_gated_cursor_moved([100.0, 200.0], blocked_ptr));
        assert!(!input.on_gated_mouse_button(MouseButton::Left, true, blocked_ptr));
        assert!(!input.on_gated_mouse_wheel([0.0, 4.0], blocked_ptr));
        assert!(input.on_gated_key_event(WinitKeyCode::KeyW, true, blocked_ptr));
        assert_eq!(input.cursor_pos(), [0.0, 0.0]);
        assert_eq!(input.pending_scroll_delta(), [0.0, 0.0]);
        assert!(input.held_keys().contains(&SimKeyCode::KeyW));

        // Open gate accepts pointer, wheel, and mouse press.
        assert!(input.on_gated_cursor_moved([50.0, 60.0], open));
        assert!(input.on_gated_mouse_button(MouseButton::Right, true, open));
        assert!(input.on_gated_mouse_wheel([1.5, -2.5], open));
        assert_eq!(input.take_scroll_delta(), [1.5, -2.5]);
        assert_eq!(input.pending_scroll_delta(), [0.0, 0.0]);
        let _ = input.drain_tick_input(0);

        // Shifting focus to UI releases latched keyboard keys and mouse buttons cleanly.
        input.on_overlay_focus_changed(open, blocked_both);
        assert!(input.held_keys().is_empty());
        assert!(input.held_buttons().is_empty());
        let frame = input.drain_tick_input(1);
        assert_eq!(
            frame.events,
            vec![
                InputEvent::Key {
                    code: SimKeyCode::KeyW,
                    state: InputButtonState::Released,
                },
                InputEvent::PointerButton {
                    button: PointerButton::Secondary,
                    state: InputButtonState::Released,
                    pos: [50.0, 60.0],
                },
            ]
        );
    }
}
