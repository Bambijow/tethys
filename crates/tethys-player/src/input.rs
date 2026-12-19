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
    InputButtonState, InputEvent, KeyCode as SimKeyCode, PointerButton, TickInputFrame,
};
use winit::event::MouseButton;
use winit::keyboard::KeyCode as WinitKeyCode;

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

/// Stuck-key-safe interactive input accumulator converting `winit` keyboard, pointer button, and
/// cursor motion events into canonical [`TickInputFrame`] batches.
#[derive(Clone, Debug, Default)]
pub struct InputState {
    held_keys: BTreeSet<SimKeyCode>,
    held_buttons: BTreeSet<PointerButton>,
    cursor_pos: [f32; 2],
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

    /// Returns `true` if any input events are queued awaiting [`Self::drain_tick_input`].
    #[must_use]
    pub fn has_pending_events(&self) -> bool {
        !self.pending_events.is_empty()
    }

    /// Records a keyboard key transition with asymmetric stuck-key prevention:
    ///
    /// - When `pressed == true`: only records [`InputButtonState::Pressed`] and inserts into
    ///   `held_keys` when `!egui_consumed` and the key is not already held (suppressing OS repeat).
    /// - When `pressed == false`: **always** removes the key from `held_keys` and records
    ///   [`InputButtonState::Released`] if it was currently held, regardless of `egui_consumed`.
    pub fn on_key_event(&mut self, key: WinitKeyCode, pressed: bool, egui_consumed: bool) {
        let Some(sim_key) = map_winit_key(key) else {
            return;
        };
        if pressed {
            if !egui_consumed && self.held_keys.insert(sim_key) {
                self.pending_events.push(InputEvent::Key {
                    code: sim_key,
                    state: InputButtonState::Pressed,
                });
            }
        } else if self.held_keys.remove(&sim_key) {
            self.pending_events.push(InputEvent::Key {
                code: sim_key,
                state: InputButtonState::Released,
            });
        }
    }

    /// Records a mouse button transition with asymmetric stuck-key prevention:
    ///
    /// - When `pressed == true`: only records [`InputButtonState::Pressed`] and inserts into
    ///   `held_buttons` when `!egui_consumed` and the button is not already held.
    /// - When `pressed == false`: **always** removes the button from `held_buttons` and records
    ///   [`InputButtonState::Released`] if it was currently held, regardless of `egui_consumed`.
    pub fn on_mouse_button(&mut self, button: MouseButton, pressed: bool, egui_consumed: bool) {
        let Some(sim_btn) = map_winit_mouse_button(button) else {
            return;
        };
        if pressed {
            if !egui_consumed && self.held_buttons.insert(sim_btn) {
                self.pending_events.push(InputEvent::PointerButton {
                    button: sim_btn,
                    state: InputButtonState::Pressed,
                    pos: self.cursor_pos,
                });
            }
        } else if self.held_buttons.remove(&sim_btn) {
            self.pending_events.push(InputEvent::PointerButton {
                button: sim_btn,
                state: InputButtonState::Released,
                pos: self.cursor_pos,
            });
        }
    }

    /// Updates [`Self::cursor_pos`] and queues [`InputEvent::PointerMove`] when both coordinates
    /// are finite and `!egui_consumed`, canonicalizing `-0.0 -> +0.0`.
    pub fn on_cursor_moved(&mut self, pos: [f32; 2], egui_consumed: bool) {
        if egui_consumed || !pos[0].is_finite() || !pos[1].is_finite() {
            return;
        }
        let canonical = [canonicalize_zero_f32(pos[0]), canonicalize_zero_f32(pos[1])];
        self.cursor_pos = canonical;
        self.pending_events
            .push(InputEvent::PointerMove { pos: canonical });
    }

    /// Releases all currently latched keys and pointer buttons in deterministic order, queuing
    /// corresponding [`InputButtonState::Released`] events so downstream [`tethys_sim::UiInputRouter`]
    /// state never retains stale held inputs across window focus loss (`WindowEvent::Focused(false)`)
    /// or timeline discontinuities.
    ///
    /// Calling `clear_latched` when nothing is held is an idempotent no-op.
    pub fn clear_latched(&mut self) {
        let keys = core::mem::take(&mut self.held_keys);
        for code in keys {
            self.pending_events.push(InputEvent::Key {
                code,
                state: InputButtonState::Released,
            });
        }
        let buttons = core::mem::take(&mut self.held_buttons);
        let pos = self.cursor_pos;
        for button in buttons {
            self.pending_events.push(InputEvent::PointerButton {
                button,
                state: InputButtonState::Released,
                pos,
            });
        }
    }

    /// Discards any queued pending events without modifying cursor coordinates (used when
    /// resetting into a brand-new simulation timeline after full scene reload).
    pub fn discard_pending(&mut self) {
        self.pending_events.clear();
    }

    /// Drains all queued input events into a canonicalized [`TickInputFrame`] stamped with `tick`.
    #[must_use]
    pub fn drain_tick_input(&mut self, tick: u64) -> TickInputFrame {
        let mut frame = TickInputFrame::new(tick);
        for event in self.pending_events.drain(..) {
            frame.push(event);
        }
        frame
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
}
