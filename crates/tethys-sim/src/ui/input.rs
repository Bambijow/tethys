//! Deterministic headless input events, action mapping, Open-Argus causal UI input traces,
//! UI interaction events, and filtered gameplay input frames for the Simulation Plane.

use core::fmt;
use std::collections::BTreeMap;

use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use tethys_core::math::canonicalize_zero_f32;
use tethys_core::{StateHash, StateHasher};

use crate::error::{SimError, SimResult};
use crate::ui::schema::UiNodeIndex;

/// Canonical UI directional navigation action: move focus upward (`"ui_up"`).
pub const ACTION_UI_UP: &str = "ui_up";

/// Canonical UI directional navigation action: move focus downward (`"ui_down"`).
pub const ACTION_UI_DOWN: &str = "ui_down";

/// Canonical UI directional navigation action: move focus leftward (`"ui_left"`).
pub const ACTION_UI_LEFT: &str = "ui_left";

/// Canonical UI directional navigation action: move focus rightward (`"ui_right"`).
pub const ACTION_UI_RIGHT: &str = "ui_right";

/// Canonical UI sequential focus action: advance to next focusable widget (`"ui_next"`).
pub const ACTION_UI_NEXT: &str = "ui_next";

/// Canonical UI sequential focus action: move to previous focusable widget (`"ui_prev"`).
pub const ACTION_UI_PREV: &str = "ui_prev";

/// Canonical UI confirm/activate action (`"ui_confirm"`).
pub const ACTION_UI_CONFIRM: &str = "ui_confirm";

/// Canonical UI cancel/dismiss action (`"ui_cancel"`).
pub const ACTION_UI_CANCEL: &str = "ui_cancel";

/// Canonical action name for primary pointer button interactions (`"pointer_primary"`).
pub const ACTION_POINTER_PRIMARY: &str = "pointer_primary";

/// Canonical action name for secondary pointer button interactions (`"pointer_secondary"`).
pub const ACTION_POINTER_SECONDARY: &str = "pointer_secondary";

/// Canonical action name for middle pointer button interactions (`"pointer_middle"`).
pub const ACTION_POINTER_MIDDLE: &str = "pointer_middle";

/// Canonical action name resolved for pointer cursor movement (`"pointer_move"`).
pub const ACTION_POINTER_MOVE: &str = "pointer_move";

/// Canonical Open-Argus stage name for the Simulation Plane `taffy` UI router (`"ui_taffy"`).
pub const ARGUS_UI_TAFFY_STAGE: &str = "ui_taffy";

/// Returns `true` if `action` is one of the built-in UI focus/activation action names.
#[inline]
pub fn is_canonical_ui_action(action: &str) -> bool {
    matches!(
        action,
        ACTION_UI_UP
            | ACTION_UI_DOWN
            | ACTION_UI_LEFT
            | ACTION_UI_RIGHT
            | ACTION_UI_NEXT
            | ACTION_UI_PREV
            | ACTION_UI_CONFIRM
            | ACTION_UI_CANCEL
    )
}

#[inline]
fn parse_canonical_u32(s: &str) -> Option<u32> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || (bytes.len() > 1 && bytes[0] == b'0') {
        return None;
    }
    if !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    s.parse::<u32>().ok()
}

#[inline]
fn parse_canonical_u8(s: &str) -> Option<u8> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || (bytes.len() > 1 && bytes[0] == b'0') {
        return None;
    }
    if !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    s.parse::<u8>().ok()
}

/// Logical pointer (mouse / touch / pen) button identifier.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointerButton {
    /// Primary pointer button (typically left mouse button or touch tap).
    Primary,
    /// Secondary pointer button (typically right mouse button).
    Secondary,
    /// Middle pointer button (typically wheel click).
    Middle,
    /// Auxiliary numbered pointer button (e.g. side mouse buttons).
    Aux(u8),
}

impl PointerButton {
    /// Feeds canonical deterministic button state into a [`StateHasher`].
    pub fn hash_state(self, hasher: &mut StateHasher) {
        match self {
            Self::Primary => hasher.update_u8(0),
            Self::Secondary => hasher.update_u8(1),
            Self::Middle => hasher.update_u8(2),
            Self::Aux(n) => {
                hasher.update_u8(3);
                hasher.update_u8(n);
            }
        }
    }

    const fn static_fallback_action_name(self) -> Option<&'static str> {
        match self {
            Self::Primary => Some("pointer:primary"),
            Self::Secondary => Some("pointer:secondary"),
            Self::Middle => Some("pointer:middle"),
            Self::Aux(_) => None,
        }
    }

    fn fallback_action_name(self) -> String {
        match (self.static_fallback_action_name(), self) {
            (Some(s), _) => s.to_owned(),
            (None, Self::Aux(n)) => format!("pointer:aux_{n}"),
            (None, _) => unreachable!(),
        }
    }

    fn matches_fallback_action(self, target_action: &str) -> bool {
        match (self.static_fallback_action_name(), self) {
            (Some(s), _) => s == target_action,
            (None, Self::Aux(n)) => {
                target_action
                    .strip_prefix("pointer:aux_")
                    .and_then(parse_canonical_u8)
                    == Some(n)
            }
            (None, _) => unreachable!(),
        }
    }
}

/// Canonical platform-independent keyboard key identifier for Simulation Plane input frames.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyCode {
    /// Up arrow key.
    ArrowUp,
    /// Down arrow key.
    ArrowDown,
    /// Left arrow key.
    ArrowLeft,
    /// Right arrow key.
    ArrowRight,
    /// Tab key.
    Tab,
    /// Enter / Return key.
    Enter,
    /// Spacebar key.
    Space,
    /// Escape key.
    Escape,
    /// Backspace key.
    Backspace,
    /// Left Shift modifier key.
    ShiftLeft,
    /// Right Shift modifier key.
    ShiftRight,
    /// Left Control modifier key.
    ControlLeft,
    /// Right Control modifier key.
    ControlRight,
    /// Letter `A` key.
    KeyA,
    /// Letter `B` key.
    KeyB,
    /// Letter `C` key.
    KeyC,
    /// Letter `D` key.
    KeyD,
    /// Letter `E` key.
    KeyE,
    /// Letter `F` key.
    KeyF,
    /// Letter `G` key.
    KeyG,
    /// Letter `H` key.
    KeyH,
    /// Letter `I` key.
    KeyI,
    /// Letter `J` key.
    KeyJ,
    /// Letter `K` key.
    KeyK,
    /// Letter `L` key.
    KeyL,
    /// Letter `M` key.
    KeyM,
    /// Letter `N` key.
    KeyN,
    /// Letter `O` key.
    KeyO,
    /// Letter `P` key.
    KeyP,
    /// Letter `Q` key.
    KeyQ,
    /// Letter `R` key.
    KeyR,
    /// Letter `S` key.
    KeyS,
    /// Letter `T` key.
    KeyT,
    /// Letter `U` key.
    KeyU,
    /// Letter `V` key.
    KeyV,
    /// Letter `W` key.
    KeyW,
    /// Letter `X` key.
    KeyX,
    /// Letter `Y` key.
    KeyY,
    /// Letter `Z` key.
    KeyZ,
    /// Top-row digit `0` key.
    Digit0,
    /// Top-row digit `1` key.
    Digit1,
    /// Top-row digit `2` key.
    Digit2,
    /// Top-row digit `3` key.
    Digit3,
    /// Top-row digit `4` key.
    Digit4,
    /// Top-row digit `5` key.
    Digit5,
    /// Top-row digit `6` key.
    Digit6,
    /// Top-row digit `7` key.
    Digit7,
    /// Top-row digit `8` key.
    Digit8,
    /// Top-row digit `9` key.
    Digit9,
    /// Raw hardware/HID scancode fallback.
    Scancode(u32),
}

impl KeyCode {
    const fn discriminant_tag(self) -> (u8, u32) {
        match self {
            Self::ArrowUp => (0, 0),
            Self::ArrowDown => (1, 0),
            Self::ArrowLeft => (2, 0),
            Self::ArrowRight => (3, 0),
            Self::Tab => (4, 0),
            Self::Enter => (5, 0),
            Self::Space => (6, 0),
            Self::Escape => (7, 0),
            Self::Backspace => (8, 0),
            Self::ShiftLeft => (9, 0),
            Self::ShiftRight => (10, 0),
            Self::ControlLeft => (11, 0),
            Self::ControlRight => (12, 0),
            Self::KeyA => (13, 0),
            Self::KeyB => (14, 0),
            Self::KeyC => (15, 0),
            Self::KeyD => (16, 0),
            Self::KeyE => (17, 0),
            Self::KeyF => (18, 0),
            Self::KeyG => (19, 0),
            Self::KeyH => (20, 0),
            Self::KeyI => (21, 0),
            Self::KeyJ => (22, 0),
            Self::KeyK => (23, 0),
            Self::KeyL => (24, 0),
            Self::KeyM => (25, 0),
            Self::KeyN => (26, 0),
            Self::KeyO => (27, 0),
            Self::KeyP => (28, 0),
            Self::KeyQ => (29, 0),
            Self::KeyR => (30, 0),
            Self::KeyS => (31, 0),
            Self::KeyT => (32, 0),
            Self::KeyU => (33, 0),
            Self::KeyV => (34, 0),
            Self::KeyW => (35, 0),
            Self::KeyX => (36, 0),
            Self::KeyY => (37, 0),
            Self::KeyZ => (38, 0),
            Self::Digit0 => (39, 0),
            Self::Digit1 => (40, 0),
            Self::Digit2 => (41, 0),
            Self::Digit3 => (42, 0),
            Self::Digit4 => (43, 0),
            Self::Digit5 => (44, 0),
            Self::Digit6 => (45, 0),
            Self::Digit7 => (46, 0),
            Self::Digit8 => (47, 0),
            Self::Digit9 => (48, 0),
            Self::Scancode(code) => (49, code),
        }
    }

    /// Feeds canonical deterministic key code state into a [`StateHasher`].
    pub fn hash_state(self, hasher: &mut StateHasher) {
        let (tag, payload) = self.discriminant_tag();
        hasher.update_u8(tag);
        if tag == 49 {
            hasher.update_u32(payload);
        }
    }

    const fn static_fallback_action_name(self) -> Option<&'static str> {
        match self {
            Self::ArrowUp => Some("key:arrow_up"),
            Self::ArrowDown => Some("key:arrow_down"),
            Self::ArrowLeft => Some("key:arrow_left"),
            Self::ArrowRight => Some("key:arrow_right"),
            Self::Tab => Some("key:tab"),
            Self::Enter => Some("key:enter"),
            Self::Space => Some("key:space"),
            Self::Escape => Some("key:escape"),
            Self::Backspace => Some("key:backspace"),
            Self::ShiftLeft => Some("key:shift_left"),
            Self::ShiftRight => Some("key:shift_right"),
            Self::ControlLeft => Some("key:control_left"),
            Self::ControlRight => Some("key:control_right"),
            Self::KeyA => Some("key:a"),
            Self::KeyB => Some("key:b"),
            Self::KeyC => Some("key:c"),
            Self::KeyD => Some("key:d"),
            Self::KeyE => Some("key:e"),
            Self::KeyF => Some("key:f"),
            Self::KeyG => Some("key:g"),
            Self::KeyH => Some("key:h"),
            Self::KeyI => Some("key:i"),
            Self::KeyJ => Some("key:j"),
            Self::KeyK => Some("key:k"),
            Self::KeyL => Some("key:l"),
            Self::KeyM => Some("key:m"),
            Self::KeyN => Some("key:n"),
            Self::KeyO => Some("key:o"),
            Self::KeyP => Some("key:p"),
            Self::KeyQ => Some("key:q"),
            Self::KeyR => Some("key:r"),
            Self::KeyS => Some("key:s"),
            Self::KeyT => Some("key:t"),
            Self::KeyU => Some("key:u"),
            Self::KeyV => Some("key:v"),
            Self::KeyW => Some("key:w"),
            Self::KeyX => Some("key:x"),
            Self::KeyY => Some("key:y"),
            Self::KeyZ => Some("key:z"),
            Self::Digit0 => Some("key:digit_0"),
            Self::Digit1 => Some("key:digit_1"),
            Self::Digit2 => Some("key:digit_2"),
            Self::Digit3 => Some("key:digit_3"),
            Self::Digit4 => Some("key:digit_4"),
            Self::Digit5 => Some("key:digit_5"),
            Self::Digit6 => Some("key:digit_6"),
            Self::Digit7 => Some("key:digit_7"),
            Self::Digit8 => Some("key:digit_8"),
            Self::Digit9 => Some("key:digit_9"),
            Self::Scancode(_) => None,
        }
    }

    fn fallback_action_name(self) -> String {
        match (self.static_fallback_action_name(), self) {
            (Some(s), _) => s.to_owned(),
            (None, Self::Scancode(code)) => format!("key:scancode_{code}"),
            (None, _) => unreachable!(),
        }
    }

    fn matches_fallback_action(self, target_action: &str) -> bool {
        match (self.static_fallback_action_name(), self) {
            (Some(s), _) => s == target_action,
            (None, Self::Scancode(code)) => {
                target_action
                    .strip_prefix("key:scancode_")
                    .and_then(parse_canonical_u32)
                    == Some(code)
            }
            (None, _) => unreachable!(),
        }
    }
}

/// Canonical standard-layout gamepad digital button identifier.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GamepadButton {
    /// Bottom face button (A / Cross).
    South,
    /// Right face button (B / Circle).
    East,
    /// Left face button (X / Square).
    West,
    /// Top face button (Y / Triangle).
    North,
    /// Directional pad Up.
    DPadUp,
    /// Directional pad Down.
    DPadDown,
    /// Directional pad Left.
    DPadLeft,
    /// Directional pad Right.
    DPadRight,
    /// Left shoulder bumper (L1 / LB).
    LeftBumper,
    /// Right shoulder bumper (R1 / RB).
    RightBumper,
    /// Start / Menu / Options button.
    Start,
    /// Select / Back / Share / View button.
    Select,
}

impl GamepadButton {
    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::South => 0,
            Self::East => 1,
            Self::West => 2,
            Self::North => 3,
            Self::DPadUp => 4,
            Self::DPadDown => 5,
            Self::DPadLeft => 6,
            Self::DPadRight => 7,
            Self::LeftBumper => 8,
            Self::RightBumper => 9,
            Self::Start => 10,
            Self::Select => 11,
        }
    }

    /// Feeds canonical deterministic gamepad button state into a [`StateHasher`].
    pub fn hash_state(self, hasher: &mut StateHasher) {
        hasher.update_u8(self.discriminant_u8());
    }

    const fn static_fallback_action_name(self) -> &'static str {
        match self {
            Self::South => "gamepad:south",
            Self::East => "gamepad:east",
            Self::West => "gamepad:west",
            Self::North => "gamepad:north",
            Self::DPadUp => "gamepad:dpad_up",
            Self::DPadDown => "gamepad:dpad_down",
            Self::DPadLeft => "gamepad:dpad_left",
            Self::DPadRight => "gamepad:dpad_right",
            Self::LeftBumper => "gamepad:left_bumper",
            Self::RightBumper => "gamepad:right_bumper",
            Self::Start => "gamepad:start",
            Self::Select => "gamepad:select",
        }
    }

    fn fallback_action_name(self) -> String {
        self.static_fallback_action_name().to_owned()
    }

    #[inline]
    fn matches_fallback_action(self, target_action: &str) -> bool {
        self.static_fallback_action_name() == target_action
    }
}

/// Digital transition state of a key, button, or discrete action input event.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputButtonState {
    /// Initial transition from unpressed to pressed.
    Pressed,
    /// Transition from pressed back to unpressed.
    Released,
    /// Key-repeat or held-repeat pulse while remaining pressed.
    Repeated,
}

impl InputButtonState {
    /// Returns `true` if this state is [`Self::Pressed`].
    #[inline]
    pub const fn is_pressed(self) -> bool {
        matches!(self, Self::Pressed)
    }

    /// Returns `true` if this state is [`Self::Released`].
    #[inline]
    pub const fn is_released(self) -> bool {
        matches!(self, Self::Released)
    }

    /// Returns `true` if this state is [`Self::Pressed`] or [`Self::Repeated`].
    #[inline]
    pub const fn is_pressed_or_repeated(self) -> bool {
        matches!(self, Self::Pressed | Self::Repeated)
    }

    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::Pressed => 0,
            Self::Released => 1,
            Self::Repeated => 2,
        }
    }

    /// Feeds canonical deterministic button state into a [`StateHasher`].
    pub fn hash_state(self, hasher: &mut StateHasher) {
        hasher.update_u8(self.discriminant_u8());
    }
}

/// Stable `u8`-discriminant classification of an [`InputEvent`] for POD trace events.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiInputKind {
    /// Pointer cursor movement (`0`).
    PointerMove = 0,
    /// Pointer button press, release, or repeat (`1`).
    PointerButton = 1,
    /// Keyboard key press, release, or repeat (`2`).
    Key = 2,
    /// Gamepad digital button press, release, or repeat (`3`).
    GamepadButton = 3,
    /// High-level named action event (`4`).
    Action = 4,
}

impl UiInputKind {
    /// Returns the stable `u8` discriminant (`0..=4`).
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decodes a `u8` discriminant back into a [`UiInputKind`], returning `None` if out of range.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::PointerMove),
            1 => Some(Self::PointerButton),
            2 => Some(Self::Key),
            3 => Some(Self::GamepadButton),
            4 => Some(Self::Action),
            _ => None,
        }
    }

    /// Feeds the stable `u8` discriminant into a [`StateHasher`].
    pub fn hash_state(self, hasher: &mut StateHasher) {
        hasher.update_u8(self.as_u8());
    }
}

#[inline]
fn canonical_pos2(pos: [f32; 2]) -> [f32; 2] {
    [canonicalize_zero_f32(pos[0]), canonicalize_zero_f32(pos[1])]
}

/// Single deterministic input event recorded inside a [`TickInputFrame`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputEvent {
    /// Pointer cursor moved to logical viewport coordinates `pos` (`[x, y]`).
    PointerMove {
        /// Logical viewport coordinates `[x, y]`.
        pos: [f32; 2],
    },
    /// Pointer button state transition at logical viewport coordinates `pos` (`[x, y]`).
    PointerButton {
        /// Logical pointer button.
        button: PointerButton,
        /// Button transition state.
        state: InputButtonState,
        /// Logical viewport coordinates `[x, y]`.
        pos: [f32; 2],
    },
    /// Keyboard key state transition.
    Key {
        /// Canonical key identifier.
        code: KeyCode,
        /// Key transition state.
        state: InputButtonState,
    },
    /// Gamepad button state transition on controller `gamepad_id`.
    GamepadButton {
        /// Deterministic zero-based controller slot identifier.
        gamepad_id: u8,
        /// Canonical gamepad button.
        button: GamepadButton,
        /// Button transition state.
        state: InputButtonState,
    },
    /// High-level named action event (e.g. scripted `critic.play` input timeline).
    Action {
        /// Canonical action identifier (e.g. `"jump"`, `"ui_confirm"`).
        name: String,
        /// Scalar action value (`1.0` for digital press, `0.0` for release, or analog value).
        value: f32,
        /// Transition state associated with this action sample.
        state: InputButtonState,
    },
}

impl InputEvent {
    /// Returns the stable [`UiInputKind`] classification for this event.
    #[inline]
    pub const fn kind(&self) -> UiInputKind {
        match self {
            Self::PointerMove { .. } => UiInputKind::PointerMove,
            Self::PointerButton { .. } => UiInputKind::PointerButton,
            Self::Key { .. } => UiInputKind::Key,
            Self::GamepadButton { .. } => UiInputKind::GamepadButton,
            Self::Action { .. } => UiInputKind::Action,
        }
    }

    /// Returns the [`InputButtonState`] if this event carries a button/key/action transition.
    #[inline]
    pub const fn button_state(&self) -> Option<InputButtonState> {
        match self {
            Self::PointerMove { .. } => None,
            Self::PointerButton { state, .. }
            | Self::Key { state, .. }
            | Self::GamepadButton { state, .. }
            | Self::Action { state, .. } => Some(*state),
        }
    }

    /// Returns the canonicalized pointer coordinates `[x, y]` if this is a pointer event.
    #[inline]
    pub fn pointer_pos(&self) -> Option<[f32; 2]> {
        match self {
            Self::PointerMove { pos } | Self::PointerButton { pos, .. } => {
                Some(canonical_pos2(*pos))
            }
            Self::Key { .. } | Self::GamepadButton { .. } | Self::Action { .. } => None,
        }
    }

    /// Normalizes `-0.0` to `+0.0` on all floating-point payloads in-place.
    #[inline]
    pub fn canonicalize(&mut self) {
        match self {
            Self::PointerMove { pos } | Self::PointerButton { pos, .. } => {
                *pos = canonical_pos2(*pos);
            }
            Self::Action { value, .. } => {
                *value = canonicalize_zero_f32(*value);
            }
            Self::Key { .. } | Self::GamepadButton { .. } => {}
        }
    }

    /// Returns `self` with `-0.0` normalized to `+0.0` on all floating-point payloads.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.canonicalize();
        self
    }

    /// Feeds canonical deterministic event data into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        self.kind().hash_state(hasher);
        match self {
            Self::PointerMove { pos } => {
                hasher.update_f32_canonical(pos[0]);
                hasher.update_f32_canonical(pos[1]);
            }
            Self::PointerButton { button, state, pos } => {
                button.hash_state(hasher);
                state.hash_state(hasher);
                hasher.update_f32_canonical(pos[0]);
                hasher.update_f32_canonical(pos[1]);
            }
            Self::Key { code, state } => {
                code.hash_state(hasher);
                state.hash_state(hasher);
            }
            Self::GamepadButton {
                gamepad_id,
                button,
                state,
            } => {
                hasher.update_u8(*gamepad_id);
                button.hash_state(hasher);
                state.hash_state(hasher);
            }
            Self::Action { name, value, state } => {
                hasher.update_str(name);
                hasher.update_f32_canonical(*value);
                state.hash_state(hasher);
            }
        }
    }
}

/// Ordered batch of raw and/or action input events ingested for a single simulation `tick`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TickInputFrame {
    /// Simulation tick index for which these inputs were sampled.
    pub tick: u64,
    /// Ordered sequence of input events within this tick.
    pub events: Vec<InputEvent>,
}

impl TickInputFrame {
    /// Creates an empty [`TickInputFrame`] for `tick`.
    pub fn new(tick: u64) -> Self {
        Self {
            tick,
            events: Vec::new(),
        }
    }

    /// Clears `events` while preserving heap capacity and updates `self.tick = tick`.
    pub fn clear_for_tick(&mut self, tick: u64) {
        self.tick = tick;
        self.events.clear();
    }

    /// Returns `true` if no events are queued for this tick.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Returns the number of queued input events in this frame.
    #[inline]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Appends an [`InputEvent`] in-place after canonicalizing `-0.0` floats to `+0.0`.
    pub fn push(&mut self, mut event: InputEvent) -> &mut Self {
        event.canonicalize();
        self.events.push(event);
        self
    }

    /// Builder helper appending a [`InputEvent::PointerMove`] event.
    pub fn pointer_move(mut self, pos: [f32; 2]) -> Self {
        self.push(InputEvent::PointerMove { pos });
        self
    }

    /// Builder helper appending a [`InputButtonState::Pressed`] [`InputEvent::PointerButton`] event.
    pub fn pointer_down(mut self, button: PointerButton, pos: [f32; 2]) -> Self {
        self.push(InputEvent::PointerButton {
            button,
            state: InputButtonState::Pressed,
            pos,
        });
        self
    }

    /// Builder helper appending a [`InputButtonState::Released`] [`InputEvent::PointerButton`] event.
    pub fn pointer_up(mut self, button: PointerButton, pos: [f32; 2]) -> Self {
        self.push(InputEvent::PointerButton {
            button,
            state: InputButtonState::Released,
            pos,
        });
        self
    }

    /// Builder helper appending a [`InputButtonState::Pressed`] [`InputEvent::Key`] event.
    pub fn key_down(mut self, code: KeyCode) -> Self {
        self.push(InputEvent::Key {
            code,
            state: InputButtonState::Pressed,
        });
        self
    }

    /// Builder helper appending a [`InputButtonState::Released`] [`InputEvent::Key`] event.
    pub fn key_up(mut self, code: KeyCode) -> Self {
        self.push(InputEvent::Key {
            code,
            state: InputButtonState::Released,
        });
        self
    }

    /// Builder helper appending a [`InputButtonState::Repeated`] [`InputEvent::Key`] event.
    pub fn key_repeat(mut self, code: KeyCode) -> Self {
        self.push(InputEvent::Key {
            code,
            state: InputButtonState::Repeated,
        });
        self
    }

    /// Builder helper appending a [`InputButtonState::Pressed`] [`InputEvent::GamepadButton`] event.
    pub fn gamepad_down(mut self, gamepad_id: u8, button: GamepadButton) -> Self {
        self.push(InputEvent::GamepadButton {
            gamepad_id,
            button,
            state: InputButtonState::Pressed,
        });
        self
    }

    /// Builder helper appending a [`InputButtonState::Released`] [`InputEvent::GamepadButton`] event.
    pub fn gamepad_up(mut self, gamepad_id: u8, button: GamepadButton) -> Self {
        self.push(InputEvent::GamepadButton {
            gamepad_id,
            button,
            state: InputButtonState::Released,
        });
        self
    }

    /// Builder helper appending a [`InputButtonState::Repeated`] [`InputEvent::GamepadButton`] event.
    pub fn gamepad_repeat(mut self, gamepad_id: u8, button: GamepadButton) -> Self {
        self.push(InputEvent::GamepadButton {
            gamepad_id,
            button,
            state: InputButtonState::Repeated,
        });
        self
    }

    /// Builder helper appending a named [`InputEvent::Action`] event.
    pub fn action(mut self, name: impl Into<String>, value: f32, state: InputButtonState) -> Self {
        self.push(InputEvent::Action {
            name: name.into(),
            value,
            state,
        });
        self
    }

    /// Normalizes `-0.0` to `+0.0` across all events in-place.
    pub fn canonicalize(&mut self) {
        for event in &mut self.events {
            event.canonicalize();
        }
    }

    /// Feeds canonical deterministic frame state into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_u64(self.tick);
        hasher.update_u64(self.events.len() as u64);
        for event in &self.events {
            event.hash_state(hasher);
        }
    }
}

/// Deterministic `BTreeMap`-backed mapping from physical keys, gamepad buttons, and pointer
/// buttons to logical action names.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputActionMap {
    key_bindings: BTreeMap<KeyCode, String>,
    gamepad_bindings: BTreeMap<GamepadButton, String>,
    pointer_bindings: BTreeMap<PointerButton, String>,
}

impl Default for InputActionMap {
    fn default() -> Self {
        let mut map = Self::new_empty();
        // Directional navigation bindings
        map.bind_key(KeyCode::ArrowUp, ACTION_UI_UP);
        map.bind_key(KeyCode::ArrowDown, ACTION_UI_DOWN);
        map.bind_key(KeyCode::ArrowLeft, ACTION_UI_LEFT);
        map.bind_key(KeyCode::ArrowRight, ACTION_UI_RIGHT);
        map.bind_gamepad(GamepadButton::DPadUp, ACTION_UI_UP);
        map.bind_gamepad(GamepadButton::DPadDown, ACTION_UI_DOWN);
        map.bind_gamepad(GamepadButton::DPadLeft, ACTION_UI_LEFT);
        map.bind_gamepad(GamepadButton::DPadRight, ACTION_UI_RIGHT);

        // Sequential tab/bumper navigation bindings
        map.bind_key(KeyCode::Tab, ACTION_UI_NEXT);
        map.bind_gamepad(GamepadButton::RightBumper, ACTION_UI_NEXT);
        map.bind_gamepad(GamepadButton::LeftBumper, ACTION_UI_PREV);

        // Confirm & cancel bindings
        map.bind_key(KeyCode::Enter, ACTION_UI_CONFIRM);
        map.bind_gamepad(GamepadButton::South, ACTION_UI_CONFIRM);
        map.bind_key(KeyCode::Escape, ACTION_UI_CANCEL);
        map.bind_gamepad(GamepadButton::East, ACTION_UI_CANCEL);

        // Standard pointer button bindings
        map.bind_pointer(PointerButton::Primary, ACTION_POINTER_PRIMARY);
        map.bind_pointer(PointerButton::Secondary, ACTION_POINTER_SECONDARY);
        map.bind_pointer(PointerButton::Middle, ACTION_POINTER_MIDDLE);
        map
    }
}

impl InputActionMap {
    /// Creates an [`InputActionMap`] pre-populated with [`Default`] UI and pointer bindings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`InputActionMap`] with zero bindings.
    pub fn new_empty() -> Self {
        Self {
            key_bindings: BTreeMap::new(),
            gamepad_bindings: BTreeMap::new(),
            pointer_bindings: BTreeMap::new(),
        }
    }

    /// Returns the ordered key-to-action map.
    #[inline]
    pub fn key_bindings(&self) -> &BTreeMap<KeyCode, String> {
        &self.key_bindings
    }

    /// Returns the ordered gamepad-button-to-action map.
    #[inline]
    pub fn gamepad_bindings(&self) -> &BTreeMap<GamepadButton, String> {
        &self.gamepad_bindings
    }

    /// Returns the ordered pointer-button-to-action map.
    #[inline]
    pub fn pointer_bindings(&self) -> &BTreeMap<PointerButton, String> {
        &self.pointer_bindings
    }

    /// Looks up the bound action name for `code`, if any.
    #[inline]
    pub fn key_action(&self, code: KeyCode) -> Option<&str> {
        self.key_bindings.get(&code).map(String::as_str)
    }

    /// Looks up the bound action name for `button`, if any.
    #[inline]
    pub fn gamepad_action(&self, button: GamepadButton) -> Option<&str> {
        self.gamepad_bindings.get(&button).map(String::as_str)
    }

    /// Looks up the bound action name for pointer `button`, if any.
    #[inline]
    pub fn pointer_action(&self, button: PointerButton) -> Option<&str> {
        self.pointer_bindings.get(&button).map(String::as_str)
    }

    /// Binds keyboard `code` to logical `action`, replacing any previous binding for `code`.
    pub fn bind_key(&mut self, code: KeyCode, action: impl Into<String>) {
        self.key_bindings.insert(code, action.into());
    }

    /// Binds gamepad `button` to logical `action`, replacing any previous binding for `button`.
    pub fn bind_gamepad(&mut self, button: GamepadButton, action: impl Into<String>) {
        self.gamepad_bindings.insert(button, action.into());
    }

    /// Binds pointer `button` to logical `action`, replacing any previous binding for `button`.
    pub fn bind_pointer(&mut self, button: PointerButton, action: impl Into<String>) {
        self.pointer_bindings.insert(button, action.into());
    }

    /// Removes and returns any action binding for keyboard `code`.
    pub fn unbind_key(&mut self, code: KeyCode) -> Option<String> {
        self.key_bindings.remove(&code)
    }

    /// Removes and returns any action binding for gamepad `button`.
    pub fn unbind_gamepad(&mut self, button: GamepadButton) -> Option<String> {
        self.gamepad_bindings.remove(&button)
    }

    /// Removes and returns any action binding for pointer `button`.
    pub fn unbind_pointer(&mut self, button: PointerButton) -> Option<String> {
        self.pointer_bindings.remove(&button)
    }

    /// Resolves a borrowed action name slice when `event` has a direct or mapped name without
    /// needing to synthesize a fallback string.
    #[inline]
    pub(crate) fn resolve_mapped_action<'a>(&'a self, event: &'a InputEvent) -> Option<&'a str> {
        match event {
            InputEvent::PointerMove { .. } => Some(ACTION_POINTER_MOVE),
            InputEvent::PointerButton { button, .. } => self.pointer_action(*button),
            InputEvent::Key { code, .. } => self.key_action(*code),
            InputEvent::GamepadButton { button, .. } => self.gamepad_action(*button),
            InputEvent::Action { name, .. } => Some(name.as_str()),
        }
    }

    /// Resolves the canonical action name for keyboard `code` (mapped name or deterministic
    /// `"key:*"` fallback).
    pub fn resolve_key_action(&self, code: KeyCode) -> String {
        match self.key_action(code) {
            Some(mapped) => mapped.to_owned(),
            None => code.fallback_action_name(),
        }
    }

    /// Resolves the canonical action name for gamepad `button` (mapped name or deterministic
    /// `"gamepad:*"` fallback).
    pub fn resolve_gamepad_action(&self, button: GamepadButton) -> String {
        match self.gamepad_action(button) {
            Some(mapped) => mapped.to_owned(),
            None => button.fallback_action_name(),
        }
    }

    /// Resolves the canonical action name for pointer `button` (mapped name or deterministic
    /// `"pointer:*"` fallback).
    pub fn resolve_pointer_action(&self, button: PointerButton) -> String {
        match self.pointer_action(button) {
            Some(mapped) => mapped.to_owned(),
            None => button.fallback_action_name(),
        }
    }

    /// Checks without heap allocation whether keyboard `code` resolves (either via binding or
    /// fallback) to `target_action`.
    #[inline]
    pub(crate) fn key_matches_action(&self, code: KeyCode, target_action: &str) -> bool {
        match self.key_action(code) {
            Some(mapped) => mapped == target_action,
            None => code.matches_fallback_action(target_action),
        }
    }

    /// Checks without heap allocation whether gamepad `button` resolves (either via binding or
    /// fallback) to `target_action`.
    #[inline]
    pub(crate) fn gamepad_matches_action(
        &self,
        button: GamepadButton,
        target_action: &str,
    ) -> bool {
        match self.gamepad_action(button) {
            Some(mapped) => mapped == target_action,
            None => button.matches_fallback_action(target_action),
        }
    }

    /// Checks without heap allocation whether pointer `button` resolves (either via binding or
    /// fallback) to `target_action`.
    #[inline]
    pub(crate) fn pointer_matches_action(
        &self,
        button: PointerButton,
        target_action: &str,
    ) -> bool {
        match self.pointer_action(button) {
            Some(mapped) => mapped == target_action,
            None => button.matches_fallback_action(target_action),
        }
    }

    /// Resolves an [`InputEvent`] to its mapped logical action string or deterministic fallback.
    pub fn resolve_event_action(&self, event: &InputEvent) -> String {
        if let Some(mapped) = self.resolve_mapped_action(event) {
            return mapped.to_owned();
        }
        match event {
            InputEvent::PointerButton { button, .. } => button.fallback_action_name(),
            InputEvent::Key { code, .. } => code.fallback_action_name(),
            InputEvent::GamepadButton { button, .. } => button.fallback_action_name(),
            InputEvent::PointerMove { .. } | InputEvent::Action { .. } => unreachable!(),
        }
    }

    /// Feeds canonical deterministic action-map bindings into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_bytes(b"tethys.sim.input_action_map.v1");

        hasher.update_u64(self.key_bindings.len() as u64);
        for (&code, action) in &self.key_bindings {
            code.hash_state(hasher);
            hasher.update_str(action);
        }

        hasher.update_u64(self.gamepad_bindings.len() as u64);
        for (&button, action) in &self.gamepad_bindings {
            button.hash_state(hasher);
            hasher.update_str(action);
        }

        hasher.update_u64(self.pointer_bindings.len() as u64);
        for (&button, action) in &self.pointer_bindings {
            button.hash_state(hasher);
            hasher.update_str(action);
        }
    }

    /// Computes a standalone 256-bit deterministic [`StateHash`] for this [`InputActionMap`].
    pub fn state_hash(&self) -> StateHash {
        let mut hasher = StateHasher::new();
        self.hash_state(&mut hasher);
        hasher.finish()
    }
}

/// Causal UI routing decision recorded in an [`InputTrace`] (RFC-002 §3.3, RFC-004 §5.2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputTraceOutcome {
    /// The input was intercepted and consumed by `node_id` at effective stacking level `z_index`.
    ConsumedBy {
        /// Unique identifier of the consuming UI node.
        node_id: String,
        /// Effective `z_index` of the consuming UI node.
        z_index: i32,
    },
    /// The input was not consumed by UI and passed through to gameplay systems.
    PassThrough,
}

impl InputTraceOutcome {
    /// Feeds canonical deterministic trace outcome data into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        match self {
            Self::ConsumedBy { node_id, z_index } => {
                hasher.update_u8(1);
                hasher.update_str(node_id);
                hasher.update_i32(*z_index);
            }
            Self::PassThrough => {
                hasher.update_u8(0);
            }
        }
    }
}

impl fmt::Display for InputTraceOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConsumedBy { node_id, z_index } => {
                write!(f, "ConsumedBy: {node_id}, z_index={z_index}")
            }
            Self::PassThrough => f.write_str("PassThrough"),
        }
    }
}

/// Summary of the topmost active UI node geometrically overlapped by a pointer position.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiHitInfo {
    /// Unique identifier of the topmost overlapped UI node.
    pub node_id: String,
    /// Effective `z_index` of the overlapped UI node.
    pub z_index: i32,
}

impl UiHitInfo {
    /// Creates a [`UiHitInfo`] for `node_id` and `z_index`.
    pub fn new(node_id: impl Into<String>, z_index: i32) -> Self {
        Self {
            node_id: node_id.into(),
            z_index,
        }
    }

    /// Feeds canonical hit info fields into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_str(&self.node_id);
        hasher.update_i32(self.z_index);
    }
}

/// RFC-004 §5.2 `ui_taffy` causal stage entry for `argus.trace_input`.
///
/// Serializes to the exact RFC-004 §5.2 JSON wire representation:
/// - Consumed: `{"stage":"ui_taffy","result":"consumed","consumed_by":"PauseModal","z_index":100}`
/// - Pass-through: `{"stage":"ui_taffy","result":"pass_through","top_hit":null}` (or hit object)
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArgusUiStageTrace {
    /// Input was intercepted and consumed by the UI layer.
    Consumed {
        /// Identifier of the consuming UI node.
        consumed_by: String,
        /// Effective `z_index` of the consuming UI node.
        z_index: i32,
    },
    /// Input passed through the UI layer to downstream gameplay stages.
    PassThrough {
        /// Optional topmost UI node geometrically overlapped by a pointer input.
        top_hit: Option<UiHitInfo>,
    },
}

impl ArgusUiStageTrace {
    /// Returns the canonical stage identifier (`"ui_taffy"`).
    #[inline]
    pub const fn stage(&self) -> &'static str {
        ARGUS_UI_TAFFY_STAGE
    }

    /// Returns `"consumed"` or `"pass_through"`.
    #[inline]
    pub const fn result(&self) -> &'static str {
        match self {
            Self::Consumed { .. } => "consumed",
            Self::PassThrough { .. } => "pass_through",
        }
    }

    /// Returns `true` if this stage consumed the input.
    #[inline]
    pub const fn is_consumed(&self) -> bool {
        matches!(self, Self::Consumed { .. })
    }

    /// Serializes this stage entry into its canonical JSON string representation.
    pub fn to_json_string(&self) -> SimResult<String> {
        serde_json::to_string(self).map_err(|err| SimError::InvalidUiJson {
            reason: err.to_string(),
        })
    }
}

impl Serialize for ArgusUiStageTrace {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Consumed {
                consumed_by,
                z_index,
            } => {
                let mut st = serializer.serialize_struct("ArgusUiStageTrace", 4)?;
                st.serialize_field("stage", ARGUS_UI_TAFFY_STAGE)?;
                st.serialize_field("result", "consumed")?;
                st.serialize_field("consumed_by", consumed_by)?;
                st.serialize_field("z_index", z_index)?;
                st.end()
            }
            Self::PassThrough { top_hit } => {
                let mut st = serializer.serialize_struct("ArgusUiStageTrace", 3)?;
                st.serialize_field("stage", ARGUS_UI_TAFFY_STAGE)?;
                st.serialize_field("result", "pass_through")?;
                st.serialize_field("top_hit", top_hit)?;
                st.end()
            }
        }
    }
}

#[derive(Deserialize)]
struct ArgusUiStageTraceWire {
    stage: String,
    result: String,
    #[serde(default)]
    consumed_by: Option<String>,
    #[serde(default)]
    z_index: Option<i32>,
    #[serde(default)]
    top_hit: Option<UiHitInfo>,
}

impl<'de> Deserialize<'de> for ArgusUiStageTrace {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = ArgusUiStageTraceWire::deserialize(deserializer)?;
        if wire.stage != ARGUS_UI_TAFFY_STAGE {
            return Err(serde::de::Error::custom(format!(
                "expected stage '{ARGUS_UI_TAFFY_STAGE}', found '{}'",
                wire.stage
            )));
        }
        match wire.result.as_str() {
            "consumed" => {
                let consumed_by = wire
                    .consumed_by
                    .ok_or_else(|| serde::de::Error::missing_field("consumed_by"))?;
                let z_index = wire
                    .z_index
                    .ok_or_else(|| serde::de::Error::missing_field("z_index"))?;
                Ok(Self::Consumed {
                    consumed_by,
                    z_index,
                })
            }
            "pass_through" => Ok(Self::PassThrough {
                top_hit: wire.top_hit,
            }),
            other => Err(serde::de::Error::unknown_variant(
                other,
                &["consumed", "pass_through"],
            )),
        }
    }
}

/// Per-input causal routing trace produced by [`crate::ui::UiInputRouter`] for Open-Argus.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputTrace {
    /// Simulation tick on which the input was routed.
    pub tick: u64,
    /// Zero-based index of the event inside the tick's [`TickInputFrame`].
    pub input_index: u32,
    /// Classification of the input event.
    pub kind: UiInputKind,
    /// Resolved logical action name for the input event.
    pub action: String,
    /// Canonicalized pointer position (`-0.0 -> +0.0`), if the event carried coordinates.
    pub pointer_pos: Option<[f32; 2]>,
    /// Identifier of the focused UI node after routing this input, if any.
    pub focused_node: Option<String>,
    /// Dense [`UiNodeIndex`] of the consuming UI node (`Some` iff `ConsumedBy`, `None` on `PassThrough`).
    pub node_index: Option<UiNodeIndex>,
    /// Deterministic 64-bit BLAKE3-LE hash of the consuming node's ID (`0` on `PassThrough`).
    pub node_id_hash: u64,
    /// Routing outcome (`ConsumedBy` vs `PassThrough`).
    pub outcome: InputTraceOutcome,
    /// Optional topmost active UI node overlapped at `pointer_pos`.
    pub top_hit: Option<UiHitInfo>,
}

impl InputTrace {
    /// Returns `true` if this input was consumed by the UI layer.
    #[inline]
    pub const fn is_consumed(&self) -> bool {
        matches!(self.outcome, InputTraceOutcome::ConsumedBy { .. })
    }

    /// Formats a compact, deterministic single-line causal summary including [`InputTraceOutcome`].
    pub fn to_summary_string(&self) -> String {
        format!(
            "tick={} idx={} action={} -> {}",
            self.tick, self.input_index, self.action, self.outcome
        )
    }

    /// Projects this trace into an RFC-004 §5.2 [`ArgusUiStageTrace`] stage record.
    pub fn to_argus_stage(&self) -> ArgusUiStageTrace {
        match &self.outcome {
            InputTraceOutcome::ConsumedBy { node_id, z_index } => ArgusUiStageTrace::Consumed {
                consumed_by: node_id.clone(),
                z_index: *z_index,
            },
            InputTraceOutcome::PassThrough => ArgusUiStageTrace::PassThrough {
                top_hit: self.top_hit.clone(),
            },
        }
    }

    /// Feeds canonical deterministic trace fields into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_u64(self.tick);
        hasher.update_u32(self.input_index);
        self.kind.hash_state(hasher);
        hasher.update_str(&self.action);
        match self.pointer_pos {
            None => hasher.update_bool(false),
            Some(pos) => {
                hasher.update_bool(true);
                hasher.update_f32_canonical(pos[0]);
                hasher.update_f32_canonical(pos[1]);
            }
        }
        match &self.focused_node {
            None => hasher.update_bool(false),
            Some(id) => {
                hasher.update_bool(true);
                hasher.update_str(id);
            }
        }
        match self.node_index {
            None => hasher.update_bool(false),
            Some(idx) => {
                hasher.update_bool(true);
                hasher.update_u32(idx.0);
            }
        }
        hasher.update_u64(self.node_id_hash);
        self.outcome.hash_state(hasher);
        match &self.top_hit {
            None => hasher.update_bool(false),
            Some(hit) => {
                hasher.update_bool(true);
                hit.hash_state(hasher);
            }
        }
    }
}

/// High-level semantic UI interaction event emitted by [`crate::ui::UiInputRouter`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiInteractionEvent {
    /// Symmetric press-and-release pointer click completed on the same active interactive node.
    Clicked {
        /// Dense node index of the clicked UI widget.
        node_index: UiNodeIndex,
        /// Identifier of the clicked UI widget.
        node_id: String,
        /// Pointer button that completed the click.
        button: PointerButton,
    },
    /// Keyboard/gamepad/action activation (`ui_confirm`) triggered on the focused or modal node.
    Activated {
        /// Dense node index of the activated UI widget.
        node_index: UiNodeIndex,
        /// Identifier of the activated UI widget.
        node_id: String,
        /// Resolved action name that triggered activation.
        action: String,
    },
    /// Keyboard/gamepad focus moved from `from` to `to`.
    FocusChanged {
        /// Previously focused node index, if any.
        from: Option<UiNodeIndex>,
        /// Newly focused node index, if any.
        to: Option<UiNodeIndex>,
    },
    /// Pointer hover target moved from `from` to `to`.
    HoverChanged {
        /// Previously hovered interactive node index, if any.
        from: Option<UiNodeIndex>,
        /// Newly hovered interactive node index, if any.
        to: Option<UiNodeIndex>,
    },
}

impl UiInteractionEvent {
    /// Feeds canonical deterministic interaction event fields into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        match self {
            Self::Clicked {
                node_index,
                node_id,
                button,
            } => {
                hasher.update_u8(0);
                hasher.update_u32(node_index.0);
                hasher.update_str(node_id);
                button.hash_state(hasher);
            }
            Self::Activated {
                node_index,
                node_id,
                action,
            } => {
                hasher.update_u8(1);
                hasher.update_u32(node_index.0);
                hasher.update_str(node_id);
                hasher.update_str(action);
            }
            Self::FocusChanged { from, to } => {
                hasher.update_u8(2);
                hash_opt_node_index(*from, hasher);
                hash_opt_node_index(*to, hasher);
            }
            Self::HoverChanged { from, to } => {
                hasher.update_u8(3);
                hash_opt_node_index(*from, hasher);
                hash_opt_node_index(*to, hasher);
            }
        }
    }
}

#[inline]
fn hash_opt_node_index(opt: Option<UiNodeIndex>, hasher: &mut StateHasher) {
    match opt {
        None => hasher.update_bool(false),
        Some(idx) => {
            hasher.update_bool(true);
            hasher.update_u32(idx.0);
        }
    }
}

/// Non-consumed input event forwarded through the UI layer to downstream gameplay systems.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GameplayInputEvent {
    /// Original zero-based index of this event within [`TickInputFrame::events`].
    pub input_index: u32,
    /// Resolved logical action name for this event.
    pub action: String,
    /// Canonicalized raw [`InputEvent`].
    pub event: InputEvent,
}

impl GameplayInputEvent {
    /// Feeds canonical deterministic gameplay input event fields into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_u32(self.input_index);
        hasher.update_str(&self.action);
        self.event.hash_state(hasher);
    }
}

/// Filtered per-tick gameplay input frame containing only `PassThrough` events plus deterministic
/// held-input disarm notifications when a UI modal or capture interrupts held gameplay controls.
///
/// Within a single frame, `released_*` disarm notifications apply **after** `events` (for example,
/// when a `PassThrough` press is later disarmed by a Phase 7 modal activation or stolen capture).
/// Downstream gameplay systems needing current held state should treat
/// [`crate::ui::UiInputRouter::held_actions`] as the canonical source of truth.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GameplayInputFrame {
    /// Simulation tick index for this frame.
    pub tick: u64,
    /// Ordered sequence of non-consumed (`PassThrough`) gameplay input events.
    pub events: Vec<GameplayInputEvent>,
    /// `true` when UI modal activation or UI input capture disarmed held gameplay inputs.
    pub capture_interrupted: bool,
    /// Deterministically sorted keyboard keys disarmed by UI capture interruption.
    pub released_keys: Vec<KeyCode>,
    /// Deterministically sorted `(gamepad_id, button)` pairs disarmed by UI capture interruption.
    pub released_gamepad_buttons: Vec<(u8, GamepadButton)>,
    /// Deterministically sorted pointer buttons disarmed by UI capture interruption.
    pub released_pointer_buttons: Vec<PointerButton>,
    /// Deterministically sorted logical action names disarmed by UI capture interruption.
    pub released_actions: Vec<String>,
}

impl GameplayInputFrame {
    /// Creates an empty [`GameplayInputFrame`] for `tick`.
    pub fn new(tick: u64) -> Self {
        Self {
            tick,
            events: Vec::new(),
            capture_interrupted: false,
            released_keys: Vec::new(),
            released_gamepad_buttons: Vec::new(),
            released_pointer_buttons: Vec::new(),
            released_actions: Vec::new(),
        }
    }

    /// Resets this frame in-place for `tick`, reusing all internal `Vec` allocations.
    pub fn clear_for_tick(&mut self, tick: u64) {
        self.tick = tick;
        self.events.clear();
        self.capture_interrupted = false;
        self.released_keys.clear();
        self.released_gamepad_buttons.clear();
        self.released_pointer_buttons.clear();
        self.released_actions.clear();
    }

    /// Copies all fields from `src` while reusing existing `Vec` heap capacities.
    pub fn copy_from(&mut self, src: &Self) {
        self.tick = src.tick;
        self.events.clone_from(&src.events);
        self.capture_interrupted = src.capture_interrupted;
        self.released_keys.clone_from(&src.released_keys);
        self.released_gamepad_buttons
            .clone_from(&src.released_gamepad_buttons);
        self.released_pointer_buttons
            .clone_from(&src.released_pointer_buttons);
        self.released_actions.clone_from(&src.released_actions);
    }

    /// Returns `true` if any pass-through event in this frame resolved to `action`.
    pub fn has_action(&self, action: &str) -> bool {
        self.events.iter().any(|ev| ev.action == action)
    }

    /// Returns `true` if any pass-through event in this frame resolved to `action` with state
    /// [`InputButtonState::Pressed`].
    pub fn has_pressed_action(&self, action: &str) -> bool {
        self.events.iter().any(|ev| {
            ev.action == action && ev.event.button_state() == Some(InputButtonState::Pressed)
        })
    }

    /// Returns `true` if there are neither pass-through events nor capture-interruption releases.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty() && !self.capture_interrupted
    }

    /// Normalizes `-0.0` to `+0.0` across all pass-through events in-place.
    pub fn canonicalize(&mut self) {
        for ev in &mut self.events {
            ev.event.canonicalize();
        }
    }

    /// Validates that all floating-point payloads in `self.events` are finite and normalizes
    /// `-0.0` to `+0.0` in-place.
    pub(crate) fn validate_and_canonicalize(&mut self) -> SimResult<()> {
        for ev in &mut self.events {
            match &mut ev.event {
                InputEvent::PointerMove { pos } | InputEvent::PointerButton { pos, .. } => {
                    if !pos[0].is_finite() || !pos[1].is_finite() {
                        return Err(SimError::Serialization {
                            reason: "resync GameplayInputFrame contains non-finite pointer coordinate",
                        });
                    }
                    pos[0] = canonicalize_zero_f32(pos[0]);
                    pos[1] = canonicalize_zero_f32(pos[1]);
                }
                InputEvent::Action { value, .. } => {
                    if !value.is_finite() {
                        return Err(SimError::Serialization {
                            reason: "resync GameplayInputFrame contains non-finite action value",
                        });
                    }
                    *value = canonicalize_zero_f32(*value);
                }
                InputEvent::Key { .. } | InputEvent::GamepadButton { .. } => {}
            }
        }
        Ok(())
    }

    /// Feeds canonical deterministic gameplay frame state into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_u64(self.tick);
        hasher.update_u64(self.events.len() as u64);
        for ev in &self.events {
            ev.hash_state(hasher);
        }
        hasher.update_bool(self.capture_interrupted);
        hasher.update_u64(self.released_keys.len() as u64);
        for &k in &self.released_keys {
            k.hash_state(hasher);
        }
        hasher.update_u64(self.released_gamepad_buttons.len() as u64);
        for &(gid, btn) in &self.released_gamepad_buttons {
            hasher.update_u8(gid);
            btn.hash_state(hasher);
        }
        hasher.update_u64(self.released_pointer_buttons.len() as u64);
        for &btn in &self.released_pointer_buttons {
            btn.hash_state(hasher);
        }
        hasher.update_u64(self.released_actions.len() as u64);
        for action in &self.released_actions {
            hasher.update_str(action);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::schema::hash_ui_node_id;

    const _: () = {
        const fn assert_send<T: Send>() {}
        assert_send::<PointerButton>();
        assert_send::<KeyCode>();
        assert_send::<GamepadButton>();
        assert_send::<InputButtonState>();
        assert_send::<UiInputKind>();
        assert_send::<InputEvent>();
        assert_send::<TickInputFrame>();
        assert_send::<InputActionMap>();
        assert_send::<InputTraceOutcome>();
        assert_send::<UiHitInfo>();
        assert_send::<ArgusUiStageTrace>();
        assert_send::<InputTrace>();
        assert_send::<UiInteractionEvent>();
        assert_send::<GameplayInputEvent>();
        assert_send::<GameplayInputFrame>();
    };

    #[test]
    fn input_trace_outcome_display_and_argus_stage_json_match_rfc_004() {
        let consumed = InputTraceOutcome::ConsumedBy {
            node_id: "PauseModal".to_owned(),
            z_index: 100,
        };
        assert_eq!(consumed.to_string(), "ConsumedBy: PauseModal, z_index=100");
        assert_eq!(InputTraceOutcome::PassThrough.to_string(), "PassThrough");

        let consumed_trace = InputTrace {
            tick: 412,
            input_index: 0,
            kind: UiInputKind::PointerButton,
            action: ACTION_POINTER_PRIMARY.to_owned(),
            pointer_pos: Some([320.0, 240.0]),
            focused_node: Some("PauseModal".to_owned()),
            node_index: Some(UiNodeIndex(1)),
            node_id_hash: hash_ui_node_id("PauseModal"),
            outcome: consumed,
            top_hit: Some(UiHitInfo::new("PauseModal", 100)),
        };
        assert!(consumed_trace.is_consumed());
        assert!(
            consumed_trace
                .to_summary_string()
                .contains("ConsumedBy: PauseModal, z_index=100")
        );

        let stage_consumed = consumed_trace.to_argus_stage();
        let stage_consumed_json = stage_consumed.to_json_string().unwrap();
        assert_eq!(
            stage_consumed_json,
            r#"{"stage":"ui_taffy","result":"consumed","consumed_by":"PauseModal","z_index":100}"#
        );
        let roundtrip_consumed: ArgusUiStageTrace =
            serde_json::from_str(&stage_consumed_json).unwrap();
        assert_eq!(roundtrip_consumed, stage_consumed);

        let pass_trace = InputTrace {
            tick: 412,
            input_index: 1,
            kind: UiInputKind::Action,
            action: "jump".to_owned(),
            pointer_pos: None,
            focused_node: None,
            node_index: None,
            node_id_hash: 0,
            outcome: InputTraceOutcome::PassThrough,
            top_hit: None,
        };
        assert!(!pass_trace.is_consumed());
        let stage_pass = pass_trace.to_argus_stage();
        let stage_pass_json = stage_pass.to_json_string().unwrap();
        assert_eq!(
            stage_pass_json,
            r#"{"stage":"ui_taffy","result":"pass_through","top_hit":null}"#
        );
        let roundtrip_pass: ArgusUiStageTrace = serde_json::from_str(&stage_pass_json).unwrap();
        assert_eq!(roundtrip_pass, stage_pass);

        let pass_with_hit = ArgusUiStageTrace::PassThrough {
            top_hit: Some(UiHitInfo::new("HudOverlay", 5)),
        };
        let pass_hit_json = pass_with_hit.to_json_string().unwrap();
        assert_eq!(
            pass_hit_json,
            r#"{"stage":"ui_taffy","result":"pass_through","top_hit":{"node_id":"HudOverlay","z_index":5}}"#
        );
        let roundtrip_hit: ArgusUiStageTrace = serde_json::from_str(&pass_hit_json).unwrap();
        assert_eq!(roundtrip_hit, pass_with_hit);
    }

    #[test]
    fn tick_input_frame_builders_canonicalize_negative_zero_and_preserve_order() {
        let frame = TickInputFrame::new(7)
            .pointer_move([-0.0, 12.5])
            .pointer_down(PointerButton::Primary, [-0.0, -0.0])
            .pointer_up(PointerButton::Primary, [10.0, -0.0])
            .key_down(KeyCode::KeyW)
            .key_up(KeyCode::KeyW)
            .gamepad_down(0, GamepadButton::South)
            .gamepad_up(0, GamepadButton::South)
            .action("jump", -0.0, InputButtonState::Pressed);

        assert!(!frame.is_empty());
        assert_eq!(frame.len(), 8);
        assert_eq!(frame.events[0].kind(), UiInputKind::PointerMove);
        assert_eq!(frame.events[1].kind(), UiInputKind::PointerButton);
        assert_eq!(frame.events[3].kind(), UiInputKind::Key);
        assert_eq!(frame.events[5].kind(), UiInputKind::GamepadButton);
        assert_eq!(frame.events[7].kind(), UiInputKind::Action);

        for ev in &frame.events {
            if let Some(pos) = ev.pointer_pos() {
                for coord in pos {
                    if coord == 0.0 {
                        assert_eq!(coord.to_bits(), 0.0_f32.to_bits());
                    }
                }
            }
            if let InputEvent::Action { value, .. } = ev {
                assert_eq!(value.to_bits(), 0.0_f32.to_bits());
            }
        }
    }

    #[test]
    fn input_action_map_defaults_mutations_and_hashing_are_deterministic() {
        let mut map_a = InputActionMap::default();
        let mut map_b = InputActionMap::default();
        assert_eq!(map_a.state_hash(), map_b.state_hash());

        assert_eq!(
            map_a.resolve_event_action(&InputEvent::Key {
                code: KeyCode::ArrowUp,
                state: InputButtonState::Pressed,
            }),
            ACTION_UI_UP
        );
        assert_eq!(
            map_a.resolve_event_action(&InputEvent::GamepadButton {
                gamepad_id: 0,
                button: GamepadButton::South,
                state: InputButtonState::Pressed,
            }),
            ACTION_UI_CONFIRM
        );
        assert_eq!(
            map_a.resolve_event_action(&InputEvent::PointerButton {
                button: PointerButton::Primary,
                state: InputButtonState::Pressed,
                pos: [0.0, 0.0],
            }),
            ACTION_POINTER_PRIMARY
        );

        // Bindings inserted in different chronological orders hash identically because of BTreeMap.
        map_a.bind_key(KeyCode::Space, "jump");
        map_a.bind_key(KeyCode::KeyW, "move_forward");
        map_b.bind_key(KeyCode::KeyW, "move_forward");
        map_b.bind_key(KeyCode::Space, "jump");
        assert_eq!(map_a.state_hash(), map_b.state_hash());

        assert_eq!(map_a.unbind_key(KeyCode::Space).as_deref(), Some("jump"));
        assert_ne!(map_a.state_hash(), map_b.state_hash());
        assert_eq!(
            map_a.resolve_event_action(&InputEvent::Key {
                code: KeyCode::Space,
                state: InputButtonState::Pressed,
            }),
            "key:space"
        );

        // Zero-alloc action matching parity for bound keys, unbound static fallbacks, and numeric fallbacks.
        assert!(map_a.key_matches_action(KeyCode::KeyW, "move_forward"));
        assert!(!map_a.key_matches_action(KeyCode::KeyW, "key:w"));
        assert!(map_a.key_matches_action(KeyCode::Space, "key:space"));
        assert!(map_a.key_matches_action(KeyCode::Scancode(0), "key:scancode_0"));
        assert!(map_a.key_matches_action(KeyCode::Scancode(42), "key:scancode_42"));
        assert!(!map_a.key_matches_action(KeyCode::Scancode(42), "key:scancode_042"));
        assert!(!map_a.key_matches_action(KeyCode::Scancode(42), "key:scancode_+42"));
        assert!(map_a.gamepad_matches_action(GamepadButton::North, "gamepad:north"));
        assert!(map_a.gamepad_matches_action(GamepadButton::South, ACTION_UI_CONFIRM));
        assert!(map_a.pointer_matches_action(PointerButton::Primary, ACTION_POINTER_PRIMARY));
        assert!(map_a.pointer_matches_action(PointerButton::Aux(0), "pointer:aux_0"));
        assert!(map_a.pointer_matches_action(PointerButton::Aux(4), "pointer:aux_4"));
        assert!(!map_a.pointer_matches_action(PointerButton::Aux(4), "pointer:aux_04"));
        assert!(!map_a.pointer_matches_action(PointerButton::Aux(4), "pointer:aux_+4"));
    }
}
