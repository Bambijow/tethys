//! Deterministic post-UI per-tick gameplay input edge state ([`ScriptInputState`]).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tethys_core::math::canonicalize_zero_f32;
use tethys_core::{StateHash, StateHasher};

use crate::error::{SimError, SimResult};
use crate::ui::input::{GameplayInputFrame, InputButtonState, InputEvent};
use crate::ui::router::UiInputRouter;

/// Deterministic post-UI per-tick gameplay input state backing `tethys.input` inside scripting
/// runtimes and owned directly by [`SimWorld`](crate::SimWorld).
///
/// Tracks the previous tick's post-UI pressed action set, the current tick's post-UI pressed
/// action set, canonicalized (`-0.0 -> +0.0`) analog values, and UI-capture disarmed actions so:
/// 1. When a modal (such as `PauseModal`) captures focus while an action is held,
///    `just_released(action)` is `true` and `is_pressed(action)` becomes `false` on that tick.
/// 2. When the modal closes while the physical button remains held, `is_pressed(action)` stays
///    `false` and `just_pressed(action)` never spuriously fires (even if key/button `Repeated`
///    events arrive) until an explicit `Released` and subsequent `Pressed` transition occurs.
/// 3. Idle ticks and steady-hold ticks with empty [`GameplayInputFrame`]s perform zero heap
///    allocations.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScriptInputState {
    prev_post_ui_pressed: BTreeSet<String>,
    curr_post_ui_pressed: BTreeSet<String>,
    curr_values: BTreeMap<String, f32>,
    disarmed_actions: BTreeSet<String>,
    last_gameplay_frame: GameplayInputFrame,
}

fn curr_values_eq_bitwise(a: &BTreeMap<String, f32>, b: &BTreeMap<String, f32>) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|((ka, va), (kb, vb))| ka == kb && va.to_bits() == vb.to_bits())
}

impl ScriptInputState {
    /// Creates an empty [`ScriptInputState`] with no pressed or disarmed actions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Deterministically constructs an edge-synthesized [`ScriptInputState`] directly from
    /// `(prev_post_ui_pressed, curr_post_ui_pressed, curr_values)`.
    pub fn from_post_ui_sets(
        prev_post_ui_pressed: BTreeSet<String>,
        curr_post_ui_pressed: BTreeSet<String>,
        curr_values: BTreeMap<String, f32>,
    ) -> Self {
        let mut clean_values = BTreeMap::new();
        for act in &curr_post_ui_pressed {
            let v = curr_values
                .get(act)
                .copied()
                .map_or(1.0, canonicalize_zero_f32);
            clean_values.insert(act.clone(), v);
        }
        Self {
            prev_post_ui_pressed,
            curr_post_ui_pressed,
            curr_values: clean_values,
            disarmed_actions: BTreeSet::new(),
            last_gameplay_frame: GameplayInputFrame::default(),
        }
    }

    /// Clears all pressed, previous-tick, analog-value, and disarmed action sets.
    pub fn reset(&mut self) {
        self.prev_post_ui_pressed.clear();
        self.curr_post_ui_pressed.clear();
        self.curr_values.clear();
        self.disarmed_actions.clear();
        self.last_gameplay_frame.clear_for_tick(0);
    }

    /// Copies all fields from `src` in-place while avoiding heap allocations when sets/maps
    /// already match or are empty.
    pub fn copy_from(&mut self, src: &Self) {
        if self.prev_post_ui_pressed != src.prev_post_ui_pressed {
            self.prev_post_ui_pressed
                .clone_from(&src.prev_post_ui_pressed);
        }
        if self.curr_post_ui_pressed != src.curr_post_ui_pressed {
            self.curr_post_ui_pressed
                .clone_from(&src.curr_post_ui_pressed);
        }
        if !curr_values_eq_bitwise(&self.curr_values, &src.curr_values) {
            self.curr_values.clone_from(&src.curr_values);
        }
        if self.disarmed_actions != src.disarmed_actions {
            self.disarmed_actions.clone_from(&src.disarmed_actions);
        }
        self.last_gameplay_frame.copy_from(&src.last_gameplay_frame);
    }

    /// Validates deserialized wire state and canonicalizes `-0.0` floats to `+0.0`.
    pub(crate) fn validate_and_canonicalize(&mut self) -> SimResult<()> {
        for v in self.curr_values.values_mut() {
            if !v.is_finite() {
                return Err(SimError::Serialization {
                    reason: "resync ScriptInputState contains non-finite action value",
                });
            }
            *v = canonicalize_zero_f32(*v);
        }
        self.last_gameplay_frame.validate_and_canonicalize()?;
        Ok(())
    }

    /// Advances input edge state by one simulation tick from the post-Phase-1 [`UiInputRouter`].
    ///
    /// Performs zero heap allocations when no actions are active or when held actions continue
    /// unchanged without new pass-through events or UI capture interruptions.
    pub fn sync_from_router(&mut self, router: &UiInputRouter) {
        let held = router.held_actions();
        let frame = router.last_gameplay_inputs();

        // Fast path 1: completely idle tick -> zero allocations.
        if self.prev_post_ui_pressed.is_empty()
            && self.curr_post_ui_pressed.is_empty()
            && self.curr_values.is_empty()
            && self.disarmed_actions.is_empty()
            && held.is_empty()
            && frame.is_empty()
        {
            self.last_gameplay_frame.tick = frame.tick;
            return;
        }

        // Fast path 2: steady hold with no pass-through events or disarm transitions -> zero allocations.
        if frame.is_empty() && self.prev_post_ui_pressed == self.curr_post_ui_pressed {
            let effective_held_matches = held
                .iter()
                .filter(|a| !self.disarmed_actions.contains(*a))
                .eq(self.curr_post_ui_pressed.iter());
            if effective_held_matches {
                self.last_gameplay_frame.clear_for_tick(frame.tick);
                return;
            }
        }

        core::mem::swap(
            &mut self.prev_post_ui_pressed,
            &mut self.curr_post_ui_pressed,
        );
        self.curr_post_ui_pressed.clear();
        self.last_gameplay_frame.copy_from(frame);

        for gev in &frame.events {
            let action = &gev.action;
            match &gev.event {
                InputEvent::Action { value, state, .. } => {
                    let v = canonicalize_zero_f32(*value);
                    match state {
                        InputButtonState::Pressed => {
                            self.disarmed_actions.remove(action);
                            self.curr_values.insert(action.clone(), v);
                        }
                        InputButtonState::Repeated => {
                            if !self.disarmed_actions.contains(action) {
                                self.curr_values.insert(action.clone(), v);
                            }
                        }
                        InputButtonState::Released => {
                            self.disarmed_actions.remove(action);
                            self.curr_values.remove(action);
                        }
                    }
                }
                InputEvent::Key { state, .. }
                | InputEvent::GamepadButton { state, .. }
                | InputEvent::PointerButton { state, .. } => match state {
                    InputButtonState::Pressed => {
                        self.disarmed_actions.remove(action);
                        self.curr_values.insert(action.clone(), 1.0);
                    }
                    InputButtonState::Repeated => {
                        if !self.disarmed_actions.contains(action) {
                            self.curr_values.entry(action.clone()).or_insert(1.0);
                        }
                    }
                    InputButtonState::Released => {
                        self.disarmed_actions.remove(action);
                        self.curr_values.remove(action);
                    }
                },
                InputEvent::PointerMove { .. } => {}
            }
        }

        // Per `GameplayInputFrame` contract, UI disarm `released_actions` apply strictly after `events`.
        for disarmed in &frame.released_actions {
            self.disarmed_actions.insert(disarmed.clone());
            self.curr_values.remove(disarmed);
        }

        for act in held {
            if !self.disarmed_actions.contains(act) {
                self.curr_post_ui_pressed.insert(act.clone());
                self.curr_values.entry(act.clone()).or_insert(1.0);
            }
        }

        self.curr_values
            .retain(|act, _| self.curr_post_ui_pressed.contains(act));
    }

    /// Returns `true` if `action` is currently pressed after UI focus/modal filtering.
    #[inline]
    pub fn is_pressed(&self, action: &str) -> bool {
        self.curr_post_ui_pressed.contains(action)
    }

    /// Returns `true` if `action` transitioned from unpressed to pressed on the current tick
    /// after UI focus/modal filtering.
    #[inline]
    pub fn just_pressed(&self, action: &str) -> bool {
        !self.prev_post_ui_pressed.contains(action) && self.curr_post_ui_pressed.contains(action)
    }

    /// Returns `true` if `action` transitioned from pressed to unpressed on the current tick
    /// (either via physical release or UI modal/capture disarm).
    #[inline]
    pub fn just_released(&self, action: &str) -> bool {
        self.prev_post_ui_pressed.contains(action) && !self.curr_post_ui_pressed.contains(action)
    }

    /// Returns the canonicalized (`-0.0 -> +0.0`) analog scalar value for `action` (`0.0` when
    /// unpressed or disarmed; `1.0` for digital presses).
    #[inline]
    pub fn value(&self, action: &str) -> f32 {
        if self.curr_post_ui_pressed.contains(action) {
            canonicalize_zero_f32(self.curr_values.get(action).copied().unwrap_or(1.0))
        } else {
            0.0
        }
    }

    /// Returns the previous tick's post-UI pressed action set.
    #[inline]
    pub fn prev_post_ui_pressed(&self) -> &BTreeSet<String> {
        &self.prev_post_ui_pressed
    }

    /// Returns the current tick's post-UI pressed action set.
    #[inline]
    pub fn curr_post_ui_pressed(&self) -> &BTreeSet<String> {
        &self.curr_post_ui_pressed
    }

    /// Returns the current tick's canonicalized action value map.
    #[inline]
    pub fn curr_values(&self) -> &BTreeMap<String, f32> {
        &self.curr_values
    }

    /// Returns the set of actions currently disarmed by UI modal/capture interruption.
    #[inline]
    pub fn disarmed_actions(&self) -> &BTreeSet<String> {
        &self.disarmed_actions
    }

    /// Returns the most recently synchronized post-UI [`GameplayInputFrame`].
    #[inline]
    pub fn last_gameplay_frame(&self) -> &GameplayInputFrame {
        &self.last_gameplay_frame
    }

    /// Feeds canonical deterministic input-bridge state into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_u64(self.prev_post_ui_pressed.len() as u64);
        for a in &self.prev_post_ui_pressed {
            hasher.update_str(a);
        }
        hasher.update_u64(self.curr_post_ui_pressed.len() as u64);
        for a in &self.curr_post_ui_pressed {
            hasher.update_str(a);
        }
        hasher.update_u64(self.curr_values.len() as u64);
        for (k, &v) in &self.curr_values {
            hasher.update_str(k);
            hasher.update_f32_canonical(v);
        }
        hasher.update_u64(self.disarmed_actions.len() as u64);
        for a in &self.disarmed_actions {
            hasher.update_str(a);
        }
        self.last_gameplay_frame.hash_state(hasher);
    }

    /// Computes a standalone 32-byte BLAKE3 [`StateHash`] over this [`ScriptInputState`].
    pub fn state_hash(&self) -> StateHash {
        let mut hasher = StateHasher::new();
        hasher.update_bytes(b"tethys.script.input_state.v1");
        self.hash_state(&mut hasher);
        hasher.finish()
    }
}
