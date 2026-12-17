//! Compact, deterministic `.tethys-replay` (`THRP` v1) sparse input-timeline binary codec.
//!
//! Serializes only non-empty [`TickInputFrame`]s in strictly ascending tick order (`frame.tick <
//! tick_count`), canonicalizes `-0.0 -> +0.0` on all pointer coordinates and action values, rejects
//! `NaN` / `+-Inf` with [`ArgusError::NonFiniteInput`], and enforces strict pre-allocation payload
//! bounds to prevent out-of-memory attacks on malformed files.

use serde::{Deserialize, Serialize};
use tethys_core::StateHash;
use tethys_core::math::canonicalize_zero_f32;
use tethys_sim::{
    GamepadButton, InputButtonState, InputEvent, KeyCode, PointerButton, TickInputFrame,
};

use crate::error::{ArgusError, ArgusResult, validate_and_canonicalize_input_frame};

/// 4-byte ASCII magic header identifying a Tethys `.tethys-replay` file (`"THRP"`).
pub const REPLAY_MAGIC: [u8; 4] = *b"THRP";

/// Current `.tethys-replay` binary wire format version (`1`).
pub const REPLAY_VERSION: u16 = 1;

/// Maximum permitted `.tethys-replay` payload size (`64 MiB`) to prevent OOM on untrusted inputs.
pub const MAX_REPLAY_BYTES: usize = 64 * 1024 * 1024;

/// Maximum permitted UTF-8 byte length for header strings (`base_rev`, `scene`, action names).
const MAX_STRING_BYTES: usize = 4_096;

/// Maximum permitted sparse non-empty frames in a single replay file.
const MAX_SPARSE_FRAMES: usize = 1_000_000;

/// Maximum permitted input events in a single [`TickInputFrame`].
const MAX_EVENTS_PER_FRAME: usize = 16_384;

/// Minimum encoded wire byte size of a non-empty frame (`8` tick + `4` event_count + `>= 3` event).
const MIN_WIRE_FRAME_BYTES: usize = 15;

/// Minimum encoded wire byte size of a single [`InputEvent`] (`tag` + minimal payload).
const MIN_WIRE_EVENT_BYTES: usize = 3;

const FLAG_HAS_FINAL_STATE_HASH: u16 = 1 << 0;

mod serde_opt_state_hash {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use tethys_core::StateHash;

    pub(super) fn serialize<S: Serializer>(
        opt: &Option<StateHash>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        opt.map(|h| *h.as_bytes()).serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<StateHash>, D::Error> {
        let opt = Option::<[u8; 32]>::deserialize(deserializer)?;
        Ok(opt.map(StateHash::from_bytes))
    }
}

/// Sparse, deterministic input-replay artifact (`.tethys-replay`, magic `"THRP"` v1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayFile {
    /// Wire format version (must equal [`REPLAY_VERSION`] = `1`).
    pub version: u16,
    /// Workspace BLAKE3 revision identifier (`ProjectWorkspace::revision_hash()`).
    pub base_rev: String,
    /// Canonical workspace-relative scene path (e.g. `"scenes/level_01"`).
    pub scene: String,
    /// Deterministic 64-bit simulation RNG seed.
    pub seed: u64,
    /// Total number of simulated fixed ticks (`0..tick_count`).
    pub tick_count: u64,
    /// Optional 32-byte BLAKE3 [`tethys_sim::SimWorld::state_hash`] recorded at `tick_count`.
    #[serde(with = "serde_opt_state_hash")]
    pub final_state_hash: Option<StateHash>,
    /// Sparse, strictly ascending non-empty [`TickInputFrame`]s (`frame.tick < tick_count`).
    pub frames: Vec<TickInputFrame>,
}

impl ReplayFile {
    /// Constructs, canonicalizes (`-0.0 -> +0.0`), sparsifies (dropping empty frames), and
    /// validates a new [`ReplayFile`] at [`REPLAY_VERSION`].
    pub fn new(
        base_rev: impl Into<String>,
        scene: impl Into<String>,
        seed: u64,
        tick_count: u64,
        final_state_hash: Option<StateHash>,
        frames: Vec<TickInputFrame>,
    ) -> ArgusResult<Self> {
        let mut sparse = Vec::with_capacity(frames.len());
        let mut prev_tick: Option<u64> = None;

        for mut frame in frames {
            validate_and_canonicalize_input_frame(&mut frame)?;
            if frame.tick >= tick_count {
                return Err(ArgusError::InvalidReplay {
                    reason: format!(
                        "input frame tick {} must be strictly less than tick_count ({tick_count})",
                        frame.tick
                    ),
                });
            }
            if let Some(prev) = prev_tick
                && frame.tick <= prev
            {
                return Err(ArgusError::InvalidReplay {
                    reason: format!(
                        "replay input frames must have strictly ascending unique ticks (saw {} after {prev})",
                        frame.tick
                    ),
                });
            }
            prev_tick = Some(frame.tick);
            if !frame.is_empty() {
                sparse.push(frame);
            }
        }

        Ok(Self {
            version: REPLAY_VERSION,
            base_rev: base_rev.into(),
            scene: scene.into(),
            seed,
            tick_count,
            final_state_hash,
            frames: sparse,
        })
    }

    /// Validates all replay invariants and encodes `self` into deterministic `THRP` v1 bytes.
    ///
    /// - Rejects wrong `version`, oversized strings/counts, unsorted/duplicate frame ticks, or
    ///   `frame.tick >= tick_count` with [`ArgusError::InvalidReplay`].
    /// - Rejects `NaN` / `+-Inf` in any pointer position or action value with
    ///   [`ArgusError::NonFiniteInput`].
    /// - Normalizes `-0.0 -> +0.0` on all encoded floats and omits empty [`TickInputFrame`]s so
    ///   minutes of sparse gameplay serialize into a few kilobytes.
    pub fn to_bytes(&self) -> ArgusResult<Vec<u8>> {
        if self.version != REPLAY_VERSION {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "unsupported replay version {} (expected {REPLAY_VERSION})",
                    self.version
                ),
            });
        }
        if self.base_rev.len() > MAX_STRING_BYTES {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "base_rev byte length {} exceeds maximum {MAX_STRING_BYTES}",
                    self.base_rev.len()
                ),
            });
        }
        if self.scene.len() > MAX_STRING_BYTES {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "scene byte length {} exceeds maximum {MAX_STRING_BYTES}",
                    self.scene.len()
                ),
            });
        }

        // Pre-validate every frame (including empty ones!) for finiteness, strict ordering, and
        // `frame.tick < self.tick_count`, collecting only non-empty canonicalized frames.
        let mut non_empty: Vec<TickInputFrame> = Vec::new();
        let mut prev_tick: Option<u64> = None;

        for raw_frame in &self.frames {
            let mut frame = raw_frame.clone();
            validate_and_canonicalize_input_frame(&mut frame)?;
            if frame.tick >= self.tick_count {
                return Err(ArgusError::InvalidReplay {
                    reason: format!(
                        "input frame tick {} must be < tick_count ({})",
                        frame.tick, self.tick_count
                    ),
                });
            }
            if let Some(prev) = prev_tick
                && frame.tick <= prev
            {
                return Err(ArgusError::InvalidReplay {
                    reason: format!(
                        "replay input frames must have strictly ascending unique ticks (saw {} after {prev})",
                        frame.tick
                    ),
                });
            }
            prev_tick = Some(frame.tick);
            if !frame.is_empty() {
                if frame.events.len() > MAX_EVENTS_PER_FRAME {
                    return Err(ArgusError::InvalidReplay {
                        reason: format!(
                            "frame at tick {} has {} events (max {MAX_EVENTS_PER_FRAME})",
                            frame.tick,
                            frame.events.len()
                        ),
                    });
                }
                non_empty.push(frame);
            }
        }

        if non_empty.len() > MAX_SPARSE_FRAMES {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "sparse frame count {} exceeds maximum {MAX_SPARSE_FRAMES}",
                    non_empty.len()
                ),
            });
        }

        let mut buf = Vec::with_capacity(128 + non_empty.len() * 24);
        buf.extend_from_slice(&REPLAY_MAGIC);
        buf.extend_from_slice(&self.version.to_le_bytes());

        let flags: u16 = if self.final_state_hash.is_some() {
            FLAG_HAS_FINAL_STATE_HASH
        } else {
            0
        };
        buf.extend_from_slice(&flags.to_le_bytes());

        write_lp_str(&mut buf, &self.base_rev)?;
        write_lp_str(&mut buf, &self.scene)?;
        buf.extend_from_slice(&self.seed.to_le_bytes());
        buf.extend_from_slice(&self.tick_count.to_le_bytes());

        if let Some(hash) = &self.final_state_hash {
            buf.extend_from_slice(hash.as_bytes());
        }

        let frame_count_u32 =
            u32::try_from(non_empty.len()).map_err(|_| ArgusError::InvalidReplay {
                reason: "sparse frame count overflowed u32".to_owned(),
            })?;
        buf.extend_from_slice(&frame_count_u32.to_le_bytes());

        for frame in &non_empty {
            buf.extend_from_slice(&frame.tick.to_le_bytes());
            let ev_count_u32 =
                u32::try_from(frame.events.len()).map_err(|_| ArgusError::InvalidReplay {
                    reason: "frame event count overflowed u32".to_owned(),
                })?;
            buf.extend_from_slice(&ev_count_u32.to_le_bytes());
            for ev in &frame.events {
                encode_input_event(&mut buf, ev)?;
            }
        }

        if buf.len() > MAX_REPLAY_BYTES {
            return Err(ArgusError::BudgetExceeded {
                reason: format!(
                    "encoded replay size ({} bytes) exceeds MAX_REPLAY_BYTES ({MAX_REPLAY_BYTES})",
                    buf.len()
                ),
            });
        }

        Ok(buf)
    }

    /// Decodes, validates, and canonicalizes (`-0.0 -> +0.0`) a [`ReplayFile`] from `THRP` v1
    /// binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> ArgusResult<Self> {
        if bytes.len() > MAX_REPLAY_BYTES {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "replay payload length ({} bytes) exceeds MAX_REPLAY_BYTES ({MAX_REPLAY_BYTES})",
                    bytes.len()
                ),
            });
        }

        let mut reader = WireReader::new(bytes);
        let magic = reader.read_array::<4>()?;
        if magic != REPLAY_MAGIC {
            return Err(ArgusError::InvalidReplay {
                reason: format!("invalid replay magic {:?} (expected b\"THRP\")", magic),
            });
        }

        let version = reader.read_u16()?;
        if version != REPLAY_VERSION {
            return Err(ArgusError::InvalidReplay {
                reason: format!("unsupported replay version {version} (expected {REPLAY_VERSION})"),
            });
        }

        let flags = reader.read_u16()?;
        if (flags & !FLAG_HAS_FINAL_STATE_HASH) != 0 {
            return Err(ArgusError::InvalidReplay {
                reason: format!("unknown replay header flags 0x{flags:04x}"),
            });
        }

        let base_rev = reader.read_lp_str("base_rev")?;
        let scene = reader.read_lp_str("scene")?;
        let seed = reader.read_u64()?;
        let tick_count = reader.read_u64()?;

        let final_state_hash = if (flags & FLAG_HAS_FINAL_STATE_HASH) != 0 {
            Some(StateHash::from_bytes(reader.read_array::<32>()?))
        } else {
            None
        };

        let frame_count = reader.read_u32()? as usize;
        if frame_count > MAX_SPARSE_FRAMES {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "replay frame_count {frame_count} exceeds MAX_SPARSE_FRAMES ({MAX_SPARSE_FRAMES})"
                ),
            });
        }
        let min_bytes_needed = frame_count
            .checked_mul(MIN_WIRE_FRAME_BYTES)
            .ok_or_else(|| ArgusError::InvalidReplay {
                reason: "replay frame_count byte bound overflow".to_owned(),
            })?;
        if reader.remaining() < min_bytes_needed {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "truncated replay payload: {frame_count} frames require at least {min_bytes_needed} bytes, only {} remaining",
                    reader.remaining()
                ),
            });
        }

        let mut frames = Vec::with_capacity(frame_count);
        let mut prev_tick: Option<u64> = None;

        for _ in 0..frame_count {
            let tick = reader.read_u64()?;
            if tick >= tick_count {
                return Err(ArgusError::InvalidReplay {
                    reason: format!(
                        "replay frame tick {tick} must be strictly less than tick_count ({tick_count})"
                    ),
                });
            }
            if let Some(prev) = prev_tick
                && tick <= prev
            {
                return Err(ArgusError::InvalidReplay {
                    reason: format!(
                        "replay frame ticks must be strictly ascending without duplicates (saw {tick} after {prev})"
                    ),
                });
            }
            prev_tick = Some(tick);

            let ev_count = reader.read_u32()? as usize;
            if ev_count == 0 {
                return Err(ArgusError::InvalidReplay {
                    reason: format!(
                        "sparse replay format forbids empty TickInputFrame at tick {tick}"
                    ),
                });
            }
            if ev_count > MAX_EVENTS_PER_FRAME {
                return Err(ArgusError::InvalidReplay {
                    reason: format!(
                        "frame at tick {tick} event_count {ev_count} exceeds MAX_EVENTS_PER_FRAME ({MAX_EVENTS_PER_FRAME})"
                    ),
                });
            }
            let min_ev_bytes = ev_count.checked_mul(MIN_WIRE_EVENT_BYTES).ok_or_else(|| {
                ArgusError::InvalidReplay {
                    reason: "frame event_count byte bound overflow".to_owned(),
                }
            })?;
            if reader.remaining() < min_ev_bytes {
                return Err(ArgusError::InvalidReplay {
                    reason: format!(
                        "truncated frame at tick {tick}: {ev_count} events require at least {min_ev_bytes} bytes, only {} remaining",
                        reader.remaining()
                    ),
                });
            }

            let mut events = Vec::with_capacity(ev_count);
            for ev_idx in 0..ev_count {
                events.push(decode_input_event(&mut reader, tick, ev_idx)?);
            }
            frames.push(TickInputFrame { tick, events });
        }

        if reader.remaining() != 0 {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "trailing {} unread byte(s) after replay payload",
                    reader.remaining()
                ),
            });
        }

        Ok(Self {
            version,
            base_rev,
            scene,
            seed,
            tick_count,
            final_state_hash,
            frames,
        })
    }
}

fn write_lp_str(buf: &mut Vec<u8>, s: &str) -> ArgusResult<()> {
    if s.len() > MAX_STRING_BYTES {
        return Err(ArgusError::InvalidReplay {
            reason: format!(
                "string length {} exceeds MAX_STRING_BYTES ({MAX_STRING_BYTES})",
                s.len()
            ),
        });
    }
    let len_u32 = u32::try_from(s.len()).map_err(|_| ArgusError::InvalidReplay {
        reason: "string length overflowed u32".to_owned(),
    })?;
    buf.extend_from_slice(&len_u32.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn encode_input_event(buf: &mut Vec<u8>, event: &InputEvent) -> ArgusResult<()> {
    match event {
        InputEvent::PointerMove { pos } => {
            buf.push(0);
            buf.extend_from_slice(&canonicalize_zero_f32(pos[0]).to_le_bytes());
            buf.extend_from_slice(&canonicalize_zero_f32(pos[1]).to_le_bytes());
        }
        InputEvent::PointerButton { button, state, pos } => {
            buf.push(1);
            encode_pointer_button(buf, *button);
            buf.push(encode_button_state(*state));
            buf.extend_from_slice(&canonicalize_zero_f32(pos[0]).to_le_bytes());
            buf.extend_from_slice(&canonicalize_zero_f32(pos[1]).to_le_bytes());
        }
        InputEvent::Key { code, state } => {
            buf.push(2);
            encode_key_code(buf, *code);
            buf.push(encode_button_state(*state));
        }
        InputEvent::GamepadButton {
            gamepad_id,
            button,
            state,
        } => {
            buf.push(3);
            buf.push(*gamepad_id);
            buf.push(encode_gamepad_button(*button));
            buf.push(encode_button_state(*state));
        }
        InputEvent::Action { name, value, state } => {
            buf.push(4);
            write_lp_str(buf, name)?;
            buf.extend_from_slice(&canonicalize_zero_f32(*value).to_le_bytes());
            buf.push(encode_button_state(*state));
        }
    }
    Ok(())
}

fn decode_input_event(
    reader: &mut WireReader<'_>,
    tick: u64,
    ev_idx: usize,
) -> ArgusResult<InputEvent> {
    let tag = reader.read_u8()?;
    match tag {
        0 => {
            let x = reader.read_finite_f32(tick, ev_idx, "PointerMove.pos[0]")?;
            let y = reader.read_finite_f32(tick, ev_idx, "PointerMove.pos[1]")?;
            Ok(InputEvent::PointerMove { pos: [x, y] })
        }
        1 => {
            let button = decode_pointer_button(reader)?;
            let state = decode_button_state(reader.read_u8()?)?;
            let x = reader.read_finite_f32(tick, ev_idx, "PointerButton.pos[0]")?;
            let y = reader.read_finite_f32(tick, ev_idx, "PointerButton.pos[1]")?;
            Ok(InputEvent::PointerButton {
                button,
                state,
                pos: [x, y],
            })
        }
        2 => {
            let code = decode_key_code(reader)?;
            let state = decode_button_state(reader.read_u8()?)?;
            Ok(InputEvent::Key { code, state })
        }
        3 => {
            let gamepad_id = reader.read_u8()?;
            let button = decode_gamepad_button(reader.read_u8()?)?;
            let state = decode_button_state(reader.read_u8()?)?;
            Ok(InputEvent::GamepadButton {
                gamepad_id,
                button,
                state,
            })
        }
        4 => {
            let name = reader.read_lp_str("Action.name")?;
            if name.is_empty() {
                return Err(ArgusError::InvalidReplay {
                    reason: format!("Action.name at tick {tick} event[{ev_idx}] must not be empty"),
                });
            }
            let value = reader.read_finite_f32(tick, ev_idx, "Action.value")?;
            let state = decode_button_state(reader.read_u8()?)?;
            Ok(InputEvent::Action { name, value, state })
        }
        other => Err(ArgusError::InvalidReplay {
            reason: format!("unknown InputEvent discriminant {other} at tick {tick}"),
        }),
    }
}

#[inline]
const fn encode_button_state(state: InputButtonState) -> u8 {
    match state {
        InputButtonState::Pressed => 0,
        InputButtonState::Released => 1,
        InputButtonState::Repeated => 2,
    }
}

#[inline]
fn decode_button_state(raw: u8) -> ArgusResult<InputButtonState> {
    match raw {
        0 => Ok(InputButtonState::Pressed),
        1 => Ok(InputButtonState::Released),
        2 => Ok(InputButtonState::Repeated),
        other => Err(ArgusError::InvalidReplay {
            reason: format!("unknown InputButtonState discriminant {other}"),
        }),
    }
}

#[inline]
fn encode_pointer_button(buf: &mut Vec<u8>, button: PointerButton) {
    match button {
        PointerButton::Primary => buf.push(0),
        PointerButton::Secondary => buf.push(1),
        PointerButton::Middle => buf.push(2),
        PointerButton::Aux(n) => {
            buf.push(3);
            buf.push(n);
        }
    }
}

#[inline]
fn decode_pointer_button(reader: &mut WireReader<'_>) -> ArgusResult<PointerButton> {
    match reader.read_u8()? {
        0 => Ok(PointerButton::Primary),
        1 => Ok(PointerButton::Secondary),
        2 => Ok(PointerButton::Middle),
        3 => Ok(PointerButton::Aux(reader.read_u8()?)),
        other => Err(ArgusError::InvalidReplay {
            reason: format!("unknown PointerButton discriminant {other}"),
        }),
    }
}

#[inline]
const fn encode_gamepad_button(button: GamepadButton) -> u8 {
    match button {
        GamepadButton::South => 0,
        GamepadButton::East => 1,
        GamepadButton::West => 2,
        GamepadButton::North => 3,
        GamepadButton::DPadUp => 4,
        GamepadButton::DPadDown => 5,
        GamepadButton::DPadLeft => 6,
        GamepadButton::DPadRight => 7,
        GamepadButton::LeftBumper => 8,
        GamepadButton::RightBumper => 9,
        GamepadButton::Start => 10,
        GamepadButton::Select => 11,
    }
}

#[inline]
fn decode_gamepad_button(raw: u8) -> ArgusResult<GamepadButton> {
    match raw {
        0 => Ok(GamepadButton::South),
        1 => Ok(GamepadButton::East),
        2 => Ok(GamepadButton::West),
        3 => Ok(GamepadButton::North),
        4 => Ok(GamepadButton::DPadUp),
        5 => Ok(GamepadButton::DPadDown),
        6 => Ok(GamepadButton::DPadLeft),
        7 => Ok(GamepadButton::DPadRight),
        8 => Ok(GamepadButton::LeftBumper),
        9 => Ok(GamepadButton::RightBumper),
        10 => Ok(GamepadButton::Start),
        11 => Ok(GamepadButton::Select),
        other => Err(ArgusError::InvalidReplay {
            reason: format!("unknown GamepadButton discriminant {other}"),
        }),
    }
}

fn encode_key_code(buf: &mut Vec<u8>, code: KeyCode) {
    match code {
        KeyCode::ArrowUp => buf.push(0),
        KeyCode::ArrowDown => buf.push(1),
        KeyCode::ArrowLeft => buf.push(2),
        KeyCode::ArrowRight => buf.push(3),
        KeyCode::Tab => buf.push(4),
        KeyCode::Enter => buf.push(5),
        KeyCode::Space => buf.push(6),
        KeyCode::Escape => buf.push(7),
        KeyCode::Backspace => buf.push(8),
        KeyCode::ShiftLeft => buf.push(9),
        KeyCode::ShiftRight => buf.push(10),
        KeyCode::ControlLeft => buf.push(11),
        KeyCode::ControlRight => buf.push(12),
        KeyCode::KeyA => buf.push(13),
        KeyCode::KeyB => buf.push(14),
        KeyCode::KeyC => buf.push(15),
        KeyCode::KeyD => buf.push(16),
        KeyCode::KeyE => buf.push(17),
        KeyCode::KeyF => buf.push(18),
        KeyCode::KeyG => buf.push(19),
        KeyCode::KeyH => buf.push(20),
        KeyCode::KeyI => buf.push(21),
        KeyCode::KeyJ => buf.push(22),
        KeyCode::KeyK => buf.push(23),
        KeyCode::KeyL => buf.push(24),
        KeyCode::KeyM => buf.push(25),
        KeyCode::KeyN => buf.push(26),
        KeyCode::KeyO => buf.push(27),
        KeyCode::KeyP => buf.push(28),
        KeyCode::KeyQ => buf.push(29),
        KeyCode::KeyR => buf.push(30),
        KeyCode::KeyS => buf.push(31),
        KeyCode::KeyT => buf.push(32),
        KeyCode::KeyU => buf.push(33),
        KeyCode::KeyV => buf.push(34),
        KeyCode::KeyW => buf.push(35),
        KeyCode::KeyX => buf.push(36),
        KeyCode::KeyY => buf.push(37),
        KeyCode::KeyZ => buf.push(38),
        KeyCode::Digit0 => buf.push(39),
        KeyCode::Digit1 => buf.push(40),
        KeyCode::Digit2 => buf.push(41),
        KeyCode::Digit3 => buf.push(42),
        KeyCode::Digit4 => buf.push(43),
        KeyCode::Digit5 => buf.push(44),
        KeyCode::Digit6 => buf.push(45),
        KeyCode::Digit7 => buf.push(46),
        KeyCode::Digit8 => buf.push(47),
        KeyCode::Digit9 => buf.push(48),
        KeyCode::Scancode(raw) => {
            buf.push(49);
            buf.extend_from_slice(&raw.to_le_bytes());
        }
    }
}

fn decode_key_code(reader: &mut WireReader<'_>) -> ArgusResult<KeyCode> {
    let code = match reader.read_u8()? {
        0 => KeyCode::ArrowUp,
        1 => KeyCode::ArrowDown,
        2 => KeyCode::ArrowLeft,
        3 => KeyCode::ArrowRight,
        4 => KeyCode::Tab,
        5 => KeyCode::Enter,
        6 => KeyCode::Space,
        7 => KeyCode::Escape,
        8 => KeyCode::Backspace,
        9 => KeyCode::ShiftLeft,
        10 => KeyCode::ShiftRight,
        11 => KeyCode::ControlLeft,
        12 => KeyCode::ControlRight,
        13 => KeyCode::KeyA,
        14 => KeyCode::KeyB,
        15 => KeyCode::KeyC,
        16 => KeyCode::KeyD,
        17 => KeyCode::KeyE,
        18 => KeyCode::KeyF,
        19 => KeyCode::KeyG,
        20 => KeyCode::KeyH,
        21 => KeyCode::KeyI,
        22 => KeyCode::KeyJ,
        23 => KeyCode::KeyK,
        24 => KeyCode::KeyL,
        25 => KeyCode::KeyM,
        26 => KeyCode::KeyN,
        27 => KeyCode::KeyO,
        28 => KeyCode::KeyP,
        29 => KeyCode::KeyQ,
        30 => KeyCode::KeyR,
        31 => KeyCode::KeyS,
        32 => KeyCode::KeyT,
        33 => KeyCode::KeyU,
        34 => KeyCode::KeyV,
        35 => KeyCode::KeyW,
        36 => KeyCode::KeyX,
        37 => KeyCode::KeyY,
        38 => KeyCode::KeyZ,
        39 => KeyCode::Digit0,
        40 => KeyCode::Digit1,
        41 => KeyCode::Digit2,
        42 => KeyCode::Digit3,
        43 => KeyCode::Digit4,
        44 => KeyCode::Digit5,
        45 => KeyCode::Digit6,
        46 => KeyCode::Digit7,
        47 => KeyCode::Digit8,
        48 => KeyCode::Digit9,
        49 => KeyCode::Scancode(reader.read_u32()?),
        other => {
            return Err(ArgusError::InvalidReplay {
                reason: format!("unknown KeyCode discriminant {other}"),
            });
        }
    };
    Ok(code)
}

struct WireReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_slice(&mut self, len: usize) -> ArgusResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| ArgusError::InvalidReplay {
                reason: "wire slice offset overflow".to_owned(),
            })?;
        if end > self.bytes.len() {
            return Err(ArgusError::InvalidReplay {
                reason: "unexpected end of replay payload".to_owned(),
            });
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn read_array<const N: usize>(&mut self) -> ArgusResult<[u8; N]> {
        let slice = self.read_slice(N)?;
        slice.try_into().map_err(|_| ArgusError::InvalidReplay {
            reason: "unexpected end of fixed-width replay field".to_owned(),
        })
    }

    fn read_u8(&mut self) -> ArgusResult<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_u16(&mut self) -> ArgusResult<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_u32(&mut self) -> ArgusResult<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_u64(&mut self) -> ArgusResult<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_finite_f32(&mut self, tick: u64, ev_idx: usize, field_label: &str) -> ArgusResult<f32> {
        let raw = f32::from_le_bytes(self.read_array::<4>()?);
        if !raw.is_finite() {
            return Err(ArgusError::NonFiniteInput {
                tick,
                context: format!("event[{ev_idx}] {field_label} = {raw}"),
            });
        }
        Ok(canonicalize_zero_f32(raw))
    }

    fn read_lp_str(&mut self, label: &str) -> ArgusResult<String> {
        let len = self.read_u32()? as usize;
        if len > MAX_STRING_BYTES {
            return Err(ArgusError::InvalidReplay {
                reason: format!(
                    "{label} byte length {len} exceeds MAX_STRING_BYTES ({MAX_STRING_BYTES})"
                ),
            });
        }
        let raw = self.read_slice(len)?;
        let s = core::str::from_utf8(raw).map_err(|err| ArgusError::InvalidReplay {
            reason: format!("{label} contains invalid UTF-8: {err}"),
        })?;
        Ok(s.to_owned())
    }
}
