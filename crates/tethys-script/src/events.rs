//! Canonical plain-old-data script events and deterministic guard telemetry buffers.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tethys_ecs::{EntityId, EventId, SimEvent, World};

use crate::error::ScriptResult;
use crate::schema::{CANONICAL_F32_NAN_BITS, CANONICAL_F64_NAN_BITS};

/// Fixed native [`EventId`] assigned to [`AudioCmd`].
pub const AUDIO_CMD_EVENT_ID: EventId = EventId(16);

#[inline]
fn canonicalize_f32(value: f32) -> f32 {
    if value.is_nan() {
        f32::from_bits(CANONICAL_F32_NAN_BITS)
    } else if value == 0.0 {
        0.0
    } else {
        value
    }
}

#[inline]
fn canonicalize_f64(value: f64) -> f64 {
    if value.is_nan() {
        f64::from_bits(CANONICAL_F64_NAN_BITS)
    } else if value == 0.0 {
        0.0
    } else {
        value
    }
}

/// Canonical 32-byte zero-padding POD audio command emitted from the Simulation Plane.
///
/// Consumed by downstream presentation/audio layers without introducing any audio-crate
/// dependency into the Simulation Plane.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AudioCmd {
    /// Simulation tick at which this audio command was emitted.
    pub tick: u64,
    /// Entity associated with the sound source (or [`EntityId::INVALID`] for non-spatial cues).
    pub entity: EntityId,
    /// Deterministic audio cue/event identifier.
    pub event_id: u32,
    /// World-space emission coordinates `[x, y, z]` in meters.
    pub pos: [f32; 3],
}

const _: () = {
    assert!(core::mem::size_of::<AudioCmd>() == 32);
    assert!(core::mem::align_of::<AudioCmd>() == 8);
};

impl AudioCmd {
    /// Constructs an [`AudioCmd`], canonicalizing `-0.0 -> +0.0` and all NaN payloads to
    /// [`CANONICAL_F32_NAN_BITS`] on `pos`.
    pub fn new(tick: u64, entity: EntityId, event_id: u32, pos: [f32; 3]) -> Self {
        Self {
            tick,
            entity,
            event_id,
            pos: [
                canonicalize_f32(pos[0]),
                canonicalize_f32(pos[1]),
                canonicalize_f32(pos[2]),
            ],
        }
    }
}

impl SimEvent for AudioCmd {
    const EVENT_ID: EventId = AUDIO_CMD_EVENT_ID;
    const NAME: &'static str = "AudioCmd";
}

/// Registers built-in script events (including [`AudioCmd`]) on an unsealed [`World`].
pub fn register_script_events(world: &mut World) -> ScriptResult<()> {
    world.register_event::<AudioCmd>()?;
    Ok(())
}

/// Structured evaluation record for a script gameplay guard / invariant assertion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GuardEval {
    /// Simulation tick at which the guard was evaluated.
    pub tick: u64,
    /// Logical identifier of the script that evaluated the guard.
    pub script: String,
    /// 1-based source line number where the guard was invoked.
    pub line: u32,
    /// Name of the evaluated guard condition.
    pub guard: String,
    /// Whether the guard condition succeeded.
    pub passed: bool,
    /// Deterministic map of canonicalized numeric metrics captured with the guard.
    pub metrics: BTreeMap<String, f64>,
}

impl GuardEval {
    /// Constructs a [`GuardEval`], canonicalizing every metric value (`-0.0 -> +0.0` and
    /// canonical `NaN`).
    pub fn new(
        tick: u64,
        script: impl Into<String>,
        line: u32,
        guard: impl Into<String>,
        passed: bool,
        mut metrics: BTreeMap<String, f64>,
    ) -> Self {
        for value in metrics.values_mut() {
            *value = canonicalize_f64(*value);
        }
        Self {
            tick,
            script: script.into(),
            line,
            guard: guard.into(),
            passed,
            metrics,
        }
    }

    /// Canonicalizes all floating-point metric values in place (`-0.0 -> +0.0` and canonical `NaN`).
    pub fn canonicalize_metrics(&mut self) {
        for value in self.metrics.values_mut() {
            *value = canonicalize_f64(*value);
        }
    }
}

/// Toggleable telemetry buffer capturing [`GuardEval`] records emitted by scripts.
///
/// Recording is a zero-allocation no-op when disabled.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GuardBuffer {
    enabled: bool,
    entries: Vec<GuardEval>,
}

impl GuardBuffer {
    /// Creates a new [`GuardBuffer`] with recording initially set to `enabled`.
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            entries: Vec::new(),
        }
    }

    /// Returns `true` if guard telemetry recording is currently enabled.
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Enables or disables subsequent [`Self::record`] calls.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Records a [`GuardEval`] entry if recording is enabled, canonicalizing its metric floats.
    pub fn record(&mut self, mut eval: GuardEval) {
        if !self.enabled {
            return;
        }
        eval.canonicalize_metrics();
        self.entries.push(eval);
    }

    /// Returns all recorded [`GuardEval`] entries in deterministic emission order.
    pub fn entries(&self) -> &[GuardEval] {
        &self.entries
    }

    /// Clears all recorded entries while retaining allocated capacity.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_cmd_layout_canonicalization_and_sim_event_round_trip() {
        assert_eq!(core::mem::size_of::<AudioCmd>(), 32);
        assert_eq!(core::mem::align_of::<AudioCmd>(), 8);
        assert_eq!(AudioCmd::EVENT_ID, AUDIO_CMD_EVENT_ID);
        assert_eq!(AudioCmd::NAME, "AudioCmd");

        let mut world = World::new();
        register_script_events(&mut world).unwrap();
        world.seal().unwrap();

        let entity = world.spawn();
        let signaling_nan = f32::from_bits(0x7fa0_1234);
        let cmd = AudioCmd::new(42, entity, 7, [-0.0, 3.5, signaling_nan]);

        assert_eq!(cmd.tick, 42);
        assert_eq!(cmd.entity, entity);
        assert_eq!(cmd.event_id, 7);
        assert_eq!(cmd.pos[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(cmd.pos[1], 3.5);
        assert_eq!(cmd.pos[2].to_bits(), CANONICAL_F32_NAN_BITS);

        world.send_event(cmd).unwrap();
        world.swap_event_buffers().unwrap();

        let received: Vec<AudioCmd> = world
            .events::<AudioCmd>()
            .unwrap()
            .iter_previous()
            .copied()
            .collect();
        assert_eq!(received.len(), 1);
        assert_eq!(
            bytemuck::bytes_of(&received[0]),
            bytemuck::bytes_of(&cmd),
            "POD AudioCmd round-trip bytes must match bit-for-bit"
        );
    }

    #[test]
    fn guard_buffer_toggles_and_canonicalizes_metrics() {
        let mut buf = GuardBuffer::new(false);
        assert!(!buf.is_enabled());

        let mut raw_metrics = BTreeMap::new();
        raw_metrics.insert("neg_zero".to_owned(), -0.0_f64);
        raw_metrics.insert(
            "payload_nan".to_owned(),
            f64::from_bits(0x7ff0_0000_0000_1234),
        );
        raw_metrics.insert("distance".to_owned(), 4.25);

        // Disabled buffer ignores records.
        buf.record(GuardEval {
            tick: 1,
            script: "ai.luau".to_owned(),
            line: 10,
            guard: "in_bounds".to_owned(),
            passed: true,
            metrics: raw_metrics.clone(),
        });
        assert!(buf.entries().is_empty());

        buf.set_enabled(true);
        assert!(buf.is_enabled());

        buf.record(GuardEval {
            tick: 2,
            script: "ai.luau".to_owned(),
            line: 15,
            guard: "in_bounds".to_owned(),
            passed: false,
            metrics: raw_metrics,
        });
        assert_eq!(buf.entries().len(), 1);

        let entry = &buf.entries()[0];
        assert_eq!(entry.tick, 2);
        assert_eq!(entry.script, "ai.luau");
        assert_eq!(entry.line, 15);
        assert_eq!(entry.guard, "in_bounds");
        assert!(!entry.passed);
        assert_eq!(entry.metrics["neg_zero"].to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            entry.metrics["payload_nan"].to_bits(),
            CANONICAL_F64_NAN_BITS
        );
        assert_eq!(entry.metrics["distance"], 4.25);

        buf.clear();
        assert!(buf.entries().is_empty());
    }
}
