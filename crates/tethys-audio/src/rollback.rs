//! Phased rollback reconciliation driver for [`AudioEngine`].
//!
//! [`AudioRollbackReconciler`] bridges deterministic rollback netcode lifecycle events
//! (`on_rollback_begin`, `on_tick_resimulated`, `on_rollback_complete`, `on_desync_recovered`)
//! onto [`AudioEngine`] with a bounded per-tick [`AudioCmd`] journal (default `8` ticks, up to
//! [`ROLLBACK_WINDOW_TICKS`]).
//!
//! # Presentation-Plane Guarantees
//! - **Zero Double Triggers**: surviving predicted sounds reproduced during re-simulation are
//!   deduplicated by `(tick, entity_id, sound_tag, occurrence_idx)` without re-triggering.
//! - **Anti-Click Misprediction Cancellation**: predicted sounds that disappear after corrected
//!   remote inputs arrive are smoothly faded out over `15 ms` ([`crate::ROLLBACK_FADE_OUT_MS`]).
//! - **No Premature Cut on Rollback Begin**: entering rollback reconciliation leaves surviving
//!   voices playing until each tick is re-simulated or finalized.
//! - **Cold Resync Scrub**: authoritative resync restores cleanly fade out any voices originated
//!   strictly after `snapshot_tick` and prune stale journal history.

use std::collections::BTreeMap;

use tethys_sim::{AudioCmd, SimWorld};

use crate::backend::AudioBackend;
use crate::dedup::ROLLBACK_WINDOW_TICKS;
use crate::engine::{AudioEngine, TickReport};
use crate::error::AudioResult;
use crate::spatial::AudioListener;

/// Default bounded per-tick journal window matching the standard 8-frame rollback horizon.
pub const DEFAULT_AUDIO_ROLLBACK_WINDOW: u64 = 8;

/// Cumulative telemetry counters tracked by [`AudioRollbackReconciler`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct AudioRollbackStats {
    /// Total rollback reconciliation cycles completed via
    /// [`AudioRollbackReconciler::on_rollback_complete`].
    pub rollbacks_reconciled: u64,
    /// Total individual ticks re-simulated through
    /// [`AudioRollbackReconciler::on_tick_resimulated`] or
    /// [`AudioRollbackReconciler::on_sim_world_resimulated`].
    pub ticks_resimulated: u64,
    /// Cumulative surviving commands deduplicated without re-triggering.
    pub total_deduplicated: u64,
    /// Cumulative mispredicted or post-tip voices cancelled with a `15 ms` fade-out.
    pub total_cancelled_fade_outs: u64,
    /// Total cold-path desync recoveries processed via
    /// [`AudioRollbackReconciler::on_desync_recovered`].
    pub desync_recoveries: u64,
    /// Deepest rollback span (`from_tick - to_tick`) observed by this reconciler.
    pub max_rollback_depth: u64,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct ActiveRollbackState {
    from_tick: u64,
    to_tick: u64,
    last_resimulated_tick: Option<u64>,
}

/// Deterministic presentation-plane rollback reconciler driving [`AudioEngine`].
///
/// Owns a bounded per-tick [`AudioCmd`] journal over the configured rollback horizon
/// (`1..=ROLLBACK_WINDOW_TICKS`, default `8`) and exposes phased lifecycle callbacks matching
/// `tethys-net`'s `RollbackObserver` without introducing any global mutable singletons or
/// coupling `tethys-audio` to `tethys-net`.
#[derive(Clone, Debug)]
pub struct AudioRollbackReconciler {
    max_rollback_frames: u64,
    journal: BTreeMap<u64, Vec<AudioCmd>>,
    high_water_tick: Option<u64>,
    active_rollback: Option<ActiveRollbackState>,
    stats: AudioRollbackStats,
}

impl Default for AudioRollbackReconciler {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioRollbackReconciler {
    /// Creates an [`AudioRollbackReconciler`] with the default `8`-tick rollback window
    /// ([`DEFAULT_AUDIO_ROLLBACK_WINDOW`]).
    #[inline]
    pub fn new() -> Self {
        Self::with_max_rollback_frames(DEFAULT_AUDIO_ROLLBACK_WINDOW)
    }

    /// Creates an [`AudioRollbackReconciler`] with a custom bounded rollback window clamped to
    /// `1..=ROLLBACK_WINDOW_TICKS`.
    #[inline]
    pub fn with_max_rollback_frames(max_rollback_frames: u64) -> Self {
        Self {
            max_rollback_frames: max_rollback_frames.clamp(1, ROLLBACK_WINDOW_TICKS),
            journal: BTreeMap::new(),
            high_water_tick: None,
            active_rollback: None,
            stats: AudioRollbackStats::default(),
        }
    }

    /// Returns the configured rollback journal window length in simulation ticks.
    #[inline]
    pub const fn max_rollback_frames(&self) -> u64 {
        self.max_rollback_frames
    }

    /// Returns `true` if the reconciler is currently between [`Self::on_rollback_begin`] and
    /// [`Self::on_rollback_complete`].
    #[inline]
    pub const fn is_reconciling(&self) -> bool {
        self.active_rollback.is_some()
    }

    /// Returns the active rollback `(from_tick, to_tick)` window if currently reconciling.
    #[inline]
    pub fn active_rollback_window(&self) -> Option<(u64, u64)> {
        self.active_rollback
            .map(|state| (state.from_tick, state.to_tick))
    }

    /// Returns the highest simulation tick processed by this reconciler so far, if any.
    #[inline]
    pub const fn high_water_tick(&self) -> Option<u64> {
        self.high_water_tick
    }

    /// Returns cumulative [`AudioRollbackStats`] telemetry counters.
    #[inline]
    pub const fn stats(&self) -> &AudioRollbackStats {
        &self.stats
    }

    /// Returns the number of distinct tick buckets currently retained in the rollback journal.
    #[inline]
    pub fn journal_len(&self) -> usize {
        self.journal.len()
    }

    /// Returns the journaled [`AudioCmd`] slice recorded for `tick`, if still within the window.
    #[inline]
    pub fn journal_for_tick(&self, tick: u64) -> Option<&[AudioCmd]> {
        self.journal.get(&tick).map(Vec::as_slice)
    }

    /// Clears all journaled tick entries and resets transient rollback state without altering
    /// cumulative [`AudioRollbackStats`].
    pub fn clear(&mut self) {
        self.journal.clear();
        self.high_water_tick = None;
        self.active_rollback = None;
    }

    /// Processes a normal forward simulation tick's [`AudioCmd`] slice on `engine` and records it
    /// in the bounded rollback journal.
    pub fn on_tick_cmds<B: AudioBackend>(
        &mut self,
        engine: &mut AudioEngine<B>,
        tick: u64,
        cmds: &[AudioCmd],
    ) -> AudioResult<TickReport> {
        let report = engine.process_tick(tick, cmds)?;
        self.record_journal_tick(tick, cmds);
        self.advance_high_water(tick);
        self.accumulate_tick_report(&report);
        Ok(report)
    }

    /// Reads current-tick [`AudioCmd`] events and spatial state strictly read-only from
    /// `&SimWorld`, drives `engine.process_sim_world`, and journals the tick's commands.
    pub fn on_tick_simulated<B: AudioBackend>(
        &mut self,
        engine: &mut AudioEngine<B>,
        sim: &SimWorld,
        listener: AudioListener,
    ) -> AudioResult<TickReport> {
        let report = engine.process_sim_world(sim, listener)?;
        self.record_journal_from_sim(report.tick, sim)?;
        self.advance_high_water(report.tick);
        self.accumulate_tick_report(&report);
        Ok(report)
    }

    /// Enters phased rollback reconciliation mode immediately before restoring the checkpoint at
    /// `to_tick` and re-simulating forward to `from_tick`.
    ///
    /// Surviving voices emitted during predicted ticks are intentionally kept playing uninterrupted
    /// until each re-simulated tick confirms or cancels them.
    pub fn on_rollback_begin<B: AudioBackend>(
        &mut self,
        engine: &mut AudioEngine<B>,
        from_tick: u64,
        to_tick: u64,
    ) {
        let depth = from_tick.saturating_sub(to_tick);
        if depth > self.stats.max_rollback_depth {
            self.stats.max_rollback_depth = depth;
        }
        self.active_rollback = Some(ActiveRollbackState {
            from_tick,
            to_tick,
            last_resimulated_tick: None,
        });
        engine.begin_rollback(to_tick);
    }

    /// Reconciles a single re-simulated tick's [`AudioCmd`] slice against `engine`'s rollback
    /// deduplication window and updates the journal.
    ///
    /// - Surviving commands matching previously predicted keys are suppressed (`deduplicated > 0`).
    /// - Mispredicted commands absent from `cmds` are faded out over `15 ms`
    ///   (`cancelled_fade_outs > 0`).
    pub fn on_tick_resimulated<B: AudioBackend>(
        &mut self,
        engine: &mut AudioEngine<B>,
        tick: u64,
        cmds: &[AudioCmd],
    ) -> AudioResult<TickReport> {
        self.ensure_rollback_active(engine, tick);
        self.prune_skipped_journal_before(tick);

        let report = engine.process_tick(tick, cmds)?;
        self.record_journal_tick(tick, cmds);
        self.mark_resimulated_tick(tick);
        self.advance_high_water(tick);
        self.stats.ticks_resimulated = self.stats.ticks_resimulated.saturating_add(1);
        self.accumulate_tick_report(&report);
        Ok(report)
    }

    /// Reconciles a single re-simulated tick directly from a read-only `&SimWorld` reference and
    /// [`AudioListener`].
    pub fn on_sim_world_resimulated<B: AudioBackend>(
        &mut self,
        engine: &mut AudioEngine<B>,
        sim: &SimWorld,
        listener: AudioListener,
    ) -> AudioResult<TickReport> {
        let report = engine.process_sim_world(sim, listener)?;
        self.ensure_rollback_active_journal_only(report.tick);
        self.prune_skipped_journal_before(report.tick);
        self.record_journal_from_sim(report.tick, sim)?;
        self.mark_resimulated_tick(report.tick);
        self.advance_high_water(report.tick);
        self.stats.ticks_resimulated = self.stats.ticks_resimulated.saturating_add(1);
        self.accumulate_tick_report(&report);
        Ok(report)
    }

    /// Finalizes rollback reconciliation at `tip_tick`, fading out (`15 ms`) any un-reproduced
    /// predicted commands across skipped ticks or strictly past `tip_tick`, and pruning stale
    /// journal entries past `tip_tick`.
    ///
    /// Returns the number of voices faded out during finalization.
    pub fn on_rollback_complete<B: AudioBackend>(
        &mut self,
        engine: &mut AudioEngine<B>,
        restored_to: u64,
        tip_tick: u64,
    ) -> AudioResult<usize> {
        let faded = engine.finish_rollback(tip_tick)?;

        // Clear any journal entries in skipped ticks `[gap_start, tip_tick]` that were never
        // re-simulated during this rollback pass, as well as anything strictly past `tip_tick`.
        let gap_start = match self.active_rollback {
            Some(state) => state
                .last_resimulated_tick
                .map_or(state.to_tick.min(restored_to), |last| {
                    last.saturating_add(1)
                }),
            None => restored_to,
        };
        if gap_start <= tip_tick {
            let skipped: Vec<u64> = self
                .journal
                .range(gap_start..=tip_tick)
                .map(|(&t, _)| t)
                .collect();
            for tick in skipped {
                self.journal.remove(&tick);
            }
        }
        self.prune_journal_after(tip_tick);

        if let Some(hw) = self.high_water_tick
            && tip_tick < hw
        {
            self.high_water_tick = Some(tip_tick);
        }
        self.active_rollback = None;
        self.stats.rollbacks_reconciled = self.stats.rollbacks_reconciled.saturating_add(1);
        self.stats.total_cancelled_fade_outs = self
            .stats
            .total_cancelled_fade_outs
            .saturating_add(faded as u64);
        Ok(faded)
    }

    /// Scrubs presentation audio cleanly to `snapshot_tick` after a cold-path authoritative resync
    /// snapshot restore, fading out (`15 ms`) all voices originated strictly after `snapshot_tick`
    /// and pruning journal history past `snapshot_tick`.
    ///
    /// Returns the number of voices faded out.
    pub fn on_desync_recovered<B: AudioBackend>(
        &mut self,
        engine: &mut AudioEngine<B>,
        snapshot_tick: u64,
    ) -> AudioResult<usize> {
        let faded = engine.scrub_to_tick(snapshot_tick)?;
        self.prune_journal_after(snapshot_tick);
        if let Some(hw) = self.high_water_tick
            && snapshot_tick < hw
        {
            self.high_water_tick = Some(snapshot_tick);
        }
        self.active_rollback = None;
        self.stats.desync_recoveries = self.stats.desync_recoveries.saturating_add(1);
        self.stats.total_cancelled_fade_outs = self
            .stats
            .total_cancelled_fade_outs
            .saturating_add(faded as u64);
        Ok(faded)
    }

    fn ensure_rollback_active<B: AudioBackend>(&mut self, engine: &mut AudioEngine<B>, tick: u64) {
        if self.active_rollback.is_none() {
            let from_tick = self.high_water_tick.unwrap_or(tick).max(tick);
            self.on_rollback_begin(engine, from_tick, tick);
        }
    }

    fn ensure_rollback_active_journal_only(&mut self, tick: u64) {
        if self.active_rollback.is_none() {
            let from_tick = self.high_water_tick.unwrap_or(tick).max(tick);
            self.active_rollback = Some(ActiveRollbackState {
                from_tick,
                to_tick: tick,
                last_resimulated_tick: None,
            });
        }
    }

    fn prune_skipped_journal_before(&mut self, tick: u64) {
        if let Some(state) = self.active_rollback {
            let gap_start = state
                .last_resimulated_tick
                .map_or(state.to_tick, |last| last.saturating_add(1));
            if gap_start < tick {
                let skipped: Vec<u64> = self
                    .journal
                    .range(gap_start..tick)
                    .map(|(&t, _)| t)
                    .collect();
                for t in skipped {
                    self.journal.remove(&t);
                }
            }
        }
    }

    fn mark_resimulated_tick(&mut self, tick: u64) {
        if let Some(state) = &mut self.active_rollback {
            state.last_resimulated_tick = Some(tick);
        }
    }

    fn record_journal_tick(&mut self, tick: u64, cmds: &[AudioCmd]) {
        if cmds.is_empty() {
            self.journal.remove(&tick);
            return;
        }
        let bucket = self.journal.entry(tick).or_default();
        bucket.clear();
        bucket.extend_from_slice(cmds);
    }

    fn record_journal_from_sim(&mut self, tick: u64, sim: &SimWorld) -> AudioResult<()> {
        let events = sim.world().events::<AudioCmd>()?;
        let mut iter = events.iter_current().copied().peekable();
        if iter.peek().is_none() {
            self.journal.remove(&tick);
            return Ok(());
        }
        let bucket = self.journal.entry(tick).or_default();
        bucket.clear();
        bucket.extend(iter);
        Ok(())
    }

    fn advance_high_water(&mut self, tick: u64) {
        let new_hw = self.high_water_tick.map_or(tick, |prev| prev.max(tick));
        self.high_water_tick = Some(new_hw);
        if new_hw >= self.max_rollback_frames {
            let min_keep = new_hw - self.max_rollback_frames + 1;
            let kept = self.journal.split_off(&min_keep);
            self.journal = kept;
        }
    }

    fn prune_journal_after(&mut self, settled_tick: u64) {
        if let Some(split_tick) = settled_tick.checked_add(1) {
            let _ = self.journal.split_off(&split_tick);
        }
    }

    fn accumulate_tick_report(&mut self, report: &TickReport) {
        self.stats.total_deduplicated = self
            .stats
            .total_deduplicated
            .saturating_add(report.deduplicated as u64);
        self.stats.total_cancelled_fade_outs = self
            .stats
            .total_cancelled_fade_outs
            .saturating_add(report.cancelled_fade_outs as u64);
    }
}

#[cfg(test)]
mod tests {
    use tethys_assets::CANONICAL_AUDIO_SAMPLE_RATE;
    use tethys_core::Handle;
    use tethys_ecs::EntityId;
    use tethys_sim::SoundTag;

    use super::*;
    use crate::backend::{AudioAction, RecordingAudioBackend};
    use crate::bus::MixerConfig;
    use crate::dedup::ROLLBACK_FADE_OUT_MS;
    use crate::spatial::SpatialConfig;

    fn test_engine() -> (AudioEngine<RecordingAudioBackend>, Handle<SoundTag>) {
        let mixer = MixerConfig::default();
        let backend = RecordingAudioBackend::new(&mixer);
        let mut engine = AudioEngine::new(backend, mixer, SpatialConfig::default())
            .expect("recording audio engine");
        let sound = Handle::new(1, 1).expect("sound handle");
        engine
            .sound_bank_mut()
            .insert_constant_tone(sound, CANONICAL_AUDIO_SAMPLE_RATE, [0.5, 0.5], 4_800, None)
            .expect("insert sound");
        (engine, sound)
    }

    fn entity(index: u32) -> EntityId {
        EntityId {
            index,
            generation: 1,
        }
    }

    #[test]
    fn surviving_sounds_deduplicate_and_mispredicted_impacts_fade_out_15ms() {
        let (mut engine, sound) = test_engine();
        let mut reconciler = AudioRollbackReconciler::new();

        let impact_t10 = AudioCmd::spatial(10, entity(1), 1, sound, [1.0, 0.0, 0.0], 0.9, 1.0);
        let mispredicted_t11 =
            AudioCmd::spatial(11, entity(2), 2, sound, [2.0, 0.0, 0.0], 0.8, 1.0);
        let surviving_t12 = AudioCmd::spatial(12, entity(1), 3, sound, [1.5, 0.0, 0.0], 0.7, 1.0);

        // Forward speculative ticks 10, 11, 12.
        let r10 = reconciler
            .on_tick_cmds(&mut engine, 10, &[impact_t10])
            .expect("tick 10");
        let r11 = reconciler
            .on_tick_cmds(&mut engine, 11, &[mispredicted_t11])
            .expect("tick 11");
        let r12 = reconciler
            .on_tick_cmds(&mut engine, 12, &[surviving_t12])
            .expect("tick 12");
        assert_eq!(r10.played, 1);
        assert_eq!(r11.played, 1);
        assert_eq!(r12.played, 1);
        assert_eq!(engine.stats().played_count, 3);
        assert_eq!(reconciler.journal_len(), 3);

        // Roll back from tick 12 to tick 10: surviving voices MUST NOT be cut at begin.
        reconciler.on_rollback_begin(&mut engine, 12, 10);
        assert!(reconciler.is_reconciling());
        assert_eq!(engine.stats().cancelled_fade_out_count, 0);

        // Re-simulate tick 10 (surviving) -> deduplicated, zero double trigger.
        let rr10 = reconciler
            .on_tick_resimulated(&mut engine, 10, &[impact_t10])
            .expect("resim 10");
        assert_eq!(rr10.played, 0);
        assert_eq!(rr10.deduplicated, 1);
        assert_eq!(rr10.cancelled_fade_outs, 0);

        // Re-simulate tick 11 (mispredicted impact vanished!) -> faded out over 15 ms.
        let rr11 = reconciler
            .on_tick_resimulated(&mut engine, 11, &[])
            .expect("resim 11");
        assert_eq!(rr11.played, 0);
        assert_eq!(rr11.deduplicated, 0);
        assert_eq!(rr11.cancelled_fade_outs, 1);

        // Re-simulate tick 12 (surviving) -> deduplicated, zero double trigger.
        let rr12 = reconciler
            .on_tick_resimulated(&mut engine, 12, &[surviving_t12])
            .expect("resim 12");
        assert_eq!(rr12.played, 0);
        assert_eq!(rr12.deduplicated, 1);
        assert_eq!(rr12.cancelled_fade_outs, 0);

        let extra_faded = reconciler
            .on_rollback_complete(&mut engine, 10, 12)
            .expect("complete rollback");
        assert_eq!(extra_faded, 0);
        assert!(!reconciler.is_reconciling());

        // Verify exact backend actions: 3 plays total (0 double triggers) + 1 fade-out of 15 ms.
        let plays = engine
            .backend()
            .actions()
            .iter()
            .filter(|a| matches!(a, AudioAction::Play { .. }))
            .count();
        let fade_outs: Vec<u64> = engine
            .backend()
            .actions()
            .iter()
            .filter_map(|a| match a {
                AudioAction::FadeOut { duration_ms, .. } => Some(*duration_ms),
                _ => None,
            })
            .collect();
        assert_eq!(plays, 3);
        assert_eq!(fade_outs, vec![ROLLBACK_FADE_OUT_MS]);
        assert_eq!(reconciler.stats().rollbacks_reconciled, 1);
        assert_eq!(reconciler.stats().ticks_resimulated, 3);
        assert_eq!(reconciler.stats().total_deduplicated, 2);
        assert_eq!(reconciler.stats().total_cancelled_fade_outs, 1);
        assert_eq!(reconciler.stats().max_rollback_depth, 2);
        assert!(reconciler.journal_for_tick(11).is_none());
        assert_eq!(reconciler.journal_for_tick(10), Some(&[impact_t10][..]));
    }

    #[test]
    fn skipped_tick_rollback_and_early_tip_complete_clean_up_stale_voices() {
        let (mut engine, sound) = test_engine();
        let mut reconciler = AudioRollbackReconciler::new();

        for tick in 20..=23 {
            let cmd = AudioCmd::ui(tick, entity(1), tick as u32, sound, 0.8, 1.0);
            reconciler
                .on_tick_cmds(&mut engine, tick, &[cmd])
                .expect("forward tick");
        }
        assert_eq!(engine.stats().played_count, 4);

        // Roll back from 23 to 20, re-simulate only tick 20, then complete at tip 22
        // (skipping 21 and 22, and dropping 23 past tip).
        reconciler.on_rollback_begin(&mut engine, 23, 20);
        let cmd20 = AudioCmd::ui(20, entity(1), 20, sound, 0.8, 1.0);
        let rr20 = reconciler
            .on_tick_resimulated(&mut engine, 20, &[cmd20])
            .expect("resim 20");
        assert_eq!(rr20.deduplicated, 1);

        let faded = reconciler
            .on_rollback_complete(&mut engine, 20, 22)
            .expect("complete rollback");
        assert_eq!(faded, 3, "ticks 21, 22 (skipped) and 23 (> tip) must fade");
        assert_eq!(reconciler.journal_len(), 1);
        assert!(reconciler.journal_for_tick(20).is_some());
        assert!(reconciler.journal_for_tick(21).is_none());
        assert!(reconciler.journal_for_tick(23).is_none());
    }

    #[test]
    fn cold_resync_scrub_fades_post_snapshot_voices_and_prunes_journal() {
        let (mut engine, sound) = test_engine();
        let mut reconciler = AudioRollbackReconciler::new();

        for tick in 30..=35 {
            let cmd = AudioCmd::ui(tick, entity(1), tick as u32, sound, 0.8, 1.0);
            reconciler
                .on_tick_cmds(&mut engine, tick, &[cmd])
                .expect("forward tick");
        }
        assert_eq!(reconciler.journal_len(), 6);

        let faded = reconciler
            .on_desync_recovered(&mut engine, 32)
            .expect("desync scrub");
        assert_eq!(faded, 3, "voices on ticks 33, 34, 35 must fade out (15 ms)");
        assert_eq!(reconciler.high_water_tick(), Some(32));
        assert_eq!(reconciler.journal_len(), 3);
        assert!(reconciler.journal_for_tick(32).is_some());
        assert!(reconciler.journal_for_tick(33).is_none());
        assert_eq!(reconciler.stats().desync_recoveries, 1);

        // Verify all fade-outs used 15 ms.
        let fade_durations: Vec<u64> = engine
            .backend()
            .actions()
            .iter()
            .filter_map(|a| match a {
                AudioAction::FadeOut { duration_ms, .. } => Some(*duration_ms),
                _ => None,
            })
            .collect();
        assert_eq!(fade_durations, vec![ROLLBACK_FADE_OUT_MS; 3]);
    }
}
