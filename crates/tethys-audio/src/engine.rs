//! Instance-owned presentation-plane [`AudioEngine`] implementing rollback-safe deduplication,
//! decoupled `LOOPING` voice ownership, deterministic per-bus voice stealing, pre-submission
//! `-60 dB` audibility culling, and epsilon dirty-checked spatial updates.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use tethys_ecs::EntityId;
use tethys_sim::{AudioBus, AudioCmd, GlobalTransform3D, SimWorld};

use crate::backend::{AudioBackend, PlayVoiceParams};
use crate::bus::MixerConfig;
use crate::dedup::{
    AudioEventKey, AudioSoundTag, DedupEntry, DedupRegistry, ROLLBACK_FADE_OUT_MS, VoiceId,
};
use crate::error::AudioResult;
use crate::sound_bank::SoundBank;
use crate::spatial::{
    AudioListener, SpatialConfig, compute_spatial, listener_changed_beyond, pos_changed_beyond,
    sanitize_volume, spatial_params_changed_beyond,
};

/// Cumulative telemetry counters owned by an [`AudioEngine`] instance.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct AudioStats {
    /// Total voices newly started on the backend.
    pub played_count: u64,
    /// Total play commands deduplicated across rollback reconciliation without re-triggering.
    pub deduplicated_count: u64,
    /// Total active voices cancelled via 15 ms fade-out during rollback/scrub reconciliation.
    pub cancelled_fade_out_count: u64,
    /// Total looping voices stopped via explicit `STOP` commands, replacement, or entity despawn.
    pub stopped_count: u64,
    /// Total spatial one-shots culled pre-submission below `audibility_floor_db`.
    pub culled_count: u64,
    /// Total voices deterministically stolen to honor per-bus or master voice caps.
    pub stolen_count: u64,
    /// Total live spatial parameter updates sent to the backend.
    pub spatial_updates_sent: u64,
    /// Total spatial re-evaluations suppressed by epsilon dirty-checking.
    pub spatial_updates_suppressed: u64,
    /// Total commands referencing sound handles not loaded in [`SoundBank`].
    pub missing_sound_count: u64,
    /// Total expired dedup records evicted from the 128-tick sliding window.
    pub evicted_dedup_count: u64,
}

/// Per-tick summary returned by [`AudioEngine::process_tick`] and
/// [`AudioEngine::process_sim_world`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct TickReport {
    /// Simulation tick processed.
    pub tick: u64,
    /// Voices newly triggered during this tick.
    pub played: usize,
    /// Play commands deduplicated during rollback reconciliation.
    pub deduplicated: usize,
    /// Voices faded out (15 ms) because previously recorded commands disappeared on rollback.
    pub cancelled_fade_outs: usize,
    /// Looping voices faded out (15 ms) due to explicit `STOP`, loop replacement, or entity despawn.
    pub stopped: usize,
    /// Spatial one-shots culled pre-submission below `audibility_floor_db`.
    pub culled: usize,
    /// Voices deterministically stolen to respect bus/master voice budgets.
    pub stolen: usize,
    /// Live spatial parameter updates dispatched to the backend during this tick.
    pub spatial_updates_sent: usize,
    /// Spatial voice update checks suppressed by epsilon dirty-checking.
    pub spatial_updates_suppressed: usize,
    /// Commands skipped because their `Handle<SoundTag>` was not loaded in [`SoundBank`].
    pub missing_sounds: usize,
    /// Dedup records evicted after advancing past the 128-tick sliding window.
    pub evicted_dedup: usize,
}

/// Summary returned by [`AudioEngine::set_listener`] and [`AudioEngine::update_entity_position`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SpatialUpdateReport {
    /// Backend spatial updates dispatched.
    pub sent: usize,
    /// Active spatial voices skipped due to epsilon dirty-checking.
    pub suppressed: usize,
}

/// Metadata describing a live voice tracked by [`AudioEngine`].
#[derive(Clone, Debug)]
struct ActiveVoice {
    voice_id: VoiceId,
    bus: AudioBus,
    origin_tick: u64,
    entity_id: EntityId,
    sound_tag: AudioSoundTag,
    is_looping: bool,
    is_spatial: bool,
    base_volume: f32,
    effective_gain: f32,
    source_pos: [f32; 3],
    last_sent_panning: f32,
    last_sent_gain_db: f32,
    last_sent_source_pos: [f32; 3],
}

/// Decoupled ownership record for an active `LOOPING` voice.
///
/// Stored independently of [`DedupRegistry`] so evicting ticks past the 128-tick rollback window
/// NEVER terminates long-running loops (ambient beds, music, engine hums).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LoopingVoiceEntry {
    /// Active backend voice identifier.
    pub voice_id: VoiceId,
    /// Simulation tick on which this loop originally started.
    pub origin_tick: u64,
    /// Originating [`AudioEventKey`] (for rollback cancellation while still inside the window).
    pub dedup_key: AudioEventKey,
    /// Logical mixing bus on which this loop plays.
    pub bus: AudioBus,
}

/// Presentation-plane audio orchestrator owning a [`SoundBank`], declarative [`MixerConfig`],
/// [`SpatialConfig`], 128-tick rollback [`DedupRegistry`], decoupled `LOOPING` voice ownership
/// table, and pluggable [`AudioBackend`].
///
/// Zero global mutable singletons: multiple independent [`AudioEngine`] instances can coexist in
/// the same process with completely isolated state.
pub struct AudioEngine<B: AudioBackend> {
    backend: B,
    sound_bank: SoundBank,
    mixer: MixerConfig,
    spatial: SpatialConfig,
    listener: AudioListener,
    last_applied_listener: AudioListener,
    dedup: DedupRegistry,
    next_voice_seq: u64,
    active_voices: BTreeMap<VoiceId, ActiveVoice>,
    looping_voices: BTreeMap<(EntityId, AudioSoundTag), LoopingVoiceEntry>,
    high_water_tick: Option<u64>,
    rollback_active_from: Option<u64>,
    rollback_reconciled_through: Option<u64>,
    stats: AudioStats,
}

impl<B: AudioBackend> AudioEngine<B> {
    /// Constructs a new [`AudioEngine`] with validated `mixer` and `spatial` configurations.
    pub fn new(backend: B, mixer: MixerConfig, spatial: SpatialConfig) -> AudioResult<Self> {
        mixer.validate()?;
        spatial.validate()?;
        let default_listener = AudioListener::default();
        Ok(Self {
            backend,
            sound_bank: SoundBank::new(),
            mixer,
            spatial,
            listener: default_listener,
            last_applied_listener: default_listener,
            dedup: DedupRegistry::new(),
            next_voice_seq: 1,
            active_voices: BTreeMap::new(),
            looping_voices: BTreeMap::new(),
            high_water_tick: None,
            rollback_active_from: None,
            rollback_reconciled_through: None,
            stats: AudioStats::default(),
        })
    }

    /// Returns an immutable reference to the [`SoundBank`].
    #[inline]
    pub fn sound_bank(&self) -> &SoundBank {
        &self.sound_bank
    }

    /// Returns a mutable reference to the [`SoundBank`].
    #[inline]
    pub fn sound_bank_mut(&mut self) -> &mut SoundBank {
        &mut self.sound_bank
    }

    /// Returns an immutable reference to the underlying [`AudioBackend`].
    #[inline]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns a mutable reference to the underlying [`AudioBackend`].
    #[inline]
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Returns the current [`MixerConfig`].
    #[inline]
    pub fn mixer_config(&self) -> &MixerConfig {
        &self.mixer
    }

    /// Returns the current [`SpatialConfig`].
    #[inline]
    pub fn spatial_config(&self) -> &SpatialConfig {
        &self.spatial
    }

    /// Returns the current [`AudioListener`] pose.
    #[inline]
    pub fn listener(&self) -> AudioListener {
        self.listener
    }

    /// Returns cumulative [`AudioStats`] telemetry counters.
    #[inline]
    pub fn stats(&self) -> &AudioStats {
        &self.stats
    }

    /// Returns the number of currently tracked active voices across all buses.
    #[inline]
    pub fn active_voice_count(&self) -> usize {
        self.active_voices.len()
    }

    /// Returns the number of currently tracked active voices on `bus`.
    pub fn active_bus_voice_count(&self, bus: AudioBus) -> usize {
        self.active_voices
            .values()
            .filter(|voice| voice.bus == bus)
            .count()
    }

    /// Returns the number of active loops held in the decoupled `LOOPING` ownership table.
    #[inline]
    pub fn active_looping_count(&self) -> usize {
        self.looping_voices.len()
    }

    /// Looks up an active looping voice by `(entity_id, sound_tag)`.
    #[inline]
    pub fn active_loop(
        &self,
        entity_id: EntityId,
        sound_tag: AudioSoundTag,
    ) -> Option<LoopingVoiceEntry> {
        self.looping_voices.get(&(entity_id, sound_tag)).copied()
    }

    /// Returns the number of entries currently retained in the 128-tick rollback dedup window.
    #[inline]
    pub fn dedup_entry_count(&self) -> usize {
        self.dedup.len()
    }

    /// Returns the highest simulation tick processed so far, if any.
    #[inline]
    pub fn high_water_tick(&self) -> Option<u64> {
        self.high_water_tick
    }

    /// Returns the rollback start tick if the engine is currently reconciling a rollback.
    #[inline]
    pub fn rollback_active_from(&self) -> Option<u64> {
        self.rollback_active_from
    }

    /// Updates the linear volume (`0.0..=2.0`) of `bus` with a `tween_ms` transition.
    pub fn set_bus_volume(&mut self, bus: AudioBus, volume: f32, tween_ms: u64) -> AudioResult<()> {
        self.backend.set_bus_volume(bus, volume, tween_ms)?;
        self.mixer.bus_mut(bus).volume = volume;
        Ok(())
    }

    /// Mutes or unmutes `bus` with a `tween_ms` transition.
    pub fn set_bus_muted(&mut self, bus: AudioBus, muted: bool, tween_ms: u64) -> AudioResult<()> {
        self.backend.set_bus_muted(bus, muted, tween_ms)?;
        self.mixer.bus_mut(bus).muted = muted;
        Ok(())
    }

    /// Updates the world-space [`AudioListener`] pose and dispatches epsilon dirty-checked spatial
    /// updates to active spatial voices.
    pub fn set_listener(&mut self, listener: AudioListener) -> AudioResult<SpatialUpdateReport> {
        self.listener = listener;
        self.refresh_spatial_voices()
    }

    /// Updates the world-space position of a single active spatial voice and dispatches an
    /// epsilon dirty-checked backend update if warranted.
    ///
    /// Returns `true` if a backend update was sent.
    pub fn set_voice_position(&mut self, voice_id: VoiceId, pos: [f32; 3]) -> AudioResult<bool> {
        let Some(voice) = self.active_voices.get_mut(&voice_id) else {
            return Ok(false);
        };
        if !voice.is_spatial {
            return Ok(false);
        }
        voice.source_pos = pos;
        let report = self.refresh_spatial_voices()?;
        Ok(report.sent > 0)
    }

    /// Updates the world-space position of all active spatial voices owned by `entity_id` and
    /// dispatches epsilon dirty-checked backend updates.
    pub fn update_entity_position(
        &mut self,
        entity_id: EntityId,
        pos: [f32; 3],
    ) -> AudioResult<SpatialUpdateReport> {
        for voice in self.active_voices.values_mut() {
            if voice.is_spatial && voice.entity_id == entity_id {
                voice.source_pos = pos;
            }
        }
        self.refresh_spatial_voices()
    }

    /// Marks the engine as entering rollback reconciliation starting from `target_tick`.
    ///
    /// Confirmed voices emitted on ticks `> target_tick` are NOT prematurely cut here so they can
    /// continue playing uninterrupted if re-simulation reproduces them. Call
    /// [`Self::finish_rollback`] or [`Self::scrub_to_tick`] if scrubbing stops before reaching
    /// `high_water_tick`.
    pub fn begin_rollback(&mut self, target_tick: u64) {
        self.rollback_active_from = Some(target_tick);
        self.rollback_reconciled_through = None;
    }

    /// Completes rollback reconciliation at `settled_tick`, first reconciling any un-reconciled
    /// rollback ticks up through `settled_tick` against an empty command set, then immediately
    /// fading out (15 ms) and removing any dedup entries with `tick > settled_tick` AND any
    /// active `LOOPING` voices whose `origin_tick > settled_tick`.
    ///
    /// Returns the number of voices faded out.
    pub fn finish_rollback(&mut self, settled_tick: u64) -> AudioResult<usize> {
        let mut faded = 0;
        if let Some(from) = self.rollback_active_from {
            let gap_start = self
                .rollback_reconciled_through
                .map_or(from, |r| r.saturating_add(1));
            let end_exclusive = settled_tick.saturating_add(1);
            if gap_start < end_exclusive {
                faded += self.reconcile_skipped_tick_range(gap_start, end_exclusive)?;
            }
        }
        faded += self.scrub_to_tick(settled_tick)?;
        Ok(faded)
    }

    /// Scrubs presentation audio timeline state back to `settled_tick`, immediately fading out
    /// (15 ms) all voices originated strictly after `settled_tick` and resetting `high_water_tick`.
    ///
    /// Returns the number of voices faded out.
    pub fn scrub_to_tick(&mut self, settled_tick: u64) -> AudioResult<usize> {
        let faded = match settled_tick.checked_add(1) {
            Some(first_cancelled) => self.cancel_entries_from_tick(first_cancelled)?,
            None => 0,
        };
        if let Some(hw) = self.high_water_tick
            && settled_tick < hw
        {
            self.high_water_tick = Some(settled_tick);
        }
        self.rollback_active_from = None;
        self.rollback_reconciled_through = None;
        Ok(faded)
    }

    /// Scrubs presentation audio timeline state inclusively from `first_cancelled_step_tick`,
    /// immediately fading out (15 ms) all voices and removing all dedup entries originated at
    /// `step_tick >= first_cancelled_step_tick` (including `step_tick == 0` when
    /// `first_cancelled_step_tick == 0`).
    ///
    /// This matches post-step snapshot ticks (e.g., `SimWorld::tick()` / `DesyncRecoveredEvent.tick`)
    /// where `first_cancelled_step_tick` is the next 0-based step tick to execute.
    ///
    /// Returns the number of voices faded out.
    pub fn scrub_from_tick(&mut self, first_cancelled_step_tick: u64) -> AudioResult<usize> {
        let faded = self.cancel_entries_from_tick(first_cancelled_step_tick)?;
        self.high_water_tick = match (
            self.high_water_tick,
            first_cancelled_step_tick.checked_sub(1),
        ) {
            (Some(hw), Some(last_settled)) => Some(hw.min(last_settled)),
            (_, None) | (None, _) => None,
        };
        self.rollback_active_from = None;
        self.rollback_reconciled_through = None;
        Ok(faded)
    }

    /// Immediately fades out (15 ms) and releases all active `LOOPING` voices owned by
    /// `entity_id`.
    ///
    /// Returns the number of looping voices stopped.
    pub fn on_entity_despawn(&mut self, entity_id: EntityId) -> AudioResult<usize> {
        let keys: Vec<(EntityId, AudioSoundTag)> = self
            .looping_voices
            .keys()
            .filter(|(eid, _)| *eid == entity_id)
            .copied()
            .collect();

        let mut stopped = 0;
        let fade = Duration::from_millis(ROLLBACK_FADE_OUT_MS);
        for key in keys {
            if let Some(loop_entry) = self.looping_voices.remove(&key) {
                if self.fade_out_tracked_voice(loop_entry.voice_id, fade)? {
                    stopped += 1;
                    self.stats.stopped_count += 1;
                }
            }
        }
        Ok(stopped)
    }

    /// Processes a single simulation tick's deterministic slice of [`AudioCmd`] events with full
    /// rollback deduplication, decoupled `LOOPING` voice ownership, `-60 dB` pre-submission
    /// culling, and deterministic per-bus voice stealing.
    pub fn process_tick(&mut self, tick: u64, cmds: &[AudioCmd]) -> AudioResult<TickReport> {
        let mut report = TickReport {
            tick,
            ..Default::default()
        };

        // Prune naturally finished voices up front so voice budgets reflect live playback.
        self.prune_finished_voices();

        // Auto-detect rollback when `tick <= high_water_tick` and no rollback is active (or a
        // nested rollback jumps back to/before the last reconciled tick).
        if let Some(hw) = self.high_water_tick
            && tick <= hw
            && (self.rollback_active_from.is_none()
                || self
                    .rollback_reconciled_through
                    .is_some_and(|reconciled| tick <= reconciled))
        {
            self.rollback_active_from = Some(tick);
            self.rollback_reconciled_through = None;
        }

        // 1. Partition commands deterministically into PLAY (with per-tick occurrence_idx) & STOP.
        let mut occurrence_counters: BTreeMap<(EntityId, AudioSoundTag), u16> = BTreeMap::new();
        let mut play_items: Vec<(AudioEventKey, AudioCmd)> = Vec::new();
        let mut present_keys: BTreeSet<AudioEventKey> = BTreeSet::new();
        let mut stop_cmds: Vec<AudioCmd> = Vec::new();

        for &cmd in cmds {
            if cmd.is_stop() {
                stop_cmds.push(cmd);
            } else {
                let tag = AudioSoundTag::new(cmd.sound_handle, cmd.event_id);
                let counter = occurrence_counters.entry((cmd.entity_id, tag)).or_insert(0);
                let occurrence_idx = *counter;
                *counter = counter.saturating_add(1);
                let key = AudioEventKey {
                    tick,
                    entity_id: cmd.entity_id,
                    sound_tag: tag,
                    occurrence_idx,
                };
                present_keys.insert(key);
                play_items.push((key, cmd));
            }
        }

        // 2. Reconcile any skipped intermediate rollback ticks `[gap_start, tick)` against an
        //    empty set, then reconcile previously recorded play keys at `tick`.
        if let Some(from) = self.rollback_active_from {
            let gap_start = self
                .rollback_reconciled_through
                .map_or(from, |r| r.saturating_add(1));
            if gap_start < tick {
                report.cancelled_fade_outs += self.reconcile_skipped_tick_range(gap_start, tick)?;
            }
        }

        let absent_entries = self.dedup.reconcile_tick(tick, &present_keys);
        let fade = Duration::from_millis(ROLLBACK_FADE_OUT_MS);
        for absent in absent_entries {
            if self.cancel_dedup_entry(&absent, fade)? {
                report.cancelled_fade_outs += 1;
                self.stats.cancelled_fade_out_count += 1;
            }
        }
        if self.rollback_active_from.is_some() {
            self.rollback_reconciled_through = Some(tick);
        }

        // 3. Process PLAY commands in deterministic order.
        for (key, cmd) in play_items {
            if self.dedup.contains(&key) {
                report.deduplicated += 1;
                self.stats.deduplicated_count += 1;
                continue;
            }

            let bus = cmd.bus_kind();
            let is_looping = cmd.is_looping();
            let is_spatial = cmd.is_spatial();
            let base_volume = sanitize_volume(cmd.volume);

            // Pre-submission spatial computation & -60 dB culling for non-looping spatial voices.
            let (panning, effective_gain, effective_gain_db) = if is_spatial {
                let spatial = compute_spatial(&self.listener, cmd.pos, base_volume, &self.spatial);
                if !is_looping && !spatial.audible {
                    self.backend
                        .on_voice_culled(cmd.sound_handle, bus, spatial.effective_gain_db);
                    self.dedup.insert(DedupEntry {
                        key,
                        voice_id: None,
                        is_looping,
                        bus,
                    });
                    report.culled += 1;
                    self.stats.culled_count += 1;
                    continue;
                }
                (
                    spatial.panning,
                    spatial.effective_gain,
                    spatial.effective_gain_db,
                )
            } else {
                (0.0, base_volume, crate::bus::linear_to_db(base_volume))
            };

            let Some(clip) = self.sound_bank.get(cmd.sound_handle).cloned() else {
                self.dedup.insert(DedupEntry {
                    key,
                    voice_id: None,
                    is_looping,
                    bus,
                });
                report.missing_sounds += 1;
                self.stats.missing_sound_count += 1;
                continue;
            };

            // If replacing an existing looping voice for `(entity_id, sound_tag)`, fade out old
            // loop over 15 ms before allocating the new one so loops never leak.
            if is_looping {
                let loop_id = (cmd.entity_id, key.sound_tag);
                if let Some(previous_loop) = self.looping_voices.remove(&loop_id) {
                    if self.fade_out_tracked_voice(previous_loop.voice_id, fade)? {
                        report.stopped += 1;
                        self.stats.stopped_count += 1;
                    }
                }
            }

            // Allocate next monotonic VoiceId before enforcing voice cap so steal records know the
            // replacement ID.
            let voice_id = self.allocate_voice_id();

            // Enforce per-bus and master voice budgets via deterministic voice stealing.
            if !self.enforce_voice_caps(bus, voice_id, &mut report)? {
                // Bus cap is 0: record in dedup window and skip playback cleanly.
                self.dedup.insert(DedupEntry {
                    key,
                    voice_id: None,
                    is_looping,
                    bus,
                });
                continue;
            }

            let params = PlayVoiceParams {
                bus,
                sound_handle: cmd.sound_handle,
                gain_linear: effective_gain,
                panning,
                pitch: cmd.pitch,
                looping: is_looping,
                spatial: is_spatial,
            };

            self.backend.play_voice(voice_id, &clip, params)?;

            let active = ActiveVoice {
                voice_id,
                bus,
                origin_tick: tick,
                entity_id: cmd.entity_id,
                sound_tag: key.sound_tag,
                is_looping,
                is_spatial,
                base_volume,
                effective_gain,
                source_pos: cmd.pos,
                last_sent_panning: panning,
                last_sent_gain_db: effective_gain_db,
                last_sent_source_pos: cmd.pos,
            };
            self.active_voices.insert(voice_id, active);

            self.dedup.insert(DedupEntry {
                key,
                voice_id: Some(voice_id),
                is_looping,
                bus,
            });

            if is_looping {
                self.looping_voices.insert(
                    (cmd.entity_id, key.sound_tag),
                    LoopingVoiceEntry {
                        voice_id,
                        origin_tick: tick,
                        dedup_key: key,
                        bus,
                    },
                );
            }

            report.played += 1;
            self.stats.played_count += 1;
        }

        // 4. Process explicit STOP commands (`cmd.is_stop()`).
        for stop in stop_cmds {
            let matching_keys: Vec<(EntityId, AudioSoundTag)> = if stop.event_id == 0 {
                self.looping_voices
                    .keys()
                    .filter(|(eid, tag)| {
                        *eid == stop.entity_id && tag.sound_handle == stop.sound_handle
                    })
                    .copied()
                    .collect()
            } else {
                let target = (
                    stop.entity_id,
                    AudioSoundTag::new(stop.sound_handle, stop.event_id),
                );
                if self.looping_voices.contains_key(&target) {
                    vec![target]
                } else {
                    Vec::new()
                }
            };

            for loop_key in matching_keys {
                if let Some(loop_entry) = self.looping_voices.remove(&loop_key) {
                    if self.fade_out_tracked_voice(loop_entry.voice_id, fade)? {
                        report.stopped += 1;
                        self.stats.stopped_count += 1;
                    }
                }
            }
        }

        // 5. Advance high-water tick and evict expired entries from the 128-tick dedup window.
        //    CRITICAL INVARIANT: Evicting dedup entries NEVER touches `self.looping_voices`!
        let new_high_water = self.high_water_tick.map_or(tick, |prev| prev.max(tick));
        self.high_water_tick = Some(new_high_water);
        if self.rollback_active_from.is_some() && tick >= new_high_water {
            self.rollback_active_from = None;
            self.rollback_reconciled_through = None;
        }

        let evicted = self.dedup.evict_older_than(new_high_water);
        report.evicted_dedup = evicted;
        self.stats.evicted_dedup_count += evicted as u64;

        Ok(report)
    }

    /// Reads the current tick's [`AudioCmd`] events and entity liveness strictly read-only from
    /// `&SimWorld`, updates `listener` and moving spatial loop transforms with epsilon
    /// dirty-checking, stops loops belonging to despawned entities (ignoring [`EntityId::INVALID`]),
    /// and reconciles the tick.
    ///
    /// # Tick Timing Contract
    /// Immediately after `sim.step()` completes tick `T`, `SimClock` has advanced to `T + 1` while
    /// the commands emitted during tick `T` reside in `sim.world().events::<AudioCmd>().iter_current()`.
    /// This method derives the processed tick from the first command's `cmd.tick`, falling back to
    /// `sim.tick()?.saturating_sub(1)` when no audio commands were emitted on the step.
    pub fn process_sim_world(
        &mut self,
        sim: &SimWorld,
        listener: AudioListener,
    ) -> AudioResult<TickReport> {
        let sim_tick = sim.tick()?;
        let world = sim.world();

        // 1. Auto-reap active `LOOPING` voices whose owning entity is no longer alive.
        //    `EntityId::INVALID` (`!is_valid()`) is permitted for global/non-entity music loops.
        let dead_entities: Vec<EntityId> = self
            .looping_voices
            .keys()
            .map(|(eid, _)| *eid)
            .filter(|eid| eid.is_valid() && !world.is_alive(*eid))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let mut despawn_stopped = 0;
        for dead in dead_entities {
            despawn_stopped += self.on_entity_despawn(dead)?;
        }

        // 2. Sync moving entity `GlobalTransform3D` positions onto active spatial looping voices.
        for voice in self.active_voices.values_mut() {
            if voice.is_spatial && voice.is_looping && voice.entity_id.is_valid() {
                if let Ok(Some(global_tf)) = world.get::<GlobalTransform3D>(voice.entity_id) {
                    let pos = [
                        global_tf.cols[3][0],
                        global_tf.cols[3][1],
                        global_tf.cols[3][2],
                    ];
                    if pos[0].is_finite() && pos[1].is_finite() && pos[2].is_finite() {
                        voice.source_pos = pos;
                    }
                }
            }
        }

        // 3. Update listener & emit epsilon dirty-checked spatial updates.
        let spatial_report = self.set_listener(listener)?;

        // 4. Read current-tick AudioCmd events read-only.
        let cmds: Vec<AudioCmd> = world
            .events::<AudioCmd>()?
            .iter_current()
            .copied()
            .collect();

        let tick = cmds
            .first()
            .map(|cmd| cmd.tick)
            .unwrap_or_else(|| sim_tick.saturating_sub(1));

        let mut report = self.process_tick(tick, &cmds)?;
        report.stopped += despawn_stopped;
        report.spatial_updates_sent += spatial_report.sent;
        report.spatial_updates_suppressed += spatial_report.suppressed;
        Ok(report)
    }

    fn allocate_voice_id(&mut self) -> VoiceId {
        let id = VoiceId(self.next_voice_seq);
        self.next_voice_seq = self.next_voice_seq.saturating_add(1);
        id
    }

    fn prune_finished_voices(&mut self) {
        let finished: Vec<VoiceId> = self
            .active_voices
            .keys()
            .copied()
            .filter(|&vid| self.backend.is_voice_finished(vid))
            .collect();

        for vid in finished {
            if let Some(voice) = self.active_voices.remove(&vid) {
                self.backend.cleanup_voice(vid);
                self.dedup.clear_voice_id(vid);
                self.remove_looping_entry_if_matches(&voice);
            }
        }
    }

    fn remove_looping_entry_if_matches(&mut self, voice: &ActiveVoice) {
        if voice.is_looping {
            let key = (voice.entity_id, voice.sound_tag);
            if self
                .looping_voices
                .get(&key)
                .is_some_and(|entry| entry.voice_id == voice.voice_id)
            {
                self.looping_voices.remove(&key);
            }
        }
    }

    fn enforce_voice_caps(
        &mut self,
        bus: AudioBus,
        replacement_id: VoiceId,
        report: &mut TickReport,
    ) -> AudioResult<bool> {
        let bus_cap = self.mixer.bus(bus).max_voices;
        let master_cap = self.mixer.total_voice_cap();
        if bus_cap == 0 || master_cap == 0 {
            return Ok(false);
        }

        // First enforce the target bus's voice budget.
        while self.active_bus_voice_count(bus) >= bus_cap {
            let Some(victim_id) = self.select_steal_victim(Some(bus)) else {
                break;
            };
            self.steal_voice(victim_id, bus, replacement_id, report)?;
        }

        // Then enforce the global master voice budget across all buses.
        while self.active_voices.len() >= master_cap {
            let Some(victim_id) = self.select_steal_victim(None) else {
                break;
            };
            let victim_bus = self
                .active_voices
                .get(&victim_id)
                .map_or(bus, |voice| voice.bus);
            self.steal_voice(victim_id, victim_bus, replacement_id, report)?;
        }

        Ok(true)
    }

    /// Deterministically selects the best voice to steal:
    /// 1. Prefer non-looping voices over looping voices.
    /// 2. Lowest `effective_gain` (`f32::total_cmp` total order).
    /// 3. Oldest `origin_tick` (smallest tick).
    /// 4. Lowest `voice_id` sequence number.
    fn select_steal_victim(&self, bus_filter: Option<AudioBus>) -> Option<VoiceId> {
        self.active_voices
            .values()
            .filter(|voice| bus_filter.is_none_or(|bus| voice.bus == bus))
            .min_by(|a, b| {
                a.is_looping
                    .cmp(&b.is_looping)
                    .then_with(|| a.effective_gain.total_cmp(&b.effective_gain))
                    .then_with(|| a.origin_tick.cmp(&b.origin_tick))
                    .then_with(|| a.voice_id.cmp(&b.voice_id))
            })
            .map(|voice| voice.voice_id)
    }

    fn steal_voice(
        &mut self,
        victim_id: VoiceId,
        bus: AudioBus,
        replacement_id: VoiceId,
        report: &mut TickReport,
    ) -> AudioResult<()> {
        if let Some(victim) = self.active_voices.remove(&victim_id) {
            self.dedup.clear_voice_id(victim_id);
            self.remove_looping_entry_if_matches(&victim);
            self.backend.stop_voice(victim_id)?;
            self.backend.cleanup_voice(victim_id);
            self.backend.on_voice_stolen(victim_id, bus, replacement_id);
            report.stolen += 1;
            self.stats.stolen_count += 1;
        }
        Ok(())
    }

    fn cancel_dedup_entry(&mut self, entry: &DedupEntry, fade: Duration) -> AudioResult<bool> {
        let mut faded = false;

        // If this dedup record originated an active LOOPING voice, remove it from the looping
        // ownership table and fade it out.
        let loop_key = (entry.key.entity_id, entry.key.sound_tag);
        if self
            .looping_voices
            .get(&loop_key)
            .is_some_and(|loop_entry| loop_entry.dedup_key == entry.key)
            && let Some(loop_entry) = self.looping_voices.remove(&loop_key)
            && self.fade_out_tracked_voice(loop_entry.voice_id, fade)?
        {
            faded = true;
        }

        if let Some(voice_id) = entry.voice_id
            && self.fade_out_tracked_voice(voice_id, fade)?
        {
            faded = true;
        }
        Ok(faded)
    }

    fn cancel_looping_voices_where(
        &mut self,
        fade: Duration,
        predicate: impl Fn(&LoopingVoiceEntry) -> bool,
    ) -> AudioResult<usize> {
        let stale_loop_keys: Vec<(EntityId, AudioSoundTag)> = self
            .looping_voices
            .iter()
            .filter(|(_, entry)| predicate(entry))
            .map(|(k, _)| *k)
            .collect();

        let mut cancelled = 0;
        for key in stale_loop_keys {
            if let Some(loop_entry) = self.looping_voices.remove(&key)
                && self.fade_out_tracked_voice(loop_entry.voice_id, fade)?
            {
                cancelled += 1;
                self.stats.cancelled_fade_out_count += 1;
            }
        }
        Ok(cancelled)
    }

    fn reconcile_skipped_tick_range(
        &mut self,
        start_inclusive: u64,
        end_exclusive: u64,
    ) -> AudioResult<usize> {
        if start_inclusive >= end_exclusive {
            return Ok(0);
        }

        let fade = Duration::from_millis(ROLLBACK_FADE_OUT_MS);
        let empty = BTreeSet::new();
        let mut cancelled = 0;

        let skipped_ticks = self.dedup.ticks_in_range(start_inclusive, end_exclusive);
        for skipped_tick in skipped_ticks {
            let absent_entries = self.dedup.reconcile_tick(skipped_tick, &empty);
            for absent in absent_entries {
                if self.cancel_dedup_entry(&absent, fade)? {
                    cancelled += 1;
                    self.stats.cancelled_fade_out_count += 1;
                }
            }
        }

        // Also fade out any active LOOPING voices whose `origin_tick` falls within the skipped
        // range `[start_inclusive, end_exclusive)` (covers loops whose dedup entry was evicted).
        cancelled += self.cancel_looping_voices_where(fade, |entry| {
            entry.origin_tick >= start_inclusive && entry.origin_tick < end_exclusive
        })?;

        Ok(cancelled)
    }

    fn cancel_entries_from_tick(&mut self, first_cancelled_step_tick: u64) -> AudioResult<usize> {
        let fade = Duration::from_millis(ROLLBACK_FADE_OUT_MS);
        let mut faded_count = 0;

        let drained_dedup = self.dedup.drain_from_tick(first_cancelled_step_tick);
        for entry in drained_dedup {
            if self.cancel_dedup_entry(&entry, fade)? {
                faded_count += 1;
                self.stats.cancelled_fade_out_count += 1;
            }
        }

        // Also fade out any active LOOPING voices whose origin_tick >= first_cancelled_step_tick
        // (even if their dedup record was already evicted or cleared).
        faded_count += self.cancel_looping_voices_where(fade, |entry| {
            entry.origin_tick >= first_cancelled_step_tick
        })?;

        // Finally, fade out any remaining active non-looping voices whose
        // origin_tick >= first_cancelled_step_tick (e.g., if dedup entries were evicted).
        let stale_voice_ids: Vec<VoiceId> = self
            .active_voices
            .values()
            .filter(|voice| voice.origin_tick >= first_cancelled_step_tick)
            .map(|voice| voice.voice_id)
            .collect();
        for voice_id in stale_voice_ids {
            if self.fade_out_tracked_voice(voice_id, fade)? {
                faded_count += 1;
                self.stats.cancelled_fade_out_count += 1;
            }
        }

        Ok(faded_count)
    }

    fn fade_out_tracked_voice(&mut self, voice_id: VoiceId, fade: Duration) -> AudioResult<bool> {
        if self.active_voices.remove(&voice_id).is_some() {
            self.dedup.clear_voice_id(voice_id);
            self.backend.fade_out_voice(voice_id, fade)?;
            self.backend.cleanup_voice(voice_id);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn refresh_spatial_voices(&mut self) -> AudioResult<SpatialUpdateReport> {
        self.prune_finished_voices();

        let listener_moved = listener_changed_beyond(
            &self.last_applied_listener,
            &self.listener,
            self.spatial.transform_epsilon,
        );

        let mut report = SpatialUpdateReport::default();
        let basis = self.listener.basis();

        for voice in self.active_voices.values_mut() {
            if !voice.is_spatial {
                continue;
            }
            let source_moved = pos_changed_beyond(
                voice.last_sent_source_pos,
                voice.source_pos,
                self.spatial.transform_epsilon,
            );
            if !listener_moved && !source_moved {
                report.suppressed += 1;
                self.stats.spatial_updates_suppressed += 1;
                continue;
            }

            let res = crate::spatial::compute_spatial_with_basis(
                &basis,
                voice.source_pos,
                voice.base_volume,
                &self.spatial,
            );
            voice.effective_gain = res.effective_gain;

            if spatial_params_changed_beyond(
                voice.last_sent_panning,
                voice.last_sent_gain_db,
                res.panning,
                res.effective_gain_db,
                &self.spatial,
            ) {
                self.backend
                    .update_spatial(voice.voice_id, res.panning, res.effective_gain)?;
                voice.last_sent_panning = res.panning;
                voice.last_sent_gain_db = res.effective_gain_db;
                voice.last_sent_source_pos = voice.source_pos;
                report.sent += 1;
                self.stats.spatial_updates_sent += 1;
            } else {
                report.suppressed += 1;
                self.stats.spatial_updates_suppressed += 1;
            }
        }

        if listener_moved {
            self.last_applied_listener = self.listener;
        }

        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use tethys_assets::CANONICAL_AUDIO_SAMPLE_RATE;
    use tethys_core::Handle;
    use tethys_sim::SoundTag;

    use super::*;
    use crate::backend::{AudioAction, KiraAudioBackend, RecordingAudioBackend};
    use crate::bus::BusConfig;

    fn ent(index: u32) -> EntityId {
        EntityId {
            index,
            generation: 1,
        }
    }

    fn snd(index: u32) -> Handle<SoundTag> {
        Handle::new(index, 1).expect("valid handle")
    }

    fn recording_engine(
        mixer: MixerConfig,
        spatial: SpatialConfig,
    ) -> AudioEngine<RecordingAudioBackend> {
        let backend = RecordingAudioBackend::new(&mixer);
        let mut engine = AudioEngine::new(backend, mixer, spatial).expect("audio engine");
        for idx in 1..=8 {
            engine
                .sound_bank_mut()
                .insert_constant_tone(
                    snd(idx),
                    CANONICAL_AUDIO_SAMPLE_RATE,
                    [0.5, 0.5],
                    4800,
                    None,
                )
                .expect("insert clip");
        }
        engine
    }

    #[test]
    fn rollback_dedup_confirms_identical_and_fades_out_absent_over_15ms() {
        let mut engine = recording_engine(MixerConfig::default(), SpatialConfig::default());
        let e1 = ent(1);
        let s1 = snd(1);
        let s2 = snd(2);

        // Tick 10 emits TWO identical commands (occurrence 0 & 1) + one distinct command.
        let t10_cmds = [
            AudioCmd::spatial(10, e1, 7, s1, [2.0, 0.0, 0.0], 0.9, 1.0),
            AudioCmd::spatial(10, e1, 7, s1, [2.0, 0.0, 0.0], 0.9, 1.0),
            AudioCmd::ui(10, e1, 8, s2, 0.7, 1.0),
        ];
        let r10 = engine.process_tick(10, &t10_cmds).expect("tick 10");
        assert_eq!(r10.played, 3);
        assert_eq!(r10.deduplicated, 0);

        // Tick 11 emits one command.
        let t11_cmds = [AudioCmd::ui(11, e1, 9, s2, 0.8, 1.0)];
        let r11 = engine.process_tick(11, &t11_cmds).expect("tick 11");
        assert_eq!(r11.played, 1);

        engine.backend_mut().clear_actions();

        // Rollback to tick 10: re-emit only ONE occurrence of s1 (drop occurrence 1) and keep s2.
        engine.begin_rollback(10);
        let r10_replay = engine
            .process_tick(10, &[t10_cmds[0], t10_cmds[2]])
            .expect("replay tick 10");
        assert_eq!(r10_replay.played, 0);
        assert_eq!(r10_replay.deduplicated, 2);
        assert_eq!(r10_replay.cancelled_fade_outs, 1);

        // Confirm ONLY occurrence 1 (VoiceId(2)) received a 15ms FadeOut; tick 11 (VoiceId(4))
        // was NOT prematurely cut!
        assert_eq!(
            engine.backend().actions(),
            &[AudioAction::FadeOut {
                voice_id: VoiceId(2),
                duration_ms: 15
            }]
        );

        engine.backend_mut().clear_actions();

        // Now finish_rollback at settled_tick = 10 -> tick 11 (VoiceId(4)) fades out over 15 ms.
        let faded = engine.finish_rollback(10).expect("finish rollback");
        assert_eq!(faded, 1);
        assert_eq!(
            engine.backend().actions(),
            &[AudioAction::FadeOut {
                voice_id: VoiceId(4),
                duration_ms: 15
            }]
        );
        assert_eq!(engine.high_water_tick(), Some(10));
    }

    #[test]
    fn decoupled_looping_survives_past_128_ticks_and_stops_on_stop_or_despawn() {
        let mut engine = recording_engine(MixerConfig::default(), SpatialConfig::default());
        let e1 = ent(1);
        let e2 = ent(2);
        let s_engine = snd(1);
        let s_music = snd(2);

        // Tick 0: start entity loop (e1), entity loop (e2), and global music loop (INVALID entity).
        let start_cmds = [
            AudioCmd::spatial(0, e1, 100, s_engine, [1.0, 0.0, 0.0], 0.8, 1.0).with_looping(true),
            AudioCmd::spatial(0, e2, 101, s_engine, [2.0, 0.0, 0.0], 0.8, 1.0).with_looping(true),
            AudioCmd::music(0, EntityId::INVALID, 200, s_music, 0.6, 1.0, true),
        ];
        let r0 = engine.process_tick(0, &start_cmds).expect("tick 0");
        assert_eq!(r0.played, 3);
        assert_eq!(engine.active_looping_count(), 3);

        // Advance 200 ticks (well past the 128-tick dedup window!) -> dedup evicts tick 0,
        // while ALL THREE looping voices remain alive and untouched!
        for tick in 1..=200 {
            engine.process_tick(tick, &[]).expect("empty tick");
        }
        assert_eq!(engine.dedup_entry_count(), 0);
        assert_eq!(engine.active_looping_count(), 3);
        assert_eq!(engine.active_voice_count(), 3);

        engine.backend_mut().clear_actions();

        // Explicit STOP for e1 at tick 201 fades out ONLY e1's loop over 15 ms.
        let stop_e1 = AudioCmd::stop(201, e1, 100, s_engine, AudioBus::Sfx);
        let r201 = engine.process_tick(201, &[stop_e1]).expect("stop tick");
        assert_eq!(r201.stopped, 1);
        assert_eq!(engine.active_looping_count(), 2);
        assert_eq!(
            engine.backend().actions(),
            &[AudioAction::FadeOut {
                voice_id: VoiceId(1),
                duration_ms: 15
            }]
        );

        engine.backend_mut().clear_actions();

        // Entity despawn for e2 fades out e2's loop over 15 ms; global music loop survives!
        let despawned = engine.on_entity_despawn(e2).expect("despawn e2");
        assert_eq!(despawned, 1);
        assert_eq!(engine.active_looping_count(), 1);
        assert_eq!(
            engine.backend().actions(),
            &[AudioAction::FadeOut {
                voice_id: VoiceId(2),
                duration_ms: 15
            }]
        );
    }

    #[test]
    fn voice_stealing_under_5x_burst_on_both_recording_and_kira_backends() {
        let mixer = MixerConfig {
            sfx: BusConfig::new(1.0, false, 8),
            master: BusConfig::new(1.0, false, 32),
            ..Default::default()
        };

        // 1. Recording backend: burst 40 (5x cap of 8) SFX sounds in a single tick.
        let mut rec_engine = recording_engine(mixer.clone(), SpatialConfig::default());
        let mut cmds = Vec::new();
        for i in 0..40_u32 {
            // Varying volumes so deterministic quietest-first stealing is exercised.
            let vol = 0.2 + (i % 5) as f32 * 0.2;
            cmds.push(AudioCmd::spatial(
                0,
                ent(i + 1),
                i,
                snd(1),
                [1.0, 0.0, 0.0],
                vol,
                1.0,
            ));
        }
        let report = rec_engine.process_tick(0, &cmds).expect("burst tick");
        assert_eq!(report.played, 40);
        assert_eq!(report.stolen, 32);
        assert_eq!(rec_engine.active_bus_voice_count(AudioBus::Sfx), 8);

        // 2. Real Kira offline backend: identical 5x burst never hits SoundLimitReached or panics!
        let kira_backend =
            KiraAudioBackend::new_mock(CANONICAL_AUDIO_SAMPLE_RATE, &mixer).expect("kira mock");
        let mut kira_engine =
            AudioEngine::new(kira_backend, mixer, SpatialConfig::default()).expect("kira engine");
        kira_engine
            .sound_bank_mut()
            .insert_constant_tone(snd(1), CANONICAL_AUDIO_SAMPLE_RATE, [0.2, 0.2], 4800, None)
            .expect("insert tone");
        let kira_report = kira_engine
            .process_tick(0, &cmds)
            .expect("kira burst must not overflow queue");
        assert_eq!(kira_report.played, 40);
        assert_eq!(kira_report.stolen, 32);
        assert_eq!(kira_engine.active_bus_voice_count(AudioBus::Sfx), 8);

        let frames = kira_engine.backend_mut().process_frames(256);
        assert!(
            frames
                .iter()
                .any(|&[l, r]| l.abs() > 0.01 || r.abs() > 0.01)
        );
    }

    #[test]
    fn spatial_culling_and_epsilon_dirty_check_suppression() {
        let mut engine = recording_engine(MixerConfig::default(), SpatialConfig::default());

        // Far-away spatial one-shot (> 50 m max_distance -> -inf dB) is culled pre-submission!
        let culled_cmd = AudioCmd::spatial(0, ent(1), 1, snd(1), [80.0, 0.0, 0.0], 1.0, 1.0);
        // Audible nearby spatial voice at +5 m on +X.
        let near_cmd =
            AudioCmd::spatial(0, ent(2), 2, snd(1), [5.0, 0.0, 0.0], 1.0, 1.0).with_looping(true);

        let r0 = engine
            .process_tick(0, &[culled_cmd, near_cmd])
            .expect("tick 0");
        assert_eq!(r0.culled, 1);
        assert_eq!(r0.played, 1);
        assert_eq!(engine.active_voice_count(), 1);
        assert!(
            engine
                .backend()
                .actions()
                .iter()
                .any(|a| matches!(a, AudioAction::Culled { .. }))
        );

        engine.backend_mut().clear_actions();

        // Tiny sub-epsilon listener jitter (1e-5 < 1e-4) -> suppressed, ZERO backend updates!
        let jitter = AudioListener {
            position: [1e-5, 0.0, 0.0],
            ..AudioListener::default()
        };
        let u1 = engine.set_listener(jitter).expect("jitter");
        assert_eq!(u1.sent, 0);
        assert_eq!(u1.suppressed, 1);
        assert!(engine.backend().actions().is_empty());

        // Meaningful movement -> emits exactly one UpdateSpatial!
        let moved = AudioListener {
            position: [3.0, 0.0, 0.0],
            ..AudioListener::default()
        };
        let u2 = engine.set_listener(moved).expect("moved");
        assert_eq!(u2.sent, 1);
        assert_eq!(engine.backend().actions().len(), 1);
        assert!(matches!(
            engine.backend().actions()[0],
            AudioAction::UpdateSpatial { .. }
        ));
    }

    #[test]
    fn process_sim_world_readonly_auto_despawn_and_global_loop_survival() {
        use tethys_sim::SimPhase;

        let mut sim = SimWorld::builder().seed(7).build().expect("sim");
        let e_actor = sim.world_mut().spawn();
        let s_loop = snd(1);
        let s_music = snd(2);

        let mut engine = recording_engine(MixerConfig::default(), SpatialConfig::default());

        // Step tick 0 -> 1, emitting an entity loop + a global music loop during SnapshotAndEmit.
        sim.step_with_phase_hook(|phase, world, _, _| {
            if phase == SimPhase::SnapshotAndEmit {
                world.send_event(
                    AudioCmd::spatial(0, e_actor, 10, s_loop, [2.0, 0.0, 0.0], 0.9, 1.0)
                        .with_looping(true),
                )?;
                world.send_event(AudioCmd::music(
                    0,
                    EntityId::INVALID,
                    20,
                    s_music,
                    0.7,
                    1.0,
                    true,
                ))?;
            }
            Ok(())
        })
        .expect("step tick 0");

        let r0 = engine
            .process_sim_world(&sim, AudioListener::default())
            .expect("process sim tick 0");
        assert_eq!(r0.tick, 0);
        assert_eq!(r0.played, 2);
        assert_eq!(engine.active_looping_count(), 2);

        // Despawn actor entity and step simulation (tick 1 -> 2) -> actor loop auto-fades out over
        // 15 ms, while global music loop (EntityId::INVALID) stays alive!
        sim.world_mut().despawn(e_actor).expect("despawn actor");
        sim.step().expect("step tick 1");

        engine.backend_mut().clear_actions();
        let r1 = engine
            .process_sim_world(&sim, AudioListener::default())
            .expect("process sim tick 1");
        assert_eq!(r1.tick, 1);
        assert_eq!(r1.stopped, 1);
        assert_eq!(engine.active_looping_count(), 1);
        assert_eq!(
            engine.backend().actions(),
            &[AudioAction::FadeOut {
                voice_id: VoiceId(1),
                duration_ms: 15
            }]
        );
    }

    #[test]
    fn process_sim_world_checkpoint_rollback_cancels_mispredicted_sound() {
        use tethys_sim::SimPhase;

        let mut sim = SimWorld::builder().seed(99).build().expect("sim");
        let e1 = sim.world_mut().spawn();
        let s1 = snd(1);
        let s2 = snd(2);
        let mut engine = recording_engine(MixerConfig::default(), SpatialConfig::default());

        // Capture checkpoint before tick 0.
        sim.capture_checkpoint(0).expect("checkpoint 0");

        // Predicted pass: tick 0 emits s1 (confirmed) and s2 (mispredicted).
        sim.step_with_phase_hook(|phase, world, _, _| {
            if phase == SimPhase::SnapshotAndEmit {
                world.send_event(AudioCmd::ui(0, e1, 1, s1, 0.8, 1.0))?;
                world.send_event(AudioCmd::ui(0, e1, 2, s2, 0.8, 1.0))?;
            }
            Ok(())
        })
        .expect("predicted step 0");
        let r0 = engine
            .process_sim_world(&sim, AudioListener::default())
            .expect("process predicted tick 0");
        assert_eq!(r0.played, 2);

        // Rollback SimWorld to checkpoint 0 and re-step tick 0 emitting ONLY s1.
        sim.restore_checkpoint(0).expect("restore checkpoint 0");
        engine.backend_mut().clear_actions();
        sim.step_with_phase_hook(|phase, world, _, _| {
            if phase == SimPhase::SnapshotAndEmit {
                world.send_event(AudioCmd::ui(0, e1, 1, s1, 0.8, 1.0))?;
            }
            Ok(())
        })
        .expect("authoritative step 0");
        let r0_auth = engine
            .process_sim_world(&sim, AudioListener::default())
            .expect("process authoritative tick 0");
        assert_eq!(r0_auth.played, 0);
        assert_eq!(r0_auth.deduplicated, 1);
        assert_eq!(r0_auth.cancelled_fade_outs, 1);
        assert_eq!(
            engine.backend().actions(),
            &[AudioAction::FadeOut {
                voice_id: VoiceId(2),
                duration_ms: 15
            }]
        );
    }

    #[test]
    fn multi_tick_rollback_reconciles_skipped_intermediate_ticks() {
        let mut engine = recording_engine(MixerConfig::default(), SpatialConfig::default());
        let e1 = ent(1);
        let e2 = ent(2);
        let s_oneshot = snd(1);
        let s_loop = snd(2);

        // Advance to tick 50.
        engine.process_tick(50, &[]).expect("tick 50");

        // Predict BOTH a one-shot and a LOOPING sound at tick 51.
        let t51_cmds = [
            AudioCmd::ui(51, e1, 10, s_oneshot, 0.8, 1.0),
            AudioCmd::spatial(51, e2, 11, s_loop, [2.0, 0.0, 0.0], 0.9, 1.0).with_looping(true),
        ];
        let r51 = engine.process_tick(51, &t51_cmds).expect("tick 51");
        assert_eq!(r51.played, 2);
        assert_eq!(engine.active_looping_count(), 1);
        assert_eq!(engine.active_voice_count(), 2);

        // Advance through tick 60.
        for tick in 52..=60 {
            engine.process_tick(tick, &[]).expect("advance tick");
        }
        assert_eq!(engine.high_water_tick(), Some(60));

        engine.backend_mut().clear_actions();

        // Rollback to tick 50, skip intermediate ticks 51..=54, and process tick 55 + finish at 55.
        engine.begin_rollback(50);
        let r55 = engine.process_tick(55, &[]).expect("process tick 55");
        let finished_faded = engine.finish_rollback(55).expect("finish rollback 55");

        assert_eq!(r55.cancelled_fade_outs, 2);
        assert_eq!(finished_faded, 0);
        assert_eq!(engine.active_looping_count(), 0);
        assert_eq!(engine.active_voice_count(), 0);
        assert_eq!(
            engine.backend().actions(),
            &[
                AudioAction::FadeOut {
                    voice_id: VoiceId(1),
                    duration_ms: 15,
                },
                AudioAction::FadeOut {
                    voice_id: VoiceId(2),
                    duration_ms: 15,
                },
            ]
        );
    }

    #[test]
    fn fade_out_releases_backend_handle_while_completing_15ms_dsp_decay() {
        let mixer = MixerConfig::default();
        let backend =
            KiraAudioBackend::new_mock(CANONICAL_AUDIO_SAMPLE_RATE, &mixer).expect("mock kira");
        let mut engine =
            AudioEngine::new(backend, mixer, SpatialConfig::default()).expect("kira engine");
        let s_tone = snd(1);
        engine
            .sound_bank_mut()
            .insert_constant_tone(
                s_tone,
                CANONICAL_AUDIO_SAMPLE_RATE,
                [0.8, 0.8],
                48_000,
                None,
            )
            .expect("insert tone");

        let e1 = ent(1);
        let play_cmd = AudioCmd::music(1, e1, 100, s_tone, 1.0, 1.0, true);
        let r1 = engine.process_tick(1, &[play_cmd]).expect("play tick 1");
        assert_eq!(r1.played, 1);
        assert_eq!(engine.backend().tracked_voice_count(), 1);

        // Render initial steady-state frames and confirm audible tone.
        let steady = engine.backend_mut().process_frames(256);
        let steady_amp = steady[200][0].abs();
        assert!(steady_amp > 0.3, "expected steady tone, got {steady_amp}");

        // Trigger 15 ms fade-out via rollback cancellation of tick 1.
        engine.begin_rollback(1);
        let r1_cancel = engine.process_tick(1, &[]).expect("cancel tick 1");
        assert_eq!(r1_cancel.cancelled_fade_outs, 1);

        // Backend handle MUST be released immediately without leaking in `self.voices`.
        assert_eq!(engine.backend().tracked_voice_count(), 0);
        assert_eq!(engine.active_voice_count(), 0);
        assert_eq!(engine.active_looping_count(), 0);

        // Step 48 kHz MockBackend frames across 15 ms (720 frames) plus a short post-fade tail:
        // verify audio starts audible, decays smoothly across the 720-frame ramp, and reaches
        // silence (~0.0) after 15 ms.
        let fade_frames = engine.backend_mut().process_frames(720);
        let post_fade = engine.backend_mut().process_frames(128);

        let early = fade_frames[64][0].abs();
        let mid = fade_frames[360][0].abs();
        let tail = post_fade[64][0].abs();

        assert!(
            early > 0.2,
            "expected signal still audible at start of 15ms fade, got {early}"
        );
        assert!(
            early > mid && mid > tail,
            "expected monotonic 15ms DSP decay: early={early}, mid={mid}, tail={tail}"
        );
        assert!(
            tail < 1e-5,
            "expected silence (~0.0) after 15ms fade-out, got {tail}"
        );
    }

    #[test]
    fn culled_sound_is_deduplicated_on_rollback_even_after_listener_moves_closer() {
        let mut engine = recording_engine(MixerConfig::default(), SpatialConfig::default());
        let e1 = ent(1);
        let s1 = snd(1);

        // Emit a distant spatial one-shot at tick 10 (beyond 50 m max_distance -> culled at -60 dB).
        let distant_cmd = AudioCmd::spatial(10, e1, 42, s1, [80.0, 0.0, 0.0], 1.0, 1.0);
        let r10 = engine.process_tick(10, &[distant_cmd]).expect("tick 10");
        assert_eq!(r10.culled, 1);
        assert_eq!(r10.played, 0);
        assert_eq!(engine.stats().culled_count, 1);
        assert_eq!(engine.dedup_entry_count(), 1);

        // Move listener right next to the source position so it WOULD be loud if re-evaluated.
        engine
            .set_listener(AudioListener {
                position: [79.5, 0.0, 0.0],
                ..AudioListener::default()
            })
            .expect("move listener closer");

        engine.backend_mut().clear_actions();

        // Roll back to tick 9 and replay tick 10 with the same command: must deduplicate without
        // emitting any late Play action!
        engine.begin_rollback(9);
        engine.process_tick(9, &[]).expect("replay tick 9");
        let r10_replay = engine
            .process_tick(10, &[distant_cmd])
            .expect("replay tick 10");

        assert_eq!(r10_replay.played, 0);
        assert_eq!(r10_replay.deduplicated, 1);
        assert!(engine.stats().deduplicated_count >= 1);
        assert!(
            !engine
                .backend()
                .actions()
                .iter()
                .any(|a| matches!(a, AudioAction::Play { .. })),
            "expected ZERO Play actions on rollback replay of culled sound, got {:?}",
            engine.backend().actions()
        );

        // Also verify that if a subsequent rollback drops the culled command, reconciliation
        // removes the voice_id=None entry cleanly without emitting a spurious FadeOut.
        engine.backend_mut().clear_actions();
        engine.begin_rollback(10);
        let r10_absent = engine.process_tick(10, &[]).expect("absent tick 10");
        assert_eq!(r10_absent.cancelled_fade_outs, 0);
        assert_eq!(engine.dedup_entry_count(), 0);
        assert!(engine.backend().actions().is_empty());
    }
}
