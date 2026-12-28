//! Rollback-safe 128-tick audio event deduplication keys and sliding-window registry.
//!
//! Keys are uniquely identified by `(tick, entity_id, sound_tag, occurrence_idx)` rather than
//! `AUDIO_CMD_EVENT_ID`, allowing multiple distinct or identical sounds emitted by the same entity
//! on the same tick to play and deduplicate independently across rollbacks.

use std::collections::{BTreeMap, BTreeSet};

use tethys_core::Handle;
use tethys_ecs::EntityId;
use tethys_sim::{AudioBus, SoundTag};

/// Sliding rollback deduplication window length in simulation ticks (`128` ticks).
pub const ROLLBACK_WINDOW_TICKS: u64 = 128;

/// Standard anti-click fade-out duration in milliseconds (`15 ms`) applied when cancelling
/// rolled-back, stopped, or despawned voices.
pub const ROLLBACK_FADE_OUT_MS: u64 = 15;

/// Composite sound identity combining the typed asset handle and application-defined `event_id`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct AudioSoundTag {
    /// Typed sound asset handle from [`tethys_sim::AudioCmd::sound_handle`].
    pub sound_handle: Handle<SoundTag>,
    /// Application-defined audio event identifier from [`tethys_sim::AudioCmd::event_id`].
    pub event_id: u32,
}

impl AudioSoundTag {
    /// Constructs an [`AudioSoundTag`] from `sound_handle` and `event_id`.
    #[inline]
    pub const fn new(sound_handle: Handle<SoundTag>, event_id: u32) -> Self {
        Self {
            sound_handle,
            event_id,
        }
    }
}

/// Canonical deterministic deduplication key for a single simulation audio play event.
///
/// The `occurrence_idx` disambiguates multiple emissions of the exact same `(entity_id, sound_tag)`
/// within the same simulation `tick`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct AudioEventKey {
    /// Simulation tick on which the play command occurred.
    pub tick: u64,
    /// ECS entity that emitted the command (may be [`EntityId::INVALID`] for global sounds).
    pub entity_id: EntityId,
    /// Composite sound asset handle + application event ID.
    pub sound_tag: AudioSoundTag,
    /// Deterministic per-tick occurrence counter for identical `(entity_id, sound_tag)` pairs.
    pub occurrence_idx: u16,
}

/// Monotonic instance-local identifier assigned to each active voice spawned on an audio backend.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct VoiceId(pub u64);

/// Recorded play event stored inside [`DedupRegistry`] for rollback reconciliation.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DedupEntry {
    /// Deduplication key for the recorded play command.
    pub key: AudioEventKey,
    /// Active backend voice handle, or `None` if the voice has finished or been stolen.
    pub voice_id: Option<VoiceId>,
    /// Whether this command originated a `LOOPING` voice.
    pub is_looping: bool,
    /// Logical mixing bus targeted by the command.
    pub bus: AudioBus,
}

/// Deterministic sliding-window registry storing played [`AudioEventKey`] entries across the last
/// [`ROLLBACK_WINDOW_TICKS`] ticks.
///
/// **Invariant**: Evicting ticks older than the sliding window removes only dedup records and
/// NEVER owns or stops long-running `LOOPING` voices (which live in a separate decoupled table on
/// [`crate::AudioEngine`]).
#[derive(Clone, Debug)]
pub struct DedupRegistry {
    entries_by_tick: BTreeMap<u64, BTreeMap<AudioEventKey, DedupEntry>>,
    window_ticks: u64,
}

impl Default for DedupRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DedupRegistry {
    /// Creates an empty [`DedupRegistry`] with the canonical [`ROLLBACK_WINDOW_TICKS`] (`128`)
    /// window size.
    #[inline]
    pub fn new() -> Self {
        Self::with_window_ticks(ROLLBACK_WINDOW_TICKS)
    }

    /// Creates an empty [`DedupRegistry`] with an explicit sliding window size (clamped to `>= 1`).
    #[inline]
    pub fn with_window_ticks(window_ticks: u64) -> Self {
        Self {
            entries_by_tick: BTreeMap::new(),
            window_ticks: window_ticks.max(1),
        }
    }

    /// Returns the configured rollback window length in ticks.
    #[inline]
    pub const fn window_ticks(&self) -> u64 {
        self.window_ticks
    }

    /// Returns `true` if `key` is currently recorded in the dedup window.
    #[inline]
    pub fn contains(&self, key: &AudioEventKey) -> bool {
        self.entries_by_tick
            .get(&key.tick)
            .is_some_and(|bucket| bucket.contains_key(key))
    }

    /// Looks up a recorded [`DedupEntry`] by `key`.
    #[inline]
    pub fn get(&self, key: &AudioEventKey) -> Option<&DedupEntry> {
        self.entries_by_tick
            .get(&key.tick)
            .and_then(|bucket| bucket.get(key))
    }

    /// Inserts or replaces a [`DedupEntry`] in its tick bucket.
    pub fn insert(&mut self, entry: DedupEntry) {
        self.entries_by_tick
            .entry(entry.key.tick)
            .or_default()
            .insert(entry.key, entry);
    }

    /// Removes a specific [`AudioEventKey`] from the registry, pruning its tick bucket if empty.
    pub fn remove(&mut self, key: &AudioEventKey) -> Option<DedupEntry> {
        let mut remove_bucket = false;
        let removed = if let Some(bucket) = self.entries_by_tick.get_mut(&key.tick) {
            let entry = bucket.remove(key);
            remove_bucket = bucket.is_empty();
            entry
        } else {
            None
        };
        if remove_bucket {
            self.entries_by_tick.remove(&key.tick);
        }
        removed
    }

    /// Returns all distinct simulation ticks currently retained in the registry within the
    /// half-open range `[start_inclusive, end_exclusive)` in ascending order.
    pub fn ticks_in_range(&self, start_inclusive: u64, end_exclusive: u64) -> Vec<u64> {
        if start_inclusive >= end_exclusive {
            return Vec::new();
        }
        self.entries_by_tick
            .range(start_inclusive..end_exclusive)
            .map(|(&tick, _)| tick)
            .collect()
    }

    /// Reconciles all previously recorded entries at `tick` against the set of `present_keys`
    /// emitted on the new simulation pass for `tick`.
    ///
    /// Returns every previously recorded entry at `tick` that is **absent** from `present_keys`
    /// (in deterministic [`AudioEventKey`] order) and removes those absent entries from the
    /// registry. Entries present in `present_keys` remain untouched.
    pub fn reconcile_tick(
        &mut self,
        tick: u64,
        present_keys: &BTreeSet<AudioEventKey>,
    ) -> Vec<DedupEntry> {
        let mut absent = Vec::new();
        let mut remove_bucket = false;
        if let Some(bucket) = self.entries_by_tick.get_mut(&tick) {
            let missing_keys: Vec<AudioEventKey> = bucket
                .keys()
                .filter(|key| !present_keys.contains(key))
                .copied()
                .collect();
            for key in missing_keys {
                if let Some(entry) = bucket.remove(&key) {
                    absent.push(entry);
                }
            }
            remove_bucket = bucket.is_empty();
        }
        if remove_bucket {
            self.entries_by_tick.remove(&tick);
        }
        absent
    }

    /// Removes and returns all recorded entries at or after `first_cancelled_tick`
    /// (`entry.tick >= first_cancelled_tick`) in deterministic `(tick, key)` order.
    pub fn drain_from_tick(&mut self, first_cancelled_tick: u64) -> Vec<DedupEntry> {
        self.entries_by_tick
            .split_off(&first_cancelled_tick)
            .into_values()
            .flat_map(BTreeMap::into_values)
            .collect()
    }

    /// Removes and returns all recorded entries strictly after `settled_tick` (`entry.tick >
    /// settled_tick`) in deterministic `(tick, key)` order.
    pub fn drain_after_tick(&mut self, settled_tick: u64) -> Vec<DedupEntry> {
        let Some(split_tick) = settled_tick.checked_add(1) else {
            return Vec::new();
        };
        self.drain_from_tick(split_tick)
    }

    /// Evicts all tick buckets where `tick + window_ticks <= high_water_tick`.
    ///
    /// Returns the total number of evicted [`DedupEntry`] records.
    pub fn evict_older_than(&mut self, high_water_tick: u64) -> usize {
        if high_water_tick < self.window_ticks {
            return 0;
        }
        let min_keep_tick = high_water_tick - self.window_ticks + 1;
        let kept = self.entries_by_tick.split_off(&min_keep_tick);
        let evicted = core::mem::replace(&mut self.entries_by_tick, kept);
        evicted.values().map(BTreeMap::len).sum()
    }

    /// Clears any `voice_id` reference matching `voice_id` when that voice finishes or is stolen.
    pub fn clear_voice_id(&mut self, voice_id: VoiceId) {
        for bucket in self.entries_by_tick.values_mut() {
            for entry in bucket.values_mut() {
                if entry.voice_id == Some(voice_id) {
                    entry.voice_id = None;
                }
            }
        }
    }

    /// Returns the total number of [`DedupEntry`] records currently retained in the window.
    pub fn len(&self) -> usize {
        self.entries_by_tick.values().map(BTreeMap::len).sum()
    }

    /// Returns `true` if no entries are currently retained.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries_by_tick.is_empty()
    }

    /// Returns the number of distinct tick buckets currently retained.
    #[inline]
    pub fn tick_count(&self) -> usize {
        self.entries_by_tick.len()
    }

    /// Clears all entries from the registry.
    #[inline]
    pub fn clear(&mut self) {
        self.entries_by_tick.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(index: u32) -> EntityId {
        EntityId {
            index,
            generation: 1,
        }
    }

    fn sound(index: u32) -> Handle<SoundTag> {
        Handle::new(index, 1).expect("valid handle")
    }

    fn make_key(tick: u64, ent: u32, snd: u32, event_id: u32, occ: u16) -> AudioEventKey {
        AudioEventKey {
            tick,
            entity_id: entity(ent),
            sound_tag: AudioSoundTag::new(sound(snd), event_id),
            occurrence_idx: occ,
        }
    }

    #[test]
    fn dedup_key_ordering_and_reconciliation() {
        let mut reg = DedupRegistry::new();
        let k0 = make_key(10, 1, 1, 7, 0);
        let k1 = make_key(10, 1, 1, 7, 1);
        let k2 = make_key(10, 1, 2, 7, 0);
        assert!(k0 < k1);
        assert!(k1 < k2);

        for (i, k) in [k0, k1, k2].into_iter().enumerate() {
            reg.insert(DedupEntry {
                key: k,
                voice_id: Some(VoiceId(i as u64 + 1)),
                is_looping: false,
                bus: AudioBus::Sfx,
            });
        }
        assert_eq!(reg.len(), 3);

        // Keep k0 and k2, drop k1 -> reconcile returns only k1.
        let present = BTreeSet::from([k0, k2]);
        let absent = reg.reconcile_tick(10, &present);
        assert_eq!(absent.len(), 1);
        assert_eq!(absent[0].key, k1);
        assert_eq!(absent[0].voice_id, Some(VoiceId(2)));
        assert!(reg.contains(&k0));
        assert!(!reg.contains(&k1));
        assert!(reg.contains(&k2));
    }

    #[test]
    fn sliding_128_tick_eviction_and_drain_after_tick() {
        let mut reg = DedupRegistry::new();
        for tick in 0..=150 {
            reg.insert(DedupEntry {
                key: make_key(tick, 1, 1, 1, 0),
                voice_id: Some(VoiceId(tick + 1)),
                is_looping: false,
                bus: AudioBus::Sfx,
            });
        }
        assert_eq!(reg.len(), 151);

        // At high_water_tick = 150, keep ticks 23..=150 (128 ticks), evict 0..=22 (23 ticks).
        let evicted = reg.evict_older_than(150);
        assert_eq!(evicted, 23);
        assert_eq!(reg.len(), 128);
        assert!(!reg.contains(&make_key(22, 1, 1, 1, 0)));
        assert!(reg.contains(&make_key(23, 1, 1, 1, 0)));
        assert!(reg.contains(&make_key(150, 1, 1, 1, 0)));

        // Drain everything strictly after settled_tick = 140 -> drains ticks 141..=150 (10 entries).
        let drained = reg.drain_after_tick(140);
        assert_eq!(drained.len(), 10);
        assert_eq!(drained[0].key.tick, 141);
        assert_eq!(drained[9].key.tick, 150);
        assert!(reg.contains(&make_key(140, 1, 1, 1, 0)));
        assert!(!reg.contains(&make_key(141, 1, 1, 1, 0)));

        // Drain inclusively from tick 140 -> drains tick 140 as well.
        let drained_from = reg.drain_from_tick(140);
        assert_eq!(drained_from.len(), 1);
        assert_eq!(drained_from[0].key.tick, 140);
        assert!(!reg.contains(&make_key(140, 1, 1, 1, 0)));

        // Drain from tick 0 clears everything including tick 0.
        reg.insert(DedupEntry {
            key: make_key(0, 1, 1, 1, 0),
            voice_id: Some(VoiceId(999)),
            is_looping: false,
            bus: AudioBus::Sfx,
        });
        let drained_all = reg.drain_from_tick(0);
        assert_eq!(drained_all[0].key.tick, 0);
        assert!(reg.is_empty());
    }

    #[test]
    fn ticks_in_range_returns_sorted_distinct_half_open_ticks() {
        let mut reg = DedupRegistry::new();
        for tick in [49, 50, 51, 51, 54, 55, 60] {
            let occ = u16::from(reg.contains(&make_key(tick, 1, 1, 1, 0)));
            reg.insert(DedupEntry {
                key: make_key(tick, 1, 1, 1, occ),
                voice_id: None,
                is_looping: false,
                bus: AudioBus::Sfx,
            });
        }
        assert_eq!(reg.ticks_in_range(50, 55), vec![50, 51, 54]);
        assert!(reg.ticks_in_range(55, 55).is_empty());
        assert!(reg.ticks_in_range(60, 50).is_empty());
    }
}
