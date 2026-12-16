//! Comprehensive snapshot invariant, 1,000-tick replay, crafted corruption,
//! rollback timeline rewrite, and 32-world `rayon` determinism test suite for `tethys-ecs`.

#[cfg(not(miri))]
use rayon::prelude::*;
use tethys_core::StateHash;
use tethys_ecs::{
    ByteSink, ComponentId, DELTA_MAGIC, DeltaRingBuffer, EcsError, EcsResult, EntityId, EventId,
    KEYFRAME_MAGIC, PAGE_SIZE, PodResource, ResourceId, SNAPSHOT_VERSION, SPARSE_EMPTY,
    SPARSE_PAGE_LEN, SimComponent, SimEvent, SimResource, Snapshotable, World, WorldDelta,
    WorldKeyframe,
};

// =============================================================================
// Shared test components, resources, and events
// =============================================================================

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct Position {
    x: i32,
    y: i32,
}

impl SimComponent for Position {
    const COMPONENT_ID: ComponentId = ComponentId(0);
    const NAME: &'static str = "Position";
}

/// 24-byte non-power-of-two stride (`[i64; 3]`), yielding 170 slots per 4 KiB page.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct Transform24 {
    x: i64,
    y: i64,
    z: i64,
}

impl SimComponent for Transform24 {
    const COMPONENT_ID: ComponentId = ComponentId(1);
    const NAME: &'static str = "Transform24";
}

/// Zero-sized `SimComponent` marker.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct ZstTag;

impl SimComponent for ZstTag {
    const COMPONENT_ID: ComponentId = ComponentId(2);
    const NAME: &'static str = "ZstTag";
}

/// 16-byte aligned `SimComponent` for unaligned wire-slice tests under Miri.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedComp16 {
    a: u64,
    b: u64,
}

impl SimComponent for AlignedComp16 {
    const COMPONENT_ID: ComponentId = ComponentId(3);
    const NAME: &'static str = "AlignedComp16";
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedConfig {
    gravity: i64,
    tick_scale: u64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct ConfigRes(PodResource<AlignedConfig>);

impl Snapshotable for ConfigRes {
    fn snapshot_size(&self) -> usize {
        self.0.snapshot_size()
    }

    fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
        self.0.write_snapshot_to(sink)
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        self.0.restore_snapshot(bytes)
    }
}

impl SimResource for ConfigRes {
    const RESOURCE_ID: ResourceId = ResourceId(0);
    const NAME: &'static str = "ConfigRes";
}

/// 16 KiB POD resource.
#[repr(C)]
#[derive(Copy, Clone, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct Grid16K([[[u8; 32]; 32]; 16]);

const _: () = {
    assert!(core::mem::size_of::<Grid16K>() == 16_384);
};

impl Grid16K {
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::bytes_of_mut(self)
    }
}

struct Grid16KRes(PodResource<Grid16K>);

impl Snapshotable for Grid16KRes {
    fn snapshot_size(&self) -> usize {
        self.0.snapshot_size()
    }

    fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
        self.0.write_snapshot_to(sink)
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        self.0.restore_snapshot(bytes)
    }
}

impl SimResource for Grid16KRes {
    const RESOURCE_ID: ResourceId = ResourceId(1);
    const NAME: &'static str = "Grid16KRes";
}

/// Zero-sized POD resource.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct ZstMarker;

struct ZstRes(PodResource<ZstMarker>);

impl Snapshotable for ZstRes {
    fn snapshot_size(&self) -> usize {
        self.0.snapshot_size()
    }

    fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
        self.0.write_snapshot_to(sink)
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        self.0.restore_snapshot(bytes)
    }
}

impl SimResource for ZstRes {
    const RESOURCE_ID: ResourceId = ResourceId(2);
    const NAME: &'static str = "ZstRes";
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedDamageEvent {
    source: u64,
    amount: u64,
}

impl SimEvent for AlignedDamageEvent {
    const EVENT_ID: EventId = EventId(0);
    const NAME: &'static str = "AlignedDamageEvent";
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct ZstPulseEvent;

impl SimEvent for ZstPulseEvent {
    const EVENT_ID: EventId = EventId(1);
    const NAME: &'static str = "ZstPulseEvent";
}

// =============================================================================
// Shared deterministic simulation world builder & step driver
// =============================================================================

struct FullSchemaIds {
    gp_comp: ComponentId,
    gp_res: ResourceId,
    gp_evt: EventId,
}

fn build_full_world(seed: u64) -> (World, FullSchemaIds) {
    let mut world = World::with_seed(seed);
    world.register_component::<Position>().unwrap();
    world.register_component::<Transform24>().unwrap();
    world.register_component::<ZstTag>().unwrap();
    world.register_component::<AlignedComp16>().unwrap();
    world
        .stage_gameplay_component("GameplayRaw12", 12, 4)
        .unwrap();

    world
        .register_resource(ConfigRes(PodResource::new(AlignedConfig {
            gravity: -981,
            tick_scale: 60,
        })))
        .unwrap();
    world
        .register_resource(Grid16KRes(PodResource::new(Grid16K::default())))
        .unwrap();
    world
        .register_resource(ZstRes(PodResource::new(ZstMarker)))
        .unwrap();
    world
        .stage_gameplay_pod_resource("GameplayRes16", 16, 8)
        .unwrap();

    world.register_event::<AlignedDamageEvent>().unwrap();
    world.register_event::<ZstPulseEvent>().unwrap();
    world.stage_gameplay_event("GameplayEvt8", 8, 8).unwrap();

    world.seal().unwrap();

    let ids = FullSchemaIds {
        gp_comp: world
            .component_registry()
            .id_by_name("GameplayRaw12")
            .unwrap(),
        gp_res: world.resources().id_by_name("GameplayRes16").unwrap(),
        gp_evt: world.event_store().id_by_name("GameplayEvt8").unwrap(),
    };
    (world, ids)
}

/// Deterministic pseudo-random simulation step exercising every ECS subsystem.
fn step_simulation(world: &mut World, ids: &FullSchemaIds, tick: u64) {
    // Advance double-buffered events at tick boundary.
    world.swap_event_buffers().unwrap();

    // Advance World::rng_mut().
    let r0 = world.rng_mut().next_u64();
    let r1 = world.rng_mut().next_u64();

    // Spawn 1-2 entities with components & occasional stable names.
    let spawn_count = 1 + ((r0 & 1) as usize);
    for s in 0..spawn_count {
        let e = world.spawn();
        let px = ((r0.wrapping_add(tick) ^ (s as u64)) & 0xFFFF) as i32;
        let py = ((r1.wrapping_add(tick)) & 0xFFFF) as i32;
        world.insert(e, Position { x: px, y: py }).unwrap();
        if (r0 >> (s + 2)) & 1 == 0 {
            world
                .insert(
                    e,
                    Transform24 {
                        x: i64::from(px),
                        y: i64::from(py),
                        z: tick as i64,
                    },
                )
                .unwrap();
        }
        if (r1 >> (s + 3)) & 1 == 0 {
            world.insert(e, ZstTag).unwrap();
        }
        if (r0 >> (s + 4)) & 1 == 0 {
            let mut raw = [0u8; 12];
            raw[0..8].copy_from_slice(&tick.to_le_bytes());
            raw[8..12].copy_from_slice(&e.index.to_le_bytes());
            world.insert_raw(e, ids.gp_comp, &raw).unwrap();
        }
        if (tick + s as u64) % 5 == 0 {
            let name = format!("ent_{tick}_{s}");
            world.set_stable_name(e, name).unwrap();
        }
    }

    // Collect current alive entities deterministically.
    let alive: Vec<EntityId> = world.iter_entities().collect();

    // Mutate a deterministic subset of existing entities.
    if !alive.is_empty() {
        let stride = (alive.len() / 5).max(1);
        let start = (r0 as usize) % alive.len();
        for k in 0..stride.min(16) {
            let e = alive[(start + k) % alive.len()];
            if let Some(pos) = world.get_mut::<Position>(e).unwrap() {
                pos.x = pos.x.wrapping_add(3);
                pos.y = pos.y.wrapping_sub(2);
            }
            if let Some(t) = world.get_mut::<Transform24>(e).unwrap() {
                t.z = t.z.wrapping_add(1);
            }
            if let Some(raw) = world.get_raw_mut(e, ids.gp_comp).unwrap() {
                raw[0] = raw[0].wrapping_add(1);
            }
        }

        // Occasionally remove components or rename/remove stable names.
        let target = alive[(r1 as usize) % alive.len()];
        if tick % 3 == 0 {
            let _ = world.remove::<ZstTag>(target).unwrap();
            let _ = world.remove::<Transform24>(target).unwrap();
        }
        if tick % 7 == 0 {
            if world.stable_name(target).is_some() {
                let _ = world.remove_stable_name(target);
            } else {
                let _ = world.set_stable_name(target, format!("renamed_{tick}"));
            }
        }

        // Occasionally despawn an entity to exercise FIFO recycling + swap-remove.
        if alive.len() > 24 && tick % 2 == 0 {
            let victim = alive[((r0 ^ r1) as usize) % alive.len()];
            world.despawn(victim).unwrap();
        }
    }

    // Mutate native POD, 16 KiB POD, and gameplay POD resources.
    if tick % 2 == 0 {
        let cfg = world.resource_mut::<ConfigRes>().unwrap();
        cfg.0.get_mut().gravity = cfg.0.get().gravity.wrapping_add(1);
    }
    if tick % 4 == 0 {
        let grid = world.resource_mut::<Grid16KRes>().unwrap();
        let idx = ((tick as usize) * 313) % 16_384;
        let bytes = grid.0.get_mut().as_bytes_mut();
        bytes[idx] ^= (r0 & 0xFF) as u8;
        bytes[16_383] = (tick & 0xFF) as u8;
    }
    if tick % 3 == 0 {
        let gp = world.resource_raw_mut(ids.gp_res).unwrap();
        gp[0..8].copy_from_slice(&tick.to_le_bytes());
        gp[8..16].copy_from_slice(&r1.to_le_bytes());
    }

    // Emit native, ZST, and gameplay events on most ticks (leaving occasional quiet ticks).
    if tick % 5 != 0 {
        world
            .send_event(AlignedDamageEvent {
                source: r0,
                amount: tick,
            })
            .unwrap();
    }
    if tick % 3 == 0 {
        world.send_event(ZstPulseEvent).unwrap();
    }
    if tick % 4 != 0 {
        world.send_event_raw(ids.gp_evt, &r1.to_le_bytes()).unwrap();
    }
}

// =============================================================================
// 1. 1,000-Tick Randomized Mutation Restore + Delta Replay Equivalence (AC-2)
// =============================================================================

#[test]
fn thousand_tick_randomized_replay_matches_continuous_state_hash_bit_for_bit() {
    const TOTAL_TICKS: u64 = if cfg!(miri) { 12 } else { 1_000 };
    const KF_INTERVAL: u64 = if cfg!(miri) { 4 } else { 60 };
    const EXTRA_TICKS: u64 = if cfg!(miri) { 3 } else { 50 };
    const RING_BYTES: usize = if cfg!(miri) {
        512 * 1024
    } else {
        64 * 1024 * 1024
    };
    const RING_ENTRIES: usize = if cfg!(miri) { 32 } else { 1_024 };

    let seed = 0xDEAD_BEEF_CAFE_1000u64;
    let (mut continuous, ids) = build_full_world(seed);

    let mut ring = DeltaRingBuffer::new(RING_BYTES, RING_ENTRIES).unwrap();
    let mut keyframes: Vec<(u64, WorldKeyframe, StateHash)> = Vec::new();
    let mut expected_hashes: Vec<(u64, StateHash)> = Vec::new();

    // Tick 0 baseline keyframe.
    let kf0 = continuous.capture_keyframe(0).unwrap();
    let h0 = continuous.state_hash();
    keyframes.push((0, kf0, h0));
    expected_hashes.push((0, h0));

    for tick in 1..=TOTAL_TICKS {
        step_simulation(&mut continuous, &ids, tick);
        let written = continuous.capture_delta(tick, &mut ring).unwrap();
        assert!(written >= 48);

        if tick % KF_INTERVAL == 0 || tick == TOTAL_TICKS {
            let h = continuous.state_hash();
            expected_hashes.push((tick, h));
            if tick % KF_INTERVAL == 0 {
                let kf = continuous.capture_keyframe(tick).unwrap();
                keyframes.push((tick, kf, h));
            }
        }
    }

    let final_hash = continuous.state_hash();

    // (a) Restore kf0 + replay every delta 1..=TOTAL_TICKS, verifying sampled intermediate ticks.
    let (mut replayed, _) = build_full_world(seed);
    replayed.restore_keyframe(&keyframes[0].1).unwrap();
    assert_eq!(replayed.state_hash(), keyframes[0].2);
    assert_eq!(replayed.last_applied_tick(), Some(0));

    let mut sample_idx = 1usize;
    for tick in 1..=TOTAL_TICKS {
        let delta_bytes = ring
            .get_by_tick(tick)
            .expect("ring buffer must retain all ticks for full replay");
        replayed.apply_delta_bytes(delta_bytes).unwrap();
        if sample_idx < expected_hashes.len() && expected_hashes[sample_idx].0 == tick {
            assert_eq!(
                replayed.state_hash(),
                expected_hashes[sample_idx].1,
                "state_hash mismatch during full replay at tick {tick}"
            );
            sample_idx += 1;
        }
    }
    assert_eq!(replayed.state_hash(), final_hash);
    assert_eq!(replayed.last_applied_tick(), Some(TOTAL_TICKS));

    // (b) Restore an intermediate keyframe + replay_deltas_from(&ring, TOTAL_TICKS).
    let mid_kf_idx = keyframes.len() / 2;
    let (mid_tick, ref mid_kf, mid_hash) = keyframes[mid_kf_idx];
    let (mut from_mid, _) = build_full_world(seed);
    from_mid.restore_keyframe(mid_kf).unwrap();
    assert_eq!(from_mid.state_hash(), mid_hash);

    let applied = from_mid.replay_deltas_from(&ring, TOTAL_TICKS).unwrap();
    assert_eq!(applied, (TOTAL_TICKS - mid_tick) as usize);
    assert_eq!(from_mid.state_hash(), final_hash);

    // (c) Continue deterministic simulation for EXTRA_TICKS more ticks from restored world.
    for extra in 1..=EXTRA_TICKS {
        let tick = TOTAL_TICKS + extra;
        step_simulation(&mut continuous, &ids, tick);
        step_simulation(&mut from_mid, &ids, tick);
        assert_eq!(
            continuous.state_hash(),
            from_mid.state_hash(),
            "post-restore continuation diverged at tick {tick}"
        );
    }
}

// =============================================================================
// 2. 32 Parallel Worlds on `rayon` (AC-3)
// =============================================================================

fn run_determinism_workload(seed: u64) -> StateHash {
    let (mut world, ids) = build_full_world(seed);
    let ring_bytes = if cfg!(miri) {
        512 * 1024
    } else {
        4 * 1024 * 1024
    };
    let mut ring = DeltaRingBuffer::new(ring_bytes, 64).unwrap();
    let ticks = if cfg!(miri) { 4u64 } else { 40u64 };
    let kf_tick = ticks / 2;
    let mut saved_kf: Option<WorldKeyframe> = None;

    for tick in 1..=ticks {
        step_simulation(&mut world, &ids, tick);
        // Exercise queries inside the parallel workload.
        let mut sum = 0i64;
        for (pos,) in world.query::<(&Position,)>().unwrap() {
            sum = sum
                .wrapping_add(i64::from(pos.x))
                .wrapping_add(i64::from(pos.y));
        }
        let cfg = world.resource_mut::<ConfigRes>().unwrap();
        cfg.0.get_mut().tick_scale = cfg.0.get().tick_scale.wrapping_add(sum as u64);

        let _ = world.capture_delta(tick, &mut ring).unwrap();
        if tick == kf_tick {
            saved_kf = Some(world.capture_keyframe(tick).unwrap());
        }
    }

    let expected = world.state_hash();

    // Restore mid-point keyframe and replay deltas to end inside the same worker thread.
    let (mut restored, _) = build_full_world(seed);
    restored
        .restore_keyframe(saved_kf.as_ref().unwrap())
        .unwrap();
    let replayed = restored.replay_deltas_from(&ring, ticks).unwrap();
    assert_eq!(replayed, (ticks - kf_tick) as usize);
    assert_eq!(restored.state_hash(), expected);

    expected
}

#[cfg(not(miri))]
#[test]
fn thirty_two_parallel_worlds_on_rayon_produce_identical_state_hashes() {
    let seed = 0x3232_5EED_ABCD_EF01u64;
    let hashes: Vec<StateHash> = (0..32)
        .into_par_iter()
        .map(|_| run_determinism_workload(seed))
        .collect();

    assert_eq!(hashes.len(), 32);
    let reference = hashes[0];
    for (idx, &h) in hashes.iter().enumerate() {
        assert_eq!(
            h, reference,
            "parallel rayon world #{idx} diverged from world #0"
        );
    }
}

#[cfg(miri)]
#[test]
fn two_sequential_worlds_produce_identical_state_hashes_under_miri() {
    let seed = 0x3232_5EED_ABCD_EF01u64;
    let h1 = run_determinism_workload(seed);
    let h2 = run_determinism_workload(seed);
    assert_eq!(h1, h2);
}

// =============================================================================
// 3. Observer-Invariance (Rev 2)
// =============================================================================

#[test]
fn observer_invariance_keyframe_and_delta_capture_never_perturb_state_hash() {
    let seed = 0x0B5E_4E00u64;
    let (mut world_a, ids_a) = build_full_world(seed);
    let (mut world_b, ids_b) = build_full_world(seed);

    let ring_bytes = if cfg!(miri) {
        512 * 1024
    } else {
        2 * 1024 * 1024
    };
    let mut ring = DeltaRingBuffer::new(ring_bytes, 64).unwrap();
    let obs_ticks = if cfg!(miri) { 4u64 } else { 25u64 };

    // Run 25 ticks (4 under Miri): World A captures deltas every tick; World B never captures.
    for tick in 1..=obs_ticks {
        step_simulation(&mut world_a, &ids_a, tick);
        step_simulation(&mut world_b, &ids_b, tick);

        let _ = world_a.capture_delta(tick, &mut ring).unwrap();
        assert_eq!(
            world_a.state_hash(),
            world_b.state_hash(),
            "capture_delta perturbed state_hash at tick {tick}"
        );
    }

    // World B has never called capture_delta; capture_keyframe(42) + restore into fresh world
    // must match World B's state_hash bit-for-bit.
    let kf42 = world_b.capture_keyframe(42).unwrap();
    let (mut other, _) = build_full_world(seed);
    other.restore_keyframe(&kf42).unwrap();
    assert_eq!(other.last_applied_tick(), Some(42));
    assert_eq!(world_b.last_applied_tick(), None);
    assert_eq!(world_b.state_hash(), other.state_hash());
}

// =============================================================================
// 4. Capacity / Churn Hash Invariance (AC-4)
// =============================================================================

#[test]
fn capacity_and_churn_do_not_leak_into_state_hash() {
    let seed = 0xC4A0_0001u64;
    let (mut fresh, _) = build_full_world(seed);
    let (mut churned, _) = build_full_world(seed);

    // Spawn 200 entities in both worlds (crossing the 170-slot Transform24 page boundary).
    let count = if cfg!(miri) { 180 } else { 250 };
    let mut fresh_ents = Vec::with_capacity(count);
    let mut churned_ents = Vec::with_capacity(count);
    for _ in 0..count {
        fresh_ents.push(fresh.spawn());
        churned_ents.push(churned.spawn());
    }

    // Insert Position + Transform24 on first 10 entities in both worlds.
    for i in 0..10 {
        let p = Position {
            x: i as i32,
            y: -(i as i32),
        };
        let t = Transform24 {
            x: i as i64,
            y: (i * 2) as i64,
            z: (i * 3) as i64,
        };
        fresh.insert(fresh_ents[i], p).unwrap();
        fresh.insert(fresh_ents[i], t).unwrap();
        churned.insert(churned_ents[i], p).unwrap();
        churned.insert(churned_ents[i], t).unwrap();
    }

    // In `churned`:
    // 1. Allocate ZstTag column and drain it back to len == 0 (`fresh` never allocates it).
    for &e in &churned_ents[..32] {
        churned.insert(e, ZstTag).unwrap();
    }
    for &e in &churned_ents[..32] {
        churned.remove::<ZstTag>(e).unwrap();
    }
    assert!(churned.column(ZstTag::COMPONENT_ID).unwrap().is_empty());
    assert!(fresh.column(ZstTag::COMPONENT_ID).is_none());

    // 2. Grow Transform24 across the 170-slot 4 KiB page boundary, then remove all rows >= 10
    //    so page 1 becomes unused tail capacity while logical state matches `fresh`.
    for &e in &churned_ents[10..count] {
        churned
            .insert(
                e,
                Transform24 {
                    x: 999,
                    y: 888,
                    z: 777,
                },
            )
            .unwrap();
    }
    for i in (10..count).rev() {
        churned.remove::<Transform24>(churned_ents[i]).unwrap();
    }
    assert_eq!(fresh.state_hash(), churned.state_hash());

    // 3. Heavy entity spawn/despawn churn before restoring a clean keyframe into `heavily_churned`
    //    must produce bit-identical `state_hash()` vs restoring into a brand-new world.
    let kf = fresh.capture_keyframe(1).unwrap();
    let (mut heavily_churned, _) = build_full_world(seed);
    let extra_ents: Vec<EntityId> = (0..count * 2).map(|_| heavily_churned.spawn()).collect();
    for (i, &e) in extra_ents.iter().enumerate() {
        heavily_churned
            .insert(
                e,
                Transform24 {
                    x: i as i64,
                    y: 1,
                    z: 2,
                },
            )
            .unwrap();
        if i % 4 == 0 {
            heavily_churned
                .set_stable_name(e, format!("churn_{i}"))
                .unwrap();
        }
    }
    for &e in &extra_ents {
        heavily_churned.despawn(e).unwrap();
    }
    heavily_churned.restore_keyframe(&kf).unwrap();
    assert_eq!(fresh.state_hash(), heavily_churned.state_hash());
}

// =============================================================================
// 5. Crafted Corruption, Bijection & Unsealed Safety (runs under Miri!)
// =============================================================================

#[test]
fn unsealed_world_rejects_all_snapshot_operations_with_registry_not_sealed() {
    let mut unsealed = World::new();
    unsealed.register_component::<Position>().unwrap();

    let mut ring = DeltaRingBuffer::new(4096, 4).unwrap();
    let mut delta = WorldDelta::new();
    let mut kf = WorldKeyframe::new();

    assert_eq!(
        unsealed.capture_delta(1, &mut ring),
        Err(EcsError::RegistryNotSealed)
    );
    assert_eq!(
        unsealed.capture_delta_into(1, &mut delta),
        Err(EcsError::RegistryNotSealed)
    );
    assert_eq!(
        unsealed.capture_keyframe(1),
        Err(EcsError::RegistryNotSealed)
    );
    assert_eq!(
        unsealed.capture_keyframe_into(1, &mut kf),
        Err(EcsError::RegistryNotSealed)
    );
    assert_eq!(
        unsealed.apply_delta(&delta),
        Err(EcsError::RegistryNotSealed)
    );
    assert_eq!(
        unsealed.apply_delta_bytes(&[]),
        Err(EcsError::RegistryNotSealed)
    );
    assert_eq!(
        unsealed.restore_keyframe(&kf),
        Err(EcsError::RegistryNotSealed)
    );
    assert_eq!(
        unsealed.restore_keyframe_bytes(&[]),
        Err(EcsError::RegistryNotSealed)
    );
    assert_eq!(
        unsealed.replay_deltas_from(&ring, 1),
        Err(EcsError::RegistryNotSealed)
    );
}

#[test]
#[should_panic(expected = "World must be sealed before computing state_hash()")]
fn unsealed_world_state_hash_panics() {
    let world = World::new();
    let _ = world.state_hash();
}

#[test]
#[should_panic(expected = "World must be sealed before reading schema_hash()")]
fn unsealed_world_schema_hash_panics() {
    let world = World::new();
    let _ = world.schema_hash();
}

/// Wire builder helpers for crafting targeted malformed `THKF` / `THDL` frames.
fn push_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_header(
    buf: &mut Vec<u8>,
    magic: [u8; 4],
    version: u16,
    flags: u16,
    tick: u64,
    schema: &[u8; 32],
) {
    buf.extend_from_slice(&magic);
    push_u16(buf, version);
    push_u16(buf, flags);
    push_u64(buf, tick);
    buf.extend_from_slice(schema);
}
fn push_allocator(buf: &mut Vec<u8>, gens: &[u32], alive: &[u8], free_list: &[u32]) {
    push_u32(buf, gens.len() as u32);
    for &g in gens {
        push_u32(buf, g);
    }
    buf.extend_from_slice(alive);
    push_u32(buf, free_list.len() as u32);
    for &f in free_list {
        push_u32(buf, f);
    }
}
fn push_names(buf: &mut Vec<u8>, entries: &[(&str, EntityId)]) {
    push_u32(buf, entries.len() as u32);
    for &(name, e) in entries {
        push_u32(buf, name.len() as u32);
        buf.extend_from_slice(name.as_bytes());
        push_u32(buf, e.index);
        push_u32(buf, e.generation);
    }
}
fn push_zero_rng(buf: &mut Vec<u8>) {
    buf.extend_from_slice(&[0u8; 56]);
}
fn make_sparse_page(entries: &[(usize, u32)]) -> [u8; PAGE_SIZE] {
    let mut page = [0u8; PAGE_SIZE];
    for slot in 0..SPARSE_PAGE_LEN {
        page[slot * 4..slot * 4 + 4].copy_from_slice(&SPARSE_EMPTY.to_le_bytes());
    }
    for &(slot, dense_idx) in entries {
        page[slot * 4..slot * 4 + 4].copy_from_slice(&dense_idx.to_le_bytes());
    }
    page
}
fn make_entity_page(entities: &[EntityId]) -> [u8; PAGE_SIZE] {
    let mut page = [0u8; PAGE_SIZE];
    for (i, e) in entities.iter().enumerate() {
        let off = i * 8;
        page[off..off + 4].copy_from_slice(&e.index.to_le_bytes());
        page[off + 4..off + 8].copy_from_slice(&e.generation.to_le_bytes());
    }
    page
}

fn assert_corrupt_kf_atomic(world: &mut World, label: &str, bytes: &[u8]) {
    let before_hash = world.state_hash();
    let before_tick = world.last_applied_tick();
    let err = world.restore_keyframe_bytes(bytes).expect_err(&format!(
        "expected SnapshotCorrupt for keyframe case `{label}`"
    ));
    assert!(
        matches!(err, EcsError::SnapshotCorrupt { .. }),
        "expected SnapshotCorrupt for `{label}`, got {err:?}"
    );
    assert_eq!(
        world.state_hash(),
        before_hash,
        "world state_hash mutated on rejected keyframe `{label}`"
    );
    assert_eq!(
        world.last_applied_tick(),
        before_tick,
        "world last_applied_tick mutated on rejected keyframe `{label}`"
    );
}

fn assert_corrupt_delta_atomic(world: &mut World, label: &str, bytes: &[u8]) {
    let before_hash = world.state_hash();
    let before_tick = world.last_applied_tick();
    let err = world.apply_delta_bytes(bytes).expect_err(&format!(
        "expected SnapshotCorrupt for delta case `{label}`"
    ));
    assert!(
        matches!(err, EcsError::SnapshotCorrupt { .. }),
        "expected SnapshotCorrupt for `{label}`, got {err:?}"
    );
    assert_eq!(
        world.state_hash(),
        before_hash,
        "world state_hash mutated on rejected delta `{label}`"
    );
    assert_eq!(
        world.last_applied_tick(),
        before_tick,
        "world last_applied_tick mutated on rejected delta `{label}`"
    );
}

#[test]
fn crafted_corrupt_frames_fail_atomically_with_zero_mutation() {
    let mut world = World::with_seed(77);
    world.register_component::<Position>().unwrap();
    world.seal().unwrap();

    let e0 = world.spawn_named("hero").unwrap();
    let e1 = world.spawn();
    world.insert(e0, Position { x: 10, y: 20 }).unwrap();
    world.insert(e1, Position { x: 30, y: 40 }).unwrap();

    let valid_kf = world.capture_keyframe(10).unwrap();
    let mut target = World::with_seed(77);
    target.register_component::<Position>().unwrap();
    target.seal().unwrap();
    target.restore_keyframe(&valid_kf).unwrap();
    let schema = target.schema_hash();

    // 1. Truncated bytes, trailing bytes, wrong schema_hash, bad magic/version, non-zero reserved/flags.
    let kf_bytes = valid_kf.as_bytes();
    assert_corrupt_kf_atomic(&mut target, "truncated_kf", &kf_bytes[..kf_bytes.len() - 1]);

    let mut trailing = kf_bytes.to_vec();
    trailing.push(0x00);
    assert_corrupt_kf_atomic(&mut target, "trailing_kf", &trailing);

    let mut bad_schema = kf_bytes.to_vec();
    bad_schema[16] ^= 0xFF;
    assert_corrupt_kf_atomic(&mut target, "wrong_schema_hash", &bad_schema);

    let mut bad_magic = kf_bytes.to_vec();
    bad_magic[0] = b'X';
    assert_corrupt_kf_atomic(&mut target, "bad_magic", &bad_magic);

    let mut bad_ver = kf_bytes.to_vec();
    bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
    assert_corrupt_kf_atomic(&mut target, "bad_version", &bad_ver);

    let mut nonzero_reserved = kf_bytes.to_vec();
    nonzero_reserved[6..8].copy_from_slice(&1u16.to_le_bytes());
    assert_corrupt_kf_atomic(&mut target, "nonzero_kf_reserved", &nonzero_reserved);

    // Delta with unknown non-zero flag bit (bit 3 = 0x0008).
    let mut bad_delta_flags = Vec::new();
    push_header(
        &mut bad_delta_flags,
        DELTA_MAGIC,
        SNAPSHOT_VERSION,
        1 << 3,
        11,
        &schema,
    );
    push_u16(&mut bad_delta_flags, 0);
    push_u16(&mut bad_delta_flags, 0);
    push_u16(&mut bad_delta_flags, 0);
    assert_corrupt_delta_atomic(&mut target, "nonzero_delta_flag_bits", &bad_delta_flags);

    // 2. Duplicate free_list slots in EntityAllocator.
    let mut dup_free = Vec::new();
    push_header(
        &mut dup_free,
        KEYFRAME_MAGIC,
        SNAPSHOT_VERSION,
        0,
        11,
        &schema,
    );
    push_allocator(&mut dup_free, &[1, 2], &[1, 0], &[1, 1]);
    push_names(&mut dup_free, &[]);
    push_zero_rng(&mut dup_free);
    push_u16(&mut dup_free, 0); // cols
    push_u16(&mut dup_free, 0); // res
    push_u16(&mut dup_free, 0); // evt
    assert_corrupt_kf_atomic(&mut target, "duplicate_free_list_slots", &dup_free);

    // 3. Sparse index >= new_len.
    let mut sparse_oob = Vec::new();
    push_header(
        &mut sparse_oob,
        KEYFRAME_MAGIC,
        SNAPSHOT_VERSION,
        0,
        11,
        &schema,
    );
    push_allocator(&mut sparse_oob, &[1, 1], &[1, 1], &[]);
    push_names(&mut sparse_oob, &[]);
    push_zero_rng(&mut sparse_oob);
    push_u16(&mut sparse_oob, 1); // 1 col
    push_u16(&mut sparse_oob, Position::COMPONENT_ID.0);
    push_u32(&mut sparse_oob, 1); // len = 1
    push_u32(&mut sparse_oob, 1); // live_data_pages
    push_u32(&mut sparse_oob, 1); // live_entity_pages
    push_u32(&mut sparse_oob, 1); // sparse_page_count
    push_u32(&mut sparse_oob, 1); // allocated_sparse_count
    sparse_oob.extend_from_slice(&[0u8; PAGE_SIZE]); // data
    sparse_oob.extend_from_slice(&make_entity_page(&[EntityId {
        index: 0,
        generation: 1,
    }]));
    push_u32(&mut sparse_oob, 0); // sparse page_idx
    sparse_oob.extend_from_slice(&make_sparse_page(&[(0, 1)])); // dense_idx = 1 >= len(1)!
    push_u16(&mut sparse_oob, 0); // res
    push_u16(&mut sparse_oob, 0); // evt
    assert_corrupt_kf_atomic(&mut target, "sparse_index_ge_new_len", &sparse_oob);

    // 4. Duplicate sparse slots aliasing one dense row.
    let mut sparse_alias = Vec::new();
    push_header(
        &mut sparse_alias,
        KEYFRAME_MAGIC,
        SNAPSHOT_VERSION,
        0,
        11,
        &schema,
    );
    push_allocator(&mut sparse_alias, &[1, 1], &[1, 1], &[]);
    push_names(&mut sparse_alias, &[]);
    push_zero_rng(&mut sparse_alias);
    push_u16(&mut sparse_alias, 1);
    push_u16(&mut sparse_alias, Position::COMPONENT_ID.0);
    push_u32(&mut sparse_alias, 2); // len = 2
    push_u32(&mut sparse_alias, 1);
    push_u32(&mut sparse_alias, 1);
    push_u32(&mut sparse_alias, 1);
    push_u32(&mut sparse_alias, 1);
    sparse_alias.extend_from_slice(&[0u8; PAGE_SIZE]);
    sparse_alias.extend_from_slice(&make_entity_page(&[
        EntityId {
            index: 0,
            generation: 1,
        },
        EntityId {
            index: 1,
            generation: 1,
        },
    ]));
    push_u32(&mut sparse_alias, 0);
    sparse_alias.extend_from_slice(&make_sparse_page(&[(0, 0), (1, 0)])); // both alias dense 0!
    push_u16(&mut sparse_alias, 0);
    push_u16(&mut sparse_alias, 0);
    assert_corrupt_kf_atomic(&mut target, "duplicate_sparse_alias", &sparse_alias);

    // 5. Dead EntityId inside dense_entities.
    let mut dead_dense = Vec::new();
    push_header(
        &mut dead_dense,
        KEYFRAME_MAGIC,
        SNAPSHOT_VERSION,
        0,
        11,
        &schema,
    );
    push_allocator(&mut dead_dense, &[1, 2], &[1, 0], &[1]); // slot 1 is dead!
    push_names(&mut dead_dense, &[]);
    push_zero_rng(&mut dead_dense);
    push_u16(&mut dead_dense, 1);
    push_u16(&mut dead_dense, Position::COMPONENT_ID.0);
    push_u32(&mut dead_dense, 1);
    push_u32(&mut dead_dense, 1);
    push_u32(&mut dead_dense, 1);
    push_u32(&mut dead_dense, 1);
    push_u32(&mut dead_dense, 1);
    dead_dense.extend_from_slice(&[0u8; PAGE_SIZE]);
    dead_dense.extend_from_slice(&make_entity_page(&[EntityId {
        index: 1,
        generation: 2,
    }]));
    push_u32(&mut dead_dense, 0);
    dead_dense.extend_from_slice(&make_sparse_page(&[(1, 0)]));
    push_u16(&mut dead_dense, 0);
    push_u16(&mut dead_dense, 0);
    assert_corrupt_kf_atomic(&mut target, "dead_entity_in_dense_entities", &dead_dense);

    // 6. Duplicate or non-ascending sparse page_idx entries.
    let mut dup_sparse_page = Vec::new();
    push_header(
        &mut dup_sparse_page,
        KEYFRAME_MAGIC,
        SNAPSHOT_VERSION,
        0,
        11,
        &schema,
    );
    let gens_2p = vec![1u32; SPARSE_PAGE_LEN + 2];
    let alive_2p = vec![1u8; SPARSE_PAGE_LEN + 2];
    push_allocator(&mut dup_sparse_page, &gens_2p, &alive_2p, &[]);
    push_names(&mut dup_sparse_page, &[]);
    push_zero_rng(&mut dup_sparse_page);
    push_u16(&mut dup_sparse_page, 1);
    push_u16(&mut dup_sparse_page, Position::COMPONENT_ID.0);
    push_u32(&mut dup_sparse_page, 1);
    push_u32(&mut dup_sparse_page, 1);
    push_u32(&mut dup_sparse_page, 1);
    push_u32(&mut dup_sparse_page, 2); // sparse_page_count = 2
    push_u32(&mut dup_sparse_page, 2); // allocated_sparse_count = 2
    dup_sparse_page.extend_from_slice(&[0u8; PAGE_SIZE]);
    dup_sparse_page.extend_from_slice(&make_entity_page(&[EntityId {
        index: 0,
        generation: 1,
    }]));
    push_u32(&mut dup_sparse_page, 0);
    dup_sparse_page.extend_from_slice(&make_sparse_page(&[(0, 0)]));
    push_u32(&mut dup_sparse_page, 0); // duplicate page_idx 0!
    dup_sparse_page.extend_from_slice(&make_sparse_page(&[]));
    push_u16(&mut dup_sparse_page, 0);
    push_u16(&mut dup_sparse_page, 0);
    assert_corrupt_kf_atomic(&mut target, "duplicate_sparse_page_idx", &dup_sparse_page);

    // 7. Oversized sparse_page_count / page_idx = 1_000_000 all-SPARSE_EMPTY.
    let mut giant_sparse = Vec::new();
    push_header(
        &mut giant_sparse,
        KEYFRAME_MAGIC,
        SNAPSHOT_VERSION,
        0,
        11,
        &schema,
    );
    push_allocator(&mut giant_sparse, &[1], &[1], &[]);
    push_names(&mut giant_sparse, &[]);
    push_zero_rng(&mut giant_sparse);
    push_u16(&mut giant_sparse, 1);
    push_u16(&mut giant_sparse, Position::COMPONENT_ID.0);
    push_u32(&mut giant_sparse, 1);
    push_u32(&mut giant_sparse, 1);
    push_u32(&mut giant_sparse, 1);
    push_u32(&mut giant_sparse, 1_000_001); // oversized sparse_page_count!
    push_u32(&mut giant_sparse, 2);
    giant_sparse.extend_from_slice(&[0u8; PAGE_SIZE]);
    giant_sparse.extend_from_slice(&make_entity_page(&[EntityId {
        index: 0,
        generation: 1,
    }]));
    push_u32(&mut giant_sparse, 0);
    giant_sparse.extend_from_slice(&make_sparse_page(&[(0, 0)]));
    push_u32(&mut giant_sparse, 1_000_000);
    giant_sparse.extend_from_slice(&make_sparse_page(&[]));
    push_u16(&mut giant_sparse, 0);
    push_u16(&mut giant_sparse, 0);
    assert_corrupt_kf_atomic(&mut target, "oversized_sparse_page_count", &giant_sparse);

    // 8a. Dead EntityId left inside StableNameTable when `names_dirty == true`.
    let mut dead_name_dirty = Vec::new();
    push_header(
        &mut dead_name_dirty,
        DELTA_MAGIC,
        SNAPSHOT_VERSION,
        0x0002, // FLAG_NAMES_DIRTY only
        11,
        &schema,
    );
    push_names(
        &mut dead_name_dirty,
        &[(
            "ghost",
            EntityId {
                index: 0,
                generation: 99,
            },
        )],
    );
    push_u16(&mut dead_name_dirty, 0);
    push_u16(&mut dead_name_dirty, 0);
    push_u16(&mut dead_name_dirty, 0);
    assert_corrupt_delta_atomic(&mut target, "dead_entity_in_names_dirty", &dead_name_dirty);

    // 8b. Dead EntityId left inside existing StableNameTable when `alloc_dirty && !names_dirty`.
    // `target` currently has "hero" -> e0 (index 0, gen 1). Kill e0 in allocator delta without updating names!
    let mut dead_name_untouched = Vec::new();
    push_header(
        &mut dead_name_untouched,
        DELTA_MAGIC,
        SNAPSHOT_VERSION,
        0x0001, // FLAG_ALLOC_DIRTY only (!names_dirty)
        11,
        &schema,
    );
    push_allocator(&mut dead_name_untouched, &[2, 1], &[0, 1], &[0]);
    push_u16(&mut dead_name_untouched, 0);
    push_u16(&mut dead_name_untouched, 0);
    push_u16(&mut dead_name_untouched, 0);
    assert_corrupt_delta_atomic(
        &mut target,
        "dead_entity_in_existing_names_when_alloc_dirty",
        &dead_name_untouched,
    );

    // 9. Tick continuity: evicted tick gap, duplicate tick, and backward tick rejected.
    let mut delta_11 = WorldDelta::new();
    world.get_mut::<Position>(e0).unwrap().unwrap().x += 1;
    world.capture_delta_into(11, &mut delta_11).unwrap();

    // Duplicate tick (10 when last_applied_tick == Some(10)).
    let mut dup_tick = delta_11.as_bytes().to_vec();
    dup_tick[8..16].copy_from_slice(&10u64.to_le_bytes());
    assert_corrupt_delta_atomic(&mut target, "duplicate_tick", &dup_tick);

    // Backward tick (9 when last_applied_tick == Some(10)).
    let mut back_tick = delta_11.as_bytes().to_vec();
    back_tick[8..16].copy_from_slice(&9u64.to_le_bytes());
    assert_corrupt_delta_atomic(&mut target, "backward_tick", &back_tick);

    // Gap tick (12 when last_applied_tick == Some(10)).
    let mut gap_tick = delta_11.as_bytes().to_vec();
    gap_tick[8..16].copy_from_slice(&12u64.to_le_bytes());
    assert_corrupt_delta_atomic(&mut target, "gap_tick", &gap_tick);

    // Evicted tick gap in replay_deltas_from: tiny ring evicts tick 11, retaining only tick 12.
    let mut tiny_ring = DeltaRingBuffer::new(32 * 1024, 1).unwrap();
    world.get_mut::<Position>(e0).unwrap().unwrap().x += 1;
    world.capture_delta(11, &mut tiny_ring).unwrap();
    world.get_mut::<Position>(e0).unwrap().unwrap().x += 1;
    world.capture_delta(12, &mut tiny_ring).unwrap();
    assert_eq!(tiny_ring.oldest_tick(), Some(12));

    let before_h = target.state_hash();
    let err = target.replay_deltas_from(&tiny_ring, 12).unwrap_err();
    assert!(matches!(err, EcsError::SnapshotCorrupt { .. }));
    assert_eq!(target.state_hash(), before_h);
    assert_eq!(target.last_applied_tick(), Some(10));
}

// =============================================================================
// 6. Delta Column-Vanish (N -> 0) & High Sparse-Page Drain (Rev 1)
// =============================================================================

#[test]
fn delta_column_vanish_and_high_sparse_page_drain() {
    let mut world = World::with_seed(99);
    world.register_component::<Position>().unwrap();
    world.seal().unwrap();

    // Populate entities on sparse page 0 (index 0) and high sparse page (page 4 = 4096; page 1 under Miri).
    let high_idx = if cfg!(miri) { SPARSE_PAGE_LEN } else { 4096 };
    let total_spawn = high_idx + 4;
    let mut ents = Vec::with_capacity(total_spawn);
    for _ in 0..total_spawn {
        ents.push(world.spawn());
    }
    let e_page0 = ents[0];
    let e_page4_a = ents[high_idx];
    let e_page4_b = ents[high_idx + 1];
    world.insert(e_page0, Position { x: 1, y: 2 }).unwrap();
    world.insert(e_page4_a, Position { x: 40, y: 41 }).unwrap();
    world.insert(e_page4_b, Position { x: 42, y: 43 }).unwrap();

    let kf0 = world.capture_keyframe(0).unwrap();
    let mut peer = World::with_seed(99);
    peer.register_component::<Position>().unwrap();
    peer.seal().unwrap();
    peer.restore_keyframe(&kf0).unwrap();
    assert_eq!(world.state_hash(), peer.state_hash());

    // Remove ALL entities on sparse page 4 while page 0 remains active.
    world.clear_all_dirty_bits();
    world.remove::<Position>(e_page4_a).unwrap();
    world.remove::<Position>(e_page4_b).unwrap();

    let mut d1 = WorldDelta::new();
    world.capture_delta_into(1, &mut d1).unwrap();
    peer.apply_delta(&d1).unwrap();
    assert_eq!(world.state_hash(), peer.state_hash());
    assert_eq!(peer.get::<Position>(e_page4_a).unwrap(), None);
    assert_eq!(peer.get::<Position>(e_page4_b).unwrap(), None);
    assert_eq!(
        peer.get::<Position>(e_page0).unwrap(),
        Some(&Position { x: 1, y: 2 })
    );

    // Subsequent insert on page 4 works cleanly without stale sparse aliasing.
    world.insert(e_page4_a, Position { x: 99, y: 100 }).unwrap();
    let mut d2 = WorldDelta::new();
    world.capture_delta_into(2, &mut d2).unwrap();
    peer.apply_delta(&d2).unwrap();
    assert_eq!(world.state_hash(), peer.state_hash());
    assert_eq!(
        peer.get::<Position>(e_page4_a).unwrap(),
        Some(&Position { x: 99, y: 100 })
    );

    // Now remove ALL remaining entities from the column so `len` drops N -> 0.
    world.remove::<Position>(e_page0).unwrap();
    world.remove::<Position>(e_page4_a).unwrap();
    let mut d3 = WorldDelta::new();
    world.capture_delta_into(3, &mut d3).unwrap();
    peer.apply_delta(&d3).unwrap();

    assert_eq!(world.state_hash(), peer.state_hash());
    assert_eq!(peer.column(Position::COMPONENT_ID).unwrap().len(), 0);
    assert_eq!(peer.get::<Position>(e_page0).unwrap(), None);
    assert_eq!(peer.get::<Position>(e_page4_a).unwrap(), None);
}

// =============================================================================
// 7. Double-Buffered Event Quiet-Tick Decay & Collision-Free Framing (Rev 1)
// =============================================================================

#[test]
fn double_buffered_event_quiet_tick_decay_and_collision_free_framing() {
    let mut src = World::with_seed(11);
    src.register_event::<AlignedDamageEvent>().unwrap();
    src.register_event::<ZstPulseEvent>().unwrap();
    src.seal().unwrap();

    let kf0 = src.capture_keyframe(0).unwrap();
    let mut peer = World::with_seed(11);
    peer.register_event::<AlignedDamageEvent>().unwrap();
    peer.register_event::<ZstPulseEvent>().unwrap();
    peer.seal().unwrap();
    peer.restore_keyframe(&kf0).unwrap();

    let mut delta = WorldDelta::new();

    // Tick 1: emit events.
    src.send_event(AlignedDamageEvent {
        source: 1,
        amount: 50,
    })
    .unwrap();
    src.send_event(ZstPulseEvent).unwrap();
    src.capture_delta_into(1, &mut delta).unwrap();
    peer.apply_delta(&delta).unwrap();
    assert_eq!(src.state_hash(), peer.state_hash());

    // Tick 2 (quiet): swap_event_buffers() ONLY (events move current -> previous).
    src.swap_event_buffers().unwrap();
    src.capture_delta_into(2, &mut delta).unwrap();
    peer.apply_delta(&delta).unwrap();
    assert_eq!(src.state_hash(), peer.state_hash());
    assert_eq!(peer.events::<AlignedDamageEvent>().unwrap().len(), 1);

    // Tick 3 (quiet): swap_event_buffers() ONLY (previous cleared -> both empty).
    src.swap_event_buffers().unwrap();
    src.capture_delta_into(3, &mut delta).unwrap();
    peer.apply_delta(&delta).unwrap();
    assert_eq!(src.state_hash(), peer.state_hash());
    assert!(peer.events::<AlignedDamageEvent>().unwrap().is_empty());
    assert!(peer.events::<ZstPulseEvent>().unwrap().is_empty());

    // Tick 4 (idle): swap_event_buffers() on already-empty queues must stay clean.
    src.swap_event_buffers().unwrap();
    assert_eq!(src.event_store().iter_dirty_ids().count(), 0);
    src.capture_delta_into(4, &mut delta).unwrap();
    peer.apply_delta(&delta).unwrap();
    assert_eq!(src.state_hash(), peer.state_hash());

    // Collision-free framing: (prev=[A], curr=[B]) != (prev=[A, B], curr=[]) for both non-ZST & ZST.
    let mut w_split = World::with_seed(12);
    w_split.register_event::<AlignedDamageEvent>().unwrap();
    w_split.register_event::<ZstPulseEvent>().unwrap();
    w_split.seal().unwrap();

    let mut w_front = World::with_seed(12);
    w_front.register_event::<AlignedDamageEvent>().unwrap();
    w_front.register_event::<ZstPulseEvent>().unwrap();
    w_front.seal().unwrap();

    let evt_a = AlignedDamageEvent {
        source: 1,
        amount: 10,
    };
    let evt_b = AlignedDamageEvent {
        source: 2,
        amount: 20,
    };

    w_split.send_event(evt_a).unwrap();
    w_split.swap_event_buffers().unwrap();
    w_split.send_event(evt_b).unwrap();

    w_front.send_event(evt_a).unwrap();
    w_front.send_event(evt_b).unwrap();
    w_front.swap_event_buffers().unwrap();
    assert_ne!(w_split.state_hash(), w_front.state_hash());

    w_split.clear_events();
    w_front.clear_events();
    assert_eq!(w_split.state_hash(), w_front.state_hash());

    w_split.send_event(ZstPulseEvent).unwrap();
    w_split.swap_event_buffers().unwrap();
    w_split.send_event(ZstPulseEvent).unwrap();

    w_front.send_event(ZstPulseEvent).unwrap();
    w_front.send_event(ZstPulseEvent).unwrap();
    w_front.swap_event_buffers().unwrap();
    assert_ne!(w_split.state_hash(), w_front.state_hash());
}

// =============================================================================
// 8. Rollback Timeline Rewrite & Tail-Wrap FIFO Eviction (Rev 1)
// =============================================================================

#[test]
fn rollback_timeline_rewrite_and_tail_wrap_fifo_eviction() {
    // Part A: Rollback timeline rewrite on the same DeltaRingBuffer.
    let seed = 0x4011_BAC0u64;
    let (mut world, ids) = build_full_world(seed);
    let ring_bytes = if cfg!(miri) {
        512 * 1024
    } else {
        4 * 1024 * 1024
    };
    let total_ticks = if cfg!(miri) { 10u64 } else { 50u64 };
    let kf_tick = if cfg!(miri) { 4u64 } else { 20u64 };
    let replay_end = if cfg!(miri) { 7u64 } else { 35u64 };
    let check_tick = if cfg!(miri) { 5u64 } else { 25u64 };

    let mut ring = DeltaRingBuffer::new(ring_bytes, 128).unwrap();
    let mut kf_saved: Option<WorldKeyframe> = None;

    for tick in 1..=total_ticks {
        step_simulation(&mut world, &ids, tick);
        world.capture_delta(tick, &mut ring).unwrap();
        if tick == kf_tick {
            kf_saved = Some(world.capture_keyframe(kf_tick).unwrap());
        }
    }
    let original_end_hash = world.state_hash();
    let original_check_bytes = ring.get_by_tick(check_tick).unwrap().to_vec();

    // Roll back to keyframe, replay up to replay_end, then diverge through total_ticks into SAME ring.
    world.restore_keyframe(kf_saved.as_ref().unwrap()).unwrap();
    let replayed = world.replay_deltas_from(&ring, replay_end).unwrap();
    assert_eq!(replayed, (replay_end - kf_tick) as usize);

    for tick in (replay_end + 1)..=total_ticks {
        // Divergent input mutation.
        let cfg = world.resource_mut::<ConfigRes>().unwrap();
        cfg.0.get_mut().gravity = cfg.0.get().gravity.wrapping_add(777);
        step_simulation(&mut world, &ids, tick);
        world.capture_delta(tick, &mut ring).unwrap();
    }
    let diverged_end_hash = world.state_hash();
    assert_ne!(original_end_hash, diverged_end_hash);

    // Verify contiguous rewritten timeline in `iter_from_tick` and `get_by_tick`.
    assert_eq!(
        ring.get_by_tick(check_tick).unwrap(),
        original_check_bytes.as_slice()
    );
    let ticks_in_ring: Vec<u64> = ring.iter_from_tick(kf_tick + 1).map(|(t, _)| t).collect();
    let expected_ticks: Vec<u64> = ((kf_tick + 1)..=total_ticks).collect();
    assert_eq!(ticks_in_ring, expected_ticks);

    // Replaying from saved keyframe to total_ticks on a fresh peer matches diverged world bit-for-bit.
    let (mut peer, _) = build_full_world(seed);
    peer.restore_keyframe(kf_saved.as_ref().unwrap()).unwrap();
    assert_eq!(
        peer.replay_deltas_from(&ring, total_ticks).unwrap(),
        (total_ticks - kf_tick) as usize
    );
    assert_eq!(peer.state_hash(), diverged_end_hash);

    // Part B: Tail-wrap FIFO eviction when an oldest entry sits in skipped tail `[write_head..cap)`.
    let mut w = World::with_seed(5);
    w.register_component::<Position>().unwrap();
    w.seal().unwrap();
    let e = w.spawn();
    w.insert(e, Position { x: 0, y: 0 }).unwrap();
    w.clear_all_dirty_bits();

    // Measure exact clean (no-dirty) delta size (header + 3 section counts = 54B) vs dirty delta size.
    let mut probe_clean = WorldDelta::new();
    let clean_len = w.capture_delta_into(1, &mut probe_clean).unwrap();

    w.get_mut::<Position>(e).unwrap().unwrap().x = 1;
    let mut probe_dirty = WorldDelta::new();
    let dirty_len = w.capture_delta_into(2, &mut probe_dirty).unwrap();
    assert!(dirty_len > clean_len * 10);

    // Size the slab to fit 1 dirty + 3 clean entries, leaving a tail smaller than `dirty_len`
    // after wrapping, so an older clean entry sits inside `[write_head .. cap)` when a dirty
    // entry forces wrap-to-0.
    let cap = dirty_len + clean_len * 3 + 10;
    let mut wrap_ring = DeltaRingBuffer::new(cap, 16).unwrap();

    // Tick 1: dirty at [0 .. dirty_len)
    w.get_mut::<Position>(e).unwrap().unwrap().x = 2;
    w.capture_delta(1, &mut wrap_ring).unwrap();
    // Tick 2, 3: clean at [dirty_len .. dirty_len + 2*clean_len)
    w.capture_delta(2, &mut wrap_ring).unwrap();
    w.capture_delta(3, &mut wrap_ring).unwrap();
    // Tick 4: dirty forces wrap-to-0, evicting tick 1 at [0..dirty_len), leaving ticks 2 & 3
    // in the tail [dirty_len .. cap)!
    w.get_mut::<Position>(e).unwrap().unwrap().x = 3;
    w.capture_delta(4, &mut wrap_ring).unwrap();
    let ticks_after_first_wrap: Vec<u64> = wrap_ring.iter_from_tick(0).map(|(t, _)| t).collect();
    assert_eq!(ticks_after_first_wrap, vec![2, 3, 4]);

    // Tick 5: dirty at write_head = dirty_len does NOT fit in remaining tail (only 3*clean_len+10).
    // Wrap-to-0 MUST evict tail entries (ticks 2 & 3) FIRST, then tick 4 at [0..dirty_len)!
    w.get_mut::<Position>(e).unwrap().unwrap().x = 4;
    w.capture_delta(5, &mut wrap_ring).unwrap();
    let ticks_after_tail_wrap: Vec<u64> = wrap_ring.iter_from_tick(0).map(|(t, _)| t).collect();
    assert_eq!(ticks_after_tail_wrap, vec![5]);
    assert_eq!(wrap_ring.oldest_tick(), Some(5));
    assert!(wrap_ring.get_by_tick(2).is_none());
    assert!(wrap_ring.get_by_tick(3).is_none());
    assert!(wrap_ring.get_by_tick(4).is_none());
    assert!(wrap_ring.get_by_tick(5).is_some());
}

// =============================================================================
// 9. Unaligned `&bytes[1..]` Round-Trip & ZST Components/Resources/Events (Miri!)
// =============================================================================

#[test]
fn unaligned_wire_bytes_round_trip_with_align16_and_zst_types() {
    let mut src = World::with_seed(0xA116_0016);
    src.register_component::<AlignedComp16>().unwrap();
    src.register_component::<ZstTag>().unwrap();
    src.register_resource(ConfigRes(PodResource::new(AlignedConfig {
        gravity: -42,
        tick_scale: 120,
    })))
    .unwrap();
    src.register_resource(ZstRes(PodResource::new(ZstMarker)))
        .unwrap();
    src.register_event::<AlignedDamageEvent>().unwrap();
    src.register_event::<ZstPulseEvent>().unwrap();
    src.seal().unwrap();

    let e0 = src.spawn_named("aligned_0").unwrap();
    let e1 = src.spawn_named("aligned_1").unwrap();
    src.insert(
        e0,
        AlignedComp16 {
            a: 0x1111,
            b: 0x2222,
        },
    )
    .unwrap();
    src.insert(
        e1,
        AlignedComp16 {
            a: 0x3333,
            b: 0x4444,
        },
    )
    .unwrap();
    src.insert(e0, ZstTag).unwrap();
    src.insert(e1, ZstTag).unwrap();
    src.send_event(AlignedDamageEvent {
        source: 7,
        amount: 99,
    })
    .unwrap();
    src.send_event(ZstPulseEvent).unwrap();

    // Capture keyframe and copy into an offset-by-1 unaligned buffer.
    let kf = src.capture_keyframe(1).unwrap();
    let mut unaligned_kf = Vec::with_capacity(kf.byte_len() + 1);
    unaligned_kf.push(0xAA);
    unaligned_kf.extend_from_slice(kf.as_bytes());

    let mut dst = World::with_seed(0);
    dst.register_component::<AlignedComp16>().unwrap();
    dst.register_component::<ZstTag>().unwrap();
    dst.register_resource(ConfigRes(PodResource::new(AlignedConfig::default())))
        .unwrap();
    dst.register_resource(ZstRes(PodResource::new(ZstMarker)))
        .unwrap();
    dst.register_event::<AlignedDamageEvent>().unwrap();
    dst.register_event::<ZstPulseEvent>().unwrap();
    dst.seal().unwrap();

    dst.restore_keyframe_bytes(&unaligned_kf[1..]).unwrap();
    assert_eq!(src.state_hash(), dst.state_hash());
    assert_eq!(
        dst.get::<AlignedComp16>(e0).unwrap(),
        Some(&AlignedComp16 {
            a: 0x1111,
            b: 0x2222
        })
    );

    // Mutate and apply delta from an offset-by-1 unaligned buffer.
    src.clear_all_dirty_bits();
    src.get_mut::<AlignedComp16>(e1).unwrap().unwrap().a = 0xDEAD_BEEF;
    src.remove::<ZstTag>(e0).unwrap();
    src.resource_mut::<ConfigRes>().unwrap().0.get_mut().gravity = -999;
    src.swap_event_buffers().unwrap();
    src.send_event(AlignedDamageEvent {
        source: 8,
        amount: 123,
    })
    .unwrap();
    src.send_event(ZstPulseEvent).unwrap();

    let mut delta = WorldDelta::new();
    src.capture_delta_into(2, &mut delta).unwrap();
    let mut unaligned_delta = Vec::with_capacity(delta.byte_len() + 1);
    unaligned_delta.push(0xBB);
    unaligned_delta.extend_from_slice(delta.as_bytes());

    dst.apply_delta_bytes(&unaligned_delta[1..]).unwrap();
    assert_eq!(src.state_hash(), dst.state_hash());
    assert_eq!(dst.get::<ZstTag>(e0).unwrap(), None);
    assert_eq!(dst.get::<ZstTag>(e1).unwrap(), Some(&ZstTag));
    assert_eq!(
        dst.get::<AlignedComp16>(e1).unwrap(),
        Some(&AlignedComp16 {
            a: 0xDEAD_BEEF,
            b: 0x4444
        })
    );
}
