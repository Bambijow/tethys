//! Dedicated zero-allocation proof suite for `tethys-ecs` hot-path snapshot operations.
//!
//! Uses a custom `#[global_allocator]` wrapping [`std::alloc::System`] to mechanically prove
//! **0 heap allocations** across:
//! - `World::state_hash()` (including streaming a 16 KiB POD resource & active double-buffered events)
//! - `World::capture_delta()` into a pre-allocated `DeltaRingBuffer` (100 consecutive ticks)
//! - `World::capture_delta_into()` into a reusable `WorldDelta`
//! - `World::apply_delta()` and `World::apply_delta_bytes()`
//! - `World::capture_keyframe_into()` into a reusable `WorldKeyframe`
//! - `World::restore_keyframe()` (including populated `StableNameTable` & active double-buffered events)
//! - Steady-state `restore_keyframe()` above the 16,384-slot stack bitset tier (`17,000` slots)

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use tethys_ecs::{
    ByteSink, ComponentId, DeltaRingBuffer, EcsResult, EntityId, EventId, PodResource, ResourceId,
    SimComponent, SimEvent, SimResource, Snapshotable, World, WorldDelta, WorldKeyframe,
};

struct CountingAllocator;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static TEST_SERIALIZE: Mutex<()> = Mutex::new(());

#[allow(unsafe_code)]
// SAFETY: Delegates all allocation operations directly to `std::alloc::System` with identical
// layout/pointer invariants while incrementing an atomic counter.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarded directly to `System::alloc` with caller's valid `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarded directly to `System::alloc_zeroed` with caller's valid `layout`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarded directly to `System::realloc` with caller's valid pointer/layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded directly to `System::dealloc` with caller's valid pointer/layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let before = ALLOC_CALLS.load(Ordering::SeqCst);
    let result = f();
    let after = ALLOC_CALLS.load(Ordering::SeqCst);
    let delta = after - before;
    assert_eq!(
        delta, 0,
        "expected 0 heap allocations during `{label}`, observed {delta}"
    );
    result
}

// =============================================================================
// 6 POD components + >= 16 KiB POD resource + double-buffered SimEvent
// =============================================================================

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Transform3D {
    pos: [f32; 3],
    rot: [f32; 4],
    scale: [f32; 3],
}

impl SimComponent for Transform3D {
    const COMPONENT_ID: ComponentId = ComponentId(0);
    const NAME: &'static str = "Transform3D";
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Velocity3D {
    vel: [f32; 3],
}

impl SimComponent for Velocity3D {
    const COMPONENT_ID: ComponentId = ComponentId(1);
    const NAME: &'static str = "Velocity3D";
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct Health {
    current: i32,
    max: i32,
}

impl SimComponent for Health {
    const COMPONENT_ID: ComponentId = ComponentId(2);
    const NAME: &'static str = "Health";
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct AiState {
    state: u32,
    target: u32,
    cooldown: f32,
    priority: f32,
}

impl SimComponent for AiState {
    const COMPONENT_ID: ComponentId = ComponentId(3);
    const NAME: &'static str = "AiState";
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct CombatStats {
    attack: f32,
    defense: f32,
    range: f32,
    speed: f32,
    crit: f32,
    armor: f32,
}

impl SimComponent for CombatStats {
    const COMPONENT_ID: ComponentId = ComponentId(4);
    const NAME: &'static str = "CombatStats";
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct TagMask {
    bits: u32,
}

impl SimComponent for TagMask {
    const COMPONENT_ID: ComponentId = ComponentId(5);
    const NAME: &'static str = "TagMask";
}

/// 16 KiB POD resource proving streaming hash/snapshot/restore with zero heap allocation.
#[repr(C)]
#[derive(Copy, Clone, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct FogOfWarGrid([[[u8; 32]; 32]; 16]);

const _: () = {
    assert!(core::mem::size_of::<FogOfWarGrid>() == 16_384);
};

impl FogOfWarGrid {
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::bytes_of_mut(self)
    }
}

struct FogOfWarResource(PodResource<FogOfWarGrid>);

impl Snapshotable for FogOfWarResource {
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

impl SimResource for FogOfWarResource {
    const RESOURCE_ID: ResourceId = ResourceId(0);
    const NAME: &'static str = "FogOfWarResource";
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct CombatEvent {
    attacker: u32,
    defender: u32,
    damage: u32,
    flags: u32,
}

impl SimEvent for CombatEvent {
    const EVENT_ID: EventId = EventId(0);
    const NAME: &'static str = "CombatEvent";
}

const ENTITY_COUNT: usize = if cfg!(miri) { 64 } else { 5_000 };
const MUTATED_PER_TICK: usize = if cfg!(miri) { 16 } else { 1_000 };
const NAMED_COUNT: usize = if cfg!(miri) { 8 } else { 64 };
const DELTA_TICKS: u64 = if cfg!(miri) { 4 } else { 100 };

fn build_sealed_world(seed: u64) -> World {
    let mut world = World::with_seed(seed);
    world.register_component::<Transform3D>().unwrap();
    world.register_component::<Velocity3D>().unwrap();
    world.register_component::<Health>().unwrap();
    world.register_component::<AiState>().unwrap();
    world.register_component::<CombatStats>().unwrap();
    world.register_component::<TagMask>().unwrap();
    world
        .register_resource(FogOfWarResource(PodResource::new(FogOfWarGrid::default())))
        .unwrap();
    world.register_event::<CombatEvent>().unwrap();
    world.seal().unwrap();
    world
}

fn populate_world(world: &mut World) -> Vec<EntityId> {
    let mut entities = Vec::with_capacity(ENTITY_COUNT);
    for i in 0..ENTITY_COUNT {
        let e = world.spawn();
        let f = i as f32;
        world
            .insert(
                e,
                Transform3D {
                    pos: [f, f * 0.5, -f * 0.25],
                    rot: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                },
            )
            .unwrap();
        world
            .insert(
                e,
                Velocity3D {
                    vel: [1.0, -0.5, 0.25],
                },
            )
            .unwrap();
        world
            .insert(
                e,
                Health {
                    current: 100,
                    max: 100,
                },
            )
            .unwrap();
        world
            .insert(
                e,
                AiState {
                    state: (i % 4) as u32,
                    target: ((i + 1) % ENTITY_COUNT) as u32,
                    cooldown: 0.5,
                    priority: 1.0,
                },
            )
            .unwrap();
        world
            .insert(
                e,
                CombatStats {
                    attack: 12.0,
                    defense: 8.0,
                    range: 5.0,
                    speed: 3.5,
                    crit: 0.15,
                    armor: 4.0,
                },
            )
            .unwrap();
        world
            .insert(
                e,
                TagMask {
                    bits: (i as u32) & 0xFF,
                },
            )
            .unwrap();
        if i < NAMED_COUNT {
            // Fixed-width 13-byte ASCII names so steady-state renames reuse exact string capacity.
            world
                .set_stable_name(e, format!("unit_{i:04}_v00"))
                .unwrap();
        }
        entities.push(e);
    }

    // Populate both `previous` and `current` double-buffered event queues (4 events each).
    for k in 0..4u32 {
        world
            .send_event(CombatEvent {
                attacker: k,
                defender: k + 1,
                damage: 10 + k,
                flags: 1,
            })
            .unwrap();
    }
    world.swap_event_buffers().unwrap();
    for k in 0..4u32 {
        world
            .send_event(CombatEvent {
                attacker: k + 10,
                defender: k + 11,
                damage: 20 + k,
                flags: 2,
            })
            .unwrap();
    }

    // Mutate the 16 KiB resource.
    let fog = world.resource_mut::<FogOfWarResource>().unwrap();
    let fog_bytes = fog.0.get_mut().as_bytes_mut();
    fog_bytes[0] = 0xAA;
    fog_bytes[8_192] = 0xBB;
    fog_bytes[16_383] = 0xCC;

    entities
}

fn mutate_steady_state(world: &mut World, entities: &[EntityId], tick: u64) {
    let start = ((tick as usize) * MUTATED_PER_TICK) % entities.len();
    let tick_u32 = tick as u32;

    for offset in 0..MUTATED_PER_TICK {
        let idx = (start + offset) % entities.len();
        let e = entities[idx];

        if let Some(t) = world.get_mut::<Transform3D>(e).unwrap() {
            t.pos[0] += 0.25;
        }
        if let Some(v) = world.get_mut::<Velocity3D>(e).unwrap() {
            v.vel[1] -= 0.05;
        }
        if let Some(h) = world.get_mut::<Health>(e).unwrap() {
            h.current = (h.current - 1).max(1);
        }
        if let Some(ai) = world.get_mut::<AiState>(e).unwrap() {
            ai.state = tick_u32 & 7;
        }
        if let Some(cs) = world.get_mut::<CombatStats>(e).unwrap() {
            cs.armor += 0.1;
        }
        if let Some(tag) = world.get_mut::<TagMask>(e).unwrap() {
            tag.bits ^= tick_u32;
        }
    }

    // Mutate 16 KiB POD resource across boundaries.
    let fog = world.resource_mut::<FogOfWarResource>().unwrap();
    let byte_idx = (tick as usize * 257) % 16_384;
    let fog_bytes = fog.0.get_mut().as_bytes_mut();
    fog_bytes[byte_idx] ^= (tick & 0xFF) as u8;
    fog_bytes[16_383] = (tick & 0xFF) as u8;

    // Advance double-buffered events while keeping both `previous` and `current` non-empty
    // and within pre-warmed capacity (4 events per buffer).
    world.swap_event_buffers().unwrap();
    for k in 0..4u32 {
        world
            .send_event(CombatEvent {
                attacker: tick_u32 + k,
                defender: tick_u32 + k + 1,
                damage: 5 + k,
                flags: tick_u32 & 3,
            })
            .unwrap();
    }
}

#[test]
fn hot_path_snapshot_operations_perform_zero_heap_allocations() {
    let _guard = TEST_SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());

    let mut world = build_sealed_world(0xA110_C001);
    let entities = populate_world(&mut world);

    // Pre-allocate ring buffer, reusable WorldDelta, reusable WorldKeyframe, and peer World.
    let ring_bytes = if cfg!(miri) {
        256 * 1024
    } else {
        16 * 1024 * 1024
    };
    let mut ring = DeltaRingBuffer::new(ring_bytes, 128).unwrap();
    let mut delta = WorldDelta::with_capacity(if cfg!(miri) {
        128 * 1024
    } else {
        2 * 1024 * 1024
    });
    let mut kf = WorldKeyframe::with_capacity(if cfg!(miri) {
        256 * 1024
    } else {
        4 * 1024 * 1024
    });

    // Warm up keyframe + peer world (1 full restore cycle establishes page/name/event capacities).
    let _ = world.capture_keyframe_into(0, &mut kf).unwrap();
    let mut peer = build_sealed_world(0xA110_C001);
    peer.restore_keyframe(&kf).unwrap();
    assert_eq!(world.state_hash(), peer.state_hash());

    // Warm up one delta capture + apply cycle.
    mutate_steady_state(&mut world, &entities, 1);
    world.set_stable_name(entities[0], "unit_0000_v01").unwrap();
    let _ = world.capture_delta_into(1, &mut delta).unwrap();
    peer.apply_delta(&delta).unwrap();
    assert_eq!(world.state_hash(), peer.state_hash());

    // Warm up ring buffer once.
    mutate_steady_state(&mut world, &entities, 2);
    let _ = world.capture_delta(2, &mut ring).unwrap();
    peer.apply_delta_bytes(ring.get_by_tick(2).unwrap())
        .unwrap();
    assert_eq!(world.state_hash(), peer.state_hash());

    // -------------------------------------------------------------------------
    // 1. state_hash() — 0 heap allocations (including 16 KiB resource + active events)
    // -------------------------------------------------------------------------
    let h1 = assert_zero_allocs("world.state_hash()", || world.state_hash());
    let h2 = assert_zero_allocs("peer.state_hash()", || peer.state_hash());
    assert_eq!(h1, h2);

    // -------------------------------------------------------------------------
    // 2. capture_delta() into DeltaRingBuffer + apply_delta_bytes() for DELTA_TICKS ticks
    // -------------------------------------------------------------------------
    let mut current_tick = 3u64;
    for step in 0..DELTA_TICKS {
        let tick = current_tick;
        current_tick += 1;

        // Perform steady-state mutations (20% entities + 16 KiB resource + active events).
        mutate_steady_state(&mut world, &entities, tick);

        // Rename a named entity with a fixed-length string outside the capture closure so
        // `names_dirty` is exercised in steady state (String creation happens outside capture).
        let target_idx = (step as usize) % NAMED_COUNT;
        let version = ((step % 90) + 10) as u32;
        let new_name = format!("unit_{target_idx:04}_v{version:02}");
        world
            .set_stable_name(entities[target_idx], new_name)
            .unwrap();

        let written = assert_zero_allocs("world.capture_delta(ring)", || {
            world.capture_delta(tick, &mut ring).unwrap()
        });
        assert!(written > 48);

        let raw = ring.get_by_tick(tick).unwrap();
        assert_zero_allocs("peer.apply_delta_bytes(ring)", || {
            peer.apply_delta_bytes(raw).unwrap();
        });

        let hw = assert_zero_allocs("world.state_hash() after delta", || world.state_hash());
        let hp = assert_zero_allocs("peer.state_hash() after delta", || peer.state_hash());
        assert_eq!(hw, hp);
    }

    // -------------------------------------------------------------------------
    // 3. capture_delta_into() + apply_delta() — 0 heap allocations
    // -------------------------------------------------------------------------
    let delta_tick = current_tick;
    current_tick += 1;
    mutate_steady_state(&mut world, &entities, delta_tick);
    let _ = assert_zero_allocs("world.capture_delta_into()", || {
        world.capture_delta_into(delta_tick, &mut delta).unwrap()
    });
    assert_zero_allocs("peer.apply_delta()", || {
        peer.apply_delta(&delta).unwrap();
    });
    assert_eq!(
        assert_zero_allocs("world.state_hash() post capture_delta_into", || world
            .state_hash()),
        assert_zero_allocs("peer.state_hash() post apply_delta", || peer.state_hash())
    );

    // -------------------------------------------------------------------------
    // 4. capture_keyframe_into() + restore_keyframe() — 0 heap allocations
    // -------------------------------------------------------------------------
    let kf_tick = current_tick;
    let _ = assert_zero_allocs("world.capture_keyframe_into()", || {
        world.capture_keyframe_into(kf_tick, &mut kf).unwrap()
    });
    assert_zero_allocs("peer.restore_keyframe()", || {
        peer.restore_keyframe(&kf).unwrap();
    });
    assert_eq!(
        assert_zero_allocs("world.state_hash() post kf", || world.state_hash()),
        assert_zero_allocs("peer.state_hash() post kf", || peer.state_hash())
    );
}

#[cfg(not(miri))]
#[test]
fn restore_keyframe_above_16384_slots_performs_zero_allocations_in_steady_state() {
    let _guard = TEST_SERIALIZE.lock().unwrap_or_else(|e| e.into_inner());

    const LARGE_SLOTS: usize = 17_000;

    let mut source = World::with_seed(0x1700_0000);
    source.register_component::<TagMask>().unwrap();
    source.seal().unwrap();

    for i in 0..LARGE_SLOTS {
        let e = source.spawn();
        if i % 8 == 0 {
            source.insert(e, TagMask { bits: i as u32 }).unwrap();
        }
    }
    // Create a few freed slots so `validate_wire_allocator` exercises the >16,384-slot bitset.
    let mut to_despawn = Vec::new();
    for (idx, e) in source.iter_entities().enumerate() {
        if idx % 100 == 0 {
            to_despawn.push(e);
        }
    }
    for e in to_despawn {
        source.despawn(e).unwrap();
    }

    let kf = source.capture_keyframe(1).unwrap();

    let mut peer = World::with_seed(0x1700_0000);
    peer.register_component::<TagMask>().unwrap();
    peer.seal().unwrap();

    // First restore warms up `validator_scratch` + allocator + column buffers.
    peer.restore_keyframe(&kf).unwrap();
    assert_eq!(source.state_hash(), peer.state_hash());

    // Second restore in steady state must perform strictly 0 heap allocations.
    assert_zero_allocs("peer.restore_keyframe(>16384 slots steady-state)", || {
        peer.restore_keyframe(&kf).unwrap();
    });
    assert_eq!(
        assert_zero_allocs("source.state_hash(>16384)", || source.state_hash()),
        assert_zero_allocs("peer.state_hash(>16384)", || peer.state_hash())
    );
}
