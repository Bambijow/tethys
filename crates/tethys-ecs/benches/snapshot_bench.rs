//! Criterion benchmark suite for `tethys-ecs` deterministic snapshotting and hashing.
//!
//! Workload matches RFC-001 §6.1 / Issue #3 AC-1:
//! - 5,000 live entities
//! - 6 POD components (`Transform3D`, `Velocity3D`, `Health`, `AiState`, `CombatStats`, `TagMask`)
//! - 20% entity mutation rate (1,000 entities per tick in a deterministic rolling window)

use core::cell::{Cell, RefCell};

use criterion::{BatchSize, Criterion, black_box, criterion_group, criterion_main};
use tethys_ecs::{
    ComponentId, DeltaRingBuffer, EntityId, SimComponent, World, WorldDelta, WorldKeyframe,
};

const ENTITY_COUNT: usize = 5_000;
const MUTATED_PER_TICK: usize = 1_000; // 20% of 5,000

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

const _: () = {
    assert!(core::mem::size_of::<Transform3D>() == 40);
    assert!(core::mem::size_of::<Velocity3D>() == 12);
    assert!(core::mem::size_of::<Health>() == 8);
    assert!(core::mem::size_of::<AiState>() == 16);
    assert!(core::mem::size_of::<CombatStats>() == 24);
    assert!(core::mem::size_of::<TagMask>() == 4);
};

fn build_sealed_world(seed: u64) -> World {
    let mut world = World::with_seed(seed);
    world.register_component::<Transform3D>().unwrap();
    world.register_component::<Velocity3D>().unwrap();
    world.register_component::<Health>().unwrap();
    world.register_component::<AiState>().unwrap();
    world.register_component::<CombatStats>().unwrap();
    world.register_component::<TagMask>().unwrap();
    world.seal().unwrap();
    world
}

fn build_populated_world(seed: u64) -> (World, Vec<EntityId>) {
    let mut world = build_sealed_world(seed);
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
        entities.push(e);
    }

    world.clear_all_dirty_bits();
    (world, entities)
}

fn mutate_20pct_window(world: &mut World, entities: &[EntityId], tick: u64) {
    let start = ((tick as usize) * MUTATED_PER_TICK) % entities.len();
    let delta_f = ((tick & 0xFF) as f32) * 0.01;
    let tick_u32 = tick as u32;

    for offset in 0..MUTATED_PER_TICK {
        let idx = (start + offset) % entities.len();
        let e = entities[idx];

        if let Some(t) = world.get_mut::<Transform3D>(e).unwrap() {
            t.pos[0] += 0.125 + delta_f;
            t.pos[1] -= 0.0625;
        }
        if let Some(v) = world.get_mut::<Velocity3D>(e).unwrap() {
            v.vel[0] += 0.01;
        }
        if let Some(h) = world.get_mut::<Health>(e).unwrap() {
            h.current = (h.current - 1).max(1);
        }
        if let Some(ai) = world.get_mut::<AiState>(e).unwrap() {
            ai.state = tick_u32 & 7;
            ai.cooldown += 0.016;
        }
        if let Some(cs) = world.get_mut::<CombatStats>(e).unwrap() {
            cs.armor += 0.05;
        }
        if let Some(tag) = world.get_mut::<TagMask>(e).unwrap() {
            tag.bits ^= tick_u32;
        }
    }
}

fn bench_snapshot_suite(c: &mut Criterion) {
    // 1. capture_delta on 5,000 entities with 20% (1,000 entities) mutated in a rolling window.
    //    Uses `BatchSize::PerIteration` with `RefCell` so the 1,000-entity mutation runs in
    //    setup (excluded from timing) without cloning `World`, measuring strictly `capture_delta`.
    {
        let (mut world, entities) = build_populated_world(0x5EED_0001);
        let mut ring = DeltaRingBuffer::new(16 * 1024 * 1024, 64).unwrap();

        // Warm up ring buffer once.
        mutate_20pct_window(&mut world, &entities, 1);
        let _ = world.capture_delta(1, &mut ring).unwrap();

        let world = RefCell::new(world);
        let ring = RefCell::new(ring);
        let tick = Cell::new(2u64);

        c.bench_function("capture_delta_5000_entities_20pct_mutated", |b| {
            b.iter_batched(
                || {
                    let t = tick.get();
                    tick.set(t + 1);
                    mutate_20pct_window(&mut world.borrow_mut(), &entities, t);
                    t
                },
                |t| {
                    let written = world
                        .borrow_mut()
                        .capture_delta(t, &mut ring.borrow_mut())
                        .unwrap();
                    black_box(written)
                },
                BatchSize::PerIteration,
            );
        });
    }

    // 2. capture_keyframe_into on 5,000 entities into a pre-warmed WorldKeyframe.
    {
        let (world, _entities) = build_populated_world(0x5EED_0002);
        let mut kf = WorldKeyframe::with_capacity(2 * 1024 * 1024);
        let _ = world.capture_keyframe_into(0, &mut kf).unwrap();

        c.bench_function("capture_keyframe_into_5000_entities", |b| {
            b.iter(|| {
                let written = world.capture_keyframe_into(1, &mut kf).unwrap();
                black_box(written)
            });
        });
    }

    // 3. restore_keyframe in-place on 5,000 entities into a pre-warmed peer World.
    {
        let (source, _entities) = build_populated_world(0x5EED_0003);
        let kf = source.capture_keyframe(1).unwrap();
        let mut peer = build_sealed_world(0x5EED_0003);
        peer.restore_keyframe(&kf).unwrap();

        c.bench_function("restore_keyframe_5000_entities", |b| {
            b.iter(|| {
                peer.restore_keyframe(black_box(&kf)).unwrap();
            });
        });
    }

    // 4. apply_delta in-place on 5,000 entities (20% mutated).
    {
        let (mut source, entities) = build_populated_world(0x5EED_0004);
        let kf0 = source.capture_keyframe(0).unwrap();

        mutate_20pct_window(&mut source, &entities, 1);
        let mut delta = WorldDelta::with_capacity(512 * 1024);
        let _ = source.capture_delta_into(1, &mut delta).unwrap();
        let mut delta_bytes = delta.as_bytes().to_vec();

        let mut peer = build_sealed_world(0x5EED_0004);
        peer.restore_keyframe(&kf0).unwrap();
        let mut next_tick = 1u64;

        c.bench_function("apply_delta_5000_entities_20pct", |b| {
            b.iter(|| {
                // Patch only the u64 LE tick at header bytes [8..16] so the identical
                // data-only 20%-dirty delta satisfies strict tick continuity each iteration.
                delta_bytes[8..16].copy_from_slice(&next_tick.to_le_bytes());
                peer.apply_delta_bytes(black_box(&delta_bytes)).unwrap();
                next_tick += 1;
            });
        });
    }

    // 5. state_hash on 5,000 entities × 6 POD components.
    {
        let (world, _entities) = build_populated_world(0x5EED_0005);

        c.bench_function("state_hash_5000_entities", |b| {
            b.iter(|| black_box(world.state_hash()));
        });
    }
}

criterion_group!(benches, bench_snapshot_suite);
criterion_main!(benches);
