//! Mandatory invariant, determinism, and Miri regression test suite for `tethys-ecs`.

use std::collections::BTreeSet;

use tethys_core::{FixedTick, SimRng, SimRngState};
use tethys_ecs::{
    ComponentId, EcsError, EcsResult, EntityId, EventId, EventQueue, PAGE_SIZE, PodResource,
    ResourceId, SimComponent, SimEvent, SimResource, Snapshotable, World, restore_pod_from,
    snapshot_pod_into,
};

// -----------------------------------------------------------------------------
// Shared deterministic test components, resources, and events
// -----------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct Position {
    x: i32,
    y: i32,
}

impl SimComponent for Position {
    const COMPONENT_ID: ComponentId = ComponentId(0);
    const NAME: &'static str = "Position";
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct Velocity {
    dx: i32,
    dy: i32,
}

impl SimComponent for Velocity {
    const COMPONENT_ID: ComponentId = ComponentId(1);
    const NAME: &'static str = "Velocity";
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct Health {
    hp: i32,
}

impl SimComponent for Health {
    const COMPONENT_ID: ComponentId = ComponentId(2);
    const NAME: &'static str = "Health";
}

/// 24-byte non-power-of-two stride (`[f32; 6]`), yielding 170 slots per 4 KiB page.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Transform24 {
    data: [f32; 6],
}

impl SimComponent for Transform24 {
    const COMPONENT_ID: ComponentId = ComponentId(3);
    const NAME: &'static str = "Transform24";
}

/// Zero-sized `SimComponent` marker.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct ZstTag;

impl SimComponent for ZstTag {
    const COMPONENT_ID: ComponentId = ComponentId(4);
    const NAME: &'static str = "ZstTag";
}

/// Deliberate layout mismatch alias sharing `Position`'s `ComponentId(0)` with a 16-byte layout.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct WrongLayoutPosition {
    x: i64,
    y: i64,
}

impl SimComponent for WrongLayoutPosition {
    const COMPONENT_ID: ComponentId = ComponentId(0);
    const NAME: &'static str = "WrongLayoutPosition";
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedDamageEvent {
    source_id: u64,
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

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedWorldConfig {
    gravity: i64,
    max_steps: u64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct WorldConfigResource(PodResource<AlignedWorldConfig>);

impl Snapshotable for WorldConfigResource {
    fn snapshot_size(&self) -> usize {
        self.0.snapshot_size()
    }

    fn write_snapshot(&self, out: &mut [u8]) -> EcsResult<usize> {
        self.0.write_snapshot(out)
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        self.0.restore_snapshot(bytes)
    }
}

impl SimResource for WorldConfigResource {
    const RESOURCE_ID: ResourceId = ResourceId(0);
    const NAME: &'static str = "WorldConfig";
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct ZstConfigMarker;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct ZstResource(PodResource<ZstConfigMarker>);

impl Snapshotable for ZstResource {
    fn snapshot_size(&self) -> usize {
        self.0.snapshot_size()
    }

    fn write_snapshot(&self, out: &mut [u8]) -> EcsResult<usize> {
        self.0.write_snapshot(out)
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        self.0.restore_snapshot(bytes)
    }
}

impl SimResource for ZstResource {
    const RESOURCE_ID: ResourceId = ResourceId(1);
    const NAME: &'static str = "ZstResource";
}

/// Non-`Pod` `Snapshotable` resource wrapping `tethys_core::SimRng` and `tethys_core::FixedTick`.
struct SimClockAndRngResource {
    rng: SimRng,
    tick: FixedTick,
}

impl Snapshotable for SimClockAndRngResource {
    fn snapshot_size(&self) -> usize {
        // SimRngState (32 seed + 8 stream + 16 word_pos = 56) + FixedTick (size_of::<FixedTick>())
        56 + core::mem::size_of::<FixedTick>()
    }

    fn write_snapshot(&self, out: &mut [u8]) -> EcsResult<usize> {
        let needed = self.snapshot_size();
        if out.len() < needed {
            return Err(EcsError::SnapshotCorrupt {
                reason: "output buffer too small for SimClockAndRngResource snapshot",
            });
        }
        let state = self.rng.snapshot();
        out[0..32].copy_from_slice(&state.seed);
        out[32..40].copy_from_slice(&state.stream.to_le_bytes());
        out[40..56].copy_from_slice(&state.word_pos.to_le_bytes());
        snapshot_pod_into(&self.tick, &mut out[56..needed])?;
        Ok(needed)
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        let needed = self.snapshot_size();
        if bytes.len() != needed {
            return Err(EcsError::SnapshotCorrupt {
                reason: "SimClockAndRngResource snapshot byte length mismatch",
            });
        }
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&bytes[0..32]);
        let mut stream_bytes = [0u8; 8];
        stream_bytes.copy_from_slice(&bytes[32..40]);
        let mut word_pos_bytes = [0u8; 16];
        word_pos_bytes.copy_from_slice(&bytes[40..56]);
        self.rng.restore(&SimRngState {
            seed,
            stream: u64::from_le_bytes(stream_bytes),
            word_pos: u128::from_le_bytes(word_pos_bytes),
        });
        restore_pod_from(&mut self.tick, &bytes[56..needed])?;
        Ok(())
    }
}

impl SimResource for SimClockAndRngResource {
    const RESOURCE_ID: ResourceId = ResourceId(2);
    const NAME: &'static str = "SimClockAndRng";
}

// -----------------------------------------------------------------------------
// 1. Deterministic query order across two independent Worlds
// -----------------------------------------------------------------------------

fn run_deterministic_workload() -> Vec<(EntityId, Position, Velocity)> {
    let mut world = World::new();
    world.register_component::<Position>().unwrap();
    world.register_component::<Velocity>().unwrap();
    world.register_component::<Health>().unwrap();
    world.seal().unwrap();

    let mut entities = Vec::new();
    for i in 0..24_i32 {
        let e = world.spawn();
        entities.push(e);
        world.insert(e, Position { x: i, y: i * 2 }).unwrap();
        if i % 2 == 0 {
            world.insert(e, Velocity { dx: i + 1, dy: -i }).unwrap();
        }
    }

    // Despawn a subset and respawn to exercise FIFO recycling & swap-remove determinism.
    for &idx in &[2_usize, 7, 11, 18] {
        world.despawn(entities[idx]).unwrap();
    }
    for i in 0..4_i32 {
        let recycled = world.spawn();
        world
            .insert(
                recycled,
                Position {
                    x: 100 + i,
                    y: 200 + i,
                },
            )
            .unwrap();
        world
            .insert(
                recycled,
                Velocity {
                    dx: 10 + i,
                    dy: 20 + i,
                },
            )
            .unwrap();
    }

    // Make Position and Velocity equal length to exercise `(len, ComponentId)` tie-breaking.
    let mut to_strip = Vec::new();
    for (e, _, vel) in world
        .query::<(EntityId, &Position, Option<&Velocity>)>()
        .unwrap()
    {
        if vel.is_none() {
            to_strip.push(e);
        }
    }
    for e in to_strip {
        world.remove::<Position>(e).unwrap();
    }
    assert_eq!(
        world.column(Position::COMPONENT_ID).unwrap().len(),
        world.column(Velocity::COMPONENT_ID).unwrap().len()
    );

    let seq_pos_vel: Vec<(EntityId, Position, Velocity)> = world
        .query::<(EntityId, &Position, &Velocity)>()
        .unwrap()
        .map(|(e, p, v)| (e, *p, *v))
        .collect();
    let seq_vel_pos: Vec<(EntityId, Position, Velocity)> = world
        .query::<(EntityId, &Velocity, &Position)>()
        .unwrap()
        .map(|(e, v, p)| (e, *p, *v))
        .collect();
    // Tie-break must choose Position (ComponentId(0)) regardless of tuple argument order.
    assert_eq!(seq_pos_vel, seq_vel_pos);

    seq_pos_vel
}

#[test]
fn deterministic_query_order_across_two_independent_worlds() {
    let run_a = run_deterministic_workload();
    let run_b = run_deterministic_workload();
    assert!(!run_a.is_empty());
    assert_eq!(run_a, run_b);
}

// -----------------------------------------------------------------------------
// 2. Non-power-of-two 24-byte stride & canonical blake3 Page4K parity
// -----------------------------------------------------------------------------

#[test]
fn non_power_of_two_24_byte_stride_and_canonical_blake3_page_parity() {
    assert_eq!(core::mem::size_of::<Transform24>(), 24);
    assert_eq!(core::mem::align_of::<Transform24>(), 4);
    assert_eq!(PAGE_SIZE / 24, 170);

    let mut churned = World::new();
    churned.register_component::<Transform24>().unwrap();
    churned.seal().unwrap();

    // Insert 210 entities -> Page 0 (170 slots) + Page 1 (40 slots).
    let mut entities = Vec::with_capacity(210);
    for i in 0..210_u32 {
        let e = churned.spawn();
        let f = i as f32;
        churned
            .insert(
                e,
                Transform24 {
                    data: [f, f + 1.0, f + 2.0, f + 3.0, f + 4.0, f + 5.0],
                },
            )
            .unwrap();
        entities.push(e);
    }

    let col = churned.column(Transform24::COMPONENT_ID).unwrap();
    assert_eq!(col.dense_data().slots_per_page(), 170);
    assert_eq!(col.dense_data().live_pages(), 2);
    assert_eq!(col.dense_data().allocated_pages(), 2);

    // Churn via swap_remove / despawn across the Page 0 <-> Page 1 boundary and verify
    // each single removal marks at most 2 dirty pages per buffer.
    for &idx in &[0_usize, 5, 42, 169, 170, 180] {
        churned.clear_all_dirty_bits();
        churned.despawn(entities[idx]).unwrap();
        let col = churned.column(Transform24::COMPONENT_ID).unwrap();
        assert!(col.dirty_data_pages().count() <= 2);
        assert!(col.dirty_entity_pages().count() <= 2);
        assert!(col.dirty_sparse_pages().count() <= 2);
    }

    // Drain remaining entities above 170 so live_pages drops from 2 -> 1 while capacity is retained.
    while churned.column(Transform24::COMPONENT_ID).unwrap().len() > 170 {
        let last_entity = churned
            .column(Transform24::COMPONENT_ID)
            .unwrap()
            .dense_entities()
            .get((churned.column(Transform24::COMPONENT_ID).unwrap().len() - 1) as usize)
            .unwrap();
        churned.clear_all_dirty_bits();
        churned.remove::<Transform24>(last_entity).unwrap();
        let col = churned.column(Transform24::COMPONENT_ID).unwrap();
        assert!(col.dirty_data_pages().count() <= 2);
        assert!(col.dirty_entity_pages().count() <= 2);
        assert!(col.dirty_sparse_pages().count() <= 2);
    }

    let churned_col = churned.column(Transform24::COMPONENT_ID).unwrap();
    assert_eq!(churned_col.len(), 170);
    assert_eq!(churned_col.dense_data().live_pages(), 1);
    assert!(churned_col.dense_data().allocated_pages() >= churned_col.dense_data().live_pages());
    assert_eq!(churned_col.dense_data().allocated_pages(), 2);

    // Vacated Page 1 must be canonically zeroed.
    let zero_page_hash = blake3::hash(&[0u8; PAGE_SIZE]);
    assert_eq!(
        blake3::hash(churned_col.dense_data().page_bytes(1).unwrap()),
        zero_page_hash
    );

    // Build a fresh World with the exact same dense sequence of 170 Transform24 values.
    let dense_values: Vec<Transform24> = churned_col
        .iter::<Transform24>()
        .unwrap()
        .map(|(_, v)| *v)
        .collect();
    assert_eq!(dense_values.len(), 170);

    let mut fresh = World::new();
    fresh.register_component::<Transform24>().unwrap();
    fresh.seal().unwrap();
    for val in dense_values {
        let e = fresh.spawn();
        fresh.insert(e, val).unwrap();
    }

    let fresh_col = fresh.column(Transform24::COMPONENT_ID).unwrap();
    assert_eq!(fresh_col.dense_data().live_pages(), 1);
    assert_eq!(fresh_col.dense_data().allocated_pages(), 1);

    let fresh_p0 = blake3::hash(fresh_col.dense_data().page_bytes(0).unwrap());
    let churned_p0 = blake3::hash(churned_col.dense_data().page_bytes(0).unwrap());
    assert_eq!(fresh_p0, churned_p0);
}

// -----------------------------------------------------------------------------
// 3. Exact dirty-page precision (including sparse page boundary)
// -----------------------------------------------------------------------------

#[test]
fn exact_dirty_page_precision_across_mutations_and_sparse_pages() {
    let mut world = World::new();
    world.register_component::<Transform24>().unwrap();
    world.register_component::<Health>().unwrap();
    world
        .register_resource(WorldConfigResource::default())
        .unwrap();
    world.register_event::<AlignedDamageEvent>().unwrap();
    world.seal().unwrap();

    // Populate 350 Transform24 entities -> Data pages 0 (0..170), 1 (170..340), 2 (340..350).
    let mut entities = Vec::with_capacity(350);
    for i in 0..350_u32 {
        let e = world.spawn();
        world
            .insert(
                e,
                Transform24 {
                    data: [i as f32; 6],
                },
            )
            .unwrap();
        entities.push(e);
    }

    // Clear all dirty bits across allocator, columns, resources, events.
    world.clear_all_dirty_bits();
    assert!(!world.allocator().is_dirty());
    assert!(
        !world
            .column(Transform24::COMPONENT_ID)
            .unwrap()
            .has_dirty_pages()
    );
    assert!(!world.resources().any_dirty());
    assert!(!world.event_store().any_dirty());

    // 1. `get_mut` on Page 1 marks ONLY data page 1 (pages 0 and 2 remain clean).
    world
        .get_mut::<Transform24>(entities[170])
        .unwrap()
        .unwrap()
        .data[0] = 999.0;
    let col = world.column(Transform24::COMPONENT_ID).unwrap();
    assert_eq!(
        col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
        vec![1]
    );
    assert!(!col.dirty_entity_pages().any());
    assert!(!col.dirty_sparse_pages().any());

    // 2. Overwrite `insert` on Page 2 marks ONLY data page 2.
    world.clear_all_dirty_bits();
    world
        .insert(entities[345], Transform24 { data: [-1.0; 6] })
        .unwrap();
    let col = world.column(Transform24::COMPONENT_ID).unwrap();
    assert_eq!(
        col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
        vec![2]
    );
    assert!(!col.dirty_entity_pages().any());
    assert!(!col.dirty_sparse_pages().any());

    // 3. `query::<&mut Transform24>()` mutates all 3 pages, marking [0, 1, 2].
    world.clear_all_dirty_bits();
    for t in world.query::<&mut Transform24>().unwrap() {
        t.data[1] += 1.0;
    }
    let col = world.column(Transform24::COMPONENT_ID).unwrap();
    assert_eq!(
        col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    // 4. `remove` on Page 0 swaps in last element from Page 2 -> marks ONLY data pages [0, 2]
    //    (data page 1 stays clean!).
    world.clear_all_dirty_bits();
    world.remove::<Transform24>(entities[10]).unwrap();
    let col = world.column(Transform24::COMPONENT_ID).unwrap();
    assert_eq!(
        col.dirty_data_pages().iter_dirty().collect::<Vec<_>>(),
        vec![0, 2]
    );

    // 5. Sparse-page boundary (1024 indices per sparse page): spawn up to index 1030 and insert
    //    Health only at index 0 (sparse page 0) and index 1030 (sparse page 1).
    let mut high_entity = EntityId::INVALID;
    while world.entity_count() <= 1030 {
        high_entity = world.spawn();
    }
    assert_eq!(high_entity.index, 1030);

    world.insert(entities[0], Health { hp: 100 }).unwrap();
    world.clear_all_dirty_bits();
    world.insert(high_entity, Health { hp: 50 }).unwrap();

    let health_col = world.column(Health::COMPONENT_ID).unwrap();
    assert_eq!(health_col.sparse_page_count(), 2);
    assert_eq!(
        health_col
            .dirty_sparse_pages()
            .iter_dirty()
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        health_col
            .dirty_data_pages()
            .iter_dirty()
            .collect::<Vec<_>>(),
        vec![0]
    );

    // Dirty allocator + resource + event then verify `clear_all_dirty_bits` clears everything.
    let _extra = world.spawn();
    world
        .resource_mut::<WorldConfigResource>()
        .unwrap()
        .0
        .get_mut()
        .gravity = -981;
    world
        .send_event(AlignedDamageEvent {
            source_id: 1,
            amount: 25,
        })
        .unwrap();
    assert!(world.allocator().is_dirty());
    assert!(world.resources().any_dirty());
    assert!(world.event_store().any_dirty());

    world.clear_all_dirty_bits();
    assert!(!world.allocator().is_dirty());
    assert!(
        !world
            .column(Transform24::COMPONENT_ID)
            .unwrap()
            .has_dirty_pages()
    );
    assert!(
        !world
            .column(Health::COMPONENT_ID)
            .unwrap()
            .has_dirty_pages()
    );
    assert!(!world.resources().any_dirty());
    assert!(!world.event_store().any_dirty());
}

// -----------------------------------------------------------------------------
// 4. Query cardinality & Miri Stacked/Tree Borrows stress
// -----------------------------------------------------------------------------

#[test]
fn query_cardinality_optional_dirty_precision_and_miri_borrow_stress() {
    let mut world = World::new();
    world.register_component::<Position>().unwrap();
    world.register_component::<Velocity>().unwrap();
    world.register_component::<Health>().unwrap();
    world.seal().unwrap();

    let mut entities = Vec::new();
    for i in 0..16_i32 {
        let e = world.spawn();
        entities.push(e);
        // LargeColumn: Position on 12 entities (0..12).
        if i < 12 {
            world.insert(e, Position { x: i, y: i * 10 }).unwrap();
        }
        // SmallColumn: Velocity on only 3 entities (0, 5, 10).
        if i == 0 || i == 5 || i == 10 {
            world.insert(e, Velocity { dx: i, dy: i }).unwrap();
        }
        // Health only on entities 12..16 (disjoint from Position!).
        if i >= 12 {
            world.insert(e, Health { hp: 100 + i }).unwrap();
        }
    }

    // Despawn entity 3 and recycle it into a new generation to verify alive-order sorting.
    world.despawn(entities[3]).unwrap();
    let recycled = world.spawn();
    assert_eq!(recycled.index, 3);
    assert_eq!(recycled.generation, 2);
    world
        .insert(recycled, Position { x: 300, y: 3000 })
        .unwrap();

    // 1. `Query<(&Position, Option<&Velocity>)>` returns ALL 12 Position rows.
    let rows: Vec<(Position, Option<Velocity>)> = world
        .query::<(&Position, Option<&Velocity>)>()
        .unwrap()
        .map(|(p, v)| (*p, v.copied()))
        .collect();
    assert_eq!(rows.len(), 12);
    let some_vel_count = rows.iter().filter(|(_, v)| v.is_some()).count();
    assert_eq!(some_vel_count, 3);

    // 2. `Query<EntityId>` and `Query<(EntityId, Option<&Velocity>)>` return ALL 16 alive entities
    //    in strictly ascending slot-index order.
    let all_alive: Vec<EntityId> = world.query::<EntityId>().unwrap().collect();
    assert_eq!(all_alive.len(), 16);
    for pair in all_alive.windows(2) {
        assert!(pair[0].index < pair[1].index);
    }
    let alive_with_opt: Vec<(EntityId, Option<Velocity>)> = world
        .query::<(EntityId, Option<&Velocity>)>()
        .unwrap()
        .map(|(e, v)| (e, v.copied()))
        .collect();
    assert_eq!(
        alive_with_opt.iter().map(|(e, _)| *e).collect::<Vec<_>>(),
        all_alive
    );
    assert_eq!(
        alive_with_opt.iter().filter(|(_, v)| v.is_some()).count(),
        3
    );

    // 3. `Option<&mut Health>` on `(&Position, Option<&mut Health>)` yields `None` for every row
    //    and MUST leave Health's data pages completely CLEAN.
    world.clear_all_dirty_bits();
    let mut yielded_health = 0_usize;
    for (_pos, maybe_hp) in world.query::<(&Position, Option<&mut Health>)>().unwrap() {
        if maybe_hp.is_some() {
            yielded_health += 1;
        }
    }
    assert_eq!(yielded_health, 0);
    assert!(
        !world
            .column(Health::COMPONENT_ID)
            .unwrap()
            .dirty_data_pages()
            .any()
    );

    // Now give entity 0 a Health component and verify `Option<&mut Health>` marks ONLY its page.
    world.insert(entities[0], Health { hp: 77 }).unwrap();
    world.clear_all_dirty_bits();
    for (_pos, maybe_hp) in world.query::<(&Position, Option<&mut Health>)>().unwrap() {
        if let Some(hp) = maybe_hp {
            hp.hp += 1;
        }
    }
    assert_eq!(
        world.get::<Health>(entities[0]).unwrap(),
        Some(&Health { hp: 78 })
    );
    assert_eq!(
        world
            .column(Health::COMPONENT_ID)
            .unwrap()
            .dirty_data_pages()
            .iter_dirty()
            .collect::<Vec<_>>(),
        vec![0]
    );

    // 4. Miri Stacked/Tree Borrows stress: collect ALL `&mut Position` references sharing Page 0
    //    simultaneously and mutate them in interleaved order.
    let mut refs: Vec<&mut Position> = world.query::<&mut Position>().unwrap().collect();
    assert_eq!(refs.len(), 12);
    for (idx, pos) in refs.iter_mut().enumerate() {
        pos.x += (idx as i32) + 1;
    }
    for pos in refs.iter_mut().rev() {
        pos.y -= 5;
    }
    drop(refs);

    // 5. Aliasing enforcement: reject `(&mut Position, &mut Position)` and `(&Position, &mut Position)`,
    //    while allowing `(&Position, &Position)`.
    assert_eq!(
        world.query::<(&mut Position, &mut Position)>().unwrap_err(),
        EcsError::AliasedComponentBorrow {
            id: Position::COMPONENT_ID.0,
        }
    );
    assert_eq!(
        world.query::<(&Position, &mut Position)>().unwrap_err(),
        EcsError::AliasedComponentBorrow {
            id: Position::COMPONENT_ID.0,
        }
    );
    let shared_pairs: Vec<(Position, Position)> = world
        .query::<(&Position, &Position)>()
        .unwrap()
        .map(|(a, b)| (*a, *b))
        .collect();
    assert_eq!(shared_pairs.len(), 12);
    for (a, b) in shared_pairs {
        assert_eq!(a, b);
    }
}

// -----------------------------------------------------------------------------
// 5. ZST SimComponent under Miri
// -----------------------------------------------------------------------------

#[test]
fn zst_component_membership_queries_and_zero_data_allocations_under_miri() {
    let mut world = World::new();
    world.register_component::<ZstTag>().unwrap();
    world.register_component::<Health>().unwrap();
    world.seal().unwrap();

    let mut entities = Vec::new();
    for i in 0..8_i32 {
        let e = world.spawn();
        entities.push(e);
        world.insert(e, Health { hp: 10 + i }).unwrap();
        if i % 2 == 0 {
            world.insert(e, ZstTag).unwrap();
        }
    }

    // Swap-remove one ZST tag and verify membership updates cleanly.
    assert_eq!(world.remove::<ZstTag>(entities[2]).unwrap(), Some(ZstTag));
    assert_eq!(world.get::<ZstTag>(entities[2]).unwrap(), None);
    assert_eq!(world.get::<ZstTag>(entities[6]).unwrap(), Some(&ZstTag));

    // Query 1: `(&ZstTag, &mut Health)`
    let mut tagged_count = 0_usize;
    for (tag, hp) in world.query::<(&ZstTag, &mut Health)>().unwrap() {
        let ptr: *const ZstTag = tag;
        assert!(!ptr.is_null());
        assert_eq!((ptr as usize) % core::mem::align_of::<ZstTag>(), 0);
        hp.hp += 100;
        tagged_count += 1;
    }
    assert_eq!(tagged_count, 3);
    assert_eq!(
        world.get::<Health>(entities[0]).unwrap(),
        Some(&Health { hp: 110 })
    );
    assert_eq!(
        world.get::<Health>(entities[2]).unwrap(),
        Some(&Health { hp: 12 })
    );
    assert_eq!(
        world.get::<Health>(entities[4]).unwrap(),
        Some(&Health { hp: 114 })
    );
    assert_eq!(
        world.get::<Health>(entities[6]).unwrap(),
        Some(&Health { hp: 116 })
    );

    // Query 2: `&mut ZstTag` collected simultaneously under Miri.
    let mut zst_muts: Vec<&mut ZstTag> = world.query::<&mut ZstTag>().unwrap().collect();
    assert_eq!(zst_muts.len(), 3);
    for tag in &mut zst_muts {
        let ptr: *mut ZstTag = *tag;
        assert!(!ptr.is_null());
        assert_eq!((ptr as usize) % core::mem::align_of::<ZstTag>(), 0);
        **tag = ZstTag;
    }
    drop(zst_muts);

    // Verify ZERO dense_data page allocations and ZERO dirty_data_pages bits for ZST column.
    let zst_col = world.column(ZstTag::COMPONENT_ID).unwrap();
    assert_eq!(zst_col.len(), 3);
    assert_eq!(zst_col.dense_data().allocated_pages(), 0);
    assert_eq!(zst_col.dense_data().live_pages(), 0);
    assert!(!zst_col.dirty_data_pages().any());
    assert!(zst_col.dirty_entity_pages().any());
    assert!(zst_col.dirty_sparse_pages().any());
}

// -----------------------------------------------------------------------------
// 6. Sealed World, layout parity & forged EntityId guard
// -----------------------------------------------------------------------------

#[test]
fn sealed_world_rejects_late_registrations_and_layout_mismatches() {
    // Part A: explicit `seal()`.
    let mut world = World::new();
    world.register_component::<Position>().unwrap();
    world.stage_gameplay_component("GameplayB", 8, 4).unwrap();
    world.stage_gameplay_component("GameplayA", 4, 4).unwrap();
    world.stage_gameplay_pod_resource("ResB", 8, 4).unwrap();
    world.stage_gameplay_pod_resource("ResA", 4, 4).unwrap();
    world.stage_gameplay_event("EvtB", 8, 4).unwrap();
    world.stage_gameplay_event("EvtA", 4, 4).unwrap();
    assert!(!world.is_sealed());

    world.seal().unwrap();
    assert!(world.is_sealed());
    // Idempotent second seal.
    world.seal().unwrap();

    // Lexicographic gameplay IDs assigned starting at 1024.
    assert_eq!(
        world.component_registry().id_by_name("GameplayA"),
        Some(ComponentId(1024))
    );
    assert_eq!(
        world.component_registry().id_by_name("GameplayB"),
        Some(ComponentId(1025))
    );
    assert_eq!(world.resources().id_by_name("ResA"), Some(ResourceId(1024)));
    assert_eq!(world.resources().id_by_name("ResB"), Some(ResourceId(1025)));
    assert_eq!(world.event_store().id_by_name("EvtA"), Some(EventId(1024)));
    assert_eq!(world.event_store().id_by_name("EvtB"), Some(EventId(1025)));

    // All 7 registration entry points fail with `RegistrySealed`.
    assert_eq!(
        world.register_component::<Velocity>().unwrap_err(),
        EcsError::RegistrySealed
    );
    assert_eq!(
        world
            .register_component_raw(ComponentId(10), "LateRaw", 4, 4)
            .unwrap_err(),
        EcsError::RegistrySealed
    );
    assert_eq!(
        world
            .stage_gameplay_component("LateGameplay", 4, 4)
            .unwrap_err(),
        EcsError::RegistrySealed
    );
    assert_eq!(
        world
            .register_resource(WorldConfigResource::default())
            .unwrap_err(),
        EcsError::RegistrySealed
    );
    assert_eq!(
        world
            .stage_gameplay_pod_resource("LateRes", 4, 4)
            .unwrap_err(),
        EcsError::RegistrySealed
    );
    assert_eq!(
        world.register_event::<AlignedDamageEvent>().unwrap_err(),
        EcsError::RegistrySealed
    );
    assert_eq!(
        world.stage_gameplay_event("LateEvt", 4, 4).unwrap_err(),
        EcsError::RegistrySealed
    );

    // Mismatched struct layout on registered ComponentId(0) fails with `ComponentLayoutMismatch`.
    let e = world.spawn();
    let expected_mismatch = EcsError::ComponentLayoutMismatch {
        id: 0,
        expected_size: 8,
        expected_align: 4,
        actual_size: 16,
        actual_align: 8,
    };
    assert_eq!(
        world
            .insert(e, WrongLayoutPosition { x: 1, y: 2 })
            .unwrap_err(),
        expected_mismatch
    );
    assert_eq!(
        world.get::<WrongLayoutPosition>(e).unwrap_err(),
        expected_mismatch
    );
    assert_eq!(
        world.get_mut::<WrongLayoutPosition>(e).unwrap_err(),
        expected_mismatch
    );
    assert_eq!(
        world.remove::<WrongLayoutPosition>(e).unwrap_err(),
        expected_mismatch
    );
    assert_eq!(
        world.query::<&WrongLayoutPosition>().unwrap_err(),
        expected_mismatch
    );

    // Part B: auto-seal on `insert`.
    let mut world_insert = World::new();
    world_insert.register_component::<Position>().unwrap();
    let e_ins = world_insert.spawn();
    assert!(!world_insert.is_sealed());
    world_insert.insert(e_ins, Position { x: 1, y: 2 }).unwrap();
    assert!(world_insert.is_sealed());
    assert_eq!(
        world_insert.register_component::<Velocity>().unwrap_err(),
        EcsError::RegistrySealed
    );

    // Part C: auto-seal on `query`.
    let mut world_query = World::new();
    world_query.register_component::<Position>().unwrap();
    assert!(!world_query.is_sealed());
    let count = world_query.query::<&Position>().unwrap().count();
    assert_eq!(count, 0);
    assert!(world_query.is_sealed());
    assert_eq!(
        world_query.register_component::<Velocity>().unwrap_err(),
        EcsError::RegistrySealed
    );
}

#[test]
fn forged_high_index_entity_guard_and_despawn_cleanup() {
    let mut world = World::new();
    world.register_component::<Position>().unwrap();
    world.register_component::<Health>().unwrap();
    world.seal().unwrap();

    let forged = EntityId {
        index: 1_000_000,
        generation: 1,
    };
    let expected_stale = EcsError::StaleEntity {
        index: 1_000_000,
        generation: 1,
    };

    // Before any column exists: forged entity fails with StaleEntity and allocates ZERO columns/pages.
    assert_eq!(
        world.insert(forged, Position { x: 1, y: 2 }).unwrap_err(),
        expected_stale
    );
    assert_eq!(
        world
            .insert_raw(forged, Position::COMPONENT_ID, &[0u8; 8])
            .unwrap_err(),
        expected_stale
    );
    assert_eq!(world.despawn(forged).unwrap_err(), expected_stale);
    assert_eq!(
        world.set_stable_name(forged, "forged").unwrap_err(),
        expected_stale
    );
    assert!(world.column(Position::COMPONENT_ID).is_none());
    assert_eq!(
        world
            .column(Position::COMPONENT_ID)
            .map_or(0, |c| c.sparse_page_count()),
        0
    );

    // Spawn a real named entity with components and verify forged entity still causes zero growth.
    let hero = world.spawn_named("hero").unwrap();
    world.insert(hero, Position { x: 10, y: 20 }).unwrap();
    world.insert(hero, Health { hp: 100 }).unwrap();
    assert_eq!(
        world
            .column(Position::COMPONENT_ID)
            .unwrap()
            .sparse_page_count(),
        1
    );

    assert_eq!(
        world.insert(forged, Position { x: 9, y: 9 }).unwrap_err(),
        expected_stale
    );
    assert_eq!(world.get::<Position>(forged).unwrap(), None);
    assert_eq!(world.get_mut::<Position>(forged).unwrap(), None);
    assert_eq!(world.get_raw(forged, Position::COMPONENT_ID).unwrap(), None);
    assert_eq!(
        world.get_raw_mut(forged, Position::COMPONENT_ID).unwrap(),
        None
    );
    assert_eq!(world.remove::<Position>(forged).unwrap(), None);
    assert!(!world.remove_raw(forged, Position::COMPONENT_ID).unwrap());
    assert_eq!(
        world
            .column(Position::COMPONENT_ID)
            .unwrap()
            .sparse_page_count(),
        1
    );

    // Despawn removes all components and stable name; double-despawn returns StaleEntity.
    world.despawn(hero).unwrap();
    assert!(!world.is_alive(hero));
    assert_eq!(world.entity_by_name("hero"), None);
    assert_eq!(world.stable_name(hero), None);
    assert!(world.column(Position::COMPONENT_ID).unwrap().is_empty());
    assert!(world.column(Health::COMPONENT_ID).unwrap().is_empty());
    assert_eq!(
        world.despawn(hero).unwrap_err(),
        EcsError::StaleEntity {
            index: hero.index,
            generation: hero.generation,
        }
    );
}

// -----------------------------------------------------------------------------
// 7. EventQueue 3-tick drain dirty tracking & unaligned snapshot restore
// -----------------------------------------------------------------------------

#[test]
fn event_queue_three_tick_drain_and_unaligned_snapshot_restore_under_miri() {
    let mut world = World::new();
    world.register_event::<AlignedDamageEvent>().unwrap();
    world.register_event::<ZstPulseEvent>().unwrap();
    world.seal().unwrap();

    // Tick 1: send -> dirty == true.
    assert!(!world.event_store().is_dirty(AlignedDamageEvent::EVENT_ID));
    world
        .send_event(AlignedDamageEvent {
            source_id: 42,
            amount: 100,
        })
        .unwrap();
    assert!(world.event_store().is_dirty(AlignedDamageEvent::EVENT_ID));
    world.clear_all_dirty_bits();
    assert!(!world.event_store().is_dirty(AlignedDamageEvent::EVENT_ID));

    // Tick 2: swap_buffers (back -> front) -> dirty == true.
    world.swap_event_buffers().unwrap();
    assert!(world.event_store().is_dirty(AlignedDamageEvent::EVENT_ID));
    assert_eq!(
        world.events::<AlignedDamageEvent>().unwrap().len_previous(),
        1
    );
    assert_eq!(
        world.events::<AlignedDamageEvent>().unwrap().len_current(),
        0
    );
    world.clear_all_dirty_bits();

    // Tick 3: swap_buffers (front -> empty) -> dirty == true.
    world.swap_event_buffers().unwrap();
    assert!(world.event_store().is_dirty(AlignedDamageEvent::EVENT_ID));
    assert!(world.events::<AlignedDamageEvent>().unwrap().is_empty());
    world.clear_all_dirty_bits();

    // Tick 4: idle swap_buffers -> dirty == false.
    world.swap_event_buffers().unwrap();
    assert!(!world.event_store().is_dirty(AlignedDamageEvent::EVENT_ID));

    // Unaligned `&bytes[1..]` snapshot restore for `#[repr(C, align(16))]` SimEvent.
    world
        .send_event(AlignedDamageEvent {
            source_id: 7,
            amount: 33,
        })
        .unwrap();
    world.swap_event_buffers().unwrap();
    world
        .send_event(AlignedDamageEvent {
            source_id: 8,
            amount: 44,
        })
        .unwrap();

    let raw_snap = world
        .events::<AlignedDamageEvent>()
        .unwrap()
        .snapshot_to_vec()
        .unwrap();
    let mut padded = Vec::with_capacity(raw_snap.len() + 1);
    padded.push(0xAA);
    padded.extend_from_slice(&raw_snap);
    let unaligned = &padded[1..];

    let mut restored_world = World::new();
    restored_world
        .register_event::<AlignedDamageEvent>()
        .unwrap();
    restored_world.register_event::<ZstPulseEvent>().unwrap();
    restored_world
        .restore_event_queue(AlignedDamageEvent::EVENT_ID, unaligned)
        .unwrap();
    let q = restored_world.events::<AlignedDamageEvent>().unwrap();
    assert_eq!(
        q.iter_previous().copied().collect::<Vec<_>>(),
        vec![AlignedDamageEvent {
            source_id: 7,
            amount: 33,
        }]
    );
    assert_eq!(
        q.iter_current().copied().collect::<Vec<_>>(),
        vec![AlignedDamageEvent {
            source_id: 8,
            amount: 44,
        }]
    );

    // Reject corrupt length on aligned event queue.
    let mut bad_q = EventQueue::<AlignedDamageEvent>::new();
    assert_eq!(
        bad_q
            .restore_snapshot(&unaligned[..unaligned.len() - 1])
            .unwrap_err()
            .code(),
        "ECS_SNAPSHOT_CORRUPT"
    );

    // Unaligned `&bytes[1..]` snapshot restore for ZST SimEvent + reject trailing bytes.
    world.send_event(ZstPulseEvent).unwrap();
    world.send_event(ZstPulseEvent).unwrap();
    world.swap_event_buffers().unwrap();
    world.send_event(ZstPulseEvent).unwrap();

    let zst_snap = world
        .events::<ZstPulseEvent>()
        .unwrap()
        .snapshot_to_vec()
        .unwrap();
    assert_eq!(zst_snap.len(), 8);
    let mut zst_padded = Vec::with_capacity(zst_snap.len() + 2);
    zst_padded.push(0x55);
    zst_padded.extend_from_slice(&zst_snap);

    restored_world
        .restore_event_queue(ZstPulseEvent::EVENT_ID, &zst_padded[1..])
        .unwrap();
    let zq = restored_world.events::<ZstPulseEvent>().unwrap();
    assert_eq!(zq.len_previous(), 2);
    assert_eq!(zq.len_current(), 1);

    // Trailing byte on ZST event snapshot must fail with `SnapshotCorrupt`.
    zst_padded.push(0xFF);
    assert_eq!(
        restored_world
            .restore_event_queue(ZstPulseEvent::EVENT_ID, &zst_padded[1..])
            .unwrap_err()
            .code(),
        "ECS_SNAPSHOT_CORRUPT"
    );
}

// -----------------------------------------------------------------------------
// 8. Resources, tethys-core interop, error taxonomy & Send / !Sync
// -----------------------------------------------------------------------------

#[test]
fn resources_tethys_core_interop_and_unaligned_restore_under_miri() {
    let mut world = World::new();
    world
        .register_resource(WorldConfigResource(PodResource::new(AlignedWorldConfig {
            gravity: -980,
            max_steps: 120,
        })))
        .unwrap();
    world
        .register_resource(ZstResource(PodResource::new(ZstConfigMarker)))
        .unwrap();
    let mut rng = SimRng::from_seed_bytes([0x3C; 32]);
    let _ = rng.next_u64();
    let _ = rng.next_u64();
    let tick = FixedTick::new(1, 60).unwrap();
    world
        .register_resource(SimClockAndRngResource { rng, tick })
        .unwrap();
    world.seal().unwrap();

    // 1. Aligned PodResource snapshot & unaligned `&bytes[1..]` restore.
    let cfg_size = world
        .resources()
        .snapshot_size(WorldConfigResource::RESOURCE_ID)
        .unwrap();
    let mut cfg_buf = vec![0u8; cfg_size + 1];
    cfg_buf[0] = 0xEE;
    let written = world
        .resources()
        .snapshot_resource(WorldConfigResource::RESOURCE_ID, &mut cfg_buf[1..])
        .unwrap();
    assert_eq!(written, cfg_size);

    world
        .resource_mut::<WorldConfigResource>()
        .unwrap()
        .0
        .get_mut()
        .gravity = 0;
    world
        .restore_resource(WorldConfigResource::RESOURCE_ID, &cfg_buf[1..])
        .unwrap();
    assert_eq!(
        *world.resource::<WorldConfigResource>().unwrap().0.get(),
        AlignedWorldConfig {
            gravity: -980,
            max_steps: 120,
        }
    );

    // 2. ZST PodResource snapshot & restore + corrupt non-empty rejection.
    let mut zst_out = [0u8; 4];
    assert_eq!(
        world
            .resources()
            .snapshot_resource(ZstResource::RESOURCE_ID, &mut zst_out)
            .unwrap(),
        0
    );
    world
        .restore_resource(ZstResource::RESOURCE_ID, &[])
        .unwrap();
    assert_eq!(
        world
            .restore_resource(ZstResource::RESOURCE_ID, &[1])
            .unwrap_err()
            .code(),
        "ECS_SNAPSHOT_CORRUPT"
    );

    // 3. Non-Pod Snapshotable resource wrapping `tethys_core::SimRng` + `tethys_core::FixedTick`.
    let sim_size = world
        .resources()
        .snapshot_size(SimClockAndRngResource::RESOURCE_ID)
        .unwrap();
    let mut sim_buf = vec![0u8; sim_size + 1];
    sim_buf[0] = 0x77;
    let sim_written = world
        .resources()
        .snapshot_resource(SimClockAndRngResource::RESOURCE_ID, &mut sim_buf[1..])
        .unwrap();
    assert_eq!(sim_written, sim_size);

    let expected_next_a = world
        .resource_mut::<SimClockAndRngResource>()
        .unwrap()
        .rng
        .next_u64();
    let expected_next_b = world
        .resource_mut::<SimClockAndRngResource>()
        .unwrap()
        .rng
        .next_u64();

    // Restore from unaligned slice and verify identical RNG stream & FixedTick.
    world
        .restore_resource(SimClockAndRngResource::RESOURCE_ID, &sim_buf[1..])
        .unwrap();
    let restored_a = world
        .resource_mut::<SimClockAndRngResource>()
        .unwrap()
        .rng
        .next_u64();
    let restored_b = world
        .resource_mut::<SimClockAndRngResource>()
        .unwrap()
        .rng
        .next_u64();
    assert_eq!(restored_a, expected_next_a);
    assert_eq!(restored_b, expected_next_b);
    assert_eq!(
        world.resource::<SimClockAndRngResource>().unwrap().tick,
        FixedTick::new(1, 60).unwrap()
    );
}

#[test]
fn all_thirteen_ecs_error_variants_have_distinct_codes_and_display() {
    let errors = [
        EcsError::InvalidComponentLayout {
            name: "Bad".into(),
            size: 3,
            align: 3,
            reason: "bad align",
        },
        EcsError::RegistrySealed,
        EcsError::DuplicateRegistration {
            kind: "component",
            name: "Pos".into(),
            id: Some(0),
        },
        EcsError::UnregisteredComponent { id: 1 },
        EcsError::ComponentLayoutMismatch {
            id: 2,
            expected_size: 8,
            expected_align: 4,
            actual_size: 16,
            actual_align: 8,
        },
        EcsError::AliasedComponentBorrow { id: 3 },
        EcsError::StaleEntity {
            index: 4,
            generation: 1,
        },
        EcsError::DuplicateStableName {
            name: "hero".into(),
        },
        EcsError::UnregisteredResource { id: 5 },
        EcsError::ResourceLayoutMismatch {
            id: 6,
            expected_size: 8,
            expected_align: 8,
            actual_size: 4,
            actual_align: 4,
        },
        EcsError::UnregisteredEvent { id: 7 },
        EcsError::EventLayoutMismatch {
            id: 8,
            expected_size: 16,
            expected_align: 16,
            actual_size: 8,
            actual_align: 8,
        },
        EcsError::SnapshotCorrupt {
            reason: "truncated",
        },
    ];

    assert_eq!(errors.len(), 13);
    let mut codes = BTreeSet::new();
    let mut displays = BTreeSet::new();
    for err in &errors {
        let code = err.code();
        assert!(code.starts_with("ECS_"));
        assert!(!code.is_empty());
        assert!(codes.insert(code), "duplicate error code: {code}");

        let msg = err.to_string();
        assert!(!msg.is_empty());
        assert!(displays.insert(msg), "duplicate display message for {code}");
    }
    assert_eq!(codes.len(), 13);
    assert_eq!(displays.len(), 13);
}

#[test]
fn world_is_send_and_not_sync() {
    fn assert_send<T: Send>() {}
    assert_send::<World>();

    // Compile-time `!Sync` verification via trait ambiguity trick:
    // If `World` implemented `Sync`, `IsSync` would match `World` via the blanket impl
    // and return `true`; because `World` is `!Sync`, inherent/fallback dispatch returns `false`.
    trait NotSyncFallback {
        fn is_sync_type() -> bool {
            false
        }
    }
    impl<T> NotSyncFallback for T {}

    struct Check<T>(core::marker::PhantomData<T>);
    impl<T: Sync> Check<T> {
        #[allow(dead_code)]
        fn is_sync_type() -> bool {
            true
        }
    }

    assert!(!Check::<World>::is_sync_type());
}
