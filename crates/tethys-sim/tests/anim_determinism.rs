//! Comprehensive deterministic animation integration tests (RFC-002 §1, §3.1):
//! 1. POD layouts, zero padding, canonicalization, and BLAKE3 ID helpers.
//! 2. Fixed-point Q16 advancement (1.0, 0.5, 2.0, <= 0 / NaN / Inf, MAX_LOOPS_PER_TICK cap, 0-duration).
//! 3. Canonical `AnimEvent` total sort order independent of ECS allocation/iteration order.
//! 4. Topological single-tick `SocketAttach` chaining (depth 1..4), cycle & depth > 4 safety,
//!    dead/missing target safety, `SimSkeleton::from_joint_ibms`, and `socket_world_transform`.
//! 5. AC-3 headless acceptance probe: `hitbox_open` at tick 9 + animated `sim_socket` weapon bone
//!    moving a `SocketAttach` sensor collider into a target to emit `CollisionEvent` at tick 9
//!    (and NOT at ticks 0..8).
//! 6. 100-tick rollback parity with periodic checkpoint capture & restore.

use core::f32::consts::FRAC_PI_2;
use core::mem::{align_of, offset_of, size_of};

use tethys_core::math::{Mat4, Quat, Vec3};
use tethys_ecs::{ComponentId, EntityId, EventId, SimComponent, SimEvent};
use tethys_sim::{
    ANIM_PLAYER_FLAG_FINISHED, ANIM_PLAYER_FLAG_LOOP, ANIM_PLAYER_FLAG_PLAYING, AnimClip,
    AnimEvent, AnimInterpolation, AnimLibrary, AnimMarker, AnimPlayer, AnimTargetProperty,
    Collider, CollisionEvent, CollisionEventFlags, CollisionEventKind, GlobalTransform3D,
    MAX_ATTACH_DEPTH, MAX_LOOPS_PER_TICK, Parent, RigidBody, SOCKET_ATTACH_FLAG_ACTIVE,
    SimAnimChannel, SimClock, SimError, SimJoint, SimJointIbmInput, SimSkeleton, SimWorld,
    SocketAttach, Transform3D, WorldProfileConfig, anim_clip_id, anim_event_id, anim_socket_id,
};

fn assert_no_neg_zero_transform(tf: &Transform3D) {
    for v in tf.pos.into_iter().chain(tf.rot).chain(tf.scale) {
        assert!(v.is_finite(), "Transform3D contained non-finite value: {v}");
        if v == 0.0 {
            assert_eq!(v.to_bits(), 0.0_f32.to_bits(), "Transform3D contained -0.0");
        }
    }
}

fn collect_current_anim_events(sim: &SimWorld) -> Vec<AnimEvent> {
    sim.world()
        .events::<AnimEvent>()
        .expect("AnimEvent queue registered")
        .iter_current()
        .copied()
        .collect()
}

fn collect_current_collisions(sim: &SimWorld) -> Vec<CollisionEvent> {
    sim.world()
        .events::<CollisionEvent>()
        .expect("CollisionEvent queue registered")
        .iter_current()
        .copied()
        .collect()
}

// -----------------------------------------------------------------------------
// 1. POD Layout, Canonicalization & BLAKE3 ID Helpers
// -----------------------------------------------------------------------------

#[test]
fn pod_layouts_canonicalization_and_hashing_helpers() {
    // AnimPlayer: 20 B, align 4, zero padding.
    assert_eq!(size_of::<AnimPlayer>(), 20);
    assert_eq!(align_of::<AnimPlayer>(), 4);
    assert_eq!(offset_of!(AnimPlayer, clip_handle), 0);
    assert_eq!(offset_of!(AnimPlayer, time_ticks), 4);
    assert_eq!(offset_of!(AnimPlayer, speed), 8);
    assert_eq!(offset_of!(AnimPlayer, sub_tick_q16), 12);
    assert_eq!(offset_of!(AnimPlayer, flags), 16);
    assert_eq!(AnimPlayer::COMPONENT_ID, ComponentId(11));
    assert_eq!(AnimPlayer::NAME, "AnimPlayer");
    assert_eq!(ANIM_PLAYER_FLAG_PLAYING, 1 << 0);
    assert_eq!(ANIM_PLAYER_FLAG_LOOP, 1 << 1);
    assert_eq!(ANIM_PLAYER_FLAG_FINISHED, 1 << 2);

    let mut player = AnimPlayer::default();
    assert_eq!(player.clip_handle, 0);
    assert_eq!(player.time_ticks, 0);
    assert_eq!(player.speed, 1.0);
    assert_eq!(player.sub_tick_q16, 0);
    assert_eq!(player.flags, ANIM_PLAYER_FLAG_PLAYING);
    assert!(player.is_playing());
    assert!(!player.is_looping());
    assert!(!player.is_finished());

    player.speed = -0.0;
    player.canonicalize();
    assert_eq!(player.speed.to_bits(), 0.0_f32.to_bits());
    let player_neg = AnimPlayer::new(42).with_speed(-0.0);
    assert_eq!(player_neg.speed.to_bits(), 0.0_f32.to_bits());
    assert_eq!(bytemuck::bytes_of(&player_neg).len(), 20);

    // SocketAttach: 16 B, align 4, zero padding.
    assert_eq!(size_of::<SocketAttach>(), 16);
    assert_eq!(align_of::<SocketAttach>(), 4);
    assert_eq!(offset_of!(SocketAttach, target_entity), 0);
    assert_eq!(offset_of!(SocketAttach, socket_id), 8);
    assert_eq!(offset_of!(SocketAttach, flags), 12);
    assert_eq!(SocketAttach::COMPONENT_ID, ComponentId(12));
    assert_eq!(SocketAttach::NAME, "SocketAttach");
    assert_eq!(MAX_ATTACH_DEPTH, 4);
    assert_eq!(SOCKET_ATTACH_FLAG_ACTIVE, 1);

    let attach_default = SocketAttach::default();
    assert!(attach_default.is_active());
    assert_eq!(bytemuck::bytes_of(&attach_default).len(), 16);

    // AnimEvent: 32 B, align 8, zero padding.
    assert_eq!(size_of::<AnimEvent>(), 32);
    assert_eq!(align_of::<AnimEvent>(), 8);
    assert_eq!(offset_of!(AnimEvent, entity), 0);
    assert_eq!(offset_of!(AnimEvent, clip_handle), 8);
    assert_eq!(offset_of!(AnimEvent, event_id), 12);
    assert_eq!(offset_of!(AnimEvent, anim_tick), 16);
    assert_eq!(offset_of!(AnimEvent, flags), 20);
    assert_eq!(offset_of!(AnimEvent, sim_tick), 24);
    assert_eq!(AnimEvent::EVENT_ID, EventId(4));
    assert_eq!(AnimEvent::NAME, "AnimEvent");

    let ev = AnimEvent {
        entity: EntityId {
            index: 3,
            generation: 2,
        },
        clip_handle: anim_clip_id("slash"),
        event_id: anim_event_id("hitbox_open"),
        anim_tick: 9,
        flags: 0,
        sim_tick: 9,
    };
    let ev_bytes = bytemuck::bytes_of(&ev);
    assert_eq!(ev_bytes.len(), 32);
    assert_eq!(*bytemuck::from_bytes::<AnimEvent>(ev_bytes), ev);

    // BLAKE3 hashing helpers match anim_clip_id semantics.
    assert_eq!(anim_event_id(""), 0);
    assert_eq!(anim_event_id("   "), 0);
    assert_eq!(anim_socket_id(""), 0);
    assert_eq!(anim_socket_id("\t\n"), 0);
    assert_eq!(anim_event_id("hitbox_open"), anim_clip_id("hitbox_open"));
    assert_eq!(
        anim_event_id("  hitbox_open  "),
        anim_event_id("hitbox_open")
    );
    assert_eq!(anim_socket_id("hand_r"), anim_clip_id("hand_r"));
    assert_ne!(anim_event_id("hitbox_open"), 0);
    assert_ne!(anim_socket_id("hand_r"), 0);
}

// -----------------------------------------------------------------------------
// 2. Fixed-Point Q16 Advancement, Edge Speeds & MAX_LOOPS_PER_TICK Cap
// -----------------------------------------------------------------------------

#[test]
fn fixed_point_q16_advancement_speeds_markers_and_loop_capping() {
    // Build clips:
    // - "oneshot_20": 20 ticks, non-looping, markers at 0, 1, 9, 19, 20.
    // - "loop_4": 4 ticks, looping, markers at 0, 2.
    // - "zero_dur": 0 ticks, non-looping, marker at 0.
    let oneshot_clip = AnimClip::new(
        "oneshot_20",
        20,
        20.0 / 60.0,
        false,
        None,
        vec![
            AnimMarker::new(20, "end"),
            AnimMarker::new(9, "hitbox_open"),
            AnimMarker::new(0, "start"),
            AnimMarker::new(1, "early"),
            AnimMarker::new(19, "almost"),
        ],
        Vec::new(),
    )
    .unwrap();
    let oneshot_handle = oneshot_clip.handle;

    let loop_clip = AnimClip::new(
        "loop_4",
        4,
        4.0 / 60.0,
        true,
        None,
        vec![AnimMarker::new(0, "loop_a"), AnimMarker::new(2, "loop_b")],
        Vec::new(),
    )
    .unwrap();
    let loop_handle = loop_clip.handle;

    let zero_clip = AnimClip::new(
        "zero_dur",
        0,
        0.0,
        false,
        None,
        vec![AnimMarker::new(0, "instant")],
        Vec::new(),
    )
    .unwrap();
    let zero_handle = zero_clip.handle;

    let mut lib_b = AnimLibrary::builder();
    lib_b.add_clip(oneshot_clip).unwrap();
    lib_b.add_clip(loop_clip).unwrap();
    lib_b.add_clip(zero_clip).unwrap();
    let library = lib_b.build_arc().unwrap();

    // 2a. speed = 1.0: exact tick-0 and tick-9 firing, inclusive end marker at tick 19 -> FINISHED.
    {
        let mut sim = SimWorld::builder()
            .anim_library(library.clone())
            .build()
            .unwrap();
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(e, AnimPlayer::new(oneshot_handle))
            .unwrap();

        let mut fired: Vec<(u64, u32, u32)> = Vec::new();
        for _ in 0..25 {
            sim.step().unwrap();
            for ev in collect_current_anim_events(&sim) {
                fired.push((ev.sim_tick, ev.anim_tick, ev.event_id));
            }
        }
        assert_eq!(
            fired,
            vec![
                (0, 0, anim_event_id("start")),
                (1, 1, anim_event_id("early")),
                (9, 9, anim_event_id("hitbox_open")),
                (19, 19, anim_event_id("almost")),
                (19, 20, anim_event_id("end")),
            ]
        );
        let final_player = *sim.world().get::<AnimPlayer>(e).unwrap().unwrap();
        assert_eq!(final_player.time_ticks, 20);
        assert_eq!(final_player.sub_tick_q16, 0);
        assert!(final_player.is_finished());
        assert!(!final_player.is_playing());
    }

    // 2b. speed = 0.5 over 120 ticks on a looping 60-tick clip -> exact 60 anim ticks, zero drift!
    {
        let clip_60 = AnimClip::new(
            "drift_check",
            60,
            1.0,
            true,
            None,
            vec![AnimMarker::new(0, "m0"), AnimMarker::new(30, "m30")],
            Vec::new(),
        )
        .unwrap();
        let h60 = clip_60.handle;
        let mut b = AnimLibrary::builder();
        b.add_clip(clip_60).unwrap();
        let lib60 = b.build_arc().unwrap();

        let mut sim = SimWorld::builder().anim_library(lib60).build().unwrap();
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(e, AnimPlayer::new(h60).with_loop(true).with_speed(0.5))
            .unwrap();

        let mut m0_ticks = Vec::new();
        let mut m30_ticks = Vec::new();
        for _ in 0..120 {
            sim.step().unwrap();
            for ev in collect_current_anim_events(&sim) {
                if ev.event_id == anim_event_id("m0") {
                    m0_ticks.push(ev.sim_tick);
                } else if ev.event_id == anim_event_id("m30") {
                    m30_ticks.push(ev.sim_tick);
                }
            }
        }
        let p = *sim.world().get::<AnimPlayer>(e).unwrap().unwrap();
        // 120 sim ticks * 0.5 = exact 60 anim ticks -> wrapped cleanly to 0 with sub_tick_q16 = 0!
        assert_eq!(p.time_ticks, 0);
        assert_eq!(p.sub_tick_q16, 0);
        assert_eq!(m0_ticks, vec![0]);
        assert_eq!(m30_ticks, vec![60]);
    }

    // 2c. speed = 2.0 on oneshot_20: never skips odd-tick markers (1, 9, 19)!
    {
        let mut sim = SimWorld::builder()
            .anim_library(library.clone())
            .build()
            .unwrap();
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(e, AnimPlayer::new(oneshot_handle).with_speed(2.0))
            .unwrap();

        let mut fired_anim_ticks = Vec::new();
        for _ in 0..12 {
            sim.step().unwrap();
            for ev in collect_current_anim_events(&sim) {
                fired_anim_ticks.push((ev.sim_tick, ev.anim_tick));
            }
        }
        assert_eq!(
            fired_anim_ticks,
            vec![(0, 0), (0, 1), (4, 9), (9, 19), (9, 20)]
        );
        let p = *sim.world().get::<AnimPlayer>(e).unwrap().unwrap();
        assert_eq!(p.time_ticks, 20);
        assert_eq!(p.sub_tick_q16, 0);
        assert!(p.is_finished());
        assert!(!p.is_playing());
    }

    // 2d. speed <= 0.0 / NaN / +Inf / -Inf: 0-tick no-op without mutating time_ticks or sub_tick_q16.
    {
        let mut sim = SimWorld::builder()
            .anim_library(library.clone())
            .build()
            .unwrap();
        let bad_speeds = [
            0.0_f32,
            -0.0_f32,
            -1.5_f32,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut entities = Vec::new();
        for (i, &spd) in bad_speeds.iter().enumerate() {
            let e = sim.world_mut().spawn();
            let initial = AnimPlayer {
                clip_handle: oneshot_handle,
                time_ticks: 5 + i as u32,
                speed: spd,
                sub_tick_q16: 12_345,
                flags: ANIM_PLAYER_FLAG_PLAYING,
            };
            sim.world_mut().insert(e, initial).unwrap();
            entities.push((e, initial));
        }

        for _ in 0..5 {
            sim.step().unwrap();
            assert!(
                collect_current_anim_events(&sim).is_empty(),
                "non-positive or non-finite speed must emit zero AnimEvents"
            );
        }
        for (e, initial) in entities {
            let after = *sim.world().get::<AnimPlayer>(e).unwrap().unwrap();
            assert_eq!(after.time_ticks, initial.time_ticks);
            assert_eq!(after.sub_tick_q16, initial.sub_tick_q16);
            assert_eq!(after.flags, initial.flags);
        }
    }

    // 2e. Huge speed = 10_000.0 on 4-tick looping clip is capped at MAX_LOOPS_PER_TICK (4).
    {
        let mut sim = SimWorld::builder()
            .anim_library(library.clone())
            .build()
            .unwrap();
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                e,
                AnimPlayer::new(loop_handle)
                    .with_loop(true)
                    .with_speed(10_000.0),
            )
            .unwrap();

        sim.step().unwrap();
        let events = collect_current_anim_events(&sim);
        let count_a = events
            .iter()
            .filter(|ev| ev.event_id == anim_event_id("loop_a"))
            .count();
        let count_b = events
            .iter()
            .filter(|ev| ev.event_id == anim_event_id("loop_b"))
            .count();
        assert_eq!(count_a, MAX_LOOPS_PER_TICK as usize);
        assert_eq!(count_b, MAX_LOOPS_PER_TICK as usize);
        assert_eq!(events.len(), (MAX_LOOPS_PER_TICK as usize) * 2);
        let p = *sim.world().get::<AnimPlayer>(e).unwrap().unwrap();
        assert_eq!(p.time_ticks, 0);
        assert_eq!(p.sub_tick_q16, 0);
        assert!(p.is_playing());
        assert!(!p.is_finished());
    }

    // 2f. Zero-duration non-looping clip emits tick-0 marker once and finishes cleanly.
    {
        let mut sim = SimWorld::builder().anim_library(library).build().unwrap();
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(e, AnimPlayer::new(zero_handle))
            .unwrap();

        sim.step().unwrap();
        let evs0 = collect_current_anim_events(&sim);
        assert_eq!(evs0.len(), 1);
        assert_eq!(evs0[0].event_id, anim_event_id("instant"));
        assert_eq!(evs0[0].anim_tick, 0);

        let p = *sim.world().get::<AnimPlayer>(e).unwrap().unwrap();
        assert!(p.is_finished());
        assert!(!p.is_playing());

        sim.step().unwrap();
        assert!(collect_current_anim_events(&sim).is_empty());
    }
}

// -----------------------------------------------------------------------------
// 3. Canonical AnimEvent Total Sort Order Independent of ECS Iteration Order
// -----------------------------------------------------------------------------

#[test]
fn anim_events_are_strictly_sorted_independent_of_ecs_spawn_and_insertion_order() {
    let clip_a = AnimClip::new(
        "clip_alpha",
        10,
        10.0 / 60.0,
        false,
        None,
        vec![
            AnimMarker::new(1, "z_ev"),
            AnimMarker::new(0, "b_ev"),
            AnimMarker::new(0, "a_ev"),
        ],
        Vec::new(),
    )
    .unwrap();
    let clip_b = AnimClip::new(
        "clip_beta",
        10,
        10.0 / 60.0,
        false,
        None,
        vec![AnimMarker::new(1, "m_1"), AnimMarker::new(0, "m_0")],
        Vec::new(),
    )
    .unwrap();
    let ha = clip_a.handle;
    let hb = clip_b.handle;

    let mut lib_b = AnimLibrary::builder();
    lib_b.add_clip(clip_a).unwrap();
    lib_b.add_clip(clip_b).unwrap();
    let library = lib_b.build_arc().unwrap();

    let mut sim = SimWorld::builder().anim_library(library).build().unwrap();

    // Spawn 5 entities, despawn index 1 and respawn it (generation 2), then insert AnimPlayer
    // components in deliberately scrambled reverse/interleaved order!
    let e0 = sim.world_mut().spawn();
    let e1_old = sim.world_mut().spawn();
    let e2 = sim.world_mut().spawn();
    let e3 = sim.world_mut().spawn();
    let e4 = sim.world_mut().spawn();
    sim.world_mut().despawn(e1_old).unwrap();
    let e1_gen2 = sim.world_mut().spawn();
    assert_eq!(e1_gen2.index, e1_old.index);
    assert!(e1_gen2.generation > e1_old.generation);

    // Insert in reverse/interleaved order with speed = 2.0 so ticks 0 and 1 fire in the same tick.
    for (e, h) in [(e4, ha), (e2, hb), (e0, ha), (e3, hb), (e1_gen2, ha)] {
        sim.world_mut()
            .insert(e, AnimPlayer::new(h).with_speed(2.0))
            .unwrap();
    }

    sim.step().unwrap();
    let events = collect_current_anim_events(&sim);
    // 3 entities with clip_alpha (3 markers each) + 2 entities with clip_beta (2 markers each) = 13.
    assert_eq!(events.len(), 13);

    // Verify strict non-decreasing canonical sort key:
    // `((ev.entity.index, ev.entity.generation), ev.anim_tick, ev.clip_handle, ev.event_id)`
    let mut expected = events.clone();
    expected.sort_by_key(|ev| {
        (
            (ev.entity.index, ev.entity.generation),
            ev.anim_tick,
            ev.clip_handle,
            ev.event_id,
        )
    });
    assert_eq!(events, expected);
    // Entity index 0 must come first, then index 1 (gen 2), then 2, 3, 4.
    assert_eq!(events.first().unwrap().entity, e0);
    assert_eq!(events.last().unwrap().entity, e4);
}

// -----------------------------------------------------------------------------
// 4. SocketAttach Chaining, Cycles, Depth Limit, Dead/Missing Safety & IBM Helper
// -----------------------------------------------------------------------------

fn build_chain_library() -> (std::sync::Arc<AnimLibrary>, u32, u32) {
    // Skeleton with 3 joints:
    //   0: root (rest +0,0,0)
    //   1: unused_branch (parent 0, NOT a socket — must never affect socket chain!)
    //   2: mount_socket (parent 0, is_socket: true, animated translation along +X from 1.0 to 2.0)
    let root_bind = Mat4::IDENTITY;
    let unused_bind = Mat4::from_translation(Vec3::new(0.0, 99.0, 0.0));
    let mount_bind = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));

    let skel = SimSkeleton::from_joint_ibms(
        1,
        "link_skel",
        &[
            SimJointIbmInput {
                name: "root".to_owned(),
                parent: None,
                inverse_bind_matrix: root_bind.inverse().to_cols_array(),
                is_socket: false,
            },
            SimJointIbmInput {
                name: "unused_branch".to_owned(),
                parent: Some(0),
                inverse_bind_matrix: unused_bind.inverse().to_cols_array(),
                is_socket: false,
            },
            SimJointIbmInput {
                name: "mount".to_owned(),
                parent: Some(0),
                inverse_bind_matrix: mount_bind.inverse().to_cols_array(),
                is_socket: true,
            },
        ],
    )
    .unwrap();

    // Verify minimal ancestor chain ONLY contains [0, 2] (excludes unused_branch 1!).
    let socket_id = anim_socket_id("mount");
    assert_eq!(skel.sockets().len(), 1);
    assert_eq!(skel.socket_chain(socket_id).unwrap().chain, vec![0, 2]);

    let clip = AnimClip::new(
        "extend",
        10,
        1.0,
        false,
        Some(1),
        Vec::new(),
        vec![SimAnimChannel {
            joint_index: 2,
            property: AnimTargetProperty::Translation,
            interpolation: AnimInterpolation::Linear,
            times_s: vec![0.0, 1.0],
            values: vec![1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        }],
    )
    .unwrap();
    let clip_handle = clip.handle;

    let mut b = AnimLibrary::builder();
    b.add_skeleton(skel).unwrap();
    b.add_clip(clip).unwrap();
    (b.build_arc().unwrap(), clip_handle, socket_id)
}

#[test]
fn socket_attach_chaining_reverse_order_depth_limit_cycles_and_missing_targets() {
    let (library, clip_handle, socket_id) = build_chain_library();

    let mut sim = SimWorld::builder().anim_library(library).build().unwrap();

    // Allocate entities in REVERSE chain order (deepest child gets lowest EntityId!):
    //   e5 (depth 5 > MAX_ATTACH_DEPTH) -> e4 (depth 4) -> e3 (depth 3) -> e2 (depth 2) -> e1 (depth 1) -> root (depth 0)
    //   root itself has Parent(world_anchor) at x = 10.0!
    let e5 = sim.world_mut().spawn();
    let e4 = sim.world_mut().spawn();
    let e3 = sim.world_mut().spawn();
    let e2 = sim.world_mut().spawn();
    let e1 = sim.world_mut().spawn();
    let root = sim.world_mut().spawn();
    let world_anchor = sim.world_mut().spawn();

    let sentinel_tf = Transform3D::from_translation(Vec3::new(-77.0, -88.0, -99.0));
    sim.world_mut()
        .insert(
            world_anchor,
            Transform3D::from_translation(Vec3::new(10.0, 0.0, 0.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(
            root,
            Transform3D::from_translation(Vec3::new(0.5, 0.0, 0.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(root, Parent::new(world_anchor))
        .unwrap();
    sim.world_mut()
        .insert(root, AnimPlayer::new(clip_handle))
        .unwrap();

    for (child, target) in [(e1, root), (e2, e1), (e3, e2), (e4, e3), (e5, e4)] {
        sim.world_mut().insert(child, sentinel_tf).unwrap();
        sim.world_mut()
            .insert(child, AnimPlayer::new(clip_handle))
            .unwrap();
        sim.world_mut()
            .insert(child, SocketAttach::new(target, socket_id))
            .unwrap();
    }

    // Direct query API before stepping: root is at world x = 10.5, socket at t=0 is +1.0 => 11.5!
    let queried_e1_pose = sim
        .socket_world_transform(root, socket_id)
        .expect("root socket query succeeds");
    assert!((queried_e1_pose.position().x - 11.5).abs() < 1e-5);
    assert_no_neg_zero_transform(&queried_e1_pose);

    // Step 1 single tick (tick 0: evaluates all sockets at t=0, offset = +1.0 per hop!):
    //   root world x = 10.5
    //   e1 (depth 1) = 11.5
    //   e2 (depth 2) = 12.5
    //   e3 (depth 3) = 13.5
    //   e4 (depth 4 == MAX_ATTACH_DEPTH) = 14.5
    //   e5 (depth 5 > MAX_ATTACH_DEPTH) -> untouched sentinel_tf!
    sim.step().unwrap();

    for (entity, expected_x) in [(e1, 11.5), (e2, 12.5), (e3, 13.5), (e4, 14.5)] {
        let tf = *sim.world().get::<Transform3D>(entity).unwrap().unwrap();
        assert_no_neg_zero_transform(&tf);
        assert!(
            (tf.position().x - expected_x).abs() < 1e-4,
            "entity {entity:?} expected x={expected_x}, got {}",
            tf.position().x
        );
    }
    let e5_tf = *sim.world().get::<Transform3D>(e5).unwrap().unwrap();
    assert_eq!(
        e5_tf, sentinel_tf,
        "depth > MAX_ATTACH_DEPTH must leave Transform3D untouched"
    );

    // Move `world_anchor` to x = 20.0 before tick 1: on tick 1 (t = 0.1s -> socket offset = +1.1),
    // EVERY hop resolves with ZERO 1-tick lag!
    sim.world_mut()
        .get_mut::<Transform3D>(world_anchor)
        .unwrap()
        .unwrap()
        .set_position(Vec3::new(20.0, 0.0, 0.0));
    sim.step().unwrap();
    // root = 20.5, e1 = 21.6, e2 = 22.7, e3 = 23.8, e4 = 24.9
    for (entity, expected_x) in [(e1, 21.6), (e2, 22.7), (e3, 23.8), (e4, 24.9)] {
        let tf = *sim.world().get::<Transform3D>(entity).unwrap().unwrap();
        assert!(
            (tf.position().x - expected_x).abs() < 1e-4,
            "tick 1 entity {entity:?} expected x={expected_x}, got {}",
            tf.position().x
        );
    }
    assert_eq!(
        *sim.world().get::<Transform3D>(e5).unwrap().unwrap(),
        sentinel_tf
    );

    // Cycle A -> B -> A and self-cycle S -> S: both leave Transform3D untouched without panic!
    let cyc_a = sim.world_mut().spawn();
    let cyc_b = sim.world_mut().spawn();
    let self_cyc = sim.world_mut().spawn();
    let tf_a = Transform3D::from_translation(Vec3::new(1.0, 2.0, 3.0));
    let tf_b = Transform3D::from_translation(Vec3::new(4.0, 5.0, 6.0));
    let tf_s = Transform3D::from_translation(Vec3::new(7.0, 8.0, 9.0));

    for (e, tf) in [(cyc_a, tf_a), (cyc_b, tf_b), (self_cyc, tf_s)] {
        sim.world_mut().insert(e, tf).unwrap();
        sim.world_mut()
            .insert(e, AnimPlayer::new(clip_handle))
            .unwrap();
    }
    sim.world_mut()
        .insert(cyc_a, SocketAttach::new(cyc_b, socket_id))
        .unwrap();
    sim.world_mut()
        .insert(cyc_b, SocketAttach::new(cyc_a, socket_id))
        .unwrap();
    sim.world_mut()
        .insert(self_cyc, SocketAttach::new(self_cyc, socket_id))
        .unwrap();

    // Dead target, missing socket, and missing AnimPlayer cases:
    let dead_target = sim.world_mut().spawn();
    sim.world_mut().despawn(dead_target).unwrap();
    let attached_to_dead = sim.world_mut().spawn();
    let attached_missing_socket = sim.world_mut().spawn();
    let no_anim_target = sim.world_mut().spawn();
    let attached_no_anim = sim.world_mut().spawn();
    let inactive_attach = sim.world_mut().spawn();

    sim.world_mut()
        .insert(no_anim_target, Transform3D::IDENTITY)
        .unwrap();
    for e in [
        attached_to_dead,
        attached_missing_socket,
        attached_no_anim,
        inactive_attach,
    ] {
        sim.world_mut().insert(e, sentinel_tf).unwrap();
    }
    sim.world_mut()
        .insert(attached_to_dead, SocketAttach::new(dead_target, socket_id))
        .unwrap();
    sim.world_mut()
        .insert(
            attached_missing_socket,
            SocketAttach::from_socket_name(root, "nonexistent_socket"),
        )
        .unwrap();
    sim.world_mut()
        .insert(
            attached_no_anim,
            SocketAttach::new(no_anim_target, socket_id),
        )
        .unwrap();
    sim.world_mut()
        .insert(
            inactive_attach,
            SocketAttach::new(root, socket_id).with_active(false),
        )
        .unwrap();

    sim.step().unwrap();

    assert_eq!(
        *sim.world().get::<Transform3D>(cyc_a).unwrap().unwrap(),
        tf_a
    );
    assert_eq!(
        *sim.world().get::<Transform3D>(cyc_b).unwrap().unwrap(),
        tf_b
    );
    assert_eq!(
        *sim.world().get::<Transform3D>(self_cyc).unwrap().unwrap(),
        tf_s
    );
    assert!(sim.socket_world_transform(cyc_a, socket_id).is_none());
    assert!(sim.socket_world_transform(dead_target, socket_id).is_none());
    assert!(
        sim.socket_world_transform(root, anim_socket_id("nonexistent_socket"))
            .is_none()
    );

    for e in [
        attached_to_dead,
        attached_missing_socket,
        attached_no_anim,
        inactive_attach,
    ] {
        assert_eq!(
            *sim.world().get::<Transform3D>(e).unwrap().unwrap(),
            sentinel_tf,
            "invalid or inactive SocketAttach must leave Transform3D untouched"
        );
    }
}

// -----------------------------------------------------------------------------
// 5. Acceptance Probe (AC-3 Core): Headless Hitbox Open + Socket Collision at Tick 9
// -----------------------------------------------------------------------------

#[test]
fn acceptance_probe_ac3_headless_socket_hitbox_collides_on_tick_9_and_not_before() {
    // Skeleton:
    //   0: root (at origin)
    //   1: shoulder (parent 0, rotated around Y from +90 deg [weapon behind at -Z] down to 0 deg [weapon forward at +X])
    //   2: weapon_tip (parent 1, is_socket: true, rest local offset [+2.0, 0.0, 0.0])
    //
    // At ticks 0..8: shoulder holds/rotates behind or far away from target at (2.0, 0.0, 0.0).
    // At tick 9 (sample_t = 9/60 = 0.15s): shoulder reaches 0 deg rotation -> weapon_tip is at
    //   world (2.0, 0.0, 0.0), directly overlapping target at (2.0, 0.0, 0.0)!
    // Marker `hitbox_open` is authored at `tick = 9`.
    let skeleton = SimSkeleton::new(
        10,
        "fighter_rig",
        vec![
            SimJoint::identity("root", None, false),
            SimJoint::identity("shoulder", Some(0), false),
            SimJoint::new(
                "weapon_tip",
                Some(1),
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                true,
            ),
        ],
    )
    .unwrap();
    let weapon_socket_id = anim_socket_id("weapon_tip");

    // Step interpolation on shoulder rotation so ticks 0..8 have rotation = +90 deg Y
    // (weapon_tip at (0, 0, -2.0), 2.83m away from target at (2.0, 0, 0)), and at tick 9
    // (t = 9/60 = 0.15s) snaps cleanly to identity rotation (weapon_tip at (2.0, 0.0, 0.0))!
    let q_windup = Quat::from_rotation_y(FRAC_PI_2);
    let q_strike = Quat::IDENTITY;
    let clip = AnimClip::new(
        "heavy_slash",
        20,
        20.0 / 60.0,
        false,
        Some(10),
        vec![
            AnimMarker::new(9, "hitbox_open"),
            AnimMarker::new(14, "hitbox_close"),
        ],
        vec![SimAnimChannel {
            joint_index: 1,
            property: AnimTargetProperty::Rotation,
            interpolation: AnimInterpolation::Step,
            times_s: vec![0.0, 9.0 / 60.0, 14.0 / 60.0],
            values: vec![
                q_windup.x, q_windup.y, q_windup.z, q_windup.w, q_strike.x, q_strike.y, q_strike.z,
                q_strike.w, q_windup.x, q_windup.y, q_windup.z, q_windup.w,
            ],
        }],
    )
    .unwrap();
    let slash_handle = clip.handle;

    let mut lib_b = AnimLibrary::builder();
    lib_b.add_skeleton(skeleton).unwrap();
    lib_b.add_clip(clip).unwrap();
    let library = lib_b.build_arc().unwrap();

    // Pure headless SimWorld (zero renderer, Full3D, zero gravity so target stays stationary).
    let mut sim = SimWorld::builder()
        .clock(SimClock::HZ_60)
        .profile(WorldProfileConfig::full_3d().with_gravity([0.0, 0.0, 0.0]))
        .anim_library(library)
        .build()
        .unwrap();

    let attacker = sim.world_mut().spawn();
    sim.world_mut()
        .insert(attacker, Transform3D::IDENTITY)
        .unwrap();
    sim.world_mut()
        .insert(attacker, AnimPlayer::new(slash_handle))
        .unwrap();

    // Sensor hitbox entity attached to `weapon_tip` socket (kinematic body so Rapier tests
    // sensor overlaps against Fixed, Kinematic, and Dynamic targets in the same tick).
    let hitbox = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            hitbox,
            Transform3D::from_translation(Vec3::new(0.0, 0.0, -2.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(hitbox, SocketAttach::new(attacker, weapon_socket_id))
        .unwrap();
    sim.world_mut()
        .insert(hitbox, RigidBody::kinematic_position())
        .unwrap();
    sim.world_mut()
        .insert(hitbox, Collider::ball(0.25).with_sensor(true))
        .unwrap();

    // Target entity standing at (2.0, 0.0, 0.0).
    let target = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            target,
            Transform3D::from_translation(Vec3::new(2.0, 0.0, 0.0)),
        )
        .unwrap();
    sim.world_mut().insert(target, RigidBody::fixed()).unwrap();
    sim.world_mut()
        .insert(target, Collider::cuboid(0.4, 0.8, 0.4))
        .unwrap();

    let hitbox_open_id = anim_event_id("hitbox_open");
    let mut saw_tick9_anim_event = false;
    let mut saw_tick9_collision = false;

    for tick in 0..16u64 {
        sim.step().unwrap();
        let anim_events = collect_current_anim_events(&sim);
        let collisions = collect_current_collisions(&sim);

        let hit_target_started = collisions.iter().any(|c| {
            let pair_matches = (c.entity_a == hitbox && c.entity_b == target)
                || (c.entity_a == target && c.entity_b == hitbox);
            pair_matches
                && c.kind == CollisionEventKind::Started as u8
                && (c.flags & CollisionEventFlags::SENSOR) != 0
        });
        let hitbox_open_fired = anim_events.iter().any(|ev| {
            ev.entity == attacker
                && ev.clip_handle == slash_handle
                && ev.event_id == hitbox_open_id
                && ev.anim_tick == 9
                && ev.sim_tick == 9
        });

        if tick < 9 {
            assert!(
                !hitbox_open_fired,
                "hitbox_open must NOT fire before tick 9 (fired at tick {tick})"
            );
            assert!(
                !hit_target_started,
                "weapon hitbox must NOT collide with target before tick 9 (hit at tick {tick})"
            );
        } else if tick == 9 {
            assert!(
                hitbox_open_fired,
                "expected AnimEvent(hitbox_open, anim_tick=9, sim_tick=9) at tick 9; got {anim_events:?}"
            );
            assert!(
                hit_target_started,
                "expected sensor CollisionEvent(Started) between hitbox and target at tick 9; got {collisions:?}"
            );
            let hitbox_tf = *sim.world().get::<Transform3D>(hitbox).unwrap().unwrap();
            assert_no_neg_zero_transform(&hitbox_tf);
            assert!(
                (hitbox_tf.position() - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-4,
                "hitbox transform at tick 9 must match weapon_tip socket at (2, 0, 0), got {:?}",
                hitbox_tf.position()
            );
            let queried_tick9 = sim
                .socket_world_transform_at(attacker, weapon_socket_id, 9, 0)
                .expect("socket_world_transform_at(attacker, weapon_socket, 9, 0) succeeds");
            assert_no_neg_zero_transform(&queried_tick9);
            assert!(
                (queried_tick9.position() - hitbox_tf.position()).length() < 1e-5,
                "socket_world_transform_at(9, 0) position {:?} must match SocketAttach hitbox {:?}",
                queried_tick9.position(),
                hitbox_tf.position()
            );
            assert!(
                queried_tick9.rotation().dot(hitbox_tf.rotation()).abs() > 1.0 - 1e-5,
                "socket_world_transform_at(9, 0) rotation must match SocketAttach hitbox"
            );
            saw_tick9_anim_event = true;
            saw_tick9_collision = true;
        }
    }

    assert!(saw_tick9_anim_event);
    assert!(saw_tick9_collision);
}

// -----------------------------------------------------------------------------
// 6. 100-Tick Rollback Parity (Continuous vs Periodic Checkpoint/Restore)
// -----------------------------------------------------------------------------

fn build_rollback_world() -> SimWorld {
    let skel = SimSkeleton::new(
        7,
        "hero_skel",
        vec![
            SimJoint::identity("root", None, false),
            SimJoint::new(
                "arm",
                Some(0),
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                false,
            ),
            SimJoint::new(
                "hand_socket",
                Some(1),
                [1.2, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                true,
            ),
        ],
    )
    .unwrap();

    let swing_clip = AnimClip::new(
        "swing_loop",
        24,
        24.0 / 60.0,
        true,
        Some(7),
        vec![
            AnimMarker::new(0, "windup"),
            AnimMarker::new(8, "strike"),
            AnimMarker::new(16, "follow_through"),
        ],
        vec![
            SimAnimChannel {
                joint_index: 1,
                property: AnimTargetProperty::Rotation,
                interpolation: AnimInterpolation::Linear,
                times_s: vec![0.0, 12.0 / 60.0, 24.0 / 60.0],
                values: vec![
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.707_106_77,
                    0.0,
                    0.707_106_77,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ],
            },
            SimAnimChannel {
                joint_index: 2,
                property: AnimTargetProperty::Translation,
                interpolation: AnimInterpolation::CubicSpline,
                times_s: vec![0.0, 24.0 / 60.0],
                values: vec![
                    0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.5, 0.2, 0.0, -0.5, -0.2, 0.0, 1.2, 0.0, 0.0,
                    0.0, 0.0, 0.0,
                ],
            },
        ],
    )
    .unwrap();

    let taunt_clip = AnimClip::new(
        "taunt_once",
        30,
        30.0 / 60.0,
        false,
        Some(7),
        vec![AnimMarker::new(5, "shout"), AnimMarker::new(30, "done")],
        Vec::new(),
    )
    .unwrap();

    let swing_h = swing_clip.handle;
    let taunt_h = taunt_clip.handle;
    let socket_id = anim_socket_id("hand_socket");

    let mut lib_b = AnimLibrary::builder();
    lib_b.add_skeleton(skel).unwrap();
    lib_b.add_clip(swing_clip).unwrap();
    lib_b.add_clip(taunt_clip).unwrap();
    let library = lib_b.build_arc().unwrap();

    let mut sim = SimWorld::builder()
        .seed(0xA11_CE55)
        .clock(SimClock::HZ_60)
        .profile(WorldProfileConfig::full_3d().with_gravity([0.0, 0.0, 0.0]))
        .checkpoint_slots(4)
        .anim_library(library)
        .build()
        .unwrap();

    let fighter = sim.world_mut().spawn();
    sim.world_mut()
        .insert(fighter, Transform3D::IDENTITY)
        .unwrap();
    sim.world_mut()
        .insert(
            fighter,
            AnimPlayer::new(swing_h).with_loop(true).with_speed(1.25),
        )
        .unwrap();

    let weapon = sim.world_mut().spawn();
    sim.world_mut()
        .insert(weapon, Transform3D::IDENTITY)
        .unwrap();
    sim.world_mut()
        .insert(weapon, SocketAttach::new(fighter, socket_id))
        .unwrap();
    sim.world_mut()
        .insert(weapon, RigidBody::kinematic_position())
        .unwrap();
    sim.world_mut()
        .insert(weapon, Collider::ball(0.3).with_sensor(true))
        .unwrap();

    let npc = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            npc,
            Transform3D::from_translation(Vec3::new(0.0, 1.0, -1.2)),
        )
        .unwrap();
    sim.world_mut().insert(npc, RigidBody::fixed()).unwrap();
    sim.world_mut().insert(npc, Collider::ball(0.4)).unwrap();
    sim.world_mut()
        .insert(npc, AnimPlayer::new(taunt_h).with_speed(0.75))
        .unwrap();

    sim
}

#[test]
fn rollback_parity_100_ticks_matches_continuous_state_hash_and_anim_event_history() {
    let mut continuous = build_rollback_world();
    let mut rollback = build_rollback_world();
    assert_eq!(continuous.state_hash(), rollback.state_hash());

    let mut continuous_events: Vec<Vec<AnimEvent>> = Vec::with_capacity(100);
    let mut continuous_hashes = Vec::with_capacity(100);
    for _ in 0..100 {
        continuous.step().unwrap();
        continuous_events.push(collect_current_anim_events(&continuous));
        continuous_hashes.push(continuous.state_hash());
    }

    let mut rollback_events: Vec<Vec<AnimEvent>> = Vec::with_capacity(100);
    let mut rollback_hashes = Vec::with_capacity(100);

    for tick in 0..100usize {
        // Periodically capture checkpoint, diverge speculatively for 5 ticks (including
        // mutating an entity), restore checkpoint, then resume canonical execution!
        if tick % 20 == 0 {
            let slot = (tick / 20) % 4;
            let pre_hash = rollback.state_hash();
            let cp_tick = rollback.capture_checkpoint(slot).unwrap();
            assert_eq!(cp_tick, tick as u64);

            // Speculative divergence: spawn an extra entity and step 5 ticks.
            let ghost = rollback.world_mut().spawn();
            rollback
                .world_mut()
                .insert(
                    ghost,
                    Transform3D::from_translation(Vec3::new(5.0, 5.0, 5.0)),
                )
                .unwrap();
            rollback.step_n(5).unwrap();
            assert_ne!(rollback.state_hash(), pre_hash);

            // Roll back cleanly to checkpoint.
            let restored = rollback.restore_checkpoint(slot).unwrap();
            assert_eq!(restored, tick as u64);
            assert_eq!(rollback.state_hash(), pre_hash);
        }

        rollback.step().unwrap();
        rollback_events.push(collect_current_anim_events(&rollback));
        rollback_hashes.push(rollback.state_hash());
    }

    assert_eq!(continuous_events, rollback_events);
    assert_eq!(continuous_hashes, rollback_hashes);
    assert_eq!(continuous.state_hash(), rollback.state_hash());
    assert!(
        continuous_events.iter().map(Vec::len).sum::<usize>() > 10,
        "rollback parity test must exercise real emitted AnimEvents"
    );
}

// -----------------------------------------------------------------------------
// 7. Targeted Regression Tests (Parent+SocketAttach, Resume, Marker Bounds/Loop)
// -----------------------------------------------------------------------------

#[test]
fn socket_attach_with_non_identity_parent_avoids_double_transform() {
    let (library, clip_handle, socket_id) = build_chain_library();
    let mut sim = SimWorld::builder().anim_library(library).build().unwrap();

    // Target character at world (5, 1, -2) rotated +90 deg around Y.
    // At tick 0, `mount` socket local translation is (+1, 0, 0), so rotated by +90 deg Y
    // its world offset is (0, 0, -1), giving exact socket world pos = (5, 1, -3).
    let target_rot = Quat::from_rotation_y(FRAC_PI_2);
    let target_tf =
        Transform3D::from_pos_rot_scale(Vec3::new(5.0, 1.0, -2.0), target_rot, Vec3::ONE);
    let target = sim.world_mut().spawn();
    sim.world_mut().insert(target, target_tf).unwrap();
    sim.world_mut()
        .insert(target, AnimPlayer::new(clip_handle))
        .unwrap();

    // Separate non-identity Parent for the attached entity (translated AND rotated).
    let parent_rot = Quat::from_rotation_z(FRAC_PI_2);
    let parent_tf =
        Transform3D::from_pos_rot_scale(Vec3::new(10.0, -4.0, 3.0), parent_rot, Vec3::ONE);
    let parent = sim.world_mut().spawn();
    sim.world_mut().insert(parent, parent_tf).unwrap();

    // Entity has BOTH `Parent(parent)` and `SocketAttach(target, socket_id)`.
    let attached = sim.world_mut().spawn();
    sim.world_mut()
        .insert(attached, Transform3D::IDENTITY)
        .unwrap();
    sim.world_mut()
        .insert(attached, Parent::new(parent))
        .unwrap();
    sim.world_mut()
        .insert(attached, SocketAttach::new(target, socket_id))
        .unwrap();

    let expected_world = sim
        .socket_world_transform_at(target, socket_id, 0, 0)
        .expect("socket world pose at tick 0");
    assert!((expected_world.position() - Vec3::new(5.0, 1.0, -3.0)).length() < 1e-5);

    sim.step().unwrap();

    // GlobalTransform3D propagated in Phase 8 must match the exact world socket pose (no double transform).
    let global = *sim
        .world()
        .get::<GlobalTransform3D>(attached)
        .unwrap()
        .expect("GlobalTransform3D populated by Phase 8 TransformPropagate");
    let global_mat = Mat4::from_cols_array_2d(&global.cols);
    let expected_mat = expected_world.to_mat4();
    let max_diff = global_mat
        .to_cols_array()
        .iter()
        .zip(expected_mat.to_cols_array().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "GlobalTransform3D must equal exact socket world pose without double-transform (max_diff={max_diff}, global={global_mat:?}, expected={expected_mat:?})"
    );
}

#[test]
fn resuming_finished_oneshot_without_rewinding_does_not_double_fire_end_marker() {
    let clip = AnimClip::new(
        "oneshot_resume_test",
        4,
        4.0 / 60.0,
        false,
        None,
        vec![AnimMarker::new(0, "start"), AnimMarker::new(4, "end")],
        Vec::new(),
    )
    .unwrap();
    let handle = clip.handle;
    let mut b = AnimLibrary::builder();
    b.add_clip(clip).unwrap();
    let library = b.build_arc().unwrap();

    let mut sim = SimWorld::builder().anim_library(library).build().unwrap();
    let e = sim.world_mut().spawn();
    sim.world_mut().insert(e, AnimPlayer::new(handle)).unwrap();

    let mut end_fires = 0usize;
    for _ in 0..5 {
        sim.step().unwrap();
        end_fires += collect_current_anim_events(&sim)
            .into_iter()
            .filter(|ev| ev.event_id == anim_event_id("end"))
            .count();
    }
    assert_eq!(end_fires, 1);

    let p = *sim.world().get::<AnimPlayer>(e).unwrap().unwrap();
    assert!(p.is_finished());
    assert!(!p.is_playing());
    assert_eq!(p.time_ticks, 4);

    // Re-set PLAYING on the already-finished one-shot sitting at duration_ticks.
    sim.world_mut()
        .get_mut::<AnimPlayer>(e)
        .unwrap()
        .unwrap()
        .flags |= ANIM_PLAYER_FLAG_PLAYING;

    sim.step().unwrap();
    assert!(
        collect_current_anim_events(&sim).is_empty(),
        "re-setting PLAYING on a finished one-shot must not re-emit end markers"
    );
    let p_after = *sim.world().get::<AnimPlayer>(e).unwrap().unwrap();
    assert!(p_after.is_finished());
    assert!(!p_after.is_playing());
    assert_eq!(p_after.time_ticks, 4);
    assert_eq!(p_after.sub_tick_q16, 0);
}

#[test]
fn clip_rejects_out_of_bounds_marker_and_loop_wrap_emits_end_marker_once_per_loop() {
    // 1. Marker tick > duration_ticks must be rejected with SimError::InvalidAnimation.
    let err = AnimClip::new(
        "bad_marker_clip",
        10,
        10.0 / 60.0,
        false,
        None,
        vec![AnimMarker::new(11, "past_end")],
        Vec::new(),
    )
    .expect_err("marker.tick > duration_ticks must fail validation");
    assert!(
        matches!(err, SimError::InvalidAnimation { .. }),
        "expected SimError::InvalidAnimation, got {err:?}"
    );

    // 2. Looping clip with a marker at tick == duration_ticks fires exactly once per loop wrap.
    let loop_clip = AnimClip::new(
        "loop_with_end_marker",
        4,
        4.0 / 60.0,
        true,
        None,
        vec![
            AnimMarker::new(0, "loop_start"),
            AnimMarker::new(4, "loop_end"),
        ],
        Vec::new(),
    )
    .unwrap();
    let handle = loop_clip.handle;
    let mut b = AnimLibrary::builder();
    b.add_clip(loop_clip).unwrap();
    let library = b.build_arc().unwrap();

    let mut sim = SimWorld::builder().anim_library(library).build().unwrap();
    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, AnimPlayer::new(handle).with_loop(true))
        .unwrap();

    // Run 12 ticks (3 complete 4-tick loops):
    //   loop_start fires at sim ticks 0, 4, 8
    //   loop_end   fires at sim ticks 3, 7, 11 (once per wrap, never double-fired!)
    let mut start_ticks = Vec::new();
    let mut end_ticks = Vec::new();
    for _ in 0..12 {
        sim.step().unwrap();
        for ev in collect_current_anim_events(&sim) {
            if ev.event_id == anim_event_id("loop_start") {
                start_ticks.push(ev.sim_tick);
            } else if ev.event_id == anim_event_id("loop_end") {
                end_ticks.push(ev.sim_tick);
            }
        }
    }
    assert_eq!(start_ticks, vec![0, 4, 8]);
    assert_eq!(end_ticks, vec![3, 7, 11]);
}
