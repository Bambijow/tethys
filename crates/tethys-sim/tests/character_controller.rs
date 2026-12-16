//! AC-3: 2D & 3D kinematic character controller integration tests covering ghost-vertex
//! suppression across coplanar tiles + wall stops, one-way platforms, slopes, tick-counted
//! coyote time & jump buffer, 3D stair climbing + headroom + snap-to-ground, kinematic pushing
//! of dynamic bodies, and sorted collision event invariants.

use tethys_core::math::{Quat, Vec2, Vec3};
use tethys_ecs::EntityId;
use tethys_sim::{
    CharacterCollisionEvent, CharacterController2D, CharacterController2DFlags,
    CharacterController3D, Collider, CollisionEvent, FixedMainSchedule, PhysicsPlane, RigidBody,
    RigidBodyFlags, Rotation2D, SimClock, SimWorld, StaticColliderSet2D, StaticColliderSet3D,
    StaticColliderSpec2D, StaticColliderSpec3D, StaticColliders, Transform3D, WorldProfileConfig,
    sort_character_collision_events,
};

fn spawn_kinematic_char_2d(
    sim: &mut SimWorld,
    pos: Vec3,
    collider: Collider,
    ctrl: CharacterController2D,
) -> EntityId {
    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, Transform3D::from_translation(pos))
        .unwrap();
    sim.world_mut()
        .insert(e, RigidBody::kinematic_position())
        .unwrap();
    sim.world_mut().insert(e, collider).unwrap();
    sim.world_mut().insert(e, ctrl).unwrap();
    e
}

fn spawn_kinematic_char_3d(
    sim: &mut SimWorld,
    pos: Vec3,
    collider: Collider,
    ctrl: CharacterController3D,
) -> EntityId {
    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, Transform3D::from_translation(pos))
        .unwrap();
    sim.world_mut()
        .insert(e, RigidBody::kinematic_position())
        .unwrap();
    sim.world_mut().insert(e, collider).unwrap();
    sim.world_mut().insert(e, ctrl).unwrap();
    e
}

// =============================================================================
// 1. 12 abutting coplanar tiles + wall at x = 12.0 across 3 speeds
// =============================================================================

#[test]
fn character_2d_coplanar_tile_runway_zero_ghost_vertex_and_wall_stop() {
    let mut b = StaticColliderSet2D::builder();
    // 12 abutting coplanar 1m x 1m tiles: [0..1], [1..2], ..., [11..12] (y_top = 0.0)
    for i in 0..12 {
        b.add_cuboid(Vec2::new(i as f32 + 0.5, -0.5), Vec2::new(0.5, 0.5));
    }
    // Real vertical wall seated directly on the final tile seam at x = 12.0.
    b.add_cuboid(Vec2::new(12.5, 2.0), Vec2::new(0.5, 2.0));
    let static_set = b.build_arc().unwrap();

    let half_w = 0.4f32;
    let half_h = 0.5f32;
    let skin = 0.01f32;
    let start_y = half_h + skin; // 0.51
    let wall_stop_x = 12.0 - half_w - skin; // 11.59

    for &speed in &[0.03f32, 0.12f32, 0.35f32] {
        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, 0.0, 0.0]),
            FixedMainSchedule::empty(),
            StaticColliders::from(std::sync::Arc::clone(&static_set)),
            1,
        )
        .unwrap();

        let mut ctrl = CharacterController2D {
            contact_skin: skin,
            ..Default::default()
        };
        // Disable autostep so ghost-vertex suppression alone is verified across all 11 seams.
        ctrl.flags &= !CharacterController2DFlags::AUTOSTEP_ENABLED;
        ctrl.set_desired_translation(Vec2::new(speed, -0.02));

        let player = spawn_kinematic_char_2d(
            &mut sim,
            Vec3::new(0.5, start_y, 0.0),
            Collider::cuboid_2d(half_w, half_h),
            ctrl,
        );

        let ticks_needed = ((12.5 / speed).ceil() as u64) + 15;
        let mut prev_x = 0.5f32;
        for tick in 0..ticks_needed {
            sim.step().unwrap();
            let tf = *sim.world().get::<Transform3D>(player).unwrap().unwrap();
            let cc = *sim
                .world()
                .get::<CharacterController2D>(player)
                .unwrap()
                .unwrap();

            assert!(
                cc.is_grounded(),
                "speed={speed}: must stay grounded across all 11 tile seams on tick {tick}"
            );
            assert!(
                (tf.pos[1] - start_y).abs() < 1.0e-3,
                "speed={speed}: zero vertical pop across seams on tick {tick}, y={}",
                tf.pos[1]
            );
            // Before reaching the wall at x = 11.59, every tick must advance the full `speed`
            // with zero horizontal snag or velocity drop!
            if prev_x + speed < wall_stop_x - 0.01 {
                let dx = tf.pos[0] - prev_x;
                assert!(
                    (dx - speed).abs() < 1.0e-4,
                    "speed={speed}: ghost vertex snag on tick {tick}: prev_x={prev_x}, dx={dx}"
                );
            }
            // Zero clipping into the real vertical wall at x = 12.0!
            assert!(
                tf.pos[0] <= wall_stop_x + 0.005,
                "speed={speed}: clipped into real vertical wall on tick {tick}: x={}",
                tf.pos[0]
            );
            prev_x = tf.pos[0];
        }

        let final_tf = *sim.world().get::<Transform3D>(player).unwrap().unwrap();
        assert!(
            (final_tf.pos[0] - wall_stop_x).abs() < 0.02,
            "speed={speed}: expected clean solid stop at wall (~{wall_stop_x}), got x={}",
            final_tf.pos[0]
        );
    }
}

// =============================================================================
// 2. One-way platforms: pass up, land on top, drop through, no side-edge snag
// =============================================================================

#[test]
fn character_2d_one_way_platforms_pass_up_land_and_drop_through() {
    let mut b = StaticColliderSet2D::builder();
    // Solid floor at y_top = 0.0
    b.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(20.0, 0.5));
    // One-way platform at y_top = 2.0 (x in [-2.5..2.5], y in [1.8..2.0])
    b.add_one_way_cuboid(Vec2::new(0.0, 1.9), Vec2::new(2.5, 0.1));
    let static_set = b.build_arc().unwrap();

    let mut sim = SimWorld::new(
        SimClock::HZ_60,
        WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, 0.0, 0.0]),
        FixedMainSchedule::empty(),
        StaticColliders::from(static_set),
        1,
    )
    .unwrap();

    let mut ctrl = CharacterController2D::default();
    ctrl.set_desired_translation(Vec2::new(0.0, 0.25));
    let player = spawn_kinematic_char_2d(
        &mut sim,
        Vec3::new(0.0, 0.51, 0.0),
        Collider::cuboid_2d(0.4, 0.5),
        ctrl,
    );

    // 1. Jump upward cleanly through one-way platform (zero underside snag).
    let mut prev_y = 0.51f32;
    for tick in 0..12 {
        sim.step().unwrap();
        let tf = *sim.world().get::<Transform3D>(player).unwrap().unwrap();
        assert!(
            (tf.pos[1] - prev_y - 0.25).abs() < 1.0e-4,
            "upward jump through one-way platform must not snag on tick {tick}"
        );
        prev_y = tf.pos[1];
    }
    assert!(prev_y > 3.4);

    // 2. Descend from above and land solidly on top of one-way platform (y_top = 2.0 -> center = 2.51).
    sim.world_mut()
        .get_mut::<CharacterController2D>(player)
        .unwrap()
        .unwrap()
        .set_desired_translation(Vec2::new(0.0, -0.2));
    sim.step_n(15).unwrap();
    let tf_landed = *sim.world().get::<Transform3D>(player).unwrap().unwrap();
    let cc_landed = *sim
        .world()
        .get::<CharacterController2D>(player)
        .unwrap()
        .unwrap();
    assert!(cc_landed.is_grounded(), "must land solidly on one-way top");
    assert!(
        (tf_landed.pos[1] - 2.51).abs() < 0.02,
        "expected landing at y~2.51, got y={}",
        tf_landed.pos[1]
    );

    // 3. Drop through cleanly when DROP_THROUGH_ONE_WAY is set.
    {
        let cc = sim
            .world_mut()
            .get_mut::<CharacterController2D>(player)
            .unwrap()
            .unwrap();
        cc.set_drop_through_one_way(true);
        cc.set_desired_translation(Vec2::new(0.0, -0.2));
    }
    sim.step_n(15).unwrap();
    let tf_floor = *sim.world().get::<Transform3D>(player).unwrap().unwrap();
    let cc_floor = *sim
        .world()
        .get::<CharacterController2D>(player)
        .unwrap()
        .unwrap();
    assert!(cc_floor.is_grounded());
    assert!(
        (tf_floor.pos[1] - 0.51).abs() < 0.02,
        "must fall cleanly through one-way platform to solid floor (~0.51), got y={}",
        tf_floor.pos[1]
    );

    // 4. Horizontal sweep across platform edge while below top: zero side-edge snag.
    let mut edge_ctrl = CharacterController2D::default();
    edge_ctrl.set_desired_translation(Vec2::new(0.2, 0.0));
    let edge_runner = spawn_kinematic_char_2d(
        &mut sim,
        Vec3::new(-3.5, 1.9, 0.0),
        Collider::cuboid_2d(0.4, 0.5),
        edge_ctrl,
    );
    sim.step_n(20).unwrap();
    let tf_edge = *sim
        .world()
        .get::<Transform3D>(edge_runner)
        .unwrap()
        .unwrap();
    assert!(
        (tf_edge.pos[0] - 0.5).abs() < 0.02,
        "horizontal pass across one-way side edge must not snag, got x={}",
        tf_edge.pos[0]
    );
}

// =============================================================================
// 3. Slopes (climbable vs steep slide), exact coyote time, exact jump buffer
// =============================================================================

#[test]
fn character_2d_slopes_coyote_time_and_jump_buffer() {
    let cos30 = 0.75f32.sqrt();
    let sin30 = 0.5f32;
    let cos60 = 0.5f32;
    let sin60 = 0.75f32.sqrt();

    let mut b = StaticColliderSet2D::builder();
    // Base floor
    b.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(10.0, 0.5));
    // 30-degree climbable ramp
    b.add_collider(
        StaticColliderSpec2D::cuboid(Vec2::new(3.0, 0.6), Vec2::new(2.5, 0.1))
            .with_rotation(Rotation2D::from_cos_sin(cos30, sin30).unwrap()),
    );
    // 60-degree steep slide ramp
    b.add_cuboid(Vec2::new(15.0, -0.5), Vec2::new(5.0, 0.5));
    b.add_collider(
        StaticColliderSpec2D::cuboid(Vec2::new(15.0, 1.5), Vec2::new(2.0, 0.1))
            .with_rotation(Rotation2D::from_cos_sin(cos60, sin60).unwrap()),
    );
    // Ledge for coyote-time tests (y_top = 5.0, x in [30..32]) + floor below (y_top = 0.0)
    b.add_cuboid(Vec2::new(31.0, 4.5), Vec2::new(1.0, 0.5));
    b.add_cuboid(Vec2::new(40.0, -0.5), Vec2::new(15.0, 0.5));
    let static_set = b.build_arc().unwrap();

    let mut sim = SimWorld::new(
        SimClock::HZ_60,
        WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, 0.0, 0.0]),
        FixedMainSchedule::empty(),
        StaticColliders::from(static_set),
        1,
    )
    .unwrap();

    // A. Climbable 30-degree slope -> GROUNDED | ON_SLOPE and gains elevation.
    let mut climb_ctrl = CharacterController2D::default();
    climb_ctrl.flags &= !CharacterController2DFlags::AUTOSTEP_ENABLED;
    climb_ctrl.set_desired_translation(Vec2::new(0.1, -0.05));
    let climber = spawn_kinematic_char_2d(
        &mut sim,
        Vec3::new(1.5, 0.8, 0.0),
        Collider::ball(0.3),
        climb_ctrl,
    );
    let mut saw_climb_slope = false;
    for _ in 0..25 {
        sim.step().unwrap();
        let cc = *sim
            .world()
            .get::<CharacterController2D>(climber)
            .unwrap()
            .unwrap();
        if cc.is_grounded() && cc.is_on_slope() {
            saw_climb_slope = true;
        }
    }
    let climber_tf = *sim.world().get::<Transform3D>(climber).unwrap().unwrap();
    assert!(saw_climb_slope, "30° ramp must set GROUNDED | ON_SLOPE");
    assert!(climber_tf.pos[1] > 1.0, "climber must ascend 30° ramp");

    // B. Steep 60-degree slope -> SLIDING_DOWN_SLOPE and slides downhill.
    let mut steep_ctrl = CharacterController2D::default();
    steep_ctrl.flags &= !CharacterController2DFlags::AUTOSTEP_ENABLED;
    steep_ctrl.set_desired_translation(Vec2::new(0.05, -0.1));
    let slider = spawn_kinematic_char_2d(
        &mut sim,
        Vec3::new(14.5, 2.2, 0.0),
        Collider::ball(0.3),
        steep_ctrl,
    );
    let mut saw_sliding = false;
    for _ in 0..20 {
        sim.step().unwrap();
        let cc = *sim
            .world()
            .get::<CharacterController2D>(slider)
            .unwrap()
            .unwrap();
        if cc.is_sliding_down_slope() {
            saw_sliding = true;
        }
    }
    let slider_tf = *sim.world().get::<Transform3D>(slider).unwrap().unwrap();
    assert!(saw_sliding, "60° steep slope must set SLIDING_DOWN_SLOPE");
    assert!(slider_tf.pos[1] < 2.2 && slider_tf.pos[0] < 14.5);

    // C. Exact tick-counted coyote window:
    //    coyote_max_ticks = 4:
    //    - Grounded tick sets coyote_remaining_ticks = 4.
    //    - Airborne ticks 1, 2, 3 decrement remaining to 3, 2, 1 (> 0 -> jump succeeds on last valid tick!).
    //    - Airborne tick 4 decrements remaining to 0 (== 0 -> jump FAILS!).
    let make_coyote_tester = |sim: &mut SimWorld| {
        let mut ctrl = CharacterController2D {
            coyote_max_ticks: 4,
            jump_buffer_max_ticks: 3,
            ..Default::default()
        };
        ctrl.set_desired_translation(Vec2::ZERO);
        let e = spawn_kinematic_char_2d(
            sim,
            Vec3::new(31.5, 5.41, 0.0),
            Collider::cuboid_2d(0.4, 0.4),
            ctrl,
        );
        sim.step().unwrap();
        assert!(
            sim.world()
                .get::<CharacterController2D>(e)
                .unwrap()
                .unwrap()
                .is_grounded()
        );
        assert_eq!(
            sim.world()
                .get::<CharacterController2D>(e)
                .unwrap()
                .unwrap()
                .coyote_remaining_ticks,
            4
        );
        // Step off ledge -> airborne tick 1 (coyote 4 -> 3).
        sim.world_mut()
            .get_mut::<CharacterController2D>(e)
            .unwrap()
            .unwrap()
            .set_desired_translation(Vec2::new(1.5, 0.0));
        sim.step().unwrap();
        assert_eq!(
            sim.world()
                .get::<CharacterController2D>(e)
                .unwrap()
                .unwrap()
                .coyote_remaining_ticks,
            3
        );
        // Airborne tick 2 (coyote 3 -> 2).
        sim.world_mut()
            .get_mut::<CharacterController2D>(e)
            .unwrap()
            .unwrap()
            .set_desired_translation(Vec2::new(0.0, -0.05));
        sim.step().unwrap();
        assert_eq!(
            sim.world()
                .get::<CharacterController2D>(e)
                .unwrap()
                .unwrap()
                .coyote_remaining_ticks,
            2
        );
        e
    };

    // Case C1: Jump requested on last valid coyote tick (coyote 2 -> 1 > 0) -> SUCCEEDS!
    let coyote_ok = make_coyote_tester(&mut sim);
    sim.world_mut()
        .get_mut::<CharacterController2D>(coyote_ok)
        .unwrap()
        .unwrap()
        .request_jump();
    sim.step().unwrap();
    let cc_ok = *sim
        .world()
        .get::<CharacterController2D>(coyote_ok)
        .unwrap()
        .unwrap();
    assert!(
        cc_ok.jump_consumed(),
        "coyote jump must succeed on final valid coyote tick"
    );
    assert_eq!(cc_ok.coyote_remaining_ticks, 0);

    // Case C2: Despawn `coyote_ok` so the ledge landing area is clear, wait 1 extra airborne tick
    // (coyote 2 -> 1), then request jump on next tick (1 -> 0) -> FAILS!
    sim.world_mut().despawn(coyote_ok).unwrap();
    let coyote_late = make_coyote_tester(&mut sim);
    sim.step().unwrap(); // coyote 2 -> 1
    assert_eq!(
        sim.world()
            .get::<CharacterController2D>(coyote_late)
            .unwrap()
            .unwrap()
            .coyote_remaining_ticks,
        1
    );
    sim.world_mut()
        .get_mut::<CharacterController2D>(coyote_late)
        .unwrap()
        .unwrap()
        .request_jump();
    sim.step().unwrap(); // coyote 1 -> 0 (expired!)
    let cc_late = *sim
        .world()
        .get::<CharacterController2D>(coyote_late)
        .unwrap()
        .unwrap();
    assert!(
        !cc_late.jump_consumed(),
        "coyote jump must fail once coyote_remaining_ticks expires to 0"
    );
    assert_eq!(cc_late.coyote_remaining_ticks, 0);

    // D. Exact tick-counted jump buffer window (jump_buffer_max_ticks = 3):
    //    - Tick 1 (airborne, JUMP_REQUESTED): buffer = 3
    //    - Tick 2 (airborne): buffer = 2
    //    - Tick 3 (lands): buffer = 1 > 0 -> JUMP_CONSUMED!
    let mut jb_ok_ctrl = CharacterController2D {
        coyote_max_ticks: 0,
        jump_buffer_max_ticks: 3,
        ..Default::default()
    };
    jb_ok_ctrl.set_desired_translation(Vec2::new(0.0, -0.2));
    jb_ok_ctrl.request_jump();
    // Floor at y_top = 0.0, half_h = 0.4 -> lands at y = 0.41. Start at y = 1.01 -> 3 ticks of -0.2.
    let jb_ok = spawn_kinematic_char_2d(
        &mut sim,
        Vec3::new(38.0, 1.01, 0.0),
        Collider::cuboid_2d(0.4, 0.4),
        jb_ok_ctrl,
    );
    sim.step().unwrap(); // y = 0.81, buf = 3
    assert!(
        !sim.world()
            .get::<CharacterController2D>(jb_ok)
            .unwrap()
            .unwrap()
            .jump_consumed()
    );
    sim.step().unwrap(); // y = 0.61, buf = 2
    assert!(
        !sim.world()
            .get::<CharacterController2D>(jb_ok)
            .unwrap()
            .unwrap()
            .jump_consumed()
    );
    sim.step().unwrap(); // y = 0.41 (lands!), buf = 1 > 0 -> CONSUMED!
    let cc_jb_ok = *sim
        .world()
        .get::<CharacterController2D>(jb_ok)
        .unwrap()
        .unwrap();
    assert!(cc_jb_ok.is_grounded());
    assert!(
        cc_jb_ok.jump_consumed(),
        "buffered jump must fire on landing within jump_buffer_max_ticks"
    );
    assert_eq!(cc_jb_ok.jump_buffer_remaining_ticks, 0);

    //    - Expired jump buffer: start 1 tick higher (y = 1.21 -> lands on Tick 4 when buffer 1 -> 0).
    let mut jb_late_ctrl = CharacterController2D {
        coyote_max_ticks: 0,
        jump_buffer_max_ticks: 3,
        ..Default::default()
    };
    jb_late_ctrl.set_desired_translation(Vec2::new(0.0, -0.2));
    jb_late_ctrl.request_jump();
    let jb_late = spawn_kinematic_char_2d(
        &mut sim,
        Vec3::new(42.0, 1.21, 0.0),
        Collider::cuboid_2d(0.4, 0.4),
        jb_late_ctrl,
    );
    sim.step_n(3).unwrap(); // ticks 1..3 airborne (buf 3 -> 2 -> 1)
    assert!(
        !sim.world()
            .get::<CharacterController2D>(jb_late)
            .unwrap()
            .unwrap()
            .is_grounded()
    );
    sim.step().unwrap(); // tick 4 lands, buf 1 -> 0 -> EXPIRED!
    let cc_jb_late = *sim
        .world()
        .get::<CharacterController2D>(jb_late)
        .unwrap()
        .unwrap();
    assert!(cc_jb_late.is_grounded());
    assert!(
        !cc_jb_late.jump_consumed(),
        "jump buffer must expire after jump_buffer_max_ticks"
    );
}

// =============================================================================
// 4. 3D stair climbing, riser > step_height, low-ceiling headroom, snap-to-ground
// =============================================================================

#[test]
fn character_3d_stair_step_height_headroom_and_snap_to_ground() {
    let mut b = StaticColliderSet3D::builder();
    // Floor at y_top = 0.0
    b.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(25.0, 0.5, 25.0));

    // 1. Valid 3-step staircase at z = 0.0: riser = 0.25 (<= 0.35), tread = 0.6 (>= 0.25).
    b.add_cuboid(Vec3::new(1.3, 0.125, 0.0), Vec3::new(0.3, 0.125, 1.2));
    b.add_cuboid(Vec3::new(1.9, 0.25, 0.0), Vec3::new(0.3, 0.25, 1.2));
    b.add_cuboid(Vec3::new(2.8, 0.375, 0.0), Vec3::new(0.6, 0.375, 1.2));

    // 2. Too-tall riser at z = 5.0: riser = 0.50 (> step_height 0.35).
    b.add_cuboid(Vec3::new(1.5, 0.25, 5.0), Vec3::new(0.5, 0.25, 1.2));

    // 3. Low ceiling blocking headroom at z = -5.0: valid riser 0.25, ceiling bottom at y = 1.10
    //    (character capsule height = 1.0m -> only 0.09m headroom, cannot lift 0.25m).
    b.add_cuboid(Vec3::new(1.5, 0.125, -5.0), Vec3::new(0.5, 0.125, 1.2));
    b.add_cuboid(Vec3::new(1.0, 1.6, -5.0), Vec3::new(2.0, 0.5, 1.2));

    // 4. Descending ramp at z = 10.0 (-22 deg around Z).
    let half_s = -0.190_809f32;
    let half_c = (1.0 - half_s * half_s).sqrt();
    b.add_collider(
        StaticColliderSpec3D::cuboid(Vec3::new(2.0, 1.5, 10.0), Vec3::new(3.0, 0.1, 1.5))
            .with_rotation(Quat::from_xyzw(0.0, 0.0, half_s, half_c)),
    );

    let static_set = b.build_arc().unwrap();
    let mut sim = SimWorld::new(
        SimClock::HZ_60,
        WorldProfileConfig::full_3d().with_gravity([0.0, 0.0, 0.0]),
        FixedMainSchedule::empty(),
        StaticColliders::from(static_set),
        1,
    )
    .unwrap();

    let char_col = Collider::capsule_y(0.2, 0.3); // total height = 1.0, half_h = 0.5

    let make_walker = |sim: &mut SimWorld, pos: Vec3| {
        let mut ctrl = CharacterController3D {
            step_height: 0.35,
            step_min_width: 0.25,
            snap_to_ground_dist: 0.3,
            ..Default::default()
        };
        ctrl.set_desired_translation(Vec3::new(0.1, -0.02, 0.0));
        spawn_kinematic_char_3d(sim, pos, char_col, ctrl)
    };

    let climber = make_walker(&mut sim, Vec3::new(0.2, 0.51, 0.0));
    let tall_blocker = make_walker(&mut sim, Vec3::new(0.2, 0.51, 5.0));
    let ceiling_blocker = make_walker(&mut sim, Vec3::new(0.2, 0.51, -5.0));

    // Snap-to-ground tester on descending ramp: first settle onto ramp, then move purely horizontally.
    let mut snap_ctrl = CharacterController3D {
        snap_to_ground_dist: 0.3,
        ..Default::default()
    };
    snap_ctrl.set_desired_translation(Vec3::new(0.0, -0.6, 0.0));
    let snapper =
        spawn_kinematic_char_3d(&mut sim, Vec3::new(0.0, 2.85, 10.0), char_col, snap_ctrl);

    sim.step().unwrap();
    let snap_start_y = sim
        .world()
        .get::<Transform3D>(snapper)
        .unwrap()
        .unwrap()
        .pos[1];
    assert!(
        sim.world()
            .get::<CharacterController3D>(snapper)
            .unwrap()
            .unwrap()
            .is_grounded(),
        "snapper must start grounded on descending ramp"
    );
    sim.world_mut()
        .get_mut::<CharacterController3D>(snapper)
        .unwrap()
        .unwrap()
        .set_desired_translation(Vec3::new(0.1, 0.0, 0.0));

    for tick in 0..35 {
        sim.step().unwrap();
        if tick < 20 {
            assert!(
                sim.world()
                    .get::<CharacterController3D>(snapper)
                    .unwrap()
                    .unwrap()
                    .is_grounded(),
                "snap_to_ground must keep character grounded descending ramp on tick {tick}"
            );
        }
    }

    // 1. Climber climbed all 3 steps to y_top = 0.75 (center ~1.26).
    let climber_tf = *sim.world().get::<Transform3D>(climber).unwrap().unwrap();
    assert!(
        climber_tf.pos[0] > 2.4 && (climber_tf.pos[1] - 1.26).abs() < 0.05,
        "3D character must climb valid staircase to y~1.26, got {:?}",
        climber_tf.pos
    );

    // 2. Riser > step_height stopped cleanly before x = 1.0 at floor level.
    let tall_tf = *sim
        .world()
        .get::<Transform3D>(tall_blocker)
        .unwrap()
        .unwrap();
    assert!(
        (tall_tf.pos[1] - 0.51).abs() < 0.03 && tall_tf.pos[0] < 0.75,
        "riser > step_height must stop cleanly, got {:?}",
        tall_tf.pos
    );

    // 3. Low ceiling blocked step-up cleanly.
    let ceil_tf = *sim
        .world()
        .get::<Transform3D>(ceiling_blocker)
        .unwrap()
        .unwrap();
    assert!(
        (ceil_tf.pos[1] - 0.51).abs() < 0.03 && ceil_tf.pos[0] < 0.75,
        "low ceiling must block step-up, got {:?}",
        ceil_tf.pos
    );

    // 4. Snapper descended cleanly along the ramp despite desired.y == 0.0.
    let snap_end_tf = *sim.world().get::<Transform3D>(snapper).unwrap().unwrap();
    assert!(
        snap_end_tf.pos[1] < snap_start_y - 0.6,
        "snap_to_ground must glue character down ramp (start_y={snap_start_y}, end={:?})",
        snap_end_tf.pos
    );
}

// =============================================================================
// 5. Kinematic pushes dynamic body (2D & 3D) + sorted CollisionEvent & CharacterCollisionEvent
// =============================================================================

#[test]
fn character_kinematic_pushes_dynamic_body_and_sorted_collision_events() {
    // --- 2D ---
    {
        let mut b = StaticColliderSet2D::builder();
        b.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(30.0, 0.5));
        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::pure_2d(PhysicsPlane::XY),
            FixedMainSchedule::empty(),
            StaticColliders::from(b.build_arc().unwrap()),
            1,
        )
        .unwrap();

        let mut push_ctrl = CharacterController2D::default();
        push_ctrl.set_desired_translation(Vec2::new(0.12, 0.0));
        let _pusher = spawn_kinematic_char_2d(
            &mut sim,
            Vec3::new(0.0, 0.51, 0.0),
            Collider::cuboid_2d(0.5, 0.5),
            push_ctrl,
        );

        let crate_e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                crate_e,
                Transform3D::from_translation(Vec3::new(1.05, 0.51, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(
                crate_e,
                RigidBody::dynamic().with_flags(RigidBodyFlags::LOCK_ROTATIONS),
            )
            .unwrap();
        sim.world_mut()
            .insert(crate_e, Collider::cuboid_2d(0.5, 0.5).with_friction(0.1))
            .unwrap();

        let mut saw_collision_events = 0usize;
        let mut saw_char_events = 0usize;
        for _ in 0..20 {
            sim.step().unwrap();
            let col_evs: Vec<CollisionEvent> = sim
                .world()
                .events::<CollisionEvent>()
                .unwrap()
                .iter_current()
                .copied()
                .collect();
            for ev in &col_evs {
                assert!(
                    ev.entity_a <= ev.entity_b,
                    "2D CollisionEvent must enforce entity_a <= entity_b: {ev:?}"
                );
            }
            for pair in col_evs.windows(2) {
                assert!(
                    pair[0].sort_key() <= pair[1].sort_key(),
                    "2D CollisionEvents must be sorted: {:?}",
                    pair
                );
            }
            saw_collision_events += col_evs.len();

            let char_evs: Vec<CharacterCollisionEvent> = sim
                .world()
                .events::<CharacterCollisionEvent>()
                .unwrap()
                .iter_current()
                .copied()
                .collect();
            let mut sorted = char_evs.clone();
            sort_character_collision_events(&mut sorted);
            assert_eq!(
                char_evs, sorted,
                "2D CharacterCollisionEvents must be sorted"
            );
            saw_char_events += char_evs.len();
        }

        let crate_x = sim
            .world()
            .get::<Transform3D>(crate_e)
            .unwrap()
            .unwrap()
            .pos[0];
        assert!(
            crate_x > 1.7,
            "2D kinematic character must push dynamic crate forward, got x={crate_x}"
        );
        assert!(saw_collision_events > 0, "expected 2D CollisionEvents");
        assert!(saw_char_events > 0, "expected 2D CharacterCollisionEvents");
    }

    // --- 3D ---
    {
        let mut b = StaticColliderSet3D::builder();
        b.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(30.0, 0.5, 30.0));
        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::full_3d(),
            FixedMainSchedule::empty(),
            StaticColliders::from(b.build_arc().unwrap()),
            1,
        )
        .unwrap();

        let mut push_ctrl = CharacterController3D::default();
        push_ctrl.set_desired_translation(Vec3::new(0.12, 0.0, 0.0));
        let _pusher = spawn_kinematic_char_3d(
            &mut sim,
            Vec3::new(0.0, 0.51, 0.0),
            Collider::cuboid(0.5, 0.5, 0.5),
            push_ctrl,
        );

        let crate_e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                crate_e,
                Transform3D::from_translation(Vec3::new(1.05, 0.51, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(
                crate_e,
                RigidBody::dynamic().with_flags(RigidBodyFlags::LOCK_ROTATIONS),
            )
            .unwrap();
        sim.world_mut()
            .insert(crate_e, Collider::cuboid(0.5, 0.5, 0.5).with_friction(0.1))
            .unwrap();

        let mut saw_collision_events = 0usize;
        let mut saw_char_events = 0usize;
        for _ in 0..20 {
            sim.step().unwrap();
            let col_evs: Vec<CollisionEvent> = sim
                .world()
                .events::<CollisionEvent>()
                .unwrap()
                .iter_current()
                .copied()
                .collect();
            for ev in &col_evs {
                assert!(
                    ev.entity_a <= ev.entity_b,
                    "3D CollisionEvent must enforce entity_a <= entity_b: {ev:?}"
                );
            }
            for pair in col_evs.windows(2) {
                assert!(
                    pair[0].sort_key() <= pair[1].sort_key(),
                    "3D CollisionEvents must be sorted: {:?}",
                    pair
                );
            }
            saw_collision_events += col_evs.len();

            let char_evs: Vec<CharacterCollisionEvent> = sim
                .world()
                .events::<CharacterCollisionEvent>()
                .unwrap()
                .iter_current()
                .copied()
                .collect();
            let mut sorted = char_evs.clone();
            sort_character_collision_events(&mut sorted);
            assert_eq!(
                char_evs, sorted,
                "3D CharacterCollisionEvents must be sorted"
            );
            saw_char_events += char_evs.len();
        }

        let crate_x = sim
            .world()
            .get::<Transform3D>(crate_e)
            .unwrap()
            .unwrap()
            .pos[0];
        assert!(
            crate_x > 1.7,
            "3D kinematic character must push dynamic crate forward, got x={crate_x}"
        );
        assert!(saw_collision_events > 0, "expected 3D CollisionEvents");
        assert!(saw_char_events > 0, "expected 3D CharacterCollisionEvents");
    }
}
