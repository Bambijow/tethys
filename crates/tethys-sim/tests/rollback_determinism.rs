//! AC-2: Rollback determinism, generation-safe arena recycling, rayon parallel isolation,
//! and static collider exclusion from ECS deltas.

use std::sync::Arc;

use rapier2d::dynamics::RevoluteJointBuilder as RevoluteJointBuilder2D;
use rapier3d::dynamics::SphericalJointBuilder as SphericalJointBuilder3D;
use rayon::prelude::*;
use tethys_core::StateHash;
use tethys_core::math::{Quat, Vec2, Vec3};
use tethys_ecs::{EntityId, WorldDelta};
use tethys_sim::{
    CharacterController2D, CharacterController3D, Collider, FixedMainSchedule, PhysicsPlane,
    RigidBody, RigidBodyFlags, SimClock, SimWorld, StaticColliderSet2D, StaticColliderSet3D,
    StaticColliders, Transform3D, WorldProfileConfig, decompose_quat_2d,
};

const TOTAL_TICKS: u64 = 1_000;
const ROLLBACK_COUNT: usize = 50;
const TICKS_PER_BLOCK: u64 = TOTAL_TICKS / ROLLBACK_COUNT as u64; // 20 ticks/block

fn quat_normalize_algebraic(q: Quat) -> Quat {
    let inv = 1.0 / (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).sqrt();
    Quat::from_xyzw(q.x * inv, q.y * inv, q.z * inv, q.w * inv)
}

fn quat_mul_algebraic(a: Quat, b: Quat) -> Quat {
    Quat::from_xyzw(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )
}

// =============================================================================
// 1. 2D XY: 1,000 ticks + 50 rollbacks bit-exact
// =============================================================================

struct Scene2DXY {
    sim: SimWorld,
    player: EntityId,
    sacrificial: EntityId,
}

fn build_scene_2d_xy(static_set: Arc<StaticColliderSet2D>, checkpoint_slots: usize) -> Scene2DXY {
    let mut sim = SimWorld::with_seed(
        0x2D_0001,
        SimClock::HZ_60,
        WorldProfileConfig::pure_2d(PhysicsPlane::XY),
        FixedMainSchedule::empty(),
        StaticColliders::from(static_set),
        checkpoint_slots,
    )
    .unwrap();

    // Stacked colliding dynamic boxes (exercises NarrowPhase warm-starting impulses).
    for i in 0..4 {
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                e,
                Transform3D::from_translation(Vec3::new(
                    -3.0 + (i as f32) * 0.04,
                    0.55 + (i as f32) * 1.05,
                    0.0,
                )),
            )
            .unwrap();
        sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
        sim.world_mut()
            .insert(e, Collider::cuboid_2d(0.45, 0.45).with_friction(0.6))
            .unwrap();
    }

    // Dynamic crate in the player's path so the character controller pushes it.
    let push_crate = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            push_crate,
            Transform3D::from_translation(Vec3::new(3.0, 0.55, 0.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(
            push_crate,
            RigidBody::dynamic().with_flags(RigidBodyFlags::LOCK_ROTATIONS),
        )
        .unwrap();
    sim.world_mut()
        .insert(
            push_crate,
            Collider::cuboid_2d(0.45, 0.45).with_friction(0.2),
        )
        .unwrap();

    // Sacrificial dynamic body for arena generation churn tests.
    let sacrificial = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            sacrificial,
            Transform3D::from_translation(Vec3::new(5.5, 2.5, 0.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(sacrificial, RigidBody::dynamic())
        .unwrap();
    sim.world_mut()
        .insert(sacrificial, Collider::ball(0.35))
        .unwrap();

    // Pendulum with 2D impulse joint (fixed anchor + dynamic bob).
    let anchor = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            anchor,
            Transform3D::from_translation(Vec3::new(-6.0, 5.5, 0.0)),
        )
        .unwrap();
    sim.world_mut().insert(anchor, RigidBody::fixed()).unwrap();

    let bob = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            bob,
            Transform3D::from_translation(Vec3::new(-4.5, 5.5, 0.0)),
        )
        .unwrap();
    sim.world_mut().insert(bob, RigidBody::dynamic()).unwrap();
    sim.world_mut().insert(bob, Collider::ball(0.4)).unwrap();

    // Kinematic CharacterController2D entity.
    let player = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            player,
            Transform3D::from_translation(Vec3::new(0.5, 0.51, 0.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(player, RigidBody::kinematic_position())
        .unwrap();
    sim.world_mut()
        .insert(player, Collider::cuboid_2d(0.4, 0.5))
        .unwrap();
    sim.world_mut()
        .insert(player, CharacterController2D::default())
        .unwrap();

    // Register bodies in Rapier once, then attach the 2D revolute impulse joint.
    sim.step().unwrap();
    let joint = RevoluteJointBuilder2D::new()
        .local_anchor1(rapier2d::na::Point2::new(0.0, 0.0))
        .local_anchor2(rapier2d::na::Point2::new(-1.5, 0.0));
    assert!(sim.add_impulse_joint_2d(anchor, bob, joint, true).is_some());

    Scene2DXY {
        sim,
        player,
        sacrificial,
    }
}

fn build_static_2d_xy() -> Arc<StaticColliderSet2D> {
    let mut b = StaticColliderSet2D::builder();
    // Solid floor (y_top = 0.0)
    b.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(14.0, 0.5));
    // Left and right boundary walls
    b.add_cuboid(Vec2::new(-10.5, 4.0), Vec2::new(0.5, 5.0));
    b.add_cuboid(Vec2::new(10.5, 4.0), Vec2::new(0.5, 5.0));
    // One-way platform above the runway (y_top = 2.2)
    b.add_one_way_cuboid(Vec2::new(1.5, 2.1), Vec2::new(3.0, 0.1));
    b.build_arc().unwrap()
}

fn apply_canonical_input_2d_xy(sim: &mut SimWorld, player: EntityId, tick: u64) {
    let phase = tick % 120;
    let dx = if phase < 50 {
        0.08
    } else if phase < 70 {
        0.0
    } else {
        -0.08
    };
    let dy = if (20..36).contains(&phase) {
        0.16
    } else {
        -0.08
    };
    let drop_one_way = (90..100).contains(&phase);
    let jump_req = phase == 19 || phase == 20;

    let cc = sim
        .world_mut()
        .get_mut::<CharacterController2D>(player)
        .unwrap()
        .unwrap();
    cc.set_desired_translation(Vec2::new(dx, dy));
    cc.set_drop_through_one_way(drop_one_way);
    if jump_req {
        cc.request_jump();
    }
}

#[test]
fn rollback_1000_ticks_50_restores_bit_exact_2d_xy() {
    let static_set = build_static_2d_xy();
    let mut world_a = build_scene_2d_xy(Arc::clone(&static_set), 1);
    let mut world_b = build_scene_2d_xy(Arc::clone(&static_set), 4);

    // Run World A continuously for 1,000 ticks, recording block boundary hashes.
    let mut block_start_hashes = Vec::with_capacity(ROLLBACK_COUNT);
    let mut block_end_hashes = Vec::with_capacity(ROLLBACK_COUNT);

    for block in 0..ROLLBACK_COUNT {
        block_start_hashes.push(world_a.sim.state_hash());
        let base_tick = (block as u64) * TICKS_PER_BLOCK;
        for step_offset in 0..TICKS_PER_BLOCK {
            apply_canonical_input_2d_xy(&mut world_a.sim, world_a.player, base_tick + step_offset);
            world_a.sim.step().unwrap();
        }
        block_end_hashes.push(world_a.sim.state_hash());
    }
    let final_hash_a = world_a.sim.state_hash();

    // Run World B for 1,000 ticks interleaved with 50 rollbacks/restores + divergent spawns/despawns.
    for block in 0..ROLLBACK_COUNT {
        let slot = block % 4;
        let cp_tick = world_b.sim.capture_checkpoint(slot).unwrap();
        assert_eq!(world_b.sim.state_hash(), block_start_hashes[block]);

        // Speculative branch: despawn sacrificial body (if alive), spawn transient colliding bodies,
        // apply divergent character inputs, and step 6 speculative ticks.
        if world_b.sim.world().is_alive(world_b.sacrificial) {
            world_b
                .sim
                .world_mut()
                .despawn(world_b.sacrificial)
                .unwrap();
        }
        let mut spawned = Vec::new();
        for k in 0..3 {
            let e = world_b.sim.world_mut().spawn();
            world_b
                .sim
                .world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(-1.0 + k as f32 * 0.9, 3.2, 0.0)),
                )
                .unwrap();
            world_b
                .sim
                .world_mut()
                .insert(
                    e,
                    RigidBody::dynamic().with_linear_velocity(Vec3::new(2.0 - k as f32, -1.0, 0.0)),
                )
                .unwrap();
            world_b
                .sim
                .world_mut()
                .insert(e, Collider::ball(0.3))
                .unwrap();
            spawned.push(e);
        }
        for spec_step in 0..6 {
            let cc = world_b
                .sim
                .world_mut()
                .get_mut::<CharacterController2D>(world_b.player)
                .unwrap()
                .unwrap();
            cc.set_desired_translation(Vec2::new(-0.22, 0.05));
            world_b.sim.step().unwrap();
            if spec_step == 2 {
                world_b.sim.world_mut().despawn(spawned[0]).unwrap();
            }
        }
        assert_ne!(
            world_b.sim.state_hash(),
            block_start_hashes[block],
            "speculative branch must diverge on block {block}"
        );

        // Rollback restore to checkpoint!
        let restored_tick = world_b.sim.restore_checkpoint(slot).unwrap();
        assert_eq!(restored_tick, cp_tick);
        assert_eq!(
            world_b.sim.state_hash(),
            block_start_hashes[block],
            "state_hash must match bit-exact immediately after restore on block {block}"
        );

        // Replay the 20 canonical ticks for this block.
        let base_tick = (block as u64) * TICKS_PER_BLOCK;
        for step_offset in 0..TICKS_PER_BLOCK {
            apply_canonical_input_2d_xy(&mut world_b.sim, world_b.player, base_tick + step_offset);
            world_b.sim.step().unwrap();
        }
        assert_eq!(
            world_b.sim.state_hash(),
            block_end_hashes[block],
            "state_hash must match bit-exact after rollback rejoin on block {block}"
        );
    }

    assert_eq!(world_b.sim.state_hash(), final_hash_a);
    // 1 initial joint-setup tick + 1,000 simulation ticks = 1,001.
    assert_eq!(world_a.sim.tick().unwrap(), TOTAL_TICKS + 1);
    assert_eq!(world_b.sim.tick().unwrap(), TOTAL_TICKS + 1);
}

// =============================================================================
// 2. 2D XZ (Hd2D): 1,000 ticks + 50 rollbacks preserving visual Y and tilt
// =============================================================================

struct Scene2DXZ {
    sim: SimWorld,
    player: EntityId,
    tilted_body: EntityId,
    initial_tilt: Quat,
}

fn build_static_2d_xz() -> Arc<StaticColliderSet2D> {
    let mut b = StaticColliderSet2D::builder();
    // Perimeter walls in the XZ plane (2D coords = (x, z))
    b.add_cuboid(Vec2::new(0.0, -8.5), Vec2::new(10.0, 0.5));
    b.add_cuboid(Vec2::new(0.0, 8.5), Vec2::new(10.0, 0.5));
    b.add_cuboid(Vec2::new(-8.5, 0.0), Vec2::new(0.5, 10.0));
    b.add_cuboid(Vec2::new(8.5, 0.0), Vec2::new(0.5, 10.0));
    b.add_cuboid(Vec2::new(2.0, 2.0), Vec2::new(1.0, 1.0));
    b.build_arc().unwrap()
}

fn build_scene_2d_xz(static_set: Arc<StaticColliderSet2D>, checkpoint_slots: usize) -> Scene2DXZ {
    let mut sim = SimWorld::with_seed(
        0x2D_0002,
        SimClock::HZ_60,
        WorldProfileConfig::hd_2d(PhysicsPlane::XZ).with_gravity([0.0, 0.0, -6.0]),
        FixedMainSchedule::empty(),
        StaticColliders::from(static_set),
        checkpoint_slots,
    )
    .unwrap();

    let tilt = quat_normalize_algebraic(Quat::from_xyzw(0.20, 0.0, -0.18, 0.963_0));
    let twist = quat_normalize_algebraic(Quat::from_xyzw(0.0, 0.382_683_43, 0.0, 0.923_879_5));
    let initial_rot = quat_normalize_algebraic(quat_mul_algebraic(twist, tilt));
    let (_, initial_tilt) = decompose_quat_2d(initial_rot, PhysicsPlane::XZ).unwrap();

    // Dynamic body with non-zero visual Y = 3.75 and out-of-plane tilt.
    let tilted_body = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            tilted_body,
            Transform3D::from_pos_rot_scale(
                Vec3::new(-1.5, 3.75, 4.0),
                initial_rot,
                Vec3::new(1.25, 1.5, 1.25),
            ),
        )
        .unwrap();
    sim.world_mut()
        .insert(
            tilted_body,
            RigidBody::dynamic()
                .with_linear_velocity(Vec3::new(1.5, 0.0, -0.5))
                .with_angular_velocity(Vec3::new(0.0, 1.8, 0.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(tilted_body, Collider::cuboid(0.5, 0.5, 0.5))
        .unwrap();

    // Second dynamic body to collide against tilted_body.
    let collider_body = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            collider_body,
            Transform3D::from_translation(Vec3::new(-1.4, 2.25, -4.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(collider_body, RigidBody::dynamic())
        .unwrap();
    sim.world_mut()
        .insert(collider_body, Collider::cuboid(0.5, 0.5, 0.5))
        .unwrap();

    // Top-down XZ character with visual Y = 1.5.
    let player = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            player,
            Transform3D::from_translation(Vec3::new(0.0, 1.5, 0.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(player, RigidBody::kinematic_position())
        .unwrap();
    sim.world_mut()
        .insert(player, Collider::ball(0.45))
        .unwrap();
    sim.world_mut()
        .insert(player, CharacterController2D::default())
        .unwrap();

    Scene2DXZ {
        sim,
        player,
        tilted_body,
        initial_tilt,
    }
}

fn apply_canonical_input_2d_xz(sim: &mut SimWorld, player: EntityId, tick: u64) {
    let phase = (tick / 25) % 4;
    let delta = match phase {
        0 => Vec2::new(0.12, 0.04),
        1 => Vec2::new(0.04, -0.12),
        2 => Vec2::new(-0.12, -0.04),
        _ => Vec2::new(-0.04, 0.12),
    };
    sim.world_mut()
        .get_mut::<CharacterController2D>(player)
        .unwrap()
        .unwrap()
        .set_desired_translation(delta);
}

#[test]
fn rollback_1000_ticks_50_restores_bit_exact_2d_xz() {
    let static_set = build_static_2d_xz();
    let mut world_a = build_scene_2d_xz(Arc::clone(&static_set), 1);
    let mut world_b = build_scene_2d_xz(Arc::clone(&static_set), 4);

    let mut block_start_hashes = Vec::with_capacity(ROLLBACK_COUNT);
    let mut block_end_hashes = Vec::with_capacity(ROLLBACK_COUNT);

    for block in 0..ROLLBACK_COUNT {
        block_start_hashes.push(world_a.sim.state_hash());
        let base_tick = (block as u64) * TICKS_PER_BLOCK;
        for step_offset in 0..TICKS_PER_BLOCK {
            apply_canonical_input_2d_xz(&mut world_a.sim, world_a.player, base_tick + step_offset);
            world_a.sim.step().unwrap();
        }
        block_end_hashes.push(world_a.sim.state_hash());
    }
    let final_hash_a = world_a.sim.state_hash();

    for block in 0..ROLLBACK_COUNT {
        let slot = block % 4;
        world_b.sim.capture_checkpoint(slot).unwrap();
        assert_eq!(world_b.sim.state_hash(), block_start_hashes[block]);

        // Speculative divergence with spawn + despawn + divergent XZ motion.
        let temp = world_b.sim.world_mut().spawn();
        world_b
            .sim
            .world_mut()
            .insert(
                temp,
                Transform3D::from_translation(Vec3::new(-1.5, 9.0, 2.0)),
            )
            .unwrap();
        world_b
            .sim
            .world_mut()
            .insert(temp, RigidBody::dynamic())
            .unwrap();
        world_b
            .sim
            .world_mut()
            .insert(temp, Collider::ball(0.4))
            .unwrap();
        for spec_step in 0..5 {
            world_b
                .sim
                .world_mut()
                .get_mut::<CharacterController2D>(world_b.player)
                .unwrap()
                .unwrap()
                .set_desired_translation(Vec2::new(0.2, 0.2));
            world_b.sim.step().unwrap();
            if spec_step == 2 {
                world_b.sim.world_mut().despawn(temp).unwrap();
            }
        }

        // Restore and verify bit-exact state_hash + preserved visual Y and out-of-plane tilt!
        world_b.sim.restore_checkpoint(slot).unwrap();
        assert_eq!(world_b.sim.state_hash(), block_start_hashes[block]);

        let tf_tilted = *world_b
            .sim
            .world()
            .get::<Transform3D>(world_b.tilted_body)
            .unwrap()
            .unwrap();
        assert_eq!(
            tf_tilted.pos[1], 3.75,
            "XZ visual Y elevation must be preserved across rollback on block {block}"
        );
        let (_, post_tilt) = decompose_quat_2d(tf_tilted.rotation(), PhysicsPlane::XZ).unwrap();
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!(
                (world_b.initial_tilt * axis - post_tilt * axis).length() < 1.0e-5,
                "XZ out-of-plane tilt drifted on block {block}"
            );
        }

        let tf_player = *world_b
            .sim
            .world()
            .get::<Transform3D>(world_b.player)
            .unwrap()
            .unwrap();
        assert_eq!(
            tf_player.pos[1], 1.5,
            "XZ player visual Y elevation must be preserved on block {block}"
        );

        let base_tick = (block as u64) * TICKS_PER_BLOCK;
        for step_offset in 0..TICKS_PER_BLOCK {
            apply_canonical_input_2d_xz(&mut world_b.sim, world_b.player, base_tick + step_offset);
            world_b.sim.step().unwrap();
        }
        assert_eq!(
            world_b.sim.state_hash(),
            block_end_hashes[block],
            "XZ state_hash must match bit-exact after rollback rejoin on block {block}"
        );
    }

    assert_eq!(world_b.sim.state_hash(), final_hash_a);
    assert_eq!(world_a.sim.tick().unwrap(), TOTAL_TICKS);
    assert_eq!(world_b.sim.tick().unwrap(), TOTAL_TICKS);
}

// =============================================================================
// 3. 3D Full3D: 1,000 ticks + 50 rollbacks with stairs, stack, joint, character, churn
// =============================================================================

struct Scene3D {
    sim: SimWorld,
    player: EntityId,
    recycled_body: EntityId,
}

fn build_static_3d() -> Arc<StaticColliderSet3D> {
    let mut b = StaticColliderSet3D::builder();
    // Floor at y_top = 0.0
    b.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(15.0, 0.5, 15.0));
    // Boundary walls
    b.add_cuboid(Vec3::new(-10.5, 4.0, 0.0), Vec3::new(0.5, 5.0, 15.0));
    b.add_cuboid(Vec3::new(10.5, 4.0, 0.0), Vec3::new(0.5, 5.0, 15.0));
    // 3-step staircase along +X at z = 0
    b.add_cuboid(Vec3::new(2.3, 0.125, 0.0), Vec3::new(0.3, 0.125, 1.5));
    b.add_cuboid(Vec3::new(2.9, 0.25, 0.0), Vec3::new(0.3, 0.25, 1.5));
    b.add_cuboid(Vec3::new(3.8, 0.375, 0.0), Vec3::new(0.6, 0.375, 1.5));
    b.build_arc().unwrap()
}

fn build_scene_3d(static_set: Arc<StaticColliderSet3D>, checkpoint_slots: usize) -> Scene3D {
    let mut sim = SimWorld::with_seed(
        0x3D_0003,
        SimClock::HZ_60,
        WorldProfileConfig::full_3d(),
        FixedMainSchedule::empty(),
        StaticColliders::from(static_set),
        checkpoint_slots,
    )
    .unwrap();

    // Stacked 3D dynamic boxes (exercises 3D NarrowPhase warm-starting impulses).
    for i in 0..3 {
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                e,
                Transform3D::from_translation(Vec3::new(
                    -3.0 + i as f32 * 0.03,
                    0.55 + i as f32 * 1.05,
                    2.0,
                )),
            )
            .unwrap();
        sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
        sim.world_mut()
            .insert(e, Collider::cuboid(0.45, 0.45, 0.45).with_friction(0.6))
            .unwrap();
    }

    // Initial sacrificial body that will be despawned/recycled so recycled_body starts at gen > 0.
    let initial_temp = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            initial_temp,
            Transform3D::from_translation(Vec3::new(5.0, 2.0, -3.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(initial_temp, RigidBody::dynamic())
        .unwrap();
    sim.world_mut()
        .insert(initial_temp, Collider::ball(0.4))
        .unwrap();

    // 3D pendulum with SphericalJointBuilder.
    let anchor = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            anchor,
            Transform3D::from_translation(Vec3::new(-5.0, 5.0, -2.0)),
        )
        .unwrap();
    sim.world_mut().insert(anchor, RigidBody::fixed()).unwrap();

    let bob = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            bob,
            Transform3D::from_translation(Vec3::new(-3.5, 5.0, -1.5)),
        )
        .unwrap();
    sim.world_mut().insert(bob, RigidBody::dynamic()).unwrap();
    sim.world_mut().insert(bob, Collider::ball(0.4)).unwrap();

    // 3D kinematic character controller.
    let player = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            player,
            Transform3D::from_translation(Vec3::new(0.5, 0.51, 0.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(player, RigidBody::kinematic_position())
        .unwrap();
    sim.world_mut()
        .insert(player, Collider::capsule_y(0.2, 0.3))
        .unwrap();
    sim.world_mut()
        .insert(player, CharacterController3D::default())
        .unwrap();

    // Step 1 tick so bodies exist in Rapier, then attach 3D spherical joint & churn arena slot.
    sim.step().unwrap();
    let joint = SphericalJointBuilder3D::new()
        .local_anchor1(rapier3d::na::Point3::new(0.0, 0.0, 0.0))
        .local_anchor2(rapier3d::na::Point3::new(-1.5, 0.0, -0.5));
    assert!(sim.add_impulse_joint_3d(anchor, bob, joint, true).is_some());

    sim.world_mut().despawn(initial_temp).unwrap();
    let recycled_body = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            recycled_body,
            Transform3D::from_translation(Vec3::new(4.0, 2.5, -2.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(
            recycled_body,
            RigidBody::dynamic().with_linear_velocity(Vec3::new(-1.5, 0.0, 0.8)),
        )
        .unwrap();
    sim.world_mut()
        .insert(recycled_body, Collider::capsule_y(0.25, 0.25))
        .unwrap();

    // Step 1 more tick so recycled_body is registered with generation > 0.
    sim.step().unwrap();

    Scene3D {
        sim,
        player,
        recycled_body,
    }
}

fn apply_canonical_input_3d(sim: &mut SimWorld, player: EntityId, tick: u64) {
    let phase = tick % 100;
    let dx = if phase < 45 {
        0.09
    } else if phase < 55 {
        0.0
    } else {
        -0.09
    };
    let dz = if (phase / 25) % 2 == 0 { 0.02 } else { -0.02 };
    sim.world_mut()
        .get_mut::<CharacterController3D>(player)
        .unwrap()
        .unwrap()
        .set_desired_translation(Vec3::new(dx, -0.04, dz));
}

#[test]
fn rollback_1000_ticks_50_restores_bit_exact_3d() {
    let static_set = build_static_3d();
    let mut world_a = build_scene_3d(Arc::clone(&static_set), 1);
    let mut world_b = build_scene_3d(Arc::clone(&static_set), 4);

    let mut block_start_hashes = Vec::with_capacity(ROLLBACK_COUNT);
    let mut block_end_hashes = Vec::with_capacity(ROLLBACK_COUNT);

    for block in 0..ROLLBACK_COUNT {
        block_start_hashes.push(world_a.sim.state_hash());
        let base_tick = (block as u64) * TICKS_PER_BLOCK;
        for step_offset in 0..TICKS_PER_BLOCK {
            apply_canonical_input_3d(&mut world_a.sim, world_a.player, base_tick + step_offset);
            world_a.sim.step().unwrap();
        }
        block_end_hashes.push(world_a.sim.state_hash());
    }
    let final_hash_a = world_a.sim.state_hash();

    for block in 0..ROLLBACK_COUNT {
        let slot = block % 4;
        let pre_handle = world_b
            .sim
            .backend_3d()
            .unwrap()
            .collider_handle_of(world_b.recycled_body)
            .unwrap();
        assert!(
            pre_handle.into_raw_parts().1 > 0,
            "recycled_body must maintain non-zero Arena generation"
        );

        let cp_tick = world_b.sim.capture_checkpoint(slot).unwrap();
        assert_eq!(world_b.sim.state_hash(), block_start_hashes[block]);

        // Interleaved dynamic entity despawn + spawns + divergent inputs before rollback restore.
        world_b
            .sim
            .world_mut()
            .despawn(world_b.recycled_body)
            .unwrap();
        let mut extras = Vec::new();
        for k in 0..3 {
            let e = world_b.sim.world_mut().spawn();
            world_b
                .sim
                .world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(-2.8 + k as f32 * 0.4, 3.5, 2.0)),
                )
                .unwrap();
            world_b
                .sim
                .world_mut()
                .insert(e, RigidBody::dynamic())
                .unwrap();
            world_b
                .sim
                .world_mut()
                .insert(e, Collider::ball(0.35))
                .unwrap();
            extras.push(e);
        }
        for spec_step in 0..5 {
            world_b
                .sim
                .world_mut()
                .get_mut::<CharacterController3D>(world_b.player)
                .unwrap()
                .unwrap()
                .set_desired_translation(Vec3::new(-0.15, -0.05, 0.1));
            world_b.sim.step().unwrap();
            if spec_step == 2 {
                world_b.sim.world_mut().despawn(extras[1]).unwrap();
            }
        }
        assert_ne!(world_b.sim.state_hash(), block_start_hashes[block]);

        // Restore checkpoint and verify exact ColliderHandle generation + bit-exact state_hash!
        let restored_tick = world_b.sim.restore_checkpoint(slot).unwrap();
        assert_eq!(restored_tick, cp_tick);
        let restored_handle = world_b
            .sim
            .backend_3d()
            .unwrap()
            .collider_handle_of(world_b.recycled_body)
            .unwrap();
        assert_eq!(
            restored_handle.into_raw_parts(),
            pre_handle.into_raw_parts(),
            "3D ColliderHandle (index, generation) must be preserved across rollback on block {block}"
        );
        assert_eq!(world_b.sim.state_hash(), block_start_hashes[block]);

        let base_tick = (block as u64) * TICKS_PER_BLOCK;
        for step_offset in 0..TICKS_PER_BLOCK {
            apply_canonical_input_3d(&mut world_b.sim, world_b.player, base_tick + step_offset);
            world_b.sim.step().unwrap();
        }
        assert_eq!(
            world_b.sim.state_hash(),
            block_end_hashes[block],
            "3D state_hash must match bit-exact after rollback rejoin on block {block}"
        );
    }

    assert_eq!(world_b.sim.state_hash(), final_hash_a);
    // 2 setup ticks + 1,000 simulation ticks = 1,002.
    assert_eq!(world_a.sim.tick().unwrap(), TOTAL_TICKS + 2);
    assert_eq!(world_b.sim.tick().unwrap(), TOTAL_TICKS + 2);
}

// =============================================================================
// 4. 32 parallel isolated SimWorlds on rayon (2D and 3D)
// =============================================================================

#[test]
fn parallel_32_sim_worlds_rayon_determinism() {
    let static_2d = build_static_2d_xy();
    let hashes_2d: Vec<StateHash> = (0..32usize)
        .into_par_iter()
        .map(|worker_idx| {
            let mut scene = build_scene_2d_xy(Arc::clone(&static_2d), 2);
            for block in 0..10u64 {
                if block % 2 == (worker_idx as u64 % 2) {
                    scene.sim.capture_checkpoint(0).unwrap();
                    scene.sim.step_n(4).unwrap();
                    scene.sim.restore_checkpoint(0).unwrap();
                }
                for step_offset in 0..20u64 {
                    apply_canonical_input_2d_xy(
                        &mut scene.sim,
                        scene.player,
                        block * 20 + step_offset,
                    );
                    scene.sim.step().unwrap();
                }
            }
            scene.sim.state_hash()
        })
        .collect();

    for (idx, hash) in hashes_2d.iter().enumerate().skip(1) {
        assert_eq!(
            *hash, hashes_2d[0],
            "2D rayon worker {idx} diverged from worker 0"
        );
    }

    let static_3d = build_static_3d();
    let hashes_3d: Vec<StateHash> = (0..32usize)
        .into_par_iter()
        .map(|worker_idx| {
            let mut scene = build_scene_3d(Arc::clone(&static_3d), 2);
            for block in 0..10u64 {
                if block % 2 == (worker_idx as u64 % 2) {
                    scene.sim.capture_checkpoint(0).unwrap();
                    scene.sim.step_n(4).unwrap();
                    scene.sim.restore_checkpoint(0).unwrap();
                }
                for step_offset in 0..20u64 {
                    apply_canonical_input_3d(
                        &mut scene.sim,
                        scene.player,
                        block * 20 + step_offset,
                    );
                    scene.sim.step().unwrap();
                }
            }
            scene.sim.state_hash()
        })
        .collect();

    for (idx, hash) in hashes_3d.iter().enumerate().skip(1) {
        assert_eq!(
            *hash, hashes_3d[0],
            "3D rayon worker {idx} diverged from worker 0"
        );
    }
}

// =============================================================================
// 5. StaticColliderSet excluded from ECS WorldDelta + shared Arc pointer
// =============================================================================

#[test]
fn static_collider_set_excluded_from_ecs_deltas_and_shared_arc() {
    let mut b_large = StaticColliderSet2D::builder();
    // Place 500 static colliders far away from the origin so dynamic body behavior is identical
    // while the static collider set holds 500 frozen-prefix entries.
    for i in 0..500 {
        b_large.add_cuboid(
            Vec2::new(1000.0 + i as f32 * 2.0, -50.0),
            Vec2::new(0.5, 0.5),
        );
    }
    let shared_500 = b_large.build_arc().unwrap();
    assert_eq!(shared_500.len(), 500);

    let mut world_empty = SimWorld::with_seed(
        42,
        SimClock::HZ_60,
        WorldProfileConfig::pure_2d(PhysicsPlane::XY),
        FixedMainSchedule::empty(),
        StaticColliders::from(StaticColliderSet2D::empty_arc()),
        1,
    )
    .unwrap();

    let mut world_a = SimWorld::with_seed(
        42,
        SimClock::HZ_60,
        WorldProfileConfig::pure_2d(PhysicsPlane::XY),
        FixedMainSchedule::empty(),
        StaticColliders::from(Arc::clone(&shared_500)),
        1,
    )
    .unwrap();

    let world_b = SimWorld::with_seed(
        42,
        SimClock::HZ_60,
        WorldProfileConfig::pure_2d(PhysicsPlane::XY),
        FixedMainSchedule::empty(),
        StaticColliders::from(Arc::clone(&shared_500)),
        1,
    )
    .unwrap();

    // Verify exact Arc pointer sharing without duplicating static geometry.
    assert!(Arc::ptr_eq(
        world_a.backend_2d().unwrap().static_set(),
        world_b.backend_2d().unwrap().static_set(),
    ));
    assert!(Arc::ptr_eq(
        world_a.backend_2d().unwrap().static_set(),
        &shared_500,
    ));
    assert_eq!(Arc::strong_count(&shared_500), 3);

    // Spawn 1 identical dynamic entity in world_empty and world_a.
    for sim in [&mut world_empty, &mut world_a] {
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(e, Transform3D::from_translation(Vec3::new(0.0, 5.0, 0.0)))
            .unwrap();
        sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
        sim.world_mut()
            .insert(e, Collider::cuboid_2d(0.5, 0.5))
            .unwrap();
    }

    assert_eq!(world_empty.world().entity_count(), 1);
    assert_eq!(world_a.world().entity_count(), 1);

    // Step 1 tick to warm up, clear dirty bits, then step 1 more tick and compare ECS WorldDelta!
    world_empty.step().unwrap();
    world_a.step().unwrap();
    world_empty.world_mut().clear_all_dirty_bits();
    world_a.world_mut().clear_all_dirty_bits();

    world_empty.step().unwrap();
    world_a.step().unwrap();

    let mut delta_empty = WorldDelta::with_capacity(4096);
    let mut delta_500 = WorldDelta::with_capacity(4096);
    let bytes_empty = world_empty
        .world_mut()
        .capture_delta_into(2, &mut delta_empty)
        .unwrap();
    let bytes_500 = world_a
        .world_mut()
        .capture_delta_into(2, &mut delta_500)
        .unwrap();

    assert!(
        bytes_empty > 0,
        "active dynamic entity must emit non-empty ECS delta"
    );
    assert_eq!(
        bytes_500, bytes_empty,
        "500 static colliders must add 0 bytes to per-tick ECS WorldDelta"
    );
    assert_eq!(delta_500.as_bytes(), delta_empty.as_bytes());
}
