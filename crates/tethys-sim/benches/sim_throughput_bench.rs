//! AC-1: Criterion throughput benchmark suite for `tethys-sim` on 1 CPU core.
//!
//! Targets:
//! - `sim_1000_entities_physics_2d`: 1,000 live ECS entities + `rapier2d` physics (`>= 5,000 ticks/s`, `<= 200 µs/tick`)
//! - `sim_1000_entities_physics_3d`: 1,000 live ECS entities + `rapier3d` physics (`>= 5,000 ticks/s`, `<= 200 µs/tick`)
//! - `sim_checkpoint_capture_restore_2d`: rollback checkpoint capture + restore cost on 1,000-entity 2D scene

use criterion::{Criterion, Throughput, black_box, criterion_group, criterion_main};
use tethys_core::math::{Vec2, Vec3};
use tethys_sim::{
    CharacterController2D, CharacterController3D, Collider, FixedMainSchedule, PhysicsPlane,
    RigidBody, RigidBodyFlags, SimClock, SimWorld, StaticColliderSet2D, StaticColliderSet3D,
    StaticColliders, Transform3D, WorldProfileConfig,
};

const ENTITY_COUNT: usize = 1_000;

fn build_bench_world_2d() -> SimWorld {
    let mut static_b = StaticColliderSet2D::builder();
    // Floor for settled props (x in [-450..450]) and a separate elevated arena for active bodies
    // and character controllers so multi-second Criterion loops never wake sleeping prop islands.
    static_b.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(500.0, 0.5));
    static_b.add_cuboid(Vec2::new(0.0, 20.0), Vec2::new(120.0, 0.5));
    static_b.add_cuboid(Vec2::new(-120.0, 25.0), Vec2::new(0.5, 6.0));
    static_b.add_cuboid(Vec2::new(120.0, 25.0), Vec2::new(0.5, 6.0));
    let static_set = static_b.build_arc().unwrap();

    let mut sim = SimWorld::with_seed(
        0xBE2D_1000,
        SimClock::HZ_60,
        WorldProfileConfig::pure_2d(PhysicsPlane::XY),
        FixedMainSchedule::empty(),
        StaticColliders::from(static_set),
        2,
    )
    .unwrap();

    // 1,000 live ECS entities with Transform3D + physics:
    // - 4 kinematic CharacterController2D actors on the elevated deck
    // - 16 kinematic platforms
    // - 40 active dynamic bodies in separated bays on the elevated deck
    // - 940 sleeping dynamic props settled on the main floor
    for i in 0..ENTITY_COUNT {
        let e = sim.world_mut().spawn();

        if i < 4 {
            let mut ctrl = CharacterController2D::default();
            ctrl.set_desired_translation(Vec2::new(0.0, -0.02));
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(-100.0 + (i as f32) * 4.0, 21.01, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(e, RigidBody::kinematic_position())
                .unwrap();
            sim.world_mut()
                .insert(e, Collider::cuboid_2d(0.35, 0.5))
                .unwrap();
            sim.world_mut().insert(e, ctrl).unwrap();
        } else if i < 20 {
            let k = (i - 4) as f32;
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(-80.0 + k * 5.0, 24.0, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(e, RigidBody::kinematic_position())
                .unwrap();
            sim.world_mut()
                .insert(e, Collider::cuboid_2d(0.4, 0.2))
                .unwrap();
        } else if i < 60 {
            let k = (i - 20) as f32;
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(
                        -60.0 + k * 3.0,
                        21.2 + ((i % 4) as f32) * 0.25,
                        0.0,
                    )),
                )
                .unwrap();
            sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
            sim.world_mut()
                .insert(e, Collider::ball(0.3).with_restitution(0.95))
                .unwrap();
        } else {
            let k = (i - 60) as f32;
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(-440.0 + k * 0.9, 0.4, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(
                    e,
                    RigidBody::dynamic().with_flags(RigidBodyFlags::START_ASLEEP),
                )
                .unwrap();
            sim.world_mut()
                .insert(e, Collider::cuboid_2d(0.35, 0.4))
                .unwrap();
        }
    }

    // Warm up so initial sync, hierarchy cache, and Rapier islands are established.
    sim.step_n(30).unwrap();
    sim
}

fn build_bench_world_3d() -> SimWorld {
    let mut static_b = StaticColliderSet3D::builder();
    static_b.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(200.0, 0.5, 200.0));
    static_b.add_cuboid(Vec3::new(0.0, 20.0, 0.0), Vec3::new(80.0, 0.5, 80.0));
    let static_set = static_b.build_arc().unwrap();

    let mut sim = SimWorld::with_seed(
        0xBE3D_1000,
        SimClock::HZ_60,
        WorldProfileConfig::full_3d(),
        FixedMainSchedule::empty(),
        StaticColliders::from(static_set),
        2,
    )
    .unwrap();

    for i in 0..ENTITY_COUNT {
        let e = sim.world_mut().spawn();

        if i < 4 {
            let mut ctrl = CharacterController3D::default();
            ctrl.set_desired_translation(Vec3::new(0.0, -0.02, 0.0));
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(-60.0 + (i as f32) * 4.0, 21.01, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(e, RigidBody::kinematic_position())
                .unwrap();
            sim.world_mut()
                .insert(e, Collider::capsule_y(0.2, 0.3))
                .unwrap();
            sim.world_mut().insert(e, ctrl).unwrap();
        } else if i < 20 {
            let k = (i - 4) as f32;
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(-40.0 + k * 5.0, 24.0, 10.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(e, RigidBody::kinematic_position())
                .unwrap();
            sim.world_mut()
                .insert(e, Collider::cuboid(0.4, 0.2, 0.4))
                .unwrap();
        } else if i < 60 {
            let k = i - 20;
            let gx = ((k % 10) as f32 - 5.0) * 4.0;
            let gz = ((k / 10) as f32 - 2.0) * 4.0;
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(
                        gx,
                        21.2 + ((i % 4) as f32) * 0.25,
                        gz,
                    )),
                )
                .unwrap();
            sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
            sim.world_mut()
                .insert(e, Collider::ball(0.3).with_restitution(0.95))
                .unwrap();
        } else {
            let k = i - 60;
            let gx = ((k % 32) as f32 - 16.0) * 3.0;
            let gz = ((k / 32) as f32 - 15.0) * 3.0;
            sim.world_mut()
                .insert(e, Transform3D::from_translation(Vec3::new(gx, 0.4, gz)))
                .unwrap();
            sim.world_mut()
                .insert(
                    e,
                    RigidBody::dynamic().with_flags(RigidBodyFlags::START_ASLEEP),
                )
                .unwrap();
            sim.world_mut()
                .insert(e, Collider::cuboid(0.35, 0.4, 0.35))
                .unwrap();
        }
    }

    sim.step_n(30).unwrap();
    sim
}

fn bench_sim_throughput(c: &mut Criterion) {
    {
        let mut group = c.benchmark_group("sim_throughput");
        group.throughput(Throughput::Elements(1));

        let mut sim_2d = build_bench_world_2d();
        group.bench_function("sim_1000_entities_physics_2d", |b| {
            b.iter(|| black_box(sim_2d.step().unwrap()));
        });

        let mut sim_3d = build_bench_world_3d();
        group.bench_function("sim_1000_entities_physics_3d", |b| {
            b.iter(|| black_box(sim_3d.step().unwrap()));
        });

        let mut sim_cp = build_bench_world_2d();
        // Pre-warm checkpoint slot 0 so we measure steady-state in-place capture + restore.
        let _ = sim_cp.capture_checkpoint(0).unwrap();
        group.bench_function("sim_checkpoint_capture_restore_2d", |b| {
            b.iter(|| {
                let captured = sim_cp.capture_checkpoint(0).unwrap();
                let restored = sim_cp.restore_checkpoint(0).unwrap();
                black_box((captured, restored))
            });
        });

        group.finish();
    }
}

criterion_group!(benches, bench_sim_throughput);
criterion_main!(benches);
