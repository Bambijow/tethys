//! AC-4: 9-phase FixedMainSchedule order, SimClock presets, cycle-first Kahn precedence,
//! and cached topological HierarchyCache propagation + pre-physics dirty refresh + errors.

use std::sync::{Arc, Mutex};

use tethys_core::math::{Vec2, Vec3};
use tethys_sim::{
    Collider, FixedMainSchedule, FixedMainScheduleBuilder, FnSystem, GlobalTransform3D,
    HierarchyNode, Parent, PhysicsPlane, RigidBody, SimClock, SimError, SimPhase, SimWorld,
    StaticColliderSet2D, StaticColliders, Transform3D, WorldProfileConfig,
};

// =============================================================================
// 1. 9-phase exact RFC-002 §1 order + SimClock presets & Phase 9 tick increment
// =============================================================================

#[test]
fn fixed_main_9_phases_exact_order_and_clock_presets() {
    let trace: Arc<Mutex<Vec<(&'static str, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let mut sched_b = FixedMainScheduleBuilder::new();

    for phase in SimPhase::ALL {
        let log = Arc::clone(&trace);
        let phase_name = phase.as_str();
        sched_b.add_system(
            phase,
            FnSystem::new(phase_name, move |world| {
                let tick = world.resource::<SimClock>()?.tick();
                log.lock().unwrap().push((phase_name, tick));
                Ok(())
            }),
        );
    }
    let schedule = sched_b.build().unwrap();

    let mut sim = SimWorld::new(
        SimClock::HZ_60,
        WorldProfileConfig::pure_2d(PhysicsPlane::XY),
        schedule,
        StaticColliders::None,
        1,
    )
    .unwrap();

    assert_eq!(sim.tick().unwrap(), 0);
    assert_eq!(sim.step().unwrap(), 1);
    assert_eq!(sim.tick().unwrap(), 1);
    assert_eq!(sim.step().unwrap(), 2);
    assert_eq!(sim.tick().unwrap(), 2);

    let entries = trace.lock().unwrap().clone();
    let expected_phases = [
        "InputIngest",
        "ScriptPrePhysics",
        "AnimationTick",
        "NavigationStep",
        "PhysicsStep",
        "ScriptPostPhysics",
        "UiLayoutResolve",
        "TransformPropagate",
        "SnapshotAndEmit",
    ];

    assert_eq!(entries.len(), 18);
    // Tick 0: all 9 phases observe tick == 0 before Phase 9 advances clock to 1.
    for (idx, &expected_name) in expected_phases.iter().enumerate() {
        assert_eq!(entries[idx], (expected_name, 0));
    }
    // Tick 1: all 9 phases observe tick == 1 before Phase 9 advances clock to 2.
    for (idx, &expected_name) in expected_phases.iter().enumerate() {
        assert_eq!(entries[9 + idx], (expected_name, 1));
    }

    // Verify SimClock presets (HZ_30, HZ_60, HZ_120) and custom rational 1/240.
    let clocks = [
        (SimClock::HZ_30, 1.0f32 / 30.0),
        (SimClock::HZ_60, 1.0f32 / 60.0),
        (SimClock::HZ_120, 1.0f32 / 120.0),
        (SimClock::new(1, 240).unwrap(), 1.0f32 / 240.0),
    ];

    for (clock, expected_dt) in clocks {
        assert!((clock.dt_secs_f32().unwrap() - expected_dt).abs() < 1.0e-7);
        let mut w = SimWorld::new(
            clock,
            WorldProfileConfig::full_3d(),
            FixedMainSchedule::empty(),
            StaticColliders::None,
            1,
        )
        .unwrap();
        assert_eq!(w.clock().unwrap(), clock);
        assert_eq!(w.step_n(5).unwrap(), 5);
        assert_eq!(w.tick().unwrap(), 5);
        assert!((w.clock().unwrap().dt_secs_f32().unwrap() - expected_dt).abs() < 1.0e-7);
    }
}

// =============================================================================
// 2. ScheduleCycle takes precedence over upstream AmbiguousSystemOrder
// =============================================================================

#[test]
fn schedule_cycle_takes_precedence_over_upstream_ambiguity() {
    // Both unordered roots ("root_a", "root_b") AND a downstream cycle ("cyc_1" <-> "cyc_2")
    // in the same phase -> ScheduleCycle MUST win over AmbiguousSystemOrder!
    let mut b_cycle = FixedMainScheduleBuilder::new();
    b_cycle
        .add_system(
            SimPhase::ScriptPrePhysics,
            FnSystem::new("root_a", |_| Ok(())),
        )
        .add_system(
            SimPhase::ScriptPrePhysics,
            FnSystem::new("root_b", |_| Ok(())),
        )
        .add_system_with_deps(
            SimPhase::ScriptPrePhysics,
            FnSystem::new("cyc_1", |_| Ok(())),
            &["root_a", "cyc_2"],
            &[],
        )
        .add_system_after(
            SimPhase::ScriptPrePhysics,
            FnSystem::new("cyc_2", |_| Ok(())),
            "cyc_1",
        );

    let err_cycle = b_cycle.build().unwrap_err();
    assert_eq!(err_cycle.code(), "SIM_SCHEDULE_CYCLE");
    assert_eq!(
        err_cycle,
        SimError::ScheduleCycle {
            phase: "ScriptPrePhysics",
            remaining: vec!["cyc_1".to_owned(), "cyc_2".to_owned()],
        }
    );

    // Acyclic phase with two unordered systems returns AmbiguousSystemOrder.
    let mut b_ambig = FixedMainScheduleBuilder::new();
    b_ambig
        .add_system(SimPhase::NavigationStep, FnSystem::new("sys_b", |_| Ok(())))
        .add_system(SimPhase::NavigationStep, FnSystem::new("sys_a", |_| Ok(())));

    let err_ambig = b_ambig.build().unwrap_err();
    assert_eq!(err_ambig.code(), "SIM_AMBIGUOUS_SYSTEM_ORDER");
    assert_eq!(
        err_ambig,
        SimError::AmbiguousSystemOrder {
            phase: "NavigationStep",
            systems: vec!["sys_a".to_owned(), "sys_b".to_owned()],
        }
    );
}

// =============================================================================
// 3. HierarchyCache topological order, steady-state cache hit, pre-physics refresh, errors
// =============================================================================

#[test]
fn hierarchy_cached_topological_order_pre_physics_refresh_and_error_cases() {
    // A. Multi-level hierarchy (root -> mid -> leaf spawned out of order) + steady-state cache hit
    //    + parent mutated in ScriptPrePhysics (Phase 2) immediately visible to PhysicsStep (Phase 5).
    let mut floor_b = StaticColliderSet2D::builder();
    floor_b.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(20.0, 0.5));
    let floor = floor_b.build_arc().unwrap();

    let mut sched_b = FixedMainScheduleBuilder::new();
    // Phase 2 (ScriptPrePhysics): move named "root" parent on tick 1 by +0.6 along X so its
    // kinematic collider child sweeps into and pushes a dynamic ball during Phase 5 of tick 1!
    sched_b.add_system(
        SimPhase::ScriptPrePhysics,
        FnSystem::new("move_root_parent", |world| {
            let tick = world.resource::<SimClock>()?.tick();
            if tick >= 1 {
                if let Some(root) = world.entity_by_name("root") {
                    if let Some(tf) = world.get_mut::<Transform3D>(root)? {
                        tf.pos[0] += 0.35;
                    }
                }
            }
            Ok(())
        }),
    );

    let mut sim = SimWorld::new(
        SimClock::HZ_60,
        WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, -9.81, 0.0]),
        sched_b.build().unwrap(),
        StaticColliders::from(floor),
        1,
    )
    .unwrap();

    // Spawn out of order: leaf -> mid -> root so EntityId order opposes topological depth order.
    let leaf = sim.world_mut().spawn();
    let mid = sim.world_mut().spawn();
    let root = sim.world_mut().spawn_named("root").unwrap();

    sim.world_mut()
        .insert(
            root,
            Transform3D::from_translation(Vec3::new(0.0, 0.5, 0.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert(mid, Transform3D::from_translation(Vec3::new(1.0, 0.0, 0.0)))
        .unwrap();
    sim.world_mut()
        .insert(
            leaf,
            Transform3D::from_translation(Vec3::new(0.5, 0.0, 0.0)),
        )
        .unwrap();

    sim.world_mut().insert(mid, Parent::new(root)).unwrap();
    sim.world_mut().insert(leaf, Parent::new(mid)).unwrap();

    // Attach a kinematic collider to `leaf` (world x = 0.0 + 1.0 + 0.5 = 1.5) and place a
    // dynamic ball right in front of it at x = 2.15 so Phase 2 root motion pushes it in Phase 5!
    sim.world_mut()
        .insert(leaf, RigidBody::kinematic_position())
        .unwrap();
    sim.world_mut()
        .insert(leaf, Collider::cuboid_2d(0.4, 0.4))
        .unwrap();

    let ball = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            ball,
            Transform3D::from_translation(Vec3::new(2.15, 0.45, 0.0)),
        )
        .unwrap();
    sim.world_mut().insert(ball, RigidBody::dynamic()).unwrap();
    sim.world_mut().insert(ball, Collider::ball(0.4)).unwrap();

    // Tick 0: initial build of HierarchyCache.
    sim.step().unwrap();
    assert_eq!(sim.hierarchy().rebuild_count(), 1);
    assert_eq!(
        sim.hierarchy().order(),
        &[
            HierarchyNode {
                entity: root,
                parent: None,
                depth: 0,
            },
            HierarchyNode {
                entity: ball,
                parent: None,
                depth: 0,
            },
            HierarchyNode {
                entity: mid,
                parent: Some(root),
                depth: 1,
            },
            HierarchyNode {
                entity: leaf,
                parent: Some(mid),
                depth: 2,
            },
        ]
    );
    let leaf_world_0 = sim
        .world()
        .get::<GlobalTransform3D>(leaf)
        .unwrap()
        .unwrap()
        .translation();
    assert_eq!(leaf_world_0, Vec3::new(1.5, 0.5, 0.0));

    // Ticks 1..=3: root moves in Phase 2 (ScriptPrePhysics); pre-physics dirty refresh updates
    // leaf's GlobalTransform3D BEFORE Phase 5 (PhysicsStep) so the kinematic leaf pushes `ball`!
    // Hierarchy topology did NOT change, so rebuild_count stays 1 (steady-state cache hit!).
    sim.step_n(3).unwrap();
    assert_eq!(
        sim.hierarchy().rebuild_count(),
        1,
        "steady-state ticks without topology change must hit HierarchyCache"
    );
    let leaf_world_3 = sim
        .world()
        .get::<GlobalTransform3D>(leaf)
        .unwrap()
        .unwrap()
        .translation();
    assert!((leaf_world_3.x - 2.55).abs() < 1.0e-4);

    let ball_x = sim.world().get::<Transform3D>(ball).unwrap().unwrap().pos[0];
    assert!(
        ball_x > 2.4,
        "parent mutation in Phase 2 must be visible to PhysicsStep in Phase 5, ball_x={ball_x}"
    );

    // B. Despawned parent detaches child cleanly.
    sim.world_mut().despawn(root).unwrap();
    sim.step().unwrap();
    assert_eq!(sim.hierarchy().rebuild_count(), 2);
    let mid_node = sim
        .hierarchy()
        .order()
        .iter()
        .find(|n| n.entity == mid)
        .copied()
        .unwrap();
    assert_eq!(mid_node.parent, None);
    assert_eq!(mid_node.depth, 0);
    let mid_global = sim
        .world()
        .get::<GlobalTransform3D>(mid)
        .unwrap()
        .unwrap()
        .translation();
    assert_eq!(mid_global, Vec3::new(1.0, 0.0, 0.0));

    // C. Parent cycle returns SimError::HierarchyCycle.
    let mut sim_cycle = SimWorld::new(
        SimClock::HZ_60,
        WorldProfileConfig::full_3d(),
        FixedMainSchedule::empty(),
        StaticColliders::None,
        1,
    )
    .unwrap();
    let a = sim_cycle.world_mut().spawn();
    let b = sim_cycle.world_mut().spawn();
    sim_cycle
        .world_mut()
        .insert(a, Transform3D::IDENTITY)
        .unwrap();
    sim_cycle
        .world_mut()
        .insert(b, Transform3D::IDENTITY)
        .unwrap();
    sim_cycle.world_mut().insert(a, Parent::new(b)).unwrap();
    sim_cycle.world_mut().insert(b, Parent::new(a)).unwrap();

    let err_cycle = sim_cycle.step().unwrap_err();
    assert_eq!(err_cycle.code(), "SIM_HIERARCHY_CYCLE");
    assert_eq!(err_cycle, SimError::HierarchyCycle { entity: a });

    // D. Parent on dynamic RigidBody returns SimError::ParentedDynamicRigidBody.
    let mut sim_dyn = SimWorld::new(
        SimClock::HZ_60,
        WorldProfileConfig::full_3d(),
        FixedMainSchedule::empty(),
        StaticColliders::None,
        1,
    )
    .unwrap();
    let parent = sim_dyn.world_mut().spawn();
    let dyn_child = sim_dyn.world_mut().spawn();
    sim_dyn
        .world_mut()
        .insert(parent, Transform3D::IDENTITY)
        .unwrap();
    sim_dyn
        .world_mut()
        .insert(dyn_child, Transform3D::IDENTITY)
        .unwrap();
    sim_dyn
        .world_mut()
        .insert(dyn_child, RigidBody::dynamic())
        .unwrap();
    sim_dyn
        .world_mut()
        .insert(dyn_child, Collider::ball(0.5))
        .unwrap();
    sim_dyn
        .world_mut()
        .insert(dyn_child, Parent::new(parent))
        .unwrap();

    let err_dyn = sim_dyn.step().unwrap_err();
    assert_eq!(err_dyn.code(), "SIM_PARENTED_DYNAMIC_RIGID_BODY");
    assert_eq!(
        err_dyn,
        SimError::ParentedDynamicRigidBody {
            entity: dyn_child,
            parent,
        }
    );
}
