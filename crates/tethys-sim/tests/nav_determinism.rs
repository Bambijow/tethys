//! Comprehensive deterministic integration tests for `tethys-sim` navigation:
//! 1. `NavAgent` POD layout (40 B, align 4) and 14-component `register_sim_defaults`.
//! 2. 2D Labyrinth (`PhysicsPlane::XY` & `PhysicsPlane::XZ`), `agent_radius` inflation,
//!    corner-cutting prevention, and supercover DDA smoothing.
//! 3. 3D Obstacle Arena + Ramp + `TriMesh` terrain, steep slope & narrow gap rejection,
//!    and Simple Stupid Funnel Algorithm (SSFA) string-pulling.
//! 4. Strict tie-breaking determinism across repeated runs and shuffled collider input orders.
//! 5. Bounded `max_expanded_nodes` cap on sealed unreachable pockets.
//! 6. Target-dirty invalidation, deterministic wave-spawn staggered repath, and dead-entity GC
//!    parity against a clean world's `state_hash()`.
//! 7. 100-tick rollback bit-identity with periodic `capture_checkpoint` / `restore_checkpoint`.

use core::mem::{align_of, size_of};
use std::collections::BTreeSet;
use std::sync::Arc;

use rapier3d::geometry::SharedShape as SharedShape3D;
use rapier3d::na::Point3;
use tethys_core::math::{Quat, Vec2, Vec3};
use tethys_ecs::{ComponentId, SimComponent, World};
use tethys_sim::{
    FixedMainScheduleBuilder, FnSystem, NavAgent, NavAgentFlags, NavGrid2D, NavGrid2DConfig,
    NavMesh3D, NavMesh3DConfig, NavQueryConfig, NavWorld, PhysicsPlane, SimClock, SimPhase,
    SimWorld, StaticColliderSet2D, StaticColliderSet3D, StaticColliderSpec2D, StaticColliderSpec3D,
    StaticColliders, Transform3D, WorldProfileConfig, register_sim_defaults,
};

fn segment_intersects_aabb_2d(
    a: [f32; 2],
    b: [f32; 2],
    min: [f32; 2],
    max: [f32; 2],
    samples: usize,
) -> bool {
    for i in 0..=samples {
        let t = i as f32 / samples as f32;
        let x = a[0] + t * (b[0] - a[0]);
        let y = a[1] + t * (b[1] - a[1]);
        if x > min[0] && x < max[0] && y > min[1] && y < max[1] {
            return true;
        }
    }
    false
}

#[test]
fn nav_agent_pod_layout_and_register_sim_defaults_14_components() {
    assert_eq!(size_of::<NavAgent>(), 40);
    assert_eq!(align_of::<NavAgent>(), 4);
    assert_eq!(core::mem::offset_of!(NavAgent, target), 0);
    assert_eq!(core::mem::offset_of!(NavAgent, desired_velocity), 12);
    assert_eq!(core::mem::offset_of!(NavAgent, max_speed), 24);
    assert_eq!(core::mem::offset_of!(NavAgent, arrival_radius), 28);
    assert_eq!(core::mem::offset_of!(NavAgent, repath_interval_ticks), 32);
    assert_eq!(core::mem::offset_of!(NavAgent, ticks_until_repath), 34);
    assert_eq!(core::mem::offset_of!(NavAgent, flags), 36);
    assert_eq!(NavAgent::COMPONENT_ID, ComponentId(13));
    assert_eq!(NavAgent::NAME, "NavAgent");

    let mut agent = NavAgent::default();
    assert_eq!(agent.target, [0.0; 3]);
    assert_eq!(agent.desired_velocity, [0.0; 3]);
    assert_eq!(agent.max_speed, 4.0);
    assert_eq!(agent.arrival_radius, 0.35);
    assert_eq!(agent.repath_interval_ticks, 15);
    assert_eq!(agent.ticks_until_repath, 0);
    assert_eq!(agent.flags, NavAgentFlags::ACTIVE);
    assert!(agent.validate().is_ok());

    // Canonicalization removes -0.0 and bytemuck round-trip is exact.
    agent.set_target([-0.0, 2.0, -0.0]);
    agent.desired_velocity = [-0.0, -0.0, -0.0];
    agent.canonicalize();
    assert_eq!(agent.target[0].to_bits(), 0);
    assert_eq!(agent.target[2].to_bits(), 0);
    assert_eq!(agent.desired_velocity[0].to_bits(), 0);
    let bytes = bytemuck::bytes_of(&agent);
    assert_eq!(bytes.len(), 40);
    let roundtrip: NavAgent = *bytemuck::from_bytes(bytes);
    assert_eq!(roundtrip, agent);

    // register_sim_defaults must register exactly 14 native components.
    let mut world = World::new();
    register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
    world.seal().unwrap();
    assert_eq!(world.component_registry().len(), 14);
}

#[test]
fn nav_grid_2d_labyrinth_xy_and_xz_prevents_corner_cutting_and_respects_radius() {
    // Build a multi-wall serpentine labyrinth in [0..12] x [0..10]:
    // - Outer border walls
    // - Wall 1 at x = 4.0, y in [0.0..7.5] (gap at top y in [7.5..10.0])
    // - Wall 2 at x = 8.0, y in [2.5..10.0] (gap at bottom y in [0.0..2.5])
    // - Diagonal corner-cut trap: two pillars touching diagonally around (2.0, 2.0)
    let mut builder = StaticColliderSet2D::builder();
    let walls: &[(Vec2, Vec2)] = &[
        // Outer walls
        (Vec2::new(6.0, -0.25), Vec2::new(6.5, 0.25)),
        (Vec2::new(6.0, 10.25), Vec2::new(6.5, 0.25)),
        (Vec2::new(-0.25, 5.0), Vec2::new(0.25, 5.5)),
        (Vec2::new(12.25, 5.0), Vec2::new(0.25, 5.5)),
        // Interior serpentine barriers
        (Vec2::new(4.0, 3.75), Vec2::new(0.25, 3.75)),
        (Vec2::new(8.0, 6.25), Vec2::new(0.25, 3.75)),
    ];
    for &(pos, half) in walls {
        builder.add_cuboid(pos, half);
    }
    // Add a sensor inside the corridor — must be ignored when ignore_sensors = true.
    builder.add_collider(
        StaticColliderSpec2D::cuboid(Vec2::new(6.0, 5.0), Vec2::new(1.0, 1.0)).with_sensor(true),
    );
    let colliders = builder.build().unwrap();

    // 1. Test PhysicsPlane::XY.
    let cfg_xy = NavGrid2DConfig {
        cell_size: 0.5,
        agent_radius: 0.35,
        plane: PhysicsPlane::XY,
        bounds_min: Some([0.0, 0.0]),
        bounds_max: Some([12.0, 10.0]),
        allow_diagonal: true,
        ..NavGrid2DConfig::default()
    };
    let grid_xy = NavGrid2D::from_static_colliders(&colliders, cfg_xy).unwrap();
    assert!(!grid_xy.debug_edges().is_empty());

    // Sensor area is walkable; inflated wall region is NOT walkable.
    assert!(grid_xy.is_walkable([6.0, 5.0, 3.0]));
    assert!(!grid_xy.is_walkable([4.0, 4.0, 0.0]));
    // Agent radius inflation blocks cell center at x=3.75 (0.25m from wall center 4.0, wall half=0.25 -> edge at 3.75, distance=0 <= 0.35).
    assert!(!grid_xy.is_walkable([3.75, 4.0, 0.0]));

    let start_xy = [1.5, 1.5, 7.25];
    let goal_xy = [10.5, 8.5, 7.25];
    let unsmoothed = grid_xy.find_path_with_config(
        start_xy,
        goal_xy,
        NavQueryConfig {
            smooth_path: false,
            ..NavQueryConfig::default()
        },
    );
    let smoothed = grid_xy.find_path_with_config(start_xy, goal_xy, NavQueryConfig::default());
    assert!(!smoothed.cap_reached && !smoothed.partial);
    assert!(
        smoothed.waypoints.len() >= 4,
        "must route around both walls"
    );
    assert!(
        smoothed.waypoints.len() <= unsmoothed.waypoints.len(),
        "supercover LoS smoothing should reduce or preserve waypoint count"
    );
    assert_eq!(smoothed.waypoints.first().copied(), Some(start_xy));
    assert_eq!(smoothed.waypoints.last().copied(), Some(goal_xy));
    // Visual Z depth must be preserved on every waypoint.
    for wp in &smoothed.waypoints {
        assert_eq!(wp[2], 7.25);
    }
    // Verify no segment penetrates the two interior walls (with clearance).
    let wall1_min = [3.75, 0.0];
    let wall1_max = [4.25, 7.5];
    let wall2_min = [7.75, 2.5];
    let wall2_max = [8.25, 10.0];
    for seg in smoothed.waypoints.windows(2) {
        let a = [seg[0][0], seg[0][1]];
        let b = [seg[1][0], seg[1][1]];
        assert!(
            !segment_intersects_aabb_2d(a, b, wall1_min, wall1_max, 64),
            "XY path penetrated wall 1: {seg:?}"
        );
        assert!(
            !segment_intersects_aabb_2d(a, b, wall2_min, wall2_max, 64),
            "XY path penetrated wall 2: {seg:?}"
        );
    }

    // 2. Test PhysicsPlane::XZ (same 2D colliders projected onto X, Z with Y elevation preserved).
    let cfg_xz = NavGrid2DConfig {
        plane: PhysicsPlane::XZ,
        ..cfg_xy
    };
    let grid_xz = NavGrid2D::from_static_colliders(&colliders, cfg_xz).unwrap();
    let start_xz = [1.5, 4.5, 1.5];
    let goal_xz = [10.5, 4.5, 8.5];
    let res_xz = grid_xz.find_path_with_config(start_xz, goal_xz, NavQueryConfig::default());
    assert!(!res_xz.waypoints.is_empty());
    assert_eq!(res_xz.waypoints.len(), smoothed.waypoints.len());
    for (wp_xy, wp_xz) in smoothed.waypoints.iter().zip(res_xz.waypoints.iter()) {
        assert_eq!(wp_xz[0], wp_xy[0]);
        assert_eq!(wp_xz[1], 4.5, "XZ off-plane Y must be preserved");
        assert_eq!(wp_xz[2], wp_xy[1]);
    }

    // 3. Dedicated diagonal corner-cutting prevention test:
    // Two solid blocks meeting diagonally at (2.0, 2.0):
    // block A occupies [1.0, 2.0] x [2.0, 3.0], block B occupies [2.0, 3.0] x [1.0, 2.0].
    // Walking from (1.5, 1.5) to (2.5, 2.5) MUST NOT squeeze diagonally through (2.0, 2.0)!
    let mut corner_b = StaticColliderSet2D::builder();
    // Create a complete diagonal barrier splitting bottom-left from top-right.
    for i in 0..6 {
        let x = 0.5 + i as f32;
        let y = 5.5 - i as f32;
        corner_b.add_cuboid(Vec2::new(x, y), Vec2::new(0.45, 0.45));
    }
    let corner_set = corner_b.build().unwrap();
    let corner_grid = NavGrid2D::from_static_colliders(
        &corner_set,
        NavGrid2DConfig {
            cell_size: 1.0,
            agent_radius: 0.0,
            plane: PhysicsPlane::XY,
            bounds_min: Some([0.0, 0.0]),
            bounds_max: Some([6.0, 6.0]),
            allow_diagonal: true,
            ..NavGrid2DConfig::default()
        },
    )
    .unwrap();
    let blocked_res = corner_grid.find_path_with_config(
        [0.5, 0.5, 0.0],
        [5.5, 5.5, 0.0],
        NavQueryConfig::default(),
    );
    assert!(
        blocked_res.waypoints.is_empty(),
        "diagonal wall of touching corners must NOT be passable via corner cutting! got {:?}",
        blocked_res.waypoints
    );
}

#[test]
fn nav_mesh_3d_obstacle_arena_ramp_trimesh_and_narrow_gap_rejection() {
    let mut builder = StaticColliderSet3D::builder();

    // Lower floor (cuboid): x in [-6, 6], z in [-6, 6], top at y = 0.0.
    builder.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(6.0, 0.5, 6.0));

    // Upper platform (cuboid): x in [10, 16], z in [-6, 6], top at y = 2.0.
    builder.add_cuboid(Vec3::new(13.0, 1.5, 0.0), Vec3::new(3.0, 0.5, 6.0));

    // Walkable ramp as a TriMesh connecting lower floor (x = 5.5, y = 0.0) to upper platform (x = 10.5, y = 2.0),
    // slope = atan(2.0 / 5.0) = 21.8° (cos = 0.928 >= 0.707, clearly walkable!), width z in [-2.5, 2.5].
    let ramp_verts = vec![
        Point3::new(5.5, 0.0, -2.5),
        Point3::new(5.5, 0.0, 2.5),
        Point3::new(10.5, 2.0, 2.5),
        Point3::new(10.5, 2.0, -2.5),
    ];
    let ramp_indices = vec![[0, 1, 2], [0, 2, 3]];
    let ramp_shape = SharedShape3D::trimesh(ramp_verts, ramp_indices).unwrap();
    builder.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, ramp_shape));

    // Steep unwalkable ramp (~63° slope, cos ~ 0.447 < 0.707) at z in [3.0, 5.5] — MUST NOT be walkable!
    let steep_verts = vec![
        Point3::new(6.0, 0.0, 3.0),
        Point3::new(6.0, 0.0, 5.5),
        Point3::new(7.0, 2.0, 5.5),
        Point3::new(7.0, 2.0, 3.0),
    ];
    let steep_shape = SharedShape3D::trimesh(steep_verts, vec![[0, 1, 2], [0, 2, 3]]).unwrap();
    builder.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, steep_shape));

    // Central pillar on lower floor blocking direct straight line from (-4, 0, 0) to (4, 0, 0).
    builder.add_cuboid(Vec3::new(0.0, 1.5, 0.0), Vec3::new(1.0, 1.5, 1.5));

    // Narrow gap test at x = -2.0: two walls extending across z = [-6, 6] EXCEPT a narrow 0.5m gap
    // (smaller than 2 * agent_radius = 0.70m!) at z in [-0.25, +0.25] on a separate upper alcove?
    // Even cleaner: place two pillars at (12.5, 3.5, -0.75) and (12.5, 3.5, +0.75) with half_z = 0.5
    // -> inner gap is z in [-0.25, +0.25] (width = 0.5m < 2 * 0.35 = 0.7m), so (12.5, 2.0, 0.0) must be blocked!
    builder.add_cuboid(Vec3::new(12.5, 3.5, -0.75), Vec3::new(0.5, 1.5, 0.5));
    builder.add_cuboid(Vec3::new(12.5, 3.5, 0.75), Vec3::new(0.5, 1.5, 0.5));

    // Low ceiling overhang at (-4.0, 0.9, -4.0) (height 0.9m < agent_height 1.8m) -> must exclude floor beneath!
    builder.add_cuboid(Vec3::new(-4.0, 1.0, -4.0), Vec3::new(1.0, 0.1, 1.0));

    let static_set = builder.build().unwrap();
    let cfg = NavMesh3DConfig {
        cell_size: 0.5,
        agent_radius: 0.35,
        agent_height: 1.8,
        max_step_height: 0.5,
        ..NavMesh3DConfig::default()
    };
    let mesh = NavMesh3D::from_static_colliders(&static_set, cfg).unwrap();

    assert!(mesh.poly_count() > 0);
    assert!(!mesh.debug_edges().is_empty());

    // Steep slope midpoint must NOT be walkable.
    assert!(
        !mesh.is_walkable([6.5, 1.0, 4.25]),
        "steep 63° ramp must not be walkable"
    );
    // Narrow 0.5m gap between pillars (< 2 * 0.35m) must NOT be walkable.
    assert!(
        !mesh.is_walkable([12.5, 2.0, 0.0]),
        "narrow gap < 2 * agent_radius must be eroded"
    );
    // Low ceiling area (< agent_height) must NOT be walkable.
    assert!(
        !mesh.is_walkable([-4.0, 0.0, -4.0]),
        "area beneath low ceiling must fail headroom filter"
    );
    // Central pillar interior must NOT be walkable.
    assert!(!mesh.is_walkable([0.0, 0.0, 0.0]));

    // Path from lower floor (-4, 0, 0) around central pillar, up the TriMesh ramp, onto upper platform (14.5, 2, 0).
    let start = [-4.0, 0.0, 0.0];
    let goal = [14.5, 2.0, 0.0];
    let res = mesh.find_path_with_config(start, goal, NavQueryConfig::default());
    assert!(!res.cap_reached && !res.partial);
    assert!(
        res.waypoints.len() >= 3,
        "expected funnel path around pillar and up ramp, got {:?}",
        res.waypoints
    );
    assert!((res.waypoints.first().unwrap()[0] - start[0]).abs() < 1e-3);
    assert!((res.waypoints.first().unwrap()[1] - 0.0).abs() < 0.05);
    assert!((res.waypoints.last().unwrap()[0] - goal[0]).abs() < 1e-3);
    assert!((res.waypoints.last().unwrap()[1] - 2.0).abs() < 0.05);

    // Verify path avoids central pillar [-1.0, 1.0] x [-1.5, 1.5].
    for seg in res.waypoints.windows(2) {
        let a = [seg[0][0], seg[0][2]];
        let b = [seg[1][0], seg[1][2]];
        assert!(
            !segment_intersects_aabb_2d(a, b, [-1.0, -1.5], [1.0, 1.5], 64),
            "3D SSFA path clipped central pillar: {seg:?}"
        );
    }

    // Verify path ascends monotonically along the ramp toward y = 2.0.
    let max_y = res
        .waypoints
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(max_y >= 1.9, "path must climb ramp to y = 2.0, got {max_y}");
}

#[test]
fn strict_tie_breaking_determinism_across_repeated_runs_and_shuffled_colliders() {
    // 1. Symmetric 2D arena with multiple symmetric equal-cost paths around central pillars.
    let specs_2d = [
        StaticColliderSpec2D::cuboid(Vec2::new(5.0, 5.0), Vec2::new(0.75, 0.75)),
        StaticColliderSpec2D::cuboid(Vec2::new(5.0, 2.5), Vec2::new(0.5, 0.5)),
        StaticColliderSpec2D::cuboid(Vec2::new(5.0, 7.5), Vec2::new(0.5, 0.5)),
        StaticColliderSpec2D::cuboid(Vec2::new(2.5, 5.0), Vec2::new(0.5, 0.5)),
        StaticColliderSpec2D::cuboid(Vec2::new(7.5, 5.0), Vec2::new(0.5, 0.5)),
    ];

    let build_grid = |order: &[usize]| {
        let mut b = StaticColliderSet2D::builder();
        for &idx in order {
            b.add_collider(specs_2d[idx].clone());
        }
        let set = b.build().unwrap();
        NavGrid2D::from_static_colliders(
            &set,
            NavGrid2DConfig {
                cell_size: 0.5,
                agent_radius: 0.25,
                plane: PhysicsPlane::XY,
                bounds_min: Some([0.0, 0.0]),
                bounds_max: Some([10.0, 10.0]),
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap()
    };

    let g_fwd = build_grid(&[0, 1, 2, 3, 4]);
    let g_rev = build_grid(&[4, 3, 2, 1, 0]);
    let g_shuf = build_grid(&[2, 0, 4, 1, 3]);

    assert_eq!(g_fwd.topology_hash(), g_rev.topology_hash());
    assert_eq!(g_fwd.topology_hash(), g_shuf.topology_hash());

    let mut trace_a = Vec::new();
    let mut trace_b = Vec::new();
    let mut trace_c = Vec::new();
    let res_a = g_fwd.find_path_with_trace(
        [1.0, 5.0, 0.0],
        [9.0, 5.0, 0.0],
        NavQueryConfig::default(),
        &mut trace_a,
    );
    let res_b = g_rev.find_path_with_trace(
        [1.0, 5.0, 0.0],
        [9.0, 5.0, 0.0],
        NavQueryConfig::default(),
        &mut trace_b,
    );
    let res_c = g_shuf.find_path_with_trace(
        [1.0, 5.0, 0.0],
        [9.0, 5.0, 0.0],
        NavQueryConfig::default(),
        &mut trace_c,
    );

    assert!(!res_a.waypoints.is_empty());
    assert!(!trace_a.is_empty());
    assert_eq!(res_a, res_b);
    assert_eq!(res_a, res_c);
    assert_eq!(trace_a, trace_b);
    assert_eq!(trace_a, trace_c);

    // 2. Symmetric 3D arena with shuffled collider insertion orders.
    let specs_3d = [
        StaticColliderSpec3D::cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(8.0, 0.5, 8.0)),
        StaticColliderSpec3D::cuboid(Vec3::new(0.0, 1.5, 0.0), Vec3::new(1.0, 1.5, 1.0)),
        StaticColliderSpec3D::cuboid(Vec3::new(-3.0, 1.5, 3.0), Vec3::new(0.6, 1.5, 0.6)),
        StaticColliderSpec3D::cuboid(Vec3::new(-3.0, 1.5, -3.0), Vec3::new(0.6, 1.5, 0.6)),
        StaticColliderSpec3D::cuboid(Vec3::new(3.0, 1.5, 3.0), Vec3::new(0.6, 1.5, 0.6)),
        StaticColliderSpec3D::cuboid(Vec3::new(3.0, 1.5, -3.0), Vec3::new(0.6, 1.5, 0.6)),
    ];

    let build_mesh = |order: &[usize]| {
        let mut b = StaticColliderSet3D::builder();
        for &idx in order {
            b.add_collider(specs_3d[idx].clone());
        }
        let set = b.build().unwrap();
        NavMesh3D::from_static_colliders(&set, NavMesh3DConfig::default()).unwrap()
    };

    let m_fwd = build_mesh(&[0, 1, 2, 3, 4, 5]);
    let m_rev = build_mesh(&[5, 4, 3, 2, 1, 0]);
    let m_shuf = build_mesh(&[3, 0, 5, 2, 1, 4]);

    assert_eq!(m_fwd.topology_hash(), m_rev.topology_hash());
    assert_eq!(m_fwd.topology_hash(), m_shuf.topology_hash());

    let mut m_trace_a = Vec::new();
    let mut m_trace_b = Vec::new();
    let mut m_trace_c = Vec::new();
    let m_res_a = m_fwd.find_path_with_trace(
        [-6.0, 0.0, 0.0],
        [6.0, 0.0, 0.0],
        NavQueryConfig::default(),
        &mut m_trace_a,
    );
    let m_res_b = m_rev.find_path_with_trace(
        [-6.0, 0.0, 0.0],
        [6.0, 0.0, 0.0],
        NavQueryConfig::default(),
        &mut m_trace_b,
    );
    let m_res_c = m_shuf.find_path_with_trace(
        [-6.0, 0.0, 0.0],
        [6.0, 0.0, 0.0],
        NavQueryConfig::default(),
        &mut m_trace_c,
    );

    assert!(!m_res_a.waypoints.is_empty());
    assert_eq!(m_res_a, m_res_b);
    assert_eq!(m_res_a, m_res_c);
    assert_eq!(m_trace_a, m_trace_b);
    assert_eq!(m_trace_a, m_trace_c);
}

#[test]
fn bounded_max_expanded_nodes_cap_terminates_cleanly_on_sealed_pocket() {
    // Large 100x100 open grid (10,000 cells) with a sealed unreachable pocket around [80..90] x [80..90].
    let mut b = StaticColliderSet2D::builder();
    b.add_cuboid(Vec2::new(85.0, 79.5), Vec2::new(6.0, 0.5))
        .add_cuboid(Vec2::new(85.0, 90.5), Vec2::new(6.0, 0.5))
        .add_cuboid(Vec2::new(79.5, 85.0), Vec2::new(0.5, 6.0))
        .add_cuboid(Vec2::new(90.5, 85.0), Vec2::new(0.5, 6.0));
    let colliders = b.build().unwrap();

    let grid = Arc::new(
        NavGrid2D::from_static_colliders(
            &colliders,
            NavGrid2DConfig {
                cell_size: 1.0,
                agent_radius: 0.2,
                plane: PhysicsPlane::XY,
                bounds_min: Some([0.0, 0.0]),
                bounds_max: Some([100.0, 100.0]),
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap(),
    );

    let cap = 128u32;
    let capped = grid.find_path_with_config(
        [5.5, 5.5, 0.0],
        [85.5, 85.5, 0.0],
        NavQueryConfig {
            max_expanded_nodes: cap,
            return_partial_on_cap: false,
            smooth_path: true,
        },
    );
    assert!(capped.cap_reached, "expected cap_reached == true");
    assert_eq!(capped.nodes_expanded, cap);
    assert!(!capped.partial);
    assert!(capped.waypoints.is_empty());

    // Partial path option returns a best-effort path toward the sealed pocket.
    let partial = grid.find_path_with_config(
        [5.5, 5.5, 0.0],
        [85.5, 85.5, 0.0],
        NavQueryConfig {
            max_expanded_nodes: cap,
            return_partial_on_cap: true,
            smooth_path: true,
        },
    );
    assert!(partial.cap_reached);
    assert_eq!(partial.nodes_expanded, cap);
    assert!(partial.partial);
    assert!(partial.waypoints.len() >= 2);

    // Inside SimWorld, hitting the cap sets NavAgentFlags::UNREACHABLE and zero velocity.
    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
        .nav_world(NavWorld::from(grid))
        .nav_query_config(NavQueryConfig {
            max_expanded_nodes: cap,
            return_partial_on_cap: false,
            smooth_path: true,
        })
        .build()
        .unwrap();

    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, Transform3D::from_translation(Vec3::new(5.5, 5.5, 0.0)))
        .unwrap();
    sim.world_mut()
        .insert(e, NavAgent::default().with_target([85.5, 85.5, 0.0]))
        .unwrap();

    sim.step().unwrap();

    let agent = *sim.world().get::<NavAgent>(e).unwrap().unwrap();
    assert!(agent.is_unreachable(), "UNREACHABLE flag must be set");
    assert!(!agent.has_path());
    assert!(!agent.is_arrived());
    assert_eq!(agent.desired_velocity, [0.0, 0.0, 0.0]);
}

#[test]
fn target_dirty_invalidation_staggered_repath_and_dead_entity_gc_parity() {
    let empty_colliders = StaticColliderSet2D::empty();
    let grid = Arc::new(
        NavGrid2D::from_static_colliders(
            &empty_colliders,
            NavGrid2DConfig {
                cell_size: 0.5,
                agent_radius: 0.25,
                plane: PhysicsPlane::XY,
                bounds_min: Some([0.0, 0.0]),
                bounds_max: Some([20.0, 20.0]),
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap(),
    );

    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, 0.0, 0.0]))
        .nav_world(NavWorld::from(Arc::clone(&grid)))
        .build()
        .unwrap();

    // 1. Wave-spawn 12 agents with repath_interval_ticks = 15 and verify deterministic staggering.
    let mut wave = Vec::new();
    for i in 0..12 {
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                e,
                Transform3D::from_translation(Vec3::new(1.0 + i as f32 * 0.5, 2.0, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(
                e,
                NavAgent::default()
                    .with_repath_interval_ticks(15)
                    .with_target([18.0, 18.0, 0.0]),
            )
            .unwrap();
        wave.push(e);
    }

    sim.step().unwrap();

    let mut distinct_timers = BTreeSet::new();
    for &e in &wave {
        let a = *sim.world().get::<NavAgent>(e).unwrap().unwrap();
        assert!(a.has_path());
        assert!(!a.is_dirty_path());
        assert!(
            (1..=15).contains(&a.ticks_until_repath),
            "initial staggered ticks_until_repath must be in 1..=15, got {}",
            a.ticks_until_repath
        );
        let expected_phase =
            (u64::from(e.index).wrapping_mul(2_654_435_761) ^ u64::from(e.generation)) % 15;
        assert_eq!(a.ticks_until_repath, 1 + expected_phase as u16);
        distinct_timers.insert(a.ticks_until_repath);
    }
    assert!(
        distinct_timers.len() >= 8,
        "wave-spawned agents must spread repath timers across ticks, got {distinct_timers:?}"
    );

    // 2. Direct POD write to `NavAgent.target` (WITHOUT setting DIRTY_PATH or resetting timer)
    // must trigger immediate repath on the very next tick!
    let hero = wave[0];
    {
        let a = sim.world_mut().get_mut::<NavAgent>(hero).unwrap().unwrap();
        // Set a long countdown so periodic repath CANNOT fire next tick.
        a.repath_interval_ticks = 100;
        a.ticks_until_repath = 99;
        a.flags &= !NavAgentFlags::DIRTY_PATH;
        // Direct POD overwrite of target!
        a.target = [1.5, 17.5, 0.0];
    }

    sim.step().unwrap();

    let hero_path = sim.agent_path(hero).expect("hero must have planned path");
    assert_eq!(
        hero_path.last().copied(),
        Some([1.5, 17.5, 0.0]),
        "direct POD target write must trigger immediate repath on next tick"
    );
    let hero_agent = *sim.world().get::<NavAgent>(hero).unwrap().unwrap();
    assert_eq!(hero_agent.ticks_until_repath, 100);
    assert!(hero_agent.desired_velocity[1] > 3.5);

    // 3. Dead-entity GC & component-removal GC:
    // Despawn all agents except `wave[1]`, and remove `NavAgent` from `wave[1]` without despawning.
    for &e in &wave {
        if e == wave[1] {
            sim.world_mut().remove::<NavAgent>(e).unwrap();
        } else {
            sim.world_mut().despawn(e).unwrap();
        }
    }
    sim.step().unwrap();

    assert!(
        sim.nav_runtime().is_empty(),
        "NavRuntimeState must purge all despawned and component-stripped entities"
    );

    // Compare `state_hash()` after GC against a clean twin world that never had NavAgent paths!
    let mut dirty_sim = SimWorld::builder()
        .seed(42)
        .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, 0.0, 0.0]))
        .nav_world(NavWorld::from(Arc::clone(&grid)))
        .build()
        .unwrap();
    let mut clean_sim = SimWorld::builder()
        .seed(42)
        .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, 0.0, 0.0]))
        .nav_world(NavWorld::from(Arc::clone(&grid)))
        .build()
        .unwrap();

    let d_ent = dirty_sim.world_mut().spawn();
    let c_ent = clean_sim.world_mut().spawn();
    assert_eq!(d_ent, c_ent);
    for sim_ref in [&mut dirty_sim, &mut clean_sim] {
        sim_ref
            .world_mut()
            .insert(
                d_ent,
                Transform3D::from_translation(Vec3::new(3.0, 3.0, 0.0)),
            )
            .unwrap();
    }
    // Give `dirty_sim`'s entity a NavAgent, step 1 tick so NavRuntimeState populates, then remove NavAgent.
    dirty_sim
        .world_mut()
        .insert(d_ent, NavAgent::default().with_target([15.0, 15.0, 0.0]))
        .unwrap();
    dirty_sim.step().unwrap();
    clean_sim.step().unwrap();
    assert_eq!(dirty_sim.nav_runtime().len(), 1);
    assert_ne!(dirty_sim.state_hash(), clean_sim.state_hash());

    dirty_sim.world_mut().remove::<NavAgent>(d_ent).unwrap();
    dirty_sim.step().unwrap();
    clean_sim.step().unwrap();
    assert!(dirty_sim.nav_runtime().is_empty());
    assert_eq!(
        dirty_sim.state_hash(),
        clean_sim.state_hash(),
        "post-GC state_hash() must match clean world bit-for-bit"
    );
}

#[test]
fn rollback_bit_identity_100_ticks_with_active_nav_agents_2d_and_3d() {
    // 1. 2D multi-agent steering simulation with checkpoints & rollbacks over 100 ticks.
    let mut b2 = StaticColliderSet2D::builder();
    b2.add_cuboid(Vec2::new(5.0, 4.0), Vec2::new(0.5, 2.5))
        .add_cuboid(Vec2::new(10.0, 6.0), Vec2::new(0.5, 2.5));
    let colliders_2d = b2.build_arc().unwrap();
    let grid_2d = Arc::new(
        NavGrid2D::from_static_colliders(
            &colliders_2d,
            NavGrid2DConfig {
                cell_size: 0.5,
                agent_radius: 0.3,
                plane: PhysicsPlane::XY,
                bounds_min: Some([0.0, 0.0]),
                bounds_max: Some([16.0, 10.0]),
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap(),
    );

    let build_2d_sim = || {
        // Simple deterministic integrator in ScriptPostPhysics moving Transform3D by NavAgent.desired_velocity * dt.
        let mut sb = FixedMainScheduleBuilder::new();
        sb.add_system(
            SimPhase::ScriptPostPhysics,
            FnSystem::new("integrate_nav_velocity", |world| {
                let dt = world.resource::<SimClock>()?.dt_secs_f32()?;
                let mut entities = Vec::new();
                if let Some(col) = world.column(NavAgent::COMPONENT_ID) {
                    for &e in col.dense_entities().iter() {
                        if world.is_alive(e) {
                            entities.push(e);
                        }
                    }
                }
                entities.sort_unstable();
                for e in entities {
                    let Some(agent) = world.get::<NavAgent>(e)?.copied() else {
                        continue;
                    };
                    if let Some(tf) = world.get_mut::<Transform3D>(e)? {
                        tf.pos[0] += agent.desired_velocity[0] * dt;
                        tf.pos[1] += agent.desired_velocity[1] * dt;
                        tf.pos[2] += agent.desired_velocity[2] * dt;
                        tf.canonicalize();
                    }
                }
                Ok(())
            }),
        );
        let schedule = sb.build().unwrap();

        let mut sim = SimWorld::builder()
            .seed(0xBEEF_1234)
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, 0.0, 0.0]))
            .schedule(schedule)
            .static_colliders(StaticColliders::from(Arc::clone(&colliders_2d)))
            .nav_world(NavWorld::from(Arc::clone(&grid_2d)))
            .checkpoint_slots(4)
            .build()
            .unwrap();

        let starts_and_goals = [
            (Vec3::new(1.5, 2.0, 0.0), [14.5, 8.0, 0.0]),
            (Vec3::new(1.5, 8.0, 0.0), [14.5, 2.0, 0.0]),
            (Vec3::new(14.5, 5.0, 0.0), [1.5, 5.0, 0.0]),
            (Vec3::new(7.5, 1.5, 0.0), [7.5, 8.5, 0.0]),
        ];
        let mut agents = Vec::new();
        for (start, goal) in starts_and_goals {
            let e = sim.world_mut().spawn();
            sim.world_mut()
                .insert(e, Transform3D::from_translation(start))
                .unwrap();
            sim.world_mut()
                .insert(
                    e,
                    NavAgent::default()
                        .with_max_speed(5.0)
                        .with_arrival_radius(0.35)
                        .with_repath_interval_ticks(10)
                        .with_target(goal),
                )
                .unwrap();
            agents.push(e);
        }
        (sim, agents)
    };

    let (mut continuous, _) = build_2d_sim();
    let (mut rolled_back, rb_agents) = build_2d_sim();

    // Advance 100 ticks in chunks, capturing checkpoints, mutating speculatively, rolling back,
    // and comparing bit-identical state hashes every chunk.
    for chunk in 0..4 {
        let slot = chunk % 4;
        let cp_tick = rolled_back.capture_checkpoint(slot).unwrap();
        assert_eq!(cp_tick, continuous.tick().unwrap());

        // Speculative divergence: mutate targets, despawn an agent, step 15 ticks.
        {
            let a = rolled_back
                .world_mut()
                .get_mut::<NavAgent>(rb_agents[0])
                .unwrap()
                .unwrap();
            a.target = [2.0, 2.0, 0.0];
        }
        rolled_back.step_n(15).unwrap();
        assert_ne!(continuous.state_hash(), rolled_back.state_hash());

        // Restore checkpoint and verify immediate hash parity.
        let restored_tick = rolled_back.restore_checkpoint(slot).unwrap();
        assert_eq!(restored_tick, cp_tick);
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        // Advance both 25 ticks (4 chunks * 25 = 100 ticks total).
        continuous.step_n(25).unwrap();
        rolled_back.step_n(25).unwrap();
        assert_eq!(
            continuous.state_hash(),
            rolled_back.state_hash(),
            "2D rollback diverged at tick {}",
            continuous.tick().unwrap()
        );
    }
    assert_eq!(continuous.tick().unwrap(), 100);

    // 2. 3D NavMesh rollback bit-identity check over 100 ticks with a ramp and central obstacle.
    let mut b3 = StaticColliderSet3D::builder();
    b3.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0))
        .add_cuboid(Vec3::new(0.0, 1.5, 0.0), Vec3::new(1.0, 1.5, 2.0));
    // Add rotated mild ramp block on the right side (20 degrees around Z).
    let ramp_rot = Quat::from_rotation_z(0.35);
    b3.add_collider(
        StaticColliderSpec3D::cuboid(Vec3::new(5.0, 0.25, 0.0), Vec3::new(2.5, 0.25, 2.0))
            .with_rotation(ramp_rot),
    );
    let colliders_3d = b3.build_arc().unwrap();
    let mesh_3d = Arc::new(
        NavMesh3D::from_static_colliders(&colliders_3d, NavMesh3DConfig::default()).unwrap(),
    );

    let build_3d_sim = || {
        let mut sb = FixedMainScheduleBuilder::new();
        sb.add_system(
            SimPhase::ScriptPostPhysics,
            FnSystem::new("integrate_nav_3d", |world| {
                let dt = world.resource::<SimClock>()?.dt_secs_f32()?;
                let mut entities = Vec::new();
                if let Some(col) = world.column(NavAgent::COMPONENT_ID) {
                    for &e in col.dense_entities().iter() {
                        if world.is_alive(e) {
                            entities.push(e);
                        }
                    }
                }
                entities.sort_unstable();
                for e in entities {
                    let Some(agent) = world.get::<NavAgent>(e)?.copied() else {
                        continue;
                    };
                    if let Some(tf) = world.get_mut::<Transform3D>(e)? {
                        tf.pos[0] += agent.desired_velocity[0] * dt;
                        tf.pos[1] += agent.desired_velocity[1] * dt;
                        tf.pos[2] += agent.desired_velocity[2] * dt;
                        tf.canonicalize();
                    }
                }
                Ok(())
            }),
        );

        let mut sim = SimWorld::builder()
            .seed(777)
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::full_3d().with_gravity([0.0, 0.0, 0.0]))
            .schedule(sb.build().unwrap())
            .static_colliders(StaticColliders::from(Arc::clone(&colliders_3d)))
            .nav_world(NavWorld::from(Arc::clone(&mesh_3d)))
            .checkpoint_slots(2)
            .build()
            .unwrap();

        let e1 = sim.world_mut().spawn();
        sim.world_mut()
            .insert(e1, Transform3D::from_translation(Vec3::new(-6.0, 0.0, 0.0)))
            .unwrap();
        sim.world_mut()
            .insert(
                e1,
                NavAgent::default()
                    .with_max_speed(4.0)
                    .with_repath_interval_ticks(12)
                    .with_target([6.0, 0.0, 0.0]),
            )
            .unwrap();

        let e2 = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                e2,
                Transform3D::from_translation(Vec3::new(-5.0, 0.0, -5.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(
                e2,
                NavAgent::default()
                    .with_max_speed(3.5)
                    .with_repath_interval_ticks(8)
                    .with_target([5.0, 0.0, 5.0]),
            )
            .unwrap();

        (sim, e1)
    };

    let (mut cont_3d, _) = build_3d_sim();
    let (mut rb_3d, rb_e1) = build_3d_sim();

    cont_3d.step_n(40).unwrap();
    rb_3d.step_n(40).unwrap();
    assert_eq!(cont_3d.state_hash(), rb_3d.state_hash());

    let cp_tick = rb_3d.capture_checkpoint(0).unwrap();
    assert_eq!(cp_tick, 40);

    // Speculatively despawn e1 and advance 20 ticks.
    rb_3d.world_mut().despawn(rb_e1).unwrap();
    rb_3d.step_n(20).unwrap();
    assert_ne!(cont_3d.state_hash(), rb_3d.state_hash());

    // Restore and continue to tick 100.
    assert_eq!(rb_3d.restore_checkpoint(0).unwrap(), 40);
    assert_eq!(cont_3d.state_hash(), rb_3d.state_hash());

    cont_3d.step_n(60).unwrap();
    rb_3d.step_n(60).unwrap();
    assert_eq!(cont_3d.tick().unwrap(), 100);
    assert_eq!(cont_3d.state_hash(), rb_3d.state_hash());
}

#[test]
fn huge_finite_coordinates_never_panic_in_grid2d_or_mesh3d() {
    let grid = NavGrid2D::from_static_colliders(
        &StaticColliderSet2D::empty(),
        NavGrid2DConfig {
            cell_size: 1.0,
            agent_radius: 0.35,
            plane: PhysicsPlane::XY,
            bounds_min: Some([0.0, 0.0]),
            bounds_max: Some([10.0, 10.0]),
            ..NavGrid2DConfig::default()
        },
    )
    .unwrap();

    let mut b3 = StaticColliderSet3D::builder();
    b3.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(5.0, 0.5, 5.0));
    let colliders_3d = b3.build().unwrap();
    let mesh = NavMesh3D::from_static_colliders(&colliders_3d, NavMesh3DConfig::default()).unwrap();

    let huge_a = [1.0e30, 0.0, 0.0];
    let huge_b = [-1.0e30, 1.0e30, 0.0];

    for pt in [huge_a, huge_b] {
        assert_eq!(grid.nearest_point(pt), None);
        assert_eq!(mesh.nearest_point(pt), None);
    }

    let g_res_1 = grid.find_path_with_config(huge_a, [5.0, 5.0, 0.0], NavQueryConfig::default());
    let g_res_2 = grid.find_path_with_config([5.0, 5.0, 0.0], huge_b, NavQueryConfig::default());
    let g_res_3 = grid.find_path_with_config(huge_a, huge_b, NavQueryConfig::default());
    assert!(g_res_1.waypoints.is_empty());
    assert!(g_res_2.waypoints.is_empty());
    assert!(g_res_3.waypoints.is_empty());

    let m_res_1 = mesh.find_path_with_config(huge_a, [0.0, 0.0, 0.0], NavQueryConfig::default());
    let m_res_2 = mesh.find_path_with_config([0.0, 0.0, 0.0], huge_b, NavQueryConfig::default());
    let m_res_3 = mesh.find_path_with_config(huge_a, huge_b, NavQueryConfig::default());
    assert!(m_res_1.waypoints.is_empty());
    assert!(m_res_2.waypoints.is_empty());
    assert!(m_res_3.waypoints.is_empty());
}

#[test]
fn thin_wall_on_cell_boundary_never_routed_through_2d_and_3d() {
    // 1. 2D partial thin wall (0.2 m thick) placed on cell boundary x = 5.0 with cell_size = 1.0,
    // agent_radius = 0.35. Adjacent cell centers (4.5 and 5.5) are 0.4 m away from the wall faces
    // (4.9 and 5.1), so both cells are individually walkable, yet A* MUST route around the wall!
    let mut b2 = StaticColliderSet2D::builder();
    b2.add_cuboid(Vec2::new(5.0, 4.0), Vec2::new(0.1, 4.0)); // x in [4.9, 5.1], y in [0.0, 8.0]
    let colliders_partial_2d = b2.build().unwrap();
    let grid_partial = NavGrid2D::from_static_colliders(
        &colliders_partial_2d,
        NavGrid2DConfig {
            cell_size: 1.0,
            agent_radius: 0.35,
            plane: PhysicsPlane::XY,
            bounds_min: Some([0.0, 0.0]),
            bounds_max: Some([10.0, 10.0]),
            ..NavGrid2DConfig::default()
        },
    )
    .unwrap();

    let res_2d = grid_partial.find_path_with_config(
        [2.5, 4.5, 0.0],
        [7.5, 4.5, 0.0],
        NavQueryConfig::default(),
    );
    assert!(
        !res_2d.waypoints.is_empty(),
        "2D agent must route around partial thin wall"
    );
    for seg in res_2d.waypoints.windows(2) {
        assert!(
            !segment_intersects_aabb_2d(
                [seg[0][0], seg[0][1]],
                [seg[1][0], seg[1][1]],
                [4.9, 0.0],
                [5.1, 8.0],
                128,
            ),
            "2D path cut straight through thin wall on cell boundary: {seg:?}"
        );
    }

    // Sealed 2D arena with a thin 0.2 m wall spanning the entire height y in [0.0, 10.0].
    let mut b2_sealed = StaticColliderSet2D::builder();
    b2_sealed.add_cuboid(Vec2::new(5.0, 5.0), Vec2::new(0.1, 5.5));
    let colliders_sealed_2d = b2_sealed.build().unwrap();
    let grid_sealed = NavGrid2D::from_static_colliders(
        &colliders_sealed_2d,
        NavGrid2DConfig {
            cell_size: 1.0,
            agent_radius: 0.35,
            plane: PhysicsPlane::XY,
            bounds_min: Some([0.0, 0.0]),
            bounds_max: Some([10.0, 10.0]),
            ..NavGrid2DConfig::default()
        },
    )
    .unwrap();
    let sealed_res_2d = grid_sealed.find_path_with_config(
        [2.5, 5.5, 0.0],
        [7.5, 5.5, 0.0],
        NavQueryConfig::default(),
    );
    assert!(
        sealed_res_2d.waypoints.is_empty(),
        "2D thin wall sealing arena must be unreachable, got {:?}",
        sealed_res_2d.waypoints
    );

    // 2. 3D partial thin wall (0.2 m thick) placed on cell boundary x = 0.0 with cell_size = 1.0,
    // agent_radius = 0.35.
    let mut b3 = StaticColliderSet3D::builder();
    b3.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(5.0, 0.5, 5.0)); // floor [-5..5] x [-5..5]
    // Thin wall at x in [-0.1, 0.1], y in [0.0, 2.0], z in [-5.0, 3.0] (gap at z in [3.0, 5.0]).
    b3.add_cuboid(Vec3::new(0.0, 1.0, -1.0), Vec3::new(0.1, 1.0, 4.0));
    let colliders_partial_3d = b3.build().unwrap();
    let mesh_partial = NavMesh3D::from_static_colliders(
        &colliders_partial_3d,
        NavMesh3DConfig {
            cell_size: 1.0,
            agent_radius: 0.35,
            agent_height: 1.8,
            max_step_height: 0.5,
            bounds_min: Some([-5.0, -1.0, -5.0]),
            bounds_max: Some([5.0, 4.0, 5.0]),
            ..NavMesh3DConfig::default()
        },
    )
    .unwrap();

    let res_3d = mesh_partial.find_path_with_config(
        [-2.5, 0.0, 0.5],
        [2.5, 0.0, 0.5],
        NavQueryConfig::default(),
    );
    assert!(
        !res_3d.waypoints.is_empty(),
        "3D agent must route around partial thin wall"
    );
    for seg in res_3d.waypoints.windows(2) {
        assert!(
            !segment_intersects_aabb_2d(
                [seg[0][0], seg[0][2]],
                [seg[1][0], seg[1][2]],
                [-0.1, -5.0],
                [0.1, 3.0],
                128,
            ),
            "3D SSFA path cut through thin wall on cell boundary: {seg:?}"
        );
    }

    // Sealed 3D arena with a thin 0.2 m wall spanning the entire depth z in [-5.5, 5.5].
    let mut b3_sealed = StaticColliderSet3D::builder();
    b3_sealed.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(5.0, 0.5, 5.0));
    b3_sealed.add_cuboid(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.1, 1.0, 5.5));
    let colliders_sealed_3d = b3_sealed.build().unwrap();
    let mesh_sealed = NavMesh3D::from_static_colliders(
        &colliders_sealed_3d,
        NavMesh3DConfig {
            cell_size: 1.0,
            agent_radius: 0.35,
            agent_height: 1.8,
            max_step_height: 0.5,
            bounds_min: Some([-5.0, -1.0, -5.0]),
            bounds_max: Some([5.0, 4.0, 5.0]),
            ..NavMesh3DConfig::default()
        },
    )
    .unwrap();
    let sealed_res_3d = mesh_sealed.find_path_with_config(
        [-2.5, 0.0, 0.5],
        [2.5, 0.0, 0.5],
        NavQueryConfig::default(),
    );
    assert!(
        sealed_res_3d.waypoints.is_empty(),
        "3D thin wall sealing arena must be unreachable, got {:?}",
        sealed_res_3d.waypoints
    );
}

#[test]
fn off_center_start_and_goal_near_blocked_corner_never_cross_blocked_cell() {
    // Cell (0, 1) is blocked ([0..1] x [1..2]). Start is off-center near the top-left of walkable
    // cell (0, 0) at (0.1, 0.95), heading to (2.5, 1.5). The direct segment from (0.1, 0.95) to
    // (2.5, 1.5) crosses into blocked cell (0, 1), so smoothing must retain cell (0, 0)'s center!
    let mut b = StaticColliderSet2D::builder();
    b.add_cuboid(Vec2::new(0.5, 1.5), Vec2::new(0.45, 0.45));
    let colliders = b.build().unwrap();
    let grid = NavGrid2D::from_static_colliders(
        &colliders,
        NavGrid2DConfig {
            cell_size: 1.0,
            agent_radius: 0.0,
            plane: PhysicsPlane::XY,
            bounds_min: Some([0.0, 0.0]),
            bounds_max: Some([4.0, 3.0]),
            ..NavGrid2DConfig::default()
        },
    )
    .unwrap();
    assert!(!grid.is_cell_walkable(0, 1));
    assert!(grid.is_cell_walkable(0, 0));

    let res =
        grid.find_path_with_config([0.1, 0.95, 0.0], [2.5, 1.5, 0.0], NavQueryConfig::default());
    assert!(res.waypoints.len() >= 3);
    for seg in res.waypoints.windows(2) {
        assert!(
            !segment_intersects_aabb_2d(
                [seg[0][0], seg[0][1]],
                [seg[1][0], seg[1][1]],
                [0.0, 1.0],
                [1.0, 2.0],
                128,
            ),
            "smoothed path from off-center start clipped blocked cell (0, 1): {seg:?}"
        );
    }
}

#[test]
fn centre_origin_3d_agent_steers_horizontally_at_full_speed_and_arrives_smoothly() {
    let mut b3 = StaticColliderSet3D::builder();
    b3.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0));
    let colliders_3d = b3.build_arc().unwrap();
    let mesh_3d = Arc::new(
        NavMesh3D::from_static_colliders(&colliders_3d, NavMesh3DConfig::default()).unwrap(),
    );

    let mut sb = FixedMainScheduleBuilder::new();
    sb.add_system(
        SimPhase::ScriptPostPhysics,
        FnSystem::new("integrate_3d_agent", |world| {
            let dt = world.resource::<SimClock>()?.dt_secs_f32()?;
            let mut entities = Vec::new();
            if let Some(col) = world.column(NavAgent::COMPONENT_ID) {
                for &e in col.dense_entities().iter() {
                    if world.is_alive(e) {
                        entities.push(e);
                    }
                }
            }
            for e in entities {
                let Some(agent) = world.get::<NavAgent>(e)?.copied() else {
                    continue;
                };
                if let Some(tf) = world.get_mut::<Transform3D>(e)? {
                    tf.pos[0] += agent.desired_velocity[0] * dt;
                    tf.pos[1] += agent.desired_velocity[1] * dt;
                    tf.pos[2] += agent.desired_velocity[2] * dt;
                    tf.canonicalize();
                }
            }
            Ok(())
        }),
    );

    let mut sim = SimWorld::builder()
        .clock(SimClock::HZ_60)
        .profile(WorldProfileConfig::full_3d().with_gravity([0.0, 0.0, 0.0]))
        .schedule(sb.build().unwrap())
        .static_colliders(StaticColliders::from(colliders_3d))
        .nav_world(NavWorld::from(mesh_3d))
        .build()
        .unwrap();

    // Centre-origin capsule agent standing at y = 0.9 above the flat y = 0.0 floor.
    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, Transform3D::from_translation(Vec3::new(-4.0, 0.9, 0.0)))
        .unwrap();
    sim.world_mut()
        .insert(
            e,
            NavAgent::default()
                .with_max_speed(5.0)
                .with_arrival_radius(0.35)
                .with_target([4.0, 0.0, 0.0]),
        )
        .unwrap();

    sim.step().unwrap();
    let agent = *sim.world().get::<NavAgent>(e).unwrap().unwrap();
    assert!(agent.has_path());
    assert!(
        (agent.desired_velocity[0] - 5.0).abs() < 1e-4,
        "expected full horizontal max_speed 5.0, got {:?}",
        agent.desired_velocity
    );
    assert_eq!(
        agent.desired_velocity[1], 0.0,
        "vy must be 0.0 on flat floor for centre-origin agent"
    );
    assert!(agent.desired_velocity[2].abs() < 1e-4);

    // Step until arrival (8m at 5 m/s = 1.6s = ~96 ticks; 120 ticks is plenty).
    sim.step_n(120).unwrap();
    let final_agent = *sim.world().get::<NavAgent>(e).unwrap().unwrap();
    let final_tf = *sim.world().get::<Transform3D>(e).unwrap().unwrap();
    assert!(
        final_agent.is_arrived(),
        "centre-origin 3D agent must arrive at floor goal, pos={:?}, flags={}",
        final_tf.pos,
        final_agent.flags
    );
    assert_eq!(final_agent.desired_velocity, [0.0, 0.0, 0.0]);
    assert!((final_tf.pos[1] - 0.9).abs() < 1e-4);
}

#[test]
fn inactive_or_cleared_target_evicts_cached_state_and_repaths_on_reenable() {
    let grid = Arc::new(
        NavGrid2D::from_static_colliders(
            &StaticColliderSet2D::empty(),
            NavGrid2DConfig {
                cell_size: 1.0,
                agent_radius: 0.25,
                plane: PhysicsPlane::XY,
                bounds_min: Some([0.0, 0.0]),
                bounds_max: Some([20.0, 20.0]),
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap(),
    );

    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, 0.0, 0.0]))
        .nav_world(NavWorld::from(grid))
        .build()
        .unwrap();

    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, Transform3D::from_translation(Vec3::new(2.5, 2.5, 0.0)))
        .unwrap();
    sim.world_mut()
        .insert(
            e,
            NavAgent::default()
                .with_repath_interval_ticks(0)
                .with_target([15.5, 2.5, 0.0]),
        )
        .unwrap();

    // Initial tick plans path from (2.5, 2.5) -> (15.5, 2.5).
    sim.step().unwrap();
    assert!(sim.nav_runtime().get(e).is_some());
    assert_eq!(
        sim.agent_path(e).unwrap().first().copied(),
        Some([2.5, 2.5, 0.0])
    );

    // Disable ACTIVE, step -> cached state must be evicted.
    {
        let a = sim.world_mut().get_mut::<NavAgent>(e).unwrap().unwrap();
        a.flags &= !NavAgentFlags::ACTIVE;
    }
    sim.step().unwrap();
    assert!(
        sim.nav_runtime().get(e).is_none(),
        "inactive agent must be evicted from NavRuntimeState"
    );

    // Teleport agent to (2.5, 16.5) while disabled, then re-enable ACTIVE with SAME target and
    // repath_interval_ticks == 0 (without setting DIRTY_PATH).
    {
        let tf = sim.world_mut().get_mut::<Transform3D>(e).unwrap().unwrap();
        tf.pos = [2.5, 16.5, 0.0];
        let a = sim.world_mut().get_mut::<NavAgent>(e).unwrap().unwrap();
        a.flags |= NavAgentFlags::ACTIVE;
        a.flags &= !NavAgentFlags::DIRTY_PATH;
    }
    sim.step().unwrap();
    let new_path = sim
        .agent_path(e)
        .expect("re-enabled agent must replan immediately");
    assert_eq!(
        new_path.first().copied(),
        Some([2.5, 16.5, 0.0]),
        "re-enabled agent must replan from new position immediately"
    );
}

#[test]
fn set_nav_world_clears_nav_runtime_and_forces_immediate_repath() {
    let open_grid = Arc::new(
        NavGrid2D::from_static_colliders(
            &StaticColliderSet2D::empty(),
            NavGrid2DConfig {
                cell_size: 1.0,
                agent_radius: 0.25,
                plane: PhysicsPlane::XY,
                bounds_min: Some([0.0, 0.0]),
                bounds_max: Some([10.0, 10.0]),
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap(),
    );

    let mut b_wall = StaticColliderSet2D::builder();
    b_wall.add_cuboid(Vec2::new(5.0, 5.0), Vec2::new(0.25, 5.5));
    let sealed_grid = Arc::new(
        NavGrid2D::from_static_colliders(
            &b_wall.build().unwrap(),
            NavGrid2DConfig {
                cell_size: 1.0,
                agent_radius: 0.25,
                plane: PhysicsPlane::XY,
                bounds_min: Some([0.0, 0.0]),
                bounds_max: Some([10.0, 10.0]),
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap(),
    );

    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, 0.0, 0.0]))
        .nav_world(NavWorld::from(open_grid))
        .build()
        .unwrap();

    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, Transform3D::from_translation(Vec3::new(1.5, 5.5, 0.0)))
        .unwrap();
    sim.world_mut()
        .insert(
            e,
            NavAgent::default()
                .with_repath_interval_ticks(0)
                .with_target([8.5, 5.5, 0.0]),
        )
        .unwrap();

    sim.step().unwrap();
    let a_open = *sim.world().get::<NavAgent>(e).unwrap().unwrap();
    assert!(a_open.has_path());
    assert!(!a_open.is_unreachable());
    assert_eq!(sim.nav_runtime().len(), 1);

    // Swap nav world to sealed grid: nav_runtime must be cleared immediately, and next tick must
    // replan even with repath_interval_ticks == 0 and mark the agent UNREACHABLE.
    sim.set_nav_world(NavWorld::from(sealed_grid));
    assert!(sim.nav_runtime().is_empty());

    sim.step().unwrap();
    let a_sealed = *sim.world().get::<NavAgent>(e).unwrap().unwrap();
    assert!(!a_sealed.has_path());
    assert!(a_sealed.is_unreachable());
    assert_eq!(a_sealed.desired_velocity, [0.0, 0.0, 0.0]);
}

#[test]
fn astar_nodes_expanded_never_exceeds_max_expanded_nodes_cap() {
    let grid = NavGrid2D::from_static_colliders(
        &StaticColliderSet2D::empty(),
        NavGrid2DConfig {
            cell_size: 1.0,
            agent_radius: 0.0,
            plane: PhysicsPlane::XY,
            bounds_min: Some([0.0, 0.0]),
            bounds_max: Some([10.0, 10.0]),
            ..NavGrid2DConfig::default()
        },
    )
    .unwrap();

    // Direct 3-step path from (0.5, 0.5) to (3.5, 0.5) needs 4 expansions (0, 1, 2, 3).
    // With cap = 3, the 4th pop (goal) MUST NOT expand and nodes_expanded must stay <= 3!
    for cap in 0..=5 {
        let res = grid.find_path_with_config(
            [0.5, 0.5, 0.0],
            [3.5, 0.5, 0.0],
            NavQueryConfig {
                max_expanded_nodes: cap,
                return_partial_on_cap: false,
                smooth_path: false,
            },
        );
        assert!(
            res.nodes_expanded <= cap,
            "nodes_expanded ({}) exceeded max_expanded_nodes ({cap})",
            res.nodes_expanded
        );
    }
}

fn point_to_aabb_distance_2d(p: [f32; 2], min: [f32; 2], max: [f32; 2]) -> f32 {
    let dx = if p[0] < min[0] {
        min[0] - p[0]
    } else if p[0] > max[0] {
        p[0] - max[0]
    } else {
        0.0
    };
    let dy = if p[1] < min[1] {
        min[1] - p[1]
    } else if p[1] > max[1] {
        p[1] - max[1]
    } else {
        0.0
    };
    (dx * dx + dy * dy).sqrt()
}

fn min_segment_to_aabb_distance_2d(
    a: [f32; 2],
    b: [f32; 2],
    min: [f32; 2],
    max: [f32; 2],
    samples: usize,
) -> f32 {
    let mut best = f32::INFINITY;
    for i in 0..=samples {
        let t = i as f32 / samples as f32;
        let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
        best = best.min(point_to_aabb_distance_2d(p, min, max));
    }
    best
}

#[test]
fn nav_grid_2d_los_smoothing_and_same_cell_shortcut_respect_exact_swept_capsule_clearance() {
    // Exact counterexample: cell_size = 1.0, agent_radius = 0.35, bounds [0, 0]..[6, 3],
    // wall x in [1.9, 2.1], y in [-5.0, 1.12]. Direct chord (0.5, 0.5) -> (5.5, 2.5) passes
    // through (2.0, 1.10) inside the wall even though surrounding grid cells are walkable.
    let mut b = StaticColliderSet2D::builder();
    b.add_cuboid(Vec2::new(2.0, -1.94), Vec2::new(0.1, 3.06));
    let colliders = b.build().unwrap();
    let agent_radius = 0.35;
    let grid = NavGrid2D::from_static_colliders(
        &colliders,
        NavGrid2DConfig {
            cell_size: 1.0,
            agent_radius,
            plane: PhysicsPlane::XY,
            bounds_min: Some([0.0, 0.0]),
            bounds_max: Some([6.0, 3.0]),
            ..NavGrid2DConfig::default()
        },
    )
    .unwrap();

    let res =
        grid.find_path_with_config([0.5, 0.5, 0.0], [5.5, 2.5, 0.0], NavQueryConfig::default());
    assert!(
        res.waypoints.len() >= 3,
        "smoothed path must detour around thin wall, got {:?}",
        res.waypoints
    );

    let wall_min = [1.9, -5.0];
    let wall_max = [2.1, 1.12];
    for seg in res.waypoints.windows(2) {
        let a = [seg[0][0], seg[0][1]];
        let b_pt = [seg[1][0], seg[1][1]];
        assert!(
            !segment_intersects_aabb_2d(a, b_pt, wall_min, wall_max, 256),
            "segment intersected wall: {seg:?}"
        );
        let min_dist = min_segment_to_aabb_distance_2d(a, b_pt, wall_min, wall_max, 512);
        assert!(
            min_dist >= agent_radius - 1e-4,
            "segment {seg:?} violated agent_radius ({agent_radius}) clearance: min_dist={min_dist}"
        );
        assert!(
            grid.segment_is_clear_2d(a, b_pt, agent_radius),
            "segment {seg:?} failed exact swept-capsule clearance"
        );
    }

    // Same-cell shortcut must never cross a thin wall inside a single walkable cell.
    let mut b_cell = StaticColliderSet2D::builder();
    b_cell.add_cuboid(Vec2::new(0.85, 0.5), Vec2::new(0.05, 0.5)); // x in [0.80, 0.90] inside cell (0, 0)
    let cell_colliders = b_cell.build().unwrap();
    let cell_grid = NavGrid2D::from_static_colliders(
        &cell_colliders,
        NavGrid2DConfig {
            cell_size: 1.0,
            agent_radius: 0.1,
            plane: PhysicsPlane::XY,
            bounds_min: Some([0.0, 0.0]),
            bounds_max: Some([2.0, 1.0]),
            ..NavGrid2DConfig::default()
        },
    )
    .unwrap();
    assert!(cell_grid.is_cell_walkable(0, 0));
    let same_cell_res = cell_grid.find_path_with_config(
        [0.2, 0.5, 0.0],
        [0.98, 0.5, 0.0],
        NavQueryConfig::default(),
    );
    assert!(
        same_cell_res.waypoints.is_empty(),
        "same-cell shortcut must not cross thin wall inside cell (0, 0), got {:?}",
        same_cell_res.waypoints
    );
}

#[test]
fn set_nav_world_none_stops_active_agents_cleanly() {
    let open_grid = Arc::new(
        NavGrid2D::from_static_colliders(
            &StaticColliderSet2D::empty(),
            NavGrid2DConfig {
                cell_size: 1.0,
                agent_radius: 0.25,
                plane: PhysicsPlane::XY,
                bounds_min: Some([0.0, 0.0]),
                bounds_max: Some([10.0, 10.0]),
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap(),
    );

    let mut sim = SimWorld::builder()
        .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY).with_gravity([0.0, 0.0, 0.0]))
        .nav_world(NavWorld::from(open_grid))
        .build()
        .unwrap();

    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, Transform3D::from_translation(Vec3::new(1.5, 5.5, 0.0)))
        .unwrap();
    sim.world_mut()
        .insert(
            e,
            NavAgent::default()
                .with_max_speed(4.0)
                .with_target([8.5, 5.5, 0.0]),
        )
        .unwrap();

    sim.step().unwrap();
    let moving = *sim.world().get::<NavAgent>(e).unwrap().unwrap();
    assert!(moving.has_path());
    assert!(
        moving.desired_velocity[0] > 3.5,
        "agent should be moving before clearing nav world, got {:?}",
        moving.desired_velocity
    );

    sim.set_nav_world(NavWorld::None);
    sim.step().unwrap();

    let stopped = *sim.world().get::<NavAgent>(e).unwrap().unwrap();
    assert_eq!(stopped.desired_velocity, [0.0, 0.0, 0.0]);
    assert!(!stopped.has_path());
    assert!(!stopped.is_arrived());
}

#[test]
fn nav_mesh_3d_coarse_cell_blocks_thin_wall_between_cell_centers() {
    // Coarse cell_size = 4.0, agent_radius = 0.35 with cell centers at x = -2.0 and x = +2.0.
    // A thin 0.2 m wall at x = 0.5 (x in [0.4, 0.6]) falls strictly between 0.5 and 0.75 sample
    // points of a 3-point cylinder check, so only continuous swept-box clearance blocks this edge.
    let mut b3 = StaticColliderSet3D::builder();
    b3.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(8.0, 0.5, 4.0));
    b3.add_cuboid(Vec3::new(0.5, 1.0, 0.0), Vec3::new(0.1, 1.0, 4.5));
    let colliders = b3.build().unwrap();

    let mesh = NavMesh3D::from_static_colliders(
        &colliders,
        NavMesh3DConfig {
            cell_size: 4.0,
            agent_radius: 0.35,
            agent_height: 1.8,
            max_step_height: 0.5,
            bounds_min: Some([-8.0, -1.0, -4.0]),
            bounds_max: Some([8.0, 4.0, 4.0]),
            ..NavMesh3DConfig::default()
        },
    )
    .unwrap();

    assert!(mesh.is_walkable([-2.0, 0.0, 0.0]));
    assert!(mesh.is_walkable([2.0, 0.0, 0.0]));

    let res =
        mesh.find_path_with_config([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], NavQueryConfig::default());
    assert!(
        res.waypoints.is_empty(),
        "thin 0.2 m wall at x = 0.5 between coarse cell centers must block edge, got {:?}",
        res.waypoints
    );
}
