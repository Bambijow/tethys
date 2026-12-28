//! Criterion benchmark measuring 8-frame rollback (`load_checkpoint` + 8 ticks re-simulation)
//! latency on standard 2D and 3D [`SimWorld`] scenes (`<= 2.0 ms` budget).

use criterion::{Criterion, black_box, criterion_group, criterion_main};
use tethys_core::math::{Vec2, Vec3};
use tethys_ecs::EntityId;
use tethys_net::{NetError, NetResult, PeerId, RollbackSimulation};
use tethys_sim::{
    Collider, RigidBody, SimPhase, SimWorld, StaticColliderSet2DBuilder,
    StaticColliderSet3DBuilder, Transform3D, UiDimension, UiDocument, UiLengthPercentAuto,
    UiNodeSpec, UiPosition, WorldProfileConfig,
};

struct StandardSceneSim {
    sim: SimWorld,
    actors: [EntityId; 2],
}

impl StandardSceneSim {
    fn new_2d() -> Self {
        let mut static_builder = StaticColliderSet2DBuilder::new();
        static_builder
            .add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(25.0, 0.5))
            .add_cuboid(Vec2::new(-15.0, 4.0), Vec2::new(0.5, 5.0))
            .add_cuboid(Vec2::new(15.0, 4.0), Vec2::new(0.5, 5.0));
        let static_set = static_builder.build().expect("static 2d set");

        let mut sim = SimWorld::builder()
            .seed(1001)
            .profile(WorldProfileConfig::side_25d())
            .static_colliders(static_set)
            .ui_viewport(1280.0, 720.0)
            .ui_document(make_hud_ui())
            .checkpoint_slots(8)
            .build_unsealed()
            .expect("build 2d scene");

        let a1 = spawn_dynamic_2d(&mut sim, -2.0, 1.5);
        let a2 = spawn_dynamic_2d(&mut sim, 2.0, 1.5);
        for i in 0..14 {
            let x = (i as f32 - 6.5) * 1.4;
            let _ = spawn_dynamic_2d(&mut sim, x, 3.0 + (i % 3) as f32 * 0.6);
        }
        for i in 0..16 {
            let e = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(i as f32, 0.0, 0.0)),
                )
                .expect("insert prop");
        }
        sim.seal().expect("seal 2d scene");
        Self {
            sim,
            actors: [a1, a2],
        }
    }

    fn new_3d() -> Self {
        let mut static_builder = StaticColliderSet3DBuilder::new();
        static_builder
            .add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(25.0, 0.5, 25.0))
            .add_cuboid(Vec3::new(-15.0, 3.0, 0.0), Vec3::new(0.5, 4.0, 25.0))
            .add_cuboid(Vec3::new(15.0, 3.0, 0.0), Vec3::new(0.5, 4.0, 25.0));
        let static_set = static_builder.build().expect("static 3d set");

        let mut sim = SimWorld::builder()
            .seed(2002)
            .profile(WorldProfileConfig::full_3d())
            .static_colliders(static_set)
            .ui_viewport(1280.0, 720.0)
            .ui_document(make_hud_ui())
            .checkpoint_slots(8)
            .build_unsealed()
            .expect("build 3d scene");

        let a1 = spawn_dynamic_3d(&mut sim, -2.0, 1.5, 0.0);
        let a2 = spawn_dynamic_3d(&mut sim, 2.0, 1.5, 0.0);
        for i in 0..14 {
            let x = ((i % 4) as f32 - 1.5) * 2.0;
            let z = ((i / 4) as f32 - 1.5) * 2.0;
            let _ = spawn_dynamic_3d(&mut sim, x, 2.5 + (i % 3) as f32 * 0.5, z);
        }
        for i in 0..16 {
            let e = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(i as f32, 0.0, 4.0)),
                )
                .expect("insert prop");
        }
        sim.seal().expect("seal 3d scene");
        Self {
            sim,
            actors: [a1, a2],
        }
    }
}

fn make_hud_ui() -> UiDocument {
    let mut root = UiNodeSpec::new("root");
    root.style.width = UiDimension::Percent(1.0);
    root.style.height = UiDimension::Percent(1.0);
    let mut hud = UiNodeSpec::new("hud_bar");
    hud.style.position = UiPosition::Absolute;
    hud.style.inset.left = UiLengthPercentAuto::Px(16.0);
    hud.style.inset.top = UiLengthPercentAuto::Px(16.0);
    hud.style.width = UiDimension::Px(240.0);
    hud.style.height = UiDimension::Px(36.0);
    root.children.push(hud);
    UiDocument::new(root)
}

fn spawn_dynamic_2d(sim: &mut SimWorld, x: f32, y: f32) -> EntityId {
    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, Transform3D::from_translation(Vec3::new(x, y, 0.0)))
        .expect("tf");
    sim.world_mut()
        .insert(e, RigidBody::dynamic().with_linear_damping(0.3))
        .expect("rb");
    sim.world_mut()
        .insert(e, Collider::cuboid_2d(0.4, 0.4))
        .expect("col");
    e
}

fn spawn_dynamic_3d(sim: &mut SimWorld, x: f32, y: f32, z: f32) -> EntityId {
    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, Transform3D::from_translation(Vec3::new(x, y, z)))
        .expect("tf");
    sim.world_mut()
        .insert(e, RigidBody::dynamic().with_linear_damping(0.3))
        .expect("rb");
    sim.world_mut()
        .insert(e, Collider::cuboid(0.4, 0.4, 0.4))
        .expect("col");
    e
}

impl RollbackSimulation for StandardSceneSim {
    type Input = u8;

    fn save_checkpoint(&mut self, slot: usize) -> NetResult<()> {
        self.sim
            .capture_checkpoint(slot)
            .map(|_| ())
            .map_err(|err| NetError::Protocol(err.to_string()))
    }

    fn load_checkpoint(&mut self, slot: usize) -> NetResult<()> {
        self.sim
            .restore_checkpoint(slot)
            .map(|_| ())
            .map_err(|err| NetError::Protocol(err.to_string()))
    }

    fn step(&mut self, _tick: u64, inputs: &[(PeerId, Self::Input)]) -> NetResult<()> {
        let actors = self.actors;
        self.sim
            .step_with_full_phase_hook(|phase, world, _, _, _| {
                if phase == SimPhase::ScriptPrePhysics {
                    for (idx, &(_, bits)) in inputs.iter().take(2).enumerate() {
                        if let Some(rb) = world.get_mut::<RigidBody>(actors[idx])? {
                            let vx = match bits & 0x3 {
                                1 => -3.0,
                                2 => 3.0,
                                _ => 0.0,
                            };
                            rb.set_linear_velocity(Vec3::new(vx, rb.linear_velocity[1], 0.0));
                        }
                    }
                }
                Ok(())
            })
            .map(|_| ())
            .map_err(|err| NetError::Protocol(err.to_string()))
    }

    fn state_hash(&self) -> [u8; 32] {
        *self.sim.net_state_hash().as_bytes()
    }

    fn capture_resync_snapshot_into(&mut self, out: &mut Vec<u8>) -> NetResult<()> {
        self.sim
            .capture_resync_snapshot_into(out)
            .map_err(|err| NetError::Protocol(err.to_string()))
    }

    fn restore_resync_snapshot(&mut self, bytes: &[u8]) -> NetResult<u64> {
        self.sim
            .restore_resync_snapshot(bytes)
            .map_err(|err| NetError::Protocol(err.to_string()))
    }
}

fn bench_eight_frame_rollback(c: &mut Criterion) {
    let inputs = [(PeerId(1), 2u8), (PeerId(2), 1u8)];

    let mut sim_2d = StandardSceneSim::new_2d();
    for t in 0..10u64 {
        sim_2d.step(t, &inputs).expect("warmup 2d");
    }
    sim_2d.save_checkpoint(0).expect("save cp 2d");

    c.bench_function("rollback_8_frames_standard_scene_2d", |b| {
        b.iter(|| {
            sim_2d.load_checkpoint(0).expect("load cp 2d");
            for offset in 0..8u64 {
                if offset > 0 {
                    sim_2d
                        .save_checkpoint(offset as usize)
                        .expect("resave cp 2d");
                }
                sim_2d
                    .step(10 + offset, black_box(&inputs))
                    .expect("step 2d");
            }
            black_box(sim_2d.state_hash())
        });
    });

    let mut sim_3d = StandardSceneSim::new_3d();
    for t in 0..10u64 {
        sim_3d.step(t, &inputs).expect("warmup 3d");
    }
    sim_3d.save_checkpoint(0).expect("save cp 3d");

    c.bench_function("rollback_8_frames_standard_scene_3d", |b| {
        b.iter(|| {
            sim_3d.load_checkpoint(0).expect("load cp 3d");
            for offset in 0..8u64 {
                if offset > 0 {
                    sim_3d
                        .save_checkpoint(offset as usize)
                        .expect("resave cp 3d");
                }
                sim_3d
                    .step(10 + offset, black_box(&inputs))
                    .expect("step 3d");
            }
            black_box(sim_3d.state_hash())
        });
    });
}

criterion_group!(benches, bench_eight_frame_rollback);
criterion_main!(benches);
