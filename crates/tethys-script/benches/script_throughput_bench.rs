//! AC-4: Criterion throughput and latency benchmark suite for `tethys-script` on 1 CPU core.
//!
//! Benchmarks:
//! - `script_500_entities_5_luau_systems_rapier_2d`: 500 live ECS entities with native + dynamic
//!   POD components driven by 5 `--!strict` Luau systems + Rapier 2D physics
//!   (target: `>= 5,000 ticks/s`, `<= 200 µs/tick`).
//! - `script_hot_reload_latency`: atomic hot-reload of a `--!strict` Luau system
//!   (target: `<= 5 ms`).
//! - `script_static_validate_latency`: static validation of a `--!strict` Luau system
//!   (target: `< 10 ms`).
//! - `script_fuel_cutoff_latency`: deterministic uncatchable nested `pcall` infinite-loop cutoff
//!   (target: `< 2 ms`).

use criterion::{Criterion, Throughput, black_box, criterion_group, criterion_main};
use tethys_core::math::{Vec2, Vec3};
use tethys_script::{
    ComponentSchemaFile, ScriptPhase, ScriptRuntime, ScriptVmConfig, ValidatorConfig,
    register_script_events, validate_script,
};
use tethys_sim::{
    CharacterController2D, Collider, PhysicsPlane, RigidBody, RigidBodyFlags, SimClock, SimWorld,
    SimWorldBuilder, StaticColliderSet2D, StaticColliders, Transform3D, WorldProfileConfig,
};

const ENTITY_COUNT: usize = 500;

const BENCH_SCHEMA_JSON: &str = r#"{
    "schema_version": 1,
    "components": {
        "ActorStats": {
            "fields": [
                { "name": "stamina", "type": "f32", "default": 50.0 },
                { "name": "max_stamina", "type": "f32", "default": 100.0 },
                { "name": "energy", "type": "f32", "default": 25.0 },
                { "name": "ai_roll", "type": "f32", "default": 0.0 }
            ]
        },
        "CombatFlags": {
            "fields": [
                { "name": "alerted", "type": "bool", "default": false },
                { "name": "hit_count", "type": "u32", "default": 0 }
            ]
        },
        "PatrolState": {
            "fields": [
                { "name": "phase", "type": "f32", "default": 0.0 },
                { "name": "speed", "type": "f32", "default": 0.0 },
                { "name": "anchor_x", "type": "f32", "default": 0.0 },
                { "name": "target_offset", "type": "f32", "default": 0.0 }
            ]
        }
    }
}"#;

const PATROL_MOTION_LUAU: &str = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local dt: number = tethys.dt()
    world:query({ "Transform3D", "PatrolState" }, function(batch)
        local tbuf = batch.Transform3D.buffer
        local ts: number = batch.Transform3D.stride
        local px: number = batch.Transform3D.offsets.pos_x
        local pbuf = batch.PatrolState.buffer
        local ps: number = batch.PatrolState.stride
        local ph_off: number = batch.PatrolState.offsets.phase
        local sp_off: number = batch.PatrolState.offsets.speed
        local ax_off: number = batch.PatrolState.offsets.anchor_x
        local to_off: number = batch.PatrolState.offsets.target_offset
        for i = 0, batch.count - 1 do
            local pbase: number = i * ps
            local sp: number = buffer.readf32(pbuf, pbase + sp_off)
            local ph: number = buffer.readf32(pbuf, pbase + ph_off) + sp * dt
            local off: number = math.sin(ph) * 1.5
            buffer.writef32(pbuf, pbase + ph_off, ph)
            buffer.writef32(pbuf, pbase + to_off, off)
            if sp > 0.0 then
                local ax: number = buffer.readf32(pbuf, pbase + ax_off)
                buffer.writef32(tbuf, i * ts + px, ax + off)
            end
        end
    end)
end

return M
"#;

const STAMINA_REGEN_LUAU: &str = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local dt: number = tethys.dt()
    local regen: number = 4.0 * dt
    local half_regen: number = regen * 0.5
    world:query({ "ActorStats" }, function(batch)
        local buf = batch.ActorStats.buffer
        local s: number = batch.ActorStats.stride
        local st_off: number = batch.ActorStats.offsets.stamina
        local mx_off: number = batch.ActorStats.offsets.max_stamina
        local en_off: number = batch.ActorStats.offsets.energy
        local limit: number = batch.count * s
        local s4: number = s * 4
        local limit4: number = limit - s4
        local base: number = 0
        while base <= limit4 do
            local st0: number = buffer.readf32(buf, base + st_off)
            local mx0: number = buffer.readf32(buf, base + mx_off)
            if st0 < mx0 then
                buffer.writef32(buf, base + st_off, math.min(mx0, st0 + regen))
                local en0: number = buffer.readf32(buf, base + en_off)
                buffer.writef32(buf, base + en_off, en0 + half_regen)
            end

            local b1: number = base + s
            local st1: number = buffer.readf32(buf, b1 + st_off)
            local mx1: number = buffer.readf32(buf, b1 + mx_off)
            if st1 < mx1 then
                buffer.writef32(buf, b1 + st_off, math.min(mx1, st1 + regen))
                local en1: number = buffer.readf32(buf, b1 + en_off)
                buffer.writef32(buf, b1 + en_off, en1 + half_regen)
            end

            local b2: number = b1 + s
            local st2: number = buffer.readf32(buf, b2 + st_off)
            local mx2: number = buffer.readf32(buf, b2 + mx_off)
            if st2 < mx2 then
                buffer.writef32(buf, b2 + st_off, math.min(mx2, st2 + regen))
                local en2: number = buffer.readf32(buf, b2 + en_off)
                buffer.writef32(buf, b2 + en_off, en2 + half_regen)
            end

            local b3: number = b2 + s
            local st3: number = buffer.readf32(buf, b3 + st_off)
            local mx3: number = buffer.readf32(buf, b3 + mx_off)
            if st3 < mx3 then
                buffer.writef32(buf, b3 + st_off, math.min(mx3, st3 + regen))
                local en3: number = buffer.readf32(buf, b3 + en_off)
                buffer.writef32(buf, b3 + en_off, en3 + half_regen)
            end

            base += s4
        end
        while base < limit do
            local st: number = buffer.readf32(buf, base + st_off)
            local mx: number = buffer.readf32(buf, base + mx_off)
            if st < mx then
                buffer.writef32(buf, base + st_off, math.min(mx, st + regen))
                local en: number = buffer.readf32(buf, base + en_off)
                buffer.writef32(buf, base + en_off, en + half_regen)
            end
            base += s
        end
    end)
end

return M
"#;

const RNG_AI_PULSE_LUAU: &str = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local pulse: number = tethys.rng:next_f32()
    tethys.guard("ai_pulse_unit_interval", pulse >= 0.0 and pulse < 1.0)
    world:query({ "ActorStats", "CombatFlags" }, function(batch)
        local sbuf = batch.ActorStats.buffer
        local ss: number = batch.ActorStats.stride
        local st_off: number = batch.ActorStats.offsets.stamina
        local r_off: number = batch.ActorStats.offsets.ai_roll
        local fbuf = batch.CombatFlags.buffer
        local fs: number = batch.CombatFlags.stride
        local a_off: number = batch.CombatFlags.offsets.alerted
        local alert_flag: number = if pulse > 0.5 then 1 else 0
        for i = 0, batch.count - 1 do
            local sbase: number = i * ss
            buffer.writef32(sbuf, sbase + r_off, pulse)
            if alert_flag == 1 then
                local st: number = buffer.readf32(sbuf, sbase + st_off)
                buffer.writef32(sbuf, sbase + st_off, math.max(10.0, st - 0.15))
            end
            buffer.writeu8(fbuf, i * fs + a_off, alert_flag)
        end
    end)
end

return M
"#;

const COLLISION_REACT_LUAU: &str = r#"
--!strict
local M = {}

function M.on_post_physics(world: World, cmd: CommandBuffer): ()
    local col = world:collisions()
    local count: number = col.count
    if count > 0 then
        local cbuf = col.buffer
        local a_off: number = col.offsets.entity_a
        local a_idx: number = buffer.readu32(cbuf, a_off)
        local a_gen: number = buffer.readu32(cbuf, a_off + 4)
        cmd:emit_audio(1, 0.0, 0.0, 0.0, a_idx, a_gen)
        world:query({ "CombatFlags" }, function(batch)
            local fbuf = batch.CombatFlags.buffer
            local h_off: number = batch.CombatFlags.offsets.hit_count
            if batch.count > 0 then
                local hits: number = buffer.readu32(fbuf, h_off)
                buffer.writeu32(fbuf, h_off, hits + count)
            end
        end)
    end
end

return M
"#;

const BOUNDS_CLAMP_LUAU: &str = r#"
--!strict
local M = {}

function M.on_post_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Transform3D" }, function(batch)
        local tbuf = batch.Transform3D.buffer
        local ts: number = batch.Transform3D.stride
        local px: number = batch.Transform3D.offsets.pos_x
        local limit: number = batch.count * ts + px
        local ts4: number = ts * 4
        local limit4: number = limit - ts4
        local off: number = px
        while off <= limit4 do
            local x0: number = buffer.readf32(tbuf, off)
            if x0 < -460.0 then
                buffer.writef32(tbuf, off, -460.0)
            elseif x0 > 460.0 then
                buffer.writef32(tbuf, off, 460.0)
            end

            local o1: number = off + ts
            local x1: number = buffer.readf32(tbuf, o1)
            if x1 < -460.0 then
                buffer.writef32(tbuf, o1, -460.0)
            elseif x1 > 460.0 then
                buffer.writef32(tbuf, o1, 460.0)
            end

            local o2: number = o1 + ts
            local x2: number = buffer.readf32(tbuf, o2)
            if x2 < -460.0 then
                buffer.writef32(tbuf, o2, -460.0)
            elseif x2 > 460.0 then
                buffer.writef32(tbuf, o2, 460.0)
            end

            local o3: number = o2 + ts
            local x3: number = buffer.readf32(tbuf, o3)
            if x3 < -460.0 then
                buffer.writef32(tbuf, o3, -460.0)
            elseif x3 > 460.0 then
                buffer.writef32(tbuf, o3, 460.0)
            end

            off += ts4
        end
        while off < limit do
            local x: number = buffer.readf32(tbuf, off)
            if x < -460.0 then
                buffer.writef32(tbuf, off, -460.0)
            elseif x > 460.0 then
                buffer.writef32(tbuf, off, 460.0)
            end
            off += ts
        end
    end)
end

return M
"#;

fn build_bench_scene_500() -> (SimWorld, ScriptRuntime) {
    let mut static_b = StaticColliderSet2D::builder();
    // Main floor for settled sleeping props + elevated deck for active bodies & kinematic actors.
    static_b.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(500.0, 0.5));
    static_b.add_cuboid(Vec2::new(0.0, 20.0), Vec2::new(120.0, 0.5));
    static_b.add_cuboid(Vec2::new(-120.0, 25.0), Vec2::new(0.5, 6.0));
    static_b.add_cuboid(Vec2::new(120.0, 25.0), Vec2::new(0.5, 6.0));
    let static_set = static_b.build_arc().unwrap();

    let mut sim = SimWorldBuilder::new()
        .seed(0x5C01_0500)
        .clock(SimClock::HZ_60)
        .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
        .static_colliders(StaticColliders::from(static_set))
        .checkpoint_slots(2)
        .build_unsealed()
        .unwrap();
    register_script_events(sim.world_mut()).unwrap();

    let schema = ComponentSchemaFile::from_json_str(BENCH_SCHEMA_JSON).unwrap();
    schema.stage_into_world(sim.world_mut()).unwrap();
    sim.seal().unwrap();

    let cfg = ScriptVmConfig {
        guards_enabled: false,
        ..ScriptVmConfig::default()
    };
    let mut runtime = ScriptRuntime::from_sealed_world(sim.world(), Some(&schema), cfg).unwrap();

    let stats_layout = runtime.catalog().by_name("ActorStats").unwrap().clone();
    let patrol_layout = runtime.catalog().by_name("PatrolState").unwrap().clone();
    let flags_layout = runtime.catalog().by_name("CombatFlags").unwrap().clone();
    let stamina_off = stats_layout.field("stamina").unwrap().offset;
    let speed_off = patrol_layout.field("speed").unwrap().offset;
    let anchor_off = patrol_layout.field("anchor_x").unwrap().offset;
    let mut full_stats_bytes = stats_layout.default_bytes.clone();
    full_stats_bytes[stamina_off..stamina_off + 4].copy_from_slice(&100.0_f32.to_le_bytes());

    // 500 live ECS entities (all 500 owning Transform3D + ActorStats and participating in Luau
    // `world:query` calls every tick) mirroring `sim_throughput_bench.rs` active/sleeping setup:
    // - 4 kinematic CharacterController2D actors on the elevated deck (ActorStats + PatrolState + CombatFlags)
    // - 8 kinematic platforms on the elevated deck (RigidBody + Collider + ActorStats + PatrolState + CombatFlags)
    // - 8 Luau-driven patrolling aerial beacons on the elevated deck (Transform3D + ActorStats + PatrolState + CombatFlags)
    // - 20 active dynamic combat actors on the elevated deck (RigidBody + Collider + ActorStats + CombatFlags)
    // - 460 sleeping dynamic props settled on the main floor (Transform3D + RigidBody + Collider + ActorStats)
    for i in 0..ENTITY_COUNT {
        let e = sim.world_mut().spawn();
        let mut patrol_bytes = patrol_layout.default_bytes.clone();

        if i < 4 {
            let x = -100.0 + (i as f32) * 4.0;
            let mut ctrl = CharacterController2D::default();
            ctrl.set_desired_translation(Vec2::new(0.0, -0.02));
            sim.world_mut()
                .insert(e, Transform3D::from_translation(Vec3::new(x, 21.01, 0.0)))
                .unwrap();
            sim.world_mut()
                .insert(e, RigidBody::kinematic_position())
                .unwrap();
            sim.world_mut()
                .insert(e, Collider::cuboid_2d(0.35, 0.5))
                .unwrap();
            sim.world_mut().insert(e, ctrl).unwrap();
            patrol_bytes[anchor_off..anchor_off + 4].copy_from_slice(&x.to_le_bytes());
            sim.world_mut()
                .insert_raw(e, stats_layout.id, &stats_layout.default_bytes)
                .unwrap();
            sim.world_mut()
                .insert_raw(e, patrol_layout.id, &patrol_bytes)
                .unwrap();
            sim.world_mut()
                .insert_raw(e, flags_layout.id, &flags_layout.default_bytes)
                .unwrap();
        } else if i < 12 {
            let k = (i - 4) as f32;
            let x = -80.0 + k * 5.0;
            sim.world_mut()
                .insert(e, Transform3D::from_translation(Vec3::new(x, 24.0, 0.0)))
                .unwrap();
            sim.world_mut()
                .insert(e, RigidBody::kinematic_position())
                .unwrap();
            sim.world_mut()
                .insert(e, Collider::cuboid_2d(0.4, 0.2))
                .unwrap();
            patrol_bytes[anchor_off..anchor_off + 4].copy_from_slice(&x.to_le_bytes());
            sim.world_mut()
                .insert_raw(e, stats_layout.id, &stats_layout.default_bytes)
                .unwrap();
            sim.world_mut()
                .insert_raw(e, patrol_layout.id, &patrol_bytes)
                .unwrap();
            sim.world_mut()
                .insert_raw(e, flags_layout.id, &flags_layout.default_bytes)
                .unwrap();
        } else if i < 20 {
            let k = (i - 4) as f32;
            let x = -80.0 + k * 5.0;
            sim.world_mut()
                .insert(e, Transform3D::from_translation(Vec3::new(x, 26.0, 0.0)))
                .unwrap();
            patrol_bytes[speed_off..speed_off + 4].copy_from_slice(&1.5_f32.to_le_bytes());
            patrol_bytes[anchor_off..anchor_off + 4].copy_from_slice(&x.to_le_bytes());
            sim.world_mut()
                .insert_raw(e, stats_layout.id, &stats_layout.default_bytes)
                .unwrap();
            sim.world_mut()
                .insert_raw(e, patrol_layout.id, &patrol_bytes)
                .unwrap();
            sim.world_mut()
                .insert_raw(e, flags_layout.id, &flags_layout.default_bytes)
                .unwrap();
        } else if i < 40 {
            let k = (i - 20) as f32;
            let x = -60.0 + k * 4.0;
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(
                        x,
                        21.2 + ((i % 4) as f32) * 0.25,
                        0.0,
                    )),
                )
                .unwrap();
            sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
            sim.world_mut()
                .insert(e, Collider::ball(0.3).with_restitution(0.95))
                .unwrap();
            sim.world_mut()
                .insert_raw(e, stats_layout.id, &stats_layout.default_bytes)
                .unwrap();
            sim.world_mut()
                .insert_raw(e, flags_layout.id, &flags_layout.default_bytes)
                .unwrap();
        } else {
            let k = (i - 40) as f32;
            let x = -440.0 + k * 1.9;
            sim.world_mut()
                .insert(e, Transform3D::from_translation(Vec3::new(x, 0.4, 0.0)))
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
            sim.world_mut()
                .insert_raw(e, stats_layout.id, &full_stats_bytes)
                .unwrap();
        }
    }

    runtime
        .load_script(
            "patrol_motion.luau",
            ScriptPhase::PrePhysics,
            PATROL_MOTION_LUAU,
        )
        .unwrap();
    runtime
        .load_script(
            "stamina_regen.luau",
            ScriptPhase::PrePhysics,
            STAMINA_REGEN_LUAU,
        )
        .unwrap();
    runtime
        .load_script(
            "rng_ai_pulse.luau",
            ScriptPhase::PrePhysics,
            RNG_AI_PULSE_LUAU,
        )
        .unwrap();
    runtime
        .load_script(
            "collision_react.luau",
            ScriptPhase::PostPhysics,
            COLLISION_REACT_LUAU,
        )
        .unwrap();
    runtime
        .load_script(
            "bounds_clamp.luau",
            ScriptPhase::PostPhysics,
            BOUNDS_CLAMP_LUAU,
        )
        .unwrap();

    // Warm up Rapier islands and BatchBufferCache allocations.
    for _ in 0..30 {
        runtime.step_sim_world(&mut sim).unwrap();
    }
    runtime.clear_audio_cmds();

    (sim, runtime)
}

fn bench_script_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("script_throughput");
    group.throughput(Throughput::Elements(1));

    // 1. 500 entities × 5 `--!strict` Luau systems + Rapier 2D physics
    let (mut sim, mut runtime) = build_bench_scene_500();
    group.bench_function("script_500_entities_5_luau_systems_rapier_2d", |b| {
        b.iter(|| {
            let tick = runtime.step_sim_world(&mut sim).unwrap();
            runtime.clear_audio_cmds();
            black_box(tick)
        });
    });

    // 2. Hot-reload latency (target: <= 5 ms)
    let reload_v1 = STAMINA_REGEN_LUAU;
    let reload_v2 = STAMINA_REGEN_LUAU.replace("4.0", "6.0");
    let mut toggle = false;
    group.bench_function("script_hot_reload_latency", |b| {
        b.iter(|| {
            toggle = !toggle;
            let src = if toggle { &reload_v2 } else { reload_v1 };
            black_box(runtime.hot_reload("stamina_regen.luau", src).unwrap())
        });
    });

    // 3. Static validation latency (target: < 10 ms)
    let catalog = runtime.catalog().clone();
    let val_cfg = ValidatorConfig::default();
    group.bench_function("script_static_validate_latency", |b| {
        b.iter(|| {
            black_box(
                validate_script(
                    "patrol_motion.luau",
                    PATROL_MOTION_LUAU,
                    Some(&catalog),
                    &val_cfg,
                )
                .unwrap(),
            )
        });
    });

    // 4. Deterministic fuel cutoff latency (nested pcall infinite loop, target: < 2 ms)
    let (mut fuel_sim, mut fuel_rt) = build_bench_scene_500();
    let pcall_inf_src = r#"
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
    while true do pcall(function() while true do end end) end
end

return M
"#;
    fuel_rt
        .hot_reload("patrol_motion.luau", pcall_inf_src)
        .unwrap();
    group.bench_function("script_fuel_cutoff_latency", |b| {
        b.iter(|| {
            let err = fuel_rt.run_pre_physics(fuel_sim.world_mut()).unwrap_err();
            black_box(err)
        });
    });

    group.finish();
}

criterion_group!(benches, bench_script_throughput);
criterion_main!(benches);
