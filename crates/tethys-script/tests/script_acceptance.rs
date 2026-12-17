//! End-to-end acceptance and adversarial hardening suite for `tethys-script` (Issue #6 / T-06).
//!
//! Covers:
//! - AC-1: Deterministic fuel metering, uncatchable nested `pcall`/`xpcall` cutoff (`< 2 ms`),
//!   and allocation-heavy builtin metering (`string.rep`, `buffer.create`).
//! - AC-2: Static validation negative & bypass suite (`< 10 ms`), runtime recursive `table.freeze`,
//!   and address-free `tostring` / `string.format("%*", ...)` formatting.
//! - AC-3: Atomic hot-reload (`<= 5 ms`), zero ECS state loss, and rollback on invalid reload.
//! - AC-5: Transactional rollback on aborted system / late commit failure, re-entrant query
//!   rejection, float (`-0.0`, non-canonical NaN) / `bool` canonicalization & dirty-page hygiene,
//!   stale-tail zeroing across ticks and rollback, and 200-tick rollback + 16-thread `rayon`
//!   determinism parity.

use std::collections::BTreeMap;

use rayon::prelude::*;
use tethys_core::math::{Vec2, Vec3};
use tethys_ecs::ComponentId;
use tethys_script::{
    CANONICAL_F32_NAN_BITS, CANONICAL_F64_NAN_BITS, ComponentCatalog, ComponentOverrideMap,
    ComponentSchemaFile, DEFAULT_FUEL_BUDGET, ScriptError, ScriptFuelExhausted, ScriptPhase,
    ScriptRuntime, ScriptVmConfig, ValidatorConfig, register_script_events, validate_script,
};
use tethys_sim::{
    Collider, CollisionEvent, CollisionEventFlags, CollisionEventKind, PhysicsPlane, RigidBody,
    RigidBodyFlags, SimClock, SimWorld, SimWorldBuilder, StaticColliderSet2D, StaticColliders,
    Transform3D, WorldProfileConfig,
};

const ACCEPTANCE_SCHEMA_JSON: &str = r#"{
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
        "FloatCanonProbe": {
            "fields": [
                { "name": "flag", "type": "bool", "default": false },
                { "name": "f32_a", "type": "f32", "default": 0.0 },
                { "name": "f32_b", "type": "f32", "default": 0.0 },
                { "name": "f64_a", "type": "f64", "default": 0.0 },
                { "name": "f64_b", "type": "f64", "default": 0.0 }
            ]
        },
        "PatrolState": {
            "fields": [
                { "name": "phase", "type": "f32", "default": 0.0 },
                { "name": "speed", "type": "f32", "default": 1.5 },
                { "name": "anchor_x", "type": "f32", "default": 0.0 },
                { "name": "amplitude", "type": "f32", "default": 2.0 }
            ]
        },
        "PlayerState": {
            "fields": [
                { "name": "jump_speed", "type": "f32", "default": 6.0 },
                { "name": "grounded", "type": "bool", "default": true },
                { "name": "score", "type": "u32", "default": 0 }
            ]
        }
    }
}"#;

fn build_sim_and_runtime(seed: u64, config: ScriptVmConfig) -> (SimWorld, ScriptRuntime) {
    let mut static_b = StaticColliderSet2D::builder();
    static_b.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(200.0, 0.5));
    static_b.add_cuboid(Vec2::new(-80.0, 10.0), Vec2::new(0.5, 20.0));
    static_b.add_cuboid(Vec2::new(80.0, 10.0), Vec2::new(0.5, 20.0));
    let static_set = static_b.build_arc().unwrap();

    let mut sim = SimWorldBuilder::new()
        .seed(seed)
        .clock(SimClock::HZ_60)
        .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
        .static_colliders(StaticColliders::from(static_set))
        .checkpoint_slots(16)
        .build_unsealed()
        .unwrap();
    register_script_events(sim.world_mut()).unwrap();
    let schema = ComponentSchemaFile::from_json_str(ACCEPTANCE_SCHEMA_JSON).unwrap();
    schema.stage_into_world(sim.world_mut()).unwrap();
    sim.seal().unwrap();

    let runtime = ScriptRuntime::from_sealed_world(sim.world(), Some(&schema), config).unwrap();
    (sim, runtime)
}

fn default_bytes_for(runtime: &ScriptRuntime, name: &str) -> (ComponentId, Vec<u8>) {
    let layout = runtime.catalog().by_name(name).unwrap();
    (layout.id, layout.default_bytes.clone())
}

// ============================================================================
// AC-1: Fuel Metering & Uncatchable Nested `pcall`/`xpcall` Cutoff (< 2 ms)
// ============================================================================

#[test]
#[allow(clippy::disallowed_types)]
fn ac1_infinite_loop_aborts_under_2ms_and_recovers() {
    let (mut sim, mut runtime) = build_sim_and_runtime(0xAC01_0001, ScriptVmConfig::default());
    let e = sim.world_mut().spawn();
    sim.world_mut().insert(e, Transform3D::default()).unwrap();

    let inf_src = concat!(
        "--!strict\n",
        "local M = {}\n",
        "function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()\n",
        "    while true do end\n",
        "end\n",
        "return M\n",
    );
    runtime
        .load_script("inf_loop.luau", ScriptPhase::PrePhysics, inf_src)
        .unwrap();

    // Warm up VM dispatch path once so one-time OS/allocator jitter does not skew timing.
    let warmup_err = runtime.run_pre_physics(sim.world_mut()).unwrap_err();
    assert!(matches!(warmup_err, ScriptError::FuelExhausted(_)));

    let start = std::time::Instant::now();
    let err = runtime.run_pre_physics(sim.world_mut()).unwrap_err();
    let elapsed = start.elapsed();

    match err {
        ScriptError::FuelExhausted(ScriptFuelExhausted {
            script,
            line,
            budget,
        }) => {
            assert_eq!(script, "inf_loop.luau");
            assert!(
                line > 0,
                "expected positive 1-based line number, got {line}"
            );
            assert_eq!(line, 4);
            assert_eq!(budget, DEFAULT_FUEL_BUDGET);
        }
        other => panic!("expected FuelExhausted, got {other:?}"),
    }

    // In release builds assert the strict < 2 ms SLA; in unoptimized debug builds the Rust
    // interrupt thunk is unoptimized so allow a generous ceiling while still proving rapid cutoff.
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed < std::time::Duration::from_millis(2),
        "infinite loop cutoff took {:?} (expected < 2 ms)",
        elapsed
    );
    #[cfg(debug_assertions)]
    assert!(
        elapsed < std::time::Duration::from_millis(25),
        "infinite loop cutoff in debug took {:?} (expected < 25 ms)",
        elapsed
    );

    // Hot-reload to a healthy script and verify the VM recovers cleanly on the next tick.
    let healthy_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Transform3D" }, function(batch)
        local buf = batch.Transform3D.buffer
        local px: number = batch.Transform3D.offsets.pos_x
        for i = 0, batch.count - 1 do
            buffer.writef32(buf, i * batch.Transform3D.stride + px, 7.5)
        end
    end)
end

return M
"#;
    runtime.hot_reload("inf_loop.luau", healthy_src).unwrap();
    runtime.step_sim_world(&mut sim).unwrap();
    assert_eq!(
        sim.world().get::<Transform3D>(e).unwrap().unwrap().pos[0],
        7.5
    );
}

#[test]
#[allow(clippy::disallowed_types)]
fn ac1_nested_pcall_infinite_loop_aborts_under_2ms_with_zero_mutation() {
    let (mut sim, mut runtime) = build_sim_and_runtime(0xAC01_0002, ScriptVmConfig::default());
    let (player_id, player_bytes) = default_bytes_for(&runtime, "PlayerState");
    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert(e, Transform3D::from_translation(Vec3::new(1.0, 2.0, 0.0)))
        .unwrap();
    sim.world_mut()
        .insert_raw(e, player_id, &player_bytes)
        .unwrap();

    let hash_before = sim.state_hash();
    let rng_before = sim.world().rng_state();

    // 1. Nested `pcall` infinite-loop adversarial payload.
    let pcall_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local _r: number = tethys.rng:next_f32()
    tethys.guard("should_not_commit", true)
    world:query({ "Transform3D" }, function(batch)
        buffer.writef32(batch.Transform3D.buffer, 0, 999.0)
    end)
    cmd:emit_audio(1, 0.0, 0.0, 0.0)
    while true do pcall(function() while true do end end) end
end

return M
"#;
    runtime
        .load_script("pcall_dos.luau", ScriptPhase::PrePhysics, pcall_src)
        .unwrap();

    // Warm up once, then measure.
    let _ = runtime.run_pre_physics(sim.world_mut()).unwrap_err();
    let t0 = std::time::Instant::now();
    let err_pcall = runtime.run_pre_physics(sim.world_mut()).unwrap_err();
    let elapsed_pcall = t0.elapsed();

    assert!(
        matches!(err_pcall, ScriptError::FuelExhausted(_)),
        "nested pcall infinite loop must return FuelExhausted, got {err_pcall:?}"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_pcall < std::time::Duration::from_millis(2),
        "nested pcall cutoff took {:?} (expected < 2 ms)",
        elapsed_pcall
    );
    #[cfg(debug_assertions)]
    assert!(
        elapsed_pcall < std::time::Duration::from_millis(25),
        "nested pcall cutoff in debug took {:?}",
        elapsed_pcall
    );

    assert_eq!(sim.state_hash(), hash_before);
    assert_eq!(sim.world().rng_state(), rng_before);
    assert!(runtime.guards().entries().is_empty());
    assert!(runtime.audio_cmds().is_empty());

    // 2. Nested `xpcall` infinite-loop adversarial payload.
    let xpcall_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local _r: number = tethys.rng:next_u32()
    tethys.guard("xpcall_should_not_commit", true)
    world:query({ "Transform3D" }, function(batch)
        buffer.writef32(batch.Transform3D.buffer, 4, -888.0)
    end)
    cmd:emit_audio(2, 1.0, 2.0, 3.0)
    while true do
        xpcall(function()
            while true do end
        end, function(_e)
            return "swallowed"
        end)
    end
end

return M
"#;
    runtime.hot_reload("pcall_dos.luau", xpcall_src).unwrap();

    let t1 = std::time::Instant::now();
    let err_xpcall = runtime.run_pre_physics(sim.world_mut()).unwrap_err();
    let elapsed_xpcall = t1.elapsed();

    assert!(
        matches!(err_xpcall, ScriptError::FuelExhausted(_)),
        "nested xpcall infinite loop must return FuelExhausted, got {err_xpcall:?}"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_xpcall < std::time::Duration::from_millis(2),
        "nested xpcall cutoff took {:?} (expected < 2 ms)",
        elapsed_xpcall
    );
    #[cfg(debug_assertions)]
    assert!(
        elapsed_xpcall < std::time::Duration::from_millis(25),
        "nested xpcall cutoff in debug took {:?}",
        elapsed_xpcall
    );

    assert_eq!(sim.state_hash(), hash_before);
    assert_eq!(sim.world().rng_state(), rng_before);
    assert!(runtime.guards().entries().is_empty());
    assert!(runtime.audio_cmds().is_empty());

    // 3. Mutual-recursion infinite-loop adversarial payloads:
    //    (a) Direct mutual recursion under `fuel_budget < LUAI_MAXCALLS * fuel_cost_per_interrupt`
    //        (Luau intentionally omits tail-call optimization and caps stack depth at 20,000 frames,
    //        so `fuel_budget = 128_000` / 8,000 `LOP_CALL` interrupts proves function-entry fuel
    //        metering aborts with `FuelExhausted` even without loop backedges).
    //    (b) Direct mutual recursion under `DEFAULT_FUEL_BUDGET` (400,000 / 25,000 interrupts)
    //        aborts deterministically at Luau's 20,000-frame stack ceiling under 2 ms with zero
    //        committed mutation.
    //    (c) `pcall`-wrapped mutual recursion (`while true do pcall(a) end`) attempting to catch
    //        stack overflow and recurse forever cannot escape fuel metering and aborts with
    //        `FuelExhausted` under 2 ms with zero committed mutation.
    let mutual_rec_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local _r: number = tethys.rng:next_f32()
    tethys.guard("mutual_recursion_should_not_commit", true)
    world:query({ "Transform3D" }, function(batch)
        buffer.writef32(batch.Transform3D.buffer, 0, 777.0)
    end)
    cmd:emit_audio(3, 4.0, 5.0, 6.0)

    local b: () -> () = function(): () end
    local function a(): ()
        return b()
    end
    b = function(): ()
        return a()
    end
    a()
end

return M
"#;
    {
        let low_fuel_cfg = ScriptVmConfig {
            fuel_budget: 128_000,
            ..ScriptVmConfig::default()
        };
        let (mut rec_sim, mut rec_rt) = build_sim_and_runtime(0xAC01_002A, low_fuel_cfg);
        let rec_e = rec_sim.world_mut().spawn();
        rec_sim
            .world_mut()
            .insert(
                rec_e,
                Transform3D::from_translation(Vec3::new(1.0, 2.0, 0.0)),
            )
            .unwrap();
        let rec_hash_before = rec_sim.state_hash();
        let rec_rng_before = rec_sim.world().rng_state();
        rec_rt
            .load_script("mutual_rec.luau", ScriptPhase::PrePhysics, mutual_rec_src)
            .unwrap();
        let _ = rec_rt.run_pre_physics(rec_sim.world_mut()).unwrap_err();

        let t2a = std::time::Instant::now();
        let err_direct_fuel = rec_rt.run_pre_physics(rec_sim.world_mut()).unwrap_err();
        let elapsed_direct_fuel = t2a.elapsed();
        assert!(
            matches!(err_direct_fuel, ScriptError::FuelExhausted(_)),
            "direct mutual recursion below LUAI_MAXCALLS must return FuelExhausted, got {err_direct_fuel:?}"
        );
        #[cfg(not(debug_assertions))]
        assert!(
            elapsed_direct_fuel < std::time::Duration::from_millis(2),
            "direct mutual-recursion fuel cutoff took {:?} (expected < 2 ms)",
            elapsed_direct_fuel
        );
        #[cfg(debug_assertions)]
        assert!(
            elapsed_direct_fuel < std::time::Duration::from_millis(25),
            "direct mutual-recursion fuel cutoff in debug took {:?}",
            elapsed_direct_fuel
        );
        assert_eq!(rec_sim.state_hash(), rec_hash_before);
        assert_eq!(rec_sim.world().rng_state(), rec_rng_before);
        assert!(rec_rt.guards().entries().is_empty());
        assert!(rec_rt.audio_cmds().is_empty());
    }

    runtime
        .hot_reload("pcall_dos.luau", mutual_rec_src)
        .unwrap();
    let _ = runtime.run_pre_physics(sim.world_mut()).unwrap_err();

    let t2 = std::time::Instant::now();
    let err_mutual = runtime.run_pre_physics(sim.world_mut()).unwrap_err();
    let elapsed_mutual = t2.elapsed();

    assert!(
        matches!(&err_mutual, ScriptError::FuelExhausted(_))
            || matches!(
                &err_mutual,
                ScriptError::RuntimeError { message, .. } if message.contains("stack overflow")
            ),
        "mutual-recursion under default budget must abort via stack overflow or FuelExhausted, got {err_mutual:?}"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_mutual < std::time::Duration::from_millis(2),
        "mutual-recursion cutoff took {:?} (expected < 2 ms)",
        elapsed_mutual
    );
    #[cfg(debug_assertions)]
    assert!(
        elapsed_mutual < std::time::Duration::from_millis(25),
        "mutual-recursion cutoff in debug took {:?}",
        elapsed_mutual
    );

    assert_eq!(sim.state_hash(), hash_before);
    assert_eq!(sim.world().rng_state(), rng_before);
    assert!(runtime.guards().entries().is_empty());
    assert!(runtime.audio_cmds().is_empty());

    let pcall_mutual_rec_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local _r: number = tethys.rng:next_u32()
    world:query({ "Transform3D" }, function(batch)
        buffer.writef32(batch.Transform3D.buffer, 4, 333.0)
    end)
    cmd:emit_audio(4, 1.0, 1.0, 1.0)

    local b: () -> () = function(): () end
    local function a(): ()
        return b()
    end
    b = function(): ()
        return a()
    end
    while true do
        pcall(a)
    end
end

return M
"#;
    runtime
        .hot_reload("pcall_dos.luau", pcall_mutual_rec_src)
        .unwrap();
    let _ = runtime.run_pre_physics(sim.world_mut()).unwrap_err();

    let t3 = std::time::Instant::now();
    let err_pcall_mutual = runtime.run_pre_physics(sim.world_mut()).unwrap_err();
    let elapsed_pcall_mutual = t3.elapsed();

    assert!(
        matches!(err_pcall_mutual, ScriptError::FuelExhausted(_)),
        "pcall-wrapped mutual-recursion infinite loop must return FuelExhausted, got {err_pcall_mutual:?}"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_pcall_mutual < std::time::Duration::from_millis(2),
        "pcall mutual-recursion cutoff took {:?} (expected < 2 ms)",
        elapsed_pcall_mutual
    );
    #[cfg(debug_assertions)]
    assert!(
        elapsed_pcall_mutual < std::time::Duration::from_millis(25),
        "pcall mutual-recursion cutoff in debug took {:?}",
        elapsed_pcall_mutual
    );

    assert_eq!(sim.state_hash(), hash_before);
    assert_eq!(sim.world().rng_state(), rng_before);
    assert!(runtime.guards().entries().is_empty());
    assert!(runtime.audio_cmds().is_empty());
}

#[test]
fn ac1_alloc_builtins_fuel_metered() {
    let (mut sim, mut runtime) = build_sim_and_runtime(0xAC01_0003, ScriptVmConfig::default());
    let hash_before = sim.state_hash();

    let rep_src = r#"
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
    local _s: string = string.rep("x", 10000000)
end

return M
"#;
    runtime
        .load_script("alloc_dos.luau", ScriptPhase::PrePhysics, rep_src)
        .unwrap();
    let err_rep = runtime.run_pre_physics(sim.world_mut()).unwrap_err();
    assert!(
        matches!(err_rep, ScriptError::FuelExhausted(_)),
        "string.rep(10M) must abort with FuelExhausted, got {err_rep:?}"
    );
    assert_eq!(sim.state_hash(), hash_before);

    let buf_src = r#"
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
    local _b = buffer.create(100000000)
end

return M
"#;
    runtime.hot_reload("alloc_dos.luau", buf_src).unwrap();
    let err_buf = runtime.run_pre_physics(sim.world_mut()).unwrap_err();
    assert!(
        matches!(err_buf, ScriptError::FuelExhausted(_)),
        "buffer.create(100M) must abort with FuelExhausted, got {err_buf:?}"
    );
    assert_eq!(sim.state_hash(), hash_before);
}

// ============================================================================
// AC-2: Static Validation Negative & Bypass Suite (< 10 ms)
// ============================================================================

#[test]
#[allow(clippy::disallowed_types)]
fn ac2_static_validation_rejects_invalid_and_bypass_scripts_under_10ms() {
    let (_sim, runtime) = build_sim_and_runtime(0xAC02_0001, ScriptVmConfig::default());
    let catalog: &ComponentCatalog = runtime.catalog();
    let cfg = ValidatorConfig::default();

    // Warm up compiler/validator once.
    let _ = validate_script(
        "warmup.luau",
        "--!strict\nlocal M = {}\nreturn M\n",
        Some(catalog),
        &cfg,
    )
    .unwrap();

    let cases: &[(&str, &str, &str)] = &[
        // Missing / forbidden strict directives
        (
            "missing_strict.luau",
            "local M = {}\nfunction M.tick() end\nreturn M\n",
            "MISSING_STRICT_DIRECTIVE",
        ),
        (
            "nonstrict.luau",
            "--!nonstrict\nlocal M = {}\nfunction M.tick() end\nreturn M\n",
            "MISSING_STRICT_DIRECTIVE",
        ),
        (
            "strict_then_nocheck.luau",
            "--!strict\n--!nocheck extra\nlocal M = {}\nfunction M.tick() end\nreturn M\n",
            "MISSING_STRICT_DIRECTIVE",
        ),
        // Mutable module-level scalar (top-level reassignment & upvalue reassignment)
        (
            "mut_scalar_top.luau",
            "--!strict\nlocal x: number = 1\nx = 2\nlocal M = {}\nreturn M\n",
            "MUTABLE_MODULE_STATE",
        ),
        (
            "mut_scalar_upvalue.luau",
            "--!strict\nlocal counter: number = 0\nlocal M = {}\nfunction M.tick() counter += 1 end\nreturn M\n",
            "MUTABLE_MODULE_STATE",
        ),
        // Mutable module-level table variants
        (
            "mut_table_field.luau",
            "--!strict\nlocal state = { hp = 10 }\nlocal M = {}\nfunction M.tick() state.hp = 5 end\nreturn M\n",
            "MUTABLE_MODULE_STATE",
        ),
        (
            "mut_table_index.luau",
            "--!strict\nlocal arr = { 1, 2 }\nlocal M = {}\nfunction M.tick() arr[1] = 9 end\nreturn M\n",
            "MUTABLE_MODULE_STATE",
        ),
        (
            "mut_table_insert.luau",
            "--!strict\nlocal arr = { 1 }\nlocal M = {}\nfunction M.tick() table.insert(arr, 2) end\nreturn M\n",
            "MUTABLE_MODULE_STATE",
        ),
        (
            "mut_table_self_method.luau",
            "--!strict\nlocal M = { n = 0 }\nfunction M:bump() self.n = 1 end\nreturn M\n",
            "MUTABLE_MODULE_STATE",
        ),
        (
            "mut_table_arg_alias.luau",
            "--!strict\nlocal M = { n = 0 }\nlocal function bump(t) t.n = 1 end\nfunction M.tick() bump(M) end\nreturn M\n",
            "MUTABLE_MODULE_STATE",
        ),
        (
            "mut_unfrozen_non_export.luau",
            "--!strict\nlocal cache = { a = 1 }\nlocal M = {}\nfunction M.tick(): number return cache.a end\nreturn M\n",
            "MUTABLE_MODULE_STATE",
        ),
        // Module-scope factory closure / IIFE & module-level buffer.create
        (
            "mut_factory_iife.luau",
            "--!strict\nlocal next_id = (function() local n = 0; return function() n += 1; return n end end)()\nlocal M = {}\nfunction M.tick(): number return next_id() end\nreturn M\n",
            "MUTABLE_MODULE_STATE",
        ),
        (
            "mut_module_buffer.luau",
            "--!strict\nlocal scratch = buffer.create(16)\nlocal M = {}\nfunction M.tick(): number return buffer.len(scratch) end\nreturn M\n",
            "MUTABLE_MODULE_STATE",
        ),
        // Global assignment & undeclared global read
        (
            "global_assign.luau",
            "--!strict\nlocal M = {}\nfunction M.tick() g = 1 end\nreturn M\n",
            "GLOBAL_ASSIGNMENT",
        ),
        (
            "undeclared_global_read.luau",
            "--!strict\nlocal M = {}\nfunction M.tick(): number return mystery_global end\nreturn M\n",
            "UNDECLARED_GLOBAL",
        ),
        // Forbidden sandbox globals & APIs
        (
            "forbid_coroutine.luau",
            "--!strict\nlocal M = {}\nfunction M.tick() local _c = coroutine.create(function() end) end\nreturn M\n",
            "FORBIDDEN_API",
        ),
        (
            "forbid_setmetatable.luau",
            "--!strict\nlocal M = {}\nfunction M.tick() local _t = setmetatable({}, {}) end\nreturn M\n",
            "FORBIDDEN_GLOBAL",
        ),
        (
            "forbid_getmetatable.luau",
            "--!strict\nlocal M = {}\nfunction M.tick() local _m = getmetatable({}) end\nreturn M\n",
            "FORBIDDEN_GLOBAL",
        ),
        (
            "forbid_rawequal.luau",
            "--!strict\nlocal M = {}\nfunction M.tick() local _b = rawequal(1, 1) end\nreturn M\n",
            "FORBIDDEN_GLOBAL",
        ),
        (
            "forbid_rawset.luau",
            "--!strict\nlocal M = {}\nfunction M.tick() rawset({}, 'a', 1) end\nreturn M\n",
            "FORBIDDEN_GLOBAL",
        ),
        (
            "forbid_os_clock.luau",
            "--!strict\nlocal M = {}\nfunction M.tick(): number return os.clock() end\nreturn M\n",
            "FORBIDDEN_API",
        ),
        (
            "forbid_os_time.luau",
            "--!strict\nlocal M = {}\nfunction M.tick(): number return os.time() end\nreturn M\n",
            "FORBIDDEN_API",
        ),
        (
            "forbid_math_random.luau",
            "--!strict\nlocal M = {}\nfunction M.tick(): number return math.random() end\nreturn M\n",
            "FORBIDDEN_API",
        ),
        (
            "forbid_math_random_alias.luau",
            "--!strict\nlocal function id(x) return x end\nlocal M = {}\nfunction M.tick(): number return id(math).random() end\nreturn M\n",
            "FORBIDDEN_API",
        ),
        (
            "forbid_io_open.luau",
            "--!strict\nlocal M = {}\nfunction M.tick() local _f = io.open('a', 'r') end\nreturn M\n",
            "FORBIDDEN_API",
        ),
        (
            "forbid_debug_info.luau",
            "--!strict\nlocal M = {}\nfunction M.tick() local _i = debug.info(1, 'l') end\nreturn M\n",
            "FORBIDDEN_API",
        ),
        // `--!strict` type mismatches
        (
            "type_mismatch_local.luau",
            "--!strict\nlocal M = {}\nfunction M.tick() local x: number = \"oops\" local _y = x end\nreturn M\n",
            "TYPE_MISMATCH",
        ),
        (
            "type_mismatch_return.luau",
            "--!strict\nlocal M = {}\nfunction M.tick(): number return \"bad\" end\nreturn M\n",
            "TYPE_MISMATCH",
        ),
        (
            "type_mismatch_arith.luau",
            "--!strict\nlocal M = {}\nfunction M.tick(): number return 1 + \"a\" end\nreturn M\n",
            "TYPE_MISMATCH",
        ),
        // Unsupported grammar construct
        (
            "unsupported_generic.luau",
            "--!strict\nlocal M = {}\nfunction f<T>(x: T): T return x end\nreturn M\n",
            "UNSUPPORTED_SYNTAX",
        ),
        // Unknown component in world:query
        (
            "unknown_component.luau",
            "--!strict\nlocal M = {}\nfunction M.tick(world: World) world:query({ \"DoesNotExist\" }, function(_b) end) end\nreturn M\n",
            "UNKNOWN_COMPONENT",
        ),
    ];

    for &(name, src, expected_code) in cases {
        let start = std::time::Instant::now();
        let res = validate_script(name, src, Some(catalog), &cfg);
        let elapsed = start.elapsed();

        assert!(
            elapsed < std::time::Duration::from_millis(10),
            "validation of '{name}' took {:?} (expected < 10 ms)",
            elapsed
        );

        match res {
            Err(ScriptError::StaticValidationFailed { diagnostics }) => {
                assert!(
                    !diagnostics.is_empty(),
                    "expected non-empty diagnostics for '{name}'"
                );
                assert!(
                    diagnostics.iter().any(|d| d.code == expected_code),
                    "expected diagnostic code '{expected_code}' for '{name}', got: {diagnostics:?}"
                );
            }
            other => panic!("expected StaticValidationFailed for '{name}', got {other:?}"),
        }
    }
}

#[test]
fn ac2_runtime_table_freeze_and_address_free_formatting() {
    let (mut sim, mut runtime) = build_sim_and_runtime(0xAC02_0002, ScriptVmConfig::default());

    let src = r#"
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
    assert(table.isfrozen(M), "exported module table must be frozen at runtime")

    local s1: string = tostring({})
    local s2: string = string.format("%*", {})
    assert(s1 == "<table>", "tostring({}) must return <table>")
    assert(s2 == "<table>", "string.format('%*', {}) must return <table>")
    assert(string.find(s1, "0x", 1, true) == nil)
    assert(string.find(s2, "0x", 1, true) == nil)
    tethys.guard("freeze_and_format_ok", true)
end

return M
"#;

    runtime
        .load_script("freeze_fmt.luau", ScriptPhase::PrePhysics, src)
        .unwrap();
    runtime.step_sim_world(&mut sim).unwrap();
    assert_eq!(runtime.guards().entries().len(), 1);
    assert!(runtime.guards().entries()[0].passed);

    // Also verify runtime recursive `table.freeze` defense-in-depth on nested module tables.
    let nested_src = "--!strict\nlocal M = { nested = { k = 1 } }\nreturn M\n";
    let bytecode = runtime
        .vm()
        .compile_bytecode("nested_freeze.luau", nested_src)
        .unwrap();
    let module_tbl = runtime
        .vm_mut()
        .load_module_bytecode("nested_freeze.luau", &bytecode)
        .unwrap();
    assert!(
        module_tbl.is_readonly(),
        "exported module table must be readonly/frozen"
    );
    let nested_tbl: mlua::Table = module_tbl.get("nested").unwrap();
    assert!(
        nested_tbl.is_readonly(),
        "nested module table must be recursively frozen at runtime"
    );
    assert!(
        nested_tbl.set("k", 2).is_err(),
        "mutating frozen nested module table at runtime must fail"
    );
}

// ============================================================================
// AC-3: Hot-Reload (<= 5 ms, Zero ECS State Loss & Atomic Rollback)
// ============================================================================

#[test]
#[allow(clippy::disallowed_types)]
fn ac3_hot_reload_under_5ms_preserves_ecs_state_and_applies_new_behavior() {
    let (mut sim, mut runtime) = build_sim_and_runtime(0xAC03_0001, ScriptVmConfig::default());
    let (player_id, mut player_bytes) = default_bytes_for(&runtime, "PlayerState");
    let player_layout = runtime.catalog().by_id(player_id).unwrap().clone();
    let score_off = player_layout.field("score").unwrap().offset;
    let jump_off = player_layout.field("jump_speed").unwrap().offset;
    player_bytes[score_off..score_off + 4].copy_from_slice(&42u32.to_le_bytes());

    let player = sim.world_mut().spawn();
    sim.world_mut()
        .insert(
            player,
            Transform3D::from_translation(Vec3::new(0.0, 1.0, 0.0)),
        )
        .unwrap();
    sim.world_mut()
        .insert_raw(player, player_id, &player_bytes)
        .unwrap();

    let v1_src = r#"
--!strict
local JUMP_BOOST: number = 6.0
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Transform3D", "PlayerState" }, function(batch)
        local tbuf = batch.Transform3D.buffer
        local ts: number = batch.Transform3D.stride
        local py: number = batch.Transform3D.offsets.pos_y
        local pbuf = batch.PlayerState.buffer
        local ps: number = batch.PlayerState.stride
        local j_off: number = batch.PlayerState.offsets.jump_speed
        local s_off: number = batch.PlayerState.offsets.score
        for i = 0, batch.count - 1 do
            local y: number = buffer.readf32(tbuf, i * ts + py)
            buffer.writef32(tbuf, i * ts + py, y + JUMP_BOOST * tethys.dt())
            buffer.writef32(pbuf, i * ps + j_off, JUMP_BOOST)
            local sc: number = buffer.readu32(pbuf, i * ps + s_off)
            buffer.writeu32(pbuf, i * ps + s_off, sc + 1)
        end
    end)
end

return M
"#;
    runtime
        .load_script("player_move.luau", ScriptPhase::PrePhysics, v1_src)
        .unwrap();

    for _ in 0..10 {
        runtime.step_sim_world(&mut sim).unwrap();
    }

    let y_before_reload = sim.world().get::<Transform3D>(player).unwrap().unwrap().pos[1];
    let raw_before = sim.world().get_raw(player, player_id).unwrap().unwrap();
    let score_before = u32::from_le_bytes(raw_before[score_off..score_off + 4].try_into().unwrap());
    assert_eq!(score_before, 52);

    let hash_before = sim.state_hash();

    // Hot-reload movement script changing JUMP_BOOST from 6.0 -> 18.0.
    let v2_src = v1_src.replace("6.0", "18.0");
    let t0 = std::time::Instant::now();
    runtime.hot_reload("player_move.luau", &v2_src).unwrap();
    let reload_elapsed = t0.elapsed();

    #[cfg(not(debug_assertions))]
    assert!(
        reload_elapsed <= std::time::Duration::from_millis(5),
        "hot_reload took {:?} (expected <= 5 ms)",
        reload_elapsed
    );
    #[cfg(debug_assertions)]
    assert!(
        reload_elapsed <= std::time::Duration::from_millis(25),
        "hot_reload in debug took {:?}",
        reload_elapsed
    );
    assert_eq!(
        sim.state_hash(),
        hash_before,
        "hot_reload must not mutate SimWorld ECS state"
    );

    // Step 1 tick: new jump speed (18.0) applies while pre-reload score (52 -> 53) is preserved.
    runtime.step_sim_world(&mut sim).unwrap();
    let y_after_v2 = sim.world().get::<Transform3D>(player).unwrap().unwrap().pos[1];
    let dt = SimClock::HZ_60.dt_secs_f32().unwrap();
    assert!(
        ((y_after_v2 - y_before_reload) - 18.0 * dt).abs() < 1e-4,
        "expected delta {}, got {}",
        18.0 * dt,
        y_after_v2 - y_before_reload
    );
    let raw_after_v2 = sim.world().get_raw(player, player_id).unwrap().unwrap();
    let score_after_v2 =
        u32::from_le_bytes(raw_after_v2[score_off..score_off + 4].try_into().unwrap());
    let jump_after_v2 =
        f32::from_le_bytes(raw_after_v2[jump_off..jump_off + 4].try_into().unwrap());
    assert_eq!(score_after_v2, 53);
    assert_eq!(jump_after_v2, 18.0);

    // Attempt broken hot-reload (type error + mutable module state) -> Err, hash unchanged, v2 still live.
    let hash_before_broken = sim.state_hash();
    let broken_type_src = "--!strict\nlocal M = {}\nfunction M.on_pre_physics() local x: number = \"bad\" local _y = x end\nreturn M\n";
    assert!(matches!(
        runtime
            .hot_reload("player_move.luau", broken_type_src)
            .unwrap_err(),
        ScriptError::StaticValidationFailed { .. }
    ));
    let broken_mut_src = "--!strict\nlocal c: number = 0\nlocal M = {}\nfunction M.on_pre_physics() c += 1 end\nreturn M\n";
    assert!(matches!(
        runtime
            .hot_reload("player_move.luau", broken_mut_src)
            .unwrap_err(),
        ScriptError::StaticValidationFailed { .. }
    ));
    assert_eq!(sim.state_hash(), hash_before_broken);

    // Stepping 1 more tick continues executing the previously valid v2 script (`+18.0 * dt`).
    runtime.step_sim_world(&mut sim).unwrap();
    let y_after_broken = sim.world().get::<Transform3D>(player).unwrap().unwrap().pos[1];
    assert!(
        ((y_after_broken - y_after_v2) - 18.0 * dt).abs() < 1e-4,
        "v2 script must remain active after rejected hot-reload"
    );
    let raw_after_broken = sim.world().get_raw(player, player_id).unwrap().unwrap();
    let score_after_broken = u32::from_le_bytes(
        raw_after_broken[score_off..score_off + 4]
            .try_into()
            .unwrap(),
    );
    assert_eq!(score_after_broken, 54);
}

// ============================================================================
// AC-5: Transactional Rollback, Reentrancy, Float Canonicalization,
//       Stale-Tail Zeroing, Rollback & 16-Thread Rayon Parity
// ============================================================================

#[test]
fn ac5_aborted_system_after_rng_and_batch_write_preserves_state_hash() {
    let seed = 0xAC05_0001;
    let (mut sim_control, _rt_control) = build_sim_and_runtime(seed, ScriptVmConfig::default());
    let (mut sim_aborted, mut rt_aborted) = build_sim_and_runtime(seed, ScriptVmConfig::default());

    let (player_id, player_bytes) = default_bytes_for(&rt_aborted, "PlayerState");

    let e_ctrl = sim_control.world_mut().spawn();
    sim_control
        .world_mut()
        .insert(
            e_ctrl,
            Transform3D::from_translation(Vec3::new(3.0, 4.0, 0.0)),
        )
        .unwrap();
    sim_control
        .world_mut()
        .insert_raw(e_ctrl, player_id, &player_bytes)
        .unwrap();
    let victim_ctrl = sim_control.world_mut().spawn();
    sim_control
        .world_mut()
        .insert(victim_ctrl, Transform3D::default())
        .unwrap();

    let e_abort = sim_aborted.world_mut().spawn();
    sim_aborted
        .world_mut()
        .insert(
            e_abort,
            Transform3D::from_translation(Vec3::new(3.0, 4.0, 0.0)),
        )
        .unwrap();
    sim_aborted
        .world_mut()
        .insert_raw(e_abort, player_id, &player_bytes)
        .unwrap();
    let victim_abort = sim_aborted.world_mut().spawn();
    sim_aborted
        .world_mut()
        .insert(victim_abort, Transform3D::default())
        .unwrap();

    assert_eq!(sim_aborted.state_hash(), sim_control.state_hash());

    // 1. Mutate RNG, Transform3D, dynamic POD PlayerState, guard, audio, despawn, then exhaust fuel.
    rt_aborted.set_fuel_budget(4_096);
    let fuel_abort_src = format!(
        r#"
--!strict
local M = {{}}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local r: number = tethys.rng:next_f32()
    tethys.guard("aborted_guard", r >= 0.0, {{ r = r }})
    world:query({{ "Transform3D", "PlayerState" }}, function(batch)
        buffer.writef32(batch.Transform3D.buffer, 0, 1234.0)
        buffer.writeu32(batch.PlayerState.buffer, batch.PlayerState.offsets.score, 999)
    end)
    cmd:emit_audio(5, {{ 1.0, 2.0, 3.0 }})
    cmd:despawn({}, {})
    while true do end
end

return M
"#,
        victim_abort.index, victim_abort.generation
    );
    rt_aborted
        .load_script("abort_tx.luau", ScriptPhase::PrePhysics, &fuel_abort_src)
        .unwrap();

    let err = rt_aborted
        .run_pre_physics(sim_aborted.world_mut())
        .unwrap_err();
    assert!(
        matches!(err, ScriptError::FuelExhausted(_)),
        "expected FuelExhausted, got {err:?}"
    );
    assert_eq!(sim_aborted.state_hash(), sim_control.state_hash());
    assert_eq!(
        sim_aborted.world().rng_state(),
        sim_control.world().rng_state()
    );
    assert!(rt_aborted.guards().entries().is_empty());
    assert!(rt_aborted.audio_cmds().is_empty());
    assert!(sim_aborted.world().is_alive(victim_abort));

    // 2. Late commit failure (`cmd:spawn("NonExistentPrefab")`) after RNG + batch mutation.
    rt_aborted.set_fuel_budget(DEFAULT_FUEL_BUDGET);
    let late_fail_src = format!(
        r#"
--!strict
local M = {{}}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local _r: number = tethys.rng:next_f32()
    tethys.guard("late_fail_guard", true)
    world:query({{ "Transform3D", "PlayerState" }}, function(batch)
        buffer.writef32(batch.Transform3D.buffer, 4, -555.0)
        buffer.writeu32(batch.PlayerState.buffer, batch.PlayerState.offsets.score, 777)
    end)
    cmd:emit_audio(8, 1.0, 2.0, 3.0)
    cmd:despawn({}, {})
    cmd:spawn("NonExistentPrefab")
end

return M
"#,
        victim_abort.index, victim_abort.generation
    );
    rt_aborted
        .hot_reload("abort_tx.luau", &late_fail_src)
        .unwrap();

    let late_err = rt_aborted
        .run_pre_physics(sim_aborted.world_mut())
        .unwrap_err();
    assert!(matches!(late_err, ScriptError::RuntimeError { .. }));
    assert_eq!(sim_aborted.state_hash(), sim_control.state_hash());
    assert_eq!(
        sim_aborted.world().rng_state(),
        sim_control.world().rng_state()
    );
    assert!(rt_aborted.guards().entries().is_empty());
    assert!(rt_aborted.audio_cmds().is_empty());
    assert!(sim_aborted.world().is_alive(victim_abort));
}

#[test]
fn ac5_reentrant_query_rejected_and_vm_recovers() {
    let (mut sim, mut runtime) = build_sim_and_runtime(0xAC05_0002, ScriptVmConfig::default());
    let e = sim.world_mut().spawn();
    sim.world_mut().insert(e, Transform3D::default()).unwrap();

    let reentrant_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Transform3D" }, function(_outer)
        world:query({ "Transform3D" }, function(_inner) end)
    end)
end

return M
"#;
    runtime
        .load_script("reentrant.luau", ScriptPhase::PrePhysics, reentrant_src)
        .unwrap();

    let err = runtime.run_pre_physics(sim.world_mut()).unwrap_err();
    assert_eq!(
        err,
        ScriptError::ReentrantQuery {
            script: "reentrant.luau".to_owned(),
        }
    );

    // Hot-reload to a valid script and verify clean recovery on the next tick.
    let valid_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Transform3D" }, function(batch)
        buffer.writef32(batch.Transform3D.buffer, batch.Transform3D.offsets.pos_x, 3.25)
    end)
end

return M
"#;
    runtime.hot_reload("reentrant.luau", valid_src).unwrap();
    runtime.step_sim_world(&mut sim).unwrap();
    assert_eq!(
        sim.world().get::<Transform3D>(e).unwrap().unwrap().pos[0],
        3.25
    );
}

#[test]
fn ac5_float_negative_zero_and_nan_canonicalized_on_batch_writeback() {
    let (mut sim, mut runtime) = build_sim_and_runtime(0xAC05_0003, ScriptVmConfig::default());
    let (probe_id, probe_bytes) = default_bytes_for(&runtime, "FloatCanonProbe");
    let layout = runtime.catalog().by_id(probe_id).unwrap().clone();
    let flag_off = layout.field("flag").unwrap().offset;
    let f32_a_off = layout.field("f32_a").unwrap().offset;
    let f32_b_off = layout.field("f32_b").unwrap().offset;
    let f64_a_off = layout.field("f64_a").unwrap().offset;
    let f64_b_off = layout.field("f64_b").unwrap().offset;

    let e = sim.world_mut().spawn();
    sim.world_mut()
        .insert_raw(e, probe_id, &probe_bytes)
        .unwrap();

    // 1. Write -0.0f32, non-canonical f32 NaN (0x7fc0_1234), -0.0f64, non-canonical f64 NaN
    //    (0x7ff8_0000_0000_1234), and bool byte 42.
    let canon_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "FloatCanonProbe" }, function(batch)
        local buf = batch.FloatCanonProbe.buffer
        local off = batch.FloatCanonProbe.offsets
        buffer.writeu8(buf, off.flag, 42)
        buffer.writef32(buf, off.f32_a, -0.0)
        buffer.writeu32(buf, off.f32_b, 0x7fc01234)
        buffer.writef64(buf, off.f64_a, -0.0)
        buffer.writeu32(buf, off.f64_b, 0x00001234)
        buffer.writeu32(buf, off.f64_b + 4, 0x7ff80000)
    end)
end

return M
"#;
    runtime
        .load_script("canon.luau", ScriptPhase::PrePhysics, canon_src)
        .unwrap();
    runtime.run_pre_physics(sim.world_mut()).unwrap();

    let raw = sim.world().get_raw(e, probe_id).unwrap().unwrap();
    assert_eq!(raw[flag_off], 1, "bool byte 42 must canonicalize to 1");
    assert_eq!(
        u32::from_le_bytes(raw[f32_a_off..f32_a_off + 4].try_into().unwrap()),
        0.0_f32.to_bits(),
        "-0.0f32 must canonicalize to +0.0f32"
    );
    assert_eq!(
        u32::from_le_bytes(raw[f32_b_off..f32_b_off + 4].try_into().unwrap()),
        CANONICAL_F32_NAN_BITS,
        "non-canonical f32 NaN must canonicalize to CANONICAL_F32_NAN_BITS"
    );
    assert_eq!(
        u64::from_le_bytes(raw[f64_a_off..f64_a_off + 8].try_into().unwrap()),
        0.0_f64.to_bits(),
        "-0.0f64 must canonicalize to +0.0f64"
    );
    assert_eq!(
        u64::from_le_bytes(raw[f64_b_off..f64_b_off + 8].try_into().unwrap()),
        CANONICAL_F64_NAN_BITS,
        "non-canonical f64 NaN must canonicalize to CANONICAL_F64_NAN_BITS"
    );

    // 2. Clear dirty bits, then write -0.0f32 and -0.0f64 onto the already +0.0 fields:
    //    canonicalization produces identical bytes so `dirty_data_pages()` stays clean!
    sim.world_mut().clear_all_dirty_bits();
    assert!(
        !sim.world()
            .column(probe_id)
            .unwrap()
            .dirty_data_pages()
            .any()
    );

    let neg_zero_noop_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "FloatCanonProbe" }, function(batch)
        local buf = batch.FloatCanonProbe.buffer
        local off = batch.FloatCanonProbe.offsets
        buffer.writef32(buf, off.f32_a, -0.0)
        buffer.writef64(buf, off.f64_a, -0.0)
    end)
end

return M
"#;
    runtime.hot_reload("canon.luau", neg_zero_noop_src).unwrap();
    runtime.run_pre_physics(sim.world_mut()).unwrap();
    assert!(
        !sim.world()
            .column(probe_id)
            .unwrap()
            .dirty_data_pages()
            .any(),
        "writing -0.0 onto an already +0.0 row must leave dirty_data_pages() clean"
    );
}

#[test]
fn ac5_stale_tail_zeroed_across_ticks_and_rollback() {
    let (mut sim, mut runtime) = build_sim_and_runtime(0xAC05_0004, ScriptVmConfig::default());
    let (stats_id, stats_bytes) = default_bytes_for(&runtime, "ActorStats");

    let mut entities = Vec::new();
    for i in 0..6u32 {
        let e = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                e,
                Transform3D::from_translation(Vec3::new(i as f32, 0.0, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert_raw(e, stats_id, &stats_bytes)
            .unwrap();
        entities.push(e);
    }

    // Emit one synthetic collision so the collision buffer allocates capacity >= 36 bytes.
    sim.world_mut()
        .send_event(CollisionEvent::canonical(
            entities[0],
            entities[1],
            CollisionEventKind::Started,
            CollisionEventFlags::NONE,
            [0.0, 1.0, 0.0],
            0.1,
        ))
        .unwrap();

    // Script 1: dirty slack bytes past `count * stride` in entities, ActorStats, and collisions,
    // and verify on subsequent ticks that those tail bytes are always zeroed.
    let pollute_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "ActorStats" }, function(batch)
        local elen: number = buffer.len(batch.entities)
        local e_used: number = batch.count * 8
        assert(elen >= e_used + 8, "entities buffer must have slack tail capacity")
        buffer.writeu32(batch.entities, e_used, 0xdeadbeef)
        buffer.writeu32(batch.entities, e_used + 4, 0xcafebabe)

        local clen: number = buffer.len(batch.ActorStats.buffer)
        local c_used: number = batch.count * batch.ActorStats.stride
        assert(clen >= c_used + 4, "ActorStats buffer must have slack tail capacity")
        buffer.writeu32(batch.ActorStats.buffer, c_used, 0xbaadf00d)
    end)

    local col = world:collisions()
    local col_used: number = col.count * col.stride
    assert(buffer.len(col.buffer) >= col_used + 4, "collisions buffer must have slack tail capacity")
    buffer.writeu32(col.buffer, col_used, 0xfeedface)
end

return M
"#;

    let verify_zero_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "ActorStats" }, function(batch)
        local elen: number = buffer.len(batch.entities)
        local e_used: number = batch.count * 8
        for byte_i = e_used, elen - 1 do
            assert(buffer.readu8(batch.entities, byte_i) == 0, "stale entity tail non-zero")
        end

        local clen: number = buffer.len(batch.ActorStats.buffer)
        local c_used: number = batch.count * batch.ActorStats.stride
        for byte_i = c_used, clen - 1 do
            assert(buffer.readu8(batch.ActorStats.buffer, byte_i) == 0, "stale component tail non-zero")
        end
    end)

    local col = world:collisions()
    local col_used: number = col.count * col.stride
    for byte_i = col_used, buffer.len(col.buffer) - 1 do
        assert(buffer.readu8(col.buffer, byte_i) == 0, "stale collision tail non-zero")
    end
    tethys.guard("tails_zeroed", true)
end

return M
"#;

    runtime
        .load_script("tail_check.luau", ScriptPhase::PrePhysics, pollute_src)
        .unwrap();
    runtime.run_pre_physics(sim.world_mut()).unwrap();

    // Despawn 4 entities and swap event buffers so active counts shrink (6 -> 2, collisions 1 -> 0).
    for &e in &entities[2..] {
        sim.world_mut().despawn(e).unwrap();
    }
    sim.world_mut().swap_event_buffers().unwrap();

    runtime
        .hot_reload("tail_check.luau", verify_zero_src)
        .unwrap();
    runtime.run_pre_physics(sim.world_mut()).unwrap();
    assert_eq!(runtime.guards().entries().len(), 1);
    assert!(runtime.guards().entries()[0].passed);

    // Now pollute tail inside a script that FAILS (rollback), and verify rollback zeroes all tails!
    let pollute_and_abort_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "ActorStats" }, function(batch)
        local e_used: number = batch.count * 8
        assert(buffer.len(batch.entities) >= e_used + 4, "entities buffer must have slack tail capacity")
        buffer.writeu32(batch.entities, e_used, 0x11223344)
        local c_used: number = batch.count * batch.ActorStats.stride
        assert(buffer.len(batch.ActorStats.buffer) >= c_used + 4, "ActorStats buffer must have slack tail capacity")
        buffer.writeu32(batch.ActorStats.buffer, c_used, 0x55667788)
    end)
    local col = world:collisions()
    assert(buffer.len(col.buffer) >= 4, "collisions buffer must have capacity >= 4")
    buffer.writeu32(col.buffer, 0, 0x99aabbcc)
    error("force rollback after tail pollution")
end

return M
"#;
    runtime
        .hot_reload("tail_check.luau", pollute_and_abort_src)
        .unwrap();
    assert!(runtime.run_pre_physics(sim.world_mut()).is_err());

    runtime
        .hot_reload("tail_check.luau", verify_zero_src)
        .unwrap();
    runtime.run_pre_physics(sim.world_mut()).unwrap();
    assert_eq!(runtime.guards().entries().len(), 2);
    assert!(runtime.guards().entries()[1].passed);
}

fn build_5_system_2d_determinism_fixture(seed: u64) -> (SimWorld, ScriptRuntime) {
    let cfg = ScriptVmConfig {
        guards_enabled: false,
        ..ScriptVmConfig::default()
    };
    let (mut sim, mut runtime) = build_sim_and_runtime(seed, cfg);

    let (stats_id, stats_bytes) = default_bytes_for(&runtime, "ActorStats");
    let (patrol_id, patrol_bytes) = default_bytes_for(&runtime, "PatrolState");
    let (flags_id, flags_bytes) = default_bytes_for(&runtime, "CombatFlags");

    let mut spark_prefab = ComponentOverrideMap::new();
    spark_prefab.insert(
        "Transform3D".to_owned(),
        BTreeMap::from([("pos".to_owned(), serde_json::json!([0.0, 5.0, 0.0]))]),
    );
    spark_prefab.insert("ActorStats".to_owned(), BTreeMap::new());
    runtime.register_prefab("Spark", spark_prefab);

    for i in 0..48usize {
        let e = sim.world_mut().spawn();
        let x = -40.0 + (i as f32) * 1.6;
        let y = 1.5 + ((i % 4) as f32) * 0.6;
        sim.world_mut()
            .insert(e, Transform3D::from_translation(Vec3::new(x, y, 0.0)))
            .unwrap();
        if i < 16 {
            sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
            sim.world_mut()
                .insert(e, Collider::ball(0.35).with_restitution(0.6))
                .unwrap();
        } else {
            sim.world_mut()
                .insert(
                    e,
                    RigidBody::dynamic().with_flags(RigidBodyFlags::START_ASLEEP),
                )
                .unwrap();
            sim.world_mut()
                .insert(e, Collider::cuboid_2d(0.3, 0.3))
                .unwrap();
        }
        sim.world_mut()
            .insert_raw(e, stats_id, &stats_bytes)
            .unwrap();
        sim.world_mut()
            .insert_raw(e, patrol_id, &patrol_bytes)
            .unwrap();
        sim.world_mut()
            .insert_raw(e, flags_id, &flags_bytes)
            .unwrap();
    }

    let s1_patrol = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local dt: number = tethys.dt()
    world:query({ "PatrolState" }, function(batch)
        local buf = batch.PatrolState.buffer
        local s: number = batch.PatrolState.stride
        local ph_off: number = batch.PatrolState.offsets.phase
        local sp_off: number = batch.PatrolState.offsets.speed
        for i = 0, batch.count - 1 do
            local base: number = i * s
            local ph: number = buffer.readf32(buf, base + ph_off)
            local sp: number = buffer.readf32(buf, base + sp_off)
            buffer.writef32(buf, base + ph_off, ph + sp * dt)
        end
    end)
end

return M
"#;

    let s2_stamina = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local dt: number = tethys.dt()
    world:query({ "ActorStats" }, function(batch)
        local buf = batch.ActorStats.buffer
        local s: number = batch.ActorStats.stride
        local st_off: number = batch.ActorStats.offsets.stamina
        local mx_off: number = batch.ActorStats.offsets.max_stamina
        for i = 0, batch.count - 1 do
            local base: number = i * s
            local st: number = buffer.readf32(buf, base + st_off)
            local mx: number = buffer.readf32(buf, base + mx_off)
            local next_st: number = math.min(mx, st + 5.0 * dt)
            buffer.writef32(buf, base + st_off, next_st)
        end
    end)
end

return M
"#;

    let s3_rng = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "ActorStats", "CombatFlags" }, function(batch)
        local sbuf = batch.ActorStats.buffer
        local ss: number = batch.ActorStats.stride
        local r_off: number = batch.ActorStats.offsets.ai_roll
        local fbuf = batch.CombatFlags.buffer
        local fs: number = batch.CombatFlags.stride
        local a_off: number = batch.CombatFlags.offsets.alerted
        for i = 0, batch.count - 1 do
            local roll: number = tethys.rng:next_f32()
            buffer.writef32(sbuf, i * ss + r_off, roll)
            buffer.writeu8(fbuf, i * fs + a_off, if roll > 0.5 then 1 else 0)
        end
    end)
end

return M
"#;

    let s4_collision = r#"
--!strict
local M = {}

function M.on_post_physics(world: World, cmd: CommandBuffer): ()
    local col = world:collisions()
    if col.count > 0 then
        local a_idx: number = buffer.readu32(col.buffer, col.offsets.entity_a)
        local a_gen: number = buffer.readu32(col.buffer, col.offsets.entity_a + 4)
        cmd:emit_audio(10, 0.0, 0.0, 0.0, a_idx, a_gen)
    end
    if tethys.tick() == 17 then
        cmd:spawn("Spark", {
            Transform3D = { pos = { 1.25, 6.0, 0.0 } },
        })
    end
end

return M
"#;

    let s5_bounds = r#"
--!strict
local M = {}

function M.on_post_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "Transform3D", "ActorStats" }, function(batch)
        local tbuf = batch.Transform3D.buffer
        local ts: number = batch.Transform3D.stride
        local px: number = batch.Transform3D.offsets.pos_x
        local sbuf = batch.ActorStats.buffer
        local ss: number = batch.ActorStats.stride
        local en_off: number = batch.ActorStats.offsets.energy
        for i = 0, batch.count - 1 do
            local x: number = buffer.readf32(tbuf, i * ts + px)
            local clamped: number = math.clamp(x, -75.0, 75.0)
            if clamped ~= x then
                buffer.writef32(tbuf, i * ts + px, clamped)
            end
            local en: number = buffer.readf32(sbuf, i * ss + en_off)
            buffer.writef32(sbuf, i * ss + en_off, math.min(100.0, en + 0.1))
        end
    end)
end

return M
"#;

    runtime
        .load_script("patrol_motion.luau", ScriptPhase::PrePhysics, s1_patrol)
        .unwrap();
    runtime
        .load_script("stamina_regen.luau", ScriptPhase::PrePhysics, s2_stamina)
        .unwrap();
    runtime
        .load_script("rng_ai_pulse.luau", ScriptPhase::PrePhysics, s3_rng)
        .unwrap();
    runtime
        .load_script(
            "collision_react.luau",
            ScriptPhase::PostPhysics,
            s4_collision,
        )
        .unwrap();
    runtime
        .load_script("bounds_clamp.luau", ScriptPhase::PostPhysics, s5_bounds)
        .unwrap();

    (sim, runtime)
}

#[test]
fn ac5_rollback_and_16_thread_rayon_determinism_parity() {
    let seed = 0xAC05_2026;

    // 1. Continuous 200-tick reference run.
    let (mut sim_continuous, mut rt_continuous) = build_5_system_2d_determinism_fixture(seed);
    for _ in 0..200 {
        rt_continuous.step_sim_world(&mut sim_continuous).unwrap();
    }
    let reference_hash = sim_continuous.state_hash();

    // 2. 200-tick run with 10 checkpoint capture/restore rollbacks (every 20 ticks, step 5 ahead,
    //    restore checkpoint, then replay forward).
    let (mut sim_rb, mut rt_rb) = build_5_system_2d_determinism_fixture(seed);
    for block in 0..10usize {
        for _ in 0..15 {
            rt_rb.step_sim_world(&mut sim_rb).unwrap();
        }
        let slot = block % 8;
        let cp_tick = sim_rb.capture_checkpoint(slot).unwrap();
        for _ in 0..5 {
            rt_rb.step_sim_world(&mut sim_rb).unwrap();
        }
        let restored_tick = sim_rb.restore_checkpoint(slot).unwrap();
        assert_eq!(restored_tick, cp_tick);
        for _ in 0..5 {
            rt_rb.step_sim_world(&mut sim_rb).unwrap();
        }
    }
    assert_eq!(sim_continuous.world().entity_count(), 49);
    assert_eq!(sim_rb.clock().unwrap().tick(), 200);
    assert_eq!(sim_rb.world().entity_count(), 49);
    assert_eq!(
        sim_rb.state_hash(),
        reference_hash,
        "200 ticks with 10 rollbacks must match continuous 200-tick run bit-for-bit"
    );

    // 3. 16 parallel rayon instances running identical seed + 5 Luau systems + Rapier 2D.
    let parallel_hashes: Vec<_> = (0..16usize)
        .into_par_iter()
        .map(|_| {
            let (mut sim, mut rt) = build_5_system_2d_determinism_fixture(seed);
            for _ in 0..200 {
                rt.step_sim_world(&mut sim).unwrap();
            }
            sim.state_hash()
        })
        .collect();

    assert_eq!(parallel_hashes.len(), 16);
    for (idx, h) in parallel_hashes.iter().enumerate() {
        assert_eq!(
            *h, reference_hash,
            "rayon worker {idx} diverged from reference SimWorld::state_hash()"
        );
    }
}
