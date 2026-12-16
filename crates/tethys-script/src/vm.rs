//! Hardened sandboxed Luau VM, uncatchable `pcall`/`xpcall` instruction-fuel metering,
//! deterministic `tostring`, and recursive `table.freeze` enforcement.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tethys_core::{SimRng, SimRngState};
use tethys_ecs::EntityId;

use crate::batch::BatchBufferCache;
use crate::command_buffer::{
    CommandBuffer, caller_line, lua_table_to_component_overrides, lua_table_to_guard_metrics,
    parse_despawn_args, parse_emit_audio_args,
};
use crate::error::{ScriptError, ScriptFuelExhausted, ScriptResult};
use crate::events::GuardEval;
use crate::validator::ValidatorConfig;

/// Default per-system Luau VM instruction-fuel budget (`500_000` instructions).
pub const DEFAULT_FUEL_BUDGET: u64 = 500_000;

/// Default instruction-fuel units charged per Luau VM interrupt callback (`16`).
pub const DEFAULT_FUEL_COST_PER_INTERRUPT: u64 = 16;

/// Minimum fuel budget granted when evaluating a pure module initialization chunk so tiny
/// per-system test budgets still allow loading pure module headers while cutting off top-level
/// infinite loops in `< 2 ms`.
const MIN_MODULE_LOAD_FUEL_BUDGET: u64 = 4_096;

/// Top-level Luau / `mlua` globals stripped prior to `lua.sandbox(true)` lockdown.
const FORBIDDEN_SANDBOX_GLOBALS: &[&str] = &[
    "os",
    "io",
    "debug",
    "coroutine",
    "setmetatable",
    "getmetatable",
    "rawequal",
    "rawset",
    "rawget",
    "collectgarbage",
    "gcinfo",
    "dofile",
    "loadfile",
    "loadstring",
    "require",
    "getfenv",
    "setfenv",
    "_G",
    "shared",
    "newproxy",
    "tick",
    "wait",
    "delay",
    "spawn",
    "ypcall",
];

/// Zero-sized external error marker signaling instruction-fuel exhaustion across `mlua` boundaries.
#[derive(Copy, Clone, Debug)]
pub(crate) struct FuelExhaustedSentinel;

impl core::fmt::Display for FuelExhaustedSentinel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("script instruction fuel exhausted")
    }
}

impl std::error::Error for FuelExhaustedSentinel {}

/// Configuration for [`ScriptVm`] and [`crate::runtime::ScriptRuntime`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScriptVmConfig {
    /// Maximum instruction fuel allowed per system execution before aborting with
    /// [`ScriptError::FuelExhausted`].
    pub fuel_budget: u64,
    /// Instruction fuel charged on each Luau VM interrupt callback (clamped to `>= 1`).
    pub fuel_cost_per_interrupt: u64,
    /// Luau bytecode compiler optimization level (`0..=2`).
    pub optimization_level: u8,
    /// Luau bytecode compiler debug-information level (`0..=2`).
    pub debug_level: u8,
    /// Static validator configuration applied before compiling or hot-reloading scripts.
    pub validator: ValidatorConfig,
    /// Whether `tethys.guard` and `cmd:guard` evaluations are recorded.
    pub guards_enabled: bool,
}

impl Default for ScriptVmConfig {
    fn default() -> Self {
        Self {
            fuel_budget: DEFAULT_FUEL_BUDGET,
            fuel_cost_per_interrupt: DEFAULT_FUEL_COST_PER_INTERRUPT,
            optimization_level: 2,
            debug_level: 1,
            validator: ValidatorConfig::default(),
            guards_enabled: true,
        }
    }
}

#[derive(Debug, Default)]
struct FuelDetails {
    active_script: String,
    triggered: Option<ScriptFuelExhausted>,
}

/// Lock-free hot-path instruction-fuel counter shared with the Luau VM interrupt callback and
/// uncatchable `pcall`/`xpcall` wrappers.
///
/// The internal `Mutex` is only accessed at system/load start and once upon actual fuel exhaustion,
/// keeping the per-interrupt hot path strictly atomic (`Ordering::Relaxed`).
#[derive(Debug)]
pub struct FuelState {
    used: AtomicU64,
    budget: AtomicU64,
    cost_per_interrupt: AtomicU64,
    exhausted: AtomicBool,
    details: Mutex<FuelDetails>,
}

impl FuelState {
    /// Creates a new [`FuelState`] initialized with `budget` and `cost_per_interrupt`.
    pub fn new(budget: u64, cost_per_interrupt: u64) -> Self {
        Self {
            used: AtomicU64::new(0),
            budget: AtomicU64::new(budget),
            cost_per_interrupt: AtomicU64::new(cost_per_interrupt.max(1)),
            exhausted: AtomicBool::new(false),
            details: Mutex::new(FuelDetails::default()),
        }
    }

    /// Resets fuel usage and exhaustion state prior to loading or executing `script_id`.
    pub fn reset(&self, script_id: &str, budget: u64, cost_per_interrupt: u64) {
        {
            let mut details = self
                .details
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            details.active_script.clear();
            details.active_script.push_str(script_id);
            details.triggered = None;
        }
        self.budget.store(budget, Ordering::Relaxed);
        self.cost_per_interrupt
            .store(cost_per_interrupt.max(1), Ordering::Relaxed);
        self.used.store(0, Ordering::Relaxed);
        self.exhausted.store(false, Ordering::Relaxed);
    }

    /// Clears any latched exhaustion flag and payload after handling an execution result.
    pub fn clear_exhausted(&self) {
        self.exhausted.store(false, Ordering::Relaxed);
        let mut details = self
            .details
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        details.triggered = None;
    }

    /// Returns the instruction fuel consumed since the last [`Self::reset`].
    #[inline]
    pub fn used(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }

    /// Returns the active instruction-fuel budget.
    #[inline]
    pub fn budget(&self) -> u64 {
        self.budget.load(Ordering::Relaxed)
    }

    /// Returns `true` if fuel exhaustion has been triggered during the active invocation.
    #[inline]
    pub fn is_exhausted(&self) -> bool {
        self.exhausted.load(Ordering::Relaxed)
    }

    /// Takes the structured [`ScriptFuelExhausted`] payload if fuel exhaustion occurred.
    pub fn take_triggered(&self) -> Option<ScriptFuelExhausted> {
        let mut details = self
            .details
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        details.triggered.take()
    }

    fn trip(&self, lua: &mlua::Lua, budget: u64) {
        self.exhausted.store(true, Ordering::Relaxed);

        let mut found_line: u32 = 0;
        let mut fallback_script: Option<String> = None;
        for level in 0..4 {
            let Some((src, line_opt)) = lua.inspect_stack(level, |d| {
                let src_info = d.source();
                let src_str = src_info
                    .source
                    .map(|s| s.into_owned())
                    .or_else(|| src_info.short_src.map(|s| s.into_owned()));
                (src_str, d.current_line())
            }) else {
                break;
            };
            if let Some(line) = line_opt {
                if line > 0 {
                    found_line = u32::try_from(line).unwrap_or(u32::MAX);
                    fallback_script = src.map(|s| {
                        s.strip_prefix('=')
                            .or_else(|| s.strip_prefix('@'))
                            .unwrap_or(&s)
                            .to_owned()
                    });
                    break;
                }
            }
        }

        let mut details = self
            .details
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if details.triggered.is_none() {
            let script = if !details.active_script.is_empty() {
                details.active_script.clone()
            } else {
                fallback_script.unwrap_or_default()
            };
            details.triggered = Some(ScriptFuelExhausted {
                script,
                line: found_line,
                budget,
            });
        }
    }
}

/// Transactional per-system staged host state accessed by pre-installed `tethys.*` and `cmd:*`
/// bindings without allocating new Lua closures on every tick.
#[derive(Debug)]
pub(crate) struct StagedHostData {
    pub(crate) active: bool,
    pub(crate) active_script: String,
    pub(crate) staged_rng: SimRng,
    pub(crate) rng_touched: bool,
    pub(crate) staged_cmd_buf: CommandBuffer,
    pub(crate) staged_guards: Vec<GuardEval>,
}

/// Shared host execution context bridging `tethys.rng`, `tethys.guard`, `tethys.tick`,
/// `tethys.dt`, and `cmd:*` to the active system's transactional staging buffers.
#[derive(Debug)]
pub(crate) struct HostContext {
    pub(crate) current_tick: AtomicU64,
    pub(crate) current_dt_bits: AtomicU32,
    pub(crate) guards_enabled: AtomicBool,
    pub(crate) staged: Mutex<StagedHostData>,
}

impl HostContext {
    fn new(guards_enabled: bool) -> Self {
        Self {
            current_tick: AtomicU64::new(0),
            current_dt_bits: AtomicU32::new(0.0_f32.to_bits()),
            guards_enabled: AtomicBool::new(guards_enabled),
            staged: Mutex::new(StagedHostData {
                active: false,
                active_script: String::new(),
                staged_rng: SimRng::from_seed_u64(0),
                rng_touched: false,
                staged_cmd_buf: CommandBuffer::new(),
                staged_guards: Vec::new(),
            }),
        }
    }

    pub(crate) fn begin_system(
        &self,
        script_id: &str,
        tick: u64,
        dt: f32,
        rng_state: &SimRngState,
    ) {
        self.current_tick.store(tick, Ordering::Relaxed);
        let canonical_dt = if dt == 0.0 { 0.0 } else { dt };
        self.current_dt_bits
            .store(canonical_dt.to_bits(), Ordering::Relaxed);

        let mut staged = self
            .staged
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        staged.active = true;
        staged.active_script.clear();
        staged.active_script.push_str(script_id);
        staged.staged_rng = SimRng::from_state(rng_state);
        staged.rng_touched = false;
        staged.staged_cmd_buf.clear();
        staged.staged_guards.clear();
    }

    pub(crate) fn abort_system(&self) {
        let mut staged = self
            .staged
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        staged.active = false;
        staged.rng_touched = false;
        staged.staged_cmd_buf.clear();
        staged.staged_guards.clear();
    }
}

/// Recursively freezes `tbl` and all nested tables (keys, values, and metatables) using
/// cycle-safe pointer tracking.
pub fn freeze_table_recursive(lua: &mlua::Lua, tbl: &mlua::Table) -> mlua::Result<()> {
    let _ = lua;
    let mut visited = BTreeSet::new();
    freeze_table_inner(tbl, &mut visited)
}

fn freeze_table_inner(tbl: &mlua::Table, visited: &mut BTreeSet<usize>) -> mlua::Result<()> {
    let ptr = tbl.to_pointer() as usize;
    if !visited.insert(ptr) {
        return Ok(());
    }

    let mut nested = Vec::new();
    tbl.for_each::<mlua::Value, mlua::Value>(|k, v| {
        if let mlua::Value::Table(kt) = k {
            nested.push(kt);
        }
        if let mlua::Value::Table(vt) = v {
            nested.push(vt);
        }
        Ok(())
    })?;

    if let Some(mt) = tbl.metatable() {
        nested.push(mt);
    }

    if !tbl.is_readonly() {
        tbl.set_readonly(true);
    }

    for child in nested {
        freeze_table_inner(&child, visited)?;
    }
    Ok(())
}

/// Hardened, sandboxed `mlua 0.11` Luau virtual machine (`Send`) with uncatchable instruction-fuel
/// metering and cached zero-GC batch query buffers.
pub struct ScriptVm {
    lua: mlua::Lua,
    config: ScriptVmConfig,
    fuel_state: Arc<FuelState>,
    host_ctx: Arc<HostContext>,
    batch_cache: BatchBufferCache,
    cmd_proxy_key: mlua::RegistryKey,
    last_fuel_used: u64,
}

const _: () = {
    fn assert_send<T: Send>() {}
    let _ = assert_send::<ScriptVm>;
};

impl core::fmt::Debug for ScriptVm {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ScriptVm")
            .field("config", &self.config)
            .field("last_fuel_used", &self.last_fuel_used)
            .finish()
    }
}

impl ScriptVm {
    /// Constructs and locks down a new sandboxed Luau [`ScriptVm`].
    pub fn new(config: ScriptVmConfig) -> ScriptResult<Self> {
        let lua = mlua::Lua::new();
        let fuel_state = Arc::new(FuelState::new(
            config.fuel_budget,
            config.fuel_cost_per_interrupt,
        ));
        let host_ctx = Arc::new(HostContext::new(config.guards_enabled));

        let compiler = mlua::Compiler::new()
            .set_optimization_level(config.optimization_level)
            .set_debug_level(config.debug_level);
        lua.set_compiler(compiler);

        Self::install_sandbox_and_globals(&lua, &fuel_state, &host_ctx).map_err(|err| {
            ScriptError::RuntimeError {
                script: "<vm_init>".to_owned(),
                message: err.to_string(),
            }
        })?;

        let cmd_proxy_key =
            Self::install_cmd_proxy(&lua, &host_ctx).map_err(|err| ScriptError::RuntimeError {
                script: "<vm_init>".to_owned(),
                message: err.to_string(),
            })?;

        let batch_cache = BatchBufferCache::new(&lua).map_err(|err| ScriptError::RuntimeError {
            script: "<vm_init>".to_owned(),
            message: err.to_string(),
        })?;

        Self::install_fuel_interrupt(&lua, Arc::clone(&fuel_state));

        Ok(Self {
            lua,
            config,
            fuel_state,
            host_ctx,
            batch_cache,
            cmd_proxy_key,
            last_fuel_used: 0,
        })
    }

    fn install_sandbox_and_globals(
        lua: &mlua::Lua,
        fuel_state: &Arc<FuelState>,
        host_ctx: &Arc<HostContext>,
    ) -> mlua::Result<()> {
        let globals = lua.globals();

        // 1. Strip forbidden non-deterministic / escape globals before `lua.sandbox(true)`.
        for &name in FORBIDDEN_SANDBOX_GLOBALS {
            globals.set(name, mlua::Value::Nil)?;
        }

        // 2. Strip `math.random` and `math.randomseed`.
        if let mlua::Value::Table(math_tbl) = globals.get::<mlua::Value>("math")? {
            math_tbl.set("random", mlua::Value::Nil)?;
            math_tbl.set("randomseed", mlua::Value::Nil)?;
        }

        // 3. Deterministic address-free `tostring`.
        let raw_tostring: mlua::Function = globals.get("tostring")?;
        let det_tostring = lua.create_function(move |lua, args: mlua::MultiValue| {
            let Some(first) = args.front() else {
                return raw_tostring.call::<mlua::String>(());
            };
            match first {
                mlua::Value::Nil
                | mlua::Value::Boolean(_)
                | mlua::Value::Integer(_)
                | mlua::Value::Number(_)
                | mlua::Value::String(_)
                | mlua::Value::Vector(_) => raw_tostring.call::<mlua::String>(first.clone()),
                mlua::Value::Table(_) => lua.create_string("<table>"),
                mlua::Value::Function(_) => lua.create_string("<function>"),
                mlua::Value::UserData(_)
                | mlua::Value::LightUserData(_)
                | mlua::Value::Error(_) => lua.create_string("<userdata>"),
                mlua::Value::Buffer(_) => lua.create_string("<buffer>"),
                mlua::Value::Thread(_) => lua.create_string("<thread>"),
                mlua::Value::Other(_) => lua.create_string("<other>"),
            }
        })?;
        globals.set("tostring", det_tostring)?;

        // 4. Uncatchable `pcall` & `xpcall` (Rev 1 Amendment #3.1).
        let raw_pcall: mlua::Function = globals.get("pcall")?;
        let pcall_fuel = Arc::clone(fuel_state);
        let safe_pcall = lua.create_function(move |_lua, args: mlua::MultiValue| {
            if pcall_fuel.is_exhausted() {
                return Err(mlua::Error::external(FuelExhaustedSentinel));
            }
            let res = raw_pcall.call::<mlua::MultiValue>(args);
            if pcall_fuel.is_exhausted() {
                return Err(mlua::Error::external(FuelExhaustedSentinel));
            }
            res
        })?;
        globals.set("pcall", safe_pcall)?;

        let raw_xpcall: mlua::Function = globals.get("xpcall")?;
        let xpcall_fuel = Arc::clone(fuel_state);
        let safe_xpcall = lua.create_function(move |lua, args: mlua::MultiValue| {
            if xpcall_fuel.is_exhausted() {
                return Err(mlua::Error::external(FuelExhaustedSentinel));
            }
            let mut args_vec: Vec<mlua::Value> = args.into_vec();
            if let Some(mlua::Value::Function(user_handler)) = args_vec.get(1).cloned() {
                let handler_fuel = Arc::clone(&xpcall_fuel);
                let wrapped_handler =
                    lua.create_function(move |_lua, err_args: mlua::MultiValue| {
                        if handler_fuel.is_exhausted() {
                            return Err(mlua::Error::external(FuelExhaustedSentinel));
                        }
                        let out = user_handler.call::<mlua::MultiValue>(err_args);
                        if handler_fuel.is_exhausted() {
                            return Err(mlua::Error::external(FuelExhaustedSentinel));
                        }
                        out
                    })?;
                args_vec[1] = mlua::Value::Function(wrapped_handler);
            }
            let res = raw_xpcall.call::<mlua::MultiValue>(mlua::MultiValue::from_vec(args_vec));
            if xpcall_fuel.is_exhausted() {
                return Err(mlua::Error::external(FuelExhaustedSentinel));
            }
            res
        })?;
        globals.set("xpcall", safe_xpcall)?;

        // 5. Pre-build frozen `tethys` global (`rng`, `guard`, `tick`, `dt`) once at VM init.
        let tethys_tbl = Self::build_tethys_global(lua, host_ctx)?;
        globals.set("tethys", tethys_tbl)?;

        // 6. Enable Luau sandbox mode and freeze the thread global table against runtime writes.
        lua.sandbox(true)?;
        lua.globals().set_readonly(true);
        Ok(())
    }

    fn build_tethys_global(
        lua: &mlua::Lua,
        host_ctx: &Arc<HostContext>,
    ) -> mlua::Result<mlua::Table> {
        let rng_tbl = lua.create_table_with_capacity(0, 9)?;

        {
            let ctx = Arc::clone(host_ctx);
            rng_tbl.set(
                "next_f32",
                lua.create_function(move |_lua, _args: mlua::MultiValue| {
                    let mut staged = ctx
                        .staged
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !staged.active {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.rng cannot be called outside system execution".to_owned(),
                        ));
                    }
                    staged.rng_touched = true;
                    let v = staged.staged_rng.next_f32();
                    Ok(if v == 0.0 { 0.0 } else { v })
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            rng_tbl.set(
                "next_f64",
                lua.create_function(move |_lua, _args: mlua::MultiValue| {
                    let mut staged = ctx
                        .staged
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !staged.active {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.rng cannot be called outside system execution".to_owned(),
                        ));
                    }
                    staged.rng_touched = true;
                    let v = staged.staged_rng.next_f64();
                    Ok(if v == 0.0 { 0.0 } else { v })
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            rng_tbl.set(
                "next_u32",
                lua.create_function(move |_lua, _args: mlua::MultiValue| {
                    let mut staged = ctx
                        .staged
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !staged.active {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.rng cannot be called outside system execution".to_owned(),
                        ));
                    }
                    staged.rng_touched = true;
                    Ok(staged.staged_rng.next_u32())
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            rng_tbl.set(
                "next_u64",
                lua.create_function(move |_lua, _args: mlua::MultiValue| {
                    let mut staged = ctx
                        .staged
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !staged.active {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.rng cannot be called outside system execution".to_owned(),
                        ));
                    }
                    staged.rng_touched = true;
                    Ok(staged.staged_rng.next_u64())
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            let next_bool_fn = lua.create_function(move |_lua, _args: mlua::MultiValue| {
                let mut staged = ctx
                    .staged
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !staged.active {
                    return Err(mlua::Error::RuntimeError(
                        "tethys.rng cannot be called outside system execution".to_owned(),
                    ));
                }
                staged.rng_touched = true;
                Ok(staged.staged_rng.next_bool())
            })?;
            rng_tbl.set("next_bool", next_bool_fn.clone())?;
            rng_tbl.set("bool", next_bool_fn)?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            rng_tbl.set(
                "range_u32",
                lua.create_function(move |_lua, (_self, min, max): (mlua::Value, u32, u32)| {
                    let mut staged = ctx
                        .staged
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !staged.active {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.rng cannot be called outside system execution".to_owned(),
                        ));
                    }
                    let val = staged
                        .staged_rng
                        .range_u32(min, max)
                        .map_err(|err| mlua::Error::RuntimeError(err.to_string()))?;
                    staged.rng_touched = true;
                    Ok(val)
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            rng_tbl.set(
                "range_i32",
                lua.create_function(move |_lua, (_self, min, max): (mlua::Value, i32, i32)| {
                    let mut staged = ctx
                        .staged
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !staged.active {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.rng cannot be called outside system execution".to_owned(),
                        ));
                    }
                    let val = staged
                        .staged_rng
                        .range_i32(min, max)
                        .map_err(|err| mlua::Error::RuntimeError(err.to_string()))?;
                    staged.rng_touched = true;
                    Ok(val)
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            rng_tbl.set(
                "range_f32",
                lua.create_function(move |_lua, (_self, min, max): (mlua::Value, f32, f32)| {
                    let mut staged = ctx
                        .staged
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !staged.active {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.rng cannot be called outside system execution".to_owned(),
                        ));
                    }
                    let v = staged
                        .staged_rng
                        .range_f32(min, max)
                        .map_err(|err| mlua::Error::RuntimeError(err.to_string()))?;
                    staged.rng_touched = true;
                    Ok(if v == 0.0 { 0.0 } else { v })
                })?,
            )?;
        }
        rng_tbl.set_readonly(true);

        let tethys_tbl = lua.create_table_with_capacity(0, 4)?;
        tethys_tbl.set("rng", rng_tbl)?;

        {
            let ctx = Arc::clone(host_ctx);
            tethys_tbl.set(
                "guard",
                lua.create_function(
                    move |lua,
                          (name, condition, metrics_opt): (
                        mlua::String,
                        bool,
                        Option<mlua::Table>,
                    )| {
                        if !ctx.guards_enabled.load(Ordering::Relaxed) {
                            return Ok(condition);
                        }
                        let tick = ctx.current_tick.load(Ordering::Relaxed);
                        let line = caller_line(lua);
                        let guard_name = name.to_str()?.to_owned();
                        let metrics = match metrics_opt {
                            Some(ref tbl) => lua_table_to_guard_metrics(tbl)?,
                            None => BTreeMap::new(),
                        };
                        let mut staged = ctx
                            .staged
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if !staged.active {
                            return Err(mlua::Error::RuntimeError(
                                "tethys.guard cannot be called outside system execution".to_owned(),
                            ));
                        }
                        let script = staged.active_script.clone();
                        staged.staged_guards.push(GuardEval::new(
                            tick, script, line, guard_name, condition, metrics,
                        ));
                        Ok(condition)
                    },
                )?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            tethys_tbl.set(
                "tick",
                lua.create_function(move |_lua, ()| Ok(ctx.current_tick.load(Ordering::Relaxed)))?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            tethys_tbl.set(
                "dt",
                lua.create_function(move |_lua, ()| {
                    Ok(f32::from_bits(ctx.current_dt_bits.load(Ordering::Relaxed)))
                })?,
            )?;
        }
        tethys_tbl.set_readonly(true);
        Ok(tethys_tbl)
    }

    fn install_cmd_proxy(
        lua: &mlua::Lua,
        host_ctx: &Arc<HostContext>,
    ) -> mlua::Result<mlua::RegistryKey> {
        let cmd_tbl = lua.create_table_with_capacity(0, 4)?;

        {
            let ctx = Arc::clone(host_ctx);
            cmd_tbl.set(
                "spawn",
                lua.create_function(
                    move |_lua,
                          (_self, prefab, overrides_opt): (
                        mlua::Value,
                        mlua::String,
                        Option<mlua::Table>,
                    )| {
                        let prefab_name = prefab.to_str()?.to_owned();
                        if prefab_name.is_empty() {
                            return Err(mlua::Error::RuntimeError(
                                "cmd:spawn prefab name must not be empty".to_owned(),
                            ));
                        }
                        let overrides = match overrides_opt {
                            Some(ref tbl) => lua_table_to_component_overrides(tbl)?,
                            None => BTreeMap::new(),
                        };
                        let mut staged = ctx
                            .staged
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if !staged.active {
                            return Err(mlua::Error::RuntimeError(
                                "cmd:spawn cannot be called outside system execution".to_owned(),
                            ));
                        }
                        staged.staged_cmd_buf.push_spawn(prefab_name, overrides);
                        Ok(())
                    },
                )?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            cmd_tbl.set(
                "despawn",
                lua.create_function(move |_lua, args: mlua::MultiValue| {
                    let entity: EntityId = parse_despawn_args(&args)?;
                    let mut staged = ctx
                        .staged
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !staged.active {
                        return Err(mlua::Error::RuntimeError(
                            "cmd:despawn cannot be called outside system execution".to_owned(),
                        ));
                    }
                    staged.staged_cmd_buf.push_despawn(entity);
                    Ok(())
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            cmd_tbl.set(
                "emit_audio",
                lua.create_function(move |_lua, args: mlua::MultiValue| {
                    let (event_id, pos, entity) = parse_emit_audio_args(&args)?;
                    let mut staged = ctx
                        .staged
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !staged.active {
                        return Err(mlua::Error::RuntimeError(
                            "cmd:emit_audio cannot be called outside system execution".to_owned(),
                        ));
                    }
                    staged.staged_cmd_buf.push_emit_audio(event_id, pos, entity);
                    Ok(())
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            cmd_tbl.set(
                "guard",
                lua.create_function(
                    move |lua,
                          (_self, name, condition, metrics_opt): (
                        mlua::Value,
                        mlua::String,
                        bool,
                        Option<mlua::Table>,
                    )| {
                        if !ctx.guards_enabled.load(Ordering::Relaxed) {
                            return Ok(());
                        }
                        let tick = ctx.current_tick.load(Ordering::Relaxed);
                        let line = caller_line(lua);
                        let guard_name = name.to_str()?.to_owned();
                        let metrics = match metrics_opt {
                            Some(ref tbl) => lua_table_to_guard_metrics(tbl)?,
                            None => BTreeMap::new(),
                        };
                        let mut staged = ctx
                            .staged
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if !staged.active {
                            return Err(mlua::Error::RuntimeError(
                                "cmd:guard cannot be called outside system execution".to_owned(),
                            ));
                        }
                        let script = staged.active_script.clone();
                        staged.staged_cmd_buf.push_guard(GuardEval::new(
                            tick, script, line, guard_name, condition, metrics,
                        ));
                        Ok(())
                    },
                )?,
            )?;
        }

        cmd_tbl.set_readonly(true);
        lua.create_registry_value(cmd_tbl)
    }

    fn install_fuel_interrupt(lua: &mlua::Lua, fuel_state: Arc<FuelState>) {
        lua.set_interrupt(move |lua| {
            if fuel_state.exhausted.load(Ordering::Relaxed) {
                return Err(mlua::Error::external(FuelExhaustedSentinel));
            }
            let cost = fuel_state.cost_per_interrupt.load(Ordering::Relaxed);
            let new_used = fuel_state
                .used
                .fetch_add(cost, Ordering::Relaxed)
                .saturating_add(cost);
            let budget = fuel_state.budget.load(Ordering::Relaxed);
            if new_used > budget {
                fuel_state.trip(lua, budget);
                return Err(mlua::Error::external(FuelExhaustedSentinel));
            }
            Ok(mlua::VmState::Continue)
        });
    }

    /// Returns a shared reference to the underlying [`ScriptVmConfig`].
    #[inline]
    pub fn config(&self) -> &ScriptVmConfig {
        &self.config
    }

    /// Updates the per-system instruction-fuel budget for subsequent executions.
    pub fn set_fuel_budget(&mut self, budget: u64) {
        self.config.fuel_budget = budget;
        self.fuel_state.budget.store(budget, Ordering::Relaxed);
    }

    /// Enables or disables `tethys.guard` and `cmd:guard` capture on the VM.
    pub fn set_guards_enabled(&mut self, enabled: bool) {
        self.config.guards_enabled = enabled;
        self.host_ctx
            .guards_enabled
            .store(enabled, Ordering::Relaxed);
    }

    /// Returns the shared [`FuelState`] metered by the VM interrupt hook.
    #[inline]
    pub fn fuel_state(&self) -> &Arc<FuelState> {
        &self.fuel_state
    }

    /// Returns the instruction fuel consumed by the most recent successful VM operation.
    #[inline]
    pub fn last_fuel_used(&self) -> u64 {
        self.last_fuel_used
    }

    pub(crate) fn set_last_fuel_used(&mut self, used: u64) {
        self.last_fuel_used = used;
    }

    /// Returns a shared reference to the underlying sandboxed [`mlua::Lua`] instance.
    #[inline]
    pub fn lua(&self) -> &mlua::Lua {
        &self.lua
    }

    /// Returns a shared reference to the cached [`BatchBufferCache`].
    #[inline]
    pub fn batch_cache(&self) -> &BatchBufferCache {
        &self.batch_cache
    }

    /// Returns a mutable reference to the cached [`BatchBufferCache`].
    #[inline]
    pub fn batch_cache_mut(&mut self) -> &mut BatchBufferCache {
        &mut self.batch_cache
    }

    pub(crate) fn host_context(&self) -> &Arc<HostContext> {
        &self.host_ctx
    }

    pub(crate) fn split_execution_parts(
        &mut self,
    ) -> (
        &mlua::Lua,
        &ScriptVmConfig,
        &Arc<FuelState>,
        &Arc<HostContext>,
        &mlua::RegistryKey,
        &mut BatchBufferCache,
    ) {
        (
            &self.lua,
            &self.config,
            &self.fuel_state,
            &self.host_ctx,
            &self.cmd_proxy_key,
            &mut self.batch_cache,
        )
    }

    /// Compiles UTF-8 Luau `source` (stripping any leading UTF-8 BOM) into Luau bytecode using
    /// the configured optimization and debug levels.
    pub fn compile_bytecode(&self, script_id: &str, source: &str) -> ScriptResult<Vec<u8>> {
        let source_no_bom = source.strip_prefix('\u{FEFF}').unwrap_or(source);
        mlua::Compiler::new()
            .set_optimization_level(self.config.optimization_level)
            .set_debug_level(self.config.debug_level)
            .compile(source_no_bom)
            .map_err(|err| ScriptError::RuntimeError {
                script: script_id.to_owned(),
                message: err.to_string(),
            })
    }

    /// Evaluates compiled Luau module `bytecode` under instruction-fuel metering and recursively
    /// freezes the returned export table.
    pub fn load_module_bytecode(
        &mut self,
        script_id: &str,
        bytecode: &[u8],
    ) -> ScriptResult<mlua::Table> {
        let load_budget = self.config.fuel_budget.max(MIN_MODULE_LOAD_FUEL_BUDGET);
        self.fuel_state
            .reset(script_id, load_budget, self.config.fuel_cost_per_interrupt);

        let chunk_name = format!("={script_id}");
        let eval_res = self
            .lua
            .load(bytecode)
            .set_name(chunk_name)
            .set_mode(mlua::ChunkMode::Binary)
            .call::<mlua::Value>(());

        let value = match eval_res {
            Ok(val) => {
                if self.fuel_state.is_exhausted() {
                    let payload =
                        self.fuel_state
                            .take_triggered()
                            .unwrap_or_else(|| ScriptFuelExhausted {
                                script: script_id.to_owned(),
                                line: 0,
                                budget: load_budget,
                            });
                    self.fuel_state.clear_exhausted();
                    return Err(ScriptError::FuelExhausted(payload));
                }
                val
            }
            Err(err) => {
                return Err(map_vm_error(script_id, &self.fuel_state, load_budget, &err));
            }
        };

        let mlua::Value::Table(module_tbl) = value else {
            self.fuel_state.clear_exhausted();
            return Err(ScriptError::RuntimeError {
                script: script_id.to_owned(),
                message: format!(
                    "script module must return an export table, got {}",
                    value.type_name()
                ),
            });
        };

        freeze_table_recursive(&self.lua, &module_tbl).map_err(|err| {
            ScriptError::RuntimeError {
                script: script_id.to_owned(),
                message: format!("failed to freeze module export table: {err}"),
            }
        })?;

        self.last_fuel_used = self.fuel_state.used();
        self.fuel_state.clear_exhausted();
        Ok(module_tbl)
    }
}

/// Maps an [`mlua::Error`] into a structured [`ScriptError`], always prioritizing latched
/// instruction-fuel exhaustion even when wrapped inside nested callback errors.
pub(crate) fn map_vm_error(
    script_id: &str,
    fuel_state: &FuelState,
    active_budget: u64,
    err: &mlua::Error,
) -> ScriptError {
    if let Some(exhausted) = fuel_state.take_triggered() {
        fuel_state.clear_exhausted();
        return ScriptError::FuelExhausted(exhausted);
    }
    if fuel_state.is_exhausted() {
        fuel_state.clear_exhausted();
        return ScriptError::FuelExhausted(ScriptFuelExhausted {
            script: script_id.to_owned(),
            line: 0,
            budget: active_budget,
        });
    }
    if let Some(script_err) = extract_embedded_script_error(err) {
        return script_err.clone();
    }
    ScriptError::RuntimeError {
        script: script_id.to_owned(),
        message: err.to_string(),
    }
}

fn extract_embedded_script_error(err: &mlua::Error) -> Option<&ScriptError> {
    match err {
        mlua::Error::ExternalError(arc_err) => arc_err.downcast_ref::<ScriptError>(),
        mlua::Error::CallbackError { cause, .. } => extract_embedded_script_error(cause),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_strips_forbidden_globals_and_math_random_and_locks_env() {
        let vm = ScriptVm::new(ScriptVmConfig::default()).unwrap();
        let globals = vm.lua().globals();

        for &forbidden in FORBIDDEN_SANDBOX_GLOBALS {
            let val: mlua::Value = globals.get(forbidden).unwrap();
            assert_eq!(
                val,
                mlua::Value::Nil,
                "forbidden global '{forbidden}' must be stripped to nil"
            );
        }

        let math_tbl: mlua::Table = globals.get("math").unwrap();
        assert_eq!(
            math_tbl.get::<mlua::Value>("random").unwrap(),
            mlua::Value::Nil
        );
        assert_eq!(
            math_tbl.get::<mlua::Value>("randomseed").unwrap(),
            mlua::Value::Nil
        );
        let clamped: f64 = vm
            .lua()
            .load("return math.clamp(15, 0, 10)")
            .eval()
            .unwrap();
        assert_eq!(clamped, 10.0);

        // Runtime writes to globals and standard libraries must be rejected.
        assert!(vm.lua().load("leaked_global = 123").exec().is_err());
        assert!(vm.lua().load("math.pi = 3").exec().is_err());
        assert!(vm.lua().load("tethys.extra = 1").exec().is_err());
        assert!(vm.lua().load("tethys.rng.extra = 1").exec().is_err());
    }

    #[test]
    fn deterministic_tostring_eliminates_heap_pointer_addresses() {
        let vm = ScriptVm::new(ScriptVmConfig::default()).unwrap();
        let lua = vm.lua();

        assert_eq!(
            lua.load("return tostring(nil)").eval::<String>().unwrap(),
            "nil"
        );
        assert_eq!(
            lua.load("return tostring(true)").eval::<String>().unwrap(),
            "true"
        );
        assert_eq!(
            lua.load("return tostring(false)").eval::<String>().unwrap(),
            "false"
        );
        assert_eq!(
            lua.load("return tostring(42)").eval::<String>().unwrap(),
            "42"
        );
        assert_eq!(
            lua.load("return tostring(3.25)").eval::<String>().unwrap(),
            "3.25"
        );
        assert_eq!(
            lua.load("return tostring('hello')")
                .eval::<String>()
                .unwrap(),
            "hello"
        );

        let tbl_str: String = lua.load("return tostring({ a = 1 })").eval().unwrap();
        let fn_str: String = lua.load("return tostring(function() end)").eval().unwrap();
        let buf_str: String = lua
            .load("return tostring(buffer.create(16))")
            .eval()
            .unwrap();

        assert_eq!(tbl_str, "<table>");
        assert_eq!(fn_str, "<function>");
        assert_eq!(buf_str, "<buffer>");
        assert!(!tbl_str.contains("0x"));
        assert!(!fn_str.contains("0x"));
        assert!(!buf_str.contains("0x"));
    }

    #[test]
    fn freeze_table_recursive_freezes_nested_and_cyclic_tables() {
        let lua = mlua::Lua::new();
        let root: mlua::Table = lua
            .load(
                r#"
                local root = {
                    nested = {
                        leaf = { value = 7 },
                    },
                }
                local key_tbl = { id = 1 }
                root[key_tbl] = { ok = true }
                root.self_ref = root
                return root
                "#,
            )
            .eval()
            .unwrap();

        freeze_table_recursive(&lua, &root).unwrap();

        assert!(root.is_readonly());
        let nested: mlua::Table = root.get("nested").unwrap();
        assert!(nested.is_readonly());
        let leaf: mlua::Table = nested.get("leaf").unwrap();
        assert!(leaf.is_readonly());

        let check_fn: mlua::Function = lua
            .load(
                r#"
                return function(t)
                    assert(table.isfrozen(t))
                    assert(table.isfrozen(t.nested))
                    assert(table.isfrozen(t.nested.leaf))
                    t.nested.leaf.value = 99
                end
                "#,
            )
            .eval()
            .unwrap();
        assert!(check_fn.call::<()>(root).is_err());
    }

    #[test]
    fn fuel_exhaustion_cuts_off_loops_and_uncatchable_pcall_xpcall_then_recovers() {
        let mut vm = ScriptVm::new(ScriptVmConfig {
            fuel_budget: 4_096,
            fuel_cost_per_interrupt: 16,
            ..ScriptVmConfig::default()
        })
        .unwrap();

        // 1. Direct top-level infinite loop during module evaluation.
        let direct_loop_src = "--!strict\nwhile true do end\nreturn {}\n";
        let bc = vm
            .compile_bytecode("direct_loop.luau", direct_loop_src)
            .unwrap();
        let err = vm
            .load_module_bytecode("direct_loop.luau", &bc)
            .unwrap_err();
        assert_eq!(
            err,
            ScriptError::FuelExhausted(ScriptFuelExhausted {
                script: "direct_loop.luau".to_owned(),
                line: 2,
                budget: 4_096,
            })
        );

        // 2. Nested `pcall` infinite loop attempting to swallow fuel exhaustion.
        let pcall_loop_src = concat!(
            "--!strict\n",
            "local M = {}\n",
            "function M.spin()\n",
            "    while true do\n",
            "        pcall(function()\n",
            "            while true do end\n",
            "        end)\n",
            "    end\n",
            "end\n",
            "return M\n",
        );
        let pcall_bc = vm
            .compile_bytecode("pcall_spin.luau", pcall_loop_src)
            .unwrap();
        let pcall_mod = vm
            .load_module_bytecode("pcall_spin.luau", &pcall_bc)
            .unwrap();
        let spin_fn: mlua::Function = pcall_mod.get("spin").unwrap();

        vm.fuel_state().reset("pcall_spin.luau", 1_024, 16);
        let spin_err = spin_fn.call::<()>(()).unwrap_err();
        let mapped = map_vm_error("pcall_spin.luau", vm.fuel_state(), 1_024, &spin_err);
        assert_eq!(
            mapped,
            ScriptError::FuelExhausted(ScriptFuelExhausted {
                script: "pcall_spin.luau".to_owned(),
                line: 6,
                budget: 1_024,
            })
        );

        // 3. Nested `xpcall` with spinning error handler attempting to swallow fuel exhaustion.
        let xpcall_loop_src = concat!(
            "--!strict\n",
            "local M = {}\n",
            "function M.spin()\n",
            "    while true do\n",
            "        xpcall(\n",
            "            function() while true do end end,\n",
            "            function(_err) while true do end end\n",
            "        )\n",
            "    end\n",
            "end\n",
            "return M\n",
        );
        let xpcall_bc = vm
            .compile_bytecode("xpcall_spin.luau", xpcall_loop_src)
            .unwrap();
        let xpcall_mod = vm
            .compile_bytecode("xpcall_spin.luau", xpcall_loop_src)
            .and_then(|b| vm.load_module_bytecode("xpcall_spin.luau", &b))
            .unwrap();
        let _ = xpcall_bc;
        let xspin_fn: mlua::Function = xpcall_mod.get("spin").unwrap();

        vm.fuel_state().reset("xpcall_spin.luau", 1_024, 16);
        let xspin_err = xspin_fn.call::<()>(()).unwrap_err();
        let xmapped = map_vm_error("xpcall_spin.luau", vm.fuel_state(), 1_024, &xspin_err);
        assert_eq!(
            xmapped,
            ScriptError::FuelExhausted(ScriptFuelExhausted {
                script: "xpcall_spin.luau".to_owned(),
                line: 6,
                budget: 1_024,
            })
        );

        // 4. VM recovers cleanly and normal `pcall` still catches ordinary non-fuel errors.
        let ok_src = concat!(
            "--!strict\n",
            "local M = {}\n",
            "function M.recover(): number\n",
            "    local ok, _ = pcall(function() error('ordinary') end)\n",
            "    if not ok then\n",
            "        return 77\n",
            "    end\n",
            "    return 0\n",
            "end\n",
            "return M\n",
        );
        let ok_bc = vm.compile_bytecode("recover.luau", ok_src).unwrap();
        let ok_mod = vm.load_module_bytecode("recover.luau", &ok_bc).unwrap();
        let recover_fn: mlua::Function = ok_mod.get("recover").unwrap();
        vm.fuel_state().reset("recover.luau", 10_000, 16);
        let val: i64 = recover_fn.call(()).unwrap();
        assert_eq!(val, 77);
    }
}
