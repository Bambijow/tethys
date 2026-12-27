//! Hardened sandboxed Luau VM, uncatchable `pcall`/`xpcall` instruction-fuel metering,
//! deterministic `tostring` / `pairs` / `next`, read-only `tethys.input` bridge, and recursive
//! `table.freeze` enforcement.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tethys_core::math::canonicalize_zero_f32;
use tethys_core::{SimRng, SimRngState};
use tethys_ecs::EntityId;
use tethys_sim::{DEFAULT_MAX_EXPANDED_NODES, NavQueryConfig, NavWorld};

use crate::batch::{
    BatchBufferCache, SharedPhaseBridge, execute_bridged_anim_events, execute_bridged_collisions,
    execute_bridged_query,
};
use crate::command_buffer::{
    CommandBuffer, caller_line, lua_table_to_component_overrides, lua_table_to_guard_metrics,
    parse_despawn_args, parse_emit_audio_args,
};
use crate::error::{ScriptError, ScriptFuelExhausted, ScriptResult};
use crate::events::GuardEval;
use crate::runtime::{ScriptInputState, ScriptUiSnapshot};
use crate::validator::ValidatorConfig;

/// Default per-system Luau VM instruction-fuel budget (`500_000` instructions).
pub const DEFAULT_FUEL_BUDGET: u64 = 500_000;

/// Default instruction-fuel units charged per Luau VM interrupt callback (`16`).
pub const DEFAULT_FUEL_COST_PER_INTERRUPT: u64 = 16;

/// Default maximum Luau VM heap memory limit in bytes (`64 MiB`).
pub const DEFAULT_MEMORY_LIMIT_BYTES: usize = 64 * 1024 * 1024;

/// Base instruction-fuel units charged for every `tethys.nav.*` query call.
pub const BASE_NAV_CALL_FUEL: u64 = 32;

/// Instruction-fuel units charged per expanded A* graph node during `tethys.nav.find_path`.
pub const FUEL_PER_EXPANDED_NODE: u64 = 4;

/// Minimum fuel budget granted when evaluating a pure module initialization chunk so tiny
/// per-system test budgets still allow loading pure module headers while cutting off top-level
/// infinite loops in `< 2 ms`.
const MIN_MODULE_LOAD_FUEL_BUDGET: u64 = 4_096;

/// Luau fastcall builtins disabled so stripped sandbox globals and our deterministic address-free
/// `tostring`, `pairs`, and `next` wrappers can never be bypassed by inline `LOP_FASTCALL` or
/// `LOP_FORGPREP_NEXT` bytecode instructions.
const DISABLED_FASTCALL_BUILTINS: &[&str] = &[
    "rawset",
    "rawget",
    "rawequal",
    "rawlen",
    "getmetatable",
    "setmetatable",
    "tostring",
    "pairs",
    "next",
];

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
    /// Maximum Luau VM heap memory limit in bytes (`0` disables the limit; defaults to
    /// [`DEFAULT_MEMORY_LIMIT_BYTES`] = `64 MiB`).
    pub memory_limit_bytes: usize,
    /// Luau bytecode compiler optimization level (`0..=2`).
    pub optimization_level: u8,
    /// Luau bytecode compiler debug-information level (`0..=2`).
    pub debug_level: u8,
    /// Static validator configuration applied before compiling or hot-reloading scripts.
    pub validator: ValidatorConfig,
    /// Whether `tethys.guard` and `cmd:guard` evaluations are recorded.
    pub guards_enabled: bool,
    /// Maximum A* graph nodes expanded per `tethys.nav.find_path` call (defaults to
    /// [`DEFAULT_MAX_EXPANDED_NODES`] = `16_384`).
    pub nav_max_expanded_nodes: u32,
}

impl Default for ScriptVmConfig {
    fn default() -> Self {
        Self {
            fuel_budget: DEFAULT_FUEL_BUDGET,
            fuel_cost_per_interrupt: DEFAULT_FUEL_COST_PER_INTERRUPT,
            memory_limit_bytes: DEFAULT_MEMORY_LIMIT_BYTES,
            optimization_level: 2,
            debug_level: 1,
            validator: ValidatorConfig::default(),
            guards_enabled: true,
            nav_max_expanded_nodes: DEFAULT_MAX_EXPANDED_NODES,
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
/// The internal `Mutex` is only accessed upon actual fuel exhaustion (or explicit script-tagged
/// resets), keeping both per-tick resets and the per-interrupt hot path strictly atomic
/// (`Ordering::Relaxed`).
#[derive(Debug)]
pub struct FuelState {
    used: AtomicU64,
    budget: AtomicU64,
    effective_limit: AtomicU64,
    cost_per_interrupt: AtomicU64,
    exhausted: AtomicBool,
    details_dirty: AtomicBool,
    details: Mutex<FuelDetails>,
}

impl FuelState {
    /// Creates a new [`FuelState`] initialized with `budget` and `cost_per_interrupt`.
    pub fn new(budget: u64, cost_per_interrupt: u64) -> Self {
        Self {
            used: AtomicU64::new(0),
            budget: AtomicU64::new(budget),
            effective_limit: AtomicU64::new(budget),
            cost_per_interrupt: AtomicU64::new(cost_per_interrupt.max(1)),
            exhausted: AtomicBool::new(false),
            details_dirty: AtomicBool::new(false),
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
        self.details_dirty.store(true, Ordering::Relaxed);
        self.budget.store(budget, Ordering::Relaxed);
        self.effective_limit.store(budget, Ordering::Relaxed);
        self.cost_per_interrupt
            .store(cost_per_interrupt.max(1), Ordering::Relaxed);
        self.used.store(0, Ordering::Relaxed);
        self.exhausted.store(false, Ordering::Relaxed);
    }

    /// Fast lock-free per-system fuel reset used by [`crate::runtime::ScriptRuntime`] when the
    /// caller supplies `script_id` directly to error mapping on the cold failure path.
    #[inline]
    pub(crate) fn reset_fast(&self, budget: u64, cost_per_interrupt: u64) {
        if self.details_dirty.swap(false, Ordering::Relaxed) {
            let mut details = self
                .details
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            details.active_script.clear();
            details.triggered = None;
        }
        self.budget.store(budget, Ordering::Relaxed);
        self.effective_limit.store(budget, Ordering::Relaxed);
        self.cost_per_interrupt
            .store(cost_per_interrupt.max(1), Ordering::Relaxed);
        self.used.store(0, Ordering::Relaxed);
        self.exhausted.store(false, Ordering::Relaxed);
    }

    /// Clears any latched exhaustion flag and payload after handling an execution result.
    #[inline]
    pub fn clear_exhausted(&self) {
        self.exhausted.store(false, Ordering::Relaxed);
        self.effective_limit
            .store(self.budget.load(Ordering::Relaxed), Ordering::Relaxed);
        if self.details_dirty.load(Ordering::Relaxed) {
            let mut details = self
                .details
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            details.triggered = None;
            if details.active_script.is_empty() {
                self.details_dirty.store(false, Ordering::Relaxed);
            }
        }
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
        if !self.details_dirty.load(Ordering::Relaxed) {
            return None;
        }
        let mut details = self
            .details
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        details.triggered.take()
    }

    /// Ultra-fast interrupt hook fuel charge avoiding `compare_exchange_weak` and redundant loads
    /// on every Luau loop backedge.
    #[inline]
    pub(crate) fn charge_interrupt(&self, lua: &mlua::Lua) -> mlua::Result<()> {
        let cost = self.cost_per_interrupt.load(Ordering::Relaxed);
        if cost > (1u64 << 60) {
            return self.charge(lua, cost);
        }
        let prev = self.used.fetch_add(cost, Ordering::Relaxed);
        let new_used = prev.saturating_add(cost);
        if new_used > self.effective_limit.load(Ordering::Relaxed) {
            return self.handle_limit_exceeded(lua);
        }
        Ok(())
    }

    #[cold]
    fn handle_limit_exceeded(&self, lua: &mlua::Lua) -> mlua::Result<()> {
        if !self.exhausted.load(Ordering::Relaxed) {
            let budget = self.budget.load(Ordering::Relaxed);
            self.trip(lua, budget);
        }
        Err(mlua::Error::external(FuelExhaustedSentinel))
    }

    /// Charges `amount` instruction-fuel units against the active budget, tripping
    /// [`ScriptError::FuelExhausted`] with the exact overflow/trip logic used by the VM interrupt
    /// hook when the budget is exceeded.
    pub fn charge(&self, lua: &mlua::Lua, amount: u64) -> mlua::Result<()> {
        if self.exhausted.load(Ordering::Relaxed) {
            return Err(mlua::Error::external(FuelExhaustedSentinel));
        }
        let new_used = if amount <= (1u64 << 60) {
            let prev = self.used.fetch_add(amount, Ordering::Relaxed);
            prev.saturating_add(amount)
        } else {
            let mut cur = self.used.load(Ordering::Relaxed);
            loop {
                let next = cur.saturating_add(amount);
                match self.used.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break next,
                    Err(actual) => cur = actual,
                }
            }
        };
        let budget = self.budget.load(Ordering::Relaxed);
        if new_used > budget {
            self.trip(lua, budget);
            return Err(mlua::Error::external(FuelExhaustedSentinel));
        }
        Ok(())
    }

    #[cold]
    fn trip(&self, lua: &mlua::Lua, budget: u64) {
        self.exhausted.store(true, Ordering::Relaxed);
        self.effective_limit.store(0, Ordering::Relaxed);
        self.details_dirty.store(true, Ordering::Relaxed);

        let mut found_line: u32 = 0;
        let mut fallback_script: Option<String> = None;
        for level in 0..8 {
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
    pub(crate) base_rng_state: SimRngState,
    pub(crate) staged_rng: SimRng,
    pub(crate) rng_touched: bool,
    pub(crate) staged_cmd_buf: CommandBuffer,
    pub(crate) staged_guards: Vec<GuardEval>,
}

impl StagedHostData {
    #[inline]
    fn touch_rng(&mut self) -> &mut SimRng {
        if !self.rng_touched {
            self.staged_rng.restore(&self.base_rng_state);
            self.rng_touched = true;
        }
        &mut self.staged_rng
    }
}

/// Shared host execution context bridging `tethys.input`, `tethys.rng`, `tethys.guard`,
/// `tethys.tick`, `tethys.dt`, and `cmd:*` to the active system's transactional staging buffers.
#[derive(Debug)]
pub(crate) struct HostContext {
    pub(crate) phase_active: AtomicBool,
    pub(crate) current_tick: AtomicU64,
    pub(crate) current_dt_bits: AtomicU32,
    pub(crate) guards_enabled: AtomicBool,
    pub(crate) host_dirty: AtomicBool,
    pub(crate) input_state: Mutex<ScriptInputState>,
    pub(crate) ui_state: Mutex<ScriptUiSnapshot>,
    pub(crate) nav_world: Mutex<NavWorld>,
    pub(crate) nav_query_config: Mutex<NavQueryConfig>,
    pub(crate) staged: Mutex<StagedHostData>,
}

impl HostContext {
    fn new(guards_enabled: bool, nav_max_expanded_nodes: u32) -> Self {
        let init_rng = SimRng::from_seed_u64(0);
        let base_rng_state = init_rng.snapshot();
        Self {
            phase_active: AtomicBool::new(false),
            current_tick: AtomicU64::new(0),
            current_dt_bits: AtomicU32::new(0.0_f32.to_bits()),
            guards_enabled: AtomicBool::new(guards_enabled),
            host_dirty: AtomicBool::new(false),
            input_state: Mutex::new(ScriptInputState::new()),
            ui_state: Mutex::new(ScriptUiSnapshot::new()),
            nav_world: Mutex::new(NavWorld::None),
            nav_query_config: Mutex::new(NavQueryConfig {
                max_expanded_nodes: nav_max_expanded_nodes,
                ..NavQueryConfig::default()
            }),
            staged: Mutex::new(StagedHostData {
                active: false,
                active_script: String::new(),
                base_rng_state,
                staged_rng: init_rng,
                rng_touched: false,
                staged_cmd_buf: CommandBuffer::new(),
                staged_guards: Vec::new(),
            }),
        }
    }

    pub(crate) fn begin_phase(&self, tick: u64, dt: f32, rng_state: &SimRngState) {
        self.current_tick.store(tick, Ordering::Relaxed);
        let canonical_dt = if dt == 0.0 { 0.0 } else { dt };
        self.current_dt_bits
            .store(canonical_dt.to_bits(), Ordering::Relaxed);
        self.host_dirty.store(false, Ordering::Relaxed);
        self.phase_active.store(true, Ordering::Relaxed);

        let mut staged = self
            .staged
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        staged.active = true;
        staged.base_rng_state = *rng_state;
        staged.rng_touched = false;
        staged.staged_cmd_buf.clear();
        staged.staged_guards.clear();
    }

    #[inline]
    pub(crate) fn prepare_slot(&self, script_id: &str) {
        if self.guards_enabled.load(Ordering::Relaxed) {
            let mut staged = self
                .staged
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            staged.active_script.clear();
            staged.active_script.push_str(script_id);
        }
    }

    pub(crate) fn abort_slot(&self) {
        if self.host_dirty.swap(false, Ordering::Relaxed) {
            let mut staged = self
                .staged
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            staged.rng_touched = false;
            staged.staged_cmd_buf.clear();
            staged.staged_guards.clear();
        }
    }

    pub(crate) fn end_phase(&self) {
        self.phase_active.store(false, Ordering::Relaxed);
        self.host_dirty.store(false, Ordering::Relaxed);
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
    phase_bridge: Arc<SharedPhaseBridge>,
    batch_cache: Option<BatchBufferCache>,
    world_proxy_key: mlua::RegistryKey,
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
    ///
    /// # Cross-Thread & Multi-Run Determinism Guarantees
    /// - Luau `0.709` string (`luaS_hash`), numeric (`hashnum`, `-0.0` normalized to `+0.0`),
    ///   boolean (`hashboolean`), and vector (`hashvec`, `-0.0` normalized to `0`) table hashing is
    ///   100% seedless and independent of OS entropy or thread addresses.
    /// - Heap-pointer addresses cannot leak via `tostring` / `string.format` (wrapped with
    ///   deterministic type placeholders) or via `pairs` / `next` table iteration (`pairs` and
    ///   `next` fastcalls are disabled and wrapped to reject reference-typed keys whose bucket
    ///   placement uses `hashpointer`).
    /// - All host tables (`tethys`, `tethys.input`, `tethys.rng`, `world`, `cmd`) are populated in
    ///   fixed lexicographic key order and frozen read-only prior to `lua.sandbox(true)`.
    pub fn new(config: ScriptVmConfig) -> ScriptResult<Self> {
        let lua = mlua::Lua::new();
        let fuel_state = Arc::new(FuelState::new(
            config.fuel_budget,
            config.fuel_cost_per_interrupt,
        ));
        let host_ctx = Arc::new(HostContext::new(
            config.guards_enabled,
            config.nav_max_expanded_nodes,
        ));
        let phase_bridge = Arc::new(SharedPhaseBridge::new());

        let compiler = Self::build_compiler(&config);
        lua.set_compiler(compiler);

        Self::install_sandbox_and_globals(&lua, &fuel_state, &host_ctx).map_err(|err| {
            ScriptError::RuntimeError {
                script: "<vm_init>".to_owned(),
                message: err.to_string(),
            }
        })?;

        let world_proxy_key =
            Self::install_world_proxy(&lua, &fuel_state, &phase_bridge).map_err(|err| {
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

        if config.memory_limit_bytes > 0 {
            lua.set_memory_limit(config.memory_limit_bytes)
                .map_err(|err| ScriptError::RuntimeError {
                    script: "<vm_init>".to_owned(),
                    message: err.to_string(),
                })?;
        }

        Ok(Self {
            lua,
            config,
            fuel_state,
            host_ctx,
            phase_bridge,
            batch_cache: Some(batch_cache),
            world_proxy_key,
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

        // 3. Deterministic address-free `tostring` and `string.format`, plus fuel-metered
        //    allocation-heavy standard library built-ins (`string.rep`, `table.create`,
        //    `buffer.create`).
        let raw_tostring: mlua::Function = globals.get("tostring")?;
        let det_tostring = lua.create_function(move |lua, args: mlua::MultiValue| {
            let Some(first) = args.front() else {
                return raw_tostring.call::<mlua::String>(());
            };
            if let Some(placeholder) = deterministic_placeholder(first) {
                return lua.create_string(placeholder);
            }
            raw_tostring.call::<mlua::String>(first.clone())
        })?;
        globals.set("tostring", det_tostring)?;

        // 3b. Deterministic `next` and `pairs`: Luau hashes primitive keys (strings, numbers,
        //     booleans, vectors) deterministically without per-VM random seeds, whereas reference
        //     keys (tables, functions, userdata, buffers, threads) hash by raw heap pointer
        //     (`hashpointer`). Wrapping `next` and `pairs` (with fastcalls disabled) rejects
        //     reference-typed table keys during iteration so heap layout can never influence
        //     execution order across parallel `rayon` worker threads.
        let raw_next: mlua::Function = globals.get("next")?;
        let det_next = lua.create_function(
            move |_lua, (tbl, key): (mlua::Table, Option<mlua::Value>)| {
                if let Some(ref k) = key
                    && deterministic_placeholder(k).is_some()
                {
                    return Err(mlua::Error::RuntimeError(
                        "iterating table with non-primitive key is forbidden for determinism"
                            .to_owned(),
                    ));
                }
                let out = raw_next.call::<mlua::MultiValue>((tbl, key))?;
                if let Some(next_key) = out.front()
                    && deterministic_placeholder(next_key).is_some()
                {
                    return Err(mlua::Error::RuntimeError(
                        "iterating table with non-primitive key is forbidden for determinism"
                            .to_owned(),
                    ));
                }
                Ok(out)
            },
        )?;
        let det_next_for_pairs = det_next.clone();
        let det_pairs = lua.create_function(move |_lua, tbl: mlua::Table| {
            Ok((det_next_for_pairs.clone(), tbl, mlua::Value::Nil))
        })?;
        globals.set("next", det_next)?;
        globals.set("pairs", det_pairs)?;

        if let mlua::Value::Table(string_tbl) = globals.get::<mlua::Value>("string")? {
            let raw_format: mlua::Function = string_tbl.get("format")?;
            let det_format = lua.create_function(move |lua, args: mlua::MultiValue| {
                let has_non_primitive = args
                    .iter()
                    .skip(1)
                    .any(|v| deterministic_placeholder(v).is_some());
                if !has_non_primitive {
                    return raw_format.call::<mlua::MultiValue>(args);
                }
                let mut mapped = Vec::with_capacity(args.len());
                for (idx, val) in args.into_iter().enumerate() {
                    if idx >= 1 {
                        if let Some(placeholder) = deterministic_placeholder(&val) {
                            mapped.push(mlua::Value::String(lua.create_string(placeholder)?));
                            continue;
                        }
                    }
                    mapped.push(val);
                }
                raw_format.call::<mlua::MultiValue>(mlua::MultiValue::from_vec(mapped))
            })?;
            string_tbl.set("format", det_format)?;

            let raw_rep: mlua::Function = string_tbl.get("rep")?;
            let rep_fuel = Arc::clone(fuel_state);
            let metered_rep = lua.create_function(move |lua, args: mlua::MultiValue| {
                let requested_bytes = estimate_string_rep_bytes(&args);
                let base = rep_fuel.cost_per_interrupt.load(Ordering::Relaxed);
                let cost = base.saturating_add(requested_bytes / 16);
                rep_fuel.charge(lua, cost)?;
                raw_rep.call::<mlua::MultiValue>(args)
            })?;
            string_tbl.set("rep", metered_rep)?;
        }

        if let mlua::Value::Table(table_tbl) = globals.get::<mlua::Value>("table")? {
            let raw_table_create: mlua::Function = table_tbl.get("create")?;
            let tbl_fuel = Arc::clone(fuel_state);
            let metered_table_create =
                lua.create_function(move |lua, args: mlua::MultiValue| {
                    let count = args.front().map_or(0, extract_requested_nonneg_u64);
                    let requested_bytes = count.saturating_mul(16);
                    let base = tbl_fuel.cost_per_interrupt.load(Ordering::Relaxed);
                    let cost = base.saturating_add(requested_bytes / 16);
                    tbl_fuel.charge(lua, cost)?;
                    raw_table_create.call::<mlua::MultiValue>(args)
                })?;
            table_tbl.set("create", metered_table_create)?;
        }

        if let mlua::Value::Table(buffer_tbl) = globals.get::<mlua::Value>("buffer")? {
            let raw_buffer_create: mlua::Function = buffer_tbl.get("create")?;
            let buf_fuel = Arc::clone(fuel_state);
            let metered_buffer_create =
                lua.create_function(move |lua, args: mlua::MultiValue| {
                    let requested_bytes = args.front().map_or(0, extract_requested_nonneg_u64);
                    let base = buf_fuel.cost_per_interrupt.load(Ordering::Relaxed);
                    let cost = base.saturating_add(requested_bytes / 16);
                    buf_fuel.charge(lua, cost)?;
                    raw_buffer_create.call::<mlua::MultiValue>(args)
                })?;
            buffer_tbl.set("create", metered_buffer_create)?;
        }

        // 4. Uncatchable `pcall` & `xpcall` (Rev 1 Amendment #3.1) with a single cached `xpcall`
        //    error-handler trampoline and a stack of active user `RegistryKey` slots.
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
        let xpcall_stack: Arc<Mutex<Vec<mlua::RegistryKey>>> = Arc::new(Mutex::new(Vec::new()));
        let handler_fuel = Arc::clone(fuel_state);
        let handler_stack = Arc::clone(&xpcall_stack);
        let cached_xpcall_handler =
            lua.create_function(move |lua, err_args: mlua::MultiValue| {
                if handler_fuel.is_exhausted() {
                    return Err(mlua::Error::external(FuelExhaustedSentinel));
                }
                let user_handler: mlua::Function = {
                    let stack = handler_stack
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let key = stack.last().ok_or_else(|| {
                        mlua::Error::RuntimeError(
                            "internal xpcall handler stack underflow".to_owned(),
                        )
                    })?;
                    lua.registry_value(key)?
                };
                let out = user_handler.call::<mlua::MultiValue>(err_args);
                if handler_fuel.is_exhausted() {
                    return Err(mlua::Error::external(FuelExhaustedSentinel));
                }
                out
            })?;
        let cached_xpcall_handler_key = Arc::new(lua.create_registry_value(cached_xpcall_handler)?);

        let xpcall_fuel = Arc::clone(fuel_state);
        let safe_xpcall = lua.create_function(move |lua, args: mlua::MultiValue| {
            if xpcall_fuel.is_exhausted() {
                return Err(mlua::Error::external(FuelExhaustedSentinel));
            }
            let mut args_vec: Vec<mlua::Value> = args.into_vec();
            if let Some(mlua::Value::Function(user_handler)) = args_vec.get(1).cloned() {
                let user_key = lua.create_registry_value(user_handler)?;
                xpcall_stack
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(user_key);
                let _guard = XpcallHandlerStackGuard {
                    lua,
                    stack: &xpcall_stack,
                };
                let cached_fn: mlua::Function = lua.registry_value(&cached_xpcall_handler_key)?;
                args_vec[1] = mlua::Value::Function(cached_fn);
                let res = raw_xpcall.call::<mlua::MultiValue>(mlua::MultiValue::from_vec(args_vec));
                if xpcall_fuel.is_exhausted() {
                    return Err(mlua::Error::external(FuelExhaustedSentinel));
                }
                res
            } else {
                let res = raw_xpcall.call::<mlua::MultiValue>(mlua::MultiValue::from_vec(args_vec));
                if xpcall_fuel.is_exhausted() {
                    return Err(mlua::Error::external(FuelExhaustedSentinel));
                }
                res
            }
        })?;
        globals.set("xpcall", safe_xpcall)?;

        // 5. Pre-build frozen `tethys` global (`anim`, `audio`, `dt`, `guard`, `input`, `nav`,
        //    `rng`, `tick`, `ui`) once at VM init.
        let tethys_tbl = Self::build_tethys_global(lua, fuel_state, host_ctx)?;
        globals.set("tethys", tethys_tbl)?;

        // 6. Enable Luau sandbox mode, freeze the thread global table against runtime writes, and
        //    keep `safeenv` active so `LOP_GETIMPORT` and `LOP_FASTCALL*` (`buffer.*`, `math.*`)
        //    execute on their inline VM fast paths.
        lua.sandbox(true)?;
        let sandboxed_globals = lua.globals();
        sandboxed_globals.set_readonly(true);
        sandboxed_globals.set_safeenv(true);
        Ok(())
    }

    fn build_compiler(config: &ScriptVmConfig) -> mlua::Compiler {
        mlua::Compiler::new()
            .set_optimization_level(config.optimization_level)
            .set_debug_level(config.debug_level)
            .set_type_info_level(1)
            .set_disabled_builtins(DISABLED_FASTCALL_BUILTINS.iter().copied())
            .set_mutable_globals(["pairs", "next"])
    }

    fn build_tethys_global(
        lua: &mlua::Lua,
        fuel_state: &Arc<FuelState>,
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
                    let v = staged.touch_rng().next_f32();
                    ctx.host_dirty.store(true, Ordering::Relaxed);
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
                    let v = staged.touch_rng().next_f64();
                    ctx.host_dirty.store(true, Ordering::Relaxed);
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
                    let out = staged.touch_rng().next_u32();
                    ctx.host_dirty.store(true, Ordering::Relaxed);
                    Ok(out)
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
                    let out = staged.touch_rng().next_u64();
                    ctx.host_dirty.store(true, Ordering::Relaxed);
                    Ok(out)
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
                let out = staged.touch_rng().next_bool();
                ctx.host_dirty.store(true, Ordering::Relaxed);
                Ok(out)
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
                    // Check invalid range before advancing/marking `rng_touched`, or restore base if untouched before error!
                    let was_touched = staged.rng_touched;
                    let val = match staged.touch_rng().range_u32(min, max) {
                        Ok(val) => val,
                        Err(err) => {
                            if !was_touched {
                                staged.rng_touched = false;
                            }
                            return Err(mlua::Error::RuntimeError(err.to_string()));
                        }
                    };
                    ctx.host_dirty.store(true, Ordering::Relaxed);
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
                    let was_touched = staged.rng_touched;
                    let val = match staged.touch_rng().range_i32(min, max) {
                        Ok(val) => val,
                        Err(err) => {
                            if !was_touched {
                                staged.rng_touched = false;
                            }
                            return Err(mlua::Error::RuntimeError(err.to_string()));
                        }
                    };
                    ctx.host_dirty.store(true, Ordering::Relaxed);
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
                    let was_touched = staged.rng_touched;
                    let v = match staged.touch_rng().range_f32(min, max) {
                        Ok(v) => v,
                        Err(err) => {
                            if !was_touched {
                                staged.rng_touched = false;
                            }
                            return Err(mlua::Error::RuntimeError(err.to_string()));
                        }
                    };
                    ctx.host_dirty.store(true, Ordering::Relaxed);
                    Ok(if v == 0.0 { 0.0 } else { v })
                })?,
            )?;
        }
        rng_tbl.set_readonly(true);

        let anim_tbl = Self::build_tethys_anim_table(lua)?;
        let audio_tbl = Self::build_tethys_audio_table(lua)?;
        let input_tbl = Self::build_tethys_input_table(lua, host_ctx)?;
        let nav_tbl = Self::build_tethys_nav_table(lua, fuel_state, host_ctx)?;
        let ui_tbl = Self::build_tethys_ui_table(lua, host_ctx)?;

        let tethys_tbl = lua.create_table_with_capacity(0, 9)?;
        tethys_tbl.set("anim", anim_tbl)?;
        tethys_tbl.set("audio", audio_tbl)?;
        {
            let ctx = Arc::clone(host_ctx);
            tethys_tbl.set(
                "dt",
                lua.create_function(move |_lua, ()| {
                    Ok(f32::from_bits(ctx.current_dt_bits.load(Ordering::Relaxed)))
                })?,
            )?;
        }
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
                        ctx.host_dirty.store(true, Ordering::Relaxed);
                        Ok(condition)
                    },
                )?,
            )?;
        }
        tethys_tbl.set("input", input_tbl)?;
        tethys_tbl.set("nav", nav_tbl)?;
        tethys_tbl.set("rng", rng_tbl)?;
        {
            let ctx = Arc::clone(host_ctx);
            tethys_tbl.set(
                "tick",
                lua.create_function(move |_lua, ()| Ok(ctx.current_tick.load(Ordering::Relaxed)))?,
            )?;
        }
        tethys_tbl.set("ui", ui_tbl)?;
        tethys_tbl.set_readonly(true);
        Ok(tethys_tbl)
    }

    fn build_tethys_anim_table(lua: &mlua::Lua) -> mlua::Result<mlua::Table> {
        let anim_tbl = lua.create_table_with_capacity(0, 7)?;
        anim_tbl.set("FLAG_LOOP", tethys_sim::SKELETAL_ANIM_FLAG_LOOP)?;
        anim_tbl.set(
            "PLAYER_FLAG_FINISHED",
            tethys_sim::ANIM_PLAYER_FLAG_FINISHED,
        )?;
        anim_tbl.set("PLAYER_FLAG_LOOP", tethys_sim::ANIM_PLAYER_FLAG_LOOP)?;
        anim_tbl.set("PLAYER_FLAG_PLAYING", tethys_sim::ANIM_PLAYER_FLAG_PLAYING)?;
        anim_tbl.set(
            "clip_id",
            lua.create_function(move |_lua, args: mlua::MultiValue| {
                let tag = parse_single_string_arg(&args, "tethys.anim.clip_id", "tag_name")?;
                let tag_str = tag.to_str()?;
                Ok(tethys_sim::anim_clip_id(&tag_str))
            })?,
        )?;
        anim_tbl.set(
            "event_id",
            lua.create_function(move |_lua, args: mlua::MultiValue| {
                let name = parse_single_string_arg(&args, "tethys.anim.event_id", "name")?;
                let name_str = name.to_str()?;
                Ok(tethys_sim::anim_event_id(&name_str))
            })?,
        )?;
        anim_tbl.set(
            "socket_id",
            lua.create_function(move |_lua, args: mlua::MultiValue| {
                let name = parse_single_string_arg(&args, "tethys.anim.socket_id", "name")?;
                let name_str = name.to_str()?;
                Ok(tethys_sim::anim_socket_id(&name_str))
            })?,
        )?;
        anim_tbl.set_readonly(true);
        Ok(anim_tbl)
    }

    fn build_tethys_nav_table(
        lua: &mlua::Lua,
        fuel_state: &Arc<FuelState>,
        host_ctx: &Arc<HostContext>,
    ) -> mlua::Result<mlua::Table> {
        let nav_tbl = lua.create_table_with_capacity(0, 3)?;
        {
            let ctx = Arc::clone(host_ctx);
            let fuel = Arc::clone(fuel_state);
            nav_tbl.set(
                "find_path",
                lua.create_function(move |lua, args: mlua::MultiValue| {
                    if !ctx.phase_active.load(Ordering::Relaxed) {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.nav.find_path cannot be called outside system execution"
                                .to_owned(),
                        ));
                    }
                    let coords = parse_nav_f32_args::<6>(
                        &args,
                        "tethys.nav.find_path",
                        "sx: number, sy: number, sz: number, gx: number, gy: number, gz: number",
                    )?;
                    fuel.charge(lua, BASE_NAV_CALL_FUEL)?;
                    if coords.iter().any(|c| !c.is_finite()) {
                        return Ok(mlua::Value::Nil);
                    }
                    let nav_world = ctx
                        .nav_world
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .clone();
                    if nav_world.is_none() {
                        return Ok(mlua::Value::Nil);
                    }
                    let query_cfg = *ctx
                        .nav_query_config
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let res = nav_world.find_path_with_config(
                        [coords[0], coords[1], coords[2]],
                        [coords[3], coords[4], coords[5]],
                        query_cfg,
                    );
                    let node_cost =
                        u64::from(res.nodes_expanded).saturating_mul(FUEL_PER_EXPANDED_NODE);
                    if node_cost > 0 {
                        fuel.charge(lua, node_cost)?;
                    }
                    if res.waypoints.is_empty() {
                        return Ok(mlua::Value::Nil);
                    }
                    let tbl = lua.create_table_with_capacity(res.waypoints.len(), 0)?;
                    for (idx, w) in res.waypoints.iter().enumerate() {
                        let vec = mlua::Vector::new(
                            canonicalize_zero_f32(w[0]),
                            canonicalize_zero_f32(w[1]),
                            canonicalize_zero_f32(w[2]),
                        );
                        tbl.raw_set(idx + 1, vec)?;
                    }
                    Ok(mlua::Value::Table(tbl))
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            let fuel = Arc::clone(fuel_state);
            nav_tbl.set(
                "is_walkable",
                lua.create_function(move |lua, args: mlua::MultiValue| {
                    if !ctx.phase_active.load(Ordering::Relaxed) {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.nav.is_walkable cannot be called outside system execution"
                                .to_owned(),
                        ));
                    }
                    let coords = parse_nav_f32_args::<3>(
                        &args,
                        "tethys.nav.is_walkable",
                        "x: number, y: number, z: number",
                    )?;
                    fuel.charge(lua, BASE_NAV_CALL_FUEL)?;
                    if coords.iter().any(|c| !c.is_finite()) {
                        return Ok(false);
                    }
                    let nav_world = ctx
                        .nav_world
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .clone();
                    if nav_world.is_none() {
                        return Ok(false);
                    }
                    Ok(nav_world.is_walkable(coords))
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            let fuel = Arc::clone(fuel_state);
            nav_tbl.set(
                "nearest_point",
                lua.create_function(move |lua, args: mlua::MultiValue| {
                    if !ctx.phase_active.load(Ordering::Relaxed) {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.nav.nearest_point cannot be called outside system execution"
                                .to_owned(),
                        ));
                    }
                    let coords = parse_nav_f32_args::<3>(
                        &args,
                        "tethys.nav.nearest_point",
                        "x: number, y: number, z: number",
                    )?;
                    fuel.charge(lua, BASE_NAV_CALL_FUEL)?;
                    if coords.iter().any(|c| !c.is_finite()) {
                        return Ok(mlua::Value::Nil);
                    }
                    let nav_world = ctx
                        .nav_world
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .clone();
                    if nav_world.is_none() {
                        return Ok(mlua::Value::Nil);
                    }
                    match nav_world.nearest_point(coords) {
                        Some(p) => Ok(mlua::Value::Vector(mlua::Vector::new(
                            canonicalize_zero_f32(p[0]),
                            canonicalize_zero_f32(p[1]),
                            canonicalize_zero_f32(p[2]),
                        ))),
                        None => Ok(mlua::Value::Nil),
                    }
                })?,
            )?;
        }
        nav_tbl.set_readonly(true);
        Ok(nav_tbl)
    }

    fn build_tethys_audio_table(lua: &mlua::Lua) -> mlua::Result<mlua::Table> {
        let audio_tbl = lua.create_table_with_capacity(0, 1)?;
        audio_tbl.set(
            "cue_id",
            lua.create_function(move |_lua, args: mlua::MultiValue| {
                let asset = parse_single_string_arg(&args, "tethys.audio.cue_id", "asset_id")?;
                let asset_str = asset.to_str()?;
                tethys_sim::sound_cue_id(&asset_str)
                    .map_err(|err| mlua::Error::RuntimeError(err.to_string()))
            })?,
        )?;
        audio_tbl.set_readonly(true);
        Ok(audio_tbl)
    }

    fn build_tethys_ui_table(
        lua: &mlua::Lua,
        host_ctx: &Arc<HostContext>,
    ) -> mlua::Result<mlua::Table> {
        let ui_tbl = lua.create_table_with_capacity(0, 3)?;
        {
            let ctx = Arc::clone(host_ctx);
            ui_tbl.set(
                "action_just_pressed",
                lua.create_function(move |_lua, args: mlua::MultiValue| {
                    if !ctx.phase_active.load(Ordering::Relaxed) {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.ui.action_just_pressed cannot be called outside system execution"
                                .to_owned(),
                        ));
                    }
                    let action = parse_single_string_arg(
                        &args,
                        "tethys.ui.action_just_pressed",
                        "action",
                    )?;
                    let action_str = action.to_str()?;
                    let state = ctx
                        .ui_state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    Ok(state.action_just_pressed(&action_str))
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            ui_tbl.set(
                "is_modal_active",
                lua.create_function(move |_lua, args: mlua::MultiValue| {
                    if !ctx.phase_active.load(Ordering::Relaxed) {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.ui.is_modal_active cannot be called outside system execution"
                                .to_owned(),
                        ));
                    }
                    match args.len() {
                        0 => {}
                        1 if matches!(args.front(), Some(mlua::Value::Table(_))) => {}
                        _ => {
                            return Err(mlua::Error::RuntimeError(
                                "tethys.ui.is_modal_active expects no arguments".to_owned(),
                            ));
                        }
                    }
                    let state = ctx
                        .ui_state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    Ok(state.is_modal_active())
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            ui_tbl.set(
                "is_visible",
                lua.create_function(move |_lua, args: mlua::MultiValue| {
                    if !ctx.phase_active.load(Ordering::Relaxed) {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.ui.is_visible cannot be called outside system execution"
                                .to_owned(),
                        ));
                    }
                    let node_id =
                        parse_single_string_arg(&args, "tethys.ui.is_visible", "node_id")?;
                    let node_str = node_id.to_str()?;
                    let state = ctx
                        .ui_state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    Ok(state.is_visible(&node_str))
                })?,
            )?;
        }
        ui_tbl.set_readonly(true);
        Ok(ui_tbl)
    }

    fn build_tethys_input_table(
        lua: &mlua::Lua,
        host_ctx: &Arc<HostContext>,
    ) -> mlua::Result<mlua::Table> {
        let input_tbl = lua.create_table_with_capacity(0, 4)?;
        {
            let ctx = Arc::clone(host_ctx);
            input_tbl.set(
                "is_pressed",
                lua.create_function(move |_lua, args: mlua::MultiValue| {
                    if !ctx.phase_active.load(Ordering::Relaxed) {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.input.is_pressed cannot be called outside system execution"
                                .to_owned(),
                        ));
                    }
                    let action = parse_input_action_arg(&args, "tethys.input.is_pressed")?;
                    let action_str = action.to_str()?;
                    let state = ctx
                        .input_state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    Ok(state.is_pressed(&action_str))
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            input_tbl.set(
                "just_pressed",
                lua.create_function(move |_lua, args: mlua::MultiValue| {
                    if !ctx.phase_active.load(Ordering::Relaxed) {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.input.just_pressed cannot be called outside system execution"
                                .to_owned(),
                        ));
                    }
                    let action = parse_input_action_arg(&args, "tethys.input.just_pressed")?;
                    let action_str = action.to_str()?;
                    let state = ctx
                        .input_state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    Ok(state.just_pressed(&action_str))
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            input_tbl.set(
                "just_released",
                lua.create_function(move |_lua, args: mlua::MultiValue| {
                    if !ctx.phase_active.load(Ordering::Relaxed) {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.input.just_released cannot be called outside system execution"
                                .to_owned(),
                        ));
                    }
                    let action = parse_input_action_arg(&args, "tethys.input.just_released")?;
                    let action_str = action.to_str()?;
                    let state = ctx
                        .input_state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    Ok(state.just_released(&action_str))
                })?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            input_tbl.set(
                "value",
                lua.create_function(move |_lua, args: mlua::MultiValue| {
                    if !ctx.phase_active.load(Ordering::Relaxed) {
                        return Err(mlua::Error::RuntimeError(
                            "tethys.input.value cannot be called outside system execution"
                                .to_owned(),
                        ));
                    }
                    let action = parse_input_action_arg(&args, "tethys.input.value")?;
                    let action_str = action.to_str()?;
                    let state = ctx
                        .input_state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let v = state.value(&action_str);
                    Ok(if v == 0.0 { 0.0 } else { v })
                })?,
            )?;
        }
        input_tbl.set_readonly(true);
        Ok(input_tbl)
    }

    fn install_world_proxy(
        lua: &mlua::Lua,
        fuel_state: &Arc<FuelState>,
        phase_bridge: &Arc<SharedPhaseBridge>,
    ) -> mlua::Result<mlua::RegistryKey> {
        let world_tbl = lua.create_table_with_capacity(0, 3)?;
        {
            let bridge = Arc::clone(phase_bridge);
            world_tbl.raw_set(
                "anim_events",
                lua.create_function(move |lua, _self_world: mlua::Value| {
                    execute_bridged_anim_events(lua, &bridge)
                })?,
            )?;
        }
        {
            let bridge = Arc::clone(phase_bridge);
            world_tbl.raw_set(
                "collisions",
                lua.create_function(move |lua, _self_world: mlua::Value| {
                    execute_bridged_collisions(lua, &bridge)
                })?,
            )?;
        }
        {
            let bridge = Arc::clone(phase_bridge);
            let fuel = Arc::clone(fuel_state);
            world_tbl.raw_set(
                "query",
                lua.create_function(
                    move |lua,
                          (_self_world, comps_tbl, callback): (
                        mlua::Value,
                        mlua::Table,
                        mlua::Function,
                    )| {
                        execute_bridged_query(lua, &bridge, &fuel, &comps_tbl, &callback)
                    },
                )?,
            )?;
        }
        world_tbl.set_readonly(true);
        lua.create_registry_value(world_tbl)
    }

    fn install_cmd_proxy(
        lua: &mlua::Lua,
        host_ctx: &Arc<HostContext>,
    ) -> mlua::Result<mlua::RegistryKey> {
        let cmd_tbl = lua.create_table_with_capacity(0, 6)?;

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
                    ctx.host_dirty.store(true, Ordering::Relaxed);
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
                    ctx.host_dirty.store(true, Ordering::Relaxed);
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
                        ctx.host_dirty.store(true, Ordering::Relaxed);
                        Ok(())
                    },
                )?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            cmd_tbl.set(
                "set_ui_text",
                lua.create_function(
                    move |_lua, (_self, node_id, text): (mlua::Value, mlua::String, mlua::String)| {
                        let node_id_str = node_id.to_str()?.to_owned();
                        let text_str = text.to_str()?.to_owned();
                        let mut staged = ctx
                            .staged
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if !staged.active {
                            return Err(mlua::Error::RuntimeError(
                                "cmd:set_ui_text cannot be called outside system execution"
                                    .to_owned(),
                            ));
                        }
                        staged.staged_cmd_buf.push_set_ui_text(node_id_str, text_str);
                        ctx.host_dirty.store(true, Ordering::Relaxed);
                        Ok(())
                    },
                )?,
            )?;
        }
        {
            let ctx = Arc::clone(host_ctx);
            cmd_tbl.set(
                "set_ui_visible",
                lua.create_function(
                    move |_lua, (_self, node_id, visible): (mlua::Value, mlua::String, bool)| {
                        let node_id_str = node_id.to_str()?.to_owned();
                        let mut staged = ctx
                            .staged
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if !staged.active {
                            return Err(mlua::Error::RuntimeError(
                                "cmd:set_ui_visible cannot be called outside system execution"
                                    .to_owned(),
                            ));
                        }
                        staged
                            .staged_cmd_buf
                            .push_set_ui_visible(node_id_str, visible);
                        ctx.host_dirty.store(true, Ordering::Relaxed);
                        Ok(())
                    },
                )?,
            )?;
        }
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
                        ctx.host_dirty.store(true, Ordering::Relaxed);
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
            fuel_state.charge_interrupt(lua)?;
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
        if !self.fuel_state.is_exhausted() {
            self.fuel_state
                .effective_limit
                .store(budget, Ordering::Relaxed);
        }
    }

    /// Enables or disables `tethys.guard` and `cmd:guard` capture on the VM.
    pub fn set_guards_enabled(&mut self, enabled: bool) {
        self.config.guards_enabled = enabled;
        self.host_ctx
            .guards_enabled
            .store(enabled, Ordering::Relaxed);
    }

    /// Installs the active [`NavWorld`] queried by `tethys.nav.*`.
    pub fn set_nav_world(&mut self, nav_world: NavWorld) {
        *self
            .host_ctx
            .nav_world
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = nav_world;
    }

    /// Updates the [`NavQueryConfig`] used by `tethys.nav.find_path`.
    pub fn set_nav_query_config(&mut self, cfg: NavQueryConfig) {
        self.config.nav_max_expanded_nodes = cfg.max_expanded_nodes;
        *self
            .host_ctx
            .nav_query_config
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = cfg;
    }

    /// Synchronizes the active [`NavQueryConfig`] from a [`tethys_sim::SimWorld`], clamping
    /// `max_expanded_nodes` to `sim_cfg.max_expanded_nodes.min(self.config.nav_max_expanded_nodes)`
    /// without mutating the VM's configured ceiling.
    pub(crate) fn sync_nav_query_config(&mut self, mut sim_cfg: NavQueryConfig) {
        sim_cfg.max_expanded_nodes = sim_cfg
            .max_expanded_nodes
            .min(self.config.nav_max_expanded_nodes);
        *self
            .host_ctx
            .nav_query_config
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = sim_cfg;
    }

    /// Returns the active [`NavQueryConfig`] used by `tethys.nav.find_path`.
    pub fn nav_query_config(&self) -> NavQueryConfig {
        *self
            .host_ctx
            .nav_query_config
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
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
        self.batch_cache
            .as_ref()
            .expect("BatchBufferCache is always present outside active phase execution")
    }

    /// Returns a mutable reference to the cached [`BatchBufferCache`].
    #[inline]
    pub fn batch_cache_mut(&mut self) -> &mut BatchBufferCache {
        self.batch_cache
            .as_mut()
            .expect("BatchBufferCache is always present outside active phase execution")
    }

    #[inline]
    pub(crate) fn host_ctx(&self) -> &Arc<HostContext> {
        &self.host_ctx
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn split_execution_parts(
        &mut self,
    ) -> (
        &mlua::Lua,
        &ScriptVmConfig,
        &Arc<FuelState>,
        &Arc<HostContext>,
        &Arc<SharedPhaseBridge>,
        &mlua::RegistryKey,
        &mlua::RegistryKey,
        &mut Option<BatchBufferCache>,
    ) {
        (
            &self.lua,
            &self.config,
            &self.fuel_state,
            &self.host_ctx,
            &self.phase_bridge,
            &self.world_proxy_key,
            &self.cmd_proxy_key,
            &mut self.batch_cache,
        )
    }

    /// Compiles UTF-8 Luau `source` (stripping any leading UTF-8 BOM) into Luau bytecode using
    /// the configured optimization and debug levels.
    pub fn compile_bytecode(&self, script_id: &str, source: &str) -> ScriptResult<Vec<u8>> {
        let source_no_bom = source.strip_prefix('\u{FEFF}').unwrap_or(source);
        Self::build_compiler(&self.config)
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
    if let Some(mut exhausted) = fuel_state.take_triggered() {
        fuel_state.clear_exhausted();
        if exhausted.script.is_empty() {
            exhausted.script = script_id.to_owned();
        }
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

struct XpcallHandlerStackGuard<'a> {
    lua: &'a mlua::Lua,
    stack: &'a Mutex<Vec<mlua::RegistryKey>>,
}

impl Drop for XpcallHandlerStackGuard<'_> {
    fn drop(&mut self) {
        let popped = self
            .stack
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop();
        if let Some(key) = popped {
            let _ = self.lua.remove_registry_value(key);
        }
    }
}

#[inline]
fn parse_single_string_arg(
    args: &mlua::MultiValue,
    fn_name: &str,
    param_name: &str,
) -> mlua::Result<mlua::String> {
    match args.len() {
        1 => match args.front() {
            Some(mlua::Value::String(s)) => Ok(s.clone()),
            _ => Err(mlua::Error::RuntimeError(format!(
                "{fn_name} expects ({param_name}: string)"
            ))),
        },
        2 if matches!(args.front(), Some(mlua::Value::Table(_))) => match args.get(1) {
            Some(mlua::Value::String(s)) => Ok(s.clone()),
            _ => Err(mlua::Error::RuntimeError(format!(
                "{fn_name} expects ({param_name}: string)"
            ))),
        },
        _ => Err(mlua::Error::RuntimeError(format!(
            "{fn_name} expects ({param_name}: string)"
        ))),
    }
}

fn parse_input_action_arg(args: &mlua::MultiValue, fn_name: &str) -> mlua::Result<mlua::String> {
    parse_single_string_arg(args, fn_name, "action")
}

#[inline]
fn parse_nav_f32_args<const N: usize>(
    args: &mlua::MultiValue,
    fn_name: &str,
    signature: &str,
) -> mlua::Result<[f32; N]> {
    let offset = if args.len() == N + 1 && matches!(args.front(), Some(mlua::Value::Table(_))) {
        1
    } else if args.len() == N {
        0
    } else {
        return Err(mlua::Error::RuntimeError(format!(
            "{fn_name} expects ({signature})"
        )));
    };
    let mut out = [0.0f32; N];
    for (i, slot) in out.iter_mut().enumerate() {
        let Some(val) = args.get(offset + i) else {
            return Err(mlua::Error::RuntimeError(format!(
                "{fn_name} expects ({signature})"
            )));
        };
        *slot = match val {
            mlua::Value::Number(n) => *n as f32,
            mlua::Value::Integer(n) => *n as f32,
            _ => {
                return Err(mlua::Error::RuntimeError(format!(
                    "{fn_name} expects ({signature})"
                )));
            }
        };
    }
    Ok(out)
}

#[inline]
fn deterministic_placeholder(val: &mlua::Value) -> Option<&'static str> {
    match val {
        mlua::Value::Nil
        | mlua::Value::Boolean(_)
        | mlua::Value::Integer(_)
        | mlua::Value::Number(_)
        | mlua::Value::String(_)
        | mlua::Value::Vector(_) => None,
        mlua::Value::Table(_) => Some("<table>"),
        mlua::Value::Function(_) => Some("<function>"),
        mlua::Value::UserData(_) | mlua::Value::LightUserData(_) | mlua::Value::Error(_) => {
            Some("<userdata>")
        }
        mlua::Value::Buffer(_) => Some("<buffer>"),
        mlua::Value::Thread(_) => Some("<thread>"),
        mlua::Value::Other(_) => Some("<other>"),
    }
}

#[inline]
fn extract_requested_nonneg_u64(val: &mlua::Value) -> u64 {
    match val {
        mlua::Value::Integer(i) => u64::try_from(*i).unwrap_or(0),
        mlua::Value::Number(f) => float_to_clamped_nonneg_u64(*f),
        mlua::Value::String(s) => s
            .to_str()
            .ok()
            .and_then(|txt| txt.trim().parse::<f64>().ok())
            .map_or(0, float_to_clamped_nonneg_u64),
        _ => 0,
    }
}

#[inline]
fn float_to_clamped_nonneg_u64(f: f64) -> u64 {
    if f.is_nan() || f <= 0.0 {
        0
    } else if f >= (u64::MAX as f64) {
        u64::MAX
    } else {
        f as u64
    }
}

#[inline]
fn estimate_coercible_string_len(val: &mlua::Value) -> Option<u64> {
    match val {
        mlua::Value::String(s) => Some(s.as_bytes().len() as u64),
        mlua::Value::Integer(i) => Some(i.to_string().len() as u64),
        mlua::Value::Number(n) => Some(n.to_string().len() as u64),
        _ => None,
    }
}

fn estimate_string_rep_bytes(args: &mlua::MultiValue) -> u64 {
    let Some(s_val) = args.front() else {
        return 0;
    };
    let Some(n_val) = args.get(1) else {
        return 0;
    };
    let count = extract_requested_nonneg_u64(n_val);
    if count == 0 {
        return 0;
    }
    let Some(s_len) = estimate_coercible_string_len(s_val) else {
        return 0;
    };
    let sep_len = match args.get(2) {
        None | Some(mlua::Value::Nil) => 0,
        Some(sep_val) => {
            let Some(len) = estimate_coercible_string_len(sep_val) else {
                return 0;
            };
            len
        }
    };
    s_len
        .saturating_mul(count)
        .saturating_add(sep_len.saturating_mul(count.saturating_sub(1)))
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

    #[test]
    fn string_format_masks_non_primitive_heap_pointers_on_direct_and_method_calls() {
        let vm = ScriptVm::new(ScriptVmConfig::default()).unwrap();
        let lua = vm.lua();

        let direct_tbl: String = lua
            .load(r#"return string.format("%*", {})"#)
            .eval()
            .unwrap();
        assert_eq!(direct_tbl, "<table>");
        assert!(!direct_tbl.contains("0x"));

        let method_tbl: String = lua.load(r#"return ("%*"):format({})"#).eval().unwrap();
        assert_eq!(method_tbl, "<table>");
        assert!(!method_tbl.contains("0x"));

        let multi: String = lua
            .load(
                r#"
                local fn = function() end
                local buf = buffer.create(8)
                local a = string.format("%* %* %* %d", { x = 1 }, fn, buf, 99)
                local b = ("%*|%*"):format(fn, buf)
                return a .. " // " .. b
                "#,
            )
            .eval()
            .unwrap();
        assert_eq!(
            multi,
            "<table> <function> <buffer> 99 // <function>|<buffer>"
        );
        assert!(!multi.contains("0x"));
    }

    #[test]
    fn allocation_heavy_builtins_trip_uncatchable_fuel_exhausted_and_respect_memory_limit() {
        let mut vm = ScriptVm::new(ScriptVmConfig::default()).unwrap();
        let budget = vm.config().fuel_budget;

        // 1. `string.rep("x", 10_000_000)` aborts with `FuelExhausted` (uncatchable even in `pcall`).
        let rep_src = concat!(
            "--!strict\n",
            "local M = {}\n",
            "function M.boom(): string\n",
            "    local _, s = pcall(function()\n",
            "        return string.rep('x', 10000000)\n",
            "    end)\n",
            "    return tostring(s)\n",
            "end\n",
            "return M\n",
        );
        let rep_bc = vm.compile_bytecode("rep_dos.luau", rep_src).unwrap();
        let rep_mod = vm.load_module_bytecode("rep_dos.luau", &rep_bc).unwrap();
        let rep_fn: mlua::Function = rep_mod.get("boom").unwrap();
        vm.fuel_state().reset("rep_dos.luau", budget, 16);
        let rep_err = rep_fn.call::<String>(()).unwrap_err();
        let rep_mapped = map_vm_error("rep_dos.luau", vm.fuel_state(), budget, &rep_err);
        assert_eq!(
            rep_mapped,
            ScriptError::FuelExhausted(ScriptFuelExhausted {
                script: "rep_dos.luau".to_owned(),
                line: 5,
                budget,
            })
        );

        // 2. `buffer.create(100_000_000)` aborts with `FuelExhausted`.
        let buf_src = concat!(
            "--!strict\n",
            "local M = {}\n",
            "function M.boom(): number\n",
            "    local b = buffer.create(100000000)\n",
            "    return buffer.len(b)\n",
            "end\n",
            "return M\n",
        );
        let buf_bc = vm.compile_bytecode("buf_dos.luau", buf_src).unwrap();
        let buf_mod = vm.load_module_bytecode("buf_dos.luau", &buf_bc).unwrap();
        let buf_fn: mlua::Function = buf_mod.get("boom").unwrap();
        vm.fuel_state().reset("buf_dos.luau", budget, 16);
        let buf_err = buf_fn.call::<i64>(()).unwrap_err();
        let buf_mapped = map_vm_error("buf_dos.luau", vm.fuel_state(), budget, &buf_err);
        assert_eq!(
            buf_mapped,
            ScriptError::FuelExhausted(ScriptFuelExhausted {
                script: "buf_dos.luau".to_owned(),
                line: 4,
                budget,
            })
        );

        // 3. `table.create(1_000_000)` aborts with `FuelExhausted`.
        let tbl_src = concat!(
            "--!strict\n",
            "local M = {}\n",
            "function M.boom(): number\n",
            "    local t = table.create(1000000, 0)\n",
            "    return #t\n",
            "end\n",
            "return M\n",
        );
        let tbl_bc = vm.compile_bytecode("tbl_dos.luau", tbl_src).unwrap();
        let tbl_mod = vm.load_module_bytecode("tbl_dos.luau", &tbl_bc).unwrap();
        let tbl_fn: mlua::Function = tbl_mod.get("boom").unwrap();
        vm.fuel_state().reset("tbl_dos.luau", budget, 16);
        let tbl_err = tbl_fn.call::<i64>(()).unwrap_err();
        let tbl_mapped = map_vm_error("tbl_dos.luau", vm.fuel_state(), budget, &tbl_err);
        assert_eq!(
            tbl_mapped,
            ScriptError::FuelExhausted(ScriptFuelExhausted {
                script: "tbl_dos.luau".to_owned(),
                line: 4,
                budget,
            })
        );

        // 4. Hard VM `memory_limit_bytes` cap blocks allocations even when fuel budget is huge.
        let capped_vm = ScriptVm::new(ScriptVmConfig {
            fuel_budget: u64::MAX / 2,
            memory_limit_bytes: 2 * 1024 * 1024,
            ..ScriptVmConfig::default()
        })
        .unwrap();
        capped_vm
            .fuel_state()
            .reset("mem_cap.luau", u64::MAX / 2, 16);
        let mem_err = capped_vm
            .lua()
            .load("return buffer.create(8 * 1024 * 1024)")
            .eval::<mlua::Value>()
            .unwrap_err();
        assert!(matches!(
            map_vm_error(
                "mem_cap.luau",
                capped_vm.fuel_state(),
                u64::MAX / 2,
                &mem_err
            ),
            ScriptError::RuntimeError { .. }
        ));
    }

    #[test]
    fn cached_safe_xpcall_supports_nested_handlers_and_extra_arguments() {
        let vm = ScriptVm::new(ScriptVmConfig::default()).unwrap();
        let lua = vm.lua();

        let result: String = lua
            .load(
                r#"
                local ok, msg = xpcall(
                    function(a, b)
                        local inner_ok, inner_msg = xpcall(
                            function(x)
                                error("inner:" .. tostring(x), 0)
                            end,
                            function(e)
                                return "handled_inner(" .. tostring(e) .. ")"
                            end,
                            a + b
                        )
                        assert(not inner_ok)
                        error("outer_after_" .. tostring(inner_msg), 0)
                    end,
                    function(outer_err)
                        local nested_in_handler_ok, nested_val = xpcall(
                            function() error("in_handler", 0) end,
                            function(he) return "h2(" .. tostring(he) .. ")" end
                        )
                        assert(not nested_in_handler_ok)
                        return tostring(outer_err) .. "+" .. tostring(nested_val)
                    end,
                    10,
                    25
                )
                assert(not ok)
                return tostring(msg)
                "#,
            )
            .eval()
            .unwrap();
        assert_eq!(result, "outer_after_handled_inner(inner:35)+h2(in_handler)");
    }

    #[test]
    fn tethys_input_is_frozen_and_pairs_rejects_pointer_hashed_reference_keys() {
        let vm = ScriptVm::new(ScriptVmConfig::default()).unwrap();
        let lua = vm.lua();

        // `tethys.input` is read-only and rejects writes or calls outside system execution.
        assert!(lua.load("tethys.input.extra = 1").exec().is_err());
        assert!(
            lua.load("return tethys.input.is_pressed('jump')")
                .exec()
                .is_err()
        );

        // Primitive-keyed `pairs` iteration is deterministic across distinct VM instances.
        let vm_b = ScriptVm::new(ScriptVmConfig::default()).unwrap();
        let iter_src = r#"
            local t = { alpha = 1, beta = 2, gamma = 3, [10] = 4, [true] = 5 }
            local out = {}
            for k, v in pairs(t) do
                table.insert(out, tostring(k) .. "=" .. tostring(v))
            end
            return table.concat(out, ",")
        "#;
        let out_a: String = lua.load(iter_src).eval().unwrap();
        let out_b: String = vm_b.lua().load(iter_src).eval().unwrap();
        assert_eq!(out_a, out_b);

        // Reference-keyed `pairs` / `next` iteration is deterministically rejected so heap
        // addresses (`hashpointer`) can never leak into script execution order.
        let ref_key_err = lua
            .load(
                r#"
                local k = {}
                local t = { [k] = 123 }
                for _key, _val in pairs(t) do end
                "#,
            )
            .exec()
            .unwrap_err();
        assert!(
            ref_key_err
                .to_string()
                .contains("non-primitive key is forbidden for determinism"),
            "unexpected error: {ref_key_err}"
        );
    }
}
