//! Transactional [`ScriptRuntime`], atomic `<= 5 ms` bytecode hot-reload, and
//! [`tethys_sim::SimWorld`] / [`tethys_sim::SimSystem`] integration.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use tethys_ecs::World;
use tethys_sim::{SimClock, SimError, SimPhase, SimResult, SimSystem, SimWorld};

use crate::batch::{ActivePhaseState, BatchBufferCache, SharedPhaseBridge, StagedCommitQueue};
use crate::command_buffer::{
    CommandBuffer, ComponentOverrideMap, DefaultPrefabSpawner, PrefabSpawner, PreparedSpawn,
};
use crate::error::{ScriptError, ScriptFuelExhausted, ScriptResult};
use crate::events::{AudioCmd, GuardBuffer, GuardEval};
use crate::schema::{ComponentCatalog, ComponentSchemaFile};
use crate::validator::{ValidatedScript, validate_script};
use crate::vm::{HostContext, ScriptVm, ScriptVmConfig, map_vm_error};

/// Simulation phase in which a Luau script system executes.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum ScriptPhase {
    /// Phase 2 ([`SimPhase::ScriptPrePhysics`]): executes before animation, navigation, and physics.
    PrePhysics,
    /// Phase 6 ([`SimPhase::ScriptPostPhysics`]): executes after physics step and collision emission.
    PostPhysics,
}

impl ScriptPhase {
    /// Maps this script phase to its corresponding [`SimPhase`] in the 9-phase `FixedMain` loop.
    pub const fn sim_phase(self) -> SimPhase {
        match self {
            Self::PrePhysics => SimPhase::ScriptPrePhysics,
            Self::PostPhysics => SimPhase::ScriptPostPhysics,
        }
    }

    /// Returns the preferred phase-specific Luau module entry function name.
    pub const fn primary_entry_name(self) -> &'static str {
        match self {
            Self::PrePhysics => "on_pre_physics",
            Self::PostPhysics => "on_post_physics",
        }
    }

    /// Returns the fallback Luau module entry function name (`"tick"`).
    pub const fn fallback_entry_name(self) -> &'static str {
        "tick"
    }
}

#[derive(Copy, Clone, Debug)]
struct ScriptSlotRef {
    phase: ScriptPhase,
    index: usize,
}

struct LoadedScript {
    script_id: String,
    script_id_arc: Arc<str>,
    phase: ScriptPhase,
    validated: ValidatedScript,
    module_key: mlua::RegistryKey,
    entry_fn_key: mlua::RegistryKey,
    last_fuel_used: u64,
}

impl core::fmt::Debug for LoadedScript {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LoadedScript")
            .field("script_id", &self.script_id)
            .field("phase", &self.phase)
            .field("validated", &self.validated)
            .field("last_fuel_used", &self.last_fuel_used)
            .finish()
    }
}

/// Transactional Luau gameplay runtime owning a sandboxed [`ScriptVm`], sealed
/// [`ComponentCatalog`], ordered `PrePhysics` / `PostPhysics` script slots, deferred prefab
/// spawner, [`GuardBuffer`], and emitted [`AudioCmd`] queue.
pub struct ScriptRuntime {
    vm: ScriptVm,
    catalog: Arc<ComponentCatalog>,
    pre_physics_scripts: Vec<LoadedScript>,
    post_physics_scripts: Vec<LoadedScript>,
    slot_index: BTreeMap<String, ScriptSlotRef>,
    default_spawner: DefaultPrefabSpawner,
    custom_spawner: Option<Box<dyn PrefabSpawner>>,
    guards: GuardBuffer,
    audio_cmds: Vec<AudioCmd>,
    staged_commits: StagedCommitQueue,
    commit_cmd_scratch: CommandBuffer,
    commit_prepared_spawns_scratch: Vec<PreparedSpawn>,
    commit_guards_scratch: Vec<GuardEval>,
    last_error: Option<ScriptError>,
}

const _: () = {
    fn assert_send<T: Send>() {}
    let _ = assert_send::<ScriptRuntime>;
    let _ = assert_send::<ScriptPhaseSystem>;
};

impl core::fmt::Debug for ScriptRuntime {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ScriptRuntime")
            .field("vm", &self.vm)
            .field("catalog_len", &self.catalog.len())
            .field("pre_physics_count", &self.pre_physics_scripts.len())
            .field("post_physics_count", &self.post_physics_scripts.len())
            .field("guards_enabled", &self.guards.is_enabled())
            .field("audio_cmds_len", &self.audio_cmds.len())
            .finish()
    }
}

impl ScriptRuntime {
    /// Creates a new [`ScriptRuntime`] from a sealed [`ComponentCatalog`] and [`ScriptVmConfig`].
    pub fn new(catalog: ComponentCatalog, config: ScriptVmConfig) -> ScriptResult<Self> {
        let guards_enabled = config.guards_enabled;
        let vm = ScriptVm::new(config)?;
        Ok(Self {
            vm,
            catalog: Arc::new(catalog),
            pre_physics_scripts: Vec::new(),
            post_physics_scripts: Vec::new(),
            slot_index: BTreeMap::new(),
            default_spawner: DefaultPrefabSpawner::new(),
            custom_spawner: None,
            guards: GuardBuffer::new(guards_enabled),
            audio_cmds: Vec::new(),
            staged_commits: StagedCommitQueue::new(),
            commit_cmd_scratch: CommandBuffer::new(),
            commit_prepared_spawns_scratch: Vec::new(),
            commit_guards_scratch: Vec::new(),
            last_error: None,
        })
    }

    /// Creates a [`ScriptRuntime`] with [`ScriptVmConfig::default`].
    pub fn with_defaults(catalog: ComponentCatalog) -> ScriptResult<Self> {
        Self::new(catalog, ScriptVmConfig::default())
    }

    /// Builds a [`ComponentCatalog`] from a sealed [`World`] and optional [`ComponentSchemaFile`],
    /// then constructs a [`ScriptRuntime`].
    pub fn from_sealed_world(
        world: &World,
        schema: Option<&ComponentSchemaFile>,
        config: ScriptVmConfig,
    ) -> ScriptResult<Self> {
        let catalog = ComponentCatalog::from_sealed_world(world, schema)?;
        Self::new(catalog, config)
    }

    /// Returns a shared reference to the underlying [`ScriptVm`].
    #[inline]
    pub fn vm(&self) -> &ScriptVm {
        &self.vm
    }

    /// Returns a mutable reference to the underlying [`ScriptVm`].
    #[inline]
    pub fn vm_mut(&mut self) -> &mut ScriptVm {
        &mut self.vm
    }

    /// Returns a shared reference to the active [`ComponentCatalog`].
    #[inline]
    pub fn catalog(&self) -> &ComponentCatalog {
        &self.catalog
    }

    /// Returns a shared reference to the runtime's [`ScriptVmConfig`].
    #[inline]
    pub fn config(&self) -> &ScriptVmConfig {
        self.vm.config()
    }

    /// Updates the per-system instruction-fuel budget for subsequent executions.
    pub fn set_fuel_budget(&mut self, budget: u64) {
        self.vm.set_fuel_budget(budget);
    }

    /// Enables or disables `tethys.guard` and `cmd:guard` capture across both the VM and
    /// [`GuardBuffer`].
    pub fn set_guards_enabled(&mut self, enabled: bool) {
        self.vm.set_guards_enabled(enabled);
        self.guards.set_enabled(enabled);
    }

    /// Returns `true` if guard recording is currently enabled.
    #[inline]
    pub fn guards_enabled(&self) -> bool {
        self.guards.is_enabled()
    }

    /// Returns a shared reference to the committed [`GuardBuffer`].
    #[inline]
    pub fn guards(&self) -> &GuardBuffer {
        &self.guards
    }

    /// Returns a mutable reference to the committed [`GuardBuffer`].
    #[inline]
    pub fn guards_mut(&mut self) -> &mut GuardBuffer {
        &mut self.guards
    }

    /// Clears all committed guard evaluations while retaining allocated capacity.
    pub fn clear_guards(&mut self) {
        self.guards.clear();
    }

    /// Returns all committed [`AudioCmd`]s accumulated in the runtime buffer.
    #[inline]
    pub fn audio_cmds(&self) -> &[AudioCmd] {
        &self.audio_cmds
    }

    /// Clears all accumulated [`AudioCmd`]s while retaining capacity.
    pub fn clear_audio_cmds(&mut self) {
        self.audio_cmds.clear();
    }

    /// Drains and returns all accumulated [`AudioCmd`]s in FIFO emission order.
    pub fn drain_audio_cmds(&mut self) -> Vec<AudioCmd> {
        core::mem::take(&mut self.audio_cmds)
    }

    /// Registers a prefab definition on the built-in [`DefaultPrefabSpawner`].
    pub fn register_prefab(&mut self, name: impl Into<String>, components: ComponentOverrideMap) {
        self.default_spawner.register_prefab(name, components);
    }

    /// Replaces the active prefab spawner with a custom [`PrefabSpawner`] implementation.
    pub fn set_prefab_spawner(&mut self, spawner: Box<dyn PrefabSpawner>) {
        self.custom_spawner = Some(spawner);
    }

    /// Returns the most recent [`ScriptError`] encountered during system execution, if any.
    #[inline]
    pub fn last_error(&self) -> Option<&ScriptError> {
        self.last_error.as_ref()
    }

    /// Takes and clears the most recent [`ScriptError`] encountered during system execution.
    #[inline]
    pub fn take_last_error(&mut self) -> Option<ScriptError> {
        self.last_error.take()
    }

    /// Returns `true` if a script with `script_id` is currently loaded.
    #[inline]
    pub fn has_script(&self, script_id: &str) -> bool {
        self.slot_index.contains_key(script_id)
    }

    /// Returns the total number of loaded scripts across all phases.
    #[inline]
    pub fn script_count(&self) -> usize {
        self.slot_index.len()
    }

    /// Returns the [`ScriptPhase`] in which `script_id` is registered, if loaded.
    pub fn script_phase(&self, script_id: &str) -> Option<ScriptPhase> {
        self.slot_index.get(script_id).map(|slot| slot.phase)
    }

    /// Returns the static validation metadata for `script_id`, if loaded.
    pub fn validated_metadata(&self, script_id: &str) -> Option<&ValidatedScript> {
        let slot_ref = *self.slot_index.get(script_id)?;
        Some(&self.slot(slot_ref).validated)
    }

    /// Returns the instruction fuel consumed by `script_id` during its most recent committed run.
    pub fn last_fuel_used(&self, script_id: &str) -> Option<u64> {
        let slot_ref = *self.slot_index.get(script_id)?;
        Some(self.slot(slot_ref).last_fuel_used)
    }

    fn slot(&self, slot_ref: ScriptSlotRef) -> &LoadedScript {
        match slot_ref.phase {
            ScriptPhase::PrePhysics => &self.pre_physics_scripts[slot_ref.index],
            ScriptPhase::PostPhysics => &self.post_physics_scripts[slot_ref.index],
        }
    }

    fn slot_mut(&mut self, slot_ref: ScriptSlotRef) -> &mut LoadedScript {
        match slot_ref.phase {
            ScriptPhase::PrePhysics => &mut self.pre_physics_scripts[slot_ref.index],
            ScriptPhase::PostPhysics => &mut self.post_physics_scripts[slot_ref.index],
        }
    }

    /// Validates, compiles, freezes, and registers a new Luau system script in `phase`.
    ///
    /// Scripts execute in exact registration order within their declared [`ScriptPhase`].
    pub fn load_script(
        &mut self,
        script_id: &str,
        phase: ScriptPhase,
        source: &str,
    ) -> ScriptResult<ValidatedScript> {
        if self.slot_index.contains_key(script_id) {
            return Err(ScriptError::RuntimeError {
                script: script_id.to_owned(),
                message: format!("script '{script_id}' is already loaded; use hot_reload instead"),
            });
        }

        let validated = validate_script(
            script_id,
            source,
            Some(&self.catalog),
            &self.vm.config().validator,
        )?;
        let bytecode = self.vm.compile_bytecode(script_id, source)?;
        let module_tbl = self.vm.load_module_bytecode(script_id, &bytecode)?;
        let entry_fn = resolve_entry_function(&module_tbl, phase, script_id, false)?;

        let module_key = self
            .vm
            .lua()
            .create_registry_value(module_tbl)
            .map_err(|err| ScriptError::RuntimeError {
                script: script_id.to_owned(),
                message: err.to_string(),
            })?;
        let entry_fn_key = match self.vm.lua().create_registry_value(entry_fn) {
            Ok(key) => key,
            Err(err) => {
                let _ = self.vm.lua().remove_registry_value(module_key);
                return Err(ScriptError::RuntimeError {
                    script: script_id.to_owned(),
                    message: err.to_string(),
                });
            }
        };

        let loaded = LoadedScript {
            script_id: script_id.to_owned(),
            script_id_arc: Arc::from(script_id),
            phase,
            validated: validated.clone(),
            module_key,
            entry_fn_key,
            last_fuel_used: self.vm.last_fuel_used(),
        };

        let slots = match phase {
            ScriptPhase::PrePhysics => &mut self.pre_physics_scripts,
            ScriptPhase::PostPhysics => &mut self.post_physics_scripts,
        };
        let index = slots.len();
        slots.push(loaded);
        self.slot_index
            .insert(script_id.to_owned(), ScriptSlotRef { phase, index });

        Ok(validated)
    }

    /// Alias for [`Self::load_script`] registering a validated script in `phase`.
    pub fn register_script(
        &mut self,
        script_id: &str,
        phase: ScriptPhase,
        source: &str,
    ) -> ScriptResult<ValidatedScript> {
        self.load_script(script_id, phase, source)
    }

    /// Atomically hot-reloads an already registered script (`<= 5 ms`) with zero ECS state loss.
    ///
    /// Validates `new_source`, compiles fresh Luau bytecode, evaluates and recursively freezes the
    /// module export table, verifies the phase entry function exists, and swaps the live
    /// `RegistryKey` handles atomically. On any validation, compile, fuel, or missing-entrypoint
    /// error, the previously active script remains completely untouched.
    pub fn hot_reload(
        &mut self,
        script_id: &str,
        new_source: &str,
    ) -> ScriptResult<ValidatedScript> {
        let slot_ref = *self
            .slot_index
            .get(script_id)
            .ok_or_else(|| ScriptError::UnknownScript(script_id.to_owned()))?;

        let validated = validate_script(
            script_id,
            new_source,
            Some(&self.catalog),
            &self.vm.config().validator,
        )?;

        let bytecode =
            self.vm
                .compile_bytecode(script_id, new_source)
                .map_err(|err| match err {
                    ScriptError::RuntimeError { message, .. } => ScriptError::HotReloadFailed {
                        script: script_id.to_owned(),
                        reason: message,
                    },
                    other => other,
                })?;

        let module_tbl =
            self.vm
                .load_module_bytecode(script_id, &bytecode)
                .map_err(|err| match err {
                    ScriptError::RuntimeError { message, .. } => ScriptError::HotReloadFailed {
                        script: script_id.to_owned(),
                        reason: message,
                    },
                    other => other,
                })?;

        let entry_fn = resolve_entry_function(&module_tbl, slot_ref.phase, script_id, true)?;

        let new_module_key = self
            .vm
            .lua()
            .create_registry_value(module_tbl)
            .map_err(|err| ScriptError::HotReloadFailed {
                script: script_id.to_owned(),
                reason: err.to_string(),
            })?;
        let new_entry_key = match self.vm.lua().create_registry_value(entry_fn) {
            Ok(key) => key,
            Err(err) => {
                let _ = self.vm.lua().remove_registry_value(new_module_key);
                return Err(ScriptError::HotReloadFailed {
                    script: script_id.to_owned(),
                    reason: err.to_string(),
                });
            }
        };

        let reload_fuel = self.vm.last_fuel_used();
        let (old_module_key, old_entry_key) = {
            let slot = self.slot_mut(slot_ref);
            let old_mod = core::mem::replace(&mut slot.module_key, new_module_key);
            let old_ent = core::mem::replace(&mut slot.entry_fn_key, new_entry_key);
            slot.validated = validated.clone();
            slot.last_fuel_used = reload_fuel;
            (old_mod, old_ent)
        };

        let _ = self.vm.lua().remove_registry_value(old_module_key);
        let _ = self.vm.lua().remove_registry_value(old_entry_key);

        Ok(validated)
    }

    /// Executes all registered [`ScriptPhase::PrePhysics`] scripts in registration order.
    pub fn run_pre_physics(&mut self, world: &mut World) -> ScriptResult<()> {
        self.run_phase(ScriptPhase::PrePhysics, world)
    }

    /// Executes all registered [`ScriptPhase::PostPhysics`] scripts in registration order.
    pub fn run_post_physics(&mut self, world: &mut World) -> ScriptResult<()> {
        self.run_phase(ScriptPhase::PostPhysics, world)
    }

    /// Executes all registered scripts for `phase` transactionally in registration order.
    pub fn run_phase(&mut self, phase: ScriptPhase, world: &mut World) -> ScriptResult<()> {
        let scripts_len = match phase {
            ScriptPhase::PrePhysics => self.pre_physics_scripts.len(),
            ScriptPhase::PostPhysics => self.post_physics_scripts.len(),
        };
        if scripts_len == 0 {
            return Ok(());
        }

        let scripts: &[LoadedScript] = match phase {
            ScriptPhase::PrePhysics => &self.pre_physics_scripts,
            ScriptPhase::PostPhysics => &self.post_physics_scripts,
        };
        let spawner: &dyn PrefabSpawner = match self.custom_spawner.as_deref() {
            Some(custom) => custom,
            None => &self.default_spawner,
        };
        let catalog_arc: &Arc<ComponentCatalog> = &self.catalog;
        let catalog_ref: &ComponentCatalog = catalog_arc;
        let staged_commits_mut: &mut StagedCommitQueue = &mut self.staged_commits;
        let commit_cmd_scratch: &mut CommandBuffer = &mut self.commit_cmd_scratch;
        let commit_prepared_spawns: &mut Vec<PreparedSpawn> =
            &mut self.commit_prepared_spawns_scratch;
        let commit_guards_scratch: &mut Vec<GuardEval> = &mut self.commit_guards_scratch;
        let guards_out: &mut GuardBuffer = &mut self.guards;
        let audio_cmds_out: &mut Vec<AudioCmd> = &mut self.audio_cmds;
        let last_error_out: &mut Option<ScriptError> = &mut self.last_error;

        let (
            lua,
            config,
            fuel_state,
            host_ctx,
            phase_bridge,
            world_proxy_key,
            cmd_proxy_key,
            vm_batch_cache,
        ) = self.vm.split_execution_parts();
        let active_budget = config.fuel_budget;
        let cost_per_interrupt = config.fuel_cost_per_interrupt;

        let world_proxy: mlua::Table =
            lua.registry_value(world_proxy_key)
                .map_err(|err| ScriptError::RuntimeError {
                    script: scripts[0].script_id.clone(),
                    message: err.to_string(),
                })?;
        let cmd_proxy: mlua::Table =
            lua.registry_value(cmd_proxy_key)
                .map_err(|err| ScriptError::RuntimeError {
                    script: scripts[0].script_id.clone(),
                    message: err.to_string(),
                })?;

        let mut inline_fuels = [0u64; 16];
        let mut spill_fuels: Vec<u64> = if scripts_len > 16 {
            vec![0u64; scripts_len]
        } else {
            Vec::new()
        };
        let mut completed_slots = 0usize;
        let mut latest_vm_fuel: Option<u64> = None;

        let phase_result: ScriptResult<()> = {
            let _lease = PhaseBridgeLease::acquire(
                phase_bridge,
                host_ctx,
                catalog_arc,
                scripts,
                world,
                vm_batch_cache,
                staged_commits_mut,
            );

            let mut run_res: ScriptResult<()> = Ok(());
            for (index, slot) in scripts.iter().enumerate() {
                let script_id = slot.script_id.as_str();
                phase_bridge.active_slot.store(index, Ordering::Relaxed);

                let entry_fn = match lua.registry_value::<mlua::Function>(&slot.entry_fn_key) {
                    Ok(func) => func,
                    Err(err) => {
                        let script_err = ScriptError::RuntimeError {
                            script: script_id.to_owned(),
                            message: err.to_string(),
                        };
                        *last_error_out = Some(script_err.clone());
                        run_res = Err(script_err);
                        break;
                    }
                };

                host_ctx.prepare_slot(script_id);
                fuel_state.reset_fast(active_budget, cost_per_interrupt);

                let call_res = entry_fn.call::<()>((world_proxy.clone(), cmd_proxy.clone()));
                let fuel_used = fuel_state.used();
                let exhausted_after = fuel_state.is_exhausted();

                let rollback = || {
                    phase_bridge
                        .has_staged_writes
                        .store(false, Ordering::Relaxed);
                    {
                        let mut state = phase_bridge
                            .state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        state.staged_commits.clear();
                        if let Some(ref mut cache) = state.batch_cache {
                            cache.mark_rollback_dirty();
                        }
                    }
                    host_ctx.abort_slot();
                    fuel_state.clear_exhausted();
                };

                if let Err(ref lua_err) = call_res {
                    let err = map_vm_error(script_id, fuel_state, active_budget, lua_err);
                    rollback();
                    *last_error_out = Some(err.clone());
                    run_res = Err(err);
                    break;
                }

                if exhausted_after {
                    let mut payload =
                        fuel_state
                            .take_triggered()
                            .unwrap_or_else(|| ScriptFuelExhausted {
                                script: script_id.to_owned(),
                                line: 0,
                                budget: active_budget,
                            });
                    if payload.script.is_empty() {
                        payload.script = script_id.to_owned();
                    }
                    rollback();
                    let err = ScriptError::FuelExhausted(payload);
                    *last_error_out = Some(err.clone());
                    run_res = Err(err);
                    break;
                }

                let has_writes = phase_bridge
                    .has_staged_writes
                    .swap(false, Ordering::Relaxed);
                let host_was_dirty = host_ctx.host_dirty.swap(false, Ordering::Relaxed);

                if has_writes || host_was_dirty {
                    commit_cmd_scratch.clear();
                    commit_guards_scratch.clear();
                    commit_prepared_spawns.clear();

                    let next_rng_state = if host_was_dirty {
                        let mut staged = host_ctx
                            .staged
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let rng_snap = if staged.rng_touched {
                            staged.rng_touched = false;
                            Some(staged.staged_rng.snapshot())
                        } else {
                            None
                        };
                        if !staged.staged_cmd_buf.is_empty() {
                            core::mem::swap(commit_cmd_scratch, &mut staged.staged_cmd_buf);
                        }
                        if !staged.staged_guards.is_empty() {
                            core::mem::swap(commit_guards_scratch, &mut staged.staged_guards);
                        }
                        rng_snap
                    } else {
                        None
                    };

                    // All-or-nothing Pre-validation & Commit Phase.
                    let commit_outcome: ScriptResult<()> = {
                        let mut state_guard = phase_bridge
                            .state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let ActivePhaseState {
                            world: ref mut world_mut,
                            batch_cache: ref mut cache_opt,
                            staged_commits: ref mut staged_mut,
                            ..
                        } = *state_guard;
                        let abort_commit =
                            |cache: &mut Option<BatchBufferCache>,
                             staged: &mut StagedCommitQueue,
                             cmds: &mut CommandBuffer,
                             guards: &mut Vec<GuardEval>,
                             prepared: &mut Vec<PreparedSpawn>| {
                                cmds.clear();
                                guards.clear();
                                prepared.clear();
                                staged.clear();
                                if let Some(c) = cache.as_mut() {
                                    c.mark_rollback_dirty();
                                }
                                host_ctx.abort_slot();
                                fuel_state.clear_exhausted();
                            };

                        let has_cmds = !commit_cmd_scratch.is_empty();
                        if !staged_mut.is_empty()
                            && !staged_mut.is_all_from_live_query()
                            && let Err(err) = staged_mut.validate(world_mut, catalog_ref)
                        {
                            abort_commit(
                                cache_opt,
                                staged_mut,
                                commit_cmd_scratch,
                                commit_guards_scratch,
                                commit_prepared_spawns,
                            );
                            Err(err)
                        } else if has_cmds
                            && let Err(err) = commit_cmd_scratch.prepare_into(
                                world_mut,
                                catalog_ref,
                                spawner,
                                commit_prepared_spawns,
                            )
                        {
                            abort_commit(
                                cache_opt,
                                staged_mut,
                                commit_cmd_scratch,
                                commit_guards_scratch,
                                commit_prepared_spawns,
                            );
                            Err(err)
                        } else {
                            let batch_res = if staged_mut.is_empty() {
                                Ok(())
                            } else {
                                staged_mut.commit_prevalidated_into(world_mut)
                            };

                            if let Err(err) = batch_res {
                                abort_commit(
                                    cache_opt,
                                    staged_mut,
                                    commit_cmd_scratch,
                                    commit_guards_scratch,
                                    commit_prepared_spawns,
                                );
                                Err(err)
                            } else {
                                if let Some(ref rng_state) = next_rng_state {
                                    world_mut.set_rng_state(rng_state);
                                }
                                for eval in commit_guards_scratch.drain(..) {
                                    guards_out.record(eval);
                                }
                                if has_cmds {
                                    let apply_res = commit_cmd_scratch.apply_prepared(
                                        world_mut,
                                        catalog_ref,
                                        spawner,
                                        commit_prepared_spawns,
                                        audio_cmds_out,
                                        guards_out,
                                    );
                                    commit_prepared_spawns.clear();
                                    commit_cmd_scratch.clear();
                                    apply_res
                                } else {
                                    Ok(())
                                }
                            }
                        }
                    };

                    if let Err(err) = commit_outcome {
                        *last_error_out = Some(err.clone());
                        run_res = Err(err);
                        break;
                    }

                    if let Some(snap) = next_rng_state {
                        let mut staged = host_ctx
                            .staged
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        staged.base_rng_state = snap;
                    }
                }

                fuel_state.clear_exhausted();
                if scripts_len <= 16 {
                    inline_fuels[index] = fuel_used;
                } else {
                    spill_fuels[index] = fuel_used;
                }
                completed_slots = index + 1;
                latest_vm_fuel = Some(fuel_used);
            }

            run_res
        };

        if let Some(vm_fuel) = latest_vm_fuel {
            self.vm.set_last_fuel_used(vm_fuel);
        }
        let scripts_mut = match phase {
            ScriptPhase::PrePhysics => &mut self.pre_physics_scripts,
            ScriptPhase::PostPhysics => &mut self.post_physics_scripts,
        };
        for (idx, slot) in scripts_mut.iter_mut().take(completed_slots).enumerate() {
            slot.last_fuel_used = if scripts_len <= 16 {
                inline_fuels[idx]
            } else {
                spill_fuels[idx]
            };
        }

        phase_result
    }

    /// Executes one full 9-phase fixed-timestep simulation tick on `sim`, running registered
    /// [`ScriptPhase::PrePhysics`] scripts during [`SimPhase::ScriptPrePhysics`] and
    /// [`ScriptPhase::PostPhysics`] scripts during [`SimPhase::ScriptPostPhysics`].
    pub fn step_sim_world(&mut self, sim: &mut SimWorld) -> ScriptResult<u64> {
        let mut captured_script_err: Option<ScriptError> = None;
        let step_result = sim.step_with_phase_hook(|phase, world, _ui_tree, _ui_router| {
            let phase_res = match phase {
                SimPhase::ScriptPrePhysics => self.run_pre_physics(world),
                SimPhase::ScriptPostPhysics => self.run_post_physics(world),
                _ => Ok(()),
            };
            if let Err(err) = phase_res {
                let code = err.code();
                captured_script_err = Some(err);
                return Err(SimError::InvalidInputConfig { reason: code });
            }
            Ok(())
        });

        if let Some(err) = captured_script_err {
            return Err(err);
        }
        Ok(step_result?)
    }
}

struct PhaseBridgeLease<'a> {
    phase_bridge: &'a Arc<SharedPhaseBridge>,
    host_ctx: &'a Arc<HostContext>,
    caller_world: &'a mut World,
    vm_batch_cache: &'a mut Option<BatchBufferCache>,
    runtime_staged_commits: &'a mut StagedCommitQueue,
}

impl<'a> PhaseBridgeLease<'a> {
    fn acquire(
        phase_bridge: &'a Arc<SharedPhaseBridge>,
        host_ctx: &'a Arc<HostContext>,
        catalog: &Arc<ComponentCatalog>,
        scripts: &[LoadedScript],
        caller_world: &'a mut World,
        vm_batch_cache: &'a mut Option<BatchBufferCache>,
        runtime_staged_commits: &'a mut StagedCommitQueue,
    ) -> Self {
        let (tick, dt) = match caller_world.resource::<SimClock>() {
            Ok(clock) => (clock.tick(), clock.dt_secs_f32().unwrap_or(0.0)),
            Err(_) => (0, 0.0),
        };
        let initial_rng_state = caller_world.rng_state();
        host_ctx.begin_phase(tick, dt, &initial_rng_state);

        phase_bridge.in_query.store(false, Ordering::Relaxed);
        phase_bridge
            .has_staged_writes
            .store(false, Ordering::Relaxed);
        phase_bridge.active_slot.store(0, Ordering::Relaxed);

        {
            let mut state = phase_bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            runtime_staged_commits.clear();
            core::mem::swap(caller_world, &mut state.world);
            core::mem::swap(runtime_staged_commits, &mut state.staged_commits);
            state.batch_cache = vm_batch_cache.take();
            state.catalog = Some(Arc::clone(catalog));
            state.phase_scripts.clear();
            for s in scripts {
                state.phase_scripts.push(Arc::clone(&s.script_id_arc));
            }
            state.active = true;
        }

        Self {
            phase_bridge,
            host_ctx,
            caller_world,
            vm_batch_cache,
            runtime_staged_commits,
        }
    }
}

impl Drop for PhaseBridgeLease<'_> {
    fn drop(&mut self) {
        self.phase_bridge.in_query.store(false, Ordering::Relaxed);
        self.phase_bridge
            .has_staged_writes
            .store(false, Ordering::Relaxed);
        {
            let mut state = self
                .phase_bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.active = false;
            state.catalog = None;
            state.phase_scripts.clear();
            state.staged_commits.clear();
            core::mem::swap(self.caller_world, &mut state.world);
            core::mem::swap(self.runtime_staged_commits, &mut state.staged_commits);
            *self.vm_batch_cache = state.batch_cache.take();
        }
        self.host_ctx.end_phase();
    }
}

fn resolve_entry_function(
    module_tbl: &mlua::Table,
    phase: ScriptPhase,
    script_id: &str,
    is_hot_reload: bool,
) -> ScriptResult<mlua::Function> {
    let make_err = |reason: String| -> ScriptError {
        if is_hot_reload {
            ScriptError::HotReloadFailed {
                script: script_id.to_owned(),
                reason,
            }
        } else {
            ScriptError::RuntimeError {
                script: script_id.to_owned(),
                message: reason,
            }
        }
    };

    let primary = phase.primary_entry_name();
    match module_tbl.raw_get::<mlua::Value>(primary) {
        Ok(mlua::Value::Function(func)) => return Ok(func),
        Ok(mlua::Value::Nil) => {}
        Ok(other) => {
            return Err(make_err(format!(
                "export '{primary}' must be a function, got {}",
                other.type_name()
            )));
        }
        Err(err) => return Err(make_err(err.to_string())),
    }

    let fallback = phase.fallback_entry_name();
    match module_tbl.raw_get::<mlua::Value>(fallback) {
        Ok(mlua::Value::Function(func)) => Ok(func),
        Ok(mlua::Value::Nil) => Err(make_err(format!(
            "module must export function '{primary}' or fallback '{fallback}'"
        ))),
        Ok(other) => Err(make_err(format!(
            "export '{fallback}' must be a function, got {}",
            other.type_name()
        ))),
        Err(err) => Err(make_err(err.to_string())),
    }
}

/// [`SimSystem`] adapter (`Send`) executing a [`ScriptPhase`] on a shared [`ScriptRuntime`] inside
/// a [`tethys_sim::FixedMainScheduleBuilder`].
pub struct ScriptPhaseSystem {
    name: String,
    phase: ScriptPhase,
    runtime: Arc<Mutex<ScriptRuntime>>,
}

impl core::fmt::Debug for ScriptPhaseSystem {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ScriptPhaseSystem")
            .field("name", &self.name)
            .field("phase", &self.phase)
            .finish()
    }
}

impl ScriptPhaseSystem {
    /// Creates a named [`ScriptPhaseSystem`] bound to `phase` and `runtime`.
    pub fn new(
        name: impl Into<String>,
        phase: ScriptPhase,
        runtime: Arc<Mutex<ScriptRuntime>>,
    ) -> Self {
        Self {
            name: name.into(),
            phase,
            runtime,
        }
    }

    /// Creates a [`ScriptPhase::PrePhysics`] system named `"tethys_script_pre_physics"`.
    pub fn pre_physics(runtime: Arc<Mutex<ScriptRuntime>>) -> Self {
        Self::new(
            "tethys_script_pre_physics",
            ScriptPhase::PrePhysics,
            runtime,
        )
    }

    /// Creates a [`ScriptPhase::PostPhysics`] system named `"tethys_script_post_physics"`.
    pub fn post_physics(runtime: Arc<Mutex<ScriptRuntime>>) -> Self {
        Self::new(
            "tethys_script_post_physics",
            ScriptPhase::PostPhysics,
            runtime,
        )
    }

    /// Returns the [`ScriptPhase`] executed by this system.
    #[inline]
    pub const fn script_phase(&self) -> ScriptPhase {
        self.phase
    }

    /// Returns the corresponding 9-phase [`SimPhase`] for schedule registration.
    #[inline]
    pub const fn sim_phase(&self) -> SimPhase {
        self.phase.sim_phase()
    }

    /// Returns a shared handle to the backing [`ScriptRuntime`].
    #[inline]
    pub fn runtime(&self) -> &Arc<Mutex<ScriptRuntime>> {
        &self.runtime
    }
}

impl SimSystem for ScriptPhaseSystem {
    fn name(&self) -> &str {
        &self.name
    }

    fn run(&mut self, world: &mut World) -> SimResult<()> {
        let mut runtime = self
            .runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match runtime.run_phase(self.phase, world) {
            Ok(()) => Ok(()),
            Err(ScriptError::Ecs(ecs_err)) => Err(SimError::Ecs(ecs_err)),
            Err(ScriptError::Sim(sim_err)) => Err(sim_err),
            Err(other) => {
                let code = other.code();
                runtime.last_error = Some(other);
                Err(SimError::InvalidInputConfig { reason: code })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::register_script_events;
    use crate::schema::ComponentSchemaFile;
    use crate::vm::ScriptVmConfig;
    use tethys_ecs::EntityId;
    use tethys_sim::{
        Collider, FixedMainScheduleBuilder, RigidBody, SimClock, SimWorldBuilder, Transform3D,
        WorldProfileConfig, register_sim_defaults,
    };

    fn build_runtime_fixture() -> (World, ScriptRuntime) {
        let mut world = World::with_seed(2026);
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        register_script_events(&mut world).unwrap();

        let schema_json = r#"{
            "schema_version": 1,
            "components": {
                "Mover": {
                    "fields": [
                        { "name": "speed", "type": "f32", "default": 2.0 },
                        { "name": "steps", "type": "u32", "default": 0 }
                    ]
                }
            }
        }"#;
        let schema = ComponentSchemaFile::from_json_str(schema_json).unwrap();
        schema.stage_into_world(&mut world).unwrap();
        world.seal().unwrap();

        let mut runtime =
            ScriptRuntime::from_sealed_world(&world, Some(&schema), ScriptVmConfig::default())
                .unwrap();

        let mut spark_prefab = ComponentOverrideMap::new();
        spark_prefab.insert(
            "Transform3D".to_owned(),
            BTreeMap::from([("pos".to_owned(), serde_json::json!([0.0, 0.0, 0.0]))]),
        );
        spark_prefab.insert(
            "Mover".to_owned(),
            BTreeMap::from([
                ("speed".to_owned(), serde_json::json!(5.0)),
                ("steps".to_owned(), serde_json::json!(1)),
            ]),
        );
        runtime.register_prefab("Spark", spark_prefab);

        (world, runtime)
    }

    #[test]
    fn transactional_rollback_keeps_world_state_hash_bit_identical_on_error_and_fuel_exhaustion() {
        let (mut world, mut runtime) = build_runtime_fixture();
        runtime.set_fuel_budget(2_048);

        let mover_id = runtime.catalog().by_name("Mover").unwrap().id;
        let mover_default = runtime
            .catalog()
            .by_id(mover_id)
            .unwrap()
            .default_bytes
            .clone();

        let e0 = world.spawn();
        world.insert(e0, Transform3D::default()).unwrap();
        world.insert_raw(e0, mover_id, &mover_default).unwrap();

        let baseline_hash = world.state_hash();
        let baseline_rng = world.rng_state();

        // 1. Runtime error AFTER mutating RNG, batch component buffer, guard, and command buffer.
        let failing_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local r: number = tethys.rng:next_f32()
    tethys.guard("before_crash", true, { roll = r })
    world:query({ "Transform3D", "Mover" }, function(batch)
        buffer.writef32(batch.Transform3D.buffer, 0, 999.0)
        buffer.writeu32(batch.Mover.buffer, batch.Mover.offsets.steps, 42)
    end)
    cmd:spawn("Spark", { Transform3D = { pos = { 10.0, 20.0, 30.0 } } })
    cmd:emit_audio(3, { 1.0, 2.0, 3.0 })
    cmd:guard("deferred_before_crash", true)
    error("boom after mutations")
end

return M
"#;
        runtime
            .load_script("tx_test.luau", ScriptPhase::PrePhysics, failing_src)
            .unwrap();
        let err = runtime.run_pre_physics(&mut world).unwrap_err();
        assert!(matches!(err, ScriptError::RuntimeError { .. }));
        assert_eq!(
            world.state_hash(),
            baseline_hash,
            "World::state_hash() must remain bit-identical after runtime error rollback"
        );
        assert_eq!(world.rng_state(), baseline_rng);
        assert!(runtime.guards().entries().is_empty());
        assert!(runtime.audio_cmds().is_empty());

        // 2. Hot-reload into an infinite-looping `pcall` script that ALSO mutates everything first.
        let fuel_fail_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local _u: number = tethys.rng:next_u32()
    tethys.guard("before_fuel_cutoff", true)
    world:query({ "Transform3D" }, function(batch)
        buffer.writef32(batch.Transform3D.buffer, 4, -777.0)
    end)
    cmd:spawn("Spark")
    cmd:emit_audio(9, 4.0, 5.0, 6.0)
    while true do
        pcall(function()
            while true do end
        end)
    end
end

return M
"#;
        runtime.hot_reload("tx_test.luau", fuel_fail_src).unwrap();
        let fuel_err = runtime.run_pre_physics(&mut world).unwrap_err();
        assert_eq!(
            fuel_err,
            ScriptError::FuelExhausted(ScriptFuelExhausted {
                script: "tx_test.luau".to_owned(),
                line: 15,
                budget: 2_048,
            })
        );
        assert_eq!(
            world.state_hash(),
            baseline_hash,
            "World::state_hash() must remain bit-identical after FuelExhausted rollback"
        );
        assert_eq!(world.rng_state(), baseline_rng);
        assert!(runtime.guards().entries().is_empty());
        assert!(runtime.audio_cmds().is_empty());

        // 3. Hot-reload into a valid script and verify clean recovery + commit.
        let valid_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local roll: number = tethys.rng:next_f32()
    tethys.guard("valid_roll", roll >= 0.0 and roll < 1.0, { roll = roll })
    world:query({ "Transform3D", "Mover" }, function(batch)
        local tbuf = batch.Transform3D.buffer
        local ts: number = batch.Transform3D.stride
        local px: number = batch.Transform3D.offsets.pos_x
        local mbuf = batch.Mover.buffer
        local ms: number = batch.Mover.stride
        local spd_off: number = batch.Mover.offsets.speed
        local stp_off: number = batch.Mover.offsets.steps
        for i = 0, batch.count - 1 do
            local spd: number = buffer.readf32(mbuf, i * ms + spd_off)
            local cur_x: number = buffer.readf32(tbuf, i * ts + px)
            buffer.writef32(tbuf, i * ts + px, cur_x + spd * tethys.dt())
            local steps: number = buffer.readu32(mbuf, i * ms + stp_off)
            buffer.writeu32(mbuf, i * ms + stp_off, steps + 1)
        end
    end)
    cmd:spawn("Spark", { Transform3D = { pos = { 3.0, 4.0, 5.0 } } })
    cmd:emit_audio(11, { 1.0, 2.0, 3.0 })
end

return M
"#;
        runtime.hot_reload("tx_test.luau", valid_src).unwrap();
        runtime.run_pre_physics(&mut world).unwrap();

        assert_ne!(world.state_hash(), baseline_hash);
        assert_ne!(world.rng_state(), baseline_rng);
        assert_eq!(world.entity_count(), 2);
        assert_eq!(runtime.guards().entries().len(), 1);
        assert!(runtime.guards().entries()[0].passed);
        assert_eq!(runtime.audio_cmds().len(), 1);
        assert_eq!(runtime.audio_cmds()[0].event_id, 11);
    }

    #[test]
    fn atomic_hot_reload_preserves_previous_live_script_on_invalid_source_and_toggles_guards() {
        let (mut world, mut runtime) = build_runtime_fixture();
        let e = world.spawn();
        world.insert(e, Transform3D::default()).unwrap();

        let v1_src = r#"
--!strict
local JUMP_VEL: number = 5.0
local M = {}

function M.tick(world: World, _cmd: CommandBuffer): ()
    tethys.guard("jump_guard", JUMP_VEL > 0.0, { v = JUMP_VEL })
    world:query({ "Transform3D" }, function(batch)
        local buf = batch.Transform3D.buffer
        local off: number = batch.Transform3D.offsets.pos_y
        for i = 0, batch.count - 1 do
            local y: number = buffer.readf32(buf, i * batch.Transform3D.stride + off)
            buffer.writef32(buf, i * batch.Transform3D.stride + off, y + JUMP_VEL)
        end
    end)
end

return M
"#;
        runtime
            .load_script("jump.luau", ScriptPhase::PrePhysics, v1_src)
            .unwrap();

        // Guard toggle off -> zero guard entries recorded.
        runtime.set_guards_enabled(false);
        runtime.run_pre_physics(&mut world).unwrap();
        assert!(runtime.guards().entries().is_empty());
        assert_eq!(world.get::<Transform3D>(e).unwrap().unwrap().pos[1], 5.0);

        // Guard toggle on -> records guard with exact 1-based line number.
        runtime.set_guards_enabled(true);
        runtime.run_pre_physics(&mut world).unwrap();
        assert_eq!(runtime.guards().entries().len(), 1);
        assert_eq!(runtime.guards().entries()[0].guard, "jump_guard");
        assert_eq!(runtime.guards().entries()[0].line, 7);
        assert_eq!(world.get::<Transform3D>(e).unwrap().unwrap().pos[1], 10.0);

        // Unknown script hot-reload fails with `UnknownScript`.
        assert_eq!(
            runtime.hot_reload("missing.luau", v1_src).unwrap_err(),
            ScriptError::UnknownScript("missing.luau".to_owned())
        );

        // Invalid static-validation hot-reload (mutable module state) fails and keeps `v1` active.
        let bad_purity = "--!strict\nlocal counter: number = 0\nlocal M = {}\nfunction M.tick() counter += 1 end\nreturn M\n";
        assert!(matches!(
            runtime.hot_reload("jump.luau", bad_purity).unwrap_err(),
            ScriptError::StaticValidationFailed { .. }
        ));

        // Missing entrypoint hot-reload fails with `HotReloadFailed` and keeps `v1` active.
        let missing_entry =
            "--!strict\nlocal M = {}\nfunction M.helper(): number return 1 end\nreturn M\n";
        assert!(matches!(
            runtime.hot_reload("jump.luau", missing_entry).unwrap_err(),
            ScriptError::HotReloadFailed { .. }
        ));

        // `v1` (`+5.0`) still runs untouched!
        runtime.run_pre_physics(&mut world).unwrap();
        assert_eq!(world.get::<Transform3D>(e).unwrap().unwrap().pos[1], 15.0);

        // Valid hot-reload changing `JUMP_VEL` from `5.0` -> `12.0` swaps atomically with zero ECS loss.
        let v2_src = v1_src.replace("5.0", "12.0");
        runtime.hot_reload("jump.luau", &v2_src).unwrap();
        runtime.run_pre_physics(&mut world).unwrap();
        assert_eq!(world.get::<Transform3D>(e).unwrap().unwrap().pos[1], 27.0);
    }

    #[test]
    fn sim_world_and_script_phase_system_integrate_pre_and_post_physics_with_rapier() {
        let catalog = {
            let mut probe = World::new();
            register_sim_defaults(&mut probe, SimClock::HZ_60, WorldProfileConfig::full_3d())
                .unwrap();
            probe.seal().unwrap();
            ComponentCatalog::from_sealed_world(&probe, None).unwrap()
        };

        let mut runtime = ScriptRuntime::with_defaults(catalog).unwrap();
        let pre_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "RigidBody" }, function(batch)
        local buf = batch.RigidBody.buffer
        local s: number = batch.RigidBody.stride
        local vx_off: number = batch.RigidBody.offsets.linear_velocity_x
        if batch.count >= 2 then
            buffer.writef32(buf, 0 * s + vx_off, 10.0)
            buffer.writef32(buf, 1 * s + vx_off, -10.0)
        end
    end)
end

return M
"#;
        let post_src = r#"
--!strict
local M = {}

function M.on_post_physics(world: World, cmd: CommandBuffer): ()
    local col = world:collisions()
    if col.count > 0 then
        local a_idx: number = buffer.readu32(col.buffer, col.offsets.entity_a)
        local a_gen: number = buffer.readu32(col.buffer, col.offsets.entity_a + 4)
        cmd:emit_audio(42, 0.0, 0.0, 0.0, a_idx, a_gen)
        tethys.guard("rapier_collision_seen", tethys.tick() >= 0)
    end
end

return M
"#;
        runtime
            .load_script("drive_bodies.luau", ScriptPhase::PrePhysics, pre_src)
            .unwrap();
        runtime
            .load_script("on_collide.luau", ScriptPhase::PostPhysics, post_src)
            .unwrap();

        let shared_rt = Arc::new(Mutex::new(runtime));
        let mut sched_builder = FixedMainScheduleBuilder::new();
        sched_builder.add_system(
            SimPhase::ScriptPrePhysics,
            ScriptPhaseSystem::pre_physics(Arc::clone(&shared_rt)),
        );
        sched_builder.add_system(
            SimPhase::ScriptPostPhysics,
            ScriptPhaseSystem::post_physics(Arc::clone(&shared_rt)),
        );
        let schedule = sched_builder.build().unwrap();

        let mut sim = SimWorldBuilder::new()
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::full_3d().with_gravity([0.0, 0.0, 0.0]))
            .schedule(schedule)
            .build_unsealed()
            .unwrap();
        register_script_events(sim.world_mut()).unwrap();
        sim.seal().unwrap();

        let e_left = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                e_left,
                Transform3D::from_translation(tethys_core::math::Vec3::new(-0.4, 0.0, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(e_left, RigidBody::dynamic())
            .unwrap();
        sim.world_mut().insert(e_left, Collider::ball(0.5)).unwrap();

        let e_right = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                e_right,
                Transform3D::from_translation(tethys_core::math::Vec3::new(0.4, 0.0, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(e_right, RigidBody::dynamic())
            .unwrap();
        sim.world_mut()
            .insert(e_right, Collider::ball(0.5))
            .unwrap();

        let tick_after = sim.step().unwrap();
        assert_eq!(tick_after, 1);

        let rt_guard = shared_rt.lock().unwrap();
        assert!(!rt_guard.audio_cmds().is_empty());
        assert_eq!(rt_guard.audio_cmds()[0].event_id, 42);
        assert_eq!(
            rt_guard.audio_cmds()[0].entity,
            EntityId {
                index: e_left.index,
                generation: e_left.generation,
            }
        );
        assert!(!rt_guard.guards().entries().is_empty());
        assert!(rt_guard.guards().entries()[0].passed);
    }

    #[test]
    fn step_sim_world_executes_ordered_scripts_all_rng_methods_and_cmd_overloads() {
        let mut sim = SimWorldBuilder::new()
            .seed(777)
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::full_3d())
            .build_unsealed()
            .unwrap();
        register_script_events(sim.world_mut()).unwrap();
        let schema_json = r#"{
            "schema_version": 1,
            "components": {
                "OrderProbe": {
                    "fields": [
                        { "name": "value", "type": "i32", "default": 0 }
                    ]
                }
            }
        }"#;
        let schema = ComponentSchemaFile::from_json_str(schema_json).unwrap();
        schema.stage_into_world(sim.world_mut()).unwrap();
        sim.seal().unwrap();

        let mut runtime =
            ScriptRuntime::from_sealed_world(sim.world(), Some(&schema), ScriptVmConfig::default())
                .unwrap();

        let probe_id = runtime.catalog().by_name("OrderProbe").unwrap().id;
        let probe_default = runtime
            .catalog()
            .by_id(probe_id)
            .unwrap()
            .default_bytes
            .clone();

        let mut item_prefab = ComponentOverrideMap::new();
        item_prefab.insert(
            "OrderProbe".to_owned(),
            BTreeMap::from([("value".to_owned(), serde_json::json!(1))]),
        );
        item_prefab.insert(
            "Transform3D".to_owned(),
            BTreeMap::from([("pos".to_owned(), serde_json::json!([0.0, 0.0, 0.0]))]),
        );
        runtime.register_prefab("Item", item_prefab);

        let e0 = sim.world_mut().spawn();
        sim.world_mut()
            .insert_raw(e0, probe_id, &probe_default)
            .unwrap();
        let doomed = sim.world_mut().spawn();
        sim.world_mut()
            .insert(doomed, Transform3D::default())
            .unwrap();

        // First script sets `value = 10`; second script multiplies by 3 -> `30` (proving FIFO order).
        let s1 = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local f64_val: number = tethys.rng:next_f64()
    local _u64_val: number = tethys.rng:next_u64()
    local b_val: boolean = tethys.rng:next_bool()
    local ru: number = tethys.rng:range_u32(5, 10)
    local ri: number = tethys.rng:range_i32(-4, 4)
    local rf: number = tethys.rng:range_f32(-1.0, 1.0)
    tethys.guard("rng_bounds", f64_val >= 0.0 and ru >= 5 and ru < 10 and ri >= -4 and ri < 4 and rf >= -1.0 and rf < 1.0, {
        b = if b_val then 1 else 0,
    })

    world:query({ "OrderProbe" }, function(batch)
        buffer.writei32(batch.OrderProbe.buffer, 0, 10)
    end)

    cmd:spawn("Item", {
        Transform3D = { pos = vector.create(7.0, 8.0, 9.0) },
        OrderProbe = { value = 100 },
    })
    cmd:emit_audio(1, { x = 1.0, y = 2.0, z = 3.0 })
    cmd:emit_audio(2, 4.0, 5.0, 6.0)
end

return M
"#;
        let s2 = format!(
            r#"
--!strict
local M = {{}}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    world:query({{ "OrderProbe" }}, function(batch)
        local v: number = buffer.readi32(batch.OrderProbe.buffer, 0)
        buffer.writei32(batch.OrderProbe.buffer, 0, v * 3)
    end)
    cmd:despawn({}, {})
end

return M
"#,
            doomed.index, doomed.generation
        );

        runtime
            .load_script("first.luau", ScriptPhase::PrePhysics, s1)
            .unwrap();
        runtime
            .load_script("second.luau", ScriptPhase::PrePhysics, &s2)
            .unwrap();

        let new_tick = runtime.step_sim_world(&mut sim).unwrap();
        assert_eq!(new_tick, 1);
        assert!(!sim.world().is_alive(doomed));

        let raw = sim.world().get_raw(e0, probe_id).unwrap().unwrap();
        assert_eq!(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]), 30);
        assert_eq!(runtime.audio_cmds().len(), 2);
        assert_eq!(runtime.audio_cmds()[0].pos, [1.0, 2.0, 3.0]);
        assert_eq!(runtime.audio_cmds()[1].pos, [4.0, 5.0, 6.0]);
        assert_eq!(runtime.guards().entries().len(), 1);
        assert!(runtime.guards().entries()[0].passed);
    }

    #[test]
    fn failed_deferred_spawn_rolls_back_batch_writes_rng_despawn_audio_and_guards_atomically() {
        let (mut world, mut runtime) = build_runtime_fixture();

        let mover_id = runtime.catalog().by_name("Mover").unwrap().id;
        let mover_default = runtime
            .catalog()
            .by_id(mover_id)
            .unwrap()
            .default_bytes
            .clone();

        let e0 = world.spawn();
        world.insert(e0, Transform3D::default()).unwrap();
        world.insert_raw(e0, mover_id, &mover_default).unwrap();

        let victim = world.spawn();
        world.insert(victim, Transform3D::default()).unwrap();

        let baseline_hash = world.state_hash();
        let baseline_rng = world.rng_state();
        let baseline_count = world.entity_count();

        // 1. System completes Lua execution cleanly after mutating `Transform3D`, advancing RNG,
        //    recording direct + deferred guards, emitting audio, queuing `cmd:despawn(victim)`,
        //    AND queuing `cmd:spawn("UnknownPrefab")`.
        let unknown_prefab_src = format!(
            r#"
--!strict
local M = {{}}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local r: number = tethys.rng:next_f32()
    tethys.guard("direct_guard_before_bad_spawn", true, {{ r = r }})
    world:query({{ "Transform3D" }}, function(batch)
        buffer.writef32(batch.Transform3D.buffer, 0, 123.0)
    end)
    cmd:despawn({}, {})
    cmd:emit_audio(77, {{ 1.0, 2.0, 3.0 }})
    cmd:guard("deferred_guard_before_bad_spawn", true)
    cmd:spawn("UnknownPrefab")
end

return M
"#,
            victim.index, victim.generation
        );

        runtime
            .load_script(
                "atomic_commit.luau",
                ScriptPhase::PrePhysics,
                &unknown_prefab_src,
            )
            .unwrap();
        let err = runtime.run_pre_physics(&mut world).unwrap_err();
        assert!(matches!(err, ScriptError::RuntimeError { .. }));
        assert_eq!(world.state_hash(), baseline_hash);
        assert_eq!(world.rng_state(), baseline_rng);
        assert_eq!(world.entity_count(), baseline_count);
        assert!(world.is_alive(e0));
        assert!(world.is_alive(victim));
        assert_eq!(
            world.get::<Transform3D>(e0).unwrap().unwrap().pos,
            [0.0, 0.0, 0.0]
        );
        assert!(runtime.guards().entries().is_empty());
        assert!(runtime.audio_cmds().is_empty());

        // 2. Same transactional guarantee when `cmd:spawn` targets a registered prefab ("Spark")
        //    with an invalid field override (`Mover.nonexistent_field`).
        let bad_override_src = format!(
            r#"
--!strict
local M = {{}}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local r: number = tethys.rng:next_f32()
    tethys.guard("direct_guard_before_bad_override", r >= 0.0)
    world:query({{ "Transform3D" }}, function(batch)
        buffer.writef32(batch.Transform3D.buffer, 4, 456.0)
    end)
    cmd:despawn({}, {})
    cmd:emit_audio(88, {{ 4.0, 5.0, 6.0 }})
    cmd:spawn("Spark", {{ Mover = {{ nonexistent_field = 99 }} }})
end

return M
"#,
            victim.index, victim.generation
        );

        runtime
            .hot_reload("atomic_commit.luau", &bad_override_src)
            .unwrap();
        let override_err = runtime.run_pre_physics(&mut world).unwrap_err();
        assert!(matches!(override_err, ScriptError::InvalidFieldLayout(_)));
        assert_eq!(world.state_hash(), baseline_hash);
        assert_eq!(world.rng_state(), baseline_rng);
        assert_eq!(world.entity_count(), baseline_count);
        assert!(world.is_alive(victim));
        assert!(runtime.guards().entries().is_empty());
        assert!(runtime.audio_cmds().is_empty());
    }
}
