//! Transactional [`ScriptRuntime`], deterministic post-UI [`ScriptInputState`] routing, atomic
//! `<= 5 ms` bytecode hot-reload, and [`tethys_sim::SimWorld`] / [`tethys_sim::SimSystem`]
//! integration.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use tethys_core::math::canonicalize_zero_f32;
use tethys_core::{StateHash, StateHasher};
use tethys_ecs::World;
use tethys_sim::{
    GameplayInputFrame, InputButtonState, InputEvent, NavQueryConfig, NavWorld, SimClock, SimError,
    SimPhase, SimResult, SimSystem, SimWorld, UiInputRouter, UiTree,
};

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

/// Deterministic post-UI per-tick gameplay input state backing `tethys.input` inside [`ScriptVm`].
///
/// Tracks the previous tick's post-UI pressed action set, the current tick's post-UI pressed
/// action set, canonicalized (`-0.0 -> +0.0`) analog values, and UI-capture disarmed actions so:
/// 1. When a modal (such as `PauseModal`) captures focus while an action is held,
///    `just_released(action)` is `true` and `is_pressed(action)` becomes `false` on that tick.
/// 2. When the modal closes while the physical button remains held, `is_pressed(action)` stays
///    `false` and `just_pressed(action)` never spuriously fires (even if key/button `Repeated`
///    events arrive) until an explicit `Released` and subsequent `Pressed` transition occurs.
/// 3. Idle ticks and steady-hold ticks with empty [`GameplayInputFrame`]s perform zero heap
///    allocations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScriptInputState {
    prev_post_ui_pressed: BTreeSet<String>,
    curr_post_ui_pressed: BTreeSet<String>,
    curr_values: BTreeMap<String, f32>,
    disarmed_actions: BTreeSet<String>,
    last_gameplay_frame: GameplayInputFrame,
}

impl ScriptInputState {
    /// Creates an empty [`ScriptInputState`] with no pressed or disarmed actions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Deterministically constructs an edge-synthesized [`ScriptInputState`] directly from
    /// `(prev_post_ui_pressed, curr_post_ui_pressed, curr_values)`.
    pub fn from_post_ui_sets(
        prev_post_ui_pressed: BTreeSet<String>,
        curr_post_ui_pressed: BTreeSet<String>,
        curr_values: BTreeMap<String, f32>,
    ) -> Self {
        let mut clean_values = BTreeMap::new();
        for act in &curr_post_ui_pressed {
            let v = curr_values
                .get(act)
                .copied()
                .map_or(1.0, canonicalize_zero_f32);
            clean_values.insert(act.clone(), v);
        }
        Self {
            prev_post_ui_pressed,
            curr_post_ui_pressed,
            curr_values: clean_values,
            disarmed_actions: BTreeSet::new(),
            last_gameplay_frame: GameplayInputFrame::default(),
        }
    }

    /// Clears all pressed, previous-tick, analog-value, and disarmed action sets.
    pub fn reset(&mut self) {
        self.prev_post_ui_pressed.clear();
        self.curr_post_ui_pressed.clear();
        self.curr_values.clear();
        self.disarmed_actions.clear();
        self.last_gameplay_frame.clear_for_tick(0);
    }

    /// Copies all fields from `src` in-place while reusing existing container capacities.
    pub fn copy_from(&mut self, src: &Self) {
        self.prev_post_ui_pressed
            .clone_from(&src.prev_post_ui_pressed);
        self.curr_post_ui_pressed
            .clone_from(&src.curr_post_ui_pressed);
        self.curr_values.clone_from(&src.curr_values);
        self.disarmed_actions.clone_from(&src.disarmed_actions);
        self.last_gameplay_frame.copy_from(&src.last_gameplay_frame);
    }

    /// Advances input edge state by one simulation tick from the post-Phase-1 [`UiInputRouter`].
    ///
    /// Performs zero heap allocations when no actions are active or when held actions continue
    /// unchanged without new pass-through events or UI capture interruptions.
    pub fn sync_from_router(&mut self, router: &UiInputRouter) {
        let held = router.held_actions();
        let frame = router.last_gameplay_inputs();

        // Fast path 1: completely idle tick -> zero allocations.
        if self.prev_post_ui_pressed.is_empty()
            && self.curr_post_ui_pressed.is_empty()
            && self.curr_values.is_empty()
            && self.disarmed_actions.is_empty()
            && held.is_empty()
            && frame.is_empty()
        {
            self.last_gameplay_frame.tick = frame.tick;
            return;
        }

        // Fast path 2: steady hold with no pass-through events or disarm transitions -> zero allocations.
        if frame.is_empty() && self.prev_post_ui_pressed == self.curr_post_ui_pressed {
            let effective_held_matches = held
                .iter()
                .filter(|a| !self.disarmed_actions.contains(*a))
                .eq(self.curr_post_ui_pressed.iter());
            if effective_held_matches {
                self.last_gameplay_frame.clear_for_tick(frame.tick);
                return;
            }
        }

        core::mem::swap(
            &mut self.prev_post_ui_pressed,
            &mut self.curr_post_ui_pressed,
        );
        self.curr_post_ui_pressed.clear();
        self.last_gameplay_frame.copy_from(frame);

        for gev in &frame.events {
            let action = &gev.action;
            match &gev.event {
                InputEvent::Action { value, state, .. } => {
                    let v = canonicalize_zero_f32(*value);
                    match state {
                        InputButtonState::Pressed => {
                            self.disarmed_actions.remove(action);
                            self.curr_values.insert(action.clone(), v);
                        }
                        InputButtonState::Repeated => {
                            if !self.disarmed_actions.contains(action) {
                                self.curr_values.insert(action.clone(), v);
                            }
                        }
                        InputButtonState::Released => {
                            self.disarmed_actions.remove(action);
                            self.curr_values.remove(action);
                        }
                    }
                }
                InputEvent::Key { state, .. }
                | InputEvent::GamepadButton { state, .. }
                | InputEvent::PointerButton { state, .. } => match state {
                    InputButtonState::Pressed => {
                        self.disarmed_actions.remove(action);
                        self.curr_values.insert(action.clone(), 1.0);
                    }
                    InputButtonState::Repeated => {
                        if !self.disarmed_actions.contains(action) {
                            self.curr_values.entry(action.clone()).or_insert(1.0);
                        }
                    }
                    InputButtonState::Released => {
                        self.disarmed_actions.remove(action);
                        self.curr_values.remove(action);
                    }
                },
                InputEvent::PointerMove { .. } => {}
            }
        }

        // Per `GameplayInputFrame` contract, UI disarm `released_actions` apply strictly after `events`.
        for disarmed in &frame.released_actions {
            self.disarmed_actions.insert(disarmed.clone());
            self.curr_values.remove(disarmed);
        }

        for act in held {
            if !self.disarmed_actions.contains(act) {
                self.curr_post_ui_pressed.insert(act.clone());
                self.curr_values.entry(act.clone()).or_insert(1.0);
            }
        }

        self.curr_values
            .retain(|act, _| self.curr_post_ui_pressed.contains(act));
    }

    /// Returns `true` if `action` is currently pressed after UI focus/modal filtering.
    #[inline]
    pub fn is_pressed(&self, action: &str) -> bool {
        self.curr_post_ui_pressed.contains(action)
    }

    /// Returns `true` if `action` transitioned from unpressed to pressed on the current tick
    /// after UI focus/modal filtering.
    #[inline]
    pub fn just_pressed(&self, action: &str) -> bool {
        !self.prev_post_ui_pressed.contains(action) && self.curr_post_ui_pressed.contains(action)
    }

    /// Returns `true` if `action` transitioned from pressed to unpressed on the current tick
    /// (either via physical release or UI modal/capture disarm).
    #[inline]
    pub fn just_released(&self, action: &str) -> bool {
        self.prev_post_ui_pressed.contains(action) && !self.curr_post_ui_pressed.contains(action)
    }

    /// Returns the canonicalized (`-0.0 -> +0.0`) analog scalar value for `action` (`0.0` when
    /// unpressed or disarmed; `1.0` for digital presses).
    #[inline]
    pub fn value(&self, action: &str) -> f32 {
        if self.curr_post_ui_pressed.contains(action) {
            canonicalize_zero_f32(self.curr_values.get(action).copied().unwrap_or(1.0))
        } else {
            0.0
        }
    }

    /// Returns the previous tick's post-UI pressed action set.
    #[inline]
    pub fn prev_post_ui_pressed(&self) -> &BTreeSet<String> {
        &self.prev_post_ui_pressed
    }

    /// Returns the current tick's post-UI pressed action set.
    #[inline]
    pub fn curr_post_ui_pressed(&self) -> &BTreeSet<String> {
        &self.curr_post_ui_pressed
    }

    /// Returns the current tick's canonicalized action value map.
    #[inline]
    pub fn curr_values(&self) -> &BTreeMap<String, f32> {
        &self.curr_values
    }

    /// Returns the set of actions currently disarmed by UI modal/capture interruption.
    #[inline]
    pub fn disarmed_actions(&self) -> &BTreeSet<String> {
        &self.disarmed_actions
    }

    /// Returns the most recently synchronized post-UI [`GameplayInputFrame`].
    #[inline]
    pub fn last_gameplay_frame(&self) -> &GameplayInputFrame {
        &self.last_gameplay_frame
    }

    /// Feeds canonical deterministic input-bridge state into a [`StateHasher`].
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_u64(self.prev_post_ui_pressed.len() as u64);
        for a in &self.prev_post_ui_pressed {
            hasher.update_str(a);
        }
        hasher.update_u64(self.curr_post_ui_pressed.len() as u64);
        for a in &self.curr_post_ui_pressed {
            hasher.update_str(a);
        }
        hasher.update_u64(self.curr_values.len() as u64);
        for (k, &v) in &self.curr_values {
            hasher.update_str(k);
            hasher.update_f32_canonical(v);
        }
        hasher.update_u64(self.disarmed_actions.len() as u64);
        for a in &self.disarmed_actions {
            hasher.update_str(a);
        }
        self.last_gameplay_frame.hash_state(hasher);
    }

    /// Computes a standalone 32-byte BLAKE3 [`StateHash`] over this [`ScriptInputState`].
    pub fn state_hash(&self) -> StateHash {
        let mut hasher = StateHasher::new();
        hasher.update_bytes(b"tethys.script.input_state.v1");
        self.hash_state(&mut hasher);
        hasher.finish()
    }
}

/// Immutable per-tick UI snapshot synchronized from [`UiTree`] and [`UiInputRouter`] to back
/// read-only `tethys.ui.*` queries inside [`ScriptVm`] without exposing mutable borrows.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ScriptUiSnapshot {
    visible_nodes: BTreeMap<String, bool>,
    modal_active: bool,
    just_pressed_ui_actions: BTreeSet<String>,
}

impl ScriptUiSnapshot {
    /// Creates an empty [`ScriptUiSnapshot`] with no visible nodes, no active modal, and no
    /// pressed UI actions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all captured node visibility, modal, and UI action press state.
    pub fn reset(&mut self) {
        self.visible_nodes.clear();
        self.modal_active = false;
        self.just_pressed_ui_actions.clear();
    }

    /// Copies all state from `src` in-place while reusing container capacities.
    pub fn copy_from(&mut self, src: &Self) {
        self.visible_nodes.clone_from(&src.visible_nodes);
        self.modal_active = src.modal_active;
        self.just_pressed_ui_actions
            .clone_from(&src.just_pressed_ui_actions);
    }

    /// Synchronizes read-only visibility, modal, and current-tick canonical UI action presses
    /// from `(tree, router)`.
    pub fn sync_from(&mut self, tree: &UiTree, router: &UiInputRouter) {
        let same_structure = self.visible_nodes.len() == tree.nodes().len()
            && tree
                .nodes()
                .iter()
                .all(|node| self.visible_nodes.contains_key(&node.id));
        if same_structure {
            for node in tree.nodes() {
                if let Some(vis) = self.visible_nodes.get_mut(&node.id) {
                    *vis = node.effective_visible;
                }
            }
        } else {
            self.visible_nodes.clear();
            for node in tree.nodes() {
                self.visible_nodes
                    .insert(node.id.clone(), node.effective_visible);
            }
        }
        self.modal_active = tree.active_modal().is_some();
        self.just_pressed_ui_actions
            .clone_from(router.last_just_pressed_ui_actions());
    }

    /// Returns the captured `effective_visible` state for `node_id`, or `false` if unknown/hidden.
    #[inline]
    pub fn is_visible(&self, node_id: &str) -> bool {
        self.visible_nodes.get(node_id).copied().unwrap_or(false)
    }

    /// Returns `true` if any modal node is currently active (`UiTree::active_modal().is_some()`).
    #[inline]
    pub const fn is_modal_active(&self) -> bool {
        self.modal_active
    }

    /// Returns `true` if canonical UI `action` received a `Pressed` event on the current tick
    /// (even when an active modal trapped gameplay inputs).
    #[inline]
    pub fn action_just_pressed(&self, action: &str) -> bool {
        self.just_pressed_ui_actions.contains(action)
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

    /// Installs the active [`NavWorld`] queried by `tethys.nav.*` during script execution.
    pub fn set_nav_world(&mut self, nav_world: NavWorld) {
        self.vm.set_nav_world(nav_world);
    }

    /// Updates the [`NavQueryConfig`] used by `tethys.nav.find_path`.
    pub fn set_nav_query_config(&mut self, cfg: NavQueryConfig) {
        self.vm.set_nav_query_config(cfg);
    }

    /// Returns the active [`NavQueryConfig`] used by `tethys.nav.find_path`.
    pub fn nav_query_config(&self) -> NavQueryConfig {
        self.vm.nav_query_config()
    }

    /// Synchronizes both the active [`NavWorld`] and [`NavQueryConfig`] from `sim` into the
    /// script VM host context, clamping `max_expanded_nodes` to the tighter of
    /// `sim.nav_query_config().max_expanded_nodes` and [`ScriptVmConfig::nav_max_expanded_nodes`].
    pub fn sync_nav_from_sim(&mut self, sim: &SimWorld) {
        self.vm.set_nav_world(sim.nav_world().clone());
        self.vm.sync_nav_query_config(sim.nav_query_config());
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

    /// Synchronizes `tethys.input` post-UI edge state from `router` right after Phase 1
    /// (`SimPhase::InputIngest`).
    pub fn sync_inputs_from_router(&mut self, router: &UiInputRouter) {
        let mut state = self
            .vm
            .host_ctx()
            .input_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.sync_from_router(router);
    }

    /// Synchronizes the read-only `tethys.ui` snapshot from `(ui_tree, router)` right after
    /// Phase 1 (`SimPhase::InputIngest`).
    pub fn sync_ui_state(&mut self, ui_tree: &UiTree, router: &UiInputRouter) {
        let mut state = self
            .vm
            .host_ctx()
            .ui_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.sync_from(ui_tree, router);
    }

    /// Clears the read-only `tethys.ui` snapshot.
    pub fn reset_ui_state(&mut self) {
        let mut state = self
            .vm
            .host_ctx()
            .ui_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.reset();
    }

    /// Captures a clone of the current [`ScriptUiSnapshot`] for rollback checkpointing.
    pub fn snapshot_ui_state(&self) -> ScriptUiSnapshot {
        self.vm
            .host_ctx()
            .ui_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Restores [`ScriptUiSnapshot`] from `snapshot`.
    pub fn restore_ui_state(&mut self, snapshot: &ScriptUiSnapshot) {
        let mut state = self
            .vm
            .host_ctx()
            .ui_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.copy_from(snapshot);
    }

    /// Clears all pressed, previous-tick, analog-value, and disarmed action state in `tethys.input`.
    pub fn reset_input_state(&mut self) {
        let mut state = self
            .vm
            .host_ctx()
            .input_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.reset();
    }

    /// Captures a clone of the current [`ScriptInputState`] for rollback checkpointing.
    pub fn snapshot_input_state(&self) -> ScriptInputState {
        self.vm
            .host_ctx()
            .input_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Copies the current [`ScriptInputState`] into `dst` without reallocating when capacities suffice.
    pub fn snapshot_input_state_into(&self, dst: &mut ScriptInputState) {
        let state = self
            .vm
            .host_ctx()
            .input_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        dst.copy_from(&state);
    }

    /// Restores [`ScriptInputState`] from a rollback `snapshot` so post-UI edge synthesis resumes
    /// bit-identically after [`SimWorld::restore_checkpoint`].
    pub fn restore_input_state(&mut self, snapshot: &ScriptInputState) {
        let mut state = self
            .vm
            .host_ctx()
            .input_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.copy_from(snapshot);
    }

    /// Replaces the active [`ScriptInputState`] directly (for example from
    /// [`ScriptInputState::from_post_ui_sets`]).
    pub fn set_input_state(&mut self, new_state: ScriptInputState) {
        let mut state = self
            .vm
            .host_ctx()
            .input_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *state = new_state;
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
        self.run_phase_with_ui(ScriptPhase::PrePhysics, world, None)
    }

    /// Executes all registered [`ScriptPhase::PrePhysics`] scripts in registration order with
    /// two-phase transactional UI command validation and application against `ui_tree`.
    pub fn run_pre_physics_with_ui(
        &mut self,
        world: &mut World,
        ui_tree: &mut UiTree,
    ) -> ScriptResult<()> {
        self.run_phase_with_ui(ScriptPhase::PrePhysics, world, Some(ui_tree))
    }

    /// Executes all registered [`ScriptPhase::PostPhysics`] scripts in registration order.
    pub fn run_post_physics(&mut self, world: &mut World) -> ScriptResult<()> {
        self.run_phase_with_ui(ScriptPhase::PostPhysics, world, None)
    }

    /// Executes all registered [`ScriptPhase::PostPhysics`] scripts in registration order with
    /// two-phase transactional UI command validation and application against `ui_tree`.
    pub fn run_post_physics_with_ui(
        &mut self,
        world: &mut World,
        ui_tree: &mut UiTree,
    ) -> ScriptResult<()> {
        self.run_phase_with_ui(ScriptPhase::PostPhysics, world, Some(ui_tree))
    }

    /// Executes all registered scripts for `phase` transactionally in registration order.
    pub fn run_phase(&mut self, phase: ScriptPhase, world: &mut World) -> ScriptResult<()> {
        self.run_phase_with_ui(phase, world, None)
    }

    /// Executes all registered scripts for `phase` transactionally in registration order,
    /// pre-validating all deferred UI commands against `ui_tree` BEFORE committing any staged ECS
    /// component writes, spawns/despawns, RNG advances, audio commands, or `UiTree` mutations.
    pub fn run_phase_with_ui(
        &mut self,
        phase: ScriptPhase,
        world: &mut World,
        mut ui_tree: Option<&mut UiTree>,
    ) -> ScriptResult<()> {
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
                            && let Err(err) = commit_cmd_scratch.prepare_with_ui_into(
                                world_mut,
                                catalog_ref,
                                spawner,
                                ui_tree.as_deref(),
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
                                    let apply_res = commit_cmd_scratch.apply_prepared_with_ui(
                                        world_mut,
                                        catalog_ref,
                                        spawner,
                                        commit_prepared_spawns,
                                        audio_cmds_out,
                                        guards_out,
                                        ui_tree.as_deref_mut(),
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

    /// Executes one full 9-phase fixed-timestep simulation tick on `sim`, synchronizing
    /// post-UI `tethys.input` edge state and read-only `tethys.ui` snapshot right after
    /// [`SimPhase::InputIngest`], then running registered [`ScriptPhase::PrePhysics`] scripts
    /// during [`SimPhase::ScriptPrePhysics`] and [`ScriptPhase::PostPhysics`] scripts during
    /// [`SimPhase::ScriptPostPhysics`] with two-phase transactional UI command flushing.
    pub fn step_sim_world(&mut self, sim: &mut SimWorld) -> ScriptResult<u64> {
        self.sync_nav_from_sim(sim);
        let mut captured_script_err: Option<ScriptError> = None;
        let step_result = sim.step_with_phase_hook(|phase, world, ui_tree, ui_router| {
            let phase_res = match phase {
                SimPhase::InputIngest => {
                    self.sync_inputs_from_router(ui_router);
                    self.sync_ui_state(ui_tree, ui_router);
                    Ok(())
                }
                SimPhase::ScriptPrePhysics => self.run_pre_physics_with_ui(world, ui_tree),
                SimPhase::ScriptPostPhysics => self.run_post_physics_with_ui(world, ui_tree),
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

    #[test]
    fn tethys_input_strict_validation_definitions_and_pause_modal_disarm_rollback_parity() {
        use crate::validator::{ValidatorConfig, generate_tethys_definitions, validate_script};
        use tethys_sim::{InputActionMap, KeyCode, TickInputFrame};

        let ui_json = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "style": {
                    "width": { "px": 1280.0 },
                    "height": { "px": 720.0 }
                },
                "children": [
                    {
                        "id": "PauseModal",
                        "z_index": 100,
                        "visible": false,
                        "interactive": true,
                        "modal": true,
                        "style": {
                            "position": "absolute",
                            "inset": {
                                "left": { "px": 200.0 },
                                "top": { "px": 100.0 },
                                "right": "auto",
                                "bottom": "auto"
                            },
                            "width": { "px": 400.0 },
                            "height": { "px": 300.0 }
                        }
                    }
                ]
            }
        }"#;

        let mut action_map = InputActionMap::default();
        action_map.bind_key(KeyCode::Space, "jump");

        let mut sim = SimWorldBuilder::new()
            .seed(0x0801)
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::full_3d())
            .ui_viewport(1280.0, 720.0)
            .ui_json(ui_json)
            .input_action_map(action_map)
            .checkpoint_slots(4)
            .build_unsealed()
            .unwrap();
        register_script_events(sim.world_mut()).unwrap();

        let schema_json = r#"{
            "schema_version": 1,
            "components": {
                "InputProbe": {
                    "fields": [
                        { "name": "pressed", "type": "bool", "default": false },
                        { "name": "just_pressed", "type": "bool", "default": false },
                        { "name": "just_released", "type": "bool", "default": false },
                        { "name": "val", "type": "f32", "default": 0.0 }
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

        // 1. Verify `generate_tethys_definitions` emits `InputReader` + `input: InputReader`.
        let defs = generate_tethys_definitions(Some(runtime.catalog()));
        assert!(defs.contains("export type InputReader = {"));
        assert!(defs.contains("is_pressed: (action: string) -> boolean,"));
        assert!(defs.contains("just_pressed: (action: string) -> boolean,"));
        assert!(defs.contains("just_released: (action: string) -> boolean,"));
        assert!(defs.contains("value: (action: string) -> number,"));
        assert!(defs.contains("input: InputReader,"));

        // 2. Verify `--!strict` script using all 4 `tethys.input` methods validates cleanly, while
        //    type/arity/unknown-member errors on `tethys.input` are caught statically.
        let bad_arity = "--!strict\nlocal M = {}\nfunction M.on_pre_physics(): boolean return tethys.input.is_pressed() end\nreturn M\n";
        assert!(
            validate_script(
                "bad_arity.luau",
                bad_arity,
                Some(runtime.catalog()),
                &ValidatorConfig::default()
            )
            .is_err()
        );
        let bad_member = "--!strict\nlocal M = {}\nfunction M.on_pre_physics(): boolean return tethys.input.unknown_fn(\"jump\") end\nreturn M\n";
        assert!(
            validate_script(
                "bad_member.luau",
                bad_member,
                Some(runtime.catalog()),
                &ValidatorConfig::default()
            )
            .is_err()
        );

        let script_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    local p: boolean = tethys.input.is_pressed("jump")
    local jp: boolean = tethys.input.just_pressed("jump")
    local jr: boolean = tethys.input.just_released("jump")
    local v: number = tethys.input.value("jump")
    local mv: number = tethys.input.value("throttle")
    tethys.guard("jump_trace", true, {
        p = if p then 1 else 0,
        jp = if jp then 1 else 0,
        jr = if jr then 1 else 0,
        v = v + mv,
    })
    world:query({ "InputProbe" }, function(batch)
        local buf = batch.InputProbe.buffer
        local offs = batch.InputProbe.offsets
        buffer.writeu8(buf, offs.pressed, if p then 1 else 0)
        buffer.writeu8(buf, offs.just_pressed, if jp then 1 else 0)
        buffer.writeu8(buf, offs.just_released, if jr then 1 else 0)
        buffer.writef32(buf, offs.val, v + mv)
    end)
end

return M
"#;
        validate_script(
            "input_probe.luau",
            script_src,
            Some(runtime.catalog()),
            &ValidatorConfig::default(),
        )
        .unwrap();
        runtime
            .load_script("input_probe.luau", ScriptPhase::PrePhysics, script_src)
            .unwrap();

        let probe_layout = runtime.catalog().by_name("InputProbe").unwrap().clone();
        let probe_ent = sim.world_mut().spawn();
        sim.world_mut()
            .insert_raw(probe_ent, probe_layout.id, &probe_layout.default_bytes)
            .unwrap();

        let read_probe = |sim_ref: &SimWorld| -> (bool, bool, bool, f32) {
            let raw = sim_ref
                .world()
                .get_raw(probe_ent, probe_layout.id)
                .unwrap()
                .unwrap();
            let offs: BTreeMap<&str, usize> = probe_layout
                .fields
                .iter()
                .map(|f| (f.name.as_str(), f.offset))
                .collect();
            let p = raw[offs["pressed"]] != 0;
            let jp = raw[offs["just_pressed"]] != 0;
            let jr = raw[offs["just_released"]] != 0;
            let vo = offs["val"];
            let v = f32::from_le_bytes([raw[vo], raw[vo + 1], raw[vo + 2], raw[vo + 3]]);
            (p, jp, jr, v)
        };

        // Tick 0 -> 1: Press `Space` ("jump") and analog `throttle = -0.0` (canonicalized to +0.0).
        sim.stage_input_frame(TickInputFrame::new(0).key_down(KeyCode::Space).action(
            "throttle",
            -0.0,
            InputButtonState::Pressed,
        ));
        assert_eq!(runtime.step_sim_world(&mut sim).unwrap(), 1);
        let (p, jp, jr, v) = read_probe(&sim);
        assert_eq!((p, jp, jr), (true, true, false));
        assert_eq!(v, 1.0);

        // Tick 1 -> 2: Hold `Space` + update analog `throttle = 0.5`; capture rollback checkpoint at tick 2.
        sim.stage_input_frame(TickInputFrame::new(1).action(
            "throttle",
            0.5,
            InputButtonState::Repeated,
        ));
        assert_eq!(runtime.step_sim_world(&mut sim).unwrap(), 2);
        assert_eq!(read_probe(&sim), (true, false, false, 1.5));

        sim.capture_checkpoint(0).unwrap();
        let input_snap_t2 = runtime.snapshot_input_state();

        // Tick 2 -> 3: Open `PauseModal` while `jump` is held -> `just_released("jump") == true`
        // and `is_pressed("jump") == false`!
        sim.ui_tree_mut().set_visible("PauseModal", true).unwrap();
        assert_eq!(runtime.step_sim_world(&mut sim).unwrap(), 3);
        assert_eq!(read_probe(&sim), (false, false, true, 0.0));

        let hash_after_modal_open = sim.state_hash();

        // Roll back to tick 2, restore `ScriptInputState`, re-open `PauseModal`, and verify bit-for-bit
        // rollback parity!
        assert_eq!(sim.restore_checkpoint(0).unwrap(), 2);
        runtime.restore_input_state(&input_snap_t2);
        sim.ui_tree_mut().set_visible("PauseModal", true).unwrap();
        assert_eq!(runtime.step_sim_world(&mut sim).unwrap(), 3);
        assert_eq!(read_probe(&sim), (false, false, true, 0.0));
        assert_eq!(sim.state_hash(), hash_after_modal_open);

        // Tick 3 -> 4: Close `PauseModal` while `Space` is STILL physically held (even with a
        // key-repeat pulse arriving!) -> `just_pressed("jump")` MUST NOT fire and `is_pressed` stays `false`!
        sim.ui_tree_mut().set_visible("PauseModal", false).unwrap();
        let mut repeat_frame = TickInputFrame::new(3);
        repeat_frame.push(InputEvent::Key {
            code: KeyCode::Space,
            state: InputButtonState::Repeated,
        });
        sim.stage_input_frame(repeat_frame);
        assert_eq!(runtime.step_sim_world(&mut sim).unwrap(), 4);
        assert_eq!(read_probe(&sim), (false, false, false, 0.0));

        // Tick 4 -> 5: Physically release `Space`, then Tick 5 -> 6 re-press `Space` -> fires cleanly!
        sim.stage_input_frame(TickInputFrame::new(4).key_up(KeyCode::Space).action(
            "throttle",
            0.0,
            InputButtonState::Released,
        ));
        assert_eq!(runtime.step_sim_world(&mut sim).unwrap(), 5);
        assert_eq!(read_probe(&sim), (false, false, false, 0.0));

        sim.stage_input_frame(TickInputFrame::new(5).key_down(KeyCode::Space));
        assert_eq!(runtime.step_sim_world(&mut sim).unwrap(), 6);
        assert_eq!(read_probe(&sim), (true, true, false, 1.0));
    }

    #[test]
    fn parallel_rayon_script_runtimes_produce_bit_identical_state_hashes() {
        use rayon::prelude::*;
        use tethys_sim::{InputActionMap, KeyCode, PhysicsPlane, TickInputFrame};

        let script_src = r#"
--!strict
local CONSTANTS = table.freeze({
    accel = 4.0,
    jump_vy = 7.5,
    drag = 0.95,
})

local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local tags = { a = 1.0, b = 2.0, c = 3.0 }
    local tag_sum: number = 0.0
    for _k, val in pairs(tags) do
        tag_sum += val
    end

    local jumping: boolean = tethys.input.just_pressed("jump")
    local move_val: number = tethys.input.value("move_x")
    local jitter: number = tethys.rng:range_f32(-0.25, 0.25)

    world:query({ "RigidBody" }, function(batch)
        local buf = batch.RigidBody.buffer
        local s: number = batch.RigidBody.stride
        local vx_off: number = batch.RigidBody.offsets.linear_velocity_x
        local vy_off: number = batch.RigidBody.offsets.linear_velocity_y
        for i = 0, batch.count - 1 do
            local base: number = i * s
            local vx: number = buffer.readf32(buf, base + vx_off)
            local vy: number = buffer.readf32(buf, base + vy_off)
            local next_vx: number = (vx + move_val * CONSTANTS.accel + jitter) * CONSTANTS.drag
            local next_vy: number = if jumping then CONSTANTS.jump_vy else vy
            buffer.writef32(buf, base + vx_off, next_vx)
            buffer.writef32(buf, base + vy_off, next_vy)
        end
    end)

    if tethys.tick() == 10 then
        cmd:spawn("Orb", {
            Transform3D = { pos = { tag_sum, 3.0, 0.0 } },
        })
    end
end

return M
"#;

        let hashes: Vec<_> = (0..16usize)
            .into_par_iter()
            .map(|_| {
                let mut action_map = InputActionMap::default();
                action_map.bind_key(KeyCode::Space, "jump");

                let mut sim = SimWorldBuilder::new()
                    .seed(0xD37E_2026)
                    .clock(SimClock::HZ_60)
                    .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
                    .input_action_map(action_map)
                    .build_unsealed()
                    .unwrap();
                register_script_events(sim.world_mut()).unwrap();
                sim.seal().unwrap();

                let mut rt =
                    ScriptRuntime::from_sealed_world(sim.world(), None, ScriptVmConfig::default())
                        .unwrap();
                let mut orb_prefab = ComponentOverrideMap::new();
                orb_prefab.insert(
                    "Transform3D".to_owned(),
                    BTreeMap::from([("pos".to_owned(), serde_json::json!([0.0, 1.0, 0.0]))]),
                );
                orb_prefab.insert("RigidBody".to_owned(), BTreeMap::new());
                rt.register_prefab("Orb", orb_prefab);
                rt.load_script("parallel_det.luau", ScriptPhase::PrePhysics, script_src)
                    .unwrap();

                for idx in 0..4 {
                    let e = sim.world_mut().spawn();
                    sim.world_mut()
                        .insert(
                            e,
                            Transform3D::from_translation(tethys_core::math::Vec3::new(
                                idx as f32, 2.0, 0.0,
                            )),
                        )
                        .unwrap();
                    sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
                    sim.world_mut().insert(e, Collider::ball(0.25)).unwrap();
                }

                for tick in 0..30u64 {
                    let mut frame = TickInputFrame::new(tick);
                    if tick == 2 || tick == 14 {
                        frame = frame.key_down(KeyCode::Space);
                    } else if tick == 5 || tick == 18 {
                        frame = frame.key_up(KeyCode::Space);
                    }
                    if tick % 3 == 0 {
                        frame = frame.action("move_x", 0.75, InputButtonState::Pressed);
                    }
                    if !frame.is_empty() {
                        sim.stage_input_frame(frame);
                    }
                    rt.step_sim_world(&mut sim).unwrap();
                }

                (sim.state_hash(), sim.world().state_hash())
            })
            .collect();

        let first = hashes[0];
        for (idx, h) in hashes.iter().enumerate().skip(1) {
            assert_eq!(
                *h, first,
                "parallel rayon worker {idx} diverged from worker 0"
            );
        }
    }

    #[test]
    fn luau_emit_audio_validates_cue_ids_and_bridges_both_script_and_sim_audio_cmds() {
        let mut sim = SimWorldBuilder::new()
            .seed(11)
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::full_3d())
            .build_unsealed()
            .unwrap();
        register_script_events(sim.world_mut()).unwrap();
        sim.seal().unwrap();

        // 1. Strict f64 -> u32 cue ID validation rejects 0, -1, NaN, inf, 1.5, and > u32::MAX.
        for bad_expr in ["0", "-1", "0/0", "1/0", "1.5", "4294967296"] {
            let mut rt =
                ScriptRuntime::from_sealed_world(sim.world(), None, ScriptVmConfig::default())
                    .unwrap();
            let src = format!(
                r#"
--!strict
local M = {{}}
function M.on_pre_physics(_world: World, cmd: CommandBuffer): ()
    cmd:emit_audio({bad_expr}, 1.0, 2.0, 3.0)
end
return M
"#
            );
            rt.load_script("bad_cue.luau", ScriptPhase::PrePhysics, &src)
                .unwrap();
            let err = rt.run_pre_physics(sim.world_mut()).expect_err(&format!(
                "expected ScriptError rejecting invalid cue ID '{bad_expr}'"
            ));
            assert!(
                matches!(err, ScriptError::RuntimeError { .. }),
                "expected RuntimeError for '{bad_expr}', got {err:?}"
            );
            assert!(rt.audio_cmds().is_empty());
            assert!(
                sim.world()
                    .events::<tethys_sim::AudioCmd>()
                    .unwrap()
                    .iter_current()
                    .next()
                    .is_none()
            );
        }

        // 2. Traversal asset ID passed to tethys.audio.cue_id fails with a structured Lua error.
        {
            let mut rt =
                ScriptRuntime::from_sealed_world(sim.world(), None, ScriptVmConfig::default())
                    .unwrap();
            let bad_asset_src = r#"
--!strict
local M = {}
function M.on_pre_physics(_world: World, cmd: CommandBuffer): ()
    local id: number = tethys.audio.cue_id("../escape.wav")
    cmd:emit_audio(id, 0.0, 0.0, 0.0)
end
return M
"#;
            rt.load_script("bad_asset.luau", ScriptPhase::PrePhysics, bad_asset_src)
                .unwrap();
            assert!(matches!(
                rt.run_pre_physics(sim.world_mut()),
                Err(ScriptError::RuntimeError { .. })
            ));
        }

        // 3. Valid tethys.audio.cue_id emits BOTH tethys_script::AudioCmd (EventId(16)) AND
        //    tethys_sim::AudioCmd (EventId(3)) with matching cue ID and Handle<SoundTag>.
        let mut rt =
            ScriptRuntime::from_sealed_world(sim.world(), None, ScriptVmConfig::default()).unwrap();
        let valid_src = r#"
--!strict
local JUMP_CUE: number = tethys.audio.cue_id("./assets\\audio/jump.wav")

local M = {}
function M.on_pre_physics(_world: World, cmd: CommandBuffer): ()
    local inline_cue: number = tethys.audio.cue_id("assets/audio/jump.wav")
    assert(inline_cue == JUMP_CUE)
    cmd:emit_audio(JUMP_CUE, 3.0, 4.0, 5.0)
end
return M
"#;
        rt.load_script("valid_audio.luau", ScriptPhase::PrePhysics, valid_src)
            .unwrap();
        rt.run_pre_physics(sim.world_mut()).unwrap();

        let expected_cue = tethys_sim::sound_cue_id("assets/audio/jump.wav").unwrap();
        let expected_handle =
            tethys_sim::sound_handle_for_asset_id("assets/audio/jump.wav").unwrap();

        assert_eq!(rt.audio_cmds().len(), 1);
        assert_eq!(rt.audio_cmds()[0].event_id, expected_cue);
        assert_eq!(rt.audio_cmds()[0].pos, [3.0, 4.0, 5.0]);

        let script_events: Vec<AudioCmd> = sim
            .world()
            .events::<AudioCmd>()
            .unwrap()
            .iter_current()
            .copied()
            .collect();
        assert_eq!(script_events.len(), 1);
        assert_eq!(script_events[0].event_id, expected_cue);
        assert_eq!(script_events[0].pos, [3.0, 4.0, 5.0]);

        let sim_events: Vec<tethys_sim::AudioCmd> = sim
            .world()
            .events::<tethys_sim::AudioCmd>()
            .unwrap()
            .iter_current()
            .copied()
            .collect();
        assert_eq!(sim_events.len(), 1);
        assert_eq!(sim_events[0].event_id, expected_cue);
        assert_eq!(sim_events[0].sound_handle, expected_handle);
        assert_eq!(sim_events[0].pos, [3.0, 4.0, 5.0]);
        assert_eq!(sim_events[0].volume, 1.0);
        assert_eq!(sim_events[0].pitch, 1.0);
        assert!(sim_events[0].is_spatial());
    }

    #[test]
    fn luau_flipbook_state_query_read_write_and_clip_id_helper() {
        let mut sim = SimWorldBuilder::new()
            .seed(12)
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::full_3d())
            .build_unsealed()
            .unwrap();
        register_script_events(sim.world_mut()).unwrap();
        sim.seal().unwrap();

        let ent = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                ent,
                tethys_sim::FlipbookState {
                    start_tick: 5,
                    clip_hash: tethys_sim::flipbook_clip_id("idle"),
                    flags: 1,
                },
            )
            .unwrap();

        let mut rt =
            ScriptRuntime::from_sealed_world(sim.world(), None, ScriptVmConfig::default()).unwrap();
        let src = r#"
--!strict
local RUN_CLIP: number = tethys.anim.clip_id("run")
local EMPTY_CLIP: number = tethys.anim.clip_id("")

local M = {}
function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    assert(EMPTY_CLIP == 0)
    assert(RUN_CLIP == tethys.anim.clip_id("  run "))
    world:query({ "FlipbookState" }, function(batch)
        local buf = batch.FlipbookState.buffer
        local offs = batch.FlipbookState.offsets
        local prev_flags: number = buffer.readu32(buf, offs.flags)
        assert(prev_flags == 1)
        -- Write start_tick = 42 (u64 little-endian: low=42, high=0), clip_hash = RUN_CLIP, flags = 7
        buffer.writeu32(buf, offs.start_tick, 42)
        buffer.writeu32(buf, offs.start_tick + 4, 0)
        buffer.writeu32(buf, offs.clip_hash, RUN_CLIP)
        buffer.writeu32(buf, offs.flags, 7)
    end)
end
return M
"#;
        rt.load_script("flipbook_rw.luau", ScriptPhase::PrePhysics, src)
            .unwrap();
        rt.run_pre_physics(sim.world_mut()).unwrap();

        let updated = *sim
            .world()
            .get::<tethys_sim::FlipbookState>(ent)
            .unwrap()
            .unwrap();
        assert_eq!(
            updated,
            tethys_sim::FlipbookState {
                start_tick: 42,
                clip_hash: tethys_sim::flipbook_clip_id("run"),
                flags: 7,
            }
        );
    }

    #[test]
    fn two_phase_transactional_ui_flush_aborts_ecs_and_ui_atomically_on_unknown_node() {
        let ui_json = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "style": { "width": { "px": 1280.0 }, "height": { "px": 720.0 } },
                "children": [
                    {
                        "id": "ScoreLabel",
                        "visible": true,
                        "text": { "content": "Score: 0", "font_size": 24.0 },
                        "style": { "width": { "px": 200.0 }, "height": { "px": 40.0 } }
                    }
                ]
            }
        }"#;

        let mut sim = SimWorldBuilder::new()
            .seed(77)
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::full_3d())
            .ui_json(ui_json)
            .build_unsealed()
            .unwrap();
        register_script_events(sim.world_mut()).unwrap();
        sim.seal().unwrap();

        let ent = sim.world_mut().spawn();
        let initial_tf =
            Transform3D::from_translation(tethys_core::math::Vec3::new(1.25, 2.5, -3.75));
        sim.world_mut().insert(ent, initial_tf).unwrap();

        let mut rt =
            ScriptRuntime::from_sealed_world(sim.world(), None, ScriptVmConfig::default()).unwrap();
        let src = r#"
--!strict
local M = {}
function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    world:query({ "Transform3D" }, function(batch)
        local buf = batch.Transform3D.buffer
        local offs = batch.Transform3D.offsets
        buffer.writef32(buf, offs.pos_x, 999.0)
        buffer.writef32(buf, offs.pos_y, 888.0)
        buffer.writef32(buf, offs.pos_z, 777.0)
    end)
    cmd:set_ui_text("ScoreLabel", "Score: 999")
    cmd:set_ui_text("nonexistent_node", "boom")
end
return M
"#;
        rt.load_script("tx_ui_fail.luau", ScriptPhase::PrePhysics, src)
            .unwrap();

        let pre_bytes =
            bytemuck::bytes_of(sim.world().get::<Transform3D>(ent).unwrap().unwrap()).to_vec();

        let err = rt
            .step_sim_world(&mut sim)
            .expect_err("unknown UI node must abort the entire script transaction");
        assert_eq!(
            err,
            ScriptError::Sim(SimError::UnknownUiNodeId {
                id: "nonexistent_node".to_owned(),
            })
        );

        let post_bytes = bytemuck::bytes_of(sim.world().get::<Transform3D>(ent).unwrap().unwrap());
        assert_eq!(
            post_bytes,
            pre_bytes.as_slice(),
            "Transform3D bytes must remain bit-identical after transactional UI failure"
        );
        assert_eq!(
            sim.ui_tree()
                .node_by_id("ScoreLabel")
                .unwrap()
                .text
                .as_ref()
                .unwrap()
                .content,
            "Score: 0",
            "earlier valid UI command in same script must not commit when a later node_id is unknown"
        );
        assert!(!sim.ui_tree().is_dirty());
    }

    #[test]
    fn ui_commands_short_circuit_dirty_flag_and_preserve_text_metrics() {
        let ui_json = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "style": { "width": { "px": 1280.0 }, "height": { "px": 720.0 } },
                "children": [
                    {
                        "id": "HudLabel",
                        "visible": true,
                        "text": {
                            "content": "HP: 100",
                            "font_size": 28.0,
                            "line_height_ratio": 1.4,
                            "advance_ratio": 0.65,
                            "wrap": false
                        },
                        "style": { "width": { "px": 240.0 }, "height": { "px": 48.0 } }
                    }
                ]
            }
        }"#;

        let mut sim = SimWorldBuilder::new()
            .seed(13)
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::full_3d())
            .ui_json(ui_json)
            .build_unsealed()
            .unwrap();
        register_script_events(sim.world_mut()).unwrap();
        sim.seal().unwrap();

        assert!(!sim.ui_tree().is_dirty());
        let initial_resolves = sim.ui_tree().layout_resolve_count();

        let mut rt =
            ScriptRuntime::from_sealed_world(sim.world(), None, ScriptVmConfig::default()).unwrap();
        let noop_src = r#"
--!strict
local M = {}
function M.on_pre_physics(_world: World, cmd: CommandBuffer): ()
    cmd:set_ui_visible("HudLabel", true)
    cmd:set_ui_text("HudLabel", "HP: 100")
end
return M
"#;
        rt.load_script("ui_noop.luau", ScriptPhase::PrePhysics, noop_src)
            .unwrap();

        // Direct phase execution: setting identical visibility and text leaves `is_dirty() == false`.
        let world_and_ui_check = |sim_ref: &mut SimWorld, runtime: &mut ScriptRuntime| {
            // Run via step_with_phase_hook to inspect `ui_tree.is_dirty()` right after ScriptPrePhysics.
            let mut dirty_after_script = true;
            sim_ref
                .step_with_phase_hook(|phase, world, ui_tree, ui_router| {
                    match phase {
                        SimPhase::InputIngest => {
                            runtime.sync_inputs_from_router(ui_router);
                            runtime.sync_ui_state(ui_tree, ui_router);
                        }
                        SimPhase::ScriptPrePhysics => {
                            runtime
                                .run_pre_physics_with_ui(world, ui_tree)
                                .expect("noop ui script");
                            dirty_after_script = ui_tree.is_dirty();
                        }
                        _ => {}
                    }
                    Ok(())
                })
                .unwrap();
            dirty_after_script
        };
        assert!(
            !world_and_ui_check(&mut sim, &mut rt),
            "no-op set_ui_visible/set_ui_text must keep UiTree::is_dirty() == false"
        );
        assert_eq!(
            sim.ui_tree().layout_resolve_count(),
            initial_resolves,
            "clean UiTree must not trigger extra Taffy layout resolves"
        );

        // Now hot-reload to mutate the text and verify existing text metrics are preserved.
        let update_src = r#"
--!strict
local M = {}
function M.on_pre_physics(_world: World, cmd: CommandBuffer): ()
    cmd:set_ui_text("HudLabel", "HP: 80")
end
return M
"#;
        rt.hot_reload("ui_noop.luau", update_src).unwrap();
        rt.step_sim_world(&mut sim).unwrap();

        let text_spec = sim
            .ui_tree()
            .node_by_id("HudLabel")
            .unwrap()
            .text
            .as_ref()
            .unwrap();
        assert_eq!(text_spec.content, "HP: 80");
        assert_eq!(text_spec.font_size, 28.0);
        assert_eq!(text_spec.line_height_ratio, Some(1.4));
        assert_eq!(text_spec.advance_ratio, Some(0.65));
        assert!(!text_spec.wrap);
        assert_eq!(sim.ui_tree().layout_resolve_count(), initial_resolves + 1);
    }

    #[test]
    fn luau_modal_toggle_traps_gameplay_input_and_is_bit_exact_across_50_rollbacks() {
        use tethys_sim::{
            InputActionMap, InputTraceOutcome, KeyCode, PhysicsPlane, TickInputFrame,
        };

        let ui_json = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "style": { "width": { "px": 1280.0 }, "height": { "px": 720.0 } },
                "children": [
                    {
                        "id": "StatusHud",
                        "visible": true,
                        "text": { "content": "Playing", "font_size": 20.0 },
                        "style": { "width": { "px": 200.0 }, "height": { "px": 32.0 } }
                    },
                    {
                        "id": "PauseModal",
                        "visible": false,
                        "modal": true,
                        "interactive": true,
                        "z_index": 100,
                        "style": {
                            "position": "absolute",
                            "width": { "px": 400.0 },
                            "height": { "px": 300.0 }
                        }
                    }
                ]
            }
        }"#;

        let script_src = r#"
--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    if tethys.ui.action_just_pressed("ui_cancel") then
        local open: boolean = tethys.ui.is_visible("PauseModal")
        local next_open: boolean = not open
        cmd:set_ui_visible("PauseModal", next_open)
        cmd:set_ui_text("StatusHud", if next_open then "Paused" else "Playing")
    end

    if not tethys.ui.is_modal_active() and tethys.input.is_pressed("move_right") then
        world:query({ "Transform3D" }, function(batch)
            local buf = batch.Transform3D.buffer
            local offs = batch.Transform3D.offsets
            local x: number = buffer.readf32(buf, offs.pos_x)
            buffer.writef32(buf, offs.pos_x, x + 1.0)
        end)
    end
end

return M
"#;

        let build_world_and_runtime = || {
            let mut action_map = InputActionMap::default();
            action_map.bind_key(KeyCode::KeyD, "move_right");

            let mut sim = SimWorldBuilder::new()
                .seed(0xC0DE_5050)
                .clock(SimClock::HZ_60)
                .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
                .input_action_map(action_map)
                .ui_json(ui_json)
                .checkpoint_slots(2)
                .build_unsealed()
                .unwrap();
            register_script_events(sim.world_mut()).unwrap();
            sim.seal().unwrap();

            let mover = sim.world_mut().spawn();
            sim.world_mut()
                .insert(mover, Transform3D::IDENTITY)
                .unwrap();

            let mut rt =
                ScriptRuntime::from_sealed_world(sim.world(), None, ScriptVmConfig::default())
                    .unwrap();
            rt.load_script("pause_modal.luau", ScriptPhase::PrePhysics, script_src)
                .unwrap();
            (sim, rt, mover)
        };

        let make_frame_for_tick = |tick: u64| -> Option<TickInputFrame> {
            match tick % 12 {
                // Hold move_right while unpaused
                0 => Some(TickInputFrame::new(tick).key_down(KeyCode::KeyD)),
                // Press Escape -> opens PauseModal
                2 => Some(TickInputFrame::new(tick).key_down(KeyCode::Escape)),
                // Release Escape -> PauseModal stays open
                3 => Some(TickInputFrame::new(tick).key_up(KeyCode::Escape)),
                // Release & re-press move_right while PauseModal is open -> trapped by PauseModal!
                4 => Some(TickInputFrame::new(tick).key_up(KeyCode::KeyD)),
                5 => Some(TickInputFrame::new(tick).key_down(KeyCode::KeyD)),
                // Press Escape again -> closes PauseModal
                7 => Some(TickInputFrame::new(tick).key_down(KeyCode::Escape)),
                8 => Some(TickInputFrame::new(tick).key_up(KeyCode::Escape)),
                // Release & re-press move_right after modal closes -> resumes moving
                9 => Some(TickInputFrame::new(tick).key_up(KeyCode::KeyD)),
                10 => Some(TickInputFrame::new(tick).key_down(KeyCode::KeyD)),
                11 => Some(TickInputFrame::new(tick).key_up(KeyCode::KeyD)),
                _ => None,
            }
        };

        // 1. Continuous reference run over 150 ticks, verifying modal open/close & trapping semantics.
        let (mut sim_ref, mut rt_ref, mover_ref) = build_world_and_runtime();
        let mut ref_hashes = Vec::with_capacity(151);
        ref_hashes.push(sim_ref.state_hash());
        let mut pos_at_open = 0.0_f32;

        for tick in 0..150u64 {
            if let Some(frame) = make_frame_for_tick(tick) {
                sim_ref.stage_input_frame(frame);
            }
            rt_ref.step_sim_world(&mut sim_ref).unwrap();
            ref_hashes.push(sim_ref.state_hash());

            if tick == 2 {
                assert!(
                    sim_ref
                        .ui_tree()
                        .node_by_id("PauseModal")
                        .unwrap()
                        .effective_visible
                );
                assert!(sim_ref.ui_tree().active_modal().is_some());
                assert_eq!(
                    sim_ref
                        .ui_tree()
                        .node_by_id("StatusHud")
                        .unwrap()
                        .text
                        .as_ref()
                        .unwrap()
                        .content,
                    "Paused"
                );
                pos_at_open = sim_ref
                    .world()
                    .get::<Transform3D>(mover_ref)
                    .unwrap()
                    .unwrap()
                    .pos[0];
            } else if tick == 3 {
                // Escape release must NOT close the modal.
                assert!(
                    sim_ref
                        .ui_tree()
                        .node_by_id("PauseModal")
                        .unwrap()
                        .effective_visible
                );
            } else if tick == 5 {
                // Gameplay input pressed while PauseModal is open must be trapped by PauseModal.
                assert!(sim_ref.ui_traces().iter().any(|t| {
                    t.action == "move_right"
                        && matches!(
                            &t.outcome,
                            InputTraceOutcome::ConsumedBy { node_id, .. } if node_id == "PauseModal"
                        )
                }));
                let cur_x = sim_ref
                    .world()
                    .get::<Transform3D>(mover_ref)
                    .unwrap()
                    .unwrap()
                    .pos[0];
                assert_eq!(
                    cur_x, pos_at_open,
                    "mover must not advance while PauseModal traps input"
                );
            } else if tick == 7 {
                // Second Escape press closes PauseModal deterministically.
                assert!(
                    !sim_ref
                        .ui_tree()
                        .node_by_id("PauseModal")
                        .unwrap()
                        .effective_visible
                );
                assert!(sim_ref.ui_tree().active_modal().is_none());
            }
        }

        // 2. 50-rollback determinism run on a single hot ScriptRuntime + SimWorld.
        let (mut sim_rb, mut rt_rb, _) = build_world_and_runtime();
        let mut rollbacks = 0usize;

        for tick in 0..150u64 {
            if tick % 3 == 0 && rollbacks < 50 {
                sim_rb.capture_checkpoint(0).unwrap();
                let saved_input = rt_rb.snapshot_input_state();

                // Speculatively step 2 ticks forward with divergent noise, then roll back.
                for la in 0..2u64 {
                    if let Some(frame) = make_frame_for_tick(tick + la) {
                        sim_rb.stage_input_frame(frame);
                    }
                    rt_rb.step_sim_world(&mut sim_rb).unwrap();
                }

                assert_eq!(sim_rb.restore_checkpoint(0).unwrap(), tick);
                rt_rb.restore_input_state(&saved_input);
                assert_eq!(sim_rb.state_hash(), ref_hashes[tick as usize]);
                rollbacks += 1;
            }

            if let Some(frame) = make_frame_for_tick(tick) {
                sim_rb.stage_input_frame(frame);
            }
            rt_rb.step_sim_world(&mut sim_rb).unwrap();
            assert_eq!(
                sim_rb.state_hash(),
                ref_hashes[(tick + 1) as usize],
                "state_hash diverged after rollback at post-tick {}",
                tick + 1
            );
        }

        assert_eq!(rollbacks, 50);
        assert_eq!(sim_rb.state_hash(), sim_ref.state_hash());
        assert_eq!(sim_rb.world().state_hash(), sim_ref.world().state_hash());
    }

    #[test]
    fn tethys_nav_strict_luau_api_returns_native_vectors_and_meters_astar_fuel() {
        use tethys_sim::{
            NavGrid2D, NavGrid2DConfig, PhysicsPlane, SimWorldBuilder, StaticColliderSet2DBuilder,
            WorldProfileConfig,
        };

        // Build a 20m x 12m 2D grid with a vertical wall at x = 5.0 spanning y in [-4.0, 3.0],
        // forcing A* to detour around the top gap (y > 3.0).
        let mut wall_builder = StaticColliderSet2DBuilder::new();
        wall_builder.add_cuboid([5.0, -0.5].into(), [0.5, 3.5].into());
        let static_cols = wall_builder.build().unwrap();
        let grid = NavGrid2D::from_static_colliders(
            &static_cols,
            NavGrid2DConfig {
                cell_size: 0.5,
                agent_radius: 0.25,
                plane: PhysicsPlane::XY,
                bounds_min: Some([0.0, -6.0]),
                bounds_max: Some([12.0, 6.0]),
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap();

        let mut sim = SimWorldBuilder::new()
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .nav_world(grid)
            .build()
            .unwrap();

        // 1. Validate module-scope `tethys.nav` access is rejected by static validator.
        let bad_module_scope = r#"--!strict
local W: boolean = tethys.nav.is_walkable(1.0, 0.0, 0.0)
local M = {}
function M.on_pre_physics(world, cmd)
    assert(W == true)
end
return M
"#;
        let bad_val = validate_script(
            "bad_nav_scope.luau",
            bad_module_scope,
            None,
            &crate::validator::ValidatorConfig::default(),
        );
        assert!(bad_val.is_err(), "module-scope tethys.nav must be rejected");

        // 2. Valid `--!strict` script verifying native Luau `vector` waypoints, `is_walkable`,
        //    `nearest_point`, unreachable/non-finite `nil`, and `tethys.nav` frozen table.
        let nav_src = r#"--!strict
local M = {}

function M.on_pre_physics(world, cmd)
    assert(table.isfrozen(tethys.nav))
    assert(tethys.nav.is_walkable(1.0, 0.0, 0.0) == true)
    assert(tethys.nav.is_walkable(4.4, 0.0, 0.0) == false)
    assert(tethys.nav.is_walkable(0 / 0, 0.0, 0.0) == false)

    local snapped = tethys.nav.nearest_point(4.4, 0.0, 0.0)
    assert(snapped ~= nil)
    assert(type(snapped) == "vector")
    assert(tethys.nav.is_walkable(snapped.x, snapped.y, snapped.z) == true)
    assert(tethys.nav.nearest_point(0 / 0, 0.0, 0.0) == nil)

    local path = tethys.nav.find_path(1.0, -2.0, 0.0, 10.0, -2.0, 0.0)
    assert(path ~= nil)
    assert(#path >= 2)
    for i = 1, #path do
        local wp = path[i]
        assert(type(wp) == "vector")
        assert(wp.z == 0)
    end
    -- Non-finite inputs return nil cleanly.
    assert(tethys.nav.find_path(0 / 0, 0.0, 0.0, 10.0, 0.0, 0.0) == nil)

    cmd:guard("nav_ok", true, { waypoints = #path })
end

return M
"#;

        let catalog = ComponentCatalog::from_sealed_world(sim.world(), None).unwrap();
        let mut rt = ScriptRuntime::new(catalog.clone(), ScriptVmConfig::default()).unwrap();
        rt.load_script("nav_test.luau", ScriptPhase::PrePhysics, nav_src)
            .unwrap();

        // `step_sim_world` automatically syncs `sim.nav_world()` into `ScriptRuntime`!
        rt.step_sim_world(&mut sim).unwrap();
        assert_eq!(rt.guards().entries().len(), 1);
        assert_eq!(rt.guards().entries()[0].guard, "nav_ok");

        // 3. Dynamic proportional fuel metering: longer detour query charges strictly more fuel
        //    than a trivial same-cell query, and a tight fuel budget trips `FuelExhausted`.
        let short_src = r#"--!strict
local M = {}
function M.on_pre_physics(world, cmd)
    local p = tethys.nav.find_path(1.0, 0.0, 0.0, 1.1, 0.0, 0.0)
    assert(p ~= nil)
end
return M
"#;
        let long_src = r#"--!strict
local M = {}
function M.on_pre_physics(world, cmd)
    local p = tethys.nav.find_path(1.0, -2.0, 0.0, 10.0, -2.0, 0.0)
    assert(p ~= nil)
end
return M
"#;
        let mut rt_short = ScriptRuntime::new(catalog.clone(), ScriptVmConfig::default()).unwrap();
        rt_short
            .load_script("nav_short.luau", ScriptPhase::PrePhysics, short_src)
            .unwrap();
        rt_short.step_sim_world(&mut sim).unwrap();
        let short_fuel = rt_short.vm().last_fuel_used();

        let mut rt_long = ScriptRuntime::new(catalog.clone(), ScriptVmConfig::default()).unwrap();
        rt_long
            .load_script("nav_long.luau", ScriptPhase::PrePhysics, long_src)
            .unwrap();
        rt_long.step_sim_world(&mut sim).unwrap();
        let long_fuel = rt_long.vm().last_fuel_used();

        assert!(
            long_fuel > short_fuel,
            "long detour A* query ({long_fuel} fuel) must charge strictly more fuel than trivial query ({short_fuel} fuel)"
        );

        // Set budget strictly below `long_fuel` (but above `BASE_NAV_CALL_FUEL`) so proportional
        // node-expansion charging trips `ScriptError::FuelExhausted` cleanly!
        rt_long.set_fuel_budget(short_fuel.max(crate::BASE_NAV_CALL_FUEL + 8));
        let err = rt_long.step_sim_world(&mut sim).unwrap_err();
        assert!(
            matches!(err, ScriptError::FuelExhausted(_)),
            "expected FuelExhausted on tight budget, got {err:?}"
        );
    }

    #[test]
    fn step_sim_world_syncs_and_clamps_nav_query_config_from_sim_world() {
        use tethys_sim::{
            NavGrid2D, NavGrid2DConfig, NavQueryConfig, PhysicsPlane, SimWorldBuilder,
            StaticColliderSet2DBuilder, WorldProfileConfig,
        };

        // Wall forces a multi-cell A* detour so a tight `max_expanded_nodes` aborts pathfinding.
        let mut wall_builder = StaticColliderSet2DBuilder::new();
        wall_builder.add_cuboid([5.0, -0.5].into(), [0.5, 3.5].into());
        let static_cols = wall_builder.build().unwrap();
        let grid = NavGrid2D::from_static_colliders(
            &static_cols,
            NavGrid2DConfig {
                cell_size: 0.5,
                agent_radius: 0.25,
                plane: PhysicsPlane::XY,
                bounds_min: Some([0.0, -6.0]),
                bounds_max: Some([12.0, 6.0]),
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap();

        let mut sim = SimWorldBuilder::new()
            .clock(SimClock::HZ_60)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .nav_world(grid)
            .nav_query_config(NavQueryConfig {
                max_expanded_nodes: 4,
                ..NavQueryConfig::default()
            })
            .build()
            .unwrap();

        let src = r#"--!strict
local M = {}

function M.on_pre_physics(world, cmd)
    local path = tethys.nav.find_path(1.0, -2.0, 0.0, 10.0, -2.0, 0.0)
    cmd:guard("path_found", path ~= nil)
end

return M
"#;

        let catalog = ComponentCatalog::from_sealed_world(sim.world(), None).unwrap();
        let mut rt = ScriptRuntime::new(catalog.clone(), ScriptVmConfig::default()).unwrap();
        rt.load_script("nav_budget_sync.luau", ScriptPhase::PrePhysics, src)
            .unwrap();

        // Tighter `SimWorld::nav_query_config()` (4 nodes) bounds `tethys.nav.find_path` inside
        // `step_sim_world` so the long detour returns `nil`.
        rt.step_sim_world(&mut sim).unwrap();
        assert_eq!(rt.nav_query_config().max_expanded_nodes, 4);
        assert_eq!(rt.guards().entries().len(), 1);
        assert!(!rt.guards().entries()[0].passed);

        // Relaxing `SimWorld`'s ceiling allows `tethys.nav.find_path` to succeed without the VM
        // ceiling having been permanently lowered.
        rt.clear_guards();
        sim.set_nav_query_config(NavQueryConfig::default());
        rt.step_sim_world(&mut sim).unwrap();
        assert_eq!(
            rt.nav_query_config().max_expanded_nodes,
            ScriptVmConfig::default().nav_max_expanded_nodes
        );
        assert_eq!(rt.guards().entries().len(), 1);
        assert!(rt.guards().entries()[0].passed);

        // Conversely, a tighter `ScriptVmConfig::nav_max_expanded_nodes` ceiling is never weakened
        // by a looser `SimWorld::nav_query_config()`.
        let mut rt_tight_vm = ScriptRuntime::new(
            catalog,
            ScriptVmConfig {
                nav_max_expanded_nodes: 4,
                ..ScriptVmConfig::default()
            },
        )
        .unwrap();
        rt_tight_vm
            .load_script("nav_budget_vm.luau", ScriptPhase::PrePhysics, src)
            .unwrap();
        rt_tight_vm.step_sim_world(&mut sim).unwrap();
        assert_eq!(rt_tight_vm.nav_query_config().max_expanded_nodes, 4);
        assert_eq!(rt_tight_vm.guards().entries().len(), 1);
        assert!(!rt_tight_vm.guards().entries()[0].passed);
    }
}
