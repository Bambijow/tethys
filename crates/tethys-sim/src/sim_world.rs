//! Top-level deterministic 9-phase [`SimWorld`] simulation facade, checkpoint/rollback engine,
//! and combined ECS + Physics canonical state digest.

use std::sync::Arc;

use tethys_core::{StateHash, StateHasher};
use tethys_ecs::{EntityId, World, WorldKeyframe};

use crate::anim::system::socket_world_transform_at as eval_socket_world_transform_at;
use crate::anim::{
    AnimLibrary, socket_world_transform as eval_socket_world_transform, step_animation_tick,
};
use crate::components::{
    NavAgent, NavAgentFlags, SimClock, Transform3D, UiInputTraceEvent, WorldProfileConfig,
    register_sim_defaults,
};
use crate::error::{SimError, SimResult};
use crate::hierarchy::HierarchyCache;
use crate::nav::{NavQueryConfig, NavRuntimeState, NavWorld, step_navigation_tick};
use crate::physics::{
    PhysicsBackend2D, PhysicsBackend3D, PhysicsSnapshotPool, PhysicsWorld, StaticColliders,
};
pub use crate::resync::{RESYNC_SNAPSHOT_MAGIC, RESYNC_SNAPSHOT_VERSION};
use crate::resync::{
    decode_header_v1, decode_resync_payload, encode_resync_snapshot_into,
    validate_and_build_nav_runtime, validate_and_prepare_physics,
};
use crate::schedule::{FixedMainSchedule, SimPhase};
use crate::ui::{
    DEFAULT_UI_VIEWPORT_HEIGHT, DEFAULT_UI_VIEWPORT_WIDTH, DeterministicMonospaceMetrics,
    GameplayInputFrame, InputActionMap, InputTrace, ScriptInputState, TextMetricsProvider,
    TickInputFrame, UiDocument, UiInputRouter, UiInteractionEvent, UiRect, UiRouterSnapshot,
    UiTree, UiTreeSnapshot,
};

#[derive(Copy, Clone, Debug)]
enum SeedKind {
    U64(u64),
    Bytes([u8; 32]),
}

#[derive(Debug)]
enum UiBuilderSource {
    Document(Box<UiDocument>),
    Json(String),
}

#[derive(Clone, Debug)]
struct UiCheckpointSlot {
    tick: u64,
    tree: UiTreeSnapshot,
    router: UiRouterSnapshot,
    script_input: ScriptInputState,
    action_map: InputActionMap,
    staged_input: Option<TickInputFrame>,
}

#[derive(Clone, Debug)]
struct NavCheckpointSlot {
    tick: u64,
    runtime: NavRuntimeState,
    query_config: NavQueryConfig,
}

fn clone_option_tick_input_frame(dst: &mut Option<TickInputFrame>, src: &Option<TickInputFrame>) {
    match (dst, src) {
        (Some(d), Some(s)) => {
            d.tick = s.tick;
            d.events.clone_from(&s.events);
        }
        (dst_slot, Some(s)) => {
            *dst_slot = Some(s.clone());
        }
        (dst_slot, None) => {
            *dst_slot = None;
        }
    }
}

/// Ergonomic builder for configuring and constructing a [`SimWorld`] (sealed or unsealed).
#[derive(Debug)]
pub struct SimWorldBuilder {
    seed: SeedKind,
    clock: SimClock,
    profile: WorldProfileConfig,
    schedule: FixedMainSchedule,
    static_colliders: StaticColliders,
    checkpoint_slots: usize,
    ui_source: Option<UiBuilderSource>,
    ui_viewport: Option<[f32; 2]>,
    ui_text_metrics: Option<Arc<dyn TextMetricsProvider>>,
    input_action_map: InputActionMap,
    anim_library: Option<Arc<AnimLibrary>>,
    nav_world: NavWorld,
    nav_query_config: NavQueryConfig,
}

impl Default for SimWorldBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SimWorldBuilder {
    /// Creates a [`SimWorldBuilder`] with seed `0`, 60 Hz [`SimClock`], [`WorldProfileConfig::full_3d`],
    /// an empty schedule, empty static colliders, `8` checkpoint slots, an empty [`UiTree`], and
    /// default [`InputActionMap`] bindings.
    pub fn new() -> Self {
        Self {
            seed: SeedKind::U64(0),
            clock: SimClock::HZ_60,
            profile: WorldProfileConfig::full_3d(),
            schedule: FixedMainSchedule::empty(),
            static_colliders: StaticColliders::None,
            checkpoint_slots: 8,
            ui_source: None,
            ui_viewport: None,
            ui_text_metrics: None,
            input_action_map: InputActionMap::default(),
            anim_library: None,
            nav_world: NavWorld::None,
            nav_query_config: NavQueryConfig::default(),
        }
    }

    /// Sets the deterministic 64-bit RNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = SeedKind::U64(seed);
        self
    }

    /// Sets the deterministic 32-byte RNG seed.
    pub fn seed_bytes(mut self, seed: [u8; 32]) -> Self {
        self.seed = SeedKind::Bytes(seed);
        self
    }

    /// Sets the fixed-timestep [`SimClock`].
    pub fn clock(mut self, clock: SimClock) -> Self {
        self.clock = clock;
        self
    }

    /// Sets the [`WorldProfileConfig`].
    pub fn profile(mut self, profile: WorldProfileConfig) -> Self {
        self.profile = profile;
        self
    }

    /// Sets the validated 9-phase [`FixedMainSchedule`].
    pub fn schedule(mut self, schedule: FixedMainSchedule) -> Self {
        self.schedule = schedule;
        self
    }

    /// Sets the shared immutable [`StaticColliders`].
    pub fn static_colliders(mut self, static_colliders: impl Into<StaticColliders>) -> Self {
        self.static_colliders = static_colliders.into();
        self
    }

    /// Sets the number of pre-allocated rollback checkpoint slots.
    pub fn checkpoint_slots(mut self, checkpoint_slots: usize) -> Self {
        self.checkpoint_slots = checkpoint_slots;
        self
    }

    /// Attaches a declarative [`UiDocument`] that is validated and eagerly resolved at Tick 0
    /// during [`Self::build`] or [`Self::build_unsealed`].
    pub fn ui_document(mut self, doc: UiDocument) -> Self {
        self.ui_source = Some(UiBuilderSource::Document(Box::new(doc)));
        self
    }

    /// Attaches a declarative `ui/*.ui.json` payload that is parsed, validated, and eagerly
    /// resolved at Tick 0 during [`Self::build`] or [`Self::build_unsealed`].
    pub fn ui_json(mut self, json: impl Into<String>) -> Self {
        self.ui_source = Some(UiBuilderSource::Json(json.into()));
        self
    }

    /// Configures the initial logical UI viewport dimensions `[width, height]` applied before
    /// eager Tick-0 layout resolution.
    pub fn ui_viewport(mut self, width: f32, height: f32) -> Self {
        self.ui_viewport = Some([width, height]);
        self
    }

    /// Configures a custom pluggable [`TextMetricsProvider`] applied before eager Tick-0 layout
    /// resolution.
    pub fn ui_text_metrics(mut self, metrics: Arc<dyn TextMetricsProvider>) -> Self {
        self.ui_text_metrics = Some(metrics);
        self
    }

    /// Replaces the deterministic [`InputActionMap`] used for Phase 1 input routing.
    pub fn input_action_map(mut self, map: InputActionMap) -> Self {
        self.input_action_map = map;
        self
    }

    /// Attaches an immutable shared [`AnimLibrary`] used for Phase 3 (`AnimationTick`) playback,
    /// marker emission, and `sim_socket: true` bone pose evaluation.
    pub fn anim_library(mut self, library: Arc<AnimLibrary>) -> Self {
        self.anim_library = Some(library);
        self
    }

    /// Attaches an immutable shared [`NavWorld`] (`NavGrid2D` or `NavMesh3D`) used for Phase 4
    /// (`NavigationStep`) deterministic pathfinding and steering.
    pub fn nav_world(mut self, nav_world: impl Into<NavWorld>) -> Self {
        self.nav_world = nav_world.into();
        self
    }

    /// Configures the default [`NavQueryConfig`] (node expansion cap, partial path behavior, and
    /// path smoothing) used during Phase 4 (`NavigationStep`).
    pub fn nav_query_config(mut self, config: NavQueryConfig) -> Self {
        self.nav_query_config = config;
        self
    }

    /// Builds an unsealed [`SimWorld`] so gameplay components, resources, or events can be
    /// registered on [`SimWorld::world_mut`] prior to calling [`SimWorld::seal`] or [`SimWorld::step`].
    ///
    /// If a UI document or JSON payload was configured, validates the document, eagerly resolves
    /// Tick-0 baseline layout (`resolve_if_dirty`), and reconciles the initial [`UiInputRouter`]
    /// state before returning.
    pub fn build_unsealed(self) -> SimResult<SimWorld> {
        let mut sim = match self.seed {
            SeedKind::U64(seed) => SimWorld::with_seed_unsealed(
                seed,
                self.clock,
                self.profile,
                self.schedule,
                self.static_colliders,
                self.checkpoint_slots,
            )?,
            SeedKind::Bytes(seed) => SimWorld::with_seed_bytes_unsealed(
                seed,
                self.clock,
                self.profile,
                self.schedule,
                self.static_colliders,
                self.checkpoint_slots,
            )?,
        };

        sim.input_action_map = self.input_action_map;
        if let Some(anim_library) = self.anim_library {
            sim.anim_library = anim_library;
        }
        sim.nav_world = self.nav_world;
        sim.nav_query_config = self.nav_query_config;

        if let Some(source) = self.ui_source {
            let doc = match source {
                UiBuilderSource::Document(doc) => *doc,
                UiBuilderSource::Json(json) => UiDocument::from_json_str(&json)?,
            };
            let viewport = self
                .ui_viewport
                .unwrap_or([DEFAULT_UI_VIEWPORT_WIDTH, DEFAULT_UI_VIEWPORT_HEIGHT]);
            let metrics = self
                .ui_text_metrics
                .unwrap_or_else(|| Arc::new(DeterministicMonospaceMetrics::default()));
            let mut ui_tree = UiTree::from_document_with_metrics(&doc, viewport, metrics)?;
            let _ = ui_tree.resolve_if_dirty()?;
            sim.ui_tree = ui_tree;
            sim.ui_router.reconcile_with_tree(&sim.ui_tree);
        } else {
            if let Some([width, height]) = self.ui_viewport {
                sim.ui_tree.set_viewport(width, height)?;
                let _ = sim.ui_tree.resolve_if_dirty()?;
            }
            if let Some(metrics) = self.ui_text_metrics {
                sim.ui_tree.set_text_metrics_provider(metrics);
            }
        }

        Ok(sim)
    }

    /// Builds and seals a [`SimWorld`].
    pub fn build(self) -> SimResult<SimWorld> {
        let mut sim = self.build_unsealed()?;
        sim.seal()?;
        Ok(sim)
    }
}

/// Deterministic, single-threaded (`Send + !Sync`) simulation world facade combining
/// `tethys_ecs::World`, the 9-phase [`FixedMainSchedule`], topological [`HierarchyCache`],
/// dual 2D/3D Rapier [`PhysicsWorld`], headless [`UiTree`] + [`UiInputRouter`], and
/// pre-allocated rollback checkpoint slots.
pub struct SimWorld {
    world: World,
    schedule: FixedMainSchedule,
    hierarchy: HierarchyCache,
    physics: PhysicsWorld,
    physics_pool: PhysicsSnapshotPool,
    ecs_keyframes: Vec<Option<WorldKeyframe>>,
    resync_keyframe_scratch: WorldKeyframe,
    ui_tree: UiTree,
    ui_router: UiInputRouter,
    script_input: ScriptInputState,
    input_action_map: InputActionMap,
    staged_input: Option<TickInputFrame>,
    ui_snapshots: Vec<Option<UiCheckpointSlot>>,
    anim_library: Arc<AnimLibrary>,
    nav_world: NavWorld,
    nav_query_config: NavQueryConfig,
    nav_runtime: NavRuntimeState,
    nav_snapshots: Vec<Option<NavCheckpointSlot>>,
}

impl core::fmt::Debug for SimWorld {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SimWorld")
            .field("world", &self.world)
            .field("schedule", &self.schedule)
            .field("physics", &self.physics)
            .field("ui_tree", &self.ui_tree)
            .field("ui_router", &self.ui_router)
            .field("has_staged_input", &self.staged_input.is_some())
            .field("checkpoint_capacity", &self.ecs_keyframes.len())
            .field("anim_clip_count", &self.anim_library.clips().len())
            .field("anim_skeleton_count", &self.anim_library.skeletons().len())
            .field("has_nav_world", &!self.nav_world.is_none())
            .field("nav_agent_count", &self.nav_runtime.len())
            .finish()
    }
}

impl SimWorld {
    /// Returns a [`SimWorldBuilder`] for ergonomic configuration.
    pub fn builder() -> SimWorldBuilder {
        SimWorldBuilder::new()
    }

    /// Creates and seals a new [`SimWorld`] seeded with `0`.
    pub fn new(
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        Self::with_seed(
            0,
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )
    }

    /// Creates and seals a new [`SimWorld`] with its internal RNG seeded from `seed`.
    pub fn with_seed(
        seed: u64,
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        let mut sim = Self::with_seed_unsealed(
            seed,
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )?;
        sim.seal()?;
        Ok(sim)
    }

    /// Creates and seals a new [`SimWorld`] with its internal RNG seeded from 32 raw bytes.
    pub fn with_seed_bytes(
        seed: [u8; 32],
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        let mut sim = Self::with_seed_bytes_unsealed(
            seed,
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )?;
        sim.seal()?;
        Ok(sim)
    }

    /// Creates an unsealed [`SimWorld`] seeded with `0`, registering native `tethys-sim` defaults
    /// while allowing additional gameplay components/resources/events to be staged before
    /// [`Self::seal`] or [`Self::step`].
    pub fn new_unsealed(
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        Self::with_seed_unsealed(
            0,
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )
    }

    /// Creates an unsealed [`SimWorld`] seeded from `seed` with native `tethys-sim` defaults registered.
    pub fn with_seed_unsealed(
        seed: u64,
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        Self::from_fresh_world(
            World::with_seed(seed),
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )
    }

    /// Creates an unsealed [`SimWorld`] seeded from 32 raw bytes with native `tethys-sim` defaults registered.
    pub fn with_seed_bytes_unsealed(
        seed: [u8; 32],
        clock: SimClock,
        profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        Self::from_fresh_world(
            World::with_seed_bytes(seed),
            clock,
            profile,
            schedule,
            static_colliders,
            checkpoint_slots,
        )
    }

    fn from_fresh_world(
        mut world: World,
        clock: SimClock,
        mut profile: WorldProfileConfig,
        schedule: FixedMainSchedule,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<Self> {
        profile.canonicalize();
        register_sim_defaults(&mut world, clock, profile)?;
        let (physics, physics_pool) =
            PhysicsWorld::from_profile_with_pool(profile, static_colliders, checkpoint_slots)?;
        let mut ecs_keyframes = Vec::with_capacity(checkpoint_slots);
        ecs_keyframes.resize_with(checkpoint_slots, || None);
        let mut ui_snapshots = Vec::with_capacity(checkpoint_slots);
        ui_snapshots.resize_with(checkpoint_slots, || None);
        let mut nav_snapshots = Vec::with_capacity(checkpoint_slots);
        nav_snapshots.resize_with(checkpoint_slots, || None);

        Ok(Self {
            world,
            schedule,
            hierarchy: HierarchyCache::new(),
            physics,
            physics_pool,
            ecs_keyframes,
            resync_keyframe_scratch: WorldKeyframe::new(),
            ui_tree: UiTree::new_empty(),
            ui_router: UiInputRouter::new(),
            script_input: ScriptInputState::new(),
            input_action_map: InputActionMap::default(),
            staged_input: None,
            ui_snapshots,
            anim_library: Arc::new(AnimLibrary::empty()),
            nav_world: NavWorld::None,
            nav_query_config: NavQueryConfig::default(),
            nav_runtime: NavRuntimeState::new(),
            nav_snapshots,
        })
    }

    /// Seals the underlying ECS [`World`] component, resource, and event registries idempotently.
    pub fn seal(&mut self) -> SimResult<()> {
        self.world.seal()?;
        Ok(())
    }

    /// Returns `true` if the underlying ECS [`World`] has been sealed.
    #[inline]
    pub fn is_sealed(&self) -> bool {
        self.world.is_sealed()
    }

    /// Returns a shared reference to the underlying ECS [`World`].
    #[inline]
    pub fn world(&self) -> &World {
        &self.world
    }

    /// Returns a mutable reference to the underlying ECS [`World`].
    #[inline]
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Returns a shared reference to the 9-phase [`FixedMainSchedule`].
    #[inline]
    pub fn schedule(&self) -> &FixedMainSchedule {
        &self.schedule
    }

    /// Returns a mutable reference to the 9-phase [`FixedMainSchedule`].
    #[inline]
    pub fn schedule_mut(&mut self) -> &mut FixedMainSchedule {
        &mut self.schedule
    }

    /// Returns a shared reference to the topological [`HierarchyCache`].
    #[inline]
    pub fn hierarchy(&self) -> &HierarchyCache {
        &self.hierarchy
    }

    /// Returns a mutable reference to the topological [`HierarchyCache`].
    #[inline]
    pub fn hierarchy_mut(&mut self) -> &mut HierarchyCache {
        &mut self.hierarchy
    }

    /// Returns a shared reference to the [`PhysicsWorld`].
    #[inline]
    pub fn physics(&self) -> &PhysicsWorld {
        &self.physics
    }

    /// Returns a mutable reference to the [`PhysicsWorld`].
    #[inline]
    pub fn physics_mut(&mut self) -> &mut PhysicsWorld {
        &mut self.physics
    }

    /// Returns a shared reference to the [`PhysicsSnapshotPool`].
    #[inline]
    pub fn physics_pool(&self) -> &PhysicsSnapshotPool {
        &self.physics_pool
    }

    /// Returns a shared reference to the active [`PhysicsBackend2D`], if using a 2D profile.
    #[inline]
    pub fn backend_2d(&self) -> Option<&PhysicsBackend2D> {
        self.physics.backend_2d()
    }

    /// Returns a mutable reference to the active [`PhysicsBackend2D`], if using a 2D profile.
    #[inline]
    pub fn backend_2d_mut(&mut self) -> Option<&mut PhysicsBackend2D> {
        self.physics.backend_2d_mut()
    }

    /// Returns a shared reference to the active [`PhysicsBackend3D`], if using `Full3D`.
    #[inline]
    pub fn backend_3d(&self) -> Option<&PhysicsBackend3D> {
        self.physics.backend_3d()
    }

    /// Returns a mutable reference to the active [`PhysicsBackend3D`], if using `Full3D`.
    #[inline]
    pub fn backend_3d_mut(&mut self) -> Option<&mut PhysicsBackend3D> {
        self.physics.backend_3d_mut()
    }

    /// Attaches a 2D impulse joint between two tracked rigid-body entities.
    pub fn add_impulse_joint_2d(
        &mut self,
        entity1: EntityId,
        entity2: EntityId,
        joint: impl Into<rapier2d::dynamics::GenericJoint>,
        wake_up: bool,
    ) -> Option<rapier2d::dynamics::ImpulseJointHandle> {
        self.physics
            .add_impulse_joint_2d(entity1, entity2, joint, wake_up)
    }

    /// Attaches a 3D impulse joint between two tracked rigid-body entities.
    pub fn add_impulse_joint_3d(
        &mut self,
        entity1: EntityId,
        entity2: EntityId,
        joint: impl Into<rapier3d::dynamics::GenericJoint>,
        wake_up: bool,
    ) -> Option<rapier3d::dynamics::ImpulseJointHandle> {
        self.physics
            .add_impulse_joint_3d(entity1, entity2, joint, wake_up)
    }

    /// Reads the current [`SimClock`] singleton resource.
    pub fn clock(&self) -> SimResult<SimClock> {
        Ok(*self.world.resource::<SimClock>()?)
    }

    /// Reads the current monotonic tick counter from [`SimClock`].
    pub fn tick(&self) -> SimResult<u64> {
        Ok(self.clock()?.tick())
    }

    /// Reads the current [`WorldProfileConfig`] singleton resource.
    pub fn profile_config(&self) -> SimResult<WorldProfileConfig> {
        Ok(*self.world.resource::<WorldProfileConfig>()?)
    }

    /// Returns the total number of pre-allocated rollback checkpoint slots.
    #[inline]
    pub fn checkpoint_capacity(&self) -> usize {
        self.ecs_keyframes.len()
    }

    /// Replaces the immutable simulation-plane [`AnimLibrary`] used during `SimPhase::AnimationTick`
    /// and [`Self::socket_world_transform`].
    #[inline]
    pub fn set_anim_library(&mut self, library: Arc<AnimLibrary>) {
        self.anim_library = library;
    }

    /// Returns a shared reference to the active immutable [`AnimLibrary`].
    #[inline]
    pub fn anim_library(&self) -> &Arc<AnimLibrary> {
        &self.anim_library
    }

    /// Replaces the immutable shared [`NavWorld`] used during Phase 4 (`SimPhase::NavigationStep`).
    ///
    /// Stops active agents cleanly (zeroing [`NavAgent::desired_velocity`] and clearing
    /// [`NavAgentFlags::HAS_PATH`] / [`NavAgentFlags::ARRIVED`] in deterministic ascending
    /// [`EntityId`] order) and clears cached per-agent paths in [`Self::nav_runtime`] so active
    /// agents immediately replan against the new navigation topology (or stay cleanly stopped when
    /// set to [`NavWorld::None`]).
    #[inline]
    pub fn set_nav_world(&mut self, nav_world: impl Into<NavWorld>) {
        self.nav_world = nav_world.into();
        let entities: Vec<EntityId> = self.nav_runtime.agents().keys().copied().collect();
        for entity in entities {
            if !self.world.is_alive(entity) {
                continue;
            }
            let Ok(Some(before)) = self.world.get::<NavAgent>(entity).map(|opt| opt.copied())
            else {
                continue;
            };
            let mut agent = before;
            agent.desired_velocity = [0.0, 0.0, 0.0];
            agent.flags &= !(NavAgentFlags::HAS_PATH | NavAgentFlags::ARRIVED);
            if bytemuck::bytes_of(&agent) != bytemuck::bytes_of(&before) {
                if let Ok(Some(slot)) = self.world.get_mut::<NavAgent>(entity) {
                    *slot = agent;
                }
            }
        }
        self.nav_runtime.clear();
    }

    /// Returns a shared reference to the active [`NavWorld`].
    #[inline]
    pub fn nav_world(&self) -> &NavWorld {
        &self.nav_world
    }

    /// Replaces the [`NavQueryConfig`] used during Phase 4 (`SimPhase::NavigationStep`).
    #[inline]
    pub fn set_nav_query_config(&mut self, config: NavQueryConfig) {
        self.nav_query_config = config;
    }

    /// Returns the active [`NavQueryConfig`] used during Phase 4 (`SimPhase::NavigationStep`).
    #[inline]
    pub const fn nav_query_config(&self) -> NavQueryConfig {
        self.nav_query_config
    }

    /// Returns a shared reference to the rollback-safe [`NavRuntimeState`].
    #[inline]
    pub fn nav_runtime(&self) -> &NavRuntimeState {
        &self.nav_runtime
    }

    /// Returns the currently planned navigation waypoint slice for `entity`, if any.
    #[inline]
    pub fn agent_path(&self, entity: EntityId) -> Option<&[[f32; 3]]> {
        self.nav_runtime.agent_path(entity)
    }

    /// Queries the deterministic world-space [`Transform3D`] of `socket_id` on `entity` at its
    /// current [`crate::AnimPlayer`] `(time_ticks, sub_tick_q16)` state, propagating any `Parent` /
    /// `SocketAttach` chain.
    ///
    /// Note on tick timing: during `SimPhase::AnimationTick`, [`crate::SocketAttach`] entities are
    /// posed at tick `N` (matching that tick's [`crate::AnimEvent`]s) before playing
    /// [`crate::AnimPlayer`] components advance from `N` to `N + 1`. Calling this method after
    /// `AnimationTick` (for example in `ScriptPostPhysics` or after [`Self::step`]) therefore
    /// evaluates the advanced `N + 1` pose. To query the exact pose at an emitted
    /// [`crate::AnimEvent`]'s `anim_tick`, use [`Self::socket_world_transform_at`].
    ///
    /// Returns `None` if `entity` is dead, lacks [`Transform3D`], [`crate::AnimPlayer`], or a
    /// matching [`crate::SimSkeleton`] socket, or if a cycle / depth limit overflow occurs.
    pub fn socket_world_transform(&self, entity: EntityId, socket_id: u32) -> Option<Transform3D> {
        eval_socket_world_transform(&self.world, &self.anim_library, entity, socket_id)
    }

    /// Queries the deterministic world-space [`Transform3D`] of `socket_id` on `entity` at an
    /// explicit fixed-point `(time_ticks, sub_tick_q16)` playback position on `entity`'s active
    /// [`crate::AnimPlayer`] clip, propagating any `Parent` / `SocketAttach` ancestor chain.
    ///
    /// Enables `ScriptPostPhysics` and post-step handlers processing an
    /// `AnimEvent { anim_tick, .. }` to query the exact tick-`anim_tick` socket pose
    /// deterministically with zero extra rollback state.
    ///
    /// Returns `None` if `entity` is dead, lacks [`Transform3D`], [`crate::AnimPlayer`], or a
    /// matching [`crate::SimSkeleton`] socket, or if a cycle / depth limit overflow occurs.
    pub fn socket_world_transform_at(
        &self,
        entity: EntityId,
        socket_id: u32,
        time_ticks: u32,
        sub_tick_q16: u32,
    ) -> Option<Transform3D> {
        eval_socket_world_transform_at(
            &self.world,
            &self.anim_library,
            entity,
            socket_id,
            time_ticks,
            sub_tick_q16,
        )
    }

    /// Replaces the active headless [`UiTree`] from `doc` while preserving the currently
    /// configured logical viewport and [`TextMetricsProvider`], clears stale
    /// [`crate::ui::UiNodeIndex`] handles on [`UiInputRouter`] while preserving held gameplay
    /// input tracking, eagerly resolves the baseline layout, and reconciles router state
    /// immediately (disarming held gameplay inputs if the new document contains an active modal).
    ///
    /// On validation or layout failure, leaves the existing UI tree and router untouched.
    pub fn load_ui_document(&mut self, doc: &UiDocument) -> SimResult<()> {
        let viewport = self.ui_tree.viewport();
        let metrics = Arc::clone(self.ui_tree.metrics());
        let mut next_tree = UiTree::from_document_with_metrics(doc, viewport, metrics)?;
        let _ = next_tree.resolve_if_dirty()?;
        self.ui_tree = next_tree;
        self.ui_router.reset_node_handles();
        self.ui_router.reconcile_with_tree(&self.ui_tree);
        Ok(())
    }

    /// Parses a `ui/*.ui.json` payload and loads it via [`Self::load_ui_document`].
    pub fn load_ui_json(&mut self, json: &str) -> SimResult<()> {
        let doc = UiDocument::from_json_str(json)?;
        self.load_ui_document(&doc)
    }

    /// Updates the logical UI viewport `[width, height]` on [`Self::ui_tree`].
    ///
    /// Marks the tree dirty on change without eagerly running Taffy so callers and incremental
    /// layout tests can observe resolution during Phase 1 (`InputIngest` lazy guard) or Phase 7
    /// (`UiLayoutResolve`). Use [`SimWorldBuilder::ui_viewport`] to apply an initial viewport
    /// before eager Tick-0 baseline resolution.
    pub fn set_ui_viewport(&mut self, width: f32, height: f32) -> SimResult<()> {
        self.ui_tree.set_viewport(width, height)
    }

    /// Stages a deterministic [`TickInputFrame`] for routing during Phase 1 (`InputIngest`) of
    /// the next simulation tick.
    ///
    /// Callers should set `frame.tick` to match [`Self::tick`] so recorded traces and
    /// [`GameplayInputFrame::tick`] align with the simulation clock.
    ///
    /// Canonicalizes `-0.0` float coordinates to `+0.0` immediately so pre-step
    /// [`Self::state_hash`] and [`Self::capture_checkpoint`] observe canonical payloads.
    pub fn stage_input_frame(&mut self, mut frame: TickInputFrame) {
        frame.canonicalize();
        self.staged_input = Some(frame);
    }

    /// Returns a shared reference to the headless [`UiTree`].
    #[inline]
    pub fn ui_tree(&self) -> &UiTree {
        &self.ui_tree
    }

    /// Returns a mutable reference to the headless [`UiTree`].
    #[inline]
    pub fn ui_tree_mut(&mut self) -> &mut UiTree {
        &mut self.ui_tree
    }

    /// Returns a shared reference to the deterministic [`UiInputRouter`].
    #[inline]
    pub fn ui_router(&self) -> &UiInputRouter {
        &self.ui_router
    }

    /// Returns a mutable reference to the deterministic [`UiInputRouter`].
    #[inline]
    pub fn ui_router_mut(&mut self) -> &mut UiInputRouter {
        &mut self.ui_router
    }

    /// Returns a shared reference to the deterministic [`InputActionMap`].
    #[inline]
    pub fn input_action_map(&self) -> &InputActionMap {
        &self.input_action_map
    }

    /// Returns a mutable reference to the deterministic [`InputActionMap`].
    #[inline]
    pub fn input_action_map_mut(&mut self) -> &mut InputActionMap {
        &mut self.input_action_map
    }

    /// Returns the currently staged uncommitted [`TickInputFrame`], if any.
    #[inline]
    pub fn staged_input(&self) -> Option<&TickInputFrame> {
        self.staged_input.as_ref()
    }

    /// Returns a shared reference to the authoritative deterministic [`ScriptInputState`]
    /// synchronized from [`Self::ui_router`] during Phase 1 (`InputIngest`).
    #[inline]
    pub fn script_input(&self) -> &ScriptInputState {
        &self.script_input
    }

    /// Returns a mutable reference to the authoritative deterministic [`ScriptInputState`].
    #[inline]
    pub fn script_input_mut(&mut self) -> &mut ScriptInputState {
        &mut self.script_input
    }

    /// Synchronizes [`Self::script_input`] from the current [`Self::ui_router`] state.
    #[inline]
    pub fn sync_script_input_from_router(&mut self) {
        self.script_input.sync_from_router(&self.ui_router);
    }

    /// Returns the resolved bounding [`UiRect`] for `node_id`, if present in [`Self::ui_tree`].
    #[inline]
    pub fn ui_rect(&self, node_id: &str) -> Option<UiRect> {
        self.ui_tree.rect_by_id(node_id)
    }

    /// Returns the causal [`InputTrace`] entries recorded during the most recent Phase 1 routing pass.
    #[inline]
    pub fn ui_traces(&self) -> &[InputTrace] {
        self.ui_router.last_traces()
    }

    /// Returns the semantic [`UiInteractionEvent`]s emitted during the most recent tick
    /// (including post-layout Phase 7 reconciliation transitions).
    #[inline]
    pub fn ui_events(&self) -> &[UiInteractionEvent] {
        self.ui_router.last_ui_events()
    }

    /// Returns the filtered [`GameplayInputFrame`] produced for downstream gameplay systems.
    #[inline]
    pub fn gameplay_inputs(&self) -> &GameplayInputFrame {
        self.ui_router.last_gameplay_inputs()
    }

    #[inline]
    fn can_skip_ui_ingest(&self) -> bool {
        self.ui_tree.is_empty()
            && !self.ui_tree.is_dirty()
            && self.staged_input.is_none()
            && self.ui_router.last_traces().is_empty()
            && self.ui_router.last_ui_events().is_empty()
            && self.ui_router.last_just_pressed_ui_actions().is_empty()
            && self.ui_router.last_gameplay_inputs().is_empty()
            && self.ui_router.held_keys().is_empty()
            && self.ui_router.held_gamepad_buttons().is_empty()
            && self.ui_router.held_pointer_buttons().is_empty()
            && self.ui_router.held_actions().is_empty()
            && self.ui_router.focused_node().is_none()
            && self.ui_router.hovered_node().is_none()
            && self.ui_router.pressed_pointer_target().is_none()
    }

    /// Executes one full 9-phase fixed-timestep simulation tick (RFC-002 §1) and returns the
    /// incremented [`SimClock`] tick counter.
    ///
    /// Canonical phase order:
    /// 1. [`SimPhase::InputIngest`]: `world.swap_event_buffers()`, lazy UI resolve + deterministic
    ///    [`UiInputRouter::route_frame`] + POD [`UiInputTraceEvent`] emission (zero-cost fast path
    ///    when no UI tree, staged input, or router state is active), then `InputIngest` systems.
    /// 2. [`SimPhase::ScriptPrePhysics`]: pre-physics gameplay systems.
    /// 3. [`SimPhase::AnimationTick`]: deterministic animation systems.
    /// 4. [`SimPhase::NavigationStep`]: deterministic pathfinding/steering systems.
    /// 5. [`SimPhase::PhysicsStep`]: `PhysicsStep` systems, followed by `PhysicsWorld::step`
    ///    (dirty parent refresh, despawn reconcile, dirty-only ECS -> Rapier sync, `QueryPipeline`
    ///    update, character-controller seam, `PhysicsPipeline::step`, active-island writeback, and
    ///    sorted `CollisionEvent` emission).
    /// 6. [`SimPhase::ScriptPostPhysics`]: post-physics gameplay systems.
    /// 7. [`SimPhase::UiLayoutResolve`]: headless UI layout systems, followed by incremental
    ///    `ui_tree.resolve_if_dirty()` and `ui_router.reconcile_with_tree(&ui_tree)`.
    /// 8. [`SimPhase::TransformPropagate`]: `hierarchy.propagate`, then `TransformPropagate` systems.
    /// 9. [`SimPhase::SnapshotAndEmit`]: `SnapshotAndEmit` systems, followed by explicit
    ///    `SimClock` tick increment.
    pub fn step(&mut self) -> SimResult<u64> {
        self.step_with_phase_hook(|_, _, _, _| Ok(()))
    }

    /// Executes one full 9-phase fixed-timestep simulation tick while invoking `on_phase` once per
    /// [`SimPhase`] with mutable access to the ECS [`World`], [`UiTree`], and [`UiInputRouter`].
    ///
    /// Enables host harnesses, deterministic tests, and future scripting runtimes to inspect or
    /// mutate UI state mid-tick (for example, hiding or showing a modal in `ScriptPostPhysics` or
    /// `UiLayoutResolve`) before Phase 7 post-layout resolution and reconciliation execute.
    pub fn step_with_phase_hook<F>(&mut self, mut on_phase: F) -> SimResult<u64>
    where
        F: FnMut(SimPhase, &mut World, &mut UiTree, &mut UiInputRouter) -> SimResult<()>,
    {
        self.step_with_full_phase_hook(|phase, world, ui_tree, ui_router, _script_input| {
            on_phase(phase, world, ui_tree, ui_router)
        })
    }

    /// Executes one full 9-phase fixed-timestep simulation tick while invoking `on_phase` once per
    /// [`SimPhase`] with access to the ECS [`World`], [`UiTree`], [`UiInputRouter`], and
    /// authoritative post-Phase-1 [`ScriptInputState`].
    pub fn step_with_full_phase_hook<F>(&mut self, mut on_phase: F) -> SimResult<u64>
    where
        F: FnMut(
            SimPhase,
            &mut World,
            &mut UiTree,
            &mut UiInputRouter,
            &ScriptInputState,
        ) -> SimResult<()>,
    {
        self.world.seal()?;

        // Phase 1: InputIngest (tick-barrier double-buffered event swap first).
        self.world.swap_event_buffers()?;
        if !self.can_skip_ui_ingest() {
            let tick = self.world.resource::<SimClock>()?.tick();
            if self.ui_tree.is_dirty() {
                let _ = self.ui_tree.resolve_if_dirty()?;
            }
            let frame = self
                .staged_input
                .take()
                .unwrap_or_else(|| TickInputFrame::new(tick));
            self.ui_router
                .route_frame(&mut self.ui_tree, &self.input_action_map, &frame)?;
            for trace in self.ui_router.last_traces() {
                self.world
                    .send_event(UiInputTraceEvent::from_trace(trace))?;
            }
        }
        self.script_input.sync_from_router(&self.ui_router);
        on_phase(
            SimPhase::InputIngest,
            &mut self.world,
            &mut self.ui_tree,
            &mut self.ui_router,
            &self.script_input,
        )?;
        self.schedule
            .run_phase(SimPhase::InputIngest, &mut self.world)?;

        // Phase 2: ScriptPrePhysics.
        self.schedule
            .run_phase(SimPhase::ScriptPrePhysics, &mut self.world)?;
        on_phase(
            SimPhase::ScriptPrePhysics,
            &mut self.world,
            &mut self.ui_tree,
            &mut self.ui_router,
            &self.script_input,
        )?;

        // Phase 3: AnimationTick (built-in deterministic Q16 playback, AnimEvent emission,
        // and topological SocketAttach evaluation before user AnimationTick systems).
        step_animation_tick(&mut self.world, &self.anim_library)?;
        self.schedule
            .run_phase(SimPhase::AnimationTick, &mut self.world)?;
        on_phase(
            SimPhase::AnimationTick,
            &mut self.world,
            &mut self.ui_tree,
            &mut self.ui_router,
            &self.script_input,
        )?;

        // Phase 4: NavigationStep (built-in deterministic pathfinding, steering, and
        // exact-generation GC before user NavigationStep systems).
        step_navigation_tick(
            &mut self.world,
            &self.nav_world,
            self.nav_query_config,
            &mut self.nav_runtime,
        )?;
        self.schedule
            .run_phase(SimPhase::NavigationStep, &mut self.world)?;
        on_phase(
            SimPhase::NavigationStep,
            &mut self.world,
            &mut self.ui_tree,
            &mut self.ui_router,
            &self.script_input,
        )?;

        // Phase 5: PhysicsStep.
        self.schedule
            .run_phase(SimPhase::PhysicsStep, &mut self.world)?;
        self.physics.step(&mut self.world, &mut self.hierarchy)?;
        on_phase(
            SimPhase::PhysicsStep,
            &mut self.world,
            &mut self.ui_tree,
            &mut self.ui_router,
            &self.script_input,
        )?;

        // Phase 6: ScriptPostPhysics.
        self.schedule
            .run_phase(SimPhase::ScriptPostPhysics, &mut self.world)?;
        on_phase(
            SimPhase::ScriptPostPhysics,
            &mut self.world,
            &mut self.ui_tree,
            &mut self.ui_router,
            &self.script_input,
        )?;

        // Phase 7: UiLayoutResolve + post-layout router reconciliation.
        self.schedule
            .run_phase(SimPhase::UiLayoutResolve, &mut self.world)?;
        on_phase(
            SimPhase::UiLayoutResolve,
            &mut self.world,
            &mut self.ui_tree,
            &mut self.ui_router,
            &self.script_input,
        )?;
        if !self.ui_tree.is_empty()
            || self.ui_tree.is_dirty()
            || self.ui_router.focused_node().is_some()
            || self.ui_router.hovered_node().is_some()
            || self.ui_router.pressed_pointer_target().is_some()
        {
            let _ = self.ui_tree.resolve_if_dirty()?;
            self.ui_router.reconcile_with_tree(&self.ui_tree);
        }

        // Phase 8: TransformPropagate.
        self.hierarchy.propagate(&mut self.world)?;
        self.schedule
            .run_phase(SimPhase::TransformPropagate, &mut self.world)?;
        on_phase(
            SimPhase::TransformPropagate,
            &mut self.world,
            &mut self.ui_tree,
            &mut self.ui_router,
            &self.script_input,
        )?;

        // Phase 9: SnapshotAndEmit + explicit SimClock tick advance.
        self.schedule
            .run_phase(SimPhase::SnapshotAndEmit, &mut self.world)?;
        on_phase(
            SimPhase::SnapshotAndEmit,
            &mut self.world,
            &mut self.ui_tree,
            &mut self.ui_router,
            &self.script_input,
        )?;
        let new_tick = {
            let clock = self.world.resource_mut::<SimClock>()?;
            clock.advance_in_place()?;
            clock.tick()
        };
        Ok(new_tick)
    }

    /// Advances the simulation by `steps` fixed ticks, returning the resulting [`SimClock`] tick.
    pub fn step_n(&mut self, steps: u64) -> SimResult<u64> {
        self.world.seal()?;
        let mut latest = self.tick()?;
        for _ in 0..steps {
            latest = self.step()?;
        }
        Ok(latest)
    }

    /// Captures a full ECS + Physics + UI rollback checkpoint into pre-allocated `slot` in-place
    /// (`World::capture_keyframe_into`, `PhysicsSnapshotPool::capture_slot`,
    /// `UiTree::capture_snapshot_into`, and `UiInputRouter::capture_snapshot_into`), returning the
    /// captured [`SimClock`] tick.
    pub fn capture_checkpoint(&mut self, slot: usize) -> SimResult<u64> {
        let capacity = self.ecs_keyframes.len();
        if slot >= capacity {
            return Err(SimError::SnapshotPoolOutOfBounds { slot, capacity });
        }

        self.world.seal()?;
        let tick = self.world.resource::<SimClock>()?.tick();

        if let Some(kf) = &mut self.ecs_keyframes[slot] {
            self.world.capture_keyframe_into(tick, kf)?;
        } else {
            let mut kf = WorldKeyframe::new();
            self.world.capture_keyframe_into(tick, &mut kf)?;
            self.ecs_keyframes[slot] = Some(kf);
        }

        self.physics_pool.capture_slot(slot, tick, &self.physics)?;

        if let Some(ui_slot) = &mut self.ui_snapshots[slot] {
            ui_slot.tick = tick;
            self.ui_tree.capture_snapshot_into(&mut ui_slot.tree);
            self.ui_router.capture_snapshot_into(&mut ui_slot.router);
            ui_slot.script_input.copy_from(&self.script_input);
            ui_slot.action_map.clone_from(&self.input_action_map);
            clone_option_tick_input_frame(&mut ui_slot.staged_input, &self.staged_input);
        } else {
            let mut tree = UiTreeSnapshot::new();
            self.ui_tree.capture_snapshot_into(&mut tree);
            let mut router = UiRouterSnapshot::new();
            self.ui_router.capture_snapshot_into(&mut router);
            self.ui_snapshots[slot] = Some(UiCheckpointSlot {
                tick,
                tree,
                router,
                script_input: self.script_input.clone(),
                action_map: self.input_action_map.clone(),
                staged_input: self.staged_input.clone(),
            });
        }

        if let Some(nav_slot) = &mut self.nav_snapshots[slot] {
            nav_slot.tick = tick;
            nav_slot.runtime.clone_from_state(&self.nav_runtime);
            nav_slot.query_config = self.nav_query_config;
        } else {
            self.nav_snapshots[slot] = Some(NavCheckpointSlot {
                tick,
                runtime: self.nav_runtime.clone(),
                query_config: self.nav_query_config,
            });
        }

        Ok(tick)
    }

    /// Validates `slot`, static topology, and synchronized ECS/Physics/UI checkpoint ticks
    /// upfront, restores the ECS [`WorldKeyframe`], exact-generation Rapier physics state, and
    /// headless UI tree/router/action-map/staged-input state in-place, invalidates the
    /// [`HierarchyCache`], and returns the restored [`SimClock`] tick.
    pub fn restore_checkpoint(&mut self, slot: usize) -> SimResult<u64> {
        let capacity = self.ecs_keyframes.len();
        if slot >= capacity {
            return Err(SimError::SnapshotPoolOutOfBounds { slot, capacity });
        }

        let physics_tick = self
            .physics_pool
            .validate_restore_slot(slot, &self.physics)?;
        let Some(kf) = &self.ecs_keyframes[slot] else {
            return Err(SimError::SnapshotSlotEmpty { slot });
        };
        let Some(ui_slot) = &self.ui_snapshots[slot] else {
            return Err(SimError::SnapshotSlotEmpty { slot });
        };
        let Some(nav_slot) = &self.nav_snapshots[slot] else {
            return Err(SimError::SnapshotSlotEmpty { slot });
        };
        if kf.tick() != physics_tick
            || ui_slot.tick != physics_tick
            || nav_slot.tick != physics_tick
        {
            return Err(SimError::Serialization {
                reason: "checkpoint ECS keyframe, physics snapshot, UI snapshot, and navigation snapshot ticks diverged",
            });
        }

        self.world.restore_keyframe(kf)?;
        let restored_tick = self.physics_pool.restore_slot(slot, &mut self.physics)?;
        self.ui_tree.restore_snapshot(&ui_slot.tree)?;
        self.ui_router.restore_snapshot(&ui_slot.router);
        self.script_input.copy_from(&ui_slot.script_input);
        self.input_action_map.clone_from(&ui_slot.action_map);
        clone_option_tick_input_frame(&mut self.staged_input, &ui_slot.staged_input);
        self.nav_runtime.clone_from_state(&nav_slot.runtime);
        self.nav_query_config = nav_slot.query_config;
        self.hierarchy.invalidate();
        Ok(restored_tick)
    }

    /// Serializes a cold-path wire `THRS` v1 resync snapshot directly into `out`, clearing `out`
    /// while reusing its existing heap capacity.
    ///
    /// Serializes ONLY deterministic simulation-owned state (ECS keyframe, 2D/3D Rapier physics +
    /// slot metadata, deterministic UI tree/router state excluding host [`TextMetricsProvider`],
    /// [`ScriptInputState`], and navigation runtime/query state). Client-local
    /// [`InputActionMap`], uncommitted `staged_input`, and host [`TextMetricsProvider`] are never
    /// written to the wire.
    pub fn capture_resync_snapshot_into(&mut self, out: &mut Vec<u8>) -> SimResult<()> {
        self.world.seal()?;
        let tick = self.tick()?;
        let mut profile = self.profile_config()?;
        profile.canonicalize();
        let expected_net_state_hash = self.net_state_hash();

        self.world
            .capture_keyframe_into(tick, &mut self.resync_keyframe_scratch)?;

        let ui_tree_wire = self.ui_tree.to_wire_snapshot();
        let mut ui_router_wire = UiRouterSnapshot::new();
        self.ui_router.capture_snapshot_into(&mut ui_router_wire);

        let anim_library_hash = if self.anim_library.is_empty() {
            None
        } else {
            Some(*self.anim_library.library_hash())
        };
        let nav_topology_hash = self.nav_world.topology_hash().map(|h| *h.as_bytes());

        encode_resync_snapshot_into(
            tick,
            expected_net_state_hash,
            profile,
            self.resync_keyframe_scratch.as_bytes(),
            &self.physics,
            ui_tree_wire,
            ui_router_wire,
            &self.script_input,
            anim_library_hash,
            nav_topology_hash,
            self.nav_query_config,
            &self.nav_runtime,
            out,
        )
    }

    /// Allocates and returns a cold-path wire `THRS` v1 resync snapshot by delegating to
    /// [`Self::capture_resync_snapshot_into`].
    pub fn capture_resync_snapshot(&mut self) -> SimResult<Vec<u8>> {
        let mut out = Vec::new();
        self.capture_resync_snapshot_into(&mut out)?;
        Ok(out)
    }

    /// Atomically validates and restores a cold-path wire `THRS` v1 resync snapshot, returning
    /// the restored [`SimClock`] tick.
    ///
    /// Pre-validates header magic/version/bounds, [`WorldProfileConfig`], static collider and
    /// navigation topology hashes, animation library hash, UI tree/router bounds, ECS keyframe
    /// validity, and post-restore [`Self::net_state_hash`] equality before committing. On any
    /// failure, leaves `self` completely untouched.
    ///
    /// Preserves the receiver's client-local [`InputActionMap`], uncommitted `staged_input`, and
    /// host [`TextMetricsProvider`].
    pub fn restore_resync_snapshot(&mut self, bytes: &[u8]) -> SimResult<u64> {
        let (header, payload_bytes) = decode_header_v1(bytes)?;

        // Check world profile dimensionality and plane before mutating anything.
        let local_profile = self.profile_config()?;
        if header.world_profile.profile != local_profile.profile
            || header.world_profile.physics_plane != local_profile.physics_plane
        {
            return Err(SimError::InvalidPhysicsConfig {
                reason: "resync snapshot WorldProfileConfig does not match target SimWorld",
            });
        }

        let mut payload = decode_resync_payload(payload_bytes)?;

        let local_anim_hash = if self.anim_library.is_empty() {
            None
        } else {
            Some(*self.anim_library.library_hash())
        };
        if payload.anim_library_hash != local_anim_hash {
            return Err(SimError::Serialization {
                reason: "resync snapshot AnimLibrary hash does not match target SimWorld",
            });
        }

        let local_nav_hash = self.nav_world.topology_hash().map(|h| *h.as_bytes());
        if payload.nav_topology_hash != local_nav_hash {
            return Err(SimError::Serialization {
                reason: "resync snapshot NavWorld topology hash does not match target SimWorld",
            });
        }

        let nav_entries = payload.take_nav_runtime();
        let mut prepared_physics = validate_and_prepare_physics(payload.physics, &self.physics)?;

        // Build candidate UiTree preserving the receiver's host TextMetricsProvider.
        let mut next_ui_tree =
            UiTree::from_wire_snapshot(&payload.ui_tree, Arc::clone(self.ui_tree.metrics()))?;

        payload
            .ui_router
            .validate_and_canonicalize(next_ui_tree.len())?;
        let mut next_ui_router = UiInputRouter::new();
        next_ui_router.restore_snapshot(&payload.ui_router);

        payload.script_input.validate_and_canonicalize()?;
        let mut next_script_input = payload.script_input;

        let mut next_nav_runtime = validate_and_build_nav_runtime(nav_entries)?;
        let mut next_nav_query_config = payload.nav_query_config;

        // Capture a rollback backup of the ECS world so even a post-restore tick or
        // net_state_hash mismatch leaves `self` completely untouched.
        let backup_tick = self.tick()?;
        self.world
            .capture_keyframe_into(backup_tick, &mut self.resync_keyframe_scratch)?;

        // `restore_keyframe_bytes` pre-validates the entire THKF buffer before mutating `world`.
        self.world.restore_keyframe_bytes(&payload.ecs_keyframe)?;

        // Swap prepared subsystems in O(1) so we can verify tick, profile, and `net_state_hash`.
        prepared_physics.swap_with(&mut self.physics);
        core::mem::swap(&mut self.ui_tree, &mut next_ui_tree);
        core::mem::swap(&mut self.ui_router, &mut next_ui_router);
        core::mem::swap(&mut self.script_input, &mut next_script_input);
        core::mem::swap(&mut self.nav_runtime, &mut next_nav_runtime);
        core::mem::swap(&mut self.nav_query_config, &mut next_nav_query_config);

        let verify_result: SimResult<()> = (|| {
            let restored_tick = self.tick()?;
            if restored_tick != header.tick {
                return Err(SimError::Serialization {
                    reason: "resync snapshot ECS tick does not match THRS header tick",
                });
            }
            let mut restored_profile = self.profile_config()?;
            restored_profile.canonicalize();
            if restored_profile != header.world_profile {
                return Err(SimError::Serialization {
                    reason: "resync snapshot ECS WorldProfileConfig does not match THRS header",
                });
            }
            let actual_net_hash = self.net_state_hash();
            if actual_net_hash != header.expected_net_state_hash {
                return Err(SimError::Serialization {
                    reason: "resync snapshot net_state_hash verification failed",
                });
            }
            Ok(())
        })();

        if let Err(err) = verify_result {
            // Roll back all O(1) swapped subsystems and restore backup ECS keyframe atomically.
            prepared_physics.swap_with(&mut self.physics);
            core::mem::swap(&mut self.ui_tree, &mut next_ui_tree);
            core::mem::swap(&mut self.ui_router, &mut next_ui_router);
            core::mem::swap(&mut self.script_input, &mut next_script_input);
            core::mem::swap(&mut self.nav_runtime, &mut next_nav_runtime);
            core::mem::swap(&mut self.nav_query_config, &mut next_nav_query_config);
            let _ = self.world.restore_keyframe(&self.resync_keyframe_scratch);
            return Err(err);
        }

        // Commit succeeded: update backend gravity cache, clear transient physics scratch, and
        // invalidate HierarchyCache.
        match &mut self.physics {
            PhysicsWorld::Physics2D(backend) => {
                backend.set_gravity_from_3d(header.world_profile.gravity);
                backend.clear_transient_scratch();
            }
            PhysicsWorld::Physics3D(backend) => {
                backend.set_gravity_from_3d(header.world_profile.gravity);
                backend.clear_transient_scratch();
            }
        }
        self.hierarchy.invalidate();
        Ok(header.tick)
    }

    /// Computes a deterministic 256-bit BLAKE3 digest over cross-peer simulation-owned state
    /// (`b"tethys.sim.world_net_state_hash.v1"`): ECS world, 2D/3D Rapier physics, platform-
    /// independent UI tree state (excluding host [`TextMetricsProvider`] and host-metrics-dependent
    /// layout rectangles), [`UiInputRouter`], [`ScriptInputState`], [`AnimLibrary`], [`NavWorld`],
    /// [`NavQueryConfig`], and [`NavRuntimeState`].
    ///
    /// Strictly excludes client-local [`InputActionMap`], uncommitted `staged_input`, and host
    /// [`TextMetricsProvider`] metrics so peers with distinct local bindings, staged input, or
    /// host text metrics (e.g. native vs `wasm32`) produce bit-identical network checksums.
    ///
    /// # Panics
    ///
    /// Panics if the world was constructed via `*_unsealed` and has not yet been sealed via
    /// [`Self::seal`], [`Self::step`], or [`Self::capture_checkpoint`].
    pub fn net_state_hash(&self) -> StateHash {
        let mut hasher = StateHasher::new();
        hasher.update_bytes(b"tethys.sim.world_net_state_hash.v1");
        hasher.update_hash(&self.world.state_hash());
        self.physics.hash_state(&mut hasher);
        self.ui_tree.hash_net_state(&mut hasher);
        self.ui_router.hash_state(&mut hasher);
        self.script_input.hash_state(&mut hasher);
        if !self.anim_library.is_empty() {
            hasher.update_bytes(b"tethys.sim.anim_library.v1");
            hasher.update_bytes(self.anim_library.library_hash());
        }
        match self.nav_world.topology_hash() {
            None => hasher.update_bool(false),
            Some(hash) => {
                hasher.update_bool(true);
                hasher.update_hash(&hash);
            }
        }
        self.nav_query_config.hash_state(&mut hasher);
        self.nav_runtime.hash_state(&mut hasher);
        hasher.finish()
    }

    /// Computes a deterministic 256-bit BLAKE3 digest combining domain tag
    /// `b"tethys.sim.world_state_hash.v1"`, `self.world.state_hash()`, canonical dynamic physics
    /// state (including narrow-phase warm-start impulses), and canonical headless UI tree, input
    /// router, action map, and staged input state.
    ///
    /// # Panics
    ///
    /// Panics if the world was constructed via `*_unsealed` and has not yet been sealed via
    /// [`Self::seal`], [`Self::step`], or [`Self::capture_checkpoint`].
    pub fn state_hash(&self) -> StateHash {
        let mut hasher = StateHasher::new();
        hasher.update_bytes(b"tethys.sim.world_state_hash.v1");
        hasher.update_hash(&self.world.state_hash());
        self.physics.hash_state(&mut hasher);
        self.ui_tree.hash_state(&mut hasher);
        self.ui_router.hash_state(&mut hasher);
        self.script_input.hash_state(&mut hasher);
        self.input_action_map.hash_state(&mut hasher);
        match &self.staged_input {
            None => hasher.update_bool(false),
            Some(frame) => {
                hasher.update_bool(true);
                frame.hash_state(&mut hasher);
            }
        }
        if !self.anim_library.is_empty() {
            hasher.update_bytes(b"tethys.sim.anim_library.v1");
            hasher.update_bytes(self.anim_library.library_hash());
        }
        match self.nav_world.topology_hash() {
            None => hasher.update_bool(false),
            Some(hash) => {
                hasher.update_bool(true);
                hasher.update_hash(&hash);
            }
        }
        self.nav_runtime.hash_state(&mut hasher);
        hasher.finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use rapier2d::dynamics::RevoluteJointBuilder as RevoluteJointBuilder2D;
    use rapier3d::dynamics::SphericalJointBuilder as SphericalJointBuilder3D;
    use rayon::prelude::*;
    use tethys_core::math::{Quat, Vec2, Vec3};

    use crate::components::{
        Collider, CollisionEvent, CollisionEventFlags, CollisionEventKind, GlobalTransform3D,
        Parent, PhysicsPlane, RigidBody, RigidBodyFlags, SimClock, Transform3D, WorldProfileConfig,
    };
    use crate::error::SimError;
    use crate::physics::backend_2d::{
        decompose_quat_2d, quat_mul_algebraic, quat_normalize_algebraic,
    };
    use crate::physics::static_set::{StaticColliderSet2D, StaticColliderSet3D, StaticColliders};
    use crate::schedule::{FixedMainSchedule, FixedMainScheduleBuilder, FnSystem, SimPhase};

    use super::*;

    const _: () = {
        const fn assert_send<T: Send>() {}
        assert_send::<SimWorld>();
    };

    fn assert_transform_has_no_neg_zero(tf: &Transform3D) {
        for v in tf.pos.into_iter().chain(tf.rot).chain(tf.scale) {
            if v == 0.0 {
                assert_eq!(v.to_bits(), 0.0_f32.to_bits(), "Transform3D contained -0.0");
            }
        }
    }

    #[test]
    fn hd2d_xy_and_xz_physics_preserve_tilt_third_axis_and_scale_with_zero_neg_zero() {
        // 1. Hd2D on XY plane: preserve Z depth (pos[2] = 7.25), scale ([1.5, 2.5, 0.75]), and X/Y tilt.
        let mut floor_xy_b = StaticColliderSet2D::builder();
        floor_xy_b.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(20.0, 0.5));
        let floor_xy = floor_xy_b.build_arc().unwrap();

        let mut sim_xy = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::hd_2d(PhysicsPlane::XY),
            FixedMainSchedule::empty(),
            StaticColliders::from(floor_xy),
            2,
        )
        .unwrap();

        let tilt_xy = quat_normalize_algebraic(Quat::from_xyzw(0.22, -0.15, 0.0, 0.963_8));
        let twist_xy =
            quat_normalize_algebraic(Quat::from_xyzw(0.0, 0.0, 0.382_683_43, 0.923_879_5));
        let initial_rot_xy = quat_normalize_algebraic(quat_mul_algebraic(twist_xy, tilt_xy));
        let expected_scale = Vec3::new(1.5, 2.5, 0.75);

        let e_xy = sim_xy.world_mut().spawn();
        sim_xy
            .world_mut()
            .insert(
                e_xy,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.0, 2.0, 7.25),
                    initial_rot_xy,
                    expected_scale,
                ),
            )
            .unwrap();
        sim_xy
            .world_mut()
            .insert(
                e_xy,
                RigidBody::dynamic().with_angular_velocity(Vec3::new(0.0, 0.0, 1.5)),
            )
            .unwrap();
        sim_xy
            .world_mut()
            .insert(e_xy, Collider::cuboid_2d(0.5, 0.5))
            .unwrap();

        let (_, initial_extracted_tilt_xy) =
            decompose_quat_2d(initial_rot_xy, PhysicsPlane::XY).unwrap();

        sim_xy.step_n(45).unwrap();

        let tf_xy = *sim_xy.world().get::<Transform3D>(e_xy).unwrap().unwrap();
        assert_transform_has_no_neg_zero(&tf_xy);
        assert_eq!(tf_xy.pos[2], 7.25, "XY visual Z depth must be preserved");
        assert_eq!(tf_xy.scale_vec(), expected_scale, "scale must be preserved");
        let (_, post_tilt_xy) = decompose_quat_2d(tf_xy.rotation(), PhysicsPlane::XY).unwrap();
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!(
                (initial_extracted_tilt_xy * axis - post_tilt_xy * axis).length() < 1e-5,
                "XY out-of-plane tilt drifted!"
            );
        }

        // 2. Hd2D on XZ plane: gravity along -Z, preserve Y elevation (pos[1] = 3.5), scale, and X/Z tilt.
        let mut wall_xz_b = StaticColliderSet2D::builder();
        wall_xz_b.add_cuboid(Vec2::new(0.0, -4.0), Vec2::new(20.0, 0.5));
        let wall_xz = wall_xz_b.build_arc().unwrap();

        let mut sim_xz = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::hd_2d(PhysicsPlane::XZ).with_gravity([0.0, 0.0, -9.81]),
            FixedMainSchedule::empty(),
            StaticColliders::from(wall_xz),
            2,
        )
        .unwrap();

        let tilt_xz = quat_normalize_algebraic(Quat::from_xyzw(0.19, 0.0, 0.21, 0.959_1));
        let twist_xz = quat_normalize_algebraic(Quat::from_xyzw(0.0, 0.5, 0.0, 0.866_025_4));
        let initial_rot_xz = quat_normalize_algebraic(quat_mul_algebraic(twist_xz, tilt_xz));

        let e_xz = sim_xz.world_mut().spawn();
        sim_xz
            .world_mut()
            .insert(
                e_xz,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(1.0, 3.5, 0.0),
                    initial_rot_xz,
                    expected_scale,
                ),
            )
            .unwrap();
        sim_xz
            .world_mut()
            .insert(
                e_xz,
                RigidBody::dynamic().with_angular_velocity(Vec3::new(0.0, 2.0, 0.0)),
            )
            .unwrap();
        sim_xz
            .world_mut()
            .insert(e_xz, Collider::cuboid(0.5, 0.5, 0.5))
            .unwrap();

        let (_, initial_extracted_tilt_xz) =
            decompose_quat_2d(initial_rot_xz, PhysicsPlane::XZ).unwrap();

        sim_xz.step_n(30).unwrap();

        let tf_xz = *sim_xz.world().get::<Transform3D>(e_xz).unwrap().unwrap();
        assert_transform_has_no_neg_zero(&tf_xz);
        assert_eq!(tf_xz.pos[1], 3.5, "XZ visual Y elevation must be preserved");
        assert!(tf_xz.pos[2] < -0.5, "entity must accelerate along -Z");
        assert_eq!(tf_xz.scale_vec(), expected_scale);
        let (_, post_tilt_xz) = decompose_quat_2d(tf_xz.rotation(), PhysicsPlane::XZ).unwrap();
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!(
                (initial_extracted_tilt_xz * axis - post_tilt_xz * axis).length() < 1e-5,
                "XZ out-of-plane tilt drifted!"
            );
        }
    }

    #[test]
    fn parent_on_dynamic_rigid_body_is_rejected_deterministically() {
        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::full_3d(),
            FixedMainSchedule::empty(),
            StaticColliders::None,
            1,
        )
        .unwrap();

        let parent = sim.world_mut().spawn();
        let child_dyn = sim.world_mut().spawn();
        sim.world_mut()
            .insert(parent, Transform3D::IDENTITY)
            .unwrap();
        sim.world_mut()
            .insert(child_dyn, Transform3D::IDENTITY)
            .unwrap();
        sim.world_mut()
            .insert(child_dyn, RigidBody::dynamic())
            .unwrap();
        sim.world_mut()
            .insert(child_dyn, Collider::ball(0.5))
            .unwrap();
        sim.world_mut()
            .insert(child_dyn, Parent::new(parent))
            .unwrap();

        let err = sim.step().unwrap_err();
        assert_eq!(err.code(), "SIM_PARENTED_DYNAMIC_RIGID_BODY");
        assert_eq!(
            err,
            SimError::ParentedDynamicRigidBody {
                entity: child_dyn,
                parent,
            }
        );

        // Even if the referenced parent is despawned, owning Parent + Dynamic RigidBody is still rejected.
        sim.world_mut().despawn(parent).unwrap();
        let err_dead_parent = sim.step().unwrap_err();
        assert_eq!(
            err_dead_parent,
            SimError::ParentedDynamicRigidBody {
                entity: child_dyn,
                parent,
            }
        );
    }

    #[test]
    fn despawn_reconciles_before_new_spawn_and_sleeping_body_stays_asleep() {
        let mut floor_b = StaticColliderSet2D::builder();
        floor_b.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(30.0, 1.0));
        let floor = floor_b.build_arc().unwrap();

        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::pure_2d(PhysicsPlane::XY),
            FixedMainSchedule::empty(),
            StaticColliders::from(floor),
            2,
        )
        .unwrap();

        // Spawn a sleeping dynamic body resting near the floor and an active body that will be despawned.
        let sleeper = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                sleeper,
                Transform3D::from_translation(Vec3::new(-5.0, 0.5, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(
                sleeper,
                RigidBody::dynamic().with_flags(RigidBodyFlags::START_ASLEEP),
            )
            .unwrap();
        sim.world_mut()
            .insert(sleeper, Collider::cuboid_2d(0.5, 0.5))
            .unwrap();

        let transient = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                transient,
                Transform3D::from_translation(Vec3::new(5.0, 0.4, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(transient, RigidBody::dynamic())
            .unwrap();
        sim.world_mut()
            .insert(transient, Collider::cuboid_2d(0.5, 0.5))
            .unwrap();

        // Step once so both bodies are registered in Rapier and transient collides with floor.
        sim.step().unwrap();
        let sleeper_handle = sim.backend_2d().unwrap().body_handle_of(sleeper).unwrap();
        assert!(
            sim.backend_2d()
                .unwrap()
                .rigid_bodies()
                .get(sleeper_handle)
                .unwrap()
                .is_sleeping(),
            "START_ASLEEP body must start asleep"
        );

        // Step 20 ticks without mutating sleeper in ECS: dirty-only sync must NEVER wake sleeper!
        for _ in 0..20 {
            sim.step().unwrap();
            assert!(
                sim.backend_2d()
                    .unwrap()
                    .rigid_bodies()
                    .get(sleeper_handle)
                    .unwrap()
                    .is_sleeping(),
                "unchanged ECS sync must never wake sleeping body"
            );
        }

        // Now despawn `transient` AND immediately spawn `replacement` recycling the exact same ECS slot index
        // with generation + 1 before stepping!
        let old_col_handle = sim
            .backend_2d()
            .unwrap()
            .collider_handle_of(transient)
            .unwrap();
        sim.world_mut().despawn(transient).unwrap();
        let replacement = sim.world_mut().spawn();
        assert_eq!(replacement.index, transient.index);
        assert_eq!(replacement.generation, transient.generation + 1);

        sim.world_mut()
            .insert(
                replacement,
                Transform3D::from_translation(Vec3::new(8.0, 3.0, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(replacement, RigidBody::dynamic())
            .unwrap();
        sim.world_mut()
            .insert(replacement, Collider::ball(0.4))
            .unwrap();

        sim.step().unwrap();

        // Stage 1 removed `transient`'s collider BEFORE Stage 2 inserted `replacement`'s collider,
        // so `replacement` recycled the Rapier Arena slot index with generation + 1, and frozen static
        // handle 0 remained untouched!
        let static_h0 = sim.backend_2d().unwrap().static_handles()[0];
        assert_eq!(static_h0.into_raw_parts(), (0, 0));

        let new_col_handle = sim
            .backend_2d()
            .unwrap()
            .collider_handle_of(replacement)
            .unwrap();
        assert_eq!(
            new_col_handle.into_raw_parts().0,
            old_col_handle.into_raw_parts().0
        );
        assert!(
            new_col_handle.into_raw_parts().1 > old_col_handle.into_raw_parts().1,
            "Rapier Arena generation must advance on despawn+respawn"
        );
        assert_eq!(
            sim.backend_2d().unwrap().entity_of_collider(new_col_handle),
            Some(replacement)
        );

        // Verify the Stopped(REMOVED) collision event for `transient` carried `transient`'s exact EntityId!
        let events: Vec<CollisionEvent> = sim
            .world()
            .events::<CollisionEvent>()
            .unwrap()
            .iter_current()
            .copied()
            .collect();
        assert!(
            events.iter().any(|ev| {
                ev.entity_a == transient
                    && ev.kind == CollisionEventKind::Stopped as u8
                    && (ev.flags & CollisionEventFlags::REMOVED) != 0
            }),
            "expected Stopped(REMOVED) event for despawned entity, got {events:?}"
        );
    }

    #[test]
    fn checkpoint_rollback_across_spawn_despawn_and_joints_preserves_generations_and_state_hash_2d()
    {
        let build_sim = || {
            let mut static_b = StaticColliderSet2D::builder();
            static_b
                .add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(25.0, 1.0))
                .add_cuboid(Vec2::new(-8.0, 3.0), Vec2::new(0.5, 4.0))
                .add_cuboid(Vec2::new(8.0, 3.0), Vec2::new(0.5, 4.0));
            let static_set = static_b.build_arc().unwrap();

            let mut sim = SimWorld::with_seed(
                0xC0FFEE,
                SimClock::HZ_60,
                WorldProfileConfig::side_25d(),
                FixedMainSchedule::empty(),
                StaticColliders::from(static_set),
                4,
            )
            .unwrap();

            // Stacked boxes + jointed pendulum + sacrificial entity to churn Arena generations!
            let box_a = sim.world_mut().spawn();
            let box_b = sim.world_mut().spawn();
            let churn_1 = sim.world_mut().spawn();
            let anchor = sim.world_mut().spawn();
            let bob = sim.world_mut().spawn();

            for (e, pos) in [
                (box_a, Vec3::new(0.0, 0.6, 1.0)),
                (box_b, Vec3::new(0.1, 1.8, 2.0)),
                (churn_1, Vec3::new(3.0, 2.0, 0.0)),
            ] {
                sim.world_mut()
                    .insert(e, Transform3D::from_translation(pos))
                    .unwrap();
                sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
                sim.world_mut()
                    .insert(e, Collider::cuboid_2d(0.5, 0.5))
                    .unwrap();
            }

            sim.world_mut()
                .insert(
                    anchor,
                    Transform3D::from_translation(Vec3::new(-3.0, 5.0, 0.0)),
                )
                .unwrap();
            sim.world_mut().insert(anchor, RigidBody::fixed()).unwrap();

            sim.world_mut()
                .insert(
                    bob,
                    Transform3D::from_translation(Vec3::new(-1.5, 5.0, 0.0)),
                )
                .unwrap();
            sim.world_mut().insert(bob, RigidBody::dynamic()).unwrap();
            sim.world_mut().insert(bob, Collider::ball(0.4)).unwrap();

            // Step 1 tick so bodies exist in Rapier, then attach a revolute joint and despawn/spawn
            // to advance Arena generations BEFORE checkpointing!
            sim.step().unwrap();
            let joint = RevoluteJointBuilder2D::new()
                .local_anchor1(rapier2d::na::Point2::new(0.0, 0.0))
                .local_anchor2(rapier2d::na::Point2::new(-1.5, 0.0));
            assert!(sim.add_impulse_joint_2d(anchor, bob, joint, true).is_some());

            sim.world_mut().despawn(churn_1).unwrap();
            let churn_2 = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    churn_2,
                    Transform3D::from_translation(Vec3::new(2.5, 4.0, 0.5)),
                )
                .unwrap();
            sim.world_mut()
                .insert(
                    churn_2,
                    RigidBody::dynamic().with_linear_velocity(Vec3::new(-3.0, 0.0, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(churn_2, Collider::ball(0.45))
                .unwrap();

            (sim, churn_2)
        };

        let (mut continuous, continuous_churn2) = build_sim();
        let (mut rolled_back, rb_churn2) = build_sim();
        assert_eq!(continuous_churn2, rb_churn2);

        // Advance 25 ticks so contact manifolds build warm-start impulses and churn_2 has gen > 0.
        continuous.step_n(25).unwrap();
        rolled_back.step_n(25).unwrap();
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        let pre_checkpoint_handle = rolled_back
            .backend_2d()
            .unwrap()
            .collider_handle_of(rb_churn2)
            .unwrap();
        assert!(
            pre_checkpoint_handle.into_raw_parts().1 > 0,
            "churn_2 collider handle must have non-zero Arena generation at checkpoint"
        );

        // Capture checkpoint at tick 26 in slot 1.
        let cp_tick = rolled_back.capture_checkpoint(1).unwrap();
        assert_eq!(cp_tick, 26);

        // Mutate `rolled_back` heavily over 30 speculative ticks: despawn churn_2, spawn 5 extra
        // colliding entities, step physics.
        rolled_back.world_mut().despawn(rb_churn2).unwrap();
        for k in 0..5 {
            let extra = rolled_back.world_mut().spawn();
            rolled_back
                .world_mut()
                .insert(
                    extra,
                    Transform3D::from_translation(Vec3::new(k as f32 * 0.4, 3.0, 0.0)),
                )
                .unwrap();
            rolled_back
                .world_mut()
                .insert(extra, RigidBody::dynamic())
                .unwrap();
            rolled_back
                .world_mut()
                .insert(extra, Collider::ball(0.3))
                .unwrap();
        }
        rolled_back.step_n(30).unwrap();
        assert_ne!(continuous.state_hash(), rolled_back.state_hash());

        // Restore checkpoint slot 1 back to tick 26!
        let restored_tick = rolled_back.restore_checkpoint(1).unwrap();
        assert_eq!(restored_tick, 26);
        assert_eq!(rolled_back.tick().unwrap(), 26);

        // Exact ColliderHandle (index, generation) AND full state_hash must match immediately!
        let restored_handle = rolled_back
            .backend_2d()
            .unwrap()
            .collider_handle_of(rb_churn2)
            .unwrap();
        assert_eq!(
            restored_handle.into_raw_parts(),
            pre_checkpoint_handle.into_raw_parts(),
            "restore_checkpoint must preserve exact ColliderHandle (index, generation)"
        );
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        // Advance both worlds 60 more ticks and verify zero post-rollback divergence!
        continuous.step_n(60).unwrap();
        rolled_back.step_n(60).unwrap();
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());
    }

    #[test]
    fn checkpoint_rollback_across_spawn_despawn_and_joints_preserves_generations_and_state_hash_3d()
    {
        let build_sim_3d = || {
            let mut static_b = StaticColliderSet3D::builder();
            static_b.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(25.0, 0.5, 25.0));
            let static_set = static_b.build_arc().unwrap();

            let mut sim = SimWorld::with_seed(
                99,
                SimClock::HZ_60,
                WorldProfileConfig::full_3d(),
                FixedMainSchedule::empty(),
                StaticColliders::from(static_set),
                3,
            )
            .unwrap();

            let b1 = sim.world_mut().spawn();
            let b2 = sim.world_mut().spawn();
            let temp = sim.world_mut().spawn();
            let anchor = sim.world_mut().spawn();
            let pendulum = sim.world_mut().spawn();

            for (e, pos) in [
                (b1, Vec3::new(0.0, 0.55, 0.0)),
                (b2, Vec3::new(0.05, 1.65, -0.05)),
                (temp, Vec3::new(4.0, 2.0, 1.0)),
            ] {
                sim.world_mut()
                    .insert(e, Transform3D::from_translation(pos))
                    .unwrap();
                sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
                sim.world_mut()
                    .insert(e, Collider::cuboid(0.5, 0.5, 0.5))
                    .unwrap();
            }

            sim.world_mut()
                .insert(
                    anchor,
                    Transform3D::from_translation(Vec3::new(-3.0, 4.0, 0.0)),
                )
                .unwrap();
            sim.world_mut().insert(anchor, RigidBody::fixed()).unwrap();

            sim.world_mut()
                .insert(
                    pendulum,
                    Transform3D::from_translation(Vec3::new(-1.5, 4.0, 0.5)),
                )
                .unwrap();
            sim.world_mut()
                .insert(pendulum, RigidBody::dynamic())
                .unwrap();
            sim.world_mut()
                .insert(pendulum, Collider::ball(0.4))
                .unwrap();

            sim.step().unwrap();
            let joint = SphericalJointBuilder3D::new()
                .local_anchor1(rapier3d::na::Point3::new(0.0, 0.0, 0.0))
                .local_anchor2(rapier3d::na::Point3::new(-1.5, 0.0, -0.5));
            assert!(
                sim.add_impulse_joint_3d(anchor, pendulum, joint, true)
                    .is_some()
            );

            // Despawn `temp` and spawn `recycled` so 3D Arena generation > 0 before checkpoint.
            sim.world_mut().despawn(temp).unwrap();
            let recycled = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    recycled,
                    Transform3D::from_translation(Vec3::new(2.0, 3.0, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(
                    recycled,
                    RigidBody::dynamic().with_linear_velocity(Vec3::new(-2.5, 0.0, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(recycled, Collider::capsule_y(0.3, 0.25))
                .unwrap();

            (sim, recycled)
        };

        let (mut continuous, c_recycled) = build_sim_3d();
        let (mut rolled_back, r_recycled) = build_sim_3d();
        assert_eq!(c_recycled, r_recycled);

        continuous.step_n(20).unwrap();
        rolled_back.step_n(20).unwrap();
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        let expected_col_handle = rolled_back
            .backend_3d()
            .unwrap()
            .collider_handle_of(r_recycled)
            .unwrap();
        assert!(expected_col_handle.into_raw_parts().1 > 0);

        rolled_back.capture_checkpoint(0).unwrap();

        // Speculative divergence with despawn + spawns + 25 steps.
        rolled_back.world_mut().despawn(r_recycled).unwrap();
        for i in 0..4 {
            let e = rolled_back.world_mut().spawn();
            rolled_back
                .world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(0.0, 4.0 + i as f32, 0.0)),
                )
                .unwrap();
            rolled_back
                .world_mut()
                .insert(e, RigidBody::dynamic())
                .unwrap();
            rolled_back
                .world_mut()
                .insert(e, Collider::ball(0.35))
                .unwrap();
        }
        rolled_back.step_n(25).unwrap();
        assert_ne!(continuous.state_hash(), rolled_back.state_hash());

        // Restore and re-simulate 50 ticks!
        rolled_back.restore_checkpoint(0).unwrap();
        let actual_col_handle = rolled_back
            .backend_3d()
            .unwrap()
            .collider_handle_of(r_recycled)
            .unwrap();
        assert_eq!(
            actual_col_handle.into_raw_parts(),
            expected_col_handle.into_raw_parts()
        );
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        continuous.step_n(50).unwrap();
        rolled_back.step_n(50).unwrap();
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());
    }

    #[test]
    fn nine_phase_order_hierarchy_propagation_snapshot_errors_and_parallel_shared_static_sets() {
        let log: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
        let mut sched_b = FixedMainScheduleBuilder::new();
        for phase in SimPhase::ALL {
            let l = Arc::clone(&log);
            let name = phase.as_str();
            sched_b.add_system(
                phase,
                FnSystem::new(name, move |_w| {
                    l.lock().unwrap().push(name);
                    Ok(())
                }),
            );
        }
        let schedule = sched_b.build().unwrap();

        let mut static_b = StaticColliderSet2D::builder();
        static_b.add_one_way_cuboid(Vec2::new(0.0, 0.0), Vec2::new(5.0, 0.5));
        let shared_static = static_b.build_arc().unwrap();

        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::pure_2d(PhysicsPlane::XY),
            schedule,
            StaticColliders::from(Arc::clone(&shared_static)),
            2,
        )
        .unwrap();

        // Snapshot error checks: out-of-bounds and empty slot.
        assert_eq!(
            sim.capture_checkpoint(2).unwrap_err(),
            SimError::SnapshotPoolOutOfBounds {
                slot: 2,
                capacity: 2,
            }
        );
        assert_eq!(
            sim.restore_checkpoint(0).unwrap_err(),
            SimError::SnapshotSlotEmpty { slot: 0 }
        );

        // Parent + non-dynamic child hierarchy propagation in Phase 8.
        let root = sim.world_mut().spawn();
        let child = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                root,
                Transform3D::from_translation(Vec3::new(3.0, 4.0, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(
                child,
                Transform3D::from_translation(Vec3::new(1.0, 2.0, 0.0)),
            )
            .unwrap();
        sim.world_mut().insert(child, Parent::new(root)).unwrap();

        let tick_after = sim.step().unwrap();
        assert_eq!(tick_after, 1);
        assert_eq!(sim.tick().unwrap(), 1);
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "InputIngest",
                "ScriptPrePhysics",
                "AnimationTick",
                "NavigationStep",
                "PhysicsStep",
                "ScriptPostPhysics",
                "UiLayoutResolve",
                "TransformPropagate",
                "SnapshotAndEmit",
            ]
        );
        let child_global = sim
            .world()
            .get::<GlobalTransform3D>(child)
            .unwrap()
            .unwrap();
        assert_eq!(child_global.translation(), Vec3::new(4.0, 6.0, 0.0));

        // 16 parallel SimWorlds sharing `Arc<StaticColliderSet2D>` on rayon produce 16 identical hashes!
        let hashes: Vec<StateHash> = (0..16)
            .into_par_iter()
            .map(|_| {
                let mut w = SimWorld::with_seed(
                    777,
                    SimClock::HZ_60,
                    WorldProfileConfig::pure_2d(PhysicsPlane::XY),
                    FixedMainSchedule::empty(),
                    StaticColliders::from(Arc::clone(&shared_static)),
                    1,
                )
                .unwrap();
                let ball = w.world_mut().spawn();
                w.world_mut()
                    .insert(
                        ball,
                        Transform3D::from_translation(Vec3::new(0.0, 3.0, 0.0)),
                    )
                    .unwrap();
                w.world_mut().insert(ball, RigidBody::dynamic()).unwrap();
                w.world_mut().insert(ball, Collider::ball(0.5)).unwrap();
                w.step_n(40).unwrap();
                w.state_hash()
            })
            .collect();
        for h in &hashes[1..] {
            assert_eq!(*h, hashes[0]);
        }
    }

    #[test]
    fn post_physics_mutations_delta_capture_and_unsealed_builder_survive_rollback_bit_exact() {
        use tethys_ecs::WorldDelta;

        let make_world = || {
            let mut sched_b = FixedMainScheduleBuilder::new();
            // Phase 6 (ScriptPostPhysics): at tick 9 (before clock advances to 10), launch entity upward!
            sched_b.add_system(
                SimPhase::ScriptPostPhysics,
                FnSystem::new("bounce_at_9", |world| {
                    let tick = world.resource::<SimClock>()?.tick();
                    if tick == 9 {
                        if let Some(hero) = world.entity_by_name("hero") {
                            if let Some(rb) = world.get_mut::<RigidBody>(hero)? {
                                rb.set_linear_velocity(Vec3::new(3.5, 9.0, 0.0));
                            }
                        }
                    }
                    Ok(())
                }),
            );
            // Phase 9 (SnapshotAndEmit): capture incremental WorldDelta every tick (clearing ECS dirty bits!).
            let mut delta_buf = WorldDelta::with_capacity(8192);
            sched_b.add_system(
                SimPhase::SnapshotAndEmit,
                FnSystem::new("capture_delta_each_tick", move |world| {
                    let tick = world.resource::<SimClock>()?.tick();
                    let _ = world.capture_delta_into(tick, &mut delta_buf)?;
                    Ok(())
                }),
            );

            let mut floor_b = StaticColliderSet2D::builder();
            floor_b.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(20.0, 0.5));

            let mut sim = SimWorld::builder()
                .seed(12345)
                .clock(SimClock::HZ_60)
                .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
                .schedule(sched_b.build().unwrap())
                .static_colliders(floor_b.build_arc().unwrap())
                .checkpoint_slots(2)
                .build_unsealed()
                .unwrap();

            assert!(!sim.is_sealed());
            sim.world_mut()
                .stage_gameplay_component("ScoreTag", 8, 4)
                .unwrap();

            let hero = sim.world_mut().spawn_named("hero").unwrap();
            // insert auto-seals
            sim.world_mut()
                .insert(
                    hero,
                    Transform3D::from_translation(Vec3::new(0.0, 1.0, 0.0)),
                )
                .unwrap();
            assert!(sim.is_sealed());
            sim.world_mut().insert(hero, RigidBody::dynamic()).unwrap();
            sim.world_mut().insert(hero, Collider::ball(0.4)).unwrap();
            let gp_id = sim
                .world()
                .component_registry()
                .id_by_name("ScoreTag")
                .unwrap();
            sim.world_mut()
                .insert_raw(hero, gp_id, &42u64.to_le_bytes())
                .unwrap();
            sim
        };

        let mut continuous = make_world();
        let mut rollback = make_world();

        // Advance 10 ticks: tick 9 Phase 6 set velocity to (3.5, 9.0) and Phase 9 cleared all ECS dirty bits!
        assert_eq!(continuous.step_n(10).unwrap(), 10);
        assert_eq!(rollback.step_n(10).unwrap(), 10);

        // Capture checkpoint at tick 10 (after Phase 6 mutated velocity and Phase 9 cleared dirty bits),
        // then verify warmed keyframe capacity stays constant on recapture!
        rollback.capture_checkpoint(0).unwrap();
        let cap_first = rollback.ecs_keyframes[0].as_ref().unwrap().capacity();
        rollback.capture_checkpoint(0).unwrap();
        let cap_second = rollback.ecs_keyframes[0].as_ref().unwrap().capacity();
        assert_eq!(cap_first, cap_second, "warmed keyframe must not reallocate");

        // Diverge rollback world, then restore back to tick 10 and step 20 more ticks!
        rollback.step_n(15).unwrap();
        rollback.restore_checkpoint(0).unwrap();

        continuous.step_n(20).unwrap();
        rollback.step_n(20).unwrap();
        assert_eq!(continuous.state_hash(), rollback.state_hash());
    }

    #[test]
    fn commit_kinematic_target_moves_character_and_wakes_contacting_sleeper() {
        let mut floor_b = StaticColliderSet3D::builder();
        floor_b.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 20.0));

        let mut sim = SimWorld::new(
            SimClock::HZ_60,
            WorldProfileConfig::full_3d(),
            FixedMainSchedule::empty(),
            StaticColliders::from(floor_b.build_arc().unwrap()),
            1,
        )
        .unwrap();

        let kin = sim.world_mut().spawn();
        sim.world_mut()
            .insert(kin, Transform3D::from_translation(Vec3::new(0.0, 0.5, 0.0)))
            .unwrap();
        sim.world_mut()
            .insert(kin, RigidBody::kinematic_position())
            .unwrap();
        sim.world_mut().insert(kin, Collider::ball(0.5)).unwrap();

        let sleeper = sim.world_mut().spawn();
        sim.world_mut()
            .insert(
                sleeper,
                Transform3D::from_translation(Vec3::new(1.2, 0.5, 0.0)),
            )
            .unwrap();
        sim.world_mut()
            .insert(
                sleeper,
                RigidBody::dynamic().with_flags(RigidBodyFlags::START_ASLEEP),
            )
            .unwrap();
        sim.world_mut()
            .insert(sleeper, Collider::ball(0.5))
            .unwrap();

        sim.step().unwrap();
        let sleeper_h = sim.backend_3d().unwrap().body_handle_of(sleeper).unwrap();
        assert!(
            sim.backend_3d()
                .unwrap()
                .rigid_bodies()
                .get(sleeper_h)
                .unwrap()
                .is_sleeping()
        );

        // Step 1: move kinematic body into contact with the sleeping ball.
        assert!(
            sim.backend_3d_mut()
                .unwrap()
                .commit_kinematic_target(kin, Vec3::new(0.35, 0.5, 0.0))
        );
        sim.step().unwrap();
        assert_eq!(
            sim.world()
                .get::<Transform3D>(kin)
                .unwrap()
                .unwrap()
                .position(),
            Vec3::new(0.35, 0.5, 0.0)
        );

        // Step 2: continue pushing through contact so Rapier's island manager wakes and displaces sleeper.
        assert!(
            sim.backend_3d_mut()
                .unwrap()
                .commit_kinematic_target(kin, Vec3::new(0.7, 0.5, 0.0))
        );
        sim.step().unwrap();
        assert_eq!(
            sim.world()
                .get::<Transform3D>(kin)
                .unwrap()
                .unwrap()
                .position(),
            Vec3::new(0.7, 0.5, 0.0)
        );
        assert!(
            !sim.backend_3d()
                .unwrap()
                .rigid_bodies()
                .get(sleeper_h)
                .unwrap()
                .is_sleeping(),
            "moving kinematic body must wake contacting sleeping dynamic body"
        );
        assert!(
            sim.world()
                .get::<Transform3D>(sleeper)
                .unwrap()
                .unwrap()
                .pos[0]
                > 1.2,
            "woken dynamic body must be displaced by kinematic push"
        );
    }

    fn make_test_ui_document(modal_visible: bool) -> UiDocument {
        use crate::ui::{UiDimension, UiLengthPercentAuto, UiNodeSpec, UiPosition};

        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Percent(1.0);
        root.style.height = UiDimension::Percent(1.0);

        let mut hud_btn = UiNodeSpec::new("hud_btn");
        hud_btn.z_index = Some(10);
        hud_btn.interactive = true;
        hud_btn.focusable = true;
        hud_btn.style.position = UiPosition::Absolute;
        hud_btn.style.inset.left = UiLengthPercentAuto::Px(20.0);
        hud_btn.style.inset.top = UiLengthPercentAuto::Px(20.0);
        hud_btn.style.width = UiDimension::Px(120.0);
        hud_btn.style.height = UiDimension::Px(40.0);

        let mut resume_btn = UiNodeSpec::new("resume_btn");
        resume_btn.interactive = true;
        resume_btn.focusable = true;
        resume_btn.style.width = UiDimension::Px(160.0);
        resume_btn.style.height = UiDimension::Px(44.0);

        let mut pause_modal = UiNodeSpec::new("PauseModal");
        pause_modal.z_index = Some(100);
        pause_modal.visible = modal_visible;
        pause_modal.interactive = true;
        pause_modal.modal = true;
        pause_modal.style.position = UiPosition::Absolute;
        pause_modal.style.inset.left = UiLengthPercentAuto::Px(200.0);
        pause_modal.style.inset.top = UiLengthPercentAuto::Px(120.0);
        pause_modal.style.width = UiDimension::Px(400.0);
        pause_modal.style.height = UiDimension::Px(300.0);
        pause_modal.children.push(resume_btn);

        root.children.push(hud_btn);
        root.children.push(pause_modal);
        UiDocument::new(root)
    }

    #[test]
    fn ui_eager_tick_zero_baseline_layout_state_hash_and_checkpoint_parity() {
        let doc = make_test_ui_document(false);
        let json = serde_json::to_string(&doc).unwrap();

        let mut sim_a = SimWorld::builder()
            .seed(7)
            .ui_viewport(800.0, 600.0)
            .ui_document(doc.clone())
            .checkpoint_slots(2)
            .build()
            .unwrap();

        let mut sim_b = SimWorld::builder()
            .seed(7)
            .ui_viewport(800.0, 600.0)
            .checkpoint_slots(2)
            .build()
            .unwrap();
        sim_b.load_ui_json(&json).unwrap();

        let sim_c = SimWorld::builder()
            .seed(7)
            .ui_viewport(800.0, 600.0)
            .ui_json(&json)
            .checkpoint_slots(2)
            .build()
            .unwrap();
        assert_eq!(sim_a.state_hash(), sim_c.state_hash());

        // Eager Tick-0 baseline resolution occurred before first step().
        assert_eq!(sim_a.tick().unwrap(), 0);
        assert_eq!(sim_a.ui_tree().layout_resolve_count(), 1);
        assert!(!sim_a.ui_tree().is_dirty());
        assert_eq!(sim_b.ui_tree().layout_resolve_count(), 1);
        assert!(!sim_b.ui_tree().is_dirty());

        let hud_rect = sim_a.ui_rect("hud_btn").unwrap();
        assert_eq!(hud_rect, UiRect::new(20.0, 20.0, 120.0, 40.0, 10));
        assert_eq!(sim_b.ui_rect("hud_btn").unwrap(), hud_rect);
        assert!(sim_a.ui_rect("PauseModal").unwrap().is_empty());
        assert_eq!(sim_a.state_hash(), sim_b.state_hash());

        // Capture Tick-0 checkpoint before stepping, mutate viewport (dirty only), step, then restore.
        let tick0_hash = sim_a.state_hash();
        assert_eq!(sim_a.capture_checkpoint(0).unwrap(), 0);

        sim_a.set_ui_viewport(1024.0, 768.0).unwrap();
        assert!(sim_a.ui_tree().is_dirty());
        assert_eq!(sim_a.ui_tree().layout_resolve_count(), 1);
        sim_a.step().unwrap();
        assert!(!sim_a.ui_tree().is_dirty());
        assert_eq!(sim_a.ui_tree().layout_resolve_count(), 2);
        assert_ne!(sim_a.state_hash(), tick0_hash);

        assert_eq!(sim_a.restore_checkpoint(0).unwrap(), 0);
        assert_eq!(sim_a.ui_tree().viewport(), [800.0, 600.0]);
        assert_eq!(sim_a.ui_tree().layout_resolve_count(), 1);
        assert_eq!(sim_a.ui_rect("hud_btn").unwrap(), hud_rect);
        assert_eq!(sim_a.state_hash(), tick0_hash);
    }

    #[test]
    fn ui_phase1_routing_emits_traces_and_pod_events_while_blocking_gameplay() {
        use crate::components::{
            UI_TRACE_NODE_NONE, UI_TRACE_OUTCOME_CONSUMED, UI_TRACE_OUTCOME_PASS_THROUGH,
        };
        use crate::ui::{InputTraceOutcome, KeyCode, PointerButton, UiInputKind, hash_ui_node_id};

        let mut action_map = InputActionMap::default();
        action_map.bind_key(KeyCode::Space, "jump");

        let mut sim = SimWorld::builder()
            .ui_viewport(800.0, 600.0)
            .ui_document(make_test_ui_document(false))
            .input_action_map(action_map)
            .build()
            .unwrap();

        // Stage pointer click on hud_btn (consumed) + Space press (pass-through to gameplay).
        let frame = TickInputFrame::new(0)
            .pointer_down(PointerButton::Primary, [50.0, 35.0])
            .key_down(KeyCode::Space);
        sim.stage_input_frame(frame);

        assert_eq!(sim.step().unwrap(), 1);

        // 1. Rich InputTrace inspection.
        let traces = sim.ui_traces();
        assert_eq!(traces.len(), 2);
        assert_eq!(
            traces[0].outcome,
            InputTraceOutcome::ConsumedBy {
                node_id: "hud_btn".to_owned(),
                z_index: 10,
            }
        );
        assert_eq!(traces[1].outcome, InputTraceOutcome::PassThrough);

        // 2. Compact 32-byte POD UiInputTraceEvent emitted into ECS event store.
        let pod_events: Vec<UiInputTraceEvent> = sim
            .world()
            .events::<UiInputTraceEvent>()
            .unwrap()
            .iter_current()
            .copied()
            .collect();
        assert_eq!(pod_events.len(), 2);
        assert_eq!(pod_events[0], UiInputTraceEvent::from_trace(&traces[0]));
        assert_eq!(pod_events[0].outcome, UI_TRACE_OUTCOME_CONSUMED);
        assert_eq!(pod_events[0].node_id_hash, hash_ui_node_id("hud_btn"));
        assert_eq!(
            pod_events[0].node_index,
            sim.ui_tree().index_of("hud_btn").unwrap().0
        );
        assert_eq!(pod_events[0].z_index, 10);
        assert_eq!(pod_events[0].input_kind, UiInputKind::PointerButton.as_u8());
        assert_eq!(pod_events[0]._pad, [0; 6]);

        assert_eq!(pod_events[1], UiInputTraceEvent::from_trace(&traces[1]));
        assert_eq!(pod_events[1].outcome, UI_TRACE_OUTCOME_PASS_THROUGH);
        assert_eq!(pod_events[1].node_id_hash, 0);
        assert_eq!(pod_events[1].node_index, UI_TRACE_NODE_NONE);
        assert_eq!(pod_events[1].z_index, 0);
        assert_eq!(pod_events[1].input_kind, UiInputKind::Key.as_u8());
        assert_eq!(pod_events[1]._pad, [0; 6]);

        // 3. Gameplay input frame received ONLY the non-consumed "jump" action.
        assert_eq!(sim.gameplay_inputs().events.len(), 1);
        assert_eq!(sim.gameplay_inputs().events[0].action, "jump");
        assert!(sim.ui_router().is_action_held("jump"));

        // 4. Subsequent idle tick clears traces/events and rotates POD events to previous buffer.
        assert_eq!(sim.step().unwrap(), 2);
        assert!(sim.ui_traces().is_empty());
        assert!(sim.gameplay_inputs().events.is_empty());
        assert_eq!(
            sim.world()
                .events::<UiInputTraceEvent>()
                .unwrap()
                .iter_current()
                .count(),
            0
        );
        assert_eq!(
            sim.world()
                .events::<UiInputTraceEvent>()
                .unwrap()
                .iter_previous()
                .count(),
            2
        );
    }

    #[test]
    fn ui_phase7_mid_tick_mutation_resolves_and_reconciles_before_state_hash() {
        use crate::ui::KeyCode;

        let mut action_map = InputActionMap::default();
        action_map.bind_key(KeyCode::KeyD, "move_right");

        // Start with PauseModal visible: eager Tick-0 resolve + reconcile focuses `resume_btn`.
        let mut sim = SimWorld::builder()
            .ui_viewport(800.0, 600.0)
            .ui_document(make_test_ui_document(true))
            .input_action_map(action_map)
            .build()
            .unwrap();

        assert_eq!(sim.ui_tree().layout_resolve_count(), 1);
        assert_eq!(
            sim.ui_router().focused_node_id(sim.ui_tree()),
            Some("resume_btn")
        );

        // Tick 0: hide PauseModal during Phase 6 (`ScriptPostPhysics`); verify Phase 7 resolves
        // Taffy and clears `focused_node` BEFORE Phase 8 (`TransformPropagate`) and `state_hash()`.
        let mut saw_reconciled_in_phase8 = false;
        sim.step_with_phase_hook(|phase, _world, ui_tree, ui_router| {
            if phase == SimPhase::ScriptPostPhysics {
                ui_tree.set_visible("PauseModal", false)?;
                assert!(ui_tree.is_dirty());
            } else if phase == SimPhase::TransformPropagate {
                assert!(!ui_tree.is_dirty());
                assert_eq!(ui_tree.layout_resolve_count(), 2);
                assert!(ui_tree.rect_by_id("PauseModal").unwrap().is_empty());
                assert_eq!(ui_router.focused_node(), None);
                saw_reconciled_in_phase8 = true;
            }
            Ok(())
        })
        .unwrap();
        assert!(saw_reconciled_in_phase8);
        assert_eq!(sim.ui_router().focused_node(), None);

        // Tick 1: press `KeyD` ("move_right") in Phase 1 (PassThrough), then re-open `PauseModal`
        // mid-tick during Phase 7 (`UiLayoutResolve`). Verify Phase 7 resolves layout, focuses
        // `resume_btn`, and disarms held `KeyD` BEFORE Phase 9 (`SnapshotAndEmit`)!
        sim.stage_input_frame(TickInputFrame::new(1).key_down(KeyCode::KeyD));
        let mut saw_disarm_in_phase9 = false;
        sim.step_with_phase_hook(|phase, _world, ui_tree, ui_router| {
            if phase == SimPhase::UiLayoutResolve {
                assert!(ui_router.is_action_held("move_right"));
                ui_tree.set_visible("PauseModal", true)?;
            } else if phase == SimPhase::SnapshotAndEmit {
                assert!(!ui_tree.is_dirty());
                assert_eq!(ui_tree.layout_resolve_count(), 3);
                assert_eq!(ui_router.focused_node_id(ui_tree), Some("resume_btn"));
                assert!(ui_router.held_keys().is_empty());
                assert!(ui_router.last_gameplay_inputs().capture_interrupted);
                assert_eq!(
                    ui_router.last_gameplay_inputs().released_keys,
                    vec![KeyCode::KeyD]
                );
                saw_disarm_in_phase9 = true;
            }
            Ok(())
        })
        .unwrap();
        assert!(saw_disarm_in_phase9);

        // Tick 2: pending disarm surfaces cleanly across the tick boundary to Phase 2 gameplay.
        sim.step().unwrap();
        assert!(sim.gameplay_inputs().capture_interrupted);
        assert_eq!(sim.gameplay_inputs().released_keys, vec![KeyCode::KeyD]);
        assert_eq!(sim.ui_tree().layout_resolve_count(), 3);
    }

    #[test]
    fn ui_rollback_checkpoint_restores_tree_router_resolve_count_and_state_hash_bit_exact() {
        use crate::ui::{KeyCode, PointerButton};

        let make_sim = || {
            let mut action_map = InputActionMap::default();
            action_map.bind_key(KeyCode::Space, "jump");
            SimWorld::builder()
                .seed(4242)
                .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
                .ui_viewport(800.0, 600.0)
                .ui_document(make_test_ui_document(false))
                .input_action_map(action_map)
                .checkpoint_slots(4)
                .build()
                .unwrap()
        };

        let mut continuous = make_sim();
        let mut rolled_back = make_sim();
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        // Advance both 2 ticks with identical UI + gameplay inputs.
        for tick in 0..2u64 {
            let frame = if tick == 0 {
                TickInputFrame::new(tick)
                    .pointer_down(PointerButton::Primary, [40.0, 30.0])
                    .key_down(KeyCode::Space)
            } else {
                TickInputFrame::new(tick).pointer_up(PointerButton::Primary, [40.0, 30.0])
            };
            continuous.stage_input_frame(frame.clone());
            rolled_back.stage_input_frame(frame);
            continuous.step().unwrap();
            rolled_back.step().unwrap();
        }
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());
        let expected_focus = continuous.ui_router().focused_node();
        let expected_resolves = continuous.ui_tree().layout_resolve_count();

        // Capture checkpoint at tick 2 (twice to verify in-place slot reuse).
        assert_eq!(rolled_back.capture_checkpoint(1).unwrap(), 2);
        assert_eq!(rolled_back.capture_checkpoint(1).unwrap(), 2);

        // Speculatively diverge rolled_back: mutate UI, action map, viewport, and step 5 ticks.
        rolled_back
            .ui_tree_mut()
            .set_visible("PauseModal", true)
            .unwrap();
        rolled_back.set_ui_viewport(1280.0, 720.0).unwrap();
        rolled_back
            .input_action_map_mut()
            .bind_key(KeyCode::KeyQ, "speculative_action");
        rolled_back.stage_input_frame(TickInputFrame::new(2).key_down(KeyCode::Enter));
        rolled_back.step_n(5).unwrap();
        assert_ne!(continuous.state_hash(), rolled_back.state_hash());
        assert_ne!(
            rolled_back.ui_tree().layout_resolve_count(),
            expected_resolves
        );

        // Restore slot 1 back to tick 2!
        assert_eq!(rolled_back.restore_checkpoint(1).unwrap(), 2);
        assert_eq!(rolled_back.tick().unwrap(), 2);
        assert_eq!(
            rolled_back.ui_tree().layout_resolve_count(),
            expected_resolves
        );
        assert_eq!(rolled_back.ui_router().focused_node(), expected_focus);
        assert_eq!(
            rolled_back.ui_rect("hud_btn"),
            continuous.ui_rect("hud_btn")
        );
        assert_eq!(
            rolled_back.input_action_map().key_action(KeyCode::KeyQ),
            None
        );
        assert_eq!(continuous.state_hash(), rolled_back.state_hash());

        // Continue both worlds for 10 more ticks with identical UI + input mutations.
        for offset in 0..10u64 {
            let tick = 2 + offset;
            if offset == 3 {
                continuous
                    .ui_tree_mut()
                    .set_visible("PauseModal", true)
                    .unwrap();
                rolled_back
                    .ui_tree_mut()
                    .set_visible("PauseModal", true)
                    .unwrap();
            }
            if offset == 4 {
                let f = TickInputFrame::new(tick).key_down(KeyCode::Enter);
                continuous.stage_input_frame(f.clone());
                rolled_back.stage_input_frame(f);
            }
            continuous.step().unwrap();
            rolled_back.step().unwrap();
            assert_eq!(continuous.state_hash(), rolled_back.state_hash());
        }
    }

    #[test]
    fn non_ui_fast_path_skips_taffy_and_emits_no_ui_trace_events() {
        let mut sim = SimWorld::builder()
            .seed(9)
            .profile(WorldProfileConfig::full_3d())
            .build()
            .unwrap();

        assert!(sim.ui_tree().is_empty());
        assert_eq!(sim.ui_tree().layout_resolve_count(), 0);
        sim.step_n(30).unwrap();

        assert!(sim.ui_tree().is_empty());
        assert_eq!(sim.ui_tree().layout_resolve_count(), 0);
        assert!(sim.ui_traces().is_empty());
        assert!(sim.ui_events().is_empty());
        assert!(sim.gameplay_inputs().is_empty());
        assert_eq!(
            sim.world()
                .events::<UiInputTraceEvent>()
                .unwrap()
                .iter_current()
                .count(),
            0
        );
        assert_eq!(
            sim.world()
                .events::<UiInputTraceEvent>()
                .unwrap()
                .iter_previous()
                .count(),
            0
        );
    }

    #[derive(Debug)]
    struct CustomHostTextMetrics {
        scale_x: f32,
        scale_y: f32,
        tag: &'static str,
    }

    impl TextMetricsProvider for CustomHostTextMetrics {
        fn measure(
            &self,
            text: &crate::ui::UiTextSpec,
            _available_width: Option<f32>,
            known_width: Option<f32>,
            known_height: Option<f32>,
        ) -> [f32; 2] {
            let char_count = text.content.chars().count() as f32;
            let w = known_width.unwrap_or(char_count * text.font_size * self.scale_x);
            let h = known_height.unwrap_or(text.font_size * self.scale_y);
            [w.max(0.0), h.max(0.0)]
        }

        fn metrics_hash(&self, hasher: &mut StateHasher) {
            hasher.update_str(self.tag);
            hasher.update_f32_canonical(self.scale_x);
            hasher.update_f32_canonical(self.scale_y);
        }
    }

    fn make_text_ui_document() -> UiDocument {
        use crate::ui::{UiDimension, UiLengthPercentAuto, UiNodeSpec, UiPosition, UiTextSpec};

        let mut root = UiNodeSpec::new("root");
        root.style.width = UiDimension::Percent(1.0);
        root.style.height = UiDimension::Percent(1.0);

        let mut label = UiNodeSpec::new("status_label");
        label.text = Some(UiTextSpec::new("Wave 01 - Ready"));

        let mut hud_btn = UiNodeSpec::new("hud_btn");
        hud_btn.z_index = Some(10);
        hud_btn.interactive = true;
        hud_btn.focusable = true;
        hud_btn.style.position = UiPosition::Absolute;
        hud_btn.style.inset.left = UiLengthPercentAuto::Px(20.0);
        hud_btn.style.inset.top = UiLengthPercentAuto::Px(20.0);
        hud_btn.style.width = UiDimension::Px(120.0);
        hud_btn.style.height = UiDimension::Px(40.0);

        let mut modal = UiNodeSpec::new("PauseModal");
        modal.z_index = Some(100);
        modal.visible = false;
        modal.interactive = true;
        modal.modal = true;
        modal.style.position = UiPosition::Absolute;
        modal.style.inset.left = UiLengthPercentAuto::Px(180.0);
        modal.style.inset.top = UiLengthPercentAuto::Px(100.0);
        modal.style.width = UiDimension::Px(320.0);
        modal.style.height = UiDimension::Px(200.0);

        root.children.push(label);
        root.children.push(hud_btn);
        root.children.push(modal);
        UiDocument::new(root)
    }

    #[test]
    fn wire_resync_round_trip_2d_matches_hashes_and_120_ticks_bit_identical() {
        use crate::nav::{NavGrid2D, NavGrid2DConfig};
        use crate::ui::{InputButtonState, KeyCode};

        let mut static_b = StaticColliderSet2D::builder();
        static_b
            .add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(25.0, 1.0))
            .add_cuboid(Vec2::new(-8.0, 3.0), Vec2::new(0.5, 4.0))
            .add_cuboid(Vec2::new(8.0, 3.0), Vec2::new(0.5, 4.0));
        let static_set = static_b.build_arc().unwrap();

        let nav_grid = Arc::new(
            NavGrid2D::from_static_colliders(
                &static_set,
                NavGrid2DConfig {
                    plane: PhysicsPlane::XY,
                    bounds_min: Some([-6.0, 0.0]),
                    bounds_max: Some([6.0, 8.0]),
                    cell_size: 1.0,
                    agent_radius: 0.3,
                    ..NavGrid2DConfig::default()
                },
            )
            .unwrap(),
        );

        let build_2d_peer = || {
            let mut action_map = InputActionMap::default();
            action_map.bind_key(KeyCode::Space, "jump");

            let mut sim = SimWorld::builder()
                .seed(0x0A11_CE2D)
                .clock(SimClock::HZ_60)
                .profile(WorldProfileConfig::side_25d())
                .static_colliders(Arc::clone(&static_set))
                .nav_world(Arc::clone(&nav_grid))
                .ui_viewport(800.0, 600.0)
                .ui_document(make_text_ui_document())
                .input_action_map(action_map)
                .checkpoint_slots(4)
                .build()
                .unwrap();

            let box_a = sim.world_mut().spawn();
            let churn = sim.world_mut().spawn();
            let anchor = sim.world_mut().spawn();
            let bob = sim.world_mut().spawn();
            let nav_ent = sim.world_mut().spawn();

            for (e, pos) in [
                (box_a, Vec3::new(0.0, 0.8, 1.0)),
                (churn, Vec3::new(3.0, 2.0, 0.0)),
            ] {
                sim.world_mut()
                    .insert(e, Transform3D::from_translation(pos))
                    .unwrap();
                sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
                sim.world_mut()
                    .insert(e, Collider::cuboid_2d(0.5, 0.5))
                    .unwrap();
            }

            sim.world_mut()
                .insert(
                    anchor,
                    Transform3D::from_translation(Vec3::new(-3.0, 5.0, 0.0)),
                )
                .unwrap();
            sim.world_mut().insert(anchor, RigidBody::fixed()).unwrap();

            sim.world_mut()
                .insert(
                    bob,
                    Transform3D::from_translation(Vec3::new(-1.5, 5.0, 0.0)),
                )
                .unwrap();
            sim.world_mut().insert(bob, RigidBody::dynamic()).unwrap();
            sim.world_mut().insert(bob, Collider::ball(0.4)).unwrap();

            sim.world_mut()
                .insert(
                    nav_ent,
                    Transform3D::from_translation(Vec3::new(-4.0, 2.0, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(
                    nav_ent,
                    NavAgent::default()
                        .with_max_speed(2.5)
                        .with_arrival_radius(0.25)
                        .with_target([4.0, 5.0, 0.0]),
                )
                .unwrap();

            sim.step().unwrap();
            let joint = RevoluteJointBuilder2D::new()
                .local_anchor1(rapier2d::na::Point2::new(0.0, 0.0))
                .local_anchor2(rapier2d::na::Point2::new(-1.5, 0.0));
            assert!(sim.add_impulse_joint_2d(anchor, bob, joint, true).is_some());

            // Advance Rapier arena generation before resync capture.
            sim.world_mut().despawn(churn).unwrap();
            let recycled = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    recycled,
                    Transform3D::from_translation(Vec3::new(2.0, 3.5, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(
                    recycled,
                    RigidBody::dynamic().with_linear_velocity(Vec3::new(-2.0, 0.0, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(recycled, Collider::ball(0.4))
                .unwrap();

            (sim, recycled)
        };

        let (mut authority, auth_recycled) = build_2d_peer();
        let (mut peer, peer_recycled) = build_2d_peer();
        assert_eq!(auth_recycled, peer_recycled);

        // Step authority 25 ticks with active input & script_input state.
        authority.stage_input_frame(TickInputFrame::new(1).key_down(KeyCode::Space).action(
            "throttle",
            0.75,
            InputButtonState::Pressed,
        ));
        authority.step_n(25).unwrap();
        assert!(authority.script_input().is_pressed("jump"));
        assert!(!authority.nav_runtime().is_empty());

        // Heavily diverge peer: despawn entities, spawn extras, mutate UI, step 40 ticks.
        peer.world_mut().despawn(peer_recycled).unwrap();
        for i in 0..6 {
            let extra = peer.world_mut().spawn();
            peer.world_mut()
                .insert(
                    extra,
                    Transform3D::from_translation(Vec3::new(i as f32 * 0.5, 4.0, 0.0)),
                )
                .unwrap();
            peer.world_mut()
                .insert(extra, RigidBody::dynamic())
                .unwrap();
            peer.world_mut().insert(extra, Collider::ball(0.3)).unwrap();
        }
        peer.ui_tree_mut().set_visible("PauseModal", true).unwrap();
        peer.step_n(40).unwrap();
        assert_ne!(authority.net_state_hash(), peer.net_state_hash());
        assert_ne!(authority.state_hash(), peer.state_hash());

        // Capture wire THRS v1 snapshot from authority and restore onto diverged peer!
        let mut wire = Vec::new();
        authority.capture_resync_snapshot_into(&mut wire).unwrap();
        assert_eq!(&wire[0..4], &RESYNC_SNAPSHOT_MAGIC);
        assert_eq!(
            u16::from_le_bytes([wire[4], wire[5]]),
            RESYNC_SNAPSHOT_VERSION
        );

        let restored_tick = peer.restore_resync_snapshot(&wire).unwrap();
        assert_eq!(restored_tick, authority.tick().unwrap());
        assert_eq!(peer.tick().unwrap(), authority.tick().unwrap());
        assert_eq!(authority.net_state_hash(), peer.net_state_hash());
        assert_eq!(authority.state_hash(), peer.state_hash());
        assert_eq!(
            authority
                .backend_2d()
                .unwrap()
                .collider_handle_of(auth_recycled)
                .unwrap()
                .into_raw_parts(),
            peer.backend_2d()
                .unwrap()
                .collider_handle_of(peer_recycled)
                .unwrap()
                .into_raw_parts()
        );

        // Advance both peers 120 ticks and assert bit-identical net_state_hash and state_hash!
        for _ in 0..120 {
            authority.step().unwrap();
            peer.step().unwrap();
            assert_eq!(authority.net_state_hash(), peer.net_state_hash());
            assert_eq!(authority.state_hash(), peer.state_hash());
        }
    }

    #[test]
    fn wire_resync_round_trip_3d_matches_hashes_and_120_ticks_bit_identical() {
        use crate::nav::{NavMesh3D, NavMesh3DConfig};
        use crate::ui::KeyCode;

        let mut static_b = StaticColliderSet3D::builder();
        static_b.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(25.0, 0.5, 25.0));
        let static_set = static_b.build_arc().unwrap();

        let nav_mesh = Arc::new(
            NavMesh3D::from_static_colliders(
                &static_set,
                NavMesh3DConfig {
                    bounds_min: Some([-6.0, -1.0, -6.0]),
                    bounds_max: Some([6.0, 4.0, 6.0]),
                    cell_size: 1.0,
                    agent_radius: 0.35,
                    agent_height: 1.8,
                    max_step_height: 0.4,
                    max_slope_cos: 0.7,
                    ..NavMesh3DConfig::default()
                },
            )
            .unwrap(),
        );

        let build_3d_peer = || {
            let mut action_map = InputActionMap::default();
            action_map.bind_key(KeyCode::KeyW, "forward");

            let mut sim = SimWorld::builder()
                .seed(0x000B_0B3D)
                .clock(SimClock::HZ_60)
                .profile(WorldProfileConfig::full_3d())
                .static_colliders(Arc::clone(&static_set))
                .nav_world(Arc::clone(&nav_mesh))
                .ui_viewport(1024.0, 768.0)
                .ui_document(make_text_ui_document())
                .input_action_map(action_map)
                .checkpoint_slots(4)
                .build()
                .unwrap();

            let b1 = sim.world_mut().spawn();
            let temp = sim.world_mut().spawn();
            let anchor = sim.world_mut().spawn();
            let pendulum = sim.world_mut().spawn();
            let agent = sim.world_mut().spawn();

            for (e, pos) in [
                (b1, Vec3::new(0.0, 0.6, 0.0)),
                (temp, Vec3::new(3.0, 2.0, 1.0)),
            ] {
                sim.world_mut()
                    .insert(e, Transform3D::from_translation(pos))
                    .unwrap();
                sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
                sim.world_mut()
                    .insert(e, Collider::cuboid(0.5, 0.5, 0.5))
                    .unwrap();
            }

            sim.world_mut()
                .insert(
                    anchor,
                    Transform3D::from_translation(Vec3::new(-3.0, 4.0, 0.0)),
                )
                .unwrap();
            sim.world_mut().insert(anchor, RigidBody::fixed()).unwrap();

            sim.world_mut()
                .insert(
                    pendulum,
                    Transform3D::from_translation(Vec3::new(-1.5, 4.0, 0.5)),
                )
                .unwrap();
            sim.world_mut()
                .insert(pendulum, RigidBody::dynamic())
                .unwrap();
            sim.world_mut()
                .insert(pendulum, Collider::ball(0.4))
                .unwrap();

            sim.world_mut()
                .insert(
                    agent,
                    Transform3D::from_translation(Vec3::new(-3.0, 0.0, -3.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(
                    agent,
                    NavAgent::default()
                        .with_max_speed(3.0)
                        .with_arrival_radius(0.3)
                        .with_target([3.0, 0.0, 3.0]),
                )
                .unwrap();

            sim.step().unwrap();
            let joint = SphericalJointBuilder3D::new()
                .local_anchor1(rapier3d::na::Point3::new(0.0, 0.0, 0.0))
                .local_anchor2(rapier3d::na::Point3::new(-1.5, 0.0, -0.5));
            assert!(
                sim.add_impulse_joint_3d(anchor, pendulum, joint, true)
                    .is_some()
            );

            sim.world_mut().despawn(temp).unwrap();
            let recycled = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    recycled,
                    Transform3D::from_translation(Vec3::new(2.0, 3.0, 0.0)),
                )
                .unwrap();
            sim.world_mut()
                .insert(
                    recycled,
                    RigidBody::dynamic().with_linear_velocity(Vec3::new(-2.5, 0.0, 0.5)),
                )
                .unwrap();
            sim.world_mut()
                .insert(recycled, Collider::capsule_y(0.3, 0.25))
                .unwrap();

            (sim, recycled)
        };

        let (mut authority, auth_recycled) = build_3d_peer();
        let (mut peer, peer_recycled) = build_3d_peer();

        authority.stage_input_frame(TickInputFrame::new(1).key_down(KeyCode::KeyW));
        authority.step_n(20).unwrap();

        // Diverge peer heavily.
        peer.world_mut().despawn(peer_recycled).unwrap();
        peer.step_n(35).unwrap();
        assert_ne!(authority.net_state_hash(), peer.net_state_hash());

        let wire = authority.capture_resync_snapshot().unwrap();
        let restored_tick = peer.restore_resync_snapshot(&wire).unwrap();
        assert_eq!(restored_tick, authority.tick().unwrap());
        assert_eq!(authority.net_state_hash(), peer.net_state_hash());
        assert_eq!(authority.state_hash(), peer.state_hash());
        assert_eq!(
            authority
                .backend_3d()
                .unwrap()
                .collider_handle_of(auth_recycled)
                .unwrap()
                .into_raw_parts(),
            peer.backend_3d()
                .unwrap()
                .collider_handle_of(peer_recycled)
                .unwrap()
                .into_raw_parts()
        );

        for _ in 0..120 {
            authority.step().unwrap();
            peer.step().unwrap();
            assert_eq!(authority.net_state_hash(), peer.net_state_hash());
            assert_eq!(authority.state_hash(), peer.state_hash());
        }
    }

    #[test]
    fn wire_resync_isolates_client_local_bindings_staged_input_and_text_metrics() {
        use crate::ui::{KeyCode, UiTextSpec};

        let mut map_a = InputActionMap::default();
        map_a.bind_key(KeyCode::KeyW, "jump");
        map_a.bind_key(KeyCode::KeyE, "interact");

        let mut map_b = InputActionMap::default();
        map_b.bind_key(KeyCode::Space, "jump");
        map_b.bind_key(KeyCode::KeyF, "interact");
        map_b.bind_key(KeyCode::KeyJ, "local_emote");

        let metrics_a: Arc<dyn TextMetricsProvider> =
            Arc::new(DeterministicMonospaceMetrics::default());
        let metrics_b: Arc<dyn TextMetricsProvider> = Arc::new(CustomHostTextMetrics {
            scale_x: 1.15,
            scale_y: 1.75,
            tag: "wasm32.canvas.font.v1",
        });

        let mut peer_a = SimWorld::builder()
            .seed(42)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .ui_viewport(800.0, 600.0)
            .ui_document(make_text_ui_document())
            .ui_text_metrics(Arc::clone(&metrics_a))
            .input_action_map(map_a)
            .build()
            .unwrap();

        let mut peer_b = SimWorld::builder()
            .seed(42)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .ui_viewport(800.0, 600.0)
            .ui_document(make_text_ui_document())
            .ui_text_metrics(Arc::clone(&metrics_b))
            .input_action_map(map_b.clone())
            .build()
            .unwrap();

        // Distinct TextMetricsProviders produce distinct host label rects and local state_hash,
        // yet identical cross-peer net_state_hash!
        assert_ne!(
            peer_a.ui_rect("status_label"),
            peer_b.ui_rect("status_label")
        );
        assert_ne!(peer_a.state_hash(), peer_b.state_hash());
        assert_eq!(peer_a.net_state_hash(), peer_b.net_state_hash());

        // Advance Peer A with simulation mutations & UI text change, while Peer B diverges.
        let e_a = peer_a.world_mut().spawn();
        peer_a
            .world_mut()
            .insert(e_a, Transform3D::from_translation(Vec3::new(1.0, 5.0, 0.0)))
            .unwrap();
        peer_a
            .world_mut()
            .insert(e_a, RigidBody::dynamic())
            .unwrap();
        peer_a.world_mut().insert(e_a, Collider::ball(0.5)).unwrap();
        peer_a
            .ui_tree_mut()
            .set_text("status_label", Some(UiTextSpec::new("Wave 02 - Fighting")))
            .unwrap();
        peer_a.step_n(12).unwrap();
        // Stage an uncommitted local input on Peer A too — must NOT leak onto the wire.
        peer_a.stage_input_frame(TickInputFrame::new(12).key_down(KeyCode::KeyE));

        peer_b.step_n(5).unwrap();
        let local_staged_b = TickInputFrame::new(5).key_down(KeyCode::KeyJ);
        peer_b.stage_input_frame(local_staged_b.clone());
        assert_ne!(peer_a.net_state_hash(), peer_b.net_state_hash());

        // Restore Peer A's wire snapshot onto Peer B.
        let wire = peer_a.capture_resync_snapshot().unwrap();
        let restored_tick = peer_b.restore_resync_snapshot(&wire).unwrap();
        assert_eq!(restored_tick, 12);

        // 1. Peer B preserved its own client-local InputActionMap, staged_input, and TextMetricsProvider!
        assert_eq!(peer_b.input_action_map(), &map_b);
        assert_eq!(peer_b.staged_input(), Some(&local_staged_b));
        assert!(Arc::ptr_eq(peer_b.ui_tree().metrics(), &metrics_b));
        // Peer B's resolved label rect uses Peer B's custom TextMetricsProvider (wider than A's).
        let rect_a = peer_a.ui_rect("status_label").unwrap();
        let rect_b = peer_b.ui_rect("status_label").unwrap();
        assert!(rect_b.w > rect_a.w);

        // 2. Cross-peer net_state_hash matches bit-for-bit despite distinct local bindings,
        //    uncommitted staged input, and host TextMetricsProvider!
        assert_eq!(peer_a.net_state_hash(), peer_b.net_state_hash());
        assert_ne!(peer_a.state_hash(), peer_b.state_hash());
    }

    #[test]
    fn script_input_state_edge_transitions_survive_checkpoint_and_wire_resync() {
        use crate::ui::{InputButtonState, KeyCode};

        let build_sim = || {
            let mut map = InputActionMap::default();
            map.bind_key(KeyCode::Space, "jump");

            SimWorld::builder()
                .seed(11)
                .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
                .ui_viewport(800.0, 600.0)
                .ui_document(make_text_ui_document())
                .input_action_map(map)
                .checkpoint_slots(4)
                .build()
                .unwrap()
        };

        let mut authority = build_sim();
        let mut peer = build_sim();

        // Tick 0 -> 1: press "jump" & analog "throttle" -> just_pressed == true, is_pressed == true.
        authority.stage_input_frame(TickInputFrame::new(0).key_down(KeyCode::Space).action(
            "throttle",
            0.5,
            InputButtonState::Pressed,
        ));
        assert_eq!(authority.step().unwrap(), 1);
        assert!(authority.script_input().just_pressed("jump"));
        assert!(authority.script_input().is_pressed("jump"));
        assert!(!authority.script_input().just_released("jump"));
        assert_eq!(authority.script_input().value("throttle"), 0.5);

        // Capture both in-memory checkpoint AND wire snapshot right at the just_pressed tick!
        assert_eq!(authority.capture_checkpoint(0).unwrap(), 1);
        let mut wire_t1 = Vec::new();
        authority
            .capture_resync_snapshot_into(&mut wire_t1)
            .unwrap();

        // Advance authority: Tick 1 -> 2 (held, just_pressed == false), Tick 2 -> 3 (released, just_released == true).
        assert_eq!(authority.step().unwrap(), 2);
        assert!(!authority.script_input().just_pressed("jump"));
        assert!(authority.script_input().is_pressed("jump"));
        assert!(!authority.script_input().just_released("jump"));

        authority.stage_input_frame(TickInputFrame::new(2).key_up(KeyCode::Space).action(
            "throttle",
            0.0,
            InputButtonState::Released,
        ));
        assert_eq!(authority.step().unwrap(), 3);
        assert!(!authority.script_input().just_pressed("jump"));
        assert!(!authority.script_input().is_pressed("jump"));
        assert!(authority.script_input().just_released("jump"));
        assert_eq!(authority.script_input().value("throttle"), 0.0);

        let hash_at_t3 = authority.net_state_hash();

        // 1. In-memory checkpoint restore back to tick 1 restores exact just_pressed edge state!
        assert_eq!(authority.restore_checkpoint(0).unwrap(), 1);
        assert!(authority.script_input().just_pressed("jump"));
        assert!(authority.script_input().is_pressed("jump"));
        assert!(!authority.script_input().just_released("jump"));
        assert_eq!(authority.script_input().value("throttle"), 0.5);

        // Re-simulate ticks 1 -> 3 after checkpoint restore.
        assert_eq!(authority.step().unwrap(), 2);
        assert!(!authority.script_input().just_pressed("jump"));
        assert!(authority.script_input().is_pressed("jump"));
        authority.stage_input_frame(TickInputFrame::new(2).key_up(KeyCode::Space).action(
            "throttle",
            0.0,
            InputButtonState::Released,
        ));
        assert_eq!(authority.step().unwrap(), 3);
        assert!(authority.script_input().just_released("jump"));
        assert_eq!(authority.net_state_hash(), hash_at_t3);

        // 2. Wire resync restore onto diverged peer restores exact tick-1 just_pressed edge state!
        peer.step_n(7).unwrap();
        assert_eq!(peer.restore_resync_snapshot(&wire_t1).unwrap(), 1);
        assert!(peer.script_input().just_pressed("jump"));
        assert!(peer.script_input().is_pressed("jump"));
        assert!(!peer.script_input().just_released("jump"));
        assert_eq!(peer.script_input().value("throttle"), 0.5);

        // Replay ticks 1 -> 3 on wire-restored peer -> bit-identical edges and hash!
        assert_eq!(peer.step().unwrap(), 2);
        assert!(!peer.script_input().just_pressed("jump"));
        assert!(peer.script_input().is_pressed("jump"));
        peer.stage_input_frame(TickInputFrame::new(2).key_up(KeyCode::Space).action(
            "throttle",
            0.0,
            InputButtonState::Released,
        ));
        assert_eq!(peer.step().unwrap(), 3);
        assert!(peer.script_input().just_released("jump"));
        assert_eq!(peer.net_state_hash(), hash_at_t3);
    }

    #[test]
    fn wire_resync_atomic_failure_handling_leaves_target_untouched() {
        use crate::nav::{NavGrid2D, NavGrid2DConfig};
        use crate::ui::KeyCode;

        let mut static_a_b = StaticColliderSet2D::builder();
        static_a_b.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(10.0, 0.5));
        let static_a = static_a_b.build_arc().unwrap();

        let mut static_b_b = StaticColliderSet2D::builder();
        static_b_b.add_cuboid(Vec2::new(0.0, -3.0), Vec2::new(10.0, 0.5));
        let static_b = static_b_b.build_arc().unwrap();

        let mut src = SimWorld::builder()
            .seed(1)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .static_colliders(Arc::clone(&static_a))
            .ui_viewport(800.0, 600.0)
            .ui_document(make_text_ui_document())
            .build()
            .unwrap();
        let e = src.world_mut().spawn();
        src.world_mut()
            .insert(e, Transform3D::from_translation(Vec3::new(0.0, 2.0, 0.0)))
            .unwrap();
        src.world_mut().insert(e, RigidBody::dynamic()).unwrap();
        src.world_mut().insert(e, Collider::ball(0.5)).unwrap();
        src.step_n(10).unwrap();
        let valid_bytes = src.capture_resync_snapshot().unwrap();

        // Target world with same topology for corruption tests.
        let mut target = SimWorld::builder()
            .seed(999)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .static_colliders(Arc::clone(&static_a))
            .ui_viewport(800.0, 600.0)
            .ui_document(make_text_ui_document())
            .build()
            .unwrap();
        target.step_n(3).unwrap();
        target.stage_input_frame(TickInputFrame::new(3).key_down(KeyCode::Space));
        let orig_state_hash = target.state_hash();
        let orig_net_hash = target.net_state_hash();
        let orig_tick = target.tick().unwrap();

        let assert_unchanged = |sim: &SimWorld| {
            assert_eq!(sim.state_hash(), orig_state_hash);
            assert_eq!(sim.net_state_hash(), orig_net_hash);
            assert_eq!(sim.tick().unwrap(), orig_tick);
        };

        // 1. Truncated bytes (empty, partial header, header only, missing last byte).
        for truncated in [
            &valid_bytes[..0],
            &valid_bytes[..12],
            &valid_bytes[..100],
            &valid_bytes[..valid_bytes.len() - 1],
        ] {
            assert!(target.restore_resync_snapshot(truncated).is_err());
            assert_unchanged(&target);
        }

        // 2. Trailing garbage byte.
        let mut trailing = valid_bytes.clone();
        trailing.push(0xAA);
        assert!(target.restore_resync_snapshot(&trailing).is_err());
        assert_unchanged(&target);

        // 3. Wrong magic.
        let mut bad_magic = valid_bytes.clone();
        bad_magic[0..4].copy_from_slice(b"XXXX");
        assert!(target.restore_resync_snapshot(&bad_magic).is_err());
        assert_unchanged(&target);

        // 4. Wrong version.
        let mut bad_ver = valid_bytes.clone();
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(target.restore_resync_snapshot(&bad_ver).is_err());
        assert_unchanged(&target);

        // 5. Non-zero reserved flags.
        let mut bad_flags = valid_bytes.clone();
        bad_flags[6..8].copy_from_slice(&1u16.to_le_bytes());
        assert!(target.restore_resync_snapshot(&bad_flags).is_err());
        assert_unchanged(&target);

        // 6. Corrupted payload bytes (caught by BLAKE3 payload integrity checksum).
        let mut bad_payload = valid_bytes.clone();
        let mid = 100 + (bad_payload.len() - 100) / 2;
        bad_payload[mid] ^= 0xFF;
        assert!(target.restore_resync_snapshot(&bad_payload).is_err());
        assert_unchanged(&target);

        // 6b. Corrupted bincode payload WITH recomputed payload checksum (exercises decoder error).
        let mut bad_bincode = valid_bytes.clone();
        bad_bincode[100] ^= 0xFF;
        bad_bincode[101] ^= 0xFF;
        let forged_sum = *blake3::hash(&bad_bincode[100..]).as_bytes();
        bad_bincode[68..100].copy_from_slice(&forged_sum);
        assert!(target.restore_resync_snapshot(&bad_bincode).is_err());
        assert_unchanged(&target);

        // 7. Tampered expected_net_state_hash (exercises O(1) swap rollback!).
        let mut bad_hash = valid_bytes.clone();
        bad_hash[16] ^= 0x01;
        assert!(target.restore_resync_snapshot(&bad_hash).is_err());
        assert_unchanged(&target);

        // 8. Tampered header tick (exercises O(1) swap rollback!).
        let mut bad_tick = valid_bytes.clone();
        bad_tick[8..16].copy_from_slice(&999u64.to_le_bytes());
        assert!(target.restore_resync_snapshot(&bad_tick).is_err());
        assert_unchanged(&target);

        // 9. Mismatched static_topology_hash -> SimError::StaticTopologyMismatch without mutation.
        let mut diff_static = SimWorld::builder()
            .seed(5)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .static_colliders(static_b)
            .build()
            .unwrap();
        let diff_static_before = diff_static.state_hash();
        assert_eq!(
            diff_static
                .restore_resync_snapshot(&valid_bytes)
                .unwrap_err(),
            SimError::StaticTopologyMismatch
        );
        assert_eq!(diff_static.state_hash(), diff_static_before);

        // 10. Mismatched WorldProfileConfig (2D snapshot into 3D world).
        let mut world_3d = SimWorld::builder()
            .seed(5)
            .profile(WorldProfileConfig::full_3d())
            .build()
            .unwrap();
        let world_3d_before = world_3d.state_hash();
        assert!(world_3d.restore_resync_snapshot(&valid_bytes).is_err());
        assert_eq!(world_3d.state_hash(), world_3d_before);

        // 11. Mismatched nav_topology_hash.
        let nav_grid = NavGrid2D::from_static_colliders(
            &static_a,
            NavGrid2DConfig {
                plane: PhysicsPlane::XY,
                bounds_min: Some([-4.0, 0.0]),
                bounds_max: Some([4.0, 6.0]),
                cell_size: 1.0,
                agent_radius: 0.3,
                ..NavGrid2DConfig::default()
            },
        )
        .unwrap();
        let mut diff_nav = SimWorld::builder()
            .seed(5)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .static_colliders(Arc::clone(&static_a))
            .nav_world(nav_grid)
            .build()
            .unwrap();
        let diff_nav_before = diff_nav.state_hash();
        assert!(diff_nav.restore_resync_snapshot(&valid_bytes).is_err());
        assert_eq!(diff_nav.state_hash(), diff_nav_before);
    }

    #[test]
    fn capture_resync_snapshot_into_reuses_buffer_capacity_across_calls() {
        let mut static_b = StaticColliderSet2D::builder();
        static_b.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(15.0, 0.5));
        let static_set = static_b.build_arc().unwrap();

        let mut sim = SimWorld::builder()
            .seed(77)
            .profile(WorldProfileConfig::pure_2d(PhysicsPlane::XY))
            .static_colliders(static_set)
            .ui_viewport(800.0, 600.0)
            .ui_document(make_text_ui_document())
            .build()
            .unwrap();

        for i in 0..4 {
            let e = sim.world_mut().spawn();
            sim.world_mut()
                .insert(
                    e,
                    Transform3D::from_translation(Vec3::new(i as f32 * 1.2, 2.0, 0.0)),
                )
                .unwrap();
            sim.world_mut().insert(e, RigidBody::dynamic()).unwrap();
            sim.world_mut().insert(e, Collider::ball(0.4)).unwrap();
        }
        sim.step_n(5).unwrap();

        // Pre-size scratch buffer generously and verify pointer + capacity remain strictly constant.
        let mut buf = Vec::with_capacity(128 * 1024);
        let initial_cap = buf.capacity();
        let initial_ptr = buf.as_ptr();

        for _ in 0..5 {
            sim.capture_resync_snapshot_into(&mut buf).unwrap();
            assert!(!buf.is_empty());
            assert_eq!(
                buf.capacity(),
                initial_cap,
                "capture_resync_snapshot_into must not shrink or reallocate pre-sized buffer"
            );
            assert_eq!(buf.as_ptr(), initial_ptr);
            sim.step().unwrap();
        }

        // Also verify warming a fresh empty buffer reuses its grown capacity on steady-state calls.
        let mut warmed = Vec::new();
        sim.capture_resync_snapshot_into(&mut warmed).unwrap();
        let warmed_cap = warmed.capacity();
        let warmed_ptr = warmed.as_ptr();
        assert!(warmed_cap >= warmed.len());

        // Calling again on the exact same state reuses exact capacity and allocation pointer.
        sim.capture_resync_snapshot_into(&mut warmed).unwrap();
        assert_eq!(warmed.capacity(), warmed_cap);
        assert_eq!(warmed.as_ptr(), warmed_ptr);
    }
}
