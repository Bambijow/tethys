//! Deterministic Phase 4 (`SimPhase::NavigationStep`) execution, [`NavRuntimeState`],
//! target-dirty invalidation, deterministic wave-spawn repath staggering, steering velocity
//! computation, and exact-generation dead-entity garbage collection.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tethys_core::StateHasher;
use tethys_core::math::canonicalize_zero_f32;
use tethys_ecs::{ComponentColumn, EntityId, SimComponent, World};

use crate::components::{NavAgent, NavAgentFlags, PhysicsPlane, Transform3D, WorldProfileConfig};
use crate::error::{SimError, SimResult};
use crate::nav::{NavQueryConfig, NavWorld, canonical_point3, is_finite_point3};

/// Maximum per-axis target delta before a direct POD write to [`NavAgent::target`] automatically
/// invalidates the cached path and forces an immediate repath.
pub const TARGET_DIRTY_EPSILON: f32 = 1.0e-4;

/// Per-entity cached navigation path state stored inside [`NavRuntimeState`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentNavState {
    /// Canonical target position used when `waypoints` was last planned.
    pub last_planned_target: [f32; 3],
    /// Current planned world-space waypoints (`[start, ..., goal]`).
    pub waypoints: Vec<[f32; 3]>,
    /// Index of the active waypoint currently steered toward.
    pub waypoint_cursor: usize,
}

impl AgentNavState {
    pub(crate) fn validate_and_canonicalize(&mut self) -> SimResult<()> {
        if !is_finite_point3(self.last_planned_target) {
            return Err(SimError::Serialization {
                reason: "resync AgentNavState has non-finite last_planned_target",
            });
        }
        self.last_planned_target = canonical_point3(self.last_planned_target);
        for wp in &mut self.waypoints {
            if !is_finite_point3(*wp) {
                return Err(SimError::Serialization {
                    reason: "resync AgentNavState has non-finite waypoint",
                });
            }
            *wp = canonical_point3(*wp);
        }
        if self.waypoint_cursor > self.waypoints.len() {
            return Err(SimError::Serialization {
                reason: "resync AgentNavState waypoint_cursor out of bounds",
            });
        }
        Ok(())
    }

    fn hash_state(&self, hasher: &mut StateHasher) {
        for &c in &self.last_planned_target {
            hasher.update_f32_canonical(c);
        }
        hasher.update_u64(self.waypoints.len() as u64);
        for wp in &self.waypoints {
            for &c in wp {
                hasher.update_f32_canonical(c);
            }
        }
        hasher.update_u64(self.waypoint_cursor as u64);
    }
}

/// Rollback-safe deterministic navigation runtime state owned by [`SimWorld`](crate::SimWorld).
///
/// Keyed by [`EntityId`] inside a [`BTreeMap`] so iteration, checkpoint snapshots, garbage
/// collection, and [`SimWorld::state_hash`](crate::SimWorld::state_hash) are strictly ordered.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NavRuntimeState {
    agents: BTreeMap<EntityId, AgentNavState>,
}

impl NavRuntimeState {
    /// Creates an empty [`NavRuntimeState`].
    pub const fn new() -> Self {
        Self {
            agents: BTreeMap::new(),
        }
    }

    /// Returns `true` if no active agent paths are cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.agents.is_empty()
    }

    /// Returns the number of cached agent navigation states.
    #[inline]
    pub fn len(&self) -> usize {
        self.agents.len()
    }

    /// Looks up the cached [`AgentNavState`] for `entity`.
    #[inline]
    pub fn get(&self, entity: EntityId) -> Option<&AgentNavState> {
        self.agents.get(&entity)
    }

    /// Returns the currently planned waypoint slice for `entity`, if any.
    #[inline]
    pub fn agent_path(&self, entity: EntityId) -> Option<&[[f32; 3]]> {
        self.agents.get(&entity).map(|s| s.waypoints.as_slice())
    }

    /// Returns all cached agent states in deterministic ascending [`EntityId`] order.
    #[inline]
    pub fn agents(&self) -> &BTreeMap<EntityId, AgentNavState> {
        &self.agents
    }

    /// Clears all cached agent states.
    pub fn clear(&mut self) {
        self.agents.clear();
    }

    /// Restores `self` from `other` in place.
    pub fn clone_from_state(&mut self, other: &Self) {
        self.agents.clone_from(&other.agents);
    }

    /// Constructs a [`NavRuntimeState`] from a validated [`BTreeMap`] of per-entity agent states.
    pub(crate) fn from_agents(agents: BTreeMap<EntityId, AgentNavState>) -> Self {
        Self { agents }
    }

    /// Folds the entire runtime state into `hasher` in strict ascending [`EntityId`] order.
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_bytes(b"tethys.sim.nav_runtime_state.v1");
        hasher.update_u64(self.agents.len() as u64);
        for (&entity, state) in &self.agents {
            hasher.update_u32(entity.index);
            hasher.update_u32(entity.generation);
            state.hash_state(hasher);
        }
    }
}

#[inline]
fn max_axis_diff(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs())
}

#[inline]
fn initial_stagger_ticks(entity: EntityId, interval: u16) -> u16 {
    if interval <= 1 {
        return interval;
    }
    let phase = (u64::from(entity.index).wrapping_mul(2_654_435_761)
        ^ u64::from(entity.generation))
        % u64::from(interval);
    (1 + phase as u16).min(interval)
}

#[inline]
fn is_within_waypoint(
    pos: [f32; 3],
    wp: [f32; 3],
    arrival_radius: f32,
    plane: Option<PhysicsPlane>,
    vertical_tol_3d: f32,
) -> bool {
    let r_sq = arrival_radius * arrival_radius;
    match plane {
        Some(PhysicsPlane::XY) => {
            let dx = wp[0] - pos[0];
            let dy = wp[1] - pos[1];
            dx * dx + dy * dy <= r_sq
        }
        Some(PhysicsPlane::XZ) => {
            let dx = wp[0] - pos[0];
            let dz = wp[2] - pos[2];
            dx * dx + dz * dz <= r_sq
        }
        None => {
            let dx = wp[0] - pos[0];
            let dy = (wp[1] - pos[1]).abs();
            let dz = wp[2] - pos[2];
            (dx * dx + dz * dz) <= r_sq && dy <= vertical_tol_3d
        }
    }
}

#[inline]
fn compute_steering_velocity(
    pos: [f32; 3],
    prev_wp: Option<[f32; 3]>,
    wp: [f32; 3],
    max_speed: f32,
    plane: Option<PhysicsPlane>,
) -> [f32; 3] {
    if !max_speed.is_finite() || max_speed <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    match plane {
        Some(PhysicsPlane::XY) => {
            let dx = wp[0] - pos[0];
            let dy = wp[1] - pos[1];
            let len_sq = dx * dx + dy * dy;
            if !len_sq.is_finite() || len_sq <= 1e-12 {
                return [0.0, 0.0, 0.0];
            }
            let scale = max_speed / len_sq.sqrt();
            [
                canonicalize_zero_f32(dx * scale),
                canonicalize_zero_f32(dy * scale),
                0.0,
            ]
        }
        Some(PhysicsPlane::XZ) => {
            let dx = wp[0] - pos[0];
            let dz = wp[2] - pos[2];
            let len_sq = dx * dx + dz * dz;
            if !len_sq.is_finite() || len_sq <= 1e-12 {
                return [0.0, 0.0, 0.0];
            }
            let scale = max_speed / len_sq.sqrt();
            [
                canonicalize_zero_f32(dx * scale),
                0.0,
                canonicalize_zero_f32(dz * scale),
            ]
        }
        None => {
            let dx = wp[0] - pos[0];
            let dz = wp[2] - pos[2];
            let horiz_sq = dx * dx + dz * dz;
            if !horiz_sq.is_finite() || horiz_sq <= 1e-12 {
                return [0.0, 0.0, 0.0];
            }
            let horiz_dist = horiz_sq.sqrt();
            let scale = max_speed / horiz_dist;
            let vx = canonicalize_zero_f32(dx * scale);
            let vz = canonicalize_zero_f32(dz * scale);

            let vy = if let Some(prev) = prev_wp {
                let sdx = wp[0] - prev[0];
                let sdz = wp[2] - prev[2];
                let seg_horiz_sq = sdx * sdx + sdz * sdz;
                let sdy = wp[1] - prev[1];
                if seg_horiz_sq > 1e-12 && sdy.abs() > 1e-6 {
                    let slope = (sdy / seg_horiz_sq.sqrt()).clamp(-2.0, 2.0);
                    canonicalize_zero_f32(max_speed * slope)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            [vx, vy, vz]
        }
    }
}

/// Executes the built-in deterministic Phase 4 (`SimPhase::NavigationStep`) navigation pass:
///
/// 1. Fast-paths immediately with zero work when `nav_world` is [`NavWorld::None`] and
///    `nav_runtime` is empty.
/// 2. Iterates alive entities owning `(Transform3D, NavAgent)` in strict ascending [`EntityId`]
///    order.
/// 3. Detects direct target mutations (`max_axis_diff > TARGET_DIRTY_EPSILON`), `DIRTY_PATH`,
///    initial registration, and staggered periodic repath timers; queries `nav_world` via
///    bounded deterministic A*.
/// 4. Advances `waypoint_cursor`, sets/clears `ARRIVED` / `HAS_PATH` / `UNREACHABLE`, and writes
///    canonical steering velocity into [`NavAgent::desired_velocity`] (zeroing off-plane velocity
///    for 2D profiles).
/// 5. Deterministically garbage-collects any `NavRuntimeState` entries whose entity was despawned
///    (exact generation check) or had its [`NavAgent`] component removed.
pub fn step_navigation_tick(
    world: &mut World,
    nav_world: &NavWorld,
    query_cfg: NavQueryConfig,
    nav_runtime: &mut NavRuntimeState,
) -> SimResult<()> {
    if nav_world.is_none() && nav_runtime.is_empty() {
        return Ok(());
    }

    let profile = *world.resource::<WorldProfileConfig>()?;
    let active_plane: Option<PhysicsPlane> = match nav_world.plane() {
        Some(p) => Some(p),
        None if profile.is_2d() => Some(profile.plane()?),
        None => None,
    };
    let vertical_tol_3d = nav_world
        .as_mesh_3d()
        .map_or(0.5, |m| m.config().agent_height);

    let agent_len = world
        .column(NavAgent::COMPONENT_ID)
        .map_or(0, ComponentColumn::len);

    if agent_len > 0 {
        let mut entities = Vec::with_capacity(agent_len as usize);
        if let Some(col) = world.column(NavAgent::COMPONENT_ID) {
            for &entity in col.dense_entities().iter() {
                if world.is_alive(entity) && world.get::<Transform3D>(entity)?.is_some() {
                    entities.push(entity);
                }
            }
        }
        entities.sort_unstable();

        for entity in entities {
            let Some(tf) = world.get::<Transform3D>(entity)?.copied() else {
                continue;
            };
            let Some(mut agent) = world.get::<NavAgent>(entity)?.copied() else {
                continue;
            };
            let before = agent;

            if !agent.is_active() || !agent.has_target() {
                agent.desired_velocity = [0.0, 0.0, 0.0];
                nav_runtime.agents.remove(&entity);
                if bytemuck::bytes_of(&agent) != bytemuck::bytes_of(&before) {
                    if let Some(slot) = world.get_mut::<NavAgent>(entity)? {
                        *slot = agent;
                    }
                }
                continue;
            }

            if !is_finite_point3(tf.pos)
                || !is_finite_point3(agent.target)
                || !agent.max_speed.is_finite()
                || !agent.arrival_radius.is_finite()
            {
                agent.desired_velocity = [0.0, 0.0, 0.0];
                agent.flags &=
                    !(NavAgentFlags::HAS_PATH | NavAgentFlags::ARRIVED | NavAgentFlags::DIRTY_PATH);
                agent.flags |= NavAgentFlags::UNREACHABLE;
                nav_runtime.agents.remove(&entity);
                if bytemuck::bytes_of(&agent) != bytemuck::bytes_of(&before) {
                    if let Some(slot) = world.get_mut::<NavAgent>(entity)? {
                        *slot = agent;
                    }
                }
                continue;
            }

            agent.canonicalize();
            let pos = canonical_point3(tf.pos);
            let target = agent.target;
            let arrival_radius = agent.arrival_radius.max(0.0);

            let is_new_entry = !nav_runtime.agents.contains_key(&entity);
            if !is_new_entry && agent.repath_interval_ticks > 0 {
                agent.ticks_until_repath = agent.ticks_until_repath.saturating_sub(1);
            }

            let target_dirty = match nav_runtime.agents.get(&entity) {
                None => true,
                Some(state) => {
                    max_axis_diff(target, state.last_planned_target) > TARGET_DIRTY_EPSILON
                }
            };
            let flag_dirty = agent.is_dirty_path();
            let timer_due = agent.repath_interval_ticks > 0 && agent.ticks_until_repath == 0;
            let needs_repath = is_new_entry || target_dirty || flag_dirty || timer_due;

            if needs_repath {
                let result = nav_world.find_path_with_config(pos, target, query_cfg);
                let has_usable_path = !result.waypoints.is_empty()
                    && (!result.cap_reached || query_cfg.return_partial_on_cap);

                agent.flags &= !NavAgentFlags::DIRTY_PATH;
                if has_usable_path {
                    agent.flags |= NavAgentFlags::HAS_PATH;
                    agent.flags &= !NavAgentFlags::ARRIVED;
                    if result.cap_reached || result.partial {
                        agent.flags |= NavAgentFlags::UNREACHABLE;
                    } else {
                        agent.flags &= !NavAgentFlags::UNREACHABLE;
                    }
                } else {
                    agent.flags &= !(NavAgentFlags::HAS_PATH | NavAgentFlags::ARRIVED);
                    agent.flags |= NavAgentFlags::UNREACHABLE;
                }

                nav_runtime.agents.insert(
                    entity,
                    AgentNavState {
                        last_planned_target: target,
                        waypoints: if has_usable_path {
                            result.waypoints
                        } else {
                            Vec::new()
                        },
                        waypoint_cursor: 0,
                    },
                );

                agent.ticks_until_repath = if agent.repath_interval_ticks == 0 {
                    0
                } else if is_new_entry {
                    initial_stagger_ticks(entity, agent.repath_interval_ticks)
                } else {
                    agent.repath_interval_ticks
                };
            }

            // Advance waypoint cursor and compute canonical steering velocity.
            if let Some(state) = nav_runtime.agents.get_mut(&entity) {
                if state.waypoints.is_empty() || !agent.has_path() {
                    agent.desired_velocity = [0.0, 0.0, 0.0];
                } else {
                    while state.waypoint_cursor + 1 < state.waypoints.len()
                        && is_within_waypoint(
                            pos,
                            state.waypoints[state.waypoint_cursor],
                            arrival_radius,
                            active_plane,
                            vertical_tol_3d,
                        )
                    {
                        state.waypoint_cursor += 1;
                    }

                    let wp = state.waypoints[state.waypoint_cursor];
                    let at_last = state.waypoint_cursor + 1 == state.waypoints.len();
                    if at_last
                        && is_within_waypoint(
                            pos,
                            wp,
                            arrival_radius,
                            active_plane,
                            vertical_tol_3d,
                        )
                    {
                        if !agent.is_unreachable() {
                            agent.flags |= NavAgentFlags::ARRIVED;
                        }
                        agent.desired_velocity = [0.0, 0.0, 0.0];
                    } else {
                        agent.flags &= !NavAgentFlags::ARRIVED;
                        let prev_wp = (state.waypoint_cursor > 0)
                            .then(|| state.waypoints[state.waypoint_cursor - 1]);
                        agent.desired_velocity = compute_steering_velocity(
                            pos,
                            prev_wp,
                            wp,
                            agent.max_speed,
                            active_plane,
                        );
                    }
                }
            } else {
                agent.desired_velocity = [0.0, 0.0, 0.0];
            }

            if bytemuck::bytes_of(&agent) != bytemuck::bytes_of(&before) {
                if let Some(slot) = world.get_mut::<NavAgent>(entity)? {
                    *slot = agent;
                }
            }
        }
    }

    // Deterministic exact-generation GC: retain only live entities still owning `NavAgent`.
    nav_runtime.agents.retain(|&entity, _| {
        world.is_alive(entity) && world.get::<NavAgent>(entity).ok().flatten().is_some()
    });

    Ok(())
}
