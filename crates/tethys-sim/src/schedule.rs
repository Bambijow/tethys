//! Deterministic 9-phase `FixedMain` schedule with cycle-first Kahn dependency validation.
//!
//! Within each [`SimPhase`], systems must form a strict, unambiguous total execution order via
//! explicit `.after()`, `.before()`, `.add_system_with_deps()`, or `.chain()` edges. Cycles are
//! always reported before ambiguity (`ScheduleCycle` takes precedence over
//! `AmbiguousSystemOrder`).

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use tethys_ecs::World;

use crate::error::{SimError, SimResult};

/// Canonical simulation phases of a single fixed-timestep tick (RFC-002 §1).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimPhase {
    /// Phase 1: Input ingestion, action mapping, and UI input consumption.
    InputIngest = 0,
    /// Phase 2: Pre-physics gameplay/script systems.
    ScriptPrePhysics = 1,
    /// Phase 3: Deterministic animation clock advancement and animation event emission.
    AnimationTick = 2,
    /// Phase 4: Pathfinding and navigation steering updates.
    NavigationStep = 3,
    /// Phase 5: ECS-to-Rapier sync, fixed physics step, Rapier-to-ECS sync, collision events.
    PhysicsStep = 4,
    /// Phase 6: Post-physics gameplay/script systems reacting to collisions and events.
    ScriptPostPhysics = 5,
    /// Phase 7: Incremental headless UI layout resolution.
    UiLayoutResolve = 6,
    /// Phase 8: Topological parent-to-child transform propagation (`GlobalTransform3D`).
    TransformPropagate = 7,
    /// Phase 9: Audio command emission, delta/keyframe snapshotting, and clock tick increment.
    SnapshotAndEmit = 8,
}

impl SimPhase {
    /// All nine simulation phases in strict canonical execution order.
    pub const ALL: [SimPhase; 9] = [
        Self::InputIngest,
        Self::ScriptPrePhysics,
        Self::AnimationTick,
        Self::NavigationStep,
        Self::PhysicsStep,
        Self::ScriptPostPhysics,
        Self::UiLayoutResolve,
        Self::TransformPropagate,
        Self::SnapshotAndEmit,
    ];

    /// Returns the zero-based phase index (`0..9`).
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the canonical static name of this simulation phase.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InputIngest => "InputIngest",
            Self::ScriptPrePhysics => "ScriptPrePhysics",
            Self::AnimationTick => "AnimationTick",
            Self::NavigationStep => "NavigationStep",
            Self::PhysicsStep => "PhysicsStep",
            Self::ScriptPostPhysics => "ScriptPostPhysics",
            Self::UiLayoutResolve => "UiLayoutResolve",
            Self::TransformPropagate => "TransformPropagate",
            Self::SnapshotAndEmit => "SnapshotAndEmit",
        }
    }
}

impl fmt::Display for SimPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic unit of simulation logic executed within a [`SimPhase`].
pub trait SimSystem: Send {
    /// Returns the unique canonical name of this system within its phase.
    fn name(&self) -> &str;

    /// Executes the system against `world`.
    fn run(&mut self, world: &mut World) -> SimResult<()>;
}

impl SimSystem for Box<dyn SimSystem> {
    fn name(&self) -> &str {
        (**self).name()
    }

    fn run(&mut self, world: &mut World) -> SimResult<()> {
        (**self).run(world)
    }
}

/// Closure adapter implementing [`SimSystem`] for `FnMut(&mut World) -> SimResult<()> + Send`.
pub struct FnSystem<F> {
    name: String,
    func: F,
}

impl<F> fmt::Debug for FnSystem<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FnSystem")
            .field("name", &self.name)
            .finish()
    }
}

impl<F> FnSystem<F>
where
    F: FnMut(&mut World) -> SimResult<()> + Send,
{
    /// Wraps `func` as a named [`SimSystem`].
    pub fn new(name: impl Into<String>, func: F) -> Self {
        Self {
            name: name.into(),
            func,
        }
    }
}

impl<F> SimSystem for FnSystem<F>
where
    F: FnMut(&mut World) -> SimResult<()> + Send,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn run(&mut self, world: &mut World) -> SimResult<()> {
        (self.func)(world)
    }
}

struct PendingSystem {
    name: String,
    system: Box<dyn SimSystem>,
    after: Vec<String>,
    before: Vec<String>,
}

/// Builder for validating and constructing a deterministic [`FixedMainSchedule`].
///
/// Validates uniqueness, dependency target existence, acyclicity, and unambiguous total ordering
/// per [`SimPhase`] when [`Self::build`] is called.
pub struct FixedMainScheduleBuilder {
    phases: [Vec<PendingSystem>; 9],
}

impl Default for FixedMainScheduleBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for FixedMainScheduleBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("FixedMainScheduleBuilder");
        for phase in SimPhase::ALL {
            let names: Vec<&str> = self.phases[phase.index()]
                .iter()
                .map(|p| p.name.as_str())
                .collect();
            s.field(phase.as_str(), &names);
        }
        s.finish()
    }
}

impl FixedMainScheduleBuilder {
    /// Creates an empty [`FixedMainScheduleBuilder`] across all 9 phases.
    pub fn new() -> Self {
        Self {
            phases: core::array::from_fn(|_| Vec::new()),
        }
    }

    /// Registers a standalone system in `phase` with no explicit dependency edges.
    pub fn add_system(&mut self, phase: SimPhase, system: impl SimSystem + 'static) -> &mut Self {
        self.add_system_with_deps(phase, system, &[], &[])
    }

    /// Registers `system` in `phase` constrained to execute after `after_name`.
    pub fn add_system_after(
        &mut self,
        phase: SimPhase,
        system: impl SimSystem + 'static,
        after_name: &str,
    ) -> &mut Self {
        self.add_system_with_deps(phase, system, &[after_name], &[])
    }

    /// Registers `system` in `phase` constrained to execute before `before_name`.
    pub fn add_system_before(
        &mut self,
        phase: SimPhase,
        system: impl SimSystem + 'static,
        before_name: &str,
    ) -> &mut Self {
        self.add_system_with_deps(phase, system, &[], &[before_name])
    }

    /// Registers `system` in `phase` with explicit `after` and `before` dependency names.
    pub fn add_system_with_deps(
        &mut self,
        phase: SimPhase,
        system: impl SimSystem + 'static,
        after: &[&str],
        before: &[&str],
    ) -> &mut Self {
        let name = system.name().to_owned();
        self.phases[phase.index()].push(PendingSystem {
            name,
            system: Box::new(system),
            after: after.iter().map(|&s| s.to_owned()).collect(),
            before: before.iter().map(|&s| s.to_owned()).collect(),
        });
        self
    }

    /// Registers a sequence of systems in `phase` linked by explicit sequential edges
    /// `systems[i] -> systems[i + 1]`.
    pub fn chain<I, S>(&mut self, phase: SimPhase, systems: I) -> &mut Self
    where
        I: IntoIterator<Item = S>,
        S: SimSystem + 'static,
    {
        let mut prev_name: Option<String> = None;
        for system in systems {
            let current_name = system.name().to_owned();
            let after = prev_name.into_iter().collect();
            self.phases[phase.index()].push(PendingSystem {
                name: current_name.clone(),
                system: Box::new(system),
                after,
                before: Vec::new(),
            });
            prev_name = Some(current_name);
        }
        self
    }

    /// Validates all 9 phases with cycle-first Kahn topological sorting and builds a
    /// [`FixedMainSchedule`].
    ///
    /// Validation rules per phase:
    /// 1. Duplicate system names return [`SimError::DuplicateSystem`].
    /// 2. Unknown `after` / `before` dependency targets return
    ///    [`SimError::UnknownSystemDependency`].
    /// 3. Kahn's algorithm drains the deterministic ready queue to full exhaustion while latching
    ///    whether `ready_queue.len() > 1` was ever observed.
    /// 4. **Cycle-first precedence**: if fewer than all systems were visited, returns
    ///    [`SimError::ScheduleCycle`] even if unordered roots were also seen earlier.
    /// 5. Only when the phase is acyclic and ambiguity was latched, returns
    ///    [`SimError::AmbiguousSystemOrder`].
    pub fn build(self) -> SimResult<FixedMainSchedule> {
        let mut resolved: [PhaseSchedule; 9] = core::array::from_fn(|_| PhaseSchedule::default());

        for (phase, pending) in SimPhase::ALL.into_iter().zip(self.phases) {
            resolved[phase.index()] = resolve_phase(phase, pending)?;
        }

        Ok(FixedMainSchedule { phases: resolved })
    }
}

fn resolve_phase(phase: SimPhase, pending: Vec<PendingSystem>) -> SimResult<PhaseSchedule> {
    if pending.is_empty() {
        return Ok(PhaseSchedule::default());
    }

    let phase_name = phase.as_str();
    let mut systems_by_name: BTreeMap<String, Box<dyn SimSystem>> = BTreeMap::new();
    let mut deps_by_name: BTreeMap<String, (Vec<String>, Vec<String>)> = BTreeMap::new();

    // 1. Reject duplicate system names within the phase.
    for entry in pending {
        if systems_by_name.contains_key(&entry.name) {
            return Err(SimError::DuplicateSystem {
                phase: phase_name,
                name: entry.name,
            });
        }
        deps_by_name.insert(entry.name.clone(), (entry.after, entry.before));
        systems_by_name.insert(entry.name, entry.system);
    }

    // 2. Validate that all referenced dependencies exist in this phase.
    for (system_name, (after, before)) in &deps_by_name {
        for dep in after {
            if !systems_by_name.contains_key(dep) {
                return Err(SimError::UnknownSystemDependency {
                    phase: phase_name,
                    system: system_name.clone(),
                    dependency: dep.clone(),
                });
            }
        }
        for target in before {
            if !systems_by_name.contains_key(target) {
                return Err(SimError::UnknownSystemDependency {
                    phase: phase_name,
                    system: system_name.clone(),
                    dependency: target.clone(),
                });
            }
        }
    }

    // 3. Build deterministic deduplicated adjacency lists and in-degrees.
    let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut in_degree: BTreeMap<String, usize> = BTreeMap::new();
    for name in systems_by_name.keys() {
        adj.insert(name.clone(), BTreeSet::new());
        in_degree.insert(name.clone(), 0);
    }

    for (system_name, (after, before)) in &deps_by_name {
        for dep in after {
            if adj
                .get_mut(dep)
                .expect("validated dependency exists")
                .insert(system_name.clone())
            {
                *in_degree
                    .get_mut(system_name)
                    .expect("system exists in in_degree") += 1;
            }
        }
        for target in before {
            if adj
                .get_mut(system_name)
                .expect("system exists in adj")
                .insert(target.clone())
            {
                *in_degree
                    .get_mut(target)
                    .expect("validated target exists in in_degree") += 1;
            }
        }
    }

    // 4. Cycle-first Kahn drain over deterministic BTreeSet ready queue.
    let mut ready_queue: BTreeSet<String> = in_degree
        .iter()
        .filter_map(|(name, &deg)| (deg == 0).then_some(name.clone()))
        .collect();

    let total_systems = systems_by_name.len();
    let mut ordered_names: Vec<String> = Vec::with_capacity(total_systems);
    let mut first_ambiguous: Option<Vec<String>> = None;

    while !ready_queue.is_empty() {
        if ready_queue.len() > 1 && first_ambiguous.is_none() {
            first_ambiguous = Some(ready_queue.iter().cloned().collect());
        }
        let current = ready_queue
            .pop_first()
            .expect("ready_queue checked non-empty");
        ordered_names.push(current.clone());

        if let Some(neighbors) = adj.get(&current) {
            for next in neighbors {
                let deg = in_degree
                    .get_mut(next)
                    .expect("neighbor exists in in_degree");
                *deg -= 1;
                if *deg == 0 {
                    ready_queue.insert(next.clone());
                }
            }
        }
    }

    // 5. Mandatory cycle-first precedence check BEFORE ambiguity check.
    if ordered_names.len() < total_systems {
        let visited: BTreeSet<&str> = ordered_names.iter().map(String::as_str).collect();
        let remaining: Vec<String> = systems_by_name
            .keys()
            .filter(|name| !visited.contains(name.as_str()))
            .cloned()
            .collect();
        return Err(SimError::ScheduleCycle {
            phase: phase_name,
            remaining,
        });
    }

    if let Some(systems) = first_ambiguous {
        return Err(SimError::AmbiguousSystemOrder {
            phase: phase_name,
            systems,
        });
    }

    // 6. Materialize systems in the uniquely determined topological order.
    let mut systems: Vec<Box<dyn SimSystem>> = Vec::with_capacity(ordered_names.len());
    for name in &ordered_names {
        let sys = systems_by_name
            .remove(name)
            .expect("ordered system exists in map");
        systems.push(sys);
    }

    Ok(PhaseSchedule {
        names: ordered_names,
        systems,
    })
}

#[derive(Default)]
struct PhaseSchedule {
    names: Vec<String>,
    systems: Vec<Box<dyn SimSystem>>,
}

/// Validated, deterministic 9-phase simulation schedule.
pub struct FixedMainSchedule {
    phases: [PhaseSchedule; 9],
}

impl Default for FixedMainSchedule {
    fn default() -> Self {
        Self::empty()
    }
}

impl fmt::Debug for FixedMainSchedule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("FixedMainSchedule");
        for phase in SimPhase::ALL {
            s.field(phase.as_str(), &self.phases[phase.index()].names);
        }
        s.finish()
    }
}

impl FixedMainSchedule {
    /// Creates an empty [`FixedMainSchedule`] with zero systems across all phases.
    pub fn empty() -> Self {
        Self {
            phases: core::array::from_fn(|_| PhaseSchedule::default()),
        }
    }

    /// Returns the resolved execution order of system names in `phase`.
    pub fn phase_systems(&self, phase: SimPhase) -> &[String] {
        &self.phases[phase.index()].names
    }

    /// Returns the total number of registered systems across all 9 phases.
    pub fn system_count(&self) -> usize {
        self.phases.iter().map(|p| p.systems.len()).sum()
    }

    /// Executes every system in `phase` in its validated deterministic order.
    pub fn run_phase(&mut self, phase: SimPhase, world: &mut World) -> SimResult<()> {
        for system in &mut self.phases[phase.index()].systems {
            system.run(world)?;
        }
        Ok(())
    }

    /// Executes all 9 phases in strict [`SimPhase::ALL`] order.
    pub fn run_all(&mut self, world: &mut World) -> SimResult<()> {
        for phase in SimPhase::ALL {
            self.run_phase(phase, world)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    fn recording_system(
        name: &str,
        log: Arc<Mutex<Vec<String>>>,
    ) -> FnSystem<impl FnMut(&mut World) -> SimResult<()> + Send> {
        let owned = name.to_owned();
        FnSystem::new(name, move |_world: &mut World| {
            log.lock().unwrap().push(owned.clone());
            Ok(())
        })
    }

    #[test]
    fn sim_phase_all_matches_exact_rfc_002_order() {
        let names: Vec<&str> = SimPhase::ALL.iter().map(|p| p.as_str()).collect();
        assert_eq!(
            names,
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
        for (idx, phase) in SimPhase::ALL.iter().enumerate() {
            assert_eq!(phase.index(), idx);
        }
    }

    #[test]
    fn cycle_first_kahn_reports_cycle_even_with_unordered_roots() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut builder = FixedMainScheduleBuilder::new();
        // Two unordered roots ("root_a", "root_b") create ambiguity at step 0,
        // while ("cyc_x", "cyc_y") form a downstream cycle. Cycle MUST win!
        builder
            .add_system(
                SimPhase::ScriptPrePhysics,
                recording_system("root_a", Arc::clone(&log)),
            )
            .add_system(
                SimPhase::ScriptPrePhysics,
                recording_system("root_b", Arc::clone(&log)),
            )
            .add_system_with_deps(
                SimPhase::ScriptPrePhysics,
                recording_system("cyc_x", Arc::clone(&log)),
                &["root_a", "cyc_y"],
                &[],
            )
            .add_system_after(
                SimPhase::ScriptPrePhysics,
                recording_system("cyc_y", Arc::clone(&log)),
                "cyc_x",
            );

        let err = builder.build().unwrap_err();
        assert_eq!(err.code(), "SIM_SCHEDULE_CYCLE");
        assert_eq!(
            err,
            SimError::ScheduleCycle {
                phase: "ScriptPrePhysics",
                remaining: vec!["cyc_x".to_owned(), "cyc_y".to_owned()],
            }
        );
    }

    #[test]
    fn self_dependency_is_rejected_as_cycle() {
        let mut builder = FixedMainScheduleBuilder::new();
        builder.add_system_after(
            SimPhase::InputIngest,
            FnSystem::new("loopback", |_| Ok(())),
            "loopback",
        );

        let err = builder.build().unwrap_err();
        assert_eq!(
            err,
            SimError::ScheduleCycle {
                phase: "InputIngest",
                remaining: vec!["loopback".to_owned()],
            }
        );
    }

    #[test]
    fn acyclic_unordered_systems_return_ambiguous_system_order() {
        let mut builder = FixedMainScheduleBuilder::new();
        builder
            .add_system(SimPhase::NavigationStep, FnSystem::new("beta", |_| Ok(())))
            .add_system(SimPhase::NavigationStep, FnSystem::new("alpha", |_| Ok(())));

        let err = builder.build().unwrap_err();
        assert_eq!(err.code(), "SIM_AMBIGUOUS_SYSTEM_ORDER");
        assert_eq!(
            err,
            SimError::AmbiguousSystemOrder {
                phase: "NavigationStep",
                systems: vec!["alpha".to_owned(), "beta".to_owned()],
            }
        );
    }

    #[test]
    fn duplicate_and_unknown_dependencies_are_rejected() {
        let mut dup = FixedMainScheduleBuilder::new();
        dup.add_system(SimPhase::InputIngest, FnSystem::new("a", |_| Ok(())))
            .add_system(SimPhase::InputIngest, FnSystem::new("a", |_| Ok(())));
        assert_eq!(
            dup.build().unwrap_err(),
            SimError::DuplicateSystem {
                phase: "InputIngest",
                name: "a".to_owned(),
            }
        );

        let mut unknown = FixedMainScheduleBuilder::new();
        unknown.add_system_after(
            SimPhase::PhysicsStep,
            FnSystem::new("step", |_| Ok(())),
            "missing",
        );
        assert_eq!(
            unknown.build().unwrap_err(),
            SimError::UnknownSystemDependency {
                phase: "PhysicsStep",
                system: "step".to_owned(),
                dependency: "missing".to_owned(),
            }
        );
    }

    #[test]
    fn chain_after_and_before_execute_in_exact_deterministic_order() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut builder = FixedMainScheduleBuilder::new();

        // Build a 4-system total order in ScriptPrePhysics using mixed chain/before/after.
        builder
            .chain(
                SimPhase::ScriptPrePhysics,
                [
                    Box::new(recording_system("s2", Arc::clone(&log))) as Box<dyn SimSystem>,
                    Box::new(recording_system("s3", Arc::clone(&log))),
                ],
            )
            .add_system_before(
                SimPhase::ScriptPrePhysics,
                recording_system("s1", Arc::clone(&log)),
                "s2",
            )
            .add_system_after(
                SimPhase::ScriptPrePhysics,
                recording_system("s4", Arc::clone(&log)),
                "s3",
            );

        // Add one system in an earlier phase and one in a later phase.
        builder
            .add_system(
                SimPhase::InputIngest,
                recording_system("input", Arc::clone(&log)),
            )
            .add_system(
                SimPhase::SnapshotAndEmit,
                recording_system("snap", Arc::clone(&log)),
            );

        let mut schedule = builder.build().unwrap();
        assert_eq!(
            schedule.phase_systems(SimPhase::ScriptPrePhysics),
            &["s1", "s2", "s3", "s4"]
        );
        assert_eq!(schedule.system_count(), 6);

        let mut world = World::new();
        schedule.run_all(&mut world).unwrap();

        let executed = log.lock().unwrap().clone();
        assert_eq!(executed, vec!["input", "s1", "s2", "s3", "s4", "snap"]);
    }
}
