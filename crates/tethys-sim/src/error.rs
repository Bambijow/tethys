//! Structured error types for `tethys-sim`.

use tethys_core::CoreError;
use tethys_ecs::{EcsError, EntityId};
use thiserror::Error;

/// Convenience result alias for fallible `tethys-sim` operations.
pub type SimResult<T> = Result<T, SimError>;

/// Structured errors returned by deterministic `tethys-sim` primitives and schedules.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SimError {
    /// An error bubbled up from `tethys-core`.
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    /// An error bubbled up from `tethys-ecs`.
    #[error("ecs error: {0}")]
    Ecs(#[from] EcsError),

    /// Two systems in the same simulation phase declared the same name.
    #[error("duplicate system '{name}' in phase {phase}")]
    DuplicateSystem {
        /// Canonical name of the simulation phase.
        phase: &'static str,
        /// Duplicate system name.
        name: String,
    },

    /// A system declared a dependency on another system that is not registered in the phase.
    #[error("system '{system}' in phase {phase} depends on unknown system '{dependency}'")]
    UnknownSystemDependency {
        /// Canonical name of the simulation phase.
        phase: &'static str,
        /// System declaring the dependency.
        system: String,
        /// Missing dependency target name.
        dependency: String,
    },

    /// A simulation phase dependency graph contains a cycle.
    #[error("dependency cycle in phase {phase} involving systems: {remaining:?}")]
    ScheduleCycle {
        /// Canonical name of the simulation phase.
        phase: &'static str,
        /// Sorted names of systems that could not be scheduled due to a cycle.
        remaining: Vec<String>,
    },

    /// A simulation phase has multiple concurrently ready systems without explicit ordering.
    #[error("ambiguous system execution order in phase {phase} among: {systems:?}")]
    AmbiguousSystemOrder {
        /// Canonical name of the simulation phase.
        phase: &'static str,
        /// Sorted names of the concurrently ready systems lacking explicit ordering edges.
        systems: Vec<String>,
    },

    /// The transform hierarchy (`Parent` links) contains a cycle.
    #[error(
        "transform hierarchy cycle detected at entity (index={}, generation={})",
        entity.index,
        entity.generation
    )]
    HierarchyCycle {
        /// Entity participating in the detected parent cycle.
        entity: EntityId,
    },

    /// A dynamic rigid body was attached to a parent entity, which violates single-authority physics.
    #[error(
        "dynamic rigid body entity (index={}, generation={}) cannot be parented to entity (index={}, generation={})",
        entity.index,
        entity.generation,
        parent.index,
        parent.generation
    )]
    ParentedDynamicRigidBody {
        /// Dynamic rigid body entity.
        entity: EntityId,
        /// Forbidden parent entity.
        parent: EntityId,
    },

    /// A transform contained invalid values (non-finite components or non-unit quaternion).
    #[error("invalid transform: {reason}")]
    InvalidTransform {
        /// Static description of why the transform was rejected.
        reason: &'static str,
    },

    /// A physics configuration, discriminant, or collider parameter was invalid.
    #[error("invalid physics configuration: {reason}")]
    InvalidPhysicsConfig {
        /// Static description of why the physics configuration was rejected.
        reason: &'static str,
    },

    /// A snapshot pool slot index exceeded the pre-allocated pool capacity.
    #[error("snapshot pool slot {slot} out of bounds (capacity={capacity})")]
    SnapshotPoolOutOfBounds {
        /// Requested pool slot index.
        slot: usize,
        /// Total pre-allocated slot capacity.
        capacity: usize,
    },

    /// A rollback restore targeted a snapshot pool slot that has not been populated.
    #[error("snapshot pool slot {slot} is empty")]
    SnapshotSlotEmpty {
        /// Empty pool slot index.
        slot: usize,
    },

    /// Restoring a snapshot failed because immutable static collider topology did not match.
    #[error("static collider topology mismatch during snapshot restore")]
    StaticTopologyMismatch,

    /// Deterministic snapshot serialization or deserialization failed.
    #[error("simulation serialization error: {reason}")]
    Serialization {
        /// Static description of the serialization failure.
        reason: &'static str,
    },

    /// A declarative UI JSON document failed to parse or serialize.
    #[error("invalid UI JSON: {reason}")]
    InvalidUiJson {
        /// Description of the JSON parse or serialization failure.
        reason: String,
    },

    /// Two nodes in a UI document declared the same unique identifier.
    #[error("duplicate UI node id '{id}'")]
    DuplicateUiNodeId {
        /// Duplicate node identifier.
        id: String,
    },

    /// An operation or focus neighbor referenced a UI node identifier that does not exist.
    #[error("unknown UI node id '{id}'")]
    UnknownUiNodeId {
        /// Missing node identifier.
        id: String,
    },

    /// A UI style, text specification, or viewport parameter was invalid.
    #[error("invalid UI style: {reason}")]
    InvalidUiStyle {
        /// Static description of why the UI style or parameter was rejected.
        reason: &'static str,
    },

    /// A UI hierarchy exceeded the maximum supported nesting depth.
    #[error("UI hierarchy depth exceeded maximum of {max_depth}")]
    UiDepthExceeded {
        /// Maximum permitted hierarchy depth.
        max_depth: usize,
    },

    /// An input mapping or configuration parameter was invalid.
    #[error("invalid input configuration: {reason}")]
    InvalidInputConfig {
        /// Static description of why the input configuration was rejected.
        reason: &'static str,
    },

    /// An asset identifier failed pure lexical normalization or validation.
    #[error("invalid asset id '{id}': {reason}")]
    InvalidAssetId {
        /// Offending asset identifier string.
        id: String,
        /// Static description of why the asset identifier was rejected.
        reason: &'static str,
    },

    /// An animation clip, skeleton, or library definition failed validation.
    #[error("invalid animation configuration: {reason}")]
    InvalidAnimation {
        /// Description of why the animation asset or configuration was rejected.
        reason: String,
    },

    /// A navigation grid, navmesh, or query configuration parameter was invalid.
    #[error("invalid navigation configuration: {reason}")]
    InvalidNavigationConfig {
        /// Static description of why the navigation configuration was rejected.
        reason: &'static str,
    },
}

impl SimError {
    /// Returns a stable uppercase snake-case machine-readable error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Core(_) => "SIM_CORE_ERROR",
            Self::Ecs(_) => "SIM_ECS_ERROR",
            Self::DuplicateSystem { .. } => "SIM_DUPLICATE_SYSTEM",
            Self::UnknownSystemDependency { .. } => "SIM_UNKNOWN_SYSTEM_DEPENDENCY",
            Self::ScheduleCycle { .. } => "SIM_SCHEDULE_CYCLE",
            Self::AmbiguousSystemOrder { .. } => "SIM_AMBIGUOUS_SYSTEM_ORDER",
            Self::HierarchyCycle { .. } => "SIM_HIERARCHY_CYCLE",
            Self::ParentedDynamicRigidBody { .. } => "SIM_PARENTED_DYNAMIC_RIGID_BODY",
            Self::InvalidTransform { .. } => "SIM_INVALID_TRANSFORM",
            Self::InvalidPhysicsConfig { .. } => "SIM_INVALID_PHYSICS_CONFIG",
            Self::SnapshotPoolOutOfBounds { .. } => "SIM_SNAPSHOT_POOL_OUT_OF_BOUNDS",
            Self::SnapshotSlotEmpty { .. } => "SIM_SNAPSHOT_SLOT_EMPTY",
            Self::StaticTopologyMismatch => "SIM_STATIC_TOPOLOGY_MISMATCH",
            Self::Serialization { .. } => "SIM_SERIALIZATION_ERROR",
            Self::InvalidUiJson { .. } => "SIM_INVALID_UI_JSON",
            Self::DuplicateUiNodeId { .. } => "SIM_DUPLICATE_UI_NODE_ID",
            Self::UnknownUiNodeId { .. } => "SIM_UNKNOWN_UI_NODE_ID",
            Self::InvalidUiStyle { .. } => "SIM_INVALID_UI_STYLE",
            Self::UiDepthExceeded { .. } => "SIM_UI_DEPTH_EXCEEDED",
            Self::InvalidInputConfig { .. } => "SIM_INVALID_INPUT_CONFIG",
            Self::InvalidAssetId { .. } => "SIM_INVALID_ASSET_ID",
            Self::InvalidAnimation { .. } => "SIM_INVALID_ANIMATION",
            Self::InvalidNavigationConfig { .. } => "SIM_INVALID_NAVIGATION_CONFIG",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes_are_stable_and_distinct() {
        let e = EntityId {
            index: 1,
            generation: 1,
        };
        let cases: &[(SimError, &str)] = &[
            (
                SimError::Core(CoreError::TickOverflow { tick: 1 }),
                "SIM_CORE_ERROR",
            ),
            (SimError::Ecs(EcsError::RegistrySealed), "SIM_ECS_ERROR"),
            (
                SimError::DuplicateSystem {
                    phase: "InputIngest",
                    name: "a".to_owned(),
                },
                "SIM_DUPLICATE_SYSTEM",
            ),
            (
                SimError::UnknownSystemDependency {
                    phase: "InputIngest",
                    system: "a".to_owned(),
                    dependency: "b".to_owned(),
                },
                "SIM_UNKNOWN_SYSTEM_DEPENDENCY",
            ),
            (
                SimError::ScheduleCycle {
                    phase: "InputIngest",
                    remaining: vec!["a".to_owned()],
                },
                "SIM_SCHEDULE_CYCLE",
            ),
            (
                SimError::AmbiguousSystemOrder {
                    phase: "InputIngest",
                    systems: vec!["a".to_owned(), "b".to_owned()],
                },
                "SIM_AMBIGUOUS_SYSTEM_ORDER",
            ),
            (
                SimError::HierarchyCycle { entity: e },
                "SIM_HIERARCHY_CYCLE",
            ),
            (
                SimError::ParentedDynamicRigidBody {
                    entity: e,
                    parent: e,
                },
                "SIM_PARENTED_DYNAMIC_RIGID_BODY",
            ),
            (
                SimError::InvalidTransform { reason: "bad" },
                "SIM_INVALID_TRANSFORM",
            ),
            (
                SimError::InvalidPhysicsConfig { reason: "bad" },
                "SIM_INVALID_PHYSICS_CONFIG",
            ),
            (
                SimError::SnapshotPoolOutOfBounds {
                    slot: 4,
                    capacity: 4,
                },
                "SIM_SNAPSHOT_POOL_OUT_OF_BOUNDS",
            ),
            (
                SimError::SnapshotSlotEmpty { slot: 0 },
                "SIM_SNAPSHOT_SLOT_EMPTY",
            ),
            (
                SimError::StaticTopologyMismatch,
                "SIM_STATIC_TOPOLOGY_MISMATCH",
            ),
            (
                SimError::Serialization { reason: "bad" },
                "SIM_SERIALIZATION_ERROR",
            ),
            (
                SimError::InvalidUiJson {
                    reason: "syntax".to_owned(),
                },
                "SIM_INVALID_UI_JSON",
            ),
            (
                SimError::DuplicateUiNodeId {
                    id: "btn".to_owned(),
                },
                "SIM_DUPLICATE_UI_NODE_ID",
            ),
            (
                SimError::UnknownUiNodeId {
                    id: "missing".to_owned(),
                },
                "SIM_UNKNOWN_UI_NODE_ID",
            ),
            (
                SimError::InvalidUiStyle { reason: "nan" },
                "SIM_INVALID_UI_STYLE",
            ),
            (
                SimError::UiDepthExceeded { max_depth: 64 },
                "SIM_UI_DEPTH_EXCEEDED",
            ),
            (
                SimError::InvalidInputConfig { reason: "bad" },
                "SIM_INVALID_INPUT_CONFIG",
            ),
            (
                SimError::InvalidAssetId {
                    id: "../bad".to_owned(),
                    reason: "traversal",
                },
                "SIM_INVALID_ASSET_ID",
            ),
            (
                SimError::InvalidAnimation {
                    reason: "cycle".to_owned(),
                },
                "SIM_INVALID_ANIMATION",
            ),
            (
                SimError::InvalidNavigationConfig { reason: "bad" },
                "SIM_INVALID_NAVIGATION_CONFIG",
            ),
        ];

        let mut seen = std::collections::BTreeSet::new();
        for (err, expected) in cases {
            assert_eq!(err.code(), *expected);
            assert!(
                seen.insert(err.code()),
                "duplicate error code: {}",
                err.code()
            );
            assert!(!err.to_string().is_empty());
        }
    }
}
