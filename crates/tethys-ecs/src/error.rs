//! Structured error types for `tethys-ecs`.

use core::fmt;

/// Convenience result alias for fallible `tethys-ecs` operations.
pub type EcsResult<T> = Result<T, EcsError>;

/// Structured errors returned by `tethys-ecs` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EcsError {
    /// A component's size, alignment, or identifier violated layout constraints.
    InvalidComponentLayout {
        /// Human-readable component or buffer name.
        name: String,
        /// Declared byte size.
        size: usize,
        /// Declared byte alignment.
        align: usize,
        /// Static explanation of why the layout was rejected.
        reason: &'static str,
    },

    /// Attempted to mutate a registry after it has been sealed.
    RegistrySealed,

    /// Attempted to perform a post-seal operation before sealing the registry.
    RegistryNotSealed,

    /// Attempted to register a duplicate identifier or name.
    DuplicateRegistration {
        /// Category of registration (for example, `"component"`, `"resource"`, or `"event"`).
        kind: &'static str,
        /// Conflicting name.
        name: String,
        /// Optional conflicting numeric identifier.
        id: Option<u16>,
    },

    /// Referenced a component identifier that is not registered.
    UnregisteredComponent {
        /// Unregistered component identifier.
        id: u16,
    },

    /// Accessed a registered component with a mismatched size or alignment.
    ComponentLayoutMismatch {
        /// Component identifier whose layout did not match.
        id: u16,
        /// Registered byte size.
        expected_size: usize,
        /// Registered byte alignment.
        expected_align: usize,
        /// Requested byte size.
        actual_size: usize,
        /// Requested byte alignment.
        actual_align: usize,
    },

    /// Attempted to borrow the same component column mutably more than once simultaneously.
    AliasedComponentBorrow {
        /// Component identifier that was borrowed incompatibly.
        id: u16,
    },

    /// Referenced an entity that is not currently alive or has a stale generation.
    StaleEntity {
        /// Entity slot index.
        index: u32,
        /// Entity generation counter.
        generation: u32,
    },

    /// Attempted to bind a stable name that is already assigned to another entity.
    DuplicateStableName {
        /// Conflicting stable name.
        name: String,
    },

    /// Referenced a resource identifier that is not registered.
    UnregisteredResource {
        /// Unregistered resource identifier.
        id: u16,
    },

    /// Accessed a registered resource with a mismatched size or alignment.
    ResourceLayoutMismatch {
        /// Resource identifier whose layout did not match.
        id: u16,
        /// Registered byte size.
        expected_size: usize,
        /// Registered byte alignment.
        expected_align: usize,
        /// Requested byte size.
        actual_size: usize,
        /// Requested byte alignment.
        actual_align: usize,
    },

    /// Referenced an event identifier that is not registered.
    UnregisteredEvent {
        /// Unregistered event identifier.
        id: u16,
    },

    /// Accessed a registered event with a mismatched size or alignment.
    EventLayoutMismatch {
        /// Event identifier whose layout did not match.
        id: u16,
        /// Registered byte size.
        expected_size: usize,
        /// Registered byte alignment.
        expected_align: usize,
        /// Requested byte size.
        actual_size: usize,
        /// Requested byte alignment.
        actual_align: usize,
    },

    /// A serialized snapshot failed structural or integrity validation.
    SnapshotCorrupt {
        /// Static explanation of why the snapshot was rejected.
        reason: &'static str,
    },
}

impl EcsError {
    /// Returns a stable uppercase snake-case machine-readable error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidComponentLayout { .. } => "ECS_INVALID_COMPONENT_LAYOUT",
            Self::RegistrySealed => "ECS_REGISTRY_SEALED",
            Self::RegistryNotSealed => "ECS_REGISTRY_NOT_SEALED",
            Self::DuplicateRegistration { .. } => "ECS_DUPLICATE_REGISTRATION",
            Self::UnregisteredComponent { .. } => "ECS_UNREGISTERED_COMPONENT",
            Self::ComponentLayoutMismatch { .. } => "ECS_COMPONENT_LAYOUT_MISMATCH",
            Self::AliasedComponentBorrow { .. } => "ECS_ALIASED_COMPONENT_BORROW",
            Self::StaleEntity { .. } => "ECS_STALE_ENTITY",
            Self::DuplicateStableName { .. } => "ECS_DUPLICATE_STABLE_NAME",
            Self::UnregisteredResource { .. } => "ECS_UNREGISTERED_RESOURCE",
            Self::ResourceLayoutMismatch { .. } => "ECS_RESOURCE_LAYOUT_MISMATCH",
            Self::UnregisteredEvent { .. } => "ECS_UNREGISTERED_EVENT",
            Self::EventLayoutMismatch { .. } => "ECS_EVENT_LAYOUT_MISMATCH",
            Self::SnapshotCorrupt { .. } => "ECS_SNAPSHOT_CORRUPT",
        }
    }
}

impl fmt::Display for EcsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidComponentLayout {
                name,
                size,
                align,
                reason,
            } => write!(
                f,
                "invalid component layout for '{name}' (size={size}, align={align}): {reason}"
            ),
            Self::RegistrySealed => write!(f, "registry is already sealed and cannot be modified"),
            Self::RegistryNotSealed => {
                write!(
                    f,
                    "registry must be sealed before performing this operation"
                )
            }
            Self::DuplicateRegistration { kind, name, id } => match id {
                Some(id) => write!(f, "duplicate {kind} registration for '{name}' (id={id})"),
                None => write!(f, "duplicate {kind} registration for '{name}'"),
            },
            Self::UnregisteredComponent { id } => {
                write!(f, "component id {id} is not registered")
            }
            Self::ComponentLayoutMismatch {
                id,
                expected_size,
                expected_align,
                actual_size,
                actual_align,
            } => write!(
                f,
                "component id {id} layout mismatch: expected (size={expected_size}, align={expected_align}), got (size={actual_size}, align={actual_align})"
            ),
            Self::AliasedComponentBorrow { id } => {
                write!(f, "aliased mutable borrow of component id {id}")
            }
            Self::StaleEntity { index, generation } => {
                write!(
                    f,
                    "stale or dead entity (index={index}, generation={generation})"
                )
            }
            Self::DuplicateStableName { name } => {
                write!(
                    f,
                    "stable name '{name}' is already assigned to another entity"
                )
            }
            Self::UnregisteredResource { id } => {
                write!(f, "resource id {id} is not registered")
            }
            Self::ResourceLayoutMismatch {
                id,
                expected_size,
                expected_align,
                actual_size,
                actual_align,
            } => write!(
                f,
                "resource id {id} layout mismatch: expected (size={expected_size}, align={expected_align}), got (size={actual_size}, align={actual_align})"
            ),
            Self::UnregisteredEvent { id } => {
                write!(f, "event id {id} is not registered")
            }
            Self::EventLayoutMismatch {
                id,
                expected_size,
                expected_align,
                actual_size,
                actual_align,
            } => write!(
                f,
                "event id {id} layout mismatch: expected (size={expected_size}, align={expected_align}), got (size={actual_size}, align={actual_align})"
            ),
            Self::SnapshotCorrupt { reason } => {
                write!(f, "corrupt ECS snapshot: {reason}")
            }
        }
    }
}

impl std::error::Error for EcsError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_not_sealed_has_expected_code_and_distinct_display() {
        let err = EcsError::RegistryNotSealed;
        assert_eq!(err.code(), "ECS_REGISTRY_NOT_SEALED");
        assert!(!err.to_string().is_empty());
        assert_ne!(err.code(), EcsError::RegistrySealed.code());
        assert_ne!(err.to_string(), EcsError::RegistrySealed.to_string());
    }
}
