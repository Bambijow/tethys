//! Two-phase sealed, zero-`TypeId` component registration and layout validation.

use std::collections::{BTreeMap, btree_map};

use crate::error::{EcsError, EcsResult};

/// Maximum numeric identifier reserved for statically assigned native components (`0..=1023`).
pub const NATIVE_COMPONENT_ID_MAX: u16 = 1023;

/// First numeric identifier assigned to lexicographically sealed gameplay components (`1024..`).
pub const GAMEPLAY_COMPONENT_ID_MIN: u16 = 1024;

/// Maximum supported byte alignment for a component stored in a 16-byte-aligned [`crate::Page4K`].
pub const MAX_COMPONENT_ALIGN: usize = 16;

/// Maximum supported byte size for a single component (one 4 KiB page).
pub const MAX_COMPONENT_SIZE: usize = 4096;

/// Stable, deterministic 16-bit component identifier.
///
/// Identifiers `0..=1023` are reserved for native engine components registered via
/// [`ComponentRegistry::register_native`]; identifiers `1024..` are deterministically
/// assigned in lexicographic name order during [`ComponentRegistry::seal`].
#[repr(transparent)]
#[derive(
    Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct ComponentId(pub u16);

const _: () = {
    assert!(core::mem::size_of::<ComponentId>() == 2);
    assert!(core::mem::align_of::<ComponentId>() == 2);
};

/// Marker trait for statically typed native simulation components.
///
/// Native components carry a fixed [`ComponentId`] in `0..=1023` and a canonical name,
/// avoiding any dependence on non-deterministic `std::any::TypeId` values.
pub trait SimComponent: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static {
    /// Fixed native component identifier (`<= NATIVE_COMPONENT_ID_MAX`).
    const COMPONENT_ID: ComponentId;

    /// Canonical component name.
    const NAME: &'static str;
}

/// Metadata describing a registered component's identifier, name, and memory layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComponentDescriptor {
    /// Assigned component identifier.
    pub id: ComponentId,
    /// Canonical component name.
    pub name: String,
    /// Byte size of one component instance (`0..=MAX_COMPONENT_SIZE`).
    pub size: usize,
    /// Byte alignment of one component instance (power of two, `1..=MAX_COMPONENT_ALIGN`).
    pub align: usize,
}

/// Validates that a component's `(size, align)` pair is compatible with 16-byte-aligned 4 KiB pages.
///
/// Enforces:
/// - `align` is a power of two and `<= MAX_COMPONENT_ALIGN` (`16`).
/// - `size <= MAX_COMPONENT_SIZE` (`4096`).
/// - `size == 0 || size % align == 0`.
pub fn validate_component_layout(name: &str, size: usize, align: usize) -> EcsResult<()> {
    if !align.is_power_of_two() {
        return Err(EcsError::InvalidComponentLayout {
            name: name.to_owned(),
            size,
            align,
            reason: "alignment must be a power of two",
        });
    }
    if align > MAX_COMPONENT_ALIGN {
        return Err(EcsError::InvalidComponentLayout {
            name: name.to_owned(),
            size,
            align,
            reason: "alignment exceeds MAX_COMPONENT_ALIGN (16)",
        });
    }
    if size > MAX_COMPONENT_SIZE {
        return Err(EcsError::InvalidComponentLayout {
            name: name.to_owned(),
            size,
            align,
            reason: "size exceeds MAX_COMPONENT_SIZE (4096)",
        });
    }
    if size != 0 && size % align != 0 {
        return Err(EcsError::InvalidComponentLayout {
            name: name.to_owned(),
            size,
            align,
            reason: "non-zero size must be a multiple of alignment",
        });
    }
    Ok(())
}

/// Two-phase sealed registry mapping deterministic [`ComponentId`]s and names to layouts.
///
/// Phase 1 (unsealed): register native components (`0..=1023`) and stage gameplay components
/// by name and `(size, align)` in any order.
/// Phase 2 (sealed via [`ComponentRegistry::seal`]): staged gameplay components are sorted
/// lexicographically by name and assigned contiguous IDs starting at `1024`. Further
/// registration attempts fail with [`EcsError::RegistrySealed`].
#[derive(Debug, Clone, Default)]
pub struct ComponentRegistry {
    by_id: BTreeMap<ComponentId, ComponentDescriptor>,
    by_name: BTreeMap<String, ComponentId>,
    staged_gameplay: BTreeMap<String, (usize, usize)>,
    sealed: bool,
}

impl ComponentRegistry {
    /// Creates a new unsealed [`ComponentRegistry`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a statically typed native [`SimComponent`] in the `0..=1023` ID range.
    pub fn register_native<T: SimComponent>(&mut self) -> EcsResult<ComponentDescriptor> {
        self.register_native_raw(
            T::COMPONENT_ID,
            T::NAME,
            core::mem::size_of::<T>(),
            core::mem::align_of::<T>(),
        )
    }

    /// Registers a native component by explicit [`ComponentId`], name, size, and alignment.
    pub fn register_native_raw(
        &mut self,
        id: ComponentId,
        name: impl Into<String>,
        size: usize,
        align: usize,
    ) -> EcsResult<ComponentDescriptor> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }

        let name = name.into();
        if id.0 > NATIVE_COMPONENT_ID_MAX {
            return Err(EcsError::InvalidComponentLayout {
                name,
                size,
                align,
                reason: "native component id exceeds NATIVE_COMPONENT_ID_MAX (1023)",
            });
        }

        validate_component_layout(&name, size, align)?;

        if self.by_id.contains_key(&id)
            || self.by_name.contains_key(&name)
            || self.staged_gameplay.contains_key(&name)
        {
            return Err(EcsError::DuplicateRegistration {
                kind: "component",
                name,
                id: Some(id.0),
            });
        }

        let desc = ComponentDescriptor {
            id,
            name: name.clone(),
            size,
            align,
        };
        self.by_id.insert(id, desc.clone());
        self.by_name.insert(name, id);
        Ok(desc)
    }

    /// Stages a gameplay component for deterministic ID assignment during [`Self::seal`].
    pub fn stage_gameplay(
        &mut self,
        name: impl Into<String>,
        size: usize,
        align: usize,
    ) -> EcsResult<()> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }

        let name = name.into();
        validate_component_layout(&name, size, align)?;

        if self.by_name.contains_key(&name) || self.staged_gameplay.contains_key(&name) {
            return Err(EcsError::DuplicateRegistration {
                kind: "component",
                name,
                id: None,
            });
        }

        self.staged_gameplay.insert(name, (size, align));
        Ok(())
    }

    /// Seals the registry, assigning deterministic IDs (`1024..`) to all staged gameplay
    /// components in lexicographic name order.
    ///
    /// Calling `seal` on an already sealed registry is idempotent and returns `Ok(())`.
    pub fn seal(&mut self) -> EcsResult<()> {
        if self.sealed {
            return Ok(());
        }

        let gameplay_count = self.staged_gameplay.len();
        if usize::from(GAMEPLAY_COMPONENT_ID_MIN) + gameplay_count > 65_536 {
            return Err(EcsError::InvalidComponentLayout {
                name: String::new(),
                size: 0,
                align: 1,
                reason: "staged gameplay components exceed u16 component id space",
            });
        }

        let staged = core::mem::take(&mut self.staged_gameplay);
        for (idx, (name, (size, align))) in staged.into_iter().enumerate() {
            let id = ComponentId((usize::from(GAMEPLAY_COMPONENT_ID_MIN) + idx) as u16);
            let desc = ComponentDescriptor {
                id,
                name: name.clone(),
                size,
                align,
            };
            self.by_id.insert(id, desc);
            self.by_name.insert(name, id);
        }

        self.sealed = true;
        Ok(())
    }

    /// Returns `true` once [`Self::seal`] has succeeded.
    pub fn is_sealed(&self) -> bool {
        self.sealed
    }

    /// Looks up a registered component descriptor by [`ComponentId`].
    pub fn get(&self, id: ComponentId) -> Option<&ComponentDescriptor> {
        self.by_id.get(&id)
    }

    /// Looks up a registered [`ComponentId`] by canonical name.
    pub fn id_by_name(&self, name: &str) -> Option<ComponentId> {
        self.by_name.get(name).copied()
    }

    /// Iterates over all registered [`ComponentDescriptor`]s in ascending [`ComponentId`] order.
    pub fn iter(&self) -> btree_map::Values<'_, ComponentId, ComponentDescriptor> {
        self.by_id.values()
    }

    /// Returns the number of registered components (excluding unsealed staged gameplay entries).
    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    /// Returns `true` if no components are registered.
    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    /// Verifies that `id` is registered and has the exact `(size, align)` layout.
    pub fn verify_layout(&self, id: ComponentId, size: usize, align: usize) -> EcsResult<()> {
        let desc = self
            .by_id
            .get(&id)
            .ok_or(EcsError::UnregisteredComponent { id: id.0 })?;
        if desc.size != size || desc.align != align {
            return Err(EcsError::ComponentLayoutMismatch {
                id: id.0,
                expected_size: desc.size,
                expected_align: desc.align,
                actual_size: size,
                actual_align: align,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Position {
        x: i32,
        y: i32,
    }

    impl SimComponent for Position {
        const COMPONENT_ID: ComponentId = ComponentId(0);
        const NAME: &'static str = "Position";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Marker;

    impl SimComponent for Marker {
        const COMPONENT_ID: ComponentId = ComponentId(1023);
        const NAME: &'static str = "Marker";
    }

    #[test]
    fn two_phase_seal_assigns_lexicographic_gameplay_ids() {
        let mut reg = ComponentRegistry::new();
        assert!(!reg.is_sealed());

        let pos = reg.register_native::<Position>().unwrap();
        assert_eq!(pos.id, ComponentId(0));
        assert_eq!(pos.size, 8);
        assert_eq!(pos.align, 4);

        let marker = reg.register_native::<Marker>().unwrap();
        assert_eq!(marker.id, ComponentId(1023));
        assert_eq!(marker.size, 0);
        assert_eq!(marker.align, 1);

        // Stage gameplay components out of lexicographic order.
        reg.stage_gameplay("Zebra", 16, 8).unwrap();
        reg.stage_gameplay("Alpha", 4, 4).unwrap();
        reg.stage_gameplay("Middle", 24, 8).unwrap();

        reg.seal().unwrap();
        assert!(reg.is_sealed());
        // Idempotent second seal.
        reg.seal().unwrap();

        assert_eq!(reg.id_by_name("Alpha"), Some(ComponentId(1024)));
        assert_eq!(reg.id_by_name("Middle"), Some(ComponentId(1025)));
        assert_eq!(reg.id_by_name("Zebra"), Some(ComponentId(1026)));

        let ids: Vec<u16> = reg.iter().map(|d| d.id.0).collect();
        assert_eq!(ids, vec![0, 1023, 1024, 1025, 1026]);
        assert_eq!(reg.len(), 5);
    }

    #[test]
    fn registry_rejects_mutations_after_seal() {
        let mut reg = ComponentRegistry::new();
        reg.seal().unwrap();

        assert_eq!(
            reg.register_native::<Position>().unwrap_err(),
            EcsError::RegistrySealed
        );
        assert_eq!(
            reg.register_native_raw(ComponentId(1), "Vel", 8, 4)
                .unwrap_err(),
            EcsError::RegistrySealed
        );
        assert_eq!(
            reg.stage_gameplay("Health", 4, 4).unwrap_err(),
            EcsError::RegistrySealed
        );
    }

    #[test]
    fn registry_rejects_duplicates_and_invalid_layouts() {
        let mut reg = ComponentRegistry::new();
        reg.register_native::<Position>().unwrap();
        reg.stage_gameplay("Health", 4, 4).unwrap();

        // Duplicate native ID.
        let err = reg
            .register_native_raw(ComponentId(0), "Other", 4, 4)
            .unwrap_err();
        assert_eq!(err.code(), "ECS_DUPLICATE_REGISTRATION");

        // Duplicate native name.
        let err = reg
            .register_native_raw(ComponentId(2), "Position", 8, 4)
            .unwrap_err();
        assert_eq!(err.code(), "ECS_DUPLICATE_REGISTRATION");

        // Native name colliding with staged gameplay name.
        let err = reg
            .register_native_raw(ComponentId(3), "Health", 4, 4)
            .unwrap_err();
        assert_eq!(err.code(), "ECS_DUPLICATE_REGISTRATION");

        // Duplicate gameplay name (against native and against staged).
        assert_eq!(
            reg.stage_gameplay("Position", 8, 4).unwrap_err().code(),
            "ECS_DUPLICATE_REGISTRATION"
        );
        assert_eq!(
            reg.stage_gameplay("Health", 4, 4).unwrap_err().code(),
            "ECS_DUPLICATE_REGISTRATION"
        );

        // Native ID > 1023.
        assert_eq!(
            reg.register_native_raw(ComponentId(1024), "BadNative", 4, 4)
                .unwrap_err()
                .code(),
            "ECS_INVALID_COMPONENT_LAYOUT"
        );

        // Invalid layouts: align > 16, size > 4096, non-power-of-two align, size % align != 0.
        assert_eq!(
            validate_component_layout("TooAligned", 32, 32)
                .unwrap_err()
                .code(),
            "ECS_INVALID_COMPONENT_LAYOUT"
        );
        assert_eq!(
            validate_component_layout("TooLarge", 4097, 1)
                .unwrap_err()
                .code(),
            "ECS_INVALID_COMPONENT_LAYOUT"
        );
        assert_eq!(
            validate_component_layout("NonPow2", 12, 3)
                .unwrap_err()
                .code(),
            "ECS_INVALID_COMPONENT_LAYOUT"
        );
        assert_eq!(
            validate_component_layout("UnalignedSize", 10, 4)
                .unwrap_err()
                .code(),
            "ECS_INVALID_COMPONENT_LAYOUT"
        );
    }

    #[test]
    fn verify_layout_checks_registration_and_exact_layout() {
        let mut reg = ComponentRegistry::new();
        reg.register_native::<Position>().unwrap();
        reg.seal().unwrap();

        reg.verify_layout(ComponentId(0), 8, 4).unwrap();

        let mismatch = reg.verify_layout(ComponentId(0), 16, 4).unwrap_err();
        assert_eq!(
            mismatch,
            EcsError::ComponentLayoutMismatch {
                id: 0,
                expected_size: 8,
                expected_align: 4,
                actual_size: 16,
                actual_align: 4,
            }
        );
        assert_eq!(mismatch.code(), "ECS_COMPONENT_LAYOUT_MISMATCH");

        let missing = reg.verify_layout(ComponentId(99), 4, 4).unwrap_err();
        assert_eq!(missing, EcsError::UnregisteredComponent { id: 99 });
        assert_eq!(missing.code(), "ECS_UNREGISTERED_COMPONENT");
    }
}
