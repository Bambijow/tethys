//! Sealed, zero-`TypeId` singleton simulation resources and snapshotable storage.

use core::any::Any;
use core::fmt;
use std::collections::BTreeMap;

use tethys_core::StateHash;

use crate::error::{EcsError, EcsResult};

/// Maximum numeric identifier reserved for statically assigned native resources (`0..=1023`).
pub const NATIVE_RESOURCE_ID_MAX: u16 = 1023;

/// First numeric identifier assigned to lexicographically sealed gameplay resources (`1024..`).
pub const GAMEPLAY_RESOURCE_ID_MIN: u16 = 1024;

/// Stable, deterministic 16-bit resource identifier.
///
/// Identifiers `0..=1023` are reserved for native engine resources registered via
/// [`ResourceStore::register_native`]; identifiers `1024..` are deterministically
/// assigned in lexicographic name order during [`ResourceStore::seal`].
#[repr(transparent)]
#[derive(
    Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct ResourceId(pub u16);

const _: () = {
    assert!(core::mem::size_of::<ResourceId>() == 2);
    assert!(core::mem::align_of::<ResourceId>() == 2);
};

/// Streaming byte destination for zero-allocation snapshot encoding and canonical hashing.
pub trait ByteSink {
    /// Appends `bytes` to this sink without heap allocation.
    fn write_bytes(&mut self, bytes: &[u8]) -> EcsResult<()>;
}

/// Zero-allocation [`ByteSink`] writing sequentially into a caller-provided mutable byte slice.
#[derive(Debug)]
pub struct SliceByteSink<'a> {
    buf: &'a mut [u8],
    written: usize,
}

impl<'a> SliceByteSink<'a> {
    /// Creates a new [`SliceByteSink`] over `buf` starting at offset `0`.
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, written: 0 }
    }

    /// Returns the total number of bytes written so far.
    pub fn bytes_written(&self) -> usize {
        self.written
    }

    /// Returns the number of remaining writable bytes in the backing slice.
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.written
    }
}

impl ByteSink for SliceByteSink<'_> {
    fn write_bytes(&mut self, bytes: &[u8]) -> EcsResult<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if bytes.len() > self.remaining() {
            return Err(EcsError::SnapshotCorrupt {
                reason: "output buffer too small for snapshot stream",
            });
        }
        let end = self.written + bytes.len();
        self.buf[self.written..end].copy_from_slice(bytes);
        self.written = end;
        Ok(())
    }
}

/// Canonical streaming BLAKE3 hasher implementing [`ByteSink`] without per-chunk length prefixing.
///
/// Callers write explicit length prefixes once before streaming arbitrary payload chunks directly
/// into `blake3::Hasher`, guaranteeing zero allocations and zero intermediate copies for payloads
/// of any size.
pub(crate) struct CanonicalHasher {
    inner: blake3::Hasher,
}

impl CanonicalHasher {
    pub(crate) fn new() -> Self {
        Self {
            inner: blake3::Hasher::new(),
        }
    }

    pub(crate) fn update_raw(&mut self, bytes: &[u8]) {
        self.inner.update(bytes);
    }

    pub(crate) fn update_bool(&mut self, v: bool) {
        self.inner.update(&[u8::from(v)]);
    }

    pub(crate) fn update_u16(&mut self, v: u16) {
        self.inner.update(&v.to_le_bytes());
    }

    pub(crate) fn update_u32(&mut self, v: u32) {
        self.inner.update(&v.to_le_bytes());
    }

    pub(crate) fn update_u64(&mut self, v: u64) {
        self.inner.update(&v.to_le_bytes());
    }

    pub(crate) fn update_u128(&mut self, v: u128) {
        self.inner.update(&v.to_le_bytes());
    }

    pub(crate) fn update_len_prefixed_bytes(&mut self, bytes: &[u8]) {
        self.update_u64(bytes.len() as u64);
        self.inner.update(bytes);
    }

    pub(crate) fn update_str(&mut self, s: &str) {
        self.update_len_prefixed_bytes(s.as_bytes());
    }

    pub(crate) fn finalize(&self) -> StateHash {
        StateHash::from_bytes(*self.inner.finalize().as_bytes())
    }

    pub(crate) fn finalize_bytes(&self) -> [u8; 32] {
        *self.inner.finalize().as_bytes()
    }
}

impl ByteSink for CanonicalHasher {
    fn write_bytes(&mut self, bytes: &[u8]) -> EcsResult<()> {
        self.inner.update(bytes);
        Ok(())
    }
}

/// Canonical zero-allocation byte snapshot interface for simulation resources and queues.
pub trait Snapshotable {
    /// Returns the exact number of bytes required to serialize `self`.
    fn snapshot_size(&self) -> usize;

    /// Streams the canonical snapshot bytes of `self` into `sink` without heap allocation,
    /// returning the exact number of bytes written.
    fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize>;

    /// Serializes `self` into `out` without heap allocation, returning the exact number of
    /// bytes written.
    ///
    /// Fails with [`EcsError::SnapshotCorrupt`] if `out.len() < self.snapshot_size()`.
    fn write_snapshot(&self, out: &mut [u8]) -> EcsResult<usize> {
        let mut sink = SliceByteSink::new(out);
        self.write_snapshot_to(&mut sink)
    }

    /// Validates `bytes` without mutating `self` before atomic snapshot commit.
    ///
    /// Returns [`EcsError::SnapshotCorrupt`] if `bytes` is malformed or violates resource
    /// invariants. Implementations with custom payload invariants should override this so
    /// failed [`crate::World::restore_keyframe`] / [`crate::World::apply_delta`] calls remain
    /// atomic.
    fn validate_snapshot(&self, _bytes: &[u8]) -> EcsResult<()> {
        Ok(())
    }

    /// Restores `self` from `bytes`, validating exact byte length and structural invariants.
    ///
    /// Fails with [`EcsError::SnapshotCorrupt`] if `bytes` has an unexpected length or
    /// violates structural invariants.
    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()>;
}

/// Marker trait for statically typed native simulation resources.
///
/// Native resources carry a fixed [`ResourceId`] in `0..=1023` and a canonical name,
/// avoiding any dependence on non-deterministic `std::any::TypeId` values for ordering,
/// hashing, or serialization.
pub trait SimResource: Snapshotable + Send + 'static {
    /// Fixed native resource identifier (`<= NATIVE_RESOURCE_ID_MAX`).
    const RESOURCE_ID: ResourceId;

    /// Canonical resource name.
    const NAME: &'static str;
}

/// Serializes any `Copy + Pod + Zeroable` value into `out` without heap allocation.
///
/// Handles zero-sized types (`size_of::<T>() == 0`) explicitly without calling `bytemuck`
/// byte-cast helpers (which panic on ZSTs).
pub fn snapshot_pod_into<T: Copy + bytemuck::Pod + bytemuck::Zeroable>(
    value: &T,
    out: &mut [u8],
) -> EcsResult<usize> {
    let size = core::mem::size_of::<T>();
    if size == 0 {
        return Ok(0);
    }
    if out.len() < size {
        return Err(EcsError::SnapshotCorrupt {
            reason: "output buffer too small for POD snapshot",
        });
    }
    out[..size].copy_from_slice(bytemuck::bytes_of(value));
    Ok(size)
}

/// Restores any `Copy + Pod + Zeroable` value from an arbitrarily aligned byte slice.
///
/// Handles zero-sized types (`size_of::<T>() == 0`) explicitly and copies non-ZST bytes via
/// [`bytemuck::bytes_of_mut`] so unaligned input slices never panic or trigger UB.
pub fn restore_pod_from<T: Copy + bytemuck::Pod + bytemuck::Zeroable>(
    dst: &mut T,
    bytes: &[u8],
) -> EcsResult<()> {
    let size = core::mem::size_of::<T>();
    if size == 0 {
        if !bytes.is_empty() {
            return Err(EcsError::SnapshotCorrupt {
                reason: "unexpected non-empty snapshot bytes for zero-sized POD value",
            });
        }
        *dst = T::zeroed();
        return Ok(());
    }
    if bytes.len() != size {
        return Err(EcsError::SnapshotCorrupt {
            reason: "POD snapshot byte length mismatch",
        });
    }
    bytemuck::bytes_of_mut(dst).copy_from_slice(bytes);
    Ok(())
}

/// Wrapper providing an alignment-safe and ZST-safe [`Snapshotable`] implementation for any
/// plain-old-data (`bytemuck::Pod`) resource value.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PodResource<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> {
    /// Underlying POD resource value.
    pub value: T,
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> PodResource<T> {
    /// Wraps `value` in a [`PodResource`].
    pub const fn new(value: T) -> Self {
        Self { value }
    }

    /// Returns a shared reference to the inner POD value.
    pub const fn get(&self) -> &T {
        &self.value
    }

    /// Returns a mutable reference to the inner POD value.
    pub fn get_mut(&mut self) -> &mut T {
        &mut self.value
    }

    /// Consumes the wrapper and returns the inner POD value.
    pub const fn into_inner(self) -> T {
        self.value
    }
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> From<T> for PodResource<T> {
    fn from(value: T) -> Self {
        Self { value }
    }
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> Snapshotable for PodResource<T> {
    fn snapshot_size(&self) -> usize {
        core::mem::size_of::<T>()
    }

    fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
        let size = core::mem::size_of::<T>();
        if size == 0 {
            return Ok(0);
        }
        sink.write_bytes(bytemuck::bytes_of(&self.value))?;
        Ok(size)
    }

    fn validate_snapshot(&self, bytes: &[u8]) -> EcsResult<()> {
        let size = core::mem::size_of::<T>();
        if size == 0 {
            if !bytes.is_empty() {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "unexpected non-empty snapshot bytes for zero-sized POD value",
                });
            }
            return Ok(());
        }
        if bytes.len() != size {
            return Err(EcsError::SnapshotCorrupt {
                reason: "POD snapshot byte length mismatch",
            });
        }
        Ok(())
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        restore_pod_from(&mut self.value, bytes)
    }
}

/// Metadata describing a registered resource's identifier, name, and memory layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceDescriptor {
    /// Assigned resource identifier.
    pub id: ResourceId,
    /// Canonical resource name.
    pub name: String,
    /// Byte size of the resource type.
    pub size: usize,
    /// Byte alignment of the resource type.
    pub align: usize,
}

fn validate_resource_layout(name: &str, size: usize, align: usize) -> EcsResult<()> {
    if !align.is_power_of_two() {
        return Err(EcsError::InvalidComponentLayout {
            name: name.to_owned(),
            size,
            align,
            reason: "resource alignment must be a power of two",
        });
    }
    if size != 0 && size % align != 0 {
        return Err(EcsError::InvalidComponentLayout {
            name: name.to_owned(),
            size,
            align,
            reason: "non-zero resource size must be a multiple of alignment",
        });
    }
    Ok(())
}

trait ErasedResource: Snapshotable + Any + Send {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl<T: Snapshotable + Send + 'static> ErasedResource for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

enum ResourceStorage {
    Native(Box<dyn ErasedResource>),
    GameplayPod(Vec<u8>),
}

struct ResourceEntry {
    descriptor: ResourceDescriptor,
    storage: ResourceStorage,
    dirty: bool,
}

/// Two-phase sealed registry and storage for deterministic singleton simulation resources.
///
/// Phase 1 (unsealed): register native [`SimResource`] instances in `0..=1023` and stage
/// gameplay POD resources by name and `(size, align)` in any order.
/// Phase 2 (sealed via [`ResourceStore::seal`]): staged gameplay resources are sorted
/// lexicographically by name, assigned contiguous IDs starting at `1024`, and allocated as
/// zeroed byte buffers. Subsequent registration attempts fail with [`EcsError::RegistrySealed`].
#[derive(Default)]
pub struct ResourceStore {
    entries: BTreeMap<ResourceId, ResourceEntry>,
    by_name: BTreeMap<String, ResourceId>,
    staged_gameplay: BTreeMap<String, (usize, usize)>,
    sealed: bool,
}

impl fmt::Debug for ResourceStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let descriptors: Vec<&ResourceDescriptor> =
            self.entries.values().map(|e| &e.descriptor).collect();
        f.debug_struct("ResourceStore")
            .field("sealed", &self.sealed)
            .field("descriptors", &descriptors)
            .field("staged_gameplay_count", &self.staged_gameplay.len())
            .finish()
    }
}

impl ResourceStore {
    /// Creates a new unsealed [`ResourceStore`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a statically typed native [`SimResource`] in the `0..=1023` ID range with
    /// its initial value.
    pub fn register_native<R: SimResource>(&mut self, initial: R) -> EcsResult<ResourceDescriptor> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }

        let id = R::RESOURCE_ID;
        let name = R::NAME.to_owned();
        let size = core::mem::size_of::<R>();
        let align = core::mem::align_of::<R>();

        if id.0 > NATIVE_RESOURCE_ID_MAX {
            return Err(EcsError::InvalidComponentLayout {
                name,
                size,
                align,
                reason: "native resource id exceeds NATIVE_RESOURCE_ID_MAX (1023)",
            });
        }

        if self.entries.contains_key(&id)
            || self.by_name.contains_key(&name)
            || self.staged_gameplay.contains_key(&name)
        {
            return Err(EcsError::DuplicateRegistration {
                kind: "resource",
                name,
                id: Some(id.0),
            });
        }

        let descriptor = ResourceDescriptor {
            id,
            name: name.clone(),
            size,
            align,
        };
        self.entries.insert(
            id,
            ResourceEntry {
                descriptor: descriptor.clone(),
                storage: ResourceStorage::Native(Box::new(initial)),
                dirty: false,
            },
        );
        self.by_name.insert(name, id);
        Ok(descriptor)
    }

    /// Stages a gameplay POD resource for deterministic ID assignment during [`Self::seal`].
    pub fn stage_gameplay_pod(
        &mut self,
        name: impl Into<String>,
        size: usize,
        align: usize,
    ) -> EcsResult<()> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }

        let name = name.into();
        validate_resource_layout(&name, size, align)?;

        if self.by_name.contains_key(&name) || self.staged_gameplay.contains_key(&name) {
            return Err(EcsError::DuplicateRegistration {
                kind: "resource",
                name,
                id: None,
            });
        }

        self.staged_gameplay.insert(name, (size, align));
        Ok(())
    }

    /// Seals the store, assigning deterministic IDs (`1024..`) to all staged gameplay POD
    /// resources in lexicographic name order and allocating zeroed byte buffers for them.
    ///
    /// Calling `seal` on an already sealed store is idempotent and returns `Ok(())`.
    pub fn seal(&mut self) -> EcsResult<()> {
        if self.sealed {
            return Ok(());
        }

        let gameplay_count = self.staged_gameplay.len();
        if usize::from(GAMEPLAY_RESOURCE_ID_MIN) + gameplay_count > 65_536 {
            return Err(EcsError::InvalidComponentLayout {
                name: String::new(),
                size: 0,
                align: 1,
                reason: "staged gameplay resources exceed u16 resource id space",
            });
        }

        let staged = core::mem::take(&mut self.staged_gameplay);
        for (idx, (name, (size, align))) in staged.into_iter().enumerate() {
            let id = ResourceId((usize::from(GAMEPLAY_RESOURCE_ID_MIN) + idx) as u16);
            let descriptor = ResourceDescriptor {
                id,
                name: name.clone(),
                size,
                align,
            };
            self.entries.insert(
                id,
                ResourceEntry {
                    descriptor,
                    storage: ResourceStorage::GameplayPod(vec![0u8; size]),
                    dirty: false,
                },
            );
            self.by_name.insert(name, id);
        }

        self.sealed = true;
        Ok(())
    }

    /// Returns `true` once [`Self::seal`] has succeeded.
    pub fn is_sealed(&self) -> bool {
        self.sealed
    }

    /// Returns the number of registered resources (excluding unsealed staged gameplay entries).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no resources are registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a registered [`ResourceDescriptor`] by [`ResourceId`].
    pub fn descriptor(&self, id: ResourceId) -> Option<&ResourceDescriptor> {
        self.entries.get(&id).map(|e| &e.descriptor)
    }

    /// Looks up a registered [`ResourceId`] by canonical name.
    pub fn id_by_name(&self, name: &str) -> Option<ResourceId> {
        self.by_name.get(name).copied()
    }

    /// Iterates over all registered [`ResourceDescriptor`]s in ascending [`ResourceId`] order.
    pub fn iter_descriptors(&self) -> impl Iterator<Item = &ResourceDescriptor> {
        self.entries.values().map(|e| &e.descriptor)
    }

    /// Verifies that `id` is registered and has the exact `(size, align)` layout.
    pub fn verify_layout(&self, id: ResourceId, size: usize, align: usize) -> EcsResult<()> {
        let desc = self
            .descriptor(id)
            .ok_or(EcsError::UnregisteredResource { id: id.0 })?;
        if desc.size != size || desc.align != align {
            return Err(EcsError::ResourceLayoutMismatch {
                id: id.0,
                expected_size: desc.size,
                expected_align: desc.align,
                actual_size: size,
                actual_align: align,
            });
        }
        Ok(())
    }

    /// Returns a shared reference to a registered native [`SimResource`], verifying
    /// registration, layout parity, and runtime type safety.
    pub fn get<R: SimResource>(&self) -> EcsResult<&R> {
        let id = R::RESOURCE_ID;
        let actual_size = core::mem::size_of::<R>();
        let actual_align = core::mem::align_of::<R>();
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredResource { id: id.0 })?;
        if entry.descriptor.size != actual_size || entry.descriptor.align != actual_align {
            return Err(EcsError::ResourceLayoutMismatch {
                id: id.0,
                expected_size: entry.descriptor.size,
                expected_align: entry.descriptor.align,
                actual_size,
                actual_align,
            });
        }
        match &entry.storage {
            ResourceStorage::Native(boxed) => {
                boxed
                    .as_any()
                    .downcast_ref::<R>()
                    .ok_or(EcsError::ResourceLayoutMismatch {
                        id: id.0,
                        expected_size: entry.descriptor.size,
                        expected_align: entry.descriptor.align,
                        actual_size,
                        actual_align,
                    })
            }
            ResourceStorage::GameplayPod(_) => Err(EcsError::ResourceLayoutMismatch {
                id: id.0,
                expected_size: entry.descriptor.size,
                expected_align: entry.descriptor.align,
                actual_size,
                actual_align,
            }),
        }
    }

    /// Returns a mutable reference to a registered native [`SimResource`], verifying
    /// registration, layout parity, and runtime type safety, and marking the resource dirty.
    pub fn get_mut<R: SimResource>(&mut self) -> EcsResult<&mut R> {
        let id = R::RESOURCE_ID;
        let actual_size = core::mem::size_of::<R>();
        let actual_align = core::mem::align_of::<R>();
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(EcsError::UnregisteredResource { id: id.0 })?;
        if entry.descriptor.size != actual_size || entry.descriptor.align != actual_align {
            return Err(EcsError::ResourceLayoutMismatch {
                id: id.0,
                expected_size: entry.descriptor.size,
                expected_align: entry.descriptor.align,
                actual_size,
                actual_align,
            });
        }
        let expected_size = entry.descriptor.size;
        let expected_align = entry.descriptor.align;
        match &mut entry.storage {
            ResourceStorage::Native(boxed) => {
                if let Some(typed) = boxed.as_any_mut().downcast_mut::<R>() {
                    entry.dirty = true;
                    Ok(typed)
                } else {
                    Err(EcsError::ResourceLayoutMismatch {
                        id: id.0,
                        expected_size,
                        expected_align,
                        actual_size,
                        actual_align,
                    })
                }
            }
            ResourceStorage::GameplayPod(_) => Err(EcsError::ResourceLayoutMismatch {
                id: id.0,
                expected_size,
                expected_align,
                actual_size,
                actual_align,
            }),
        }
    }

    /// Returns a shared raw byte slice for a sealed gameplay POD resource (`1024..`).
    pub fn get_raw(&self, id: ResourceId) -> EcsResult<&[u8]> {
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredResource { id: id.0 })?;
        match &entry.storage {
            ResourceStorage::GameplayPod(bytes) => Ok(bytes.as_slice()),
            ResourceStorage::Native(_) => Err(EcsError::SnapshotCorrupt {
                reason: "raw byte access is only supported for gameplay POD resources",
            }),
        }
    }

    /// Returns a mutable raw byte slice for a sealed gameplay POD resource (`1024..`),
    /// marking the resource dirty.
    pub fn get_raw_mut(&mut self, id: ResourceId) -> EcsResult<&mut [u8]> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(EcsError::UnregisteredResource { id: id.0 })?;
        match &mut entry.storage {
            ResourceStorage::GameplayPod(bytes) => {
                entry.dirty = true;
                Ok(bytes.as_mut_slice())
            }
            ResourceStorage::Native(_) => Err(EcsError::SnapshotCorrupt {
                reason: "raw byte access is only supported for gameplay POD resources",
            }),
        }
    }

    /// Returns `true` if the resource identified by `id` is registered and marked dirty.
    pub fn is_dirty(&self, id: ResourceId) -> bool {
        self.entries.get(&id).is_some_and(|e| e.dirty)
    }

    /// Returns `true` if any registered resource is marked dirty.
    pub fn any_dirty(&self) -> bool {
        self.entries.values().any(|e| e.dirty)
    }

    /// Iterates over all registered [`ResourceId`]s in ascending deterministic order without
    /// allocation.
    pub fn iter_ids(&self) -> impl Iterator<Item = ResourceId> + '_ {
        self.entries.keys().copied()
    }

    /// Iterates over all dirty [`ResourceId`]s in ascending deterministic order without allocation.
    pub fn iter_dirty_ids(&self) -> impl Iterator<Item = ResourceId> + '_ {
        self.entries
            .iter()
            .filter_map(|(&id, entry)| entry.dirty.then_some(id))
    }

    /// Returns all dirty [`ResourceId`]s in ascending deterministic order.
    pub fn dirty_ids(&self) -> Vec<ResourceId> {
        self.iter_dirty_ids().collect()
    }

    /// Clears all resource dirty bits.
    pub fn clear_dirty_bits(&mut self) {
        for entry in self.entries.values_mut() {
            entry.dirty = false;
        }
    }

    /// Returns the exact snapshot byte length required for resource `id`.
    pub fn snapshot_size(&self, id: ResourceId) -> EcsResult<usize> {
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredResource { id: id.0 })?;
        Ok(match &entry.storage {
            ResourceStorage::Native(boxed) => boxed.snapshot_size(),
            ResourceStorage::GameplayPod(bytes) => bytes.len(),
        })
    }

    /// Streams resource `id` directly into `sink` without heap allocation, returning the exact
    /// number of bytes written.
    pub fn snapshot_resource_to(
        &self,
        id: ResourceId,
        sink: &mut dyn ByteSink,
    ) -> EcsResult<usize> {
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredResource { id: id.0 })?;
        match &entry.storage {
            ResourceStorage::Native(boxed) => boxed.write_snapshot_to(sink),
            ResourceStorage::GameplayPod(bytes) => {
                sink.write_bytes(bytes)?;
                Ok(bytes.len())
            }
        }
    }

    /// Serializes resource `id` into `out` without heap allocation, returning the exact
    /// number of bytes written.
    pub fn snapshot_resource(&self, id: ResourceId, out: &mut [u8]) -> EcsResult<usize> {
        let mut sink = SliceByteSink::new(out);
        self.snapshot_resource_to(id, &mut sink)
    }

    fn restore_resource_inner(
        &mut self,
        id: ResourceId,
        bytes: &[u8],
        mark_dirty: bool,
    ) -> EcsResult<()> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(EcsError::UnregisteredResource { id: id.0 })?;
        match &mut entry.storage {
            ResourceStorage::Native(boxed) => {
                boxed.restore_snapshot(bytes)?;
            }
            ResourceStorage::GameplayPod(buf) => {
                if bytes.len() != buf.len() {
                    return Err(EcsError::SnapshotCorrupt {
                        reason: "gameplay POD resource snapshot byte length mismatch",
                    });
                }
                buf.copy_from_slice(bytes);
            }
        }
        entry.dirty = mark_dirty;
        Ok(())
    }

    /// Restores resource `id` from `bytes` and marks it dirty upon success.
    pub fn restore_resource(&mut self, id: ResourceId, bytes: &[u8]) -> EcsResult<()> {
        self.restore_resource_inner(id, bytes, true)
    }

    /// Restores resource `id` from `bytes` without leaving `dirty = true` upon success.
    #[allow(dead_code)]
    pub(crate) fn restore_resource_clean(&mut self, id: ResourceId, bytes: &[u8]) -> EcsResult<()> {
        self.restore_resource_inner(id, bytes, false)
    }

    /// Validates snapshot `bytes` for resource `id` without mutating stored state.
    pub(crate) fn validate_resource_snapshot(&self, id: ResourceId, bytes: &[u8]) -> EcsResult<()> {
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredResource { id: id.0 })?;
        match &entry.storage {
            ResourceStorage::Native(boxed) => boxed.validate_snapshot(bytes),
            ResourceStorage::GameplayPod(buf) => {
                if bytes.len() != buf.len() {
                    return Err(EcsError::SnapshotCorrupt {
                        reason: "gameplay POD resource snapshot byte length mismatch",
                    });
                }
                Ok(())
            }
        }
    }

    /// Streams all registered resources in ascending [`ResourceId`] order into `hasher` with
    /// zero allocations and zero intermediate copies.
    pub(crate) fn hash_state(&self, hasher: &mut CanonicalHasher) {
        hasher.update_u64(self.entries.len() as u64);
        for (&id, entry) in &self.entries {
            hasher.update_u16(id.0);
            match &entry.storage {
                ResourceStorage::Native(boxed) => {
                    let expected = boxed.snapshot_size();
                    hasher.update_u64(expected as u64);
                    let written = boxed
                        .write_snapshot_to(hasher)
                        .expect("CanonicalHasher sink write cannot fail");
                    assert_eq!(
                        written, expected,
                        "Snapshotable::write_snapshot_to byte count must match snapshot_size()"
                    );
                }
                ResourceStorage::GameplayPod(bytes) => {
                    hasher.update_u64(bytes.len() as u64);
                    hasher.update_raw(bytes);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use tethys_core::{FixedTick, SimRng, SimRngState};

    use super::*;

    #[repr(C, align(16))]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct AlignedConfig {
        a: u64,
        b: u64,
    }

    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
    struct ConfigRes(PodResource<AlignedConfig>);

    impl Snapshotable for ConfigRes {
        fn snapshot_size(&self) -> usize {
            self.0.snapshot_size()
        }

        fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
            self.0.write_snapshot_to(sink)
        }

        fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
            self.0.restore_snapshot(bytes)
        }
    }

    impl SimResource for ConfigRes {
        const RESOURCE_ID: ResourceId = ResourceId(0);
        const NAME: &'static str = "AlignedConfig";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct ZstMarker;

    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
    struct ZstRes(PodResource<ZstMarker>);

    impl Snapshotable for ZstRes {
        fn snapshot_size(&self) -> usize {
            self.0.snapshot_size()
        }

        fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
            self.0.write_snapshot_to(sink)
        }

        fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
            self.0.restore_snapshot(bytes)
        }
    }

    impl SimResource for ZstRes {
        const RESOURCE_ID: ResourceId = ResourceId(1023);
        const NAME: &'static str = "ZstMarker";
    }

    /// Custom non-`Pod` `Snapshotable` resource wrapping `tethys_core::SimRng`.
    struct RngResource {
        rng: SimRng,
    }

    impl Snapshotable for RngResource {
        fn snapshot_size(&self) -> usize {
            32 + 8 + 16
        }

        fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
            let state = self.rng.snapshot();
            sink.write_bytes(&state.seed)?;
            sink.write_bytes(&state.stream.to_le_bytes())?;
            sink.write_bytes(&state.word_pos.to_le_bytes())?;
            Ok(self.snapshot_size())
        }

        fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
            if bytes.len() != self.snapshot_size() {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "SimRng snapshot byte length mismatch",
                });
            }
            let mut seed = [0u8; 32];
            seed.copy_from_slice(&bytes[0..32]);
            let mut stream_bytes = [0u8; 8];
            stream_bytes.copy_from_slice(&bytes[32..40]);
            let mut word_pos_bytes = [0u8; 16];
            word_pos_bytes.copy_from_slice(&bytes[40..56]);
            self.rng.restore(&SimRngState {
                seed,
                stream: u64::from_le_bytes(stream_bytes),
                word_pos: u128::from_le_bytes(word_pos_bytes),
            });
            Ok(())
        }
    }

    impl SimResource for RngResource {
        const RESOURCE_ID: ResourceId = ResourceId(1);
        const NAME: &'static str = "SimRng";
    }

    /// Custom `SimResource` using `snapshot_pod_into` / `restore_pod_from` helpers.
    struct ClockResource(FixedTick);

    impl Snapshotable for ClockResource {
        fn snapshot_size(&self) -> usize {
            core::mem::size_of::<FixedTick>()
        }

        fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
            let size = core::mem::size_of::<FixedTick>();
            if size > 0 {
                sink.write_bytes(bytemuck::bytes_of(&self.0))?;
            }
            Ok(size)
        }

        fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
            restore_pod_from(&mut self.0, bytes)
        }
    }

    impl SimResource for ClockResource {
        const RESOURCE_ID: ResourceId = ResourceId(2);
        const NAME: &'static str = "FixedTick";
    }

    #[derive(Debug)]
    struct WrongLayoutAlias {
        _x: u32,
    }

    impl Snapshotable for WrongLayoutAlias {
        fn snapshot_size(&self) -> usize {
            4
        }

        fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
            sink.write_bytes(&self._x.to_le_bytes())?;
            Ok(4)
        }

        fn restore_snapshot(&mut self, _bytes: &[u8]) -> EcsResult<()> {
            Ok(())
        }
    }

    impl SimResource for WrongLayoutAlias {
        const RESOURCE_ID: ResourceId = ResourceId(0);
        const NAME: &'static str = "WrongLayoutAlias";
    }

    struct OutOfRangeNative;

    impl Snapshotable for OutOfRangeNative {
        fn snapshot_size(&self) -> usize {
            0
        }

        fn write_snapshot_to(&self, _sink: &mut dyn ByteSink) -> EcsResult<usize> {
            Ok(0)
        }

        fn restore_snapshot(&mut self, _bytes: &[u8]) -> EcsResult<()> {
            Ok(())
        }
    }

    impl SimResource for OutOfRangeNative {
        const RESOURCE_ID: ResourceId = ResourceId(1024);
        const NAME: &'static str = "OutOfRangeNative";
    }

    #[test]
    fn two_phase_seal_assigns_lexicographic_gameplay_resource_ids() {
        let mut store = ResourceStore::new();
        assert!(!store.is_sealed());

        let cfg = store
            .register_native(ConfigRes(PodResource::new(AlignedConfig { a: 7, b: 9 })))
            .unwrap();
        assert_eq!(cfg.id, ResourceId(0));
        assert_eq!(cfg.size, 16);
        assert_eq!(cfg.align, 16);

        let zst = store
            .register_native(ZstRes(PodResource::new(ZstMarker)))
            .unwrap();
        assert_eq!(zst.id, ResourceId(1023));
        assert_eq!(zst.size, 0);
        assert_eq!(zst.align, 1);

        store.stage_gameplay_pod("ZebraState", 16, 8).unwrap();
        store.stage_gameplay_pod("AlphaState", 4, 4).unwrap();
        store.stage_gameplay_pod("MiddleState", 0, 1).unwrap();

        store.seal().unwrap();
        assert!(store.is_sealed());
        // Idempotent second seal.
        store.seal().unwrap();

        assert_eq!(store.id_by_name("AlphaState"), Some(ResourceId(1024)));
        assert_eq!(store.id_by_name("MiddleState"), Some(ResourceId(1025)));
        assert_eq!(store.id_by_name("ZebraState"), Some(ResourceId(1026)));

        let ids: Vec<u16> = store.iter_descriptors().map(|d| d.id.0).collect();
        assert_eq!(ids, vec![0, 1023, 1024, 1025, 1026]);
        assert_eq!(store.len(), 5);
        assert!(!store.is_empty());

        // Gameplay POD buffers are zero-initialized.
        assert_eq!(store.get_raw(ResourceId(1024)).unwrap(), &[0, 0, 0, 0]);
        assert_eq!(store.get_raw(ResourceId(1025)).unwrap(), &[]);
        assert_eq!(store.get_raw(ResourceId(1026)).unwrap(), &[0u8; 16]);
    }

    #[test]
    fn sealed_duplicates_unregistered_and_layout_mismatch_errors() {
        let mut store = ResourceStore::new();
        store
            .register_native(ConfigRes(PodResource::new(AlignedConfig { a: 1, b: 2 })))
            .unwrap();
        store.stage_gameplay_pod("Score", 8, 8).unwrap();

        // Duplicate native ID / name.
        assert_eq!(
            store
                .register_native(ConfigRes(PodResource::new(AlignedConfig { a: 3, b: 4 })))
                .unwrap_err()
                .code(),
            "ECS_DUPLICATE_REGISTRATION"
        );
        // Duplicate staged name.
        assert_eq!(
            store.stage_gameplay_pod("Score", 8, 8).unwrap_err().code(),
            "ECS_DUPLICATE_REGISTRATION"
        );
        // Staged name colliding with native name.
        assert_eq!(
            store
                .stage_gameplay_pod("AlignedConfig", 16, 16)
                .unwrap_err()
                .code(),
            "ECS_DUPLICATE_REGISTRATION"
        );
        // Native ID out of range.
        assert_eq!(
            store.register_native(OutOfRangeNative).unwrap_err().code(),
            "ECS_INVALID_COMPONENT_LAYOUT"
        );

        store.seal().unwrap();

        // Reject mutations after seal.
        assert_eq!(
            store
                .register_native(ZstRes(PodResource::new(ZstMarker)))
                .unwrap_err(),
            EcsError::RegistrySealed
        );
        assert_eq!(
            store.stage_gameplay_pod("Late", 4, 4).unwrap_err(),
            EcsError::RegistrySealed
        );

        // Unregistered resource.
        assert_eq!(
            store.verify_layout(ResourceId(99), 4, 4).unwrap_err(),
            EcsError::UnregisteredResource { id: 99 }
        );
        assert_eq!(
            store.get::<ZstRes>().unwrap_err(),
            EcsError::UnregisteredResource { id: 1023 }
        );

        // Layout mismatch via verify_layout and typed get.
        assert_eq!(
            store.verify_layout(ResourceId(0), 8, 16).unwrap_err(),
            EcsError::ResourceLayoutMismatch {
                id: 0,
                expected_size: 16,
                expected_align: 16,
                actual_size: 8,
                actual_align: 16,
            }
        );
        assert_eq!(
            store.get::<WrongLayoutAlias>().unwrap_err(),
            EcsError::ResourceLayoutMismatch {
                id: 0,
                expected_size: 16,
                expected_align: 16,
                actual_size: 4,
                actual_align: 4,
            }
        );
    }

    #[test]
    fn pod_resource_unaligned_restore_and_zst_snapshot() {
        let mut store = ResourceStore::new();
        store
            .register_native(ConfigRes(PodResource::new(AlignedConfig {
                a: 0xDEAD_BEEF_CAFE_BABE,
                b: 0x0123_4567_89AB_CDEF,
            })))
            .unwrap();
        store
            .register_native(ZstRes(PodResource::new(ZstMarker)))
            .unwrap();
        store.seal().unwrap();

        // Snapshot into an unaligned subslice `&mut padded[1..17]`.
        let mut padded = [0xAAu8; 32];
        let written = store
            .snapshot_resource(ResourceId(0), &mut padded[1..17])
            .unwrap();
        assert_eq!(written, 16);

        // Mutate the resource, then restore from unaligned `&padded[1..17]`.
        {
            let cfg = store.get_mut::<ConfigRes>().unwrap();
            cfg.0.value = AlignedConfig { a: 0, b: 0 };
        }
        assert!(store.is_dirty(ResourceId(0)));
        store.clear_dirty_bits();
        assert!(!store.any_dirty());

        store
            .restore_resource(ResourceId(0), &padded[1..17])
            .unwrap();
        assert!(store.is_dirty(ResourceId(0)));
        assert_eq!(
            store.get::<ConfigRes>().unwrap().0.value,
            AlignedConfig {
                a: 0xDEAD_BEEF_CAFE_BABE,
                b: 0x0123_4567_89AB_CDEF,
            }
        );

        // Reject too-small output buffer and wrong-length restore slice.
        let mut tiny = [0u8; 8];
        assert_eq!(
            store
                .snapshot_resource(ResourceId(0), &mut tiny)
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
        assert_eq!(
            store
                .restore_resource(ResourceId(0), &padded[1..16])
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );

        // ZST resource: 0-byte snapshot/restore succeeds; non-empty restore fails.
        assert_eq!(store.snapshot_size(ResourceId(1023)).unwrap(), 0);
        let mut empty = [];
        assert_eq!(
            store
                .snapshot_resource(ResourceId(1023), &mut empty)
                .unwrap(),
            0
        );
        store.restore_resource(ResourceId(1023), &[]).unwrap();
        assert_eq!(
            store
                .restore_resource(ResourceId(1023), &[0u8])
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
    }

    #[test]
    fn custom_non_pod_sim_rng_and_dirty_tracking() {
        let mut store = ResourceStore::new();
        store
            .register_native(RngResource {
                rng: SimRng::from_seed_u64(42),
            })
            .unwrap();
        store
            .register_native(ClockResource(FixedTick::HZ_60))
            .unwrap();
        store.stage_gameplay_pod("Weather", 4, 4).unwrap();
        store.seal().unwrap();

        assert!(!store.any_dirty());
        assert!(store.dirty_ids().is_empty());

        // Advance RNG and clock.
        let first_draw = store.get_mut::<RngResource>().unwrap().rng.next_u64();
        let _ = first_draw;
        assert!(store.is_dirty(ResourceId(1)));
        assert!(!store.is_dirty(ResourceId(2)));

        // Snapshot RNG state.
        let mut rng_buf = vec![0u8; store.snapshot_size(ResourceId(1)).unwrap()];
        let written = store
            .snapshot_resource(ResourceId(1), &mut rng_buf)
            .unwrap();
        assert_eq!(written, 56);

        // Draw expected future sequence.
        let expected_next = [
            store.get_mut::<RngResource>().unwrap().rng.next_u64(),
            store.get_mut::<RngResource>().unwrap().rng.next_u64(),
        ];

        // Mutate gameplay POD resource and verify dirty_ids order.
        let weather_id = store.id_by_name("Weather").unwrap();
        store
            .get_raw_mut(weather_id)
            .unwrap()
            .copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(store.dirty_ids(), vec![ResourceId(1), weather_id]);

        // Clear dirty bits, restore RNG, verify dirty bit set and deterministic replay.
        store.clear_dirty_bits();
        assert!(!store.any_dirty());

        store.restore_resource(ResourceId(1), &rng_buf).unwrap();
        assert_eq!(store.dirty_ids(), vec![ResourceId(1)]);

        let replayed = [
            store.get_mut::<RngResource>().unwrap().rng.next_u64(),
            store.get_mut::<RngResource>().unwrap().rng.next_u64(),
        ];
        assert_eq!(replayed, expected_next);

        // Verify gameplay POD snapshot & restore.
        let mut weather_snap = [0u8; 4];
        assert_eq!(
            store
                .snapshot_resource(weather_id, &mut weather_snap)
                .unwrap(),
            4
        );
        assert_eq!(weather_snap, [1, 2, 3, 4]);
        store.get_raw_mut(weather_id).unwrap().fill(0);
        store.restore_resource(weather_id, &weather_snap).unwrap();
        assert_eq!(store.get_raw(weather_id).unwrap(), &[1, 2, 3, 4]);
    }

    struct BigBlobRes(Box<[u8; 16_384]>);

    impl Snapshotable for BigBlobRes {
        fn snapshot_size(&self) -> usize {
            self.0.len()
        }

        fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
            // Stream in 4 KiB chunks to prove CanonicalHasher does not length-prefix per chunk.
            for chunk in self.0.chunks(4096) {
                sink.write_bytes(chunk)?;
            }
            Ok(self.0.len())
        }

        fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
            if bytes.len() != self.0.len() {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "BigBlobRes byte length mismatch",
                });
            }
            self.0.copy_from_slice(bytes);
            Ok(())
        }
    }

    impl SimResource for BigBlobRes {
        const RESOURCE_ID: ResourceId = ResourceId(10);
        const NAME: &'static str = "BigBlob16K";
    }

    #[test]
    fn slice_byte_sink_iterators_restore_clean_and_16kib_streaming() {
        let mut buf = [0u8; 6];
        let mut sink = SliceByteSink::new(&mut buf);
        assert_eq!(sink.bytes_written(), 0);
        assert_eq!(sink.remaining(), 6);
        sink.write_bytes(&[1, 2, 3]).unwrap();
        assert_eq!(sink.bytes_written(), 3);
        assert_eq!(sink.remaining(), 3);
        assert_eq!(
            sink.write_bytes(&[4, 5, 6, 7]).unwrap_err().code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
        sink.write_bytes(&[4, 5, 6]).unwrap();
        assert_eq!(sink.bytes_written(), 6);
        assert_eq!(sink.remaining(), 0);
        assert_eq!(buf, [1, 2, 3, 4, 5, 6]);

        // Direct check of snapshot_pod_into helper.
        let mut pod_out = [0u8; 16];
        assert_eq!(
            snapshot_pod_into(&AlignedConfig { a: 5, b: 9 }, &mut pod_out).unwrap(),
            16
        );

        let mut store = ResourceStore::new();
        let mut blob = Box::new([0u8; 16_384]);
        for (i, byte) in blob.iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }
        let expected_blob = blob.clone();
        store.register_native(BigBlobRes(blob)).unwrap();
        store
            .stage_gameplay_pod("LargeGameplay", 16_384, 8)
            .unwrap();
        store.seal().unwrap();

        let gp_id = store.id_by_name("LargeGameplay").unwrap();
        assert_eq!(
            store.iter_ids().collect::<Vec<_>>(),
            vec![ResourceId(10), gp_id]
        );
        assert!(store.iter_dirty_ids().next().is_none());

        store.get_raw_mut(gp_id).unwrap()[16_383] = 0x5A;
        assert_eq!(store.iter_dirty_ids().collect::<Vec<_>>(), vec![gp_id]);

        // Stream 16 KiB native resource into SliceByteSink and CanonicalHasher.
        let mut out_16k = vec![0u8; 16_384];
        let mut out_sink = SliceByteSink::new(&mut out_16k);
        let written = store
            .snapshot_resource_to(ResourceId(10), &mut out_sink)
            .unwrap();
        assert_eq!(written, 16_384);
        assert_eq!(out_16k.as_slice(), expected_blob.as_slice());

        // Verify chunked streaming into CanonicalHasher matches single-shot BLAKE3 update.
        let mut h_chunked = CanonicalHasher::new();
        store
            .snapshot_resource_to(ResourceId(10), &mut h_chunked)
            .unwrap();
        let mut h_single = CanonicalHasher::new();
        h_single.update_raw(expected_blob.as_slice());
        assert_eq!(h_chunked.finalize(), h_single.finalize());

        let mut h1 = CanonicalHasher::new();
        store.hash_state(&mut h1);
        let digest1 = h1.finalize();

        // restore_resource_clean restores without setting dirty = true.
        store.restore_resource_clean(gp_id, &[0u8; 16_384]).unwrap();
        assert!(!store.is_dirty(gp_id));

        let mut h2 = CanonicalHasher::new();
        store.hash_state(&mut h2);
        assert_ne!(digest1, h2.finalize());
    }
}
