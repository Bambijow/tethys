//! Double-buffered, alignment-safe, ZST-safe simulation event queues and sealed [`EventStore`].

use core::any::Any;
use core::fmt;
use std::collections::BTreeMap;

use crate::error::{EcsError, EcsResult};
use crate::resource::{ByteSink, CanonicalHasher, SliceByteSink, Snapshotable};

/// Maximum numeric identifier reserved for statically assigned native events (`0..=1023`).
pub const NATIVE_EVENT_ID_MAX: u16 = 1023;

/// First numeric identifier assigned to lexicographically sealed gameplay events (`1024..`).
pub const GAMEPLAY_EVENT_ID_MIN: u16 = 1024;

/// Byte length of the flat event queue snapshot header (`[front_count: u32 LE][back_count: u32 LE]`).
const EVENT_SNAPSHOT_HEADER_SIZE: usize = 8;

/// Stable, deterministic 16-bit event identifier.
///
/// Identifiers `0..=1023` are reserved for native engine events registered via
/// [`EventStore::register_native`]; identifiers `1024..` are deterministically
/// assigned in lexicographic name order during [`EventStore::seal`].
#[repr(transparent)]
#[derive(
    Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct EventId(pub u16);

const _: () = {
    assert!(core::mem::size_of::<EventId>() == 2);
    assert!(core::mem::align_of::<EventId>() == 2);
};

/// Marker trait for statically typed native simulation events.
///
/// Native events carry a fixed [`EventId`] in `0..=1023` and a canonical name, avoiding any
/// dependence on non-deterministic `std::any::TypeId` values for ordering, hashing, or
/// serialization.
pub trait SimEvent: Copy + bytemuck::Pod + bytemuck::Zeroable + Send + 'static {
    /// Fixed native event identifier (`<= NATIVE_EVENT_ID_MAX`).
    const EVENT_ID: EventId;

    /// Canonical event name.
    const NAME: &'static str;
}

/// Double-buffered FIFO event queue for plain-old-data (`bytemuck::Pod`) events.
///
/// `front` holds events emitted during the previous tick, while `back` accumulates events
/// emitted during the current tick. Calling [`Self::swap_buffers`] at the tick barrier swaps
/// `front` and `back` and clears `back` while retaining heap capacity for zero steady-state
/// allocations.
#[derive(Clone, Debug)]
pub struct EventQueue<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> {
    front: Vec<T>,
    back: Vec<T>,
    dirty: bool,
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> Default for EventQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> EventQueue<T> {
    /// Creates an empty [`EventQueue`].
    pub fn new() -> Self {
        Self {
            front: Vec::new(),
            back: Vec::new(),
            dirty: false,
        }
    }

    /// Appends `event` to the current-tick (`back`) buffer and marks the queue dirty.
    pub fn send(&mut self, event: T) {
        self.back.push(event);
        self.dirty = true;
    }

    /// Iterates over events from the previous tick (`front`) in FIFO order.
    pub fn iter_previous(&self) -> core::slice::Iter<'_, T> {
        self.front.iter()
    }

    /// Iterates over events emitted during the current tick (`back`) in FIFO order.
    pub fn iter_current(&self) -> core::slice::Iter<'_, T> {
        self.back.iter()
    }

    /// Iterates over all buffered events (`front` followed by `back`) in strict FIFO order.
    pub fn iter(&self) -> core::iter::Chain<core::slice::Iter<'_, T>, core::slice::Iter<'_, T>> {
        self.front.iter().chain(self.back.iter())
    }

    /// Returns the number of events in the previous-tick (`front`) buffer.
    pub fn len_previous(&self) -> usize {
        self.front.len()
    }

    /// Returns the number of events in the current-tick (`back`) buffer.
    pub fn len_current(&self) -> usize {
        self.back.len()
    }

    /// Returns the total number of buffered events across `front` and `back`.
    pub fn len(&self) -> usize {
        self.front.len() + self.back.len()
    }

    /// Returns `true` if both `front` and `back` buffers are empty.
    pub fn is_empty(&self) -> bool {
        self.front.is_empty() && self.back.is_empty()
    }

    /// Returns the allocated capacity of the `front` buffer.
    pub fn capacity_previous(&self) -> usize {
        self.front.capacity()
    }

    /// Returns the allocated capacity of the `back` buffer.
    pub fn capacity_current(&self) -> usize {
        self.back.capacity()
    }

    /// Advances the double buffer at a tick boundary with drain-aware dirty tracking.
    ///
    /// Swaps `front` and `back`, then clears `back` while retaining its capacity. If either
    /// buffer held events prior to the swap, marks the queue dirty so snapshot/hash consumers
    /// observe both the promotion of `back -> front` and the final drain of `front -> empty`.
    pub fn swap_buffers(&mut self) {
        let had_events = !self.front.is_empty() || !self.back.is_empty();
        core::mem::swap(&mut self.front, &mut self.back);
        self.back.clear();
        if had_events {
            self.dirty = true;
        }
    }

    /// Clears both `front` and `back` buffers (retaining capacity), marking the queue dirty
    /// if any events were removed.
    pub fn clear(&mut self) {
        if !self.front.is_empty() || !self.back.is_empty() {
            self.front.clear();
            self.back.clear();
            self.dirty = true;
        }
    }

    /// Returns `true` if the queue has been modified since the last [`Self::clear_dirty`].
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Clears the queue's dirty bit.
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    /// Returns the exact byte size of the flat wire snapshot for this queue.
    pub fn snapshot_size(&self) -> usize {
        EVENT_SNAPSHOT_HEADER_SIZE
            + (self.front.len() + self.back.len()) * core::mem::size_of::<T>()
    }

    /// Streams the flat wire snapshot `[front_count: u32 LE][back_count: u32 LE][front][back]`
    /// into `sink` without heap allocation, returning the exact number of bytes written.
    pub fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
        let front_count =
            u32::try_from(self.front.len()).map_err(|_| EcsError::SnapshotCorrupt {
                reason: "event queue front length exceeds u32::MAX",
            })?;
        let back_count = u32::try_from(self.back.len()).map_err(|_| EcsError::SnapshotCorrupt {
            reason: "event queue back length exceeds u32::MAX",
        })?;

        let elem_size = core::mem::size_of::<T>();
        let needed = self
            .front
            .len()
            .checked_add(self.back.len())
            .and_then(|n| n.checked_mul(elem_size))
            .and_then(|n| n.checked_add(EVENT_SNAPSHOT_HEADER_SIZE))
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "event queue snapshot size overflow",
            })?;

        sink.write_bytes(&front_count.to_le_bytes())?;
        sink.write_bytes(&back_count.to_le_bytes())?;

        if elem_size > 0 {
            let front_bytes: &[u8] = bytemuck::cast_slice(&self.front);
            let back_bytes: &[u8] = bytemuck::cast_slice(&self.back);
            sink.write_bytes(front_bytes)?;
            sink.write_bytes(back_bytes)?;
        }
        Ok(needed)
    }

    /// Writes the flat wire snapshot `[front_count: u32 LE][back_count: u32 LE][front][back]`
    /// into `out` without heap allocation, returning the exact number of bytes written.
    pub fn write_snapshot(&self, out: &mut [u8]) -> EcsResult<usize> {
        let mut sink = SliceByteSink::new(out);
        self.write_snapshot_to(&mut sink)
    }

    pub(crate) fn hash_queue(&self, hasher: &mut CanonicalHasher) {
        let front_count =
            u32::try_from(self.front.len()).expect("event queue front length exceeds u32::MAX");
        let back_count =
            u32::try_from(self.back.len()).expect("event queue back length exceeds u32::MAX");
        let elem_size = core::mem::size_of::<T>();

        hasher.update_u32(front_count);
        if elem_size == 0 {
            hasher.update_u64(0);
        } else {
            let front_bytes: &[u8] = bytemuck::cast_slice(&self.front);
            hasher.update_u64(front_bytes.len() as u64);
            hasher.update_raw(front_bytes);
        }

        hasher.update_u32(back_count);
        if elem_size == 0 {
            hasher.update_u64(0);
        } else {
            let back_bytes: &[u8] = bytemuck::cast_slice(&self.back);
            hasher.update_u64(back_bytes.len() as u64);
            hasher.update_raw(back_bytes);
        }
    }

    /// Convenience helper that allocates a `Vec<u8>` and writes [`Self::write_snapshot`] into it.
    pub fn snapshot_to_vec(&self) -> EcsResult<Vec<u8>> {
        let mut buf = vec![0u8; self.snapshot_size()];
        let written = self.write_snapshot(&mut buf)?;
        buf.truncate(written);
        Ok(buf)
    }

    /// Validates a flat event queue snapshot slice without mutating `self`.
    pub fn validate_snapshot(&self, bytes: &[u8]) -> EcsResult<()> {
        if bytes.len() < EVENT_SNAPSHOT_HEADER_SIZE {
            return Err(EcsError::SnapshotCorrupt {
                reason: "event queue snapshot shorter than 8-byte header",
            });
        }

        let front_count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let back_count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;

        let elem_size = core::mem::size_of::<T>();
        if elem_size == 0 {
            if bytes.len() != EVENT_SNAPSHOT_HEADER_SIZE {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "unexpected trailing payload bytes for ZST event snapshot",
                });
            }
            return Ok(());
        }

        let front_bytes = front_count
            .checked_mul(elem_size)
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "event queue front byte length overflow",
            })?;
        let back_bytes = back_count
            .checked_mul(elem_size)
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "event queue back byte length overflow",
            })?;
        let expected_len = EVENT_SNAPSHOT_HEADER_SIZE
            .checked_add(front_bytes)
            .and_then(|n| n.checked_add(back_bytes))
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "event queue snapshot total length overflow",
            })?;

        if bytes.len() != expected_len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "event queue snapshot byte length mismatch",
            });
        }
        Ok(())
    }

    /// Restores both `front` and `back` buffers from an arbitrarily aligned flat snapshot slice
    /// and marks the queue dirty.
    pub fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        if bytes.len() < EVENT_SNAPSHOT_HEADER_SIZE {
            return Err(EcsError::SnapshotCorrupt {
                reason: "event queue snapshot shorter than 8-byte header",
            });
        }

        let front_count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let back_count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;

        let elem_size = core::mem::size_of::<T>();
        if elem_size == 0 {
            if bytes.len() != EVENT_SNAPSHOT_HEADER_SIZE {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "unexpected trailing payload bytes for ZST event snapshot",
                });
            }
            self.front.clear();
            self.front.resize(front_count, T::zeroed());
            self.back.clear();
            self.back.resize(back_count, T::zeroed());
            self.dirty = true;
            return Ok(());
        }

        let front_bytes = front_count
            .checked_mul(elem_size)
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "event queue front byte length overflow",
            })?;
        let back_bytes = back_count
            .checked_mul(elem_size)
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "event queue back byte length overflow",
            })?;
        let expected_len = EVENT_SNAPSHOT_HEADER_SIZE
            .checked_add(front_bytes)
            .and_then(|n| n.checked_add(back_bytes))
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "event queue snapshot total length overflow",
            })?;

        if bytes.len() != expected_len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "event queue snapshot byte length mismatch",
            });
        }

        self.front.clear();
        self.front.resize(front_count, T::zeroed());
        self.back.clear();
        self.back.resize(back_count, T::zeroed());

        let front_end = EVENT_SNAPSHOT_HEADER_SIZE + front_bytes;
        bytemuck::cast_slice_mut(&mut self.front)
            .copy_from_slice(&bytes[EVENT_SNAPSHOT_HEADER_SIZE..front_end]);
        bytemuck::cast_slice_mut(&mut self.back).copy_from_slice(&bytes[front_end..]);

        self.dirty = true;
        Ok(())
    }
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + 'static> Snapshotable for EventQueue<T> {
    fn snapshot_size(&self) -> usize {
        EventQueue::snapshot_size(self)
    }

    fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
        EventQueue::write_snapshot_to(self, sink)
    }

    fn validate_snapshot(&self, bytes: &[u8]) -> EcsResult<()> {
        EventQueue::validate_snapshot(self, bytes)
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        EventQueue::restore_snapshot(self, bytes)
    }
}

/// Iterator over raw event byte slices stored in a gameplay POD event buffer.
#[derive(Clone, Debug)]
pub struct RawEventIter<'a> {
    bytes: &'a [u8],
    elem_size: usize,
    remaining: usize,
}

impl<'a> Iterator for RawEventIter<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        if self.elem_size == 0 {
            return Some(&[]);
        }
        let (head, tail) = self.bytes.split_at(self.elem_size);
        self.bytes = tail;
        Some(head)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for RawEventIter<'_> {}

struct RawEventQueue {
    elem_size: usize,
    front_count: usize,
    front_bytes: Vec<u8>,
    back_count: usize,
    back_bytes: Vec<u8>,
    dirty: bool,
}

impl RawEventQueue {
    fn new(elem_size: usize) -> Self {
        Self {
            elem_size,
            front_count: 0,
            front_bytes: Vec::new(),
            back_count: 0,
            back_bytes: Vec::new(),
            dirty: false,
        }
    }

    fn send(&mut self, bytes: &[u8]) {
        if self.elem_size > 0 {
            self.back_bytes.extend_from_slice(bytes);
        }
        self.back_count += 1;
        self.dirty = true;
    }

    fn iter_previous(&self) -> RawEventIter<'_> {
        RawEventIter {
            bytes: &self.front_bytes,
            elem_size: self.elem_size,
            remaining: self.front_count,
        }
    }

    fn iter_current(&self) -> RawEventIter<'_> {
        RawEventIter {
            bytes: &self.back_bytes,
            elem_size: self.elem_size,
            remaining: self.back_count,
        }
    }

    fn swap_buffers(&mut self) {
        let had_events = self.front_count > 0 || self.back_count > 0;
        core::mem::swap(&mut self.front_bytes, &mut self.back_bytes);
        core::mem::swap(&mut self.front_count, &mut self.back_count);
        self.back_bytes.clear();
        self.back_count = 0;
        if had_events {
            self.dirty = true;
        }
    }

    fn clear(&mut self) {
        if self.front_count > 0 || self.back_count > 0 {
            self.front_bytes.clear();
            self.front_count = 0;
            self.back_bytes.clear();
            self.back_count = 0;
            self.dirty = true;
        }
    }

    fn hash_queue(&self, hasher: &mut CanonicalHasher) {
        let front_count =
            u32::try_from(self.front_count).expect("raw event queue front length exceeds u32::MAX");
        let back_count =
            u32::try_from(self.back_count).expect("raw event queue back length exceeds u32::MAX");

        hasher.update_u32(front_count);
        if self.elem_size == 0 {
            hasher.update_u64(0);
        } else {
            hasher.update_u64(self.front_bytes.len() as u64);
            hasher.update_raw(&self.front_bytes);
        }

        hasher.update_u32(back_count);
        if self.elem_size == 0 {
            hasher.update_u64(0);
        } else {
            hasher.update_u64(self.back_bytes.len() as u64);
            hasher.update_raw(&self.back_bytes);
        }
    }
}

impl Snapshotable for RawEventQueue {
    fn snapshot_size(&self) -> usize {
        EVENT_SNAPSHOT_HEADER_SIZE + self.front_bytes.len() + self.back_bytes.len()
    }

    fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
        let front_count =
            u32::try_from(self.front_count).map_err(|_| EcsError::SnapshotCorrupt {
                reason: "raw event queue front length exceeds u32::MAX",
            })?;
        let back_count = u32::try_from(self.back_count).map_err(|_| EcsError::SnapshotCorrupt {
            reason: "raw event queue back length exceeds u32::MAX",
        })?;
        let needed = self.snapshot_size();
        sink.write_bytes(&front_count.to_le_bytes())?;
        sink.write_bytes(&back_count.to_le_bytes())?;
        if self.elem_size > 0 {
            sink.write_bytes(&self.front_bytes)?;
            sink.write_bytes(&self.back_bytes)?;
        }
        Ok(needed)
    }

    fn validate_snapshot(&self, bytes: &[u8]) -> EcsResult<()> {
        if bytes.len() < EVENT_SNAPSHOT_HEADER_SIZE {
            return Err(EcsError::SnapshotCorrupt {
                reason: "raw event queue snapshot shorter than 8-byte header",
            });
        }
        let front_count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let back_count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if self.elem_size == 0 {
            if bytes.len() != EVENT_SNAPSHOT_HEADER_SIZE {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "unexpected trailing payload bytes for ZST raw event snapshot",
                });
            }
            return Ok(());
        }
        let front_len =
            front_count
                .checked_mul(self.elem_size)
                .ok_or(EcsError::SnapshotCorrupt {
                    reason: "raw event queue front byte length overflow",
                })?;
        let back_len = back_count
            .checked_mul(self.elem_size)
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "raw event queue back byte length overflow",
            })?;
        let expected_len = EVENT_SNAPSHOT_HEADER_SIZE
            .checked_add(front_len)
            .and_then(|n| n.checked_add(back_len))
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "raw event queue snapshot total length overflow",
            })?;
        if bytes.len() != expected_len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "raw event queue snapshot byte length mismatch",
            });
        }
        Ok(())
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        if bytes.len() < EVENT_SNAPSHOT_HEADER_SIZE {
            return Err(EcsError::SnapshotCorrupt {
                reason: "raw event queue snapshot shorter than 8-byte header",
            });
        }
        let front_count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let back_count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if self.elem_size == 0 {
            if bytes.len() != EVENT_SNAPSHOT_HEADER_SIZE {
                return Err(EcsError::SnapshotCorrupt {
                    reason: "unexpected trailing payload bytes for ZST raw event snapshot",
                });
            }
            self.front_bytes.clear();
            self.back_bytes.clear();
            self.front_count = front_count;
            self.back_count = back_count;
            self.dirty = true;
            return Ok(());
        }
        let front_len =
            front_count
                .checked_mul(self.elem_size)
                .ok_or(EcsError::SnapshotCorrupt {
                    reason: "raw event queue front byte length overflow",
                })?;
        let back_len = back_count
            .checked_mul(self.elem_size)
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "raw event queue back byte length overflow",
            })?;
        let expected_len = EVENT_SNAPSHOT_HEADER_SIZE
            .checked_add(front_len)
            .and_then(|n| n.checked_add(back_len))
            .ok_or(EcsError::SnapshotCorrupt {
                reason: "raw event queue snapshot total length overflow",
            })?;
        if bytes.len() != expected_len {
            return Err(EcsError::SnapshotCorrupt {
                reason: "raw event queue snapshot byte length mismatch",
            });
        }
        let front_end = EVENT_SNAPSHOT_HEADER_SIZE + front_len;
        self.front_bytes.clear();
        self.front_bytes
            .extend_from_slice(&bytes[EVENT_SNAPSHOT_HEADER_SIZE..front_end]);
        self.back_bytes.clear();
        self.back_bytes.extend_from_slice(&bytes[front_end..]);
        self.front_count = front_count;
        self.back_count = back_count;
        self.dirty = true;
        Ok(())
    }
}

/// Metadata describing a registered event's identifier, name, and memory layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventDescriptor {
    /// Assigned event identifier.
    pub id: EventId,
    /// Canonical event name.
    pub name: String,
    /// Byte size of one event instance.
    pub size: usize,
    /// Byte alignment of one event instance.
    pub align: usize,
}

fn validate_event_layout(name: &str, size: usize, align: usize) -> EcsResult<()> {
    if !align.is_power_of_two() {
        return Err(EcsError::InvalidComponentLayout {
            name: name.to_owned(),
            size,
            align,
            reason: "event alignment must be a power of two",
        });
    }
    if size != 0 && size % align != 0 {
        return Err(EcsError::InvalidComponentLayout {
            name: name.to_owned(),
            size,
            align,
            reason: "non-zero event size must be a multiple of alignment",
        });
    }
    Ok(())
}

trait ErasedEventQueue: Snapshotable + Any + Send {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn swap_buffers(&mut self);
    fn clear(&mut self);
    fn is_dirty(&self) -> bool;
    fn clear_dirty(&mut self);
    fn hash_queue(&self, hasher: &mut CanonicalHasher);
}

impl<T: Copy + bytemuck::Pod + bytemuck::Zeroable + Send + 'static> ErasedEventQueue
    for EventQueue<T>
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn swap_buffers(&mut self) {
        EventQueue::swap_buffers(self);
    }

    fn clear(&mut self) {
        EventQueue::clear(self);
    }

    fn is_dirty(&self) -> bool {
        EventQueue::is_dirty(self)
    }

    fn clear_dirty(&mut self) {
        EventQueue::clear_dirty(self);
    }

    fn hash_queue(&self, hasher: &mut CanonicalHasher) {
        EventQueue::hash_queue(self, hasher);
    }
}

enum EventStorage {
    Native(Box<dyn ErasedEventQueue>),
    GameplayRaw(RawEventQueue),
}

struct EventEntry {
    descriptor: EventDescriptor,
    storage: EventStorage,
}

/// Two-phase sealed registry and storage for deterministic double-buffered simulation events.
///
/// Phase 1 (unsealed): register native [`SimEvent`] queues in `0..=1023` and stage gameplay
/// POD events by name and `(size, align)` in any order.
/// Phase 2 (sealed via [`EventStore::seal`]): staged gameplay events are sorted
/// lexicographically by name and assigned contiguous IDs starting at `1024`. Subsequent
/// registration attempts fail with [`EcsError::RegistrySealed`].
#[derive(Default)]
pub struct EventStore {
    entries: BTreeMap<EventId, EventEntry>,
    by_name: BTreeMap<String, EventId>,
    staged_gameplay: BTreeMap<String, (usize, usize)>,
    sealed: bool,
}

impl fmt::Debug for EventStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let descriptors: Vec<&EventDescriptor> =
            self.entries.values().map(|e| &e.descriptor).collect();
        f.debug_struct("EventStore")
            .field("sealed", &self.sealed)
            .field("descriptors", &descriptors)
            .field("staged_gameplay_count", &self.staged_gameplay.len())
            .finish()
    }
}

impl EventStore {
    /// Creates a new unsealed [`EventStore`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a statically typed native [`SimEvent`] in the `0..=1023` ID range.
    pub fn register_native<E: SimEvent>(&mut self) -> EcsResult<EventDescriptor> {
        if self.sealed {
            return Err(EcsError::RegistrySealed);
        }

        let id = E::EVENT_ID;
        let name = E::NAME.to_owned();
        let size = core::mem::size_of::<E>();
        let align = core::mem::align_of::<E>();

        if id.0 > NATIVE_EVENT_ID_MAX {
            return Err(EcsError::InvalidComponentLayout {
                name,
                size,
                align,
                reason: "native event id exceeds NATIVE_EVENT_ID_MAX (1023)",
            });
        }

        if self.entries.contains_key(&id)
            || self.by_name.contains_key(&name)
            || self.staged_gameplay.contains_key(&name)
        {
            return Err(EcsError::DuplicateRegistration {
                kind: "event",
                name,
                id: Some(id.0),
            });
        }

        let descriptor = EventDescriptor {
            id,
            name: name.clone(),
            size,
            align,
        };
        self.entries.insert(
            id,
            EventEntry {
                descriptor: descriptor.clone(),
                storage: EventStorage::Native(Box::new(EventQueue::<E>::new())),
            },
        );
        self.by_name.insert(name, id);
        Ok(descriptor)
    }

    /// Stages a gameplay POD event for deterministic ID assignment during [`Self::seal`].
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
        validate_event_layout(&name, size, align)?;

        if self.by_name.contains_key(&name) || self.staged_gameplay.contains_key(&name) {
            return Err(EcsError::DuplicateRegistration {
                kind: "event",
                name,
                id: None,
            });
        }

        self.staged_gameplay.insert(name, (size, align));
        Ok(())
    }

    /// Seals the store, assigning deterministic IDs (`1024..`) to all staged gameplay events
    /// in lexicographic name order.
    ///
    /// Calling `seal` on an already sealed store is idempotent and returns `Ok(())`.
    pub fn seal(&mut self) -> EcsResult<()> {
        if self.sealed {
            return Ok(());
        }

        let gameplay_count = self.staged_gameplay.len();
        if usize::from(GAMEPLAY_EVENT_ID_MIN) + gameplay_count > 65_536 {
            return Err(EcsError::InvalidComponentLayout {
                name: String::new(),
                size: 0,
                align: 1,
                reason: "staged gameplay events exceed u16 event id space",
            });
        }

        let staged = core::mem::take(&mut self.staged_gameplay);
        for (idx, (name, (size, align))) in staged.into_iter().enumerate() {
            let id = EventId((usize::from(GAMEPLAY_EVENT_ID_MIN) + idx) as u16);
            let descriptor = EventDescriptor {
                id,
                name: name.clone(),
                size,
                align,
            };
            self.entries.insert(
                id,
                EventEntry {
                    descriptor,
                    storage: EventStorage::GameplayRaw(RawEventQueue::new(size)),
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

    /// Returns the number of registered event queues (excluding unsealed staged entries).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no event queues are registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a registered [`EventDescriptor`] by [`EventId`].
    pub fn descriptor(&self, id: EventId) -> Option<&EventDescriptor> {
        self.entries.get(&id).map(|e| &e.descriptor)
    }

    /// Looks up a registered [`EventId`] by canonical name.
    pub fn id_by_name(&self, name: &str) -> Option<EventId> {
        self.by_name.get(name).copied()
    }

    /// Iterates over all registered [`EventDescriptor`]s in ascending [`EventId`] order.
    pub fn iter_descriptors(&self) -> impl Iterator<Item = &EventDescriptor> {
        self.entries.values().map(|e| &e.descriptor)
    }

    /// Verifies that `id` is registered and has the exact `(size, align)` layout.
    pub fn verify_layout(&self, id: EventId, size: usize, align: usize) -> EcsResult<()> {
        let desc = self
            .descriptor(id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        if desc.size != size || desc.align != align {
            return Err(EcsError::EventLayoutMismatch {
                id: id.0,
                expected_size: desc.size,
                expected_align: desc.align,
                actual_size: size,
                actual_align: align,
            });
        }
        Ok(())
    }

    /// Sends a typed native [`SimEvent`] into its current-tick (`back`) buffer.
    pub fn send<E: SimEvent>(&mut self, event: E) -> EcsResult<()> {
        self.queue_mut::<E>()?.send(event);
        Ok(())
    }

    /// Returns a shared reference to a registered native [`EventQueue`], verifying
    /// registration, layout parity, and runtime type safety.
    pub fn queue<E: SimEvent>(&self) -> EcsResult<&EventQueue<E>> {
        let id = E::EVENT_ID;
        let actual_size = core::mem::size_of::<E>();
        let actual_align = core::mem::align_of::<E>();
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        if entry.descriptor.size != actual_size || entry.descriptor.align != actual_align {
            return Err(EcsError::EventLayoutMismatch {
                id: id.0,
                expected_size: entry.descriptor.size,
                expected_align: entry.descriptor.align,
                actual_size,
                actual_align,
            });
        }
        match &entry.storage {
            EventStorage::Native(boxed) => boxed.as_any().downcast_ref::<EventQueue<E>>().ok_or(
                EcsError::EventLayoutMismatch {
                    id: id.0,
                    expected_size: entry.descriptor.size,
                    expected_align: entry.descriptor.align,
                    actual_size,
                    actual_align,
                },
            ),
            EventStorage::GameplayRaw(_) => Err(EcsError::EventLayoutMismatch {
                id: id.0,
                expected_size: entry.descriptor.size,
                expected_align: entry.descriptor.align,
                actual_size,
                actual_align,
            }),
        }
    }

    /// Returns a mutable reference to a registered native [`EventQueue`], verifying
    /// registration, layout parity, and runtime type safety.
    pub fn queue_mut<E: SimEvent>(&mut self) -> EcsResult<&mut EventQueue<E>> {
        let id = E::EVENT_ID;
        let actual_size = core::mem::size_of::<E>();
        let actual_align = core::mem::align_of::<E>();
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        if entry.descriptor.size != actual_size || entry.descriptor.align != actual_align {
            return Err(EcsError::EventLayoutMismatch {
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
            EventStorage::Native(boxed) => boxed
                .as_any_mut()
                .downcast_mut::<EventQueue<E>>()
                .ok_or(EcsError::EventLayoutMismatch {
                    id: id.0,
                    expected_size,
                    expected_align,
                    actual_size,
                    actual_align,
                }),
            EventStorage::GameplayRaw(_) => Err(EcsError::EventLayoutMismatch {
                id: id.0,
                expected_size,
                expected_align,
                actual_size,
                actual_align,
            }),
        }
    }

    /// Appends raw event bytes to a sealed gameplay POD event queue (`1024..`).
    pub fn send_raw(&mut self, id: EventId, bytes: &[u8]) -> EcsResult<()> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        if bytes.len() != entry.descriptor.size {
            return Err(EcsError::EventLayoutMismatch {
                id: id.0,
                expected_size: entry.descriptor.size,
                expected_align: entry.descriptor.align,
                actual_size: bytes.len(),
                actual_align: 1,
            });
        }
        match &mut entry.storage {
            EventStorage::GameplayRaw(queue) => {
                queue.send(bytes);
                Ok(())
            }
            EventStorage::Native(_) => Err(EcsError::SnapshotCorrupt {
                reason: "raw event send is only supported for gameplay POD event queues",
            }),
        }
    }

    /// Iterates over current-tick (`back`) raw event byte slices for a gameplay POD event queue.
    pub fn iter_raw_current(&self, id: EventId) -> EcsResult<RawEventIter<'_>> {
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        match &entry.storage {
            EventStorage::GameplayRaw(queue) => Ok(queue.iter_current()),
            EventStorage::Native(_) => Err(EcsError::SnapshotCorrupt {
                reason: "raw event iteration is only supported for gameplay POD event queues",
            }),
        }
    }

    /// Iterates over previous-tick (`front`) raw event byte slices for a gameplay POD event queue.
    pub fn iter_raw_previous(&self, id: EventId) -> EcsResult<RawEventIter<'_>> {
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        match &entry.storage {
            EventStorage::GameplayRaw(queue) => Ok(queue.iter_previous()),
            EventStorage::Native(_) => Err(EcsError::SnapshotCorrupt {
                reason: "raw event iteration is only supported for gameplay POD event queues",
            }),
        }
    }

    /// Advances all registered event queues at a tick boundary with drain-aware dirty tracking.
    pub fn swap_all_buffers(&mut self) {
        for entry in self.entries.values_mut() {
            match &mut entry.storage {
                EventStorage::Native(queue) => queue.swap_buffers(),
                EventStorage::GameplayRaw(queue) => queue.swap_buffers(),
            }
        }
    }

    /// Clears all registered event queues (retaining capacity).
    pub fn clear_all(&mut self) {
        for entry in self.entries.values_mut() {
            match &mut entry.storage {
                EventStorage::Native(queue) => queue.clear(),
                EventStorage::GameplayRaw(queue) => queue.clear(),
            }
        }
    }

    /// Returns `true` if event queue `id` is registered and marked dirty.
    pub fn is_dirty(&self, id: EventId) -> bool {
        self.entries.get(&id).is_some_and(|e| match &e.storage {
            EventStorage::Native(queue) => queue.is_dirty(),
            EventStorage::GameplayRaw(queue) => queue.dirty,
        })
    }

    /// Returns `true` if any registered event queue is marked dirty.
    pub fn any_dirty(&self) -> bool {
        self.entries.values().any(|e| match &e.storage {
            EventStorage::Native(queue) => queue.is_dirty(),
            EventStorage::GameplayRaw(queue) => queue.dirty,
        })
    }

    /// Iterates over all registered [`EventId`]s in ascending deterministic order without
    /// allocation.
    pub fn iter_ids(&self) -> impl Iterator<Item = EventId> + '_ {
        self.entries.keys().copied()
    }

    /// Iterates over all dirty [`EventId`]s in ascending deterministic order without allocation.
    pub fn iter_dirty_ids(&self) -> impl Iterator<Item = EventId> + '_ {
        self.entries.iter().filter_map(|(&id, e)| {
            let dirty = match &e.storage {
                EventStorage::Native(queue) => queue.is_dirty(),
                EventStorage::GameplayRaw(queue) => queue.dirty,
            };
            dirty.then_some(id)
        })
    }

    /// Returns all dirty [`EventId`]s in ascending deterministic order.
    pub fn dirty_ids(&self) -> Vec<EventId> {
        self.iter_dirty_ids().collect()
    }

    /// Clears dirty bits on all registered event queues.
    pub fn clear_dirty_bits(&mut self) {
        for entry in self.entries.values_mut() {
            match &mut entry.storage {
                EventStorage::Native(queue) => queue.clear_dirty(),
                EventStorage::GameplayRaw(queue) => queue.dirty = false,
            }
        }
    }

    /// Returns the exact snapshot byte length required for event queue `id`.
    pub fn snapshot_size(&self, id: EventId) -> EcsResult<usize> {
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        Ok(match &entry.storage {
            EventStorage::Native(queue) => queue.snapshot_size(),
            EventStorage::GameplayRaw(queue) => queue.snapshot_size(),
        })
    }

    /// Streams event queue `id` directly into `sink` without heap allocation, returning the exact
    /// number of bytes written.
    pub fn snapshot_event_queue_to(
        &self,
        id: EventId,
        sink: &mut dyn ByteSink,
    ) -> EcsResult<usize> {
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        match &entry.storage {
            EventStorage::Native(queue) => queue.write_snapshot_to(sink),
            EventStorage::GameplayRaw(queue) => queue.write_snapshot_to(sink),
        }
    }

    /// Serializes event queue `id` into `out` without heap allocation, returning the exact
    /// number of bytes written.
    pub fn snapshot_event_queue(&self, id: EventId, out: &mut [u8]) -> EcsResult<usize> {
        let mut sink = SliceByteSink::new(out);
        self.snapshot_event_queue_to(id, &mut sink)
    }

    /// Restores event queue `id` from `bytes` and marks it dirty upon success.
    pub fn restore_event_queue(&mut self, id: EventId, bytes: &[u8]) -> EcsResult<()> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        match &mut entry.storage {
            EventStorage::Native(queue) => queue.restore_snapshot(bytes),
            EventStorage::GameplayRaw(queue) => queue.restore_snapshot(bytes),
        }
    }

    /// Restores event queue `id` from `bytes` without leaving `dirty = true` upon success.
    #[allow(dead_code)]
    pub(crate) fn restore_event_queue_clean(&mut self, id: EventId, bytes: &[u8]) -> EcsResult<()> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        match &mut entry.storage {
            EventStorage::Native(queue) => {
                queue.restore_snapshot(bytes)?;
                queue.clear_dirty();
            }
            EventStorage::GameplayRaw(queue) => {
                queue.restore_snapshot(bytes)?;
                queue.dirty = false;
            }
        }
        Ok(())
    }

    /// Validates snapshot `bytes` for event queue `id` without mutating stored state.
    pub(crate) fn validate_event_queue_snapshot(&self, id: EventId, bytes: &[u8]) -> EcsResult<()> {
        let entry = self
            .entries
            .get(&id)
            .ok_or(EcsError::UnregisteredEvent { id: id.0 })?;
        match &entry.storage {
            EventStorage::Native(queue) => queue.validate_snapshot(bytes),
            EventStorage::GameplayRaw(queue) => queue.validate_snapshot(bytes),
        }
    }

    /// Streams all registered event queues in ascending [`EventId`] order into `hasher` using
    /// separate `(front_count, front_byte_len, front_bytes)` and
    /// `(back_count, back_byte_len, back_bytes)` framing with zero allocations and zero copies.
    pub(crate) fn hash_state(&self, hasher: &mut CanonicalHasher) {
        hasher.update_u64(self.entries.len() as u64);
        for (&id, entry) in &self.entries {
            hasher.update_u16(id.0);
            match &entry.storage {
                EventStorage::Native(queue) => queue.hash_queue(hasher),
                EventStorage::GameplayRaw(queue) => queue.hash_queue(hasher),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(16))]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct DamageEvent {
        source: u64,
        amount: u64,
    }

    impl SimEvent for DamageEvent {
        const EVENT_ID: EventId = EventId(0);
        const NAME: &'static str = "DamageEvent";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct PulseEvent;

    impl SimEvent for PulseEvent {
        const EVENT_ID: EventId = EventId(1023);
        const NAME: &'static str = "PulseEvent";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct WrongLayoutEvent {
        code: u32,
    }

    impl SimEvent for WrongLayoutEvent {
        const EVENT_ID: EventId = EventId(0);
        const NAME: &'static str = "WrongLayoutEvent";
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    struct OutOfRangeEvent {
        code: u32,
    }

    impl SimEvent for OutOfRangeEvent {
        const EVENT_ID: EventId = EventId(1024);
        const NAME: &'static str = "OutOfRangeEvent";
    }

    #[test]
    fn event_queue_three_tick_drain_dirty_tracking_and_capacity_retention() {
        let mut q = EventQueue::<DamageEvent>::new();
        assert!(!q.is_dirty());
        assert!(q.is_empty());

        // Tick 1: send event -> back == [e], front == [], dirty == true.
        let e1 = DamageEvent {
            source: 1,
            amount: 25,
        };
        q.send(e1);
        assert!(q.is_dirty());
        assert_eq!(q.len_previous(), 0);
        assert_eq!(q.len_current(), 1);
        assert_eq!(q.len(), 1);
        let cap_after_send = q.capacity_current();
        assert!(cap_after_send >= 1);
        q.clear_dirty();
        assert!(!q.is_dirty());

        // Tick 2: swap_buffers -> front == [e], back == [], dirty == true.
        q.swap_buffers();
        assert!(q.is_dirty());
        assert_eq!(q.len_previous(), 1);
        assert_eq!(q.len_current(), 0);
        assert_eq!(q.capacity_previous(), cap_after_send);
        q.clear_dirty();
        assert!(!q.is_dirty());

        // Tick 3: swap_buffers -> front == [], back == [], dirty == true (drain!).
        q.swap_buffers();
        assert!(q.is_dirty());
        assert!(q.is_empty());
        // Capacity was retained across swaps!
        assert_eq!(q.capacity_current(), cap_after_send);
        q.clear_dirty();

        // Tick 4 (idle): swap_buffers -> still empty, dirty == false!
        q.swap_buffers();
        assert!(!q.is_dirty());
        assert!(q.is_empty());
    }

    #[test]
    fn event_queue_fifo_ordering_across_previous_and_current() {
        let mut q = EventQueue::<DamageEvent>::new();
        let e1 = DamageEvent {
            source: 1,
            amount: 10,
        };
        let e2 = DamageEvent {
            source: 2,
            amount: 20,
        };
        let e3 = DamageEvent {
            source: 3,
            amount: 30,
        };
        let e4 = DamageEvent {
            source: 4,
            amount: 40,
        };

        q.send(e1);
        q.send(e2);
        q.swap_buffers();
        q.send(e3);
        q.send(e4);

        let prev: Vec<DamageEvent> = q.iter_previous().copied().collect();
        let curr: Vec<DamageEvent> = q.iter_current().copied().collect();
        let all: Vec<DamageEvent> = q.iter().copied().collect();

        assert_eq!(prev, vec![e1, e2]);
        assert_eq!(curr, vec![e3, e4]);
        assert_eq!(all, vec![e1, e2, e3, e4]);
    }

    #[test]
    fn event_queue_unaligned_snapshot_restore_for_align16_events() {
        let mut q = EventQueue::<DamageEvent>::new();
        let e1 = DamageEvent {
            source: 0x1111_2222_3333_4444,
            amount: 100,
        };
        let e2 = DamageEvent {
            source: 0x5555_6666_7777_8888,
            amount: 200,
        };
        q.send(e1);
        q.swap_buffers();
        q.send(e2);

        let snap_len = q.snapshot_size();
        assert_eq!(snap_len, 8 + 2 * 16);

        // Write into an unaligned subslice `&mut padded[1..1 + snap_len]`.
        let mut padded = vec![0xFFu8; snap_len + 3];
        let written = q.write_snapshot(&mut padded[1..1 + snap_len]).unwrap();
        assert_eq!(written, snap_len);

        let mut restored = EventQueue::<DamageEvent>::new();
        restored.restore_snapshot(&padded[1..1 + snap_len]).unwrap();
        assert!(restored.is_dirty());
        assert_eq!(
            restored.iter_previous().copied().collect::<Vec<_>>(),
            vec![e1]
        );
        assert_eq!(
            restored.iter_current().copied().collect::<Vec<_>>(),
            vec![e2]
        );

        // Reject truncated and oversized slices.
        assert_eq!(
            restored
                .restore_snapshot(&padded[1..1 + snap_len - 1])
                .unwrap_err()
                .code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
        assert_eq!(
            restored.restore_snapshot(&padded[1..6]).unwrap_err().code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
    }

    #[test]
    fn event_queue_zst_snapshot_restore_and_corrupt_rejection() {
        let mut q = EventQueue::<PulseEvent>::new();
        q.send(PulseEvent);
        q.send(PulseEvent);
        q.swap_buffers();
        q.send(PulseEvent);

        assert_eq!(q.snapshot_size(), 8);
        let snap = q.snapshot_to_vec().unwrap();
        assert_eq!(snap.len(), 8);
        assert_eq!(&snap[0..4], &2u32.to_le_bytes());
        assert_eq!(&snap[4..8], &1u32.to_le_bytes());

        let mut restored = EventQueue::<PulseEvent>::new();
        restored.restore_snapshot(&snap).unwrap();
        assert!(restored.is_dirty());
        assert_eq!(restored.len_previous(), 2);
        assert_eq!(restored.len_current(), 1);
        assert_eq!(restored.len(), 3);

        // Trailing payload bytes for ZST event snapshot must fail.
        let mut corrupt = snap.clone();
        corrupt.push(0);
        assert_eq!(
            restored.restore_snapshot(&corrupt).unwrap_err().code(),
            "ECS_SNAPSHOT_CORRUPT"
        );
    }

    #[test]
    fn sealed_event_store_registration_layout_parity_and_raw_queues() {
        let mut store = EventStore::new();
        assert!(!store.is_sealed());

        let dmg = store.register_native::<DamageEvent>().unwrap();
        assert_eq!(dmg.id, EventId(0));
        assert_eq!(dmg.size, 16);
        assert_eq!(dmg.align, 16);

        let pulse = store.register_native::<PulseEvent>().unwrap();
        assert_eq!(pulse.id, EventId(1023));
        assert_eq!(pulse.size, 0);
        assert_eq!(pulse.align, 1);

        // Duplicates & out-of-range native ID rejected.
        assert_eq!(
            store.register_native::<DamageEvent>().unwrap_err().code(),
            "ECS_DUPLICATE_REGISTRATION"
        );
        assert_eq!(
            store
                .register_native::<OutOfRangeEvent>()
                .unwrap_err()
                .code(),
            "ECS_INVALID_COMPONENT_LAYOUT"
        );

        // Stage gameplay events out of lexicographic order (including a ZST gameplay event).
        store.stage_gameplay("ZebraEvt", 4, 4).unwrap();
        store.stage_gameplay("AlphaEvt", 0, 1).unwrap();

        store.seal().unwrap();
        assert!(store.is_sealed());
        store.seal().unwrap(); // idempotent

        // Reject post-seal mutations.
        assert_eq!(
            store.stage_gameplay("LateEvt", 4, 4).unwrap_err(),
            EcsError::RegistrySealed
        );

        let alpha_id = store.id_by_name("AlphaEvt").unwrap();
        let zebra_id = store.id_by_name("ZebraEvt").unwrap();
        assert_eq!(alpha_id, EventId(1024));
        assert_eq!(zebra_id, EventId(1025));

        // Layout verification & mismatch errors.
        store.verify_layout(EventId(0), 16, 16).unwrap();
        assert_eq!(
            store.verify_layout(EventId(99), 4, 4).unwrap_err(),
            EcsError::UnregisteredEvent { id: 99 }
        );
        assert_eq!(
            store.queue::<WrongLayoutEvent>().unwrap_err(),
            EcsError::EventLayoutMismatch {
                id: 0,
                expected_size: 16,
                expected_align: 16,
                actual_size: 4,
                actual_align: 4,
            }
        );

        // Typed native send + raw gameplay send + swap_all_buffers + snapshot/restore.
        let ev = DamageEvent {
            source: 7,
            amount: 99,
        };
        store.send(ev).unwrap();
        store.send_raw(alpha_id, &[]).unwrap();
        store.send_raw(zebra_id, &[1, 2, 3, 4]).unwrap();

        // Wrong raw byte length rejected.
        assert_eq!(
            store.send_raw(zebra_id, &[1, 2]).unwrap_err().code(),
            "ECS_EVENT_LAYOUT_MISMATCH"
        );

        assert_eq!(
            store.dirty_ids(),
            vec![EventId(0), EventId(1024), EventId(1025)]
        );
        store.clear_dirty_bits();
        assert!(!store.any_dirty());

        store.swap_all_buffers();
        assert_eq!(
            store.dirty_ids(),
            vec![EventId(0), EventId(1024), EventId(1025)]
        );
        assert_eq!(
            store
                .queue::<DamageEvent>()
                .unwrap()
                .iter_previous()
                .copied()
                .collect::<Vec<_>>(),
            vec![ev]
        );
        assert_eq!(
            store
                .iter_raw_previous(alpha_id)
                .unwrap()
                .collect::<Vec<_>>(),
            vec![&[][..]]
        );
        assert_eq!(
            store
                .iter_raw_previous(zebra_id)
                .unwrap()
                .collect::<Vec<_>>(),
            vec![&[1, 2, 3, 4][..]]
        );

        // Snapshot and restore a raw gameplay event queue.
        let mut raw_buf = vec![0u8; store.snapshot_size(zebra_id).unwrap()];
        let written = store.snapshot_event_queue(zebra_id, &mut raw_buf).unwrap();
        assert_eq!(written, 12);

        store.clear_all();
        assert_eq!(store.iter_raw_previous(zebra_id).unwrap().len(), 0);

        store.restore_event_queue(zebra_id, &raw_buf).unwrap();
        assert_eq!(
            store
                .iter_raw_previous(zebra_id)
                .unwrap()
                .collect::<Vec<_>>(),
            vec![&[1, 2, 3, 4][..]]
        );
    }

    #[test]
    fn event_store_iterators_restore_clean_capacity_reuse_and_front_back_hash_framing() {
        // 1. Steady-state restore reuses EventQueue Vec capacities in-place.
        let mut q = EventQueue::<DamageEvent>::new();
        let e_a = DamageEvent {
            source: 1,
            amount: 10,
        };
        let e_b = DamageEvent {
            source: 2,
            amount: 20,
        };
        q.send(e_a);
        q.swap_buffers();
        q.send(e_b);
        let snap = q.snapshot_to_vec().unwrap();
        let front_cap = q.capacity_previous();
        let back_cap = q.capacity_current();
        q.restore_snapshot(&snap).unwrap();
        assert_eq!(q.capacity_previous(), front_cap);
        assert_eq!(q.capacity_current(), back_cap);

        // 2. Collision-free framing: (prev=[A], curr=[B]) != (prev=[A, B], curr=[])
        //    for both native typed events and ZST events.
        let mut store_split = EventStore::new();
        store_split.register_native::<DamageEvent>().unwrap();
        store_split.register_native::<PulseEvent>().unwrap();
        store_split.stage_gameplay("RawEvt", 4, 4).unwrap();
        store_split.seal().unwrap();
        let raw_id = store_split.id_by_name("RawEvt").unwrap();

        store_split.send(e_a).unwrap();
        store_split.swap_all_buffers();
        store_split.send(e_b).unwrap();

        let mut store_front_only = EventStore::new();
        store_front_only.register_native::<DamageEvent>().unwrap();
        store_front_only.register_native::<PulseEvent>().unwrap();
        store_front_only.stage_gameplay("RawEvt", 4, 4).unwrap();
        store_front_only.seal().unwrap();

        store_front_only.send(e_a).unwrap();
        store_front_only.send(e_b).unwrap();
        store_front_only.swap_all_buffers();

        let mut h_split = CanonicalHasher::new();
        store_split.hash_state(&mut h_split);
        let mut h_front = CanonicalHasher::new();
        store_front_only.hash_state(&mut h_front);
        assert_ne!(h_split.finalize(), h_front.finalize());

        // Same collision-freedom check for ZST events: (prev=[Z], curr=[Z]) vs (prev=[Z, Z], curr=[]).
        store_split.clear_all();
        store_front_only.clear_all();
        store_split.send(PulseEvent).unwrap();
        store_split.swap_all_buffers();
        store_split.send(PulseEvent).unwrap();

        store_front_only.send(PulseEvent).unwrap();
        store_front_only.send(PulseEvent).unwrap();
        store_front_only.swap_all_buffers();

        let mut h_zst_split = CanonicalHasher::new();
        store_split.hash_state(&mut h_zst_split);
        let mut h_zst_front = CanonicalHasher::new();
        store_front_only.hash_state(&mut h_zst_front);
        assert_ne!(h_zst_split.finalize(), h_zst_front.finalize());

        // 3. iter_ids, iter_dirty_ids, snapshot_event_queue_to, restore_event_queue_clean.
        assert_eq!(
            store_split.iter_ids().collect::<Vec<_>>(),
            vec![DamageEvent::EVENT_ID, PulseEvent::EVENT_ID, raw_id]
        );
        store_split.clear_dirty_bits();
        store_split.send_raw(raw_id, &[9, 8, 7, 6]).unwrap();
        assert_eq!(
            store_split.iter_dirty_ids().collect::<Vec<_>>(),
            vec![raw_id]
        );

        let mut buf = [0u8; 16];
        let mut sink = SliceByteSink::new(&mut buf);
        let written = store_split
            .snapshot_event_queue_to(raw_id, &mut sink)
            .unwrap();
        assert_eq!(written, 12);

        store_split
            .restore_event_queue_clean(raw_id, &buf[..written])
            .unwrap();
        assert!(!store_split.is_dirty(raw_id));
    }
}
