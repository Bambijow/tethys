//! Generational, `Pod`/`Zeroable`, Slot-0-safe `u32` typed handles.

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;

use crate::error::{CoreError, CoreResult};

/// A 32-bit typed generational handle packing a 20-bit slot index and 12-bit generation.
///
/// Bit layout inside `u32`:
/// - Bits `0..20`: slot index (`0..=Self::MAX_INDEX`, up to 1,048,576 slots).
/// - Bits `20..32`: generation (`1..=Self::MAX_GENERATION`, `1..=4094`).
///
/// Both generation `0` (including all-zeroes `bytemuck::Zeroable::zeroed()`) and
/// generation `0x0FFF` (including [`Handle::INVALID`] = `u32::MAX`) are invalid.
#[repr(transparent)]
pub struct Handle<T> {
    raw: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    /// Number of low bits reserved for the slot index.
    pub const INDEX_BITS: u32 = 20;

    /// Maximum representable slot index (`0x000F_FFFF`).
    pub const MAX_INDEX: u32 = (1 << Self::INDEX_BITS) - 1;

    /// Number of high bits reserved for the generation counter.
    pub const GENERATION_BITS: u32 = 12;

    /// Maximum valid generation (`0x0FFE` = 4094). Generation `0` and `0x0FFF` are invalid.
    pub const MAX_GENERATION: u16 = ((1u32 << Self::GENERATION_BITS) - 2) as u16;

    /// Canonical invalid sentinel handle (`u32::MAX`).
    pub const INVALID: Self = Self {
        raw: u32::MAX,
        _marker: PhantomData,
    };

    /// Constructs a validated generational handle from `index` and `generation`.
    ///
    /// Rejects `index > MAX_INDEX`, `generation == 0`, and `generation > MAX_GENERATION`
    /// with [`CoreError::InvalidHandle`].
    pub fn new(index: u32, generation: u16) -> CoreResult<Self> {
        if index > Self::MAX_INDEX || generation == 0 || generation > Self::MAX_GENERATION {
            return Err(CoreError::InvalidHandle { index, generation });
        }
        let raw = (u32::from(generation) << Self::INDEX_BITS) | index;
        Ok(Self {
            raw,
            _marker: PhantomData,
        })
    }

    /// Reconstructs a handle directly from its packed `u32` representation.
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            raw,
            _marker: PhantomData,
        }
    }

    /// Returns the packed `u32` representation of this handle.
    pub const fn raw(self) -> u32 {
        self.raw
    }

    /// Returns `true` if this handle carries a valid generation (`1..=MAX_GENERATION`).
    ///
    /// Returns `false` for `0` (`bytemuck::Zeroable::zeroed()`), `u32::MAX` (`Handle::INVALID`),
    /// and any bit pattern whose top 12 bits are `0` or `0x0FFF`.
    pub const fn is_valid(self) -> bool {
        let generation = (self.raw >> Self::INDEX_BITS) as u16;
        self.raw != u32::MAX && generation != 0 && generation <= Self::MAX_GENERATION
    }

    /// Returns the 20-bit slot index if the handle is valid, or `None` if invalid.
    pub const fn index(self) -> Option<u32> {
        if self.is_valid() {
            Some(self.raw & Self::MAX_INDEX)
        } else {
            None
        }
    }

    /// Returns the 12-bit generation if the handle is valid, or `None` if invalid.
    pub const fn generation(self) -> Option<u16> {
        if self.is_valid() {
            Some((self.raw >> Self::INDEX_BITS) as u16)
        } else {
            None
        }
    }

    /// Fills `buf` with [`Handle::INVALID`].
    pub fn fill_invalid(buf: &mut [Self]) {
        buf.fill(Self::INVALID);
    }
}

impl<T> Default for Handle<T> {
    fn default() -> Self {
        Self::INVALID
    }
}

impl<T> Copy for Handle<T> {}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl<T> Eq for Handle<T> {}

impl<T> PartialOrd for Handle<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Handle<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.raw.cmp(&other.raw)
    }
}

impl<T> Hash for Handle<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.raw.hash(state);
    }
}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let (Some(index), Some(generation)) = (self.index(), self.generation()) {
            f.debug_struct("Handle")
                .field("index", &index)
                .field("generation", &generation)
                .finish()
        } else {
            f.debug_struct("Handle")
                .field("invalid_raw", &format_args!("0x{:08x}", self.raw))
                .finish()
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<Handle<()>>() == 4);
    assert!(core::mem::align_of::<Handle<()>>() == 4);
};

#[allow(unsafe_code)]
mod bytemuck_impls {
    use super::Handle;

    // SAFETY: `Handle<T>` is `#[repr(transparent)]` over a single `u32` field and a
    // zero-sized `PhantomData<fn() -> T>`. All-zeroes (`0x0000_0000`) is a valid `u32`
    // and intentionally decodes to generation `0` (`is_valid() == false`), preserving
    // Slot-0 safety for zero-initialized buffers.
    unsafe impl<T: 'static> bytemuck::Zeroable for Handle<T> {}

    // SAFETY: `Handle<T>` is `#[repr(transparent)]` over `u32` with zero padding bytes
    // (verified at compile time to have size 4 and alignment 4), implements `Copy`, and
    // accepts every `u32` bit pattern without violating any memory safety invariant.
    unsafe impl<T: 'static> bytemuck::Pod for Handle<T> {}
}
