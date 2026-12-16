//! Deterministic, snapshotable, lock-free-forkable simulation PRNG built on `ChaCha8Rng`.

use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};

use crate::error::{CoreError, CoreResult};
use crate::hash::StateHasher;

const FORK_DOMAIN: &[u8] = b"tethys.sim_rng.fork.v1";

/// Serializable snapshot of a [`SimRng`]'s complete internal cursor state.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SimRngState {
    /// 256-bit ChaCha8 seed.
    pub seed: [u8; 32],
    /// 64-bit ChaCha8 stream selector.
    pub stream: u64,
    /// 128-bit ChaCha8 word position offset.
    pub word_pos: u128,
}

/// Deterministic simulation PRNG with exact snapshot/restore and lock-free domain-separated forking.
#[derive(Clone, Debug)]
pub struct SimRng {
    inner: ChaCha8Rng,
}

impl SimRng {
    /// Creates a [`SimRng`] directly from a 32-byte seed.
    pub fn from_seed_bytes(seed: [u8; 32]) -> Self {
        Self {
            inner: ChaCha8Rng::from_seed(seed),
        }
    }

    /// Creates a [`SimRng`] deterministically from a 64-bit integer seed.
    pub fn from_seed_u64(seed: u64) -> Self {
        Self {
            inner: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Reconstructs a [`SimRng`] from an exact [`SimRngState`] snapshot.
    pub fn from_state(state: &SimRngState) -> Self {
        let mut inner = ChaCha8Rng::from_seed(state.seed);
        inner.set_stream(state.stream);
        inner.set_word_pos(state.word_pos);
        Self { inner }
    }

    /// Captures the exact internal seed, stream, and word position for rollback or hashing.
    pub fn snapshot(&self) -> SimRngState {
        SimRngState {
            seed: self.inner.get_seed(),
            stream: self.inner.get_stream(),
            word_pos: self.inner.get_word_pos(),
        }
    }

    /// Restores this generator to an exact [`SimRngState`] snapshot.
    pub fn restore(&mut self, state: &SimRngState) {
        *self = Self::from_state(state);
    }

    /// Derives a collision-free child [`SimRng`] for `stream_id` without mutating `self`.
    ///
    /// Uses domain-separated BLAKE3 hashing over the parent's seed, stream, current
    /// `word_pos`, and `stream_id`, then sets the child stream to `stream_id` and
    /// `word_pos` to `0`.
    pub fn fork(&self, stream_id: u64) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(FORK_DOMAIN);
        hasher.update(&self.inner.get_seed());
        hasher.update(&self.inner.get_stream().to_le_bytes());
        hasher.update(&self.inner.get_word_pos().to_le_bytes());
        hasher.update(&stream_id.to_le_bytes());
        let child_seed = *hasher.finalize().as_bytes();

        let mut child = ChaCha8Rng::from_seed(child_seed);
        child.set_stream(stream_id);
        child.set_word_pos(0);
        Self { inner: child }
    }

    /// Generates the next deterministic `u32`.
    pub fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    /// Generates the next deterministic `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    /// Generates a deterministic boolean with equal probability for `true` and `false`.
    pub fn next_bool(&mut self) -> bool {
        (self.next_u32() & 1) != 0
    }

    /// Generates a deterministic `f32` uniformly in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        const SCALE: f32 = 1.0_f32 / ((1u32 << 24) as f32);
        ((self.next_u32() >> 8) as f32) * SCALE
    }

    /// Generates a deterministic `f64` uniformly in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0_f64 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates an unbiased deterministic `u32` in `[min, max_exclusive)`.
    pub fn range_u32(&mut self, min: u32, max_exclusive: u32) -> CoreResult<u32> {
        if min >= max_exclusive {
            return Err(CoreError::InvalidRange { label: "range_u32" });
        }
        let span = max_exclusive - min;
        let offset = self.next_u32_bounded(span);
        Ok(min + offset)
    }

    /// Generates an unbiased deterministic `i32` in `[min, max_exclusive)` without signed overflow.
    pub fn range_i32(&mut self, min: i32, max_exclusive: i32) -> CoreResult<i32> {
        if min >= max_exclusive {
            return Err(CoreError::InvalidRange { label: "range_i32" });
        }
        let span = max_exclusive.wrapping_sub(min) as u32;
        let offset = self.next_u32_bounded(span);
        Ok(min.wrapping_add(offset as i32))
    }

    /// Generates a deterministic `f32` in `[min, max)` without using hardware FMA (`mul_add`).
    pub fn range_f32(&mut self, min: f32, max: f32) -> CoreResult<f32> {
        if !min.is_finite() || !max.is_finite() {
            return Err(CoreError::NonFiniteValue { label: "range_f32" });
        }
        if min >= max {
            return Err(CoreError::InvalidRange { label: "range_f32" });
        }
        let span = max - min;
        if !span.is_finite() {
            return Err(CoreError::InvalidRange { label: "range_f32" });
        }
        let t = self.next_f32();
        let mut value = min + t * span;
        if value >= max {
            value = prev_finite_f32(max);
        }
        if value < min {
            value = min;
        }
        Ok(value)
    }

    /// Feeds this generator's canonical snapshot state into `hasher`.
    pub fn update_hash(&self, hasher: &mut StateHasher) {
        hasher.update_rng_state(&self.snapshot());
    }

    /// Unbiased rejection sampling for `0..span` (`span >= 1`).
    fn next_u32_bounded(&mut self, span: u32) -> u32 {
        let threshold = span.wrapping_neg() % span;
        loop {
            let candidate = self.next_u32();
            if candidate >= threshold {
                return candidate % span;
            }
        }
    }
}

/// Returns the greatest finite `f32` strictly less than `x` (MSRV 1.85.0 compatible).
///
/// Caller must guarantee `x` is finite and strictly greater than `f32::MIN`.
#[inline]
fn prev_finite_f32(x: f32) -> f32 {
    if x == 0.0 {
        f32::from_bits(0x8000_0001)
    } else if x > 0.0 {
        f32::from_bits(x.to_bits() - 1)
    } else {
        f32::from_bits(x.to_bits() + 1)
    }
}
