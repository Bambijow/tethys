//! Deterministic 256-bit state digests and canonical length-prefixed BLAKE3 hashing.

use core::fmt;

use crate::error::{CoreError, CoreResult};
use crate::handle::Handle;
use crate::math::{
    Mat3, Mat4, Quat, Vec2, Vec3, Vec3A, Vec4, canonical_f32_bits, canonical_f64_bits,
};
use crate::rng::SimRngState;
use crate::tick::FixedTick;

/// 32-byte deterministic BLAKE3 digest of simulation state.
#[repr(transparent)]
#[derive(
    Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct StateHash([u8; 32]);

const _: () = {
    assert!(core::mem::size_of::<StateHash>() == 32);
    assert!(core::mem::align_of::<StateHash>() == 1);
};

impl StateHash {
    /// All-zero 32-byte digest sentinel.
    pub const ZERO: Self = Self([0u8; 32]);

    /// Constructs a [`StateHash`] from raw digest bytes.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Returns a reference to the underlying 32 digest bytes.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encodes the digest as a 64-character lowercase hexadecimal string.
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &byte in &self.0 {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }

    /// Parses a 64-character hexadecimal string into a [`StateHash`].
    pub fn from_hex(s: &str) -> CoreResult<Self> {
        let raw = s.as_bytes();
        if raw.len() != 64 {
            return Err(CoreError::InvalidHashHex {
                reason: "expected 64 hexadecimal characters",
            });
        }

        let mut bytes = [0u8; 32];
        for (idx, chunk) in raw.chunks_exact(2).enumerate() {
            let hi = decode_hex_nibble(chunk[0])?;
            let lo = decode_hex_nibble(chunk[1])?;
            bytes[idx] = (hi << 4) | lo;
        }
        Ok(Self(bytes))
    }
}

impl fmt::Display for StateHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for &byte in &self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

fn decode_hex_nibble(byte: u8) -> CoreResult<u8> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(CoreError::InvalidHashHex {
            reason: "contains non-hexadecimal character",
        }),
    }
}

/// Canonical, length-prefixed BLAKE3 state hasher for cross-architecture determinism.
///
/// Intentionally omits any blanket `update_pod<T: Pod>` method so struct padding bytes,
/// SIMD unused lanes (such as [`Vec3A`]), signed zeros (`-0.0`), and platform-specific
/// NaN bit payloads can never leak into a state digest.
#[derive(Clone, Debug)]
pub struct StateHasher {
    inner: blake3::Hasher,
}

impl Default for StateHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl StateHasher {
    /// Creates a new empty [`StateHasher`].
    pub fn new() -> Self {
        Self {
            inner: blake3::Hasher::new(),
        }
    }

    /// Feeds a canonical single-byte boolean (`0` or `1`).
    pub fn update_bool(&mut self, v: bool) {
        self.inner.update(&[u8::from(v)]);
    }

    /// Feeds a `u8`.
    pub fn update_u8(&mut self, v: u8) {
        self.inner.update(&[v]);
    }

    /// Feeds a little-endian `u16`.
    pub fn update_u16(&mut self, v: u16) {
        self.inner.update(&v.to_le_bytes());
    }

    /// Feeds a little-endian `u32`.
    pub fn update_u32(&mut self, v: u32) {
        self.inner.update(&v.to_le_bytes());
    }

    /// Feeds a little-endian `u64`.
    pub fn update_u64(&mut self, v: u64) {
        self.inner.update(&v.to_le_bytes());
    }

    /// Feeds a little-endian `u128`.
    pub fn update_u128(&mut self, v: u128) {
        self.inner.update(&v.to_le_bytes());
    }

    /// Feeds a little-endian `i32`.
    pub fn update_i32(&mut self, v: i32) {
        self.inner.update(&v.to_le_bytes());
    }

    /// Feeds a little-endian `i64`.
    pub fn update_i64(&mut self, v: i64) {
        self.inner.update(&v.to_le_bytes());
    }

    /// Feeds an `f32` normalized via [`canonical_f32_bits`] in little-endian byte order.
    pub fn update_f32_canonical(&mut self, v: f32) {
        self.update_u32(canonical_f32_bits(v));
    }

    /// Feeds an `f64` normalized via [`canonical_f64_bits`] in little-endian byte order.
    pub fn update_f64_canonical(&mut self, v: f64) {
        self.update_u64(canonical_f64_bits(v));
    }

    /// Feeds a length-prefixed byte slice (`(len as u64).to_le_bytes()` followed by bytes).
    pub fn update_bytes(&mut self, bytes: &[u8]) {
        self.update_u64(bytes.len() as u64);
        self.inner.update(bytes);
    }

    /// Feeds a length-prefixed UTF-8 string slice.
    pub fn update_str(&mut self, s: &str) {
        self.update_bytes(s.as_bytes());
    }

    /// Feeds a length-prefixed slice of little-endian `u32` values.
    pub fn update_u32_slice(&mut self, values: &[u32]) {
        self.update_u64(values.len() as u64);
        for &v in values {
            self.update_u32(v);
        }
    }

    /// Feeds a length-prefixed slice of canonicalized `f32` values.
    pub fn update_f32_slice(&mut self, values: &[f32]) {
        self.update_u64(values.len() as u64);
        for &v in values {
            self.update_f32_canonical(v);
        }
    }

    /// Feeds a fixed 32-byte [`StateHash`].
    pub fn update_hash(&mut self, hash: &StateHash) {
        self.inner.update(hash.as_bytes());
    }

    /// Feeds a generational [`Handle`] via its raw little-endian `u32` representation.
    pub fn update_handle<T>(&mut self, handle: Handle<T>) {
        self.update_u32(handle.raw());
    }

    /// Feeds a [`FixedTick`] as canonical little-endian `(tick, dt_num, dt_den)`.
    pub fn update_fixed_tick(&mut self, tick: FixedTick) {
        self.update_u64(tick.tick());
        self.update_u32(tick.dt_num());
        self.update_u32(tick.dt_den());
    }

    /// Feeds a [`SimRngState`] as fixed 32-byte `seed`, little-endian `stream`, and `word_pos`.
    pub fn update_rng_state(&mut self, state: &SimRngState) {
        self.inner.update(&state.seed);
        self.update_u64(state.stream);
        self.update_u128(state.word_pos);
    }

    /// Feeds a [`Vec2`] component-wise (`x`, `y`) through [`Self::update_f32_canonical`].
    pub fn update_vec2(&mut self, v: Vec2) {
        self.update_f32_canonical(v.x);
        self.update_f32_canonical(v.y);
    }

    /// Feeds a [`Vec3`] component-wise (`x`, `y`, `z`) through [`Self::update_f32_canonical`].
    pub fn update_vec3(&mut self, v: Vec3) {
        self.update_f32_canonical(v.x);
        self.update_f32_canonical(v.y);
        self.update_f32_canonical(v.z);
    }

    /// Feeds a [`Vec3A`] component-wise (`x`, `y`, `z`), explicitly skipping the padding lane.
    pub fn update_vec3a(&mut self, v: Vec3A) {
        self.update_f32_canonical(v.x);
        self.update_f32_canonical(v.y);
        self.update_f32_canonical(v.z);
    }

    /// Feeds a [`Vec4`] component-wise (`x`, `y`, `z`, `w`) through [`Self::update_f32_canonical`].
    pub fn update_vec4(&mut self, v: Vec4) {
        self.update_f32_canonical(v.x);
        self.update_f32_canonical(v.y);
        self.update_f32_canonical(v.z);
        self.update_f32_canonical(v.w);
    }

    /// Feeds a [`Quat`] component-wise (`x`, `y`, `z`, `w`) through [`Self::update_f32_canonical`].
    pub fn update_quat(&mut self, q: Quat) {
        self.update_f32_canonical(q.x);
        self.update_f32_canonical(q.y);
        self.update_f32_canonical(q.z);
        self.update_f32_canonical(q.w);
    }

    /// Feeds a [`Mat3`] column-wise (`x_axis`, `y_axis`, `z_axis`) via [`Self::update_vec3`].
    pub fn update_mat3(&mut self, m: Mat3) {
        self.update_vec3(m.x_axis);
        self.update_vec3(m.y_axis);
        self.update_vec3(m.z_axis);
    }

    /// Feeds a [`Mat4`] column-wise (`x_axis`, `y_axis`, `z_axis`, `w_axis`) via
    /// [`Self::update_vec4`].
    pub fn update_mat4(&mut self, m: Mat4) {
        self.update_vec4(m.x_axis);
        self.update_vec4(m.y_axis);
        self.update_vec4(m.z_axis);
        self.update_vec4(m.w_axis);
    }

    /// Finalizes and returns the 32-byte [`StateHash`] without consuming the hasher.
    pub fn finalize(&self) -> StateHash {
        StateHash(*self.inner.finalize().as_bytes())
    }

    /// Consumes the hasher and returns the finalized 32-byte [`StateHash`].
    pub fn finish(self) -> StateHash {
        self.finalize()
    }
}
