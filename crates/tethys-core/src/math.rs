//! Deterministic right-handed Y-up math types, constants, and float canonicalization helpers.

pub use glam::{IVec2, IVec3, Mat3, Mat4, Quat, UVec2, UVec3, Vec2, Vec3, Vec3A, Vec4};

use crate::error::{CoreError, CoreResult};

/// World right axis (`+X`) in the right-handed Y-up 1-unit = 1-meter coordinate system.
pub const WORLD_RIGHT: Vec3 = Vec3::X;

/// World up axis (`+Y`) in the right-handed Y-up 1-unit = 1-meter coordinate system.
pub const WORLD_UP: Vec3 = Vec3::Y;

/// World forward axis (`-Z`) in the right-handed Y-up 1-unit = 1-meter coordinate system.
pub const WORLD_FORWARD: Vec3 = Vec3::NEG_Z;

/// Maximum allowed deviation of `q.length_squared()` from `1.0` for unit quaternions.
pub const UNIT_QUAT_LEN_SQ_EPSILON: f32 = 1e-4;

/// Canonical quiet NaN bit pattern for `f32`.
pub const CANONICAL_F32_NAN_BITS: u32 = 0x7FC0_0000;

/// Canonical quiet NaN bit pattern for `f64`.
pub const CANONICAL_F64_NAN_BITS: u64 = 0x7FF8_0000_0000_0000;

/// Normalizes `-0.0_f32` to `+0.0_f32` while leaving all other values unchanged.
pub fn canonicalize_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Returns a canonical IEEE 754 `u32` bit representation of `v`.
///
/// Maps `-0.0` to `+0.0` (`0x0000_0000`) and all NaN payloads to [`CANONICAL_F32_NAN_BITS`].
pub fn canonical_f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        CANONICAL_F32_NAN_BITS
    } else if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Returns a canonical IEEE 754 `u64` bit representation of `v`.
///
/// Maps `-0.0` to `+0.0` (`0x0000_0000_0000_0000`) and all NaN payloads to
/// [`CANONICAL_F64_NAN_BITS`].
pub fn canonical_f64_bits(v: f64) -> u64 {
    if v.is_nan() {
        CANONICAL_F64_NAN_BITS
    } else if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Validates that an `f32` scalar is finite (neither NaN nor infinite).
pub fn ensure_finite_f32(v: f32, label: &'static str) -> CoreResult<f32> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(CoreError::NonFiniteValue { label })
    }
}

/// Validates that all components of a [`Vec3`] are finite.
pub fn ensure_finite_vec3(v: Vec3, label: &'static str) -> CoreResult<Vec3> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(CoreError::NonFiniteValue { label })
    }
}

/// Validates that a [`Quat`] has finite components and unit length within
/// [`UNIT_QUAT_LEN_SQ_EPSILON`].
pub fn ensure_unit_quat(q: Quat) -> CoreResult<Quat> {
    if !q.is_finite() {
        return Err(CoreError::NonFiniteValue {
            label: "quaternion",
        });
    }
    let len_sq = q.length_squared();
    if (len_sq - 1.0).abs() <= UNIT_QUAT_LEN_SQ_EPSILON {
        Ok(q)
    } else {
        Err(CoreError::UnnormalizedQuaternion {
            length_sq_bits: canonical_f32_bits(len_sq),
        })
    }
}
