//! Immutable simulation-plane animation clips, markers, and deterministic channel sampling.
//!
//! All sampling uses deterministic `glam` (`scalar-math` + `libm`) operations and canonicalizes
//! `-0.0 -> +0.0` via [`tethys_core::math::canonicalize_zero_f32`].

use tethys_core::math::{Quat, Vec3, Vec4, canonicalize_zero_f32};

use crate::components::{anim_clip_id, anim_event_id};
use crate::error::{SimError, SimResult};

/// Fixed-point Q16 unit corresponding to exactly 1.0 animation tick (`2^16 = 65536`).
pub const Q16_ONE: u64 = 65_536;

/// Target local TRS property driven by a [`SimAnimChannel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimAnimProperty {
    /// Joint local translation (`[x, y, z]`, 3 floats per keyframe).
    Translation,
    /// Joint local unit rotation quaternion (`[x, y, z, w]`, 4 floats per keyframe).
    Rotation,
    /// Joint local scale (`[sx, sy, sz]`, 3 floats per keyframe).
    Scale,
}

/// Alias for [`SimAnimProperty`] matching RFC-002 naming.
pub type AnimTargetProperty = SimAnimProperty;

impl SimAnimProperty {
    /// Number of scalar `f32` components per keyframe value for this property.
    #[inline]
    pub const fn component_count(self) -> usize {
        match self {
            Self::Translation | Self::Scale => 3,
            Self::Rotation => 4,
        }
    }

    /// Dense slot index (`0 = Translation`, `1 = Rotation`, `2 = Scale`) for per-joint lookup.
    #[inline]
    pub const fn slot_index(self) -> usize {
        match self {
            Self::Translation => 0,
            Self::Rotation => 1,
            Self::Scale => 2,
        }
    }

    /// Stable discriminant byte used for canonical library hashing.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Translation => 0,
            Self::Rotation => 1,
            Self::Scale => 2,
        }
    }
}

/// Keyframe interpolation mode for a [`SimAnimChannel`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimAnimInterpolation {
    /// Piecewise linear interpolation (`Vec3::lerp` / shortest-arc `Quat::slerp`).
    Linear,
    /// Piecewise constant step hold until the next keyframe.
    Step,
    /// Hermite cubic spline interpolation (`(in_tangent, value, out_tangent)` per keyframe).
    CubicSpline,
}

/// Alias for [`SimAnimInterpolation`] matching RFC-002 naming.
pub type AnimInterpolation = SimAnimInterpolation;

impl SimAnimInterpolation {
    /// Value tuple multiplier per keyframe (`1` for `Linear`/`Step`, `3` for `CubicSpline`).
    #[inline]
    pub const fn value_multiplier(self) -> usize {
        match self {
            Self::Linear | Self::Step => 1,
            Self::CubicSpline => 3,
        }
    }

    /// Stable discriminant byte used for canonical library hashing.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Linear => 0,
            Self::Step => 1,
            Self::CubicSpline => 2,
        }
    }
}

/// Authored deterministic event marker inside an [`AnimClip`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SimAnimMarker {
    /// Animation tick at which this marker triggers.
    pub tick: u32,
    /// Deterministic 32-bit BLAKE3-LE marker event identifier (see [`anim_event_id`]).
    pub event_id: u32,
    /// Human-readable marker name (e.g. `"hitbox_open"`).
    pub name: String,
}

/// Alias for [`SimAnimMarker`] matching RFC-002 naming.
pub type AnimMarker = SimAnimMarker;

impl SimAnimMarker {
    /// Constructs a [`SimAnimMarker`] at `tick`, hashing `name` via [`anim_event_id`].
    pub fn new(tick: u32, name: impl Into<String>) -> Self {
        let name = name.into();
        let event_id = anim_event_id(&name);
        Self {
            tick,
            event_id,
            name,
        }
    }

    /// Constructs a [`SimAnimMarker`] with an explicit precomputed `event_id`.
    pub fn with_event_id(tick: u32, event_id: u32, name: impl Into<String>) -> Self {
        Self {
            tick,
            event_id,
            name: name.into(),
        }
    }
}

/// Single joint-property keyframe curve stored inside an [`AnimClip`].
#[derive(Clone, Debug, PartialEq)]
pub struct SimAnimChannel {
    /// Target joint index within the clip's [`super::SimSkeleton`].
    pub joint_index: u32,
    /// Target TRS property (`Translation`, `Rotation`, or `Scale`).
    pub property: SimAnimProperty,
    /// Keyframe interpolation mode (`Linear`, `Step`, or `CubicSpline`).
    pub interpolation: SimAnimInterpolation,
    /// Monotonically non-decreasing keyframe timestamps in seconds.
    pub times_s: Vec<f32>,
    /// Packed keyframe payload values (canonicalized `-0.0 -> +0.0`).
    pub values: Vec<f32>,
}

/// Alias for [`SimAnimChannel`] matching RFC-002 naming.
pub type AnimChannel = SimAnimChannel;

#[inline]
fn read_vec3_at(values: &[f32], base: usize) -> Vec3 {
    Vec3::new(values[base], values[base + 1], values[base + 2])
}

#[inline]
fn read_vec4_at(values: &[f32], base: usize) -> Vec4 {
    Vec4::new(
        values[base],
        values[base + 1],
        values[base + 2],
        values[base + 3],
    )
}

#[inline]
pub(crate) fn canonical_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        canonicalize_zero_f32(v.x),
        canonicalize_zero_f32(v.y),
        canonicalize_zero_f32(v.z),
    )
}

#[inline]
pub(crate) fn normalize_quat_safe(v: Vec4) -> Quat {
    let q = Quat::from_xyzw(v.x, v.y, v.z, v.w);
    let len_sq = q.length_squared();
    if q.is_finite() && len_sq.is_finite() && len_sq > 1e-12 {
        let n = q.normalize();
        Quat::from_xyzw(
            canonicalize_zero_f32(n.x),
            canonicalize_zero_f32(n.y),
            canonicalize_zero_f32(n.z),
            canonicalize_zero_f32(n.w),
        )
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn value_offset(keyframe: usize, comps: usize, interpolation: SimAnimInterpolation) -> usize {
    match interpolation {
        SimAnimInterpolation::Step | SimAnimInterpolation::Linear => keyframe * comps,
        SimAnimInterpolation::CubicSpline => (keyframe * 3 + 1) * comps,
    }
}

impl SimAnimChannel {
    /// Validates timestamp monotonicity, finiteness, and packed value buffer length.
    pub fn validate(&self) -> SimResult<()> {
        if self.times_s.is_empty() {
            return Err(SimError::InvalidAnimation {
                reason: format!(
                    "channel for joint {} has empty times_s keyframe array",
                    self.joint_index
                ),
            });
        }
        let mut prev_t = f32::NEG_INFINITY;
        for (idx, &t) in self.times_s.iter().enumerate() {
            if !t.is_finite() {
                return Err(SimError::InvalidAnimation {
                    reason: format!(
                        "channel for joint {} has non-finite timestamp at keyframe {idx}",
                        self.joint_index
                    ),
                });
            }
            if t < prev_t {
                return Err(SimError::InvalidAnimation {
                    reason: format!(
                        "channel for joint {} has non-monotonic timestamp {t} < {prev_t} at keyframe {idx}",
                        self.joint_index
                    ),
                });
            }
            prev_t = t;
        }

        let comps = self.property.component_count();
        let mult = self.interpolation.value_multiplier();
        let expected_len = self
            .times_s
            .len()
            .checked_mul(comps)
            .and_then(|v| v.checked_mul(mult))
            .ok_or_else(|| SimError::InvalidAnimation {
                reason: format!(
                    "channel for joint {} value buffer length overflow",
                    self.joint_index
                ),
            })?;
        if self.values.len() != expected_len {
            return Err(SimError::InvalidAnimation {
                reason: format!(
                    "channel for joint {} has values length {}, expected {expected_len}",
                    self.joint_index,
                    self.values.len()
                ),
            });
        }
        for (idx, &v) in self.values.iter().enumerate() {
            if !v.is_finite() {
                return Err(SimError::InvalidAnimation {
                    reason: format!(
                        "channel for joint {} has non-finite value at index {idx}",
                        self.joint_index
                    ),
                });
            }
        }
        Ok(())
    }

    /// Normalizes all `-0.0` timestamps and values to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        for t in &mut self.times_s {
            *t = canonicalize_zero_f32(*t);
        }
        for v in &mut self.values {
            *v = canonicalize_zero_f32(*v);
        }
    }

    /// Deterministically samples a 3-component (`Translation` or `Scale`) channel at `sample_t`.
    pub fn sample_vec3(&self, sample_t: f32) -> Vec3 {
        let n = self.times_s.len();
        if n == 0 {
            return Vec3::ZERO;
        }
        let sampled = if n == 1 || sample_t <= self.times_s[0] {
            read_vec3_at(&self.values, value_offset(0, 3, self.interpolation))
        } else if sample_t >= self.times_s[n - 1] {
            read_vec3_at(&self.values, value_offset(n - 1, 3, self.interpolation))
        } else {
            let hi = self.times_s.partition_point(|&t| t <= sample_t);
            let lo = hi - 1;
            match self.interpolation {
                SimAnimInterpolation::Step => read_vec3_at(&self.values, lo * 3),
                SimAnimInterpolation::Linear => {
                    let t0 = self.times_s[lo];
                    let t1 = self.times_s[hi];
                    let dt = t1 - t0;
                    let u = if dt > 1e-12 {
                        ((sample_t - t0) / dt).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let v0 = read_vec3_at(&self.values, lo * 3);
                    let v1 = read_vec3_at(&self.values, hi * 3);
                    v0.lerp(v1, u)
                }
                SimAnimInterpolation::CubicSpline => {
                    let t0 = self.times_s[lo];
                    let t1 = self.times_s[hi];
                    let dt = t1 - t0;
                    if dt <= 1e-12 {
                        read_vec3_at(&self.values, (lo * 3 + 1) * 3)
                    } else {
                        let u = ((sample_t - t0) / dt).clamp(0.0, 1.0);
                        let u2 = u * u;
                        let u3 = u2 * u;
                        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                        let h10 = u3 - 2.0 * u2 + u;
                        let h01 = -2.0 * u3 + 3.0 * u2;
                        let h11 = u3 - u2;

                        let v_lo = read_vec3_at(&self.values, (lo * 3 + 1) * 3);
                        let out_lo = read_vec3_at(&self.values, (lo * 3 + 2) * 3);
                        let in_hi = read_vec3_at(&self.values, (hi * 3) * 3);
                        let v_hi = read_vec3_at(&self.values, (hi * 3 + 1) * 3);
                        v_lo * h00 + out_lo * (dt * h10) + v_hi * h01 + in_hi * (dt * h11)
                    }
                }
            }
        };
        canonical_vec3(sampled)
    }

    /// Deterministically samples a 4-component (`Rotation`) quaternion channel at `sample_t`.
    pub fn sample_quat(&self, sample_t: f32) -> Quat {
        let n = self.times_s.len();
        if n == 0 {
            return Quat::IDENTITY;
        }
        if n == 1 || sample_t <= self.times_s[0] {
            return normalize_quat_safe(read_vec4_at(
                &self.values,
                value_offset(0, 4, self.interpolation),
            ));
        }
        if sample_t >= self.times_s[n - 1] {
            return normalize_quat_safe(read_vec4_at(
                &self.values,
                value_offset(n - 1, 4, self.interpolation),
            ));
        }
        let hi = self.times_s.partition_point(|&t| t <= sample_t);
        let lo = hi - 1;
        match self.interpolation {
            SimAnimInterpolation::Step => normalize_quat_safe(read_vec4_at(&self.values, lo * 4)),
            SimAnimInterpolation::Linear => {
                let t0 = self.times_s[lo];
                let t1 = self.times_s[hi];
                let dt = t1 - t0;
                let u = if dt > 1e-12 {
                    ((sample_t - t0) / dt).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let q0 = normalize_quat_safe(read_vec4_at(&self.values, lo * 4));
                let mut q1 = normalize_quat_safe(read_vec4_at(&self.values, hi * 4));
                if q0.dot(q1) < 0.0 {
                    q1 = -q1;
                }
                let q = q0.slerp(q1, u);
                normalize_quat_safe(Vec4::new(q.x, q.y, q.z, q.w))
            }
            SimAnimInterpolation::CubicSpline => {
                let t0 = self.times_s[lo];
                let t1 = self.times_s[hi];
                let dt = t1 - t0;
                if dt <= 1e-12 {
                    return normalize_quat_safe(read_vec4_at(&self.values, (lo * 3 + 1) * 4));
                }
                let u = ((sample_t - t0) / dt).clamp(0.0, 1.0);
                let u2 = u * u;
                let u3 = u2 * u;
                let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                let h10 = u3 - 2.0 * u2 + u;
                let h01 = -2.0 * u3 + 3.0 * u2;
                let h11 = u3 - u2;

                let v_lo = read_vec4_at(&self.values, (lo * 3 + 1) * 4);
                let out_lo = read_vec4_at(&self.values, (lo * 3 + 2) * 4);
                let in_hi = read_vec4_at(&self.values, (hi * 3) * 4);
                let v_hi = read_vec4_at(&self.values, (hi * 3 + 1) * 4);
                let res = v_lo * h00 + out_lo * (dt * h10) + v_hi * h01 + in_hi * (dt * h11);
                normalize_quat_safe(res)
            }
        }
    }
}

/// Immutable simulation-plane animation clip containing sorted event markers and joint channels.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimClip {
    /// Deterministic 32-bit clip handle (`anim_clip_id(&name)` when built with [`Self::new`]).
    pub handle: u32,
    /// Human-readable clip name.
    pub name: String,
    /// Total clip length in whole animation ticks.
    pub duration_ticks: u32,
    /// Total clip length in seconds.
    pub duration_s: f32,
    /// Default looping preference authored on the clip asset.
    pub looping: bool,
    /// Optional [`super::SimSkeleton`] identifier associated with this clip.
    pub skeleton_id: Option<u32>,
    /// Authored event markers sorted strictly by `(tick, event_id)`.
    pub markers: Vec<SimAnimMarker>,
    /// Joint TRS animation channels.
    pub channels: Vec<SimAnimChannel>,
}

impl AnimClip {
    /// Constructs, validates, and normalizes an [`AnimClip`] with handle `anim_clip_id(&name)`,
    /// sorting `markers` strictly by `(tick, event_id)` and canonicalizing all `-0.0` floats.
    pub fn new(
        name: impl Into<String>,
        duration_ticks: u32,
        duration_s: f32,
        looping: bool,
        skeleton_id: Option<u32>,
        markers: Vec<SimAnimMarker>,
        channels: Vec<SimAnimChannel>,
    ) -> SimResult<Self> {
        let name = name.into();
        let handle = anim_clip_id(&name);
        let mut clip = Self {
            handle,
            name,
            duration_ticks,
            duration_s,
            looping,
            skeleton_id,
            markers,
            channels,
        };
        clip.validate_and_normalize()?;
        Ok(clip)
    }

    /// Validates handle, duration, and channels, canonicalizes `-0.0 -> +0.0`, populates missing
    /// marker `event_id`s from marker names when zero, and sorts `markers` by `(tick, event_id)`.
    pub fn validate_and_normalize(&mut self) -> SimResult<()> {
        if self.handle == 0 {
            self.handle = anim_clip_id(&self.name);
        }
        if self.handle == 0 {
            return Err(SimError::InvalidAnimation {
                reason:
                    "animation clip handle must be non-zero (provide a non-empty name or handle)"
                        .to_owned(),
            });
        }
        if !self.duration_s.is_finite() || self.duration_s < 0.0 {
            return Err(SimError::InvalidAnimation {
                reason: format!(
                    "animation clip '{}' has invalid duration_s {}",
                    self.name, self.duration_s
                ),
            });
        }
        self.duration_s = canonicalize_zero_f32(self.duration_s);

        for marker in &mut self.markers {
            if marker.tick > self.duration_ticks {
                return Err(SimError::InvalidAnimation {
                    reason: format!(
                        "animation clip '{}' has marker '{}' at tick {} exceeding duration_ticks {}",
                        self.name, marker.name, marker.tick, self.duration_ticks
                    ),
                });
            }
            if marker.event_id == 0 && !marker.name.trim().is_empty() {
                marker.event_id = anim_event_id(&marker.name);
            }
        }
        self.markers
            .sort_by(|a, b| (a.tick, a.event_id, &a.name).cmp(&(b.tick, b.event_id, &b.name)));

        for ch in &mut self.channels {
            ch.validate()?;
            ch.canonicalize();
        }
        Ok(())
    }

    /// Maps fixed-point `(time_ticks, sub_tick_q16)` into canonical clip sample time in seconds
    /// (`[0.0, duration_s]`).
    #[inline]
    pub fn sample_time_seconds(&self, time_ticks: u32, sub_tick_q16: u32) -> f32 {
        if self.duration_ticks == 0 || !self.duration_s.is_finite() || self.duration_s <= 0.0 {
            return 0.0;
        }
        let tick_q16 = u64::from(time_ticks) * Q16_ONE + u64::from(sub_tick_q16);
        let dur_q16 = u64::from(self.duration_ticks) * Q16_ONE;
        let clamped_q16 = tick_q16.min(dur_q16);
        let frac = (clamped_q16 as f64) / (dur_q16 as f64);
        let sample_t = (frac * f64::from(self.duration_s)) as f32;
        canonicalize_zero_f32(sample_t.clamp(0.0, self.duration_s))
    }
}
