//! 2D/3D spatial audio listener, attenuation models, `-60 dB` pre-submission audibility culling,
//! and epsilon dirty-checking.
//!
//! Follows Tethys's canonical right-handed Y-up coordinate system (`+X` right, `+Y` up, `-Z`
//! forward, 1 unit = 1 meter).

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::bus::{SILENCE_DB, db_to_linear, linear_to_db};
use crate::error::{AudioError, AudioResult};

/// Coincident source/listener distance threshold in meters below which panning centers at `0.0`
/// and distance attenuation equals `1.0`.
pub const COINCIDENT_DISTANCE_EPSILON: f32 = 1e-6;

/// Squared length threshold used to detect degenerate or parallel orientation vectors.
const DEGENERATE_VEC_LEN_SQ: f32 = 1e-12;

/// World-space 2D/3D audio listener pose (`position`, `forward`, `up`).
///
/// Defaults to the Tethys canonical origin pose: `position = [0, 0, 0]`, `forward = [0, 0, -1]`,
/// `up = [0, 1, 0]`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioListener {
    /// Listener world-space position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// Listener forward direction vector (normalized defensively during basis construction).
    pub forward: [f32; 3],
    /// Listener up direction vector (orthonormalized defensively during basis construction).
    pub up: [f32; 3],
}

impl Default for AudioListener {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
        }
    }
}

impl AudioListener {
    /// Constructs an [`AudioListener`] from explicit `position`, `forward`, and `up` vectors.
    #[inline]
    pub const fn new(position: [f32; 3], forward: [f32; 3], up: [f32; 3]) -> Self {
        Self {
            position,
            forward,
            up,
        }
    }

    /// Constructs an [`AudioListener`] positioned at `position` looking toward `target` with the
    /// given `up` hint.
    #[inline]
    pub fn from_look_at(position: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Self {
        let forward = [
            target[0] - position[0],
            target[1] - position[1],
            target[2] - position[2],
        ];
        Self {
            position,
            forward,
            up,
        }
    }

    /// Computes a guaranteed-finite, right-handed orthonormal [`ListenerBasis`].
    ///
    /// Never panics and never produces NaN even if `position`, `forward`, or `up` contain zeros,
    /// parallel vectors, infinities, or NaNs.
    pub fn basis(&self) -> ListenerBasis {
        let position = sanitize_vec3(self.position, Vec3::ZERO);

        let raw_forward = sanitize_vec3(self.forward, Vec3::NEG_Z);
        let forward = if raw_forward.length_squared() > DEGENERATE_VEC_LEN_SQ {
            raw_forward.normalize()
        } else {
            Vec3::NEG_Z
        };

        let raw_up = sanitize_vec3(self.up, Vec3::Y);
        let up_hint = if raw_up.length_squared() > DEGENERATE_VEC_LEN_SQ {
            raw_up.normalize()
        } else {
            Vec3::Y
        };

        let raw_right = forward.cross(up_hint);
        let right = if raw_right.is_finite() && raw_right.length_squared() > DEGENERATE_VEC_LEN_SQ {
            raw_right.normalize()
        } else {
            // `forward` and `up_hint` are parallel; choose a guaranteed non-parallel fallback up.
            let alt_up = if forward.y.abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::NEG_Z
            };
            let fallback_right = forward.cross(alt_up);
            if fallback_right.is_finite() && fallback_right.length_squared() > DEGENERATE_VEC_LEN_SQ
            {
                fallback_right.normalize()
            } else {
                Vec3::X
            }
        };

        let up = right.cross(forward).normalize_or(Vec3::Y);

        ListenerBasis {
            position,
            forward,
            right,
            up,
        }
    }
}

/// Guaranteed-finite right-handed orthonormal frame derived from an [`AudioListener`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ListenerBasis {
    /// Sanitized world-space listener position.
    pub position: Vec3,
    /// Unit forward vector.
    pub forward: Vec3,
    /// Unit right vector (`forward x up`).
    pub right: Vec3,
    /// Orthonormalized unit up vector (`right x forward`).
    pub up: Vec3,
}

/// Distance attenuation rolloff curve for spatialized audio sources.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum AttenuationModel {
    /// Physically inspired inverse distance law: `min_d / (min_d + rolloff * (d - min_d))`.
    #[default]
    InverseDistance,
    /// Linear ramp from `1.0` at `min_distance` down to `0.0` at `max_distance`.
    Linear,
    /// Exponential rolloff: `(d / min_d)^(-rolloff)`.
    Exponential,
}

/// Spatialization attenuation, audibility culling, and dirty-check epsilon thresholds.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialConfig {
    /// Distance attenuation curve (default [`AttenuationModel::InverseDistance`]).
    pub model: AttenuationModel,
    /// Reference distance in meters inside which attenuation stays at `1.0` (default `1.0`).
    pub min_distance: f32,
    /// Maximum audible distance in meters at or beyond which attenuation is `0.0` (default `50.0`).
    pub max_distance: f32,
    /// Rolloff exponent / slope factor (default `1.0`).
    pub rolloff: f32,
    /// Pre-submission audibility culling floor in dB (default `-60.0` dB -> linear `0.001`).
    pub audibility_floor_db: f32,
    /// Minimum panning delta required to emit a backend spatial update (default `1e-3`).
    pub pan_epsilon: f32,
    /// Minimum gain delta in dB required to emit a backend spatial update (default `0.05` dB).
    pub gain_db_epsilon: f32,
    /// Minimum listener/source transform coordinate delta required before re-evaluating spatial
    /// updates (default `1e-4`).
    pub transform_epsilon: f32,
}

impl Default for SpatialConfig {
    fn default() -> Self {
        Self {
            model: AttenuationModel::InverseDistance,
            min_distance: 1.0,
            max_distance: 50.0,
            rolloff: 1.0,
            audibility_floor_db: SILENCE_DB,
            pan_epsilon: 1e-3,
            gain_db_epsilon: 0.05,
            transform_epsilon: 1e-4,
        }
    }
}

impl SpatialConfig {
    /// Returns the linear amplitude corresponding to [`Self::audibility_floor_db`].
    #[inline]
    pub fn audibility_floor_linear(&self) -> f32 {
        db_to_linear(self.audibility_floor_db)
    }

    /// Validates that all distance, rolloff, and epsilon fields are finite and consistent.
    pub fn validate(&self) -> AudioResult<()> {
        if !self.min_distance.is_finite() || self.min_distance <= 0.0 {
            return Err(AudioError::InvalidSpatialConfig {
                reason: format!(
                    "min_distance ({}) must be finite and > 0",
                    self.min_distance
                ),
            });
        }
        if !self.max_distance.is_finite() || self.max_distance < self.min_distance {
            return Err(AudioError::InvalidSpatialConfig {
                reason: format!(
                    "max_distance ({}) must be finite and >= min_distance ({})",
                    self.max_distance, self.min_distance
                ),
            });
        }
        if !self.rolloff.is_finite() || self.rolloff < 0.0 {
            return Err(AudioError::InvalidSpatialConfig {
                reason: format!("rolloff ({}) must be finite and >= 0", self.rolloff),
            });
        }
        if !self.audibility_floor_db.is_finite() || self.audibility_floor_db > 0.0 {
            return Err(AudioError::InvalidSpatialConfig {
                reason: format!(
                    "audibility_floor_db ({}) must be finite and <= 0.0",
                    self.audibility_floor_db
                ),
            });
        }
        if !self.pan_epsilon.is_finite() || self.pan_epsilon < 0.0 {
            return Err(AudioError::InvalidSpatialConfig {
                reason: format!("pan_epsilon ({}) must be finite and >= 0", self.pan_epsilon),
            });
        }
        if !self.gain_db_epsilon.is_finite() || self.gain_db_epsilon < 0.0 {
            return Err(AudioError::InvalidSpatialConfig {
                reason: format!(
                    "gain_db_epsilon ({}) must be finite and >= 0",
                    self.gain_db_epsilon
                ),
            });
        }
        if !self.transform_epsilon.is_finite() || self.transform_epsilon < 0.0 {
            return Err(AudioError::InvalidSpatialConfig {
                reason: format!(
                    "transform_epsilon ({}) must be finite and >= 0",
                    self.transform_epsilon
                ),
            });
        }
        Ok(())
    }
}

/// Computed spatialization parameters for a single audio emitter relative to an [`AudioListener`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SpatialResult {
    /// Euclidean distance in meters between source and listener.
    pub distance: f32,
    /// Stereo panning in `[-1.0, +1.0]` (`-1.0` = hard left, `0.0` = center, `+1.0` = hard right).
    pub panning: f32,
    /// Distance attenuation factor in `[0.0, 1.0]`.
    pub attenuation: f32,
    /// Effective linear gain (`sanitize_volume(base_volume) * attenuation`).
    pub effective_gain: f32,
    /// Effective gain in decibels (`f32::NEG_INFINITY` when silent).
    pub effective_gain_db: f32,
    /// Whether `effective_gain` exceeds `db_to_linear(config.audibility_floor_db)`.
    pub audible: bool,
}

/// Sanitizes a command volume scalar: non-finite or non-positive values become `0.0`.
#[inline]
pub fn sanitize_volume(volume: f32) -> f32 {
    if volume.is_finite() && volume > 0.0 {
        volume
    } else {
        0.0
    }
}

/// Computes linear distance attenuation in `[0.0, 1.0]` for `distance` under `config`.
pub fn compute_attenuation(distance: f32, config: &SpatialConfig) -> f32 {
    if !distance.is_finite() || distance < 0.0 {
        return 0.0;
    }
    let min_d = if config.min_distance.is_finite() {
        config.min_distance.max(COINCIDENT_DISTANCE_EPSILON)
    } else {
        1.0
    };
    let max_d = if config.max_distance.is_finite() {
        config.max_distance.max(min_d)
    } else {
        50.0_f32.max(min_d)
    };
    let rolloff = if config.rolloff.is_finite() {
        config.rolloff.max(0.0)
    } else {
        1.0
    };

    if distance >= max_d {
        return 0.0;
    }
    if distance <= min_d {
        return 1.0;
    }

    match config.model {
        AttenuationModel::InverseDistance => {
            let denom = min_d + rolloff * (distance - min_d);
            if denom <= 0.0 || !denom.is_finite() {
                0.0
            } else {
                (min_d / denom).clamp(0.0, 1.0)
            }
        }
        AttenuationModel::Linear => {
            let span = (max_d - min_d).max(COINCIDENT_DISTANCE_EPSILON);
            (1.0 - rolloff * ((distance - min_d) / span)).clamp(0.0, 1.0)
        }
        AttenuationModel::Exponential => {
            let ratio = distance / min_d;
            let atten = ratio.powf(-rolloff);
            if atten.is_finite() {
                atten.clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
    }
}

/// Computes stereo panning, distance attenuation, effective gain, and pre-submission audibility
/// for a spatial emitter at `source_pos` relative to `listener`.
pub fn compute_spatial(
    listener: &AudioListener,
    source_pos: [f32; 3],
    base_volume: f32,
    config: &SpatialConfig,
) -> SpatialResult {
    let basis = listener.basis();
    compute_spatial_with_basis(&basis, source_pos, base_volume, config)
}

/// Computes spatialization parameters using a precomputed [`ListenerBasis`].
pub fn compute_spatial_with_basis(
    basis: &ListenerBasis,
    source_pos: [f32; 3],
    base_volume: f32,
    config: &SpatialConfig,
) -> SpatialResult {
    let volume = sanitize_volume(base_volume);
    if !source_pos[0].is_finite() || !source_pos[1].is_finite() || !source_pos[2].is_finite() {
        return SpatialResult {
            distance: f32::INFINITY,
            panning: 0.0,
            attenuation: 0.0,
            effective_gain: 0.0,
            effective_gain_db: f32::NEG_INFINITY,
            audible: false,
        };
    }

    let delta = Vec3::from_array(source_pos) - basis.position;
    let distance = delta.length();
    if !distance.is_finite() {
        return SpatialResult {
            distance: f32::INFINITY,
            panning: 0.0,
            attenuation: 0.0,
            effective_gain: 0.0,
            effective_gain_db: f32::NEG_INFINITY,
            audible: false,
        };
    }

    let (panning, attenuation) = if distance < COINCIDENT_DISTANCE_EPSILON {
        (0.0, 1.0)
    } else {
        let dir = delta / distance;
        let pan = dir.dot(basis.right);
        let panning = if pan.is_finite() {
            pan.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let attenuation = compute_attenuation(distance, config);
        (panning, attenuation)
    };

    let effective_gain = volume * attenuation;
    let effective_gain_db = linear_to_db(effective_gain);
    let audible = effective_gain > config.audibility_floor_linear();

    SpatialResult {
        distance,
        panning,
        attenuation,
        effective_gain,
        effective_gain_db,
        audible,
    }
}

/// Returns `true` if any component of `a` and `b` differs by more than `epsilon` (or if finiteness
/// differs).
#[inline]
pub fn pos_changed_beyond(a: [f32; 3], b: [f32; 3], epsilon: f32) -> bool {
    for axis in 0..3 {
        let va = a[axis];
        let vb = b[axis];
        if va.is_finite() != vb.is_finite() {
            return true;
        }
        if va.is_finite() && (va - vb).abs() > epsilon {
            return true;
        }
    }
    false
}

/// Returns `true` if any pose vector (`position`, `forward`, or `up`) of `a` and `b` differs by
/// more than `epsilon`.
#[inline]
pub fn listener_changed_beyond(a: &AudioListener, b: &AudioListener, epsilon: f32) -> bool {
    pos_changed_beyond(a.position, b.position, epsilon)
        || pos_changed_beyond(a.forward, b.forward, epsilon)
        || pos_changed_beyond(a.up, b.up, epsilon)
}

/// Returns `true` if panning or dB gain changed beyond `config`'s dirty-check epsilons.
///
/// Both gains are clamped at `config.audibility_floor_db - 1.0` prior to differencing so two
/// silent values (`-inf` vs `-inf`) never trigger spurious updates via `NaN`.
#[inline]
pub fn spatial_params_changed_beyond(
    prev_panning: f32,
    prev_gain_db: f32,
    next_panning: f32,
    next_gain_db: f32,
    config: &SpatialConfig,
) -> bool {
    if (next_panning - prev_panning).abs() > config.pan_epsilon {
        return true;
    }
    let clamp_floor = config.audibility_floor_db - 1.0;
    let prev_clamped = if prev_gain_db.is_finite() {
        prev_gain_db.max(clamp_floor)
    } else {
        clamp_floor
    };
    let next_clamped = if next_gain_db.is_finite() {
        next_gain_db.max(clamp_floor)
    } else {
        clamp_floor
    };
    (next_clamped - prev_clamped).abs() > config.gain_db_epsilon
}

#[inline]
fn sanitize_vec3(v: [f32; 3], fallback: Vec3) -> Vec3 {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Vec3::from_array(v)
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_listener_panning_left_right_center_and_2d() {
        let listener = AudioListener::default();
        let cfg = SpatialConfig::default();

        // Source directly to the right (+X) -> hard right (+1.0)
        let right = compute_spatial(&listener, [5.0, 0.0, 0.0], 1.0, &cfg);
        assert!((right.panning - 1.0).abs() < 1e-6);
        assert!(right.audible);

        // Source directly to the left (-X) -> hard left (-1.0)
        let left = compute_spatial(&listener, [-5.0, 0.0, 0.0], 1.0, &cfg);
        assert!((left.panning - (-1.0)).abs() < 1e-6);
        assert!(left.audible);

        // Source directly ahead (-Z) -> center (0.0)
        let front = compute_spatial(&listener, [0.0, 0.0, -5.0], 1.0, &cfg);
        assert!(front.panning.abs() < 1e-6);

        // 2D XY plane (camera at z = 10 looking along -Z): source at (+10, 3, 0) pans right.
        let cam_2d =
            AudioListener::from_look_at([0.0, 0.0, 10.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let right_2d = compute_spatial(&cam_2d, [10.0, 3.0, 0.0], 1.0, &cfg);
        let left_2d = compute_spatial(&cam_2d, [-10.0, 3.0, 0.0], 1.0, &cfg);
        assert!(right_2d.panning > 0.5);
        assert!(left_2d.panning < -0.5);
        assert!((right_2d.panning + left_2d.panning).abs() < 1e-6);

        // 2D XZ top-down camera (looking down -Y with -Z as screen up): +X is still right!
        let top_down =
            AudioListener::from_look_at([0.0, 10.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]);
        let td_right = compute_spatial(&top_down, [10.0, 0.0, 0.0], 1.0, &cfg);
        let td_left = compute_spatial(&top_down, [-10.0, 0.0, 0.0], 1.0, &cfg);
        assert!(td_right.panning > 0.5);
        assert!(td_left.panning < -0.5);
    }

    #[test]
    fn coincident_source_and_degenerate_nan_guards() {
        let listener = AudioListener::default();
        let cfg = SpatialConfig::default();

        // Coincident source -> pan = 0, attenuation = 1.0
        let coincident = compute_spatial(&listener, [0.0, 0.0, 0.0], 0.8, &cfg);
        assert_eq!(coincident.panning, 0.0);
        assert_eq!(coincident.attenuation, 1.0);
        assert!((coincident.effective_gain - 0.8).abs() < 1e-6);
        assert!(coincident.audible);

        // Degenerate / parallel / NaN listener inputs never panic or produce NaN.
        for bad_listener in [
            AudioListener::new([0.0; 3], [0.0; 3], [0.0; 3]),
            AudioListener::new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]),
            AudioListener::new(
                [f32::NAN; 3],
                [f32::INFINITY, 0.0, 0.0],
                [0.0, f32::NAN, 0.0],
            ),
            AudioListener::from_look_at([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0.0, 1.0, 0.0]),
        ] {
            let basis = bad_listener.basis();
            assert!(basis.position.is_finite());
            assert!(basis.forward.is_finite());
            assert!(basis.right.is_finite());
            assert!(basis.up.is_finite());
            assert!((basis.right.length() - 1.0).abs() < 1e-4);

            let res = compute_spatial(&bad_listener, [3.0, 0.0, 0.0], 1.0, &cfg);
            assert!(res.panning.is_finite());
            assert!(res.attenuation.is_finite());
            assert!(res.effective_gain.is_finite());
        }

        // Non-finite source position -> silent/culled, zero NaN.
        let nan_src = compute_spatial(&listener, [f32::NAN, 0.0, 0.0], 1.0, &cfg);
        assert!(!nan_src.audible);
        assert_eq!(nan_src.effective_gain, 0.0);
        assert_eq!(nan_src.panning, 0.0);
    }

    #[test]
    fn attenuation_models_and_minus_60db_culling() {
        let listener = AudioListener::default();

        // InverseDistance: min=1, max=50, rolloff=1 -> d=9 => 1/(1+8) = 1/9
        let inv_cfg = SpatialConfig {
            model: AttenuationModel::InverseDistance,
            min_distance: 1.0,
            max_distance: 50.0,
            rolloff: 1.0,
            ..Default::default()
        };
        assert_eq!(compute_attenuation(0.5, &inv_cfg), 1.0);
        assert!((compute_attenuation(9.0, &inv_cfg) - (1.0 / 9.0)).abs() < 1e-6);
        assert_eq!(compute_attenuation(50.0, &inv_cfg), 0.0);
        assert_eq!(compute_attenuation(100.0, &inv_cfg), 0.0);

        // Linear: min=2, max=12, rolloff=1 -> d=7 => 0.5
        let lin_cfg = SpatialConfig {
            model: AttenuationModel::Linear,
            min_distance: 2.0,
            max_distance: 12.0,
            rolloff: 1.0,
            ..Default::default()
        };
        assert!((compute_attenuation(7.0, &lin_cfg) - 0.5).abs() < 1e-6);
        assert_eq!(compute_attenuation(12.0, &lin_cfg), 0.0);

        // Exponential: min=1, max=50, rolloff=2 -> d=4 => 4^-2 = 1/16
        let exp_cfg = SpatialConfig {
            model: AttenuationModel::Exponential,
            min_distance: 1.0,
            max_distance: 50.0,
            rolloff: 2.0,
            ..Default::default()
        };
        assert!((compute_attenuation(4.0, &exp_cfg) - 0.0625).abs() < 1e-6);

        // Pre-submission -60 dB culling (linear <= 0.001):
        // At d=40 with exp rolloff=2, attenuation = 1/1600 = 0.000625 < 0.001 -> culled!
        let quiet = compute_spatial(&listener, [40.0, 0.0, 0.0], 1.0, &exp_cfg);
        assert!(!quiet.audible);

        // Tiny base_volume at close range: 0.0005 * 1.0 = 0.0005 <= 0.001 -> culled!
        let tiny_vol = compute_spatial(&listener, [1.0, 0.0, 0.0], 0.0005, &inv_cfg);
        assert!(!tiny_vol.audible);

        // Beyond max_distance -> culled!
        let far = compute_spatial(&listener, [60.0, 0.0, 0.0], 1.0, &inv_cfg);
        assert!(!far.audible);
    }

    #[test]
    fn epsilon_dirty_check_thresholds_and_silence_stability() {
        let cfg = SpatialConfig::default();

        // Sub-epsilon transform jitter -> false
        let a = AudioListener::default();
        let b = AudioListener {
            position: [1e-5, 0.0, 0.0],
            ..a
        };
        assert!(!listener_changed_beyond(&a, &b, cfg.transform_epsilon));

        // Above-epsilon movement -> true
        let c = AudioListener {
            position: [1e-3, 0.0, 0.0],
            ..a
        };
        assert!(listener_changed_beyond(&a, &c, cfg.transform_epsilon));

        // Pan / gain dirty check
        assert!(!spatial_params_changed_beyond(
            0.25, -6.0, 0.2505, -6.02, &cfg
        ));
        assert!(spatial_params_changed_beyond(0.25, -6.0, 0.26, -6.0, &cfg));
        assert!(spatial_params_changed_beyond(0.25, -6.0, 0.25, -6.1, &cfg));

        // Two silent voices (-inf vs -inf) must NOT trigger dirty updates.
        assert!(!spatial_params_changed_beyond(
            0.0,
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
            &cfg
        ));
    }
}
