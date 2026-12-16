//! Deterministic 2D and 3D kinematic character controllers with frozen-pipeline symmetry,
//! `libm`-free cosine slope checks, wall-safe coplanar ghost-vertex suppression, one-way
//! platform filtering, tick-counted coyote/jump-buffer windows, and stair stepping.

pub mod controller_2d;
pub mod controller_3d;

pub use controller_2d::{CharacterMoveResult2D, solve_character_move_2d};
pub use controller_3d::{CharacterMoveResult3D, solve_character_move_3d};

use tethys_core::math::{Vec2, Vec3, canonical_f32_bits, ensure_finite_f32};
use tethys_ecs::EntityId;

use crate::components::{CharacterCollisionEvent, CharacterController2D, CharacterController3D};
use crate::error::{SimError, SimResult};

/// Maximum deterministic sweep-and-slide iterations per tick.
pub const MAX_SLIDE_ITERS: usize = 6;

/// Minimum allowed contact skin separation margin in meters.
pub const MIN_CONTACT_SKIN: f32 = 1.0e-3;

/// Up-dot-normal threshold at or below which a contact is classified as a ceiling.
pub(crate) const CEILING_NORMAL_COS: f32 = -0.7;

/// Minimum up-dot-normal threshold above which a non-walkable contact is considered a steep slope
/// rather than a vertical wall.
pub(crate) const STEEP_SLOPE_MIN_UP_COS: f32 = 0.05;

/// Up-dot-normal threshold below which walkable ground is additionally flagged as [`ON_SLOPE`](crate::CharacterController2DFlags::ON_SLOPE).
pub(crate) const FLAT_GROUND_COS: f32 = 0.9999;

/// Reusable per-tick scratch buffers for Stage 4 2D character stepping (zero steady-state
/// heap allocations and zero global mutable state).
#[derive(Debug, Default)]
pub(crate) struct CharacterScratch2D {
    pub(crate) entities: Vec<EntityId>,
    pub(crate) candidates: Vec<rapier2d::geometry::ColliderHandle>,
    pub(crate) probe_candidates: Vec<rapier2d::geometry::ColliderHandle>,
    pub(crate) staged: Vec<StagedCharacterMove2D>,
    pub(crate) events: Vec<CharacterCollisionEvent>,
}

impl CharacterScratch2D {
    pub(crate) fn clear(&mut self) {
        self.entities.clear();
        self.candidates.clear();
        self.probe_candidates.clear();
        self.staged.clear();
        self.events.clear();
    }
}

/// Staged Stage 4 result for a single 2D character solved against the frozen start-of-step
/// `QueryPipeline`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct StagedCharacterMove2D {
    pub(crate) entity: EntityId,
    pub(crate) target_pos: Vec2,
    pub(crate) controller: CharacterController2D,
    pub(crate) has_kinematic_body: bool,
}

/// Reusable per-tick scratch buffers for Stage 4 3D character stepping (zero steady-state
/// heap allocations and zero global mutable state).
#[derive(Debug, Default)]
pub(crate) struct CharacterScratch3D {
    pub(crate) entities: Vec<EntityId>,
    pub(crate) candidates: Vec<rapier3d::geometry::ColliderHandle>,
    pub(crate) probe_candidates: Vec<rapier3d::geometry::ColliderHandle>,
    pub(crate) staged: Vec<StagedCharacterMove3D>,
    pub(crate) events: Vec<CharacterCollisionEvent>,
}

impl CharacterScratch3D {
    pub(crate) fn clear(&mut self) {
        self.entities.clear();
        self.candidates.clear();
        self.probe_candidates.clear();
        self.staged.clear();
        self.events.clear();
    }
}

/// Staged Stage 4 result for a single 3D character solved against the frozen start-of-step
/// `QueryPipeline`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct StagedCharacterMove3D {
    pub(crate) entity: EntityId,
    pub(crate) target_pos: Vec3,
    pub(crate) controller: CharacterController3D,
    pub(crate) has_kinematic_body: bool,
}

/// Validates finite parameters on a [`CharacterController2D`] prior to stepping.
pub(crate) fn validate_character_controller_2d(ctrl: &CharacterController2D) -> SimResult<()> {
    let _ = ensure_finite_f32(
        ctrl.desired_translation[0],
        "CharacterController2D::desired_translation.x",
    )?;
    let _ = ensure_finite_f32(
        ctrl.desired_translation[1],
        "CharacterController2D::desired_translation.y",
    )?;
    if !(ctrl.max_slope_climb_cos.is_finite()
        && ctrl.max_slope_climb_cos > 0.0
        && ctrl.max_slope_climb_cos <= 1.0)
        || !(ctrl.min_slope_slide_cos.is_finite()
            && ctrl.min_slope_slide_cos > 0.0
            && ctrl.min_slope_slide_cos <= 1.0)
    {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "2D character controller slope cosines must be finite and in (0.0, 1.0]",
        });
    }
    let snap = ensure_finite_f32(
        ctrl.snap_to_ground_dist,
        "CharacterController2D::snap_to_ground_dist",
    )?;
    let step_h = ensure_finite_f32(
        ctrl.autostep_max_height,
        "CharacterController2D::autostep_max_height",
    )?;
    let step_w = ensure_finite_f32(
        ctrl.autostep_min_width,
        "CharacterController2D::autostep_min_width",
    )?;
    let skin = ensure_finite_f32(ctrl.contact_skin, "CharacterController2D::contact_skin")?;
    if snap < 0.0 || step_h < 0.0 || step_w < 0.0 || skin < 0.0 {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "2D character controller distances and contact_skin must be non-negative",
        });
    }
    Ok(())
}

/// Validates finite parameters on a [`CharacterController3D`] prior to stepping.
pub(crate) fn validate_character_controller_3d(ctrl: &CharacterController3D) -> SimResult<()> {
    let _ = ensure_finite_f32(
        ctrl.desired_translation[0],
        "CharacterController3D::desired_translation.x",
    )?;
    let _ = ensure_finite_f32(
        ctrl.desired_translation[1],
        "CharacterController3D::desired_translation.y",
    )?;
    let _ = ensure_finite_f32(
        ctrl.desired_translation[2],
        "CharacterController3D::desired_translation.z",
    )?;
    if !(ctrl.max_slope_climb_cos.is_finite()
        && ctrl.max_slope_climb_cos > 0.0
        && ctrl.max_slope_climb_cos <= 1.0)
        || !(ctrl.min_slope_slide_cos.is_finite()
            && ctrl.min_slope_slide_cos > 0.0
            && ctrl.min_slope_slide_cos <= 1.0)
    {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "3D character controller slope cosines must be finite and in (0.0, 1.0]",
        });
    }
    let step_h = ensure_finite_f32(ctrl.step_height, "CharacterController3D::step_height")?;
    let step_w = ensure_finite_f32(ctrl.step_min_width, "CharacterController3D::step_min_width")?;
    let snap = ensure_finite_f32(
        ctrl.snap_to_ground_dist,
        "CharacterController3D::snap_to_ground_dist",
    )?;
    let skin = ensure_finite_f32(ctrl.contact_skin, "CharacterController3D::contact_skin")?;
    if snap < 0.0 || step_h < 0.0 || step_w < 0.0 || skin < 0.0 {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "3D character controller distances and contact_skin must be non-negative",
        });
    }
    Ok(())
}

/// Deterministically sorts staged [`CharacterCollisionEvent`]s in place by
/// `(ev.sort_key(), normal_bits)`.
pub fn sort_character_collision_events(events: &mut [CharacterCollisionEvent]) {
    events.sort_unstable_by_key(|ev| {
        (
            ev.sort_key(),
            canonical_f32_bits(ev.normal[0]),
            canonical_f32_bits(ev.normal[1]),
            canonical_f32_bits(ev.normal[2]),
        )
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slope_cosine_range_validation_rejects_non_positive_gt_one_and_non_finite() {
        for bad in [-0.5, 0.0, -0.0, 1.0001, 2.0, f32::NAN, f32::INFINITY] {
            let c2_climb = CharacterController2D {
                max_slope_climb_cos: bad,
                ..Default::default()
            };
            assert!(
                matches!(
                    validate_character_controller_2d(&c2_climb),
                    Err(SimError::InvalidPhysicsConfig { .. })
                ),
                "2D max_slope_climb_cos={bad} must be rejected"
            );

            let c2_slide = CharacterController2D {
                min_slope_slide_cos: bad,
                ..Default::default()
            };
            assert!(
                matches!(
                    validate_character_controller_2d(&c2_slide),
                    Err(SimError::InvalidPhysicsConfig { .. })
                ),
                "2D min_slope_slide_cos={bad} must be rejected"
            );

            let c3_climb = CharacterController3D {
                max_slope_climb_cos: bad,
                ..Default::default()
            };
            assert!(
                matches!(
                    validate_character_controller_3d(&c3_climb),
                    Err(SimError::InvalidPhysicsConfig { .. })
                ),
                "3D max_slope_climb_cos={bad} must be rejected"
            );

            let c3_slide = CharacterController3D {
                min_slope_slide_cos: bad,
                ..Default::default()
            };
            assert!(
                matches!(
                    validate_character_controller_3d(&c3_slide),
                    Err(SimError::InvalidPhysicsConfig { .. })
                ),
                "3D min_slope_slide_cos={bad} must be rejected"
            );
        }

        // Valid boundary values (small positive and exact 1.0) must be accepted.
        let ok2 = CharacterController2D {
            max_slope_climb_cos: 1.0,
            min_slope_slide_cos: 1.0e-4,
            ..Default::default()
        };
        assert!(validate_character_controller_2d(&ok2).is_ok());

        let ok3 = CharacterController3D {
            max_slope_climb_cos: 1.0,
            min_slope_slide_cos: 1.0e-4,
            ..Default::default()
        };
        assert!(validate_character_controller_3d(&ok3).is_ok());
    }
}
