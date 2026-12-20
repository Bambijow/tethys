//! CPU skeletal hierarchy propagation and WebGPU-safe skinning palette generation (`.tskel`).
//!
//! [`compute_skinning_matrices`] evaluates `skin_mat[i] = world[i] * inverse_bind_matrix[i]` for up
//! to [`MAX_SKIN_JOINTS`] (`128`) joints and enforces uniform bone scale (`SKIN_UNIFORM_SCALE_TOLERANCE`)
//! in v1 so `SkinningPaletteUniform` stays within `8192` bytes (`128 * 64 B`) — fitting inside
//! every WebGPU, Vulkan, DX12, and Lavapipe adapter's `max_uniform_buffer_binding_size` without
//! requiring vertex-stage storage buffers, while WGSL vertex shaders safely transform normals and
//! tangents followed by post-skin Gram-Schmidt tangent re-orthogonalization.

use std::collections::BTreeMap;

use tethys_assets::{
    AnimChannelTrack, AnimInterpolation, AnimTargetProperty, CookedAnimSet, CookedSkeleton,
};
use tethys_core::math::{Mat3, Mat4, Quat, Vec3, Vec4, canonicalize_zero_f32};
use tethys_sim::{SkeletalAnimState, anim_clip_id};

use crate::error::{RenderError, RenderResult};
use crate::presentation::decompose_signed_trs;
use crate::scene::camera::canonicalize_mat4;

/// Maximum number of skeletal skinning joints supported per draw palette (`128 * 64 B = 8192 B`).
pub const MAX_SKIN_JOINTS: usize = 128;

/// Relative/absolute tolerance (`1e-3`) for uniform bone-scale validation on skinning matrices.
pub const SKIN_UNIFORM_SCALE_TOLERANCE: f32 = 1e-3;

/// Minimum allowed basis column scale magnitude on a skinning joint matrix.
const MIN_BONE_SCALE_EPSILON: f32 = 1e-6;

/// Maximum allowed dot product between normalized basis columns before rejecting bone shear.
const MAX_BONE_SHEAR_DOT_EPSILON: f32 = 1e-3;

/// Maximum allowed deviation from an affine `[0, 0, 0, 1]` bottom matrix row.
const MAX_BONE_AFFINE_ROW_EPSILON: f32 = 1e-4;

fn validate_uniform_affine_skin_matrix(
    mat: Mat4,
    joint_idx: usize,
    joint_name: &str,
) -> RenderResult<()> {
    if !mat.is_finite() {
        return Err(RenderError::invalid_skeleton(format!(
            "joint {joint_idx} ('{joint_name}') produced a non-finite skinning matrix"
        )));
    }
    if mat.x_axis.w.abs() > MAX_BONE_AFFINE_ROW_EPSILON
        || mat.y_axis.w.abs() > MAX_BONE_AFFINE_ROW_EPSILON
        || mat.z_axis.w.abs() > MAX_BONE_AFFINE_ROW_EPSILON
        || (mat.w_axis.w - 1.0).abs() > MAX_BONE_AFFINE_ROW_EPSILON
    {
        return Err(RenderError::invalid_skeleton(format!(
            "joint {joint_idx} ('{joint_name}') skinning matrix is non-affine"
        )));
    }

    let c0 = mat.x_axis.truncate();
    let c1 = mat.y_axis.truncate();
    let c2 = mat.z_axis.truncate();
    let sx = c0.length();
    let sy = c1.length();
    let sz = c2.length();

    if sx <= MIN_BONE_SCALE_EPSILON
        || sy <= MIN_BONE_SCALE_EPSILON
        || sz <= MIN_BONE_SCALE_EPSILON
        || Mat3::from_cols(c0, c1, c2).determinant().abs() <= MIN_BONE_SCALE_EPSILON
    {
        return Err(RenderError::invalid_skeleton(format!(
            "joint {joint_idx} ('{joint_name}') skinning matrix has degenerate zero/singular bone scale [{sx}, {sy}, {sz}]"
        )));
    }

    let max_s = sx.max(sy).max(sz);
    let min_s = sx.min(sy).min(sz);
    if (max_s - min_s) > SKIN_UNIFORM_SCALE_TOLERANCE * max_s.max(1.0) {
        return Err(RenderError::invalid_skeleton(format!(
            "joint {joint_idx} ('{joint_name}') has non-uniform bone scale [{sx:.5}, {sy:.5}, {sz:.5}] (v1 requires uniform bone scale within tolerance {SKIN_UNIFORM_SCALE_TOLERANCE})"
        )));
    }

    let r0 = c0 / sx;
    let r1 = c1 / sy;
    let r2 = c2 / sz;
    if r0.dot(r1).abs() > MAX_BONE_SHEAR_DOT_EPSILON
        || r0.dot(r2).abs() > MAX_BONE_SHEAR_DOT_EPSILON
        || r1.dot(r2).abs() > MAX_BONE_SHEAR_DOT_EPSILON
    {
        return Err(RenderError::invalid_skeleton(format!(
            "joint {joint_idx} ('{joint_name}') skinning matrix contains non-orthogonal shear"
        )));
    }

    Ok(())
}

/// Propagates `local_joint_transforms` down `skeleton`'s parent hierarchy and multiplies each joint
/// world matrix by its cooked `inverse_bind_matrix` (`world[i] * inverse_bind_matrix[i]`).
///
/// # Validation
/// Returns [`RenderError::InvalidSkeleton`] (`ERR_RENDER_INVALID_SKELETON`) if:
/// - `skeleton.joints.is_empty()` or `skeleton.joints.len() > MAX_SKIN_JOINTS` (`128`),
/// - `local_joint_transforms.len() != skeleton.joints.len()`,
/// - any parent index is out of bounds, self-referential, or forms a cycle, or
/// - any resulting joint skinning matrix is non-finite, singular, sheared, or exhibits non-uniform
///   bone scale exceeding [`SKIN_UNIFORM_SCALE_TOLERANCE`] (`1e-3`).
pub fn compute_skinning_matrices(
    skeleton: &CookedSkeleton,
    local_joint_transforms: &[Mat4],
) -> RenderResult<Vec<Mat4>> {
    let joint_count = skeleton.joints.len();
    if joint_count == 0 {
        return Err(RenderError::invalid_skeleton(
            "skeleton must contain at least 1 joint",
        ));
    }
    if joint_count > MAX_SKIN_JOINTS {
        return Err(RenderError::invalid_skeleton(format!(
            "skeleton joint count ({joint_count}) exceeds MAX_SKIN_JOINTS ({MAX_SKIN_JOINTS})"
        )));
    }
    if local_joint_transforms.len() != joint_count {
        return Err(RenderError::invalid_skeleton(format!(
            "local_joint_transforms length ({}) does not match skeleton joint count ({joint_count})",
            local_joint_transforms.len()
        )));
    }

    // Validate local transforms and parent index bounds up front.
    for (idx, (joint, local)) in skeleton
        .joints
        .iter()
        .zip(local_joint_transforms.iter())
        .enumerate()
    {
        if !local.is_finite() {
            return Err(RenderError::invalid_skeleton(format!(
                "joint {idx} ('{}') local transform contains non-finite values",
                joint.name
            )));
        }
        if let Some(parent_u32) = joint.parent {
            let parent_idx = parent_u32 as usize;
            if parent_idx >= joint_count || parent_idx == idx {
                return Err(RenderError::invalid_skeleton(format!(
                    "joint {idx} ('{}') has invalid parent index {parent_u32} (joint_count={joint_count})",
                    joint.name
                )));
            }
        }
    }

    // Iterative memoized DAG resolution (`0 = unvisited`, `1 = visiting`, `2 = resolved`) so both
    // topologically sorted and arbitrary acyclic parent orderings resolve in O(N) while cycles fail cleanly.
    let mut state = vec![0_u8; joint_count];
    let mut world_matrices = vec![Mat4::IDENTITY; joint_count];
    let mut stack: Vec<usize> = Vec::with_capacity(joint_count);

    for root_candidate in 0..joint_count {
        if state[root_candidate] == 2 {
            continue;
        }
        stack.push(root_candidate);
        while let Some(&curr) = stack.last() {
            if state[curr] == 2 {
                stack.pop();
                continue;
            }
            if let Some(parent_u32) = skeleton.joints[curr].parent {
                let parent = parent_u32 as usize;
                match state[parent] {
                    0 => {
                        state[curr] = 1;
                        stack.push(parent);
                        continue;
                    }
                    1 => {
                        return Err(RenderError::invalid_skeleton(format!(
                            "cycle detected in skeleton hierarchy involving joint {curr} ('{}') and parent {parent}",
                            skeleton.joints[curr].name
                        )));
                    }
                    _ => {
                        world_matrices[curr] =
                            world_matrices[parent] * local_joint_transforms[curr];
                        state[curr] = 2;
                        stack.pop();
                    }
                }
            } else {
                world_matrices[curr] = local_joint_transforms[curr];
                state[curr] = 2;
                stack.pop();
            }
        }
    }

    let mut skin_matrices = Vec::with_capacity(joint_count);
    for (idx, joint) in skeleton.joints.iter().enumerate() {
        let ibm = Mat4::from_cols_array(&joint.inverse_bind_matrix);
        if !ibm.is_finite() {
            return Err(RenderError::invalid_skeleton(format!(
                "joint {idx} ('{}') inverse_bind_matrix contains non-finite values",
                joint.name
            )));
        }
        let skin = canonicalize_mat4(world_matrices[idx] * ibm);
        validate_uniform_affine_skin_matrix(skin, idx, &joint.name)?;
        skin_matrices.push(skin);
    }

    Ok(skin_matrices)
}

/// Deterministic output of sampling a cooked `.tanim` clip onto a cooked `.tskel` skeleton.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledSkeletalPose {
    /// Deterministic 32-bit [`anim_clip_id`] hash of the sampled clip.
    pub clip_hash: u32,
    /// Canonicalized normalized playback progress in `[0.0, 1.0]`.
    pub normalized_time: f32,
    /// Validated per-joint skinning palette matrices (`world[i] * inverse_bind_matrix[i]`).
    pub skin_matrices: Vec<Mat4>,
}

/// Validates that every clip in `anim_set.clips` hashes to a non-zero, strictly distinct 32-bit
/// [`anim_clip_id`] identifier.
///
/// Returns [`RenderError::InvalidSkeleton`] if any clip hashes to `0` or if two clips collide on
/// the same 32-bit hash.
pub fn validate_skeletal_clip_hashes(anim_set: &CookedAnimSet) -> RenderResult<()> {
    let mut seen: BTreeMap<u32, &str> = BTreeMap::new();
    for clip in &anim_set.clips {
        let hash = anim_clip_id(&clip.name);
        if hash == 0 {
            return Err(RenderError::invalid_skeleton(format!(
                "skeletal animation clip '{}' resolved to reserved empty clip_hash 0",
                clip.name
            )));
        }
        if let Some(prev) = seen.insert(hash, clip.name.as_str()) {
            return Err(RenderError::invalid_skeleton(format!(
                "duplicate 32-bit skeletal clip hash 0x{hash:08x} between clips '{prev}' and '{}'",
                clip.name
            )));
        }
    }
    Ok(())
}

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
fn normalize_quat_safe(v: Vec4) -> Quat {
    let q = Quat::from_xyzw(v.x, v.y, v.z, v.w);
    let len_sq = q.length_squared();
    if q.is_finite() && len_sq.is_finite() && len_sq > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn value_offset(keyframe: usize, comps: usize, interpolation: AnimInterpolation) -> usize {
    match interpolation {
        AnimInterpolation::Step | AnimInterpolation::Linear => keyframe * comps,
        AnimInterpolation::CubicSpline => (keyframe * 3 + 1) * comps,
    }
}

fn sample_vec3_channel(ch: &AnimChannelTrack, sample_t: f32) -> Vec3 {
    let n = ch.times_s.len();
    if n == 1 || sample_t <= ch.times_s[0] {
        return read_vec3_at(&ch.values, value_offset(0, 3, ch.interpolation));
    }
    if sample_t >= ch.times_s[n - 1] {
        return read_vec3_at(&ch.values, value_offset(n - 1, 3, ch.interpolation));
    }
    let hi = ch.times_s.partition_point(|&t| t <= sample_t);
    let lo = hi - 1;
    match ch.interpolation {
        AnimInterpolation::Step => read_vec3_at(&ch.values, lo * 3),
        AnimInterpolation::Linear => {
            let t0 = ch.times_s[lo];
            let t1 = ch.times_s[hi];
            let dt = t1 - t0;
            let u = if dt > 1e-12 {
                ((sample_t - t0) / dt).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let v0 = read_vec3_at(&ch.values, lo * 3);
            let v1 = read_vec3_at(&ch.values, hi * 3);
            v0.lerp(v1, u)
        }
        AnimInterpolation::CubicSpline => {
            let t0 = ch.times_s[lo];
            let t1 = ch.times_s[hi];
            let dt = t1 - t0;
            if dt <= 1e-12 {
                return read_vec3_at(&ch.values, (lo * 3 + 1) * 3);
            }
            let u = ((sample_t - t0) / dt).clamp(0.0, 1.0);
            let u2 = u * u;
            let u3 = u2 * u;
            let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
            let h10 = u3 - 2.0 * u2 + u;
            let h01 = -2.0 * u3 + 3.0 * u2;
            let h11 = u3 - u2;

            let v_lo = read_vec3_at(&ch.values, (lo * 3 + 1) * 3);
            let out_lo = read_vec3_at(&ch.values, (lo * 3 + 2) * 3);
            let in_hi = read_vec3_at(&ch.values, (hi * 3) * 3);
            let v_hi = read_vec3_at(&ch.values, (hi * 3 + 1) * 3);
            v_lo * h00 + out_lo * (dt * h10) + v_hi * h01 + in_hi * (dt * h11)
        }
    }
}

fn sample_quat_channel(ch: &AnimChannelTrack, sample_t: f32) -> Quat {
    let n = ch.times_s.len();
    if n == 1 || sample_t <= ch.times_s[0] {
        return normalize_quat_safe(read_vec4_at(
            &ch.values,
            value_offset(0, 4, ch.interpolation),
        ));
    }
    if sample_t >= ch.times_s[n - 1] {
        return normalize_quat_safe(read_vec4_at(
            &ch.values,
            value_offset(n - 1, 4, ch.interpolation),
        ));
    }
    let hi = ch.times_s.partition_point(|&t| t <= sample_t);
    let lo = hi - 1;
    match ch.interpolation {
        AnimInterpolation::Step => normalize_quat_safe(read_vec4_at(&ch.values, lo * 4)),
        AnimInterpolation::Linear => {
            let t0 = ch.times_s[lo];
            let t1 = ch.times_s[hi];
            let dt = t1 - t0;
            let u = if dt > 1e-12 {
                ((sample_t - t0) / dt).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q0 = normalize_quat_safe(read_vec4_at(&ch.values, lo * 4));
            let mut q1 = normalize_quat_safe(read_vec4_at(&ch.values, hi * 4));
            if q0.dot(q1) < 0.0 {
                q1 = -q1;
            }
            q0.slerp(q1, u).normalize()
        }
        AnimInterpolation::CubicSpline => {
            let t0 = ch.times_s[lo];
            let t1 = ch.times_s[hi];
            let dt = t1 - t0;
            if dt <= 1e-12 {
                return normalize_quat_safe(read_vec4_at(&ch.values, (lo * 3 + 1) * 4));
            }
            let u = ((sample_t - t0) / dt).clamp(0.0, 1.0);
            let u2 = u * u;
            let u3 = u2 * u;
            let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
            let h10 = u3 - 2.0 * u2 + u;
            let h01 = -2.0 * u3 + 3.0 * u2;
            let h11 = u3 - u2;

            let v_lo = read_vec4_at(&ch.values, (lo * 3 + 1) * 4);
            let out_lo = read_vec4_at(&ch.values, (lo * 3 + 2) * 4);
            let in_hi = read_vec4_at(&ch.values, (hi * 3) * 4);
            let v_hi = read_vec4_at(&ch.values, (hi * 3 + 1) * 4);
            let res = v_lo * h00 + out_lo * (dt * h10) + v_hi * h01 + in_hi * (dt * h11);
            normalize_quat_safe(res)
        }
    }
}

/// Evaluates a single-source deterministic skeletal pose from `skeleton` (`.tskel`) and
/// `anim_set` (`.tanim`) at `(current_tick, fixed_dt_s)`, driven by optional [`SkeletalAnimState`]
/// (`SKELETAL_ANIM_FLAG_LOOP`) and optional `fallback_clip_name`.
pub fn sample_skeletal_pose(
    skeleton: &CookedSkeleton,
    anim_set: &CookedAnimSet,
    state: Option<SkeletalAnimState>,
    fallback_clip_name: Option<&str>,
    current_tick: u64,
    fixed_dt_s: f32,
) -> RenderResult<SampledSkeletalPose> {
    validate_skeletal_clip_hashes(anim_set)?;

    if !fixed_dt_s.is_finite() || fixed_dt_s < 0.0 {
        return Err(RenderError::invalid_skeleton(format!(
            "fixed_dt_s ({fixed_dt_s}) must be finite and >= 0.0"
        )));
    }
    let joint_count = skeleton.joints.len();
    if joint_count == 0 {
        return Err(RenderError::invalid_skeleton(
            "skeleton must contain at least 1 joint",
        ));
    }
    if anim_set.clips.is_empty() {
        return Err(RenderError::invalid_skeleton(
            "animation set contains no clips",
        ));
    }

    let clip = state
        .filter(|s| s.clip_hash != 0)
        .and_then(|s| {
            anim_set
                .clips
                .iter()
                .find(|c| anim_clip_id(&c.name) == s.clip_hash)
        })
        .or_else(|| {
            fallback_clip_name.and_then(|name| {
                let trimmed = name.trim();
                anim_set
                    .clips
                    .iter()
                    .find(|c| c.name == name || c.name.trim() == trimmed)
            })
        })
        .or_else(|| anim_set.clips.first())
        .ok_or_else(|| RenderError::invalid_skeleton("animation set contains no clips"))?;

    let elapsed_ticks = state.map_or(current_tick, |s| current_tick.saturating_sub(s.start_tick));
    let elapsed_s_f64 = (elapsed_ticks as f64) * f64::from(fixed_dt_s);

    let looping = match state {
        Some(s) => s.is_looping(),
        None => clip.looping,
    };

    let (sample_t, normalized_time) = if clip.duration_s.is_finite() && clip.duration_s > 0.0 {
        let dur_f64 = f64::from(clip.duration_s);
        let t_f64 = if looping {
            elapsed_s_f64.rem_euclid(dur_f64)
        } else {
            elapsed_s_f64.clamp(0.0, dur_f64)
        };
        let norm = ((t_f64 / dur_f64) as f32).clamp(0.0, 1.0);
        (t_f64 as f32, norm)
    } else {
        (0.0_f32, 0.0_f32)
    };

    // Derive bind-pose rest local TRS for each joint from `inverse_bind_matrix`.
    let mut ibms = Vec::with_capacity(joint_count);
    let mut bind_worlds = Vec::with_capacity(joint_count);
    for joint in &skeleton.joints {
        let ibm = Mat4::from_cols_array(&joint.inverse_bind_matrix);
        let bind_world = if ibm.is_finite() && ibm.determinant().abs() > 1e-12 {
            ibm.inverse()
        } else {
            Mat4::IDENTITY
        };
        ibms.push(ibm);
        bind_worlds.push(bind_world);
    }

    let mut translations = Vec::with_capacity(joint_count);
    let mut rotations = Vec::with_capacity(joint_count);
    let mut scales = Vec::with_capacity(joint_count);
    for (idx, joint) in skeleton.joints.iter().enumerate() {
        let rest_local = match joint.parent {
            Some(parent_u32) if (parent_u32 as usize) < joint_count => {
                ibms[parent_u32 as usize] * bind_worlds[idx]
            }
            _ => bind_worlds[idx],
        };
        let (t, r, s) =
            decompose_signed_trs(rest_local).unwrap_or((Vec3::ZERO, Quat::IDENTITY, Vec3::ONE));
        translations.push(t);
        rotations.push(r);
        scales.push(s);
    }

    for ch in &clip.channels {
        let j = ch.joint_index as usize;
        if j >= joint_count || ch.times_s.is_empty() {
            continue;
        }
        let comps = match ch.property {
            AnimTargetProperty::Translation | AnimTargetProperty::Scale => 3usize,
            AnimTargetProperty::Rotation => 4usize,
        };
        let mult = match ch.interpolation {
            AnimInterpolation::Step | AnimInterpolation::Linear => 1usize,
            AnimInterpolation::CubicSpline => 3usize,
        };
        let expected_values = ch
            .times_s
            .len()
            .checked_mul(comps)
            .and_then(|v| v.checked_mul(mult))
            .ok_or_else(|| {
                RenderError::invalid_skeleton("skeletal animation channel value count overflow")
            })?;
        if ch.values.len() != expected_values {
            return Err(RenderError::invalid_skeleton(format!(
                "skeletal animation channel for joint {j} has values length {}, expected {expected_values}",
                ch.values.len()
            )));
        }

        match ch.property {
            AnimTargetProperty::Translation => {
                translations[j] = sample_vec3_channel(ch, sample_t);
            }
            AnimTargetProperty::Rotation => {
                rotations[j] = sample_quat_channel(ch, sample_t);
            }
            AnimTargetProperty::Scale => {
                scales[j] = sample_vec3_channel(ch, sample_t);
            }
        }
    }

    let mut local_mats = Vec::with_capacity(joint_count);
    for i in 0..joint_count {
        let q = rotations[i];
        let rot = if q.is_finite() && q.length_squared() > 1e-12 {
            q.normalize()
        } else {
            Quat::IDENTITY
        };
        local_mats.push(Mat4::from_scale_rotation_translation(
            scales[i],
            rot,
            translations[i],
        ));
    }

    let skin_matrices = compute_skinning_matrices(skeleton, &local_mats)?;
    Ok(SampledSkeletalPose {
        clip_hash: anim_clip_id(&clip.name),
        normalized_time: canonicalize_zero_f32(normalized_time),
        skin_matrices,
    })
}

#[cfg(test)]
mod tests {
    use core::f32::consts::FRAC_PI_2;

    use tethys_assets::CookedJoint;
    use tethys_core::math::{Quat, Vec3};

    use super::*;
    use crate::error::RenderErrorCode;

    fn make_two_bone_skeleton() -> (CookedSkeleton, Mat4, Mat4) {
        let root_bind = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
        let child_local_bind = Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0));
        let child_world_bind = root_bind * child_local_bind;

        let skel = CookedSkeleton {
            joints: vec![
                CookedJoint {
                    name: "root".to_owned(),
                    parent: None,
                    inverse_bind_matrix: root_bind.inverse().to_cols_array(),
                    is_socket: false,
                },
                CookedJoint {
                    name: "child".to_owned(),
                    parent: Some(0),
                    inverse_bind_matrix: child_world_bind.inverse().to_cols_array(),
                    is_socket: true,
                },
            ],
            sockets: vec!["child".to_owned()],
            hierarchy_compact: "root>child".to_owned(),
        };
        (skel, root_bind, child_local_bind)
    }

    #[test]
    fn bind_pose_yields_identity_and_parent_rotation_propagates_to_child() {
        let (skel, root_bind, child_local_bind) = make_two_bone_skeleton();

        // Bind pose -> exact identity skinning matrices.
        let bind_palette =
            compute_skinning_matrices(&skel, &[root_bind, child_local_bind]).expect("bind pose");
        assert_eq!(bind_palette.len(), 2);
        for m in &bind_palette {
            assert!(
                (*m - Mat4::IDENTITY)
                    .to_cols_array()
                    .iter()
                    .all(|v| v.abs() < 1e-5)
            );
        }

        // Rotate root 90 deg around Z at y=1, with uniform scale 1.5 on root:
        // A vertex bound to child at bind-space (0, 3, 0) has child-local position (0, 0, 0)
        // relative to child origin (0, 3, 0) -> after root rotates +90 deg Z around (0,1,0) with scale 1.5,
        // child origin moves from (0, 1 + 2, 0) to (0 - 1.5 * 2, 1, 0) = (-3.0, 1.0, 0.0)!
        let root_posed = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.5),
            Quat::from_rotation_z(FRAC_PI_2),
            Vec3::new(0.0, 1.0, 0.0),
        );
        let posed_palette =
            compute_skinning_matrices(&skel, &[root_posed, child_local_bind]).expect("posed");
        let skinned_tip = (posed_palette[1] * Vec3::new(0.0, 3.0, 0.0).extend(1.0)).truncate();
        assert!((skinned_tip - Vec3::new(-3.0, 1.0, 0.0)).length() < 1e-4);
    }

    #[test]
    fn enforces_max_skin_joints_cycle_detection_and_rejects_non_uniform_bone_scale() {
        let (skel, root_bind, _child_local_bind) = make_two_bone_skeleton();

        // Non-uniform bone scale [2.0, 1.0, 1.0] MUST be rejected with ErrRenderInvalidSkeleton!
        let non_uniform_child = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 1.0, 1.0),
            Quat::IDENTITY,
            Vec3::new(0.0, 2.0, 0.0),
        );
        let err = compute_skinning_matrices(&skel, &[root_bind, non_uniform_child])
            .expect_err("non-uniform bone scale must be rejected in v1");
        assert_eq!(err.error_code(), RenderErrorCode::ErrRenderInvalidSkeleton);

        // Mismatched local_joint_transforms slice length rejected.
        assert_eq!(
            compute_skinning_matrices(&skel, &[root_bind])
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderInvalidSkeleton
        );

        // Cyclic parent hierarchy (0 -> 1, 1 -> 0) rejected cleanly without infinite recursion.
        let mut cyclic = skel.clone();
        cyclic.joints[0].parent = Some(1);
        cyclic.joints[1].parent = Some(0);
        assert_eq!(
            compute_skinning_matrices(&cyclic, &[Mat4::IDENTITY, Mat4::IDENTITY])
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderInvalidSkeleton
        );

        // Exactly MAX_SKIN_JOINTS (128) joints succeeds; 129 joints fails!
        let make_n_joints = |n: usize| -> CookedSkeleton {
            CookedSkeleton {
                joints: (0..n)
                    .map(|i| CookedJoint {
                        name: format!("j_{i}"),
                        parent: if i == 0 { None } else { Some((i - 1) as u32) },
                        inverse_bind_matrix: Mat4::IDENTITY.to_cols_array(),
                        is_socket: false,
                    })
                    .collect(),
                sockets: Vec::new(),
                hierarchy_compact: "j_0".to_owned(),
            }
        };
        let skel_128 = make_n_joints(MAX_SKIN_JOINTS);
        let locals_128 = vec![Mat4::IDENTITY; MAX_SKIN_JOINTS];
        assert_eq!(
            compute_skinning_matrices(&skel_128, &locals_128)
                .expect("128 joints valid")
                .len(),
            MAX_SKIN_JOINTS
        );

        let skel_129 = make_n_joints(MAX_SKIN_JOINTS + 1);
        let locals_129 = vec![Mat4::IDENTITY; MAX_SKIN_JOINTS + 1];
        assert_eq!(
            compute_skinning_matrices(&skel_129, &locals_129)
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderInvalidSkeleton
        );
    }

    #[test]
    fn sample_skeletal_pose_respects_loop_flag_start_tick_interpolations_and_hash_collisions() {
        use tethys_assets::CookedAnimClip;
        use tethys_sim::SKELETAL_ANIM_FLAG_LOOP;

        let (skel, _, _) = make_two_bone_skeleton();

        // Build clips covering Linear (translation + rotation + uniform scale), Step, and CubicSpline.
        let q_id = Quat::IDENTITY;
        let q_90 = Quat::from_rotation_z(FRAC_PI_2);
        // Negate q_90 to also exercise shortest-arc slerp sign flip!
        let q_90_neg = -q_90;

        let linear_clip = CookedAnimClip {
            name: "walk".to_owned(),
            duration_s: 1.0,
            ticks_60hz: 60,
            looping: true,
            markers: Vec::new(),
            channels: vec![
                AnimChannelTrack {
                    joint_index: 0,
                    property: AnimTargetProperty::Translation,
                    interpolation: AnimInterpolation::Linear,
                    times_s: vec![0.0, 1.0],
                    values: vec![0.0, 1.0, 0.0, 2.0, 1.0, 0.0],
                },
                AnimChannelTrack {
                    joint_index: 1,
                    property: AnimTargetProperty::Rotation,
                    interpolation: AnimInterpolation::Linear,
                    times_s: vec![0.0, 1.0],
                    values: vec![
                        q_id.x, q_id.y, q_id.z, q_id.w, q_90_neg.x, q_90_neg.y, q_90_neg.z,
                        q_90_neg.w,
                    ],
                },
                AnimChannelTrack {
                    joint_index: 0,
                    property: AnimTargetProperty::Scale,
                    interpolation: AnimInterpolation::Linear,
                    times_s: vec![0.0, 1.0],
                    values: vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                },
            ],
        };

        let step_clip = CookedAnimClip {
            name: "step_hit".to_owned(),
            duration_s: 1.0,
            ticks_60hz: 60,
            looping: false,
            markers: Vec::new(),
            channels: vec![AnimChannelTrack {
                joint_index: 0,
                property: AnimTargetProperty::Translation,
                interpolation: AnimInterpolation::Step,
                times_s: vec![0.0, 0.5, 1.0],
                values: vec![0.0, 1.0, 0.0, 4.0, 1.0, 0.0, 8.0, 1.0, 0.0],
            }],
        };

        let spline_clip = CookedAnimClip {
            name: "cubic_arc".to_owned(),
            duration_s: 1.0,
            ticks_60hz: 60,
            looping: false,
            markers: Vec::new(),
            channels: vec![
                AnimChannelTrack {
                    joint_index: 0,
                    property: AnimTargetProperty::Translation,
                    interpolation: AnimInterpolation::CubicSpline,
                    times_s: vec![0.0, 1.0],
                    // (in_t, val, out_t) for k=0 and k=1
                    values: vec![
                        0.0, 0.0, 0.0, // k0 in
                        0.0, 1.0, 0.0, // k0 val
                        0.0, 4.0, 0.0, // k0 out (bumps +Y at midpoint!)
                        0.0, -4.0, 0.0, // k1 in
                        2.0, 1.0, 0.0, // k1 val
                        0.0, 0.0, 0.0, // k1 out
                    ],
                },
                AnimChannelTrack {
                    joint_index: 1,
                    property: AnimTargetProperty::Rotation,
                    interpolation: AnimInterpolation::CubicSpline,
                    times_s: vec![0.0, 1.0],
                    values: vec![
                        0.0, 0.0, 0.0, 0.0, // k0 in
                        q_id.x, q_id.y, q_id.z, q_id.w, // k0 val
                        0.0, 0.0, 0.0, 0.0, // k0 out
                        0.0, 0.0, 0.0, 0.0, // k1 in
                        q_90.x, q_90.y, q_90.z, q_90.w, // k1 val
                        0.0, 0.0, 0.0, 0.0, // k1 out
                    ],
                },
            ],
        };

        let anim_set = CookedAnimSet {
            clips: vec![linear_clip, step_clip, spline_clip],
        };
        let dt = 1.0 / 60.0;

        // 1. start_tick == current_tick evaluates cleanly at normalized_time == 0.0 (bind pose -> identity).
        let walk_hash = anim_clip_id("walk");
        let start_pose = sample_skeletal_pose(
            &skel,
            &anim_set,
            Some(SkeletalAnimState {
                start_tick: 42,
                clip_hash: walk_hash,
                flags: SKELETAL_ANIM_FLAG_LOOP,
            }),
            None,
            42,
            dt,
        )
        .expect("start_tick == current_tick");
        assert_eq!(start_pose.clip_hash, walk_hash);
        assert_eq!(start_pose.normalized_time, 0.0);
        assert!((start_pose.skin_matrices[0] - Mat4::IDENTITY).abs_diff_eq(Mat4::ZERO, 1e-5));

        // 2. Looping (`SKELETAL_ANIM_FLAG_LOOP` set): 90 ticks after start on 1.0s clip wraps to 0.5!
        let loop_pose = sample_skeletal_pose(
            &skel,
            &anim_set,
            Some(SkeletalAnimState {
                start_tick: 10,
                clip_hash: walk_hash,
                flags: SKELETAL_ANIM_FLAG_LOOP,
            }),
            None,
            100,
            dt,
        )
        .expect("looping pose");
        assert!((loop_pose.normalized_time - 0.5).abs() < 1e-4);
        // Root translated by +1.0 X and scaled uniformly to 1.5 -> non-identity skin matrix!
        assert!(!loop_pose.skin_matrices[0].abs_diff_eq(Mat4::IDENTITY, 1e-3));
        assert!(!loop_pose.skin_matrices[1].abs_diff_eq(Mat4::IDENTITY, 1e-3));
        let root_pos =
            (loop_pose.skin_matrices[0] * Vec3::new(0.0, 1.0, 0.0).extend(1.0)).truncate();
        assert!((root_pos - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-3);

        // 3. One-shot (`SKELETAL_ANIM_FLAG_LOOP` cleared): clamps at end (normalized_time == 1.0).
        let oneshot_pose = sample_skeletal_pose(
            &skel,
            &anim_set,
            Some(SkeletalAnimState {
                start_tick: 10,
                clip_hash: walk_hash,
                flags: 0,
            }),
            None,
            190,
            dt,
        )
        .expect("one-shot clamped pose");
        assert!((oneshot_pose.normalized_time - 1.0).abs() < 1e-5);
        let clamped_root_pos =
            (oneshot_pose.skin_matrices[0] * Vec3::new(0.0, 1.0, 0.0).extend(1.0)).truncate();
        assert!((clamped_root_pos - Vec3::new(2.0, 1.0, 0.0)).length() < 1e-3);

        // 4. Step interpolation holds previous keyframe until next keyframe timestamp.
        let step_hash = anim_clip_id("step_hit");
        let step_early = sample_skeletal_pose(
            &skel,
            &anim_set,
            Some(SkeletalAnimState {
                start_tick: 0,
                clip_hash: step_hash,
                flags: 0,
            }),
            None,
            15, // 0.25s -> still holds keyframe 0 (x=0.0)
            dt,
        )
        .expect("step early");
        let step_early_pos =
            (step_early.skin_matrices[0] * Vec3::new(0.0, 1.0, 0.0).extend(1.0)).truncate();
        assert!((step_early_pos.x - 0.0).abs() < 1e-4);

        let step_mid = sample_skeletal_pose(
            &skel,
            &anim_set,
            Some(SkeletalAnimState {
                start_tick: 0,
                clip_hash: step_hash,
                flags: 0,
            }),
            None,
            45, // 0.75s -> holds keyframe 1 (x=4.0)
            dt,
        )
        .expect("step mid");
        let step_mid_pos =
            (step_mid.skin_matrices[0] * Vec3::new(0.0, 1.0, 0.0).extend(1.0)).truncate();
        assert!((step_mid_pos.x - 4.0).abs() < 1e-4);

        // 5. CubicSpline interpolation lifts Y via Hermite tangents at midpoint t=0.5 (h10=0.125, h11=-0.125 -> +1.0 Y!).
        let spline_hash = anim_clip_id("cubic_arc");
        let spline_mid = sample_skeletal_pose(
            &skel,
            &anim_set,
            Some(SkeletalAnimState {
                start_tick: 0,
                clip_hash: spline_hash,
                flags: 0,
            }),
            None,
            30, // 0.5s
            dt,
        )
        .expect("cubic spline mid");
        let spline_mid_pos =
            (spline_mid.skin_matrices[0] * Vec3::new(0.0, 1.0, 0.0).extend(1.0)).truncate();
        assert!((spline_mid_pos.x - 1.0).abs() < 1e-3);
        assert!(
            (spline_mid_pos.y - 2.0).abs() < 1e-3,
            "expected Hermite tangent lift to y=2.0, got {spline_mid_pos:?}"
        );

        // 6. Duplicate clip hash is rejected cleanly.
        let dup_set = CookedAnimSet {
            clips: vec![
                CookedAnimClip {
                    name: "idle".to_owned(),
                    duration_s: 1.0,
                    ticks_60hz: 60,
                    looping: true,
                    markers: Vec::new(),
                    channels: Vec::new(),
                },
                CookedAnimClip {
                    name: " idle ".to_owned(),
                    duration_s: 1.0,
                    ticks_60hz: 60,
                    looping: true,
                    markers: Vec::new(),
                    channels: Vec::new(),
                },
            ],
        };
        assert_eq!(
            sample_skeletal_pose(&skel, &dup_set, None, None, 0, dt)
                .expect_err("duplicate clip hash must fail")
                .error_code(),
            RenderErrorCode::ErrRenderInvalidSkeleton
        );
    }
}
