//! CPU skeletal hierarchy propagation and WebGPU-safe skinning palette generation (`.tskel`).
//!
//! [`compute_skinning_matrices`] evaluates `skin_mat[i] = world[i] * inverse_bind_matrix[i]` for up
//! to [`MAX_SKIN_JOINTS`] (`128`) joints and enforces uniform bone scale (`SKIN_UNIFORM_SCALE_TOLERANCE`)
//! in v1 so `SkinningPaletteUniform` stays within `8192` bytes (`128 * 64 B`) — fitting inside
//! every WebGPU, Vulkan, DX12, and Lavapipe adapter's `max_uniform_buffer_binding_size` without
//! requiring vertex-stage storage buffers, while WGSL vertex shaders safely transform normals and
//! tangents followed by post-skin Gram-Schmidt tangent re-orthogonalization.

use tethys_assets::CookedSkeleton;
use tethys_core::math::{Mat3, Mat4};

use crate::error::{RenderError, RenderResult};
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
}
