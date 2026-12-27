//! Immutable simulation-plane skeleton with precomputed minimal ancestor chains for
//! `sim_socket: true` joints.
//!
//! Non-socket bones outside every socket's ancestor chain are never evaluated during
//! `SimPhase::AnimationTick`.

use std::collections::BTreeMap;

use tethys_core::math::{Mat3, Mat4, Quat, Vec3, Vec4, canonicalize_zero_f32};

use crate::anim::clip::{AnimClip, SimAnimProperty, normalize_quat_safe};
use crate::components::{Transform3D, anim_socket_id};
use crate::error::{SimError, SimResult};

const TRS_DET_EPSILON: f32 = 1e-6;
const TRS_SCALE_EPSILON: f32 = 1e-6;
const TRS_ORTHO_EPSILON: f32 = 1e-3;
const TRS_AFFINE_ROW_EPSILON: f32 = 1e-4;

#[inline]
fn canonical_f32_3(v: [f32; 3]) -> [f32; 3] {
    [
        canonicalize_zero_f32(v[0]),
        canonicalize_zero_f32(v[1]),
        canonicalize_zero_f32(v[2]),
    ]
}

#[inline]
fn canonical_f32_4(v: [f32; 4]) -> [f32; 4] {
    [
        canonicalize_zero_f32(v[0]),
        canonicalize_zero_f32(v[1]),
        canonicalize_zero_f32(v[2]),
        canonicalize_zero_f32(v[3]),
    ]
}

/// Decomposes an affine 4x4 column-major transform matrix into `(translation, unit_rotation, scale)`,
/// handling negative-determinant mirrored transforms via X-column negation identically to
/// `tethys-render`'s `decompose_signed_trs`.
pub(crate) fn decompose_signed_trs(mat: Mat4) -> Option<(Vec3, Quat, Vec3)> {
    if !mat.is_finite() {
        return None;
    }
    if mat.x_axis.w.abs() > TRS_AFFINE_ROW_EPSILON
        || mat.y_axis.w.abs() > TRS_AFFINE_ROW_EPSILON
        || mat.z_axis.w.abs() > TRS_AFFINE_ROW_EPSILON
        || (mat.w_axis.w - 1.0).abs() > TRS_AFFINE_ROW_EPSILON
    {
        return None;
    }

    let mut c0 = mat.x_axis.truncate();
    let c1 = mat.y_axis.truncate();
    let c2 = mat.z_axis.truncate();
    let pos = mat.w_axis.truncate();

    let det = Mat3::from_cols(c0, c1, c2).determinant();
    if !det.is_finite() || det.abs() <= TRS_DET_EPSILON {
        return None;
    }

    let mirrored = det < -TRS_DET_EPSILON;
    if mirrored {
        c0 = -c0;
    }

    let sx = c0.length();
    let sy = c1.length();
    let sz = c2.length();
    if !sx.is_finite()
        || !sy.is_finite()
        || !sz.is_finite()
        || sx <= TRS_SCALE_EPSILON
        || sy <= TRS_SCALE_EPSILON
        || sz <= TRS_SCALE_EPSILON
    {
        return None;
    }

    let r0 = c0 / sx;
    let r1 = c1 / sy;
    let r2 = c2 / sz;
    if r0.dot(r1).abs() > TRS_ORTHO_EPSILON
        || r0.dot(r2).abs() > TRS_ORTHO_EPSILON
        || r1.dot(r2).abs() > TRS_ORTHO_EPSILON
    {
        return None;
    }

    let rot = Quat::from_mat3(&Mat3::from_cols(r0, r1, r2)).normalize();
    if !rot.is_finite() {
        return None;
    }
    let signed_sx = if mirrored { -sx } else { sx };
    Some((pos, rot, Vec3::new(signed_sx, sy, sz)))
}

/// Converts a finite affine world 4x4 matrix into a canonical [`Transform3D`] (`-0.0 -> +0.0`,
/// finite components, unit quaternion).
///
/// Uses exact signed-TRS decomposition when the basis is orthogonal and falls back to
/// deterministic Gram-Schmidt orthonormalization when parent non-uniform scale introduces mild
/// shear, returning `None` for non-finite or singular matrices.
pub(crate) fn mat4_to_transform3d(mat: Mat4) -> Option<Transform3D> {
    if !mat.is_finite() {
        return None;
    }
    if let Some((pos, rot, scale)) = decompose_signed_trs(mat) {
        return Some(Transform3D::from_pos_rot_scale(pos, rot, scale));
    }

    if mat.x_axis.w.abs() > TRS_AFFINE_ROW_EPSILON
        || mat.y_axis.w.abs() > TRS_AFFINE_ROW_EPSILON
        || mat.z_axis.w.abs() > TRS_AFFINE_ROW_EPSILON
        || (mat.w_axis.w - 1.0).abs() > TRS_AFFINE_ROW_EPSILON
    {
        return None;
    }

    let mut c0 = mat.x_axis.truncate();
    let c1 = mat.y_axis.truncate();
    let c2 = mat.z_axis.truncate();
    let pos = mat.w_axis.truncate();
    let det = Mat3::from_cols(c0, c1, c2).determinant();
    if !det.is_finite() || det.abs() <= TRS_DET_EPSILON {
        return None;
    }
    let mirrored = det < -TRS_DET_EPSILON;
    if mirrored {
        c0 = -c0;
    }
    let sx = c0.length();
    let sy = c1.length();
    let sz = c2.length();
    if sx <= TRS_SCALE_EPSILON || sy <= TRS_SCALE_EPSILON || sz <= TRS_SCALE_EPSILON {
        return None;
    }

    // Deterministic Gram-Schmidt orthonormalization for sheared affine matrices.
    let u0 = c0 / sx;
    let v1 = c1 - u0 * c1.dot(u0);
    let v1_len = v1.length();
    if v1_len <= TRS_SCALE_EPSILON {
        return None;
    }
    let u1 = v1 / v1_len;
    let u2 = u0.cross(u1);
    let u2_len = u2.length();
    if u2_len <= TRS_SCALE_EPSILON {
        return None;
    }
    let u2 = u2 / u2_len;
    let rot = Quat::from_mat3(&Mat3::from_cols(u0, u1, u2)).normalize();
    if !rot.is_finite() {
        return None;
    }
    let signed_sx = if mirrored { -sx } else { sx };
    Some(Transform3D::from_pos_rot_scale(
        pos,
        rot,
        Vec3::new(signed_sx, sy, sz),
    ))
}

/// Single joint descriptor inside a simulation-plane [`SimSkeleton`].
#[derive(Clone, Debug, PartialEq)]
pub struct SimJoint {
    /// Human-readable joint name (e.g. `"hand_r"`).
    pub name: String,
    /// Optional parent joint index in [`SimSkeleton::joints`].
    pub parent: Option<u32>,
    /// Rest-pose local translation `[x, y, z]`.
    pub rest_translation: [f32; 3],
    /// Rest-pose local unit rotation quaternion `[x, y, z, w]`.
    pub rest_rotation: [f32; 4],
    /// Rest-pose local scale `[sx, sy, sz]`.
    pub rest_scale: [f32; 3],
    /// Whether this joint is exposed as a deterministic simulation socket (`sim_socket: true`).
    pub is_socket: bool,
    /// Deterministic 32-bit socket identifier (`anim_socket_id(&name)` when `is_socket`, else `0`).
    pub socket_id: u32,
}

impl SimJoint {
    /// Constructs a canonical [`SimJoint`], automatically computing `socket_id = anim_socket_id(&name)`
    /// when `is_socket` is `true`.
    pub fn new(
        name: impl Into<String>,
        parent: Option<u32>,
        rest_translation: [f32; 3],
        rest_rotation: [f32; 4],
        rest_scale: [f32; 3],
        is_socket: bool,
    ) -> Self {
        let name = name.into();
        let socket_id = if is_socket { anim_socket_id(&name) } else { 0 };
        Self {
            name,
            parent,
            rest_translation: canonical_f32_3(rest_translation),
            rest_rotation: canonical_f32_4(rest_rotation),
            rest_scale: canonical_f32_3(rest_scale),
            is_socket,
            socket_id,
        }
    }

    /// Constructs a [`SimJoint`] with identity rest TRS (`pos = 0`, `rot = identity`, `scale = 1`).
    pub fn identity(name: impl Into<String>, parent: Option<u32>, is_socket: bool) -> Self {
        Self::new(
            name,
            parent,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            is_socket,
        )
    }
}

/// Raw cooked-joint input carrying a column-major 4x4 `inverse_bind_matrix` for constructing a
/// [`SimSkeleton`] without depending on `tethys-assets`.
#[derive(Clone, Debug, PartialEq)]
pub struct SimJointIbmInput {
    /// Human-readable joint name.
    pub name: String,
    /// Optional parent joint index.
    pub parent: Option<u32>,
    /// Column-major 4x4 inverse bind matrix.
    pub inverse_bind_matrix: [f32; 16],
    /// Whether this joint is exposed as a deterministic simulation socket (`sim_socket: true`).
    pub is_socket: bool,
}

/// Precomputed minimal root-to-socket ancestor chain for one `sim_socket: true` joint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SocketChain {
    /// Deterministic socket identifier (`anim_socket_id(&joint.name)`).
    pub socket_id: u32,
    /// Joint index of the socket joint itself in [`SimSkeleton::joints`].
    pub socket_joint_index: usize,
    /// Joint indices ordered strictly from root ancestor down to `socket_joint_index` (inclusive).
    pub chain: Vec<usize>,
}

/// Immutable simulation-plane skeleton storing rest-pose local TRS and precomputed minimal
/// ancestor chains for `sim_socket: true` joints only.
#[derive(Clone, Debug, PartialEq)]
pub struct SimSkeleton {
    id: u32,
    name: String,
    joints: Vec<SimJoint>,
    sockets: BTreeMap<u32, SocketChain>,
}

impl SimSkeleton {
    /// Constructs and validates a [`SimSkeleton`], rejecting out-of-bounds parents, parent cycles,
    /// non-finite rest transforms, or duplicate socket IDs, and precomputing minimal ancestor
    /// chains exclusively for `is_socket == true` joints.
    pub fn new(id: u32, name: impl Into<String>, mut joints: Vec<SimJoint>) -> SimResult<Self> {
        if id == 0 {
            return Err(SimError::InvalidAnimation {
                reason: "SimSkeleton id must be non-zero".to_owned(),
            });
        }
        let name = name.into();
        let joint_count = joints.len();
        if joint_count == 0 {
            return Err(SimError::InvalidAnimation {
                reason: format!("SimSkeleton '{name}' must contain at least 1 joint"),
            });
        }

        for (idx, joint) in joints.iter_mut().enumerate() {
            if let Some(parent_u32) = joint.parent {
                let p = parent_u32 as usize;
                if p >= joint_count || p == idx {
                    return Err(SimError::InvalidAnimation {
                        reason: format!(
                            "SimSkeleton '{name}' joint {idx} ('{}') has invalid parent index {parent_u32}",
                            joint.name
                        ),
                    });
                }
            }
            for &v in joint
                .rest_translation
                .iter()
                .chain(joint.rest_rotation.iter())
                .chain(joint.rest_scale.iter())
            {
                if !v.is_finite() {
                    return Err(SimError::InvalidAnimation {
                        reason: format!(
                            "SimSkeleton '{name}' joint {idx} ('{}') has non-finite rest TRS",
                            joint.name
                        ),
                    });
                }
            }
            joint.rest_translation = canonical_f32_3(joint.rest_translation);
            let q = normalize_quat_safe(Vec4::from_array(joint.rest_rotation));
            joint.rest_rotation = canonical_f32_4([q.x, q.y, q.z, q.w]);
            joint.rest_scale = canonical_f32_3(joint.rest_scale);
            if joint.is_socket {
                if joint.socket_id == 0 {
                    joint.socket_id = anim_socket_id(&joint.name);
                }
                if joint.socket_id == 0 {
                    return Err(SimError::InvalidAnimation {
                        reason: format!(
                            "SimSkeleton '{name}' socket joint {idx} ('{}') resolved to reserved socket_id 0",
                            joint.name
                        ),
                    });
                }
            } else {
                joint.socket_id = 0;
            }
        }

        // Iterative 3-color cycle detection over the full joint hierarchy (`0=unvisited, 1=visiting, 2=visited`).
        let mut color = vec![0u8; joint_count];
        let mut stack = Vec::with_capacity(joint_count);
        for start in 0..joint_count {
            if color[start] == 2 {
                continue;
            }
            stack.clear();
            let mut cur = start;
            loop {
                match color[cur] {
                    2 => break,
                    1 => {
                        return Err(SimError::InvalidAnimation {
                            reason: format!(
                                "cycle detected in SimSkeleton '{name}' hierarchy at joint {cur} ('{}')",
                                joints[cur].name
                            ),
                        });
                    }
                    _ => {
                        color[cur] = 1;
                        stack.push(cur);
                        match joints[cur].parent {
                            Some(p) => cur = p as usize,
                            None => break,
                        }
                    }
                }
            }
            while let Some(node) = stack.pop() {
                color[node] = 2;
            }
        }

        // Precompute minimal root-to-socket ancestor chain ONLY for `is_socket == true` joints.
        let mut sockets = BTreeMap::new();
        for (idx, joint) in joints.iter().enumerate() {
            if !joint.is_socket {
                continue;
            }
            let mut chain = Vec::new();
            let mut cur = Some(idx);
            while let Some(j) = cur {
                chain.push(j);
                cur = joints[j].parent.map(|p| p as usize);
            }
            chain.reverse();
            let socket_id = joint.socket_id;
            if sockets
                .insert(
                    socket_id,
                    SocketChain {
                        socket_id,
                        socket_joint_index: idx,
                        chain,
                    },
                )
                .is_some()
            {
                return Err(SimError::InvalidAnimation {
                    reason: format!(
                        "duplicate socket_id 0x{socket_id:08x} in SimSkeleton '{name}' at joint {idx} ('{}')",
                        joint.name
                    ),
                });
            }
        }

        Ok(Self {
            id,
            name,
            joints,
            sockets,
        })
    }

    /// Constructs a [`SimSkeleton`] from raw joint `inverse_bind_matrix` arrays by deriving each
    /// joint's `rest_local` TRS via `ibm[parent] * bind_world[idx]` identically to
    /// `tethys-render/src/scene/skinning.rs`.
    pub fn from_joint_ibms(
        id: u32,
        name: impl Into<String>,
        inputs: &[SimJointIbmInput],
    ) -> SimResult<Self> {
        let joint_count = inputs.len();
        let mut ibms = Vec::with_capacity(joint_count);
        let mut bind_worlds = Vec::with_capacity(joint_count);
        for input in inputs {
            let ibm = Mat4::from_cols_array(&input.inverse_bind_matrix);
            let bind_world = if ibm.is_finite() && ibm.determinant().abs() > 1e-12 {
                ibm.inverse()
            } else {
                Mat4::IDENTITY
            };
            ibms.push(ibm);
            bind_worlds.push(bind_world);
        }

        let mut joints = Vec::with_capacity(joint_count);
        for (idx, input) in inputs.iter().enumerate() {
            let rest_local = match input.parent {
                Some(parent_u32) if (parent_u32 as usize) < joint_count => {
                    ibms[parent_u32 as usize] * bind_worlds[idx]
                }
                _ => bind_worlds[idx],
            };
            let (t, r, s) =
                decompose_signed_trs(rest_local).unwrap_or((Vec3::ZERO, Quat::IDENTITY, Vec3::ONE));
            joints.push(SimJoint::new(
                input.name.clone(),
                input.parent,
                t.to_array(),
                [r.x, r.y, r.z, r.w],
                s.to_array(),
                input.is_socket,
            ));
        }
        Self::new(id, name, joints)
    }

    /// Returns this skeleton's unique non-zero identifier.
    #[inline]
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// Returns this skeleton's human-readable name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns all joints in this skeleton.
    #[inline]
    pub fn joints(&self) -> &[SimJoint] {
        &self.joints
    }

    /// Returns the map of precomputed `sim_socket: true` ancestor chains keyed by `socket_id`.
    #[inline]
    pub fn sockets(&self) -> &BTreeMap<u32, SocketChain> {
        &self.sockets
    }

    /// Looks up the precomputed [`SocketChain`] for `socket_id`, if this skeleton exposes it.
    #[inline]
    pub fn socket_chain(&self, socket_id: u32) -> Option<&SocketChain> {
        self.sockets.get(&socket_id)
    }

    /// Returns `true` if `socket_id` corresponds to a `sim_socket: true` joint on this skeleton.
    #[inline]
    pub fn has_socket(&self, socket_id: u32) -> bool {
        self.sockets.contains_key(&socket_id)
    }

    /// Evaluates the skeleton-local 4x4 transform of `socket_id` at `sample_t` seconds by walking
    /// ONLY its precomputed minimal ancestor chain (`root -> ... -> socket`).
    pub fn evaluate_socket_local_mat4(
        &self,
        socket_id: u32,
        clip: Option<&AnimClip>,
        channel_map: Option<&BTreeMap<u32, [Option<usize>; 3]>>,
        sample_t: f32,
    ) -> Option<Mat4> {
        let socket_chain = self.sockets.get(&socket_id)?;
        let mut acc = Mat4::IDENTITY;

        for &joint_idx in &socket_chain.chain {
            let joint = &self.joints[joint_idx];
            let mut translation = Vec3::from_array(joint.rest_translation);
            let mut rotation = normalize_quat_safe(Vec4::from_array(joint.rest_rotation));
            let mut scale = Vec3::from_array(joint.rest_scale);

            if let Some(clip) = clip {
                let joint_u32 = joint_idx as u32;
                if let Some(map) = channel_map {
                    if let Some(slots) = map.get(&joint_u32) {
                        if let Some(ch_idx) = slots[SimAnimProperty::Translation.slot_index()] {
                            translation = clip.channels[ch_idx].sample_vec3(sample_t);
                        }
                        if let Some(ch_idx) = slots[SimAnimProperty::Rotation.slot_index()] {
                            rotation = clip.channels[ch_idx].sample_quat(sample_t);
                        }
                        if let Some(ch_idx) = slots[SimAnimProperty::Scale.slot_index()] {
                            scale = clip.channels[ch_idx].sample_vec3(sample_t);
                        }
                    }
                } else {
                    for ch in &clip.channels {
                        if ch.joint_index != joint_u32 {
                            continue;
                        }
                        match ch.property {
                            SimAnimProperty::Translation => {
                                translation = ch.sample_vec3(sample_t);
                            }
                            SimAnimProperty::Rotation => {
                                rotation = ch.sample_quat(sample_t);
                            }
                            SimAnimProperty::Scale => {
                                scale = ch.sample_vec3(sample_t);
                            }
                        }
                    }
                }
            }

            let local = Mat4::from_scale_rotation_translation(scale, rotation, translation);
            acc *= local;
        }

        if acc.is_finite() { Some(acc) } else { None }
    }
}
