//! Unified deterministic 2D (`rapier2d`) and 3D (`rapier3d`) physics subsystem, frozen-prefix
//! static collider sets, and exact-generation `.clone_from(...)` rollback snapshot pools.

pub mod backend_2d;
pub mod backend_3d;
pub mod snapshot_pool;
pub mod static_set;

pub use backend_2d::{
    PhysicsBackend2D, decompose_quat_2d, recompose_quat_2d, unit_complex_to_twist_quat,
};
pub use backend_3d::PhysicsBackend3D;
pub use snapshot_pool::{
    PhysicsSnapshotPool, PhysicsSnapshotPool2D, PhysicsSnapshotPool3D, PhysicsSnapshotSlot2D,
    PhysicsSnapshotSlot3D,
};
pub use static_set::{
    Rotation2D, StaticColliderEntry2D, StaticColliderEntry3D, StaticColliderSet2D,
    StaticColliderSet2DBuilder, StaticColliderSet3D, StaticColliderSet3DBuilder,
    StaticColliderSpec2D, StaticColliderSpec3D, StaticColliders, decode_entity_user_data,
    encode_entity_user_data,
};

use tethys_core::math::{Quat, canonicalize_zero_f32};
use tethys_core::{StateHash, StateHasher};
use tethys_ecs::{ComponentColumn, EntityId, World};

use crate::components::{Parent, SimClock, Transform3D, WorldProfile, WorldProfileConfig};
use crate::error::{SimError, SimResult};
use crate::hierarchy::HierarchyCache;
use crate::physics::backend_2d::quat_normalize_algebraic;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct ColliderSlotMeta {
    pub(crate) generation: u32,
    pub(crate) flags: u8,
    pub(crate) occupied: bool,
}

#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct MembershipCacheState {
    pub(crate) rb_len: u32,
    pub(crate) rb_fp: u64,
    pub(crate) col_len: u32,
    pub(crate) col_fp: u64,
    pub(crate) tf_len: u32,
    pub(crate) tf_fp: u64,
    pub(crate) valid: bool,
}

#[inline]
fn mix_u64(hash: u64, value: u64) -> u64 {
    let mut z = (hash ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub(crate) fn column_entities_fingerprint(col: &ComponentColumn) -> u64 {
    let mut hash = mix_u64(FNV_OFFSET_BASIS, u64::from(col.len()));
    for &entity in col.dense_entities().iter() {
        let word = (u64::from(entity.generation) << 32) | u64::from(entity.index);
        hash = mix_u64(hash, word);
    }
    hash
}

pub(crate) fn has_effective_transform_parent(world: &World, entity: EntityId) -> SimResult<bool> {
    let Some(parent_comp) = world.get::<Parent>(entity)? else {
        return Ok(false);
    };
    let parent_entity = parent_comp.entity;
    if !world.is_alive(parent_entity) {
        return Ok(false);
    }
    Ok(world.get::<Transform3D>(parent_entity)?.is_some())
}

/// Extracts world-space `(translation, unit_rotation)` from a column-major 4x4 transform matrix
/// using strictly algebraic IEEE-754 operations (`+`, `-`, `*`, `/`, `sqrt` via Shepperd's method).
pub(crate) fn extract_pose_from_global_matrix(cols: &[[f32; 4]; 4]) -> ([f32; 3], Quat) {
    let pos = [
        canonicalize_zero_f32(cols[3][0]),
        canonicalize_zero_f32(cols[3][1]),
        canonicalize_zero_f32(cols[3][2]),
    ];

    let c0 = [cols[0][0], cols[0][1], cols[0][2]];
    let c1 = [cols[1][0], cols[1][1], cols[1][2]];
    let c2 = [cols[2][0], cols[2][1], cols[2][2]];

    let len0 = (c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]).sqrt();
    let len1 = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]).sqrt();
    let len2 = (c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]).sqrt();

    if len0 <= 1e-6 || len1 <= 1e-6 || len2 <= 1e-6 {
        return (pos, Quat::IDENTITY);
    }

    let mut m00 = c0[0] / len0;
    let mut m10 = c0[1] / len0;
    let mut m20 = c0[2] / len0;

    let m01 = c1[0] / len1;
    let m11 = c1[1] / len1;
    let m21 = c1[2] / len1;

    let m02 = c2[0] / len2;
    let m12 = c2[1] / len2;
    let m22 = c2[2] / len2;

    // Handle reflection / negative scale on X so the rotation basis stays right-handed (det > 0).
    let cross_x = m11 * m22 - m21 * m12;
    let cross_y = m21 * m02 - m01 * m22;
    let cross_z = m01 * m12 - m11 * m02;
    let det = m00 * cross_x + m10 * cross_y + m20 * cross_z;
    if det < 0.0 {
        m00 = -m00;
        m10 = -m10;
        m20 = -m20;
    }

    let trace = m00 + m11 + m22;
    let raw_quat = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        Quat::from_xyzw((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        Quat::from_xyzw(0.25 * s, (m10 + m01) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        Quat::from_xyzw((m10 + m01) / s, 0.25 * s, (m21 + m12) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        Quat::from_xyzw((m02 + m20) / s, (m21 + m12) / s, 0.25 * s, (m10 - m01) / s)
    };

    (pos, quat_normalize_algebraic(raw_quat))
}

/// Profile-routed deterministic physics world (`rapier2d` for 2D/2.5D/HD-2D, `rapier3d` for 3D).
#[derive(Debug)]
pub enum PhysicsWorld {
    /// 2D physics backend (`WorldProfile::Pure2D`, `Side25D`, `Hd2D`).
    Physics2D(PhysicsBackend2D),
    /// 3D physics backend (`WorldProfile::Full3D`).
    Physics3D(PhysicsBackend3D),
}

impl PhysicsWorld {
    /// Initializes a [`PhysicsWorld`] and matching [`PhysicsSnapshotPool`] from `profile` and
    /// `static_colliders`.
    pub fn from_profile_with_pool(
        profile: WorldProfileConfig,
        static_colliders: StaticColliders,
        checkpoint_slots: usize,
    ) -> SimResult<(Self, PhysicsSnapshotPool)> {
        profile.validate()?;
        let world_profile = profile.world_profile()?;
        let plane = profile.plane()?;

        match world_profile {
            WorldProfile::Pure2D | WorldProfile::Side25D | WorldProfile::Hd2D => {
                let static_set = match static_colliders {
                    StaticColliders::None => StaticColliderSet2D::empty_arc(),
                    StaticColliders::Dim2(set) => set,
                    StaticColliders::Dim3(_) => {
                        return Err(SimError::InvalidPhysicsConfig {
                            reason: "3D StaticColliderSet3D cannot be used with a 2D WorldProfile",
                        });
                    }
                };
                let backend = PhysicsBackend2D::new(plane, profile.gravity, static_set);
                let pool = PhysicsSnapshotPool::new_2d(checkpoint_slots);
                Ok((Self::Physics2D(backend), pool))
            }
            WorldProfile::Full3D => {
                let static_set = match static_colliders {
                    StaticColliders::None => StaticColliderSet3D::empty_arc(),
                    StaticColliders::Dim3(set) => set,
                    StaticColliders::Dim2(_) => {
                        return Err(SimError::InvalidPhysicsConfig {
                            reason: "2D StaticColliderSet2D cannot be used with WorldProfile::Full3D",
                        });
                    }
                };
                let backend = PhysicsBackend3D::new(profile.gravity, static_set);
                let pool = PhysicsSnapshotPool::new_3d(checkpoint_slots);
                Ok((Self::Physics3D(backend), pool))
            }
        }
    }

    /// Initializes a [`PhysicsWorld`] from `profile` and `static_colliders`.
    pub fn from_profile(
        profile: WorldProfileConfig,
        static_colliders: StaticColliders,
    ) -> SimResult<Self> {
        let (physics, _) = Self::from_profile_with_pool(profile, static_colliders, 0)?;
        Ok(physics)
    }

    /// Returns `true` if backed by [`PhysicsBackend2D`].
    #[inline]
    pub const fn is_2d(&self) -> bool {
        matches!(self, Self::Physics2D(_))
    }

    /// Returns `true` if backed by [`PhysicsBackend3D`].
    #[inline]
    pub const fn is_3d(&self) -> bool {
        matches!(self, Self::Physics3D(_))
    }

    /// Returns a shared reference to the 2D physics backend, if active.
    #[inline]
    pub const fn backend_2d(&self) -> Option<&PhysicsBackend2D> {
        match self {
            Self::Physics2D(b) => Some(b),
            Self::Physics3D(_) => None,
        }
    }

    /// Returns a mutable reference to the 2D physics backend, if active.
    #[inline]
    pub fn backend_2d_mut(&mut self) -> Option<&mut PhysicsBackend2D> {
        match self {
            Self::Physics2D(b) => Some(b),
            Self::Physics3D(_) => None,
        }
    }

    /// Returns a shared reference to the 3D physics backend, if active.
    #[inline]
    pub const fn backend_3d(&self) -> Option<&PhysicsBackend3D> {
        match self {
            Self::Physics2D(_) => None,
            Self::Physics3D(b) => Some(b),
        }
    }

    /// Returns a mutable reference to the 3D physics backend, if active.
    #[inline]
    pub fn backend_3d_mut(&mut self) -> Option<&mut PhysicsBackend3D> {
        match self {
            Self::Physics2D(_) => None,
            Self::Physics3D(b) => Some(b),
        }
    }

    /// Returns the precomputed 32-byte BLAKE3 topology digest of the active static collider set.
    #[inline]
    pub fn static_topology_hash(&self) -> StateHash {
        match self {
            Self::Physics2D(b) => b.static_topology_hash(),
            Self::Physics3D(b) => b.static_topology_hash(),
        }
    }

    /// Attaches a 2D impulse joint between two tracked rigid-body entities (returns `None` if 3D
    /// or either entity is not yet tracked as a rigid body).
    pub fn add_impulse_joint_2d(
        &mut self,
        entity1: EntityId,
        entity2: EntityId,
        joint: impl Into<rapier2d::dynamics::GenericJoint>,
        wake_up: bool,
    ) -> Option<rapier2d::dynamics::ImpulseJointHandle> {
        self.backend_2d_mut()?
            .add_impulse_joint(entity1, entity2, joint, wake_up)
    }

    /// Attaches a 3D impulse joint between two tracked rigid-body entities (returns `None` if 2D
    /// or either entity is not yet tracked as a rigid body).
    pub fn add_impulse_joint_3d(
        &mut self,
        entity1: EntityId,
        entity2: EntityId,
        joint: impl Into<rapier3d::dynamics::GenericJoint>,
        wake_up: bool,
    ) -> Option<rapier3d::dynamics::ImpulseJointHandle> {
        self.backend_3d_mut()?
            .add_impulse_joint(entity1, entity2, joint, wake_up)
    }

    /// Executes Stages 1–6 of Phase 5 (`PhysicsStep`) against `world` and `hierarchy`.
    pub fn step(&mut self, world: &mut World, hierarchy: &mut HierarchyCache) -> SimResult<()> {
        let clock = *world.resource::<SimClock>()?;
        let dt = clock.dt_secs_f32()?;
        let profile = *world.resource::<WorldProfileConfig>()?;
        profile.validate()?;

        match self {
            Self::Physics2D(backend) => {
                if !profile.is_2d() || profile.plane()? != backend.plane() {
                    return Err(SimError::InvalidPhysicsConfig {
                        reason: "WorldProfileConfig dimensionality or plane mutated after initialization",
                    });
                }
                backend.step(world, hierarchy, dt, profile.gravity)
            }
            Self::Physics3D(backend) => {
                if profile.is_2d() {
                    return Err(SimError::InvalidPhysicsConfig {
                        reason: "WorldProfileConfig dimensionality mutated after initialization",
                    });
                }
                backend.step(world, hierarchy, dt, profile.gravity)
            }
        }
    }

    /// Folds canonical physics state into `hasher`.
    pub fn state_hash(&self, hasher: &mut StateHasher) {
        match self {
            Self::Physics2D(backend) => {
                hasher.update_u8(2);
                backend.state_hash(hasher);
            }
            Self::Physics3D(backend) => {
                hasher.update_u8(3);
                backend.state_hash(hasher);
            }
        }
    }

    /// Alias for [`Self::state_hash`] folding canonical physics state into `hasher`.
    #[inline]
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        self.state_hash(hasher);
    }
}
