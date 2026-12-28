//! Canonical plain-old-data (`bytemuck::Pod`) simulation components, resources, and events.
//!
//! Every floating-point write helper normalizes `-0.0` to `+0.0` via
//! [`tethys_core::math::canonicalize_zero_f32`] so raw ECS page bytes and state digests remain
//! bit-for-bit identical across architectures and mutation histories.

use serde::{Deserialize, Serialize};
use tethys_core::math::{
    Mat4, Quat, Vec2, Vec3, canonical_f32_bits, canonicalize_zero_f32, ensure_finite_f32,
    ensure_finite_vec3, ensure_unit_quat,
};
use tethys_core::{CoreError, FixedTick};
use tethys_ecs::{
    ByteSink, ComponentId, EcsError, EcsResult, EntityId, EventId, PodResource, ResourceId,
    SimComponent, SimEvent, SimResource, Snapshotable, World,
};

use crate::audio::AudioCmd;
use crate::error::{SimError, SimResult};
use crate::ui::{InputTrace, InputTraceOutcome, UiInputKind};

#[inline]
fn canonical_vec2(v: Vec2) -> [f32; 2] {
    [canonicalize_zero_f32(v.x), canonicalize_zero_f32(v.y)]
}

#[inline]
fn canonical_vec3(v: Vec3) -> [f32; 3] {
    [
        canonicalize_zero_f32(v.x),
        canonicalize_zero_f32(v.y),
        canonicalize_zero_f32(v.z),
    ]
}

#[inline]
fn canonical_quat(q: Quat) -> [f32; 4] {
    [
        canonicalize_zero_f32(q.x),
        canonicalize_zero_f32(q.y),
        canonicalize_zero_f32(q.z),
        canonicalize_zero_f32(q.w),
    ]
}

#[inline]
fn canonical_f32_array<const N: usize>(mut arr: [f32; N]) -> [f32; N] {
    for value in &mut arr {
        *value = canonicalize_zero_f32(*value);
    }
    arr
}

// -----------------------------------------------------------------------------
// Native SimComponents (0..=1023)
// -----------------------------------------------------------------------------

/// Unified 3D local transform (translation, unit quaternion rotation, non-uniform scale).
///
/// Used across all world profiles (`Pure2D`, `Side25D`, `Hd2D`, `Full3D`). In 2D physics
/// profiles, the off-plane visual coordinate is preserved verbatim for unified 3D rendering.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct Transform3D {
    /// Local translation `[x, y, z]` in meters.
    pub pos: [f32; 3],
    /// Local unit rotation quaternion `[x, y, z, w]`.
    pub rot: [f32; 4],
    /// Local scale `[sx, sy, sz]`.
    pub scale: [f32; 3],
}

const _: () = {
    assert!(core::mem::size_of::<Transform3D>() == 40);
    assert!(core::mem::align_of::<Transform3D>() == 4);
};

impl SimComponent for Transform3D {
    const COMPONENT_ID: ComponentId = ComponentId(0);
    const NAME: &'static str = "Transform3D";
}

impl Default for Transform3D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform3D {
    /// Identity local transform (`pos = 0`, `rot = identity`, `scale = 1`).
    pub const IDENTITY: Self = Self {
        pos: [0.0, 0.0, 0.0],
        rot: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0, 1.0, 1.0],
    };

    /// Constructs a transform with translation `pos`, identity rotation, and unit scale.
    pub fn from_translation(pos: Vec3) -> Self {
        Self {
            pos: canonical_vec3(pos),
            rot: Self::IDENTITY.rot,
            scale: Self::IDENTITY.scale,
        }
    }

    /// Constructs a transform from explicit translation, rotation, and scale, canonicalizing `-0.0`.
    pub fn from_pos_rot_scale(pos: Vec3, rot: Quat, scale: Vec3) -> Self {
        Self {
            pos: canonical_vec3(pos),
            rot: canonical_quat(rot),
            scale: canonical_vec3(scale),
        }
    }

    /// Returns the local translation as a [`Vec3`].
    pub fn position(&self) -> Vec3 {
        Vec3::from_array(self.pos)
    }

    /// Returns the local rotation as a [`Quat`].
    pub fn rotation(&self) -> Quat {
        Quat::from_array(self.rot)
    }

    /// Returns the local scale as a [`Vec3`].
    pub fn scale_vec(&self) -> Vec3 {
        Vec3::from_array(self.scale)
    }

    /// Sets local translation while canonicalizing `-0.0` to `+0.0`.
    pub fn set_position(&mut self, pos: Vec3) {
        self.pos = canonical_vec3(pos);
    }

    /// Sets local rotation quaternion while canonicalizing `-0.0` to `+0.0`.
    pub fn set_rotation(&mut self, rot: Quat) {
        self.rot = canonical_quat(rot);
    }

    /// Sets local scale while canonicalizing `-0.0` to `+0.0`.
    pub fn set_scale(&mut self, scale: Vec3) {
        self.scale = canonical_vec3(scale);
    }

    /// Normalizes all `-0.0` components of `self` to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        self.pos = canonical_f32_array(self.pos);
        self.rot = canonical_f32_array(self.rot);
        self.scale = canonical_f32_array(self.scale);
    }

    /// Builds the local column-major 4x4 transformation matrix (`T * R * S`).
    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale_vec(), self.rotation(), self.position())
    }

    /// Validates that `pos` and `scale` are finite and `rot` is a unit quaternion.
    pub fn validate(&self) -> SimResult<()> {
        let _ = ensure_finite_vec3(self.position(), "Transform3D::pos")?;
        let _ = ensure_unit_quat(self.rotation())?;
        let _ = ensure_finite_vec3(self.scale_vec(), "Transform3D::scale")?;
        Ok(())
    }
}

/// Propagated world-space 4x4 column-major transform matrix.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct GlobalTransform3D {
    /// Four matrix columns (`x_axis`, `y_axis`, `z_axis`, `w_axis`) in column-major order.
    pub cols: [[f32; 4]; 4],
}

const _: () = {
    assert!(core::mem::size_of::<GlobalTransform3D>() == 64);
    assert!(core::mem::align_of::<GlobalTransform3D>() == 4);
};

impl SimComponent for GlobalTransform3D {
    const COMPONENT_ID: ComponentId = ComponentId(1);
    const NAME: &'static str = "GlobalTransform3D";
}

impl Default for GlobalTransform3D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl GlobalTransform3D {
    /// Identity 4x4 world matrix.
    pub const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    /// Converts a [`Mat4`] into a canonical [`GlobalTransform3D`], normalizing all `-0.0` entries.
    pub fn from_mat4(mat: Mat4) -> Self {
        let raw = mat.to_cols_array_2d();
        Self {
            cols: [
                canonical_f32_array(raw[0]),
                canonical_f32_array(raw[1]),
                canonical_f32_array(raw[2]),
                canonical_f32_array(raw[3]),
            ],
        }
    }

    /// Converts `self` back into a column-major [`Mat4`].
    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_cols_array_2d(&self.cols)
    }

    /// Extracts the world-space translation vector from the matrix's 4th column.
    pub fn translation(&self) -> Vec3 {
        Vec3::new(self.cols[3][0], self.cols[3][1], self.cols[3][2])
    }

    /// Normalizes all `-0.0` matrix entries to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        for col in &mut self.cols {
            *col = canonical_f32_array(*col);
        }
    }
}

/// Transform hierarchy link pointing to an entity's parent.
#[repr(C)]
#[derive(
    Copy,
    Clone,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct Parent {
    /// Generational identifier of the parent entity.
    pub entity: EntityId,
}

const _: () = {
    assert!(core::mem::size_of::<Parent>() == 8);
    assert!(core::mem::align_of::<Parent>() == 4);
};

impl SimComponent for Parent {
    const COMPONENT_ID: ComponentId = ComponentId(2);
    const NAME: &'static str = "Parent";
}

impl Parent {
    /// Creates a [`Parent`] link pointing to `entity`.
    pub const fn new(entity: EntityId) -> Self {
        Self { entity }
    }
}

/// Discriminant describing how a [`RigidBody`] participates in physics integration.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RigidBodyType {
    /// Fully simulated body driven by forces, impulses, gravity, and contacts.
    Dynamic = 0,
    /// Immovable body with infinite mass.
    Fixed = 1,
    /// User-driven kinematic body stepped via target positions.
    KinematicPositionBased = 2,
    /// User-driven kinematic body stepped via target velocities.
    KinematicVelocityBased = 3,
}

impl RigidBodyType {
    /// Decodes a raw `u8` discriminant into a [`RigidBodyType`].
    pub const fn from_u8(raw: u8) -> SimResult<Self> {
        match raw {
            0 => Ok(Self::Dynamic),
            1 => Ok(Self::Fixed),
            2 => Ok(Self::KinematicPositionBased),
            3 => Ok(Self::KinematicVelocityBased),
            _ => Err(SimError::InvalidPhysicsConfig {
                reason: "unknown rigid body type discriminant",
            }),
        }
    }
}

/// Bitflag constants for [`RigidBody::flags`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RigidBodyFlags;

impl RigidBodyFlags {
    /// No flags set.
    pub const NONE: u8 = 0;
    /// Locks all rotational degrees of freedom on the rigid body.
    pub const LOCK_ROTATIONS: u8 = 1 << 0;
    /// Enables continuous collision detection (CCD) to prevent tunneling.
    pub const CCD_ENABLED: u8 = 1 << 1;
    /// Spawns the rigid body in the sleeping state until disturbed.
    pub const START_ASLEEP: u8 = 1 << 2;
}

/// Deterministic POD rigid-body configuration and runtime velocity state.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct RigidBody {
    /// Discriminant matching [`RigidBodyType`].
    pub body_type: u8,
    /// Bitmask of [`RigidBodyFlags`].
    pub flags: u8,
    /// Explicit zero padding for 4-byte alignment.
    pub _pad: [u8; 2],
    /// Linear velocity damping factor (`>= 0.0`).
    pub linear_damping: f32,
    /// Angular velocity damping factor (`>= 0.0`).
    pub angular_damping: f32,
    /// Multiplier applied to world gravity (`1.0` = full gravity).
    pub gravity_scale: f32,
    /// Linear velocity `[vx, vy, vz]` in meters/second.
    pub linear_velocity: [f32; 3],
    /// Angular velocity `[wx, wy, wz]` in radians/second.
    pub angular_velocity: [f32; 3],
}

const _: () = {
    assert!(core::mem::size_of::<RigidBody>() == 40);
    assert!(core::mem::align_of::<RigidBody>() == 4);
};

impl SimComponent for RigidBody {
    const COMPONENT_ID: ComponentId = ComponentId(3);
    const NAME: &'static str = "RigidBody";
}

impl Default for RigidBody {
    fn default() -> Self {
        Self::dynamic()
    }
}

impl RigidBody {
    const fn with_kind(kind: RigidBodyType) -> Self {
        Self {
            body_type: kind as u8,
            flags: RigidBodyFlags::NONE,
            _pad: [0, 0],
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
            linear_velocity: [0.0, 0.0, 0.0],
            angular_velocity: [0.0, 0.0, 0.0],
        }
    }

    /// Creates a default [`RigidBodyType::Dynamic`] body.
    pub const fn dynamic() -> Self {
        Self::with_kind(RigidBodyType::Dynamic)
    }

    /// Creates a default [`RigidBodyType::Fixed`] body.
    pub const fn fixed() -> Self {
        Self::with_kind(RigidBodyType::Fixed)
    }

    /// Creates a default [`RigidBodyType::KinematicPositionBased`] body.
    pub const fn kinematic_position() -> Self {
        Self::with_kind(RigidBodyType::KinematicPositionBased)
    }

    /// Creates a default [`RigidBodyType::KinematicVelocityBased`] body.
    pub const fn kinematic_velocity() -> Self {
        Self::with_kind(RigidBodyType::KinematicVelocityBased)
    }

    /// Decodes [`Self::body_type`] into a typed [`RigidBodyType`].
    pub const fn kind(&self) -> SimResult<RigidBodyType> {
        RigidBodyType::from_u8(self.body_type)
    }

    /// Returns a copy with `flags` replaced.
    pub const fn with_flags(mut self, flags: u8) -> Self {
        self.flags = flags;
        self
    }

    /// Returns a copy with linear damping set (canonicalizing `-0.0`).
    pub fn with_linear_damping(mut self, damping: f32) -> Self {
        self.linear_damping = canonicalize_zero_f32(damping);
        self
    }

    /// Returns a copy with angular damping set (canonicalizing `-0.0`).
    pub fn with_angular_damping(mut self, damping: f32) -> Self {
        self.angular_damping = canonicalize_zero_f32(damping);
        self
    }

    /// Returns a copy with gravity scale set (canonicalizing `-0.0`).
    pub fn with_gravity_scale(mut self, scale: f32) -> Self {
        self.gravity_scale = canonicalize_zero_f32(scale);
        self
    }

    /// Returns a copy with linear velocity set (canonicalizing `-0.0`).
    pub fn with_linear_velocity(mut self, velocity: Vec3) -> Self {
        self.set_linear_velocity(velocity);
        self
    }

    /// Returns a copy with angular velocity set (canonicalizing `-0.0`).
    pub fn with_angular_velocity(mut self, velocity: Vec3) -> Self {
        self.set_angular_velocity(velocity);
        self
    }

    /// Sets linear velocity while canonicalizing `-0.0` to `+0.0`.
    pub fn set_linear_velocity(&mut self, velocity: Vec3) {
        self.linear_velocity = canonical_vec3(velocity);
    }

    /// Sets angular velocity while canonicalizing `-0.0` to `+0.0`.
    pub fn set_angular_velocity(&mut self, velocity: Vec3) {
        self.angular_velocity = canonical_vec3(velocity);
    }

    /// Returns linear velocity as a [`Vec3`].
    pub fn linear_velocity_vec3(&self) -> Vec3 {
        Vec3::from_array(self.linear_velocity)
    }

    /// Returns angular velocity as a [`Vec3`].
    pub fn angular_velocity_vec3(&self) -> Vec3 {
        Vec3::from_array(self.angular_velocity)
    }

    /// Returns `true` if all bits in `flag` are set.
    pub const fn has_flag(&self, flag: u8) -> bool {
        (self.flags & flag) == flag
    }

    /// Normalizes all `-0.0` fields to `+0.0` and zeroes padding bytes.
    pub fn canonicalize(&mut self) {
        self._pad = [0, 0];
        self.linear_damping = canonicalize_zero_f32(self.linear_damping);
        self.angular_damping = canonicalize_zero_f32(self.angular_damping);
        self.gravity_scale = canonicalize_zero_f32(self.gravity_scale);
        self.linear_velocity = canonical_f32_array(self.linear_velocity);
        self.angular_velocity = canonical_f32_array(self.angular_velocity);
    }
}

/// Discriminant describing the primitive geometry stored in [`Collider`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ColliderShapeKind {
    /// Axis-aligned box with half-extents `[hx, hy, hz]`.
    Cuboid = 0,
    /// Sphere (3D) or circle (2D) with radius stored in `half_extents[0]`.
    Ball = 1,
    /// Capsule aligned along the local Y axis (`half_extents = [radius, half_height, radius]`).
    CapsuleY = 2,
    /// Capsule aligned along the local X axis (`half_extents = [half_height, radius, radius]`).
    CapsuleX = 3,
}

impl ColliderShapeKind {
    /// Decodes a raw `u8` discriminant into a [`ColliderShapeKind`].
    pub const fn from_u8(raw: u8) -> SimResult<Self> {
        match raw {
            0 => Ok(Self::Cuboid),
            1 => Ok(Self::Ball),
            2 => Ok(Self::CapsuleY),
            3 => Ok(Self::CapsuleX),
            _ => Err(SimError::InvalidPhysicsConfig {
                reason: "unknown collider shape kind discriminant",
            }),
        }
    }
}

/// Bitflag constants for [`Collider::flags`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ColliderFlags;

impl ColliderFlags {
    /// No flags set.
    pub const NONE: u8 = 0;
    /// Marks this collider as immutable scene geometry excluded from per-tick physics snapshots.
    pub const STATIC: u8 = 1 << 0;
    /// Marks this collider as a non-solid sensor generating overlap events without contact response.
    pub const SENSOR: u8 = 1 << 1;
    /// Marks this collider as a one-way platform passable from below.
    pub const ONE_WAY: u8 = 1 << 2;
}

/// Deterministic POD collider shape, material, and collision-filtering component.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct Collider {
    /// Discriminant matching [`ColliderShapeKind`].
    pub shape_kind: u8,
    /// Bitmask of [`ColliderFlags`].
    pub flags: u8,
    /// Explicit zero padding for 4-byte alignment.
    pub _pad: [u8; 2],
    /// Shape dimensions interpreted per [`ColliderShapeKind`]:
    /// - `Cuboid`: `[hx, hy, hz]`
    /// - `Ball`: `[radius, radius, radius]`
    /// - `CapsuleY`: `[radius, half_height, radius]`
    /// - `CapsuleX`: `[half_height, radius, radius]`
    pub half_extents: [f32; 3],
    /// Local position offset `[ox, oy, oz]` relative to the owning entity's transform.
    pub offset: [f32; 3],
    /// Coulomb friction coefficient.
    pub friction: f32,
    /// Bounciness / restitution coefficient (`0.0..=1.0`).
    pub restitution: f32,
    /// Mass density (`>= 0.0`).
    pub density: f32,
    /// Collision membership group bitmask.
    pub collision_groups: u32,
    /// Collision interaction filter bitmask.
    pub collision_mask: u32,
}

const _: () = {
    assert!(core::mem::size_of::<Collider>() == 48);
    assert!(core::mem::align_of::<Collider>() == 4);
};

impl SimComponent for Collider {
    const COMPONENT_ID: ComponentId = ComponentId(4);
    const NAME: &'static str = "Collider";
}

impl Default for Collider {
    fn default() -> Self {
        Self::cuboid(0.5, 0.5, 0.5)
    }
}

impl Collider {
    fn from_shape(shape_kind: ColliderShapeKind, half_extents: [f32; 3]) -> Self {
        Self {
            shape_kind: shape_kind as u8,
            flags: ColliderFlags::NONE,
            _pad: [0, 0],
            half_extents: canonical_f32_array(half_extents),
            offset: [0.0, 0.0, 0.0],
            friction: 0.5,
            restitution: 0.0,
            density: 1.0,
            collision_groups: u32::MAX,
            collision_mask: u32::MAX,
        }
    }

    /// Creates a 3D cuboid collider with half-extents `(hx, hy, hz)`.
    pub fn cuboid(hx: f32, hy: f32, hz: f32) -> Self {
        Self::from_shape(ColliderShapeKind::Cuboid, [hx, hy, hz])
    }

    /// Creates a 2D cuboid collider with half-extents `(hx, hy)` and `hz = 0.0`.
    pub fn cuboid_2d(hx: f32, hy: f32) -> Self {
        Self::from_shape(ColliderShapeKind::Cuboid, [hx, hy, 0.0])
    }

    /// Creates a sphere/circle collider with `radius`.
    pub fn ball(radius: f32) -> Self {
        Self::from_shape(ColliderShapeKind::Ball, [radius, radius, radius])
    }

    /// Creates a Y-aligned capsule collider with segment `half_height` and `radius`.
    pub fn capsule_y(half_height: f32, radius: f32) -> Self {
        Self::from_shape(ColliderShapeKind::CapsuleY, [radius, half_height, radius])
    }

    /// Creates an X-aligned capsule collider with segment `half_height` and `radius`.
    pub fn capsule_x(half_height: f32, radius: f32) -> Self {
        Self::from_shape(ColliderShapeKind::CapsuleX, [half_height, radius, radius])
    }

    /// Decodes [`Self::shape_kind`] into a typed [`ColliderShapeKind`].
    pub const fn kind(&self) -> SimResult<ColliderShapeKind> {
        ColliderShapeKind::from_u8(self.shape_kind)
    }

    /// Returns the ball radius (`half_extents[0]`).
    pub const fn ball_radius(&self) -> f32 {
        self.half_extents[0]
    }

    /// Returns the capsule segment half-height for `CapsuleY` (`half_extents[1]`) or
    /// `CapsuleX` (`half_extents[0]`).
    pub const fn capsule_half_height(&self) -> f32 {
        if self.shape_kind == ColliderShapeKind::CapsuleX as u8 {
            self.half_extents[0]
        } else {
            self.half_extents[1]
        }
    }

    /// Returns the capsule radius for `CapsuleY` (`half_extents[0]`) or
    /// `CapsuleX` (`half_extents[1]`).
    pub const fn capsule_radius(&self) -> f32 {
        if self.shape_kind == ColliderShapeKind::CapsuleX as u8 {
            self.half_extents[1]
        } else {
            self.half_extents[0]
        }
    }

    /// Sets or clears [`ColliderFlags::STATIC`].
    pub const fn with_static(mut self, is_static: bool) -> Self {
        if is_static {
            self.flags |= ColliderFlags::STATIC;
        } else {
            self.flags &= !ColliderFlags::STATIC;
        }
        self
    }

    /// Sets or clears [`ColliderFlags::SENSOR`].
    pub const fn with_sensor(mut self, is_sensor: bool) -> Self {
        if is_sensor {
            self.flags |= ColliderFlags::SENSOR;
        } else {
            self.flags &= !ColliderFlags::SENSOR;
        }
        self
    }

    /// Sets or clears [`ColliderFlags::ONE_WAY`].
    pub const fn with_one_way(mut self, is_one_way: bool) -> Self {
        if is_one_way {
            self.flags |= ColliderFlags::ONE_WAY;
        } else {
            self.flags &= !ColliderFlags::ONE_WAY;
        }
        self
    }

    /// Returns a copy with friction updated (canonicalizing `-0.0`).
    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = canonicalize_zero_f32(friction);
        self
    }

    /// Returns a copy with restitution updated (canonicalizing `-0.0`).
    pub fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = canonicalize_zero_f32(restitution);
        self
    }

    /// Returns a copy with density updated (canonicalizing `-0.0`).
    pub fn with_density(mut self, density: f32) -> Self {
        self.density = canonicalize_zero_f32(density);
        self
    }

    /// Returns a copy with local offset updated (canonicalizing `-0.0`).
    pub fn with_offset(mut self, offset: Vec3) -> Self {
        self.offset = canonical_vec3(offset);
        self
    }

    /// Returns a copy with collision membership groups and interaction mask updated.
    pub const fn with_groups(mut self, groups: u32, mask: u32) -> Self {
        self.collision_groups = groups;
        self.collision_mask = mask;
        self
    }

    /// Returns `true` if [`ColliderFlags::STATIC`] is set.
    pub const fn is_static(&self) -> bool {
        (self.flags & ColliderFlags::STATIC) != 0
    }

    /// Returns `true` if [`ColliderFlags::SENSOR`] is set.
    pub const fn is_sensor(&self) -> bool {
        (self.flags & ColliderFlags::SENSOR) != 0
    }

    /// Returns `true` if [`ColliderFlags::ONE_WAY`] is set.
    pub const fn is_one_way(&self) -> bool {
        (self.flags & ColliderFlags::ONE_WAY) != 0
    }

    /// Normalizes all `-0.0` fields to `+0.0` and zeroes padding bytes.
    pub fn canonicalize(&mut self) {
        self._pad = [0, 0];
        self.half_extents = canonical_f32_array(self.half_extents);
        self.offset = canonical_f32_array(self.offset);
        self.friction = canonicalize_zero_f32(self.friction);
        self.restitution = canonicalize_zero_f32(self.restitution);
        self.density = canonicalize_zero_f32(self.density);
    }
}

/// Bitflag constants for [`CharacterController2D::flags`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CharacterController2DFlags;

impl CharacterController2DFlags {
    /// No flags set.
    pub const NONE: u32 = 0;
    /// Character is currently supported by ground geometry.
    pub const GROUNDED: u32 = 1 << 0;
    /// Character is standing on a sloped surface.
    pub const ON_SLOPE: u32 = 1 << 1;
    /// Character is sliding down a slope steeper than `min_slope_slide_cos`.
    pub const SLIDING_DOWN_SLOPE: u32 = 1 << 2;
    /// Character struck a ceiling during the latest move step.
    pub const HIT_CEILING: u32 = 1 << 3;
    /// Character requests dropping through one-way platforms this tick.
    pub const DROP_THROUGH_ONE_WAY: u32 = 1 << 4;
    /// Caller requested a jump on this tick (feeding jump-buffer and coyote logic).
    pub const JUMP_REQUESTED: u32 = 1 << 5;
    /// Controller consumed a buffered/coyote jump during the latest step.
    pub const JUMP_CONSUMED: u32 = 1 << 6;
    /// Enables snapping downward onto slopes/ground within `snap_to_ground_dist`.
    pub const SNAP_TO_GROUND: u32 = 1 << 7;
    /// Enables automatic stair/ledge stepping using `autostep_*` thresholds.
    pub const AUTOSTEP_ENABLED: u32 = 1 << 8;
}

/// Precomputed cosine of 45 degrees (`cos(45°) = 1 / sqrt(2)`) for default slope climb limit.
pub const DEFAULT_MAX_SLOPE_CLIMB_COS: f32 = core::f32::consts::FRAC_1_SQRT_2;

/// Precomputed cosine of 50 degrees (`cos(50°)`) for default slope slide limit.
pub const DEFAULT_MIN_SLOPE_SLIDE_COS: f32 = 0.642_787_64;

/// Deterministic 2D kinematic character controller POD component.
///
/// Uses precomputed cosine dot-product thresholds (`max_slope_climb_cos`, `min_slope_slide_cos`)
/// so runtime physics stepping performs zero transcendental trigonometry (`acos`/`sin`/`cos`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CharacterController2D {
    /// Requested displacement `[dx, dy]` for the current tick.
    pub desired_translation: [f32; 2],
    /// Effective or tracked velocity `[vx, vy]` in meters/second.
    pub velocity: [f32; 2],
    /// Precomputed cosine dot-product threshold for the steepest climbable slope.
    pub max_slope_climb_cos: f32,
    /// Precomputed cosine dot-product threshold below which the character slides down a slope.
    pub min_slope_slide_cos: f32,
    /// Maximum downward probe distance for ground snapping.
    pub snap_to_ground_dist: f32,
    /// Maximum obstacle height eligible for autostepping.
    pub autostep_max_height: f32,
    /// Minimum horizontal clearance width required above an autostepped ledge.
    pub autostep_min_width: f32,
    /// Skin separation margin maintained against solid geometry.
    pub contact_skin: f32,
    /// Surface normal `[nx, ny]` of the latest supporting ground contact.
    pub ground_normal: [f32; 2],
    /// Maximum number of ticks after leaving ground during which coyote jump stays valid.
    pub coyote_max_ticks: u16,
    /// Remaining coyote-time ticks.
    pub coyote_remaining_ticks: u16,
    /// Maximum number of ticks a jump input remains buffered before landing.
    pub jump_buffer_max_ticks: u16,
    /// Remaining buffered-jump ticks.
    pub jump_buffer_remaining_ticks: u16,
    /// Bitmask of [`CharacterController2DFlags`].
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<CharacterController2D>() == 60);
    assert!(core::mem::align_of::<CharacterController2D>() == 4);
};

impl SimComponent for CharacterController2D {
    const COMPONENT_ID: ComponentId = ComponentId(5);
    const NAME: &'static str = "CharacterController2D";
}

impl Default for CharacterController2D {
    fn default() -> Self {
        Self::from_slope_cosines(DEFAULT_MAX_SLOPE_CLIMB_COS, DEFAULT_MIN_SLOPE_SLIDE_COS)
    }
}

impl CharacterController2D {
    /// Creates a 2D character controller using explicit precomputed slope cosine thresholds.
    pub fn from_slope_cosines(max_slope_climb_cos: f32, min_slope_slide_cos: f32) -> Self {
        Self {
            desired_translation: [0.0, 0.0],
            velocity: [0.0, 0.0],
            max_slope_climb_cos: canonicalize_zero_f32(max_slope_climb_cos),
            min_slope_slide_cos: canonicalize_zero_f32(min_slope_slide_cos),
            snap_to_ground_dist: 0.2,
            autostep_max_height: 0.3,
            autostep_min_width: 0.2,
            contact_skin: 0.01,
            ground_normal: [0.0, 1.0],
            coyote_max_ticks: 6,
            coyote_remaining_ticks: 0,
            jump_buffer_max_ticks: 6,
            jump_buffer_remaining_ticks: 0,
            flags: CharacterController2DFlags::SNAP_TO_GROUND
                | CharacterController2DFlags::AUTOSTEP_ENABLED,
        }
    }

    /// Sets `desired_translation` while canonicalizing `-0.0` to `+0.0`.
    pub fn set_desired_translation(&mut self, delta: Vec2) {
        self.desired_translation = canonical_vec2(delta);
    }

    /// Sets `velocity` while canonicalizing `-0.0` to `+0.0`.
    pub fn set_velocity(&mut self, velocity: Vec2) {
        self.velocity = canonical_vec2(velocity);
    }

    /// Sets `ground_normal` while canonicalizing `-0.0` to `+0.0`.
    pub fn set_ground_normal(&mut self, normal: Vec2) {
        self.ground_normal = canonical_vec2(normal);
    }

    /// Marks [`CharacterController2DFlags::JUMP_REQUESTED`] for the current tick.
    pub fn request_jump(&mut self) {
        self.flags |= CharacterController2DFlags::JUMP_REQUESTED;
    }

    /// Sets or clears [`CharacterController2DFlags::DROP_THROUGH_ONE_WAY`].
    pub fn set_drop_through_one_way(&mut self, drop: bool) {
        if drop {
            self.flags |= CharacterController2DFlags::DROP_THROUGH_ONE_WAY;
        } else {
            self.flags &= !CharacterController2DFlags::DROP_THROUGH_ONE_WAY;
        }
    }

    /// Returns `true` if [`CharacterController2DFlags::GROUNDED`] is set.
    pub const fn is_grounded(&self) -> bool {
        (self.flags & CharacterController2DFlags::GROUNDED) != 0
    }

    /// Returns `true` if [`CharacterController2DFlags::ON_SLOPE`] is set.
    pub const fn is_on_slope(&self) -> bool {
        (self.flags & CharacterController2DFlags::ON_SLOPE) != 0
    }

    /// Returns `true` if [`CharacterController2DFlags::SLIDING_DOWN_SLOPE`] is set.
    pub const fn is_sliding_down_slope(&self) -> bool {
        (self.flags & CharacterController2DFlags::SLIDING_DOWN_SLOPE) != 0
    }

    /// Returns `true` if [`CharacterController2DFlags::HIT_CEILING`] is set.
    pub const fn hit_ceiling(&self) -> bool {
        (self.flags & CharacterController2DFlags::HIT_CEILING) != 0
    }

    /// Returns `true` if [`CharacterController2DFlags::JUMP_CONSUMED`] is set.
    pub const fn jump_consumed(&self) -> bool {
        (self.flags & CharacterController2DFlags::JUMP_CONSUMED) != 0
    }

    /// Normalizes all `-0.0` fields to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        self.desired_translation = canonical_f32_array(self.desired_translation);
        self.velocity = canonical_f32_array(self.velocity);
        self.max_slope_climb_cos = canonicalize_zero_f32(self.max_slope_climb_cos);
        self.min_slope_slide_cos = canonicalize_zero_f32(self.min_slope_slide_cos);
        self.snap_to_ground_dist = canonicalize_zero_f32(self.snap_to_ground_dist);
        self.autostep_max_height = canonicalize_zero_f32(self.autostep_max_height);
        self.autostep_min_width = canonicalize_zero_f32(self.autostep_min_width);
        self.contact_skin = canonicalize_zero_f32(self.contact_skin);
        self.ground_normal = canonical_f32_array(self.ground_normal);
    }
}

/// Bitflag constants for [`CharacterController3D::flags`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CharacterController3DFlags;

impl CharacterController3DFlags {
    /// No flags set.
    pub const NONE: u32 = 0;
    /// Character is currently supported by ground geometry.
    pub const GROUNDED: u32 = 1 << 0;
    /// Character is standing on a sloped surface.
    pub const ON_SLOPE: u32 = 1 << 1;
    /// Character is sliding down a slope steeper than `min_slope_slide_cos`.
    pub const SLIDING_DOWN_SLOPE: u32 = 1 << 2;
    /// Character struck a ceiling during the latest move step.
    pub const HIT_CEILING: u32 = 1 << 3;
    /// Enables automatic stair/step climbing using `step_height` and `step_min_width`.
    pub const STEP_ENABLED: u32 = 1 << 4;
    /// Enables snapping downward onto slopes/ground within `snap_to_ground_dist`.
    pub const SNAP_TO_GROUND: u32 = 1 << 5;
}

/// Deterministic 3D kinematic character controller POD component.
///
/// Uses precomputed cosine dot-product thresholds (`max_slope_climb_cos`, `min_slope_slide_cos`)
/// to avoid runtime transcendental functions.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CharacterController3D {
    /// Requested 3D displacement `[dx, dy, dz]` for the current tick.
    pub desired_translation: [f32; 3],
    /// Effective or tracked 3D velocity `[vx, vy, vz]` in meters/second.
    pub velocity: [f32; 3],
    /// Precomputed cosine dot-product threshold for the steepest climbable slope.
    pub max_slope_climb_cos: f32,
    /// Precomputed cosine dot-product threshold below which the character slides down a slope.
    pub min_slope_slide_cos: f32,
    /// Maximum obstacle height eligible for step climbing.
    pub step_height: f32,
    /// Minimum horizontal clearance width required above a climbed step.
    pub step_min_width: f32,
    /// Maximum downward probe distance for ground snapping.
    pub snap_to_ground_dist: f32,
    /// Skin separation margin maintained against solid geometry.
    pub contact_skin: f32,
    /// Surface normal `[nx, ny, nz]` of the latest supporting ground contact.
    pub ground_normal: [f32; 3],
    /// Bitmask of [`CharacterController3DFlags`].
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<CharacterController3D>() == 64);
    assert!(core::mem::align_of::<CharacterController3D>() == 4);
};

impl SimComponent for CharacterController3D {
    const COMPONENT_ID: ComponentId = ComponentId(6);
    const NAME: &'static str = "CharacterController3D";
}

impl Default for CharacterController3D {
    fn default() -> Self {
        Self::from_slope_cosines(DEFAULT_MAX_SLOPE_CLIMB_COS, DEFAULT_MIN_SLOPE_SLIDE_COS)
    }
}

impl CharacterController3D {
    /// Creates a 3D character controller using explicit precomputed slope cosine thresholds.
    pub fn from_slope_cosines(max_slope_climb_cos: f32, min_slope_slide_cos: f32) -> Self {
        Self {
            desired_translation: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            max_slope_climb_cos: canonicalize_zero_f32(max_slope_climb_cos),
            min_slope_slide_cos: canonicalize_zero_f32(min_slope_slide_cos),
            step_height: 0.35,
            step_min_width: 0.25,
            snap_to_ground_dist: 0.25,
            contact_skin: 0.01,
            ground_normal: [0.0, 1.0, 0.0],
            flags: CharacterController3DFlags::STEP_ENABLED
                | CharacterController3DFlags::SNAP_TO_GROUND,
        }
    }

    /// Sets `desired_translation` while canonicalizing `-0.0` to `+0.0`.
    pub fn set_desired_translation(&mut self, delta: Vec3) {
        self.desired_translation = canonical_vec3(delta);
    }

    /// Sets `velocity` while canonicalizing `-0.0` to `+0.0`.
    pub fn set_velocity(&mut self, velocity: Vec3) {
        self.velocity = canonical_vec3(velocity);
    }

    /// Sets `ground_normal` while canonicalizing `-0.0` to `+0.0`.
    pub fn set_ground_normal(&mut self, normal: Vec3) {
        self.ground_normal = canonical_vec3(normal);
    }

    /// Returns `true` if [`CharacterController3DFlags::GROUNDED`] is set.
    pub const fn is_grounded(&self) -> bool {
        (self.flags & CharacterController3DFlags::GROUNDED) != 0
    }

    /// Returns `true` if [`CharacterController3DFlags::ON_SLOPE`] is set.
    pub const fn is_on_slope(&self) -> bool {
        (self.flags & CharacterController3DFlags::ON_SLOPE) != 0
    }

    /// Returns `true` if [`CharacterController3DFlags::SLIDING_DOWN_SLOPE`] is set.
    pub const fn is_sliding_down_slope(&self) -> bool {
        (self.flags & CharacterController3DFlags::SLIDING_DOWN_SLOPE) != 0
    }

    /// Returns `true` if [`CharacterController3DFlags::HIT_CEILING`] is set.
    pub const fn hit_ceiling(&self) -> bool {
        (self.flags & CharacterController3DFlags::HIT_CEILING) != 0
    }

    /// Returns `true` if [`CharacterController3DFlags::STEP_ENABLED`] is set.
    pub const fn step_enabled(&self) -> bool {
        (self.flags & CharacterController3DFlags::STEP_ENABLED) != 0
    }

    /// Returns `true` if [`CharacterController3DFlags::SNAP_TO_GROUND`] is set.
    pub const fn snap_to_ground(&self) -> bool {
        (self.flags & CharacterController3DFlags::SNAP_TO_GROUND) != 0
    }

    /// Normalizes all `-0.0` fields to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        self.desired_translation = canonical_f32_array(self.desired_translation);
        self.velocity = canonical_f32_array(self.velocity);
        self.max_slope_climb_cos = canonicalize_zero_f32(self.max_slope_climb_cos);
        self.min_slope_slide_cos = canonicalize_zero_f32(self.min_slope_slide_cos);
        self.step_height = canonicalize_zero_f32(self.step_height);
        self.step_min_width = canonicalize_zero_f32(self.step_min_width);
        self.snap_to_ground_dist = canonicalize_zero_f32(self.snap_to_ground_dist);
        self.contact_skin = canonicalize_zero_f32(self.contact_skin);
        self.ground_normal = canonical_f32_array(self.ground_normal);
    }
}

/// Deterministically hashes a flipbook clip tag name into a 32-bit BLAKE3-LE identifier.
///
/// Trims surrounding whitespace; empty strings return `0` (meaning "use scene `anim_clip` or
/// first tag"), and non-empty strings map a zero prefix to `1` so valid clip IDs are always in
/// `1..=u32::MAX`.
pub fn flipbook_clip_id(tag_name: &str) -> u32 {
    let trimmed = tag_name.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let digest = blake3::hash(trimmed.as_bytes());
    let bytes = digest.as_bytes();
    let raw = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if raw == 0 { 1 } else { raw }
}

/// Deterministic 16-byte POD flipbook animation playback state component.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FlipbookState {
    /// Simulation tick at which the active clip started playing (offset `0`).
    pub start_tick: u64,
    /// Deterministic 32-bit BLAKE3-LE clip tag hash from [`flipbook_clip_id`] (`0` means use
    /// scene `anim_clip` or first tag; offset `8`).
    pub clip_hash: u32,
    /// Reserved playback bitflags (default `0`; offset `12`).
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<FlipbookState>() == 16);
    assert!(core::mem::align_of::<FlipbookState>() == 8);
};

impl SimComponent for FlipbookState {
    const COMPONENT_ID: ComponentId = ComponentId(7);
    const NAME: &'static str = "FlipbookState";
}

/// Bitflag marking a [`Camera3D`] component as the active gameplay camera.
pub const CAMERA3D_FLAG_ACTIVE: u32 = 1 << 0;

/// Deterministic 40-byte POD 3D perspective camera component.
///
/// Paired with an entity's [`Transform3D`] / [`GlobalTransform3D`] world position to define a
/// deterministic Simulation-Plane look-at perspective camera.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Camera3D {
    /// World-space look-at target `[x, y, z]` in meters (default `[0.0, 0.0, 0.0]`).
    pub target: [f32; 3],
    /// World-space up vector `[x, y, z]` (default `[0.0, 1.0, 0.0]`).
    pub up: [f32; 3],
    /// Vertical field of view in degrees (default `50.0`, strictly inside `(0.0, 180.0)`).
    pub fov_deg: f32,
    /// Near clip plane distance in meters (default `0.1`, strictly `> 0.0`).
    pub near: f32,
    /// Far clip plane distance in meters (default `200.0`, strictly `> near`).
    pub far: f32,
    /// Activation bitflags (`CAMERA3D_FLAG_ACTIVE = 1 << 0`, default active).
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<Camera3D>() == 40);
    assert!(core::mem::align_of::<Camera3D>() == 4);
};

impl SimComponent for Camera3D {
    const COMPONENT_ID: ComponentId = ComponentId(8);
    const NAME: &'static str = "Camera3D";
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: 50.0,
            near: 0.1,
            far: 200.0,
            flags: CAMERA3D_FLAG_ACTIVE,
        }
    }
}

impl Camera3D {
    /// Normalizes all `-0.0` floating-point fields of `self` to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        self.target = canonical_f32_array(self.target);
        self.up = canonical_f32_array(self.up);
        self.fov_deg = canonicalize_zero_f32(self.fov_deg);
        self.near = canonicalize_zero_f32(self.near);
        self.far = canonicalize_zero_f32(self.far);
    }

    /// Returns `true` if [`CAMERA3D_FLAG_ACTIVE`] is set on [`Self::flags`].
    pub const fn is_active(&self) -> bool {
        (self.flags & CAMERA3D_FLAG_ACTIVE) != 0
    }

    /// Validates that all floating-point parameters are finite, `up` is non-zero,
    /// `0.0 < fov_deg < 180.0`, `near > 0.0`, and `far > near`.
    pub fn validate(&self) -> SimResult<()> {
        let _ = ensure_finite_vec3(Vec3::from_array(self.target), "Camera3D::target")?;
        let up = ensure_finite_vec3(Vec3::from_array(self.up), "Camera3D::up")?;
        let up_len_sq = up.length_squared();
        if !up_len_sq.is_finite() || up_len_sq == 0.0 {
            return Err(CoreError::InvalidRange {
                label: "Camera3D::up",
            }
            .into());
        }
        let fov_deg = ensure_finite_f32(self.fov_deg, "Camera3D::fov_deg")?;
        if fov_deg <= 0.0 || fov_deg >= 180.0 {
            return Err(CoreError::InvalidRange {
                label: "Camera3D::fov_deg",
            }
            .into());
        }
        let near = ensure_finite_f32(self.near, "Camera3D::near")?;
        if near <= 0.0 {
            return Err(CoreError::InvalidRange {
                label: "Camera3D::near",
            }
            .into());
        }
        let far = ensure_finite_f32(self.far, "Camera3D::far")?;
        if far <= near {
            return Err(CoreError::InvalidRange {
                label: "Camera3D::far",
            }
            .into());
        }
        Ok(())
    }
}

/// Bitflag enabling looping playback on [`SkeletalAnimState::flags`].
///
/// When set, playback wraps elapsed clip time modulo clip duration; when cleared, one-shot clips
/// clamp at clip duration.
pub const SKELETAL_ANIM_FLAG_LOOP: u32 = 1 << 0;

/// Deterministically hashes a 3D skeletal animation clip name into a 32-bit BLAKE3-LE identifier.
///
/// Delegates directly to [`flipbook_clip_id`]: trims surrounding whitespace, maps empty strings
/// to `0` (fallback to scene `assets.anim_clip` / first clip), and maps any non-empty string to a
/// deterministic non-zero `u32` in `1..=u32::MAX`.
pub fn anim_clip_id(clip_name: &str) -> u32 {
    flipbook_clip_id(clip_name)
}

/// Deterministically hashes an animation marker event name into a 32-bit BLAKE3-LE identifier.
///
/// Matches [`anim_clip_id`]: trims surrounding whitespace, maps empty strings to `0`, and maps
/// any non-empty string to a deterministic non-zero `u32` in `1..=u32::MAX`.
pub fn anim_event_id(name: &str) -> u32 {
    flipbook_clip_id(name)
}

/// Deterministically hashes a simulation socket joint name into a 32-bit BLAKE3-LE identifier.
///
/// Matches [`anim_clip_id`]: trims surrounding whitespace, maps empty strings to `0`, and maps
/// any non-empty string to a deterministic non-zero `u32` in `1..=u32::MAX`.
pub fn anim_socket_id(name: &str) -> u32 {
    flipbook_clip_id(name)
}

/// Deterministic 16-byte POD 3D skeletal animation playback state component.
///
/// # Pause Freeze Determinism Contract
///
/// Because [`SkeletalAnimState`] stores `start_tick: u64` while world `tick` continues advancing
/// during a modal UI pause, keeping a skeletal animation bit-frozen across paused ticks requires
/// advancing `start_tick` by `+1` on every paused tick so `current_tick.saturating_sub(start_tick)`
/// remains constant.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkeletalAnimState {
    /// Simulation tick when the active clip started (default `0`; offset `0`).
    pub start_tick: u64,
    /// Deterministic [`anim_clip_id`] hash (`0` means fallback to scene `assets.anim_clip` /
    /// first clip; default `0`; offset `8`).
    pub clip_hash: u32,
    /// Playback bitflags (`SKELETAL_ANIM_FLAG_LOOP` = wrap time modulo clip duration; cleared =
    /// clamp at clip duration for one-shot clips; default `0`; offset `12`).
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SkeletalAnimState>() == 16);
    assert!(core::mem::align_of::<SkeletalAnimState>() == 8);
};

impl SimComponent for SkeletalAnimState {
    const COMPONENT_ID: ComponentId = ComponentId(9);
    const NAME: &'static str = "SkeletalAnimState";
}

impl SkeletalAnimState {
    /// Returns `true` if [`SKELETAL_ANIM_FLAG_LOOP`] is set on [`Self::flags`].
    pub const fn is_looping(&self) -> bool {
        (self.flags & SKELETAL_ANIM_FLAG_LOOP) != 0
    }
}

/// Bitflag marking a [`PointLight`] component as active and emitting illumination.
pub const POINT_LIGHT_FLAG_ACTIVE: u32 = 1 << 0;

/// Deterministic 24-byte POD 3D omnidirectional point-light component.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PointLight {
    /// Linear RGB light color `[r, g, b]` (default `[1.0, 1.0, 1.0]`, each channel `>= 0.0`).
    pub color: [f32; 3],
    /// Luminous intensity (default `10.0`, must be `>= 0.0`).
    pub intensity: f32,
    /// Attenuation radius in meters (default `12.0`, must be `> 0.0`).
    pub range: f32,
    /// Activation bitflags (`POINT_LIGHT_FLAG_ACTIVE = 1 << 0`, default active).
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<PointLight>() == 24);
    assert!(core::mem::align_of::<PointLight>() == 4);
};

impl SimComponent for PointLight {
    const COMPONENT_ID: ComponentId = ComponentId(10);
    const NAME: &'static str = "PointLight";
}

impl Default for PointLight {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0],
            intensity: 10.0,
            range: 12.0,
            flags: POINT_LIGHT_FLAG_ACTIVE,
        }
    }
}

impl PointLight {
    /// Normalizes all `-0.0` floating-point fields of `self` to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        self.color = canonical_f32_array(self.color);
        self.intensity = canonicalize_zero_f32(self.intensity);
        self.range = canonicalize_zero_f32(self.range);
    }

    /// Returns `true` if [`POINT_LIGHT_FLAG_ACTIVE`] is set on [`Self::flags`].
    pub const fn is_active(&self) -> bool {
        (self.flags & POINT_LIGHT_FLAG_ACTIVE) != 0
    }

    /// Validates that all floating-point parameters are finite, `color` channels are `>= 0.0`,
    /// `intensity >= 0.0`, and `range > 0.0`.
    pub fn validate(&self) -> SimResult<()> {
        let _ = ensure_finite_vec3(Vec3::from_array(self.color), "PointLight::color")?;
        if self.color[0] < 0.0 || self.color[1] < 0.0 || self.color[2] < 0.0 {
            return Err(CoreError::InvalidRange {
                label: "PointLight::color",
            }
            .into());
        }
        let intensity = ensure_finite_f32(self.intensity, "PointLight::intensity")?;
        if intensity < 0.0 {
            return Err(CoreError::InvalidRange {
                label: "PointLight::intensity",
            }
            .into());
        }
        let range = ensure_finite_f32(self.range, "PointLight::range")?;
        if range <= 0.0 {
            return Err(CoreError::InvalidRange {
                label: "PointLight::range",
            }
            .into());
        }
        Ok(())
    }
}

/// Bitflag indicating [`AnimPlayer`] is actively advancing during `SimPhase::AnimationTick`.
pub const ANIM_PLAYER_FLAG_PLAYING: u32 = 1 << 0;

/// Bitflag indicating [`AnimPlayer`] wraps modulo clip duration instead of stopping at the end.
pub const ANIM_PLAYER_FLAG_LOOP: u32 = 1 << 1;

/// Bitflag set on [`AnimPlayer`] once a non-looping clip reaches its terminal tick.
pub const ANIM_PLAYER_FLAG_FINISHED: u32 = 1 << 2;

/// Maximum number of full looping clip wraps permitted within a single simulation tick.
pub const MAX_LOOPS_PER_TICK: u32 = 4;

/// Deterministic 20-byte POD fixed-point animation playback component (`ComponentId(11)`).
///
/// Advances in Q16 fixed-point ticks (`1/65536` tick resolution) during `SimPhase::AnimationTick`,
/// emitting sorted [`AnimEvent`] markers across crossed tick boundaries and driving deterministic
/// `sim_socket: true` bone pose evaluation for [`SocketAttach`] entities.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AnimPlayer {
    /// Deterministic clip handle (`anim_clip_id(name)`, `0` = no clip).
    pub clip_handle: u32,
    /// Whole animation tick position within the active clip.
    pub time_ticks: u32,
    /// Playback speed multiplier (`1.0` = 1 animation tick per simulation tick).
    pub speed: f32,
    /// Fixed-point fractional tick accumulator in `0..65536` (`1/65536` tick units).
    pub sub_tick_q16: u32,
    /// Bitmask of `ANIM_PLAYER_FLAG_*` flags.
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<AnimPlayer>() == 20);
    assert!(core::mem::align_of::<AnimPlayer>() == 4);
};

impl SimComponent for AnimPlayer {
    const COMPONENT_ID: ComponentId = ComponentId(11);
    const NAME: &'static str = "AnimPlayer";
}

impl Default for AnimPlayer {
    fn default() -> Self {
        Self {
            clip_handle: 0,
            time_ticks: 0,
            speed: 1.0,
            sub_tick_q16: 0,
            flags: ANIM_PLAYER_FLAG_PLAYING,
        }
    }
}

impl AnimPlayer {
    /// Constructs a playing [`AnimPlayer`] for `clip_handle` at tick `0` with `speed = 1.0`.
    pub const fn new(clip_handle: u32) -> Self {
        Self {
            clip_handle,
            time_ticks: 0,
            speed: 1.0,
            sub_tick_q16: 0,
            flags: ANIM_PLAYER_FLAG_PLAYING,
        }
    }

    /// Constructs a playing [`AnimPlayer`] for a clip name hashed via [`anim_clip_id`].
    pub fn from_clip_name(name: &str) -> Self {
        Self::new(anim_clip_id(name))
    }

    /// Returns a copy with [`ANIM_PLAYER_FLAG_LOOP`] set or cleared.
    pub const fn with_loop(mut self, looping: bool) -> Self {
        if looping {
            self.flags |= ANIM_PLAYER_FLAG_LOOP;
        } else {
            self.flags &= !ANIM_PLAYER_FLAG_LOOP;
        }
        self
    }

    /// Returns a copy with [`ANIM_PLAYER_FLAG_PLAYING`] set or cleared.
    pub const fn with_playing(mut self, playing: bool) -> Self {
        if playing {
            self.flags |= ANIM_PLAYER_FLAG_PLAYING;
        } else {
            self.flags &= !ANIM_PLAYER_FLAG_PLAYING;
        }
        self
    }

    /// Returns a copy with [`Self::speed`] updated, canonicalizing `-0.0` to `+0.0`.
    pub fn with_speed(mut self, speed: f32) -> Self {
        self.speed = canonicalize_zero_f32(speed);
        self
    }

    /// Updates [`Self::speed`] in place, canonicalizing `-0.0` to `+0.0`.
    pub fn set_speed(&mut self, speed: f32) {
        self.speed = canonicalize_zero_f32(speed);
    }

    /// Starts playing `clip_handle` from tick `0`, clearing [`ANIM_PLAYER_FLAG_FINISHED`] and
    /// setting [`ANIM_PLAYER_FLAG_PLAYING`].
    pub fn play(&mut self, clip_handle: u32, looping: bool) {
        self.clip_handle = clip_handle;
        self.time_ticks = 0;
        self.sub_tick_q16 = 0;
        self.flags = ANIM_PLAYER_FLAG_PLAYING | if looping { ANIM_PLAYER_FLAG_LOOP } else { 0 };
    }

    /// Returns `true` if [`ANIM_PLAYER_FLAG_PLAYING`] is set.
    #[inline]
    pub const fn is_playing(&self) -> bool {
        (self.flags & ANIM_PLAYER_FLAG_PLAYING) != 0
    }

    /// Returns `true` if [`ANIM_PLAYER_FLAG_LOOP`] is set.
    #[inline]
    pub const fn is_looping(&self) -> bool {
        (self.flags & ANIM_PLAYER_FLAG_LOOP) != 0
    }

    /// Returns `true` if [`ANIM_PLAYER_FLAG_FINISHED`] is set.
    #[inline]
    pub const fn is_finished(&self) -> bool {
        (self.flags & ANIM_PLAYER_FLAG_FINISHED) != 0
    }

    /// Normalizes `-0.0` on [`Self::speed`] to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        self.speed = canonicalize_zero_f32(self.speed);
    }
}

/// Maximum supported `SocketAttach -> SocketAttach` attachment depth within a single tick.
pub const MAX_ATTACH_DEPTH: usize = 4;

/// Bitflag marking a [`SocketAttach`] binding as active (default set).
pub const SOCKET_ATTACH_FLAG_ACTIVE: u32 = 1 << 0;

/// Deterministic 16-byte POD attachment component binding an entity's [`Transform3D`] to a
/// `sim_socket: true` bone on `target_entity` (`ComponentId(12)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SocketAttach {
    /// Target entity owning the animated skeleton / socket.
    pub target_entity: EntityId,
    /// Deterministic socket identifier hash (see [`anim_socket_id`]).
    pub socket_id: u32,
    /// Activation bitflags ([`SOCKET_ATTACH_FLAG_ACTIVE`] = `1 << 0`, default active).
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SocketAttach>() == 16);
    assert!(core::mem::align_of::<SocketAttach>() == 4);
};

impl SimComponent for SocketAttach {
    const COMPONENT_ID: ComponentId = ComponentId(12);
    const NAME: &'static str = "SocketAttach";
}

impl Default for SocketAttach {
    fn default() -> Self {
        Self {
            target_entity: EntityId::default(),
            socket_id: 0,
            flags: SOCKET_ATTACH_FLAG_ACTIVE,
        }
    }
}

impl SocketAttach {
    /// Constructs an active [`SocketAttach`] targeting `socket_id` on `target_entity`.
    pub const fn new(target_entity: EntityId, socket_id: u32) -> Self {
        Self {
            target_entity,
            socket_id,
            flags: SOCKET_ATTACH_FLAG_ACTIVE,
        }
    }

    /// Constructs an active [`SocketAttach`] targeting `socket_name` (hashed via
    /// [`anim_socket_id`]) on `target_entity`.
    pub fn from_socket_name(target_entity: EntityId, socket_name: &str) -> Self {
        Self::new(target_entity, anim_socket_id(socket_name))
    }

    /// Returns a copy with [`SOCKET_ATTACH_FLAG_ACTIVE`] set or cleared.
    pub const fn with_active(mut self, active: bool) -> Self {
        if active {
            self.flags |= SOCKET_ATTACH_FLAG_ACTIVE;
        } else {
            self.flags &= !SOCKET_ATTACH_FLAG_ACTIVE;
        }
        self
    }

    /// Returns `true` if [`SOCKET_ATTACH_FLAG_ACTIVE`] is set.
    #[inline]
    pub const fn is_active(&self) -> bool {
        (self.flags & SOCKET_ATTACH_FLAG_ACTIVE) != 0
    }
}

/// Bitflag constants for [`NavAgent::flags`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NavAgentFlags;

impl NavAgentFlags {
    /// No flags set.
    pub const NONE: u32 = 0;
    /// Agent participates in deterministic Phase 4 (`NavigationStep`) updates.
    pub const ACTIVE: u32 = 1 << 0;
    /// Agent has an active navigation destination in [`NavAgent::target`].
    pub const HAS_TARGET: u32 = 1 << 1;
    /// Agent currently holds a planned path in `NavRuntimeState`.
    pub const HAS_PATH: u32 = 1 << 2;
    /// Agent has arrived within [`NavAgent::arrival_radius`] of its destination.
    pub const ARRIVED: u32 = 1 << 3;
    /// Last pathfinding query could not reach [`NavAgent::target`] (or hit the node expansion cap).
    pub const UNREACHABLE: u32 = 1 << 4;
    /// Forces an immediate repath on the next `NavigationStep` tick.
    pub const DIRTY_PATH: u32 = 1 << 5;
}

/// Deterministic 40-byte zero-padding POD navigation agent component (`ComponentId(13)`).
///
/// Consumed during Phase 4 (`SimPhase::NavigationStep`) to plan deterministic A* paths over
/// `NavWorld` (`NavGrid2D` or `NavMesh3D`) and write canonical steering velocity into
/// [`Self::desired_velocity`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NavAgent {
    /// Desired world-space destination `[x, y, z]` in meters.
    pub target: [f32; 3],
    /// Computed canonical steering velocity `[vx, vy, vz]` in meters/second.
    pub desired_velocity: [f32; 3],
    /// Maximum steering speed in meters/second (`>= 0.0`).
    pub max_speed: f32,
    /// Arrival tolerance radius in meters (`>= 0.0`).
    pub arrival_radius: f32,
    /// Fixed ticks between periodic repaths (`0` disables periodic repathing; repaths still occur
    /// on target mutation or [`NavAgentFlags::DIRTY_PATH`]).
    pub repath_interval_ticks: u16,
    /// Countdown ticks remaining until the next periodic repath.
    pub ticks_until_repath: u16,
    /// Bitmask of [`NavAgentFlags`].
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<NavAgent>() == 40);
    assert!(core::mem::align_of::<NavAgent>() == 4);
};

impl SimComponent for NavAgent {
    const COMPONENT_ID: ComponentId = ComponentId(13);
    const NAME: &'static str = "NavAgent";
}

impl Default for NavAgent {
    fn default() -> Self {
        Self {
            target: [0.0, 0.0, 0.0],
            desired_velocity: [0.0, 0.0, 0.0],
            max_speed: 4.0,
            arrival_radius: 0.35,
            repath_interval_ticks: 15,
            ticks_until_repath: 0,
            flags: NavAgentFlags::ACTIVE,
        }
    }
}

impl NavAgent {
    /// Creates an active [`NavAgent`] targeting `target` with [`NavAgentFlags::HAS_TARGET`] and
    /// [`NavAgentFlags::DIRTY_PATH`] set.
    pub fn with_target(mut self, target: [f32; 3]) -> Self {
        self.set_target(target);
        self
    }

    /// Sets [`Self::target`] (canonicalizing `-0.0 -> +0.0`), sets [`NavAgentFlags::HAS_TARGET`]
    /// and [`NavAgentFlags::DIRTY_PATH`], and clears [`NavAgentFlags::ARRIVED`] and
    /// [`NavAgentFlags::UNREACHABLE`].
    pub fn set_target(&mut self, target: [f32; 3]) {
        self.target = canonical_f32_array(target);
        self.flags |= NavAgentFlags::HAS_TARGET | NavAgentFlags::DIRTY_PATH;
        self.flags &= !(NavAgentFlags::ARRIVED | NavAgentFlags::UNREACHABLE);
    }

    /// Clears [`NavAgentFlags::HAS_TARGET`], [`NavAgentFlags::HAS_PATH`],
    /// [`NavAgentFlags::ARRIVED`], [`NavAgentFlags::UNREACHABLE`], and
    /// [`NavAgentFlags::DIRTY_PATH`], and zeroes [`Self::desired_velocity`].
    pub fn clear_target(&mut self) {
        self.flags &= !(NavAgentFlags::HAS_TARGET
            | NavAgentFlags::HAS_PATH
            | NavAgentFlags::ARRIVED
            | NavAgentFlags::UNREACHABLE
            | NavAgentFlags::DIRTY_PATH);
        self.desired_velocity = [0.0, 0.0, 0.0];
    }

    /// Returns a copy with [`Self::max_speed`] updated (canonicalizing `-0.0`).
    pub fn with_max_speed(mut self, max_speed: f32) -> Self {
        self.max_speed = canonicalize_zero_f32(max_speed);
        self
    }

    /// Returns a copy with [`Self::arrival_radius`] updated (canonicalizing `-0.0`).
    pub fn with_arrival_radius(mut self, arrival_radius: f32) -> Self {
        self.arrival_radius = canonicalize_zero_f32(arrival_radius);
        self
    }

    /// Returns a copy with [`Self::repath_interval_ticks`] updated.
    pub const fn with_repath_interval_ticks(mut self, ticks: u16) -> Self {
        self.repath_interval_ticks = ticks;
        self
    }

    /// Returns a copy with [`Self::flags`] replaced.
    pub const fn with_flags(mut self, flags: u32) -> Self {
        self.flags = flags;
        self
    }

    /// Returns `true` if all bits in `flag` are set.
    #[inline]
    pub const fn has_flag(&self, flag: u32) -> bool {
        (self.flags & flag) == flag
    }

    /// Returns `true` if [`NavAgentFlags::ACTIVE`] is set.
    #[inline]
    pub const fn is_active(&self) -> bool {
        (self.flags & NavAgentFlags::ACTIVE) != 0
    }

    /// Returns `true` if [`NavAgentFlags::HAS_TARGET`] is set.
    #[inline]
    pub const fn has_target(&self) -> bool {
        (self.flags & NavAgentFlags::HAS_TARGET) != 0
    }

    /// Returns `true` if [`NavAgentFlags::HAS_PATH`] is set.
    #[inline]
    pub const fn has_path(&self) -> bool {
        (self.flags & NavAgentFlags::HAS_PATH) != 0
    }

    /// Returns `true` if [`NavAgentFlags::ARRIVED`] is set.
    #[inline]
    pub const fn is_arrived(&self) -> bool {
        (self.flags & NavAgentFlags::ARRIVED) != 0
    }

    /// Returns `true` if [`NavAgentFlags::UNREACHABLE`] is set.
    #[inline]
    pub const fn is_unreachable(&self) -> bool {
        (self.flags & NavAgentFlags::UNREACHABLE) != 0
    }

    /// Returns `true` if [`NavAgentFlags::DIRTY_PATH`] is set.
    #[inline]
    pub const fn is_dirty_path(&self) -> bool {
        (self.flags & NavAgentFlags::DIRTY_PATH) != 0
    }

    /// Normalizes all `-0.0` float fields to `+0.0` in place.
    pub fn canonicalize(&mut self) {
        self.target = canonical_f32_array(self.target);
        self.desired_velocity = canonical_f32_array(self.desired_velocity);
        self.max_speed = canonicalize_zero_f32(self.max_speed);
        self.arrival_radius = canonicalize_zero_f32(self.arrival_radius);
    }

    /// Validates that all floating-point parameters are finite and non-negative where required.
    pub fn validate(&self) -> SimResult<()> {
        let _ = ensure_finite_vec3(Vec3::from_array(self.target), "NavAgent::target")?;
        let _ = ensure_finite_vec3(
            Vec3::from_array(self.desired_velocity),
            "NavAgent::desired_velocity",
        )?;
        let speed = ensure_finite_f32(self.max_speed, "NavAgent::max_speed")?;
        let radius = ensure_finite_f32(self.arrival_radius, "NavAgent::arrival_radius")?;
        if speed < 0.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavAgent::max_speed must be non-negative",
            });
        }
        if radius < 0.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavAgent::arrival_radius must be non-negative",
            });
        }
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Native SimResources (0..=1023)
// -----------------------------------------------------------------------------

/// Fixed-timestep simulation clock singleton resource.
///
/// Explicitly incremented at Phase 9 (`SnapshotAndEmit`) of each simulation tick.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SimClock {
    /// Rational fixed timestep and monotonic tick counter.
    pub tick: FixedTick,
}

const _: () = {
    assert!(core::mem::size_of::<SimClock>() == 16);
    assert!(core::mem::align_of::<SimClock>() == 8);
};

impl Default for SimClock {
    fn default() -> Self {
        Self::HZ_60
    }
}

impl SimClock {
    /// 30 Hz fixed-timestep clock starting at tick `0`.
    pub const HZ_30: Self = Self {
        tick: FixedTick::HZ_30,
    };

    /// 60 Hz fixed-timestep clock starting at tick `0`.
    pub const HZ_60: Self = Self {
        tick: FixedTick::HZ_60,
    };

    /// 120 Hz fixed-timestep clock starting at tick `0`.
    pub const HZ_120: Self = Self {
        tick: FixedTick::HZ_120,
    };

    /// Creates a [`SimClock`] starting at tick `0` with rational timestep `dt_num / dt_den`.
    pub fn new(dt_num: u32, dt_den: u32) -> SimResult<Self> {
        Ok(Self {
            tick: FixedTick::new(dt_num, dt_den)?,
        })
    }

    /// Wraps an already-validated [`FixedTick`] into a [`SimClock`].
    pub fn from_fixed_tick(tick: FixedTick) -> SimResult<Self> {
        tick.validate()?;
        Ok(Self { tick })
    }

    /// Returns the fixed timestep duration in seconds as `f32`.
    pub fn dt_secs_f32(&self) -> SimResult<f32> {
        Ok(self.tick.dt_secs_f32()?)
    }

    /// Returns the current monotonic tick index.
    pub const fn tick(&self) -> u64 {
        self.tick.tick()
    }

    /// Returns the underlying [`FixedTick`].
    pub const fn fixed_tick(&self) -> FixedTick {
        self.tick
    }

    /// Returns a new [`SimClock`] advanced by one tick.
    pub fn checked_advance(&self) -> SimResult<Self> {
        Ok(Self {
            tick: self.tick.checked_advance()?,
        })
    }

    /// Advances this clock in place by one tick.
    pub fn advance_in_place(&mut self) -> SimResult<()> {
        self.tick = self.tick.checked_advance()?;
        Ok(())
    }
}

impl Snapshotable for SimClock {
    fn snapshot_size(&self) -> usize {
        PodResource::new(*self).snapshot_size()
    }

    fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
        PodResource::new(*self).write_snapshot_to(sink)
    }

    fn validate_snapshot(&self, bytes: &[u8]) -> EcsResult<()> {
        PodResource::new(*self).validate_snapshot(bytes)?;
        let mut candidate = PodResource::new(SimClock {
            tick: bytemuck::Zeroable::zeroed(),
        });
        candidate.restore_snapshot(bytes)?;
        if !candidate.value.tick.is_valid() {
            return Err(EcsError::SnapshotCorrupt {
                reason: "SimClock snapshot has zero timestep numerator or denominator",
            });
        }
        Ok(())
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        self.validate_snapshot(bytes)?;
        let mut wrapper = PodResource::new(*self);
        wrapper.restore_snapshot(bytes)?;
        *self = wrapper.into_inner();
        Ok(())
    }
}

impl SimResource for SimClock {
    const RESOURCE_ID: ResourceId = ResourceId(0);
    const NAME: &'static str = "SimClock";
}

/// High-level simulation dimensionality and camera/physics profile.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WorldProfile {
    /// Pure 2D game backed by `rapier2d`.
    Pure2D = 0,
    /// 2.5D side-scroller backed by `rapier2d` on the XY plane with preserved Z visual depth.
    Side25D = 1,
    /// HD-2D diorama backed by `rapier2d` on XY or XZ with unified 3D transforms.
    Hd2D = 2,
    /// Full 3D game backed by `rapier3d`.
    Full3D = 3,
}

impl WorldProfile {
    /// Decodes a raw `u8` discriminant into a [`WorldProfile`].
    pub const fn from_u8(raw: u8) -> SimResult<Self> {
        match raw {
            0 => Ok(Self::Pure2D),
            1 => Ok(Self::Side25D),
            2 => Ok(Self::Hd2D),
            3 => Ok(Self::Full3D),
            _ => Err(SimError::InvalidPhysicsConfig {
                reason: "unknown world profile discriminant",
            }),
        }
    }
}

/// 2D physics projection plane inside the unified 3D coordinate system.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PhysicsPlane {
    /// Side-view / platformer plane (`X` right, `Y` up; `Z` preserved as visual depth).
    XY = 0,
    /// Top-down diorama plane (`X` right, `Z` depth; `Y` preserved as visual elevation).
    XZ = 1,
}

impl PhysicsPlane {
    /// Decodes a raw `u8` discriminant into a [`PhysicsPlane`].
    pub const fn from_u8(raw: u8) -> SimResult<Self> {
        match raw {
            0 => Ok(Self::XY),
            1 => Ok(Self::XZ),
            _ => Err(SimError::InvalidPhysicsConfig {
                reason: "unknown physics plane discriminant",
            }),
        }
    }
}

/// Singleton resource describing the active [`WorldProfile`], [`PhysicsPlane`], and gravity.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WorldProfileConfig {
    /// Discriminant matching [`WorldProfile`].
    pub profile: u8,
    /// Discriminant matching [`PhysicsPlane`].
    pub physics_plane: u8,
    /// Explicit zero padding for 4-byte alignment.
    pub _pad: [u8; 2],
    /// World gravity acceleration `[gx, gy, gz]` in meters/second^2.
    pub gravity: [f32; 3],
}

const _: () = {
    assert!(core::mem::size_of::<WorldProfileConfig>() == 16);
    assert!(core::mem::align_of::<WorldProfileConfig>() == 4);
};

impl Default for WorldProfileConfig {
    fn default() -> Self {
        Self::full_3d()
    }
}

impl WorldProfileConfig {
    /// Default Earth-like Y-up gravity (`[0.0, -9.81, 0.0]`).
    pub const DEFAULT_GRAVITY: [f32; 3] = [0.0, -9.81, 0.0];

    /// Creates a [`WorldProfile::Pure2D`] configuration on `plane`.
    pub const fn pure_2d(plane: PhysicsPlane) -> Self {
        Self {
            profile: WorldProfile::Pure2D as u8,
            physics_plane: plane as u8,
            _pad: [0, 0],
            gravity: Self::DEFAULT_GRAVITY,
        }
    }

    /// Creates a [`WorldProfile::Side25D`] configuration on [`PhysicsPlane::XY`].
    pub const fn side_25d() -> Self {
        Self {
            profile: WorldProfile::Side25D as u8,
            physics_plane: PhysicsPlane::XY as u8,
            _pad: [0, 0],
            gravity: Self::DEFAULT_GRAVITY,
        }
    }

    /// Creates a [`WorldProfile::Hd2D`] configuration on `plane`.
    pub const fn hd_2d(plane: PhysicsPlane) -> Self {
        Self {
            profile: WorldProfile::Hd2D as u8,
            physics_plane: plane as u8,
            _pad: [0, 0],
            gravity: Self::DEFAULT_GRAVITY,
        }
    }

    /// Creates a [`WorldProfile::Full3D`] configuration.
    pub const fn full_3d() -> Self {
        Self {
            profile: WorldProfile::Full3D as u8,
            physics_plane: PhysicsPlane::XY as u8,
            _pad: [0, 0],
            gravity: Self::DEFAULT_GRAVITY,
        }
    }

    /// Returns `true` if this profile routes physics to the 2D (`rapier2d`) backend.
    pub const fn is_2d(&self) -> bool {
        self.profile != WorldProfile::Full3D as u8
    }

    /// Decodes [`Self::profile`] into a typed [`WorldProfile`].
    pub const fn world_profile(&self) -> SimResult<WorldProfile> {
        WorldProfile::from_u8(self.profile)
    }

    /// Decodes [`Self::physics_plane`] into a typed [`PhysicsPlane`].
    pub const fn plane(&self) -> SimResult<PhysicsPlane> {
        PhysicsPlane::from_u8(self.physics_plane)
    }

    /// Returns gravity as a [`Vec3`].
    pub fn gravity_vec3(&self) -> Vec3 {
        Vec3::from_array(self.gravity)
    }

    /// Returns a copy with gravity replaced (canonicalizing `-0.0` to `+0.0`).
    pub fn with_gravity(mut self, gravity: [f32; 3]) -> Self {
        self.gravity = canonical_f32_array(gravity);
        self
    }

    /// Validates profile/plane discriminants and finite gravity.
    pub fn validate(&self) -> SimResult<()> {
        let _ = self.world_profile()?;
        let _ = self.plane()?;
        let _ = ensure_finite_vec3(self.gravity_vec3(), "WorldProfileConfig::gravity")?;
        Ok(())
    }

    /// Normalizes all `-0.0` gravity components to `+0.0` and zeroes padding bytes.
    pub fn canonicalize(&mut self) {
        self._pad = [0, 0];
        self.gravity = canonical_f32_array(self.gravity);
    }
}

impl Snapshotable for WorldProfileConfig {
    fn snapshot_size(&self) -> usize {
        PodResource::new(*self).snapshot_size()
    }

    fn write_snapshot_to(&self, sink: &mut dyn ByteSink) -> EcsResult<usize> {
        PodResource::new(*self).write_snapshot_to(sink)
    }

    fn validate_snapshot(&self, bytes: &[u8]) -> EcsResult<()> {
        PodResource::new(*self).validate_snapshot(bytes)?;
        let mut candidate = PodResource::new(WorldProfileConfig {
            profile: 0,
            physics_plane: 0,
            _pad: [0, 0],
            gravity: [0.0, 0.0, 0.0],
        });
        candidate.restore_snapshot(bytes)?;
        if candidate.value.validate().is_err() {
            return Err(EcsError::SnapshotCorrupt {
                reason: "WorldProfileConfig snapshot contains invalid discriminants or non-finite gravity",
            });
        }
        Ok(())
    }

    fn restore_snapshot(&mut self, bytes: &[u8]) -> EcsResult<()> {
        self.validate_snapshot(bytes)?;
        let mut wrapper = PodResource::new(*self);
        wrapper.restore_snapshot(bytes)?;
        let mut value = wrapper.into_inner();
        value.canonicalize();
        *self = value;
        Ok(())
    }
}

impl SimResource for WorldProfileConfig {
    const RESOURCE_ID: ResourceId = ResourceId(1);
    const NAME: &'static str = "WorldProfileConfig";
}

// -----------------------------------------------------------------------------
// Native SimEvents (0..=1023)
// -----------------------------------------------------------------------------

/// Lifecycle transition of a pairwise physics contact or sensor overlap.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CollisionEventKind {
    /// Pair began touching or intersecting this tick.
    Started = 0,
    /// Pair stopped touching or intersecting this tick.
    Stopped = 1,
}

impl CollisionEventKind {
    /// Decodes a raw `u8` discriminant into a [`CollisionEventKind`].
    pub const fn from_u8(raw: u8) -> SimResult<Self> {
        match raw {
            0 => Ok(Self::Started),
            1 => Ok(Self::Stopped),
            _ => Err(SimError::InvalidPhysicsConfig {
                reason: "unknown collision event kind discriminant",
            }),
        }
    }
}

/// Bitflag constants for [`CollisionEvent::flags`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CollisionEventFlags;

impl CollisionEventFlags {
    /// No flags set.
    pub const NONE: u8 = 0;
    /// At least one collider in the pair is a sensor.
    pub const SENSOR: u8 = 1 << 0;
    /// Event was emitted because one of the colliders was removed.
    pub const REMOVED: u8 = 1 << 1;
    /// At least one collider in the pair is a one-way platform.
    pub const ONE_WAY: u8 = 1 << 2;
}

/// Canonical pairwise physics collision or sensor event.
///
/// Always ordered with `entity_a <= entity_b` when constructed via [`CollisionEvent::canonical`],
/// flipping `normal` whenever the input pair is swapped.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CollisionEvent {
    /// Lower-ordered entity in the colliding pair (`entity_a <= entity_b`).
    pub entity_a: EntityId,
    /// Higher-ordered entity in the colliding pair.
    pub entity_b: EntityId,
    /// Discriminant matching [`CollisionEventKind`].
    pub kind: u8,
    /// Bitmask of [`CollisionEventFlags`].
    pub flags: u8,
    /// Explicit zero padding for 4-byte alignment.
    pub _pad: [u8; 2],
    /// Contact normal pointing from `entity_a` toward `entity_b`.
    pub normal: [f32; 3],
    /// Penetration depth in meters (positive for overlap, `0.0` for `Stopped` / sensors).
    pub penetration: f32,
}

const _: () = {
    assert!(core::mem::size_of::<CollisionEvent>() == 36);
    assert!(core::mem::align_of::<CollisionEvent>() == 4);
};

impl SimEvent for CollisionEvent {
    const EVENT_ID: EventId = EventId(0);
    const NAME: &'static str = "CollisionEvent";
}

impl CollisionEvent {
    /// Constructs a canonically ordered [`CollisionEvent`].
    ///
    /// If `a > b`, swaps `(entity_a, entity_b)` to `(b, a)` and negates `normal`, then
    /// canonicalizes all `-0.0` values to `+0.0`.
    pub fn canonical(
        a: EntityId,
        b: EntityId,
        kind: CollisionEventKind,
        flags: u8,
        normal: [f32; 3],
        penetration: f32,
    ) -> Self {
        let (entity_a, entity_b, oriented_normal) = if a > b {
            (b, a, [-normal[0], -normal[1], -normal[2]])
        } else {
            (a, b, normal)
        };
        Self {
            entity_a,
            entity_b,
            kind: kind as u8,
            flags,
            _pad: [0, 0],
            normal: canonical_f32_array(oriented_normal),
            penetration: canonicalize_zero_f32(penetration),
        }
    }

    /// Returns the deterministic total-order sort key `(entity_a, entity_b, kind, flags)`.
    pub const fn sort_key(&self) -> (EntityId, EntityId, u8, u8) {
        (self.entity_a, self.entity_b, self.kind, self.flags)
    }

    /// Decodes [`Self::kind`] into a typed [`CollisionEventKind`].
    pub const fn event_kind(&self) -> SimResult<CollisionEventKind> {
        CollisionEventKind::from_u8(self.kind)
    }
}

/// Deterministic contact event emitted by 2D or 3D kinematic character controllers.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CharacterCollisionEvent {
    /// Entity owning the kinematic character controller.
    pub character: EntityId,
    /// Entity contacted during the shape-cast sweep.
    pub other: EntityId,
    /// Surface normal `[nx, ny, nz]` at the point of contact.
    pub normal: [f32; 3],
    /// Normalized time of impact (`0.0..=1.0`) along the attempted translation.
    pub toi: f32,
    /// Controller-specific contact flags.
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::size_of::<CharacterCollisionEvent>() == 36);
    assert!(core::mem::align_of::<CharacterCollisionEvent>() == 4);
};

impl SimEvent for CharacterCollisionEvent {
    const EVENT_ID: EventId = EventId(1);
    const NAME: &'static str = "CharacterCollisionEvent";
}

impl CharacterCollisionEvent {
    /// Constructs a canonical [`CharacterCollisionEvent`], normalizing `-0.0` to `+0.0`.
    pub fn canonical(
        character: EntityId,
        other: EntityId,
        normal: [f32; 3],
        toi: f32,
        flags: u32,
    ) -> Self {
        Self {
            character,
            other,
            normal: canonical_f32_array(normal),
            toi: canonicalize_zero_f32(toi),
            flags,
        }
    }

    /// Returns the deterministic sort key `(character, other, canonical_f32_bits(toi), flags)`.
    pub fn sort_key(&self) -> (EntityId, EntityId, u32, u32) {
        (
            self.character,
            self.other,
            canonical_f32_bits(self.toi),
            self.flags,
        )
    }
}

/// [`UiInputTraceEvent::outcome`] discriminant indicating the input passed through UI to gameplay.
pub const UI_TRACE_OUTCOME_PASS_THROUGH: u8 = 0;

/// [`UiInputTraceEvent::outcome`] discriminant indicating the input was consumed by a UI node.
pub const UI_TRACE_OUTCOME_CONSUMED: u8 = 1;

/// Sentinel [`UiInputTraceEvent::node_index`] value (`u32::MAX`) used when no UI node consumed
/// the input (`PassThrough`).
pub const UI_TRACE_NODE_NONE: u32 = u32::MAX;

/// Strict 32-byte zero-padding POD simulation event recording UI input routing decisions.
///
/// Emitted into the ECS event store during Phase 1 (`InputIngest`) for each [`InputTrace`]
/// produced by [`crate::ui::UiInputRouter`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UiInputTraceEvent {
    /// Simulation tick at which this input event was routed.
    pub tick: u64,
    /// Precomputed 64-bit BLAKE3-LE hash of the consuming UI node ID (`0` for `PassThrough`).
    pub node_id_hash: u64,
    /// Dense pre-order `UiNodeIndex` of the consuming node (`UI_TRACE_NODE_NONE` for `PassThrough`).
    pub node_index: u32,
    /// Effective `z_index` of the consuming node (`0` for `PassThrough`).
    pub z_index: i32,
    /// Discriminant matching [`crate::ui::UiInputKind`] (`0..=4`).
    pub input_kind: u8,
    /// Outcome discriminant (`UI_TRACE_OUTCOME_PASS_THROUGH` or `UI_TRACE_OUTCOME_CONSUMED`).
    pub outcome: u8,
    /// Explicit zero padding for 8-byte alignment (always `[0; 6]`).
    pub _pad: [u8; 6],
}

const _: () = {
    assert!(core::mem::size_of::<UiInputTraceEvent>() == 32);
    assert!(core::mem::align_of::<UiInputTraceEvent>() == 8);
};

impl SimEvent for UiInputTraceEvent {
    const EVENT_ID: EventId = EventId(2);
    const NAME: &'static str = "UiInputTraceEvent";
}

impl UiInputTraceEvent {
    /// Constructs a `Consumed` [`UiInputTraceEvent`] with explicit zeroed padding bytes.
    pub const fn consumed(
        tick: u64,
        node_id_hash: u64,
        node_index: u32,
        z_index: i32,
        input_kind: UiInputKind,
    ) -> Self {
        Self {
            tick,
            node_id_hash,
            node_index,
            z_index,
            input_kind: input_kind.as_u8(),
            outcome: UI_TRACE_OUTCOME_CONSUMED,
            _pad: [0; 6],
        }
    }

    /// Constructs a `PassThrough` [`UiInputTraceEvent`] with sentinel node index and zeroed padding.
    pub const fn pass_through(tick: u64, input_kind: UiInputKind) -> Self {
        Self {
            tick,
            node_id_hash: 0,
            node_index: UI_TRACE_NODE_NONE,
            z_index: 0,
            input_kind: input_kind.as_u8(),
            outcome: UI_TRACE_OUTCOME_PASS_THROUGH,
            _pad: [0; 6],
        }
    }

    /// Projects a rich causal [`InputTrace`] into its compact 32-byte POD [`UiInputTraceEvent`].
    pub fn from_trace(trace: &InputTrace) -> Self {
        match trace.outcome {
            InputTraceOutcome::ConsumedBy { z_index, .. } => Self::consumed(
                trace.tick,
                trace.node_id_hash,
                trace.node_index.map_or(UI_TRACE_NODE_NONE, |idx| idx.0),
                z_index,
                trace.kind,
            ),
            InputTraceOutcome::PassThrough => Self::pass_through(trace.tick, trace.kind),
        }
    }

    /// Decodes [`Self::input_kind`] back into a typed [`UiInputKind`], if in range.
    #[inline]
    pub const fn kind(&self) -> Option<UiInputKind> {
        UiInputKind::from_u8(self.input_kind)
    }

    /// Returns `true` if [`Self::outcome`] equals [`UI_TRACE_OUTCOME_CONSUMED`].
    #[inline]
    pub const fn is_consumed(&self) -> bool {
        self.outcome == UI_TRACE_OUTCOME_CONSUMED
    }
}

/// Deterministic 32-byte zero-padding POD animation marker event (`EventId(4)`).
///
/// Emitted during `SimPhase::AnimationTick` in strict canonical order
/// `((entity.index, entity.generation), anim_tick, clip_handle, event_id)` whenever an active
/// [`AnimPlayer`] crosses an authored marker tick boundary.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AnimEvent {
    /// Entity whose [`AnimPlayer`] crossed the marker boundary.
    pub entity: EntityId,
    /// Active clip handle on the emitting [`AnimPlayer`].
    pub clip_handle: u32,
    /// Deterministic 32-bit BLAKE3-LE marker identifier (see [`anim_event_id`]).
    pub event_id: u32,
    /// Animation tick at which the marker was authored inside the clip.
    pub anim_tick: u32,
    /// Reserved event bitflags (always `0` by default).
    pub flags: u32,
    /// Simulation tick (`SimClock::tick()`) on which the event was emitted.
    pub sim_tick: u64,
}

const _: () = {
    assert!(core::mem::size_of::<AnimEvent>() == 32);
    assert!(core::mem::align_of::<AnimEvent>() == 8);
};

impl SimEvent for AnimEvent {
    const EVENT_ID: EventId = EventId(4);
    const NAME: &'static str = "AnimEvent";
}

impl AnimEvent {
    /// Returns the canonical deterministic total-order sort key
    /// `((entity.index, entity.generation), anim_tick, clip_handle, event_id)`.
    #[inline]
    pub const fn sort_key(&self) -> ((u32, u32), u32, u32, u32) {
        (
            (self.entity.index, self.entity.generation),
            self.anim_tick,
            self.clip_handle,
            self.event_id,
        )
    }
}

/// Registers all 14 native `tethys-sim` components, 2 native resources, and 5 native events on an
/// unsealed [`World`] in deterministic order.
pub fn register_sim_defaults(
    world: &mut World,
    clock: SimClock,
    mut profile: WorldProfileConfig,
) -> SimResult<()> {
    clock.fixed_tick().validate()?;
    profile.canonicalize();
    profile.validate()?;

    world.register_component::<Transform3D>()?;
    world.register_component::<GlobalTransform3D>()?;
    world.register_component::<Parent>()?;
    world.register_component::<RigidBody>()?;
    world.register_component::<Collider>()?;
    world.register_component::<CharacterController2D>()?;
    world.register_component::<CharacterController3D>()?;
    world.register_component::<FlipbookState>()?;
    world.register_component::<Camera3D>()?;
    world.register_component::<SkeletalAnimState>()?;
    world.register_component::<PointLight>()?;
    world.register_component::<AnimPlayer>()?;
    world.register_component::<SocketAttach>()?;
    world.register_component::<NavAgent>()?;

    world.register_resource(clock)?;
    world.register_resource(profile)?;

    world.register_event::<CollisionEvent>()?;
    world.register_event::<CharacterCollisionEvent>()?;
    world.register_event::<UiInputTraceEvent>()?;
    world.register_event::<AudioCmd>()?;
    world.register_event::<AnimEvent>()?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use super::*;

    #[test]
    fn pod_layouts_match_exact_sizes_and_alignments() {
        assert_eq!(
            (size_of::<Transform3D>(), align_of::<Transform3D>()),
            (40, 4)
        );
        assert_eq!(
            (
                size_of::<GlobalTransform3D>(),
                align_of::<GlobalTransform3D>()
            ),
            (64, 4)
        );
        assert_eq!((size_of::<Parent>(), align_of::<Parent>()), (8, 4));
        assert_eq!((size_of::<RigidBody>(), align_of::<RigidBody>()), (40, 4));
        assert_eq!((size_of::<Collider>(), align_of::<Collider>()), (48, 4));
        assert_eq!(
            (
                size_of::<CharacterController2D>(),
                align_of::<CharacterController2D>()
            ),
            (60, 4)
        );
        assert_eq!(
            (
                size_of::<CharacterController3D>(),
                align_of::<CharacterController3D>()
            ),
            (64, 4)
        );
        assert_eq!(
            (size_of::<FlipbookState>(), align_of::<FlipbookState>()),
            (16, 8)
        );
        assert_eq!((size_of::<Camera3D>(), align_of::<Camera3D>()), (40, 4));
        assert_eq!(
            (
                size_of::<SkeletalAnimState>(),
                align_of::<SkeletalAnimState>()
            ),
            (16, 8)
        );
        assert_eq!((size_of::<PointLight>(), align_of::<PointLight>()), (24, 4));
        assert_eq!((size_of::<AnimPlayer>(), align_of::<AnimPlayer>()), (20, 4));
        assert_eq!(
            (size_of::<SocketAttach>(), align_of::<SocketAttach>()),
            (16, 4)
        );
        assert_eq!((size_of::<NavAgent>(), align_of::<NavAgent>()), (40, 4));
        assert_eq!((size_of::<SimClock>(), align_of::<SimClock>()), (16, 8));
        assert_eq!(
            (
                size_of::<WorldProfileConfig>(),
                align_of::<WorldProfileConfig>()
            ),
            (16, 4)
        );
        assert_eq!(
            (size_of::<CollisionEvent>(), align_of::<CollisionEvent>()),
            (36, 4)
        );
        assert_eq!(
            (
                size_of::<CharacterCollisionEvent>(),
                align_of::<CharacterCollisionEvent>()
            ),
            (36, 4)
        );
        assert_eq!(
            (
                size_of::<UiInputTraceEvent>(),
                align_of::<UiInputTraceEvent>()
            ),
            (32, 8)
        );
        assert_eq!((size_of::<AnimEvent>(), align_of::<AnimEvent>()), (32, 8));
    }

    #[test]
    fn float_helpers_canonicalize_negative_zero() {
        let mut tf = Transform3D::from_pos_rot_scale(
            Vec3::new(-0.0, 1.0, -0.0),
            Quat::from_xyzw(-0.0, -0.0, -0.0, 1.0),
            Vec3::new(1.0, -0.0, 1.0),
        );
        assert_eq!(tf.pos[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(tf.pos[2].to_bits(), 0.0_f32.to_bits());
        assert_eq!(tf.rot[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(tf.scale[1].to_bits(), 0.0_f32.to_bits());

        tf.set_position(Vec3::new(-0.0, -0.0, -0.0));
        tf.set_rotation(Quat::from_xyzw(-0.0, 0.0, -0.0, 1.0));
        tf.set_scale(Vec3::new(1.0, 1.0, 1.0));
        assert!(tf.validate().is_ok());
        for v in tf.pos {
            assert_eq!(v.to_bits(), 0);
        }

        let g = GlobalTransform3D::from_mat4(Mat4::from_cols_array_2d(&[
            [1.0, -0.0, 0.0, -0.0],
            [-0.0, 1.0, -0.0, 0.0],
            [0.0, -0.0, 1.0, -0.0],
            [-0.0, -0.0, -0.0, 1.0],
        ]));
        for col in g.cols {
            for v in col {
                if v == 0.0 {
                    assert_eq!(v.to_bits(), 0);
                }
            }
        }

        let rb = RigidBody::dynamic()
            .with_linear_damping(-0.0)
            .with_angular_damping(-0.0)
            .with_gravity_scale(-0.0)
            .with_linear_velocity(Vec3::new(-0.0, 2.0, -0.0))
            .with_angular_velocity(Vec3::new(-0.0, -0.0, 3.0));
        assert_eq!(rb.linear_damping.to_bits(), 0);
        assert_eq!(rb.linear_velocity[0].to_bits(), 0);
        assert_eq!(rb.angular_velocity[1].to_bits(), 0);

        let col = Collider::cuboid(-0.0, 1.0, -0.0)
            .with_friction(-0.0)
            .with_restitution(-0.0)
            .with_density(-0.0)
            .with_offset(Vec3::new(-0.0, -0.0, -0.0));
        assert_eq!(col.half_extents[0].to_bits(), 0);
        assert_eq!(col.friction.to_bits(), 0);
        assert_eq!(col.offset[2].to_bits(), 0);

        let mut cc2 = CharacterController2D::default();
        cc2.set_desired_translation(Vec2::new(-0.0, -0.0));
        cc2.set_velocity(Vec2::new(-0.0, 1.0));
        cc2.set_ground_normal(Vec2::new(-0.0, 1.0));
        assert_eq!(cc2.desired_translation[0].to_bits(), 0);
        assert_eq!(cc2.velocity[0].to_bits(), 0);
        assert_eq!(cc2.ground_normal[0].to_bits(), 0);

        let mut cc3 = CharacterController3D::default();
        cc3.set_desired_translation(Vec3::new(-0.0, -0.0, -0.0));
        cc3.set_velocity(Vec3::new(-0.0, 1.0, -0.0));
        cc3.set_ground_normal(Vec3::new(-0.0, 1.0, -0.0));
        assert_eq!(cc3.desired_translation[2].to_bits(), 0);
        assert_eq!(cc3.velocity[2].to_bits(), 0);
        assert_eq!(cc3.ground_normal[2].to_bits(), 0);

        let profile = WorldProfileConfig::full_3d().with_gravity([-0.0, -9.81, -0.0]);
        assert_eq!(profile.gravity[0].to_bits(), 0);
        assert_eq!(profile.gravity[2].to_bits(), 0);
    }

    #[test]
    fn transform_validate_rejects_non_finite_and_unnormalized_quat() {
        let bad_pos = Transform3D {
            pos: [f32::NAN, 0.0, 0.0],
            ..Transform3D::IDENTITY
        };
        assert_eq!(bad_pos.validate().unwrap_err().code(), "SIM_CORE_ERROR");

        let bad_quat = Transform3D {
            rot: [0.0, 0.0, 0.0, 2.0],
            ..Transform3D::IDENTITY
        };
        assert_eq!(bad_quat.validate().unwrap_err().code(), "SIM_CORE_ERROR");
    }

    #[test]
    fn collision_event_canonical_swaps_and_flips_normal() {
        let e_low = EntityId {
            index: 1,
            generation: 1,
        };
        let e_high = EntityId {
            index: 5,
            generation: 1,
        };

        let ordered = CollisionEvent::canonical(
            e_low,
            e_high,
            CollisionEventKind::Started,
            CollisionEventFlags::NONE,
            [0.0, 1.0, -0.0],
            0.25,
        );
        let reversed = CollisionEvent::canonical(
            e_high,
            e_low,
            CollisionEventKind::Started,
            CollisionEventFlags::NONE,
            [-0.0, -1.0, 0.0],
            0.25,
        );

        assert_eq!(ordered.entity_a, e_low);
        assert_eq!(ordered.entity_b, e_high);
        assert_eq!(reversed.entity_a, e_low);
        assert_eq!(reversed.entity_b, e_high);
        assert_eq!(ordered.normal, [0.0, 1.0, 0.0]);
        assert_eq!(reversed.normal, [0.0, 1.0, 0.0]);
        assert_eq!(bytemuck::bytes_of(&ordered), bytemuck::bytes_of(&reversed));
        assert_eq!(ordered.sort_key(), reversed.sort_key());
    }

    #[test]
    fn character_collision_event_sort_key_uses_canonical_toi_bits() {
        let c = EntityId {
            index: 0,
            generation: 1,
        };
        let other = EntityId {
            index: 2,
            generation: 1,
        };
        let ev_neg = CharacterCollisionEvent::canonical(c, other, [-0.0, 1.0, -0.0], -0.0, 1);
        let ev_pos = CharacterCollisionEvent::canonical(c, other, [0.0, 1.0, 0.0], 0.0, 1);
        assert_eq!(ev_neg.sort_key(), ev_pos.sort_key());
        assert_eq!(bytemuck::bytes_of(&ev_neg), bytemuck::bytes_of(&ev_pos));
    }

    #[test]
    fn ui_input_trace_event_pod_layout_zero_padding_and_from_trace() {
        use crate::ui::{UiNodeIndex, hash_ui_node_id};

        assert_eq!(UiInputTraceEvent::EVENT_ID, EventId(2));
        assert_eq!(UiInputTraceEvent::NAME, "UiInputTraceEvent");

        let hash = hash_ui_node_id("PauseModal");
        let consumed = UiInputTraceEvent::consumed(42, hash, 3, 100, UiInputKind::PointerButton);
        assert!(consumed.is_consumed());
        assert_eq!(consumed.tick, 42);
        assert_eq!(consumed.node_id_hash, hash);
        assert_eq!(consumed.node_index, 3);
        assert_eq!(consumed.z_index, 100);
        assert_eq!(consumed.input_kind, UiInputKind::PointerButton.as_u8());
        assert_eq!(consumed.kind(), Some(UiInputKind::PointerButton));
        assert_eq!(consumed.outcome, UI_TRACE_OUTCOME_CONSUMED);
        assert_eq!(consumed._pad, [0; 6]);

        let bytes = bytemuck::bytes_of(&consumed);
        assert_eq!(bytes.len(), 32);
        assert_eq!(&bytes[26..32], &[0u8; 6], "padding bytes must be zeroed");

        let pass = UiInputTraceEvent::pass_through(77, UiInputKind::Key);
        assert!(!pass.is_consumed());
        assert_eq!(pass.tick, 77);
        assert_eq!(pass.node_id_hash, 0);
        assert_eq!(pass.node_index, UI_TRACE_NODE_NONE);
        assert_eq!(pass.z_index, 0);
        assert_eq!(pass.input_kind, UiInputKind::Key.as_u8());
        assert_eq!(pass.kind(), Some(UiInputKind::Key));
        assert_eq!(pass.outcome, UI_TRACE_OUTCOME_PASS_THROUGH);
        assert_eq!(pass._pad, [0; 6]);
        assert_eq!(&bytemuck::bytes_of(&pass)[26..32], &[0u8; 6]);

        let trace_consumed = InputTrace {
            tick: 42,
            input_index: 0,
            kind: UiInputKind::PointerButton,
            action: "pointer_primary".to_owned(),
            pointer_pos: Some([10.0, 20.0]),
            focused_node: Some("PauseModal".to_owned()),
            node_index: Some(UiNodeIndex(3)),
            node_id_hash: hash,
            outcome: InputTraceOutcome::ConsumedBy {
                node_id: "PauseModal".to_owned(),
                z_index: 100,
            },
            top_hit: None,
        };
        assert_eq!(UiInputTraceEvent::from_trace(&trace_consumed), consumed);

        let trace_pass = InputTrace {
            tick: 77,
            input_index: 1,
            kind: UiInputKind::Key,
            action: "jump".to_owned(),
            pointer_pos: None,
            focused_node: None,
            node_index: None,
            node_id_hash: 0,
            outcome: InputTraceOutcome::PassThrough,
            top_hit: None,
        };
        assert_eq!(UiInputTraceEvent::from_trace(&trace_pass), pass);
    }

    #[test]
    fn register_sim_defaults_registers_all_native_types_and_seals_cleanly() {
        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::side_25d()).unwrap();
        world.seal().unwrap();

        assert_eq!(world.component_registry().len(), 14);
        assert_eq!(world.resources().len(), 2);
        assert_eq!(world.event_store().len(), 5);

        let clock = world.resource::<SimClock>().unwrap();
        assert_eq!(clock.tick(), 0);
        assert!((clock.dt_secs_f32().unwrap() - (1.0 / 60.0)).abs() < 1e-6);

        let profile = world.resource::<WorldProfileConfig>().unwrap();
        assert!(profile.is_2d());
        assert_eq!(profile.world_profile().unwrap(), WorldProfile::Side25D);
        assert_eq!(profile.plane().unwrap(), PhysicsPlane::XY);

        // Verify Snapshotable round-trip for both native resources.
        let mut buf = [0u8; 16];
        let written = clock.write_snapshot(&mut buf).unwrap();
        assert_eq!(written, 16);
        let mut restored_clock = SimClock::HZ_30;
        restored_clock.restore_snapshot(&buf).unwrap();
        assert_eq!(restored_clock, *clock);

        let mut pbuf = [0u8; 16];
        let pwritten = profile.write_snapshot(&mut pbuf).unwrap();
        assert_eq!(pwritten, 16);
        let mut restored_profile = WorldProfileConfig::full_3d();
        restored_profile.restore_snapshot(&pbuf).unwrap();
        assert_eq!(restored_profile, *profile);
    }

    #[test]
    fn flipbook_state_layout_and_clip_id_hashing_are_deterministic() {
        assert_eq!(size_of::<FlipbookState>(), 16);
        assert_eq!(align_of::<FlipbookState>(), 8);
        assert_eq!(core::mem::offset_of!(FlipbookState, start_tick), 0);
        assert_eq!(core::mem::offset_of!(FlipbookState, clip_hash), 8);
        assert_eq!(core::mem::offset_of!(FlipbookState, flags), 12);
        assert_eq!(FlipbookState::COMPONENT_ID, ComponentId(7));
        assert_eq!(FlipbookState::NAME, "FlipbookState");
        assert_eq!(
            FlipbookState::default(),
            FlipbookState {
                start_tick: 0,
                clip_hash: 0,
                flags: 0,
            }
        );

        assert_eq!(flipbook_clip_id(""), 0);
        assert_eq!(flipbook_clip_id("   \t\n "), 0);

        let run_id = flipbook_clip_id("run");
        assert!(run_id >= 1);
        assert_eq!(flipbook_clip_id("  run  "), run_id);
        assert_ne!(flipbook_clip_id("idle"), run_id);

        let digest = blake3::hash(b"run");
        let b = digest.as_bytes();
        let raw = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        assert_eq!(run_id, if raw == 0 { 1 } else { raw });
    }

    #[test]
    fn camera3d_skeletal_anim_and_point_light_pod_layouts_round_trip_and_canonicalize() {
        // Camera3D: 40 B, align 4, zero padding.
        assert_eq!(size_of::<Camera3D>(), 40);
        assert_eq!(align_of::<Camera3D>(), 4);
        assert_eq!(core::mem::offset_of!(Camera3D, target), 0);
        assert_eq!(core::mem::offset_of!(Camera3D, up), 12);
        assert_eq!(core::mem::offset_of!(Camera3D, fov_deg), 24);
        assert_eq!(core::mem::offset_of!(Camera3D, near), 28);
        assert_eq!(core::mem::offset_of!(Camera3D, far), 32);
        assert_eq!(core::mem::offset_of!(Camera3D, flags), 36);
        assert_eq!(Camera3D::COMPONENT_ID, ComponentId(8));
        assert_eq!(Camera3D::NAME, "Camera3D");
        assert_eq!(CAMERA3D_FLAG_ACTIVE, 1);

        let mut cam = Camera3D::default();
        assert!(cam.is_active());
        assert!(cam.validate().is_ok());
        let cam_bytes = bytemuck::bytes_of(&cam);
        assert_eq!(cam_bytes.len(), 40);
        let cam_rt: Camera3D = *bytemuck::from_bytes(cam_bytes);
        assert_eq!(cam_rt, cam);

        cam.target = [-0.0, 1.0, -0.0];
        cam.up = [-0.0, 1.0, -0.0];
        cam.fov_deg = -0.0;
        cam.near = -0.0;
        cam.far = -0.0;
        cam.canonicalize();
        assert_eq!(cam.target[0].to_bits(), 0);
        assert_eq!(cam.target[2].to_bits(), 0);
        assert_eq!(cam.up[0].to_bits(), 0);
        assert_eq!(cam.up[2].to_bits(), 0);
        assert_eq!(cam.fov_deg.to_bits(), 0);
        assert_eq!(cam.near.to_bits(), 0);
        assert_eq!(cam.far.to_bits(), 0);

        cam.flags = 0;
        assert!(!cam.is_active());

        // SkeletalAnimState: 16 B, align 8, zero padding.
        assert_eq!(size_of::<SkeletalAnimState>(), 16);
        assert_eq!(align_of::<SkeletalAnimState>(), 8);
        assert_eq!(core::mem::offset_of!(SkeletalAnimState, start_tick), 0);
        assert_eq!(core::mem::offset_of!(SkeletalAnimState, clip_hash), 8);
        assert_eq!(core::mem::offset_of!(SkeletalAnimState, flags), 12);
        assert_eq!(SkeletalAnimState::COMPONENT_ID, ComponentId(9));
        assert_eq!(SkeletalAnimState::NAME, "SkeletalAnimState");
        assert_eq!(SKELETAL_ANIM_FLAG_LOOP, 1);

        let default_anim = SkeletalAnimState::default();
        assert!(!default_anim.is_looping());
        assert_eq!(
            default_anim,
            SkeletalAnimState {
                start_tick: 0,
                clip_hash: 0,
                flags: 0,
            }
        );
        assert_eq!(anim_clip_id(""), 0);
        assert_eq!(anim_clip_id("walk"), flipbook_clip_id("walk"));
        assert_ne!(anim_clip_id("walk"), 0);

        let looping = SkeletalAnimState {
            start_tick: 123,
            clip_hash: anim_clip_id("walk"),
            flags: SKELETAL_ANIM_FLAG_LOOP,
        };
        assert!(looping.is_looping());
        let anim_bytes = bytemuck::bytes_of(&looping);
        assert_eq!(anim_bytes.len(), 16);
        assert_eq!(
            *bytemuck::from_bytes::<SkeletalAnimState>(anim_bytes),
            looping
        );

        // PointLight: 24 B, align 4, zero padding.
        assert_eq!(size_of::<PointLight>(), 24);
        assert_eq!(align_of::<PointLight>(), 4);
        assert_eq!(core::mem::offset_of!(PointLight, color), 0);
        assert_eq!(core::mem::offset_of!(PointLight, intensity), 12);
        assert_eq!(core::mem::offset_of!(PointLight, range), 16);
        assert_eq!(core::mem::offset_of!(PointLight, flags), 20);
        assert_eq!(PointLight::COMPONENT_ID, ComponentId(10));
        assert_eq!(PointLight::NAME, "PointLight");
        assert_eq!(POINT_LIGHT_FLAG_ACTIVE, 1);

        let mut light = PointLight::default();
        assert!(light.is_active());
        assert!(light.validate().is_ok());
        let light_bytes = bytemuck::bytes_of(&light);
        assert_eq!(light_bytes.len(), 24);
        assert_eq!(*bytemuck::from_bytes::<PointLight>(light_bytes), light);

        light.color = [-0.0, 0.5, -0.0];
        light.intensity = -0.0;
        light.range = -0.0;
        light.canonicalize();
        assert_eq!(light.color[0].to_bits(), 0);
        assert_eq!(light.color[2].to_bits(), 0);
        assert_eq!(light.intensity.to_bits(), 0);
        assert_eq!(light.range.to_bits(), 0);

        light.flags = 0;
        assert!(!light.is_active());
    }

    #[test]
    fn camera3d_and_point_light_validate_rejects_invalid_and_non_finite_parameters() {
        let base_cam = Camera3D::default();
        assert!(base_cam.validate().is_ok());

        for bad in [
            Camera3D {
                near: 0.0,
                ..base_cam
            },
            Camera3D {
                near: -0.5,
                ..base_cam
            },
            Camera3D {
                near: 10.0,
                far: 10.0,
                ..base_cam
            },
            Camera3D {
                near: 10.0,
                far: 5.0,
                ..base_cam
            },
            Camera3D {
                fov_deg: 0.0,
                ..base_cam
            },
            Camera3D {
                fov_deg: -15.0,
                ..base_cam
            },
            Camera3D {
                fov_deg: 180.0,
                ..base_cam
            },
            Camera3D {
                fov_deg: 210.0,
                ..base_cam
            },
            Camera3D {
                up: [0.0, 0.0, 0.0],
                ..base_cam
            },
            Camera3D {
                target: [f32::NAN, 0.0, 0.0],
                ..base_cam
            },
            Camera3D {
                up: [0.0, f32::INFINITY, 0.0],
                ..base_cam
            },
            Camera3D {
                fov_deg: f32::NAN,
                ..base_cam
            },
            Camera3D {
                near: f32::INFINITY,
                ..base_cam
            },
            Camera3D {
                far: f32::NEG_INFINITY,
                ..base_cam
            },
        ] {
            assert!(
                bad.validate().is_err(),
                "expected invalid Camera3D: {bad:?}"
            );
        }

        let base_light = PointLight::default();
        assert!(base_light.validate().is_ok());
        assert!(
            PointLight {
                color: [0.0, 0.0, 0.0],
                intensity: 0.0,
                range: 0.01,
                flags: 0,
            }
            .validate()
            .is_ok()
        );

        for bad in [
            PointLight {
                color: [-0.1, 1.0, 1.0],
                ..base_light
            },
            PointLight {
                color: [1.0, f32::NAN, 1.0],
                ..base_light
            },
            PointLight {
                intensity: -1.0,
                ..base_light
            },
            PointLight {
                intensity: f32::INFINITY,
                ..base_light
            },
            PointLight {
                range: 0.0,
                ..base_light
            },
            PointLight {
                range: -5.0,
                ..base_light
            },
            PointLight {
                range: f32::NAN,
                ..base_light
            },
        ] {
            assert!(
                bad.validate().is_err(),
                "expected invalid PointLight: {bad:?}"
            );
        }
    }
}
