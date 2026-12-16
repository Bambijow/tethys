//! Immutable, `Arc`-shareable frozen-prefix static terrain collider sets for 2D and 3D worlds.
//!
//! [`StaticColliderSet2D`] and [`StaticColliderSet3D`] precompute Rapier `SharedShape` templates,
//! world-space AABB / top-surface metadata (for one-way platform queries), and a 32-byte canonical
//! BLAKE3 topology digest ([`StateHash`]). Multiple parallel [`SimWorld`](crate::SimWorld)
//! instances share static scene geometry via `Arc` without deep-copying shapes or storing static
//! terrain in mutable ECS component columns.

use std::sync::Arc;

use rapier2d::geometry::{
    ActiveCollisionTypes as ActiveCollisionTypes2D, Collider as RapierCollider2D,
    ColliderBuilder as RapierColliderBuilder2D, Group as Group2D,
    InteractionGroups as InteractionGroups2D, SharedShape as SharedShape2D,
};
use rapier2d::pipeline::ActiveEvents as ActiveEvents2D;
use rapier3d::geometry::{
    ActiveCollisionTypes as ActiveCollisionTypes3D, Collider as RapierCollider3D,
    ColliderBuilder as RapierColliderBuilder3D, Group as Group3D,
    InteractionGroups as InteractionGroups3D, SharedShape as SharedShape3D,
};
use rapier3d::pipeline::ActiveEvents as ActiveEvents3D;
use tethys_core::math::{
    Quat, UNIT_QUAT_LEN_SQ_EPSILON, Vec2, Vec3, canonicalize_zero_f32, ensure_finite_f32,
    ensure_finite_vec3, ensure_unit_quat,
};
use tethys_core::{StateHash, StateHasher};
use tethys_ecs::EntityId;

use crate::components::{ColliderFlags, ColliderShapeKind};
use crate::error::{SimError, SimResult};

const ALLOWED_STATIC_FLAGS_MASK: u8 =
    ColliderFlags::STATIC | ColliderFlags::SENSOR | ColliderFlags::ONE_WAY;

/// Encodes an [`EntityId`] into Rapier's 128-bit `user_data` slot in `O(1)`.
#[inline]
pub const fn encode_entity_user_data(entity: EntityId) -> u128 {
    ((entity.generation as u128) << 32) | (entity.index as u128)
}

/// Decodes an [`EntityId`] from Rapier's 128-bit `user_data` slot in `O(1)`.
#[inline]
pub const fn decode_entity_user_data(user_data: u128) -> EntityId {
    EntityId {
        index: (user_data & 0xFFFF_FFFF) as u32,
        generation: ((user_data >> 32) & 0xFFFF_FFFF) as u32,
    }
}

/// Algebraic 2D unit-complex rotation `(cos, sin)` using strictly IEEE-754 `+`, `-`, `*`, `/`,
/// and `sqrt` (zero transcendental `sin`/`cos`/`atan2` calls).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rotation2D {
    /// Real (`cos(theta)`) component of the unit complex rotation.
    pub cos: f32,
    /// Imaginary (`sin(theta)`) component of the unit complex rotation.
    pub sin: f32,
}

impl Default for Rotation2D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Rotation2D {
    /// Identity 2D rotation (`cos = 1.0`, `sin = 0.0`).
    pub const IDENTITY: Self = Self { cos: 1.0, sin: 0.0 };

    /// Validates that `(cos, sin)` is finite and unit-length within [`UNIT_QUAT_LEN_SQ_EPSILON`],
    /// then normalizes algebraically via `sqrt` and canonicalizes `-0.0 -> +0.0`.
    pub fn from_cos_sin(cos: f32, sin: f32) -> SimResult<Self> {
        if !cos.is_finite() || !sin.is_finite() {
            return Err(SimError::InvalidTransform {
                reason: "non-finite 2D rotation components",
            });
        }
        let len_sq = cos * cos + sin * sin;
        if (len_sq - 1.0).abs() > UNIT_QUAT_LEN_SQ_EPSILON {
            return Err(SimError::InvalidTransform {
                reason: "2D rotation (cos, sin) must have unit length",
            });
        }
        let inv_len = 1.0 / len_sq.sqrt();
        Ok(Self {
            cos: canonicalize_zero_f32(cos * inv_len),
            sin: canonicalize_zero_f32(sin * inv_len),
        })
    }

    /// Normalizes any non-zero finite `(x, y)` direction vector into a [`Rotation2D`] algebraically.
    pub fn from_cos_sin_normalized(x: f32, y: f32) -> SimResult<Self> {
        if !x.is_finite() || !y.is_finite() {
            return Err(SimError::InvalidTransform {
                reason: "non-finite 2D rotation components",
            });
        }
        let len_sq = x * x + y * y;
        if len_sq <= 1e-12 {
            return Err(SimError::InvalidTransform {
                reason: "zero-length 2D rotation vector",
            });
        }
        let inv_len = 1.0 / len_sq.sqrt();
        Ok(Self {
            cos: canonicalize_zero_f32(x * inv_len),
            sin: canonicalize_zero_f32(y * inv_len),
        })
    }

    /// Validates `self` and returns a canonicalized copy.
    pub fn validate(self) -> SimResult<Self> {
        Self::from_cos_sin(self.cos, self.sin)
    }

    /// Converts `self` directly into a Rapier 2D `UnitComplex<f32>` without trigonometry.
    #[inline]
    pub fn to_unit_complex(self) -> rapier2d::na::UnitComplex<f32> {
        rapier2d::na::UnitComplex::from_cos_sin_unchecked(self.cos, self.sin)
    }
}

#[derive(Clone)]
enum ShapeSource2D {
    Cuboid { half_extents: [f32; 2] },
    Ball { radius: f32 },
    CapsuleY { half_height: f32, radius: f32 },
    CapsuleX { half_height: f32, radius: f32 },
    Custom(SharedShape2D),
}

/// Deterministic specification for a single 2D static terrain collider.
#[derive(Clone)]
pub struct StaticColliderSpec2D {
    shape_source: ShapeSource2D,
    /// Optional ECS entity associated with this static collider for collision events.
    pub entity: Option<EntityId>,
    /// World-space 2D translation `[x, y]` (or `[x, z]` on `PhysicsPlane::XZ`).
    pub position: [f32; 2],
    /// Algebraic 2D unit-complex orientation.
    pub rotation: Rotation2D,
    /// Coulomb friction coefficient (`>= 0.0`).
    pub friction: f32,
    /// Restitution / bounciness coefficient (`>= 0.0`).
    pub restitution: f32,
    /// Collision membership bitmask.
    pub collision_groups: u32,
    /// Collision filter bitmask.
    pub collision_mask: u32,
    /// Bitmask of [`ColliderFlags`] (`ColliderFlags::STATIC` is always enforced).
    pub flags: u8,
}

impl core::fmt::Debug for StaticColliderSpec2D {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StaticColliderSpec2D")
            .field("entity", &self.entity)
            .field("position", &self.position)
            .field("rotation", &self.rotation)
            .field("friction", &self.friction)
            .field("restitution", &self.restitution)
            .field("collision_groups", &self.collision_groups)
            .field("collision_mask", &self.collision_mask)
            .field("flags", &self.flags)
            .finish()
    }
}

impl StaticColliderSpec2D {
    fn new(shape_source: ShapeSource2D, position: Vec2) -> Self {
        Self {
            shape_source,
            entity: None,
            position: [
                canonicalize_zero_f32(position.x),
                canonicalize_zero_f32(position.y),
            ],
            rotation: Rotation2D::IDENTITY,
            friction: 0.5,
            restitution: 0.0,
            collision_groups: u32::MAX,
            collision_mask: u32::MAX,
            flags: ColliderFlags::STATIC,
        }
    }

    /// Creates a 2D static cuboid specification with `half_extents = (hx, hy)`.
    pub fn cuboid(position: Vec2, half_extents: Vec2) -> Self {
        Self::new(
            ShapeSource2D::Cuboid {
                half_extents: [
                    canonicalize_zero_f32(half_extents.x),
                    canonicalize_zero_f32(half_extents.y),
                ],
            },
            position,
        )
    }

    /// Creates a 2D static circle (`Ball`) specification with `radius`.
    pub fn ball(position: Vec2, radius: f32) -> Self {
        Self::new(
            ShapeSource2D::Ball {
                radius: canonicalize_zero_f32(radius),
            },
            position,
        )
    }

    /// Creates a 2D static Y-aligned capsule specification with segment `half_height` and `radius`.
    pub fn capsule_y(position: Vec2, half_height: f32, radius: f32) -> Self {
        Self::new(
            ShapeSource2D::CapsuleY {
                half_height: canonicalize_zero_f32(half_height),
                radius: canonicalize_zero_f32(radius),
            },
            position,
        )
    }

    /// Creates a 2D static X-aligned capsule specification with segment `half_height` and `radius`.
    pub fn capsule_x(position: Vec2, half_height: f32, radius: f32) -> Self {
        Self::new(
            ShapeSource2D::CapsuleX {
                half_height: canonicalize_zero_f32(half_height),
                radius: canonicalize_zero_f32(radius),
            },
            position,
        )
    }

    /// Creates a 2D static collider specification from an `Arc`-backed Rapier [`SharedShape2D`].
    pub fn custom_shape(position: Vec2, shape: SharedShape2D) -> Self {
        Self::new(ShapeSource2D::Custom(shape), position)
    }

    /// Associates an optional ECS [`EntityId`] with this static collider.
    pub const fn with_entity(mut self, entity: Option<EntityId>) -> Self {
        self.entity = entity;
        self
    }

    /// Sets the algebraic 2D unit-complex rotation.
    pub const fn with_rotation(mut self, rotation: Rotation2D) -> Self {
        self.rotation = rotation;
        self
    }

    /// Sets the Coulomb friction coefficient.
    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = canonicalize_zero_f32(friction);
        self
    }

    /// Sets the restitution coefficient.
    pub fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = canonicalize_zero_f32(restitution);
        self
    }

    /// Sets the collision membership groups and interaction filter mask.
    pub const fn with_groups(mut self, groups: u32, mask: u32) -> Self {
        self.collision_groups = groups;
        self.collision_mask = mask;
        self
    }

    /// Replaces the [`ColliderFlags`] bitmask (`ColliderFlags::STATIC` is always retained).
    pub const fn with_flags(mut self, flags: u8) -> Self {
        self.flags = flags | ColliderFlags::STATIC;
        self
    }

    /// Marks or clears [`ColliderFlags::SENSOR`].
    pub const fn with_sensor(mut self, is_sensor: bool) -> Self {
        if is_sensor {
            self.flags |= ColliderFlags::SENSOR;
        } else {
            self.flags &= !ColliderFlags::SENSOR;
        }
        self
    }

    /// Marks or clears [`ColliderFlags::ONE_WAY`].
    pub const fn with_one_way(mut self, is_one_way: bool) -> Self {
        if is_one_way {
            self.flags |= ColliderFlags::ONE_WAY;
        } else {
            self.flags &= !ColliderFlags::ONE_WAY;
        }
        self
    }
}

/// Precomputed immutable entry inside a [`StaticColliderSet2D`].
#[derive(Clone, Debug)]
pub struct StaticColliderEntry2D {
    /// `Arc`-backed Rapier 2D shared shape.
    pub shape: SharedShape2D,
    /// Primitive shape discriminant when built from a standard primitive (`None` for custom shapes).
    pub shape_kind: Option<ColliderShapeKind>,
    /// Optional ECS entity identifier encoded into Rapier `user_data`.
    pub entity: Option<EntityId>,
    /// Bitmask of [`ColliderFlags`] (`STATIC` always set, plus optional `SENSOR` / `ONE_WAY`).
    pub flags: u8,
    /// Canonical world-space 2D center `[x, y]`.
    pub position: [f32; 2],
    /// Canonical algebraic 2D unit-complex rotation.
    pub rotation: Rotation2D,
    /// World-space AABB half-extents `[hx, hy]` for fast broad queries.
    pub half_extents: [f32; 2],
    /// World-space AABB minimum corner `[min_x, min_y]`.
    pub aabb_min: [f32; 2],
    /// World-space AABB maximum corner `[max_x, max_y]`.
    pub aabb_max: [f32; 2],
    /// World-space top surface coordinate (`aabb_max[1]`) for fast one-way platform queries.
    pub aabb_top: f32,
    /// Coulomb friction coefficient.
    pub friction: f32,
    /// Restitution coefficient.
    pub restitution: f32,
    /// Collision membership bitmask.
    pub collision_groups: u32,
    /// Collision filter bitmask.
    pub collision_mask: u32,
    template: RapierCollider2D,
}

impl StaticColliderEntry2D {
    /// Returns the prebuilt Rapier 2D [`Collider`](RapierCollider2D) template.
    ///
    /// Cloning this template clones only a refcounted `Arc` pointer (no deep geometry copy)
    /// inside [`SharedShape2D`].
    #[inline]
    pub fn template(&self) -> &RapierCollider2D {
        &self.template
    }

    /// Returns `true` if [`ColliderFlags::SENSOR`] is set on this static entry.
    #[inline]
    pub const fn is_sensor(&self) -> bool {
        (self.flags & ColliderFlags::SENSOR) != 0
    }

    /// Returns `true` if [`ColliderFlags::ONE_WAY`] is set on this static entry.
    #[inline]
    pub const fn is_one_way(&self) -> bool {
        (self.flags & ColliderFlags::ONE_WAY) != 0
    }
}

/// Builder for constructing an immutable [`StaticColliderSet2D`].
#[derive(Clone, Debug, Default)]
pub struct StaticColliderSet2DBuilder {
    specs: Vec<StaticColliderSpec2D>,
}

impl StaticColliderSet2DBuilder {
    /// Creates an empty [`StaticColliderSet2DBuilder`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of queued collider specifications.
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Returns `true` if zero collider specifications have been queued.
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// Appends a solid static 2D cuboid at `position` with `half_extents`.
    pub fn add_cuboid(&mut self, position: Vec2, half_extents: Vec2) -> &mut Self {
        self.specs
            .push(StaticColliderSpec2D::cuboid(position, half_extents));
        self
    }

    /// Appends a one-way static 2D platform cuboid at `position` with `half_extents`.
    pub fn add_one_way_cuboid(&mut self, position: Vec2, half_extents: Vec2) -> &mut Self {
        self.specs
            .push(StaticColliderSpec2D::cuboid(position, half_extents).with_one_way(true));
        self
    }

    /// Appends a solid static 2D ball (circle) at `position` with `radius`.
    pub fn add_ball(&mut self, position: Vec2, radius: f32) -> &mut Self {
        self.specs
            .push(StaticColliderSpec2D::ball(position, radius));
        self
    }

    /// Appends a solid static 2D Y-aligned capsule at `position`.
    pub fn add_capsule_y(&mut self, position: Vec2, half_height: f32, radius: f32) -> &mut Self {
        self.specs.push(StaticColliderSpec2D::capsule_y(
            position,
            half_height,
            radius,
        ));
        self
    }

    /// Appends a solid static 2D X-aligned capsule at `position`.
    pub fn add_capsule_x(&mut self, position: Vec2, half_height: f32, radius: f32) -> &mut Self {
        self.specs.push(StaticColliderSpec2D::capsule_x(
            position,
            half_height,
            radius,
        ));
        self
    }

    /// Appends a fully customized [`StaticColliderSpec2D`].
    pub fn add_collider(&mut self, spec: StaticColliderSpec2D) -> &mut Self {
        self.specs.push(spec);
        self
    }

    /// Validates all queued specifications, precomputes AABB metadata and Rapier templates, and
    /// computes the canonical 32-byte BLAKE3 topology hash.
    pub fn build(self) -> SimResult<StaticColliderSet2D> {
        let mut entries = Vec::with_capacity(self.specs.len());
        let mut hasher = StateHasher::new();
        hasher.update_bytes(b"tethys.sim.static_collider_set_2d.v1");
        hasher.update_u64(self.specs.len() as u64);

        for spec in self.specs {
            let entry = build_entry_2d(spec, &mut hasher)?;
            entries.push(entry);
        }

        Ok(StaticColliderSet2D {
            entries,
            static_topology_hash: hasher.finish(),
        })
    }

    /// Convenience wrapper around [`Self::build`] returning `Arc<StaticColliderSet2D>`.
    pub fn build_arc(self) -> SimResult<Arc<StaticColliderSet2D>> {
        Ok(Arc::new(self.build()?))
    }
}

fn validate_material_and_flags(
    friction: f32,
    restitution: f32,
    flags: u8,
) -> SimResult<(f32, f32, u8)> {
    let friction = canonicalize_zero_f32(ensure_finite_f32(friction, "Collider::friction")?);
    let restitution =
        canonicalize_zero_f32(ensure_finite_f32(restitution, "Collider::restitution")?);
    if friction < 0.0 {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "collider friction must be non-negative",
        });
    }
    if restitution < 0.0 {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "collider restitution must be non-negative",
        });
    }
    let normalized_flags = flags | ColliderFlags::STATIC;
    if (normalized_flags & !ALLOWED_STATIC_FLAGS_MASK) != 0 {
        return Err(SimError::InvalidPhysicsConfig {
            reason: "unknown flag bits in static collider specification",
        });
    }
    Ok((friction, restitution, normalized_flags))
}

fn build_entry_2d(
    spec: StaticColliderSpec2D,
    hasher: &mut StateHasher,
) -> SimResult<StaticColliderEntry2D> {
    let px = canonicalize_zero_f32(ensure_finite_f32(
        spec.position[0],
        "StaticColliderSpec2D::x",
    )?);
    let py = canonicalize_zero_f32(ensure_finite_f32(
        spec.position[1],
        "StaticColliderSpec2D::y",
    )?);
    let rotation = spec.rotation.validate()?;
    let (friction, restitution, flags) =
        validate_material_and_flags(spec.friction, spec.restitution, spec.flags)?;

    if let Some(eid) = spec.entity {
        if !eid.is_valid() {
            return Err(SimError::InvalidPhysicsConfig {
                reason: "static collider entity must carry a non-zero generation",
            });
        }
    }

    let (shape, shape_kind) = match &spec.shape_source {
        ShapeSource2D::Cuboid { half_extents } => {
            let hx = canonicalize_zero_f32(ensure_finite_f32(half_extents[0], "cuboid hx")?);
            let hy = canonicalize_zero_f32(ensure_finite_f32(half_extents[1], "cuboid hy")?);
            if hx <= 0.0 || hy <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "2D cuboid half-extents must be strictly positive",
                });
            }
            hasher.update_u8(0);
            hasher.update_f32_canonical(hx);
            hasher.update_f32_canonical(hy);
            (
                SharedShape2D::cuboid(hx, hy),
                Some(ColliderShapeKind::Cuboid),
            )
        }
        ShapeSource2D::Ball { radius } => {
            let r = canonicalize_zero_f32(ensure_finite_f32(*radius, "ball radius")?);
            if r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "2D ball radius must be strictly positive",
                });
            }
            hasher.update_u8(1);
            hasher.update_f32_canonical(r);
            (SharedShape2D::ball(r), Some(ColliderShapeKind::Ball))
        }
        ShapeSource2D::CapsuleY {
            half_height,
            radius,
        } => {
            let hh = canonicalize_zero_f32(ensure_finite_f32(*half_height, "capsule half_height")?);
            let r = canonicalize_zero_f32(ensure_finite_f32(*radius, "capsule radius")?);
            if hh < 0.0 || r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "2D capsule requires half_height >= 0 and radius > 0",
                });
            }
            hasher.update_u8(2);
            hasher.update_f32_canonical(hh);
            hasher.update_f32_canonical(r);
            (
                SharedShape2D::capsule_y(hh, r),
                Some(ColliderShapeKind::CapsuleY),
            )
        }
        ShapeSource2D::CapsuleX {
            half_height,
            radius,
        } => {
            let hh = canonicalize_zero_f32(ensure_finite_f32(*half_height, "capsule half_height")?);
            let r = canonicalize_zero_f32(ensure_finite_f32(*radius, "capsule radius")?);
            if hh < 0.0 || r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "2D capsule requires half_height >= 0 and radius > 0",
                });
            }
            hasher.update_u8(3);
            hasher.update_f32_canonical(hh);
            hasher.update_f32_canonical(r);
            (
                SharedShape2D::capsule_x(hh, r),
                Some(ColliderShapeKind::CapsuleX),
            )
        }
        ShapeSource2D::Custom(custom) => {
            hasher.update_u8(255);
            hash_custom_shape_2d(custom, hasher);
            (custom.clone(), None)
        }
    };

    let iso = rapier2d::math::Isometry::from_parts(
        rapier2d::na::Translation2::new(px, py),
        rotation.to_unit_complex(),
    );
    let aabb = shape.compute_aabb(&iso);
    let aabb_min = [
        canonicalize_zero_f32(aabb.mins.x),
        canonicalize_zero_f32(aabb.mins.y),
    ];
    let aabb_max = [
        canonicalize_zero_f32(aabb.maxs.x),
        canonicalize_zero_f32(aabb.maxs.y),
    ];
    let half_extents = [
        canonicalize_zero_f32((aabb.maxs.x - aabb.mins.x) * 0.5),
        canonicalize_zero_f32((aabb.maxs.y - aabb.mins.y) * 0.5),
    ];
    let aabb_top = aabb_max[1];

    let is_sensor = (flags & ColliderFlags::SENSOR) != 0;
    let active_collision_types = if is_sensor {
        ActiveCollisionTypes2D::default()
            | ActiveCollisionTypes2D::KINEMATIC_FIXED
            | ActiveCollisionTypes2D::KINEMATIC_KINEMATIC
    } else {
        ActiveCollisionTypes2D::default()
    };
    let groups = InteractionGroups2D::new(
        Group2D::from_bits_retain(spec.collision_groups),
        Group2D::from_bits_retain(spec.collision_mask),
    );
    let encoded_entity = encode_entity_user_data(spec.entity.unwrap_or(EntityId::INVALID));

    let template = RapierColliderBuilder2D::new(shape.clone())
        .position(iso)
        .friction(friction)
        .restitution(restitution)
        .sensor(is_sensor)
        .collision_groups(groups)
        .active_collision_types(active_collision_types)
        .active_events(ActiveEvents2D::COLLISION_EVENTS)
        .user_data(encoded_entity)
        .build();

    // Fold pose, entity, flags, materials, groups, and computed AABB into topology digest.
    match spec.entity {
        Some(eid) => {
            hasher.update_bool(true);
            hasher.update_u32(eid.index);
            hasher.update_u32(eid.generation);
        }
        None => hasher.update_bool(false),
    }
    hasher.update_u8(flags);
    hasher.update_f32_canonical(px);
    hasher.update_f32_canonical(py);
    hasher.update_f32_canonical(rotation.cos);
    hasher.update_f32_canonical(rotation.sin);
    hasher.update_f32_canonical(friction);
    hasher.update_f32_canonical(restitution);
    hasher.update_u32(spec.collision_groups);
    hasher.update_u32(spec.collision_mask);
    hasher.update_f32_canonical(aabb_min[0]);
    hasher.update_f32_canonical(aabb_min[1]);
    hasher.update_f32_canonical(aabb_max[0]);
    hasher.update_f32_canonical(aabb_max[1]);

    Ok(StaticColliderEntry2D {
        shape,
        shape_kind,
        entity: spec.entity,
        flags,
        position: [px, py],
        rotation,
        half_extents,
        aabb_min,
        aabb_max,
        aabb_top,
        friction,
        restitution,
        collision_groups: spec.collision_groups,
        collision_mask: spec.collision_mask,
        template,
    })
}

fn hash_custom_shape_2d(shape: &SharedShape2D, hasher: &mut StateHasher) {
    let local_aabb = shape.compute_local_aabb();
    hasher.update_u32(shape.shape_type() as u32);
    hasher.update_f32_canonical(local_aabb.mins.x);
    hasher.update_f32_canonical(local_aabb.mins.y);
    hasher.update_f32_canonical(local_aabb.maxs.x);
    hasher.update_f32_canonical(local_aabb.maxs.y);
    if let Some(trimesh) = shape.as_trimesh() {
        hasher.update_u64(trimesh.vertices().len() as u64);
        for v in trimesh.vertices() {
            hasher.update_f32_canonical(v.x);
            hasher.update_f32_canonical(v.y);
        }
        hasher.update_u64(trimesh.indices().len() as u64);
        for tri in trimesh.indices() {
            hasher.update_u32(tri[0]);
            hasher.update_u32(tri[1]);
            hasher.update_u32(tri[2]);
        }
    } else if let Some(poly) = shape.as_convex_polygon() {
        hasher.update_u64(poly.points().len() as u64);
        for p in poly.points() {
            hasher.update_f32_canonical(p.x);
            hasher.update_f32_canonical(p.y);
        }
    }
}

/// Immutable, `Arc`-shareable frozen-prefix 2D static terrain collider set.
#[derive(Debug)]
pub struct StaticColliderSet2D {
    entries: Vec<StaticColliderEntry2D>,
    static_topology_hash: StateHash,
}

impl Default for StaticColliderSet2D {
    fn default() -> Self {
        Self::empty()
    }
}

impl StaticColliderSet2D {
    /// Creates an empty [`StaticColliderSet2D`] with a deterministic empty topology hash.
    pub fn empty() -> Self {
        StaticColliderSet2DBuilder::new()
            .build()
            .expect("empty StaticColliderSet2DBuilder cannot fail")
    }

    /// Creates an `Arc`-wrapped empty [`StaticColliderSet2D`].
    pub fn empty_arc() -> Arc<Self> {
        Arc::new(Self::empty())
    }

    /// Creates a new [`StaticColliderSet2DBuilder`].
    pub fn builder() -> StaticColliderSet2DBuilder {
        StaticColliderSet2DBuilder::new()
    }

    /// Returns the number of immutable static colliders (`static_count`).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if this static collider set contains zero colliders.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the precomputed 32-byte BLAKE3 topology digest over all static colliders.
    #[inline]
    pub const fn topology_hash(&self) -> StateHash {
        self.static_topology_hash
    }

    /// Looks up a precomputed static collider entry by its frozen-prefix index (`0..len()`).
    #[inline]
    pub fn entry(&self, index: usize) -> Option<&StaticColliderEntry2D> {
        self.entries.get(index)
    }

    /// Returns all immutable static collider entries in frozen-prefix insertion order.
    #[inline]
    pub fn entries(&self) -> &[StaticColliderEntry2D] {
        &self.entries
    }
}

// =============================================================================
// 3D Static Collider Set
// =============================================================================

#[derive(Clone)]
enum ShapeSource3D {
    Cuboid { half_extents: [f32; 3] },
    Ball { radius: f32 },
    CapsuleY { half_height: f32, radius: f32 },
    CapsuleX { half_height: f32, radius: f32 },
    Custom(SharedShape3D),
}

/// Deterministic specification for a single 3D static terrain collider.
#[derive(Clone)]
pub struct StaticColliderSpec3D {
    shape_source: ShapeSource3D,
    /// Optional ECS entity associated with this static collider for collision events.
    pub entity: Option<EntityId>,
    /// World-space 3D translation `[x, y, z]`.
    pub position: [f32; 3],
    /// Unit quaternion orientation `[x, y, z, w]`.
    pub rotation: Quat,
    /// Coulomb friction coefficient (`>= 0.0`).
    pub friction: f32,
    /// Restitution / bounciness coefficient (`>= 0.0`).
    pub restitution: f32,
    /// Collision membership bitmask.
    pub collision_groups: u32,
    /// Collision filter bitmask.
    pub collision_mask: u32,
    /// Bitmask of [`ColliderFlags`] (`ColliderFlags::STATIC` is always enforced).
    pub flags: u8,
}

impl core::fmt::Debug for StaticColliderSpec3D {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StaticColliderSpec3D")
            .field("entity", &self.entity)
            .field("position", &self.position)
            .field("rotation", &self.rotation)
            .field("friction", &self.friction)
            .field("restitution", &self.restitution)
            .field("collision_groups", &self.collision_groups)
            .field("collision_mask", &self.collision_mask)
            .field("flags", &self.flags)
            .finish()
    }
}

impl StaticColliderSpec3D {
    fn new(shape_source: ShapeSource3D, position: Vec3) -> Self {
        Self {
            shape_source,
            entity: None,
            position: [
                canonicalize_zero_f32(position.x),
                canonicalize_zero_f32(position.y),
                canonicalize_zero_f32(position.z),
            ],
            rotation: Quat::IDENTITY,
            friction: 0.5,
            restitution: 0.0,
            collision_groups: u32::MAX,
            collision_mask: u32::MAX,
            flags: ColliderFlags::STATIC,
        }
    }

    /// Creates a 3D static cuboid specification with `half_extents = (hx, hy, hz)`.
    pub fn cuboid(position: Vec3, half_extents: Vec3) -> Self {
        Self::new(
            ShapeSource3D::Cuboid {
                half_extents: [
                    canonicalize_zero_f32(half_extents.x),
                    canonicalize_zero_f32(half_extents.y),
                    canonicalize_zero_f32(half_extents.z),
                ],
            },
            position,
        )
    }

    /// Creates a 3D static sphere (`Ball`) specification with `radius`.
    pub fn ball(position: Vec3, radius: f32) -> Self {
        Self::new(
            ShapeSource3D::Ball {
                radius: canonicalize_zero_f32(radius),
            },
            position,
        )
    }

    /// Creates a 3D static Y-aligned capsule specification with segment `half_height` and `radius`.
    pub fn capsule_y(position: Vec3, half_height: f32, radius: f32) -> Self {
        Self::new(
            ShapeSource3D::CapsuleY {
                half_height: canonicalize_zero_f32(half_height),
                radius: canonicalize_zero_f32(radius),
            },
            position,
        )
    }

    /// Creates a 3D static X-aligned capsule specification with segment `half_height` and `radius`.
    pub fn capsule_x(position: Vec3, half_height: f32, radius: f32) -> Self {
        Self::new(
            ShapeSource3D::CapsuleX {
                half_height: canonicalize_zero_f32(half_height),
                radius: canonicalize_zero_f32(radius),
            },
            position,
        )
    }

    /// Creates a 3D static collider specification from an `Arc`-backed Rapier [`SharedShape3D`].
    pub fn custom_shape(position: Vec3, shape: SharedShape3D) -> Self {
        Self::new(ShapeSource3D::Custom(shape), position)
    }

    /// Associates an optional ECS [`EntityId`] with this static collider.
    pub const fn with_entity(mut self, entity: Option<EntityId>) -> Self {
        self.entity = entity;
        self
    }

    /// Sets the 3D unit quaternion rotation.
    pub const fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Sets the Coulomb friction coefficient.
    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = canonicalize_zero_f32(friction);
        self
    }

    /// Sets the restitution coefficient.
    pub fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = canonicalize_zero_f32(restitution);
        self
    }

    /// Sets the collision membership groups and interaction filter mask.
    pub const fn with_groups(mut self, groups: u32, mask: u32) -> Self {
        self.collision_groups = groups;
        self.collision_mask = mask;
        self
    }

    /// Replaces the [`ColliderFlags`] bitmask (`ColliderFlags::STATIC` is always retained).
    pub const fn with_flags(mut self, flags: u8) -> Self {
        self.flags = flags | ColliderFlags::STATIC;
        self
    }

    /// Marks or clears [`ColliderFlags::SENSOR`].
    pub const fn with_sensor(mut self, is_sensor: bool) -> Self {
        if is_sensor {
            self.flags |= ColliderFlags::SENSOR;
        } else {
            self.flags &= !ColliderFlags::SENSOR;
        }
        self
    }

    /// Marks or clears [`ColliderFlags::ONE_WAY`].
    pub const fn with_one_way(mut self, is_one_way: bool) -> Self {
        if is_one_way {
            self.flags |= ColliderFlags::ONE_WAY;
        } else {
            self.flags &= !ColliderFlags::ONE_WAY;
        }
        self
    }
}

/// Precomputed immutable entry inside a [`StaticColliderSet3D`].
#[derive(Clone, Debug)]
pub struct StaticColliderEntry3D {
    /// `Arc`-backed Rapier 3D shared shape.
    pub shape: SharedShape3D,
    /// Primitive shape discriminant when built from a standard primitive (`None` for custom shapes).
    pub shape_kind: Option<ColliderShapeKind>,
    /// Optional ECS entity identifier encoded into Rapier `user_data`.
    pub entity: Option<EntityId>,
    /// Bitmask of [`ColliderFlags`] (`STATIC` always set, plus optional `SENSOR` / `ONE_WAY`).
    pub flags: u8,
    /// Canonical world-space 3D center `[x, y, z]`.
    pub position: [f32; 3],
    /// Canonical unit quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// World-space AABB half-extents `[hx, hy, hz]` for fast broad queries.
    pub half_extents: [f32; 3],
    /// World-space AABB minimum corner `[min_x, min_y, min_z]`.
    pub aabb_min: [f32; 3],
    /// World-space AABB maximum corner `[max_x, max_y, max_z]`.
    pub aabb_max: [f32; 3],
    /// World-space top surface Y coordinate (`aabb_max[1]`) for fast platform queries.
    pub aabb_top: f32,
    /// Coulomb friction coefficient.
    pub friction: f32,
    /// Restitution coefficient.
    pub restitution: f32,
    /// Collision membership bitmask.
    pub collision_groups: u32,
    /// Collision filter bitmask.
    pub collision_mask: u32,
    template: RapierCollider3D,
}

impl StaticColliderEntry3D {
    /// Returns the prebuilt Rapier 3D [`Collider`](RapierCollider3D) template.
    ///
    /// Cloning this template clones only a refcounted `Arc` pointer (no deep geometry copy)
    /// inside [`SharedShape3D`].
    #[inline]
    pub fn template(&self) -> &RapierCollider3D {
        &self.template
    }

    /// Returns `true` if [`ColliderFlags::SENSOR`] is set on this static entry.
    #[inline]
    pub const fn is_sensor(&self) -> bool {
        (self.flags & ColliderFlags::SENSOR) != 0
    }

    /// Returns `true` if [`ColliderFlags::ONE_WAY`] is set on this static entry.
    #[inline]
    pub const fn is_one_way(&self) -> bool {
        (self.flags & ColliderFlags::ONE_WAY) != 0
    }
}

/// Builder for constructing an immutable [`StaticColliderSet3D`].
#[derive(Clone, Debug, Default)]
pub struct StaticColliderSet3DBuilder {
    specs: Vec<StaticColliderSpec3D>,
}

impl StaticColliderSet3DBuilder {
    /// Creates an empty [`StaticColliderSet3DBuilder`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of queued collider specifications.
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Returns `true` if zero collider specifications have been queued.
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// Appends a solid static 3D cuboid at `position` with `half_extents`.
    pub fn add_cuboid(&mut self, position: Vec3, half_extents: Vec3) -> &mut Self {
        self.specs
            .push(StaticColliderSpec3D::cuboid(position, half_extents));
        self
    }

    /// Appends a solid static 3D sphere (`Ball`) at `position` with `radius`.
    pub fn add_ball(&mut self, position: Vec3, radius: f32) -> &mut Self {
        self.specs
            .push(StaticColliderSpec3D::ball(position, radius));
        self
    }

    /// Appends a solid static 3D Y-aligned capsule at `position`.
    pub fn add_capsule_y(&mut self, position: Vec3, half_height: f32, radius: f32) -> &mut Self {
        self.specs.push(StaticColliderSpec3D::capsule_y(
            position,
            half_height,
            radius,
        ));
        self
    }

    /// Appends a solid static 3D X-aligned capsule at `position`.
    pub fn add_capsule_x(&mut self, position: Vec3, half_height: f32, radius: f32) -> &mut Self {
        self.specs.push(StaticColliderSpec3D::capsule_x(
            position,
            half_height,
            radius,
        ));
        self
    }

    /// Appends a fully customized [`StaticColliderSpec3D`].
    pub fn add_collider(&mut self, spec: StaticColliderSpec3D) -> &mut Self {
        self.specs.push(spec);
        self
    }

    /// Validates all queued specifications, precomputes AABB metadata and Rapier templates, and
    /// computes the canonical 32-byte BLAKE3 topology hash.
    pub fn build(self) -> SimResult<StaticColliderSet3D> {
        let mut entries = Vec::with_capacity(self.specs.len());
        let mut hasher = StateHasher::new();
        hasher.update_bytes(b"tethys.sim.static_collider_set_3d.v1");
        hasher.update_u64(self.specs.len() as u64);

        for spec in self.specs {
            let entry = build_entry_3d(spec, &mut hasher)?;
            entries.push(entry);
        }

        Ok(StaticColliderSet3D {
            entries,
            static_topology_hash: hasher.finish(),
        })
    }

    /// Convenience wrapper around [`Self::build`] returning `Arc<StaticColliderSet3D>`.
    pub fn build_arc(self) -> SimResult<Arc<StaticColliderSet3D>> {
        Ok(Arc::new(self.build()?))
    }
}

fn normalize_unit_quat_algebraic(q: Quat) -> SimResult<[f32; 4]> {
    let q = ensure_unit_quat(q)?;
    let inv_len = 1.0 / (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).sqrt();
    Ok([
        canonicalize_zero_f32(q.x * inv_len),
        canonicalize_zero_f32(q.y * inv_len),
        canonicalize_zero_f32(q.z * inv_len),
        canonicalize_zero_f32(q.w * inv_len),
    ])
}

fn build_entry_3d(
    spec: StaticColliderSpec3D,
    hasher: &mut StateHasher,
) -> SimResult<StaticColliderEntry3D> {
    let pos_vec = ensure_finite_vec3(Vec3::from_array(spec.position), "StaticColliderSpec3D::pos")?;
    let position = [
        canonicalize_zero_f32(pos_vec.x),
        canonicalize_zero_f32(pos_vec.y),
        canonicalize_zero_f32(pos_vec.z),
    ];
    let rotation = normalize_unit_quat_algebraic(spec.rotation)?;
    let (friction, restitution, flags) =
        validate_material_and_flags(spec.friction, spec.restitution, spec.flags)?;

    if let Some(eid) = spec.entity {
        if !eid.is_valid() {
            return Err(SimError::InvalidPhysicsConfig {
                reason: "static collider entity must carry a non-zero generation",
            });
        }
    }

    let (shape, shape_kind) = match &spec.shape_source {
        ShapeSource3D::Cuboid { half_extents } => {
            let hx = canonicalize_zero_f32(ensure_finite_f32(half_extents[0], "cuboid hx")?);
            let hy = canonicalize_zero_f32(ensure_finite_f32(half_extents[1], "cuboid hy")?);
            let hz = canonicalize_zero_f32(ensure_finite_f32(half_extents[2], "cuboid hz")?);
            if hx <= 0.0 || hy <= 0.0 || hz <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "3D cuboid half-extents must be strictly positive",
                });
            }
            hasher.update_u8(0);
            hasher.update_f32_canonical(hx);
            hasher.update_f32_canonical(hy);
            hasher.update_f32_canonical(hz);
            (
                SharedShape3D::cuboid(hx, hy, hz),
                Some(ColliderShapeKind::Cuboid),
            )
        }
        ShapeSource3D::Ball { radius } => {
            let r = canonicalize_zero_f32(ensure_finite_f32(*radius, "ball radius")?);
            if r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "3D ball radius must be strictly positive",
                });
            }
            hasher.update_u8(1);
            hasher.update_f32_canonical(r);
            (SharedShape3D::ball(r), Some(ColliderShapeKind::Ball))
        }
        ShapeSource3D::CapsuleY {
            half_height,
            radius,
        } => {
            let hh = canonicalize_zero_f32(ensure_finite_f32(*half_height, "capsule half_height")?);
            let r = canonicalize_zero_f32(ensure_finite_f32(*radius, "capsule radius")?);
            if hh < 0.0 || r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "3D capsule requires half_height >= 0 and radius > 0",
                });
            }
            hasher.update_u8(2);
            hasher.update_f32_canonical(hh);
            hasher.update_f32_canonical(r);
            (
                SharedShape3D::capsule_y(hh, r),
                Some(ColliderShapeKind::CapsuleY),
            )
        }
        ShapeSource3D::CapsuleX {
            half_height,
            radius,
        } => {
            let hh = canonicalize_zero_f32(ensure_finite_f32(*half_height, "capsule half_height")?);
            let r = canonicalize_zero_f32(ensure_finite_f32(*radius, "capsule radius")?);
            if hh < 0.0 || r <= 0.0 {
                return Err(SimError::InvalidPhysicsConfig {
                    reason: "3D capsule requires half_height >= 0 and radius > 0",
                });
            }
            hasher.update_u8(3);
            hasher.update_f32_canonical(hh);
            hasher.update_f32_canonical(r);
            (
                SharedShape3D::capsule_x(hh, r),
                Some(ColliderShapeKind::CapsuleX),
            )
        }
        ShapeSource3D::Custom(custom) => {
            hasher.update_u8(255);
            hash_custom_shape_3d(custom, hasher);
            (custom.clone(), None)
        }
    };

    let unit_quat = rapier3d::na::UnitQuaternion::new_unchecked(rapier3d::na::Quaternion::new(
        rotation[3],
        rotation[0],
        rotation[1],
        rotation[2],
    ));
    let iso = rapier3d::math::Isometry::from_parts(
        rapier3d::na::Translation3::new(position[0], position[1], position[2]),
        unit_quat,
    );
    let aabb = shape.compute_aabb(&iso);
    let aabb_min = [
        canonicalize_zero_f32(aabb.mins.x),
        canonicalize_zero_f32(aabb.mins.y),
        canonicalize_zero_f32(aabb.mins.z),
    ];
    let aabb_max = [
        canonicalize_zero_f32(aabb.maxs.x),
        canonicalize_zero_f32(aabb.maxs.y),
        canonicalize_zero_f32(aabb.maxs.z),
    ];
    let half_extents = [
        canonicalize_zero_f32((aabb.maxs.x - aabb.mins.x) * 0.5),
        canonicalize_zero_f32((aabb.maxs.y - aabb.mins.y) * 0.5),
        canonicalize_zero_f32((aabb.maxs.z - aabb.mins.z) * 0.5),
    ];
    let aabb_top = aabb_max[1];

    let is_sensor = (flags & ColliderFlags::SENSOR) != 0;
    let active_collision_types = if is_sensor {
        ActiveCollisionTypes3D::default()
            | ActiveCollisionTypes3D::KINEMATIC_FIXED
            | ActiveCollisionTypes3D::KINEMATIC_KINEMATIC
    } else {
        ActiveCollisionTypes3D::default()
    };
    let groups = InteractionGroups3D::new(
        Group3D::from_bits_retain(spec.collision_groups),
        Group3D::from_bits_retain(spec.collision_mask),
    );
    let encoded_entity = encode_entity_user_data(spec.entity.unwrap_or(EntityId::INVALID));

    let template = RapierColliderBuilder3D::new(shape.clone())
        .position(iso)
        .friction(friction)
        .restitution(restitution)
        .sensor(is_sensor)
        .collision_groups(groups)
        .active_collision_types(active_collision_types)
        .active_events(ActiveEvents3D::COLLISION_EVENTS)
        .user_data(encoded_entity)
        .build();

    match spec.entity {
        Some(eid) => {
            hasher.update_bool(true);
            hasher.update_u32(eid.index);
            hasher.update_u32(eid.generation);
        }
        None => hasher.update_bool(false),
    }
    hasher.update_u8(flags);
    for &c in &position {
        hasher.update_f32_canonical(c);
    }
    for &c in &rotation {
        hasher.update_f32_canonical(c);
    }
    hasher.update_f32_canonical(friction);
    hasher.update_f32_canonical(restitution);
    hasher.update_u32(spec.collision_groups);
    hasher.update_u32(spec.collision_mask);
    for &c in &aabb_min {
        hasher.update_f32_canonical(c);
    }
    for &c in &aabb_max {
        hasher.update_f32_canonical(c);
    }

    Ok(StaticColliderEntry3D {
        shape,
        shape_kind,
        entity: spec.entity,
        flags,
        position,
        rotation,
        half_extents,
        aabb_min,
        aabb_max,
        aabb_top,
        friction,
        restitution,
        collision_groups: spec.collision_groups,
        collision_mask: spec.collision_mask,
        template,
    })
}

fn hash_custom_shape_3d(shape: &SharedShape3D, hasher: &mut StateHasher) {
    let local_aabb = shape.compute_local_aabb();
    hasher.update_u32(shape.shape_type() as u32);
    hasher.update_f32_canonical(local_aabb.mins.x);
    hasher.update_f32_canonical(local_aabb.mins.y);
    hasher.update_f32_canonical(local_aabb.mins.z);
    hasher.update_f32_canonical(local_aabb.maxs.x);
    hasher.update_f32_canonical(local_aabb.maxs.y);
    hasher.update_f32_canonical(local_aabb.maxs.z);
    if let Some(trimesh) = shape.as_trimesh() {
        hasher.update_u64(trimesh.vertices().len() as u64);
        for v in trimesh.vertices() {
            hasher.update_f32_canonical(v.x);
            hasher.update_f32_canonical(v.y);
            hasher.update_f32_canonical(v.z);
        }
        hasher.update_u64(trimesh.indices().len() as u64);
        for tri in trimesh.indices() {
            hasher.update_u32(tri[0]);
            hasher.update_u32(tri[1]);
            hasher.update_u32(tri[2]);
        }
    } else if let Some(poly) = shape.as_convex_polyhedron() {
        hasher.update_u64(poly.points().len() as u64);
        for p in poly.points() {
            hasher.update_f32_canonical(p.x);
            hasher.update_f32_canonical(p.y);
            hasher.update_f32_canonical(p.z);
        }
    }
}

/// Immutable, `Arc`-shareable frozen-prefix 3D static terrain collider set.
#[derive(Debug)]
pub struct StaticColliderSet3D {
    entries: Vec<StaticColliderEntry3D>,
    static_topology_hash: StateHash,
}

impl Default for StaticColliderSet3D {
    fn default() -> Self {
        Self::empty()
    }
}

impl StaticColliderSet3D {
    /// Creates an empty [`StaticColliderSet3D`] with a deterministic empty topology hash.
    pub fn empty() -> Self {
        StaticColliderSet3DBuilder::new()
            .build()
            .expect("empty StaticColliderSet3DBuilder cannot fail")
    }

    /// Creates an `Arc`-wrapped empty [`StaticColliderSet3D`].
    pub fn empty_arc() -> Arc<Self> {
        Arc::new(Self::empty())
    }

    /// Creates a new [`StaticColliderSet3DBuilder`].
    pub fn builder() -> StaticColliderSet3DBuilder {
        StaticColliderSet3DBuilder::new()
    }

    /// Returns the number of immutable static colliders (`static_count`).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if this static collider set contains zero colliders.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the precomputed 32-byte BLAKE3 topology digest over all static colliders.
    #[inline]
    pub const fn topology_hash(&self) -> StateHash {
        self.static_topology_hash
    }

    /// Looks up a precomputed static collider entry by its frozen-prefix index (`0..len()`).
    #[inline]
    pub fn entry(&self, index: usize) -> Option<&StaticColliderEntry3D> {
        self.entries.get(index)
    }

    /// Returns all immutable static collider entries in frozen-prefix insertion order.
    #[inline]
    pub fn entries(&self) -> &[StaticColliderEntry3D] {
        &self.entries
    }
}

/// Profile-matched static terrain geometry passed into [`SimWorld`](crate::SimWorld) constructors.
#[derive(Clone, Debug, Default)]
pub enum StaticColliders {
    /// Empty static terrain (automatically creates an empty 2D or 3D static set matching the world profile).
    #[default]
    None,
    /// Shared immutable 2D static terrain set (valid for `Pure2D`, `Side25D`, and `Hd2D`).
    Dim2(Arc<StaticColliderSet2D>),
    /// Shared immutable 3D static terrain set (valid for `Full3D`).
    Dim3(Arc<StaticColliderSet3D>),
}

impl From<Arc<StaticColliderSet2D>> for StaticColliders {
    fn from(set: Arc<StaticColliderSet2D>) -> Self {
        Self::Dim2(set)
    }
}

impl From<StaticColliderSet2D> for StaticColliders {
    fn from(set: StaticColliderSet2D) -> Self {
        Self::Dim2(Arc::new(set))
    }
}

impl From<Arc<StaticColliderSet3D>> for StaticColliders {
    fn from(set: Arc<StaticColliderSet3D>) -> Self {
        Self::Dim3(set)
    }
}

impl From<StaticColliderSet3D> for StaticColliders {
    fn from(set: StaticColliderSet3D) -> Self {
        Self::Dim3(Arc::new(set))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_set_2d_and_3d_precompute_deterministic_topology_hash_and_aabb_top() {
        let e1 = EntityId {
            index: 7,
            generation: 2,
        };
        let mut b1 = StaticColliderSet2D::builder();
        b1.add_cuboid(Vec2::new(0.0, -1.0), Vec2::new(10.0, 0.5))
            .add_one_way_cuboid(Vec2::new(-0.0, 2.0), Vec2::new(3.0, 0.25))
            .add_ball(Vec2::new(4.0, 1.0), 0.5)
            .add_capsule_y(Vec2::new(-4.0, 1.0), 0.5, 0.25)
            .add_capsule_x(Vec2::new(-2.0, 3.0), 0.5, 0.25)
            .add_collider(
                StaticColliderSpec2D::cuboid(Vec2::new(1.0, 5.0), Vec2::new(1.0, 1.0))
                    .with_entity(Some(e1))
                    .with_sensor(true)
                    .with_friction(0.8)
                    .with_restitution(0.2),
            );
        let set_a = b1.build().unwrap();

        let mut b2 = StaticColliderSet2D::builder();
        b2.add_cuboid(Vec2::new(-0.0, -1.0), Vec2::new(10.0, 0.5))
            .add_one_way_cuboid(Vec2::new(0.0, 2.0), Vec2::new(3.0, 0.25))
            .add_ball(Vec2::new(4.0, 1.0), 0.5)
            .add_capsule_y(Vec2::new(-4.0, 1.0), 0.5, 0.25)
            .add_capsule_x(Vec2::new(-2.0, 3.0), 0.5, 0.25)
            .add_collider(
                StaticColliderSpec2D::cuboid(Vec2::new(1.0, 5.0), Vec2::new(1.0, 1.0))
                    .with_entity(Some(e1))
                    .with_sensor(true)
                    .with_friction(0.8)
                    .with_restitution(0.2),
            );
        let set_b = b2.build().unwrap();

        assert_eq!(set_a.len(), 6);
        assert_eq!(set_a.topology_hash(), set_b.topology_hash());

        let one_way = set_a.entry(1).unwrap();
        assert!(one_way.is_one_way());
        assert!(!one_way.is_sensor());
        assert_eq!(one_way.aabb_top, 2.25);
        assert_eq!(one_way.position[0].to_bits(), 0.0_f32.to_bits());

        let sensor = set_a.entry(5).unwrap();
        assert!(sensor.is_sensor());
        assert_eq!(decode_entity_user_data(sensor.template().user_data), e1);

        let mut b3d = StaticColliderSet3D::builder();
        b3d.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 20.0))
            .add_ball(Vec3::new(1.0, 2.0, 3.0), 1.0)
            .add_capsule_y(Vec3::new(-1.0, 1.0, 0.0), 0.5, 0.25)
            .add_capsule_x(Vec3::new(2.0, 1.0, 0.0), 0.5, 0.25);
        let set_3d = b3d.build().unwrap();
        assert_eq!(set_3d.len(), 4);
        assert_eq!(set_3d.entry(0).unwrap().aabb_top, 0.0);
        assert_ne!(
            set_3d.topology_hash(),
            StaticColliderSet3D::empty().topology_hash()
        );
    }
}
