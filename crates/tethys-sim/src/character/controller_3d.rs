//! Deterministic 3D kinematic character controller (`WorldProfile::Full3D`).
//!
//! Operates strictly against the frozen start-of-step `QueryPipeline` with deterministic
//! `(canonical_f32_bits(dist), handle.into_raw_parts())` tie-breaking, zero transcendental
//! `libm` calls, wall-safe coplanar floor seam suppression, stair stepping (`step_height` +
//! `step_min_width` + headroom validation), and downhill `snap_to_ground`.

use rapier3d::dynamics::RigidBodyHandle;
use rapier3d::geometry::{BoundingVolume, ColliderHandle, Group, InteractionGroups, SharedShape};
use rapier3d::math::Isometry;
use rapier3d::na::{Translation3, UnitQuaternion, Vector3};
use rapier3d::parry::query::{ShapeCastOptions, cast_shapes};
use tethys_core::math::{Vec3, canonical_f32_bits, canonicalize_zero_f32};
use tethys_ecs::EntityId;

use crate::character::{
    CEILING_NORMAL_COS, FLAT_GROUND_COS, MAX_SLIDE_ITERS, MIN_CONTACT_SKIN, STEEP_SLOPE_MIN_UP_COS,
};
use crate::components::{
    CharacterCollisionEvent, CharacterController3D, CharacterController3DFlags, Collider,
    ColliderFlags,
};
use crate::physics::backend_3d::{PhysicsBackend3D, build_shared_shape_3d, collider_offset_iso_3d};
use crate::physics::static_set::decode_entity_user_data;

const MAX_GHOST_RETRIES: usize = 6;
const MAX_DYNAMIC_PUSH_EVENTS: usize = 8;

/// Deterministic output of solving a single 3D character controller tick against a frozen
/// start-of-step [`PhysicsBackend3D`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CharacterMoveResult3D {
    /// Target world-space 3D entity position after sweep-and-slide, stepping, and ground snap.
    pub target_pos: Vec3,
    /// Updated canonical [`CharacterController3D`] component state.
    pub controller: CharacterController3D,
}

#[derive(Copy, Clone, Debug)]
struct CastHit3D {
    handle: ColliderHandle,
    dist: f32,
    normal: Vec3,
    witness: Vec3,
    aabb_top: f32,
    other_entity: EntityId,
}

#[derive(Copy, Clone)]
struct CastContext3D<'a> {
    backend: &'a PhysicsBackend3D,
    shape: &'a dyn rapier3d::geometry::Shape,
    self_collider: Option<ColliderHandle>,
    self_body: Option<RigidBodyHandle>,
    char_groups: InteractionGroups,
    max_slope_climb_cos: f32,
    allow_push_dynamic: bool,
}

#[inline]
fn normalize_vec3_algebraic(x: f32, y: f32, z: f32) -> Option<Vec3> {
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }
    let len_sq = x * x + y * y + z * z;
    if len_sq <= 1.0e-12 {
        return None;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    let nx = x * inv_len;
    let ny = y * inv_len;
    let nz = z * inv_len;
    // Snap near-cardinal GJK face noise (< 0.25 deg) to exact unit cardinal axes so flat floors
    // and axis-aligned walls never induce ULP drift or re-trigger zero-TOI grazing contacts.
    const CARDINAL_SNAP_COS: f32 = 1.0 - 1.0e-5;
    if ny.abs() >= CARDINAL_SNAP_COS {
        return Some(Vec3::new(0.0, if ny >= 0.0 { 1.0 } else { -1.0 }, 0.0));
    }
    if nx.abs() >= CARDINAL_SNAP_COS {
        return Some(Vec3::new(if nx >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0));
    }
    if nz.abs() >= CARDINAL_SNAP_COS {
        return Some(Vec3::new(0.0, 0.0, if nz >= 0.0 { 1.0 } else { -1.0 }));
    }
    Some(Vec3::new(
        canonicalize_zero_f32(nx),
        canonicalize_zero_f32(ny),
        canonicalize_zero_f32(nz),
    ))
}

#[inline]
fn handle_in_slice(slice: &[ColliderHandle], handle: ColliderHandle) -> bool {
    slice.contains(&handle)
}

#[inline]
fn collider_entity_3d(backend: &PhysicsBackend3D, handle: ColliderHandle) -> EntityId {
    if let Some(entry) = backend.static_entry_of_collider(handle) {
        return entry.entity.unwrap_or(EntityId::INVALID);
    }
    if let Some(co) = backend.colliders().get(handle) {
        return decode_entity_user_data(co.user_data);
    }
    EntityId::INVALID
}

#[inline]
fn collider_aabb_top_3d(
    backend: &PhysicsBackend3D,
    handle: ColliderHandle,
    co: &rapier3d::geometry::Collider,
) -> f32 {
    if let Some(entry) = backend.static_entry_of_collider(handle) {
        entry.aabb_top
    } else {
        co.compute_aabb().maxs.y
    }
}

#[allow(clippy::too_many_arguments)]
fn cast_world_3d(
    ctx: &CastContext3D<'_>,
    start_iso: &Isometry<f32>,
    displacement: Vec3,
    target_distance: f32,
    stop_at_penetration: bool,
    suppressed_seams: &[ColliderHandle],
    candidates_scratch: &mut Vec<ColliderHandle>,
    mut on_dynamic_push: Option<&mut dyn FnMut(CastHit3D)>,
) -> Option<CastHit3D> {
    let dist_sq = displacement.length_squared();
    if !dist_sq.is_finite() || dist_sq <= 1.0e-12 {
        return None;
    }
    let dist = dist_sq.sqrt();
    let inv_dist = 1.0 / dist;
    let dir = Vector3::new(
        displacement.x * inv_dist,
        displacement.y * inv_dist,
        displacement.z * inv_dist,
    );

    let aabb0 = ctx.shape.compute_aabb(start_iso);
    let end_iso = Isometry::from_parts(
        Translation3::new(
            start_iso.translation.vector.x + displacement.x,
            start_iso.translation.vector.y + displacement.y,
            start_iso.translation.vector.z + displacement.z,
        ),
        start_iso.rotation,
    );
    let aabb1 = ctx.shape.compute_aabb(&end_iso);
    let swept_aabb = aabb0.merged(&aabb1).loosened(target_distance + 1.0e-3);

    candidates_scratch.clear();
    ctx.backend
        .query_pipeline()
        .colliders_with_aabb_intersecting_aabb(&swept_aabb, |handle| {
            candidates_scratch.push(*handle);
            true
        });
    candidates_scratch.sort_unstable_by_key(|h| h.into_raw_parts());
    candidates_scratch.dedup();

    let options = ShapeCastOptions {
        max_time_of_impact: dist,
        target_distance,
        stop_at_penetration,
        compute_impact_geometry_on_penetration: true,
    };
    let zero_vel = Vector3::zeros();
    let colliders = ctx.backend.colliders();
    let rigid_bodies = ctx.backend.rigid_bodies();

    let mut best: Option<CastHit3D> = None;
    let mut best_key: (u32, (u32, u32)) = (u32::MAX, (u32::MAX, u32::MAX));

    for &handle in candidates_scratch.iter() {
        if ctx.self_collider == Some(handle) {
            continue;
        }
        let Some(co) = colliders.get(handle) else {
            continue;
        };
        if ctx.self_body.is_some() && co.parent() == ctx.self_body {
            continue;
        }
        if !co.is_enabled() {
            continue;
        }
        let flags = ctx.backend.collider_flags_of(handle);
        if co.is_sensor() || (flags & ColliderFlags::SENSOR) != 0 {
            continue;
        }
        if !ctx.char_groups.test(co.collision_groups()) {
            continue;
        }

        let Ok(Some(hit)) = cast_shapes(
            co.position(),
            &zero_vel,
            co.shape(),
            start_iso,
            &dir,
            ctx.shape,
            options,
        ) else {
            continue;
        };

        let raw_normal = (co.position() * hit.normal1).into_inner();
        let Some(normal) = normalize_vec3_algebraic(raw_normal.x, raw_normal.y, raw_normal.z)
        else {
            continue;
        };

        // Discard parallel/grazing zero-TOI contacts when sliding along a surface.
        if !stop_at_penetration && hit.time_of_impact <= 1.0e-5 {
            let normal_dot_dir = normal.x * dir.x + normal.y * dir.y + normal.z * dir.z;
            if normal_dot_dir >= -1.0e-3 {
                continue;
            }
        }

        if handle_in_slice(suppressed_seams, handle)
            && normal.y < ctx.max_slope_climb_cos
            && (normal.x * displacement.x + normal.z * displacement.z) < -1.0e-4
        {
            continue;
        }

        let hit_dist = canonicalize_zero_f32(hit.time_of_impact.clamp(0.0, dist));
        let raw_witness = co.position() * hit.witness1;
        let witness = Vec3::new(
            canonicalize_zero_f32(raw_witness.x),
            canonicalize_zero_f32(raw_witness.y),
            canonicalize_zero_f32(raw_witness.z),
        );
        let aabb_top = collider_aabb_top_3d(ctx.backend, handle, co);
        let other_entity = collider_entity_3d(ctx.backend, handle);

        let candidate_hit = CastHit3D {
            handle,
            dist: hit_dist,
            normal,
            witness,
            aabb_top,
            other_entity,
        };

        if ctx.allow_push_dynamic {
            let other_is_dynamic = co
                .parent()
                .and_then(|bh| rigid_bodies.get(bh))
                .is_some_and(|rb| rb.is_dynamic());
            if other_is_dynamic && normal.y < ctx.max_slope_climb_cos {
                if let Some(cb) = on_dynamic_push.as_deref_mut() {
                    cb(candidate_hit);
                }
                continue;
            }
        }

        let key = (canonical_f32_bits(hit_dist), handle.into_raw_parts());
        if key < best_key {
            best_key = key;
            best = Some(candidate_hit);
        }
    }

    best
}

/// Solves a single deterministic 3D kinematic character tick against the frozen start-of-step
/// `QueryPipeline` inside `backend`.
///
/// The caller's `ctrl.desired_translation` is preserved untouched; only runtime output fields
/// (`velocity`, `ground_normal`, and status `flags`) are updated in the returned
/// [`CharacterMoveResult3D`].
#[allow(clippy::too_many_arguments)]
pub fn solve_character_move_3d(
    backend: &PhysicsBackend3D,
    entity: EntityId,
    start_entity_pos: Vec3,
    entity_rot: UnitQuaternion<f32>,
    collider: &Collider,
    ctrl: &CharacterController3D,
    dt: f32,
    has_kinematic_body: bool,
    candidates_scratch: &mut Vec<ColliderHandle>,
    probe_candidates_scratch: &mut Vec<ColliderHandle>,
    events_out: &mut Vec<CharacterCollisionEvent>,
) -> CharacterMoveResult3D {
    let contact_skin = ctrl.contact_skin.max(MIN_CONTACT_SKIN);
    let self_collider = backend.collider_handle_of(entity);
    let self_body = backend.body_handle_of(entity);

    let shape: SharedShape = self_collider
        .and_then(|h| backend.colliders().get(h))
        .map(|co| co.shared_shape().clone())
        .unwrap_or_else(|| {
            build_shared_shape_3d(collider)
                .expect("validated Collider must produce a valid 3D SharedShape")
        });

    let offset_iso = collider_offset_iso_3d(collider);
    let make_shape_iso = |entity_pos: Vec3| -> Isometry<f32> {
        let base_iso = Isometry::from_parts(
            Translation3::new(entity_pos.x, entity_pos.y, entity_pos.z),
            entity_rot,
        );
        base_iso * offset_iso
    };

    let char_groups = InteractionGroups::new(
        Group::from_bits_retain(collider.collision_groups),
        Group::from_bits_retain(collider.collision_mask),
    );

    let start_iso = make_shape_iso(start_entity_pos);
    let start_aabb = shape.compute_aabb(&start_iso);
    let shape_bottom_offset = start_aabb.mins.y - start_entity_pos.y;

    let desired = Vec3::new(
        canonicalize_zero_f32(ctrl.desired_translation[0]),
        canonicalize_zero_f32(ctrl.desired_translation[1]),
        canonicalize_zero_f32(ctrl.desired_translation[2]),
    );
    let desired_len = desired.length();

    let was_grounded = ctrl.is_grounded();
    let step_enabled = ctrl.step_enabled();
    let snap_enabled = ctrl.snap_to_ground();

    let ctx = CastContext3D {
        backend,
        shape: shape.as_ref(),
        self_collider,
        self_body,
        char_groups,
        max_slope_climb_cos: ctrl.max_slope_climb_cos,
        allow_push_dynamic: has_kinematic_body,
    };

    let mut cur_pos = start_entity_pos;
    let mut remaining = desired;
    let mut traveled_dist = 0.0f32;

    let mut grounded = false;
    let mut on_slope = false;
    let mut sliding_down_slope = false;
    let mut hit_ceiling = false;
    let mut ground_normal = Vec3::Y;

    let mut suppressed_seams = [ColliderHandle::invalid(); MAX_GHOST_RETRIES];
    let mut suppressed_count = 0usize;
    let mut ghost_retries = 0usize;

    let mut pushed_dynamics = [ColliderHandle::invalid(); MAX_DYNAMIC_PUSH_EVENTS];
    let mut pushed_count = 0usize;

    let mut prev_slide_normal: Option<Vec3> = None;

    let mut iter = 0usize;
    while iter < MAX_SLIDE_ITERS {
        let rem_len_sq = remaining.length_squared();
        if rem_len_sq <= 1.0e-10 {
            break;
        }
        let rem_len = rem_len_sq.sqrt();
        let rem_dir = remaining * (1.0 / rem_len);
        let cur_iso = make_shape_iso(cur_pos);

        let mut pass_dyn_hits: [Option<CastHit3D>; MAX_DYNAMIC_PUSH_EVENTS] =
            [None; MAX_DYNAMIC_PUSH_EVENTS];
        let mut pass_dyn_count = 0usize;

        let mut on_dyn = |dyn_hit: CastHit3D| {
            if pass_dyn_count < MAX_DYNAMIC_PUSH_EVENTS
                && !handle_in_slice(&pushed_dynamics[..pushed_count], dyn_hit.handle)
                && !pass_dyn_hits[..pass_dyn_count]
                    .iter()
                    .flatten()
                    .any(|h| h.handle == dyn_hit.handle)
            {
                pass_dyn_hits[pass_dyn_count] = Some(dyn_hit);
                pass_dyn_count += 1;
            }
        };

        let emit_staged_dynamic_hits =
            |pass_hits: &[Option<CastHit3D>],
             blocking_toi: f32,
             blocking_dist: f32,
             traveled_before_hit: f32,
             pushed_dynamics: &mut [ColliderHandle; MAX_DYNAMIC_PUSH_EVENTS],
             pushed_count: &mut usize,
             events_out: &mut Vec<CharacterCollisionEvent>| {
                for dyn_hit in pass_hits.iter().flatten() {
                    if dyn_hit.dist > blocking_dist {
                        continue;
                    }
                    let dyn_toi = if desired_len > 1.0e-6 {
                        ((traveled_before_hit + dyn_hit.dist) / desired_len).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    if dyn_toi <= blocking_toi
                        && *pushed_count < MAX_DYNAMIC_PUSH_EVENTS
                        && !handle_in_slice(&pushed_dynamics[..*pushed_count], dyn_hit.handle)
                    {
                        pushed_dynamics[*pushed_count] = dyn_hit.handle;
                        *pushed_count += 1;
                        events_out.push(CharacterCollisionEvent::canonical(
                            entity,
                            dyn_hit.other_entity,
                            dyn_hit.normal.to_array(),
                            dyn_toi,
                            0,
                        ));
                    }
                }
            };

        let Some(hit) = cast_world_3d(
            &ctx,
            &cur_iso,
            remaining,
            contact_skin,
            false,
            &suppressed_seams[..suppressed_count],
            candidates_scratch,
            Some(&mut on_dyn),
        ) else {
            emit_staged_dynamic_hits(
                &pass_dyn_hits[..pass_dyn_count],
                1.0,
                f32::INFINITY,
                traveled_dist,
                &mut pushed_dynamics,
                &mut pushed_count,
                events_out,
            );
            cur_pos += remaining;
            break;
        };

        let normal = hit.normal;
        let rem_horiz = Vec3::new(remaining.x, 0.0, remaining.z);
        let rem_horiz_len_sq = rem_horiz.length_squared();

        // ---------------------------------------------------------------------
        // Wall-Safe Coplanar Floor Seam Suppression
        // ---------------------------------------------------------------------
        if rem_horiz_len_sq > 1.0e-10
            && normal.y < ctrl.max_slope_climb_cos
            && normal.y > CEILING_NORMAL_COS
            && (normal.x * remaining.x + normal.z * remaining.z) < -1.0e-4
            && ghost_retries < MAX_GHOST_RETRIES
        {
            let impact_bottom_y = cur_pos.y + rem_dir.y * hit.dist + shape_bottom_offset;
            let witness_near_bottom = hit.witness.y <= impact_bottom_y + 2.5 * contact_skin;
            let collider_is_floor_level = hit.aabb_top <= impact_bottom_y + 2.0 * contact_skin;

            if witness_near_bottom && collider_is_floor_level {
                let rem_horiz_len = rem_horiz_len_sq.sqrt();
                let horiz_dir = rem_horiz * (1.0 / rem_horiz_len);
                let lifted_iso = make_shape_iso(cur_pos + Vec3::Y * (2.0 * contact_skin));
                let probe_len = rem_horiz_len.max(contact_skin * 4.0);
                let lifted_hit = cast_world_3d(
                    &ctx,
                    &lifted_iso,
                    horiz_dir * probe_len,
                    contact_skin,
                    false,
                    &[],
                    probe_candidates_scratch,
                    None,
                );
                let hx = rem_dir.x * hit.dist;
                let hz = rem_dir.z * hit.dist;
                let hit_horiz_dist = (hx * hx + hz * hz).sqrt();
                let unobstructed = match lifted_hit {
                    None => true,
                    Some(lh) => lh.dist > hit_horiz_dist + contact_skin * 2.0,
                };
                if unobstructed {
                    if suppressed_count < MAX_GHOST_RETRIES
                        && !handle_in_slice(&suppressed_seams[..suppressed_count], hit.handle)
                    {
                        suppressed_seams[suppressed_count] = hit.handle;
                        suppressed_count += 1;
                    }
                    ghost_retries += 1;
                    continue;
                }
            }
        }

        let traveled_before_hit = traveled_dist;
        // Advance cleanly up to contact (target_distance preserves contact_skin).
        let advance = rem_dir * hit.dist;
        cur_pos += advance;
        traveled_dist += hit.dist;
        remaining -= advance;

        // Classify contact using strictly libm-free dot product with Vec3::Y.
        let cos_angle = normal.y;
        let mut contact_flags = CharacterController3DFlags::NONE;
        if cos_angle >= ctrl.max_slope_climb_cos {
            grounded = true;
            ground_normal = normal;
            contact_flags |= CharacterController3DFlags::GROUNDED;
            if cos_angle < FLAT_GROUND_COS {
                on_slope = true;
                contact_flags |= CharacterController3DFlags::ON_SLOPE;
            }
        } else if cos_angle > STEEP_SLOPE_MIN_UP_COS && cos_angle < ctrl.min_slope_slide_cos {
            sliding_down_slope = true;
            contact_flags |= CharacterController3DFlags::SLIDING_DOWN_SLOPE;
        } else if cos_angle <= CEILING_NORMAL_COS {
            hit_ceiling = true;
            contact_flags |= CharacterController3DFlags::HIT_CEILING;
        }

        let toi = if desired_len > 1.0e-6 {
            (traveled_dist / desired_len).clamp(0.0, 1.0)
        } else {
            0.0
        };
        emit_staged_dynamic_hits(
            &pass_dyn_hits[..pass_dyn_count],
            toi,
            hit.dist,
            traveled_before_hit,
            &mut pushed_dynamics,
            &mut pushed_count,
            events_out,
        );
        events_out.push(CharacterCollisionEvent::canonical(
            entity,
            hit.other_entity,
            normal.to_array(),
            toi,
            contact_flags,
        ));

        // ---------------------------------------------------------------------
        // Step-Height Climbing (`STEP_ENABLED`)
        // ---------------------------------------------------------------------
        let post_horiz = Vec3::new(remaining.x, 0.0, remaining.z);
        let post_horiz_len_sq = post_horiz.length_squared();
        if step_enabled
            && ctrl.step_height > 0.0
            && (was_grounded || grounded)
            && post_horiz_len_sq > 1.0e-10
            && cos_angle < ctrl.max_slope_climb_cos
            && cos_angle > CEILING_NORMAL_COS
        {
            if let Some((stepped_pos, top_normal, consumed_horiz, horiz_dir)) = try_step_up_3d(
                &ctx,
                &make_shape_iso,
                cur_pos,
                post_horiz,
                ctrl.step_height,
                ctrl.step_min_width,
                contact_skin,
                probe_candidates_scratch,
            ) {
                cur_pos = stepped_pos;
                grounded = true;
                ground_normal = top_normal;
                if top_normal.y < FLAT_GROUND_COS {
                    on_slope = true;
                }
                let post_horiz_len = post_horiz_len_sq.sqrt();
                let rem_horiz_after = (post_horiz_len - consumed_horiz).max(0.0);
                remaining = horiz_dir * rem_horiz_after + Vec3::Y * remaining.y.max(0.0);
                prev_slide_normal = Some(top_normal);
                iter += 1;
                continue;
            }
        }

        // ---------------------------------------------------------------------
        // Libm-Free 3D Slope Slide Projection + Crease Clamping
        // ---------------------------------------------------------------------
        let mut next_rem = if cos_angle >= ctrl.max_slope_climb_cos {
            if remaining.y <= 0.0 {
                if post_horiz_len_sq <= 1.0e-12 || normal.y <= 1.0e-6 {
                    Vec3::ZERO
                } else {
                    let post_horiz_len = post_horiz_len_sq.sqrt();
                    let slope_y = -(normal.x * post_horiz.x + normal.z * post_horiz.z) / normal.y;
                    let tangent = Vec3::new(post_horiz.x, slope_y, post_horiz.z);
                    let tangent_len = tangent.length();
                    if tangent_len > 1.0e-7 {
                        tangent * (post_horiz_len / tangent_len)
                    } else {
                        Vec3::ZERO
                    }
                }
            } else {
                let vn = remaining.dot(normal);
                if vn < 0.0 {
                    remaining - normal * vn
                } else {
                    remaining
                }
            }
        } else if cos_angle > STEEP_SLOPE_MIN_UP_COS {
            // Non-walkable steep slope: block uphill climb while permitting sideways & downhill slide.
            if desired.y <= 0.0 {
                let horiz_n_sq = normal.x * normal.x + normal.z * normal.z;
                let horiz_slide = if horiz_n_sq > 1.0e-12 {
                    let inv_hn = 1.0 / horiz_n_sq.sqrt();
                    let hn = Vec3::new(normal.x * inv_hn, 0.0, normal.z * inv_hn);
                    let push = post_horiz.dot(hn);
                    if push < 0.0 {
                        post_horiz - hn * push
                    } else {
                        post_horiz
                    }
                } else {
                    Vec3::ZERO
                };
                let down_slide = if remaining.y < 0.0 {
                    let down = Vec3::new(0.0, remaining.y, 0.0);
                    let vn = down.dot(normal);
                    if vn < 0.0 { down - normal * vn } else { down }
                } else {
                    Vec3::ZERO
                };
                horiz_slide + down_slide
            } else {
                let vn = remaining.dot(normal);
                if vn < 0.0 {
                    remaining - normal * vn
                } else {
                    remaining
                }
            }
        } else {
            // Wall or ceiling: standard plane projection.
            let vn = remaining.dot(normal);
            if vn < 0.0 {
                remaining - normal * vn
            } else {
                remaining
            }
        };

        // 3D crease clamp: if sliding back into previous blocking plane, project onto crease line.
        if let Some(prev_n) = prev_slide_normal {
            if next_rem.dot(prev_n) < -1.0e-4 {
                let crease = prev_n.cross(normal);
                let crease_len_sq = crease.length_squared();
                if crease_len_sq > 1.0e-8 {
                    let crease_dir = crease * (1.0 / crease_len_sq.sqrt());
                    let projected = crease_dir * remaining.dot(crease_dir);
                    if desired.y <= 0.0
                        && projected.y > 1.0e-5
                        && cos_angle < ctrl.max_slope_climb_cos
                    {
                        next_rem = Vec3::ZERO;
                    } else {
                        next_rem = projected;
                    }
                } else {
                    next_rem = Vec3::ZERO;
                }
            }
        }

        prev_slide_normal = Some(normal);
        remaining = next_rem;
        iter += 1;
    }

    // -------------------------------------------------------------------------
    // Ground Presence Probe & Snap-to-Ground (`SNAP_TO_GROUND`)
    // -------------------------------------------------------------------------
    if !grounded && desired.y <= 0.0 {
        let cur_iso = make_shape_iso(cur_pos);
        // 1. Zero-displacement ground probe.
        let probe_dist = contact_skin * 0.5;
        let probe_hit = cast_world_3d(
            &ctx,
            &cur_iso,
            Vec3::new(0.0, -probe_dist, 0.0),
            contact_skin,
            true,
            &[],
            probe_candidates_scratch,
            None,
        );
        if let Some(gh) = probe_hit {
            if gh.normal.y >= ctrl.max_slope_climb_cos {
                grounded = true;
                ground_normal = gh.normal;
                if gh.normal.y < FLAT_GROUND_COS {
                    on_slope = true;
                }
            } else if gh.normal.y > STEEP_SLOPE_MIN_UP_COS && gh.normal.y < ctrl.min_slope_slide_cos
            {
                sliding_down_slope = true;
            }
        }

        // 2. Downhill snap-to-ground.
        if !grounded && snap_enabled && was_grounded && ctrl.snap_to_ground_dist > 0.0 {
            let snap_hit = cast_world_3d(
                &ctx,
                &cur_iso,
                Vec3::new(0.0, -ctrl.snap_to_ground_dist, 0.0),
                contact_skin,
                false,
                &[],
                probe_candidates_scratch,
                None,
            );
            if let Some(sh) = snap_hit {
                if sh.normal.y >= ctrl.max_slope_climb_cos {
                    cur_pos.y -= sh.dist;
                    grounded = true;
                    ground_normal = sh.normal;
                    if sh.normal.y < FLAT_GROUND_COS {
                        on_slope = true;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Update Controller Output State
    // -------------------------------------------------------------------------
    let mut updated = *ctrl;
    let preserved_mask =
        CharacterController3DFlags::STEP_ENABLED | CharacterController3DFlags::SNAP_TO_GROUND;
    let mut new_flags = ctrl.flags & preserved_mask;
    if grounded {
        new_flags |= CharacterController3DFlags::GROUNDED;
    }
    if on_slope {
        new_flags |= CharacterController3DFlags::ON_SLOPE;
    }
    if sliding_down_slope {
        new_flags |= CharacterController3DFlags::SLIDING_DOWN_SLOPE;
    }
    if hit_ceiling {
        new_flags |= CharacterController3DFlags::HIT_CEILING;
    }

    let target_pos = Vec3::new(
        canonicalize_zero_f32(cur_pos.x),
        canonicalize_zero_f32(cur_pos.y),
        canonicalize_zero_f32(cur_pos.z),
    );
    let effective_disp = target_pos - start_entity_pos;
    let vel = if dt > 0.0 && dt.is_finite() {
        let inv_dt = 1.0 / dt;
        Vec3::new(
            canonicalize_zero_f32(effective_disp.x * inv_dt),
            canonicalize_zero_f32(effective_disp.y * inv_dt),
            canonicalize_zero_f32(effective_disp.z * inv_dt),
        )
    } else {
        Vec3::ZERO
    };

    updated.set_velocity(vel);
    updated.set_ground_normal(ground_normal);
    updated.flags = new_flags;
    updated.canonicalize();

    CharacterMoveResult3D {
        target_pos,
        controller: updated,
    }
}

#[allow(clippy::too_many_arguments)]
fn try_step_up_3d(
    ctx: &CastContext3D<'_>,
    make_shape_iso: &impl Fn(Vec3) -> Isometry<f32>,
    cur_pos: Vec3,
    remaining_horiz: Vec3,
    step_height: f32,
    step_min_width: f32,
    contact_skin: f32,
    probe_candidates: &mut Vec<ColliderHandle>,
) -> Option<(Vec3, Vec3, f32, Vec3)> {
    let rem_horiz_len = remaining_horiz.length();
    if rem_horiz_len <= 1.0e-6 {
        return None;
    }
    let horiz_dir = remaining_horiz * (1.0 / rem_horiz_len);

    // 1. Verify vertical headroom by casting upward up to `step_height`.
    let cur_iso = make_shape_iso(cur_pos);
    let up_hit = cast_world_3d(
        ctx,
        &cur_iso,
        Vec3::Y * step_height,
        contact_skin,
        false,
        &[],
        probe_candidates,
        None,
    );
    let step_lift = up_hit.map_or(step_height, |h| h.dist);
    if step_lift <= contact_skin {
        return None;
    }

    // 2. From lifted position, cast horizontally requiring clearance >= `step_min_width`.
    let lifted_pos = cur_pos + Vec3::Y * step_lift;
    let lifted_iso = make_shape_iso(lifted_pos);
    let req_width = step_min_width.max(contact_skin);
    let probe_dist = rem_horiz_len.max(req_width);
    let horiz_hit = cast_world_3d(
        ctx,
        &lifted_iso,
        horiz_dir * probe_dist,
        contact_skin,
        false,
        &[],
        probe_candidates,
        None,
    );
    let clear_dist = horiz_hit.map_or(probe_dist, |h| h.dist);
    if clear_dist < req_width {
        return None;
    }

    // 3. Cast downward from stepped-forward pose to locate the walkable step top surface.
    let step_forward = rem_horiz_len.max(contact_skin * 2.0).min(clear_dist);
    let stepped_top_pos = lifted_pos + horiz_dir * step_forward;
    let stepped_top_iso = make_shape_iso(stepped_top_pos);
    let down_hit = cast_world_3d(
        ctx,
        &stepped_top_iso,
        Vec3::new(0.0, -(step_lift + contact_skin * 2.0), 0.0),
        contact_skin,
        false,
        &[],
        probe_candidates,
        None,
    )?;

    // 4. Require walkable top normal and step rise <= step_height.
    if down_hit.normal.y < ctx.max_slope_climb_cos {
        return None;
    }
    let final_y = stepped_top_pos.y - down_hit.dist;
    let delta_y = final_y - cur_pos.y;
    if delta_y <= 1.0e-4 || delta_y > step_height + 1.0e-3 {
        return None;
    }

    Some((
        Vec3::new(stepped_top_pos.x, final_y, stepped_top_pos.z),
        down_hit.normal,
        step_forward,
        horiz_dir,
    ))
}

#[cfg(test)]
mod tests {
    use tethys_core::math::Quat;
    use tethys_ecs::World;

    use super::*;
    use crate::components::{
        RigidBody, RigidBodyFlags, SimClock, Transform3D, WorldProfileConfig, register_sim_defaults,
    };
    use crate::hierarchy::HierarchyCache;
    use crate::physics::{StaticColliderSet3D, StaticColliderSpec3D};

    const DT: f32 = 1.0 / 60.0;

    fn make_world_3d() -> World {
        let mut world = World::new();
        register_sim_defaults(
            &mut world,
            SimClock::HZ_60,
            WorldProfileConfig::full_3d().with_gravity([0.0, 0.0, 0.0]),
        )
        .unwrap();
        world.seal().unwrap();
        world
    }

    fn spawn_kinematic_char_3d(
        world: &mut World,
        pos: Vec3,
        collider: Collider,
        ctrl: CharacterController3D,
    ) -> EntityId {
        let e = world.spawn();
        world.insert(e, Transform3D::from_translation(pos)).unwrap();
        world.insert(e, RigidBody::kinematic_position()).unwrap();
        world.insert(e, collider).unwrap();
        world.insert(e, ctrl).unwrap();
        e
    }

    #[test]
    fn stair_climbing_tread_width_headroom_and_downhill_snap_to_ground() {
        let mut builder = StaticColliderSet3D::builder();
        // Base floor at y_top = 0.0
        builder.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 0.5, 20.0));
        // 1. Valid 3-step staircase along +X at z = 0:
        //    Each step rise = 0.25m (<= step_height 0.35), tread depth = 0.6m (>= step_min_width 0.25).
        builder.add_cuboid(Vec3::new(1.3, 0.125, 0.0), Vec3::new(0.3, 0.125, 1.5)); // x in [1.0..1.6], top 0.25
        builder.add_cuboid(Vec3::new(1.9, 0.25, 0.0), Vec3::new(0.3, 0.25, 1.5)); // x in [1.6..2.2], top 0.50
        builder.add_cuboid(Vec3::new(2.8, 0.375, 0.0), Vec3::new(0.6, 0.375, 1.5)); // x in [2.2..3.4], top 0.75

        // 2. Narrow step sliver at z = 5.0: rise = 0.25m, tread width = 0.10m (< step_min_width 0.25),
        //    backed immediately by a tall wall at x = 1.10!
        builder.add_cuboid(Vec3::new(1.05, 0.125, 5.0), Vec3::new(0.05, 0.125, 1.0)); // x in [1.0..1.1]
        builder.add_cuboid(Vec3::new(1.6, 1.5, 5.0), Vec3::new(0.5, 1.5, 1.0)); // wall at x = 1.1

        // 3. Low-ceiling blocked step at z = -5.0: step rise = 0.25m at x = 1.0, ceiling bottom at y = 1.10
        //    (character capsule total height = 1.0m, standing at y_top = 1.01 -> only 0.09m headroom!).
        builder.add_cuboid(Vec3::new(1.5, 0.125, -5.0), Vec3::new(0.5, 0.125, 1.0));
        builder.add_cuboid(Vec3::new(1.0, 1.6, -5.0), Vec3::new(2.0, 0.5, 1.0)); // ceiling bottom at y = 1.1

        // 4. Downhill ramp at z = 10.0: tilted down along +X (~22° slope, cos ≈ 0.927 > 0.7071).
        //    Quaternion for -22° around Z: half_angle = -11° -> sin ≈ -0.1908, cos ≈ 0.9816.
        let half_s = -0.190809f32;
        let half_c = (1.0 - half_s * half_s).sqrt();
        let down_rot = Quat::from_xyzw(0.0, 0.0, half_s, half_c);
        builder.add_collider(
            StaticColliderSpec3D::cuboid(Vec3::new(2.0, 1.5, 10.0), Vec3::new(3.0, 0.1, 1.5))
                .with_rotation(down_rot),
        );

        let static_set = builder.build_arc().unwrap();
        let mut backend = PhysicsBackend3D::new([0.0, 0.0, 0.0], static_set);
        let mut world = make_world_3d();
        let mut hierarchy = HierarchyCache::new();

        // Character: capsule_y(half_height=0.2, radius=0.3) -> total height = 1.0, half-height = 0.5.
        let char_col = Collider::capsule_y(0.2, 0.3);

        // 1. Valid staircase climb.
        let mut stair_ctrl = CharacterController3D {
            step_height: 0.35,
            step_min_width: 0.25,
            ..Default::default()
        };
        stair_ctrl.set_desired_translation(Vec3::new(0.1, -0.02, 0.0));
        let climber =
            spawn_kinematic_char_3d(&mut world, Vec3::new(0.2, 0.51, 0.0), char_col, stair_ctrl);

        // 2. Narrow sliver step (should NOT climb onto narrow 0.10m tread).
        let mut narrow_ctrl = CharacterController3D {
            step_height: 0.35,
            step_min_width: 0.25,
            ..Default::default()
        };
        narrow_ctrl.set_desired_translation(Vec3::new(0.1, -0.02, 0.0));
        let narrow_tester =
            spawn_kinematic_char_3d(&mut world, Vec3::new(0.2, 0.51, 5.0), char_col, narrow_ctrl);

        // 3. Low ceiling headroom blocker (should NOT climb step).
        let mut low_ctrl = CharacterController3D {
            step_height: 0.35,
            step_min_width: 0.25,
            ..Default::default()
        };
        low_ctrl.set_desired_translation(Vec3::new(0.1, -0.02, 0.0));
        let headroom_tester =
            spawn_kinematic_char_3d(&mut world, Vec3::new(0.2, 0.51, -5.0), char_col, low_ctrl);

        // 4. Downhill snap-to-ground tester (purely horizontal desired_translation = [+0.1, 0.0, 0.0]).
        let mut snap_ctrl = CharacterController3D {
            snap_to_ground_dist: 0.3,
            ..Default::default()
        };
        snap_ctrl.set_desired_translation(Vec3::new(0.1, 0.0, 0.0));
        let snapper =
            spawn_kinematic_char_3d(&mut world, Vec3::new(0.0, 2.85, 10.0), char_col, snap_ctrl);
        // First settle snapper onto the ramp with a downward tick so was_grounded = true.
        world
            .get_mut::<CharacterController3D>(snapper)
            .unwrap()
            .unwrap()
            .set_desired_translation(Vec3::new(0.0, -0.6, 0.0));
        backend
            .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
            .unwrap();
        let snap_start_y = world.get::<Transform3D>(snapper).unwrap().unwrap().pos[1];
        assert!(
            world
                .get::<CharacterController3D>(snapper)
                .unwrap()
                .unwrap()
                .is_grounded(),
            "snapper must start grounded on downhill ramp"
        );
        world
            .get_mut::<CharacterController3D>(snapper)
            .unwrap()
            .unwrap()
            .set_desired_translation(Vec3::new(0.1, 0.0, 0.0));

        for tick in 0..35 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
                .unwrap();
            if tick < 20 {
                let s_cc = *world
                    .get::<CharacterController3D>(snapper)
                    .unwrap()
                    .unwrap();
                assert!(
                    s_cc.is_grounded(),
                    "downhill snap_to_ground must keep character grounded on tick {tick}"
                );
            }
        }

        // Verify 1: climber climbed all 3 steps onto y_top = 0.75 (center y ≈ 1.26).
        let climber_tf = *world.get::<Transform3D>(climber).unwrap().unwrap();
        assert!(
            climber_tf.pos[0] > 2.4 && (climber_tf.pos[1] - 1.26).abs() < 0.05,
            "3D climber must climb all 3 stairs to top (~1.26), got {:?}",
            climber_tf.pos
        );

        // Verify 2: narrow tread blocked step-up (y remains at ~0.51, x stopped before x=1.0).
        let narrow_tf = *world.get::<Transform3D>(narrow_tester).unwrap().unwrap();
        assert!(
            (narrow_tf.pos[1] - 0.51).abs() < 0.03 && narrow_tf.pos[0] < 0.75,
            "narrow tread (< step_min_width) must block step-up, got {:?}",
            narrow_tf.pos
        );

        // Verify 3: low ceiling blocked step-up (y remains at ~0.51, x stopped before x=1.0).
        let headroom_tf = *world.get::<Transform3D>(headroom_tester).unwrap().unwrap();
        assert!(
            (headroom_tf.pos[1] - 0.51).abs() < 0.03 && headroom_tf.pos[0] < 0.75,
            "low ceiling headroom must block step-up, got {:?}",
            headroom_tf.pos
        );

        // Verify 4: snapper descended cleanly along the ramp despite desired.y == 0.0!
        let snap_end_tf = *world.get::<Transform3D>(snapper).unwrap().unwrap();
        assert!(
            snap_end_tf.pos[1] < snap_start_y - 0.6,
            "snap_to_ground must follow downhill slope (start_y={snap_start_y}, end={:?})",
            snap_end_tf.pos
        );
    }

    #[test]
    fn frozen_pipeline_symmetry_and_kinematic_push_of_dynamic_body_3d() {
        let mut builder = StaticColliderSet3D::builder();
        builder.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(50.0, 0.5, 50.0));
        let static_set = builder.build_arc().unwrap();

        let mut backend = PhysicsBackend3D::new([0.0, -9.81, 0.0], static_set);
        let mut world = make_world_3d();
        world.resource_mut::<WorldProfileConfig>().unwrap().gravity = [0.0, -9.81, 0.0];
        let mut hierarchy = HierarchyCache::new();

        // 1. Symmetric pair of 3D kinematic characters approaching each other.
        let mut c1 = CharacterController3D::default();
        c1.set_desired_translation(Vec3::new(0.3, 0.0, 0.0));
        let e1 = spawn_kinematic_char_3d(
            &mut world,
            Vec3::new(-1.0, 0.51, 0.0),
            Collider::cuboid(0.4, 0.5, 0.4),
            c1,
        );

        let mut c2 = CharacterController3D::default();
        c2.set_desired_translation(Vec3::new(-0.3, 0.0, 0.0));
        let e2 = spawn_kinematic_char_3d(
            &mut world,
            Vec3::new(1.0, 0.51, 0.0),
            Collider::cuboid(0.4, 0.5, 0.4),
            c2,
        );

        for _ in 0..3 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, -9.81, 0.0])
                .unwrap();
        }
        let x1 = world.get::<Transform3D>(e1).unwrap().unwrap().pos[0];
        let x2 = world.get::<Transform3D>(e2).unwrap().unwrap().pos[0];
        assert!(
            (x1 + x2).abs() < 1.0e-5,
            "3D frozen QueryPipeline must preserve exact symmetry: x1={x1}, x2={x2}"
        );

        // 2. Kinematic character pushing a dynamic 3D crate via set_next_kinematic_translation.
        let mut push_ctrl = CharacterController3D::default();
        push_ctrl.set_desired_translation(Vec3::new(0.1, 0.0, 0.0));
        let pusher = spawn_kinematic_char_3d(
            &mut world,
            Vec3::new(10.0, 0.51, 0.0),
            Collider::cuboid(0.5, 0.5, 0.5),
            push_ctrl,
        );

        let crate_e = world.spawn();
        world
            .insert(
                crate_e,
                Transform3D::from_translation(Vec3::new(11.05, 0.51, 0.0)),
            )
            .unwrap();
        world
            .insert(
                crate_e,
                RigidBody::dynamic().with_flags(RigidBodyFlags::LOCK_ROTATIONS),
            )
            .unwrap();
        world
            .insert(crate_e, Collider::cuboid(0.5, 0.5, 0.5).with_friction(0.1))
            .unwrap();

        let initial_crate_x = 11.05;
        for _ in 0..15 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, -9.81, 0.0])
                .unwrap();
        }
        let pushed_crate_x = world.get::<Transform3D>(crate_e).unwrap().unwrap().pos[0];
        let pusher_x = world.get::<Transform3D>(pusher).unwrap().unwrap().pos[0];
        assert!(
            pushed_crate_x > initial_crate_x + 0.5,
            "3D kinematic character must push dynamic crate via set_next_kinematic_translation: crate_x={pushed_crate_x}, pusher_x={pusher_x}"
        );
    }

    #[test]
    fn standalone_3d_character_preserves_scale_and_emits_sorted_events() {
        let mut builder = StaticColliderSet3D::builder();
        builder.add_cuboid(Vec3::new(0.0, -0.5, 0.0), Vec3::new(10.0, 0.5, 10.0));
        builder.add_cuboid(Vec3::new(2.5, 1.0, 0.0), Vec3::new(0.5, 2.0, 2.0));
        let static_set = builder.build_arc().unwrap();

        let mut backend = PhysicsBackend3D::new([0.0, 0.0, 0.0], static_set);
        let mut world = make_world_3d();
        let mut hierarchy = HierarchyCache::new();

        let mut ctrl = CharacterController3D::default();
        ctrl.set_desired_translation(Vec3::new(0.25, -0.05, 0.0));
        let e = world.spawn();
        world
            .insert(
                e,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.5, 0.51, 0.0),
                    Quat::IDENTITY,
                    Vec3::new(1.25, 1.5, 1.25),
                ),
            )
            .unwrap();
        world.insert(e, Collider::cuboid(0.4, 0.5, 0.4)).unwrap();
        world.insert(e, ctrl).unwrap();

        let mut total_events = 0usize;
        for _ in 0..12 {
            world.clear_events();
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
                .unwrap();
            let evs: Vec<_> = world
                .events::<CharacterCollisionEvent>()
                .unwrap()
                .iter()
                .copied()
                .collect();
            let mut sorted = evs.clone();
            crate::character::sort_character_collision_events(&mut sorted);
            assert_eq!(evs, sorted);
            total_events += evs.len();
        }
        assert!(
            total_events > 0,
            "must emit CharacterCollisionEvents on ground/wall contacts"
        );
        let tf = *world.get::<Transform3D>(e).unwrap().unwrap();
        assert_eq!(
            tf.scale,
            [1.25, 1.5, 1.25],
            "standalone 3D character must preserve scale"
        );
        assert!(
            (tf.pos[0] - 1.59).abs() < 0.02,
            "standalone 3D character must stop cleanly at wall (~1.59), got {:?}",
            tf.pos
        );
    }

    #[test]
    fn dynamic_body_occluded_behind_solid_wall_emits_no_push_event_3d() {
        // Solid wall at x in [1.0..1.5], dynamic body behind it at x in [1.7..2.3].
        let mut builder = StaticColliderSet3D::builder();
        builder.add_cuboid(Vec3::new(1.25, 0.5, 0.0), Vec3::new(0.25, 2.0, 2.0));
        let static_set = builder.build_arc().unwrap();

        let mut backend = PhysicsBackend3D::new([0.0, 0.0, 0.0], static_set);
        let mut world = make_world_3d();
        let mut hierarchy = HierarchyCache::new();

        let mut ctrl = CharacterController3D::default();
        ctrl.set_desired_translation(Vec3::new(3.0, 0.0, 0.0));
        let player = spawn_kinematic_char_3d(
            &mut world,
            Vec3::new(0.0, 0.5, 0.0),
            Collider::cuboid(0.4, 0.4, 0.4),
            ctrl,
        );

        let occluded_dyn = world.spawn();
        world
            .insert(
                occluded_dyn,
                Transform3D::from_translation(Vec3::new(2.0, 0.5, 0.0)),
            )
            .unwrap();
        world.insert(occluded_dyn, RigidBody::dynamic()).unwrap();
        world
            .insert(occluded_dyn, Collider::cuboid(0.3, 0.3, 0.3))
            .unwrap();

        backend
            .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
            .unwrap();

        let events: Vec<_> = world
            .events::<CharacterCollisionEvent>()
            .unwrap()
            .iter_current()
            .copied()
            .collect();
        assert!(
            !events.is_empty(),
            "wall contact must emit a CharacterCollisionEvent"
        );
        assert!(
            events
                .iter()
                .all(|ev| ev.character == player && ev.other != occluded_dyn),
            "occluded dynamic body behind solid wall must not emit a push event: {events:?}"
        );
    }
}
