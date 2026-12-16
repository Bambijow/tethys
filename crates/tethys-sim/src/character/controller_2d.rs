//! Deterministic 2D kinematic character controller supporting [`PhysicsPlane::XY`] (side-scroller
//! platformer) and [`PhysicsPlane::XZ`] (top-down planar movement).
//!
//! All geometry queries operate strictly against the frozen start-of-step `QueryPipeline` with
//! deterministic `(canonical_f32_bits(dist), handle.into_raw_parts())` tie-breaking, zero
//! transcendental `libm` calls, wall-safe coplanar ghost-vertex suppression, one-way platform
//! filtering, autostepping, ground snapping, and tick-counted coyote/jump-buffer windows.

use rapier2d::dynamics::RigidBodyHandle;
use rapier2d::geometry::{BoundingVolume, ColliderHandle, Group, InteractionGroups, SharedShape};
use rapier2d::math::Isometry;
use rapier2d::na::{Translation2, Vector2};
use rapier2d::parry::query::{ShapeCastOptions, cast_shapes};
use tethys_core::math::{Vec2, canonical_f32_bits, canonicalize_zero_f32};
use tethys_ecs::EntityId;

use crate::character::{
    CEILING_NORMAL_COS, FLAT_GROUND_COS, MAX_SLIDE_ITERS, MIN_CONTACT_SKIN, STEEP_SLOPE_MIN_UP_COS,
};
use crate::components::{
    CharacterCollisionEvent, CharacterController2D, CharacterController2DFlags, Collider,
    ColliderFlags, PhysicsPlane,
};
use crate::physics::backend_2d::{PhysicsBackend2D, build_shared_shape_2d, collider_offset_iso_2d};
use crate::physics::static_set::decode_entity_user_data;

const MAX_GHOST_RETRIES: usize = 6;
const MAX_DYNAMIC_PUSH_EVENTS: usize = 8;

/// Deterministic output of solving a single 2D character controller tick against a frozen
/// start-of-step [`PhysicsBackend2D`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CharacterMoveResult2D {
    /// Target world-space 2D entity position after sweep-and-slide, autostep, and ground snap.
    pub target_pos: Vec2,
    /// Updated canonical [`CharacterController2D`] component state.
    pub controller: CharacterController2D,
}

#[derive(Copy, Clone, Debug)]
struct CastHit2D {
    handle: ColliderHandle,
    dist: f32,
    normal: Vec2,
    witness: Vec2,
    aabb_top: f32,
    other_entity: EntityId,
}

#[derive(Copy, Clone)]
struct CastContext2D<'a> {
    backend: &'a PhysicsBackend2D,
    shape: &'a dyn rapier2d::geometry::Shape,
    self_collider: Option<ColliderHandle>,
    self_body: Option<RigidBodyHandle>,
    char_groups: InteractionGroups,
    plane: PhysicsPlane,
    drop_through_one_way: bool,
    tick_start_bottom_y: f32,
    desired_y: f32,
    max_slope_climb_cos: f32,
    contact_skin: f32,
    allow_push_dynamic: bool,
}

#[inline]
fn normalize_vec2_algebraic(x: f32, y: f32) -> Option<Vec2> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    let len_sq = x * x + y * y;
    if len_sq <= 1.0e-12 {
        return None;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    let nx = x * inv_len;
    let ny = y * inv_len;
    // Snap near-cardinal GJK face noise (< 0.25 deg) to exact unit cardinal axes so flat floors
    // and axis-aligned walls never induce ULP drift or re-trigger zero-TOI grazing contacts.
    const CARDINAL_SNAP_COS: f32 = 1.0 - 1.0e-5;
    if ny.abs() >= CARDINAL_SNAP_COS {
        return Some(Vec2::new(0.0, if ny >= 0.0 { 1.0 } else { -1.0 }));
    }
    if nx.abs() >= CARDINAL_SNAP_COS {
        return Some(Vec2::new(if nx >= 0.0 { 1.0 } else { -1.0 }, 0.0));
    }
    Some(Vec2::new(
        canonicalize_zero_f32(nx),
        canonicalize_zero_f32(ny),
    ))
}

#[inline]
fn unproject_normal_2d(normal: Vec2, plane: PhysicsPlane) -> [f32; 3] {
    match plane {
        PhysicsPlane::XY => [
            canonicalize_zero_f32(normal.x),
            canonicalize_zero_f32(normal.y),
            0.0,
        ],
        PhysicsPlane::XZ => [
            canonicalize_zero_f32(normal.x),
            0.0,
            canonicalize_zero_f32(normal.y),
        ],
    }
}

#[inline]
fn handle_in_slice(slice: &[ColliderHandle], handle: ColliderHandle) -> bool {
    slice.contains(&handle)
}

#[inline]
fn collider_entity_2d(backend: &PhysicsBackend2D, handle: ColliderHandle) -> EntityId {
    if let Some(entry) = backend.static_entry_of_collider(handle) {
        return entry.entity.unwrap_or(EntityId::INVALID);
    }
    if let Some(co) = backend.colliders().get(handle) {
        return decode_entity_user_data(co.user_data);
    }
    EntityId::INVALID
}

#[inline]
fn collider_aabb_top_2d(
    backend: &PhysicsBackend2D,
    handle: ColliderHandle,
    co: &rapier2d::geometry::Collider,
) -> f32 {
    if let Some(entry) = backend.static_entry_of_collider(handle) {
        entry.aabb_top
    } else {
        co.compute_aabb().maxs.y
    }
}

#[allow(clippy::too_many_arguments)]
fn cast_world_2d(
    ctx: &CastContext2D<'_>,
    start_iso: &Isometry<f32>,
    displacement: Vec2,
    target_distance: f32,
    stop_at_penetration: bool,
    suppressed_seams: &[ColliderHandle],
    candidates_scratch: &mut Vec<ColliderHandle>,
    mut on_dynamic_push: Option<&mut dyn FnMut(CastHit2D)>,
) -> Option<CastHit2D> {
    let dist_sq = displacement.x * displacement.x + displacement.y * displacement.y;
    if !dist_sq.is_finite() || dist_sq <= 1.0e-12 {
        return None;
    }
    let dist = dist_sq.sqrt();
    let inv_dist = 1.0 / dist;
    let dir = Vector2::new(displacement.x * inv_dist, displacement.y * inv_dist);

    let aabb0 = ctx.shape.compute_aabb(start_iso);
    let end_iso = Isometry::from_parts(
        Translation2::new(
            start_iso.translation.vector.x + displacement.x,
            start_iso.translation.vector.y + displacement.y,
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
    let zero_vel = Vector2::zeros();
    let colliders = ctx.backend.colliders();
    let rigid_bodies = ctx.backend.rigid_bodies();

    let mut best: Option<CastHit2D> = None;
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

        let is_one_way = ctx.plane == PhysicsPlane::XY && (flags & ColliderFlags::ONE_WAY) != 0;
        let aabb_top = collider_aabb_top_2d(ctx.backend, handle, co);
        if is_one_way
            && (ctx.drop_through_one_way
                || displacement.y > 0.0
                || ctx.desired_y > 0.0
                || ctx.tick_start_bottom_y < aabb_top - ctx.contact_skin * 1.5)
        {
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
        let Some(normal) = normalize_vec2_algebraic(raw_normal.x, raw_normal.y) else {
            continue;
        };

        // Discard parallel/grazing zero-TOI contacts when sliding along a surface.
        if !stop_at_penetration && hit.time_of_impact <= 1.0e-5 {
            let normal_dot_dir = normal.x * dir.x + normal.y * dir.y;
            if normal_dot_dir >= -1.0e-3 {
                continue;
            }
        }

        if is_one_way && normal.y < ctx.max_slope_climb_cos {
            continue;
        }

        // If this collider was already proven to be a coplanar floor seam (ghost vertex), ignore
        // ONLY its false opposing horizontal corner normal while still allowing its true upward
        // floor surface normal if contacted from above.
        if handle_in_slice(suppressed_seams, handle) {
            match ctx.plane {
                PhysicsPlane::XY => {
                    if normal.y < ctx.max_slope_climb_cos && normal.x * displacement.x < -1.0e-4 {
                        continue;
                    }
                }
                PhysicsPlane::XZ => {
                    if normal.x * displacement.x + normal.y * displacement.y < -1.0e-4 {
                        continue;
                    }
                }
            }
        }

        let hit_dist = canonicalize_zero_f32(hit.time_of_impact.clamp(0.0, dist));
        let raw_witness = co.position() * hit.witness1;
        let witness = Vec2::new(
            canonicalize_zero_f32(raw_witness.x),
            canonicalize_zero_f32(raw_witness.y),
        );
        let other_entity = collider_entity_2d(ctx.backend, handle);

        let candidate_hit = CastHit2D {
            handle,
            dist: hit_dist,
            normal,
            witness,
            aabb_top,
            other_entity,
        };

        // Kinematic characters push dynamic rigid bodies in Stage 5 via real kinematic velocity
        // (`set_next_kinematic_translation`). Treat walkable tops of dynamic bodies as ground,
        // while allowing lateral/upward motion (or planar XZ motion) to advance and push them.
        if ctx.allow_push_dynamic {
            let other_is_dynamic = co
                .parent()
                .and_then(|bh| rigid_bodies.get(bh))
                .is_some_and(|rb| rb.is_dynamic());
            if other_is_dynamic {
                let is_walkable_top =
                    ctx.plane == PhysicsPlane::XY && normal.y >= ctx.max_slope_climb_cos;
                if !is_walkable_top {
                    if let Some(cb) = on_dynamic_push.as_deref_mut() {
                        cb(candidate_hit);
                    }
                    continue;
                }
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

/// Solves a single deterministic 2D kinematic character tick against the frozen start-of-step
/// `QueryPipeline` inside `backend`.
///
/// The caller's `ctrl.desired_translation` is preserved untouched; only runtime output fields
/// (`velocity`, `ground_normal`, `coyote_remaining_ticks`, `jump_buffer_remaining_ticks`, and
/// status/one-shot `flags`) are updated in the returned [`CharacterMoveResult2D`].
#[allow(clippy::too_many_arguments)]
pub fn solve_character_move_2d(
    backend: &PhysicsBackend2D,
    entity: EntityId,
    start_entity_pos: Vec2,
    entity_rot: rapier2d::na::UnitComplex<f32>,
    collider: &Collider,
    ctrl: &CharacterController2D,
    dt: f32,
    has_kinematic_body: bool,
    candidates_scratch: &mut Vec<ColliderHandle>,
    probe_candidates_scratch: &mut Vec<ColliderHandle>,
    events_out: &mut Vec<CharacterCollisionEvent>,
) -> CharacterMoveResult2D {
    let plane = backend.plane();
    let contact_skin = ctrl.contact_skin.max(MIN_CONTACT_SKIN);
    let self_collider = backend.collider_handle_of(entity);
    let self_body = backend.body_handle_of(entity);

    let shape: SharedShape = self_collider
        .and_then(|h| backend.colliders().get(h))
        .map(|co| co.shared_shape().clone())
        .unwrap_or_else(|| {
            build_shared_shape_2d(collider, plane)
                .expect("validated Collider must produce a valid 2D SharedShape")
        });

    let offset_iso = collider_offset_iso_2d(collider, plane);
    let make_shape_iso = |entity_pos: Vec2| -> Isometry<f32> {
        let base_iso =
            Isometry::from_parts(Translation2::new(entity_pos.x, entity_pos.y), entity_rot);
        base_iso * offset_iso
    };

    let char_groups = InteractionGroups::new(
        Group::from_bits_retain(collider.collision_groups),
        Group::from_bits_retain(collider.collision_mask),
    );

    let start_iso = make_shape_iso(start_entity_pos);
    let start_aabb = shape.compute_aabb(&start_iso);
    let shape_bottom_offset = start_aabb.mins.y - start_entity_pos.y;
    let tick_start_bottom_y = start_aabb.mins.y;

    let desired = Vec2::new(
        canonicalize_zero_f32(ctrl.desired_translation[0]),
        canonicalize_zero_f32(ctrl.desired_translation[1]),
    );
    let desired_len = (desired.x * desired.x + desired.y * desired.y).sqrt();

    let was_grounded = ctrl.is_grounded();
    let drop_through = (ctrl.flags & CharacterController2DFlags::DROP_THROUGH_ONE_WAY) != 0;
    let jump_requested = (ctrl.flags & CharacterController2DFlags::JUMP_REQUESTED) != 0;
    let snap_enabled = (ctrl.flags & CharacterController2DFlags::SNAP_TO_GROUND) != 0;
    let autostep_enabled = (ctrl.flags & CharacterController2DFlags::AUTOSTEP_ENABLED) != 0;

    let ctx = CastContext2D {
        backend,
        shape: shape.as_ref(),
        self_collider,
        self_body,
        char_groups,
        plane,
        drop_through_one_way: drop_through,
        tick_start_bottom_y,
        desired_y: desired.y,
        max_slope_climb_cos: ctrl.max_slope_climb_cos,
        contact_skin,
        allow_push_dynamic: has_kinematic_body,
    };

    let mut cur_pos = start_entity_pos;
    let mut remaining = desired;
    let mut traveled_dist = 0.0f32;

    let mut grounded = false;
    let mut on_slope = false;
    let mut sliding_down_slope = false;
    let mut hit_ceiling = false;
    let mut ground_normal = match plane {
        PhysicsPlane::XY => Vec2::new(0.0, 1.0),
        PhysicsPlane::XZ => Vec2::ZERO,
    };

    let mut suppressed_seams = [ColliderHandle::invalid(); MAX_GHOST_RETRIES];
    let mut suppressed_count = 0usize;
    let mut ghost_retries = 0usize;

    let mut pushed_dynamics = [ColliderHandle::invalid(); MAX_DYNAMIC_PUSH_EVENTS];
    let mut pushed_count = 0usize;

    let mut prev_slide_normal: Option<Vec2> = None;

    let mut iter = 0usize;
    while iter < MAX_SLIDE_ITERS {
        let rem_len_sq = remaining.x * remaining.x + remaining.y * remaining.y;
        if rem_len_sq <= 1.0e-10 {
            break;
        }
        let rem_len = rem_len_sq.sqrt();
        let rem_dir = Vec2::new(remaining.x / rem_len, remaining.y / rem_len);
        let cur_iso = make_shape_iso(cur_pos);

        let mut pass_dyn_hits: [Option<CastHit2D>; MAX_DYNAMIC_PUSH_EVENTS] =
            [None; MAX_DYNAMIC_PUSH_EVENTS];
        let mut pass_dyn_count = 0usize;

        let mut on_dyn = |dyn_hit: CastHit2D| {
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
            |pass_hits: &[Option<CastHit2D>],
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
                            unproject_normal_2d(dyn_hit.normal, plane),
                            dyn_toi,
                            0,
                        ));
                    }
                }
            };

        let Some(hit) = cast_world_2d(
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

        // ---------------------------------------------------------------------
        // Wall-Safe Coplanar Ghost-Vertex Suppression
        // ---------------------------------------------------------------------
        if plane == PhysicsPlane::XY
            && remaining.x.abs() > 1.0e-6
            && normal.y < ctrl.max_slope_climb_cos
            && normal.y > CEILING_NORMAL_COS
            && normal.x * remaining.x < -1.0e-4
            && ghost_retries < MAX_GHOST_RETRIES
        {
            let impact_bottom_y = cur_pos.y + rem_dir.y * hit.dist + shape_bottom_offset;
            let witness_near_bottom = hit.witness.y <= impact_bottom_y + 2.5 * contact_skin;
            let collider_is_floor_level = hit.aabb_top <= impact_bottom_y + 2.0 * contact_skin;

            if witness_near_bottom && collider_is_floor_level {
                let lifted_iso =
                    make_shape_iso(Vec2::new(cur_pos.x, cur_pos.y + 2.0 * contact_skin));
                let sign_x = if remaining.x >= 0.0 { 1.0 } else { -1.0 };
                let probe_len = remaining.x.abs().max(contact_skin * 4.0);
                let probe_disp = Vec2::new(sign_x * probe_len, 0.0);

                let lifted_hit = cast_world_2d(
                    &ctx,
                    &lifted_iso,
                    probe_disp,
                    contact_skin,
                    false,
                    &[],
                    probe_candidates_scratch,
                    None,
                );
                let hit_horiz_dist = (rem_dir.x * hit.dist).abs();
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
                    // Re-cast from cur_pos with this coplanar tile seam suppressed (preserving
                    // 100% horizontal speed and zero vertical pop).
                    continue;
                }
            }
        } else if plane == PhysicsPlane::XZ && ghost_retries < MAX_GHOST_RETRIES {
            if let Some(wall_n) = prev_slide_normal {
                // In top-down XZ, if sliding parallel to a tiled wall and snagging a coplanar
                // seam corner opposing motion, probe shifted slightly away from the wall.
                let near_perp = wall_n.dot(normal).abs() < 0.7;
                if near_perp && normal.dot(remaining) < -1.0e-4 {
                    let shifted_pos = cur_pos + wall_n * (2.0 * contact_skin);
                    let shifted_iso = make_shape_iso(shifted_pos);
                    let probe_len = rem_len.max(contact_skin * 4.0);
                    let probe_disp = rem_dir * probe_len;
                    let shifted_hit = cast_world_2d(
                        &ctx,
                        &shifted_iso,
                        probe_disp,
                        contact_skin,
                        false,
                        &[],
                        probe_candidates_scratch,
                        None,
                    );
                    let unobstructed = match shifted_hit {
                        None => true,
                        Some(sh) => sh.dist > hit.dist + contact_skin * 2.0,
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
        }

        let traveled_before_hit = traveled_dist;
        // Advance cleanly up to contact (target_distance already preserves contact_skin).
        let advance = rem_dir * hit.dist;
        cur_pos += advance;
        traveled_dist += hit.dist;
        remaining -= advance;

        // Classify contact and emit CharacterCollisionEvent.
        let mut contact_flags = CharacterController2DFlags::NONE;
        if plane == PhysicsPlane::XY {
            let cos_angle = normal.y;
            if cos_angle >= ctrl.max_slope_climb_cos {
                grounded = true;
                ground_normal = normal;
                contact_flags |= CharacterController2DFlags::GROUNDED;
                if cos_angle < FLAT_GROUND_COS {
                    on_slope = true;
                    contact_flags |= CharacterController2DFlags::ON_SLOPE;
                }
            } else if cos_angle > STEEP_SLOPE_MIN_UP_COS && cos_angle < ctrl.min_slope_slide_cos {
                sliding_down_slope = true;
                contact_flags |= CharacterController2DFlags::SLIDING_DOWN_SLOPE;
            } else if cos_angle <= CEILING_NORMAL_COS {
                hit_ceiling = true;
                contact_flags |= CharacterController2DFlags::HIT_CEILING;
            }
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
            unproject_normal_2d(normal, plane),
            toi,
            contact_flags,
        ));

        // ---------------------------------------------------------------------
        // Optional 2D Autostep (`AUTOSTEP_ENABLED`) on non-walkable wall/step
        // ---------------------------------------------------------------------
        if plane == PhysicsPlane::XY
            && autostep_enabled
            && ctrl.autostep_max_height > 0.0
            && (was_grounded || grounded)
            && remaining.x.abs() > 1.0e-6
            && normal.y < ctrl.max_slope_climb_cos
            && normal.y > CEILING_NORMAL_COS
            && normal.x * remaining.x < -1.0e-4
        {
            if let Some((stepped_pos, top_normal, consumed_x)) = try_autostep_2d(
                &ctx,
                &make_shape_iso,
                cur_pos,
                remaining.x,
                ctrl.autostep_max_height,
                ctrl.autostep_min_width,
                contact_skin,
                probe_candidates_scratch,
            ) {
                cur_pos = stepped_pos;
                grounded = true;
                ground_normal = top_normal;
                if top_normal.y < FLAT_GROUND_COS {
                    on_slope = true;
                }
                let sign_x = if remaining.x >= 0.0 { 1.0 } else { -1.0 };
                let rem_x_after = (remaining.x.abs() - consumed_x).max(0.0);
                remaining = Vec2::new(sign_x * rem_x_after, remaining.y.max(0.0));
                prev_slide_normal = Some(top_normal);
                iter += 1;
                continue;
            }
        }

        // ---------------------------------------------------------------------
        // Slide Projection (libm-free cosine slope rules + crease clamping)
        // ---------------------------------------------------------------------
        let mut next_rem = match plane {
            PhysicsPlane::XZ => {
                let vn = remaining.dot(normal);
                if vn < 0.0 {
                    remaining - normal * vn
                } else {
                    remaining
                }
            }
            PhysicsPlane::XY => {
                let cos_angle = normal.y;
                if cos_angle >= ctrl.max_slope_climb_cos {
                    // Walkable ground/slope: prevent gravity from sliding character backward
                    // downhill while projecting horizontal travel cleanly along the slope tangent.
                    if remaining.y <= 0.0 {
                        if remaining.x.abs() <= 1.0e-7 {
                            Vec2::ZERO
                        } else {
                            // Unit tangent with positive X component: (ny, -nx).
                            Vec2::new(normal.y * remaining.x, -normal.x * remaining.x)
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
                    // Too steep to climb uphill (either steep sliding slope or between
                    // min_slope_slide_cos and max_slope_climb_cos).
                    if desired.y <= 0.0 {
                        if remaining.y < 0.0 {
                            // Project downward motion onto slope plane -> slides downhill cleanly.
                            let down = Vec2::new(0.0, remaining.y);
                            let vn = down.dot(normal);
                            if vn < 0.0 { down - normal * vn } else { down }
                        } else {
                            // Pushing purely horizontally into a steep non-climbable slope: block climb.
                            let vn = remaining.dot(normal);
                            let slide = if vn < 0.0 {
                                remaining - normal * vn
                            } else {
                                remaining
                            };
                            if slide.y > 0.0 { Vec2::ZERO } else { slide }
                        }
                    } else {
                        let vn = remaining.dot(normal);
                        if vn < 0.0 {
                            remaining - normal * vn
                        } else {
                            remaining
                        }
                    }
                } else {
                    // Vertical wall or ceiling: standard plane projection.
                    let vn = remaining.dot(normal);
                    if vn < 0.0 {
                        remaining - normal * vn
                    } else {
                        remaining
                    }
                }
            }
        };

        // Crease / pinch clamp: prevent sliding back into the previous blocking plane.
        if let Some(prev_n) = prev_slide_normal {
            if next_rem.dot(prev_n) < -1.0e-4 {
                next_rem = Vec2::ZERO;
            }
        }
        prev_slide_normal = Some(normal);
        remaining = next_rem;
        iter += 1;
    }

    // -------------------------------------------------------------------------
    // Ground Presence Probe & Snap-to-Ground (`PhysicsPlane::XY` only)
    // -------------------------------------------------------------------------
    if plane == PhysicsPlane::XY && !grounded && desired.y <= 0.0 {
        let cur_iso = make_shape_iso(cur_pos);
        // 1. Zero-displacement ground probe (detects flat standing or horizontal runway walking).
        let probe_dist = contact_skin * 0.5;
        let probe_hit = cast_world_2d(
            &ctx,
            &cur_iso,
            Vec2::new(0.0, -probe_dist),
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

        // 2. Snap-to-ground when walking downhill or over crests.
        if !grounded && snap_enabled && was_grounded && ctrl.snap_to_ground_dist > 0.0 {
            let snap_hit = cast_world_2d(
                &ctx,
                &cur_iso,
                Vec2::new(0.0, -ctrl.snap_to_ground_dist),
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
    // Update Controller Output State (Coyote Time, Jump Buffer, Flags, Velocity)
    // -------------------------------------------------------------------------
    let mut updated = *ctrl;
    // Preserve caller config flags (`DROP_THROUGH_ONE_WAY`, `SNAP_TO_GROUND`, `AUTOSTEP_ENABLED`),
    // clear runtime status flags and one-shot `JUMP_REQUESTED` / `JUMP_CONSUMED`.
    let preserved_mask = CharacterController2DFlags::DROP_THROUGH_ONE_WAY
        | CharacterController2DFlags::SNAP_TO_GROUND
        | CharacterController2DFlags::AUTOSTEP_ENABLED;
    let mut new_flags = ctrl.flags & preserved_mask;

    if plane == PhysicsPlane::XY {
        if grounded {
            new_flags |= CharacterController2DFlags::GROUNDED;
            updated.coyote_remaining_ticks = ctrl.coyote_max_ticks;
        } else {
            updated.coyote_remaining_ticks = ctrl.coyote_remaining_ticks.saturating_sub(1);
        }
        if on_slope {
            new_flags |= CharacterController2DFlags::ON_SLOPE;
        }
        if sliding_down_slope {
            new_flags |= CharacterController2DFlags::SLIDING_DOWN_SLOPE;
        }
        if hit_ceiling {
            new_flags |= CharacterController2DFlags::HIT_CEILING;
        }

        if jump_requested {
            updated.jump_buffer_remaining_ticks = ctrl.jump_buffer_max_ticks;
        } else {
            updated.jump_buffer_remaining_ticks =
                ctrl.jump_buffer_remaining_ticks.saturating_sub(1);
        }

        let jump_active = updated.jump_buffer_remaining_ticks > 0 || jump_requested;
        if jump_active && (grounded || updated.coyote_remaining_ticks > 0) {
            new_flags |= CharacterController2DFlags::JUMP_CONSUMED;
            updated.jump_buffer_remaining_ticks = 0;
            updated.coyote_remaining_ticks = 0;
        }
    } else {
        updated.coyote_remaining_ticks = 0;
        updated.jump_buffer_remaining_ticks = 0;
    }

    let target_pos = Vec2::new(
        canonicalize_zero_f32(cur_pos.x),
        canonicalize_zero_f32(cur_pos.y),
    );
    let effective_disp = target_pos - start_entity_pos;
    let vel = if dt > 0.0 && dt.is_finite() {
        let inv_dt = 1.0 / dt;
        Vec2::new(
            canonicalize_zero_f32(effective_disp.x * inv_dt),
            canonicalize_zero_f32(effective_disp.y * inv_dt),
        )
    } else {
        Vec2::ZERO
    };

    updated.set_velocity(vel);
    updated.set_ground_normal(ground_normal);
    updated.flags = new_flags;
    updated.canonicalize();

    CharacterMoveResult2D {
        target_pos,
        controller: updated,
    }
}

#[allow(clippy::too_many_arguments)]
fn try_autostep_2d(
    ctx: &CastContext2D<'_>,
    make_shape_iso: &impl Fn(Vec2) -> Isometry<f32>,
    cur_pos: Vec2,
    remaining_x: f32,
    max_height: f32,
    min_width: f32,
    contact_skin: f32,
    probe_candidates: &mut Vec<ColliderHandle>,
) -> Option<(Vec2, Vec2, f32)> {
    // 1. Headroom check: cast upward up to max_height.
    let cur_iso = make_shape_iso(cur_pos);
    let up_hit = cast_world_2d(
        ctx,
        &cur_iso,
        Vec2::new(0.0, max_height),
        contact_skin,
        false,
        &[],
        probe_candidates,
        None,
    );
    let available_lift = up_hit.map_or(max_height, |h| h.dist);
    if available_lift <= contact_skin {
        return None;
    }

    // 2. Horizontal tread clearance check at lifted elevation.
    let lifted_pos = Vec2::new(cur_pos.x, cur_pos.y + available_lift);
    let lifted_iso = make_shape_iso(lifted_pos);
    let sign_x = if remaining_x >= 0.0 { 1.0 } else { -1.0 };
    let horiz_want = remaining_x.abs();
    let req_width = min_width.max(contact_skin);
    let probe_len = horiz_want.max(req_width);
    let horiz_hit = cast_world_2d(
        ctx,
        &lifted_iso,
        Vec2::new(sign_x * probe_len, 0.0),
        contact_skin,
        false,
        &[],
        probe_candidates,
        None,
    );
    let clear_x = horiz_hit.map_or(probe_len, |h| h.dist);
    if clear_x < req_width {
        return None;
    }

    // 3. Downward probe to find the walkable step top surface.
    let step_forward = horiz_want.max(contact_skin * 2.0).min(clear_x);
    let stepped_top_pos = Vec2::new(lifted_pos.x + sign_x * step_forward, lifted_pos.y);
    let stepped_top_iso = make_shape_iso(stepped_top_pos);
    let down_hit = cast_world_2d(
        ctx,
        &stepped_top_iso,
        Vec2::new(0.0, -(available_lift + contact_skin * 2.0)),
        contact_skin,
        false,
        &[],
        probe_candidates,
        None,
    )?;

    if down_hit.normal.y < ctx.max_slope_climb_cos {
        return None;
    }

    let final_y = stepped_top_pos.y - down_hit.dist;
    let delta_y = final_y - cur_pos.y;
    if delta_y <= 1.0e-4 || delta_y > max_height + 1.0e-3 {
        return None;
    }

    Some((
        Vec2::new(stepped_top_pos.x, final_y),
        down_hit.normal,
        step_forward,
    ))
}

#[cfg(test)]
mod tests {
    use tethys_core::math::Vec3;
    use tethys_ecs::World;

    use super::*;
    use crate::components::{
        RigidBody, SimClock, Transform3D, WorldProfileConfig, register_sim_defaults,
    };
    use crate::hierarchy::HierarchyCache;
    use crate::physics::{Rotation2D, StaticColliderSet2D, StaticColliderSpec2D};

    const DT: f32 = 1.0 / 60.0;

    fn make_world_2d(plane: PhysicsPlane) -> World {
        let mut world = World::new();
        register_sim_defaults(
            &mut world,
            SimClock::HZ_60,
            WorldProfileConfig::pure_2d(plane).with_gravity([0.0, 0.0, 0.0]),
        )
        .unwrap();
        world.seal().unwrap();
        world
    }

    fn spawn_kinematic_char_2d(
        world: &mut World,
        pos: Vec3,
        collider: Collider,
        ctrl: CharacterController2D,
    ) -> EntityId {
        let e = world.spawn();
        world.insert(e, Transform3D::from_translation(pos)).unwrap();
        world.insert(e, RigidBody::kinematic_position()).unwrap();
        world.insert(e, collider).unwrap();
        world.insert(e, ctrl).unwrap();
        e
    }

    #[test]
    fn ghost_vertex_free_crossing_over_10_tiles_and_clean_stop_against_wall_on_final_seam() {
        // Build 10 abutting 1.0m x 1.0m static cuboid tiles along y_top = 0.0 (x in 0.0..10.0)
        // plus a real vertical wall seated directly on the final tile seam at x = 10.0.
        let mut builder = StaticColliderSet2D::builder();
        for i in 0..10 {
            let cx = i as f32 + 0.5;
            builder.add_cuboid(Vec2::new(cx, -0.5), Vec2::new(0.5, 0.5));
        }
        // Genuine vertical wall starting at x = 10.0 (center x = 10.5, half-width = 0.5, height = 4.0).
        builder.add_cuboid(Vec2::new(10.5, 2.0), Vec2::new(0.5, 2.0));
        let static_set = builder.build_arc().unwrap();

        let mut backend = PhysicsBackend2D::new(PhysicsPlane::XY, [0.0, 0.0, 0.0], static_set);
        let mut world = make_world_2d(PhysicsPlane::XY);
        let mut hierarchy = HierarchyCache::new();

        let mut ctrl = CharacterController2D::default();
        // Disable autostep so we prove ghost suppression alone crosses seams while the real wall stops cleanly.
        ctrl.flags &= !CharacterController2DFlags::AUTOSTEP_ENABLED;
        ctrl.set_desired_translation(Vec2::new(0.1, -0.02));

        // Character box half-extents (0.4, 0.5) starting flush on tile 0 (bottom at y = 0.01 = skin).
        let start_y = 0.51;
        let player = spawn_kinematic_char_2d(
            &mut world,
            Vec3::new(0.5, start_y, 0.0),
            Collider::cuboid_2d(0.4, 0.5),
            ctrl,
        );

        let mut prev_x = 0.5f32;
        for tick in 0..120 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
                .unwrap();
            let tf = *world.get::<Transform3D>(player).unwrap().unwrap();
            let cc = *world.get::<CharacterController2D>(player).unwrap().unwrap();

            assert!(
                cc.is_grounded(),
                "must stay grounded across tile seams on tick {tick}"
            );
            assert!(
                (tf.pos[1] - start_y).abs() < 1.0e-3,
                "zero vertical pop across seams on tick {tick}: y={}",
                tf.pos[1]
            );
            // Before reaching the wall at x = 10.0 - 0.4 - 0.01 = 9.59, every tick must advance
            // the full 0.1m horizontally with zero seam slowdown!
            if prev_x + 0.1 < 9.58 {
                let dx = tf.pos[0] - prev_x;
                assert!(
                    (dx - 0.1).abs() < 1.0e-4,
                    "ghost vertex slowed horizontal motion on tick {tick}: prev_x={prev_x}, dx={dx}"
                );
            }
            // Must never penetrate the real vertical wall seated at x = 10.0!
            assert!(
                tf.pos[0] <= 9.595,
                "character penetrated real wall seated on final seam on tick {tick}: x={}",
                tf.pos[0]
            );
            prev_x = tf.pos[0];
        }

        // After 120 ticks of 0.1m/tick (12.0m desired), character must be cleanly stopped at wall face
        // (10.0 - half_width 0.4 - contact_skin 0.01 = 9.59).
        let final_tf = *world.get::<Transform3D>(player).unwrap().unwrap();
        assert!(
            (final_tf.pos[0] - 9.59).abs() < 0.02,
            "expected clean stop at wall (~9.59), got x={}",
            final_tf.pos[0]
        );
    }

    #[test]
    fn one_way_platform_pass_up_land_drop_through_and_no_side_snag() {
        let mut builder = StaticColliderSet2D::builder();
        // Solid floor at y_top = 0.0
        builder.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(20.0, 0.5));
        // One-way platform at y_top = 2.0 (center y = 1.9, half_y = 0.1, x in -2.0..2.0)
        builder.add_one_way_cuboid(Vec2::new(0.0, 1.9), Vec2::new(2.0, 0.1));
        let static_set = builder.build_arc().unwrap();

        let mut backend = PhysicsBackend2D::new(PhysicsPlane::XY, [0.0, 0.0, 0.0], static_set);
        let mut world = make_world_2d(PhysicsPlane::XY);
        let mut hierarchy = HierarchyCache::new();

        let mut ctrl = CharacterController2D::default();
        ctrl.set_desired_translation(Vec2::new(0.0, 0.25));
        // Start below one-way platform (y = 0.51, top at 1.01 < platform 1.8..2.0).
        let player = spawn_kinematic_char_2d(
            &mut world,
            Vec3::new(0.0, 0.51, 0.0),
            Collider::cuboid_2d(0.4, 0.5),
            ctrl,
        );

        // 1. Pass cleanly UP through the one-way platform from below.
        for _ in 0..12 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
                .unwrap();
        }
        let tf_above = *world.get::<Transform3D>(player).unwrap().unwrap();
        assert!(
            tf_above.pos[1] > 3.0,
            "must pass upward through one-way platform, got y={}",
            tf_above.pos[1]
        );

        // 2. Fall back DOWN onto the one-way platform and land on y_top = 2.0 (+0.5 + 0.01 = 2.51).
        world
            .get_mut::<CharacterController2D>(player)
            .unwrap()
            .unwrap()
            .set_desired_translation(Vec2::new(0.0, -0.2));
        for _ in 0..15 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
                .unwrap();
        }
        let tf_landed = *world.get::<Transform3D>(player).unwrap().unwrap();
        let cc_landed = *world.get::<CharacterController2D>(player).unwrap().unwrap();
        assert!(
            cc_landed.is_grounded(),
            "must land on one-way platform from above"
        );
        assert!(
            (tf_landed.pos[1] - 2.51).abs() < 0.02,
            "expected landing at y~2.51, got y={}",
            tf_landed.pos[1]
        );

        // 3. Drop through with DROP_THROUGH_ONE_WAY.
        {
            let cc = world
                .get_mut::<CharacterController2D>(player)
                .unwrap()
                .unwrap();
            cc.set_drop_through_one_way(true);
            cc.set_desired_translation(Vec2::new(0.0, -0.2));
        }
        for _ in 0..15 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
                .unwrap();
        }
        let tf_dropped = *world.get::<Transform3D>(player).unwrap().unwrap();
        assert!(
            (tf_dropped.pos[1] - 0.51).abs() < 0.02,
            "must drop through one-way platform to solid floor (~0.51), got y={}",
            tf_dropped.pos[1]
        );

        // 4. Side-edge sweep at platform height (bottom below platform_top): ZERO side-edge snag!
        let mut side_ctrl = CharacterController2D::default();
        side_ctrl.set_desired_translation(Vec2::new(0.2, 0.0));
        // Bottom is at 1.9 - 0.5 = 1.4 (< platform_top 2.0), colliding horizontally with x = -2.0 edge.
        let sider = spawn_kinematic_char_2d(
            &mut world,
            Vec3::new(-3.0, 1.9, 0.0),
            Collider::cuboid_2d(0.4, 0.5),
            side_ctrl,
        );
        for _ in 0..15 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
                .unwrap();
        }
        let tf_side = *world.get::<Transform3D>(sider).unwrap().unwrap();
        assert!(
            (tf_side.pos[0] - 0.0).abs() < 0.05,
            "character moving horizontally across one-way side edge must not snag, got x={}",
            tf_side.pos[0]
        );
    }

    #[test]
    fn climbable_slope_vs_steep_slide_slope_and_coyote_jump_buffer_boundaries() {
        // 30-degree climbable slope: cos(30°) = sqrt(3)/2 ≈ 0.8660254, sin(30°) = 0.5
        let cos30 = 0.75f32.sqrt();
        let sin30 = 0.5f32;
        // 60-degree steep slide slope: cos(60°) = 0.5, sin(60°) = sqrt(3)/2
        let cos60 = 0.5f32;
        let sin60 = 0.75f32.sqrt();

        let mut builder = StaticColliderSet2D::builder();
        // Flat floor under climbable ramp
        builder.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(10.0, 0.5));
        // 30° ramp rising to the right (centered at x = 3.0, y = 0.6)
        builder.add_collider(
            StaticColliderSpec2D::cuboid(Vec2::new(3.0, 0.6), Vec2::new(2.5, 0.1))
                .with_rotation(Rotation2D::from_cos_sin(cos30, sin30).unwrap()),
        );
        // Steep 60° ramp rising to the right (centered at x = 15.0, y = 1.5)
        builder.add_cuboid(Vec2::new(15.0, -0.5), Vec2::new(5.0, 0.5));
        builder.add_collider(
            StaticColliderSpec2D::cuboid(Vec2::new(15.0, 1.5), Vec2::new(2.0, 0.1))
                .with_rotation(Rotation2D::from_cos_sin(cos60, sin60).unwrap()),
        );
        // Ledge for coyote/jump-buffer test at x in [30.0..32.0], y_top = 5.0, ground below at y_top = 0.0
        builder.add_cuboid(Vec2::new(31.0, 4.5), Vec2::new(1.0, 0.5));
        builder.add_cuboid(Vec2::new(35.0, -0.5), Vec2::new(10.0, 0.5));
        let static_set = builder.build_arc().unwrap();

        let mut backend = PhysicsBackend2D::new(PhysicsPlane::XY, [0.0, 0.0, 0.0], static_set);
        let mut world = make_world_2d(PhysicsPlane::XY);
        let mut hierarchy = HierarchyCache::new();

        // 1. Climbable 30° slope: character climbs smoothly with GROUNDED + ON_SLOPE.
        let mut climb_ctrl = CharacterController2D::default();
        climb_ctrl.flags &= !CharacterController2DFlags::AUTOSTEP_ENABLED;
        climb_ctrl.set_desired_translation(Vec2::new(0.1, -0.05));
        let climber = spawn_kinematic_char_2d(
            &mut world,
            Vec3::new(1.5, 0.8, 0.0),
            Collider::ball(0.3),
            climb_ctrl,
        );
        let mut saw_on_slope = false;
        for _ in 0..25 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
                .unwrap();
            let cc = *world
                .get::<CharacterController2D>(climber)
                .unwrap()
                .unwrap();
            if cc.is_grounded() && cc.is_on_slope() {
                saw_on_slope = true;
            }
        }
        let climber_tf = *world.get::<Transform3D>(climber).unwrap().unwrap();
        assert!(
            saw_on_slope,
            "climber must report GROUNDED + ON_SLOPE on 30° ramp"
        );
        assert!(
            climber_tf.pos[1] > 1.0,
            "climber must gain elevation climbing 30° ramp, got y={}",
            climber_tf.pos[1]
        );

        // 2. Steep 60° slope: character must NOT climb and MUST slide downhill with SLIDING_DOWN_SLOPE.
        let mut steep_ctrl = CharacterController2D::default();
        steep_ctrl.flags &= !CharacterController2DFlags::AUTOSTEP_ENABLED;
        steep_ctrl.set_desired_translation(Vec2::new(0.05, -0.1));
        let slider = spawn_kinematic_char_2d(
            &mut world,
            Vec3::new(14.5, 2.2, 0.0),
            Collider::ball(0.3),
            steep_ctrl,
        );
        let mut saw_sliding = false;
        let start_slider_x = 14.5;
        let start_slider_y = 2.2;
        for _ in 0..20 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
                .unwrap();
            let cc = *world.get::<CharacterController2D>(slider).unwrap().unwrap();
            if cc.is_sliding_down_slope() {
                saw_sliding = true;
            }
        }
        let slider_tf = *world.get::<Transform3D>(slider).unwrap().unwrap();
        assert!(saw_sliding, "steep 60° slope must set SLIDING_DOWN_SLOPE");
        assert!(
            slider_tf.pos[1] < start_slider_y && slider_tf.pos[0] < start_slider_x,
            "character on 60° slope must slide downhill (left & down), got {:?}",
            slider_tf.pos
        );

        // 3. Coyote time exact tick boundaries (coyote_max_ticks = 3).
        let mut coyote_ctrl = CharacterController2D {
            coyote_max_ticks: 3,
            jump_buffer_max_ticks: 3,
            ..Default::default()
        };
        coyote_ctrl.set_desired_translation(Vec2::new(0.0, 0.0));
        let jumper = spawn_kinematic_char_2d(
            &mut world,
            Vec3::new(31.5, 5.41, 0.0),
            Collider::cuboid_2d(0.4, 0.4),
            coyote_ctrl,
        );
        // Step 1 tick on ledge -> grounded, coyote = 3.
        backend
            .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
            .unwrap();
        let cc0 = *world.get::<CharacterController2D>(jumper).unwrap().unwrap();
        assert!(cc0.is_grounded());
        assert_eq!(cc0.coyote_remaining_ticks, 3);

        // Step off ledge -> airborne tick 1 (coyote 3 -> 2), tick 2 (coyote 2 -> 1).
        world
            .get_mut::<CharacterController2D>(jumper)
            .unwrap()
            .unwrap()
            .set_desired_translation(Vec2::new(1.5, 0.0));
        backend
            .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
            .unwrap();
        let cc1 = *world.get::<CharacterController2D>(jumper).unwrap().unwrap();
        assert!(!cc1.is_grounded());
        assert_eq!(cc1.coyote_remaining_ticks, 2);

        // Request jump while coyote_remaining_ticks > 0 -> consumes coyote jump immediately!
        {
            let cc = world
                .get_mut::<CharacterController2D>(jumper)
                .unwrap()
                .unwrap();
            cc.set_desired_translation(Vec2::new(0.0, -0.05));
            cc.request_jump();
        }
        backend
            .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
            .unwrap();
        let cc2 = *world.get::<CharacterController2D>(jumper).unwrap().unwrap();
        assert!(
            cc2.jump_consumed(),
            "coyote jump must fire while coyote > 0"
        );
        assert_eq!(cc2.coyote_remaining_ticks, 0);
        assert_eq!(cc2.jump_buffer_remaining_ticks, 0);

        // 4. Jump buffer exact tick boundaries: request jump 2 ticks before landing (max = 3).
        // Move jumper to y = 0.81 above ground (y_top = 0.0, half_height = 0.4 -> lands at 0.41).
        world.get_mut::<Transform3D>(jumper).unwrap().unwrap().pos = [35.0, 0.81, 0.0];
        // Request jump in midair while descending 0.2/tick (will land in 2 ticks!).
        {
            let cc = world
                .get_mut::<CharacterController2D>(jumper)
                .unwrap()
                .unwrap();
            cc.set_desired_translation(Vec2::new(0.0, -0.2));
            cc.request_jump();
        }
        // Tick 1: y = 0.61 (airborne), jump_buffer = 3, NOT consumed yet.
        backend
            .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
            .unwrap();
        let jb1 = *world.get::<CharacterController2D>(jumper).unwrap().unwrap();
        assert!(!jb1.is_grounded());
        assert!(!jb1.jump_consumed());
        assert_eq!(jb1.jump_buffer_remaining_ticks, 3);
        assert_eq!(jb1.flags & CharacterController2DFlags::JUMP_REQUESTED, 0);

        // Tick 2: y = 0.41 (lands!), jump_buffer decrements 3 -> 2 > 0, GROUNDED -> CONSUMED!
        backend
            .step(&mut world, &mut hierarchy, DT, [0.0, 0.0, 0.0])
            .unwrap();
        let jb2 = *world.get::<CharacterController2D>(jumper).unwrap().unwrap();
        assert!(jb2.is_grounded());
        assert!(
            jb2.jump_consumed(),
            "buffered jump must fire on landing tick"
        );
        assert_eq!(jb2.jump_buffer_remaining_ticks, 0);
    }

    #[test]
    fn frozen_pipeline_symmetry_and_kinematic_push_of_dynamic_body_2d() {
        let mut builder = StaticColliderSet2D::builder();
        builder.add_cuboid(Vec2::new(0.0, -0.5), Vec2::new(50.0, 0.5));
        let static_set = builder.build_arc().unwrap();

        let mut backend = PhysicsBackend2D::new(PhysicsPlane::XY, [0.0, -9.81, 0.0], static_set);
        let mut world = make_world_2d(PhysicsPlane::XY);
        world.resource_mut::<WorldProfileConfig>().unwrap().gravity = [0.0, -9.81, 0.0];
        let mut hierarchy = HierarchyCache::new();

        // 1. Two kinematic characters facing each other symmetrically at x = -1.0 and x = +1.0,
        //    both moving inward at 0.3/tick (they should stop symmetrically around x = +/- 0.51!).
        let mut left_ctrl = CharacterController2D::default();
        left_ctrl.set_desired_translation(Vec2::new(0.3, 0.0));
        let left_e = spawn_kinematic_char_2d(
            &mut world,
            Vec3::new(-1.0, 0.51, 0.0),
            Collider::cuboid_2d(0.4, 0.5),
            left_ctrl,
        );

        let mut right_ctrl = CharacterController2D::default();
        right_ctrl.set_desired_translation(Vec2::new(-0.3, 0.0));
        let right_e = spawn_kinematic_char_2d(
            &mut world,
            Vec3::new(1.0, 0.51, 0.0),
            Collider::cuboid_2d(0.4, 0.5),
            right_ctrl,
        );

        // Step 3 ticks -> both solve against frozen start-of-step QueryPipeline!
        for _ in 0..3 {
            backend
                .step(&mut world, &mut hierarchy, DT, [0.0, -9.81, 0.0])
                .unwrap();
        }
        let lx = world.get::<Transform3D>(left_e).unwrap().unwrap().pos[0];
        let rx = world.get::<Transform3D>(right_e).unwrap().unwrap().pos[0];
        assert!(
            (lx + rx).abs() < 1.0e-5,
            "frozen QueryPipeline must guarantee exact left/right symmetry: lx={lx}, rx={rx}"
        );

        // 2. Kinematic character pushing a dynamic rigid body via set_next_kinematic_translation.
        let mut pusher_ctrl = CharacterController2D::default();
        pusher_ctrl.set_desired_translation(Vec2::new(0.1, 0.0));
        let pusher = spawn_kinematic_char_2d(
            &mut world,
            Vec3::new(10.0, 0.51, 0.0),
            Collider::cuboid_2d(0.5, 0.5),
            pusher_ctrl,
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
                RigidBody::dynamic().with_flags(crate::RigidBodyFlags::LOCK_ROTATIONS),
            )
            .unwrap();
        world
            .insert(crate_e, Collider::cuboid_2d(0.5, 0.5).with_friction(0.1))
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
            "kinematic character must push dynamic crate via set_next_kinematic_translation: crate_x={pushed_crate_x}, pusher_x={pusher_x}"
        );
    }

    #[test]
    fn xz_top_down_and_standalone_character_preserve_visual_axes_and_emit_sorted_events() {
        let mut builder = StaticColliderSet2D::builder();
        // Tiled north wall along z = 2.0 (x in [0..4]) and east stopper wall at x = 4.0.
        for i in 0..4 {
            builder.add_cuboid(Vec2::new(i as f32 + 0.5, 2.5), Vec2::new(0.5, 0.5));
        }
        builder.add_cuboid(Vec2::new(4.5, 1.0), Vec2::new(0.5, 2.0));
        let static_set = builder.build_arc().unwrap();

        let mut backend = PhysicsBackend2D::new(PhysicsPlane::XZ, [0.0, 0.0, 0.0], static_set);
        let mut world = make_world_2d(PhysicsPlane::XZ);
        let mut hierarchy = HierarchyCache::new();

        // Standalone character (NO RigidBody): must move in XZ, preserve visual Y = 3.25 and scale!
        let mut ctrl = CharacterController2D::default();
        ctrl.set_desired_translation(Vec2::new(0.2, 0.1));
        let e = world.spawn();
        world
            .insert(
                e,
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.5, 3.25, 1.5),
                    tethys_core::math::Quat::IDENTITY,
                    Vec3::new(1.5, 2.0, 1.5),
                ),
            )
            .unwrap();
        world.insert(e, Collider::ball(0.4)).unwrap();
        world.insert(e, ctrl).unwrap();

        for _ in 0..25 {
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
            assert_eq!(
                evs, sorted,
                "CharacterCollisionEvents must be globally sorted"
            );
        }

        let tf = *world.get::<Transform3D>(e).unwrap().unwrap();
        assert_eq!(
            tf.pos[1], 3.25,
            "XZ controller must preserve visual Y elevation"
        );
        assert_eq!(
            tf.scale,
            [1.5, 2.0, 1.5],
            "standalone writeback must preserve scale"
        );
        assert!(
            tf.pos[0] > 3.5 && tf.pos[0] <= 3.61,
            "character must slide along tiled north wall and stop cleanly at east wall (~3.59), got {:?}",
            tf.pos
        );
        assert!(
            tf.pos[2] <= 1.61,
            "character must stay south of z=2.0 wall (~1.59), got {:?}",
            tf.pos
        );
    }

    #[test]
    fn dynamic_body_occluded_behind_solid_wall_emits_no_push_event_2d() {
        // Solid wall at x in [1.0..1.5], dynamic body behind it at x in [1.7..2.3].
        // Character sweeps from x = 0.0 with desired_translation = (+3.0, 0.0), so both
        // wall and occluded dynamic body fall inside the swept AABB, but only the wall is hit.
        let mut builder = StaticColliderSet2D::builder();
        builder.add_cuboid(Vec2::new(1.25, 0.5), Vec2::new(0.25, 2.0));
        let static_set = builder.build_arc().unwrap();

        let mut backend = PhysicsBackend2D::new(PhysicsPlane::XY, [0.0, 0.0, 0.0], static_set);
        let mut world = make_world_2d(PhysicsPlane::XY);
        let mut hierarchy = HierarchyCache::new();

        let mut ctrl = CharacterController2D::default();
        ctrl.set_desired_translation(Vec2::new(3.0, 0.0));
        let player = spawn_kinematic_char_2d(
            &mut world,
            Vec3::new(0.0, 0.5, 0.0),
            Collider::cuboid_2d(0.4, 0.4),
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
            .insert(occluded_dyn, Collider::cuboid_2d(0.3, 0.3))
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
