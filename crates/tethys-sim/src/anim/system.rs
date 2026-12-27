//! Deterministic `SimPhase::AnimationTick` execution: Q16 fixed-point `AnimPlayer` advancement,
//! sorted `AnimEvent` emission, and single-tick topological `SocketAttach` pose resolution.

use std::collections::BTreeMap;

use tethys_core::math::Mat4;
use tethys_ecs::{ComponentColumn, EntityId, SimComponent, World};

use crate::anim::AnimLibrary;
use crate::anim::clip::{AnimClip, Q16_ONE};
use crate::anim::skeleton::mat4_to_transform3d;
use crate::components::{
    ANIM_PLAYER_FLAG_FINISHED, ANIM_PLAYER_FLAG_PLAYING, AnimEvent, AnimPlayer, MAX_ATTACH_DEPTH,
    MAX_LOOPS_PER_TICK, Parent, SimClock, SocketAttach, Transform3D,
};
use crate::error::SimResult;

#[derive(Copy, Clone, Debug)]
enum AttachResolveState {
    Visiting,
    Resolved { mat: Mat4, depth: usize },
    Failed,
}

/// Evaluates `target`'s `socket_id` skeleton-local matrix at an explicit fixed-point
/// `(time_ticks, sub_tick_q16)` playback position on `target`'s active [`AnimPlayer`] clip.
fn evaluate_entity_socket_local_mat_at(
    world: &World,
    anim_library: &AnimLibrary,
    target: EntityId,
    socket_id: u32,
    time_ticks: u32,
    sub_tick_q16: u32,
) -> Option<Mat4> {
    if socket_id == 0 {
        return None;
    }
    let player = world.get::<AnimPlayer>(target).ok()??;
    if player.clip_handle == 0 {
        return None;
    }
    let clip = anim_library.clip(player.clip_handle)?;
    let skeleton_id = clip.skeleton_id?;
    let skeleton = anim_library.skeleton(skeleton_id)?;
    let sample_t = clip.sample_time_seconds(time_ticks, sub_tick_q16);
    let channel_map = anim_library.clip_channel_map(clip.handle);
    skeleton.evaluate_socket_local_mat4(socket_id, Some(clip), channel_map, sample_t)
}

/// Evaluates `target`'s `socket_id` skeleton-local matrix at `target`'s current [`AnimPlayer`]
/// `(time_ticks, sub_tick_q16)` pose.
fn evaluate_entity_socket_local_mat(
    world: &World,
    anim_library: &AnimLibrary,
    target: EntityId,
    socket_id: u32,
) -> Option<Mat4> {
    let player = world.get::<AnimPlayer>(target).ok()??;
    evaluate_entity_socket_local_mat_at(
        world,
        anim_library,
        target,
        socket_id,
        player.time_ticks,
        player.sub_tick_q16,
    )
}

/// Iteratively resolves `root_entity`'s world-space transform matrix (walking active
/// [`SocketAttach`] chains and [`Parent`] chains with cycle detection and `MAX_ATTACH_DEPTH`),
/// recording resolved `Transform3D` outputs for any resolved active [`SocketAttach`] entities
/// encountered along the way.
fn resolve_entity_world_mat(
    world: &World,
    anim_library: &AnimLibrary,
    root_entity: EntityId,
    states: &mut BTreeMap<EntityId, AttachResolveState>,
    resolved_attach_transforms: &mut BTreeMap<EntityId, Transform3D>,
    stack: &mut Vec<EntityId>,
) -> Option<(Mat4, usize)> {
    stack.clear();
    stack.push(root_entity);

    while let Some(&entity) = stack.last() {
        match states.get(&entity) {
            Some(AttachResolveState::Resolved { .. } | AttachResolveState::Failed) => {
                stack.pop();
                continue;
            }
            _ => {
                states.insert(entity, AttachResolveState::Visiting);
            }
        }

        if !world.is_alive(entity) {
            states.insert(entity, AttachResolveState::Failed);
            stack.pop();
            continue;
        }
        let Some(local_tf) = world.get::<Transform3D>(entity).ok().flatten().copied() else {
            states.insert(entity, AttachResolveState::Failed);
            stack.pop();
            continue;
        };

        let active_attach = world
            .get::<SocketAttach>(entity)
            .ok()
            .flatten()
            .copied()
            .filter(SocketAttach::is_active);

        let effective_parent = world
            .get::<Parent>(entity)
            .ok()
            .flatten()
            .map(|p| p.entity)
            .filter(|&p| world.is_alive(p) && world.get::<Transform3D>(p).ok().flatten().is_some());

        if let Some(attach) = active_attach {
            // If the socket-attached entity also has a live `Parent` with `Transform3D`, resolve
            // `parent_world` first so we can write `parent_world.inverse() * socket_world_mat`
            // into `Transform3D` and prevent `HierarchyCache::propagate` from double-transforming.
            let parent_world = if let Some(parent_entity) = effective_parent {
                match states.get(&parent_entity).copied() {
                    None => {
                        stack.push(parent_entity);
                        continue;
                    }
                    Some(AttachResolveState::Visiting | AttachResolveState::Failed) => {
                        states.insert(entity, AttachResolveState::Failed);
                        stack.pop();
                        continue;
                    }
                    Some(AttachResolveState::Resolved { mat, .. }) => Some(mat),
                }
            } else {
                None
            };

            let target = attach.target_entity;
            match states.get(&target).copied() {
                None => {
                    stack.push(target);
                    continue;
                }
                Some(AttachResolveState::Visiting | AttachResolveState::Failed) => {
                    states.insert(entity, AttachResolveState::Failed);
                    stack.pop();
                    continue;
                }
                Some(AttachResolveState::Resolved {
                    mat: target_mat,
                    depth: target_depth,
                }) => {
                    let depth = target_depth + 1;
                    if depth > MAX_ATTACH_DEPTH {
                        states.insert(entity, AttachResolveState::Failed);
                        stack.pop();
                        continue;
                    }
                    let Some(socket_local_mat) = evaluate_entity_socket_local_mat(
                        world,
                        anim_library,
                        target,
                        attach.socket_id,
                    ) else {
                        states.insert(entity, AttachResolveState::Failed);
                        stack.pop();
                        continue;
                    };
                    let socket_world_mat = target_mat * socket_local_mat;
                    if !socket_world_mat.is_finite() {
                        states.insert(entity, AttachResolveState::Failed);
                        stack.pop();
                        continue;
                    }

                    if let Some(parent_world_mat) = parent_world {
                        let det = parent_world_mat.determinant();
                        if !det.is_finite() || det.abs() <= 1e-12 {
                            states.insert(entity, AttachResolveState::Failed);
                            stack.pop();
                            continue;
                        }
                        let local_mat = parent_world_mat.inverse() * socket_world_mat;
                        let Some(attach_local_tf) = mat4_to_transform3d(local_mat) else {
                            states.insert(entity, AttachResolveState::Failed);
                            stack.pop();
                            continue;
                        };
                        resolved_attach_transforms.insert(entity, attach_local_tf);
                        states.insert(
                            entity,
                            AttachResolveState::Resolved {
                                mat: socket_world_mat,
                                depth,
                            },
                        );
                    } else {
                        let Some(world_tf) = mat4_to_transform3d(socket_world_mat) else {
                            states.insert(entity, AttachResolveState::Failed);
                            stack.pop();
                            continue;
                        };
                        let resolved_mat = world_tf.to_mat4();
                        if !resolved_mat.is_finite() {
                            states.insert(entity, AttachResolveState::Failed);
                            stack.pop();
                            continue;
                        }
                        resolved_attach_transforms.insert(entity, world_tf);
                        states.insert(
                            entity,
                            AttachResolveState::Resolved {
                                mat: resolved_mat,
                                depth,
                            },
                        );
                    }
                    stack.pop();
                    continue;
                }
            }
        }

        // Not actively socket-attached: resolve via live `Parent` chain if parent is alive and
        // owns a `Transform3D`.
        if let Some(parent_entity) = effective_parent {
            match states.get(&parent_entity).copied() {
                None => {
                    stack.push(parent_entity);
                    continue;
                }
                Some(AttachResolveState::Visiting | AttachResolveState::Failed) => {
                    states.insert(entity, AttachResolveState::Failed);
                    stack.pop();
                    continue;
                }
                Some(AttachResolveState::Resolved {
                    mat: parent_mat,
                    depth: parent_depth,
                }) => {
                    let local_mat = local_tf.to_mat4();
                    let world_mat = parent_mat * local_mat;
                    if !world_mat.is_finite() {
                        states.insert(entity, AttachResolveState::Failed);
                    } else {
                        states.insert(
                            entity,
                            AttachResolveState::Resolved {
                                mat: world_mat,
                                depth: parent_depth,
                            },
                        );
                    }
                    stack.pop();
                    continue;
                }
            }
        }

        let local_mat = local_tf.to_mat4();
        if !local_mat.is_finite() {
            states.insert(entity, AttachResolveState::Failed);
        } else {
            states.insert(
                entity,
                AttachResolveState::Resolved {
                    mat: local_mat,
                    depth: 0,
                },
            );
        }
        stack.pop();
    }

    match states.get(&root_entity).copied() {
        Some(AttachResolveState::Resolved { mat, depth }) => Some((mat, depth)),
        _ => None,
    }
}

/// Evaluates the deterministic world-space [`Transform3D`] of `socket_id` on `entity` at an
/// explicit fixed-point `(time_ticks, sub_tick_q16)` pose of `entity`'s active [`AnimPlayer`]
/// clip, resolving any `Parent` or `SocketAttach` ancestor chain (enforcing `MAX_ATTACH_DEPTH`
/// and cycle safety).
///
/// Use this helper in `ScriptPostPhysics` or post-step callbacks handling an [`AnimEvent`] so
/// the queried pose matches `ev.anim_tick` deterministically even after `SimPhase::AnimationTick`
/// has advanced `entity`'s [`AnimPlayer`] from tick `N` to `N + 1`.
///
/// Returns `None` if `entity` is dead, lacks [`Transform3D`], [`AnimPlayer`], or a valid
/// [`crate::anim::SimSkeleton`] containing `socket_id`, or if a cycle / depth overflow /
/// non-finite matrix is encountered.
pub fn socket_world_transform_at(
    world: &World,
    anim_library: &AnimLibrary,
    entity: EntityId,
    socket_id: u32,
    time_ticks: u32,
    sub_tick_q16: u32,
) -> Option<Transform3D> {
    if anim_library.is_empty() || socket_id == 0 || !world.is_alive(entity) {
        return None;
    }

    let mut states = BTreeMap::new();
    let mut resolved_attach = BTreeMap::new();
    let mut stack = Vec::new();
    let (entity_world_mat, _depth) = resolve_entity_world_mat(
        world,
        anim_library,
        entity,
        &mut states,
        &mut resolved_attach,
        &mut stack,
    )?;

    let socket_local_mat = evaluate_entity_socket_local_mat_at(
        world,
        anim_library,
        entity,
        socket_id,
        time_ticks,
        sub_tick_q16,
    )?;
    let socket_world_mat = entity_world_mat * socket_local_mat;
    mat4_to_transform3d(socket_world_mat)
}

/// Evaluates the deterministic world-space [`Transform3D`] of `socket_id` on `entity` at its
/// current [`AnimPlayer`] `(time_ticks, sub_tick_q16)` playback position, resolving any `Parent`
/// or `SocketAttach` ancestor chain (enforcing `MAX_ATTACH_DEPTH` and cycle safety).
///
/// Note on tick timing: during `SimPhase::AnimationTick`, [`SocketAttach`] entities are posed at
/// tick `N` before playing [`AnimPlayer`] components advance to tick `N + 1`. Calling this
/// function after `AnimationTick` therefore evaluates the advanced `N + 1` pose; to query the
/// exact tick-`N` pose matching an emitted [`AnimEvent`], use [`socket_world_transform_at`].
///
/// Returns `None` if `entity` is dead, lacks [`Transform3D`], [`AnimPlayer`], or a valid
/// [`crate::anim::SimSkeleton`] containing `socket_id`, or if a cycle / depth overflow /
/// non-finite matrix is encountered.
pub fn socket_world_transform(
    world: &World,
    anim_library: &AnimLibrary,
    entity: EntityId,
    socket_id: u32,
) -> Option<Transform3D> {
    if anim_library.is_empty() || socket_id == 0 || !world.is_alive(entity) {
        return None;
    }
    let player = world.get::<AnimPlayer>(entity).ok()??;
    socket_world_transform_at(
        world,
        anim_library,
        entity,
        socket_id,
        player.time_ticks,
        player.sub_tick_q16,
    )
}

#[inline]
fn speed_to_delta_q16(speed: f32, max_delta_q16: u64) -> u64 {
    let raw = (f64::from(speed) * (Q16_ONE as f64)).round();
    if !raw.is_finite() || raw >= (max_delta_q16 as f64) {
        max_delta_q16
    } else {
        (raw as u64).max(1)
    }
}

fn collect_markers_in_range(
    entity: EntityId,
    clip: &AnimClip,
    sim_tick: u64,
    start_q16: u64,
    end_q16: u64,
    end_inclusive: bool,
    out_events: &mut Vec<AnimEvent>,
) {
    for marker in &clip.markers {
        let marker_q16 = u64::from(marker.tick) * Q16_ONE;
        let in_range = if end_inclusive {
            marker_q16 >= start_q16 && marker_q16 <= end_q16
        } else {
            marker_q16 >= start_q16 && marker_q16 < end_q16
        };
        if in_range {
            out_events.push(AnimEvent {
                entity,
                clip_handle: clip.handle,
                event_id: marker.event_id,
                anim_tick: marker.tick,
                flags: 0,
                sim_tick,
            });
        }
    }
}

fn advance_single_player(
    entity: EntityId,
    player: &mut AnimPlayer,
    clip: &AnimClip,
    sim_tick: u64,
    out_events: &mut Vec<AnimEvent>,
) {
    if !player.is_playing() {
        return;
    }
    if !player.speed.is_finite() || player.speed <= 0.0 {
        // Non-finite or non-positive speed is a deterministic 0-tick no-op without mutating state.
        return;
    }

    let looping = player.is_looping();
    let duration_ticks = u64::from(clip.duration_ticks);

    // Zero-duration clip: emit tick-0 markers once if not already finished.
    if duration_ticks == 0 {
        if !player.is_finished() {
            collect_markers_in_range(entity, clip, sim_tick, 0, 0, true, out_events);
            player.time_ticks = 0;
            player.sub_tick_q16 = 0;
            if !looping {
                player.flags |= ANIM_PLAYER_FLAG_FINISHED;
                player.flags &= !ANIM_PLAYER_FLAG_PLAYING;
            }
        }
        return;
    }

    let dur_q16 = duration_ticks * Q16_ONE;

    if looping {
        let prev_q16 =
            (u64::from(player.time_ticks) * Q16_ONE + u64::from(player.sub_tick_q16)) % dur_q16;
        let max_delta_q16 = u64::from(MAX_LOOPS_PER_TICK) * dur_q16;
        let effective_delta = speed_to_delta_q16(player.speed, max_delta_q16);

        let mut cursor = prev_q16;
        let mut remaining = effective_delta;
        while remaining > 0 {
            let to_end = dur_q16 - cursor;
            let step = remaining.min(to_end);
            let seg_end = cursor + step;
            let end_inclusive = seg_end == dur_q16;
            collect_markers_in_range(
                entity,
                clip,
                sim_tick,
                cursor,
                seg_end,
                end_inclusive,
                out_events,
            );
            remaining -= step;
            cursor = if end_inclusive { 0 } else { seg_end };
        }

        player.time_ticks = (cursor / Q16_ONE) as u32;
        player.sub_tick_q16 = (cursor % Q16_ONE) as u32;
        player.flags &= !ANIM_PLAYER_FLAG_FINISHED;
    } else {
        let prev_q16 = u64::from(player.time_ticks) * Q16_ONE + u64::from(player.sub_tick_q16);
        if prev_q16 > dur_q16 || (player.is_finished() && prev_q16 == dur_q16) {
            player.time_ticks = clip.duration_ticks;
            player.sub_tick_q16 = 0;
            player.flags |= ANIM_PLAYER_FLAG_FINISHED;
            player.flags &= !ANIM_PLAYER_FLAG_PLAYING;
            return;
        }

        let max_delta_q16 = dur_q16.saturating_add(Q16_ONE);
        let delta_q16 = speed_to_delta_q16(player.speed, max_delta_q16);
        let next_q16 = prev_q16.saturating_add(delta_q16);

        if next_q16 >= dur_q16 {
            collect_markers_in_range(entity, clip, sim_tick, prev_q16, dur_q16, true, out_events);
            player.time_ticks = clip.duration_ticks;
            player.sub_tick_q16 = 0;
            player.flags |= ANIM_PLAYER_FLAG_FINISHED;
            player.flags &= !ANIM_PLAYER_FLAG_PLAYING;
        } else {
            collect_markers_in_range(
                entity, clip, sim_tick, prev_q16, next_q16, false, out_events,
            );
            player.time_ticks = (next_q16 / Q16_ONE) as u32;
            player.sub_tick_q16 = (next_q16 % Q16_ONE) as u32;
        }
    }
}

/// Executes the built-in deterministic animation step for `SimPhase::AnimationTick`:
/// 1. Resolves active [`SocketAttach`] hierarchies topologically in a single tick using each
///    target's current `(time_ticks, sub_tick_q16)` pose and writes updated canonical
///    [`Transform3D`]s so Phase 5 (`PhysicsStep`) immediately observes the posed sockets.
/// 2. Advances all playing [`AnimPlayer`] components in Q16 fixed-point ticks and collects
///    crossed marker [`AnimEvent`]s.
/// 3. Sorts collected [`AnimEvent`]s strictly by
///    `((entity.index, entity.generation), anim_tick, clip_handle, event_id)` and emits them via
///    `world.send_event(...)`.
///
/// Zero-cost fast path when `anim_library` is empty or no [`AnimPlayer`]/[`SocketAttach`] rows
/// exist.
pub fn step_animation_tick(world: &mut World, anim_library: &AnimLibrary) -> SimResult<()> {
    if anim_library.is_empty() {
        return Ok(());
    }

    let player_len = world
        .column(AnimPlayer::COMPONENT_ID)
        .map_or(0, ComponentColumn::len);
    let attach_len = world
        .column(SocketAttach::COMPONENT_ID)
        .map_or(0, ComponentColumn::len);
    if player_len == 0 && attach_len == 0 {
        return Ok(());
    }

    let sim_tick = world.resource::<SimClock>()?.tick();

    // Stage 1: Evaluate `SocketAttach` hierarchies topologically at pre-advance tick poses.
    if attach_len > 0 {
        let mut attach_entities = Vec::with_capacity(attach_len as usize);
        if let Some(col) = world.column(SocketAttach::COMPONENT_ID) {
            for &entity in col.dense_entities().iter() {
                if world.is_alive(entity) {
                    if let Some(sa) = col.get::<SocketAttach>(entity)? {
                        if sa.is_active() {
                            attach_entities.push(entity);
                        }
                    }
                }
            }
        }
        attach_entities.sort_unstable();

        if !attach_entities.is_empty() {
            let mut states = BTreeMap::new();
            let mut resolved_transforms = BTreeMap::new();
            let mut stack = Vec::new();
            for &entity in &attach_entities {
                let _ = resolve_entity_world_mat(
                    world,
                    anim_library,
                    entity,
                    &mut states,
                    &mut resolved_transforms,
                    &mut stack,
                );
            }

            // Write resolved world transforms in deterministic ascending `EntityId` order,
            // leaving clean pages untouched when canonical bytes did not change.
            for (entity, new_tf) in resolved_transforms {
                let changed = match world.get::<Transform3D>(entity)? {
                    Some(existing) => bytemuck::bytes_of(existing) != bytemuck::bytes_of(&new_tf),
                    None => false,
                };
                if changed {
                    if let Some(slot) = world.get_mut::<Transform3D>(entity)? {
                        *slot = new_tf;
                    }
                }
            }
        }
    }

    // Stage 2: Advance playing `AnimPlayer` entities and collect crossed `AnimEvent`s.
    if player_len > 0 {
        let mut player_entities = Vec::with_capacity(player_len as usize);
        if let Some(col) = world.column(AnimPlayer::COMPONENT_ID) {
            for &entity in col.dense_entities().iter() {
                if world.is_alive(entity) {
                    player_entities.push(entity);
                }
            }
        }
        player_entities.sort_unstable();

        let mut events: Vec<AnimEvent> = Vec::new();
        for entity in player_entities {
            let Some(mut player) = world.get::<AnimPlayer>(entity)?.copied() else {
                continue;
            };
            if !player.is_playing() || player.clip_handle == 0 {
                continue;
            }
            let Some(clip) = anim_library.clip(player.clip_handle) else {
                continue;
            };
            let before = player;
            advance_single_player(entity, &mut player, clip, sim_tick, &mut events);
            if bytemuck::bytes_of(&player) != bytemuck::bytes_of(&before) {
                if let Some(slot) = world.get_mut::<AnimPlayer>(entity)? {
                    *slot = player;
                }
            }
        }

        // Stage 3: Emit `AnimEvent`s in strict canonical total order independent of ECS iteration.
        events.sort_by_key(AnimEvent::sort_key);
        for ev in events {
            world.send_event(ev)?;
        }
    }

    Ok(())
}
