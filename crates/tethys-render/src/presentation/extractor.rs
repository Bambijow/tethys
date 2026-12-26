//! Read-only simulation-to-presentation temporal extractor and signed-TRS interpolator.
//!
//! [`PresentationExtractor`] consumes strictly `&SimWorld` (never `&mut SimWorld` or `&mut World`),
//! maintains per-entity temporal history for fixed-timestep render interpolation and 3D motion
//! vectors, suppresses duplicate one-shot events across same-tick sub-steps, garbage-collects
//! despawned entities via monotonic generation stamps, and performs reflection-safe TRS
//! interpolation (`Quat::slerp`) for negative-scale mirrored entities.

use std::collections::BTreeMap;
use std::sync::Arc;

use tethys_core::Handle;
use tethys_core::math::{Mat3, Mat4, Quat, Vec3, canonicalize_zero_f32};
use tethys_ecs::{EntityId, World};
use tethys_sim::{
    GlobalTransform3D, PhysicsPlane, SimError, SimWorld, Transform3D, UiRect, UiTextSpec, UiTree,
    WorldProfile,
};

use crate::error::{RenderError, RenderResult};
use crate::presentation::frame::{
    AnimationPoseRef, AudioCmd, DirectionalLight, ExtractedEntity, PresentationAuxInputs,
    PresentationFrame, PunctualLight, SpriteCardInstance, UiRenderPrimitive,
    canonicalize_reactive_weight, sort_punctual_lights, sort_sprite_cards,
    validate_ui_scale_factor,
};
use crate::scene::camera::RenderCamera;

/// Minimum absolute upper-left 3x3 determinant required for TRS decomposition.
const TRS_DET_EPSILON: f32 = 1e-6;

/// Minimum positive column scale magnitude required for TRS decomposition.
const TRS_SCALE_EPSILON: f32 = 1e-6;

/// Maximum allowed dot product between normalized basis columns before a matrix is
/// classified as non-TRS (sheared).
const TRS_ORTHO_EPSILON: f32 = 1e-3;

/// Maximum allowed deviation from an affine bottom row `[0, 0, 0, 1]`.
const TRS_AFFINE_ROW_EPSILON: f32 = 1e-4;

/// Default logical UI viewport dimensions used when [`PresentationExtractor::extract_from_world`]
/// is invoked with `ui_tree: None`.
const DEFAULT_HEADLESS_VIEWPORT: [f32; 2] = [1280.0, 720.0];

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum TickTransition {
    Reset,
    Advance,
    SameTickSubStep,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum SpriteTemporalKey {
    Entity(EntityId),
    SortId(u64),
}

#[derive(Copy, Clone, Debug)]
struct EntityHistoryEntry {
    sim_prev: GlobalTransform3D,
    sim_curr: GlobalTransform3D,
    last_rendered: GlobalTransform3D,
    last_pose: Option<AnimationPoseRef>,
    last_seen_temporal_frame: u64,
}

#[derive(Copy, Clone, Debug)]
struct SpriteHistoryEntry {
    last_rendered: GlobalTransform3D,
    last_rendered_uv_rect: [f32; 4],
    last_seen_temporal_frame: u64,
}

#[inline]
fn canonicalize_ui_rect(mut rect: UiRect) -> UiRect {
    rect.x = canonicalize_zero_f32(rect.x);
    rect.y = canonicalize_zero_f32(rect.y);
    rect.w = canonicalize_zero_f32(rect.w);
    rect.h = canonicalize_zero_f32(rect.h);
    rect
}

#[inline]
fn canonicalize_ui_text_spec(mut text: UiTextSpec) -> UiTextSpec {
    text.font_size = canonicalize_zero_f32(text.font_size);
    if let Some(ratio) = &mut text.line_height_ratio {
        *ratio = canonicalize_zero_f32(*ratio);
    }
    if let Some(ratio) = &mut text.advance_ratio {
        *ratio = canonicalize_zero_f32(*ratio);
    }
    text
}

/// Decomposes an affine 4x4 column-major transform matrix into `(translation, rotation, scale)`,
/// supporting negative-determinant mirrored transforms via X-column negation.
///
/// Returns `None` if `mat` is non-finite, non-affine, singular/degenerate (`|det| <= 1e-6`),
/// or contains non-TRS shear (`|dot| > 1e-3` between normalized basis columns).
///
/// When `det < -1e-6`, column 0 (the X axis) is negated so the orthonormal basis has positive
/// determinant (`det > 0`) for valid unit quaternion construction, and the returned scale carries
/// the reflection in `scale.x = -sx`.
pub fn decompose_signed_trs(mat: Mat4) -> Option<(Vec3, Quat, Vec3)> {
    if !mat.is_finite() {
        return None;
    }

    // Reject non-affine / projective matrices.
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

    let scale = if mirrored {
        Vec3::new(-sx, sy, sz)
    } else {
        Vec3::new(sx, sy, sz)
    };

    Some((pos, rot, scale))
}

/// Interpolates between two world-space [`GlobalTransform3D`] matrices at factor `alpha` in `[0, 1]`.
///
/// Uses reflection-safe signed-TRS decomposition ([`decompose_signed_trs`]) with linear
/// translation/scale interpolation and shortest-arc [`Quat::slerp`], canonicalizing `-0.0 -> +0.0`.
///
/// If either matrix is singular/degenerate or sheared (i.e. `decompose_signed_trs` returns `None`),
/// snaps cleanly to `curr` (canonicalized) and never falls back to component-wise matrix `lerp`.
pub fn interpolate_global_transform(
    prev: GlobalTransform3D,
    curr: GlobalTransform3D,
    alpha: f32,
) -> GlobalTransform3D {
    let alpha = canonicalize_zero_f32(alpha);
    if let (Some((prev_pos, prev_rot, prev_scale)), Some((curr_pos, curr_rot, curr_scale))) = (
        decompose_signed_trs(prev.to_mat4()),
        decompose_signed_trs(curr.to_mat4()),
    ) {
        let pos = prev_pos.lerp(curr_pos, alpha);
        let scale = prev_scale.lerp(curr_scale, alpha);
        let target_rot = if prev_rot.dot(curr_rot) < 0.0 {
            -curr_rot
        } else {
            curr_rot
        };
        let rot = prev_rot.slerp(target_rot, alpha).normalize();
        if pos.is_finite() && scale.is_finite() && rot.is_finite() {
            return GlobalTransform3D::from_mat4(Mat4::from_scale_rotation_translation(
                scale, rot, pos,
            ));
        }
    }

    let mut snapped = curr;
    snapped.canonicalize();
    snapped
}

/// Read-only temporal extractor converting `&SimWorld` into immutable [`PresentationFrame`] snapshots.
///
/// Sole owner of presentation-plane temporal history: tracks per-entity `(sim_prev, sim_curr,
/// last_rendered, last_pose)` and per-sprite `(last_rendered, last_rendered_uv_rect)` caches keyed
/// by generational [`EntityId`] (falling back to `sort_id` for synthetic non-entity cards),
/// anchors previous camera/transforms/poses/UVs to the last extracted render frame
/// (`temporal_frame_index`), sweeps despawned entries in-place via epoch tags, stamps newly
/// spawned or recycled generational slots with `reactive_weight = 1.0`, suppresses duplicate
/// one-shot events across same-tick sub-steps, and reuses internal joint-palette buffer capacity.
#[derive(Clone, Debug, Default)]
pub struct PresentationExtractor {
    last_tick: Option<u64>,
    prev_sim_tick: u64,
    temporal_frame_index: u64,
    last_camera: Option<RenderCamera>,
    history: BTreeMap<EntityId, EntityHistoryEntry>,
    sprite_history: BTreeMap<SpriteTemporalKey, SpriteHistoryEntry>,
    last_joint_palettes: Vec<Mat4>,
    prev_joint_palettes_scratch: Vec<Mat4>,
}

impl PresentationExtractor {
    /// Creates a fresh [`PresentationExtractor`] with empty temporal history.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all retained temporal caches, previous camera, and joint-palette history while
    /// preserving internal vector capacity so the next extraction begins from a clean `Reset`.
    pub fn reset(&mut self) {
        self.last_tick = None;
        self.prev_sim_tick = 0;
        self.temporal_frame_index = 0;
        self.last_camera = None;
        self.history.clear();
        self.sprite_history.clear();
        self.last_joint_palettes.clear();
        self.prev_joint_palettes_scratch.clear();
    }

    /// Returns the number of live entities currently retained in the temporal history table.
    #[inline]
    pub fn tracked_entity_count(&self) -> usize {
        self.history.len()
    }

    /// Returns the number of live sprite cards currently retained in the temporal history table.
    #[inline]
    pub fn tracked_sprite_count(&self) -> usize {
        self.sprite_history.len()
    }

    /// Returns the most recently extracted monotonic rendered-frame index (`0` before or after `Reset`).
    #[inline]
    pub const fn temporal_frame_index(&self) -> u64 {
        self.temporal_frame_index
    }

    /// Returns the most recently extracted simulation tick, or `None` prior to the first extraction.
    #[inline]
    pub const fn last_tick(&self) -> Option<u64> {
        self.last_tick
    }

    /// Extracts an immutable [`PresentationFrame`] from `&SimWorld` at interpolation factor `alpha`
    /// with empty [`PresentationAuxInputs`].
    ///
    /// Returns [`RenderError::InvalidAlpha`] (`ERR_RENDER_INVALID_ALPHA`) if `alpha` is non-finite
    /// or outside `[0.0, 1.0]`.
    pub fn extract(&mut self, sim: &SimWorld, alpha: f32) -> RenderResult<PresentationFrame> {
        let aux = PresentationAuxInputs::default();
        self.extract_with_aux(sim, alpha, &aux)
    }

    /// Extracts an immutable [`PresentationFrame`] from `&SimWorld` and read-only
    /// [`PresentationAuxInputs`] at interpolation factor `alpha`.
    ///
    /// Routes directly through [`Self::extract_from_world`] so `SimWorld` and reconstructed
    /// `&tethys_ecs::World` extractions share one canonical implementation.
    ///
    /// Returns [`RenderError::InvalidAlpha`] (`ERR_RENDER_INVALID_ALPHA`) if `alpha` is non-finite
    /// or outside `[0.0, 1.0]`.
    pub fn extract_with_aux(
        &mut self,
        sim: &SimWorld,
        alpha: f32,
        aux: &PresentationAuxInputs,
    ) -> RenderResult<PresentationFrame> {
        let tick = sim.tick()?;
        let profile_cfg = sim.profile_config()?;
        let profile = profile_cfg.world_profile()?;
        let physics_plane = profile_cfg.plane()?;
        let mut frame = self.extract_from_world(
            sim.world(),
            tick,
            profile,
            physics_plane,
            Some(sim.ui_tree()),
            alpha,
            aux,
        )?;
        if frame.static_colliders_3d.is_none()
            && let Some(backend_3d) = sim.backend_3d()
        {
            frame.static_colliders_3d = Some(Arc::clone(backend_3d.static_set()));
        }
        Ok(frame)
    }

    /// Extracts an immutable [`PresentationFrame`] directly from a read-only `&tethys_ecs::World`,
    /// explicit simulation tick/profile metadata, optional `&tethys_sim::UiTree`, and
    /// [`PresentationAuxInputs`] at interpolation factor `alpha`.
    ///
    /// When `ui_tree` is `None`, `viewport` defaults to `[1280.0, 720.0]` and `ui_primitives` is
    /// empty.
    ///
    /// Returns [`RenderError::InvalidAlpha`] (`ERR_RENDER_INVALID_ALPHA`) if `alpha` is non-finite
    /// or outside `[0.0, 1.0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_from_world(
        &mut self,
        world: &World,
        tick: u64,
        profile: WorldProfile,
        physics_plane: PhysicsPlane,
        ui_tree: Option<&UiTree>,
        alpha: f32,
        aux: &PresentationAuxInputs,
    ) -> RenderResult<PresentationFrame> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(RenderError::invalid_alpha(format!(
                "alpha must be finite and within [0.0, 1.0], got {alpha}"
            )));
        }
        let alpha = canonicalize_zero_f32(alpha);
        let scale_factor = validate_ui_scale_factor(aux.scale_factor)?;

        let palette_len = aux.joint_palettes.len();
        for (&entity, pose) in &aux.animation_poses {
            let count = pose.joint_count as usize;
            let offset = pose.joint_palette_offset as usize;
            if count > crate::scene::skinning::MAX_SKIN_JOINTS {
                return Err(RenderError::invalid_skeleton(format!(
                    "entity {entity:?} AnimationPoseRef joint_count ({count}) exceeds MAX_SKIN_JOINTS ({})",
                    crate::scene::skinning::MAX_SKIN_JOINTS
                )));
            }
            let end = offset.checked_add(count).ok_or_else(|| {
                RenderError::invalid_skeleton(format!(
                    "entity {entity:?} AnimationPoseRef joint_palette_offset ({offset}) + joint_count ({count}) overflowed usize"
                ))
            })?;
            if end > palette_len {
                return Err(RenderError::invalid_skeleton(format!(
                    "entity {entity:?} AnimationPoseRef slice [{offset}..{end}) exceeds aux.joint_palettes.len() ({palette_len})"
                )));
            }
        }

        let new_tick = tick;

        let transition = match self.last_tick {
            None => TickTransition::Reset,
            Some(last) if new_tick == last => TickTransition::SameTickSubStep,
            Some(last) if last < u64::MAX && new_tick == last + 1 => TickTransition::Advance,
            Some(_) => TickTransition::Reset,
        };

        let (reset_history, prev_tick, emit_one_shot_events) = match transition {
            TickTransition::Reset => (true, new_tick, true),
            TickTransition::Advance => (false, self.last_tick.unwrap_or(new_tick), true),
            TickTransition::SameTickSubStep => (false, self.prev_sim_tick, false),
        };

        let prev_temporal_frame = self.temporal_frame_index;
        let current_temporal_frame = if reset_history {
            0
        } else {
            prev_temporal_frame.wrapping_add(1)
        };

        if reset_history {
            self.history.clear();
            self.sprite_history.clear();
            self.last_joint_palettes.clear();
        }

        let prev_camera = if reset_history {
            None
        } else {
            self.last_camera
        };

        let joint_palettes = PresentationFrame::canonicalize_joint_palettes(&aux.joint_palettes);
        self.prev_joint_palettes_scratch.clear();

        let mut entities = Vec::new();
        for entity in world.iter_entities() {
            let sim_curr = if let Some(global) = world
                .get::<GlobalTransform3D>(entity)
                .map_err(SimError::from)?
            {
                let mut canonical = *global;
                canonical.canonicalize();
                canonical
            } else if let Some(local) = world.get::<Transform3D>(entity).map_err(SimError::from)? {
                GlobalTransform3D::from_mat4(local.to_mat4())
            } else {
                continue;
            };

            let prev_entry = if reset_history {
                None
            } else {
                self.history
                    .get(&entity)
                    .copied()
                    .filter(|entry| entry.last_seen_temporal_frame == prev_temporal_frame)
            };
            let is_first_seen = prev_entry.is_none();

            let (sim_prev, effective_sim_curr, world_transform, prev_world_transform) =
                match (transition, prev_entry) {
                    (TickTransition::Advance, Some(prev)) => {
                        let sim_prev = prev.sim_curr;
                        let rendered_curr = interpolate_global_transform(sim_prev, sim_curr, alpha);
                        (sim_prev, sim_curr, rendered_curr, prev.last_rendered)
                    }
                    (TickTransition::SameTickSubStep, Some(prev)) => {
                        let rendered_curr =
                            interpolate_global_transform(prev.sim_prev, prev.sim_curr, alpha);
                        (
                            prev.sim_prev,
                            prev.sim_curr,
                            rendered_curr,
                            prev.last_rendered,
                        )
                    }
                    // Reset or first-seen / spawned / recycled generational EntityId snaps cleanly.
                    _ => (sim_curr, sim_curr, sim_curr, sim_curr),
                };

            let stable_name = world.stable_name(entity).map(str::to_owned);
            let visible = aux.visibility.get(&entity).copied().unwrap_or(true);
            let cast_shadows = aux.cast_shadows.get(&entity).copied().unwrap_or(true);
            let receive_shadows = aux.receive_shadows.get(&entity).copied().unwrap_or(true);
            let mesh_handle = aux
                .mesh_handles
                .get(&entity)
                .copied()
                .unwrap_or(Handle::INVALID);
            let material_handle = aux
                .material_handles
                .get(&entity)
                .copied()
                .unwrap_or(Handle::INVALID);
            let sdf_handle = aux
                .sdf_handles
                .get(&entity)
                .copied()
                .unwrap_or(Handle::INVALID);
            let flipbook = aux.flipbooks.get(&entity).copied().map(|mut fb| {
                if !emit_one_shot_events || is_first_seen {
                    fb.changed_this_frame = false;
                }
                fb
            });
            let animation_pose = aux
                .animation_poses
                .get(&entity)
                .copied()
                .map(AnimationPoseRef::canonicalized);

            let prev_animation_pose = if let Some(curr_pose) = animation_pose {
                let prev_offset =
                    u32::try_from(self.prev_joint_palettes_scratch.len()).map_err(|_| {
                        RenderError::invalid_skeleton(
                            "prev_joint_palettes buffer offset exceeded u32::MAX",
                        )
                    })?;
                let prev_from_history = prev_entry.and_then(|entry| entry.last_pose).filter(|pp| {
                    let off = pp.joint_palette_offset as usize;
                    let cnt = pp.joint_count as usize;
                    pp.joint_count == curr_pose.joint_count
                        && off
                            .checked_add(cnt)
                            .is_some_and(|end| end <= self.last_joint_palettes.len())
                });
                if let Some(pp) = prev_from_history {
                    let off = pp.joint_palette_offset as usize;
                    let end = off + (pp.joint_count as usize);
                    self.prev_joint_palettes_scratch
                        .extend_from_slice(&self.last_joint_palettes[off..end]);
                    Some(AnimationPoseRef {
                        joint_palette_offset: prev_offset,
                        ..pp
                    })
                } else {
                    let off = curr_pose.joint_palette_offset as usize;
                    let end = off + (curr_pose.joint_count as usize);
                    self.prev_joint_palettes_scratch
                        .extend_from_slice(&joint_palettes[off..end]);
                    Some(AnimationPoseRef {
                        joint_palette_offset: prev_offset,
                        ..curr_pose
                    })
                }
            } else {
                None
            };

            let mut reactive_weight = canonicalize_reactive_weight(
                aux.reactive_weights.get(&entity).copied().unwrap_or(0.0),
            );
            if (!reset_history && is_first_seen) || flipbook.is_some_and(|fb| fb.changed_this_frame)
            {
                reactive_weight = 1.0;
            }

            self.history.insert(
                entity,
                EntityHistoryEntry {
                    sim_prev,
                    sim_curr: effective_sim_curr,
                    last_rendered: world_transform,
                    last_pose: animation_pose,
                    last_seen_temporal_frame: current_temporal_frame,
                },
            );

            entities.push(ExtractedEntity {
                entity,
                stable_name,
                sim_prev_transform: sim_prev,
                sim_curr_transform: effective_sim_curr,
                world_transform,
                prev_world_transform,
                visible,
                cast_shadows,
                receive_shadows,
                mesh_handle,
                material_handle,
                sdf_handle,
                flipbook,
                animation_pose,
                prev_animation_pose,
                reactive_weight,
            });
        }

        // Purge despawned or non-transform entities in-place so stale history never leaks or aliases.
        self.history
            .retain(|_, entry| entry.last_seen_temporal_frame == current_temporal_frame);

        let audio_commands = if emit_one_shot_events {
            aux.audio_commands
                .iter()
                .copied()
                .map(AudioCmd::canonicalized)
                .collect()
        } else {
            Vec::new()
        };

        let (viewport, ui_primitives) = if let Some(tree) = ui_tree {
            let raw_viewport = tree.viewport();
            let vp = [
                canonicalize_zero_f32(raw_viewport[0]),
                canonicalize_zero_f32(raw_viewport[1]),
            ];
            let mut prims: Vec<UiRenderPrimitive> = tree
                .nodes()
                .iter()
                .filter(|node| node.effective_visible)
                .map(|node| UiRenderPrimitive {
                    node_index: node.index,
                    node_id_hash: node.node_id_hash,
                    id: node.id.clone(),
                    rect: canonicalize_ui_rect(node.rect),
                    clip_rect: canonicalize_ui_rect(node.clip_rect),
                    effective_z_index: node.effective_z_index,
                    paint_order: node.paint_order,
                    text: node.text.clone().map(canonicalize_ui_text_spec),
                })
                .collect();
            prims.sort_by_key(|prim| (prim.effective_z_index, prim.paint_order));
            (vp, prims)
        } else {
            (DEFAULT_HEADLESS_VIEWPORT, Vec::new())
        };

        let camera = aux.camera.canonicalized();
        let environment = aux.environment.canonicalized();
        let directional_light = aux.directional_light.map(DirectionalLight::canonicalized);
        let mut punctual_lights: Vec<PunctualLight> = aux
            .punctual_lights
            .iter()
            .copied()
            .map(PunctualLight::canonicalized)
            .collect();
        sort_punctual_lights(&mut punctual_lights, Vec3::from_array(camera.position));

        let mut sprite_cards: Vec<SpriteCardInstance> = aux
            .sprite_cards
            .iter()
            .cloned()
            .map(SpriteCardInstance::canonicalized)
            .collect();
        sort_sprite_cards(&mut sprite_cards);

        for card in &mut sprite_cards {
            let key = card.entity_id.map_or(
                SpriteTemporalKey::SortId(card.sort_id),
                SpriteTemporalKey::Entity,
            );
            let prev_entry = if reset_history {
                None
            } else {
                self.sprite_history
                    .get(&key)
                    .copied()
                    .filter(|entry| entry.last_seen_temporal_frame == prev_temporal_frame)
            };

            if let Some(eid) = card.entity_id
                && let Some(&override_w) = aux.reactive_weights.get(&eid)
            {
                card.reactive_weight = card
                    .reactive_weight
                    .max(canonicalize_reactive_weight(override_w));
            }

            if let Some(prev) = prev_entry {
                card.prev_world_transform = prev.last_rendered;
                let uv_changed = card.uv_rect != prev.last_rendered_uv_rect;
                let aux_fb_changed = emit_one_shot_events
                    && card.entity_id.is_some_and(|eid| {
                        aux.flipbooks
                            .get(&eid)
                            .is_some_and(|fb| fb.changed_this_frame)
                    });
                card.flipbook_changed_this_frame = uv_changed
                    || aux_fb_changed
                    || (emit_one_shot_events && card.flipbook_changed_this_frame);
                if card.flipbook_changed_this_frame {
                    card.reactive_weight = 1.0;
                }
            } else {
                // First-seen / spawn / recycled generational EntityId / Reset.
                card.prev_world_transform = card.world_transform;
                card.flipbook_changed_this_frame = false;
                if !reset_history {
                    card.reactive_weight = 1.0;
                }
            }

            self.sprite_history.insert(
                key,
                SpriteHistoryEntry {
                    last_rendered: card.world_transform,
                    last_rendered_uv_rect: card.uv_rect,
                    last_seen_temporal_frame: current_temporal_frame,
                },
            );
        }

        // Sweep despawned sprites in-place (zero per-frame BTreeMap reallocation).
        self.sprite_history
            .retain(|_, entry| entry.last_seen_temporal_frame == current_temporal_frame);

        let prev_joint_palettes = if self.prev_joint_palettes_scratch.is_empty() {
            Vec::new()
        } else {
            self.prev_joint_palettes_scratch.clone()
        };

        // Reuse internal joint-palette capacity across frames.
        self.last_joint_palettes.clear();
        self.last_joint_palettes.extend_from_slice(&joint_palettes);

        self.temporal_frame_index = current_temporal_frame;
        self.last_camera = Some(camera);
        self.last_tick = Some(new_tick);
        self.prev_sim_tick = prev_tick;

        let ui_visuals = aux
            .ui_visuals
            .iter()
            .map(|(&hash, style)| (hash, style.canonicalized()))
            .collect();

        Ok(PresentationFrame {
            tick: new_tick,
            prev_tick,
            alpha,
            reset_history,
            profile,
            physics_plane,
            viewport,
            entities,
            ui_primitives,
            audio_commands,
            camera,
            prev_camera,
            environment,
            directional_light,
            punctual_lights,
            sprite_cards,
            joint_palettes,
            prev_joint_palettes,
            temporal_frame_index: current_temporal_frame,
            ui_visuals,
            scale_factor,
            render_profile: aux.render_profile,
            debug_view: aux.debug_view,
            static_colliders_3d: aux.static_colliders_3d.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use core::f32::consts::{FRAC_PI_2, PI};

    use tethys_core::Handle;
    use tethys_core::math::{Mat3, Mat4, Quat, Vec3};
    use tethys_sim::{
        GlobalTransform3D, PhysicsPlane, SimWorld, Transform3D, WorldProfile, WorldProfileConfig,
    };

    use super::*;
    use crate::error::RenderErrorCode;
    use crate::presentation::frame::{FlipbookRenderState, MaterialTag, MeshTag, SoundTag};

    fn assert_vec3_approx(actual: Vec3, expected: Vec3, eps: f32) {
        assert!(
            (actual - expected).length() <= eps,
            "expected {expected:?}, got {actual:?} (diff={})",
            (actual - expected).length()
        );
    }

    fn spawn_entity_at(sim: &mut SimWorld, name: Option<&str>, pos: Vec3) -> EntityId {
        let entity = match name {
            Some(n) => sim.world_mut().spawn_named(n).expect("spawn named"),
            None => sim.world_mut().spawn(),
        };
        let tf = Transform3D::from_translation(pos);
        sim.world_mut()
            .insert(entity, tf)
            .expect("insert Transform3D");
        sim.world_mut()
            .insert(entity, GlobalTransform3D::from_mat4(tf.to_mat4()))
            .expect("insert GlobalTransform3D");
        entity
    }

    #[test]
    fn extraction_is_strictly_read_only_and_preserves_sim_state_hash() {
        let mut sim = SimWorld::builder()
            .profile(WorldProfileConfig::hd_2d(PhysicsPlane::XZ))
            .build()
            .expect("build SimWorld");
        let e1 = spawn_entity_at(&mut sim, Some("hero"), Vec3::new(1.0, 2.0, 3.0));
        let _ = sim.step().expect("step 1");

        let hash_before = sim.state_hash();
        let mut extractor = PresentationExtractor::new();
        let frame = extractor.extract(&sim, 0.5).expect("extract frame");
        let hash_after = sim.state_hash();

        assert_eq!(hash_before, hash_after);
        assert_eq!(frame.tick, 1);
        assert_eq!(frame.prev_tick, 1);
        assert!(frame.reset_history);
        assert_eq!(frame.profile, WorldProfile::Hd2D);
        assert_eq!(frame.physics_plane, PhysicsPlane::XZ);
        assert_eq!(frame.entities.len(), 1);
        assert_eq!(frame.entities[0].entity, e1);
        assert_eq!(frame.entities[0].stable_name.as_deref(), Some("hero"));
    }

    #[test]
    fn rejects_invalid_alpha_with_err_render_invalid_alpha() {
        let sim = SimWorld::builder().build().expect("build SimWorld");
        let mut extractor = PresentationExtractor::new();

        for bad_alpha in [
            -0.01_f32,
            1.01_f32,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let err = extractor
                .extract(&sim, bad_alpha)
                .expect_err("expected invalid alpha error");
            assert_eq!(err.error_code(), RenderErrorCode::ErrRenderInvalidAlpha);
            assert_eq!(err.code(), "ERR_RENDER_INVALID_ALPHA");
            assert_eq!(extractor.last_tick(), None);
            assert_eq!(extractor.tracked_entity_count(), 0);
        }

        // `-0.0` is valid and canonicalized to `+0.0`.
        let frame = extractor.extract(&sim, -0.0).expect("extract at -0.0");
        assert_eq!(frame.alpha.to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn normal_tick_advance_interpolates_across_alpha_values_and_falls_back_to_transform3d() {
        for alpha in [0.0_f32, 0.25, 0.5, 1.0] {
            let mut sim = SimWorld::builder().build().expect("build SimWorld");
            let e_global = spawn_entity_at(&mut sim, Some("global_e"), Vec3::new(0.0, 0.0, 0.0));

            // Entity with Transform3D only (no GlobalTransform3D yet before step).
            let e_local_only = sim.world_mut().spawn_named("local_only").expect("spawn");
            sim.world_mut()
                .insert(
                    e_local_only,
                    Transform3D::from_translation(Vec3::new(10.0, 0.0, 0.0)),
                )
                .expect("insert local Transform3D");

            // Non-spatial entity (no transform) should be ignored.
            let _e_logic = sim.world_mut().spawn_named("logic_only").expect("spawn");

            let mut extractor = PresentationExtractor::new();
            let f0 = extractor.extract(&sim, 0.0).expect("extract tick 0");
            assert!(f0.reset_history);
            assert_eq!(f0.entities.len(), 2);
            assert!(f0.entities[0].entity < f0.entities[1].entity);
            assert_vec3_approx(
                f0.entities[1].world_transform.translation(),
                Vec3::new(10.0, 0.0, 0.0),
                1e-5,
            );

            // Advance to tick 1 and move entities.
            sim.world_mut()
                .insert(
                    e_global,
                    Transform3D::from_translation(Vec3::new(10.0, 20.0, 30.0)),
                )
                .expect("move e_global");
            sim.world_mut()
                .insert(
                    e_local_only,
                    Transform3D::from_translation(Vec3::new(20.0, 0.0, 0.0)),
                )
                .expect("move e_local_only");
            let _ = sim.step().expect("step to tick 1");

            let f1 = extractor.extract(&sim, alpha).expect("extract tick 1");
            assert!(!f1.reset_history);
            assert_eq!(f1.prev_tick, 0);
            assert_eq!(f1.tick, 1);

            let g = &f1.entities[0];
            assert_eq!(g.entity, e_global);
            assert_vec3_approx(g.sim_prev_transform.translation(), Vec3::ZERO, 1e-5);
            assert_vec3_approx(
                g.sim_curr_transform.translation(),
                Vec3::new(10.0, 20.0, 30.0),
                1e-5,
            );
            assert_vec3_approx(
                g.world_transform.translation(),
                Vec3::new(10.0 * alpha, 20.0 * alpha, 30.0 * alpha),
                1e-4,
            );
            assert_vec3_approx(g.prev_world_transform.translation(), Vec3::ZERO, 1e-5);

            let l = &f1.entities[1];
            assert_eq!(l.entity, e_local_only);
            assert_vec3_approx(
                l.world_transform.translation(),
                Vec3::new(10.0 + 10.0 * alpha, 0.0, 0.0),
                1e-4,
            );
        }
    }

    #[test]
    fn same_tick_substepping_advances_smoothly_and_suppresses_duplicate_one_shot_events() {
        let mut sim = SimWorld::builder().build().expect("build SimWorld");
        let e = spawn_entity_at(&mut sim, Some("runner"), Vec3::new(0.0, 0.0, 0.0));

        let mut extractor = PresentationExtractor::new();
        let _ = extractor.extract(&sim, 0.0).expect("tick 0 baseline");

        // Advance simulation to tick 1.
        sim.world_mut()
            .insert(e, Transform3D::from_translation(Vec3::new(8.0, 0.0, 0.0)))
            .expect("move runner");
        let _ = sim.step().expect("step to tick 1");

        let mut aux = PresentationAuxInputs::default();
        aux.mesh_handles
            .insert(e, Handle::<MeshTag>::new(1, 1).expect("mesh"));
        aux.material_handles
            .insert(e, Handle::<MaterialTag>::new(2, 1).expect("material"));
        aux.flipbooks.insert(
            e,
            FlipbookRenderState {
                flipbook_handle: Handle::new(5, 1).expect("flipbook"),
                frame_index: 3,
                changed_this_frame: true,
            },
        );
        aux.audio_commands.push(AudioCmd {
            tick: 1,
            entity_id: e,
            event_id: 99,
            sound_handle: Handle::<SoundTag>::new(7, 1).expect("sound"),
            pos: [8.0, 0.0, 0.0],
            volume: 1.0,
            pitch: 1.0,
        });

        // First presentation of tick 1 at alpha = 0.25.
        let sub1 = extractor
            .extract_with_aux(&sim, 0.25, &aux)
            .expect("tick 1 sub-step 0.25");
        assert!(!sub1.reset_history);
        assert_eq!(sub1.prev_tick, 0);
        assert_eq!(sub1.tick, 1);
        assert_eq!(sub1.audio_commands.len(), 1);
        assert!(
            sub1.entities[0]
                .flipbook
                .expect("flipbook")
                .changed_this_frame
        );
        assert_vec3_approx(
            sub1.entities[0].world_transform.translation(),
            Vec3::new(2.0, 0.0, 0.0),
            1e-4,
        );
        assert_vec3_approx(
            sub1.entities[0].prev_world_transform.translation(),
            Vec3::new(0.0, 0.0, 0.0),
            1e-4,
        );

        // Second presentation of the SAME tick 1 at alpha = 0.75.
        let sub2 = extractor
            .extract_with_aux(&sim, 0.75, &aux)
            .expect("tick 1 sub-step 0.75");
        assert!(!sub2.reset_history);
        assert_eq!(sub2.prev_tick, 0);
        assert_eq!(sub2.tick, 1);
        assert!(
            sub2.audio_commands.is_empty(),
            "same-tick sub-step must suppress duplicate AudioCmd"
        );
        assert!(
            !sub2.entities[0]
                .flipbook
                .expect("flipbook")
                .changed_this_frame,
            "same-tick sub-step must suppress changed_this_frame"
        );
        assert_vec3_approx(
            sub2.entities[0].world_transform.translation(),
            Vec3::new(6.0, 0.0, 0.0),
            1e-4,
        );
        assert_vec3_approx(
            sub2.entities[0].prev_world_transform.translation(),
            Vec3::new(2.0, 0.0, 0.0),
            1e-4,
        );
        assert_ne!(
            sub2.entities[0].prev_world_transform,
            sub2.entities[0].world_transform
        );
    }

    #[test]
    fn rollback_and_multi_tick_jump_reset_history_and_snap_prev_to_curr() {
        let mut sim = SimWorld::builder()
            .checkpoint_slots(4)
            .build()
            .expect("build SimWorld");
        let e = spawn_entity_at(&mut sim, Some("actor"), Vec3::new(1.0, 0.0, 0.0));
        let _ = sim.capture_checkpoint(0).expect("checkpoint tick 0");

        let mut extractor = PresentationExtractor::new();
        let _ = extractor.extract(&sim, 0.0).expect("tick 0");

        // Advance to tick 1, then tick 2.
        sim.world_mut()
            .insert(e, Transform3D::from_translation(Vec3::new(5.0, 0.0, 0.0)))
            .expect("move tick 1");
        let _ = sim.step().expect("step 1");
        let f1 = extractor.extract(&sim, 0.5).expect("extract tick 1");
        assert!(!f1.reset_history);

        sim.world_mut()
            .insert(e, Transform3D::from_translation(Vec3::new(9.0, 0.0, 0.0)))
            .expect("move tick 2");
        let _ = sim.step().expect("step 2");
        let f2 = extractor.extract(&sim, 0.5).expect("extract tick 2");
        assert!(!f2.reset_history);

        // Rollback to tick 0 (`new_tick < last_tick`).
        let restored_tick = sim.restore_checkpoint(0).expect("restore tick 0");
        assert_eq!(restored_tick, 0);
        let f_rollback = extractor.extract(&sim, 0.5).expect("extract rollback");
        assert!(f_rollback.reset_history);
        assert_eq!(f_rollback.tick, 0);
        assert_eq!(f_rollback.prev_tick, 0);
        assert_eq!(
            f_rollback.entities[0].sim_prev_transform,
            f_rollback.entities[0].sim_curr_transform
        );
        assert_eq!(
            f_rollback.entities[0].prev_world_transform,
            f_rollback.entities[0].world_transform
        );
        assert_vec3_approx(
            f_rollback.entities[0].world_transform.translation(),
            Vec3::new(1.0, 0.0, 0.0),
            1e-5,
        );

        // Multi-tick jump from tick 0 -> tick 3 (`new_tick > last_tick + 1`).
        sim.world_mut()
            .insert(e, Transform3D::from_translation(Vec3::new(30.0, 0.0, 0.0)))
            .expect("move tick 3");
        let _ = sim.step_n(3).expect("step 3 ticks");
        let f_jump = extractor.extract(&sim, 0.5).expect("extract jump");
        assert!(f_jump.reset_history);
        assert_eq!(f_jump.tick, 3);
        assert_eq!(f_jump.prev_tick, 3);
        assert_eq!(
            f_jump.entities[0].sim_prev_transform,
            f_jump.entities[0].sim_curr_transform
        );
        assert_eq!(
            f_jump.entities[0].prev_world_transform,
            f_jump.entities[0].world_transform
        );
        assert_vec3_approx(
            f_jump.entities[0].world_transform.translation(),
            Vec3::new(30.0, 0.0, 0.0),
            1e-5,
        );
    }

    #[test]
    fn despawned_and_recycled_entity_ids_are_garbage_collected_without_aliasing() {
        let mut sim = SimWorld::builder().build().expect("build SimWorld");
        let e1 = spawn_entity_at(&mut sim, Some("old"), Vec3::new(100.0, 0.0, 0.0));
        let e2 = spawn_entity_at(&mut sim, Some("keeper"), Vec3::new(0.0, 5.0, 0.0));

        let mut extractor = PresentationExtractor::new();
        let _ = extractor.extract(&sim, 0.0).expect("tick 0");
        assert_eq!(extractor.tracked_entity_count(), 2);

        // Despawn e1 and step to tick 1: tracked count must drop to 1.
        sim.world_mut().despawn(e1).expect("despawn e1");
        let _ = sim.step().expect("step 1");
        let f1 = extractor.extract(&sim, 0.5).expect("tick 1");
        assert_eq!(f1.entities.len(), 1);
        assert_eq!(f1.entities[0].entity, e2);
        assert_eq!(extractor.tracked_entity_count(), 1);

        // Spawn a new entity that recycles e1's slot with a new generation at a different position.
        let e_recycled = spawn_entity_at(&mut sim, Some("recycled"), Vec3::new(-25.0, 0.0, 0.0));
        assert_eq!(e_recycled.index, e1.index);
        assert_ne!(e_recycled.generation, e1.generation);

        let _ = sim.step().expect("step 2");
        let f2 = extractor.extract(&sim, 0.5).expect("tick 2");
        assert_eq!(extractor.tracked_entity_count(), 2);

        let recycled_out = f2
            .entities
            .iter()
            .find(|ent| ent.entity == e_recycled)
            .expect("recycled entity present");
        // Must snap to its spawn position, NOT interpolate from e1's old x=100.0!
        assert_eq!(
            recycled_out.sim_prev_transform,
            recycled_out.sim_curr_transform
        );
        assert_vec3_approx(
            recycled_out.world_transform.translation(),
            Vec3::new(-25.0, 0.0, 0.0),
            1e-5,
        );
    }

    #[test]
    fn mirrored_negative_scale_rotating_entity_interpolates_without_collapse_or_nan() {
        for angle in [FRAC_PI_2, PI] {
            let prev = GlobalTransform3D::from_mat4(Mat4::from_scale_rotation_translation(
                Vec3::new(-1.0, 1.0, 1.0),
                Quat::IDENTITY,
                Vec3::new(0.0, 0.0, 0.0),
            ));
            let curr = GlobalTransform3D::from_mat4(Mat4::from_scale_rotation_translation(
                Vec3::new(-1.0, 1.0, 1.0),
                Quat::from_rotation_z(angle),
                Vec3::new(4.0, 0.0, 0.0),
            ));

            let mid = interpolate_global_transform(prev, curr, 0.5);
            let mid_mat = mid.to_mat4();
            assert!(mid_mat.is_finite(), "interpolated matrix must be finite");

            let upper3 = Mat3::from_cols(
                mid_mat.x_axis.truncate(),
                mid_mat.y_axis.truncate(),
                mid_mat.z_axis.truncate(),
            );
            let det = upper3.determinant();
            assert!(
                (det + 1.0).abs() < 1e-4,
                "mirrored determinant must remain -1.0 (non-zero, no collapse), got {det}"
            );
            assert!((mid_mat.x_axis.truncate().length() - 1.0).abs() < 1e-4);
            assert!((mid_mat.y_axis.truncate().length() - 1.0).abs() < 1e-4);
            assert!((mid_mat.z_axis.truncate().length() - 1.0).abs() < 1e-4);
            assert_vec3_approx(mid.translation(), Vec3::new(2.0, 0.0, 0.0), 1e-4);
        }
    }

    #[test]
    fn degenerate_singular_and_sheared_matrices_snap_cleanly_to_curr() {
        let valid_curr = GlobalTransform3D::from_mat4(Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::IDENTITY,
            Vec3::new(7.0, 8.0, 9.0),
        ));

        // 1. Singular (zero scale) prev matrix.
        let singular_prev = GlobalTransform3D::from_mat4(Mat4::from_scale_rotation_translation(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::new(1.0, 2.0, 3.0),
        ));
        assert!(decompose_signed_trs(singular_prev.to_mat4()).is_none());
        let snapped_singular = interpolate_global_transform(singular_prev, valid_curr, 0.5);
        assert_eq!(snapped_singular, valid_curr);

        // 2. Sheared non-TRS prev matrix (column 1 tilted into X).
        let sheared_mat = Mat4::from_cols_array(&[
            1.0, 0.0, 0.0, 0.0, // col 0
            0.5, 1.0, 0.0, 0.0, // col 1 (sheared!)
            0.0, 0.0, 1.0, 0.0, // col 2
            1.0, 2.0, 3.0, 1.0, // col 3
        ]);
        assert!(decompose_signed_trs(sheared_mat).is_none());
        let sheared_prev = GlobalTransform3D::from_mat4(sheared_mat);
        let snapped_sheared = interpolate_global_transform(sheared_prev, valid_curr, 0.5);
        assert_eq!(snapped_sheared, valid_curr);
    }

    #[test]
    fn ui_tree_extraction_filters_hidden_nodes_and_sorts_by_z_index_then_paint_order() {
        let ui_json = r#"{
            "schema_version": 1,
            "root": {
                "id": "root",
                "z_index": 0,
                "children": [
                    {
                        "id": "high_z_first",
                        "z_index": 10,
                        "text": { "content": "Top" }
                    },
                    {
                        "id": "hidden_branch",
                        "visible": false,
                        "z_index": 5,
                        "children": [
                            {
                                "id": "hidden_child",
                                "visible": true
                            }
                        ]
                    },
                    {
                        "id": "mid_z_a",
                        "z_index": 2
                    },
                    {
                        "id": "low_z",
                        "z_index": -3
                    },
                    {
                        "id": "mid_z_b",
                        "z_index": 2
                    }
                ]
            }
        }"#;

        let sim = SimWorld::builder()
            .ui_viewport(1920.0, 1080.0)
            .ui_json(ui_json)
            .build()
            .expect("build SimWorld with UI");

        let mut extractor = PresentationExtractor::new();
        let frame = extractor.extract(&sim, 0.0).expect("extract UI frame");

        assert_eq!(frame.viewport, [1920.0, 1080.0]);
        let ids: Vec<&str> = frame.ui_primitives.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["low_z", "root", "mid_z_a", "mid_z_b", "high_z_first"]
        );

        // Verify strictly non-decreasing (effective_z_index, paint_order).
        for pair in frame.ui_primitives.windows(2) {
            assert!(
                (pair[0].effective_z_index, pair[0].paint_order)
                    < (pair[1].effective_z_index, pair[1].paint_order)
            );
        }
        assert_eq!(
            frame
                .ui_primitives
                .last()
                .and_then(|p| p.text.as_ref())
                .map(|t| t.content.as_str()),
            Some("Top")
        );
    }

    #[test]
    fn extract_with_aux_rejects_out_of_bounds_animation_pose_ref() {
        let mut sim = SimWorld::builder().build().expect("build SimWorld");
        let entity = sim.world_mut().spawn();
        sim.world_mut()
            .insert(entity, Transform3D::IDENTITY)
            .expect("insert transform");

        let mut extractor = PresentationExtractor::new();

        // 1. Slice offset + count exceeds aux.joint_palettes.len().
        let mut aux_oob = PresentationAuxInputs {
            joint_palettes: vec![Mat4::IDENTITY; 4],
            ..PresentationAuxInputs::default()
        };
        aux_oob.animation_poses.insert(
            entity,
            AnimationPoseRef {
                clip_hash: 0xABCD,
                normalized_time: 0.25,
                joint_palette_offset: 3,
                joint_count: 2,
            },
        );
        let err = extractor
            .extract_with_aux(&sim, 0.0, &aux_oob)
            .expect_err("out-of-bounds AnimationPoseRef must be rejected");
        assert_eq!(err.error_code(), RenderErrorCode::ErrRenderInvalidSkeleton);

        // 2. joint_count exceeds MAX_SKIN_JOINTS even when joint_palettes is large enough.
        let mut aux_too_many = PresentationAuxInputs {
            joint_palettes: vec![Mat4::IDENTITY; crate::scene::skinning::MAX_SKIN_JOINTS + 1],
            ..PresentationAuxInputs::default()
        };
        aux_too_many.animation_poses.insert(
            entity,
            AnimationPoseRef {
                clip_hash: 0x1234,
                normalized_time: 0.5,
                joint_palette_offset: 0,
                joint_count: (crate::scene::skinning::MAX_SKIN_JOINTS + 1) as u16,
            },
        );
        let err = extractor
            .extract_with_aux(&sim, 0.0, &aux_too_many)
            .expect_err("AnimationPoseRef exceeding MAX_SKIN_JOINTS must be rejected");
        assert_eq!(err.error_code(), RenderErrorCode::ErrRenderInvalidSkeleton);

        // 3. Valid in-bounds slice succeeds.
        let mut aux_ok = PresentationAuxInputs {
            joint_palettes: vec![Mat4::IDENTITY; 4],
            ..PresentationAuxInputs::default()
        };
        aux_ok.animation_poses.insert(
            entity,
            AnimationPoseRef {
                clip_hash: 0x5678,
                normalized_time: 0.5,
                joint_palette_offset: 2,
                joint_count: 2,
            },
        );
        let frame = extractor
            .extract_with_aux(&sim, 0.0, &aux_ok)
            .expect("in-bounds AnimationPoseRef must succeed");
        assert_eq!(frame.entities.len(), 1);
        assert_eq!(
            frame.entities[0]
                .animation_pose
                .unwrap()
                .joint_palette_offset,
            2
        );
        assert_eq!(frame.entities[0].animation_pose.unwrap().joint_count, 2);
    }

    #[test]
    fn extract_from_world_supports_standalone_world_and_matches_extract_with_aux() {
        use crate::screenshot::DebugView;

        let mut sim = SimWorld::builder()
            .profile(WorldProfileConfig::hd_2d(PhysicsPlane::XZ))
            .build()
            .expect("build SimWorld");
        let e = spawn_entity_at(&mut sim, Some("crystal"), Vec3::new(3.0, 4.0, -5.0));
        let _ = sim.step().expect("step 1");

        let aux = PresentationAuxInputs {
            debug_view: DebugView::Normals,
            ..PresentationAuxInputs::default()
        };

        let mut ext_sim = PresentationExtractor::new();
        let frame_sim = ext_sim
            .extract_with_aux(&sim, 0.5, &aux)
            .expect("extract_with_aux");

        let mut ext_world = PresentationExtractor::new();
        let frame_world_with_ui = ext_world
            .extract_from_world(
                sim.world(),
                sim.tick().expect("tick"),
                WorldProfile::Hd2D,
                PhysicsPlane::XZ,
                Some(sim.ui_tree()),
                0.5,
                &aux,
            )
            .expect("extract_from_world with Some(ui_tree)");
        assert_eq!(frame_sim, frame_world_with_ui);
        assert_eq!(frame_world_with_ui.debug_view, DebugView::Normals);

        // Standalone world extraction without a UiTree defaults viewport to [1280.0, 720.0].
        let mut ext_headless = PresentationExtractor::new();
        let frame_no_ui = ext_headless
            .extract_from_world(
                sim.world(),
                42,
                WorldProfile::Full3D,
                PhysicsPlane::XZ,
                None,
                1.0,
                &aux,
            )
            .expect("extract_from_world with ui_tree = None");
        assert_eq!(frame_no_ui.tick, 42);
        assert_eq!(frame_no_ui.profile, WorldProfile::Full3D);
        assert_eq!(frame_no_ui.viewport, [1280.0, 720.0]);
        assert!(frame_no_ui.ui_primitives.is_empty());
        assert_eq!(frame_no_ui.debug_view, DebugView::Normals);
        assert_eq!(frame_no_ui.entities.len(), 1);
        assert_eq!(frame_no_ui.entities[0].entity, e);
        assert_eq!(
            frame_no_ui.entities[0].stable_name.as_deref(),
            Some("crystal")
        );
    }

    #[test]
    fn temporal_frame_index_prev_camera_and_reset_align_to_rendered_frames() {
        let mut sim = SimWorld::builder().build().expect("build SimWorld");
        let _e = spawn_entity_at(&mut sim, Some("hero"), Vec3::ZERO);

        let mut extractor = PresentationExtractor::new();
        let cam0 = RenderCamera {
            position: [0.0, 2.0, 5.0],
            ..RenderCamera::default()
        };
        let cam1 = RenderCamera {
            position: [1.0, 2.0, 5.0],
            ..RenderCamera::default()
        };
        let cam2 = RenderCamera {
            position: [2.0, 2.0, 5.0],
            ..RenderCamera::default()
        };

        // Frame 0 (Reset): temporal_frame_index == 0, prev_camera == None.
        let aux0 = PresentationAuxInputs {
            camera: cam0,
            ..PresentationAuxInputs::default()
        };
        let f0 = extractor.extract_with_aux(&sim, 0.0, &aux0).expect("f0");
        assert!(f0.reset_history);
        assert_eq!(f0.temporal_frame_index, 0);
        assert_eq!(f0.prev_camera, None);

        // Advance to tick 1, sub-step 1: temporal_frame_index == 1, prev_camera == Some(cam0).
        let _ = sim.step().expect("step 1");
        let aux1 = PresentationAuxInputs {
            camera: cam1,
            ..PresentationAuxInputs::default()
        };
        let f1 = extractor.extract_with_aux(&sim, 0.25, &aux1).expect("f1");
        assert!(!f1.reset_history);
        assert_eq!(f1.temporal_frame_index, 1);
        assert_eq!(f1.prev_camera, Some(cam0.canonicalized()));

        // SameTickSubStep on tick 1: temporal_frame_index == 2, prev_camera == Some(cam1) (last rendered!).
        let aux2 = PresentationAuxInputs {
            camera: cam2,
            ..PresentationAuxInputs::default()
        };
        let f2 = extractor.extract_with_aux(&sim, 0.75, &aux2).expect("f2");
        assert!(!f2.reset_history);
        assert_eq!(f2.temporal_frame_index, 2);
        assert_eq!(f2.prev_camera, Some(cam1.canonicalized()));
        assert_eq!(extractor.temporal_frame_index(), 2);

        // Explicit reset clears caches & resets temporal_frame_index so next extraction is a clean Reset.
        extractor.reset();
        assert_eq!(extractor.tracked_entity_count(), 0);
        assert_eq!(extractor.tracked_sprite_count(), 0);
        assert_eq!(extractor.temporal_frame_index(), 0);
        assert_eq!(extractor.last_tick(), None);

        let f_after_reset = extractor
            .extract_with_aux(&sim, 0.5, &aux2)
            .expect("f_after_reset");
        assert!(f_after_reset.reset_history);
        assert_eq!(f_after_reset.temporal_frame_index, 0);
        assert_eq!(f_after_reset.prev_camera, None);
    }

    #[test]
    fn first_seen_and_recycled_entity_sets_reactive_weight_and_tracks_prev_joint_palettes() {
        let mut sim = SimWorld::builder().build().expect("build SimWorld");
        let e_old = spawn_entity_at(&mut sim, Some("old"), Vec3::new(10.0, 0.0, 0.0));
        let e_keep = spawn_entity_at(&mut sim, Some("keep"), Vec3::new(0.0, 0.0, 0.0));

        let mut extractor = PresentationExtractor::new();

        let mat_a0 = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));
        let mat_a1 = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0));
        let mut aux0 = PresentationAuxInputs {
            joint_palettes: vec![mat_a0, mat_a1],
            ..PresentationAuxInputs::default()
        };
        aux0.animation_poses.insert(
            e_keep,
            AnimationPoseRef {
                clip_hash: 11,
                normalized_time: 0.1,
                joint_palette_offset: 0,
                joint_count: 2,
            },
        );
        let f0 = extractor.extract_with_aux(&sim, 0.0, &aux0).expect("f0");
        assert!(f0.reset_history);
        // On Reset, reactive_weight is 0.0 (reset_history already discards history) and prev_pose == curr_pose.
        let keep0 = f0.entities.iter().find(|e| e.entity == e_keep).unwrap();
        assert_eq!(keep0.reactive_weight, 0.0);
        let prev_pose0 = keep0.prev_animation_pose.expect("prev pose on reset");
        assert_eq!(
            &f0.prev_joint_palettes[prev_pose0.joint_palette_offset as usize
                ..(prev_pose0.joint_palette_offset as usize + prev_pose0.joint_count as usize)],
            &[mat_a0, mat_a1]
        );

        // Despawn e_old and immediately recycle its slot with a new generation on tick 1.
        sim.world_mut().despawn(e_old).expect("despawn e_old");
        let e_new = spawn_entity_at(&mut sim, Some("recycled"), Vec3::new(-5.0, 0.0, 0.0));
        assert_eq!(e_new.index, e_old.index);
        assert_ne!(e_new.generation, e_old.generation);
        let _ = sim.step().expect("step 1");

        let mat_b0 = Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0));
        let mat_b1 = Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0));
        let mat_new = Mat4::from_translation(Vec3::new(9.0, 0.0, 0.0));
        let mut aux1 = PresentationAuxInputs {
            joint_palettes: vec![mat_b0, mat_b1, mat_new],
            ..PresentationAuxInputs::default()
        };
        aux1.animation_poses.insert(
            e_keep,
            AnimationPoseRef {
                clip_hash: 11,
                normalized_time: 0.2,
                joint_palette_offset: 0,
                joint_count: 2,
            },
        );
        aux1.animation_poses.insert(
            e_new,
            AnimationPoseRef {
                clip_hash: 22,
                normalized_time: 0.0,
                joint_palette_offset: 2,
                joint_count: 1,
            },
        );

        let f1 = extractor.extract_with_aux(&sim, 0.5, &aux1).expect("f1");
        assert!(!f1.reset_history);

        // Consecutive entity keeps reactive_weight == 0.0 and gets previous rendered frame's joint palette [mat_a0, mat_a1].
        let keep1 = f1.entities.iter().find(|e| e.entity == e_keep).unwrap();
        assert_eq!(keep1.reactive_weight, 0.0);
        let kp1 = keep1.prev_animation_pose.expect("keep prev pose");
        assert_eq!(
            &f1.prev_joint_palettes[kp1.joint_palette_offset as usize
                ..(kp1.joint_palette_offset as usize + kp1.joint_count as usize)],
            &[mat_a0, mat_a1]
        );

        // Recycled/spawned entity snaps prev == curr, copies curr pose into prev_joint_palettes, and forces reactive_weight == 1.0!
        let new1 = f1.entities.iter().find(|e| e.entity == e_new).unwrap();
        assert_eq!(new1.prev_world_transform, new1.world_transform);
        assert_eq!(new1.reactive_weight, 1.0);
        let np1 = new1.prev_animation_pose.expect("new prev pose");
        assert_eq!(
            &f1.prev_joint_palettes[np1.joint_palette_offset as usize
                ..(np1.joint_palette_offset as usize + np1.joint_count as usize)],
            &[mat_new]
        );

        // Next SameTickSubStep: e_new is now consecutive (reactive_weight drops to 0.0) and e_keep's
        // prev_joint_palettes advances to [mat_b0, mat_b1] (previous rendered frame, not raw tick!).
        let f1_sub = extractor
            .extract_with_aux(&sim, 0.75, &aux1)
            .expect("f1_sub");
        let new1_sub = f1_sub.entities.iter().find(|e| e.entity == e_new).unwrap();
        assert_eq!(new1_sub.reactive_weight, 0.0);
        let keep1_sub = f1_sub.entities.iter().find(|e| e.entity == e_keep).unwrap();
        let kp1_sub = keep1_sub.prev_animation_pose.expect("keep sub prev pose");
        assert_eq!(
            &f1_sub.prev_joint_palettes[kp1_sub.joint_palette_offset as usize
                ..(kp1_sub.joint_palette_offset as usize + kp1_sub.joint_count as usize)],
            &[mat_b0, mat_b1]
        );
    }

    #[test]
    fn sprite_temporal_tracking_aligns_flipbook_uv_changes_sweeps_despawns_and_marks_spawns_reactive()
     {
        let mut sim = SimWorld::builder().build().expect("build SimWorld");
        let e_sprite = spawn_entity_at(&mut sim, Some("sprite_actor"), Vec3::ZERO);

        let mut extractor = PresentationExtractor::new();

        // Tick 0 (Reset): one entity-owned sprite and one synthetic sort_id sprite.
        let tf0 = GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)));
        let aux0 = PresentationAuxInputs {
            sprite_cards: vec![
                SpriteCardInstance {
                    sort_id: 10,
                    entity_id: Some(e_sprite),
                    world_transform: tf0,
                    uv_rect: [0.0, 0.0, 0.5, 1.0],
                    ..SpriteCardInstance::default()
                },
                SpriteCardInstance {
                    sort_id: 20,
                    entity_id: None,
                    world_transform: tf0,
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    ..SpriteCardInstance::default()
                },
            ],
            ..PresentationAuxInputs::default()
        };
        let f0 = extractor.extract_with_aux(&sim, 0.0, &aux0).expect("f0");
        assert_eq!(extractor.tracked_sprite_count(), 2);
        assert_eq!(f0.sprite_cards[0].prev_world_transform, tf0);
        assert!(!f0.sprite_cards[0].flipbook_changed_this_frame);
        assert_eq!(f0.sprite_cards[0].reactive_weight, 0.0);

        // Tick 1 sub-step 1 (Advance):
        // - e_sprite moves to x=2 and changes uv_rect -> prev == tf0, flipbook_changed == true, reactive == 1.0.
        // - synthetic sprite 20 is despawned -> swept in-place.
        // - new synthetic sprite 30 spawns -> prev == curr, flipbook_changed == false, reactive == 1.0!
        let _ = sim.step().expect("step 1");
        let tf1 = GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)));
        let tf_new = GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0)));
        let aux1 = PresentationAuxInputs {
            sprite_cards: vec![
                SpriteCardInstance {
                    sort_id: 10,
                    entity_id: Some(e_sprite),
                    world_transform: tf1,
                    uv_rect: [0.5, 0.0, 1.0, 1.0],
                    ..SpriteCardInstance::default()
                },
                SpriteCardInstance {
                    sort_id: 30,
                    entity_id: None,
                    world_transform: tf_new,
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    ..SpriteCardInstance::default()
                },
            ],
            ..PresentationAuxInputs::default()
        };
        let f1 = extractor.extract_with_aux(&sim, 0.25, &aux1).expect("f1");
        assert_eq!(extractor.tracked_sprite_count(), 2);
        assert_eq!(f1.sprite_cards[0].prev_world_transform, tf0);
        assert!(f1.sprite_cards[0].flipbook_changed_this_frame);
        assert_eq!(f1.sprite_cards[0].reactive_weight, 1.0);

        assert_eq!(f1.sprite_cards[1].sort_id, 30);
        assert_eq!(f1.sprite_cards[1].prev_world_transform, tf_new);
        assert!(!f1.sprite_cards[1].flipbook_changed_this_frame);
        assert_eq!(f1.sprite_cards[1].reactive_weight, 1.0);

        // Tick 1 sub-step 2 (SameTickSubStep):
        // - e_sprite moves to x=3 with SAME uv_rect -> prev == tf1 (previous rendered frame!),
        //   flipbook_changed clears to false, reactive_weight == 0.0!
        // - sprite 30 is now consecutive -> reactive_weight == 0.0.
        let tf2 = GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)));
        let aux2 = PresentationAuxInputs {
            sprite_cards: vec![
                SpriteCardInstance {
                    sort_id: 10,
                    entity_id: Some(e_sprite),
                    world_transform: tf2,
                    uv_rect: [0.5, 0.0, 1.0, 1.0],
                    ..SpriteCardInstance::default()
                },
                SpriteCardInstance {
                    sort_id: 30,
                    entity_id: None,
                    world_transform: tf_new,
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    ..SpriteCardInstance::default()
                },
            ],
            ..PresentationAuxInputs::default()
        };
        let f2 = extractor.extract_with_aux(&sim, 0.75, &aux2).expect("f2");
        assert_eq!(f2.sprite_cards[0].prev_world_transform, tf1);
        assert!(!f2.sprite_cards[0].flipbook_changed_this_frame);
        assert_eq!(f2.sprite_cards[0].reactive_weight, 0.0);
        assert_eq!(f2.sprite_cards[1].reactive_weight, 0.0);
    }
}
