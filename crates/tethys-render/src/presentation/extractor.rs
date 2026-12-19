//! Read-only simulation-to-presentation temporal extractor and signed-TRS interpolator.
//!
//! [`PresentationExtractor`] consumes strictly `&SimWorld` (never `&mut SimWorld` or `&mut World`),
//! maintains per-entity temporal history for fixed-timestep render interpolation and 3D motion
//! vectors, suppresses duplicate one-shot events across same-tick sub-steps, garbage-collects
//! despawned entities via monotonic generation stamps, and performs reflection-safe TRS
//! interpolation (`Quat::slerp`) for negative-scale mirrored entities.

use std::collections::BTreeMap;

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
    PresentationFrame, PunctualLight, SpriteCardInstance, UiRenderPrimitive, sort_punctual_lights,
    sort_sprite_cards, validate_ui_scale_factor,
};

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

#[derive(Copy, Clone, Debug)]
struct EntityHistoryEntry {
    sim_prev: GlobalTransform3D,
    sim_curr: GlobalTransform3D,
    last_rendered: GlobalTransform3D,
    last_seen_generation: u64,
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
/// Tracks per-entity `(sim_prev, sim_curr, last_rendered)` transform history across ticks and
/// same-tick sub-steps, discriminates normal advances from rollbacks/jumps and unlocked-FPS
/// sub-stepping, and garbage-collects despawned entity entries via a monotonic extraction generation.
#[derive(Clone, Debug, Default)]
pub struct PresentationExtractor {
    last_tick: Option<u64>,
    prev_sim_tick: u64,
    extraction_generation: u64,
    history: BTreeMap<EntityId, EntityHistoryEntry>,
}

impl PresentationExtractor {
    /// Creates a fresh [`PresentationExtractor`] with empty temporal history.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of live entities currently retained in the temporal history table.
    #[inline]
    pub fn tracked_entity_count(&self) -> usize {
        self.history.len()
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
        self.extract_from_world(
            sim.world(),
            tick,
            profile,
            physics_plane,
            Some(sim.ui_tree()),
            alpha,
            aux,
        )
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

        let current_generation = self.extraction_generation.wrapping_add(1);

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

            let (sim_prev, effective_sim_curr, world_transform, prev_world_transform) =
                match transition {
                    TickTransition::Reset => {
                        self.history.insert(
                            entity,
                            EntityHistoryEntry {
                                sim_prev: sim_curr,
                                sim_curr,
                                last_rendered: sim_curr,
                                last_seen_generation: current_generation,
                            },
                        );
                        (sim_curr, sim_curr, sim_curr, sim_curr)
                    }
                    TickTransition::Advance => {
                        if let Some(prev_entry) = self.history.get(&entity).copied() {
                            let sim_prev = prev_entry.sim_curr;
                            let rendered_curr =
                                interpolate_global_transform(sim_prev, sim_curr, alpha);
                            self.history.insert(
                                entity,
                                EntityHistoryEntry {
                                    sim_prev,
                                    sim_curr,
                                    last_rendered: rendered_curr,
                                    last_seen_generation: current_generation,
                                },
                            );
                            (sim_prev, sim_curr, rendered_curr, prev_entry.last_rendered)
                        } else {
                            // Newly spawned entity snaps cleanly with zero false motion blur.
                            self.history.insert(
                                entity,
                                EntityHistoryEntry {
                                    sim_prev: sim_curr,
                                    sim_curr,
                                    last_rendered: sim_curr,
                                    last_seen_generation: current_generation,
                                },
                            );
                            (sim_curr, sim_curr, sim_curr, sim_curr)
                        }
                    }
                    TickTransition::SameTickSubStep => {
                        if let Some(prev_entry) = self.history.get(&entity).copied() {
                            let rendered_curr = interpolate_global_transform(
                                prev_entry.sim_prev,
                                prev_entry.sim_curr,
                                alpha,
                            );
                            self.history.insert(
                                entity,
                                EntityHistoryEntry {
                                    sim_prev: prev_entry.sim_prev,
                                    sim_curr: prev_entry.sim_curr,
                                    last_rendered: rendered_curr,
                                    last_seen_generation: current_generation,
                                },
                            );
                            (
                                prev_entry.sim_prev,
                                prev_entry.sim_curr,
                                rendered_curr,
                                prev_entry.last_rendered,
                            )
                        } else {
                            self.history.insert(
                                entity,
                                EntityHistoryEntry {
                                    sim_prev: sim_curr,
                                    sim_curr,
                                    last_rendered: sim_curr,
                                    last_seen_generation: current_generation,
                                },
                            );
                            (sim_curr, sim_curr, sim_curr, sim_curr)
                        }
                    }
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
            let flipbook = aux.flipbooks.get(&entity).copied().map(|mut fb| {
                if !emit_one_shot_events {
                    fb.changed_this_frame = false;
                }
                fb
            });
            let animation_pose = aux
                .animation_poses
                .get(&entity)
                .copied()
                .map(AnimationPoseRef::canonicalized);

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
                flipbook,
                animation_pose,
            });
        }

        // Purge despawned or non-transform entities so stale T-1 history never leaks or aliases.
        self.history
            .retain(|_, entry| entry.last_seen_generation == current_generation);
        self.extraction_generation = current_generation;
        self.last_tick = Some(new_tick);
        self.prev_sim_tick = prev_tick;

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

        let joint_palettes = PresentationFrame::canonicalize_joint_palettes(&aux.joint_palettes);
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
            environment,
            directional_light,
            punctual_lights,
            sprite_cards,
            joint_palettes,
            ui_visuals,
            scale_factor,
            render_profile: aux.render_profile,
            debug_view: aux.debug_view,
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
}
