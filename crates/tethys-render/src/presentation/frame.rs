//! Immutable presentation-plane frame snapshot data contracts (RFC-006 §1).
//!
//! Every floating-point field constructed or normalized through this module canonicalizes
//! `-0.0 -> +0.0` via [`tethys_core::math::canonicalize_zero_f32`], and all associative maps
//! use [`BTreeMap`] to preserve strict cross-platform determinism.

use std::collections::BTreeMap;

use tethys_core::Handle;
use tethys_core::math::canonicalize_zero_f32;
use tethys_ecs::EntityId;
use tethys_sim::{GlobalTransform3D, PhysicsPlane, UiNodeIndex, UiRect, UiTextSpec, WorldProfile};

/// Phantom marker tag for typed mesh asset handles (`Handle<MeshTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct MeshTag;

/// Phantom marker tag for typed material asset handles (`Handle<MaterialTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct MaterialTag;

/// Phantom marker tag for typed sound asset handles (`Handle<SoundTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SoundTag;

/// Phantom marker tag for typed flipbook sprite-sheet asset handles (`Handle<FlipbookTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct FlipbookTag;

/// Phantom marker tag for typed animation pose asset handles (`Handle<AnimationPoseTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct AnimationPoseTag;

/// Per-entity flipbook sprite animation state extracted for presentation rendering.
///
/// Feeds the RFC-006 §1 Reactive Mask so temporal upscalers can disocclude pixels whose
/// discrete sprite frame changed on the current presented frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FlipbookRenderState {
    /// Typed handle referencing the flipbook sprite-sheet asset.
    pub flipbook_handle: Handle<FlipbookTag>,
    /// Active discrete frame index inside the flipbook.
    pub frame_index: u32,
    /// `true` when the flipbook frame changed on this presented frame.
    ///
    /// Suppressed to `false` on same-tick sub-step re-extractions so one-shot tick changes
    /// are never emitted twice.
    pub changed_this_frame: bool,
}

/// Read-only reference into a frame's skeletal animation joint palette.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AnimationPoseRef {
    /// Deterministic 64-bit hash identifying the active animation clip.
    pub clip_hash: u64,
    /// Canonicalized normalized playback time along the clip.
    pub normalized_time: f32,
    /// Base offset into the frame's joint matrix palette buffer.
    pub joint_palette_offset: u32,
    /// Number of skinning joints referenced by this pose.
    pub joint_count: u16,
}

impl AnimationPoseRef {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.normalized_time = canonicalize_zero_f32(self.normalized_time);
        self
    }
}

/// One-shot audio command emitted for a simulation tick (RFC-006 §1).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AudioCmd {
    /// Simulation tick on which the audio event was emitted.
    pub tick: u64,
    /// Generational ECS entity associated with this audio command.
    pub entity_id: EntityId,
    /// Application-defined audio event identifier.
    pub event_id: u32,
    /// Typed handle referencing the sound asset to trigger.
    pub sound_handle: Handle<SoundTag>,
    /// World-space emission position `[x, y, z]` in meters.
    pub pos: [f32; 3],
    /// Linear gain/volume multiplier.
    pub volume: f32,
    /// Playback pitch multiplier.
    pub pitch: f32,
}

impl AudioCmd {
    /// Returns a copy of `self` with all floating-point fields canonicalized (`-0.0 -> +0.0`).
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.pos = [
            canonicalize_zero_f32(self.pos[0]),
            canonicalize_zero_f32(self.pos[1]),
            canonicalize_zero_f32(self.pos[2]),
        ];
        self.volume = canonicalize_zero_f32(self.volume);
        self.pitch = canonicalize_zero_f32(self.pitch);
        self
    }
}

/// Immutable, paint-ordered UI primitive extracted from `tethys_sim::UiTree`.
#[derive(Clone, Debug, PartialEq)]
pub struct UiRenderPrimitive {
    /// Dense pre-order node index inside `UiTree`.
    pub node_index: UiNodeIndex,
    /// Deterministic 64-bit BLAKE3-LE hash of [`Self::id`].
    pub node_id_hash: u64,
    /// Unique document node identifier.
    pub id: String,
    /// Resolved absolute viewport-space bounding rectangle.
    pub rect: UiRect,
    /// Resolved viewport- and ancestor-clipped bounding rectangle.
    pub clip_rect: UiRect,
    /// Resolved effective stacking level (`z_index`).
    pub effective_z_index: i32,
    /// Canonical document pre-order paint order (`0..N`).
    pub paint_order: u32,
    /// Optional text content specification for leaf text rendering.
    pub text: Option<UiTextSpec>,
}

/// Immutable presentation snapshot of a single transform-bearing ECS entity.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtractedEntity {
    /// Generational ECS entity identifier.
    pub entity: EntityId,
    /// Optional bijective stable name from the ECS `StableNameTable`.
    pub stable_name: Option<String>,
    /// Simulation world transform captured at tick `T - 1`.
    pub sim_prev_transform: GlobalTransform3D,
    /// Simulation world transform captured at tick `T`.
    pub sim_curr_transform: GlobalTransform3D,
    /// Current presented frame's interpolated world transform at `alpha`.
    pub world_transform: GlobalTransform3D,
    /// Previous presented frame's rendered world transform (for 3D motion vectors).
    pub prev_world_transform: GlobalTransform3D,
    /// Whether this entity is visible for presentation rendering.
    pub visible: bool,
    /// Typed mesh asset handle (`Handle::INVALID` if unspecified).
    pub mesh_handle: Handle<MeshTag>,
    /// Typed material asset handle (`Handle::INVALID` if unspecified).
    pub material_handle: Handle<MaterialTag>,
    /// Optional flipbook sprite animation state.
    pub flipbook: Option<FlipbookRenderState>,
    /// Optional skeletal/skinning animation pose reference.
    pub animation_pose: Option<AnimationPoseRef>,
}

/// Optional read-only per-tick metadata supplied alongside `&SimWorld` during extraction.
///
/// Allows callers to attach flipbook states, one-shot audio commands, visibility/mesh/material
/// overrides, and animation poses without mutating the simulation world.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PresentationAuxInputs {
    /// Per-entity visibility overrides (entities absent from this map default to `true`).
    pub visibility: BTreeMap<EntityId, bool>,
    /// Per-entity mesh handle overrides (entities absent default to [`Handle::INVALID`]).
    pub mesh_handles: BTreeMap<EntityId, Handle<MeshTag>>,
    /// Per-entity material handle overrides (entities absent default to [`Handle::INVALID`]).
    pub material_handles: BTreeMap<EntityId, Handle<MaterialTag>>,
    /// Per-entity flipbook render states for the current simulation tick.
    pub flipbooks: BTreeMap<EntityId, FlipbookRenderState>,
    /// Per-entity animation pose references for the current simulation tick.
    pub animation_poses: BTreeMap<EntityId, AnimationPoseRef>,
    /// One-shot audio commands emitted for the current simulation tick.
    pub audio_commands: Vec<AudioCmd>,
}

/// Immutable, self-contained presentation snapshot produced by [`super::PresentationExtractor`].
#[derive(Clone, Debug, PartialEq)]
pub struct PresentationFrame {
    /// Current simulation tick (`T`).
    pub tick: u64,
    /// Previous simulation tick (`T - 1`, or `tick` on history reset).
    pub prev_tick: u64,
    /// Canonicalized interpolation factor in `[0.0, 1.0]`.
    pub alpha: f32,
    /// `true` when temporal history was reset (first extraction, rollback, or multi-tick jump).
    pub reset_history: bool,
    /// Active simulation world dimensionality profile.
    pub profile: WorldProfile,
    /// Active 2D physics projection plane.
    pub physics_plane: PhysicsPlane,
    /// Canonicalized logical UI viewport dimensions `[width, height]`.
    pub viewport: [f32; 2],
    /// Extracted transform-bearing entities in deterministic ascending [`EntityId`] order.
    pub entities: Vec<ExtractedEntity>,
    /// Visible UI primitives sorted deterministically by `(effective_z_index, paint_order)`.
    pub ui_primitives: Vec<UiRenderPrimitive>,
    /// One-shot audio commands for this presented frame (empty on same-tick sub-steps).
    pub audio_commands: Vec<AudioCmd>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalizes_negative_zero_in_audio_and_animation_pose() {
        let cmd = AudioCmd {
            tick: 7,
            entity_id: EntityId {
                index: 1,
                generation: 1,
            },
            event_id: 42,
            sound_handle: Handle::new(3, 1).expect("valid sound handle"),
            pos: [-0.0, 1.5, -0.0],
            volume: -0.0,
            pitch: -0.0,
        }
        .canonicalized();

        assert_eq!(cmd.pos[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(cmd.pos[1].to_bits(), 1.5_f32.to_bits());
        assert_eq!(cmd.pos[2].to_bits(), 0.0_f32.to_bits());
        assert_eq!(cmd.volume.to_bits(), 0.0_f32.to_bits());
        assert_eq!(cmd.pitch.to_bits(), 0.0_f32.to_bits());

        let pose = AnimationPoseRef {
            clip_hash: 0xDEAD_BEEF,
            normalized_time: -0.0,
            joint_palette_offset: 12,
            joint_count: 64,
        }
        .canonicalized();

        assert_eq!(pose.normalized_time.to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn aux_inputs_default_is_empty() {
        let aux = PresentationAuxInputs::default();
        assert!(aux.visibility.is_empty());
        assert!(aux.mesh_handles.is_empty());
        assert!(aux.material_handles.is_empty());
        assert!(aux.flipbooks.is_empty());
        assert!(aux.animation_poses.is_empty());
        assert!(aux.audio_commands.is_empty());
    }
}
