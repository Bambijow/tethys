//! Immutable presentation-plane frame snapshot data contracts (RFC-006 §1 & §3.1).
//!
//! Every floating-point field constructed or normalized through this module canonicalizes
//! `-0.0 -> +0.0` via [`tethys_core::math::canonicalize_zero_f32`], and all associative maps
//! use [`BTreeMap`] to preserve strict cross-platform determinism.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tethys_core::Handle;
use tethys_core::math::{Mat4, Vec3, canonicalize_zero_f32};
use tethys_ecs::EntityId;
use tethys_sim::{
    GlobalTransform3D, PhysicsPlane, StaticColliderSet3D, UiNodeIndex, UiRect, UiTextSpec,
    WorldProfile,
};

use crate::error::{RenderError, RenderResult};
use crate::resource::RenderProfile;
use crate::scene::camera::{RenderCamera, canonicalize_mat4};
use crate::screenshot::DebugView;

#[inline]
fn canon_arr2(a: [f32; 2]) -> [f32; 2] {
    [canonicalize_zero_f32(a[0]), canonicalize_zero_f32(a[1])]
}

#[inline]
fn canon_arr3(a: [f32; 3]) -> [f32; 3] {
    [
        canonicalize_zero_f32(a[0]),
        canonicalize_zero_f32(a[1]),
        canonicalize_zero_f32(a[2]),
    ]
}

#[inline]
fn canon_arr4(a: [f32; 4]) -> [f32; 4] {
    [
        canonicalize_zero_f32(a[0]),
        canonicalize_zero_f32(a[1]),
        canonicalize_zero_f32(a[2]),
        canonicalize_zero_f32(a[3]),
    ]
}

/// Clamps and canonicalizes a reactive mask weight into `[0.0, 1.0]` (`0.0` for non-finite inputs).
#[inline]
pub(crate) fn canonicalize_reactive_weight(weight: f32) -> f32 {
    if weight.is_finite() {
        canonicalize_zero_f32(weight.clamp(0.0, 1.0))
    } else {
        0.0
    }
}

/// Validates a logical-to-physical UI `scale_factor` (`must be finite and > 0.0`).
pub fn validate_ui_scale_factor(scale_factor: f32) -> RenderResult<f32> {
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
        return Err(RenderError::invalid_resource_desc(format!(
            "UI scale_factor must be finite and > 0.0, got {scale_factor}"
        )));
    }
    Ok(canonicalize_zero_f32(scale_factor))
}

/// Phantom marker tag for typed mesh asset handles (`Handle<MeshTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct MeshTag;

/// Phantom marker tag for typed material asset handles (`Handle<MaterialTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct MaterialTag;

pub use tethys_sim::SoundTag;

/// Phantom marker tag for typed flipbook sprite-sheet asset handles (`Handle<FlipbookTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct FlipbookTag;

/// Phantom marker tag for typed animation pose asset handles (`Handle<AnimationPoseTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct AnimationPoseTag;

/// Phantom marker tag for typed GPU 2D texture handles (`Handle<TextureTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct TextureTag;

/// Phantom marker tag for typed skeletal rig handles (`Handle<SkeletonTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SkeletonTag;

/// Phantom marker tag for typed 2D/HD-2D sprite atlas handles (`Handle<AtlasTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct AtlasTag;

/// Phantom marker tag for typed custom shader handles (`Handle<ShaderTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ShaderTag;

/// Phantom marker tag for typed 3D mesh SDF handles (`Handle<SdfTag>`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SdfTag;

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
    /// Base offset into the frame's [`PresentationFrame::joint_palettes`] matrix buffer.
    pub joint_palette_offset: u32,
    /// Number of skinning joints referenced by this pose (`<= MAX_SKIN_JOINTS`).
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

/// Error returned when a [`tethys_sim::AudioCmd`] cannot be losslessly represented as a legacy
/// presentation-plane one-shot spatial [`AudioCmd`].
///
/// Legacy [`AudioCmd`] only represents [`tethys_sim::AudioBus::Sfx`] commands with exact flags
/// [`tethys_sim::AudioCmdFlags::SPATIAL`]. Commands targeting other buses (`Music`, `Ui`,
/// `Master`, or unknown discriminants) or carrying different flags (`NONE`, `LOOPING`, `STOP`, or
/// unknown bits) are rejected to prevent silent semantic loss.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AudioCmdBridgeError {
    /// Raw [`tethys_sim::AudioBus`] discriminant from the source simulation command.
    pub bus: u8,
    /// Typed [`tethys_sim::AudioCmdFlags`] bitmask from the source simulation command.
    pub flags: tethys_sim::AudioCmdFlags,
}

impl core::fmt::Display for AudioCmdBridgeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cannot losslessly convert tethys_sim::AudioCmd (bus={}, flags={:#04x}) into legacy \
             spatial SFX tethys_render::AudioCmd",
            self.bus, self.flags.0
        )
    }
}

impl std::error::Error for AudioCmdBridgeError {}

impl AudioCmd {
    /// Returns a copy of `self` with all floating-point fields canonicalized (`-0.0 -> +0.0`).
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.pos = canon_arr3(self.pos);
        self.volume = canonicalize_zero_f32(self.volume);
        self.pitch = canonicalize_zero_f32(self.pitch);
        self
    }

    /// Lossily converts a [`tethys_sim::AudioCmd`] into a legacy presentation-plane [`AudioCmd`],
    /// intentionally dropping `bus` and `flags` for legacy render-only inspection.
    ///
    /// Prefer [`TryFrom<tethys_sim::AudioCmd>`] whenever preserving `bus` and `flags` semantics
    /// (`STOP`, `LOOPING`, `Ui`, `Music`, or non-spatial playback) matters.
    #[inline]
    pub fn from_sim_lossy(cmd: tethys_sim::AudioCmd) -> Self {
        Self {
            tick: cmd.tick,
            entity_id: cmd.entity_id,
            event_id: cmd.event_id,
            sound_handle: cmd.sound_handle,
            pos: cmd.pos,
            volume: cmd.volume,
            pitch: cmd.pitch,
        }
        .canonicalized()
    }
}

impl TryFrom<tethys_sim::AudioCmd> for AudioCmd {
    type Error = AudioCmdBridgeError;

    #[inline]
    fn try_from(cmd: tethys_sim::AudioCmd) -> Result<Self, Self::Error> {
        if tethys_sim::AudioBus::from_u8(cmd.bus) == Some(tethys_sim::AudioBus::Sfx)
            && cmd.flags_typed() == tethys_sim::AudioCmdFlags::SPATIAL
        {
            Ok(Self::from_sim_lossy(cmd))
        } else {
            Err(AudioCmdBridgeError {
                bus: cmd.bus,
                flags: cmd.flags_typed(),
            })
        }
    }
}

impl From<AudioCmd> for tethys_sim::AudioCmd {
    #[inline]
    fn from(cmd: AudioCmd) -> Self {
        tethys_sim::AudioCmd::new(
            cmd.tick,
            cmd.entity_id,
            cmd.event_id,
            cmd.sound_handle,
            cmd.pos,
            cmd.volume,
            cmd.pitch,
            tethys_sim::AudioBus::Sfx,
            tethys_sim::AudioCmdFlags::SPATIAL,
        )
    }
}

/// Global ambient fill lighting and scene clear-color parameters for a presented frame.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderEnvironment {
    /// Linear RGB ambient sky/fill color `[r, g, b]`.
    pub ambient_color: [f32; 3],
    /// Linear ambient radiance multiplier (`>= 0.0`).
    pub ambient_intensity: f32,
    /// Linear RGBA clear color `[r, g, b, a]` applied to the scene render target.
    pub clear_color: [f32; 4],
}

impl Default for RenderEnvironment {
    fn default() -> Self {
        Self {
            ambient_color: [1.0, 1.0, 1.0],
            ambient_intensity: 0.15,
            clear_color: [0.05, 0.05, 0.08, 1.0],
        }
    }
}

impl RenderEnvironment {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.ambient_color = canon_arr3(self.ambient_color);
        self.ambient_intensity = canonicalize_zero_f32(self.ambient_intensity);
        self.clear_color = canon_arr4(self.clear_color);
        self
    }
}

/// Primary directional sun/key light and Cascaded Shadow Map (CSM) configuration (`2..=4` cascades).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DirectionalLight {
    /// Normalized world-space direction `[x, y, z]` along which light travels.
    pub direction: [f32; 3],
    /// Linear RGB light color `[r, g, b]`.
    pub color: [f32; 3],
    /// Linear directional illuminance multiplier (`>= 0.0`).
    pub intensity: f32,
    /// Whether this directional light renders cascaded shadow maps.
    pub cast_shadows: bool,
    /// Optional explicit cascade count (clamped to `2..=4`; defaults to `2` for
    /// [`RenderProfile::WebLite`] and `4` for [`RenderProfile::IndieStandard`]).
    pub cascade_count: Option<u32>,
    /// Square resolution in texels of each shadow cascade layer (default `1024`).
    pub shadow_map_size: u32,
    /// Backward extrusion margin in meters along `-direction` so off-frustum casters remain in range (default `25.0`).
    pub caster_near_margin: f32,
    /// World-space shadow receiver offset applied strictly along the geometric face normal.
    pub normal_bias: f32,
    /// Constant depth comparison shadow bias.
    pub constant_bias: f32,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            direction: [0.0, -1.0, 0.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            cast_shadows: true,
            cascade_count: None,
            shadow_map_size: 1024,
            caster_near_margin: 25.0,
            normal_bias: 0.01,
            constant_bias: 0.0005,
        }
    }
}

impl DirectionalLight {
    /// Resolves the effective shadow cascade count in `2..=4` for `profile`.
    #[inline]
    pub const fn effective_cascade_count(&self, profile: RenderProfile) -> u32 {
        let raw = match self.cascade_count {
            Some(c) => c,
            None => match profile {
                RenderProfile::WebLite => 2,
                RenderProfile::IndieStandard => 4,
            },
        };
        if raw < 2 {
            2
        } else if raw > 4 {
            4
        } else {
            raw
        }
    }

    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.direction = canon_arr3(self.direction);
        self.color = canon_arr3(self.color);
        self.intensity = canonicalize_zero_f32(self.intensity);
        self.caster_near_margin = canonicalize_zero_f32(self.caster_near_margin);
        self.normal_bias = canonicalize_zero_f32(self.normal_bias);
        self.constant_bias = canonicalize_zero_f32(self.constant_bias);
        self
    }
}

/// Emission shape for a clustered dynamic [`PunctualLight`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PunctualLightKind {
    /// Omnidirectional point light attenuating smoothly to zero at [`PunctualLight::range`].
    Point,
    /// Cone-attenuated spot light oriented along normalized world-space `direction`.
    Spot {
        /// Normalized world-space cone axis direction `[x, y, z]`.
        direction: [f32; 3],
        /// Cosine of the inner full-intensity cone half-angle (`>= outer_cone_cos`).
        inner_cone_cos: f32,
        /// Cosine of the outer zero-intensity cutoff cone half-angle.
        outer_cone_cos: f32,
    },
}

impl PunctualLightKind {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(self) -> Self {
        match self {
            Self::Point => Self::Point,
            Self::Spot {
                direction,
                inner_cone_cos,
                outer_cone_cos,
            } => Self::Spot {
                direction: canon_arr3(direction),
                inner_cone_cos: canonicalize_zero_f32(inner_cone_cos),
                outer_cone_cos: canonicalize_zero_f32(outer_cone_cos),
            },
        }
    }
}

/// Dynamic point or spot light evaluated through `16 x 9 x 24` clustered Forward+ culling.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PunctualLight {
    /// Stable deterministic 64-bit tie-breaker identifier.
    pub id: u64,
    /// Importance priority (higher values sort first and survive per-cluster 64-light truncation).
    pub priority: i32,
    /// World-space light position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// Linear RGB light color `[r, g, b]`.
    pub color: [f32; 3],
    /// Linear luminous intensity multiplier (`>= 0.0`).
    pub intensity: f32,
    /// Finite attenuation cutoff radius in meters (`> 0.0`).
    pub range: f32,
    /// Point or Spot angular emission distribution.
    pub kind: PunctualLightKind,
}

impl PunctualLight {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.position = canon_arr3(self.position);
        self.color = canon_arr3(self.color);
        self.intensity = canonicalize_zero_f32(self.intensity);
        self.range = canonicalize_zero_f32(self.range);
        self.kind = self.kind.canonicalized();
        self
    }
}

/// Deterministically sorts `lights` in-place by descending `priority`, ascending squared distance
/// to `camera_pos` (canonicalizing `-0.0` prior to [`f32::total_cmp`]), and ascending stable `id`.
pub fn sort_punctual_lights(lights: &mut [PunctualLight], camera_pos: Vec3) {
    lights.sort_by(|a, b| {
        let prio_cmp = b.priority.cmp(&a.priority);
        if prio_cmp != core::cmp::Ordering::Equal {
            return prio_cmp;
        }
        let dist_a =
            canonicalize_zero_f32((Vec3::from_array(a.position) - camera_pos).length_squared());
        let dist_b =
            canonicalize_zero_f32((Vec3::from_array(b.position) - camera_pos).length_squared());
        let dist_cmp = dist_a.total_cmp(&dist_b);
        if dist_cmp != core::cmp::Ordering::Equal {
            return dist_cmp;
        }
        a.id.cmp(&b.id)
    });
}

/// Surface direct-lighting shading model for 3D materials in the Unified Forward+ pass.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShadingModel {
    /// Physically-based metallic-roughness Cook-Torrance GGX shading.
    #[default]
    Pbr,
    /// Stylized cel/toon shading with quantized diffuse bands, shadow tint, stepped specular, and Fresnel rim.
    Toon {
        /// Discrete diffuse shading band count (`>= 1`).
        bands: u32,
        /// Linear RGB tint applied in shadowed/low-NdotL regions `[r, g, b]`.
        shadow_tint: [f32; 3],
        /// Step threshold for quantized specular highlights in `[0.0, 1.0]`.
        specular_step: f32,
        /// Fresnel rim highlight multiplier (`>= 0.0`).
        rim_strength: f32,
        /// Linear RGB Fresnel rim highlight color `[r, g, b]`.
        rim_color: [f32; 3],
    },
}

impl ShadingModel {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(self) -> Self {
        match self {
            Self::Pbr => Self::Pbr,
            Self::Toon {
                bands,
                shadow_tint,
                specular_step,
                rim_strength,
                rim_color,
            } => Self::Toon {
                bands,
                shadow_tint: canon_arr3(shadow_tint),
                specular_step: canonicalize_zero_f32(specular_step),
                rim_strength: canonicalize_zero_f32(rim_strength),
                rim_color: canon_arr3(rim_color),
            },
        }
    }
}

/// Alpha coverage and transparency mode shared across 3D [`RenderMaterial`]s and 2D/HD-2D [`SpriteCardInstance`]s.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaMode {
    /// Fully opaque geometry (`depth_write_enabled = true`).
    #[default]
    Opaque,
    /// Alpha-tested cutout geometry discarding fragments with `alpha < cutoff` (`depth_write_enabled = true`).
    Mask {
        /// Alpha discard threshold in `[0.0, 1.0]`.
        cutoff: f32,
    },
    /// Translucent geometry merged into the unified back-to-front transparent queue (`depth_write_enabled = false`).
    Blend,
}

impl AlphaMode {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(self) -> Self {
        match self {
            Self::Opaque => Self::Opaque,
            Self::Mask { cutoff } => Self::Mask {
                cutoff: canonicalize_zero_f32(cutoff),
            },
            Self::Blend => Self::Blend,
        }
    }
}

/// Surface material descriptor stored in [`crate::scene::gpu_assets::GpuResourceRegistry`].
///
/// Unset texture handles ([`Handle::INVALID`]) bind the registry's persistent fallback dummy views:
/// `white_srgb` for `albedo_texture`, `flat_normal` (`[128, 128, 255, 255]`) for `normal_texture`,
/// and `white_srgb` for `emissive_texture` via
/// [`crate::scene::gpu_assets::GpuResourceRegistry::emissive_view_or_white`] (glTF semantics:
/// `emissive = emissive_color * sample(emissive_tex)`; default `emissive_color = [0, 0, 0]` stays
/// dark, while non-zero `emissive_color` without an emissive map emits cleanly).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RenderMaterial {
    /// Linear RGBA base color factor `[r, g, b, a]`.
    pub albedo_color: [f32; 4],
    /// Optional sRGB albedo texture handle ([`Handle::INVALID`] -> 1x1 `white_srgb`).
    pub albedo_texture: Handle<TextureTag>,
    /// Optional linear tangent-space normal map handle ([`Handle::INVALID`] -> 1x1 `flat_normal`).
    pub normal_texture: Handle<TextureTag>,
    /// Linear RGB emissive radiance factor `[r, g, b]`.
    pub emissive_color: [f32; 3],
    /// Optional sRGB emissive texture handle ([`Handle::INVALID`] -> 1x1 `white_srgb` via
    /// [`crate::scene::gpu_assets::GpuResourceRegistry::emissive_view_or_white`]).
    pub emissive_texture: Handle<TextureTag>,
    /// Linear metallic factor in `[0.0, 1.0]`.
    pub metallic: f32,
    /// Perceptual roughness factor in `[0.0, 1.0]`.
    pub roughness: f32,
    /// Direct shading model (`Pbr` or `Toon`).
    pub shading_model: ShadingModel,
    /// Alpha coverage / blending mode (`Opaque`, `Mask`, or `Blend`).
    pub alpha_mode: AlphaMode,
    /// Whether meshes using this material render into directional CSM shadow cascades.
    pub cast_shadows: bool,
    /// Whether meshes using this material sample directional CSM shadow cascades.
    pub receive_shadows: bool,
    /// Whether opaque or alpha-masked meshes using this material can occlude 2D Radiance Cascades
    /// global illumination (defaults to `true`). A mesh occludes 2D GI when
    /// `entity.cast_shadows && material.occludes_gi && !matches!(material.alpha_mode, AlphaMode::Blend)`:
    /// setting `occludes_gi: false` disables 2D GI blocking while keeping 3D directional CSM
    /// [`Self::cast_shadows`] active, and setting `entity.cast_shadows: false` also skips 2D GI
    /// occlusion.
    pub occludes_gi: bool,
    /// Whether back-face triangle culling is disabled (`cull_mode: None`).
    pub double_sided: bool,
    /// Optional registered custom Forward+ shader handle (`None` renders with built-in Forward+ pipeline).
    pub custom_shader: Option<Handle<ShaderTag>>,
}

impl Default for RenderMaterial {
    fn default() -> Self {
        Self {
            albedo_color: [1.0, 1.0, 1.0, 1.0],
            albedo_texture: Handle::INVALID,
            normal_texture: Handle::INVALID,
            emissive_color: [0.0, 0.0, 0.0],
            emissive_texture: Handle::INVALID,
            metallic: 0.0,
            roughness: 0.5,
            shading_model: ShadingModel::Pbr,
            alpha_mode: AlphaMode::Opaque,
            cast_shadows: true,
            receive_shadows: true,
            occludes_gi: true,
            double_sided: false,
            custom_shader: None,
        }
    }
}

impl RenderMaterial {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.albedo_color = canon_arr4(self.albedo_color);
        self.emissive_color = canon_arr3(self.emissive_color);
        self.metallic = canonicalize_zero_f32(self.metallic);
        self.roughness = canonicalize_zero_f32(self.roughness);
        self.shading_model = self.shading_model.canonicalized();
        self.alpha_mode = self.alpha_mode.canonicalized();
        self
    }
}

/// Camera-facing orientation policy for 2D / HD-2D [`SpriteCardInstance`] quads.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum BillboardMode {
    /// Uses the local X/Y axes of [`SpriteCardInstance::world_transform`] directly in 3D space.
    #[default]
    None,
    /// Locks quad `+Y` to world `+Y` while rotating horizontally around `+Y` to face the camera.
    CylindricalY,
    /// Aligns quad X/Y axes directly to camera `right` and `up` vectors.
    Spherical,
}

/// 2D or HD-2D Sprite-Card draw instance participating in unified 3D depth, clustered lighting,
/// and two-sided alpha-tested directional shadow casting/receiving.
#[derive(Clone, Debug, PartialEq)]
pub struct SpriteCardInstance {
    /// Deterministic tie-breaker and paint/draw sort identifier.
    pub sort_id: u64,
    /// Optional generational ECS entity owner used by [`super::PresentationExtractor`] for
    /// generational temporal tracking (falls back to [`Self::sort_id`] when `None`).
    pub entity_id: Option<EntityId>,
    /// World-space card transform (position, rotation for `BillboardMode::None`, and scale).
    pub world_transform: GlobalTransform3D,
    /// Previous presented frame's rendered world transform (for 3D motion vectors).
    pub prev_world_transform: GlobalTransform3D,
    /// Unscaled card quad dimensions `[width, height]` in world meters/units.
    pub size: [f32; 2],
    /// Normalized local anchor point `[pivot_x, pivot_y]` (`[0.5, 0.5]` = center, `[0.5, 0.0]` = bottom-center).
    pub pivot: [f32; 2],
    /// Normalized atlas UV sub-rectangle `[u_min, v_min, u_max, v_max]`.
    pub uv_rect: [f32; 4],
    /// Albedo sprite texture handle ([`Handle::INVALID`] -> 1x1 `white_srgb`).
    pub albedo_texture: Handle<TextureTag>,
    /// Tangent-space normal map texture handle ([`Handle::INVALID`] -> 1x1 `flat_normal`).
    pub normal_texture: Handle<TextureTag>,
    /// Emissive sprite texture handle ([`Handle::INVALID`] -> 1x1 `black_srgb` via
    /// [`crate::scene::gpu_assets::GpuResourceRegistry::emissive_view_or_black`], since
    /// `emissive_factor` defaults to `[1, 1, 1]`).
    pub emissive_texture: Handle<TextureTag>,
    /// Linear RGBA multiplicative color tint `[r, g, b, a]`.
    pub tint: [f32; 4],
    /// Linear RGB emissive radiance multiplier `[r, g, b]`.
    pub emissive_factor: [f32; 3],
    /// Alpha coverage / blending mode (`Opaque`, `Mask`, or `Blend`).
    pub alpha_mode: AlphaMode,
    /// Billboard alignment mode (`None`, `CylindricalY`, or `Spherical`).
    pub billboard: BillboardMode,
    /// Mirrors UVs horizontally (`u` flipped) and negates tangent X handedness when normal-mapped.
    pub flip_x: bool,
    /// Mirrors UVs vertically (`v` flipped) and negates bitangent Y handedness when normal-mapped.
    pub flip_y: bool,
    /// When `true` (or under [`WorldProfile::Pure2D`]), snaps draw origin to `1.0 / pixels_per_unit`
    /// and binds `Nearest` texture filtering.
    pub pixel_perfect: bool,
    /// Whether this Sprite-Card casts two-sided alpha-tested directional CSM shadows.
    pub cast_shadows: bool,
    /// Whether this Sprite-Card receives directional CSM shadows when `lit == true`.
    pub receive_shadows: bool,
    /// Whether this Sprite-Card blocks 2D Radiance Cascades global illumination independently of
    /// 3D directional CSM [`Self::cast_shadows`] (defaults to `false` so lit normal-mapped
    /// character/prop sprites receive full directional GI across their interiors even when
    /// `cast_shadows: true`; 2D walls, pillars, and cutout blockers opt in with `true`).
    pub occludes_gi: bool,
    /// When `true`, evaluates 3D ambient + directional + clustered punctual lighting; when `false`,
    /// emits unlit `albedo * tint + emissive`.
    pub lit: bool,
    /// `true` on the exact first rendered frame displaying a changed flipbook `uv_rect`.
    pub flipbook_changed_this_frame: bool,
    /// Temporal reactive mask weight in `[0.0, 1.0]` (`1.0` on flipbook transitions, spawns, or VFX).
    pub reactive_weight: f32,
    /// When `true` (and not under [`WorldProfile::Pure2D`]), applies analytical `pixel_art_aa_uv` filtering.
    pub pixel_art_aa: bool,
}

impl Default for SpriteCardInstance {
    fn default() -> Self {
        Self {
            sort_id: 0,
            entity_id: None,
            world_transform: GlobalTransform3D::IDENTITY,
            prev_world_transform: GlobalTransform3D::IDENTITY,
            size: [1.0, 1.0],
            pivot: [0.5, 0.5],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            albedo_texture: Handle::INVALID,
            normal_texture: Handle::INVALID,
            emissive_texture: Handle::INVALID,
            tint: [1.0, 1.0, 1.0, 1.0],
            emissive_factor: [1.0, 1.0, 1.0],
            alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
            billboard: BillboardMode::None,
            flip_x: false,
            flip_y: false,
            pixel_perfect: false,
            cast_shadows: true,
            receive_shadows: true,
            occludes_gi: false,
            lit: true,
            flipbook_changed_this_frame: false,
            reactive_weight: 0.0,
            pixel_art_aa: false,
        }
    }
}

impl SpriteCardInstance {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0` and `reactive_weight` clamped to `[0.0, 1.0]`.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.world_transform.canonicalize();
        self.prev_world_transform.canonicalize();
        self.size = canon_arr2(self.size);
        self.pivot = canon_arr2(self.pivot);
        self.uv_rect = canon_arr4(self.uv_rect);
        self.tint = canon_arr4(self.tint);
        self.emissive_factor = canon_arr3(self.emissive_factor);
        self.alpha_mode = self.alpha_mode.canonicalized();
        self.reactive_weight = canonicalize_reactive_weight(self.reactive_weight);
        self
    }
}

/// Deterministically sorts `cards` in-place by ascending [`SpriteCardInstance::sort_id`].
///
/// Uses Rust's stable slice sort so equal `sort_id` entries preserve deterministic insertion order.
pub fn sort_sprite_cards(cards: &mut [SpriteCardInstance]) {
    cards.sort_by_key(|card| card.sort_id);
}

/// 9-slice border insets specified strictly in **logical UI pixels**.
///
/// # Logical-to-Physical Scaling Contract
/// `left`, `right`, `top`, and `bottom` are authored in **logical pixels** matching
/// [`UiRenderPrimitive::rect`] and converted **once** via [`PresentationFrame::scale_factor`]
/// (`physical_px = logical_px * scale_factor`) when generating physical UI quad vertices.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NineSliceInsets {
    /// Left slice border width in **logical pixels** (`>= 0.0`).
    pub left: f32,
    /// Right slice border width in **logical pixels** (`>= 0.0`).
    pub right: f32,
    /// Top slice border height in **logical pixels** (`>= 0.0`).
    pub top: f32,
    /// Bottom slice border height in **logical pixels** (`>= 0.0`).
    pub bottom: f32,
}

impl NineSliceInsets {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.left = canonicalize_zero_f32(self.left);
        self.right = canonicalize_zero_f32(self.right);
        self.top = canonicalize_zero_f32(self.top);
        self.bottom = canonicalize_zero_f32(self.bottom);
        self
    }
}

/// Presentation-plane visual styling bound to a [`UiRenderPrimitive`] by `node_id_hash`.
///
/// # Logical-to-Physical Scaling Contract
/// [`Self::border_width`], [`Self::nine_slice`], and [`Self::font_size_override`] are all
/// expressed in **logical UI pixels** and converted **once** via [`PresentationFrame::scale_factor`]
/// (`default = 1.0`, validated finite and `> 0.0`) into physical framebuffer pixels alongside
/// [`UiRenderPrimitive::rect`], [`UiRenderPrimitive::clip_rect`], and [`UiTextSpec::font_size`]
/// before clamping hardware scissor rects and `glyphon::TextBounds`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct UiVisualStyle {
    /// Linear/sRGB RGBA quad fill color `[r, g, b, a]`.
    pub background_color: [f32; 4],
    /// RGBA border stroke color `[r, g, b, a]`.
    pub border_color: [f32; 4],
    /// Border thickness in **logical pixels** (`0.0` disables border rendering).
    pub border_width: f32,
    /// Optional UI panel/icon texture handle ([`Handle::INVALID`] renders untextured solid quad).
    pub texture: Handle<TextureTag>,
    /// Normalized texture UV sub-rectangle `[u_min, v_min, u_max, v_max]`.
    pub uv_rect: [f32; 4],
    /// Optional 9-slice border insets in **logical pixels**.
    pub nine_slice: Option<NineSliceInsets>,
    /// RGBA text glyph color `[r, g, b, a]` when the node carries [`UiRenderPrimitive::text`].
    pub text_color: [f32; 4],
    /// Optional font-size override in **logical pixels** (overrides [`UiTextSpec::font_size`]).
    pub font_size_override: Option<f32>,
}

impl Default for UiVisualStyle {
    fn default() -> Self {
        Self {
            background_color: [0.0, 0.0, 0.0, 0.0],
            border_color: [0.0, 0.0, 0.0, 0.0],
            border_width: 0.0,
            texture: Handle::INVALID,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            nine_slice: None,
            text_color: [1.0, 1.0, 1.0, 1.0],
            font_size_override: None,
        }
    }
}

impl UiVisualStyle {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.background_color = canon_arr4(self.background_color);
        self.border_color = canon_arr4(self.border_color);
        self.border_width = canonicalize_zero_f32(self.border_width);
        self.uv_rect = canon_arr4(self.uv_rect);
        self.nine_slice = self.nine_slice.map(NineSliceInsets::canonicalized);
        self.text_color = canon_arr4(self.text_color);
        self.font_size_override = self.font_size_override.map(canonicalize_zero_f32);
        self
    }
}

/// Immutable, paint-ordered UI primitive extracted from `tethys_sim::UiTree`.
///
/// # Logical-to-Physical Scaling Contract
/// [`Self::rect`], [`Self::clip_rect`], any attached [`UiTextSpec::font_size`], and corresponding
/// [`UiVisualStyle`] metrics ([`NineSliceInsets`], `border_width`, `font_size_override`) are all
/// strictly in **logical UI pixels**. The UI pass converts them **once** via
/// [`PresentationFrame::scale_factor`] (`default = 1.0`, validated finite and `> 0.0`) into
/// physical framebuffer pixels immediately prior to scissor-rect and `glyphon::TextBounds` clamping.
#[derive(Clone, Debug, PartialEq)]
pub struct UiRenderPrimitive {
    /// Dense pre-order node index inside `UiTree`.
    pub node_index: UiNodeIndex,
    /// Deterministic 64-bit BLAKE3-LE hash of [`Self::id`].
    pub node_id_hash: u64,
    /// Unique document node identifier.
    pub id: String,
    /// Resolved absolute bounding rectangle in **logical viewport pixels**.
    pub rect: UiRect,
    /// Resolved viewport- and ancestor-clipped bounding rectangle in **logical viewport pixels**.
    pub clip_rect: UiRect,
    /// Resolved effective stacking level (`z_index`).
    pub effective_z_index: i32,
    /// Canonical document pre-order paint order (`0..N`).
    pub paint_order: u32,
    /// Optional text content specification (`font_size` in **logical pixels**) for leaf text rendering.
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
    /// Whether this entity renders into directional CSM shadow cascades (default `true`).
    pub cast_shadows: bool,
    /// Whether this entity samples directional CSM shadow cascades (default `true`).
    pub receive_shadows: bool,
    /// Typed mesh asset handle (`Handle::INVALID` if unspecified).
    pub mesh_handle: Handle<MeshTag>,
    /// Typed material asset handle (`Handle::INVALID` if unspecified).
    pub material_handle: Handle<MaterialTag>,
    /// Typed 3D mesh SDF asset handle (`Handle::INVALID` during `fast_preview` or when unspecified).
    pub sdf_handle: Handle<SdfTag>,
    /// Optional flipbook sprite animation state.
    pub flipbook: Option<FlipbookRenderState>,
    /// Optional skeletal/skinning animation pose reference (`joint_palette_offset`, `joint_count`).
    pub animation_pose: Option<AnimationPoseRef>,
    /// Optional previous rendered frame's skeletal/skinning pose reference into
    /// [`PresentationFrame::prev_joint_palettes`].
    pub prev_animation_pose: Option<AnimationPoseRef>,
    /// Temporal reactive mask weight in `[0.0, 1.0]` (`1.0` on first-seen/spawned/recycled entities
    /// on non-reset frames or explicit overrides).
    pub reactive_weight: f32,
}

impl Default for ExtractedEntity {
    fn default() -> Self {
        Self {
            entity: EntityId {
                index: 0,
                generation: 1,
            },
            stable_name: None,
            sim_prev_transform: GlobalTransform3D::IDENTITY,
            sim_curr_transform: GlobalTransform3D::IDENTITY,
            world_transform: GlobalTransform3D::IDENTITY,
            prev_world_transform: GlobalTransform3D::IDENTITY,
            visible: true,
            cast_shadows: true,
            receive_shadows: true,
            mesh_handle: Handle::INVALID,
            material_handle: Handle::INVALID,
            sdf_handle: Handle::INVALID,
            flipbook: None,
            animation_pose: None,
            prev_animation_pose: None,
            reactive_weight: 0.0,
        }
    }
}

#[inline]
fn static_colliders_3d_eq(
    lhs: &Option<Arc<StaticColliderSet3D>>,
    rhs: &Option<Arc<StaticColliderSet3D>>,
) -> bool {
    match (lhs, rhs) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a.topology_hash() == b.topology_hash(),
        _ => false,
    }
}

/// Optional read-only per-tick metadata supplied alongside `&SimWorld` during extraction.
///
/// Allows callers to attach camera/lighting/environment parameters, Sprite-Cards, skeletal joint
/// palettes, UI visual styles, HiDPI `scale_factor`, flipbook states, one-shot audio commands,
/// 3D mesh SDF handles, read-only 3D static colliders, and per-entity overrides without mutating
/// the simulation world.
#[derive(Clone, Debug)]
pub struct PresentationAuxInputs {
    /// Per-entity visibility overrides (entities absent from this map default to `true`).
    pub visibility: BTreeMap<EntityId, bool>,
    /// Per-entity shadow-casting overrides (entities absent from this map default to `true`).
    pub cast_shadows: BTreeMap<EntityId, bool>,
    /// Per-entity shadow-receiving overrides (entities absent from this map default to `true`).
    pub receive_shadows: BTreeMap<EntityId, bool>,
    /// Per-entity mesh handle overrides (entities absent default to [`Handle::INVALID`]).
    pub mesh_handles: BTreeMap<EntityId, Handle<MeshTag>>,
    /// Per-entity material handle overrides (entities absent default to [`Handle::INVALID`]).
    pub material_handles: BTreeMap<EntityId, Handle<MaterialTag>>,
    /// Per-entity 3D mesh SDF handle overrides (entities absent default to [`Handle::INVALID`]).
    pub sdf_handles: BTreeMap<EntityId, Handle<SdfTag>>,
    /// Optional explicit read-only 3D static collider set (`None` auto-populates from
    /// [`tethys_sim::SimWorld::backend_3d`] inside [`super::PresentationExtractor::extract_with_aux`]).
    pub static_colliders_3d: Option<Arc<StaticColliderSet3D>>,
    /// Per-entity flipbook render states for the current simulation tick.
    pub flipbooks: BTreeMap<EntityId, FlipbookRenderState>,
    /// Per-entity animation pose references for the current simulation tick.
    pub animation_poses: BTreeMap<EntityId, AnimationPoseRef>,
    /// Optional explicit per-entity reactive mask weight overrides in `[0.0, 1.0]`.
    pub reactive_weights: BTreeMap<EntityId, f32>,
    /// One-shot audio commands emitted for the current simulation tick.
    pub audio_commands: Vec<AudioCmd>,
    /// Active presentation camera (defaults to [`RenderCamera::default`]).
    pub camera: RenderCamera,
    /// Global ambient fill lighting and scene clear color.
    pub environment: RenderEnvironment,
    /// Optional primary directional sun/key light (`None` disables directional lighting and CSM pass).
    pub directional_light: Option<DirectionalLight>,
    /// Dynamic point and spot lights evaluated by clustered Forward+ culling.
    pub punctual_lights: Vec<PunctualLight>,
    /// 2D and HD-2D Sprite-Card instances rendered in the shared 3D scene depth buffer.
    pub sprite_cards: Vec<SpriteCardInstance>,
    /// Packed frame-wide skeletal skinning joint matrices (`world * inverse_bind_matrix`), indexed
    /// per entity via [`AnimationPoseRef::joint_palette_offset`] and [`AnimationPoseRef::joint_count`].
    pub joint_palettes: Vec<Mat4>,
    /// Presentation visual styles keyed by [`UiRenderPrimitive::node_id_hash`].
    pub ui_visuals: BTreeMap<u64, UiVisualStyle>,
    /// Logical-to-physical HiDPI UI scale factor (defaults to `1.0`; must be finite and `> 0.0`).
    pub scale_factor: f32,
    /// Active rendering quality profile (`WebLite` or `IndieStandard`).
    pub render_profile: RenderProfile,
    /// Visual inspection render mode (`Final`, `Albedo`, `Normals`, `Depth`, `MotionVectors`, `ReactiveMask`, or `GiProbes`).
    pub debug_view: DebugView,
}

impl PartialEq for PresentationAuxInputs {
    fn eq(&self, other: &Self) -> bool {
        self.visibility == other.visibility
            && self.cast_shadows == other.cast_shadows
            && self.receive_shadows == other.receive_shadows
            && self.mesh_handles == other.mesh_handles
            && self.material_handles == other.material_handles
            && self.sdf_handles == other.sdf_handles
            && static_colliders_3d_eq(&self.static_colliders_3d, &other.static_colliders_3d)
            && self.flipbooks == other.flipbooks
            && self.animation_poses == other.animation_poses
            && self.reactive_weights == other.reactive_weights
            && self.audio_commands == other.audio_commands
            && self.camera == other.camera
            && self.environment == other.environment
            && self.directional_light == other.directional_light
            && self.punctual_lights == other.punctual_lights
            && self.sprite_cards == other.sprite_cards
            && self.joint_palettes == other.joint_palettes
            && self.ui_visuals == other.ui_visuals
            && self.scale_factor == other.scale_factor
            && self.render_profile == other.render_profile
            && self.debug_view == other.debug_view
    }
}

impl Default for PresentationAuxInputs {
    fn default() -> Self {
        Self {
            visibility: BTreeMap::new(),
            cast_shadows: BTreeMap::new(),
            receive_shadows: BTreeMap::new(),
            mesh_handles: BTreeMap::new(),
            material_handles: BTreeMap::new(),
            sdf_handles: BTreeMap::new(),
            static_colliders_3d: None,
            flipbooks: BTreeMap::new(),
            animation_poses: BTreeMap::new(),
            reactive_weights: BTreeMap::new(),
            audio_commands: Vec::new(),
            camera: RenderCamera::default(),
            environment: RenderEnvironment::default(),
            directional_light: None,
            punctual_lights: Vec::new(),
            sprite_cards: Vec::new(),
            joint_palettes: Vec::new(),
            ui_visuals: BTreeMap::new(),
            scale_factor: 1.0,
            render_profile: RenderProfile::IndieStandard,
            debug_view: DebugView::Final,
        }
    }
}

/// Immutable, self-contained presentation snapshot produced by [`super::PresentationExtractor`].
#[derive(Clone, Debug)]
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
    /// Active presentation camera.
    pub camera: RenderCamera,
    /// Previous rendered frame's presentation camera (`None` on `reset_history`).
    pub prev_camera: Option<RenderCamera>,
    /// Global ambient fill lighting and scene clear color.
    pub environment: RenderEnvironment,
    /// Optional primary directional sun/key light (`None` culls CSM shadow pass).
    pub directional_light: Option<DirectionalLight>,
    /// Dynamic point and spot lights deterministically sorted via [`sort_punctual_lights`].
    pub punctual_lights: Vec<PunctualLight>,
    /// 2D and HD-2D Sprite-Cards deterministically sorted via [`sort_sprite_cards`].
    pub sprite_cards: Vec<SpriteCardInstance>,
    /// Canonicalized frame-wide skeletal skinning joint matrices (`world * inverse_bind_matrix`).
    pub joint_palettes: Vec<Mat4>,
    /// Canonicalized previous rendered frame's skeletal skinning joint matrices, indexed by
    /// [`ExtractedEntity::prev_animation_pose`].
    pub prev_joint_palettes: Vec<Mat4>,
    /// Monotonic rendered-frame counter (`0` on `reset_history`, `+1` on every consecutive extracted
    /// render frame including `SameTickSubStep`).
    pub temporal_frame_index: u64,
    /// Presentation visual styles keyed by [`UiRenderPrimitive::node_id_hash`].
    pub ui_visuals: BTreeMap<u64, UiVisualStyle>,
    /// Logical-to-physical HiDPI UI scale factor (`default = 1.0`, validated finite and `> 0.0`).
    ///
    /// Converts logical [`UiRect`], `clip_rect`, [`NineSliceInsets`], `border_width`, and
    /// `font_size` **once** into physical framebuffer pixels before hardware scissor and
    /// `glyphon::TextBounds` clamping.
    pub scale_factor: f32,
    /// Active rendering quality profile (`WebLite` or `IndieStandard`).
    pub render_profile: RenderProfile,
    /// Visual inspection render mode (`Final`, `Albedo`, `Normals`, `Depth`, `MotionVectors`, `ReactiveMask`, or `GiProbes`).
    pub debug_view: DebugView,
    /// Optional read-only 3D static collider set used for deterministic Rapier-guided 3D GI probe
    /// placement.
    pub static_colliders_3d: Option<Arc<StaticColliderSet3D>>,
}

impl PartialEq for PresentationFrame {
    fn eq(&self, other: &Self) -> bool {
        self.tick == other.tick
            && self.prev_tick == other.prev_tick
            && self.alpha == other.alpha
            && self.reset_history == other.reset_history
            && self.profile == other.profile
            && self.physics_plane == other.physics_plane
            && self.viewport == other.viewport
            && self.entities == other.entities
            && self.ui_primitives == other.ui_primitives
            && self.audio_commands == other.audio_commands
            && self.camera == other.camera
            && self.prev_camera == other.prev_camera
            && self.environment == other.environment
            && self.directional_light == other.directional_light
            && self.punctual_lights == other.punctual_lights
            && self.sprite_cards == other.sprite_cards
            && self.joint_palettes == other.joint_palettes
            && self.prev_joint_palettes == other.prev_joint_palettes
            && self.temporal_frame_index == other.temporal_frame_index
            && self.ui_visuals == other.ui_visuals
            && self.scale_factor == other.scale_factor
            && self.render_profile == other.render_profile
            && self.debug_view == other.debug_view
            && static_colliders_3d_eq(&self.static_colliders_3d, &other.static_colliders_3d)
    }
}

impl Default for PresentationFrame {
    fn default() -> Self {
        Self {
            tick: 0,
            prev_tick: 0,
            alpha: 0.0,
            reset_history: true,
            profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XY,
            viewport: [1280.0, 720.0],
            entities: Vec::new(),
            ui_primitives: Vec::new(),
            audio_commands: Vec::new(),
            camera: RenderCamera::default(),
            prev_camera: None,
            environment: RenderEnvironment::default(),
            directional_light: None,
            punctual_lights: Vec::new(),
            sprite_cards: Vec::new(),
            joint_palettes: Vec::new(),
            prev_joint_palettes: Vec::new(),
            temporal_frame_index: 0,
            ui_visuals: BTreeMap::new(),
            scale_factor: 1.0,
            render_profile: RenderProfile::IndieStandard,
            debug_view: DebugView::Final,
            static_colliders_3d: None,
        }
    }
}

impl PresentationFrame {
    /// Returns a copy of `joint_palettes` with `-0.0` canonicalized to `+0.0`.
    #[inline]
    pub(crate) fn canonicalize_joint_palettes(palettes: &[Mat4]) -> Vec<Mat4> {
        palettes.iter().copied().map(canonicalize_mat4).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderErrorCode;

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
    fn aux_inputs_default_is_empty_with_unit_scale_factor() {
        let aux = PresentationAuxInputs::default();
        assert!(aux.visibility.is_empty());
        assert!(aux.cast_shadows.is_empty());
        assert!(aux.receive_shadows.is_empty());
        assert!(aux.mesh_handles.is_empty());
        assert!(aux.material_handles.is_empty());
        assert!(aux.sdf_handles.is_empty());
        assert!(aux.static_colliders_3d.is_none());
        assert!(aux.flipbooks.is_empty());
        assert!(aux.animation_poses.is_empty());
        assert!(aux.audio_commands.is_empty());
        assert_eq!(aux.directional_light, None);
        assert!(aux.punctual_lights.is_empty());
        assert!(aux.sprite_cards.is_empty());
        assert!(aux.joint_palettes.is_empty());
        assert!(aux.ui_visuals.is_empty());
        assert_eq!(aux.scale_factor, 1.0);
        assert_eq!(aux.render_profile, RenderProfile::IndieStandard);
        assert_eq!(aux.debug_view, DebugView::Final);
        assert!(RenderMaterial::default().occludes_gi);
        assert!(!SpriteCardInstance::default().occludes_gi);
    }

    #[test]
    fn directional_light_cascade_defaults_and_clamping_plus_ui_scale_validation() {
        let light = DirectionalLight::default();
        assert_eq!(light.effective_cascade_count(RenderProfile::WebLite), 2);
        assert_eq!(
            light.effective_cascade_count(RenderProfile::IndieStandard),
            4
        );

        let clamped_low = DirectionalLight {
            cascade_count: Some(1),
            ..light
        };
        assert_eq!(
            clamped_low.effective_cascade_count(RenderProfile::IndieStandard),
            2
        );

        let clamped_high = DirectionalLight {
            cascade_count: Some(8),
            ..light
        };
        assert_eq!(
            clamped_high.effective_cascade_count(RenderProfile::WebLite),
            4
        );

        assert_eq!(validate_ui_scale_factor(2.0).unwrap(), 2.0);
        for bad in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                validate_ui_scale_factor(bad).unwrap_err().error_code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc
            );
        }
    }

    #[test]
    fn audio_cmd_round_trips_with_tethys_sim_and_unifies_sound_tag() {
        assert_eq!(
            core::any::TypeId::of::<SoundTag>(),
            core::any::TypeId::of::<tethys_sim::SoundTag>(),
            "tethys_render::SoundTag must be the exact same type as tethys_sim::SoundTag"
        );

        let handle: Handle<tethys_sim::SoundTag> = Handle::new(11, 2).expect("valid handle");
        let entity = EntityId {
            index: 9,
            generation: 3,
        };
        let sim_cmd =
            tethys_sim::AudioCmd::spatial(42, entity, 777, handle, [-0.0, 2.25, -4.5], 0.85, 1.15);

        let render_cmd = AudioCmd::try_from(sim_cmd).expect("spatial SFX command converts cleanly");
        assert_eq!(render_cmd.tick, sim_cmd.tick);
        assert_eq!(render_cmd.entity_id, sim_cmd.entity_id);
        assert_eq!(render_cmd.event_id, sim_cmd.event_id);
        assert_eq!(render_cmd.sound_handle, handle);
        assert_eq!(render_cmd.pos, [0.0, 2.25, -4.5]);
        assert_eq!(render_cmd.pos[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(render_cmd.volume, 0.85);
        assert_eq!(render_cmd.pitch, 1.15);

        let back_to_sim: tethys_sim::AudioCmd = render_cmd.into();
        assert_eq!(back_to_sim, sim_cmd);
        assert_eq!(back_to_sim.bus_kind(), tethys_sim::AudioBus::Sfx);
        assert_eq!(
            back_to_sim.flags_typed(),
            tethys_sim::AudioCmdFlags::SPATIAL
        );
        assert_eq!(back_to_sim._reserved, [0, 0]);
    }

    #[test]
    fn audio_cmd_try_from_rejects_lossy_sim_commands_and_lossy_helper_inspects_fields() {
        let handle: Handle<tethys_sim::SoundTag> = Handle::new(14, 1).expect("valid handle");
        let entity = EntityId {
            index: 3,
            generation: 2,
        };

        let stop_cmd =
            tethys_sim::AudioCmd::stop(10, entity, 100, handle, tethys_sim::AudioBus::Sfx);
        assert_eq!(
            AudioCmd::try_from(stop_cmd),
            Err(AudioCmdBridgeError {
                bus: tethys_sim::AUDIO_BUS_SFX,
                flags: tethys_sim::AudioCmdFlags::STOP,
            })
        );

        let ui_cmd = tethys_sim::AudioCmd::ui(11, entity, 101, handle, 0.5, 1.0);
        assert_eq!(
            AudioCmd::try_from(ui_cmd),
            Err(AudioCmdBridgeError {
                bus: tethys_sim::AUDIO_BUS_UI,
                flags: tethys_sim::AudioCmdFlags::NONE,
            })
        );

        let music_cmd = tethys_sim::AudioCmd::music(12, entity, 102, handle, 0.7, 1.0, true);
        assert_eq!(
            AudioCmd::try_from(music_cmd),
            Err(AudioCmdBridgeError {
                bus: tethys_sim::AUDIO_BUS_MUSIC,
                flags: tethys_sim::AudioCmdFlags::LOOPING,
            })
        );

        let looping_spatial =
            tethys_sim::AudioCmd::spatial(13, entity, 103, handle, [1.0, 2.0, 3.0], 0.9, 1.0)
                .with_looping(true);
        assert_eq!(
            AudioCmd::try_from(looping_spatial),
            Err(AudioCmdBridgeError {
                bus: tethys_sim::AUDIO_BUS_SFX,
                flags: tethys_sim::AudioCmdFlags::SPATIAL.union(tethys_sim::AudioCmdFlags::LOOPING),
            })
        );

        let non_spatial_sfx = tethys_sim::AudioCmd::new(
            14,
            entity,
            104,
            handle,
            [0.0, 0.0, 0.0],
            0.8,
            1.0,
            tethys_sim::AudioBus::Sfx,
            tethys_sim::AudioCmdFlags::NONE,
        );
        assert_eq!(
            AudioCmd::try_from(non_spatial_sfx),
            Err(AudioCmdBridgeError {
                bus: tethys_sim::AUDIO_BUS_SFX,
                flags: tethys_sim::AudioCmdFlags::NONE,
            })
        );

        let unknown_bus = tethys_sim::AudioCmd {
            bus: 99,
            ..tethys_sim::AudioCmd::spatial(15, entity, 105, handle, [0.0; 3], 0.5, 1.0)
        };
        assert_eq!(
            AudioCmd::try_from(unknown_bus),
            Err(AudioCmdBridgeError {
                bus: 99,
                flags: tethys_sim::AudioCmdFlags::SPATIAL,
            })
        );

        // Explicit lossy helper preserves payload fields while dropping bus/flags.
        let inspected = AudioCmd::from_sim_lossy(looping_spatial);
        assert_eq!(inspected.tick, 13);
        assert_eq!(inspected.entity_id, entity);
        assert_eq!(inspected.event_id, 103);
        assert_eq!(inspected.sound_handle, handle);
        assert_eq!(inspected.pos, [1.0, 2.0, 3.0]);
        assert_eq!(inspected.volume, 0.9);
        assert_eq!(inspected.pitch, 1.0);
    }
}
