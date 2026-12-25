//! Pure-Rust Radiance Cascades 2D (RC2D) configuration contracts, constant-size spatial-angular
//! atlas math, view-space (`+Y` up) to WebGPU UV (`+V` down) normal-modulation CPU reference math,
//! and [`ZeroBakeRasterLightingBackend`].
//!
//! All configuration types are deterministic (`canonicalize_zero_f32`), serde-serializable, and
//! validated with [`RenderError::invalid_resource_desc`]. The spatial-angular atlas invariants
//! guarantee an exact `2 << cascade_count` alignment on both axes so the coarsest cascade always
//! has at least a `2x2` probe grid per angular sub-block on every viewport (including `1x1` and
//! odd dimensions).

use core::f32::consts::TAU;

use serde::{Deserialize, Serialize};
use tethys_core::math::{Vec3, canonicalize_zero_f32};
use tethys_sim::WorldProfile;

use crate::error::{RenderError, RenderResult};
use crate::gi3d::Gi3dConfig;
use crate::hooks::{LightingBackend, LightingBackendCapabilities, LightingFrameInputs};
use crate::presentation::PresentationFrame;
use crate::resource::RenderProfile;
use crate::scene::gpu_assets::GpuResourceRegistry;
use crate::screenshot::DebugView;

/// Minimum supported Radiance Cascades 2D cascade count (`2`).
pub const RC2D_MIN_CASCADES: u32 = 2;

/// Maximum supported Radiance Cascades 2D cascade count (`6`).
pub const RC2D_MAX_CASCADES: u32 = 6;

/// Minimum supported internal RC2D resolution scale relative to the render target (`0.25`).
pub const RC2D_MIN_RESOLUTION_SCALE: f32 = 0.25;

/// Maximum supported internal RC2D resolution scale relative to the render target (`1.0`).
pub const RC2D_MAX_RESOLUTION_SCALE: f32 = 1.0;

/// Strict upper ceiling (in active RC2D texels) for surface-normal sample bias (`0.35`).
///
/// Enforced to prevent thin-wall light leakage at [`RenderProfile::WebLite`] `0.25x` resolution.
pub const RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS: f32 = 0.35;

/// Default surface-normal sample bias in active RC2D texels (`0.30`).
pub const RC2D_DEFAULT_NORMAL_SAMPLE_BIAS_TEXELS: f32 = 0.30;

/// Default view-space `+Z` bias applied when projecting 2D cascade directions for normal
/// modulation (`0.55`).
pub const RC2D_DEFAULT_NORMAL_Z_BIAS: f32 = 0.55;

/// Default Cascade 0 ray interval length in active RC2D texels (`1.5`).
pub const RC2D_DEFAULT_BASE_INTERVAL_TEXELS: f32 = 1.5;

/// Default RC2D resolution scale for [`RenderProfile::IndieStandard`] (`0.5`).
pub const RC2D_INDIE_STANDARD_SCALE: f32 = 0.5;

/// Default RC2D cascade count for [`RenderProfile::IndieStandard`] (`5`).
pub const RC2D_INDIE_STANDARD_CASCADES: u32 = 5;

/// Default RC2D ray-march step limit per cascade interval for [`RenderProfile::IndieStandard`] (`16`).
pub const RC2D_INDIE_STANDARD_RAY_STEPS: u32 = 16;

/// Default RC2D resolution scale for [`RenderProfile::WebLite`] (`0.25`).
pub const RC2D_WEB_LITE_SCALE: f32 = 0.25;

/// Default RC2D cascade count for [`RenderProfile::WebLite`] (`4`).
pub const RC2D_WEB_LITE_CASCADES: u32 = 4;

/// Default RC2D ray-march step limit per cascade interval for [`RenderProfile::WebLite`] (`12`).
pub const RC2D_WEB_LITE_RAY_STEPS: u32 = 12;

/// Minimum allowed ray-march step limit per cascade interval (`4`).
pub const RC2D_MIN_RAY_STEPS: u32 = 4;

/// Maximum allowed ray-march step limit per cascade interval (`64`).
pub const RC2D_MAX_RAY_STEPS: u32 = 64;

/// WebGPU Core `R32Uint` Jump Flood Algorithm (JFA) empty seed sentinel (`0xFFFF_FFFF`).
pub const RC2D_JFA_EMPTY_SENTINEL: u32 = 0xFFFF_FFFF;

/// Minimum emissive channel luminance considered an active emissive source for [`RadianceCascades2DMode::Auto2D`].
const RC2D_EMISSIVE_EPSILON: f32 = 1e-4;

/// Activation policy for 2D Radiance Cascades global illumination.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum RadianceCascades2DMode {
    /// Active on [`WorldProfile::Hd2D`] and [`WorldProfile::Side25D`] when [`DebugView::Final`];
    /// active on [`WorldProfile::Pure2D`] when [`DebugView::Final`] and active emissive sources
    /// are present; bypassed on [`WorldProfile::Full3D`] and non-[`DebugView::Final`] views.
    #[default]
    Auto2D,
    /// Active on all [`WorldProfile`]s whenever [`DebugView::Final`] is selected.
    Enabled,
    /// Unconditionally bypassed.
    Disabled,
}

/// Validated configuration for the 2D Radiance Cascades global illumination pass.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RadianceCascades2DConfig {
    /// Activation policy (`Auto2D` default).
    pub mode: RadianceCascades2DMode,
    /// Optional internal resolution scale relative to the render target in `[0.25, 1.0]`.
    ///
    /// When `None`, resolves to `0.5` under [`RenderProfile::IndieStandard`] and `0.25` under
    /// [`RenderProfile::WebLite`].
    pub resolution_scale: Option<f32>,
    /// Optional number of cascades in `2..=6`.
    ///
    /// When `None`, resolves to `5` under [`RenderProfile::IndieStandard`] and `4` under
    /// [`RenderProfile::WebLite`].
    pub cascade_count: Option<u32>,
    /// Optional ray-march step budget per cascade interval in `4..=64`.
    ///
    /// When `None`, resolves to `16` under [`RenderProfile::IndieStandard`] and `12` under
    /// [`RenderProfile::WebLite`].
    pub ray_step_limit: Option<u32>,
    /// Linear indirect GI radiance multiplier in `[0.0, 8.0]` (`0.0` bypasses RC2D).
    pub gi_intensity: f32,
    /// Base ray interval length for Cascade 0 in active RC2D texels in `[0.5, 16.0]`.
    pub base_interval_texels: f32,
    /// View-space `+Z` bias for normal-modulated Cascade 0 directional integration in `[0.1, 2.0]`.
    pub normal_z_bias: f32,
    /// Surface-normal UV offset bias in active RC2D texels in `[0.0, 0.35]`.
    pub normal_sample_bias_texels: f32,
    /// Optional directional-sun bounce injection strength into the RC2D scene map in `[0.0, 1.0]`.
    pub sun_bounce_strength: f32,
}

impl Default for RadianceCascades2DConfig {
    fn default() -> Self {
        Self {
            mode: RadianceCascades2DMode::Auto2D,
            resolution_scale: None,
            cascade_count: None,
            ray_step_limit: None,
            gi_intensity: 1.0,
            base_interval_texels: RC2D_DEFAULT_BASE_INTERVAL_TEXELS,
            normal_z_bias: RC2D_DEFAULT_NORMAL_Z_BIAS,
            normal_sample_bias_texels: RC2D_DEFAULT_NORMAL_SAMPLE_BIAS_TEXELS,
            sun_bounce_strength: 0.0,
        }
    }
}

/// Profile-resolved, canonicalized Radiance Cascades 2D parameters ready for GPU uniform staging.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResolvedRc2dParams {
    /// Effective internal resolution scale in `[0.25, 1.0]`.
    pub resolution_scale: f32,
    /// Effective cascade count in `2..=6`.
    pub cascade_count: u32,
    /// Effective ray-march step limit per cascade interval in `4..=64`.
    pub ray_step_limit: u32,
    /// Effective linear GI intensity multiplier in `[0.0, 8.0]`.
    pub gi_intensity: f32,
    /// Effective Cascade 0 base interval length in active texels in `[0.5, 16.0]`.
    pub base_interval_texels: f32,
    /// Effective view-space `+Z` bias in `[0.1, 2.0]`.
    pub normal_z_bias: f32,
    /// Effective surface-normal sample bias in active texels in `[0.0, 0.35]`.
    pub normal_sample_bias_texels: f32,
    /// Effective directional sun-bounce injection strength in `[0.0, 1.0]`.
    pub sun_bounce_strength: f32,
}

impl RadianceCascades2DConfig {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0` on all floating-point fields.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.resolution_scale = self.resolution_scale.map(canonicalize_zero_f32);
        self.gi_intensity = canonicalize_zero_f32(self.gi_intensity);
        self.base_interval_texels = canonicalize_zero_f32(self.base_interval_texels);
        self.normal_z_bias = canonicalize_zero_f32(self.normal_z_bias);
        self.normal_sample_bias_texels = canonicalize_zero_f32(self.normal_sample_bias_texels);
        self.sun_bounce_strength = canonicalize_zero_f32(self.sun_bounce_strength);
        self
    }

    /// Validates all [`RadianceCascades2DConfig`] bounds and finiteness invariants.
    pub fn validate(&self) -> RenderResult<()> {
        if let Some(scale) = self.resolution_scale {
            if !scale.is_finite()
                || !(RC2D_MIN_RESOLUTION_SCALE..=RC2D_MAX_RESOLUTION_SCALE).contains(&scale)
            {
                return Err(RenderError::invalid_resource_desc(format!(
                    "RadianceCascades2DConfig.resolution_scale must be finite in [{}, {}], got {scale}",
                    RC2D_MIN_RESOLUTION_SCALE, RC2D_MAX_RESOLUTION_SCALE
                )));
            }
        }
        if let Some(cascades) = self.cascade_count {
            if !(RC2D_MIN_CASCADES..=RC2D_MAX_CASCADES).contains(&cascades) {
                return Err(RenderError::invalid_resource_desc(format!(
                    "RadianceCascades2DConfig.cascade_count must be in [{}..={}], got {cascades}",
                    RC2D_MIN_CASCADES, RC2D_MAX_CASCADES
                )));
            }
        }
        if let Some(steps) = self.ray_step_limit {
            if !(RC2D_MIN_RAY_STEPS..=RC2D_MAX_RAY_STEPS).contains(&steps) {
                return Err(RenderError::invalid_resource_desc(format!(
                    "RadianceCascades2DConfig.ray_step_limit must be in [{}..={}], got {steps}",
                    RC2D_MIN_RAY_STEPS, RC2D_MAX_RAY_STEPS
                )));
            }
        }
        if !self.gi_intensity.is_finite() || !(0.0..=8.0).contains(&self.gi_intensity) {
            return Err(RenderError::invalid_resource_desc(format!(
                "RadianceCascades2DConfig.gi_intensity must be finite in [0.0, 8.0], got {}",
                self.gi_intensity
            )));
        }
        if !self.base_interval_texels.is_finite()
            || !(0.5..=16.0).contains(&self.base_interval_texels)
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "RadianceCascades2DConfig.base_interval_texels must be finite in [0.5, 16.0], got {}",
                self.base_interval_texels
            )));
        }
        if !self.normal_z_bias.is_finite() || !(0.1..=2.0).contains(&self.normal_z_bias) {
            return Err(RenderError::invalid_resource_desc(format!(
                "RadianceCascades2DConfig.normal_z_bias must be finite in [0.1, 2.0], got {}",
                self.normal_z_bias
            )));
        }
        if !self.normal_sample_bias_texels.is_finite()
            || !(0.0..=RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS).contains(&self.normal_sample_bias_texels)
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "RadianceCascades2DConfig.normal_sample_bias_texels must be finite in [0.0, {}], got {}",
                RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS, self.normal_sample_bias_texels
            )));
        }
        if !self.sun_bounce_strength.is_finite() || !(0.0..=1.0).contains(&self.sun_bounce_strength)
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "RadianceCascades2DConfig.sun_bounce_strength must be finite in [0.0, 1.0], got {}",
                self.sun_bounce_strength
            )));
        }
        Ok(())
    }

    /// Returns `true` when 2D Radiance Cascades should execute for the given `profile`,
    /// `debug_view`, and `has_emissive_sources` flag.
    ///
    /// Always returns `false` when `debug_view != DebugView::Final`, `gi_intensity <= 0.0` (or
    /// non-finite), or `mode == RadianceCascades2DMode::Disabled`.
    #[inline]
    pub fn is_active(
        &self,
        profile: WorldProfile,
        debug_view: DebugView,
        has_emissive_sources: bool,
    ) -> bool {
        if debug_view != DebugView::Final
            || !self.gi_intensity.is_finite()
            || self.gi_intensity <= 0.0
        {
            return false;
        }
        match self.mode {
            RadianceCascades2DMode::Auto2D => match profile {
                WorldProfile::Hd2D | WorldProfile::Side25D => true,
                WorldProfile::Pure2D => has_emissive_sources,
                WorldProfile::Full3D => false,
            },
            RadianceCascades2DMode::Enabled => true,
            RadianceCascades2DMode::Disabled => false,
        }
    }

    /// Resolves optional profile-driven fields against `render_profile` and returns clamped,
    /// canonicalized [`ResolvedRc2dParams`].
    pub fn effective_params(&self, render_profile: RenderProfile) -> ResolvedRc2dParams {
        let (default_scale, default_cascades, default_steps) = match render_profile {
            RenderProfile::IndieStandard => (
                RC2D_INDIE_STANDARD_SCALE,
                RC2D_INDIE_STANDARD_CASCADES,
                RC2D_INDIE_STANDARD_RAY_STEPS,
            ),
            RenderProfile::WebLite => (
                RC2D_WEB_LITE_SCALE,
                RC2D_WEB_LITE_CASCADES,
                RC2D_WEB_LITE_RAY_STEPS,
            ),
        };

        let resolution_scale = match self.resolution_scale {
            Some(s) if s.is_finite() => {
                s.clamp(RC2D_MIN_RESOLUTION_SCALE, RC2D_MAX_RESOLUTION_SCALE)
            }
            _ => default_scale,
        };
        let cascade_count = self
            .cascade_count
            .unwrap_or(default_cascades)
            .clamp(RC2D_MIN_CASCADES, RC2D_MAX_CASCADES);
        let ray_step_limit = self
            .ray_step_limit
            .unwrap_or(default_steps)
            .clamp(RC2D_MIN_RAY_STEPS, RC2D_MAX_RAY_STEPS);

        let gi_intensity = if self.gi_intensity.is_finite() {
            self.gi_intensity.clamp(0.0, 8.0)
        } else {
            0.0
        };
        let base_interval_texels = if self.base_interval_texels.is_finite() {
            self.base_interval_texels.clamp(0.5, 16.0)
        } else {
            RC2D_DEFAULT_BASE_INTERVAL_TEXELS
        };
        let normal_z_bias = if self.normal_z_bias.is_finite() {
            self.normal_z_bias.clamp(0.1, 2.0)
        } else {
            RC2D_DEFAULT_NORMAL_Z_BIAS
        };
        let normal_sample_bias_texels = if self.normal_sample_bias_texels.is_finite() {
            self.normal_sample_bias_texels
                .clamp(0.0, RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS)
        } else {
            RC2D_DEFAULT_NORMAL_SAMPLE_BIAS_TEXELS
        };
        let sun_bounce_strength = if self.sun_bounce_strength.is_finite() {
            self.sun_bounce_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };

        ResolvedRc2dParams {
            resolution_scale: canonicalize_zero_f32(resolution_scale),
            cascade_count,
            ray_step_limit,
            gi_intensity: canonicalize_zero_f32(gi_intensity),
            base_interval_texels: canonicalize_zero_f32(base_interval_texels),
            normal_z_bias: canonicalize_zero_f32(normal_z_bias),
            normal_sample_bias_texels: canonicalize_zero_f32(normal_sample_bias_texels),
            sun_bounce_strength: canonicalize_zero_f32(sun_bounce_strength),
        }
    }
}

/// Constant-size spatial-angular atlas geometry for a 2D Radiance Cascades hierarchy.
///
/// Both axes of [`Self::atlas_size`] are rounded up to a multiple of
/// `alignment = 2_u32 << cascade_count` (minimum `alignment`), guaranteeing that the coarsest
/// cascade `C - 1` (`dir_side = 1 << C`) always has `probe_w >= 2` and `probe_h >= 2` texels per
/// angular sub-block so bilinear half-texel sub-block clamping never collapses.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Rc2dAtlasDimensions {
    /// Source scene render-target resolution `[width, height]` in physical pixels (`>= 1`).
    pub render_size: [u32; 2],
    /// Active isotropic RC2D viewport region `[ceil(w * scale).max(1), ceil(h * scale).max(1)]`.
    pub active_size: [u32; 2],
    /// Padded constant-size cascade atlas dimensions aligned to [`Self::alignment`].
    pub atlas_size: [u32; 2],
    /// Number of cascades in `RC2D_MIN_CASCADES..=RC2D_MAX_CASCADES`.
    pub cascade_count: u32,
    /// Required spatial-angular alignment (`2_u32 << cascade_count`).
    pub alignment: u32,
}

/// Spatial-angular layout and ray interval bounds for a single RC2D cascade level.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Rc2dCascadeLevelDesc {
    /// Zero-based cascade index (`0` = finest spatial / coarsest angular).
    pub cascade_index: u32,
    /// Number of angular direction blocks along each axis (`1_u32 << (cascade_index + 1)`).
    pub dir_side: u32,
    /// Total discrete ray directions in this cascade (`dir_side * dir_side = 4^(cascade_index + 1)`).
    pub dir_count: u32,
    /// Probe grid dimensions `[atlas_w / dir_side, atlas_h / dir_side]` (`>= [2, 2]`).
    pub probe_grid: [u32; 2],
    /// Spacing between adjacent probes in active/atlas texels (`dir_side as f32`).
    pub probe_spacing_texels: f32,
    /// Start distance of this cascade's ray-march interval in active texels.
    pub interval_start_texels: f32,
    /// End distance of this cascade's ray-march interval in active texels.
    pub interval_end_texels: f32,
}

impl Rc2dAtlasDimensions {
    /// Returns `[active_w / atlas_w, active_h / atlas_h]` mapping active-viewport UV `[0, 1]`
    /// into the padded constant-size cascade atlas UV `[0, active / atlas]`.
    #[inline]
    pub fn active_to_atlas_uv_scale(&self) -> [f32; 2] {
        let atlas_w = self.atlas_size[0].max(1) as f32;
        let atlas_h = self.atlas_size[1].max(1) as f32;
        [
            canonicalize_zero_f32((self.active_size[0] as f32) / atlas_w),
            canonicalize_zero_f32((self.active_size[1] as f32) / atlas_h),
        ]
    }

    /// Returns the diagonal length of [`Self::active_size`] in texels (`hypot(active_w, active_h)`).
    #[inline]
    pub fn active_diagonal_texels(&self) -> f32 {
        canonicalize_zero_f32((self.active_size[0] as f32).hypot(self.active_size[1] as f32))
    }

    /// Computes the [`Rc2dCascadeLevelDesc`] for `cascade_idx` using
    /// [`RC2D_DEFAULT_BASE_INTERVAL_TEXELS`].
    #[inline]
    pub fn cascade_level(&self, cascade_idx: u32) -> Rc2dCascadeLevelDesc {
        self.cascade_level_with_base(cascade_idx, RC2D_DEFAULT_BASE_INTERVAL_TEXELS)
    }

    fn cascade_level_with_base(
        &self,
        cascade_idx: u32,
        base_interval_texels: f32,
    ) -> Rc2dCascadeLevelDesc {
        let c_count = self
            .cascade_count
            .clamp(RC2D_MIN_CASCADES, RC2D_MAX_CASCADES);
        let c = cascade_idx.min(c_count - 1);
        let dir_side = 1_u32 << (c + 1);
        let dir_count = dir_side * dir_side;
        let probe_w = (self.atlas_size[0] / dir_side).max(1);
        let probe_h = (self.atlas_size[1] / dir_side).max(1);

        let base = if base_interval_texels.is_finite() {
            base_interval_texels.clamp(0.5, 16.0)
        } else {
            RC2D_DEFAULT_BASE_INTERVAL_TEXELS
        };
        let pow4_c = 1_u32 << (2 * c);
        let pow4_next = 1_u32 << (2 * (c + 1));
        let start = base * (((pow4_c - 1) as f32) / 3.0);
        let end_geom = base * (((pow4_next - 1) as f32) / 3.0);
        let end = if c + 1 == c_count {
            end_geom.max(self.active_diagonal_texels() + 2.0)
        } else {
            end_geom
        };

        Rc2dCascadeLevelDesc {
            cascade_index: c,
            dir_side,
            dir_count,
            probe_grid: [probe_w, probe_h],
            probe_spacing_texels: canonicalize_zero_f32(dir_side as f32),
            interval_start_texels: canonicalize_zero_f32(start),
            interval_end_texels: canonicalize_zero_f32(end),
        }
    }
}

/// Computes the isotropic active viewport size and `2 << cascade_count`-aligned constant-size
/// cascade atlas dimensions for `render_size`, `resolution_scale`, and `cascade_count`.
pub fn compute_rc2d_atlas_dims(
    render_size: [u32; 2],
    resolution_scale: f32,
    cascade_count: u32,
) -> Rc2dAtlasDimensions {
    let safe_render = [render_size[0].max(1), render_size[1].max(1)];
    let scale = if resolution_scale.is_finite() {
        resolution_scale.clamp(RC2D_MIN_RESOLUTION_SCALE, RC2D_MAX_RESOLUTION_SCALE)
    } else {
        RC2D_INDIE_STANDARD_SCALE
    };
    let clamped_cascades = cascade_count.clamp(RC2D_MIN_CASCADES, RC2D_MAX_CASCADES);
    let alignment = 2_u32 << clamped_cascades;

    let active_w = (((safe_render[0] as f32) * scale).ceil() as u32).max(1);
    let active_h = (((safe_render[1] as f32) * scale).ceil() as u32).max(1);

    let atlas_w = active_w.div_ceil(alignment).max(1) * alignment;
    let atlas_h = active_h.div_ceil(alignment).max(1) * alignment;

    Rc2dAtlasDimensions {
        render_size: safe_render,
        active_size: [active_w, active_h],
        atlas_size: [atlas_w, atlas_h],
        cascade_count: clamped_cascades,
        alignment,
    }
}

/// Computes all [`Rc2dCascadeLevelDesc`] entries (`0..dims.cascade_count`) with geometric
/// branching factor `4` and coarsest-cascade diagonal reach coverage.
pub fn compute_rc2d_cascade_intervals(
    dims: Rc2dAtlasDimensions,
    base_interval_texels: f32,
) -> Vec<Rc2dCascadeLevelDesc> {
    let c_count = dims
        .cascade_count
        .clamp(RC2D_MIN_CASCADES, RC2D_MAX_CASCADES);
    (0..c_count)
        .map(|c| dims.cascade_level_with_base(c, base_interval_texels))
        .collect()
}

/// Computes the descending power-of-two Jump Flood Algorithm (JFA) step sizes covering
/// `dims.active_size`, from `next_power_of_two(max(active_w, active_h)) / 2` down to `1`
/// (always at least `[1]`).
pub fn compute_rc2d_jfa_steps(dims: Rc2dAtlasDimensions) -> Vec<u32> {
    let max_dim = dims.active_size[0].max(dims.active_size[1]);
    if max_dim <= 1 {
        return vec![1];
    }
    let mut step = (max_dim.next_power_of_two() / 2).max(1);
    let mut steps = Vec::new();
    while step >= 1 {
        steps.push(step);
        step >>= 1;
    }
    steps
}

/// Packs 2D unsigned texel seed coordinates `(x, y)` (`0..=65534`) into a WebGPU Core `R32Uint`
/// JFA seed payload (`(x & 0xFFFF) | ((y & 0xFFFF) << 16)`).
#[inline]
pub const fn pack_rc2d_jfa_seed(x: u32, y: u32) -> u32 {
    (x & 0xFFFF) | ((y & 0xFFFF) << 16)
}

/// Unpacks a WebGPU Core `R32Uint` JFA seed payload into `Some([x, y])`, returning `None` for
/// [`RC2D_JFA_EMPTY_SENTINEL`].
#[inline]
pub const fn unpack_rc2d_jfa_seed(packed: u32) -> Option<[u32; 2]> {
    if packed == RC2D_JFA_EMPTY_SENTINEL {
        None
    } else {
        Some([packed & 0xFFFF, packed >> 16])
    }
}

/// Returns the unit 2D ray direction `[cos(theta), sin(theta)]` in screen/atlas UV space (`+X`
/// right, `+V` down) for Cascade 0 direction index `dir_index ∈ 0..4`
/// (`theta = (dir_index + 0.5) * TAU / 4`, i.e. `45°, 135°, 225°, 315°`).
#[inline]
pub fn rc2d_cascade0_direction_uv(dir_index: u32) -> [f32; 2] {
    let idx = dir_index & 3;
    let theta = (idx as f32 + 0.5) * (TAU / 4.0);
    [
        canonicalize_zero_f32(theta.cos()),
        canonicalize_zero_f32(theta.sin()),
    ]
}

/// Returns the unit 3D ray direction in right-handed camera view space (`+X` right, `+Y` up, `+Z`
/// toward viewer) for Cascade 0 direction index `dir_index ∈ 0..4`.
///
/// Applies the explicit screen-UV (`+V` down) to view-space (`+Y` up) Y-flip:
/// `normalize([cos(theta), -sin(theta), normal_z_bias])`.
#[inline]
pub fn rc2d_cascade0_direction_view(dir_index: u32, normal_z_bias: f32) -> [f32; 3] {
    let [dx, dy_uv] = rc2d_cascade0_direction_uv(dir_index);
    let z_bias = if normal_z_bias.is_finite() {
        normal_z_bias.clamp(0.1, 2.0)
    } else {
        RC2D_DEFAULT_NORMAL_Z_BIAS
    };
    let dir = Vec3::new(dx, -dy_uv, z_bias).normalize();
    [
        canonicalize_zero_f32(dir.x),
        canonicalize_zero_f32(dir.y),
        canonicalize_zero_f32(dir.z),
    ]
}

/// Evaluates normal-modulated Cascade 0 indirect irradiance from a view-space surface normal
/// `n_view` (`+X` right, `+Y` up, `+Z` toward viewer) and the 4 Cascade 0 directional radiance
/// samples `dir_radiance` (`0..4` matching [`rc2d_cascade0_direction_uv`]).
///
/// Normalized such that a flat front-facing normal `[0, 0, 1]` produces exact unit gain (the
/// unweighted mean of `dir_radiance`), while tilted normals modulate toward the matching emitter
/// quadrant with the explicit `+Y` up vs `+V` down Y-flip.
pub fn evaluate_rc2d_normal_modulation(
    n_view: [f32; 3],
    dir_radiance: [[f32; 3]; 4],
    normal_z_bias: f32,
) -> [f32; 3] {
    let raw_n = Vec3::from_array(n_view);
    let n = if raw_n.is_finite() && raw_n.length_squared() > 1e-12 {
        raw_n.normalize()
    } else {
        Vec3::Z
    };
    let z_bias = if normal_z_bias.is_finite() {
        normal_z_bias.clamp(0.1, 2.0)
    } else {
        RC2D_DEFAULT_NORMAL_Z_BIAS
    };
    let inv_flat_gain = (1.0 + z_bias * z_bias).sqrt() / z_bias;

    let mut acc = [0.0_f32; 3];
    for (i, rad) in dir_radiance.iter().enumerate() {
        let dir_view = Vec3::from_array(rc2d_cascade0_direction_view(i as u32, z_bias));
        let weight = n.dot(dir_view).max(0.0) * inv_flat_gain * 0.25;
        for c in 0..3 {
            let v = if rad[c].is_finite() {
                rad[c].max(0.0)
            } else {
                0.0
            };
            acc[c] += v * weight;
        }
    }

    [
        canonicalize_zero_f32(acc[0]),
        canonicalize_zero_f32(acc[1]),
        canonicalize_zero_f32(acc[2]),
    ]
}

/// Deterministically scans visible 3D entities and 2D/HD-2D Sprite-Cards in `frame` against
/// `registry` to determine whether any active emissive sources are present.
///
/// - **3D entities**: visible with a valid registered [`crate::presentation::RenderMaterial`] whose
///   `emissive_color` has any finite channel `> 1e-4` (glTF semantics: `emissive_texture: INVALID`
///   binds `white_srgb`, so non-zero `emissive_color` emits).
/// - **Sprite-Cards**: finite positive `size[0] > 0 && size[1] > 0`, a valid `emissive_texture`
///   handle (since `emissive_texture: INVALID` binds `black_srgb`), and `emissive_factor` with any
///   finite channel `> 1e-4`.
pub fn has_active_emissive_sources(
    frame: &PresentationFrame,
    registry: &GpuResourceRegistry,
) -> bool {
    for entity in &frame.entities {
        if !entity.visible || !entity.material_handle.is_valid() {
            continue;
        }
        if let Some(material) = registry.material(entity.material_handle) {
            if material
                .emissive_color
                .iter()
                .any(|&c| c.is_finite() && c > RC2D_EMISSIVE_EPSILON)
            {
                return true;
            }
        }
    }

    for card in &frame.sprite_cards {
        if !card.size[0].is_finite()
            || !card.size[1].is_finite()
            || card.size[0] <= 0.0
            || card.size[1] <= 0.0
        {
            continue;
        }
        if !card.emissive_texture.is_valid() {
            continue;
        }
        if card
            .emissive_factor
            .iter()
            .any(|&c| c.is_finite() && c > RC2D_EMISSIVE_EPSILON)
        {
            return true;
        }
    }

    false
}

/// Concrete 1.0 Zero-Bake Raster [`LightingBackend`] driving 2D Radiance Cascades, 3D SDF +
/// irradiance probe GI, and SDSM directional shadows without hardware ray queries or offline
/// lightmap baking.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ZeroBakeRasterLightingBackend {
    config: RadianceCascades2DConfig,
    gi3d_config: Gi3dConfig,
    last_active: bool,
    last_gi3d_active: bool,
}

impl ZeroBakeRasterLightingBackend {
    /// Constructs a [`ZeroBakeRasterLightingBackend`] after validating `config`.
    pub fn new(config: RadianceCascades2DConfig) -> RenderResult<Self> {
        let config = config.canonicalized();
        config.validate()?;
        Ok(Self {
            config,
            gi3d_config: Gi3dConfig::default(),
            last_active: false,
            last_gi3d_active: false,
        })
    }

    /// Constructs a [`ZeroBakeRasterLightingBackend`] with default [`RadianceCascades2DConfig`]
    /// and [`Gi3dConfig`].
    #[inline]
    pub fn with_default_config() -> Self {
        Self {
            config: RadianceCascades2DConfig::default(),
            gi3d_config: Gi3dConfig::default(),
            last_active: false,
            last_gi3d_active: false,
        }
    }

    /// Returns the active [`RadianceCascades2DConfig`].
    #[inline]
    pub const fn config(&self) -> RadianceCascades2DConfig {
        self.config
    }

    /// Validates and replaces the active [`RadianceCascades2DConfig`].
    pub fn set_config(&mut self, config: RadianceCascades2DConfig) -> RenderResult<()> {
        let config = config.canonicalized();
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// Returns whether RC2D was active on the most recent [`LightingBackend::prepare_frame`] call.
    #[inline]
    pub const fn last_active(&self) -> bool {
        self.last_active
    }

    /// Returns the active [`Gi3dConfig`].
    #[inline]
    pub const fn gi3d_config(&self) -> Gi3dConfig {
        self.gi3d_config
    }

    /// Validates and replaces the active [`Gi3dConfig`].
    pub fn set_gi3d_config(&mut self, config: Gi3dConfig) -> RenderResult<()> {
        let config = config.canonicalized();
        config.validate()?;
        self.gi3d_config = config;
        Ok(())
    }

    /// Returns whether 3D SDF + probe GI was active on the most recent
    /// [`LightingBackend::prepare_frame`] call.
    #[inline]
    pub const fn last_gi3d_active(&self) -> bool {
        self.last_gi3d_active
    }
}

impl LightingBackend for ZeroBakeRasterLightingBackend {
    #[inline]
    fn name(&self) -> &'static str {
        "zero_bake_raster"
    }

    #[inline]
    fn capabilities(&self) -> LightingBackendCapabilities {
        LightingBackendCapabilities {
            supports_radiance_cascades_2d: true,
            supports_sdf_probe_gi_3d: true,
            supports_sdsm_shadows: true,
            requires_ray_query: false,
        }
    }

    fn prepare_frame(&mut self, inputs: &LightingFrameInputs) -> RenderResult<()> {
        self.config.validate()?;
        self.gi3d_config.validate()?;
        if inputs.depth == Some(inputs.output_hdr) {
            return Err(RenderError::invalid_resource_desc(format!(
                "LightingFrameInputs.depth ({}) must not alias output_hdr ({})",
                inputs.output_hdr, inputs.output_hdr
            )));
        }
        if inputs.normals == Some(inputs.output_hdr) {
            return Err(RenderError::invalid_resource_desc(format!(
                "LightingFrameInputs.normals ({}) must not alias output_hdr ({})",
                inputs.output_hdr, inputs.output_hdr
            )));
        }
        self.last_active = self
            .config
            .is_active(inputs.world_profile, DebugView::Final, true);
        self.last_gi3d_active = self.gi3d_config.is_active(
            inputs.world_profile,
            inputs.render_profile,
            DebugView::Final,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tethys_core::Handle;
    use tethys_ecs::EntityId;
    use tethys_sim::{GlobalTransform3D, PhysicsPlane};

    use super::*;
    use crate::error::RenderErrorCode;
    use crate::presentation::{
        ExtractedEntity, RenderEnvironment, RenderMaterial, SpriteCardInstance,
    };
    use crate::resource::ResourceId;
    use crate::scene::camera::RenderCamera;

    #[test]
    fn config_canonicalization_and_validation_enforces_strict_bounds() {
        let neg_zero = RadianceCascades2DConfig {
            resolution_scale: Some(0.5),
            gi_intensity: -0.0,
            normal_sample_bias_texels: -0.0,
            sun_bounce_strength: -0.0,
            ..RadianceCascades2DConfig::default()
        }
        .canonicalized();

        assert_eq!(neg_zero.gi_intensity.to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            neg_zero.normal_sample_bias_texels.to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(neg_zero.sun_bounce_strength.to_bits(), 0.0_f32.to_bits());
        neg_zero.validate().expect("canonicalized config is valid");

        let def = RadianceCascades2DConfig::default();
        def.validate().expect("default config is valid");

        // Boundary normal_sample_bias_texels == 0.35 is allowed; > 0.35 must be rejected!
        RadianceCascades2DConfig {
            normal_sample_bias_texels: RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS,
            ..def
        }
        .validate()
        .expect("0.35 ceiling is valid");

        let invalid_cases = [
            RadianceCascades2DConfig {
                resolution_scale: Some(0.24),
                ..def
            },
            RadianceCascades2DConfig {
                resolution_scale: Some(1.01),
                ..def
            },
            RadianceCascades2DConfig {
                resolution_scale: Some(f32::NAN),
                ..def
            },
            RadianceCascades2DConfig {
                resolution_scale: Some(f32::INFINITY),
                ..def
            },
            RadianceCascades2DConfig {
                cascade_count: Some(1),
                ..def
            },
            RadianceCascades2DConfig {
                cascade_count: Some(7),
                ..def
            },
            RadianceCascades2DConfig {
                ray_step_limit: Some(3),
                ..def
            },
            RadianceCascades2DConfig {
                ray_step_limit: Some(65),
                ..def
            },
            RadianceCascades2DConfig {
                gi_intensity: -0.01,
                ..def
            },
            RadianceCascades2DConfig {
                gi_intensity: 8.01,
                ..def
            },
            RadianceCascades2DConfig {
                gi_intensity: f32::NAN,
                ..def
            },
            RadianceCascades2DConfig {
                base_interval_texels: 0.49,
                ..def
            },
            RadianceCascades2DConfig {
                base_interval_texels: 16.01,
                ..def
            },
            RadianceCascades2DConfig {
                base_interval_texels: f32::INFINITY,
                ..def
            },
            RadianceCascades2DConfig {
                normal_z_bias: 0.09,
                ..def
            },
            RadianceCascades2DConfig {
                normal_z_bias: 2.01,
                ..def
            },
            RadianceCascades2DConfig {
                normal_sample_bias_texels: -0.01,
                ..def
            },
            RadianceCascades2DConfig {
                normal_sample_bias_texels: 0.351,
                ..def
            },
            RadianceCascades2DConfig {
                normal_sample_bias_texels: f32::NAN,
                ..def
            },
            RadianceCascades2DConfig {
                sun_bounce_strength: -0.01,
                ..def
            },
            RadianceCascades2DConfig {
                sun_bounce_strength: 1.01,
                ..def
            },
            RadianceCascades2DConfig {
                sun_bounce_strength: f32::NEG_INFINITY,
                ..def
            },
        ];

        for bad in invalid_cases {
            assert_eq!(
                bad.validate().unwrap_err().error_code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc,
                "expected invalid_resource_desc for {bad:?}"
            );
        }
    }

    #[test]
    fn profile_resolution_and_1080p_atlas_dimensions_match_spec() {
        let cfg = RadianceCascades2DConfig::default();

        // WebLite: 0.25x, 4 cascades, 12 steps -> 1080p active 480x270 -> atlas 480x288
        let web_params = cfg.effective_params(RenderProfile::WebLite);
        assert_eq!(web_params.resolution_scale, RC2D_WEB_LITE_SCALE);
        assert_eq!(web_params.cascade_count, RC2D_WEB_LITE_CASCADES);
        assert_eq!(web_params.ray_step_limit, RC2D_WEB_LITE_RAY_STEPS);
        let web_dims = compute_rc2d_atlas_dims(
            [1920, 1080],
            web_params.resolution_scale,
            web_params.cascade_count,
        );
        assert_eq!(web_dims.active_size, [480, 270]);
        assert_eq!(web_dims.alignment, 32);
        assert_eq!(web_dims.atlas_size, [480, 288]);

        // IndieStandard: 0.5x, 5 cascades, 16 steps -> 1080p active 960x540 -> atlas 960x576
        let indie_params = cfg.effective_params(RenderProfile::IndieStandard);
        assert_eq!(indie_params.resolution_scale, RC2D_INDIE_STANDARD_SCALE);
        assert_eq!(indie_params.cascade_count, RC2D_INDIE_STANDARD_CASCADES);
        assert_eq!(indie_params.ray_step_limit, RC2D_INDIE_STANDARD_RAY_STEPS);
        let indie_dims = compute_rc2d_atlas_dims(
            [1920, 1080],
            indie_params.resolution_scale,
            indie_params.cascade_count,
        );
        assert_eq!(indie_dims.active_size, [960, 540]);
        assert_eq!(indie_dims.alignment, 64);
        assert_eq!(indie_dims.atlas_size, [960, 576]);
    }

    #[test]
    fn spatial_angular_invariant_and_coarsest_2x2_probe_guard_across_viewports() {
        let viewports = [[1, 1], [17, 13], [1920, 1080], [3840, 2160]];
        let scales = [0.25_f32, 0.5_f32, 1.0_f32];

        for vp in viewports {
            for scale in scales {
                for cascades in RC2D_MIN_CASCADES..=RC2D_MAX_CASCADES {
                    let dims = compute_rc2d_atlas_dims(vp, scale, cascades);
                    let expected_align = 2_u32 << cascades;
                    assert_eq!(dims.alignment, expected_align);
                    assert_eq!(dims.atlas_size[0] % expected_align, 0);
                    assert_eq!(dims.atlas_size[1] % expected_align, 0);
                    assert!(dims.atlas_size[0] >= dims.active_size[0]);
                    assert!(dims.atlas_size[1] >= dims.active_size[1]);

                    let levels =
                        compute_rc2d_cascade_intervals(dims, RC2D_DEFAULT_BASE_INTERVAL_TEXELS);
                    assert_eq!(levels.len(), cascades as usize);

                    for (idx, level) in levels.iter().enumerate() {
                        assert_eq!(level.cascade_index, idx as u32);
                        assert_eq!(level.dir_side, 1_u32 << (idx as u32 + 1));
                        assert_eq!(level.dir_count, level.dir_side * level.dir_side);
                        assert!(
                            level.probe_grid[0] >= 2 && level.probe_grid[1] >= 2,
                            "coarsest probe grid must be >= 2x2 for vp={vp:?} scale={scale} C={cascades} c={idx}: {:?}",
                            level.probe_grid
                        );

                        // Sub-block UV clamp [min + 0.5*texel, max - 0.5*texel] strictly satisfies min < max.
                        let texel_u = 1.0_f32 / (dims.atlas_size[0] as f32);
                        let texel_v = 1.0_f32 / (dims.atlas_size[1] as f32);
                        let sub_w = (level.probe_grid[0] as f32) * texel_u;
                        let sub_h = (level.probe_grid[1] as f32) * texel_v;
                        assert!(0.5 * texel_u < sub_w - 0.5 * texel_u);
                        assert!(0.5 * texel_v < sub_h - 0.5 * texel_v);

                        if idx > 0 {
                            assert!(
                                (level.interval_start_texels - levels[idx - 1].interval_end_texels)
                                    .abs()
                                    < 1e-4
                            );
                        } else {
                            assert_eq!(level.interval_start_texels.to_bits(), 0.0_f32.to_bits());
                        }
                        assert!(level.interval_end_texels > level.interval_start_texels);
                    }

                    // Coarsest cascade covers full active viewport diagonal + 2 texels.
                    let coarsest = levels.last().expect("at least 2 cascades");
                    assert!(coarsest.interval_end_texels >= dims.active_diagonal_texels() + 2.0);
                }
            }
        }
    }

    #[test]
    fn jfa_r32uint_seed_pack_unpack_and_step_schedule() {
        for (x, y) in [(0, 0), (3840, 2160), (65534, 65534)] {
            let packed = pack_rc2d_jfa_seed(x, y);
            assert_ne!(packed, RC2D_JFA_EMPTY_SENTINEL);
            assert_eq!(unpack_rc2d_jfa_seed(packed), Some([x, y]));
        }
        assert_eq!(unpack_rc2d_jfa_seed(RC2D_JFA_EMPTY_SENTINEL), None);

        let tiny = compute_rc2d_atlas_dims([1, 1], 0.25, 4);
        assert_eq!(compute_rc2d_jfa_steps(tiny), vec![1]);

        let web_1080p = compute_rc2d_atlas_dims([1920, 1080], 0.25, 4);
        assert_eq!(
            compute_rc2d_jfa_steps(web_1080p),
            vec![256, 128, 64, 32, 16, 8, 4, 2, 1]
        );
    }

    #[test]
    fn normal_modulation_unit_gain_and_explicit_view_space_y_flip() {
        let z_bias = RC2D_DEFAULT_NORMAL_Z_BIAS;
        let uniform_rad = [[2.0, 4.0, 6.0]; 4];

        // Flat front-facing normal [0, 0, 1] yields exact unit gain (mean of the 4 directions).
        let flat = evaluate_rc2d_normal_modulation([0.0, 0.0, 1.0], uniform_rad, z_bias);
        assert!((flat[0] - 2.0).abs() < 1e-5);
        assert!((flat[1] - 4.0).abs() < 1e-5);
        assert!((flat[2] - 6.0).abs() < 1e-5);

        // Right emitter (+X in UV = dir 0 & dir 3) vs Left emitter (-X in UV = dir 1 & dir 2).
        let right_emit = [[1.0, 0.0, 0.0], [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0]];
        let n_right = evaluate_rc2d_normal_modulation([1.0, 0.0, 0.0], right_emit, z_bias);
        let n_left = evaluate_rc2d_normal_modulation([-1.0, 0.0, 0.0], right_emit, z_bias);
        assert!(n_right[0] > 0.5);
        assert_eq!(n_left[0], 0.0);

        // EXPLICIT Y-FLIP verification:
        // Top of screen in WebGPU UV is -V (sin(theta) < 0 -> dir 2 @ 225° and dir 3 @ 315°).
        // Bottom of screen in WebGPU UV is +V (sin(theta) > 0 -> dir 0 @ 45° and dir 1 @ 135°).
        // A view-space +Y normal (facing UP toward top of screen) MUST respond to dir 2 & 3,
        // NOT dir 0 & 1!
        let top_emit = [[0.0; 3], [0.0; 3], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let bottom_emit = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0; 3], [0.0; 3]];

        let top_normal_sees_top =
            evaluate_rc2d_normal_modulation([0.0, 1.0, 0.0], top_emit, z_bias);
        let top_normal_sees_bottom =
            evaluate_rc2d_normal_modulation([0.0, 1.0, 0.0], bottom_emit, z_bias);
        assert!(
            top_normal_sees_top[1] > 0.5,
            "view-space +Y normal must receive top (-V) emitter radiance"
        );
        assert_eq!(
            top_normal_sees_bottom[2], 0.0,
            "view-space +Y normal must reject bottom (+V) emitter radiance"
        );

        let bottom_normal_sees_bottom =
            evaluate_rc2d_normal_modulation([0.0, -1.0, 0.0], bottom_emit, z_bias);
        let bottom_normal_sees_top =
            evaluate_rc2d_normal_modulation([0.0, -1.0, 0.0], top_emit, z_bias);
        assert!(
            bottom_normal_sees_bottom[2] > 0.5,
            "view-space -Y normal must receive bottom (+V) emitter radiance"
        );
        assert_eq!(
            bottom_normal_sees_top[1], 0.0,
            "view-space -Y normal must reject top (-V) emitter radiance"
        );
    }

    #[test]
    fn activation_policy_and_zero_bake_raster_lighting_backend_contract() {
        let auto = RadianceCascades2DConfig::default();
        assert!(auto.is_active(WorldProfile::Hd2D, DebugView::Final, false));
        assert!(auto.is_active(WorldProfile::Side25D, DebugView::Final, false));
        assert!(!auto.is_active(WorldProfile::Pure2D, DebugView::Final, false));
        assert!(auto.is_active(WorldProfile::Pure2D, DebugView::Final, true));
        assert!(!auto.is_active(WorldProfile::Full3D, DebugView::Final, true));
        assert!(!auto.is_active(WorldProfile::Hd2D, DebugView::Albedo, true));

        let enabled = RadianceCascades2DConfig {
            mode: RadianceCascades2DMode::Enabled,
            ..auto
        };
        assert!(enabled.is_active(WorldProfile::Full3D, DebugView::Final, false));
        assert!(!enabled.is_active(WorldProfile::Full3D, DebugView::Normals, true));

        let zero_gi = RadianceCascades2DConfig {
            gi_intensity: 0.0,
            ..enabled
        };
        assert!(!zero_gi.is_active(WorldProfile::Hd2D, DebugView::Final, true));

        let disabled = RadianceCascades2DConfig {
            mode: RadianceCascades2DMode::Disabled,
            ..auto
        };
        assert!(!disabled.is_active(WorldProfile::Hd2D, DebugView::Final, true));

        let mut backend = ZeroBakeRasterLightingBackend::with_default_config();
        assert_eq!(backend.name(), "zero_bake_raster");
        let caps = backend.capabilities();
        assert!(caps.supports_radiance_cascades_2d);
        assert!(caps.supports_sdf_probe_gi_3d);
        assert!(caps.supports_sdsm_shadows);
        assert!(!caps.requires_ray_query);

        let valid_inputs = LightingFrameInputs {
            world_profile: WorldProfile::Hd2D,
            render_profile: RenderProfile::IndieStandard,
            depth: Some(ResourceId(1)),
            normals: Some(ResourceId(2)),
            output_hdr: ResourceId(0),
        };
        backend
            .prepare_frame(&valid_inputs)
            .expect("valid lighting frame inputs");
        assert!(backend.last_active());
        assert!(!backend.last_gi3d_active());

        let full3d_inputs = LightingFrameInputs {
            world_profile: WorldProfile::Full3D,
            ..valid_inputs
        };
        backend
            .prepare_frame(&full3d_inputs)
            .expect("Full3D Auto2D/Auto3D frame valid");
        assert!(!backend.last_active());
        assert!(backend.last_gi3d_active());

        let full3d_weblite_inputs = LightingFrameInputs {
            world_profile: WorldProfile::Full3D,
            render_profile: RenderProfile::WebLite,
            ..valid_inputs
        };
        backend
            .prepare_frame(&full3d_weblite_inputs)
            .expect("Full3D WebLite frame valid");
        assert!(!backend.last_gi3d_active());

        let mut bad_gi3d = backend.gi3d_config();
        bad_gi3d.temporal_hysteresis = 0.0;
        assert_eq!(
            backend.set_gi3d_config(bad_gi3d).unwrap_err().error_code(),
            RenderErrorCode::ErrRenderInvalidResourceDesc
        );

        let aliased_depth = LightingFrameInputs {
            depth: Some(ResourceId(0)),
            ..valid_inputs
        };
        assert_eq!(
            backend
                .prepare_frame(&aliased_depth)
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderInvalidResourceDesc
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn has_active_emissive_sources_discriminates_meshes_and_sprites() {
        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };
        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());

        let dark_mat = registry
            .register_material(RenderMaterial::default())
            .expect("register dark material");
        let emissive_mat = registry
            .register_material(RenderMaterial {
                emissive_color: [2.0, 0.5, 0.0],
                ..RenderMaterial::default()
            })
            .expect("register emissive material");
        let valid_tex = Handle::new(1, 1).expect("valid texture handle");

        let base_frame = PresentationFrame {
            tick: 1,
            prev_tick: 0,
            alpha: 1.0,
            reset_history: false,
            profile: WorldProfile::Pure2D,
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
        };

        // 1. Empty frame -> false.
        assert!(!has_active_emissive_sources(&base_frame, &registry));

        // 2. Sprite with INVALID emissive_texture (binds black_srgb) -> false even though emissive_factor = [1, 1, 1].
        let mut sprite_invalid_tex = base_frame.clone();
        sprite_invalid_tex
            .sprite_cards
            .push(SpriteCardInstance::default());
        assert!(!has_active_emissive_sources(&sprite_invalid_tex, &registry));

        // 3. Sprite with valid emissive_texture + non-zero emissive_factor -> true.
        let mut sprite_valid_tex = base_frame.clone();
        sprite_valid_tex.sprite_cards.push(SpriteCardInstance {
            emissive_texture: valid_tex,
            ..SpriteCardInstance::default()
        });
        assert!(has_active_emissive_sources(&sprite_valid_tex, &registry));

        // 4. Sprite with valid emissive_texture but zero size -> false.
        let mut sprite_zero_size = base_frame.clone();
        sprite_zero_size.sprite_cards.push(SpriteCardInstance {
            size: [0.0, 1.0],
            emissive_texture: valid_tex,
            ..SpriteCardInstance::default()
        });
        assert!(!has_active_emissive_sources(&sprite_zero_size, &registry));

        // 5. Dark 3D entity -> false; hidden emissive 3D entity -> false; visible emissive 3D entity -> true.
        let make_entity = |visible: bool, mat| ExtractedEntity {
            entity: EntityId {
                index: 0,
                generation: 1,
            },
            stable_name: None,
            sim_prev_transform: GlobalTransform3D::IDENTITY,
            sim_curr_transform: GlobalTransform3D::IDENTITY,
            world_transform: GlobalTransform3D::IDENTITY,
            prev_world_transform: GlobalTransform3D::IDENTITY,
            visible,
            cast_shadows: true,
            receive_shadows: true,
            mesh_handle: Handle::INVALID,
            material_handle: mat,
            sdf_handle: Handle::INVALID,
            flipbook: None,
            animation_pose: None,
            prev_animation_pose: None,
            reactive_weight: 0.0,
        };

        let mut dark_mesh_frame = base_frame.clone();
        dark_mesh_frame.entities.push(make_entity(true, dark_mat));
        assert!(!has_active_emissive_sources(&dark_mesh_frame, &registry));

        let mut hidden_emissive_frame = base_frame.clone();
        hidden_emissive_frame
            .entities
            .push(make_entity(false, emissive_mat));
        assert!(!has_active_emissive_sources(
            &hidden_emissive_frame,
            &registry
        ));

        let mut visible_emissive_frame = base_frame;
        visible_emissive_frame
            .entities
            .push(make_entity(true, emissive_mat));
        assert!(has_active_emissive_sources(
            &visible_emissive_frame,
            &registry
        ));
    }
}
