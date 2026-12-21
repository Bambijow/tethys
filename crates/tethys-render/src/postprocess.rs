//! Auto-calibrated SDSM shadow configuration, resolution-normalized Tilt-Shift Bokeh DoF math,
//! physical Bloom mip sizing, and HDR filmic tonemapper contracts & CPU reference evaluators.
//!
//! All configuration types are deterministic (`canonicalize_zero_f32`), serde-serializable, and
//! validated with [`RenderError::invalid_resource_desc`]. The CPU reference evaluators mirror the
//! exact `Slang-Core` GPU math used in `sdsm_build_cascades.slang`, `forward_plus.wgsl`,
//! `sprite_card.wgsl`, `dof_coc.slang`, and `post_tonemap.slang`.

use core::fmt;

use serde::{Deserialize, Serialize};
use tethys_core::math::{Vec3, canonicalize_zero_f32};
use tethys_sim::WorldProfile;

use crate::error::{RenderError, RenderResult};
use crate::pipeline::uniforms::{
    MAX_SHADOW_CASCADES, MIN_SHADOW_CASCADES, ShadowCascadePassUniform,
};
use crate::resource::max_mip_levels;
use crate::scene::camera::RenderCamera;
use crate::screenshot::DebugView;

/// Dynamic uniform buffer stride (in bytes) per shadow cascade in the GPU SDSM cascade buffer.
///
/// Matches WebGPU Core `minUniformBufferOffsetAlignment = 256` (`4` cascades = `1024 B`, slice
/// offsets `0, 256, 512, 768`).
pub const SDSM_CASCADE_PASS_STRIDE_BYTES: u32 = 256;

const _: () = {
    assert!(
        core::mem::size_of::<ShadowCascadePassUniform>() <= SDSM_CASCADE_PASS_STRIDE_BYTES as usize
    );
    assert!(SDSM_CASCADE_PASS_STRIDE_BYTES % 256 == 0);
};

/// Base world-space normal-offset bias multiplier in shadow-map texels for analytical auto-bias.
pub const AUTO_SHADOW_NORMAL_BIAS_BASE_TEXELS: f32 = 0.65;

/// Grazing-angle (`sin(theta)`) normal-offset bias multiplier in shadow-map texels.
pub const AUTO_SHADOW_NORMAL_BIAS_SLOPE_TEXELS: f32 = 1.5;

/// Minimum clamp bound for the analytical cascade-scaled shadow depth epsilon.
pub const AUTO_SHADOW_DEPTH_EPSILON_MIN: f32 = 1e-5;

/// Maximum clamp bound for the analytical cascade-scaled shadow depth epsilon.
pub const AUTO_SHADOW_DEPTH_EPSILON_MAX: f32 = 1.5e-3;

/// Negative sentinel encoded in `ShadowUniforms.shadow_params[0]` to instruct fragment shaders
/// (`forward_plus.wgsl`, `sprite_card.wgsl`) to apply analytical normal-offset bias.
pub const AUTO_SHADOW_BIAS_SENTINEL: f32 = -1.0;

/// Reference viewport height (in physical pixels) at which [`TiltShiftDofConfig::max_blur_radius_px`]
/// is authored (`1080.0`).
pub const DOF_REFERENCE_VIEWPORT_HEIGHT: f32 = 1080.0;

/// Hard upper bound (in physical pixels) for the physical bokeh gather radius so the 32-tap
/// Golden-Angle Vogel disk kernel never separates into discrete ghost dots at 4K+.
pub const MAX_BOKEH_RADIUS_PX: f32 = 16.0;

/// Maximum supported number of Bloom mip levels (`6`).
pub const MAX_BLOOM_MIPS: u32 = 6;

/// Minimum supported number of Bloom mip levels (`1`).
pub const MIN_BLOOM_MIPS: u32 = 1;

/// Subtle relative-depth deadzone applied inside the horizontal Tilt-Shift focal band so flat
/// sprites sitting at the camera target plane stay strictly `0.0` CoC.
const FOCUS_BAND_DEPTH_DEADZONE: f32 = 0.04;

/// Shadow bias computation strategy for directional Cascaded Shadow Maps.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ShadowBiasMode {
    /// Zero-tuning analytical normal-offset bias scaled by each cascade's world-space texel size
    /// and surface normal grazing angle (`sin(theta)`).
    #[default]
    Analytical,
    /// Legacy manual world-space normal and constant depth bias read from `ShadowUniforms`.
    ManualLegacy,
}

/// Configuration for GPU Sample Distribution Shadow Maps (SDSM) and auto-calibrated shadow bias.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SdsmConfig {
    /// Whether per-frame GPU min/max depth reduction and cascade tightening are enabled.
    pub enabled: bool,
    /// Practical Split Scheme (PSSM) logarithmic/linear blend factor in `[0.0, 1.0]`.
    pub pssm_lambda: f32,
    /// Shadow bias mode (`Analytical` default vs `ManualLegacy`).
    pub bias_mode: ShadowBiasMode,
    /// Fractional safety padding applied to the reduced `[min_z, max_z]` depth span in `[0.0, 0.25]`.
    pub depth_pad_ratio: f32,
    /// Minimum view-space depth span (in meters, `> 0.0`) enforced after reduction to prevent
    /// degenerate zero-thickness cascades.
    pub min_depth_span: f32,
}

impl Default for SdsmConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            pssm_lambda: 0.65,
            bias_mode: ShadowBiasMode::Analytical,
            depth_pad_ratio: 0.02,
            min_depth_span: 0.5,
        }
    }
}

impl SdsmConfig {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0` on all floating-point fields.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.pssm_lambda = canonicalize_zero_f32(self.pssm_lambda);
        self.depth_pad_ratio = canonicalize_zero_f32(self.depth_pad_ratio);
        self.min_depth_span = canonicalize_zero_f32(self.min_depth_span);
        self
    }

    /// Validates all [`SdsmConfig`] bounds and finiteness invariants.
    pub fn validate(&self) -> RenderResult<()> {
        if !self.pssm_lambda.is_finite() || !(0.0..=1.0).contains(&self.pssm_lambda) {
            return Err(RenderError::invalid_resource_desc(format!(
                "SdsmConfig.pssm_lambda must be finite in [0.0, 1.0], got {}",
                self.pssm_lambda
            )));
        }
        if !self.depth_pad_ratio.is_finite() || !(0.0..=0.25).contains(&self.depth_pad_ratio) {
            return Err(RenderError::invalid_resource_desc(format!(
                "SdsmConfig.depth_pad_ratio must be finite in [0.0, 0.25], got {}",
                self.depth_pad_ratio
            )));
        }
        if !self.min_depth_span.is_finite() || self.min_depth_span <= 0.0 {
            return Err(RenderError::invalid_resource_desc(format!(
                "SdsmConfig.min_depth_span must be finite and > 0.0, got {}",
                self.min_depth_span
            )));
        }
        Ok(())
    }
}

/// HDR-to-display filmic tone-mapping operator applied during `PASS_TONEMAP_RESOLVE`.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum TonemapOperator {
    /// Troy Sobotka AgX (default): hue-preserving inset/sigmoid/outset curve.
    #[default]
    #[serde(rename = "agx")]
    AgX,
    /// Narkowicz ACES Filmic approximation.
    AcesFilmic,
    /// Khronos PBR Neutral tone mapper (faithful albedo with smooth highlight desaturation).
    Neutral,
}

impl TonemapOperator {
    /// Returns the stable GPU uniform ABI discriminant (`AgX = 0`, `AcesFilmic = 1`, `Neutral = 2`).
    #[inline]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::AgX => 0,
            Self::AcesFilmic => 1,
            Self::Neutral => 2,
        }
    }

    /// Returns the canonical `snake_case` identifier string (`"agx"`, `"aces_filmic"`, `"neutral"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AgX => "agx",
            Self::AcesFilmic => "aces_filmic",
            Self::Neutral => "neutral",
        }
    }
}

impl fmt::Display for TonemapOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Configuration for the energy-conserving Jimenez HDR Bloom mip chain.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BloomConfig {
    /// Whether Bloom is enabled.
    pub enabled: bool,
    /// Linear luminance threshold above which HDR pixels contribute to bloom (`>= 0.0`).
    pub threshold: f32,
    /// Quadratic soft-knee transition width in `[0.0, 1.0]`.
    pub soft_knee: f32,
    /// Additive bloom composite intensity in `[0.0, 2.0]`.
    pub intensity: f32,
    /// Requested number of half-resolution mip levels in [`MIN_BLOOM_MIPS`..=`MAX_BLOOM_MIPS`].
    pub mip_count: u32,
    /// Tent-filter upsample radius multiplier in `[0.25, 4.0]`.
    pub filter_radius: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 1.0,
            soft_knee: 0.5,
            intensity: 0.08,
            mip_count: 5,
            filter_radius: 1.0,
        }
    }
}

impl BloomConfig {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0` on all floating-point fields.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.threshold = canonicalize_zero_f32(self.threshold);
        self.soft_knee = canonicalize_zero_f32(self.soft_knee);
        self.intensity = canonicalize_zero_f32(self.intensity);
        self.filter_radius = canonicalize_zero_f32(self.filter_radius);
        self
    }

    /// Validates all [`BloomConfig`] bounds and finiteness invariants.
    pub fn validate(&self) -> RenderResult<()> {
        if !self.threshold.is_finite() || self.threshold < 0.0 {
            return Err(RenderError::invalid_resource_desc(format!(
                "BloomConfig.threshold must be finite and >= 0.0, got {}",
                self.threshold
            )));
        }
        if !self.soft_knee.is_finite() || !(0.0..=1.0).contains(&self.soft_knee) {
            return Err(RenderError::invalid_resource_desc(format!(
                "BloomConfig.soft_knee must be finite in [0.0, 1.0], got {}",
                self.soft_knee
            )));
        }
        if !self.intensity.is_finite() || !(0.0..=2.0).contains(&self.intensity) {
            return Err(RenderError::invalid_resource_desc(format!(
                "BloomConfig.intensity must be finite in [0.0, 2.0], got {}",
                self.intensity
            )));
        }
        if !(MIN_BLOOM_MIPS..=MAX_BLOOM_MIPS).contains(&self.mip_count) {
            return Err(RenderError::invalid_resource_desc(format!(
                "BloomConfig.mip_count must be in [{}..={}], got {}",
                MIN_BLOOM_MIPS, MAX_BLOOM_MIPS, self.mip_count
            )));
        }
        if !self.filter_radius.is_finite() || !(0.25..=4.0).contains(&self.filter_radius) {
            return Err(RenderError::invalid_resource_desc(format!(
                "BloomConfig.filter_radius must be finite in [0.25, 4.0], got {}",
                self.filter_radius
            )));
        }
        Ok(())
    }

    /// Returns `true` when Bloom should execute for the given `profile` and `debug_view`.
    ///
    /// Always bypassed on [`WorldProfile::Pure2D`] and non-[`DebugView::Final`] views.
    #[inline]
    pub fn is_active(&self, profile: WorldProfile, debug_view: DebugView) -> bool {
        debug_view == DebugView::Final
            && profile != WorldProfile::Pure2D
            && self.enabled
            && self.intensity > 0.0
    }
}

/// Activation policy for the physical Tilt-Shift Bokeh Depth of Field pass.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum TiltShiftDofMode {
    /// Automatically active on [`WorldProfile::Hd2D`] and bypassed on `Pure2D` / `Full3D`.
    #[default]
    AutoHd2D,
    /// Enabled on all non-`Pure2D` world profiles (`Hd2D` and `Full3D`).
    Enabled,
    /// Unconditionally disabled.
    Disabled,
}

/// Configuration for the resolution-normalized physical Tilt-Shift Bokeh Depth of Field pass.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TiltShiftDofConfig {
    /// Activation policy (`AutoHd2D` default).
    pub mode: TiltShiftDofMode,
    /// Optional explicit view-space focus distance in meters (`> 0.0`).
    ///
    /// When `None`, resolves dynamically to `length(camera.target - camera.position)` clamped
    /// to `>= camera.near`.
    pub focus_distance: Option<f32>,
    /// Normalized vertical screen-space focal band center in `[0.0, 1.0]` (`0.5` = screen center).
    pub focus_center_y: f32,
    /// Normalized half-height of the zero-blur horizontal focal band in `[0.0, 0.5]`.
    pub focus_band_half_height: f32,
    /// Virtual lens f-stop aperture in `[0.7, 32.0]` (lower f-stop = shallower depth of field).
    pub aperture_f_stop: f32,
    /// Virtual lens focal length in millimeters in `[10.0, 300.0]`.
    pub focal_length_mm: f32,
    /// Scheimpflug vertical tilt-shift strength multiplier in `[0.0, 2.0]`.
    pub tilt_strength: f32,
    /// Maximum bokeh blur radius in pixels authored at [`DOF_REFERENCE_VIEWPORT_HEIGHT`] (`1080p`),
    /// validated in `[0.0, MAX_BOKEH_RADIUS_PX]`.
    pub max_blur_radius_px: f32,
}

impl Default for TiltShiftDofConfig {
    fn default() -> Self {
        Self {
            mode: TiltShiftDofMode::AutoHd2D,
            focus_distance: None,
            focus_center_y: 0.5,
            focus_band_half_height: 0.20,
            aperture_f_stop: 2.8,
            focal_length_mm: 50.0,
            tilt_strength: 0.85,
            max_blur_radius_px: 12.0,
        }
    }
}

impl TiltShiftDofConfig {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0` on all floating-point fields.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.focus_distance = self.focus_distance.map(canonicalize_zero_f32);
        self.focus_center_y = canonicalize_zero_f32(self.focus_center_y);
        self.focus_band_half_height = canonicalize_zero_f32(self.focus_band_half_height);
        self.aperture_f_stop = canonicalize_zero_f32(self.aperture_f_stop);
        self.focal_length_mm = canonicalize_zero_f32(self.focal_length_mm);
        self.tilt_strength = canonicalize_zero_f32(self.tilt_strength);
        self.max_blur_radius_px = canonicalize_zero_f32(self.max_blur_radius_px);
        self
    }

    /// Validates all [`TiltShiftDofConfig`] bounds and finiteness invariants.
    pub fn validate(&self) -> RenderResult<()> {
        if let Some(distance) = self.focus_distance {
            if !distance.is_finite() || distance <= 0.0 {
                return Err(RenderError::invalid_resource_desc(format!(
                    "TiltShiftDofConfig.focus_distance must be finite and > 0.0, got {distance}"
                )));
            }
        }
        if !self.focus_center_y.is_finite() || !(0.0..=1.0).contains(&self.focus_center_y) {
            return Err(RenderError::invalid_resource_desc(format!(
                "TiltShiftDofConfig.focus_center_y must be finite in [0.0, 1.0], got {}",
                self.focus_center_y
            )));
        }
        if !self.focus_band_half_height.is_finite()
            || !(0.0..=0.5).contains(&self.focus_band_half_height)
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "TiltShiftDofConfig.focus_band_half_height must be finite in [0.0, 0.5], got {}",
                self.focus_band_half_height
            )));
        }
        if !self.aperture_f_stop.is_finite() || !(0.7..=32.0).contains(&self.aperture_f_stop) {
            return Err(RenderError::invalid_resource_desc(format!(
                "TiltShiftDofConfig.aperture_f_stop must be finite in [0.7, 32.0], got {}",
                self.aperture_f_stop
            )));
        }
        if !self.focal_length_mm.is_finite() || !(10.0..=300.0).contains(&self.focal_length_mm) {
            return Err(RenderError::invalid_resource_desc(format!(
                "TiltShiftDofConfig.focal_length_mm must be finite in [10.0, 300.0], got {}",
                self.focal_length_mm
            )));
        }
        if !self.tilt_strength.is_finite() || !(0.0..=2.0).contains(&self.tilt_strength) {
            return Err(RenderError::invalid_resource_desc(format!(
                "TiltShiftDofConfig.tilt_strength must be finite in [0.0, 2.0], got {}",
                self.tilt_strength
            )));
        }
        if !self.max_blur_radius_px.is_finite()
            || !(0.0..=MAX_BOKEH_RADIUS_PX).contains(&self.max_blur_radius_px)
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "TiltShiftDofConfig.max_blur_radius_px must be finite in [0.0, {}], got {}",
                MAX_BOKEH_RADIUS_PX, self.max_blur_radius_px
            )));
        }
        Ok(())
    }

    /// Returns `true` when Tilt-Shift DoF should execute for the given `profile` and `debug_view`.
    ///
    /// Always bypassed on [`WorldProfile::Pure2D`] and non-[`DebugView::Final`] views.
    #[inline]
    pub fn is_active(&self, profile: WorldProfile, debug_view: DebugView) -> bool {
        debug_view == DebugView::Final
            && profile != WorldProfile::Pure2D
            && self.max_blur_radius_px > 0.0
            && match self.mode {
                TiltShiftDofMode::AutoHd2D => profile == WorldProfile::Hd2D,
                TiltShiftDofMode::Enabled => true,
                TiltShiftDofMode::Disabled => false,
            }
    }

    /// Resolves the effective positive view-space focus distance in meters for `camera`.
    ///
    /// Uses `self.focus_distance` when provided, otherwise falls back to
    /// `length(camera.target - camera.position)`, clamped to `>= camera.near.max(1e-4)`.
    #[inline]
    pub fn effective_focus_distance(&self, camera: &RenderCamera) -> f32 {
        let min_dist = if camera.near.is_finite() {
            camera.near.max(1e-4)
        } else {
            1e-4
        };
        let raw = match self.focus_distance {
            Some(d) if d.is_finite() && d > 0.0 => d,
            _ => {
                let delta = Vec3::from_array(camera.target) - Vec3::from_array(camera.position);
                let dist = delta.length();
                if dist.is_finite() { dist } else { min_dist }
            }
        };
        canonicalize_zero_f32(raw.max(min_dist))
    }
}

/// Unified HDR post-processing configuration (Tonemapping, Bloom, and Tilt-Shift DoF).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PostProcessConfig {
    /// Active HDR-to-display filmic tone-mapping operator.
    pub tonemap: TonemapOperator,
    /// Energy-conserving Jimenez Bloom mip-chain settings.
    pub bloom: BloomConfig,
    /// Resolution-normalized physical Tilt-Shift Bokeh DoF settings.
    pub dof: TiltShiftDofConfig,
}

impl PostProcessConfig {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0` across all sub-configs.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.bloom = self.bloom.canonicalized();
        self.dof = self.dof.canonicalized();
        self
    }

    /// Validates all [`PostProcessConfig`] sub-configurations.
    pub fn validate(&self) -> RenderResult<()> {
        self.bloom.validate()?;
        self.dof.validate()?;
        Ok(())
    }
}

/// Computes `2..=4` tightened SDSM cascade far split depths over `[min_z, max_z]`.
///
/// Uses PSSM logarithmic/linear blending (`pssm_lambda`) for perspective cameras and linear splits
/// for orthographic cameras. Unused cascade slots are filled with `f32::MAX` and `-0.0` is
/// canonicalized to `+0.0`.
pub fn compute_sdsm_splits(
    min_z: f32,
    max_z: f32,
    cascade_count: u32,
    is_ortho: bool,
    pssm_lambda: f32,
) -> [f32; 4] {
    let count = cascade_count.clamp(MIN_SHADOW_CASCADES, MAX_SHADOW_CASCADES);
    let lambda = if pssm_lambda.is_finite() {
        pssm_lambda.clamp(0.0, 1.0)
    } else {
        0.65
    };

    let (near, far) = if is_ortho {
        let n = if min_z.is_finite() { min_z } else { 0.0 };
        let f = if max_z.is_finite() {
            max_z.max(n + 1e-3)
        } else {
            n + 1.0
        };
        (n, f)
    } else {
        let n = if min_z.is_finite() {
            min_z.max(1e-4)
        } else {
            1e-4
        };
        let f = if max_z.is_finite() {
            max_z.max(n + 1e-3)
        } else {
            n + 1.0
        };
        (n, f)
    };

    let mut splits = [f32::MAX; MAX_SHADOW_CASCADES as usize];
    for i in 0..count {
        let p = ((i + 1) as f32) / (count as f32);
        let split_far = if is_ortho {
            near + (far - near) * p
        } else {
            let log_split = near * (far / near).powf(p);
            let uni_split = near + (far - near) * p;
            lambda * log_split + (1.0 - lambda) * uni_split
        };
        splits[i as usize] = canonicalize_zero_f32(split_far);
    }
    splits
}

/// Computes the analytical shadow normal-offset bias `(normal_offset_ws, depth_epsilon)` from a
/// cascade's world-space texel size, inverse light-space Z range, and `cos(theta) = dot(N, L)`.
///
/// Mirrors the exact analytical bias math evaluated in `forward_plus.wgsl` and `sprite_card.wgsl`.
#[inline]
pub fn compute_analytical_normal_offset_bias(
    cascade_texel_size_ws: f32,
    inv_z_range: f32,
    cos_theta: f32,
) -> (f32, f32) {
    let texel = if cascade_texel_size_ws.is_finite() {
        cascade_texel_size_ws.max(0.0)
    } else {
        0.0
    };
    let inv_z = if inv_z_range.is_finite() {
        inv_z_range.max(0.0)
    } else {
        0.0
    };
    let c = if cos_theta.is_finite() {
        cos_theta.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let sin_theta = (1.0 - c * c).max(0.0).sqrt();
    let normal_offset_ws = texel
        * (AUTO_SHADOW_NORMAL_BIAS_BASE_TEXELS + AUTO_SHADOW_NORMAL_BIAS_SLOPE_TEXELS * sin_theta);
    let depth_epsilon =
        (0.5 * texel * inv_z).clamp(AUTO_SHADOW_DEPTH_EPSILON_MIN, AUTO_SHADOW_DEPTH_EPSILON_MAX);
    (
        canonicalize_zero_f32(normal_offset_ws),
        canonicalize_zero_f32(depth_epsilon),
    )
}

/// Scales an authored 1080p bokeh blur radius proportionally to `viewport_height / 1080.0`,
/// hard-clamping the result to `[0.0, MAX_BOKEH_RADIUS_PX]` (`<= 16.0` px).
#[inline]
pub fn effective_dof_max_radius_px(authored_max_blur_radius_px: f32, viewport_height: u32) -> f32 {
    let authored = if authored_max_blur_radius_px.is_finite() {
        authored_max_blur_radius_px.max(0.0)
    } else {
        0.0
    };
    let scale = (viewport_height.max(1) as f32) / DOF_REFERENCE_VIEWPORT_HEIGHT;
    canonicalize_zero_f32((authored * scale).clamp(0.0, MAX_BOKEH_RADIUS_PX))
}

/// Computes the signed, resolution-normalized Tilt-Shift Circle of Confusion (in physical pixels)
/// for a pixel at view-space `linear_depth` and normalized vertical screen coordinate `uv_y`.
///
/// - Positive CoC denotes far background defocus (including top-of-screen `uv_y < focus_center_y`).
/// - Negative CoC denotes near foreground defocus (including bottom-of-screen `uv_y > focus_center_y`).
/// - Strictly clamped to `[-max_r, +max_r]` where `max_r <= MAX_BOKEH_RADIUS_PX` (`16.0` px).
pub fn compute_tilt_shift_coc_px(
    linear_depth: f32,
    uv_y: f32,
    near: f32,
    focus_distance: f32,
    viewport_height: u32,
    config: &TiltShiftDofConfig,
) -> f32 {
    let max_r = effective_dof_max_radius_px(config.max_blur_radius_px, viewport_height);
    if max_r <= 0.0 {
        return 0.0;
    }

    let center_y = if config.focus_center_y.is_finite() {
        config.focus_center_y.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let safe_uv_y = if uv_y.is_finite() {
        uv_y.clamp(0.0, 1.0)
    } else {
        center_y
    };
    let dy = (safe_uv_y - center_y).abs();
    let band = if config.focus_band_half_height.is_finite() {
        config.focus_band_half_height.clamp(0.0, 0.5)
    } else {
        0.20
    };
    let tilt_norm = if dy <= band {
        0.0
    } else {
        ((dy - band) / (0.5 - band).max(1e-4)).clamp(0.0, 1.0)
    };
    let tilt_smooth = tilt_norm * tilt_norm * (3.0 - 2.0 * tilt_norm);
    let tilt_sign = if safe_uv_y < center_y {
        1.0
    } else if safe_uv_y > center_y {
        -1.0
    } else {
        0.0
    };
    let tilt_strength = if config.tilt_strength.is_finite() {
        config.tilt_strength.clamp(0.0, 2.0)
    } else {
        0.0
    };
    let coc_tilt = tilt_sign * tilt_smooth * tilt_strength * max_r;

    let safe_near = if near.is_finite() {
        near.max(1e-4)
    } else {
        1e-4
    };
    let safe_z = if linear_depth.is_finite() {
        linear_depth.max(safe_near)
    } else {
        safe_near
    };
    let safe_focus = if focus_distance.is_finite() {
        focus_distance.max(safe_near)
    } else {
        safe_near
    };

    let raw_rel_defocus = (safe_z - safe_focus) / safe_z;
    let deadzone = FOCUS_BAND_DEPTH_DEADZONE * (1.0 - tilt_smooth);
    let abs_defocus = raw_rel_defocus.abs();
    let rel_defocus = if abs_defocus <= deadzone {
        0.0
    } else {
        raw_rel_defocus.signum() * ((abs_defocus - deadzone) / (1.0 - deadzone))
    };

    let aperture = if config.aperture_f_stop.is_finite() {
        config.aperture_f_stop.clamp(0.7, 32.0)
    } else {
        2.8
    };
    let focal_mm = if config.focal_length_mm.is_finite() {
        config.focal_length_mm.clamp(10.0, 300.0)
    } else {
        50.0
    };
    let lens_scale = (focal_mm / 50.0) / (aperture / 2.8);
    let coc_depth = rel_defocus * lens_scale * max_r;

    let coc_raw = coc_depth + coc_tilt;
    canonicalize_zero_f32(coc_raw.clamp(-max_r, max_r))
}

/// Computes the valid Bloom mip count for a display extent `display_size = [width, height]`.
///
/// Half-resolution mip 0 is `[max(w / 2, 1), max(h / 2, 1)]`. Clamps `requested_mips` to
/// `[MIN_BLOOM_MIPS, MAX_BLOOM_MIPS]` and to `max_mip_levels(half_w, half_h, 1)`.
#[inline]
pub fn bloom_mip_count_for_extent(display_size: [u32; 2], requested_mips: u32) -> u32 {
    let half_w = (display_size[0] / 2).max(1);
    let half_h = (display_size[1] / 2).max(1);
    let max_mips = max_mip_levels(half_w, half_h, 1);
    requested_mips
        .clamp(MIN_BLOOM_MIPS, MAX_BLOOM_MIPS)
        .min(max_mips)
        .max(1)
}

/// Evaluates the Troy Sobotka AgX tone-mapping curve (default inset matrix, log2 range
/// `[-12.47393, 4.026069]`, 6th-order polynomial contrast approximation, outset matrix, and
/// inverse-2.2 EOTF back to linear display-referred `[0.0, 1.0]`).
///
/// Mirrors `post_tonemap.slang` verbatim.
pub fn tonemap_agx(linear_rgb: [f32; 3]) -> [f32; 3] {
    const AGX_MIN_EV: f32 = -12.47393;
    const AGX_MAX_EV: f32 = 4.026069;

    let r = if linear_rgb[0].is_finite() {
        linear_rgb[0].max(0.0)
    } else {
        0.0
    };
    let g = if linear_rgb[1].is_finite() {
        linear_rgb[1].max(0.0)
    } else {
        0.0
    };
    let b = if linear_rgb[2].is_finite() {
        linear_rgb[2].max(0.0)
    } else {
        0.0
    };

    if r == 0.0 && g == 0.0 && b == 0.0 {
        return [0.0, 0.0, 0.0];
    }

    // Standard AgX default inset matrix (row-major).
    let in_r = 0.842_479_05 * r + 0.078_433_6 * g + 0.079_223_745 * b;
    let in_g = 0.042_328_242 * r + 0.878_468_63 * g + 0.079_166_13 * b;
    let in_b = 0.042_375_654 * r + 0.078_433_6 * g + 0.879_143 * b;

    let encode_and_curve = |v: f32| -> f32 {
        let log_v = v.max(1e-10).log2().clamp(AGX_MIN_EV, AGX_MAX_EV);
        let x = (log_v - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV);
        let x2 = x * x;
        let x4 = x2 * x2;
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
            - 0.00232
    };

    let c_r = encode_and_curve(in_r);
    let c_g = encode_and_curve(in_g);
    let c_b = encode_and_curve(in_b);

    // Standard AgX default outset matrix (row-major).
    let out_r = (1.196_879 * c_r - 0.098_020_88 * c_g - 0.099_029_74 * c_b).clamp(0.0, 1.0);
    let out_g = (-0.052_896_85 * c_r + 1.151_903_2 * c_g - 0.098_961_174 * c_b).clamp(0.0, 1.0);
    let out_b = (-0.052_971_635 * c_r - 0.098_043_45 * c_g + 1.151_073_7 * c_b).clamp(0.0, 1.0);

    // Convert AgX display-encoded curve output back to linear [0.0, 1.0] for downstream sRGB encode.
    [
        canonicalize_zero_f32(out_r.powf(2.2).clamp(0.0, 1.0)),
        canonicalize_zero_f32(out_g.powf(2.2).clamp(0.0, 1.0)),
        canonicalize_zero_f32(out_b.powf(2.2).clamp(0.0, 1.0)),
    ]
}

/// Evaluates the Narkowicz ACES Filmic tone-mapping curve matching `tonemap.wgsl` and
/// `post_tonemap.slang`.
pub fn tonemap_aces_filmic(linear_rgb: [f32; 3]) -> [f32; 3] {
    const A: f32 = 2.51;
    const B: f32 = 0.03;
    const C: f32 = 2.43;
    const D: f32 = 0.59;
    const E: f32 = 0.14;

    let eval = |v: f32| -> f32 {
        let x = if v.is_finite() { v.max(0.0) } else { 0.0 };
        let num = x * (A * x + B);
        let den = x * (C * x + D) + E;
        let mapped = if num.is_finite() && den.is_finite() && den > 0.0 {
            (num / den).clamp(0.0, 1.0)
        } else if x > 0.0 {
            1.0
        } else {
            0.0
        };
        canonicalize_zero_f32(mapped)
    };

    [
        eval(linear_rgb[0]),
        eval(linear_rgb[1]),
        eval(linear_rgb[2]),
    ]
}

/// Evaluates the Khronos PBR Neutral tone-mapping curve matching `post_tonemap.slang`.
pub fn tonemap_neutral(linear_rgb: [f32; 3]) -> [f32; 3] {
    const START_COMPRESSION: f32 = 0.8 - 0.04;
    const DESATURATION: f32 = 0.15;

    let mut color = [
        if linear_rgb[0].is_finite() {
            linear_rgb[0].max(0.0)
        } else {
            0.0
        },
        if linear_rgb[1].is_finite() {
            linear_rgb[1].max(0.0)
        } else {
            0.0
        },
        if linear_rgb[2].is_finite() {
            linear_rgb[2].max(0.0)
        } else {
            0.0
        },
    ];

    let x = color[0].min(color[1]).min(color[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    color[0] -= offset;
    color[1] -= offset;
    color[2] -= offset;

    let peak = color[0].max(color[1]).max(color[2]);
    if peak < START_COMPRESSION {
        return [
            canonicalize_zero_f32(color[0].clamp(0.0, 1.0)),
            canonicalize_zero_f32(color[1].clamp(0.0, 1.0)),
            canonicalize_zero_f32(color[2].clamp(0.0, 1.0)),
        ];
    }

    let d = 1.0 - START_COMPRESSION;
    let new_peak = 1.0 - d * d / (peak + d - START_COMPRESSION);
    let scale = new_peak / peak;
    color[0] *= scale;
    color[1] *= scale;
    color[2] *= scale;

    let g = 1.0 - 1.0 / (DESATURATION * (peak - new_peak) + 1.0);
    [
        canonicalize_zero_f32((color[0] * (1.0 - g) + new_peak * g).clamp(0.0, 1.0)),
        canonicalize_zero_f32((color[1] * (1.0 - g) + new_peak * g).clamp(0.0, 1.0)),
        canonicalize_zero_f32((color[2] * (1.0 - g) + new_peak * g).clamp(0.0, 1.0)),
    ]
}

/// Applies the selected [`TonemapOperator`] to linear HDR `linear_rgb`.
#[inline]
pub fn apply_tonemap_operator(linear_rgb: [f32; 3], op: TonemapOperator) -> [f32; 3] {
    match op {
        TonemapOperator::AgX => tonemap_agx(linear_rgb),
        TonemapOperator::AcesFilmic => tonemap_aces_filmic(linear_rgb),
        TonemapOperator::Neutral => tonemap_neutral(linear_rgb),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderErrorCode;

    #[test]
    fn config_defaults_are_valid_and_canonicalization_clears_negative_zero() {
        let sdsm = SdsmConfig {
            pssm_lambda: -0.0,
            depth_pad_ratio: -0.0,
            ..SdsmConfig::default()
        }
        .canonicalized();
        sdsm.validate().expect("default canonicalized SdsmConfig");
        assert!(sdsm.pssm_lambda.is_sign_positive());
        assert!(sdsm.depth_pad_ratio.is_sign_positive());

        let post = PostProcessConfig {
            tonemap: TonemapOperator::AgX,
            bloom: BloomConfig {
                threshold: -0.0,
                soft_knee: -0.0,
                intensity: -0.0,
                ..BloomConfig::default()
            },
            dof: TiltShiftDofConfig {
                focus_distance: Some(10.0),
                focus_center_y: -0.0,
                focus_band_half_height: -0.0,
                tilt_strength: -0.0,
                max_blur_radius_px: -0.0,
                ..TiltShiftDofConfig::default()
            },
        }
        .canonicalized();
        post.validate()
            .expect("canonicalized PostProcessConfig must validate");
        assert!(post.bloom.threshold.is_sign_positive());
        assert!(post.bloom.soft_knee.is_sign_positive());
        assert!(post.bloom.intensity.is_sign_positive());
        assert!(post.dof.focus_center_y.is_sign_positive());
        assert!(post.dof.focus_band_half_height.is_sign_positive());
        assert!(post.dof.tilt_strength.is_sign_positive());
        assert!(post.dof.max_blur_radius_px.is_sign_positive());
    }

    #[test]
    fn config_validation_rejects_nan_negative_and_out_of_range() {
        let bad_sdsm_cases = [
            SdsmConfig {
                pssm_lambda: f32::NAN,
                ..SdsmConfig::default()
            },
            SdsmConfig {
                pssm_lambda: -0.1,
                ..SdsmConfig::default()
            },
            SdsmConfig {
                pssm_lambda: 1.1,
                ..SdsmConfig::default()
            },
            SdsmConfig {
                depth_pad_ratio: 0.3,
                ..SdsmConfig::default()
            },
            SdsmConfig {
                min_depth_span: 0.0,
                ..SdsmConfig::default()
            },
            SdsmConfig {
                min_depth_span: -1.0,
                ..SdsmConfig::default()
            },
        ];
        for cfg in bad_sdsm_cases {
            let err = cfg.validate().expect_err("invalid SdsmConfig must fail");
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc
            );
        }

        let bad_bloom_cases = [
            BloomConfig {
                threshold: -0.01,
                ..BloomConfig::default()
            },
            BloomConfig {
                soft_knee: 1.5,
                ..BloomConfig::default()
            },
            BloomConfig {
                intensity: 2.5,
                ..BloomConfig::default()
            },
            BloomConfig {
                mip_count: 0,
                ..BloomConfig::default()
            },
            BloomConfig {
                mip_count: MAX_BLOOM_MIPS + 1,
                ..BloomConfig::default()
            },
            BloomConfig {
                filter_radius: 0.1,
                ..BloomConfig::default()
            },
            BloomConfig {
                filter_radius: f32::INFINITY,
                ..BloomConfig::default()
            },
        ];
        for cfg in bad_bloom_cases {
            let err = cfg.validate().expect_err("invalid BloomConfig must fail");
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc
            );
        }

        let bad_dof_cases = [
            TiltShiftDofConfig {
                focus_distance: Some(0.0),
                ..TiltShiftDofConfig::default()
            },
            TiltShiftDofConfig {
                focus_distance: Some(f32::NAN),
                ..TiltShiftDofConfig::default()
            },
            TiltShiftDofConfig {
                focus_center_y: -0.1,
                ..TiltShiftDofConfig::default()
            },
            TiltShiftDofConfig {
                focus_band_half_height: 0.6,
                ..TiltShiftDofConfig::default()
            },
            TiltShiftDofConfig {
                aperture_f_stop: 0.5,
                ..TiltShiftDofConfig::default()
            },
            TiltShiftDofConfig {
                focal_length_mm: 5.0,
                ..TiltShiftDofConfig::default()
            },
            TiltShiftDofConfig {
                tilt_strength: 2.5,
                ..TiltShiftDofConfig::default()
            },
            TiltShiftDofConfig {
                max_blur_radius_px: MAX_BOKEH_RADIUS_PX + 0.5,
                ..TiltShiftDofConfig::default()
            },
        ];
        for cfg in bad_dof_cases {
            let err = cfg
                .validate()
                .expect_err("invalid TiltShiftDofConfig must fail");
            assert_eq!(
                err.error_code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc
            );
        }
    }

    #[test]
    fn active_gating_respects_world_profile_and_debug_view() {
        let bloom = BloomConfig::default();
        assert!(bloom.is_active(WorldProfile::Hd2D, DebugView::Final));
        assert!(bloom.is_active(WorldProfile::Full3D, DebugView::Final));
        assert!(!bloom.is_active(WorldProfile::Pure2D, DebugView::Final));
        assert!(!bloom.is_active(WorldProfile::Hd2D, DebugView::Albedo));
        assert!(!bloom.is_active(WorldProfile::Full3D, DebugView::Depth));

        let dof_auto = TiltShiftDofConfig::default();
        assert!(dof_auto.is_active(WorldProfile::Hd2D, DebugView::Final));
        assert!(!dof_auto.is_active(WorldProfile::Full3D, DebugView::Final));
        assert!(!dof_auto.is_active(WorldProfile::Pure2D, DebugView::Final));
        assert!(!dof_auto.is_active(WorldProfile::Hd2D, DebugView::Normals));

        let dof_enabled = TiltShiftDofConfig {
            mode: TiltShiftDofMode::Enabled,
            ..TiltShiftDofConfig::default()
        };
        assert!(dof_enabled.is_active(WorldProfile::Full3D, DebugView::Final));
        assert!(!dof_enabled.is_active(WorldProfile::Pure2D, DebugView::Final));

        let dof_disabled = TiltShiftDofConfig {
            mode: TiltShiftDofMode::Disabled,
            ..TiltShiftDofConfig::default()
        };
        assert!(!dof_disabled.is_active(WorldProfile::Hd2D, DebugView::Final));
    }

    #[test]
    fn effective_focus_distance_resolves_from_camera_and_override() {
        let cam = RenderCamera {
            position: [0.0, 3.0, 4.0],
            target: [0.0, 0.0, 0.0],
            near: 0.2,
            ..RenderCamera::default()
        };
        let auto_cfg = TiltShiftDofConfig::default();
        assert!((auto_cfg.effective_focus_distance(&cam) - 5.0).abs() < 1e-5);

        let override_cfg = TiltShiftDofConfig {
            focus_distance: Some(12.5),
            ..TiltShiftDofConfig::default()
        };
        assert!((override_cfg.effective_focus_distance(&cam) - 12.5).abs() < 1e-5);

        let clamped_cfg = TiltShiftDofConfig {
            focus_distance: Some(0.05),
            ..TiltShiftDofConfig::default()
        };
        assert!((clamped_cfg.effective_focus_distance(&cam) - 0.2).abs() < 1e-5);
    }

    #[test]
    fn tilt_shift_coc_is_resolution_normalized_clamped_and_monotonic() {
        let cfg = TiltShiftDofConfig::default();
        let focus = 10.0;
        let near = 0.1;

        // Exact 0.0 inside center focal band at focus distance across all resolutions.
        for &h in &[128_u32, 360, 1080, 2160] {
            let center_coc = compute_tilt_shift_coc_px(focus, 0.5, near, focus, h, &cfg);
            assert_eq!(center_coc, 0.0, "expected 0.0 CoC at center for {h}p");
            assert!(center_coc.is_sign_positive());
        }

        // Exact proportional scaling across 128p, 360p, 1080p, and 2560x1080 (same height = 1080).
        let coc_128 = compute_tilt_shift_coc_px(focus, 0.05, near, focus, 128, &cfg);
        let coc_360 = compute_tilt_shift_coc_px(focus, 0.05, near, focus, 360, &cfg);
        let coc_1080 = compute_tilt_shift_coc_px(focus, 0.05, near, focus, 1080, &cfg);
        let coc_ultrawide = compute_tilt_shift_coc_px(focus, 0.05, near, focus, 1080, &cfg);
        let coc_4k = compute_tilt_shift_coc_px(focus, 0.05, near, focus, 2160, &cfg);

        assert!((coc_128 / coc_1080 - (128.0 / 1080.0)).abs() < 1e-5);
        assert!((coc_360 / coc_1080 - (360.0 / 1080.0)).abs() < 1e-5);
        assert_eq!(coc_ultrawide, coc_1080);

        // 4K (3840x2160) must be clamped strictly to <= MAX_BOKEH_RADIUS_PX (16.0 px).
        let max_4k = effective_dof_max_radius_px(cfg.max_blur_radius_px, 2160);
        assert_eq!(max_4k, MAX_BOKEH_RADIUS_PX);
        assert!(coc_4k <= MAX_BOKEH_RADIUS_PX);
        assert!(coc_4k > coc_1080);

        // Positive at top (uv_y = 0.05), negative at bottom (uv_y = 0.95).
        let top_coc = compute_tilt_shift_coc_px(focus, 0.05, near, focus, 1080, &cfg);
        let bot_coc = compute_tilt_shift_coc_px(focus, 0.95, near, focus, 1080, &cfg);
        assert!(top_coc > 0.0);
        assert!(bot_coc < 0.0);
        assert!((top_coc + bot_coc).abs() < 1e-5);

        // Strictly monotonic increase from band edge (0.30 -> 0.00) and (0.70 -> 1.00).
        let mut prev_top = 0.0_f32;
        for step in 1..=6 {
            let uv_y = 0.30 - (step as f32) * 0.05;
            let c = compute_tilt_shift_coc_px(focus, uv_y, near, focus, 1080, &cfg);
            assert!(c > prev_top, "expected monotonic top CoC at uv_y={uv_y}");
            prev_top = c;
        }
        let mut prev_bot = 0.0_f32;
        for step in 1..=6 {
            let uv_y = 0.70 + (step as f32) * 0.05;
            let c = compute_tilt_shift_coc_px(focus, uv_y, near, focus, 1080, &cfg);
            assert!(c < prev_bot, "expected monotonic bottom CoC at uv_y={uv_y}");
            prev_bot = c;
        }
    }

    #[test]
    fn tilt_shift_coc_is_continuous_across_focal_band_edge_for_off_focus_depth() {
        let cfg = TiltShiftDofConfig::default();
        let focus = 10.0;
        let linear_depth = 10.42;
        let near = 0.1;

        let top_in = compute_tilt_shift_coc_px(linear_depth, 0.3000, near, focus, 1080, &cfg);
        let top_out = compute_tilt_shift_coc_px(linear_depth, 0.2999, near, focus, 1080, &cfg);
        assert!(
            (top_out - top_in).abs() < 0.01,
            "expected continuous top band edge for off-focus depth: in={top_in}, out={top_out}"
        );

        let bot_in = compute_tilt_shift_coc_px(linear_depth, 0.7000, near, focus, 1080, &cfg);
        let bot_out = compute_tilt_shift_coc_px(linear_depth, 0.7001, near, focus, 1080, &cfg);
        assert!(
            (bot_out - bot_in).abs() < 0.01,
            "expected continuous bottom band edge for off-focus depth: in={bot_in}, out={bot_out}"
        );
    }

    #[test]
    fn tilt_shift_coc_handles_depth_zero_and_band_extrema() {
        let focus = 10.0;
        let near = 0.1;

        // linear_depth == 0.0 clamps safely to near and produces finite CoC.
        let default_cfg = TiltShiftDofConfig::default();
        let coc_zero = compute_tilt_shift_coc_px(0.0, 0.5, near, focus, 1080, &default_cfg);
        let coc_near = compute_tilt_shift_coc_px(near, 0.5, near, focus, 1080, &default_cfg);
        assert!(coc_zero.is_finite());
        assert_eq!(coc_zero, coc_near);

        // focus_band_half_height == 0.0 ramps smoothly from center.
        let zero_band_cfg = TiltShiftDofConfig {
            focus_band_half_height: 0.0,
            ..TiltShiftDofConfig::default()
        };
        let center_coc = compute_tilt_shift_coc_px(focus, 0.5, near, focus, 1080, &zero_band_cfg);
        assert_eq!(center_coc, 0.0);
        let mut prev_top = 0.0_f32;
        for step in 1..=5 {
            let uv_y = 0.5 - (step as f32) * 0.1;
            let c = compute_tilt_shift_coc_px(focus, uv_y, near, focus, 1080, &zero_band_cfg);
            assert!(c.is_finite());
            assert!(c > prev_top, "expected smooth top ramp at uv_y={uv_y}");
            prev_top = c;
        }

        // focus_band_half_height == 0.5 produces zero tilt across entire height without div-by-zero.
        let full_band_cfg = TiltShiftDofConfig {
            focus_band_half_height: 0.5,
            ..TiltShiftDofConfig::default()
        };
        for &uv_y in &[0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let c = compute_tilt_shift_coc_px(focus, uv_y, near, focus, 1080, &full_band_cfg);
            assert!(c.is_finite());
            assert_eq!(c, 0.0, "expected zero tilt CoC at uv_y={uv_y}");
        }
    }

    #[test]
    fn analytical_bias_is_monotonic_and_sdsm_stride_is_256() {
        assert_eq!(SDSM_CASCADE_PASS_STRIDE_BYTES, 256);
        for c in 0..MAX_SHADOW_CASCADES {
            assert_eq!(c * SDSM_CASCADE_PASS_STRIDE_BYTES, 256 * c);
        }

        // Monotonic w.r.t. cascade_texel_size_ws.
        let (b_small, eps_small) = compute_analytical_normal_offset_bias(0.01, 0.02, 0.7);
        let (b_large, eps_large) = compute_analytical_normal_offset_bias(0.08, 0.02, 0.7);
        assert!(b_large > b_small);
        assert!(eps_large >= eps_small);

        // Monotonic w.r.t. sin_theta (decreasing cos_theta -> larger normal offset).
        let (b_perp, _) = compute_analytical_normal_offset_bias(0.04, 0.02, 1.0);
        let (b_mid, _) = compute_analytical_normal_offset_bias(0.04, 0.02, 0.5);
        let (b_grazing, _) = compute_analytical_normal_offset_bias(0.04, 0.02, 0.0);
        assert!(b_perp < b_mid);
        assert!(b_mid < b_grazing);
    }

    #[test]
    fn sdsm_splits_tighten_around_visible_depth_range() {
        let full = compute_sdsm_splits(0.1, 200.0, 4, false, 0.65);
        let tight = compute_sdsm_splits(4.0, 28.0, 4, false, 0.65);

        for c in 0..4 {
            assert!(tight[c] < full[c], "cascade {c} should tighten");
        }
        assert!((tight[3] - 28.0).abs() < 1e-4);

        // Two-cascade mode leaves slots 2..4 at f32::MAX.
        let two = compute_sdsm_splits(2.0, 20.0, 2, true, 0.65);
        assert!((two[0] - 11.0).abs() < 1e-4);
        assert!((two[1] - 20.0).abs() < 1e-4);
        assert_eq!(two[2], f32::MAX);
        assert_eq!(two[3], f32::MAX);
    }

    #[test]
    fn tonemappers_are_monotonic_bounded_zero_exact_and_distinct() {
        let operators = [
            TonemapOperator::AgX,
            TonemapOperator::AcesFilmic,
            TonemapOperator::Neutral,
        ];
        assert_eq!(TonemapOperator::AgX.as_u32(), 0);
        assert_eq!(TonemapOperator::AcesFilmic.as_u32(), 1);
        assert_eq!(TonemapOperator::Neutral.as_u32(), 2);
        assert_eq!(TonemapOperator::AgX.as_str(), "agx");
        assert_eq!(TonemapOperator::AcesFilmic.as_str(), "aces_filmic");
        assert_eq!(TonemapOperator::Neutral.as_str(), "neutral");

        let samples = [0.0_f32, 0.05, 0.18, 0.5, 1.0, 2.5, 10.0, 100.0];
        for op in operators {
            assert_eq!(apply_tonemap_operator([0.0, 0.0, 0.0], op), [0.0, 0.0, 0.0]);
            let mut prev = -1.0_f32;
            for &v in &samples {
                let out = apply_tonemap_operator([v, v, v], op);
                for ch in out {
                    assert!(ch.is_finite(), "{op} produced non-finite at {v}");
                    assert!((0.0..=1.0).contains(&ch), "{op} out of [0,1] at {v}: {ch}");
                }
                assert!(
                    out[0] >= prev,
                    "{op} not monotonic at {v}: {} < {prev}",
                    out[0]
                );
                prev = out[0];
            }
        }

        // Distinct output signatures on HDR [4.0, 1.0, 0.2].
        let hdr = [4.0, 1.0, 0.2];
        let agx = tonemap_agx(hdr);
        let aces = tonemap_aces_filmic(hdr);
        let neutral = tonemap_neutral(hdr);
        assert_ne!(agx, aces);
        assert_ne!(agx, neutral);
        assert_ne!(aces, neutral);
    }

    #[test]
    fn bloom_mip_count_clamps_on_tiny_odd_and_large_extents() {
        assert_eq!(bloom_mip_count_for_extent([1, 1], 5), 1);
        assert_eq!(bloom_mip_count_for_extent([3, 3], 5), 1);
        assert_eq!(bloom_mip_count_for_extent([17, 13], 5), 4);
        assert_eq!(bloom_mip_count_for_extent([1920, 1080], 5), 5);
        assert_eq!(bloom_mip_count_for_extent([1920, 1080], 99), MAX_BLOOM_MIPS);
        assert_eq!(bloom_mip_count_for_extent([1920, 1080], 0), MIN_BLOOM_MIPS);
    }
}
