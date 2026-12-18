//! Reserved Tier-1 temporal upscaling and lighting backend extension hooks (RFC-006 §2.1 & §3.1).
//!
//! Provides deterministic Halton(2, 3) camera sub-pixel jitter (strictly disabled on
//! [`tethys_sim::WorldProfile::Pure2D`]), the [`TemporalUpscaler`] contract with its zero-cost 1.0
//! [`PassthroughUpscaler`], and the [`LightingBackend`] contract with its zero-cost 1.0
//! [`ZeroBakeRasterStub`].

use serde::{Deserialize, Serialize};
use tethys_core::math::canonicalize_zero_f32;
use tethys_sim::WorldProfile;

use crate::error::{RenderError, RenderResult};
use crate::resource::{RenderProfile, ResourceId};

/// Computes the deterministic radical-inverse Halton sequence sample in `(0.0, 1.0)` for a
/// 1-based `index` and prime `base` (`base >= 2`).
///
/// Returns `+0.0` if `index == 0` or `base < 2`, and canonicalizes `-0.0` to `+0.0`.
pub fn halton_sequence(index: u64, base: u32) -> f32 {
    if index == 0 || base < 2 {
        return 0.0;
    }
    let base_u64 = u64::from(base);
    let inv_base = 1.0_f64 / f64::from(base);
    let mut factor = inv_base;
    let mut result = 0.0_f64;
    let mut remaining = index;
    while remaining > 0 {
        let digit = remaining % base_u64;
        result += (digit as f64) * factor;
        remaining /= base_u64;
        factor *= inv_base;
    }
    canonicalize_zero_f32(result as f32)
}

/// Computes a 1-indexed 2D Halton(2, 3) sub-pixel jitter offset centered in `[-0.5, 0.5]`.
///
/// Cycles deterministically over `1..=phase_count` via `(frame_index % phase_count) + 1`,
/// canonicalizing `-0.0` to `+0.0`. Returns `[0.0, 0.0]` when `phase_count == 0`.
pub fn halton_jitter_2d(frame_index: u64, phase_count: u32) -> [f32; 2] {
    if phase_count == 0 {
        return [0.0, 0.0];
    }
    let sample_index = (frame_index % u64::from(phase_count)) + 1;
    let jx = canonicalize_zero_f32(halton_sequence(sample_index, 2) - 0.5);
    let jy = canonicalize_zero_f32(halton_sequence(sample_index, 3) - 0.5);
    [jx, jy]
}

/// Computes the camera sub-pixel jitter for `profile` at `frame_index`.
///
/// Per RFC-006 §3.1.6, [`WorldProfile::Pure2D`] enforces pixel-perfect orthographic rendering
/// with zero temporal jitter (`[0.0, 0.0]`), whereas `Side25D`, `Hd2D`, and `Full3D` use
/// [`halton_jitter_2d`].
#[inline]
pub fn camera_jitter_for_profile(
    profile: WorldProfile,
    frame_index: u64,
    phase_count: u32,
) -> [f32; 2] {
    match profile {
        WorldProfile::Pure2D => [0.0, 0.0],
        WorldProfile::Side25D | WorldProfile::Hd2D | WorldProfile::Full3D => {
            halton_jitter_2d(frame_index, phase_count)
        }
    }
}

/// Static feature and integration capabilities advertised by a [`TemporalUpscaler`] backend.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct UpscalerCapabilities {
    /// Whether `render_size` may be smaller than `display_size`.
    pub supports_spatial_upscale: bool,
    /// Whether the backend accumulates temporal history across frames using sub-pixel jitter.
    pub uses_temporal_history: bool,
    /// Whether the backend consumes `reactive_mask` to prevent flipbook and VFX ghosting.
    pub uses_reactive_mask: bool,
    /// Whether the backend requires native `wgpu-hal` handles (e.g., V1.5+ FSR / DLSS FFI).
    pub requires_native_hal: bool,
    /// Default Halton jitter phase count at native scale (`0` when unjittered).
    pub default_jitter_phase_count: u32,
}

/// Per-frame render-graph bindings and camera jitter supplied to [`TemporalUpscaler::prepare_frame`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UpscalerFrameInputs {
    /// Sub-pixel Halton camera jitter `[jx, jy]` in `[-0.5, 0.5]` pixel units.
    pub halton_jitter: [f32; 2],
    /// Internal scene render resolution `[width, height]` in pixels.
    pub render_size: [u32; 2],
    /// Target presentation output resolution `[width, height]` in pixels.
    pub display_size: [u32; 2],
    /// Input HDR/linear scene color texture resource.
    pub color_in: ResourceId,
    /// Prepass linear depth texture resource.
    pub depth_linear: ResourceId,
    /// Prepass 3D motion vector texture resource.
    pub motion_vectors_3d: ResourceId,
    /// Prepass 8-bit reactive mask texture resource (`1.0` on flipbook transitions and VFX).
    pub reactive_mask: ResourceId,
    /// Output resolved/upscaled color texture resource.
    pub color_out: ResourceId,
    /// True when temporal history must be discarded (camera cut, scene transition, or rollback jump).
    pub reset_history: bool,
}

/// Reserved Tier-1 contract for temporal anti-aliasing and spatial-temporal upscaling backends
/// (1.0 Passthrough / MIT TSR compute; V1.5+ FSR / DLSS extensions).
pub trait TemporalUpscaler: Send + Sync {
    /// Stable diagnostic identifier for this upscaler backend.
    fn name(&self) -> &'static str;

    /// Static capabilities advertised by this upscaler backend.
    fn capabilities(&self) -> UpscalerCapabilities;

    /// Returns the sub-pixel camera jitter `[jx, jy]` to apply for `profile` at `frame_index`.
    #[inline]
    fn jitter_for_frame(&self, profile: WorldProfile, frame_index: u64) -> [f32; 2] {
        camera_jitter_for_profile(
            profile,
            frame_index,
            self.capabilities().default_jitter_phase_count,
        )
    }

    /// Validates per-frame resource bindings and prepares internal upscaler frame state.
    fn prepare_frame(&mut self, inputs: &UpscalerFrameInputs) -> RenderResult<()>;
}

/// Zero-cost 1.0 no-op temporal upscaler backend used when TSR is bypassed or inactive.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct PassthroughUpscaler;

impl PassthroughUpscaler {
    /// Constructs a stateless [`PassthroughUpscaler`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl TemporalUpscaler for PassthroughUpscaler {
    #[inline]
    fn name(&self) -> &'static str {
        "passthrough"
    }

    #[inline]
    fn capabilities(&self) -> UpscalerCapabilities {
        UpscalerCapabilities {
            supports_spatial_upscale: false,
            uses_temporal_history: false,
            uses_reactive_mask: false,
            requires_native_hal: false,
            default_jitter_phase_count: 0,
        }
    }

    fn prepare_frame(&mut self, inputs: &UpscalerFrameInputs) -> RenderResult<()> {
        if inputs.render_size[0] == 0
            || inputs.render_size[1] == 0
            || inputs.display_size[0] == 0
            || inputs.display_size[1] == 0
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "upscaler render_size ({:?}) and display_size ({:?}) must be non-zero",
                inputs.render_size, inputs.display_size
            )));
        }
        if inputs.render_size != inputs.display_size {
            return Err(RenderError::invalid_resource_desc(format!(
                "passthrough upscaler requires render_size ({:?}) == display_size ({:?})",
                inputs.render_size, inputs.display_size
            )));
        }
        if !inputs.halton_jitter[0].is_finite() || !inputs.halton_jitter[1].is_finite() {
            return Err(RenderError::invalid_resource_desc(
                "upscaler halton_jitter components must be finite",
            ));
        }
        Ok(())
    }
}

/// Static feature capabilities advertised by a [`LightingBackend`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct LightingBackendCapabilities {
    /// Whether 2D Radiance Cascades global illumination is supported (`Pure2D`, `Side25D`, `Hd2D`).
    pub supports_radiance_cascades_2d: bool,
    /// Whether 3D dynamic mesh-SDF + irradiance probe GI is supported (`IndieStandard`).
    pub supports_sdf_probe_gi_3d: bool,
    /// Whether auto-calibrated Sample Distribution Shadow Maps (SDSM) are supported.
    pub supports_sdsm_shadows: bool,
    /// Whether hardware ray-query / RT acceleration structures are required (V1.5+ Tier-1).
    pub requires_ray_query: bool,
}

/// Per-frame world/render profile and render-graph resource bindings supplied to
/// [`LightingBackend::prepare_frame`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct LightingFrameInputs {
    /// Active simulation dimensionality profile.
    pub world_profile: WorldProfile,
    /// Active declarative rendering quality profile (`WebLite` or `IndieStandard`).
    pub render_profile: RenderProfile,
    /// Optional prepass depth resource consumed for clustered culling, SDSM, and GI occlusion.
    pub depth: Option<ResourceId>,
    /// Optional prepass encoded world-normal resource.
    pub normals: Option<ResourceId>,
    /// Destination HDR scene color resource written by the lighting evaluation.
    pub output_hdr: ResourceId,
}

/// Reserved Tier-1 contract separating direct/indirect lighting and shadow evaluation
/// (1.0 Zero-Bake Raster; V1.5+ Ray Query / Path Tracer extensions).
pub trait LightingBackend: Send + Sync {
    /// Stable diagnostic identifier for this lighting backend.
    fn name(&self) -> &'static str;

    /// Static capabilities advertised by this lighting backend.
    fn capabilities(&self) -> LightingBackendCapabilities;

    /// Validates per-frame lighting inputs and prepares internal lighting pass state.
    fn prepare_frame(&mut self, inputs: &LightingFrameInputs) -> RenderResult<()>;
}

/// Zero-cost 1.0 baseline Zero-Bake Raster lighting backend stub.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct ZeroBakeRasterStub;

impl ZeroBakeRasterStub {
    /// Constructs a stateless [`ZeroBakeRasterStub`].
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl LightingBackend for ZeroBakeRasterStub {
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

    #[inline]
    fn prepare_frame(&mut self, _inputs: &LightingFrameInputs) -> RenderResult<()> {
        Ok(())
    }
}

const _: fn(&mut dyn TemporalUpscaler, &mut dyn LightingBackend) = |_, _| {};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderErrorCode;

    #[test]
    fn halton_sequence_matches_exact_radical_inverse_values() {
        assert_eq!(halton_sequence(0, 2).to_bits(), 0.0_f32.to_bits());
        assert_eq!(halton_sequence(5, 1).to_bits(), 0.0_f32.to_bits());
        assert_eq!(halton_sequence(5, 0).to_bits(), 0.0_f32.to_bits());

        assert!((halton_sequence(1, 2) - 0.5).abs() < 1e-6);
        assert!((halton_sequence(2, 2) - 0.25).abs() < 1e-6);
        assert!((halton_sequence(3, 2) - 0.75).abs() < 1e-6);
        assert!((halton_sequence(4, 2) - 0.125).abs() < 1e-6);

        assert!((halton_sequence(1, 3) - (1.0 / 3.0)).abs() < 1e-6);
        assert!((halton_sequence(2, 3) - (2.0 / 3.0)).abs() < 1e-6);
        assert!((halton_sequence(3, 3) - (1.0 / 9.0)).abs() < 1e-6);
    }

    #[test]
    fn halton_jitter_2d_centers_cycles_and_canonicalizes_zero() {
        assert_eq!(halton_jitter_2d(0, 0), [0.0, 0.0]);
        assert_eq!(halton_jitter_2d(42, 0), [0.0, 0.0]);

        // Frame 0 -> 1-indexed Halton(1, 2) - 0.5 == +0.0 (never -0.0).
        let j0 = halton_jitter_2d(0, 8);
        assert_eq!(j0[0].to_bits(), 0.0_f32.to_bits());
        assert!((j0[1] - (1.0_f32 / 3.0_f32 - 0.5_f32)).abs() < 1e-6);

        for frame in 0..32 {
            let j = halton_jitter_2d(frame, 8);
            assert!((-0.5..=0.5).contains(&j[0]));
            assert!((-0.5..=0.5).contains(&j[1]));
            assert_eq!(j, halton_jitter_2d(frame + 8, 8));
        }
    }

    #[test]
    fn camera_jitter_disables_temporal_jitter_strictly_on_pure_2d() {
        for frame in 0..16 {
            let pure = camera_jitter_for_profile(WorldProfile::Pure2D, frame, 8);
            assert_eq!(pure[0].to_bits(), 0.0_f32.to_bits());
            assert_eq!(pure[1].to_bits(), 0.0_f32.to_bits());

            let expected = halton_jitter_2d(frame, 8);
            assert_eq!(
                camera_jitter_for_profile(WorldProfile::Side25D, frame, 8),
                expected
            );
            assert_eq!(
                camera_jitter_for_profile(WorldProfile::Hd2D, frame, 8),
                expected
            );
            assert_eq!(
                camera_jitter_for_profile(WorldProfile::Full3D, frame, 8),
                expected
            );
        }
    }

    #[test]
    fn passthrough_upscaler_and_zero_bake_raster_stub_contracts() {
        let mut upscaler = PassthroughUpscaler::new();
        assert_eq!(upscaler.name(), "passthrough");
        assert!(!upscaler.capabilities().uses_temporal_history);
        assert_eq!(
            upscaler.jitter_for_frame(WorldProfile::Full3D, 3),
            [0.0, 0.0]
        );

        let valid_inputs = UpscalerFrameInputs {
            halton_jitter: [0.0, 0.0],
            render_size: [1920, 1080],
            display_size: [1920, 1080],
            color_in: ResourceId(0),
            depth_linear: ResourceId(1),
            motion_vectors_3d: ResourceId(2),
            reactive_mask: ResourceId(3),
            color_out: ResourceId(4),
            reset_history: false,
        };
        upscaler
            .prepare_frame(&valid_inputs)
            .expect("valid passthrough frame");

        let zero_size = UpscalerFrameInputs {
            render_size: [0, 1080],
            ..valid_inputs
        };
        assert_eq!(
            upscaler.prepare_frame(&zero_size).unwrap_err().error_code(),
            RenderErrorCode::ErrRenderInvalidResourceDesc
        );

        let mismatched_size = UpscalerFrameInputs {
            render_size: [1280, 720],
            display_size: [1920, 1080],
            ..valid_inputs
        };
        assert_eq!(
            upscaler
                .prepare_frame(&mismatched_size)
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderInvalidResourceDesc
        );

        let nan_jitter = UpscalerFrameInputs {
            halton_jitter: [f32::NAN, 0.0],
            ..valid_inputs
        };
        assert_eq!(
            upscaler
                .prepare_frame(&nan_jitter)
                .unwrap_err()
                .error_code(),
            RenderErrorCode::ErrRenderInvalidResourceDesc
        );

        let mut lighting = ZeroBakeRasterStub::new();
        assert_eq!(lighting.name(), "zero_bake_raster");
        let caps = lighting.capabilities();
        assert!(caps.supports_radiance_cascades_2d);
        assert!(caps.supports_sdf_probe_gi_3d);
        assert!(caps.supports_sdsm_shadows);
        assert!(!caps.requires_ray_query);

        let light_inputs = LightingFrameInputs {
            world_profile: WorldProfile::Hd2D,
            render_profile: RenderProfile::IndieStandard,
            depth: Some(ResourceId(1)),
            normals: Some(ResourceId(2)),
            output_hdr: ResourceId(0),
        };
        lighting
            .prepare_frame(&light_inputs)
            .expect("zero-bake stub prepare_frame");
    }
}
