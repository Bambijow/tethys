//! WebGPU Core stencil overdraw counting, pixel-accurate GPU focus silhouette masking,
//! Slang-Core `lighting_audit.slang` luminance/overdraw/contrast compute reduction, and
//! overflow-proof CPU report aggregation.
//!
//! All passes in this module target strict WebGPU Core (`wgpu::Features::empty()`,
//! `naga::valid::Capabilities::empty()`):
//! - Uses guaranteed `Depth24PlusStencil8` shared with the diagnostic `ForwardPass` so
//!   `PASS_FOCUS_SILHOUETTE` (`CompareFunction::LessEqual`) never suffers `Depth32Float` vs.
//!   `Depth24Plus` precision drift.
//! - Uses `u32` atomic histograms (`7,240` B total) reduced on CPU in `u64`/`f64`.
//! - Never pollutes [`crate::counters::FrameCounters::draw_calls`] or
//!   [`crate::counters::FrameCounters::triangles`].

use core::future::Future;
use core::num::NonZeroU64;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tethys_assets::TextureFilter;
use tethys_core::Handle;
use tethys_core::math::{Vec3, canonicalize_zero_f32};
use tethys_ecs::EntityId;
use tethys_sim::WorldProfile;

use crate::error::{RenderError, RenderResult};
use crate::graph::PassExecutionContext;
use crate::overlay::project_world_aabb_to_screen;
use crate::pipeline::forward::compute_sprite_model_and_world_center;
use crate::pipeline::uniforms::{
    GROUP0_FRAME_LIGHTING_WGSL, GROUP1_MATERIAL_WGSL, GROUP2_MESH_INSTANCE_WGSL,
    GROUP2_SPRITE_INSTANCE_WGSL, MAX_SKIN_JOINTS, MaterialUniform, MeshInstanceUniform,
    SHARED_ABI_WGSL, SharedPipelineLayouts, SkinningPaletteUniform, SpriteCardGpuInstance,
};
use crate::presentation::{
    AlphaMode, MaterialTag, MeshTag, PresentationFrame, RenderMaterial, TextureTag,
};
use crate::resource::ResourceId;
use crate::rhi::RenderDevice;
use crate::scene::camera::CameraMatrices;
use crate::scene::gpu_assets::{
    AlignedUniformPacker, GpuResourceRegistry, GpuVertex, GrowableGpuBuffer,
};

/// Canonical render-graph pass name for the stencil overdraw counting pass.
pub const PASS_OVERDRAW_STENCIL: &str = "overdraw_stencil_pass";

/// Canonical render-graph pass name for the GPU focus-entity silhouette mask pass.
pub const PASS_FOCUS_SILHOUETTE: &str = "focus_silhouette_pass";

/// Canonical render-graph pass name for the Slang-Core lighting & overdraw audit compute pass.
pub const PASS_LIGHTING_AUDIT: &str = "lighting_audit_pass";

/// Shared WebGPU Core depth-stencil attachment format (`Depth24PlusStencil8`) used during
/// overdraw and lighting-audit frames.
pub const DIAGNOSTIC_DEPTH_STENCIL_FORMAT: wgpu::TextureFormat =
    wgpu::TextureFormat::Depth24PlusStencil8;

/// Transient single-channel texture format (`R8Unorm`) for the GPU focus silhouette mask.
pub const FOCUS_SILHOUETTE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// Compute workgroup edge length for `lighting_audit.slang` (`[8, 8, 1]`).
pub const LIGHTING_AUDIT_WORKGROUP_SIZE: u32 = 8;

/// Number of linear Rec.709 luminance fine histogram bins (`0..=1023`).
pub const LIGHTING_AUDIT_LUM_FINE_BINS: usize = 1024;

/// Number of log2 luminance histogram buckets covering `[2^-10, 1.0]`.
pub const LIGHTING_AUDIT_LOG_BINS: usize = 16;

/// Number of hardware 8-bit stencil overdraw histogram bins (`0..=255`).
pub const LIGHTING_AUDIT_STENCIL_BINS: usize = 256;

/// Number of quantized luminance bins (`0..=255`) for focus foreground/background histograms.
pub const LIGHTING_AUDIT_FOCUS_BINS: usize = 256;

/// Starting `u32` offset of `lum_fine_hist[1024]` inside the GPU audit reduction buffer.
pub const LIGHTING_AUDIT_OFFSET_LUM_FINE: usize = 0;

/// Starting `u32` offset of `log_hist[16]` inside the GPU audit reduction buffer.
pub const LIGHTING_AUDIT_OFFSET_LOG_HIST: usize = 1024;

/// `u32` offset of `burned_pixels` (`L > 0.99`) inside the GPU audit reduction buffer.
pub const LIGHTING_AUDIT_OFFSET_BURNED_PIXELS: usize = 1040;

/// `u32` offset of `crushed_pixels` (`L < 0.02`) inside the GPU audit reduction buffer.
pub const LIGHTING_AUDIT_OFFSET_CRUSHED_PIXELS: usize = 1041;

/// Starting `u32` offset of `stencil_hist[256]` inside the GPU audit reduction buffer.
pub const LIGHTING_AUDIT_OFFSET_STENCIL_HIST: usize = 1042;

/// Starting `u32` offset of `focus_fg_hist[256]` inside the GPU audit reduction buffer.
pub const LIGHTING_AUDIT_OFFSET_FOCUS_FG_HIST: usize = 1298;

/// Starting `u32` offset of `focus_bg_hist[256]` inside the GPU audit reduction buffer.
pub const LIGHTING_AUDIT_OFFSET_FOCUS_BG_HIST: usize = 1554;

/// Total `u32` elements in the compact GPU lighting audit reduction buffer (`1,810`).
pub const LIGHTING_AUDIT_TOTAL_BINS: usize = 1810;

/// Total byte size of the compact GPU lighting audit reduction buffer (`7,240` bytes).
pub const LIGHTING_AUDIT_BUFFER_BYTES: u64 =
    (LIGHTING_AUDIT_TOTAL_BINS * core::mem::size_of::<u32>()) as u64;

/// Default maximum acceptable per-pixel overdraw count before flagging `excessive_overdraw` (`4`).
pub const DEFAULT_OVERDRAW_THRESHOLD: u32 = 4;

/// Minimum log2 luminance exponent covered by bucket `0` of `log2_histogram` (`-10.0`, i.e. `2^-10`).
pub const LIGHTING_AUDIT_LOG2_MIN_EXP: f32 = -10.0;

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `lighting_audit.slang`.
pub const LIGHTING_AUDIT_WGSL: &str = include_str!("../shaders/generated/lighting_audit.wgsl");

mod serde_entity_id {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use tethys_ecs::EntityId;

    #[derive(Serialize, Deserialize)]
    struct EntityIdWire {
        index: u32,
        generation: u32,
    }

    pub(super) fn serialize<S: Serializer>(
        id: &EntityId,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        EntityIdWire {
            index: id.index,
            generation: id.generation,
        }
        .serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<EntityId, D::Error> {
        let wire = EntityIdWire::deserialize(deserializer)?;
        Ok(EntityId {
            index: wire.index,
            generation: wire.generation,
        })
    }
}

/// Frozen 48-byte uniform block (`@group(0) @binding(0)`) consumed by `lighting_audit.slang`.
///
/// `halo_min_x..halo_max_x` and `halo_min_y..halo_max_y` are half-open display-pixel bounds
/// (`[halo_min_x, halo_max_x) x [halo_min_y, halo_max_y)`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightingAuditUniform {
    /// Post-tonemap display output width in pixels.
    pub output_width: u32,
    /// Post-tonemap display output height in pixels.
    pub output_height: u32,
    /// Internal scene render / stencil attachment width in pixels.
    pub internal_width: u32,
    /// Internal scene render / stencil attachment height in pixels.
    pub internal_height: u32,
    /// Inclusive display-pixel left edge of the focus background halo rectangle.
    pub halo_min_x: u32,
    /// Inclusive display-pixel top edge of the focus background halo rectangle.
    pub halo_min_y: u32,
    /// Exclusive display-pixel right edge of the focus background halo rectangle.
    pub halo_max_x: u32,
    /// Exclusive display-pixel bottom edge of the focus background halo rectangle.
    pub halo_max_y: u32,
    /// Non-zero when a focus entity silhouette mask is active and contrast histograms should accumulate.
    pub has_focus: u32,
    /// Non-zero when `color_tex` stores sRGB-encoded values in a linear UNORM format requiring shader decode.
    pub input_is_srgb_encoded: u32,
    /// Non-zero when `stencil_tex` holds valid overdraw counts for `internal_width x internal_height`.
    pub has_stencil: u32,
    /// Non-zero to skip color/luminance/focus histograms (stencil-only overdraw counter fast path).
    pub skip_color: u32,
}

const _: () = {
    assert!(core::mem::size_of::<LightingAuditUniform>() == 48);
    assert!(core::mem::size_of::<LightingAuditUniform>() % 16 == 0);
};

/// Request configuration for [`crate::pipeline::ForwardPlusPipeline::render_offscreen_with_lighting_audit`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LightingAuditRequest {
    /// Optional ECS entity whose visible pixel silhouette is measured against its immediate halo.
    pub focus_entity: Option<EntityId>,
    /// Optional human-readable entity name echoed verbatim into [`FocusContrastMetrics`].
    pub focus_entity_name: Option<String>,
    /// Optional half-open display-pixel background halo bounds `[min_x, min_y, max_x, max_y]`.
    ///
    /// When `None` and `focus_entity` is `Some`, an expanded screen-space halo is automatically
    /// projected from the focus entity's visible meshes/sprites (falling back to the full viewport).
    pub focus_halo_rect_px: Option<[u32; 4]>,
    /// Maximum acceptable per-pixel stencil overdraw count before flagging `excessive_overdraw`
    /// (defaults to [`DEFAULT_OVERDRAW_THRESHOLD`] = `4`).
    pub overdraw_threshold: u32,
}

impl Default for LightingAuditRequest {
    #[inline]
    fn default() -> Self {
        Self {
            focus_entity: None,
            focus_entity_name: None,
            focus_halo_rect_px: None,
            overdraw_threshold: DEFAULT_OVERDRAW_THRESHOLD,
        }
    }
}

/// Deterministic hardware-stencil overdraw statistics reduced from `stencil_hist[256]` in `u64`/`f64`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OverdrawAuditMetrics {
    /// Mean stencil writes across all internal pixels (`total_stencil_writes / total_internal_pixels`).
    pub overdraw_ratio: f32,
    /// Mean stencil writes across covered pixels (`total_stencil_writes / covered_pixels`, or `0.0`).
    pub covered_overdraw_mean: f32,
    /// Number of internal pixels touched by at least one rasterized fragment (`stencil >= 1`).
    pub covered_pixels: u64,
    /// Total internal render pixels (`max(internal_width * internal_height, 1)`).
    pub total_internal_pixels: u64,
    /// Exact `u64` sum of `k * stencil_hist[k]` across `k = 0..=255`.
    pub total_stencil_writes: u64,
    /// Maximum observed stencil count (`0..=255`) across all internal pixels.
    pub max_overdraw: u32,
    /// Number of pixels that saturated the 8-bit hardware stencil clamp (`stencil == 255`).
    pub saturated_stencil_pixels: u64,
    /// Configured overdraw threshold used to count `pixels_over_threshold`.
    pub threshold: u32,
    /// Number of internal pixels strictly exceeding `threshold` (`stencil > threshold`).
    pub pixels_over_threshold: u64,
    /// Percentage (`0.0..=100.0`) of internal pixels strictly exceeding `threshold`.
    pub pixels_over_threshold_pct: f32,
}

/// Pixel-accurate focus entity silhouette vs. immediate background halo contrast metrics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FocusContrastMetrics {
    /// Target generational ECS entity identifier.
    #[serde(with = "serde_entity_id")]
    pub entity_id: EntityId,
    /// Optional human-readable entity name from [`LightingAuditRequest::focus_entity_name`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_name: Option<String>,
    /// Number of display pixels inside the visible depth-tested focus silhouette.
    pub silhouette_pixels: u64,
    /// Number of display pixels inside the halo rectangle outside the focus silhouette.
    pub background_pixels: u64,
    /// Mean Rec.709 linear luminance in `[0.0, 1.0]` over visible silhouette pixels (`None` if `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_mean_luminance: Option<f32>,
    /// Mean Rec.709 linear luminance in `[0.0, 1.0]` over background halo pixels (`None` if `0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halo_mean_luminance: Option<f32>,
    /// WCAG relative luminance contrast ratio `(max(L_f, L_b) + 0.05) / (min(L_f, L_b) + 0.05)`.
    ///
    /// `None` when either `silhouette_pixels == 0` or `background_pixels == 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast_ratio: Option<f32>,
    /// `true` when the target entity had zero visible silhouette pixels or zero halo background pixels.
    pub occluded_or_absent: bool,
}

/// Complete deterministic photometric luminance, hardware stencil overdraw, and focus-contrast
/// audit report produced by `lighting_audit.slang` + CPU `u64`/`f64` reduction.
///
/// # Log2 Luminance Histogram Bucket Edges
/// `log2_histogram[16]` partitions linear Rec.709 luminance over `[2^-10, 1.0]` (`10` stops,
/// `0.625` stops per bucket):
/// - Bucket `0`: `[0.0, 2^-9.375)` (captures all `L <= 2^-10 = 0.0009765625` plus `(2^-10, 2^-9.375)`)
/// - Bucket `i` (`1..=14`): `[2^(-10 + i * 0.625), 2^(-10 + (i + 1) * 0.625))`
/// - Bucket `15`: `[2^-0.625, 1.0]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightingAuditReport {
    /// Post-tonemap display output dimensions `[width, height]`.
    pub output_dimensions: [u32; 2],
    /// Internal render / stencil attachment dimensions `[width, height]`.
    pub internal_dimensions: [u32; 2],
    /// Mean Rec.709 linear luminance across all output pixels (`[0.0, 1.0]`).
    pub mean_luminance: f32,
    /// Median (P50) Rec.709 linear luminance across all output pixels (`[0.0, 1.0]`).
    pub median_luminance: f32,
    /// 95th-percentile (P95) Rec.709 linear luminance across all output pixels (`[0.0, 1.0]`).
    pub p95_luminance: f32,
    /// Exact count of output pixels with unquantized linear luminance `L > 0.99`.
    pub burned_pixels: u64,
    /// Percentage (`0.0..=100.0`) of output pixels with unquantized linear luminance `L > 0.99`.
    pub burned_pixels_pct: f32,
    /// Exact count of output pixels with unquantized linear luminance `L < 0.02`.
    pub crushed_pixels: u64,
    /// Percentage (`0.0..=100.0`) of output pixels with unquantized linear luminance `L < 0.02`.
    pub crushed_pixels_pct: f32,
    /// 16-bucket log2 linear luminance histogram over `[2^-10, 1.0]`.
    pub log2_histogram: [u32; LIGHTING_AUDIT_LOG_BINS],
    /// Hardware stencil overdraw statistics at internal resolution.
    pub overdraw: OverdrawAuditMetrics,
    /// Optional focus-entity silhouette vs. immediate background halo contrast metrics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus: Option<FocusContrastMetrics>,
    /// Diagnostic flag: `true` when `crushed_pixels_pct > 80.0`.
    pub underexposed: bool,
    /// Diagnostic flag: `true` when `burned_pixels_pct > 20.0`.
    pub overexposed: bool,
    /// Diagnostic flag: `true` when focus contrast is measured and `< 1.5` (`false` when occluded/absent).
    pub low_focus_contrast: bool,
    /// Diagnostic flag: `true` when `overdraw.pixels_over_threshold > 0`.
    pub excessive_overdraw: bool,
}

fn fine_histogram_quantile(hist: &[u32], total_pixels: u64, p_num: u64, p_den: u64) -> f32 {
    if total_pixels == 0 {
        return 0.0;
    }
    let target = (((u128::from(total_pixels) * u128::from(p_num)) + u128::from(p_den) - 1)
        / u128::from(p_den))
    .max(1) as u64;
    let mut cumulative = 0_u64;
    for (bin, &count) in hist.iter().enumerate() {
        cumulative = cumulative.saturating_add(u64::from(count));
        if cumulative >= target {
            return canonicalize_zero_f32((bin as f64 / 1023.0) as f32);
        }
    }
    1.0
}

/// Reduces raw 256-bin hardware stencil histogram counts into [`OverdrawAuditMetrics`] using
/// overflow-proof `u64` / `f64` arithmetic.
pub fn reduce_overdraw_metrics_from_stencil_hist(
    stencil_hist: &[u32],
    internal_dims: [u32; 2],
    threshold: u32,
) -> RenderResult<OverdrawAuditMetrics> {
    if stencil_hist.len() != LIGHTING_AUDIT_STENCIL_BINS {
        return Err(RenderError::readback_failed(format!(
            "stencil histogram length ({}) must equal {LIGHTING_AUDIT_STENCIL_BINS}",
            stencil_hist.len()
        )));
    }
    let total_internal_pixels = u64::from(internal_dims[0])
        .saturating_mul(u64::from(internal_dims[1]))
        .max(1);

    let mut total_stencil_writes = 0_u64;
    let mut covered_pixels = 0_u64;
    let mut max_overdraw = 0_u32;
    let mut pixels_over_threshold = 0_u64;

    for (k, &raw_count) in stencil_hist.iter().enumerate() {
        let count = u64::from(raw_count);
        if count == 0 {
            continue;
        }
        let k_u64 = k as u64;
        total_stencil_writes = total_stencil_writes.saturating_add(k_u64.saturating_mul(count));
        if k > 0 {
            covered_pixels = covered_pixels.saturating_add(count);
        }
        max_overdraw = k as u32;
        if (k as u32) > threshold {
            pixels_over_threshold = pixels_over_threshold.saturating_add(count);
        }
    }

    let saturated_stencil_pixels = u64::from(stencil_hist[255]);
    let overdraw_ratio =
        canonicalize_zero_f32((total_stencil_writes as f64 / total_internal_pixels as f64) as f32);
    let covered_overdraw_mean = if covered_pixels > 0 {
        canonicalize_zero_f32((total_stencil_writes as f64 / covered_pixels as f64) as f32)
    } else {
        0.0
    };
    let pixels_over_threshold_pct = canonicalize_zero_f32(
        ((pixels_over_threshold as f64 * 100.0) / total_internal_pixels as f64) as f32,
    );

    Ok(OverdrawAuditMetrics {
        overdraw_ratio,
        covered_overdraw_mean,
        covered_pixels,
        total_internal_pixels,
        total_stencil_writes,
        max_overdraw,
        saturated_stencil_pixels,
        threshold,
        pixels_over_threshold,
        pixels_over_threshold_pct,
    })
}

impl LightingAuditReport {
    /// Reduces the raw 1,810-element `u32` GPU atomic reduction buffer into a deterministic
    /// [`LightingAuditReport`] using strictly `u64` / `f64` accumulators (overflow-proof even at
    /// 16K+ resolutions).
    pub fn from_raw_bins(
        raw_bins: &[u32],
        output_dims: [u32; 2],
        internal_dims: [u32; 2],
        request: &LightingAuditRequest,
    ) -> RenderResult<Self> {
        if raw_bins.len() != LIGHTING_AUDIT_TOTAL_BINS {
            return Err(RenderError::readback_failed(format!(
                "lighting audit reduction buffer length ({}) must equal {LIGHTING_AUDIT_TOTAL_BINS}",
                raw_bins.len()
            )));
        }

        let lum_fine = &raw_bins[LIGHTING_AUDIT_OFFSET_LUM_FINE
            ..LIGHTING_AUDIT_OFFSET_LUM_FINE + LIGHTING_AUDIT_LUM_FINE_BINS];
        let mut lum_total_pixels = 0_u64;
        let mut lum_weighted_sum = 0_u64;
        for (bin, &raw_count) in lum_fine.iter().enumerate() {
            let count = u64::from(raw_count);
            lum_total_pixels = lum_total_pixels.saturating_add(count);
            lum_weighted_sum = lum_weighted_sum.saturating_add((bin as u64).saturating_mul(count));
        }

        let mean_luminance = if lum_total_pixels > 0 {
            canonicalize_zero_f32(
                (lum_weighted_sum as f64 / (lum_total_pixels as f64 * 1023.0)) as f32,
            )
        } else {
            0.0
        };
        let median_luminance = fine_histogram_quantile(lum_fine, lum_total_pixels, 1, 2);
        let p95_luminance = fine_histogram_quantile(lum_fine, lum_total_pixels, 95, 100);

        let mut log2_histogram = [0_u32; LIGHTING_AUDIT_LOG_BINS];
        log2_histogram.copy_from_slice(
            &raw_bins[LIGHTING_AUDIT_OFFSET_LOG_HIST
                ..LIGHTING_AUDIT_OFFSET_LOG_HIST + LIGHTING_AUDIT_LOG_BINS],
        );

        let total_output_pixels = u64::from(output_dims[0])
            .saturating_mul(u64::from(output_dims[1]))
            .max(1);
        let burned_pixels = u64::from(raw_bins[LIGHTING_AUDIT_OFFSET_BURNED_PIXELS]);
        let crushed_pixels = u64::from(raw_bins[LIGHTING_AUDIT_OFFSET_CRUSHED_PIXELS]);
        let burned_pixels_pct = canonicalize_zero_f32(
            ((burned_pixels as f64 * 100.0) / total_output_pixels as f64) as f32,
        );
        let crushed_pixels_pct = canonicalize_zero_f32(
            ((crushed_pixels as f64 * 100.0) / total_output_pixels as f64) as f32,
        );

        let stencil_hist = &raw_bins[LIGHTING_AUDIT_OFFSET_STENCIL_HIST
            ..LIGHTING_AUDIT_OFFSET_STENCIL_HIST + LIGHTING_AUDIT_STENCIL_BINS];
        let overdraw = reduce_overdraw_metrics_from_stencil_hist(
            stencil_hist,
            internal_dims,
            request.overdraw_threshold,
        )?;

        let focus = request.focus_entity.map(|entity_id| {
            let fg_hist = &raw_bins[LIGHTING_AUDIT_OFFSET_FOCUS_FG_HIST
                ..LIGHTING_AUDIT_OFFSET_FOCUS_FG_HIST + LIGHTING_AUDIT_FOCUS_BINS];
            let bg_hist = &raw_bins[LIGHTING_AUDIT_OFFSET_FOCUS_BG_HIST
                ..LIGHTING_AUDIT_OFFSET_FOCUS_BG_HIST + LIGHTING_AUDIT_FOCUS_BINS];

            let mut silhouette_pixels = 0_u64;
            let mut fg_weighted = 0_u64;
            for (k, &raw_count) in fg_hist.iter().enumerate() {
                let count = u64::from(raw_count);
                silhouette_pixels = silhouette_pixels.saturating_add(count);
                fg_weighted = fg_weighted.saturating_add((k as u64).saturating_mul(count));
            }

            let mut background_pixels = 0_u64;
            let mut bg_weighted = 0_u64;
            for (k, &raw_count) in bg_hist.iter().enumerate() {
                let count = u64::from(raw_count);
                background_pixels = background_pixels.saturating_add(count);
                bg_weighted = bg_weighted.saturating_add((k as u64).saturating_mul(count));
            }

            let l_focus_f64 = if silhouette_pixels > 0 {
                Some(fg_weighted as f64 / (silhouette_pixels as f64 * 255.0))
            } else {
                None
            };
            let l_halo_f64 = if background_pixels > 0 {
                Some(bg_weighted as f64 / (background_pixels as f64 * 255.0))
            } else {
                None
            };

            let (contrast_ratio, occluded_or_absent) = match (l_focus_f64, l_halo_f64) {
                (Some(lf), Some(lb)) => {
                    let ratio = (lf.max(lb) + 0.05) / (lf.min(lb) + 0.05);
                    (Some(canonicalize_zero_f32(ratio as f32)), false)
                }
                _ => (None, true),
            };

            FocusContrastMetrics {
                entity_id,
                entity_name: request.focus_entity_name.clone(),
                silhouette_pixels,
                background_pixels,
                focus_mean_luminance: l_focus_f64.map(|v| canonicalize_zero_f32(v as f32)),
                halo_mean_luminance: l_halo_f64.map(|v| canonicalize_zero_f32(v as f32)),
                contrast_ratio,
                occluded_or_absent,
            }
        });

        let underexposed = f64::from(crushed_pixels_pct) > 80.0;
        let overexposed = f64::from(burned_pixels_pct) > 20.0;
        let low_focus_contrast = focus
            .as_ref()
            .and_then(|f| f.contrast_ratio)
            .is_some_and(|r| r < 1.5);
        let excessive_overdraw = overdraw.pixels_over_threshold > 0;

        Ok(Self {
            output_dimensions: output_dims,
            internal_dimensions: internal_dims,
            mean_luminance,
            median_luminance,
            p95_luminance,
            burned_pixels,
            burned_pixels_pct,
            crushed_pixels,
            crushed_pixels_pct,
            log2_histogram,
            overdraw,
            focus,
            underexposed,
            overexposed,
            low_focus_contrast,
            excessive_overdraw,
        })
    }
}

/// Resolves the half-open display-pixel background halo rectangle `[min_x, min_y, max_x, max_y]`
/// for `request.focus_entity`.
///
/// Honors an explicit `request.focus_halo_rect_px` (clamped to `output_dims`) or automatically
/// projects the focus entity's world-space mesh/sprite bounds and pads outward by `max(25%, 16px)`.
pub fn resolve_focus_halo_rect_px(
    frame: &PresentationFrame,
    registry: &GpuResourceRegistry,
    camera_matrices: &CameraMatrices,
    render_size: [u32; 2],
    output_dims: [u32; 2],
    request: &LightingAuditRequest,
) -> [u32; 4] {
    let out_w = output_dims[0].max(1);
    let out_h = output_dims[1].max(1);
    let Some(target_id) = request.focus_entity else {
        return [0, 0, 0, 0];
    };
    if let Some([x0, y0, x1, y1]) = request.focus_halo_rect_px {
        let min_x = x0.min(out_w);
        let min_y = y0.min(out_h);
        let max_x = x1.min(out_w).max(min_x);
        let max_y = y1.min(out_h).max(min_y);
        return [min_x, min_y, max_x, max_y];
    }

    let mut min_x = out_w;
    let mut min_y = out_h;
    let mut max_x = 0_u32;
    let mut max_y = 0_u32;
    let mut any_projected = false;

    for entity in &frame.entities {
        if !entity.visible || entity.entity != target_id || !entity.mesh_handle.is_valid() {
            continue;
        }
        let Some(gpu_mesh) = registry.mesh(entity.mesh_handle) else {
            continue;
        };
        let model = entity.world_transform.to_mat4();
        let bmin = Vec3::from_array(gpu_mesh.bounds_min);
        let bmax = Vec3::from_array(gpu_mesh.bounds_max);
        let mut wmin = Vec3::splat(f32::INFINITY);
        let mut wmax = Vec3::splat(f32::NEG_INFINITY);
        for sx in [bmin.x, bmax.x] {
            for sy in [bmin.y, bmax.y] {
                for sz in [bmin.z, bmax.z] {
                    let wp = (model * Vec3::new(sx, sy, sz).extend(1.0)).truncate();
                    wmin = wmin.min(wp);
                    wmax = wmax.max(wp);
                }
            }
        }
        if let Some([bx, by, bw, bh]) = project_world_aabb_to_screen(
            wmin.to_array(),
            wmax.to_array(),
            camera_matrices.unjittered_view_proj,
            [out_w, out_h],
        ) {
            min_x = min_x.min(bx);
            min_y = min_y.min(by);
            max_x = max_x.max(bx.saturating_add(bw).min(out_w));
            max_y = max_y.max(by.saturating_add(bh).min(out_h));
            any_projected = true;
        }
    }

    for card in &frame.sprite_cards {
        if card.entity_id != Some(target_id) || card.size[0] <= 0.0 || card.size[1] <= 0.0 {
            continue;
        }
        let (model, center) = compute_sprite_model_and_world_center(
            card,
            camera_matrices,
            render_size,
            frame.profile,
        );
        let half_w = 0.5 * card.size[0] * model.x_axis.truncate().length().max(1e-6);
        let half_h = 0.5 * card.size[1] * model.y_axis.truncate().length().max(1e-6);
        let r = half_w.max(half_h);
        let wmin = (center - Vec3::splat(r)).to_array();
        let wmax = (center + Vec3::splat(r)).to_array();
        if let Some([bx, by, bw, bh]) = project_world_aabb_to_screen(
            wmin,
            wmax,
            camera_matrices.unjittered_view_proj,
            [out_w, out_h],
        ) {
            min_x = min_x.min(bx);
            min_y = min_y.min(by);
            max_x = max_x.max(bx.saturating_add(bw).min(out_w));
            max_y = max_y.max(by.saturating_add(bh).min(out_h));
            any_projected = true;
        }
    }

    if !any_projected || max_x <= min_x || max_y <= min_y {
        return [0, 0, out_w, out_h];
    }

    let pad_x = ((max_x - min_x) / 4).max(16);
    let pad_y = ((max_y - min_y) / 4).max(16);
    [
        min_x.saturating_sub(pad_x),
        min_y.saturating_sub(pad_y),
        max_x.saturating_add(pad_x).min(out_w),
        max_y.saturating_add(pad_y).min(out_h),
    ]
}

const DIAG_MESH_SHADER_BODY_WGSL: &str = r#"
struct DiagMeshVaryings {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn diag_mesh_skin_pos(v: GpuVertexInput) -> vec4<f32> {
    var model_pos = vec4<f32>(v.pos, 1.0);
    if (instance.skin_flags.x != 0u) {
        let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
        if (w_sum > 1e-6) {
            let nw = v.weights / w_sum;
            let base_offset = instance.skin_flags.y;
            let j0 = min(base_offset + v.joints.x, MAX_SKIN_JOINTS - 1u);
            let j1 = min(base_offset + v.joints.y, MAX_SKIN_JOINTS - 1u);
            let j2 = min(base_offset + v.joints.z, MAX_SKIN_JOINTS - 1u);
            let j3 = min(base_offset + v.joints.w, MAX_SKIN_JOINTS - 1u);

            let skin_mat = skinning.joints[j0] * nw.x
                + skinning.joints[j1] * nw.y
                + skinning.joints[j2] * nw.z
                + skinning.joints[j3] * nw.w;
            model_pos = skin_mat * model_pos;
        }
    }
    return model_pos;
}

@vertex
fn vs_diag_mesh(v: GpuVertexInput) -> DiagMeshVaryings {
    let model_pos = diag_mesh_skin_pos(v);
    let world_pos4 = instance.model * model_pos;
    var out: DiagMeshVaryings;
    out.clip_pos = frame.view_proj * world_pos4;
    out.uv = v.uv0;
    return out;
}

@fragment
fn fs_diag_mesh_mask_discard(in: DiagMeshVaryings) {
    let mip_lod_bias = clamp(bitcast<f32>(frame.debug_flags.y), -2.0, 0.0);
    let alpha = textureSampleBias(material_albedo_tex, material_sampler, in.uv, mip_lod_bias).a
        * material.albedo_color.a;
    if (alpha < material.pbr_params.z) {
        discard;
    }
}

@fragment
fn fs_diag_mesh_blend_discard(in: DiagMeshVaryings) {
    let mip_lod_bias = clamp(bitcast<f32>(frame.debug_flags.y), -2.0, 0.0);
    let alpha = textureSampleBias(material_albedo_tex, material_sampler, in.uv, mip_lod_bias).a
        * material.albedo_color.a;
    if (alpha <= 0.001) {
        discard;
    }
}

@fragment
fn fs_silhouette_mesh_solid(in: DiagMeshVaryings) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}

@fragment
fn fs_silhouette_mesh_mask(in: DiagMeshVaryings) -> @location(0) vec4<f32> {
    let mip_lod_bias = clamp(bitcast<f32>(frame.debug_flags.y), -2.0, 0.0);
    let alpha = textureSampleBias(material_albedo_tex, material_sampler, in.uv, mip_lod_bias).a
        * material.albedo_color.a;
    if (alpha < material.pbr_params.z) {
        discard;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}

@fragment
fn fs_silhouette_mesh_blend(in: DiagMeshVaryings) -> @location(0) vec4<f32> {
    let mip_lod_bias = clamp(bitcast<f32>(frame.debug_flags.y), -2.0, 0.0);
    let alpha = textureSampleBias(material_albedo_tex, material_sampler, in.uv, mip_lod_bias).a
        * material.albedo_color.a;
    if (alpha <= 0.001) {
        discard;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

const DIAG_SPRITE_SHADER_BODY_WGSL: &str = r#"
struct DiagSpriteVaryings {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn diag_safe_normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

fn diag_quad_corner(vertex_idx: u32) -> vec2<f32> {
    switch vertex_idx {
        case 0u: { return vec2<f32>(0.0, 0.0); }
        case 1u: { return vec2<f32>(1.0, 0.0); }
        case 2u: { return vec2<f32>(1.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, 0.0); }
        case 4u: { return vec2<f32>(1.0, 1.0); }
        default: { return vec2<f32>(0.0, 1.0); }
    }
}

fn diag_pixel_art_aa_uv(
    uv: vec2<f32>,
    tex_dims: vec2<f32>,
    uv_rect: vec4<f32>,
    render_to_display_scale: vec2<f32>,
) -> vec2<f32> {
    let texel = uv * tex_dims;
    let box_size = clamp(fwidth(texel) * render_to_display_scale, vec2<f32>(1e-5), vec2<f32>(1.0));
    let tx = texel - 0.5 * box_size;
    let tx_offset = smoothstep(vec2<f32>(1.0) - box_size, vec2<f32>(1.0), fract(tx));
    let filtered_texel = floor(tx) + 0.5 + tx_offset;
    let half_texel = vec2<f32>(0.5) / tex_dims;
    let rect_min = min(uv_rect.xy, uv_rect.zw) + half_texel;
    let rect_max = max(uv_rect.xy, uv_rect.zw) - half_texel;
    let safe_min = min(rect_min, rect_max);
    let safe_max = max(rect_min, rect_max);
    return clamp(filtered_texel / tex_dims, safe_min, safe_max);
}

fn diag_sample_sprite_alpha(raw_uv: vec2<f32>) -> f32 {
    let tex_dims = vec2<f32>(max(textureDimensions(sprite_albedo_tex, 0), vec2<u32>(1u)));
    let raw_scale_x = bitcast<f32>(frame.debug_flags.z);
    let raw_scale_y = bitcast<f32>(frame.debug_flags.w);
    let render_to_display_scale = vec2<f32>(
        select(raw_scale_x, 1.0, raw_scale_x <= 1e-4),
        select(raw_scale_y, 1.0, raw_scale_y <= 1e-4),
    );
    let aa_uv = diag_pixel_art_aa_uv(raw_uv, tex_dims, sprite.uv_rect, render_to_display_scale);
    let use_pixel_art_aa = ((sprite.flags.z & SPRITE_PIXEL_ART_AA_BIT) != 0u) && (frame.camera_up.w <= 0.5);
    let mip_lod_bias = clamp(bitcast<f32>(frame.debug_flags.y), -2.0, 0.0);

    var sample_a: f32;
    if (use_pixel_art_aa) {
        sample_a = textureSampleLevel(sprite_albedo_tex, sprite_sampler, aa_uv, 0.0).a;
    } else {
        sample_a = textureSampleBias(sprite_albedo_tex, sprite_sampler, raw_uv, mip_lod_bias).a;
    }
    return sample_a * sprite.tint.a;
}

@vertex
fn vs_diag_sprite(@builtin(vertex_index) vertex_idx: u32) -> DiagSpriteVaryings {
    let corner = diag_quad_corner(vertex_idx);
    let col0 = sprite.model[0].xyz;
    let col1 = sprite.model[1].xyz;
    let origin = sprite.model[3].xyz;
    let scale_x = max(length(col0), 1e-6);
    let scale_y = max(length(col1), 1e-6);

    let billboard_mode = sprite.flags.x;
    var right: vec3<f32>;
    var up: vec3<f32>;
    if (billboard_mode == BILLBOARD_MODE_CYLINDRICAL_Y) {
        right = diag_safe_normalize_or(
            vec3<f32>(frame.camera_right.x, 0.0, frame.camera_right.z),
            vec3<f32>(1.0, 0.0, 0.0),
        );
        up = vec3<f32>(0.0, 1.0, 0.0);
    } else if (billboard_mode == BILLBOARD_MODE_SPHERICAL) {
        right = diag_safe_normalize_or(frame.camera_right.xyz, vec3<f32>(1.0, 0.0, 0.0));
        up = diag_safe_normalize_or(frame.camera_up.xyz, vec3<f32>(0.0, 1.0, 0.0));
    } else {
        right = diag_safe_normalize_or(col0, vec3<f32>(1.0, 0.0, 0.0));
        up = diag_safe_normalize_or(col1, vec3<f32>(0.0, 1.0, 0.0));
    }

    let eff_w = sprite.size_pivot.x * scale_x;
    let eff_h = sprite.size_pivot.y * scale_y;
    let local_x = (corner.x - sprite.size_pivot.z) * eff_w;
    let local_y = (corner.y - sprite.size_pivot.w) * eff_h;
    let world_pos = origin + right * local_x + up * local_y;

    let flip_x = (sprite.flags.y & SPRITE_FLIP_X_BIT) != 0u;
    let flip_y = (sprite.flags.y & SPRITE_FLIP_Y_BIT) != 0u;
    let u_left = select(sprite.uv_rect.x, sprite.uv_rect.z, flip_x);
    let u_right = select(sprite.uv_rect.z, sprite.uv_rect.x, flip_x);
    let v_bottom = select(sprite.uv_rect.w, sprite.uv_rect.y, flip_y);
    let v_top = select(sprite.uv_rect.y, sprite.uv_rect.w, flip_y);

    var out: DiagSpriteVaryings;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.uv = vec2<f32>(mix(u_left, u_right, corner.x), mix(v_bottom, v_top, corner.y));
    return out;
}

@fragment
fn fs_diag_sprite_mask_discard(in: DiagSpriteVaryings) {
    let alpha = diag_sample_sprite_alpha(in.uv);
    if (alpha < sprite.emissive_alpha_cutoff.w) {
        discard;
    }
}

@fragment
fn fs_diag_sprite_blend_discard(in: DiagSpriteVaryings) {
    let alpha = diag_sample_sprite_alpha(in.uv);
    if (alpha <= 0.001) {
        discard;
    }
}

@fragment
fn fs_silhouette_sprite_solid(in: DiagSpriteVaryings) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}

@fragment
fn fs_silhouette_sprite_mask(in: DiagSpriteVaryings) -> @location(0) vec4<f32> {
    let alpha = diag_sample_sprite_alpha(in.uv);
    if (alpha < sprite.emissive_alpha_cutoff.w) {
        discard;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}

@fragment
fn fs_silhouette_sprite_blend(in: DiagSpriteVaryings) -> @location(0) vec4<f32> {
    let alpha = diag_sample_sprite_alpha(in.uv);
    if (alpha <= 0.001) {
        discard;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum DiagMaterialKey {
    DefaultFallback,
    Registered(Handle<MaterialTag>),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct DiagSpriteTexKey {
    albedo: Handle<TextureTag>,
    normal: Handle<TextureTag>,
    emissive: Handle<TextureTag>,
    use_nearest_sampler: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum DiagMeshVariant {
    OpaqueCullBack,
    OpaqueCullBackCw,
    OpaqueDoubleSided,
    OpaqueDoubleSidedCw,
    MaskCullBack,
    MaskCullBackCw,
    MaskDoubleSided,
    MaskDoubleSidedCw,
    BlendCullBack,
    BlendCullBackCw,
    BlendDoubleSided,
    BlendDoubleSidedCw,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum DiagSpriteVariant {
    Opaque,
    Mask,
    Blend,
}

#[derive(Copy, Clone, Debug)]
struct PreparedDiagMeshDraw {
    variant: DiagMeshVariant,
    material_bg_index: usize,
    mesh_handle: Handle<MeshTag>,
    lod_index: usize,
    first_index: u32,
    index_count: u32,
    mesh_dyn_offset: u32,
    skin_dyn_offset: u32,
}

#[derive(Copy, Clone, Debug)]
struct PreparedDiagSpriteDraw {
    variant: DiagSpriteVariant,
    sprite_bg_index: usize,
    sprite_dyn_offset: u32,
}

#[derive(Debug)]
struct DiagGeometryStaging {
    material_buffer: GrowableGpuBuffer,
    material_packer: AlignedUniformPacker,
    mesh_instance_buffer: GrowableGpuBuffer,
    mesh_instance_packer: AlignedUniformPacker,
    skinning_buffer: GrowableGpuBuffer,
    skinning_packer: AlignedUniformPacker,
    sprite_instance_buffer: GrowableGpuBuffer,
    sprite_instance_packer: AlignedUniformPacker,
}

impl DiagGeometryStaging {
    fn new(device: &wgpu::Device, align: u32, prefix: &str) -> Self {
        Self {
            material_buffer: GrowableGpuBuffer::new(
                device,
                format!("{prefix}-materials-ub"),
                core::mem::size_of::<MaterialUniform>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            material_packer: AlignedUniformPacker::new(align),
            mesh_instance_buffer: GrowableGpuBuffer::new(
                device,
                format!("{prefix}-mesh-instances-ub"),
                core::mem::size_of::<MeshInstanceUniform>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            mesh_instance_packer: AlignedUniformPacker::new(align),
            skinning_buffer: GrowableGpuBuffer::new(
                device,
                format!("{prefix}-skinning-ub"),
                core::mem::size_of::<SkinningPaletteUniform>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            skinning_packer: AlignedUniformPacker::new(align),
            sprite_instance_buffer: GrowableGpuBuffer::new(
                device,
                format!("{prefix}-sprite-instances-ub"),
                core::mem::size_of::<SpriteCardGpuInstance>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            sprite_instance_packer: AlignedUniformPacker::new(align),
        }
    }

    const fn capacity_bytes(&self) -> u64 {
        self.material_buffer
            .capacity()
            .saturating_add(self.mesh_instance_buffer.capacity())
            .saturating_add(self.skinning_buffer.capacity())
            .saturating_add(self.sprite_instance_buffer.capacity())
    }
}

#[derive(Debug)]
struct DiagMeshPipelineSet {
    opaque_back: wgpu::RenderPipeline,
    opaque_back_cw: wgpu::RenderPipeline,
    opaque_2sided: wgpu::RenderPipeline,
    opaque_2sided_cw: wgpu::RenderPipeline,
    mask_back: wgpu::RenderPipeline,
    mask_back_cw: wgpu::RenderPipeline,
    mask_2sided: wgpu::RenderPipeline,
    mask_2sided_cw: wgpu::RenderPipeline,
    blend_back: wgpu::RenderPipeline,
    blend_back_cw: wgpu::RenderPipeline,
    blend_2sided: wgpu::RenderPipeline,
    blend_2sided_cw: wgpu::RenderPipeline,
}

impl DiagMeshPipelineSet {
    fn select(&self, variant: DiagMeshVariant) -> &wgpu::RenderPipeline {
        match variant {
            DiagMeshVariant::OpaqueCullBack => &self.opaque_back,
            DiagMeshVariant::OpaqueCullBackCw => &self.opaque_back_cw,
            DiagMeshVariant::OpaqueDoubleSided => &self.opaque_2sided,
            DiagMeshVariant::OpaqueDoubleSidedCw => &self.opaque_2sided_cw,
            DiagMeshVariant::MaskCullBack => &self.mask_back,
            DiagMeshVariant::MaskCullBackCw => &self.mask_back_cw,
            DiagMeshVariant::MaskDoubleSided => &self.mask_2sided,
            DiagMeshVariant::MaskDoubleSidedCw => &self.mask_2sided_cw,
            DiagMeshVariant::BlendCullBack => &self.blend_back,
            DiagMeshVariant::BlendCullBackCw => &self.blend_back_cw,
            DiagMeshVariant::BlendDoubleSided => &self.blend_2sided,
            DiagMeshVariant::BlendDoubleSidedCw => &self.blend_2sided_cw,
        }
    }
}

#[derive(Debug)]
struct DiagSpritePipelineSet {
    opaque: wgpu::RenderPipeline,
    mask: wgpu::RenderPipeline,
    blend: wgpu::RenderPipeline,
}

impl DiagSpritePipelineSet {
    fn select(&self, variant: DiagSpriteVariant) -> &wgpu::RenderPipeline {
        match variant {
            DiagSpriteVariant::Opaque => &self.opaque,
            DiagSpriteVariant::Mask => &self.mask,
            DiagSpriteVariant::Blend => &self.blend,
        }
    }
}

#[derive(Default)]
struct BufferMapState {
    result: Option<Result<(), wgpu::BufferAsyncError>>,
    waker: Option<Waker>,
}

struct BufferMapFuture {
    state: Arc<Mutex<BufferMapState>>,
}

impl Future for BufferMapFuture {
    type Output = Result<(), wgpu::BufferAsyncError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let Ok(mut guard) = self.state.lock() else {
            return Poll::Ready(Err(wgpu::BufferAsyncError));
        };
        if let Some(res) = guard.result.take() {
            Poll::Ready(res)
        } else {
            guard.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

/// Lazily initialized diagnostic GPU pass collection executing `PASS_OVERDRAW_STENCIL`,
/// `PASS_FOCUS_SILHOUETTE`, and `PASS_LIGHTING_AUDIT` with zero normal-frame startup or VRAM cost.
#[derive(Debug)]
pub struct LightingAuditPass {
    empty_group1_bind_group: wgpu::BindGroup,

    overdraw_meshes: DiagMeshPipelineSet,
    overdraw_sprites: DiagSpritePipelineSet,
    silhouette_meshes: DiagMeshPipelineSet,
    silhouette_sprites: DiagSpritePipelineSet,

    overdraw_staging: DiagGeometryStaging,
    silhouette_staging: DiagGeometryStaging,

    audit_bgl: wgpu::BindGroupLayout,
    audit_pipeline: wgpu::ComputePipeline,
    audit_uniform_buffer: GrowableGpuBuffer,
    audit_bins_buffer: wgpu::Buffer,
    audit_staging_buffer: wgpu::Buffer,

    dummy_color_texture: wgpu::Texture,
    dummy_color_view: wgpu::TextureView,
    dummy_focus_mask_texture: wgpu::Texture,
    dummy_focus_mask_view: wgpu::TextureView,
}

#[allow(clippy::too_many_arguments)]
fn build_diag_mesh_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fs_entry: Option<&str>,
    color_target: Option<wgpu::ColorTargetState>,
    depth_stencil: wgpu::DepthStencilState,
    front_face: wgpu::FrontFace,
    cull_mode: Option<wgpu::Face>,
) -> wgpu::RenderPipeline {
    let targets = [color_target];
    let fragment = fs_entry.map(|entry| wgpu::FragmentState {
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        targets: if targets[0].is_some() {
            &targets[..]
        } else {
            &[]
        },
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_diag_mesh"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[GpuVertex::desc()],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face,
            cull_mode,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(depth_stencil),
        multisample: wgpu::MultisampleState::default(),
        fragment,
        multiview: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_diag_sprite_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    fs_entry: Option<&str>,
    color_target: Option<wgpu::ColorTargetState>,
    depth_stencil: wgpu::DepthStencilState,
) -> wgpu::RenderPipeline {
    let targets = [color_target];
    let fragment = fs_entry.map(|entry| wgpu::FragmentState {
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        targets: if targets[0].is_some() {
            &targets[..]
        } else {
            &[]
        },
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_diag_sprite"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(depth_stencil),
        multisample: wgpu::MultisampleState::default(),
        fragment,
        multiview: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_diag_mesh_set(
    device: &wgpu::Device,
    prefix: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    opaque_fs: Option<&str>,
    mask_fs: Option<&str>,
    blend_fs: Option<&str>,
    color_target: Option<wgpu::ColorTargetState>,
    depth_stencil: wgpu::DepthStencilState,
) -> DiagMeshPipelineSet {
    let make = |suffix: &str, fs: Option<&str>, ff: wgpu::FrontFace, cull: Option<wgpu::Face>| {
        build_diag_mesh_pipeline(
            device,
            &format!("{prefix}-{suffix}"),
            layout,
            module,
            fs,
            color_target.clone(),
            depth_stencil.clone(),
            ff,
            cull,
        )
    };
    DiagMeshPipelineSet {
        opaque_back: make(
            "opaque-back",
            opaque_fs,
            wgpu::FrontFace::Ccw,
            Some(wgpu::Face::Back),
        ),
        opaque_back_cw: make(
            "opaque-back-cw",
            opaque_fs,
            wgpu::FrontFace::Cw,
            Some(wgpu::Face::Back),
        ),
        opaque_2sided: make("opaque-2sided", opaque_fs, wgpu::FrontFace::Ccw, None),
        opaque_2sided_cw: make("opaque-2sided-cw", opaque_fs, wgpu::FrontFace::Cw, None),
        mask_back: make(
            "mask-back",
            mask_fs,
            wgpu::FrontFace::Ccw,
            Some(wgpu::Face::Back),
        ),
        mask_back_cw: make(
            "mask-back-cw",
            mask_fs,
            wgpu::FrontFace::Cw,
            Some(wgpu::Face::Back),
        ),
        mask_2sided: make("mask-2sided", mask_fs, wgpu::FrontFace::Ccw, None),
        mask_2sided_cw: make("mask-2sided-cw", mask_fs, wgpu::FrontFace::Cw, None),
        blend_back: make(
            "blend-back",
            blend_fs,
            wgpu::FrontFace::Ccw,
            Some(wgpu::Face::Back),
        ),
        blend_back_cw: make(
            "blend-back-cw",
            blend_fs,
            wgpu::FrontFace::Cw,
            Some(wgpu::Face::Back),
        ),
        blend_2sided: make("blend-2sided", blend_fs, wgpu::FrontFace::Ccw, None),
        blend_2sided_cw: make("blend-2sided-cw", blend_fs, wgpu::FrontFace::Cw, None),
    }
}

fn select_diag_mesh_variant(
    alpha_mode: AlphaMode,
    double_sided: bool,
    mirrored: bool,
) -> DiagMeshVariant {
    match (alpha_mode, double_sided, mirrored) {
        (AlphaMode::Opaque, false, false) => DiagMeshVariant::OpaqueCullBack,
        (AlphaMode::Opaque, false, true) => DiagMeshVariant::OpaqueCullBackCw,
        (AlphaMode::Opaque, true, false) => DiagMeshVariant::OpaqueDoubleSided,
        (AlphaMode::Opaque, true, true) => DiagMeshVariant::OpaqueDoubleSidedCw,
        (AlphaMode::Mask { .. }, false, false) => DiagMeshVariant::MaskCullBack,
        (AlphaMode::Mask { .. }, false, true) => DiagMeshVariant::MaskCullBackCw,
        (AlphaMode::Mask { .. }, true, false) => DiagMeshVariant::MaskDoubleSided,
        (AlphaMode::Mask { .. }, true, true) => DiagMeshVariant::MaskDoubleSidedCw,
        (AlphaMode::Blend, false, false) => DiagMeshVariant::BlendCullBack,
        (AlphaMode::Blend, false, true) => DiagMeshVariant::BlendCullBackCw,
        (AlphaMode::Blend, true, false) => DiagMeshVariant::BlendDoubleSided,
        (AlphaMode::Blend, true, true) => DiagMeshVariant::BlendDoubleSidedCw,
    }
}

impl LightingAuditPass {
    /// Compiles diagnostic overdraw-stencil, focus-silhouette, and `lighting_audit.slang` compute
    /// pipelines and allocates compact persistent reduction and staging buffers (`7,240` B each).
    pub fn new(device: &wgpu::Device, layouts: &SharedPipelineLayouts) -> Self {
        let mesh_wgsl = format!(
            "{SHARED_ABI_WGSL}\n{GROUP0_FRAME_LIGHTING_WGSL}\n{GROUP1_MATERIAL_WGSL}\n{GROUP2_MESH_INSTANCE_WGSL}\n{DIAG_MESH_SHADER_BODY_WGSL}"
        );
        let mesh_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-diag-mesh"),
            source: wgpu::ShaderSource::Wgsl(mesh_wgsl.into()),
        });

        let sprite_wgsl = format!(
            "{SHARED_ABI_WGSL}\n{GROUP0_FRAME_LIGHTING_WGSL}\n{GROUP2_SPRITE_INSTANCE_WGSL}\n{DIAG_SPRITE_SHADER_BODY_WGSL}"
        );
        let sprite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-diag-sprite"),
            source: wgpu::ShaderSource::Wgsl(sprite_wgsl.into()),
        });

        let empty_group1_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tethys-bgl-diag-sprite-empty-group1"),
                entries: &[],
            });
        let empty_group1_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-diag-sprite-empty-group1"),
            layout: &empty_group1_layout,
            entries: &[],
        });

        let mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-diag-mesh"),
            bind_group_layouts: &[
                &layouts.frame_lighting_layout,
                &layouts.material_layout,
                &layouts.mesh_instance_layout,
            ],
            push_constant_ranges: &[],
        });
        let sprite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-diag-sprite"),
            bind_group_layouts: &[
                &layouts.frame_lighting_layout,
                &empty_group1_layout,
                &layouts.sprite_instance_layout,
            ],
            push_constant_ranges: &[],
        });

        // Stencil overdraw: depth writes disabled, depth_compare Always, stencil Always IncrementClamp.
        let overdraw_face = wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::Always,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::IncrementClamp,
            pass_op: wgpu::StencilOperation::IncrementClamp,
        };
        let overdraw_ds = wgpu::DepthStencilState {
            format: DIAGNOSTIC_DEPTH_STENCIL_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::Always,
            stencil: wgpu::StencilState {
                front: overdraw_face,
                back: overdraw_face,
                read_mask: 0xFF,
                write_mask: 0xFF,
            },
            bias: wgpu::DepthBiasState::default(),
        };

        let overdraw_meshes = build_diag_mesh_set(
            device,
            "tethys-pipe-overdraw-mesh",
            &mesh_pl,
            &mesh_module,
            None,
            Some("fs_diag_mesh_mask_discard"),
            Some("fs_diag_mesh_blend_discard"),
            None,
            overdraw_ds.clone(),
        );
        let overdraw_sprites = DiagSpritePipelineSet {
            opaque: build_diag_sprite_pipeline(
                device,
                "tethys-pipe-overdraw-sprite-opaque",
                &sprite_pl,
                &sprite_module,
                None,
                None,
                overdraw_ds.clone(),
            ),
            mask: build_diag_sprite_pipeline(
                device,
                "tethys-pipe-overdraw-sprite-mask",
                &sprite_pl,
                &sprite_module,
                Some("fs_diag_sprite_mask_discard"),
                None,
                overdraw_ds.clone(),
            ),
            blend: build_diag_sprite_pipeline(
                device,
                "tethys-pipe-overdraw-sprite-blend",
                &sprite_pl,
                &sprite_module,
                Some("fs_diag_sprite_blend_discard"),
                None,
                overdraw_ds,
            ),
        };

        // Focus silhouette: depth_write_enabled false, depth_compare LessEqual against shared Depth24Plus,
        // stencil Keep (write_mask 0) so stencil counts remain untouched.
        let silhouette_ds = wgpu::DepthStencilState {
            format: DIAGNOSTIC_DEPTH_STENCIL_FORMAT,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState {
                front: wgpu::StencilFaceState::IGNORE,
                back: wgpu::StencilFaceState::IGNORE,
                read_mask: 0,
                write_mask: 0,
            },
            bias: wgpu::DepthBiasState::default(),
        };
        let silhouette_target = Some(wgpu::ColorTargetState {
            format: FOCUS_SILHOUETTE_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        });

        let silhouette_meshes = build_diag_mesh_set(
            device,
            "tethys-pipe-silhouette-mesh",
            &mesh_pl,
            &mesh_module,
            Some("fs_silhouette_mesh_solid"),
            Some("fs_silhouette_mesh_mask"),
            Some("fs_silhouette_mesh_blend"),
            silhouette_target.clone(),
            silhouette_ds.clone(),
        );
        let silhouette_sprites = DiagSpritePipelineSet {
            opaque: build_diag_sprite_pipeline(
                device,
                "tethys-pipe-silhouette-sprite-opaque",
                &sprite_pl,
                &sprite_module,
                Some("fs_silhouette_sprite_solid"),
                silhouette_target.clone(),
                silhouette_ds.clone(),
            ),
            mask: build_diag_sprite_pipeline(
                device,
                "tethys-pipe-silhouette-sprite-mask",
                &sprite_pl,
                &sprite_module,
                Some("fs_silhouette_sprite_mask"),
                silhouette_target.clone(),
                silhouette_ds.clone(),
            ),
            blend: build_diag_sprite_pipeline(
                device,
                "tethys-pipe-silhouette-sprite-blend",
                &sprite_pl,
                &sprite_module,
                Some("fs_silhouette_sprite_blend"),
                silhouette_target,
                silhouette_ds,
            ),
        };

        let align = layouts.min_uniform_offset_alignment;
        let overdraw_staging = DiagGeometryStaging::new(device, align, "tethys-overdraw");
        let silhouette_staging = DiagGeometryStaging::new(device, align, "tethys-silhouette");

        let comp = wgpu::ShaderStages::COMPUTE;
        let audit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-lighting-audit-group0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<LightingAuditUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: comp,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: comp,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: comp,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(LIGHTING_AUDIT_BUFFER_BYTES),
                    },
                    count: None,
                },
            ],
        });

        let audit_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-lighting-audit-slang"),
            source: wgpu::ShaderSource::Wgsl(LIGHTING_AUDIT_WGSL.into()),
        });
        let audit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-lighting-audit"),
            bind_group_layouts: &[&audit_bgl],
            push_constant_ranges: &[],
        });
        let audit_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-lighting-audit"),
            layout: Some(&audit_pl),
            module: &audit_module,
            entry_point: Some("cs_lighting_audit"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let audit_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-lighting-audit-uniform-ub",
            core::mem::size_of::<LightingAuditUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let audit_bins_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-lighting-audit-bins-storage"),
            size: LIGHTING_AUDIT_BUFFER_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let audit_staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-lighting-audit-bins-staging"),
            size: LIGHTING_AUDIT_BUFFER_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let dummy_color_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tethys-lighting-audit-dummy-color-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_color_view =
            dummy_color_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let dummy_focus_mask_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tethys-lighting-audit-dummy-focus-mask-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FOCUS_SILHOUETTE_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_focus_mask_view =
            dummy_focus_mask_texture.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            empty_group1_bind_group,
            overdraw_meshes,
            overdraw_sprites,
            silhouette_meshes,
            silhouette_sprites,
            overdraw_staging,
            silhouette_staging,
            audit_bgl,
            audit_pipeline,
            audit_uniform_buffer,
            audit_bins_buffer,
            audit_staging_buffer,
            dummy_color_texture,
            dummy_color_view,
            dummy_focus_mask_texture,
            dummy_focus_mask_view,
        }
    }

    /// Returns persistent GPU buffer capacity in bytes owned by this diagnostic pass.
    #[inline]
    pub const fn persistent_vram_bytes(&self) -> u64 {
        self.overdraw_staging
            .capacity_bytes()
            .saturating_add(self.silhouette_staging.capacity_bytes())
            .saturating_add(self.audit_uniform_buffer.capacity())
            .saturating_add(LIGHTING_AUDIT_BUFFER_BYTES.saturating_mul(2))
    }

    /// Returns the persistent 7,240-byte GPU atomic reduction storage buffer for external
    /// render-graph pinning.
    #[inline]
    pub fn audit_bins_buffer(&self) -> &wgpu::Buffer {
        &self.audit_bins_buffer
    }

    /// Explicitly destroys all persistent GPU buffers and fallback dummy textures owned by this pass.
    pub fn destroy(&self) {
        self.overdraw_staging.material_buffer.destroy();
        self.overdraw_staging.mesh_instance_buffer.destroy();
        self.overdraw_staging.skinning_buffer.destroy();
        self.overdraw_staging.sprite_instance_buffer.destroy();
        self.silhouette_staging.material_buffer.destroy();
        self.silhouette_staging.mesh_instance_buffer.destroy();
        self.silhouette_staging.skinning_buffer.destroy();
        self.silhouette_staging.sprite_instance_buffer.destroy();
        self.audit_uniform_buffer.destroy();
        self.audit_bins_buffer.destroy();
        self.audit_staging_buffer.destroy();
        self.dummy_color_texture.destroy();
        self.dummy_focus_mask_texture.destroy();
    }

    /// Executes `PASS_OVERDRAW_STENCIL` over all visible scene geometry (opaque, masked, and
    /// transparent meshes & sprites) using `diag_depth_stencil_res` (`Depth24PlusStencil8`).
    ///
    /// Preserves existing depth (`Load / Store`, `depth_write_enabled = false`, `Always`) while
    /// clearing stencil to `0` and incrementing with clamping on every rasterized non-discarded
    /// fragment. NEVER increments `ctx.counters.draw_calls` or `ctx.counters.triangles`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_overdraw_stencil_in_graph(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        frame: &PresentationFrame,
        camera_matrices: &CameraMatrices,
        viewport_phys: [u32; 2],
        registry: &GpuResourceRegistry,
        layouts: &SharedPipelineLayouts,
        frame_lighting_bind_group: &wgpu::BindGroup,
        depth_stencil_resource: ResourceId,
    ) -> RenderResult<()> {
        let ds_view = ctx.texture_view(depth_stencil_resource)?;
        let device = ctx.device();
        let queue = ctx.queue();
        record_diagnostic_geometry_pass(
            device,
            queue,
            ctx.encoder(),
            &self.empty_group1_bind_group,
            &self.overdraw_meshes,
            &self.overdraw_sprites,
            &mut self.overdraw_staging,
            frame,
            camera_matrices,
            viewport_phys,
            registry,
            layouts,
            frame_lighting_bind_group,
            ds_view,
            None,
            None,
            PASS_OVERDRAW_STENCIL,
            wgpu::LoadOp::Clear(0),
        )
    }

    /// Executes `PASS_FOCUS_SILHOUETTE` exclusively for `focus_entity`, writing `1.0` to
    /// `focus_mask_resource` (`R8Unorm`, cleared to `0.0`) where fragments pass `LessEqual`
    /// against the frame's shared `Depth24PlusStencil8` depth while leaving stencil untouched.
    ///
    /// NEVER increments `ctx.counters.draw_calls` or `ctx.counters.triangles`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_focus_silhouette_in_graph(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        frame: &PresentationFrame,
        camera_matrices: &CameraMatrices,
        viewport_phys: [u32; 2],
        registry: &GpuResourceRegistry,
        layouts: &SharedPipelineLayouts,
        frame_lighting_bind_group: &wgpu::BindGroup,
        depth_stencil_resource: ResourceId,
        focus_mask_resource: ResourceId,
        focus_entity: EntityId,
    ) -> RenderResult<()> {
        let ds_view = ctx.texture_view(depth_stencil_resource)?;
        let focus_view = ctx.texture_view(focus_mask_resource)?;
        let device = ctx.device();
        let queue = ctx.queue();
        record_diagnostic_geometry_pass(
            device,
            queue,
            ctx.encoder(),
            &self.empty_group1_bind_group,
            &self.silhouette_meshes,
            &self.silhouette_sprites,
            &mut self.silhouette_staging,
            frame,
            camera_matrices,
            viewport_phys,
            registry,
            layouts,
            frame_lighting_bind_group,
            ds_view,
            Some(focus_view),
            Some(focus_entity),
            PASS_FOCUS_SILHOUETTE,
            wgpu::LoadOp::Load,
        )
    }

    /// Executes `PASS_LIGHTING_AUDIT` (`lighting_audit.slang`), zero-clearing the 7,240-byte atomic
    /// bin buffer, dispatching over `max(output, internal)` dimensions, and copying the compact
    /// reduction buffer into the internal `MAP_READ` staging buffer within the same command encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_audit_in_graph(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        color_resource: Option<ResourceId>,
        depth_stencil_resource: ResourceId,
        focus_mask_resource: Option<ResourceId>,
        uniform: &LightingAuditUniform,
    ) -> RenderResult<()> {
        let device = ctx.device();
        let queue = ctx.queue();
        self.audit_uniform_buffer
            .write_contiguous(device, queue, bytemuck::bytes_of(uniform));

        let color_view = match color_resource {
            Some(res) => ctx.texture_view(res)?,
            None => &self.dummy_color_view,
        };
        let ds_tex = ctx.texture(depth_stencil_resource)?;
        let stencil_only_view = ds_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("tethys-lighting-audit-stencil-only-view"),
            aspect: wgpu::TextureAspect::StencilOnly,
            ..Default::default()
        });
        let focus_view = match focus_mask_resource {
            Some(res) => ctx.texture_view(res)?,
            None => &self.dummy_focus_mask_view,
        };

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-lighting-audit-group0"),
            layout: &self.audit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: self.audit_uniform_buffer.buffer(),
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<LightingAuditUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&stencil_only_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(focus_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.audit_bins_buffer.as_entire_binding(),
                },
            ],
        });

        let dispatch_w = if uniform.skip_color != 0 {
            uniform.internal_width.max(1)
        } else {
            uniform.output_width.max(uniform.internal_width).max(1)
        };
        let dispatch_h = if uniform.skip_color != 0 {
            uniform.internal_height.max(1)
        } else {
            uniform.output_height.max(uniform.internal_height).max(1)
        };
        let wg_x = dispatch_w.div_ceil(LIGHTING_AUDIT_WORKGROUP_SIZE);
        let wg_y = dispatch_h.div_ceil(LIGHTING_AUDIT_WORKGROUP_SIZE);

        let encoder = ctx.encoder();
        encoder.clear_buffer(&self.audit_bins_buffer, 0, None);
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_LIGHTING_AUDIT),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.audit_pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.audit_bins_buffer,
            0,
            &self.audit_staging_buffer,
            0,
            LIGHTING_AUDIT_BUFFER_BYTES,
        );
        Ok(())
    }

    /// Asynchronously reads back the staged 1,810-element `u32` reduction buffer populated by
    /// [`Self::execute_audit_in_graph`] after command submission.
    ///
    /// Opt-in diagnostic readback ONLY — never invoked on normal non-blocking frames.
    pub async fn read_staged_audit_bins_async(
        &self,
        device: &RenderDevice,
    ) -> RenderResult<Vec<u32>> {
        let slice = self.audit_staging_buffer.slice(..);
        let map_state = Arc::new(Mutex::new(BufferMapState::default()));
        let callback_state = Arc::clone(&map_state);

        slice.map_async(wgpu::MapMode::Read, move |result| {
            if let Ok(mut guard) = callback_state.lock() {
                guard.result = Some(result);
                if let Some(waker) = guard.waker.take() {
                    waker.wake();
                }
            }
        });

        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Err(err) = device.device().poll(wgpu::PollType::Wait) {
                self.audit_staging_buffer.unmap();
                return Err(RenderError::readback_failed(format!(
                    "device poll failed while mapping lighting audit reduction buffer: {err}"
                )));
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = device;

        let map_result = BufferMapFuture { state: map_state }.await;
        if let Err(err) = map_result {
            self.audit_staging_buffer.unmap();
            return Err(RenderError::readback_failed(format!(
                "failed to map lighting audit reduction buffer: {err}"
            )));
        }

        let mapped = slice.get_mapped_range();
        let bins: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&mapped).to_vec();
        drop(mapped);
        self.audit_staging_buffer.unmap();
        Ok(bins)
    }

    /// Synchronously reads back the staged 1,810-element `u32` reduction buffer using
    /// `pollster::block_on` (native targets only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_staged_audit_bins(&self, device: &RenderDevice) -> RenderResult<Vec<u32>> {
        pollster::block_on(self.read_staged_audit_bins_async(device))
    }
}

#[allow(clippy::too_many_arguments)]
fn record_diagnostic_geometry_pass(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    empty_group1_bind_group: &wgpu::BindGroup,
    mesh_pipelines: &DiagMeshPipelineSet,
    sprite_pipelines: &DiagSpritePipelineSet,
    staging: &mut DiagGeometryStaging,
    frame: &PresentationFrame,
    camera_matrices: &CameraMatrices,
    viewport_phys: [u32; 2],
    registry: &GpuResourceRegistry,
    layouts: &SharedPipelineLayouts,
    frame_lighting_bind_group: &wgpu::BindGroup,
    depth_stencil_view: &wgpu::TextureView,
    color_target_view: Option<&wgpu::TextureView>,
    filter_entity: Option<EntityId>,
    pass_label: &str,
    stencil_load_op: wgpu::LoadOp<u32>,
) -> RenderResult<()> {
    let is_pure_2d = frame.profile == WorldProfile::Pure2D;
    staging.material_packer.clear();
    staging.mesh_instance_packer.clear();
    staging.skinning_packer.clear();
    staging.sprite_instance_packer.clear();

    let mut mesh_draws: Vec<PreparedDiagMeshDraw> = Vec::new();
    let mut sprite_draws: Vec<PreparedDiagSpriteDraw> = Vec::new();
    let mut material_slots: BTreeMap<DiagMaterialKey, usize> = BTreeMap::new();
    let mut staged_materials: Vec<(u32, RenderMaterial)> = Vec::new();
    let mut skeleton_offsets: BTreeMap<(u32, u16), u32> = BTreeMap::new();
    let mut identity_skin_offset: Option<u32> = None;

    for entity in &frame.entities {
        if !entity.visible || !entity.mesh_handle.is_valid() {
            continue;
        }
        if let Some(target_id) = filter_entity
            && entity.entity != target_id
        {
            continue;
        }
        let Some(gpu_mesh) = registry.mesh(entity.mesh_handle) else {
            continue;
        };
        let lod_index = 0_usize;
        let lod = &gpu_mesh.lods[lod_index];
        if lod.submeshes.is_empty() || lod.index_count == 0 {
            continue;
        }

        let (mat_key, resolved_mat) = if entity.material_handle.is_valid() {
            if let Some(mat) = registry.material(entity.material_handle) {
                (DiagMaterialKey::Registered(entity.material_handle), *mat)
            } else {
                (DiagMaterialKey::DefaultFallback, RenderMaterial::default())
            }
        } else {
            (DiagMaterialKey::DefaultFallback, RenderMaterial::default())
        };

        let material_bg_index = if let Some(&idx) = material_slots.get(&mat_key) {
            idx
        } else {
            let mat_uniform = MaterialUniform::from_material(&resolved_mat);
            let offset = staging.material_packer.push(&mat_uniform)?;
            let idx = staged_materials.len();
            staged_materials.push((offset, resolved_mat));
            material_slots.insert(mat_key, idx);
            idx
        };

        let id_offset = match identity_skin_offset {
            Some(off) => off,
            None => {
                let off = staging
                    .skinning_packer
                    .push(&SkinningPaletteUniform::identity())?;
                identity_skin_offset = Some(off);
                off
            }
        };

        let (is_skinned_draw, joint_count_u32, skin_dyn_offset) = if lod.is_skinned {
            if let Some(pose) = entity.animation_pose {
                let count_usize = usize::from(pose.joint_count);
                if count_usize > MAX_SKIN_JOINTS {
                    return Err(RenderError::invalid_skeleton(format!(
                        "entity {:?} animation pose joint_count ({count_usize}) exceeds MAX_SKIN_JOINTS ({MAX_SKIN_JOINTS})",
                        entity.entity
                    )));
                }
                if count_usize == 0 {
                    (false, 0_u32, id_offset)
                } else {
                    let key = (pose.joint_palette_offset, pose.joint_count);
                    let dyn_off = if let Some(&cached) = skeleton_offsets.get(&key) {
                        cached
                    } else {
                        let start = pose.joint_palette_offset as usize;
                        let end = start.checked_add(count_usize).ok_or_else(|| {
                            RenderError::invalid_skeleton(
                                "animation pose joint_palette_offset + joint_count overflowed usize",
                            )
                        })?;
                        if end > frame.joint_palettes.len() {
                            return Err(RenderError::invalid_skeleton(format!(
                                "entity {:?} animation pose slice [{start}..{end}) exceeds frame.joint_palettes length ({})",
                                entity.entity,
                                frame.joint_palettes.len()
                            )));
                        }
                        let palette = SkinningPaletteUniform::from_joint_slice(
                            &frame.joint_palettes[start..end],
                        )?;
                        let off = staging.skinning_packer.push(&palette)?;
                        skeleton_offsets.insert(key, off);
                        off
                    };
                    (true, u32::from(pose.joint_count), dyn_off)
                }
            } else {
                (true, MAX_SKIN_JOINTS as u32, id_offset)
            }
        } else {
            (false, 0_u32, id_offset)
        };

        let model = entity.world_transform.to_mat4();
        let instance_uniform =
            MeshInstanceUniform::from_transform(model, is_skinned_draw, 0, joint_count_u32, false);
        let mesh_dyn_offset = staging.mesh_instance_packer.push(&instance_uniform)?;
        let mirrored = instance_uniform.normal_mat_col0[3] < 0.0;
        let variant =
            select_diag_mesh_variant(resolved_mat.alpha_mode, resolved_mat.double_sided, mirrored);

        for submesh in &lod.submeshes {
            if submesh.index_count == 0 {
                continue;
            }
            mesh_draws.push(PreparedDiagMeshDraw {
                variant,
                material_bg_index,
                mesh_handle: entity.mesh_handle,
                lod_index,
                first_index: submesh.first_index,
                index_count: submesh.index_count,
                mesh_dyn_offset,
                skin_dyn_offset,
            });
        }
    }

    let mut sprite_indices: Vec<usize> = (0..frame.sprite_cards.len()).collect();
    sprite_indices.sort_by_key(|&idx| frame.sprite_cards[idx].sort_id);
    let mut sprite_group_slots: BTreeMap<DiagSpriteTexKey, usize> = BTreeMap::new();
    let mut staged_sprite_groups: Vec<DiagSpriteTexKey> = Vec::new();

    for idx in sprite_indices {
        let card = &frame.sprite_cards[idx];
        if card.size[0] <= 0.0 || card.size[1] <= 0.0 {
            continue;
        }
        if let Some(target_id) = filter_entity
            && card.entity_id != Some(target_id)
        {
            continue;
        }
        let (snapped_model, _) = compute_sprite_model_and_world_center(
            card,
            camera_matrices,
            viewport_phys,
            frame.profile,
        );
        let gpu_sprite = SpriteCardGpuInstance::from_sprite_card_for_profile(
            card,
            Some(snapped_model),
            frame.profile,
        );
        let sprite_dyn_offset = staging.sprite_instance_packer.push(&gpu_sprite)?;

        let pixel_art_aa_active = card.pixel_art_aa && !is_pure_2d;
        let force_nearest = card.pixel_perfect || is_pure_2d;
        let tex_prefers_nearest = registry
            .texture(card.albedo_texture)
            .is_some_and(|t| t.filter == TextureFilter::Nearest);
        let use_nearest_sampler = !pixel_art_aa_active && (force_nearest || tex_prefers_nearest);

        let tex_key = DiagSpriteTexKey {
            albedo: card.albedo_texture,
            normal: card.normal_texture,
            emissive: card.emissive_texture,
            use_nearest_sampler,
        };
        let sprite_bg_index = if let Some(&slot) = sprite_group_slots.get(&tex_key) {
            slot
        } else {
            let slot = staged_sprite_groups.len();
            staged_sprite_groups.push(tex_key);
            sprite_group_slots.insert(tex_key, slot);
            slot
        };

        let variant = match card.alpha_mode {
            AlphaMode::Opaque => DiagSpriteVariant::Opaque,
            AlphaMode::Mask { .. } => DiagSpriteVariant::Mask,
            AlphaMode::Blend => DiagSpriteVariant::Blend,
        };
        sprite_draws.push(PreparedDiagSpriteDraw {
            variant,
            sprite_bg_index,
            sprite_dyn_offset,
        });
    }

    if !staging.material_packer.is_empty() {
        staging
            .material_buffer
            .write_contiguous(device, queue, staging.material_packer.as_bytes());
    }
    if !staging.mesh_instance_packer.is_empty() {
        staging.mesh_instance_buffer.write_contiguous(
            device,
            queue,
            staging.mesh_instance_packer.as_bytes(),
        );
    }
    if !staging.skinning_packer.is_empty() {
        staging
            .skinning_buffer
            .write_contiguous(device, queue, staging.skinning_packer.as_bytes());
    }
    if !staging.sprite_instance_packer.is_empty() {
        staging.sprite_instance_buffer.write_contiguous(
            device,
            queue,
            staging.sprite_instance_packer.as_bytes(),
        );
    }

    let mat_binding_size = NonZeroU64::new(core::mem::size_of::<MaterialUniform>() as u64);
    let mut material_bind_groups: Vec<wgpu::BindGroup> = Vec::with_capacity(staged_materials.len());
    for &(mat_offset, ref mat) in &staged_materials {
        let sampler = match registry.texture(mat.albedo_texture).map(|t| t.filter) {
            Some(TextureFilter::Nearest) => registry.nearest_repeat_sampler(),
            _ => registry.linear_repeat_sampler(),
        };
        material_bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-diag-material-group1"),
            layout: &layouts.material_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: staging.material_buffer.buffer(),
                        offset: u64::from(mat_offset),
                        size: mat_binding_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        registry.albedo_view_or_white(mat.albedo_texture),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        registry.normal_view_or_flat(mat.normal_texture),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        registry.emissive_view_or_white(mat.emissive_texture),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        }));
    }

    let mesh_instance_bg = (!staging.mesh_instance_packer.is_empty()).then(|| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-diag-mesh-instance-group2"),
                layout: &layouts.mesh_instance_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: staging.mesh_instance_buffer.buffer(),
                            offset: 0,
                            size: NonZeroU64::new(
                                core::mem::size_of::<MeshInstanceUniform>() as u64
                            ),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: staging.skinning_buffer.buffer(),
                            offset: 0,
                            size: NonZeroU64::new(
                                core::mem::size_of::<SkinningPaletteUniform>() as u64
                            ),
                        }),
                    },
                ],
            })
    });

    let sprite_binding_size = NonZeroU64::new(core::mem::size_of::<SpriteCardGpuInstance>() as u64);
    let mut sprite_bind_groups: Vec<wgpu::BindGroup> =
        Vec::with_capacity(staged_sprite_groups.len());
    for group_key in &staged_sprite_groups {
        let sampler = if group_key.use_nearest_sampler {
            registry.nearest_clamp_sampler()
        } else {
            registry.linear_clamp_sampler()
        };
        sprite_bind_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-bg-diag-sprite-instance-group2"),
            layout: &layouts.sprite_instance_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: staging.sprite_instance_buffer.buffer(),
                        offset: 0,
                        size: sprite_binding_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        registry.albedo_view_or_white(group_key.albedo),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        registry.normal_view_or_flat(group_key.normal),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        registry.emissive_view_or_black(group_key.emissive),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        }));
    }

    let color_attachment = color_target_view.map(|view| wgpu::RenderPassColorAttachment {
        view,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            store: wgpu::StoreOp::Store,
        },
    });
    let color_attachments_storage = [color_attachment];
    let color_attachments = if color_target_view.is_some() {
        &color_attachments_storage[..]
    } else {
        &[]
    };

    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(pass_label),
        color_attachments,
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_stencil_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: Some(wgpu::Operations {
                load: stencil_load_op,
                store: wgpu::StoreOp::Store,
            }),
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
    });

    let vp_w = viewport_phys[0].max(1);
    let vp_h = viewport_phys[1].max(1);
    rpass.set_viewport(0.0, 0.0, vp_w as f32, vp_h as f32, 0.0, 1.0);
    rpass.set_scissor_rect(0, 0, vp_w, vp_h);
    rpass.set_bind_group(0, frame_lighting_bind_group, &[]);

    if let Some(ref mesh_bg) = mesh_instance_bg {
        let mut active_mesh_variant: Option<DiagMeshVariant> = None;
        let mut active_mat_idx: Option<usize> = None;
        for draw in &mesh_draws {
            let Some(gpu_mesh) = registry.mesh(draw.mesh_handle) else {
                continue;
            };
            let lod = &gpu_mesh.lods[draw.lod_index];
            if active_mesh_variant != Some(draw.variant) {
                rpass.set_pipeline(mesh_pipelines.select(draw.variant));
                active_mesh_variant = Some(draw.variant);
            }
            if active_mat_idx != Some(draw.material_bg_index) {
                rpass.set_bind_group(1, &material_bind_groups[draw.material_bg_index], &[]);
                active_mat_idx = Some(draw.material_bg_index);
            }
            rpass.set_bind_group(2, mesh_bg, &[draw.mesh_dyn_offset, draw.skin_dyn_offset]);
            rpass.set_vertex_buffer(0, lod.vertex_buffer.slice(..));
            rpass.set_index_buffer(lod.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            let end_index = draw.first_index.saturating_add(draw.index_count);
            rpass.draw_indexed(draw.first_index..end_index, 0, 0..1);
        }
    }

    if !sprite_draws.is_empty() {
        rpass.set_bind_group(1, empty_group1_bind_group, &[]);
        let mut active_sprite_variant: Option<DiagSpriteVariant> = None;
        for draw in &sprite_draws {
            if active_sprite_variant != Some(draw.variant) {
                rpass.set_pipeline(sprite_pipelines.select(draw.variant));
                active_sprite_variant = Some(draw.variant);
            }
            rpass.set_bind_group(
                2,
                &sprite_bind_groups[draw.sprite_bg_index],
                &[draw.sprite_dyn_offset],
            );
            rpass.draw(0..6, 0..1);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_raw_bins_u64_overflow_resistance_and_overdraw_metrics() {
        // Simulate 100M pixels with stencil=200 (20 billion writes > u32::MAX = 4.29 billion!)
        // plus 10M saturated pixels at stencil=255.
        let mut bins = vec![0_u32; LIGHTING_AUDIT_TOTAL_BINS];
        bins[LIGHTING_AUDIT_OFFSET_LUM_FINE + 512] = 100_000_000;
        bins[LIGHTING_AUDIT_OFFSET_LUM_FINE + 1023] = 10_000_000;
        bins[LIGHTING_AUDIT_OFFSET_STENCIL_HIST + 200] = 100_000_000;
        bins[LIGHTING_AUDIT_OFFSET_STENCIL_HIST + 255] = 10_000_000;
        bins[LIGHTING_AUDIT_OFFSET_BURNED_PIXELS] = 10_000_000;
        bins[LIGHTING_AUDIT_OFFSET_CRUSHED_PIXELS] = 0;

        let req = LightingAuditRequest {
            overdraw_threshold: 4,
            ..LightingAuditRequest::default()
        };
        let report =
            LightingAuditReport::from_raw_bins(&bins, [11_000, 10_000], [11_000, 10_000], &req)
                .expect("reduce large u64 counts without overflow");

        let expected_writes = 100_000_000_u64 * 200 + 10_000_000_u64 * 255;
        assert_eq!(report.overdraw.total_stencil_writes, expected_writes);
        assert!(expected_writes > u64::from(u32::MAX));
        assert_eq!(report.overdraw.covered_pixels, 110_000_000);
        assert_eq!(report.overdraw.saturated_stencil_pixels, 10_000_000);
        assert_eq!(report.overdraw.max_overdraw, 255);
        assert_eq!(report.overdraw.pixels_over_threshold, 110_000_000);
        assert!(report.excessive_overdraw);
        assert!((report.overdraw.overdraw_ratio - 205.0).abs() < 1e-3);
        assert!((report.overdraw.covered_overdraw_mean - 205.0).abs() < 1e-3);
        assert!((report.median_luminance - (512.0 / 1023.0)).abs() < 1e-3);
        assert!((report.p95_luminance - 1.0).abs() < 1e-3);
        assert!(!report.overexposed); // 10M / 110M = 9.09% <= 20%
        assert!(!report.underexposed);
    }

    #[test]
    fn from_raw_bins_wcag_contrast_pure_black_halo_and_occluded_absent_semantics() {
        let entity = EntityId {
            index: 7,
            generation: 1,
        };

        // 1. White focus (L = 1.0) on pure black halo (L = 0.0) => (1.05 / 0.05) = 21.0.
        let mut bins = vec![0_u32; LIGHTING_AUDIT_TOTAL_BINS];
        bins[LIGHTING_AUDIT_OFFSET_LUM_FINE + 1023] = 50;
        bins[LIGHTING_AUDIT_OFFSET_LUM_FINE] = 50;
        bins[LIGHTING_AUDIT_OFFSET_FOCUS_FG_HIST + 255] = 50;
        bins[LIGHTING_AUDIT_OFFSET_FOCUS_BG_HIST] = 50;
        let req = LightingAuditRequest {
            focus_entity: Some(entity),
            focus_entity_name: Some("hero".to_owned()),
            focus_halo_rect_px: Some([0, 0, 10, 10]),
            overdraw_threshold: 4,
        };
        let high_contrast =
            LightingAuditReport::from_raw_bins(&bins, [10, 10], [10, 10], &req).expect("high");
        let focus = high_contrast.focus.as_ref().expect("focus metrics");
        assert!(!focus.occluded_or_absent);
        assert_eq!(focus.silhouette_pixels, 50);
        assert_eq!(focus.background_pixels, 50);
        assert!((focus.contrast_ratio.unwrap() - 21.0).abs() < 1e-4);
        assert!(!high_contrast.low_focus_contrast);

        // 2. Low contrast: focus 0.20 vs halo 0.20 => ratio = 1.0 < 1.5.
        let mut low_bins = vec![0_u32; LIGHTING_AUDIT_TOTAL_BINS];
        low_bins[LIGHTING_AUDIT_OFFSET_FOCUS_FG_HIST + 51] = 25;
        low_bins[LIGHTING_AUDIT_OFFSET_FOCUS_BG_HIST + 51] = 75;
        let low =
            LightingAuditReport::from_raw_bins(&low_bins, [10, 10], [10, 10], &req).expect("low");
        let low_focus = low.focus.as_ref().expect("low focus");
        assert!(!low_focus.occluded_or_absent);
        assert!((low_focus.contrast_ratio.unwrap() - 1.0).abs() < 1e-4);
        assert!(low.low_focus_contrast);

        // 3. Occluded / absent entity: silhouette_pixels == 0 => contrast_ratio = None,
        //    occluded_or_absent = true, low_focus_contrast = false!
        let mut occ_bins = vec![0_u32; LIGHTING_AUDIT_TOTAL_BINS];
        occ_bins[LIGHTING_AUDIT_OFFSET_FOCUS_BG_HIST + 128] = 100;
        let occ = LightingAuditReport::from_raw_bins(&occ_bins, [10, 10], [10, 10], &req)
            .expect("occluded");
        let occ_focus = occ.focus.as_ref().expect("occluded focus");
        assert!(occ_focus.occluded_or_absent);
        assert_eq!(occ_focus.contrast_ratio, None);
        assert!(!occ.low_focus_contrast);
    }

    #[test]
    fn from_raw_bins_diagnostic_booleans_and_log2_histogram_roundtrip() {
        let mut bins = vec![0_u32; LIGHTING_AUDIT_TOTAL_BINS];
        // 85% crushed -> underexposed = true; 25% burned -> overexposed = true.
        bins[LIGHTING_AUDIT_OFFSET_CRUSHED_PIXELS] = 85;
        bins[LIGHTING_AUDIT_OFFSET_BURNED_PIXELS] = 25;
        for i in 0..LIGHTING_AUDIT_LOG_BINS {
            bins[LIGHTING_AUDIT_OFFSET_LOG_HIST + i] = (i as u32) + 1;
        }
        let report = LightingAuditReport::from_raw_bins(
            &bins,
            [10, 10],
            [10, 10],
            &LightingAuditRequest::default(),
        )
        .expect("booleans");
        assert!(report.underexposed);
        assert!(report.overexposed);
        assert!(!report.low_focus_contrast);
        assert!(!report.excessive_overdraw);
        for (i, &count) in report.log2_histogram.iter().enumerate() {
            assert_eq!(count, (i as u32) + 1);
        }
    }

    #[cfg(feature = "slang-compiler")]
    #[test]
    fn lighting_audit_and_post_tonemap_wgsl_pass_webgpu_core_validation() {
        use crate::pipeline::forward::POST_TONEMAP_WGSL;
        use crate::shader::validate_wgsl_webgpu_core;

        validate_wgsl_webgpu_core(LIGHTING_AUDIT_WGSL)
            .expect("lighting_audit.wgsl must pass WebGPU Core validation");

        validate_wgsl_webgpu_core(POST_TONEMAP_WGSL)
            .expect("post_tonemap.wgsl must pass WebGPU Core validation");
    }

    #[cfg(all(feature = "slang-compiler", not(target_arch = "wasm32")))]
    #[test]
    fn slang_lighting_audit_and_post_tonemap_match_generated_wgsl_and_validate_spirv_webgpu_core() {
        use std::path::Path;
        use std::process::Command;

        use crate::shader::{
            LibSlangCliBackend, normalize_shader_line_endings, scan_slang_core_portability,
            validate_spirv_webgpu_core, validate_wgsl_webgpu_core,
        };

        let require = std::env::var("TETHYS_REQUIRE_SLANG")
            .ok()
            .is_some_and(|v| v == "1");
        let backend = match LibSlangCliBackend::discover() {
            Ok(b) => b,
            Err(err) if require => {
                panic!("TETHYS_REQUIRE_SLANG=1 but slangc discovery failed: {err:?}")
            }
            Err(_) => return,
        };

        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let slang_dir = crate_dir.join("shaders").join("slang");
        let generated_dir = crate_dir.join("src").join("shaders").join("generated");
        let temp_dir = crate::shader::compiler::ScopedTempDir::create("tethys_t22_slang_parity")
            .expect("create temp dir");

        for stem in ["lighting_audit", "post_tonemap"] {
            let slang_path = slang_dir.join(format!("{stem}.slang"));
            let checked_in_wgsl_path = generated_dir.join(format!("{stem}.wgsl"));
            let canonical_rel = format!("crates/tethys-render/shaders/slang/{stem}.slang");

            let slang_src = std::fs::read_to_string(&slang_path).expect("read slang");
            let scan_diags = scan_slang_core_portability(&canonical_rel, &slang_src);
            assert!(
                scan_diags.is_empty(),
                "Slang-Core portability scan failed for {canonical_rel}: {scan_diags:?}"
            );

            let out_wgsl = temp_dir.path().join(format!("{stem}.wgsl"));
            let out_spv = temp_dir.path().join(format!("{stem}.spv"));

            let wgsl_out = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args(["-target", "wgsl", "-matrix-layout-column-major", "-o"])
                .arg(&out_wgsl)
                .output()
                .expect("run slangc WGSL");
            assert!(
                wgsl_out.status.success(),
                "slangc WGSL failed for {stem}: {}",
                String::from_utf8_lossy(&wgsl_out.stderr)
            );

            let spv_out = Command::new(backend.slangc_path())
                .arg(&slang_path)
                .args([
                    "-target",
                    "spirv",
                    "-emit-spirv-directly",
                    "-fvk-use-entrypoint-name",
                    "-matrix-layout-column-major",
                    "-o",
                ])
                .arg(&out_spv)
                .output()
                .expect("run slangc SPIR-V");
            assert!(
                spv_out.status.success(),
                "slangc SPIR-V failed for {stem}: {}",
                String::from_utf8_lossy(&spv_out.stderr)
            );

            let compiled_wgsl = std::fs::read_to_string(&out_wgsl).expect("read compiled wgsl");
            let checked_in_wgsl =
                std::fs::read_to_string(&checked_in_wgsl_path).expect("read checked-in wgsl");
            assert_eq!(
                normalize_shader_line_endings(&compiled_wgsl),
                normalize_shader_line_endings(&checked_in_wgsl),
                "checked-in WGSL for {stem} drifted from slangc output"
            );

            validate_wgsl_webgpu_core(&compiled_wgsl)
                .expect("WGSL WebGPU Core validation must pass");

            let spv_bytes = std::fs::read(&out_spv).expect("read spv");
            assert_eq!(spv_bytes.len() % 4, 0);
            let spv_words: Vec<u32> = spv_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            validate_spirv_webgpu_core(&spv_words)
                .expect("SPIR-V WebGPU Core validation must pass");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn make_unit_quad_cooked_mesh() -> tethys_assets::CookedMesh {
        use tethys_assets::{CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex};
        let make_v = |x: f32, y: f32, u: f32, v: f32| CookedVertex {
            pos: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [u, v],
            joints: None,
            weights: None,
        };
        CookedMesh {
            lods: vec![CookedMeshLod {
                level: 0,
                vertices: vec![
                    make_v(-1.0, -1.0, 0.0, 1.0),
                    make_v(1.0, -1.0, 1.0, 1.0),
                    make_v(1.0, 1.0, 1.0, 0.0),
                    make_v(-1.0, 1.0, 0.0, 0.0),
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
                submeshes: vec![CookedSubmesh {
                    material: "default".to_owned(),
                    first_index: 0,
                    index_count: 6,
                }],
            }],
            materials: vec!["default".to_owned()],
            bounds_min: [-1.0, -1.0, 0.0],
            bounds_max: [1.0, 1.0, 0.0],
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn make_test_ortho_frame(
        entities: Vec<crate::presentation::ExtractedEntity>,
        clear_color: [f32; 4],
        debug_view: crate::screenshot::DebugView,
        profile: WorldProfile,
    ) -> PresentationFrame {
        use crate::presentation::{DirectionalLight, RenderEnvironment};
        use crate::resource::RenderProfile;
        use crate::scene::RenderCamera;

        let mut frame = PresentationFrame {
            profile,
            render_profile: RenderProfile::IndieStandard,
            debug_view,
            camera: RenderCamera::orthographic_2d([0.0, 0.0], 5.0, 2.0, 32.0, 0.1, 20.0, false),
            environment: RenderEnvironment {
                ambient_color: [0.0, 0.0, 0.0],
                ambient_intensity: 0.0,
                clear_color,
            },
            directional_light: Some(DirectionalLight {
                direction: [0.0, 0.0, -1.0],
                color: [1.0, 1.0, 1.0],
                intensity: 0.0,
                cast_shadows: false,
                ..DirectionalLight::default()
            }),
            ..PresentationFrame::default()
        };
        frame.entities = entities;
        frame
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_lighting_audit_exposure_and_srgb_linear_photometric_parity() {
        use tethys_core::math::{Quat, Vec3};
        use tethys_sim::{GlobalTransform3D, Transform3D};

        use crate::pipeline::ForwardPlusPipeline;
        use crate::presentation::{ExtractedEntity, RenderMaterial};
        use crate::rhi::OffscreenTarget;
        use crate::screenshot::DebugView;

        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let quad = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "audit-quad",
                &make_unit_quad_cooked_mesh(),
            )
            .expect("upload quad");

        // 1. Underexposed scene: pure black clear, no lights -> crushed ~ 100%, underexposed = true.
        let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create pipeline");
        let target_unorm =
            OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm).expect("unorm");
        let target_srgb =
            OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8UnormSrgb).expect("srgb");

        let dark_frame = make_test_ortho_frame(
            Vec::new(),
            [0.0, 0.0, 0.0, 1.0],
            DebugView::Final,
            WorldProfile::Full3D,
        );
        let (_, dark_report) = pipeline
            .render_offscreen_with_lighting_audit(
                &dev,
                &registry,
                &dark_frame,
                &target_unorm,
                &LightingAuditRequest::default(),
            )
            .expect("dark audit");
        assert!(
            dark_report.underexposed,
            "dark scene must flag underexposed"
        );
        assert!(!dark_report.overexposed);
        assert!(dark_report.crushed_pixels_pct > 99.0);
        assert!(dark_report.mean_luminance < 0.01);

        // 2. Overexposed scene: Pure2D bright white quad covering entire screen -> burned ~ 100%, overexposed = true.
        let white_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [1.0, 1.0, 1.0, 1.0],
                emissive_color: [1.0, 1.0, 1.0],
                ..RenderMaterial::default()
            })
            .expect("white mat");
        let full_entity = ExtractedEntity {
            entity: EntityId {
                index: 1,
                generation: 1,
            },
            world_transform: GlobalTransform3D::from_mat4(
                Transform3D::from_pos_rot_scale(
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    Vec3::new(4.0, 4.0, 1.0),
                )
                .to_mat4(),
            ),
            prev_world_transform: GlobalTransform3D::IDENTITY,
            mesh_handle: quad,
            material_handle: white_mat,
            visible: true,
            ..ExtractedEntity::default()
        };
        let bright_frame = make_test_ortho_frame(
            vec![full_entity.clone()],
            [0.0, 0.0, 0.0, 1.0],
            DebugView::Final,
            WorldProfile::Pure2D,
        );
        let (_, bright_report) = pipeline
            .render_offscreen_with_lighting_audit(
                &dev,
                &registry,
                &bright_frame,
                &target_unorm,
                &LightingAuditRequest::default(),
            )
            .expect("bright audit");
        assert!(
            bright_report.overexposed,
            "bright white scene must flag overexposed (burned_pct={})",
            bright_report.burned_pixels_pct
        );
        assert!(!bright_report.underexposed);
        assert!(bright_report.burned_pixels_pct > 99.0);
        assert!(bright_report.mean_luminance > 0.99);

        // 3. Photometric sRGB-vs-linear parity across Rgba8Unorm and Rgba8UnormSrgb!
        //    In Pure2D bypass, linear RGB = 0.25 encodes to ~sRGB 0.535 (byte 136);
        //    both Unorm (shader sRGB decode) and Srgb (hardware textureLoad decode) must
        //    measure linear luminance ~ 0.25 (NOT sRGB 0.535!).
        let mid_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.0, 0.0, 0.0, 1.0],
                emissive_color: [0.25, 0.25, 0.25],
                ..RenderMaterial::default()
            })
            .expect("mid mat");
        let mut mid_entity = full_entity;
        mid_entity.material_handle = mid_mat;
        let mid_frame = make_test_ortho_frame(
            vec![mid_entity],
            [0.0, 0.0, 0.0, 1.0],
            DebugView::Final,
            WorldProfile::Pure2D,
        );
        let (_, unorm_report) = pipeline
            .render_offscreen_with_lighting_audit(
                &dev,
                &registry,
                &mid_frame,
                &target_unorm,
                &LightingAuditRequest::default(),
            )
            .expect("unorm mid audit");
        let (_, srgb_report) = pipeline
            .render_offscreen_with_lighting_audit(
                &dev,
                &registry,
                &mid_frame,
                &target_srgb,
                &LightingAuditRequest::default(),
            )
            .expect("srgb mid audit");

        assert!(
            (unorm_report.mean_luminance - 0.25).abs() < 0.02,
            "Rgba8Unorm audit must decode sRGB to linear ~0.25, got {}",
            unorm_report.mean_luminance
        );
        assert!(
            (srgb_report.mean_luminance - 0.25).abs() < 0.02,
            "Rgba8UnormSrgb audit must use hardware-decoded linear ~0.25, got {}",
            srgb_report.mean_luminance
        );
        assert!(
            (unorm_report.mean_luminance - srgb_report.mean_luminance).abs() < 0.015,
            "Unorm ({}) and Srgb ({}) photometric luminance must match",
            unorm_report.mean_luminance,
            srgb_report.mean_luminance
        );

        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_overdraw_stencil_stack_zero_counter_pollution_and_debug_view_heatmap() {
        use tethys_core::math::{Quat, Vec3};
        use tethys_sim::{GlobalTransform3D, Transform3D};

        use crate::pipeline::ForwardPlusPipeline;
        use crate::presentation::{ExtractedEntity, RenderMaterial};
        use crate::rhi::OffscreenTarget;
        use crate::screenshot::DebugView;

        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let quad = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "overdraw-quad",
                &make_unit_quad_cooked_mesh(),
            )
            .expect("upload quad");
        let mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.5, 0.5, 0.5, 1.0],
                emissive_color: [0.3, 0.3, 0.3],
                ..RenderMaterial::default()
            })
            .expect("mat");

        let build_stack = |count: u32, debug_view: DebugView| {
            let entities: Vec<ExtractedEntity> = (0..count)
                .map(|i| {
                    let tf = Transform3D::from_pos_rot_scale(
                        Vec3::new(0.0, 0.0, -(i as f32) * 0.1),
                        Quat::IDENTITY,
                        Vec3::new(4.0, 4.0, 1.0),
                    );
                    ExtractedEntity {
                        entity: EntityId {
                            index: i + 1,
                            generation: 1,
                        },
                        world_transform: GlobalTransform3D::from_mat4(tf.to_mat4()),
                        prev_world_transform: GlobalTransform3D::IDENTITY,
                        mesh_handle: quad,
                        material_handle: mat,
                        visible: true,
                        ..ExtractedEntity::default()
                    }
                })
                .collect();
            make_test_ortho_frame(
                entities,
                [0.0, 0.0, 0.0, 1.0],
                debug_view,
                WorldProfile::Full3D,
            )
        };

        let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create pipeline");
        let target =
            OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm).expect("target");

        // 1. Compare draw_calls & triangles with measure_overdraw=false vs true (ZERO pollution!).
        let stack1 = build_stack(1, DebugView::Final);
        let base_counters = pipeline
            .render_offscreen_with_overdraw_counters(&dev, &registry, &stack1, &target, false)
            .expect("base render");
        assert_eq!(base_counters.overdraw_ratio, None);

        let ov1_counters = pipeline
            .render_offscreen_with_overdraw_counters(&dev, &registry, &stack1, &target, true)
            .expect("ov1 render");
        assert_eq!(ov1_counters.draw_calls, base_counters.draw_calls);
        assert_eq!(ov1_counters.triangles, base_counters.triangles);
        let ratio1 = ov1_counters.overdraw_ratio.expect("overdraw_ratio set");
        assert!(
            (ratio1 - 1.0).abs() < 0.05,
            "1 full-screen quad should have overdraw_ratio ~1.0, got {ratio1}"
        );

        // 2. Stack depth 3 and 6 must increase overdraw_ratio proportionally!
        let stack3 = build_stack(3, DebugView::Final);
        let ov3_counters = pipeline
            .render_offscreen_with_overdraw_counters(&dev, &registry, &stack3, &target, true)
            .expect("ov3 render");
        let ratio3 = ov3_counters.overdraw_ratio.expect("ratio3");
        assert!(
            (ratio3 - 3.0).abs() < 0.05,
            "3 full-screen quads should have overdraw_ratio ~3.0, got {ratio3}"
        );

        let stack6 = build_stack(6, DebugView::Final);
        let (ov6_counters, ov6_report) = pipeline
            .render_offscreen_with_lighting_audit(
                &dev,
                &registry,
                &stack6,
                &target,
                &LightingAuditRequest {
                    overdraw_threshold: 4,
                    ..LightingAuditRequest::default()
                },
            )
            .expect("ov6 audit");
        let ratio6 = ov6_counters.overdraw_ratio.expect("ratio6");
        assert!(
            (ratio6 - 6.0).abs() < 0.05,
            "6 full-screen quads should have overdraw_ratio ~6.0, got {ratio6}"
        );
        assert_eq!(ov6_report.overdraw.max_overdraw, 6);
        assert!(ov6_report.excessive_overdraw);
        assert_eq!(ov6_report.overdraw.pixels_over_threshold, 64 * 64);

        // 3. DebugView::Overdraw produces expected non-blank false-color heatmap pixels (yellow for 3).
        let stack3_heatmap = build_stack(3, DebugView::Overdraw);
        pipeline
            .render_offscreen(&dev, &registry, &stack3_heatmap, &target)
            .expect("render overdraw heatmap");
        let pixels = target.readback_rgba8(&dev).expect("readback heatmap");
        let center_off = (32 * 64 + 32) * 4;
        let center_px = &pixels[center_off..center_off + 4];
        // count == 3 maps to yellow (0.95, 0.85, 0.12) => ~(242, 217, 31, 255).
        assert!(
            center_px[0] > 220 && center_px[1] > 195 && center_px[2] < 60,
            "count=3 heatmap center pixel must be yellow, got {center_px:?}"
        );

        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_focus_silhouette_low_contrast_high_contrast_and_occluded() {
        use tethys_core::math::{Quat, Vec3};
        use tethys_sim::{GlobalTransform3D, Transform3D};

        use crate::pipeline::ForwardPlusPipeline;
        use crate::presentation::{ExtractedEntity, RenderMaterial};
        use crate::rhi::OffscreenTarget;
        use crate::screenshot::DebugView;

        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let quad = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "focus-quad",
                &make_unit_quad_cooked_mesh(),
            )
            .expect("upload quad");

        let focus_id = EntityId {
            index: 42,
            generation: 1,
        };
        let occluder_id = EntityId {
            index: 99,
            generation: 1,
        };

        let dim_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.0, 0.0, 0.0, 1.0],
                emissive_color: [0.12, 0.12, 0.12],
                ..RenderMaterial::default()
            })
            .expect("dim mat");
        let bright_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.0, 0.0, 0.0, 1.0],
                emissive_color: [0.95, 0.95, 0.95],
                ..RenderMaterial::default()
            })
            .expect("bright mat");
        let occluder_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.0, 0.0, 0.0, 1.0],
                emissive_color: [0.05, 0.05, 0.05],
                ..RenderMaterial::default()
            })
            .expect("occluder mat");

        let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create pipeline");
        let target =
            OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm).expect("target");

        let make_focus_entity = |mat| ExtractedEntity {
            entity: focus_id,
            world_transform: GlobalTransform3D::from_mat4(
                Transform3D::from_pos_rot_scale(
                    Vec3::ZERO,
                    Quat::IDENTITY,
                    Vec3::new(0.5, 0.5, 1.0),
                )
                .to_mat4(),
            ),
            prev_world_transform: GlobalTransform3D::IDENTITY,
            mesh_handle: quad,
            material_handle: mat,
            visible: true,
            ..ExtractedEntity::default()
        };

        let audit_req = LightingAuditRequest {
            focus_entity: Some(focus_id),
            focus_entity_name: Some("hero".to_owned()),
            focus_halo_rect_px: Some([0, 0, 64, 64]),
            overdraw_threshold: 4,
        };

        // 1. Low contrast: dim focus (~0.12) against similar background (~0.10) => ratio < 1.5.
        let low_frame = make_test_ortho_frame(
            vec![make_focus_entity(dim_mat)],
            [0.10, 0.10, 0.10, 1.0],
            DebugView::Final,
            WorldProfile::Pure2D,
        );
        let (_, low_report) = pipeline
            .render_offscreen_with_lighting_audit(&dev, &registry, &low_frame, &target, &audit_req)
            .expect("low contrast audit");
        let low_focus = low_report.focus.as_ref().expect("low focus");
        assert!(!low_focus.occluded_or_absent);
        assert!(low_focus.silhouette_pixels > 100);
        assert!(low_focus.background_pixels > 100);
        assert!(
            low_focus.contrast_ratio.unwrap() < 1.5,
            "expected low contrast < 1.5, got {:?}",
            low_focus.contrast_ratio
        );
        assert!(low_report.low_focus_contrast);

        // 2. High contrast: bright focus (~0.95) against pure black background (0.0) => ratio > 10.
        let high_frame = make_test_ortho_frame(
            vec![make_focus_entity(bright_mat)],
            [0.0, 0.0, 0.0, 1.0],
            DebugView::Final,
            WorldProfile::Pure2D,
        );
        let (_, high_report) = pipeline
            .render_offscreen_with_lighting_audit(&dev, &registry, &high_frame, &target, &audit_req)
            .expect("high contrast audit");
        let high_focus = high_report.focus.as_ref().expect("high focus");
        assert!(!high_focus.occluded_or_absent);
        assert!(
            high_focus.contrast_ratio.unwrap() > 10.0,
            "expected high contrast > 10.0, got {:?}",
            high_focus.contrast_ratio
        );
        assert!(!high_report.low_focus_contrast);

        // 3. Occluded focus entity: closer opaque quad completely hides focus_id!
        let occluder_entity = ExtractedEntity {
            entity: occluder_id,
            world_transform: GlobalTransform3D::from_mat4(
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.0, 0.0, 1.0),
                    Quat::IDENTITY,
                    Vec3::new(2.0, 2.0, 1.0),
                )
                .to_mat4(),
            ),
            prev_world_transform: GlobalTransform3D::IDENTITY,
            mesh_handle: quad,
            material_handle: occluder_mat,
            visible: true,
            ..ExtractedEntity::default()
        };
        let occluded_frame = make_test_ortho_frame(
            vec![make_focus_entity(bright_mat), occluder_entity],
            [0.0, 0.0, 0.0, 1.0],
            DebugView::Final,
            WorldProfile::Pure2D,
        );
        let (_, occ_report) = pipeline
            .render_offscreen_with_lighting_audit(
                &dev,
                &registry,
                &occluded_frame,
                &target,
                &audit_req,
            )
            .expect("occluded audit");
        let occ_focus = occ_report.focus.as_ref().expect("occluded focus");
        assert!(
            occ_focus.occluded_or_absent,
            "fully occluded focus entity must report occluded_or_absent=true (silhouette_pixels={})",
            occ_focus.silhouette_pixels
        );
        assert_eq!(occ_focus.silhouette_pixels, 0);
        assert_eq!(occ_focus.contrast_ratio, None);
        assert!(!occ_report.low_focus_contrast);

        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_audit_rejects_prepass_and_gi_probes_views_without_returning_stale_data() {
        use tethys_core::math::{Quat, Vec3};
        use tethys_sim::{GlobalTransform3D, Transform3D};

        use crate::error::RenderErrorCode;
        use crate::pipeline::ForwardPlusPipeline;
        use crate::presentation::{ExtractedEntity, RenderMaterial};
        use crate::rhi::OffscreenTarget;
        use crate::screenshot::DebugView;

        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let quad = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "reject-views-quad",
                &make_unit_quad_cooked_mesh(),
            )
            .expect("upload quad");
        let mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.5, 0.5, 0.5, 1.0],
                emissive_color: [0.6, 0.6, 0.6],
                ..RenderMaterial::default()
            })
            .expect("mat");

        let make_frame = |debug_view: DebugView| {
            let entity = ExtractedEntity {
                entity: EntityId {
                    index: 1,
                    generation: 1,
                },
                world_transform: GlobalTransform3D::from_mat4(
                    Transform3D::from_pos_rot_scale(
                        Vec3::ZERO,
                        Quat::IDENTITY,
                        Vec3::new(2.0, 2.0, 1.0),
                    )
                    .to_mat4(),
                ),
                prev_world_transform: GlobalTransform3D::IDENTITY,
                mesh_handle: quad,
                material_handle: mat,
                visible: true,
                ..ExtractedEntity::default()
            };
            make_test_ortho_frame(
                vec![entity],
                [0.0, 0.0, 0.0, 1.0],
                debug_view,
                WorldProfile::Full3D,
            )
        };

        let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create pipeline");
        let target =
            OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm).expect("target");

        // 1. First audit a normal DebugView::Final frame so the staging buffer holds non-zero bins.
        let final_frame = make_frame(DebugView::Final);
        let (_, final_report) = pipeline
            .render_offscreen_with_lighting_audit(
                &dev,
                &registry,
                &final_frame,
                &target,
                &LightingAuditRequest::default(),
            )
            .expect("initial Final audit must succeed");
        assert!(final_report.overdraw.covered_pixels > 0);

        // 2. Immediately invoke both audit & overdraw-counter entry points with MotionVectors,
        //    ReactiveMask, and GiProbes on the SAME pipeline -> all MUST return Err (never stale Ok!).
        for unsupported in [
            DebugView::MotionVectors,
            DebugView::ReactiveMask,
            DebugView::GiProbes,
        ] {
            let frame = make_frame(unsupported);

            let audit_err = pipeline
                .render_offscreen_with_lighting_audit(
                    &dev,
                    &registry,
                    &frame,
                    &target,
                    &LightingAuditRequest::default(),
                )
                .expect_err("lighting audit must reject unsupported debug view");
            assert_eq!(
                audit_err.code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc.as_str(),
                "unexpected error code for lighting audit on {unsupported:?}: {audit_err:?}"
            );

            let ov_err = pipeline
                .render_offscreen_with_overdraw_counters(&dev, &registry, &frame, &target, true)
                .expect_err("overdraw counters (true) must reject unsupported debug view");
            assert_eq!(
                ov_err.code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc.as_str(),
                "unexpected error code for overdraw counters on {unsupported:?}: {ov_err:?}"
            );
        }

        // 3. Verify strict draw_calls & triangles parity (measure_overdraw=false vs true) across
        //    all supported forward debug views.
        for supported in [
            DebugView::Final,
            DebugView::Albedo,
            DebugView::Normals,
            DebugView::Depth,
            DebugView::Overdraw,
        ] {
            let frame = make_frame(supported);
            let base = pipeline
                .render_offscreen_with_overdraw_counters(&dev, &registry, &frame, &target, false)
                .expect("base render on supported view");
            let measured = pipeline
                .render_offscreen_with_overdraw_counters(&dev, &registry, &frame, &target, true)
                .expect("overdraw render on supported view");
            assert_eq!(
                measured.draw_calls, base.draw_calls,
                "draw_calls parity violated for {supported:?}"
            );
            assert_eq!(
                measured.triangles, base.triangles,
                "triangles parity violated for {supported:?}"
            );
            assert!(
                measured
                    .overdraw_ratio
                    .is_some_and(|r| (r - 1.0).abs() < 0.05),
                "expected overdraw_ratio ~1.0 for {supported:?}, got {:?}",
                measured.overdraw_ratio
            );
        }

        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_mit_tsr_half_scale_lighting_audit_dimensions_overdraw_and_focus_silhouette() {
        use tethys_core::math::{Quat, Vec3};
        use tethys_sim::{GlobalTransform3D, Transform3D};

        use crate::hooks::{TemporalUpscalerMode, TsrConfig};
        use crate::pipeline::ForwardPlusPipeline;
        use crate::presentation::{ExtractedEntity, RenderMaterial};
        use crate::rhi::OffscreenTarget;
        use crate::screenshot::DebugView;

        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let quad = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "tsr-audit-quad",
                &make_unit_quad_cooked_mesh(),
            )
            .expect("upload quad");

        let bg_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.0, 0.0, 0.0, 1.0],
                emissive_color: [0.02, 0.02, 0.02],
                ..RenderMaterial::default()
            })
            .expect("bg mat");
        let focus_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.0, 0.0, 0.0, 1.0],
                emissive_color: [2.5, 2.5, 2.5],
                ..RenderMaterial::default()
            })
            .expect("focus mat");

        let focus_id = EntityId {
            index: 77,
            generation: 1,
        };
        let bg_entity = ExtractedEntity {
            entity: EntityId {
                index: 10,
                generation: 1,
            },
            world_transform: GlobalTransform3D::from_mat4(
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.0, 0.0, -0.5),
                    Quat::IDENTITY,
                    Vec3::new(2.0, 2.0, 1.0),
                )
                .to_mat4(),
            ),
            prev_world_transform: GlobalTransform3D::from_mat4(
                Transform3D::from_pos_rot_scale(
                    Vec3::new(0.0, 0.0, -0.5),
                    Quat::IDENTITY,
                    Vec3::new(2.0, 2.0, 1.0),
                )
                .to_mat4(),
            ),
            mesh_handle: quad,
            material_handle: bg_mat,
            visible: true,
            ..ExtractedEntity::default()
        };
        let focus_tf =
            Transform3D::from_pos_rot_scale(Vec3::ZERO, Quat::IDENTITY, Vec3::new(0.5, 0.5, 1.0))
                .to_mat4();
        let focus_entity = ExtractedEntity {
            entity: focus_id,
            world_transform: GlobalTransform3D::from_mat4(focus_tf),
            prev_world_transform: GlobalTransform3D::from_mat4(focus_tf),
            mesh_handle: quad,
            material_handle: focus_mat,
            visible: true,
            ..ExtractedEntity::default()
        };

        let mut frame = make_test_ortho_frame(
            vec![bg_entity, focus_entity],
            [0.0, 0.0, 0.0, 1.0],
            DebugView::Final,
            WorldProfile::Full3D,
        );
        frame.reset_history = true;

        let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create pipeline");
        pipeline
            .set_temporal_upscaler_mode(TemporalUpscalerMode::MitTsr(TsrConfig {
                render_scale: 0.5,
                ..TsrConfig::default()
            }))
            .expect("enable MitTsr at render_scale = 0.5");

        let target =
            OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm).expect("target");
        let audit_req = LightingAuditRequest {
            focus_entity: Some(focus_id),
            focus_entity_name: Some("tsr_hero".to_owned()),
            focus_halo_rect_px: Some([0, 0, 64, 64]),
            overdraw_threshold: 4,
        };

        let base_counters = pipeline
            .render_offscreen_with_overdraw_counters(&dev, &registry, &frame, &target, false)
            .expect("base MitTsr render");
        let (audit_counters, report) = pipeline
            .render_offscreen_with_lighting_audit(&dev, &registry, &frame, &target, &audit_req)
            .expect("MitTsr 0.5 lighting audit");

        assert_eq!(audit_counters.draw_calls, base_counters.draw_calls);
        assert_eq!(audit_counters.triangles, base_counters.triangles);

        assert_eq!(report.output_dimensions, [64, 64]);
        assert!(
            report.internal_dimensions[0] < report.output_dimensions[0]
                && report.internal_dimensions[1] < report.output_dimensions[1],
            "expected internal_dimensions < output_dimensions under MitTsr 0.5, got internal={:?} output={:?}",
            report.internal_dimensions,
            report.output_dimensions
        );
        let expected_internal_pixels =
            u64::from(report.internal_dimensions[0]) * u64::from(report.internal_dimensions[1]);
        assert_eq!(
            report.overdraw.total_internal_pixels, expected_internal_pixels,
            "total_internal_pixels must equal internal_w * internal_h"
        );
        assert_eq!(report.overdraw.covered_pixels, expected_internal_pixels);
        assert_eq!(report.overdraw.max_overdraw, 2);
        // Full background quad (1.0) + center 0.5x0.5 focus quad (0.25) => ~1.25 overdraw_ratio.
        assert!(
            (report.overdraw.overdraw_ratio - 1.25).abs() < 0.15,
            "expected overdraw_ratio ~1.25 under MitTsr 0.5, got {}",
            report.overdraw.overdraw_ratio
        );
        assert_eq!(
            audit_counters.overdraw_ratio,
            Some(report.overdraw.overdraw_ratio)
        );

        let focus = report.focus.as_ref().expect("focus metrics present");
        assert!(!focus.occluded_or_absent);
        // Center 0.5x0.5 quad covers ~25% of 64x64 display pixels (~1024 px).
        assert!(
            (700..=1400).contains(&focus.silhouette_pixels),
            "expected display-space silhouette ~1024 px under MitTsr 0.5, got {}",
            focus.silhouette_pixels
        );
        assert_eq!(
            focus.silhouette_pixels + focus.background_pixels,
            64 * 64,
            "focus + background halo must partition the full [0,0,64,64) halo"
        );
        assert!(
            focus.contrast_ratio.is_some_and(|r| r > 3.0),
            "expected strong focus contrast ratio under MitTsr 0.5, got {:?}",
            focus.contrast_ratio
        );

        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_alpha_mask_discard_excludes_transparent_texels_from_overdraw_and_focus_silhouette()
    {
        use tethys_assets::{TextureColorSpace, TextureFilter};
        use tethys_core::math::{Quat, Vec3};
        use tethys_sim::{GlobalTransform3D, Transform3D};

        use crate::pipeline::ForwardPlusPipeline;
        use crate::presentation::{
            BillboardMode, ExtractedEntity, RenderMaterial, SpriteCardInstance,
        };
        use crate::rhi::OffscreenTarget;
        use crate::screenshot::DebugView;

        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let quad = registry
            .upload_mesh(
                dev.device(),
                dev.queue(),
                "alpha-mask-quad",
                &make_unit_quad_cooked_mesh(),
            )
            .expect("upload quad");

        // Build a 16x16 RGBA8 texture where left half (x < 8) is fully transparent (alpha = 0)
        // and right half (x >= 8) is fully opaque white (alpha = 255).
        let tex_w = 16_u32;
        let tex_h = 16_u32;
        let mut rgba = Vec::with_capacity((tex_w * tex_h * 4) as usize);
        for _y in 0..tex_h {
            for x in 0..tex_w {
                if x < tex_w / 2 {
                    rgba.extend_from_slice(&[255, 255, 255, 0]);
                } else {
                    rgba.extend_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        let half_alpha_tex = registry
            .upload_rgba8_texture(
                dev.device(),
                dev.queue(),
                "half-alpha-mask-tex",
                tex_w,
                tex_h,
                &rgba,
                TextureColorSpace::Srgb,
                TextureFilter::Nearest,
            )
            .expect("upload half-alpha texture");

        let mut pipeline = ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm)
            .expect("create pipeline");
        let target =
            OffscreenTarget::new(&dev, 64, 64, wgpu::TextureFormat::Rgba8Unorm).expect("target");
        let focus_id = EntityId {
            index: 55,
            generation: 1,
        };
        let audit_req = LightingAuditRequest {
            focus_entity: Some(focus_id),
            focus_entity_name: Some("masked_half".to_owned()),
            focus_halo_rect_px: Some([0, 0, 64, 64]),
            overdraw_threshold: 4,
        };

        // 1. AlphaMode::Mask mesh covering the entire 64x64 viewport ([-1, 1] x [-1, 1]).
        let masked_mat = registry
            .register_material(RenderMaterial {
                albedo_texture: half_alpha_tex,
                albedo_color: [1.0, 1.0, 1.0, 1.0],
                emissive_color: [0.9, 0.9, 0.9],
                alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
                double_sided: true,
                ..RenderMaterial::default()
            })
            .expect("masked mat");
        let masked_entity = ExtractedEntity {
            entity: focus_id,
            world_transform: GlobalTransform3D::from_mat4(
                Transform3D::from_pos_rot_scale(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE).to_mat4(),
            ),
            prev_world_transform: GlobalTransform3D::IDENTITY,
            mesh_handle: quad,
            material_handle: masked_mat,
            visible: true,
            ..ExtractedEntity::default()
        };
        let mesh_frame = make_test_ortho_frame(
            vec![masked_entity],
            [0.0, 0.0, 0.0, 1.0],
            DebugView::Final,
            WorldProfile::Pure2D,
        );
        let (_, mesh_report) = pipeline
            .render_offscreen_with_lighting_audit(&dev, &registry, &mesh_frame, &target, &audit_req)
            .expect("masked mesh audit");
        let total_px = 64_u64 * 64_u64;
        let half_px = total_px / 2;
        assert_eq!(
            mesh_report.overdraw.covered_pixels, half_px,
            "discarded transparent mesh texels must NOT increment stencil overdraw (expected {half_px}, got {})",
            mesh_report.overdraw.covered_pixels
        );
        assert_eq!(mesh_report.overdraw.total_stencil_writes, half_px);
        assert!((mesh_report.overdraw.overdraw_ratio - 0.5).abs() < 1e-4);
        let mesh_focus = mesh_report.focus.as_ref().expect("mesh focus metrics");
        assert!(!mesh_focus.occluded_or_absent);
        assert_eq!(
            mesh_focus.silhouette_pixels, half_px,
            "discarded transparent mesh texels must NOT increment focus.silhouette_pixels (expected {half_px}, got {})",
            mesh_focus.silhouette_pixels
        );
        assert_eq!(mesh_focus.background_pixels, half_px);

        // 2. AlphaMode::Mask SpriteCardInstance covering the entire 64x64 viewport.
        let mut sprite_frame = make_test_ortho_frame(
            Vec::new(),
            [0.0, 0.0, 0.0, 1.0],
            DebugView::Final,
            WorldProfile::Pure2D,
        );
        sprite_frame.sprite_cards.push(SpriteCardInstance {
            sort_id: 1,
            entity_id: Some(focus_id),
            world_transform: GlobalTransform3D::IDENTITY,
            prev_world_transform: GlobalTransform3D::IDENTITY,
            size: [2.0, 2.0],
            pivot: [0.5, 0.5],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            albedo_texture: half_alpha_tex,
            tint: [1.0, 1.0, 1.0, 1.0],
            alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
            billboard: BillboardMode::None,
            pixel_perfect: true,
            ..SpriteCardInstance::default()
        });
        let (_, sprite_report) = pipeline
            .render_offscreen_with_lighting_audit(
                &dev,
                &registry,
                &sprite_frame,
                &target,
                &audit_req,
            )
            .expect("masked sprite audit");
        assert_eq!(
            sprite_report.overdraw.covered_pixels, half_px,
            "discarded transparent sprite texels must NOT increment stencil overdraw (expected {half_px}, got {})",
            sprite_report.overdraw.covered_pixels
        );
        assert_eq!(sprite_report.overdraw.total_stencil_writes, half_px);
        assert!((sprite_report.overdraw.overdraw_ratio - 0.5).abs() < 1e-4);
        let sprite_focus = sprite_report.focus.as_ref().expect("sprite focus metrics");
        assert!(!sprite_focus.occluded_or_absent);
        assert_eq!(
            sprite_focus.silhouette_pixels, half_px,
            "discarded transparent sprite texels must NOT increment focus.silhouette_pixels (expected {half_px}, got {})",
            sprite_focus.silhouette_pixels
        );
        assert_eq!(sprite_focus.background_pixels, half_px);

        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error: {validation_err:?}"
        );
    }
}
