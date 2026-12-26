//! Deterministic architectural frame counters and budget gates for `tethys-render`.
//!
//! `FrameCounters` deliberately contains zero wall-clock timing fields so architectural
//! regressions (draw calls, triangle amplification, pass culling, and transient VRAM aliasing)
//! remain bit-for-bit reproducible across hardware tiers and CI runners.

use serde::{Deserialize, Serialize};
use tethys_core::math::canonicalize_zero_f32;

use crate::error::{RenderError, RenderResult};

/// Deterministic per-frame architectural counters emitted by render-graph compilation and RHI
/// submission.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameCounters {
    /// Total GPU draw commands recorded during the frame.
    pub draw_calls: u64,
    /// Total rasterized triangle primitives submitted (`(vertices_or_indices / 3) * instances`).
    pub triangles: u64,
    /// Total estimated active VRAM footprint in bytes (`persistent_vram_bytes + transient_vram_aliased_bytes`).
    pub vram_estimate_bytes: u64,
    /// Physical transient VRAM bytes allocated after render-graph lifetime aliasing.
    pub transient_vram_aliased_bytes: u64,
    /// Sum of logical transient resource byte sizes prior to render-graph aliasing.
    pub transient_vram_unaliased_bytes: u64,
    /// Estimated byte footprint of imported/persistent external GPU resources.
    pub persistent_vram_bytes: u64,
    /// Number of render-graph passes executed after dead-pass culling.
    pub executed_passes: u32,
    /// Number of render-graph passes eliminated by dead-pass culling.
    pub culled_passes: u32,
    /// Number of physical transient resource pool slots shared across aliased virtual resources.
    pub aliased_resource_slots: u32,
    /// Optional shaded-pixel-to-viewport overdraw ratio (`None` when overdraw auditing is inactive).
    pub overdraw_ratio: Option<f32>,
    /// Optional diagnostic count of per-cluster punctual-light saturation events (`> 64` lights in a cluster).
    ///
    /// Always `None` during normal non-blocking frame execution (never populated by per-frame
    /// synchronous `map_async` + `device.poll(Maintain::Wait)`), and populated only when an
    /// explicit opt-in diagnostic readback is requested.
    pub cluster_light_overflows: Option<u32>,
}

impl FrameCounters {
    /// Records a non-indexed triangle-list draw call (`vertex_count`, `instance_count`) using
    /// saturating arithmetic.
    #[inline]
    pub fn record_draw(&mut self, vertex_count: u32, instance_count: u32) {
        self.draw_calls = self.draw_calls.saturating_add(1);
        let tris_per_instance = u64::from(vertex_count) / 3;
        let submitted_tris = tris_per_instance.saturating_mul(u64::from(instance_count));
        self.triangles = self.triangles.saturating_add(submitted_tris);
    }

    /// Records an indexed triangle-list draw call (`index_count`, `instance_count`) using
    /// saturating arithmetic.
    #[inline]
    pub fn record_indexed_draw(&mut self, index_count: u32, instance_count: u32) {
        self.draw_calls = self.draw_calls.saturating_add(1);
        let tris_per_instance = u64::from(index_count) / 3;
        let submitted_tris = tris_per_instance.saturating_mul(u64::from(instance_count));
        self.triangles = self.triangles.saturating_add(submitted_tris);
    }

    /// Sets the optional frame overdraw ratio, canonicalizing `-0.0` to `+0.0` and rejecting
    /// non-finite values (`NaN`, `+Inf`, `-Inf`).
    #[inline]
    pub fn set_overdraw_ratio(&mut self, ratio: Option<f32>) {
        match ratio {
            Some(value) if value.is_finite() => {
                self.overdraw_ratio = Some(canonicalize_zero_f32(value));
            }
            Some(_) => {
                if self
                    .overdraw_ratio
                    .is_some_and(|existing| !existing.is_finite())
                {
                    self.overdraw_ratio = None;
                }
            }
            None => {
                self.overdraw_ratio = None;
            }
        }
    }

    /// Sets the optional opt-in cluster light overflow count (`None` during normal non-blocking frames).
    #[inline]
    pub fn set_cluster_light_overflows(&mut self, overflows: Option<u32>) {
        self.cluster_light_overflows = overflows;
    }

    /// Recomputes [`Self::vram_estimate_bytes`] as
    /// `persistent_vram_bytes.saturating_add(transient_vram_aliased_bytes)`.
    #[inline]
    pub fn recompute_vram_total(&mut self) {
        self.vram_estimate_bytes = self
            .persistent_vram_bytes
            .saturating_add(self.transient_vram_aliased_bytes);
    }

    /// Accumulates counters from `other` into `self` using saturating integer addition and
    /// canonicalized finite overdraw summation.
    pub fn merge(&mut self, other: &Self) {
        self.draw_calls = self.draw_calls.saturating_add(other.draw_calls);
        self.triangles = self.triangles.saturating_add(other.triangles);
        self.vram_estimate_bytes = self
            .vram_estimate_bytes
            .saturating_add(other.vram_estimate_bytes);
        self.transient_vram_aliased_bytes = self
            .transient_vram_aliased_bytes
            .saturating_add(other.transient_vram_aliased_bytes);
        self.transient_vram_unaliased_bytes = self
            .transient_vram_unaliased_bytes
            .saturating_add(other.transient_vram_unaliased_bytes);
        self.persistent_vram_bytes = self
            .persistent_vram_bytes
            .saturating_add(other.persistent_vram_bytes);
        self.executed_passes = self.executed_passes.saturating_add(other.executed_passes);
        self.culled_passes = self.culled_passes.saturating_add(other.culled_passes);
        self.aliased_resource_slots = self
            .aliased_resource_slots
            .saturating_add(other.aliased_resource_slots);

        let lhs = self.overdraw_ratio.filter(|v| v.is_finite());
        let rhs = other.overdraw_ratio.filter(|v| v.is_finite());
        self.overdraw_ratio = match (lhs, rhs) {
            (Some(a), Some(b)) => {
                let sum = a + b;
                sum.is_finite().then(|| canonicalize_zero_f32(sum))
            }
            (Some(a), None) => Some(canonicalize_zero_f32(a)),
            (None, Some(b)) => Some(canonicalize_zero_f32(b)),
            (None, None) => None,
        };

        self.cluster_light_overflows =
            match (self.cluster_light_overflows, other.cluster_light_overflows) {
                (Some(a), Some(b)) => Some(a.saturating_add(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
    }
}

/// Declarative per-frame architectural budget verified deterministically against [`FrameCounters`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameBudget {
    /// Maximum allowed draw calls per frame, if bounded.
    pub max_draw_calls: Option<u64>,
    /// Maximum allowed triangles per frame, if bounded.
    pub max_triangles: Option<u64>,
    /// Maximum allowed estimated VRAM footprint in bytes, if bounded.
    pub max_vram_estimate_bytes: Option<u64>,
    /// Maximum allowed shaded-pixel-to-viewport overdraw ratio, if bounded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_overdraw_ratio: Option<f32>,
}

impl FrameBudget {
    /// Constructs an unbounded [`FrameBudget`] with all limits set to `None`.
    #[inline]
    pub const fn unbounded() -> Self {
        Self {
            max_draw_calls: None,
            max_triangles: None,
            max_vram_estimate_bytes: None,
            max_overdraw_ratio: None,
        }
    }

    /// Sets the maximum allowed draw calls per frame.
    #[inline]
    pub const fn with_max_draw_calls(mut self, max_draw_calls: u64) -> Self {
        self.max_draw_calls = Some(max_draw_calls);
        self
    }

    /// Sets the maximum allowed triangles per frame.
    #[inline]
    pub const fn with_max_triangles(mut self, max_triangles: u64) -> Self {
        self.max_triangles = Some(max_triangles);
        self
    }

    /// Sets the maximum allowed estimated VRAM bytes per frame.
    #[inline]
    pub const fn with_max_vram_estimate_bytes(mut self, max_vram_estimate_bytes: u64) -> Self {
        self.max_vram_estimate_bytes = Some(max_vram_estimate_bytes);
        self
    }

    /// Sets the maximum allowed estimated VRAM footprint in MiB (`max_vram_mb * 1024 * 1024` bytes,
    /// clamping negative/NaN values to `0` and saturating at `u64::MAX`).
    #[inline]
    pub fn with_max_vram_estimate_mb(mut self, max_vram_mb: f64) -> Self {
        let bytes = if !max_vram_mb.is_finite() {
            if max_vram_mb.is_sign_positive() && max_vram_mb.is_infinite() {
                u64::MAX
            } else {
                0
            }
        } else if max_vram_mb <= 0.0 {
            0
        } else {
            (max_vram_mb * (1024.0 * 1024.0)).round() as u64
        };
        self.max_vram_estimate_bytes = Some(bytes);
        self
    }

    /// Sets the maximum allowed shaded-pixel-to-viewport overdraw ratio, canonicalizing `-0.0` to
    /// `+0.0` while preserving non-finite or negative values for validation in [`Self::check`].
    #[inline]
    pub fn with_max_overdraw_ratio(mut self, max_overdraw_ratio: f32) -> Self {
        self.max_overdraw_ratio = Some(if max_overdraw_ratio.is_finite() {
            canonicalize_zero_f32(max_overdraw_ratio)
        } else {
            max_overdraw_ratio
        });
        self
    }

    /// Validates `counters` against all configured limits, returning
    /// [`crate::error::RenderErrorCode::ErrRenderInvalidResourceDesc`] if `max_overdraw_ratio` is
    /// non-finite or `< 0.0`, or [`crate::error::RenderErrorCode::ErrRenderBudgetExceeded`] on the
    /// first exceeded (or unmeasured required) metric.
    pub fn check(&self, counters: &FrameCounters) -> RenderResult<()> {
        if let Some(limit) = self.max_draw_calls
            && counters.draw_calls > limit
        {
            return Err(RenderError::budget_exceeded(
                "draw_calls",
                counters.draw_calls,
                limit,
            ));
        }
        if let Some(limit) = self.max_triangles
            && counters.triangles > limit
        {
            return Err(RenderError::budget_exceeded(
                "triangles",
                counters.triangles,
                limit,
            ));
        }
        if let Some(limit) = self.max_vram_estimate_bytes
            && counters.vram_estimate_bytes > limit
        {
            return Err(RenderError::budget_exceeded(
                "vram_estimate_bytes",
                counters.vram_estimate_bytes,
                limit,
            ));
        }
        if let Some(limit) = self.max_overdraw_ratio {
            if !limit.is_finite() || limit < 0.0 {
                return Err(RenderError::invalid_resource_desc(format!(
                    "FrameBudget::max_overdraw_ratio must be finite and >= 0.0, got {limit}"
                )));
            }
            match counters.overdraw_ratio {
                None => {
                    return Err(RenderError::budget_exceeded_detail(
                        "overdraw_ratio",
                        format!("overdraw_ratio was not measured (None), required <= {limit:.4}"),
                    ));
                }
                Some(observed) if !observed.is_finite() => {
                    return Err(RenderError::budget_exceeded_detail(
                        "overdraw_ratio",
                        format!(
                            "observed overdraw_ratio is non-finite ({observed}), required <= {limit:.4}"
                        ),
                    ));
                }
                Some(observed) if observed > limit => {
                    return Err(RenderError::budget_exceeded_f32(
                        "overdraw_ratio",
                        observed,
                        limit,
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderErrorCode;

    #[test]
    fn record_draw_and_indexed_draw_accumulate_triangles_and_saturate() {
        let mut counters = FrameCounters::default();
        counters.record_draw(6, 4); // 2 tris * 4 instances = 8
        counters.record_indexed_draw(36, 10); // 12 tris * 10 instances = 120
        counters.record_draw(2, 100); // < 3 vertices -> 0 tris, still 1 draw call

        assert_eq!(counters.draw_calls, 3);
        assert_eq!(counters.triangles, 128);

        let mut max_counters = FrameCounters {
            draw_calls: u64::MAX,
            triangles: u64::MAX - 1,
            ..FrameCounters::default()
        };
        max_counters.record_indexed_draw(300, 100);
        assert_eq!(max_counters.draw_calls, u64::MAX);
        assert_eq!(max_counters.triangles, u64::MAX);
    }

    #[test]
    fn set_overdraw_ratio_canonicalizes_negative_zero_and_rejects_non_finite() {
        let mut counters = FrameCounters::default();
        counters.set_overdraw_ratio(Some(-0.0));
        let bits = counters
            .overdraw_ratio
            .expect("zero ratio must be stored")
            .to_bits();
        assert_eq!(bits, 0.0_f32.to_bits());

        let mut fresh = FrameCounters::default();
        fresh.set_overdraw_ratio(Some(f32::NAN));
        assert_eq!(fresh.overdraw_ratio, None);
        fresh.set_overdraw_ratio(Some(f32::INFINITY));
        assert_eq!(fresh.overdraw_ratio, None);
        fresh.set_overdraw_ratio(Some(f32::NEG_INFINITY));
        assert_eq!(fresh.overdraw_ratio, None);

        counters.set_overdraw_ratio(Some(1.75));
        counters.set_overdraw_ratio(Some(f32::NAN));
        assert_eq!(counters.overdraw_ratio, Some(1.75));

        counters.set_overdraw_ratio(None);
        assert_eq!(counters.overdraw_ratio, None);
    }

    #[test]
    fn recompute_vram_and_merge_counters() {
        let mut pass_a = FrameCounters {
            persistent_vram_bytes: 4_096,
            transient_vram_aliased_bytes: 2_048,
            transient_vram_unaliased_bytes: 6_144,
            executed_passes: 3,
            culled_passes: 1,
            aliased_resource_slots: 2,
            ..FrameCounters::default()
        };
        pass_a.record_draw(9, 2); // 6 tris
        pass_a.set_overdraw_ratio(Some(1.25));
        pass_a.recompute_vram_total();
        assert_eq!(pass_a.vram_estimate_bytes, 6_144);

        let mut pass_b = FrameCounters {
            persistent_vram_bytes: 1_024,
            transient_vram_aliased_bytes: 512,
            transient_vram_unaliased_bytes: 512,
            executed_passes: 2,
            culled_passes: 0,
            aliased_resource_slots: 1,
            ..FrameCounters::default()
        };
        pass_b.record_indexed_draw(12, 3); // 12 tris
        pass_b.set_overdraw_ratio(Some(0.75));
        pass_b.recompute_vram_total();

        pass_a.merge(&pass_b);
        assert_eq!(pass_a.draw_calls, 2);
        assert_eq!(pass_a.triangles, 18);
        assert_eq!(pass_a.persistent_vram_bytes, 5_120);
        assert_eq!(pass_a.transient_vram_aliased_bytes, 2_560);
        assert_eq!(pass_a.transient_vram_unaliased_bytes, 6_656);
        assert_eq!(pass_a.vram_estimate_bytes, 7_680);
        assert_eq!(pass_a.executed_passes, 5);
        assert_eq!(pass_a.culled_passes, 1);
        assert_eq!(pass_a.aliased_resource_slots, 3);
        assert_eq!(pass_a.overdraw_ratio, Some(2.0));
        assert_eq!(pass_a.cluster_light_overflows, None);

        pass_a.set_cluster_light_overflows(Some(3));
        pass_b.set_cluster_light_overflows(Some(5));
        pass_a.merge(&pass_b);
        assert_eq!(pass_a.cluster_light_overflows, Some(8));
    }

    #[test]
    fn frame_budget_enforces_limits_with_err_render_budget_exceeded() {
        let mut counters = FrameCounters {
            draw_calls: 100,
            triangles: 50_000,
            persistent_vram_bytes: 32 * 1024 * 1024,
            transient_vram_aliased_bytes: 16 * 1024 * 1024,
            ..FrameCounters::default()
        };
        counters.recompute_vram_total();

        let exact_budget = FrameBudget::unbounded()
            .with_max_draw_calls(100)
            .with_max_triangles(50_000)
            .with_max_vram_estimate_bytes(48 * 1024 * 1024);
        exact_budget
            .check(&counters)
            .expect("exact boundary values must pass");

        let tight_draws = exact_budget.with_max_draw_calls(99);
        let err = tight_draws.check(&counters).unwrap_err();
        assert_eq!(err.error_code(), RenderErrorCode::ErrRenderBudgetExceeded);
        assert_eq!(err.code(), "ERR_RENDER_BUDGET_EXCEEDED");

        let tight_tris = exact_budget.with_max_triangles(49_999);
        assert_eq!(
            tight_tris.check(&counters).unwrap_err().error_code(),
            RenderErrorCode::ErrRenderBudgetExceeded
        );

        let tight_vram = exact_budget.with_max_vram_estimate_bytes(48 * 1024 * 1024 - 1);
        assert_eq!(
            tight_vram.check(&counters).unwrap_err().error_code(),
            RenderErrorCode::ErrRenderBudgetExceeded
        );
    }

    #[test]
    fn frame_budget_max_overdraw_ratio_and_vram_mb_enforcement() {
        let mut counters = FrameCounters::default();
        counters.set_overdraw_ratio(Some(2.25));

        // Exact boundary passes.
        FrameBudget::unbounded()
            .with_max_overdraw_ratio(2.25)
            .check(&counters)
            .expect("exact overdraw boundary must pass");

        // Above limit fails with ERR_RENDER_BUDGET_EXCEEDED.
        let err = FrameBudget::unbounded()
            .with_max_overdraw_ratio(2.0)
            .check(&counters)
            .unwrap_err();
        assert_eq!(err.error_code(), RenderErrorCode::ErrRenderBudgetExceeded);
        assert_eq!(err.code(), "ERR_RENDER_BUDGET_EXCEEDED");

        // Missing overdraw measurement (None) must NEVER silently pass when limit is configured.
        let unmeasured = FrameCounters::default();
        let missing_err = FrameBudget::unbounded()
            .with_max_overdraw_ratio(4.0)
            .check(&unmeasured)
            .unwrap_err();
        assert_eq!(
            missing_err.error_code(),
            RenderErrorCode::ErrRenderBudgetExceeded
        );

        // Non-finite or negative limits are rejected with ERR_RENDER_INVALID_RESOURCE_DESC.
        for bad_limit in [-0.1_f32, -10.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad_err = FrameBudget::unbounded()
                .with_max_overdraw_ratio(bad_limit)
                .check(&counters)
                .unwrap_err();
            assert_eq!(
                bad_err.error_code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc,
                "bad limit {bad_limit} must fail with ErrRenderInvalidResourceDesc"
            );
        }

        // Canonicalize -0.0 limit.
        let zero_budget = FrameBudget::unbounded().with_max_overdraw_ratio(-0.0);
        assert_eq!(
            zero_budget.max_overdraw_ratio.unwrap().to_bits(),
            0.0_f32.to_bits()
        );
        let mut zero_counters = FrameCounters::default();
        zero_counters.set_overdraw_ratio(Some(0.0));
        zero_budget
            .check(&zero_counters)
            .expect("0.0 <= 0.0 must pass");

        // with_max_vram_estimate_mb conversion helper.
        let mb_budget = FrameBudget::unbounded().with_max_vram_estimate_mb(64.5);
        assert_eq!(
            mb_budget.max_vram_estimate_bytes,
            Some((64.5 * 1024.0 * 1024.0) as u64)
        );
    }
}
