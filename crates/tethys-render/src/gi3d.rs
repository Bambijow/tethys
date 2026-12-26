//! Pure-Rust 3D Global Illumination (GI3D) configuration contracts, transform-aware cache keys,
//! and Rapier-guided 3D irradiance probe lattice placement (`tethys-render`).
//!
//! This module is strictly deterministic (`BTreeMap`, canonicalized `-0.0 -> +0.0`), zero-`unsafe`,
//! `wasm32-unknown-unknown`-safe, and has zero GPU dependencies. It consumes [`StaticColliderSet3D`]
//! strictly read-only from the Simulation Plane to place and validate 3D GI probes with exact
//! closed/open `TriMesh` inside/outside disambiguation and a hard final verification gate that
//! mathematically guarantees zero active probes remain trapped inside any non-sensor static
//! collider.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tethys_core::math::{Mat3, Quat, Vec3, canonicalize_zero_f32};
use tethys_core::{StateHash, StateHasher};
use tethys_sim::{StaticColliderSet3D, WorldProfile};

use crate::error::{RenderError, RenderResult};
use crate::resource::RenderProfile;
use crate::screenshot::DebugView;

/// Default minimum Euclidean clearance (`0.10 m`) between any active 3D GI probe and every
/// non-sensor static collider surface.
pub const GI3D_MIN_PROBE_CLEARANCE_M: f32 = 0.10;

/// Default world-space spacing (`2.0 m`) between adjacent 3D GI probes along each axis.
pub const GI3D_DEFAULT_PROBE_SPACING_M: f32 = 2.0;

/// Minimum allowed world-space spacing (`0.25 m`) between adjacent 3D GI probes.
pub const GI3D_MIN_PROBE_SPACING_M: f32 = 0.25;

/// Maximum allowed world-space spacing (`16.0 m`) between adjacent 3D GI probes.
pub const GI3D_MAX_PROBE_SPACING_M: f32 = 16.0;

/// Maximum probe lattice resolution per axis (`16`).
pub const GI3D_MAX_PROBES_PER_AXIS: u32 = 16;

/// Maximum total probes in a single [`Gi3dProbeGrid`] (`1024`).
pub const GI3D_MAX_TOTAL_PROBES: usize = 1024;

/// Default maximum SDF/probe ray trace distance (`12.0 m`).
pub const GI3D_DEFAULT_MAX_TRACE_DISTANCE_M: f32 = 12.0;

/// Default world-space surface-normal shading bias (`0.12 m`) when sampling 3D GI probes.
pub const GI3D_DEFAULT_NORMAL_BIAS_M: f32 = 0.12;

/// Default temporal irradiance hysteresis blend factor (`0.20`; `1.0` gives instant deterministic
/// single-frame convergence for tests and screenshots).
pub const GI3D_DEFAULT_HYSTERESIS_ALPHA: f32 = 0.20;

const MAX_PUSH_ITERATIONS: usize = 6;
const CLEARANCE_PUSH_MARGIN_M: f32 = 1.0e-3;
const VERTEX_QUANTIZATION_SCALE: f32 = 1.0e4;

/// Activation policy for 3D SDF + irradiance probe global illumination.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Gi3dMode {
    /// Active automatically on [`WorldProfile::Full3D`] when `render_profile != RenderProfile::WebLite`
    /// and `debug_view` is [`DebugView::Final`] or [`DebugView::GiProbes`].
    #[default]
    Auto3D,
    /// Active across world profiles when `render_profile != RenderProfile::WebLite` and `debug_view`
    /// is [`DebugView::Final`] or [`DebugView::GiProbes`].
    Enabled,
    /// Unconditionally disabled.
    Disabled,
}

impl Gi3dMode {
    /// Returns `true` when 3D GI should execute for the given `world_profile`, `render_profile`,
    /// and `debug_view`.
    ///
    /// Strictly returns `false` on [`RenderProfile::WebLite`] and on debug views other than
    /// [`DebugView::Final`] and [`DebugView::GiProbes`].
    #[inline]
    pub const fn is_active(
        self,
        world_profile: WorldProfile,
        render_profile: RenderProfile,
        debug_view: DebugView,
    ) -> bool {
        if matches!(render_profile, RenderProfile::WebLite) {
            return false;
        }
        if !matches!(debug_view, DebugView::Final | DebugView::GiProbes) {
            return false;
        }
        match self {
            Self::Auto3D => matches!(world_profile, WorldProfile::Full3D),
            Self::Enabled => true,
            Self::Disabled => false,
        }
    }
}

/// Validated configuration for 3D SDF + irradiance probe global illumination.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gi3dConfig {
    /// Activation policy (`Auto3D` default).
    pub mode: Gi3dMode,
    /// Indirect diffuse GI intensity multiplier in `[0.0, 8.0]` (`1.0` default).
    pub gi_intensity: f32,
    /// SDF ambient occlusion attenuation strength in `[0.0, 1.0]` (`0.65` default).
    pub sdf_ao_strength: f32,
    /// Maximum ray trace distance in meters in `[1.0, 64.0]` (`12.0` default).
    pub max_trace_distance_m: f32,
    /// Surface-normal shading bias in meters in `[0.0, 1.0]` (`0.12` default).
    pub normal_bias_m: f32,
    /// Temporal accumulation blend factor in `(0.0, 1.0]` (`0.20` default; `1.0` = instant
    /// single-frame convergence).
    pub temporal_hysteresis: f32,
    /// Minimum probe-to-wall clearance in meters in `[0.02, 1.0]` (`0.10` default).
    pub probe_clearance_m: f32,
    /// Target probe grid spacing in meters in `[0.25, 16.0]` (`2.0` default).
    pub probe_spacing_m: f32,
    /// Number of hemisphere rays traced per probe update in `8..=64` (`24` default).
    pub rays_per_probe: u32,
    /// Maximum SDF sphere-trace step iterations per ray in `4..=32` (`16` default).
    pub sdf_step_limit: u32,
}

impl Default for Gi3dConfig {
    fn default() -> Self {
        Self {
            mode: Gi3dMode::Auto3D,
            gi_intensity: 1.0,
            sdf_ao_strength: 0.65,
            max_trace_distance_m: GI3D_DEFAULT_MAX_TRACE_DISTANCE_M,
            normal_bias_m: GI3D_DEFAULT_NORMAL_BIAS_M,
            temporal_hysteresis: GI3D_DEFAULT_HYSTERESIS_ALPHA,
            probe_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            probe_spacing_m: GI3D_DEFAULT_PROBE_SPACING_M,
            rays_per_probe: 24,
            sdf_step_limit: 16,
        }
    }
}

impl Gi3dConfig {
    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0` on all floating-point fields.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        self.gi_intensity = canonicalize_zero_f32(self.gi_intensity);
        self.sdf_ao_strength = canonicalize_zero_f32(self.sdf_ao_strength);
        self.max_trace_distance_m = canonicalize_zero_f32(self.max_trace_distance_m);
        self.normal_bias_m = canonicalize_zero_f32(self.normal_bias_m);
        self.temporal_hysteresis = canonicalize_zero_f32(self.temporal_hysteresis);
        self.probe_clearance_m = canonicalize_zero_f32(self.probe_clearance_m);
        self.probe_spacing_m = canonicalize_zero_f32(self.probe_spacing_m);
        self
    }

    /// Validates all [`Gi3dConfig`] bounds and finiteness invariants.
    pub fn validate(&self) -> RenderResult<()> {
        if !self.gi_intensity.is_finite() || !(0.0..=8.0).contains(&self.gi_intensity) {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dConfig.gi_intensity must be finite in [0.0, 8.0], got {}",
                self.gi_intensity
            )));
        }
        if !self.sdf_ao_strength.is_finite() || !(0.0..=1.0).contains(&self.sdf_ao_strength) {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dConfig.sdf_ao_strength must be finite in [0.0, 1.0], got {}",
                self.sdf_ao_strength
            )));
        }
        if !self.max_trace_distance_m.is_finite()
            || !(1.0..=64.0).contains(&self.max_trace_distance_m)
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dConfig.max_trace_distance_m must be finite in [1.0, 64.0], got {}",
                self.max_trace_distance_m
            )));
        }
        if !self.normal_bias_m.is_finite() || !(0.0..=1.0).contains(&self.normal_bias_m) {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dConfig.normal_bias_m must be finite in [0.0, 1.0], got {}",
                self.normal_bias_m
            )));
        }
        if !self.temporal_hysteresis.is_finite()
            || self.temporal_hysteresis <= 0.0
            || self.temporal_hysteresis > 1.0
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dConfig.temporal_hysteresis must be finite in (0.0, 1.0], got {}",
                self.temporal_hysteresis
            )));
        }
        if !self.probe_clearance_m.is_finite() || !(0.02..=1.0).contains(&self.probe_clearance_m) {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dConfig.probe_clearance_m must be finite in [0.02, 1.0], got {}",
                self.probe_clearance_m
            )));
        }
        if !self.probe_spacing_m.is_finite()
            || !(GI3D_MIN_PROBE_SPACING_M..=GI3D_MAX_PROBE_SPACING_M)
                .contains(&self.probe_spacing_m)
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dConfig.probe_spacing_m must be finite in [{GI3D_MIN_PROBE_SPACING_M}, {GI3D_MAX_PROBE_SPACING_M}], got {}",
                self.probe_spacing_m
            )));
        }
        if !(8..=64).contains(&self.rays_per_probe) {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dConfig.rays_per_probe must be in [8..=64], got {}",
                self.rays_per_probe
            )));
        }
        if !(4..=32).contains(&self.sdf_step_limit) {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dConfig.sdf_step_limit must be in [4..=32], got {}",
                self.sdf_step_limit
            )));
        }
        Ok(())
    }

    /// Returns `true` when 3D GI should execute for `world_profile`, `render_profile`, and
    /// `debug_view`.
    #[inline]
    pub fn is_active(
        &self,
        world_profile: WorldProfile,
        render_profile: RenderProfile,
        debug_view: DebugView,
    ) -> bool {
        if !self.gi_intensity.is_finite() || !self.sdf_ao_strength.is_finite() {
            return false;
        }
        if debug_view == DebugView::Final && self.gi_intensity <= 0.0 && self.sdf_ao_strength <= 0.0
        {
            return false;
        }
        self.mode
            .is_active(world_profile, render_profile, debug_view)
    }
}

/// World-space lattice specification for a 3D GI probe volume.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gi3dProbeGridSpec {
    /// World-space corner `[x, y, z]` of probe `(0, 0, 0)`.
    pub origin: [f32; 3],
    /// Probe counts `[nx, ny, nz]` along each axis (each `1..=16`, product `<= 1024`).
    pub dims: [u32; 3],
    /// World-space probe spacing `[sx, sy, sz]` in meters (each in `[0.25, 16.0]`).
    pub spacing: [f32; 3],
    /// Minimum Euclidean wall clearance in meters (`0.10` default).
    pub min_clearance_m: f32,
    /// Maximum allowed outward push-out displacement from a probe's base lattice position in meters
    /// (default `0.75 * min(spacing)`).
    pub max_offset_m: f32,
}

impl Default for Gi3dProbeGridSpec {
    fn default() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
            dims: [1, 1, 1],
            spacing: [GI3D_DEFAULT_PROBE_SPACING_M; 3],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.75 * GI3D_DEFAULT_PROBE_SPACING_M,
        }
    }
}

impl Gi3dProbeGridSpec {
    /// Constructs a clean, bounded [`Gi3dProbeGridSpec`] covering `[bounds_min, bounds_max]` at
    /// approximately `target_spacing_m` while clamping dimensions to `<= GI3D_MAX_PROBES_PER_AXIS`
    /// and total probes to `<= GI3D_MAX_TOTAL_PROBES`.
    pub fn from_bounds(
        bounds_min: [f32; 3],
        bounds_max: [f32; 3],
        target_spacing_m: f32,
        clearance_m: f32,
    ) -> RenderResult<Self> {
        for axis in 0..3 {
            if !bounds_min[axis].is_finite() || !bounds_max[axis].is_finite() {
                return Err(RenderError::invalid_resource_desc(format!(
                    "Gi3dProbeGridSpec::from_bounds requires finite bounds on axis {axis}"
                )));
            }
            if bounds_min[axis] > bounds_max[axis] {
                return Err(RenderError::invalid_resource_desc(format!(
                    "Gi3dProbeGridSpec::from_bounds requires bounds_min[{axis}] ({}) <= bounds_max[{axis}] ({})",
                    bounds_min[axis], bounds_max[axis]
                )));
            }
        }
        if !target_spacing_m.is_finite()
            || !(GI3D_MIN_PROBE_SPACING_M..=GI3D_MAX_PROBE_SPACING_M).contains(&target_spacing_m)
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dProbeGridSpec target_spacing_m must be finite in [{GI3D_MIN_PROBE_SPACING_M}, {GI3D_MAX_PROBE_SPACING_M}], got {target_spacing_m}"
            )));
        }
        if !clearance_m.is_finite() || !(0.02..=1.0).contains(&clearance_m) {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dProbeGridSpec clearance_m must be finite in [0.02, 1.0], got {clearance_m}"
            )));
        }

        let mut ext = [0.0_f32; 3];
        let mut dims = [1_u32; 3];
        for axis in 0..3 {
            ext[axis] = (bounds_max[axis] - bounds_min[axis]).max(0.0);
            if ext[axis] <= 1.0e-4 {
                dims[axis] = 1;
            } else {
                let raw_steps = (ext[axis] / target_spacing_m).ceil();
                let count = if raw_steps.is_finite() && raw_steps >= 1.0 {
                    (raw_steps as u32).saturating_add(1)
                } else {
                    2
                };
                dims[axis] = count.clamp(2, GI3D_MAX_PROBES_PER_AXIS);
            }
        }

        while (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize) > GI3D_MAX_TOTAL_PROBES {
            let mut pick_axis = 0;
            for axis in 1..3 {
                if dims[axis] > dims[pick_axis]
                    || (dims[axis] == dims[pick_axis] && ext[axis] > ext[pick_axis])
                {
                    pick_axis = axis;
                }
            }
            if dims[pick_axis] <= 1 {
                break;
            }
            dims[pick_axis] -= 1;
        }

        let mut origin = [0.0_f32; 3];
        let mut spacing = [target_spacing_m; 3];
        for axis in 0..3 {
            let center = 0.5 * (bounds_min[axis] + bounds_max[axis]);
            if dims[axis] <= 1 {
                spacing[axis] = target_spacing_m;
                origin[axis] = center;
            } else {
                let step = (ext[axis] / ((dims[axis] - 1) as f32))
                    .clamp(GI3D_MIN_PROBE_SPACING_M, GI3D_MAX_PROBE_SPACING_M);
                spacing[axis] = step;
                let span = step * ((dims[axis] - 1) as f32);
                origin[axis] = center - 0.5 * span;
            }
        }

        let min_spacing = spacing[0].min(spacing[1]).min(spacing[2]);
        let spec = Self {
            origin,
            dims,
            spacing,
            min_clearance_m: clearance_m,
            max_offset_m: 0.75 * min_spacing,
        }
        .canonicalized();
        spec.validate()?;
        Ok(spec)
    }

    /// Returns a copy of `self` with `-0.0` canonicalized to `+0.0` on all floating-point fields.
    #[inline]
    pub fn canonicalized(mut self) -> Self {
        for axis in 0..3 {
            self.origin[axis] = canonicalize_zero_f32(self.origin[axis]);
            self.spacing[axis] = canonicalize_zero_f32(self.spacing[axis]);
        }
        self.min_clearance_m = canonicalize_zero_f32(self.min_clearance_m);
        self.max_offset_m = canonicalize_zero_f32(self.max_offset_m);
        self
    }

    /// Validates all [`Gi3dProbeGridSpec`] dimensions, spacing, clearance, and offset bounds.
    pub fn validate(&self) -> RenderResult<()> {
        for axis in 0..3 {
            if !self.origin[axis].is_finite() {
                return Err(RenderError::invalid_resource_desc(format!(
                    "Gi3dProbeGridSpec.origin[{axis}] must be finite, got {}",
                    self.origin[axis]
                )));
            }
            if self.dims[axis] == 0 || self.dims[axis] > GI3D_MAX_PROBES_PER_AXIS {
                return Err(RenderError::invalid_resource_desc(format!(
                    "Gi3dProbeGridSpec.dims[{axis}] must be in [1..={GI3D_MAX_PROBES_PER_AXIS}], got {}",
                    self.dims[axis]
                )));
            }
            if !self.spacing[axis].is_finite()
                || !(GI3D_MIN_PROBE_SPACING_M..=GI3D_MAX_PROBE_SPACING_M)
                    .contains(&self.spacing[axis])
            {
                return Err(RenderError::invalid_resource_desc(format!(
                    "Gi3dProbeGridSpec.spacing[{axis}] must be finite in [{GI3D_MIN_PROBE_SPACING_M}, {GI3D_MAX_PROBE_SPACING_M}], got {}",
                    self.spacing[axis]
                )));
            }
        }
        let total = (self.dims[0] as usize)
            .checked_mul(self.dims[1] as usize)
            .and_then(|v| v.checked_mul(self.dims[2] as usize))
            .ok_or_else(|| {
                RenderError::invalid_resource_desc("Gi3dProbeGridSpec total probe count overflowed")
            })?;
        if total > GI3D_MAX_TOTAL_PROBES {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dProbeGridSpec total probe count ({total}) exceeds GI3D_MAX_TOTAL_PROBES ({GI3D_MAX_TOTAL_PROBES})"
            )));
        }
        if !self.min_clearance_m.is_finite() || !(0.02..=1.0).contains(&self.min_clearance_m) {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dProbeGridSpec.min_clearance_m must be finite in [0.02, 1.0], got {}",
                self.min_clearance_m
            )));
        }
        if !self.max_offset_m.is_finite()
            || !(0.0..=GI3D_MAX_PROBE_SPACING_M).contains(&self.max_offset_m)
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "Gi3dProbeGridSpec.max_offset_m must be finite in [0.0, {GI3D_MAX_PROBE_SPACING_M}], got {}",
                self.max_offset_m
            )));
        }
        Ok(())
    }

    /// Returns the total number of probes `dims[0] * dims[1] * dims[2]`.
    #[inline]
    pub const fn total_probes(&self) -> usize {
        (self.dims[0] as usize) * (self.dims[1] as usize) * (self.dims[2] as usize)
    }

    /// Computes the canonical linear probe index `x + y * nx + z * nx * ny`.
    #[inline]
    pub const fn linear_index(&self, coord: [u32; 3]) -> usize {
        let nx = self.dims[0] as usize;
        let ny = self.dims[1] as usize;
        (coord[0] as usize) + (coord[1] as usize) * nx + (coord[2] as usize) * nx * ny
    }

    /// Computes the un-offset world-space lattice position for probe coordinate `coord`.
    #[inline]
    pub fn probe_base_position(&self, coord: [u32; 3]) -> [f32; 3] {
        [
            canonicalize_zero_f32(self.origin[0] + (coord[0] as f32) * self.spacing[0]),
            canonicalize_zero_f32(self.origin[1] + (coord[1] as f32) * self.spacing[1]),
            canonicalize_zero_f32(self.origin[2] + (coord[2] as f32) * self.spacing[2]),
        ]
    }

    /// Computes the canonical BLAKE3 digest of this grid specification.
    pub fn spec_hash(&self) -> StateHash {
        let clean = self.canonicalized();
        let mut hasher = StateHasher::new();
        hasher.update_bytes(b"tethys.render.gi3d_probe_grid_spec.v1");
        for &c in &clean.origin {
            hasher.update_f32_canonical(c);
        }
        for &d in &clean.dims {
            hasher.update_u32(d);
        }
        for &s in &clean.spacing {
            hasher.update_f32_canonical(s);
        }
        hasher.update_f32_canonical(clean.min_clearance_m);
        hasher.update_f32_canonical(clean.max_offset_m);
        hasher.finish()
    }
}

/// Transform- and geometry-aware deterministic cache key combining the static collider topology
/// digest and flattened non-sensor child geometry digest (every child shape variant, local-to-world
/// pose, primitive dimensions/radii, convex/trimesh vertex & index buffers, heightfield heights)
/// with the canonicalized [`Gi3dProbeGridSpec`] digest.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Gi3dProbeCacheKey {
    /// 32-byte BLAKE3 digest combining [`StaticColliderSet3D::topology_hash`] and the exact
    /// flattened non-sensor geometry digest (including `Compound` child shapes and custom shapes).
    pub topology_hash: StateHash,
    /// 32-byte BLAKE3 digest of the canonicalized [`Gi3dProbeGridSpec`].
    pub spec_hash: StateHash,
}

impl Gi3dProbeCacheKey {
    /// Computes the transform- and geometry-aware [`Gi3dProbeCacheKey`] for `(static_set, spec)`.
    #[inline]
    pub fn new(static_set: &StaticColliderSet3D, spec: &Gi3dProbeGridSpec) -> Self {
        Self {
            topology_hash: hash_static_set_geometry(static_set),
            spec_hash: spec.spec_hash(),
        }
    }
}

/// Single resolved 3D GI irradiance probe within a [`Gi3dProbeGrid`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gi3dProbe {
    /// Integer lattice coordinate `[x, y, z]`.
    pub grid_coord: [u32; 3],
    /// Un-offset world-space lattice position `[x, y, z]`.
    pub base_pos: [f32; 3],
    /// Final world-space probe position `[x, y, z]` after outward clearance push-out.
    pub resolved_pos: [f32; 3],
    /// `true` when the probe passed the final hard clearance verification gate and participates in
    /// irradiance gathering/sampling; `false` when trapped inside solid geometry.
    pub active: bool,
    /// Verified minimum Euclidean clearance in meters to the nearest non-sensor static collider
    /// surface (`f32::INFINITY` when `static_set` has zero non-sensor colliders; `0.0` if trapped
    /// inside solid geometry).
    pub min_clearance_m: f32,
    /// `true` when `resolved_pos` was displaced from `base_pos` during outward clearance push-out.
    pub was_offset: bool,
}

/// Placed, verified 3D GI irradiance probe lattice keyed by [`Gi3dProbeCacheKey`].
#[derive(Clone, Debug, PartialEq)]
pub struct Gi3dProbeGrid {
    /// Transform-aware cache key matching the static collider set and grid specification.
    pub cache_key: Gi3dProbeCacheKey,
    /// Canonicalized grid specification used to place [`Self::probes`].
    pub spec: Gi3dProbeGridSpec,
    /// Placed probes in canonical linear order `x + y * nx + z * nx * ny`.
    pub probes: Vec<Gi3dProbe>,
    /// Number of active probes (`active == true`).
    pub active_count: usize,
    /// Number of active probes that were displaced from their base lattice coordinates.
    pub offset_count: usize,
    /// Number of deactivated probes (`active == false`).
    pub inactive_count: usize,
}

impl Gi3dProbeGrid {
    /// Looks up a probe by its integer grid coordinate `[x, y, z]`.
    #[inline]
    pub fn probe_at(&self, coord: [u32; 3]) -> Option<&Gi3dProbe> {
        if coord[0] >= self.spec.dims[0]
            || coord[1] >= self.spec.dims[1]
            || coord[2] >= self.spec.dims[2]
        {
            return None;
        }
        self.probes.get(self.spec.linear_index(coord))
    }

    /// Returns `true` when this probe grid's cache key matches `key`.
    #[inline]
    pub fn matches_cache_key(&self, key: Gi3dProbeCacheKey) -> bool {
        self.cache_key == key
    }
}

/// Result of querying signed clearance from a world-space point to all non-sensor colliders in a
/// [`StaticColliderSet3D`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StaticClearanceSample {
    /// `true` when the point lies strictly inside any solid non-sensor static collider.
    pub is_inside: bool,
    /// Unsigned Euclidean distance in meters to the closest (or deepest-penetrated) non-sensor
    /// static collider surface (`f32::INFINITY` when there are no non-sensor static colliders).
    pub unsigned_distance_m: f32,
    /// Signed distance in meters (`-unsigned_distance_m` when `is_inside`, `+unsigned_distance_m`
    /// when outside, `f32::INFINITY` when empty).
    pub signed_distance_m: f32,
    /// World-space closest surface point on the controlling non-sensor static collider.
    pub closest_point: Option<[f32; 3]>,
    /// Unit world-space outward normal / push direction away from the controlling collider.
    pub outward_normal: Option<[f32; 3]>,
    /// Frozen-prefix index into [`StaticColliderSet3D::entries`] of the controlling collider.
    pub collider_index: Option<usize>,
}

impl StaticClearanceSample {
    const EMPTY: Self = Self {
        is_inside: false,
        unsigned_distance_m: f32::INFINITY,
        signed_distance_m: f32::INFINITY,
        closest_point: None,
        outward_normal: None,
        collider_index: None,
    };
}

// =============================================================================
// Internal Pure-Rust Exact Static Collider Geometry Engine
// =============================================================================

struct PreparedStaticSet {
    shapes: Vec<PreparedShape>,
}

struct PreparedShape {
    collider_index: usize,
    world_pos: Vec3,
    world_rot: Quat,
    inv_rot: Quat,
    world_aabb_min: Vec3,
    world_aabb_max: Vec3,
    unbounded_aabb: bool,
    kind: PreparedShapeKind,
}

struct ClosedTriMeshComponent {
    indices: Vec<[u32; 3]>,
    local_aabb_min: Vec3,
    local_aabb_max: Vec3,
}

enum PreparedShapeKind {
    Cuboid {
        half_extents: Vec3,
        border_radius: f32,
    },
    Ball {
        radius: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
    },
    Cylinder {
        half_height: f32,
        radius: f32,
        border_radius: f32,
    },
    Cone {
        half_height: f32,
        radius: f32,
        border_radius: f32,
    },
    HalfSpace {
        normal: Vec3,
    },
    Triangle {
        a: Vec3,
        b: Vec3,
        c: Vec3,
        border_radius: f32,
    },
    Segment {
        a: Vec3,
        b: Vec3,
    },
    ConvexPoly {
        triangles: Vec<[Vec3; 3]>,
        planes: Vec<(Vec3, Vec3)>,
        border_radius: f32,
    },
    TriMesh {
        vertices: Vec<Vec3>,
        indices: Vec<[u32; 3]>,
        closed_components: Vec<ClosedTriMeshComponent>,
    },
    LocalAabbFallback {
        local_center: Vec3,
        half_extents: Vec3,
    },
}

#[derive(Copy, Clone, Debug)]
struct LocalShapeQuery {
    is_inside: bool,
    unsigned_dist: f32,
    closest_local: Vec3,
    outward_local: Vec3,
}

#[inline]
fn normalize_quat_safe(q: [f32; 4]) -> Quat {
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if len_sq > 1.0e-24 && len_sq.is_finite() {
        let inv = 1.0 / len_sq.sqrt();
        Quat::from_xyzw(q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv)
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn canonical_vec3_array(v: Vec3) -> [f32; 3] {
    [
        canonicalize_zero_f32(v.x),
        canonicalize_zero_f32(v.y),
        canonicalize_zero_f32(v.z),
    ]
}

fn compute_rotated_local_aabb(
    world_pos: Vec3,
    world_rot: Quat,
    local_min: Vec3,
    local_max: Vec3,
) -> (Vec3, Vec3) {
    let local_center = 0.5 * (local_min + local_max);
    let local_ext = 0.5 * (local_max - local_min);
    let world_center = world_pos + world_rot * local_center;
    let rot_m = Mat3::from_quat(world_rot);
    let world_ext = rot_m.x_axis.abs() * local_ext.x
        + rot_m.y_axis.abs() * local_ext.y
        + rot_m.z_axis.abs() * local_ext.z;
    (world_center - world_ext, world_center + world_ext)
}

#[inline]
fn quantize_vertex(v: Vec3) -> [i64; 3] {
    [
        (v.x * VERTEX_QUANTIZATION_SCALE).round() as i64,
        (v.y * VERTEX_QUANTIZATION_SCALE).round() as i64,
        (v.z * VERTEX_QUANTIZATION_SCALE).round() as i64,
    ]
}

/// Computes the exact signed volume (`sum(dot(p0, p1.cross(p2))) / 6.0` in `f64`) of a closed
/// oriented triangle shell. Positive volume indicates outward winding; negative volume indicates
/// inward winding.
fn closed_component_signed_volume(vertices: &[Vec3], indices: &[[u32; 3]]) -> f64 {
    let mut sum = 0.0_f64;
    for &[i0, i1, i2] in indices {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            vertices.get(i0 as usize),
            vertices.get(i1 as usize),
            vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let x0 = f64::from(p0.x);
        let y0 = f64::from(p0.y);
        let z0 = f64::from(p0.z);
        let x1 = f64::from(p1.x);
        let y1 = f64::from(p1.y);
        let z1 = f64::from(p1.z);
        let x2 = f64::from(p2.x);
        let y2 = f64::from(p2.y);
        let z2 = f64::from(p2.z);
        let cx = y1 * z2 - z1 * y2;
        let cy = z1 * x2 - x1 * z2;
        let cz = x1 * y2 - y1 * x2;
        sum += x0 * cx + y0 * cy + z0 * cz;
    }
    sum / 6.0
}

/// Deterministically partitions welded triangles of a `TriMesh` into edge-connected components
/// (using `0.1 mm` quantized vertex welding, `BTreeMap`, and iterative DFS) and returns closed
/// oriented shells for signed-winding classification:
/// - Every undirected welded edge must have balanced opposite directed edges
///   (`forward_count == reverse_count >= 1`).
/// - All positive-volume (`vol > 0.0`, outward-wound) closed components are kept.
/// - Negative-volume (`vol < 0.0`, inward-wound) closed components are kept as cavity subtractors
///   only when enclosed by at least one positive-volume closed component; lone unenclosed
///   inward-wound room shells are dropped from the winding list (while remaining in the full
///   triangle list for surface-clearance distance queries).
fn partition_closed_trimesh_components(
    vertices: &[Vec3],
    indices: &[[u32; 3]],
) -> Vec<ClosedTriMeshComponent> {
    if vertices.len() < 4 || indices.len() < 4 {
        return Vec::new();
    }

    let mut canonical_map: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut vertex_to_canonical = Vec::with_capacity(vertices.len());
    let mut next_id = 0_u32;
    for &v in vertices {
        let q = quantize_vertex(v);
        let id = *canonical_map.entry(q).or_insert_with(|| {
            let assigned = next_id;
            next_id += 1;
            assigned
        });
        vertex_to_canonical.push(id);
    }

    struct ValidTri {
        raw: [u32; 3],
        canon: [u32; 3],
    }

    let mut valid_tris: Vec<ValidTri> = Vec::with_capacity(indices.len());
    let mut edge_to_tris: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();

    for &[i0, i1, i2] in indices {
        let (Some(&a), Some(&b), Some(&c)) = (
            vertices.get(i0 as usize),
            vertices.get(i1 as usize),
            vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let c0 = vertex_to_canonical[i0 as usize];
        let c1 = vertex_to_canonical[i1 as usize];
        let c2 = vertex_to_canonical[i2 as usize];
        if c0 == c1 || c1 == c2 || c2 == c0 {
            continue;
        }
        if (b - a).cross(c - a).length_squared() <= 1.0e-14 {
            continue;
        }
        let tri_idx = valid_tris.len();
        valid_tris.push(ValidTri {
            raw: [i0, i1, i2],
            canon: [c0, c1, c2],
        });
        for (u, v) in [(c0, c1), (c1, c2), (c2, c0)] {
            let edge = if u < v { (u, v) } else { (v, u) };
            edge_to_tris.entry(edge).or_default().push(tri_idx);
        }
    }

    if valid_tris.len() < 4 {
        return Vec::new();
    }

    let mut visited = vec![false; valid_tris.len()];
    let mut stack = Vec::new();
    let mut positive_components = Vec::new();
    let mut negative_components = Vec::new();

    for start in 0..valid_tris.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut comp_tris = Vec::new();

        while let Some(t_idx) = stack.pop() {
            comp_tris.push(t_idx);
            let [c0, c1, c2] = valid_tris[t_idx].canon;
            for (u, v) in [(c0, c1), (c1, c2), (c2, c0)] {
                let edge = if u < v { (u, v) } else { (v, u) };
                if let Some(neighbors) = edge_to_tris.get(&edge) {
                    for &n_idx in neighbors {
                        if !visited[n_idx] {
                            visited[n_idx] = true;
                            stack.push(n_idx);
                        }
                    }
                }
            }
        }

        if comp_tris.len() < 4 {
            continue;
        }

        // Check balanced directed edge incidence: every undirected edge must have
        // `forward_count == reverse_count && forward_count >= 1` (even total incidence >= 2).
        let mut dir_edge_counts: BTreeMap<(u32, u32), (u32, u32)> = BTreeMap::new();
        for &t_idx in &comp_tris {
            let [c0, c1, c2] = valid_tris[t_idx].canon;
            for (u, v) in [(c0, c1), (c1, c2), (c2, c0)] {
                if u < v {
                    dir_edge_counts.entry((u, v)).or_insert((0, 0)).0 += 1;
                } else {
                    dir_edge_counts.entry((v, u)).or_insert((0, 0)).1 += 1;
                }
            }
        }

        let is_closed = !dir_edge_counts.is_empty()
            && dir_edge_counts
                .values()
                .all(|&(fwd, rev)| fwd >= 1 && fwd == rev);
        if !is_closed {
            continue;
        }

        comp_tris.sort_unstable();
        let mut comp_indices = Vec::with_capacity(comp_tris.len());
        let mut lmin = Vec3::splat(f32::INFINITY);
        let mut lmax = Vec3::splat(f32::NEG_INFINITY);
        for t_idx in comp_tris {
            let tri = valid_tris[t_idx].raw;
            comp_indices.push(tri);
            for &vi in &tri {
                let v = vertices[vi as usize];
                lmin = lmin.min(v);
                lmax = lmax.max(v);
            }
        }
        let signed_vol = closed_component_signed_volume(vertices, &comp_indices);
        let comp = ClosedTriMeshComponent {
            indices: comp_indices,
            local_aabb_min: lmin,
            local_aabb_max: lmax,
        };
        if signed_vol > 0.0 {
            positive_components.push(comp);
        } else if signed_vol < 0.0 {
            negative_components.push(comp);
        }
    }

    if positive_components.is_empty() {
        return Vec::new();
    }

    // Retain inward-wound (negative-volume) shells ONLY when enclosed by at least one
    // outward-wound (positive-volume) shell (i.e. true interior cavities inside hollow walls).
    // Lone unenclosed inward room shells are dropped from winding so interior outward obstacles
    // (pillars/crates) still evaluate to +1 (INSIDE) instead of +1 - 1 = 0 (OUTSIDE).
    let mut kept_cavities = Vec::new();
    for neg in negative_components {
        let Some(&[i0, i1, i2]) = neg.indices.first() else {
            continue;
        };
        let rep_point =
            (vertices[i0 as usize] + vertices[i1 as usize] + vertices[i2 as usize]) / 3.0;
        if closed_trimesh_is_inside(rep_point, vertices, &positive_components) {
            kept_cavities.push(neg);
        }
    }

    positive_components.extend(kept_cavities);
    positive_components
}

fn prepare_convex_poly_from_trimesh(
    verts: Vec<Vec3>,
    indices: Vec<[u32; 3]>,
    border_radius: f32,
) -> (PreparedShapeKind, Vec3, Vec3) {
    let mut lmin = Vec3::splat(f32::INFINITY);
    let mut lmax = Vec3::splat(f32::NEG_INFINITY);
    let mut centroid = Vec3::ZERO;
    for &v in &verts {
        lmin = lmin.min(v);
        lmax = lmax.max(v);
        centroid += v;
    }
    if !verts.is_empty() {
        centroid /= verts.len() as f32;
    } else {
        lmin = Vec3::ZERO;
        lmax = Vec3::ZERO;
    }

    let mut triangles = Vec::with_capacity(indices.len());
    let mut planes = Vec::with_capacity(indices.len());
    for [i0, i1, i2] in indices {
        let (Some(&a), Some(&b), Some(&c)) = (
            verts.get(i0 as usize),
            verts.get(i1 as usize),
            verts.get(i2 as usize),
        ) else {
            continue;
        };
        let raw_n = (b - a).cross(c - a);
        let len_sq = raw_n.length_squared();
        if len_sq <= 1.0e-14 {
            continue;
        }
        let mut n = raw_n / len_sq.sqrt();
        if (centroid - a).dot(n) > 0.0 {
            n = -n;
        }
        triangles.push([a, b, c]);
        planes.push((a, n));
    }

    let pad = Vec3::splat(border_radius.max(0.0));
    (
        PreparedShapeKind::ConvexPoly {
            triangles,
            planes,
            border_radius: border_radius.max(0.0),
        },
        lmin - pad,
        lmax + pad,
    )
}

impl PreparedStaticSet {
    fn from_static_set(static_set: &StaticColliderSet3D) -> Self {
        let mut shapes = Vec::with_capacity(static_set.len());

        for (collider_index, entry) in static_set.entries().iter().enumerate() {
            if entry.is_sensor() {
                continue;
            }
            let root_pos = Vec3::from_array(entry.position);
            let root_rot = normalize_quat_safe(entry.rotation);

            // Flatten `Compound` hierarchies iteratively without needing a direct `rapier3d` dep.
            let mut stack = vec![(&entry.shape, root_pos, root_rot)];
            while let Some((shape, pos, rot)) = stack.pop() {
                if let Some(compound) = shape.as_compound() {
                    for (sub_iso, sub_shape) in compound.shapes().iter().rev() {
                        let sub_t = sub_iso.translation.vector;
                        let sub_q = sub_iso.rotation.coords;
                        let local_pos = Vec3::new(sub_t.x, sub_t.y, sub_t.z);
                        let local_rot = normalize_quat_safe([sub_q.x, sub_q.y, sub_q.z, sub_q.w]);
                        let child_pos = pos + rot * local_pos;
                        let child_rot = (rot * local_rot).normalize();
                        stack.push((sub_shape, child_pos, child_rot));
                    }
                    continue;
                }

                let inv_rot = rot.conjugate();
                let mut unbounded_aabb = false;

                let (kind, local_min, local_max) = if let Some(cuboid) = shape.as_cuboid() {
                    let h = Vec3::new(
                        cuboid.half_extents.x,
                        cuboid.half_extents.y,
                        cuboid.half_extents.z,
                    );
                    (
                        PreparedShapeKind::Cuboid {
                            half_extents: h,
                            border_radius: 0.0,
                        },
                        -h,
                        h,
                    )
                } else if let Some(rc) = shape.as_round_cuboid() {
                    let h = Vec3::new(
                        rc.inner_shape.half_extents.x,
                        rc.inner_shape.half_extents.y,
                        rc.inner_shape.half_extents.z,
                    );
                    let r = rc.border_radius.max(0.0);
                    let pad = h + Vec3::splat(r);
                    (
                        PreparedShapeKind::Cuboid {
                            half_extents: h,
                            border_radius: r,
                        },
                        -pad,
                        pad,
                    )
                } else if let Some(ball) = shape.as_ball() {
                    let r = ball.radius.max(0.0);
                    let ext = Vec3::splat(r);
                    (PreparedShapeKind::Ball { radius: r }, -ext, ext)
                } else if let Some(cap) = shape.as_capsule() {
                    let a = Vec3::new(cap.segment.a.x, cap.segment.a.y, cap.segment.a.z);
                    let b = Vec3::new(cap.segment.b.x, cap.segment.b.y, cap.segment.b.z);
                    let r = cap.radius.max(0.0);
                    let lmin = a.min(b) - Vec3::splat(r);
                    let lmax = a.max(b) + Vec3::splat(r);
                    (PreparedShapeKind::Capsule { a, b, radius: r }, lmin, lmax)
                } else if let Some(cyl) = shape.as_cylinder() {
                    let hh = cyl.half_height.max(0.0);
                    let r = cyl.radius.max(0.0);
                    let ext = Vec3::new(r, hh, r);
                    (
                        PreparedShapeKind::Cylinder {
                            half_height: hh,
                            radius: r,
                            border_radius: 0.0,
                        },
                        -ext,
                        ext,
                    )
                } else if let Some(rcyl) = shape.as_round_cylinder() {
                    let hh = rcyl.inner_shape.half_height.max(0.0);
                    let r = rcyl.inner_shape.radius.max(0.0);
                    let br = rcyl.border_radius.max(0.0);
                    let ext = Vec3::new(r + br, hh + br, r + br);
                    (
                        PreparedShapeKind::Cylinder {
                            half_height: hh,
                            radius: r,
                            border_radius: br,
                        },
                        -ext,
                        ext,
                    )
                } else if let Some(cone) = shape.as_cone() {
                    let hh = cone.half_height.max(0.0);
                    let r = cone.radius.max(0.0);
                    let ext = Vec3::new(r, hh, r);
                    (
                        PreparedShapeKind::Cone {
                            half_height: hh,
                            radius: r,
                            border_radius: 0.0,
                        },
                        -ext,
                        ext,
                    )
                } else if let Some(rcone) = shape.as_round_cone() {
                    let hh = rcone.inner_shape.half_height.max(0.0);
                    let r = rcone.inner_shape.radius.max(0.0);
                    let br = rcone.border_radius.max(0.0);
                    let ext = Vec3::new(r + br, hh + br, r + br);
                    (
                        PreparedShapeKind::Cone {
                            half_height: hh,
                            radius: r,
                            border_radius: br,
                        },
                        -ext,
                        ext,
                    )
                } else if let Some(hs) = shape.as_halfspace() {
                    unbounded_aabb = true;
                    let n = Vec3::new(hs.normal.x, hs.normal.y, hs.normal.z).normalize_or_zero();
                    let n = if n.length_squared() > 1.0e-12 {
                        n
                    } else {
                        Vec3::Y
                    };
                    (
                        PreparedShapeKind::HalfSpace { normal: n },
                        Vec3::splat(f32::NEG_INFINITY),
                        Vec3::splat(f32::INFINITY),
                    )
                } else if let Some(tri) = shape.as_triangle() {
                    let a = Vec3::new(tri.a.x, tri.a.y, tri.a.z);
                    let b = Vec3::new(tri.b.x, tri.b.y, tri.b.z);
                    let c = Vec3::new(tri.c.x, tri.c.y, tri.c.z);
                    (
                        PreparedShapeKind::Triangle {
                            a,
                            b,
                            c,
                            border_radius: 0.0,
                        },
                        a.min(b).min(c),
                        a.max(b).max(c),
                    )
                } else if let Some(rtri) = shape.as_round_triangle() {
                    let a = Vec3::new(
                        rtri.inner_shape.a.x,
                        rtri.inner_shape.a.y,
                        rtri.inner_shape.a.z,
                    );
                    let b = Vec3::new(
                        rtri.inner_shape.b.x,
                        rtri.inner_shape.b.y,
                        rtri.inner_shape.b.z,
                    );
                    let c = Vec3::new(
                        rtri.inner_shape.c.x,
                        rtri.inner_shape.c.y,
                        rtri.inner_shape.c.z,
                    );
                    let br = rtri.border_radius.max(0.0);
                    let pad = Vec3::splat(br);
                    (
                        PreparedShapeKind::Triangle {
                            a,
                            b,
                            c,
                            border_radius: br,
                        },
                        a.min(b).min(c) - pad,
                        a.max(b).max(c) + pad,
                    )
                } else if let Some(seg) = shape.as_segment() {
                    let a = Vec3::new(seg.a.x, seg.a.y, seg.a.z);
                    let b = Vec3::new(seg.b.x, seg.b.y, seg.b.z);
                    (PreparedShapeKind::Segment { a, b }, a.min(b), a.max(b))
                } else if let Some(poly) = shape.as_convex_polyhedron() {
                    let (raw_v, raw_i) = poly.to_trimesh();
                    let verts: Vec<Vec3> = raw_v
                        .into_iter()
                        .map(|p| Vec3::new(p.x, p.y, p.z))
                        .collect();
                    prepare_convex_poly_from_trimesh(verts, raw_i, 0.0)
                } else if let Some(rpoly) = shape.as_round_convex_polyhedron() {
                    let (raw_v, raw_i) = rpoly.inner_shape.to_trimesh();
                    let verts: Vec<Vec3> = raw_v
                        .into_iter()
                        .map(|p| Vec3::new(p.x, p.y, p.z))
                        .collect();
                    prepare_convex_poly_from_trimesh(verts, raw_i, rpoly.border_radius)
                } else if let Some(hf) = shape.as_heightfield() {
                    let (raw_v, raw_i) = hf.to_trimesh();
                    let verts: Vec<Vec3> = raw_v
                        .into_iter()
                        .map(|p| Vec3::new(p.x, p.y, p.z))
                        .collect();
                    let mut lmin = Vec3::splat(f32::INFINITY);
                    let mut lmax = Vec3::splat(f32::NEG_INFINITY);
                    for &v in &verts {
                        lmin = lmin.min(v);
                        lmax = lmax.max(v);
                    }
                    if verts.is_empty() {
                        lmin = Vec3::ZERO;
                        lmax = Vec3::ZERO;
                    }
                    (
                        PreparedShapeKind::TriMesh {
                            vertices: verts,
                            indices: raw_i,
                            // HeightField is an open terrain surface (never a solid box).
                            closed_components: Vec::new(),
                        },
                        lmin,
                        lmax,
                    )
                } else if let Some(trimesh) = shape.as_trimesh() {
                    let verts: Vec<Vec3> = trimesh
                        .vertices()
                        .iter()
                        .map(|p| Vec3::new(p.x, p.y, p.z))
                        .collect();
                    let indices: Vec<[u32; 3]> = trimesh.indices().to_vec();
                    let mut lmin = Vec3::splat(f32::INFINITY);
                    let mut lmax = Vec3::splat(f32::NEG_INFINITY);
                    for &v in &verts {
                        lmin = lmin.min(v);
                        lmax = lmax.max(v);
                    }
                    if verts.is_empty() {
                        lmin = Vec3::ZERO;
                        lmax = Vec3::ZERO;
                    }
                    let closed_components = partition_closed_trimesh_components(&verts, &indices);
                    (
                        PreparedShapeKind::TriMesh {
                            vertices: verts,
                            indices,
                            closed_components,
                        },
                        lmin,
                        lmax,
                    )
                } else {
                    let local_aabb = shape.compute_local_aabb();
                    let lmin = Vec3::new(local_aabb.mins.x, local_aabb.mins.y, local_aabb.mins.z);
                    let lmax = Vec3::new(local_aabb.maxs.x, local_aabb.maxs.y, local_aabb.maxs.z);
                    let local_center = 0.5 * (lmin + lmax);
                    let half_extents = (0.5 * (lmax - lmin)).max(Vec3::splat(1.0e-4));
                    (
                        PreparedShapeKind::LocalAabbFallback {
                            local_center,
                            half_extents,
                        },
                        local_center - half_extents,
                        local_center + half_extents,
                    )
                };

                let (world_aabb_min, world_aabb_max) = if unbounded_aabb {
                    (Vec3::splat(f32::NEG_INFINITY), Vec3::splat(f32::INFINITY))
                } else {
                    compute_rotated_local_aabb(pos, rot, local_min, local_max)
                };

                shapes.push(PreparedShape {
                    collider_index,
                    world_pos: pos,
                    world_rot: rot,
                    inv_rot,
                    world_aabb_min,
                    world_aabb_max,
                    unbounded_aabb,
                    kind,
                });
            }
        }

        Self { shapes }
    }

    fn is_point_inside(&self, point: Vec3) -> bool {
        if !point.is_finite() {
            return false;
        }
        for shape in &self.shapes {
            if !shape.unbounded_aabb {
                let pad = Vec3::splat(1.0e-4);
                if point.x < shape.world_aabb_min.x - pad.x
                    || point.x > shape.world_aabb_max.x + pad.x
                    || point.y < shape.world_aabb_min.y - pad.y
                    || point.y > shape.world_aabb_max.y + pad.y
                    || point.z < shape.world_aabb_min.z - pad.z
                    || point.z > shape.world_aabb_max.z + pad.z
                {
                    continue;
                }
            }
            let p_local = shape.inv_rot * (point - shape.world_pos);
            if query_local_shape(&shape.kind, p_local).is_inside {
                return true;
            }
        }
        false
    }

    fn query_clearance(&self, point: Vec3) -> StaticClearanceSample {
        if !point.is_finite() || self.shapes.is_empty() {
            return StaticClearanceSample::EMPTY;
        }

        let mut best: Option<(StaticClearanceSample, f32)> = None;

        for shape in &self.shapes {
            // Conservative AABB distance cull when we already have a closer outside candidate.
            if !shape.unbounded_aabb
                && let Some((ref cur_best, cur_signed)) = best
                && !cur_best.is_inside
            {
                let aabb_dist_sq =
                    point_to_aabb_dist_sq(point, shape.world_aabb_min, shape.world_aabb_max);
                if aabb_dist_sq > (cur_signed + 1.0e-4) * (cur_signed + 1.0e-4) {
                    continue;
                }
            }

            let p_local = shape.inv_rot * (point - shape.world_pos);
            let local_q = query_local_shape(&shape.kind, p_local);
            let world_closest = shape.world_pos + shape.world_rot * local_q.closest_local;
            let raw_outward = shape.world_rot * local_q.outward_local;
            let world_outward = if raw_outward.length_squared() > 1.0e-12 {
                raw_outward.normalize()
            } else {
                Vec3::Y
            };
            let unsigned_d = canonicalize_zero_f32(local_q.unsigned_dist.max(0.0));
            let signed_d = if local_q.is_inside {
                canonicalize_zero_f32(-unsigned_d)
            } else {
                unsigned_d
            };

            let candidate = StaticClearanceSample {
                is_inside: local_q.is_inside,
                unsigned_distance_m: unsigned_d,
                signed_distance_m: signed_d,
                closest_point: Some(canonical_vec3_array(world_closest)),
                outward_normal: Some(canonical_vec3_array(world_outward)),
                collider_index: Some(shape.collider_index),
            };

            let replace = match best {
                None => true,
                Some((cur, cur_signed)) => {
                    if candidate.is_inside != cur.is_inside {
                        candidate.is_inside
                    } else if (signed_d - cur_signed).abs() > 1.0e-7 {
                        signed_d < cur_signed
                    } else {
                        candidate.collider_index < cur.collider_index
                    }
                }
            };

            if replace {
                best = Some((candidate, signed_d));
            }
        }

        best.map_or(StaticClearanceSample::EMPTY, |(sample, _)| sample)
    }
}

#[inline]
fn hash_vec3_canonical(hasher: &mut StateHasher, v: Vec3) {
    hasher.update_f32_canonical(v.x);
    hasher.update_f32_canonical(v.y);
    hasher.update_f32_canonical(v.z);
}

#[inline]
fn hash_quat_canonical(hasher: &mut StateHasher, q: Quat) {
    let mut comps = [
        canonicalize_zero_f32(q.x),
        canonicalize_zero_f32(q.y),
        canonicalize_zero_f32(q.z),
        canonicalize_zero_f32(q.w),
    ];
    // Canonicalize antipodal quaternion sign (q == -q).
    if let Some(&first_nz) = comps.iter().find(|&&c| c != 0.0)
        && first_nz < 0.0
    {
        for c in &mut comps {
            *c = canonicalize_zero_f32(-*c);
        }
    }
    for c in comps {
        hasher.update_f32_canonical(c);
    }
}

/// Computes a deterministic BLAKE3 digest combining [`StaticColliderSet3D::topology_hash`] with
/// every flattened non-sensor child shape's variant, local-to-world pose, primitive dimensions,
/// convex/trimesh vertex & index buffers, and heightfield heights so re-cooking a `Compound`
/// collider inside the same outer AABB always invalidates [`Gi3dProbeCacheKey`].
fn hash_static_set_geometry(static_set: &StaticColliderSet3D) -> StateHash {
    let mut hasher = StateHasher::new();
    hasher.update_bytes(b"tethys.render.gi3d_static_geometry.v1");
    hasher.update_bytes(static_set.topology_hash().as_bytes());

    for (collider_index, entry) in static_set.entries().iter().enumerate() {
        if entry.is_sensor() {
            continue;
        }
        hasher.update_u64(collider_index as u64);
        let root_pos = Vec3::from_array(entry.position);
        let root_rot = normalize_quat_safe(entry.rotation);

        let mut stack = vec![(&entry.shape, root_pos, root_rot)];
        while let Some((shape, pos, rot)) = stack.pop() {
            if let Some(compound) = shape.as_compound() {
                hasher.update_u8(0xC0);
                hasher.update_u64(compound.shapes().len() as u64);
                for (sub_iso, sub_shape) in compound.shapes().iter().rev() {
                    let sub_t = sub_iso.translation.vector;
                    let sub_q = sub_iso.rotation.coords;
                    let local_pos = Vec3::new(sub_t.x, sub_t.y, sub_t.z);
                    let local_rot = normalize_quat_safe([sub_q.x, sub_q.y, sub_q.z, sub_q.w]);
                    let child_pos = pos + rot * local_pos;
                    let child_rot = (rot * local_rot).normalize();
                    stack.push((sub_shape, child_pos, child_rot));
                }
                continue;
            }

            hash_vec3_canonical(&mut hasher, pos);
            hash_quat_canonical(&mut hasher, rot);

            if let Some(cuboid) = shape.as_cuboid() {
                hasher.update_u8(1);
                hasher.update_f32_canonical(cuboid.half_extents.x);
                hasher.update_f32_canonical(cuboid.half_extents.y);
                hasher.update_f32_canonical(cuboid.half_extents.z);
            } else if let Some(rc) = shape.as_round_cuboid() {
                hasher.update_u8(2);
                hasher.update_f32_canonical(rc.inner_shape.half_extents.x);
                hasher.update_f32_canonical(rc.inner_shape.half_extents.y);
                hasher.update_f32_canonical(rc.inner_shape.half_extents.z);
                hasher.update_f32_canonical(rc.border_radius);
            } else if let Some(ball) = shape.as_ball() {
                hasher.update_u8(3);
                hasher.update_f32_canonical(ball.radius);
            } else if let Some(cap) = shape.as_capsule() {
                hasher.update_u8(4);
                hasher.update_f32_canonical(cap.segment.a.x);
                hasher.update_f32_canonical(cap.segment.a.y);
                hasher.update_f32_canonical(cap.segment.a.z);
                hasher.update_f32_canonical(cap.segment.b.x);
                hasher.update_f32_canonical(cap.segment.b.y);
                hasher.update_f32_canonical(cap.segment.b.z);
                hasher.update_f32_canonical(cap.radius);
            } else if let Some(cyl) = shape.as_cylinder() {
                hasher.update_u8(5);
                hasher.update_f32_canonical(cyl.half_height);
                hasher.update_f32_canonical(cyl.radius);
            } else if let Some(rcyl) = shape.as_round_cylinder() {
                hasher.update_u8(6);
                hasher.update_f32_canonical(rcyl.inner_shape.half_height);
                hasher.update_f32_canonical(rcyl.inner_shape.radius);
                hasher.update_f32_canonical(rcyl.border_radius);
            } else if let Some(cone) = shape.as_cone() {
                hasher.update_u8(7);
                hasher.update_f32_canonical(cone.half_height);
                hasher.update_f32_canonical(cone.radius);
            } else if let Some(rcone) = shape.as_round_cone() {
                hasher.update_u8(8);
                hasher.update_f32_canonical(rcone.inner_shape.half_height);
                hasher.update_f32_canonical(rcone.inner_shape.radius);
                hasher.update_f32_canonical(rcone.border_radius);
            } else if let Some(hs) = shape.as_halfspace() {
                hasher.update_u8(9);
                hasher.update_f32_canonical(hs.normal.x);
                hasher.update_f32_canonical(hs.normal.y);
                hasher.update_f32_canonical(hs.normal.z);
            } else if let Some(tri) = shape.as_triangle() {
                hasher.update_u8(10);
                for pt in [tri.a, tri.b, tri.c] {
                    hasher.update_f32_canonical(pt.x);
                    hasher.update_f32_canonical(pt.y);
                    hasher.update_f32_canonical(pt.z);
                }
            } else if let Some(rtri) = shape.as_round_triangle() {
                hasher.update_u8(11);
                for pt in [rtri.inner_shape.a, rtri.inner_shape.b, rtri.inner_shape.c] {
                    hasher.update_f32_canonical(pt.x);
                    hasher.update_f32_canonical(pt.y);
                    hasher.update_f32_canonical(pt.z);
                }
                hasher.update_f32_canonical(rtri.border_radius);
            } else if let Some(seg) = shape.as_segment() {
                hasher.update_u8(12);
                for pt in [seg.a, seg.b] {
                    hasher.update_f32_canonical(pt.x);
                    hasher.update_f32_canonical(pt.y);
                    hasher.update_f32_canonical(pt.z);
                }
            } else if let Some(poly) = shape.as_convex_polyhedron() {
                hasher.update_u8(13);
                hasher.update_u64(poly.points().len() as u64);
                for p in poly.points() {
                    hasher.update_f32_canonical(p.x);
                    hasher.update_f32_canonical(p.y);
                    hasher.update_f32_canonical(p.z);
                }
            } else if let Some(rpoly) = shape.as_round_convex_polyhedron() {
                hasher.update_u8(14);
                hasher.update_f32_canonical(rpoly.border_radius);
                hasher.update_u64(rpoly.inner_shape.points().len() as u64);
                for p in rpoly.inner_shape.points() {
                    hasher.update_f32_canonical(p.x);
                    hasher.update_f32_canonical(p.y);
                    hasher.update_f32_canonical(p.z);
                }
            } else if let Some(trimesh) = shape.as_trimesh() {
                hasher.update_u8(15);
                hasher.update_u64(trimesh.vertices().len() as u64);
                for v in trimesh.vertices() {
                    hasher.update_f32_canonical(v.x);
                    hasher.update_f32_canonical(v.y);
                    hasher.update_f32_canonical(v.z);
                }
                hasher.update_u64(trimesh.indices().len() as u64);
                for tri in trimesh.indices() {
                    hasher.update_u32(tri[0]);
                    hasher.update_u32(tri[1]);
                    hasher.update_u32(tri[2]);
                }
            } else if let Some(hf) = shape.as_heightfield() {
                hasher.update_u8(16);
                hasher.update_u64(hf.nrows() as u64);
                hasher.update_u64(hf.ncols() as u64);
                let sc = hf.scale();
                hasher.update_f32_canonical(sc.x);
                hasher.update_f32_canonical(sc.y);
                hasher.update_f32_canonical(sc.z);
                for &h in hf.heights().iter() {
                    hasher.update_f32_canonical(h);
                }
            } else {
                hasher.update_u8(255);
                hasher.update_u32(shape.shape_type() as u32);
                let local_aabb = shape.compute_local_aabb();
                hasher.update_f32_canonical(local_aabb.mins.x);
                hasher.update_f32_canonical(local_aabb.mins.y);
                hasher.update_f32_canonical(local_aabb.mins.z);
                hasher.update_f32_canonical(local_aabb.maxs.x);
                hasher.update_f32_canonical(local_aabb.maxs.y);
                hasher.update_f32_canonical(local_aabb.maxs.z);
            }
        }
    }

    hasher.finish()
}

#[inline]
fn point_to_aabb_dist_sq(p: Vec3, mins: Vec3, maxs: Vec3) -> f32 {
    let clamped = p.clamp(mins, maxs);
    (p - clamped).length_squared()
}

#[inline]
fn perpendicular_unit(v: Vec3) -> Vec3 {
    let axis = if v.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let perp = v.cross(axis);
    if perp.length_squared() > 1.0e-12 {
        perp.normalize()
    } else {
        Vec3::Z
    }
}

fn query_cuboid_local(p: Vec3, h: Vec3, border_radius: f32) -> LocalShapeQuery {
    let q = p.clamp(-h, h);
    let diff = p - q;
    let out_dist = diff.length();

    if out_dist > 1.0e-12 {
        let dir = diff / out_dist;
        let closest = q + dir * border_radius;
        if out_dist > border_radius {
            LocalShapeQuery {
                is_inside: false,
                unsigned_dist: out_dist - border_radius,
                closest_local: closest,
                outward_local: dir,
            }
        } else {
            LocalShapeQuery {
                is_inside: true,
                unsigned_dist: border_radius - out_dist,
                closest_local: closest,
                outward_local: dir,
            }
        }
    } else {
        let dx = h.x - p.x.abs();
        let dy = h.y - p.y.abs();
        let dz = h.z - p.z.abs();
        let (axis, margin) = if dx <= dy && dx <= dz {
            (0, dx)
        } else if dy <= dz {
            (1, dy)
        } else {
            (2, dz)
        };
        let mut closest = p;
        let outward = match axis {
            0 => {
                let s = if p.x >= 0.0 { 1.0 } else { -1.0 };
                closest.x = s * (h.x + border_radius);
                Vec3::new(s, 0.0, 0.0)
            }
            1 => {
                let s = if p.y >= 0.0 { 1.0 } else { -1.0 };
                closest.y = s * (h.y + border_radius);
                Vec3::new(0.0, s, 0.0)
            }
            _ => {
                let s = if p.z >= 0.0 { 1.0 } else { -1.0 };
                closest.z = s * (h.z + border_radius);
                Vec3::new(0.0, 0.0, s)
            }
        };
        let unsigned_dist = (margin + border_radius).max(0.0);
        LocalShapeQuery {
            is_inside: unsigned_dist > 1.0e-7,
            unsigned_dist,
            closest_local: closest,
            outward_local: outward,
        }
    }
}

fn query_cylinder_local(p: Vec3, hh: f32, r: f32, br: f32) -> LocalShapeQuery {
    let radial = p.x.hypot(p.z);
    let radial_dir = if radial > 1.0e-12 {
        Vec3::new(p.x / radial, 0.0, p.z / radial)
    } else {
        Vec3::X
    };
    let q_r = radial.min(r);
    let q_y = p.y.clamp(-hh, hh);
    let q = radial_dir * q_r + Vec3::new(0.0, q_y, 0.0);
    let diff = p - q;
    let out_dist = diff.length();

    if out_dist > 1.0e-12 {
        let dir = diff / out_dist;
        let closest = q + dir * br;
        if out_dist > br {
            LocalShapeQuery {
                is_inside: false,
                unsigned_dist: out_dist - br,
                closest_local: closest,
                outward_local: dir,
            }
        } else {
            LocalShapeQuery {
                is_inside: true,
                unsigned_dist: br - out_dist,
                closest_local: closest,
                outward_local: dir,
            }
        }
    } else {
        let d_r = r - radial;
        let d_y = hh - p.y.abs();
        if d_r <= d_y {
            let closest = radial_dir * (r + br) + Vec3::new(0.0, p.y, 0.0);
            let unsigned_dist = (d_r + br).max(0.0);
            LocalShapeQuery {
                is_inside: unsigned_dist > 1.0e-7,
                unsigned_dist,
                closest_local: closest,
                outward_local: radial_dir,
            }
        } else {
            let sy = if p.y >= 0.0 { 1.0 } else { -1.0 };
            let closest = Vec3::new(p.x, sy * (hh + br), p.z);
            let unsigned_dist = (d_y + br).max(0.0);
            LocalShapeQuery {
                is_inside: unsigned_dist > 1.0e-7,
                unsigned_dist,
                closest_local: closest,
                outward_local: Vec3::new(0.0, sy, 0.0),
            }
        }
    }
}

fn query_cone_local(p: Vec3, hh: f32, r: f32, br: f32) -> LocalShapeQuery {
    // 2D axial cross-section: apex at (0, +hh), base rim at (r, -hh).
    let radial = p.x.hypot(p.z);
    let radial_dir = if radial > 1.0e-12 {
        Vec3::new(p.x / radial, 0.0, p.z / radial)
    } else {
        Vec3::X
    };

    let h_full = (2.0 * hh).max(1.0e-6);
    let max_r_at_y = r * ((hh - p.y) / h_full);
    let inside_inner = p.y >= -hh && p.y <= hh && radial <= max_r_at_y + 1.0e-7;

    // Closest point on slanted edge from (0, +hh) to (r, -hh) in (radial, y) plane.
    let e_r = r;
    let e_y = -2.0 * hh;
    let e_len_sq = (e_r * e_r + e_y * e_y).max(1.0e-12);
    let t_side = ((radial * e_r + (p.y - hh) * e_y) / e_len_sq).clamp(0.0, 1.0);
    let side_r = t_side * e_r;
    let side_y = hh + t_side * e_y;
    let side_dist = (radial - side_r).hypot(p.y - side_y);
    let side_n_len = (2.0 * hh).hypot(r).max(1.0e-6);
    let side_n_2d = (2.0 * hh / side_n_len, r / side_n_len);

    // Closest point on base disk segment from (0, -hh) to (r, -hh).
    let base_r = radial.min(r);
    let base_y = -hh;
    let base_dist = (radial - base_r).hypot(p.y - base_y);

    let (q_r, q_y, n_2d, inner_dist) = if side_dist <= base_dist {
        (side_r, side_y, side_n_2d, side_dist)
    } else {
        (base_r, base_y, (0.0_f32, -1.0_f32), base_dist)
    };

    let q_local = radial_dir * q_r + Vec3::new(0.0, q_y, 0.0);
    let n_local = (radial_dir * n_2d.0 + Vec3::new(0.0, n_2d.1, 0.0)).normalize_or_zero();
    let n_local = if n_local.length_squared() > 1.0e-12 {
        n_local
    } else {
        Vec3::Y
    };

    if inside_inner {
        let unsigned_dist = (inner_dist + br).max(0.0);
        LocalShapeQuery {
            is_inside: unsigned_dist > 1.0e-7,
            unsigned_dist,
            closest_local: q_local + n_local * br,
            outward_local: n_local,
        }
    } else {
        let diff = p - q_local;
        let out_dist = diff.length();
        let dir = if out_dist > 1.0e-12 {
            diff / out_dist
        } else {
            n_local
        };
        let closest = q_local + dir * br;
        if out_dist > br {
            LocalShapeQuery {
                is_inside: false,
                unsigned_dist: out_dist - br,
                closest_local: closest,
                outward_local: dir,
            }
        } else {
            LocalShapeQuery {
                is_inside: true,
                unsigned_dist: br - out_dist,
                closest_local: closest,
                outward_local: dir,
            }
        }
    }
}

/// Exact Voronoi-region closest point on triangle `(a, b, c)` to point `p`
/// (Ericson, *Real-Time Collision Detection* §5.1.5).
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1.0e-12 {
        a
    } else {
        let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
        a + ab * t
    }
}

/// Deduplicates sorted hit distances of the same crossing sign within `1e-4` so grazing a
/// shared edge between two co-oriented triangles counts as a single crossing.
#[inline]
fn count_unique_hits(hits: &mut [f32]) -> i32 {
    hits.sort_by(f32::total_cmp);
    let mut unique = 0_i32;
    let mut prev_t = f32::NEG_INFINITY;
    for &t in hits.iter() {
        if t - prev_t > 1.0e-4 {
            unique += 1;
            prev_t = t;
        }
    }
    unique
}

/// Deterministic 3-orthogonal-axis **signed crossing count** raycast (`+X`, `+Y`, `+Z` with
/// slight irrational-like tilt and same-sign `1e-4` hit deduplication) over closed `TriMesh`
/// components for inside/outside disambiguation.
///
/// Using signed winding (`+1` on outward exit where `dir.dot(e1.cross(e2)) > 0`, `-1` on inward
/// entry where `dir.dot(e1.cross(e2)) < 0`) cleanly handles:
/// - Single outward closed shells (`+1` inside, `0` outside),
/// - Overlapping outward closed shells (`+2` in overlap -> inside),
/// - Hollow corridors with outward outer shell + inward inner cavity (`+1 - 1 = 0` in cavity ->
///   outside, `+1` in solid walls -> inside), and
/// - Single inward-wound room shells (`-1` inside -> NOT classified solid).
fn closed_trimesh_is_inside(
    p_local: Vec3,
    vertices: &[Vec3],
    closed_components: &[ClosedTriMeshComponent],
) -> bool {
    if closed_components.is_empty() {
        return false;
    }

    let pad = 1.0e-4;
    let dirs = [
        Vec3::new(1.0, 1.37e-4, 2.71e-4).normalize(),
        Vec3::new(2.13e-4, 1.0, 1.59e-4).normalize(),
        Vec3::new(1.73e-4, 2.29e-4, 1.0).normalize(),
    ];

    let mut inside_votes = 0_u32;
    let mut pos_hits = Vec::new();
    let mut neg_hits = Vec::new();

    for dir in dirs {
        let mut signed_winding = 0_i32;

        for comp in closed_components {
            if p_local.x < comp.local_aabb_min.x - pad
                || p_local.x > comp.local_aabb_max.x + pad
                || p_local.y < comp.local_aabb_min.y - pad
                || p_local.y > comp.local_aabb_max.y + pad
                || p_local.z < comp.local_aabb_min.z - pad
                || p_local.z > comp.local_aabb_max.z + pad
            {
                continue;
            }

            pos_hits.clear();
            neg_hits.clear();

            for &[i0, i1, i2] in &comp.indices {
                let (Some(&v0), Some(&v1), Some(&v2)) = (
                    vertices.get(i0 as usize),
                    vertices.get(i1 as usize),
                    vertices.get(i2 as usize),
                ) else {
                    continue;
                };
                let e1 = v1 - v0;
                let e2 = v2 - v0;
                let h = dir.cross(e2);
                // Note: `det = e1.dot(dir.cross(e2)) = -dir.dot(e1.cross(e2))`.
                // Therefore an outward-wound exit (`dir.dot(e1.cross(e2)) > 0`) has `det < 0`.
                let det = e1.dot(h);
                if det.abs() < 1.0e-10 {
                    continue;
                }
                let inv_det = 1.0 / det;
                let s = p_local - v0;
                let u = inv_det * s.dot(h);
                if !(-1.0e-6..=1.0 + 1.0e-6).contains(&u) {
                    continue;
                }
                let q = s.cross(e1);
                let v = inv_det * dir.dot(q);
                if v < -1.0e-6 || u + v > 1.0 + 1.0e-6 {
                    continue;
                }
                let t = inv_det * e2.dot(q);
                if t > 1.0e-5 {
                    if det < 0.0 {
                        pos_hits.push(t);
                    } else {
                        neg_hits.push(t);
                    }
                }
            }

            signed_winding += count_unique_hits(&mut pos_hits) - count_unique_hits(&mut neg_hits);
        }

        if signed_winding > 0 {
            inside_votes += 1;
        }
    }

    inside_votes >= 2
}

fn query_local_shape(kind: &PreparedShapeKind, p: Vec3) -> LocalShapeQuery {
    match kind {
        PreparedShapeKind::Cuboid {
            half_extents,
            border_radius,
        } => query_cuboid_local(p, *half_extents, *border_radius),
        PreparedShapeKind::Ball { radius } => {
            let len = p.length();
            let dir = if len > 1.0e-12 { p / len } else { Vec3::Y };
            LocalShapeQuery {
                is_inside: len < *radius - 1.0e-7,
                unsigned_dist: (len - *radius).abs(),
                closest_local: dir * *radius,
                outward_local: dir,
            }
        }
        PreparedShapeKind::Capsule { a, b, radius } => {
            let seg_pt = closest_point_on_segment(p, *a, *b);
            let diff = p - seg_pt;
            let len = diff.length();
            let dir = if len > 1.0e-12 {
                diff / len
            } else {
                perpendicular_unit(*b - *a)
            };
            LocalShapeQuery {
                is_inside: len < *radius - 1.0e-7,
                unsigned_dist: (len - *radius).abs(),
                closest_local: seg_pt + dir * *radius,
                outward_local: dir,
            }
        }
        PreparedShapeKind::Cylinder {
            half_height,
            radius,
            border_radius,
        } => query_cylinder_local(p, *half_height, *radius, *border_radius),
        PreparedShapeKind::Cone {
            half_height,
            radius,
            border_radius,
        } => query_cone_local(p, *half_height, *radius, *border_radius),
        PreparedShapeKind::HalfSpace { normal } => {
            let signed = p.dot(*normal);
            LocalShapeQuery {
                is_inside: signed < -1.0e-7,
                unsigned_dist: signed.abs(),
                closest_local: p - *normal * signed,
                outward_local: *normal,
            }
        }
        PreparedShapeKind::Triangle {
            a,
            b,
            c,
            border_radius,
        } => {
            let closest_inner = closest_point_on_triangle(p, *a, *b, *c);
            let diff = p - closest_inner;
            let dist = diff.length();
            let outward = if dist > 1.0e-12 {
                diff / dist
            } else {
                let n = (*b - *a).cross(*c - *a).normalize_or_zero();
                if n.length_squared() > 1.0e-12 {
                    n
                } else {
                    Vec3::Y
                }
            };
            let br = *border_radius;
            if br > 0.0 {
                let closest = closest_inner + outward * br;
                if dist < br - 1.0e-7 {
                    LocalShapeQuery {
                        is_inside: true,
                        unsigned_dist: (br - dist).max(0.0),
                        closest_local: closest,
                        outward_local: outward,
                    }
                } else {
                    LocalShapeQuery {
                        is_inside: false,
                        unsigned_dist: (dist - br).max(0.0),
                        closest_local: closest,
                        outward_local: outward,
                    }
                }
            } else {
                LocalShapeQuery {
                    is_inside: false,
                    unsigned_dist: dist,
                    closest_local: closest_inner,
                    outward_local: outward,
                }
            }
        }
        PreparedShapeKind::Segment { a, b } => {
            let closest = closest_point_on_segment(p, *a, *b);
            let diff = p - closest;
            let dist = diff.length();
            let outward = if dist > 1.0e-12 {
                diff / dist
            } else {
                perpendicular_unit(*b - *a)
            };
            LocalShapeQuery {
                is_inside: false,
                unsigned_dist: dist,
                closest_local: closest,
                outward_local: outward,
            }
        }
        PreparedShapeKind::ConvexPoly {
            triangles,
            planes,
            border_radius,
        } => {
            if triangles.is_empty() || planes.is_empty() {
                return LocalShapeQuery {
                    is_inside: false,
                    unsigned_dist: f32::INFINITY,
                    closest_local: Vec3::ZERO,
                    outward_local: Vec3::Y,
                };
            }
            let inner_inside = planes.iter().all(|(v0, n)| (p - *v0).dot(*n) <= 1.0e-6);
            let mut best_dist_sq = f32::INFINITY;
            let mut best_closest = Vec3::ZERO;
            let mut best_normal = Vec3::Y;

            for (tri, (_, plane_n)) in triangles.iter().zip(planes.iter()) {
                let q = closest_point_on_triangle(p, tri[0], tri[1], tri[2]);
                let d_sq = (p - q).length_squared();
                if d_sq < best_dist_sq {
                    best_dist_sq = d_sq;
                    best_closest = q;
                    best_normal = *plane_n;
                }
            }

            let inner_dist = best_dist_sq.sqrt();
            if inner_inside {
                let unsigned_dist = (inner_dist + *border_radius).max(0.0);
                let outward = if inner_dist > 1.0e-12 {
                    (best_closest - p) / inner_dist
                } else {
                    best_normal
                };
                LocalShapeQuery {
                    is_inside: unsigned_dist > 1.0e-7,
                    unsigned_dist,
                    closest_local: best_closest + outward * *border_radius,
                    outward_local: outward,
                }
            } else {
                let outward = if inner_dist > 1.0e-12 {
                    (p - best_closest) / inner_dist
                } else {
                    best_normal
                };
                let closest = best_closest + outward * *border_radius;
                if inner_dist > *border_radius {
                    LocalShapeQuery {
                        is_inside: false,
                        unsigned_dist: inner_dist - *border_radius,
                        closest_local: closest,
                        outward_local: outward,
                    }
                } else {
                    LocalShapeQuery {
                        is_inside: true,
                        unsigned_dist: *border_radius - inner_dist,
                        closest_local: closest,
                        outward_local: outward,
                    }
                }
            }
        }
        PreparedShapeKind::TriMesh {
            vertices,
            indices,
            closed_components,
        } => {
            if vertices.is_empty() || indices.is_empty() {
                return LocalShapeQuery {
                    is_inside: false,
                    unsigned_dist: f32::INFINITY,
                    closest_local: Vec3::ZERO,
                    outward_local: Vec3::Y,
                };
            }

            let mut best_dist_sq = f32::INFINITY;
            let mut best_closest = Vec3::ZERO;
            let mut best_face_normal = Vec3::Y;

            for &[i0, i1, i2] in indices {
                let (Some(&a), Some(&b), Some(&c)) = (
                    vertices.get(i0 as usize),
                    vertices.get(i1 as usize),
                    vertices.get(i2 as usize),
                ) else {
                    continue;
                };
                let q = closest_point_on_triangle(p, a, b, c);
                let d_sq = (p - q).length_squared();
                if d_sq < best_dist_sq {
                    best_dist_sq = d_sq;
                    best_closest = q;
                    let fnrm = (b - a).cross(c - a).normalize_or_zero();
                    if fnrm.length_squared() > 1.0e-12 {
                        best_face_normal = fnrm;
                    }
                }
            }

            let dist = best_dist_sq.sqrt();
            let is_inside = if !closed_components.is_empty() {
                closed_trimesh_is_inside(p, vertices, closed_components)
            } else {
                // Open / single-sided TriMesh never classifies distant volume space as inside.
                false
            };

            let outward = if dist > 1.0e-12 {
                if is_inside {
                    (best_closest - p) / dist
                } else {
                    (p - best_closest) / dist
                }
            } else {
                best_face_normal
            };

            LocalShapeQuery {
                is_inside,
                unsigned_dist: dist,
                closest_local: best_closest,
                outward_local: outward,
            }
        }
        PreparedShapeKind::LocalAabbFallback {
            local_center,
            half_extents,
        } => {
            let mut q = query_cuboid_local(p - *local_center, *half_extents, 0.0);
            q.closest_local += *local_center;
            q
        }
    }
}

/// Returns `true` when world-space `point` lies strictly inside any non-sensor static collider
/// in `static_set`.
///
/// Sensor colliders are skipped. Closed 2-manifold `TriMesh` colliders are classified using
/// deterministic 3-orthogonal-axis signed-winding raycasting (closed outward-wound shells),
/// whereas open / single-sided `TriMesh` colliders never classify empty room volume as inside.
pub fn is_point_inside_static_colliders(static_set: &StaticColliderSet3D, point: Vec3) -> bool {
    let prepared = PreparedStaticSet::from_static_set(static_set);
    prepared.is_point_inside(point)
}

/// Queries the exact signed Euclidean clearance from world-space `point` to all non-sensor
/// static colliders in `static_set`.
///
/// Sensor colliders are skipped. Returns [`StaticClearanceSample::EMPTY`] (`is_inside = false`,
/// `unsigned_distance_m = f32::INFINITY`) when `static_set` contains zero non-sensor entries.
pub fn query_static_signed_clearance(
    static_set: &StaticColliderSet3D,
    point: Vec3,
) -> StaticClearanceSample {
    let prepared = PreparedStaticSet::from_static_set(static_set);
    prepared.query_clearance(point)
}

#[inline]
fn clamp_offset(base_pos: Vec3, candidate: Vec3, max_offset_m: f32) -> Vec3 {
    let delta = candidate - base_pos;
    let dist_sq = delta.length_squared();
    if max_offset_m <= 0.0 {
        base_pos
    } else if dist_sq > max_offset_m * max_offset_m {
        base_pos + delta * (max_offset_m / dist_sq.sqrt())
    } else {
        candidate
    }
}

/// Deterministic 18-direction (6 cardinal + 12 edge-diagonal) escape search around `base_pos`
/// bounded by `max_offset_m` used when direct iterative push-out hits a concave pocket or exact
/// symmetry plane.
fn try_escape_probe_search(
    prepared: &PreparedStaticSet,
    base_pos: Vec3,
    min_clearance_m: f32,
    max_offset_m: f32,
) -> Option<(Vec3, StaticClearanceSample)> {
    if max_offset_m <= 1.0e-5 {
        return None;
    }

    const RAW_DIRS: [[f32; 3]; 18] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 1.0],
        [0.0, 1.0, -1.0],
        [0.0, -1.0, -1.0],
    ];
    const RADII_FRACS: [f32; 4] = [0.25, 0.50, 0.75, 1.0];

    let mut best: Option<(f32, Vec3, StaticClearanceSample)> = None;
    for frac in RADII_FRACS {
        let radius = max_offset_m * frac;
        for raw in RAW_DIRS {
            let dir = Vec3::from_array(raw).normalize();
            let candidate = base_pos + dir * radius;
            let sample = prepared.query_clearance(candidate);
            if !sample.is_inside && sample.unsigned_distance_m >= min_clearance_m {
                let d_sq = (candidate - base_pos).length_squared();
                if best.is_none_or(|(best_d, _, _)| d_sq < best_d) {
                    best = Some((d_sq, candidate, sample));
                }
            }
        }
        if let Some((_, pos, sample)) = best {
            return Some((pos, sample));
        }
    }
    None
}

/// Deterministically places a 3D GI irradiance probe lattice over `spec` guided by the read-only
/// Simulation Plane [`StaticColliderSet3D`].
///
/// # Guarantees
/// - Validates `spec` before allocating probes.
/// - Skips all sensor static colliders.
/// - Disambiguates closed 2-manifold vs. open/single-sided `TriMesh` colliders.
/// - Runs up to 6 iterative multi-collider outward push-out passes (plus bounded escape search
///   within `spec.max_offset_m` for concave corners) to maintain `>= spec.min_clearance_m`.
/// - Enforces a **final hard verification gate** against every non-sensor static collider so
///   **0 active probes** can ever remain trapped inside solid static geometry or below required
///   clearance.
pub fn place_gi_probes_from_static_colliders(
    static_set: &StaticColliderSet3D,
    spec: &Gi3dProbeGridSpec,
) -> RenderResult<Gi3dProbeGrid> {
    let spec = spec.canonicalized();
    spec.validate()?;

    let cache_key = Gi3dProbeCacheKey::new(static_set, &spec);
    let prepared = PreparedStaticSet::from_static_set(static_set);

    let [nx, ny, nz] = spec.dims;
    let total = spec.total_probes();
    let mut probes = Vec::with_capacity(total);
    let mut active_count = 0_usize;
    let mut offset_count = 0_usize;
    let mut inactive_count = 0_usize;

    let target_clearance = spec.min_clearance_m + CLEARANCE_PUSH_MARGIN_M;

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let coord = [x, y, z];
                let base_arr = spec.probe_base_position(coord);
                let base_pos = Vec3::from_array(base_arr);
                let mut pos = base_pos;

                for _iter in 0..MAX_PUSH_ITERATIONS {
                    let sample = prepared.query_clearance(pos);
                    if !sample.is_inside && sample.unsigned_distance_m >= spec.min_clearance_m {
                        break;
                    }

                    let Some(closest_arr) = sample.closest_point else {
                        break;
                    };
                    let closest = Vec3::from_array(closest_arr);
                    let outward = sample
                        .outward_normal
                        .map(Vec3::from_array)
                        .filter(|v| v.length_squared() > 1.0e-12)
                        .map(Vec3::normalize)
                        .unwrap_or(Vec3::Y);

                    let next_pos = if sample.is_inside {
                        closest + outward * target_clearance
                    } else {
                        let away = pos - closest;
                        let push_dir = if away.length_squared() > 1.0e-12 {
                            away.normalize()
                        } else {
                            outward
                        };
                        closest + push_dir * target_clearance
                    };

                    pos = clamp_offset(base_pos, next_pos, spec.max_offset_m);
                }

                // Final hard verification gate against EVERY non-sensor static collider.
                let mut final_sample = prepared.query_clearance(pos);
                let mut is_valid = !final_sample.is_inside
                    && final_sample.unsigned_distance_m >= spec.min_clearance_m;

                if !is_valid
                    && let Some((escaped_pos, escaped_sample)) = try_escape_probe_search(
                        &prepared,
                        base_pos,
                        spec.min_clearance_m,
                        spec.max_offset_m,
                    )
                {
                    pos = escaped_pos;
                    final_sample = escaped_sample;
                    is_valid = !final_sample.is_inside
                        && final_sample.unsigned_distance_m >= spec.min_clearance_m;
                }

                // Double-check against `is_point_inside` so active probes are strictly outside.
                if is_valid && prepared.is_point_inside(pos) {
                    is_valid = false;
                }

                if is_valid {
                    let resolved_arr = canonical_vec3_array(pos);
                    let was_offset = (pos - base_pos).length_squared() > 1.0e-10;
                    let min_clearance = if final_sample.unsigned_distance_m.is_finite() {
                        canonicalize_zero_f32(final_sample.unsigned_distance_m)
                    } else {
                        f32::INFINITY
                    };
                    active_count += 1;
                    if was_offset {
                        offset_count += 1;
                    }
                    probes.push(Gi3dProbe {
                        grid_coord: coord,
                        base_pos: base_arr,
                        resolved_pos: resolved_arr,
                        active: true,
                        min_clearance_m: min_clearance,
                        was_offset,
                    });
                } else {
                    inactive_count += 1;
                    probes.push(Gi3dProbe {
                        grid_coord: coord,
                        base_pos: base_arr,
                        resolved_pos: base_arr,
                        active: false,
                        min_clearance_m: 0.0,
                        was_offset: false,
                    });
                }
            }
        }
    }

    Ok(Gi3dProbeGrid {
        cache_key,
        spec,
        probes,
        active_count,
        offset_count,
        inactive_count,
    })
}

#[cfg(test)]
mod tests {
    use tethys_assets::{CookedCollider, CookedColliderShape};
    use tethys_sim::StaticColliderSpec3D;

    use super::*;
    use crate::error::RenderErrorCode;

    /// Helper: append a closed 12-triangle axis-aligned box `[min, max]` into `(verts, indices)`.
    fn append_closed_box(
        verts: &mut Vec<[f32; 3]>,
        indices: &mut Vec<[u32; 3]>,
        min: [f32; 3],
        max: [f32; 3],
    ) {
        let base = verts.len() as u32;
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        verts.extend_from_slice(&[
            [x0, y0, z0], // 0
            [x1, y0, z0], // 1
            [x1, y1, z0], // 2
            [x0, y1, z0], // 3
            [x0, y0, z1], // 4
            [x1, y0, z1], // 5
            [x1, y1, z1], // 6
            [x0, y1, z1], // 7
        ]);
        let tris = [
            // -Z
            [0, 2, 1],
            [0, 3, 2],
            // +Z
            [4, 5, 6],
            [4, 6, 7],
            // -X
            [0, 4, 7],
            [0, 7, 3],
            // +X
            [1, 2, 6],
            [1, 6, 5],
            // -Y
            [0, 1, 5],
            [0, 5, 4],
            // +Y
            [3, 7, 6],
            [3, 6, 2],
        ];
        for [a, b, c] in tris {
            indices.push([base + a, base + b, base + c]);
        }
    }

    /// Builds a watertight closed 2-manifold hollow corridor (outer shell minus inner tunnel)
    /// as a single concave `TriMesh` collider.
    ///
    /// - Outer extents: `X in [-2.4, 2.4]`, `Y in [-0.4, 3.4]`, `Z in [-4.4, 4.4]`
    /// - Inner open corridor: `X in [-2.0, 2.0]`, `Y in [0.0, 3.0]`, `Z in [-4.0, 4.0]`
    /// - All 6 walls have `0.4 m` solid thickness, formed by 6 watertight box-wall slabs welded
    ///   cleanly into a single closed concave 2-manifold mesh.
    fn build_closed_concave_corridor_trimesh() -> CookedCollider {
        // Build a watertight 3D hollow shell from grid rings on X/Y/Z so every edge has incidence 2.
        // Outer box: [-2.4, 2.4] x [-0.4, 3.4] x [-4.4, 4.4]
        // Inner cavity: [-2.0, 2.0] x [0.0, 3.0] x [-4.0, 4.0]
        // Note: Outer boundary (outward winding) + inner cavity boundary (inward winding) are two
        // disjoint closed 2-manifold shells; parity raycasting handles nested shells identically
        // (1 hit from cavity wall, 1 hit from outer wall => 2 hits = OUTSIDE in corridor interior,
        // 1 hit inside solid wall thickness => 1 hit = INSIDE!).
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        append_closed_box(
            &mut verts,
            &mut indices,
            [-2.4, -0.4, -4.4],
            [2.4, 3.4, 4.4],
        );
        // Inner cavity box with reversed winding (still closed 2-manifold!).
        let inner_base = verts.len() as u32;
        let mut inner_tris = Vec::new();
        append_closed_box(
            &mut verts,
            &mut inner_tris,
            [-2.0, 0.0, -4.0],
            [2.0, 3.0, 4.0],
        );
        for [a, b, c] in inner_tris {
            // Re-index already uses `inner_base` from `append_closed_box`.
            let _ = inner_base;
            indices.push([a, c, b]);
        }
        CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: verts,
                indices,
            },
        }
    }

    #[test]
    fn gi3d_config_validation_canonicalization_and_activation_policy() {
        let def = Gi3dConfig::default();
        def.validate().expect("default Gi3dConfig must be valid");

        let neg = Gi3dConfig {
            gi_intensity: -0.0,
            sdf_ao_strength: -0.0,
            normal_bias_m: -0.0,
            ..def
        }
        .canonicalized();
        assert_eq!(neg.gi_intensity.to_bits(), 0.0_f32.to_bits());
        assert_eq!(neg.sdf_ao_strength.to_bits(), 0.0_f32.to_bits());
        assert_eq!(neg.normal_bias_m.to_bits(), 0.0_f32.to_bits());

        // Activation matrix: strictly false on WebLite, Pure2D/Side25D/Hd2D under Auto3D, and
        // non-Final/GiProbes debug views.
        assert!(def.is_active(
            WorldProfile::Full3D,
            RenderProfile::IndieStandard,
            DebugView::Final
        ));
        assert!(def.is_active(
            WorldProfile::Full3D,
            RenderProfile::IndieStandard,
            DebugView::GiProbes
        ));
        assert!(!def.is_active(
            WorldProfile::Full3D,
            RenderProfile::WebLite,
            DebugView::Final
        ));
        assert!(!def.is_active(
            WorldProfile::Full3D,
            RenderProfile::WebLite,
            DebugView::GiProbes
        ));

        for wp in [
            WorldProfile::Pure2D,
            WorldProfile::Side25D,
            WorldProfile::Hd2D,
        ] {
            assert!(!def.is_active(wp, RenderProfile::IndieStandard, DebugView::Final));
            assert!(!def.is_active(wp, RenderProfile::IndieStandard, DebugView::GiProbes));
        }

        for dv in [
            DebugView::Albedo,
            DebugView::Normals,
            DebugView::Depth,
            DebugView::MotionVectors,
            DebugView::ReactiveMask,
        ] {
            assert!(!def.is_active(WorldProfile::Full3D, RenderProfile::IndieStandard, dv));
        }

        let enabled = Gi3dConfig {
            mode: Gi3dMode::Enabled,
            ..def
        };
        assert!(enabled.is_active(
            WorldProfile::Hd2D,
            RenderProfile::IndieStandard,
            DebugView::Final
        ));
        assert!(!enabled.is_active(
            WorldProfile::Full3D,
            RenderProfile::WebLite,
            DebugView::Final
        ));

        let disabled = Gi3dConfig {
            mode: Gi3dMode::Disabled,
            ..def
        };
        assert!(!disabled.is_active(
            WorldProfile::Full3D,
            RenderProfile::IndieStandard,
            DebugView::Final
        ));

        let invalid_cases = [
            Gi3dConfig {
                gi_intensity: -0.01,
                ..def
            },
            Gi3dConfig {
                gi_intensity: 8.01,
                ..def
            },
            Gi3dConfig {
                sdf_ao_strength: 1.01,
                ..def
            },
            Gi3dConfig {
                max_trace_distance_m: 0.99,
                ..def
            },
            Gi3dConfig {
                normal_bias_m: -0.01,
                ..def
            },
            Gi3dConfig {
                temporal_hysteresis: 0.0,
                ..def
            },
            Gi3dConfig {
                temporal_hysteresis: 1.01,
                ..def
            },
            Gi3dConfig {
                probe_clearance_m: 0.01,
                ..def
            },
            Gi3dConfig {
                probe_spacing_m: 0.24,
                ..def
            },
            Gi3dConfig {
                rays_per_probe: 7,
                ..def
            },
            Gi3dConfig {
                sdf_step_limit: 33,
                ..def
            },
        ];
        for bad in invalid_cases {
            assert_eq!(
                bad.validate().unwrap_err().error_code(),
                RenderErrorCode::ErrRenderInvalidResourceDesc
            );
        }
    }

    #[test]
    fn cuboid_multi_room_corridor_l_corner_and_doorway_guarantees_zero_trapped_probes() {
        let mut b = StaticColliderSet3D::builder();
        // Floor & ceiling
        b.add_cuboid(Vec3::new(0.0, -0.25, 0.0), Vec3::new(6.0, 0.25, 6.0));
        b.add_cuboid(Vec3::new(0.0, 3.25, 0.0), Vec3::new(6.0, 0.25, 6.0));
        // Outer perimeter walls (0.4 m thick)
        b.add_cuboid(Vec3::new(-6.0, 1.5, 0.0), Vec3::new(0.2, 1.5, 6.0));
        b.add_cuboid(Vec3::new(6.0, 1.5, 0.0), Vec3::new(0.2, 1.5, 6.0));
        b.add_cuboid(Vec3::new(0.0, 1.5, -6.0), Vec3::new(6.0, 1.5, 0.2));
        b.add_cuboid(Vec3::new(0.0, 1.5, 6.0), Vec3::new(6.0, 1.5, 0.2));
        // Interior partition wall along X = 0 with a doorway gap in Z in [-1.0, 1.0]
        b.add_cuboid(Vec3::new(0.0, 1.5, -3.5), Vec3::new(0.2, 1.5, 2.5));
        b.add_cuboid(Vec3::new(0.0, 1.5, 3.5), Vec3::new(0.2, 1.5, 2.5));
        // L-corner wing along Z = 0 on the +X side (X in [2.0, 6.0])
        b.add_cuboid(Vec3::new(4.0, 1.5, 0.0), Vec3::new(2.0, 1.5, 0.2));

        let static_set = b.build().expect("build multi-room cuboid set");
        let spec = Gi3dProbeGridSpec::from_bounds(
            [-5.0, 0.0, -5.0],
            [5.0, 3.0, 5.0],
            1.0,
            GI3D_MIN_PROBE_CLEARANCE_M,
        )
        .expect("valid probe grid spec");

        let grid = place_gi_probes_from_static_colliders(&static_set, &spec)
            .expect("place probes in cuboid multi-room scene");
        assert_eq!(grid.probes.len(), spec.total_probes());
        assert_eq!(grid.active_count + grid.inactive_count, grid.probes.len());
        assert!(
            grid.active_count > 0,
            "room interiors must have active GI probes"
        );
        assert!(
            grid.offset_count > 0,
            "probes landing on walls/floor/ceiling must be pushed out"
        );

        // HARD INVARIANT: 0 active probes inside any static collider, all clearance >= 0.10 m.
        for probe in grid.probes.iter().filter(|p| p.active) {
            let pt = Vec3::from_array(probe.resolved_pos);
            assert!(
                !is_point_inside_static_colliders(&static_set, pt),
                "active probe {:?} at {:?} is trapped inside a static collider!",
                probe.grid_coord,
                probe.resolved_pos
            );
            let sample = query_static_signed_clearance(&static_set, pt);
            assert!(!sample.is_inside);
            assert!(
                sample.unsigned_distance_m >= GI3D_MIN_PROBE_CLEARANCE_M,
                "active probe {:?} has clearance {:.5} m < 0.10 m",
                probe.grid_coord,
                sample.unsigned_distance_m
            );
        }
    }

    #[test]
    fn closed_concave_trimesh_corridor_keeps_interior_active_and_zero_probes_in_walls() {
        let cooked = build_closed_concave_corridor_trimesh();
        let shape = cooked
            .to_rapier_shared_shape(Vec3::ONE)
            .expect("hydrate concave corridor trimesh");
        let mut b = StaticColliderSet3D::builder();
        b.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, shape));
        let static_set = b.build().expect("build concave trimesh static set");

        // Verify parity classification directly first!
        assert!(
            !is_point_inside_static_colliders(&static_set, Vec3::new(0.0, 1.5, 0.0)),
            "corridor center must be OUTSIDE solid walls"
        );
        assert!(
            is_point_inside_static_colliders(&static_set, Vec3::new(2.2, 1.5, 0.0)),
            "point inside +X solid wall thickness must be INSIDE"
        );
        assert!(
            is_point_inside_static_colliders(&static_set, Vec3::new(0.0, -0.2, 0.0)),
            "point inside floor slab must be INSIDE"
        );

        let spec = Gi3dProbeGridSpec {
            origin: [-2.2, 0.5, -3.0],
            dims: [5, 3, 4],
            spacing: [1.1, 1.0, 2.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.75,
        };
        let grid = place_gi_probes_from_static_colliders(&static_set, &spec)
            .expect("place probes in closed concave corridor");

        assert!(grid.active_count > 0);
        // Interior corridor probe at (x=0.0, y=1.5, z=-1.0) must remain active and un-offset.
        let center_probe = grid.probe_at([2, 1, 1]).expect("center probe");
        assert!(center_probe.active);
        assert!(!center_probe.was_offset);

        for probe in grid.probes.iter().filter(|p| p.active) {
            let pt = Vec3::from_array(probe.resolved_pos);
            assert!(
                !is_point_inside_static_colliders(&static_set, pt),
                "active probe {:?} trapped inside closed TriMesh wall",
                probe.grid_coord
            );
            let sample = query_static_signed_clearance(&static_set, pt);
            assert!(sample.unsigned_distance_m >= GI3D_MIN_PROBE_CLEARANCE_M);
        }
    }

    #[test]
    fn open_single_sided_trimesh_walls_do_not_falsely_mark_room_interior_inside() {
        // Build 4 open single-sided vertical wall quads around X in [-3, 3], Z in [-3, 3], Y in [0, 3].
        let verts = vec![
            // -X wall
            [-3.0, 0.0, -3.0],
            [-3.0, 0.0, 3.0],
            [-3.0, 3.0, 3.0],
            [-3.0, 3.0, -3.0],
            // +X wall
            [3.0, 0.0, -3.0],
            [3.0, 3.0, -3.0],
            [3.0, 3.0, 3.0],
            [3.0, 0.0, 3.0],
            // -Z wall
            [-3.0, 0.0, -3.0],
            [3.0, 0.0, -3.0],
            [3.0, 3.0, -3.0],
            [-3.0, 3.0, -3.0],
            // +Z wall
            [-3.0, 0.0, 3.0],
            [-3.0, 3.0, 3.0],
            [3.0, 3.0, 3.0],
            [3.0, 0.0, 3.0],
        ];
        let indices = vec![
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [8, 9, 10],
            [8, 10, 11],
            [12, 13, 14],
            [12, 14, 15],
        ];
        let cooked = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: verts,
                indices,
            },
        };
        let shape = cooked
            .to_rapier_shared_shape(Vec3::ONE)
            .expect("hydrate open trimesh");
        let mut b = StaticColliderSet3D::builder();
        b.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, shape));
        let static_set = b.build().expect("build open trimesh static set");

        // Room interior must NOT be marked inside!
        assert!(!is_point_inside_static_colliders(
            &static_set,
            Vec3::new(0.0, 1.5, 0.0)
        ));

        // Place probes including one at x = -2.97 (0.03 m from the -X wall -> must push out to >= 0.10 m!).
        let spec = Gi3dProbeGridSpec {
            origin: [-2.97, 1.5, 0.0],
            dims: [3, 1, 1],
            spacing: [2.97, 1.0, 1.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.75,
        };
        let grid = place_gi_probes_from_static_colliders(&static_set, &spec)
            .expect("place probes with open trimesh walls");

        assert_eq!(grid.active_count, 3);
        let near_wall_probe = grid.probe_at([0, 0, 0]).expect("near -X wall probe");
        assert!(near_wall_probe.active);
        assert!(near_wall_probe.was_offset);
        assert!(near_wall_probe.resolved_pos[0] >= -2.90 - 1.0e-3);
        assert!(near_wall_probe.min_clearance_m >= GI3D_MIN_PROBE_CLEARANCE_M);

        let room_center = grid.probe_at([1, 0, 0]).expect("room center probe");
        assert!(room_center.active);
        assert!(!room_center.was_offset);
    }

    #[test]
    fn sensor_colliders_are_ignored_and_deeply_trapped_probes_deactivate() {
        let mut b = StaticColliderSet3D::builder();
        // Huge sensor covering origin: probes inside it MUST remain active and un-offset.
        b.add_collider(
            StaticColliderSpec3D::cuboid(Vec3::new(0.0, 0.0, 0.0), Vec3::new(5.0, 5.0, 5.0))
                .with_sensor(true),
        );
        // Thick solid block centered at x = 20 with half-extents 4.0 m (> max_offset_m = 0.5 m).
        b.add_cuboid(Vec3::new(20.0, 0.0, 0.0), Vec3::new(4.0, 4.0, 4.0));
        let static_set = b.build().expect("build sensor + solid block set");

        assert!(!is_point_inside_static_colliders(&static_set, Vec3::ZERO));
        assert!(is_point_inside_static_colliders(
            &static_set,
            Vec3::new(20.0, 0.0, 0.0)
        ));

        // 1. Sensor volume probe stays active & un-offset.
        let sensor_spec = Gi3dProbeGridSpec {
            origin: [0.0, 0.0, 0.0],
            dims: [1, 1, 1],
            spacing: [1.0, 1.0, 1.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.5,
        };
        let sensor_grid = place_gi_probes_from_static_colliders(&static_set, &sensor_spec)
            .expect("sensor probe grid");
        assert_eq!(sensor_grid.active_count, 1);
        assert!(!sensor_grid.probes[0].was_offset);

        // 2. Deeply trapped probe inside thick solid block becomes active = false.
        let trapped_spec = Gi3dProbeGridSpec {
            origin: [20.0, 0.0, 0.0],
            dims: [1, 1, 1],
            spacing: [1.0, 1.0, 1.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.5,
        };
        let trapped_grid = place_gi_probes_from_static_colliders(&static_set, &trapped_spec)
            .expect("trapped probe grid");
        assert_eq!(trapped_grid.active_count, 0);
        assert_eq!(trapped_grid.inactive_count, 1);
        assert!(!trapped_grid.probes[0].active);
    }

    #[test]
    fn probe_cache_key_tracks_translation_rotation_scale_and_spec_changes() {
        let spec_a = Gi3dProbeGridSpec::from_bounds(
            [-4.0, 0.0, -4.0],
            [4.0, 4.0, 4.0],
            2.0,
            GI3D_MIN_PROBE_CLEARANCE_M,
        )
        .expect("spec_a");
        let spec_b = Gi3dProbeGridSpec::from_bounds(
            [-4.0, 0.0, -4.0],
            [4.0, 4.0, 4.0],
            1.0,
            GI3D_MIN_PROBE_CLEARANCE_M,
        )
        .expect("spec_b");

        let build_set = |pos: Vec3, rot: Quat, half_extents: Vec3| -> StaticColliderSet3D {
            let mut b = StaticColliderSet3D::builder();
            b.add_collider(StaticColliderSpec3D::cuboid(pos, half_extents).with_rotation(rot));
            b.build().expect("build static set")
        };

        let base_a = build_set(
            Vec3::new(0.0, 1.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(1.0, 1.0, 0.2),
        );
        let base_dup = build_set(
            Vec3::new(-0.0, 1.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(1.0, 1.0, 0.2),
        );
        let translated = build_set(
            Vec3::new(0.5, 1.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(1.0, 1.0, 0.2),
        );
        let rotated = build_set(
            Vec3::new(0.0, 1.0, 0.0),
            Quat::from_rotation_y(core::f32::consts::FRAC_PI_4),
            Vec3::new(1.0, 1.0, 0.2),
        );
        let scaled = build_set(
            Vec3::new(0.0, 1.0, 0.0),
            Quat::IDENTITY,
            Vec3::new(2.0, 1.0, 0.2),
        );

        let k_base = Gi3dProbeCacheKey::new(&base_a, &spec_a);
        let k_dup = Gi3dProbeCacheKey::new(&base_dup, &spec_a);
        let k_translated = Gi3dProbeCacheKey::new(&translated, &spec_a);
        let k_rotated = Gi3dProbeCacheKey::new(&rotated, &spec_a);
        let k_scaled = Gi3dProbeCacheKey::new(&scaled, &spec_a);
        let k_spec_b = Gi3dProbeCacheKey::new(&base_a, &spec_b);

        assert_eq!(k_base, k_dup, "identical static sets must match cache key");
        assert_ne!(
            k_base, k_translated,
            "translation must invalidate cache key"
        );
        assert_ne!(k_base, k_rotated, "rotation must invalidate cache key");
        assert_ne!(
            k_base, k_scaled,
            "scale/shape change must invalidate cache key"
        );
        assert_ne!(
            k_base, k_spec_b,
            "grid spec change must invalidate cache key"
        );
    }

    #[test]
    fn crossed_overlapping_closed_trimesh_boxes_classify_overlap_inside() {
        // Two 0.4 m thick closed outward-wound walls intersecting in a `+` at the origin.
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        append_closed_box(&mut verts, &mut indices, [-2.0, 0.0, -0.2], [2.0, 3.0, 0.2]);
        append_closed_box(&mut verts, &mut indices, [-0.2, 0.0, -2.0], [0.2, 3.0, 2.0]);
        let cooked = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: verts,
                indices,
            },
        };
        let shape = cooked
            .to_rapier_shared_shape(Vec3::ONE)
            .expect("hydrate crossed walls trimesh");
        let mut b = StaticColliderSet3D::builder();
        b.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, shape));
        let static_set = b.build().expect("build crossed walls static set");

        // Overlap center (0, 1.5, 0) crosses 2 outward faces per ray -> signed winding = +2 -> INSIDE.
        assert!(
            is_point_inside_static_colliders(&static_set, Vec3::new(0.0, 1.5, 0.0)),
            "overlap center of crossed closed boxes must be classified INSIDE"
        );
        // Outside open quadrant must be OUTSIDE.
        assert!(
            !is_point_inside_static_colliders(&static_set, Vec3::new(1.0, 1.5, 1.0)),
            "open quadrant outside crossed walls must be OUTSIDE"
        );

        // With tiny max_offset_m, probe at overlap center cannot escape -> deactivated (0 active inside).
        let trapped_spec = Gi3dProbeGridSpec {
            origin: [0.0, 1.5, 0.0],
            dims: [1, 1, 1],
            spacing: [1.0, 1.0, 1.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.05,
        };
        let trapped_grid = place_gi_probes_from_static_colliders(&static_set, &trapped_spec)
            .expect("place trapped overlap probe");
        assert_eq!(trapped_grid.active_count, 0);
        assert_eq!(trapped_grid.inactive_count, 1);

        // With sufficient max_offset_m, probe pushes out with 0 active probes inside and >= 0.10 m clearance.
        let escape_spec = Gi3dProbeGridSpec {
            origin: [0.0, 1.5, 0.0],
            dims: [1, 1, 1],
            spacing: [1.0, 1.0, 1.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.75,
        };
        let escape_grid = place_gi_probes_from_static_colliders(&static_set, &escape_spec)
            .expect("place escaping overlap probe");
        for probe in escape_grid.probes.iter().filter(|p| p.active) {
            let pt = Vec3::from_array(probe.resolved_pos);
            assert!(!is_point_inside_static_colliders(&static_set, pt));
            let sample = query_static_signed_clearance(&static_set, pt);
            assert!(sample.unsigned_distance_m >= GI3D_MIN_PROBE_CLEARANCE_M);
        }

        // Verify a single inward-wound room shell (signed winding = -1) is NOT classified solid.
        let mut rverts = Vec::new();
        let mut rtris = Vec::new();
        append_closed_box(&mut rverts, &mut rtris, [-2.0, 0.0, -2.0], [2.0, 3.0, 2.0]);
        let inward_indices: Vec<[u32; 3]> = rtris.into_iter().map(|[a, b, c]| [a, c, b]).collect();
        let inward_shape = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: rverts,
                indices: inward_indices,
            },
        }
        .to_rapier_shared_shape(Vec3::ONE)
        .expect("hydrate inward room shell");
        let mut rb = StaticColliderSet3D::builder();
        rb.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, inward_shape));
        let inward_set = rb.build().expect("build inward room shell set");
        assert!(
            !is_point_inside_static_colliders(&inward_set, Vec3::new(0.0, 1.5, 0.0)),
            "single inward-wound room shell must NOT classify room interior as solid"
        );
    }

    #[test]
    fn trimesh_with_closed_wall_and_detached_open_floor_quad_classifies_per_component() {
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        // Component 1: thick closed wall box [-0.5, 0.0, -2.0] .. [0.5, 3.0, 2.0].
        append_closed_box(&mut verts, &mut indices, [-0.5, 0.0, -2.0], [0.5, 3.0, 2.0]);
        // Component 2: detached open single-sided floor quad at y = 0.0 over X in [2.0, 6.0].
        let qbase = verts.len() as u32;
        verts.extend_from_slice(&[
            [2.0, 0.0, -2.0],
            [6.0, 0.0, -2.0],
            [6.0, 0.0, 2.0],
            [2.0, 0.0, 2.0],
        ]);
        indices.push([qbase, qbase + 2, qbase + 1]);
        indices.push([qbase, qbase + 3, qbase + 2]);

        let shape = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: verts,
                indices,
            },
        }
        .to_rapier_shared_shape(Vec3::ONE)
        .expect("hydrate mixed closed+open trimesh");
        let mut b = StaticColliderSet3D::builder();
        b.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, shape));
        let static_set = b.build().expect("build mixed trimesh static set");

        // Probe deep inside the thick wall (0.5 m from surface) MUST still be classified inside.
        assert!(
            is_point_inside_static_colliders(&static_set, Vec3::new(0.0, 1.5, 0.0)),
            "closed wall component must remain classified INSIDE despite detached open quad"
        );
        // Probe above the open floor quad must NOT be inside.
        assert!(
            !is_point_inside_static_colliders(&static_set, Vec3::new(4.0, 0.5, 0.0)),
            "probe above open floor quad must be OUTSIDE"
        );

        // Deeply trapped probe inside wall deactivates when max_offset_m < 0.5 m.
        let wall_spec = Gi3dProbeGridSpec {
            origin: [0.0, 1.5, 0.0],
            dims: [1, 1, 1],
            spacing: [1.0, 1.0, 1.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.20,
        };
        let wall_grid = place_gi_probes_from_static_colliders(&static_set, &wall_spec)
            .expect("place wall probe");
        assert_eq!(wall_grid.active_count, 0);
        assert_eq!(wall_grid.inactive_count, 1);

        // Probe above open floor quad (>= 0.10 m) stays active and un-offset.
        let floor_spec = Gi3dProbeGridSpec {
            origin: [4.0, 0.5, 0.0],
            dims: [1, 1, 1],
            spacing: [1.0, 1.0, 1.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.50,
        };
        let floor_grid = place_gi_probes_from_static_colliders(&static_set, &floor_spec)
            .expect("place floor probe");
        assert_eq!(floor_grid.active_count, 1);
        assert!(!floor_grid.probes[0].was_offset);
        assert!(floor_grid.probes[0].min_clearance_m >= GI3D_MIN_PROBE_CLEARANCE_M);
    }

    #[test]
    fn trimesh_with_face_and_edge_adjacent_closed_boxes_classifies_both_inside() {
        // 1. Face-adjacent closed boxes sharing the X = 0 face (shared edges have incidence 4,
        //    balanced 2 forward / 2 reverse).
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        append_closed_box(&mut verts, &mut indices, [-1.0, 0.0, -1.0], [0.0, 2.0, 1.0]);
        append_closed_box(&mut verts, &mut indices, [0.0, 0.0, -1.0], [1.0, 2.0, 1.0]);
        let shape = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: verts,
                indices,
            },
        }
        .to_rapier_shared_shape(Vec3::ONE)
        .expect("hydrate face-adjacent boxes trimesh");
        let mut b = StaticColliderSet3D::builder();
        b.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, shape));
        let face_adj_set = b.build().expect("build face-adjacent boxes static set");

        assert!(
            is_point_inside_static_colliders(&face_adj_set, Vec3::new(-0.5, 1.0, 0.0)),
            "probe inside left face-adjacent box must be INSIDE"
        );
        assert!(
            is_point_inside_static_colliders(&face_adj_set, Vec3::new(0.5, 1.0, 0.0)),
            "probe inside right face-adjacent box must be INSIDE"
        );
        assert!(
            !is_point_inside_static_colliders(&face_adj_set, Vec3::new(0.0, 3.0, 0.0)),
            "probe above face-adjacent boxes must be OUTSIDE"
        );

        // 2. Edge-adjacent closed boxes sharing the vertical edge X = 0, Z = 0 (incidence 4,
        //    balanced 2 forward / 2 reverse).
        let mut everts = Vec::new();
        let mut eindices = Vec::new();
        append_closed_box(
            &mut everts,
            &mut eindices,
            [-1.0, 0.0, -1.0],
            [0.0, 2.0, 0.0],
        );
        append_closed_box(&mut everts, &mut eindices, [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]);
        let eshape = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: everts,
                indices: eindices,
            },
        }
        .to_rapier_shared_shape(Vec3::ONE)
        .expect("hydrate edge-adjacent boxes trimesh");
        let mut eb = StaticColliderSet3D::builder();
        eb.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, eshape));
        let edge_adj_set = eb.build().expect("build edge-adjacent boxes static set");

        assert!(
            is_point_inside_static_colliders(&edge_adj_set, Vec3::new(-0.5, 1.0, -0.5)),
            "probe inside first edge-adjacent box must be INSIDE"
        );
        assert!(
            is_point_inside_static_colliders(&edge_adj_set, Vec3::new(0.5, 1.0, 0.5)),
            "probe inside second edge-adjacent box must be INSIDE"
        );
        assert!(
            !is_point_inside_static_colliders(&edge_adj_set, Vec3::new(0.5, 1.0, -0.5)),
            "probe in empty adjacent quadrant must be OUTSIDE"
        );
    }

    /// Minimal deterministic `serde::Deserializer` value tree used in unit tests to construct a
    /// real Rapier `HeightField` `SharedShape` without adding a direct `rapier3d` dependency to
    /// `tethys-render`.
    #[derive(Clone, Debug)]
    enum TestDeVal {
        F32(f32),
        U8(u8),
        Usize(usize),
        Seq(Vec<TestDeVal>),
        Map(Vec<(&'static str, TestDeVal)>),
        EnumVariant(&'static str, Box<TestDeVal>),
    }

    #[derive(Debug)]
    struct TestDeErr(String);

    impl core::fmt::Display for TestDeErr {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for TestDeErr {}

    impl serde::de::Error for TestDeErr {
        fn custom<T: core::fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct TestSeqAccess(std::vec::IntoIter<TestDeVal>);

    impl<'de> serde::de::SeqAccess<'de> for TestSeqAccess {
        type Error = TestDeErr;
        fn next_element_seed<T: serde::de::DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, Self::Error> {
            match self.0.next() {
                Some(v) => seed.deserialize(v).map(Some),
                None => Ok(None),
            }
        }
    }

    struct TestMapAccess {
        iter: std::vec::IntoIter<(&'static str, TestDeVal)>,
        pending_val: Option<TestDeVal>,
    }

    impl<'de> serde::de::MapAccess<'de> for TestMapAccess {
        type Error = TestDeErr;
        fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, Self::Error> {
            match self.iter.next() {
                Some((k, v)) => {
                    self.pending_val = Some(v);
                    seed.deserialize(serde::de::value::StrDeserializer::<TestDeErr>::new(k))
                        .map(Some)
                }
                None => Ok(None),
            }
        }
        fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, Self::Error> {
            let val = self
                .pending_val
                .take()
                .ok_or_else(|| TestDeErr("missing map value".to_owned()))?;
            seed.deserialize(val)
        }
    }

    struct TestEnumAccess(&'static str, TestDeVal);

    impl<'de> serde::de::EnumAccess<'de> for TestEnumAccess {
        type Error = TestDeErr;
        type Variant = TestVariantAccess;
        fn variant_seed<V: serde::de::DeserializeSeed<'de>>(
            self,
            seed: V,
        ) -> Result<(V::Value, Self::Variant), Self::Error> {
            let v =
                seed.deserialize(serde::de::value::StrDeserializer::<TestDeErr>::new(self.0))?;
            Ok((v, TestVariantAccess(self.1)))
        }
    }

    struct TestVariantAccess(TestDeVal);

    impl<'de> serde::de::VariantAccess<'de> for TestVariantAccess {
        type Error = TestDeErr;
        fn unit_variant(self) -> Result<(), Self::Error> {
            Err(TestDeErr("unexpected unit variant".to_owned()))
        }
        fn newtype_variant_seed<T: serde::de::DeserializeSeed<'de>>(
            self,
            seed: T,
        ) -> Result<T::Value, Self::Error> {
            seed.deserialize(self.0)
        }
        fn tuple_variant<V: serde::de::Visitor<'de>>(
            self,
            _len: usize,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            serde::Deserializer::deserialize_seq(self.0, visitor)
        }
        fn struct_variant<V: serde::de::Visitor<'de>>(
            self,
            _fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            serde::Deserializer::deserialize_map(self.0, visitor)
        }
    }

    impl<'de> serde::Deserializer<'de> for TestDeVal {
        type Error = TestDeErr;

        fn deserialize_any<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self {
                Self::F32(v) => visitor.visit_f32(v),
                Self::U8(v) => visitor.visit_u8(v),
                Self::Usize(v) => visitor.visit_u64(v as u64),
                Self::Seq(items) => visitor.visit_seq(TestSeqAccess(items.into_iter())),
                Self::Map(entries) => visitor.visit_map(TestMapAccess {
                    iter: entries.into_iter(),
                    pending_val: None,
                }),
                Self::EnumVariant(name, payload) => {
                    visitor.visit_enum(TestEnumAccess(name, *payload))
                }
            }
        }

        fn deserialize_newtype_struct<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            visitor.visit_newtype_struct(self)
        }

        fn deserialize_enum<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            _variants: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self {
                Self::EnumVariant(name, payload) => {
                    visitor.visit_enum(TestEnumAccess(name, *payload))
                }
                other => Err(TestDeErr(format!("expected enum variant, got {other:?}"))),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
            option unit unit_struct seq tuple tuple_struct map struct identifier ignored_any
        }
    }

    #[test]
    fn heightfield_valley_probe_remains_active_and_not_trapped_in_aabb() {
        // 3x3 HeightField over X in [-4, 4], Z in [-4, 4] with perimeter ridge at y = 4.0 and
        // valley floor center at y = 0.0. Its AABB spans y in [0.0, 4.0], so an AABB fallback
        // would falsely classify the valley probe at (0, 1.5, 0) as deeply trapped inside!
        let heights_col_major = vec![
            4.0_f32, 4.0, 4.0, // col 0
            4.0, 0.0, 4.0, // col 1 (center = 0.0)
            4.0, 4.0, 4.0, // col 2
        ];
        let status_cells = vec![0_u8; 4]; // (nrows - 1) * (ncols - 1) = 2 * 2 = 4

        let hf_val = TestDeVal::EnumVariant(
            "HeightField",
            Box::new(TestDeVal::Map(vec![
                (
                    "heights",
                    TestDeVal::Seq(vec![
                        TestDeVal::Seq(heights_col_major.into_iter().map(TestDeVal::F32).collect()),
                        TestDeVal::Usize(3),
                        TestDeVal::Usize(3),
                    ]),
                ),
                (
                    "status",
                    TestDeVal::Seq(vec![
                        TestDeVal::Seq(status_cells.into_iter().map(TestDeVal::U8).collect()),
                        TestDeVal::Usize(2),
                        TestDeVal::Usize(2),
                    ]),
                ),
                (
                    "scale",
                    TestDeVal::Seq(vec![
                        TestDeVal::F32(8.0),
                        TestDeVal::F32(1.0),
                        TestDeVal::F32(8.0),
                    ]),
                ),
                (
                    "aabb",
                    TestDeVal::Map(vec![
                        (
                            "mins",
                            TestDeVal::Seq(vec![
                                TestDeVal::F32(-4.0),
                                TestDeVal::F32(0.0),
                                TestDeVal::F32(-4.0),
                            ]),
                        ),
                        (
                            "maxs",
                            TestDeVal::Seq(vec![
                                TestDeVal::F32(4.0),
                                TestDeVal::F32(4.0),
                                TestDeVal::F32(4.0),
                            ]),
                        ),
                    ]),
                ),
                ("num_triangles", TestDeVal::Usize(8)),
                ("flags", TestDeVal::U8(0)),
            ])),
        );

        let mut b = StaticColliderSet3D::builder();
        b.add_collider(StaticColliderSpec3D::custom_shape(
            Vec3::ZERO,
            serde::Deserialize::deserialize(hf_val).expect("deserialize HeightField SharedShape"),
        ));
        let static_set = b.build().expect("build HeightField static set");
        assert!(
            static_set.entries()[0].shape.as_heightfield().is_some(),
            "test collider must be a real Rapier HeightField"
        );

        // Valley probe at (0.0, 1.5, 0.0) is inside the HeightField AABB [0..4] in Y, but well
        // above the terrain surface (>= 0.10 m) -> MUST NOT be inside and MUST stay active!
        assert!(
            !is_point_inside_static_colliders(&static_set, Vec3::new(0.0, 1.5, 0.0)),
            "HeightField valley probe must NOT be classified inside solid AABB"
        );
        let valley_spec = Gi3dProbeGridSpec {
            origin: [0.0, 1.5, 0.0],
            dims: [1, 1, 1],
            spacing: [1.0, 1.0, 1.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.5,
        };
        let valley_grid = place_gi_probes_from_static_colliders(&static_set, &valley_spec)
            .expect("place HeightField valley probe");
        assert_eq!(valley_grid.active_count, 1);
        assert!(valley_grid.probes[0].active);
        assert!(!valley_grid.probes[0].was_offset);
        assert!(valley_grid.probes[0].min_clearance_m >= GI3D_MIN_PROBE_CLEARANCE_M);

        // Probe too close to the valley floor (0.03 m above y = 0) MUST push out to >= 0.10 m.
        let near_floor_spec = Gi3dProbeGridSpec {
            origin: [0.0, 0.03, 0.0],
            dims: [1, 1, 1],
            spacing: [1.0, 1.0, 1.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.5,
        };
        let near_grid = place_gi_probes_from_static_colliders(&static_set, &near_floor_spec)
            .expect("place near-terrain HeightField probe");
        assert_eq!(near_grid.active_count, 1);
        assert!(near_grid.probes[0].was_offset);
        assert!(near_grid.probes[0].min_clearance_m >= GI3D_MIN_PROBE_CLEARANCE_M);
    }

    #[test]
    fn probe_cache_key_invalidates_compound_with_identical_outer_aabb_and_different_inner_doorway()
    {
        let box_corners = |min: [f32; 3], max: [f32; 3]| -> Vec<[f32; 3]> {
            let [x0, y0, z0] = min;
            let [x1, y1, z1] = max;
            vec![
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ]
        };

        // Both compounds share the exact same outer AABB [-2, -2, -2] .. [2, 2, 2] via floor and
        // ceiling slabs, but differ in their inner doorway partition cuboids.
        let compound_a = CookedCollider {
            shape: CookedColliderShape::CompoundVhacd {
                hulls: vec![
                    box_corners([-2.0, -2.0, -2.0], [2.0, -1.8, 2.0]),
                    box_corners([-2.0, 1.8, -2.0], [2.0, 2.0, 2.0]),
                    // Inner doorway centered at X = 0.0 (gap in [-0.5, 0.5]).
                    box_corners([-2.0, -1.8, -0.2], [-0.5, 1.8, 0.2]),
                    box_corners([0.5, -1.8, -0.2], [2.0, 1.8, 0.2]),
                ],
                volumetric_error_ratio: 0.0,
            },
        }
        .to_rapier_shared_shape(Vec3::ONE)
        .expect("hydrate compound A");

        let compound_b = CookedCollider {
            shape: CookedColliderShape::CompoundVhacd {
                hulls: vec![
                    box_corners([-2.0, -2.0, -2.0], [2.0, -1.8, 2.0]),
                    box_corners([-2.0, 1.8, -2.0], [2.0, 2.0, 2.0]),
                    // Inner doorway shifted to X in [0.0, 1.0].
                    box_corners([-2.0, -1.8, -0.2], [0.0, 1.8, 0.2]),
                    box_corners([1.0, -1.8, -0.2], [2.0, 1.8, 0.2]),
                ],
                volumetric_error_ratio: 0.0,
            },
        }
        .to_rapier_shared_shape(Vec3::ONE)
        .expect("hydrate compound B");

        assert!(compound_a.as_compound().is_some());
        assert!(compound_b.as_compound().is_some());

        let mut ba = StaticColliderSet3D::builder();
        ba.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, compound_a));
        let set_a = ba.build().expect("build compound set A");

        let mut bb = StaticColliderSet3D::builder();
        bb.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, compound_b));
        let set_b = bb.build().expect("build compound set B");

        // Confirm identical outer AABB on both sets.
        assert_eq!(set_a.entries()[0].half_extents, [2.0, 2.0, 2.0]);
        assert_eq!(set_b.entries()[0].half_extents, [2.0, 2.0, 2.0]);

        let spec = Gi3dProbeGridSpec::from_bounds(
            [-2.0, -2.0, -2.0],
            [2.0, 2.0, 2.0],
            1.0,
            GI3D_MIN_PROBE_CLEARANCE_M,
        )
        .expect("valid spec");

        let key_a = Gi3dProbeCacheKey::new(&set_a, &spec);
        let key_b = Gi3dProbeCacheKey::new(&set_b, &spec);
        assert_ne!(
            key_a, key_b,
            "Compound colliders with identical outer AABB but different inner doorway children MUST produce different Gi3dProbeCacheKeys"
        );
    }

    #[test]
    fn inward_room_shell_with_inner_outward_pillar_classifies_pillar_inside_and_room_air_outside() {
        let mut verts = Vec::new();
        let mut indices = Vec::new();

        // Component 1: lone inward-wound room shell [-6, -6, -6] .. [6, 6, 6].
        let mut room_indices = Vec::new();
        append_closed_box(
            &mut verts,
            &mut room_indices,
            [-6.0, -6.0, -6.0],
            [6.0, 6.0, 6.0],
        );
        indices.extend(room_indices.into_iter().map(|[a, b, c]| [a, c, b]));

        // Component 2: closed outward-wound pillar [-0.5, -6, -0.5] .. [0.5, 6, 0.5].
        append_closed_box(
            &mut verts,
            &mut indices,
            [-0.5, -6.0, -0.5],
            [0.5, 6.0, 0.5],
        );

        let shape = CookedCollider {
            shape: CookedColliderShape::TriMeshStatic {
                vertices: verts,
                indices,
            },
        }
        .to_rapier_shared_shape(Vec3::ONE)
        .expect("hydrate inward room shell + outward pillar trimesh");
        let mut b = StaticColliderSet3D::builder();
        b.add_collider(StaticColliderSpec3D::custom_shape(Vec3::ZERO, shape));
        let static_set = b.build().expect("build inward room + pillar static set");

        assert!(
            is_point_inside_static_colliders(&static_set, Vec3::new(0.0, 0.0, 0.0)),
            "pillar center [0, 0, 0] must be classified INSIDE"
        );
        assert!(
            !is_point_inside_static_colliders(&static_set, Vec3::new(3.0, 0.0, 0.0)),
            "open room air [3, 0, 0] must be classified OUTSIDE"
        );

        let spec = Gi3dProbeGridSpec {
            origin: [-4.0, -2.0, -4.0],
            dims: [5, 3, 5],
            spacing: [2.0, 2.0, 2.0],
            min_clearance_m: GI3D_MIN_PROBE_CLEARANCE_M,
            max_offset_m: 0.25,
        };
        let grid = place_gi_probes_from_static_colliders(&static_set, &spec)
            .expect("place probes in inward room with pillar");

        let active_inside_pillar = grid
            .probes
            .iter()
            .filter(|p| p.active)
            .filter(|p| {
                let [x, y, z] = p.resolved_pos;
                x.abs() < 0.5 && y.abs() < 6.0 && z.abs() < 0.5
            })
            .count();
        assert_eq!(
            active_inside_pillar, 0,
            "0 active probes may remain inside the outward pillar"
        );
        for probe in grid.probes.iter().filter(|p| p.active) {
            let pt = Vec3::from_array(probe.resolved_pos);
            assert!(!is_point_inside_static_colliders(&static_set, pt));
            assert!(probe.min_clearance_m >= GI3D_MIN_PROBE_CLEARANCE_M);
        }
        assert!(
            !grid
                .probe_at([2, 1, 2])
                .expect("pillar center probe")
                .active
        );
        assert!(grid.active_count > 0, "room air probes must remain active");
        assert!(
            grid.probe_at([3, 1, 2]).expect("room air probe").active,
            "room air probe at [2, 0, 0] must remain active"
        );
    }
}
