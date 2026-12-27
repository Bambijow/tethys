//! Deterministic 2D walkable grid generation from [`StaticColliderSet2D`], corner-safe 8-way A*
//! pathfinding, supercover DDA line-of-sight smoothing, and canonical BLAKE3 topology hashing.

use core::f32::consts::SQRT_2;

use rapier2d::geometry::{Ball, Capsule, Segment, SharedShape};
use rapier2d::math::Isometry;
use rapier2d::na::{Point2, Translation2};
use rapier2d::parry::query::intersection_test;
use tethys_core::math::{canonicalize_zero_f32, ensure_finite_f32};
use tethys_core::{StateHash, StateHasher};

use crate::components::PhysicsPlane;
use crate::error::{SimError, SimResult};
use crate::nav::astar::run_astar;
use crate::nav::{
    NavPathResult, NavQueryConfig, canonical_point3, float_to_ordered_u32, is_finite_point3,
};
use crate::physics::StaticColliderSet2D;

/// Configuration for rasterizing a [`NavGrid2D`] from a [`StaticColliderSet2D`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavGrid2DConfig {
    /// Grid cell side length in meters (`> 0.0`, default `0.5`).
    pub cell_size: f32,
    /// Agent clearance inflation radius in meters (`>= 0.0`, default `0.35`).
    pub agent_radius: f32,
    /// Projection plane mapping 2D grid coordinates into 3D world space (default [`PhysicsPlane::XY`]).
    pub plane: PhysicsPlane,
    /// Optional explicit minimum 2D world bounds `[min_u, min_v]`.
    pub bounds_min: Option<[f32; 2]>,
    /// Optional explicit maximum 2D world bounds `[max_u, max_v]`.
    pub bounds_max: Option<[f32; 2]>,
    /// Margin added around auto-computed collider bounds when explicit bounds are omitted (default `2.0`).
    pub bounds_margin: f32,
    /// Enables 8-connected diagonal transitions (strictly without corner-cutting; default `true`).
    pub allow_diagonal: bool,
    /// Excludes [`ColliderFlags::SENSOR`](crate::ColliderFlags::SENSOR) entries from blocking cells (default `true`).
    pub ignore_sensors: bool,
    /// Excludes [`ColliderFlags::ONE_WAY`](crate::ColliderFlags::ONE_WAY) entries from blocking cells (default `true`).
    pub ignore_one_way: bool,
    /// Hard cap on total rasterized cells `width * height` (default `262_144`).
    pub max_cells: usize,
}

impl Default for NavGrid2DConfig {
    fn default() -> Self {
        Self {
            cell_size: 0.5,
            agent_radius: 0.35,
            plane: PhysicsPlane::XY,
            bounds_min: None,
            bounds_max: None,
            bounds_margin: 2.0,
            allow_diagonal: true,
            ignore_sensors: true,
            ignore_one_way: true,
            max_cells: 262_144,
        }
    }
}

impl NavGrid2DConfig {
    /// Validates all fields and returns a canonicalized copy (`-0.0 -> +0.0`).
    pub fn validate_and_canonicalize(mut self) -> SimResult<Self> {
        self.cell_size = canonicalize_zero_f32(ensure_finite_f32(
            self.cell_size,
            "NavGrid2DConfig::cell_size",
        )?);
        self.agent_radius = canonicalize_zero_f32(ensure_finite_f32(
            self.agent_radius,
            "NavGrid2DConfig::agent_radius",
        )?);
        self.bounds_margin = canonicalize_zero_f32(ensure_finite_f32(
            self.bounds_margin,
            "NavGrid2DConfig::bounds_margin",
        )?);
        if self.cell_size <= 0.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavGrid2DConfig::cell_size must be strictly positive",
            });
        }
        if self.agent_radius < 0.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavGrid2DConfig::agent_radius must be non-negative",
            });
        }
        if self.bounds_margin < 0.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavGrid2DConfig::bounds_margin must be non-negative",
            });
        }
        if self.max_cells == 0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavGrid2DConfig::max_cells must be strictly positive",
            });
        }
        if let Some(ref mut bmin) = self.bounds_min {
            bmin[0] = canonicalize_zero_f32(ensure_finite_f32(
                bmin[0],
                "NavGrid2DConfig::bounds_min[0]",
            )?);
            bmin[1] = canonicalize_zero_f32(ensure_finite_f32(
                bmin[1],
                "NavGrid2DConfig::bounds_min[1]",
            )?);
        }
        if let Some(ref mut bmax) = self.bounds_max {
            bmax[0] = canonicalize_zero_f32(ensure_finite_f32(
                bmax[0],
                "NavGrid2DConfig::bounds_max[0]",
            )?);
            bmax[1] = canonicalize_zero_f32(ensure_finite_f32(
                bmax[1],
                "NavGrid2DConfig::bounds_max[1]",
            )?);
        }
        Ok(self)
    }
}

const EDGE_LEFT: u8 = 1 << 0;
const EDGE_RIGHT: u8 = 1 << 1;
const EDGE_DOWN: u8 = 1 << 2;
const EDGE_UP: u8 = 1 << 3;
const EDGE_DOWN_LEFT: u8 = 1 << 4;
const EDGE_DOWN_RIGHT: u8 = 1 << 5;
const EDGE_UP_LEFT: u8 = 1 << 6;
const EDGE_UP_RIGHT: u8 = 1 << 7;

#[derive(Clone, Debug)]
struct SolidCollider2D {
    shape: SharedShape,
    isometry: Isometry<f32>,
    aabb_min: [f32; 2],
    aabb_max: [f32; 2],
}

/// Deterministic 2D walkable grid rasterized from a [`StaticColliderSet2D`].
#[derive(Clone, Debug)]
pub struct NavGrid2D {
    config: NavGrid2DConfig,
    origin: [f32; 2],
    width: usize,
    height: usize,
    walkable: Vec<bool>,
    passable_edges: Vec<u8>,
    solid_colliders: Vec<SolidCollider2D>,
    topology_hash: StateHash,
}

impl NavGrid2D {
    /// Deterministically builds a [`NavGrid2D`] from `static_colliders` using `config`.
    ///
    /// Rasterization evaluates every cell `(gx, gy)` in row-major order against all solid
    /// colliders, so the resulting walkable grid and [`Self::topology_hash`] are strictly
    /// invariant to collider insertion order.
    pub fn from_static_colliders(
        static_colliders: &StaticColliderSet2D,
        config: NavGrid2DConfig,
    ) -> SimResult<Self> {
        let config = config.validate_and_canonicalize()?;

        let solid_colliders: Vec<SolidCollider2D> = static_colliders
            .entries()
            .iter()
            .filter(|entry| {
                !(config.ignore_sensors && entry.is_sensor())
                    && !(config.ignore_one_way && entry.is_one_way())
            })
            .map(|entry| {
                let isometry = Isometry::from_parts(
                    Translation2::new(entry.position[0], entry.position[1]),
                    entry.rotation.to_unit_complex(),
                );
                SolidCollider2D {
                    shape: entry.shape.clone(),
                    isometry,
                    aabb_min: entry.aabb_min,
                    aabb_max: entry.aabb_max,
                }
            })
            .collect();

        let (auto_min, auto_max) = if solid_colliders.is_empty() {
            (None, None)
        } else {
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for collider in &solid_colliders {
                min_x = min_x.min(collider.aabb_min[0]);
                min_y = min_y.min(collider.aabb_min[1]);
                max_x = max_x.max(collider.aabb_max[0]);
                max_y = max_y.max(collider.aabb_max[1]);
            }
            (
                Some([
                    canonicalize_zero_f32(min_x - config.bounds_margin),
                    canonicalize_zero_f32(min_y - config.bounds_margin),
                ]),
                Some([
                    canonicalize_zero_f32(max_x + config.bounds_margin),
                    canonicalize_zero_f32(max_y + config.bounds_margin),
                ]),
            )
        };

        let bounds_min = config.bounds_min.or(auto_min);
        let bounds_max = config.bounds_max.or(auto_max);

        let (Some(bmin), Some(bmax)) = (bounds_min, bounds_max) else {
            let hash = compute_grid_hash(&config, [0.0, 0.0], 0, 0, &[], &[]);
            return Ok(Self {
                config,
                origin: [0.0, 0.0],
                width: 0,
                height: 0,
                walkable: Vec::new(),
                passable_edges: Vec::new(),
                solid_colliders,
                topology_hash: hash,
            });
        };

        if bmax[0] <= bmin[0] || bmax[1] <= bmin[1] {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavGrid2D bounds_max must be strictly greater than bounds_min on both axes",
            });
        }

        let width_f = ((bmax[0] - bmin[0]) / config.cell_size).ceil();
        let height_f = ((bmax[1] - bmin[1]) / config.cell_size).ceil();
        if !width_f.is_finite() || !height_f.is_finite() || width_f < 1.0 || height_f < 1.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavGrid2D dimensions overflowed or became invalid",
            });
        }
        let width = width_f as usize;
        let height = height_f as usize;
        let total_cells = width
            .checked_mul(height)
            .ok_or(SimError::InvalidNavigationConfig {
                reason: "NavGrid2D cell count overflowed usize",
            })?;
        if total_cells > config.max_cells || total_cells > (u32::MAX as usize) {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavGrid2D cell count exceeded max_cells limit",
            });
        }

        let origin = [
            canonicalize_zero_f32(bmin[0]),
            canonicalize_zero_f32(bmin[1]),
        ];
        let mut walkable = vec![true; total_cells];
        let agent_ball = (config.agent_radius > 0.0).then(|| Ball::new(config.agent_radius));
        let r_pad = config.agent_radius;

        for gy in 0..height {
            let cy = origin[1] + (gy as f32 + 0.5) * config.cell_size;
            let row_base = gy * width;
            for gx in 0..width {
                let cx = origin[0] + (gx as f32 + 0.5) * config.cell_size;
                let mut blocked = false;
                for collider in &solid_colliders {
                    if cx < collider.aabb_min[0] - r_pad
                        || cx > collider.aabb_max[0] + r_pad
                        || cy < collider.aabb_min[1] - r_pad
                        || cy > collider.aabb_max[1] + r_pad
                    {
                        continue;
                    }
                    let hits = if let Some(ref ball) = agent_ball {
                        let cell_iso = Isometry::translation(cx, cy);
                        intersection_test(
                            &collider.isometry,
                            collider.shape.as_ref(),
                            &cell_iso,
                            ball,
                        )
                        .unwrap_or(false)
                    } else {
                        collider
                            .shape
                            .contains_point(&collider.isometry, &Point2::new(cx, cy))
                    };
                    if hits {
                        blocked = true;
                        break;
                    }
                }
                walkable[row_base + gx] = !blocked;
            }
        }

        let mut passable_edges = vec![0u8; total_cells];
        let cs = config.cell_size;
        let center_of = |gx: usize, gy: usize| -> [f32; 2] {
            [
                origin[0] + (gx as f32 + 0.5) * cs,
                origin[1] + (gy as f32 + 0.5) * cs,
            ]
        };

        // Horizontal orthogonal edges (gx, gy) <-> (gx + 1, gy).
        for gy in 0..height {
            let row = gy * width;
            for gx in 0..width.saturating_sub(1) {
                let a_idx = row + gx;
                let b_idx = a_idx + 1;
                if walkable[a_idx]
                    && walkable[b_idx]
                    && segment_is_clear_2d(
                        center_of(gx, gy),
                        center_of(gx + 1, gy),
                        config.agent_radius,
                        &solid_colliders,
                    )
                {
                    passable_edges[a_idx] |= EDGE_RIGHT;
                    passable_edges[b_idx] |= EDGE_LEFT;
                }
            }
        }

        // Vertical orthogonal edges (gx, gy) <-> (gx, gy + 1).
        for gy in 0..height.saturating_sub(1) {
            let row = gy * width;
            let next_row = (gy + 1) * width;
            for gx in 0..width {
                let a_idx = row + gx;
                let b_idx = next_row + gx;
                if walkable[a_idx]
                    && walkable[b_idx]
                    && segment_is_clear_2d(
                        center_of(gx, gy),
                        center_of(gx, gy + 1),
                        config.agent_radius,
                        &solid_colliders,
                    )
                {
                    passable_edges[a_idx] |= EDGE_UP;
                    passable_edges[b_idx] |= EDGE_DOWN;
                }
            }
        }

        // Diagonal edges inside each 2x2 cell quad: require all 4 surrounding orthogonal edges
        // to be passable (strict corner-cut & thin-wall safety) plus clear diagonal sweep.
        for gy in 0..height.saturating_sub(1) {
            let row = gy * width;
            let next_row = (gy + 1) * width;
            for gx in 0..width.saturating_sub(1) {
                let bl = row + gx;
                let br = bl + 1;
                let tl = next_row + gx;
                let tr = tl + 1;
                let quad_ortho_clear = (passable_edges[bl] & EDGE_RIGHT) != 0
                    && (passable_edges[bl] & EDGE_UP) != 0
                    && (passable_edges[br] & EDGE_UP) != 0
                    && (passable_edges[tl] & EDGE_RIGHT) != 0;
                if !quad_ortho_clear {
                    continue;
                }
                if segment_is_clear_2d(
                    center_of(gx, gy),
                    center_of(gx + 1, gy + 1),
                    config.agent_radius,
                    &solid_colliders,
                ) {
                    passable_edges[bl] |= EDGE_UP_RIGHT;
                    passable_edges[tr] |= EDGE_DOWN_LEFT;
                }
                if segment_is_clear_2d(
                    center_of(gx + 1, gy),
                    center_of(gx, gy + 1),
                    config.agent_radius,
                    &solid_colliders,
                ) {
                    passable_edges[br] |= EDGE_UP_LEFT;
                    passable_edges[tl] |= EDGE_DOWN_RIGHT;
                }
            }
        }

        let topology_hash =
            compute_grid_hash(&config, origin, width, height, &walkable, &passable_edges);

        Ok(Self {
            config,
            origin,
            width,
            height,
            walkable,
            passable_edges,
            solid_colliders,
            topology_hash,
        })
    }

    /// Returns the validated configuration used to construct this grid.
    #[inline]
    pub const fn config(&self) -> NavGrid2DConfig {
        self.config
    }

    /// Returns the grid's projection [`PhysicsPlane`].
    #[inline]
    pub const fn plane(&self) -> PhysicsPlane {
        self.config.plane
    }

    /// Returns the world-space minimum corner `[origin_u, origin_v]` of cell `(0, 0)`.
    #[inline]
    pub const fn origin(&self) -> [f32; 2] {
        self.origin
    }

    /// Returns the grid width in cells.
    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Returns the grid height in cells.
    #[inline]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Returns the total number of cells (`width * height`).
    #[inline]
    pub fn cell_count(&self) -> usize {
        self.walkable.len()
    }

    /// Returns the number of walkable cells in the grid.
    pub fn walkable_cell_count(&self) -> usize {
        self.walkable.iter().filter(|&&w| w).count()
    }

    /// Returns the canonical 32-byte BLAKE3 topology hash of this grid.
    #[inline]
    pub const fn topology_hash(&self) -> StateHash {
        self.topology_hash
    }

    /// Returns `true` if grid cell `(gx, gy)` is in bounds and walkable.
    #[inline]
    pub fn is_cell_walkable(&self, gx: usize, gy: usize) -> bool {
        gx < self.width && gy < self.height && self.walkable[gy * self.width + gx]
    }

    #[inline]
    fn project_3d_to_2d(&self, point: [f32; 3]) -> ([f32; 2], f32) {
        match self.config.plane {
            PhysicsPlane::XY => (
                [
                    canonicalize_zero_f32(point[0]),
                    canonicalize_zero_f32(point[1]),
                ],
                canonicalize_zero_f32(point[2]),
            ),
            PhysicsPlane::XZ => (
                [
                    canonicalize_zero_f32(point[0]),
                    canonicalize_zero_f32(point[2]),
                ],
                canonicalize_zero_f32(point[1]),
            ),
        }
    }

    #[inline]
    fn unproject_2d_to_3d(&self, uv: [f32; 2], off_plane: f32) -> [f32; 3] {
        match self.config.plane {
            PhysicsPlane::XY => canonical_point3([uv[0], uv[1], off_plane]),
            PhysicsPlane::XZ => canonical_point3([uv[0], off_plane, uv[1]]),
        }
    }

    /// Returns the 2D center coordinates `[u, v]` of grid cell `(gx, gy)`.
    #[inline]
    pub fn cell_center_2d(&self, gx: usize, gy: usize) -> [f32; 2] {
        [
            canonicalize_zero_f32(self.origin[0] + (gx as f32 + 0.5) * self.config.cell_size),
            canonicalize_zero_f32(self.origin[1] + (gy as f32 + 0.5) * self.config.cell_size),
        ]
    }

    /// Returns the 3D world-space center of grid cell `(gx, gy)` on the grid's plane with
    /// off-plane coordinate `off_plane`.
    #[inline]
    pub fn cell_center_3d(&self, gx: usize, gy: usize, off_plane: f32) -> [f32; 3] {
        self.unproject_2d_to_3d(self.cell_center_2d(gx, gy), off_plane)
    }

    /// Converts a 2D world coordinate `[u, v]` to its enclosing cell `(gx, gy)`, if in bounds.
    pub fn world_to_cell_2d(&self, uv: [f32; 2]) -> Option<(usize, usize)> {
        if self.width == 0 || self.height == 0 || !uv[0].is_finite() || !uv[1].is_finite() {
            return None;
        }
        let fx = ((uv[0] - self.origin[0]) / self.config.cell_size).floor();
        let fy = ((uv[1] - self.origin[1]) / self.config.cell_size).floor();
        if !fx.is_finite() || !fy.is_finite() || fx < 0.0 || fy < 0.0 {
            return None;
        }
        let gx = fx as usize;
        let gy = fy as usize;
        if gx < self.width && gy < self.height {
            Some((gx, gy))
        } else {
            None
        }
    }

    #[inline]
    fn snap_radius(&self) -> f32 {
        (2.0 * self.config.cell_size).max(self.config.agent_radius * 3.0)
    }

    /// Resolves a 2D point to a walkable cell `(gx, gy)` and canonical snapped position `[u, v]`,
    /// snapping within [`Self::snap_radius`] when the point falls on a blocked or slightly
    /// out-of-bounds cell.
    fn resolve_or_snap_2d(&self, uv: [f32; 2]) -> Option<(usize, usize, [f32; 2])> {
        if self.width == 0 || self.height == 0 || !uv[0].is_finite() || !uv[1].is_finite() {
            return None;
        }
        if let Some((gx, gy)) = self.world_to_cell_2d(uv) {
            if self.is_cell_walkable(gx, gy) {
                return Some((
                    gx,
                    gy,
                    [canonicalize_zero_f32(uv[0]), canonicalize_zero_f32(uv[1])],
                ));
            }
        }

        let snap_r = self.snap_radius();
        let max_x = self.origin[0] + self.width as f32 * self.config.cell_size;
        let max_y = self.origin[1] + self.height as f32 * self.config.cell_size;
        if uv[0] < self.origin[0] - snap_r
            || uv[0] > max_x + snap_r
            || uv[1] < self.origin[1] - snap_r
            || uv[1] > max_y + snap_r
        {
            return None;
        }

        let snap_r_sq = snap_r * snap_r;
        let inv_cell = 1.0 / self.config.cell_size;
        let cx_f = ((uv[0] - self.origin[0]) * inv_cell).floor();
        let cy_f = ((uv[1] - self.origin[1]) * inv_cell).floor();
        if !cx_f.is_finite() || !cy_f.is_finite() {
            return None;
        }
        let pad_cells = ((snap_r * inv_cell).ceil() as isize).saturating_add(1);
        let cx_idx = cx_f as isize;
        let cy_idx = cy_f as isize;

        let min_gx = cx_idx.saturating_sub(pad_cells).max(0) as usize;
        let max_gx = cx_idx
            .saturating_add(pad_cells)
            .min(self.width as isize - 1);
        let min_gy = cy_idx.saturating_sub(pad_cells).max(0) as usize;
        let max_gy = cy_idx
            .saturating_add(pad_cells)
            .min(self.height as isize - 1);
        if max_gx < min_gx as isize || max_gy < min_gy as isize {
            return None;
        }
        let max_gx = max_gx as usize;
        let max_gy = max_gy as usize;

        #[derive(Copy, Clone)]
        struct SnapCandidate2D {
            rank: (u32, u32),
            gx: usize,
            gy: usize,
            center: [f32; 2],
        }

        let mut best: Option<SnapCandidate2D> = None;
        for gy in min_gy..=max_gy {
            for gx in min_gx..=max_gx {
                if !self.is_cell_walkable(gx, gy) {
                    continue;
                }
                let center = self.cell_center_2d(gx, gy);
                let dx = center[0] - uv[0];
                let dy = center[1] - uv[1];
                let dist_sq = dx * dx + dy * dy;
                if dist_sq > snap_r_sq {
                    continue;
                }
                let node_id = (gy * self.width + gx) as u32;
                let rank = (float_to_ordered_u32(dist_sq), node_id);
                if best.is_none_or(|b| rank < b.rank) {
                    best = Some(SnapCandidate2D {
                        rank,
                        gx,
                        gy,
                        center,
                    });
                }
            }
        }

        best.map(|b| (b.gx, b.gy, b.center))
    }

    /// Returns `true` if `point` is finite and maps to a walkable grid cell.
    pub fn is_walkable(&self, point: [f32; 3]) -> bool {
        if !is_finite_point3(point) {
            return false;
        }
        let (uv, _) = self.project_3d_to_2d(point);
        self.world_to_cell_2d(uv)
            .is_some_and(|(gx, gy)| self.is_cell_walkable(gx, gy))
    }

    /// Snaps `point` deterministically to the nearest walkable cell within bounded snap range,
    /// preserving the off-plane coordinate.
    pub fn nearest_point(&self, point: [f32; 3]) -> Option<[f32; 3]> {
        if !is_finite_point3(point) {
            return None;
        }
        let (uv, off_plane) = self.project_3d_to_2d(point);
        let (_, _, snapped) = self.resolve_or_snap_2d(uv)?;
        Some(self.unproject_2d_to_3d(snapped, off_plane))
    }

    #[inline]
    fn can_step_ortho(&self, gx: usize, gy: usize, dx: isize, dy: isize) -> bool {
        if gx >= self.width || gy >= self.height {
            return false;
        }
        let mask = self.passable_edges[gy * self.width + gx];
        match (dx, dy) {
            (-1, 0) => (mask & EDGE_LEFT) != 0,
            (1, 0) => (mask & EDGE_RIGHT) != 0,
            (0, -1) => (mask & EDGE_DOWN) != 0,
            (0, 1) => (mask & EDGE_UP) != 0,
            _ => false,
        }
    }

    #[inline]
    fn can_step_diag(&self, gx: usize, gy: usize, sx: isize, sy: isize) -> bool {
        if gx >= self.width || gy >= self.height {
            return false;
        }
        let mask = self.passable_edges[gy * self.width + gx];
        match (sx, sy) {
            (-1, -1) => (mask & EDGE_DOWN_LEFT) != 0,
            (1, -1) => (mask & EDGE_DOWN_RIGHT) != 0,
            (-1, 1) => (mask & EDGE_UP_LEFT) != 0,
            (1, 1) => (mask & EDGE_UP_RIGHT) != 0,
            _ => false,
        }
    }

    /// Tests exact geometric swept-capsule clearance for the 2D segment `a -> b` inflated by
    /// `radius` against all solid static colliders stored in this grid.
    #[inline]
    pub fn segment_is_clear_2d(&self, a: [f32; 2], b: [f32; 2], radius: f32) -> bool {
        segment_is_clear_2d(a, b, radius, &self.solid_colliders)
    }

    /// Checks exact integer supercover DDA line-of-sight and geometric swept-capsule clearance
    /// between walkable cell centers `a` and `b`.
    ///
    /// Returns `false` if the segment touches any blocked cell, crosses a thin-wall blocked edge,
    /// passes through a grid corner adjacent to a blocked cell, or violates `agent_radius`
    /// clearance against any solid static collider.
    pub fn has_line_of_sight(&self, a: (usize, usize), b: (usize, usize)) -> bool {
        if !self.is_cell_walkable(a.0, a.1) || !self.is_cell_walkable(b.0, b.1) {
            return false;
        }
        if a == b {
            return true;
        }

        let mut x = a.0 as isize;
        let mut y = a.1 as isize;
        let x1 = b.0 as isize;
        let y1 = b.1 as isize;

        let dx = x1 - x;
        let dy = y1 - y;
        let sx = dx.signum();
        let sy = dy.signum();
        let adx = dx.abs() as i64;
        let ady = dy.abs() as i64;

        if adx == 0 {
            while y != y1 {
                if !self.can_step_ortho(x as usize, y as usize, 0, sy) {
                    return false;
                }
                y += sy;
            }
        } else if ady == 0 {
            while x != x1 {
                if !self.can_step_ortho(x as usize, y as usize, sx, 0) {
                    return false;
                }
                x += sx;
            }
        } else {
            // Exact integer Amanatides-Woo supercover DDA scaled by `2 * adx * ady`.
            let mut t_max_x: i64 = ady;
            let mut t_max_y: i64 = adx;
            let t_delta_x: i64 = 2 * ady;
            let t_delta_y: i64 = 2 * adx;

            while x != x1 || y != y1 {
                if t_max_x < t_max_y {
                    if !self.can_step_ortho(x as usize, y as usize, sx, 0) {
                        return false;
                    }
                    x += sx;
                    t_max_x += t_delta_x;
                } else if t_max_y < t_max_x {
                    if !self.can_step_ortho(x as usize, y as usize, 0, sy) {
                        return false;
                    }
                    y += sy;
                    t_max_y += t_delta_y;
                } else {
                    // Exact grid corner crossing: must be passable diagonally (all 4 ortho edges + diag).
                    if !self.can_step_diag(x as usize, y as usize, sx, sy) {
                        return false;
                    }
                    x += sx;
                    y += sy;
                    t_max_x += t_delta_x;
                    t_max_y += t_delta_y;
                }
            }
        }

        self.segment_is_clear_2d(
            self.cell_center_2d(a.0, a.1),
            self.cell_center_2d(b.0, b.1),
            self.config.agent_radius,
        )
    }

    /// Checks continuous supercover DDA line-of-sight and exact swept-capsule clearance between
    /// two continuous 2D world points `a` and `b`, rejecting any segment that enters a blocked
    /// cell, crosses a blocked edge, or violates `agent_radius` clearance against solid colliders.
    fn has_continuous_line_of_sight_2d(&self, a: [f32; 2], b: [f32; 2]) -> bool {
        let Some((sx0, sy0)) = self.world_to_cell_2d(a) else {
            return false;
        };
        let Some((sx1, sy1)) = self.world_to_cell_2d(b) else {
            return false;
        };
        if !self.is_cell_walkable(sx0, sy0) || !self.is_cell_walkable(sx1, sy1) {
            return false;
        }
        if sx0 == sx1 && sy0 == sy1 {
            return self.segment_is_clear_2d(a, b, self.config.agent_radius);
        }

        let inv_cs = 1.0 / self.config.cell_size;
        let ax = (a[0] - self.origin[0]) * inv_cs;
        let ay = (a[1] - self.origin[1]) * inv_cs;
        let bx = (b[0] - self.origin[0]) * inv_cs;
        let by = (b[1] - self.origin[1]) * inv_cs;
        let dx = bx - ax;
        let dy = by - ay;

        let mut x = sx0 as isize;
        let mut y = sy0 as isize;
        let x1 = sx1 as isize;
        let y1 = sy1 as isize;

        let step_x: isize = if x1 > x {
            1
        } else if x1 < x {
            -1
        } else {
            0
        };
        let step_y: isize = if y1 > y {
            1
        } else if y1 < y {
            -1
        } else {
            0
        };

        let (mut t_max_x, t_delta_x) = if step_x > 0 && dx.abs() > 1e-12 {
            ((((x + 1) as f32) - ax) / dx, 1.0 / dx.abs())
        } else if step_x < 0 && dx.abs() > 1e-12 {
            (((x as f32) - ax) / dx, 1.0 / dx.abs())
        } else {
            (f32::INFINITY, f32::INFINITY)
        };

        let (mut t_max_y, t_delta_y) = if step_y > 0 && dy.abs() > 1e-12 {
            ((((y + 1) as f32) - ay) / dy, 1.0 / dy.abs())
        } else if step_y < 0 && dy.abs() > 1e-12 {
            (((y as f32) - ay) / dy, 1.0 / dy.abs())
        } else {
            (f32::INFINITY, f32::INFINITY)
        };

        let max_steps = ((x1 - x).abs() + (y1 - y).abs() + 2) as usize;
        for _ in 0..max_steps {
            if x == x1 && y == y1 {
                return self.segment_is_clear_2d(a, b, self.config.agent_radius);
            }
            if x != x1 && y != y1 && (t_max_x - t_max_y).abs() <= 1e-6 {
                if !self.can_step_diag(x as usize, y as usize, step_x, step_y) {
                    return false;
                }
                x += step_x;
                y += step_y;
                t_max_x += t_delta_x;
                t_max_y += t_delta_y;
            } else if x != x1 && (y == y1 || t_max_x < t_max_y) {
                if !self.can_step_ortho(x as usize, y as usize, step_x, 0) {
                    return false;
                }
                x += step_x;
                t_max_x += t_delta_x;
            } else if y != y1 {
                if !self.can_step_ortho(x as usize, y as usize, 0, step_y) {
                    return false;
                }
                y += step_y;
                t_max_y += t_delta_y;
            } else {
                break;
            }
        }

        x == x1 && y == y1 && self.segment_is_clear_2d(a, b, self.config.agent_radius)
    }

    fn smooth_cells(&self, cells: &[(usize, usize)]) -> Vec<(usize, usize)> {
        if cells.len() <= 2 {
            return cells.to_vec();
        }
        let mut smoothed = Vec::with_capacity(cells.len());
        let mut anchor = 0usize;
        smoothed.push(cells[anchor]);

        while anchor + 1 < cells.len() {
            let mut furthest = anchor + 1;
            for candidate in (anchor + 2..cells.len()).rev() {
                if self.has_line_of_sight(cells[anchor], cells[candidate]) {
                    furthest = candidate;
                    break;
                }
            }
            smoothed.push(cells[furthest]);
            anchor = furthest;
        }

        smoothed
    }

    /// Runs deterministic A* pathfinding from `start` to `goal` using `cfg`.
    pub fn find_path_with_config(
        &self,
        start: [f32; 3],
        goal: [f32; 3],
        cfg: NavQueryConfig,
    ) -> NavPathResult {
        self.find_path_internal(start, goal, cfg, None)
    }

    /// Diagnostic variant of [`Self::find_path_with_config`] that also records the exact
    /// expanded cell node IDs in order for determinism verification tests.
    pub fn find_path_with_trace(
        &self,
        start: [f32; 3],
        goal: [f32; 3],
        cfg: NavQueryConfig,
        expanded_trace: &mut Vec<u32>,
    ) -> NavPathResult {
        expanded_trace.clear();
        self.find_path_internal(start, goal, cfg, Some(expanded_trace))
    }

    fn find_path_internal(
        &self,
        start: [f32; 3],
        goal: [f32; 3],
        cfg: NavQueryConfig,
        expanded_trace: Option<&mut Vec<u32>>,
    ) -> NavPathResult {
        if !is_finite_point3(start) || !is_finite_point3(goal) || self.walkable.is_empty() {
            return NavPathResult::unreachable();
        }

        let (start_uv, off_plane) = self.project_3d_to_2d(start);
        let (goal_uv, _) = self.project_3d_to_2d(goal);

        let Some((sx, sy, start_snapped)) = self.resolve_or_snap_2d(start_uv) else {
            return NavPathResult::unreachable();
        };
        let Some((gx, gy, goal_snapped)) = self.resolve_or_snap_2d(goal_uv) else {
            return NavPathResult::unreachable();
        };

        let start_id = (sy * self.width + sx) as u32;
        let goal_id = (gy * self.width + gx) as u32;

        if start_id == goal_id {
            if !self.segment_is_clear_2d(start_snapped, goal_snapped, self.config.agent_radius) {
                return NavPathResult::unreachable();
            }
            let p_start = self.unproject_2d_to_3d(start_snapped, off_plane);
            let p_goal = self.unproject_2d_to_3d(goal_snapped, off_plane);
            let dx = p_goal[0] - p_start[0];
            let dy = p_goal[1] - p_start[1];
            let dz = p_goal[2] - p_start[2];
            let waypoints = if dx * dx + dy * dy + dz * dz <= 1e-10 {
                vec![p_goal]
            } else {
                vec![p_start, p_goal]
            };
            return NavPathResult {
                waypoints,
                nodes_expanded: 0,
                partial: false,
                cap_reached: false,
            };
        }

        let width = self.width;
        let cell_size = self.config.cell_size;
        let diag_cost = cell_size * SQRT_2;
        let allow_diag = self.config.allow_diagonal;

        let outcome = run_astar(
            self.walkable.len(),
            start_id,
            goal_id,
            cfg,
            |node_id| {
                let nx = (node_id as usize) % width;
                let ny = (node_id as usize) / width;
                let dx = nx.abs_diff(gx) as f32;
                let dy = ny.abs_diff(gy) as f32;
                if allow_diag {
                    let min_d = dx.min(dy);
                    let max_d = dx.max(dy);
                    cell_size * (max_d + (SQRT_2 - 1.0) * min_d)
                } else {
                    cell_size * (dx + dy)
                }
            },
            |node_id, push| {
                let idx = node_id as usize;
                let x = idx % width;
                let y = idx / width;
                let edges = self.passable_edges[idx];

                // Fixed deterministic neighbor order (orthogonal first, then corner-safe diagonals).
                if (edges & EDGE_LEFT) != 0 {
                    push((y * width + (x - 1)) as u32, cell_size);
                }
                if (edges & EDGE_RIGHT) != 0 {
                    push((y * width + (x + 1)) as u32, cell_size);
                }
                if (edges & EDGE_DOWN) != 0 {
                    push(((y - 1) * width + x) as u32, cell_size);
                }
                if (edges & EDGE_UP) != 0 {
                    push(((y + 1) * width + x) as u32, cell_size);
                }

                if allow_diag {
                    if (edges & EDGE_DOWN_LEFT) != 0 {
                        push(((y - 1) * width + (x - 1)) as u32, diag_cost);
                    }
                    if (edges & EDGE_DOWN_RIGHT) != 0 {
                        push(((y - 1) * width + (x + 1)) as u32, diag_cost);
                    }
                    if (edges & EDGE_UP_LEFT) != 0 {
                        push(((y + 1) * width + (x - 1)) as u32, diag_cost);
                    }
                    if (edges & EDGE_UP_RIGHT) != 0 {
                        push(((y + 1) * width + (x + 1)) as u32, diag_cost);
                    }
                }
            },
            expanded_trace,
        );

        if outcome.nodes.is_empty() {
            return NavPathResult {
                waypoints: Vec::new(),
                nodes_expanded: outcome.nodes_expanded,
                partial: outcome.partial,
                cap_reached: outcome.cap_reached,
            };
        }

        let raw_cells: Vec<(usize, usize)> = outcome
            .nodes
            .iter()
            .map(|&id| ((id as usize) % width, (id as usize) / width))
            .collect();
        let final_cells = if cfg.smooth_path {
            self.smooth_cells(&raw_cells)
        } else {
            raw_cells
        };

        let centers: Vec<[f32; 2]> = final_cells
            .iter()
            .map(|&(cx, cy)| self.cell_center_2d(cx, cy))
            .collect();
        let mut pts_2d: Vec<[f32; 2]> = Vec::with_capacity(centers.len() + 2);
        if centers.len() == 1 {
            pts_2d.push(start_snapped);
            if !outcome.partial {
                pts_2d.push(goal_snapped);
            }
        } else if centers.len() == 2 && !outcome.partial {
            pts_2d.push(start_snapped);
            if !self.has_continuous_line_of_sight_2d(start_snapped, goal_snapped) {
                if !self.has_continuous_line_of_sight_2d(start_snapped, centers[1]) {
                    pts_2d.push(centers[0]);
                }
                let prev = *pts_2d.last().unwrap();
                if !self.has_continuous_line_of_sight_2d(prev, goal_snapped) {
                    pts_2d.push(centers[1]);
                }
            }
            pts_2d.push(goal_snapped);
        } else {
            let last_idx = centers.len() - 1;
            pts_2d.push(start_snapped);
            if !self.has_continuous_line_of_sight_2d(start_snapped, centers[1]) {
                pts_2d.push(centers[0]);
            }
            pts_2d.extend_from_slice(&centers[1..last_idx]);
            if outcome.partial {
                pts_2d.push(centers[last_idx]);
            } else {
                let prev = *pts_2d.last().unwrap();
                if !self.has_continuous_line_of_sight_2d(prev, goal_snapped) {
                    pts_2d.push(centers[last_idx]);
                }
                pts_2d.push(goal_snapped);
            }
        }

        let mut waypoints = Vec::with_capacity(pts_2d.len());
        for uv in pts_2d {
            let pt = self.unproject_2d_to_3d(uv, off_plane);
            if waypoints.last().copied() != Some(pt) {
                waypoints.push(pt);
            }
        }

        NavPathResult {
            waypoints,
            nodes_expanded: outcome.nodes_expanded,
            partial: outcome.partial,
            cap_reached: outcome.cap_reached,
        }
    }

    /// Returns deduplicated walkable cell wireframe edge segments in 3D world space using the
    /// grid's [`PhysicsPlane`] (off-plane coordinate `0.0`), in deterministic canonical order.
    pub fn debug_edges(&self) -> Vec<([f32; 3], [f32; 3])> {
        if self.width == 0 || self.height == 0 {
            return Vec::new();
        }
        let mut edges = Vec::new();
        let cs = self.config.cell_size;

        // Horizontal grid lines (row-major).
        for gy in 0..=self.height {
            let y = canonicalize_zero_f32(self.origin[1] + gy as f32 * cs);
            for gx in 0..self.width {
                let above = gy < self.height && self.walkable[gy * self.width + gx];
                let below = gy > 0 && self.walkable[(gy - 1) * self.width + gx];
                if above || below {
                    let x0 = canonicalize_zero_f32(self.origin[0] + gx as f32 * cs);
                    let x1 = canonicalize_zero_f32(self.origin[0] + (gx + 1) as f32 * cs);
                    edges.push((
                        self.unproject_2d_to_3d([x0, y], 0.0),
                        self.unproject_2d_to_3d([x1, y], 0.0),
                    ));
                }
            }
        }

        // Vertical grid lines (column-major).
        for gx in 0..=self.width {
            let x = canonicalize_zero_f32(self.origin[0] + gx as f32 * cs);
            for gy in 0..self.height {
                let right = gx < self.width && self.walkable[gy * self.width + gx];
                let left = gx > 0 && self.walkable[gy * self.width + (gx - 1)];
                if right || left {
                    let y0 = canonicalize_zero_f32(self.origin[1] + gy as f32 * cs);
                    let y1 = canonicalize_zero_f32(self.origin[1] + (gy + 1) as f32 * cs);
                    edges.push((
                        self.unproject_2d_to_3d([x, y0], 0.0),
                        self.unproject_2d_to_3d([x, y1], 0.0),
                    ));
                }
            }
        }

        edges
    }
}

fn segment_is_clear_2d(
    a: [f32; 2],
    b: [f32; 2],
    agent_radius: f32,
    solid_colliders: &[SolidCollider2D],
) -> bool {
    let seg_min_x = a[0].min(b[0]) - agent_radius;
    let seg_max_x = a[0].max(b[0]) + agent_radius;
    let seg_min_y = a[1].min(b[1]) - agent_radius;
    let seg_max_y = a[1].max(b[1]) + agent_radius;

    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let is_point = dx * dx + dy * dy <= 1e-12;
    let pa = Point2::new(a[0], a[1]);
    let pb = Point2::new(b[0], b[1]);
    let identity = Isometry::identity();
    let point_iso = Isometry::translation(a[0], a[1]);
    let ball = (is_point && agent_radius > 0.0).then(|| Ball::new(agent_radius));
    let capsule = (!is_point && agent_radius > 0.0).then(|| Capsule::new(pa, pb, agent_radius));
    let segment = (!is_point && agent_radius <= 0.0).then(|| Segment::new(pa, pb));

    for collider in solid_colliders {
        if seg_max_x < collider.aabb_min[0]
            || seg_min_x > collider.aabb_max[0]
            || seg_max_y < collider.aabb_min[1]
            || seg_min_y > collider.aabb_max[1]
        {
            continue;
        }
        let hits = if let Some(ref cap) = capsule {
            intersection_test(&collider.isometry, collider.shape.as_ref(), &identity, cap)
                .unwrap_or(false)
        } else if let Some(ref seg) = segment {
            intersection_test(&collider.isometry, collider.shape.as_ref(), &identity, seg)
                .unwrap_or(false)
        } else if let Some(ref b_shape) = ball {
            intersection_test(
                &collider.isometry,
                collider.shape.as_ref(),
                &point_iso,
                b_shape,
            )
            .unwrap_or(false)
        } else {
            collider.shape.contains_point(&collider.isometry, &pa)
        };
        if hits {
            return false;
        }
    }
    true
}

fn compute_grid_hash(
    config: &NavGrid2DConfig,
    origin: [f32; 2],
    width: usize,
    height: usize,
    walkable: &[bool],
    passable_edges: &[u8],
) -> StateHash {
    let mut hasher = StateHasher::new();
    hasher.update_bytes(b"tethys.sim.nav_grid_2d.v1");
    hasher.update_f32_canonical(config.cell_size);
    hasher.update_f32_canonical(config.agent_radius);
    hasher.update_u8(config.plane as u8);
    hasher.update_bool(config.allow_diagonal);
    hasher.update_f32_canonical(origin[0]);
    hasher.update_f32_canonical(origin[1]);
    hasher.update_u64(width as u64);
    hasher.update_u64(height as u64);

    // Pack walkable booleans into deterministic little-endian bit bytes.
    let mut byte = 0u8;
    let mut bit = 0u8;
    for &w in walkable {
        if w {
            byte |= 1u8 << bit;
        }
        bit += 1;
        if bit == 8 {
            hasher.update_u8(byte);
            byte = 0;
            bit = 0;
        }
    }
    if bit > 0 {
        hasher.update_u8(byte);
    }
    hasher.update_bytes(passable_edges);

    hasher.finish()
}
