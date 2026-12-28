//! Deterministic 3D static NavMesh generation from [`StaticColliderSet3D`] via Recast-style
//! column heightfield sampling, headroom and obstacle clearance erosion, greedy row-major
//! convex-quad polygon merging, explicit shared portal edges, bounded total-order A*, and
//! Simple Stupid Funnel Algorithm (SSFA) string-pulling.

use std::collections::BTreeSet;

use rapier3d::geometry::{Cuboid, Cylinder, Ray};
use rapier3d::math::Isometry;
use rapier3d::na::{Point3, Quaternion, Translation3, UnitQuaternion, Vector3};
use rapier3d::parry::query::intersection_test;
use tethys_core::math::{canonicalize_zero_f32, ensure_finite_f32};
use tethys_core::{StateHash, StateHasher};

use crate::components::DEFAULT_MAX_SLOPE_CLIMB_COS;
use crate::error::{SimError, SimResult};
use crate::nav::astar::run_astar;
use crate::nav::funnel::{NavPortalEdge, string_pull_3d};
use crate::nav::{
    NavPathResult, NavQueryConfig, canonical_point3, float_to_ordered_u32, is_finite_point3,
    ordered_point3_key,
};
use crate::physics::{StaticColliderEntry3D, StaticColliderSet3D};

const MAX_HITS_PER_COLLIDER: usize = 64;
const RAY_STEP_EPS: f32 = 1.0e-3;
const SPAN_MERGE_Y_EPS: f32 = 1.0e-3;
const HEADROOM_START_EPS: f32 = 0.02;
const FLAT_MERGE_Y_EPS: f32 = 0.02;
const STEP_HEIGHT_EPS: f32 = 1.0e-3;
const MAX_MERGED_POLY_SPAN: usize = 16;

/// Configuration for building a deterministic [`NavMesh3D`] from a [`StaticColliderSet3D`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavMesh3DConfig {
    /// Horizontal heightfield sampling cell size in meters (`> 0.0`, default `0.5`).
    pub cell_size: f32,
    /// Agent horizontal clearance radius in meters (`>= 0.0`, default `0.35`).
    pub agent_radius: f32,
    /// Agent vertical headroom requirement in meters (`> 0.0`, default `1.8`).
    pub agent_height: f32,
    /// Maximum vertical height delta between adjacent walkable polygons (`>= 0.0`, default `0.5`).
    pub max_step_height: f32,
    /// Minimum upward surface normal Y (`cos(max_slope_angle)`) considered walkable
    /// (in `(0.0, 1.0]`, default [`DEFAULT_MAX_SLOPE_CLIMB_COS`]).
    pub max_slope_cos: f32,
    /// Optional explicit world-space minimum bounds `[min_x, min_y, min_z]`.
    pub bounds_min: Option<[f32; 3]>,
    /// Optional explicit world-space maximum bounds `[max_x, max_y, max_z]`.
    pub bounds_max: Option<[f32; 3]>,
    /// Margin added around auto-computed collider bounds when explicit bounds are omitted (default `1.0`).
    pub bounds_margin: f32,
    /// Excludes [`ColliderFlags::SENSOR`](crate::ColliderFlags::SENSOR) entries from sampling (default `true`).
    pub ignore_sensors: bool,
    /// Hard cap on total heightfield columns `grid_width * grid_depth` (default `65_536`).
    pub max_columns: usize,
}

impl Default for NavMesh3DConfig {
    fn default() -> Self {
        Self {
            cell_size: 0.5,
            agent_radius: 0.35,
            agent_height: 1.8,
            max_step_height: 0.5,
            max_slope_cos: DEFAULT_MAX_SLOPE_CLIMB_COS,
            bounds_min: None,
            bounds_max: None,
            bounds_margin: 1.0,
            ignore_sensors: true,
            max_columns: 65_536,
        }
    }
}

impl NavMesh3DConfig {
    /// Validates all configuration parameters and canonicalizes `-0.0` to `+0.0`.
    pub fn validate_and_canonicalize(mut self) -> SimResult<Self> {
        self.cell_size = canonicalize_zero_f32(ensure_finite_f32(
            self.cell_size,
            "NavMesh3DConfig::cell_size",
        )?);
        self.agent_radius = canonicalize_zero_f32(ensure_finite_f32(
            self.agent_radius,
            "NavMesh3DConfig::agent_radius",
        )?);
        self.agent_height = canonicalize_zero_f32(ensure_finite_f32(
            self.agent_height,
            "NavMesh3DConfig::agent_height",
        )?);
        self.max_step_height = canonicalize_zero_f32(ensure_finite_f32(
            self.max_step_height,
            "NavMesh3DConfig::max_step_height",
        )?);
        self.max_slope_cos = canonicalize_zero_f32(ensure_finite_f32(
            self.max_slope_cos,
            "NavMesh3DConfig::max_slope_cos",
        )?);
        self.bounds_margin = canonicalize_zero_f32(ensure_finite_f32(
            self.bounds_margin,
            "NavMesh3DConfig::bounds_margin",
        )?);

        if self.cell_size <= 0.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavMesh3DConfig::cell_size must be strictly positive",
            });
        }
        if self.agent_radius < 0.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavMesh3DConfig::agent_radius must be non-negative",
            });
        }
        if self.agent_height <= 0.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavMesh3DConfig::agent_height must be strictly positive",
            });
        }
        if self.max_step_height < 0.0 || self.max_step_height >= self.agent_height {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavMesh3DConfig::max_step_height must satisfy 0.0 <= max_step_height < agent_height",
            });
        }
        if self.max_slope_cos <= 0.0 || self.max_slope_cos > 1.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavMesh3DConfig::max_slope_cos must be in (0.0, 1.0]",
            });
        }
        if self.bounds_margin < 0.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavMesh3DConfig::bounds_margin must be non-negative",
            });
        }
        if self.max_columns == 0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavMesh3DConfig::max_columns must be strictly positive",
            });
        }
        if let Some(ref mut bmin) = self.bounds_min {
            for c in bmin.iter_mut() {
                *c = canonicalize_zero_f32(ensure_finite_f32(*c, "NavMesh3DConfig::bounds_min")?);
            }
        }
        if let Some(ref mut bmax) = self.bounds_max {
            for c in bmax.iter_mut() {
                *c = canonicalize_zero_f32(ensure_finite_f32(*c, "NavMesh3DConfig::bounds_max")?);
            }
        }
        Ok(self)
    }
}

/// Directed shared portal edge connecting a [`NavPoly3D`] to an adjacent polygon.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavPortal3D {
    /// Left endpoint of the portal edge when crossing from this polygon into `neighbor_poly`
    /// (viewed from `+Y` down).
    pub left: [f32; 3],
    /// Right endpoint of the portal edge when crossing from this polygon into `neighbor_poly`
    /// (viewed from `+Y` down).
    pub right: [f32; 3],
    /// Destination polygon identifier.
    pub neighbor_poly: u32,
}

/// Convex walkable quad polygon inside a [`NavMesh3D`].
#[derive(Clone, Debug, PartialEq)]
pub struct NavPoly3D {
    /// Deterministic polygon index (`0..mesh.polys().len()`).
    pub id: u32,
    /// Four world-space corner vertices in CCW order viewed from `+Y` down.
    pub vertices: [[f32; 3]; 4],
    /// Canonical polygon centroid `[cx, y, cz]`.
    pub center: [f32; 3],
    /// Axis-aligned minimum corner `[min_x, y, min_z]`.
    pub bounds_min: [f32; 3],
    /// Axis-aligned maximum corner `[max_x, y, max_z]`.
    pub bounds_max: [f32; 3],
    /// Sorted list of shared portal edges into step-compatible neighbor polygons.
    pub portals: Vec<NavPortal3D>,
}

#[derive(Copy, Clone, Debug)]
struct WalkableSpan {
    y: f32,
    poly_id: Option<u32>,
}

#[derive(Copy, Clone, Debug)]
struct PolyGridRect {
    gx0: usize,
    gx1: usize,
    gz0: usize,
    gz1: usize,
    y: f32,
}

/// Deterministic 3D static NavMesh with convex quad polygons, explicit shared portal edges,
/// bounded total-order A*, and SSFA funnel string-pulling.
#[derive(Clone, Debug)]
pub struct NavMesh3D {
    config: NavMesh3DConfig,
    origin_xz: [f32; 2],
    grid_width: usize,
    grid_depth: usize,
    polys: Vec<NavPoly3D>,
    /// Per-column list of polygon IDs covering column `(gz * grid_width + gx)`.
    column_polys: Vec<Vec<u32>>,
    topology_hash: StateHash,
}

impl NavMesh3D {
    /// Deterministically builds a [`NavMesh3D`] from `static_colliders` using `config`.
    ///
    /// Samples all solid static colliders (including `TriMesh`) via column heightfield raycasting,
    /// filters slopes, vertical headroom, and `agent_radius` obstacle clearance, greedily merges
    /// coplanar walkable cells into convex quads, connects step-compatible neighbors with oriented
    /// portal edges, and computes a canonical BLAKE3 topology hash invariant to collider insertion
    /// order.
    pub fn from_static_colliders(
        static_colliders: &StaticColliderSet3D,
        config: NavMesh3DConfig,
    ) -> SimResult<Self> {
        let config = config.validate_and_canonicalize()?;

        let solid_entries: Vec<(&StaticColliderEntry3D, Isometry<f32>)> = static_colliders
            .entries()
            .iter()
            .filter(|entry| !(config.ignore_sensors && entry.is_sensor()))
            .map(|entry| {
                let unit_quat = UnitQuaternion::new_unchecked(Quaternion::new(
                    entry.rotation[3],
                    entry.rotation[0],
                    entry.rotation[1],
                    entry.rotation[2],
                ));
                let iso = Isometry::from_parts(
                    Translation3::new(entry.position[0], entry.position[1], entry.position[2]),
                    unit_quat,
                );
                (entry, iso)
            })
            .collect();

        if solid_entries.is_empty() {
            let hash = compute_mesh_hash(&config, [0.0, 0.0], 0, 0, &[]);
            return Ok(Self {
                config,
                origin_xz: [0.0, 0.0],
                grid_width: 0,
                grid_depth: 0,
                polys: Vec::new(),
                column_polys: Vec::new(),
                topology_hash: hash,
            });
        }

        let mut auto_min = [f32::INFINITY; 3];
        let mut auto_max = [f32::NEG_INFINITY; 3];
        for (entry, _) in &solid_entries {
            for axis in 0..3 {
                auto_min[axis] = auto_min[axis].min(entry.aabb_min[axis]);
                auto_max[axis] = auto_max[axis].max(entry.aabb_max[axis]);
            }
        }

        let bmin = config.bounds_min.unwrap_or([
            canonicalize_zero_f32(auto_min[0] - config.bounds_margin),
            canonicalize_zero_f32(auto_min[1] - config.bounds_margin.max(1.0)),
            canonicalize_zero_f32(auto_min[2] - config.bounds_margin),
        ]);
        let bmax = config.bounds_max.unwrap_or([
            canonicalize_zero_f32(auto_max[0] + config.bounds_margin),
            canonicalize_zero_f32(auto_max[1] + config.bounds_margin.max(1.0)),
            canonicalize_zero_f32(auto_max[2] + config.bounds_margin),
        ]);

        if bmax[0] <= bmin[0] || bmax[1] <= bmin[1] || bmax[2] <= bmin[2] {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavMesh3D bounds_max must be strictly greater than bounds_min on all axes",
            });
        }

        let width_f = ((bmax[0] - bmin[0]) / config.cell_size).ceil();
        let depth_f = ((bmax[2] - bmin[2]) / config.cell_size).ceil();
        if !width_f.is_finite() || !depth_f.is_finite() || width_f < 1.0 || depth_f < 1.0 {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavMesh3D column dimensions overflowed or became invalid",
            });
        }
        let grid_width = width_f as usize;
        let grid_depth = depth_f as usize;
        let total_columns =
            grid_width
                .checked_mul(grid_depth)
                .ok_or(SimError::InvalidNavigationConfig {
                    reason: "NavMesh3D column count overflowed usize",
                })?;
        if total_columns > config.max_columns {
            return Err(SimError::InvalidNavigationConfig {
                reason: "NavMesh3D column count exceeded max_columns limit",
            });
        }

        let origin_xz = [
            canonicalize_zero_f32(bmin[0]),
            canonicalize_zero_f32(bmin[2]),
        ];
        let y_ray_start = bmax[1].max(auto_max[1]) + 1.0;
        let y_ray_end = bmin[1].min(auto_min[1]) - 1.0;

        // Stage 1: Deterministic column heightfield sampling + slope/headroom/clearance filtering.
        let mut columns: Vec<Vec<WalkableSpan>> = vec![Vec::new(); total_columns];
        let mut raw_hits: Vec<(f32, f32)> = Vec::new();
        let mut dedup_hits: Vec<(f32, f32)> = Vec::new();

        for gz in 0..grid_depth {
            let cz = origin_xz[1] + (gz as f32 + 0.5) * config.cell_size;
            let row_base = gz * grid_width;
            for gx in 0..grid_width {
                let cx = origin_xz[0] + (gx as f32 + 0.5) * config.cell_size;
                raw_hits.clear();

                // Cast downward rays against every solid static collider overlapping (cx, cz).
                for (entry, iso) in &solid_entries {
                    if cx < entry.aabb_min[0] - 1e-4
                        || cx > entry.aabb_max[0] + 1e-4
                        || cz < entry.aabb_min[2] - 1e-4
                        || cz > entry.aabb_max[2] + 1e-4
                    {
                        continue;
                    }
                    let mut cur_y = y_ray_start.min(entry.aabb_max[1] + 0.5);
                    let stop_y = (entry.aabb_min[1] - 0.1).max(y_ray_end);
                    let is_trimesh = entry.shape.as_trimesh().is_some();

                    for _ in 0..MAX_HITS_PER_COLLIDER {
                        let max_toi = cur_y - stop_y;
                        if max_toi <= 0.0 {
                            break;
                        }
                        let ray =
                            Ray::new(Point3::new(cx, cur_y, cz), Vector3::new(0.0, -1.0, 0.0));
                        let Some(hit) = entry
                            .shape
                            .cast_ray_and_get_normal(iso, &ray, max_toi, false)
                        else {
                            break;
                        };
                        let hit_y = canonicalize_zero_f32(cur_y - hit.time_of_impact);
                        let ny = if is_trimesh {
                            // For open single-sided terrain meshes whose triangle winding may be
                            // reversed, parry still reports a normal opposing or aligned with ray;
                            // normalize upward when triangle normal faces vertically upward/downward
                            // on thin open sheets, while preserving slope angle.
                            let raw_ny = hit.normal.y;
                            if raw_ny < 0.0 && hit.time_of_impact > 0.0 {
                                // Only flip if ray entered from above a thin trimesh sheet (check
                                // if point slightly above is not inside).
                                -raw_ny
                            } else {
                                raw_ny
                            }
                        } else {
                            hit.normal.y
                        };

                        if ny >= config.max_slope_cos && hit_y >= bmin[1] && hit_y <= bmax[1] {
                            raw_hits.push((hit_y, ny.clamp(0.0, 1.0)));
                        }

                        let next_y = hit_y - RAY_STEP_EPS;
                        if next_y >= cur_y - 1e-6 {
                            break;
                        }
                        cur_y = next_y;
                    }
                }

                if raw_hits.is_empty() {
                    continue;
                }

                // Order-independent canonical deduplication: sort descending by (y, ny),
                // keep highest `y` within `SPAN_MERGE_Y_EPS`.
                raw_hits.sort_unstable_by(|a, b| {
                    float_to_ordered_u32(b.0)
                        .cmp(&float_to_ordered_u32(a.0))
                        .then_with(|| float_to_ordered_u32(b.1).cmp(&float_to_ordered_u32(a.1)))
                });
                dedup_hits.clear();
                for &(y, ny) in &raw_hits {
                    if let Some(&(prev_y, _)) = dedup_hits.last() {
                        if (prev_y - y).abs() <= SPAN_MERGE_Y_EPS {
                            continue;
                        }
                    }
                    dedup_hits.push((y, ny));
                }
                dedup_hits.reverse(); // Ascending Y order.

                let col_spans = &mut columns[row_base + gx];
                for &(y, ny) in &dedup_hits {
                    if !has_vertical_headroom(cx, y, cz, config.agent_height, &solid_entries) {
                        continue;
                    }
                    if !has_body_clearance(
                        cx,
                        y,
                        cz,
                        ny,
                        config.agent_radius,
                        config.agent_height,
                        config.max_step_height,
                        &solid_entries,
                    ) {
                        continue;
                    }
                    col_spans.push(WalkableSpan { y, poly_id: None });
                }
            }
        }

        // Stage 2: Deterministic greedy row-major maximal-rectangle convex-quad merging.
        let mut polys: Vec<NavPoly3D> = Vec::new();
        let mut poly_rects: Vec<PolyGridRect> = Vec::new();
        let mut column_polys: Vec<Vec<u32>> = vec![Vec::new(); total_columns];
        let cs = config.cell_size;
        let cell_center_xz = |gx: usize, gz: usize| -> (f32, f32) {
            (
                origin_xz[0] + (gx as f32 + 0.5) * cs,
                origin_xz[1] + (gz as f32 + 0.5) * cs,
            )
        };

        for gz in 0..grid_depth {
            for gx in 0..grid_width {
                let col_idx = gz * grid_width + gx;
                let span_count = columns[col_idx].len();
                for layer in 0..span_count {
                    if columns[col_idx][layer].poly_id.is_some() {
                        continue;
                    }
                    let base_y = columns[col_idx][layer].y;

                    // Expand along +X (bounded by MAX_MERGED_POLY_SPAN), verifying inter-cell clearance.
                    let mut gx1 = gx;
                    while gx1 + 1 < grid_width && (gx1 + 1 - gx) < MAX_MERGED_POLY_SPAN {
                        let next_col = gz * grid_width + (gx1 + 1);
                        let Some(next_layer) =
                            find_unassigned_matching_layer(&columns[next_col], base_y)
                        else {
                            break;
                        };
                        let cur_layer =
                            find_unassigned_matching_layer(&columns[gz * grid_width + gx1], base_y)
                                .unwrap_or(layer);
                        let (ax, az) = cell_center_xz(gx1, gz);
                        let (bx, bz) = cell_center_xz(gx1 + 1, gz);
                        if !has_edge_clearance_3d(
                            ax,
                            az,
                            bx,
                            bz,
                            columns[gz * grid_width + gx1][cur_layer].y,
                            columns[next_col][next_layer].y,
                            config.agent_radius,
                            config.agent_height,
                            config.max_step_height,
                            &solid_entries,
                        ) {
                            break;
                        }
                        gx1 += 1;
                    }

                    // Expand along +Z (bounded by MAX_MERGED_POLY_SPAN), verifying inter-cell clearance.
                    let mut gz1 = gz;
                    'expand_z: while gz1 + 1 < grid_depth && (gz1 + 1 - gz) < MAX_MERGED_POLY_SPAN {
                        let z_cand = gz1 + 1;
                        for x in gx..=gx1 {
                            let prev_idx = gz1 * grid_width + x;
                            let cand_idx = z_cand * grid_width + x;
                            let Some(cand_layer) =
                                find_unassigned_matching_layer(&columns[cand_idx], base_y)
                            else {
                                break 'expand_z;
                            };
                            let Some(prev_layer) =
                                find_unassigned_matching_layer(&columns[prev_idx], base_y)
                            else {
                                break 'expand_z;
                            };
                            let (ax, az) = cell_center_xz(x, gz1);
                            let (bx, bz) = cell_center_xz(x, z_cand);
                            if !has_edge_clearance_3d(
                                ax,
                                az,
                                bx,
                                bz,
                                columns[prev_idx][prev_layer].y,
                                columns[cand_idx][cand_layer].y,
                                config.agent_radius,
                                config.agent_height,
                                config.max_step_height,
                                &solid_entries,
                            ) {
                                break 'expand_z;
                            }
                            if x > gx {
                                let left_idx = z_cand * grid_width + (x - 1);
                                let Some(left_layer) =
                                    find_unassigned_matching_layer(&columns[left_idx], base_y)
                                else {
                                    break 'expand_z;
                                };
                                let (lx, lz) = cell_center_xz(x - 1, z_cand);
                                if !has_edge_clearance_3d(
                                    lx,
                                    lz,
                                    bx,
                                    bz,
                                    columns[left_idx][left_layer].y,
                                    columns[cand_idx][cand_layer].y,
                                    config.agent_radius,
                                    config.agent_height,
                                    config.max_step_height,
                                    &solid_entries,
                                ) {
                                    break 'expand_z;
                                }
                            }
                        }
                        gz1 = z_cand;
                    }

                    let poly_id = polys.len() as u32;
                    let mut y_sum: f64 = 0.0;
                    let mut y_count: usize = 0;
                    for z in gz..=gz1 {
                        for x in gx..=gx1 {
                            let c_idx = z * grid_width + x;
                            let match_layer =
                                find_unassigned_matching_layer(&columns[c_idx], base_y)
                                    .expect("validated unassigned matching layer must exist");
                            columns[c_idx][match_layer].poly_id = Some(poly_id);
                            y_sum += f64::from(columns[c_idx][match_layer].y);
                            y_count += 1;
                            column_polys[c_idx].push(poly_id);
                        }
                    }

                    let poly_y = canonicalize_zero_f32((y_sum / y_count as f64) as f32);
                    let x0 = canonicalize_zero_f32(origin_xz[0] + gx as f32 * config.cell_size);
                    let x1 =
                        canonicalize_zero_f32(origin_xz[0] + (gx1 + 1) as f32 * config.cell_size);
                    let z0 = canonicalize_zero_f32(origin_xz[1] + gz as f32 * config.cell_size);
                    let z1 =
                        canonicalize_zero_f32(origin_xz[1] + (gz1 + 1) as f32 * config.cell_size);
                    let center = canonical_point3([0.5 * (x0 + x1), poly_y, 0.5 * (z0 + z1)]);
                    let vertices = [
                        canonical_point3([x0, poly_y, z0]),
                        canonical_point3([x0, poly_y, z1]),
                        canonical_point3([x1, poly_y, z1]),
                        canonical_point3([x1, poly_y, z0]),
                    ];

                    polys.push(NavPoly3D {
                        id: poly_id,
                        vertices,
                        center,
                        bounds_min: canonical_point3([x0, poly_y, z0]),
                        bounds_max: canonical_point3([x1, poly_y, z1]),
                        portals: Vec::new(),
                    });
                    poly_rects.push(PolyGridRect {
                        gx0: gx,
                        gx1,
                        gz0: gz,
                        gz1,
                        y: poly_y,
                    });
                }
            }
        }

        // Stage 3: Build oriented shared portal edges between step-compatible adjacent polygons,
        // verifying inter-cell obstacle clearance across every shared boundary edge and insetting
        // portal endpoints adjacent to obstacles so SSFA preserves `agent_radius` clearance.
        let step_tol = config.max_step_height + STEP_HEIGHT_EPS;

        for (poly_idx, rect) in poly_rects.iter().enumerate() {
            let poly_id = poly_idx as u32;
            let y_a = rect.y;
            let mut portals: Vec<NavPortal3D> = Vec::new();

            // East (+X): x = x1, z runs along gz0..=gz1. Left = -Z (z_lo), Right = +Z (z_hi).
            if rect.gx1 + 1 < grid_width {
                let x_edge = canonicalize_zero_f32(origin_xz[0] + (rect.gx1 + 1) as f32 * cs);
                collect_side_portals(
                    &columns,
                    &poly_rects,
                    poly_id,
                    y_a,
                    step_tol,
                    &config,
                    &solid_entries,
                    rect.gz0..=rect.gz1,
                    |z| z * grid_width + (rect.gx1 + 1),
                    |z| {
                        let (ax, az) = cell_center_xz(rect.gx1, z);
                        let (bx, bz) = cell_center_xz(rect.gx1 + 1, z);
                        (ax, az, bx, bz)
                    },
                    |z_start, z_end, y_mid| {
                        let z_lo = canonicalize_zero_f32(origin_xz[1] + z_start as f32 * cs);
                        let z_hi = canonicalize_zero_f32(origin_xz[1] + (z_end + 1) as f32 * cs);
                        (
                            canonical_point3([x_edge, y_mid, z_lo]),
                            canonical_point3([x_edge, y_mid, z_hi]),
                        )
                    },
                    &mut portals,
                );
            }

            // West (-X): x = x0, z runs along gz0..=gz1. Left = +Z (z_hi), Right = -Z (z_lo).
            if rect.gx0 > 0 {
                let x_edge = canonicalize_zero_f32(origin_xz[0] + rect.gx0 as f32 * cs);
                collect_side_portals(
                    &columns,
                    &poly_rects,
                    poly_id,
                    y_a,
                    step_tol,
                    &config,
                    &solid_entries,
                    rect.gz0..=rect.gz1,
                    |z| z * grid_width + (rect.gx0 - 1),
                    |z| {
                        let (ax, az) = cell_center_xz(rect.gx0, z);
                        let (bx, bz) = cell_center_xz(rect.gx0 - 1, z);
                        (ax, az, bx, bz)
                    },
                    |z_start, z_end, y_mid| {
                        let z_lo = canonicalize_zero_f32(origin_xz[1] + z_start as f32 * cs);
                        let z_hi = canonicalize_zero_f32(origin_xz[1] + (z_end + 1) as f32 * cs);
                        (
                            canonical_point3([x_edge, y_mid, z_hi]),
                            canonical_point3([x_edge, y_mid, z_lo]),
                        )
                    },
                    &mut portals,
                );
            }

            // South (+Z): z = z1, x runs along gx0..=gx1. Left = +X (x_hi), Right = -X (x_lo).
            if rect.gz1 + 1 < grid_depth {
                let z_edge = canonicalize_zero_f32(origin_xz[1] + (rect.gz1 + 1) as f32 * cs);
                collect_side_portals(
                    &columns,
                    &poly_rects,
                    poly_id,
                    y_a,
                    step_tol,
                    &config,
                    &solid_entries,
                    rect.gx0..=rect.gx1,
                    |x| (rect.gz1 + 1) * grid_width + x,
                    |x| {
                        let (ax, az) = cell_center_xz(x, rect.gz1);
                        let (bx, bz) = cell_center_xz(x, rect.gz1 + 1);
                        (ax, az, bx, bz)
                    },
                    |x_start, x_end, y_mid| {
                        let x_lo = canonicalize_zero_f32(origin_xz[0] + x_start as f32 * cs);
                        let x_hi = canonicalize_zero_f32(origin_xz[0] + (x_end + 1) as f32 * cs);
                        (
                            canonical_point3([x_hi, y_mid, z_edge]),
                            canonical_point3([x_lo, y_mid, z_edge]),
                        )
                    },
                    &mut portals,
                );
            }

            // North (-Z): z = z0, x runs along gx0..=gx1. Left = -X (x_lo), Right = +X (x_hi).
            if rect.gz0 > 0 {
                let z_edge = canonicalize_zero_f32(origin_xz[1] + rect.gz0 as f32 * cs);
                collect_side_portals(
                    &columns,
                    &poly_rects,
                    poly_id,
                    y_a,
                    step_tol,
                    &config,
                    &solid_entries,
                    rect.gx0..=rect.gx1,
                    |x| (rect.gz0 - 1) * grid_width + x,
                    |x| {
                        let (ax, az) = cell_center_xz(x, rect.gz0);
                        let (bx, bz) = cell_center_xz(x, rect.gz0 - 1);
                        (ax, az, bx, bz)
                    },
                    |x_start, x_end, y_mid| {
                        let x_lo = canonicalize_zero_f32(origin_xz[0] + x_start as f32 * cs);
                        let x_hi = canonicalize_zero_f32(origin_xz[0] + (x_end + 1) as f32 * cs);
                        (
                            canonical_point3([x_lo, y_mid, z_edge]),
                            canonical_point3([x_hi, y_mid, z_edge]),
                        )
                    },
                    &mut portals,
                );
            }

            portals.sort_unstable_by_key(|p| {
                (
                    p.neighbor_poly,
                    ordered_point3_key(p.left),
                    ordered_point3_key(p.right),
                )
            });
            polys[poly_idx].portals = portals;
        }

        let topology_hash = compute_mesh_hash(&config, origin_xz, grid_width, grid_depth, &polys);

        Ok(Self {
            config,
            origin_xz,
            grid_width,
            grid_depth,
            polys,
            column_polys,
            topology_hash,
        })
    }

    /// Returns the validated configuration used to build this NavMesh.
    #[inline]
    pub const fn config(&self) -> NavMesh3DConfig {
        self.config
    }

    /// Returns all merged convex walkable polygons in ascending `poly.id` order.
    #[inline]
    pub fn polys(&self) -> &[NavPoly3D] {
        &self.polys
    }

    /// Returns the total number of walkable polygons in this NavMesh.
    #[inline]
    pub fn poly_count(&self) -> usize {
        self.polys.len()
    }

    /// Returns the canonical 32-byte BLAKE3 topology hash of this NavMesh.
    #[inline]
    pub const fn topology_hash(&self) -> StateHash {
        self.topology_hash
    }

    #[inline]
    fn snap_radius_xz(&self) -> f32 {
        (2.0 * self.config.cell_size).max(self.config.agent_radius * 3.0)
    }

    #[inline]
    fn snap_tolerance_y(&self) -> f32 {
        self.config
            .agent_height
            .max(self.config.max_step_height * 2.0)
    }

    fn locate_or_snap(&self, point: [f32; 3]) -> Option<(u32, [f32; 3])> {
        if !is_finite_point3(point) || self.polys.is_empty() {
            return None;
        }
        let point = canonical_point3(point);
        let vert_tol = self.snap_tolerance_y();

        // Fast exact column containment lookup first.
        if self.grid_width > 0 && self.grid_depth > 0 {
            let fx = ((point[0] - self.origin_xz[0]) / self.config.cell_size).floor();
            let fz = ((point[2] - self.origin_xz[1]) / self.config.cell_size).floor();
            if fx.is_finite() && fz.is_finite() && fx >= 0.0 && fz >= 0.0 {
                let gx = fx as usize;
                let gz = fz as usize;
                if gx < self.grid_width && gz < self.grid_depth {
                    let col = &self.column_polys[gz * self.grid_width + gx];
                    let mut best: Option<((u32, u32), u32, f32)> = None;
                    for &poly_id in col {
                        let poly = &self.polys[poly_id as usize];
                        let dy = (point[1] - poly.center[1]).abs();
                        if dy <= vert_tol {
                            let rank = (float_to_ordered_u32(dy), poly_id);
                            if best.is_none_or(|(b_rank, _, _)| rank < b_rank) {
                                best = Some((rank, poly_id, poly.center[1]));
                            }
                        }
                    }
                    if let Some((_, poly_id, poly_y)) = best {
                        return Some((poly_id, canonical_point3([point[0], poly_y, point[2]])));
                    }
                }
            }
        }

        #[derive(Copy, Clone)]
        struct SnapCandidate3D {
            rank: (u32, u32, u32),
            poly_id: u32,
            point: [f32; 3],
        }

        // Bounded deterministic snap across polygons within snap_radius_xz & vert_tol.
        let snap_r = self.snap_radius_xz();
        let snap_r_sq = snap_r * snap_r;
        let mut best: Option<SnapCandidate3D> = None;

        for poly in &self.polys {
            let dy = (point[1] - poly.center[1]).abs();
            if dy > vert_tol {
                continue;
            }
            let cx = point[0].clamp(poly.bounds_min[0], poly.bounds_max[0]);
            let cz = point[2].clamp(poly.bounds_min[2], poly.bounds_max[2]);
            let dx = cx - point[0];
            let dz = cz - point[2];
            let horiz_sq = dx * dx + dz * dz;
            if horiz_sq > snap_r_sq {
                continue;
            }
            let dist_sq_3d = horiz_sq + dy * dy;
            let rank = (
                float_to_ordered_u32(horiz_sq),
                float_to_ordered_u32(dist_sq_3d),
                poly.id,
            );
            if best.is_none_or(|b| rank < b.rank) {
                best = Some(SnapCandidate3D {
                    rank,
                    poly_id: poly.id,
                    point: canonical_point3([cx, poly.center[1], cz]),
                });
            }
        }

        best.map(|b| (b.poly_id, b.point))
    }

    /// Returns `true` if `point` lies directly inside a walkable NavMesh polygon within vertical
    /// step/standing tolerance.
    pub fn is_walkable(&self, point: [f32; 3]) -> bool {
        if !is_finite_point3(point) || self.polys.is_empty() {
            return false;
        }
        let fx = ((point[0] - self.origin_xz[0]) / self.config.cell_size).floor();
        let fz = ((point[2] - self.origin_xz[1]) / self.config.cell_size).floor();
        if !fx.is_finite() || !fz.is_finite() || fx < 0.0 || fz < 0.0 {
            return false;
        }
        let gx = fx as usize;
        let gz = fz as usize;
        if gx >= self.grid_width || gz >= self.grid_depth {
            return false;
        }
        let vert_tol = self.config.max_step_height.max(0.5);
        self.column_polys[gz * self.grid_width + gx]
            .iter()
            .any(|&poly_id| (point[1] - self.polys[poly_id as usize].center[1]).abs() <= vert_tol)
    }

    /// Snaps `point` deterministically to the nearest walkable polygon within bounded snap range.
    pub fn nearest_point(&self, point: [f32; 3]) -> Option<[f32; 3]> {
        self.locate_or_snap(point).map(|(_, p)| p)
    }

    /// Runs deterministic polygon A* + Simple Stupid Funnel Algorithm (SSFA) from `start` to `goal`.
    pub fn find_path_with_config(
        &self,
        start: [f32; 3],
        goal: [f32; 3],
        cfg: NavQueryConfig,
    ) -> NavPathResult {
        self.find_path_internal(start, goal, cfg, None)
    }

    /// Diagnostic variant of [`Self::find_path_with_config`] that also records expanded polygon IDs
    /// in exact expansion order for determinism verification tests.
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
        if self.polys.is_empty() || !is_finite_point3(start) || !is_finite_point3(goal) {
            return NavPathResult::unreachable();
        }
        let Some((start_poly, start_snapped)) = self.locate_or_snap(start) else {
            return NavPathResult::unreachable();
        };
        let Some((goal_poly, goal_snapped)) = self.locate_or_snap(goal) else {
            return NavPathResult::unreachable();
        };

        if start_poly == goal_poly {
            let dx = goal_snapped[0] - start_snapped[0];
            let dy = goal_snapped[1] - start_snapped[1];
            let dz = goal_snapped[2] - start_snapped[2];
            let waypoints = if dx * dx + dy * dy + dz * dz <= 1e-10 {
                vec![goal_snapped]
            } else {
                vec![start_snapped, goal_snapped]
            };
            return NavPathResult {
                waypoints,
                nodes_expanded: 0,
                partial: false,
                cap_reached: false,
            };
        }

        let goal_center = self.polys[goal_poly as usize].center;
        let outcome = run_astar(
            self.polys.len(),
            start_poly,
            goal_poly,
            cfg,
            |poly_id| dist_3d(self.polys[poly_id as usize].center, goal_center),
            |poly_id, push| {
                let poly = &self.polys[poly_id as usize];
                for portal in &poly.portals {
                    let neighbor = &self.polys[portal.neighbor_poly as usize];
                    let cost = dist_3d(poly.center, neighbor.center);
                    push(portal.neighbor_poly, cost);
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

        let target_endpoint = if outcome.partial {
            self.polys[*outcome.nodes.last().unwrap() as usize].center
        } else {
            goal_snapped
        };

        // Extract oriented shared portal edges along the polygon corridor.
        let mut corridor_portals = Vec::with_capacity(outcome.nodes.len().saturating_sub(1));
        for pair in outcome.nodes.windows(2) {
            let from_poly = &self.polys[pair[0] as usize];
            let to_id = pair[1];
            if let Some(portal) = from_poly.portals.iter().find(|p| p.neighbor_poly == to_id) {
                corridor_portals.push(NavPortalEdge {
                    left: portal.left,
                    right: portal.right,
                });
            }
        }

        let waypoints = if cfg.smooth_path {
            string_pull_3d(start_snapped, target_endpoint, &corridor_portals)
        } else {
            let mut pts = Vec::with_capacity(corridor_portals.len() + 2);
            pts.push(start_snapped);
            for p in &corridor_portals {
                let mid = canonical_point3([
                    0.5 * (p.left[0] + p.right[0]),
                    0.5 * (p.left[1] + p.right[1]),
                    0.5 * (p.left[2] + p.right[2]),
                ]);
                if pts.last().copied() != Some(mid) {
                    pts.push(mid);
                }
            }
            if pts.last().copied() != Some(target_endpoint) {
                pts.push(target_endpoint);
            }
            pts
        };

        NavPathResult {
            waypoints,
            nodes_expanded: outcome.nodes_expanded,
            partial: outcome.partial,
            cap_reached: outcome.cap_reached,
        }
    }

    /// Returns deduplicated polygon perimeter and portal wireframe edge segments in deterministic
    /// sorted order for debug overlay rendering.
    pub fn debug_edges(&self) -> Vec<([f32; 3], [f32; 3])> {
        type PointKey = (u32, u32, u32);
        let mut unique: BTreeSet<(PointKey, PointKey)> = BTreeSet::new();
        let mut edges: Vec<([f32; 3], [f32; 3])> = Vec::new();

        let mut push_edge = |a: [f32; 3], b: [f32; 3]| {
            let a = canonical_point3(a);
            let b = canonical_point3(b);
            let ka = ordered_point3_key(a);
            let kb = ordered_point3_key(b);
            if ka == kb {
                return;
            }
            let (key, edge) = if ka < kb {
                ((ka, kb), (a, b))
            } else {
                ((kb, ka), (b, a))
            };
            if unique.insert(key) {
                edges.push(edge);
            }
        };

        for poly in &self.polys {
            for i in 0..4 {
                push_edge(poly.vertices[i], poly.vertices[(i + 1) % 4]);
            }
            for portal in &poly.portals {
                push_edge(portal.left, portal.right);
            }
        }

        edges.sort_unstable_by_key(|&(a, b)| (ordered_point3_key(a), ordered_point3_key(b)));
        edges
    }
}

#[inline]
fn dist_3d(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn has_vertical_headroom(
    cx: f32,
    y: f32,
    cz: f32,
    agent_height: f32,
    solid_entries: &[(&StaticColliderEntry3D, Isometry<f32>)],
) -> bool {
    let start_y = y + HEADROOM_START_EPS;
    let max_toi = agent_height - HEADROOM_START_EPS;
    if max_toi <= 0.0 {
        return true;
    }
    let end_y = y + agent_height;
    let ray = Ray::new(Point3::new(cx, start_y, cz), Vector3::new(0.0, 1.0, 0.0));

    for (entry, iso) in solid_entries {
        if cx < entry.aabb_min[0] - 1e-4
            || cx > entry.aabb_max[0] + 1e-4
            || cz < entry.aabb_min[2] - 1e-4
            || cz > entry.aabb_max[2] + 1e-4
            || end_y < entry.aabb_min[1] - 1e-4
            || start_y > entry.aabb_max[1] + 1e-4
        {
            continue;
        }
        if entry.shape.cast_ray(iso, &ray, max_toi, true).is_some() {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn has_cylinder_clearance_3d(
    cx: f32,
    y_bot: f32,
    y_top: f32,
    cz: f32,
    radius: f32,
    solid_entries: &[(&StaticColliderEntry3D, Isometry<f32>)],
) -> bool {
    let span_h = (y_top - y_bot).max(0.02);
    let body_cy = 0.5 * (y_bot + y_top);
    let body_iso = Isometry::translation(cx, body_cy, cz);
    let cylinder = Cylinder::new(0.5 * span_h, radius);

    for (entry, iso) in solid_entries {
        if cx + radius < entry.aabb_min[0] - 1e-4
            || cx - radius > entry.aabb_max[0] + 1e-4
            || cz + radius < entry.aabb_min[2] - 1e-4
            || cz - radius > entry.aabb_max[2] + 1e-4
            || y_top < entry.aabb_min[1] - 1e-4
            || y_bot > entry.aabb_max[1] + 1e-4
        {
            continue;
        }
        if intersection_test(iso, entry.shape.as_ref(), &body_iso, &cylinder).unwrap_or(false) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn has_body_clearance(
    cx: f32,
    y: f32,
    cz: f32,
    normal_y: f32,
    agent_radius: f32,
    agent_height: f32,
    max_step_height: f32,
    solid_entries: &[(&StaticColliderEntry3D, Isometry<f32>)],
) -> bool {
    if agent_radius <= 0.0 {
        return true;
    }
    // Lift flat-bottom cylinder clearance volume above both `max_step_height` and the local ramp
    // rise at `agent_radius` so walkable ramps do not falsely self-intersect while thin barriers
    // slightly above `max_step_height` are never missed by a rounded capsule cap.
    let slope_tan = if normal_y < 0.9999 && normal_y > 1e-4 {
        (1.0 - normal_y * normal_y).max(0.0).sqrt() / normal_y
    } else {
        0.0
    };
    let lift = max_step_height.max(agent_radius * slope_tan) + HEADROOM_START_EPS;
    let y_top = y + agent_height;
    let y_bot = (y + lift).min(y_top - 0.02);
    has_cylinder_clearance_3d(cx, y_bot, y_top, cz, agent_radius, solid_entries)
}

#[allow(clippy::too_many_arguments)]
fn has_edge_clearance_3d(
    ax: f32,
    az: f32,
    bx: f32,
    bz: f32,
    y_a: f32,
    y_b: f32,
    agent_radius: f32,
    agent_height: f32,
    max_step_height: f32,
    solid_entries: &[(&StaticColliderEntry3D, Isometry<f32>)],
) -> bool {
    let y_base = y_a.max(y_b);
    let y_top = y_base + agent_height;
    let y_bot = (y_base + max_step_height + 0.01).min(y_top - 0.02);
    let half_h = ((y_top - y_bot) * 0.5).max(0.02);
    let body_cy = 0.5 * (y_bot + y_top);
    let radius = agent_radius.max(0.02);

    let dx = bx - ax;
    let dz = bz - az;
    let horiz_dist = (dx * dx + dz * dz).sqrt();
    let half_len = horiz_dist * 0.5;
    let mx = 0.5 * (ax + bx);
    let mz = 0.5 * (az + bz);

    let (yaw, abs_cos, abs_sin) = if horiz_dist > 1e-6 {
        let angle = (-dz).atan2(dx);
        (angle, (dx / horiz_dist).abs(), (dz / horiz_dist).abs())
    } else {
        (0.0, 1.0, 0.0)
    };

    let hx = half_len + radius;
    let hz = radius;
    let aabb_hx = hx * abs_cos + hz * abs_sin;
    let aabb_hz = hx * abs_sin + hz * abs_cos;

    let rot = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw);
    let box_iso = Isometry::from_parts(Translation3::new(mx, body_cy, mz), rot);
    let swept_box = Cuboid::new(Vector3::new(hx, half_h, hz));

    for (entry, iso) in solid_entries {
        if mx + aabb_hx < entry.aabb_min[0] - 1e-4
            || mx - aabb_hx > entry.aabb_max[0] + 1e-4
            || mz + aabb_hz < entry.aabb_min[2] - 1e-4
            || mz - aabb_hz > entry.aabb_max[2] + 1e-4
            || y_top < entry.aabb_min[1] - 1e-4
            || y_bot > entry.aabb_max[1] + 1e-4
        {
            continue;
        }
        if intersection_test(iso, entry.shape.as_ref(), &box_iso, &swept_box).unwrap_or(false) {
            return false;
        }
    }
    true
}

fn inset_portal_for_clearance(
    left: [f32; 3],
    right: [f32; 3],
    y_base: f32,
    config: &NavMesh3DConfig,
    solid_entries: &[(&StaticColliderEntry3D, Isometry<f32>)],
) -> ([f32; 3], [f32; 3]) {
    if config.agent_radius <= 0.0 {
        return (left, right);
    }
    let dx = right[0] - left[0];
    let dz = right[2] - left[2];
    let len = (dx * dx + dz * dz).sqrt();
    if len <= 1e-4 {
        return (left, right);
    }

    let y_top = y_base + config.agent_height;
    let y_bot = (y_base + config.max_step_height + 0.01).min(y_top - 0.02);
    let inset = config.agent_radius.min(0.45 * len);
    let ux = dx / len;
    let uz = dz / len;

    let mut out_left = left;
    let mut out_right = right;

    if !has_cylinder_clearance_3d(
        left[0],
        y_bot,
        y_top,
        left[2],
        config.agent_radius,
        solid_entries,
    ) {
        out_left = canonical_point3([left[0] + ux * inset, left[1], left[2] + uz * inset]);
    }
    if !has_cylinder_clearance_3d(
        right[0],
        y_bot,
        y_top,
        right[2],
        config.agent_radius,
        solid_entries,
    ) {
        out_right = canonical_point3([right[0] - ux * inset, right[1], right[2] - uz * inset]);
    }

    (out_left, out_right)
}

fn find_unassigned_matching_layer(col: &[WalkableSpan], base_y: f32) -> Option<usize> {
    let mut best: Option<(u32, usize)> = None;
    for (idx, span) in col.iter().enumerate() {
        if span.poly_id.is_some() {
            continue;
        }
        let dy = (span.y - base_y).abs();
        if dy <= FLAT_MERGE_Y_EPS {
            let ord = float_to_ordered_u32(dy);
            if best.is_none_or(|(b_ord, _)| ord < b_ord) {
                best = Some((ord, idx));
            }
        }
    }
    best.map(|(_, idx)| idx)
}

#[allow(clippy::too_many_arguments)]
fn collect_side_portals<I, ColFn, PairFn, EdgeFn>(
    columns: &[Vec<WalkableSpan>],
    poly_rects: &[PolyGridRect],
    poly_id: u32,
    y_a: f32,
    step_tol: f32,
    config: &NavMesh3DConfig,
    solid_entries: &[(&StaticColliderEntry3D, Isometry<f32>)],
    coord_range: I,
    col_index_fn: ColFn,
    cell_pair_xz_fn: PairFn,
    edge_fn: EdgeFn,
    out_portals: &mut Vec<NavPortal3D>,
) where
    I: IntoIterator<Item = usize>,
    ColFn: Fn(usize) -> usize,
    PairFn: Fn(usize) -> (f32, f32, f32, f32),
    EdgeFn: Fn(usize, usize, f32) -> ([f32; 3], [f32; 3]),
{
    let mut active_run: Option<(u32, usize, usize)> = None;

    for coord in coord_range {
        let col_idx = col_index_fn(coord);
        let (ax, az, bx, bz) = cell_pair_xz_fn(coord);
        // Find best step-compatible and obstacle-clear neighbor polygon in this adjacent column.
        let mut best_neighbor: Option<(u32, u32)> = None;
        for span in &columns[col_idx] {
            let Some(other_poly) = span.poly_id else {
                continue;
            };
            if other_poly == poly_id {
                continue;
            }
            let y_b = poly_rects[other_poly as usize].y;
            let dy = (y_b - y_a).abs();
            if dy <= step_tol
                && has_edge_clearance_3d(
                    ax,
                    az,
                    bx,
                    bz,
                    y_a,
                    y_b,
                    config.agent_radius,
                    config.agent_height,
                    config.max_step_height,
                    solid_entries,
                )
            {
                let rank = float_to_ordered_u32(dy);
                if best_neighbor.is_none_or(|(b_rank, b_id)| (rank, other_poly) < (b_rank, b_id)) {
                    best_neighbor = Some((rank, other_poly));
                }
            }
        }

        let neighbor = best_neighbor.map(|(_, id)| id);
        match (active_run, neighbor) {
            (Some((run_id, run_start, run_end)), Some(next_id))
                if run_id == next_id && coord == run_end + 1 =>
            {
                active_run = Some((run_id, run_start, coord));
            }
            (Some((run_id, run_start, run_end)), next_opt) => {
                let y_b = poly_rects[run_id as usize].y;
                let y_mid = canonicalize_zero_f32(0.5 * (y_a + y_b));
                let (raw_left, raw_right) = edge_fn(run_start, run_end, y_mid);
                let (left, right) = inset_portal_for_clearance(
                    raw_left,
                    raw_right,
                    y_a.max(y_b),
                    config,
                    solid_entries,
                );
                out_portals.push(NavPortal3D {
                    left,
                    right,
                    neighbor_poly: run_id,
                });
                active_run = next_opt.map(|id| (id, coord, coord));
            }
            (None, Some(next_id)) => {
                active_run = Some((next_id, coord, coord));
            }
            (None, None) => {}
        }
    }

    if let Some((run_id, run_start, run_end)) = active_run {
        let y_b = poly_rects[run_id as usize].y;
        let y_mid = canonicalize_zero_f32(0.5 * (y_a + y_b));
        let (raw_left, raw_right) = edge_fn(run_start, run_end, y_mid);
        let (left, right) =
            inset_portal_for_clearance(raw_left, raw_right, y_a.max(y_b), config, solid_entries);
        out_portals.push(NavPortal3D {
            left,
            right,
            neighbor_poly: run_id,
        });
    }
}

fn compute_mesh_hash(
    config: &NavMesh3DConfig,
    origin_xz: [f32; 2],
    grid_width: usize,
    grid_depth: usize,
    polys: &[NavPoly3D],
) -> StateHash {
    let mut hasher = StateHasher::new();
    hasher.update_bytes(b"tethys.sim.nav_mesh_3d.v1");
    hasher.update_f32_canonical(config.cell_size);
    hasher.update_f32_canonical(config.agent_radius);
    hasher.update_f32_canonical(config.agent_height);
    hasher.update_f32_canonical(config.max_step_height);
    hasher.update_f32_canonical(config.max_slope_cos);
    hasher.update_f32_canonical(origin_xz[0]);
    hasher.update_f32_canonical(origin_xz[1]);
    hasher.update_u64(grid_width as u64);
    hasher.update_u64(grid_depth as u64);
    hasher.update_u64(polys.len() as u64);

    for poly in polys {
        hasher.update_u32(poly.id);
        for v in &poly.vertices {
            for &c in v {
                hasher.update_f32_canonical(c);
            }
        }
        for &c in &poly.center {
            hasher.update_f32_canonical(c);
        }
        hasher.update_u64(poly.portals.len() as u64);
        for portal in &poly.portals {
            hasher.update_u32(portal.neighbor_poly);
            for &c in &portal.left {
                hasher.update_f32_canonical(c);
            }
            for &c in &portal.right {
                hasher.update_f32_canonical(c);
            }
        }
    }

    hasher.finish()
}
