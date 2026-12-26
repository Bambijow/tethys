//! Deterministic, open-mesh-safe local-space signed distance field (`*.tsdf`) baking for 3D
//! meshes.
//!
//! Uses a compact median-split BVH over triangle AABBs for fast exact Euclidean point-to-triangle
//! queries. For closed orientable 2-manifold meshes (`topo.is_closed_2_manifold == true`), inside
//! vs. outside sign is classified deterministically via 3 non-axis-aligned BVH rays with clean
//! consensus and an exact `f64` Van Oosterom–Strackee solid-angle winding number fallback for
//! grazing cases. For open or non-manifold meshes (`topo.is_closed_2_manifold == false`), sign
//! classification is bypassed entirely and strictly non-negative unsigned shell distances are
//! stored so open walls can never invert half-space into solid volume.

use glam::{DVec3, Vec3};
use tethys_core::math::canonicalize_zero_f32;

use crate::cooked::{
    CookedMeshSdf, MAX_SDF_AXIS_DIM, MAX_SDF_VOXELS, MIN_SDF_AXIS_DIM, quantize_distance_snorm16,
};
use crate::error::{AssetError, AssetResult};
use crate::ingest::collider::MeshTopologySummary;

const MIN_SDF_PAD_M: f64 = 0.10;
const RELATIVE_SDF_PAD_RATIO: f64 = 0.10;
const BVH_LEAF_MAX_TRIS: usize = 4;
const RAY_T_MIN: f64 = 1e-12;
const RAY_DET_EPS: f64 = 1e-11;
const RAY_BARY_GRAZE_EPS: f64 = 1e-7;
const RAY_T_GRAZE_EPS: f64 = 1e-9;
const SURFACE_ZERO_DIST_SQ: f32 = 1e-16;

/// Three deterministic, linearly independent, irrational-ratio unit ray directions chosen so
/// axis-aligned boxes, grids, and symmetric spheres avoid systematic face/edge alignment.
const SIGN_RAY_RAW_DIRS: [[f64; 3]; 3] = [
    [1.0, 0.314_159_265_358_979_3, 0.271_828_182_845_904_5],
    [-0.236_067_977_499_789_7, 1.0, 0.414_213_562_373_095_05],
    [0.173_205_080_756_887_72, -0.223_606_797_749_978_96, 1.0],
];

#[derive(Copy, Clone, Debug)]
struct SdfTri {
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
    centroid: Vec3,
    orig_index: usize,
}

#[derive(Copy, Clone, Debug)]
struct BvhNode {
    aabb_min: Vec3,
    aabb_max: Vec3,
    /// When `count > 0`, first triangle index in `tris`; when `count == 0`, left child node index.
    left_or_first: u32,
    /// When `count == 0`, right child node index; ignored when `count > 0`.
    right: u32,
    /// Number of triangles in leaf (`0` marks an internal node).
    count: u32,
}

struct TriBvh {
    tris: Vec<SdfTri>,
    nodes: Vec<BvhNode>,
}

impl TriBvh {
    fn build(mut tris: Vec<SdfTri>) -> Self {
        let estimated_nodes = (tris.len() * 2).max(1);
        let mut nodes = Vec::with_capacity(estimated_nodes);
        let len = tris.len();
        build_bvh_node(&mut tris, &mut nodes, 0, len);
        Self { tris, nodes }
    }

    /// Computes exact minimum squared Euclidean distance from `p` to any triangle in the mesh.
    fn min_dist_sq(&self, p: Vec3, stack: &mut Vec<u32>) -> f32 {
        if self.nodes.is_empty() {
            return f32::INFINITY;
        }
        stack.clear();
        stack.push(0);
        let mut best_sq = f32::INFINITY;

        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx as usize];
            if aabb_point_dist_sq(node.aabb_min, node.aabb_max, p) >= best_sq {
                continue;
            }
            if node.count > 0 {
                let start = node.left_or_first as usize;
                let end = start + node.count as usize;
                for tri in &self.tris[start..end] {
                    if aabb_point_dist_sq(tri.aabb_min, tri.aabb_max, p) >= best_sq {
                        continue;
                    }
                    let d2 = point_to_triangle_dist_sq(p, tri.v0, tri.v1, tri.v2);
                    if d2 < best_sq {
                        best_sq = d2;
                    }
                }
            } else {
                let left_idx = node.left_or_first;
                let right_idx = node.right;
                let left_node = self.nodes[left_idx as usize];
                let right_node = self.nodes[right_idx as usize];
                let d_left = aabb_point_dist_sq(left_node.aabb_min, left_node.aabb_max, p);
                let d_right = aabb_point_dist_sq(right_node.aabb_min, right_node.aabb_max, p);

                // Push farther child first so the closer child is popped and tightens `best_sq` first.
                if d_left <= d_right {
                    if d_right < best_sq {
                        stack.push(right_idx);
                    }
                    if d_left < best_sq {
                        stack.push(left_idx);
                    }
                } else {
                    if d_left < best_sq {
                        stack.push(left_idx);
                    }
                    if d_right < best_sq {
                        stack.push(right_idx);
                    }
                }
            }
        }

        best_sq
    }

    /// Classifies whether `p` lies strictly inside a closed orientable 2-manifold mesh.
    ///
    /// Casts 3 deterministic irrational-direction rays through the BVH and accumulates each ray's
    /// signed crossing count (`+1` when `dot(ray_dir, e1 x e2) > 0`, `-1` when `< 0`, matching
    /// outward CCW triangle winding). Whenever at least two clean (non-grazing) rays agree on
    /// nonzero winding (`signed_count != 0`), returns their consensus in `O(log T)` time. For
    /// rare edge/vertex-grazing voxels or ray disagreement, falls back to exact `f64`
    /// Van Oosterom–Strackee generalized solid-angle winding number (`|W(p)| > 0.5`).
    fn is_inside_closed_manifold(
        &self,
        p: Vec3,
        ray_dirs: &[DVec3; 3],
        stack: &mut Vec<u32>,
    ) -> bool {
        let p64 = DVec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z));
        let mut clean_inside = 0_u32;
        let mut clean_outside = 0_u32;

        for &dir in ray_dirs {
            let (inside, clean) = self.cast_ray_parity(p64, dir, stack);
            if clean {
                if inside {
                    clean_inside += 1;
                } else {
                    clean_outside += 1;
                }
            }
        }

        if clean_inside >= 2 && clean_outside == 0 {
            return true;
        }
        if clean_outside >= 2 && clean_inside == 0 {
            return false;
        }

        self.winding_number_abs(p64) > 0.5
    }

    fn cast_ray_parity(&self, origin: DVec3, dir: DVec3, stack: &mut Vec<u32>) -> (bool, bool) {
        if self.nodes.is_empty() {
            return (false, true);
        }
        let inv_dir = DVec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        stack.clear();
        stack.push(0);

        let mut signed_count = 0_i32;
        let mut clean = true;

        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx as usize];
            if !ray_intersects_aabb(origin, inv_dir, node.aabb_min, node.aabb_max) {
                continue;
            }
            if node.count > 0 {
                let start = node.left_or_first as usize;
                let end = start + node.count as usize;
                for tri in &self.tris[start..end] {
                    if !ray_intersects_aabb(origin, inv_dir, tri.aabb_min, tri.aabb_max) {
                        continue;
                    }
                    let (crossing, tri_clean) = ray_triangle_hit(origin, dir, tri);
                    if !tri_clean {
                        clean = false;
                    }
                    signed_count = signed_count.saturating_add(crossing);
                }
            } else {
                stack.push(node.right);
                stack.push(node.left_or_first);
            }
        }

        (signed_count != 0, clean)
    }

    /// Exact `f64` Van Oosterom–Strackee solid-angle generalized winding number magnitude `|W(p)|`.
    fn winding_number_abs(&self, p: DVec3) -> f64 {
        let mut solid_angle_sum = 0.0_f64;
        for tri in &self.tris {
            let a = DVec3::new(
                f64::from(tri.v0.x),
                f64::from(tri.v0.y),
                f64::from(tri.v0.z),
            ) - p;
            let b = DVec3::new(
                f64::from(tri.v1.x),
                f64::from(tri.v1.y),
                f64::from(tri.v1.z),
            ) - p;
            let c = DVec3::new(
                f64::from(tri.v2.x),
                f64::from(tri.v2.y),
                f64::from(tri.v2.z),
            ) - p;

            let la = a.length();
            let lb = b.length();
            let lc = c.length();
            if la <= 1e-15 || lb <= 1e-15 || lc <= 1e-15 {
                continue;
            }

            let num = a.dot(b.cross(c));
            let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
            solid_angle_sum += 2.0 * num.atan2(den);
        }
        (solid_angle_sum / (4.0 * core::f64::consts::PI)).abs()
    }
}

fn build_bvh_node(tris: &mut [SdfTri], nodes: &mut Vec<BvhNode>, start: usize, end: usize) -> u32 {
    let mut aabb_min = Vec3::splat(f32::INFINITY);
    let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
    let mut cent_min = Vec3::splat(f32::INFINITY);
    let mut cent_max = Vec3::splat(f32::NEG_INFINITY);

    for tri in &tris[start..end] {
        aabb_min = aabb_min.min(tri.aabb_min);
        aabb_max = aabb_max.max(tri.aabb_max);
        cent_min = cent_min.min(tri.centroid);
        cent_max = cent_max.max(tri.centroid);
    }

    let count = end - start;
    let node_idx = nodes.len() as u32;
    if count <= BVH_LEAF_MAX_TRIS {
        nodes.push(BvhNode {
            aabb_min,
            aabb_max,
            left_or_first: start as u32,
            right: 0,
            count: count as u32,
        });
        return node_idx;
    }

    // Reserve slot for internal node so parent index stays stable.
    nodes.push(BvhNode {
        aabb_min,
        aabb_max,
        left_or_first: 0,
        right: 0,
        count: 0,
    });

    let cent_ext = cent_max - cent_min;
    let axis = if cent_ext.x >= cent_ext.y && cent_ext.x >= cent_ext.z {
        0
    } else if cent_ext.y >= cent_ext.z {
        1
    } else {
        2
    };

    let mid = start + count / 2;
    tris[start..end].select_nth_unstable_by(mid - start, |a, b| {
        a.centroid[axis]
            .total_cmp(&b.centroid[axis])
            .then_with(|| a.orig_index.cmp(&b.orig_index))
    });

    let left = build_bvh_node(tris, nodes, start, mid);
    let right = build_bvh_node(tris, nodes, mid, end);
    nodes[node_idx as usize].left_or_first = left;
    nodes[node_idx as usize].right = right;
    node_idx
}

#[inline]
fn aabb_point_dist_sq(min: Vec3, max: Vec3, p: Vec3) -> f32 {
    let clamped = p.clamp(min, max);
    (p - clamped).length_squared()
}

/// Exact Ericson (*Real-Time Collision Detection*, §5.1.5) closest-point-on-triangle squared
/// distance across all 7 Voronoi regions (3 vertices, 3 edges, face interior).
#[inline]
fn point_to_triangle_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let closest = a + ab * v;
        return (p - closest).length_squared();
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let closest = a + ac * w;
        return (p - closest).length_squared();
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = (d4 - d3) / denom;
        let closest = b + (c - b) * w;
        return (p - closest).length_squared();
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let closest = a + ab * v + ac * w;
    (p - closest).length_squared()
}

#[inline]
fn ray_intersects_aabb(origin: DVec3, inv_dir: DVec3, min: Vec3, max: Vec3) -> bool {
    // Small slab expansion avoids missing boundary-grazing triangles during parity test.
    let pad = 1e-6_f64;
    let min64 = DVec3::new(
        f64::from(min.x) - pad,
        f64::from(min.y) - pad,
        f64::from(min.z) - pad,
    );
    let max64 = DVec3::new(
        f64::from(max.x) + pad,
        f64::from(max.y) + pad,
        f64::from(max.z) + pad,
    );

    let t1 = (min64 - origin) * inv_dir;
    let t2 = (max64 - origin) * inv_dir;
    let tmin = t1.min(t2);
    let tmax = t1.max(t2);

    let enter = tmin.x.max(tmin.y).max(tmin.z);
    let exit = tmax.x.min(tmax.y).min(tmax.z);
    exit >= enter.max(0.0)
}

/// Möller–Trumbore `f64` ray-triangle intersection returning `(signed_crossing, is_clean)`.
///
/// `signed_crossing` is `+1` when the ray crosses in the same direction as the outward CCW
/// triangle normal (`dot(dir, e1 x e2) > 0`, i.e., `det < 0`), `-1` when crossing opposite to the
/// outward normal (`det > 0`), and `0` on a miss. Marks `is_clean = false` whenever the ray is
/// nearly parallel to the triangle plane or passes within a tiny tolerance of an edge, vertex, or
/// the ray origin so callers can fall back to the exact solid-angle winding number.
#[inline]
fn ray_triangle_hit(origin: DVec3, dir: DVec3, tri: &SdfTri) -> (i32, bool) {
    let v0 = DVec3::new(
        f64::from(tri.v0.x),
        f64::from(tri.v0.y),
        f64::from(tri.v0.z),
    );
    let v1 = DVec3::new(
        f64::from(tri.v1.x),
        f64::from(tri.v1.y),
        f64::from(tri.v1.z),
    );
    let v2 = DVec3::new(
        f64::from(tri.v2.x),
        f64::from(tri.v2.y),
        f64::from(tri.v2.z),
    );

    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = dir.cross(e2);
    // Note: `e1.dot(dir.cross(e2)) == -dir.dot(e1.cross(e2))`.
    let det = e1.dot(pvec);

    if det.abs() < RAY_DET_EPS {
        // Ray nearly coplanar with triangle; flag ambiguous if ray passes close to the triangle's
        // plane rather than far away.
        let tvec = origin - v0;
        let normal = e1.cross(e2);
        let n_len = normal.length();
        let plane_dist = if n_len > 0.0 {
            (tvec.dot(normal) / n_len).abs()
        } else {
            f64::INFINITY
        };
        return (0, plane_dist > 1e-6);
    }

    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if u < -RAY_BARY_GRAZE_EPS || u > 1.0 + RAY_BARY_GRAZE_EPS {
        return (0, true);
    }

    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < -RAY_BARY_GRAZE_EPS || (u + v) > 1.0 + RAY_BARY_GRAZE_EPS {
        return (0, true);
    }

    let t = e2.dot(qvec) * inv_det;
    if t < -RAY_T_GRAZE_EPS {
        return (0, true);
    }

    let w = 1.0 - u - v;
    let grazing = u.abs() < RAY_BARY_GRAZE_EPS
        || v.abs() < RAY_BARY_GRAZE_EPS
        || w.abs() < RAY_BARY_GRAZE_EPS
        || t.abs() < RAY_T_GRAZE_EPS;

    let hit = t > RAY_T_MIN && u >= 0.0 && v >= 0.0 && (u + v) <= 1.0;
    let crossing = if hit {
        // `dot(dir, e1.cross(e2)) == -det`: positive when exiting an outward CCW shell.
        if det < 0.0 { 1 } else { -1 }
    } else {
        0
    };
    (crossing, !grazing)
}

/// Computes adaptive SDF grid dimensions proportional to `extents` within
/// `[MIN_SDF_AXIS_DIM, MAX_SDF_AXIS_DIM]` while guaranteeing `nx * ny * nz <= MAX_SDF_VOXELS`.
fn compute_adaptive_dims(extents: [f64; 3]) -> [u32; 3] {
    let max_ext = extents[0].max(extents[1]).max(extents[2]).max(1e-6);
    let mut dims = [MIN_SDF_AXIS_DIM; 3];
    for a in 0..3 {
        let scaled = (extents[a] / max_ext) * f64::from(MAX_SDF_AXIS_DIM);
        dims[a] = (scaled.round() as u32).clamp(MIN_SDF_AXIS_DIM, MAX_SDF_AXIS_DIM);
    }

    while (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize) > MAX_SDF_VOXELS {
        let mut best_axis = 0;
        for a in 1..3 {
            if dims[a] > dims[best_axis] {
                best_axis = a;
            }
        }
        if dims[best_axis] <= MIN_SDF_AXIS_DIM {
            break;
        }
        dims[best_axis] -= 1;
    }

    dims
}

/// Bakes a deterministic local-space [`CookedMeshSdf`] (`*.tsdf`) from normalized mesh
/// `vertices`, triangle `indices`, and its welded [`MeshTopologySummary`].
///
/// # Open-Mesh Safety
/// - When `topo.is_closed_2_manifold == true`, interior voxels store negative signed distances
///   and exterior voxels store positive distances (`is_closed_manifold = true`).
/// - When `topo.is_closed_2_manifold == false` (single-sided planes, open walls, non-manifold
///   geometry), winding/ray parity is **never** evaluated and strictly non-negative unsigned shell
///   distances (`>= 0.0`) are stored (`is_closed_manifold = false`).
pub fn bake_mesh_sdf(
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
    topo: &MeshTopologySummary,
) -> AssetResult<CookedMeshSdf> {
    if vertices.is_empty() {
        return Err(AssetError::invalid_collider(
            "cannot bake mesh SDF from zero vertices",
        ));
    }
    for (vi, v) in vertices.iter().enumerate() {
        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
            return Err(AssetError::invalid_collider(format!(
                "SDF vertex {vi} contains non-finite coordinate"
            )));
        }
    }
    for a in 0..3 {
        if !topo.bounds_min[a].is_finite()
            || !topo.bounds_max[a].is_finite()
            || topo.bounds_min[a] > topo.bounds_max[a]
        {
            return Err(AssetError::invalid_collider(
                "MeshTopologySummary contains invalid or non-finite bounds",
            ));
        }
    }

    let vlen = vertices.len() as u32;
    let mut tris = Vec::with_capacity(indices.len());
    for (ti, &[i0, i1, i2]) in indices.iter().enumerate() {
        if i0 >= vlen || i1 >= vlen || i2 >= vlen {
            return Err(AssetError::invalid_collider(format!(
                "SDF triangle {ti} index [{i0}, {i1}, {i2}] out of bounds for {vlen} vertices"
            )));
        }
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let v0 = Vec3::from_array(vertices[i0 as usize]);
        let v1 = Vec3::from_array(vertices[i1 as usize]);
        let v2 = Vec3::from_array(vertices[i2 as usize]);
        if (v1 - v0).cross(v2 - v0).length_squared() <= 0.0 {
            continue;
        }
        let aabb_min = v0.min(v1).min(v2);
        let aabb_max = v0.max(v1).max(v2);
        let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
        tris.push(SdfTri {
            v0,
            v1,
            v2,
            aabb_min,
            aabb_max,
            centroid,
            orig_index: ti,
        });
    }

    if tris.is_empty() {
        return Err(AssetError::invalid_collider(
            "cannot bake mesh SDF from zero non-degenerate triangles",
        ));
    }

    let raw_ext = [
        (f64::from(topo.bounds_max[0]) - f64::from(topo.bounds_min[0])).max(0.0),
        (f64::from(topo.bounds_max[1]) - f64::from(topo.bounds_min[1])).max(0.0),
        (f64::from(topo.bounds_max[2]) - f64::from(topo.bounds_min[2])).max(0.0),
    ];
    let max_raw_ext = raw_ext[0].max(raw_ext[1]).max(raw_ext[2]);
    let pad = (RELATIVE_SDF_PAD_RATIO * max_raw_ext).max(MIN_SDF_PAD_M);

    let mut bounds_min = [0.0_f32; 3];
    let mut bounds_max = [0.0_f32; 3];
    let mut padded_ext = [0.0_f64; 3];

    for a in 0..3 {
        let mut lo = (f64::from(topo.bounds_min[a]) - pad) as f32;
        let mut hi = (f64::from(topo.bounds_max[a]) + pad) as f32;
        if lo >= hi {
            let fallback_half = (lo.abs().max(1.0) * 1e-3).max(MIN_SDF_PAD_M as f32);
            lo -= fallback_half;
            hi += fallback_half;
        }
        bounds_min[a] = canonicalize_zero_f32(lo);
        bounds_max[a] = canonicalize_zero_f32(hi);
        padded_ext[a] = (f64::from(bounds_max[a]) - f64::from(bounds_min[a])).max(1e-6);
    }

    let dims = compute_adaptive_dims(padded_ext);
    let diag = (padded_ext[0] * padded_ext[0]
        + padded_ext[1] * padded_ext[1]
        + padded_ext[2] * padded_ext[2])
        .sqrt() as f32;
    let max_distance_m = canonicalize_zero_f32(diag.max(1e-3));

    let bvh = TriBvh::build(tris);
    let ray_dirs = [
        DVec3::from_array(SIGN_RAY_RAW_DIRS[0]).normalize(),
        DVec3::from_array(SIGN_RAY_RAW_DIRS[1]).normalize(),
        DVec3::from_array(SIGN_RAY_RAW_DIRS[2]).normalize(),
    ];

    let nx = dims[0] as usize;
    let ny = dims[1] as usize;
    let nz = dims[2] as usize;
    let total_voxels = nx * ny * nz;
    let mut voxels_i16 = vec![0_i16; total_voxels];

    let cell_size = [
        padded_ext[0] / (nx as f64),
        padded_ext[1] / (ny as f64),
        padded_ext[2] / (nz as f64),
    ];

    let is_closed = topo.is_closed_2_manifold;
    let mut stack = Vec::with_capacity(64);

    for z in 0..nz {
        let pz = (f64::from(bounds_min[2]) + (z as f64 + 0.5) * cell_size[2]) as f32;
        let z_off = z * nx * ny;
        for y in 0..ny {
            let py = (f64::from(bounds_min[1]) + (y as f64 + 0.5) * cell_size[1]) as f32;
            let yz_off = z_off + y * nx;
            for x in 0..nx {
                let px = (f64::from(bounds_min[0]) + (x as f64 + 0.5) * cell_size[0]) as f32;
                let p = Vec3::new(px, py, pz);

                let dist_sq = bvh.min_dist_sq(p, &mut stack);
                let signed_dist = if dist_sq <= SURFACE_ZERO_DIST_SQ {
                    0.0_f32
                } else {
                    let unsigned_dist = dist_sq.sqrt();
                    if is_closed && bvh.is_inside_closed_manifold(p, &ray_dirs, &mut stack) {
                        -unsigned_dist
                    } else {
                        unsigned_dist
                    }
                };

                let q = quantize_distance_snorm16(signed_dist, max_distance_m);
                voxels_i16[yz_off + x] = if is_closed { q } else { q.max(0) };
            }
        }
    }

    let sdf = CookedMeshSdf {
        dims,
        bounds_min,
        bounds_max,
        max_distance_m,
        is_closed_manifold: is_closed,
        voxels_i16,
    };
    sdf.validate()?;
    Ok(sdf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::collider::analyze_mesh_topology;

    fn make_unit_box_mesh() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        // Closed CCW outward unit box [-0.5, 0.5]^3
        let verts = vec![
            [-0.5, -0.5, -0.5], // 0
            [0.5, -0.5, -0.5],  // 1
            [0.5, 0.5, -0.5],   // 2
            [-0.5, 0.5, -0.5],  // 3
            [-0.5, -0.5, 0.5],  // 4
            [0.5, -0.5, 0.5],   // 5
            [0.5, 0.5, 0.5],    // 6
            [-0.5, 0.5, 0.5],   // 7
        ];
        let tris = vec![
            // +Z
            [4, 5, 6],
            [4, 6, 7],
            // -Z
            [1, 0, 3],
            [1, 3, 2],
            // +X
            [5, 1, 2],
            [5, 2, 6],
            // -X
            [0, 4, 7],
            [0, 7, 3],
            // +Y
            [7, 6, 2],
            [7, 2, 3],
            // -Y
            [0, 1, 5],
            [0, 5, 4],
        ];
        (verts, tris)
    }

    fn make_uv_sphere_mesh(
        radius: f32,
        rings: usize,
        sectors: usize,
    ) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut verts = Vec::new();
        let mut tris = Vec::new();

        // Top pole (index 0)
        verts.push([0.0, radius, 0.0]);
        for r in 1..rings {
            let phi = core::f32::consts::PI * (r as f32) / (rings as f32);
            let y = radius * phi.cos();
            let sin_phi = radius * phi.sin();
            for s in 0..sectors {
                let theta = 2.0 * core::f32::consts::PI * (s as f32) / (sectors as f32);
                verts.push([sin_phi * theta.cos(), y, sin_phi * theta.sin()]);
            }
        }
        // Bottom pole
        let bottom_idx = verts.len() as u32;
        verts.push([0.0, -radius, 0.0]);

        // Top cap (outward CCW)
        for s in 0..sectors {
            let a = 1 + s as u32;
            let b = 1 + ((s + 1) % sectors) as u32;
            tris.push([0, b, a]);
        }

        // Middle bands
        for r in 0..(rings - 2) {
            let row0 = 1 + (r * sectors) as u32;
            let row1 = 1 + ((r + 1) * sectors) as u32;
            for s in 0..sectors {
                let s_next = ((s + 1) % sectors) as u32;
                let a = row0 + s as u32;
                let b = row0 + s_next;
                let c = row1 + s as u32;
                let d = row1 + s_next;
                tris.push([a, b, d]);
                tris.push([a, d, c]);
            }
        }

        // Bottom cap
        let last_row = 1 + ((rings - 2) * sectors) as u32;
        for s in 0..sectors {
            let a = last_row + s as u32;
            let b = last_row + ((s + 1) % sectors) as u32;
            tris.push([bottom_idx, a, b]);
        }

        (verts, tris)
    }

    #[test]
    fn closed_unit_box_sdf_has_negative_interior_positive_exterior_and_accurate_surface() {
        let (verts, tris) = make_unit_box_mesh();
        let topo = analyze_mesh_topology(&verts, &tris).unwrap();
        assert!(topo.is_closed_2_manifold);

        let sdf = bake_mesh_sdf(&verts, &tris, &topo).unwrap();
        assert!(sdf.is_closed_manifold);
        for d in sdf.dims {
            assert!((MIN_SDF_AXIS_DIM..=MAX_SDF_AXIS_DIM).contains(&d));
        }

        let voxel_size = (sdf.bounds_max[0] - sdf.bounds_min[0]) / (sdf.dims[0] as f32);

        // Center of [-0.5, 0.5]^3 is at signed distance -0.5 m.
        let center_d = sdf.sample_trilinear([0.0, 0.0, 0.0]);
        assert!(
            center_d < -0.4,
            "expected deep negative distance at unit box center, got {center_d}"
        );
        assert!(
            (center_d - (-0.5)).abs() < voxel_size,
            "center distance {center_d} drifted from -0.5 by >= voxel_size ({voxel_size})"
        );

        // Points on each face must be near 0 within voxel_size.
        for surface_pt in [
            [0.5, 0.0, 0.0],
            [-0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.0, 0.0, -0.5],
        ] {
            let sd = sdf.sample_trilinear(surface_pt);
            assert!(
                sd.abs() < voxel_size,
                "surface point {surface_pt:?} sampled {sd}, expected |d| < {voxel_size}"
            );
        }

        // Exterior points inside and outside padded AABB must be strictly positive.
        assert!(sdf.sample_trilinear([0.58, 0.0, 0.0]) > 0.0);
        assert!(sdf.sample_trilinear([2.0, 0.0, 0.0]) > 1.0);

        // Determinism check: baking twice produces bit-identical encoded bytes.
        let sdf2 = bake_mesh_sdf(&verts, &tris, &topo).unwrap();
        assert_eq!(sdf.encode_bytes().unwrap(), sdf2.encode_bytes().unwrap());
    }

    #[test]
    fn closed_sphere_sdf_has_negative_center_positive_outside_and_accurate_surface() {
        let radius = 1.0_f32;
        let (verts, tris) = make_uv_sphere_mesh(radius, 16, 32);
        assert!(tris.len() > 900);
        let topo = analyze_mesh_topology(&verts, &tris).unwrap();
        assert!(topo.is_closed_2_manifold);

        let sdf = bake_mesh_sdf(&verts, &tris, &topo).unwrap();
        assert!(sdf.is_closed_manifold);
        let voxel_size = (sdf.bounds_max[0] - sdf.bounds_min[0]) / (sdf.dims[0] as f32);

        let center_d = sdf.sample_trilinear([0.0, 0.0, 0.0]);
        assert!(
            center_d < -0.9,
            "expected center distance near -1.0, got {center_d}"
        );
        assert!((center_d - (-radius)).abs() < voxel_size);

        // Surface points on unit sphere
        for surface_pt in [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.577_350_26, 0.577_350_26, 0.577_350_26],
        ] {
            let sd = sdf.sample_trilinear(surface_pt);
            assert!(
                sd.abs() < voxel_size,
                "sphere surface point {surface_pt:?} sampled {sd}, expected |d| < {voxel_size}"
            );
        }

        // Exterior point
        let out_d = sdf.sample_trilinear([1.15, 0.0, 0.0]);
        assert!(
            out_d > 0.05,
            "expected positive exterior distance, got {out_d}"
        );
        assert!(sdf.sample_trilinear([3.0, 0.0, 0.0]) > 1.5);
    }

    #[test]
    fn open_single_sided_planar_quad_wall_never_inverts_half_space() {
        // Single-sided open wall quad in XY plane at z = 0 (`[-2, 2] x [0, 3]`).
        let verts = vec![
            [-2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 3.0, 0.0],
            [-2.0, 3.0, 0.0],
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let topo = analyze_mesh_topology(&verts, &tris).unwrap();
        assert!(
            !topo.is_closed_2_manifold,
            "planar quad must be classified as open (not closed 2-manifold)"
        );

        let sdf = bake_mesh_sdf(&verts, &tris, &topo).unwrap();
        assert!(!sdf.is_closed_manifold);
        assert!(
            sdf.voxels_i16.iter().all(|&v| v >= 0),
            "100% of voxels in an open-mesh SDF must be >= 0"
        );

        // Probe BOTH sides of the wall (+Z and -Z) across interior & exterior distances.
        for z in [-2.0_f32, -0.5, -0.25, -0.05, 0.0, 0.05, 0.25, 0.5, 2.0] {
            let d = sdf.sample_trilinear([0.0, 1.5, z]);
            assert!(
                d >= 0.0,
                "open wall SDF must remain >= 0.0 on both sides (z={z}, got {d})"
            );
        }

        // Distances on +Z and -Z sides should be symmetric and strictly positive away from z = 0.
        let d_pos = sdf.sample_trilinear([0.0, 1.5, 0.3]);
        let d_neg = sdf.sample_trilinear([0.0, 1.5, -0.3]);
        assert!(d_pos > 0.2 && d_neg > 0.2);
        assert!((d_pos - d_neg).abs() < 0.05);
    }

    fn append_box(
        verts: &mut Vec<[f32; 3]>,
        tris: &mut Vec<[u32; 3]>,
        min: [f32; 3],
        max: [f32; 3],
        flip_winding: bool,
    ) {
        let base = verts.len() as u32;
        verts.extend_from_slice(&[
            [min[0], min[1], min[2]], // 0
            [max[0], min[1], min[2]], // 1
            [max[0], max[1], min[2]], // 2
            [min[0], max[1], min[2]], // 3
            [min[0], min[1], max[2]], // 4
            [max[0], min[1], max[2]], // 5
            [max[0], max[1], max[2]], // 6
            [min[0], max[1], max[2]], // 7
        ]);
        let box_tris = [
            // +Z
            [4, 5, 6],
            [4, 6, 7],
            // -Z
            [1, 0, 3],
            [1, 3, 2],
            // +X
            [5, 1, 2],
            [5, 2, 6],
            // -X
            [0, 4, 7],
            [0, 7, 3],
            // +Y
            [7, 6, 2],
            [7, 2, 3],
            // -Y
            [0, 1, 5],
            [0, 5, 4],
        ];
        for [a, b, c] in box_tris {
            if flip_winding {
                tris.push([base + a, base + c, base + b]);
            } else {
                tris.push([base + a, base + b, base + c]);
            }
        }
    }

    #[test]
    fn overlapping_closed_outward_boxes_interior_overlap_is_negative() {
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        // Two overlapping outward-wound closed boxes sharing [-0.25, 0.25] x [-0.5, 0.5]^2.
        append_box(
            &mut verts,
            &mut tris,
            [-1.0, -0.5, -0.5],
            [0.25, 0.5, 0.5],
            false,
        );
        append_box(
            &mut verts,
            &mut tris,
            [-0.25, -0.5, -0.5],
            [1.0, 0.5, 0.5],
            false,
        );

        let topo = analyze_mesh_topology(&verts, &tris).unwrap();
        assert!(topo.is_closed_2_manifold);

        let sdf = bake_mesh_sdf(&verts, &tris, &topo).unwrap();
        assert!(sdf.is_closed_manifold);

        // Interior overlap region must be strictly negative (winding = +2 != 0).
        for overlap_pt in [[0.0, 0.0, 0.0], [0.05, 0.1, -0.1], [-0.05, -0.1, 0.1]] {
            let d = sdf.sample_trilinear(overlap_pt);
            assert!(
                d < 0.0,
                "overlapping closed boxes interior point {overlap_pt:?} must be strictly negative, got {d}"
            );
        }

        // Single-box interior regions are also strictly negative.
        assert!(sdf.sample_trilinear([-0.6, 0.0, 0.0]) < 0.0);
        assert!(sdf.sample_trilinear([0.6, 0.0, 0.0]) < 0.0);

        // Exterior points must be strictly positive.
        for ext_pt in [[1.5, 0.0, 0.0], [-1.5, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            let d = sdf.sample_trilinear(ext_pt);
            assert!(
                d > 0.0,
                "overlapping closed boxes exterior point {ext_pt:?} must be strictly positive, got {d}"
            );
        }
    }

    #[test]
    fn hollow_room_outer_outward_inner_inward_cavity_is_positive_and_wall_is_negative() {
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        // Outer outward-wound box [-1.0, 1.0]^3 + inner inward-wound cavity [-0.5, 0.5]^3.
        append_box(
            &mut verts,
            &mut tris,
            [-1.0, -1.0, -1.0],
            [1.0, 1.0, 1.0],
            false,
        );
        append_box(
            &mut verts,
            &mut tris,
            [-0.5, -0.5, -0.5],
            [0.5, 0.5, 0.5],
            true,
        );

        let topo = analyze_mesh_topology(&verts, &tris).unwrap();
        assert!(topo.is_closed_2_manifold);

        let sdf = bake_mesh_sdf(&verts, &tris, &topo).unwrap();
        assert!(sdf.is_closed_manifold);

        // Interior cavity point has signed crossing count +1 + (-1) == 0 -> strictly positive.
        let cavity_d = sdf.sample_trilinear([0.0, 0.0, 0.0]);
        assert!(
            cavity_d > 0.25,
            "hollow room cavity center must be strictly positive, got {cavity_d}"
        );

        // Wall interior points (between 0.5 and 1.0) have signed crossing count +1 -> strictly negative.
        for wall_pt in [[0.75, 0.0, 0.0], [-0.75, 0.0, 0.0], [0.0, 0.75, 0.0]] {
            let d = sdf.sample_trilinear(wall_pt);
            assert!(
                d < 0.0,
                "hollow room wall point {wall_pt:?} must be strictly negative, got {d}"
            );
        }

        // Exterior points must be strictly positive.
        for ext_pt in [[1.5, 0.0, 0.0], [0.0, -1.5, 0.0], [0.0, 0.0, 1.5]] {
            let d = sdf.sample_trilinear(ext_pt);
            assert!(
                d > 0.0,
                "hollow room exterior point {ext_pt:?} must be strictly positive, got {d}"
            );
        }
    }
}
