//! Pure-Rust deterministic Rapier 3D collider baking (`trimesh_static`, `convex_hull`,
//! `compound_vhacd`, `primitive_fit`, `none`), closed-manifold topology inspection, and smart
//! default collider policy selection (`RFC-005 §3`).

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec3, Vec3};
use rapier3d::geometry::SharedShape;
use rapier3d::na::Point3;
use rapier3d::parry::mass_properties::details::trimesh_signed_volume_and_center_of_mass;
use rapier3d::parry::transformation::convex_hull;
use rapier3d::parry::transformation::vhacd::{VHACD, VHACDParameters};
use tethys_core::math::{canonical_f32_bits, canonicalize_zero_f32};

use crate::cooked::{CookedCollider, CookedColliderShape, PrimitiveColliderShape};
use crate::error::{AssetError, AssetResult};
use crate::manifest::{AssetKind, ColliderManifest};
use crate::options::{ColliderMode, DEFAULT_VHACD_MAX_HULLS, MAX_VHACD_HULLS_LIMIT};

const RELATIVE_WELD_EPS: f64 = 1e-5;
const MIN_WELD_EPS: f64 = 1e-12;
const RELATIVE_COLLIDER_TRI_AREA_SQ: f64 = 1e-16;
const MIN_COLLIDER_TRI_AREA_SQ_ABS: f64 = 1e-36;
const MIN_PRIMITIVE_EXTENT: f32 = 1e-3;
const SMALL_DYNAMIC_PROP_MAX_EXTENT_M: f32 = 2.0;
const NON_ZERO_CENTER_EPS: f32 = 1e-4;

type IndexedTriMesh = (Vec<[f32; 3]>, Vec<[u32; 3]>);
type NaHullMesh = (Vec<Point3<f32>>, Vec<[u32; 3]>);

/// Welded 3D geometric topology and metric AABB summary of a triangle mesh.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MeshTopologySummary {
    /// Number of non-degenerate triangles.
    pub valid_triangles: u32,
    /// Number of open boundary edges (incident to strictly 1 triangle in welded 3D space).
    pub open_boundary_edges: u32,
    /// Number of non-manifold edges (incident to `> 2` triangles or 2 conflicting-winding triangles).
    pub non_manifold_edges: u32,
    /// `true` when the mesh is non-empty, watertight (`open_boundary_edges == 0`), and orientably
    /// 2-manifold (`non_manifold_edges == 0`).
    pub is_closed_2_manifold: bool,
    /// Minimum AABB corner `[x, y, z]` in meters.
    pub bounds_min: [f32; 3],
    /// Maximum AABB corner `[x, y, z]` in meters.
    pub bounds_max: [f32; 3],
    /// Largest AABB axis dimension (`max(dx, dy, dz)`) in meters.
    pub max_extent: f32,
}

/// Validates finiteness and index bounds, computes metric AABB bounds, and classifies open
/// boundary vs non-manifold edges on welded 3D vertex positions.
pub fn analyze_mesh_topology(
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
) -> AssetResult<MeshTopologySummary> {
    if vertices.is_empty() {
        return Err(AssetError::invalid_collider(
            "collider mesh contains zero vertices",
        ));
    }

    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    for (vi, v) in vertices.iter().enumerate() {
        for axis in 0..3 {
            if !v[axis].is_finite() {
                return Err(AssetError::invalid_collider(format!(
                    "vertex {vi} contains non-finite coordinate"
                )));
            }
            min_v[axis] = min_v[axis].min(v[axis]);
            max_v[axis] = max_v[axis].max(v[axis]);
        }
    }

    let bounds_min = [
        canonicalize_zero_f32(min_v[0]),
        canonicalize_zero_f32(min_v[1]),
        canonicalize_zero_f32(min_v[2]),
    ];
    let bounds_max = [
        canonicalize_zero_f32(max_v[0]),
        canonicalize_zero_f32(max_v[1]),
        canonicalize_zero_f32(max_v[2]),
    ];
    let dx = (f64::from(bounds_max[0]) - f64::from(bounds_min[0])).max(0.0);
    let dy = (f64::from(bounds_max[1]) - f64::from(bounds_min[1])).max(0.0);
    let dz = (f64::from(bounds_max[2]) - f64::from(bounds_min[2])).max(0.0);
    let max_extent_f64 = dx.max(dy).max(dz);
    let max_extent = canonicalize_zero_f32(max_extent_f64 as f32);
    let weld_eps = (max_extent_f64 * RELATIVE_WELD_EPS).max(MIN_WELD_EPS);
    let min_area_sq = ((max_extent_f64 * max_extent_f64)
        * (max_extent_f64 * max_extent_f64)
        * RELATIVE_COLLIDER_TRI_AREA_SQ)
        .max(MIN_COLLIDER_TRI_AREA_SQ_ABS);

    let vlen = vertices.len() as u32;
    let mut edge_counts: BTreeMap<([i64; 3], [i64; 3]), (u32, i32)> = BTreeMap::new();
    let mut valid_triangles = 0_u32;

    for (ti, &[i0, i1, i2]) in indices.iter().enumerate() {
        if i0 >= vlen || i1 >= vlen || i2 >= vlen {
            return Err(AssetError::invalid_collider(format!(
                "triangle {ti} index [{i0}, {i1}, {i2}] out of bounds for {vlen} vertices"
            )));
        }
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let p0 = to_dvec3(vertices[i0 as usize]);
        let p1 = to_dvec3(vertices[i1 as usize]);
        let p2 = to_dvec3(vertices[i2 as usize]);
        if (p1 - p0).cross(p2 - p0).length_squared() <= min_area_sq {
            continue;
        }
        let k0 = weld_pos_key_rel(vertices[i0 as usize], bounds_min, weld_eps);
        let k1 = weld_pos_key_rel(vertices[i1 as usize], bounds_min, weld_eps);
        let k2 = weld_pos_key_rel(vertices[i2 as usize], bounds_min, weld_eps);
        if k0 == k1 || k1 == k2 || k0 == k2 {
            continue;
        }
        valid_triangles += 1;

        for (a, b) in [(k0, k1), (k1, k2), (k2, k0)] {
            let (emin, emax, sign) = if a < b { (a, b, 1_i32) } else { (b, a, -1_i32) };
            let entry = edge_counts.entry((emin, emax)).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += sign;
        }
    }

    let mut open_boundary_edges = 0_u32;
    let mut non_manifold_edges = 0_u32;
    for &(count, dir_balance) in edge_counts.values() {
        if count == 1 {
            open_boundary_edges += 1;
        } else if count != 2 || dir_balance != 0 {
            non_manifold_edges += 1;
        }
    }

    let is_closed_2_manifold =
        valid_triangles > 0 && open_boundary_edges == 0 && non_manifold_edges == 0;

    Ok(MeshTopologySummary {
        valid_triangles,
        open_boundary_edges,
        non_manifold_edges,
        is_closed_2_manifold,
        bounds_min,
        bounds_max,
        max_extent,
    })
}

/// Selects the smart default [`ColliderMode`] (`RFC-005 §3`) when `options.collider_mode` is `None`:
/// - [`ColliderMode::PrimitiveFit`] for rigged characters ([`AssetKind::MeshRigged`]).
/// - [`ColliderMode::ConvexHull`] for small closed dynamic props (`max_extent < 2.0 m` and closed
///   orientable 2-manifold).
/// - [`ColliderMode::TrimeshStatic`] for static environments, large architecture, or open doorway /
///   wall geometry.
pub fn select_default_collider_mode(
    kind: AssetKind,
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
) -> AssetResult<ColliderMode> {
    if kind == AssetKind::MeshRigged {
        return Ok(ColliderMode::PrimitiveFit);
    }
    let topo = analyze_mesh_topology(vertices, indices)?;
    if topo.is_closed_2_manifold
        && topo.max_extent > 0.0
        && topo.max_extent < SMALL_DYNAMIC_PROP_MAX_EXTENT_M
    {
        Ok(ColliderMode::ConvexHull)
    } else {
        Ok(ColliderMode::TrimeshStatic)
    }
}

/// Bakes a Rapier 3D [`CookedCollider`] and its semantic [`ColliderManifest`] summary from
/// normalized mesh `vertices` and triangle `indices`.
///
/// When `mode == ColliderMode::None`, returns `Ok((None, ColliderManifest { mode: ColliderMode::None, .. }))`.
pub fn bake_collider(
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
    mode: ColliderMode,
    vhacd_max_hulls: u32,
) -> AssetResult<(Option<CookedCollider>, ColliderManifest)> {
    // Validate vertex finiteness and index bounds upfront across all modes (including `None`).
    if mode == ColliderMode::None {
        for (vi, v) in vertices.iter().enumerate() {
            if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                return Err(AssetError::invalid_collider(format!(
                    "vertex {vi} contains non-finite coordinate"
                )));
            }
        }
        let vlen = vertices.len() as u32;
        for (ti, &[i0, i1, i2]) in indices.iter().enumerate() {
            if i0 >= vlen || i1 >= vlen || i2 >= vlen {
                return Err(AssetError::invalid_collider(format!(
                    "triangle {ti} index out of bounds"
                )));
            }
        }
        return Ok((
            None,
            ColliderManifest {
                mode: ColliderMode::None,
                shape: None,
                triangles: None,
                vertices: None,
                hull_count: None,
                volumetric_error_ratio: None,
                half_extents_m: None,
                radius_m: None,
                half_height_m: None,
                center_m: None,
            },
        ));
    }

    let topo = analyze_mesh_topology(vertices, indices)?;

    match mode {
        ColliderMode::None => unreachable!("handled above"),
        ColliderMode::TrimeshStatic => bake_trimesh_static(vertices, indices, &topo),
        ColliderMode::ConvexHull => bake_convex_hull(vertices),
        ColliderMode::CompoundVhacd => {
            bake_compound_vhacd(vertices, indices, vhacd_max_hulls, &topo)
        }
        ColliderMode::PrimitiveFit => bake_primitive_fit(vertices, &topo),
    }
}

/// Compatibility wrapper returning a [`CookedCollider`] directly (mapping [`ColliderMode::None`]
/// to [`CookedColliderShape::None`]).
pub fn cook_mesh_collider(
    positions: &[[f32; 3]],
    indices: &[[u32; 3]],
    mode: ColliderMode,
    vhacd_max_hulls: Option<u32>,
) -> AssetResult<CookedCollider> {
    let max_hulls = vhacd_max_hulls.unwrap_or(DEFAULT_VHACD_MAX_HULLS);
    let (opt_col, _manifest) = bake_collider(positions, indices, mode, max_hulls)?;
    Ok(opt_col.unwrap_or(CookedCollider {
        shape: CookedColliderShape::None,
    }))
}

#[inline]
fn to_dvec3(p: [f32; 3]) -> DVec3 {
    DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
}

fn weld_pos_key_rel(p: [f32; 3], bounds_min: [f32; 3], weld_eps: f64) -> [i64; 3] {
    [
        ((f64::from(p[0]) - f64::from(bounds_min[0])) / weld_eps).round() as i64,
        ((f64::from(p[1]) - f64::from(bounds_min[1])) / weld_eps).round() as i64,
        ((f64::from(p[2]) - f64::from(bounds_min[2])) / weld_eps).round() as i64,
    ]
}

fn canon_pt3(p: [f32; 3]) -> [f32; 3] {
    [
        canonicalize_zero_f32(p[0]),
        canonicalize_zero_f32(p[1]),
        canonicalize_zero_f32(p[2]),
    ]
}

fn filter_and_compact_trimesh(
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
    topo: &MeshTopologySummary,
) -> AssetResult<IndexedTriMesh> {
    let ext = f64::from(topo.max_extent);
    let min_area_sq = ((ext * ext) * (ext * ext) * RELATIVE_COLLIDER_TRI_AREA_SQ)
        .max(MIN_COLLIDER_TRI_AREA_SQ_ABS);

    let mut remap = vec![u32::MAX; vertices.len()];
    let mut out_verts = Vec::new();
    let mut out_tris = Vec::with_capacity(indices.len());

    for &[i0, i1, i2] in indices {
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let p0 = to_dvec3(vertices[i0 as usize]);
        let p1 = to_dvec3(vertices[i1 as usize]);
        let p2 = to_dvec3(vertices[i2 as usize]);
        if (p1 - p0).cross(p2 - p0).length_squared() <= min_area_sq {
            continue;
        }
        let mut mapped = [0_u32; 3];
        for (slot_idx, old_vi) in [i0, i1, i2].into_iter().enumerate() {
            let entry = &mut remap[old_vi as usize];
            if *entry == u32::MAX {
                let new_vi = out_verts.len() as u32;
                out_verts.push(canon_pt3(vertices[old_vi as usize]));
                *entry = new_vi;
            }
            mapped[slot_idx] = *entry;
        }
        out_tris.push(mapped);
    }

    if out_verts.is_empty() || out_tris.is_empty() {
        return Err(AssetError::invalid_collider(
            "mesh contains zero non-degenerate triangles",
        ));
    }
    Ok((out_verts, out_tris))
}

fn deduplicate_na_points(vertices: &[[f32; 3]]) -> Vec<Point3<f32>> {
    let mut seen: BTreeSet<[u32; 3]> = BTreeSet::new();
    let mut pts = Vec::with_capacity(vertices.len());
    for &raw in vertices {
        let p = canon_pt3(raw);
        let key = [
            canonical_f32_bits(p[0]),
            canonical_f32_bits(p[1]),
            canonical_f32_bits(p[2]),
        ];
        if seen.insert(key) {
            pts.push(Point3::new(p[0], p[1], p[2]));
        }
    }
    pts
}

fn na_points_to_canon_arrays(pts: &[Point3<f32>]) -> Vec<[f32; 3]> {
    let mut seen: BTreeSet<[u32; 3]> = BTreeSet::new();
    let mut out = Vec::with_capacity(pts.len());
    for pt in pts {
        let p = canon_pt3([pt.x, pt.y, pt.z]);
        let key = [
            canonical_f32_bits(p[0]),
            canonical_f32_bits(p[1]),
            canonical_f32_bits(p[2]),
        ];
        if seen.insert(key) {
            out.push(p);
        }
    }
    out
}

fn bake_trimesh_static(
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
    topo: &MeshTopologySummary,
) -> AssetResult<(Option<CookedCollider>, ColliderManifest)> {
    let (clean_verts, clean_tris) = filter_and_compact_trimesh(vertices, indices, topo)?;
    let tri_count = clean_tris.len() as u32;

    let collider = CookedCollider {
        shape: CookedColliderShape::TriMeshStatic {
            vertices: clean_verts,
            indices: clean_tris,
        },
    };
    collider.validate()?;
    let _ = collider.to_rapier_shared_shape(Vec3::ONE)?;

    let manifest = ColliderManifest {
        mode: ColliderMode::TrimeshStatic,
        shape: Some("trimesh".to_owned()),
        triangles: Some(tri_count),
        vertices: None,
        hull_count: None,
        volumetric_error_ratio: None,
        half_extents_m: None,
        radius_m: None,
        half_height_m: None,
        center_m: None,
    };
    Ok((Some(collider), manifest))
}

fn bake_convex_hull(
    vertices: &[[f32; 3]],
) -> AssetResult<(Option<CookedCollider>, ColliderManifest)> {
    let dedup_pts = deduplicate_na_points(vertices);
    if dedup_pts.len() < 4 || SharedShape::convex_hull(&dedup_pts).is_none() {
        return Err(AssetError::invalid_collider(
            "ConvexHull requires at least 4 non-coplanar 3D points",
        ));
    }

    let (hull_pts, _hull_tris) = convex_hull(&dedup_pts);
    let points = na_points_to_canon_arrays(&hull_pts);
    if points.len() < 4 {
        return Err(AssetError::invalid_collider(
            "computed ConvexHull has fewer than 4 distinct vertices",
        ));
    }

    let collider = CookedCollider {
        shape: CookedColliderShape::ConvexHull {
            points: points.clone(),
        },
    };
    collider.validate()?;
    let _ = collider.to_rapier_shared_shape(Vec3::ONE)?;

    let manifest = ColliderManifest {
        mode: ColliderMode::ConvexHull,
        shape: Some("convex_hull".to_owned()),
        triangles: None,
        vertices: Some(points.len() as u32),
        hull_count: None,
        volumetric_error_ratio: None,
        half_extents_m: None,
        radius_m: None,
        half_height_m: None,
        center_m: None,
    };
    Ok((Some(collider), manifest))
}

fn bake_compound_vhacd(
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
    vhacd_max_hulls: u32,
    topo: &MeshTopologySummary,
) -> AssetResult<(Option<CookedCollider>, ColliderManifest)> {
    if vhacd_max_hulls == 0 {
        return Err(AssetError::invalid_collider("vhacd_max_hulls must be >= 1"));
    }
    let max_hulls = vhacd_max_hulls.min(MAX_VHACD_HULLS_LIMIT);
    let (clean_verts, clean_tris) = filter_and_compact_trimesh(vertices, indices, topo)?;
    let na_points: Vec<Point3<f32>> = clean_verts
        .iter()
        .map(|p| Point3::new(p[0], p[1], p[2]))
        .collect();

    let params = VHACDParameters {
        max_convex_hulls: max_hulls,
        resolution: 32,
        ..VHACDParameters::default()
    };
    let decomp = VHACD::decompose(&params, &na_points, &clean_tris, true);
    let exact_hulls = decomp.compute_exact_convex_hulls(&na_points, &clean_tris);
    let voxel_hulls = decomp.compute_convex_hulls(4);

    let mut hull_meshes: Vec<NaHullMesh> = Vec::new();
    let part_count = exact_hulls.len().max(voxel_hulls.len());
    for i in 0..part_count {
        if let Some((pts, tris)) = exact_hulls.get(i)
            && pts.len() >= 4
            && !tris.is_empty()
            && SharedShape::convex_hull(pts).is_some()
        {
            hull_meshes.push((pts.clone(), tris.clone()));
            continue;
        }
        if let Some((vpts, vtris)) = voxel_hulls.get(i)
            && vpts.len() >= 4
            && !vtris.is_empty()
            && SharedShape::convex_hull(vpts).is_some()
        {
            hull_meshes.push((vpts.clone(), vtris.clone()));
        }
    }

    // Fallback to global convex hull if voxelization produced zero valid 3D parts (e.g. ultra-thin mesh).
    if hull_meshes.is_empty() {
        let dedup = deduplicate_na_points(&clean_verts);
        if dedup.len() < 4 || SharedShape::convex_hull(&dedup).is_none() {
            return Err(AssetError::invalid_collider(
                "CompoundVhacd requires non-coplanar 3D geometry",
            ));
        }
        hull_meshes.push(convex_hull(&dedup));
    }

    // Deterministically merge smallest-volume hull pairs if VHACD returned more than `max_hulls`.
    while hull_meshes.len() > (max_hulls as usize) {
        let mut best_pair = (0_usize, 1_usize);
        let mut best_merged_vol = f32::INFINITY;
        let mut best_merged_mesh: Option<NaHullMesh> = None;

        for a in 0..hull_meshes.len() {
            for b in (a + 1)..hull_meshes.len() {
                let mut combined =
                    Vec::with_capacity(hull_meshes[a].0.len() + hull_meshes[b].0.len());
                combined.extend_from_slice(&hull_meshes[a].0);
                combined.extend_from_slice(&hull_meshes[b].0);
                let merged = convex_hull(&combined);
                let vol = trimesh_signed_volume_and_center_of_mass(&merged.0, &merged.1)
                    .0
                    .abs();
                if vol < best_merged_vol {
                    best_merged_vol = vol;
                    best_pair = (a, b);
                    best_merged_mesh = Some(merged);
                }
            }
        }
        if let Some(merged_mesh) = best_merged_mesh {
            hull_meshes.remove(best_pair.1);
            hull_meshes[best_pair.0] = merged_mesh;
        } else {
            hull_meshes.truncate(max_hulls as usize);
            break;
        }
    }

    let hulls_vol: f32 = hull_meshes
        .iter()
        .map(|(pts, tris)| trimesh_signed_volume_and_center_of_mass(pts, tris).0.abs())
        .sum();
    let mesh_vol = if topo.is_closed_2_manifold {
        trimesh_signed_volume_and_center_of_mass(&na_points, &clean_tris)
            .0
            .abs()
    } else {
        // Open surface has no closed signed divergence volume; measure relative to voxelized hulls.
        let vox_vol: f32 = voxel_hulls
            .iter()
            .filter(|(pts, tris)| pts.len() >= 4 && !tris.is_empty())
            .map(|(pts, tris)| trimesh_signed_volume_and_center_of_mass(pts, tris).0.abs())
            .sum();
        if vox_vol > 1e-6 { vox_vol } else { hulls_vol }
    };

    let raw_err = (hulls_vol - mesh_vol).abs() / mesh_vol.max(1e-6);
    let volumetric_error_ratio = if raw_err.is_finite() {
        canonicalize_zero_f32(raw_err.max(0.0))
    } else {
        0.0
    };

    let mut hulls = Vec::with_capacity(hull_meshes.len());
    for (pts, _) in &hull_meshes {
        let arr = na_points_to_canon_arrays(pts);
        if arr.len() >= 4 {
            hulls.push(arr);
        }
    }
    if hulls.is_empty() {
        return Err(AssetError::invalid_collider(
            "CompoundVhacd produced zero valid convex hulls",
        ));
    }

    let hull_count = hulls.len() as u32;
    let collider = CookedCollider {
        shape: CookedColliderShape::CompoundVhacd {
            hulls,
            volumetric_error_ratio,
        },
    };
    collider.validate()?;
    let _ = collider.to_rapier_shared_shape(Vec3::ONE)?;

    let manifest = ColliderManifest {
        mode: ColliderMode::CompoundVhacd,
        shape: Some("compound_vhacd".to_owned()),
        triangles: None,
        vertices: None,
        hull_count: Some(hull_count),
        volumetric_error_ratio: Some(volumetric_error_ratio),
        half_extents_m: None,
        radius_m: None,
        half_height_m: None,
        center_m: None,
    };
    Ok((Some(collider), manifest))
}

fn bake_primitive_fit(
    vertices: &[[f32; 3]],
    topo: &MeshTopologySummary,
) -> AssetResult<(Option<CookedCollider>, ColliderManifest)> {
    let min_v = Vec3::from_array(topo.bounds_min);
    let max_v = Vec3::from_array(topo.bounds_max);
    let aabb_center = (min_v + max_v) * 0.5;

    // Also compute vertex centroid / covariance mean for tighter sphere/capsule centering.
    let mut sum = DVec3::ZERO;
    for v in vertices {
        sum += DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
    }
    let mean_d = sum / (vertices.len() as f64);
    let mean_center = Vec3::new(mean_d.x as f32, mean_d.y as f32, mean_d.z as f32);

    // 1. Candidate Box (AABB).
    let hx = canonicalize_zero_f32(((max_v.x - min_v.x) * 0.5).max(MIN_PRIMITIVE_EXTENT));
    let hy = canonicalize_zero_f32(((max_v.y - min_v.y) * 0.5).max(MIN_PRIMITIVE_EXTENT));
    let hz = canonicalize_zero_f32(((max_v.z - min_v.z) * 0.5).max(MIN_PRIMITIVE_EXTENT));
    let box_center = canon_pt3(aabb_center.to_array());
    let vol_box = 8.0 * f64::from(hx) * f64::from(hy) * f64::from(hz);

    // 2. Candidate Sphere (tighter of AABB center vs mean centroid).
    let r_aabb = vertices
        .iter()
        .map(|&v| (Vec3::from_array(v) - aabb_center).length())
        .fold(0.0_f32, f32::max);
    let r_mean = vertices
        .iter()
        .map(|&v| (Vec3::from_array(v) - mean_center).length())
        .fold(0.0_f32, f32::max);
    let (sphere_c, raw_sphere_r) = if r_mean < r_aabb {
        (mean_center, r_mean)
    } else {
        (aabb_center, r_aabb)
    };
    let sphere_radius = canonicalize_zero_f32(raw_sphere_r.max(MIN_PRIMITIVE_EXTENT));
    let sphere_center = canon_pt3(sphere_c.to_array());
    let vol_sphere = (4.0 / 3.0) * core::f64::consts::PI * f64::from(sphere_radius).powi(3);

    // 3. Candidate CapsuleY (1D optimal enclosing cylinder half-height `hh in [0, hy]`).
    let cap_c = Vec3::new(aabb_center.x, aabb_center.y, aabb_center.z);
    let cap_center = canon_pt3(cap_c.to_array());
    let samples: Vec<(f32, f32)> = vertices
        .iter()
        .map(|&v| {
            let dx = v[0] - cap_c.x;
            let dz = v[2] - cap_c.z;
            let r_xz_sq = dx * dx + dz * dz;
            let dy = (v[1] - cap_c.y).abs();
            (r_xz_sq, dy)
        })
        .collect();

    let eval_capsule = |hh: f32| -> (f32, f64) {
        let mut max_r_sq = 0.0_f32;
        for &(r_xz_sq, dy) in &samples {
            let ey = (dy - hh).max(0.0);
            let r_sq = r_xz_sq + ey * ey;
            if r_sq > max_r_sq {
                max_r_sq = r_sq;
            }
        }
        let r = max_r_sq.sqrt().max(MIN_PRIMITIVE_EXTENT);
        let r64 = f64::from(r);
        let hh64 = f64::from(hh);
        let vol = core::f64::consts::PI * r64 * r64 * (2.0 * hh64 + (4.0 / 3.0) * r64);
        (r, vol)
    };

    let max_r_xz = samples
        .iter()
        .map(|&(rxz_sq, _)| rxz_sq.sqrt())
        .fold(0.0_f32, f32::max);

    let mut best_cap_hh = (hy - max_r_xz).max(0.0);
    let (mut best_cap_r, mut vol_capsule) = eval_capsule(best_cap_hh);

    const GRID_STEPS: u32 = 48;
    for step in 0..=GRID_STEPS {
        let cand_hh = hy * ((step as f32) / (GRID_STEPS as f32));
        let (cand_r, cand_vol) = eval_capsule(cand_hh);
        if cand_vol < vol_capsule {
            vol_capsule = cand_vol;
            best_cap_r = cand_r;
            best_cap_hh = cand_hh;
        }
    }
    let cap_radius = canonicalize_zero_f32(best_cap_r);
    let cap_half_height = canonicalize_zero_f32(best_cap_hh.max(0.0));

    // A zero-height capsule IS a sphere — prefer `Sphere` whenever `half_height` is negligible!
    let capsule_is_true_pill =
        cap_half_height > 0.05 * cap_radius && vol_capsule < vol_sphere * 0.995;

    let (prim, shape_name, half_extents_m, radius_m, half_height_m, chosen_center) =
        if capsule_is_true_pill && vol_capsule <= vol_box {
            (
                PrimitiveColliderShape::CapsuleY {
                    radius: cap_radius,
                    half_height: cap_half_height,
                    center: cap_center,
                },
                "capsule",
                None,
                Some(cap_radius),
                Some(cap_half_height),
                cap_center,
            )
        } else if vol_sphere <= vol_box {
            (
                PrimitiveColliderShape::Sphere {
                    radius: sphere_radius,
                    center: sphere_center,
                },
                "sphere",
                None,
                Some(sphere_radius),
                None,
                sphere_center,
            )
        } else {
            (
                PrimitiveColliderShape::Box {
                    half_extents: [hx, hy, hz],
                    center: box_center,
                },
                "box",
                Some([hx, hy, hz]),
                None,
                None,
                box_center,
            )
        };

    let center_m = (chosen_center[0].abs() > NON_ZERO_CENTER_EPS
        || chosen_center[1].abs() > NON_ZERO_CENTER_EPS
        || chosen_center[2].abs() > NON_ZERO_CENTER_EPS)
        .then_some(chosen_center);

    let collider = CookedCollider {
        shape: CookedColliderShape::PrimitiveFit(prim),
    };
    collider.validate()?;
    let _ = collider.to_rapier_shared_shape(Vec3::ONE)?;

    let manifest = ColliderManifest {
        mode: ColliderMode::PrimitiveFit,
        shape: Some(shape_name.to_owned()),
        triangles: None,
        vertices: None,
        hull_count: None,
        volumetric_error_ratio: None,
        half_extents_m,
        radius_m,
        half_height_m,
        center_m,
    };
    Ok((Some(collider), manifest))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapier3d::math::Isometry;
    use rapier3d::na::Vector3;
    use rapier3d::parry::query::Ray;

    /// Builds a 3D wall (`x in [-2, 2], y in [0, 3], z in [-0.2, 0.2]`) with an open doorway
    /// (`x in [-0.6, 0.6], y in [0, 2.1]`) running completely clear along Z.
    fn build_3d_doorway_wall_geometry() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        let mut add_box = |min: [f32; 3], max: [f32; 3]| {
            let base = vertices.len() as u32;
            let [x0, y0, z0] = min;
            let [x1, y1, z1] = max;
            vertices.extend_from_slice(&[
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ]);
            indices.extend_from_slice(&[
                [base, base + 2, base + 1],
                [base, base + 3, base + 2],
                [base + 4, base + 5, base + 6],
                [base + 4, base + 6, base + 7],
                [base, base + 4, base + 7],
                [base, base + 7, base + 3],
                [base + 1, base + 2, base + 6],
                [base + 1, base + 6, base + 5],
                [base + 3, base + 7, base + 6],
                [base + 3, base + 6, base + 2],
                [base, base + 1, base + 5],
                [base, base + 5, base + 4],
            ]);
        };

        // Left pillar, right pillar, and top lintel leaving `[-0.6, 0.6] x [0.0, 2.1]` open!
        add_box([-2.0, 0.0, -0.2], [-0.6, 3.0, 0.2]);
        add_box([0.6, 0.0, -0.2], [2.0, 3.0, 0.2]);
        add_box([-0.6, 2.1, -0.2], [0.6, 3.0, 0.2]);

        (vertices, indices)
    }

    #[test]
    fn trimesh_static_preserves_open_doorway_while_convex_hull_seals_it() {
        let (verts, tris) = build_3d_doorway_wall_geometry();

        // Smart default selects `TrimeshStatic` for large static doorway wall (`max_extent = 4.0 >= 2.0`).
        assert_eq!(
            select_default_collider_mode(AssetKind::MeshStatic, &verts, &tris).unwrap(),
            ColliderMode::TrimeshStatic
        );

        let (trimesh_opt, trimesh_manifest) =
            bake_collider(&verts, &tris, ColliderMode::TrimeshStatic, 16).unwrap();
        assert_eq!(trimesh_manifest.mode, ColliderMode::TrimeshStatic);
        assert_eq!(trimesh_manifest.shape.as_deref(), Some("trimesh"));
        let trimesh_shape = trimesh_opt
            .unwrap()
            .to_rapier_shared_shape(Vec3::ONE)
            .unwrap();

        let (hull_opt, hull_manifest) =
            bake_collider(&verts, &tris, ColliderMode::ConvexHull, 16).unwrap();
        assert_eq!(hull_manifest.mode, ColliderMode::ConvexHull);
        assert_eq!(hull_manifest.shape.as_deref(), Some("convex_hull"));
        let hull_shape = hull_opt.unwrap().to_rapier_shared_shape(Vec3::ONE).unwrap();

        // Cast a horizontal ray straight through the open doorway at `(0.0, 1.0, -2.0) -> +Z`:
        let doorway_ray = Ray::new(Point3::new(0.0, 1.0, -2.0), Vector3::new(0.0, 0.0, 1.0));
        let wall_pillar_ray = Ray::new(Point3::new(-1.3, 1.0, -2.0), Vector3::new(0.0, 0.0, 1.0));
        let iso = Isometry::identity();

        assert!(
            trimesh_shape
                .cast_ray(&iso, &doorway_ray, 10.0, true)
                .is_none(),
            "TrimeshStatic MUST leave the open doorway completely passable!"
        );
        assert!(
            trimesh_shape
                .cast_ray(&iso, &wall_pillar_ray, 10.0, true)
                .is_some(),
            "TrimeshStatic MUST still block rays hitting the solid left wall pillar!"
        );
        assert!(
            hull_shape
                .cast_ray(&iso, &doorway_ray, 10.0, true)
                .is_some(),
            "ConvexHull seals the concave doorway opening (demonstrating RFC-005 §3 anti-trap)"
        );
    }

    #[test]
    fn compound_vhacd_primitive_fit_none_and_smart_defaults() {
        // 1. Concave doorway block -> CompoundVhacd bounded by `vhacd_max_hulls` + volumetric error.
        let (verts, tris) = build_3d_doorway_wall_geometry();
        let (vhacd_opt, vhacd_manifest) =
            bake_collider(&verts, &tris, ColliderMode::CompoundVhacd, 8).unwrap();
        let vhacd_col = vhacd_opt.unwrap();
        let hull_count = vhacd_manifest.hull_count.unwrap();
        assert!((1..=8).contains(&hull_count));
        assert!(vhacd_manifest.volumetric_error_ratio.unwrap() >= 0.0);
        let vhacd_shape = vhacd_col.to_rapier_shared_shape(Vec3::ONE).unwrap();
        assert!(vhacd_shape.as_compound().is_some());

        // 2. Small closed 1m box (`max_extent = 1.0 < 2.0` & closed 2-manifold) -> smart default `ConvexHull`,
        //    and `PrimitiveFit` selects `"box"`.
        let box_verts = vec![
            [-0.5, 0.0, -0.5],
            [0.5, 0.0, -0.5],
            [0.5, 1.0, -0.5],
            [-0.5, 1.0, -0.5],
            [-0.5, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 1.0, 0.5],
            [-0.5, 1.0, 0.5],
        ];
        let box_tris = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
            [3, 7, 6],
            [3, 6, 2],
            [0, 1, 5],
            [0, 5, 4],
        ];
        assert_eq!(
            select_default_collider_mode(AssetKind::MeshStatic, &box_verts, &box_tris).unwrap(),
            ColliderMode::ConvexHull
        );
        let (_, box_fit) =
            bake_collider(&box_verts, &box_tris, ColliderMode::PrimitiveFit, 16).unwrap();
        assert_eq!(box_fit.shape.as_deref(), Some("box"));
        assert_eq!(box_fit.half_extents_m, Some([0.5, 0.5, 0.5]));

        // 3. Tall humanoid capsule cloud -> smart default for `MeshRigged` is `PrimitiveFit` -> `"capsule"`.
        let mut char_verts = Vec::new();
        for ring in 0..=8 {
            let t = (ring as f32) / 8.0;
            let y = 0.35 + 1.12 * t;
            for seg in 0..12 {
                let a = (seg as f32) * core::f32::consts::TAU / 12.0;
                char_verts.push([0.35 * a.cos(), y, 0.35 * a.sin()]);
            }
        }
        char_verts.push([0.0, 0.0, 0.0]);
        char_verts.push([0.0, 1.82, 0.0]);
        assert_eq!(
            select_default_collider_mode(AssetKind::MeshRigged, &char_verts, &[[0, 1, 2]]).unwrap(),
            ColliderMode::PrimitiveFit
        );
        let (_, cap_fit) =
            bake_collider(&char_verts, &[[0, 1, 2]], ColliderMode::PrimitiveFit, 16).unwrap();
        assert_eq!(cap_fit.shape.as_deref(), Some("capsule"));
        assert!(cap_fit.radius_m.unwrap() > 0.3);
        assert!(cap_fit.half_height_m.unwrap() > 0.4);

        // 4. Spherical point cloud -> `PrimitiveFit` selects `"sphere"`.
        let mut sphere_verts = Vec::new();
        for lat in 0..=8 {
            let phi = core::f32::consts::PI * (lat as f32) / 8.0;
            for lon in 0..16 {
                let theta = core::f32::consts::TAU * (lon as f32) / 16.0;
                sphere_verts.push([
                    0.5 * phi.sin() * theta.cos(),
                    0.5 * phi.cos(),
                    0.5 * phi.sin() * theta.sin(),
                ]);
            }
        }
        let (_, sph_fit) =
            bake_collider(&sphere_verts, &[[0, 1, 2]], ColliderMode::PrimitiveFit, 16).unwrap();
        assert_eq!(sph_fit.shape.as_deref(), Some("sphere"));
        assert!((sph_fit.radius_m.unwrap() - 0.5).abs() < 1e-2);

        // 5. `ColliderMode::None` -> `(None, ColliderManifest { mode: None, .. })`.
        let (none_col, none_manifest) =
            bake_collider(&box_verts, &box_tris, ColliderMode::None, 16).unwrap();
        assert!(none_col.is_none());
        assert_eq!(none_manifest.mode, ColliderMode::None);
    }
}
