//! Pure-Rust deterministic post-transform vertex-cache optimization (Forsyth `CACHE_SIZE = 32`),
//! vertex-fetch remapping, MikkTSpace-compatible orthonormal tangent generation, and seam-,
//! boundary-, and skin-weight-preserving Quadric Error Metric (QEM) LOD simplification
//! (`LOD0..=LOD3`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use glam::{DVec3, Vec2, Vec3};
use tethys_core::math::canonicalize_zero_f32;

use crate::cooked::{CookedMeshLod, CookedSubmesh, CookedVertex};
use crate::error::{AssetError, AssetResult};

/// Simulated GPU post-transform vertex cache capacity for Forsyth triangle reordering.
pub const POST_TRANSFORM_CACHE_SIZE: usize = 32;

/// Minimum `LOD0` triangle count required before generating simplified `LOD1..=LOD3` levels.
pub const MIN_SIMPLIFY_TRIANGLES: u32 = 12;

/// Target triangle retention ratios across `LOD0..=LOD3` (`100%`, `50%`, `25%`, `12.5%`).
pub const LOD_TARGET_RATIOS: [f32; 4] = [1.0, 0.5, 0.25, 0.125];

const FORSYTH_CACHE_DECAY_POWER: f32 = 1.5;
const FORSYTH_LAST_TRI_SCORE: f32 = 0.75;
const FORSYTH_VALENCE_BOOST_SCALE: f32 = 2.0;
const FORSYTH_VALENCE_BOOST_POWER: f32 = 0.5;

const RELATIVE_POS_WELD_EPS: f64 = 1e-5;
const MIN_POS_WELD_EPS: f64 = 1e-12;
const SEAM_UV_EPS_SQ: f32 = 1e-6;
const SEAM_NORMAL_COS_MIN: f32 = 0.95;
const SHARP_CREASE_COS_MAX: f64 = 0.5;
const STRAIGHT_SEAM_COS_MIN: f64 = 0.98;
const SEAM_QUADRIC_PENALTY: f64 = 250.0;
const MIN_COLLAPSE_NORMAL_DOT: f64 = 0.35;
const RELATIVE_MIN_TRI_AREA_SQ: f64 = 1e-14;
const ABS_MIN_TRI_AREA_SQ: f64 = 1e-34;

/// Validates finiteness and canonicalizes `-0.0 -> +0.0`, unit normal, orthonormal tangent, and
/// normalized top-4 skinning weights (when present) on a single [`CookedVertex`].
pub fn canonicalize_vertex(v: &mut CookedVertex) -> AssetResult<()> {
    for c in v.pos {
        if !c.is_finite() {
            return Err(AssetError::parse("mesh_opt", "non-finite vertex position"));
        }
    }
    for c in v.normal {
        if !c.is_finite() {
            return Err(AssetError::parse("mesh_opt", "non-finite vertex normal"));
        }
    }
    for c in v.tangent {
        if !c.is_finite() {
            return Err(AssetError::parse("mesh_opt", "non-finite vertex tangent"));
        }
    }
    for c in v.uv0 {
        if !c.is_finite() {
            return Err(AssetError::parse("mesh_opt", "non-finite vertex uv0"));
        }
    }
    if v.joints.is_some() != v.weights.is_some() {
        return Err(AssetError::parse(
            "mesh_opt",
            "vertex joints and weights must be both present or both absent",
        ));
    }

    v.pos = [
        canonicalize_zero_f32(v.pos[0]),
        canonicalize_zero_f32(v.pos[1]),
        canonicalize_zero_f32(v.pos[2]),
    ];

    let n = Vec3::from_array(v.normal)
        .try_normalize()
        .unwrap_or(Vec3::Y);
    v.normal = [
        canonicalize_zero_f32(n.x),
        canonicalize_zero_f32(n.y),
        canonicalize_zero_f32(n.z),
    ];

    let raw_t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
    let sign_w = if v.tangent[3] < 0.0 { -1.0 } else { 1.0 };
    v.tangent = orthonormalize_tangent_against_normal(raw_t, n, sign_w);

    v.uv0 = [
        canonicalize_zero_f32(v.uv0[0]),
        canonicalize_zero_f32(v.uv0[1]),
    ];

    if let (Some(joints), Some(weights)) = (v.joints, v.weights) {
        let (norm_j, norm_w) = normalize_skin_weights(joints, weights)?;
        v.joints = Some(norm_j);
        v.weights = Some(norm_w);
    }

    Ok(())
}

/// Validates, merges duplicate bone influences, deterministically sorts (descending weight,
/// tie-broken by ascending joint index), and re-normalizes 4-bone skinning weights so
/// `(weights.iter().sum::<f32>() - 1.0).abs() <= 1e-6`.
pub fn normalize_skin_weights(
    joints: [u16; 4],
    weights: [f32; 4],
) -> AssetResult<([u16; 4], [f32; 4])> {
    let mut acc: BTreeMap<u16, f64> = BTreeMap::new();
    for k in 0..4 {
        let w = weights[k];
        if !w.is_finite() || w < -1e-5 {
            return Err(AssetError::parse(
                "mesh_opt",
                format!("invalid skinning weight {w}"),
            ));
        }
        let clamped = w.max(0.0);
        if clamped > 0.0 {
            *acc.entry(joints[k]).or_insert(0.0) += f64::from(clamped);
        }
    }
    Ok(finalize_top4_influences(acc, joints[0]))
}

/// Blends two 4-joint skinning influences `(ja, wa)` and `(jb, wb)` at interpolation parameter
/// `t in [0.0, 1.0]` (`(1 - t) * A + t * B`), keeping the top 4 joint influences deterministically
/// and re-normalizing so `sum == 1.0`.
pub fn blend_skin_weights(
    ja: [u16; 4],
    wa: [f32; 4],
    jb: [u16; 4],
    wb: [f32; 4],
    t: f32,
) -> ([u16; 4], [f32; 4]) {
    let t_clamped = f64::from(t.clamp(0.0, 1.0));
    let inv_t = 1.0 - t_clamped;
    let mut acc: BTreeMap<u16, f64> = BTreeMap::new();

    for k in 0..4 {
        let w = f64::from(wa[k].max(0.0)) * inv_t;
        if w > 0.0 {
            *acc.entry(ja[k]).or_insert(0.0) += w;
        }
    }
    for k in 0..4 {
        let w = f64::from(wb[k].max(0.0)) * t_clamped;
        if w > 0.0 {
            *acc.entry(jb[k]).or_insert(0.0) += w;
        }
    }
    let fallback_joint = if t_clamped <= 0.5 { ja[0] } else { jb[0] };
    finalize_top4_influences(acc, fallback_joint)
}

fn finalize_top4_influences(acc: BTreeMap<u16, f64>, fallback_joint: u16) -> ([u16; 4], [f32; 4]) {
    let mut ranked: Vec<(u16, f64)> = acc.into_iter().filter(|&(_, w)| w > 0.0).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(4);

    let sum: f64 = ranked.iter().map(|&(_, w)| w).sum();
    if sum <= 1e-12 || ranked.is_empty() {
        return ([fallback_joint, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }

    let mut out_j = [0_u16; 4];
    let mut out_w = [0.0_f32; 4];
    for (i, &(joint, weight)) in ranked.iter().enumerate() {
        out_j[i] = joint;
        out_w[i] = canonicalize_zero_f32((weight / sum) as f32);
    }

    // Absorb IEEE-754 rounding residual into the dominant weight so `sum == 1.0` within 1e-6.
    let tail_sum = out_w[1] + out_w[2] + out_w[3];
    out_w[0] = canonicalize_zero_f32((1.0_f32 - tail_sum).clamp(0.0, 1.0));
    (out_j, out_w)
}

fn orthonormalize_tangent_against_normal(raw_t: Vec3, unit_n: Vec3, sign_w: f32) -> [f32; 4] {
    let projected = raw_t - unit_n * unit_n.dot(raw_t);
    if let Some(t_unit) = projected.try_normalize() {
        return [
            canonicalize_zero_f32(t_unit.x),
            canonicalize_zero_f32(t_unit.y),
            canonicalize_zero_f32(t_unit.z),
            if sign_w < 0.0 { -1.0 } else { 1.0 },
        ];
    }

    // Safe deterministic orthonormal fallback (`[1, 0, 0, 1]` whenever normal is not parallel to X).
    let x_proj = Vec3::X - unit_n * unit_n.x;
    if let Some(t_unit) = x_proj.try_normalize() {
        [
            canonicalize_zero_f32(t_unit.x),
            canonicalize_zero_f32(t_unit.y),
            canonicalize_zero_f32(t_unit.z),
            1.0,
        ]
    } else {
        let y_proj = (Vec3::Y - unit_n * unit_n.y)
            .try_normalize()
            .unwrap_or(Vec3::Y);
        [
            canonicalize_zero_f32(y_proj.x),
            canonicalize_zero_f32(y_proj.y),
            canonicalize_zero_f32(y_proj.z),
            1.0,
        ]
    }
}

/// Generates deterministic MikkTSpace-compatible angle-weighted orthonormal vertex tangents
/// `[tx, ty, tz, handedness]` from `pos`, `normal`, and `uv0`.
///
/// Uses `[1.0, 0.0, 0.0, 1.0]` (projected orthogonal to `normal` when `normal ≈ ±X`) as a safe
/// deterministic fallback whenever UVs are absent or degenerate.
pub fn generate_mikktspace_tangents(
    vertices: &mut [CookedVertex],
    indices: &[u32],
) -> AssetResult<()> {
    if indices.len() % 3 != 0 {
        return Err(AssetError::parse(
            "mesh_opt",
            "triangle index count must be a multiple of 3 for tangent generation",
        ));
    }
    let vcount = vertices.len();
    for &idx in indices {
        if (idx as usize) >= vcount {
            return Err(AssetError::parse(
                "mesh_opt",
                format!("triangle index {idx} out of bounds for {vcount} vertices"),
            ));
        }
    }

    let mut tan1 = vec![Vec3::ZERO; vcount];
    let mut tan2 = vec![Vec3::ZERO; vcount];

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;

        let p0 = Vec3::from_array(vertices[i0].pos);
        let p1 = Vec3::from_array(vertices[i1].pos);
        let p2 = Vec3::from_array(vertices[i2].pos);

        let uv0 = Vec2::from_array(vertices[i0].uv0);
        let uv1 = Vec2::from_array(vertices[i1].uv0);
        let uv2 = Vec2::from_array(vertices[i2].uv0);

        let dp1 = p1 - p0;
        let dp2 = p2 - p0;
        let duv1 = uv1 - uv0;
        let duv2 = uv2 - uv0;

        let det = duv1.x * duv2.y - duv1.y * duv2.x;
        if !det.is_finite() || det.abs() <= 1e-12 {
            continue;
        }
        let inv_det = 1.0 / det;
        let s_dir = (dp1 * duv2.y - dp2 * duv1.y) * inv_det;
        let t_dir = (dp2 * duv1.x - dp1 * duv2.x) * inv_det;

        let Some(s_unit) = s_dir.try_normalize() else {
            continue;
        };
        let Some(t_unit) = t_dir.try_normalize() else {
            continue;
        };

        // Weight each corner by its opening angle at that vertex (MikkTSpace convention).
        let w0 = corner_angle(p1 - p0, p2 - p0);
        let w1 = corner_angle(p2 - p1, p0 - p1);
        let w2 = corner_angle(p0 - p2, p1 - p2);

        tan1[i0] += s_unit * w0;
        tan2[i0] += t_unit * w0;
        tan1[i1] += s_unit * w1;
        tan2[i1] += t_unit * w1;
        tan1[i2] += s_unit * w2;
        tan2[i2] += t_unit * w2;
    }

    for (vi, v) in vertices.iter_mut().enumerate() {
        let n = Vec3::from_array(v.normal)
            .try_normalize()
            .unwrap_or(Vec3::Y);
        v.normal = [
            canonicalize_zero_f32(n.x),
            canonicalize_zero_f32(n.y),
            canonicalize_zero_f32(n.z),
        ];
        let t = tan1[vi];
        let b = tan2[vi];
        let ortho = t - n * n.dot(t);
        if let Some(t_unit) = ortho.try_normalize() {
            let handedness = if n.cross(t_unit).dot(b) < 0.0 {
                -1.0
            } else {
                1.0
            };
            v.tangent = [
                canonicalize_zero_f32(t_unit.x),
                canonicalize_zero_f32(t_unit.y),
                canonicalize_zero_f32(t_unit.z),
                handedness,
            ];
        } else {
            v.tangent = orthonormalize_tangent_against_normal(Vec3::ZERO, n, 1.0);
        }
    }

    Ok(())
}

fn corner_angle(e_a: Vec3, e_b: Vec3) -> f32 {
    let (Some(a), Some(b)) = (e_a.try_normalize(), e_b.try_normalize()) else {
        return 0.0;
    };
    a.dot(b).clamp(-1.0, 1.0).acos()
}

/// Reorders triangles within each submesh using Tom Forsyth's linear-speed post-transform
/// vertex-cache optimizer (`CACHE_SIZE = 32`) and remaps vertices in first-fetch order.
pub fn optimize_lod_vertex_cache(lod: &CookedMeshLod) -> AssetResult<CookedMeshLod> {
    if lod.indices.len() % 3 != 0 {
        return Err(AssetError::parse(
            "mesh_opt",
            "LOD indices length must be a multiple of 3",
        ));
    }
    let vcount = lod.vertices.len();
    let mut clean_vertices = lod.vertices.clone();
    for v in &mut clean_vertices {
        canonicalize_vertex(v)?;
    }
    for &idx in &lod.indices {
        if (idx as usize) >= vcount {
            return Err(AssetError::parse(
                "mesh_opt",
                format!("LOD index {idx} out of bounds for {vcount} vertices"),
            ));
        }
    }

    if lod.indices.is_empty() {
        return Ok(CookedMeshLod {
            level: lod.level,
            vertices: Vec::new(),
            indices: Vec::new(),
            submeshes: Vec::new(),
        });
    }

    let mut reordered_indices = Vec::with_capacity(lod.indices.len());
    let mut new_submeshes = Vec::with_capacity(lod.submeshes.len());

    if lod.submeshes.is_empty() {
        forsyth_reorder_range(&lod.indices, vcount, &mut reordered_indices);
    } else {
        for sub in &lod.submeshes {
            if sub.first_index % 3 != 0 || sub.index_count % 3 != 0 {
                return Err(AssetError::parse(
                    "mesh_opt",
                    "submesh first_index and index_count must be multiples of 3",
                ));
            }
            let start = sub.first_index as usize;
            let end = start.saturating_add(sub.index_count as usize);
            if end > lod.indices.len() {
                return Err(AssetError::parse(
                    "mesh_opt",
                    "submesh index range exceeds LOD indices",
                ));
            }
            if sub.index_count == 0 {
                continue;
            }
            let new_first = reordered_indices.len() as u32;
            forsyth_reorder_range(&lod.indices[start..end], vcount, &mut reordered_indices);
            let new_count = (reordered_indices.len() as u32) - new_first;
            new_submeshes.push(CookedSubmesh {
                material: sub.material.clone(),
                first_index: new_first,
                index_count: new_count,
            });
        }
    }

    // Linear post-cache vertex fetch optimization: assign compact vertex IDs in first-reference order.
    let mut remap = vec![u32::MAX; vcount];
    let mut fetched_vertices = Vec::with_capacity(vcount.min(reordered_indices.len()));
    let mut fetched_indices = Vec::with_capacity(reordered_indices.len());

    for &old_idx in &reordered_indices {
        let slot = &mut remap[old_idx as usize];
        if *slot == u32::MAX {
            let new_idx = fetched_vertices.len() as u32;
            fetched_vertices.push(clean_vertices[old_idx as usize].clone());
            *slot = new_idx;
        }
        fetched_indices.push(*slot);
    }

    Ok(CookedMeshLod {
        level: lod.level,
        vertices: fetched_vertices,
        indices: fetched_indices,
        submeshes: new_submeshes,
    })
}

fn forsyth_vertex_score(cache_pos: Option<usize>, active_tris: u32) -> f32 {
    if active_tris == 0 {
        return -1.0;
    }
    let cache_score = match cache_pos {
        None => 0.0,
        Some(pos) if pos < 3 => FORSYTH_LAST_TRI_SCORE,
        Some(pos) if pos < POST_TRANSFORM_CACHE_SIZE => {
            let scaler = 1.0 / ((POST_TRANSFORM_CACHE_SIZE - 3) as f32);
            let norm = ((POST_TRANSFORM_CACHE_SIZE - pos) as f32) * scaler;
            norm.powf(FORSYTH_CACHE_DECAY_POWER)
        }
        Some(_) => 0.0,
    };
    let valence_score =
        FORSYTH_VALENCE_BOOST_SCALE * (active_tris as f32).powf(-FORSYTH_VALENCE_BOOST_POWER);
    cache_score + valence_score
}

fn forsyth_reorder_range(range_indices: &[u32], num_vertices: usize, out_indices: &mut Vec<u32>) {
    let num_tris = range_indices.len() / 3;
    if num_tris <= 1 {
        out_indices.extend_from_slice(range_indices);
        return;
    }

    let mut active_tris = vec![0_u32; num_vertices];
    for &v in range_indices {
        active_tris[v as usize] += 1;
    }

    // Build CSR vertex -> incident triangle list.
    let mut offsets = vec![0_usize; num_vertices + 1];
    for v in 0..num_vertices {
        offsets[v + 1] = offsets[v] + (active_tris[v] as usize);
    }
    let mut cursor = offsets.clone();
    let mut adj_tris = vec![0_u32; range_indices.len()];
    for (ti, tri) in range_indices.chunks_exact(3).enumerate() {
        for &v in tri {
            let vi = v as usize;
            adj_tris[cursor[vi]] = ti as u32;
            cursor[vi] += 1;
        }
    }

    let mut v_cache_pos: Vec<Option<usize>> = vec![None; num_vertices];
    let mut v_score = vec![0.0_f32; num_vertices];
    for v in 0..num_vertices {
        if active_tris[v] > 0 {
            v_score[v] = forsyth_vertex_score(None, active_tris[v]);
        }
    }

    let mut tri_emitted = vec![false; num_tris];
    let mut tri_score = vec![0.0_f32; num_tris];
    let mut best_tri = 0_usize;
    let mut best_score = f32::NEG_INFINITY;

    for (ti, tri) in range_indices.chunks_exact(3).enumerate() {
        let s = v_score[tri[0] as usize] + v_score[tri[1] as usize] + v_score[tri[2] as usize];
        tri_score[ti] = s;
        if s > best_score {
            best_score = s;
            best_tri = ti;
        }
    }

    let mut lru_cache: Vec<usize> = Vec::with_capacity(POST_TRANSFORM_CACHE_SIZE + 3);
    let mut scan_seed = 0_usize;

    for _ in 0..num_tris {
        if tri_emitted[best_tri] {
            // Deterministic fallback scan when cache neighborhood has no unemitted triangles.
            let mut found = None;
            while scan_seed < num_tris {
                if !tri_emitted[scan_seed] {
                    found = Some(scan_seed);
                    break;
                }
                scan_seed += 1;
            }
            let Some(seed_ti) = found else {
                break;
            };
            best_tri = seed_ti;
        }

        tri_emitted[best_tri] = true;
        let v0 = range_indices[best_tri * 3] as usize;
        let v1 = range_indices[best_tri * 3 + 1] as usize;
        let v2 = range_indices[best_tri * 3 + 2] as usize;
        out_indices.push(v0 as u32);
        out_indices.push(v1 as u32);
        out_indices.push(v2 as u32);

        for v in [v0, v1, v2] {
            active_tris[v] = active_tris[v].saturating_sub(1);
        }

        // Move [v0, v1, v2] to the front of the LRU cache, preserving distinct order.
        lru_cache.retain(|&cv| cv != v0 && cv != v1 && cv != v2);
        let mut next_cache = Vec::with_capacity(POST_TRANSFORM_CACHE_SIZE + 3);
        for v in [v0, v1, v2] {
            if !next_cache.contains(&v) {
                next_cache.push(v);
            }
        }
        next_cache.extend_from_slice(&lru_cache);

        // Update cache positions & vertex scores for all vertices in `next_cache` (including up to
        // 3 newly evicted vertices beyond `POST_TRANSFORM_CACHE_SIZE`).
        for (pos, &v) in next_cache.iter().enumerate() {
            let eff_pos = (pos < POST_TRANSFORM_CACHE_SIZE).then_some(pos);
            v_cache_pos[v] = eff_pos;
            let old_s = v_score[v];
            let new_s = forsyth_vertex_score(eff_pos, active_tris[v]);
            v_score[v] = new_s;
            let delta = new_s - old_s;
            if delta != 0.0 {
                for &ti_u32 in &adj_tris[offsets[v]..offsets[v + 1]] {
                    let ti = ti_u32 as usize;
                    if !tri_emitted[ti] {
                        tri_score[ti] += delta;
                    }
                }
            }
        }

        // Truncate cache back to `POST_TRANSFORM_CACHE_SIZE` and select highest-scoring active
        // triangle touching any cached vertex (deterministic lowest-triangle-index tie-breaker).
        next_cache.truncate(POST_TRANSFORM_CACHE_SIZE);
        lru_cache = next_cache;

        let mut next_best_tri: Option<usize> = None;
        let mut next_best_score = f32::NEG_INFINITY;
        for &v in &lru_cache {
            if active_tris[v] == 0 {
                continue;
            }
            for &ti_u32 in &adj_tris[offsets[v]..offsets[v + 1]] {
                let ti = ti_u32 as usize;
                if tri_emitted[ti] {
                    continue;
                }
                let s = tri_score[ti];
                let better = match next_best_tri {
                    None => true,
                    Some(cur_ti) => {
                        s > next_best_score
                            || (s.to_bits() == next_best_score.to_bits() && ti < cur_ti)
                    }
                };
                if better {
                    next_best_score = s;
                    next_best_tri = Some(ti);
                }
            }
        }

        if let Some(chosen) = next_best_tri {
            best_tri = chosen;
        }
    }
}

// =============================================================================
// Attribute-Aware Seam/Boundary/Skin-Preserving QEM Simplification (LOD0..=LOD3)
// =============================================================================

/// Generates a vertex-cache-optimized LOD chain (`LOD0..=LOD3`) from `lod0`.
///
/// # Rev 1 Guarantees
/// - Always optimizes `LOD0` with Forsyth post-transform cache reordering (`CACHE_SIZE = 32`) and
///   linear vertex-fetch remapping.
/// - When `fast_preview == true` (or `lod0.triangle_count() < 12`), emits **only `LOD0`** for
///   fast `< 100 ms` preview cooking.
/// - When `fast_preview == false`, simplifies progressively toward `50%`, `25%`, and `12.5%`
///   triangle budgets while:
///   1. **Strictly locking open boundary edges** (`incident_triangles == 1`) and non-manifold
///      junctions so open doorways, windows, and modular room borders never distort or collapse.
///   2. **Preserving UV, normal, sharp-crease, and material seams** via Garland-Heckbert seam
///      constraint quadrics and split-wedge isolation (never bleeding UVs across texture seams or
///      collapsing sharp corners).
///   3. **Preserving normalized top-4 bone weights** (`(sum - 1.0).abs() <= 1e-5`) across every
///      vertex of `LOD0..=LOD3` on skinned meshes.
pub fn build_lod_chain(
    lod0: &CookedMeshLod,
    fast_preview: bool,
) -> AssetResult<Vec<CookedMeshLod>> {
    let mut base_lod0 = lod0.clone();
    base_lod0.level = 0;
    let opt_lod0 = optimize_lod_vertex_cache(&base_lod0)?;

    let base_tris = opt_lod0.triangle_count();
    if fast_preview || base_tris < MIN_SIMPLIFY_TRIANGLES {
        return Ok(vec![opt_lod0]);
    }

    let mut lods = Vec::with_capacity(4);
    lods.push(opt_lod0);

    for (level_idx, &ratio) in LOD_TARGET_RATIOS.iter().enumerate().skip(1) {
        let prev = lods.last().expect("LOD0 present");
        let prev_tris = prev.triangle_count();
        if prev_tris <= 4 {
            break;
        }
        let raw_target = ((base_tris as f32) * ratio).round() as u32;
        let target_tris = raw_target.max(4).min(prev_tris.saturating_sub(1));
        if target_tris == 0 || target_tris >= prev_tris {
            break;
        }

        let simplified = simplify_lod_qem(prev, level_idx as u8, target_tris)?;
        let simp_tris = simplified.triangle_count();
        if simp_tris == 0 || simp_tris >= prev_tris {
            break;
        }
        lods.push(simplified);
    }

    Ok(lods)
}

/// Symmetric 4x4 Garland-Heckbert error quadric `Q` stored as 10 `f64` upper-triangular scalars.
#[derive(Copy, Clone, Debug, Default)]
struct Quadric {
    q: [f64; 10],
}

impl Quadric {
    fn from_plane(n: DVec3, d: f64, weight: f64) -> Self {
        let (a, b, c) = (n.x, n.y, n.z);
        Self {
            q: [
                weight * a * a,
                weight * a * b,
                weight * a * c,
                weight * a * d,
                weight * b * b,
                weight * b * c,
                weight * b * d,
                weight * c * c,
                weight * c * d,
                weight * d * d,
            ],
        }
    }

    fn add_assign(&mut self, other: &Self) {
        for i in 0..10 {
            self.q[i] += other.q[i];
        }
    }

    fn add(self, other: Self) -> Self {
        let mut out = self;
        out.add_assign(&other);
        out
    }

    fn evaluate(&self, p: DVec3) -> f64 {
        let (x, y, z) = (p.x, p.y, p.z);
        let q = &self.q;
        let val = q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9];
        if val.is_finite() {
            val.max(0.0)
        } else {
            f64::INFINITY
        }
    }
}

#[derive(Clone, Debug)]
struct SimpTri {
    /// Split-vertex indices `[v0, v1, v2]`.
    v: [usize; 3],
    /// Submesh index in `0..submesh_materials.len()`.
    submesh: usize,
    /// Unit face normal in `f64`.
    normal: DVec3,
    /// Whether this triangle is still active.
    alive: bool,
}

#[derive(Clone, Debug)]
struct CollapseCandidate {
    cost: f64,
    keep_pos: usize,
    drop_pos: usize,
    t: f32,
    new_pos: DVec3,
    ver_keep: u32,
    ver_drop: u32,
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for CollapseCandidate {}

impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap pops the GREATEST item first, so reverse cost comparison (lowest cost wins),
        // tie-breaking deterministically by lowest `(min_pos, max_pos, keep_pos)`.
        let self_edge = (
            self.keep_pos.min(self.drop_pos),
            self.keep_pos.max(self.drop_pos),
        );
        let other_edge = (
            other.keep_pos.min(other.drop_pos),
            other.keep_pos.max(other.drop_pos),
        );
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other_edge.cmp(&self_edge))
            .then_with(|| other.keep_pos.cmp(&self.keep_pos))
    }
}

#[derive(Clone, Debug)]
struct WeldedEdgeInfo {
    tri_count: u32,
    dir_balance: i32,
    first_submesh: usize,
    submesh_mismatch: bool,
    split_attr_seam: bool,
    first_normal: DVec3,
    sharp_crease: bool,
    /// Representative split vertices `(v_at_min, v_at_max)` from the first incident triangle.
    rep_split_min: usize,
    rep_split_max: usize,
}

fn compute_lod_weld_params(vertices: &[CookedVertex]) -> ([f32; 3], f64, f64) {
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    for v in vertices {
        for axis in 0..3 {
            min_v[axis] = min_v[axis].min(v.pos[axis]);
            max_v[axis] = max_v[axis].max(v.pos[axis]);
        }
    }
    if !min_v[0].is_finite() {
        return ([0.0; 3], MIN_POS_WELD_EPS, ABS_MIN_TRI_AREA_SQ);
    }
    let dx = (f64::from(max_v[0]) - f64::from(min_v[0])).max(0.0);
    let dy = (f64::from(max_v[1]) - f64::from(min_v[1])).max(0.0);
    let dz = (f64::from(max_v[2]) - f64::from(min_v[2])).max(0.0);
    let ext = dx.max(dy).max(dz);
    let weld_eps = (ext * RELATIVE_POS_WELD_EPS).max(MIN_POS_WELD_EPS);
    let min_tri_area_sq =
        ((ext * ext) * (ext * ext) * RELATIVE_MIN_TRI_AREA_SQ).max(ABS_MIN_TRI_AREA_SQ);
    (min_v, weld_eps, min_tri_area_sq)
}

fn quantize_pos_key_rel(pos: [f32; 3], min_v: [f32; 3], weld_eps: f64) -> [i64; 3] {
    [
        ((f64::from(pos[0]) - f64::from(min_v[0])) / weld_eps).round() as i64,
        ((f64::from(pos[1]) - f64::from(min_v[1])) / weld_eps).round() as i64,
        ((f64::from(pos[2]) - f64::from(min_v[2])) / weld_eps).round() as i64,
    ]
}

fn vertices_disagree_at_seam(a: &CookedVertex, b: &CookedVertex) -> bool {
    let du = a.uv0[0] - b.uv0[0];
    let dv = a.uv0[1] - b.uv0[1];
    if du * du + dv * dv > SEAM_UV_EPS_SQ {
        return true;
    }
    let na = Vec3::from_array(a.normal);
    let nb = Vec3::from_array(b.normal);
    na.dot(nb) < SEAM_NORMAL_COS_MIN
}

fn simplify_lod_qem(
    source_lod: &CookedMeshLod,
    target_level: u8,
    target_triangles: u32,
) -> AssetResult<CookedMeshLod> {
    let mut vertices = source_lod.vertices.clone();
    let submesh_materials: Vec<String> = if source_lod.submeshes.is_empty() {
        vec!["material_0".to_owned()]
    } else {
        source_lod
            .submeshes
            .iter()
            .map(|s| s.material.clone())
            .collect()
    };

    let (min_v, weld_eps, min_tri_area_sq) = compute_lod_weld_params(&vertices);

    // 1. Weld coincidental 3D positions so open-boundary and split-vertex seam topology is exact.
    let mut pos_map: BTreeMap<[i64; 3], usize> = BTreeMap::new();
    let mut pos_coords: Vec<DVec3> = Vec::new();
    let mut vert_to_pos: Vec<usize> = Vec::with_capacity(vertices.len());
    let mut pos_wedges: Vec<BTreeSet<usize>> = Vec::new();

    for (vi, v) in vertices.iter().enumerate() {
        let key = quantize_pos_key_rel(v.pos, min_v, weld_eps);
        let pid = match pos_map.get(&key) {
            Some(&existing) => existing,
            None => {
                let id = pos_coords.len();
                pos_map.insert(key, id);
                pos_coords.push(DVec3::new(
                    f64::from(v.pos[0]),
                    f64::from(v.pos[1]),
                    f64::from(v.pos[2]),
                ));
                pos_wedges.push(BTreeSet::new());
                id
            }
        };
        vert_to_pos.push(pid);
        pos_wedges[pid].insert(vi);
    }
    let num_pos = pos_coords.len();

    // 2. Build triangle list tagged with submesh indices.
    let mut tris: Vec<SimpTri> = Vec::with_capacity(source_lod.indices.len() / 3);
    let mut pos_tris: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_pos];

    let ranges: Vec<(usize, usize, usize)> = if source_lod.submeshes.is_empty() {
        vec![(0, source_lod.indices.len(), 0)]
    } else {
        source_lod
            .submeshes
            .iter()
            .enumerate()
            .map(|(si, s)| {
                let st = s.first_index as usize;
                (st, st + (s.index_count as usize), si)
            })
            .collect()
    };

    for (start, end, sub_idx) in ranges {
        for chunk in source_lod.indices[start..end].chunks_exact(3) {
            let v0 = chunk[0] as usize;
            let v1 = chunk[1] as usize;
            let v2 = chunk[2] as usize;
            let p0 = vert_to_pos[v0];
            let p1 = vert_to_pos[v1];
            let p2 = vert_to_pos[v2];
            if p0 == p1 || p1 == p2 || p0 == p2 {
                continue;
            }
            let c0 = pos_coords[p0];
            let c1 = pos_coords[p1];
            let c2 = pos_coords[p2];
            let cross = (c1 - c0).cross(c2 - c0);
            let area_sq = cross.length_squared();
            if area_sq <= min_tri_area_sq {
                continue;
            }
            let normal = cross / area_sq.sqrt();
            let ti = tris.len();
            tris.push(SimpTri {
                v: [v0, v1, v2],
                submesh: sub_idx,
                normal,
                alive: true,
            });
            pos_tris[p0].insert(ti);
            pos_tris[p1].insert(ti);
            pos_tris[p2].insert(ti);
        }
    }

    let mut alive_tris = tris.len() as u32;
    if alive_tris <= target_triangles {
        return optimize_lod_vertex_cache(&CookedMeshLod {
            level: target_level,
            vertices,
            indices: source_lod.indices.clone(),
            submeshes: source_lod.submeshes.clone(),
        });
    }

    // 3. Classify open boundaries, non-manifold edges, split UV/normal seams, and sharp creases,
    //    while accumulating initial Garland-Heckbert plane quadrics.
    let mut quadrics = vec![Quadric::default(); num_pos];
    let mut edge_table: BTreeMap<(usize, usize), WeldedEdgeInfo> = BTreeMap::new();

    for tri in &tris {
        let p = [
            vert_to_pos[tri.v[0]],
            vert_to_pos[tri.v[1]],
            vert_to_pos[tri.v[2]],
        ];
        let c0 = pos_coords[p[0]];
        let c1 = pos_coords[p[1]];
        let c2 = pos_coords[p[2]];
        let area_weight = ((c1 - c0).cross(c2 - c0).length() * 0.5).max(1e-12);
        let d = -tri.normal.dot(c0);
        let q = Quadric::from_plane(tri.normal, d, area_weight);
        quadrics[p[0]].add_assign(&q);
        quadrics[p[1]].add_assign(&q);
        quadrics[p[2]].add_assign(&q);

        for k in 0..3 {
            let va = tri.v[k];
            let vb = tri.v[(k + 1) % 3];
            let pa = p[k];
            let pb = p[(k + 1) % 3];
            let (p_min, p_max, dir_sign, v_min, v_max) = if pa < pb {
                (pa, pb, 1_i32, va, vb)
            } else {
                (pb, pa, -1_i32, vb, va)
            };

            edge_table
                .entry((p_min, p_max))
                .and_modify(|info| {
                    info.tri_count += 1;
                    info.dir_balance += dir_sign;
                    if info.first_submesh != tri.submesh {
                        info.submesh_mismatch = true;
                    }
                    if v_min != info.rep_split_min
                        && vertices_disagree_at_seam(
                            &vertices[v_min],
                            &vertices[info.rep_split_min],
                        )
                    {
                        info.split_attr_seam = true;
                    }
                    if v_max != info.rep_split_max
                        && vertices_disagree_at_seam(
                            &vertices[v_max],
                            &vertices[info.rep_split_max],
                        )
                    {
                        info.split_attr_seam = true;
                    }
                    if info.first_normal.dot(tri.normal) < SHARP_CREASE_COS_MAX {
                        info.sharp_crease = true;
                    }
                })
                .or_insert(WeldedEdgeInfo {
                    tri_count: 1,
                    dir_balance: dir_sign,
                    first_submesh: tri.submesh,
                    submesh_mismatch: false,
                    split_attr_seam: false,
                    first_normal: tri.normal,
                    sharp_crease: false,
                    rep_split_min: v_min,
                    rep_split_max: v_max,
                });
        }
    }

    let mut is_boundary_pos = vec![false; num_pos];
    let mut seam_neighbors: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_pos];

    for (&(pa, pb), info) in &edge_table {
        let is_open_or_non_manifold = info.tri_count != 2 || info.dir_balance != 0;
        if is_open_or_non_manifold {
            is_boundary_pos[pa] = true;
            is_boundary_pos[pb] = true;
        }
        let is_seam = is_open_or_non_manifold
            || info.submesh_mismatch
            || info.split_attr_seam
            || info.sharp_crease;
        if is_seam {
            if !is_open_or_non_manifold {
                seam_neighbors[pa].insert(pb);
                seam_neighbors[pb].insert(pa);
            }
            // Add perpendicular constraint plane quadric keeping collapses aligned with the seam.
            let edge_vec = pos_coords[pb] - pos_coords[pa];
            let edge_len = edge_vec.length();
            if edge_len > 1e-12 {
                let perp = edge_vec.cross(info.first_normal);
                let perp_len = perp.length();
                if perp_len > 1e-12 {
                    let n_perp = perp / perp_len;
                    let d_perp = -n_perp.dot(pos_coords[pa]);
                    let penalty_q =
                        Quadric::from_plane(n_perp, d_perp, SEAM_QUADRIC_PENALTY * edge_len);
                    quadrics[pa].add_assign(&penalty_q);
                    quadrics[pb].add_assign(&penalty_q);
                }
            }
        }
    }

    let mut is_seam_pos = vec![false; num_pos];
    let mut is_corner_locked = vec![false; num_pos];
    for p in 0..num_pos {
        if pos_wedges[p].len() > 1 || !seam_neighbors[p].is_empty() {
            is_seam_pos[p] = true;
        }
        let deg = seam_neighbors[p].len();
        if deg >= 3 || deg == 1 {
            is_corner_locked[p] = true;
        } else if deg == 2 {
            let mut it = seam_neighbors[p].iter().copied();
            let n0 = it.next().unwrap();
            let n1 = it.next().unwrap();
            let d0 = (pos_coords[p] - pos_coords[n0]).try_normalize();
            let d1 = (pos_coords[n1] - pos_coords[p]).try_normalize();
            match (d0, d1) {
                (Some(u0), Some(u1)) if u0.dot(u1) >= STRAIGHT_SEAM_COS_MIN => {}
                _ => {
                    is_corner_locked[p] = true;
                }
            }
        }
    }

    // 4. Populate priority queue with valid initial edge collapses.
    let mut pos_alive = vec![true; num_pos];
    let mut pos_version = vec![0_u32; num_pos];
    let mut heap: BinaryHeap<CollapseCandidate> = BinaryHeap::new();

    for &(pa, pb) in edge_table.keys() {
        if let Some(cand) = evaluate_edge_collapse(
            pa,
            pb,
            &pos_coords,
            &quadrics,
            &is_boundary_pos,
            &is_seam_pos,
            &is_corner_locked,
            &seam_neighbors,
            &pos_version,
        ) {
            heap.push(cand);
        }
    }

    // 5. Iteratively collapse lowest-error valid edges until reaching `target_triangles`.
    while alive_tris > target_triangles {
        let Some(cand) = heap.pop() else {
            break;
        };
        let keep = cand.keep_pos;
        let drop = cand.drop_pos;
        if !pos_alive[keep]
            || !pos_alive[drop]
            || pos_version[keep] != cand.ver_keep
            || pos_version[drop] != cand.ver_drop
        {
            continue;
        }

        // Verify topological link condition and non-flipping triangle geometry on current mesh!
        if !can_execute_collapse(
            keep,
            drop,
            cand.new_pos,
            min_tri_area_sq,
            &tris,
            &pos_tris,
            &vert_to_pos,
            &pos_coords,
        ) {
            continue;
        }

        // Find triangles currently sharing both `keep` and `drop` so split-vertex wedges at `drop`
        // can map cleanly onto the matching wedge at `keep` without crossing UV/material seams.
        let shared_tris: Vec<usize> = pos_tris[keep]
            .intersection(&pos_tris[drop])
            .copied()
            .filter(|&ti| tris[ti].alive)
            .collect();
        if shared_tris.is_empty() {
            continue;
        }

        // Build mapping `drop_split_vi -> keep_split_vi` per wedge.
        let mut wedge_remap: BTreeMap<usize, usize> = BTreeMap::new();
        for &ti in &shared_tris {
            let tri = &tris[ti];
            let mut v_keep = None;
            let mut v_drop = None;
            for &vi in &tri.v {
                if vert_to_pos[vi] == keep {
                    v_keep = Some(vi);
                } else if vert_to_pos[vi] == drop {
                    v_drop = Some(vi);
                }
            }
            if let (Some(vk), Some(vd)) = (v_keep, v_drop) {
                wedge_remap.entry(vd).or_insert(vk);
            }
        }

        // Fallback mapping for any split vertex at `drop` not directly in `shared_tris`
        // (matches closest UV/normal wedge at `keep`).
        let keep_wedge_list: Vec<usize> = pos_wedges[keep].iter().copied().collect();
        if keep_wedge_list.is_empty() {
            continue;
        }
        for &vd in &pos_wedges[drop] {
            if wedge_remap.contains_key(&vd) {
                continue;
            }
            let best_vk = keep_wedge_list
                .iter()
                .copied()
                .min_by(|&a, &b| {
                    let err_a = attr_distance_sq(&vertices[vd], &vertices[a]);
                    let err_b = attr_distance_sq(&vertices[vd], &vertices[b]);
                    err_a.total_cmp(&err_b).then_with(|| a.cmp(&b))
                })
                .unwrap_or(keep_wedge_list[0]);
            wedge_remap.insert(vd, best_vk);
        }

        // Interpolate attributes (`pos`, `normal`, `tangent`, `uv0`, and normalized `joints`/`weights`)
        // when `cand.t > 0.0` (interior smooth collapse). When snapping onto a boundary/seam vertex
        // (`cand.t == 0.0`), `keep` preserves its exact locked attributes and coordinates!
        pos_coords[keep] = cand.new_pos;
        let new_pos_f32 = [
            canonicalize_zero_f32(cand.new_pos.x as f32),
            canonicalize_zero_f32(cand.new_pos.y as f32),
            canonicalize_zero_f32(cand.new_pos.z as f32),
        ];

        if cand.t > 0.0 {
            for (&vd, &vk) in &wedge_remap {
                let va = vertices[vk].clone();
                let vb = vertices[vd].clone();
                let updated = interpolate_cooked_vertex(&va, &vb, cand.t, new_pos_f32);
                vertices[vk] = updated;
            }
        }
        for &vk in &pos_wedges[keep] {
            vertices[vk].pos = new_pos_f32;
        }

        // Retire `shared_tris` and rewrite `drop -> keep` in surviving triangles around `drop`.
        let drop_inc: Vec<usize> = pos_tris[drop].iter().copied().collect();
        for ti in drop_inc {
            if !tris[ti].alive {
                continue;
            }
            let tri_has_keep = tris[ti].v.iter().any(|&vi| vert_to_pos[vi] == keep);
            if tri_has_keep {
                tris[ti].alive = false;
                alive_tris = alive_tris.saturating_sub(1);
                for &vi in &tris[ti].v {
                    let pid = vert_to_pos[vi];
                    if pid != drop {
                        pos_tris[pid].remove(&ti);
                    }
                }
            } else {
                for slot in &mut tris[ti].v {
                    if vert_to_pos[*slot] == drop {
                        *slot = wedge_remap[slot];
                    }
                }
                let p0 = vert_to_pos[tris[ti].v[0]];
                let p1 = vert_to_pos[tris[ti].v[1]];
                let p2 = vert_to_pos[tris[ti].v[2]];
                let cross =
                    (pos_coords[p1] - pos_coords[p0]).cross(pos_coords[p2] - pos_coords[p0]);
                if let Some(unit_n) = cross.try_normalize() {
                    tris[ti].normal = unit_n;
                }
                pos_tris[keep].insert(ti);
            }
        }

        pos_tris[drop].clear();
        pos_alive[drop] = false;
        let q_drop = quadrics[drop];
        quadrics[keep].add_assign(&q_drop);

        if is_boundary_pos[drop] {
            is_boundary_pos[keep] = true;
        }
        if is_seam_pos[drop] {
            is_seam_pos[keep] = true;
        }
        if is_corner_locked[drop] {
            is_corner_locked[keep] = true;
        }
        let drop_seam_nbs: Vec<usize> = seam_neighbors[drop].iter().copied().collect();
        seam_neighbors[drop].clear();
        for snb in drop_seam_nbs {
            seam_neighbors[snb].remove(&drop);
            if snb != keep {
                seam_neighbors[snb].insert(keep);
                seam_neighbors[keep].insert(snb);
            }
        }

        pos_version[keep] = pos_version[keep].wrapping_add(1);

        // Push updated candidate collapses for all current neighbors of `keep`.
        let mut neighbors = BTreeSet::new();
        for &ti in &pos_tris[keep] {
            if !tris[ti].alive {
                continue;
            }
            for &vi in &tris[ti].v {
                let pid = vert_to_pos[vi];
                if pid != keep && pos_alive[pid] {
                    neighbors.insert(pid);
                }
            }
        }
        for nb in neighbors {
            let (pa, pb) = if keep < nb { (keep, nb) } else { (nb, keep) };
            if let Some(next_cand) = evaluate_edge_collapse(
                pa,
                pb,
                &pos_coords,
                &quadrics,
                &is_boundary_pos,
                &is_seam_pos,
                &is_corner_locked,
                &seam_neighbors,
                &pos_version,
            ) {
                heap.push(next_cand);
            }
        }
    }

    // 6. Reassemble surviving triangles partitioned by submesh, enforce normalized weights, and run
    //    Forsyth post-transform vertex-cache + vertex-fetch optimization!
    let mut sub_buckets: Vec<Vec<u32>> = vec![Vec::new(); submesh_materials.len()];
    for tri in &tris {
        if !tri.alive {
            continue;
        }
        let bucket = &mut sub_buckets[tri.submesh];
        bucket.push(tri.v[0] as u32);
        bucket.push(tri.v[1] as u32);
        bucket.push(tri.v[2] as u32);
    }

    let mut flat_indices = Vec::new();
    let mut out_submeshes = Vec::new();
    for (si, bucket) in sub_buckets.into_iter().enumerate() {
        if bucket.is_empty() {
            continue;
        }
        let first_index = flat_indices.len() as u32;
        let index_count = bucket.len() as u32;
        flat_indices.extend_from_slice(&bucket);
        if !source_lod.submeshes.is_empty() {
            out_submeshes.push(CookedSubmesh {
                material: submesh_materials[si].clone(),
                first_index,
                index_count,
            });
        }
    }

    let raw_lod = CookedMeshLod {
        level: target_level,
        vertices,
        indices: flat_indices,
        submeshes: out_submeshes,
    };
    optimize_lod_vertex_cache(&raw_lod)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_edge_collapse(
    pa: usize,
    pb: usize,
    pos_coords: &[DVec3],
    quadrics: &[Quadric],
    is_boundary_pos: &[bool],
    is_seam_pos: &[bool],
    is_corner_locked: &[bool],
    seam_neighbors: &[BTreeSet<usize>],
    pos_version: &[u32],
) -> Option<CollapseCandidate> {
    let ba = is_boundary_pos[pa];
    let bb = is_boundary_pos[pb];

    // Rev 1 Invariant 1: NEVER collapse between two open boundary vertices!
    if ba && bb {
        return None;
    }

    let sa = is_seam_pos[pa];
    let sb = is_seam_pos[pb];
    let q_sum = quadrics[pa].add(quadrics[pb]);
    let ca = pos_coords[pa];
    let cb = pos_coords[pb];
    let edge_len_sq = (cb - ca).length_squared();

    // Determine allowed `(keep, drop, t, new_pos)` preserving boundaries & hard seams.
    let (keep_pos, drop_pos, t, new_pos, seam_bias) = if ba {
        // `pa` is on an open boundary, `pb` is interior -> snap `pb -> pa` (`t = 0.0`).
        if sb && !seam_neighbors[pa].contains(&pb) {
            return None;
        }
        (pa, pb, 0.0_f32, ca, 10.0_f64)
    } else if bb {
        // `pb` is on an open boundary, `pa` is interior -> snap `pa -> pb` (`t = 0.0`).
        if sa && !seam_neighbors[pb].contains(&pa) {
            return None;
        }
        (pb, pa, 0.0_f32, cb, 10.0_f64)
    } else if sa && sb {
        // Rev 1 Invariant 2: Two seam vertices can ONLY collapse along a shared straight seam edge,
        // never across distinct seams or locked sharp corners!
        if !seam_neighbors[pa].contains(&pb) {
            return None;
        }
        let lock_a = is_corner_locked[pa];
        let lock_b = is_corner_locked[pb];
        if lock_a && lock_b {
            return None;
        } else if lock_a {
            (pa, pb, 0.0_f32, ca, 50.0_f64)
        } else if lock_b {
            (pb, pa, 0.0_f32, cb, 50.0_f64)
        } else {
            let cost_a = q_sum.evaluate(ca);
            let cost_b = q_sum.evaluate(cb);
            if cost_a <= cost_b {
                (pa, pb, 0.0_f32, ca, 50.0_f64)
            } else {
                (pb, pa, 0.0_f32, cb, 50.0_f64)
            }
        }
    } else if sa {
        // `pa` is on a seam, `pb` is smooth interior -> snap `pb -> pa` keeping `pa` crisp!
        (pa, pb, 0.0_f32, ca, 5.0_f64)
    } else if sb {
        // `pb` is on a seam, `pa` is smooth interior -> snap `pa -> pb` keeping `pb` crisp!
        (pb, pa, 0.0_f32, cb, 5.0_f64)
    } else {
        // Both `pa` and `pb` are smooth interior vertices: search best placement along `[ca, cb]`.
        let mut best_t = 0.5_f64;
        let mut best_p = (ca + cb) * 0.5;
        let mut best_e = q_sum.evaluate(best_p);

        for sample_t in [0.0_f64, 0.25, 0.75, 1.0] {
            let p = ca.lerp(cb, sample_t);
            let e = q_sum.evaluate(p);
            if e < best_e {
                best_e = e;
                best_t = sample_t;
                best_p = p;
            }
        }
        (pa, pb, best_t as f32, best_p, 0.0_f64)
    };

    // Slight edge-length regularization favors collapsing short, low-error edges uniformly.
    let cost = q_sum.evaluate(new_pos) + 1e-6 * edge_len_sq + 1e-5 * seam_bias;
    if !cost.is_finite() {
        return None;
    }

    Some(CollapseCandidate {
        cost,
        keep_pos,
        drop_pos,
        t,
        new_pos,
        ver_keep: pos_version[keep_pos],
        ver_drop: pos_version[drop_pos],
    })
}

#[allow(clippy::too_many_arguments)]
fn can_execute_collapse(
    keep: usize,
    drop: usize,
    new_pos: DVec3,
    min_tri_area_sq: f64,
    tris: &[SimpTri],
    pos_tris: &[BTreeSet<usize>],
    vert_to_pos: &[usize],
    pos_coords: &[DVec3],
) -> bool {
    // 1. Collect 1-ring welded neighbors of `keep` and `drop` + count triangles sharing `(keep, drop)`.
    let mut nbs_keep = BTreeSet::new();
    let mut shared_third_vertices = BTreeSet::new();

    for &ti in &pos_tris[keep] {
        let tri = &tris[ti];
        if !tri.alive {
            continue;
        }
        let p0 = vert_to_pos[tri.v[0]];
        let p1 = vert_to_pos[tri.v[1]];
        let p2 = vert_to_pos[tri.v[2]];
        let has_drop = p0 == drop || p1 == drop || p2 == drop;
        for pid in [p0, p1, p2] {
            if pid != keep && pid != drop {
                nbs_keep.insert(pid);
                if has_drop {
                    shared_third_vertices.insert(pid);
                }
            }
        }
    }

    if shared_third_vertices.is_empty() {
        return false;
    }

    let mut nbs_drop = BTreeSet::new();
    for &ti in &pos_tris[drop] {
        let tri = &tris[ti];
        if !tri.alive {
            continue;
        }
        for &vi in &tri.v {
            let pid = vert_to_pos[vi];
            if pid != keep && pid != drop {
                nbs_drop.insert(pid);
            }
        }
    }

    // Topological link condition: every common neighbor of `keep` and `drop` must be the apex of an
    // existing triangle on `(keep, drop)` — prevents pinching tunnels or creating duplicate faces!
    let common_count = nbs_keep.intersection(&nbs_drop).count();
    if common_count != shared_third_vertices.len() {
        return false;
    }

    // 2. Check all surviving triangles around `keep` and `drop` for area degeneracy and normal flips.
    for &endpoint in &[keep, drop] {
        for &ti in &pos_tris[endpoint] {
            let tri = &tris[ti];
            if !tri.alive {
                continue;
            }
            let p0 = vert_to_pos[tri.v[0]];
            let p1 = vert_to_pos[tri.v[1]];
            let p2 = vert_to_pos[tri.v[2]];
            if (p0 == keep || p1 == keep || p2 == keep) && (p0 == drop || p1 == drop || p2 == drop)
            {
                // This triangle is on `(keep, drop)` and will be removed cleanly.
                continue;
            }
            if endpoint == drop && (p0 == keep || p1 == keep || p2 == keep) {
                continue;
            }
            let c0 = if p0 == keep || p0 == drop {
                new_pos
            } else {
                pos_coords[p0]
            };
            let c1 = if p1 == keep || p1 == drop {
                new_pos
            } else {
                pos_coords[p1]
            };
            let c2 = if p2 == keep || p2 == drop {
                new_pos
            } else {
                pos_coords[p2]
            };

            let cross = (c1 - c0).cross(c2 - c0);
            let area_sq = cross.length_squared();
            if area_sq <= min_tri_area_sq {
                return false;
            }
            let new_n = cross / area_sq.sqrt();
            if new_n.dot(tri.normal) < MIN_COLLAPSE_NORMAL_DOT {
                return false;
            }
        }
    }

    true
}

fn attr_distance_sq(a: &CookedVertex, b: &CookedVertex) -> f32 {
    let du = a.uv0[0] - b.uv0[0];
    let dv = a.uv0[1] - b.uv0[1];
    let dn = Vec3::from_array(a.normal) - Vec3::from_array(b.normal);
    (du * du + dv * dv) * 4.0 + dn.length_squared()
}

fn interpolate_cooked_vertex(
    va: &CookedVertex,
    vb: &CookedVertex,
    t: f32,
    new_pos: [f32; 3],
) -> CookedVertex {
    let t = t.clamp(0.0, 1.0);
    let na = Vec3::from_array(va.normal);
    let nb = Vec3::from_array(vb.normal);
    let unit_n = na
        .lerp(nb, t)
        .try_normalize()
        .or_else(|| na.try_normalize())
        .unwrap_or(Vec3::Y);
    let normal = [
        canonicalize_zero_f32(unit_n.x),
        canonicalize_zero_f32(unit_n.y),
        canonicalize_zero_f32(unit_n.z),
    ];

    let ta = Vec3::new(va.tangent[0], va.tangent[1], va.tangent[2]);
    let tb = Vec3::new(vb.tangent[0], vb.tangent[1], vb.tangent[2]);
    let sign_w = if t <= 0.5 {
        va.tangent[3]
    } else {
        vb.tangent[3]
    };
    let tangent = orthonormalize_tangent_against_normal(ta.lerp(tb, t), unit_n, sign_w);

    let uv = Vec2::from_array(va.uv0).lerp(Vec2::from_array(vb.uv0), t);
    let uv0 = [canonicalize_zero_f32(uv.x), canonicalize_zero_f32(uv.y)];

    let (joints, weights) = match (va.joints, va.weights, vb.joints, vb.weights) {
        (Some(ja), Some(wa), Some(jb), Some(wb)) => {
            let (j, w) = blend_skin_weights(ja, wa, jb, wb, t);
            (Some(j), Some(w))
        }
        (Some(ja), Some(wa), None, None) => {
            let (j, w) =
                normalize_skin_weights(ja, wa).unwrap_or(([ja[0], 0, 0, 0], [1.0, 0.0, 0.0, 0.0]));
            (Some(j), Some(w))
        }
        (None, None, Some(jb), Some(wb)) => {
            let (j, w) =
                normalize_skin_weights(jb, wb).unwrap_or(([jb[0], 0, 0, 0], [1.0, 0.0, 0.0, 0.0]));
            (Some(j), Some(w))
        }
        _ => (None, None),
    };

    CookedVertex {
        pos: new_pos,
        normal,
        tangent,
        uv0,
        joints,
        weights,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Extracts the sorted set of open boundary 3D edges (`incident_triangles == 1`) of a LOD.
    fn extract_open_boundary_edges(lod: &CookedMeshLod) -> BTreeSet<([i64; 3], [i64; 3])> {
        let (min_v, weld_eps, _) = compute_lod_weld_params(&lod.vertices);
        let mut counts: BTreeMap<([i64; 3], [i64; 3]), u32> = BTreeMap::new();
        for tri in lod.indices.chunks_exact(3) {
            let p = [
                quantize_pos_key_rel(lod.vertices[tri[0] as usize].pos, min_v, weld_eps),
                quantize_pos_key_rel(lod.vertices[tri[1] as usize].pos, min_v, weld_eps),
                quantize_pos_key_rel(lod.vertices[tri[2] as usize].pos, min_v, weld_eps),
            ];
            for k in 0..3 {
                let a = p[k];
                let b = p[(k + 1) % 3];
                if a == b {
                    continue;
                }
                let edge = if a < b { (a, b) } else { (b, a) };
                *counts.entry(edge).or_insert(0) += 1;
            }
        }
        counts
            .into_iter()
            .filter_map(|(edge, c)| (c == 1).then_some(edge))
            .collect()
    }

    /// Builds a subdivided open doorway wall mesh (`8 x 6` grid minus `2 x 4` open doorway cutout,
    /// `80` triangles) with optional skinning weights.
    fn build_subdivided_doorway_lod0(skinned: bool) -> CookedMeshLod {
        const NX: usize = 8;
        const NY: usize = 6;
        let mut vertices = Vec::new();
        let mut grid_idx = vec![vec![0_u32; NX + 1]; NY + 1];

        for (iy, row) in grid_idx.iter_mut().enumerate() {
            for (ix, cell) in row.iter_mut().enumerate() {
                let u = (ix as f32) / (NX as f32);
                let v = (iy as f32) / (NY as f32);
                let x = -2.0 + 4.0 * u;
                let y = 3.0 * v;
                let (joints, weights) = if skinned {
                    let w0 = (1.0 - v).clamp(0.0, 1.0);
                    let w1 = (v * (1.0 - u)).clamp(0.0, 1.0);
                    let w2 = (v * u).clamp(0.0, 1.0);
                    let sum = w0 + w1 + w2;
                    (
                        Some([0, 1, 2, 3]),
                        Some([w0 / sum, w1 / sum, w2 / sum, 0.0]),
                    )
                } else {
                    (None, None)
                };
                *cell = vertices.len() as u32;
                vertices.push(CookedVertex {
                    pos: [x, y, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [u, v],
                    joints,
                    weights,
                });
            }
        }

        let mut indices = Vec::new();
        for iy in 0..NY {
            for ix in 0..NX {
                // Open doorway cutout in columns `3..5`, rows `0..4`.
                if (3..5).contains(&ix) && iy < 4 {
                    continue;
                }
                let i00 = grid_idx[iy][ix];
                let i10 = grid_idx[iy][ix + 1];
                let i01 = grid_idx[iy + 1][ix];
                let i11 = grid_idx[iy + 1][ix + 1];
                indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
            }
        }

        CookedMeshLod {
            level: 0,
            vertices,
            indices: indices.clone(),
            submeshes: vec![CookedSubmesh {
                material: "wall_stone".to_owned(),
                first_index: 0,
                index_count: indices.len() as u32,
            }],
        }
    }

    #[test]
    fn open_doorway_boundary_edges_remain_100_percent_intact_across_lod0_to_lod3() {
        let lod0 = build_subdivided_doorway_lod0(false);
        assert_eq!(lod0.triangle_count(), 80);
        let expected_boundary = extract_open_boundary_edges(&lod0);
        assert!(!expected_boundary.is_empty());

        // `fast_preview: true` emits ONLY LOD0.
        let preview_lods = build_lod_chain(&lod0, true).unwrap();
        assert_eq!(preview_lods.len(), 1);
        assert_eq!(preview_lods[0].level, 0);
        assert_eq!(preview_lods[0].triangle_count(), 80);

        // `fast_preview: false` emits progressively simplified LODs while keeping 100% of open
        // doorway and outer perimeter boundary edges completely intact!
        let final_lods = build_lod_chain(&lod0, false).unwrap();
        assert!(
            final_lods.len() >= 3,
            "expected multi-level LOD chain, got {} levels",
            final_lods.len()
        );
        assert!(final_lods.last().unwrap().triangle_count() < lod0.triangle_count());

        for (i, lod) in final_lods.iter().enumerate() {
            assert_eq!(lod.level, i as u8);
            if i > 0 {
                assert!(lod.triangle_count() < final_lods[i - 1].triangle_count());
            }
            let lod_boundary = extract_open_boundary_edges(lod);
            assert_eq!(
                lod_boundary, expected_boundary,
                "open doorway boundary edges distorted or collapsed at LOD{}",
                lod.level
            );
        }
    }

    #[test]
    fn skinned_lod_simplification_preserves_normalized_bone_weights_and_determinism() {
        // Closed subdivided UV cylinder/capsule-like character torso (no open boundary on sides,
        // interior rings collapse freely across LOD0..=LOD3).
        const RINGS: usize = 12;
        const SEGS: usize = 12;
        let mut vertices = Vec::new();
        for r in 0..=RINGS {
            let v = (r as f32) / (RINGS as f32);
            let y = 1.8 * v;
            for s in 0..SEGS {
                let angle = (s as f32) * core::f32::consts::TAU / (SEGS as f32);
                let (sin_a, cos_a) = angle.sin_cos();
                let radius = 0.35;
                let w0 = (1.0 - v).max(0.0);
                let w1 = (1.0 - (v - 0.5).abs() * 2.0).max(0.0);
                let w2 = v.max(0.0);
                let w3 = 0.15;
                let (j, w) = normalize_skin_weights([0, 1, 2, 3], [w0, w1, w2, w3]).unwrap();
                vertices.push(CookedVertex {
                    pos: [radius * cos_a, y, radius * sin_a],
                    normal: [cos_a, 0.0, sin_a],
                    tangent: [-sin_a, 0.0, cos_a, 1.0],
                    uv0: [(s as f32) / (SEGS as f32), v],
                    joints: Some(j),
                    weights: Some(w),
                });
            }
        }

        let mut indices = Vec::new();
        for r in 0..RINGS {
            for s in 0..SEGS {
                let next_s = (s + 1) % SEGS;
                let i00 = (r * SEGS + s) as u32;
                let i10 = (r * SEGS + next_s) as u32;
                let i01 = ((r + 1) * SEGS + s) as u32;
                let i11 = ((r + 1) * SEGS + next_s) as u32;
                indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }

        let lod0 = CookedMeshLod {
            level: 0,
            vertices,
            indices: indices.clone(),
            submeshes: vec![CookedSubmesh {
                material: "armor_steel".to_owned(),
                first_index: 0,
                index_count: indices.len() as u32,
            }],
        };

        let lods_run1 = build_lod_chain(&lod0, false).unwrap();
        let lods_run2 = build_lod_chain(&lod0, false).unwrap();
        assert_eq!(lods_run1, lods_run2, "LOD chain must be 100% deterministic");
        assert_eq!(lods_run1.len(), 4, "expected full LOD0..=LOD3 chain");

        for lod in &lods_run1 {
            for v in &lod.vertices {
                let w = v.weights.expect("skinned LOD vertex must retain weights");
                let sum: f32 = w.iter().sum();
                assert!(
                    (sum - 1.0).abs() <= 1e-5,
                    "LOD{} vertex weight sum {sum} deviated from 1.0",
                    lod.level
                );
            }
        }
    }

    #[test]
    fn mikktspace_tangents_orthonormal_and_safe_degenerate_uv_fallback() {
        let mut verts = vec![
            CookedVertex {
                pos: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                tangent: [0.0; 4],
                uv0: [0.0, 0.0],
                joints: None,
                weights: None,
            },
            CookedVertex {
                pos: [1.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                tangent: [0.0; 4],
                uv0: [0.0, 0.0], // Degenerate identical UVs!
                joints: None,
                weights: None,
            },
            CookedVertex {
                pos: [0.0, 0.0, 1.0],
                normal: [0.0, 1.0, 0.0],
                tangent: [0.0; 4],
                uv0: [0.0, 0.0],
                joints: None,
                weights: None,
            },
        ];
        generate_mikktspace_tangents(&mut verts, &[0, 2, 1]).unwrap();
        for v in &verts {
            assert_eq!(v.tangent, [1.0, 0.0, 0.0, 1.0]);
        }

        // Non-degenerate UV mapping produces orthonormal tangents perpendicular to normal.
        verts[1].uv0 = [1.0, 0.0];
        verts[2].uv0 = [0.0, 1.0];
        generate_mikktspace_tangents(&mut verts, &[0, 2, 1]).unwrap();
        for v in &verts {
            let n = Vec3::from_array(v.normal);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!((t.length() - 1.0).abs() < 1e-5);
            assert!(n.dot(t).abs() < 1e-5);
            assert!(v.tangent[3].abs() == 1.0);
        }
    }
}
