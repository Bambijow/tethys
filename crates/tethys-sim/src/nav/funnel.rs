//! Deterministic Simple Stupid Funnel Algorithm (SSFA) for 3D polygon corridors.
//!
//! Operates in the XZ plane (viewed from `+Y` down) using exact oriented triangle areas
//! (`tri_area_xz`), then inserts intermediate portal intersection heights whenever a straight XZ
//! segment crosses a slope change (such as flat floor -> ramp -> upper landing).

use crate::nav::canonical_point3;

/// Oriented 3D portal edge crossed while moving from one navigation polygon to the next.
///
/// Looking down from `+Y` onto the XZ plane along the direction of travel, `left` is the left
/// endpoint and `right` is the right endpoint (`tri_area_xz(origin, right, left) >= 0`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavPortalEdge {
    /// Left endpoint of the shared portal edge in world space `[x, y, z]`.
    pub left: [f32; 3],
    /// Right endpoint of the shared portal edge in world space `[x, y, z]`.
    pub right: [f32; 3],
}

const VERTEX_EQ_EPS_SQ: f32 = 1e-10;
const Y_DEVIATION_EPS: f32 = 0.04;

/// Twice the signed XZ area of triangle `(a, b, c)` viewed from `+Y` down.
///
/// Positive when `c` lies strictly to the LEFT of directed ray `a -> b`.
#[inline]
fn tri_area_xz(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    (c[0] - a[0]) * (b[2] - a[2]) - (b[0] - a[0]) * (c[2] - a[2])
}

#[inline]
fn vec_equal_xz(a: [f32; 3], b: [f32; 3]) -> bool {
    let dx = a[0] - b[0];
    let dz = a[2] - b[2];
    dx * dx + dz * dz <= VERTEX_EQ_EPS_SQ
}

#[inline]
fn vec_equal_3d(a: [f32; 3], b: [f32; 3]) -> bool {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz <= VERTEX_EQ_EPS_SQ
}

/// Intersects XZ segment `a -> b` with portal edge `p_left -> p_right`, returning the
/// interpolated 3D crossing point `(x, y, z)` and fraction `t_ab` along `a -> b`.
fn intersect_segment_with_portal(
    a: [f32; 3],
    b: [f32; 3],
    portal: NavPortalEdge,
) -> Option<([f32; 3], f32)> {
    let r_x = b[0] - a[0];
    let r_z = b[2] - a[2];
    let s_x = portal.right[0] - portal.left[0];
    let s_z = portal.right[2] - portal.left[2];

    let denom = r_x * s_z - r_z * s_x;
    if denom.abs() <= 1e-8 {
        return None;
    }

    let qp_x = portal.left[0] - a[0];
    let qp_z = portal.left[2] - a[2];
    let t = (qp_x * s_z - qp_z * s_x) / denom;
    let u = (qp_x * r_z - qp_z * r_x) / denom;

    if !t.is_finite() || !u.is_finite() || t <= 1e-4 || t >= 1.0 - 1e-4 {
        return None;
    }

    let u_clamped = u.clamp(0.0, 1.0);
    let px = a[0] + t * r_x;
    let pz = a[2] + t * r_z;
    let py = portal.left[1] + u_clamped * (portal.right[1] - portal.left[1]);
    Some((canonical_point3([px, py, pz]), t))
}

/// Inserts minimal intermediate height waypoints along an XZ-straight funnel segment between
/// portal index `idx_a` and `idx_b` whenever the underlying portal heights deviate from linear
/// elevation interpolation by more than `Y_DEVIATION_EPS` (e.g., flat floor -> ramp transition).
fn refine_segment_elevation(
    a: [f32; 3],
    b: [f32; 3],
    idx_a: usize,
    idx_b: usize,
    portals: &[NavPortalEdge],
    out: &mut Vec<[f32; 3]>,
) {
    if idx_b <= idx_a + 1 {
        return;
    }

    // Collect portal crossing samples strictly between `idx_a` and `idx_b`.
    let mut samples: Vec<([f32; 3], f32)> = Vec::new();
    for portal in &portals[(idx_a + 1)..idx_b] {
        if let Some(hit) = intersect_segment_with_portal(a, b, *portal) {
            samples.push(hit);
        }
    }
    if samples.is_empty() {
        return;
    }

    // Iterative Douglas-Peucker on Y deviation (zero recursion depth risk).
    let mut pts: Vec<[f32; 3]> = Vec::with_capacity(samples.len() + 2);
    let mut ts: Vec<f32> = Vec::with_capacity(samples.len() + 2);
    pts.push(a);
    ts.push(0.0);
    for (pt, t) in samples {
        pts.push(pt);
        ts.push(t);
    }
    pts.push(b);
    ts.push(1.0);

    let mut keep = vec![false; pts.len()];
    keep[0] = true;
    keep[pts.len() - 1] = true;

    let mut stack = vec![(0usize, pts.len() - 1)];
    while let Some((lo, hi)) = stack.pop() {
        if hi <= lo + 1 {
            continue;
        }
        let y_lo = pts[lo][1];
        let y_hi = pts[hi][1];
        let t_lo = ts[lo];
        let t_span = (ts[hi] - t_lo).max(1e-6);

        let mut worst_idx = None;
        let mut worst_err = Y_DEVIATION_EPS;
        for i in (lo + 1)..hi {
            let alpha = ((ts[i] - t_lo) / t_span).clamp(0.0, 1.0);
            let expected_y = y_lo + alpha * (y_hi - y_lo);
            let err = (pts[i][1] - expected_y).abs();
            if err > worst_err {
                worst_err = err;
                worst_idx = Some(i);
            }
        }

        if let Some(mid) = worst_idx {
            keep[mid] = true;
            stack.push((mid, hi));
            stack.push((lo, mid));
        }
    }

    for i in 1..(pts.len() - 1) {
        if keep[i] && out.last().is_none_or(|&prev| !vec_equal_3d(prev, pts[i])) {
            out.push(pts[i]);
        }
    }
}

/// Runs the deterministic Simple Stupid Funnel Algorithm (SSFA) on a corridor of oriented
/// [`NavPortalEdge`]s from `start` to `goal`, returning canonicalized 3D waypoints.
pub fn string_pull_3d(
    start: [f32; 3],
    goal: [f32; 3],
    corridor_portals: &[NavPortalEdge],
) -> Vec<[f32; 3]> {
    let start = canonical_point3(start);
    let goal = canonical_point3(goal);

    if corridor_portals.is_empty() {
        if vec_equal_3d(start, goal) {
            return vec![goal];
        }
        return vec![start, goal];
    }

    // Build full portal sequence: [start..start], ...corridor_portals..., [goal..goal].
    let mut portals = Vec::with_capacity(corridor_portals.len() + 2);
    portals.push(NavPortalEdge {
        left: start,
        right: start,
    });
    for &p in corridor_portals {
        portals.push(NavPortalEdge {
            left: canonical_point3(p.left),
            right: canonical_point3(p.right),
        });
    }
    portals.push(NavPortalEdge {
        left: goal,
        right: goal,
    });

    let mut corners: Vec<([f32; 3], usize)> = Vec::new();
    corners.push((start, 0));

    let mut portal_apex = start;
    let mut portal_left = start;
    let mut portal_right = start;
    let mut left_index: usize = 0;
    let mut right_index: usize = 0;

    let mut i: usize = 1;
    // Hard safety cap against degenerate looping on pathological portals.
    let max_iters = portals
        .len()
        .saturating_mul(portals.len())
        .saturating_add(8);
    let mut iters = 0usize;

    while i < portals.len() && iters < max_iters {
        iters += 1;
        let left = portals[i].left;
        let right = portals[i].right;

        // 1. Update right vertex.
        if tri_area_xz(portal_apex, portal_right, right) >= 0.0 {
            if vec_equal_xz(portal_apex, portal_right)
                || tri_area_xz(portal_apex, portal_left, right) < 0.0
            {
                // Tighten the funnel's right edge.
                portal_right = right;
                right_index = i;
            } else {
                // Right crossed over left: emit `portal_left` and restart funnel from it.
                if corners
                    .last()
                    .is_none_or(|&(prev, _)| !vec_equal_3d(prev, portal_left))
                {
                    corners.push((portal_left, left_index));
                }
                portal_apex = portal_left;
                let apex_index = left_index;
                portal_left = portal_apex;
                portal_right = portal_apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index + 1;
                continue;
            }
        }

        // 2. Update left vertex.
        if tri_area_xz(portal_apex, portal_left, left) <= 0.0 {
            if vec_equal_xz(portal_apex, portal_left)
                || tri_area_xz(portal_apex, portal_right, left) > 0.0
            {
                // Tighten the funnel's left edge.
                portal_left = left;
                left_index = i;
            } else {
                // Left crossed over right: emit `portal_right` and restart funnel from it.
                if corners
                    .last()
                    .is_none_or(|&(prev, _)| !vec_equal_3d(prev, portal_right))
                {
                    corners.push((portal_right, right_index));
                }
                portal_apex = portal_right;
                let apex_index = right_index;
                portal_left = portal_apex;
                portal_right = portal_apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index + 1;
                continue;
            }
        }

        i += 1;
    }

    let last_portal_idx = portals.len() - 1;
    if corners
        .last()
        .is_none_or(|&(prev, _)| !vec_equal_3d(prev, goal))
    {
        corners.push((goal, last_portal_idx));
    }

    // Refine vertical transitions across intermediate portals (e.g., flat -> ramp -> landing).
    let mut waypoints = Vec::with_capacity(corners.len());
    waypoints.push(corners[0].0);
    for pair in corners.windows(2) {
        let (a, idx_a) = pair[0];
        let (b, idx_b) = pair[1];
        refine_segment_elevation(a, b, idx_a, idx_b, &portals, &mut waypoints);
        if waypoints.last().is_none_or(|&prev| !vec_equal_3d(prev, b)) {
            waypoints.push(b);
        }
    }

    waypoints
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn funnel_pulls_straight_corridor_to_two_endpoints() {
        // Heading East (+X): Left is -Z, Right is +Z.
        let portals = [
            NavPortalEdge {
                left: [2.0, 0.0, -1.0],
                right: [2.0, 0.0, 1.0],
            },
            NavPortalEdge {
                left: [5.0, 0.0, -1.0],
                right: [5.0, 0.0, 1.0],
            },
        ];
        let path = string_pull_3d([0.0, 0.0, 0.0], [8.0, 0.0, 0.0], &portals);
        assert_eq!(path, vec![[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]]);
    }

    #[test]
    fn funnel_hugs_corner_on_90_degree_l_turn() {
        // Start (0.5, 0, 0.5) -> East through x=1, z in [0, 1] -> South through z=1, x in [1, 2] -> Goal (1.5, 0, 2.5)
        // Corner to hug is (1.0, 0.0, 1.0)!
        let portals = [
            NavPortalEdge {
                left: [1.0, 0.0, 0.0],
                right: [1.0, 0.0, 1.0],
            },
            NavPortalEdge {
                left: [2.0, 0.0, 1.0],
                right: [1.0, 0.0, 1.0],
            },
        ];
        let path = string_pull_3d([0.5, 0.0, 0.5], [1.5, 0.0, 2.5], &portals);
        assert_eq!(
            path,
            vec![[0.5, 0.0, 0.5], [1.0, 0.0, 1.0], [1.5, 0.0, 2.5]]
        );
    }

    #[test]
    fn funnel_preserves_ramp_elevation_transition() {
        // Flat y=0 from x=0..4, ramp up to y=2 from x=4..8, flat y=2 from x=8..12.
        let portals = [
            NavPortalEdge {
                left: [4.0, 0.0, -1.0],
                right: [4.0, 0.0, 1.0],
            },
            NavPortalEdge {
                left: [6.0, 1.0, -1.0],
                right: [6.0, 1.0, 1.0],
            },
            NavPortalEdge {
                left: [8.0, 2.0, -1.0],
                right: [8.0, 2.0, 1.0],
            },
        ];
        let path = string_pull_3d([0.0, 0.0, 0.0], [12.0, 2.0, 0.0], &portals);
        assert!(path.len() >= 4, "expected ramp break points, got {path:?}");
        assert_eq!(path.first().copied(), Some([0.0, 0.0, 0.0]));
        assert_eq!(path.last().copied(), Some([12.0, 2.0, 0.0]));
        assert!(
            path.iter()
                .any(|p| (p[0] - 4.0).abs() < 1e-4 && p[1].abs() < 1e-4)
        );
        assert!(
            path.iter()
                .any(|p| (p[0] - 8.0).abs() < 1e-4 && (p[1] - 2.0).abs() < 1e-4)
        );
    }
}
