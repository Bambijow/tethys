//! Deterministic 2D grid and 3D NavMesh generation, bounded total-order A* pathfinding,
//! Simple Stupid Funnel Algorithm (SSFA) string-pulling, and Phase 4 (`NavigationStep`)
//! [`NavAgent`](crate::NavAgent) runtime state.
//!
//! All data structures use deterministic ordering (`BTreeMap`, `BTreeSet`, `BinaryHeap` with
//! strict total-order keys, flat row-major `Vec`s) and canonicalize `-0.0` floats to `+0.0`.

pub mod astar;
pub mod funnel;
pub mod grid2d;
pub mod mesh3d;
pub mod system;

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tethys_core::math::{canonical_f32_bits, canonicalize_zero_f32};
use tethys_core::{StateHash, StateHasher};

pub use astar::{AStarKey, AStarSearchOutcome, run_astar};
pub use funnel::{NavPortalEdge, string_pull_3d};
pub use grid2d::{NavGrid2D, NavGrid2DConfig};
pub use mesh3d::{NavMesh3D, NavMesh3DConfig, NavPoly3D, NavPortal3D};
pub use system::{AgentNavState, NavRuntimeState, TARGET_DIRTY_EPSILON, step_navigation_tick};

use crate::components::PhysicsPlane;

/// Default hard upper bound on A* node expansions per query (`16_384`).
pub const DEFAULT_MAX_EXPANDED_NODES: u32 = 16_384;

/// Converts a finite `f32` into a `u32` whose unsigned ordering matches standard IEEE-754
/// numeric ordering (`-inf < -1.0 < +0.0 < +1.0 < +inf`), normalizing `-0.0` to `+0.0`.
#[inline]
pub fn float_to_ordered_u32(v: f32) -> u32 {
    let bits = canonical_f32_bits(v);
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Canonicalizes a 3D point, mapping `-0.0` components to `+0.0`.
#[inline]
pub(crate) fn canonical_point3(p: [f32; 3]) -> [f32; 3] {
    [
        canonicalize_zero_f32(p[0]),
        canonicalize_zero_f32(p[1]),
        canonicalize_zero_f32(p[2]),
    ]
}

/// Returns `true` if all three components of `p` are finite.
#[inline]
pub(crate) fn is_finite_point3(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

/// Deterministic ordered sort key for a 3D point using [`float_to_ordered_u32`].
#[inline]
pub(crate) fn ordered_point3_key(p: [f32; 3]) -> (u32, u32, u32) {
    (
        float_to_ordered_u32(p[0]),
        float_to_ordered_u32(p[1]),
        float_to_ordered_u32(p[2]),
    )
}

/// Per-query configuration controlling A* work budgets and path smoothing.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavQueryConfig {
    /// Maximum number of A* nodes expanded before terminating cleanly.
    pub max_expanded_nodes: u32,
    /// When `true` and [`Self::max_expanded_nodes`] is reached, returns a partial path to the
    /// closest explored node instead of an empty path.
    pub return_partial_on_cap: bool,
    /// When `true`, applies deterministic line-of-sight smoothing (2D) or SSFA funnel
    /// string-pulling (3D).
    pub smooth_path: bool,
}

impl NavQueryConfig {
    /// Feeds canonical deterministic navigation query configuration into `hasher`.
    pub fn hash_state(&self, hasher: &mut StateHasher) {
        hasher.update_u32(self.max_expanded_nodes);
        hasher.update_bool(self.return_partial_on_cap);
        hasher.update_bool(self.smooth_path);
    }
}

impl Default for NavQueryConfig {
    fn default() -> Self {
        Self {
            max_expanded_nodes: DEFAULT_MAX_EXPANDED_NODES,
            return_partial_on_cap: false,
            smooth_path: true,
        }
    }
}

/// Result of a deterministic navigation pathfinding query.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NavPathResult {
    /// Canonical 3D waypoints from start to goal (empty when unreachable or capped without
    /// `return_partial_on_cap`).
    pub waypoints: Vec<[f32; 3]>,
    /// Total number of graph nodes expanded during A*.
    pub nodes_expanded: u32,
    /// `true` when `waypoints` is a best-effort partial path that did not reach the goal.
    pub partial: bool,
    /// `true` when search terminated early due to `max_expanded_nodes`.
    pub cap_reached: bool,
}

impl NavPathResult {
    /// Returns an empty unreachable result with zero expanded nodes.
    pub const fn unreachable() -> Self {
        Self {
            waypoints: Vec::new(),
            nodes_expanded: 0,
            partial: false,
            cap_reached: false,
        }
    }
}

/// Immutable, `Arc`-shareable navigation spatial data attached to a [`SimWorld`](crate::SimWorld).
#[derive(Clone, Debug, Default)]
pub enum NavWorld {
    /// No navigation data configured (Phase 4 built-in navigation takes a zero-cost fast path).
    #[default]
    None,
    /// Deterministic 2D walkable cell grid (`PhysicsPlane::XY` or `PhysicsPlane::XZ`).
    Grid2D(Arc<NavGrid2D>),
    /// Deterministic 3D convex-polygon NavMesh with portal edges and SSFA string-pulling.
    Mesh3D(Arc<NavMesh3D>),
}

impl From<Arc<NavGrid2D>> for NavWorld {
    fn from(grid: Arc<NavGrid2D>) -> Self {
        Self::Grid2D(grid)
    }
}

impl From<NavGrid2D> for NavWorld {
    fn from(grid: NavGrid2D) -> Self {
        Self::Grid2D(Arc::new(grid))
    }
}

impl From<Arc<NavMesh3D>> for NavWorld {
    fn from(mesh: Arc<NavMesh3D>) -> Self {
        Self::Mesh3D(mesh)
    }
}

impl From<NavMesh3D> for NavWorld {
    fn from(mesh: NavMesh3D) -> Self {
        Self::Mesh3D(Arc::new(mesh))
    }
}

impl NavWorld {
    /// Returns `true` if no navigation data is configured.
    #[inline]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Returns the underlying 2D navigation grid if this world uses [`Self::Grid2D`].
    #[inline]
    pub fn as_grid_2d(&self) -> Option<&NavGrid2D> {
        match self {
            Self::Grid2D(grid) => Some(grid),
            _ => None,
        }
    }

    /// Returns the underlying 3D NavMesh if this world uses [`Self::Mesh3D`].
    #[inline]
    pub fn as_mesh_3d(&self) -> Option<&NavMesh3D> {
        match self {
            Self::Mesh3D(mesh) => Some(mesh),
            _ => None,
        }
    }

    /// Returns the 2D projection plane if backed by [`Self::Grid2D`], or `None` otherwise.
    #[inline]
    pub fn plane(&self) -> Option<PhysicsPlane> {
        match self {
            Self::Grid2D(grid) => Some(grid.plane()),
            _ => None,
        }
    }

    /// Returns the canonical BLAKE3 topology hash of the active navigation structure, or `None`
    /// when [`Self::None`].
    #[inline]
    pub fn topology_hash(&self) -> Option<StateHash> {
        match self {
            Self::None => None,
            Self::Grid2D(grid) => Some(grid.topology_hash()),
            Self::Mesh3D(mesh) => Some(mesh.topology_hash()),
        }
    }

    /// Runs deterministic A* pathfinding from `start` to `goal` using `cfg`.
    pub fn find_path_with_config(
        &self,
        start: [f32; 3],
        goal: [f32; 3],
        cfg: NavQueryConfig,
    ) -> NavPathResult {
        match self {
            Self::None => NavPathResult::unreachable(),
            Self::Grid2D(grid) => grid.find_path_with_config(start, goal, cfg),
            Self::Mesh3D(mesh) => mesh.find_path_with_config(start, goal, cfg),
        }
    }

    /// Convenience wrapper around [`Self::find_path_with_config`] with [`NavQueryConfig::default`].
    ///
    /// Returns `Some(waypoints)` if a complete path was found, or `None` if unreachable or capped.
    pub fn find_path(&self, start: [f32; 3], goal: [f32; 3]) -> Option<Vec<[f32; 3]>> {
        let res = self.find_path_with_config(start, goal, NavQueryConfig::default());
        if !res.waypoints.is_empty() && !res.cap_reached && !res.partial {
            Some(res.waypoints)
        } else {
            None
        }
    }

    /// Returns `true` if `point` lies on a walkable cell or navigation polygon.
    pub fn is_walkable(&self, point: [f32; 3]) -> bool {
        match self {
            Self::None => false,
            Self::Grid2D(grid) => grid.is_walkable(point),
            Self::Mesh3D(mesh) => mesh.is_walkable(point),
        }
    }

    /// Snaps `point` deterministically to the nearest walkable position within bounded snap range.
    pub fn nearest_point(&self, point: [f32; 3]) -> Option<[f32; 3]> {
        match self {
            Self::None => None,
            Self::Grid2D(grid) => grid.nearest_point(point),
            Self::Mesh3D(mesh) => mesh.nearest_point(point),
        }
    }

    /// Returns deterministic deduplicated 3D wireframe edge segments for debug overlay rendering.
    pub fn debug_edges(&self) -> Vec<([f32; 3], [f32; 3])> {
        match self {
            Self::None => Vec::new(),
            Self::Grid2D(grid) => grid.debug_edges(),
            Self::Mesh3D(mesh) => mesh.debug_edges(),
        }
    }
}
