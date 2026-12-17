//! Rapier 3D collider cooking (`trimesh_static`, `convex_hull`, `compound_vhacd`, `primitive_fit`)
//! stub (full implementation owned by T2).

use crate::cooked::CookedCollider;
use crate::error::{AssetError, AssetResult};
use crate::options::ColliderMode;

/// Cooks a [`CookedCollider`] from normalized mesh positions and triangle indices according to `mode`.
pub fn cook_mesh_collider(
    _positions: &[[f32; 3]],
    _indices: &[[u32; 3]],
    _mode: ColliderMode,
    _vhacd_max_hulls: Option<u32>,
) -> AssetResult<CookedCollider> {
    Err(AssetError::unsupported(
        "collider cooking stub not yet implemented",
    ))
}
