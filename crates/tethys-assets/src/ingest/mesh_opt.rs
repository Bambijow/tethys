//! Vertex cache optimization, MikkTSpace tangent generation, and LOD simplification stub
//! (full implementation owned by T2).

use crate::cooked::CookedMeshLod;
use crate::error::{AssetError, AssetResult};

/// Generates simplified LOD chain (`LOD0..=LOD3`) from a base `LOD0` mesh.
pub fn build_lod_chain(
    _lod0: &CookedMeshLod,
    _fast_preview: bool,
) -> AssetResult<Vec<CookedMeshLod>> {
    Err(AssetError::unsupported(
        "mesh_opt LOD chain generation stub not yet implemented",
    ))
}
