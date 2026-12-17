//! glTF 2.0 / GLB quarantine and normalization stub (full implementation owned by T2).

use base64 as _;
use gltf as _;

use crate::error::{AssetError, AssetResult};
use crate::ingest::{IngestContext, IngestFormatResult};

/// Quarantines, validates, normalizes, and cooks a `.glb` / `.gltf` asset.
pub fn ingest_gltf(ctx: &IngestContext, _raw_bytes: &[u8]) -> AssetResult<IngestFormatResult> {
    Err(AssetError::unsupported(format!(
        "gltf ingestion stub not yet implemented for '{}'",
        ctx.asset_id
    )))
}
