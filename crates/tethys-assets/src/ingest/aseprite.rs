//! Aseprite (`.aseprite` / `.ase`) multi-layer sprite atlas & flipbook ingestion stub
//! (full implementation owned by T3).

use flate2 as _;

use crate::error::{AssetError, AssetResult};
use crate::ingest::{IngestContext, IngestFormatResult};

/// Quarantines, unpacks, packs into an anti-bleeding atlas, and cooks a `.aseprite` asset.
pub fn ingest_aseprite(ctx: &IngestContext, _raw_bytes: &[u8]) -> AssetResult<IngestFormatResult> {
    Err(AssetError::unsupported(format!(
        "aseprite ingestion stub not yet implemented for '{}'",
        ctx.asset_id
    )))
}
