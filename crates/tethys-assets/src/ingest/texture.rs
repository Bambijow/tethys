//! PNG / KTX 2.0 color-space detection, mipmap generation, and KTX2 Zstd cooking stub
//! (full implementation owned by T3).

use png as _;
use zstd as _;

use crate::error::{AssetError, AssetResult};
use crate::ingest::{IngestContext, IngestFormatResult};

/// Quarantines, generates mipmaps, and cooks a `.png` or `.ktx2` texture into KTX 2.0.
pub fn ingest_texture(ctx: &IngestContext, _raw_bytes: &[u8]) -> AssetResult<IngestFormatResult> {
    Err(AssetError::unsupported(format!(
        "texture ingestion stub not yet implemented for '{}'",
        ctx.asset_id
    )))
}
