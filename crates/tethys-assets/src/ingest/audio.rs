//! WAV / Ogg Vorbis 48 kHz audio normalization and PCM16 / QOA cooking stub
//! (full implementation owned by T3).

use hound as _;
use lewton as _;

use crate::error::{AssetError, AssetResult};
use crate::ingest::{IngestContext, IngestFormatResult};

/// Quarantines, resamples to 48 kHz, and cooks a `.wav` or `.ogg` audio clip into `.taudio`.
pub fn ingest_audio(ctx: &IngestContext, _raw_bytes: &[u8]) -> AssetResult<IngestFormatResult> {
    Err(AssetError::unsupported(format!(
        "audio ingestion stub not yet implemented for '{}'",
        ctx.asset_id
    )))
}
