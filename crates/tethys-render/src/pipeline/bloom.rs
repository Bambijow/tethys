//! Energy-conserving Jimenez HDR Bloom downsample and progressive tent-filter upsample passes.

/// Declarative render-graph pass name for the 13-tap Karis-weighted Bloom downsample mip chain.
pub const PASS_BLOOM_DOWNSAMPLE: &str = "bloom_downsample_pass";

/// Declarative render-graph pass name for the 9-tap 3x3 tent-filter Bloom progressive upsample pass.
pub const PASS_BLOOM_UPSAMPLE: &str = "bloom_upsample_pass";
