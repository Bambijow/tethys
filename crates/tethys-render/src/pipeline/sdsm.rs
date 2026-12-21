//! GPU Sample Distribution Shadow Maps (SDSM) depth prepass, min/max depth reduction, and
//! per-frame cascade construction passes.

/// Declarative render-graph pass name for the lightweight alpha-masked depth-only prepass used
/// when SDSM is active without the full T-18 TSR prepass.
pub const PASS_DEPTH_PREPASS: &str = "depth_prepass";

/// Declarative render-graph pass name for the GPU min/max scene depth reduction compute pass.
pub const PASS_SDSM_DEPTH_REDUCE: &str = "sdsm_depth_reduce_pass";

/// Declarative render-graph pass name for the GPU SDSM cascade-split and light-matrix builder pass.
pub const PASS_SDSM_BUILD_CASCADES: &str = "sdsm_build_cascades_pass";
