//! Structured, machine-parseable `ERR_RENDER_*` error taxonomy for `tethys-render`.

use core::fmt;

use serde::{Deserialize, Serialize};

/// Stable `SCREAMING_SNAKE_CASE` error classification codes for `tethys-render`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RenderErrorCode {
    /// Invalid texture or buffer descriptor, zero extent, or incompatible format/usage (`"ERR_RENDER_INVALID_RESOURCE_DESC"`).
    ErrRenderInvalidResourceDesc,
    /// Out-of-range or non-finite presentation interpolation factor `alpha` (`"ERR_RENDER_INVALID_ALPHA"`).
    ErrRenderInvalidAlpha,
    /// No compatible `wgpu` graphics adapter was discovered (`"ERR_RENDER_NO_ADAPTER"`).
    ErrRenderNoAdapter,
    /// Requesting a logical `wgpu` device and queue failed (`"ERR_RENDER_DEVICE_REQUEST"`).
    ErrRenderDeviceRequest,
    /// Swapchain surface creation or configuration failed (`"ERR_RENDER_SURFACE_CONFIG"`).
    ErrRenderSurfaceConfig,
    /// Acquiring the next swapchain surface frame failed (`"ERR_RENDER_SURFACE_ACQUIRE"`).
    ErrRenderSurfaceAcquire,
    /// Declarative render-graph pass dependencies contain a cycle (`"ERR_RENDER_GRAPH_CYCLE"`).
    ErrRenderGraphCycle,
    /// Render-graph referenced an unknown, mismatched, or invalid resource handle (`"ERR_RENDER_GRAPH_INVALID_RESOURCE"`).
    ErrRenderGraphInvalidResource,
    /// Render-graph pass declared a read of a transient resource before any pass produced it (`"ERR_RENDER_GRAPH_UNPRODUCED_READ"`).
    ErrRenderGraphUnproducedRead,
    /// Multiple render-graph passes wrote to the same resource without deterministic ordering (`"ERR_RENDER_GRAPH_DUPLICATE_WRITE"`).
    ErrRenderGraphDuplicateWrite,
    /// Render-graph pass declaration violated structural pass invariants (`"ERR_RENDER_GRAPH_INVALID_PASS"`).
    ErrRenderGraphInvalidPass,
    /// Offscreen GPU buffer/texture readback or mapping failed (`"ERR_RENDER_READBACK_FAILED"`).
    ErrRenderReadbackFailed,
    /// Deterministic architectural frame counter exceeded a configured [`crate::counters::FrameBudget`] (`"ERR_RENDER_BUDGET_EXCEEDED"`).
    ErrRenderBudgetExceeded,
    /// Upstream error bubbled up from `tethys-sim` (`"ERR_RENDER_SIM_ERROR"`).
    ErrRenderSimError,
    /// Camera parameters failed finiteness, near/far, FOV, ortho extent, or basis validation (`"ERR_RENDER_INVALID_CAMERA"`).
    ErrRenderInvalidCamera,
    /// Uploading or decoding a GPU mesh, texture, atlas, or flipbook failed (`"ERR_RENDER_ASSET_UPLOAD"`).
    ErrRenderAssetUpload,
    /// Skeletal hierarchy, joint count, or uniform bone-scale validation failed (`"ERR_RENDER_INVALID_SKELETON"`).
    ErrRenderInvalidSkeleton,
    /// Shader module compilation or WGSL validation failed (`"ERR_RENDER_SHADER_COMPILE"`).
    ErrRenderShaderCompile,
    /// Render/compute pipeline initialization, adapter limit check, or uniform packing failed (`"ERR_RENDER_PIPELINE"`).
    ErrRenderPipeline,
}

impl RenderErrorCode {
    /// Returns the canonical `ERR_RENDER_*` string representation of this error code.
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::ErrRenderInvalidResourceDesc => "ERR_RENDER_INVALID_RESOURCE_DESC",
            Self::ErrRenderInvalidAlpha => "ERR_RENDER_INVALID_ALPHA",
            Self::ErrRenderNoAdapter => "ERR_RENDER_NO_ADAPTER",
            Self::ErrRenderDeviceRequest => "ERR_RENDER_DEVICE_REQUEST",
            Self::ErrRenderSurfaceConfig => "ERR_RENDER_SURFACE_CONFIG",
            Self::ErrRenderSurfaceAcquire => "ERR_RENDER_SURFACE_ACQUIRE",
            Self::ErrRenderGraphCycle => "ERR_RENDER_GRAPH_CYCLE",
            Self::ErrRenderGraphInvalidResource => "ERR_RENDER_GRAPH_INVALID_RESOURCE",
            Self::ErrRenderGraphUnproducedRead => "ERR_RENDER_GRAPH_UNPRODUCED_READ",
            Self::ErrRenderGraphDuplicateWrite => "ERR_RENDER_GRAPH_DUPLICATE_WRITE",
            Self::ErrRenderGraphInvalidPass => "ERR_RENDER_GRAPH_INVALID_PASS",
            Self::ErrRenderReadbackFailed => "ERR_RENDER_READBACK_FAILED",
            Self::ErrRenderBudgetExceeded => "ERR_RENDER_BUDGET_EXCEEDED",
            Self::ErrRenderSimError => "ERR_RENDER_SIM_ERROR",
            Self::ErrRenderInvalidCamera => "ERR_RENDER_INVALID_CAMERA",
            Self::ErrRenderAssetUpload => "ERR_RENDER_ASSET_UPLOAD",
            Self::ErrRenderInvalidSkeleton => "ERR_RENDER_INVALID_SKELETON",
            Self::ErrRenderShaderCompile => "ERR_RENDER_SHADER_COMPILE",
            Self::ErrRenderPipeline => "ERR_RENDER_PIPELINE",
        }
    }
}

impl fmt::Display for RenderErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Convenience result alias for fallible `tethys-render` operations.
pub type RenderResult<T> = Result<T, RenderError>;

/// Structured error type returned across `tethys-render` presentation extraction, resource
/// validation, render-graph compilation, RHI device/surface management, and budget checks.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RenderError {
    /// Texture or buffer descriptor failed extent, sample-count, mip-chain, or format-usage validation.
    #[error("[ERR_RENDER_INVALID_RESOURCE_DESC] invalid resource descriptor: {reason}")]
    InvalidResourceDesc {
        /// Human-readable explanation of the descriptor violation.
        reason: String,
    },

    /// Presentation interpolation factor `alpha` was non-finite or outside `[0.0, 1.0]`.
    #[error("[ERR_RENDER_INVALID_ALPHA] invalid interpolation alpha: {reason}")]
    InvalidAlpha {
        /// Human-readable explanation of why `alpha` was rejected.
        reason: String,
    },

    /// No compatible `wgpu` adapter satisfied the requested backend or surface constraints.
    #[error("[ERR_RENDER_NO_ADAPTER] no compatible GPU adapter found: {reason}")]
    NoAdapter {
        /// Human-readable adapter selection diagnostic.
        reason: String,
    },

    /// Logical GPU device and queue initialization failed.
    #[error("[ERR_RENDER_DEVICE_REQUEST] failed to request GPU device: {reason}")]
    DeviceRequest {
        /// Underlying device request diagnostic.
        reason: String,
    },

    /// Window surface creation, format selection, or zero-sized configuration failed.
    #[error("[ERR_RENDER_SURFACE_CONFIG] invalid surface configuration: {reason}")]
    SurfaceConfig {
        /// Human-readable surface configuration diagnostic.
        reason: String,
    },

    /// Acquiring a swapchain frame texture failed.
    #[error("[ERR_RENDER_SURFACE_ACQUIRE] failed to acquire surface frame: {reason}")]
    SurfaceAcquire {
        /// Human-readable swapchain acquisition diagnostic.
        reason: String,
    },

    /// Render-graph pass dependency edges formed a cycle.
    #[error("[ERR_RENDER_GRAPH_CYCLE] render graph dependency cycle: {reason}")]
    GraphCycle {
        /// Diagnostic describing the cyclic passes or resources.
        reason: String,
    },

    /// Render-graph operation referenced an unregistered or mismatched resource handle.
    #[error("[ERR_RENDER_GRAPH_INVALID_RESOURCE] invalid render graph resource: {reason}")]
    GraphInvalidResource {
        /// Human-readable resource lookup or kind mismatch explanation.
        reason: String,
    },

    /// A render-graph pass attempted to read a transient resource that has no prior producer.
    #[error("[ERR_RENDER_GRAPH_UNPRODUCED_READ] unproduced render graph read: {reason}")]
    GraphUnproducedRead {
        /// Diagnostic naming the pass and unproduced resource.
        reason: String,
    },

    /// Multiple render-graph passes wrote to the same resource ambiguously or illegally.
    #[error("[ERR_RENDER_GRAPH_DUPLICATE_WRITE] duplicate render graph write: {reason}")]
    GraphDuplicateWrite {
        /// Diagnostic naming the conflicting writer passes and resource.
        reason: String,
    },

    /// Render-graph pass declaration violated structural pass rules (duplicate name, empty I/O, etc.).
    #[error("[ERR_RENDER_GRAPH_INVALID_PASS] invalid render graph pass: {reason}")]
    GraphInvalidPass {
        /// Human-readable explanation of the invalid pass declaration.
        reason: String,
    },

    /// Offscreen GPU readback failed during buffer mapping or copy validation.
    #[error("[ERR_RENDER_READBACK_FAILED] GPU readback failed: {reason}")]
    ReadbackFailed {
        /// Human-readable readback failure diagnostic.
        reason: String,
    },

    /// Deterministic architectural frame counter exceeded a configured [`crate::counters::FrameBudget`].
    #[error(
        "[ERR_RENDER_BUDGET_EXCEEDED] frame budget exceeded for {metric}: actual {actual} > limit {limit}"
    )]
    BudgetExceeded {
        /// Name of the exceeded counter (`"draw_calls"`, `"triangles"`, or `"vram_estimate_bytes"`).
        metric: &'static str,
        /// Observed counter value.
        actual: u64,
        /// Maximum allowed budget limit.
        limit: u64,
    },

    /// Floating-point or missing architectural frame counter violated a configured [`crate::counters::FrameBudget`].
    #[error("[ERR_RENDER_BUDGET_EXCEEDED] frame budget exceeded for {metric}: {detail}")]
    BudgetExceededDetail {
        /// Name of the exceeded or missing metric (e.g. `"overdraw_ratio"`).
        metric: &'static str,
        /// Human-readable comparison or missing-measurement diagnostic.
        detail: String,
    },

    /// Upstream simulation error bubbled up during presentation extraction.
    #[error("[ERR_RENDER_SIM_ERROR] simulation error: {0}")]
    SimError(#[from] tethys_sim::SimError),

    /// Camera view/projection configuration failed validation.
    #[error("[ERR_RENDER_INVALID_CAMERA] invalid render camera: {reason}")]
    InvalidCamera {
        /// Human-readable explanation of why the camera configuration was rejected.
        reason: String,
    },

    /// Uploading or resolving a cooked mesh, texture, atlas, or flipbook failed.
    #[error("[ERR_RENDER_ASSET_UPLOAD] GPU asset upload failed: {reason}")]
    AssetUpload {
        /// Human-readable asset upload or lookup diagnostic.
        reason: String,
    },

    /// Skeletal hierarchy, joint bound (`MAX_SKIN_JOINTS`), or bone-scale validation failed.
    #[error("[ERR_RENDER_INVALID_SKELETON] invalid skeleton or skinning pose: {reason}")]
    InvalidSkeleton {
        /// Human-readable skeleton or joint matrix diagnostic.
        reason: String,
    },

    /// WGSL shader module validation or compilation failed.
    #[error("[ERR_RENDER_SHADER_COMPILE] shader compilation failed: {reason}")]
    ShaderCompile {
        /// Human-readable shader compilation diagnostic.
        reason: String,
    },

    /// Pipeline layout, device limit check, or frame staging failed.
    #[error("[ERR_RENDER_PIPELINE] render pipeline error: {reason}")]
    Pipeline {
        /// Human-readable pipeline diagnostic.
        reason: String,
    },
}

impl RenderError {
    /// Returns the typed [`RenderErrorCode`] discriminant for this error.
    #[inline]
    pub const fn error_code(&self) -> RenderErrorCode {
        match self {
            Self::InvalidResourceDesc { .. } => RenderErrorCode::ErrRenderInvalidResourceDesc,
            Self::InvalidAlpha { .. } => RenderErrorCode::ErrRenderInvalidAlpha,
            Self::NoAdapter { .. } => RenderErrorCode::ErrRenderNoAdapter,
            Self::DeviceRequest { .. } => RenderErrorCode::ErrRenderDeviceRequest,
            Self::SurfaceConfig { .. } => RenderErrorCode::ErrRenderSurfaceConfig,
            Self::SurfaceAcquire { .. } => RenderErrorCode::ErrRenderSurfaceAcquire,
            Self::GraphCycle { .. } => RenderErrorCode::ErrRenderGraphCycle,
            Self::GraphInvalidResource { .. } => RenderErrorCode::ErrRenderGraphInvalidResource,
            Self::GraphUnproducedRead { .. } => RenderErrorCode::ErrRenderGraphUnproducedRead,
            Self::GraphDuplicateWrite { .. } => RenderErrorCode::ErrRenderGraphDuplicateWrite,
            Self::GraphInvalidPass { .. } => RenderErrorCode::ErrRenderGraphInvalidPass,
            Self::ReadbackFailed { .. } => RenderErrorCode::ErrRenderReadbackFailed,
            Self::BudgetExceeded { .. } | Self::BudgetExceededDetail { .. } => {
                RenderErrorCode::ErrRenderBudgetExceeded
            }
            Self::SimError(_) => RenderErrorCode::ErrRenderSimError,
            Self::InvalidCamera { .. } => RenderErrorCode::ErrRenderInvalidCamera,
            Self::AssetUpload { .. } => RenderErrorCode::ErrRenderAssetUpload,
            Self::InvalidSkeleton { .. } => RenderErrorCode::ErrRenderInvalidSkeleton,
            Self::ShaderCompile { .. } => RenderErrorCode::ErrRenderShaderCompile,
            Self::Pipeline { .. } => RenderErrorCode::ErrRenderPipeline,
        }
    }

    /// Returns the stable machine-readable `ERR_RENDER_*` code string.
    #[inline]
    pub const fn code(&self) -> &'static str {
        self.error_code().as_str()
    }

    /// Constructs a [`RenderError::InvalidResourceDesc`] (`ERR_RENDER_INVALID_RESOURCE_DESC`).
    pub fn invalid_resource_desc(reason: impl Into<String>) -> Self {
        Self::InvalidResourceDesc {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::InvalidAlpha`] (`ERR_RENDER_INVALID_ALPHA`).
    pub fn invalid_alpha(reason: impl Into<String>) -> Self {
        Self::InvalidAlpha {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::NoAdapter`] (`ERR_RENDER_NO_ADAPTER`).
    pub fn no_adapter(reason: impl Into<String>) -> Self {
        Self::NoAdapter {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::DeviceRequest`] (`ERR_RENDER_DEVICE_REQUEST`).
    pub fn device_request(reason: impl Into<String>) -> Self {
        Self::DeviceRequest {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::SurfaceConfig`] (`ERR_RENDER_SURFACE_CONFIG`).
    pub fn surface_config(reason: impl Into<String>) -> Self {
        Self::SurfaceConfig {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::SurfaceAcquire`] (`ERR_RENDER_SURFACE_ACQUIRE`).
    pub fn surface_acquire(reason: impl Into<String>) -> Self {
        Self::SurfaceAcquire {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::GraphCycle`] (`ERR_RENDER_GRAPH_CYCLE`).
    pub fn graph_cycle(reason: impl Into<String>) -> Self {
        Self::GraphCycle {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::GraphInvalidResource`] (`ERR_RENDER_GRAPH_INVALID_RESOURCE`).
    pub fn graph_invalid_resource(reason: impl Into<String>) -> Self {
        Self::GraphInvalidResource {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::GraphUnproducedRead`] (`ERR_RENDER_GRAPH_UNPRODUCED_READ`).
    pub fn graph_unproduced_read(reason: impl Into<String>) -> Self {
        Self::GraphUnproducedRead {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::GraphDuplicateWrite`] (`ERR_RENDER_GRAPH_DUPLICATE_WRITE`).
    pub fn graph_duplicate_write(reason: impl Into<String>) -> Self {
        Self::GraphDuplicateWrite {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::GraphInvalidPass`] (`ERR_RENDER_GRAPH_INVALID_PASS`).
    pub fn graph_invalid_pass(reason: impl Into<String>) -> Self {
        Self::GraphInvalidPass {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::ReadbackFailed`] (`ERR_RENDER_READBACK_FAILED`).
    pub fn readback_failed(reason: impl Into<String>) -> Self {
        Self::ReadbackFailed {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::BudgetExceeded`] (`ERR_RENDER_BUDGET_EXCEEDED`).
    pub const fn budget_exceeded(metric: &'static str, actual: u64, limit: u64) -> Self {
        Self::BudgetExceeded {
            metric,
            actual,
            limit,
        }
    }

    /// Constructs a [`RenderError::BudgetExceededDetail`] (`ERR_RENDER_BUDGET_EXCEEDED`) with a
    /// descriptive diagnostic message.
    pub fn budget_exceeded_detail(metric: &'static str, detail: impl Into<String>) -> Self {
        Self::BudgetExceededDetail {
            metric,
            detail: detail.into(),
        }
    }

    /// Constructs a [`RenderError::BudgetExceededDetail`] (`ERR_RENDER_BUDGET_EXCEEDED`) for a
    /// floating-point metric whose `actual` value exceeded `limit`.
    pub fn budget_exceeded_f32(metric: &'static str, actual: f32, limit: f32) -> Self {
        Self::BudgetExceededDetail {
            metric,
            detail: format!("actual {actual:.4} > limit {limit:.4}"),
        }
    }

    /// Constructs a [`RenderError::InvalidCamera`] (`ERR_RENDER_INVALID_CAMERA`).
    pub fn invalid_camera(reason: impl Into<String>) -> Self {
        Self::InvalidCamera {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::AssetUpload`] (`ERR_RENDER_ASSET_UPLOAD`).
    pub fn asset_upload(reason: impl Into<String>) -> Self {
        Self::AssetUpload {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::InvalidSkeleton`] (`ERR_RENDER_INVALID_SKELETON`).
    pub fn invalid_skeleton(reason: impl Into<String>) -> Self {
        Self::InvalidSkeleton {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::ShaderCompile`] (`ERR_RENDER_SHADER_COMPILE`).
    pub fn shader_compile(reason: impl Into<String>) -> Self {
        Self::ShaderCompile {
            reason: reason.into(),
        }
    }

    /// Constructs a [`RenderError::Pipeline`] (`ERR_RENDER_PIPELINE`).
    pub fn pipeline(reason: impl Into<String>) -> Self {
        Self::Pipeline {
            reason: reason.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde::de::IntoDeserializer;

    use super::*;

    struct UnitVariantNameCapture;

    #[derive(Debug)]
    struct DummySerError(String);

    impl fmt::Display for DummySerError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for DummySerError {}

    impl serde::ser::Error for DummySerError {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    impl serde::Serializer for UnitVariantNameCapture {
        type Ok = &'static str;
        type Error = DummySerError;
        type SerializeSeq = serde::ser::Impossible<&'static str, DummySerError>;
        type SerializeTuple = serde::ser::Impossible<&'static str, DummySerError>;
        type SerializeTupleStruct = serde::ser::Impossible<&'static str, DummySerError>;
        type SerializeTupleVariant = serde::ser::Impossible<&'static str, DummySerError>;
        type SerializeMap = serde::ser::Impossible<&'static str, DummySerError>;
        type SerializeStruct = serde::ser::Impossible<&'static str, DummySerError>;
        type SerializeStructVariant = serde::ser::Impossible<&'static str, DummySerError>;

        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _variant_index: u32,
            variant: &'static str,
        ) -> Result<Self::Ok, Self::Error> {
            Ok(variant)
        }

        fn serialize_bool(self, _: bool) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_i8(self, _: i8) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_i16(self, _: i16) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_i32(self, _: i32) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_i64(self, _: i64) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_u8(self, _: u8) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_u16(self, _: u16) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_u32(self, _: u32) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_u64(self, _: u64) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_f32(self, _: f32) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_f64(self, _: f64) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_char(self, _: char) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_str(self, _: &str) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<Self::Ok, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleStruct, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleVariant, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeStruct, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeStructVariant, Self::Error> {
            Err(serde::ser::Error::custom("unexpected"))
        }
    }

    #[test]
    fn all_render_error_codes_are_stable_distinct_and_serde_roundtrip() {
        let cases: &[(RenderError, RenderErrorCode, &str)] = &[
            (
                RenderError::invalid_resource_desc("width is zero"),
                RenderErrorCode::ErrRenderInvalidResourceDesc,
                "ERR_RENDER_INVALID_RESOURCE_DESC",
            ),
            (
                RenderError::invalid_alpha("alpha 1.5 outside [0, 1]"),
                RenderErrorCode::ErrRenderInvalidAlpha,
                "ERR_RENDER_INVALID_ALPHA",
            ),
            (
                RenderError::no_adapter("lavapipe unavailable"),
                RenderErrorCode::ErrRenderNoAdapter,
                "ERR_RENDER_NO_ADAPTER",
            ),
            (
                RenderError::device_request("limits unsupported"),
                RenderErrorCode::ErrRenderDeviceRequest,
                "ERR_RENDER_DEVICE_REQUEST",
            ),
            (
                RenderError::surface_config("zero surface extent"),
                RenderErrorCode::ErrRenderSurfaceConfig,
                "ERR_RENDER_SURFACE_CONFIG",
            ),
            (
                RenderError::surface_acquire("timeout"),
                RenderErrorCode::ErrRenderSurfaceAcquire,
                "ERR_RENDER_SURFACE_ACQUIRE",
            ),
            (
                RenderError::graph_cycle("pass_a -> pass_b -> pass_a"),
                RenderErrorCode::ErrRenderGraphCycle,
                "ERR_RENDER_GRAPH_CYCLE",
            ),
            (
                RenderError::graph_invalid_resource("unknown ResourceId(99)"),
                RenderErrorCode::ErrRenderGraphInvalidResource,
                "ERR_RENDER_GRAPH_INVALID_RESOURCE",
            ),
            (
                RenderError::graph_unproduced_read("lighting reads transient depth"),
                RenderErrorCode::ErrRenderGraphUnproducedRead,
                "ERR_RENDER_GRAPH_UNPRODUCED_READ",
            ),
            (
                RenderError::graph_duplicate_write("two writers on hdr_color"),
                RenderErrorCode::ErrRenderGraphDuplicateWrite,
                "ERR_RENDER_GRAPH_DUPLICATE_WRITE",
            ),
            (
                RenderError::graph_invalid_pass("duplicate pass name"),
                RenderErrorCode::ErrRenderGraphInvalidPass,
                "ERR_RENDER_GRAPH_INVALID_PASS",
            ),
            (
                RenderError::readback_failed("buffer map cancelled"),
                RenderErrorCode::ErrRenderReadbackFailed,
                "ERR_RENDER_READBACK_FAILED",
            ),
            (
                RenderError::budget_exceeded("draw_calls", 500, 250),
                RenderErrorCode::ErrRenderBudgetExceeded,
                "ERR_RENDER_BUDGET_EXCEEDED",
            ),
            (
                RenderError::from(tethys_sim::SimError::StaticTopologyMismatch),
                RenderErrorCode::ErrRenderSimError,
                "ERR_RENDER_SIM_ERROR",
            ),
            (
                RenderError::invalid_camera("perspective near <= 0"),
                RenderErrorCode::ErrRenderInvalidCamera,
                "ERR_RENDER_INVALID_CAMERA",
            ),
            (
                RenderError::asset_upload("unsupported KTX2 supercompression"),
                RenderErrorCode::ErrRenderAssetUpload,
                "ERR_RENDER_ASSET_UPLOAD",
            ),
            (
                RenderError::invalid_skeleton("non-uniform bone scale"),
                RenderErrorCode::ErrRenderInvalidSkeleton,
                "ERR_RENDER_INVALID_SKELETON",
            ),
            (
                RenderError::shader_compile("WGSL parse error"),
                RenderErrorCode::ErrRenderShaderCompile,
                "ERR_RENDER_SHADER_COMPILE",
            ),
            (
                RenderError::pipeline("uniform buffer limit exceeded"),
                RenderErrorCode::ErrRenderPipeline,
                "ERR_RENDER_PIPELINE",
            ),
        ];

        let mut seen = BTreeSet::new();
        for (err, expected_enum, expected_str) in cases {
            assert_eq!(err.error_code(), *expected_enum);
            assert_eq!(err.code(), *expected_str);
            assert_eq!(expected_enum.as_str(), *expected_str);
            assert_eq!(RenderErrorCode::as_str(expected_enum), *expected_str);
            assert_eq!(expected_enum.to_string(), *expected_str);
            assert!(
                err.to_string().contains(expected_str),
                "display '{}' did not include code '{}'",
                err,
                expected_str
            );
            assert!(
                seen.insert(*expected_str),
                "duplicate code: {}",
                expected_str
            );

            let serialized = expected_enum
                .serialize(UnitVariantNameCapture)
                .expect("serialize unit variant");
            assert_eq!(serialized, *expected_str);

            let deserializer: serde::de::value::StrDeserializer<'_, serde::de::value::Error> =
                expected_str.into_deserializer();
            let deserialized =
                RenderErrorCode::deserialize(deserializer).expect("deserialize unit variant");
            assert_eq!(deserialized, *expected_enum);
        }
        assert_eq!(seen.len(), 19);
    }

    #[test]
    fn sim_error_converts_via_question_mark() {
        fn fallible_sim() -> RenderResult<()> {
            Err(tethys_sim::SimError::InvalidTransform {
                reason: "non-finite translation",
            })?;
            Ok(())
        }

        let err = fallible_sim().expect_err("expected SimError conversion");
        assert_eq!(err.error_code(), RenderErrorCode::ErrRenderSimError);
        assert_eq!(err.code(), "ERR_RENDER_SIM_ERROR");
    }
}
