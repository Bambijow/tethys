//! Precompiled custom shader model, deterministic reflection/layout compatibility validation,
//! and optional dev/build `Slang-Core` compiler (`#[cfg(feature = "slang-compiler")]`).
//!
//! Runtime types in [`model`] are always compiled (including `standalone-runtime` and
//! `wasm32-unknown-unknown`) with zero compiler-frontend dependencies. Runtime GPU registration
//! and [`crate::pipeline::ForwardPass`] exclusively feed validated `wgpu::ShaderSource::Wgsl`
//! across all targets.

#[cfg(feature = "slang-compiler")]
pub mod cache;
#[cfg(feature = "slang-compiler")]
pub mod compiler;
pub mod model;
#[cfg(feature = "slang-compiler")]
pub mod naga_audit;
#[cfg(feature = "slang-compiler")]
pub mod prelude;
#[cfg(feature = "slang-compiler")]
pub mod scanner;
#[cfg(test)]
mod tests;

#[cfg(feature = "slang-compiler")]
pub use cache::{
    CachedCompileOutcome, SLANG_CACHE_SCHEMA_VERSION, SlangShaderCache, compute_slang_cache_key,
};
#[cfg(all(feature = "slang-compiler", not(target_arch = "wasm32")))]
pub use compiler::{LibSlangCliBackend, discover_slangc_binary};
#[cfg(feature = "slang-compiler")]
pub use compiler::{
    RawSlangCompileOutput, SPIRV_MAGIC, SlangBackendError, SlangCompilerBackend,
    SlangShaderCompiler, parse_slangc_stderr,
};
pub use model::{
    CompiledShaderArtifact, ERR_SHADER_BINDING_INCOMPATIBLE, ERR_SLANG_COMPILE,
    ERR_SLANG_INCLUDE_FORBIDDEN, ERR_SLANG_NON_PORTABLE_WEBGPU, ERR_SLANG_SYNTAX,
    ERR_SLANG_UNSUPPORTED_PROFILE, FORWARD_MESH_MAX_VERTEX_LOCATION, ReflectedBinding,
    ReflectedBindingKind, ReflectedEntryPoint, ReflectedVertexInput, ShaderDiagnostic,
    ShaderDiagnosticSeverity, ShaderPipelineProfile, ShaderReflection, ShaderStageKind,
    WEBGPU_CORE_MAX_BIND_GROUPS, WEBGPU_CORE_MAX_WORKGROUP_INVOCATIONS,
    WEBGPU_CORE_MAX_WORKGROUP_SIZE_X, WEBGPU_CORE_MAX_WORKGROUP_SIZE_Y,
    WEBGPU_CORE_MAX_WORKGROUP_SIZE_Z, validate_reflection_against_pipeline,
};
#[cfg(feature = "slang-compiler")]
pub use naga_audit::{
    NagaAuditReport, audit_and_validate_naga_module, audit_naga_module,
    cross_check_spirv_wgsl_reflection, parse_and_audit_spirv, parse_and_audit_wgsl,
    parse_slang_reflection_json, reconcile_reflections, validate_spirv_webgpu_core,
    validate_wgsl_webgpu_core,
};
#[cfg(feature = "slang-compiler")]
pub use prelude::{
    TETHYS_COMPUTE_SLANG_PRELUDE, TETHYS_CORE_SLANG_PRELUDE, TETHYS_POST_PROCESS_SLANG_PRELUDE,
    compose_slang_core_source, normalize_shader_line_endings, prelude_for_profile,
};
#[cfg(feature = "slang-compiler")]
pub use scanner::scan_slang_core_portability;
