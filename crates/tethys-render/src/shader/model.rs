//! Runtime precompiled shader artifact, deterministic reflection model, and
//! [`crate::pipeline::SharedPipelineLayouts`] binding compatibility validation.
//!
//! Always compiled across all targets and feature sets (including `standalone-runtime` and
//! `wasm32-unknown-unknown`) with zero compiler-frontend dependencies.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::pipeline::uniforms::{
    FrameUniforms, MaterialUniform, MeshInstanceUniform, ShadowUniforms, SkinningPaletteUniform,
    TonemapUniform,
};
use crate::presentation::AlphaMode;

/// Stable diagnostic code emitted when shader reflection violates `SharedPipelineLayouts` or
/// WebGPU core binding/stage/workgroup constraints.
pub const ERR_SHADER_BINDING_INCOMPATIBLE: &str = "ERR_SHADER_BINDING_INCOMPATIBLE";

/// Stable diagnostic code emitted when user `Slang-Core` source contains forbidden `#include` or
/// `import` directives.
pub const ERR_SLANG_INCLUDE_FORBIDDEN: &str = "ERR_SLANG_INCLUDE_FORBIDDEN";

/// Stable diagnostic code emitted when user `Slang-Core` source uses unsupported shader profile
/// constructs (such as `Slang-RT` ray-tracing intrinsics or stages).
pub const ERR_SLANG_UNSUPPORTED_PROFILE: &str = "ERR_SLANG_UNSUPPORTED_PROFILE";

/// Stable diagnostic code emitted when user `Slang-Core` source or lowered IR uses non-portable
/// constructs outside WebGPU Core (`f64`, push constants, subgroups, unsized arrays, etc.).
pub const ERR_SLANG_NON_PORTABLE_WEBGPU: &str = "ERR_SLANG_NON_PORTABLE_WEBGPU";

/// Stable diagnostic code emitted when `slangc` reports a syntax or semantic error.
pub const ERR_SLANG_SYNTAX: &str = "ERR_SLANG_SYNTAX";

/// Stable diagnostic code emitted for general `slangc` invocation, I/O, or lowered-IR validation failures.
pub const ERR_SLANG_COMPILE: &str = "ERR_SLANG_COMPILE";

/// Maximum WebGPU Core bind group count (`@group(0)..=@group(3)`).
pub const WEBGPU_CORE_MAX_BIND_GROUPS: u32 = 4;

/// Maximum vertex attribute location supported by frozen `GpuVertex::desc()` (`@location(0)..=@location(5)`).
pub const FORWARD_MESH_MAX_VERTEX_LOCATION: u32 = 5;

/// Maximum WebGPU Core compute workgroup X dimension (`256`).
pub const WEBGPU_CORE_MAX_WORKGROUP_SIZE_X: u32 = 256;

/// Maximum WebGPU Core compute workgroup Y dimension (`256`).
pub const WEBGPU_CORE_MAX_WORKGROUP_SIZE_Y: u32 = 256;

/// Maximum WebGPU Core compute workgroup Z dimension (`64`).
pub const WEBGPU_CORE_MAX_WORKGROUP_SIZE_Z: u32 = 64;

/// Maximum WebGPU Core compute invocations per workgroup (`256`).
pub const WEBGPU_CORE_MAX_WORKGROUP_INVOCATIONS: u32 = 256;

/// Target pipeline profile governing entry-point stage rules and `@group/@binding` layout contracts.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ShaderPipelineProfile {
    /// 3D Clustered Forward+ mesh surface pipeline (`@group(0..=2)`, `GpuVertex::desc()`).
    #[default]
    ForwardMesh,
    /// Portable WebGPU Core compute pipeline (`@group(0..=3)`).
    Compute,
    /// Full-screen post-process / tonemap pipeline (`@group(0)` bindings `0..=2`).
    PostProcess,
}

impl ShaderPipelineProfile {
    /// Returns the canonical `snake_case` profile identifier used in cache keys and diagnostics.
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::ForwardMesh => "forward_mesh",
            Self::Compute => "compute",
            Self::PostProcess => "post_process",
        }
    }
}

/// WebGPU Core programmable shader stage classification.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShaderStageKind {
    /// Vertex shader entry point.
    Vertex,
    /// Fragment shader entry point.
    Fragment,
    /// Compute shader entry point.
    Compute,
}

impl ShaderStageKind {
    /// Returns the canonical `snake_case` stage name.
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
        }
    }
}

/// Reflected GPU resource binding classification matching `SharedPipelineLayouts`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReflectedBindingKind {
    /// Uniform buffer (`var<uniform>` / `ConstantBuffer<T>`).
    UniformBuffer,
    /// Read-only storage buffer (`var<storage, read>` / `StructuredBuffer<T>`).
    StorageBufferReadOnly,
    /// Read-write storage buffer (`var<storage, read_write>` / `RWStructuredBuffer<T>`).
    StorageBufferReadWrite,
    /// Sampled 2D float texture (`texture_2d<f32>` / `Texture2D`).
    Texture2D,
    /// Depth 2D array texture (`texture_depth_2d_array` / `Texture2DArray`).
    TextureDepth2DArray,
    /// Filtering sampler (`sampler` / `SamplerState`).
    SamplerFiltering,
    /// Comparison sampler (`sampler_comparison` / `SamplerComparisonState`).
    SamplerComparison,
}

impl ReflectedBindingKind {
    /// Returns a human-readable binding kind label for diagnostics.
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::UniformBuffer => "uniform_buffer",
            Self::StorageBufferReadOnly => "storage_buffer_read_only",
            Self::StorageBufferReadWrite => "storage_buffer_read_write",
            Self::Texture2D => "texture_2d",
            Self::TextureDepth2DArray => "texture_depth_2d_array",
            Self::SamplerFiltering => "sampler_filtering",
            Self::SamplerComparison => "sampler_comparison",
        }
    }
}

/// Single reflected `@group(g) @binding(b)` resource declaration.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct ReflectedBinding {
    /// Bind group index (`0..4`).
    pub group: u32,
    /// Binding slot index within `group`.
    pub binding: u32,
    /// Declared resource symbol name.
    pub name: String,
    /// Reflected resource binding kind.
    pub kind: ReflectedBindingKind,
    /// Minimum buffer binding byte size when statically known (e.g. uniform struct size).
    pub min_binding_size: Option<u64>,
    /// Sorted list of shader stages referencing this binding.
    pub visibility: Vec<ShaderStageKind>,
}

/// Reflected programmable shader entry point.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct ReflectedEntryPoint {
    /// Entry-point function identifier.
    pub name: String,
    /// Programmable stage (`Vertex`, `Fragment`, or `Compute`).
    pub stage: ShaderStageKind,
    /// Compute workgroup dimensions `[x, y, z]` (`Some` for `Compute`, `None` for graphics stages).
    pub workgroup_size: Option<[u32; 3]>,
}

/// Reflected vertex shader input attribute (`@location(n)`).
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct ReflectedVertexInput {
    /// Vertex attribute shader location index.
    pub location: u32,
    /// Declared attribute or parameter name.
    pub name: String,
}

/// Deterministic, JSON-serializable reflection summary of a compiled shader module.
#[derive(Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct ShaderReflection {
    /// Deterministically sorted entry points declared in the shader module.
    pub entry_points: Vec<ReflectedEntryPoint>,
    /// Deterministically sorted `@group/@binding` resource declarations.
    pub bindings: Vec<ReflectedBinding>,
    /// Deterministically sorted vertex input attributes (`@location(n)`).
    pub vertex_inputs: Vec<ReflectedVertexInput>,
}

impl ShaderReflection {
    /// Sorts and deduplicates all reflection vectors in-place for cross-platform determinism.
    pub fn canonicalize(&mut self) {
        self.entry_points
            .sort_by(|a, b| a.stage.cmp(&b.stage).then_with(|| a.name.cmp(&b.name)));
        self.entry_points.dedup();

        for binding in &mut self.bindings {
            binding.visibility.sort();
            binding.visibility.dedup();
        }
        self.bindings.sort_by(|a, b| {
            a.group
                .cmp(&b.group)
                .then_with(|| a.binding.cmp(&b.binding))
                .then_with(|| a.name.cmp(&b.name))
        });

        self.vertex_inputs.sort_by(|a, b| {
            a.location
                .cmp(&b.location)
                .then_with(|| a.name.cmp(&b.name))
        });
        self.vertex_inputs.dedup();
    }

    /// Resolves the preferred Forward+ vertex entry point name (`vs_forward_mesh`, then `vs_main`,
    /// then the first reflected `Vertex` entry point).
    pub fn resolve_forward_vertex_entry(&self) -> Option<&str> {
        const PREFERRED: &[&str] = &["vs_forward_mesh", "vs_main"];
        for name in PREFERRED {
            if let Some(ep) = self
                .entry_points
                .iter()
                .find(|ep| ep.stage == ShaderStageKind::Vertex && ep.name == *name)
            {
                return Some(ep.name.as_str());
            }
        }
        self.entry_points
            .iter()
            .find(|ep| ep.stage == ShaderStageKind::Vertex)
            .map(|ep| ep.name.as_str())
    }

    /// Resolves the preferred Forward+ fragment entry point name for `alpha_mode`, falling back
    /// through `fs_forward_{opaque|mask|blend}`, `fs_forward_mesh[_mask]`, `fs_main`, and the
    /// first reflected `Fragment` entry point.
    pub fn resolve_forward_fragment_entry(&self, alpha_mode: AlphaMode) -> Option<&str> {
        let preferred: &[&str] = match alpha_mode {
            AlphaMode::Opaque => &["fs_forward_opaque", "fs_forward_mesh", "fs_main"],
            AlphaMode::Mask { .. } => &[
                "fs_forward_mask",
                "fs_forward_mesh_mask",
                "fs_forward_opaque",
                "fs_forward_mesh",
                "fs_main",
            ],
            AlphaMode::Blend => &[
                "fs_forward_blend",
                "fs_forward_opaque",
                "fs_forward_mesh",
                "fs_main",
            ],
        };
        for name in preferred {
            if let Some(ep) = self
                .entry_points
                .iter()
                .find(|ep| ep.stage == ShaderStageKind::Fragment && ep.name == *name)
            {
                return Some(ep.name.as_str());
            }
        }
        self.entry_points
            .iter()
            .find(|ep| ep.stage == ShaderStageKind::Fragment)
            .map(|ep| ep.name.as_str())
    }

    /// Returns all unique resolved Forward+ fragment entry point names across `Opaque`, `Mask`,
    /// and `Blend` alpha modes in deterministic order.
    pub fn distinct_forward_fragment_entries(&self) -> Vec<&str> {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut ordered = Vec::new();
        for mode in [
            AlphaMode::Opaque,
            AlphaMode::Mask { cutoff: 0.5 },
            AlphaMode::Blend,
        ] {
            if let Some(name) = self.resolve_forward_fragment_entry(mode)
                && seen.insert(name)
            {
                ordered.push(name);
            }
        }
        ordered
    }
}

/// Severity level for a structured [`ShaderDiagnostic`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShaderDiagnosticSeverity {
    /// Fatal diagnostic blocking compilation or hot-reload staging.
    Error,
    /// Non-fatal advisory diagnostic.
    Warning,
}

/// Structured machine-readable shader compilation, portability, or reflection diagnostic.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct ShaderDiagnostic {
    /// Stable `ERR_*` machine-readable diagnostic code.
    pub code: String,
    /// Diagnostic severity (`error` or `warning`).
    pub severity: ShaderDiagnosticSeverity,
    /// Canonical source file path associated with the diagnostic.
    pub file: String,
    /// Exact 1-based user source line number when available.
    pub line: Option<u32>,
    /// Human-readable description of the issue.
    pub message: String,
    /// Optional actionable remediation hint.
    pub hint: Option<String>,
}

impl ShaderDiagnostic {
    /// Constructs an error [`ShaderDiagnostic`].
    pub fn error(
        code: impl Into<String>,
        file: impl Into<String>,
        line: Option<u32>,
        message: impl Into<String>,
        hint: Option<String>,
    ) -> Self {
        Self {
            code: code.into(),
            severity: ShaderDiagnosticSeverity::Error,
            file: file.into(),
            line,
            message: message.into(),
            hint,
        }
    }

    /// Constructs a warning [`ShaderDiagnostic`].
    pub fn warning(
        code: impl Into<String>,
        file: impl Into<String>,
        line: Option<u32>,
        message: impl Into<String>,
        hint: Option<String>,
    ) -> Self {
        Self {
            code: code.into(),
            severity: ShaderDiagnosticSeverity::Warning,
            file: file.into(),
            line,
            message: message.into(),
            hint,
        }
    }
}

/// Precompiled shader artifact carrying validated WGSL, passive offline SPIR-V bytes, and
/// deterministic reflection metadata.
///
/// # Single Safe Runtime IR Contract
/// `spirv` is retained strictly as passive offline/metadata artifact bytes. Runtime GPU
/// registration and [`crate::pipeline::ForwardPass`] NEVER upload SPIR-V to `wgpu` and ALWAYS
/// feed validated `wgpu::ShaderSource::Wgsl` across both native and `wasm32` targets.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CompiledShaderArtifact {
    /// Canonical project-relative shader path (e.g. `"shaders/water.slang"`).
    pub path: String,
    /// Deterministic BLAKE3 content hash of the normalized user shader source.
    pub content_hash: String,
    /// Target pipeline profile (`ForwardMesh`, `Compute`, or `PostProcess`).
    pub profile: ShaderPipelineProfile,
    /// Passive compiled SPIR-V binary words (offline/metadata artifact only; never uploaded to `wgpu`).
    pub spirv: Vec<u32>,
    /// Validated WebGPU Core WGSL source fed to `wgpu::ShaderSource::Wgsl` on all targets.
    pub wgsl: String,
    /// Deterministic shader reflection summary.
    pub reflection: ShaderReflection,
}

#[derive(Copy, Clone, Debug)]
struct ExpectedBindingSlot {
    kind: ReflectedBindingKind,
    max_uniform_bytes: Option<u64>,
    description: &'static str,
}

fn expected_forward_mesh_slot(group: u32, binding: u32) -> Option<ExpectedBindingSlot> {
    match (group, binding) {
        (0, 0) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::UniformBuffer,
            max_uniform_bytes: Some(core::mem::size_of::<FrameUniforms>() as u64),
            description: "FrameUniforms (<= 416 B)",
        }),
        (0, 1) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::UniformBuffer,
            max_uniform_bytes: Some(core::mem::size_of::<ShadowUniforms>() as u64),
            description: "ShadowUniforms (<= 288 B)",
        }),
        (0, 2) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::StorageBufferReadOnly,
            max_uniform_bytes: None,
            description: "punctual_lights (read-only storage buffer)",
        }),
        (0, 3) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::StorageBufferReadOnly,
            max_uniform_bytes: None,
            description: "cluster_meta (read-only storage buffer)",
        }),
        (0, 4) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::StorageBufferReadOnly,
            max_uniform_bytes: None,
            description: "cluster_light_indices (read-only storage buffer)",
        }),
        (0, 5) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::TextureDepth2DArray,
            max_uniform_bytes: None,
            description: "shadow_map_array (texture_depth_2d_array)",
        }),
        (0, 6) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::SamplerComparison,
            max_uniform_bytes: None,
            description: "shadow_sampler (sampler_comparison)",
        }),
        (1, 0) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::UniformBuffer,
            max_uniform_bytes: Some(core::mem::size_of::<MaterialUniform>() as u64),
            description: "MaterialUniform (<= 96 B)",
        }),
        (1, 1) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::Texture2D,
            max_uniform_bytes: None,
            description: "material_albedo_tex (texture_2d<f32>)",
        }),
        (1, 2) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::Texture2D,
            max_uniform_bytes: None,
            description: "material_normal_tex (texture_2d<f32>)",
        }),
        (1, 3) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::Texture2D,
            max_uniform_bytes: None,
            description: "material_emissive_tex (texture_2d<f32>)",
        }),
        (1, 4) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::SamplerFiltering,
            max_uniform_bytes: None,
            description: "material_sampler (filtering sampler)",
        }),
        (2, 0) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::UniformBuffer,
            max_uniform_bytes: Some(core::mem::size_of::<MeshInstanceUniform>() as u64),
            description: "MeshInstanceUniform (<= 128 B)",
        }),
        (2, 1) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::UniformBuffer,
            max_uniform_bytes: Some(core::mem::size_of::<SkinningPaletteUniform>() as u64),
            description: "SkinningPaletteUniform (<= 8192 B)",
        }),
        _ => None,
    }
}

fn expected_post_process_slot(group: u32, binding: u32) -> Option<ExpectedBindingSlot> {
    match (group, binding) {
        (0, 0) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::UniformBuffer,
            max_uniform_bytes: Some(core::mem::size_of::<TonemapUniform>() as u64),
            description: "TonemapUniform (<= 16 B)",
        }),
        (0, 1) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::Texture2D,
            max_uniform_bytes: None,
            description: "hdr_color_tex (texture_2d<f32>)",
        }),
        (0, 2) => Some(ExpectedBindingSlot {
            kind: ReflectedBindingKind::SamplerFiltering,
            max_uniform_bytes: None,
            description: "hdr_color_sampler (filtering sampler)",
        }),
        _ => None,
    }
}

/// Validates reflected entry points, vertex input locations, compute workgroup bounds, and
/// `@group/@binding` slots against `SharedPipelineLayouts` and WebGPU Core limits.
///
/// Returns an empty vector when `reflection` is fully compatible with `profile`.
pub fn validate_reflection_against_pipeline(
    path: &str,
    reflection: &ShaderReflection,
    profile: ShaderPipelineProfile,
    _material_slots: Option<&BTreeMap<String, String>>,
) -> Vec<ShaderDiagnostic> {
    let mut diagnostics = Vec::new();

    let has_vertex = reflection
        .entry_points
        .iter()
        .any(|ep| ep.stage == ShaderStageKind::Vertex);
    let has_fragment = reflection
        .entry_points
        .iter()
        .any(|ep| ep.stage == ShaderStageKind::Fragment);
    let has_compute = reflection
        .entry_points
        .iter()
        .any(|ep| ep.stage == ShaderStageKind::Compute);

    match profile {
        ShaderPipelineProfile::ForwardMesh | ShaderPipelineProfile::PostProcess => {
            if !has_vertex {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SHADER_BINDING_INCOMPATIBLE,
                    path,
                    None,
                    format!(
                        "{} shader is missing a required Vertex entry point",
                        profile.as_str()
                    ),
                    Some(
                        "Declare a vertex entry point (e.g. `vs_forward_mesh` or `vs_main`)."
                            .to_owned(),
                    ),
                ));
            }
            if !has_fragment {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SHADER_BINDING_INCOMPATIBLE,
                    path,
                    None,
                    format!(
                        "{} shader is missing a required Fragment entry point",
                        profile.as_str()
                    ),
                    Some(
                        "Declare a fragment entry point (e.g. `fs_forward_opaque`, `fs_forward_mesh`, or `fs_main`)."
                            .to_owned(),
                    ),
                ));
            }
            if has_compute {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SHADER_BINDING_INCOMPATIBLE,
                    path,
                    None,
                    format!(
                        "{} shader must not declare a Compute entry point",
                        profile.as_str()
                    ),
                    Some(
                        "Compile compute shaders with `ShaderPipelineProfile::Compute`.".to_owned(),
                    ),
                ));
            }
        }
        ShaderPipelineProfile::Compute => {
            if !has_compute {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SHADER_BINDING_INCOMPATIBLE,
                    path,
                    None,
                    "compute shader is missing a required Compute entry point",
                    Some("Declare a compute entry point with `[numthreads(x, y, z)]` / `@workgroup_size(x, y, z)`.".to_owned()),
                ));
            }
            if has_vertex || has_fragment {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SHADER_BINDING_INCOMPATIBLE,
                    path,
                    None,
                    "compute shader must not declare Vertex or Fragment entry points",
                    Some(
                        "Separate graphics and compute entry points into distinct shader profiles."
                            .to_owned(),
                    ),
                ));
            }
            for ep in &reflection.entry_points {
                if ep.stage == ShaderStageKind::Compute
                    && let Some([x, y, z]) = ep.workgroup_size
                {
                    let total = u64::from(x)
                        .saturating_mul(u64::from(y))
                        .saturating_mul(u64::from(z));
                    if x == 0
                        || y == 0
                        || z == 0
                        || x > WEBGPU_CORE_MAX_WORKGROUP_SIZE_X
                        || y > WEBGPU_CORE_MAX_WORKGROUP_SIZE_Y
                        || z > WEBGPU_CORE_MAX_WORKGROUP_SIZE_Z
                        || total > u64::from(WEBGPU_CORE_MAX_WORKGROUP_INVOCATIONS)
                    {
                        diagnostics.push(ShaderDiagnostic::error(
                            ERR_SHADER_BINDING_INCOMPATIBLE,
                            path,
                            None,
                            format!(
                                "compute entry point '{}' workgroup size [{x}, {y}, {z}] (total {total}) violates WebGPU Core limits (x <= 256, y <= 256, z <= 64, x*y*z <= 256)",
                                ep.name
                            ),
                            Some(
                                "Reduce `[numthreads]` / `@workgroup_size` so `x <= 256`, `y <= 256`, `z <= 64`, and `x * y * z <= 256`."
                                    .to_owned(),
                            ),
                        ));
                    }
                }
            }
        }
    }

    if profile == ShaderPipelineProfile::ForwardMesh {
        for input in &reflection.vertex_inputs {
            if input.location > FORWARD_MESH_MAX_VERTEX_LOCATION {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SHADER_BINDING_INCOMPATIBLE,
                    path,
                    None,
                    format!(
                        "vertex input '{}' uses @location({}) outside frozen GpuVertex::desc() range 0..={FORWARD_MESH_MAX_VERTEX_LOCATION}",
                        input.name, input.location
                    ),
                    Some(
                        "Use only GpuVertex locations 0=pos, 1=normal, 2=tangent, 3=uv0, 4=joints, 5=weights."
                            .to_owned(),
                    ),
                ));
            }
        }
    }

    let mut seen_slots: BTreeMap<(u32, u32), ReflectedBindingKind> = BTreeMap::new();
    for binding in &reflection.bindings {
        if let Some(&prev_kind) = seen_slots.get(&(binding.group, binding.binding)) {
            if prev_kind != binding.kind {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SHADER_BINDING_INCOMPATIBLE,
                    path,
                    None,
                    format!(
                        "conflicting resource kinds at @group({}) @binding({}): '{}' ({}) vs earlier {}",
                        binding.group,
                        binding.binding,
                        binding.name,
                        binding.kind.as_str(),
                        prev_kind.as_str()
                    ),
                    Some("Ensure each (@group, @binding) slot has a single consistent resource type.".to_owned()),
                ));
            }
        } else {
            seen_slots.insert((binding.group, binding.binding), binding.kind);
        }

        if binding.group >= WEBGPU_CORE_MAX_BIND_GROUPS {
            diagnostics.push(ShaderDiagnostic::error(
                ERR_SHADER_BINDING_INCOMPATIBLE,
                path,
                None,
                format!(
                    "binding '{}' uses @group({}) which exceeds WebGPU Core maxBindGroups ({WEBGPU_CORE_MAX_BIND_GROUPS})",
                    binding.name, binding.group
                ),
                Some("WebGPU Core allows bind groups 0..=3 only.".to_owned()),
            ));
            continue;
        }

        match profile {
            ShaderPipelineProfile::ForwardMesh => {
                if binding.group > 2 {
                    diagnostics.push(ShaderDiagnostic::error(
                        ERR_SHADER_BINDING_INCOMPATIBLE,
                        path,
                        None,
                        format!(
                            "forward_mesh binding '{}' uses unsupported @group({}) (only groups 0..=2 exist in SharedPipelineLayouts)",
                            binding.name, binding.group
                        ),
                        Some(
                            "Bind frame/lighting in @group(0), material in @group(1), and mesh/skinning in @group(2)."
                                .to_owned(),
                        ),
                    ));
                    continue;
                }
                let Some(expected) = expected_forward_mesh_slot(binding.group, binding.binding)
                else {
                    diagnostics.push(ShaderDiagnostic::error(
                        ERR_SHADER_BINDING_INCOMPATIBLE,
                        path,
                        None,
                        format!(
                            "forward_mesh binding '{}' targets unknown slot @group({}) @binding({}) not present in SharedPipelineLayouts",
                            binding.name, binding.group, binding.binding
                        ),
                        Some(
                            "Valid ForwardMesh slots: group 0 bindings 0..=6, group 1 bindings 0..=4, group 2 bindings 0..=1."
                                .to_owned(),
                        ),
                    ));
                    continue;
                };
                validate_expected_slot(path, binding, expected, &mut diagnostics);
            }
            ShaderPipelineProfile::PostProcess => {
                let Some(expected) = expected_post_process_slot(binding.group, binding.binding)
                else {
                    diagnostics.push(ShaderDiagnostic::error(
                        ERR_SHADER_BINDING_INCOMPATIBLE,
                        path,
                        None,
                        format!(
                            "post_process binding '{}' targets unknown slot @group({}) @binding({}) not present in tonemap_layout",
                            binding.name, binding.group, binding.binding
                        ),
                        Some(
                            "Valid PostProcess slots: group 0 binding 0 (TonemapUniform), 1 (hdr_color_tex), 2 (hdr_color_sampler)."
                                .to_owned(),
                        ),
                    ));
                    continue;
                };
                validate_expected_slot(path, binding, expected, &mut diagnostics);
            }
            ShaderPipelineProfile::Compute => {
                // Groups 0..=3 are all permitted for general portable compute shaders.
            }
        }
    }

    diagnostics
}

fn validate_expected_slot(
    path: &str,
    binding: &ReflectedBinding,
    expected: ExpectedBindingSlot,
    diagnostics: &mut Vec<ShaderDiagnostic>,
) {
    if binding.kind != expected.kind {
        diagnostics.push(ShaderDiagnostic::error(
            ERR_SHADER_BINDING_INCOMPATIBLE,
            path,
            None,
            format!(
                "binding '{}' at @group({}) @binding({}) has kind '{}', expected '{}' ({})",
                binding.name,
                binding.group,
                binding.binding,
                binding.kind.as_str(),
                expected.kind.as_str(),
                expected.description
            ),
            Some(format!(
                "Match SharedPipelineLayouts slot @group({}) @binding({}): {}.",
                binding.group, binding.binding, expected.description
            )),
        ));
    }
    if let (Some(max_bytes), Some(actual_bytes)) =
        (expected.max_uniform_bytes, binding.min_binding_size)
        && actual_bytes > max_bytes
    {
        diagnostics.push(ShaderDiagnostic::error(
            ERR_SHADER_BINDING_INCOMPATIBLE,
            path,
            None,
            format!(
                "uniform buffer '{}' at @group({}) @binding({}) has size {} B exceeding SharedPipelineLayouts limit {} B ({})",
                binding.name,
                binding.group,
                binding.binding,
                actual_bytes,
                max_bytes,
                expected.description
            ),
            Some(format!(
                "Keep the uniform struct at @group({}) @binding({}) within {} bytes.",
                binding.group, binding.binding, max_bytes
            )),
        ));
    }
}
