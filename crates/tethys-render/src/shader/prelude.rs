//! Bundled `Slang-Core` ABI prelude and hermetic `#line 1` source composition.
//!
//! Only compiled when the dev/build `slang-compiler` feature is enabled.

use crate::shader::model::ShaderPipelineProfile;

/// Bundled `Slang-Core` Forward+ ABI prelude (`tethys_core.slang`) matching
/// [`crate::pipeline::SharedPipelineLayouts`] (`@group(0..=2)`) and frozen
/// [`crate::scene::GpuVertex::desc()`] (`[[vk::location(0..=5)]]`).
pub const TETHYS_CORE_SLANG_PRELUDE: &str = r#"// Bundled Tethys Slang-Core Forward+ ABI Prelude (`tethys_core.slang`)
struct FrameUniforms {
    float4x4 view;
    float4x4 proj;
    float4x4 view_proj;
    float4x4 inv_proj;
    float4 camera_pos;
    float4 camera_right;
    float4 camera_up;
    float4 viewport;
    float4 z_params;
    float4 ambient_color_intensity;
    float4 dir_light_dir_intensity;
    float4 dir_light_color_enabled;
    uint4 flags;
    uint4 debug_flags;
};

struct ShadowUniforms {
    float4x4 cascade_view_proj[4];
    float4 cascade_splits;
    float4 shadow_params;
};

struct GpuPunctualLight {
    float4 pos_range;
    float4 color_intensity;
    float4 dir_inner_cos;
    float4 spot_outer_kind;
};

struct ClusterMeta {
    uint offset;
    uint count;
    uint _pad0;
    uint _pad1;
};

struct MaterialUniform {
    float4 albedo_color;
    float4 emissive_color_pad;
    float4 pbr_params;
    float4 toon_params;
    float4 toon_shadow_tint;
    float4 toon_rim_color;
};

struct MeshInstanceUniform {
    float4x4 model;
    float4 normal_mat_col0;
    float4 normal_mat_col1;
    float4 normal_mat_col2;
    uint4 skin_flags;
};

struct SkinningPaletteUniform {
    float4x4 joints[128];
};

struct TethysVertexInput {
    [[vk::location(0)]] float3 pos : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float4 tangent : TANGENT;
    [[vk::location(3)]] float2 uv0 : TEXCOORD0;
    [[vk::location(4)]] uint4 joints : BLENDINDICES;
    [[vk::location(5)]] float4 weights : BLENDWEIGHT;
};

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> frame;
[[vk::binding(1, 0)]] ConstantBuffer<ShadowUniforms> shadows;
[[vk::binding(2, 0)]] StructuredBuffer<GpuPunctualLight> punctual_lights;
[[vk::binding(3, 0)]] StructuredBuffer<ClusterMeta> cluster_meta;
[[vk::binding(4, 0)]] StructuredBuffer<uint> cluster_light_indices;
[[vk::binding(5, 0)]] DepthTexture2DArray shadow_map_array;
[[vk::binding(6, 0)]] SamplerComparisonState shadow_sampler;

[[vk::binding(0, 1)]] ConstantBuffer<MaterialUniform> material;
[[vk::binding(1, 1)]] Texture2D material_albedo_tex;
[[vk::binding(2, 1)]] Texture2D material_normal_tex;
[[vk::binding(3, 1)]] Texture2D material_emissive_tex;
[[vk::binding(4, 1)]] SamplerState material_sampler;

[[vk::binding(0, 2)]] ConstantBuffer<MeshInstanceUniform> instance;
[[vk::binding(1, 2)]] ConstantBuffer<SkinningPaletteUniform> skinning;

float tethys_sample_shadow_cmp(float2 uv, int layer, float depth_ref) {
    return shadow_map_array.SampleCmpLevelZero(shadow_sampler, float3(uv, float(layer)), depth_ref);
}
"#;

/// Bundled `Slang-Core` post-process prelude matching `SharedPipelineLayouts::tonemap_layout`.
pub const TETHYS_POST_PROCESS_SLANG_PRELUDE: &str = r#"// Bundled Tethys Slang-Core PostProcess ABI Prelude
struct TonemapUniform {
    uint is_pure_2d;
    uint output_needs_srgb_encode;
    float exposure;
    uint debug_view;
};

[[vk::binding(0, 0)]] ConstantBuffer<TonemapUniform> tonemap;
[[vk::binding(1, 0)]] Texture2D hdr_color_tex;
[[vk::binding(2, 0)]] SamplerState hdr_color_sampler;
"#;

/// Minimal `Slang-Core` compute prelude (no graphics-only `@group` bindings).
pub const TETHYS_COMPUTE_SLANG_PRELUDE: &str = "// Bundled Tethys Slang-Core Compute Prelude\n";

/// Returns the canonical bundled prelude string injected for `profile`.
#[inline]
pub const fn prelude_for_profile(profile: ShaderPipelineProfile) -> &'static str {
    match profile {
        ShaderPipelineProfile::ForwardMesh => TETHYS_CORE_SLANG_PRELUDE,
        ShaderPipelineProfile::PostProcess => TETHYS_POST_PROCESS_SLANG_PRELUDE,
        ShaderPipelineProfile::Compute => TETHYS_COMPUTE_SLANG_PRELUDE,
    }
}

/// Normalizes CRLF (`\r\n`) and standalone CR (`\r`) line endings to LF (`\n`), preserving exact
/// 1:1 line counts across Windows, macOS, and Linux authoring environments.
pub fn normalize_shader_line_endings(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut chars = source.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(ch);
        }
    }
    out
}

/// Escapes `path` for safe inclusion inside a C/HLSL/Slang `#line 1 "<path>"` directive.
fn escape_line_directive_path(path: &str) -> String {
    let mut escaped = String::with_capacity(path.len());
    for ch in path.chars() {
        match ch {
            '\\' => escaped.push('/'),
            '"' => escaped.push_str("\\\""),
            '\r' | '\n' => {}
            other => escaped.push(other),
        }
    }
    escaped
}

/// Composes the bundled profile prelude, an exact `#line 1 "<canonical_path>"` reset directive,
/// and the LF-normalized `user_source` so `slangc` always reports exact 1-based user line numbers.
pub fn compose_slang_core_source(
    canonical_path: &str,
    user_source: &str,
    profile: ShaderPipelineProfile,
) -> String {
    let prelude = prelude_for_profile(profile);
    let normalized = normalize_shader_line_endings(user_source);
    let escaped_path = escape_line_directive_path(canonical_path);
    format!("{prelude}\n#line 1 \"{escaped_path}\"\n{normalized}")
}
