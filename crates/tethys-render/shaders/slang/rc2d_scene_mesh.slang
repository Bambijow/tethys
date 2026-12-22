// Canonical Slang-Core Radiance Cascades 2D Scene Map Mesh Shader (`rc2d_scene_mesh.slang`).
//
// Rasterizes visible 3D occluders and emissive meshes isotropically into the active viewport
// region of the constant-size `Rgba16Float` RC2D scene map:
//   - RGB: linear HDR emissive radiance + optional lit-occluder directional sun bounce
//   - A:   1.0 for opaque/masked occluders and active emissive texels (non-occluding dark texels discard)
//
// Reuses `SharedPipelineLayouts::material_layout` (`@group(1)`) and `mesh_instance_layout`
// (`@group(2)`), with `instance.skin_flags.w` carrying `is_occluder (0u | 1u)`.
// Strictly WebGPU Core (`Capabilities::empty()`) portable.

static const uint MAX_SKIN_JOINTS = 128u;
static const float INV_PI = 0.3183098861837907;

struct Rc2dSceneFrameUniform {
    float4x4 view_proj;
    float4 camera_right;
    float4 camera_up;
    float4 dir_light_dir_bounce;
    float4 dir_light_color_enabled;
    uint4 size_params;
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

[[vk::binding(0, 0)]] ConstantBuffer<Rc2dSceneFrameUniform> rc2d_frame;

[[vk::binding(0, 1)]] ConstantBuffer<MaterialUniform> material;
[[vk::binding(1, 1)]] Texture2D<float4> material_albedo_tex;
[[vk::binding(2, 1)]] Texture2D<float4> material_normal_tex;
[[vk::binding(3, 1)]] Texture2D<float4> material_emissive_tex;
[[vk::binding(4, 1)]] SamplerState material_sampler;

[[vk::binding(0, 2)]] ConstantBuffer<MeshInstanceUniform> instance;
[[vk::binding(1, 2)]] ConstantBuffer<SkinningPaletteUniform> skinning;

struct Rc2dMeshVertexInput {
    [[vk::location(0)]] float3 pos : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float4 tangent : TANGENT;
    [[vk::location(3)]] float2 uv0 : TEXCOORD0;
    [[vk::location(4)]] uint4 joints : BLENDINDICES;
    [[vk::location(5)]] float4 weights : BLENDWEIGHT;
};

struct Rc2dMeshVaryings {
    float4 clip_pos : SV_Position;
    [[vk::location(0)]] float3 geo_normal_ws : TEXCOORD0;
    [[vk::location(1)]] float2 uv : TEXCOORD1;
};

float sanitize_hdr_channel(float v) {
    return (v > 0.0 && v < 65504.0) ? v : ((v >= 65504.0) ? 65504.0 : 0.0);
}

float3 sanitize_hdr(float3 rgb) {
    return float3(
        sanitize_hdr_channel(rgb.r),
        sanitize_hdr_channel(rgb.g),
        sanitize_hdr_channel(rgb.b)
    );
}

float3 safe_normalize_or(float3 v, float3 fallback) {
    float len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * rsqrt(len_sq);
    }
    return fallback;
}

float3 mat4_transform_dir(float4x4 m, float3 v) {
    return mul(m, float4(v, 0.0)).xyz;
}

[shader("vertex")]
Rc2dMeshVaryings vs_rc2d_mesh(Rc2dMeshVertexInput v) {
    float4 model_pos = float4(v.pos, 1.0);
    float3 model_normal = v.normal;

    float w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    if (instance.skin_flags.x != 0u && w_sum > 1e-6) {
        float4 nw = v.weights / w_sum;
        uint base_offset = instance.skin_flags.y;
        uint j0 = min(base_offset + v.joints.x, MAX_SKIN_JOINTS - 1u);
        uint j1 = min(base_offset + v.joints.y, MAX_SKIN_JOINTS - 1u);
        uint j2 = min(base_offset + v.joints.z, MAX_SKIN_JOINTS - 1u);
        uint j3 = min(base_offset + v.joints.w, MAX_SKIN_JOINTS - 1u);

        float4x4 skin_mat = skinning.joints[j0] * nw.x
            + skinning.joints[j1] * nw.y
            + skinning.joints[j2] * nw.z
            + skinning.joints[j3] * nw.w;
        model_pos = mul(skin_mat, model_pos);
        model_normal = mat4_transform_dir(skin_mat, model_normal);
    }

    float4 world_pos4 = mul(instance.model, model_pos);
    float3 normal_ws_raw = instance.normal_mat_col0.xyz * model_normal.x
        + instance.normal_mat_col1.xyz * model_normal.y
        + instance.normal_mat_col2.xyz * model_normal.z;

    Rc2dMeshVaryings out_v;
    out_v.clip_pos = mul(rc2d_frame.view_proj, world_pos4);
    out_v.geo_normal_ws = safe_normalize_or(normal_ws_raw, float3(0.0, 1.0, 0.0));
    out_v.uv = v.uv0;
    return out_v;
}

float4 evaluate_rc2d_mesh_radiance(
    Rc2dMeshVaryings input,
    bool front_facing,
    float4 albedo_tex,
    float3 emissive_tex
) {
    bool is_occluder = instance.skin_flags.w != 0u;
    // `material.toon_params.w` encodes `AlphaMode`: 0.0 = Opaque, 1.0 = Mask, 2.0 = Blend.
    bool is_blend = material.toon_params.w > 1.5;
    float alpha = clamp(albedo_tex.a * material.albedo_color.a, 0.0, 1.0);
    float3 raw_emissive = sanitize_hdr(material.emissive_color_pad.rgb * emissive_tex);
    float3 emissive = sanitize_hdr(is_blend ? (raw_emissive * alpha) : raw_emissive);
    float max_em = max(emissive.r, max(emissive.g, emissive.b));

    if (!is_occluder && max_em <= 1e-4) {
        discard;
    }

    float3 bounce = float3(0.0, 0.0, 0.0);
    float bounce_strength = rc2d_frame.dir_light_dir_bounce.w;
    if (is_occluder && !is_blend && bounce_strength > 1e-5 && rc2d_frame.dir_light_color_enabled.w > 0.5) {
        float3 n = safe_normalize_or(input.geo_normal_ws, float3(0.0, 1.0, 0.0));
        if (!front_facing) {
            n = -n;
        }
        float3 light_dir = safe_normalize_or(-rc2d_frame.dir_light_dir_bounce.xyz, float3(0.0, 1.0, 0.0));
        float ndotl = max(dot(n, light_dir), 0.0);
        float3 albedo = max(albedo_tex.rgb * material.albedo_color.rgb, float3(0.0, 0.0, 0.0));
        bounce = sanitize_hdr(
            albedo * rc2d_frame.dir_light_color_enabled.rgb * (ndotl * bounce_strength * INV_PI)
        );
    }

    return float4(sanitize_hdr(emissive + bounce), 1.0);
}

[shader("fragment")]
float4 fs_rc2d_mesh(
    Rc2dMeshVaryings input,
    bool front_facing : SV_IsFrontFace
) : SV_Target0 {
    float4 albedo_tex = material_albedo_tex.Sample(material_sampler, input.uv);
    float3 emissive_tex = material_emissive_tex.Sample(material_sampler, input.uv).rgb;
    return evaluate_rc2d_mesh_radiance(input, front_facing, albedo_tex, emissive_tex);
}

[shader("fragment")]
float4 fs_rc2d_mesh_mask(
    Rc2dMeshVaryings input,
    bool front_facing : SV_IsFrontFace
) : SV_Target0 {
    float4 albedo_tex = material_albedo_tex.Sample(material_sampler, input.uv);
    float3 emissive_tex = material_emissive_tex.Sample(material_sampler, input.uv).rgb;
    float alpha = albedo_tex.a * material.albedo_color.a;
    if (alpha < material.pbr_params.z) {
        discard;
    }
    return evaluate_rc2d_mesh_radiance(input, front_facing, albedo_tex, emissive_tex);
}
