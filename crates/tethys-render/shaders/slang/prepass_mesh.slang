// Canonical Slang-Core 3D Mesh Prepass Shader (`prepass_mesh.slang`).
//
// Outputs:
//   - Hardware `Depth32Float` depth (`SV_Position`, bit-identical to `forward_plus.wgsl`)
//   - `@location(0)` 16-bit octahedral world-space shading normal (`Rg16Float`, `[-1, 1]`)
//   - `@location(1)` 3D unjittered motion vectors (`Rgba16Float`: `xy = prev_uv - curr_uv`,
//     `z = prev_view_z - curr_view_z`, `w = 1.0`)
//   - `@location(2)` 8-bit reactive mask (`R8Unorm`)
//
// Also provides `fs_prepass_mesh_reactive_vfx` for transparent (`AlphaMode::Blend`) VFX meshes
// writing strictly to the reactive mask with `depth_write_enabled = false` and `BlendOperation::Max`.

static const uint MAX_SKIN_JOINTS = 128u;
static const float FLAT_UNORM8_MID = 0.5019607843137255;

struct PrepassFrameUniforms {
    float4x4 curr_view;
    float4x4 curr_view_proj_jittered;
    float4x4 curr_view_proj_unjittered;
    float4x4 prev_view;
    float4x4 prev_view_proj_unjittered;
    float4 camera_right;
    float4 camera_up;
    float4 prev_camera_right;
    float4 prev_camera_up;
    float4 viewport;
    float4 upscale_params;
};

struct MaterialUniform {
    float4 albedo_color;
    float4 emissive_color_pad;
    float4 pbr_params;
    float4 toon_params;
    float4 toon_shadow_tint;
    float4 toon_rim_color;
};

struct PrepassMeshInstanceUniform {
    float4x4 curr_model;
    float4x4 prev_model;
    float4 normal_mat_col0;
    float4 normal_mat_col1;
    float4 normal_mat_col2;
    uint4 skin_flags;
};

struct SkinningPaletteUniform {
    float4x4 joints[128];
};

[[vk::binding(0, 0)]] ConstantBuffer<PrepassFrameUniforms> prepass_frame;

[[vk::binding(0, 1)]] ConstantBuffer<MaterialUniform> material;
[[vk::binding(1, 1)]] Texture2D<float4> material_albedo_tex;
[[vk::binding(2, 1)]] Texture2D<float4> material_normal_tex;
[[vk::binding(3, 1)]] Texture2D<float4> material_emissive_tex;
[[vk::binding(4, 1)]] SamplerState material_sampler;

[[vk::binding(0, 2)]] ConstantBuffer<PrepassMeshInstanceUniform> instance;
[[vk::binding(1, 2)]] ConstantBuffer<SkinningPaletteUniform> curr_skinning;
[[vk::binding(2, 2)]] ConstantBuffer<SkinningPaletteUniform> prev_skinning;

struct PrepassVertexInput {
    [[vk::location(0)]] float3 pos : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float4 tangent : TANGENT;
    [[vk::location(3)]] float2 uv0 : TEXCOORD0;
    [[vk::location(4)]] uint4 joints : BLENDINDICES;
    [[vk::location(5)]] float4 weights : BLENDWEIGHT;
};

struct PrepassMeshVaryings {
    float4 clip_pos : SV_Position;
    [[vk::location(0)]] float4 curr_unjittered_clip : TEXCOORD0;
    [[vk::location(1)]] float4 prev_unjittered_clip : TEXCOORD1;
    [[vk::location(2)]] float2 curr_prev_view_z : TEXCOORD2;
    [[vk::location(3)]] float3 geo_normal_ws : TEXCOORD3;
    [[vk::location(4)]] float4 tangent_ws : TEXCOORD4;
    [[vk::location(5)]] float2 uv : TEXCOORD5;
    [[vk::location(6)]] float reactive : TEXCOORD6;
};

struct PrepassTargets {
    float2 oct_normal : SV_Target0;
    float4 motion_vector : SV_Target1;
    float reactive_mask : SV_Target2;
};

float3 safe_normalize_or(float3 v, float3 fallback) {
    float len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * rsqrt(len_sq);
    }
    return fallback;
}

float3 reorthogonalize_tangent(float3 normal_ws, float3 tangent_ws) {
    float3 ortho = tangent_ws - normal_ws * dot(normal_ws, tangent_ws);
    float len_sq = dot(ortho, ortho);
    if (len_sq > 1e-10) {
        return ortho * rsqrt(len_sq);
    }
    return tangent_ws;
}

float3 decode_tangent_normal(float3 raw) {
    bool is_flat_u8 = abs(raw.x - FLAT_UNORM8_MID) < 1e-4
        && abs(raw.y - FLAT_UNORM8_MID) < 1e-4
        && raw.z > 0.999;
    bool is_flat_half = abs(raw.x - 0.5) < 1e-5
        && abs(raw.y - 0.5) < 1e-5
        && raw.z > 0.999;
    if (is_flat_u8 || is_flat_half) {
        return float3(0.0, 0.0, 1.0);
    }
    return safe_normalize_or(raw * 2.0 - float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 1.0));
}

float2 oct_sign_not_zero(float2 v) {
    return float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

float2 encode_octahedral_normal(float3 n) {
    float denom = abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = denom > 1e-8 ? (n.xy / denom) : float2(0.0, 0.0);
    if (n.z < 0.0) {
        p = (float2(1.0, 1.0) - abs(p.yx)) * oct_sign_not_zero(p);
    }
    return clamp(p, float2(-1.0, -1.0), float2(1.0, 1.0));
}

float2 clip_to_uv(float4 clip) {
    float inv_w = abs(clip.w) > 1e-7 ? (1.0 / clip.w) : 0.0;
    float2 ndc = clip.xy * inv_w;
    return float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

float3 mat4_transform_dir(float4x4 m, float3 v) {
    return mul(m, float4(v, 0.0)).xyz;
}

[shader("vertex")]
PrepassMeshVaryings vs_prepass_mesh(PrepassVertexInput v) {
    float4 curr_model_pos = float4(v.pos, 1.0);
    float3 curr_model_normal = v.normal;
    float3 curr_model_tangent = v.tangent.xyz;

    float w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    bool has_weights = w_sum > 1e-6;
    float4 nw = has_weights ? (v.weights / w_sum) : float4(0.0, 0.0, 0.0, 0.0);

    if (instance.skin_flags.x != 0u && has_weights) {
        uint base_offset = instance.skin_flags.y;
        uint j0 = min(base_offset + v.joints.x, MAX_SKIN_JOINTS - 1u);
        uint j1 = min(base_offset + v.joints.y, MAX_SKIN_JOINTS - 1u);
        uint j2 = min(base_offset + v.joints.z, MAX_SKIN_JOINTS - 1u);
        uint j3 = min(base_offset + v.joints.w, MAX_SKIN_JOINTS - 1u);

        float4x4 skin_mat = curr_skinning.joints[j0] * nw.x
            + curr_skinning.joints[j1] * nw.y
            + curr_skinning.joints[j2] * nw.z
            + curr_skinning.joints[j3] * nw.w;
        curr_model_pos = mul(skin_mat, curr_model_pos);
        curr_model_normal = mat4_transform_dir(skin_mat, curr_model_normal);
        curr_model_tangent = mat4_transform_dir(skin_mat, curr_model_tangent);
    }

    float4 prev_model_pos = float4(v.pos, 1.0);
    if (instance.skin_flags.z != 0u && has_weights) {
        uint prev_base = instance.skin_flags.w;
        uint pj0 = min(prev_base + v.joints.x, MAX_SKIN_JOINTS - 1u);
        uint pj1 = min(prev_base + v.joints.y, MAX_SKIN_JOINTS - 1u);
        uint pj2 = min(prev_base + v.joints.z, MAX_SKIN_JOINTS - 1u);
        uint pj3 = min(prev_base + v.joints.w, MAX_SKIN_JOINTS - 1u);

        float4x4 prev_skin_mat = prev_skinning.joints[pj0] * nw.x
            + prev_skinning.joints[pj1] * nw.y
            + prev_skinning.joints[pj2] * nw.z
            + prev_skinning.joints[pj3] * nw.w;
        prev_model_pos = mul(prev_skin_mat, prev_model_pos);
    }

    float4 curr_world_pos4 = mul(instance.curr_model, curr_model_pos);
    float4 prev_world_pos4 = mul(instance.prev_model, prev_model_pos);

    float3 normal_ws_raw = instance.normal_mat_col0.xyz * curr_model_normal.x
        + instance.normal_mat_col1.xyz * curr_model_normal.y
        + instance.normal_mat_col2.xyz * curr_model_normal.z;
    float3 geo_n = safe_normalize_or(normal_ws_raw, float3(0.0, 1.0, 0.0));
    float3 raw_t = safe_normalize_or(mat4_transform_dir(instance.curr_model, curr_model_tangent), float3(1.0, 0.0, 0.0));
    float3 ortho_t = reorthogonalize_tangent(geo_n, raw_t);
    float handedness = (v.tangent.w * instance.normal_mat_col0.w) < 0.0 ? -1.0 : 1.0;

    float curr_view_z = -(mul(prepass_frame.curr_view, curr_world_pos4)).z;
    float prev_view_z = -(mul(prepass_frame.prev_view, prev_world_pos4)).z;

    PrepassMeshVaryings out_v;
    out_v.clip_pos = mul(prepass_frame.curr_view_proj_jittered, curr_world_pos4);
    out_v.curr_unjittered_clip = mul(prepass_frame.curr_view_proj_unjittered, curr_world_pos4);
    out_v.prev_unjittered_clip = mul(prepass_frame.prev_view_proj_unjittered, prev_world_pos4);
    out_v.curr_prev_view_z = float2(curr_view_z, prev_view_z);
    out_v.geo_normal_ws = geo_n;
    out_v.tangent_ws = float4(ortho_t, handedness);
    out_v.uv = v.uv0;
    out_v.reactive = instance.normal_mat_col1.w;
    return out_v;
}

PrepassTargets write_prepass_mesh_targets(
    PrepassMeshVaryings input,
    bool front_facing,
    float3 normal_sample
) {
    float3 base_geo_n = safe_normalize_or(input.geo_normal_ws, float3(0.0, 1.0, 0.0));
    float3 base_t = reorthogonalize_tangent(
        base_geo_n,
        safe_normalize_or(input.tangent_ws.xyz, float3(1.0, 0.0, 0.0))
    );
    float3 base_b = cross(base_geo_n, base_t) * input.tangent_ws.w;
    float face_sign = front_facing ? 1.0 : -1.0;
    float3 geo_n = base_geo_n * face_sign;

    float3 n_ts = decode_tangent_normal(normal_sample);
    float3 shading_n = safe_normalize_or(
        base_t * n_ts.x + base_b * n_ts.y + geo_n * n_ts.z,
        geo_n
    );

    float2 mv_xy = float2(0.0, 0.0);
    float mv_z = 0.0;
    if (prepass_frame.upscale_params.w <= 0.5) {
        float2 curr_uv = clip_to_uv(input.curr_unjittered_clip);
        float2 prev_uv = clip_to_uv(input.prev_unjittered_clip);
        mv_xy = prev_uv - curr_uv;
        mv_z = input.curr_prev_view_z.y - input.curr_prev_view_z.x;
    }

    PrepassTargets out_t;
    out_t.oct_normal = encode_octahedral_normal(shading_n);
    out_t.motion_vector = float4(mv_xy.x, mv_xy.y, mv_z, 1.0);
    out_t.reactive_mask = clamp(input.reactive, 0.0, 1.0);
    return out_t;
}

[shader("fragment")]
PrepassTargets fs_prepass_mesh_opaque(
    PrepassMeshVaryings input,
    bool front_facing : SV_IsFrontFace
) {
    float mip_bias = clamp(prepass_frame.upscale_params.x, -2.0, 0.0);
    float3 normal_sample = material_normal_tex.SampleBias(material_sampler, input.uv, mip_bias).rgb;
    return write_prepass_mesh_targets(input, front_facing, normal_sample);
}

[shader("fragment")]
PrepassTargets fs_prepass_mesh_mask(
    PrepassMeshVaryings input,
    bool front_facing : SV_IsFrontFace
) {
    float mip_bias = clamp(prepass_frame.upscale_params.x, -2.0, 0.0);
    float4 albedo_tex = material_albedo_tex.SampleBias(material_sampler, input.uv, mip_bias);
    float3 normal_sample = material_normal_tex.SampleBias(material_sampler, input.uv, mip_bias).rgb;
    float alpha = albedo_tex.a * material.albedo_color.a;
    if (alpha < material.pbr_params.z) {
        discard;
    }
    return write_prepass_mesh_targets(input, front_facing, normal_sample);
}

[shader("fragment")]
float fs_prepass_mesh_reactive_vfx(PrepassMeshVaryings input) : SV_Target0 {
    float mip_bias = clamp(prepass_frame.upscale_params.x, -2.0, 0.0);
    float4 albedo_tex = material_albedo_tex.SampleBias(material_sampler, input.uv, mip_bias);
    float alpha = albedo_tex.a * material.albedo_color.a;
    return alpha > 0.01 ? 1.0 : 0.0;
}
