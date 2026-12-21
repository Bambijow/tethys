// Canonical Slang-Core 2D / HD-2D Sprite-Card Prepass Shader (`prepass_sprite.slang`).
//
// Outputs hardware `Depth32Float` (`SV_Position` bit-identical to `sprite_card.wgsl`),
// 16-bit octahedral world-space normals (`Rg16Float`), 3D unjittered motion vectors
// (`Rgba16Float`), and 8-bit reactive mask (`R8Unorm`) with resolution-aware `pixel_art_aa_uv`.
// Also provides `fs_prepass_sprite_reactive_vfx` for `AlphaMode::Blend` sprites writing
// strictly to `reactive_mask` via `BlendOperation::Max`.

static const uint BILLBOARD_MODE_NONE = 0u;
static const uint BILLBOARD_MODE_CYLINDRICAL_Y = 1u;
static const uint BILLBOARD_MODE_SPHERICAL = 2u;

static const uint SPRITE_FLIP_X_BIT = 1u;
static const uint SPRITE_FLIP_Y_BIT = 2u;
static const uint SPRITE_PIXEL_ART_AA_BIT = 8u;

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

struct PrepassSpriteInstanceUniform {
    float4x4 curr_model;
    float4x4 prev_model;
    float4 uv_rect;
    float4 tint;
    float4 size_pivot;
    float4 params;
    uint4 flags;
};

[[vk::binding(0, 0)]] ConstantBuffer<PrepassFrameUniforms> prepass_frame;

[[vk::binding(0, 1)]] ConstantBuffer<PrepassSpriteInstanceUniform> sprite;
[[vk::binding(1, 1)]] Texture2D<float4> sprite_albedo_tex;
[[vk::binding(2, 1)]] Texture2D<float4> sprite_normal_tex;
[[vk::binding(3, 1)]] SamplerState sprite_sampler;

struct PrepassSpriteVaryings {
    float4 clip_pos : SV_Position;
    [[vk::location(0)]] float4 curr_unjittered_clip : TEXCOORD0;
    [[vk::location(1)]] float4 prev_unjittered_clip : TEXCOORD1;
    [[vk::location(2)]] float2 curr_prev_view_z : TEXCOORD2;
    [[vk::location(3)]] float3 right_ws : TEXCOORD3;
    [[vk::location(4)]] float3 up_ws : TEXCOORD4;
    [[vk::location(5)]] float3 geo_normal_ws : TEXCOORD5;
    [[vk::location(6)]] float2 uv : TEXCOORD6;
    [[vk::location(7)]] float2 flip_sign : TEXCOORD7;
    [[vk::location(8)]] float reactive : TEXCOORD8;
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

float2 pixel_art_aa_uv(
    float2 uv,
    float2 tex_dims,
    float4 uv_rect,
    float2 render_to_display_scale
) {
    float2 texel = uv * tex_dims;
    float2 box_size = clamp(fwidth(texel) * render_to_display_scale, float2(1e-5, 1e-5), float2(1.0, 1.0));
    float2 tx = texel - 0.5 * box_size;
    float2 tx_offset = smoothstep(float2(1.0, 1.0) - box_size, float2(1.0, 1.0), frac(tx));
    float2 filtered_texel = floor(tx) + float2(0.5, 0.5) + tx_offset;
    float2 half_texel = float2(0.5, 0.5) / tex_dims;
    float2 rect_min = min(uv_rect.xy, uv_rect.zw) + half_texel;
    float2 rect_max = max(uv_rect.xy, uv_rect.zw) - half_texel;
    float2 safe_min = min(rect_min, rect_max);
    float2 safe_max = max(rect_min, rect_max);
    return clamp(filtered_texel / tex_dims, safe_min, safe_max);
}

float2 quad_corner_from_vertex(uint vertex_idx) {
    switch (vertex_idx) {
        case 0u: return float2(0.0, 0.0);
        case 1u: return float2(1.0, 0.0);
        case 2u: return float2(1.0, 1.0);
        case 3u: return float2(0.0, 0.0);
        case 4u: return float2(1.0, 1.0);
        default: return float2(0.0, 1.0);
    }
}

void compute_sprite_basis(
    float4x4 model,
    float3 cam_right,
    float3 cam_up,
    uint billboard_mode,
    float2 size_xy,
    float2 pivot_xy,
    float2 corner,
    out float3 world_pos,
    out float3 right_ws,
    out float3 up_ws,
    out float3 normal_ws
) {
    float3 col0 = mul(model, float4(1.0, 0.0, 0.0, 0.0)).xyz;
    float3 col1 = mul(model, float4(0.0, 1.0, 0.0, 0.0)).xyz;
    float3 origin = mul(model, float4(0.0, 0.0, 0.0, 1.0)).xyz;

    float scale_x = max(length(col0), 1e-6);
    float scale_y = max(length(col1), 1e-6);

    if (billboard_mode == BILLBOARD_MODE_CYLINDRICAL_Y) {
        right_ws = safe_normalize_or(float3(cam_right.x, 0.0, cam_right.z), float3(1.0, 0.0, 0.0));
        up_ws = float3(0.0, 1.0, 0.0);
        normal_ws = safe_normalize_or(cross(right_ws, up_ws), float3(0.0, 0.0, 1.0));
    } else if (billboard_mode == BILLBOARD_MODE_SPHERICAL) {
        right_ws = safe_normalize_or(cam_right, float3(1.0, 0.0, 0.0));
        up_ws = safe_normalize_or(cam_up, float3(0.0, 1.0, 0.0));
        normal_ws = safe_normalize_or(cross(right_ws, up_ws), float3(0.0, 0.0, 1.0));
    } else {
        right_ws = safe_normalize_or(col0, float3(1.0, 0.0, 0.0));
        up_ws = safe_normalize_or(col1, float3(0.0, 1.0, 0.0));
        normal_ws = safe_normalize_or(cross(right_ws, up_ws), float3(0.0, 0.0, 1.0));
    }

    float eff_w = size_xy.x * scale_x;
    float eff_h = size_xy.y * scale_y;
    float local_x = (corner.x - pivot_xy.x) * eff_w;
    float local_y = (corner.y - pivot_xy.y) * eff_h;
    world_pos = origin + right_ws * local_x + up_ws * local_y;
}

[shader("vertex")]
PrepassSpriteVaryings vs_prepass_sprite(uint vertex_idx : SV_VertexID) {
    float2 corner = quad_corner_from_vertex(vertex_idx);

    float3 curr_world_pos;
    float3 curr_right;
    float3 curr_up;
    float3 curr_normal;
    compute_sprite_basis(
        sprite.curr_model,
        prepass_frame.camera_right.xyz,
        prepass_frame.camera_up.xyz,
        sprite.flags.x,
        sprite.size_pivot.xy,
        sprite.size_pivot.zw,
        corner,
        curr_world_pos,
        curr_right,
        curr_up,
        curr_normal
    );

    float3 prev_world_pos;
    float3 prev_right;
    float3 prev_up;
    float3 prev_normal;
    compute_sprite_basis(
        sprite.prev_model,
        prepass_frame.prev_camera_right.xyz,
        prepass_frame.prev_camera_up.xyz,
        sprite.flags.x,
        sprite.size_pivot.xy,
        sprite.size_pivot.zw,
        corner,
        prev_world_pos,
        prev_right,
        prev_up,
        prev_normal
    );

    bool flip_x = (sprite.flags.y & SPRITE_FLIP_X_BIT) != 0u;
    bool flip_y = (sprite.flags.y & SPRITE_FLIP_Y_BIT) != 0u;
    float u_left = flip_x ? sprite.uv_rect.z : sprite.uv_rect.x;
    float u_right = flip_x ? sprite.uv_rect.x : sprite.uv_rect.z;
    float v_bottom = flip_y ? sprite.uv_rect.y : sprite.uv_rect.w;
    float v_top = flip_y ? sprite.uv_rect.w : sprite.uv_rect.y;
    float2 uv = float2(
        lerp(u_left, u_right, corner.x),
        lerp(v_bottom, v_top, corner.y)
    );

    float2 flip_sign = float2(flip_x ? -1.0 : 1.0, flip_y ? -1.0 : 1.0);

    float4 curr_w4 = float4(curr_world_pos, 1.0);
    float4 prev_w4 = float4(prev_world_pos, 1.0);
    float curr_view_z = -(mul(prepass_frame.curr_view, curr_w4)).z;
    float prev_view_z = -(mul(prepass_frame.prev_view, prev_w4)).z;

    PrepassSpriteVaryings out_v;
    out_v.clip_pos = mul(prepass_frame.curr_view_proj_jittered, curr_w4);
    out_v.curr_unjittered_clip = mul(prepass_frame.curr_view_proj_unjittered, curr_w4);
    out_v.prev_unjittered_clip = mul(prepass_frame.prev_view_proj_unjittered, prev_w4);
    out_v.curr_prev_view_z = float2(curr_view_z, prev_view_z);
    out_v.right_ws = curr_right;
    out_v.up_ws = curr_up;
    out_v.geo_normal_ws = curr_normal;
    out_v.uv = uv;
    out_v.flip_sign = flip_sign;
    out_v.reactive = sprite.params.y;
    return out_v;
}

void sample_sprite_prepass_textures(
    float2 raw_uv,
    out float4 albedo_tex,
    out float3 normal_sample
) {
    uint tex_w;
    uint tex_h;
    sprite_albedo_tex.GetDimensions(tex_w, tex_h);
    float2 tex_dims = float2(float(max(tex_w, 1u)), float(max(tex_h, 1u)));
    float2 scale = float2(
        prepass_frame.upscale_params.y > 1e-4 ? prepass_frame.upscale_params.y : 1.0,
        prepass_frame.upscale_params.z > 1e-4 ? prepass_frame.upscale_params.z : 1.0
    );
    float2 aa_uv = pixel_art_aa_uv(raw_uv, tex_dims, sprite.uv_rect, scale);
    bool use_pixel_art_aa = ((sprite.flags.z & SPRITE_PIXEL_ART_AA_BIT) != 0u)
        && (prepass_frame.camera_up.w <= 0.5);
    float mip_bias = clamp(prepass_frame.upscale_params.x, -2.0, 0.0);

    if (use_pixel_art_aa) {
        albedo_tex = sprite_albedo_tex.SampleLevel(sprite_sampler, aa_uv, 0.0);
        normal_sample = sprite_normal_tex.SampleLevel(sprite_sampler, aa_uv, 0.0).rgb;
    } else {
        albedo_tex = sprite_albedo_tex.SampleBias(sprite_sampler, raw_uv, mip_bias);
        normal_sample = sprite_normal_tex.SampleBias(sprite_sampler, raw_uv, mip_bias).rgb;
    }
}

PrepassTargets write_prepass_sprite_targets(
    PrepassSpriteVaryings input,
    bool front_facing,
    float3 normal_sample
) {
    float3 base_geo_n = safe_normalize_or(input.geo_normal_ws, float3(0.0, 0.0, 1.0));
    float3 face_geo_n = front_facing ? base_geo_n : -base_geo_n;
    float3 right_ws = safe_normalize_or(input.right_ws, float3(1.0, 0.0, 0.0));
    float3 up_ws = safe_normalize_or(input.up_ws, float3(0.0, 1.0, 0.0));

    float3 n_ts = decode_tangent_normal(normal_sample);
    n_ts.x = n_ts.x * input.flip_sign.x;
    n_ts.y = n_ts.y * input.flip_sign.y;

    float3 shading_n = safe_normalize_or(
        right_ws * n_ts.x + up_ws * n_ts.y + face_geo_n * n_ts.z,
        face_geo_n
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
PrepassTargets fs_prepass_sprite_opaque(
    PrepassSpriteVaryings input,
    bool front_facing : SV_IsFrontFace
) {
    float4 albedo_tex;
    float3 normal_sample;
    sample_sprite_prepass_textures(input.uv, albedo_tex, normal_sample);
    return write_prepass_sprite_targets(input, front_facing, normal_sample);
}

[shader("fragment")]
PrepassTargets fs_prepass_sprite_mask(
    PrepassSpriteVaryings input,
    bool front_facing : SV_IsFrontFace
) {
    float4 albedo_tex;
    float3 normal_sample;
    sample_sprite_prepass_textures(input.uv, albedo_tex, normal_sample);
    float alpha = albedo_tex.a * sprite.tint.a;
    if (alpha < sprite.params.x) {
        discard;
    }
    return write_prepass_sprite_targets(input, front_facing, normal_sample);
}

[shader("fragment")]
float fs_prepass_sprite_reactive_vfx(PrepassSpriteVaryings input) : SV_Target0 {
    float4 albedo_tex;
    float3 normal_sample;
    sample_sprite_prepass_textures(input.uv, albedo_tex, normal_sample);
    float alpha = albedo_tex.a * sprite.tint.a;
    return alpha > 0.01 ? 1.0 : 0.0;
}
