// Canonical Slang-Core Radiance Cascades 2D Scene Map Sprite-Card Shader (`rc2d_scene_sprite.slang`).
//
// Rasterizes 2D / HD-2D Sprite-Card occluders and emissive sources isotropically into the active
// viewport region of the constant-size `Rgba16Float` RC2D scene map, preserving exact billboard
// modes (`None`, `CylindricalY`, `Spherical`), `flip_x`/`flip_y`, `uv_rect`, `pixel_art_aa_uv`,
// and `AlphaMode::Mask` alpha-cutoff discard parity with `ForwardPass`.
//
// Reuses `SharedPipelineLayouts::sprite_instance_layout` (`@group(2)`) with empty `@group(1)`.
// `sprite.flags.z` bit 4 (`RC2D_SPRITE_OCCLUDER_BIT = 16u`) signals `is_occluder`.
// Strictly WebGPU Core (`Capabilities::empty()`) portable.

static const uint BILLBOARD_MODE_NONE = 0u;
static const uint BILLBOARD_MODE_CYLINDRICAL_Y = 1u;
static const uint BILLBOARD_MODE_SPHERICAL = 2u;

static const uint SPRITE_FLIP_X_BIT = 1u;
static const uint SPRITE_FLIP_Y_BIT = 2u;

static const uint SPRITE_LIT_BIT = 1u;
static const uint SPRITE_PIXEL_ART_AA_BIT = 8u;
static const uint RC2D_SPRITE_OCCLUDER_BIT = 16u;

static const uint ALPHA_MODE_BLEND = 2u;

static const float INV_PI = 0.3183098861837907;

struct Rc2dSceneFrameUniform {
    float4x4 view_proj;
    float4 camera_right;
    float4 camera_up;
    float4 dir_light_dir_bounce;
    float4 dir_light_color_enabled;
    uint4 size_params;
};

struct SpriteCardGpuInstance {
    float4x4 model;
    float4 uv_rect;
    float4 tint;
    float4 emissive_alpha_cutoff;
    float4 size_pivot;
    uint4 flags;
};

[[vk::binding(0, 0)]] ConstantBuffer<Rc2dSceneFrameUniform> rc2d_frame;

[[vk::binding(0, 2)]] ConstantBuffer<SpriteCardGpuInstance> sprite;
[[vk::binding(1, 2)]] Texture2D<float4> sprite_albedo_tex;
[[vk::binding(2, 2)]] Texture2D<float4> sprite_normal_tex;
[[vk::binding(3, 2)]] Texture2D<float4> sprite_emissive_tex;
[[vk::binding(4, 2)]] SamplerState sprite_sampler;

struct Rc2dSpriteVaryings {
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

float2 pixel_art_aa_uv(float2 uv, float2 tex_dims, float4 uv_rect) {
    float2 texel = uv * tex_dims;
    float2 box_size = clamp(fwidth(texel), float2(1e-5, 1e-5), float2(1.0, 1.0));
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

[shader("vertex")]
Rc2dSpriteVaryings vs_rc2d_sprite(uint vertex_idx : SV_VertexID) {
    float2 corner = quad_corner_from_vertex(vertex_idx);

    float3 col0 = mul(sprite.model, float4(1.0, 0.0, 0.0, 0.0)).xyz;
    float3 col1 = mul(sprite.model, float4(0.0, 1.0, 0.0, 0.0)).xyz;
    float3 origin = mul(sprite.model, float4(0.0, 0.0, 0.0, 1.0)).xyz;

    float scale_x = max(length(col0), 1e-6);
    float scale_y = max(length(col1), 1e-6);

    uint billboard_mode = sprite.flags.x;
    float3 right_ws;
    float3 up_ws;
    if (billboard_mode == BILLBOARD_MODE_CYLINDRICAL_Y) {
        right_ws = safe_normalize_or(
            float3(rc2d_frame.camera_right.x, 0.0, rc2d_frame.camera_right.z),
            float3(1.0, 0.0, 0.0)
        );
        up_ws = float3(0.0, 1.0, 0.0);
    } else if (billboard_mode == BILLBOARD_MODE_SPHERICAL) {
        right_ws = safe_normalize_or(rc2d_frame.camera_right.xyz, float3(1.0, 0.0, 0.0));
        up_ws = safe_normalize_or(rc2d_frame.camera_up.xyz, float3(0.0, 1.0, 0.0));
    } else {
        right_ws = safe_normalize_or(col0, float3(1.0, 0.0, 0.0));
        up_ws = safe_normalize_or(col1, float3(0.0, 1.0, 0.0));
    }
    float3 normal_ws = safe_normalize_or(cross(right_ws, up_ws), float3(0.0, 0.0, 1.0));

    float eff_w = sprite.size_pivot.x * scale_x;
    float eff_h = sprite.size_pivot.y * scale_y;
    float local_x = (corner.x - sprite.size_pivot.z) * eff_w;
    float local_y = (corner.y - sprite.size_pivot.w) * eff_h;
    float3 world_pos = origin + right_ws * local_x + up_ws * local_y;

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

    Rc2dSpriteVaryings out_v;
    out_v.clip_pos = mul(rc2d_frame.view_proj, float4(world_pos, 1.0));
    out_v.geo_normal_ws = normal_ws;
    out_v.uv = uv;
    return out_v;
}

void sample_rc2d_sprite_textures(
    float2 raw_uv,
    out float4 albedo_tex,
    out float3 emissive_tex
) {
    uint tex_w;
    uint tex_h;
    sprite_albedo_tex.GetDimensions(tex_w, tex_h);
    float2 tex_dims = float2(float(max(tex_w, 1u)), float(max(tex_h, 1u)));
    float2 aa_uv = pixel_art_aa_uv(raw_uv, tex_dims, sprite.uv_rect);
    bool use_pixel_art_aa = ((sprite.flags.z & SPRITE_PIXEL_ART_AA_BIT) != 0u)
        && (rc2d_frame.camera_up.w <= 0.5);

    if (use_pixel_art_aa) {
        albedo_tex = sprite_albedo_tex.SampleLevel(sprite_sampler, aa_uv, 0.0);
        emissive_tex = sprite_emissive_tex.SampleLevel(sprite_sampler, aa_uv, 0.0).rgb;
    } else {
        albedo_tex = sprite_albedo_tex.Sample(sprite_sampler, raw_uv);
        emissive_tex = sprite_emissive_tex.Sample(sprite_sampler, raw_uv).rgb;
    }
}

float4 evaluate_rc2d_sprite_radiance(
    Rc2dSpriteVaryings input,
    bool front_facing,
    float4 albedo_tex,
    float3 emissive_tex
) {
    bool is_occluder = (sprite.flags.z & RC2D_SPRITE_OCCLUDER_BIT) != 0u;
    float alpha = clamp(albedo_tex.a * sprite.tint.a, 0.0, 1.0);
    float3 raw_emissive = sanitize_hdr(emissive_tex * sprite.emissive_alpha_cutoff.rgb);
    float3 emissive = (sprite.flags.w == ALPHA_MODE_BLEND) ? (raw_emissive * alpha) : raw_emissive;
    float max_em = max(emissive.r, max(emissive.g, emissive.b));

    if (!is_occluder && max_em <= 1e-4) {
        discard;
    }

    float3 bounce = float3(0.0, 0.0, 0.0);
    bool is_lit = (sprite.flags.z & SPRITE_LIT_BIT) != 0u;
    float bounce_strength = rc2d_frame.dir_light_dir_bounce.w;
    if (is_occluder && is_lit && bounce_strength > 1e-5 && rc2d_frame.dir_light_color_enabled.w > 0.5) {
        float3 n = safe_normalize_or(input.geo_normal_ws, float3(0.0, 0.0, 1.0));
        if (!front_facing) {
            n = -n;
        }
        float3 light_dir = safe_normalize_or(-rc2d_frame.dir_light_dir_bounce.xyz, float3(0.0, 1.0, 0.0));
        float ndotl = max(dot(n, light_dir), 0.0);
        float3 albedo = max(albedo_tex.rgb * sprite.tint.rgb, float3(0.0, 0.0, 0.0));
        bounce = sanitize_hdr(
            albedo * rc2d_frame.dir_light_color_enabled.rgb * (ndotl * bounce_strength * INV_PI)
        );
    }

    return float4(sanitize_hdr(emissive + bounce), 1.0);
}

[shader("fragment")]
float4 fs_rc2d_sprite(
    Rc2dSpriteVaryings input,
    bool front_facing : SV_IsFrontFace
) : SV_Target0 {
    float4 albedo_tex;
    float3 emissive_tex;
    sample_rc2d_sprite_textures(input.uv, albedo_tex, emissive_tex);
    return evaluate_rc2d_sprite_radiance(input, front_facing, albedo_tex, emissive_tex);
}

[shader("fragment")]
float4 fs_rc2d_sprite_mask(
    Rc2dSpriteVaryings input,
    bool front_facing : SV_IsFrontFace
) : SV_Target0 {
    float4 albedo_tex;
    float3 emissive_tex;
    sample_rc2d_sprite_textures(input.uv, albedo_tex, emissive_tex);
    float alpha = albedo_tex.a * sprite.tint.a;
    if (alpha < sprite.emissive_alpha_cutoff.w) {
        discard;
    }
    return evaluate_rc2d_sprite_radiance(input, front_facing, albedo_tex, emissive_tex);
}
