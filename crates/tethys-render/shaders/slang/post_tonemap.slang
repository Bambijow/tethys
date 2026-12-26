// Canonical Slang-Core Post-Process Tonemapping & Bloom Composite Pass (`post_tonemap.slang`).
//
// Supports:
//   - Selectable HDR filmic tonemapping: AgX (0, default), Narkowicz ACES Filmic (1), Khronos PBR Neutral (2)
//   - Optional additive Bloom composite in Final non-Pure2D mode
//   - Exact 256-value IEC 61966-2-1 round-trip bypass for Pure2D and DebugView::Albedo
//   - Exact linear bypass for DebugView::{Normals, Depth, MotionVectors, ReactiveMask, Overdraw}

static const uint DEBUG_VIEW_FINAL = 0u;
static const uint DEBUG_VIEW_ALBEDO = 1u;
static const uint DEBUG_VIEW_NORMALS = 2u;
static const uint DEBUG_VIEW_DEPTH = 3u;
static const uint DEBUG_VIEW_MOTION_VECTORS = 4u;
static const uint DEBUG_VIEW_REACTIVE_MASK = 5u;
static const uint DEBUG_VIEW_GI_PROBES = 6u;
static const uint DEBUG_VIEW_OVERDRAW = 7u;

static const uint TONEMAP_AGX = 0u;
static const uint TONEMAP_ACES_FILMIC = 1u;
static const uint TONEMAP_NEUTRAL = 2u;

struct PostTonemapUniform {
    uint is_pure_2d;
    uint output_needs_srgb_encode;
    float exposure;
    uint debug_view;
    uint tonemap_operator;
    float bloom_intensity;
    uint bloom_enabled;
    uint _pad0;
    uint internal_width;
    uint internal_height;
    uint output_width;
    uint output_height;
};

[[vk::binding(0, 0)]] ConstantBuffer<PostTonemapUniform> tonemap;
[[vk::binding(1, 0)]] Texture2D<float4> hdr_color_tex;
[[vk::binding(2, 0)]] SamplerState hdr_color_sampler;
[[vk::binding(3, 0)]] Texture2D<float4> bloom_tex;
[[vk::binding(4, 0)]] [[vk::image_format("unknown")]] Texture2D<uint> overdraw_stencil_tex;

struct TonemapVaryings {
    float4 clip_pos : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

float sanitize_nonneg(float v) {
    return (v > 0.0 && v < 65504.0) ? v : ((v >= 65504.0) ? 65504.0 : 0.0);
}

float3 sanitize_nonneg3(float3 rgb) {
    return float3(
        sanitize_nonneg(rgb.r),
        sanitize_nonneg(rgb.g),
        sanitize_nonneg(rgb.b)
    );
}

float linear_to_srgb_channel(float c) {
    float x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

float3 linear_to_srgb(float3 rgb) {
    return float3(
        linear_to_srgb_channel(rgb.r),
        linear_to_srgb_channel(rgb.g),
        linear_to_srgb_channel(rgb.b)
    );
}

float srgb_to_linear_channel(float s) {
    float x = clamp(s, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

float3 srgb_to_linear(float3 rgb) {
    return float3(
        srgb_to_linear_channel(rgb.r),
        srgb_to_linear_channel(rgb.g),
        srgb_to_linear_channel(rgb.b)
    );
}

float3 agx_default_contrast_approx(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

float3 tonemap_agx(float3 linear_rgb) {
    float3 safe_rgb = sanitize_nonneg3(linear_rgb);
    if (safe_rgb.r == 0.0 && safe_rgb.g == 0.0 && safe_rgb.b == 0.0) {
        return float3(0.0, 0.0, 0.0);
    }

    float in_r = 0.84247905 * safe_rgb.r + 0.0784336 * safe_rgb.g + 0.079223745 * safe_rgb.b;
    float in_g = 0.042328242 * safe_rgb.r + 0.87846863 * safe_rgb.g + 0.07916613 * safe_rgb.b;
    float in_b = 0.042375654 * safe_rgb.r + 0.0784336 * safe_rgb.g + 0.879143 * safe_rgb.b;

    float3 val = max(float3(in_r, in_g, in_b), float3(1e-10, 1e-10, 1e-10));
    float3 log_v = clamp(
        log2(val),
        float3(-12.47393, -12.47393, -12.47393),
        float3(4.026069, 4.026069, 4.026069)
    );
    float3 encoded = (log_v - float3(-12.47393, -12.47393, -12.47393)) / (4.026069 - (-12.47393));
    float3 curved = agx_default_contrast_approx(encoded);

    float out_r = clamp(1.196879 * curved.r - 0.09802088 * curved.g - 0.09902974 * curved.b, 0.0, 1.0);
    float out_g = clamp(-0.05289685 * curved.r + 1.1519032 * curved.g - 0.098961174 * curved.b, 0.0, 1.0);
    float out_b = clamp(-0.052971635 * curved.r - 0.09804345 * curved.g + 1.1510737 * curved.b, 0.0, 1.0);

    return float3(
        out_r > 0.0 ? pow(out_r, 2.2) : 0.0,
        out_g > 0.0 ? pow(out_g, 2.2) : 0.0,
        out_b > 0.0 ? pow(out_b, 2.2) : 0.0
    );
}

float3 tonemap_aces_filmic(float3 linear_rgb) {
    float3 x = sanitize_nonneg3(linear_rgb);
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp(
        (x * (a * x + b)) / (x * (c * x + d) + e),
        float3(0.0, 0.0, 0.0),
        float3(1.0, 1.0, 1.0)
    );
}

float3 tonemap_neutral(float3 linear_rgb) {
    float start_compression = 0.8 - 0.04;
    float desaturation = 0.15;

    float3 color = sanitize_nonneg3(linear_rgb);
    float x = min(color.r, min(color.g, color.b));
    float offset = (x < 0.08) ? (x - 6.25 * x * x) : 0.04;
    color -= float3(offset, offset, offset);

    float peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return clamp(color, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    }

    float d = 1.0 - start_compression;
    float new_peak = 1.0 - d * d / (peak + d - start_compression);
    color *= new_peak / peak;

    float g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return clamp(
        lerp(color, float3(new_peak, new_peak, new_peak), g),
        float3(0.0, 0.0, 0.0),
        float3(1.0, 1.0, 1.0)
    );
}

float3 overdraw_heatmap_color(uint count) {
    if (count == 0u) {
        return float3(0.0, 0.0, 0.0);
    }
    if (count == 1u) {
        return float3(0.08, 0.25, 0.70);
    }
    if (count == 2u) {
        return float3(0.10, 0.72, 0.35);
    }
    if (count == 3u) {
        return float3(0.95, 0.85, 0.12);
    }
    if (count == 4u) {
        return float3(0.98, 0.48, 0.08);
    }
    if (count <= 7u) {
        return float3(0.95, 0.12, 0.18);
    }
    float t = clamp(float(count - 8u) / 8.0, 0.0, 1.0);
    return lerp(float3(0.96, 0.20, 0.92), float3(1.0, 1.0, 1.0), t);
}

[shader("vertex")]
TonemapVaryings vs_tonemap(uint vertex_idx : SV_VertexID) {
    float u = float((vertex_idx << 1u) & 2u);
    float v = float(vertex_idx & 2u);
    TonemapVaryings out_v;
    out_v.clip_pos = float4(u * 2.0 - 1.0, 1.0 - v * 2.0, 0.0, 1.0);
    out_v.uv = float2(u, v);
    return out_v;
}

[shader("fragment")]
float4 fs_tonemap(TonemapVaryings input) : SV_Target0 {
    uint tex_w = 1u;
    uint tex_h = 1u;
    hdr_color_tex.GetDimensions(tex_w, tex_h);
    float2 dims = float2(float(max(tex_w, 1u)), float(max(tex_h, 1u)));
    float2 exact_uv = input.clip_pos.xy / dims;
    int2 max_coord = int2(max(int(tex_w) - 1, 0), max(int(tex_h) - 1, 0));
    int2 px = clamp(int2(floor(input.clip_pos.xy)), int2(0, 0), max_coord);
    float4 hdr = hdr_color_tex.Load(int3(px, 0));

    if (tonemap.debug_view == DEBUG_VIEW_OVERDRAW) {
        uint out_w = (tonemap.output_width > 0u) ? tonemap.output_width : max(tex_w, 1u);
        uint out_h = (tonemap.output_height > 0u) ? tonemap.output_height : max(tex_h, 1u);
        uint int_w = (tonemap.internal_width > 0u) ? tonemap.internal_width : out_w;
        uint int_h = (tonemap.internal_height > 0u) ? tonemap.internal_height : out_h;

        int2 out_max = int2(int(out_w) - 1, int(out_h) - 1);
        uint2 out_px = uint2(clamp(int2(floor(input.clip_pos.xy)), int2(0, 0), out_max));
        float2 mapped = (float2(float(out_px.x), float(out_px.y)) + float2(0.5, 0.5))
            * float2(float(int_w), float(int_h))
            / float2(float(out_w), float(out_h));
        uint2 internal_px = min(
            uint2(max(floor(mapped), float2(0.0, 0.0))),
            uint2(int_w - 1u, int_h - 1u)
        );
        uint count = overdraw_stencil_tex.Load(int3(int(internal_px.x), int(internal_px.y), 0)).r;
        float3 raw_rgb = overdraw_heatmap_color(count);
        float3 out_rgb = raw_rgb;
        if (tonemap.output_needs_srgb_encode == 0u) {
            out_rgb = srgb_to_linear(raw_rgb);
        }
        return float4(out_rgb, 1.0);
    }

    if (tonemap.debug_view == DEBUG_VIEW_MOTION_VECTORS) {
        float3 raw_rgb = float3(0.0, 0.0, 0.0);
        if (hdr.w >= 0.5) {
            raw_rgb = clamp(
                float3(0.5 + hdr.x * 8.0, 0.5 + hdr.y * 8.0, abs(hdr.z) * 0.5),
                float3(0.0, 0.0, 0.0),
                float3(1.0, 1.0, 1.0)
            );
        }
        float3 out_rgb = raw_rgb;
        if (tonemap.output_needs_srgb_encode == 0u) {
            out_rgb = srgb_to_linear(raw_rgb);
        }
        return float4(out_rgb, 1.0);
    }

    if (tonemap.debug_view == DEBUG_VIEW_REACTIVE_MASK) {
        float r = clamp(hdr.x, 0.0, 1.0);
        float3 raw_rgb = float3(r, r, r);
        float3 out_rgb = raw_rgb;
        if (tonemap.output_needs_srgb_encode == 0u) {
            out_rgb = srgb_to_linear(raw_rgb);
        }
        return float4(out_rgb, 1.0);
    }

    if (tonemap.debug_view == DEBUG_VIEW_NORMALS || tonemap.debug_view == DEBUG_VIEW_DEPTH) {
        float3 raw_rgb = clamp(hdr.rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
        float3 out_rgb = raw_rgb;
        if (tonemap.output_needs_srgb_encode == 0u) {
            out_rgb = srgb_to_linear(raw_rgb);
        }
        return float4(out_rgb, clamp(hdr.a, 0.0, 1.0));
    }

    float3 linear_rgb;
    if (tonemap.debug_view == DEBUG_VIEW_ALBEDO || tonemap.is_pure_2d != 0u) {
        linear_rgb = clamp(hdr.rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    } else {
        float3 color = sanitize_nonneg3(hdr.rgb);
        if (tonemap.bloom_enabled != 0u && tonemap.bloom_intensity > 0.0) {
            float3 bloom_rgb = sanitize_nonneg3(
                bloom_tex.SampleLevel(hdr_color_sampler, exact_uv, 0.0).rgb
            );
            color += bloom_rgb * tonemap.bloom_intensity;
        }
        color *= max(tonemap.exposure, 0.0);

        if (tonemap.tonemap_operator == TONEMAP_ACES_FILMIC) {
            linear_rgb = tonemap_aces_filmic(color);
        } else if (tonemap.tonemap_operator == TONEMAP_NEUTRAL) {
            linear_rgb = tonemap_neutral(color);
        } else {
            linear_rgb = tonemap_agx(color);
        }
    }

    float3 out_rgb = linear_rgb;
    if (tonemap.output_needs_srgb_encode != 0u) {
        out_rgb = linear_to_srgb(linear_rgb);
    }

    return float4(out_rgb, clamp(hdr.a, 0.0, 1.0));
}
