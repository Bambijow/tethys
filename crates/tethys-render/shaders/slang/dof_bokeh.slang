// Canonical Slang-Core 32-Tap Golden-Angle Vogel Disk Physical Bokeh Gather (`dof_bokeh.slang`).
//
// Reads `[hdr.r, hdr.g, hdr.b, signed_coc_px]` (`Rgba16Float`) produced by `dof_coc.slang` and
// performs a resolution-normalized (`<= 16.0` px) physical bokeh gather with:
//   - Fast zero-blur passthrough for sharp center focal-band pixels with no near-field overlap
//   - Strict far-field background-bleed rejection on sharp foreground subjects
//   - Soft near-field foreground bleeding over sharper background pixels behind them

struct DofUniform {
    float4 dims_inv;      // [width, height, 1/width, 1/height]
    float4 camera_params; // [near, far, focus_distance, authored_max_blur_radius_px]
    float4 lens_params;   // [focus_center_y, focus_band_half_height, aperture_f_stop, focal_length_mm]
    float4 tilt_params;   // [tilt_strength, 0.0, 0.0, 0.0]
    uint4 flags;          // [width_u, height_u, is_ortho_u, depth_is_linear_u]
};

[[vk::binding(0, 0)]] ConstantBuffer<DofUniform> dof;
[[vk::binding(1, 0)]] Texture2D<float4> coc_packed_in;
[[vk::binding(2, 0)]] SamplerState linear_sampler;
[[vk::binding(3, 0)]] [format("rgba16f")] WTexture2D<float4> dof_color_out;

static const float GOLDEN_ANGLE = 2.39996323;
static const float COC_EPSILON = 0.25;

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

float sanitize_coc(float coc, float max_r) {
    return (coc >= -max_r && coc <= max_r) ? coc : clamp(coc > 0.0 ? max_r : (coc < 0.0 ? -max_r : 0.0), -max_r, max_r);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_dof_bokeh(uint3 gid : SV_DispatchThreadID) {
    uint width = dof.flags.x;
    uint height = dof.flags.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    int2 px = int2(gid.xy);
    float4 center = coc_packed_in.Load(int3(px, 0));
    float3 center_rgb = sanitize_hdr(center.rgb);

    float authored_max_r = max(dof.camera_params.w, 0.0);
    float scale_h = max(float(height), 1.0) / 1080.0;
    float max_r = clamp(authored_max_r * scale_h, 0.0, 16.0);

    if (max_r < COC_EPSILON) {
        dof_color_out.Store(gid.xy, float4(center_rgb, 1.0));
        return;
    }

    float center_coc = sanitize_coc(center.a, max_r);
    float abs_center_coc = abs(center_coc);

    float2 inv_dims = dof.dims_inv.zw;
    float2 uv = (float2(gid.xy) + float2(0.5, 0.5)) * inv_dims;
    float2 half_texel = 0.5 * inv_dims;
    float2 max_uv = float2(1.0, 1.0) - half_texel;

    // 8-tap Vogel near-field probe to detect foreground objects capable of bleeding over this pixel.
    float near_probe_r = 0.0;
    for (uint p = 0u; p < 8u; p = p + 1u) {
        float probe_r = sqrt((float(p) + 0.5) / 8.0) * max_r;
        float probe_angle = float(p) * GOLDEN_ANGLE;
        float2 probe_uv = clamp(
            uv + float2(cos(probe_angle), sin(probe_angle)) * (probe_r * inv_dims),
            half_texel,
            max_uv
        );
        float p_coc = sanitize_coc(coc_packed_in.SampleLevel(linear_sampler, probe_uv, 0.0).a, max_r);
        if (p_coc < -COC_EPSILON && (-p_coc) + 1.0 >= probe_r) {
            near_probe_r = max(near_probe_r, -p_coc);
        }
    }

    // Exact zero-blur passthrough for sharp focal-band pixels with no near-field overlap.
    if (abs_center_coc < COC_EPSILON && near_probe_r < COC_EPSILON) {
        dof_color_out.Store(gid.xy, float4(center_rgb, 1.0));
        return;
    }

    float gather_r = min(max(abs_center_coc, near_probe_r), max_r);

    // Accumulate far-field/in-focus background and near-field foreground layers separately.
    float3 bg_accum = center_rgb;
    float bg_w_sum = 1.0;

    float3 near_accum = float3(0.0, 0.0, 0.0);
    float near_w_sum = 0.0;
    if (center_coc < -COC_EPSILON) {
        near_accum = center_rgb;
        near_w_sum = 1.0;
    }

    for (uint k = 0u; k < 32u; k = k + 1u) {
        float frac_r = sqrt((float(k) + 0.5) / 32.0);
        float r_k = frac_r * gather_r;
        float angle = float(k) * GOLDEN_ANGLE;
        float2 offset_uv = float2(cos(angle), sin(angle)) * (r_k * inv_dims);
        float2 sample_uv = clamp(uv + offset_uv, half_texel, max_uv);

        float4 tap = coc_packed_in.SampleLevel(linear_sampler, sample_uv, 0.0);
        float3 tap_rgb = sanitize_hdr(tap.rgb);
        float tap_coc = sanitize_coc(tap.a, max_r);

        if (tap_coc < -COC_EPSILON) {
            // Near-field foreground tap: smoothly bleeds over sharper background behind it.
            float near_r = -tap_coc;
            float coverage = smoothstep(r_k - 0.5, r_k + 0.5, near_r);
            near_accum += tap_rgb * coverage;
            near_w_sum += coverage;
        } else if (center_coc > COC_EPSILON && tap_coc > COC_EPSILON) {
            // Far-field tap: strictly rejected when center is in-focus (`center_coc <= 0.25`)
            // and bounded by `min(tap_coc, center_coc)` to eliminate background halos on sharp edges.
            float eff_coc = min(tap_coc, center_coc);
            float coverage = smoothstep(r_k - 0.5, r_k + 0.5, eff_coc);
            bg_accum += tap_rgb * coverage;
            bg_w_sum += coverage;
        }
    }

    float3 bg_color = bg_accum / max(bg_w_sum, 1e-5);
    float3 out_color = bg_color;

    if (near_w_sum > 1e-4) {
        float3 near_color = near_accum / near_w_sum;
        float near_alpha = clamp(near_w_sum / 32.0, 0.0, 1.0);
        if (center_coc < -COC_EPSILON) {
            float center_near_blend = smoothstep(COC_EPSILON, 0.75, abs_center_coc);
            near_alpha = max(near_alpha, center_near_blend);
        }
        out_color = lerp(bg_color, near_color, near_alpha);
    }

    dof_color_out.Store(gid.xy, float4(sanitize_hdr(out_color), 1.0));
}
