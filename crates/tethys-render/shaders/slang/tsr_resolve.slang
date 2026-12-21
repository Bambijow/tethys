// Canonical Slang-Core 100% MIT Temporal Super-Resolution Resolve Pass (`tsr_resolve.slang`).
//
// Features:
//   - 3x3 closest-depth velocity dilation & 3x3 reactive-mask propagation
//   - Analytical skybox velocity reconstruction via unjittered `prev_view_proj * inv_curr_view_proj`
//   - Unjittered current-frame 5-tap Catmull-Rom sampling (`curr_uv = uv + jitter_uv`)
//   - Persistent linear-depth disocclusion validation (manual 2x2 bilinear loads on `r32float`)
//   - YCoCg variance clipping (`mu +/- gamma * sigma`, bounded by 3x3 neighborhood min/max)
//   - Reactive mask history rejection (`reactive >= 0.99 => history_weight = 0.0`)
//   - Karis luminance-weighted temporal accumulation into unsharpened ping-pong history

struct TsrUniforms {
    float4x4 curr_clip_to_prev_clip;
    float4 render_size;
    float4 display_size;
    float4 jitter_px_uv;
    float4 z_params;
    float4 params;
    uint4 flags;
};

[[vk::binding(0, 0)]] ConstantBuffer<TsrUniforms> tsr;
[[vk::binding(1, 0)]] Texture2D<float4> curr_hdr_tex;
[[vk::binding(2, 0)]] Texture2D<float> curr_depth_tex;
[[vk::binding(3, 0)]] Texture2D<float4> motion_vectors_tex;
[[vk::binding(4, 0)]] Texture2D<float> reactive_mask_tex;
[[vk::binding(5, 0)]] Texture2D<float4> history_color_read;
[[vk::binding(6, 0)]] Texture2D<float> history_linear_depth_read;
[[vk::binding(7, 0)]] SamplerState linear_sampler;
[[vk::binding(8, 0)]] [format("rgba16f")] WTexture2D<float4> history_color_write;
[[vk::binding(9, 0)]] [format("r32f")] WTexture2D<float> history_linear_depth_write;

float linearize_depth(float raw_depth, float4 z_params) {
    float near_z = z_params.x;
    float far_z = z_params.y;
    if (z_params.z > 0.5) {
        return near_z + raw_depth * (far_z - near_z);
    }
    float denom = max(far_z - raw_depth * (far_z - near_z), 1e-6);
    return (near_z * far_z) / denom;
}

float3 rgb_to_ycocg(float3 rgb) {
    float y = 0.25 * rgb.r + 0.5 * rgb.g + 0.25 * rgb.b;
    float co = 0.5 * rgb.r - 0.5 * rgb.b;
    float cg = -0.25 * rgb.r + 0.5 * rgb.g - 0.25 * rgb.b;
    return float3(y, co, cg);
}

float3 ycocg_to_rgb(float3 ycocg) {
    float tmp = ycocg.x - ycocg.z;
    float r = tmp + ycocg.y;
    float g = ycocg.x + ycocg.z;
    float b = tmp - ycocg.y;
    return max(float3(r, g, b), float3(0.0, 0.0, 0.0));
}

float3 clip_aabb_ycocg(float3 aabb_min, float3 aabb_max, float3 history) {
    float3 center = 0.5 * (aabb_max + aabb_min);
    float3 extents = 0.5 * (aabb_max - aabb_min) + float3(1e-5, 1e-5, 1e-5);
    float3 offset = history - center;
    float3 ts = abs(offset / extents);
    float max_t = max(ts.x, max(ts.y, ts.z));
    if (max_t > 1.0) {
        return center + offset / max_t;
    }
    return history;
}

float3 sample_catmull_rom_5tap(
    Texture2D<float4> tex,
    SamplerState samp,
    float2 uv,
    float2 tex_size,
    float2 inv_tex_size
) {
    float2 sample_pos = uv * tex_size;
    float2 tex_pos1 = floor(sample_pos - float2(0.5, 0.5)) + float2(0.5, 0.5);
    float2 f = sample_pos - tex_pos1;

    float2 w0 = f * (float2(-0.5, -0.5) + f * (float2(1.0, 1.0) - 0.5 * f));
    float2 w1 = float2(1.0, 1.0) + f * f * (float2(-2.5, -2.5) + 1.5 * f);
    float2 w2 = f * (float2(0.5, 0.5) + f * (float2(2.0, 2.0) - 1.5 * f));
    float2 w3 = f * f * (float2(-0.5, -0.5) + 0.5 * f);

    float2 w12 = w1 + w2;
    float2 offset12 = w2 / max(w12, float2(1e-5, 1e-5));

    float2 tex_pos0 = (tex_pos1 - float2(1.0, 1.0)) * inv_tex_size;
    float2 tex_pos3 = (tex_pos1 + float2(2.0, 2.0)) * inv_tex_size;
    float2 tex_pos12 = (tex_pos1 + offset12) * inv_tex_size;

    float2 min_uv = 0.5 * inv_tex_size;
    float2 max_uv = float2(1.0, 1.0) - min_uv;

    float w_t = w12.x * w0.y;
    float w_l = w0.x * w12.y;
    float w_c = w12.x * w12.y;
    float w_r = w3.x * w12.y;
    float w_b = w12.x * w3.y;

    float3 result = float3(0.0, 0.0, 0.0);
    result += tex.SampleLevel(samp, clamp(float2(tex_pos12.x, tex_pos0.y), min_uv, max_uv), 0.0).rgb * w_t;
    result += tex.SampleLevel(samp, clamp(float2(tex_pos0.x, tex_pos12.y), min_uv, max_uv), 0.0).rgb * w_l;
    result += tex.SampleLevel(samp, clamp(float2(tex_pos12.x, tex_pos12.y), min_uv, max_uv), 0.0).rgb * w_c;
    result += tex.SampleLevel(samp, clamp(float2(tex_pos3.x, tex_pos12.y), min_uv, max_uv), 0.0).rgb * w_r;
    result += tex.SampleLevel(samp, clamp(float2(tex_pos12.x, tex_pos3.y), min_uv, max_uv), 0.0).rgb * w_b;

    float weight_sum = w_t + w_l + w_c + w_r + w_b;
    return max(result / max(weight_sum, 1e-5), float3(0.0, 0.0, 0.0));
}

float min_history_depth_error_3x3(float2 uv, int2 max_coord, float2 disp_size, float expected_z) {
    int2 center_p = clamp(int2(floor(uv * disp_size)), int2(0, 0), max_coord);
    float min_err = 1e9;
    for (int dy = -1; dy <= 1; dy = dy + 1) {
        for (int dx = -1; dx <= 1; dx = dx + 1) {
            int2 c = clamp(center_p + int2(dx, dy), int2(0, 0), max_coord);
            float d = history_linear_depth_read.Load(int3(c, 0));
            min_err = min(min_err, abs(d - expected_z));
        }
    }
    return min_err;
}

float max_history_depth_3x3(float2 uv, int2 max_coord, float2 disp_size) {
    int2 center_p = clamp(int2(floor(uv * disp_size)), int2(0, 0), max_coord);
    float max_d = 0.0;
    for (int dy = -1; dy <= 1; dy = dy + 1) {
        for (int dx = -1; dx <= 1; dx = dx + 1) {
            int2 c = clamp(center_p + int2(dx, dy), int2(0, 0), max_coord);
            float d = history_linear_depth_read.Load(int3(c, 0));
            max_d = max(max_d, d);
        }
    }
    return max_d;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_tsr_resolve(uint3 gid : SV_DispatchThreadID) {
    uint disp_w = uint(tsr.display_size.x);
    uint disp_h = uint(tsr.display_size.y);
    if (gid.x >= disp_w || gid.y >= disp_h) {
        return;
    }

    int2 max_render_coord = int2(max(int(tsr.render_size.x) - 1, 0), max(int(tsr.render_size.y) - 1, 0));
    int2 max_display_coord = int2(max(int(disp_w) - 1, 0), max(int(disp_h) - 1, 0));

    float2 uv = (float2(gid.xy) + float2(0.5, 0.5)) * tsr.display_size.zw;
    float2 jitter_uv = tsr.jitter_px_uv.zw;
    float2 min_render_uv = 0.5 * tsr.render_size.zw;
    float2 max_render_uv = float2(1.0, 1.0) - min_render_uv;
    float2 curr_uv = clamp(uv + jitter_uv, min_render_uv, max_render_uv);

    int2 center_px = clamp(int2(floor(curr_uv * tsr.render_size.xy)), int2(0, 0), max_render_coord);

    // 1. 3x3 closest-depth velocity dilation + reactive propagation + YCoCg variance box.
    float best_depth = 1.0;
    int2 best_coord = center_px;
    float max_reactive = 0.0;

    float3 m1 = float3(0.0, 0.0, 0.0);
    float3 m2 = float3(0.0, 0.0, 0.0);
    float3 min_ycocg = float3(1e6, 1e6, 1e6);
    float3 max_ycocg = float3(-1e6, -1e6, -1e6);
    float3 min_rgb = float3(1e6, 1e6, 1e6);
    float3 max_rgb = float3(0.0, 0.0, 0.0);

    for (int dy = -1; dy <= 1; dy = dy + 1) {
        for (int dx = -1; dx <= 1; dx = dx + 1) {
            int2 p = clamp(center_px + int2(dx, dy), int2(0, 0), max_render_coord);
            float d = curr_depth_tex.Load(int3(p, 0));
            if (d < best_depth) {
                best_depth = d;
                best_coord = p;
            }
            float r = reactive_mask_tex.Load(int3(p, 0));
            max_reactive = max(max_reactive, r);

            float3 c = max(curr_hdr_tex.Load(int3(p, 0)).rgb, float3(0.0, 0.0, 0.0));
            min_rgb = min(min_rgb, c);
            max_rgb = max(max_rgb, c);

            float3 ycc = rgb_to_ycocg(c);
            m1 += ycc;
            m2 += ycc * ycc;
            min_ycocg = min(min_ycocg, ycc);
            max_ycocg = max(max_ycocg, ycc);
        }
    }

    float center_depth = curr_depth_tex.Load(int3(center_px, 0));
    float center_linear_z = linearize_depth(center_depth, tsr.z_params);

    float center_reactive = reactive_mask_tex.Load(int3(center_px, 0));
    float reactive = max_reactive > 0.5 ? max(center_reactive, max_reactive) : center_reactive;

    float4 center_mv = motion_vectors_tex.Load(int3(center_px, 0));
    float4 mv = motion_vectors_tex.Load(int3(best_coord, 0));
    bool center_is_foreground = center_mv.w >= 0.5;
    bool is_foreground = mv.w >= 0.5;
    bool sky_behind_prev = false;

    // 2. Analytical skybox velocity reconstruction when `mv.w < 0.5` (`valid == 0.0`).
    if (!is_foreground) {
        if (tsr.flags.x != 0u) {
            mv.xy = float2(0.0, 0.0);
        } else {
            float4 curr_ndc = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
            float4 prev_clip = mul(tsr.curr_clip_to_prev_clip, curr_ndc);
            if (prev_clip.w > 1e-6) {
                float2 prev_ndc = prev_clip.xy / prev_clip.w;
                float2 sky_prev_uv = float2(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
                mv.xy = sky_prev_uv - uv;
            } else {
                mv.xy = float2(0.0, 0.0);
                sky_behind_prev = true;
            }
        }
    }

    // 3. Unjittered current-frame sample (ring-free 5-tap Catmull-Rom clamped to 3x3 RGB bounds).
    float3 curr_color_raw = sample_catmull_rom_5tap(
        curr_hdr_tex,
        linear_sampler,
        curr_uv,
        tsr.render_size.xy,
        tsr.render_size.zw
    );
    float3 curr_color = clamp(curr_color_raw, min_rgb, max_rgb);
    float3 curr_ycocg = rgb_to_ycocg(curr_color);

    float inv9 = 1.0 / 9.0;
    float3 mean_ycc = m1 * inv9;
    float3 variance = max(m2 * inv9 - mean_ycc * mean_ycc, float3(0.0, 0.0, 0.0));
    float3 sigma = sqrt(variance);
    float gamma = max(tsr.params.y, 0.5);
    float3 box_min = min(max(min_ycocg, mean_ycc - gamma * sigma), curr_ycocg);
    float3 box_max = max(min(max_ycocg, mean_ycc + gamma * sigma), curr_ycocg);

    // 4. Reproject previous history & validate bounds / disocclusion / reactive override.
    float2 prev_uv = uv + mv.xy;
    bool in_bounds = prev_uv.x >= 0.0 && prev_uv.x <= 1.0 && prev_uv.y >= 0.0 && prev_uv.y <= 1.0;
    bool history_valid = (tsr.flags.x == 0u) && in_bounds && !sky_behind_prev;

    if (history_valid) {
        if (center_is_foreground) {
            float expected_prev_z = center_linear_z + center_mv.z;
            float disocc_tol = max(tsr.params.w, 0.05 * abs(center_linear_z));
            float min_err = min_history_depth_error_3x3(
                prev_uv,
                max_display_coord,
                tsr.display_size.xy,
                expected_prev_z
            );
            if (min_err > disocc_tol) {
                history_valid = false;
            }
        } else {
            // Reject stale foreground history behind newly uncovered sky pixels.
            float max_prev_z = max_history_depth_3x3(
                prev_uv,
                max_display_coord,
                tsr.display_size.xy
            );
            if (max_prev_z < tsr.z_params.y * 0.95) {
                history_valid = false;
            }
        }
    }

    float history_weight = 0.0;
    float3 clipped_hist_rgb = curr_color;
    if (history_valid && reactive < 0.99) {
        float3 hist_rgb = sample_catmull_rom_5tap(
            history_color_read,
            linear_sampler,
            prev_uv,
            tsr.display_size.xy,
            tsr.display_size.zw
        );
        float3 hist_ycc = rgb_to_ycocg(hist_rgb);
        float3 clipped_ycc = clip_aabb_ycocg(box_min, box_max, hist_ycc);
        clipped_hist_rgb = ycocg_to_rgb(clipped_ycc);
        history_weight = clamp(tsr.params.x, 0.0, 0.99) * (1.0 - clamp(reactive, 0.0, 1.0));
    }

    // 5. Karis luminance-weighted temporal resolve (unsharpened history writeback).
    float luma_curr = max(dot(curr_color, float3(0.2126, 0.7152, 0.0722)), 0.0);
    float luma_hist = max(dot(clipped_hist_rgb, float3(0.2126, 0.7152, 0.0722)), 0.0);
    float w_curr = (1.0 - history_weight) / (1.0 + luma_curr);
    float w_hist = history_weight / (1.0 + luma_hist);
    float3 resolved = (curr_color * w_curr + clipped_hist_rgb * w_hist) / max(w_curr + w_hist, 1e-5);

    history_color_write.Store(gid.xy, float4(max(resolved, float3(0.0, 0.0, 0.0)), 1.0));
    history_linear_depth_write.Store(gid.xy, center_linear_z);
}
