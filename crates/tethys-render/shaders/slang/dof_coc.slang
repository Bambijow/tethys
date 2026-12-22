// Canonical Slang-Core Resolution-Normalized Tilt-Shift Bokeh DoF CoC Pass (`dof_coc.slang`).
//
// Computes signed Circle of Confusion (in physical pixels, scaled by `viewport_height / 1080.0`
// and hard-clamped to `[-16.0, +16.0]` px) combining thin-lens depth defocus around
// `focus_distance` and Scheimpflug vertical tilt-shift around `focus_center_y` with a C1-smooth
// focal-band depth deadzone (`0.04 * (1.0 - tilt_smooth)`).
//
// Supports BOTH hardware `Depth32Float` (`depth_is_linear == 0u`) and TSR `R32Float` linear depth
// (`depth_is_linear != 0u`) via non-filtering `Texture2D<float>::Load`.

struct DofUniform {
    float4 dims_inv;      // [width, height, 1/width, 1/height]
    float4 camera_params; // [near, far, focus_distance, authored_max_blur_radius_px]
    float4 lens_params;   // [focus_center_y, focus_band_half_height, aperture_f_stop, focal_length_mm]
    float4 tilt_params;   // [tilt_strength, 0.0, 0.0, 0.0]
    uint4 flags;          // [width_u, height_u, is_ortho_u, depth_is_linear_u]
};

[[vk::binding(0, 0)]] ConstantBuffer<DofUniform> dof;
[[vk::binding(1, 0)]] Texture2D<float4> hdr_color_tex;
[[vk::binding(2, 0)]] Texture2D<float> depth_tex;
[[vk::binding(3, 0)]] [format("rgba16f")] WTexture2D<float4> coc_packed_out;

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

float linearize_dof_depth(float raw_d, float near_z, float far_z, uint is_ortho, uint depth_is_linear) {
    if (depth_is_linear != 0u) {
        return raw_d;
    }
    if (raw_d >= 1.0) {
        return far_z;
    }
    if (is_ortho != 0u) {
        return near_z + raw_d * (far_z - near_z);
    }
    float denom = max(far_z - raw_d * (far_z - near_z), 1e-6);
    return (near_z * far_z) / denom;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_dof_coc(uint3 gid : SV_DispatchThreadID) {
    uint width = dof.flags.x;
    uint height = dof.flags.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    int2 px = int2(gid.xy);
    float3 hdr_rgb = sanitize_hdr(hdr_color_tex.Load(int3(px, 0)).rgb);

    float authored_max_r = max(dof.camera_params.w, 0.0);
    float scale_h = max(float(height), 1.0) / 1080.0;
    float max_r = clamp(authored_max_r * scale_h, 0.0, 16.0);

    if (max_r <= 0.0) {
        coc_packed_out.Store(gid.xy, float4(hdr_rgb, 0.0));
        return;
    }

    float raw_d = depth_tex.Load(int3(px, 0));
    float near_z = dof.camera_params.x;
    float far_z = dof.camera_params.y;
    float linear_z = linearize_dof_depth(raw_d, near_z, far_z, dof.flags.z, dof.flags.w);

    float center_y = clamp(dof.lens_params.x, 0.0, 1.0);
    float uv_y = clamp((float(gid.y) + 0.5) * dof.dims_inv.w, 0.0, 1.0);
    float dy = abs(uv_y - center_y);
    float band = clamp(dof.lens_params.y, 0.0, 0.5);

    float tilt_norm = 0.0;
    if (dy > band) {
        tilt_norm = clamp((dy - band) / max(0.5 - band, 1e-4), 0.0, 1.0);
    }
    float tilt_smooth = tilt_norm * tilt_norm * (3.0 - 2.0 * tilt_norm);

    float tilt_sign = 0.0;
    if (uv_y < center_y) {
        tilt_sign = 1.0;
    } else if (uv_y > center_y) {
        tilt_sign = -1.0;
    }
    float tilt_strength = clamp(dof.tilt_params.x, 0.0, 2.0);
    float coc_tilt = tilt_sign * tilt_smooth * tilt_strength * max_r;

    float safe_near = max(near_z, 1e-4);
    float safe_z = max(linear_z, safe_near);
    float safe_focus = max(dof.camera_params.z, safe_near);

    float raw_rel_defocus = (safe_z - safe_focus) / safe_z;
    float deadzone = 0.04 * (1.0 - tilt_smooth);
    float abs_defocus = abs(raw_rel_defocus);
    float rel_defocus = 0.0;
    if (abs_defocus > deadzone) {
        float defocus_sign = raw_rel_defocus >= 0.0 ? 1.0 : -1.0;
        rel_defocus = defocus_sign * ((abs_defocus - deadzone) / (1.0 - deadzone));
    }

    float aperture = clamp(dof.lens_params.z, 0.7, 32.0);
    float focal_mm = clamp(dof.lens_params.w, 10.0, 300.0);
    float lens_scale = (focal_mm / 50.0) / (aperture / 2.8);
    float coc_depth = rel_defocus * lens_scale * max_r;

    float coc_px = clamp(coc_depth + coc_tilt, -max_r, max_r);
    coc_packed_out.Store(gid.xy, float4(hdr_rgb, coc_px));
}
