// Canonical Slang-Core Non-Feedback RCAS Sharpening Pass (`tsr_sharpen.slang`).
//
// Reads the unsharpened resolved HDR history written by `tsr_resolve.slang` and writes
// lightly RCAS-sharpened HDR into `sharpened_output_tex` without feeding back into history.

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
[[vk::binding(1, 0)]] Texture2D<float4> history_resolved_tex;
[[vk::binding(2, 0)]] [format("rgba16f")] WTexture2D<float4> sharpened_output_tex;

float rcas_compressed_luma(float3 rgb) {
    float luma = max(dot(rgb, float3(0.2126, 0.7152, 0.0722)), 0.0);
    return luma / (1.0 + luma);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_tsr_sharpen(uint3 gid : SV_DispatchThreadID) {
    uint disp_w = uint(tsr.display_size.x);
    uint disp_h = uint(tsr.display_size.y);
    if (gid.x >= disp_w || gid.y >= disp_h) {
        return;
    }

    int2 max_coord = int2(max(int(disp_w) - 1, 0), max(int(disp_h) - 1, 0));
    int2 p = int2(gid.xy);

    float4 center = history_resolved_tex.Load(int3(p, 0));
    float strength = clamp(tsr.params.z, 0.0, 1.0);
    if (strength <= 1e-4) {
        sharpened_output_tex.Store(gid.xy, center);
        return;
    }

    float3 north = history_resolved_tex.Load(int3(clamp(p + int2(0, -1), int2(0, 0), max_coord), 0)).rgb;
    float3 south = history_resolved_tex.Load(int3(clamp(p + int2(0, 1), int2(0, 0), max_coord), 0)).rgb;
    float3 west = history_resolved_tex.Load(int3(clamp(p + int2(-1, 0), int2(0, 0), max_coord), 0)).rgb;
    float3 east = history_resolved_tex.Load(int3(clamp(p + int2(1, 0), int2(0, 0), max_coord), 0)).rgb;

    float lc = rcas_compressed_luma(center.rgb);
    float ln = rcas_compressed_luma(north);
    float ls = rcas_compressed_luma(south);
    float lw = rcas_compressed_luma(west);
    float le = rcas_compressed_luma(east);

    float min_l = min(lc, min(min(ln, ls), min(lw, le)));
    float max_l = max(lc, max(max(ln, ls), max(lw, le)));
    float amp = sqrt(clamp(min(min_l, 1.0 - max_l) / max(max_l, 1e-4), 0.0, 1.0));
    float w = -0.1875 * strength * amp;

    float3 filtered = (center.rgb + w * (north + south + west + east)) / max(1.0 + 4.0 * w, 0.25);
    sharpened_output_tex.Store(gid.xy, float4(max(filtered, float3(0.0, 0.0, 0.0)), center.a));
}
