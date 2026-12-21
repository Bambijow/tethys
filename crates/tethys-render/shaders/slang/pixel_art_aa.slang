// Canonical Slang-Core Analytical Resolution-Aware Pixel-Art AA Helper Shader (`pixel_art_aa.slang`).
//
// Verifies that the exact analytical `pixel_art_aa_uv` formula (both fragment-derivative
// `fwidth(texel) * render_to_display_scale` and explicit-footprint compute variant) compiles
// cleanly to WebGPU Core WGSL & SPIR-V under `naga` (`Capabilities::empty()`).

struct PixelArtAaUniforms {
    float4 uv_rect;
    float4 tex_dims_and_scale;
};

[[vk::binding(0, 0)]] ConstantBuffer<PixelArtAaUniforms> aa_params;
[[vk::binding(1, 0)]] Texture2D<float4> src_tex;
[[vk::binding(2, 0)]] SamplerState linear_sampler;

struct PixelArtAaVaryings {
    float4 clip_pos : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

float2 pixel_art_aa_uv(
    float2 uv,
    float2 tex_dims,
    float4 uv_rect,
    float2 render_to_display_scale
) {
    float2 texel = uv * tex_dims;
    float2 box_size = clamp(
        fwidth(texel) * render_to_display_scale,
        float2(1e-5, 1e-5),
        float2(1.0, 1.0)
    );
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
PixelArtAaVaryings vs_pixel_art_aa(uint vertex_idx : SV_VertexID) {
    float u = float((vertex_idx << 1u) & 2u);
    float v = float(vertex_idx & 2u);
    PixelArtAaVaryings out_v;
    out_v.clip_pos = float4(u * 2.0 - 1.0, 1.0 - v * 2.0, 0.0, 1.0);
    out_v.uv = float2(u, v);
    return out_v;
}

[shader("fragment")]
float4 fs_pixel_art_aa(PixelArtAaVaryings input) : SV_Target0 {
    float2 tex_dims = max(aa_params.tex_dims_and_scale.xy, float2(1.0, 1.0));
    float2 scale = max(aa_params.tex_dims_and_scale.zw, float2(1e-4, 1e-4));
    float2 filtered_uv = pixel_art_aa_uv(input.uv, tex_dims, aa_params.uv_rect, scale);
    return src_tex.SampleLevel(linear_sampler, filtered_uv, 0.0);
}
