// Canonical Slang-Core 9-Tap 3x3 Tent-Filter Bloom Progressive Upsample (`bloom_upsample.slang`).
//
// Upsamples `lower_mip_tex` via a 3x3 tent filter (weights [1 2 1; 2 4 2; 1 2 1] / 16) scaled
// by `filter_radius` in lower-mip texels, and adds `current_down_mip_tex` into disjoint
// `dst_up_mip` (`Rgba16Float`).

struct BloomUpsampleUniform {
    float4 lower_texel_size_radius; // [1/lower_w, 1/lower_h, filter_radius, 0.0]
    uint4 dst_dims_flags;           // [dst_w, dst_h, add_upsampled, 0u]
};

[[vk::binding(0, 0)]] ConstantBuffer<BloomUpsampleUniform> bloom;
[[vk::binding(1, 0)]] Texture2D<float4> lower_mip_tex;
[[vk::binding(2, 0)]] Texture2D<float4> current_down_mip_tex;
[[vk::binding(3, 0)]] SamplerState linear_sampler;
[[vk::binding(4, 0)]] [format("rgba16f")] WTexture2D<float4> dst_up_mip;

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

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bloom_upsample(uint3 gid : SV_DispatchThreadID) {
    uint dst_w = bloom.dst_dims_flags.x;
    uint dst_h = bloom.dst_dims_flags.y;
    if (gid.x >= dst_w || gid.y >= dst_h) {
        return;
    }

    float3 current_down = sanitize_hdr(current_down_mip_tex.Load(int3(int2(gid.xy), 0)).rgb);

    if (bloom.dst_dims_flags.z == 0u) {
        dst_up_mip.Store(gid.xy, float4(current_down, 1.0));
        return;
    }

    float2 uv = (float2(gid.xy) + float2(0.5, 0.5)) / float2(float(dst_w), float(dst_h));
    float2 lower_texel = bloom.lower_texel_size_radius.xy;
    float radius = clamp(bloom.lower_texel_size_radius.z, 0.25, 4.0);
    float x = lower_texel.x * radius;
    float y = lower_texel.y * radius;
    float2 min_uv = 0.5 * lower_texel;
    float2 max_uv = float2(1.0, 1.0) - min_uv;

    float3 a = sanitize_hdr(lower_mip_tex.SampleLevel(linear_sampler, clamp(uv + float2(-x,  y), min_uv, max_uv), 0.0).rgb);
    float3 b = sanitize_hdr(lower_mip_tex.SampleLevel(linear_sampler, clamp(uv + float2(0.0, y), min_uv, max_uv), 0.0).rgb);
    float3 c = sanitize_hdr(lower_mip_tex.SampleLevel(linear_sampler, clamp(uv + float2( x,  y), min_uv, max_uv), 0.0).rgb);

    float3 d = sanitize_hdr(lower_mip_tex.SampleLevel(linear_sampler, clamp(uv + float2(-x, 0.0), min_uv, max_uv), 0.0).rgb);
    float3 e = sanitize_hdr(lower_mip_tex.SampleLevel(linear_sampler, clamp(uv,                  min_uv, max_uv), 0.0).rgb);
    float3 f = sanitize_hdr(lower_mip_tex.SampleLevel(linear_sampler, clamp(uv + float2( x, 0.0), min_uv, max_uv), 0.0).rgb);

    float3 g = sanitize_hdr(lower_mip_tex.SampleLevel(linear_sampler, clamp(uv + float2(-x, -y), min_uv, max_uv), 0.0).rgb);
    float3 h = sanitize_hdr(lower_mip_tex.SampleLevel(linear_sampler, clamp(uv + float2(0.0,-y), min_uv, max_uv), 0.0).rgb);
    float3 i = sanitize_hdr(lower_mip_tex.SampleLevel(linear_sampler, clamp(uv + float2( x, -y), min_uv, max_uv), 0.0).rgb);

    float3 upsampled = (e * 4.0 + (b + d + f + h) * 2.0 + (a + c + g + i)) * (1.0 / 16.0);
    float3 combined = sanitize_hdr(current_down + upsampled);
    dst_up_mip.Store(gid.xy, float4(combined, 1.0));
}
