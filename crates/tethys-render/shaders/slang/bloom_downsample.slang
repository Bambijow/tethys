// Canonical Slang-Core 13-Tap Jimenez HDR Bloom Downsample Pass (`bloom_downsample.slang`).
//
// Features:
//   - 13-tap Call of Duty: Advanced Warfare (Jimenez 2014) overlapping box downsample kernel
//   - Threshold-anchored C1 quadratic soft-knee prefilter on mip 0 (exact zero for SDR <= threshold)
//   - 5-group Karis luminance average (`1 / (1 + luma)`) on mip 0 to eliminate HDR firefly shimmer

struct BloomDownsampleUniform {
    float4 src_texel_size;   // [1/src_w, 1/src_h, src_w, src_h]
    float4 threshold_params; // [threshold, soft_knee, 0.0, 0.0]
    uint4 dims_flags;        // [dst_w, dst_h, is_first_mip, 0u]
};

[[vk::binding(0, 0)]] ConstantBuffer<BloomDownsampleUniform> bloom;
[[vk::binding(1, 0)]] Texture2D<float4> src_tex;
[[vk::binding(2, 0)]] SamplerState linear_sampler;
[[vk::binding(3, 0)]] [format("rgba16f")] WTexture2D<float4> dst_tex;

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

float luminance(float3 c) {
    return max(dot(c, float3(0.2126, 0.7152, 0.0722)), 0.0);
}

float3 prefilter_soft_knee(float3 c, float threshold, float soft_knee) {
    float3 safe_c = sanitize_hdr(c);
    float brightness = max(safe_c.r, max(safe_c.g, safe_c.b));
    float excess = brightness - threshold;
    if (excess <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float knee = threshold * clamp(soft_knee, 0.0, 1.0);
    float contrib = excess;
    if (knee > 1e-5) {
        if (excess < 2.0 * knee) {
            contrib = (excess * excess) / (4.0 * knee);
        } else {
            contrib = excess - knee;
        }
    }
    float scale = contrib / max(brightness, 1e-5);
    return safe_c * scale;
}

float3 sample_tap(float2 uv, float2 min_uv, float2 max_uv, uint is_first_mip, float threshold, float soft_knee) {
    float3 c = src_tex.SampleLevel(linear_sampler, clamp(uv, min_uv, max_uv), 0.0).rgb;
    if (is_first_mip != 0u) {
        return prefilter_soft_knee(c, threshold, soft_knee);
    }
    return sanitize_hdr(c);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_bloom_downsample(uint3 gid : SV_DispatchThreadID) {
    uint dst_w = bloom.dims_flags.x;
    uint dst_h = bloom.dims_flags.y;
    if (gid.x >= dst_w || gid.y >= dst_h) {
        return;
    }

    float2 uv = (float2(gid.xy) + float2(0.5, 0.5)) / float2(float(dst_w), float(dst_h));
    float x = bloom.src_texel_size.x;
    float y = bloom.src_texel_size.y;
    float2 min_uv = 0.5 * float2(x, y);
    float2 max_uv = float2(1.0, 1.0) - min_uv;

    uint is_first_mip = bloom.dims_flags.z;
    float threshold = max(bloom.threshold_params.x, 0.0);
    float soft_knee = clamp(bloom.threshold_params.y, 0.0, 1.0);

    // 13-tap Jimenez pattern:
    //   a . b . c
    //   . d . e .
    //   f . g . h
    //   . i . j .
    //   k . l . m
    float3 a = sample_tap(uv + float2(-2.0 * x,  2.0 * y), min_uv, max_uv, is_first_mip, threshold, soft_knee);
    float3 b = sample_tap(uv + float2( 0.0,      2.0 * y), min_uv, max_uv, is_first_mip, threshold, soft_knee);
    float3 c = sample_tap(uv + float2( 2.0 * x,  2.0 * y), min_uv, max_uv, is_first_mip, threshold, soft_knee);

    float3 d = sample_tap(uv + float2(-x,  y), min_uv, max_uv, is_first_mip, threshold, soft_knee);
    float3 e = sample_tap(uv + float2( x,  y), min_uv, max_uv, is_first_mip, threshold, soft_knee);

    float3 f = sample_tap(uv + float2(-2.0 * x, 0.0), min_uv, max_uv, is_first_mip, threshold, soft_knee);
    float3 g = sample_tap(uv,                         min_uv, max_uv, is_first_mip, threshold, soft_knee);
    float3 h = sample_tap(uv + float2( 2.0 * x, 0.0), min_uv, max_uv, is_first_mip, threshold, soft_knee);

    float3 i = sample_tap(uv + float2(-x, -y), min_uv, max_uv, is_first_mip, threshold, soft_knee);
    float3 j = sample_tap(uv + float2( x, -y), min_uv, max_uv, is_first_mip, threshold, soft_knee);

    float3 k = sample_tap(uv + float2(-2.0 * x, -2.0 * y), min_uv, max_uv, is_first_mip, threshold, soft_knee);
    float3 l = sample_tap(uv + float2( 0.0,     -2.0 * y), min_uv, max_uv, is_first_mip, threshold, soft_knee);
    float3 m = sample_tap(uv + float2( 2.0 * x, -2.0 * y), min_uv, max_uv, is_first_mip, threshold, soft_knee);

    float3 g0 = (d + e + i + j) * 0.25;
    float3 g1 = (a + b + f + g) * 0.25;
    float3 g2 = (b + c + g + h) * 0.25;
    float3 g3 = (f + g + k + l) * 0.25;
    float3 g4 = (g + h + l + m) * 0.25;

    float3 downsampled;
    if (is_first_mip != 0u) {
        // 5-group Karis luminance average (energy-conserving for uniform fields, anti-firefly on spikes).
        float w0 = 0.5 / (1.0 + luminance(g0));
        float w1 = 0.125 / (1.0 + luminance(g1));
        float w2 = 0.125 / (1.0 + luminance(g2));
        float w3 = 0.125 / (1.0 + luminance(g3));
        float w4 = 0.125 / (1.0 + luminance(g4));
        float w_sum = w0 + w1 + w2 + w3 + w4;
        downsampled = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w_sum, 1e-5);
    } else {
        downsampled = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
    }

    dst_tex.Store(gid.xy, float4(sanitize_hdr(downsampled), 1.0));
}
