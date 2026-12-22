struct BloomDownsampleUniform_std140_0
{
    @align(16) src_texel_size_0 : vec4<f32>,
    @align(16) threshold_params_0 : vec4<f32>,
    @align(16) dims_flags_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> bloom_0 : BloomDownsampleUniform_std140_0;
@binding(1) @group(0) var src_tex_0 : texture_2d<f32>;

@binding(2) @group(0) var linear_sampler_0 : sampler;

@binding(3) @group(0) var dst_tex_0 : texture_storage_2d<rgba16float, write>;

fn sanitize_hdr_channel_0( v_0 : f32) -> f32
{
    var _S1 : bool;
    if((v_0 > 0.0f))
    {
        _S1 = (v_0 < 65504.0f);
    }
    else
    {
        _S1 = false;
    }
    var _S2 : f32;
    if(_S1)
    {
        _S2 = v_0;
    }
    else
    {
        if((v_0 >= 65504.0f))
        {
            _S2 = 65504.0f;
        }
        else
        {
            _S2 = 0.0f;
        }
    }
    return _S2;
}

fn sanitize_hdr_0( rgb_0 : vec3<f32>) -> vec3<f32>
{
    return vec3<f32>(sanitize_hdr_channel_0(rgb_0.x), sanitize_hdr_channel_0(rgb_0.y), sanitize_hdr_channel_0(rgb_0.z));
}

fn prefilter_soft_knee_0( c_0 : vec3<f32>,  threshold_0 : f32,  soft_knee_0 : f32) -> vec3<f32>
{
    var safe_c_0 : vec3<f32> = sanitize_hdr_0(c_0);
    var _S3 : f32 = max(safe_c_0.x, max(safe_c_0.y, safe_c_0.z));
    var excess_0 : f32 = _S3 - threshold_0;
    if((excess_0 <= 0.0f))
    {
        return vec3<f32>(0.0f, 0.0f, 0.0f);
    }
    var knee_0 : f32 = threshold_0 * clamp(soft_knee_0, 0.0f, 1.0f);
    var contrib_0 : f32;
    if((knee_0 > 9.9999997473787516e-06f))
    {
        if((excess_0 < (2.0f * knee_0)))
        {
            contrib_0 = excess_0 * excess_0 / (4.0f * knee_0);
        }
        else
        {
            contrib_0 = excess_0 - knee_0;
        }
    }
    else
    {
        contrib_0 = excess_0;
    }
    return safe_c_0 * vec3<f32>((contrib_0 / max(_S3, 9.9999997473787516e-06f)));
}

fn sample_tap_0( uv_0 : vec2<f32>,  min_uv_0 : vec2<f32>,  max_uv_0 : vec2<f32>,  is_first_mip_0 : u32,  threshold_1 : f32,  soft_knee_1 : f32) -> vec3<f32>
{
    var c_1 : vec3<f32> = (textureSampleLevel((src_tex_0), (linear_sampler_0), (clamp(uv_0, min_uv_0, max_uv_0)), (0.0f))).xyz;
    if(is_first_mip_0 != u32(0))
    {
        return prefilter_soft_knee_0(c_1, threshold_1, soft_knee_1);
    }
    return sanitize_hdr_0(c_1);
}

fn luminance_0( c_2 : vec3<f32>) -> f32
{
    return max(dot(c_2, vec3<f32>(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f)), 0.0f);
}

@compute
@workgroup_size(8, 8, 1)
fn cs_bloom_downsample(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var dst_w_0 : u32 = bloom_0.dims_flags_0.x;
    var dst_h_0 : u32 = bloom_0.dims_flags_0.y;
    var _S4 : bool;
    if(((gid_0.x) >= dst_w_0))
    {
        _S4 = true;
    }
    else
    {
        _S4 = ((gid_0.y) >= dst_h_0);
    }
    if(_S4)
    {
        return;
    }
    var _S5 : vec2<u32> = gid_0.xy;
    var uv_1 : vec2<f32> = (vec2<f32>(_S5) + vec2<f32>(0.5f, 0.5f)) / vec2<f32>(f32(dst_w_0), f32(dst_h_0));
    var x_0 : f32 = bloom_0.src_texel_size_0.x;
    var y_0 : f32 = bloom_0.src_texel_size_0.y;
    var _S6 : vec2<f32> = vec2<f32>(x_0, y_0);
    var min_uv_1 : vec2<f32> = vec2<f32>(0.5f) * _S6;
    var max_uv_1 : vec2<f32> = vec2<f32>(1.0f, 1.0f) - min_uv_1;
    var is_first_mip_1 : u32 = bloom_0.dims_flags_0.z;
    var _S7 : f32 = max(bloom_0.threshold_params_0.x, 0.0f);
    var soft_knee_2 : f32 = clamp(bloom_0.threshold_params_0.y, 0.0f, 1.0f);
    var _S8 : f32 = -2.0f * x_0;
    var _S9 : f32 = 2.0f * y_0;
    var b_0 : vec3<f32> = sample_tap_0(uv_1 + vec2<f32>(0.0f, _S9), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2);
    var _S10 : f32 = 2.0f * x_0;
    var _S11 : f32 = - x_0;
    var f_0 : vec3<f32> = sample_tap_0(uv_1 + vec2<f32>(_S8, 0.0f), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2);
    var g_0 : vec3<f32> = sample_tap_0(uv_1, min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2);
    var h_0 : vec3<f32> = sample_tap_0(uv_1 + vec2<f32>(_S10, 0.0f), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2);
    var _S12 : f32 = - y_0;
    var _S13 : f32 = -2.0f * y_0;
    var l_0 : vec3<f32> = sample_tap_0(uv_1 + vec2<f32>(0.0f, _S13), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2);
    var _S14 : vec3<f32> = vec3<f32>(0.25f);
    var g0_0 : vec3<f32> = (sample_tap_0(uv_1 + vec2<f32>(_S11, y_0), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2) + sample_tap_0(uv_1 + _S6, min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2) + sample_tap_0(uv_1 + vec2<f32>(_S11, _S12), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2) + sample_tap_0(uv_1 + vec2<f32>(x_0, _S12), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2)) * _S14;
    var g1_0 : vec3<f32> = (sample_tap_0(uv_1 + vec2<f32>(_S8, _S9), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2) + b_0 + f_0 + g_0) * _S14;
    var g2_0 : vec3<f32> = (b_0 + sample_tap_0(uv_1 + vec2<f32>(_S10, _S9), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2) + g_0 + h_0) * _S14;
    var g3_0 : vec3<f32> = (f_0 + g_0 + sample_tap_0(uv_1 + vec2<f32>(_S8, _S13), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2) + l_0) * _S14;
    var g4_0 : vec3<f32> = (g_0 + h_0 + l_0 + sample_tap_0(uv_1 + vec2<f32>(_S10, _S13), min_uv_1, max_uv_1, is_first_mip_1, _S7, soft_knee_2)) * _S14;
    var downsampled_0 : vec3<f32>;
    if(is_first_mip_1 != u32(0))
    {
        var w0_0 : f32 = 0.5f / (1.0f + luminance_0(g0_0));
        var w1_0 : f32 = 0.125f / (1.0f + luminance_0(g1_0));
        var w2_0 : f32 = 0.125f / (1.0f + luminance_0(g2_0));
        var w3_0 : f32 = 0.125f / (1.0f + luminance_0(g3_0));
        var w4_0 : f32 = 0.125f / (1.0f + luminance_0(g4_0));
        downsampled_0 = (g0_0 * vec3<f32>(w0_0) + g1_0 * vec3<f32>(w1_0) + g2_0 * vec3<f32>(w2_0) + g3_0 * vec3<f32>(w3_0) + g4_0 * vec3<f32>(w4_0)) / vec3<f32>(max(w0_0 + w1_0 + w2_0 + w3_0 + w4_0, 9.9999997473787516e-06f));
    }
    else
    {
        downsampled_0 = g0_0 * vec3<f32>(0.5f) + (g1_0 + g2_0 + g3_0 + g4_0) * vec3<f32>(0.125f);
    }
    textureStore((dst_tex_0), (_S5), (vec4<f32>(sanitize_hdr_0(downsampled_0), 1.0f)));
    return;
}

