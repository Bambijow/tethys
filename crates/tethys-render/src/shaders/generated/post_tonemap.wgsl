@binding(1) @group(0) var hdr_color_tex_0 : texture_2d<f32>;

struct PostTonemapUniform_std140_0
{
    @align(16) is_pure_2d_0 : u32,
    @align(4) output_needs_srgb_encode_0 : u32,
    @align(8) exposure_0 : f32,
    @align(4) debug_view_0 : u32,
    @align(16) tonemap_operator_0 : u32,
    @align(4) bloom_intensity_0 : f32,
    @align(8) bloom_enabled_0 : u32,
    @align(4) _pad_0 : u32,
};

@binding(0) @group(0) var<uniform> tonemap_0 : PostTonemapUniform_std140_0;
@binding(3) @group(0) var bloom_tex_0 : texture_2d<f32>;

@binding(2) @group(0) var hdr_color_sampler_0 : sampler;

struct TonemapVaryings_0
{
    @builtin(position) clip_pos_0 : vec4<f32>,
    @location(0) uv_0 : vec2<f32>,
};

@vertex
fn vs_tonemap(@builtin(vertex_index) vertex_idx_0 : u32) -> TonemapVaryings_0
{
    var u_0 : f32 = f32((((vertex_idx_0 << (u32(1)))) & (u32(2))));
    var v_0 : f32 = f32((vertex_idx_0 & (u32(2))));
    var out_v_0 : TonemapVaryings_0;
    out_v_0.clip_pos_0 = vec4<f32>(u_0 * 2.0f - 1.0f, 1.0f - v_0 * 2.0f, 0.0f, 1.0f);
    out_v_0.uv_0 = vec2<f32>(u_0, v_0);
    return out_v_0;
}

fn srgb_to_linear_channel_0( s_0 : f32) -> f32
{
    var x_0 : f32 = clamp(s_0, 0.0f, 1.0f);
    if((x_0 <= 0.040449999272823334f))
    {
        return x_0 / 12.920000076293945f;
    }
    return pow((x_0 + 0.054999999701976776f) / 1.0549999475479126f, 2.4000000953674316f);
}

fn srgb_to_linear_0( rgb_0 : vec3<f32>) -> vec3<f32>
{
    return vec3<f32>(srgb_to_linear_channel_0(rgb_0.x), srgb_to_linear_channel_0(rgb_0.y), srgb_to_linear_channel_0(rgb_0.z));
}

fn sanitize_nonneg_0( v_1 : f32) -> f32
{
    var _S1 : bool;
    if((v_1 > 0.0f))
    {
        _S1 = (v_1 < 65504.0f);
    }
    else
    {
        _S1 = false;
    }
    var _S2 : f32;
    if(_S1)
    {
        _S2 = v_1;
    }
    else
    {
        if((v_1 >= 65504.0f))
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

fn sanitize_nonneg3_0( rgb_1 : vec3<f32>) -> vec3<f32>
{
    return vec3<f32>(sanitize_nonneg_0(rgb_1.x), sanitize_nonneg_0(rgb_1.y), sanitize_nonneg_0(rgb_1.z));
}

fn tonemap_aces_filmic_0( linear_rgb_0 : vec3<f32>) -> vec3<f32>
{
    var x_1 : vec3<f32> = sanitize_nonneg3_0(linear_rgb_0);
    return clamp(x_1 * (vec3<f32>(2.5099999904632568f) * x_1 + vec3<f32>(0.029999999329447746f)) / (x_1 * (vec3<f32>(2.4300000667572021f) * x_1 + vec3<f32>(0.5899999737739563f)) + vec3<f32>(0.14000000059604645f)), vec3<f32>(0.0f, 0.0f, 0.0f), vec3<f32>(1.0f, 1.0f, 1.0f));
}

fn tonemap_neutral_0( linear_rgb_1 : vec3<f32>) -> vec3<f32>
{
    var color_0 : vec3<f32> = sanitize_nonneg3_0(linear_rgb_1);
    var _S3 : f32 = min(color_0.x, min(color_0.y, color_0.z));
    var offset_0 : f32;
    if((_S3 < 0.079999998211860657f))
    {
        offset_0 = _S3 - 6.25f * _S3 * _S3;
    }
    else
    {
        offset_0 = 0.039999999105930328f;
    }
    var color_1 : vec3<f32> = color_0 - vec3<f32>(offset_0, offset_0, offset_0);
    var _S4 : f32 = max(color_1.x, max(color_1.y, color_1.z));
    if((_S4 < 0.75999999046325684f))
    {
        return clamp(color_1, vec3<f32>(0.0f, 0.0f, 0.0f), vec3<f32>(1.0f, 1.0f, 1.0f));
    }
    var new_peak_0 : f32 = 1.0f - 0.057600002735853195f / (_S4 + 0.24000000953674316f - 0.75999999046325684f);
    return clamp(mix(color_1 * vec3<f32>((new_peak_0 / _S4)), vec3<f32>(new_peak_0, new_peak_0, new_peak_0), vec3<f32>((1.0f - 1.0f / (0.15000000596046448f * (_S4 - new_peak_0) + 1.0f)))), vec3<f32>(0.0f, 0.0f, 0.0f), vec3<f32>(1.0f, 1.0f, 1.0f));
}

fn agx_default_contrast_approx_0( x_2 : vec3<f32>) -> vec3<f32>
{
    var x2_0 : vec3<f32> = x_2 * x_2;
    var x4_0 : vec3<f32> = x2_0 * x2_0;
    return vec3<f32>(15.5f) * x4_0 * x2_0 - vec3<f32>(40.139999389648438f) * x4_0 * x_2 + vec3<f32>(31.959999084472656f) * x4_0 - vec3<f32>(6.8680000305175781f) * x2_0 * x_2 + vec3<f32>(0.42980000376701355f) * x2_0 + vec3<f32>(0.11909999698400497f) * x_2 - vec3<f32>(0.0023199999704957008f);
}

fn tonemap_agx_0( linear_rgb_2 : vec3<f32>) -> vec3<f32>
{
    var safe_rgb_0 : vec3<f32> = sanitize_nonneg3_0(linear_rgb_2);
    var _S5 : f32 = safe_rgb_0.x;
    var _S6 : bool;
    if(_S5 == 0.0f)
    {
        _S6 = (safe_rgb_0.y) == 0.0f;
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = (safe_rgb_0.z) == 0.0f;
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        return vec3<f32>(0.0f, 0.0f, 0.0f);
    }
    var _S7 : f32 = safe_rgb_0.y;
    var _S8 : f32 = 0.078433603048324585f * _S7;
    var _S9 : f32 = safe_rgb_0.z;
    const _S10 : vec3<f32> = vec3<f32>(-12.473930358886719f, -12.473930358886719f, -12.473930358886719f);
    var curved_0 : vec3<f32> = agx_default_contrast_approx_0((clamp(log2(max(vec3<f32>(0.84247905015945435f * _S5 + _S8 + 0.079223744571208954f * _S9, 0.042328242212533951f * _S5 + 0.87846863269805908f * _S7 + 0.079166129231452942f * _S9, 0.042375653982162476f * _S5 + _S8 + 0.87914299964904785f * _S9), vec3<f32>(1.00000001335143196e-10f, 1.00000001335143196e-10f, 1.00000001335143196e-10f))), _S10, vec3<f32>(4.026069164276123f, 4.026069164276123f, 4.026069164276123f)) - _S10) / vec3<f32>(16.5f));
    var _S11 : f32 = curved_0.x;
    var _S12 : f32 = curved_0.y;
    var _S13 : f32 = curved_0.z;
    var out_r_0 : f32 = clamp(1.1968790292739868f * _S11 - 0.098020881414413452f * _S12 - 0.099029742181301117f * _S13, 0.0f, 1.0f);
    var out_g_0 : f32 = clamp(-0.052896849811077118f * _S11 + 1.1519031524658203f * _S12 - 0.098961174488067627f * _S13, 0.0f, 1.0f);
    var out_b_0 : f32 = clamp(-0.052971635013818741f * _S11 - 0.098043449223041534f * _S12 + 1.151073694229126f * _S13, 0.0f, 1.0f);
    var _S14 : f32;
    if((out_r_0 > 0.0f))
    {
        _S14 = pow(out_r_0, 2.2000000476837158f);
    }
    else
    {
        _S14 = 0.0f;
    }
    var _S15 : f32;
    if((out_g_0 > 0.0f))
    {
        _S15 = pow(out_g_0, 2.2000000476837158f);
    }
    else
    {
        _S15 = 0.0f;
    }
    var _S16 : f32;
    if((out_b_0 > 0.0f))
    {
        _S16 = pow(out_b_0, 2.2000000476837158f);
    }
    else
    {
        _S16 = 0.0f;
    }
    return vec3<f32>(_S14, _S15, _S16);
}

fn linear_to_srgb_channel_0( c_0 : f32) -> f32
{
    var x_3 : f32 = clamp(c_0, 0.0f, 1.0f);
    if((x_3 <= 0.0031308000907301903f))
    {
        return x_3 * 12.920000076293945f;
    }
    return 1.0549999475479126f * pow(x_3, 0.4166666567325592f) - 0.054999999701976776f;
}

fn linear_to_srgb_0( rgb_2 : vec3<f32>) -> vec3<f32>
{
    return vec3<f32>(linear_to_srgb_channel_0(rgb_2.x), linear_to_srgb_channel_0(rgb_2.y), linear_to_srgb_channel_0(rgb_2.z));
}

struct pixelOutput_0
{
    @location(0) output_0 : vec4<f32>,
};

struct pixelInput_0
{
    @location(0) uv_1 : vec2<f32>,
};

@fragment
fn fs_tonemap( _S17 : pixelInput_0, @builtin(position) clip_pos_1 : vec4<f32>) -> pixelOutput_0
{
    var tex_w_0 : u32 = u32(1);
    var tex_h_0 : u32 = u32(1);
    {var dim = textureDimensions((hdr_color_tex_0));((tex_w_0)) = dim.x;((tex_h_0)) = dim.y;};
    var _S18 : vec2<f32> = clip_pos_1.xy;
    var exact_uv_0 : vec2<f32> = _S18 / vec2<f32>(f32(max(tex_w_0, u32(1))), f32(max(tex_h_0, u32(1))));
    var _S19 : vec3<i32> = vec3<i32>(clamp(vec2<i32>(floor(_S18)), vec2<i32>(i32(0), i32(0)), vec2<i32>(max(i32(tex_w_0) - i32(1), i32(0)), max(i32(tex_h_0) - i32(1), i32(0)))), i32(0));
    var hdr_0 : vec4<f32> = (textureLoad((hdr_color_tex_0), ((_S19)).xy, ((_S19)).z));
    var raw_rgb_0 : vec3<f32>;
    var out_rgb_0 : vec3<f32>;
    if((tonemap_0.debug_view_0) == u32(4))
    {
        const _S20 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
        if(((hdr_0.w) >= 0.5f))
        {
            raw_rgb_0 = clamp(vec3<f32>(0.5f + hdr_0.x * 8.0f, 0.5f + hdr_0.y * 8.0f, abs(hdr_0.z) * 0.5f), _S20, vec3<f32>(1.0f, 1.0f, 1.0f));
        }
        else
        {
            raw_rgb_0 = _S20;
        }
        if((tonemap_0.output_needs_srgb_encode_0) == u32(0))
        {
            out_rgb_0 = srgb_to_linear_0(raw_rgb_0);
        }
        else
        {
            out_rgb_0 = raw_rgb_0;
        }
        var _S21 : pixelOutput_0 = pixelOutput_0( vec4<f32>(out_rgb_0, 1.0f) );
        return _S21;
    }
    if((tonemap_0.debug_view_0) == u32(5))
    {
        var r_0 : f32 = clamp(hdr_0.x, 0.0f, 1.0f);
        var raw_rgb_1 : vec3<f32> = vec3<f32>(r_0, r_0, r_0);
        if((tonemap_0.output_needs_srgb_encode_0) == u32(0))
        {
            raw_rgb_0 = srgb_to_linear_0(raw_rgb_1);
        }
        else
        {
            raw_rgb_0 = raw_rgb_1;
        }
        var _S22 : pixelOutput_0 = pixelOutput_0( vec4<f32>(raw_rgb_0, 1.0f) );
        return _S22;
    }
    var _S23 : bool;
    if((tonemap_0.debug_view_0) == u32(2))
    {
        _S23 = true;
    }
    else
    {
        _S23 = (tonemap_0.debug_view_0) == u32(3);
    }
    if(_S23)
    {
        var raw_rgb_2 : vec3<f32> = clamp(hdr_0.xyz, vec3<f32>(0.0f, 0.0f, 0.0f), vec3<f32>(1.0f, 1.0f, 1.0f));
        if((tonemap_0.output_needs_srgb_encode_0) == u32(0))
        {
            raw_rgb_0 = srgb_to_linear_0(raw_rgb_2);
        }
        else
        {
            raw_rgb_0 = raw_rgb_2;
        }
        var _S24 : pixelOutput_0 = pixelOutput_0( vec4<f32>(raw_rgb_0, clamp(hdr_0.w, 0.0f, 1.0f)) );
        return _S24;
    }
    if((tonemap_0.debug_view_0) == u32(1))
    {
        _S23 = true;
    }
    else
    {
        _S23 = (tonemap_0.is_pure_2d_0) != u32(0);
    }
    if(_S23)
    {
        out_rgb_0 = clamp(hdr_0.xyz, vec3<f32>(0.0f, 0.0f, 0.0f), vec3<f32>(1.0f, 1.0f, 1.0f));
    }
    else
    {
        var color_2 : vec3<f32> = sanitize_nonneg3_0(hdr_0.xyz);
        if((tonemap_0.bloom_enabled_0) != u32(0))
        {
            _S23 = ((tonemap_0.bloom_intensity_0) > 0.0f);
        }
        else
        {
            _S23 = false;
        }
        if(_S23)
        {
            raw_rgb_0 = color_2 + sanitize_nonneg3_0((textureSampleLevel((bloom_tex_0), (hdr_color_sampler_0), (exact_uv_0), (0.0f))).xyz) * vec3<f32>(tonemap_0.bloom_intensity_0);
        }
        else
        {
            raw_rgb_0 = color_2;
        }
        var color_3 : vec3<f32> = raw_rgb_0 * vec3<f32>(max(tonemap_0.exposure_0, 0.0f));
        if((tonemap_0.tonemap_operator_0) == u32(1))
        {
            out_rgb_0 = tonemap_aces_filmic_0(color_3);
        }
        else
        {
            if((tonemap_0.tonemap_operator_0) == u32(2))
            {
                out_rgb_0 = tonemap_neutral_0(color_3);
            }
            else
            {
                out_rgb_0 = tonemap_agx_0(color_3);
            }
        }
    }
    if((tonemap_0.output_needs_srgb_encode_0) != u32(0))
    {
        raw_rgb_0 = linear_to_srgb_0(out_rgb_0);
    }
    else
    {
        raw_rgb_0 = out_rgb_0;
    }
    var _S25 : pixelOutput_0 = pixelOutput_0( vec4<f32>(raw_rgb_0, clamp(hdr_0.w, 0.0f, 1.0f)) );
    return _S25;
}

