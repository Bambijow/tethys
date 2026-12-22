struct DofUniform_std140_0
{
    @align(16) dims_inv_0 : vec4<f32>,
    @align(16) camera_params_0 : vec4<f32>,
    @align(16) lens_params_0 : vec4<f32>,
    @align(16) tilt_params_0 : vec4<f32>,
    @align(16) flags_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> dof_0 : DofUniform_std140_0;
@binding(1) @group(0) var coc_packed_in_0 : texture_2d<f32>;

@binding(3) @group(0) var dof_color_out_0 : texture_storage_2d<rgba16float, write>;

@binding(2) @group(0) var linear_sampler_0 : sampler;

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

fn sanitize_coc_0( coc_0 : f32,  max_r_0 : f32) -> f32
{
    var _S3 : f32 = - max_r_0;
    var _S4 : bool;
    if((coc_0 >= _S3))
    {
        _S4 = (coc_0 <= max_r_0);
    }
    else
    {
        _S4 = false;
    }
    var _S5 : f32;
    if(_S4)
    {
        _S5 = coc_0;
    }
    else
    {
        if((coc_0 > 0.0f))
        {
            _S5 = max_r_0;
        }
        else
        {
            if((coc_0 < 0.0f))
            {
                _S5 = _S3;
            }
            else
            {
                _S5 = 0.0f;
            }
        }
        _S5 = clamp(_S5, _S3, max_r_0);
    }
    return _S5;
}

@compute
@workgroup_size(8, 8, 1)
fn cs_dof_bokeh(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var bg_w_sum_0 : f32;
    var bg_accum_0 : vec3<f32>;
    var height_0 : u32 = dof_0.flags_0.y;
    var _S6 : bool;
    if(((gid_0.x) >= (dof_0.flags_0.x)))
    {
        _S6 = true;
    }
    else
    {
        _S6 = ((gid_0.y) >= height_0);
    }
    if(_S6)
    {
        return;
    }
    var _S7 : vec2<u32> = gid_0.xy;
    var _S8 : vec3<i32> = vec3<i32>(vec2<i32>(_S7), i32(0));
    var center_0 : vec4<f32> = (textureLoad((coc_packed_in_0), ((_S8)).xy, ((_S8)).z));
    var center_rgb_0 : vec3<f32> = sanitize_hdr_0(center_0.xyz);
    var max_r_1 : f32 = clamp(max(dof_0.camera_params_0.w, 0.0f) * (max(f32(height_0), 1.0f) / 1080.0f), 0.0f, 16.0f);
    if((max_r_1 < 0.25f))
    {
        textureStore((dof_color_out_0), (_S7), (vec4<f32>(center_rgb_0, 1.0f)));
        return;
    }
    var center_coc_0 : f32 = sanitize_coc_0(center_0.w, max_r_1);
    var abs_center_coc_0 : f32 = abs(center_coc_0);
    var inv_dims_0 : vec2<f32> = dof_0.dims_inv_0.zw;
    var _S9 : vec2<f32> = (vec2<f32>(_S7) + vec2<f32>(0.5f, 0.5f)) * inv_dims_0;
    var half_texel_0 : vec2<f32> = vec2<f32>(0.5f) * inv_dims_0;
    var _S10 : vec2<f32> = vec2<f32>(1.0f, 1.0f) - half_texel_0;
    var p_0 : u32 = u32(0);
    var near_probe_r_0 : f32 = 0.0f;
    loop
    {
        if((p_0 < u32(8)))
        {
        }
        else
        {
            break;
        }
        var _S11 : f32 = f32(p_0);
        var probe_r_0 : f32 = sqrt((_S11 + 0.5f) / 8.0f) * max_r_1;
        var probe_angle_0 : f32 = _S11 * 2.3999631404876709f;
        var p_coc_0 : f32 = sanitize_coc_0((textureSampleLevel((coc_packed_in_0), (linear_sampler_0), (clamp(_S9 + vec2<f32>(cos(probe_angle_0), sin(probe_angle_0)) * (vec2<f32>(probe_r_0) * inv_dims_0), half_texel_0, _S10)), (0.0f))).w, max_r_1);
        if((p_coc_0 < -0.25f))
        {
            _S6 = ((- p_coc_0 + 1.0f) >= probe_r_0);
        }
        else
        {
            _S6 = false;
        }
        if(_S6)
        {
            near_probe_r_0 = max(near_probe_r_0, - p_coc_0);
        }
        p_0 = p_0 + u32(1);
    }
    if((abs_center_coc_0 < 0.25f))
    {
        _S6 = (near_probe_r_0 < 0.25f);
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        textureStore((dof_color_out_0), (_S7), (vec4<f32>(center_rgb_0, 1.0f)));
        return;
    }
    var _S12 : f32 = min(max(abs_center_coc_0, near_probe_r_0), max_r_1);
    const _S13 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
    var _S14 : bool = (center_coc_0 < -0.25f);
    var near_w_sum_0 : f32;
    var near_accum_0 : vec3<f32>;
    if(_S14)
    {
        near_accum_0 = center_rgb_0;
        near_w_sum_0 = 1.0f;
    }
    else
    {
        near_accum_0 = _S13;
        near_w_sum_0 = 0.0f;
    }
    var k_0 : u32 = u32(0);
    var bg_accum_1 : vec3<f32> = center_rgb_0;
    var bg_w_sum_1 : f32 = 1.0f;
    loop
    {
        if((k_0 < u32(32)))
        {
        }
        else
        {
            break;
        }
        var _S15 : f32 = f32(k_0);
        var r_k_0 : f32 = sqrt((_S15 + 0.5f) / 32.0f) * _S12;
        var angle_0 : f32 = _S15 * 2.3999631404876709f;
        var tap_0 : vec4<f32> = (textureSampleLevel((coc_packed_in_0), (linear_sampler_0), (clamp(_S9 + vec2<f32>(cos(angle_0), sin(angle_0)) * (vec2<f32>(r_k_0) * inv_dims_0), half_texel_0, _S10)), (0.0f)));
        var tap_rgb_0 : vec3<f32> = sanitize_hdr_0(tap_0.xyz);
        var tap_coc_0 : f32 = sanitize_coc_0(tap_0.w, max_r_1);
        if((tap_coc_0 < -0.25f))
        {
            var coverage_0 : f32 = smoothstep(r_k_0 - 0.5f, r_k_0 + 0.5f, - tap_coc_0);
            var near_w_sum_1 : f32 = near_w_sum_0 + coverage_0;
            near_accum_0 = near_accum_0 + tap_rgb_0 * vec3<f32>(coverage_0);
            near_w_sum_0 = near_w_sum_1;
        }
        else
        {
            if((center_coc_0 > 0.25f))
            {
                _S6 = (tap_coc_0 > 0.25f);
            }
            else
            {
                _S6 = false;
            }
            if(_S6)
            {
                var coverage_1 : f32 = smoothstep(r_k_0 - 0.5f, r_k_0 + 0.5f, min(tap_coc_0, center_coc_0));
                var bg_w_sum_2 : f32 = bg_w_sum_1 + coverage_1;
                bg_accum_0 = bg_accum_1 + tap_rgb_0 * vec3<f32>(coverage_1);
                bg_w_sum_0 = bg_w_sum_2;
            }
            else
            {
                bg_accum_0 = bg_accum_1;
                bg_w_sum_0 = bg_w_sum_1;
            }
            bg_accum_1 = bg_accum_0;
            bg_w_sum_1 = bg_w_sum_0;
        }
        k_0 = k_0 + u32(1);
    }
    var bg_color_0 : vec3<f32> = bg_accum_1 / vec3<f32>(max(bg_w_sum_1, 9.9999997473787516e-06f));
    if((near_w_sum_0 > 9.9999997473787516e-05f))
    {
        var near_color_0 : vec3<f32> = near_accum_0 / vec3<f32>(near_w_sum_0);
        var near_alpha_0 : f32 = clamp(near_w_sum_0 / 32.0f, 0.0f, 1.0f);
        if(_S14)
        {
            bg_w_sum_0 = max(near_alpha_0, smoothstep(0.25f, 0.75f, abs_center_coc_0));
        }
        else
        {
            bg_w_sum_0 = near_alpha_0;
        }
        bg_accum_0 = mix(bg_color_0, near_color_0, vec3<f32>(bg_w_sum_0));
    }
    else
    {
        bg_accum_0 = bg_color_0;
    }
    textureStore((dof_color_out_0), (_S7), (vec4<f32>(sanitize_hdr_0(bg_accum_0), 1.0f)));
    return;
}

