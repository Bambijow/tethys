struct Rc2dCascadeUniform_std140_0
{
    @align(16) dims_0 : vec4<u32>,
    @align(16) cascade_params_0 : vec4<u32>,
    @align(16) upper_params_0 : vec4<u32>,
    @align(16) interval_params_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> cascade_0 : Rc2dCascadeUniform_std140_0;
@binding(1) @group(0) var rc2d_scene_map_0 : texture_2d<f32>;

@binding(5) @group(0) var cascade_out_0 : texture_storage_2d<rgba16float, write>;

@binding(2) @group(0) var rc2d_distance_field_0 : texture_2d<f32>;

@binding(3) @group(0) var upper_cascade_tex_0 : texture_2d<f32>;

@binding(4) @group(0) var linear_sampler_0 : sampler;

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

@compute
@workgroup_size(8, 8, 1)
fn cs_rc2d_cascade(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var transmittance_0 : f32;
    var rad_0 : vec3<f32>;
    var active_w_0 : u32 = cascade_0.dims_0.x;
    var active_h_0 : u32 = cascade_0.dims_0.y;
    var atlas_w_0 : u32 = cascade_0.dims_0.z;
    var atlas_h_0 : u32 = cascade_0.dims_0.w;
    var _S3 : u32 = gid_0.x;
    var _S4 : bool;
    if((_S3 >= atlas_w_0))
    {
        _S4 = true;
    }
    else
    {
        _S4 = ((gid_0.y) >= atlas_h_0);
    }
    if(_S4)
    {
        return;
    }
    var cascade_index_0 : u32 = cascade_0.cascade_params_0.x;
    var _S5 : u32 = max(cascade_0.cascade_params_0.z, u32(2));
    var _S6 : u32 = max(cascade_0.cascade_params_0.w, u32(1));
    var _S7 : u32 = max(cascade_0.upper_params_0.x, u32(2));
    var has_upper_0 : u32 = cascade_0.upper_params_0.y;
    var _S8 : u32 = max(cascade_0.upper_params_0.z, u32(1));
    var _S9 : u32 = max(cascade_0.upper_params_0.w, u32(1));
    var dir_x_0 : u32 = _S3 / _S8;
    var _S10 : u32 = gid_0.y;
    var dir_y_0 : u32 = _S10 / _S9;
    var probe_x_0 : u32 = _S3 % _S8;
    var probe_y_0 : u32 = _S10 % _S9;
    var dir_idx_0 : u32 = dir_y_0 * _S5 + dir_x_0;
    var theta_0 : f32 = (f32(dir_idx_0) + 0.5f) * (6.2831854820251465f / f32(_S5 * _S5));
    var _S11 : vec2<f32> = vec2<f32>(cos(theta_0), sin(theta_0));
    const _S12 : vec2<f32> = vec2<f32>(0.5f, 0.5f);
    var probe_pos_0 : vec2<f32> = (vec2<f32>(f32(probe_x_0), f32(probe_y_0)) + _S12) * vec2<f32>(f32(_S5));
    if(cascade_index_0 == u32(0))
    {
        var _S13 : vec2<i32> = vec2<i32>(floor(probe_pos_0));
        var _S14 : i32 = _S13.x;
        if((_S14 >= i32(0)))
        {
            _S4 = (_S14 < i32(active_w_0));
        }
        else
        {
            _S4 = false;
        }
        if(_S4)
        {
            _S4 = ((_S13.y) >= i32(0));
        }
        else
        {
            _S4 = false;
        }
        if(_S4)
        {
            _S4 = ((_S13.y) < i32(active_h_0));
        }
        else
        {
            _S4 = false;
        }
        if(_S4)
        {
            var _S15 : vec3<i32> = vec3<i32>(_S13, i32(0));
            var start_hit_0 : vec4<f32> = (textureLoad((rc2d_scene_map_0), ((_S15)).xy, ((_S15)).z));
            if(((start_hit_0.w) > 0.5f))
            {
                textureStore((cascade_out_0), (gid_0.xy), (vec4<f32>(sanitize_hdr_0(start_hit_0.xyz), 1.0f)));
                return;
            }
        }
    }
    var t_start_0 : f32 = cascade_0.interval_params_0.x;
    var _S16 : f32 = cascade_0.interval_params_0.y;
    var _S17 : vec2<f32> = cascade_0.interval_params_0.zw;
    var _S18 : f32 = f32(active_w_0);
    var _S19 : f32 = f32(active_h_0);
    const _S20 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
    var step_0 : u32 = u32(0);
    var t_0 : f32 = t_start_0;
    loop
    {
        if((step_0 < _S6))
        {
        }
        else
        {
            transmittance_0 = 1.0f;
            rad_0 = _S20;
            break;
        }
        if((t_0 > _S16))
        {
            transmittance_0 = 1.0f;
            rad_0 = _S20;
            break;
        }
        var p_0 : vec2<f32> = probe_pos_0 + _S11 * vec2<f32>(t_0);
        var _S21 : f32 = p_0.x;
        if((_S21 < 0.0f))
        {
            _S4 = true;
        }
        else
        {
            _S4 = ((p_0.y) < 0.0f);
        }
        var _S22 : bool;
        if(_S4)
        {
            _S22 = true;
        }
        else
        {
            _S22 = (_S21 >= _S18);
        }
        var _S23 : bool;
        if(_S22)
        {
            _S23 = true;
        }
        else
        {
            _S23 = ((p_0.y) >= _S19);
        }
        if(_S23)
        {
            transmittance_0 = 1.0f;
            rad_0 = _S20;
            break;
        }
        var _S24 : vec3<i32> = vec3<i32>(vec2<i32>(floor(p_0)), i32(0));
        var d_0 : f32 = (textureLoad((rc2d_distance_field_0), ((_S24)).xy, ((_S24)).z).x);
        if((d_0 <= 0.5f))
        {
            var hit_0 : vec4<f32> = (textureLoad((rc2d_scene_map_0), ((_S24)).xy, ((_S24)).z));
            if(((hit_0.w) > 0.5f))
            {
                var _S25 : vec3<f32> = hit_0.xyz;
                transmittance_0 = 0.0f;
                rad_0 = _S25;
                break;
            }
            transmittance_0 = 0.75f;
        }
        else
        {
            transmittance_0 = max(d_0 - 0.34999999403953552f, 0.75f);
        }
        var _S26 : bool;
        if((t_0 < _S16))
        {
            _S26 = ((t_0 + transmittance_0) > _S16);
        }
        else
        {
            _S26 = false;
        }
        if(_S26)
        {
            t_0 = _S16;
        }
        else
        {
            t_0 = t_0 + transmittance_0;
        }
        step_0 = step_0 + u32(1);
    }
    if(has_upper_0 != u32(0))
    {
        _S4 = (transmittance_0 > 0.0010000000474974513f);
    }
    else
    {
        _S4 = false;
    }
    if(_S4)
    {
        var _S27 : u32 = atlas_w_0 / _S7;
        var _S28 : u32 = max(_S27, u32(1));
        var _S29 : u32 = atlas_h_0 / _S7;
        var _S30 : u32 = max(_S29, u32(1));
        var _S31 : vec2<f32> = clamp(probe_pos_0 / vec2<f32>(f32(_S7)), _S12, vec2<f32>(f32(_S28) - 0.5f, f32(_S30) - 0.5f));
        var k_0 : u32 = u32(0);
        var upper_sum_0 : vec3<f32> = _S20;
        loop
        {
            if((k_0 < u32(4)))
            {
            }
            else
            {
                break;
            }
            var u_dir_0 : u32 = dir_idx_0 * u32(4) + k_0;
            var udx_0 : u32 = u_dir_0 % _S7;
            var udy_0 : u32 = u_dir_0 / _S7;
            var _S32 : vec3<f32> = upper_sum_0 + (textureSampleLevel((upper_cascade_tex_0), (linear_sampler_0), ((vec2<f32>(f32(udx_0 * _S28), f32(udy_0 * _S30)) + _S31) * _S17), (0.0f))).xyz;
            k_0 = k_0 + u32(1);
            upper_sum_0 = _S32;
        }
        rad_0 = rad_0 + vec3<f32>(transmittance_0) * (upper_sum_0 * vec3<f32>(0.25f));
    }
    textureStore((cascade_out_0), (gid_0.xy), (vec4<f32>(sanitize_hdr_0(rad_0), 1.0f - transmittance_0)));
    return;
}

