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
    var reached_end_0 : bool;
    if((_S3 >= atlas_w_0))
    {
        reached_end_0 = true;
    }
    else
    {
        reached_end_0 = ((gid_0.y) >= atlas_h_0);
    }
    if(reached_end_0)
    {
        return;
    }
    var cascade_index_0 : u32 = cascade_0.cascade_params_0.x;
    var _S4 : u32 = max(cascade_0.cascade_params_0.z, u32(2));
    var _S5 : u32 = max(cascade_0.cascade_params_0.w, u32(1));
    var _S6 : u32 = max(cascade_0.upper_params_0.x, u32(2));
    var has_upper_0 : u32 = cascade_0.upper_params_0.y;
    var _S7 : u32 = max(cascade_0.upper_params_0.z, u32(1));
    var _S8 : u32 = max(cascade_0.upper_params_0.w, u32(1));
    var dir_x_0 : u32 = _S3 / _S7;
    var _S9 : u32 = gid_0.y;
    var dir_y_0 : u32 = _S9 / _S8;
    var probe_x_0 : u32 = _S3 % _S7;
    var probe_y_0 : u32 = _S9 % _S8;
    var dir_idx_0 : u32 = dir_y_0 * _S4 + dir_x_0;
    var theta_0 : f32 = (f32(dir_idx_0) + 0.5f) * (6.2831854820251465f / f32(_S4 * _S4));
    var _S10 : vec2<f32> = vec2<f32>(cos(theta_0), sin(theta_0));
    const _S11 : vec2<f32> = vec2<f32>(0.5f, 0.5f);
    var probe_pos_0 : vec2<f32> = (vec2<f32>(f32(probe_x_0), f32(probe_y_0)) + _S11) * vec2<f32>(f32(_S4));
    if(cascade_index_0 == u32(0))
    {
        var _S12 : vec2<i32> = vec2<i32>(floor(probe_pos_0));
        var _S13 : i32 = _S12.x;
        if((_S13 >= i32(0)))
        {
            reached_end_0 = (_S13 < i32(active_w_0));
        }
        else
        {
            reached_end_0 = false;
        }
        if(reached_end_0)
        {
            reached_end_0 = ((_S12.y) >= i32(0));
        }
        else
        {
            reached_end_0 = false;
        }
        if(reached_end_0)
        {
            reached_end_0 = ((_S12.y) < i32(active_h_0));
        }
        else
        {
            reached_end_0 = false;
        }
        if(reached_end_0)
        {
            var _S14 : vec3<i32> = vec3<i32>(_S12, i32(0));
            var start_hit_0 : vec4<f32> = (textureLoad((rc2d_scene_map_0), ((_S14)).xy, ((_S14)).z));
            if(((start_hit_0.w) > 0.5f))
            {
                textureStore((cascade_out_0), (gid_0.xy), (vec4<f32>(sanitize_hdr_0(start_hit_0.xyz), 1.0f)));
                return;
            }
        }
    }
    var t_start_0 : f32 = cascade_0.interval_params_0.x;
    var _S15 : f32 = cascade_0.interval_params_0.y;
    var _S16 : vec2<f32> = cascade_0.interval_params_0.zw;
    var _S17 : f32 = f32(active_w_0);
    var _S18 : f32 = f32(active_h_0);
    const _S19 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
    var step_0 : u32 = u32(0);
    var t_0 : f32 = t_start_0;
    loop
    {
        if((step_0 < _S5))
        {
        }
        else
        {
            reached_end_0 = false;
            transmittance_0 = 1.0f;
            rad_0 = _S19;
            break;
        }
        if((t_0 > _S15))
        {
            reached_end_0 = true;
            transmittance_0 = 1.0f;
            rad_0 = _S19;
            break;
        }
        var p_0 : vec2<f32> = probe_pos_0 + _S10 * vec2<f32>(t_0);
        var _S20 : f32 = p_0.x;
        if((_S20 < 0.0f))
        {
            reached_end_0 = true;
        }
        else
        {
            reached_end_0 = ((p_0.y) < 0.0f);
        }
        var _S21 : bool;
        if(reached_end_0)
        {
            _S21 = true;
        }
        else
        {
            _S21 = (_S20 >= _S17);
        }
        var _S22 : bool;
        if(_S21)
        {
            _S22 = true;
        }
        else
        {
            _S22 = ((p_0.y) >= _S18);
        }
        if(_S22)
        {
            reached_end_0 = true;
            transmittance_0 = 1.0f;
            rad_0 = _S19;
            break;
        }
        var _S23 : vec3<i32> = vec3<i32>(vec2<i32>(floor(p_0)), i32(0));
        var d_0 : f32 = (textureLoad((rc2d_distance_field_0), ((_S23)).xy, ((_S23)).z).x);
        if((d_0 <= 0.5f))
        {
            var hit_0 : vec4<f32> = (textureLoad((rc2d_scene_map_0), ((_S23)).xy, ((_S23)).z));
            if(((hit_0.w) > 0.5f))
            {
                var _S24 : vec3<f32> = hit_0.xyz;
                reached_end_0 = false;
                transmittance_0 = 0.0f;
                rad_0 = _S24;
                break;
            }
            transmittance_0 = 0.75f;
        }
        else
        {
            transmittance_0 = max(d_0 - 0.34999999403953552f, 0.75f);
        }
        if((t_0 >= _S15))
        {
            reached_end_0 = true;
            transmittance_0 = 1.0f;
            rad_0 = _S19;
            break;
        }
        var _S25 : f32 = t_0 + transmittance_0;
        if((_S25 > _S15))
        {
            t_0 = _S15;
        }
        else
        {
            t_0 = _S25;
        }
        step_0 = step_0 + u32(1);
    }
    if(!reached_end_0)
    {
        transmittance_0 = 0.0f;
    }
    if(has_upper_0 != u32(0))
    {
        reached_end_0 = (transmittance_0 > 0.0010000000474974513f);
    }
    else
    {
        reached_end_0 = false;
    }
    if(reached_end_0)
    {
        var _S26 : u32 = atlas_w_0 / _S6;
        var _S27 : u32 = max(_S26, u32(1));
        var _S28 : u32 = atlas_h_0 / _S6;
        var _S29 : u32 = max(_S28, u32(1));
        var _S30 : vec2<f32> = clamp(probe_pos_0 / vec2<f32>(f32(_S6)), _S11, vec2<f32>(f32(_S27) - 0.5f, f32(_S29) - 0.5f));
        var k_0 : u32 = u32(0);
        var upper_sum_0 : vec3<f32> = _S19;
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
            var udx_0 : u32 = u_dir_0 % _S6;
            var udy_0 : u32 = u_dir_0 / _S6;
            var _S31 : vec3<f32> = upper_sum_0 + (textureSampleLevel((upper_cascade_tex_0), (linear_sampler_0), ((vec2<f32>(f32(udx_0 * _S27), f32(udy_0 * _S29)) + _S30) * _S16), (0.0f))).xyz;
            k_0 = k_0 + u32(1);
            upper_sum_0 = _S31;
        }
        rad_0 = rad_0 + vec3<f32>(transmittance_0) * (upper_sum_0 * vec3<f32>(0.25f));
    }
    textureStore((cascade_out_0), (gid_0.xy), (vec4<f32>(sanitize_hdr_0(rad_0), 1.0f - transmittance_0)));
    return;
}

