struct _MatrixStorage_float4x4_ColMajorstd140_0
{
    @align(16) data_0 : array<vec4<f32>, i32(4)>,
};

struct SdsmBuildInputUniform_std140_0
{
    @align(16) inv_view_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) near_rays_vs_0 : array<vec4<f32>, i32(4)>,
    @align(16) light_right_0 : vec4<f32>,
    @align(16) light_up_0 : vec4<f32>,
    @align(16) light_back_0 : vec4<f32>,
    @align(16) camera_right_0 : vec4<f32>,
    @align(16) camera_up_0 : vec4<f32>,
    @align(16) camera_pos_0 : vec4<f32>,
    @align(16) depth_params_0 : vec4<f32>,
    @align(16) cascade_params_0 : vec4<f32>,
    @align(16) bias_params_0 : vec4<f32>,
    @align(16) counts_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> input_0 : SdsmBuildInputUniform_std140_0;
@binding(1) @group(0) var<storage, read> sdsm_bounds_0 : array<u32>;

@binding(2) @group(0) var<storage, read_write> out_shadow_uniforms_0 : array<u32>;

@binding(3) @group(0) var<storage, read_write> out_cascade_pass_uniforms_0 : array<u32>;

fn write_vec4_to_shadow_0( base_word_0 : u32,  v_0 : vec4<f32>)
{
    out_shadow_uniforms_0[base_word_0] = (bitcast<u32>((v_0.x)));
    out_shadow_uniforms_0[base_word_0 + u32(1)] = (bitcast<u32>((v_0.y)));
    out_shadow_uniforms_0[base_word_0 + u32(2)] = (bitcast<u32>((v_0.z)));
    out_shadow_uniforms_0[base_word_0 + u32(3)] = (bitcast<u32>((v_0.w)));
    return;
}

fn write_vec4_to_cascade_pass_0( base_word_1 : u32,  v_1 : vec4<f32>)
{
    out_cascade_pass_uniforms_0[base_word_1] = (bitcast<u32>((v_1.x)));
    out_cascade_pass_uniforms_0[base_word_1 + u32(1)] = (bitcast<u32>((v_1.y)));
    out_cascade_pass_uniforms_0[base_word_1 + u32(2)] = (bitcast<u32>((v_1.z)));
    out_cascade_pass_uniforms_0[base_word_1 + u32(3)] = (bitcast<u32>((v_1.w)));
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn cs_sdsm_build_cascades(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S1 : bool;
    if(((gid_0.x) > u32(0)))
    {
        _S1 = true;
    }
    else
    {
        _S1 = ((gid_0.y) > u32(0));
    }
    if(_S1)
    {
        _S1 = true;
    }
    else
    {
        _S1 = ((gid_0.z) > u32(0));
    }
    if(_S1)
    {
        return;
    }
    var is_ortho_0 : bool = ((input_0.bias_params_0.z) > 0.5f);
    var raw_near_0 : f32 = input_0.depth_params_0.x;
    var raw_far_0 : f32 = input_0.depth_params_0.y;
    var _S2 : f32 = max(input_0.depth_params_0.z, 0.0f);
    var _S3 : f32 = max(input_0.depth_params_0.w, 0.0010000000474974513f);
    var cam_near_0 : f32;
    if(is_ortho_0)
    {
        cam_near_0 = raw_near_0;
    }
    else
    {
        cam_near_0 = max(raw_near_0, 9.9999997473787516e-05f);
    }
    var _S4 : f32 = max(raw_far_0, cam_near_0 + 0.0010000000474974513f);
    var split_far_0 : f32;
    var min_z_0 : f32;
    var max_z_0 : f32;
    var i_0 : u32;
    if((sdsm_bounds_0[i32(2)] > u32(0)))
    {
        var inv_bits_0 : u32 = sdsm_bounds_0[i32(0)];
        var max_bits_0 : u32 = sdsm_bounds_0[i32(1)];
        if((inv_bits_0 < u32(1065353216)))
        {
            i_0 = u32(1065353216) - inv_bits_0;
        }
        else
        {
            i_0 = u32(0);
        }
        var min_d_0 : f32 = clamp((bitcast<f32>((i_0))), 0.0f, 1.0f);
        var max_d_0 : f32 = clamp((bitcast<f32>((max_bits_0))), min_d_0, 1.0f);
        var lin_min_0 : f32;
        if(is_ortho_0)
        {
            var _S5 : f32 = _S4 - cam_near_0;
            var _S6 : f32 = cam_near_0 + min_d_0 * _S5;
            split_far_0 = cam_near_0 + max_d_0 * _S5;
            lin_min_0 = _S6;
        }
        else
        {
            var _S7 : f32 = _S4 - cam_near_0;
            var _S8 : f32 = cam_near_0 * _S4;
            var _S9 : f32 = _S8 / max(_S4 - min_d_0 * _S7, 9.99999997475242708e-07f);
            split_far_0 = _S8 / max(_S4 - max_d_0 * _S7, 9.99999997475242708e-07f);
            lin_min_0 = _S9;
        }
        var _S10 : f32 = max(max(split_far_0 - lin_min_0, 0.0f) * _S2, 0.0f);
        var z0_0 : f32 = clamp(lin_min_0 - _S10, cam_near_0, _S4);
        var z1_0 : f32 = clamp(split_far_0 + _S10, cam_near_0, _S4);
        var _S11 : f32 = min(_S3, _S4 - cam_near_0);
        var z0_1 : f32;
        var z1_1 : f32;
        if(((z1_0 - z0_0) < _S11))
        {
            var z1_2 : f32 = clamp(clamp(0.5f * (z0_0 + z1_0) - 0.5f * _S11, cam_near_0, _S4) + _S11, cam_near_0, _S4);
            z0_1 = clamp(z1_2 - _S11, cam_near_0, _S4);
            z1_1 = z1_2;
        }
        else
        {
            z0_1 = z0_0;
            z1_1 = z1_0;
        }
        var _S12 : f32 = max(z1_1, z0_1 + 0.0010000000474974513f);
        if((_S12 > _S4))
        {
            min_z_0 = min(z0_1, max(_S4 - 0.0010000000474974513f, cam_near_0));
            max_z_0 = _S4;
        }
        else
        {
            min_z_0 = z0_1;
            max_z_0 = _S12;
        }
    }
    else
    {
        min_z_0 = cam_near_0;
        max_z_0 = _S4;
    }
    var cascade_count_0 : u32 = clamp(input_0.counts_0.x, u32(2), u32(4));
    var _S13 : u32 = max(input_0.counts_0.y, u32(64));
    var _S14 : f32 = clamp(input_0.cascade_params_0.x, 0.0f, 1.0f);
    var _S15 : f32 = max(input_0.cascade_params_0.y, 0.0f);
    var inv_shadow_map_size_0 : f32 = input_0.cascade_params_0.z;
    var splits_0 : array<f32, i32(4)>;
    splits_0[i32(0)] = 3.4028234663852886e+38f;
    splits_0[i32(1)] = 3.4028234663852886e+38f;
    splits_0[i32(2)] = 3.4028234663852886e+38f;
    splits_0[i32(3)] = 3.4028234663852886e+38f;
    i_0 = u32(0);
    loop
    {
        if((i_0 < cascade_count_0))
        {
        }
        else
        {
            break;
        }
        var _S16 : u32 = i_0 + u32(1);
        var p_0 : f32 = f32(_S16) / f32(cascade_count_0);
        if(is_ortho_0)
        {
            split_far_0 = min_z_0 + (max_z_0 - min_z_0) * p_0;
        }
        else
        {
            var _S17 : f32 = max(min_z_0, 9.9999997473787516e-05f);
            var _S18 : f32 = max(max_z_0, _S17 + 0.0010000000474974513f);
            split_far_0 = _S14 * (_S17 * pow(_S18 / _S17, p_0)) + (1.0f - _S14) * (_S17 + (_S18 - _S17) * p_0);
        }
        splits_0[i_0] = split_far_0;
        i_0 = _S16;
    }
    var _S19 : vec3<f32> = input_0.light_right_0.xyz;
    var _S20 : vec3<f32> = input_0.light_up_0.xyz;
    var _S21 : vec3<f32> = input_0.light_back_0.xyz;
    var c_0 : u32 = u32(0);
    loop
    {
        if((c_0 < u32(4)))
        {
        }
        else
        {
            break;
        }
        const _S22 : vec4<f32> = vec4<f32>(1.0f, 0.0f, 0.0f, 0.0f);
        const _S23 : vec4<f32> = vec4<f32>(0.0f, 1.0f, 0.0f, 0.0f);
        const _S24 : vec4<f32> = vec4<f32>(0.0f, 0.0f, 1.0f, 0.0f);
        const _S25 : vec4<f32> = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
        var col0_0 : vec4<f32>;
        var col1_0 : vec4<f32>;
        var col2_0 : vec4<f32>;
        var col3_0 : vec4<f32>;
        if((c_0 < cascade_count_0))
        {
            if(c_0 == u32(0))
            {
                cam_near_0 = min_z_0;
            }
            else
            {
                cam_near_0 = splits_0[c_0 - u32(1)];
            }
            var _S26 : f32 = splits_0[c_0];
            var corners_vs_0 : array<vec3<f32>, i32(8)>;
            var k_0 : u32 = u32(0);
            loop
            {
                if((k_0 < u32(4)))
                {
                }
                else
                {
                    break;
                }
                var ray_0 : vec3<f32> = input_0.near_rays_vs_0[k_0].xyz;
                if(is_ortho_0)
                {
                    var _S27 : f32 = ray_0.x;
                    var _S28 : f32 = ray_0.y;
                    corners_vs_0[k_0] = vec3<f32>(_S27, _S28, - cam_near_0);
                    corners_vs_0[k_0 + u32(4)] = vec3<f32>(_S27, _S28, - _S26);
                }
                else
                {
                    var _S29 : f32 = ray_0.z;
                    if(((abs(_S29)) > 9.99999997475242708e-07f))
                    {
                        split_far_0 = _S29;
                    }
                    else
                    {
                        split_far_0 = -9.99999997475242708e-07f;
                    }
                    var _S30 : f32 = - cam_near_0;
                    var s_near_0 : f32 = _S30 / split_far_0;
                    var _S31 : f32 = - _S26;
                    var s_far_0 : f32 = _S31 / split_far_0;
                    var _S32 : f32 = ray_0.x;
                    var _S33 : f32 = ray_0.y;
                    corners_vs_0[k_0] = vec3<f32>(_S32 * s_near_0, _S33 * s_near_0, _S30);
                    corners_vs_0[k_0 + u32(4)] = vec3<f32>(_S32 * s_far_0, _S33 * s_far_0, _S31);
                }
                k_0 = k_0 + u32(1);
            }
            const _S34 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
            var k_1 : u32 = u32(0);
            var center_vs_0 : vec3<f32> = _S34;
            loop
            {
                if((k_1 < u32(8)))
                {
                }
                else
                {
                    break;
                }
                var center_vs_1 : vec3<f32> = center_vs_0 + corners_vs_0[k_1];
                k_1 = k_1 + u32(1);
                center_vs_0 = center_vs_1;
            }
            var center_vs_2 : vec3<f32> = center_vs_0 * vec3<f32>(0.125f);
            var k_2 : u32 = u32(0);
            split_far_0 = 0.0f;
            loop
            {
                if((k_2 < u32(8)))
                {
                }
                else
                {
                    break;
                }
                var _S35 : f32 = max(split_far_0, length(corners_vs_0[k_2] - center_vs_2));
                k_2 = k_2 + u32(1);
                split_far_0 = _S35;
            }
            var _S36 : f32 = max(ceil(split_far_0 * 16.0f) / 16.0f, 0.0010000000474974513f);
            var diameter_0 : f32 = 2.0f * _S36;
            var texel_size_0 : f32 = diameter_0 * inv_shadow_map_size_0;
            var center_ws_0 : vec3<f32> = (((vec4<f32>(center_vs_2, 1.0f)) * (mat4x4<f32>(input_0.inv_view_0.data_0[i32(0)][i32(0)], input_0.inv_view_0.data_0[i32(1)][i32(0)], input_0.inv_view_0.data_0[i32(2)][i32(0)], input_0.inv_view_0.data_0[i32(3)][i32(0)], input_0.inv_view_0.data_0[i32(0)][i32(1)], input_0.inv_view_0.data_0[i32(1)][i32(1)], input_0.inv_view_0.data_0[i32(2)][i32(1)], input_0.inv_view_0.data_0[i32(3)][i32(1)], input_0.inv_view_0.data_0[i32(0)][i32(2)], input_0.inv_view_0.data_0[i32(1)][i32(2)], input_0.inv_view_0.data_0[i32(2)][i32(2)], input_0.inv_view_0.data_0[i32(3)][i32(2)], input_0.inv_view_0.data_0[i32(0)][i32(3)], input_0.inv_view_0.data_0[i32(1)][i32(3)], input_0.inv_view_0.data_0[i32(2)][i32(3)], input_0.inv_view_0.data_0[i32(3)][i32(3)])))).xyz;
            var eye_ws_0 : vec3<f32> = _S19 * vec3<f32>((floor(dot(_S19, center_ws_0) / texel_size_0) * texel_size_0)) + _S20 * vec3<f32>((floor(dot(_S20, center_ws_0) / texel_size_0) * texel_size_0)) + _S21 * vec3<f32>((dot(_S21, center_ws_0) + _S36 + _S15));
            var inv_r_0 : f32 = 1.0f / _S36;
            var neg_inv_z_0 : f32 = -1.0f / max(diameter_0 + _S15, 0.0010000000474974513f);
            var _S37 : vec4<f32> = vec4<f32>(_S19.y * inv_r_0, _S20.y * inv_r_0, _S21.y * neg_inv_z_0, 0.0f);
            var _S38 : vec4<f32> = vec4<f32>(_S19.z * inv_r_0, _S20.z * inv_r_0, _S21.z * neg_inv_z_0, 0.0f);
            var _S39 : vec4<f32> = vec4<f32>(- dot(_S19, eye_ws_0) * inv_r_0, - dot(_S20, eye_ws_0) * inv_r_0, - dot(_S21, eye_ws_0) * neg_inv_z_0, 1.0f);
            col0_0 = vec4<f32>(_S19.x * inv_r_0, _S20.x * inv_r_0, _S21.x * neg_inv_z_0, 0.0f);
            col1_0 = _S37;
            col2_0 = _S38;
            col3_0 = _S39;
        }
        else
        {
            col0_0 = _S22;
            col1_0 = _S23;
            col2_0 = _S24;
            col3_0 = _S25;
        }
        var shadow_base_0 : u32 = c_0 * u32(16);
        write_vec4_to_shadow_0(shadow_base_0, col0_0);
        write_vec4_to_shadow_0(shadow_base_0 + u32(4), col1_0);
        write_vec4_to_shadow_0(shadow_base_0 + u32(8), col2_0);
        write_vec4_to_shadow_0(shadow_base_0 + u32(12), col3_0);
        var pass_base_0 : u32 = c_0 * _S13;
        write_vec4_to_cascade_pass_0(pass_base_0, col0_0);
        write_vec4_to_cascade_pass_0(pass_base_0 + u32(4), col1_0);
        write_vec4_to_cascade_pass_0(pass_base_0 + u32(8), col2_0);
        write_vec4_to_cascade_pass_0(pass_base_0 + u32(12), col3_0);
        write_vec4_to_cascade_pass_0(pass_base_0 + u32(16), input_0.camera_right_0);
        write_vec4_to_cascade_pass_0(pass_base_0 + u32(20), input_0.camera_up_0);
        write_vec4_to_cascade_pass_0(pass_base_0 + u32(24), input_0.camera_pos_0);
        c_0 = c_0 + u32(1);
    }
    write_vec4_to_shadow_0(u32(64), vec4<f32>(splits_0[i32(0)], splits_0[i32(1)], splits_0[i32(2)], splits_0[i32(3)]));
    write_vec4_to_shadow_0(u32(68), vec4<f32>(input_0.bias_params_0.x, input_0.bias_params_0.y, inv_shadow_map_size_0, f32(cascade_count_0)));
    return;
}

