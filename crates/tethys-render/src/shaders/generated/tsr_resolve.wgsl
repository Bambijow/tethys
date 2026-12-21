struct _MatrixStorage_float4x4_ColMajorstd140_0
{
    @align(16) data_0 : array<vec4<f32>, i32(4)>,
};

struct TsrUniforms_std140_0
{
    @align(16) curr_clip_to_prev_clip_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) render_size_0 : vec4<f32>,
    @align(16) display_size_0 : vec4<f32>,
    @align(16) jitter_px_uv_0 : vec4<f32>,
    @align(16) z_params_0 : vec4<f32>,
    @align(16) params_0 : vec4<f32>,
    @align(16) flags_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> tsr_0 : TsrUniforms_std140_0;
@binding(2) @group(0) var curr_depth_tex_0 : texture_2d<f32>;

@binding(4) @group(0) var reactive_mask_tex_0 : texture_2d<f32>;

@binding(1) @group(0) var curr_hdr_tex_0 : texture_2d<f32>;

@binding(3) @group(0) var motion_vectors_tex_0 : texture_2d<f32>;

@binding(7) @group(0) var linear_sampler_0 : sampler;

@binding(6) @group(0) var history_linear_depth_read_0 : texture_2d<f32>;

@binding(5) @group(0) var history_color_read_0 : texture_2d<f32>;

@binding(8) @group(0) var history_color_write_0 : texture_storage_2d<rgba16float, write>;

@binding(9) @group(0) var history_linear_depth_write_0 : texture_storage_2d<r32float, write>;

fn rgb_to_ycocg_0( rgb_0 : vec3<f32>) -> vec3<f32>
{
    var _S1 : f32 = rgb_0.x;
    var _S2 : f32 = 0.5f * rgb_0.y;
    var _S3 : f32 = rgb_0.z;
    var _S4 : f32 = 0.25f * _S3;
    return vec3<f32>(0.25f * _S1 + _S2 + _S4, 0.5f * _S1 - 0.5f * _S3, -0.25f * _S1 + _S2 - _S4);
}

fn linearize_depth_0( raw_depth_0 : f32,  z_params_1 : vec4<f32>) -> f32
{
    var near_z_0 : f32 = z_params_1.x;
    var far_z_0 : f32 = z_params_1.y;
    if(((z_params_1.z) > 0.5f))
    {
        return near_z_0 + raw_depth_0 * (far_z_0 - near_z_0);
    }
    return near_z_0 * far_z_0 / max(far_z_0 - raw_depth_0 * (far_z_0 - near_z_0), 9.99999997475242708e-07f);
}

fn sample_catmull_rom_5tap_0( tex_0 : texture_2d<f32>,  samp_0 : sampler,  uv_0 : vec2<f32>,  tex_size_0 : vec2<f32>,  inv_tex_size_0 : vec2<f32>) -> vec3<f32>
{
    var sample_pos_0 : vec2<f32> = uv_0 * tex_size_0;
    const _S5 : vec2<f32> = vec2<f32>(0.5f, 0.5f);
    var tex_pos1_0 : vec2<f32> = floor(sample_pos_0 - _S5) + _S5;
    var f_0 : vec2<f32> = sample_pos_0 - tex_pos1_0;
    const _S6 : vec2<f32> = vec2<f32>(-0.5f, -0.5f);
    const _S7 : vec2<f32> = vec2<f32>(1.0f, 1.0f);
    var _S8 : vec2<f32> = vec2<f32>(0.5f);
    var _S9 : vec2<f32> = _S8 * f_0;
    var w0_0 : vec2<f32> = f_0 * (_S6 + f_0 * (_S7 - _S9));
    var _S10 : vec2<f32> = f_0 * f_0;
    var _S11 : vec2<f32> = vec2<f32>(1.5f) * f_0;
    const _S12 : vec2<f32> = vec2<f32>(2.0f, 2.0f);
    var w2_0 : vec2<f32> = f_0 * (_S5 + f_0 * (_S12 - _S11));
    var w3_0 : vec2<f32> = _S10 * (_S6 + _S9);
    var w12_0 : vec2<f32> = _S7 + _S10 * (vec2<f32>(-2.5f, -2.5f) + _S11) + w2_0;
    var tex_pos0_0 : vec2<f32> = (tex_pos1_0 - _S7) * inv_tex_size_0;
    var tex_pos3_0 : vec2<f32> = (tex_pos1_0 + _S12) * inv_tex_size_0;
    var tex_pos12_0 : vec2<f32> = (tex_pos1_0 + w2_0 / max(w12_0, vec2<f32>(9.9999997473787516e-06f, 9.9999997473787516e-06f))) * inv_tex_size_0;
    var min_uv_0 : vec2<f32> = _S8 * inv_tex_size_0;
    var max_uv_0 : vec2<f32> = _S7 - min_uv_0;
    var _S13 : f32 = w12_0.x;
    var w_t_0 : f32 = _S13 * w0_0.y;
    var _S14 : f32 = w12_0.y;
    var w_l_0 : f32 = w0_0.x * _S14;
    var w_c_0 : f32 = _S13 * _S14;
    var w_r_0 : f32 = w3_0.x * _S14;
    var w_b_0 : f32 = _S13 * w3_0.y;
    var _S15 : f32 = tex_pos12_0.x;
    var _S16 : f32 = tex_pos12_0.y;
    return max(((textureSampleLevel((tex_0), (samp_0), (clamp(vec2<f32>(_S15, tex_pos0_0.y), min_uv_0, max_uv_0)), (0.0f))).xyz * vec3<f32>(w_t_0) + (textureSampleLevel((tex_0), (samp_0), (clamp(vec2<f32>(tex_pos0_0.x, _S16), min_uv_0, max_uv_0)), (0.0f))).xyz * vec3<f32>(w_l_0) + (textureSampleLevel((tex_0), (samp_0), (clamp(vec2<f32>(_S15, _S16), min_uv_0, max_uv_0)), (0.0f))).xyz * vec3<f32>(w_c_0) + (textureSampleLevel((tex_0), (samp_0), (clamp(vec2<f32>(tex_pos3_0.x, _S16), min_uv_0, max_uv_0)), (0.0f))).xyz * vec3<f32>(w_r_0) + (textureSampleLevel((tex_0), (samp_0), (clamp(vec2<f32>(_S15, tex_pos3_0.y), min_uv_0, max_uv_0)), (0.0f))).xyz * vec3<f32>(w_b_0)) / vec3<f32>(max(w_t_0 + w_l_0 + w_c_0 + w_r_0 + w_b_0, 9.9999997473787516e-06f)), vec3<f32>(0.0f, 0.0f, 0.0f));
}

fn min_history_depth_error_3x3_0( uv_1 : vec2<f32>,  max_coord_0 : vec2<i32>,  disp_size_0 : vec2<f32>,  expected_z_0 : f32) -> f32
{
    const _S17 : vec2<i32> = vec2<i32>(i32(0), i32(0));
    var _S18 : vec2<i32> = clamp(vec2<i32>(floor(uv_1 * disp_size_0)), _S17, max_coord_0);
    var dy_0 : i32 = i32(-1);
    var min_err_0 : f32 = 1.0e+09f;
    loop
    {
        if((dy_0 <= i32(1)))
        {
        }
        else
        {
            break;
        }
        var dx_0 : i32 = i32(-1);
        loop
        {
            if((dx_0 <= i32(1)))
            {
            }
            else
            {
                break;
            }
            var _S19 : vec3<i32> = vec3<i32>(clamp(_S18 + vec2<i32>(dx_0, dy_0), _S17, max_coord_0), i32(0));
            var _S20 : f32 = min(min_err_0, abs((textureLoad((history_linear_depth_read_0), ((_S19)).xy, ((_S19)).z).x) - expected_z_0));
            dx_0 = dx_0 + i32(1);
            min_err_0 = _S20;
        }
        dy_0 = dy_0 + i32(1);
    }
    return min_err_0;
}

fn max_history_depth_3x3_0( uv_2 : vec2<f32>,  max_coord_1 : vec2<i32>,  disp_size_1 : vec2<f32>) -> f32
{
    const _S21 : vec2<i32> = vec2<i32>(i32(0), i32(0));
    var _S22 : vec2<i32> = clamp(vec2<i32>(floor(uv_2 * disp_size_1)), _S21, max_coord_1);
    var dy_1 : i32 = i32(-1);
    var max_d_0 : f32 = 0.0f;
    loop
    {
        if((dy_1 <= i32(1)))
        {
        }
        else
        {
            break;
        }
        var dx_1 : i32 = i32(-1);
        loop
        {
            if((dx_1 <= i32(1)))
            {
            }
            else
            {
                break;
            }
            var _S23 : vec3<i32> = vec3<i32>(clamp(_S22 + vec2<i32>(dx_1, dy_1), _S21, max_coord_1), i32(0));
            var _S24 : f32 = max(max_d_0, (textureLoad((history_linear_depth_read_0), ((_S23)).xy, ((_S23)).z).x));
            dx_1 = dx_1 + i32(1);
            max_d_0 = _S24;
        }
        dy_1 = dy_1 + i32(1);
    }
    return max_d_0;
}

fn clip_aabb_ycocg_0( aabb_min_0 : vec3<f32>,  aabb_max_0 : vec3<f32>,  history_0 : vec3<f32>) -> vec3<f32>
{
    var _S25 : vec3<f32> = vec3<f32>(0.5f);
    var center_0 : vec3<f32> = _S25 * (aabb_max_0 + aabb_min_0);
    var offset_0 : vec3<f32> = history_0 - center_0;
    var ts_0 : vec3<f32> = abs(offset_0 / (_S25 * (aabb_max_0 - aabb_min_0) + vec3<f32>(9.9999997473787516e-06f, 9.9999997473787516e-06f, 9.9999997473787516e-06f)));
    var _S26 : f32 = max(ts_0.x, max(ts_0.y, ts_0.z));
    if((_S26 > 1.0f))
    {
        return center_0 + offset_0 / vec3<f32>(_S26);
    }
    return history_0;
}

fn ycocg_to_rgb_0( ycocg_0 : vec3<f32>) -> vec3<f32>
{
    var _S27 : f32 = ycocg_0.x;
    var _S28 : f32 = ycocg_0.z;
    var tmp_0 : f32 = _S27 - _S28;
    var _S29 : f32 = ycocg_0.y;
    return max(vec3<f32>(tmp_0 + _S29, _S27 + _S28, tmp_0 - _S29), vec3<f32>(0.0f, 0.0f, 0.0f));
}

@compute
@workgroup_size(8, 8, 1)
fn cs_tsr_resolve(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var best_depth_0 : f32;
    var disp_w_0 : u32 = u32(tsr_0.display_size_0.x);
    var disp_h_0 : u32 = u32(tsr_0.display_size_0.y);
    var sky_behind_prev_0 : bool;
    if(((gid_0.x) >= disp_w_0))
    {
        sky_behind_prev_0 = true;
    }
    else
    {
        sky_behind_prev_0 = ((gid_0.y) >= disp_h_0);
    }
    if(sky_behind_prev_0)
    {
        return;
    }
    var max_render_coord_0 : vec2<i32> = vec2<i32>(max(i32(tsr_0.render_size_0.x) - i32(1), i32(0)), max(i32(tsr_0.render_size_0.y) - i32(1), i32(0)));
    var max_display_coord_0 : vec2<i32> = vec2<i32>(max(i32(disp_w_0) - i32(1), i32(0)), max(i32(disp_h_0) - i32(1), i32(0)));
    var _S30 : vec2<u32> = gid_0.xy;
    var uv_3 : vec2<f32> = (vec2<f32>(_S30) + vec2<f32>(0.5f, 0.5f)) * tsr_0.display_size_0.zw;
    var min_render_uv_0 : vec2<f32> = vec2<f32>(0.5f) * tsr_0.render_size_0.zw;
    var curr_uv_0 : vec2<f32> = clamp(uv_3 + tsr_0.jitter_px_uv_0.zw, min_render_uv_0, vec2<f32>(1.0f, 1.0f) - min_render_uv_0);
    const _S31 : vec2<i32> = vec2<i32>(i32(0), i32(0));
    var center_px_0 : vec2<i32> = clamp(vec2<i32>(floor(curr_uv_0 * tsr_0.render_size_0.xy)), _S31, max_render_coord_0);
    const _S32 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
    const _S33 : vec3<f32> = vec3<f32>(1.0e+06f, 1.0e+06f, 1.0e+06f);
    const _S34 : vec3<f32> = vec3<f32>(-1.0e+06f, -1.0e+06f, -1.0e+06f);
    var dy_2 : i32 = i32(-1);
    var best_depth_1 : f32 = 1.0f;
    var max_reactive_0 : f32 = 0.0f;
    var min_rgb_0 : vec3<f32> = _S33;
    var max_rgb_0 : vec3<f32> = _S32;
    var min_ycocg_0 : vec3<f32> = _S33;
    var max_ycocg_0 : vec3<f32> = _S34;
    var best_coord_0 : vec2<i32> = center_px_0;
    var m1_0 : vec3<f32> = _S32;
    var m2_0 : vec3<f32> = _S32;
    loop
    {
        if((dy_2 <= i32(1)))
        {
        }
        else
        {
            break;
        }
        var dx_2 : i32 = i32(-1);
        best_depth_0 = best_depth_1;
        var best_coord_1 : vec2<i32> = best_coord_0;
        loop
        {
            if((dx_2 <= i32(1)))
            {
            }
            else
            {
                break;
            }
            var p_0 : vec2<i32> = clamp(center_px_0 + vec2<i32>(dx_2, dy_2), _S31, max_render_coord_0);
            var _S35 : vec3<i32> = vec3<i32>(p_0, i32(0));
            var d_0 : f32 = (textureLoad((curr_depth_tex_0), ((_S35)).xy, ((_S35)).z).x);
            if((d_0 < best_depth_0))
            {
                best_depth_0 = d_0;
                best_coord_1 = p_0;
            }
            var _S36 : f32 = max(max_reactive_0, (textureLoad((reactive_mask_tex_0), ((_S35)).xy, ((_S35)).z).x));
            var _S37 : vec3<f32> = max((textureLoad((curr_hdr_tex_0), ((_S35)).xy, ((_S35)).z)).xyz, _S32);
            var _S38 : vec3<f32> = min(min_rgb_0, _S37);
            var _S39 : vec3<f32> = max(max_rgb_0, _S37);
            var ycc_0 : vec3<f32> = rgb_to_ycocg_0(_S37);
            var m1_1 : vec3<f32> = m1_0 + ycc_0;
            var m2_1 : vec3<f32> = m2_0 + ycc_0 * ycc_0;
            var _S40 : vec3<f32> = min(min_ycocg_0, ycc_0);
            var _S41 : vec3<f32> = max(max_ycocg_0, ycc_0);
            dx_2 = dx_2 + i32(1);
            max_reactive_0 = _S36;
            min_rgb_0 = _S38;
            max_rgb_0 = _S39;
            min_ycocg_0 = _S40;
            max_ycocg_0 = _S41;
            m1_0 = m1_1;
            m2_0 = m2_1;
        }
        dy_2 = dy_2 + i32(1);
        best_depth_1 = best_depth_0;
        best_coord_0 = best_coord_1;
    }
    var _S42 : vec3<i32> = vec3<i32>(center_px_0, i32(0));
    var center_linear_z_0 : f32 = linearize_depth_0((textureLoad((curr_depth_tex_0), ((_S42)).xy, ((_S42)).z).x), tsr_0.z_params_0);
    var center_reactive_0 : f32 = (textureLoad((reactive_mask_tex_0), ((_S42)).xy, ((_S42)).z).x);
    if((max_reactive_0 > 0.5f))
    {
        best_depth_0 = max(center_reactive_0, max_reactive_0);
    }
    else
    {
        best_depth_0 = center_reactive_0;
    }
    var center_mv_0 : vec4<f32> = (textureLoad((motion_vectors_tex_0), ((_S42)).xy, ((_S42)).z));
    var _S43 : vec3<i32> = vec3<i32>(best_coord_0, i32(0));
    var _S44 : vec4<f32> = (textureLoad((motion_vectors_tex_0), ((_S43)).xy, ((_S43)).z));
    var mv_0 : vec4<f32> = _S44;
    var center_is_foreground_0 : bool = ((center_mv_0.w) >= 0.5f);
    if(!((_S44.w) >= 0.5f))
    {
        if((tsr_0.flags_0.x) != u32(0))
        {
            const _S45 : vec2<f32> = vec2<f32>(0.0f, 0.0f);
            mv_0.x = _S45.x;
            mv_0.y = _S45.y;
            sky_behind_prev_0 = false;
        }
        else
        {
            var prev_clip_0 : vec4<f32> = (((vec4<f32>(uv_3.x * 2.0f - 1.0f, 1.0f - uv_3.y * 2.0f, 1.0f, 1.0f)) * (mat4x4<f32>(tsr_0.curr_clip_to_prev_clip_0.data_0[i32(0)][i32(0)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(1)][i32(0)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(2)][i32(0)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(3)][i32(0)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(0)][i32(1)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(1)][i32(1)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(2)][i32(1)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(3)][i32(1)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(0)][i32(2)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(1)][i32(2)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(2)][i32(2)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(3)][i32(2)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(0)][i32(3)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(1)][i32(3)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(2)][i32(3)], tsr_0.curr_clip_to_prev_clip_0.data_0[i32(3)][i32(3)]))));
            var _S46 : f32 = prev_clip_0.w;
            var _S47 : bool = (_S46 > 9.99999997475242708e-07f);
            if(_S47)
            {
                var prev_ndc_0 : vec2<f32> = prev_clip_0.xy / vec2<f32>(_S46);
                var _S48 : vec2<f32> = vec2<f32>(prev_ndc_0.x * 0.5f + 0.5f, 0.5f - prev_ndc_0.y * 0.5f) - uv_3;
                mv_0.x = _S48.x;
                mv_0.y = _S48.y;
            }
            else
            {
                const _S49 : vec2<f32> = vec2<f32>(0.0f, 0.0f);
                mv_0.x = _S49.x;
                mv_0.y = _S49.y;
            }
            sky_behind_prev_0 = !_S47;
        }
    }
    else
    {
        sky_behind_prev_0 = false;
    }
    var curr_color_0 : vec3<f32> = clamp(sample_catmull_rom_5tap_0(curr_hdr_tex_0, linear_sampler_0, curr_uv_0, tsr_0.render_size_0.xy, tsr_0.render_size_0.zw), min_rgb_0, max_rgb_0);
    var curr_ycocg_0 : vec3<f32> = rgb_to_ycocg_0(curr_color_0);
    var _S50 : vec3<f32> = vec3<f32>(0.1111111119389534f);
    var mean_ycc_0 : vec3<f32> = m1_0 * _S50;
    var _S51 : vec3<f32> = vec3<f32>(max(tsr_0.params_0.y, 0.5f)) * sqrt(max(m2_0 * _S50 - mean_ycc_0 * mean_ycc_0, _S32));
    var _S52 : vec3<f32> = min(max(min_ycocg_0, mean_ycc_0 - _S51), curr_ycocg_0);
    var _S53 : vec3<f32> = max(min(max_ycocg_0, mean_ycc_0 + _S51), curr_ycocg_0);
    var prev_uv_0 : vec2<f32> = uv_3 + mv_0.xy;
    var _S54 : f32 = prev_uv_0.x;
    var in_bounds_0 : bool;
    if((_S54 >= 0.0f))
    {
        in_bounds_0 = (_S54 <= 1.0f);
    }
    else
    {
        in_bounds_0 = false;
    }
    if(in_bounds_0)
    {
        in_bounds_0 = ((prev_uv_0.y) >= 0.0f);
    }
    else
    {
        in_bounds_0 = false;
    }
    if(in_bounds_0)
    {
        in_bounds_0 = ((prev_uv_0.y) <= 1.0f);
    }
    else
    {
        in_bounds_0 = false;
    }
    if((tsr_0.flags_0.x) == u32(0))
    {
    }
    else
    {
        in_bounds_0 = false;
    }
    var history_valid_0 : bool;
    if(in_bounds_0)
    {
        history_valid_0 = !sky_behind_prev_0;
    }
    else
    {
        history_valid_0 = false;
    }
    if(history_valid_0)
    {
        if(center_is_foreground_0)
        {
            if(((min_history_depth_error_3x3_0(prev_uv_0, max_display_coord_0, tsr_0.display_size_0.xy, center_linear_z_0 + center_mv_0.z)) > (max(tsr_0.params_0.w, 0.05000000074505806f * abs(center_linear_z_0)))))
            {
                history_valid_0 = false;
            }
        }
        else
        {
            if(((max_history_depth_3x3_0(prev_uv_0, max_display_coord_0, tsr_0.display_size_0.xy)) < (tsr_0.z_params_0.y * 0.94999998807907104f)))
            {
                history_valid_0 = false;
            }
        }
    }
    if(history_valid_0)
    {
        sky_behind_prev_0 = (best_depth_0 < 0.99000000953674316f);
    }
    else
    {
        sky_behind_prev_0 = false;
    }
    var history_weight_0 : f32;
    var clipped_hist_rgb_0 : vec3<f32>;
    if(sky_behind_prev_0)
    {
        var _S55 : f32 = clamp(tsr_0.params_0.x, 0.0f, 0.99000000953674316f) * (1.0f - clamp(best_depth_0, 0.0f, 1.0f));
        clipped_hist_rgb_0 = ycocg_to_rgb_0(clip_aabb_ycocg_0(_S52, _S53, rgb_to_ycocg_0(sample_catmull_rom_5tap_0(history_color_read_0, linear_sampler_0, prev_uv_0, tsr_0.display_size_0.xy, tsr_0.display_size_0.zw))));
        history_weight_0 = _S55;
    }
    else
    {
        clipped_hist_rgb_0 = curr_color_0;
        history_weight_0 = 0.0f;
    }
    const _S56 : vec3<f32> = vec3<f32>(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f);
    var w_curr_0 : f32 = (1.0f - history_weight_0) / (1.0f + max(dot(curr_color_0, _S56), 0.0f));
    var w_hist_0 : f32 = history_weight_0 / (1.0f + max(dot(clipped_hist_rgb_0, _S56), 0.0f));
    textureStore((history_color_write_0), (_S30), (vec4<f32>(max((curr_color_0 * vec3<f32>(w_curr_0) + clipped_hist_rgb_0 * vec3<f32>(w_hist_0)) / vec3<f32>(max(w_curr_0 + w_hist_0, 9.9999997473787516e-06f)), _S32), 1.0f)));
    textureStore((history_linear_depth_write_0), (_S30), vec4<f32>((center_linear_z_0), 0, 0, 1));
    return;
}

