struct DofUniform_std140_0
{
    @align(16) dims_inv_0 : vec4<f32>,
    @align(16) camera_params_0 : vec4<f32>,
    @align(16) lens_params_0 : vec4<f32>,
    @align(16) tilt_params_0 : vec4<f32>,
    @align(16) flags_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> dof_0 : DofUniform_std140_0;
@binding(1) @group(0) var hdr_color_tex_0 : texture_2d<f32>;

@binding(3) @group(0) var coc_packed_out_0 : texture_storage_2d<rgba16float, write>;

@binding(2) @group(0) var depth_tex_0 : texture_2d<f32>;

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

fn linearize_dof_depth_0( raw_d_0 : f32,  near_z_0 : f32,  far_z_0 : f32,  is_ortho_0 : u32,  depth_is_linear_0 : u32) -> f32
{
    if(depth_is_linear_0 != u32(0))
    {
        return raw_d_0;
    }
    if((raw_d_0 >= 1.0f))
    {
        return far_z_0;
    }
    if(is_ortho_0 != u32(0))
    {
        return near_z_0 + raw_d_0 * (far_z_0 - near_z_0);
    }
    return near_z_0 * far_z_0 / max(far_z_0 - raw_d_0 * (far_z_0 - near_z_0), 9.99999997475242708e-07f);
}

@compute
@workgroup_size(8, 8, 1)
fn cs_dof_coc(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var height_0 : u32 = dof_0.flags_0.y;
    var _S3 : bool;
    if(((gid_0.x) >= (dof_0.flags_0.x)))
    {
        _S3 = true;
    }
    else
    {
        _S3 = ((gid_0.y) >= height_0);
    }
    if(_S3)
    {
        return;
    }
    var _S4 : vec2<u32> = gid_0.xy;
    var _S5 : vec3<i32> = vec3<i32>(vec2<i32>(_S4), i32(0));
    var hdr_rgb_0 : vec3<f32> = sanitize_hdr_0((textureLoad((hdr_color_tex_0), ((_S5)).xy, ((_S5)).z)).xyz);
    var max_r_0 : f32 = clamp(max(dof_0.camera_params_0.w, 0.0f) * (max(f32(height_0), 1.0f) / 1080.0f), 0.0f, 16.0f);
    if((max_r_0 <= 0.0f))
    {
        textureStore((coc_packed_out_0), (_S4), (vec4<f32>(hdr_rgb_0, 0.0f)));
        return;
    }
    var near_z_1 : f32 = dof_0.camera_params_0.x;
    var linear_z_0 : f32 = linearize_dof_depth_0((textureLoad((depth_tex_0), ((_S5)).xy, ((_S5)).z).x), near_z_1, dof_0.camera_params_0.y, dof_0.flags_0.z, dof_0.flags_0.w);
    var center_y_0 : f32 = clamp(dof_0.lens_params_0.x, 0.0f, 1.0f);
    var uv_y_0 : f32 = clamp((f32(gid_0.y) + 0.5f) * dof_0.dims_inv_0.w, 0.0f, 1.0f);
    var dy_0 : f32 = abs(uv_y_0 - center_y_0);
    var band_0 : f32 = clamp(dof_0.lens_params_0.y, 0.0f, 0.5f);
    var tilt_norm_0 : f32;
    if((dy_0 > band_0))
    {
        tilt_norm_0 = clamp((dy_0 - band_0) / max(0.5f - band_0, 9.9999997473787516e-05f), 0.0f, 1.0f);
    }
    else
    {
        tilt_norm_0 = 0.0f;
    }
    var tilt_smooth_0 : f32 = tilt_norm_0 * tilt_norm_0 * (3.0f - 2.0f * tilt_norm_0);
    var tilt_sign_0 : f32;
    if((uv_y_0 < center_y_0))
    {
        tilt_sign_0 = 1.0f;
    }
    else
    {
        if((uv_y_0 > center_y_0))
        {
            tilt_sign_0 = -1.0f;
        }
        else
        {
            tilt_sign_0 = 0.0f;
        }
    }
    var coc_tilt_0 : f32 = tilt_sign_0 * tilt_smooth_0 * clamp(dof_0.tilt_params_0.x, 0.0f, 2.0f) * max_r_0;
    var _S6 : f32 = max(near_z_1, 9.9999997473787516e-05f);
    var _S7 : f32 = max(linear_z_0, _S6);
    var raw_rel_defocus_0 : f32 = (_S7 - max(dof_0.camera_params_0.z, _S6)) / _S7;
    var deadzone_0 : f32 = 0.039999999105930328f * (1.0f - tilt_smooth_0);
    var abs_defocus_0 : f32 = abs(raw_rel_defocus_0);
    var rel_defocus_0 : f32;
    if((abs_defocus_0 > deadzone_0))
    {
        if((raw_rel_defocus_0 >= 0.0f))
        {
            rel_defocus_0 = 1.0f;
        }
        else
        {
            rel_defocus_0 = -1.0f;
        }
        rel_defocus_0 = rel_defocus_0 * ((abs_defocus_0 - deadzone_0) / (1.0f - deadzone_0));
    }
    else
    {
        rel_defocus_0 = 0.0f;
    }
    textureStore((coc_packed_out_0), (_S4), (vec4<f32>(hdr_rgb_0, clamp(rel_defocus_0 * (clamp(dof_0.lens_params_0.w, 10.0f, 300.0f) / 50.0f / (clamp(dof_0.lens_params_0.z, 0.69999998807907104f, 32.0f) / 2.7999999523162842f)) * max_r_0 + coc_tilt_0, - max_r_0, max_r_0))));
    return;
}

