struct LightingAuditUniform_std140_0
{
    @align(16) output_width_0 : u32,
    @align(4) output_height_0 : u32,
    @align(8) internal_width_0 : u32,
    @align(4) internal_height_0 : u32,
    @align(16) halo_min_x_0 : u32,
    @align(4) halo_min_y_0 : u32,
    @align(8) halo_max_x_0 : u32,
    @align(4) halo_max_y_0 : u32,
    @align(16) has_focus_0 : u32,
    @align(4) input_is_srgb_encoded_0 : u32,
    @align(8) has_stencil_0 : u32,
    @align(4) skip_color_0 : u32,
};

@binding(0) @group(0) var<uniform> audit_0 : LightingAuditUniform_std140_0;
@binding(1) @group(0) var color_tex_0 : texture_2d<f32>;

@binding(4) @group(0) var<storage, read_write> audit_bins_0 : array<atomic<u32>>;

@binding(3) @group(0) var focus_mask_tex_0 : texture_2d<f32>;

@binding(2) @group(0) var stencil_tex_0 : texture_2d<u32>;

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

@compute
@workgroup_size(8, 8, 1)
fn cs_lighting_audit(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S1 : bool;
    if((audit_0.skip_color_0) == u32(0))
    {
        _S1 = ((gid_0.x) < (audit_0.output_width_0));
    }
    else
    {
        _S1 = false;
    }
    if(_S1)
    {
        _S1 = ((gid_0.y) < (audit_0.output_height_0));
    }
    else
    {
        _S1 = false;
    }
    if(_S1)
    {
        var _S2 : u32 = gid_0.x;
        var _S3 : u32 = gid_0.y;
        var _S4 : vec3<i32> = vec3<i32>(i32(_S2), i32(_S3), i32(0));
        var rgb_1 : vec3<f32> = (textureLoad((color_tex_0), ((_S4)).xy, ((_S4)).z)).xyz;
        var linear_rgb_0 : vec3<f32>;
        if((audit_0.input_is_srgb_encoded_0) != u32(0))
        {
            linear_rgb_0 = srgb_to_linear_0(rgb_1);
        }
        else
        {
            linear_rgb_0 = clamp(rgb_1, vec3<f32>(0.0f, 0.0f, 0.0f), vec3<f32>(1.0f, 1.0f, 1.0f));
        }
        var lum_0 : f32 = clamp(dot(linear_rgb_0, vec3<f32>(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f)), 0.0f, 1.0f);
        var _S5 : u32 = atomicAdd(&(audit_bins_0[min(u32(floor(lum_0 * 1023.0f + 0.5f)), u32(1023))]), u32(1));
        var log_bin_0 : u32;
        if((lum_0 > 0.0009765625f))
        {
            log_bin_0 = min(u32(max(floor((log2(lum_0) + 10.0f) * 1.6000000238418579f), 0.0f)), u32(15));
        }
        else
        {
            log_bin_0 = u32(0);
        }
        var _S6 : u32 = atomicAdd(&(audit_bins_0[u32(1024) + log_bin_0]), u32(1));
        if((lum_0 > 0.99000000953674316f))
        {
            var _S7 : u32 = atomicAdd(&(audit_bins_0[u32(1040)]), u32(1));
        }
        if((lum_0 < 0.019999999552965164f))
        {
            var _S8 : u32 = atomicAdd(&(audit_bins_0[u32(1041)]), u32(1));
        }
        if((audit_0.has_focus_0) != u32(0))
        {
            var _S9 : u32 = max(audit_0.internal_width_0, u32(1));
            var _S10 : u32 = max(audit_0.internal_height_0, u32(1));
            var _S11 : vec2<u32> = min(vec2<u32>(max(floor((vec2<f32>(f32(_S2), f32(_S3)) + vec2<f32>(0.5f, 0.5f)) * vec2<f32>(f32(_S9), f32(_S10)) / vec2<f32>(f32(max(audit_0.output_width_0, u32(1))), f32(max(audit_0.output_height_0, u32(1))))), vec2<f32>(0.0f, 0.0f))), vec2<u32>(_S9 - u32(1), _S10 - u32(1)));
            var _S12 : vec3<i32> = vec3<i32>(i32(_S11.x), i32(_S11.y), i32(0));
            var _S13 : u32 = min(u32(floor(lum_0 * 255.0f + 0.5f)), u32(255));
            if((((textureLoad((focus_mask_tex_0), ((_S12)).xy, ((_S12)).z)).x) > 0.5f))
            {
                var _S14 : u32 = atomicAdd(&(audit_bins_0[u32(1298) + _S13]), u32(1));
            }
            else
            {
                if((_S2 >= (audit_0.halo_min_x_0)))
                {
                    _S1 = (_S2 < (audit_0.halo_max_x_0));
                }
                else
                {
                    _S1 = false;
                }
                if(_S1)
                {
                    _S1 = (_S3 >= (audit_0.halo_min_y_0));
                }
                else
                {
                    _S1 = false;
                }
                if(_S1)
                {
                    _S1 = (_S3 < (audit_0.halo_max_y_0));
                }
                else
                {
                    _S1 = false;
                }
                if(_S1)
                {
                    var _S15 : u32 = atomicAdd(&(audit_bins_0[u32(1554) + _S13]), u32(1));
                }
            }
        }
    }
    if((audit_0.has_stencil_0) != u32(0))
    {
        _S1 = ((gid_0.x) < (audit_0.internal_width_0));
    }
    else
    {
        _S1 = false;
    }
    if(_S1)
    {
        _S1 = ((gid_0.y) < (audit_0.internal_height_0));
    }
    else
    {
        _S1 = false;
    }
    if(_S1)
    {
        var _S16 : vec3<i32> = vec3<i32>(i32(gid_0.x), i32(gid_0.y), i32(0));
        var _S17 : u32 = atomicAdd(&(audit_bins_0[u32(1042) + min((textureLoad((stencil_tex_0), ((_S16)).xy, ((_S16)).z).x), u32(255))]), u32(1));
    }
    return;
}

