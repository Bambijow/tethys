struct BloomUpsampleUniform_std140_0
{
    @align(16) lower_texel_size_radius_0 : vec4<f32>,
    @align(16) dst_dims_flags_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> bloom_0 : BloomUpsampleUniform_std140_0;
@binding(2) @group(0) var current_down_mip_tex_0 : texture_2d<f32>;

@binding(4) @group(0) var dst_up_mip_0 : texture_storage_2d<rgba16float, write>;

@binding(1) @group(0) var lower_mip_tex_0 : texture_2d<f32>;

@binding(3) @group(0) var linear_sampler_0 : sampler;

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
fn cs_bloom_upsample(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var dst_w_0 : u32 = bloom_0.dst_dims_flags_0.x;
    var dst_h_0 : u32 = bloom_0.dst_dims_flags_0.y;
    var _S3 : bool;
    if(((gid_0.x) >= dst_w_0))
    {
        _S3 = true;
    }
    else
    {
        _S3 = ((gid_0.y) >= dst_h_0);
    }
    if(_S3)
    {
        return;
    }
    var _S4 : vec2<u32> = gid_0.xy;
    var _S5 : vec3<i32> = vec3<i32>(vec2<i32>(_S4), i32(0));
    var current_down_0 : vec3<f32> = sanitize_hdr_0((textureLoad((current_down_mip_tex_0), ((_S5)).xy, ((_S5)).z)).xyz);
    if((bloom_0.dst_dims_flags_0.z) == u32(0))
    {
        textureStore((dst_up_mip_0), (_S4), (vec4<f32>(current_down_0, 1.0f)));
        return;
    }
    var uv_0 : vec2<f32> = (vec2<f32>(_S4) + vec2<f32>(0.5f, 0.5f)) / vec2<f32>(f32(dst_w_0), f32(dst_h_0));
    var lower_texel_0 : vec2<f32> = bloom_0.lower_texel_size_radius_0.xy;
    var radius_0 : f32 = clamp(bloom_0.lower_texel_size_radius_0.z, 0.25f, 4.0f);
    var x_0 : f32 = lower_texel_0.x * radius_0;
    var y_0 : f32 = lower_texel_0.y * radius_0;
    var min_uv_0 : vec2<f32> = vec2<f32>(0.5f) * lower_texel_0;
    var max_uv_0 : vec2<f32> = vec2<f32>(1.0f, 1.0f) - min_uv_0;
    var _S6 : f32 = - x_0;
    var _S7 : f32 = - y_0;
    textureStore((dst_up_mip_0), (_S4), (vec4<f32>(sanitize_hdr_0(current_down_0 + (sanitize_hdr_0((textureSampleLevel((lower_mip_tex_0), (linear_sampler_0), (clamp(uv_0, min_uv_0, max_uv_0)), (0.0f))).xyz) * vec3<f32>(4.0f) + (sanitize_hdr_0((textureSampleLevel((lower_mip_tex_0), (linear_sampler_0), (clamp(uv_0 + vec2<f32>(0.0f, y_0), min_uv_0, max_uv_0)), (0.0f))).xyz) + sanitize_hdr_0((textureSampleLevel((lower_mip_tex_0), (linear_sampler_0), (clamp(uv_0 + vec2<f32>(_S6, 0.0f), min_uv_0, max_uv_0)), (0.0f))).xyz) + sanitize_hdr_0((textureSampleLevel((lower_mip_tex_0), (linear_sampler_0), (clamp(uv_0 + vec2<f32>(x_0, 0.0f), min_uv_0, max_uv_0)), (0.0f))).xyz) + sanitize_hdr_0((textureSampleLevel((lower_mip_tex_0), (linear_sampler_0), (clamp(uv_0 + vec2<f32>(0.0f, _S7), min_uv_0, max_uv_0)), (0.0f))).xyz)) * vec3<f32>(2.0f) + (sanitize_hdr_0((textureSampleLevel((lower_mip_tex_0), (linear_sampler_0), (clamp(uv_0 + vec2<f32>(_S6, y_0), min_uv_0, max_uv_0)), (0.0f))).xyz) + sanitize_hdr_0((textureSampleLevel((lower_mip_tex_0), (linear_sampler_0), (clamp(uv_0 + vec2<f32>(x_0, y_0), min_uv_0, max_uv_0)), (0.0f))).xyz) + sanitize_hdr_0((textureSampleLevel((lower_mip_tex_0), (linear_sampler_0), (clamp(uv_0 + vec2<f32>(_S6, _S7), min_uv_0, max_uv_0)), (0.0f))).xyz) + sanitize_hdr_0((textureSampleLevel((lower_mip_tex_0), (linear_sampler_0), (clamp(uv_0 + vec2<f32>(x_0, _S7), min_uv_0, max_uv_0)), (0.0f))).xyz))) * vec3<f32>(0.0625f)), 1.0f)));
    return;
}

