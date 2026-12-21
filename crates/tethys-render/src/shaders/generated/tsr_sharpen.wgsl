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
@binding(1) @group(0) var history_resolved_tex_0 : texture_2d<f32>;

@binding(2) @group(0) var sharpened_output_tex_0 : texture_storage_2d<rgba16float, write>;

fn rcas_compressed_luma_0( rgb_0 : vec3<f32>) -> f32
{
    var _S1 : f32 = max(dot(rgb_0, vec3<f32>(0.2125999927520752f, 0.71520000696182251f, 0.072200000286102295f)), 0.0f);
    return _S1 / (1.0f + _S1);
}

@compute
@workgroup_size(8, 8, 1)
fn cs_tsr_sharpen(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var disp_w_0 : u32 = u32(tsr_0.display_size_0.x);
    var disp_h_0 : u32 = u32(tsr_0.display_size_0.y);
    var _S2 : bool;
    if(((gid_0.x) >= disp_w_0))
    {
        _S2 = true;
    }
    else
    {
        _S2 = ((gid_0.y) >= disp_h_0);
    }
    if(_S2)
    {
        return;
    }
    var max_coord_0 : vec2<i32> = vec2<i32>(max(i32(disp_w_0) - i32(1), i32(0)), max(i32(disp_h_0) - i32(1), i32(0)));
    var _S3 : vec2<u32> = gid_0.xy;
    var _S4 : vec2<i32> = vec2<i32>(_S3);
    var _S5 : vec3<i32> = vec3<i32>(_S4, i32(0));
    var center_0 : vec4<f32> = (textureLoad((history_resolved_tex_0), ((_S5)).xy, ((_S5)).z));
    var strength_0 : f32 = clamp(tsr_0.params_0.z, 0.0f, 1.0f);
    if((strength_0 <= 9.9999997473787516e-05f))
    {
        textureStore((sharpened_output_tex_0), (_S3), (center_0));
        return;
    }
    const _S6 : vec2<i32> = vec2<i32>(i32(0), i32(0));
    var _S7 : vec3<i32> = vec3<i32>(clamp(_S4 + vec2<i32>(i32(0), i32(-1)), _S6, max_coord_0), i32(0));
    var north_0 : vec3<f32> = (textureLoad((history_resolved_tex_0), ((_S7)).xy, ((_S7)).z)).xyz;
    var _S8 : vec3<i32> = vec3<i32>(clamp(_S4 + vec2<i32>(i32(0), i32(1)), _S6, max_coord_0), i32(0));
    var south_0 : vec3<f32> = (textureLoad((history_resolved_tex_0), ((_S8)).xy, ((_S8)).z)).xyz;
    var _S9 : vec3<i32> = vec3<i32>(clamp(_S4 + vec2<i32>(i32(-1), i32(0)), _S6, max_coord_0), i32(0));
    var west_0 : vec3<f32> = (textureLoad((history_resolved_tex_0), ((_S9)).xy, ((_S9)).z)).xyz;
    var _S10 : vec3<i32> = vec3<i32>(clamp(_S4 + vec2<i32>(i32(1), i32(0)), _S6, max_coord_0), i32(0));
    var east_0 : vec3<f32> = (textureLoad((history_resolved_tex_0), ((_S10)).xy, ((_S10)).z)).xyz;
    var _S11 : vec3<f32> = center_0.xyz;
    var lc_0 : f32 = rcas_compressed_luma_0(_S11);
    var ln_0 : f32 = rcas_compressed_luma_0(north_0);
    var ls_0 : f32 = rcas_compressed_luma_0(south_0);
    var lw_0 : f32 = rcas_compressed_luma_0(west_0);
    var le_0 : f32 = rcas_compressed_luma_0(east_0);
    var _S12 : f32 = max(lc_0, max(max(ln_0, ls_0), max(lw_0, le_0)));
    var w_0 : f32 = -0.1875f * strength_0 * sqrt(clamp(min(min(lc_0, min(min(ln_0, ls_0), min(lw_0, le_0))), 1.0f - _S12) / max(_S12, 9.9999997473787516e-05f), 0.0f, 1.0f));
    textureStore((sharpened_output_tex_0), (_S3), (vec4<f32>(max((_S11 + vec3<f32>(w_0) * (north_0 + south_0 + west_0 + east_0)) / vec3<f32>(max(1.0f + 4.0f * w_0, 0.25f)), vec3<f32>(0.0f, 0.0f, 0.0f)), center_0.w)));
    return;
}

