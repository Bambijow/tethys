struct _MatrixStorage_float4x4_ColMajorstd140_0
{
    @align(16) data_0 : array<vec4<f32>, i32(4)>,
};

struct PrepassMeshInstanceUniform_std140_0
{
    @align(16) curr_model_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) prev_model_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) normal_mat_col0_0 : vec4<f32>,
    @align(16) normal_mat_col1_0 : vec4<f32>,
    @align(16) normal_mat_col2_0 : vec4<f32>,
    @align(16) skin_flags_0 : vec4<u32>,
};

@binding(0) @group(2) var<uniform> instance_0 : PrepassMeshInstanceUniform_std140_0;
struct _Array_std140_matrixx3Cfloatx2C4x2C4x3E128_0
{
    @align(16) data_1 : array<_MatrixStorage_float4x4_ColMajorstd140_0, i32(128)>,
};

struct SkinningPaletteUniform_std140_0
{
    @align(16) joints_0 : _Array_std140_matrixx3Cfloatx2C4x2C4x3E128_0,
};

@binding(1) @group(2) var<uniform> curr_skinning_0 : SkinningPaletteUniform_std140_0;
@binding(2) @group(2) var<uniform> prev_skinning_0 : SkinningPaletteUniform_std140_0;
struct PrepassFrameUniforms_std140_0
{
    @align(16) curr_view_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) curr_view_proj_jittered_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) curr_view_proj_unjittered_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) prev_view_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) prev_view_proj_unjittered_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) camera_right_0 : vec4<f32>,
    @align(16) camera_up_0 : vec4<f32>,
    @align(16) prev_camera_right_0 : vec4<f32>,
    @align(16) prev_camera_up_0 : vec4<f32>,
    @align(16) viewport_0 : vec4<f32>,
    @align(16) upscale_params_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> prepass_frame_0 : PrepassFrameUniforms_std140_0;
@binding(2) @group(1) var material_normal_tex_0 : texture_2d<f32>;

@binding(4) @group(1) var material_sampler_0 : sampler;

@binding(1) @group(1) var material_albedo_tex_0 : texture_2d<f32>;

struct MaterialUniform_std140_0
{
    @align(16) albedo_color_0 : vec4<f32>,
    @align(16) emissive_color_pad_0 : vec4<f32>,
    @align(16) pbr_params_0 : vec4<f32>,
    @align(16) toon_params_0 : vec4<f32>,
    @align(16) toon_shadow_tint_0 : vec4<f32>,
    @align(16) toon_rim_color_0 : vec4<f32>,
};

@binding(0) @group(1) var<uniform> material_0 : MaterialUniform_std140_0;
fn mat4_transform_dir_0( m_0 : mat4x4<f32>,  v_0 : vec3<f32>) -> vec3<f32>
{
    return (((vec4<f32>(v_0, 0.0f)) * (m_0))).xyz;
}

fn safe_normalize_or_0( v_1 : vec3<f32>,  fallback_0 : vec3<f32>) -> vec3<f32>
{
    var len_sq_0 : f32 = dot(v_1, v_1);
    if((len_sq_0 > 9.999999960041972e-13f))
    {
        return v_1 * vec3<f32>(inverseSqrt(len_sq_0));
    }
    return fallback_0;
}

fn reorthogonalize_tangent_0( normal_ws_0 : vec3<f32>,  tangent_ws_0 : vec3<f32>) -> vec3<f32>
{
    var ortho_0 : vec3<f32> = tangent_ws_0 - normal_ws_0 * vec3<f32>(dot(normal_ws_0, tangent_ws_0));
    var len_sq_1 : f32 = dot(ortho_0, ortho_0);
    if((len_sq_1 > 1.00000001335143196e-10f))
    {
        return ortho_0 * vec3<f32>(inverseSqrt(len_sq_1));
    }
    return tangent_ws_0;
}

struct PrepassMeshVaryings_0
{
    @builtin(position) clip_pos_0 : vec4<f32>,
    @location(0) curr_unjittered_clip_0 : vec4<f32>,
    @location(1) prev_unjittered_clip_0 : vec4<f32>,
    @location(2) curr_prev_view_z_0 : vec2<f32>,
    @location(3) geo_normal_ws_0 : vec3<f32>,
    @location(4) tangent_ws_1 : vec4<f32>,
    @location(5) uv_0 : vec2<f32>,
    @location(6) reactive_0 : f32,
};

struct vertexInput_0
{
    @location(0) pos_0 : vec3<f32>,
    @location(1) normal_0 : vec3<f32>,
    @location(2) tangent_0 : vec4<f32>,
    @location(3) uv0_0 : vec2<f32>,
    @interpolate(flat) @location(4) joints_1 : vec4<u32>,
    @location(5) weights_0 : vec4<f32>,
};

@vertex
fn vs_prepass_mesh( _S1 : vertexInput_0) -> PrepassMeshVaryings_0
{
    var curr_model_pos_0 : vec4<f32> = vec4<f32>(_S1.pos_0, 1.0f);
    var curr_model_tangent_0 : vec3<f32> = _S1.tangent_0.xyz;
    var w_sum_0 : f32 = _S1.weights_0.x + _S1.weights_0.y + _S1.weights_0.z + _S1.weights_0.w;
    var has_weights_0 : bool = (w_sum_0 > 9.99999997475242708e-07f);
    var nw_0 : vec4<f32>;
    if(has_weights_0)
    {
        nw_0 = _S1.weights_0 / vec4<f32>(w_sum_0);
    }
    else
    {
        nw_0 = vec4<f32>(0.0f, 0.0f, 0.0f, 0.0f);
    }
    var _S2 : bool;
    if((instance_0.skin_flags_0.x) != u32(0))
    {
        _S2 = has_weights_0;
    }
    else
    {
        _S2 = false;
    }
    var curr_model_pos_1 : vec4<f32>;
    var curr_model_normal_0 : vec3<f32>;
    var curr_model_tangent_1 : vec3<f32>;
    if(_S2)
    {
        var base_offset_0 : u32 = instance_0.skin_flags_0.y;
        var _S3 : mat4x4<f32> = mat4x4<f32>(curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(3)]);
        var _S4 : mat4x4<f32> = mat4x4<f32>(nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x);
        var _S5 : mat4x4<f32> = mat4x4<f32>(curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(3)]);
        var _S6 : mat4x4<f32> = mat4x4<f32>(nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y);
        var _S7 : mat4x4<f32> = mat4x4<f32>(curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(3)]);
        var _S8 : mat4x4<f32> = mat4x4<f32>(nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z);
        var _S9 : mat4x4<f32> = mat4x4<f32>(curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(0)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(1)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(2)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(3)], curr_skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(3)]);
        var _S10 : mat4x4<f32> = mat4x4<f32>(nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w);
        var skin_mat_0 : mat4x4<f32> = mat4x4<f32>(_S3[0] * _S4[0], _S3[1] * _S4[1], _S3[2] * _S4[2], _S3[3] * _S4[3]) + mat4x4<f32>(_S5[0] * _S6[0], _S5[1] * _S6[1], _S5[2] * _S6[2], _S5[3] * _S6[3]) + mat4x4<f32>(_S7[0] * _S8[0], _S7[1] * _S8[1], _S7[2] * _S8[2], _S7[3] * _S8[3]) + mat4x4<f32>(_S9[0] * _S10[0], _S9[1] * _S10[1], _S9[2] * _S10[2], _S9[3] * _S10[3]);
        var _S11 : vec3<f32> = mat4_transform_dir_0(skin_mat_0, _S1.normal_0);
        var _S12 : vec3<f32> = mat4_transform_dir_0(skin_mat_0, curr_model_tangent_0);
        curr_model_pos_1 = (((curr_model_pos_0) * (skin_mat_0)));
        curr_model_normal_0 = _S11;
        curr_model_tangent_1 = _S12;
    }
    else
    {
        curr_model_pos_1 = curr_model_pos_0;
        curr_model_normal_0 = _S1.normal_0;
        curr_model_tangent_1 = curr_model_tangent_0;
    }
    if((instance_0.skin_flags_0.z) != u32(0))
    {
        _S2 = has_weights_0;
    }
    else
    {
        _S2 = false;
    }
    var prev_model_pos_0 : vec4<f32>;
    if(_S2)
    {
        var prev_base_0 : u32 = instance_0.skin_flags_0.w;
        var _S13 : mat4x4<f32> = mat4x4<f32>(prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(3)]);
        var _S14 : mat4x4<f32> = mat4x4<f32>(nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x);
        var _S15 : mat4x4<f32> = mat4x4<f32>(prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(3)]);
        var _S16 : mat4x4<f32> = mat4x4<f32>(nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y);
        var _S17 : mat4x4<f32> = mat4x4<f32>(prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(3)]);
        var _S18 : mat4x4<f32> = mat4x4<f32>(nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z);
        var _S19 : mat4x4<f32> = mat4x4<f32>(prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(0)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(1)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(2)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(3)], prev_skinning_0.joints_0.data_1[min(prev_base_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(3)]);
        var _S20 : mat4x4<f32> = mat4x4<f32>(nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w);
        prev_model_pos_0 = (((curr_model_pos_0) * (mat4x4<f32>(_S13[0] * _S14[0], _S13[1] * _S14[1], _S13[2] * _S14[2], _S13[3] * _S14[3]) + mat4x4<f32>(_S15[0] * _S16[0], _S15[1] * _S16[1], _S15[2] * _S16[2], _S15[3] * _S16[3]) + mat4x4<f32>(_S17[0] * _S18[0], _S17[1] * _S18[1], _S17[2] * _S18[2], _S17[3] * _S18[3]) + mat4x4<f32>(_S19[0] * _S20[0], _S19[1] * _S20[1], _S19[2] * _S20[2], _S19[3] * _S20[3]))));
    }
    else
    {
        prev_model_pos_0 = curr_model_pos_0;
    }
    var curr_world_pos4_0 : vec4<f32> = (((curr_model_pos_1) * (mat4x4<f32>(instance_0.curr_model_0.data_0[i32(0)][i32(0)], instance_0.curr_model_0.data_0[i32(1)][i32(0)], instance_0.curr_model_0.data_0[i32(2)][i32(0)], instance_0.curr_model_0.data_0[i32(3)][i32(0)], instance_0.curr_model_0.data_0[i32(0)][i32(1)], instance_0.curr_model_0.data_0[i32(1)][i32(1)], instance_0.curr_model_0.data_0[i32(2)][i32(1)], instance_0.curr_model_0.data_0[i32(3)][i32(1)], instance_0.curr_model_0.data_0[i32(0)][i32(2)], instance_0.curr_model_0.data_0[i32(1)][i32(2)], instance_0.curr_model_0.data_0[i32(2)][i32(2)], instance_0.curr_model_0.data_0[i32(3)][i32(2)], instance_0.curr_model_0.data_0[i32(0)][i32(3)], instance_0.curr_model_0.data_0[i32(1)][i32(3)], instance_0.curr_model_0.data_0[i32(2)][i32(3)], instance_0.curr_model_0.data_0[i32(3)][i32(3)]))));
    var prev_world_pos4_0 : vec4<f32> = (((prev_model_pos_0) * (mat4x4<f32>(instance_0.prev_model_0.data_0[i32(0)][i32(0)], instance_0.prev_model_0.data_0[i32(1)][i32(0)], instance_0.prev_model_0.data_0[i32(2)][i32(0)], instance_0.prev_model_0.data_0[i32(3)][i32(0)], instance_0.prev_model_0.data_0[i32(0)][i32(1)], instance_0.prev_model_0.data_0[i32(1)][i32(1)], instance_0.prev_model_0.data_0[i32(2)][i32(1)], instance_0.prev_model_0.data_0[i32(3)][i32(1)], instance_0.prev_model_0.data_0[i32(0)][i32(2)], instance_0.prev_model_0.data_0[i32(1)][i32(2)], instance_0.prev_model_0.data_0[i32(2)][i32(2)], instance_0.prev_model_0.data_0[i32(3)][i32(2)], instance_0.prev_model_0.data_0[i32(0)][i32(3)], instance_0.prev_model_0.data_0[i32(1)][i32(3)], instance_0.prev_model_0.data_0[i32(2)][i32(3)], instance_0.prev_model_0.data_0[i32(3)][i32(3)]))));
    var geo_n_0 : vec3<f32> = safe_normalize_or_0(instance_0.normal_mat_col0_0.xyz * vec3<f32>(curr_model_normal_0.x) + instance_0.normal_mat_col1_0.xyz * vec3<f32>(curr_model_normal_0.y) + instance_0.normal_mat_col2_0.xyz * vec3<f32>(curr_model_normal_0.z), vec3<f32>(0.0f, 1.0f, 0.0f));
    var ortho_t_0 : vec3<f32> = reorthogonalize_tangent_0(geo_n_0, safe_normalize_or_0(mat4_transform_dir_0(mat4x4<f32>(instance_0.curr_model_0.data_0[i32(0)][i32(0)], instance_0.curr_model_0.data_0[i32(1)][i32(0)], instance_0.curr_model_0.data_0[i32(2)][i32(0)], instance_0.curr_model_0.data_0[i32(3)][i32(0)], instance_0.curr_model_0.data_0[i32(0)][i32(1)], instance_0.curr_model_0.data_0[i32(1)][i32(1)], instance_0.curr_model_0.data_0[i32(2)][i32(1)], instance_0.curr_model_0.data_0[i32(3)][i32(1)], instance_0.curr_model_0.data_0[i32(0)][i32(2)], instance_0.curr_model_0.data_0[i32(1)][i32(2)], instance_0.curr_model_0.data_0[i32(2)][i32(2)], instance_0.curr_model_0.data_0[i32(3)][i32(2)], instance_0.curr_model_0.data_0[i32(0)][i32(3)], instance_0.curr_model_0.data_0[i32(1)][i32(3)], instance_0.curr_model_0.data_0[i32(2)][i32(3)], instance_0.curr_model_0.data_0[i32(3)][i32(3)]), curr_model_tangent_1), vec3<f32>(1.0f, 0.0f, 0.0f)));
    var handedness_0 : f32;
    if(((_S1.tangent_0.w * instance_0.normal_mat_col0_0.w) < 0.0f))
    {
        handedness_0 = -1.0f;
    }
    else
    {
        handedness_0 = 1.0f;
    }
    var curr_view_z_0 : f32 = - (((curr_world_pos4_0) * (mat4x4<f32>(prepass_frame_0.curr_view_0.data_0[i32(0)][i32(0)], prepass_frame_0.curr_view_0.data_0[i32(1)][i32(0)], prepass_frame_0.curr_view_0.data_0[i32(2)][i32(0)], prepass_frame_0.curr_view_0.data_0[i32(3)][i32(0)], prepass_frame_0.curr_view_0.data_0[i32(0)][i32(1)], prepass_frame_0.curr_view_0.data_0[i32(1)][i32(1)], prepass_frame_0.curr_view_0.data_0[i32(2)][i32(1)], prepass_frame_0.curr_view_0.data_0[i32(3)][i32(1)], prepass_frame_0.curr_view_0.data_0[i32(0)][i32(2)], prepass_frame_0.curr_view_0.data_0[i32(1)][i32(2)], prepass_frame_0.curr_view_0.data_0[i32(2)][i32(2)], prepass_frame_0.curr_view_0.data_0[i32(3)][i32(2)], prepass_frame_0.curr_view_0.data_0[i32(0)][i32(3)], prepass_frame_0.curr_view_0.data_0[i32(1)][i32(3)], prepass_frame_0.curr_view_0.data_0[i32(2)][i32(3)], prepass_frame_0.curr_view_0.data_0[i32(3)][i32(3)])))).z;
    var prev_view_z_0 : f32 = - (((prev_world_pos4_0) * (mat4x4<f32>(prepass_frame_0.prev_view_0.data_0[i32(0)][i32(0)], prepass_frame_0.prev_view_0.data_0[i32(1)][i32(0)], prepass_frame_0.prev_view_0.data_0[i32(2)][i32(0)], prepass_frame_0.prev_view_0.data_0[i32(3)][i32(0)], prepass_frame_0.prev_view_0.data_0[i32(0)][i32(1)], prepass_frame_0.prev_view_0.data_0[i32(1)][i32(1)], prepass_frame_0.prev_view_0.data_0[i32(2)][i32(1)], prepass_frame_0.prev_view_0.data_0[i32(3)][i32(1)], prepass_frame_0.prev_view_0.data_0[i32(0)][i32(2)], prepass_frame_0.prev_view_0.data_0[i32(1)][i32(2)], prepass_frame_0.prev_view_0.data_0[i32(2)][i32(2)], prepass_frame_0.prev_view_0.data_0[i32(3)][i32(2)], prepass_frame_0.prev_view_0.data_0[i32(0)][i32(3)], prepass_frame_0.prev_view_0.data_0[i32(1)][i32(3)], prepass_frame_0.prev_view_0.data_0[i32(2)][i32(3)], prepass_frame_0.prev_view_0.data_0[i32(3)][i32(3)])))).z;
    var out_v_0 : PrepassMeshVaryings_0;
    out_v_0.clip_pos_0 = (((curr_world_pos4_0) * (mat4x4<f32>(prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(0)][i32(0)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(1)][i32(0)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(2)][i32(0)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(3)][i32(0)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(0)][i32(1)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(1)][i32(1)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(2)][i32(1)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(3)][i32(1)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(0)][i32(2)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(1)][i32(2)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(2)][i32(2)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(3)][i32(2)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(0)][i32(3)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(1)][i32(3)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(2)][i32(3)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(3)][i32(3)]))));
    out_v_0.curr_unjittered_clip_0 = (((curr_world_pos4_0) * (mat4x4<f32>(prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(0)][i32(0)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(1)][i32(0)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(2)][i32(0)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(3)][i32(0)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(0)][i32(1)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(1)][i32(1)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(2)][i32(1)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(3)][i32(1)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(0)][i32(2)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(1)][i32(2)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(2)][i32(2)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(3)][i32(2)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(0)][i32(3)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(1)][i32(3)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(2)][i32(3)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(3)][i32(3)]))));
    out_v_0.prev_unjittered_clip_0 = (((prev_world_pos4_0) * (mat4x4<f32>(prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(0)][i32(0)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(1)][i32(0)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(2)][i32(0)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(3)][i32(0)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(0)][i32(1)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(1)][i32(1)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(2)][i32(1)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(3)][i32(1)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(0)][i32(2)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(1)][i32(2)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(2)][i32(2)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(3)][i32(2)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(0)][i32(3)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(1)][i32(3)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(2)][i32(3)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(3)][i32(3)]))));
    out_v_0.curr_prev_view_z_0 = vec2<f32>(curr_view_z_0, prev_view_z_0);
    out_v_0.geo_normal_ws_0 = geo_n_0;
    out_v_0.tangent_ws_1 = vec4<f32>(ortho_t_0, handedness_0);
    out_v_0.uv_0 = _S1.uv0_0;
    out_v_0.reactive_0 = instance_0.normal_mat_col1_0.w;
    return out_v_0;
}

fn decode_tangent_normal_0( raw_0 : vec3<f32>) -> vec3<f32>
{
    var _S21 : f32 = raw_0.x;
    var is_flat_u8_0 : bool;
    if(((abs(_S21 - 0.50196081399917603f)) < 9.9999997473787516e-05f))
    {
        is_flat_u8_0 = ((abs(raw_0.y - 0.50196081399917603f)) < 9.9999997473787516e-05f);
    }
    else
    {
        is_flat_u8_0 = false;
    }
    if(is_flat_u8_0)
    {
        is_flat_u8_0 = ((raw_0.z) > 0.99900001287460327f);
    }
    else
    {
        is_flat_u8_0 = false;
    }
    var is_flat_half_0 : bool;
    if(((abs(_S21 - 0.5f)) < 9.9999997473787516e-06f))
    {
        is_flat_half_0 = ((abs(raw_0.y - 0.5f)) < 9.9999997473787516e-06f);
    }
    else
    {
        is_flat_half_0 = false;
    }
    if(is_flat_half_0)
    {
        is_flat_half_0 = ((raw_0.z) > 0.99900001287460327f);
    }
    else
    {
        is_flat_half_0 = false;
    }
    if(is_flat_u8_0)
    {
        is_flat_u8_0 = true;
    }
    else
    {
        is_flat_u8_0 = is_flat_half_0;
    }
    if(is_flat_u8_0)
    {
        return vec3<f32>(0.0f, 0.0f, 1.0f);
    }
    return safe_normalize_or_0(raw_0 * vec3<f32>(2.0f) - vec3<f32>(1.0f, 1.0f, 1.0f), vec3<f32>(0.0f, 0.0f, 1.0f));
}

fn clip_to_uv_0( clip_0 : vec4<f32>) -> vec2<f32>
{
    var _S22 : f32 = clip_0.w;
    var inv_w_0 : f32;
    if(((abs(_S22)) > 1.00000001168609742e-07f))
    {
        inv_w_0 = 1.0f / _S22;
    }
    else
    {
        inv_w_0 = 0.0f;
    }
    var ndc_0 : vec2<f32> = clip_0.xy * vec2<f32>(inv_w_0);
    return vec2<f32>(ndc_0.x * 0.5f + 0.5f, 0.5f - ndc_0.y * 0.5f);
}

fn oct_sign_not_zero_0( v_2 : vec2<f32>) -> vec2<f32>
{
    var _S23 : f32;
    if(((v_2.x) >= 0.0f))
    {
        _S23 = 1.0f;
    }
    else
    {
        _S23 = -1.0f;
    }
    var _S24 : f32;
    if(((v_2.y) >= 0.0f))
    {
        _S24 = 1.0f;
    }
    else
    {
        _S24 = -1.0f;
    }
    return vec2<f32>(_S23, _S24);
}

fn encode_octahedral_normal_0( n_0 : vec3<f32>) -> vec2<f32>
{
    var _S25 : f32 = n_0.z;
    var denom_0 : f32 = abs(n_0.x) + abs(n_0.y) + abs(_S25);
    var p_0 : vec2<f32>;
    if((denom_0 > 9.99999993922529029e-09f))
    {
        p_0 = n_0.xy / vec2<f32>(denom_0);
    }
    else
    {
        p_0 = vec2<f32>(0.0f, 0.0f);
    }
    if((_S25 < 0.0f))
    {
        p_0 = (vec2<f32>(1.0f, 1.0f) - abs(p_0.yx)) * oct_sign_not_zero_0(p_0);
    }
    return clamp(p_0, vec2<f32>(-1.0f, -1.0f), vec2<f32>(1.0f, 1.0f));
}

struct PrepassTargets_0
{
    @location(0) oct_normal_0 : vec2<f32>,
    @location(1) motion_vector_0 : vec4<f32>,
    @location(2) reactive_mask_0 : f32,
};

fn write_prepass_mesh_targets_0( input_0 : PrepassMeshVaryings_0,  front_facing_0 : bool,  normal_sample_0 : vec3<f32>) -> PrepassTargets_0
{
    var base_geo_n_0 : vec3<f32> = safe_normalize_or_0(input_0.geo_normal_ws_0, vec3<f32>(0.0f, 1.0f, 0.0f));
    var base_t_0 : vec3<f32> = reorthogonalize_tangent_0(base_geo_n_0, safe_normalize_or_0(input_0.tangent_ws_1.xyz, vec3<f32>(1.0f, 0.0f, 0.0f)));
    var base_b_0 : vec3<f32> = cross(base_geo_n_0, base_t_0) * vec3<f32>(input_0.tangent_ws_1.w);
    var face_sign_0 : f32;
    if(front_facing_0)
    {
        face_sign_0 = 1.0f;
    }
    else
    {
        face_sign_0 = -1.0f;
    }
    var geo_n_1 : vec3<f32> = base_geo_n_0 * vec3<f32>(face_sign_0);
    var n_ts_0 : vec3<f32> = decode_tangent_normal_0(normal_sample_0);
    var shading_n_0 : vec3<f32> = safe_normalize_or_0(base_t_0 * vec3<f32>(n_ts_0.x) + base_b_0 * vec3<f32>(n_ts_0.y) + geo_n_1 * vec3<f32>(n_ts_0.z), geo_n_1);
    const _S26 : vec2<f32> = vec2<f32>(0.0f, 0.0f);
    var mv_z_0 : f32;
    var mv_xy_0 : vec2<f32>;
    if(((prepass_frame_0.upscale_params_0.w) <= 0.5f))
    {
        var _S27 : f32 = input_0.curr_prev_view_z_0.y - input_0.curr_prev_view_z_0.x;
        mv_xy_0 = clip_to_uv_0(input_0.prev_unjittered_clip_0) - clip_to_uv_0(input_0.curr_unjittered_clip_0);
        mv_z_0 = _S27;
    }
    else
    {
        mv_xy_0 = _S26;
        mv_z_0 = 0.0f;
    }
    var out_t_0 : PrepassTargets_0;
    out_t_0.oct_normal_0 = encode_octahedral_normal_0(shading_n_0);
    out_t_0.motion_vector_0 = vec4<f32>(mv_xy_0.x, mv_xy_0.y, mv_z_0, 1.0f);
    out_t_0.reactive_mask_0 = clamp(input_0.reactive_0, 0.0f, 1.0f);
    return out_t_0;
}

struct pixelInput_0
{
    @location(0) curr_unjittered_clip_1 : vec4<f32>,
    @location(1) prev_unjittered_clip_1 : vec4<f32>,
    @location(2) curr_prev_view_z_1 : vec2<f32>,
    @location(3) geo_normal_ws_1 : vec3<f32>,
    @location(4) tangent_ws_2 : vec4<f32>,
    @location(5) uv_1 : vec2<f32>,
    @location(6) reactive_1 : f32,
};

@fragment
fn fs_prepass_mesh_opaque( _S28 : pixelInput_0, @builtin(front_facing) front_facing_1 : bool, @builtin(position) clip_pos_1 : vec4<f32>) -> PrepassTargets_0
{
    var _S29 : PrepassMeshVaryings_0 = PrepassMeshVaryings_0( clip_pos_1, _S28.curr_unjittered_clip_1, _S28.prev_unjittered_clip_1, _S28.curr_prev_view_z_1, _S28.geo_normal_ws_1, _S28.tangent_ws_2, _S28.uv_1, _S28.reactive_1 );
    return write_prepass_mesh_targets_0(_S29, front_facing_1, (textureSampleBias((material_normal_tex_0), (material_sampler_0), (_S28.uv_1), (clamp(prepass_frame_0.upscale_params_0.x, -2.0f, 0.0f)))).xyz);
}

struct pixelInput_1
{
    @location(0) curr_unjittered_clip_2 : vec4<f32>,
    @location(1) prev_unjittered_clip_2 : vec4<f32>,
    @location(2) curr_prev_view_z_2 : vec2<f32>,
    @location(3) geo_normal_ws_2 : vec3<f32>,
    @location(4) tangent_ws_3 : vec4<f32>,
    @location(5) uv_2 : vec2<f32>,
    @location(6) reactive_2 : f32,
};

@fragment
fn fs_prepass_mesh_mask( _S30 : pixelInput_1, @builtin(front_facing) front_facing_2 : bool, @builtin(position) clip_pos_2 : vec4<f32>) -> PrepassTargets_0
{
    var _S31 : PrepassMeshVaryings_0 = PrepassMeshVaryings_0( clip_pos_2, _S30.curr_unjittered_clip_2, _S30.prev_unjittered_clip_2, _S30.curr_prev_view_z_2, _S30.geo_normal_ws_2, _S30.tangent_ws_3, _S30.uv_2, _S30.reactive_2 );
    var mip_bias_0 : f32 = clamp(prepass_frame_0.upscale_params_0.x, -2.0f, 0.0f);
    var normal_sample_1 : vec3<f32> = (textureSampleBias((material_normal_tex_0), (material_sampler_0), (_S30.uv_2), (mip_bias_0))).xyz;
    if((((textureSampleBias((material_albedo_tex_0), (material_sampler_0), (_S30.uv_2), (mip_bias_0))).w * material_0.albedo_color_0.w) < (material_0.pbr_params_0.z)))
    {
        discard;
    }
    return write_prepass_mesh_targets_0(_S31, front_facing_2, normal_sample_1);
}

struct pixelOutput_0
{
    @location(0) output_0 : f32,
};

struct pixelInput_2
{
    @location(0) curr_unjittered_clip_3 : vec4<f32>,
    @location(1) prev_unjittered_clip_3 : vec4<f32>,
    @location(2) curr_prev_view_z_3 : vec2<f32>,
    @location(3) geo_normal_ws_3 : vec3<f32>,
    @location(4) tangent_ws_4 : vec4<f32>,
    @location(5) uv_3 : vec2<f32>,
    @location(6) reactive_3 : f32,
};

@fragment
fn fs_prepass_mesh_reactive_vfx( _S32 : pixelInput_2, @builtin(position) clip_pos_3 : vec4<f32>) -> pixelOutput_0
{
    var _S33 : f32;
    if((((textureSampleBias((material_albedo_tex_0), (material_sampler_0), (_S32.uv_3), (clamp(prepass_frame_0.upscale_params_0.x, -2.0f, 0.0f)))).w * material_0.albedo_color_0.w) > 0.0099999997764825821f))
    {
        _S33 = 1.0f;
    }
    else
    {
        _S33 = 0.0f;
    }
    var _S34 : pixelOutput_0 = pixelOutput_0( _S33 );
    return _S34;
}

