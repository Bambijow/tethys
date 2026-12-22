struct _MatrixStorage_float4x4_ColMajorstd140_0
{
    @align(16) data_0 : array<vec4<f32>, i32(4)>,
};

struct MeshInstanceUniform_std140_0
{
    @align(16) model_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) normal_mat_col0_0 : vec4<f32>,
    @align(16) normal_mat_col1_0 : vec4<f32>,
    @align(16) normal_mat_col2_0 : vec4<f32>,
    @align(16) skin_flags_0 : vec4<u32>,
};

@binding(0) @group(2) var<uniform> instance_0 : MeshInstanceUniform_std140_0;
struct _Array_std140_matrixx3Cfloatx2C4x2C4x3E128_0
{
    @align(16) data_1 : array<_MatrixStorage_float4x4_ColMajorstd140_0, i32(128)>,
};

struct SkinningPaletteUniform_std140_0
{
    @align(16) joints_0 : _Array_std140_matrixx3Cfloatx2C4x2C4x3E128_0,
};

@binding(1) @group(2) var<uniform> skinning_0 : SkinningPaletteUniform_std140_0;
struct Rc2dSceneFrameUniform_std140_0
{
    @align(16) view_proj_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) camera_right_0 : vec4<f32>,
    @align(16) camera_up_0 : vec4<f32>,
    @align(16) dir_light_dir_bounce_0 : vec4<f32>,
    @align(16) dir_light_color_enabled_0 : vec4<f32>,
    @align(16) size_params_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> rc2d_frame_0 : Rc2dSceneFrameUniform_std140_0;
@binding(1) @group(1) var material_albedo_tex_0 : texture_2d<f32>;

@binding(4) @group(1) var material_sampler_0 : sampler;

@binding(3) @group(1) var material_emissive_tex_0 : texture_2d<f32>;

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

struct Rc2dMeshVaryings_0
{
    @builtin(position) clip_pos_0 : vec4<f32>,
    @location(0) geo_normal_ws_0 : vec3<f32>,
    @location(1) uv_0 : vec2<f32>,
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
fn vs_rc2d_mesh( _S1 : vertexInput_0) -> Rc2dMeshVaryings_0
{
    var model_pos_0 : vec4<f32> = vec4<f32>(_S1.pos_0, 1.0f);
    var w_sum_0 : f32 = _S1.weights_0.x + _S1.weights_0.y + _S1.weights_0.z + _S1.weights_0.w;
    var _S2 : bool;
    if((instance_0.skin_flags_0.x) != u32(0))
    {
        _S2 = (w_sum_0 > 9.99999997475242708e-07f);
    }
    else
    {
        _S2 = false;
    }
    var model_pos_1 : vec4<f32>;
    var model_normal_0 : vec3<f32>;
    if(_S2)
    {
        var nw_0 : vec4<f32> = _S1.weights_0 / vec4<f32>(w_sum_0);
        var base_offset_0 : u32 = instance_0.skin_flags_0.y;
        var _S3 : mat4x4<f32> = mat4x4<f32>(skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(0)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(1)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(2)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.x, u32(127))].data_0[i32(3)][i32(3)]);
        var _S4 : mat4x4<f32> = mat4x4<f32>(nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x, nw_0.x);
        var _S5 : mat4x4<f32> = mat4x4<f32>(skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(0)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(1)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(2)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.y, u32(127))].data_0[i32(3)][i32(3)]);
        var _S6 : mat4x4<f32> = mat4x4<f32>(nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y, nw_0.y);
        var _S7 : mat4x4<f32> = mat4x4<f32>(skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(0)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(1)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(2)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.z, u32(127))].data_0[i32(3)][i32(3)]);
        var _S8 : mat4x4<f32> = mat4x4<f32>(nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z, nw_0.z);
        var _S9 : mat4x4<f32> = mat4x4<f32>(skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(0)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(1)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(2)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(0)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(1)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(2)][i32(3)], skinning_0.joints_0.data_1[min(base_offset_0 + _S1.joints_1.w, u32(127))].data_0[i32(3)][i32(3)]);
        var _S10 : mat4x4<f32> = mat4x4<f32>(nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w, nw_0.w);
        var skin_mat_0 : mat4x4<f32> = mat4x4<f32>(_S3[0] * _S4[0], _S3[1] * _S4[1], _S3[2] * _S4[2], _S3[3] * _S4[3]) + mat4x4<f32>(_S5[0] * _S6[0], _S5[1] * _S6[1], _S5[2] * _S6[2], _S5[3] * _S6[3]) + mat4x4<f32>(_S7[0] * _S8[0], _S7[1] * _S8[1], _S7[2] * _S8[2], _S7[3] * _S8[3]) + mat4x4<f32>(_S9[0] * _S10[0], _S9[1] * _S10[1], _S9[2] * _S10[2], _S9[3] * _S10[3]);
        var _S11 : vec3<f32> = mat4_transform_dir_0(skin_mat_0, _S1.normal_0);
        model_pos_1 = (((model_pos_0) * (skin_mat_0)));
        model_normal_0 = _S11;
    }
    else
    {
        model_pos_1 = model_pos_0;
        model_normal_0 = _S1.normal_0;
    }
    var normal_ws_raw_0 : vec3<f32> = instance_0.normal_mat_col0_0.xyz * vec3<f32>(model_normal_0.x) + instance_0.normal_mat_col1_0.xyz * vec3<f32>(model_normal_0.y) + instance_0.normal_mat_col2_0.xyz * vec3<f32>(model_normal_0.z);
    var out_v_0 : Rc2dMeshVaryings_0;
    out_v_0.clip_pos_0 = ((((((model_pos_1) * (mat4x4<f32>(instance_0.model_0.data_0[i32(0)][i32(0)], instance_0.model_0.data_0[i32(1)][i32(0)], instance_0.model_0.data_0[i32(2)][i32(0)], instance_0.model_0.data_0[i32(3)][i32(0)], instance_0.model_0.data_0[i32(0)][i32(1)], instance_0.model_0.data_0[i32(1)][i32(1)], instance_0.model_0.data_0[i32(2)][i32(1)], instance_0.model_0.data_0[i32(3)][i32(1)], instance_0.model_0.data_0[i32(0)][i32(2)], instance_0.model_0.data_0[i32(1)][i32(2)], instance_0.model_0.data_0[i32(2)][i32(2)], instance_0.model_0.data_0[i32(3)][i32(2)], instance_0.model_0.data_0[i32(0)][i32(3)], instance_0.model_0.data_0[i32(1)][i32(3)], instance_0.model_0.data_0[i32(2)][i32(3)], instance_0.model_0.data_0[i32(3)][i32(3)]))))) * (mat4x4<f32>(rc2d_frame_0.view_proj_0.data_0[i32(0)][i32(0)], rc2d_frame_0.view_proj_0.data_0[i32(1)][i32(0)], rc2d_frame_0.view_proj_0.data_0[i32(2)][i32(0)], rc2d_frame_0.view_proj_0.data_0[i32(3)][i32(0)], rc2d_frame_0.view_proj_0.data_0[i32(0)][i32(1)], rc2d_frame_0.view_proj_0.data_0[i32(1)][i32(1)], rc2d_frame_0.view_proj_0.data_0[i32(2)][i32(1)], rc2d_frame_0.view_proj_0.data_0[i32(3)][i32(1)], rc2d_frame_0.view_proj_0.data_0[i32(0)][i32(2)], rc2d_frame_0.view_proj_0.data_0[i32(1)][i32(2)], rc2d_frame_0.view_proj_0.data_0[i32(2)][i32(2)], rc2d_frame_0.view_proj_0.data_0[i32(3)][i32(2)], rc2d_frame_0.view_proj_0.data_0[i32(0)][i32(3)], rc2d_frame_0.view_proj_0.data_0[i32(1)][i32(3)], rc2d_frame_0.view_proj_0.data_0[i32(2)][i32(3)], rc2d_frame_0.view_proj_0.data_0[i32(3)][i32(3)]))));
    out_v_0.geo_normal_ws_0 = safe_normalize_or_0(normal_ws_raw_0, vec3<f32>(0.0f, 1.0f, 0.0f));
    out_v_0.uv_0 = _S1.uv0_0;
    return out_v_0;
}

fn sanitize_hdr_channel_0( v_2 : f32) -> f32
{
    var _S12 : bool;
    if((v_2 > 0.0f))
    {
        _S12 = (v_2 < 65504.0f);
    }
    else
    {
        _S12 = false;
    }
    var _S13 : f32;
    if(_S12)
    {
        _S13 = v_2;
    }
    else
    {
        if((v_2 >= 65504.0f))
        {
            _S13 = 65504.0f;
        }
        else
        {
            _S13 = 0.0f;
        }
    }
    return _S13;
}

fn sanitize_hdr_0( rgb_0 : vec3<f32>) -> vec3<f32>
{
    return vec3<f32>(sanitize_hdr_channel_0(rgb_0.x), sanitize_hdr_channel_0(rgb_0.y), sanitize_hdr_channel_0(rgb_0.z));
}

fn evaluate_rc2d_mesh_radiance_0( input_0 : Rc2dMeshVaryings_0,  front_facing_0 : bool,  albedo_tex_0 : vec4<f32>,  emissive_tex_0 : vec3<f32>) -> vec4<f32>
{
    var is_occluder_0 : bool = (instance_0.skin_flags_0.w) != u32(0);
    var is_blend_0 : bool = ((material_0.toon_params_0.w) > 1.5f);
    var alpha_0 : f32 = clamp(albedo_tex_0.w * material_0.albedo_color_0.w, 0.0f, 1.0f);
    var raw_emissive_0 : vec3<f32> = sanitize_hdr_0(material_0.emissive_color_pad_0.xyz * emissive_tex_0);
    var bounce_0 : vec3<f32>;
    if(is_blend_0)
    {
        bounce_0 = raw_emissive_0 * vec3<f32>(alpha_0);
    }
    else
    {
        bounce_0 = raw_emissive_0;
    }
    var emissive_0 : vec3<f32> = sanitize_hdr_0(bounce_0);
    var _S14 : f32 = max(emissive_0.x, max(emissive_0.y, emissive_0.z));
    var _S15 : bool;
    if(!is_occluder_0)
    {
        _S15 = (_S14 <= 9.9999997473787516e-05f);
    }
    else
    {
        _S15 = false;
    }
    if(_S15)
    {
        discard;
    }
    const _S16 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
    var bounce_strength_0 : f32 = rc2d_frame_0.dir_light_dir_bounce_0.w;
    if(is_occluder_0)
    {
        _S15 = !is_blend_0;
    }
    else
    {
        _S15 = false;
    }
    if(_S15)
    {
        _S15 = (bounce_strength_0 > 9.9999997473787516e-06f);
    }
    else
    {
        _S15 = false;
    }
    if(_S15)
    {
        _S15 = ((rc2d_frame_0.dir_light_color_enabled_0.w) > 0.5f);
    }
    else
    {
        _S15 = false;
    }
    if(_S15)
    {
        const _S17 : vec3<f32> = vec3<f32>(0.0f, 1.0f, 0.0f);
        var n_0 : vec3<f32> = safe_normalize_or_0(input_0.geo_normal_ws_0, _S17);
        if(!front_facing_0)
        {
            bounce_0 = - n_0;
        }
        else
        {
            bounce_0 = n_0;
        }
        bounce_0 = sanitize_hdr_0(max(albedo_tex_0.xyz * material_0.albedo_color_0.xyz, _S16) * rc2d_frame_0.dir_light_color_enabled_0.xyz * vec3<f32>((max(dot(bounce_0, safe_normalize_or_0(- rc2d_frame_0.dir_light_dir_bounce_0.xyz, _S17)), 0.0f) * bounce_strength_0 * 0.31830987334251404f)));
    }
    else
    {
        bounce_0 = _S16;
    }
    return vec4<f32>(sanitize_hdr_0(emissive_0 + bounce_0), 1.0f);
}

struct pixelOutput_0
{
    @location(0) output_0 : vec4<f32>,
};

struct pixelInput_0
{
    @location(0) geo_normal_ws_1 : vec3<f32>,
    @location(1) uv_1 : vec2<f32>,
};

@fragment
fn fs_rc2d_mesh( _S18 : pixelInput_0, @builtin(front_facing) front_facing_1 : bool, @builtin(position) clip_pos_1 : vec4<f32>) -> pixelOutput_0
{
    var _S19 : Rc2dMeshVaryings_0 = Rc2dMeshVaryings_0( clip_pos_1, _S18.geo_normal_ws_1, _S18.uv_1 );
    var _S20 : vec4<f32> = evaluate_rc2d_mesh_radiance_0(_S19, front_facing_1, (textureSample((material_albedo_tex_0), (material_sampler_0), (_S18.uv_1))), (textureSample((material_emissive_tex_0), (material_sampler_0), (_S18.uv_1))).xyz);
    var _S21 : pixelOutput_0 = pixelOutput_0( _S20 );
    return _S21;
}

struct pixelOutput_1
{
    @location(0) output_1 : vec4<f32>,
};

struct pixelInput_1
{
    @location(0) geo_normal_ws_2 : vec3<f32>,
    @location(1) uv_2 : vec2<f32>,
};

@fragment
fn fs_rc2d_mesh_mask( _S22 : pixelInput_1, @builtin(front_facing) front_facing_2 : bool, @builtin(position) clip_pos_2 : vec4<f32>) -> pixelOutput_1
{
    var _S23 : Rc2dMeshVaryings_0 = Rc2dMeshVaryings_0( clip_pos_2, _S22.geo_normal_ws_2, _S22.uv_2 );
    var albedo_tex_1 : vec4<f32> = (textureSample((material_albedo_tex_0), (material_sampler_0), (_S22.uv_2)));
    var emissive_tex_1 : vec3<f32> = (textureSample((material_emissive_tex_0), (material_sampler_0), (_S22.uv_2))).xyz;
    if(((albedo_tex_1.w * material_0.albedo_color_0.w) < (material_0.pbr_params_0.z)))
    {
        discard;
    }
    var _S24 : vec4<f32> = evaluate_rc2d_mesh_radiance_0(_S23, front_facing_2, albedo_tex_1, emissive_tex_1);
    var _S25 : pixelOutput_1 = pixelOutput_1( _S24 );
    return _S25;
}

