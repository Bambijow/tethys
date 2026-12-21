struct _MatrixStorage_float4x4_ColMajorstd140_0
{
    @align(16) data_0 : array<vec4<f32>, i32(4)>,
};

struct PrepassSpriteInstanceUniform_std140_0
{
    @align(16) curr_model_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) prev_model_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) uv_rect_0 : vec4<f32>,
    @align(16) tint_0 : vec4<f32>,
    @align(16) size_pivot_0 : vec4<f32>,
    @align(16) params_0 : vec4<f32>,
    @align(16) flags_0 : vec4<u32>,
};

@binding(0) @group(1) var<uniform> sprite_0 : PrepassSpriteInstanceUniform_std140_0;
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
@binding(1) @group(1) var sprite_albedo_tex_0 : texture_2d<f32>;

@binding(3) @group(1) var sprite_sampler_0 : sampler;

@binding(2) @group(1) var sprite_normal_tex_0 : texture_2d<f32>;

fn quad_corner_from_vertex_0( vertex_idx_0 : u32) -> vec2<f32>
{
    switch(vertex_idx_0)
    {
    case u32(0):
        {
            return vec2<f32>(0.0f, 0.0f);
        }
    case u32(1):
        {
            return vec2<f32>(1.0f, 0.0f);
        }
    case u32(2):
        {
            return vec2<f32>(1.0f, 1.0f);
        }
    case u32(3):
        {
            return vec2<f32>(0.0f, 0.0f);
        }
    case u32(4):
        {
            return vec2<f32>(1.0f, 1.0f);
        }
    default :
        {
            return vec2<f32>(0.0f, 1.0f);
        }
    }
}

fn safe_normalize_or_0( v_0 : vec3<f32>,  fallback_0 : vec3<f32>) -> vec3<f32>
{
    var len_sq_0 : f32 = dot(v_0, v_0);
    if((len_sq_0 > 9.999999960041972e-13f))
    {
        return v_0 * vec3<f32>(inverseSqrt(len_sq_0));
    }
    return fallback_0;
}

fn compute_sprite_basis_0( model_0 : mat4x4<f32>,  cam_right_0 : vec3<f32>,  cam_up_0 : vec3<f32>,  billboard_mode_0 : u32,  size_xy_0 : vec2<f32>,  pivot_xy_0 : vec2<f32>,  corner_0 : vec2<f32>,  world_pos_0 : ptr<function, vec3<f32>>,  right_ws_0 : ptr<function, vec3<f32>>,  up_ws_0 : ptr<function, vec3<f32>>,  normal_ws_0 : ptr<function, vec3<f32>>)
{
    var col0_0 : vec3<f32> = (((vec4<f32>(1.0f, 0.0f, 0.0f, 0.0f)) * (model_0))).xyz;
    var col1_0 : vec3<f32> = (((vec4<f32>(0.0f, 1.0f, 0.0f, 0.0f)) * (model_0))).xyz;
    var origin_0 : vec3<f32> = (((vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)) * (model_0))).xyz;
    var _S1 : f32 = max(length(col0_0), 9.99999997475242708e-07f);
    var _S2 : f32 = max(length(col1_0), 9.99999997475242708e-07f);
    if(billboard_mode_0 == u32(1))
    {
        (*right_ws_0) = safe_normalize_or_0(vec3<f32>(cam_right_0.x, 0.0f, cam_right_0.z), vec3<f32>(1.0f, 0.0f, 0.0f));
        const _S3 : vec3<f32> = vec3<f32>(0.0f, 1.0f, 0.0f);
        (*up_ws_0) = _S3;
        (*normal_ws_0) = safe_normalize_or_0(cross((*right_ws_0), _S3), vec3<f32>(0.0f, 0.0f, 1.0f));
    }
    else
    {
        if(billboard_mode_0 == u32(2))
        {
            (*right_ws_0) = safe_normalize_or_0(cam_right_0, vec3<f32>(1.0f, 0.0f, 0.0f));
            var _S4 : vec3<f32> = safe_normalize_or_0(cam_up_0, vec3<f32>(0.0f, 1.0f, 0.0f));
            (*up_ws_0) = _S4;
            (*normal_ws_0) = safe_normalize_or_0(cross((*right_ws_0), _S4), vec3<f32>(0.0f, 0.0f, 1.0f));
        }
        else
        {
            (*right_ws_0) = safe_normalize_or_0(col0_0, vec3<f32>(1.0f, 0.0f, 0.0f));
            var _S5 : vec3<f32> = safe_normalize_or_0(col1_0, vec3<f32>(0.0f, 1.0f, 0.0f));
            (*up_ws_0) = _S5;
            (*normal_ws_0) = safe_normalize_or_0(cross((*right_ws_0), _S5), vec3<f32>(0.0f, 0.0f, 1.0f));
        }
    }
    (*world_pos_0) = origin_0 + (*right_ws_0) * vec3<f32>(((corner_0.x - pivot_xy_0.x) * (size_xy_0.x * _S1))) + (*up_ws_0) * vec3<f32>(((corner_0.y - pivot_xy_0.y) * (size_xy_0.y * _S2)));
    return;
}

struct PrepassSpriteVaryings_0
{
    @builtin(position) clip_pos_0 : vec4<f32>,
    @location(0) curr_unjittered_clip_0 : vec4<f32>,
    @location(1) prev_unjittered_clip_0 : vec4<f32>,
    @location(2) curr_prev_view_z_0 : vec2<f32>,
    @location(3) right_ws_1 : vec3<f32>,
    @location(4) up_ws_1 : vec3<f32>,
    @location(5) geo_normal_ws_0 : vec3<f32>,
    @location(6) uv_0 : vec2<f32>,
    @location(7) flip_sign_0 : vec2<f32>,
    @location(8) reactive_0 : f32,
};

@vertex
fn vs_prepass_sprite(@builtin(vertex_index) vertex_idx_1 : u32) -> PrepassSpriteVaryings_0
{
    var corner_1 : vec2<f32> = quad_corner_from_vertex_0(vertex_idx_1);
    var curr_world_pos_0 : vec3<f32>;
    var curr_right_0 : vec3<f32>;
    var curr_up_0 : vec3<f32>;
    var curr_normal_0 : vec3<f32>;
    compute_sprite_basis_0(mat4x4<f32>(sprite_0.curr_model_0.data_0[i32(0)][i32(0)], sprite_0.curr_model_0.data_0[i32(1)][i32(0)], sprite_0.curr_model_0.data_0[i32(2)][i32(0)], sprite_0.curr_model_0.data_0[i32(3)][i32(0)], sprite_0.curr_model_0.data_0[i32(0)][i32(1)], sprite_0.curr_model_0.data_0[i32(1)][i32(1)], sprite_0.curr_model_0.data_0[i32(2)][i32(1)], sprite_0.curr_model_0.data_0[i32(3)][i32(1)], sprite_0.curr_model_0.data_0[i32(0)][i32(2)], sprite_0.curr_model_0.data_0[i32(1)][i32(2)], sprite_0.curr_model_0.data_0[i32(2)][i32(2)], sprite_0.curr_model_0.data_0[i32(3)][i32(2)], sprite_0.curr_model_0.data_0[i32(0)][i32(3)], sprite_0.curr_model_0.data_0[i32(1)][i32(3)], sprite_0.curr_model_0.data_0[i32(2)][i32(3)], sprite_0.curr_model_0.data_0[i32(3)][i32(3)]), prepass_frame_0.camera_right_0.xyz, prepass_frame_0.camera_up_0.xyz, sprite_0.flags_0.x, sprite_0.size_pivot_0.xy, sprite_0.size_pivot_0.zw, corner_1, &(curr_world_pos_0), &(curr_right_0), &(curr_up_0), &(curr_normal_0));
    var prev_world_pos_0 : vec3<f32>;
    var prev_right_0 : vec3<f32>;
    var prev_up_0 : vec3<f32>;
    var prev_normal_0 : vec3<f32>;
    compute_sprite_basis_0(mat4x4<f32>(sprite_0.prev_model_0.data_0[i32(0)][i32(0)], sprite_0.prev_model_0.data_0[i32(1)][i32(0)], sprite_0.prev_model_0.data_0[i32(2)][i32(0)], sprite_0.prev_model_0.data_0[i32(3)][i32(0)], sprite_0.prev_model_0.data_0[i32(0)][i32(1)], sprite_0.prev_model_0.data_0[i32(1)][i32(1)], sprite_0.prev_model_0.data_0[i32(2)][i32(1)], sprite_0.prev_model_0.data_0[i32(3)][i32(1)], sprite_0.prev_model_0.data_0[i32(0)][i32(2)], sprite_0.prev_model_0.data_0[i32(1)][i32(2)], sprite_0.prev_model_0.data_0[i32(2)][i32(2)], sprite_0.prev_model_0.data_0[i32(3)][i32(2)], sprite_0.prev_model_0.data_0[i32(0)][i32(3)], sprite_0.prev_model_0.data_0[i32(1)][i32(3)], sprite_0.prev_model_0.data_0[i32(2)][i32(3)], sprite_0.prev_model_0.data_0[i32(3)][i32(3)]), prepass_frame_0.prev_camera_right_0.xyz, prepass_frame_0.prev_camera_up_0.xyz, sprite_0.flags_0.x, sprite_0.size_pivot_0.xy, sprite_0.size_pivot_0.zw, corner_1, &(prev_world_pos_0), &(prev_right_0), &(prev_up_0), &(prev_normal_0));
    var flip_x_0 : bool = (((sprite_0.flags_0.y) & (u32(1)))) != u32(0);
    var flip_y_0 : bool = (((sprite_0.flags_0.y) & (u32(2)))) != u32(0);
    var u_left_0 : f32;
    if(flip_x_0)
    {
        u_left_0 = sprite_0.uv_rect_0.z;
    }
    else
    {
        u_left_0 = sprite_0.uv_rect_0.x;
    }
    var u_right_0 : f32;
    if(flip_x_0)
    {
        u_right_0 = sprite_0.uv_rect_0.x;
    }
    else
    {
        u_right_0 = sprite_0.uv_rect_0.z;
    }
    var v_bottom_0 : f32;
    if(flip_y_0)
    {
        v_bottom_0 = sprite_0.uv_rect_0.y;
    }
    else
    {
        v_bottom_0 = sprite_0.uv_rect_0.w;
    }
    var v_top_0 : f32;
    if(flip_y_0)
    {
        v_top_0 = sprite_0.uv_rect_0.w;
    }
    else
    {
        v_top_0 = sprite_0.uv_rect_0.y;
    }
    var uv_1 : vec2<f32> = vec2<f32>(mix(u_left_0, u_right_0, corner_1.x), mix(v_bottom_0, v_top_0, corner_1.y));
    if(flip_x_0)
    {
        u_left_0 = -1.0f;
    }
    else
    {
        u_left_0 = 1.0f;
    }
    if(flip_y_0)
    {
        u_right_0 = -1.0f;
    }
    else
    {
        u_right_0 = 1.0f;
    }
    var flip_sign_1 : vec2<f32> = vec2<f32>(u_left_0, u_right_0);
    var curr_w4_0 : vec4<f32> = vec4<f32>(curr_world_pos_0, 1.0f);
    var prev_w4_0 : vec4<f32> = vec4<f32>(prev_world_pos_0, 1.0f);
    var curr_view_z_0 : f32 = - (((curr_w4_0) * (mat4x4<f32>(prepass_frame_0.curr_view_0.data_0[i32(0)][i32(0)], prepass_frame_0.curr_view_0.data_0[i32(1)][i32(0)], prepass_frame_0.curr_view_0.data_0[i32(2)][i32(0)], prepass_frame_0.curr_view_0.data_0[i32(3)][i32(0)], prepass_frame_0.curr_view_0.data_0[i32(0)][i32(1)], prepass_frame_0.curr_view_0.data_0[i32(1)][i32(1)], prepass_frame_0.curr_view_0.data_0[i32(2)][i32(1)], prepass_frame_0.curr_view_0.data_0[i32(3)][i32(1)], prepass_frame_0.curr_view_0.data_0[i32(0)][i32(2)], prepass_frame_0.curr_view_0.data_0[i32(1)][i32(2)], prepass_frame_0.curr_view_0.data_0[i32(2)][i32(2)], prepass_frame_0.curr_view_0.data_0[i32(3)][i32(2)], prepass_frame_0.curr_view_0.data_0[i32(0)][i32(3)], prepass_frame_0.curr_view_0.data_0[i32(1)][i32(3)], prepass_frame_0.curr_view_0.data_0[i32(2)][i32(3)], prepass_frame_0.curr_view_0.data_0[i32(3)][i32(3)])))).z;
    var prev_view_z_0 : f32 = - (((prev_w4_0) * (mat4x4<f32>(prepass_frame_0.prev_view_0.data_0[i32(0)][i32(0)], prepass_frame_0.prev_view_0.data_0[i32(1)][i32(0)], prepass_frame_0.prev_view_0.data_0[i32(2)][i32(0)], prepass_frame_0.prev_view_0.data_0[i32(3)][i32(0)], prepass_frame_0.prev_view_0.data_0[i32(0)][i32(1)], prepass_frame_0.prev_view_0.data_0[i32(1)][i32(1)], prepass_frame_0.prev_view_0.data_0[i32(2)][i32(1)], prepass_frame_0.prev_view_0.data_0[i32(3)][i32(1)], prepass_frame_0.prev_view_0.data_0[i32(0)][i32(2)], prepass_frame_0.prev_view_0.data_0[i32(1)][i32(2)], prepass_frame_0.prev_view_0.data_0[i32(2)][i32(2)], prepass_frame_0.prev_view_0.data_0[i32(3)][i32(2)], prepass_frame_0.prev_view_0.data_0[i32(0)][i32(3)], prepass_frame_0.prev_view_0.data_0[i32(1)][i32(3)], prepass_frame_0.prev_view_0.data_0[i32(2)][i32(3)], prepass_frame_0.prev_view_0.data_0[i32(3)][i32(3)])))).z;
    var out_v_0 : PrepassSpriteVaryings_0;
    out_v_0.clip_pos_0 = (((curr_w4_0) * (mat4x4<f32>(prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(0)][i32(0)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(1)][i32(0)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(2)][i32(0)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(3)][i32(0)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(0)][i32(1)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(1)][i32(1)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(2)][i32(1)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(3)][i32(1)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(0)][i32(2)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(1)][i32(2)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(2)][i32(2)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(3)][i32(2)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(0)][i32(3)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(1)][i32(3)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(2)][i32(3)], prepass_frame_0.curr_view_proj_jittered_0.data_0[i32(3)][i32(3)]))));
    out_v_0.curr_unjittered_clip_0 = (((curr_w4_0) * (mat4x4<f32>(prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(0)][i32(0)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(1)][i32(0)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(2)][i32(0)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(3)][i32(0)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(0)][i32(1)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(1)][i32(1)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(2)][i32(1)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(3)][i32(1)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(0)][i32(2)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(1)][i32(2)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(2)][i32(2)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(3)][i32(2)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(0)][i32(3)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(1)][i32(3)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(2)][i32(3)], prepass_frame_0.curr_view_proj_unjittered_0.data_0[i32(3)][i32(3)]))));
    out_v_0.prev_unjittered_clip_0 = (((prev_w4_0) * (mat4x4<f32>(prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(0)][i32(0)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(1)][i32(0)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(2)][i32(0)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(3)][i32(0)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(0)][i32(1)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(1)][i32(1)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(2)][i32(1)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(3)][i32(1)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(0)][i32(2)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(1)][i32(2)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(2)][i32(2)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(3)][i32(2)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(0)][i32(3)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(1)][i32(3)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(2)][i32(3)], prepass_frame_0.prev_view_proj_unjittered_0.data_0[i32(3)][i32(3)]))));
    out_v_0.curr_prev_view_z_0 = vec2<f32>(curr_view_z_0, prev_view_z_0);
    out_v_0.right_ws_1 = curr_right_0;
    out_v_0.up_ws_1 = curr_up_0;
    out_v_0.geo_normal_ws_0 = curr_normal_0;
    out_v_0.uv_0 = uv_1;
    out_v_0.flip_sign_0 = flip_sign_1;
    out_v_0.reactive_0 = sprite_0.params_0.y;
    return out_v_0;
}

fn pixel_art_aa_uv_0( uv_2 : vec2<f32>,  tex_dims_0 : vec2<f32>,  uv_rect_1 : vec4<f32>,  render_to_display_scale_0 : vec2<f32>) -> vec2<f32>
{
    var texel_0 : vec2<f32> = uv_2 * tex_dims_0;
    const _S6 : vec2<f32> = vec2<f32>(1.0f, 1.0f);
    var box_size_0 : vec2<f32> = clamp((fwidth((texel_0))) * render_to_display_scale_0, vec2<f32>(9.9999997473787516e-06f, 9.9999997473787516e-06f), _S6);
    var tx_0 : vec2<f32> = texel_0 - vec2<f32>(0.5f) * box_size_0;
    const _S7 : vec2<f32> = vec2<f32>(0.5f, 0.5f);
    var half_texel_0 : vec2<f32> = _S7 / tex_dims_0;
    var _S8 : vec2<f32> = uv_rect_1.xy;
    var _S9 : vec2<f32> = uv_rect_1.zw;
    var rect_min_0 : vec2<f32> = min(_S8, _S9) + half_texel_0;
    var rect_max_0 : vec2<f32> = max(_S8, _S9) - half_texel_0;
    return clamp((floor(tx_0) + _S7 + smoothstep(_S6 - box_size_0, _S6, fract(tx_0))) / tex_dims_0, min(rect_min_0, rect_max_0), max(rect_min_0, rect_max_0));
}

fn sample_sprite_prepass_textures_0( raw_uv_0 : vec2<f32>,  albedo_tex_0 : ptr<function, vec4<f32>>,  normal_sample_0 : ptr<function, vec3<f32>>)
{
    var tex_w_0 : u32;
    var tex_h_0 : u32;
    {var dim = textureDimensions((sprite_albedo_tex_0));((tex_w_0)) = dim.x;((tex_h_0)) = dim.y;};
    var tex_dims_1 : vec2<f32> = vec2<f32>(f32(max(tex_w_0, u32(1))), f32(max(tex_h_0, u32(1))));
    var _S10 : f32;
    if(((prepass_frame_0.upscale_params_0.y) > 9.9999997473787516e-05f))
    {
        _S10 = prepass_frame_0.upscale_params_0.y;
    }
    else
    {
        _S10 = 1.0f;
    }
    var _S11 : f32;
    if(((prepass_frame_0.upscale_params_0.z) > 9.9999997473787516e-05f))
    {
        _S11 = prepass_frame_0.upscale_params_0.z;
    }
    else
    {
        _S11 = 1.0f;
    }
    var aa_uv_0 : vec2<f32> = pixel_art_aa_uv_0(raw_uv_0, tex_dims_1, sprite_0.uv_rect_0, vec2<f32>(_S10, _S11));
    var use_pixel_art_aa_0 : bool;
    if((((sprite_0.flags_0.z) & (u32(8)))) != u32(0))
    {
        use_pixel_art_aa_0 = ((prepass_frame_0.camera_up_0.w) <= 0.5f);
    }
    else
    {
        use_pixel_art_aa_0 = false;
    }
    var mip_bias_0 : f32 = clamp(prepass_frame_0.upscale_params_0.x, -2.0f, 0.0f);
    if(use_pixel_art_aa_0)
    {
        (*albedo_tex_0) = (textureSampleLevel((sprite_albedo_tex_0), (sprite_sampler_0), (aa_uv_0), (0.0f)));
        (*normal_sample_0) = (textureSampleLevel((sprite_normal_tex_0), (sprite_sampler_0), (aa_uv_0), (0.0f))).xyz;
    }
    else
    {
        (*albedo_tex_0) = (textureSampleBias((sprite_albedo_tex_0), (sprite_sampler_0), (raw_uv_0), (mip_bias_0)));
        (*normal_sample_0) = (textureSampleBias((sprite_normal_tex_0), (sprite_sampler_0), (raw_uv_0), (mip_bias_0))).xyz;
    }
    return;
}

fn decode_tangent_normal_0( raw_0 : vec3<f32>) -> vec3<f32>
{
    var _S12 : f32 = raw_0.x;
    var is_flat_u8_0 : bool;
    if(((abs(_S12 - 0.50196081399917603f)) < 9.9999997473787516e-05f))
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
    if(((abs(_S12 - 0.5f)) < 9.9999997473787516e-06f))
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
    var _S13 : f32 = clip_0.w;
    var inv_w_0 : f32;
    if(((abs(_S13)) > 1.00000001168609742e-07f))
    {
        inv_w_0 = 1.0f / _S13;
    }
    else
    {
        inv_w_0 = 0.0f;
    }
    var ndc_0 : vec2<f32> = clip_0.xy * vec2<f32>(inv_w_0);
    return vec2<f32>(ndc_0.x * 0.5f + 0.5f, 0.5f - ndc_0.y * 0.5f);
}

fn oct_sign_not_zero_0( v_1 : vec2<f32>) -> vec2<f32>
{
    var _S14 : f32;
    if(((v_1.x) >= 0.0f))
    {
        _S14 = 1.0f;
    }
    else
    {
        _S14 = -1.0f;
    }
    var _S15 : f32;
    if(((v_1.y) >= 0.0f))
    {
        _S15 = 1.0f;
    }
    else
    {
        _S15 = -1.0f;
    }
    return vec2<f32>(_S14, _S15);
}

fn encode_octahedral_normal_0( n_0 : vec3<f32>) -> vec2<f32>
{
    var _S16 : f32 = n_0.z;
    var denom_0 : f32 = abs(n_0.x) + abs(n_0.y) + abs(_S16);
    var p_0 : vec2<f32>;
    if((denom_0 > 9.99999993922529029e-09f))
    {
        p_0 = n_0.xy / vec2<f32>(denom_0);
    }
    else
    {
        p_0 = vec2<f32>(0.0f, 0.0f);
    }
    if((_S16 < 0.0f))
    {
        p_0 = (vec2<f32>(1.0f, 1.0f) - abs(p_0.yx)) * oct_sign_not_zero_0(p_0);
    }
    else
    {
    }
    return clamp(p_0, vec2<f32>(-1.0f, -1.0f), vec2<f32>(1.0f, 1.0f));
}

struct PrepassTargets_0
{
    @location(0) oct_normal_0 : vec2<f32>,
    @location(1) motion_vector_0 : vec4<f32>,
    @location(2) reactive_mask_0 : f32,
};

fn write_prepass_sprite_targets_0( input_0 : PrepassSpriteVaryings_0,  front_facing_0 : bool,  normal_sample_1 : vec3<f32>) -> PrepassTargets_0
{
    var base_geo_n_0 : vec3<f32> = safe_normalize_or_0(input_0.geo_normal_ws_0, vec3<f32>(0.0f, 0.0f, 1.0f));
    var face_geo_n_0 : vec3<f32>;
    if(front_facing_0)
    {
        face_geo_n_0 = base_geo_n_0;
    }
    else
    {
        face_geo_n_0 = - base_geo_n_0;
    }
    var right_ws_2 : vec3<f32> = safe_normalize_or_0(input_0.right_ws_1, vec3<f32>(1.0f, 0.0f, 0.0f));
    var up_ws_2 : vec3<f32> = safe_normalize_or_0(input_0.up_ws_1, vec3<f32>(0.0f, 1.0f, 0.0f));
    var _S17 : vec3<f32> = decode_tangent_normal_0(normal_sample_1);
    var n_ts_0 : vec3<f32> = _S17;
    n_ts_0[i32(0)] = _S17.x * input_0.flip_sign_0.x;
    n_ts_0[i32(1)] = n_ts_0.y * input_0.flip_sign_0.y;
    var shading_n_0 : vec3<f32> = safe_normalize_or_0(right_ws_2 * vec3<f32>(n_ts_0.x) + up_ws_2 * vec3<f32>(n_ts_0.y) + face_geo_n_0 * vec3<f32>(n_ts_0.z), face_geo_n_0);
    const _S18 : vec2<f32> = vec2<f32>(0.0f, 0.0f);
    var mv_xy_0 : vec2<f32>;
    var mv_z_0 : f32;
    if(((prepass_frame_0.upscale_params_0.w) <= 0.5f))
    {
        var _S19 : f32 = input_0.curr_prev_view_z_0.y - input_0.curr_prev_view_z_0.x;
        mv_xy_0 = clip_to_uv_0(input_0.prev_unjittered_clip_0) - clip_to_uv_0(input_0.curr_unjittered_clip_0);
        mv_z_0 = _S19;
    }
    else
    {
        mv_xy_0 = _S18;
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
    @location(3) right_ws_3 : vec3<f32>,
    @location(4) up_ws_3 : vec3<f32>,
    @location(5) geo_normal_ws_1 : vec3<f32>,
    @location(6) uv_3 : vec2<f32>,
    @location(7) flip_sign_2 : vec2<f32>,
    @location(8) reactive_1 : f32,
};

@fragment
fn fs_prepass_sprite_opaque( _S20 : pixelInput_0, @builtin(front_facing) front_facing_1 : bool, @builtin(position) clip_pos_1 : vec4<f32>) -> PrepassTargets_0
{
    var _S21 : PrepassSpriteVaryings_0 = PrepassSpriteVaryings_0( clip_pos_1, _S20.curr_unjittered_clip_1, _S20.prev_unjittered_clip_1, _S20.curr_prev_view_z_1, _S20.right_ws_3, _S20.up_ws_3, _S20.geo_normal_ws_1, _S20.uv_3, _S20.flip_sign_2, _S20.reactive_1 );
    var albedo_tex_1 : vec4<f32>;
    var normal_sample_2 : vec3<f32>;
    sample_sprite_prepass_textures_0(_S20.uv_3, &(albedo_tex_1), &(normal_sample_2));
    return write_prepass_sprite_targets_0(_S21, front_facing_1, normal_sample_2);
}

struct pixelInput_1
{
    @location(0) curr_unjittered_clip_2 : vec4<f32>,
    @location(1) prev_unjittered_clip_2 : vec4<f32>,
    @location(2) curr_prev_view_z_2 : vec2<f32>,
    @location(3) right_ws_4 : vec3<f32>,
    @location(4) up_ws_4 : vec3<f32>,
    @location(5) geo_normal_ws_2 : vec3<f32>,
    @location(6) uv_4 : vec2<f32>,
    @location(7) flip_sign_3 : vec2<f32>,
    @location(8) reactive_2 : f32,
};

@fragment
fn fs_prepass_sprite_mask( _S22 : pixelInput_1, @builtin(front_facing) front_facing_2 : bool, @builtin(position) clip_pos_2 : vec4<f32>) -> PrepassTargets_0
{
    var _S23 : PrepassSpriteVaryings_0 = PrepassSpriteVaryings_0( clip_pos_2, _S22.curr_unjittered_clip_2, _S22.prev_unjittered_clip_2, _S22.curr_prev_view_z_2, _S22.right_ws_4, _S22.up_ws_4, _S22.geo_normal_ws_2, _S22.uv_4, _S22.flip_sign_3, _S22.reactive_2 );
    var albedo_tex_2 : vec4<f32>;
    var normal_sample_3 : vec3<f32>;
    sample_sprite_prepass_textures_0(_S22.uv_4, &(albedo_tex_2), &(normal_sample_3));
    if(((albedo_tex_2.w * sprite_0.tint_0.w) < (sprite_0.params_0.x)))
    {
        discard;
    }
    return write_prepass_sprite_targets_0(_S23, front_facing_2, normal_sample_3);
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
    @location(3) right_ws_5 : vec3<f32>,
    @location(4) up_ws_5 : vec3<f32>,
    @location(5) geo_normal_ws_3 : vec3<f32>,
    @location(6) uv_5 : vec2<f32>,
    @location(7) flip_sign_4 : vec2<f32>,
    @location(8) reactive_3 : f32,
};

@fragment
fn fs_prepass_sprite_reactive_vfx( _S24 : pixelInput_2, @builtin(position) clip_pos_3 : vec4<f32>) -> pixelOutput_0
{
    var albedo_tex_3 : vec4<f32>;
    var normal_sample_4 : vec3<f32>;
    sample_sprite_prepass_textures_0(_S24.uv_5, &(albedo_tex_3), &(normal_sample_4));
    var _S25 : f32;
    if(((albedo_tex_3.w * sprite_0.tint_0.w) > 0.0099999997764825821f))
    {
        _S25 = 1.0f;
    }
    else
    {
        _S25 = 0.0f;
    }
    var _S26 : pixelOutput_0 = pixelOutput_0( _S25 );
    return _S26;
}

