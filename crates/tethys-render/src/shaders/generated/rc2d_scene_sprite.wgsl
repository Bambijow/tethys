struct _MatrixStorage_float4x4_ColMajorstd140_0
{
    @align(16) data_0 : array<vec4<f32>, i32(4)>,
};

struct SpriteCardGpuInstance_std140_0
{
    @align(16) model_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) uv_rect_0 : vec4<f32>,
    @align(16) tint_0 : vec4<f32>,
    @align(16) emissive_alpha_cutoff_0 : vec4<f32>,
    @align(16) size_pivot_0 : vec4<f32>,
    @align(16) flags_0 : vec4<u32>,
};

@binding(0) @group(2) var<uniform> sprite_0 : SpriteCardGpuInstance_std140_0;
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
@binding(1) @group(2) var sprite_albedo_tex_0 : texture_2d<f32>;

@binding(4) @group(2) var sprite_sampler_0 : sampler;

@binding(3) @group(2) var sprite_emissive_tex_0 : texture_2d<f32>;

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

struct Rc2dSpriteVaryings_0
{
    @builtin(position) clip_pos_0 : vec4<f32>,
    @location(0) geo_normal_ws_0 : vec3<f32>,
    @location(1) uv_0 : vec2<f32>,
};

@vertex
fn vs_rc2d_sprite(@builtin(vertex_index) vertex_idx_1 : u32) -> Rc2dSpriteVaryings_0
{
    var corner_0 : vec2<f32> = quad_corner_from_vertex_0(vertex_idx_1);
    var col0_0 : vec3<f32> = (((vec4<f32>(1.0f, 0.0f, 0.0f, 0.0f)) * (mat4x4<f32>(sprite_0.model_0.data_0[i32(0)][i32(0)], sprite_0.model_0.data_0[i32(1)][i32(0)], sprite_0.model_0.data_0[i32(2)][i32(0)], sprite_0.model_0.data_0[i32(3)][i32(0)], sprite_0.model_0.data_0[i32(0)][i32(1)], sprite_0.model_0.data_0[i32(1)][i32(1)], sprite_0.model_0.data_0[i32(2)][i32(1)], sprite_0.model_0.data_0[i32(3)][i32(1)], sprite_0.model_0.data_0[i32(0)][i32(2)], sprite_0.model_0.data_0[i32(1)][i32(2)], sprite_0.model_0.data_0[i32(2)][i32(2)], sprite_0.model_0.data_0[i32(3)][i32(2)], sprite_0.model_0.data_0[i32(0)][i32(3)], sprite_0.model_0.data_0[i32(1)][i32(3)], sprite_0.model_0.data_0[i32(2)][i32(3)], sprite_0.model_0.data_0[i32(3)][i32(3)])))).xyz;
    var col1_0 : vec3<f32> = (((vec4<f32>(0.0f, 1.0f, 0.0f, 0.0f)) * (mat4x4<f32>(sprite_0.model_0.data_0[i32(0)][i32(0)], sprite_0.model_0.data_0[i32(1)][i32(0)], sprite_0.model_0.data_0[i32(2)][i32(0)], sprite_0.model_0.data_0[i32(3)][i32(0)], sprite_0.model_0.data_0[i32(0)][i32(1)], sprite_0.model_0.data_0[i32(1)][i32(1)], sprite_0.model_0.data_0[i32(2)][i32(1)], sprite_0.model_0.data_0[i32(3)][i32(1)], sprite_0.model_0.data_0[i32(0)][i32(2)], sprite_0.model_0.data_0[i32(1)][i32(2)], sprite_0.model_0.data_0[i32(2)][i32(2)], sprite_0.model_0.data_0[i32(3)][i32(2)], sprite_0.model_0.data_0[i32(0)][i32(3)], sprite_0.model_0.data_0[i32(1)][i32(3)], sprite_0.model_0.data_0[i32(2)][i32(3)], sprite_0.model_0.data_0[i32(3)][i32(3)])))).xyz;
    var origin_0 : vec3<f32> = (((vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f)) * (mat4x4<f32>(sprite_0.model_0.data_0[i32(0)][i32(0)], sprite_0.model_0.data_0[i32(1)][i32(0)], sprite_0.model_0.data_0[i32(2)][i32(0)], sprite_0.model_0.data_0[i32(3)][i32(0)], sprite_0.model_0.data_0[i32(0)][i32(1)], sprite_0.model_0.data_0[i32(1)][i32(1)], sprite_0.model_0.data_0[i32(2)][i32(1)], sprite_0.model_0.data_0[i32(3)][i32(1)], sprite_0.model_0.data_0[i32(0)][i32(2)], sprite_0.model_0.data_0[i32(1)][i32(2)], sprite_0.model_0.data_0[i32(2)][i32(2)], sprite_0.model_0.data_0[i32(3)][i32(2)], sprite_0.model_0.data_0[i32(0)][i32(3)], sprite_0.model_0.data_0[i32(1)][i32(3)], sprite_0.model_0.data_0[i32(2)][i32(3)], sprite_0.model_0.data_0[i32(3)][i32(3)])))).xyz;
    var _S1 : f32 = max(length(col0_0), 9.99999997475242708e-07f);
    var _S2 : f32 = max(length(col1_0), 9.99999997475242708e-07f);
    var billboard_mode_0 : u32 = sprite_0.flags_0.x;
    var right_ws_0 : vec3<f32>;
    var up_ws_0 : vec3<f32>;
    if(billboard_mode_0 == u32(1))
    {
        const _S3 : vec3<f32> = vec3<f32>(0.0f, 1.0f, 0.0f);
        right_ws_0 = safe_normalize_or_0(vec3<f32>(rc2d_frame_0.camera_right_0.x, 0.0f, rc2d_frame_0.camera_right_0.z), vec3<f32>(1.0f, 0.0f, 0.0f));
        up_ws_0 = _S3;
    }
    else
    {
        if(billboard_mode_0 == u32(2))
        {
            var _S4 : vec3<f32> = safe_normalize_or_0(rc2d_frame_0.camera_up_0.xyz, vec3<f32>(0.0f, 1.0f, 0.0f));
            right_ws_0 = safe_normalize_or_0(rc2d_frame_0.camera_right_0.xyz, vec3<f32>(1.0f, 0.0f, 0.0f));
            up_ws_0 = _S4;
        }
        else
        {
            var _S5 : vec3<f32> = safe_normalize_or_0(col1_0, vec3<f32>(0.0f, 1.0f, 0.0f));
            right_ws_0 = safe_normalize_or_0(col0_0, vec3<f32>(1.0f, 0.0f, 0.0f));
            up_ws_0 = _S5;
        }
    }
    var normal_ws_0 : vec3<f32> = safe_normalize_or_0(cross(right_ws_0, up_ws_0), vec3<f32>(0.0f, 0.0f, 1.0f));
    var _S6 : f32 = corner_0.x;
    var _S7 : f32 = corner_0.y;
    var world_pos_0 : vec3<f32> = origin_0 + right_ws_0 * vec3<f32>(((_S6 - sprite_0.size_pivot_0.z) * (sprite_0.size_pivot_0.x * _S1))) + up_ws_0 * vec3<f32>(((_S7 - sprite_0.size_pivot_0.w) * (sprite_0.size_pivot_0.y * _S2)));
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
    var uv_1 : vec2<f32> = vec2<f32>(mix(u_left_0, u_right_0, _S6), mix(v_bottom_0, v_top_0, _S7));
    var out_v_0 : Rc2dSpriteVaryings_0;
    out_v_0.clip_pos_0 = (((vec4<f32>(world_pos_0, 1.0f)) * (mat4x4<f32>(rc2d_frame_0.view_proj_0.data_0[i32(0)][i32(0)], rc2d_frame_0.view_proj_0.data_0[i32(1)][i32(0)], rc2d_frame_0.view_proj_0.data_0[i32(2)][i32(0)], rc2d_frame_0.view_proj_0.data_0[i32(3)][i32(0)], rc2d_frame_0.view_proj_0.data_0[i32(0)][i32(1)], rc2d_frame_0.view_proj_0.data_0[i32(1)][i32(1)], rc2d_frame_0.view_proj_0.data_0[i32(2)][i32(1)], rc2d_frame_0.view_proj_0.data_0[i32(3)][i32(1)], rc2d_frame_0.view_proj_0.data_0[i32(0)][i32(2)], rc2d_frame_0.view_proj_0.data_0[i32(1)][i32(2)], rc2d_frame_0.view_proj_0.data_0[i32(2)][i32(2)], rc2d_frame_0.view_proj_0.data_0[i32(3)][i32(2)], rc2d_frame_0.view_proj_0.data_0[i32(0)][i32(3)], rc2d_frame_0.view_proj_0.data_0[i32(1)][i32(3)], rc2d_frame_0.view_proj_0.data_0[i32(2)][i32(3)], rc2d_frame_0.view_proj_0.data_0[i32(3)][i32(3)]))));
    out_v_0.geo_normal_ws_0 = normal_ws_0;
    out_v_0.uv_0 = uv_1;
    return out_v_0;
}

fn pixel_art_aa_uv_0( uv_2 : vec2<f32>,  tex_dims_0 : vec2<f32>,  uv_rect_1 : vec4<f32>) -> vec2<f32>
{
    var texel_0 : vec2<f32> = uv_2 * tex_dims_0;
    const _S8 : vec2<f32> = vec2<f32>(1.0f, 1.0f);
    var box_size_0 : vec2<f32> = clamp((fwidth((texel_0))), vec2<f32>(9.9999997473787516e-06f, 9.9999997473787516e-06f), _S8);
    var tx_0 : vec2<f32> = texel_0 - vec2<f32>(0.5f) * box_size_0;
    const _S9 : vec2<f32> = vec2<f32>(0.5f, 0.5f);
    var half_texel_0 : vec2<f32> = _S9 / tex_dims_0;
    var _S10 : vec2<f32> = uv_rect_1.xy;
    var _S11 : vec2<f32> = uv_rect_1.zw;
    var rect_min_0 : vec2<f32> = min(_S10, _S11) + half_texel_0;
    var rect_max_0 : vec2<f32> = max(_S10, _S11) - half_texel_0;
    return clamp((floor(tx_0) + _S9 + smoothstep(_S8 - box_size_0, _S8, fract(tx_0))) / tex_dims_0, min(rect_min_0, rect_max_0), max(rect_min_0, rect_max_0));
}

fn sample_rc2d_sprite_textures_0( raw_uv_0 : vec2<f32>,  albedo_tex_0 : ptr<function, vec4<f32>>,  emissive_tex_0 : ptr<function, vec3<f32>>)
{
    var tex_w_0 : u32;
    var tex_h_0 : u32;
    {var dim = textureDimensions((sprite_albedo_tex_0));((tex_w_0)) = dim.x;((tex_h_0)) = dim.y;};
    var aa_uv_0 : vec2<f32> = pixel_art_aa_uv_0(raw_uv_0, vec2<f32>(f32(max(tex_w_0, u32(1))), f32(max(tex_h_0, u32(1)))), sprite_0.uv_rect_0);
    var use_pixel_art_aa_0 : bool;
    if((((sprite_0.flags_0.z) & (u32(8)))) != u32(0))
    {
        use_pixel_art_aa_0 = ((rc2d_frame_0.camera_up_0.w) <= 0.5f);
    }
    else
    {
        use_pixel_art_aa_0 = false;
    }
    if(use_pixel_art_aa_0)
    {
        (*albedo_tex_0) = (textureSampleLevel((sprite_albedo_tex_0), (sprite_sampler_0), (aa_uv_0), (0.0f)));
        (*emissive_tex_0) = (textureSampleLevel((sprite_emissive_tex_0), (sprite_sampler_0), (aa_uv_0), (0.0f))).xyz;
    }
    else
    {
        (*albedo_tex_0) = (textureSample((sprite_albedo_tex_0), (sprite_sampler_0), (raw_uv_0)));
        (*emissive_tex_0) = (textureSample((sprite_emissive_tex_0), (sprite_sampler_0), (raw_uv_0))).xyz;
    }
    return;
}

fn sanitize_hdr_channel_0( v_1 : f32) -> f32
{
    var _S12 : bool;
    if((v_1 > 0.0f))
    {
        _S12 = (v_1 < 65504.0f);
    }
    else
    {
        _S12 = false;
    }
    var _S13 : f32;
    if(_S12)
    {
        _S13 = v_1;
    }
    else
    {
        if((v_1 >= 65504.0f))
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

fn evaluate_rc2d_sprite_radiance_0( input_0 : Rc2dSpriteVaryings_0,  front_facing_0 : bool,  albedo_tex_1 : vec4<f32>,  emissive_tex_1 : vec3<f32>) -> vec4<f32>
{
    var is_occluder_0 : bool = (((sprite_0.flags_0.z) & (u32(16)))) != u32(0);
    var alpha_0 : f32 = clamp(albedo_tex_1.w * sprite_0.tint_0.w, 0.0f, 1.0f);
    var raw_emissive_0 : vec3<f32> = sanitize_hdr_0(emissive_tex_1 * sprite_0.emissive_alpha_cutoff_0.xyz);
    var emissive_0 : vec3<f32>;
    if((sprite_0.flags_0.w) == u32(2))
    {
        emissive_0 = raw_emissive_0 * vec3<f32>(alpha_0);
    }
    else
    {
        emissive_0 = raw_emissive_0;
    }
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
    var is_lit_0 : bool = (((sprite_0.flags_0.z) & (u32(1)))) != u32(0);
    var bounce_strength_0 : f32 = rc2d_frame_0.dir_light_dir_bounce_0.w;
    if(is_occluder_0)
    {
        _S15 = is_lit_0;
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
    var bounce_0 : vec3<f32>;
    if(_S15)
    {
        var n_0 : vec3<f32> = safe_normalize_or_0(input_0.geo_normal_ws_0, vec3<f32>(0.0f, 0.0f, 1.0f));
        if(!front_facing_0)
        {
            bounce_0 = - n_0;
        }
        else
        {
            bounce_0 = n_0;
        }
        bounce_0 = sanitize_hdr_0(max(albedo_tex_1.xyz * sprite_0.tint_0.xyz, _S16) * rc2d_frame_0.dir_light_color_enabled_0.xyz * vec3<f32>((max(dot(bounce_0, safe_normalize_or_0(- rc2d_frame_0.dir_light_dir_bounce_0.xyz, vec3<f32>(0.0f, 1.0f, 0.0f))), 0.0f) * bounce_strength_0 * 0.31830987334251404f)));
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
    @location(1) uv_3 : vec2<f32>,
};

@fragment
fn fs_rc2d_sprite( _S17 : pixelInput_0, @builtin(front_facing) front_facing_1 : bool, @builtin(position) clip_pos_1 : vec4<f32>) -> pixelOutput_0
{
    var _S18 : Rc2dSpriteVaryings_0 = Rc2dSpriteVaryings_0( clip_pos_1, _S17.geo_normal_ws_1, _S17.uv_3 );
    var albedo_tex_2 : vec4<f32>;
    var emissive_tex_2 : vec3<f32>;
    sample_rc2d_sprite_textures_0(_S17.uv_3, &(albedo_tex_2), &(emissive_tex_2));
    var _S19 : vec4<f32> = evaluate_rc2d_sprite_radiance_0(_S18, front_facing_1, albedo_tex_2, emissive_tex_2);
    var _S20 : pixelOutput_0 = pixelOutput_0( _S19 );
    return _S20;
}

struct pixelOutput_1
{
    @location(0) output_1 : vec4<f32>,
};

struct pixelInput_1
{
    @location(0) geo_normal_ws_2 : vec3<f32>,
    @location(1) uv_4 : vec2<f32>,
};

@fragment
fn fs_rc2d_sprite_mask( _S21 : pixelInput_1, @builtin(front_facing) front_facing_2 : bool, @builtin(position) clip_pos_2 : vec4<f32>) -> pixelOutput_1
{
    var _S22 : Rc2dSpriteVaryings_0 = Rc2dSpriteVaryings_0( clip_pos_2, _S21.geo_normal_ws_2, _S21.uv_4 );
    var albedo_tex_3 : vec4<f32>;
    var emissive_tex_3 : vec3<f32>;
    sample_rc2d_sprite_textures_0(_S21.uv_4, &(albedo_tex_3), &(emissive_tex_3));
    if(((albedo_tex_3.w * sprite_0.tint_0.w) < (sprite_0.emissive_alpha_cutoff_0.w)))
    {
        discard;
    }
    var _S23 : vec4<f32> = evaluate_rc2d_sprite_radiance_0(_S22, front_facing_2, albedo_tex_3, emissive_tex_3);
    var _S24 : pixelOutput_1 = pixelOutput_1( _S23 );
    return _S24;
}

