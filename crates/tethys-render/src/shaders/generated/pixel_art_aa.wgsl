struct PixelArtAaUniforms_std140_0
{
    @align(16) uv_rect_0 : vec4<f32>,
    @align(16) tex_dims_and_scale_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> aa_params_0 : PixelArtAaUniforms_std140_0;
@binding(1) @group(0) var src_tex_0 : texture_2d<f32>;

@binding(2) @group(0) var linear_sampler_0 : sampler;

struct PixelArtAaVaryings_0
{
    @builtin(position) clip_pos_0 : vec4<f32>,
    @location(0) uv_0 : vec2<f32>,
};

@vertex
fn vs_pixel_art_aa(@builtin(vertex_index) vertex_idx_0 : u32) -> PixelArtAaVaryings_0
{
    var u_0 : f32 = f32((((vertex_idx_0 << (u32(1)))) & (u32(2))));
    var v_0 : f32 = f32((vertex_idx_0 & (u32(2))));
    var out_v_0 : PixelArtAaVaryings_0;
    out_v_0.clip_pos_0 = vec4<f32>(u_0 * 2.0f - 1.0f, 1.0f - v_0 * 2.0f, 0.0f, 1.0f);
    out_v_0.uv_0 = vec2<f32>(u_0, v_0);
    return out_v_0;
}

fn pixel_art_aa_uv_0( uv_1 : vec2<f32>,  tex_dims_0 : vec2<f32>,  uv_rect_1 : vec4<f32>,  render_to_display_scale_0 : vec2<f32>) -> vec2<f32>
{
    var texel_0 : vec2<f32> = uv_1 * tex_dims_0;
    const _S1 : vec2<f32> = vec2<f32>(1.0f, 1.0f);
    var box_size_0 : vec2<f32> = clamp((fwidth((texel_0))) * render_to_display_scale_0, vec2<f32>(9.9999997473787516e-06f, 9.9999997473787516e-06f), _S1);
    var tx_0 : vec2<f32> = texel_0 - vec2<f32>(0.5f) * box_size_0;
    const _S2 : vec2<f32> = vec2<f32>(0.5f, 0.5f);
    var half_texel_0 : vec2<f32> = _S2 / tex_dims_0;
    var _S3 : vec2<f32> = uv_rect_1.xy;
    var _S4 : vec2<f32> = uv_rect_1.zw;
    var rect_min_0 : vec2<f32> = min(_S3, _S4) + half_texel_0;
    var rect_max_0 : vec2<f32> = max(_S3, _S4) - half_texel_0;
    return clamp((floor(tx_0) + _S2 + smoothstep(_S1 - box_size_0, _S1, fract(tx_0))) / tex_dims_0, min(rect_min_0, rect_max_0), max(rect_min_0, rect_max_0));
}

struct pixelOutput_0
{
    @location(0) output_0 : vec4<f32>,
};

struct pixelInput_0
{
    @location(0) uv_2 : vec2<f32>,
};

@fragment
fn fs_pixel_art_aa( _S5 : pixelInput_0, @builtin(position) clip_pos_1 : vec4<f32>) -> pixelOutput_0
{
    var _S6 : pixelOutput_0 = pixelOutput_0( (textureSampleLevel((src_tex_0), (linear_sampler_0), (pixel_art_aa_uv_0(_S5.uv_2, max(aa_params_0.tex_dims_and_scale_0.xy, vec2<f32>(1.0f, 1.0f)), aa_params_0.uv_rect_0, max(aa_params_0.tex_dims_and_scale_0.zw, vec2<f32>(9.9999997473787516e-05f, 9.9999997473787516e-05f)))), (0.0f))) );
    return _S6;
}

