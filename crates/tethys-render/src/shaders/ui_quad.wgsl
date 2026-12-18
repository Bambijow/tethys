// Final UI pass quad / 9-slice / border shader (`tethys-render` T-11).
//
// Transforms physical framebuffer pixel coordinates `(0, 0) .. (width, height)` into
// WebGPU NDC `(-1, +1) .. (+1, -1)`. Per-vertex `color.rgb` is authored in sRGB space
// (matching `glyphon` `text_color`), decoded to linear via IEC 61966-2-1, multiplied with
// hardware-decoded linear `ui_texture` texels, and re-encoded to sRGB only when the render
// target is non-sRGB (`ui_viewport.flags.x != 0u`).

struct UiViewportUniform {
    // [target_phys_width, target_phys_height, inv_width, inv_height]
    viewport: vec4<f32>,
    // [output_needs_srgb_encode (0u | 1u), 0u, 0u, 0u]
    flags: vec4<u32>,
};

@group(0) @binding(0)
var<uniform> ui_viewport: UiViewportUniform;

@group(1) @binding(0)
var ui_texture: texture_2d<f32>;

@group(1) @binding(1)
var ui_sampler: sampler;

struct UiQuadVertexInput {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct UiQuadVertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

fn srgb_to_linear_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_channel(rgb.x),
        srgb_to_linear_channel(rgb.y),
        srgb_to_linear_channel(rgb.z),
    );
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(rgb.x),
        linear_to_srgb_channel(rgb.y),
        linear_to_srgb_channel(rgb.z),
    );
}

@vertex
fn vs_ui_quad(in: UiQuadVertexInput) -> UiQuadVertexOutput {
    let ndc_x = (in.pos.x * ui_viewport.viewport.z) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y * ui_viewport.viewport.w) * 2.0;

    var out: UiQuadVertexOutput;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_ui_quad(in: UiQuadVertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(ui_texture, ui_sampler, in.uv);
    let in_linear_rgb = srgb_to_linear(in.color.rgb);
    let linear_rgb = texel.rgb * in_linear_rgb;
    var out_rgb = linear_rgb;
    if (ui_viewport.flags.x != 0u) {
        out_rgb = linear_to_srgb(linear_rgb);
    }
    let out_alpha = texel.a * in.color.a;
    return vec4<f32>(out_rgb, out_alpha);
}
