// Final UI pass quad / 9-slice / border shader (`tethys-render` T-11).
//
// Transforms physical framebuffer pixel coordinates `(0, 0) .. (width, height)` into
// WebGPU NDC `(-1, +1) .. (+1, -1)` and multiplies the sampled UI texture by the
// per-vertex RGBA color tint.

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
    return texel * in.color;
}
