// Argus deterministic diagnostic overlay shader (`tethys-render` Issue #12).
//
// Renders screen-space thick wireframes, Set-of-Mark bounding boxes, and dark semi-transparent
// badge pill backgrounds as portable `TriangleList` geometry (zero `PolygonMode::Line`).
//
// Transforms physical framebuffer pixel coordinates `(0, 0) .. (width, height)` into WebGPU NDC
// `(-1, +1) .. (+1, -1)`. Per-vertex `color.rgb` is authored in sRGB space:
// - When targeting hardware `*Srgb` formats (`flags.x == 0u`), decodes sRGB -> linear via
//   IEC 61966-2-1 so hardware sRGB encoding writes identical final bytes.
// - When targeting linear `Unorm` formats (`flags.x != 0u`), outputs sRGB directly.

struct OverlayViewportUniform {
    // [target_phys_width, target_phys_height, inv_width, inv_height]
    viewport: vec4<f32>,
    // [output_needs_srgb_encode (0u = *Srgb target, 1u = Unorm target), 0u, 0u, 0u]
    flags: vec4<u32>,
};

@group(0) @binding(0)
var<uniform> overlay_viewport: OverlayViewportUniform;

struct OverlayVertexInput {
    @location(0) pos_px: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct OverlayVertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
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

@vertex
fn vs_argus_overlay(in: OverlayVertexInput) -> OverlayVertexOutput {
    let ndc_x = (in.pos_px.x * overlay_viewport.viewport.z) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos_px.y * overlay_viewport.viewport.w) * 2.0;

    var out: OverlayVertexOutput;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_argus_overlay(in: OverlayVertexOutput) -> @location(0) vec4<f32> {
    var out_rgb = clamp(in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (overlay_viewport.flags.x == 0u) {
        out_rgb = srgb_to_linear(out_rgb);
    }
    return vec4<f32>(out_rgb, clamp(in.color.a, 0.0, 1.0));
}
