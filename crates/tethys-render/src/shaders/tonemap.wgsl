// Format-Aware HDR-to-Display Tonemapping & `Pure2D` Exact-Palette Resolve (`tonemap.wgsl`).
//
// Prepended at shader-module creation time with:
//   - `SHARED_ABI_WGSL` (`TonemapUniform`, `tethys_linear_to_srgb`)
//   - `GROUP0_TONEMAP_WGSL` (`@group(0)` tonemap uniform, `hdr_color_tex`, `hdr_color_sampler`)

struct TonemapVaryings {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp(
        (x * (a * x + b)) / (x * (c * x + d) + e),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

@vertex
fn vs_tonemap(@builtin(vertex_index) vertex_idx: u32) -> TonemapVaryings {
    let u = f32((vertex_idx << 1u) & 2u);
    let v = f32(vertex_idx & 2u);
    var out: TonemapVaryings;
    out.clip_pos = vec4<f32>(u * 2.0 - 1.0, 1.0 - v * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(u, v);
    return out;
}

@fragment
fn fs_tonemap(in: TonemapVaryings) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(max(textureDimensions(hdr_color_tex, 0), vec2<u32>(1u)));
    let exact_uv = in.clip_pos.xy / dims;
    let hdr = textureSampleLevel(hdr_color_tex, hdr_color_sampler, exact_uv, 0.0);

    if (tonemap.debug_view == DEBUG_VIEW_MOTION_VECTORS) {
        // Prepass motion vectors (`Rgba16Float`): `w < 0.5` is uncovered background -> `(0, 0, 0)`,
        // foreground encodes `(0.5 + mv.x * 8.0, 0.5 + mv.y * 8.0, abs(mv.z) * 0.5)` via linear bypass.
        var raw_rgb = vec3<f32>(0.0, 0.0, 0.0);
        if (hdr.w >= 0.5) {
            raw_rgb = clamp(
                vec3<f32>(0.5 + hdr.x * 8.0, 0.5 + hdr.y * 8.0, abs(hdr.z) * 0.5),
                vec3<f32>(0.0),
                vec3<f32>(1.0),
            );
        }
        var out_rgb = raw_rgb;
        if (tonemap.output_needs_srgb_encode == 0u) {
            out_rgb = tethys_srgb_to_linear(raw_rgb);
        }
        return vec4<f32>(out_rgb, 1.0);
    }

    if (tonemap.debug_view == DEBUG_VIEW_REACTIVE_MASK) {
        // Prepass reactive mask (`R8Unorm`): grayscale `(r, r, r)` via linear bypass.
        let r = clamp(hdr.x, 0.0, 1.0);
        let raw_rgb = vec3<f32>(r, r, r);
        var out_rgb = raw_rgb;
        if (tonemap.output_needs_srgb_encode == 0u) {
            out_rgb = tethys_srgb_to_linear(raw_rgb);
        }
        return vec4<f32>(out_rgb, 1.0);
    }

    if (tonemap.debug_view == DEBUG_VIEW_NORMALS || tonemap.debug_view == DEBUG_VIEW_DEPTH) {
        // Normals & Depth debug visualizations bypass ACES Filmic and sRGB gamma lift so
        // framebuffer bytes represent exact linear `[0..255]` normal/depth encodings (and
        // `0.0` background stays exact `0`). On hardware `*Srgb` targets
        // (`output_needs_srgb_encode == 0u`), apply inverse-sRGB so hardware sRGB encoding
        // writes the exact linear byte values.
        let raw_rgb = clamp(hdr.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        var out_rgb = raw_rgb;
        if (tonemap.output_needs_srgb_encode == 0u) {
            out_rgb = tethys_srgb_to_linear(raw_rgb);
        }
        return vec4<f32>(out_rgb, clamp(hdr.a, 0.0, 1.0));
    }

    var linear_rgb: vec3<f32>;
    if (tonemap.debug_view == DEBUG_VIEW_ALBEDO || tonemap.is_pure_2d != 0u) {
        // Albedo debug view and Pure2D bypass filmic tone-mapping unconditionally so surface
        // albedo / `.tatlas` RGBA8 sRGB colors round-trip without ACES compression.
        linear_rgb = clamp(hdr.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    } else {
        let exposed = max(hdr.rgb, vec3<f32>(0.0)) * max(tonemap.exposure, 0.0);
        linear_rgb = aces_filmic(exposed);
    }

    var out_rgb = linear_rgb;
    if (tonemap.output_needs_srgb_encode != 0u) {
        // Target format is linear (`Rgba8Unorm` / `Bgra8Unorm`): apply exact piecewise IEC 61966-2-1.
        // Hardware `*Srgb` targets (`output_needs_srgb_encode == 0u`) encode automatically on write.
        out_rgb = tethys_linear_to_srgb(linear_rgb);
    }

    return vec4<f32>(out_rgb, clamp(hdr.a, 0.0, 1.0));
}
