// Canonical Slang-Core Lighting & Overdraw Audit Compute Pass (`lighting_audit.slang`).
//
// Reduces display-resolution post-tonemap scene luminance, internal-resolution hardware
// stencil overdraw counts, and optional focus-entity silhouette vs. immediate halo contrast
// into a compact 1,810 x u32 (7,240-byte) atomic histogram buffer:
//   - [0..1024)    : lum_fine_hist[1024]  linear Rec.709 luminance quantized to round(L * 1023)
//   - [1024..1040) : log_hist[16]         16 log2 luminance buckets over [2^-10, 1.0]
//   - [1040]       : burned_pixels        exact unquantized L > 0.99
//   - [1041]       : crushed_pixels       exact unquantized L < 0.02
//   - [1042..1298) : stencil_hist[256]    exact pixel counts per stencil value 0..=255
//   - [1298..1554) : focus_fg_hist[256]   linear luminance quantized to 0..=255 inside focus mask
//   - [1554..1810) : focus_bg_hist[256]   linear luminance quantized to 0..=255 in halo outside mask
//
// `audit_bins` MUST be zero-cleared via `encoder.clear_buffer` immediately before dispatching.
// Strictly WebGPU Core (`Capabilities::empty()`) portable: zero `#include`, zero `f64`,
// zero `Wave*`, zero push constants, zero 64-bit atomics, 64 threads/workgroup (`[8, 8, 1]`).

static const uint OFFSET_LUM_FINE = 0u;
static const uint OFFSET_LOG_HIST = 1024u;
static const uint OFFSET_BURNED_PIXELS = 1040u;
static const uint OFFSET_CRUSHED_PIXELS = 1041u;
static const uint OFFSET_STENCIL_HIST = 1042u;
static const uint OFFSET_FOCUS_FG_HIST = 1298u;
static const uint OFFSET_FOCUS_BG_HIST = 1554u;

struct LightingAuditUniform {
    uint output_width;
    uint output_height;
    uint internal_width;
    uint internal_height;
    uint halo_min_x;
    uint halo_min_y;
    uint halo_max_x;
    uint halo_max_y;
    uint has_focus;
    uint input_is_srgb_encoded;
    uint has_stencil;
    uint skip_color;
};

[[vk::binding(0, 0)]] ConstantBuffer<LightingAuditUniform> audit;
[[vk::binding(1, 0)]] Texture2D<float4> color_tex;
[[vk::binding(2, 0)]] [[vk::image_format("unknown")]] Texture2D<uint> stencil_tex;
[[vk::binding(3, 0)]] Texture2D<float4> focus_mask_tex;
[[vk::binding(4, 0)]] RWStructuredBuffer<Atomic<uint>> audit_bins;

float srgb_to_linear_channel(float s) {
    float x = clamp(s, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

float3 srgb_to_linear(float3 rgb) {
    return float3(
        srgb_to_linear_channel(rgb.r),
        srgb_to_linear_channel(rgb.g),
        srgb_to_linear_channel(rgb.b)
    );
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_lighting_audit(uint3 gid : SV_DispatchThreadID) {
    if (audit.skip_color == 0u && gid.x < audit.output_width && gid.y < audit.output_height) {
        float3 rgb = color_tex.Load(int3(int(gid.x), int(gid.y), 0)).rgb;
        float3 linear_rgb = (audit.input_is_srgb_encoded != 0u)
            ? srgb_to_linear(rgb)
            : clamp(rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

        float lum = clamp(
            dot(linear_rgb, float3(0.2126, 0.7152, 0.0722)),
            0.0,
            1.0
        );

        uint fine_bin = min(uint(floor(lum * 1023.0 + 0.5)), 1023u);
        audit_bins[OFFSET_LUM_FINE + fine_bin].add(1u);

        uint log_bin = 0u;
        if (lum > 0.0009765625) {
            float scaled = (log2(lum) + 10.0) * 1.6;
            log_bin = min(uint(max(floor(scaled), 0.0)), 15u);
        }
        audit_bins[OFFSET_LOG_HIST + log_bin].add(1u);

        if (lum > 0.99) {
            audit_bins[OFFSET_BURNED_PIXELS].add(1u);
        }
        if (lum < 0.02) {
            audit_bins[OFFSET_CRUSHED_PIXELS].add(1u);
        }

        if (audit.has_focus != 0u) {
            uint int_w = max(audit.internal_width, 1u);
            uint int_h = max(audit.internal_height, 1u);
            uint out_w = max(audit.output_width, 1u);
            uint out_h = max(audit.output_height, 1u);

            float2 mapped = (float2(float(gid.x), float(gid.y)) + float2(0.5, 0.5))
                * float2(float(int_w), float(int_h))
                / float2(float(out_w), float(out_h));
            uint2 int_px = min(
                uint2(max(floor(mapped), float2(0.0, 0.0))),
                uint2(int_w - 1u, int_h - 1u)
            );
            float mask_val = focus_mask_tex.Load(int3(int(int_px.x), int(int_px.y), 0)).r;
            uint q = min(uint(floor(lum * 255.0 + 0.5)), 255u);

            if (mask_val > 0.5) {
                audit_bins[OFFSET_FOCUS_FG_HIST + q].add(1u);
            } else if (gid.x >= audit.halo_min_x
                && gid.x < audit.halo_max_x
                && gid.y >= audit.halo_min_y
                && gid.y < audit.halo_max_y) {
                audit_bins[OFFSET_FOCUS_BG_HIST + q].add(1u);
            }
        }
    }

    if (audit.has_stencil != 0u && gid.x < audit.internal_width && gid.y < audit.internal_height) {
        uint st = min(stencil_tex.Load(int3(int(gid.x), int(gid.y), 0)).r, 255u);
        audit_bins[OFFSET_STENCIL_HIST + st].add(1u);
    }
}
