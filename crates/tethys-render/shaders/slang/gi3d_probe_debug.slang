// Canonical Slang-Core 3D GI Probe Lattice Debug Visualization Shader (`gi3d_probe_debug.slang`).
//
// Renders an instanced procedural low-poly sphere (`8 x 16 = 256` triangles = `768` vertices per
// probe instance, zero extra vertex/index buffer uploads) at every active probe's `resolved_pos`
// with radius `min(0.18, 0.14 * min_spacing)`, shaded live from its Geomerics L1 Spherical
// Harmonics irradiance (`evaluate_l1_sh(sh_r, sh_g, sh_b, sphere_normal)`).
//
// Inactive probes (`pos_active.w <= 0.5`) collapse to degenerate off-frustum triangles so zero
// active probes ever render inside walls.
// Strictly WebGPU Core (`naga::valid::Capabilities::empty()`) portable.

static const float PI = 3.141592653589793;
static const float TAU = 6.283185307179586;
static const uint SPHERE_LAT_BANDS = 8u;
static const uint SPHERE_LON_SLICES = 16u;

struct Gi3dDebugUniform {
    float4x4 view_proj;
    float4 camera_pos_radius; // [cam_x, cam_y, cam_z, sphere_radius]
    uint4 counts_flags;       // [probe_count, 0, 0, 0]
};

struct GpuGi3dProbe {
    float4 pos_active;
    float4 sh_r;
    float4 sh_g;
    float4 sh_b;
    float4 reflection_ao;
};

[[vk::binding(0, 0)]] ConstantBuffer<Gi3dDebugUniform> debug_params;
[[vk::binding(1, 0)]] StructuredBuffer<GpuGi3dProbe> debug_probes;

struct ProbeDebugVaryings {
    float4 clip_pos : SV_Position;
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 sphere_normal : TEXCOORD1;
    [[vk::location(2)]] nointerpolation uint probe_idx : TEXCOORD2;
};

float3 safe_normalize_or(float3 v, float3 fallback) {
    float len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * rsqrt(len_sq);
    }
    return fallback;
}

float evaluate_geomerics_l1_channel(float4 sh, float3 n) {
    float r0 = max(sh.x, 0.0);
    if (r0 <= 1e-6) {
        return 0.0;
    }
    float3 r1 = sh.yzw;
    float r1_len = length(r1);
    if (r1_len <= 1e-6) {
        return r0;
    }
    float ratio = clamp(r1_len / r0, 0.0, 0.999);
    float3 dir = r1 / r1_len;
    float q = clamp(0.5 * (1.0 + dot(dir, n)), 0.0, 1.0);
    float p = 1.0 + 2.0 * ratio;
    float a = (1.0 - ratio) / (1.0 + ratio);
    return r0 * (a + (1.0 - a) * (p + 1.0) * pow(max(q, 1e-5), p));
}

float3 evaluate_l1_sh(float4 sh_r, float4 sh_g, float4 sh_b, float3 n) {
    return float3(
        evaluate_geomerics_l1_channel(sh_r, n),
        evaluate_geomerics_l1_channel(sh_g, n),
        evaluate_geomerics_l1_channel(sh_b, n)
    );
}

float3 sphere_unit_point(uint lat_step, uint lon_step) {
    float phi = PI * (float(lat_step) / float(SPHERE_LAT_BANDS));
    float theta = TAU * (float(lon_step) / float(SPHERE_LON_SLICES));
    float sin_phi = sin(phi);
    return float3(sin_phi * cos(theta), cos(phi), sin_phi * sin(theta));
}

[shader("vertex")]
ProbeDebugVaryings vs_gi3d_probe_debug(
    uint vertex_id : SV_VertexID,
    uint instance_id : SV_InstanceID
) {
    ProbeDebugVaryings out_v;
    out_v.probe_idx = instance_id;

    if (instance_id >= debug_params.counts_flags.x) {
        out_v.clip_pos = float4(2.0, 2.0, 2.0, 1.0);
        out_v.world_pos = float3(0.0, 0.0, 0.0);
        out_v.sphere_normal = float3(0.0, 1.0, 0.0);
        return out_v;
    }

    GpuGi3dProbe probe = debug_probes[instance_id];
    if (probe.pos_active.w <= 0.5) {
        out_v.clip_pos = float4(2.0, 2.0, 2.0, 1.0);
        out_v.world_pos = probe.pos_active.xyz;
        out_v.sphere_normal = float3(0.0, 1.0, 0.0);
        return out_v;
    }

    uint tri_idx = vertex_id / 3u;
    uint corner = vertex_id % 3u;
    uint quad_idx = tri_idx / 2u;
    uint tri_half = tri_idx % 2u;
    uint lat_i = min(quad_idx / SPHERE_LON_SLICES, SPHERE_LAT_BANDS - 1u);
    uint lon_i = quad_idx % SPHERE_LON_SLICES;

    uint d_lat = 0u;
    uint d_lon = 0u;
    if (tri_half == 0u) {
        // CCW outward: (0,0) -> (0,1) -> (1,1)
        if (corner == 1u) {
            d_lon = 1u;
        } else if (corner == 2u) {
            d_lat = 1u;
            d_lon = 1u;
        }
    } else {
        // CCW outward: (0,0) -> (1,1) -> (1,0)
        if (corner == 1u) {
            d_lat = 1u;
            d_lon = 1u;
        } else if (corner == 2u) {
            d_lat = 1u;
        }
    }

    float3 unit_n = sphere_unit_point(lat_i + d_lat, lon_i + d_lon);
    float radius = max(debug_params.camera_pos_radius.w, 0.02);
    float3 world_p = probe.pos_active.xyz + unit_n * radius;

    out_v.clip_pos = mul(debug_params.view_proj, float4(world_p, 1.0));
    out_v.world_pos = world_p;
    out_v.sphere_normal = unit_n;
    return out_v;
}

[shader("fragment")]
float4 fs_gi3d_probe_debug(ProbeDebugVaryings input) : SV_Target0 {
    GpuGi3dProbe probe = debug_probes[input.probe_idx];
    float3 n = safe_normalize_or(input.sphere_normal, float3(0.0, 1.0, 0.0));
    float3 view_dir = safe_normalize_or(
        debug_params.camera_pos_radius.xyz - input.world_pos,
        float3(0.0, 0.0, 1.0)
    );

    float3 sh_irr = evaluate_l1_sh(probe.sh_r, probe.sh_g, probe.sh_b, n);
    float peak = max(sh_irr.r, max(sh_irr.g, sh_irr.b));
    // Soft chromatic range compression before HDR pass output so intense nearby bounce colors retain
    // saturated hue after `PASS_TONEMAP_RESOLVE`, plus a subtle rim outline so unlit probes remain legible.
    float3 compressed = sh_irr / (1.0 + 0.15 * peak);
    float rim = pow(clamp(1.0 - max(dot(n, view_dir), 0.0), 0.0, 1.0), 2.5);
    float3 base_marker = float3(0.035, 0.045, 0.06) + float3(0.08, 0.11, 0.14) * rim;
    float3 out_hdr = clamp(compressed + base_marker, float3(0.0, 0.0, 0.0), float3(65504.0, 65504.0, 65504.0));
    return float4(out_hdr, 1.0);
}
