// Generated WebGPU Core WGSL for `crates/tethys-render/shaders/slang/gi3d_probe_debug.slang`
// (`-target wgsl -matrix-layout-column-major`, verified via `naga::valid::Capabilities::empty()`).

const PI: f32 = 3.141592653589793;
const TAU: f32 = 6.283185307179586;
const SPHERE_LAT_BANDS: u32 = 8u;
const SPHERE_LON_SLICES: u32 = 16u;

struct Gi3dDebugUniform {
    view_proj: mat4x4<f32>,
    camera_pos_radius: vec4<f32>,
    counts_flags: vec4<u32>,
};

struct GpuGi3dProbe {
    pos_active: vec4<f32>,
    sh_r: vec4<f32>,
    sh_g: vec4<f32>,
    sh_b: vec4<f32>,
    reflection_ao: vec4<f32>,
};

@group(0) @binding(0) var<uniform> debug_params: Gi3dDebugUniform;
@group(0) @binding(1) var<storage, read> debug_probes: array<GpuGi3dProbe>;

struct ProbeDebugVaryings {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) sphere_normal: vec3<f32>,
    @location(2) @interpolate(flat) probe_idx: u32,
};

fn safe_normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

fn evaluate_geomerics_l1_channel(sh: vec4<f32>, n: vec3<f32>) -> f32 {
    let r0 = max(sh.x, 0.0);
    if (r0 <= 1e-6) {
        return 0.0;
    }
    let r1 = sh.yzw;
    let r1_len = length(r1);
    if (r1_len <= 1e-6) {
        return r0;
    }
    let ratio = clamp(r1_len / r0, 0.0, 0.999);
    let dir = r1 / r1_len;
    let q = clamp(0.5 * (1.0 + dot(dir, n)), 0.0, 1.0);
    let p = 1.0 + 2.0 * ratio;
    let a = (1.0 - ratio) / (1.0 + ratio);
    return r0 * (a + (1.0 - a) * (p + 1.0) * pow(max(q, 1e-5), p));
}

fn evaluate_l1_sh(sh_r: vec4<f32>, sh_g: vec4<f32>, sh_b: vec4<f32>, n: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        evaluate_geomerics_l1_channel(sh_r, n),
        evaluate_geomerics_l1_channel(sh_g, n),
        evaluate_geomerics_l1_channel(sh_b, n),
    );
}

fn sphere_unit_point(lat_step: u32, lon_step: u32) -> vec3<f32> {
    let phi = PI * (f32(lat_step) / f32(SPHERE_LAT_BANDS));
    let theta = TAU * (f32(lon_step) / f32(SPHERE_LON_SLICES));
    let sin_phi = sin(phi);
    return vec3<f32>(sin_phi * cos(theta), cos(phi), sin_phi * sin(theta));
}

@vertex
fn vs_gi3d_probe_debug(
    @builtin(vertex_index) vertex_id: u32,
    @builtin(instance_index) instance_id: u32,
) -> ProbeDebugVaryings {
    var out_v: ProbeDebugVaryings;
    out_v.probe_idx = instance_id;

    if (instance_id >= debug_params.counts_flags.x) {
        out_v.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out_v.world_pos = vec3<f32>(0.0);
        out_v.sphere_normal = vec3<f32>(0.0, 1.0, 0.0);
        return out_v;
    }

    let probe = debug_probes[instance_id];
    if (probe.pos_active.w <= 0.5) {
        out_v.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out_v.world_pos = probe.pos_active.xyz;
        out_v.sphere_normal = vec3<f32>(0.0, 1.0, 0.0);
        return out_v;
    }

    let tri_idx = vertex_id / 3u;
    let corner = vertex_id % 3u;
    let quad_idx = tri_idx / 2u;
    let tri_half = tri_idx % 2u;
    let lat_i = min(quad_idx / SPHERE_LON_SLICES, SPHERE_LAT_BANDS - 1u);
    let lon_i = quad_idx % SPHERE_LON_SLICES;

    var d_lat: u32 = 0u;
    var d_lon: u32 = 0u;
    if (tri_half == 0u) {
        if (corner == 1u) {
            d_lon = 1u;
        } else if (corner == 2u) {
            d_lat = 1u;
            d_lon = 1u;
        }
    } else {
        if (corner == 1u) {
            d_lat = 1u;
            d_lon = 1u;
        } else if (corner == 2u) {
            d_lat = 1u;
        }
    }

    let unit_n = sphere_unit_point(lat_i + d_lat, lon_i + d_lon);
    let radius = max(debug_params.camera_pos_radius.w, 0.02);
    let world_p = probe.pos_active.xyz + unit_n * radius;

    out_v.clip_pos = debug_params.view_proj * vec4<f32>(world_p, 1.0);
    out_v.world_pos = world_p;
    out_v.sphere_normal = unit_n;
    return out_v;
}

@fragment
fn fs_gi3d_probe_debug(in: ProbeDebugVaryings) -> @location(0) vec4<f32> {
    let probe = debug_probes[in.probe_idx];
    let n = safe_normalize_or(in.sphere_normal, vec3<f32>(0.0, 1.0, 0.0));
    let view_dir = safe_normalize_or(
        debug_params.camera_pos_radius.xyz - in.world_pos,
        vec3<f32>(0.0, 0.0, 1.0),
    );

    let sh_irr = evaluate_l1_sh(probe.sh_r, probe.sh_g, probe.sh_b, n);
    let peak = max(sh_irr.r, max(sh_irr.g, sh_irr.b));
    let compressed = sh_irr / (1.0 + 0.15 * peak);
    let rim = pow(clamp(1.0 - max(dot(n, view_dir), 0.0), 0.0, 1.0), 2.5);
    let base_marker = vec3<f32>(0.035, 0.045, 0.06) + vec3<f32>(0.08, 0.11, 0.14) * rim;
    let out_hdr = clamp(compressed + base_marker, vec3<f32>(0.0), vec3<f32>(65504.0));
    return vec4<f32>(out_hdr, 1.0);
}
