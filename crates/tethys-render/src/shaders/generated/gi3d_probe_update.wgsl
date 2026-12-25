// Generated WebGPU Core WGSL for `crates/tethys-render/shaders/slang/gi3d_probe_update.slang`
// (`-target wgsl -matrix-layout-column-major`, verified via `naga::valid::Capabilities::empty()`).

const PI: f32 = 3.141592653589793;
const INV_PI: f32 = 0.3183098861837907;
const GOLDEN_ANGLE: f32 = 2.399963229728653;
const MAX_WG_CULLED_SDFS: u32 = 64u;
const MAX_GI_PUNCTUAL_LIGHTS: u32 = 128u;
const HIT_EPSILON_M: f32 = 0.015;
const SELF_CLEARANCE_M: f32 = 0.04;

struct Gi3dUpdateUniform {
    grid_dims_count: vec4<u32>,
    counts_limits: vec4<u32>,
    frame_flags: vec4<u32>,
    trace_params: vec4<f32>,
    dir_light_dir_enabled: vec4<f32>,
    dir_light_radiance_pad: vec4<f32>,
    ambient_color_intensity: vec4<f32>,
};

struct GpuSdfInstance {
    world_to_local: mat4x4<f32>,
    world_aabb_min_scale: vec4<f32>,
    world_aabb_max_flags: vec4<f32>,
    local_bounds_min_max_dist: vec4<f32>,
    local_bounds_max_pad: vec4<f32>,
    sdf_dims_offset: vec4<u32>,
    albedo_metallic: vec4<f32>,
    emissive_pad: vec4<f32>,
};

struct GpuPunctualLight {
    pos_range: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_inner_cos: vec4<f32>,
    spot_outer_kind: vec4<f32>,
};

struct GpuGi3dProbe {
    pos_active: vec4<f32>,
    sh_r: vec4<f32>,
    sh_g: vec4<f32>,
    sh_b: vec4<f32>,
    reflection_ao: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Gi3dUpdateUniform;
@group(0) @binding(1) var<storage, read> sdf_instances: array<GpuSdfInstance>;
@group(0) @binding(2) var<storage, read> sdf_slab: array<u32>;
@group(0) @binding(3) var<storage, read> punctual_lights: array<GpuPunctualLight>;
@group(0) @binding(4) var<storage, read> prev_probes: array<GpuGi3dProbe>;
@group(0) @binding(5) var<storage, read_write> out_probes: array<GpuGi3dProbe>;

var<workgroup> wg_probe_pos: array<vec3<f32>, 64>;
var<workgroup> wg_slot_flag: array<u32, 64>;
var<workgroup> wg_culled_ids: array<u32, 64>;
var<workgroup> wg_culled_dist2: array<f32, 64>;
var<workgroup> wg_culled_count: u32;
var<workgroup> wg_any_active: u32;
var<workgroup> wg_cull_bmin: vec3<f32>;
var<workgroup> wg_cull_bmax: vec3<f32>;

fn sanitize_hdr_channel(v: f32) -> f32 {
    if (v > 0.0 && v < 65504.0) {
        return v;
    }
    if (v >= 65504.0) {
        return 65504.0;
    }
    return 0.0;
}

fn sanitize_hdr3(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        sanitize_hdr_channel(rgb.r),
        sanitize_hdr_channel(rgb.g),
        sanitize_hdr_channel(rgb.b),
    );
}

fn safe_normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

fn sample_sdf_voxel(
    slab_offset: u32,
    nx: u32,
    ny: u32,
    x: u32,
    y: u32,
    z: u32,
    max_dist_m: f32,
) -> f32 {
    let linear_idx = x + y * nx + z * nx * ny;
    let word = sdf_slab[slab_offset + (linear_idx >> 1u)];
    let pair = unpack2x16snorm(word);
    let unit_val = select(pair.x, pair.y, (linear_idx & 1u) != 0u);
    return unit_val * max_dist_m;
}

fn eval_instance_sdf_ws(inst: GpuSdfInstance, p_ws: vec3<f32>, ray_origin_ws: vec3<f32>) -> f32 {
    let flags = inst.world_aabb_max_flags.w;
    let has_sdf = flags > 0.5;
    let is_closed = flags > 2.0;
    let min_scale = max(inst.world_aabb_min_scale.w, 1e-4);

    if (!has_sdf) {
        let wmin = inst.world_aabb_min_scale.xyz;
        let wmax = inst.world_aabb_max_flags.xyz;
        if (all(ray_origin_ws > wmin) && all(ray_origin_ws < wmax)) {
            return 1e6;
        }
        let p_local_box = (inst.world_to_local * vec4<f32>(p_ws, 1.0)).xyz;
        let lmin_b = inst.local_bounds_min_max_dist.xyz;
        let lmax_b = inst.local_bounds_max_pad.xyz;
        let center = 0.5 * (lmin_b + lmax_b);
        let half_ext = max(0.5 * (lmax_b - lmin_b), vec3<f32>(1e-4));
        let q = abs(p_local_box - center) - half_ext;
        let box_local = length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
        return box_local * min_scale;
    }

    let p_local = (inst.world_to_local * vec4<f32>(p_ws, 1.0)).xyz;
    let lmin = inst.local_bounds_min_max_dist.xyz;
    let max_dist = inst.local_bounds_min_max_dist.w;
    let lmax = inst.local_bounds_max_pad.xyz;
    let dims = max(inst.sdf_dims_offset.xyz, vec3<u32>(1u));
    let slab_offset = inst.sdf_dims_offset.w;

    let clamped = clamp(p_local, lmin, lmax);
    let diff_out = p_local - clamped;
    let outside_dist = length(diff_out);

    let extent = max(lmax - lmin, vec3<f32>(1e-6));
    let dims_f = vec3<f32>(dims);
    let max_idx_f = max(dims_f - vec3<f32>(1.0), vec3<f32>(0.0));
    let u_norm = clamp((clamped - lmin) / extent, vec3<f32>(0.0), vec3<f32>(1.0));
    let g = clamp(u_norm * dims_f - vec3<f32>(0.5), vec3<f32>(0.0), max_idx_f);
    let max_u = dims - vec3<u32>(1u);
    let i0 = min(vec3<u32>(floor(g)), max_u);
    let i1 = min(i0 + vec3<u32>(1u), max_u);
    let frac = clamp(g - vec3<f32>(i0), vec3<f32>(0.0), vec3<f32>(1.0));

    let d000 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i0.y, i0.z, max_dist);
    let d100 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i0.y, i0.z, max_dist);
    let d010 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i1.y, i0.z, max_dist);
    let d110 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i1.y, i0.z, max_dist);
    let d001 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i0.y, i1.z, max_dist);
    let d101 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i0.y, i1.z, max_dist);
    let d011 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i1.y, i1.z, max_dist);
    let d111 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i1.y, i1.z, max_dist);

    let c00 = mix(d000, d100, frac.x);
    let c10 = mix(d010, d110, frac.x);
    let c01 = mix(d001, d101, frac.x);
    let c11 = mix(d011, d111, frac.x);
    let c0 = mix(c00, c10, frac.y);
    let c1 = mix(c01, c11, frac.y);
    let inside_dist = mix(c0, c1, frac.z);

    var local_dist = inside_dist;
    if (outside_dist > 0.0) {
        let inner = max(inside_dist, 0.0);
        local_dist = sqrt(outside_dist * outside_dist + inner * inner);
    }
    if (!is_closed) {
        let voxel_size = extent / dims_f;
        let min_voxel = min(voxel_size.x, min(voxel_size.y, voxel_size.z));
        local_dist = local_dist - 0.5 * min_voxel;
    }
    return local_dist * min_scale;
}

fn trace_shadow_visibility(
    shadow_origin: vec3<f32>,
    shadow_dir: vec3<f32>,
    max_dist: f32,
    culled_count: u32,
) -> f32 {
    if (culled_count == 0u || max_dist <= SELF_CLEARANCE_M) {
        return 1.0;
    }
    var t: f32 = SELF_CLEARANCE_M;
    for (var step: u32 = 0u; step < 12u; step = step + 1u) {
        if (t >= max_dist) {
            return 1.0;
        }
        let p = shadow_origin + shadow_dir * t;
        var min_d: f32 = 1e6;
        for (var k: u32 = 0u; k < culled_count; k = k + 1u) {
            let inst_id = wg_culled_ids[k];
            let d = eval_instance_sdf_ws(sdf_instances[inst_id], p, shadow_origin);
            min_d = min(min_d, d);
        }
        if (min_d <= HIT_EPSILON_M) {
            return 0.0;
        }
        t = t + max(min_d, 0.02);
    }
    return 1.0;
}

fn evaluate_punctual_direct_at_hit(
    light: GpuPunctualLight,
    hit_pos: vec3<f32>,
    hit_n: vec3<f32>,
    shadow_origin: vec3<f32>,
    culled_count: u32,
) -> vec3<f32> {
    let to_light = light.pos_range.xyz - hit_pos;
    let dist_sq = dot(to_light, to_light);
    let range = light.pos_range.w;
    if (range <= 1e-5 || dist_sq >= range * range) {
        return vec3<f32>(0.0);
    }
    let dist = sqrt(dist_sq);
    let l_dir = to_light / max(dist, 1e-5);
    let ndl = max(dot(hit_n, l_dir), 0.0);
    if (ndl <= 0.0) {
        return vec3<f32>(0.0);
    }

    let ratio = dist / range;
    let ratio2 = ratio * ratio;
    let window = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
    var atten = (window * window) / (1.0 + dist_sq);

    if (light.spot_outer_kind.y > 0.5) {
        let spot_dir = safe_normalize_or(light.dir_inner_cos.xyz, vec3<f32>(0.0, -1.0, 0.0));
        let cos_theta = dot(-l_dir, spot_dir);
        let outer_cos = light.spot_outer_kind.x;
        let inner_cos = max(light.dir_inner_cos.w, outer_cos + 1e-5);
        atten = atten * smoothstep(outer_cos, inner_cos, cos_theta);
    }

    let lum = light.color_intensity.w * atten * ndl;
    if (lum <= 1e-4) {
        return vec3<f32>(0.0);
    }

    let shadow_to_light = light.pos_range.xyz - shadow_origin;
    let shadow_dist = length(shadow_to_light);
    let shadow_dir = shadow_to_light / max(shadow_dist, 1e-5);
    let vis = trace_shadow_visibility(
        shadow_origin,
        shadow_dir,
        max(shadow_dist - 0.05, 0.0),
        culled_count,
    );
    return light.color_intensity.rgb * (lum * vis);
}

@compute @workgroup_size(64, 1, 1)
fn cs_gi3d_probe_update(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    let probe_count = params.grid_dims_count.w;
    let sdf_count = params.counts_limits.x;
    let punctual_count = min(params.counts_limits.y, MAX_GI_PUNCTUAL_LIGHTS);
    let rays_per_probe = clamp(params.counts_limits.z, 8u, 64u);
    let sdf_step_limit = clamp(params.counts_limits.w, 4u, 32u);
    let max_trace_dist = max(params.trace_params.x, 0.5);
    let hysteresis_alpha = clamp(params.trace_params.y, 0.0, 1.0);

    let probe_idx = gid.x;
    var prev_probe: GpuGi3dProbe;
    prev_probe.pos_active = vec4<f32>(0.0);
    prev_probe.sh_r = vec4<f32>(0.0);
    prev_probe.sh_g = vec4<f32>(0.0);
    prev_probe.sh_b = vec4<f32>(0.0);
    prev_probe.reflection_ao = vec4<f32>(0.0, 0.0, 0.0, 1.0);

    let in_range = probe_idx < probe_count;
    if (in_range) {
        prev_probe = prev_probes[probe_idx];
    }
    let is_active = in_range && (prev_probe.pos_active.w > 0.5);

    // 1. Cooperative workgroup active-probe bounding box reduction.
    wg_probe_pos[local_idx] = prev_probe.pos_active.xyz;
    wg_slot_flag[local_idx] = select(0u, 1u, is_active);
    if (local_idx == 0u) {
        wg_culled_count = 0u;
        wg_any_active = 0u;
    }
    workgroupBarrier();

    if (local_idx == 0u) {
        var bmin = vec3<f32>(1e30);
        var bmax = vec3<f32>(-1e30);
        var any_act: u32 = 0u;
        for (var i: u32 = 0u; i < 64u; i = i + 1u) {
            if (wg_slot_flag[i] != 0u) {
                let p = wg_probe_pos[i];
                bmin = min(bmin, p);
                bmax = max(bmax, p);
                any_act = 1u;
            }
        }
        let expand = vec3<f32>(max_trace_dist);
        wg_cull_bmin = bmin - expand;
        wg_cull_bmax = bmax + expand;
        wg_any_active = any_act;
    }
    workgroupBarrier();

    // 2. Cooperative deterministic workgroup spatial AABB culling across uniform 64-instance chunks.
    for (var base: u32 = 0u; base < sdf_count; base = base + 64u) {
        let inst_idx = base + local_idx;
        var overlaps: u32 = 0u;
        if (wg_any_active != 0u && inst_idx < sdf_count) {
            let cand = sdf_instances[inst_idx];
            let imin = cand.world_aabb_min_scale.xyz;
            let imax = cand.world_aabb_max_flags.xyz;
            if (all(imax >= wg_cull_bmin) && all(imin <= wg_cull_bmax)) {
                overlaps = 1u;
            }
        }
        wg_slot_flag[local_idx] = overlaps;
        workgroupBarrier();

        if (local_idx == 0u) {
            let wg_center = 0.5 * (wg_cull_bmin + wg_cull_bmax);
            for (var k: u32 = 0u; k < 64u; k = k + 1u) {
                if (wg_slot_flag[k] != 0u) {
                    let idx = base + k;
                    let cand = sdf_instances[idx];
                    let imin = cand.world_aabb_min_scale.xyz;
                    let imax = cand.world_aabb_max_flags.xyz;
                    let q = max(imin - wg_center, max(wg_center - imax, vec3<f32>(0.0)));
                    let d2 = dot(q, q);
                    if (wg_culled_count < MAX_WG_CULLED_SDFS) {
                        wg_culled_ids[wg_culled_count] = idx;
                        wg_culled_dist2[wg_culled_count] = d2;
                        wg_culled_count = wg_culled_count + 1u;
                    } else {
                        var worst_slot: u32 = 0u;
                        var worst_d2: f32 = wg_culled_dist2[0u];
                        for (var s: u32 = 1u; s < MAX_WG_CULLED_SDFS; s = s + 1u) {
                            if (wg_culled_dist2[s] > worst_d2) {
                                worst_d2 = wg_culled_dist2[s];
                                worst_slot = s;
                            }
                        }
                        if (d2 < worst_d2) {
                            wg_culled_ids[worst_slot] = idx;
                            wg_culled_dist2[worst_slot] = d2;
                        }
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (!in_range) {
        return;
    }
    if (!is_active) {
        var inactive_out: GpuGi3dProbe;
        inactive_out.pos_active = vec4<f32>(prev_probe.pos_active.xyz, 0.0);
        inactive_out.sh_r = vec4<f32>(0.0);
        inactive_out.sh_g = vec4<f32>(0.0);
        inactive_out.sh_b = vec4<f32>(0.0);
        inactive_out.reflection_ao = vec4<f32>(0.0);
        out_probes[probe_idx] = inactive_out;
        return;
    }

    let culled_count = min(wg_culled_count, MAX_WG_CULLED_SDFS);
    let probe_pos = prev_probe.pos_active.xyz;
    let sky_base = params.ambient_color_intensity.rgb * max(params.ambient_color_intensity.w, 0.0);
    let dir_enabled = params.dir_light_dir_enabled.w > 0.5;
    let dir_to_sun = safe_normalize_or(-params.dir_light_dir_enabled.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let dir_radiance = params.dir_light_radiance_pad.rgb;

    let phi_jitter = select(
        f32(params.frame_flags.x & 63u) * GOLDEN_ANGLE,
        0.0,
        hysteresis_alpha >= 0.999,
    );
    let ao_norm_dist = max(min(max_trace_dist * 0.35, 2.5), 0.25);

    var acc_sh_r = vec4<f32>(0.0);
    var acc_sh_g = vec4<f32>(0.0);
    var acc_sh_b = vec4<f32>(0.0);
    var acc_refl = vec3<f32>(0.0);
    var acc_ao: f32 = 0.0;

    let rays_f = f32(rays_per_probe);
    for (var r: u32 = 0u; r < rays_per_probe; r = r + 1u) {
        let z_cos = 1.0 - (2.0 * (f32(r) + 0.5)) / rays_f;
        let r_sin = sqrt(max(1.0 - z_cos * z_cos, 0.0));
        let phi = f32(r) * GOLDEN_ANGLE + phi_jitter;
        let ray_dir = vec3<f32>(r_sin * cos(phi), z_cos, r_sin * sin(phi));

        var t: f32 = SELF_CLEARANCE_M;
        var did_hit: bool = false;
        var hit_inst_id: u32 = 0u;
        var hit_t: f32 = max_trace_dist;

        for (var step: u32 = 0u; step < sdf_step_limit; step = step + 1u) {
            if (t >= max_trace_dist || culled_count == 0u) {
                break;
            }
            let sample_p = probe_pos + ray_dir * t;
            var closest_d: f32 = 1e6;
            var closest_id: u32 = 0u;
            for (var k: u32 = 0u; k < culled_count; k = k + 1u) {
                let cand_id = wg_culled_ids[k];
                let d = eval_instance_sdf_ws(sdf_instances[cand_id], sample_p, probe_pos);
                if (d < closest_d) {
                    closest_d = d;
                    closest_id = cand_id;
                }
            }
            if (closest_d <= HIT_EPSILON_M) {
                did_hit = true;
                hit_inst_id = closest_id;
                hit_t = t;
                break;
            }
            t = t + max(closest_d, HIT_EPSILON_M);
        }

        var ray_radiance: vec3<f32>;
        var ray_ao: f32;
        if (did_hit) {
            let hit_inst = sdf_instances[hit_inst_id];
            let hit_pos = probe_pos + ray_dir * hit_t;
            let e: f32 = 0.025;
            let grad =
                  vec3<f32>( 1.0, -1.0, -1.0) * eval_instance_sdf_ws(hit_inst, hit_pos + vec3<f32>( e, -e, -e), probe_pos)
                + vec3<f32>(-1.0, -1.0,  1.0) * eval_instance_sdf_ws(hit_inst, hit_pos + vec3<f32>(-e, -e,  e), probe_pos)
                + vec3<f32>(-1.0,  1.0, -1.0) * eval_instance_sdf_ws(hit_inst, hit_pos + vec3<f32>(-e,  e, -e), probe_pos)
                + vec3<f32>( 1.0,  1.0,  1.0) * eval_instance_sdf_ws(hit_inst, hit_pos + vec3<f32>( e,  e,  e), probe_pos);
            var hit_n = safe_normalize_or(grad, -ray_dir);
            if (dot(hit_n, -ray_dir) < 0.0) {
                hit_n = -hit_n;
            }

            let shadow_origin = hit_pos + hit_n * 0.05;
            var direct_irradiance = vec3<f32>(0.0);

            if (dir_enabled) {
                let ndl = max(dot(hit_n, dir_to_sun), 0.0);
                if (ndl > 0.0) {
                    let sun_vis = trace_shadow_visibility(
                        shadow_origin,
                        dir_to_sun,
                        max_trace_dist,
                        culled_count,
                    );
                    direct_irradiance = direct_irradiance + dir_radiance * (ndl * sun_vis);
                }
            }

            for (var li: u32 = 0u; li < punctual_count; li = li + 1u) {
                direct_irradiance = direct_irradiance + evaluate_punctual_direct_at_hit(
                    punctual_lights[li],
                    hit_pos,
                    hit_n,
                    shadow_origin,
                    culled_count,
                );
            }

            let metallic = clamp(hit_inst.albedo_metallic.w, 0.0, 1.0);
            let diffuse_albedo = clamp(hit_inst.albedo_metallic.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * (1.0 - metallic);
            let sky_hemi = 0.5 + 0.5 * hit_n.y;
            let sky_bounce = sky_base * (0.25 * sky_hemi) * diffuse_albedo;

            ray_radiance = sanitize_hdr3(
                diffuse_albedo * (direct_irradiance * INV_PI)
                + hit_inst.emissive_pad.rgb
                + sky_bounce,
            );
            ray_ao = clamp(hit_t / ao_norm_dist, 0.0, 1.0);
        } else {
            let sky_grad = mix(0.75, 1.15, clamp(0.5 + 0.5 * ray_dir.y, 0.0, 1.0));
            ray_radiance = sanitize_hdr3(sky_base * sky_grad);
            ray_ao = 1.0;
        }

        let sh_basis = vec4<f32>(1.0, ray_dir.x, ray_dir.y, ray_dir.z);
        acc_sh_r = acc_sh_r + sh_basis * ray_radiance.r;
        acc_sh_g = acc_sh_g + sh_basis * ray_radiance.g;
        acc_sh_b = acc_sh_b + sh_basis * ray_radiance.b;
        acc_refl = acc_refl + ray_radiance;
        acc_ao = acc_ao + ray_ao;
    }

    let inv_rays = 1.0 / rays_f;
    let curr_sh_r = acc_sh_r * inv_rays;
    let curr_sh_g = acc_sh_g * inv_rays;
    let curr_sh_b = acc_sh_b * inv_rays;
    let curr_refl_ao = vec4<f32>(sanitize_hdr3(acc_refl * inv_rays), clamp(acc_ao * inv_rays, 0.0, 1.0));

    let use_history = (params.frame_flags.y != 0u) && (hysteresis_alpha < 0.9999);
    var out_p: GpuGi3dProbe;
    out_p.pos_active = vec4<f32>(probe_pos, 1.0);
    if (use_history) {
        out_p.sh_r = prev_probe.sh_r + (curr_sh_r - prev_probe.sh_r) * hysteresis_alpha;
        out_p.sh_g = prev_probe.sh_g + (curr_sh_g - prev_probe.sh_g) * hysteresis_alpha;
        out_p.sh_b = prev_probe.sh_b + (curr_sh_b - prev_probe.sh_b) * hysteresis_alpha;
        out_p.reflection_ao =
            prev_probe.reflection_ao + (curr_refl_ao - prev_probe.reflection_ao) * hysteresis_alpha;
    } else {
        out_p.sh_r = curr_sh_r;
        out_p.sh_g = curr_sh_g;
        out_p.sh_b = curr_sh_b;
        out_p.reflection_ao = curr_refl_ao;
    }
    out_probes[probe_idx] = out_p;
}
