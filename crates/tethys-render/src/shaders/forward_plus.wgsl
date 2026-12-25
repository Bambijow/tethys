// Unified Clustered Forward+ 3D Mesh Shader (`forward_plus.wgsl`).
//
// Prepended at shader-module creation time with:
//   - `SHARED_ABI_WGSL`
//   - `GROUP0_FRAME_LIGHTING_WGSL` (`@group(0)` frame, shadows, punctual lights, clusters, D2Array CSM)
//   - `GROUP1_MATERIAL_WGSL` (`@group(1)` MaterialUniform + albedo/normal/emissive textures + sampler)
//   - `GROUP2_MESH_INSTANCE_WGSL` (`@group(2)` dynamic MeshInstanceUniform + SkinningPaletteUniform)
//   - `GROUP3_RC2D_SAMPLE_WGSL` (`@group(3)` unified Radiance Cascades 2D + GI3D probe & global SDF slab)

const PI: f32 = 3.141592653589793;
const INV_PI: f32 = 0.3183098861837907;
const FLAT_UNORM8_MID: f32 = 0.5019607843137255; // 128.0 / 255.0

struct MeshVaryings {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) geo_normal_ws: vec3<f32>,
    @location(2) tangent_ws: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

fn safe_normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

fn decode_tangent_normal(raw: vec3<f32>) -> vec3<f32> {
    let is_flat_u8 = abs(raw.x - FLAT_UNORM8_MID) < 1e-4
        && abs(raw.y - FLAT_UNORM8_MID) < 1e-4
        && raw.z > 0.999;
    let is_flat_half = abs(raw.x - 0.5) < 1e-5 && abs(raw.y - 0.5) < 1e-5 && raw.z > 0.999;
    if (is_flat_u8 || is_flat_half) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return safe_normalize_or(raw * 2.0 - vec3<f32>(1.0), vec3<f32>(0.0, 0.0, 1.0));
}

fn select_cascade_view_proj(cascade_idx: u32) -> mat4x4<f32> {
    switch cascade_idx {
        case 0u: {
            return shadows.cascade_view_proj[0];
        }
        case 1u: {
            return shadows.cascade_view_proj[1];
        }
        case 2u: {
            return shadows.cascade_view_proj[2];
        }
        default: {
            return shadows.cascade_view_proj[3];
        }
    }
}

// 3x3 PCF directional Cascaded Shadow Map evaluation.
//
// Uniformity contract: ALWAYS uses `textureSampleCompareLevel` (explicit LOD 0, zero implicit
// derivatives) so per-pixel cascade selection and non-uniform guard branches are 100% WGSL-valid.
// Normal-offset bias is applied strictly along `geo_normal` (never the perturbed tangent normal).
fn sample_directional_csm_shadow(
    world_pos: vec3<f32>,
    geo_normal: vec3<f32>,
    view_depth: f32,
) -> f32 {
    let cascade_count = clamp(frame.flags.w, 1u, MAX_SHADOW_CASCADES);
    var cascade_idx: u32 = cascade_count - 1u;
    if (0u < cascade_count && view_depth <= shadows.cascade_splits.x) {
        cascade_idx = 0u;
    } else if (1u < cascade_count && view_depth <= shadows.cascade_splits.y) {
        cascade_idx = 1u;
    } else if (2u < cascade_count && view_depth <= shadows.cascade_splits.z) {
        cascade_idx = 2u;
    } else if (3u < cascade_count && view_depth <= shadows.cascade_splits.w) {
        cascade_idx = 3u;
    }

    let m = select_cascade_view_proj(cascade_idx);
    // Extract genuine matrix rows across columns of column-major WGSL `mat4x4<f32>` (`m[col][row]`).
    let row0 = vec3<f32>(m[0].x, m[1].x, m[2].x);
    let row2 = vec3<f32>(m[0].z, m[1].z, m[2].z);
    let inv_radius = max(length(row0), 1e-6);
    let cascade_texel_size_ws = (2.0 / inv_radius) * shadows.shadow_params.z;
    let inv_z_range = max(length(row2), 1e-6);

    var normal_offset: f32 = shadows.shadow_params.x;
    var depth_bias: f32 = shadows.shadow_params.y;
    if (shadows.shadow_params.x < 0.0) {
        let dir_l = safe_normalize_or(-frame.dir_light_dir_intensity.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let cos_theta = clamp(dot(geo_normal, dir_l), 0.0, 1.0);
        let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
        normal_offset = cascade_texel_size_ws * (0.65 + 1.5 * sin_theta);
        depth_bias = clamp(0.5 * cascade_texel_size_ws * inv_z_range, 1e-5, 1.5e-3);
    }

    let biased_world = world_pos + geo_normal * normal_offset;
    let light_clip = m * vec4<f32>(biased_world, 1.0);
    if (abs(light_clip.w) <= 1e-7) {
        return 1.0;
    }

    let ndc = light_clip.xyz / light_clip.w;
    let shadow_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (shadow_uv.x < 0.0 || shadow_uv.x > 1.0
        || shadow_uv.y < 0.0 || shadow_uv.y > 1.0
        || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }

    let depth_ref = max(ndc.z - depth_bias, 0.0);
    let texel_step = shadows.shadow_params.z;
    let layer = i32(cascade_idx);

    var lit_sum: f32 = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let tap_uv = clamp(
                shadow_uv + vec2<f32>(f32(dx), f32(dy)) * texel_step,
                vec2<f32>(0.0),
                vec2<f32>(1.0),
            );
            lit_sum = lit_sum + textureSampleCompareLevel(
                shadow_map_array,
                shadow_sampler,
                tap_uv,
                layer,
                depth_ref,
            );
        }
    }
    return lit_sum * (1.0 / 9.0);
}

fn d_ggx(n_dot_h: f32, alpha_r: f32) -> f32 {
    let a2 = alpha_r * alpha_r;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-7);
}

fn g_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    let g_v = n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
    let g_l = n_dot_l / max(n_dot_l * (1.0 - k) + k, 1e-5);
    return g_v * g_l;
}

fn f_schlick(h_dot_v: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - h_dot_v, 0.0, 1.0), 5.0);
}

fn evaluate_pbr_direct(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = safe_normalize_or(v + l, n);
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let alpha_r = roughness * roughness;
    let ndf = d_ggx(n_dot_h, alpha_r);
    let geom = g_smith(n_dot_v, n_dot_l, roughness);
    let fresnel = f_schlick(h_dot_v, f0);

    let specular = (ndf * geom * fresnel) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let k_d = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diffuse = k_d * albedo * INV_PI;
    return (diffuse + specular) * radiance * n_dot_l;
}

fn quantize_toon_band(raw_signal: f32, bands: f32) -> f32 {
    let clamped = clamp(raw_signal, 0.0, 1.0);
    if (bands < 1.5) {
        return select(0.0, 1.0, clamped > 0.001);
    }
    let scaled = min(clamped * bands, bands - 1e-4);
    return clamp(floor(scaled) / (bands - 1.0), 0.0, 1.0);
}

fn evaluate_punctual_light_radiance(
    light: GpuPunctualLight,
    world_pos: vec3<f32>,
) -> vec4<f32> {
    let to_light = light.pos_range.xyz - world_pos;
    let dist_sq = dot(to_light, to_light);
    let range = light.pos_range.w;
    if (range <= 1e-5 || dist_sq >= range * range) {
        return vec4<f32>(0.0);
    }
    let dist = sqrt(dist_sq);
    let l = to_light / max(dist, 1e-5);

    let ratio = dist / range;
    let ratio2 = ratio * ratio;
    let window = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
    var atten = (window * window) / (1.0 + dist_sq);

    if (light.spot_outer_kind.y > 0.5) {
        let spot_dir = safe_normalize_or(light.dir_inner_cos.xyz, vec3<f32>(0.0, -1.0, 0.0));
        let cos_theta = dot(-l, spot_dir);
        let outer_cos = light.spot_outer_kind.x;
        let inner_cos = max(light.dir_inner_cos.w, outer_cos + 1e-5);
        atten = atten * smoothstep(outer_cos, inner_cos, cos_theta);
    }

    let lum = light.color_intensity.w * atten;
    if (lum <= 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(light.color_intensity.rgb * lum, 1.0);
}

fn sample_rc2d_gi(clip_xy: vec2<f32>, shading_n_ws: vec3<f32>) -> vec3<f32> {
    if (rc2d.flags.x == 0u || rc2d.gi_params.x <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_view = safe_normalize_or(
        (frame.view * vec4<f32>(shading_n_ws, 0.0)).xyz,
        vec3<f32>(0.0, 0.0, 1.0),
    );
    let active_dims = vec2<f32>(f32(max(rc2d.flags.y, 1u)), f32(max(rc2d.flags.z, 1u)));
    let atlas_dims = vec2<f32>(f32(max(rc2d.flags.w, 1u)), max(rc2d.atlas_params.x, 1.0));
    let inv_atlas = rc2d.atlas_params.yz;
    let screen_uv = clamp(clip_xy * frame.viewport.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let bias_texels = clamp(rc2d.gi_params.z, 0.0, 0.35);
    // Explicit Y-flip: +n_view.y points UP in view space, which is -V in WebGPU UV space.
    let active_px = screen_uv * active_dims + vec2<f32>(n_view.x, -n_view.y) * bias_texels;
    let max_active = max(active_dims - vec2<f32>(0.5), vec2<f32>(0.5));
    let clamped_active_px = clamp(active_px, vec2<f32>(0.5), max_active);

    let probe_dims = atlas_dims * 0.5;
    let max_local = max(probe_dims - vec2<f32>(0.5), vec2<f32>(0.5));
    let local_px = clamp(clamped_active_px * 0.5, vec2<f32>(0.5), max_local);
    let z_bias = clamp(rc2d.gi_params.y, 0.1, 2.0);
    let inv_flat_gain = sqrt(1.0 + z_bias * z_bias) / z_bias;

    var gi_acc = vec3<f32>(0.0);
    for (var dir_idx: u32 = 0u; dir_idx < 4u; dir_idx = dir_idx + 1u) {
        let bx = f32(dir_idx & 1u);
        let by = f32(dir_idx >> 1u);
        let uv_i = (vec2<f32>(bx, by) * probe_dims + local_px) * inv_atlas;
        let rad_i = max(
            textureSampleLevel(rc2d_cascade0_tex, rc2d_linear_sampler, uv_i, 0.0).rgb,
            vec3<f32>(0.0),
        );
        let theta = (f32(dir_idx) + 0.5) * 1.5707963267948966;
        // Explicit Y-flip: screen UV (+V down) -> view space (+Y up).
        let dir_view = safe_normalize_or(
            vec3<f32>(cos(theta), -sin(theta), z_bias),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        let w_i = max(dot(n_view, dir_view), 0.0) * inv_flat_gain * 0.25;
        gi_acc = gi_acc + rad_i * w_i;
    }
    return gi_acc * rc2d.gi_params.x;
}

fn evaluate_gi3d_l1_channel(sh: vec4<f32>, n: vec3<f32>) -> f32 {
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

fn evaluate_gi3d_l1_sh(
    sh_r: vec4<f32>,
    sh_g: vec4<f32>,
    sh_b: vec4<f32>,
    n: vec3<f32>,
) -> vec3<f32> {
    return vec3<f32>(
        evaluate_gi3d_l1_channel(sh_r, n),
        evaluate_gi3d_l1_channel(sh_g, n),
        evaluate_gi3d_l1_channel(sh_b, n),
    );
}

fn sample_gi3d_sdf_voxel(
    slab_offset: u32,
    nx: u32,
    ny: u32,
    x: u32,
    y: u32,
    z: u32,
    max_dist_m: f32,
) -> f32 {
    let linear_idx = x + y * nx + z * nx * ny;
    let word = gi3d_sdf_slab[slab_offset + (linear_idx >> 1u)];
    let pair = unpack2x16snorm(word);
    let unit_val = select(pair.x, pair.y, (linear_idx & 1u) != 0u);
    return unit_val * max_dist_m;
}

fn eval_gi3d_instance_sdf_ws(
    inst: GpuSdfInstance,
    p_ws: vec3<f32>,
    sample_origin_ws: vec3<f32>,
    cone_r: f32,
) -> f32 {
    let wmin = inst.world_aabb_min_scale.xyz;
    let wmax = inst.world_aabb_max_flags.xyz;
    let q_aabb = max(wmin - p_ws, max(p_ws - wmax, vec3<f32>(0.0)));
    if (dot(q_aabb, q_aabb) > cone_r * cone_r) {
        return cone_r + 1.0;
    }

    let flags = inst.world_aabb_max_flags.w;
    let has_sdf = flags > 0.5;
    let is_closed = flags > 2.0;
    let min_scale = max(inst.world_aabb_min_scale.w, 1e-4);

    if (!has_sdf) {
        if (all(sample_origin_ws > wmin) && all(sample_origin_ws < wmax)) {
            return cone_r + 1.0;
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
    let outside_dist = length(p_local - clamped);
    let extent = max(lmax - lmin, vec3<f32>(1e-6));
    let dims_f = vec3<f32>(dims);
    let max_idx_f = max(dims_f - vec3<f32>(1.0), vec3<f32>(0.0));
    let u_norm = clamp((clamped - lmin) / extent, vec3<f32>(0.0), vec3<f32>(1.0));
    let g = clamp(u_norm * dims_f - vec3<f32>(0.5), vec3<f32>(0.0), max_idx_f);
    let max_u = dims - vec3<u32>(1u);
    let i0 = min(vec3<u32>(floor(g)), max_u);
    let i1 = min(i0 + vec3<u32>(1u), max_u);
    let frac = clamp(g - vec3<f32>(i0), vec3<f32>(0.0), vec3<f32>(1.0));

    let d000 = sample_gi3d_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i0.y, i0.z, max_dist);
    let d100 = sample_gi3d_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i0.y, i0.z, max_dist);
    let d010 = sample_gi3d_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i1.y, i0.z, max_dist);
    let d110 = sample_gi3d_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i1.y, i0.z, max_dist);
    let d001 = sample_gi3d_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i0.y, i1.z, max_dist);
    let d101 = sample_gi3d_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i0.y, i1.z, max_dist);
    let d011 = sample_gi3d_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i1.y, i1.z, max_dist);
    let d111 = sample_gi3d_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i1.y, i1.z, max_dist);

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

fn sample_gi3d_cone_ao(
    sample_pos: vec3<f32>,
    shading_n: vec3<f32>,
    probe_ao: f32,
) -> f32 {
    let ao_strength = clamp(gi3d.gi_params.y, 0.0, 1.0);
    if (ao_strength <= 0.0) {
        return 1.0;
    }
    let sdf_count = min(u32(max(gi3d.gi_params.z, 0.0)), 64u);
    var cone_vis: f32 = 1.0;
    if (sdf_count > 0u) {
        let cone_steps = array<f32, 3>(0.25, 0.65, 1.35);
        for (var s: u32 = 0u; s < 3u; s = s + 1u) {
            let t = cone_steps[s];
            let cone_r = 0.35 * t;
            let p = sample_pos + shading_n * t;
            var min_d: f32 = cone_r;
            for (var i: u32 = 0u; i < sdf_count; i = i + 1u) {
                let d = eval_gi3d_instance_sdf_ws(gi3d_sdf_instances[i], p, sample_pos, cone_r);
                min_d = min(min_d, d);
            }
            let step_vis = clamp(min_d / max(cone_r, 1e-4), 0.0, 1.0);
            cone_vis = min(cone_vis, step_vis);
        }
    }
    let combined_raw = clamp(min(cone_vis, mix(1.0, probe_ao, 0.35)), 0.15, 1.0);
    return mix(1.0, combined_raw, ao_strength);
}

fn sample_gi3d_lighting(
    world_pos: vec3<f32>,
    geo_n: vec3<f32>,
    shading_n: vec3<f32>,
    ambient_rad: vec3<f32>,
    gi_diffuse: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
) -> vec4<f32> {
    let bias_n = safe_normalize_or(geo_n * 0.7 + shading_n * 0.3, geo_n);
    let sample_pos = world_pos + bias_n * gi3d.grid_inv_spacing_bias.w;

    let dims = max(gi3d.flags.yzw, vec3<u32>(1u));
    let max_coord_u = dims - vec3<u32>(1u);
    let max_coord_f = vec3<f32>(max_coord_u);
    let grid_f = clamp(
        (sample_pos - gi3d.grid_origin_pad.xyz) * gi3d.grid_inv_spacing_bias.xyz,
        vec3<f32>(0.0),
        max_coord_f,
    );
    let base_i = min(vec3<u32>(floor(grid_f)), max_coord_u);
    let top_i = min(base_i + vec3<u32>(1u), max_coord_u);
    let frac = clamp(grid_f - vec3<f32>(base_i), vec3<f32>(0.0), vec3<f32>(1.0));

    var irradiance_sum = vec3<f32>(0.0);
    var refl_sum = vec3<f32>(0.0);
    var probe_ao_sum: f32 = 0.0;
    var weight_sum: f32 = 0.0;

    var fallback_irr_sum = vec3<f32>(0.0);
    var fallback_refl_sum = vec3<f32>(0.0);
    var fallback_ao_sum: f32 = 0.0;
    var fallback_w_sum: f32 = 0.0;

    for (var dz: u32 = 0u; dz < 2u; dz = dz + 1u) {
        let iz = select(base_i.z, top_i.z, dz == 1u);
        let wz = select(1.0 - frac.z, frac.z, dz == 1u);
        for (var dy: u32 = 0u; dy < 2u; dy = dy + 1u) {
            let iy = select(base_i.y, top_i.y, dy == 1u);
            let wy = select(1.0 - frac.y, frac.y, dy == 1u);
            for (var dx: u32 = 0u; dx < 2u; dx = dx + 1u) {
                let ix = select(base_i.x, top_i.x, dx == 1u);
                let wx = select(1.0 - frac.x, frac.x, dx == 1u);
                let w_tri = wx * wy * wz;

                let probe_idx = ix + iy * dims.x + iz * dims.x * dims.y;
                let probe = gi3d_probes[probe_idx];
                if (probe.pos_active.w < 0.5) {
                    continue;
                }

                let p_irr = evaluate_gi3d_l1_sh(probe.sh_r, probe.sh_g, probe.sh_b, shading_n);
                let p_refl = max(probe.reflection_ao.rgb, vec3<f32>(0.0));
                let p_ao = clamp(probe.reflection_ao.w, 0.15, 1.0);

                let w_fb = max(w_tri, 1e-3);
                fallback_irr_sum = fallback_irr_sum + p_irr * w_fb;
                fallback_refl_sum = fallback_refl_sum + p_refl * w_fb;
                fallback_ao_sum = fallback_ao_sum + p_ao * w_fb;
                fallback_w_sum = fallback_w_sum + w_fb;

                if (w_tri <= 0.0) {
                    continue;
                }

                let to_probe = probe.pos_active.xyz - world_pos;
                let dist_sq = dot(to_probe, to_probe);
                var w_normal: f32 = 1.0;
                if (dist_sq > 1e-6) {
                    let dir_to_probe = to_probe * inverseSqrt(dist_sq);
                    let vis_gate = smoothstep(-0.05, 0.25, dot(dir_to_probe, geo_n));
                    w_normal = vis_gate * vis_gate;
                }
                let w = w_tri * w_normal;
                irradiance_sum = irradiance_sum + p_irr * w;
                refl_sum = refl_sum + p_refl * w;
                probe_ao_sum = probe_ao_sum + p_ao * w;
                weight_sum = weight_sum + w;
            }
        }
    }

    var indirect_irradiance: vec3<f32>;
    var indirect_refl: vec3<f32>;
    var probe_ao: f32;
    if (weight_sum > 1e-4) {
        let inv_w = 1.0 / weight_sum;
        indirect_irradiance = irradiance_sum * inv_w;
        indirect_refl = refl_sum * inv_w;
        probe_ao = probe_ao_sum * inv_w;
    } else if (fallback_w_sum > 1e-4) {
        let inv_fb = 1.0 / fallback_w_sum;
        indirect_irradiance = fallback_irr_sum * inv_fb;
        indirect_refl = fallback_refl_sum * inv_fb;
        probe_ao = fallback_ao_sum * inv_fb;
    } else {
        indirect_irradiance = ambient_rad;
        indirect_refl = ambient_rad;
        probe_ao = 1.0;
    }

    let sdf_ao = sample_gi3d_cone_ao(sample_pos, shading_n, probe_ao);
    let gi_intensity = max(gi3d.gi_params.x, 0.0);
    let diffuse_gi = gi_diffuse * indirect_irradiance * (sdf_ao * gi_intensity);
    let spec_weight = (1.0 - roughness) * 0.22 * min(gi_intensity, 2.0) * sdf_ao;
    let specular_gi = f0 * indirect_refl * spec_weight;
    return vec4<f32>(diffuse_gi + specular_gi, sdf_ao);
}

@vertex
fn vs_forward_mesh(v: GpuVertexInput) -> MeshVaryings {
    var model_pos = vec4<f32>(v.pos, 1.0);
    var model_normal = v.normal;
    var model_tangent = v.tangent.xyz;

    // Explicit static vs skinned branch: zero-weight static meshes (`skin_flags.x == 0u`)
    // NEVER touch `v.weights` or `skinning.joints` and NEVER collapse to the origin.
    if (instance.skin_flags.x != 0u) {
        let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
        if (w_sum > 1e-6) {
            let nw = v.weights / w_sum;
            let base_offset = instance.skin_flags.y;
            let j0 = min(base_offset + v.joints.x, MAX_SKIN_JOINTS - 1u);
            let j1 = min(base_offset + v.joints.y, MAX_SKIN_JOINTS - 1u);
            let j2 = min(base_offset + v.joints.z, MAX_SKIN_JOINTS - 1u);
            let j3 = min(base_offset + v.joints.w, MAX_SKIN_JOINTS - 1u);

            let skin_mat = skinning.joints[j0] * nw.x
                + skinning.joints[j1] * nw.y
                + skinning.joints[j2] * nw.z
                + skinning.joints[j3] * nw.w;
            let skin_m3 = mat3x3<f32>(skin_mat[0].xyz, skin_mat[1].xyz, skin_mat[2].xyz);
            model_pos = skin_mat * model_pos;
            model_normal = skin_m3 * model_normal;
            model_tangent = skin_m3 * model_tangent;
        }
    }

    let world_pos4 = instance.model * model_pos;
    let normal_mat = tethys_instance_normal_mat(instance);
    let model_m3 = mat3x3<f32>(
        instance.model[0].xyz,
        instance.model[1].xyz,
        instance.model[2].xyz,
    );

    let geo_n = safe_normalize_or(normal_mat * model_normal, vec3<f32>(0.0, 1.0, 0.0));
    let raw_t = safe_normalize_or(model_m3 * model_tangent, vec3<f32>(1.0, 0.0, 0.0));
    let ortho_t = tethys_reorthogonalize_tangent(geo_n, raw_t);
    let handedness = select(1.0, -1.0, (v.tangent.w * instance.normal_mat_col0.w) < 0.0);

    var out: MeshVaryings;
    out.clip_pos = frame.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.geo_normal_ws = geo_n;
    out.tangent_ws = vec4<f32>(ortho_t, handedness);
    out.uv = v.uv0;
    return out;
}

fn shade_mesh_surface(
    in: MeshVaryings,
    front_facing: bool,
    albedo: vec4<f32>,
    normal_sample: vec3<f32>,
    emissive_sample: vec3<f32>,
) -> vec4<f32> {
    let debug_view = frame.debug_flags.x;
    if (debug_view == DEBUG_VIEW_ALBEDO) {
        return vec4<f32>(albedo.rgb, clamp(albedo.a, 0.0, 1.0));
    }

    let base_geo_n = safe_normalize_or(in.geo_normal_ws, vec3<f32>(0.0, 1.0, 0.0));
    let base_t = tethys_reorthogonalize_tangent(
        base_geo_n,
        safe_normalize_or(in.tangent_ws.xyz, vec3<f32>(1.0, 0.0, 0.0)),
    );
    let base_b = cross(base_geo_n, base_t) * in.tangent_ws.w;
    let face_sign = select(-1.0, 1.0, front_facing);
    let geo_n = base_geo_n * face_sign;

    let n_ts = decode_tangent_normal(normal_sample);
    let shading_n = safe_normalize_or(
        base_t * n_ts.x + base_b * n_ts.y + geo_n * n_ts.z,
        geo_n,
    );
    if (debug_view == DEBUG_VIEW_NORMALS) {
        return vec4<f32>(shading_n * 0.5 + vec3<f32>(0.5), 1.0);
    }

    let view_pos = (frame.view * vec4<f32>(in.world_pos, 1.0)).xyz;
    let view_depth = -view_pos.z;
    if (debug_view == DEBUG_VIEW_DEPTH) {
        let near_z = frame.z_params.x;
        let far_z = frame.z_params.y;
        let t = clamp((view_depth - near_z) / max(far_z - near_z, 1e-5), 0.0, 1.0);
        let vis = 1.0 - t;
        return vec4<f32>(vis, vis, vis, 1.0);
    }

    let is_ortho = frame.camera_right.w > 0.5;
    var view_dir: vec3<f32>;
    if (is_ortho) {
        view_dir = safe_normalize_or(
            vec3<f32>(frame.view[0][2], frame.view[1][2], frame.view[2][2]),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    } else {
        view_dir = safe_normalize_or(
            frame.camera_pos.xyz - in.world_pos,
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }

    let receive_shadows = (instance.skin_flags.w != 0u) && (material.toon_shadow_tint.w > 0.5);
    var dir_shadow: f32 = 1.0;
    // Stale persistent buffer guard: skip CSM shadow lookup when `directional_shadow_enabled == 0u`.
    if (frame.flags.y != 0u && receive_shadows) {
        dir_shadow = sample_directional_csm_shadow(in.world_pos, geo_n, view_depth);
    }

    let metallic = clamp(material.pbr_params.x, 0.0, 1.0);
    let roughness = clamp(material.pbr_params.y, 0.04, 1.0);
    let is_toon = material.pbr_params.w >= 0.5;
    let f0 = mix(vec3<f32>(0.04), albedo.rgb, metallic);

    let gi_diffuse = albedo.rgb * (1.0 - metallic);
    let ambient_rad = frame.ambient_color_intensity.rgb * frame.ambient_color_intensity.w;
    var base_ambient = ambient_rad * albedo.rgb;
    var gi3d_lighting = vec3<f32>(0.0);
    if (gi3d.flags.x != 0u) {
        let gi3d_eval = sample_gi3d_lighting(
            in.world_pos,
            geo_n,
            shading_n,
            ambient_rad,
            gi_diffuse,
            roughness,
            f0,
        );
        let flat_ambient_keep = 1.0 - clamp(gi3d.gi_params.x, 0.0, 1.0);
        base_ambient = base_ambient * flat_ambient_keep * gi3d_eval.w;
        gi3d_lighting = gi3d_eval.xyz;
    }
    var total_lighting = base_ambient + gi3d_lighting;

    let dir_enabled = frame.dir_light_color_enabled.w > 0.5 && frame.dir_light_dir_intensity.w > 0.0;
    let dir_l = safe_normalize_or(-frame.dir_light_dir_intensity.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let dir_color = frame.dir_light_color_enabled.rgb * frame.dir_light_dir_intensity.w;

    let bands = max(material.toon_params.x, 1.0);
    let specular_step = clamp(material.toon_params.y, 0.0, 1.0);
    let rim_strength = max(material.toon_params.z, 0.0);
    let shadow_tint = material.toon_shadow_tint.rgb;
    let rim_color = material.toon_rim_color.rgb;

    if (dir_enabled) {
        if (is_toon) {
            let raw_ndl = max(dot(shading_n, dir_l), 0.0) * dir_shadow;
            let band = quantize_toon_band(raw_ndl, bands);
            let toon_diff = mix(albedo.rgb * shadow_tint, albedo.rgb, band) * dir_color;

            let h = safe_normalize_or(view_dir + dir_l, shading_n);
            let spec_pow = pow(max(dot(shading_n, h), 0.0), mix(64.0, 8.0, roughness));
            let spec_on = spec_pow >= specular_step
                && dir_shadow > 0.5
                && dot(shading_n, dir_l) > 0.0
                && specular_step < 1.0;
            let spec_tint = mix(vec3<f32>(0.35), albedo.rgb, metallic);
            let toon_spec = select(vec3<f32>(0.0), spec_tint * dir_color * (1.0 - 0.5 * roughness), spec_on);
            total_lighting = total_lighting + toon_diff + toon_spec;
        } else {
            total_lighting = total_lighting + evaluate_pbr_direct(
                shading_n,
                view_dir,
                dir_l,
                dir_color * dir_shadow,
                albedo.rgb,
                metallic,
                roughness,
                f0,
            );
        }
    }

    // Stale persistent buffer guard: skip cluster evaluation when `punctual_light_count == 0u`
    // so culled `cluster_light_cull_pass` frames never read stale `N-1` light indices or counts.
    let punctual_light_count = frame.flags.x;
    if (punctual_light_count > 0u) {
        let screen_uv = clamp(
            in.clip_pos.xy * frame.viewport.zw,
            vec2<f32>(0.0),
            vec2<f32>(0.999999),
        );
        let cx = min(u32(floor(screen_uv.x * f32(CLUSTER_GRID_X))), CLUSTER_GRID_X - 1u);
        let cy = min(u32(floor(screen_uv.y * f32(CLUSTER_GRID_Y))), CLUSTER_GRID_Y - 1u);
        let cz = tethys_cluster_z_slice(view_depth, frame.z_params, is_ortho);
        let cluster_idx = tethys_cluster_linear_index(cx, cy, cz);

        let c_meta = cluster_meta[cluster_idx];
        let count = min(c_meta.count, MAX_LIGHTS_PER_CLUSTER);
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let light_idx = cluster_light_indices[c_meta.offset + i];
            if (light_idx < punctual_light_count) {
                let light = punctual_lights[light_idx];
                let eval = evaluate_punctual_light_radiance(light, in.world_pos);
                if (eval.w > 0.0) {
                    let l_vec = safe_normalize_or(light.pos_range.xyz - in.world_pos, shading_n);
                    if (is_toon) {
                        let p_ndl = max(dot(shading_n, l_vec), 0.0);
                        let p_band = quantize_toon_band(p_ndl, bands);
                        let p_h = safe_normalize_or(view_dir + l_vec, shading_n);
                        let p_spec_pow = pow(max(dot(shading_n, p_h), 0.0), mix(64.0, 8.0, roughness));
                        let p_spec = select(0.0, 0.25, p_spec_pow >= specular_step && p_ndl > 0.0 && specular_step < 1.0);
                        total_lighting = total_lighting + (albedo.rgb * p_band + vec3<f32>(p_spec)) * eval.rgb;
                    } else {
                        total_lighting = total_lighting + evaluate_pbr_direct(
                            shading_n,
                            view_dir,
                            l_vec,
                            eval.rgb,
                            albedo.rgb,
                            metallic,
                            roughness,
                            f0,
                        );
                    }
                }
            }
        }
    }

    if (is_toon && rim_strength > 0.0) {
        let fresnel_rim = pow(clamp(1.0 - max(dot(shading_n, view_dir), 0.0), 0.0, 1.0), 3.0);
        let rim_factor = smoothstep(0.35, 0.5, fresnel_rim);
        total_lighting = total_lighting + rim_color * (rim_strength * rim_factor);
    }

    let rc2d_gi = sample_rc2d_gi(in.clip_pos.xy, shading_n);
    total_lighting = total_lighting + gi_diffuse * rc2d_gi;

    let emissive = material.emissive_color_pad.rgb * emissive_sample;
    var final_hdr = total_lighting + emissive;
    if (debug_view == DEBUG_VIEW_GI_PROBES) {
        final_hdr = final_hdr * 0.55;
    }
    return vec4<f32>(final_hdr, clamp(albedo.a, 0.0, 1.0));
}

@fragment
fn fs_forward_mesh(
    in: MeshVaryings,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    let mip_lod_bias = clamp(bitcast<f32>(frame.debug_flags.y), -2.0, 0.0);
    let albedo_tex = textureSampleBias(material_albedo_tex, material_sampler, in.uv, mip_lod_bias);
    let normal_tex = textureSampleBias(material_normal_tex, material_sampler, in.uv, mip_lod_bias).rgb;
    let emissive_tex = textureSampleBias(material_emissive_tex, material_sampler, in.uv, mip_lod_bias).rgb;
    let albedo = albedo_tex * material.albedo_color;
    return shade_mesh_surface(in, front_facing, albedo, normal_tex, emissive_tex);
}

@fragment
fn fs_forward_mesh_mask(
    in: MeshVaryings,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    // Sample all mipmapped 2D material textures in 100% uniform control flow BEFORE `discard`.
    let mip_lod_bias = clamp(bitcast<f32>(frame.debug_flags.y), -2.0, 0.0);
    let albedo_tex = textureSampleBias(material_albedo_tex, material_sampler, in.uv, mip_lod_bias);
    let normal_tex = textureSampleBias(material_normal_tex, material_sampler, in.uv, mip_lod_bias).rgb;
    let emissive_tex = textureSampleBias(material_emissive_tex, material_sampler, in.uv, mip_lod_bias).rgb;
    let albedo = albedo_tex * material.albedo_color;
    if (albedo.a < material.pbr_params.z) {
        discard;
    }
    return shade_mesh_surface(in, front_facing, albedo, normal_tex, emissive_tex);
}
