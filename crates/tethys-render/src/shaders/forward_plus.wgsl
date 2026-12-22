// Unified Clustered Forward+ 3D Mesh Shader (`forward_plus.wgsl`).
//
// Prepended at shader-module creation time with:
//   - `SHARED_ABI_WGSL`
//   - `GROUP0_FRAME_LIGHTING_WGSL` (`@group(0)` frame, shadows, punctual lights, clusters, D2Array CSM)
//   - `GROUP1_MATERIAL_WGSL` (`@group(1)` MaterialUniform + albedo/normal/emissive textures + sampler)
//   - `GROUP2_MESH_INSTANCE_WGSL` (`@group(2)` dynamic MeshInstanceUniform + SkinningPaletteUniform)
//   - `GROUP3_RC2D_SAMPLE_WGSL` (`@group(3)` internal Radiance Cascades 2D Cascade-0 GI sampler)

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

    let ambient_rad = frame.ambient_color_intensity.rgb * frame.ambient_color_intensity.w;
    var total_lighting = ambient_rad * albedo.rgb;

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
    let gi_diffuse = albedo.rgb * (1.0 - metallic);
    total_lighting = total_lighting + gi_diffuse * rc2d_gi;

    let emissive = material.emissive_color_pad.rgb * emissive_sample;
    return vec4<f32>(total_lighting + emissive, clamp(albedo.a, 0.0, 1.0));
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
