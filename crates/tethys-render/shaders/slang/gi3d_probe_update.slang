// Canonical Slang-Core 3D SDF + L1 Spherical Harmonics Probe Update Compute Shader
// (`gi3d_probe_update.slang`).
//
// Features:
//   - Cooperative workgroup `groupshared` spatial AABB culling of `GpuSdfInstance`s against the
//     workgroup's active probe bounding box expanded by `max_trace_distance_m` (deterministic
//     ascending compaction up to 64 active occluders per workgroup).
//   - Exact packed `array<uint>` `snorm16` trilinear SDF sampling matching
//     `tethys_assets::CookedMeshSdf::sample_trilinear` with conservative exterior quadrature
//     `sqrt(outside^2 + max(inside, 0)^2)`, open-mesh half-voxel shell thickness, and non-uniform
//     scale Lipschitz safety (`* min_axis_scale`).
//   - Hollow-bounds `fast_preview` AABB fallback guard: unbaked instances (`has_sdf == false`)
//     whose world AABB strictly encloses the ray origin are skipped so hollow rooms/archways never
//     black out interior probes.
//   - Direct-to-indirect surface hit shading (directional + punctual lights with SDF shadow rays,
//     Lambertian albedo/PI, emissive, and subtle sky bounce) projected into L1 Spherical Harmonics
//     with temporal hysteresis blending (`alpha == 1.0` overwrites stale history cleanly).
//
// Strictly WebGPU Core (`naga::valid::Capabilities::empty()`) portable.

static const float PI = 3.141592653589793;
static const float INV_PI = 0.3183098861837907;
static const float GOLDEN_ANGLE = 2.399963229728653;
static const uint MAX_WG_CULLED_SDFS = 64u;
static const uint MAX_GI_PUNCTUAL_LIGHTS = 128u;
static const float HIT_EPSILON_M = 0.015;
static const float SELF_CLEARANCE_M = 0.04;

struct Gi3dUpdateUniform {
    uint4 grid_dims_count;         // [nx, ny, nz, probe_count]
    uint4 counts_limits;           // [sdf_instance_count, punctual_light_count, rays_per_probe, sdf_step_limit]
    uint4 frame_flags;             // [frame_index, has_prev_history (0 | 1), 0, 0]
    float4 trace_params;           // [max_trace_distance_m, hysteresis_alpha, probe_clearance_m, 0.0]
    float4 dir_light_dir_enabled;  // [dir.x, dir.y, dir.z, enabled (0.0 | 1.0)]
    float4 dir_light_radiance_pad; // [rad.r, rad.g, rad.b, 0.0]
    float4 ambient_color_intensity;// [amb.r, amb.g, amb.b, amb_intensity]
};

struct GpuSdfInstance {
    float4x4 world_to_local;
    float4 world_aabb_min_scale;      // [min.x, min.y, min.z, min_axis_scale]
    float4 world_aabb_max_flags;      // [max.x, max.y, max.z, flags (0=no_sdf, 1=open_sdf, 3=closed_sdf)]
    float4 local_bounds_min_max_dist; // [lmin.x, lmin.y, lmin.z, max_distance_m]
    float4 local_bounds_max_pad;      // [lmax.x, lmax.y, lmax.z, 0.0]
    uint4 sdf_dims_offset;            // [nx, ny, nz, slab_offset_u32]
    float4 albedo_metallic;           // [r, g, b, metallic]
    float4 emissive_pad;              // [r, g, b, 0.0]
};

struct GpuPunctualLight {
    float4 pos_range;
    float4 color_intensity;
    float4 dir_inner_cos;
    float4 spot_outer_kind;
};

struct GpuGi3dProbe {
    float4 pos_active;
    float4 sh_r;
    float4 sh_g;
    float4 sh_b;
    float4 reflection_ao;
};

[[vk::binding(0, 0)]] ConstantBuffer<Gi3dUpdateUniform> params;
[[vk::binding(1, 0)]] StructuredBuffer<GpuSdfInstance> sdf_instances;
[[vk::binding(2, 0)]] StructuredBuffer<uint> sdf_slab;
[[vk::binding(3, 0)]] StructuredBuffer<GpuPunctualLight> punctual_lights;
[[vk::binding(4, 0)]] StructuredBuffer<GpuGi3dProbe> prev_probes;
[[vk::binding(5, 0)]] RWStructuredBuffer<GpuGi3dProbe> out_probes;

groupshared float3 wg_probe_pos[64];
groupshared uint wg_slot_flag[64];
groupshared uint wg_culled_ids[64];
groupshared float wg_culled_dist2[64];
groupshared uint wg_culled_count;
groupshared uint wg_any_active;
groupshared float3 wg_cull_bmin;
groupshared float3 wg_cull_bmax;

float sanitize_hdr_channel(float v) {
    return (v > 0.0 && v < 65504.0) ? v : ((v >= 65504.0) ? 65504.0 : 0.0);
}

float3 sanitize_hdr3(float3 rgb) {
    return float3(
        sanitize_hdr_channel(rgb.r),
        sanitize_hdr_channel(rgb.g),
        sanitize_hdr_channel(rgb.b)
    );
}

float3 safe_normalize_or(float3 v, float3 fallback) {
    float len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * rsqrt(len_sq);
    }
    return fallback;
}

float unpack_snorm16_half(uint word, uint is_hi) {
    uint raw16 = (is_hi != 0u) ? (word >> 16u) : (word & 0xFFFFu);
    int signed16 = (raw16 >= 0x8000u) ? (int(raw16) - 65536) : int(raw16);
    return clamp(float(signed16) / 32767.0, -1.0, 1.0);
}

float sample_sdf_voxel(
    uint slab_offset,
    uint nx,
    uint ny,
    uint x,
    uint y,
    uint z,
    float max_dist_m
) {
    uint linear_idx = x + y * nx + z * nx * ny;
    uint word = sdf_slab[slab_offset + (linear_idx >> 1u)];
    return unpack_snorm16_half(word, linear_idx & 1u) * max_dist_m;
}

float eval_instance_sdf_ws(GpuSdfInstance inst, float3 p_ws, float3 ray_origin_ws) {
    float flags = inst.world_aabb_max_flags.w;
    bool has_sdf = flags > 0.5;
    bool is_closed = flags > 2.0;
    float min_scale = max(inst.world_aabb_min_scale.w, 1e-4);

    if (!has_sdf) {
        float3 wmin = inst.world_aabb_min_scale.xyz;
        float3 wmax = inst.world_aabb_max_flags.xyz;
        if (all(ray_origin_ws > wmin) && all(ray_origin_ws < wmax)) {
            return 1e6;
        }
        float3 p_local_box = mul(inst.world_to_local, float4(p_ws, 1.0)).xyz;
        float3 lmin_b = inst.local_bounds_min_max_dist.xyz;
        float3 lmax_b = inst.local_bounds_max_pad.xyz;
        float3 center = 0.5 * (lmin_b + lmax_b);
        float3 half_ext = max(0.5 * (lmax_b - lmin_b), float3(1e-4, 1e-4, 1e-4));
        float3 q = abs(p_local_box - center) - half_ext;
        float box_local = length(max(q, float3(0.0, 0.0, 0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
        return box_local * min_scale;
    }

    float3 p_local = mul(inst.world_to_local, float4(p_ws, 1.0)).xyz;
    float3 lmin = inst.local_bounds_min_max_dist.xyz;
    float max_dist = inst.local_bounds_min_max_dist.w;
    float3 lmax = inst.local_bounds_max_pad.xyz;
    uint3 dims = max(inst.sdf_dims_offset.xyz, uint3(1u, 1u, 1u));
    uint slab_offset = inst.sdf_dims_offset.w;

    float3 clamped = clamp(p_local, lmin, lmax);
    float3 diff_out = p_local - clamped;
    float outside_dist = length(diff_out);

    float3 extent = max(lmax - lmin, float3(1e-6, 1e-6, 1e-6));
    float3 dims_f = float3(float(dims.x), float(dims.y), float(dims.z));
    float3 max_idx_f = max(dims_f - float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0));
    float3 u_norm = clamp((clamped - lmin) / extent, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 g = clamp(u_norm * dims_f - float3(0.5, 0.5, 0.5), float3(0.0, 0.0, 0.0), max_idx_f);
    uint3 max_u = dims - uint3(1u, 1u, 1u);
    uint3 i0 = min(uint3(floor(g)), max_u);
    uint3 i1 = min(i0 + uint3(1u, 1u, 1u), max_u);
    float3 frac = clamp(g - float3(float(i0.x), float(i0.y), float(i0.z)), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    float d000 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i0.y, i0.z, max_dist);
    float d100 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i0.y, i0.z, max_dist);
    float d010 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i1.y, i0.z, max_dist);
    float d110 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i1.y, i0.z, max_dist);
    float d001 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i0.y, i1.z, max_dist);
    float d101 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i0.y, i1.z, max_dist);
    float d011 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i0.x, i1.y, i1.z, max_dist);
    float d111 = sample_sdf_voxel(slab_offset, dims.x, dims.y, i1.x, i1.y, i1.z, max_dist);

    float c00 = lerp(d000, d100, frac.x);
    float c10 = lerp(d010, d110, frac.x);
    float c01 = lerp(d001, d101, frac.x);
    float c11 = lerp(d011, d111, frac.x);
    float c0 = lerp(c00, c10, frac.y);
    float c1 = lerp(c01, c11, frac.y);
    float inside_dist = lerp(c0, c1, frac.z);

    float local_dist = inside_dist;
    if (outside_dist > 0.0) {
        float inner = max(inside_dist, 0.0);
        local_dist = sqrt(outside_dist * outside_dist + inner * inner);
    }
    if (!is_closed) {
        float3 voxel_size = extent / dims_f;
        float min_voxel = min(voxel_size.x, min(voxel_size.y, voxel_size.z));
        local_dist = local_dist - 0.5 * min_voxel;
    }
    return local_dist * min_scale;
}

float trace_shadow_visibility(
    float3 shadow_origin,
    float3 shadow_dir,
    float max_dist,
    uint culled_count
) {
    if (culled_count == 0u || max_dist <= SELF_CLEARANCE_M) {
        return 1.0;
    }
    float t = SELF_CLEARANCE_M;
    for (uint step = 0u; step < 12u; step = step + 1u) {
        if (t >= max_dist) {
            return 1.0;
        }
        float3 p = shadow_origin + shadow_dir * t;
        float min_d = 1e6;
        for (uint k = 0u; k < culled_count; k = k + 1u) {
            uint inst_id = wg_culled_ids[k];
            float d = eval_instance_sdf_ws(sdf_instances[inst_id], p, shadow_origin);
            min_d = min(min_d, d);
        }
        if (min_d <= HIT_EPSILON_M) {
            return 0.0;
        }
        t = t + max(min_d, 0.02);
    }
    return 1.0;
}

float3 evaluate_punctual_direct_at_hit(
    GpuPunctualLight light,
    float3 hit_pos,
    float3 hit_n,
    float3 shadow_origin,
    uint culled_count
) {
    float3 to_light = light.pos_range.xyz - hit_pos;
    float dist_sq = dot(to_light, to_light);
    float range = light.pos_range.w;
    if (range <= 1e-5 || dist_sq >= range * range) {
        return float3(0.0, 0.0, 0.0);
    }
    float dist = sqrt(dist_sq);
    float3 l_dir = to_light / max(dist, 1e-5);
    float ndl = max(dot(hit_n, l_dir), 0.0);
    if (ndl <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }

    float ratio = dist / range;
    float ratio2 = ratio * ratio;
    float window = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
    float atten = (window * window) / (1.0 + dist_sq);

    if (light.spot_outer_kind.y > 0.5) {
        float3 spot_dir = safe_normalize_or(light.dir_inner_cos.xyz, float3(0.0, -1.0, 0.0));
        float cos_theta = dot(-l_dir, spot_dir);
        float outer_cos = light.spot_outer_kind.x;
        float inner_cos = max(light.dir_inner_cos.w, outer_cos + 1e-5);
        atten = atten * smoothstep(outer_cos, inner_cos, cos_theta);
    }

    float lum = light.color_intensity.w * atten * ndl;
    if (lum <= 1e-4) {
        return float3(0.0, 0.0, 0.0);
    }

    float3 shadow_to_light = light.pos_range.xyz - shadow_origin;
    float shadow_dist = length(shadow_to_light);
    float3 shadow_dir = shadow_to_light / max(shadow_dist, 1e-5);
    float vis = trace_shadow_visibility(
        shadow_origin,
        shadow_dir,
        max(shadow_dist - 0.05, 0.0),
        culled_count
    );
    return light.color_intensity.rgb * (lum * vis);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_gi3d_probe_update(uint3 gid : SV_DispatchThreadID, uint local_idx : SV_GroupIndex) {
    uint probe_count = params.grid_dims_count.w;
    uint sdf_count = params.counts_limits.x;
    uint punctual_count = min(params.counts_limits.y, MAX_GI_PUNCTUAL_LIGHTS);
    uint rays_per_probe = clamp(params.counts_limits.z, 8u, 64u);
    uint sdf_step_limit = clamp(params.counts_limits.w, 4u, 32u);
    float max_trace_dist = max(params.trace_params.x, 0.5);
    float hysteresis_alpha = clamp(params.trace_params.y, 0.0, 1.0);

    uint probe_idx = gid.x;
    GpuGi3dProbe prev_probe;
    prev_probe.pos_active = float4(0.0, 0.0, 0.0, 0.0);
    prev_probe.sh_r = float4(0.0, 0.0, 0.0, 0.0);
    prev_probe.sh_g = float4(0.0, 0.0, 0.0, 0.0);
    prev_probe.sh_b = float4(0.0, 0.0, 0.0, 0.0);
    prev_probe.reflection_ao = float4(0.0, 0.0, 0.0, 1.0);

    bool in_range = probe_idx < probe_count;
    if (in_range) {
        prev_probe = prev_probes[probe_idx];
    }
    bool is_active = in_range && (prev_probe.pos_active.w > 0.5);

    // 1. Cooperative workgroup active-probe bounding box reduction.
    wg_probe_pos[local_idx] = prev_probe.pos_active.xyz;
    wg_slot_flag[local_idx] = is_active ? 1u : 0u;
    if (local_idx == 0u) {
        wg_culled_count = 0u;
        wg_any_active = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (local_idx == 0u) {
        float3 bmin = float3(1e30, 1e30, 1e30);
        float3 bmax = float3(-1e30, -1e30, -1e30);
        uint any_act = 0u;
        for (uint i = 0u; i < 64u; i = i + 1u) {
            if (wg_slot_flag[i] != 0u) {
                float3 p = wg_probe_pos[i];
                bmin = min(bmin, p);
                bmax = max(bmax, p);
                any_act = 1u;
            }
        }
        float3 expand = float3(max_trace_dist, max_trace_dist, max_trace_dist);
        wg_cull_bmin = bmin - expand;
        wg_cull_bmax = bmax + expand;
        wg_any_active = any_act;
    }
    GroupMemoryBarrierWithGroupSync();

    // 2. Cooperative deterministic workgroup spatial AABB culling of all `sdf_instances`.
    for (uint base = 0u; base < sdf_count; base = base + 64u) {
        uint inst_idx = base + local_idx;
        uint overlaps = 0u;
        if (wg_any_active != 0u && inst_idx < sdf_count) {
            GpuSdfInstance cand = sdf_instances[inst_idx];
            float3 imin = cand.world_aabb_min_scale.xyz;
            float3 imax = cand.world_aabb_max_flags.xyz;
            if (all(imax >= wg_cull_bmin) && all(imin <= wg_cull_bmax)) {
                overlaps = 1u;
            }
        }
        wg_slot_flag[local_idx] = overlaps;
        GroupMemoryBarrierWithGroupSync();

        if (local_idx == 0u) {
            float3 wg_center = 0.5 * (wg_cull_bmin + wg_cull_bmax);
            for (uint k = 0u; k < 64u; k = k + 1u) {
                if (wg_slot_flag[k] != 0u) {
                    uint idx = base + k;
                    GpuSdfInstance cand = sdf_instances[idx];
                    float3 imin = cand.world_aabb_min_scale.xyz;
                    float3 imax = cand.world_aabb_max_flags.xyz;
                    float3 q = max(imin - wg_center, max(wg_center - imax, float3(0.0, 0.0, 0.0)));
                    float d2 = dot(q, q);
                    if (wg_culled_count < MAX_WG_CULLED_SDFS) {
                        wg_culled_ids[wg_culled_count] = idx;
                        wg_culled_dist2[wg_culled_count] = d2;
                        wg_culled_count = wg_culled_count + 1u;
                    } else {
                        uint worst_slot = 0u;
                        float worst_d2 = wg_culled_dist2[0u];
                        for (uint s = 1u; s < MAX_WG_CULLED_SDFS; s = s + 1u) {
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
        GroupMemoryBarrierWithGroupSync();
    }

    if (!in_range) {
        return;
    }
    if (!is_active) {
        GpuGi3dProbe inactive_out;
        inactive_out.pos_active = float4(prev_probe.pos_active.xyz, 0.0);
        inactive_out.sh_r = float4(0.0, 0.0, 0.0, 0.0);
        inactive_out.sh_g = float4(0.0, 0.0, 0.0, 0.0);
        inactive_out.sh_b = float4(0.0, 0.0, 0.0, 0.0);
        inactive_out.reflection_ao = float4(0.0, 0.0, 0.0, 0.0);
        out_probes[probe_idx] = inactive_out;
        return;
    }

    uint culled_count = min(wg_culled_count, MAX_WG_CULLED_SDFS);
    float3 probe_pos = prev_probe.pos_active.xyz;
    float3 sky_base = params.ambient_color_intensity.rgb * max(params.ambient_color_intensity.w, 0.0);
    bool dir_enabled = params.dir_light_dir_enabled.w > 0.5;
    float3 dir_to_sun = safe_normalize_or(-params.dir_light_dir_enabled.xyz, float3(0.0, 1.0, 0.0));
    float3 dir_radiance = params.dir_light_radiance_pad.rgb;

    float phi_jitter = (hysteresis_alpha >= 0.999)
        ? 0.0
        : (float(params.frame_flags.x & 63u) * GOLDEN_ANGLE);
    float ao_norm_dist = max(min(max_trace_dist * 0.35, 2.5), 0.25);

    float4 acc_sh_r = float4(0.0, 0.0, 0.0, 0.0);
    float4 acc_sh_g = float4(0.0, 0.0, 0.0, 0.0);
    float4 acc_sh_b = float4(0.0, 0.0, 0.0, 0.0);
    float3 acc_refl = float3(0.0, 0.0, 0.0);
    float acc_ao = 0.0;

    float rays_f = float(rays_per_probe);
    for (uint r = 0u; r < rays_per_probe; r = r + 1u) {
        float z_cos = 1.0 - (2.0 * (float(r) + 0.5)) / rays_f;
        float r_sin = sqrt(max(1.0 - z_cos * z_cos, 0.0));
        float phi = float(r) * GOLDEN_ANGLE + phi_jitter;
        float3 ray_dir = float3(r_sin * cos(phi), z_cos, r_sin * sin(phi));

        float t = SELF_CLEARANCE_M;
        bool did_hit = false;
        uint hit_inst_id = 0u;
        float hit_t = max_trace_dist;

        for (uint step = 0u; step < sdf_step_limit; step = step + 1u) {
            if (t >= max_trace_dist || culled_count == 0u) {
                break;
            }
            float3 sample_p = probe_pos + ray_dir * t;
            float closest_d = 1e6;
            uint closest_id = 0u;
            for (uint k = 0u; k < culled_count; k = k + 1u) {
                uint cand_id = wg_culled_ids[k];
                float d = eval_instance_sdf_ws(sdf_instances[cand_id], sample_p, probe_pos);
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

        float3 ray_radiance;
        float ray_ao;
        if (did_hit) {
            GpuSdfInstance hit_inst = sdf_instances[hit_inst_id];
            float3 hit_pos = probe_pos + ray_dir * hit_t;
            float e = 0.025;
            float3 grad =
                  float3( 1.0, -1.0, -1.0) * eval_instance_sdf_ws(hit_inst, hit_pos + float3( e, -e, -e), probe_pos)
                + float3(-1.0, -1.0,  1.0) * eval_instance_sdf_ws(hit_inst, hit_pos + float3(-e, -e,  e), probe_pos)
                + float3(-1.0,  1.0, -1.0) * eval_instance_sdf_ws(hit_inst, hit_pos + float3(-e,  e, -e), probe_pos)
                + float3( 1.0,  1.0,  1.0) * eval_instance_sdf_ws(hit_inst, hit_pos + float3( e,  e,  e), probe_pos);
            float3 hit_n = safe_normalize_or(grad, -ray_dir);
            if (dot(hit_n, -ray_dir) < 0.0) {
                hit_n = -hit_n;
            }

            float3 shadow_origin = hit_pos + hit_n * 0.05;
            float3 direct_irradiance = float3(0.0, 0.0, 0.0);

            if (dir_enabled) {
                float ndl = max(dot(hit_n, dir_to_sun), 0.0);
                if (ndl > 0.0) {
                    float sun_vis = trace_shadow_visibility(
                        shadow_origin,
                        dir_to_sun,
                        max_trace_dist,
                        culled_count
                    );
                    direct_irradiance = direct_irradiance + dir_radiance * (ndl * sun_vis);
                }
            }

            for (uint li = 0u; li < punctual_count; li = li + 1u) {
                direct_irradiance = direct_irradiance + evaluate_punctual_direct_at_hit(
                    punctual_lights[li],
                    hit_pos,
                    hit_n,
                    shadow_origin,
                    culled_count
                );
            }

            float metallic = clamp(hit_inst.albedo_metallic.w, 0.0, 1.0);
            float3 diffuse_albedo = clamp(hit_inst.albedo_metallic.rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)) * (1.0 - metallic);
            float sky_hemi = 0.5 + 0.5 * hit_n.y;
            float3 sky_bounce = sky_base * (0.25 * sky_hemi) * diffuse_albedo;

            ray_radiance = sanitize_hdr3(
                diffuse_albedo * (direct_irradiance * INV_PI)
                + hit_inst.emissive_pad.rgb
                + sky_bounce
            );
            ray_ao = clamp(hit_t / ao_norm_dist, 0.0, 1.0);
        } else {
            float sky_grad = lerp(0.75, 1.15, clamp(0.5 + 0.5 * ray_dir.y, 0.0, 1.0));
            ray_radiance = sanitize_hdr3(sky_base * sky_grad);
            ray_ao = 1.0;
        }

        float4 sh_basis = float4(1.0, ray_dir.x, ray_dir.y, ray_dir.z);
        acc_sh_r = acc_sh_r + sh_basis * ray_radiance.r;
        acc_sh_g = acc_sh_g + sh_basis * ray_radiance.g;
        acc_sh_b = acc_sh_b + sh_basis * ray_radiance.b;
        acc_refl = acc_refl + ray_radiance;
        acc_ao = acc_ao + ray_ao;
    }

    float inv_rays = 1.0 / rays_f;
    float4 curr_sh_r = acc_sh_r * inv_rays;
    float4 curr_sh_g = acc_sh_g * inv_rays;
    float4 curr_sh_b = acc_sh_b * inv_rays;
    float4 curr_refl_ao = float4(sanitize_hdr3(acc_refl * inv_rays), clamp(acc_ao * inv_rays, 0.0, 1.0));

    bool use_history = (params.frame_flags.y != 0u) && (hysteresis_alpha < 0.9999);
    GpuGi3dProbe out_p;
    out_p.pos_active = float4(probe_pos, 1.0);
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
