// Clustered Forward+ 16 x 9 x 24 light culling compute shader.
//
// Prepended at shader module creation with `SHARED_ABI_WGSL` and `GROUP0_CLUSTER_CULL_WGSL`
// from `crate::pipeline::uniforms` so every constant, struct, Z-slice formula, and
// `@group(0)` binding matches `SharedPipelineLayouts::cluster_cull_layout` verbatim.

const FRAC_1_SQRT_2: f32 = 0.7071067811865476;

struct ClusterAabb {
    min_pt: vec3<f32>,
    max_pt: vec3<f32>,
};

fn unproject_ndc_to_view(ndc_xy: vec2<f32>, inv_proj: mat4x4<f32>) -> vec3<f32> {
    let clip = vec4<f32>(ndc_xy.x, ndc_xy.y, 0.0, 1.0);
    let view_h = inv_proj * clip;
    let inv_w = select(1.0, 1.0 / view_h.w, abs(view_h.w) > 1e-7);
    return view_h.xyz * inv_w;
}

fn intersect_ray_z_plane(ray_pt: vec3<f32>, z_plane: f32) -> vec3<f32> {
    let denom = select(-1e-6, ray_pt.z, abs(ray_pt.z) > 1e-6);
    let t = z_plane / denom;
    return vec3<f32>(ray_pt.x * t, ray_pt.y * t, z_plane);
}

fn compute_cluster_aabb(tile: vec3<u32>) -> ClusterAabb {
    let is_ortho = frame.camera_right.w > 0.5;
    let z_bounds = tethys_cluster_z_bounds(tile.z, frame.z_params, is_ortho);

    // Screen UV matches `@builtin(position).xy * frame.viewport.zw` (top-left origin):
    // u in [0, 1] -> NDC x in [-1, +1]; v in [0, 1] -> NDC y in [+1, -1].
    let u0 = f32(tile.x) / f32(CLUSTER_GRID_X);
    let u1 = f32(tile.x + 1u) / f32(CLUSTER_GRID_X);
    let v0 = f32(tile.y) / f32(CLUSTER_GRID_Y);
    let v1 = f32(tile.y + 1u) / f32(CLUSTER_GRID_Y);

    let ndc_x0 = u0 * 2.0 - 1.0;
    let ndc_x1 = u1 * 2.0 - 1.0;
    let ndc_y0 = 1.0 - v1 * 2.0;
    let ndc_y1 = 1.0 - v0 * 2.0;

    let c00 = unproject_ndc_to_view(vec2<f32>(ndc_x0, ndc_y0), frame.inv_proj);
    let c10 = unproject_ndc_to_view(vec2<f32>(ndc_x1, ndc_y0), frame.inv_proj);
    let c01 = unproject_ndc_to_view(vec2<f32>(ndc_x0, ndc_y1), frame.inv_proj);
    let c11 = unproject_ndc_to_view(vec2<f32>(ndc_x1, ndc_y1), frame.inv_proj);

    // Right-handed Y-up `-Z` forward view space: positive depth `z_view` maps to `view.z = -z_view`.
    let z_near_vs = -z_bounds.x;
    let z_far_vs = -z_bounds.y;

    if (is_ortho) {
        let min_xy = min(min(c00.xy, c10.xy), min(c01.xy, c11.xy));
        let max_xy = max(max(c00.xy, c10.xy), max(c01.xy, c11.xy));
        return ClusterAabb(
            vec3<f32>(min_xy.x, min_xy.y, z_far_vs),
            vec3<f32>(max_xy.x, max_xy.y, z_near_vs),
        );
    }

    let n00 = intersect_ray_z_plane(c00, z_near_vs);
    let n10 = intersect_ray_z_plane(c10, z_near_vs);
    let n01 = intersect_ray_z_plane(c01, z_near_vs);
    let n11 = intersect_ray_z_plane(c11, z_near_vs);

    let f00 = intersect_ray_z_plane(c00, z_far_vs);
    let f10 = intersect_ray_z_plane(c10, z_far_vs);
    let f01 = intersect_ray_z_plane(c01, z_far_vs);
    let f11 = intersect_ray_z_plane(c11, z_far_vs);

    let near_min = min(min(n00, n10), min(n01, n11));
    let far_min = min(min(f00, f10), min(f01, f11));
    let near_max = max(max(n00, n10), max(n01, n11));
    let far_max = max(max(f00, f10), max(f01, f11));

    return ClusterAabb(min(near_min, far_min), max(near_max, far_max));
}

fn sphere_intersects_aabb(
    center: vec3<f32>,
    radius: f32,
    aabb_min: vec3<f32>,
    aabb_max: vec3<f32>,
) -> bool {
    let closest = clamp(center, aabb_min, aabb_max);
    let delta = center - closest;
    return dot(delta, delta) <= radius * radius;
}

fn spot_intersects_aabb(
    apex: vec3<f32>,
    dir: vec3<f32>,
    range: f32,
    outer_cos: f32,
    aabb_min: vec3<f32>,
    aabb_max: vec3<f32>,
) -> bool {
    // 1. Exact range sphere vs cluster AABB.
    if (!sphere_intersects_aabb(apex, range, aabb_min, aabb_max)) {
        return false;
    }

    let clamped_cos = clamp(outer_cos, -1.0, 1.0);
    let sin_theta = sqrt(max(0.0, 1.0 - clamped_cos * clamped_cos));

    // 2. For acute spot cones (half-angle < 90 deg), reject clusters strictly behind the apex plane
    //    and test the exact minimal bounding sphere of the spherical sector (cone + range cap)
    //    with a conservative epsilon so apex and grazing clusters are never dropped.
    if (clamped_cos > 0.0) {
        let p_vertex = vec3<f32>(
            select(aabb_min.x, aabb_max.x, dir.x >= 0.0),
            select(aabb_min.y, aabb_max.y, dir.y >= 0.0),
            select(aabb_min.z, aabb_max.z, dir.z >= 0.0),
        );
        if (dot(p_vertex - apex, dir) < -1e-5) {
            return false;
        }

        var cone_sphere_dist: f32;
        var cone_sphere_radius: f32;
        if (clamped_cos > FRAC_1_SQRT_2) {
            cone_sphere_dist = 0.5 * range / clamped_cos;
            cone_sphere_radius = cone_sphere_dist;
        } else {
            cone_sphere_dist = range * clamped_cos;
            cone_sphere_radius = range * sin_theta;
        }
        let safe_cone_radius = cone_sphere_radius * 1.0001 + 1e-5;
        let cone_sphere_center = apex + dir * cone_sphere_dist;
        if (!sphere_intersects_aabb(cone_sphere_center, safe_cone_radius, aabb_min, aabb_max)) {
            return false;
        }
    }

    // 3. Conservative single-cone vs AABB-bounding-sphere test for angular rejection.
    let aabb_center = 0.5 * (aabb_min + aabb_max);
    let aabb_half = 0.5 * (aabb_max - aabb_min);
    let aabb_radius = length(aabb_half) * 1.0001 + 1e-5;
    let v = aabb_center - apex;
    let v_len_sq = dot(v, v);
    let v_para = dot(v, dir);
    let v_perp = sqrt(max(0.0, v_len_sq - v_para * v_para));
    let proj_on_wall = v_para * clamped_cos + v_perp * sin_theta;

    if (proj_on_wall >= 0.0) {
        let dist_to_wall = v_perp * clamped_cos - v_para * sin_theta;
        if (dist_to_wall > aabb_radius) {
            return false;
        }
    } else if (clamped_cos > 0.0) {
        if (v_len_sq > aabb_radius * aabb_radius) {
            return false;
        }
    }

    return true;
}

@compute @workgroup_size(8, 1, 8)
fn cs_cluster_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= vec3<u32>(CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z))) {
        return;
    }

    let cluster_idx = tethys_cluster_linear_index(gid.x, gid.y, gid.z);
    let base_offset = cluster_idx * MAX_LIGHTS_PER_CLUSTER;
    let aabb = compute_cluster_aabb(gid);

    let buffer_len = arrayLength(&punctual_lights);
    let light_count = min(min(frame.flags.x, MAX_PUNCTUAL_LIGHTS), buffer_len);

    var surviving: u32 = 0u;
    var local_overflows: u32 = 0u;

    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let light = punctual_lights[i];
        let range = light.pos_range.w;
        if (range <= 0.0) {
            continue;
        }

        let light_pos_vs = (frame.view * vec4<f32>(light.pos_range.xyz, 1.0)).xyz;
        var intersects: bool;
        if (light.spot_outer_kind.y < 0.5) {
            intersects = sphere_intersects_aabb(light_pos_vs, range, aabb.min_pt, aabb.max_pt);
        } else {
            let dir_raw = (frame.view * vec4<f32>(light.dir_inner_cos.xyz, 0.0)).xyz;
            let dir_len_sq = dot(dir_raw, dir_raw);
            let dir_vs = select(
                vec3<f32>(0.0, 0.0, -1.0),
                dir_raw * inverseSqrt(dir_len_sq),
                dir_len_sq > 1e-12,
            );
            intersects = spot_intersects_aabb(
                light_pos_vs,
                dir_vs,
                range,
                light.spot_outer_kind.x,
                aabb.min_pt,
                aabb.max_pt,
            );
        }

        if (intersects) {
            if (surviving < MAX_LIGHTS_PER_CLUSTER) {
                cluster_light_indices[base_offset + surviving] = i;
                surviving = surviving + 1u;
            } else {
                local_overflows = local_overflows + 1u;
            }
        }
    }

    cluster_meta[cluster_idx] = ClusterMeta(base_offset, surviving, 0u, 0u);

    if (local_overflows > 0u) {
        let _prev = atomicAdd(&cluster_overflow_count, local_overflows);
    }
}
