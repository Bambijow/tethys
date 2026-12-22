// Unified Clustered Forward+ 2D / HD-2D Sprite-Card Shader (`sprite_card.wgsl`).
//
// Prepended at shader-module creation time with:
//   - `SHARED_ABI_WGSL`
//   - `GROUP0_FRAME_LIGHTING_WGSL` (`@group(0)` frame, shadows, punctual lights, clusters, D2Array CSM)
//   - `GROUP2_SPRITE_INSTANCE_WGSL` (`@group(2)` dynamic SpriteCardGpuInstance + albedo/normal/emissive + sampler)
//   - `GROUP3_RC2D_SAMPLE_WGSL` (`@group(3)` internal Radiance Cascades 2D Cascade-0 GI sampler)

const FLAT_UNORM8_MID: f32 = 0.5019607843137255; // 128.0 / 255.0

struct SpriteVaryings {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) right_ws: vec3<f32>,
    @location(2) up_ws: vec3<f32>,
    @location(3) geo_normal_ws: vec3<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) flip_sign: vec2<f32>,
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

fn quad_corner_from_vertex(vertex_idx: u32) -> vec2<f32> {
    switch vertex_idx {
        case 0u: {
            return vec2<f32>(0.0, 0.0);
        }
        case 1u: {
            return vec2<f32>(1.0, 0.0);
        }
        case 2u: {
            return vec2<f32>(1.0, 1.0);
        }
        case 3u: {
            return vec2<f32>(0.0, 0.0);
        }
        case 4u: {
            return vec2<f32>(1.0, 1.0);
        }
        default: {
            return vec2<f32>(0.0, 1.0);
        }
    }
}

@vertex
fn vs_sprite_card(@builtin(vertex_index) vertex_idx: u32) -> SpriteVaryings {
    let corner = quad_corner_from_vertex(vertex_idx);

    let col0 = sprite.model[0].xyz;
    let col1 = sprite.model[1].xyz;
    let origin = sprite.model[3].xyz;

    let scale_x = max(length(col0), 1e-6);
    let scale_y = max(length(col1), 1e-6);

    let billboard_mode = sprite.flags.x;
    var right: vec3<f32>;
    var up: vec3<f32>;
    var normal: vec3<f32>;

    if (billboard_mode == BILLBOARD_MODE_CYLINDRICAL_Y) {
        right = safe_normalize_or(
            vec3<f32>(frame.camera_right.x, 0.0, frame.camera_right.z),
            vec3<f32>(1.0, 0.0, 0.0),
        );
        up = vec3<f32>(0.0, 1.0, 0.0);
        normal = safe_normalize_or(cross(right, up), vec3<f32>(0.0, 0.0, 1.0));
    } else if (billboard_mode == BILLBOARD_MODE_SPHERICAL) {
        right = safe_normalize_or(frame.camera_right.xyz, vec3<f32>(1.0, 0.0, 0.0));
        up = safe_normalize_or(frame.camera_up.xyz, vec3<f32>(0.0, 1.0, 0.0));
        normal = safe_normalize_or(cross(right, up), vec3<f32>(0.0, 0.0, 1.0));
    } else {
        right = safe_normalize_or(col0, vec3<f32>(1.0, 0.0, 0.0));
        up = safe_normalize_or(col1, vec3<f32>(0.0, 1.0, 0.0));
        normal = safe_normalize_or(cross(right, up), vec3<f32>(0.0, 0.0, 1.0));
    }

    let eff_w = sprite.size_pivot.x * scale_x;
    let eff_h = sprite.size_pivot.y * scale_y;
    let local_x = (corner.x - sprite.size_pivot.z) * eff_w;
    let local_y = (corner.y - sprite.size_pivot.w) * eff_h;
    let world_pos = origin + right * local_x + up * local_y;

    let flip_x = (sprite.flags.y & SPRITE_FLIP_X_BIT) != 0u;
    let flip_y = (sprite.flags.y & SPRITE_FLIP_Y_BIT) != 0u;
    let u_left = select(sprite.uv_rect.x, sprite.uv_rect.z, flip_x);
    let u_right = select(sprite.uv_rect.z, sprite.uv_rect.x, flip_x);
    // `corner.y == 1.0` is quad top (`v_min`); `corner.y == 0.0` is quad bottom (`v_max`).
    let v_bottom = select(sprite.uv_rect.w, sprite.uv_rect.y, flip_y);
    let v_top = select(sprite.uv_rect.y, sprite.uv_rect.w, flip_y);
    let uv = vec2<f32>(
        mix(u_left, u_right, corner.x),
        mix(v_bottom, v_top, corner.y),
    );

    let flip_sign = vec2<f32>(
        select(1.0, -1.0, flip_x),
        select(1.0, -1.0, flip_y),
    );

    var out: SpriteVaryings;
    out.clip_pos = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.right_ws = right;
    out.up_ws = up;
    out.geo_normal_ws = normal;
    out.uv = uv;
    out.flip_sign = flip_sign;
    return out;
}

fn shade_sprite_card_surface(
    in: SpriteVaryings,
    front_facing: bool,
    base_color: vec4<f32>,
    normal_sample: vec3<f32>,
    emissive_sample: vec3<f32>,
) -> vec4<f32> {
    let debug_view = frame.debug_flags.x;
    if (debug_view != DEBUG_VIEW_FINAL) {
        // Alpha-cutout pre-gate: discard fully transparent sprite texels (including non-mask
        // blend sprites) before debug visualization so transparent quad corners never overwrite
        // isolated black background or occlude objects behind them. All `textureSample` calls
        // already executed in uniform control flow prior to entering this helper.
        if (base_color.a <= 0.001) {
            discard;
        }
        if (debug_view == DEBUG_VIEW_ALBEDO) {
            return vec4<f32>(base_color.rgb, clamp(base_color.a, 0.0, 1.0));
        }
    }

    let base_geo_n = safe_normalize_or(in.geo_normal_ws, vec3<f32>(0.0, 0.0, 1.0));
    let face_geo_n = select(-base_geo_n, base_geo_n, front_facing);
    let right_ws = safe_normalize_or(in.right_ws, vec3<f32>(1.0, 0.0, 0.0));
    let up_ws = safe_normalize_or(in.up_ws, vec3<f32>(0.0, 1.0, 0.0));

    // Apply horizontal/vertical mirror signs to tangent-space normal X/Y so flipped HD-2D sprites
    // never invert normal-map lighting direction.
    var n_ts = decode_tangent_normal(normal_sample);
    n_ts.x = n_ts.x * in.flip_sign.x;
    n_ts.y = n_ts.y * in.flip_sign.y;

    let shading_n = safe_normalize_or(
        right_ws * n_ts.x + up_ws * n_ts.y + face_geo_n * n_ts.z,
        face_geo_n,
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

    let emissive = emissive_sample * sprite.emissive_alpha_cutoff.rgb;
    let is_pure_2d = frame.camera_up.w > 0.5;
    let is_lit = (sprite.flags.z & SPRITE_LIT_BIT) != 0u;

    // Unlit sprites always emit exact `albedo * tint + emissive`.
    if (!is_lit) {
        return vec4<f32>(base_color.rgb + emissive, clamp(base_color.a, 0.0, 1.0));
    }

    // Pure2D exact-palette bypass when RC2D is inactive (`rc2d.flags.x == 0u`);
    // when RC2D is active on lit Pure2D sprites, apply ambient + directional Cascade-0 GI.
    if (is_pure_2d) {
        if (rc2d.flags.x == 0u) {
            return vec4<f32>(base_color.rgb + emissive, clamp(base_color.a, 0.0, 1.0));
        }
        let ambient_rad = frame.ambient_color_intensity.rgb * frame.ambient_color_intensity.w;
        let rc2d_gi = sample_rc2d_gi(in.clip_pos.xy, shading_n);
        return vec4<f32>(
            base_color.rgb * (ambient_rad + rc2d_gi) + emissive,
            clamp(base_color.a, 0.0, 1.0),
        );
    }

    let is_ortho = frame.camera_right.w > 0.5;

    let receive_shadows = (sprite.flags.z & SPRITE_RECEIVE_SHADOWS_BIT) != 0u;
    var dir_shadow: f32 = 1.0;
    // Stale persistent buffer guard: skip CSM shadow lookup when `directional_shadow_enabled == 0u`.
    if (frame.flags.y != 0u && receive_shadows) {
        dir_shadow = sample_directional_csm_shadow(in.world_pos, face_geo_n, view_depth);
    }

    let ambient_rad = frame.ambient_color_intensity.rgb * frame.ambient_color_intensity.w;
    var total_lighting = ambient_rad * base_color.rgb;

    let dir_enabled = frame.dir_light_color_enabled.w > 0.5 && frame.dir_light_dir_intensity.w > 0.0;
    if (dir_enabled) {
        let dir_l = safe_normalize_or(-frame.dir_light_dir_intensity.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let dir_color = frame.dir_light_color_enabled.rgb * frame.dir_light_dir_intensity.w;
        let n_dot_l = max(dot(shading_n, dir_l), 0.0);
        total_lighting = total_lighting + base_color.rgb * dir_color * (n_dot_l * dir_shadow);
    }

    // Stale persistent buffer guard: skip cluster evaluation when `punctual_light_count == 0u`.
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
                    let p_ndl = max(dot(shading_n, l_vec), 0.0);
                    total_lighting = total_lighting + base_color.rgb * eval.rgb * p_ndl;
                }
            }
        }
    }

    total_lighting = total_lighting + base_color.rgb * sample_rc2d_gi(in.clip_pos.xy, shading_n);

    return vec4<f32>(total_lighting + emissive, clamp(base_color.a, 0.0, 1.0));
}

fn pixel_art_aa_uv(
    uv: vec2<f32>,
    tex_dims: vec2<f32>,
    uv_rect: vec4<f32>,
    render_to_display_scale: vec2<f32>,
) -> vec2<f32> {
    let texel = uv * tex_dims;
    let box_size = clamp(fwidth(texel) * render_to_display_scale, vec2<f32>(1e-5), vec2<f32>(1.0));
    let tx = texel - 0.5 * box_size;
    let tx_offset = smoothstep(vec2<f32>(1.0) - box_size, vec2<f32>(1.0), fract(tx));
    let filtered_texel = floor(tx) + 0.5 + tx_offset;
    let half_texel = vec2<f32>(0.5) / tex_dims;
    let rect_min = min(uv_rect.xy, uv_rect.zw) + half_texel;
    let rect_max = max(uv_rect.xy, uv_rect.zw) - half_texel;
    let safe_min = min(rect_min, rect_max);
    let safe_max = max(rect_min, rect_max);
    return clamp(filtered_texel / tex_dims, safe_min, safe_max);
}

struct SampledSpriteTextures {
    albedo: vec4<f32>,
    normal: vec3<f32>,
    emissive: vec3<f32>,
};

fn sample_sprite_textures(raw_uv: vec2<f32>) -> SampledSpriteTextures {
    let tex_dims = vec2<f32>(max(textureDimensions(sprite_albedo_tex, 0), vec2<u32>(1u)));
    let raw_scale_x = bitcast<f32>(frame.debug_flags.z);
    let raw_scale_y = bitcast<f32>(frame.debug_flags.w);
    let render_to_display_scale = vec2<f32>(
        select(raw_scale_x, 1.0, raw_scale_x <= 1e-4),
        select(raw_scale_y, 1.0, raw_scale_y <= 1e-4),
    );
    let aa_uv = pixel_art_aa_uv(raw_uv, tex_dims, sprite.uv_rect, render_to_display_scale);
    let use_pixel_art_aa = ((sprite.flags.z & SPRITE_PIXEL_ART_AA_BIT) != 0u) && (frame.camera_up.w <= 0.5);
    let mip_lod_bias = clamp(bitcast<f32>(frame.debug_flags.y), -2.0, 0.0);

    var out: SampledSpriteTextures;
    if (use_pixel_art_aa) {
        out.albedo = textureSampleLevel(sprite_albedo_tex, sprite_sampler, aa_uv, 0.0);
        out.normal = textureSampleLevel(sprite_normal_tex, sprite_sampler, aa_uv, 0.0).rgb;
        out.emissive = textureSampleLevel(sprite_emissive_tex, sprite_sampler, aa_uv, 0.0).rgb;
    } else {
        out.albedo = textureSampleBias(sprite_albedo_tex, sprite_sampler, raw_uv, mip_lod_bias);
        out.normal = textureSampleBias(sprite_normal_tex, sprite_sampler, raw_uv, mip_lod_bias).rgb;
        out.emissive = textureSampleBias(sprite_emissive_tex, sprite_sampler, raw_uv, mip_lod_bias).rgb;
    }
    return out;
}

@fragment
fn fs_sprite_card(
    in: SpriteVaryings,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    let tex = sample_sprite_textures(in.uv);
    let base_color = tex.albedo * sprite.tint;
    return shade_sprite_card_surface(in, front_facing, base_color, tex.normal, tex.emissive);
}

@fragment
fn fs_sprite_card_mask(
    in: SpriteVaryings,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    // Sample all 2D sprite textures in 100% uniform control flow BEFORE `discard`.
    let tex = sample_sprite_textures(in.uv);
    let base_color = tex.albedo * sprite.tint;
    if (base_color.a < sprite.emissive_alpha_cutoff.w) {
        discard;
    }
    return shade_sprite_card_surface(in, front_facing, base_color, tex.normal, tex.emissive);
}
