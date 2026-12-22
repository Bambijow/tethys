// Canonical Slang-Core Radiance Cascades 2D Angular-Major Raymarch & Merge (`rc2d_cascade.slang`).
//
// Evaluates one constant-size spatial-angular cascade level (`dir_side x dir_side` angular blocks,
// each containing `probe_w x probe_h` probes) by sphere-tracing the `R32Float` JFA distance field
// (read via non-filterable `.Load`) against the `Rgba16Float` scene map over `[t_start, t_end]`,
// then bilinearly merging with the 4 matching finer-angle directions of Cascade `c + 1` clamped
// strictly inside each upper angular sub-block (`[0.5, upper_probe - 0.5]`).
// Strictly WebGPU Core (`Capabilities::empty()`) portable.

static const float TAU = 6.28318530718;

struct Rc2dCascadeUniform {
    uint4 dims;             // [active_w, active_h, atlas_w, atlas_h]
    uint4 cascade_params;   // [cascade_index, cascade_count, dir_side, ray_step_limit]
    uint4 upper_params;     // [upper_dir_side, has_upper (0 | 1), probe_w, probe_h]
    float4 interval_params; // [interval_start_texels, interval_end_texels, 1.0 / atlas_w, 1.0 / atlas_h]
};

[[vk::binding(0, 0)]] ConstantBuffer<Rc2dCascadeUniform> cascade;
[[vk::binding(1, 0)]] Texture2D<float4> rc2d_scene_map;
[[vk::binding(2, 0)]] Texture2D<float> rc2d_distance_field;
[[vk::binding(3, 0)]] Texture2D<float4> upper_cascade_tex;
[[vk::binding(4, 0)]] SamplerState linear_sampler;
[[vk::binding(5, 0)]] [format("rgba16f")] WTexture2D<float4> cascade_out;

float sanitize_hdr_channel(float v) {
    return (v > 0.0 && v < 65504.0) ? v : ((v >= 65504.0) ? 65504.0 : 0.0);
}

float3 sanitize_hdr(float3 rgb) {
    return float3(
        sanitize_hdr_channel(rgb.r),
        sanitize_hdr_channel(rgb.g),
        sanitize_hdr_channel(rgb.b)
    );
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_rc2d_cascade(uint3 gid : SV_DispatchThreadID) {
    uint active_w = cascade.dims.x;
    uint active_h = cascade.dims.y;
    uint atlas_w = cascade.dims.z;
    uint atlas_h = cascade.dims.w;
    if (gid.x >= atlas_w || gid.y >= atlas_h) {
        return;
    }

    uint cascade_index = cascade.cascade_params.x;
    uint dir_side = max(cascade.cascade_params.z, 2u);
    uint ray_step_limit = max(cascade.cascade_params.w, 1u);

    uint upper_dir_side = max(cascade.upper_params.x, 2u);
    uint has_upper = cascade.upper_params.y;
    uint probe_w = max(cascade.upper_params.z, 1u);
    uint probe_h = max(cascade.upper_params.w, 1u);

    uint dir_x = gid.x / probe_w;
    uint dir_y = gid.y / probe_h;
    uint probe_x = gid.x % probe_w;
    uint probe_y = gid.y % probe_h;

    uint dir_idx = dir_y * dir_side + dir_x;
    uint dir_count = dir_side * dir_side;

    float theta = (float(dir_idx) + 0.5) * (TAU / float(dir_count));
    float2 ray_dir = float2(cos(theta), sin(theta));
    float2 probe_pos = (float2(float(probe_x), float(probe_y)) + float2(0.5, 0.5)) * float(dir_side);

    // Zero thin-wall leak guard: Cascade 0 probes starting inside an occluder/emitter return immediately.
    if (cascade_index == 0u) {
        int2 start_ip = int2(floor(probe_pos));
        if (start_ip.x >= 0 && start_ip.x < int(active_w) && start_ip.y >= 0 && start_ip.y < int(active_h)) {
            float4 start_hit = rc2d_scene_map.Load(int3(start_ip, 0));
            if (start_hit.a > 0.5) {
                cascade_out.Store(gid.xy, float4(sanitize_hdr(start_hit.rgb), 1.0));
                return;
            }
        }
    }

    float t_start = cascade.interval_params.x;
    float t_end = cascade.interval_params.y;
    float2 inv_atlas_size = cascade.interval_params.zw;
    float active_wf = float(active_w);
    float active_hf = float(active_h);

    float3 rad = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;
    float t = t_start;
    bool reached_end = false;

    for (uint step = 0u; step < ray_step_limit; step = step + 1u) {
        if (t > t_end) {
            reached_end = true;
            break;
        }
        float2 p = probe_pos + ray_dir * t;
        if (p.x < 0.0 || p.y < 0.0 || p.x >= active_wf || p.y >= active_hf) {
            reached_end = true;
            break;
        }
        int2 ip = int2(floor(p));
        float d = rc2d_distance_field.Load(int3(ip, 0));
        float step_len;
        if (d <= 0.5) {
            float4 hit = rc2d_scene_map.Load(int3(ip, 0));
            if (hit.a > 0.5) {
                rad = hit.rgb;
                transmittance = 0.0;
                break;
            }
            step_len = 0.75;
        } else {
            step_len = max(d - 0.35, 0.75);
        }

        if (t >= t_end) {
            reached_end = true;
            break;
        }

        if ((t + step_len) > t_end) {
            t = t_end;
        } else {
            t = t + step_len;
        }
    }

    // Grazing-ray thin-wall guard: if step budget was exhausted before completing `[t_start, t_end]`,
    // block upper-cascade merging so light cannot leak through an untraced thin wall.
    if (!reached_end) {
        transmittance = 0.0;
    }

    if (has_upper != 0u && transmittance > 0.001) {
        uint upper_probe_w = max(atlas_w / upper_dir_side, 1u);
        uint upper_probe_h = max(atlas_h / upper_dir_side, 1u);
        float2 upper_local = clamp(
            probe_pos / float(upper_dir_side),
            float2(0.5, 0.5),
            float2(float(upper_probe_w) - 0.5, float(upper_probe_h) - 0.5)
        );

        float3 upper_sum = float3(0.0, 0.0, 0.0);
        for (uint k = 0u; k < 4u; k = k + 1u) {
            uint u_dir = dir_idx * 4u + k;
            uint udx = u_dir % upper_dir_side;
            uint udy = u_dir / upper_dir_side;
            float2 uv = (
                float2(float(udx * upper_probe_w), float(udy * upper_probe_h)) + upper_local
            ) * inv_atlas_size;
            upper_sum = upper_sum + upper_cascade_tex.SampleLevel(linear_sampler, uv, 0.0).rgb;
        }
        rad = rad + transmittance * (upper_sum * 0.25);
    }

    cascade_out.Store(gid.xy, float4(sanitize_hdr(rad), 1.0 - transmittance));
}
