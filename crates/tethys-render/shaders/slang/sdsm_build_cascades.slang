// Canonical Slang-Core GPU Sample Distribution Shadow Maps (SDSM) Cascade Builder Pass
// (`sdsm_build_cascades.slang`).
//
// Single-invocation compute pass reconstructing positive view-space scene depth bounds
// `[min_z, max_z]` from `sdsm_bounds` (with clean `[near, far]` fallback when `valid_count == 0`),
// tightening 2..=4 PSSM/linear cascade splits, computing rotation-invariant quantized bounding
// spheres and world-locked texel-snapped orthographic light view-projection matrices, and writing
// BOTH:
//   - `out_shadow_uniforms` (`ShadowUniforms`, 288 B = 72 u32 words)
//   - `out_cascade_pass_uniforms` (`ShadowCascadePassUniform` slices at stride >= 256 B = 64 u32)
//
// Strictly WebGPU Core (`Capabilities::empty()`) portable: zero `#include`, zero `f64`, zero
// `Wave*`, zero push constants, zero 64-bit atomics.

static const float FLT_MAX_SPLIT = 3.40282347e+38;
static const float SPHERE_RADIUS_QUANTIZATION = 16.0;

struct SdsmBuildInputUniform {
    float4x4 inv_view;
    float4 near_rays_vs[4];
    float4 light_right;
    float4 light_up;
    float4 light_back;
    float4 camera_right;
    float4 camera_up;
    float4 camera_pos;
    float4 depth_params;
    float4 cascade_params;
    float4 bias_params;
    uint4 counts;
};

[[vk::binding(0, 0)]] ConstantBuffer<SdsmBuildInputUniform> input;
[[vk::binding(1, 0)]] StructuredBuffer<uint> sdsm_bounds;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> out_shadow_uniforms;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> out_cascade_pass_uniforms;

void write_vec4_to_shadow(uint base_word, float4 v) {
    out_shadow_uniforms[base_word + 0u] = asuint(v.x);
    out_shadow_uniforms[base_word + 1u] = asuint(v.y);
    out_shadow_uniforms[base_word + 2u] = asuint(v.z);
    out_shadow_uniforms[base_word + 3u] = asuint(v.w);
}

void write_vec4_to_cascade_pass(uint base_word, float4 v) {
    out_cascade_pass_uniforms[base_word + 0u] = asuint(v.x);
    out_cascade_pass_uniforms[base_word + 1u] = asuint(v.y);
    out_cascade_pass_uniforms[base_word + 2u] = asuint(v.z);
    out_cascade_pass_uniforms[base_word + 3u] = asuint(v.w);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_sdsm_build_cascades(uint3 gid : SV_DispatchThreadID) {
    if (gid.x > 0u || gid.y > 0u || gid.z > 0u) {
        return;
    }

    bool is_ortho = input.bias_params.z > 0.5;
    float raw_near = input.depth_params.x;
    float raw_far = input.depth_params.y;
    float depth_pad_ratio = max(input.depth_params.z, 0.0);
    float min_depth_span = max(input.depth_params.w, 1e-3);

    float cam_near = is_ortho ? raw_near : max(raw_near, 1e-4);
    float cam_far = max(raw_far, cam_near + 1e-3);

    float min_z = cam_near;
    float max_z = cam_far;

    uint valid_count = sdsm_bounds[2];
    if (valid_count > 0u) {
        uint inv_bits = sdsm_bounds[0];
        uint max_bits = sdsm_bounds[1];
        uint min_bits = (inv_bits < 0x3F800000u) ? (0x3F800000u - inv_bits) : 0u;
        float min_d = clamp(asfloat(min_bits), 0.0, 1.0);
        float max_d = clamp(asfloat(max_bits), min_d, 1.0);

        float lin_min;
        float lin_max;
        if (is_ortho) {
            lin_min = cam_near + min_d * (cam_far - cam_near);
            lin_max = cam_near + max_d * (cam_far - cam_near);
        } else {
            float denom_min = max(cam_far - min_d * (cam_far - cam_near), 1e-6);
            float denom_max = max(cam_far - max_d * (cam_far - cam_near), 1e-6);
            lin_min = (cam_near * cam_far) / denom_min;
            lin_max = (cam_near * cam_far) / denom_max;
        }

        float raw_span = max(lin_max - lin_min, 0.0);
        float pad = max(raw_span * depth_pad_ratio, 0.0);
        float z0 = clamp(lin_min - pad, cam_near, cam_far);
        float z1 = clamp(lin_max + pad, cam_near, cam_far);

        float target_span = min(min_depth_span, cam_far - cam_near);
        if ((z1 - z0) < target_span) {
            float mid = 0.5 * (z0 + z1);
            z0 = clamp(mid - 0.5 * target_span, cam_near, cam_far);
            z1 = clamp(z0 + target_span, cam_near, cam_far);
            z0 = clamp(z1 - target_span, cam_near, cam_far);
        }

        min_z = z0;
        max_z = max(z1, min_z + 1e-3);
        if (max_z > cam_far) {
            max_z = cam_far;
            min_z = min(min_z, max(cam_far - 1e-3, cam_near));
        }
    }

    uint cascade_count = clamp(input.counts.x, 2u, 4u);
    uint cascade_stride_u32 = max(input.counts.y, 64u);
    float lambda = clamp(input.cascade_params.x, 0.0, 1.0);
    float margin = max(input.cascade_params.y, 0.0);
    float inv_shadow_map_size = input.cascade_params.z;

    float splits[4];
    splits[0] = FLT_MAX_SPLIT;
    splits[1] = FLT_MAX_SPLIT;
    splits[2] = FLT_MAX_SPLIT;
    splits[3] = FLT_MAX_SPLIT;

    for (uint i = 0u; i < cascade_count; i = i + 1u) {
        float p = float(i + 1u) / float(cascade_count);
        float split_far;
        if (is_ortho) {
            split_far = min_z + (max_z - min_z) * p;
        } else {
            float safe_min = max(min_z, 1e-4);
            float safe_max = max(max_z, safe_min + 1e-3);
            float log_split = safe_min * pow(safe_max / safe_min, p);
            float uni_split = safe_min + (safe_max - safe_min) * p;
            split_far = lambda * log_split + (1.0 - lambda) * uni_split;
        }
        splits[i] = split_far;
    }

    float3 lr = input.light_right.xyz;
    float3 lu = input.light_up.xyz;
    float3 lb = input.light_back.xyz;

    for (uint c = 0u; c < 4u; c = c + 1u) {
        float4 col0 = float4(1.0, 0.0, 0.0, 0.0);
        float4 col1 = float4(0.0, 1.0, 0.0, 0.0);
        float4 col2 = float4(0.0, 0.0, 1.0, 0.0);
        float4 col3 = float4(0.0, 0.0, 0.0, 1.0);

        if (c < cascade_count) {
            float split_near = (c == 0u) ? min_z : splits[c - 1u];
            float split_far = splits[c];

            float3 corners_vs[8];
            for (uint k = 0u; k < 4u; k = k + 1u) {
                float3 ray = input.near_rays_vs[k].xyz;
                if (is_ortho) {
                    corners_vs[k] = float3(ray.x, ray.y, -split_near);
                    corners_vs[k + 4u] = float3(ray.x, ray.y, -split_far);
                } else {
                    float denom = (abs(ray.z) > 1e-6) ? ray.z : -1e-6;
                    float s_near = (-split_near) / denom;
                    float s_far = (-split_far) / denom;
                    corners_vs[k] = float3(ray.x * s_near, ray.y * s_near, -split_near);
                    corners_vs[k + 4u] = float3(ray.x * s_far, ray.y * s_far, -split_far);
                }
            }

            float3 center_vs = float3(0.0, 0.0, 0.0);
            for (uint k = 0u; k < 8u; k = k + 1u) {
                center_vs += corners_vs[k];
            }
            center_vs *= 0.125;

            float raw_radius = 0.0;
            for (uint k = 0u; k < 8u; k = k + 1u) {
                raw_radius = max(raw_radius, length(corners_vs[k] - center_vs));
            }
            float radius = max(ceil(raw_radius * SPHERE_RADIUS_QUANTIZATION) / SPHERE_RADIUS_QUANTIZATION, 1e-3);
            float diameter = 2.0 * radius;
            float texel_size = diameter * inv_shadow_map_size;

            float3 center_ws = mul(input.inv_view, float4(center_vs, 1.0)).xyz;
            float raw_center_ls_x = dot(lr, center_ws);
            float raw_center_ls_y = dot(lu, center_ws);
            float center_ls_z = dot(lb, center_ws);

            float snapped_x = floor(raw_center_ls_x / texel_size) * texel_size;
            float snapped_y = floor(raw_center_ls_y / texel_size) * texel_size;

            float eye_ls_z = center_ls_z + radius + margin;
            float3 eye_ws = lr * snapped_x + lu * snapped_y + lb * eye_ls_z;

            float z_range = max(diameter + margin, 1e-3);
            float inv_r = 1.0 / radius;
            float neg_inv_z = -1.0 / z_range;

            // Exact column-major `Mat4::orthographic_rh(-r, r, -r, r, 0.0, z_range) * light_view`.
            col0 = float4(lr.x * inv_r, lu.x * inv_r, lb.x * neg_inv_z, 0.0);
            col1 = float4(lr.y * inv_r, lu.y * inv_r, lb.y * neg_inv_z, 0.0);
            col2 = float4(lr.z * inv_r, lu.z * inv_r, lb.z * neg_inv_z, 0.0);
            col3 = float4(
                -dot(lr, eye_ws) * inv_r,
                -dot(lu, eye_ws) * inv_r,
                -dot(lb, eye_ws) * neg_inv_z,
                1.0
            );
        }

        // Write `ShadowUniforms.cascade_view_proj[c]` (16 u32 words per column-major mat4).
        uint shadow_base = c * 16u;
        write_vec4_to_shadow(shadow_base + 0u, col0);
        write_vec4_to_shadow(shadow_base + 4u, col1);
        write_vec4_to_shadow(shadow_base + 8u, col2);
        write_vec4_to_shadow(shadow_base + 12u, col3);

        // Write `ShadowCascadePassUniform` slice at `c * cascade_stride_u32` (28 u32 = 112 B).
        uint pass_base = c * cascade_stride_u32;
        write_vec4_to_cascade_pass(pass_base + 0u, col0);
        write_vec4_to_cascade_pass(pass_base + 4u, col1);
        write_vec4_to_cascade_pass(pass_base + 8u, col2);
        write_vec4_to_cascade_pass(pass_base + 12u, col3);
        write_vec4_to_cascade_pass(pass_base + 16u, input.camera_right);
        write_vec4_to_cascade_pass(pass_base + 20u, input.camera_up);
        write_vec4_to_cascade_pass(pass_base + 24u, input.camera_pos);
    }

    // Write `ShadowUniforms.cascade_splits` (words 64..67) and `shadow_params` (words 68..71).
    write_vec4_to_shadow(64u, float4(splits[0], splits[1], splits[2], splits[3]));
    write_vec4_to_shadow(
        68u,
        float4(
            input.bias_params.x,
            input.bias_params.y,
            inv_shadow_map_size,
            float(cascade_count)
        )
    );
}
