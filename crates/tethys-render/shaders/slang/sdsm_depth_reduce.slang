// Canonical Slang-Core GPU Sample Distribution Shadow Maps (SDSM) Depth Reduction Pass
// (`sdsm_depth_reduce.slang`).
//
// Reduces hardware `Depth32Float` scene depth (`0.0 < d < 1.0`, excluding sky `>= 1.0` and
// invalid `<= 0.0`) across 16x16 workgroups using order-preserving IEEE-754 non-negative float
// bit ordering:
//   - `sdsm_bounds[0]`: atomic max of `0x3F800000u - asuint(d)` -> recovers exact `min(d)`
//   - `sdsm_bounds[1]`: atomic max of `asuint(d)`               -> recovers exact `max(d)`
//   - `sdsm_bounds[2]`: atomic sum of valid scene depth pixels  -> `0` triggers `[near, far]` fallback
//
// `sdsm_bounds` MUST be cleared to `[0, 0, 0, 0]` via `encoder.clear_buffer` immediately before
// dispatching this pass. Strictly WebGPU Core (`Capabilities::empty()`) portable: zero `#include`,
// zero `f64`, zero `Wave*`, zero push constants, zero 64-bit atomics, 256 threads/workgroup.

struct SdsmReduceUniform {
    uint width;
    uint height;
    uint _pad0;
    uint _pad1;
};

[[vk::binding(0, 0)]] ConstantBuffer<SdsmReduceUniform> reduce_params;
[[vk::binding(1, 0)]] Texture2D<float> scene_depth_tex;
[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> sdsm_bounds;

groupshared uint s_max_inv[256];
groupshared uint s_max_raw[256];
groupshared uint s_valid[256];

[shader("compute")]
[numthreads(16, 16, 1)]
void cs_sdsm_depth_reduce(
    uint3 gid : SV_DispatchThreadID,
    uint gidx : SV_GroupIndex
) {
    uint local_inv = 0u;
    uint local_raw = 0u;
    uint local_valid = 0u;

    if (gid.x < reduce_params.width && gid.y < reduce_params.height) {
        float d = scene_depth_tex.Load(int3(int(gid.x), int(gid.y), 0));
        if (d > 0.0 && d < 1.0) {
            uint bits = asuint(d);
            // For finite floats strictly in (0.0, 1.0), `bits` is in [1, 0x3F7FFFFF] and
            // monotonic with `d`. Subtracting from `0x3F800000u` (1.0f bits) inverts ordering
            // so `InterlockedMax` recovers the minimum depth with a single zero-initialized buffer.
            local_inv = 0x3F800000u - bits;
            local_raw = bits;
            local_valid = 1u;
        }
    }

    s_max_inv[gidx] = local_inv;
    s_max_raw[gidx] = local_raw;
    s_valid[gidx] = local_valid;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (gidx < stride) {
            s_max_inv[gidx] = max(s_max_inv[gidx], s_max_inv[gidx + stride]);
            s_max_raw[gidx] = max(s_max_raw[gidx], s_max_raw[gidx + stride]);
            s_valid[gidx] = s_valid[gidx] + s_valid[gidx + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gidx == 0u && s_valid[0] > 0u) {
        sdsm_bounds[0].max(s_max_inv[0]);
        sdsm_bounds[1].max(s_max_raw[0]);
        sdsm_bounds[2].add(s_valid[0]);
    }
}
