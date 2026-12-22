// Canonical Slang-Core Radiance Cascades 2D JFA Distance Field Materializer (`rc2d_jfa_distance.slang`).
//
// Converts converged WebGPU Core `R32Uint` packed JFA seed coordinates into an unsigned Euclidean
// distance field stored in a WebGPU Core `r32f` (`R32Float`) storage texture (`1e6` open-air
// distance for empty sentinel or padded atlas margin pixels).
// Strictly WebGPU Core (`Capabilities::empty()`) portable.

static const uint RC2D_JFA_EMPTY_SENTINEL = 0xFFFFFFFFu;
static const float RC2D_OPEN_AIR_DISTANCE = 1e6;

struct Rc2dJfaUniform {
    uint4 size_step; // [active_w, active_h, atlas_w, atlas_h]
    uint4 params;    // [step_size, pass_index, 0u, 0u]
};

[[vk::binding(0, 0)]] ConstantBuffer<Rc2dJfaUniform> jfa;
[[vk::binding(1, 0)]] [[vk::image_format("unknown")]] Texture2D<uint> jfa_seed_in;
[[vk::binding(2, 0)]] [format("r32f")] WTexture2D<float> distance_out;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_rc2d_jfa_distance(uint3 gid : SV_DispatchThreadID) {
    uint active_w = jfa.size_step.x;
    uint active_h = jfa.size_step.y;
    uint atlas_w = jfa.size_step.z;
    uint atlas_h = jfa.size_step.w;
    if (gid.x >= atlas_w || gid.y >= atlas_h) {
        return;
    }

    float dist = RC2D_OPEN_AIR_DISTANCE;
    if (gid.x < active_w && gid.y < active_h) {
        uint packed = jfa_seed_in.Load(int3(int(gid.x), int(gid.y), 0));
        if (packed != RC2D_JFA_EMPTY_SENTINEL) {
            float dx = float(packed & 0xFFFFu) - float(gid.x);
            float dy = float(packed >> 16u) - float(gid.y);
            dist = sqrt(dx * dx + dy * dy);
        }
    }
    distance_out.Store(gid.xy, dist);
}
