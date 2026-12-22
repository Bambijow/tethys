// Canonical Slang-Core Radiance Cascades 2D Jump Flood Seed Initialization (`rc2d_jfa_seed.slang`).
//
// Reads the isotropic `Rgba16Float` RC2D scene map via integer `.Load` and writes packed 32-bit
// integer seed coordinates `(x & 0xFFFFu) | ((y & 0xFFFFu) << 16u)` into a WebGPU Core `r32ui`
// storage texture (`0xFFFFFFFFu` sentinel for empty active pixels and all padded atlas margins).
// Strictly WebGPU Core (`Capabilities::empty()`) portable with full >2048px coordinate precision.

static const uint RC2D_JFA_EMPTY_SENTINEL = 0xFFFFFFFFu;

struct Rc2dJfaUniform {
    uint4 size_step; // [active_w, active_h, atlas_w, atlas_h]
    uint4 params;    // [step_size, pass_index, 0u, 0u]
};

[[vk::binding(0, 0)]] ConstantBuffer<Rc2dJfaUniform> jfa;
[[vk::binding(1, 0)]] Texture2D<float4> rc2d_scene_map;
[[vk::binding(2, 0)]] [format("r32ui")] WTexture2D<uint> jfa_seed_out;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_rc2d_jfa_seed(uint3 gid : SV_DispatchThreadID) {
    uint active_w = jfa.size_step.x;
    uint active_h = jfa.size_step.y;
    uint atlas_w = jfa.size_step.z;
    uint atlas_h = jfa.size_step.w;
    if (gid.x >= atlas_w || gid.y >= atlas_h) {
        return;
    }

    uint packed = RC2D_JFA_EMPTY_SENTINEL;
    if (gid.x < active_w && gid.y < active_h) {
        float4 scene = rc2d_scene_map.Load(int3(int(gid.x), int(gid.y), 0));
        if (scene.a > 0.5) {
            packed = (gid.x & 0xFFFFu) | ((gid.y & 0xFFFFu) << 16u);
        }
    }
    jfa_seed_out.Store(gid.xy, packed);
}
