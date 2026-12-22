// Canonical Slang-Core Radiance Cascades 2D Jump Flood Algorithm Step (`rc2d_jfa_step.slang`).
//
// Evaluates the 3x3 JFA neighborhood at `(-step, 0, +step)` strictly clamped inside `[0, active_w) x
// [0, active_h)` over WebGPU Core `R32Uint` packed integer seed coordinates, selecting the seed
// minimizing exact squared Euclidean distance (`dx*dx + dy*dy`). Padded atlas margins stay
// `0xFFFFFFFFu`. Strictly WebGPU Core (`Capabilities::empty()`) portable.

static const uint RC2D_JFA_EMPTY_SENTINEL = 0xFFFFFFFFu;

struct Rc2dJfaUniform {
    uint4 size_step; // [active_w, active_h, atlas_w, atlas_h]
    uint4 params;    // [step_size, pass_index, 0u, 0u]
};

[[vk::binding(0, 0)]] ConstantBuffer<Rc2dJfaUniform> jfa;
[[vk::binding(1, 0)]] [[vk::image_format("unknown")]] Texture2D<uint> jfa_seed_in;
[[vk::binding(2, 0)]] [format("r32ui")] WTexture2D<uint> jfa_seed_out;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_rc2d_jfa_step(uint3 gid : SV_DispatchThreadID) {
    uint active_w = jfa.size_step.x;
    uint active_h = jfa.size_step.y;
    uint atlas_w = jfa.size_step.z;
    uint atlas_h = jfa.size_step.w;
    if (gid.x >= atlas_w || gid.y >= atlas_h) {
        return;
    }
    if (gid.x >= active_w || gid.y >= active_h) {
        jfa_seed_out.Store(gid.xy, RC2D_JFA_EMPTY_SENTINEL);
        return;
    }

    int step = int(max(jfa.params.x, 1u));
    int px = int(gid.x);
    int py = int(gid.y);
    int aw = int(active_w);
    int ah = int(active_h);

    uint best_seed = RC2D_JFA_EMPTY_SENTINEL;
    uint best_dist_sq = 0xFFFFFFFFu;

    for (int oy = -1; oy <= 1; oy = oy + 1) {
        int ny = py + oy * step;
        if (ny < 0 || ny >= ah) {
            continue;
        }
        for (int ox = -1; ox <= 1; ox = ox + 1) {
            int nx = px + ox * step;
            if (nx < 0 || nx >= aw) {
                continue;
            }
            uint cand = jfa_seed_in.Load(int3(nx, ny, 0));
            if (cand != RC2D_JFA_EMPTY_SENTINEL) {
                uint sx = cand & 0xFFFFu;
                uint sy = cand >> 16u;
                uint adx = (sx >= gid.x) ? (sx - gid.x) : (gid.x - sx);
                uint ady = (sy >= gid.y) ? (sy - gid.y) : (gid.y - sy);
                uint dist_sq = adx * adx + ady * ady;
                if (dist_sq < best_dist_sq) {
                    best_dist_sq = dist_sq;
                    best_seed = cand;
                }
            }
        }
    }

    jfa_seed_out.Store(gid.xy, best_seed);
}
