// Directional Cascaded Shadow Map caster shaders for static/skinned 3D meshes and
// two-sided alpha-tested 2D/HD-2D Sprite-Cards.
//
// Prepended at shader module creation with `SHARED_ABI_WGSL`, `GROUP0_SHADOW_PASS_WGSL`,
// and `GROUP2_SPRITE_INSTANCE_WGSL` from `crate::pipeline::uniforms`.
//
// Pipeline layout bindings:
// - Mesh shadow caster pipelines (`vs_mesh_shadow`, depth-only):
//     @group(0) = SharedPipelineLayouts::shadow_pass_layout (dynamic ShadowCascadePassUniform)
//     @group(1) = SharedPipelineLayouts::mesh_instance_layout (dynamic MeshInstanceUniform + SkinningPaletteUniform)
// - Sprite-Card shadow caster pipeline (`vs_sprite_shadow` + `fs_sprite_shadow`, cull_mode: None):
//     @group(0) = SharedPipelineLayouts::shadow_pass_layout (dynamic ShadowCascadePassUniform)
//     @group(1) = empty bind group layout (unused by sprite entry points)
//     @group(2) = SharedPipelineLayouts::sprite_instance_layout (dynamic SpriteCardGpuInstance + textures + sampler)

@group(1) @binding(0) var<uniform> instance: MeshInstanceUniform;
@group(1) @binding(1) var<uniform> skinning: SkinningPaletteUniform;

struct SpriteShadowOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_mesh_shadow(v: GpuVertexInput) -> @builtin(position) vec4<f32> {
    var local_pos = vec4<f32>(v.pos, 1.0);
    if (instance.skin_flags.x != 0u) {
        let w_sum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
        if (w_sum > 1e-6) {
            let nw = v.weights / w_sum;
            let joint_offset = instance.skin_flags.y;
            let max_idx = MAX_SKIN_JOINTS - 1u;
            let j0 = min(joint_offset + v.joints.x, max_idx);
            let j1 = min(joint_offset + v.joints.y, max_idx);
            let j2 = min(joint_offset + v.joints.z, max_idx);
            let j3 = min(joint_offset + v.joints.w, max_idx);

            let skin_mat = skinning.joints[j0] * nw.x
                + skinning.joints[j1] * nw.y
                + skinning.joints[j2] * nw.z
                + skinning.joints[j3] * nw.w;
            local_pos = skin_mat * local_pos;
        }
    }

    let world_pos = instance.model * local_pos;
    return shadow_pass.light_view_proj * world_pos;
}

@vertex
fn vs_sprite_shadow(@builtin(vertex_index) vid: u32) -> SpriteShadowOut {
    // Two CCW triangles covering unit quad [0, 1] x [0, 1] (bottom-left -> top-right).
    var corner: vec2<f32>;
    switch (vid) {
        case 0u: { corner = vec2<f32>(0.0, 0.0); }
        case 1u: { corner = vec2<f32>(1.0, 0.0); }
        case 2u: { corner = vec2<f32>(1.0, 1.0); }
        case 3u: { corner = vec2<f32>(0.0, 0.0); }
        case 4u: { corner = vec2<f32>(1.0, 1.0); }
        default: { corner = vec2<f32>(0.0, 1.0); }
    }

    let size = sprite.size_pivot.xy;
    let pivot = sprite.size_pivot.zw;
    let local_xy = (corner - pivot) * size;

    let origin = sprite.model[3].xyz;
    let scale_x = max(length(sprite.model[0].xyz), 1e-6);
    let scale_y = max(length(sprite.model[1].xyz), 1e-6);
    let billboard_mode = sprite.flags.x;

    var world_pos: vec3<f32>;
    if (billboard_mode == BILLBOARD_MODE_SPHERICAL) {
        let basis_right = shadow_pass.camera_right.xyz * scale_x;
        let basis_up = shadow_pass.camera_up.xyz * scale_y;
        world_pos = origin + basis_right * local_xy.x + basis_up * local_xy.y;
    } else if (billboard_mode == BILLBOARD_MODE_CYLINDRICAL_Y) {
        let cr = vec3<f32>(shadow_pass.camera_right.x, 0.0, shadow_pass.camera_right.z);
        let cr_len_sq = dot(cr, cr);
        var cyl_right = vec3<f32>(1.0, 0.0, 0.0);
        if (cr_len_sq > 1e-12) {
            cyl_right = cr * inverseSqrt(cr_len_sq);
        }
        let up_axis = vec3<f32>(0.0, 1.0, 0.0);
        world_pos = origin + (cyl_right * scale_x) * local_xy.x + (up_axis * scale_y) * local_xy.y;
    } else {
        world_pos = (sprite.model * vec4<f32>(local_xy.x, local_xy.y, 0.0, 1.0)).xyz;
    }

    let flip_bits = sprite.flags.y;
    var u_t = corner.x;
    var v_t = 1.0 - corner.y;
    if ((flip_bits & SPRITE_FLIP_X_BIT) != 0u) {
        u_t = 1.0 - u_t;
    }
    if ((flip_bits & SPRITE_FLIP_Y_BIT) != 0u) {
        v_t = 1.0 - v_t;
    }

    let uv = vec2<f32>(
        mix(sprite.uv_rect.x, sprite.uv_rect.z, u_t),
        mix(sprite.uv_rect.y, sprite.uv_rect.w, v_t),
    );

    var out: SpriteShadowOut;
    out.clip_pos = shadow_pass.light_view_proj * vec4<f32>(world_pos, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_sprite_shadow(in: SpriteShadowOut) {
    let alpha_mode = sprite.flags.w;
    if (alpha_mode == ALPHA_MODE_MASK) {
        let sampled = textureSampleLevel(sprite_albedo_tex, sprite_sampler, in.uv, 0.0);
        let alpha = sampled.a * sprite.tint.a;
        let cutoff = sprite.emissive_alpha_cutoff.w;
        if (alpha < cutoff) {
            discard;
        }
    } else if (alpha_mode == ALPHA_MODE_BLEND) {
        let sampled = textureSampleLevel(sprite_albedo_tex, sprite_sampler, in.uv, 0.0);
        let alpha = sampled.a * sprite.tint.a;
        if (alpha < 0.5) {
            discard;
        }
    }
}
