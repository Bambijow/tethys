struct Gi3dUpdateUniform_std140_0
{
    @align(16) grid_dims_count_0 : vec4<u32>,
    @align(16) counts_limits_0 : vec4<u32>,
    @align(16) frame_flags_0 : vec4<u32>,
    @align(16) trace_params_0 : vec4<f32>,
    @align(16) dir_light_dir_enabled_0 : vec4<f32>,
    @align(16) dir_light_radiance_pad_0 : vec4<f32>,
    @align(16) ambient_color_intensity_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : Gi3dUpdateUniform_std140_0;
struct GpuGi3dProbe_std430_0
{
    @align(16) pos_active_0 : vec4<f32>,
    @align(16) sh_r_0 : vec4<f32>,
    @align(16) sh_g_0 : vec4<f32>,
    @align(16) sh_b_0 : vec4<f32>,
    @align(16) reflection_ao_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read> prev_probes_0 : array<GpuGi3dProbe_std430_0>;

struct _MatrixStorage_float4x4_ColMajorstd430_0
{
    @align(16) data_0 : array<vec4<f32>, i32(4)>,
};

struct GpuSdfInstance_std430_0
{
    @align(16) world_to_local_0 : _MatrixStorage_float4x4_ColMajorstd430_0,
    @align(16) world_aabb_min_scale_0 : vec4<f32>,
    @align(16) world_aabb_max_flags_0 : vec4<f32>,
    @align(16) local_bounds_min_max_dist_0 : vec4<f32>,
    @align(16) local_bounds_max_pad_0 : vec4<f32>,
    @align(16) sdf_dims_offset_0 : vec4<u32>,
    @align(16) albedo_metallic_0 : vec4<f32>,
    @align(16) emissive_pad_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> sdf_instances_0 : array<GpuSdfInstance_std430_0>;

@binding(5) @group(0) var<storage, read_write> out_probes_0 : array<GpuGi3dProbe_std430_0>;

@binding(2) @group(0) var<storage, read> sdf_slab_0 : array<u32>;

struct GpuPunctualLight_std430_0
{
    @align(16) pos_range_0 : vec4<f32>,
    @align(16) color_intensity_0 : vec4<f32>,
    @align(16) dir_inner_cos_0 : vec4<f32>,
    @align(16) spot_outer_kind_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> punctual_lights_0 : array<GpuPunctualLight_std430_0>;

var<workgroup> wg_probe_pos_0 : array<vec3<f32>, i32(64)>;

var<workgroup> wg_slot_flag_0 : array<u32, i32(64)>;

var<workgroup> wg_culled_count_0 : u32;

var<workgroup> wg_any_active_0 : u32;

var<workgroup> wg_cull_bmin_0 : vec3<f32>;

var<workgroup> wg_cull_bmax_0 : vec3<f32>;

var<workgroup> wg_culled_ids_0 : array<u32, i32(64)>;

var<workgroup> wg_culled_dist2_0 : array<f32, i32(64)>;

fn safe_normalize_or_0( v_0 : vec3<f32>,  fallback_0 : vec3<f32>) -> vec3<f32>
{
    var len_sq_0 : f32 = dot(v_0, v_0);
    if((len_sq_0 > 9.999999960041972e-13f))
    {
        return v_0 * vec3<f32>(inverseSqrt(len_sq_0));
    }
    return fallback_0;
}

fn unpack_snorm16_half_0( word_0 : u32,  is_hi_0 : u32) -> f32
{
    var raw16_0 : u32;
    if(is_hi_0 != u32(0))
    {
        raw16_0 = (word_0 >> (u32(16)));
    }
    else
    {
        raw16_0 = (word_0 & (u32(65535)));
    }
    var signed16_0 : i32;
    if((raw16_0 >= u32(32768)))
    {
        signed16_0 = i32(raw16_0) - i32(65536);
    }
    else
    {
        signed16_0 = i32(raw16_0);
    }
    return clamp(f32(signed16_0) / 32767.0f, -1.0f, 1.0f);
}

fn sample_sdf_voxel_0( slab_offset_0 : u32,  nx_0 : u32,  ny_0 : u32,  x_0 : u32,  y_0 : u32,  z_0 : u32,  max_dist_m_0 : f32) -> f32
{
    var linear_idx_0 : u32 = x_0 + y_0 * nx_0 + z_0 * nx_0 * ny_0;
    return unpack_snorm16_half_0(sdf_slab_0[slab_offset_0 + ((linear_idx_0 >> (u32(1))))], (linear_idx_0 & (u32(1)))) * max_dist_m_0;
}

fn eval_instance_sdf_ws_0( _S1 : u32,  _S2 : vec3<f32>,  _S3 : vec3<f32>) -> f32
{
    var _S4 : vec4<f32> = sdf_instances_0[_S1].world_aabb_max_flags_0;
    var flags_0 : f32 = sdf_instances_0[_S1].world_aabb_max_flags_0.w;
    var is_closed_0 : bool = (flags_0 > 2.0f);
    var _S5 : vec4<f32> = sdf_instances_0[_S1].world_aabb_min_scale_0;
    var _S6 : f32 = max(sdf_instances_0[_S1].world_aabb_min_scale_0.w, 9.9999997473787516e-05f);
    if(!(flags_0 > 0.5f))
    {
        var wmax_0 : vec3<f32> = _S4.xyz;
        var _S7 : bool;
        if((all(((_S3 > (_S5.xyz))))))
        {
            _S7 = (all(((_S3 < wmax_0))));
        }
        else
        {
            _S7 = false;
        }
        if(_S7)
        {
            return 1.0e+06f;
        }
        var lmin_b_0 : vec3<f32> = sdf_instances_0[_S1].local_bounds_min_max_dist_0.xyz;
        var lmax_b_0 : vec3<f32> = sdf_instances_0[_S1].local_bounds_max_pad_0.xyz;
        var _S8 : vec3<f32> = vec3<f32>(0.5f);
        var q_0 : vec3<f32> = abs((((vec4<f32>(_S2, 1.0f)) * (mat4x4<f32>(sdf_instances_0[_S1].world_to_local_0.data_0[i32(0)][i32(0)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(1)][i32(0)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(2)][i32(0)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(3)][i32(0)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(0)][i32(1)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(1)][i32(1)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(2)][i32(1)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(3)][i32(1)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(0)][i32(2)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(1)][i32(2)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(2)][i32(2)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(3)][i32(2)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(0)][i32(3)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(1)][i32(3)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(2)][i32(3)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(3)][i32(3)])))).xyz - _S8 * (lmin_b_0 + lmax_b_0)) - max(_S8 * (lmax_b_0 - lmin_b_0), vec3<f32>(9.9999997473787516e-05f, 9.9999997473787516e-05f, 9.9999997473787516e-05f));
        return (length(max(q_0, vec3<f32>(0.0f, 0.0f, 0.0f))) + min(max(q_0.x, max(q_0.y, q_0.z)), 0.0f)) * _S6;
    }
    var p_local_0 : vec3<f32> = (((vec4<f32>(_S2, 1.0f)) * (mat4x4<f32>(sdf_instances_0[_S1].world_to_local_0.data_0[i32(0)][i32(0)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(1)][i32(0)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(2)][i32(0)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(3)][i32(0)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(0)][i32(1)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(1)][i32(1)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(2)][i32(1)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(3)][i32(1)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(0)][i32(2)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(1)][i32(2)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(2)][i32(2)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(3)][i32(2)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(0)][i32(3)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(1)][i32(3)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(2)][i32(3)], sdf_instances_0[_S1].world_to_local_0.data_0[i32(3)][i32(3)])))).xyz;
    var lmin_0 : vec3<f32> = sdf_instances_0[_S1].local_bounds_min_max_dist_0.xyz;
    var max_dist_0 : f32 = sdf_instances_0[_S1].local_bounds_min_max_dist_0.w;
    var lmax_0 : vec3<f32> = sdf_instances_0[_S1].local_bounds_max_pad_0.xyz;
    const _S9 : vec3<u32> = vec3<u32>(u32(1), u32(1), u32(1));
    var _S10 : vec3<u32> = max(sdf_instances_0[_S1].sdf_dims_offset_0.xyz, _S9);
    var slab_offset_1 : u32 = sdf_instances_0[_S1].sdf_dims_offset_0.w;
    var clamped_0 : vec3<f32> = clamp(p_local_0, lmin_0, lmax_0);
    var outside_dist_0 : f32 = length(p_local_0 - clamped_0);
    var _S11 : vec3<f32> = max(lmax_0 - lmin_0, vec3<f32>(9.99999997475242708e-07f, 9.99999997475242708e-07f, 9.99999997475242708e-07f));
    var _S12 : u32 = _S10.x;
    var _S13 : u32 = _S10.y;
    var dims_f_0 : vec3<f32> = vec3<f32>(f32(_S12), f32(_S13), f32(_S10.z));
    const _S14 : vec3<f32> = vec3<f32>(1.0f, 1.0f, 1.0f);
    const _S15 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
    var g_0 : vec3<f32> = clamp(clamp((clamped_0 - lmin_0) / _S11, _S15, _S14) * dims_f_0 - vec3<f32>(0.5f, 0.5f, 0.5f), _S15, max(dims_f_0 - _S14, _S15));
    var max_u_0 : vec3<u32> = _S10 - _S9;
    var _S16 : vec3<u32> = min(vec3<u32>(floor(g_0)), max_u_0);
    var _S17 : vec3<u32> = min(_S16 + _S9, max_u_0);
    var _S18 : u32 = _S16.x;
    var _S19 : u32 = _S16.y;
    var _S20 : u32 = _S16.z;
    var frac_0 : vec3<f32> = clamp(g_0 - vec3<f32>(f32(_S18), f32(_S19), f32(_S20)), _S15, _S14);
    var _S21 : u32 = _S17.x;
    var _S22 : u32 = _S17.y;
    var _S23 : u32 = _S17.z;
    var _S24 : f32 = frac_0.x;
    var _S25 : f32 = frac_0.y;
    var inside_dist_0 : f32 = mix(mix(mix(sample_sdf_voxel_0(slab_offset_1, _S12, _S13, _S18, _S19, _S20, max_dist_0), sample_sdf_voxel_0(slab_offset_1, _S12, _S13, _S21, _S19, _S20, max_dist_0), _S24), mix(sample_sdf_voxel_0(slab_offset_1, _S12, _S13, _S18, _S22, _S20, max_dist_0), sample_sdf_voxel_0(slab_offset_1, _S12, _S13, _S21, _S22, _S20, max_dist_0), _S24), _S25), mix(mix(sample_sdf_voxel_0(slab_offset_1, _S12, _S13, _S18, _S19, _S23, max_dist_0), sample_sdf_voxel_0(slab_offset_1, _S12, _S13, _S21, _S19, _S23, max_dist_0), _S24), mix(sample_sdf_voxel_0(slab_offset_1, _S12, _S13, _S18, _S22, _S23, max_dist_0), sample_sdf_voxel_0(slab_offset_1, _S12, _S13, _S21, _S22, _S23, max_dist_0), _S24), _S25), frac_0.z);
    var local_dist_0 : f32;
    if((outside_dist_0 > 0.0f))
    {
        var _S26 : f32 = max(inside_dist_0, 0.0f);
        local_dist_0 = sqrt(outside_dist_0 * outside_dist_0 + _S26 * _S26);
    }
    else
    {
        local_dist_0 = inside_dist_0;
    }
    if(!is_closed_0)
    {
        var voxel_size_0 : vec3<f32> = _S11 / dims_f_0;
        local_dist_0 = local_dist_0 - 0.5f * min(voxel_size_0.x, min(voxel_size_0.y, voxel_size_0.z));
    }
    return local_dist_0 * _S6;
}

fn trace_shadow_visibility_0( shadow_origin_0 : vec3<f32>,  shadow_dir_0 : vec3<f32>,  max_dist_1 : f32,  culled_count_0 : u32) -> f32
{
    var _S27 : bool;
    if(culled_count_0 == u32(0))
    {
        _S27 = true;
    }
    else
    {
        _S27 = (max_dist_1 <= 0.039999999105930328f);
    }
    if(_S27)
    {
        return 1.0f;
    }
    var step_0 : u32 = u32(0);
    var t_0 : f32 = 0.039999999105930328f;
    loop
    {
        if((step_0 < u32(12)))
        {
        }
        else
        {
            break;
        }
        if((t_0 >= max_dist_1))
        {
            return 1.0f;
        }
        var _S28 : vec3<f32> = shadow_origin_0 + shadow_dir_0 * vec3<f32>(t_0);
        var k_0 : u32 = u32(0);
        var min_d_0 : f32 = 1.0e+06f;
        loop
        {
            if((k_0 < culled_count_0))
            {
            }
            else
            {
                break;
            }
            var _S29 : f32 = min(min_d_0, eval_instance_sdf_ws_0(wg_culled_ids_0[k_0], _S28, shadow_origin_0));
            k_0 = k_0 + u32(1);
            min_d_0 = _S29;
        }
        if((min_d_0 <= 0.014999999664723873f))
        {
            return 0.0f;
        }
        var _S30 : f32 = t_0 + max(min_d_0, 0.019999999552965164f);
        step_0 = step_0 + u32(1);
        t_0 = _S30;
    }
    return 1.0f;
}

fn evaluate_punctual_direct_at_hit_0( light_0 : ptr<function, GpuPunctualLight_std430_0>,  hit_pos_0 : vec3<f32>,  hit_n_0 : vec3<f32>,  shadow_origin_1 : vec3<f32>,  culled_count_1 : u32) -> vec3<f32>
{
    var _S31 : vec3<f32> = (*light_0).pos_range_0.xyz;
    var to_light_0 : vec3<f32> = _S31 - hit_pos_0;
    var dist_sq_0 : f32 = dot(to_light_0, to_light_0);
    var range_0 : f32 = (*light_0).pos_range_0.w;
    var _S32 : bool;
    if((range_0 <= 9.9999997473787516e-06f))
    {
        _S32 = true;
    }
    else
    {
        _S32 = (dist_sq_0 >= (range_0 * range_0));
    }
    if(_S32)
    {
        return vec3<f32>(0.0f, 0.0f, 0.0f);
    }
    var dist_0 : f32 = sqrt(dist_sq_0);
    var l_dir_0 : vec3<f32> = to_light_0 / vec3<f32>(max(dist_0, 9.9999997473787516e-06f));
    var _S33 : f32 = max(dot(hit_n_0, l_dir_0), 0.0f);
    if((_S33 <= 0.0f))
    {
        return vec3<f32>(0.0f, 0.0f, 0.0f);
    }
    var ratio_0 : f32 = dist_0 / range_0;
    var ratio2_0 : f32 = ratio_0 * ratio_0;
    var window_0 : f32 = clamp(1.0f - ratio2_0 * ratio2_0, 0.0f, 1.0f);
    var atten_0 : f32 = window_0 * window_0 / (1.0f + dist_sq_0);
    var _S34 : vec4<f32> = (*light_0).spot_outer_kind_0;
    var atten_1 : f32;
    if((((*light_0).spot_outer_kind_0.y) > 0.5f))
    {
        var outer_cos_0 : f32 = _S34.x;
        atten_1 = atten_0 * smoothstep(outer_cos_0, max((*light_0).dir_inner_cos_0.w, outer_cos_0 + 9.9999997473787516e-06f), dot(- l_dir_0, safe_normalize_or_0((*light_0).dir_inner_cos_0.xyz, vec3<f32>(0.0f, -1.0f, 0.0f))));
    }
    else
    {
        atten_1 = atten_0;
    }
    var _S35 : vec4<f32> = (*light_0).color_intensity_0;
    var lum_0 : f32 = (*light_0).color_intensity_0.w * atten_1 * _S33;
    if((lum_0 <= 9.9999997473787516e-05f))
    {
        return vec3<f32>(0.0f, 0.0f, 0.0f);
    }
    var shadow_to_light_0 : vec3<f32> = _S31 - shadow_origin_1;
    var shadow_dist_0 : f32 = length(shadow_to_light_0);
    return _S35.xyz * vec3<f32>((lum_0 * trace_shadow_visibility_0(shadow_origin_1, shadow_to_light_0 / vec3<f32>(max(shadow_dist_0, 9.9999997473787516e-06f)), max(shadow_dist_0 - 0.05000000074505806f, 0.0f), culled_count_1)));
}

fn sanitize_hdr_channel_0( v_1 : f32) -> f32
{
    var _S36 : bool;
    if((v_1 > 0.0f))
    {
        _S36 = (v_1 < 65504.0f);
    }
    else
    {
        _S36 = false;
    }
    var _S37 : f32;
    if(_S36)
    {
        _S37 = v_1;
    }
    else
    {
        if((v_1 >= 65504.0f))
        {
            _S37 = 65504.0f;
        }
        else
        {
            _S37 = 0.0f;
        }
    }
    return _S37;
}

fn sanitize_hdr3_0( rgb_0 : vec3<f32>) -> vec3<f32>
{
    return vec3<f32>(sanitize_hdr_channel_0(rgb_0.x), sanitize_hdr_channel_0(rgb_0.y), sanitize_hdr_channel_0(rgb_0.z));
}

struct GpuGi3dProbe_0
{
     pos_active_0 : vec4<f32>,
     sh_r_0 : vec4<f32>,
     sh_g_0 : vec4<f32>,
     sh_b_0 : vec4<f32>,
     reflection_ao_0 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn cs_gi3d_probe_update(@builtin(global_invocation_id) gid_0 : vec3<u32>, @builtin(local_invocation_index) local_idx_0 : u32)
{
    var did_hit_0 : bool;
    var s_0 : u32;
    var k_1 : u32;
    var worst_slot_0 : u32;
    var worst_d2_0 : f32;
    var hit_t_0 : f32;
    var probe_count_0 : u32 = params_0.grid_dims_count_0.w;
    var _S38 : u32 = params_0.counts_limits_0.x;
    var _S39 : u32 = min(params_0.counts_limits_0.y, u32(128));
    var rays_per_probe_0 : u32 = clamp(params_0.counts_limits_0.z, u32(8), u32(64));
    var _S40 : u32 = clamp(params_0.counts_limits_0.w, u32(4), u32(32));
    var _S41 : f32 = max(params_0.trace_params_0.x, 0.5f);
    var hysteresis_alpha_0 : f32 = clamp(params_0.trace_params_0.y, 0.0f, 1.0f);
    var probe_idx_0 : u32 = gid_0.x;
    var prev_probe_0 : GpuGi3dProbe_0;
    const _S42 : vec4<f32> = vec4<f32>(0.0f, 0.0f, 0.0f, 0.0f);
    prev_probe_0.pos_active_0 = _S42;
    prev_probe_0.sh_r_0 = _S42;
    prev_probe_0.sh_g_0 = _S42;
    prev_probe_0.sh_b_0 = _S42;
    prev_probe_0.reflection_ao_0 = vec4<f32>(0.0f, 0.0f, 0.0f, 1.0f);
    var in_range_0 : bool = (probe_idx_0 < probe_count_0);
    if(in_range_0)
    {
        var _S43 : GpuGi3dProbe_std430_0 = prev_probes_0[probe_idx_0];
        prev_probe_0.pos_active_0 = _S43.pos_active_0;
        prev_probe_0.sh_r_0 = _S43.sh_r_0;
        prev_probe_0.sh_g_0 = _S43.sh_g_0;
        prev_probe_0.sh_b_0 = _S43.sh_b_0;
        prev_probe_0.reflection_ao_0 = _S43.reflection_ao_0;
    }
    var is_active_0 : bool;
    if(in_range_0)
    {
        is_active_0 = ((prev_probe_0.pos_active_0.w) > 0.5f);
    }
    else
    {
        is_active_0 = false;
    }
    wg_probe_pos_0[local_idx_0] = prev_probe_0.pos_active_0.xyz;
    var base_0 : u32;
    if(is_active_0)
    {
        base_0 = u32(1);
    }
    else
    {
        base_0 = u32(0);
    }
    wg_slot_flag_0[local_idx_0] = base_0;
    var _S44 : bool = local_idx_0 == u32(0);
    if(_S44)
    {
        wg_culled_count_0 = u32(0);
        wg_any_active_0 = u32(0);
    }
    workgroupBarrier();
    var overlaps_0 : u32;
    var acc_refl_0 : vec3<f32>;
    var ray_radiance_0 : vec3<f32>;
    if(_S44)
    {
        const _S45 : vec3<f32> = vec3<f32>(1.00000001504746622e+30f, 1.00000001504746622e+30f, 1.00000001504746622e+30f);
        const _S46 : vec3<f32> = vec3<f32>(-1.00000001504746622e+30f, -1.00000001504746622e+30f, -1.00000001504746622e+30f);
        base_0 = u32(0);
        acc_refl_0 = _S45;
        ray_radiance_0 = _S46;
        overlaps_0 = u32(0);
        loop
        {
            if((base_0 < u32(64)))
            {
            }
            else
            {
                break;
            }
            if((wg_slot_flag_0[base_0]) != u32(0))
            {
                var _S47 : vec3<f32> = max(ray_radiance_0, wg_probe_pos_0[base_0]);
                acc_refl_0 = min(acc_refl_0, wg_probe_pos_0[base_0]);
                ray_radiance_0 = _S47;
                overlaps_0 = u32(1);
            }
            base_0 = base_0 + u32(1);
        }
        var expand_0 : vec3<f32> = vec3<f32>(_S41, _S41, _S41);
        wg_cull_bmin_0 = acc_refl_0 - expand_0;
        wg_cull_bmax_0 = ray_radiance_0 + expand_0;
        wg_any_active_0 = overlaps_0;
    }
    workgroupBarrier();
    base_0 = u32(0);
    loop
    {
        if((base_0 < _S38))
        {
        }
        else
        {
            break;
        }
        var inst_idx_0 : u32 = base_0 + local_idx_0;
        if(wg_any_active_0 != u32(0))
        {
            did_hit_0 = (inst_idx_0 < _S38);
        }
        else
        {
            did_hit_0 = false;
        }
        if(did_hit_0)
        {
            var imin_0 : vec3<f32> = sdf_instances_0[inst_idx_0].world_aabb_min_scale_0.xyz;
            var _S48 : bool;
            if((all((((sdf_instances_0[inst_idx_0].world_aabb_max_flags_0.xyz) >= wg_cull_bmin_0)))))
            {
                _S48 = (all(((imin_0 <= wg_cull_bmax_0))));
            }
            else
            {
                _S48 = false;
            }
            if(_S48)
            {
                overlaps_0 = u32(1);
            }
            else
            {
                overlaps_0 = u32(0);
            }
        }
        else
        {
            overlaps_0 = u32(0);
        }
        wg_slot_flag_0[local_idx_0] = overlaps_0;
        workgroupBarrier();
        if(_S44)
        {
            var _S49 : vec3<f32> = vec3<f32>(0.5f) * (wg_cull_bmin_0 + wg_cull_bmax_0);
            k_1 = u32(0);
            loop
            {
                if((k_1 < u32(64)))
                {
                }
                else
                {
                    break;
                }
                if((wg_slot_flag_0[k_1]) != u32(0))
                {
                    var idx_0 : u32 = base_0 + k_1;
                    var _S50 : vec3<f32> = max(sdf_instances_0[idx_0].world_aabb_min_scale_0.xyz - _S49, max(_S49 - sdf_instances_0[idx_0].world_aabb_max_flags_0.xyz, vec3<f32>(0.0f, 0.0f, 0.0f)));
                    var d2_0 : f32 = dot(_S50, _S50);
                    if((wg_culled_count_0 < u32(64)))
                    {
                        wg_culled_ids_0[wg_culled_count_0] = idx_0;
                        wg_culled_dist2_0[wg_culled_count_0] = d2_0;
                        wg_culled_count_0 = wg_culled_count_0 + u32(1);
                    }
                    else
                    {
                        s_0 = u32(1);
                        worst_d2_0 = wg_culled_dist2_0[u32(0)];
                        worst_slot_0 = u32(0);
                        loop
                        {
                            if((s_0 < u32(64)))
                            {
                            }
                            else
                            {
                                break;
                            }
                            var _S51 : u32 = s_0;
                            if(((wg_culled_dist2_0[_S51]) > worst_d2_0))
                            {
                                worst_d2_0 = wg_culled_dist2_0[_S51];
                                worst_slot_0 = s_0;
                            }
                            s_0 = s_0 + u32(1);
                        }
                        if((d2_0 < worst_d2_0))
                        {
                            wg_culled_ids_0[worst_slot_0] = idx_0;
                            wg_culled_dist2_0[worst_slot_0] = d2_0;
                        }
                    }
                }
                k_1 = k_1 + u32(1);
            }
        }
        workgroupBarrier();
        base_0 = base_0 + u32(64);
    }
    if(!in_range_0)
    {
        return;
    }
    if(!is_active_0)
    {
        var inactive_out_0 : GpuGi3dProbe_0;
        inactive_out_0.pos_active_0 = vec4<f32>(prev_probe_0.pos_active_0.xyz, 0.0f);
        inactive_out_0.sh_r_0 = _S42;
        inactive_out_0.sh_g_0 = _S42;
        inactive_out_0.sh_b_0 = _S42;
        inactive_out_0.reflection_ao_0 = _S42;
        out_probes_0[probe_idx_0].pos_active_0 = inactive_out_0.pos_active_0;
        out_probes_0[probe_idx_0].sh_r_0 = inactive_out_0.sh_r_0;
        out_probes_0[probe_idx_0].sh_g_0 = inactive_out_0.sh_g_0;
        out_probes_0[probe_idx_0].sh_b_0 = inactive_out_0.sh_b_0;
        out_probes_0[probe_idx_0].reflection_ao_0 = inactive_out_0.reflection_ao_0;
        return;
    }
    var _S52 : u32 = min(wg_culled_count_0, u32(64));
    var probe_pos_0 : vec3<f32> = prev_probe_0.pos_active_0.xyz;
    var _S53 : vec3<f32> = params_0.ambient_color_intensity_0.xyz * vec3<f32>(max(params_0.ambient_color_intensity_0.w, 0.0f));
    var _S54 : bool = ((params_0.dir_light_dir_enabled_0.w) > 0.5f);
    var _S55 : vec3<f32> = safe_normalize_or_0(- params_0.dir_light_dir_enabled_0.xyz, vec3<f32>(0.0f, 1.0f, 0.0f));
    var _S56 : vec3<f32> = params_0.dir_light_radiance_pad_0.xyz;
    if((hysteresis_alpha_0 >= 0.99900001287460327f))
    {
        worst_d2_0 = 0.0f;
    }
    else
    {
        worst_d2_0 = f32(((params_0.frame_flags_0.x) & (u32(63)))) * 2.3999631404876709f;
    }
    var _S57 : f32 = max(min(_S41 * 0.34999999403953552f, 2.5f), 0.25f);
    const _S58 : vec3<f32> = vec3<f32>(0.0f, 0.0f, 0.0f);
    var rays_f_0 : f32 = f32(rays_per_probe_0);
    overlaps_0 = u32(0);
    var acc_sh_r_0 : vec4<f32> = _S42;
    var acc_sh_g_0 : vec4<f32> = _S42;
    var acc_sh_b_0 : vec4<f32> = _S42;
    acc_refl_0 = _S58;
    var acc_ao_0 : f32 = 0.0f;
    loop
    {
        if((overlaps_0 < rays_per_probe_0))
        {
        }
        else
        {
            break;
        }
        var _S59 : f32 = f32(overlaps_0);
        var z_cos_0 : f32 = 1.0f - 2.0f * (_S59 + 0.5f) / rays_f_0;
        var r_sin_0 : f32 = sqrt(max(1.0f - z_cos_0 * z_cos_0, 0.0f));
        var phi_0 : f32 = _S59 * 2.3999631404876709f + worst_d2_0;
        var _S60 : f32 = r_sin_0 * cos(phi_0);
        var _S61 : f32 = r_sin_0 * sin(phi_0);
        var ray_dir_0 : vec3<f32> = vec3<f32>(_S60, z_cos_0, _S61);
        s_0 = u32(0);
        var t_1 : f32 = 0.039999999105930328f;
        loop
        {
            if((s_0 < _S40))
            {
            }
            else
            {
                did_hit_0 = false;
                k_1 = u32(0);
                hit_t_0 = _S41;
                break;
            }
            if((t_1 >= _S41))
            {
                is_active_0 = true;
            }
            else
            {
                is_active_0 = _S52 == u32(0);
            }
            if(is_active_0)
            {
                did_hit_0 = false;
                k_1 = u32(0);
                hit_t_0 = _S41;
                break;
            }
            var _S62 : vec3<f32> = probe_pos_0 + ray_dir_0 * vec3<f32>(t_1);
            k_1 = u32(0);
            hit_t_0 = 1.0e+06f;
            worst_slot_0 = u32(0);
            loop
            {
                if((k_1 < _S52))
                {
                }
                else
                {
                    break;
                }
                var cand_id_0 : u32 = wg_culled_ids_0[k_1];
                var _S63 : f32 = eval_instance_sdf_ws_0(wg_culled_ids_0[k_1], _S62, probe_pos_0);
                if((_S63 < hit_t_0))
                {
                    hit_t_0 = _S63;
                    worst_slot_0 = cand_id_0;
                }
                k_1 = k_1 + u32(1);
            }
            if((hit_t_0 <= 0.014999999664723873f))
            {
                did_hit_0 = true;
                k_1 = worst_slot_0;
                hit_t_0 = t_1;
                break;
            }
            var _S64 : f32 = t_1 + max(hit_t_0, 0.014999999664723873f);
            s_0 = s_0 + u32(1);
            t_1 = _S64;
        }
        var ray_ao_0 : f32;
        if(did_hit_0)
        {
            var _S65 : u32 = k_1;
            var hit_pos_1 : vec3<f32> = probe_pos_0 + ray_dir_0 * vec3<f32>(hit_t_0);
            var _S66 : vec3<f32> = - ray_dir_0;
            var hit_n_1 : vec3<f32> = safe_normalize_or_0(vec3<f32>(1.0f, -1.0f, -1.0f) * vec3<f32>(eval_instance_sdf_ws_0(k_1, hit_pos_1 + vec3<f32>(0.02500000037252903f, -0.02500000037252903f, -0.02500000037252903f), probe_pos_0)) + vec3<f32>(-1.0f, -1.0f, 1.0f) * vec3<f32>(eval_instance_sdf_ws_0(k_1, hit_pos_1 + vec3<f32>(-0.02500000037252903f, -0.02500000037252903f, 0.02500000037252903f), probe_pos_0)) + vec3<f32>(-1.0f, 1.0f, -1.0f) * vec3<f32>(eval_instance_sdf_ws_0(k_1, hit_pos_1 + vec3<f32>(-0.02500000037252903f, 0.02500000037252903f, -0.02500000037252903f), probe_pos_0)) + vec3<f32>(eval_instance_sdf_ws_0(k_1, hit_pos_1 + vec3<f32>(0.02500000037252903f, 0.02500000037252903f, 0.02500000037252903f), probe_pos_0)), _S66);
            if(((dot(hit_n_1, _S66)) < 0.0f))
            {
                ray_radiance_0 = - hit_n_1;
            }
            else
            {
                ray_radiance_0 = hit_n_1;
            }
            var shadow_origin_2 : vec3<f32> = hit_pos_1 + ray_radiance_0 * vec3<f32>(0.05000000074505806f);
            var direct_irradiance_0 : vec3<f32>;
            if(_S54)
            {
                var _S67 : f32 = max(dot(ray_radiance_0, _S55), 0.0f);
                if((_S67 > 0.0f))
                {
                    direct_irradiance_0 = _S56 * vec3<f32>((_S67 * trace_shadow_visibility_0(shadow_origin_2, _S55, _S41, _S52)));
                }
                else
                {
                    direct_irradiance_0 = _S58;
                }
            }
            else
            {
                direct_irradiance_0 = _S58;
            }
            worst_slot_0 = u32(0);
            var direct_irradiance_1 : vec3<f32> = direct_irradiance_0;
            loop
            {
                if((worst_slot_0 < _S39))
                {
                }
                else
                {
                    break;
                }
                var _S68 : GpuPunctualLight_std430_0 = punctual_lights_0[worst_slot_0];
                var _S69 : vec3<f32> = evaluate_punctual_direct_at_hit_0(&(_S68), hit_pos_1, ray_radiance_0, shadow_origin_2, _S52);
                var _S70 : vec3<f32> = direct_irradiance_1 + _S69;
                worst_slot_0 = worst_slot_0 + u32(1);
                direct_irradiance_1 = _S70;
            }
            var diffuse_albedo_0 : vec3<f32> = clamp(sdf_instances_0[_S65].albedo_metallic_0.xyz, _S58, vec3<f32>(1.0f, 1.0f, 1.0f)) * vec3<f32>((1.0f - clamp(sdf_instances_0[_S65].albedo_metallic_0.w, 0.0f, 1.0f)));
            var _S71 : f32 = clamp(hit_t_0 / _S57, 0.0f, 1.0f);
            ray_radiance_0 = sanitize_hdr3_0(diffuse_albedo_0 * (direct_irradiance_1 * vec3<f32>(0.31830987334251404f)) + sdf_instances_0[_S65].emissive_pad_0.xyz + _S53 * vec3<f32>((0.25f * (0.5f + 0.5f * ray_radiance_0.y))) * diffuse_albedo_0);
            ray_ao_0 = _S71;
        }
        else
        {
            ray_radiance_0 = sanitize_hdr3_0(_S53 * vec3<f32>(mix(0.75f, 1.1499999761581421f, clamp(0.5f + 0.5f * z_cos_0, 0.0f, 1.0f))));
            ray_ao_0 = 1.0f;
        }
        var sh_basis_0 : vec4<f32> = vec4<f32>(1.0f, _S60, z_cos_0, _S61);
        var _S72 : vec4<f32> = acc_sh_r_0 + sh_basis_0 * vec4<f32>(ray_radiance_0.x);
        var _S73 : vec4<f32> = acc_sh_g_0 + sh_basis_0 * vec4<f32>(ray_radiance_0.y);
        var _S74 : vec4<f32> = acc_sh_b_0 + sh_basis_0 * vec4<f32>(ray_radiance_0.z);
        var _S75 : vec3<f32> = acc_refl_0 + ray_radiance_0;
        var _S76 : f32 = acc_ao_0 + ray_ao_0;
        overlaps_0 = overlaps_0 + u32(1);
        acc_sh_r_0 = _S72;
        acc_sh_g_0 = _S73;
        acc_sh_b_0 = _S74;
        acc_refl_0 = _S75;
        acc_ao_0 = _S76;
    }
    var inv_rays_0 : f32 = 1.0f / rays_f_0;
    var _S77 : vec4<f32> = vec4<f32>(inv_rays_0);
    var curr_sh_r_0 : vec4<f32> = acc_sh_r_0 * _S77;
    var curr_sh_g_0 : vec4<f32> = acc_sh_g_0 * _S77;
    var curr_sh_b_0 : vec4<f32> = acc_sh_b_0 * _S77;
    var curr_refl_ao_0 : vec4<f32> = vec4<f32>(sanitize_hdr3_0(acc_refl_0 * vec3<f32>(inv_rays_0)), clamp(acc_ao_0 * inv_rays_0, 0.0f, 1.0f));
    if((params_0.frame_flags_0.y) != u32(0))
    {
        did_hit_0 = (hysteresis_alpha_0 < 0.99989998340606689f);
    }
    else
    {
        did_hit_0 = false;
    }
    var out_p_0 : GpuGi3dProbe_0;
    out_p_0.pos_active_0 = vec4<f32>(probe_pos_0, 1.0f);
    if(did_hit_0)
    {
        var _S78 : vec4<f32> = vec4<f32>(hysteresis_alpha_0);
        out_p_0.sh_r_0 = prev_probe_0.sh_r_0 + (curr_sh_r_0 - prev_probe_0.sh_r_0) * _S78;
        out_p_0.sh_g_0 = prev_probe_0.sh_g_0 + (curr_sh_g_0 - prev_probe_0.sh_g_0) * _S78;
        out_p_0.sh_b_0 = prev_probe_0.sh_b_0 + (curr_sh_b_0 - prev_probe_0.sh_b_0) * _S78;
        out_p_0.reflection_ao_0 = prev_probe_0.reflection_ao_0 + (curr_refl_ao_0 - prev_probe_0.reflection_ao_0) * _S78;
    }
    else
    {
        out_p_0.sh_r_0 = curr_sh_r_0;
        out_p_0.sh_g_0 = curr_sh_g_0;
        out_p_0.sh_b_0 = curr_sh_b_0;
        out_p_0.reflection_ao_0 = curr_refl_ao_0;
    }
    out_probes_0[probe_idx_0].pos_active_0 = out_p_0.pos_active_0;
    out_probes_0[probe_idx_0].sh_r_0 = out_p_0.sh_r_0;
    out_probes_0[probe_idx_0].sh_g_0 = out_p_0.sh_g_0;
    out_probes_0[probe_idx_0].sh_b_0 = out_p_0.sh_b_0;
    out_probes_0[probe_idx_0].reflection_ao_0 = out_p_0.reflection_ao_0;
    return;
}

