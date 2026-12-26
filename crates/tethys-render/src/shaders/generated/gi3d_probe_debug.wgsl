struct _MatrixStorage_float4x4_ColMajorstd140_0
{
    @align(16) data_0 : array<vec4<f32>, i32(4)>,
};

struct Gi3dDebugUniform_std140_0
{
    @align(16) view_proj_0 : _MatrixStorage_float4x4_ColMajorstd140_0,
    @align(16) camera_pos_radius_0 : vec4<f32>,
    @align(16) counts_flags_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> debug_params_0 : Gi3dDebugUniform_std140_0;
struct GpuGi3dProbe_std430_0
{
    @align(16) pos_active_0 : vec4<f32>,
    @align(16) sh_r_0 : vec4<f32>,
    @align(16) sh_g_0 : vec4<f32>,
    @align(16) sh_b_0 : vec4<f32>,
    @align(16) reflection_ao_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> debug_probes_0 : array<GpuGi3dProbe_std430_0>;

fn sphere_unit_point_0( lat_step_0 : u32,  lon_step_0 : u32) -> vec3<f32>
{
    var phi_0 : f32 = 3.1415927410125732f * (f32(lat_step_0) / 8.0f);
    var theta_0 : f32 = 6.2831854820251465f * (f32(lon_step_0) / 16.0f);
    var sin_phi_0 : f32 = sin(phi_0);
    return vec3<f32>(sin_phi_0 * cos(theta_0), cos(phi_0), sin_phi_0 * sin(theta_0));
}

struct ProbeDebugVaryings_0
{
    @builtin(position) clip_pos_0 : vec4<f32>,
    @location(0) world_pos_0 : vec3<f32>,
    @location(1) sphere_normal_0 : vec3<f32>,
    @interpolate(flat) @location(2) probe_idx_0 : u32,
};

@vertex
fn vs_gi3d_probe_debug(@builtin(vertex_index) vertex_id_0 : u32, @builtin(instance_index) instance_id_0 : u32) -> ProbeDebugVaryings_0
{
    var out_v_0 : ProbeDebugVaryings_0;
    out_v_0.probe_idx_0 = instance_id_0;
    if((instance_id_0 >= (debug_params_0.counts_flags_0.x)))
    {
        out_v_0.clip_pos_0 = vec4<f32>(2.0f, 2.0f, 2.0f, 1.0f);
        out_v_0.world_pos_0 = vec3<f32>(0.0f, 0.0f, 0.0f);
        out_v_0.sphere_normal_0 = vec3<f32>(0.0f, 1.0f, 0.0f);
        return out_v_0;
    }
    var probe_0 : GpuGi3dProbe_std430_0 = debug_probes_0[instance_id_0];
    if(((probe_0.pos_active_0.w) <= 0.5f))
    {
        out_v_0.clip_pos_0 = vec4<f32>(2.0f, 2.0f, 2.0f, 1.0f);
        out_v_0.world_pos_0 = probe_0.pos_active_0.xyz;
        out_v_0.sphere_normal_0 = vec3<f32>(0.0f, 1.0f, 0.0f);
        return out_v_0;
    }
    var tri_idx_0 : u32 = vertex_id_0 / u32(3);
    var corner_0 : u32 = vertex_id_0 % u32(3);
    var quad_idx_0 : u32 = tri_idx_0 / u32(2);
    var _S1 : u32 = min(quad_idx_0 / u32(16), u32(7));
    var lon_i_0 : u32 = quad_idx_0 % u32(16);
    var d_lat_0 : u32;
    var d_lon_0 : u32;
    if((tri_idx_0 % u32(2)) == u32(0))
    {
        if(corner_0 == u32(1))
        {
            d_lat_0 = u32(0);
            d_lon_0 = u32(1);
        }
        else
        {
            if(corner_0 == u32(2))
            {
                d_lat_0 = u32(1);
            }
            else
            {
                d_lat_0 = u32(0);
            }
            d_lon_0 = d_lat_0;
        }
    }
    else
    {
        if(corner_0 == u32(1))
        {
            d_lat_0 = u32(1);
            d_lon_0 = u32(1);
        }
        else
        {
            if(corner_0 == u32(2))
            {
                d_lat_0 = u32(1);
            }
            else
            {
                d_lat_0 = u32(0);
            }
            d_lon_0 = u32(0);
        }
    }
    var unit_n_0 : vec3<f32> = sphere_unit_point_0(_S1 + d_lat_0, lon_i_0 + d_lon_0);
    var world_p_0 : vec3<f32> = probe_0.pos_active_0.xyz + unit_n_0 * vec3<f32>(max(debug_params_0.camera_pos_radius_0.w, 0.019999999552965164f));
    out_v_0.clip_pos_0 = (((vec4<f32>(world_p_0, 1.0f)) * (mat4x4<f32>(debug_params_0.view_proj_0.data_0[i32(0)][i32(0)], debug_params_0.view_proj_0.data_0[i32(1)][i32(0)], debug_params_0.view_proj_0.data_0[i32(2)][i32(0)], debug_params_0.view_proj_0.data_0[i32(3)][i32(0)], debug_params_0.view_proj_0.data_0[i32(0)][i32(1)], debug_params_0.view_proj_0.data_0[i32(1)][i32(1)], debug_params_0.view_proj_0.data_0[i32(2)][i32(1)], debug_params_0.view_proj_0.data_0[i32(3)][i32(1)], debug_params_0.view_proj_0.data_0[i32(0)][i32(2)], debug_params_0.view_proj_0.data_0[i32(1)][i32(2)], debug_params_0.view_proj_0.data_0[i32(2)][i32(2)], debug_params_0.view_proj_0.data_0[i32(3)][i32(2)], debug_params_0.view_proj_0.data_0[i32(0)][i32(3)], debug_params_0.view_proj_0.data_0[i32(1)][i32(3)], debug_params_0.view_proj_0.data_0[i32(2)][i32(3)], debug_params_0.view_proj_0.data_0[i32(3)][i32(3)]))));
    out_v_0.world_pos_0 = world_p_0;
    out_v_0.sphere_normal_0 = unit_n_0;
    return out_v_0;
}

fn safe_normalize_or_0( v_0 : vec3<f32>,  fallback_0 : vec3<f32>) -> vec3<f32>
{
    var len_sq_0 : f32 = dot(v_0, v_0);
    if((len_sq_0 > 9.999999960041972e-13f))
    {
        return v_0 * vec3<f32>(inverseSqrt(len_sq_0));
    }
    return fallback_0;
}

fn evaluate_geomerics_l1_channel_0( sh_0 : vec4<f32>,  n_0 : vec3<f32>) -> f32
{
    var _S2 : f32 = max(sh_0.x, 0.0f);
    if((_S2 <= 9.99999997475242708e-07f))
    {
        return 0.0f;
    }
    var r1_0 : vec3<f32> = sh_0.yzw;
    var r1_len_0 : f32 = length(r1_0);
    if((r1_len_0 <= 9.99999997475242708e-07f))
    {
        return _S2;
    }
    var ratio_0 : f32 = clamp(r1_len_0 / _S2, 0.0f, 0.99900001287460327f);
    var p_0 : f32 = 1.0f + 2.0f * ratio_0;
    var a_0 : f32 = (1.0f - ratio_0) / (1.0f + ratio_0);
    return _S2 * (a_0 + (1.0f - a_0) * (p_0 + 1.0f) * pow(max(clamp(0.5f * (1.0f + dot(r1_0 / vec3<f32>(r1_len_0), n_0)), 0.0f, 1.0f), 9.9999997473787516e-06f), p_0));
}

fn evaluate_l1_sh_0( sh_r_1 : vec4<f32>,  sh_g_1 : vec4<f32>,  sh_b_1 : vec4<f32>,  n_1 : vec3<f32>) -> vec3<f32>
{
    return vec3<f32>(evaluate_geomerics_l1_channel_0(sh_r_1, n_1), evaluate_geomerics_l1_channel_0(sh_g_1, n_1), evaluate_geomerics_l1_channel_0(sh_b_1, n_1));
}

struct pixelOutput_0
{
    @location(0) output_0 : vec4<f32>,
};

struct pixelInput_0
{
    @location(0) world_pos_1 : vec3<f32>,
    @location(1) sphere_normal_1 : vec3<f32>,
    @interpolate(flat) @location(2) probe_idx_1 : u32,
};

@fragment
fn fs_gi3d_probe_debug( _S3 : pixelInput_0, @builtin(position) clip_pos_1 : vec4<f32>) -> pixelOutput_0
{
    var probe_1 : GpuGi3dProbe_std430_0 = debug_probes_0[_S3.probe_idx_1];
    var n_2 : vec3<f32> = safe_normalize_or_0(_S3.sphere_normal_1, vec3<f32>(0.0f, 1.0f, 0.0f));
    var sh_irr_0 : vec3<f32> = evaluate_l1_sh_0(probe_1.sh_r_0, probe_1.sh_g_0, probe_1.sh_b_0, n_2);
    var _S4 : pixelOutput_0 = pixelOutput_0( vec4<f32>(clamp(sh_irr_0 / vec3<f32>((1.0f + 0.15000000596046448f * max(sh_irr_0.x, max(sh_irr_0.y, sh_irr_0.z)))) + (vec3<f32>(0.035000000149011612f, 0.045000001788139343f, 0.059999998658895493f) + vec3<f32>(0.079999998211860657f, 0.10999999940395355f, 0.14000000059604645f) * vec3<f32>(pow(clamp(1.0f - max(dot(n_2, safe_normalize_or_0(debug_params_0.camera_pos_radius_0.xyz - _S3.world_pos_1, vec3<f32>(0.0f, 0.0f, 1.0f))), 0.0f), 0.0f, 1.0f), 2.5f))), vec3<f32>(0.0f, 0.0f, 0.0f), vec3<f32>(65504.0f, 65504.0f, 65504.0f)), 1.0f) );
    return _S4;
}

