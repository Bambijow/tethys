struct Rc2dJfaUniform_std140_0
{
    @align(16) size_step_0 : vec4<u32>,
    @align(16) params_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> jfa_0 : Rc2dJfaUniform_std140_0;
@binding(2) @group(0) var jfa_seed_out_0 : texture_storage_2d<r32uint, write>;

@binding(1) @group(0) var jfa_seed_in_0 : texture_2d<u32>;

@compute
@workgroup_size(8, 8, 1)
fn cs_rc2d_jfa_step(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var active_w_0 : u32 = jfa_0.size_step_0.x;
    var active_h_0 : u32 = jfa_0.size_step_0.y;
    var atlas_h_0 : u32 = jfa_0.size_step_0.w;
    var _S1 : u32 = gid_0.x;
    var _S2 : bool;
    if((_S1 >= (jfa_0.size_step_0.z)))
    {
        _S2 = true;
    }
    else
    {
        _S2 = ((gid_0.y) >= atlas_h_0);
    }
    if(_S2)
    {
        return;
    }
    if((_S1 >= active_w_0))
    {
        _S2 = true;
    }
    else
    {
        _S2 = ((gid_0.y) >= active_h_0);
    }
    if(_S2)
    {
        textureStore((jfa_seed_out_0), (gid_0.xy), vec4<u32>((u32(4294967295)), 0, 0, 1));
        return;
    }
    var _S3 : i32 = i32(max(jfa_0.params_0.x, u32(1)));
    var _S4 : i32 = i32(_S1);
    var _S5 : u32 = gid_0.y;
    var _S6 : i32 = i32(_S5);
    var _S7 : i32 = i32(active_w_0);
    var _S8 : i32 = i32(active_h_0);
    var oy_0 : i32 = i32(-1);
    var best_dist_sq_0 : u32 = u32(4294967295);
    var best_seed_0 : u32 = u32(4294967295);
    loop
    {
        if((oy_0 <= i32(1)))
        {
        }
        else
        {
            break;
        }
        var ny_0 : i32 = _S6 + oy_0 * _S3;
        if((ny_0 < i32(0)))
        {
            _S2 = true;
        }
        else
        {
            _S2 = (ny_0 >= _S8);
        }
        var best_dist_sq_1 : u32;
        var best_seed_1 : u32;
        if(_S2)
        {
            best_dist_sq_1 = best_dist_sq_0;
            best_seed_1 = best_seed_0;
            oy_0 = oy_0 + i32(1);
            best_dist_sq_0 = best_dist_sq_1;
            best_seed_0 = best_seed_1;
            continue;
        }
        var ox_0 : i32 = i32(-1);
        var best_dist_sq_2 : u32 = best_dist_sq_0;
        var best_seed_2 : u32 = best_seed_0;
        loop
        {
            if((ox_0 <= i32(1)))
            {
            }
            else
            {
                break;
            }
            var nx_0 : i32 = _S4 + ox_0 * _S3;
            var _S9 : bool;
            if((nx_0 < i32(0)))
            {
                _S9 = true;
            }
            else
            {
                _S9 = (nx_0 >= _S7);
            }
            if(_S9)
            {
                best_dist_sq_1 = best_dist_sq_2;
                best_seed_1 = best_seed_2;
                ox_0 = ox_0 + i32(1);
                best_dist_sq_2 = best_dist_sq_1;
                best_seed_2 = best_seed_1;
                continue;
            }
            var _S10 : vec3<i32> = vec3<i32>(nx_0, ny_0, i32(0));
            var cand_0 : u32 = (textureLoad((jfa_seed_in_0), ((_S10)).xy, ((_S10)).z).x);
            if(cand_0 != u32(4294967295))
            {
                var sx_0 : u32 = (cand_0 & (u32(65535)));
                var sy_0 : u32 = (cand_0 >> (u32(16)));
                var adx_0 : u32;
                if((sx_0 >= _S1))
                {
                    adx_0 = sx_0 - _S1;
                }
                else
                {
                    adx_0 = _S1 - sx_0;
                }
                var ady_0 : u32;
                if((sy_0 >= _S5))
                {
                    ady_0 = sy_0 - _S5;
                }
                else
                {
                    ady_0 = _S5 - sy_0;
                }
                var dist_sq_0 : u32 = adx_0 * adx_0 + ady_0 * ady_0;
                if((dist_sq_0 < best_dist_sq_2))
                {
                    best_dist_sq_1 = dist_sq_0;
                    best_seed_1 = cand_0;
                }
                else
                {
                    best_dist_sq_1 = best_dist_sq_2;
                    best_seed_1 = best_seed_2;
                }
            }
            else
            {
                best_dist_sq_1 = best_dist_sq_2;
                best_seed_1 = best_seed_2;
            }
            ox_0 = ox_0 + i32(1);
            best_dist_sq_2 = best_dist_sq_1;
            best_seed_2 = best_seed_1;
        }
        best_dist_sq_1 = best_dist_sq_2;
        best_seed_1 = best_seed_2;
        oy_0 = oy_0 + i32(1);
        best_dist_sq_0 = best_dist_sq_1;
        best_seed_0 = best_seed_1;
    }
    textureStore((jfa_seed_out_0), (gid_0.xy), vec4<u32>((best_seed_0), 0, 0, 1));
    return;
}

