struct Rc2dJfaUniform_std140_0
{
    @align(16) size_step_0 : vec4<u32>,
    @align(16) params_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> jfa_0 : Rc2dJfaUniform_std140_0;
@binding(1) @group(0) var rc2d_scene_map_0 : texture_2d<f32>;

@binding(2) @group(0) var jfa_seed_out_0 : texture_storage_2d<r32uint, write>;

@compute
@workgroup_size(8, 8, 1)
fn cs_rc2d_jfa_seed(@builtin(global_invocation_id) gid_0 : vec3<u32>)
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
    if((_S1 < active_w_0))
    {
        _S2 = ((gid_0.y) < active_h_0);
    }
    else
    {
        _S2 = false;
    }
    var packed_0 : u32;
    if(_S2)
    {
        var _S3 : u32 = gid_0.y;
        var _S4 : vec3<i32> = vec3<i32>(i32(_S1), i32(_S3), i32(0));
        if((((textureLoad((rc2d_scene_map_0), ((_S4)).xy, ((_S4)).z)).w) > 0.5f))
        {
            packed_0 = (((_S1 & (u32(65535)))) | (((((_S3 & (u32(65535)))) << (u32(16))))));
        }
        else
        {
            packed_0 = u32(4294967295);
        }
    }
    else
    {
        packed_0 = u32(4294967295);
    }
    textureStore((jfa_seed_out_0), (gid_0.xy), vec4<u32>((packed_0), 0, 0, 1));
    return;
}

