struct SdsmReduceUniform_std140_0
{
    @align(16) width_0 : u32,
    @align(4) height_0 : u32,
    @align(8) _pad0_0 : u32,
    @align(4) _pad1_0 : u32,
};

@binding(0) @group(0) var<uniform> reduce_params_0 : SdsmReduceUniform_std140_0;
@binding(1) @group(0) var scene_depth_tex_0 : texture_2d<f32>;

@binding(2) @group(0) var<storage, read_write> sdsm_bounds_0 : array<atomic<u32>>;

var<workgroup> s_max_inv_0 : array<u32, i32(256)>;

var<workgroup> s_max_raw_0 : array<u32, i32(256)>;

var<workgroup> s_valid_0 : array<u32, i32(256)>;

@compute
@workgroup_size(16, 16, 1)
fn cs_sdsm_depth_reduce(@builtin(global_invocation_id) gid_0 : vec3<u32>, @builtin(local_invocation_index) gidx_0 : u32)
{
    var _S1 : u32 = gid_0.x;
    var _S2 : bool;
    if((_S1 < (reduce_params_0.width_0)))
    {
        _S2 = ((gid_0.y) < (reduce_params_0.height_0));
    }
    else
    {
        _S2 = false;
    }
    var local_inv_0 : u32;
    var local_raw_0 : u32;
    var local_valid_0 : u32;
    if(_S2)
    {
        var _S3 : vec3<i32> = vec3<i32>(i32(_S1), i32(gid_0.y), i32(0));
        var d_0 : f32 = (textureLoad((scene_depth_tex_0), ((_S3)).xy, ((_S3)).z).x);
        if((d_0 > 0.0f))
        {
            _S2 = (d_0 < 1.0f);
        }
        else
        {
            _S2 = false;
        }
        if(_S2)
        {
            var bits_0 : u32 = (bitcast<u32>((d_0)));
            local_inv_0 = u32(1065353216) - bits_0;
            local_raw_0 = bits_0;
            local_valid_0 = u32(1);
        }
        else
        {
            local_inv_0 = u32(0);
            local_raw_0 = u32(0);
            local_valid_0 = u32(0);
        }
    }
    else
    {
        local_inv_0 = u32(0);
        local_raw_0 = u32(0);
        local_valid_0 = u32(0);
    }
    s_max_inv_0[gidx_0] = local_inv_0;
    s_max_raw_0[gidx_0] = local_raw_0;
    s_valid_0[gidx_0] = local_valid_0;
    workgroupBarrier();
    var stride_0 : u32 = u32(128);
    loop
    {
        if((stride_0 > u32(0)))
        {
        }
        else
        {
            break;
        }
        if((gidx_0 < stride_0))
        {
            s_max_inv_0[gidx_0] = max(s_max_inv_0[gidx_0], s_max_inv_0[gidx_0 + stride_0]);
            s_max_raw_0[gidx_0] = max(s_max_raw_0[gidx_0], s_max_raw_0[gidx_0 + stride_0]);
            s_valid_0[gidx_0] = s_valid_0[gidx_0] + s_valid_0[gidx_0 + stride_0];
        }
        workgroupBarrier();
        stride_0 = (stride_0 >> (u32(1)));
    }
    if(gidx_0 == u32(0))
    {
        _S2 = ((s_valid_0[i32(0)]) > u32(0));
    }
    else
    {
        _S2 = false;
    }
    if(_S2)
    {
        var _S4 : u32 = atomicMax(&(sdsm_bounds_0[i32(0)]), s_max_inv_0[i32(0)]);
        var _S5 : u32 = atomicMax(&(sdsm_bounds_0[i32(1)]), s_max_raw_0[i32(0)]);
        var _S6 : u32 = atomicAdd(&(sdsm_bounds_0[i32(2)]), s_valid_0[i32(0)]);
    }
    return;
}

