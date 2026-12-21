//! Energy-conserving Jimenez HDR Bloom downsample and progressive tent-filter upsample passes.
//!
//! Both compute passes are authored 100% in portable `Slang-Core` (`bloom_downsample.slang` and
//! `bloom_upsample.slang`) and execute against disjoint read/write mip-chain textures with
//! single pre-pass dynamic-uniform packing (`AlignedUniformPacker`) so every WebGPU backend and
//! odd/tiny viewport (`1x1`, `3x3`, `17x13`) validates with zero subresource aliasing hazards.

use core::num::NonZeroU64;

use crate::error::RenderResult;
use crate::graph::PassExecutionContext;
use crate::pipeline::uniforms::canon4;
use crate::postprocess::{BloomConfig, MAX_BLOOM_MIPS, bloom_mip_count_for_extent};
use crate::resource::{ResourceId, TextureDesc};
use crate::scene::gpu_assets::{
    AlignedUniformPacker, GrowableGpuBuffer, effective_uniform_offset_alignment,
};

/// Declarative render-graph pass name for the 13-tap Karis-weighted Bloom downsample mip chain.
pub const PASS_BLOOM_DOWNSAMPLE: &str = "bloom_downsample_pass";

/// Declarative render-graph pass name for the 9-tap 3x3 tent-filter Bloom progressive upsample pass.
pub const PASS_BLOOM_UPSAMPLE: &str = "bloom_upsample_pass";

/// Transient HDR texture format used for the Bloom mip chain (`Rgba16Float`).
pub const BLOOM_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Compute workgroup dimension along X and Y for `cs_bloom_downsample` and `cs_bloom_upsample` (`8`).
pub const BLOOM_WORKGROUP_SIZE: u32 = 8;

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `bloom_downsample.slang`.
pub const BLOOM_DOWNSAMPLE_WGSL: &str = include_str!("../shaders/generated/bloom_downsample.wgsl");

/// Embedded `slangc`-compiled WebGPU Core WGSL source for `bloom_upsample.slang`.
pub const BLOOM_UPSAMPLE_WGSL: &str = include_str!("../shaders/generated/bloom_upsample.wgsl");

/// Per-mip uniform block for `bloom_downsample.slang` (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BloomDownsampleUniform {
    /// `[1.0 / src_w, 1.0 / src_h, src_w, src_h]` (`16` B).
    pub src_texel_size: [f32; 4],
    /// `[threshold, soft_knee, 0.0, 0.0]` (`16` B).
    pub threshold_params: [f32; 4],
    /// `[dst_w, dst_h, is_first_mip (0 | 1), 0]` (`16` B).
    pub dims_flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<BloomDownsampleUniform>() == 48);
    assert!(core::mem::size_of::<BloomDownsampleUniform>() % 16 == 0);
};

/// Per-mip uniform block for `bloom_upsample.slang` (`32` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BloomUpsampleUniform {
    /// `[1.0 / lower_w, 1.0 / lower_h, filter_radius, 0.0]` (`16` B).
    pub lower_texel_size_radius: [f32; 4],
    /// `[dst_w, dst_h, add_upsampled (0 | 1), 0]` (`16` B).
    pub dst_dims_flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<BloomUpsampleUniform>() == 32);
    assert!(core::mem::size_of::<BloomUpsampleUniform>() % 16 == 0);
};

/// Builds the transient half-resolution `Rgba16Float` mip-chain [`TextureDesc`]
/// (`TEXTURE_BINDING | STORAGE_BINDING`, extent `[max(w / 2, 1), max(h / 2, 1)]`) for `display_size`
/// with `mip_level_count = bloom_mip_count_for_extent(display_size, requested_mip_count)`.
pub fn bloom_mip_texture_desc(
    label: impl Into<String>,
    display_size: [u32; 2],
    requested_mip_count: u32,
) -> TextureDesc {
    let half_w = (display_size[0] / 2).max(1);
    let half_h = (display_size[1] / 2).max(1);
    let mips = bloom_mip_count_for_extent(display_size, requested_mip_count);
    TextureDesc::new_2d(
        label,
        half_w,
        half_h,
        BLOOM_TEXTURE_FORMAT,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
    )
    .with_mip_level_count(mips)
}

#[inline]
const fn mip_extent(base_size: [u32; 2], mip: u32) -> [u32; 2] {
    let shift = if mip < 32 { mip } else { 31 };
    let w = base_size[0] >> shift;
    let h = base_size[1] >> shift;
    [if w > 0 { w } else { 1 }, if h > 0 { h } else { 1 }]
}

fn create_single_mip_view(texture: &wgpu::Texture, label: &str, mip: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        format: Some(BLOOM_TEXTURE_FORMAT),
        dimension: Some(wgpu::TextureViewDimension::D2),
        aspect: wgpu::TextureAspect::All,
        base_mip_level: mip,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(1),
        usage: None,
    })
}

fn tex2d_filterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_rgba16f_write_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: BLOOM_TEXTURE_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

/// GPU compute pass executing the Jimenez 13-tap Karis-weighted Bloom downsample chain
/// (`PASS_BLOOM_DOWNSAMPLE`) and 9-tap 3x3 tent-filter progressive upsample chain
/// (`PASS_BLOOM_UPSAMPLE`).
#[derive(Debug)]
pub struct BloomPass {
    downsample_bgl: wgpu::BindGroupLayout,
    upsample_bgl: wgpu::BindGroupLayout,
    downsample_pipeline: wgpu::ComputePipeline,
    upsample_pipeline: wgpu::ComputePipeline,
    linear_sampler: wgpu::Sampler,
    downsample_uniform_buffer: GrowableGpuBuffer,
    upsample_uniform_buffer: GrowableGpuBuffer,
    downsample_packer: AlignedUniformPacker,
    upsample_packer: AlignedUniformPacker,
}

impl BloomPass {
    /// Compiles `bloom_downsample.wgsl` and `bloom_upsample.wgsl`, creates the linear clamp
    /// sampler, and pre-allocates WebGPU-aligned dynamic uniform buffers for up to
    /// [`MAX_BLOOM_MIPS`] mip dispatches per command encoder.
    pub fn new(device: &wgpu::Device) -> Self {
        let comp = wgpu::ShaderStages::COMPUTE;
        let min_align =
            effective_uniform_offset_alignment(device.limits().min_uniform_buffer_offset_alignment);

        let downsample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-bloom-downsample-group0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<BloomDownsampleUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                tex2d_filterable_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: comp,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_rgba16f_write_entry(3),
            ],
        });

        let upsample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-bgl-bloom-upsample-group0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: comp,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<BloomUpsampleUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                tex2d_filterable_entry(1),
                tex2d_filterable_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: comp,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                storage_rgba16f_write_entry(4),
            ],
        });

        let downsample_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-bloom-downsample-slang"),
            source: wgpu::ShaderSource::Wgsl(BLOOM_DOWNSAMPLE_WGSL.into()),
        });
        let upsample_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shader-bloom-upsample-slang"),
            source: wgpu::ShaderSource::Wgsl(BLOOM_UPSAMPLE_WGSL.into()),
        });

        let downsample_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-bloom-downsample"),
            bind_group_layouts: &[&downsample_bgl],
            push_constant_ranges: &[],
        });
        let upsample_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-bloom-upsample"),
            bind_group_layouts: &[&upsample_bgl],
            push_constant_ranges: &[],
        });

        let downsample_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("tethys-pipe-bloom-downsample"),
                layout: Some(&downsample_pl),
                module: &downsample_module,
                entry_point: Some("cs_bloom_downsample"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let upsample_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tethys-pipe-bloom-upsample"),
            layout: Some(&upsample_pl),
            module: &upsample_module,
            entry_point: Some("cs_bloom_upsample"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tethys-sampler-bloom-linear-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let initial_bytes = u64::from(MAX_BLOOM_MIPS) * u64::from(min_align);
        let downsample_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-bloom-downsample-ub",
            initial_bytes,
            wgpu::BufferUsages::UNIFORM,
        );
        let upsample_uniform_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-bloom-upsample-ub",
            initial_bytes,
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            downsample_bgl,
            upsample_bgl,
            downsample_pipeline,
            upsample_pipeline,
            linear_sampler,
            downsample_uniform_buffer,
            upsample_uniform_buffer,
            downsample_packer: AlignedUniformPacker::new(min_align),
            upsample_packer: AlignedUniformPacker::new(min_align),
        }
    }

    /// Returns total allocated GPU buffer capacity in bytes owned by this pass.
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        self.downsample_uniform_buffer
            .capacity()
            .saturating_add(self.upsample_uniform_buffer.capacity())
    }

    /// Explicitly destroys both persistent Bloom dynamic uniform buffers.
    pub fn destroy(&self) {
        self.downsample_uniform_buffer.destroy();
        self.upsample_uniform_buffer.destroy();
    }

    /// Records the full `PASS_BLOOM_DOWNSAMPLE` mip chain onto `encoder`, packing all per-mip
    /// uniforms contiguously in one pre-pass upload and dispatching separate compute passes per
    /// mip level with disjoint single-mip views.
    #[allow(clippy::too_many_arguments)]
    pub fn record_downsample_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr_input_view: &wgpu::TextureView,
        bloom_down_tex: &wgpu::Texture,
        display_size: [u32; 2],
        config: &BloomConfig,
    ) -> RenderResult<()> {
        let cfg = config.canonicalized();
        let mip0_size = [(display_size[0] / 2).max(1), (display_size[1] / 2).max(1)];
        let mip_count = bloom_mip_count_for_extent(display_size, cfg.mip_count)
            .min(bloom_down_tex.mip_level_count())
            .max(1);

        // 1. Pack all per-mip downsample uniforms contiguously and upload ONCE pre-pass.
        self.downsample_packer.clear();
        let mut offsets = Vec::with_capacity(mip_count as usize);
        let mut dst_sizes = Vec::with_capacity(mip_count as usize);

        for mip in 0..mip_count {
            let src_size = if mip == 0 {
                [display_size[0].max(1), display_size[1].max(1)]
            } else {
                mip_extent(mip0_size, mip - 1)
            };
            let dst_size = mip_extent(mip0_size, mip);
            let sw = src_size[0] as f32;
            let sh = src_size[1] as f32;
            let uniform = BloomDownsampleUniform {
                src_texel_size: canon4([1.0 / sw, 1.0 / sh, sw, sh]),
                threshold_params: canon4([cfg.threshold, cfg.soft_knee, 0.0, 0.0]),
                dims_flags: [dst_size[0], dst_size[1], u32::from(mip == 0), 0],
            };
            let dyn_offset = self.downsample_packer.push(&uniform)?;
            offsets.push(dyn_offset);
            dst_sizes.push(dst_size);
        }

        self.downsample_uniform_buffer.write_contiguous(
            device,
            queue,
            self.downsample_packer.as_bytes(),
        );

        // 2. Create per-mip views and record one compute pass per mip step (disjoint subresources).
        let mip_views: Vec<wgpu::TextureView> = (0..mip_count)
            .map(|mip| create_single_mip_view(bloom_down_tex, "tethys-bloom-down-mip-view", mip))
            .collect();

        let ub_size = NonZeroU64::new(core::mem::size_of::<BloomDownsampleUniform>() as u64);
        for mip in 0..mip_count {
            let src_view = if mip == 0 {
                hdr_input_view
            } else {
                &mip_views[(mip - 1) as usize]
            };
            let dst_view = &mip_views[mip as usize];
            let dst_size = dst_sizes[mip as usize];
            let dyn_offset = offsets[mip as usize];

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-bloom-downsample-group0"),
                layout: &self.downsample_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.downsample_uniform_buffer.buffer(),
                            offset: 0,
                            size: ub_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(dst_view),
                    },
                ],
            });

            let dispatch_x = dst_size[0].div_ceil(BLOOM_WORKGROUP_SIZE);
            let dispatch_y = dst_size[1].div_ceil(BLOOM_WORKGROUP_SIZE);

            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_BLOOM_DOWNSAMPLE),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.downsample_pipeline);
            cpass.set_bind_group(0, &bind_group, &[dyn_offset]);
            cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }

        Ok(())
    }

    /// Records the full `PASS_BLOOM_UPSAMPLE` progressive tent-filter chain onto `encoder`,
    /// reading from disjoint `bloom_down_tex` and higher `bloom_up_tex` mips and writing final
    /// bloom energy into `bloom_up_tex` mip `0` (including the `mip_count == 1` passthrough copy).
    #[allow(clippy::too_many_arguments)]
    pub fn record_upsample_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        bloom_down_tex: &wgpu::Texture,
        bloom_up_tex: &wgpu::Texture,
        display_size: [u32; 2],
        config: &BloomConfig,
    ) -> RenderResult<()> {
        let cfg = config.canonicalized();
        let mip0_size = [(display_size[0] / 2).max(1), (display_size[1] / 2).max(1)];
        let mip_count = bloom_mip_count_for_extent(display_size, cfg.mip_count)
            .min(bloom_down_tex.mip_level_count())
            .min(bloom_up_tex.mip_level_count())
            .max(1);

        let down_views: Vec<wgpu::TextureView> = (0..mip_count)
            .map(|mip| create_single_mip_view(bloom_down_tex, "tethys-bloom-up-src-down-view", mip))
            .collect();
        let up_views: Vec<wgpu::TextureView> = (0..mip_count)
            .map(|mip| create_single_mip_view(bloom_up_tex, "tethys-bloom-up-dst-view", mip))
            .collect();

        let ub_size = NonZeroU64::new(core::mem::size_of::<BloomUpsampleUniform>() as u64);
        self.upsample_packer.clear();

        if mip_count == 1 {
            // Single-mip viewport (e.g., 1x1, 2x2, 3x3): copy bloom_down mip 0 -> bloom_up mip 0.
            let w = mip0_size[0] as f32;
            let h = mip0_size[1] as f32;
            let uniform = BloomUpsampleUniform {
                lower_texel_size_radius: canon4([1.0 / w, 1.0 / h, cfg.filter_radius, 0.0]),
                dst_dims_flags: [mip0_size[0], mip0_size[1], 0, 0],
            };
            let dyn_offset = self.upsample_packer.push(&uniform)?;
            self.upsample_uniform_buffer.write_contiguous(
                device,
                queue,
                self.upsample_packer.as_bytes(),
            );

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-bloom-upsample-single-mip"),
                layout: &self.upsample_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.upsample_uniform_buffer.buffer(),
                            offset: 0,
                            size: ub_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&down_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&down_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&up_views[0]),
                    },
                ],
            });

            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_BLOOM_UPSAMPLE),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.upsample_pipeline);
            cpass.set_bind_group(0, &bind_group, &[dyn_offset]);
            cpass.dispatch_workgroups(
                mip0_size[0].div_ceil(BLOOM_WORKGROUP_SIZE),
                mip0_size[1].div_ceil(BLOOM_WORKGROUP_SIZE),
                1,
            );
            return Ok(());
        }

        // Progressive upsample from `mip = mip_count - 2` down to `0`.
        let step_count = (mip_count - 1) as usize;
        let mut step_mips = Vec::with_capacity(step_count);
        let mut offsets = Vec::with_capacity(step_count);
        let mut dst_sizes = Vec::with_capacity(step_count);

        for mip in (0..=(mip_count - 2)).rev() {
            let lower_size = mip_extent(mip0_size, mip + 1);
            let dst_size = mip_extent(mip0_size, mip);
            let lw = lower_size[0] as f32;
            let lh = lower_size[1] as f32;
            let uniform = BloomUpsampleUniform {
                lower_texel_size_radius: canon4([1.0 / lw, 1.0 / lh, cfg.filter_radius, 0.0]),
                dst_dims_flags: [dst_size[0], dst_size[1], 1, 0],
            };
            let dyn_offset = self.upsample_packer.push(&uniform)?;
            step_mips.push(mip);
            offsets.push(dyn_offset);
            dst_sizes.push(dst_size);
        }

        self.upsample_uniform_buffer.write_contiguous(
            device,
            queue,
            self.upsample_packer.as_bytes(),
        );

        for (step_idx, &mip) in step_mips.iter().enumerate() {
            let lower_view = if mip == mip_count - 2 {
                &down_views[(mip + 1) as usize]
            } else {
                &up_views[(mip + 1) as usize]
            };
            let curr_down_view = &down_views[mip as usize];
            let dst_up_view = &up_views[mip as usize];
            let dst_size = dst_sizes[step_idx];
            let dyn_offset = offsets[step_idx];

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tethys-bg-bloom-upsample-group0"),
                layout: &self.upsample_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.upsample_uniform_buffer.buffer(),
                            offset: 0,
                            size: ub_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(lower_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(curr_down_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(dst_up_view),
                    },
                ],
            });

            let dispatch_x = dst_size[0].div_ceil(BLOOM_WORKGROUP_SIZE);
            let dispatch_y = dst_size[1].div_ceil(BLOOM_WORKGROUP_SIZE);

            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(PASS_BLOOM_UPSAMPLE),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.upsample_pipeline);
            cpass.set_bind_group(0, &bind_group, &[dyn_offset]);
            cpass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }

        Ok(())
    }

    /// Executes `PASS_BLOOM_DOWNSAMPLE` inside a [`PassExecutionContext`] callback.
    pub fn execute_downsample_pass(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        hdr_input_resource: ResourceId,
        bloom_down_resource: ResourceId,
        display_size: [u32; 2],
        config: &BloomConfig,
    ) -> RenderResult<()> {
        let hdr_view = ctx.texture_view(hdr_input_resource)?;
        let bloom_down_tex = ctx.texture(bloom_down_resource)?;
        let device = ctx.device();
        let queue = ctx.queue();
        self.record_downsample_pass(
            device,
            queue,
            ctx.encoder(),
            hdr_view,
            bloom_down_tex,
            display_size,
            config,
        )
    }

    /// Executes `PASS_BLOOM_UPSAMPLE` inside a [`PassExecutionContext`] callback.
    pub fn execute_upsample_pass(
        &mut self,
        ctx: &mut PassExecutionContext<'_, '_>,
        bloom_down_resource: ResourceId,
        bloom_up_resource: ResourceId,
        display_size: [u32; 2],
        config: &BloomConfig,
    ) -> RenderResult<()> {
        let bloom_down_tex = ctx.texture(bloom_down_resource)?;
        let bloom_up_tex = ctx.texture(bloom_up_resource)?;
        let device = ctx.device();
        let queue = ctx.queue();
        self.record_upsample_pass(
            device,
            queue,
            ctx.encoder(),
            bloom_down_tex,
            bloom_up_tex,
            display_size,
            config,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_uniform_sizes_and_mip_texture_desc_clamp_odd_and_tiny_viewports() {
        assert_eq!(core::mem::size_of::<BloomDownsampleUniform>(), 48);
        assert_eq!(core::mem::size_of::<BloomUpsampleUniform>(), 32);

        for (size, req, exp_w, exp_h, exp_mips) in [
            ([1_u32, 1], 5, 1, 1, 1),
            ([3, 3], 5, 1, 1, 1),
            ([17, 13], 5, 8, 6, 4),
            ([128, 72], 5, 64, 36, 5),
            ([1920, 1080], 5, 960, 540, 5),
        ] {
            let desc = bloom_mip_texture_desc("bloom_test", size, req);
            desc.validate().expect("valid bloom mip desc");
            assert_eq!(desc.width, exp_w);
            assert_eq!(desc.height, exp_h);
            assert_eq!(desc.mip_level_count, exp_mips);
            assert_eq!(desc.format, BLOOM_TEXTURE_FORMAT);
            assert!(desc.usage.contains(wgpu::TextureUsages::TEXTURE_BINDING));
            assert!(desc.usage.contains(wgpu::TextureUsages::STORAGE_BINDING));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod lavapipe_bloom_tests {
        use std::collections::BTreeMap;

        use super::*;
        use crate::graph::{
            ExternalBindings, PassCallback, PassId, RenderGraphBuilder, RenderGraphExecutor,
        };
        use crate::rhi::RenderDevice;

        fn f32_to_f16_bits(val: f32) -> u16 {
            let bits = val.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32;
            let mant = bits & 0x007F_FFFF;

            if exp == 0xFF {
                return if mant == 0 {
                    sign | 0x7C00
                } else {
                    sign | 0x7E00
                };
            }
            let new_exp = exp - 127 + 15;
            if new_exp >= 31 {
                return sign | 0x7C00;
            }
            if new_exp <= 0 {
                if new_exp < -10 {
                    return sign;
                }
                let mant_full = mant | 0x0080_0000;
                let shift = 14 - new_exp;
                let half_mant = (mant_full + (1 << (shift - 1))) >> shift;
                return sign | (half_mant as u16);
            }
            let rounded = mant + 0x1000;
            if rounded >= 0x0080_0000 {
                let inc_exp = new_exp + 1;
                if inc_exp >= 31 {
                    return sign | 0x7C00;
                }
                return sign | ((inc_exp as u16) << 10);
            }
            sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
        }

        fn f16_bits_to_f32(bits: u16) -> f32 {
            let sign = u32::from(bits & 0x8000) << 16;
            let exp = u32::from((bits >> 10) & 0x1F);
            let mant = u32::from(bits & 0x03FF);
            if exp == 0 {
                if mant == 0 {
                    return f32::from_bits(sign);
                }
                let mut m = mant;
                let mut e: i32 = -14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                let f_exp = ((e + 127) as u32) << 23;
                return f32::from_bits(sign | f_exp | (m << 13));
            }
            if exp == 31 {
                return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
            }
            let f_exp = (exp + 112) << 23;
            f32::from_bits(sign | f_exp | (mant << 13))
        }

        fn upload_rgba16f_texture(
            dev: &RenderDevice,
            label: &str,
            width: u32,
            height: u32,
            pixels: &[[f32; 4]],
        ) -> (wgpu::Texture, wgpu::TextureView) {
            let mut raw = Vec::with_capacity(pixels.len() * 8);
            for p in pixels {
                for &c in p {
                    raw.extend_from_slice(&f32_to_f16_bits(c).to_le_bytes());
                }
            }
            let tex = dev.device().create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            dev.queue().write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &raw,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 8),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        }

        fn create_bloom_mip_texture(
            dev: &RenderDevice,
            label: &str,
            display_size: [u32; 2],
            requested_mips: u32,
        ) -> wgpu::Texture {
            let desc = bloom_mip_texture_desc(label, display_size, requested_mips);
            dev.device().create_texture(&wgpu::TextureDescriptor {
                label: Some(&desc.label),
                size: wgpu::Extent3d {
                    width: desc.width,
                    height: desc.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: desc.mip_level_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: desc.format,
                usage: desc.usage | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        }

        fn readback_mip0_rgba16f(
            dev: &RenderDevice,
            tex: &wgpu::Texture,
            width: u32,
            height: u32,
        ) -> Vec<[f32; 4]> {
            let unpadded_bpr = width * 8;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let buf_size = u64::from(padded_bpr) * u64::from(height);
            let staging = dev.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("bloom-test-readback"),
                size: buf_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bloom-test-readback-enc"),
                });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            dev.queue().submit(core::iter::once(enc.finish()));

            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = dev.device().poll(wgpu::PollType::Wait);
            rx.recv()
                .expect("map_async channel")
                .expect("map_async read");

            let mapped = slice.get_mapped_range();
            let mut out = Vec::with_capacity((width * height) as usize);
            for y in 0..height {
                let row_off = (y * padded_bpr) as usize;
                for x in 0..width {
                    let off = row_off + (x * 8) as usize;
                    let r = f16_bits_to_f32(u16::from_le_bytes([mapped[off], mapped[off + 1]]));
                    let g = f16_bits_to_f32(u16::from_le_bytes([mapped[off + 2], mapped[off + 3]]));
                    let b = f16_bits_to_f32(u16::from_le_bytes([mapped[off + 4], mapped[off + 5]]));
                    let a = f16_bits_to_f32(u16::from_le_bytes([mapped[off + 6], mapped[off + 7]]));
                    out.push([r, g, b, a]);
                }
            }
            drop(mapped);
            staging.unmap();
            out
        }

        #[test]
        fn lavapipe_bloom_hdr_emissive_produces_radial_glow_while_sdr_produces_zero_bleed() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let width = 64_u32;
            let height = 64_u32;
            let half_w = width / 2;
            let half_h = height / 2;
            let cfg = BloomConfig::default();

            let mut bloom_pass = BloomPass::new(dev.device());
            assert!(bloom_pass.persistent_buffer_vram_bytes() >= 512);

            // 1. Bright HDR emissive square `[6.0, 2.0, 0.5]` at center (28..36, 28..36) on black.
            let mut hdr_pixels = vec![[0.0_f32, 0.0, 0.0, 1.0]; (width * height) as usize];
            for y in 28..36 {
                for x in 28..36 {
                    hdr_pixels[(y * width + x) as usize] = [6.0, 2.0, 0.5, 1.0];
                }
            }
            let (_hdr_tex, hdr_view) =
                upload_rgba16f_texture(&dev, "bloom-hdr-square", width, height, &hdr_pixels);
            let bloom_down =
                create_bloom_mip_texture(&dev, "bloom-down-hdr", [width, height], cfg.mip_count);
            let bloom_up =
                create_bloom_mip_texture(&dev, "bloom-up-hdr", [width, height], cfg.mip_count);

            let mut enc = dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bloom-hdr-enc"),
                });
            bloom_pass
                .record_downsample_pass(
                    dev.device(),
                    dev.queue(),
                    &mut enc,
                    &hdr_view,
                    &bloom_down,
                    [width, height],
                    &cfg,
                )
                .expect("downsample hdr");
            bloom_pass
                .record_upsample_pass(
                    dev.device(),
                    dev.queue(),
                    &mut enc,
                    &bloom_down,
                    &bloom_up,
                    [width, height],
                    &cfg,
                )
                .expect("upsample hdr");
            dev.queue().submit(core::iter::once(enc.finish()));

            let hdr_out = readback_mip0_rgba16f(&dev, &bloom_up, half_w, half_h);
            let center = hdr_out[(16 * half_w + 16) as usize];
            let near_halo = hdr_out[(16 * half_w + 20) as usize];
            let far_halo = hdr_out[(16 * half_w + 26) as usize];

            assert!(
                center[0] > center[1] && center[1] > center[2] && center[2] > 0.05,
                "bloom center must preserve HDR hue [6, 2, 0.5]: {center:?}"
            );
            assert!(
                near_halo[0] > 0.05 && near_halo[0] < center[0],
                "surrounding black pixels near emissive square must receive smooth radial glow: near={near_halo:?}, center={center:?}"
            );
            assert!(
                far_halo[0] > 0.001 && far_halo[0] < near_halo[0],
                "radial bloom halo must decay smoothly with distance: far={far_halo:?}, near={near_halo:?}"
            );

            // 2. SDR square `[0.8, 0.8, 0.8]` (<= threshold 1.0) must produce ZERO bloom bleed!
            let mut sdr_pixels = vec![[0.0_f32, 0.0, 0.0, 1.0]; (width * height) as usize];
            for y in 24..40 {
                for x in 24..40 {
                    sdr_pixels[(y * width + x) as usize] = [0.8, 0.8, 0.8, 1.0];
                }
            }
            let (_sdr_tex, sdr_view) =
                upload_rgba16f_texture(&dev, "bloom-sdr-square", width, height, &sdr_pixels);
            let sdr_down =
                create_bloom_mip_texture(&dev, "bloom-down-sdr", [width, height], cfg.mip_count);
            let sdr_up =
                create_bloom_mip_texture(&dev, "bloom-up-sdr", [width, height], cfg.mip_count);

            let mut enc_sdr =
                dev.device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("bloom-sdr-enc"),
                    });
            bloom_pass
                .record_downsample_pass(
                    dev.device(),
                    dev.queue(),
                    &mut enc_sdr,
                    &sdr_view,
                    &sdr_down,
                    [width, height],
                    &cfg,
                )
                .expect("downsample sdr");
            bloom_pass
                .record_upsample_pass(
                    dev.device(),
                    dev.queue(),
                    &mut enc_sdr,
                    &sdr_down,
                    &sdr_up,
                    [width, height],
                    &cfg,
                )
                .expect("upsample sdr");
            dev.queue().submit(core::iter::once(enc_sdr.finish()));

            let sdr_out = readback_mip0_rgba16f(&dev, &sdr_up, half_w, half_h);
            for (idx, px) in sdr_out.iter().enumerate() {
                assert!(
                    px[0] == 0.0 && px[1] == 0.0 && px[2] == 0.0,
                    "SDR square (<= threshold 1.0) must produce exact zero bloom at idx {idx}: {px:?}"
                );
            }

            bloom_pass.destroy();
            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(err.is_none(), "unexpected wgpu validation error: {err:?}");
        }

        #[test]
        fn lavapipe_bloom_executes_cleanly_on_odd_and_tiny_viewports_via_render_graph() {
            let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
                return;
            };
            dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

            let cfg = BloomConfig::default();
            let mut bloom_pass = BloomPass::new(dev.device());
            let mut executor = RenderGraphExecutor::new();

            for display_size in [[1_u32, 1], [3, 3], [17, 13], [128, 72]] {
                let hdr_pixels =
                    vec![[5.0_f32, 3.0, 1.0, 1.0]; (display_size[0] * display_size[1]) as usize];
                let (hdr_tex, hdr_view) = upload_rgba16f_texture(
                    &dev,
                    "bloom-edge-hdr",
                    display_size[0],
                    display_size[1],
                    &hdr_pixels,
                );
                let out_tex =
                    create_bloom_mip_texture(&dev, "bloom-edge-up", display_size, cfg.mip_count);
                let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

                let mut graph = RenderGraphBuilder::new();
                let hdr_res = graph
                    .import_external_texture(TextureDesc::new_2d(
                        "hdr_in",
                        display_size[0],
                        display_size[1],
                        BLOOM_TEXTURE_FORMAT,
                        wgpu::TextureUsages::TEXTURE_BINDING,
                    ))
                    .expect("import hdr_in");
                let down_res = graph
                    .create_transient_texture(bloom_mip_texture_desc(
                        "bloom_down",
                        display_size,
                        cfg.mip_count,
                    ))
                    .expect("create bloom_down");
                let up_res = graph
                    .import_external_texture(bloom_mip_texture_desc(
                        "bloom_up",
                        display_size,
                        cfg.mip_count,
                    ))
                    .expect("import bloom_up");

                let down_id = graph
                    .add_pass(PASS_BLOOM_DOWNSAMPLE, |pb| {
                        pb.read(hdr_res).write(down_res);
                    })
                    .expect("add downsample pass");
                let up_id = graph
                    .add_pass(PASS_BLOOM_UPSAMPLE, |pb| {
                        pb.read(down_res).write(up_res);
                    })
                    .expect("add upsample pass");
                graph.pin_output(up_res).expect("pin bloom_up");
                let compiled = graph.compile().expect("compile bloom graph");

                let mut externals = ExternalBindings::new();
                externals.bind_texture(hdr_res, &hdr_tex, &hdr_view);
                externals.bind_texture(up_res, &out_tex, &out_view);

                {
                    // Share mutable access cleanly across sequential graph passes via RefCell.
                    let pass_cell = core::cell::RefCell::new(&mut bloom_pass);
                    let mut callbacks: BTreeMap<PassId, PassCallback<'_>> = BTreeMap::new();
                    callbacks.insert(
                        down_id,
                        Box::new(|ctx| {
                            pass_cell.borrow_mut().execute_downsample_pass(
                                ctx,
                                hdr_res,
                                down_res,
                                display_size,
                                &cfg,
                            )
                        }),
                    );
                    callbacks.insert(
                        up_id,
                        Box::new(|ctx| {
                            pass_cell.borrow_mut().execute_upsample_pass(
                                ctx,
                                down_res,
                                up_res,
                                display_size,
                                &cfg,
                            )
                        }),
                    );
                    executor
                        .execute(&dev, &compiled, &externals, &mut callbacks)
                        .unwrap_or_else(|e| {
                            panic!("bloom graph execution failed for {display_size:?}: {e:?}")
                        });
                }

                let half_w = (display_size[0] / 2).max(1);
                let half_h = (display_size[1] / 2).max(1);
                let px = readback_mip0_rgba16f(&dev, &out_tex, half_w, half_h);
                assert!(
                    px[0][0].is_finite() && px[0][0] > 0.5,
                    "expected finite positive bloom output on {display_size:?}, got {:?}",
                    px[0]
                );
            }

            bloom_pass.destroy();
            let err = pollster::block_on(dev.device().pop_error_scope());
            assert!(
                err.is_none(),
                "unexpected wgpu validation error on odd/tiny bloom viewports: {err:?}"
            );
        }
    }
}
