//! Frozen GPU uniform ABI, shared `@group(3)` sample bind group layout & WGSL header, and
//! [`RadianceCascades2DPass`] scaffolding for 2D Radiance Cascades (RC2D).
//!
//! This module freezes the WebGPU Core 16-byte aligned uniform structs, pass identifiers, texture
//! formats, and `@group(3)` Forward+/Sprite-Card sampling contract so the compute pass (`T2`) and
//! Forward+/Sprite-Card integration (`T3`) compile cleanly in parallel with zero ABI drift.

use core::num::NonZeroU64;

use crate::pipeline::uniforms::{SharedPipelineLayouts, canon4};
use crate::radiance_cascades::{
    RC2D_DEFAULT_NORMAL_Z_BIAS, RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS, Rc2dAtlasDimensions,
    ResolvedRc2dParams,
};
use crate::resource::estimate_texture_bytes;

/// Canonical render-graph pass name for rasterizing emitters and occluders into the RC2D scene map.
pub const PASS_RC2D_SCENE_MAP: &str = "rc2d_scene_map_pass";

/// Canonical render-graph pass name for Jump Flood Algorithm (JFA) distance-field generation.
pub const PASS_RC2D_JFA_DISTANCE: &str = "rc2d_jfa_distance_pass";

/// Canonical render-graph pass name for top-down Radiance Cascades 2D ray-marching and merging.
pub const PASS_RC2D_CASCADE_MERGE: &str = "rc2d_cascade_merge_pass";

/// HDR emissive + opacity scene-map texture format (`Rgba16Float`).
pub const RC2D_SCENE_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Scene-map depth attachment format (`Depth32Float`).
pub const RC2D_SCENE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Jump Flood Algorithm (JFA) packed seed coordinate texture format (`R32Uint`).
pub const RC2D_JFA_SEED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// Jump Flood Algorithm (JFA) unsigned Euclidean distance-field texture format (`R32Float`).
pub const RC2D_DISTANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Ping-pong Radiance Cascades spatial-angular atlas texture format (`Rgba16Float`).
pub const RC2D_CASCADE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Compute workgroup dimension along X and Y (`8`, total `64` invocations per workgroup).
pub const RC2D_WORKGROUP_SIZE: u32 = 8;

/// Frozen 144-byte scene-map rasterization frame uniform (`PASS_RC2D_SCENE_MAP`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rc2dSceneFrameUniform {
    /// Combined world-to-clip matrix matching the main camera (`64` B).
    pub view_proj: [[f32; 4]; 4],
    /// Unit camera right axis `xyz` + `w = is_ortho (0.0 | 1.0)` (`16` B).
    pub camera_right: [f32; 4],
    /// Unit camera up axis `xyz` + `w = is_pure_2d (0.0 | 1.0)` (`16` B).
    pub camera_up: [f32; 4],
    /// Directional light world travel direction `xyz` + `w = sun_bounce_strength` (`16` B).
    pub dir_light_dir_bounce: [f32; 4],
    /// Directional light linear RGB `color * intensity` + `w = enabled (0.0 | 1.0)` (`16` B).
    pub dir_light_color_enabled: [f32; 4],
    /// `[active_w, active_h, atlas_w, atlas_h]` (`16` B).
    pub size_params: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Rc2dSceneFrameUniform>() == 144);
    assert!(core::mem::size_of::<Rc2dSceneFrameUniform>() % 16 == 0);
};

/// Frozen 32-byte Jump Flood Algorithm (JFA) step uniform (`PASS_RC2D_JFA_DISTANCE`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rc2dJfaUniform {
    /// `[active_w, active_h, atlas_w, atlas_h]` (`16` B).
    pub size_step: [u32; 4],
    /// `[step_size, pass_index, 0, 0]` (`16` B).
    pub params: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Rc2dJfaUniform>() == 32);
    assert!(core::mem::size_of::<Rc2dJfaUniform>() % 16 == 0);
};

/// Frozen 64-byte per-cascade ray-march and bilinear merge uniform (`PASS_RC2D_CASCADE_MERGE`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rc2dCascadeUniform {
    /// `[active_w, active_h, atlas_w, atlas_h]` (`16` B).
    pub dims: [u32; 4],
    /// `[cascade_index, cascade_count, dir_side, ray_step_limit]` (`16` B).
    pub cascade_params: [u32; 4],
    /// `[upper_dir_side, has_upper (0 | 1), probe_w, probe_h]` (`16` B).
    pub upper_params: [u32; 4],
    /// `[interval_start_texels, interval_end_texels, 1.0 / atlas_w, 1.0 / atlas_h]` (`16` B).
    pub interval_params: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Rc2dCascadeUniform>() == 64);
    assert!(core::mem::size_of::<Rc2dCascadeUniform>() % 16 == 0);
};

/// Frozen 48-byte fragment sampling uniform bound at `@group(3) @binding(0)` in built-in
/// `forward_plus.wgsl` and `sprite_card.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rc2dSampleUniform {
    /// `[enabled (0 | 1), active_w, active_h, atlas_w]` (`16` B).
    pub flags: [u32; 4],
    /// `[atlas_h as f32, 1.0 / atlas_w, 1.0 / atlas_h, active_w / atlas_w]` (`16` B).
    pub atlas_params: [f32; 4],
    /// `[gi_intensity, normal_z_bias, clamped_normal_bias_texels (<= 0.35), active_h / atlas_h]` (`16` B).
    pub gi_params: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Rc2dSampleUniform>() == 48);
    assert!(core::mem::size_of::<Rc2dSampleUniform>() % 16 == 0);
};

impl Rc2dSampleUniform {
    /// Returns a zero-contribution disabled [`Rc2dSampleUniform`] (`flags[0] == 0`, safe unit
    /// reciprocals and zero GI intensity).
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            flags: [0, 1, 1, 1],
            atlas_params: [1.0, 1.0, 1.0, 1.0],
            gi_params: [0.0, RC2D_DEFAULT_NORMAL_Z_BIAS, 0.0, 1.0],
        }
    }

    /// Builds an active [`Rc2dSampleUniform`] from `dims` and `params`, hard-clamping
    /// `normal_sample_bias_texels` to `<= RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS` (`0.35`) and
    /// canonicalizing `-0.0 -> +0.0`.
    pub fn from_active(dims: Rc2dAtlasDimensions, params: &ResolvedRc2dParams) -> Self {
        let active_w = dims.active_size[0].max(1);
        let active_h = dims.active_size[1].max(1);
        let atlas_w = dims.atlas_size[0].max(1);
        let atlas_h = dims.atlas_size[1].max(1);
        let uv_scale = dims.active_to_atlas_uv_scale();

        let gi_intensity = if params.gi_intensity.is_finite() {
            params.gi_intensity.clamp(0.0, 8.0)
        } else {
            0.0
        };
        let normal_z_bias = if params.normal_z_bias.is_finite() {
            params.normal_z_bias.clamp(0.1, 2.0)
        } else {
            RC2D_DEFAULT_NORMAL_Z_BIAS
        };
        let clamped_normal_bias = if params.normal_sample_bias_texels.is_finite() {
            params
                .normal_sample_bias_texels
                .clamp(0.0, RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS)
        } else {
            0.0
        };

        Self {
            flags: [1, active_w, active_h, atlas_w],
            atlas_params: canon4([
                atlas_h as f32,
                1.0 / (atlas_w as f32),
                1.0 / (atlas_h as f32),
                uv_scale[0],
            ]),
            gi_params: canon4([
                gi_intensity,
                normal_z_bias,
                clamped_normal_bias,
                uv_scale[1],
            ]),
        }
    }
}

/// Canonical WGSL `@group(3)` declarations for built-in `forward_plus.wgsl` and `sprite_card.wgsl`,
/// matching [`create_rc2d_sample_bind_group_layout`].
pub const GROUP3_RC2D_SAMPLE_WGSL: &str = r#"
struct Rc2dSampleUniform {
    flags: vec4<u32>,
    atlas_params: vec4<f32>,
    gi_params: vec4<f32>,
};

@group(3) @binding(0) var<uniform> rc2d: Rc2dSampleUniform;
@group(3) @binding(1) var rc2d_cascade0_tex: texture_2d<f32>;
@group(3) @binding(2) var rc2d_linear_sampler: sampler;
"#;

/// Creates the frozen `@group(3)` `wgpu::BindGroupLayout` (`FRAGMENT` visibility) consumed by
/// built-in `forward_plus.wgsl` and `sprite_card.wgsl` when sampling Cascade 0 GI.
pub fn create_rc2d_sample_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let frag = wgpu::ShaderStages::FRAGMENT;
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tethys-bgl-rc2d-sample-group3"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: frag,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(
                        core::mem::size_of::<Rc2dSampleUniform>() as u64
                    ),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: frag,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: frag,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

/// Persistent fallback `@group(3)` resources bound whenever 2D Radiance Cascades are bypassed or
/// disabled (created once at initialization with zero per-frame allocations).
#[derive(Debug)]
pub struct Rc2dDisabledResources {
    uniform_buffer: wgpu::Buffer,
    black_texture: wgpu::Texture,
    black_view: wgpu::TextureView,
    linear_sampler: wgpu::Sampler,
    bind_group: wgpu::BindGroup,
    buffer_vram_bytes: u64,
    texture_vram_bytes: u64,
}

impl Rc2dDisabledResources {
    /// Returns the pre-built disabled `@group(3)` `wgpu::BindGroup`.
    #[inline]
    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// Returns the persistent disabled [`Rc2dSampleUniform`] GPU buffer.
    #[inline]
    pub fn uniform_buffer(&self) -> &wgpu::Buffer {
        &self.uniform_buffer
    }

    /// Returns the persistent 1x1 black fallback `wgpu::TextureView`.
    #[inline]
    pub fn black_view(&self) -> &wgpu::TextureView {
        &self.black_view
    }

    /// Returns the persistent linear clamp `wgpu::Sampler`.
    #[inline]
    pub fn linear_sampler(&self) -> &wgpu::Sampler {
        &self.linear_sampler
    }

    /// Returns estimated persistent buffer VRAM bytes (`48` B).
    #[inline]
    pub const fn buffer_vram_bytes(&self) -> u64 {
        self.buffer_vram_bytes
    }

    /// Returns estimated persistent texture VRAM bytes.
    #[inline]
    pub const fn texture_vram_bytes(&self) -> u64 {
        self.texture_vram_bytes
    }

    /// Returns total estimated persistent VRAM bytes (`buffer + texture`).
    #[inline]
    pub const fn total_vram_bytes(&self) -> u64 {
        self.buffer_vram_bytes
            .saturating_add(self.texture_vram_bytes)
    }

    /// Explicitly destroys the underlying fallback GPU buffer and 1x1 black texture.
    pub fn destroy(&self) {
        self.uniform_buffer.destroy();
        self.black_texture.destroy();
    }
}

/// Allocates the persistent 1x1 black fallback texture, linear clamp sampler, disabled
/// [`Rc2dSampleUniform`] buffer, and pre-built disabled `@group(3)` `BindGroup` once at init.
pub fn create_rc2d_disabled_resources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
) -> Rc2dDisabledResources {
    let uniform_size = core::mem::size_of::<Rc2dSampleUniform>() as u64;
    let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tethys-rc2d-disabled-sample-uniform"),
        size: uniform_size,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let disabled_uniform = Rc2dSampleUniform::disabled();
    queue.write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&disabled_uniform));

    let tex_format = wgpu::TextureFormat::Rgba8Unorm;
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    let black_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tethys-rc2d-disabled-black-1x1"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: tex_format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let black_rgba: [u8; 4] = [0, 0, 0, 0];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &black_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &black_rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        size,
    );
    let black_view = black_texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("tethys-rc2d-disabled-black-1x1-view"),
        format: Some(tex_format),
        dimension: Some(wgpu::TextureViewDimension::D2),
        ..Default::default()
    });

    let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("tethys-rc2d-linear-clamp-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tethys-rc2d-disabled-sample-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&black_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&linear_sampler),
            },
        ],
    });

    let texture_vram_bytes = estimate_texture_bytes(1, 1, 1, 1, 1, tex_format);

    Rc2dDisabledResources {
        uniform_buffer,
        black_texture,
        black_view,
        linear_sampler,
        bind_group,
        buffer_vram_bytes: uniform_size,
        texture_vram_bytes,
    }
}

/// Radiance Cascades 2D GPU pass container holding the frozen `@group(3)` sample layout and
/// pre-built disabled fallback resources (expanded with full Slang-Core JFA/cascade compute
/// pipelines in `T2`).
#[derive(Debug)]
pub struct RadianceCascades2DPass {
    sample_bind_group_layout: wgpu::BindGroupLayout,
    disabled_resources: Rc2dDisabledResources,
}

impl RadianceCascades2DPass {
    /// Initializes [`RadianceCascades2DPass`] and its persistent disabled `@group(3)` fallback
    /// bind group on `device`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _layouts: &SharedPipelineLayouts,
    ) -> Self {
        let sample_bind_group_layout = create_rc2d_sample_bind_group_layout(device);
        let disabled_resources =
            create_rc2d_disabled_resources(device, queue, &sample_bind_group_layout);
        Self {
            sample_bind_group_layout,
            disabled_resources,
        }
    }

    /// Returns the pre-built disabled `@group(3)` `wgpu::BindGroup` for bypassed frames.
    #[inline]
    pub fn disabled_sample_bind_group(&self) -> &wgpu::BindGroup {
        self.disabled_resources.bind_group()
    }

    /// Returns the frozen `@group(3)` `wgpu::BindGroupLayout` shared with Forward+ and Sprite-Card
    /// fragment shaders.
    #[inline]
    pub fn sample_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.sample_bind_group_layout
    }

    /// Releases resolution-dependent transient targets upon surface resize.
    #[inline]
    pub fn on_surface_resize(&mut self) {}

    /// Returns persistent GPU buffer VRAM bytes owned by this pass.
    #[inline]
    pub const fn persistent_buffer_vram_bytes(&self) -> u64 {
        self.disabled_resources.buffer_vram_bytes()
    }

    /// Returns persistent GPU texture/target VRAM bytes owned by this pass.
    #[inline]
    pub const fn persistent_target_vram_bytes(&self) -> u64 {
        self.disabled_resources.texture_vram_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radiance_cascades::{
        RC2D_DEFAULT_BASE_INTERVAL_TEXELS, RadianceCascades2DConfig, compute_rc2d_atlas_dims,
    };
    use crate::resource::RenderProfile;

    #[test]
    fn rc2d_pod_uniform_sizes_alignments_and_sample_uniform_builders() {
        assert_eq!(core::mem::size_of::<Rc2dSceneFrameUniform>(), 144);
        assert_eq!(core::mem::size_of::<Rc2dSceneFrameUniform>() % 16, 0);
        assert_eq!(core::mem::size_of::<Rc2dJfaUniform>(), 32);
        assert_eq!(core::mem::size_of::<Rc2dJfaUniform>() % 16, 0);
        assert_eq!(core::mem::size_of::<Rc2dCascadeUniform>(), 64);
        assert_eq!(core::mem::size_of::<Rc2dCascadeUniform>() % 16, 0);
        assert_eq!(core::mem::size_of::<Rc2dSampleUniform>(), 48);
        assert_eq!(core::mem::size_of::<Rc2dSampleUniform>() % 16, 0);

        let disabled = Rc2dSampleUniform::disabled();
        assert_eq!(disabled.flags, [0, 1, 1, 1]);
        assert_eq!(disabled.atlas_params, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(disabled.gi_params[0], 0.0);
        assert_eq!(disabled.gi_params[1], RC2D_DEFAULT_NORMAL_Z_BIAS);
        assert_eq!(disabled.gi_params[2], 0.0);
        assert_eq!(disabled.gi_params[3], 1.0);

        let cfg = RadianceCascades2DConfig::default();
        let mut params = cfg.effective_params(RenderProfile::WebLite);
        // Simulate an unclamped caller passing > 0.35 normal bias: from_active must hard-clamp <= 0.35.
        params.normal_sample_bias_texels = 0.99;
        let dims =
            compute_rc2d_atlas_dims([1920, 1080], params.resolution_scale, params.cascade_count);
        let active = Rc2dSampleUniform::from_active(dims, &params);
        assert_eq!(active.flags, [1, 480, 270, 480]);
        assert!((active.atlas_params[0] - 288.0).abs() < 1e-6);
        assert!((active.atlas_params[1] - (1.0 / 480.0)).abs() < 1e-6);
        assert!((active.atlas_params[2] - (1.0 / 288.0)).abs() < 1e-6);
        assert!((active.atlas_params[3] - 1.0).abs() < 1e-6);
        assert!((active.gi_params[0] - 1.0).abs() < 1e-6);
        assert!((active.gi_params[1] - RC2D_DEFAULT_NORMAL_Z_BIAS).abs() < 1e-6);
        assert!(
            active.gi_params[2] <= RC2D_MAX_NORMAL_SAMPLE_BIAS_TEXELS + 1e-6,
            "normal_sample_bias_texels must remain clamped <= 0.35"
        );
        assert!((active.gi_params[3] - (270.0 / 288.0)).abs() < 1e-6);

        // Verify base interval constant is referenced cleanly.
        assert_eq!(RC2D_DEFAULT_BASE_INTERVAL_TEXELS, 1.5);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_validates_group3_rc2d_sample_layout_wgsl_and_pass_stub() {
        let Some((_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device() else {
            return;
        };
        let raw_device = dev.device();
        raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

        let layouts = SharedPipelineLayouts::new(raw_device).expect("SharedPipelineLayouts");
        let mut pass = RadianceCascades2DPass::new(raw_device, dev.queue(), &layouts);
        assert!(pass.persistent_buffer_vram_bytes() >= 48);
        assert!(pass.persistent_target_vram_bytes() >= 4);
        let _bg = pass.disabled_sample_bind_group();
        pass.on_surface_resize();

        // Compile GROUP3_RC2D_SAMPLE_WGSL into a real fragment shader against the layout.
        let wgsl = format!(
            "{GROUP3_RC2D_SAMPLE_WGSL}\n\
            @vertex\n\
            fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {{\n\
                let x = f32((vid & 1u) * 2u) * 2.0 - 1.0;\n\
                let y = f32((vid >> 1u) * 2u) * 2.0 - 1.0;\n\
                return vec4<f32>(x, y, 0.0, 1.0);\n\
            }}\n\
            @fragment\n\
            fn fs_main() -> @location(0) vec4<f32> {{\n\
                if (rc2d.flags.x == 0u) {{ return vec4<f32>(0.0, 0.0, 0.0, 1.0); }}\n\
                let c = textureSampleLevel(rc2d_cascade0_tex, rc2d_linear_sampler, vec2<f32>(0.5, 0.5), 0.0);\n\
                return vec4<f32>(c.rgb * rc2d.gi_params.x, 1.0);\n\
            }}"
        );
        let shader = raw_device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rc2d-group3-abi-smoke"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pl = raw_device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rc2d-group3-abi-smoke-pl"),
            bind_group_layouts: &[
                &layouts.frame_lighting_layout,
                &layouts.material_layout,
                &layouts.mesh_instance_layout,
                pass.sample_bind_group_layout(),
            ],
            push_constant_ranges: &[],
        });
        let _pipe = raw_device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rc2d-group3-abi-smoke-pipe"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let validation_err = pollster::block_on(raw_device.pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error: {validation_err:?}"
        );
    }
}
