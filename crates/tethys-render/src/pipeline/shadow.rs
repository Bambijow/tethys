//! Sphere-stabilized Cascaded Shadow Maps (`2–4` cascades) for static 3D meshes, GPU-skinned 3D
//! meshes, and two-sided alpha-tested 2D/HD-2D Sprite-Cards.
//!
//! Consumes [`SharedPipelineLayouts::shadow_pass_layout`],
//! [`SharedPipelineLayouts::mesh_instance_layout`], and
//! [`SharedPipelineLayouts::sprite_instance_layout`] directly with zero duplicate bind-group
//! layouts, using disjoint pre-pass [`AlignedUniformPacker`] uploads for every cascade, mesh
//! instance, skinning palette slice, and Sprite-Card draw.

use core::num::NonZeroU64;
use std::collections::BTreeMap;

use tethys_assets::TextureFilter;
use tethys_core::Handle;
use tethys_core::math::{Mat4, Vec3, Vec4, canonicalize_zero_f32};

use crate::counters::FrameCounters;
use crate::error::{RenderError, RenderResult};
use crate::graph::executor::PassExecutionContext;
use crate::pipeline::uniforms::{
    GROUP0_SHADOW_PASS_WGSL, GROUP2_SPRITE_INSTANCE_WGSL, MAX_SHADOW_CASCADES, MIN_SHADOW_CASCADES,
    MeshInstanceUniform, SHARED_ABI_WGSL, ShadowCascadePassUniform, ShadowUniforms,
    SharedPipelineLayouts, SkinningPaletteUniform, SpriteCardGpuInstance, canon4,
    mat4_to_canon_cols,
};
use crate::postprocess::{
    AUTO_SHADOW_BIAS_SENTINEL, SDSM_CASCADE_PASS_STRIDE_BYTES, ShadowBiasMode,
};
use crate::presentation::{DirectionalLight, MeshTag, SpriteCardInstance, TextureTag};
use crate::resource::{RenderProfile, ResourceId, TextureDesc};
use crate::scene::camera::{CameraMatrices, canonicalize_mat4};
use crate::scene::gpu_assets::{
    AlignedUniformPacker, GpuResourceRegistry, GpuVertex, GrowableGpuBuffer,
};

/// Default practical split scheme (PSSM) logarithmic/linear blend factor (`0.65`).
pub const CSM_PSSM_LAMBDA: f32 = 0.65;

/// Quantization granularity for rotation-invariant bounding-sphere radii (`ceil(r * 16) / 16`).
const SPHERE_RADIUS_QUANTIZATION: f32 = 16.0;

/// Raw WGSL shadow caster body concatenated after [`SHARED_ABI_WGSL`],
/// [`GROUP0_SHADOW_PASS_WGSL`], and [`GROUP2_SPRITE_INSTANCE_WGSL`].
pub const SHADOW_CASTER_BODY_WGSL: &str = include_str!("../shaders/shadow_caster.wgsl");

/// Computed directional Cascaded Shadow Map (`2..=4` cascades) matrices, split depths,
/// rotation-invariant bounding-sphere extents, and ready-to-upload [`ShadowUniforms`].
#[derive(Clone, Debug, PartialEq)]
pub struct ShadowCascadeData {
    /// `true` when directional shadows are active (`cascade_count >= MIN_SHADOW_CASCADES`).
    pub enabled: bool,
    /// Active cascade count (`0` when disabled, otherwise `2..=4`).
    pub cascade_count: u32,
    /// Effective square texel resolution of each shadow cascade layer.
    pub shadow_map_size: u32,
    /// World-to-light-clip `[0, 1]` orthographic matrices for cascades `0..4`.
    /// Inactive slots hold `Mat4::IDENTITY`.
    pub cascade_view_proj: [Mat4; MAX_SHADOW_CASCADES as usize],
    /// Positive view-space far split plane depths for cascades `0..4` (`f32::MAX` when inactive).
    pub cascade_splits: [f32; MAX_SHADOW_CASCADES as usize],
    /// Stabilized rotation-invariant orthographic diameter (`2.0 * R`) in meters per cascade (`0.0` when inactive).
    pub cascade_ortho_extents: [f32; MAX_SHADOW_CASCADES as usize],
    /// World-space shadow texel size (`(2.0 * R) / shadow_map_size`) in meters per cascade (`0.0` when inactive).
    pub cascade_texel_sizes: [f32; MAX_SHADOW_CASCADES as usize],
    /// Snapped light-space XY centers `[center_ls.x, center_ls.y]` per cascade (`[0.0, 0.0]` when inactive).
    pub cascade_snapped_centers_ls: [[f32; 2]; MAX_SHADOW_CASCADES as usize],
    /// Frozen GPU uniform block ready to upload to `@group(0) @binding(1)`.
    pub uniforms: ShadowUniforms,
}

impl ShadowCascadeData {
    /// Returns a clean disabled [`ShadowCascadeData`] with identity matrices, `enabled: false`,
    /// `cascade_count: 0`, and zero NaNs / degenerate projections.
    pub fn disabled(shadow_map_size: u32) -> Self {
        Self {
            enabled: false,
            cascade_count: 0,
            shadow_map_size: shadow_map_size.max(1),
            cascade_view_proj: [Mat4::IDENTITY; MAX_SHADOW_CASCADES as usize],
            cascade_splits: [f32::MAX; MAX_SHADOW_CASCADES as usize],
            cascade_ortho_extents: [0.0; MAX_SHADOW_CASCADES as usize],
            cascade_texel_sizes: [0.0; MAX_SHADOW_CASCADES as usize],
            cascade_snapped_centers_ls: [[0.0, 0.0]; MAX_SHADOW_CASCADES as usize],
            uniforms: ShadowUniforms::disabled(),
        }
    }

    /// Builds the frozen 112-byte [`ShadowCascadePassUniform`] for `cascade_idx`, embedding the
    /// main camera's `(right, up, position)` basis so two-sided billboarded Sprite-Card shadow
    /// casters reconstruct the exact same quad orientation as the Forward+ pass.
    pub fn pass_uniform(
        &self,
        cascade_idx: u32,
        camera: &CameraMatrices,
    ) -> ShadowCascadePassUniform {
        let idx = (cascade_idx as usize).min((MAX_SHADOW_CASCADES - 1) as usize);
        ShadowCascadePassUniform {
            light_view_proj: mat4_to_canon_cols(self.cascade_view_proj[idx]),
            camera_right: canon4([camera.right.x, camera.right.y, camera.right.z, 0.0]),
            camera_up: canon4([camera.up.x, camera.up.y, camera.up.z, 0.0]),
            camera_pos: canon4([
                camera.snapped_position.x,
                camera.snapped_position.y,
                camera.snapped_position.z,
                camera.pixels_per_unit,
            ]),
        }
    }

    /// Returns a copy of `self` with [`Self::uniforms`] updated for `bias_mode`.
    #[inline]
    pub const fn with_bias_mode(mut self, bias_mode: ShadowBiasMode) -> Self {
        self.uniforms = self.uniforms.with_bias_mode(bias_mode);
        self
    }
}

impl ShadowUniforms {
    /// Returns a copy of `self` with `shadow_params[0]` set to [`AUTO_SHADOW_BIAS_SENTINEL`]
    /// (`-1.0`) so `forward_plus.wgsl` and `sprite_card.wgsl` compute analytical normal-offset
    /// shadow bias scaled by each cascade's world-space texel size and surface grazing angle.
    #[inline]
    pub const fn with_analytical_auto_bias(mut self) -> Self {
        self.shadow_params[0] = AUTO_SHADOW_BIAS_SENTINEL;
        self
    }

    /// Returns a copy of `self` configured for `bias_mode` (`Analytical` encodes
    /// [`AUTO_SHADOW_BIAS_SENTINEL`]; `ManualLegacy` preserves explicit bias parameters).
    #[inline]
    pub const fn with_bias_mode(self, bias_mode: ShadowBiasMode) -> Self {
        match bias_mode {
            ShadowBiasMode::Analytical => self.with_analytical_auto_bias(),
            ShadowBiasMode::ManualLegacy => self,
        }
    }
}

/// Computes `2..=4` rotation-invariant bounding-sphere-stabilized Cascaded Shadow Map matrices
/// for `camera` and optional `directional_light`.
///
/// - Returns [`ShadowCascadeData::disabled`] (identity matrices, `enabled: false`, `cascade_count: 0`)
///   when `directional_light` is `None` or `!light.cast_shadows`.
/// - Uses PSSM logarithmic/linear blending (`lambda = 0.65`) for perspective cameras and linear
///   splits for orthographic cameras.
/// - Derives each cascade's orthographic width/height (`2.0 * R`) from the cascade frustum slice's
///   bounding sphere (`R = ceil(radius * 16.0) / 16.0`), texel-snaps the light-space center onto
///   the world-locked `(2.0 * R) / shadow_map_size` grid, and extrudes light-space `near` backward
///   along `-light_dir` by `light.caster_near_margin`.
pub fn compute_shadow_cascades(
    camera: &CameraMatrices,
    directional_light: Option<&DirectionalLight>,
    render_profile: RenderProfile,
    shadow_map_size: u32,
) -> ShadowCascadeData {
    let safe_size = shadow_map_size.max(1);
    let Some(light) = directional_light else {
        return ShadowCascadeData::disabled(safe_size);
    };
    if !light.cast_shadows {
        return ShadowCascadeData::disabled(safe_size);
    }

    let cascade_count = light
        .cascade_count
        .unwrap_or(match render_profile {
            RenderProfile::WebLite => 2,
            RenderProfile::IndieStandard => 4,
        })
        .clamp(MIN_SHADOW_CASCADES, MAX_SHADOW_CASCADES);

    let raw_dir = Vec3::from_array(light.direction);
    let light_dir = if raw_dir.is_finite() && raw_dir.length_squared() > 1e-12 {
        raw_dir.normalize()
    } else {
        Vec3::NEG_Y
    };

    // Orthonormal right-handed light basis `(light_right, light_up, light_back = -light_dir)`
    // with safe handling when `light_dir` is nearly collinear with world `+Y`.
    let ref_up = if light_dir.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let light_right = light_dir.cross(ref_up).normalize();
    let light_up = light_right.cross(light_dir).normalize();
    let light_back = -light_dir;

    let inv_view = camera.view.inverse();
    let ndc_corners = [(-1.0_f32, -1.0_f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)];
    let mut near_rays_vs = [Vec3::ZERO; 4];
    for (k, &(nx, ny)) in ndc_corners.iter().enumerate() {
        let p = camera.inv_proj * Vec4::new(nx, ny, 0.0, 1.0);
        let inv_w = if p.w.abs() > 1e-7 { 1.0 / p.w } else { 1.0 };
        near_rays_vs[k] = p.truncate() * inv_w;
    }

    let (near, far) = if camera.is_ortho {
        let n = camera.near;
        let f = camera.far.max(n + 1e-3);
        (n, f)
    } else {
        let n = camera.near.max(1e-4);
        let f = camera.far.max(n + 1e-3);
        (n, f)
    };

    let mut splits = [f32::MAX; MAX_SHADOW_CASCADES as usize];
    for i in 0..cascade_count {
        let p = ((i + 1) as f32) / (cascade_count as f32);
        let split_far = if camera.is_ortho {
            near + (far - near) * p
        } else {
            let log_split = near * (far / near).powf(p);
            let uni_split = near + (far - near) * p;
            CSM_PSSM_LAMBDA * log_split + (1.0 - CSM_PSSM_LAMBDA) * uni_split
        };
        splits[i as usize] = canonicalize_zero_f32(split_far);
    }

    let margin = if light.caster_near_margin.is_finite() {
        light.caster_near_margin.max(0.0)
    } else {
        0.0
    };

    let mut cascade_view_proj = [Mat4::IDENTITY; MAX_SHADOW_CASCADES as usize];
    let mut cascade_ortho_extents = [0.0_f32; MAX_SHADOW_CASCADES as usize];
    let mut cascade_texel_sizes = [0.0_f32; MAX_SHADOW_CASCADES as usize];
    let mut cascade_snapped_centers_ls = [[0.0_f32; 2]; MAX_SHADOW_CASCADES as usize];
    let mut gpu_vp = [Mat4::IDENTITY.to_cols_array_2d(); MAX_SHADOW_CASCADES as usize];

    for c in 0..(cascade_count as usize) {
        let split_near = if c == 0 { near } else { splits[c - 1] };
        let split_far = splits[c];

        // Compute the 8 frustum slice corners in view space first so the bounding-sphere radius
        // depends ONLY on projection + split depths and is strictly invariant to camera rotation.
        let mut corners_vs = [Vec3::ZERO; 8];
        for k in 0..4 {
            let ray = near_rays_vs[k];
            if camera.is_ortho {
                corners_vs[k] = Vec3::new(ray.x, ray.y, -split_near);
                corners_vs[k + 4] = Vec3::new(ray.x, ray.y, -split_far);
            } else {
                let denom = if ray.z.abs() > 1e-6 { ray.z } else { -1e-6 };
                let s_near = (-split_near) / denom;
                let s_far = (-split_far) / denom;
                corners_vs[k] = Vec3::new(ray.x * s_near, ray.y * s_near, -split_near);
                corners_vs[k + 4] = Vec3::new(ray.x * s_far, ray.y * s_far, -split_far);
            }
        }

        let mut center_vs = Vec3::ZERO;
        for pt in &corners_vs {
            center_vs += *pt;
        }
        center_vs *= 0.125;

        let mut raw_radius = 0.0_f32;
        for pt in &corners_vs {
            let d = (*pt - center_vs).length();
            if d > raw_radius {
                raw_radius = d;
            }
        }
        let radius = ((raw_radius * SPHERE_RADIUS_QUANTIZATION).ceil()
            / SPHERE_RADIUS_QUANTIZATION)
            .max(1e-3);
        let diameter = 2.0 * radius;
        let texel_size = diameter / (safe_size as f32);

        // Transform the slice center into world space and project into the world-locked light frame.
        let center_ws = (inv_view * center_vs.extend(1.0)).truncate();
        let raw_center_ls_x = light_right.dot(center_ws);
        let raw_center_ls_y = light_up.dot(center_ws);
        let center_ls_z = light_back.dot(center_ws);

        // Texel-snap light-space XY to integer multiples of `texel_size`.
        let snapped_x = (raw_center_ls_x / texel_size).floor() * texel_size;
        let snapped_y = (raw_center_ls_y / texel_size).floor() * texel_size;

        // Place the light eye behind the bounding sphere along `-light_dir` (= `+light_back`)
        // by `radius + margin` so tall/off-frustum casters never clip against the near plane.
        let eye_ls_z = center_ls_z + radius + margin;
        let eye_ws = light_right * snapped_x + light_up * snapped_y + light_back * eye_ls_z;

        let light_view = Mat4::from_cols(
            Vec4::new(light_right.x, light_up.x, light_back.x, 0.0),
            Vec4::new(light_right.y, light_up.y, light_back.y, 0.0),
            Vec4::new(light_right.z, light_up.z, light_back.z, 0.0),
            Vec4::new(
                -light_right.dot(eye_ws),
                -light_up.dot(eye_ws),
                -light_back.dot(eye_ws),
                1.0,
            ),
        );

        let z_range = (2.0 * radius + margin).max(1e-3);
        let light_proj = Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.0, z_range);
        let vp = canonicalize_mat4(light_proj * light_view);

        cascade_view_proj[c] = vp;
        cascade_ortho_extents[c] = canonicalize_zero_f32(diameter);
        cascade_texel_sizes[c] = canonicalize_zero_f32(texel_size);
        cascade_snapped_centers_ls[c] = [
            canonicalize_zero_f32(snapped_x),
            canonicalize_zero_f32(snapped_y),
        ];
        gpu_vp[c] = mat4_to_canon_cols(vp);
    }

    let normal_bias = if light.normal_bias.is_finite() {
        light.normal_bias
    } else {
        0.0
    };
    let constant_bias = if light.constant_bias.is_finite() {
        light.constant_bias
    } else {
        0.0
    };

    let uniforms = ShadowUniforms {
        cascade_view_proj: gpu_vp,
        cascade_splits: splits,
        shadow_params: canon4([
            normal_bias,
            constant_bias,
            1.0 / (safe_size as f32),
            cascade_count as f32,
        ]),
    };

    ShadowCascadeData {
        enabled: true,
        cascade_count,
        shadow_map_size: safe_size,
        cascade_view_proj,
        cascade_splits: splits,
        cascade_ortho_extents,
        cascade_texel_sizes,
        cascade_snapped_centers_ls,
        uniforms,
    }
}

/// Constructs a Render-Graph transient [`TextureDesc`] for the `Depth32Float` `2DArray`
/// directional shadow map texture (`cascade_count` clamped to `2..=4`).
pub fn shadow_map_texture_desc(shadow_map_size: u32, cascade_count: u32) -> TextureDesc {
    let size = shadow_map_size.max(1);
    let layers = cascade_count.clamp(MIN_SHADOW_CASCADES, MAX_SHADOW_CASCADES);
    TextureDesc::new_2d_array(
        "tethys-csm-shadow-map",
        size,
        size,
        layers,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    )
}

/// Creates a `TextureViewDimension::D2Array` `DepthOnly` view spanning `0..cascade_count` layers
/// of `shadow_texture` for binding into `Group 0` (`SharedPipelineLayouts::frame_lighting_layout`).
pub fn create_shadow_array_view(
    shadow_texture: &wgpu::Texture,
    cascade_count: u32,
) -> wgpu::TextureView {
    let layers = cascade_count.clamp(1, MAX_SHADOW_CASCADES);
    shadow_texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("tethys-csm-shadow-d2array-view"),
        format: Some(wgpu::TextureFormat::Depth32Float),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        aspect: wgpu::TextureAspect::DepthOnly,
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(layers),
        ..Default::default()
    })
}

/// Returns the complete concatenated WGSL source for the directional shadow caster pipelines
/// (`SHARED_ABI_WGSL + GROUP0_SHADOW_PASS_WGSL + GROUP2_SPRITE_INSTANCE_WGSL + SHADOW_CASTER_BODY_WGSL`).
pub fn shadow_caster_wgsl_source() -> String {
    format!(
        "{SHARED_ABI_WGSL}\n{GROUP0_SHADOW_PASS_WGSL}\n{GROUP2_SPRITE_INSTANCE_WGSL}\n{SHADOW_CASTER_BODY_WGSL}"
    )
}

/// Per-instance 3D mesh shadow caster submission passed to [`CascadedShadowPass::prepare`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MeshShadowDraw {
    /// Uploaded mesh asset handle inside [`GpuResourceRegistry`].
    pub mesh: Handle<MeshTag>,
    /// Requested mesh LOD level (`0` = highest detail).
    pub lod_level: u8,
    /// Local-to-world model transform matrix.
    pub model: Mat4,
    /// Whether GPU skeletal skinning is active (`skin_flags[0] == 1`).
    pub is_skinned: bool,
    /// Starting index inside the frame's `joint_palettes` slice when `is_skinned == true`.
    pub joint_palette_offset: u32,
    /// Number of skinning joint matrices for this instance (`<= MAX_SKIN_JOINTS`).
    pub joint_count: u16,
    /// Whether back-face culling is disabled (`cull_mode: None`) for this mesh caster.
    pub double_sided: bool,
}

/// Per-instance 2D/HD-2D Sprite-Card shadow caster submission passed to [`CascadedShadowPass::prepare`].
#[derive(Clone, Debug, PartialEq)]
pub struct SpriteShadowDraw {
    /// Sprite-Card instance descriptor (billboard mode, size/pivot, UVs, flips, alpha mode, textures).
    pub card: SpriteCardInstance,
    /// Optional pre-snapped world transform override (e.g. pixel-grid snapped origin matching `T3`).
    pub model_override: Option<Mat4>,
}

#[derive(Copy, Clone, Debug)]
struct PreparedMeshDraw {
    mesh: Handle<MeshTag>,
    lod_level: u8,
    instance_offset: u32,
    palette_offset: u32,
    double_sided: bool,
}

#[derive(Copy, Clone, Debug)]
struct PreparedSpriteDraw {
    bind_group_index: usize,
    instance_offset: u32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct SpriteTextureBindKey {
    albedo: Handle<TextureTag>,
    normal: Handle<TextureTag>,
    emissive: Handle<TextureTag>,
    nearest_filter: bool,
}

/// Directional Cascaded Shadow Map (`2–4` cascades) render pass supporting static 3D meshes,
/// GPU-skinned 3D meshes, and two-sided (`cull_mode: None`) alpha-tested Sprite-Cards.
///
/// Packs all cascade pass uniforms, mesh instance uniforms, skeletal joint palettes, and
/// Sprite-Card instance uniforms once per frame into disjoint sub-ranges of persistent
/// [`GrowableGpuBuffer`]s before opening any cascade depth render pass.
#[derive(Debug)]
pub struct CascadedShadowPass {
    mesh_pipeline_back_culled: wgpu::RenderPipeline,
    mesh_pipeline_double_sided: wgpu::RenderPipeline,
    sprite_pipeline: wgpu::RenderPipeline,

    shadow_pass_layout: wgpu::BindGroupLayout,
    mesh_instance_layout: wgpu::BindGroupLayout,
    sprite_instance_layout: wgpu::BindGroupLayout,
    empty_bind_group: wgpu::BindGroup,

    cascade_pass_stride_bytes: u32,
    cascade_pass_packer: AlignedUniformPacker,
    mesh_instance_packer: AlignedUniformPacker,
    skinning_palette_packer: AlignedUniformPacker,
    sprite_instance_packer: AlignedUniformPacker,

    cascade_pass_buffer: GrowableGpuBuffer,
    mesh_instance_buffer: GrowableGpuBuffer,
    skinning_palette_buffer: GrowableGpuBuffer,
    sprite_instance_buffer: GrowableGpuBuffer,

    cascade_pass_bind_group: Option<wgpu::BindGroup>,
    mesh_instance_bind_group: Option<wgpu::BindGroup>,

    prepared_enabled: bool,
    prepared_cascade_count: u32,
    prepared_cascade_offsets: [u32; MAX_SHADOW_CASCADES as usize],
    prepared_mesh_draws: Vec<PreparedMeshDraw>,
    prepared_sprite_draws: Vec<PreparedSpriteDraw>,
    prepared_sprite_bind_groups: Vec<wgpu::BindGroup>,
}

impl CascadedShadowPass {
    /// Creates all directional shadow caster pipelines and persistent growable dynamic uniform
    /// buffers bound directly to `T1`'s frozen [`SharedPipelineLayouts`].
    pub fn new(device: &wgpu::Device, layouts: &SharedPipelineLayouts) -> Self {
        let wgsl_src = shadow_caster_wgsl_source();
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tethys-shadow-caster-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });

        let mesh_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-csm-mesh-pipeline-layout"),
            bind_group_layouts: &[&layouts.shadow_pass_layout, &layouts.mesh_instance_layout],
            push_constant_ranges: &[],
        });

        let empty_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tethys-csm-empty-group1-bgl"),
            entries: &[],
        });
        let empty_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tethys-csm-empty-group1-bg"),
            layout: &empty_bgl,
            entries: &[],
        });

        let sprite_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tethys-csm-sprite-pipeline-layout"),
                bind_group_layouts: &[
                    &layouts.shadow_pass_layout,
                    &empty_bgl,
                    &layouts.sprite_instance_layout,
                ],
                push_constant_ranges: &[],
            });

        let depth_stencil = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let create_mesh_pipeline = |label: &str, cull_mode: Option<wgpu::Face>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&mesh_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader_module,
                    entry_point: Some("vs_mesh_shadow"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[GpuVertex::desc()],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: depth_stencil.clone(),
                multisample: wgpu::MultisampleState::default(),
                fragment: None,
                multiview: None,
                cache: None,
            })
        };

        let mesh_pipeline_back_culled = create_mesh_pipeline(
            "tethys-csm-mesh-pipeline-back-culled",
            Some(wgpu::Face::Back),
        );
        let mesh_pipeline_double_sided =
            create_mesh_pipeline("tethys-csm-mesh-pipeline-double-sided", None);

        let sprite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tethys-csm-sprite-pipeline-two-sided"),
            layout: Some(&sprite_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some("vs_sprite_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                // Two-sided so flat Sprite-Card quads never vanish when backlit!
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some("fs_sprite_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
            }),
            multiview: None,
            cache: None,
        });

        let align = layouts.min_uniform_offset_alignment;
        let cascade_stride = align.max(SDSM_CASCADE_PASS_STRIDE_BYTES);
        let cascade_pass_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-csm-cascade-pass-uniforms",
            u64::from(cascade_stride) * u64::from(MAX_SHADOW_CASCADES),
            wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
        );
        let mesh_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-csm-mesh-instance-uniforms",
            u64::from(align) * 16,
            wgpu::BufferUsages::UNIFORM,
        );
        let skinning_palette_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-csm-skinning-palette-uniforms",
            core::mem::size_of::<SkinningPaletteUniform>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let sprite_instance_buffer = GrowableGpuBuffer::new(
            device,
            "tethys-csm-sprite-instance-uniforms",
            u64::from(align) * 16,
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            mesh_pipeline_back_culled,
            mesh_pipeline_double_sided,
            sprite_pipeline,
            shadow_pass_layout: layouts.shadow_pass_layout.clone(),
            mesh_instance_layout: layouts.mesh_instance_layout.clone(),
            sprite_instance_layout: layouts.sprite_instance_layout.clone(),
            empty_bind_group,
            cascade_pass_stride_bytes: cascade_stride,
            cascade_pass_packer: AlignedUniformPacker::new(cascade_stride),
            mesh_instance_packer: AlignedUniformPacker::new(align),
            skinning_palette_packer: AlignedUniformPacker::new(align),
            sprite_instance_packer: AlignedUniformPacker::new(align),
            cascade_pass_buffer,
            mesh_instance_buffer,
            skinning_palette_buffer,
            sprite_instance_buffer,
            cascade_pass_bind_group: None,
            mesh_instance_bind_group: None,
            prepared_enabled: false,
            prepared_cascade_count: 0,
            prepared_cascade_offsets: [0; MAX_SHADOW_CASCADES as usize],
            prepared_mesh_draws: Vec::new(),
            prepared_sprite_draws: Vec::new(),
            prepared_sprite_bind_groups: Vec::new(),
        }
    }

    /// Packs all cascade pass uniforms, 3D mesh instances, multi-skeleton joint palettes, and
    /// Sprite-Card shadow caster instances into disjoint aligned uniform buffer slices and uploads
    /// them once pre-pass before opening any cascade render pass.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &CameraMatrices,
        cascades: &ShadowCascadeData,
        mesh_draws: &[MeshShadowDraw],
        joint_palettes: &[Mat4],
        sprite_draws: &[SpriteShadowDraw],
        registry: &GpuResourceRegistry,
    ) -> RenderResult<()> {
        self.cascade_pass_packer.clear();
        self.mesh_instance_packer.clear();
        self.skinning_palette_packer.clear();
        self.sprite_instance_packer.clear();
        self.prepared_mesh_draws.clear();
        self.prepared_sprite_draws.clear();
        self.prepared_sprite_bind_groups.clear();
        self.prepared_cascade_offsets = [0; MAX_SHADOW_CASCADES as usize];

        if !cascades.enabled || cascades.cascade_count == 0 {
            self.prepared_enabled = false;
            self.prepared_cascade_count = 0;
            return Ok(());
        }

        let active_cascades = cascades.cascade_count.min(MAX_SHADOW_CASCADES);
        for c in 0..active_cascades {
            let pass_u = cascades.pass_uniform(c, camera);
            self.prepared_cascade_offsets[c as usize] = self.cascade_pass_packer.push(&pass_u)?;
        }

        // Always stage an identity palette at dynamic offset 0 for static mesh draws.
        let identity_palette = SkinningPaletteUniform::identity();
        let identity_palette_offset = self.skinning_palette_packer.push(&identity_palette)?;
        let mut palette_offset_cache: BTreeMap<(u32, u16), u32> = BTreeMap::new();

        for draw in mesh_draws {
            if registry.mesh(draw.mesh).is_none() {
                continue;
            }
            let (is_skinned, palette_offset, joint_count) = if draw.is_skinned
                && draw.joint_count > 0
            {
                let start = draw.joint_palette_offset as usize;
                let count = draw.joint_count as usize;
                let end = start.checked_add(count).ok_or_else(|| {
                    RenderError::invalid_skeleton(
                        "shadow caster joint_palette_offset + joint_count overflowed usize",
                    )
                })?;
                if end > joint_palettes.len() {
                    return Err(RenderError::invalid_skeleton(format!(
                        "shadow caster joint slice {start}..{end} out of bounds for joint_palettes length {}",
                        joint_palettes.len()
                    )));
                }
                let key = (draw.joint_palette_offset, draw.joint_count);
                let dyn_off = if let Some(&cached) = palette_offset_cache.get(&key) {
                    cached
                } else {
                    let packed =
                        SkinningPaletteUniform::from_joint_slice(&joint_palettes[start..end])?;
                    let off = self.skinning_palette_packer.push(&packed)?;
                    palette_offset_cache.insert(key, off);
                    off
                };
                (true, dyn_off, u32::from(draw.joint_count))
            } else {
                (false, identity_palette_offset, 0)
            };

            // Each skeleton occupies its own aligned 8,192 B dynamic slice, so `joint_offset`
            // relative to the bound `SkinningPaletteUniform` window is `0`.
            let inst_u =
                MeshInstanceUniform::from_transform(draw.model, is_skinned, 0, joint_count, false);
            let mirrored = inst_u.normal_mat_col0[3] < 0.0;
            let instance_offset = self.mesh_instance_packer.push(&inst_u)?;
            self.prepared_mesh_draws.push(PreparedMeshDraw {
                mesh: draw.mesh,
                lod_level: draw.lod_level,
                instance_offset,
                palette_offset,
                double_sided: draw.double_sided || mirrored,
            });
        }

        let mut sprite_keys: Vec<SpriteTextureBindKey> = Vec::new();
        let mut sprite_key_to_idx: BTreeMap<SpriteTextureBindKey, usize> = BTreeMap::new();

        for draw in sprite_draws {
            if !draw.card.cast_shadows {
                continue;
            }
            let gpu_inst = SpriteCardGpuInstance::from_sprite_card(&draw.card, draw.model_override);
            let instance_offset = self.sprite_instance_packer.push(&gpu_inst)?;
            let key = SpriteTextureBindKey {
                albedo: draw.card.albedo_texture,
                normal: draw.card.normal_texture,
                emissive: draw.card.emissive_texture,
                nearest_filter: draw.card.pixel_perfect,
            };
            let bg_idx = if let Some(&idx) = sprite_key_to_idx.get(&key) {
                idx
            } else {
                let idx = sprite_keys.len();
                sprite_keys.push(key);
                sprite_key_to_idx.insert(key, idx);
                idx
            };
            self.prepared_sprite_draws.push(PreparedSpriteDraw {
                bind_group_index: bg_idx,
                instance_offset,
            });
        }

        // Upload all staged buffers once contiguously before creating/updating bind groups.
        let cascade_reallocated = self.cascade_pass_buffer.write_contiguous(
            device,
            queue,
            self.cascade_pass_packer.as_bytes(),
        );
        if cascade_reallocated || self.cascade_pass_bind_group.is_none() {
            self.cascade_pass_bind_group =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tethys-csm-cascade-pass-bg"),
                    layout: &self.shadow_pass_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: self.cascade_pass_buffer.buffer(),
                            offset: 0,
                            size: NonZeroU64::new(
                                core::mem::size_of::<ShadowCascadePassUniform>() as u64
                            ),
                        }),
                    }],
                }));
        }

        let mesh_reallocated = if !self.mesh_instance_packer.is_empty() {
            self.mesh_instance_buffer.write_contiguous(
                device,
                queue,
                self.mesh_instance_packer.as_bytes(),
            )
        } else {
            false
        };
        let palette_reallocated = self.skinning_palette_buffer.write_contiguous(
            device,
            queue,
            self.skinning_palette_packer.as_bytes(),
        );
        if mesh_reallocated || palette_reallocated || self.mesh_instance_bind_group.is_none() {
            self.mesh_instance_bind_group =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tethys-csm-mesh-instance-bg"),
                    layout: &self.mesh_instance_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: self.mesh_instance_buffer.buffer(),
                                offset: 0,
                                size: NonZeroU64::new(
                                    core::mem::size_of::<MeshInstanceUniform>() as u64
                                ),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: self.skinning_palette_buffer.buffer(),
                                offset: 0,
                                size: NonZeroU64::new(
                                    core::mem::size_of::<SkinningPaletteUniform>() as u64,
                                ),
                            }),
                        },
                    ],
                }));
        }

        if !self.sprite_instance_packer.is_empty() {
            let _ = self.sprite_instance_buffer.write_contiguous(
                device,
                queue,
                self.sprite_instance_packer.as_bytes(),
            );
            for key in &sprite_keys {
                let sampler = if key.nearest_filter {
                    registry.nearest_clamp_sampler()
                } else {
                    registry.sampler_for_texture(key.albedo, TextureFilter::Linear)
                };
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tethys-csm-sprite-instance-bg"),
                    layout: &self.sprite_instance_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: self.sprite_instance_buffer.buffer(),
                                offset: 0,
                                size: NonZeroU64::new(
                                    core::mem::size_of::<SpriteCardGpuInstance>() as u64,
                                ),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                registry.albedo_view_or_white(key.albedo),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(
                                registry.normal_view_or_flat(key.normal),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(
                                registry.emissive_view_or_black(key.emissive),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                });
                self.prepared_sprite_bind_groups.push(bg);
            }
        }

        self.prepared_enabled = true;
        self.prepared_cascade_count = active_cascades;
        Ok(())
    }

    /// Renders all prepared shadow cascades `0..cascade_count` into single-layer `D2` views of
    /// `shadow_texture` (`Depth32Float` `2DArray`), clearing depth to `1.0` and accumulating
    /// deterministic draw/triangle counts in `counters`.
    pub fn record_cascades(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        shadow_texture: &wgpu::Texture,
        registry: &GpuResourceRegistry,
        counters: &mut FrameCounters,
    ) {
        if !self.prepared_enabled || self.prepared_cascade_count == 0 {
            return;
        }
        let Some(cascade_bg) = self.cascade_pass_bind_group.as_ref() else {
            return;
        };

        for cascade_idx in 0..self.prepared_cascade_count {
            let layer_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("tethys-csm-cascade-layer-view"),
                format: Some(wgpu::TextureFormat::Depth32Float),
                dimension: Some(wgpu::TextureViewDimension::D2),
                aspect: wgpu::TextureAspect::DepthOnly,
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: cascade_idx,
                array_layer_count: Some(1),
                ..Default::default()
            });

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tethys-csm-cascade-render-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &layer_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            let cascade_offset = self.prepared_cascade_offsets[cascade_idx as usize];
            pass.set_bind_group(0, cascade_bg, &[cascade_offset]);

            // 1. Static and GPU-skinned 3D mesh casters.
            if let Some(mesh_bg) = self.mesh_instance_bind_group.as_ref()
                && !self.prepared_mesh_draws.is_empty()
            {
                let mut active_double_sided: Option<bool> = None;
                for draw in &self.prepared_mesh_draws {
                    let Some(gpu_mesh) = registry.mesh(draw.mesh) else {
                        continue;
                    };
                    let lod = gpu_mesh.select_lod(draw.lod_level);
                    if active_double_sided != Some(draw.double_sided) {
                        let pipeline = if draw.double_sided {
                            &self.mesh_pipeline_double_sided
                        } else {
                            &self.mesh_pipeline_back_culled
                        };
                        pass.set_pipeline(pipeline);
                        active_double_sided = Some(draw.double_sided);
                    }
                    pass.set_bind_group(1, mesh_bg, &[draw.instance_offset, draw.palette_offset]);
                    pass.set_vertex_buffer(0, lod.vertex_buffer.slice(..));
                    pass.set_index_buffer(lod.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..lod.index_count, 0, 0..1);
                    counters.record_indexed_draw(lod.index_count, 1);
                }
            }

            // 2. Two-sided alpha-tested 2D/HD-2D Sprite-Card casters.
            if !self.prepared_sprite_draws.is_empty() {
                pass.set_pipeline(&self.sprite_pipeline);
                pass.set_bind_group(1, &self.empty_bind_group, &[]);
                for draw in &self.prepared_sprite_draws {
                    let sprite_bg = &self.prepared_sprite_bind_groups[draw.bind_group_index];
                    pass.set_bind_group(2, sprite_bg, &[draw.instance_offset]);
                    pass.draw(0..6, 0..1);
                    counters.record_draw(6, 1);
                }
            }
        }
    }

    /// Render-Graph pass callback adapter rendering prepared cascades into the resolved transient
    /// `Depth32Float` `2DArray` resource `shadow_res` and merging recorded draw/triangle counts
    /// into `ctx.counters`.
    pub fn execute_in_graph(
        &self,
        ctx: &mut PassExecutionContext<'_, '_>,
        shadow_res: ResourceId,
        registry: &GpuResourceRegistry,
    ) -> RenderResult<()> {
        let shadow_texture = ctx.texture(shadow_res)?;
        let mut pass_counters = FrameCounters::default();
        self.record_cascades(ctx.encoder(), shadow_texture, registry, &mut pass_counters);
        ctx.counters.merge(&pass_counters);
        Ok(())
    }

    /// Returns the persistent dynamic uniform + storage buffer holding per-cascade
    /// [`ShadowCascadePassUniform`] slices (`stride = cascade_pass_stride_bytes()`, capacity
    /// `>= cascade_pass_stride_bytes() * MAX_SHADOW_CASCADES`) so GPU SDSM can overwrite all
    /// cascades directly in the same command encoder.
    #[inline]
    pub fn cascade_pass_buffer(&self) -> &wgpu::Buffer {
        self.cascade_pass_buffer.buffer()
    }

    /// Returns the dynamic uniform byte stride per shadow cascade (`>= 256`, exact `256` under
    /// WebGPU Core limits; slice offsets `0, stride, 2 * stride, 3 * stride`).
    #[inline]
    pub const fn cascade_pass_stride_bytes(&self) -> u32 {
        self.cascade_pass_stride_bytes
    }

    /// Returns the total persistent dynamic uniform buffer VRAM bytes allocated by this pass.
    #[inline]
    pub const fn estimated_vram_bytes(&self) -> u64 {
        self.cascade_pass_buffer
            .capacity()
            .saturating_add(self.mesh_instance_buffer.capacity())
            .saturating_add(self.skinning_palette_buffer.capacity())
            .saturating_add(self.sprite_instance_buffer.capacity())
    }
}

#[cfg(test)]
mod tests {
    use core::f32::consts::FRAC_PI_3;
    use core::future::Future;
    use core::pin::Pin;
    use core::task::{Context, Poll, Waker};
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use tethys_assets::{
        CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex, TextureColorSpace,
    };
    use tethys_sim::{GlobalTransform3D, WorldProfile};

    use super::*;
    use crate::graph::{ExternalBindings, PassCallback, RenderGraphBuilder, RenderGraphExecutor};
    use crate::presentation::{AlphaMode, BillboardMode};
    #[cfg(not(target_arch = "wasm32"))]
    use crate::rhi::{RenderDevice, padded_bytes_per_row, strip_row_padding};
    use crate::scene::camera::{CameraProjectionMode, RenderCamera};

    #[cfg(not(target_arch = "wasm32"))]
    #[derive(Default)]
    struct TestMapState {
        result: Option<Result<(), wgpu::BufferAsyncError>>,
        waker: Option<Waker>,
    }

    #[cfg(not(target_arch = "wasm32"))]
    struct TestMapFuture {
        state: Arc<Mutex<TestMapState>>,
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl Future for TestMapFuture {
        type Output = Result<(), wgpu::BufferAsyncError>;

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let mut guard = match self.state.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(res) = guard.result.take() {
                Poll::Ready(res)
            } else {
                guard.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read_depth32_layer(
        device: &RenderDevice,
        texture: &wgpu::Texture,
        size: u32,
        layer: u32,
    ) -> Vec<f32> {
        let padded_bpr = padded_bytes_per_row(size, 4);
        let staging_bytes = u64::from(padded_bpr) * u64::from(size);
        let staging = device.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow-test-depth-readback"),
            size: staging_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("shadow-test-depth-readback-enc"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        device.queue().submit(core::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let state = Arc::new(Mutex::new(TestMapState::default()));
        let cb = Arc::clone(&state);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            if let Ok(mut guard) = cb.lock() {
                guard.result = Some(res);
                if let Some(waker) = guard.waker.take() {
                    waker.wake();
                }
            }
        });
        device
            .device()
            .poll(wgpu::PollType::Wait)
            .expect("poll wait");
        pollster::block_on(TestMapFuture { state }).expect("map_async");
        let raw = {
            let mapped = slice.get_mapped_range();
            strip_row_padding(&mapped, size, size, 4, padded_bpr).expect("strip padding")
        };
        staging.unmap();
        bytemuck::cast_slice(&raw).to_vec()
    }

    #[test]
    fn none_or_disabled_directional_light_produces_safe_disabled_cascades() {
        let cam = RenderCamera::default()
            .compute_camera_matrices([1280, 720], WorldProfile::Full3D)
            .expect("camera");

        let from_none = compute_shadow_cascades(&cam, None, RenderProfile::IndieStandard, 1024);
        assert!(!from_none.enabled);
        assert_eq!(from_none.cascade_count, 0);
        for m in &from_none.cascade_view_proj {
            assert_eq!(*m, Mat4::IDENTITY);
            assert!(m.is_finite());
        }
        assert_eq!(from_none.uniforms, ShadowUniforms::disabled());

        let disabled_light = DirectionalLight {
            cast_shadows: false,
            ..DirectionalLight::default()
        };
        let from_disabled = compute_shadow_cascades(
            &cam,
            Some(&disabled_light),
            RenderProfile::IndieStandard,
            1024,
        );
        assert!(!from_disabled.enabled);
        assert_eq!(from_disabled.cascade_count, 0);
        assert_eq!(from_disabled.uniforms, ShadowUniforms::disabled());
    }

    #[test]
    fn profile_defaults_produce_two_cascades_for_web_lite_and_four_for_indie_standard() {
        let cam = RenderCamera::default()
            .compute_camera_matrices([1280, 720], WorldProfile::Full3D)
            .expect("camera");
        let light = DirectionalLight {
            direction: [0.3, -0.9, 0.2],
            cascade_count: None,
            ..DirectionalLight::default()
        };

        let web_lite = compute_shadow_cascades(&cam, Some(&light), RenderProfile::WebLite, 512);
        assert!(web_lite.enabled);
        assert_eq!(web_lite.cascade_count, 2);
        assert_eq!(web_lite.uniforms.shadow_params[3], 2.0);
        assert!(web_lite.cascade_splits[0] < web_lite.cascade_splits[1]);
        assert_eq!(web_lite.cascade_splits[2], f32::MAX);
        assert_eq!(web_lite.cascade_splits[3], f32::MAX);

        let indie = compute_shadow_cascades(&cam, Some(&light), RenderProfile::IndieStandard, 1024);
        assert!(indie.enabled);
        assert_eq!(indie.cascade_count, 4);
        assert_eq!(indie.uniforms.shadow_params[3], 4.0);
        for i in 0..3 {
            assert!(
                indie.cascade_splits[i] < indie.cascade_splits[i + 1],
                "splits must be strictly increasing"
            );
        }
        for i in 0..4 {
            assert!(indie.cascade_view_proj[i].is_finite());
            assert!(indie.cascade_ortho_extents[i] > 0.0);
        }

        // Collinear sun directions (+Y, -Y, zero fallback) and orthographic camera produce finite matrices,
        // and tall casters extruded upstream along `-light_dir` stay strictly inside clip depth [0, 1].
        for dir in [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]] {
            let vertical_light = DirectionalLight {
                direction: dir,
                caster_near_margin: 40.0,
                ..DirectionalLight::default()
            };
            let vertical =
                compute_shadow_cascades(&cam, Some(&vertical_light), RenderProfile::WebLite, 512);
            assert!(vertical.enabled);
            assert_eq!(vertical.cascade_count, 2);
            assert!(vertical.cascade_view_proj[0].is_finite());
            assert!(vertical.cascade_view_proj[1].is_finite());
        }

        // Verify backward caster_near_margin captures a tall caster upstream of the frustum!
        let overhead_light = DirectionalLight {
            direction: [0.0, -1.0, 0.0],
            caster_near_margin: 40.0,
            ..DirectionalLight::default()
        };
        let overhead =
            compute_shadow_cascades(&cam, Some(&overhead_light), RenderProfile::WebLite, 512);
        let tall_caster_ws = cam.snapped_position + cam.forward * 5.0 + Vec3::new(0.0, 20.0, 0.0);
        let clip = overhead.cascade_view_proj[0] * tall_caster_ws.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        assert!(
            ndc.z >= 0.0 && ndc.z <= 1.0,
            "upstream tall caster within caster_near_margin must remain inside [0, 1] clip depth, got z={}",
            ndc.z
        );

        let ortho_cam =
            RenderCamera::orthographic_2d([0.0, 0.0], 10.0, 8.0, 16.0, -5.0, 25.0, false)
                .compute_camera_matrices([640, 360], WorldProfile::Full3D)
                .expect("ortho camera");
        let ortho_csm =
            compute_shadow_cascades(&ortho_cam, Some(&light), RenderProfile::WebLite, 512);
        assert!(ortho_csm.enabled);
        assert_eq!(ortho_csm.cascade_count, 2);
        assert!((ortho_csm.cascade_splits[0] - 10.0).abs() < 1e-4);
        assert!((ortho_csm.cascade_splits[1] - 25.0).abs() < 1e-4);
        assert!(ortho_csm.cascade_view_proj[0].is_finite());
        assert!(ortho_csm.cascade_view_proj[1].is_finite());
    }

    #[test]
    fn camera_rotation_keeps_cascade_ortho_extents_constant_and_texel_snaps_centers() {
        let light = DirectionalLight {
            direction: [0.4, -0.85, -0.35],
            cast_shadows: true,
            cascade_count: Some(4),
            shadow_map_size: 1024,
            caster_near_margin: 30.0,
            ..DirectionalLight::default()
        };

        let build_cam = |yaw: f32, pitch: f32| -> CameraMatrices {
            let dir = Vec3::new(
                yaw.sin() * pitch.cos(),
                pitch.sin(),
                -yaw.cos() * pitch.cos(),
            );
            let pos = Vec3::new(3.5, 2.0, 5.0);
            let cam = RenderCamera {
                position: pos.to_array(),
                target: (pos + dir * 10.0).to_array(),
                up: [0.0, 1.0, 0.0],
                near: 0.2,
                far: 120.0,
                projection: CameraProjectionMode::Perspective {
                    fov_y_rad: FRAC_PI_3,
                },
            };
            cam.compute_camera_matrices([1280, 720], WorldProfile::Full3D)
                .expect("camera")
        };

        let base = compute_shadow_cascades(
            &build_cam(0.0, -0.15),
            Some(&light),
            RenderProfile::IndieStandard,
            1024,
        );

        for (yaw, pitch) in [
            (0.25_f32, -0.15_f32),
            (1.1, -0.35),
            (-0.8, 0.2),
            (2.4, -0.05),
        ] {
            let rotated = compute_shadow_cascades(
                &build_cam(yaw, pitch),
                Some(&light),
                RenderProfile::IndieStandard,
                1024,
            );
            for c in 0..4 {
                assert!(
                    (rotated.cascade_ortho_extents[c] - base.cascade_ortho_extents[c]).abs() < 1e-5,
                    "cascade {c} ortho diameter drifted under camera rotation ({yaw}, {pitch}): {} vs {}",
                    rotated.cascade_ortho_extents[c],
                    base.cascade_ortho_extents[c]
                );
                // Verify light-space snapped centers are exact integer multiples of `texel_size`.
                let texel = rotated.cascade_texel_sizes[c];
                let qx = rotated.cascade_snapped_centers_ls[c][0] / texel;
                let qy = rotated.cascade_snapped_centers_ls[c][1] / texel;
                assert!(
                    (qx - qx.round()).abs() < 1e-3,
                    "cascade {c} center_ls.x not texel-snapped: qx={qx}"
                );
                assert!(
                    (qy - qy.round()).abs() < 1e-3,
                    "cascade {c} center_ls.y not texel-snapped: qy={qy}"
                );
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_csm_casts_skinned_mesh_and_backlit_alpha_tested_sprite_card_shadows() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        let raw_device = dev.device();
        raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

        let layouts = SharedPipelineLayouts::new(raw_device).expect("create layouts");
        let mut registry = GpuResourceRegistry::new(raw_device, dev.queue());
        let mut shadow_pass = CascadedShadowPass::new(raw_device, &layouts);

        // Camera looking along -Z from (0, 0, 5) toward origin, spanning z_view in [0.5, 20.0].
        let cam = RenderCamera {
            position: [0.0, 0.0, 5.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.5,
            far: 20.0,
            projection: CameraProjectionMode::Perspective {
                fov_y_rad: FRAC_PI_3,
            },
        };
        let cam_mats = cam
            .compute_camera_matrices([640, 360], WorldProfile::Full3D)
            .expect("camera");

        // Directional light shining along +Z (`[0, 0, 1]`), strictly BACK-LIGHTING a Sprite-Card
        // whose front face faces +Z? Wait: our Sprite-Card CCW quad in XY faces +Z (front normal +Z),
        // so light traveling along `+Z` hits the BACK face (`-Z` side) of the Sprite-Card!
        let dir_light = DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            color: [1.0, 1.0, 1.0],
            intensity: 2.0,
            cast_shadows: true,
            cascade_count: Some(2),
            shadow_map_size: 64,
            caster_near_margin: 15.0,
            normal_bias: 0.01,
            constant_bias: 0.0005,
        };
        let cascades =
            compute_shadow_cascades(&cam_mats, Some(&dir_light), RenderProfile::WebLite, 64);
        assert!(cascades.enabled);
        assert_eq!(cascades.cascade_count, 2);

        // 1. Skinned 3D quad whose bind-pose vertices sit way off at X = -50.0, but joint #1
        //    translates them by +50.0 along X right into cascade 0's center `(0, 0, 2.0)`!
        //    If skinning were skipped or collapsed to zero, cascade 0 would receive ZERO depth writes!
        let skinned_verts = vec![
            CookedVertex {
                pos: [-51.0, -1.0, 2.0],
                normal: [0.0, 0.0, -1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv0: [0.0, 0.0],
                joints: Some([1, 0, 0, 0]),
                weights: Some([1.0, 0.0, 0.0, 0.0]),
            },
            CookedVertex {
                pos: [-49.0, -1.0, 2.0],
                normal: [0.0, 0.0, -1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv0: [1.0, 0.0],
                joints: Some([1, 0, 0, 0]),
                weights: Some([1.0, 0.0, 0.0, 0.0]),
            },
            CookedVertex {
                pos: [-49.0, 1.0, 2.0],
                normal: [0.0, 0.0, -1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv0: [1.0, 1.0],
                joints: Some([1, 0, 0, 0]),
                weights: Some([1.0, 0.0, 0.0, 0.0]),
            },
            CookedVertex {
                pos: [-51.0, 1.0, 2.0],
                normal: [0.0, 0.0, -1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv0: [0.0, 1.0],
                joints: Some([1, 0, 0, 0]),
                weights: Some([1.0, 0.0, 0.0, 0.0]),
            },
        ];
        // Note: face winds CCW when viewed from `-Z` (the light source along `+Z`).
        let cooked_skinned = CookedMesh {
            lods: vec![CookedMeshLod {
                level: 0,
                vertices: skinned_verts,
                indices: vec![0, 2, 1, 0, 3, 2],
                submeshes: vec![CookedSubmesh {
                    material: "default".to_owned(),
                    first_index: 0,
                    index_count: 6,
                }],
            }],
            materials: vec!["default".to_owned()],
            bounds_min: [-51.0, -1.0, 2.0],
            bounds_max: [-49.0, 1.0, 2.0],
        };
        let mesh_handle = registry
            .upload_mesh(raw_device, dev.queue(), "skinned-caster", &cooked_skinned)
            .expect("upload skinned mesh");

        let joint_palettes = vec![
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(50.0, 0.0, 0.0)),
        ];

        // Create an external Depth32Float 2DArray shadow texture with COPY_SRC for depth readback.
        let shadow_tex = raw_device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-csm-shadow-map"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let shadow_array_view = create_shadow_array_view(&shadow_tex, 2);

        // Execute via RenderGraphExecutor to also prove graph wiring & FrameCounters recording!
        let mut graph_builder = RenderGraphBuilder::new();
        let shadow_res = graph_builder
            .import_external_texture(shadow_map_texture_desc(64, 2).with_usage(
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            ))
            .expect("import shadow map");
        let csm_pass_id = graph_builder
            .add_pass("csm_shadow_pass", |pb| {
                pb.write(shadow_res);
            })
            .expect("add csm pass");
        graph_builder
            .pin_output(shadow_res)
            .expect("pin shadow map output");
        let compiled = graph_builder.compile().expect("compile graph");

        let mut externals = ExternalBindings::new();
        externals.bind_texture(shadow_res, &shadow_tex, &shadow_array_view);
        let mut executor = RenderGraphExecutor::new();

        // Phase A: Render ONLY the skinned mesh -> verify non-1.0 depth written in cascade 0!
        let mesh_draws = vec![MeshShadowDraw {
            mesh: mesh_handle,
            lod_level: 0,
            model: Mat4::IDENTITY,
            is_skinned: true,
            joint_palette_offset: 0,
            joint_count: 2,
            double_sided: false,
        }];
        shadow_pass
            .prepare(
                raw_device,
                dev.queue(),
                &cam_mats,
                &cascades,
                &mesh_draws,
                &joint_palettes,
                &[],
                &registry,
            )
            .expect("prepare skinned mesh shadow");

        let counters_a = {
            let mut callbacks: BTreeMap<_, PassCallback<'_>> = BTreeMap::new();
            callbacks.insert(
                csm_pass_id,
                Box::new(|ctx| shadow_pass.execute_in_graph(ctx, shadow_res, &registry)),
            );
            executor
                .execute(&dev, &compiled, &externals, &mut callbacks)
                .expect("execute skinned shadow pass")
        };
        assert_eq!(counters_a.draw_calls, 2); // 1 mesh * 2 cascades
        assert_eq!(counters_a.triangles, 4); // 2 tris * 2 cascades

        let depth_skinned = read_depth32_layer(&dev, &shadow_tex, 64, 0);
        let skinned_hits = depth_skinned.iter().filter(|&&d| d < 0.999).count();
        assert!(
            skinned_hits > 0,
            "skinned mesh translated into cascade 0 must write non-1.0 shadow depths"
        );

        // Phase B: Render ONLY a backlit two-sided alpha-tested Sprite-Card!
        // Texture is 2x2: left column opaque (alpha=255), right column transparent (alpha=0).
        let cutout_rgba: [u8; 16] = [
            255, 255, 255, 255, 255, 255, 255, 0, // top row: left opaque, right transparent
            255, 255, 255, 255, 255, 255, 255,
            0, // bottom row: left opaque, right transparent
        ];
        let cutout_tex = registry
            .upload_rgba8_texture(
                raw_device,
                dev.queue(),
                "sprite-cutout-alpha",
                2,
                2,
                &cutout_rgba,
                TextureColorSpace::Srgb,
                TextureFilter::Nearest,
            )
            .expect("upload cutout texture");

        // Sprite-Card faces +Z (front face normal +Z), while directional light travels along +Z
        // (hitting the quad's BACK face!), proving `cull_mode: None` two-sided rendering works!
        let mut sprite_card = SpriteCardInstance {
            world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                0.0, 0.0, 2.0,
            ))),
            size: [3.0, 3.0],
            pivot: [0.5, 0.5],
            albedo_texture: cutout_tex,
            alpha_mode: AlphaMode::Mask { cutoff: 0.5 },
            billboard: BillboardMode::None,
            pixel_perfect: true,
            cast_shadows: true,
            ..SpriteCardInstance::default()
        };
        let sprite_draws_half = vec![SpriteShadowDraw {
            card: sprite_card.clone(),
            model_override: None,
        }];

        shadow_pass
            .prepare(
                raw_device,
                dev.queue(),
                &cam_mats,
                &cascades,
                &[],
                &[],
                &sprite_draws_half,
                &registry,
            )
            .expect("prepare backlit half-cutout sprite shadow");
        let counters_b = {
            let mut callbacks_b: BTreeMap<_, PassCallback<'_>> = BTreeMap::new();
            callbacks_b.insert(
                csm_pass_id,
                Box::new(|ctx| shadow_pass.execute_in_graph(ctx, shadow_res, &registry)),
            );
            executor
                .execute(&dev, &compiled, &externals, &mut callbacks_b)
                .expect("execute sprite shadow pass")
        };
        assert_eq!(counters_b.draw_calls, 2); // 1 sprite * 2 cascades
        assert_eq!(counters_b.triangles, 4); // 2 tris * 2 cascades

        let depth_half_sprite = read_depth32_layer(&dev, &shadow_tex, 64, 0);
        let half_sprite_hits = depth_half_sprite.iter().filter(|&&d| d < 0.999).count();
        assert!(
            half_sprite_hits > 0,
            "backlit two-sided alpha-tested Sprite-Card must write non-1.0 shadow depths"
        );

        // Compare against a fully opaque (Handle::INVALID -> 1x1 white) Sprite-Card of the exact
        // same size to prove the transparent half was actually discarded by `discard;`!
        sprite_card.albedo_texture = Handle::INVALID;
        let sprite_draws_full = vec![SpriteShadowDraw {
            card: sprite_card,
            model_override: None,
        }];
        shadow_pass
            .prepare(
                raw_device,
                dev.queue(),
                &cam_mats,
                &cascades,
                &[],
                &[],
                &sprite_draws_full,
                &registry,
            )
            .expect("prepare full opaque sprite shadow");
        let mut callbacks_c: BTreeMap<_, PassCallback<'_>> = BTreeMap::new();
        callbacks_c.insert(
            csm_pass_id,
            Box::new(|ctx| shadow_pass.execute_in_graph(ctx, shadow_res, &registry)),
        );
        executor
            .execute(&dev, &compiled, &externals, &mut callbacks_c)
            .expect("execute full sprite shadow pass");

        let depth_full_sprite = read_depth32_layer(&dev, &shadow_tex, 64, 0);
        let full_sprite_hits = depth_full_sprite.iter().filter(|&&d| d < 0.999).count();
        assert!(
            full_sprite_hits > half_sprite_hits,
            "alpha-masked half-transparent Sprite-Card ({half_sprite_hits} texels) must cast strictly fewer shadow texels than full opaque quad ({full_sprite_hits} texels)"
        );

        let validation_err = pollster::block_on(raw_device.pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in shadow caster test: {validation_err:?}"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_cylindrical_y_sprite_shadow_caster_uses_camera_parallel_basis() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        let raw_device = dev.device();
        raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

        let layouts = SharedPipelineLayouts::new(raw_device).expect("create layouts");
        let registry = GpuResourceRegistry::new(raw_device, dev.queue());
        let mut shadow_pass = CascadedShadowPass::new(raw_device, &layouts);

        // Orthographic camera looking along -Z from (0, 0, 5) with camera_right = (+1, 0, 0).
        // Both x = 0.0 (centered) and x = 5.0 (large lateral offset) lie well inside cascade 0.
        let cam = RenderCamera {
            position: [0.0, 0.0, 5.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.5,
            far: 20.0,
            projection: CameraProjectionMode::Orthographic {
                ortho_height: 16.0,
                pixels_per_unit: 16.0,
                pixel_snap: false,
            },
        };
        let cam_mats = cam
            .compute_camera_matrices([640, 360], WorldProfile::Full3D)
            .expect("camera");

        // Directional light shining along +Z (parallel to view axis): a camera-parallel
        // CylindricalY quad stays perpendicular to the light regardless of X offset, whereas a
        // per-sprite (camera_pos.xz - origin.xz) basis would rotate by atan2(5, 3) ≈ 59° and
        // shrink its projected shadow-map width by nearly 50%.
        let shadow_size = 256u32;
        let dir_light = DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            color: [1.0, 1.0, 1.0],
            intensity: 2.0,
            cast_shadows: true,
            cascade_count: Some(2),
            shadow_map_size: shadow_size,
            caster_near_margin: 15.0,
            normal_bias: 0.01,
            constant_bias: 0.0005,
        };
        let cascades = compute_shadow_cascades(
            &cam_mats,
            Some(&dir_light),
            RenderProfile::WebLite,
            shadow_size,
        );
        assert!(cascades.enabled);

        let shadow_tex = raw_device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test-csm-cylindrical-parity-shadow-map"),
            size: wgpu::Extent3d {
                width: shadow_size,
                height: shadow_size,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let measure_footprint = |shadow_pass: &mut CascadedShadowPass,
                                 x_offset: f32|
         -> (u32, u32) {
            let sprite_card = SpriteCardInstance {
                world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                    x_offset, 0.0, 2.0,
                ))),
                size: [3.0, 3.0],
                pivot: [0.5, 0.5],
                albedo_texture: Handle::INVALID,
                alpha_mode: AlphaMode::Opaque,
                billboard: BillboardMode::CylindricalY,
                pixel_perfect: false,
                cast_shadows: true,
                ..SpriteCardInstance::default()
            };
            let draws = vec![SpriteShadowDraw {
                card: sprite_card,
                model_override: None,
            }];
            shadow_pass
                .prepare(
                    raw_device,
                    dev.queue(),
                    &cam_mats,
                    &cascades,
                    &[],
                    &[],
                    &draws,
                    &registry,
                )
                .expect("prepare cylindrical sprite shadow");

            let mut encoder = raw_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test-cylindrical-shadow-enc"),
            });
            let mut counters = FrameCounters::default();
            shadow_pass.record_cascades(&mut encoder, &shadow_tex, &registry, &mut counters);
            dev.queue().submit(core::iter::once(encoder.finish()));

            let depth = read_depth32_layer(&dev, &shadow_tex, shadow_size, 0);
            let mut min_x = u32::MAX;
            let mut max_x = 0u32;
            let mut min_y = u32::MAX;
            let mut max_y = 0u32;
            for y in 0..shadow_size {
                for x in 0..shadow_size {
                    if depth[(y * shadow_size + x) as usize] < 0.999 {
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            assert!(
                min_x <= max_x && min_y <= max_y,
                "CylindricalY Sprite-Card at x={x_offset} must write non-1.0 shadow depths"
            );
            (max_x - min_x + 1, max_y - min_y + 1)
        };

        let (center_w, center_h) = measure_footprint(&mut shadow_pass, 0.0);
        let (offset_w, offset_h) = measure_footprint(&mut shadow_pass, 5.0);

        assert!(
            center_w >= 10 && offset_w >= 10,
            "expected substantial shadow footprint width, got center={center_w}, offset={offset_w}"
        );
        assert!(
            center_w.abs_diff(offset_w) <= 1,
            "CylindricalY shadow caster must stay camera-parallel across lateral offset x=5.0 vs x=0.0: center_w={center_w}, offset_w={offset_w}"
        );
        assert!(
            center_h.abs_diff(offset_h) <= 1,
            "CylindricalY shadow caster height must match across lateral offset x=5.0 vs x=0.0: center_h={center_h}, offset_h={offset_h}"
        );

        let validation_err = pollster::block_on(raw_device.pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in CylindricalY parity test: {validation_err:?}"
        );
    }

    #[test]
    fn analytical_auto_bias_helper_preserves_legacy_defaults_and_encodes_sentinel() {
        assert_eq!(SDSM_CASCADE_PASS_STRIDE_BYTES, 256);
        assert!(
            core::mem::size_of::<ShadowCascadePassUniform>()
                <= SDSM_CASCADE_PASS_STRIDE_BYTES as usize
        );

        let cam = RenderCamera::default()
            .compute_camera_matrices([1280, 720], WorldProfile::Full3D)
            .expect("camera");
        let light = DirectionalLight {
            normal_bias: 0.025,
            constant_bias: 0.0007,
            ..DirectionalLight::default()
        };

        let legacy = compute_shadow_cascades(&cam, Some(&light), RenderProfile::IndieStandard, 512);
        assert_eq!(legacy.uniforms.shadow_params[0], 0.025);
        assert_eq!(legacy.uniforms.shadow_params[1], 0.0007);

        let analytical = legacy.clone().with_bias_mode(ShadowBiasMode::Analytical);
        assert_eq!(
            analytical.uniforms.shadow_params[0],
            AUTO_SHADOW_BIAS_SENTINEL
        );
        assert_eq!(analytical.uniforms.shadow_params[1], 0.0007);
        assert_eq!(
            analytical.uniforms.shadow_params[2],
            legacy.uniforms.shadow_params[2]
        );
        assert_eq!(
            analytical.uniforms.shadow_params[3],
            legacy.uniforms.shadow_params[3]
        );
        assert_eq!(
            analytical.uniforms.cascade_splits,
            legacy.uniforms.cascade_splits
        );
        assert_eq!(
            analytical.uniforms.cascade_view_proj,
            legacy.uniforms.cascade_view_proj
        );

        let manual = legacy.clone().with_bias_mode(ShadowBiasMode::ManualLegacy);
        assert_eq!(manual.uniforms, legacy.uniforms);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_cascade_pass_buffer_enforces_256b_stride_storage_usage_and_four_slice_offsets() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        let raw_device = dev.device();
        raw_device.push_error_scope(wgpu::ErrorFilter::Validation);

        let layouts = SharedPipelineLayouts::new(raw_device).expect("create layouts");
        let registry = GpuResourceRegistry::new(raw_device, dev.queue());
        let mut shadow_pass = CascadedShadowPass::new(raw_device, &layouts);

        let stride = shadow_pass.cascade_pass_stride_bytes();
        assert!(stride >= SDSM_CASCADE_PASS_STRIDE_BYTES);
        assert_eq!(stride % 256, 0);
        if layouts.min_uniform_offset_alignment == 256 {
            assert_eq!(stride, 256);
        }

        let buf = shadow_pass.cascade_pass_buffer();
        assert!(
            buf.size() >= u64::from(stride) * u64::from(MAX_SHADOW_CASCADES),
            "cascade_pass_buffer size ({}) must hold all 4 cascades at stride {stride}",
            buf.size()
        );
        let usage = buf.usage();
        assert!(usage.contains(wgpu::BufferUsages::UNIFORM));
        assert!(usage.contains(wgpu::BufferUsages::STORAGE));
        assert!(usage.contains(wgpu::BufferUsages::COPY_DST));

        let cam = RenderCamera::default()
            .compute_camera_matrices([640, 360], WorldProfile::Full3D)
            .expect("camera");
        let light = DirectionalLight {
            cascade_count: Some(4),
            shadow_map_size: 256,
            ..DirectionalLight::default()
        };
        let cascades =
            compute_shadow_cascades(&cam, Some(&light), RenderProfile::IndieStandard, 256);
        shadow_pass
            .prepare(
                raw_device,
                dev.queue(),
                &cam,
                &cascades,
                &[],
                &[],
                &[],
                &registry,
            )
            .expect("prepare 4 cascades");

        assert_eq!(shadow_pass.prepared_cascade_count, 4);
        assert_eq!(
            shadow_pass.prepared_cascade_offsets,
            [0, stride, stride * 2, stride * 3]
        );
        if stride == 256 {
            assert_eq!(shadow_pass.prepared_cascade_offsets, [0, 256, 512, 768]);
        }

        let validation_err = pollster::block_on(raw_device.pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error in 256B cascade stride test: {validation_err:?}"
        );
    }
}
