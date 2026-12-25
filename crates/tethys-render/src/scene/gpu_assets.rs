//! Frozen [`GpuVertex`] layout, disjoint sub-range persistent [`GrowableGpuBuffer`]s, dynamic
//! uniform/slice packers, and [`GpuResourceRegistry`] with built-in 4-layer `D2Array` shadow
//! fallback textures and deterministic VRAM accounting.

use core::ops::Range;
use std::borrow::Cow;
use std::collections::BTreeMap;

use tethys_assets::{
    AtlasSpriteEntry, CookedAtlas, CookedFlipbook, CookedMesh, CookedMeshSdf, CookedSkeleton,
    CookedVertex, KTX2_SUPERCOMPRESSION_NONE, Ktx2HeaderSummary, TextureColorSpace, TextureFilter,
};
use tethys_core::Handle;
use tethys_core::math::canonicalize_zero_f32;

use crate::error::{RenderError, RenderResult};
use crate::pipeline::forward::{FORWARD_DEPTH_FORMAT, FORWARD_HDR_COLOR_FORMAT};
use crate::pipeline::uniforms::SharedPipelineLayouts;
use crate::presentation::frame::SdfTag;
use crate::presentation::{
    AlphaMode, AtlasTag, FlipbookTag, MaterialTag, MeshTag, RenderMaterial, ShaderTag, SkeletonTag,
    TextureTag,
};
use crate::resource::{estimate_texture_bytes, max_mip_levels};
use crate::shader::{
    CompiledShaderArtifact, ShaderDiagnosticSeverity, ShaderPipelineProfile, ShaderReflection,
    validate_reflection_against_pipeline,
};

/// Minimum byte capacity allocated for a [`GrowableGpuBuffer`] (`256` bytes).
pub const MIN_GROWABLE_BUFFER_CAPACITY: u64 = 256;

/// Minimum dynamic uniform buffer offset alignment mandated by WebGPU (`256` bytes).
pub const MIN_WEBGPU_UNIFORM_OFFSET_ALIGNMENT: u32 = 256;

/// Number of layers in [`GpuResourceRegistry::dummy_shadow_array_view`] (`MAX_SHADOW_CASCADES`).
const DUMMY_SHADOW_ARRAY_LAYERS: u32 = crate::pipeline::uniforms::MAX_SHADOW_CASCADES;

/// Vulkan `VK_FORMAT_R8G8B8A8_UNORM` format code (`37`).
const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;

/// Vulkan `VK_FORMAT_R8G8B8A8_SRGB` format code (`43`).
const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;

/// Bundled SIL OFL-1.1 Noto Mono Regular TrueType font bytes (`assets/fonts/default_ui.ttf`).
///
/// Used as the deterministic cross-platform UI fallback font for `glyphon` across Desktop,
/// CI Lavapipe, and `wasm32-unknown-unknown` without host OS font discovery.
pub const DEFAULT_UI_FONT_BYTES: &[u8] = include_bytes!("../../assets/fonts/default_ui.ttf");

/// Frozen 72-byte interleaved 3D mesh vertex layout shared across static and GPU-skinned pipelines.
///
/// Unskinned [`CookedVertex`] entries populate `joints = [0, 0, 0, 0]` and
/// `weights = [0.0, 0.0, 0.0, 0.0]`; static draws ALWAYS bind `is_skinned == 0` so zero-weight
/// static vertices never collapse to the origin.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVertex {
    /// Metric Y-up local vertex position `[x, y, z]` (`@location(0) Float32x3`, offset `0`).
    pub pos: [f32; 3],
    /// Unit geometric surface normal `[nx, ny, nz]` (`@location(1) Float32x3`, offset `12`).
    pub normal: [f32; 3],
    /// MikkTSpace tangent `[tx, ty, tz, handedness_w]` (`@location(2) Float32x4`, offset `24`).
    pub tangent: [f32; 4],
    /// Primary UV coordinates `[u, v]` (`@location(3) Float32x2`, offset `40`).
    pub uv0: [f32; 2],
    /// 4-joint palette indices (`@location(4) Uint16x4` -> WGSL `vec4<u32>`, offset `48`).
    pub joints: [u16; 4],
    /// Normalized 4-joint blend weights (`@location(5) Float32x4`, offset `56`).
    pub weights: [f32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<GpuVertex>() == 72);
    assert!(core::mem::align_of::<GpuVertex>() == 4);
};

impl GpuVertex {
    /// Fixed `wgpu::VertexAttribute` table matching `@location(0)..=@location(5)`.
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 6] = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 12,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 24,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 40,
            shader_location: 3,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Uint16x4,
            offset: 48,
            shader_location: 4,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 56,
            shader_location: 5,
        },
    ];

    /// Returns the frozen 72-byte `wgpu::VertexBufferLayout<'static>` for [`GpuVertex`].
    #[inline]
    pub const fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }

    /// Converts a [`CookedVertex`] into a canonicalized [`GpuVertex`], filling unskinned vertices
    /// with zeroed `joints` and `weights`.
    #[inline]
    pub fn from_cooked(vertex: &CookedVertex) -> Self {
        let weights = vertex.weights.unwrap_or([0.0, 0.0, 0.0, 0.0]);
        Self {
            pos: [
                canonicalize_zero_f32(vertex.pos[0]),
                canonicalize_zero_f32(vertex.pos[1]),
                canonicalize_zero_f32(vertex.pos[2]),
            ],
            normal: [
                canonicalize_zero_f32(vertex.normal[0]),
                canonicalize_zero_f32(vertex.normal[1]),
                canonicalize_zero_f32(vertex.normal[2]),
            ],
            tangent: [
                canonicalize_zero_f32(vertex.tangent[0]),
                canonicalize_zero_f32(vertex.tangent[1]),
                canonicalize_zero_f32(vertex.tangent[2]),
                canonicalize_zero_f32(vertex.tangent[3]),
            ],
            uv0: [
                canonicalize_zero_f32(vertex.uv0[0]),
                canonicalize_zero_f32(vertex.uv0[1]),
            ],
            joints: vertex.joints.unwrap_or([0, 0, 0, 0]),
            weights: [
                canonicalize_zero_f32(weights[0]),
                canonicalize_zero_f32(weights[1]),
                canonicalize_zero_f32(weights[2]),
                canonicalize_zero_f32(weights[3]),
            ],
        }
    }
}

/// Persistent, amortized-growth `wgpu::Buffer` enforcing the **disjoint sub-range staging rule**.
///
/// Callers pack all frame slices (opaque + alpha-mask + transparent instances, multi-skeleton
/// joint palettes, punctual lights, or multi-run UI `QuadRun` vertices/indices) into a single
/// contiguous byte buffer via [`AlignedUniformPacker`] or [`DynamicSlicePacker`] and invoke
/// [`Self::write_contiguous`] **once per frame** before opening passes — never calling repeated
/// offset-`0` `queue.write_buffer` overwrites on the same buffer within a frame.
#[derive(Debug)]
pub struct GrowableGpuBuffer {
    buffer: wgpu::Buffer,
    capacity: u64,
    usage: wgpu::BufferUsages,
    label: String,
}

impl GrowableGpuBuffer {
    /// Rounds `required_bytes` up to a power-of-two byte capacity (`>= 256` bytes, 256-byte aligned).
    #[inline]
    pub const fn rounded_capacity(required_bytes: u64) -> u64 {
        let base = if required_bytes < MIN_GROWABLE_BUFFER_CAPACITY {
            MIN_GROWABLE_BUFFER_CAPACITY
        } else {
            required_bytes
        };
        match base.checked_next_power_of_two() {
            Some(pow2) => pow2,
            None => base.div_ceil(MIN_GROWABLE_BUFFER_CAPACITY) * MIN_GROWABLE_BUFFER_CAPACITY,
        }
    }

    /// Allocates a new persistent [`GrowableGpuBuffer`] with `usage | BufferUsages::COPY_DST`.
    pub fn new(
        device: &wgpu::Device,
        label: impl Into<String>,
        initial_capacity: u64,
        usage: wgpu::BufferUsages,
    ) -> Self {
        let label = label.into();
        let capacity = Self::rounded_capacity(initial_capacity);
        let effective_usage = usage | wgpu::BufferUsages::COPY_DST;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&label),
            size: capacity,
            usage: effective_usage,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            capacity,
            usage: effective_usage,
            label,
        }
    }

    /// Ensures `self.capacity >= required_bytes`, destroying the old GPU buffer and reallocating
    /// only when `required_bytes > self.capacity`. Returns `true` if a reallocation occurred.
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, required_bytes: u64) -> bool {
        if required_bytes <= self.capacity {
            return false;
        }
        let new_capacity = Self::rounded_capacity(required_bytes);
        self.buffer.destroy();
        self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&self.label),
            size: new_capacity,
            usage: self.usage,
            mapped_at_creation: false,
        });
        self.capacity = new_capacity;
        true
    }

    /// Uploads `bytes` in a single pre-pass `queue.write_buffer` at byte offset `0`, growing the
    /// underlying buffer if needed.
    ///
    /// Automatically pads any non-4-byte trailing remainder up to `wgpu::COPY_BUFFER_ALIGNMENT` (`4` B).
    /// Returns `true` if the underlying GPU buffer was reallocated to accommodate `bytes`.
    pub fn write_contiguous(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let aligned_len = (bytes.len() as u64).div_ceil(wgpu::COPY_BUFFER_ALIGNMENT)
            * wgpu::COPY_BUFFER_ALIGNMENT;
        let reallocated = self.ensure_capacity(device, aligned_len);

        let aligned_prefix = bytes.len() & !3;
        if aligned_prefix == bytes.len() {
            queue.write_buffer(&self.buffer, 0, bytes);
        } else {
            if aligned_prefix > 0 {
                queue.write_buffer(&self.buffer, 0, &bytes[..aligned_prefix]);
            }
            let mut tail = [0_u8; 4];
            let rem = &bytes[aligned_prefix..];
            tail[..rem.len()].copy_from_slice(rem);
            queue.write_buffer(&self.buffer, aligned_prefix as u64, &tail);
        }
        reallocated
    }

    /// Returns a reference to the underlying `wgpu::Buffer`.
    #[inline]
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Returns the current allocated capacity in bytes (`>= 256`).
    #[inline]
    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Returns the active `wgpu::BufferUsages` flags (always includes `COPY_DST`).
    #[inline]
    pub const fn usage(&self) -> wgpu::BufferUsages {
        self.usage
    }

    /// Returns the debug label of this buffer.
    #[inline]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Explicitly destroys the underlying `wgpu::Buffer`.
    pub fn destroy(&self) {
        self.buffer.destroy();
    }
}

/// Computes the effective WebGPU-compliant dynamic uniform offset alignment
/// `max(256, min_uniform_buffer_offset_alignment)` rounded up to a multiple of `256`.
#[inline]
pub const fn effective_uniform_offset_alignment(min_device_alignment: u32) -> u32 {
    let raw = if min_device_alignment < MIN_WEBGPU_UNIFORM_OFFSET_ALIGNMENT {
        MIN_WEBGPU_UNIFORM_OFFSET_ALIGNMENT
    } else {
        min_device_alignment
    };
    raw.div_ceil(MIN_WEBGPU_UNIFORM_OFFSET_ALIGNMENT) * MIN_WEBGPU_UNIFORM_OFFSET_ALIGNMENT
}

/// CPU staging packer that aligns each pushed uniform slice to
/// `max(256, min_uniform_buffer_offset_alignment)` and returns its dynamic byte offset (`u32`)
/// for a single pre-pass [`GrowableGpuBuffer::write_contiguous`] upload.
#[derive(Clone, Debug)]
pub struct AlignedUniformPacker {
    alignment: u32,
    bytes: Vec<u8>,
}

impl AlignedUniformPacker {
    /// Creates an [`AlignedUniformPacker`] enforcing `max(256, min_device_alignment)` byte stride alignment.
    pub fn new(min_device_alignment: u32) -> Self {
        Self {
            alignment: effective_uniform_offset_alignment(min_device_alignment),
            bytes: Vec::new(),
        }
    }

    /// Clears staged bytes while retaining heap allocation capacity for the next frame.
    #[inline]
    pub fn clear(&mut self) {
        self.bytes.clear();
    }

    /// Returns the enforced dynamic byte offset alignment (`>= 256`).
    #[inline]
    pub const fn alignment(&self) -> u32 {
        self.alignment
    }

    /// Appends `value` at the next `alignment`-aligned byte boundary and returns its dynamic `u32` byte offset.
    pub fn push<T: bytemuck::Pod>(&mut self, value: &T) -> RenderResult<u32> {
        self.push_raw_bytes(bytemuck::bytes_of(value))
    }

    /// Appends `values` contiguously at the next `alignment`-aligned byte boundary and returns the slice's dynamic `u32` byte offset.
    pub fn push_slice<T: bytemuck::Pod>(&mut self, values: &[T]) -> RenderResult<u32> {
        self.push_raw_bytes(bytemuck::cast_slice(values))
    }

    fn push_raw_bytes(&mut self, payload: &[u8]) -> RenderResult<u32> {
        let align = self.alignment as usize;
        let aligned_offset = self.bytes.len().div_ceil(align) * align;
        let dyn_offset = u32::try_from(aligned_offset).map_err(|_| {
            RenderError::pipeline(format!(
                "dynamic uniform offset ({aligned_offset}) overflowed u32::MAX"
            ))
        })?;

        let padded_end = aligned_offset
            .checked_add(payload.len().max(4))
            .and_then(|end| end.checked_next_multiple_of(align))
            .ok_or_else(|| RenderError::pipeline("uniform packer byte buffer size overflow"))?;

        if self.bytes.len() < aligned_offset {
            self.bytes.resize(aligned_offset, 0);
        }
        self.bytes.extend_from_slice(payload);
        if self.bytes.len() < padded_end {
            self.bytes.resize(padded_end, 0);
        }
        Ok(dyn_offset)
    }

    /// Returns the packed contiguous byte slice ready for [`GrowableGpuBuffer::write_contiguous`].
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the current packed byte length.
    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.bytes.len()
    }

    /// Returns `true` if zero uniform entries have been pushed since creation or [`Self::clear`].
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Contiguous `bytemuck::Pod` element packer for multi-run vertex, index, storage, or instance
/// buffers (e.g. packing opaque + alpha-mask + transparent instances or multiple UI `QuadRun`s
/// into disjoint `Range<u32>` slices uploaded once pre-pass).
#[derive(Clone, Debug)]
pub struct DynamicSlicePacker<T: bytemuck::Pod> {
    items: Vec<T>,
}

impl<T: bytemuck::Pod> Default for DynamicSlicePacker<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: bytemuck::Pod> DynamicSlicePacker<T> {
    /// Creates an empty [`DynamicSlicePacker`].
    #[inline]
    pub const fn new() -> Self {
        Self { items: Vec::new() }
    }

    /// Clears packed items while preserving allocated `Vec` capacity across frames.
    #[inline]
    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// Appends a single element and returns its `u32` element index.
    pub fn push(&mut self, item: T) -> RenderResult<u32> {
        let index = u32::try_from(self.items.len()).map_err(|_| {
            RenderError::pipeline("DynamicSlicePacker element count overflowed u32::MAX")
        })?;
        self.items.push(item);
        Ok(index)
    }

    /// Appends `slice` contiguously and returns its disjoint element range `start..end` for
    /// `RenderPass::draw` / `RenderPass::draw_indexed`.
    pub fn push_slice(&mut self, slice: &[T]) -> RenderResult<Range<u32>> {
        let start = u32::try_from(self.items.len()).map_err(|_| {
            RenderError::pipeline("DynamicSlicePacker start offset overflowed u32::MAX")
        })?;
        let end_usize = self
            .items
            .len()
            .checked_add(slice.len())
            .ok_or_else(|| RenderError::pipeline("DynamicSlicePacker length overflow"))?;
        let end = u32::try_from(end_usize).map_err(|_| {
            RenderError::pipeline("DynamicSlicePacker end offset overflowed u32::MAX")
        })?;
        self.items.extend_from_slice(slice);
        Ok(start..end)
    }

    /// Returns the packed typed elements slice.
    #[inline]
    pub fn elements(&self) -> &[T] {
        &self.items
    }

    /// Returns the packed raw byte slice ready for [`GrowableGpuBuffer::write_contiguous`].
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.items)
    }

    /// Returns the number of packed elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` when zero elements are staged.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Submesh index draw range inside an uploaded [`GpuMeshLod`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuSubmesh {
    /// Material slot name matching [`GpuMesh::materials`].
    pub material: String,
    /// First index offset inside [`GpuMeshLod::index_buffer`] (multiple of 3).
    pub first_index: u32,
    /// Number of indices in this submesh (multiple of 3).
    pub index_count: u32,
}

/// Uploaded GPU vertex and `u32` index buffers for a single [`CookedMesh`] LOD level.
#[derive(Debug)]
pub struct GpuMeshLod {
    /// LOD index (`0..=3`).
    pub level: u8,
    /// Persistent `wgpu::Buffer` containing interleaved 72-byte [`GpuVertex`] records.
    pub vertex_buffer: wgpu::Buffer,
    /// Persistent `wgpu::Buffer` containing `u32` triangle indices.
    pub index_buffer: wgpu::Buffer,
    /// Total vertex count in [`Self::vertex_buffer`].
    pub vertex_count: u32,
    /// Total `u32` index count in [`Self::index_buffer`].
    pub index_count: u32,
    /// Submesh draw ranges partitioning [`Self::index_buffer`].
    pub submeshes: Vec<GpuSubmesh>,
    /// `true` when the cooked LOD carries skeletal joint/weight attributes (`is_skinned == 1`).
    pub is_skinned: bool,
    /// Exact allocated VRAM footprint of `vertex_buffer` + `index_buffer` in bytes.
    pub vram_bytes: u64,
}

/// Uploaded multi-LOD 3D GPU mesh stored in [`GpuResourceRegistry`].
#[derive(Debug)]
pub struct GpuMesh {
    /// Uploaded LOD buffers in ascending `level` order (`!lods.is_empty()`).
    pub lods: Vec<GpuMeshLod>,
    /// Material slot identifiers declared on the cooked mesh.
    pub materials: Vec<String>,
    /// Canonicalized local-space AABB minimum `[x, y, z]`.
    pub bounds_min: [f32; 3],
    /// Canonicalized local-space AABB maximum `[x, y, z]`.
    pub bounds_max: [f32; 3],
    /// Sum of `vram_bytes` across all uploaded LODs.
    pub vram_bytes: u64,
}

impl GpuMesh {
    /// Returns the highest-detail uploaded LOD (`lods[0]`).
    #[inline]
    pub fn lod0(&self) -> &GpuMeshLod {
        &self.lods[0]
    }

    /// Selects the uploaded LOD whose `level <= requested_level` is closest to `requested_level`,
    /// falling back to `lod0()`.
    pub fn select_lod(&self, requested_level: u8) -> &GpuMeshLod {
        self.lods
            .iter()
            .rev()
            .find(|lod| lod.level <= requested_level)
            .unwrap_or(&self.lods[0])
    }

    fn destroy(&self) {
        for lod in &self.lods {
            lod.vertex_buffer.destroy();
            lod.index_buffer.destroy();
        }
    }
}

/// Uploaded 2D GPU texture and default `D2` view stored in [`GpuResourceRegistry`].
#[derive(Debug)]
pub struct GpuTexture {
    /// Underlying `wgpu::Texture`.
    pub texture: wgpu::Texture,
    /// Default 2D `wgpu::TextureView`.
    pub view: wgpu::TextureView,
    /// Resolved `wgpu::TextureFormat` (`Rgba8UnormSrgb` or `Rgba8Unorm`).
    pub format: wgpu::TextureFormat,
    /// Base mip width in texels.
    pub width: u32,
    /// Base mip height in texels.
    pub height: u32,
    /// Uploaded mipmap level count (`>= 1`).
    pub mip_level_count: u32,
    /// Color-space transfer classification (`Srgb` vs `Linear`).
    pub color_space: TextureColorSpace,
    /// Preferred sampling filter (`Linear` vs `Nearest`).
    pub filter: TextureFilter,
    /// Estimated physical VRAM byte footprint across all mip levels.
    pub vram_bytes: u64,
}

impl GpuTexture {
    fn destroy(&self) {
        self.texture.destroy();
    }
}

/// Uploaded 3D mesh SDF metadata and global O(1)-binding slab range stored in
/// [`GpuResourceRegistry`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GpuMeshSdfEntry {
    /// Voxel grid resolution `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// Canonicalized padded local-space AABB minimum `[x, y, z]` in meters.
    pub bounds_min: [f32; 3],
    /// Canonicalized padded local-space AABB maximum `[x, y, z]` in meters.
    pub bounds_max: [f32; 3],
    /// Positive quantization range in meters (`snorm16` `[-1, 1]` -> `[-max_distance_m, +max_distance_m]`).
    pub max_distance_m: f32,
    /// `true` when baked from a closed orientable 2-manifold mesh (signed interior/exterior).
    pub is_closed_manifold: bool,
    /// Starting `u32` word offset inside [`GpuResourceRegistry::sdf_slab_buffer`].
    pub slab_offset_u32: u32,
    /// Number of packed `u32` words (`ceil(nx * ny * nz / 2)`) inside [`GpuResourceRegistry::sdf_slab_buffer`].
    pub slab_len_u32: u32,
    /// Exact byte footprint (`slab_len_u32 * 4`) attributed to [`GpuResourceRegistry::uploaded_vram_bytes`].
    pub vram_bytes: u64,
}

/// Registered `.tflipbook` paired with its bound [`CookedAtlas`] handle for UV resolution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredFlipbook {
    /// Decoded cooked flipbook animation tags and frame timings.
    pub flipbook: CookedFlipbook,
    /// Associated [`CookedAtlas`] handle inside [`GpuResourceRegistry`].
    pub atlas_handle: Handle<AtlasTag>,
}

/// Runtime GPU-validated custom shader record stored in [`GpuResourceRegistry`].
///
/// Retains strictly validated WGSL source and deterministic reflection metadata (zero SPIR-V bytes
/// are retained in GPU runtime state).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredCustomShader {
    /// Canonical project-relative shader path (e.g. `"shaders/water.slang"`).
    pub path: String,
    /// Deterministic BLAKE3 content hash of the compiled shader source.
    pub content_hash: String,
    /// Target pipeline profile (`ForwardMesh`, `Compute`, or `PostProcess`).
    pub profile: ShaderPipelineProfile,
    /// Validated WGSL source fed to `wgpu::ShaderSource::Wgsl` across all targets.
    pub wgsl: String,
    /// Deterministic reflected entry points, bindings, and vertex inputs.
    pub reflection: ShaderReflection,
    /// Monotonic hot-reload generation counter (`>= 1`).
    pub generation: u32,
}

/// Resolved atlas sprite metadata and UV rectangle `[u_min, v_min, u_max, v_max]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedFlipbookFrame {
    /// Normalized UV rectangle `[u_min, v_min, u_max, v_max]` (with optional half-texel inset applied).
    pub uv_rect: [f32; 4],
    /// Sprite pixel dimensions `[width, height]` in the source atlas.
    pub pixel_size: [u32; 2],
    /// Normalized pivot `[pivot_x / w, pivot_y / h]`.
    pub normalized_pivot: [f32; 2],
    /// Index of the resolved sprite inside [`CookedAtlas::sprites`].
    pub sprite_index: u32,
}

#[derive(Copy, Clone, Debug, Default)]
struct GenerationalHandleAllocator {
    next_index: u32,
}

impl GenerationalHandleAllocator {
    fn allocate<T>(&mut self) -> RenderResult<Handle<T>> {
        let idx = self.next_index;
        if idx > Handle::<T>::MAX_INDEX {
            return Err(RenderError::asset_upload(format!(
                "handle allocator exhausted MAX_INDEX ({})",
                Handle::<T>::MAX_INDEX
            )));
        }
        self.next_index = idx + 1;
        Handle::new(idx, 1).map_err(|err| RenderError::asset_upload(err.to_string()))
    }

    fn advance_past(&mut self, index: Option<u32>) {
        if let Some(index) = index {
            self.next_index = self.next_index.max(index.saturating_add(1));
        }
    }
}

/// Deterministic `BTreeMap`-backed GPU resource registry managing uploaded meshes, textures,
/// materials, skeletons, sprite atlases, flipbooks, persistent samplers, and built-in fallback
/// dummy textures (including the 4-layer `Depth32Float` `D2Array` shadow fallback).
#[derive(Debug)]
pub struct GpuResourceRegistry {
    meshes: BTreeMap<Handle<MeshTag>, GpuMesh>,
    mesh_sdfs: BTreeMap<Handle<SdfTag>, GpuMeshSdfEntry>,
    textures: BTreeMap<Handle<TextureTag>, GpuTexture>,
    materials: BTreeMap<Handle<MaterialTag>, RenderMaterial>,
    skeletons: BTreeMap<Handle<SkeletonTag>, CookedSkeleton>,
    atlases: BTreeMap<Handle<AtlasTag>, CookedAtlas>,
    flipbooks: BTreeMap<Handle<FlipbookTag>, RegisteredFlipbook>,
    custom_shaders: BTreeMap<Handle<ShaderTag>, RegisteredCustomShader>,
    shader_paths: BTreeMap<String, Handle<ShaderTag>>,

    mesh_alloc: GenerationalHandleAllocator,
    sdf_alloc: GenerationalHandleAllocator,
    texture_alloc: GenerationalHandleAllocator,
    material_alloc: GenerationalHandleAllocator,
    skeleton_alloc: GenerationalHandleAllocator,
    atlas_alloc: GenerationalHandleAllocator,
    flipbook_alloc: GenerationalHandleAllocator,
    shader_alloc: GenerationalHandleAllocator,

    device: wgpu::Device,
    queue: wgpu::Queue,
    sdf_slab: GrowableGpuBuffer,
    sdf_slab_cpu: Vec<u32>,
    sdf_free_ranges: Vec<(u32, u32)>,
    sdf_slab_revision: u64,

    white_srgb: GpuTexture,
    white_unorm: GpuTexture,
    flat_normal: GpuTexture,
    black_srgb: GpuTexture,
    dummy_shadow_array_texture: wgpu::Texture,
    dummy_shadow_array_view: wgpu::TextureView,

    linear_clamp_sampler: wgpu::Sampler,
    nearest_clamp_sampler: wgpu::Sampler,
    linear_repeat_sampler: wgpu::Sampler,
    nearest_repeat_sampler: wgpu::Sampler,
    shadow_comparison_sampler: wgpu::Sampler,

    builtin_vram_bytes: u64,
    uploaded_vram_bytes: u64,
}

fn create_1x1_rgba8_dummy(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    rgba: [u8; 4],
    format: wgpu::TextureFormat,
    color_space: TextureColorSpace,
) -> GpuTexture {
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        size,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        format: Some(format),
        dimension: Some(wgpu::TextureViewDimension::D2),
        ..Default::default()
    });
    let vram_bytes = estimate_texture_bytes(1, 1, 1, 1, 1, format);
    GpuTexture {
        texture,
        view,
        format,
        width: 1,
        height: 1,
        mip_level_count: 1,
        color_space,
        filter: TextureFilter::Nearest,
        vram_bytes,
    }
}

fn create_dummy_shadow_d2_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView, u64) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tethys-dummy-shadow-d2array"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: DUMMY_SHADOW_ARRAY_LAYERS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });

    // Clear all 4 array layers to depth `1.0` so any shader depth-comparison lookup against the
    // fallback shadow map evaluates completely unoccluded (`lit = 1.0`).
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("tethys-init-dummy-shadow-d2array"),
    });
    for layer in 0..DUMMY_SHADOW_ARRAY_LAYERS {
        let layer_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("tethys-dummy-shadow-layer-clear-view"),
            format: Some(wgpu::TextureFormat::Depth32Float),
            dimension: Some(wgpu::TextureViewDimension::D2),
            aspect: wgpu::TextureAspect::DepthOnly,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tethys-clear-dummy-shadow-layer"),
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
    }
    queue.submit(core::iter::once(encoder.finish()));

    let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("tethys-dummy-shadow-d2array-view"),
        format: Some(wgpu::TextureFormat::Depth32Float),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        aspect: wgpu::TextureAspect::DepthOnly,
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(DUMMY_SHADOW_ARRAY_LAYERS),
        ..Default::default()
    });
    let vram_bytes = estimate_texture_bytes(
        1,
        1,
        DUMMY_SHADOW_ARRAY_LAYERS,
        1,
        1,
        wgpu::TextureFormat::Depth32Float,
    );
    (texture, array_view, vram_bytes)
}

impl GpuResourceRegistry {
    /// Initializes a [`GpuResourceRegistry`], creating all persistent fallback 1x1 dummy textures
    /// (including the 4-layer `Depth32Float` `D2Array` shadow view cleared to `1.0`) and samplers.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let white_srgb = create_1x1_rgba8_dummy(
            device,
            queue,
            "tethys-dummy-white-srgb",
            [255, 255, 255, 255],
            wgpu::TextureFormat::Rgba8UnormSrgb,
            TextureColorSpace::Srgb,
        );
        let white_unorm = create_1x1_rgba8_dummy(
            device,
            queue,
            "tethys-dummy-white-unorm",
            [255, 255, 255, 255],
            wgpu::TextureFormat::Rgba8Unorm,
            TextureColorSpace::Linear,
        );
        let flat_normal = create_1x1_rgba8_dummy(
            device,
            queue,
            "tethys-dummy-flat-normal",
            [128, 128, 255, 255],
            wgpu::TextureFormat::Rgba8Unorm,
            TextureColorSpace::Linear,
        );
        let black_srgb = create_1x1_rgba8_dummy(
            device,
            queue,
            "tethys-dummy-black-srgb",
            [0, 0, 0, 255],
            wgpu::TextureFormat::Rgba8UnormSrgb,
            TextureColorSpace::Srgb,
        );
        let (dummy_shadow_array_texture, dummy_shadow_array_view, shadow_vram) =
            create_dummy_shadow_d2_array(device, queue);

        let linear_clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tethys-sampler-linear-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tethys-sampler-nearest-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let linear_repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tethys-sampler-linear-repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tethys-sampler-nearest-repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let shadow_comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tethys-sampler-shadow-comparison"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let sdf_slab = GrowableGpuBuffer::new(
            device,
            "tethys-global-sdf-slab",
            4,
            wgpu::BufferUsages::STORAGE,
        );
        queue.write_buffer(sdf_slab.buffer(), 0, bytemuck::bytes_of(&0_u32));

        let builtin_vram_bytes = white_srgb
            .vram_bytes
            .saturating_add(white_unorm.vram_bytes)
            .saturating_add(flat_normal.vram_bytes)
            .saturating_add(black_srgb.vram_bytes)
            .saturating_add(shadow_vram)
            .saturating_add(sdf_slab.capacity());

        Self {
            meshes: BTreeMap::new(),
            mesh_sdfs: BTreeMap::new(),
            textures: BTreeMap::new(),
            materials: BTreeMap::new(),
            skeletons: BTreeMap::new(),
            atlases: BTreeMap::new(),
            flipbooks: BTreeMap::new(),
            custom_shaders: BTreeMap::new(),
            shader_paths: BTreeMap::new(),
            mesh_alloc: GenerationalHandleAllocator::default(),
            sdf_alloc: GenerationalHandleAllocator::default(),
            texture_alloc: GenerationalHandleAllocator::default(),
            material_alloc: GenerationalHandleAllocator::default(),
            skeleton_alloc: GenerationalHandleAllocator::default(),
            atlas_alloc: GenerationalHandleAllocator::default(),
            flipbook_alloc: GenerationalHandleAllocator::default(),
            shader_alloc: GenerationalHandleAllocator::default(),
            device: device.clone(),
            queue: queue.clone(),
            sdf_slab,
            sdf_slab_cpu: Vec::new(),
            sdf_free_ranges: Vec::new(),
            sdf_slab_revision: 1,
            white_srgb,
            white_unorm,
            flat_normal,
            black_srgb,
            dummy_shadow_array_texture,
            dummy_shadow_array_view,
            linear_clamp_sampler,
            nearest_clamp_sampler,
            linear_repeat_sampler,
            nearest_repeat_sampler,
            shadow_comparison_sampler,
            builtin_vram_bytes,
            uploaded_vram_bytes: 0,
        }
    }

    /// Returns total estimated persistent VRAM bytes (`builtin_vram_bytes + uploaded_vram_bytes`).
    #[inline]
    pub const fn estimated_vram_bytes(&self) -> u64 {
        self.builtin_vram_bytes
            .saturating_add(self.uploaded_vram_bytes)
    }

    /// Returns estimated VRAM bytes strictly attributable to user-uploaded meshes and textures.
    #[inline]
    pub const fn uploaded_vram_bytes(&self) -> u64 {
        self.uploaded_vram_bytes
    }

    /// Returns estimated VRAM bytes occupied by persistent built-in 1x1 fallback textures.
    #[inline]
    pub const fn builtin_vram_bytes(&self) -> u64 {
        self.builtin_vram_bytes
    }

    /// Returns the persistent 1x1 `Rgba8UnormSrgb` `[255, 255, 255, 255]` fallback texture view.
    #[inline]
    pub fn white_srgb_view(&self) -> &wgpu::TextureView {
        &self.white_srgb.view
    }

    /// Returns the persistent 1x1 `Rgba8Unorm` `[255, 255, 255, 255]` fallback texture view.
    #[inline]
    pub fn white_unorm_view(&self) -> &wgpu::TextureView {
        &self.white_unorm.view
    }

    /// Returns the persistent 1x1 `Rgba8Unorm` `[128, 128, 255, 255]` flat tangent-normal view.
    #[inline]
    pub fn flat_normal_view(&self) -> &wgpu::TextureView {
        &self.flat_normal.view
    }

    /// Returns the persistent 1x1 `Rgba8UnormSrgb` `[0, 0, 0, 255]` black emissive fallback view.
    #[inline]
    pub fn black_srgb_view(&self) -> &wgpu::TextureView {
        &self.black_srgb.view
    }

    /// Returns the persistent 1x1 4-layer `Depth32Float` `D2Array` shadow fallback texture.
    #[inline]
    pub fn dummy_shadow_array_texture(&self) -> &wgpu::Texture {
        &self.dummy_shadow_array_texture
    }

    /// Returns the persistent 1x1 4-layer `Depth32Float` `D2Array` shadow fallback texture view
    /// (`dimension = D2Array`, `array_layer_count = 4`, cleared to `1.0`).
    #[inline]
    pub fn dummy_shadow_array_view(&self) -> &wgpu::TextureView {
        &self.dummy_shadow_array_view
    }

    /// Returns the persistent trilinear `ClampToEdge` filtering sampler.
    #[inline]
    pub fn linear_clamp_sampler(&self) -> &wgpu::Sampler {
        &self.linear_clamp_sampler
    }

    /// Returns the persistent nearest-neighbor `ClampToEdge` filtering sampler.
    #[inline]
    pub fn nearest_clamp_sampler(&self) -> &wgpu::Sampler {
        &self.nearest_clamp_sampler
    }

    /// Returns the persistent trilinear `Repeat` filtering sampler.
    #[inline]
    pub fn linear_repeat_sampler(&self) -> &wgpu::Sampler {
        &self.linear_repeat_sampler
    }

    /// Returns the persistent nearest-neighbor `Repeat` filtering sampler.
    #[inline]
    pub fn nearest_repeat_sampler(&self) -> &wgpu::Sampler {
        &self.nearest_repeat_sampler
    }

    /// Returns the persistent PCF `LessEqual` comparison sampler for `Depth32Float` `D2Array` shadows.
    #[inline]
    pub fn shadow_comparison_sampler(&self) -> &wgpu::Sampler {
        &self.shadow_comparison_sampler
    }

    /// Resolves `handle` to its uploaded `wgpu::TextureView`, falling back to [`Self::white_srgb_view`].
    #[inline]
    pub fn albedo_view_or_white(&self, handle: Handle<TextureTag>) -> &wgpu::TextureView {
        self.textures
            .get(&handle)
            .map_or(&self.white_srgb.view, |t| &t.view)
    }

    /// Resolves `handle` to its uploaded `wgpu::TextureView`, falling back to [`Self::flat_normal_view`].
    #[inline]
    pub fn normal_view_or_flat(&self, handle: Handle<TextureTag>) -> &wgpu::TextureView {
        self.textures
            .get(&handle)
            .map_or(&self.flat_normal.view, |t| &t.view)
    }

    /// Resolves `handle` to its uploaded `wgpu::TextureView`, falling back to [`Self::white_srgb_view`].
    ///
    /// Used by [`RenderMaterial`] (glTF semantics: `emissive = emissive_color * sample(emissive_tex)`),
    /// where default `emissive_color = [0, 0, 0]` stays dark while a non-zero `emissive_color`
    /// without an emissive map emits cleanly.
    #[inline]
    pub fn emissive_view_or_white(&self, handle: Handle<TextureTag>) -> &wgpu::TextureView {
        self.textures
            .get(&handle)
            .map_or(&self.white_srgb.view, |t| &t.view)
    }

    /// Resolves `handle` to its uploaded `wgpu::TextureView`, falling back to [`Self::black_srgb_view`].
    ///
    /// Used by [`crate::presentation::SpriteCardInstance`], whose `emissive_factor` defaults to `[1, 1, 1]`.
    #[inline]
    pub fn emissive_view_or_black(&self, handle: Handle<TextureTag>) -> &wgpu::TextureView {
        self.textures
            .get(&handle)
            .map_or(&self.black_srgb.view, |t| &t.view)
    }

    /// Returns the clamp sampler matching `filter` (`Linear` -> `linear_clamp`, `Nearest` -> `nearest_clamp`).
    #[inline]
    pub fn sampler_for_filter(&self, filter: TextureFilter) -> &wgpu::Sampler {
        match filter {
            TextureFilter::Linear => &self.linear_clamp_sampler,
            TextureFilter::Nearest => &self.nearest_clamp_sampler,
        }
    }

    /// Returns the clamp sampler matching the uploaded texture's `TextureFilter`, or `fallback` if unloaded.
    #[inline]
    pub fn sampler_for_texture(
        &self,
        handle: Handle<TextureTag>,
        fallback: TextureFilter,
    ) -> &wgpu::Sampler {
        let filter = self.textures.get(&handle).map_or(fallback, |t| t.filter);
        self.sampler_for_filter(filter)
    }

    /// Uploads a validated [`CookedMesh`] (`.tmesh`) into persistent GPU vertex/index buffers and
    /// returns a newly allocated [`Handle<MeshTag>`].
    pub fn upload_mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        cooked: &CookedMesh,
    ) -> RenderResult<Handle<MeshTag>> {
        let handle = self.mesh_alloc.allocate()?;
        self.upload_mesh_with_handle(handle, device, queue, label, cooked)?;
        Ok(handle)
    }

    /// Uploads a validated [`CookedMesh`] (`.tmesh`) under an explicit valid `handle`, replacing and
    /// destroying any prior mesh bound to `handle`.
    pub fn upload_mesh_with_handle(
        &mut self,
        handle: Handle<MeshTag>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        cooked: &CookedMesh,
    ) -> RenderResult<()> {
        if !handle.is_valid() {
            return Err(RenderError::asset_upload(
                "cannot upload mesh under Handle::INVALID",
            ));
        }
        cooked
            .validate()
            .map_err(|err| RenderError::asset_upload(err.to_string()))?;

        let mut gpu_lods = Vec::with_capacity(cooked.lods.len());
        let mut total_vram: u64 = 0;

        for lod in &cooked.lods {
            if lod.vertices.is_empty() || lod.indices.is_empty() {
                return Err(RenderError::asset_upload(format!(
                    "mesh '{label}' LOD {} must have non-empty vertices and indices",
                    lod.level
                )));
            }
            let is_skinned = lod.vertices[0].joints.is_some();
            if lod
                .vertices
                .iter()
                .any(|v| v.joints.is_some() != is_skinned || v.weights.is_some() != is_skinned)
            {
                return Err(RenderError::asset_upload(format!(
                    "mesh '{label}' LOD {} mixes skinned and unskinned vertices",
                    lod.level
                )));
            }
            if is_skinned {
                for (vertex_idx, vertex) in lod.vertices.iter().enumerate() {
                    let joints = vertex.joints.unwrap_or([0; 4]);
                    let weights = vertex.weights.unwrap_or([0.0; 4]);
                    for k in 0..4 {
                        if joints[k] as usize >= crate::scene::skinning::MAX_SKIN_JOINTS
                            && weights[k] != 0.0
                        {
                            return Err(RenderError::asset_upload(format!(
                                "mesh '{label}' LOD {} vertex {vertex_idx} has out-of-bounds joint index {} at slot {k} with non-zero weight {} (MAX_SKIN_JOINTS = {})",
                                lod.level,
                                joints[k],
                                weights[k],
                                crate::scene::skinning::MAX_SKIN_JOINTS
                            )));
                        }
                    }
                }
            }
            let vertex_count = u32::try_from(lod.vertices.len()).map_err(|_| {
                RenderError::asset_upload(format!("mesh '{label}' vertex count overflowed u32"))
            })?;
            let index_count = u32::try_from(lod.indices.len()).map_err(|_| {
                RenderError::asset_upload(format!("mesh '{label}' index count overflowed u32"))
            })?;

            let gpu_vertices: Vec<GpuVertex> =
                lod.vertices.iter().map(GpuVertex::from_cooked).collect();
            let v_bytes = bytemuck::cast_slice(&gpu_vertices);
            let i_bytes = bytemuck::cast_slice(&lod.indices);

            let v_size = (v_bytes.len() as u64).max(wgpu::COPY_BUFFER_ALIGNMENT);
            let i_size = (i_bytes.len() as u64).max(wgpu::COPY_BUFFER_ALIGNMENT);

            let vb_label = format!("{label}-lod{}-vb", lod.level);
            let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&vb_label),
                size: v_size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&vertex_buffer, 0, v_bytes);

            let ib_label = format!("{label}-lod{}-ib", lod.level);
            let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&ib_label),
                size: i_size,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&index_buffer, 0, i_bytes);

            let submeshes = if lod.submeshes.is_empty() {
                vec![GpuSubmesh {
                    material: cooked
                        .materials
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "default".to_owned()),
                    first_index: 0,
                    index_count,
                }]
            } else {
                lod.submeshes
                    .iter()
                    .map(|s| GpuSubmesh {
                        material: s.material.clone(),
                        first_index: s.first_index,
                        index_count: s.index_count,
                    })
                    .collect()
            };

            let lod_vram = v_size.saturating_add(i_size);
            total_vram = total_vram.saturating_add(lod_vram);
            gpu_lods.push(GpuMeshLod {
                level: lod.level,
                vertex_buffer,
                index_buffer,
                vertex_count,
                index_count,
                submeshes,
                is_skinned,
                vram_bytes: lod_vram,
            });
        }

        let gpu_mesh = GpuMesh {
            lods: gpu_lods,
            materials: cooked.materials.clone(),
            bounds_min: [
                canonicalize_zero_f32(cooked.bounds_min[0]),
                canonicalize_zero_f32(cooked.bounds_min[1]),
                canonicalize_zero_f32(cooked.bounds_min[2]),
            ],
            bounds_max: [
                canonicalize_zero_f32(cooked.bounds_max[0]),
                canonicalize_zero_f32(cooked.bounds_max[1]),
                canonicalize_zero_f32(cooked.bounds_max[2]),
            ],
            vram_bytes: total_vram,
        };

        let _ = self.unload_mesh(handle);
        self.mesh_alloc.advance_past(handle.index());
        self.uploaded_vram_bytes = self.uploaded_vram_bytes.saturating_add(total_vram);
        self.meshes.insert(handle, gpu_mesh);
        Ok(())
    }

    /// Looks up an uploaded [`GpuMesh`] by handle.
    #[inline]
    pub fn mesh(&self, handle: Handle<MeshTag>) -> Option<&GpuMesh> {
        self.meshes.get(&handle)
    }

    /// Destroys GPU buffers for `handle` and subtracts its VRAM bytes, returning `true` if present.
    pub fn unload_mesh(&mut self, handle: Handle<MeshTag>) -> bool {
        if let Some(old) = self.meshes.remove(&handle) {
            self.uploaded_vram_bytes = self.uploaded_vram_bytes.saturating_sub(old.vram_bytes);
            old.destroy();
            true
        } else {
            false
        }
    }

    /// Returns the single O(1)-binding global packed `array<u32>` 3D SDF slab storage buffer
    /// (backed by a 4-byte `[0u32]` dummy fallback when empty).
    #[inline]
    pub fn sdf_slab_buffer(&self) -> &wgpu::Buffer {
        self.sdf_slab.buffer()
    }

    /// Returns the monotonic revision counter of [`Self::sdf_slab_buffer`], incremented whenever
    /// an SDF is uploaded, replaced, unloaded, or compacted so GPU passes only rebuild bind groups
    /// on revision changes.
    #[inline]
    pub const fn sdf_slab_revision(&self) -> u64 {
        self.sdf_slab_revision
    }

    /// Uploads a validated [`CookedMeshSdf`] (`.tsdf`) into the single global packed `array<u32>`
    /// SDF slab and returns a newly allocated [`Handle<SdfTag>`].
    pub fn upload_mesh_sdf(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        sdf: &CookedMeshSdf,
    ) -> RenderResult<Handle<SdfTag>> {
        let handle = self.sdf_alloc.allocate()?;
        self.upload_mesh_sdf_with_handle(handle, device, queue, label, sdf)?;
        Ok(handle)
    }

    /// Uploads a validated [`CookedMeshSdf`] (`.tsdf`) into the single global packed `array<u32>`
    /// SDF slab under an explicit valid `handle`, replacing and reclaiming any prior SDF bound to
    /// `handle`.
    pub fn upload_mesh_sdf_with_handle(
        &mut self,
        handle: Handle<SdfTag>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        sdf: &CookedMeshSdf,
    ) -> RenderResult<()> {
        if !handle.is_valid() {
            return Err(RenderError::asset_upload(
                "cannot upload mesh SDF under Handle::INVALID",
            ));
        }
        sdf.validate()
            .map_err(|err| RenderError::asset_upload(format!("SDF '{label}' invalid: {err}")))?;

        let packed = sdf.to_packed_u32_snorm();
        let slab_len_u32 = u32::try_from(packed.len()).map_err(|_| {
            RenderError::asset_upload(format!("SDF '{label}' packed word count overflowed u32"))
        })?;
        if slab_len_u32 == 0 {
            return Err(RenderError::asset_upload(format!(
                "SDF '{label}' packed word count must be non-zero"
            )));
        }
        let vram_bytes = u64::from(slab_len_u32) * 4;

        // Validate projected live slab word count fits `u32::MAX` BEFORE mutating or removing
        // any existing SDF bound to `handle` so replacement remains transactional.
        let existing_live_words: u64 = self
            .mesh_sdfs
            .iter()
            .filter(|&(h, _)| *h != handle)
            .map(|(_, entry)| u64::from(entry.slab_len_u32))
            .sum();
        let projected_live_words = existing_live_words
            .checked_add(u64::from(slab_len_u32))
            .ok_or_else(|| RenderError::asset_upload("global SDF slab word count overflow"))?;
        if projected_live_words > u64::from(u32::MAX) {
            return Err(RenderError::asset_upload(
                "global SDF slab word count overflowed u32",
            ));
        }

        let _ = self.unload_mesh_sdf(handle);
        self.sdf_alloc.advance_past(handle.index());

        // Try reusing an existing coalesced free range first.
        let reused_offset = self
            .sdf_free_ranges
            .iter()
            .position(|&(_, free_len)| free_len >= slab_len_u32)
            .map(|slot_idx| {
                let (off, free_len) = self.sdf_free_ranges[slot_idx];
                if free_len == slab_len_u32 {
                    self.sdf_free_ranges.remove(slot_idx);
                } else {
                    self.sdf_free_ranges[slot_idx] = (off + slab_len_u32, free_len - slab_len_u32);
                }
                off
            });

        let slab_offset_u32 = if let Some(offset_u32) = reused_offset {
            let start = offset_u32 as usize;
            let end = start + (slab_len_u32 as usize);
            self.sdf_slab_cpu[start..end].copy_from_slice(&packed);
            queue.write_buffer(
                self.sdf_slab.buffer(),
                u64::from(offset_u32) * 4,
                bytemuck::cast_slice(&packed),
            );
            offset_u32
        } else {
            let total_free_words: u64 = self
                .sdf_free_ranges
                .iter()
                .map(|&(_, len)| u64::from(len))
                .sum();
            let append_would_overflow = (self.sdf_slab_cpu.len() as u64)
                .saturating_add(u64::from(slab_len_u32))
                > u64::from(u32::MAX);
            let should_compact = !self.sdf_free_ranges.is_empty()
                && (append_would_overflow
                    || total_free_words >= u64::from(slab_len_u32)
                    || total_free_words * 2 >= self.sdf_slab_cpu.len() as u64);

            if should_compact {
                let mut compacted =
                    Vec::with_capacity(self.sdf_slab_cpu.len() + (slab_len_u32 as usize));
                for entry in self.mesh_sdfs.values_mut() {
                    let old_start = entry.slab_offset_u32 as usize;
                    let old_end = old_start + (entry.slab_len_u32 as usize);
                    let new_offset = u32::try_from(compacted.len()).map_err(|_| {
                        RenderError::asset_upload("SDF slab compaction offset overflowed u32")
                    })?;
                    compacted.extend_from_slice(&self.sdf_slab_cpu[old_start..old_end]);
                    entry.slab_offset_u32 = new_offset;
                }
                let new_offset = u32::try_from(compacted.len()).map_err(|_| {
                    RenderError::asset_upload("SDF slab append offset overflowed u32")
                })?;
                compacted.extend_from_slice(&packed);
                self.sdf_free_ranges.clear();
                self.sdf_slab_cpu = compacted;
                self.sdf_slab.write_contiguous(
                    device,
                    queue,
                    bytemuck::cast_slice(&self.sdf_slab_cpu),
                );
                new_offset
            } else {
                let new_offset = u32::try_from(self.sdf_slab_cpu.len()).map_err(|_| {
                    RenderError::asset_upload("global SDF slab word offset overflowed u32")
                })?;
                let new_total_words = self
                    .sdf_slab_cpu
                    .len()
                    .checked_add(packed.len())
                    .ok_or_else(|| RenderError::asset_upload("global SDF slab length overflow"))?;
                let _ = u32::try_from(new_total_words).map_err(|_| {
                    RenderError::asset_upload("global SDF slab word count overflowed u32")
                })?;
                self.sdf_slab_cpu.extend_from_slice(&packed);
                let required_bytes = (self.sdf_slab_cpu.len() as u64) * 4;
                if required_bytes > self.sdf_slab.capacity() {
                    self.sdf_slab.write_contiguous(
                        device,
                        queue,
                        bytemuck::cast_slice(&self.sdf_slab_cpu),
                    );
                } else {
                    queue.write_buffer(
                        self.sdf_slab.buffer(),
                        u64::from(new_offset) * 4,
                        bytemuck::cast_slice(&packed),
                    );
                }
                new_offset
            }
        };

        let entry = GpuMeshSdfEntry {
            dims: sdf.dims,
            bounds_min: [
                canonicalize_zero_f32(sdf.bounds_min[0]),
                canonicalize_zero_f32(sdf.bounds_min[1]),
                canonicalize_zero_f32(sdf.bounds_min[2]),
            ],
            bounds_max: [
                canonicalize_zero_f32(sdf.bounds_max[0]),
                canonicalize_zero_f32(sdf.bounds_max[1]),
                canonicalize_zero_f32(sdf.bounds_max[2]),
            ],
            max_distance_m: canonicalize_zero_f32(sdf.max_distance_m),
            is_closed_manifold: sdf.is_closed_manifold,
            slab_offset_u32,
            slab_len_u32,
            vram_bytes,
        };

        self.uploaded_vram_bytes = self.uploaded_vram_bytes.saturating_add(vram_bytes);
        self.mesh_sdfs.insert(handle, entry);
        self.sdf_slab_revision = self.sdf_slab_revision.wrapping_add(1);
        Ok(())
    }

    /// Looks up an uploaded [`GpuMeshSdfEntry`] by handle.
    #[inline]
    pub fn mesh_sdf(&self, handle: Handle<SdfTag>) -> Option<&GpuMeshSdfEntry> {
        self.mesh_sdfs.get(&handle)
    }

    /// Reclaims the global SDF slab range for `handle`, subtracts its VRAM bytes from
    /// [`Self::uploaded_vram_bytes`], and bumps [`Self::sdf_slab_revision`], returning `true` if
    /// `handle` was present.
    pub fn unload_mesh_sdf(&mut self, handle: Handle<SdfTag>) -> bool {
        let Some(old) = self.mesh_sdfs.remove(&handle) else {
            return false;
        };
        self.uploaded_vram_bytes = self.uploaded_vram_bytes.saturating_sub(old.vram_bytes);
        self.sdf_slab_revision = self.sdf_slab_revision.wrapping_add(1);

        if self.mesh_sdfs.is_empty() {
            self.sdf_slab_cpu.clear();
            self.sdf_free_ranges.clear();
            if self.sdf_slab.capacity() > GrowableGpuBuffer::rounded_capacity(4) {
                self.sdf_slab.destroy();
                self.sdf_slab = GrowableGpuBuffer::new(
                    &self.device,
                    "tethys-global-sdf-slab",
                    4,
                    wgpu::BufferUsages::STORAGE,
                );
                self.queue
                    .write_buffer(self.sdf_slab.buffer(), 0, bytemuck::bytes_of(&0_u32));
            }
            return true;
        }

        // Insert and coalesce free ranges in ascending offset order, trimming any tail range.
        self.sdf_free_ranges
            .push((old.slab_offset_u32, old.slab_len_u32));
        self.sdf_free_ranges.sort_by_key(|&(off, _)| off);

        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(self.sdf_free_ranges.len());
        for (off, len) in self.sdf_free_ranges.drain(..) {
            if let Some(last) = merged.last_mut()
                && last.0.saturating_add(last.1) == off
            {
                last.1 = last.1.saturating_add(len);
                continue;
            }
            merged.push((off, len));
        }
        if let Some(&(last_off, last_len)) = merged.last()
            && (last_off as usize).saturating_add(last_len as usize) == self.sdf_slab_cpu.len()
        {
            self.sdf_slab_cpu.truncate(last_off as usize);
            merged.pop();
        }
        self.sdf_free_ranges = merged;
        true
    }

    /// Uploads a raw base-level RGBA8 2D texture and returns a newly allocated [`Handle<TextureTag>`].
    #[allow(clippy::too_many_arguments)]
    pub fn upload_rgba8_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        width: u32,
        height: u32,
        rgba8: &[u8],
        color_space: TextureColorSpace,
        filter: TextureFilter,
    ) -> RenderResult<Handle<TextureTag>> {
        let handle = self.texture_alloc.allocate()?;
        self.upload_rgba8_texture_with_handle(
            handle,
            device,
            queue,
            label,
            width,
            height,
            rgba8,
            color_space,
            filter,
        )?;
        Ok(handle)
    }

    /// Uploads a raw base-level RGBA8 2D texture under an explicit valid `handle`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_rgba8_texture_with_handle(
        &mut self,
        handle: Handle<TextureTag>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        width: u32,
        height: u32,
        rgba8: &[u8],
        color_space: TextureColorSpace,
        filter: TextureFilter,
    ) -> RenderResult<()> {
        if !handle.is_valid() {
            return Err(RenderError::asset_upload(
                "cannot upload texture under Handle::INVALID",
            ));
        }
        if width == 0 || height == 0 {
            return Err(RenderError::asset_upload(format!(
                "texture '{label}' dimensions {width}x{height} must be non-zero"
            )));
        }
        let expected_bytes = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| RenderError::asset_upload("RGBA8 texture byte size overflow"))?;
        if rgba8.len() != expected_bytes {
            return Err(RenderError::asset_upload(format!(
                "texture '{label}' RGBA8 byte length ({}) does not match {width}x{height}x4 ({expected_bytes})",
                rgba8.len()
            )));
        }

        let format = match color_space {
            TextureColorSpace::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            TextureColorSpace::Linear => wgpu::TextureFormat::Rgba8Unorm,
        };
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            size,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            format: Some(format),
            dimension: Some(wgpu::TextureViewDimension::D2),
            ..Default::default()
        });
        let vram_bytes = estimate_texture_bytes(width, height, 1, 1, 1, format);

        let _ = self.unload_texture(handle);
        self.texture_alloc.advance_past(handle.index());
        self.uploaded_vram_bytes = self.uploaded_vram_bytes.saturating_add(vram_bytes);
        self.textures.insert(
            handle,
            GpuTexture {
                texture,
                view,
                format,
                width,
                height,
                mip_level_count: 1,
                color_space,
                filter,
                vram_bytes,
            },
        );
        Ok(())
    }

    /// Uploads an uncompressed Khronos KTX 2.0 RGBA8 texture (`supercompression_scheme == 0`)
    /// across its full mipmap chain and returns a newly allocated [`Handle<TextureTag>`].
    pub fn upload_ktx2_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        ktx2_bytes: &[u8],
        color_space_override: Option<TextureColorSpace>,
        filter: TextureFilter,
    ) -> RenderResult<Handle<TextureTag>> {
        let handle = self.texture_alloc.allocate()?;
        self.upload_ktx2_texture_with_handle(
            handle,
            device,
            queue,
            label,
            ktx2_bytes,
            color_space_override,
            filter,
        )?;
        Ok(handle)
    }

    /// Uploads an uncompressed Khronos KTX 2.0 RGBA8 texture (`supercompression_scheme == 0`)
    /// under an explicit valid `handle`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_ktx2_texture_with_handle(
        &mut self,
        handle: Handle<TextureTag>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        ktx2_bytes: &[u8],
        color_space_override: Option<TextureColorSpace>,
        filter: TextureFilter,
    ) -> RenderResult<()> {
        if !handle.is_valid() {
            return Err(RenderError::asset_upload(
                "cannot upload KTX2 texture under Handle::INVALID",
            ));
        }
        let header = Ktx2HeaderSummary::parse_bytes(ktx2_bytes)
            .map_err(|err| RenderError::asset_upload(err.to_string()))?;

        if header.supercompression_scheme != KTX2_SUPERCOMPRESSION_NONE {
            return Err(RenderError::asset_upload(format!(
                "KTX2 texture '{label}' uses supercompressionScheme={} ('{}'); runtime uncompressed KTX2 uploader requires supercompressionScheme=0",
                header.supercompression_scheme,
                header.supercompression_label()
            )));
        }
        if header.face_count != 1 || header.layer_count > 1 || header.pixel_depth > 1 {
            return Err(RenderError::asset_upload(format!(
                "KTX2 texture '{label}' must be a single-layer 2D texture (got depth={}, layers={}, faces={})",
                header.pixel_depth, header.layer_count, header.face_count
            )));
        }
        let header_color_space = match header.vk_format {
            VK_FORMAT_R8G8B8A8_SRGB => TextureColorSpace::Srgb,
            VK_FORMAT_R8G8B8A8_UNORM => TextureColorSpace::Linear,
            other => {
                return Err(RenderError::asset_upload(format!(
                    "KTX2 texture '{label}' has unsupported vkFormat={other} (expected 37=RGBA8_UNORM or 43=RGBA8_SRGB)"
                )));
            }
        };
        let color_space = color_space_override.unwrap_or(header_color_space);
        let format = match color_space {
            TextureColorSpace::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            TextureColorSpace::Linear => wgpu::TextureFormat::Rgba8Unorm,
        };

        let max_mips = max_mip_levels(header.pixel_width, header.pixel_height, 1);
        if header.level_count > max_mips {
            return Err(RenderError::asset_upload(format!(
                "KTX2 texture '{label}' levelCount ({}) exceeds max_mip_levels ({max_mips})",
                header.level_count
            )));
        }

        let level_count = header.level_count as usize;
        let index_end = Ktx2HeaderSummary::HEADER_SIZE
            .checked_add(level_count * 24)
            .ok_or_else(|| RenderError::asset_upload("KTX2 level index overflow"))?;
        if ktx2_bytes.len() < index_end {
            return Err(RenderError::asset_upload(format!(
                "KTX2 texture '{label}' truncated before level index table end ({} < {index_end})",
                ktx2_bytes.len()
            )));
        }

        let read_u64_le = |offset: usize| -> u64 {
            let mut arr = [0_u8; 8];
            arr.copy_from_slice(&ktx2_bytes[offset..offset + 8]);
            u64::from_le_bytes(arr)
        };

        let mut mip_slices: Vec<(u32, u32, &[u8])> = Vec::with_capacity(level_count);
        for level in 0..level_count {
            let mip_w = (header.pixel_width >> level).max(1);
            let mip_h = (header.pixel_height >> level).max(1);
            let expected_len = u64::from(mip_w) * u64::from(mip_h) * 4;

            let base = Ktx2HeaderSummary::HEADER_SIZE + level * 24;
            let byte_offset = read_u64_le(base);
            let byte_length = read_u64_le(base + 8);
            let uncompressed_len = read_u64_le(base + 16);

            if byte_length != expected_len || uncompressed_len != expected_len {
                return Err(RenderError::asset_upload(format!(
                    "KTX2 texture '{label}' mip {level} ({mip_w}x{mip_h}) byte length ({byte_length}/{uncompressed_len}) != expected {expected_len}"
                )));
            }
            let end = byte_offset
                .checked_add(byte_length)
                .ok_or_else(|| RenderError::asset_upload("KTX2 mip offset overflow"))?;
            if end > ktx2_bytes.len() as u64 {
                return Err(RenderError::asset_upload(format!(
                    "KTX2 texture '{label}' mip {level} range [{byte_offset}..{end}) exceeds buffer length {}",
                    ktx2_bytes.len()
                )));
            }
            mip_slices.push((
                mip_w,
                mip_h,
                &ktx2_bytes[byte_offset as usize..end as usize],
            ));
        }

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: header.pixel_width,
                height: header.pixel_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: header.level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        for (level, &(mip_w, mip_h, slice)) in mip_slices.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                slice,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mip_w * 4),
                    rows_per_image: Some(mip_h),
                },
                wgpu::Extent3d {
                    width: mip_w,
                    height: mip_h,
                    depth_or_array_layers: 1,
                },
            );
        }

        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            format: Some(format),
            dimension: Some(wgpu::TextureViewDimension::D2),
            ..Default::default()
        });
        let vram_bytes = estimate_texture_bytes(
            header.pixel_width,
            header.pixel_height,
            1,
            header.level_count,
            1,
            format,
        );

        let _ = self.unload_texture(handle);
        self.texture_alloc.advance_past(handle.index());
        self.uploaded_vram_bytes = self.uploaded_vram_bytes.saturating_add(vram_bytes);
        self.textures.insert(
            handle,
            GpuTexture {
                texture,
                view,
                format,
                width: header.pixel_width,
                height: header.pixel_height,
                mip_level_count: header.level_count,
                color_space,
                filter,
                vram_bytes,
            },
        );
        Ok(())
    }

    /// Looks up an uploaded [`GpuTexture`] by handle.
    #[inline]
    pub fn texture(&self, handle: Handle<TextureTag>) -> Option<&GpuTexture> {
        self.textures.get(&handle)
    }

    /// Destroys the GPU texture for `handle` and subtracts its VRAM bytes, returning `true` if present.
    pub fn unload_texture(&mut self, handle: Handle<TextureTag>) -> bool {
        if let Some(old) = self.textures.remove(&handle) {
            self.uploaded_vram_bytes = self.uploaded_vram_bytes.saturating_sub(old.vram_bytes);
            old.destroy();
            true
        } else {
            false
        }
    }

    /// Registers a [`RenderMaterial`] and returns a newly allocated [`Handle<MaterialTag>`].
    pub fn register_material(
        &mut self,
        material: RenderMaterial,
    ) -> RenderResult<Handle<MaterialTag>> {
        let handle = self.material_alloc.allocate()?;
        self.register_material_with_handle(handle, material)?;
        Ok(handle)
    }

    /// Registers a [`RenderMaterial`] under an explicit valid `handle`.
    pub fn register_material_with_handle(
        &mut self,
        handle: Handle<MaterialTag>,
        material: RenderMaterial,
    ) -> RenderResult<()> {
        if !handle.is_valid() {
            return Err(RenderError::asset_upload(
                "cannot register material under Handle::INVALID",
            ));
        }
        self.material_alloc.advance_past(handle.index());
        self.materials.insert(handle, material.canonicalized());
        Ok(())
    }

    /// Looks up a registered [`RenderMaterial`] by handle.
    #[inline]
    pub fn material(&self, handle: Handle<MaterialTag>) -> Option<&RenderMaterial> {
        self.materials.get(&handle)
    }

    /// Unloads a registered [`RenderMaterial`], returning `true` if present.
    pub fn unload_material(&mut self, handle: Handle<MaterialTag>) -> bool {
        self.materials.remove(&handle).is_some()
    }

    /// Validates and registers a [`CookedSkeleton`] (`.tskel`) and returns its [`Handle<SkeletonTag>`].
    pub fn register_skeleton(
        &mut self,
        skeleton: CookedSkeleton,
    ) -> RenderResult<Handle<SkeletonTag>> {
        let handle = self.skeleton_alloc.allocate()?;
        self.register_skeleton_with_handle(handle, skeleton)?;
        Ok(handle)
    }

    /// Validates and registers a [`CookedSkeleton`] (`.tskel`) under an explicit valid `handle`.
    pub fn register_skeleton_with_handle(
        &mut self,
        handle: Handle<SkeletonTag>,
        skeleton: CookedSkeleton,
    ) -> RenderResult<()> {
        if !handle.is_valid() {
            return Err(RenderError::invalid_skeleton(
                "cannot register skeleton under Handle::INVALID",
            ));
        }
        skeleton
            .validate()
            .map_err(|err| RenderError::invalid_skeleton(err.to_string()))?;
        if skeleton.joints.len() > crate::scene::skinning::MAX_SKIN_JOINTS {
            return Err(RenderError::invalid_skeleton(format!(
                "skeleton joint count ({}) exceeds MAX_SKIN_JOINTS ({})",
                skeleton.joints.len(),
                crate::scene::skinning::MAX_SKIN_JOINTS
            )));
        }
        self.skeleton_alloc.advance_past(handle.index());
        self.skeletons.insert(handle, skeleton);
        Ok(())
    }

    /// Looks up a registered [`CookedSkeleton`] by handle.
    #[inline]
    pub fn skeleton(&self, handle: Handle<SkeletonTag>) -> Option<&CookedSkeleton> {
        self.skeletons.get(&handle)
    }

    /// Unloads a registered [`CookedSkeleton`], returning `true` if present.
    pub fn unload_skeleton(&mut self, handle: Handle<SkeletonTag>) -> bool {
        self.skeletons.remove(&handle).is_some()
    }

    /// Validates and registers a [`CookedAtlas`] (`.tatlas`) and returns its [`Handle<AtlasTag>`].
    pub fn register_atlas(&mut self, atlas: CookedAtlas) -> RenderResult<Handle<AtlasTag>> {
        let handle = self.atlas_alloc.allocate()?;
        self.register_atlas_with_handle(handle, atlas)?;
        Ok(handle)
    }

    /// Validates and registers a [`CookedAtlas`] (`.tatlas`) under an explicit valid `handle`.
    pub fn register_atlas_with_handle(
        &mut self,
        handle: Handle<AtlasTag>,
        atlas: CookedAtlas,
    ) -> RenderResult<()> {
        if !handle.is_valid() {
            return Err(RenderError::asset_upload(
                "cannot register atlas under Handle::INVALID",
            ));
        }
        atlas
            .validate()
            .map_err(|err| RenderError::asset_upload(err.to_string()))?;
        self.atlas_alloc.advance_past(handle.index());
        self.atlases.insert(handle, atlas);
        Ok(())
    }

    /// Looks up a registered [`CookedAtlas`] by handle.
    #[inline]
    pub fn atlas(&self, handle: Handle<AtlasTag>) -> Option<&CookedAtlas> {
        self.atlases.get(&handle)
    }

    /// Unloads a registered [`CookedAtlas`], returning `true` if present.
    pub fn unload_atlas(&mut self, handle: Handle<AtlasTag>) -> bool {
        self.atlases.remove(&handle).is_some()
    }

    /// Validates and registers a [`CookedFlipbook`] (`.tflipbook`) linked to `atlas_handle`.
    pub fn register_flipbook(
        &mut self,
        flipbook: CookedFlipbook,
        atlas_handle: Handle<AtlasTag>,
    ) -> RenderResult<Handle<FlipbookTag>> {
        let handle = self.flipbook_alloc.allocate()?;
        self.register_flipbook_with_handle(handle, flipbook, atlas_handle)?;
        Ok(handle)
    }

    /// Validates and registers a [`CookedFlipbook`] (`.tflipbook`) under an explicit valid `handle`.
    pub fn register_flipbook_with_handle(
        &mut self,
        handle: Handle<FlipbookTag>,
        flipbook: CookedFlipbook,
        atlas_handle: Handle<AtlasTag>,
    ) -> RenderResult<()> {
        if !handle.is_valid() || !atlas_handle.is_valid() {
            return Err(RenderError::asset_upload(
                "flipbook and linked atlas handles must both be valid",
            ));
        }
        flipbook
            .validate()
            .map_err(|err| RenderError::asset_upload(err.to_string()))?;
        self.flipbook_alloc.advance_past(handle.index());
        self.flipbooks.insert(
            handle,
            RegisteredFlipbook {
                flipbook,
                atlas_handle,
            },
        );
        Ok(())
    }

    /// Looks up a registered [`RegisteredFlipbook`] by handle.
    #[inline]
    pub fn flipbook(&self, handle: Handle<FlipbookTag>) -> Option<&RegisteredFlipbook> {
        self.flipbooks.get(&handle)
    }

    /// Unloads a registered [`CookedFlipbook`], returning `true` if present.
    pub fn unload_flipbook(&mut self, handle: Handle<FlipbookTag>) -> bool {
        self.flipbooks.remove(&handle).is_some()
    }

    /// Looks up a registered [`RegisteredCustomShader`] by handle.
    #[inline]
    pub fn custom_shader(&self, handle: Handle<ShaderTag>) -> Option<&RegisteredCustomShader> {
        self.custom_shaders.get(&handle)
    }

    /// Resolves a canonical shader path to its registered [`Handle<ShaderTag>`].
    #[inline]
    pub fn custom_shader_handle(&self, path: &str) -> Option<Handle<ShaderTag>> {
        self.shader_paths.get(path).copied()
    }

    /// Returns the active hot-reload generation counter (`>= 1`) for a registered custom shader path.
    #[inline]
    pub fn custom_shader_generation(&self, path: &str) -> Option<u32> {
        let handle = self.shader_paths.get(path)?;
        self.custom_shaders.get(handle).map(|s| s.generation)
    }

    /// Returns the deterministic path-to-handle map of all registered custom shaders.
    #[inline]
    pub fn custom_shader_paths(&self) -> &BTreeMap<String, Handle<ShaderTag>> {
        &self.shader_paths
    }

    /// Unloads a registered custom shader by handle, returning `true` if present.
    pub fn unload_custom_shader(&mut self, handle: Handle<ShaderTag>) -> bool {
        if let Some(removed) = self.custom_shaders.remove(&handle) {
            if self.shader_paths.get(&removed.path) == Some(&handle) {
                self.shader_paths.remove(&removed.path);
            }
            true
        } else {
            false
        }
    }

    /// Unloads a registered custom shader by canonical path, returning `true` if present.
    pub fn unload_custom_shader_by_path(&mut self, path: &str) -> bool {
        if let Some(handle) = self.shader_paths.remove(path) {
            self.custom_shaders.remove(&handle);
            true
        } else {
            false
        }
    }

    /// Transactionally validates `artifact` against `SharedPipelineLayouts` and a `wgpu`
    /// `ErrorFilter::Validation` error scope using `wgpu::ShaderSource::Wgsl`, returning the
    /// committed `(Handle<ShaderTag>, generation, staged_opaque_pipeline)` only on zero validation
    /// errors.
    ///
    /// If reflection validation or `wgpu` shader/pipeline validation fails, existing custom shader
    /// registrations and generation counters remain 100% untouched.
    pub(crate) async fn stage_and_commit_custom_shader_with_formats_async(
        &mut self,
        device: &wgpu::Device,
        layouts: &SharedPipelineLayouts,
        artifact: &CompiledShaderArtifact,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> RenderResult<(Handle<ShaderTag>, u32, wgpu::RenderPipeline)> {
        if artifact.profile != ShaderPipelineProfile::ForwardMesh {
            return Err(RenderError::shader_compile(format!(
                "custom render shader '{}' has profile '{}' (expected 'forward_mesh')",
                artifact.path,
                artifact.profile.as_str()
            )));
        }

        let refl_diags = validate_reflection_against_pipeline(
            &artifact.path,
            &artifact.reflection,
            artifact.profile,
            None,
        );
        if let Some(first_err) = refl_diags
            .iter()
            .find(|d| d.severity == ShaderDiagnosticSeverity::Error)
        {
            return Err(RenderError::shader_compile(format!(
                "[{}] {}: {}",
                first_err.code, first_err.file, first_err.message
            )));
        }

        let vs_entry = artifact
            .reflection
            .resolve_forward_vertex_entry()
            .ok_or_else(|| {
                RenderError::shader_compile(format!(
                    "custom shader '{}' reflection has no Vertex entry point",
                    artifact.path
                ))
            })?;
        let fs_opaque = artifact
            .reflection
            .resolve_forward_fragment_entry(AlphaMode::Opaque)
            .ok_or_else(|| {
                RenderError::shader_compile(format!(
                    "custom shader '{}' reflection has no Fragment entry point",
                    artifact.path
                ))
            })?;

        let mod_label = format!("tethys-custom-shader:{}", artifact.path);
        let pipe_label = format!("tethys-custom-pipe-opaque:{}", artifact.path);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tethys-pl-custom-forward-mesh"),
            bind_group_layouts: &[
                &layouts.frame_lighting_layout,
                &layouts.material_layout,
                &layouts.mesh_instance_layout,
            ],
            push_constant_ranges: &[],
        });

        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&mod_label),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(&artifact.wgsl)),
        });
        let staged_opaque = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&pipe_label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some(vs_entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[GpuVertex::desc()],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some(fs_opaque),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        // Also validate any additional distinct fragment entry points (mask/blend) inside the
        // same transactional error scope so lazy variant builds cannot fail later.
        for fs_extra in artifact.reflection.distinct_forward_fragment_entries() {
            if fs_extra == fs_opaque {
                continue;
            }
            let extra_label = format!("tethys-custom-pipe-stage-{fs_extra}:{}", artifact.path);
            let _ = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&extra_label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader_module,
                    entry_point: Some(vs_entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[GpuVertex::desc()],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader_module,
                    entry_point: Some(fs_extra),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            });
        }

        if let Some(validation_err) = device.pop_error_scope().await {
            return Err(RenderError::shader_compile(format!(
                "wgpu validation failed while staging custom shader '{}': {validation_err}",
                artifact.path
            )));
        }

        // Zero validation errors: commit atomically into registry state.
        let (handle, generation) = if let Some(&existing) = self.shader_paths.get(&artifact.path) {
            let next_gen = self
                .custom_shaders
                .get(&existing)
                .map_or(1, |prev| prev.generation.saturating_add(1));
            (existing, next_gen)
        } else {
            let fresh = self.shader_alloc.allocate()?;
            (fresh, 1)
        };

        self.custom_shaders.insert(
            handle,
            RegisteredCustomShader {
                path: artifact.path.clone(),
                content_hash: artifact.content_hash.clone(),
                profile: artifact.profile,
                wgsl: artifact.wgsl.clone(),
                reflection: artifact.reflection.clone(),
                generation,
            },
        );
        self.shader_paths.insert(artifact.path.clone(), handle);

        Ok((handle, generation, staged_opaque))
    }

    /// Asynchronously validates and transactionally registers or hot-reloads a custom `ForwardMesh`
    /// shader against `SharedPipelineLayouts` and `FORWARD_HDR_COLOR_FORMAT` / `FORWARD_DEPTH_FORMAT`.
    ///
    /// On any reflection or `wgpu` validation error, returns `Err(RenderError::ShaderCompile)` and
    /// leaves existing registered shaders and generation counters completely unchanged.
    pub async fn stage_and_hot_reload_custom_shader_async(
        &mut self,
        device: &wgpu::Device,
        layouts: &SharedPipelineLayouts,
        artifact: &CompiledShaderArtifact,
    ) -> RenderResult<(Handle<ShaderTag>, u32)> {
        let (handle, generation, _staged_pipe) = self
            .stage_and_commit_custom_shader_with_formats_async(
                device,
                layouts,
                artifact,
                FORWARD_HDR_COLOR_FORMAT,
                FORWARD_DEPTH_FORMAT,
            )
            .await?;
        Ok((handle, generation))
    }

    /// Synchronously validates and transactionally registers or hot-reloads a custom `ForwardMesh`
    /// shader using `pollster::block_on` (native targets only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn stage_and_hot_reload_custom_shader(
        &mut self,
        device: &wgpu::Device,
        layouts: &SharedPipelineLayouts,
        artifact: &CompiledShaderArtifact,
    ) -> RenderResult<(Handle<ShaderTag>, u32)> {
        pollster::block_on(self.stage_and_hot_reload_custom_shader_async(device, layouts, artifact))
    }

    /// Computes `[u_min, v_min, u_max, v_max]` for `sprite_index` inside `atlas_handle`,
    /// optionally applying a `0.5`-texel inward inset to prevent neighbor bleeding in `.tatlas`.
    pub fn resolve_atlas_sprite_uv(
        &self,
        atlas_handle: Handle<AtlasTag>,
        sprite_index: u32,
        half_texel_inset: bool,
    ) -> RenderResult<[f32; 4]> {
        let atlas = self.atlases.get(&atlas_handle).ok_or_else(|| {
            RenderError::asset_upload(format!("unknown atlas handle {atlas_handle:?}"))
        })?;
        let entry = atlas.sprites.get(sprite_index as usize).ok_or_else(|| {
            RenderError::asset_upload(format!(
                "sprite_index {sprite_index} out of bounds for atlas with {} sprites",
                atlas.sprites.len()
            ))
        })?;
        Ok(compute_entry_uv_rect(atlas, entry, half_texel_inset))
    }

    /// Resolves a flipbook animation `tag_name` (`None` selects the first tag) and `frame_index`
    /// to its [`ResolvedFlipbookFrame`] (including normalized UV rect, pixel size, and pivot).
    pub fn resolve_flipbook_frame(
        &self,
        flipbook_handle: Handle<FlipbookTag>,
        tag_name: Option<&str>,
        frame_index: u32,
        half_texel_inset: bool,
    ) -> RenderResult<ResolvedFlipbookFrame> {
        let reg = self.flipbooks.get(&flipbook_handle).ok_or_else(|| {
            RenderError::asset_upload(format!("unknown flipbook handle {flipbook_handle:?}"))
        })?;
        let atlas = self.atlases.get(&reg.atlas_handle).ok_or_else(|| {
            RenderError::asset_upload(format!(
                "flipbook references unloaded atlas handle {:?}",
                reg.atlas_handle
            ))
        })?;

        let tag = match tag_name {
            Some(target) => reg
                .flipbook
                .tags
                .iter()
                .find(|t| t.name == target)
                .ok_or_else(|| {
                    RenderError::asset_upload(format!("flipbook tag '{target}' not found"))
                })?,
            None => reg.flipbook.tags.first().ok_or_else(|| {
                RenderError::asset_upload("flipbook contains zero animation tags")
            })?,
        };
        if tag.frames.is_empty() {
            return Err(RenderError::asset_upload(format!(
                "flipbook tag '{}' contains zero frames",
                tag.name
            )));
        }

        let resolved_idx = if tag.looping {
            (frame_index as usize) % tag.frames.len()
        } else {
            (frame_index as usize).min(tag.frames.len() - 1)
        };
        let sprite_index = tag.frames[resolved_idx].sprite_index;
        let entry = atlas.sprites.get(sprite_index as usize).ok_or_else(|| {
            RenderError::asset_upload(format!(
                "flipbook sprite_index {sprite_index} out of bounds for atlas ({} sprites)",
                atlas.sprites.len()
            ))
        })?;

        let uv_rect = compute_entry_uv_rect(atlas, entry, half_texel_inset);
        let norm_pivot_x = canonicalize_zero_f32(entry.pivot_px[0] / (entry.w.max(1) as f32));
        let norm_pivot_y = canonicalize_zero_f32(entry.pivot_px[1] / (entry.h.max(1) as f32));

        Ok(ResolvedFlipbookFrame {
            uv_rect,
            pixel_size: [entry.w, entry.h],
            normalized_pivot: [norm_pivot_x, norm_pivot_y],
            sprite_index,
        })
    }

    /// Resolves `[u_min, v_min, u_max, v_max]` for `(flipbook_handle, tag_name, frame_index)` with
    /// optional half-texel atlas inset.
    pub fn resolve_flipbook_uv(
        &self,
        flipbook_handle: Handle<FlipbookTag>,
        tag_name: Option<&str>,
        frame_index: u32,
        half_texel_inset: bool,
    ) -> RenderResult<[f32; 4]> {
        Ok(self
            .resolve_flipbook_frame(flipbook_handle, tag_name, frame_index, half_texel_inset)?
            .uv_rect)
    }
}

fn compute_entry_uv_rect(
    atlas: &CookedAtlas,
    entry: &AtlasSpriteEntry,
    half_texel_inset: bool,
) -> [f32; 4] {
    let (u0, v0, u1, v1) = if half_texel_inset {
        let inv_w = 1.0 / (atlas.width.max(1) as f32);
        let inv_h = 1.0 / (atlas.height.max(1) as f32);
        let du = 0.5 * inv_w;
        let dv = 0.5 * inv_h;
        let mid_u = 0.5 * (entry.uv_min[0] + entry.uv_max[0]);
        let mid_v = 0.5 * (entry.uv_min[1] + entry.uv_max[1]);
        (
            (entry.uv_min[0] + du).min(mid_u),
            (entry.uv_min[1] + dv).min(mid_v),
            (entry.uv_max[0] - du).max(mid_u),
            (entry.uv_max[1] - dv).max(mid_v),
        )
    } else {
        (
            entry.uv_min[0],
            entry.uv_min[1],
            entry.uv_max[0],
            entry.uv_max[1],
        )
    };
    [
        canonicalize_zero_f32(u0),
        canonicalize_zero_f32(v0),
        canonicalize_zero_f32(u1),
        canonicalize_zero_f32(v1),
    ]
}

#[cfg(test)]
mod tests {
    use tethys_assets::{
        CookedMeshLod, CookedSubmesh, FlipbookFrame, FlipbookTag as AssetFlipbookTag,
        KTX2_IDENTIFIER,
    };
    use tethys_core::math::Vec3;

    use super::*;
    use crate::presentation::{
        PunctualLight, PunctualLightKind, SpriteCardInstance, sort_punctual_lights,
        sort_sprite_cards,
    };

    #[test]
    fn gpu_vertex_layout_is_72_bytes_with_uint16x4_joints() {
        assert_eq!(core::mem::size_of::<GpuVertex>(), 72);
        let desc = GpuVertex::desc();
        assert_eq!(desc.array_stride, 72);
        assert_eq!(desc.attributes.len(), 6);
        assert_eq!(desc.attributes[4].shader_location, 4);
        assert_eq!(desc.attributes[4].offset, 48);
        assert_eq!(desc.attributes[4].format, wgpu::VertexFormat::Uint16x4);
        assert_eq!(desc.attributes[5].shader_location, 5);
        assert_eq!(desc.attributes[5].offset, 56);
        assert_eq!(desc.attributes[5].format, wgpu::VertexFormat::Float32x4);

        assert!(
            DEFAULT_UI_FONT_BYTES.len() > 50_000,
            "bundled default_ui.ttf must be non-empty"
        );
        // TrueType `0x00010000` sfnt version header check
        assert_eq!(&DEFAULT_UI_FONT_BYTES[..4], &[0x00, 0x01, 0x00, 0x00]);
    }

    #[test]
    fn aligned_uniform_and_dynamic_slice_packers_enforce_256_byte_disjoint_ranges() {
        let mut uniform_packer = AlignedUniformPacker::new(64);
        assert_eq!(uniform_packer.alignment(), 256);

        let off0 = uniform_packer.push(&[1.0_f32; 4]).expect("push 0");
        let off1 = uniform_packer.push(&[2.0_f32; 12]).expect("push 1");
        let off2 = uniform_packer
            .push(&[3.0_f32; 80])
            .expect("push 2 (320 B > 256 B)");
        let off3 = uniform_packer.push(&[4.0_f32; 4]).expect("push 3");

        assert_eq!(off0, 0);
        assert_eq!(off1, 256);
        assert_eq!(off2, 512);
        // 320 bytes spans two 256-byte blocks -> next offset must land cleanly at 512 + 512 = 1024!
        assert_eq!(off3, 1024);
        assert_eq!(uniform_packer.len_bytes() % 256, 0);

        let mut slice_packer = DynamicSlicePacker::<u32>::new();
        let r0 = slice_packer.push_slice(&[10, 20, 30]).unwrap();
        let r1 = slice_packer.push_slice(&[40, 50]).unwrap();
        assert_eq!(r0, 0..3);
        assert_eq!(r1, 3..5);
        assert_eq!(slice_packer.elements(), &[10, 20, 30, 40, 50]);
    }

    #[test]
    fn deterministic_punctual_light_and_sprite_card_sorting() {
        let cam_pos = Vec3::ZERO;
        let mut lights = vec![
            PunctualLight {
                id: 9,
                priority: 1,
                position: [0.0, 0.0, -5.0],
                color: [1.0; 3],
                intensity: 1.0,
                range: 10.0,
                kind: PunctualLightKind::Point,
            },
            PunctualLight {
                id: 2,
                priority: 1,
                position: [0.0, 0.0, -5.0], // tie in priority & distance -> lower id wins
                color: [1.0; 3],
                intensity: 1.0,
                range: 10.0,
                kind: PunctualLightKind::Point,
            },
            PunctualLight {
                id: 99,
                priority: 1,
                position: [0.0, 0.0, -2.0], // closer to camera -> wins over z=-5
                color: [1.0; 3],
                intensity: 1.0,
                range: 10.0,
                kind: PunctualLightKind::Point,
            },
            PunctualLight {
                id: 50,
                priority: 10, // highest priority -> wins overall even when far
                position: [0.0, 0.0, -50.0],
                color: [1.0; 3],
                intensity: 1.0,
                range: 100.0,
                kind: PunctualLightKind::Point,
            },
        ];
        sort_punctual_lights(&mut lights, cam_pos);
        let ordered_ids: Vec<u64> = lights.iter().map(|l| l.id).collect();
        assert_eq!(ordered_ids, vec![50, 99, 2, 9]);

        let mut cards = vec![
            SpriteCardInstance {
                sort_id: 42,
                ..SpriteCardInstance::default()
            },
            SpriteCardInstance {
                sort_id: 7,
                ..SpriteCardInstance::default()
            },
            SpriteCardInstance {
                sort_id: 19,
                ..SpriteCardInstance::default()
            },
        ];
        sort_sprite_cards(&mut cards);
        let card_ids: Vec<u64> = cards.iter().map(|c| c.sort_id).collect();
        assert_eq!(card_ids, vec![7, 19, 42]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn registry_uploads_meshes_textures_flipbooks_and_tracks_unload_vram() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        let mut reg = GpuResourceRegistry::new(dev.device(), dev.queue());
        let base_vram = reg.estimated_vram_bytes();
        assert_eq!(reg.uploaded_vram_bytes(), 0);
        assert!(base_vram >= 4 * 4 + 4 * 4);

        // 1. Upload unskinned + skinned meshes and verify `is_skinned` flag & VRAM accounting.
        let make_mesh = |skinned: bool| CookedMesh {
            lods: vec![CookedMeshLod {
                level: 0,
                vertices: vec![
                    CookedVertex {
                        pos: [0.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [0.0, 0.0],
                        joints: skinned.then_some([0, 1, 0, 0]),
                        weights: skinned.then_some([0.75, 0.25, 0.0, 0.0]),
                    },
                    CookedVertex {
                        pos: [1.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [1.0, 0.0],
                        joints: skinned.then_some([0, 1, 0, 0]),
                        weights: skinned.then_some([0.5, 0.5, 0.0, 0.0]),
                    },
                    CookedVertex {
                        pos: [0.0, 0.0, 1.0],
                        normal: [0.0, 1.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [0.0, 1.0],
                        joints: skinned.then_some([0, 0, 0, 0]),
                        weights: skinned.then_some([1.0, 0.0, 0.0, 0.0]),
                    },
                ],
                indices: vec![0, 1, 2],
                submeshes: vec![CookedSubmesh {
                    material: "mat0".to_owned(),
                    first_index: 0,
                    index_count: 3,
                }],
            }],
            materials: vec!["mat0".to_owned()],
            bounds_min: [0.0, 0.0, 0.0],
            bounds_max: [1.0, 0.0, 1.0],
        };

        let h_static = reg
            .upload_mesh(dev.device(), dev.queue(), "static_tri", &make_mesh(false))
            .expect("upload static mesh");
        assert!(!reg.mesh(h_static).unwrap().lod0().is_skinned);
        assert_eq!(reg.uploaded_vram_bytes(), 3 * 72 + 3 * 4);

        let h_skinned = reg
            .upload_mesh(dev.device(), dev.queue(), "skinned_tri", &make_mesh(true))
            .expect("upload skinned mesh");
        assert!(reg.mesh(h_skinned).unwrap().lod0().is_skinned);

        // 2. Upload uncompressed KTX2 (`supercompression_scheme == 0`) 2x2 RGBA8 texture.
        let mut ktx2 = vec![0_u8; 80 + 24 + 16];
        ktx2[..12].copy_from_slice(&KTX2_IDENTIFIER);
        ktx2[12..16].copy_from_slice(&VK_FORMAT_R8G8B8A8_SRGB.to_le_bytes());
        ktx2[16..20].copy_from_slice(&1_u32.to_le_bytes());
        ktx2[20..24].copy_from_slice(&2_u32.to_le_bytes());
        ktx2[24..28].copy_from_slice(&2_u32.to_le_bytes());
        ktx2[36..40].copy_from_slice(&1_u32.to_le_bytes());
        ktx2[40..44].copy_from_slice(&1_u32.to_le_bytes());
        ktx2[44..48].copy_from_slice(&KTX2_SUPERCOMPRESSION_NONE.to_le_bytes());
        // Level 0 index at offset 80: offset=104, len=16, uncompressed_len=16
        ktx2[80..88].copy_from_slice(&104_u64.to_le_bytes());
        ktx2[88..96].copy_from_slice(&16_u64.to_le_bytes());
        ktx2[96..104].copy_from_slice(&16_u64.to_le_bytes());
        ktx2[104..120].fill(255);

        let h_tex = reg
            .upload_ktx2_texture(
                dev.device(),
                dev.queue(),
                "test_ktx2",
                &ktx2,
                None,
                TextureFilter::Nearest,
            )
            .expect("upload uncompressed KTX2");
        assert_eq!(reg.texture(h_tex).unwrap().vram_bytes, 16);

        // 3. Register `.tatlas` + `.tflipbook` and verify exact & half-texel-inset UV resolution.
        let atlas = CookedAtlas {
            width: 64,
            height: 64,
            padding: 2,
            channels: vec!["albedo".to_owned()],
            sprites: vec![
                AtlasSpriteEntry {
                    name: "idle_0".to_owned(),
                    x: 0,
                    y: 0,
                    w: 16,
                    h: 16,
                    pivot_px: [8.0, 16.0],
                    uv_min: [0.0, 0.0],
                    uv_max: [0.25, 0.25],
                },
                AtlasSpriteEntry {
                    name: "idle_1".to_owned(),
                    x: 16,
                    y: 0,
                    w: 16,
                    h: 16,
                    pivot_px: [8.0, 16.0],
                    uv_min: [0.25, 0.0],
                    uv_max: [0.5, 0.25],
                },
            ],
        };
        let h_atlas = reg.register_atlas(atlas).expect("register atlas");
        let flipbook = CookedFlipbook {
            atlas_ref: "sprites/hero.tatlas".to_owned(),
            tags: vec![AssetFlipbookTag {
                name: "idle".to_owned(),
                direction: "forward".to_owned(),
                looping: true,
                frames: vec![
                    FlipbookFrame {
                        sprite_index: 0,
                        duration_ms: 100,
                        duration_ticks_60hz: 6,
                    },
                    FlipbookFrame {
                        sprite_index: 1,
                        duration_ms: 100,
                        duration_ticks_60hz: 6,
                    },
                ],
            }],
        };
        let h_fb = reg
            .register_flipbook(flipbook, h_atlas)
            .expect("register flipbook");

        let uv_exact = reg
            .resolve_flipbook_uv(h_fb, Some("idle"), 3, false)
            .expect("looping frame 3 -> frame 1");
        assert_eq!(uv_exact, [0.25, 0.0, 0.5, 0.25]);

        let uv_inset = reg
            .resolve_flipbook_uv(h_fb, Some("idle"), 0, true)
            .expect("half-texel inset");
        let half_tex = 0.5 / 64.0;
        assert!((uv_inset[0] - half_tex).abs() < 1e-6);
        assert!((uv_inset[2] - (0.25 - half_tex)).abs() < 1e-6);

        // 4. GrowableGpuBuffer single-write reallocation & unload VRAM accounting back to 0.
        let mut grow =
            GrowableGpuBuffer::new(dev.device(), "test-grow", 256, wgpu::BufferUsages::UNIFORM);
        assert_eq!(grow.capacity(), 256);
        assert!(!grow.write_contiguous(dev.device(), dev.queue(), &[1_u8; 100]));
        assert_eq!(grow.capacity(), 256);
        assert!(grow.write_contiguous(dev.device(), dev.queue(), &[2_u8; 600]));
        assert_eq!(grow.capacity(), 1024);
        grow.destroy();

        assert!(reg.unload_mesh(h_static));
        assert!(reg.unload_mesh(h_skinned));
        assert!(reg.unload_texture(h_tex));
        assert!(reg.unload_flipbook(h_fb));
        assert!(reg.unload_atlas(h_atlas));
        assert_eq!(reg.uploaded_vram_bytes(), 0);
        assert_eq!(reg.estimated_vram_bytes(), base_vram);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn skinned_mesh_with_out_of_bounds_weighted_joint_is_rejected() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        let mut reg = GpuResourceRegistry::new(dev.device(), dev.queue());

        let bad_mesh = CookedMesh {
            lods: vec![CookedMeshLod {
                level: 0,
                vertices: vec![
                    CookedVertex {
                        pos: [0.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [0.0, 0.0],
                        joints: Some([200, 0, 0, 0]),
                        weights: Some([1.0, 0.0, 0.0, 0.0]),
                    },
                    CookedVertex {
                        pos: [1.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [1.0, 0.0],
                        joints: Some([0, 0, 0, 0]),
                        weights: Some([1.0, 0.0, 0.0, 0.0]),
                    },
                    CookedVertex {
                        pos: [0.0, 0.0, 1.0],
                        normal: [0.0, 1.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        uv0: [0.0, 1.0],
                        joints: Some([0, 0, 0, 0]),
                        weights: Some([1.0, 0.0, 0.0, 0.0]),
                    },
                ],
                indices: vec![0, 1, 2],
                submeshes: vec![CookedSubmesh {
                    material: "mat0".to_owned(),
                    first_index: 0,
                    index_count: 3,
                }],
            }],
            materials: vec!["mat0".to_owned()],
            bounds_min: [0.0, 0.0, 0.0],
            bounds_max: [1.0, 0.0, 1.0],
        };

        let err = reg
            .upload_mesh(dev.device(), dev.queue(), "bad_skinned_tri", &bad_mesh)
            .expect_err("skinned mesh with joint index 200 and weight 1.0 must fail");
        assert_eq!(
            err.error_code(),
            crate::error::RenderErrorCode::ErrRenderAssetUpload
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn explicit_with_handle_advances_allocator_preventing_collisions() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        let mut reg = GpuResourceRegistry::new(dev.device(), dev.queue());

        let explicit_mat = Handle::<MaterialTag>::new(0, 1).expect("valid handle 0");
        let mat_a = RenderMaterial {
            albedo_color: [0.2, 0.4, 0.6, 1.0],
            ..RenderMaterial::default()
        };
        let mat_b = RenderMaterial {
            albedo_color: [0.9, 0.1, 0.1, 1.0],
            ..RenderMaterial::default()
        };

        reg.register_material_with_handle(explicit_mat, mat_a)
            .expect("register explicit material handle 0");
        let auto_mat = reg
            .register_material(mat_b)
            .expect("auto-allocate material handle");

        assert_ne!(auto_mat, explicit_mat);
        assert!(auto_mat.index() > explicit_mat.index());
        assert_eq!(reg.material(explicit_mat), Some(&mat_a));
        assert_eq!(reg.material(auto_mat), Some(&mat_b));

        // Also test advancing past a higher explicit index.
        let explicit_tex = Handle::<TextureTag>::new(5, 1).expect("valid handle 5");
        reg.upload_rgba8_texture_with_handle(
            explicit_tex,
            dev.device(),
            dev.queue(),
            "explicit_tex",
            1,
            1,
            &[255, 0, 0, 255],
            TextureColorSpace::Srgb,
            TextureFilter::Nearest,
        )
        .expect("upload explicit texture handle 5");
        let auto_tex = reg
            .upload_rgba8_texture(
                dev.device(),
                dev.queue(),
                "auto_tex",
                1,
                1,
                &[0, 255, 0, 255],
                TextureColorSpace::Srgb,
                TextureFilter::Nearest,
            )
            .expect("auto-allocate texture handle");
        assert_ne!(auto_tex, explicit_tex);
        assert!(auto_tex.index() > explicit_tex.index());
        assert!(reg.texture(explicit_tex).is_some());
        assert!(reg.texture(auto_tex).is_some());
    }
}
