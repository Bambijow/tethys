//! Validated GPU texture and buffer descriptors, declarative execution profiles, deterministic
//! footprint ordering, and saturating mip-chain VRAM estimation.

use core::cmp::Ordering;
use core::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{RenderError, RenderResult};

/// Declarative 1.0 rendering execution profile configured in `project.toml` (RFC-006 §3.2).
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum RenderProfile {
    /// Lightweight WebGPU / low-power iGPU profile (`"web_lite"`): Clustered Forward+,
    /// 2D Radiance Cascades, 2-cascade shadows, and MSAA/FXAA without heavy 3D SDF GI.
    WebLite,
    /// Default desktop Linux/Windows profile (`"indie_standard"`): full Zero-Bake pipeline
    /// (SDSM, 2D Radiance Cascades or 3D SDF/Probe GI, Prepass/MV/ReactiveMask, MSAA or MIT TSR,
    /// and Tilt-Shift DoF).
    #[default]
    IndieStandard,
}

impl RenderProfile {
    /// Returns the canonical `project.toml` `snake_case` identifier for this profile.
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::WebLite => "web_lite",
            Self::IndieStandard => "indie_standard",
        }
    }
}

impl fmt::Display for RenderProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strongly-typed identifier referencing a virtual texture or buffer registered in a render graph.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct ResourceId(pub u32);

impl ResourceId {
    /// Constructs a [`ResourceId`] from a zero-based `u32` slot index.
    #[inline]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the underlying `u32` resource index.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Converts the underlying `u32` resource index to `usize` for dense slice indexing.
    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for ResourceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "r{}", self.0)
    }
}

/// Ownership and aliasing classification of a render-graph resource.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceLifetimeKind {
    /// Frame-local resource owned by the render graph whose physical GPU memory may be aliased
    /// across non-overlapping pass lifetimes.
    Transient,
    /// Imported persistent or swapchain resource managed outside transient graph aliasing.
    External,
}

/// Physical allocation footprint of a GPU texture, suitable as a deterministic `BTreeMap` key
/// for transient memory aliasing.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct TextureFootprint {
    /// GPU texel storage format.
    pub format: wgpu::TextureFormat,
    /// Texture dimensionality (`D1`, `D2`, or `D3`).
    pub dimension: wgpu::TextureDimension,
    /// Base mip level width in texels.
    pub width: u32,
    /// Base mip level height in texels.
    pub height: u32,
    /// Base mip level depth (for `D3`) or array layer count (for `D2`).
    pub depth_or_array_layers: u32,
    /// Number of mip levels in the mip chain.
    pub mip_level_count: u32,
    /// Multisample count per pixel (`1` or `4`).
    pub sample_count: u32,
}

impl TextureFootprint {
    /// Estimates the physical VRAM byte footprint of this texture across its full mip chain.
    #[inline]
    pub fn estimated_bytes(&self) -> u64 {
        estimate_texture_bytes_for_dimension(
            self.dimension,
            self.width,
            self.height,
            self.depth_or_array_layers,
            self.mip_level_count,
            self.sample_count,
            self.format,
        )
    }

    #[inline]
    const fn sort_key(&self) -> ((u16, u8, u8), u8, u32, u32, u32, u32, u32) {
        (
            texture_format_sort_key(self.format),
            texture_dimension_sort_key(self.dimension),
            self.width,
            self.height,
            self.depth_or_array_layers,
            self.mip_level_count,
            self.sample_count,
        )
    }
}

impl PartialOrd for TextureFootprint {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TextureFootprint {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

#[inline]
const fn texture_dimension_sort_key(dimension: wgpu::TextureDimension) -> u8 {
    match dimension {
        wgpu::TextureDimension::D1 => 0,
        wgpu::TextureDimension::D2 => 1,
        wgpu::TextureDimension::D3 => 2,
    }
}

#[inline]
const fn astc_block_sort_key(block: wgpu::AstcBlock) -> u8 {
    match block {
        wgpu::AstcBlock::B4x4 => 0,
        wgpu::AstcBlock::B5x4 => 1,
        wgpu::AstcBlock::B5x5 => 2,
        wgpu::AstcBlock::B6x5 => 3,
        wgpu::AstcBlock::B6x6 => 4,
        wgpu::AstcBlock::B8x5 => 5,
        wgpu::AstcBlock::B8x6 => 6,
        wgpu::AstcBlock::B8x8 => 7,
        wgpu::AstcBlock::B10x5 => 8,
        wgpu::AstcBlock::B10x6 => 9,
        wgpu::AstcBlock::B10x8 => 10,
        wgpu::AstcBlock::B10x10 => 11,
        wgpu::AstcBlock::B12x10 => 12,
        wgpu::AstcBlock::B12x12 => 13,
    }
}

#[inline]
const fn astc_channel_sort_key(channel: wgpu::AstcChannel) -> u8 {
    match channel {
        wgpu::AstcChannel::Unorm => 0,
        wgpu::AstcChannel::UnormSrgb => 1,
        wgpu::AstcChannel::Hdr => 2,
    }
}

#[inline]
const fn texture_format_sort_key(format: wgpu::TextureFormat) -> (u16, u8, u8) {
    use wgpu::TextureFormat as F;
    match format {
        F::R8Unorm => (0, 0, 0),
        F::R8Snorm => (1, 0, 0),
        F::R8Uint => (2, 0, 0),
        F::R8Sint => (3, 0, 0),
        F::R16Uint => (4, 0, 0),
        F::R16Sint => (5, 0, 0),
        F::R16Unorm => (6, 0, 0),
        F::R16Snorm => (7, 0, 0),
        F::R16Float => (8, 0, 0),
        F::Rg8Unorm => (9, 0, 0),
        F::Rg8Snorm => (10, 0, 0),
        F::Rg8Uint => (11, 0, 0),
        F::Rg8Sint => (12, 0, 0),
        F::R32Uint => (13, 0, 0),
        F::R32Sint => (14, 0, 0),
        F::R32Float => (15, 0, 0),
        F::Rg16Uint => (16, 0, 0),
        F::Rg16Sint => (17, 0, 0),
        F::Rg16Unorm => (18, 0, 0),
        F::Rg16Snorm => (19, 0, 0),
        F::Rg16Float => (20, 0, 0),
        F::Rgba8Unorm => (21, 0, 0),
        F::Rgba8UnormSrgb => (22, 0, 0),
        F::Rgba8Snorm => (23, 0, 0),
        F::Rgba8Uint => (24, 0, 0),
        F::Rgba8Sint => (25, 0, 0),
        F::Bgra8Unorm => (26, 0, 0),
        F::Bgra8UnormSrgb => (27, 0, 0),
        F::Rgb9e5Ufloat => (28, 0, 0),
        F::Rgb10a2Uint => (29, 0, 0),
        F::Rgb10a2Unorm => (30, 0, 0),
        F::Rg11b10Ufloat => (31, 0, 0),
        F::R64Uint => (32, 0, 0),
        F::Rg32Uint => (33, 0, 0),
        F::Rg32Sint => (34, 0, 0),
        F::Rg32Float => (35, 0, 0),
        F::Rgba16Uint => (36, 0, 0),
        F::Rgba16Sint => (37, 0, 0),
        F::Rgba16Unorm => (38, 0, 0),
        F::Rgba16Snorm => (39, 0, 0),
        F::Rgba16Float => (40, 0, 0),
        F::Rgba32Uint => (41, 0, 0),
        F::Rgba32Sint => (42, 0, 0),
        F::Rgba32Float => (43, 0, 0),
        F::Stencil8 => (44, 0, 0),
        F::Depth16Unorm => (45, 0, 0),
        F::Depth24Plus => (46, 0, 0),
        F::Depth24PlusStencil8 => (47, 0, 0),
        F::Depth32Float => (48, 0, 0),
        F::Depth32FloatStencil8 => (49, 0, 0),
        F::NV12 => (50, 0, 0),
        F::Bc1RgbaUnorm => (51, 0, 0),
        F::Bc1RgbaUnormSrgb => (52, 0, 0),
        F::Bc2RgbaUnorm => (53, 0, 0),
        F::Bc2RgbaUnormSrgb => (54, 0, 0),
        F::Bc3RgbaUnorm => (55, 0, 0),
        F::Bc3RgbaUnormSrgb => (56, 0, 0),
        F::Bc4RUnorm => (57, 0, 0),
        F::Bc4RSnorm => (58, 0, 0),
        F::Bc5RgUnorm => (59, 0, 0),
        F::Bc5RgSnorm => (60, 0, 0),
        F::Bc6hRgbUfloat => (61, 0, 0),
        F::Bc6hRgbFloat => (62, 0, 0),
        F::Bc7RgbaUnorm => (63, 0, 0),
        F::Bc7RgbaUnormSrgb => (64, 0, 0),
        F::Etc2Rgb8Unorm => (65, 0, 0),
        F::Etc2Rgb8UnormSrgb => (66, 0, 0),
        F::Etc2Rgb8A1Unorm => (67, 0, 0),
        F::Etc2Rgb8A1UnormSrgb => (68, 0, 0),
        F::Etc2Rgba8Unorm => (69, 0, 0),
        F::Etc2Rgba8UnormSrgb => (70, 0, 0),
        F::EacR11Unorm => (71, 0, 0),
        F::EacR11Snorm => (72, 0, 0),
        F::EacRg11Unorm => (73, 0, 0),
        F::EacRg11Snorm => (74, 0, 0),
        F::Astc { block, channel } => (
            75,
            astc_block_sort_key(block),
            astc_channel_sort_key(channel),
        ),
    }
}

/// Declarative GPU texture descriptor validated deterministically without requiring a live GPU.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct TextureDesc {
    /// Human-readable debug and diagnostic label.
    pub label: String,
    /// GPU texel storage format.
    pub format: wgpu::TextureFormat,
    /// Texture dimensionality (`D1`, `D2`, or `D3`).
    pub dimension: wgpu::TextureDimension,
    /// Base mip width in texels.
    pub width: u32,
    /// Base mip height in texels.
    pub height: u32,
    /// Base mip depth (for `D3`) or array layer count (for `D2`).
    pub depth_or_array_layers: u32,
    /// Number of mip levels in the mip chain.
    pub mip_level_count: u32,
    /// Multisample count per pixel (`1` or `4`).
    pub sample_count: u32,
    /// Permitted GPU usage flags.
    pub usage: wgpu::TextureUsages,
}

impl TextureDesc {
    /// Constructs a single-layer, single-mip, non-multisampled 2D texture descriptor.
    pub fn new_2d(
        label: impl Into<String>,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Self {
        Self {
            label: label.into(),
            format,
            dimension: wgpu::TextureDimension::D2,
            width,
            height,
            depth_or_array_layers: 1,
            mip_level_count: 1,
            sample_count: 1,
            usage,
        }
    }

    /// Constructs a 2D array texture descriptor (`depth_or_array_layers = layers`, `mip_level_count = 1`, `sample_count = 1`).
    pub fn new_2d_array(
        label: impl Into<String>,
        width: u32,
        height: u32,
        layers: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Self {
        Self {
            label: label.into(),
            format,
            dimension: wgpu::TextureDimension::D2,
            width,
            height,
            depth_or_array_layers: layers,
            mip_level_count: 1,
            sample_count: 1,
            usage,
        }
    }

    /// Constructs a 3D volume texture descriptor (`dimension = D3`, `mip_level_count = 1`, `sample_count = 1`).
    pub fn new_3d(
        label: impl Into<String>,
        width: u32,
        height: u32,
        depth: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Self {
        Self {
            label: label.into(),
            format,
            dimension: wgpu::TextureDimension::D3,
            width,
            height,
            depth_or_array_layers: depth,
            mip_level_count: 1,
            sample_count: 1,
            usage,
        }
    }

    /// Returns a copy of this descriptor with `dimension` updated.
    pub fn with_dimension(mut self, dimension: wgpu::TextureDimension) -> Self {
        self.dimension = dimension;
        self
    }

    /// Returns a copy of this descriptor with `depth_or_array_layers` updated.
    pub fn with_depth_or_array_layers(mut self, depth_or_array_layers: u32) -> Self {
        self.depth_or_array_layers = depth_or_array_layers;
        self
    }

    /// Returns a copy of this descriptor with `mip_level_count` updated.
    pub fn with_mip_level_count(mut self, mip_level_count: u32) -> Self {
        self.mip_level_count = mip_level_count;
        self
    }

    /// Returns a copy of this descriptor with `sample_count` updated.
    pub fn with_sample_count(mut self, sample_count: u32) -> Self {
        self.sample_count = sample_count;
        self
    }

    /// Returns a copy of this descriptor with `usage` updated.
    pub fn with_usage(mut self, usage: wgpu::TextureUsages) -> Self {
        self.usage = usage;
        self
    }

    /// Extracts the label-independent physical [`TextureFootprint`] for aliasing and pooling.
    #[inline]
    pub fn footprint(&self) -> TextureFootprint {
        TextureFootprint {
            format: self.format,
            dimension: self.dimension,
            width: self.width,
            height: self.height,
            depth_or_array_layers: self.depth_or_array_layers,
            mip_level_count: self.mip_level_count,
            sample_count: self.sample_count,
        }
    }

    /// Validates extents, dimensionality, sample count, mip chain length, and format-usage rules.
    pub fn validate(&self) -> RenderResult<()> {
        if self.width == 0
            || self.height == 0
            || self.depth_or_array_layers == 0
            || self.mip_level_count == 0
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "texture '{}' extents and mip_level_count must all be non-zero (got {}x{}x{}, mips={})",
                self.label,
                self.width,
                self.height,
                self.depth_or_array_layers,
                self.mip_level_count
            )));
        }

        match self.dimension {
            wgpu::TextureDimension::D1 => {
                if self.height != 1 || self.depth_or_array_layers != 1 {
                    return Err(RenderError::invalid_resource_desc(format!(
                        "1D texture '{}' requires height == 1 and depth_or_array_layers == 1 (got {}x{}x{})",
                        self.label, self.width, self.height, self.depth_or_array_layers
                    )));
                }
                if self.mip_level_count != 1 {
                    return Err(RenderError::invalid_resource_desc(format!(
                        "1D texture '{}' requires mip_level_count == 1 (got {})",
                        self.label, self.mip_level_count
                    )));
                }
                if self.format.is_compressed() || self.format.is_depth_stencil_format() {
                    return Err(RenderError::invalid_resource_desc(format!(
                        "1D texture '{}' does not support compressed or depth/stencil format {:?}",
                        self.label, self.format
                    )));
                }
            }
            wgpu::TextureDimension::D2 => {}
            wgpu::TextureDimension::D3 => {
                if self.format.is_depth_stencil_format() || self.format.is_compressed() {
                    return Err(RenderError::invalid_resource_desc(format!(
                        "3D texture '{}' does not support compressed or depth/stencil format {:?}",
                        self.label, self.format
                    )));
                }
            }
        }

        if self.sample_count != 1 && self.sample_count != 4 {
            return Err(RenderError::invalid_resource_desc(format!(
                "texture '{}' sample_count must be 1 or 4 (got {})",
                self.label, self.sample_count
            )));
        }

        if self.sample_count > 1 {
            if self.dimension != wgpu::TextureDimension::D2
                || self.mip_level_count != 1
                || self.depth_or_array_layers != 1
            {
                return Err(RenderError::invalid_resource_desc(format!(
                    "multisampled texture '{}' (sample_count={}) requires D2, mip_level_count == 1, and depth_or_array_layers == 1",
                    self.label, self.sample_count
                )));
            }
            if !self.usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
                return Err(RenderError::invalid_resource_desc(format!(
                    "multisampled texture '{}' (sample_count={}) requires RENDER_ATTACHMENT usage",
                    self.label, self.sample_count
                )));
            }
            if self.usage.intersects(
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::STORAGE_ATOMIC,
            ) {
                return Err(RenderError::invalid_resource_desc(format!(
                    "multisampled texture '{}' cannot declare STORAGE_BINDING usage",
                    self.label
                )));
            }
            let format_flags = self
                .format
                .guaranteed_format_features(wgpu::Features::empty())
                .flags;
            if !format_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4) {
                return Err(RenderError::invalid_resource_desc(format!(
                    "texture '{}' format {:?} does not support 4x multisampling",
                    self.label, self.format
                )));
            }
        }

        let (block_w, block_h) = self.format.block_dimensions();
        if (block_w > 1 || block_h > 1) && (self.width % block_w != 0 || self.height % block_h != 0)
        {
            return Err(RenderError::invalid_resource_desc(format!(
                "compressed texture '{}' base dimensions {}x{} must be aligned to {:?} block size {}x{}",
                self.label, self.width, self.height, self.format, block_w, block_h
            )));
        }

        let mip_depth = if self.dimension == wgpu::TextureDimension::D3 {
            self.depth_or_array_layers
        } else {
            1
        };
        let max_mips = max_mip_levels(self.width, self.height, mip_depth);
        if self.mip_level_count > max_mips {
            return Err(RenderError::invalid_resource_desc(format!(
                "texture '{}' mip_level_count {} exceeds max_mip_levels {} for {}x{}x{}",
                self.label, self.mip_level_count, max_mips, self.width, self.height, mip_depth
            )));
        }

        validate_texture_format_usage(self.format, self.usage)
    }

    /// Estimates the physical VRAM footprint in bytes across all mip levels, layers, and samples.
    #[inline]
    pub fn estimated_bytes(&self) -> u64 {
        self.footprint().estimated_bytes()
    }
}

/// Declarative GPU buffer descriptor validated deterministically without requiring a live GPU.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct BufferDesc {
    /// Human-readable debug and diagnostic label.
    pub label: String,
    /// Buffer byte capacity (`must be > 0`).
    pub size: u64,
    /// Permitted GPU buffer usage flags.
    pub usage: wgpu::BufferUsages,
}

impl BufferDesc {
    /// Constructs a buffer descriptor with `label`, byte `size`, and `usage`.
    pub fn new(label: impl Into<String>, size: u64, usage: wgpu::BufferUsages) -> Self {
        Self {
            label: label.into(),
            size,
            usage,
        }
    }

    /// Validates non-zero byte size and WebGPU buffer usage compatibility rules.
    pub fn validate(&self) -> RenderResult<()> {
        if self.size == 0 {
            return Err(RenderError::invalid_resource_desc(format!(
                "buffer '{}' size must be non-zero",
                self.label
            )));
        }
        validate_buffer_usage(self.usage)
    }
}

/// Computes the maximum valid mipmap chain length `floor(log2(max(width, height, depth))) + 1`
/// for non-zero 3D extents, returning `0` if any extent is zero.
#[inline]
pub const fn max_mip_levels(width: u32, height: u32, depth: u32) -> u32 {
    if width == 0 || height == 0 || depth == 0 {
        return 0;
    }
    let max_wh = if width >= height { width } else { height };
    let max_dim = if max_wh >= depth { max_wh } else { depth };
    max_dim.ilog2() + 1
}

/// Pure deterministic check validating `wgpu::TextureFormat` compatibility with `wgpu::TextureUsages`.
///
/// Rejects empty usages, unknown flag bits, `STORAGE_BINDING` on depth/stencil, sRGB, or
/// compressed formats, `RENDER_ATTACHMENT` on compressed formats (BC/ETC2/EAC/ASTC), and any
/// format-usage combination disallowed by WebGPU baseline format rules.
pub fn validate_texture_format_usage(
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> RenderResult<()> {
    if usage.is_empty() {
        return Err(RenderError::invalid_resource_desc(
            "texture usage must not be empty",
        ));
    }
    if !wgpu::TextureUsages::all().contains(usage) {
        return Err(RenderError::invalid_resource_desc(format!(
            "texture usage contains unknown bitflags: 0x{:08x}",
            usage.bits()
        )));
    }

    let has_storage = usage
        .intersects(wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::STORAGE_ATOMIC);
    if has_storage {
        if format.is_depth_stencil_format() {
            return Err(RenderError::invalid_resource_desc(format!(
                "depth/stencil format {format:?} does not support STORAGE_BINDING"
            )));
        }
        if format.is_srgb() {
            return Err(RenderError::invalid_resource_desc(format!(
                "sRGB format {format:?} does not support STORAGE_BINDING"
            )));
        }
        if format.is_compressed() {
            return Err(RenderError::invalid_resource_desc(format!(
                "compressed format {format:?} does not support STORAGE_BINDING"
            )));
        }
    }

    if usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) && format.is_compressed() {
        return Err(RenderError::invalid_resource_desc(format!(
            "compressed format {format:?} does not support RENDER_ATTACHMENT"
        )));
    }

    let allowed = format
        .guaranteed_format_features(wgpu::Features::empty())
        .allowed_usages;
    if !allowed.contains(usage) {
        return Err(RenderError::invalid_resource_desc(format!(
            "texture format {format:?} does not support usage {usage:?} (allowed: {allowed:?})"
        )));
    }

    Ok(())
}

/// Pure deterministic check validating `wgpu::BufferUsages` invariants.
///
/// Rejects empty usages, unknown flag bits, simultaneous `MAP_READ | MAP_WRITE`,
/// `MAP_READ` combined with any usage other than `COPY_DST`, and `MAP_WRITE` combined with any
/// usage other than `COPY_SRC`.
pub fn validate_buffer_usage(usage: wgpu::BufferUsages) -> RenderResult<()> {
    if usage.is_empty() {
        return Err(RenderError::invalid_resource_desc(
            "buffer usage must not be empty",
        ));
    }
    if !wgpu::BufferUsages::all().contains(usage) {
        return Err(RenderError::invalid_resource_desc(format!(
            "buffer usage contains unknown bitflags: 0x{:08x}",
            usage.bits()
        )));
    }
    if usage.contains(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE) {
        return Err(RenderError::invalid_resource_desc(
            "buffer usage cannot combine MAP_READ and MAP_WRITE",
        ));
    }
    if usage.contains(wgpu::BufferUsages::MAP_READ) {
        let extra = usage - wgpu::BufferUsages::MAP_READ - wgpu::BufferUsages::COPY_DST;
        if !extra.is_empty() {
            return Err(RenderError::invalid_resource_desc(format!(
                "buffer MAP_READ may only be combined with COPY_DST (found extra flags: {extra:?})"
            )));
        }
    }
    if usage.contains(wgpu::BufferUsages::MAP_WRITE) {
        let extra = usage - wgpu::BufferUsages::MAP_WRITE - wgpu::BufferUsages::COPY_SRC;
        if !extra.is_empty() {
            return Err(RenderError::invalid_resource_desc(format!(
                "buffer MAP_WRITE may only be combined with COPY_SRC (found extra flags: {extra:?})"
            )));
        }
    }
    Ok(())
}

#[inline]
fn format_block_layout(format: wgpu::TextureFormat) -> (u32, u32, u64) {
    if format == wgpu::TextureFormat::NV12 {
        // YUV 4:2:0 uses 4 bytes of Y + 2 bytes of UV per 2x2 pixel macroblock (1.5 B/px).
        return (2, 2, 6);
    }
    let (bw, bh) = format.block_dimensions();
    let block_w = bw.max(1);
    let block_h = bh.max(1);
    let block_bytes = match format.block_copy_size(None) {
        Some(bytes) => u64::from(bytes),
        None => match format {
            wgpu::TextureFormat::Depth24Plus | wgpu::TextureFormat::Depth24PlusStencil8 => 4,
            wgpu::TextureFormat::Depth32FloatStencil8 => 8,
            _ => 4,
        },
    };
    (block_w, block_h, block_bytes)
}

#[inline]
fn mip_level_bytes(
    mip_w: u32,
    mip_h: u32,
    mip_d: u32,
    sample_count: u32,
    block_w: u32,
    block_h: u32,
    block_bytes: u64,
) -> u64 {
    let blocks_x = u64::from(mip_w.div_ceil(block_w));
    let blocks_y = u64::from(mip_h.div_ceil(block_h));
    blocks_x
        .saturating_mul(blocks_y)
        .saturating_mul(u64::from(mip_d))
        .saturating_mul(block_bytes)
        .saturating_mul(u64::from(sample_count))
}

fn estimate_texture_bytes_for_dimension(
    dimension: wgpu::TextureDimension,
    width: u32,
    height: u32,
    depth_or_array_layers: u32,
    mip_level_count: u32,
    sample_count: u32,
    format: wgpu::TextureFormat,
) -> u64 {
    if width == 0
        || height == 0
        || depth_or_array_layers == 0
        || mip_level_count == 0
        || sample_count == 0
    {
        return 0;
    }

    let (block_w, block_h, block_bytes) = format_block_layout(format);
    let halve_depth = dimension == wgpu::TextureDimension::D3;
    let explicit_levels = mip_level_count.min(32);

    let mut total: u64 = 0;
    for mip in 0..explicit_levels {
        let mip_w = width.checked_shr(mip).unwrap_or(0).max(1);
        let mip_h = height.checked_shr(mip).unwrap_or(0).max(1);
        let mip_d = if halve_depth {
            depth_or_array_layers.checked_shr(mip).unwrap_or(0).max(1)
        } else {
            depth_or_array_layers
        };
        let level_bytes = mip_level_bytes(
            mip_w,
            mip_h,
            mip_d,
            sample_count,
            block_w,
            block_h,
            block_bytes,
        );
        total = total.saturating_add(level_bytes);
    }

    if mip_level_count > 32 {
        let tail_levels = u64::from(mip_level_count - 32);
        let tail_d = if halve_depth {
            1
        } else {
            depth_or_array_layers
        };
        let unit_bytes = mip_level_bytes(1, 1, tail_d, sample_count, block_w, block_h, block_bytes);
        total = total.saturating_add(unit_bytes.saturating_mul(tail_levels));
    }

    total
}

/// Estimates the physical VRAM footprint in bytes of a 2D or 2D-array texture across its full
/// mip chain using checked saturating arithmetic and `format.block_copy_size(None)` /
/// `format.block_dimensions()`.
///
/// Uses explicit hardware byte-size fallbacks for combined/opaque depth-stencil formats where
/// `wgpu::TextureFormat::block_copy_size(None)` returns `None` (`Depth24Plus` = 4 B/px,
/// `Depth24PlusStencil8` = 4 B/px, `Depth32FloatStencil8` = 8 B/px).
pub fn estimate_texture_bytes(
    width: u32,
    height: u32,
    depth_or_array_layers: u32,
    mip_level_count: u32,
    sample_count: u32,
    format: wgpu::TextureFormat,
) -> u64 {
    estimate_texture_bytes_for_dimension(
        wgpu::TextureDimension::D2,
        width,
        height,
        depth_or_array_layers,
        mip_level_count,
        sample_count,
        format,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::error::RenderErrorCode;

    #[test]
    fn render_profile_and_resource_id_basics() {
        assert_eq!(RenderProfile::default(), RenderProfile::IndieStandard);
        assert_eq!(RenderProfile::WebLite.as_str(), "web_lite");
        assert_eq!(RenderProfile::IndieStandard.as_str(), "indie_standard");
        assert!(RenderProfile::WebLite < RenderProfile::IndieStandard);

        let id = ResourceId::new(7);
        assert_eq!(id.raw(), 7);
        assert_eq!(id.as_usize(), 7);
        assert_eq!(id.to_string(), "r7");
    }

    #[test]
    fn texture_footprint_ord_is_deterministic_and_consistent_with_eq() {
        let samples = [
            TextureDesc::new_2d(
                "a",
                1920,
                1080,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .footprint(),
            TextureDesc::new_2d(
                "b",
                1920,
                1080,
                wgpu::TextureFormat::Depth32Float,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .footprint(),
            TextureDesc::new_2d(
                "c",
                512,
                512,
                wgpu::TextureFormat::Astc {
                    block: wgpu::AstcBlock::B4x4,
                    channel: wgpu::AstcChannel::Unorm,
                },
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .footprint(),
            TextureDesc::new_2d(
                "d",
                512,
                512,
                wgpu::TextureFormat::Astc {
                    block: wgpu::AstcBlock::B6x6,
                    channel: wgpu::AstcChannel::Hdr,
                },
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .footprint(),
            TextureDesc::new_3d(
                "e",
                64,
                64,
                64,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::STORAGE_BINDING,
            )
            .footprint(),
        ];

        let mut map = BTreeMap::new();
        for (idx, fp) in samples.iter().copied().enumerate() {
            assert_eq!(fp.cmp(&fp), Ordering::Equal);
            map.insert(fp, idx);
        }
        assert_eq!(map.len(), samples.len());

        // Identical physical footprint with different label maps to the same BTreeMap key.
        let alias = TextureDesc::new_2d(
            "different_label",
            1920,
            1080,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .footprint();
        assert_eq!(map.get(&alias), Some(&0));

        for i in 0..samples.len() {
            for j in 0..samples.len() {
                assert_eq!(
                    samples[i] == samples[j],
                    samples[i].cmp(&samples[j]) == Ordering::Equal
                );
            }
        }
    }

    #[test]
    fn texture_format_usage_rejects_forbidden_combinations() {
        let err = validate_texture_format_usage(
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::empty(),
        )
        .expect_err("empty usage must fail");
        assert_eq!(
            err.error_code(),
            RenderErrorCode::ErrRenderInvalidResourceDesc
        );

        // STORAGE_BINDING on depth/stencil, sRGB, and compressed formats must fail.
        for bad_storage_fmt in [
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureFormat::Depth24PlusStencil8,
            wgpu::TextureFormat::Stencil8,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Bc7RgbaUnorm,
            wgpu::TextureFormat::Etc2Rgb8Unorm,
            wgpu::TextureFormat::EacR11Unorm,
            wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::Unorm,
            },
        ] {
            let err = validate_texture_format_usage(
                bad_storage_fmt,
                wgpu::TextureUsages::STORAGE_BINDING,
            )
            .expect_err("storage on unsupported format must fail");
            assert_eq!(err.code(), "ERR_RENDER_INVALID_RESOURCE_DESC");
        }

        // RENDER_ATTACHMENT on compressed formats (BC / ETC2 / EAC / ASTC) must fail.
        for compressed_fmt in [
            wgpu::TextureFormat::Bc1RgbaUnorm,
            wgpu::TextureFormat::Bc7RgbaUnormSrgb,
            wgpu::TextureFormat::Etc2Rgba8Unorm,
            wgpu::TextureFormat::EacRg11Unorm,
            wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B8x8,
                channel: wgpu::AstcChannel::UnormSrgb,
            },
        ] {
            let err = validate_texture_format_usage(
                compressed_fmt,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .expect_err("render attachment on compressed format must fail");
            assert_eq!(err.code(), "ERR_RENDER_INVALID_RESOURCE_DESC");
        }

        // Baseline WebGPU without optional features disallows RENDER_ATTACHMENT on Rg11b10Ufloat.
        assert_eq!(
            validate_texture_format_usage(
                wgpu::TextureFormat::Rg11b10Ufloat,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .expect_err("Rg11b10Ufloat render attachment requires optional feature")
            .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
        validate_texture_format_usage(
            wgpu::TextureFormat::Rg11b10Ufloat,
            wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .expect("Rg11b10Ufloat sampling is valid under baseline WebGPU");

        // Valid color, HDR, storage, and depth attachments succeed.
        validate_texture_format_usage(
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING,
        )
        .expect("Rgba16Float attachment + storage");
        validate_texture_format_usage(
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .expect("Depth32Float attachment + sample");
    }

    #[test]
    fn buffer_usage_and_desc_validation() {
        assert_eq!(
            validate_buffer_usage(wgpu::BufferUsages::empty())
                .unwrap_err()
                .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
        assert_eq!(
            validate_buffer_usage(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE)
                .unwrap_err()
                .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
        assert_eq!(
            validate_buffer_usage(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::STORAGE)
                .unwrap_err()
                .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
        assert_eq!(
            validate_buffer_usage(wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::UNIFORM)
                .unwrap_err()
                .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );

        validate_buffer_usage(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)
            .expect("readback staging buffer");
        validate_buffer_usage(wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC)
            .expect("upload staging buffer");
        validate_buffer_usage(
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )
        .expect("device local vertex+storage buffer");

        assert_eq!(
            BufferDesc::new("zero", 0, wgpu::BufferUsages::UNIFORM)
                .validate()
                .unwrap_err()
                .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
        BufferDesc::new(
            "camera_ubo",
            256,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )
        .validate()
        .expect("valid uniform buffer");
    }

    #[test]
    fn texture_desc_validates_extents_samples_and_mips() {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;

        // Zero extents / zero mips rejected.
        for bad in [
            TextureDesc::new_2d("w0", 0, 64, wgpu::TextureFormat::Rgba8Unorm, usage),
            TextureDesc::new_2d("h0", 64, 0, wgpu::TextureFormat::Rgba8Unorm, usage),
            TextureDesc::new_2d("d0", 64, 64, wgpu::TextureFormat::Rgba8Unorm, usage)
                .with_depth_or_array_layers(0),
            TextureDesc::new_2d("m0", 64, 64, wgpu::TextureFormat::Rgba8Unorm, usage)
                .with_mip_level_count(0),
        ] {
            assert_eq!(
                bad.validate().unwrap_err().code(),
                "ERR_RENDER_INVALID_RESOURCE_DESC"
            );
        }

        // Invalid sample counts and MSAA constraints.
        assert_eq!(
            TextureDesc::new_2d("s2", 64, 64, wgpu::TextureFormat::Rgba8Unorm, usage)
                .with_sample_count(2)
                .validate()
                .unwrap_err()
                .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
        assert_eq!(
            TextureDesc::new_2d("msaa_mips", 64, 64, wgpu::TextureFormat::Rgba8Unorm, usage)
                .with_sample_count(4)
                .with_mip_level_count(2)
                .validate()
                .unwrap_err()
                .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
        assert_eq!(
            TextureDesc::new_2d_array(
                "msaa_layers",
                64,
                64,
                2,
                wgpu::TextureFormat::Rgba8Unorm,
                usage
            )
            .with_sample_count(4)
            .validate()
            .unwrap_err()
            .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
        assert_eq!(
            TextureDesc::new_3d(
                "msaa_3d",
                16,
                16,
                16,
                wgpu::TextureFormat::Rgba8Unorm,
                usage
            )
            .with_sample_count(4)
            .validate()
            .unwrap_err()
            .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
        assert_eq!(
            TextureDesc::new_2d(
                "msaa_no_render_attachment",
                64,
                64,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .with_sample_count(4)
            .validate()
            .unwrap_err()
            .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
        TextureDesc::new_2d(
            "msaa_ok",
            1920,
            1080,
            wgpu::TextureFormat::Rgba16Float,
            usage,
        )
        .with_sample_count(4)
        .validate()
        .expect("valid 4x MSAA 2D target");

        // WebGPU 1D textures allow at most 1 mip level.
        assert_eq!(
            TextureDesc::new_2d(
                "d1_mips",
                64,
                1,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .with_dimension(wgpu::TextureDimension::D1)
            .with_mip_level_count(2)
            .validate()
            .unwrap_err()
            .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );

        // Baseline WebGPU disallows compressed 3D textures.
        assert_eq!(
            TextureDesc::new_3d(
                "d3_compressed",
                16,
                16,
                4,
                wgpu::TextureFormat::Bc1RgbaUnorm,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .validate()
            .unwrap_err()
            .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );

        // Mip chain bounds (64x32 -> max 7 levels: 64,32,16,8,4,2,1).
        assert_eq!(max_mip_levels(64, 32, 1), 7);
        TextureDesc::new_2d(
            "mips_ok",
            64,
            32,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .with_mip_level_count(7)
        .validate()
        .expect("exact max_mip_levels succeeds");

        assert_eq!(
            TextureDesc::new_2d(
                "mips_too_many",
                64,
                32,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .with_mip_level_count(8)
            .validate()
            .unwrap_err()
            .code(),
            "ERR_RENDER_INVALID_RESOURCE_DESC"
        );
    }

    #[test]
    fn estimate_texture_bytes_handles_mips_blocks_depth_fallbacks_and_saturation() {
        // 4x4 RGBA8 with 3 mips: (16 + 4 + 1) * 4 = 84 bytes.
        assert_eq!(
            estimate_texture_bytes(4, 4, 1, 3, 1, wgpu::TextureFormat::Rgba8Unorm),
            84
        );

        // 4x MSAA scales linearly by sample_count.
        assert_eq!(
            estimate_texture_bytes(100, 50, 1, 1, 4, wgpu::TextureFormat::Rgba16Float),
            100 * 50 * 8 * 4
        );

        // Combined/opaque depth-stencil fallbacks where block_copy_size(None) == None.
        assert_eq!(
            estimate_texture_bytes(16, 16, 1, 1, 1, wgpu::TextureFormat::Depth24Plus),
            16 * 16 * 4
        );
        assert_eq!(
            estimate_texture_bytes(16, 16, 1, 1, 1, wgpu::TextureFormat::Depth24PlusStencil8),
            16 * 16 * 4
        );
        assert_eq!(
            estimate_texture_bytes(16, 16, 1, 1, 1, wgpu::TextureFormat::Depth32FloatStencil8),
            16 * 16 * 8
        );

        // Block-compressed BC1 (4x4 blocks, 8 B/block) across sub-block mip tail:
        // 8x8 -> 2x2 blocks (32 B), 4x4 -> 1x1 block (8 B), 2x2 -> 1x1 block (8 B), 1x1 -> 1x1 block (8 B) = 56 B.
        assert_eq!(
            estimate_texture_bytes(8, 8, 1, 4, 1, wgpu::TextureFormat::Bc1RgbaUnorm),
            56
        );

        // 3D texture halves depth per mip level in TextureDesc::estimated_bytes.
        let tex3d = TextureDesc::new_3d(
            "sdf_volume",
            4,
            4,
            4,
            wgpu::TextureFormat::R16Float,
            wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .with_mip_level_count(3);
        tex3d.validate().expect("valid 3D texture");
        // (4*4*4 + 2*2*2 + 1*1*1) * 2 = (64 + 8 + 1) * 2 = 146 bytes.
        assert_eq!(tex3d.estimated_bytes(), 146);

        // Extreme dimensions + u32::MAX mip count saturate cleanly in O(1) without hanging.
        assert_eq!(
            estimate_texture_bytes(
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                4,
                wgpu::TextureFormat::Rgba32Float,
            ),
            u64::MAX
        );
        assert_eq!(
            estimate_texture_bytes(0, 64, 1, 1, 1, wgpu::TextureFormat::Rgba8Unorm),
            0
        );
    }
}
