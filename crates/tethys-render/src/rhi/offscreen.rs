//! Offscreen render target allocation, 256-byte row-aligned CPU RGBA8 readback, and BLAKE3
//! framebuffer digest utilities.

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};
use std::sync::{Arc, Mutex};

use crate::error::{RenderError, RenderResult};
use crate::resource::{TextureDesc, validate_texture_format_usage};
use crate::rhi::device::RenderDevice;

/// Rounds `width * bytes_per_pixel` up to a multiple of `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT` (256).
///
/// Returns `0` if `width == 0` or `bytes_per_pixel == 0`.
#[inline]
pub const fn padded_bytes_per_row(width: u32, bytes_per_pixel: u32) -> u32 {
    let unpadded = width.saturating_mul(bytes_per_pixel);
    if unpadded == 0 {
        return 0;
    }
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let rem = unpadded % align;
    if rem == 0 {
        unpadded
    } else {
        unpadded.saturating_add(align - rem)
    }
}

/// Strips per-row GPU copy alignment padding from a mapped staging buffer into a tightly-packed
/// `width * height * bytes_per_pixel` byte vector.
///
/// Returns [`crate::error::RenderErrorCode::ErrRenderReadbackFailed`] if dimensions are zero,
/// `padded_bpr` is smaller than `width * bytes_per_pixel`, arithmetic overflows, or `padded` is
/// shorter than `padded_bpr * height`.
pub fn strip_row_padding(
    padded: &[u8],
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
    padded_bpr: u32,
) -> RenderResult<Vec<u8>> {
    if width == 0 || height == 0 || bytes_per_pixel == 0 {
        return Err(RenderError::readback_failed(format!(
            "cannot strip row padding for zero-sized readback ({width}x{height}, bpp={bytes_per_pixel})"
        )));
    }

    let unpadded_bpr_u32 = width.checked_mul(bytes_per_pixel).ok_or_else(|| {
        RenderError::readback_failed("unpadded bytes-per-row calculation overflowed u32")
    })?;
    if padded_bpr < unpadded_bpr_u32 {
        return Err(RenderError::readback_failed(format!(
            "padded_bpr ({padded_bpr}) is smaller than unpadded bytes per row ({unpadded_bpr_u32})"
        )));
    }

    let unpadded_bpr = usize::try_from(unpadded_bpr_u32)
        .map_err(|_| RenderError::readback_failed("unpadded bytes-per-row exceeds usize"))?;
    let padded_stride = usize::try_from(padded_bpr)
        .map_err(|_| RenderError::readback_failed("padded bytes-per-row exceeds usize"))?;
    let height_usize = usize::try_from(height)
        .map_err(|_| RenderError::readback_failed("texture height exceeds usize"))?;

    let required_padded = padded_stride.checked_mul(height_usize).ok_or_else(|| {
        RenderError::readback_failed("padded staging buffer size calculation overflowed usize")
    })?;
    if padded.len() < required_padded {
        return Err(RenderError::readback_failed(format!(
            "mapped staging buffer too small: got {} bytes, expected at least {required_padded}",
            padded.len()
        )));
    }

    let total_unpadded = unpadded_bpr.checked_mul(height_usize).ok_or_else(|| {
        RenderError::readback_failed("unpadded output buffer size calculation overflowed usize")
    })?;

    let mut out = Vec::with_capacity(total_unpadded);
    for row in 0..height_usize {
        let row_start = row * padded_stride;
        out.extend_from_slice(&padded[row_start..row_start + unpadded_bpr]);
    }
    Ok(out)
}

/// Computes the deterministic 256-bit BLAKE3 digest of tightly-packed RGBA8 pixel bytes.
#[inline]
pub fn blake3_rgba8_digest(pixels: &[u8]) -> [u8; 32] {
    *blake3::hash(pixels).as_bytes()
}

/// Offscreen GPU render target paired with a 256-byte row-aligned CPU readback staging buffer.
#[derive(Debug)]
pub struct OffscreenTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    staging_buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    bytes_per_pixel: u32,
    padded_bytes_per_row: u32,
}

impl OffscreenTarget {
    /// Required GPU usage flags allocated on every [`OffscreenTarget`] texture.
    pub const TEXTURE_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::RENDER_ATTACHMENT
        .union(wgpu::TextureUsages::COPY_SRC)
        .union(wgpu::TextureUsages::COPY_DST)
        .union(wgpu::TextureUsages::TEXTURE_BINDING);

    /// Allocates an offscreen 2D GPU texture, default view, and 256-byte row-aligned staging
    /// buffer (`COPY_DST | MAP_READ`) for CPU readback.
    ///
    /// Rejects `width == 0 || height == 0` or incompatible formats with
    /// [`crate::error::RenderErrorCode::ErrRenderInvalidResourceDesc`].
    pub fn new(
        device: &RenderDevice,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> RenderResult<Self> {
        if width == 0 || height == 0 {
            return Err(RenderError::invalid_resource_desc(format!(
                "offscreen target dimensions must be non-zero (got {width}x{height})"
            )));
        }

        validate_texture_format_usage(format, Self::TEXTURE_USAGE)?;

        let bytes_per_pixel = format.block_copy_size(None).unwrap_or(4);
        let unpadded_bpr = u64::from(width)
            .checked_mul(u64::from(bytes_per_pixel))
            .ok_or_else(|| {
                RenderError::invalid_resource_desc("offscreen bytes-per-row overflowed u64")
            })?;
        let align = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let padded_bpr_u64 = unpadded_bpr
            .checked_add(align - 1)
            .map(|v| (v / align) * align)
            .ok_or_else(|| {
                RenderError::invalid_resource_desc("aligned offscreen bytes-per-row overflowed u64")
            })?;
        let padded_bpr = u32::try_from(padded_bpr_u64).map_err(|_| {
            RenderError::invalid_resource_desc(format!(
                "aligned offscreen bytes-per-row {padded_bpr_u64} exceeds u32::MAX"
            ))
        })?;
        debug_assert_eq!(padded_bpr, padded_bytes_per_row(width, bytes_per_pixel));

        let staging_size = padded_bpr_u64
            .checked_mul(u64::from(height))
            .ok_or_else(|| {
                RenderError::invalid_resource_desc("offscreen staging buffer size overflowed u64")
            })?;

        let texture = device.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("tethys-offscreen-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: Self::TEXTURE_USAGE,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let staging_buffer = device.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("tethys-offscreen-readback-staging"),
            size: staging_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Ok(Self {
            texture,
            view,
            staging_buffer,
            width,
            height,
            format,
            bytes_per_pixel,
            padded_bytes_per_row: padded_bpr,
        })
    }

    /// Returns a reference to the offscreen `wgpu::Texture`.
    #[inline]
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Returns a reference to the default `wgpu::TextureView`.
    #[inline]
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Returns the offscreen target width in texels.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns the offscreen target height in texels.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns the offscreen target pixel format.
    #[inline]
    pub const fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Returns the 256-byte aligned row stride in bytes used by the staging buffer.
    #[inline]
    pub const fn padded_bytes_per_row(&self) -> u32 {
        self.padded_bytes_per_row
    }

    /// Builds a matching [`TextureDesc`] suitable for importing this target as an external
    /// render-graph resource.
    pub fn texture_desc(&self, label: impl Into<String>) -> TextureDesc {
        TextureDesc::new_2d(
            label,
            self.width,
            self.height,
            self.format,
            Self::TEXTURE_USAGE,
        )
    }

    /// Asynchronously copies the offscreen texture into the 256-byte aligned staging buffer,
    /// maps it for CPU reading, strips row padding, unmaps the staging buffer, and returns
    /// tightly-packed RGBA8 bytes (`width * height * 4`).
    ///
    /// # Format support
    /// - `Rgba8Unorm` and `Rgba8UnormSrgb` are returned directly in `(R, G, B, A)` byte order.
    /// - `Bgra8Unorm` and `Bgra8UnormSrgb` are swizzled `(B, G, R, A) -> (R, G, B, A)` so callers
    ///   always receive honest RGBA8 bytes.
    /// - All other texture formats are rejected with
    ///   [`crate::error::RenderErrorCode::ErrRenderReadbackFailed`].
    ///
    /// Available on all targets (native and `wasm32-unknown-unknown`).
    pub async fn readback_rgba8_async(&self, device: &RenderDevice) -> RenderResult<Vec<u8>> {
        let needs_bgra_swizzle = validate_rgba8_readback_format(self.format)?;

        let mut encoder = device
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tethys-offscreen-readback-encoder"),
            });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.staging_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        device.queue().submit(core::iter::once(encoder.finish()));

        let slice = self.staging_buffer.slice(..);
        let map_state = Arc::new(Mutex::new(BufferMapState::default()));
        let callback_state = Arc::clone(&map_state);

        slice.map_async(wgpu::MapMode::Read, move |result| {
            if let Ok(mut guard) = callback_state.lock() {
                guard.result = Some(result);
                if let Some(waker) = guard.waker.take() {
                    waker.wake();
                }
            }
        });

        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Err(err) = device.device().poll(wgpu::PollType::Wait) {
                self.staging_buffer.unmap();
                return Err(RenderError::readback_failed(format!(
                    "device poll during readback failed: {err}"
                )));
            }
        }

        let map_result = BufferMapFuture { state: map_state }.await;
        map_result.map_err(|err| {
            RenderError::readback_failed(format!("staging buffer map_async failed: {err}"))
        })?;

        let stripped = {
            let mapped = slice.get_mapped_range();
            strip_row_padding(
                &mapped,
                self.width,
                self.height,
                self.bytes_per_pixel,
                self.padded_bytes_per_row,
            )
        };
        self.staging_buffer.unmap();

        let mut pixels = stripped?;
        if needs_bgra_swizzle {
            swizzle_bgra8_to_rgba8(&mut pixels);
        }
        Ok(pixels)
    }

    /// Synchronously reads back tightly-packed RGBA8 bytes (`width * height * 4`) using
    /// `pollster::block_on`.
    ///
    /// Accepts `Rgba8Unorm`/`Rgba8UnormSrgb` directly, swizzles `Bgra8Unorm`/`Bgra8UnormSrgb`
    /// into RGBA8 byte order, and rejects other formats with
    /// [`crate::error::RenderErrorCode::ErrRenderReadbackFailed`].
    ///
    /// Strictly gated to native (non-`wasm32`) targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn readback_rgba8(&self, device: &RenderDevice) -> RenderResult<Vec<u8>> {
        pollster::block_on(self.readback_rgba8_async(device))
    }
}

fn validate_rgba8_readback_format(format: wgpu::TextureFormat) -> RenderResult<bool> {
    match format {
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => Ok(false),
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => Ok(true),
        other => Err(RenderError::readback_failed(format!(
            "readback_rgba8_async only supports Rgba8Unorm, Rgba8UnormSrgb, Bgra8Unorm, and Bgra8UnormSrgb (got {other:?})"
        ))),
    }
}

fn swizzle_bgra8_to_rgba8(pixels: &mut [u8]) {
    for px in pixels.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
}

#[derive(Default)]
struct BufferMapState {
    result: Option<Result<(), wgpu::BufferAsyncError>>,
    waker: Option<Waker>,
}

struct BufferMapFuture {
    state: Arc<Mutex<BufferMapState>>,
}

impl Future for BufferMapFuture {
    type Output = Result<(), wgpu::BufferAsyncError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(result) = guard.result.take() {
            Poll::Ready(result)
        } else {
            guard.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderErrorCode;

    #[test]
    fn padded_bytes_per_row_aligns_to_256_bytes() {
        assert_eq!(padded_bytes_per_row(0, 4), 0);
        assert_eq!(padded_bytes_per_row(1, 4), 256);
        assert_eq!(padded_bytes_per_row(37, 4), 256);
        assert_eq!(padded_bytes_per_row(64, 4), 256);
        assert_eq!(padded_bytes_per_row(65, 4), 512);
        assert_eq!(padded_bytes_per_row(128, 4), 512);
    }

    #[test]
    fn strip_row_padding_removes_trailing_alignment_bytes_and_validates_inputs() {
        let width = 3;
        let height = 2;
        let bpp = 4;
        let padded_bpr = padded_bytes_per_row(width, bpp);
        assert_eq!(padded_bpr, 256);

        let mut padded = vec![0xAA_u8; (padded_bpr * height) as usize];
        // Row 0: 3 RGBA pixels (12 bytes)
        let row0 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        padded[..12].copy_from_slice(&row0);
        // Row 1: 3 RGBA pixels (12 bytes)
        let row1 = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24];
        padded[256..256 + 12].copy_from_slice(&row1);

        let stripped = strip_row_padding(&padded, width, height, bpp, padded_bpr)
            .expect("strip_row_padding must succeed");
        let mut expected = Vec::new();
        expected.extend_from_slice(&row0);
        expected.extend_from_slice(&row1);
        assert_eq!(stripped, expected);
        assert_eq!(
            blake3_rgba8_digest(&stripped),
            blake3_rgba8_digest(&expected)
        );

        // Short staging buffer must fail with ERR_RENDER_READBACK_FAILED.
        let short_err = strip_row_padding(&padded[..100], width, height, bpp, padded_bpr)
            .expect_err("short buffer must fail");
        assert_eq!(
            short_err.error_code(),
            RenderErrorCode::ErrRenderReadbackFailed
        );

        // Zero dimensions must fail with ERR_RENDER_READBACK_FAILED.
        let zero_err = strip_row_padding(&padded, 0, height, bpp, padded_bpr)
            .expect_err("zero width must fail");
        assert_eq!(
            zero_err.error_code(),
            RenderErrorCode::ErrRenderReadbackFailed
        );
    }

    #[test]
    fn rgba8_readback_format_validation_and_bgra_swizzle_are_honest() {
        assert!(!validate_rgba8_readback_format(wgpu::TextureFormat::Rgba8Unorm).unwrap());
        assert!(!validate_rgba8_readback_format(wgpu::TextureFormat::Rgba8UnormSrgb).unwrap());
        assert!(validate_rgba8_readback_format(wgpu::TextureFormat::Bgra8Unorm).unwrap());
        assert!(validate_rgba8_readback_format(wgpu::TextureFormat::Bgra8UnormSrgb).unwrap());

        for unsupported in [
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureFormat::Rgb10a2Unorm,
            wgpu::TextureFormat::Rgba8Uint,
        ] {
            let err = validate_rgba8_readback_format(unsupported)
                .expect_err("non-RGBA8/BGRA8 format must fail");
            assert_eq!(err.error_code(), RenderErrorCode::ErrRenderReadbackFailed);
        }

        let mut bgra_pixels = vec![
            10, 20, 30, 255, // (B=10, G=20, R=30, A=255)
            0, 128, 255, 64, // (B=0, G=128, R=255, A=64)
        ];
        swizzle_bgra8_to_rgba8(&mut bgra_pixels);
        assert_eq!(bgra_pixels, vec![30, 20, 10, 255, 255, 128, 0, 64]);
    }
}
