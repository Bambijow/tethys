//! Deterministic screenshot codecs (PNG & minimal RFC 9649 lossless WebP `VP8L`) and
//! [`DebugView`] visualization modes for `tethys-render`.
//!
//! All encoders in this module are strictly deterministic, zero-`unsafe`, cross-target (native
//! and `wasm32-unknown-unknown`), and reject out-of-bounds dimensions (`1..=16_384`) or mismatched
//! RGBA8 buffer lengths with [`crate::error::RenderErrorCode::ErrRenderInvalidResourceDesc`].

use serde::{Deserialize, Serialize};

use crate::error::{RenderError, RenderResult};

/// Maximum pixel width or height supported by the RFC 9649 `VP8L` 14-bit dimension header
/// (`(1 << 14) = 16_384`, encoded as `dimension - 1` in `0..=16_383`).
pub const MAX_WEBP_DIMENSION: u32 = 16_384;

/// Visual inspection render mode for deterministic scene debugging and offscreen captures.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DebugView {
    /// Standard lit and tonemapped presentation output (`0`).
    #[default]
    Final,
    /// Unlit surface albedo color with black background isolation (`1`).
    Albedo,
    /// World-space shading normals mapped from `[-1, 1]` to `[0, 1]` with black background (`2`).
    Normals,
    /// Linearized view-space depth (`1.0` near, `0.0` far/background) (`3`).
    Depth,
    /// Prepass 3D motion vectors (`xy` screen-space velocity + `|z|` depth delta) (`4`).
    MotionVectors,
    /// Prepass 8-bit reactive mask (`1.0` on flipbook transitions, spawns, and transparent VFX) (`5`).
    ReactiveMask,
    /// 3D GI probe lattice placement and irradiance visualization (`6`).
    GiProbes,
    /// Stencil-counted fragment overdraw heatmap visualization (`7`).
    Overdraw,
}

impl DebugView {
    /// Returns the frozen GPU uniform ABI discriminant
    /// (`0 = Final`, `1 = Albedo`, `2 = Normals`, `3 = Depth`, `4 = MotionVectors`,
    /// `5 = ReactiveMask`, `6 = GiProbes`, `7 = Overdraw`).
    #[inline]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Final => 0,
            Self::Albedo => 1,
            Self::Normals => 2,
            Self::Depth => 3,
            Self::MotionVectors => 4,
            Self::ReactiveMask => 5,
            Self::GiProbes => 6,
            Self::Overdraw => 7,
        }
    }

    /// Returns the canonical `snake_case` identifier (`"final"`, `"albedo"`, `"normals"`,
    /// `"depth"`, `"motion_vectors"`, `"reactive_mask"`, `"gi_probes"`, `"overdraw"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Final => "final",
            Self::Albedo => "albedo",
            Self::Normals => "normals",
            Self::Depth => "depth",
            Self::MotionVectors => "motion_vectors",
            Self::ReactiveMask => "reactive_mask",
            Self::GiProbes => "gi_probes",
            Self::Overdraw => "overdraw",
        }
    }

    /// Returns `true` when visualizing this debug view requires executing `PASS_PREPASS`
    /// (`MotionVectors` or `ReactiveMask`).
    #[inline]
    pub const fn requires_prepass(self) -> bool {
        matches!(self, Self::MotionVectors | Self::ReactiveMask)
    }
}

/// Lossless image container format supported by [`encode_rgba8`].
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ScreenshotFormat {
    /// Portable Network Graphics (RGBA8, deterministic deflate).
    #[default]
    Png,
    /// Lossless WebP (`RIFF`/`WEBP`/`VP8L`, RFC 9649).
    Webp,
}

impl ScreenshotFormat {
    /// Returns the canonical `snake_case` format identifier (`"png"` or `"webp"`).
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Webp => "webp",
        }
    }

    /// Returns the IANA MIME type for this format (`"image/png"` or `"image/webp"`).
    #[inline]
    pub const fn mime_type(&self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Webp => "image/webp",
        }
    }
}

fn validate_rgba8_image(width: u32, height: u32, rgba: &[u8]) -> RenderResult<()> {
    if width == 0 || height == 0 || width > MAX_WEBP_DIMENSION || height > MAX_WEBP_DIMENSION {
        return Err(RenderError::invalid_resource_desc(format!(
            "screenshot dimensions {width}x{height} out of supported range 1..={MAX_WEBP_DIMENSION}"
        )));
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| {
            RenderError::invalid_resource_desc(format!(
                "screenshot pixel buffer size overflowed usize for {width}x{height}"
            ))
        })?;
    if rgba.len() != expected_len {
        return Err(RenderError::invalid_resource_desc(format!(
            "screenshot RGBA8 buffer length ({}) does not match {width}x{height}x4 ({expected_len})",
            rgba.len()
        )));
    }
    Ok(())
}

/// Deterministically encodes tightly-packed `RGBA8` pixels into a PNG byte stream.
///
/// Validates `1 <= width <= MAX_WEBP_DIMENSION`, `1 <= height <= MAX_WEBP_DIMENSION`, and
/// `rgba.len() == width * height * 4`.
pub fn encode_png_rgba8(width: u32, height: u32, rgba: &[u8]) -> RenderResult<Vec<u8>> {
    validate_rgba8_image(width, height, rgba)?;

    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Default);
        encoder.set_filter(png::FilterType::Sub);
        let mut writer = encoder.write_header().map_err(|err| {
            RenderError::invalid_resource_desc(format!("failed to write PNG header: {err}"))
        })?;
        writer.write_image_data(rgba).map_err(|err| {
            RenderError::invalid_resource_desc(format!("failed to encode PNG image data: {err}"))
        })?;
    }
    Ok(out)
}

/// LSB-first bitstream writer conforming to RFC 9649 §2.3 (`VP8L`).
struct BitWriter {
    acc: u64,
    bit_count: u32,
    bytes: Vec<u8>,
}

impl BitWriter {
    fn with_capacity(bytes_cap: usize) -> Self {
        Self {
            acc: 0,
            bit_count: 0,
            bytes: Vec::with_capacity(bytes_cap),
        }
    }

    #[inline]
    fn write_bits(&mut self, value: u32, num_bits: u32) {
        debug_assert!(num_bits <= 32);
        let mask = if num_bits == 32 {
            u64::from(u32::MAX)
        } else {
            (1_u64 << num_bits) - 1
        };
        self.acc |= (u64::from(value) & mask) << self.bit_count;
        self.bit_count += num_bits;
        while self.bit_count >= 8 {
            self.bytes.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bit_count -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bit_count > 0 {
            self.bytes.push((self.acc & 0xFF) as u8);
        }
        self.bytes
    }
}

#[derive(Copy, Clone)]
enum ChannelCodeMode {
    Simple1,
    Simple2 { sym0: u8 },
    Uniform8,
}

fn write_simple_1_symbol(bw: &mut BitWriter, sym: u8) {
    bw.write_bits(1, 1); // is_simple = 1
    bw.write_bits(0, 1); // num_symbols - 1 = 0 (1 symbol)
    if sym <= 1 {
        bw.write_bits(0, 1); // is_first_8bits = 0
        bw.write_bits(u32::from(sym), 1);
    } else {
        bw.write_bits(1, 1); // is_first_8bits = 1
        bw.write_bits(u32::from(sym), 8);
    }
}

fn write_simple_2_symbols(bw: &mut BitWriter, sym0: u8, sym1: u8) {
    bw.write_bits(1, 1); // is_simple = 1
    bw.write_bits(1, 1); // num_symbols - 1 = 1 (2 symbols)
    if sym0 <= 1 {
        bw.write_bits(0, 1); // is_first_8bits = 0
        bw.write_bits(u32::from(sym0), 1);
    } else {
        bw.write_bits(1, 1); // is_first_8bits = 1
        bw.write_bits(u32::from(sym0), 8);
    }
    bw.write_bits(u32::from(sym1), 8);
}

/// Writes an RFC 9649 §5.2.2.2 Normal Prefix Code assigning canonical 8-bit lengths to every
/// literal symbol `0..256` (and length `0` to `256..280` for the Green+length alphabet).
///
/// Uses `kCodeLengthCodeOrder = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, ...]`:
/// - index `1`  -> symbol `18` (repeat zero `11..=138` times)
/// - index `8`  -> symbol `16` (repeat previous non-zero length `3..=6` times)
/// - index `11` -> symbol `8`  (literal code length `8`)
fn write_uniform_8bit_normal_code(bw: &mut BitWriter, has_lz77_tail_24: bool) {
    bw.write_bits(0, 1); // is_simple = 0
    bw.write_bits(8, 4); // num_code_lengths = 8 + 4 = 12 (covers indices 0..12: 18, 16, and 8)

    if !has_lz77_tail_24 {
        // 256-symbol alphabet (Red, Blue, Alpha):
        //   sym 8  (idx 11): len 1 -> canonical code 0
        //   sym 16 (idx 8):  len 1 -> canonical code 1
        for idx in 0..12_u32 {
            let cl = u32::from(idx == 8 || idx == 11);
            bw.write_bits(cl, 3);
        }
        bw.write_bits(0, 1); // use_max_symbol = 0
        bw.write_bits(0, 1); // sym 8 -> 1 symbol of length 8
        for _ in 0..42 {
            bw.write_bits(1, 1); // sym 16
            bw.write_bits(3, 2); // repeat 3 + 3 = 6 times (42 * 6 = 252)
        }
        bw.write_bits(1, 1); // sym 16
        bw.write_bits(0, 2); // repeat 3 + 0 = 3 times (1 + 252 + 3 = 256)
    } else {
        // 280-symbol alphabet (Green + 24 unused LZ77 length symbols):
        //   sym 16 (idx 8):  len 1 -> canonical code 0   (LSB: 0, 1 bit)
        //   sym 8  (idx 11): len 2 -> canonical code 10  (LSB: 01 = 1, 2 bits)
        //   sym 18 (idx 1):  len 2 -> canonical code 11  (LSB: 11 = 3, 2 bits)
        for idx in 0..12_u32 {
            let cl = if idx == 8 {
                1
            } else if idx == 1 || idx == 11 {
                2
            } else {
                0
            };
            bw.write_bits(cl, 3);
        }
        bw.write_bits(0, 1); // use_max_symbol = 0
        bw.write_bits(1, 2); // sym 8 -> 1 symbol of length 8
        for _ in 0..42 {
            bw.write_bits(0, 1); // sym 16
            bw.write_bits(3, 2); // +6 (252)
        }
        bw.write_bits(0, 1); // sym 16
        bw.write_bits(0, 2); // +3 (256)
        bw.write_bits(3, 2); // sym 18: repeat zero (11 + 13 = 24 zeros -> 280 total)
        bw.write_bits(13, 7);
    }
}

fn collect_channel_symbols(rgba: &[u8], channel_offset: usize) -> (u16, u8, u8) {
    let mut present = [false; 256];
    for px in rgba.chunks_exact(4) {
        present[usize::from(px[channel_offset])] = true;
    }
    let mut count = 0_u16;
    let mut sym0 = 0_u8;
    let mut sym1 = 0_u8;
    for (val, &seen) in present.iter().enumerate() {
        if seen {
            if count == 0 {
                sym0 = val as u8;
            } else if count == 1 {
                sym1 = val as u8;
            }
            count += 1;
            if count > 2 {
                break;
            }
        }
    }
    (count, sym0, sym1)
}

/// Deterministically encodes tightly-packed `RGBA8` pixels into a minimal RFC 9649 compliant
/// lossless WebP (`RIFF`/`WEBP`/`VP8L`) byte stream using zero external crates and zero `unsafe`.
///
/// Uses literal-only canonical prefix codes (1- or 2-symbol Simple Prefix Codes for constant or
/// two-valued channels, uniform 8-bit Normal Prefix Codes for 3+ distinct channel values, and a
/// 1-symbol Simple Prefix Code `[0]` for the unused distance channel) with `RIFF` odd-chunk `0x00`
/// padding.
///
/// Validates `1 <= width <= MAX_WEBP_DIMENSION`, `1 <= height <= MAX_WEBP_DIMENSION`, and
/// `rgba.len() == width * height * 4`.
pub fn encode_webp_lossless_rgba8(width: u32, height: u32, rgba: &[u8]) -> RenderResult<Vec<u8>> {
    validate_rgba8_image(width, height, rgba)?;

    let alpha_is_used = u32::from(rgba.chunks_exact(4).any(|px| px[3] != 255));
    let mut bw = BitWriter::with_capacity(rgba.len().saturating_add(128));

    // RFC 9649 §3 VP8L header (40 bits = 5 bytes).
    bw.write_bits(0x2F, 8);
    bw.write_bits(width - 1, 14);
    bw.write_bits(height - 1, 14);
    bw.write_bits(alpha_is_used, 1);
    bw.write_bits(0, 3); // version_number = 0

    // RFC 9649 §4.1 & §4.2 stream flags: no transforms, no color cache, no meta-prefix.
    bw.write_bits(0, 1); // transforms = none
    bw.write_bits(0, 1); // color_cache = none
    bw.write_bits(0, 1); // meta_prefix = none

    // RFC 9649 §4.2 prefix code group order: Green(280), Red(256), Blue(256), Alpha(256), Distance(40).
    const CHANNEL_OFFSETS: [usize; 4] = [1, 0, 2, 3]; // G, R, B, A
    let mut modes = [ChannelCodeMode::Uniform8; 4];

    for (idx, &offset) in CHANNEL_OFFSETS.iter().enumerate() {
        let (distinct, sym0, sym1) = collect_channel_symbols(rgba, offset);
        let has_lz77_tail_24 = idx == 0;
        modes[idx] = match distinct {
            1 => {
                write_simple_1_symbol(&mut bw, sym0);
                ChannelCodeMode::Simple1
            }
            2 => {
                write_simple_2_symbols(&mut bw, sym0, sym1);
                ChannelCodeMode::Simple2 { sym0 }
            }
            _ => {
                write_uniform_8bit_normal_code(&mut bw, has_lz77_tail_24);
                ChannelCodeMode::Uniform8
            }
        };
    }

    // Distance channel (alphabet 40): 1-symbol simple code [0] = 0 bits per symbol.
    write_simple_1_symbol(&mut bw, 0);

    // Emit pixel literals in RFC 9649 §4.2 (G, R, B, A) order.
    for px in rgba.chunks_exact(4) {
        let vals = [px[1], px[0], px[2], px[3]];
        for (val, mode) in vals.into_iter().zip(modes) {
            match mode {
                ChannelCodeMode::Simple1 => {}
                ChannelCodeMode::Simple2 { sym0 } => {
                    bw.write_bits(u32::from(val != sym0), 1);
                }
                ChannelCodeMode::Uniform8 => {
                    // RFC 9649 §3.2: canonical Huffman codes are bit-reversed when written LSB-first.
                    bw.write_bits(u32::from(val.reverse_bits()), 8);
                }
            }
        }
    }

    let vp8l_payload = bw.finish();
    let vp8l_len_u32 = u32::try_from(vp8l_payload.len()).map_err(|_| {
        RenderError::invalid_resource_desc("VP8L payload size exceeded u32::MAX bytes")
    })?;
    let needs_pad = (vp8l_payload.len() & 1) == 1;
    let padded_vp8l_len = vp8l_len_u32
        .checked_add(u32::from(needs_pad))
        .ok_or_else(|| {
            RenderError::invalid_resource_desc("padded VP8L chunk size overflowed u32")
        })?;
    let riff_size = padded_vp8l_len.checked_add(12).ok_or_else(|| {
        RenderError::invalid_resource_desc("RIFF container payload size overflowed u32")
    })?;

    let mut out = Vec::with_capacity(vp8l_payload.len().saturating_add(21));
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(b"VP8L");
    out.extend_from_slice(&vp8l_len_u32.to_le_bytes());
    out.extend_from_slice(&vp8l_payload);
    if needs_pad {
        out.push(0x00);
    }
    Ok(out)
}

/// Encodes tightly-packed `RGBA8` pixels in the requested [`ScreenshotFormat`].
#[inline]
pub fn encode_rgba8(
    format: ScreenshotFormat,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> RenderResult<Vec<u8>> {
    match format {
        ScreenshotFormat::Png => encode_png_rgba8(width, height, rgba),
        ScreenshotFormat::Webp => encode_webp_lossless_rgba8(width, height, rgba),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RenderErrorCode;

    #[test]
    fn debug_view_and_screenshot_format_discriminants_and_strings() {
        assert_eq!(DebugView::default(), DebugView::Final);
        assert_eq!(DebugView::Final.as_u32(), 0);
        assert_eq!(DebugView::Albedo.as_u32(), 1);
        assert_eq!(DebugView::Normals.as_u32(), 2);
        assert_eq!(DebugView::Depth.as_u32(), 3);
        assert_eq!(DebugView::MotionVectors.as_u32(), 4);
        assert_eq!(DebugView::ReactiveMask.as_u32(), 5);
        assert_eq!(DebugView::GiProbes.as_u32(), 6);
        assert_eq!(DebugView::Overdraw.as_u32(), 7);

        assert_eq!(DebugView::Final.as_str(), "final");
        assert_eq!(DebugView::Albedo.as_str(), "albedo");
        assert_eq!(DebugView::Normals.as_str(), "normals");
        assert_eq!(DebugView::Depth.as_str(), "depth");
        assert_eq!(DebugView::MotionVectors.as_str(), "motion_vectors");
        assert_eq!(DebugView::ReactiveMask.as_str(), "reactive_mask");
        assert_eq!(DebugView::GiProbes.as_str(), "gi_probes");
        assert_eq!(DebugView::Overdraw.as_str(), "overdraw");

        assert!(!DebugView::Final.requires_prepass());
        assert!(!DebugView::Albedo.requires_prepass());
        assert!(!DebugView::Normals.requires_prepass());
        assert!(!DebugView::Depth.requires_prepass());
        assert!(DebugView::MotionVectors.requires_prepass());
        assert!(DebugView::ReactiveMask.requires_prepass());
        assert!(!DebugView::GiProbes.requires_prepass());
        assert!(!DebugView::Overdraw.requires_prepass());

        assert_eq!(ScreenshotFormat::default(), ScreenshotFormat::Png);
        assert_eq!(ScreenshotFormat::Png.as_str(), "png");
        assert_eq!(ScreenshotFormat::Png.mime_type(), "image/png");
        assert_eq!(ScreenshotFormat::Webp.as_str(), "webp");
        assert_eq!(ScreenshotFormat::Webp.mime_type(), "image/webp");
    }

    #[test]
    fn codecs_reject_invalid_dimensions_and_mismatched_buffer_lengths() {
        let valid_px = [10_u8, 20, 30, 255];

        for format in [ScreenshotFormat::Png, ScreenshotFormat::Webp] {
            for (w, h, buf) in [
                (0, 1, &[][..]),
                (1, 0, &[][..]),
                (MAX_WEBP_DIMENSION + 1, 1, &valid_px[..]),
                (1, MAX_WEBP_DIMENSION + 1, &valid_px[..]),
                (1, 1, &[1, 2, 3][..]),
                (1, 1, &[1, 2, 3, 4, 5][..]),
                (2, 2, &valid_px[..]),
            ] {
                let err = encode_rgba8(format, w, h, buf)
                    .expect_err("invalid screenshot input must fail");
                assert_eq!(
                    err.error_code(),
                    RenderErrorCode::ErrRenderInvalidResourceDesc
                );
            }
        }
    }

    #[test]
    fn encode_png_rgba8_is_deterministic_and_roundtrips_pixels() {
        let width = 3_u32;
        let height = 5_u32;
        let alphas = [0_u8, 64, 128, 255];
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for idx in 0..(width * height) {
            rgba.push(((idx * 17 + 13) & 0xFF) as u8);
            rgba.push(((idx * 37 + 5) & 0xFF) as u8);
            rgba.push(((idx * 73 + 201) & 0xFF) as u8);
            rgba.push(alphas[(idx as usize) % alphas.len()]);
        }

        let png_a = encode_rgba8(ScreenshotFormat::Png, width, height, &rgba).expect("encode PNG");
        let png_b = encode_png_rgba8(width, height, &rgba).expect("encode PNG repeat");
        assert_eq!(
            png_a, png_b,
            "PNG encoder must be byte-for-byte deterministic"
        );
        assert_eq!(&png_a[..8], b"\x89PNG\r\n\x1a\n");

        let decoder = png::Decoder::new(png_a.as_slice());
        let mut reader = decoder.read_info().expect("decode PNG header");
        let mut decoded = vec![0_u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut decoded).expect("decode PNG frame");
        assert_eq!(info.width, width);
        assert_eq!(info.height, height);
        assert_eq!(info.color_type, png::ColorType::Rgba);
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
        assert_eq!(&decoded[..info.buffer_size()], rgba.as_slice());
    }

    #[test]
    fn encode_webp_lossless_rgba8_matches_libwebp_verified_golden_vectors() {
        // Golden vector 1: 1x1 opaque `[200, 100, 50, 255]`
        // Verified against `libwebp 1.5.0` (`WebPGetFeatures` + `WebPDecodeRGBA`).
        const GOLDEN_1X1_OPAQUE: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x18, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4c, 0x0c, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x00, 0x28, 0x59, 0x91,
            0x2b, 0xd3, 0xff, 0x00,
        ];
        let enc_1x1_opaque =
            encode_rgba8(ScreenshotFormat::Webp, 1, 1, &[200, 100, 50, 255]).expect("1x1 opaque");
        assert_eq!(enc_1x1_opaque.as_slice(), GOLDEN_1X1_OPAQUE);
        assert_eq!(&enc_1x1_opaque[0..4], b"RIFF");
        assert_eq!(&enc_1x1_opaque[8..16], b"WEBPVP8L");
        assert_eq!(
            u32::from_le_bytes(enc_1x1_opaque[16..20].try_into().expect("u32")),
            12
        );

        // Golden vector 2: 1x1 alpha `[0, 11, 22, 33]` whose VP8L payload is 11 bytes (odd!),
        // verifying the trailing `RIFF` `0x00` pad byte and exact `RIFF` size (`4 + 8 + 11 + 1 = 24`).
        // Verified against `libwebp 1.5.0` (`WebPGetFeatures` + `WebPDecodeRGBA`).
        const GOLDEN_1X1_ALPHA_ODD_CHUNK: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x18, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4c, 0x0b, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x10, 0xe8, 0x42, 0xd4,
            0xa2, 0x21, 0x01, 0x00,
        ];
        let enc_odd =
            encode_webp_lossless_rgba8(1, 1, &[0, 11, 22, 33]).expect("1x1 alpha odd chunk");
        assert_eq!(enc_odd.as_slice(), GOLDEN_1X1_ALPHA_ODD_CHUNK);
        let vp8l_len = u32::from_le_bytes(enc_odd[16..20].try_into().expect("u32"));
        let riff_len = u32::from_le_bytes(enc_odd[4..8].try_into().expect("u32"));
        assert_eq!(vp8l_len, 11);
        assert_eq!(riff_len, 24);
        assert_eq!(enc_odd.len(), 32);
        assert_eq!(*enc_odd.last().expect("pad byte"), 0x00);

        // Golden vector 3: 1x1 alpha `[0, 1, 2, 128]` (even VP8L length = 10, no trailing pad).
        // Verified against `libwebp 1.5.0` (`WebPGetFeatures` + `WebPDecodeRGBA`).
        const GOLDEN_1X1_ALPHA_EVEN_CHUNK: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x16, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4c, 0x0a, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x10, 0xc8, 0xa8, 0x40,
            0x01, 0x03,
        ];
        let enc_even = encode_webp_lossless_rgba8(1, 1, &[0, 1, 2, 128]).expect("1x1 alpha even");
        assert_eq!(enc_even.as_slice(), GOLDEN_1X1_ALPHA_EVEN_CHUNK);

        // Golden vector 4: 2x1 exercising 2-symbol Simple Prefix Codes across all 4 channels.
        // Verified against `libwebp 1.5.0` (`WebPGetFeatures` + `WebPDecodeRGBA`).
        const GOLDEN_2X1_TWO_SYM: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4c, 0x0e, 0x00, 0x00, 0x00, 0x2f, 0x01, 0x00, 0x00, 0x10, 0x58, 0x81, 0x09,
            0x38, 0x19, 0xf2, 0xfc, 0x07, 0x3c,
        ];
        let enc_2x1 = encode_webp_lossless_rgba8(2, 1, &[0, 1, 100, 0, 1, 2, 200, 255])
            .expect("2x1 two-symbol");
        assert_eq!(enc_2x1.as_slice(), GOLDEN_2X1_TWO_SYM);

        // Golden vector 5: 3x5 odd dimensions with distinct R/G/B and alpha in {0, 64, 128, 255}
        // exercising Normal Prefix Codes (280-symbol Green + 256-symbol R/B/A) and LSB bit reversal.
        // Verified against `libwebp 1.5.0` (`WebPGetFeatures` + `WebPDecodeRGBA`).
        const GOLDEN_3X5_ODD_ALPHA: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0xa6, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4c, 0x9a, 0x00, 0x00, 0x00, 0x2f, 0x02, 0x00, 0x01, 0x10, 0x80, 0x10, 0x00,
            0x00, 0x01, 0x24, 0xdb, 0xb6, 0x6d, 0xdb, 0xb6, 0x6d, 0xdb, 0xb6, 0x6d, 0xdb, 0xb6,
            0x6d, 0xdb, 0xb6, 0x6d, 0x1b, 0x37, 0x20, 0x00, 0x00, 0x40, 0x80, 0xf0, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x07,
            0x02, 0x00, 0x00, 0x04, 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, 0x20, 0x00, 0x00, 0x40, 0x80, 0xf0, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0x27, 0x40, 0x61, 0x27, 0x01, 0xa8, 0xf0, 0x90, 0x04, 0xe4, 0xe9, 0xb5, 0x03, 0x5c,
            0x04, 0x4a, 0xfe, 0x33, 0x15, 0x6f, 0x01, 0xfa, 0x8c, 0xd8, 0x04, 0x8e, 0x9d, 0xfd,
            0x03, 0x20, 0x42, 0x26, 0xfe, 0x69, 0x53, 0x11, 0x01, 0x94, 0xca, 0xb4, 0x04, 0xdc,
            0xdb, 0x8b, 0x03, 0x72, 0x26, 0x6e, 0xfe, 0x07, 0x37, 0x59, 0x01, 0xce, 0xae, 0xfc,
            0x04, 0xa0, 0xbf, 0xc7, 0x03, 0x00,
        ];
        let alphas = [0_u8, 64, 128, 255];
        let mut px_3x5 = Vec::with_capacity(3 * 5 * 4);
        for idx in 0..15_u32 {
            px_3x5.push(((idx * 17 + 13) & 0xFF) as u8);
            px_3x5.push(((idx * 37 + 5) & 0xFF) as u8);
            px_3x5.push(((idx * 73 + 201) & 0xFF) as u8);
            px_3x5.push(alphas[(idx as usize) % 4]);
        }
        let enc_3x5 = encode_webp_lossless_rgba8(3, 5, &px_3x5).expect("3x5 odd alpha");
        assert_eq!(enc_3x5.as_slice(), GOLDEN_3X5_ODD_ALPHA);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_non_aligned_333x217_readback_unpacks_256b_stride_and_encodes_png_and_webp() {
        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };

        let width = 333_u32;
        let height = 217_u32;
        assert_ne!(
            (width * 4) % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT,
            0,
            "333x217 must exercise non-256-aligned row pitch"
        );

        let target =
            crate::rhi::OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
                .expect("create 333x217 OffscreenTarget");
        assert_eq!(target.padded_bytes_per_row(), 1536); // ceil(1332 / 256) * 256 = 1536

        // Upload a deterministic row- and column-unique RGBA8 pattern directly into the GPU texture
        // so any 256-byte row-pitch drift on row >= 1 fails immediately on exact byte equality.
        let mut expected = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let r = ((x * 5 + y * 3) & 0xFF) as u8;
                let g = ((y * 7 + 19) & 0xFF) as u8;
                let b = (((x ^ y) * 11 + 41) & 0xFF) as u8;
                let a = if (x + y) % 17 == 0 { 128 } else { 255 };
                expected.extend_from_slice(&[r, g, b, a]);
            }
        }

        dev.queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: target.texture(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &expected,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let pixels = target.readback_rgba8(&dev).expect("readback 333x217 RGBA8");
        assert_eq!(pixels.len(), (width * height * 4) as usize);
        assert_eq!(
            pixels, expected,
            "333x217 readback must preserve exact per-row/per-pixel bytes with zero stride drift"
        );

        // Verify both PNG and WebP encode cleanly and PNG decodes back identically.
        let png_bytes = encode_rgba8(ScreenshotFormat::Png, width, height, &pixels)
            .expect("encode 333x217 PNG");
        let decoder = png::Decoder::new(png_bytes.as_slice());
        let mut reader = decoder.read_info().expect("read 333x217 PNG info");
        let mut decoded_png = vec![0_u8; reader.output_buffer_size()];
        let info = reader
            .next_frame(&mut decoded_png)
            .expect("decode 333x217 PNG");
        assert_eq!(info.width, width);
        assert_eq!(info.height, height);
        assert_eq!(&decoded_png[..info.buffer_size()], expected.as_slice());

        let webp_bytes = encode_rgba8(ScreenshotFormat::Webp, width, height, &pixels)
            .expect("encode 333x217 WebP");
        assert_eq!(&webp_bytes[0..4], b"RIFF");
        assert_eq!(&webp_bytes[8..16], b"WEBPVP8L");
        assert_eq!(webp_bytes[20], 0x2F);
        let riff_size = u32::from_le_bytes(webp_bytes[4..8].try_into().expect("riff u32"));
        assert_eq!(riff_size as usize + 8, webp_bytes.len());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn lavapipe_debug_views_isolate_black_clear_pregate_sprites_and_match_unorm_and_srgb() {
        use tethys_assets::{
            CookedMesh, CookedMeshLod, CookedSubmesh, CookedVertex, TextureColorSpace,
        };
        use tethys_core::math::{Mat4, Vec3};
        use tethys_ecs::World;
        use tethys_sim::{GlobalTransform3D, PhysicsPlane, Transform3D, WorldProfile};

        use crate::pipeline::ForwardPlusPipeline;
        use crate::presentation::{
            AlphaMode, BillboardMode, DirectionalLight, PresentationAuxInputs,
            PresentationExtractor, RenderEnvironment, RenderMaterial, SpriteCardInstance,
        };
        use crate::rhi::OffscreenTarget;
        use crate::scene::{GpuResourceRegistry, RenderCamera};

        let Some((_lavapipe_guard, dev)) = crate::rhi::device::acquire_lavapipe_test_device()
        else {
            return;
        };
        dev.device().push_error_scope(wgpu::ErrorFilter::Validation);

        let width = 64_u32;
        let height = 64_u32;

        // Build a 1x1 front-facing quad facing +Z at local z=0.
        let make_v = |x: f32, y: f32, u: f32, v: f32| CookedVertex {
            pos: [x, y, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [u, v],
            joints: None,
            weights: None,
        };
        let cooked_quad = CookedMesh {
            lods: vec![CookedMeshLod {
                level: 0,
                vertices: vec![
                    make_v(-0.5, -0.5, 0.0, 1.0),
                    make_v(0.5, -0.5, 1.0, 1.0),
                    make_v(0.5, 0.5, 1.0, 0.0),
                    make_v(-0.5, 0.5, 0.0, 0.0),
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
                submeshes: vec![CookedSubmesh {
                    material: "default".to_owned(),
                    first_index: 0,
                    index_count: 6,
                }],
            }],
            materials: vec!["default".to_owned()],
            bounds_min: [-0.5, -0.5, 0.0],
            bounds_max: [0.5, 0.5, 0.0],
        };

        let mut registry = GpuResourceRegistry::new(dev.device(), dev.queue());
        let quad_mesh = registry
            .upload_mesh(dev.device(), dev.queue(), "debug-view-quad", &cooked_quad)
            .expect("upload quad mesh");

        // Green albedo material with bright blue emissive so Final != Albedo unmistakably.
        let mesh_mat = registry
            .register_material(RenderMaterial {
                albedo_color: [0.0, 1.0, 0.0, 1.0],
                emissive_color: [0.0, 0.0, 3.0],
                ..RenderMaterial::default()
            })
            .expect("register mesh material");

        // 4x4 sprite texture: inner 2x2 is opaque pure red `[255, 0, 0, 255]`, outer ring is fully
        // transparent `[255, 255, 0, 0]` to test the alpha-cutout pre-gate in Blend & Mask modes!
        let mut sprite_rgba = vec![0_u8; 4 * 4 * 4];
        for y in 0..4_usize {
            for x in 0..4_usize {
                let off = (y * 4 + x) * 4;
                if (1..=2).contains(&x) && (1..=2).contains(&y) {
                    sprite_rgba[off..off + 4].copy_from_slice(&[255, 0, 0, 255]);
                } else {
                    sprite_rgba[off..off + 4].copy_from_slice(&[255, 255, 0, 0]);
                }
            }
        }
        let sprite_tex = registry
            .upload_rgba8_texture(
                dev.device(),
                dev.queue(),
                "debug-view-sprite-tex",
                4,
                4,
                &sprite_rgba,
                TextureColorSpace::Srgb,
                tethys_assets::TextureFilter::Nearest,
            )
            .expect("upload sprite texture");

        // Build a standalone `tethys_ecs::World` (proving `extract_from_world` works end-to-end!).
        let mut world = World::new();
        world
            .register_component::<Transform3D>()
            .expect("register Transform3D");
        world
            .register_component::<GlobalTransform3D>()
            .expect("register GlobalTransform3D");
        let e_mesh = world.spawn_named("far_mesh").expect("spawn mesh entity");
        let mesh_tf = Transform3D::from_translation(Vec3::new(-1.0, 0.0, -5.0));
        world.insert(e_mesh, mesh_tf).expect("insert tf");
        world
            .insert(e_mesh, GlobalTransform3D::from_mat4(mesh_tf.to_mat4()))
            .expect("insert global tf");

        let camera = RenderCamera {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, -5.0],
            up: [0.0, 1.0, 0.0],
            near: 1.0,
            far: 11.0,
            ..RenderCamera::default()
        };

        let mut base_aux = PresentationAuxInputs {
            camera,
            // Bright cyan clear color so black clear override in debug views is unmistakable!
            environment: RenderEnvironment {
                ambient_color: [0.8, 0.8, 0.8],
                ambient_intensity: 0.5,
                clear_color: [0.0, 0.5, 0.8, 1.0],
            },
            directional_light: Some(DirectionalLight {
                direction: [0.0, 0.0, -1.0],
                color: [1.0, 1.0, 1.0],
                intensity: 1.5,
                cast_shadows: false,
                ..DirectionalLight::default()
            }),
            // Near alpha-blended sprite on the right side (+1.0, 0.0, -3.0) with transparent border.
            sprite_cards: vec![SpriteCardInstance {
                sort_id: 1,
                world_transform: GlobalTransform3D::from_mat4(Mat4::from_translation(Vec3::new(
                    1.0, 0.0, -3.0,
                ))),
                size: [1.6, 1.6],
                pivot: [0.5, 0.5],
                albedo_texture: sprite_tex,
                alpha_mode: AlphaMode::Blend,
                billboard: BillboardMode::None,
                pixel_perfect: true,
                cast_shadows: false,
                receive_shadows: false,
                lit: false, // Unlit sprite must STILL output Normals & Depth in debug views!
                ..SpriteCardInstance::default()
            }],
            ..PresentationAuxInputs::default()
        };
        base_aux.mesh_handles.insert(e_mesh, quad_mesh);
        base_aux.material_handles.insert(e_mesh, mesh_mat);

        let mut pipeline =
            ForwardPlusPipeline::new(&dev, wgpu::TextureFormat::Rgba8Unorm).expect("pipeline");
        let target_unorm =
            OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8Unorm)
                .expect("unorm target");
        let target_srgb =
            OffscreenTarget::new(&dev, width, height, wgpu::TextureFormat::Rgba8UnormSrgb)
                .expect("srgb target");

        let pixel_at = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
            let off = ((y * width + x) * 4) as usize;
            [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
        };

        let mut render_view = |view: DebugView, target: &OffscreenTarget| -> Vec<u8> {
            let mut aux = base_aux.clone();
            aux.debug_view = view;
            let mut extractor = PresentationExtractor::new();
            let frame = extractor
                .extract_from_world(
                    &world,
                    1,
                    WorldProfile::Full3D,
                    PhysicsPlane::XZ,
                    None,
                    1.0,
                    &aux,
                )
                .expect("extract_from_world");
            assert_eq!(frame.debug_view, view);
            pipeline
                .render_offscreen(&dev, &registry, &frame, target)
                .expect("render debug view");
            target.readback_rgba8(&dev).expect("readback")
        };

        // 1. Final view keeps the non-black cyan background clear color.
        let final_px = render_view(DebugView::Final, &target_unorm);
        let bg_final = pixel_at(&final_px, 2, 2);
        assert!(
            bg_final[2] > 150,
            "Final view must preserve environment clear_color, got {bg_final:?}"
        );

        // 2. Albedo view: black background, pure unlit green on mesh, pure red on sprite center,
        //    and black on transparent sprite border!
        let albedo_unorm = render_view(DebugView::Albedo, &target_unorm);
        assert_eq!(
            pixel_at(&albedo_unorm, 2, 2),
            [0, 0, 0, 255],
            "Albedo background must be isolated black"
        );
        // Mesh center is left of center (~x=21, y=32); find green mesh pixel & red sprite pixel.
        let mesh_px = pixel_at(&albedo_unorm, 20, 32);
        assert!(
            mesh_px[1] > 240 && mesh_px[0] < 5 && mesh_px[2] < 5,
            "Albedo mesh must show pure unlit green (no blue emissive), got {mesh_px:?}"
        );
        let sprite_center_albedo = pixel_at(&albedo_unorm, 51, 32);
        assert!(
            sprite_center_albedo[0] > 240 && sprite_center_albedo[1] < 5,
            "Albedo sprite center must show pure red, got {sprite_center_albedo:?}"
        );

        // 3. Normals view on BOTH Rgba8Unorm and Rgba8UnormSrgb:
        //    - Background = exact [0, 0, 0, 255]
        //    - Transparent sprite corner pixel (e.g. inside sprite quad bounds but alpha==0)
        //      must be discarded and read exact [0, 0, 0, 255]!
        //    - Mesh & unlit sprite centers face +Z -> normal (0, 0, 1) -> RGB (128, 128, 255)!
        let normals_unorm = render_view(DebugView::Normals, &target_unorm);
        let normals_srgb = render_view(DebugView::Normals, &target_srgb);
        assert_eq!(pixel_at(&normals_unorm, 2, 2), [0, 0, 0, 255]);
        assert_eq!(pixel_at(&normals_srgb, 2, 2), [0, 0, 0, 255]);
        // Sprite quad spans roughly x=39..63, y=15..49; top-left corner of sprite quad (~x=41, y=18)
        // is inside the quad's transparent outer ring (alpha == 0) and MUST be discarded!
        assert_eq!(
            pixel_at(&normals_unorm, 41, 18),
            [0, 0, 0, 255],
            "transparent sprite border texel must be discarded in Normals view"
        );
        let mesh_nrm_u = pixel_at(&normals_unorm, 20, 32);
        let mesh_nrm_s = pixel_at(&normals_srgb, 20, 32);
        assert!(
            (i32::from(mesh_nrm_u[0]) - 128).abs() <= 2
                && (i32::from(mesh_nrm_u[1]) - 128).abs() <= 2
                && mesh_nrm_u[2] >= 253,
            "Normals mesh (+Z) expected ~(128,128,255), got {mesh_nrm_u:?}"
        );
        for c in 0..3 {
            assert!(
                (i32::from(mesh_nrm_u[c]) - i32::from(mesh_nrm_s[c])).abs() <= 1,
                "Normals must match between Rgba8Unorm ({mesh_nrm_u:?}) and Rgba8UnormSrgb ({mesh_nrm_s:?})"
            );
        }
        let sprite_nrm_u = pixel_at(&normals_unorm, 51, 32);
        assert!(
            (i32::from(sprite_nrm_u[0]) - 128).abs() <= 2
                && (i32::from(sprite_nrm_u[1]) - 128).abs() <= 2
                && sprite_nrm_u[2] >= 253,
            "Unlit sprite center (+Z) must still render Normals ~(128,128,255), got {sprite_nrm_u:?}"
        );

        // 4. Depth view on BOTH Rgba8Unorm and Rgba8UnormSrgb:
        //    near = 1.0, far = 11.0 (span = 10.0)
        //    - Background = exact [0, 0, 0, 255]
        //    - Transparent sprite corner = exact [0, 0, 0, 255]
        //    - Mesh at z = -5.0 -> view_depth = 5.0 -> t = 0.4 -> vis = 0.6 -> ~153
        //    - Unlit sprite at z = -3.0 -> view_depth = 3.0 -> t = 0.2 -> vis = 0.8 -> ~204
        let depth_unorm = render_view(DebugView::Depth, &target_unorm);
        let depth_srgb = render_view(DebugView::Depth, &target_srgb);
        assert_eq!(pixel_at(&depth_unorm, 2, 2), [0, 0, 0, 255]);
        assert_eq!(pixel_at(&depth_srgb, 2, 2), [0, 0, 0, 255]);
        assert_eq!(
            pixel_at(&depth_unorm, 41, 18),
            [0, 0, 0, 255],
            "transparent sprite border texel must be discarded in Depth view"
        );
        let mesh_depth_u = pixel_at(&depth_unorm, 20, 32);
        let mesh_depth_s = pixel_at(&depth_srgb, 20, 32);
        let sprite_depth_u = pixel_at(&depth_unorm, 51, 32);
        let sprite_depth_s = pixel_at(&depth_srgb, 51, 32);
        assert!(
            (i32::from(mesh_depth_u[0]) - 153).abs() <= 3
                && mesh_depth_u[0] == mesh_depth_u[1]
                && mesh_depth_u[1] == mesh_depth_u[2],
            "Depth mesh at z=-5 (vis=0.6) expected ~153 gray, got {mesh_depth_u:?}"
        );
        assert!(
            (i32::from(sprite_depth_u[0]) - 204).abs() <= 3
                && sprite_depth_u[0] == sprite_depth_u[1]
                && sprite_depth_u[1] == sprite_depth_u[2],
            "Depth unlit sprite at z=-3 (vis=0.8) expected ~204 gray, got {sprite_depth_u:?}"
        );
        assert!(
            sprite_depth_u[0] > mesh_depth_u[0],
            "nearer sprite ({sprite_depth_u:?}) must be brighter than farther mesh ({mesh_depth_u:?})"
        );
        for c in 0..3 {
            assert!(
                (i32::from(mesh_depth_u[c]) - i32::from(mesh_depth_s[c])).abs() <= 1
                    && (i32::from(sprite_depth_u[c]) - i32::from(sprite_depth_s[c])).abs() <= 1,
                "Depth must match between Unorm and Srgb targets"
            );
        }

        let validation_err = pollster::block_on(dev.device().pop_error_scope());
        assert!(
            validation_err.is_none(),
            "unexpected wgpu validation error during DebugView Lavapipe test: {validation_err:?}"
        );
    }
}
