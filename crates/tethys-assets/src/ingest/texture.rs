//! Bounded PNG / KTX 2.0 texture ingestion, automatic color-space detection, sRGB-aware box
//! mipmap generation, and pure-Rust KTX 2.0 encoding (`supercompressionScheme = 0` for fast
//! preview, `supercompressionScheme = 2` Zstd for final cook).

use std::io::{Cursor, Read};

use crate::cooked::{
    KTX2_IDENTIFIER, KTX2_SUPERCOMPRESSION_NONE, KTX2_SUPERCOMPRESSION_ZSTD, Ktx2HeaderSummary,
    MAX_COOKED_BYTES,
};
use crate::error::{AssetError, AssetResult};
use crate::ingest::{CookedAssetArtifacts, IngestContext, IngestFormatResult};
use crate::manifest::{AssetKind, AssetManifest, CookQuality, TextureManifest};
use crate::options::{TextureColorSpace, TextureFilter};

/// Hard upper bound (`64 MiB`) on decompressed bytes across streaming texture decoders.
pub const MAX_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

/// Maximum permitted texture width or height in pixels (`8192`).
pub const MAX_TEXTURE_DIM: u32 = 8192;

/// Maximum permitted uncompressed RGBA8 base-level footprint (`64 MiB`).
pub const MAX_TEXTURE_RGBA_BYTES: usize = 64 * 1024 * 1024;

/// Vulkan `VK_FORMAT_R8G8B8A8_UNORM` format code (`37`) for linear KTX 2.0 textures.
pub const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;

/// Vulkan `VK_FORMAT_R8G8B8A8_SRGB` format code (`43`) for sRGB KTX 2.0 textures.
pub const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;

/// Deterministic single-threaded Zstandard compression level used for final KTX 2.0 cooking.
pub const KTX2_ZSTD_LEVEL: i32 = 3;

/// Token names on normalized asset path stems that imply linear data channels.
const LINEAR_STEM_TOKENS: &[&str] = &[
    "normal",
    "normals",
    "nrm",
    "rough",
    "roughness",
    "metal",
    "metallic",
    "metalness",
    "ao",
    "orm",
    "mask",
    "height",
];

/// Automatically detects [`TextureColorSpace`] from a normalized workspace-relative asset path.
///
/// Inspects identifier tokens in the filename stem (`normal`, `nrm`, `rough`, `roughness`,
/// `metal`, `metallic`, `metalness`, `ao`, `orm`, `mask`, `height` -> [`TextureColorSpace::Linear`];
/// otherwise [`TextureColorSpace::Srgb`]).
pub fn detect_color_space_from_path(asset_path: &str) -> TextureColorSpace {
    let file_name = asset_path.rsplit('/').next().unwrap_or(asset_path);
    let stem = file_name
        .rsplit_once('.')
        .map_or(file_name, |(prefix, _)| prefix);

    for token in split_stem_tokens(stem) {
        if LINEAR_STEM_TOKENS.contains(&token.as_str()) {
            return TextureColorSpace::Linear;
        }
    }
    TextureColorSpace::Srgb
}

/// Splits a filename stem into lowercase ASCII alphanumeric tokens (splitting on punctuation and
/// camelCase boundaries so both `brick_normal` and `brickNormal` yield `["brick", "normal"]`).
fn split_stem_tokens(stem: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut prev_lower = false;

    for ch in stem.chars() {
        if !ch.is_ascii_alphanumeric() {
            if !current.is_empty() {
                tokens.push(core::mem::take(&mut current));
            }
            prev_lower = false;
            continue;
        }
        if ch.is_ascii_uppercase() && prev_lower && !current.is_empty() {
            tokens.push(core::mem::take(&mut current));
        }
        current.push(ch.to_ascii_lowercase());
        prev_lower = ch.is_ascii_lowercase();
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Quarantines, validates bounds, generates mipmaps, and cooks a `.png` or `.ktx2` texture into a
/// spec-valid KTX 2.0 container.
pub fn ingest_texture(ctx: &IngestContext, raw_bytes: &[u8]) -> AssetResult<IngestFormatResult> {
    if raw_bytes.len() > MAX_DECOMPRESSED_BYTES {
        return Err(AssetError::memory_limit(
            "texture source file",
            raw_bytes.len() as u64,
            MAX_DECOMPRESSED_BYTES as u64,
        ));
    }

    let lower = ctx.asset_id.to_ascii_lowercase();
    if lower.ends_with(".ktx2") {
        ingest_ktx2_passthrough(ctx, raw_bytes)
    } else if lower.ends_with(".png") {
        ingest_png(ctx, raw_bytes)
    } else {
        Err(AssetError::unsupported_format(
            &ctx.asset_id,
            "texture ingestion supports .png and .ktx2",
        ))
    }
}

/// Validates and passes through an existing KTX 2.0 container while checking header dimensions,
/// level index offsets, and bounded Zstd decompression limits.
fn ingest_ktx2_passthrough(
    ctx: &IngestContext,
    raw_bytes: &[u8],
) -> AssetResult<IngestFormatResult> {
    let header = Ktx2HeaderSummary::parse_bytes(raw_bytes)?;
    validate_texture_dimensions("ktx2", header.pixel_width, header.pixel_height)?;
    validate_ktx2_levels_and_zstd(raw_bytes, &header)?;

    let color_space = ctx.options.color_space.unwrap_or_else(|| {
        if header.vk_format == VK_FORMAT_R8G8B8A8_SRGB {
            TextureColorSpace::Srgb
        } else if header.vk_format == VK_FORMAT_R8G8B8A8_UNORM {
            TextureColorSpace::Linear
        } else {
            detect_color_space_from_path(&ctx.asset_id)
        }
    });
    let filter = ctx.options.filter.unwrap_or(TextureFilter::Linear);

    let cook_quality = CookQuality::Final;
    let cooked_rel = cooked_path_for_tier(ctx, cook_quality, "texture.ktx2");
    let mut cooked_artifacts = std::collections::BTreeMap::new();
    cooked_artifacts.insert("texture".to_owned(), cooked_rel);

    let manifest = AssetManifest {
        asset_id: ctx.asset_id.clone(),
        content_hash: ctx.content_hash.clone(),
        kind: AssetKind::Texture,
        cook_quality,
        bounds_m: None,
        pivot: None,
        lods: Vec::new(),
        collider: None,
        materials: Vec::new(),
        skeleton: None,
        animations: Vec::new(),
        sprite: None,
        texture: Some(TextureManifest {
            width: header.pixel_width,
            height: header.pixel_height,
            color_space,
            filter,
            mip_levels: header.level_count,
            supercompression: header.supercompression_label().to_owned(),
        }),
        audio: None,
        cooked_artifacts,
        warnings: Vec::new(),
    };
    manifest.validate()?;

    let artifacts = CookedAssetArtifacts {
        texture_ktx2: Some(raw_bytes.to_vec()),
        ..CookedAssetArtifacts::default()
    };

    Ok(IngestFormatResult {
        manifest,
        artifacts,
        dependency_paths: Vec::new(),
    })
}

/// Decodes a bounded `.png` stream to RGBA8, generates mipmaps if enabled, and encodes to KTX 2.0.
fn ingest_png(ctx: &IngestContext, raw_bytes: &[u8]) -> AssetResult<IngestFormatResult> {
    let (width, height, rgba) = decode_png_rgba8(raw_bytes)?;
    let color_space = ctx
        .options
        .color_space
        .unwrap_or_else(|| detect_color_space_from_path(&ctx.asset_id));
    let filter = ctx.options.filter.unwrap_or(TextureFilter::Linear);
    let generate_mipmaps = filter != TextureFilter::Nearest;

    let (ktx2_bytes, mip_levels) = encode_rgba_to_ktx2(
        width,
        height,
        &rgba,
        color_space,
        generate_mipmaps,
        ctx.options.fast_preview,
    )?;
    let parsed = Ktx2HeaderSummary::parse_bytes(&ktx2_bytes)?;

    let cook_quality = ctx.cook_quality();
    let cooked_rel = ctx.cooked_relative_path("texture.ktx2");
    let mut cooked_artifacts = std::collections::BTreeMap::new();
    cooked_artifacts.insert("texture".to_owned(), cooked_rel);

    let manifest = AssetManifest {
        asset_id: ctx.asset_id.clone(),
        content_hash: ctx.content_hash.clone(),
        kind: AssetKind::Texture,
        cook_quality,
        bounds_m: None,
        pivot: None,
        lods: Vec::new(),
        collider: None,
        materials: Vec::new(),
        skeleton: None,
        animations: Vec::new(),
        sprite: None,
        texture: Some(TextureManifest {
            width,
            height,
            color_space,
            filter,
            mip_levels,
            supercompression: parsed.supercompression_label().to_owned(),
        }),
        audio: None,
        cooked_artifacts,
        warnings: Vec::new(),
    };
    manifest.validate()?;

    let artifacts = CookedAssetArtifacts {
        texture_ktx2: Some(ktx2_bytes),
        ..CookedAssetArtifacts::default()
    };

    Ok(IngestFormatResult {
        manifest,
        artifacts,
        dependency_paths: Vec::new(),
    })
}

/// Validates texture dimensions and RGBA8 memory footprint before allocation.
pub(crate) fn validate_texture_dimensions(
    context: &str,
    width: u32,
    height: u32,
) -> AssetResult<usize> {
    if width == 0 || height == 0 {
        return Err(AssetError::parse(
            context,
            format!("invalid zero texture dimensions {width}x{height}"),
        ));
    }
    if width > MAX_TEXTURE_DIM || height > MAX_TEXTURE_DIM {
        let est = u64::from(width)
            .saturating_mul(u64::from(height))
            .saturating_mul(4);
        return Err(AssetError::memory_limit(
            format!("{context} dimensions {width}x{height} exceed {MAX_TEXTURE_DIM}px cap"),
            est,
            MAX_TEXTURE_RGBA_BYTES as u64,
        ));
    }
    let rgba_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            AssetError::memory_limit(
                format!("{context} RGBA8 byte size overflow"),
                u64::MAX,
                MAX_TEXTURE_RGBA_BYTES as u64,
            )
        })?;
    if rgba_bytes > MAX_TEXTURE_RGBA_BYTES as u64 {
        return Err(AssetError::memory_limit(
            format!("{context} RGBA8 pixel buffer ({width}x{height})"),
            rgba_bytes,
            MAX_TEXTURE_RGBA_BYTES as u64,
        ));
    }
    Ok(rgba_bytes as usize)
}

/// Decodes a PNG byte slice into `(width, height, rgba8)` with strict pre-allocation dimension and
/// streaming decompression bounds.
fn decode_png_rgba8(raw_bytes: &[u8]) -> AssetResult<(u32, u32, Vec<u8>)> {
    let bounded_reader = Cursor::new(raw_bytes).take((MAX_DECOMPRESSED_BYTES as u64) + 1);
    let mut decoder = png::Decoder::new_with_limits(
        bounded_reader,
        png::Limits {
            bytes: MAX_DECOMPRESSED_BYTES,
        },
    );
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);

    let mut reader = decoder.read_info().map_err(map_png_err)?;
    let info = reader.info();
    let width = info.width;
    let height = info.height;
    let rgba_len = validate_texture_dimensions("png", width, height)?;

    let out_buf_size = reader.output_buffer_size();
    if out_buf_size > MAX_DECOMPRESSED_BYTES {
        return Err(AssetError::memory_limit(
            "png decoded frame buffer",
            out_buf_size as u64,
            MAX_DECOMPRESSED_BYTES as u64,
        ));
    }

    let mut buf = vec![0u8; out_buf_size];
    let frame_info = reader.next_frame(&mut buf).map_err(map_png_err)?;
    let frame_bytes = &buf[..frame_info.buffer_size()];
    let pixel_count = (width as usize) * (height as usize);

    let rgba = match frame_info.color_type {
        png::ColorType::Rgba => {
            if frame_bytes.len() < rgba_len {
                return Err(AssetError::parse("png", "truncated RGBA pixel buffer"));
            }
            frame_bytes[..rgba_len].to_vec()
        }
        png::ColorType::Rgb => {
            let expected = pixel_count * 3;
            if frame_bytes.len() < expected {
                return Err(AssetError::parse("png", "truncated RGB pixel buffer"));
            }
            let mut out = Vec::with_capacity(rgba_len);
            for chunk in frame_bytes[..expected].chunks_exact(3) {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let expected = pixel_count * 2;
            if frame_bytes.len() < expected {
                return Err(AssetError::parse(
                    "png",
                    "truncated GrayscaleAlpha pixel buffer",
                ));
            }
            let mut out = Vec::with_capacity(rgba_len);
            for chunk in frame_bytes[..expected].chunks_exact(2) {
                out.extend_from_slice(&[chunk[0], chunk[0], chunk[0], chunk[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            if frame_bytes.len() < pixel_count {
                return Err(AssetError::parse("png", "truncated Grayscale pixel buffer"));
            }
            let mut out = Vec::with_capacity(rgba_len);
            for &g in &frame_bytes[..pixel_count] {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::Indexed => {
            return Err(AssetError::parse(
                "png",
                "indexed PNG failed to expand via EXPAND transformation",
            ));
        }
    };

    Ok((width, height, rgba))
}

fn map_png_err(err: png::DecodingError) -> AssetError {
    match err {
        png::DecodingError::LimitsExceeded => AssetError::memory_limit(
            "png stream",
            (MAX_DECOMPRESSED_BYTES as u64) + 1,
            MAX_DECOMPRESSED_BYTES as u64,
        ),
        other => AssetError::parse("png", other.to_string()),
    }
}

/// Validates every KTX 2.0 level index entry and bounds-checks Zstd supercompressed mip payloads
/// using a streaming [`Read::take`] decompression cap so KTX2 Zstd bombs fail cleanly with
/// `ERR_ASSET_MEMORY_LIMIT`.
fn validate_ktx2_levels_and_zstd(raw_bytes: &[u8], header: &Ktx2HeaderSummary) -> AssetResult<()> {
    let level_count = header.level_count as usize;
    let level_index_end = Ktx2HeaderSummary::HEADER_SIZE
        .checked_add(level_count.saturating_mul(24))
        .ok_or_else(|| AssetError::corrupt_cooked("KTX2", "level index offset overflow"))?;
    if raw_bytes.len() < level_index_end {
        return Err(AssetError::corrupt_cooked(
            "KTX2",
            format!(
                "buffer ({} bytes) truncated before KTX2 level index end ({level_index_end})",
                raw_bytes.len()
            ),
        ));
    }

    let mut scratch = [0u8; 8192];
    for level in 0..level_count {
        let base = Ktx2HeaderSummary::HEADER_SIZE + level * 24;
        let byte_offset = read_u64_le(raw_bytes, base);
        let byte_length = read_u64_le(raw_bytes, base + 8);
        let uncompressed_byte_length = read_u64_le(raw_bytes, base + 16);

        if uncompressed_byte_length > MAX_DECOMPRESSED_BYTES as u64 {
            return Err(AssetError::memory_limit(
                format!("ktx2 mip level {level} uncompressed payload"),
                uncompressed_byte_length,
                MAX_DECOMPRESSED_BYTES as u64,
            ));
        }
        let end = byte_offset
            .checked_add(byte_length)
            .ok_or_else(|| AssetError::corrupt_cooked("KTX2", "level byte range overflow"))?;
        if end > raw_bytes.len() as u64 {
            return Err(AssetError::corrupt_cooked(
                "KTX2",
                format!(
                    "level {level} range [{byte_offset}..{end}) exceeds buffer length {}",
                    raw_bytes.len()
                ),
            ));
        }

        if header.supercompression_scheme == KTX2_SUPERCOMPRESSION_ZSTD {
            let compressed = &raw_bytes[byte_offset as usize..end as usize];
            let zstd_decoder = zstd::stream::read::Decoder::new(Cursor::new(compressed))
                .map_err(|err| AssetError::parse("ktx2", format!("invalid Zstd stream: {err}")))?;
            let mut bounded = zstd_decoder.take((MAX_DECOMPRESSED_BYTES as u64) + 1);
            let mut total_read = 0usize;
            loop {
                let n = bounded.read(&mut scratch).map_err(|err| {
                    AssetError::parse("ktx2", format!("Zstd decompression failed: {err}"))
                })?;
                if n == 0 {
                    break;
                }
                total_read += n;
                if total_read > MAX_DECOMPRESSED_BYTES {
                    return Err(AssetError::memory_limit(
                        format!("ktx2 mip level {level} Zstd stream"),
                        total_read as u64,
                        MAX_DECOMPRESSED_BYTES as u64,
                    ));
                }
            }
            if uncompressed_byte_length != 0 && (total_read as u64) != uncompressed_byte_length {
                return Err(AssetError::corrupt_cooked(
                    "KTX2",
                    format!(
                        "level {level} Zstd decompressed length ({total_read}) != declared uncompressedByteLength ({uncompressed_byte_length})"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Encodes an RGBA8 image into a spec-compliant Khronos KTX 2.0 binary container.
///
/// - When `generate_mipmaps` is `true`, builds a deterministic box-filtered mip chain of
///   `floor(log2(max(width, height))) + 1` levels (using IEC 61966-2-1 linear-space filtering for
///   [`TextureColorSpace::Srgb`]).
/// - When `fast_preview` is `true`, writes uncompressed KTX2 (`supercompressionScheme = 0`).
/// - When `fast_preview` is `false`, writes deterministic single-threaded Zstd supercompressed
///   KTX2 (`supercompressionScheme = 2`, level 3).
/// - Validates the emitted binary via [`Ktx2HeaderSummary::parse_bytes`] before returning
///   `(ktx2_bytes, mip_level_count)`.
pub fn encode_rgba_to_ktx2(
    width: u32,
    height: u32,
    rgba: &[u8],
    color_space: TextureColorSpace,
    generate_mipmaps: bool,
    fast_preview: bool,
) -> AssetResult<(Vec<u8>, u32)> {
    let expected_len = validate_texture_dimensions("ktx2_encode", width, height)?;
    if rgba.len() != expected_len {
        return Err(AssetError::parse(
            "ktx2",
            format!(
                "RGBA8 buffer length ({}) does not match {width}x{height}x4 ({expected_len})",
                rgba.len()
            ),
        ));
    }

    let mips = build_mip_chain(width, height, rgba, color_space, generate_mipmaps);
    let level_count = mips.len() as u32;

    let (supercompression_scheme, encoded_levels): (u32, Vec<(Vec<u8>, u64)>) = if fast_preview {
        let levels = mips
            .into_iter()
            .map(|(_, _, data)| {
                let uncomp_len = data.len() as u64;
                (data, uncomp_len)
            })
            .collect();
        (KTX2_SUPERCOMPRESSION_NONE, levels)
    } else {
        let mut levels = Vec::with_capacity(mips.len());
        for (_, _, data) in mips {
            let uncomp_len = data.len() as u64;
            let compressed = zstd::bulk::compress(&data, KTX2_ZSTD_LEVEL).map_err(|err| {
                AssetError::parse("ktx2", format!("Zstd compression failed: {err}"))
            })?;
            levels.push((compressed, uncomp_len));
        }
        (KTX2_SUPERCOMPRESSION_ZSTD, levels)
    };

    let vk_format = match color_space {
        TextureColorSpace::Srgb => VK_FORMAT_R8G8B8A8_SRGB,
        TextureColorSpace::Linear => VK_FORMAT_R8G8B8A8_UNORM,
    };

    let dfd = build_rgba8_dfd(color_space);
    let level_index_bytes = (level_count as usize) * 24;
    let dfd_offset = Ktx2HeaderSummary::HEADER_SIZE + level_index_bytes;
    let dfd_len = dfd.len();

    // Per Khronos KTX 2.0 §3.10, store mip payloads from smallest mip (levelCount - 1) to base
    // mip (0), 4-byte aligned, while the Level Index table is sorted mip 0..N-1.
    let mut level_entries: Vec<(u64, u64, u64)> = vec![(0, 0, 0); encoded_levels.len()];
    let mut cursor = align_up(dfd_offset + dfd_len, 4);
    for level_idx in (0..encoded_levels.len()).rev() {
        cursor = align_up(cursor, 4);
        let (ref payload, uncomp_len) = encoded_levels[level_idx];
        let byte_len = payload.len() as u64;
        level_entries[level_idx] = (cursor as u64, byte_len, uncomp_len);
        cursor = cursor.checked_add(payload.len()).ok_or_else(|| {
            AssetError::memory_limit("ktx2 output", u64::MAX, MAX_COOKED_BYTES as u64)
        })?;
    }

    if cursor > MAX_COOKED_BYTES {
        return Err(AssetError::memory_limit(
            "ktx2 output",
            cursor as u64,
            MAX_COOKED_BYTES as u64,
        ));
    }

    let mut out = Vec::with_capacity(cursor);

    // 1. 80-byte KTX 2.0 Header
    out.extend_from_slice(&KTX2_IDENTIFIER);
    out.extend_from_slice(&vk_format.to_le_bytes());
    out.extend_from_slice(&1_u32.to_le_bytes()); // typeSize = 1 for 8-bit RGBA channels
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes()); // pixelDepth = 0 (2D)
    out.extend_from_slice(&0_u32.to_le_bytes()); // layerCount = 0
    out.extend_from_slice(&1_u32.to_le_bytes()); // faceCount = 1
    out.extend_from_slice(&level_count.to_le_bytes());
    out.extend_from_slice(&supercompression_scheme.to_le_bytes());
    out.extend_from_slice(&(dfd_offset as u32).to_le_bytes());
    out.extend_from_slice(&(dfd_len as u32).to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes()); // kvdByteOffset
    out.extend_from_slice(&0_u32.to_le_bytes()); // kvdByteLength
    out.extend_from_slice(&0_u64.to_le_bytes()); // sgdByteOffset
    out.extend_from_slice(&0_u64.to_le_bytes()); // sgdByteLength
    debug_assert_eq!(out.len(), Ktx2HeaderSummary::HEADER_SIZE);

    // 2. Level Index Table (mip 0..N-1)
    for &(byte_offset, byte_length, uncomp_len) in &level_entries {
        out.extend_from_slice(&byte_offset.to_le_bytes());
        out.extend_from_slice(&byte_length.to_le_bytes());
        out.extend_from_slice(&uncomp_len.to_le_bytes());
    }

    // 3. Khronos Basic Data Format Descriptor (DFD)
    debug_assert_eq!(out.len(), dfd_offset);
    out.extend_from_slice(&dfd);

    // 4. Mip payloads (smallest to largest, 4-byte aligned)
    for level_idx in (0..encoded_levels.len()).rev() {
        let target_offset = level_entries[level_idx].0 as usize;
        if out.len() < target_offset {
            out.resize(target_offset, 0);
        }
        out.extend_from_slice(&encoded_levels[level_idx].0);
    }

    // Self-validate emitted container header before returning.
    let summary = Ktx2HeaderSummary::parse_bytes(&out)?;
    debug_assert_eq!(summary.pixel_width, width);
    debug_assert_eq!(summary.pixel_height, height);
    debug_assert_eq!(summary.level_count, level_count);
    debug_assert_eq!(summary.supercompression_scheme, supercompression_scheme);

    Ok((out, level_count))
}

/// Builds a minimal Khronos DFD v1.3 Basic Format Descriptor (92 bytes) for `R8G8B8A8` UNORM/SRGB.
fn build_rgba8_dfd(color_space: TextureColorSpace) -> [u8; 92] {
    let mut dfd = [0u8; 92];
    let transfer_function: u8 = match color_space {
        TextureColorSpace::Srgb => 2,   // KHR_DF_TRANSFER_SRGB
        TextureColorSpace::Linear => 1, // KHR_DF_TRANSFER_LINEAR
    };
    let alpha_channel_type: u8 = match color_space {
        // KHR_DF_CHANNEL_RGBSDA_ALPHA (15) | KHR_DF_SAMPLE_DATATYPE_LINEAR (16)
        TextureColorSpace::Srgb => 15 | 16,
        TextureColorSpace::Linear => 15,
    };

    let write_u32 = |buf: &mut [u8], word_idx: usize, val: u32| {
        let off = word_idx * 4;
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };

    write_u32(&mut dfd, 0, 92); // totalSize
    write_u32(&mut dfd, 1, 0); // vendorId=0, descriptorType=0 (BASICFORMAT)
    write_u32(&mut dfd, 2, 2 | (88 << 16)); // versionNumber=2, descriptorBlockSize=88
    // colorModel=1 (RGBSDA), colorPrimaries=1 (BT709), transferFunction, flags=0 (ALPHA_STRAIGHT)
    let word3 = u32::from_le_bytes([1, 1, transfer_function, 0]);
    write_u32(&mut dfd, 3, word3);
    write_u32(&mut dfd, 4, 0); // texelBlockDimension0..3 = 0 (1x1x1x1)
    write_u32(&mut dfd, 5, 4); // bytesPlane0 = 4, bytesPlane1..3 = 0
    write_u32(&mut dfd, 6, 0); // bytesPlane4..7 = 0

    let channels: [(u16, u8); 4] = [(0, 0), (8, 1), (16, 2), (24, alpha_channel_type)];
    for (idx, &(bit_offset, chan_type)) in channels.iter().enumerate() {
        let base_word = 7 + idx * 4;
        let w0 = u32::from(bit_offset) | (7u32 << 16) | (u32::from(chan_type) << 24);
        write_u32(&mut dfd, base_word, w0);
        write_u32(&mut dfd, base_word + 1, 0); // samplePosition0..3
        write_u32(&mut dfd, base_word + 2, 0); // sampleLower = 0
        write_u32(&mut dfd, base_word + 3, 255); // sampleUpper = 255
    }

    dfd
}

/// Generates a deterministic box-filtered mip chain (`1` level when `generate_mipmaps` is `false`,
/// or `floor(log2(max(width, height))) + 1` levels when `true`).
fn build_mip_chain(
    width: u32,
    height: u32,
    rgba: &[u8],
    color_space: TextureColorSpace,
    generate_mipmaps: bool,
) -> Vec<(u32, u32, Vec<u8>)> {
    if !generate_mipmaps {
        return vec![(width, height, rgba.to_vec())];
    }

    let level_count = (width.max(height).ilog2() + 1) as usize;
    let mut levels = Vec::with_capacity(level_count);
    levels.push((width, height, rgba.to_vec()));

    while let Some(&(pw, ph, ref prev)) = levels.last() {
        if pw == 1 && ph == 1 {
            break;
        }
        let nw = (pw / 2).max(1);
        let nh = (ph / 2).max(1);
        let next = downsample_2x2(pw, ph, prev, nw, nh, color_space);
        levels.push((nw, nh, next));
    }

    levels
}

/// Deterministic 2x2 box filter downsampler with sRGB-aware linear-space blending when
/// `color_space == TextureColorSpace::Srgb`.
fn downsample_2x2(
    pw: u32,
    ph: u32,
    prev: &[u8],
    nw: u32,
    nh: u32,
    color_space: TextureColorSpace,
) -> Vec<u8> {
    let mut out = vec![0u8; (nw as usize) * (nh as usize) * 4];
    let pw_usize = pw as usize;

    for y in 0..nh {
        let sy0 = (y * 2).min(ph - 1) as usize;
        let sy1 = (y * 2 + 1).min(ph - 1) as usize;
        for x in 0..nw {
            let sx0 = (x * 2).min(pw - 1) as usize;
            let sx1 = (x * 2 + 1).min(pw - 1) as usize;

            let idx = [
                (sy0 * pw_usize + sx0) * 4,
                (sy0 * pw_usize + sx1) * 4,
                (sy1 * pw_usize + sx0) * 4,
                (sy1 * pw_usize + sx1) * 4,
            ];

            let dst = ((y as usize) * (nw as usize) + (x as usize)) * 4;
            match color_space {
                TextureColorSpace::Linear => {
                    for c in 0..4 {
                        let sum = u32::from(prev[idx[0] + c])
                            + u32::from(prev[idx[1] + c])
                            + u32::from(prev[idx[2] + c])
                            + u32::from(prev[idx[3] + c]);
                        out[dst + c] = ((sum + 2) / 4) as u8;
                    }
                }
                TextureColorSpace::Srgb => {
                    for c in 0..3 {
                        let sum = srgb_u8_to_linear(prev[idx[0] + c])
                            + srgb_u8_to_linear(prev[idx[1] + c])
                            + srgb_u8_to_linear(prev[idx[2] + c])
                            + srgb_u8_to_linear(prev[idx[3] + c]);
                        out[dst + c] = linear_to_srgb_u8(sum * 0.25);
                    }
                    let a_sum = u32::from(prev[idx[0] + 3])
                        + u32::from(prev[idx[1] + 3])
                        + u32::from(prev[idx[2] + 3])
                        + u32::from(prev[idx[3] + 3]);
                    out[dst + 3] = ((a_sum + 2) / 4) as u8;
                }
            }
        }
    }

    out
}

/// IEC 61966-2-1 sRGB `u8` to linear `[0.0, 1.0]` conversion.
fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear `[0.0, 1.0]` to IEC 61966-2-1 sRGB `u8` conversion.
fn linear_to_srgb_u8(lin: f32) -> u8 {
    let l = lin.clamp(0.0, 1.0);
    let s = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(arr)
}

fn cooked_path_for_tier(ctx: &IngestContext, tier: CookQuality, file_name: &str) -> String {
    let hex_part = ctx
        .content_hash
        .strip_prefix("b3_")
        .unwrap_or(&ctx.content_hash);
    let short = if hex_part.len() > 16 {
        &hex_part[..16]
    } else {
        hex_part
    };
    format!(".tethys/cooked/{short}/{}/{file_name}", tier.as_str())
}

/// Lightweight header-only dimension peek for `.png` / `.ktx2` used by `AssetPipeline` to classify
/// heavy texture tasks (`>= 2048px`) before decoding.
pub(crate) fn peek_texture_dimensions(raw_bytes: &[u8]) -> Option<(u32, u32)> {
    // PNG signature + IHDR chunk (24 bytes): width at 16..20 BE, height at 20..24 BE.
    if raw_bytes.len() >= 24
        && &raw_bytes[..8] == b"\x89PNG\r\n\x1A\n"
        && &raw_bytes[12..16] == b"IHDR"
    {
        let w = u32::from_be_bytes([raw_bytes[16], raw_bytes[17], raw_bytes[18], raw_bytes[19]]);
        let h = u32::from_be_bytes([raw_bytes[20], raw_bytes[21], raw_bytes[22], raw_bytes[23]]);
        return Some((w, h));
    }
    // KTX2 header (80 bytes): width at 20..24 LE, height at 24..28 LE.
    if raw_bytes.len() >= Ktx2HeaderSummary::HEADER_SIZE && raw_bytes[..12] == KTX2_IDENTIFIER {
        let w = u32::from_le_bytes([raw_bytes[20], raw_bytes[21], raw_bytes[22], raw_bytes[23]]);
        let h = u32::from_le_bytes([raw_bytes[24], raw_bytes[25], raw_bytes[26], raw_bytes[27]]);
        return Some((w, h));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::IngestOptions;
    use std::path::PathBuf;

    fn make_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, width, height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("png header");
            writer.write_image_data(rgba).expect("png data");
        }
        out
    }

    fn test_ctx(asset_id: &str, options: IngestOptions) -> IngestContext {
        IngestContext::new(
            PathBuf::from("/tmp/tethys_tex_test"),
            asset_id,
            "b3_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            options,
        )
    }

    #[test]
    fn png_color_space_mipmaps_nearest_and_fast_preview_vs_final_zstd() {
        let rgba: Vec<u8> = (0..(16 * 16))
            .flat_map(|i| [(i % 256) as u8, ((i * 3) % 256) as u8, 128, 255])
            .collect();
        let png_bytes = make_png_rgba(16, 16, &rgba);

        // 1. Albedo PNG -> auto-detected sRGB, full mipmap chain (5 levels for 16x16), final Zstd
        let ctx_albedo = test_ctx("textures/brick_albedo.png", IngestOptions::default());
        let res_albedo = ingest_texture(&ctx_albedo, &png_bytes).unwrap();
        let tex_m = res_albedo.manifest.texture.as_ref().unwrap();
        assert_eq!(tex_m.width, 16);
        assert_eq!(tex_m.height, 16);
        assert_eq!(tex_m.color_space, TextureColorSpace::Srgb);
        assert_eq!(tex_m.filter, TextureFilter::Linear);
        assert_eq!(tex_m.mip_levels, 5);
        assert_eq!(tex_m.supercompression, "zstd");
        assert_eq!(res_albedo.manifest.cook_quality, CookQuality::Final);
        let ktx2 = res_albedo.artifacts.texture_ktx2.as_ref().unwrap();
        let hdr = Ktx2HeaderSummary::parse_bytes(ktx2).unwrap();
        assert_eq!(hdr.vk_format, VK_FORMAT_R8G8B8A8_SRGB);
        assert_eq!(hdr.supercompression_scheme, KTX2_SUPERCOMPRESSION_ZSTD);
        assert_eq!(hdr.level_count, 5);

        // 2. Normal PNG -> auto-detected Linear, fast_preview -> supercompressionScheme = 0
        let ctx_normal = test_ctx(
            "textures/brick_normal.png",
            IngestOptions {
                fast_preview: true,
                ..IngestOptions::default()
            },
        );
        let res_normal = ingest_texture(&ctx_normal, &png_bytes).unwrap();
        let tex_n = res_normal.manifest.texture.as_ref().unwrap();
        assert_eq!(tex_n.color_space, TextureColorSpace::Linear);
        assert_eq!(tex_n.supercompression, "none");
        assert_eq!(res_normal.manifest.cook_quality, CookQuality::Preview);
        let ktx2_n = res_normal.artifacts.texture_ktx2.as_ref().unwrap();
        let hdr_n = Ktx2HeaderSummary::parse_bytes(ktx2_n).unwrap();
        assert_eq!(hdr_n.vk_format, VK_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(hdr_n.supercompression_scheme, KTX2_SUPERCOMPRESSION_NONE);

        // 3. Nearest filter (pixel art) -> 1 mip level, no blur
        let ctx_nearest = test_ctx(
            "sprites/icon.png",
            IngestOptions {
                filter: Some(TextureFilter::Nearest),
                ..IngestOptions::default()
            },
        );
        let res_nearest = ingest_texture(&ctx_nearest, &png_bytes).unwrap();
        assert_eq!(res_nearest.manifest.texture.as_ref().unwrap().mip_levels, 1);

        // 4. KTX2 pass-through on Zstd-encoded KTX2 validates Zstd streams & preserves metadata
        let ctx_pt = test_ctx("textures/brick_albedo.ktx2", IngestOptions::default());
        let res_pt = ingest_texture(&ctx_pt, ktx2).unwrap();
        let tex_pt = res_pt.manifest.texture.as_ref().unwrap();
        assert_eq!(tex_pt.width, 16);
        assert_eq!(tex_pt.height, 16);
        assert_eq!(tex_pt.mip_levels, 5);
        assert_eq!(tex_pt.color_space, TextureColorSpace::Srgb);
        assert_eq!(tex_pt.supercompression, "zstd");
        assert_eq!(
            res_pt.artifacts.texture_ktx2.as_deref(),
            Some(ktx2.as_slice())
        );
    }

    #[test]
    fn oversized_png_header_rejected_before_allocation() {
        // Craft a minimal PNG with IHDR claiming 16384x16384 (exceeds MAX_TEXTURE_DIM = 8192).
        let mut fake_png = make_png_rgba(1, 1, &[255, 0, 0, 255]);
        // Patch IHDR width (bytes 16..20) and height (bytes 20..24) + recompute CRC.
        fake_png[16..20].copy_from_slice(&16384_u32.to_be_bytes());
        fake_png[20..24].copy_from_slice(&16384_u32.to_be_bytes());
        // Recompute IEEE CRC32 over IHDR type + data (bytes 12..29)
        let crc = ieee_crc32(&fake_png[12..29]);
        fake_png[29..33].copy_from_slice(&crc.to_be_bytes());

        let ctx = test_ctx("textures/bomb.png", IngestOptions::default());
        let err = ingest_texture(&ctx, &fake_png).unwrap_err();
        assert_eq!(err.code(), "ERR_ASSET_MEMORY_LIMIT");
    }

    fn ieee_crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }
}
