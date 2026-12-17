//! Bounded native Aseprite (`.aseprite` / `.ase`) multi-layer sprite atlas & flipbook ingestion.
//!
//! Supports 32-bit RGBA, 16-bit grayscale, and 8-bit indexed sprites with raw, linked, and
//! zlib-compressed cels (strictly bounded via [`Read::take`]), layer-role separation
//! (`albedo`, `normal`, `emissive`), deterministic padded atlas packing with edge-pixel extrusion,
//! flipbook tag extraction with 60 Hz tick quantization, and `Hd2D` missing-normal warnings.

use std::collections::BTreeMap;
use std::io::Read;

use flate2::read::ZlibDecoder;
use tethys_core::math::canonicalize_zero_f32;

use crate::cooked::{AtlasSpriteEntry, CookedAtlas, CookedFlipbook, FlipbookFrame, FlipbookTag};
use crate::error::{AssetError, AssetResult};
use crate::ingest::texture::{
    MAX_DECOMPRESSED_BYTES, MAX_TEXTURE_DIM, MAX_TEXTURE_RGBA_BYTES, encode_rgba_to_ktx2,
};
use crate::ingest::{CookedAssetArtifacts, IngestContext, IngestFormatResult};
use crate::manifest::{
    AssetKind, AssetManifest, AssetWarning, AssetWarningCode, SpriteManifest, SpriteTagManifest,
};
use crate::options::{
    AssetProjectProfile, MAX_SYMBOL_IDENTIFIER_LEN, TextureColorSpace, TextureFilter,
    validate_symbol_identifier,
};

/// Maximum permitted animation frame count in a single `.aseprite` document.
pub const MAX_ASEPRITE_FRAMES: u16 = 1024;

/// Maximum permitted canvas or cel pixel dimension (`width` or `height`) in `.aseprite`.
pub const MAX_ASEPRITE_CEL_DIM: u32 = 4096;

/// Maximum permitted layer count in a single `.aseprite` document (also bounds cels per frame).
pub const MAX_ASEPRITE_LAYERS: usize = 256;

/// Maximum permitted total cel chunks across an entire `.aseprite` document.
pub const MAX_ASEPRITE_TOTAL_CELS: usize = 16_384;

/// Fixed byte length of the Aseprite file header (`128` bytes).
pub const ASEPRITE_HEADER_SIZE: usize = 128;

/// Aseprite binary file header magic (`0xA5E0`).
pub const ASEPRITE_MAGIC: u16 = 0xA5E0;

/// Aseprite per-frame header magic (`0xF1FA`).
pub const ASEPRITE_FRAME_MAGIC: u16 = 0xF1FA;

/// Anti-bleeding pixel padding extruded around each packed sprite frame in the atlas.
pub const ATLAS_PADDING_PX: u32 = 2;

const CHUNK_OLD_PALETTE: u16 = 0x0004;
const CHUNK_LAYER: u16 = 0x2004;
const CHUNK_CEL: u16 = 0x2005;
const CHUNK_TAGS: u16 = 0x2018;
const CHUNK_PALETTE: u16 = 0x2019;
const CHUNK_SLICE: u16 = 0x2022;

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum LayerRole {
    Albedo,
    Normal,
    Emissive,
}

impl LayerRole {
    fn from_layer_name(name: &str) -> Self {
        let lower = name.trim().to_ascii_lowercase();
        match lower.as_str() {
            "normal" | "normals" => Self::Normal,
            "emissive" | "glow" => Self::Emissive,
            _ => Self::Albedo,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Albedo => "albedo",
            Self::Normal => "normal",
            Self::Emissive => "emissive",
        }
    }

    const fn color_space(self) -> TextureColorSpace {
        match self {
            Self::Albedo | Self::Emissive => TextureColorSpace::Srgb,
            Self::Normal => TextureColorSpace::Linear,
        }
    }
}

#[derive(Clone, Debug)]
struct AseLayer {
    visible: bool,
    is_background: bool,
    layer_type: u16,
    opacity: u8,
    role: LayerRole,
}

#[derive(Clone, Debug)]
enum AseCelContent {
    Pixels {
        width: u32,
        height: u32,
        raw_pixels: Vec<u8>,
    },
    Linked {
        target_frame: u16,
    },
}

#[derive(Clone, Debug)]
struct AseCel {
    layer_index: u16,
    x: i16,
    y: i16,
    opacity: u8,
    z_index: i16,
    content: AseCelContent,
}

#[derive(Clone, Debug)]
struct AseFrame {
    duration_ms: u32,
    cels: Vec<AseCel>,
}

#[derive(Clone, Debug)]
struct AseTag {
    name: String,
    from_frame: u16,
    to_frame: u16,
    direction: String,
    looping: bool,
}

#[derive(Copy, Clone, Debug)]
struct AseSlicePivotKey {
    frame_number: u32,
    pivot_px: [f32; 2],
}

/// Quarantines, unpacks, separates channels (`albedo`/`normal`/`emissive`), packs into an
/// anti-bleeding atlas, and cooks a `.aseprite` / `.ase` asset into `.tatlas`, `.tflipbook`, and
/// KTX 2.0 layer textures.
pub fn ingest_aseprite(ctx: &IngestContext, raw_bytes: &[u8]) -> AssetResult<IngestFormatResult> {
    let lower = ctx.asset_id.to_ascii_lowercase();
    if !lower.ends_with(".aseprite") && !lower.ends_with(".ase") {
        return Err(AssetError::unsupported_format(
            &ctx.asset_id,
            "aseprite ingestion supports .aseprite and .ase",
        ));
    }
    if raw_bytes.len() > MAX_DECOMPRESSED_BYTES {
        return Err(AssetError::memory_limit(
            "aseprite source file",
            raw_bytes.len() as u64,
            MAX_DECOMPRESSED_BYTES as u64,
        ));
    }
    if raw_bytes.len() < ASEPRITE_HEADER_SIZE {
        return Err(AssetError::parse(
            "aseprite",
            format!(
                "file length ({}) is smaller than 128-byte Aseprite header",
                raw_bytes.len()
            ),
        ));
    }

    let magic = read_u16_le(raw_bytes, 4);
    if magic != ASEPRITE_MAGIC {
        return Err(AssetError::parse(
            "aseprite",
            format!("invalid Aseprite magic 0x{magic:04X} (expected 0x{ASEPRITE_MAGIC:04X})"),
        ));
    }

    let frame_count = read_u16_le(raw_bytes, 6);
    if frame_count == 0 {
        return Err(AssetError::parse(
            "aseprite",
            "Aseprite document must contain at least 1 frame",
        ));
    }
    if frame_count > MAX_ASEPRITE_FRAMES {
        return Err(AssetError::memory_limit(
            format!("aseprite frame count ({frame_count})"),
            u64::from(frame_count),
            u64::from(MAX_ASEPRITE_FRAMES),
        ));
    }

    let canvas_w = u32::from(read_u16_le(raw_bytes, 8));
    let canvas_h = u32::from(read_u16_le(raw_bytes, 10));
    if canvas_w == 0 || canvas_h == 0 {
        return Err(AssetError::parse(
            "aseprite",
            format!("invalid zero canvas dimensions {canvas_w}x{canvas_h}"),
        ));
    }
    if canvas_w > MAX_ASEPRITE_CEL_DIM || canvas_h > MAX_ASEPRITE_CEL_DIM {
        return Err(AssetError::memory_limit(
            format!("aseprite canvas dimensions {canvas_w}x{canvas_h}"),
            u64::from(canvas_w)
                .saturating_mul(u64::from(canvas_h))
                .saturating_mul(4),
            MAX_DECOMPRESSED_BYTES as u64,
        ));
    }

    let color_depth = read_u16_le(raw_bytes, 12);
    let bytes_per_pixel: usize = match color_depth {
        32 => 4,
        16 => 2,
        8 => 1,
        other => {
            return Err(AssetError::parse(
                "aseprite",
                format!("unsupported Aseprite color depth {other} (expected 8, 16, or 32)"),
            ));
        }
    };
    let header_flags = read_u32_le(raw_bytes, 14);
    let fallback_speed_ms = u32::from(read_u16_le(raw_bytes, 18));
    let transparent_index = raw_bytes[28];

    // Pre-verify packed atlas dimensions & memory bounds BEFORE allocating frame buffers!
    let layout =
        compute_atlas_layout(canvas_w, canvas_h, u32::from(frame_count), ATLAS_PADDING_PX)?;

    let mut layers: Vec<AseLayer> = Vec::new();
    let mut group_visibility_stack: Vec<bool> = Vec::new();
    let mut palette: Vec<[u8; 4]> = vec![[0, 0, 0, 255]; 256];
    let mut tags: Vec<AseTag> = Vec::new();
    let mut slice_pivots: Vec<AseSlicePivotKey> = Vec::new();
    let mut frames: Vec<AseFrame> = Vec::with_capacity(usize::from(frame_count));
    let mut total_decoded_cel_bytes: usize = 0;
    let mut total_cels: usize = 0;

    let mut offset = ASEPRITE_HEADER_SIZE;
    for frame_idx in 0..usize::from(frame_count) {
        if offset + 16 > raw_bytes.len() {
            return Err(AssetError::parse(
                "aseprite",
                format!("unexpected EOF before frame {frame_idx} header"),
            ));
        }
        let frame_bytes = read_u32_le(raw_bytes, offset) as usize;
        let frame_magic = read_u16_le(raw_bytes, offset + 4);
        if frame_magic != ASEPRITE_FRAME_MAGIC {
            return Err(AssetError::parse(
                "aseprite",
                format!(
                    "frame {frame_idx} magic 0x{frame_magic:04X} != 0x{ASEPRITE_FRAME_MAGIC:04X}"
                ),
            ));
        }
        if frame_bytes < 16
            || offset
                .checked_add(frame_bytes)
                .is_none_or(|end| end > raw_bytes.len())
        {
            return Err(AssetError::parse(
                "aseprite",
                format!("frame {frame_idx} declared size {frame_bytes} exceeds file bounds"),
            ));
        }

        let old_chunks = u32::from(read_u16_le(raw_bytes, offset + 6));
        let raw_duration = u32::from(read_u16_le(raw_bytes, offset + 8));
        let duration_ms = if raw_duration > 0 {
            raw_duration
        } else if fallback_speed_ms > 0 {
            fallback_speed_ms
        } else {
            100
        };
        let new_chunks = read_u32_le(raw_bytes, offset + 12);
        let chunk_count = if new_chunks != 0 {
            new_chunks
        } else {
            old_chunks
        };

        let frame_end = offset + frame_bytes;
        let mut cursor = offset + 16;
        let mut cels = Vec::new();

        for _ in 0..chunk_count {
            if cursor + 6 > frame_end {
                return Err(AssetError::parse(
                    "aseprite",
                    format!("frame {frame_idx} truncated before chunk header"),
                ));
            }
            let chunk_size = read_u32_le(raw_bytes, cursor) as usize;
            let chunk_type = read_u16_le(raw_bytes, cursor + 4);
            if chunk_size < 6
                || cursor
                    .checked_add(chunk_size)
                    .is_none_or(|end| end > frame_end)
            {
                return Err(AssetError::parse(
                    "aseprite",
                    format!(
                        "frame {frame_idx} chunk 0x{chunk_type:04X} size {chunk_size} out of bounds"
                    ),
                ));
            }
            let chunk_data = &raw_bytes[cursor + 6..cursor + chunk_size];
            cursor += chunk_size;

            match chunk_type {
                CHUNK_LAYER => {
                    if layers.len() >= MAX_ASEPRITE_LAYERS {
                        return Err(AssetError::memory_limit(
                            "aseprite layer count",
                            (layers.len() + 1) as u64,
                            MAX_ASEPRITE_LAYERS as u64,
                        ));
                    }
                    let layer =
                        parse_layer_chunk(chunk_data, header_flags, &mut group_visibility_stack)?;
                    layers.push(layer);
                }
                CHUNK_CEL => {
                    if cels.len() >= MAX_ASEPRITE_LAYERS {
                        return Err(AssetError::memory_limit(
                            format!("aseprite frame {frame_idx} cel count"),
                            (cels.len() + 1) as u64,
                            MAX_ASEPRITE_LAYERS as u64,
                        ));
                    }
                    if total_cels >= MAX_ASEPRITE_TOTAL_CELS {
                        return Err(AssetError::memory_limit(
                            "aseprite total cel count",
                            (total_cels + 1) as u64,
                            MAX_ASEPRITE_TOTAL_CELS as u64,
                        ));
                    }
                    total_cels += 1;
                    if let Some(cel) =
                        parse_cel_chunk(chunk_data, bytes_per_pixel, &mut total_decoded_cel_bytes)?
                    {
                        cels.push(cel);
                    }
                }
                CHUNK_PALETTE => {
                    parse_palette_chunk(chunk_data, &mut palette)?;
                }
                CHUNK_OLD_PALETTE => {
                    parse_old_palette_chunk(chunk_data, &mut palette)?;
                }
                CHUNK_TAGS => {
                    parse_tags_chunk(chunk_data, frame_count, &mut tags)?;
                }
                CHUNK_SLICE => {
                    parse_slice_chunk(chunk_data, &mut slice_pivots)?;
                }
                _ => {
                    // Ignore non-essential metadata chunks (color profile, user data, tilesets, etc.)
                }
            }
        }

        frames.push(AseFrame { duration_ms, cels });
        offset = frame_end;
    }

    // Determine active roles from visible image layers (always include `albedo`).
    let has_normal_layer = layers
        .iter()
        .any(|l| l.visible && l.layer_type == 0 && l.role == LayerRole::Normal);
    let has_emissive_layer = layers
        .iter()
        .any(|l| l.visible && l.layer_type == 0 && l.role == LayerRole::Emissive);

    let mut active_roles = vec![LayerRole::Albedo];
    if has_normal_layer {
        active_roles.push(LayerRole::Normal);
    }
    if has_emissive_layer {
        active_roles.push(LayerRole::Emissive);
    }

    // Allocate packed RGBA8 atlas buffers (already bounded <= MAX_TEXTURE_RGBA_BYTES).
    let atlas_byte_len = (layout.atlas_w as usize) * (layout.atlas_h as usize) * 4;
    let mut role_atlases: BTreeMap<LayerRole, Vec<u8>> = BTreeMap::new();
    for &role in &active_roles {
        role_atlases.insert(role, vec![0u8; atlas_byte_len]);
    }

    // Reusable per-frame scratch buffers for compositing each active role.
    let frame_byte_len = (canvas_w as usize) * (canvas_h as usize) * 4;
    let mut frame_bufs: BTreeMap<LayerRole, Vec<u8>> = BTreeMap::new();
    for &role in &active_roles {
        frame_bufs.insert(role, vec![0u8; frame_byte_len]);
    }

    let stem = sanitized_sprite_stem(&ctx.asset_id);
    let default_pivot = [
        canonicalize_zero_f32(canvas_w as f32 * 0.5),
        canonicalize_zero_f32(canvas_h as f32),
    ];

    let mut sprites = Vec::with_capacity(frames.len());
    for frame_idx in 0..frames.len() {
        for buf in frame_bufs.values_mut() {
            buf.fill(0);
        }

        // Composite cels sorted deterministically by (layer_index + z_index, layer_index).
        let mut draw_order: Vec<usize> = (0..frames[frame_idx].cels.len()).collect();
        draw_order.sort_by_key(|&ci| {
            let cel = &frames[frame_idx].cels[ci];
            let order = i32::from(cel.layer_index) + i32::from(cel.z_index);
            (order, cel.layer_index, ci)
        });

        for ci in draw_order {
            let cel = &frames[frame_idx].cels[ci];
            let Some(layer) = layers.get(usize::from(cel.layer_index)) else {
                continue;
            };
            if !layer.visible || layer.layer_type != 0 {
                continue;
            }
            let Some(resolved) = resolve_cel_pixels(&frames, frame_idx, cel)? else {
                continue;
            };
            let Some(dst) = frame_bufs.get_mut(&layer.role) else {
                continue;
            };

            let combined_opacity =
                ((u32::from(layer.opacity) * u32::from(cel.opacity) + 127) / 255) as u8;
            composite_cel_rgba(
                dst,
                canvas_w,
                canvas_h,
                resolved.x,
                resolved.y,
                resolved.width,
                resolved.height,
                resolved.pixels,
                color_depth,
                &palette,
                transparent_index,
                layer.is_background,
                combined_opacity,
            );
        }

        let col = (frame_idx as u32) % layout.cols;
        let row = (frame_idx as u32) / layout.cols;
        let dst_x = col * layout.cell_w + layout.padding;
        let dst_y = row * layout.cell_h + layout.padding;

        for (&role, frame_rgba) in &frame_bufs {
            if let Some(atlas_buf) = role_atlases.get_mut(&role) {
                blit_with_edge_extrusion(
                    atlas_buf,
                    layout.atlas_w,
                    layout.atlas_h,
                    frame_rgba,
                    canvas_w,
                    canvas_h,
                    dst_x,
                    dst_y,
                    layout.padding,
                );
            }
        }

        let pivot_px = resolve_frame_pivot(&slice_pivots, frame_idx as u32, default_pivot);
        let uv_min = [
            canonicalize_zero_f32(dst_x as f32 / layout.atlas_w as f32),
            canonicalize_zero_f32(dst_y as f32 / layout.atlas_h as f32),
        ];
        let uv_max = [
            canonicalize_zero_f32((dst_x + canvas_w) as f32 / layout.atlas_w as f32),
            canonicalize_zero_f32((dst_y + canvas_h) as f32 / layout.atlas_h as f32),
        ];
        let sprite_name = format!("{stem}_{frame_idx}");
        sprites.push(AtlasSpriteEntry {
            name: sprite_name,
            x: dst_x,
            y: dst_y,
            w: canvas_w,
            h: canvas_h,
            pivot_px,
            uv_min,
            uv_max,
        });
    }

    let channel_names: Vec<String> = active_roles.iter().map(|r| r.as_str().to_owned()).collect();

    let atlas = CookedAtlas {
        width: layout.atlas_w,
        height: layout.atlas_h,
        padding: layout.padding,
        channels: channel_names.clone(),
        sprites,
    };
    atlas.validate()?;

    let atlas_rel = ctx.cooked_relative_path("atlas.tatlas");
    let flipbook_rel = ctx.cooked_relative_path("flipbook.tflipbook");

    // Build flipbook tags (synthesize a `"default"` tag if the file authored no tags).
    let raw_tags = if tags.is_empty() {
        vec![AseTag {
            name: "default".to_owned(),
            from_frame: 0,
            to_frame: frame_count - 1,
            direction: "forward".to_owned(),
            looping: true,
        }]
    } else {
        tags
    };

    let mut flipbook_tags = Vec::with_capacity(raw_tags.len());
    let mut manifest_tags = Vec::with_capacity(raw_tags.len());
    for tag in raw_tags {
        let mut tag_frames = Vec::new();
        let mut total_ms: u32 = 0;
        for f_idx in tag.from_frame..=tag.to_frame {
            let duration_ms = frames[usize::from(f_idx)].duration_ms;
            let duration_ticks_60hz =
                ((duration_ms as f32 * 60.0) / 1000.0).round().max(1.0) as u32;
            total_ms = total_ms.saturating_add(duration_ms);
            tag_frames.push(FlipbookFrame {
                sprite_index: u32::from(f_idx),
                duration_ms,
                duration_ticks_60hz,
            });
        }
        manifest_tags.push(SpriteTagManifest {
            name: tag.name.clone(),
            frames: tag_frames.len() as u32,
            duration_ms: total_ms,
            looping: tag.looping,
        });
        flipbook_tags.push(FlipbookTag {
            name: tag.name,
            direction: tag.direction,
            looping: tag.looping,
            frames: tag_frames,
        });
    }

    let flipbook = CookedFlipbook {
        atlas_ref: atlas_rel.clone(),
        tags: flipbook_tags,
    };
    flipbook.validate()?;

    // Pixel-art default filter is Nearest (1 mip level, crisp pixels).
    let filter = ctx.options.filter.unwrap_or(TextureFilter::Nearest);
    let generate_mipmaps = filter != TextureFilter::Nearest;

    let mut cooked_artifacts = BTreeMap::new();
    cooked_artifacts.insert("atlas".to_owned(), atlas_rel);
    cooked_artifacts.insert("flipbook".to_owned(), flipbook_rel);

    let mut layer_textures_ktx2 = BTreeMap::new();
    for role in active_roles {
        let rgba = &role_atlases[&role];
        let (ktx2_bytes, _mips) = encode_rgba_to_ktx2(
            layout.atlas_w,
            layout.atlas_h,
            rgba,
            role.color_space(),
            generate_mipmaps,
            ctx.options.fast_preview,
        )?;
        let role_name = role.as_str().to_owned();
        let rel = ctx.cooked_relative_path(&format!("{role_name}.ktx2"));
        cooked_artifacts.insert(role_name.clone(), rel);
        layer_textures_ktx2.insert(role_name, ktx2_bytes);
    }

    let mut warnings = Vec::new();
    if ctx.options.project_profile == AssetProjectProfile::Hd2D && !has_normal_layer {
        warnings.push(AssetWarning {
            code: AssetWarningCode::MissingNormalMapOnHd2dSprite,
            message: "HD-2D sprite has no visible 'normal' layer".to_owned(),
        });
    }

    let manifest = AssetManifest {
        asset_id: ctx.asset_id.clone(),
        content_hash: ctx.content_hash.clone(),
        kind: AssetKind::SpriteAtlas,
        cook_quality: ctx.cook_quality(),
        bounds_m: None,
        pivot: None,
        lods: Vec::new(),
        collider: None,
        materials: Vec::new(),
        skeleton: None,
        animations: Vec::new(),
        sprite: Some(SpriteManifest {
            atlas_width: layout.atlas_w,
            atlas_height: layout.atlas_h,
            frames: u32::from(frame_count),
            layers: channel_names,
            tags: manifest_tags,
        }),
        texture: None,
        audio: None,
        cooked_artifacts,
        warnings,
    };
    manifest.validate()?;

    let artifacts = CookedAssetArtifacts {
        atlas: Some(atlas),
        flipbook: Some(flipbook),
        layer_textures_ktx2,
        ..CookedAssetArtifacts::default()
    };

    Ok(IngestFormatResult {
        manifest,
        artifacts,
        dependency_paths: Vec::new(),
    })
}

struct AtlasLayout {
    cols: u32,
    cell_w: u32,
    cell_h: u32,
    padding: u32,
    atlas_w: u32,
    atlas_h: u32,
}

fn compute_atlas_layout(
    canvas_w: u32,
    canvas_h: u32,
    frame_count: u32,
    padding: u32,
) -> AssetResult<AtlasLayout> {
    let cell_w = canvas_w
        .checked_add(padding.saturating_mul(2))
        .ok_or_else(|| {
            AssetError::memory_limit(
                "aseprite atlas cell width",
                u64::MAX,
                MAX_TEXTURE_RGBA_BYTES as u64,
            )
        })?;
    let cell_h = canvas_h
        .checked_add(padding.saturating_mul(2))
        .ok_or_else(|| {
            AssetError::memory_limit(
                "aseprite atlas cell height",
                u64::MAX,
                MAX_TEXTURE_RGBA_BYTES as u64,
            )
        })?;

    if cell_w > MAX_TEXTURE_DIM || cell_h > MAX_TEXTURE_DIM {
        return Err(AssetError::memory_limit(
            format!("aseprite padded cell {cell_w}x{cell_h} exceeds {MAX_TEXTURE_DIM}px"),
            u64::from(cell_w)
                .saturating_mul(u64::from(cell_h))
                .saturating_mul(4),
            MAX_TEXTURE_RGBA_BYTES as u64,
        ));
    }

    let max_cols = (MAX_TEXTURE_DIM / cell_w).max(1);
    let ideal_cols = ((frame_count as f64).sqrt().ceil() as u32).clamp(1, frame_count);
    let cols = ideal_cols.min(max_cols).max(1);
    let rows = frame_count.div_ceil(cols);

    let tight_w = cols.checked_mul(cell_w).ok_or_else(|| {
        AssetError::memory_limit(
            "aseprite atlas width",
            u64::MAX,
            MAX_TEXTURE_RGBA_BYTES as u64,
        )
    })?;
    let tight_h = rows.checked_mul(cell_h).ok_or_else(|| {
        AssetError::memory_limit(
            "aseprite atlas height",
            u64::MAX,
            MAX_TEXTURE_RGBA_BYTES as u64,
        )
    })?;

    if tight_w > MAX_TEXTURE_DIM || tight_h > MAX_TEXTURE_DIM {
        return Err(AssetError::memory_limit(
            format!("aseprite packed atlas {tight_w}x{tight_h} exceeds {MAX_TEXTURE_DIM}px"),
            u64::from(tight_w)
                .saturating_mul(u64::from(tight_h))
                .saturating_mul(4),
            MAX_TEXTURE_RGBA_BYTES as u64,
        ));
    }

    // Prefer power-of-two dimensions when within MAX_TEXTURE_DIM and MAX_TEXTURE_RGBA_BYTES;
    // otherwise use tight bounded dimensions.
    let pot_w = tight_w.checked_next_power_of_two().unwrap_or(tight_w);
    let pot_h = tight_h.checked_next_power_of_two().unwrap_or(tight_h);
    let pot_bytes = u64::from(pot_w)
        .saturating_mul(u64::from(pot_h))
        .saturating_mul(4);

    let (atlas_w, atlas_h) = if pot_w <= MAX_TEXTURE_DIM
        && pot_h <= MAX_TEXTURE_DIM
        && pot_bytes <= MAX_TEXTURE_RGBA_BYTES as u64
    {
        (pot_w, pot_h)
    } else {
        let tight_bytes = u64::from(tight_w)
            .saturating_mul(u64::from(tight_h))
            .saturating_mul(4);
        if tight_bytes > MAX_TEXTURE_RGBA_BYTES as u64 {
            return Err(AssetError::memory_limit(
                format!("aseprite packed atlas {tight_w}x{tight_h}"),
                tight_bytes,
                MAX_TEXTURE_RGBA_BYTES as u64,
            ));
        }
        (tight_w, tight_h)
    };

    Ok(AtlasLayout {
        cols,
        cell_w,
        cell_h,
        padding,
        atlas_w,
        atlas_h,
    })
}

fn parse_layer_chunk(
    data: &[u8],
    header_flags: u32,
    group_visibility_stack: &mut Vec<bool>,
) -> AssetResult<AseLayer> {
    if data.len() < 18 {
        return Err(AssetError::parse("aseprite", "truncated layer chunk"));
    }
    let flags = read_u16_le(data, 0);
    let layer_type = read_u16_le(data, 2);
    let child_level = usize::from(read_u16_le(data, 4));
    let raw_opacity = data[12];
    let (name, _) = read_ase_string(data, 16)?;

    let self_visible = (flags & 0x0001) != 0;
    let is_background = (flags & 0x0008) != 0;

    group_visibility_stack.truncate(child_level);
    let parent_visible = group_visibility_stack.iter().all(|&v| v);
    let effective_visible = self_visible && parent_visible;
    if layer_type == 1 {
        group_visibility_stack.push(effective_visible);
    }

    let opacity = if (header_flags & 1) != 0 || raw_opacity != 0 {
        raw_opacity
    } else {
        255
    };

    Ok(AseLayer {
        visible: effective_visible,
        is_background,
        layer_type,
        opacity,
        role: LayerRole::from_layer_name(&name),
    })
}

fn parse_cel_chunk(
    data: &[u8],
    bytes_per_pixel: usize,
    total_decoded_cel_bytes: &mut usize,
) -> AssetResult<Option<AseCel>> {
    if data.len() < 16 {
        return Err(AssetError::parse("aseprite", "truncated cel chunk header"));
    }
    let layer_index = read_u16_le(data, 0);
    let x = read_i16_le(data, 2);
    let y = read_i16_le(data, 4);
    let opacity = data[6];
    let cel_type = read_u16_le(data, 7);
    let z_index = read_i16_le(data, 9);
    let body = &data[16..];

    let content = match cel_type {
        0 => {
            if body.len() < 4 {
                return Err(AssetError::parse(
                    "aseprite",
                    "truncated raw cel dimensions",
                ));
            }
            let w = u32::from(read_u16_le(body, 0));
            let h = u32::from(read_u16_le(body, 2));
            let expected = validate_cel_dimensions(w, h, bytes_per_pixel)?;
            let next_total = reserve_cumulative_cel_bytes(*total_decoded_cel_bytes, expected)?;
            let pixel_slice = &body[4..];
            if pixel_slice.len() < expected {
                return Err(AssetError::parse(
                    "aseprite",
                    format!(
                        "raw cel pixel payload ({}) < expected ({expected})",
                        pixel_slice.len()
                    ),
                ));
            }
            *total_decoded_cel_bytes = next_total;
            AseCelContent::Pixels {
                width: w,
                height: h,
                raw_pixels: pixel_slice[..expected].to_vec(),
            }
        }
        1 => {
            if body.len() < 2 {
                return Err(AssetError::parse("aseprite", "truncated linked cel body"));
            }
            let target_frame = read_u16_le(body, 0);
            AseCelContent::Linked { target_frame }
        }
        2 => {
            if body.len() < 4 {
                return Err(AssetError::parse(
                    "aseprite",
                    "truncated compressed cel dimensions",
                ));
            }
            let w = u32::from(read_u16_le(body, 0));
            let h = u32::from(read_u16_le(body, 2));
            let expected = validate_cel_dimensions(w, h, bytes_per_pixel)?;
            let remaining_budget = MAX_DECOMPRESSED_BYTES.saturating_sub(*total_decoded_cel_bytes);
            let next_total = reserve_cumulative_cel_bytes(*total_decoded_cel_bytes, expected)?;
            let compressed = &body[4..];
            let raw_pixels = decompress_zlib_bounded(
                compressed,
                expected,
                remaining_budget,
                *total_decoded_cel_bytes,
            )?;
            *total_decoded_cel_bytes = next_total;
            AseCelContent::Pixels {
                width: w,
                height: h,
                raw_pixels,
            }
        }
        // Compressed tilemap cels (type 3) are not pixel cels; skip cleanly.
        3 => return Ok(None),
        other => {
            return Err(AssetError::parse(
                "aseprite",
                format!("unsupported Aseprite cel type {other}"),
            ));
        }
    };

    Ok(Some(AseCel {
        layer_index,
        x,
        y,
        opacity,
        z_index,
        content,
    }))
}

fn reserve_cumulative_cel_bytes(current_total: usize, expected: usize) -> AssetResult<usize> {
    let next_total = current_total.checked_add(expected).ok_or_else(|| {
        AssetError::memory_limit(
            "aseprite cumulative decoded cel bytes overflow",
            u64::MAX,
            MAX_DECOMPRESSED_BYTES as u64,
        )
    })?;
    if next_total > MAX_DECOMPRESSED_BYTES {
        return Err(AssetError::memory_limit(
            "aseprite cumulative decoded cel bytes",
            next_total as u64,
            MAX_DECOMPRESSED_BYTES as u64,
        ));
    }
    Ok(next_total)
}

fn validate_cel_dimensions(w: u32, h: u32, bytes_per_pixel: usize) -> AssetResult<usize> {
    if w > MAX_ASEPRITE_CEL_DIM || h > MAX_ASEPRITE_CEL_DIM {
        return Err(AssetError::memory_limit(
            format!("aseprite cel dimensions {w}x{h} exceed {MAX_ASEPRITE_CEL_DIM}px"),
            u64::from(w)
                .saturating_mul(u64::from(h))
                .saturating_mul(bytes_per_pixel as u64),
            MAX_DECOMPRESSED_BYTES as u64,
        ));
    }
    let expected = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(bytes_per_pixel))
        .ok_or_else(|| {
            AssetError::memory_limit(
                "aseprite cel buffer overflow",
                u64::MAX,
                MAX_DECOMPRESSED_BYTES as u64,
            )
        })?;
    if expected > MAX_DECOMPRESSED_BYTES {
        return Err(AssetError::memory_limit(
            format!("aseprite cel buffer {w}x{h}"),
            expected as u64,
            MAX_DECOMPRESSED_BYTES as u64,
        ));
    }
    Ok(expected)
}

/// Decompresses a zlib-encoded cel stream using `ZlibDecoder::new(...).take(max_stream_bytes + 1)`
/// into a bounded buffer so single-cel and cumulative zlib bombs are rejected cleanly with
/// `ERR_ASSET_MEMORY_LIMIT` without ever allocating more than `expected_bytes` + 8 KiB.
fn decompress_zlib_bounded(
    compressed: &[u8],
    expected_bytes: usize,
    max_stream_bytes: usize,
    prior_decoded_bytes: usize,
) -> AssetResult<Vec<u8>> {
    let mut decoder = ZlibDecoder::new(compressed).take((max_stream_bytes as u64) + 1);
    let mut out = Vec::with_capacity(expected_bytes.min(1024 * 1024));
    let mut scratch = [0u8; 8192];
    let mut total_read = 0usize;

    loop {
        let n = decoder
            .read(&mut scratch)
            .map_err(|err| AssetError::parse("aseprite", format!("zlib decode failed: {err}")))?;
        if n == 0 {
            break;
        }
        total_read += n;
        if total_read > max_stream_bytes {
            return Err(AssetError::memory_limit(
                "aseprite zlib cel stream",
                (prior_decoded_bytes as u64).saturating_add(total_read as u64),
                MAX_DECOMPRESSED_BYTES as u64,
            ));
        }
        // Only retain up to `expected_bytes` in RAM while still draining to detect bombs.
        if out.len() < expected_bytes {
            let take_now = (expected_bytes - out.len()).min(n);
            out.extend_from_slice(&scratch[..take_now]);
        } else if total_read > expected_bytes.saturating_add(1024 * 1024) {
            // Stream has produced over 1 MiB beyond declared cel dimensions: reject as zip bomb!
            return Err(AssetError::memory_limit(
                "aseprite zlib cel stream exceeds declared cel dimensions",
                total_read as u64,
                expected_bytes as u64,
            ));
        }
    }

    if total_read < expected_bytes {
        return Err(AssetError::parse(
            "aseprite",
            format!("decompressed cel ({total_read} bytes) < expected ({expected_bytes} bytes)"),
        ));
    }
    Ok(out)
}

fn parse_palette_chunk(data: &[u8], palette: &mut Vec<[u8; 4]>) -> AssetResult<()> {
    if data.len() < 20 {
        return Err(AssetError::parse("aseprite", "truncated palette chunk"));
    }
    let new_size = read_u32_le(data, 0) as usize;
    let first_idx = read_u32_le(data, 4) as usize;
    let last_idx = read_u32_le(data, 8) as usize;
    if new_size > 65_536 || last_idx >= 65_536 || first_idx > last_idx {
        return Err(AssetError::parse("aseprite", "invalid palette index range"));
    }
    if palette.len() < new_size.max(last_idx + 1) {
        palette.resize(new_size.max(last_idx + 1), [0, 0, 0, 255]);
    }

    let mut pos = 20;
    for slot in &mut palette[first_idx..=last_idx] {
        if pos + 6 > data.len() {
            return Err(AssetError::parse("aseprite", "truncated palette entry"));
        }
        let flags = read_u16_le(data, pos);
        let r = data[pos + 2];
        let g = data[pos + 3];
        let b = data[pos + 4];
        let a = data[pos + 5];
        pos += 6;
        if (flags & 1) != 0 {
            let (_, next_pos) = read_ase_string(data, pos)?;
            pos = next_pos;
        }
        *slot = [r, g, b, a];
    }
    Ok(())
}

fn parse_old_palette_chunk(data: &[u8], palette: &mut Vec<[u8; 4]>) -> AssetResult<()> {
    if data.len() < 2 {
        return Err(AssetError::parse("aseprite", "truncated old palette chunk"));
    }
    let num_packets = usize::from(read_u16_le(data, 0));
    let mut pos = 2;
    let mut color_idx = 0usize;
    for _ in 0..num_packets {
        if pos + 2 > data.len() {
            return Err(AssetError::parse(
                "aseprite",
                "truncated old palette packet",
            ));
        }
        let skip = usize::from(data[pos]);
        let count_raw = usize::from(data[pos + 1]);
        let count = if count_raw == 0 { 256 } else { count_raw };
        pos += 2;
        color_idx += skip;
        if color_idx + count > 65_536 {
            return Err(AssetError::parse("aseprite", "old palette index overflow"));
        }
        if palette.len() < color_idx + count {
            palette.resize(color_idx + count, [0, 0, 0, 255]);
        }
        for _ in 0..count {
            if pos + 3 > data.len() {
                return Err(AssetError::parse("aseprite", "truncated old palette RGB"));
            }
            palette[color_idx] = [data[pos], data[pos + 1], data[pos + 2], 255];
            pos += 3;
            color_idx += 1;
        }
    }
    Ok(())
}

fn parse_tags_chunk(data: &[u8], frame_count: u16, tags: &mut Vec<AseTag>) -> AssetResult<()> {
    if data.len() < 10 {
        return Err(AssetError::parse("aseprite", "truncated tags chunk"));
    }
    let num_tags = usize::from(read_u16_le(data, 0));
    let mut pos = 10;
    for tag_idx in 0..num_tags {
        if pos + 17 > data.len() {
            return Err(AssetError::parse("aseprite", "truncated tag entry"));
        }
        let from_frame = read_u16_le(data, pos);
        let to_frame = read_u16_le(data, pos + 2);
        let loop_dir_byte = data[pos + 4];
        let repeat = read_u16_le(data, pos + 5);
        let (raw_name, next_pos) = read_ase_string(data, pos + 17)?;
        pos = next_pos;

        if from_frame > to_frame || to_frame >= frame_count {
            return Err(AssetError::parse(
                "aseprite",
                format!(
                    "tag '{raw_name}' frame range [{from_frame}..={to_frame}] out of bounds for {frame_count} frames"
                ),
            ));
        }

        let direction = match loop_dir_byte {
            0 => "forward",
            1 => "reverse",
            2 => "pingpong",
            3 => "pingpong_reverse",
            _ => "forward",
        }
        .to_owned();

        let looping = repeat != 1;
        let name = sanitize_symbol_name(&raw_name, &format!("tag_{tag_idx}"));
        tags.push(AseTag {
            name,
            from_frame,
            to_frame,
            direction,
            looping,
        });
    }
    Ok(())
}

fn parse_slice_chunk(data: &[u8], slice_pivots: &mut Vec<AseSlicePivotKey>) -> AssetResult<()> {
    if data.len() < 12 {
        return Err(AssetError::parse("aseprite", "truncated slice chunk"));
    }
    let num_keys = read_u32_le(data, 0) as usize;
    let flags = read_u32_le(data, 4);
    let (_name, mut pos) = read_ase_string(data, 12)?;
    let has_9patch = (flags & 1) != 0;
    let has_pivot = (flags & 2) != 0;

    if num_keys > usize::from(MAX_ASEPRITE_FRAMES) * 4 {
        return Err(AssetError::memory_limit(
            "aseprite slice keys",
            num_keys as u64,
            u64::from(MAX_ASEPRITE_FRAMES) * 4,
        ));
    }

    for _ in 0..num_keys {
        let key_size = 20 + if has_9patch { 16 } else { 0 } + if has_pivot { 8 } else { 0 };
        if pos + key_size > data.len() {
            return Err(AssetError::parse("aseprite", "truncated slice key"));
        }
        let frame_number = read_u32_le(data, pos);
        let origin_x = read_i32_le(data, pos + 4);
        let origin_y = read_i32_le(data, pos + 8);
        pos += 20;
        if has_9patch {
            pos += 16;
        }
        if has_pivot {
            let px = read_i32_le(data, pos);
            let py = read_i32_le(data, pos + 4);
            pos += 8;
            slice_pivots.push(AseSlicePivotKey {
                frame_number,
                pivot_px: [
                    canonicalize_zero_f32(origin_x.saturating_add(px) as f32),
                    canonicalize_zero_f32(origin_y.saturating_add(py) as f32),
                ],
            });
        }
    }
    Ok(())
}

struct ResolvedCel<'a> {
    x: i16,
    y: i16,
    width: u32,
    height: u32,
    pixels: &'a [u8],
}

fn resolve_cel_pixels<'a>(
    frames: &'a [AseFrame],
    current_frame: usize,
    cel: &'a AseCel,
) -> AssetResult<Option<ResolvedCel<'a>>> {
    match &cel.content {
        AseCelContent::Pixels {
            width,
            height,
            raw_pixels,
        } => Ok(Some(ResolvedCel {
            x: cel.x,
            y: cel.y,
            width: *width,
            height: *height,
            pixels: raw_pixels.as_slice(),
        })),
        AseCelContent::Linked { target_frame } => {
            let mut visited = 0usize;
            let mut target = usize::from(*target_frame);
            let layer_index = cel.layer_index;
            loop {
                if visited >= 16 {
                    return Err(AssetError::parse(
                        "aseprite",
                        "linked cel cycle or excessive chain depth",
                    ));
                }
                visited += 1;
                if target >= frames.len() || target == current_frame {
                    return Err(AssetError::parse(
                        "aseprite",
                        format!("linked cel target frame {target} is invalid"),
                    ));
                }
                let Some(found) = frames[target]
                    .cels
                    .iter()
                    .find(|c| c.layer_index == layer_index)
                else {
                    return Ok(None);
                };
                match &found.content {
                    AseCelContent::Pixels {
                        width,
                        height,
                        raw_pixels,
                    } => {
                        return Ok(Some(ResolvedCel {
                            x: found.x,
                            y: found.y,
                            width: *width,
                            height: *height,
                            pixels: raw_pixels.as_slice(),
                        }));
                    }
                    AseCelContent::Linked { target_frame: next } => {
                        target = usize::from(*next);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn composite_cel_rgba(
    dst: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    cel_x: i16,
    cel_y: i16,
    cel_w: u32,
    cel_h: u32,
    cel_pixels: &[u8],
    color_depth: u16,
    palette: &[[u8; 4]],
    transparent_index: u8,
    is_background: bool,
    opacity: u8,
) {
    if opacity == 0 || cel_w == 0 || cel_h == 0 {
        return;
    }
    let cw = canvas_w as i32;
    let ch = canvas_h as i32;
    let cx0 = i32::from(cel_x);
    let cy0 = i32::from(cel_y);

    for sy in 0..cel_h {
        let dy = cy0 + (sy as i32);
        if dy < 0 || dy >= ch {
            continue;
        }
        for sx in 0..cel_w {
            let dx = cx0 + (sx as i32);
            if dx < 0 || dx >= cw {
                continue;
            }
            let src_idx = (sy as usize) * (cel_w as usize) + (sx as usize);
            let [sr, sg, sb, sa_raw] = match color_depth {
                32 => {
                    let o = src_idx * 4;
                    [
                        cel_pixels[o],
                        cel_pixels[o + 1],
                        cel_pixels[o + 2],
                        cel_pixels[o + 3],
                    ]
                }
                16 => {
                    let o = src_idx * 2;
                    let g = cel_pixels[o];
                    let a = cel_pixels[o + 1];
                    [g, g, g, a]
                }
                8 => {
                    let idx = cel_pixels[src_idx];
                    if !is_background && idx == transparent_index {
                        [0, 0, 0, 0]
                    } else {
                        palette
                            .get(usize::from(idx))
                            .copied()
                            .unwrap_or([0, 0, 0, 255])
                    }
                }
                _ => [0, 0, 0, 0],
            };

            let sa = ((u32::from(sa_raw) * u32::from(opacity) + 127) / 255) as u8;
            if sa == 0 {
                continue;
            }
            let dst_off = ((dy as usize) * (canvas_w as usize) + (dx as usize)) * 4;
            let da = dst[dst_off + 3];
            if sa == 255 || da == 0 {
                dst[dst_off] = sr;
                dst[dst_off + 1] = sg;
                dst[dst_off + 2] = sb;
                dst[dst_off + 3] = sa;
            } else {
                let sa_f = f32::from(sa) / 255.0;
                let da_f = f32::from(da) / 255.0;
                let out_a = sa_f + da_f * (1.0 - sa_f);
                if out_a > 0.0 {
                    let blend = |s: u8, d: u8| -> u8 {
                        let c = (f32::from(s) * sa_f + f32::from(d) * da_f * (1.0 - sa_f)) / out_a;
                        c.round().clamp(0.0, 255.0) as u8
                    };
                    dst[dst_off] = blend(sr, dst[dst_off]);
                    dst[dst_off + 1] = blend(sg, dst[dst_off + 1]);
                    dst[dst_off + 2] = blend(sb, dst[dst_off + 2]);
                    dst[dst_off + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

/// Blits `frame_rgba` (`w x h`) into `atlas_buf` (`atlas_w x atlas_h`) at `(dst_x, dst_y)` and
/// extrudes edge pixels outward by `padding` pixels on all sides and corners to prevent texture
/// bleeding.
#[allow(clippy::too_many_arguments)]
fn blit_with_edge_extrusion(
    atlas_buf: &mut [u8],
    atlas_w: u32,
    atlas_h: u32,
    frame_rgba: &[u8],
    w: u32,
    h: u32,
    dst_x: u32,
    dst_y: u32,
    padding: u32,
) {
    let x_start = dst_x.saturating_sub(padding);
    let y_start = dst_y.saturating_sub(padding);
    let x_end = (dst_x + w + padding).min(atlas_w);
    let y_end = (dst_y + h + padding).min(atlas_h);

    for ay in y_start..y_end {
        let sy = ay.clamp(dst_y, dst_y + h - 1) - dst_y;
        for ax in x_start..x_end {
            let sx = ax.clamp(dst_x, dst_x + w - 1) - dst_x;
            let src_off = ((sy as usize) * (w as usize) + (sx as usize)) * 4;
            let dst_off = ((ay as usize) * (atlas_w as usize) + (ax as usize)) * 4;
            atlas_buf[dst_off..dst_off + 4].copy_from_slice(&frame_rgba[src_off..src_off + 4]);
        }
    }
}

fn resolve_frame_pivot(
    slice_pivots: &[AseSlicePivotKey],
    frame_idx: u32,
    default_pivot: [f32; 2],
) -> [f32; 2] {
    let mut best: Option<AseSlicePivotKey> = None;
    for &key in slice_pivots {
        if key.frame_number <= frame_idx && best.is_none_or(|b| key.frame_number >= b.frame_number)
        {
            best = Some(key);
        }
    }
    best.map_or(default_pivot, |k| k.pivot_px)
}

fn read_ase_string(data: &[u8], offset: usize) -> AssetResult<(String, usize)> {
    if offset + 2 > data.len() {
        return Err(AssetError::parse(
            "aseprite",
            "truncated Aseprite STRING length",
        ));
    }
    let len = usize::from(read_u16_le(data, offset));
    let start = offset + 2;
    let end = start + len;
    if end > data.len() {
        return Err(AssetError::parse(
            "aseprite",
            "truncated Aseprite STRING bytes",
        ));
    }
    let s = String::from_utf8(data[start..end].to_vec())
        .map_err(|err| AssetError::parse("aseprite", format!("invalid UTF-8 string: {err}")))?;
    Ok((s, end))
}

fn sanitized_sprite_stem(asset_id: &str) -> String {
    let file_name = asset_id.rsplit('/').next().unwrap_or("sprite");
    let stem = file_name
        .rsplit_once('.')
        .map_or(file_name, |(prefix, _)| prefix);
    sanitize_symbol_name(stem, "sprite")
}

fn sanitize_symbol_name(raw: &str, fallback: &str) -> String {
    let trimmed = raw.trim();
    if validate_symbol_identifier(trimmed).is_ok() {
        return trimmed.to_owned();
    }
    let mut cleaned: String = trimmed
        .chars()
        .filter(|c| !c.is_control())
        .take(MAX_SYMBOL_IDENTIFIER_LEN.saturating_sub(8))
        .collect();
    if cleaned.is_empty() {
        cleaned = fallback.to_owned();
    }
    cleaned
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline]
fn read_i16_le(bytes: &[u8], offset: usize) -> i16 {
    i16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn read_i32_le(bytes: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Lightweight header-only peek used by `AssetPipeline` to classify heavy `.aseprite` sprites.
pub(crate) fn peek_aseprite_heavy(raw_bytes: &[u8]) -> bool {
    if raw_bytes.len() < ASEPRITE_HEADER_SIZE || read_u16_le(raw_bytes, 4) != ASEPRITE_MAGIC {
        return false;
    }
    let frames = u32::from(read_u16_le(raw_bytes, 6));
    let w = u32::from(read_u16_le(raw_bytes, 8));
    let h = u32::from(read_u16_le(raw_bytes, 10));
    w >= 2048 || h >= 2048 || w.saturating_mul(h).saturating_mul(frames) >= 2048 * 2048
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cooked::{
        KTX2_SUPERCOMPRESSION_NONE, KTX2_SUPERCOMPRESSION_ZSTD, Ktx2HeaderSummary,
    };
    use crate::manifest::{MANIFEST_TARGET_MAX_TOKENS, estimate_manifest_tokens};
    use crate::options::IngestOptions;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;
    use std::path::PathBuf;

    fn write_ase_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn wrap_chunk(chunk_type: u16, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(6 + body.len());
        out.extend_from_slice(&((6 + body.len()) as u32).to_le_bytes());
        out.extend_from_slice(&chunk_type.to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    fn make_layer_chunk(name: &str, visible: bool) -> Vec<u8> {
        let mut body = Vec::new();
        let flags: u16 = if visible { 1 } else { 0 };
        body.extend_from_slice(&flags.to_le_bytes()); // flags
        body.extend_from_slice(&0_u16.to_le_bytes()); // layer_type = Normal
        body.extend_from_slice(&0_u16.to_le_bytes()); // child_level
        body.extend_from_slice(&0_u16.to_le_bytes()); // default w
        body.extend_from_slice(&0_u16.to_le_bytes()); // default h
        body.extend_from_slice(&0_u16.to_le_bytes()); // blend_mode
        body.push(255); // opacity
        body.extend_from_slice(&[0u8; 3]); // reserved
        write_ase_string(&mut body, name);
        wrap_chunk(CHUNK_LAYER, &body)
    }

    fn make_zlib_cel_chunk(layer_idx: u16, w: u16, h: u16, rgba: &[u8]) -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(rgba).unwrap();
        let compressed = enc.finish().unwrap();

        let mut body = Vec::new();
        body.extend_from_slice(&layer_idx.to_le_bytes());
        body.extend_from_slice(&0_i16.to_le_bytes()); // x
        body.extend_from_slice(&0_i16.to_le_bytes()); // y
        body.push(255); // opacity
        body.extend_from_slice(&2_u16.to_le_bytes()); // cel_type = Compressed
        body.extend_from_slice(&0_i16.to_le_bytes()); // z_index
        body.extend_from_slice(&[0u8; 5]); // reserved
        body.extend_from_slice(&w.to_le_bytes());
        body.extend_from_slice(&h.to_le_bytes());
        body.extend_from_slice(&compressed);
        wrap_chunk(CHUNK_CEL, &body)
    }

    fn make_tags_chunk(tags: &[(&str, u16, u16, u8, u16)]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        body.extend_from_slice(&[0u8; 8]);
        for &(name, from, to, dir, repeat) in tags {
            body.extend_from_slice(&from.to_le_bytes());
            body.extend_from_slice(&to.to_le_bytes());
            body.push(dir);
            body.extend_from_slice(&repeat.to_le_bytes());
            body.extend_from_slice(&[0u8; 6]);
            body.extend_from_slice(&[255, 255, 255]);
            body.push(0);
            write_ase_string(&mut body, name);
        }
        wrap_chunk(CHUNK_TAGS, &body)
    }

    fn make_slice_pivot_chunk(name: &str, px: i32, py: i32) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&1_u32.to_le_bytes()); // num_keys
        body.extend_from_slice(&2_u32.to_le_bytes()); // flags = has_pivot
        body.extend_from_slice(&0_u32.to_le_bytes()); // reserved
        write_ase_string(&mut body, name);
        // Key 0: frame=0, origin=(0,0), size=(16,16), pivot=(px, py)
        body.extend_from_slice(&0_u32.to_le_bytes());
        body.extend_from_slice(&0_i32.to_le_bytes());
        body.extend_from_slice(&0_i32.to_le_bytes());
        body.extend_from_slice(&16_u32.to_le_bytes());
        body.extend_from_slice(&16_u32.to_le_bytes());
        body.extend_from_slice(&px.to_le_bytes());
        body.extend_from_slice(&py.to_le_bytes());
        wrap_chunk(CHUNK_SLICE, &body)
    }

    fn build_aseprite_fixture(
        width: u16,
        height: u16,
        frame_durations: &[u16],
        layer_names: &[&str],
        include_tags: bool,
        pivot: Option<(i32, i32)>,
    ) -> Vec<u8> {
        let mut frames_bytes = Vec::new();
        let pixel_count = usize::from(width) * usize::from(height);

        for (fi, &dur_ms) in frame_durations.iter().enumerate() {
            let mut chunks: Vec<Vec<u8>> = Vec::new();
            if fi == 0 {
                for &lname in layer_names {
                    chunks.push(make_layer_chunk(lname, true));
                }
                if include_tags && frame_durations.len() >= 4 {
                    chunks.push(make_tags_chunk(&[
                        ("idle", 0, 1, 0, 0),
                        ("run", 2, 2, 1, 0),
                        ("attack", 3, 3, 2, 1),
                    ]));
                }
                if let Some((px, py)) = pivot {
                    chunks.push(make_slice_pivot_chunk("pivot", px, py));
                }
            }
            for (li, _) in layer_names.iter().enumerate() {
                let mut rgba = vec![0u8; pixel_count * 4];
                for p in rgba.chunks_exact_mut(4) {
                    p[0] = ((fi * 40 + li * 60) % 255) as u8;
                    p[1] = 128;
                    p[2] = 255;
                    p[3] = 255;
                }
                chunks.push(make_zlib_cel_chunk(li as u16, width, height, &rgba));
            }

            let chunk_data: Vec<u8> = chunks.iter().flatten().copied().collect();
            let frame_size = (16 + chunk_data.len()) as u32;
            frames_bytes.extend_from_slice(&frame_size.to_le_bytes());
            frames_bytes.extend_from_slice(&ASEPRITE_FRAME_MAGIC.to_le_bytes());
            frames_bytes.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
            frames_bytes.extend_from_slice(&dur_ms.to_le_bytes());
            frames_bytes.extend_from_slice(&[0u8; 2]);
            frames_bytes.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
            frames_bytes.extend_from_slice(&chunk_data);
        }

        let mut header = vec![0u8; ASEPRITE_HEADER_SIZE];
        let total_size = (ASEPRITE_HEADER_SIZE + frames_bytes.len()) as u32;
        header[0..4].copy_from_slice(&total_size.to_le_bytes());
        header[4..6].copy_from_slice(&ASEPRITE_MAGIC.to_le_bytes());
        header[6..8].copy_from_slice(&(frame_durations.len() as u16).to_le_bytes());
        header[8..10].copy_from_slice(&width.to_le_bytes());
        header[10..12].copy_from_slice(&height.to_le_bytes());
        header[12..14].copy_from_slice(&32_u16.to_le_bytes()); // RGBA32
        header[14..18].copy_from_slice(&1_u32.to_le_bytes()); // layer opacity valid

        header.extend_from_slice(&frames_bytes);
        header
    }

    fn test_ctx(asset_id: &str, options: IngestOptions) -> IngestContext {
        IngestContext::new(
            PathBuf::from("/tmp/tethys_ase_test"),
            asset_id,
            "b3_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            options,
        )
    }

    #[test]
    fn aseprite_multi_layer_tags_pivot_and_hd2d_warning() {
        let bytes = build_aseprite_fixture(
            16,
            16,
            &[100, 150, 83, 50],
            &["body", "Normal", "Emissive"],
            true,
            Some((8, 15)),
        );

        let ctx = test_ctx(
            "sprites/hero.aseprite",
            IngestOptions {
                project_profile: AssetProjectProfile::Hd2D,
                ..IngestOptions::default()
            },
        );
        let res = ingest_aseprite(&ctx, &bytes).unwrap();
        assert!(res.manifest.warnings.is_empty());
        let pruned = res
            .manifest
            .pruned_for_token_budget(MANIFEST_TARGET_MAX_TOKENS - 1);
        pruned.validate().unwrap();
        assert!(
            estimate_manifest_tokens(&pruned) < MANIFEST_TARGET_MAX_TOKENS,
            "pruned manifest tokens ({}) should be < {MANIFEST_TARGET_MAX_TOKENS}",
            estimate_manifest_tokens(&pruned)
        );
        assert_eq!(pruned.sprite, res.manifest.sprite);

        let sp_manifest = res.manifest.sprite.as_ref().unwrap();
        assert_eq!(sp_manifest.frames, 4);
        assert_eq!(sp_manifest.layers, vec!["albedo", "normal", "emissive"]);
        assert_eq!(sp_manifest.tags.len(), 3);
        assert_eq!(sp_manifest.tags[0].name, "idle");
        assert_eq!(sp_manifest.tags[0].frames, 2);
        assert_eq!(sp_manifest.tags[0].duration_ms, 250);
        assert!(sp_manifest.tags[0].looping);
        assert!(!sp_manifest.tags[2].looping);

        let atlas = res.artifacts.atlas.as_ref().unwrap();
        assert_eq!(atlas.padding, ATLAS_PADDING_PX);
        assert_eq!(atlas.sprites.len(), 4);
        assert_eq!(atlas.sprites[0].pivot_px, [8.0, 15.0]);
        assert!(atlas.sprites[0].uv_max[0] > atlas.sprites[0].uv_min[0]);

        let fb = res.artifacts.flipbook.as_ref().unwrap();
        assert_eq!(fb.tags.len(), 3);
        assert_eq!(fb.tags[0].direction, "forward");
        assert_eq!(fb.tags[1].direction, "reverse");
        assert_eq!(fb.tags[2].direction, "pingpong");
        assert_eq!(fb.tags[0].frames[0].duration_ms, 100);
        assert_eq!(fb.tags[0].frames[0].duration_ticks_60hz, 6);
        assert_eq!(fb.tags[0].frames[1].duration_ms, 150);
        assert_eq!(fb.tags[0].frames[1].duration_ticks_60hz, 9);
        assert_eq!(fb.tags[1].frames[0].duration_ms, 83);
        assert_eq!(fb.tags[1].frames[0].duration_ticks_60hz, 5);
        assert_eq!(fb.tags[2].frames[0].duration_ms, 50);
        assert_eq!(fb.tags[2].frames[0].duration_ticks_60hz, 3);

        // Verify all 3 layer KTX2 artifacts are valid and Zstd-compressed in final mode.
        for layer in ["albedo", "normal", "emissive"] {
            let ktx = res.artifacts.layer_textures_ktx2.get(layer).unwrap();
            let hdr = Ktx2HeaderSummary::parse_bytes(ktx).unwrap();
            assert_eq!(hdr.level_count, 1); // Nearest default -> 1 mip level
            assert_eq!(hdr.supercompression_scheme, KTX2_SUPERCOMPRESSION_ZSTD);
        }

        // Fast preview produces uncompressed KTX2 (supercompressionScheme = 0)
        let ctx_preview = test_ctx(
            "sprites/hero.aseprite",
            IngestOptions {
                fast_preview: true,
                ..IngestOptions::default()
            },
        );
        let res_prev = ingest_aseprite(&ctx_preview, &bytes).unwrap();
        let hdr_prev =
            Ktx2HeaderSummary::parse_bytes(&res_prev.artifacts.layer_textures_ktx2["albedo"])
                .unwrap();
        assert_eq!(hdr_prev.supercompression_scheme, KTX2_SUPERCOMPRESSION_NONE);

        // HD-2D sprite WITHOUT normal layer must emit MISSING_NORMAL_MAP_ON_HD2D_SPRITE!
        let no_normal_bytes = build_aseprite_fixture(16, 16, &[100], &["albedo"], false, None);
        let res_warn = ingest_aseprite(&ctx, &no_normal_bytes).unwrap();
        assert_eq!(res_warn.manifest.warnings.len(), 1);
        assert_eq!(
            res_warn.manifest.warnings[0].code,
            AssetWarningCode::MissingNormalMapOnHd2dSprite
        );
        // Default bottom-center pivot [w/2, h] when no slice pivot is present:
        assert_eq!(
            res_warn.artifacts.atlas.as_ref().unwrap().sprites[0].pivot_px,
            [8.0, 16.0]
        );
    }

    #[test]
    fn aseprite_oversized_and_zlib_bomb_rejected_cleanly() {
        // 1. Oversized frame count header (> MAX_ASEPRITE_FRAMES) rejected before allocating
        let mut oversized_frames = vec![0u8; ASEPRITE_HEADER_SIZE];
        oversized_frames[4..6].copy_from_slice(&ASEPRITE_MAGIC.to_le_bytes());
        oversized_frames[6..8].copy_from_slice(&(MAX_ASEPRITE_FRAMES + 1).to_le_bytes());
        oversized_frames[8..10].copy_from_slice(&16_u16.to_le_bytes());
        oversized_frames[10..12].copy_from_slice(&16_u16.to_le_bytes());
        oversized_frames[12..14].copy_from_slice(&32_u16.to_le_bytes());

        let ctx = test_ctx("sprites/bomb.aseprite", IngestOptions::default());
        assert_eq!(
            ingest_aseprite(&ctx, &oversized_frames).unwrap_err().code(),
            "ERR_ASSET_MEMORY_LIMIT"
        );

        // 2. Zlib bomb inside a small declared 4x4 cel: streams >64 MiB of zeros when inflated
        //    from only ~68 KiB of compressed data! Must fail with ERR_ASSET_MEMORY_LIMIT.
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
        let zeros = [0u8; 65536];
        for _ in 0..((MAX_DECOMPRESSED_BYTES / zeros.len()) + 2) {
            enc.write_all(&zeros).unwrap();
        }
        let bomb_zlib = enc.finish().unwrap();

        let mut cel_body = Vec::new();
        cel_body.extend_from_slice(&0_u16.to_le_bytes()); // layer 0
        cel_body.extend_from_slice(&0_i16.to_le_bytes());
        cel_body.extend_from_slice(&0_i16.to_le_bytes());
        cel_body.push(255);
        cel_body.extend_from_slice(&2_u16.to_le_bytes()); // Compressed
        cel_body.extend_from_slice(&0_i16.to_le_bytes());
        cel_body.extend_from_slice(&[0u8; 5]);
        cel_body.extend_from_slice(&4_u16.to_le_bytes()); // claims 4x4
        cel_body.extend_from_slice(&4_u16.to_le_bytes());
        cel_body.extend_from_slice(&bomb_zlib);

        let layer_chunk = make_layer_chunk("albedo", true);
        let cel_chunk = wrap_chunk(CHUNK_CEL, &cel_body);
        let chunk_data: Vec<u8> = [layer_chunk, cel_chunk].concat();

        let mut frame = Vec::new();
        frame.extend_from_slice(&((16 + chunk_data.len()) as u32).to_le_bytes());
        frame.extend_from_slice(&ASEPRITE_FRAME_MAGIC.to_le_bytes());
        frame.extend_from_slice(&2_u16.to_le_bytes());
        frame.extend_from_slice(&100_u16.to_le_bytes());
        frame.extend_from_slice(&[0u8; 2]);
        frame.extend_from_slice(&2_u32.to_le_bytes());
        frame.extend_from_slice(&chunk_data);

        let mut bomb_file = vec![0u8; ASEPRITE_HEADER_SIZE];
        let total = (ASEPRITE_HEADER_SIZE + frame.len()) as u32;
        bomb_file[0..4].copy_from_slice(&total.to_le_bytes());
        bomb_file[4..6].copy_from_slice(&ASEPRITE_MAGIC.to_le_bytes());
        bomb_file[6..8].copy_from_slice(&1_u16.to_le_bytes());
        bomb_file[8..10].copy_from_slice(&16_u16.to_le_bytes());
        bomb_file[10..12].copy_from_slice(&16_u16.to_le_bytes());
        bomb_file[12..14].copy_from_slice(&32_u16.to_le_bytes());
        bomb_file.extend_from_slice(&frame);

        assert_eq!(
            ingest_aseprite(&ctx, &bomb_file).unwrap_err().code(),
            "ERR_ASSET_MEMORY_LIMIT"
        );
    }

    #[test]
    fn multi_cel_cumulative_zlib_bomb_rejected_with_memory_limit() {
        // Compress a single valid 4096x4096 RGBA32 (64 MiB) zero-filled buffer once (~65 KiB
        // compressed), then embed 4 such cels in a tiny ~260 KiB `.aseprite` file (256 MiB total
        // uncompressed). Cumulative decoded-cel accounting MUST reject on the 2nd cel BEFORE
        // allocating or decompressing it!
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
        let zeros = [0u8; 65536];
        let cel_bytes = (4096usize) * (4096usize) * 4;
        for _ in 0..(cel_bytes / zeros.len()) {
            enc.write_all(&zeros).unwrap();
        }
        let compressed_4k_cel = enc.finish().unwrap();

        let make_4k_cel_chunk = |layer_idx: u16| -> Vec<u8> {
            let mut body = Vec::new();
            body.extend_from_slice(&layer_idx.to_le_bytes());
            body.extend_from_slice(&0_i16.to_le_bytes());
            body.extend_from_slice(&0_i16.to_le_bytes());
            body.push(255);
            body.extend_from_slice(&2_u16.to_le_bytes()); // Compressed
            body.extend_from_slice(&0_i16.to_le_bytes());
            body.extend_from_slice(&[0u8; 5]);
            body.extend_from_slice(&4096_u16.to_le_bytes());
            body.extend_from_slice(&4096_u16.to_le_bytes());
            body.extend_from_slice(&compressed_4k_cel);
            wrap_chunk(CHUNK_CEL, &body)
        };

        let mut chunks: Vec<Vec<u8>> = Vec::new();
        for li in 0..4u16 {
            chunks.push(make_layer_chunk(&format!("layer_{li}"), true));
        }
        for li in 0..4u16 {
            chunks.push(make_4k_cel_chunk(li));
        }
        let chunk_data: Vec<u8> = chunks.iter().flatten().copied().collect();

        let mut frame = Vec::new();
        frame.extend_from_slice(&((16 + chunk_data.len()) as u32).to_le_bytes());
        frame.extend_from_slice(&ASEPRITE_FRAME_MAGIC.to_le_bytes());
        frame.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
        frame.extend_from_slice(&100_u16.to_le_bytes());
        frame.extend_from_slice(&[0u8; 2]);
        frame.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        frame.extend_from_slice(&chunk_data);

        let mut bomb_file = vec![0u8; ASEPRITE_HEADER_SIZE];
        let total = (ASEPRITE_HEADER_SIZE + frame.len()) as u32;
        bomb_file[0..4].copy_from_slice(&total.to_le_bytes());
        bomb_file[4..6].copy_from_slice(&ASEPRITE_MAGIC.to_le_bytes());
        bomb_file[6..8].copy_from_slice(&1_u16.to_le_bytes());
        bomb_file[8..10].copy_from_slice(&16_u16.to_le_bytes());
        bomb_file[10..12].copy_from_slice(&16_u16.to_le_bytes());
        bomb_file[12..14].copy_from_slice(&32_u16.to_le_bytes());
        bomb_file.extend_from_slice(&frame);

        assert!(
            bomb_file.len() < 1024 * 1024,
            "multi-cel zlib bomb fixture should stay small (< 1 MiB), got {}",
            bomb_file.len()
        );

        let ctx = test_ctx("sprites/multi_cel_bomb.aseprite", IngestOptions::default());
        assert_eq!(
            ingest_aseprite(&ctx, &bomb_file).unwrap_err().code(),
            "ERR_ASSET_MEMORY_LIMIT"
        );
    }

    #[test]
    fn aseprite_excessive_cels_per_frame_and_hostile_slice_pivot_overflow_handled() {
        // 1. Per-frame cel count > MAX_ASEPRITE_LAYERS rejected cleanly with ERR_ASSET_MEMORY_LIMIT
        let mut chunks: Vec<Vec<u8>> = vec![make_layer_chunk("albedo", true)];
        let tiny_px = [255u8; 4];
        for _ in 0..=MAX_ASEPRITE_LAYERS {
            chunks.push(make_zlib_cel_chunk(0, 1, 1, &tiny_px));
        }
        let chunk_data: Vec<u8> = chunks.iter().flatten().copied().collect();
        let mut frame = Vec::new();
        frame.extend_from_slice(&((16 + chunk_data.len()) as u32).to_le_bytes());
        frame.extend_from_slice(&ASEPRITE_FRAME_MAGIC.to_le_bytes());
        frame.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
        frame.extend_from_slice(&100_u16.to_le_bytes());
        frame.extend_from_slice(&[0u8; 2]);
        frame.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        frame.extend_from_slice(&chunk_data);

        let mut too_many_cels = vec![0u8; ASEPRITE_HEADER_SIZE];
        let total = (ASEPRITE_HEADER_SIZE + frame.len()) as u32;
        too_many_cels[0..4].copy_from_slice(&total.to_le_bytes());
        too_many_cels[4..6].copy_from_slice(&ASEPRITE_MAGIC.to_le_bytes());
        too_many_cels[6..8].copy_from_slice(&1_u16.to_le_bytes());
        too_many_cels[8..10].copy_from_slice(&4_u16.to_le_bytes());
        too_many_cels[10..12].copy_from_slice(&4_u16.to_le_bytes());
        too_many_cels[12..14].copy_from_slice(&32_u16.to_le_bytes());
        too_many_cels.extend_from_slice(&frame);

        let ctx = test_ctx("sprites/too_many_cels.aseprite", IngestOptions::default());
        assert_eq!(
            ingest_aseprite(&ctx, &too_many_cels).unwrap_err().code(),
            "ERR_ASSET_MEMORY_LIMIT"
        );

        // 2. Hostile i32::MAX slice origin + pivot saturates cleanly instead of overflowing in debug
        let mut slice_body = Vec::new();
        slice_body.extend_from_slice(&1_u32.to_le_bytes()); // num_keys
        slice_body.extend_from_slice(&2_u32.to_le_bytes()); // flags = has_pivot
        slice_body.extend_from_slice(&0_u32.to_le_bytes()); // reserved
        write_ase_string(&mut slice_body, "hostile_pivot");
        slice_body.extend_from_slice(&0_u32.to_le_bytes()); // frame 0
        slice_body.extend_from_slice(&i32::MAX.to_le_bytes()); // origin_x
        slice_body.extend_from_slice(&i32::MIN.to_le_bytes()); // origin_y
        slice_body.extend_from_slice(&16_u32.to_le_bytes());
        slice_body.extend_from_slice(&16_u32.to_le_bytes());
        slice_body.extend_from_slice(&i32::MAX.to_le_bytes()); // pivot_x
        slice_body.extend_from_slice(&i32::MIN.to_le_bytes()); // pivot_y

        let mut pivots = Vec::new();
        parse_slice_chunk(&slice_body, &mut pivots).unwrap();
        assert_eq!(pivots.len(), 1);
        assert_eq!(pivots[0].pivot_px, [i32::MAX as f32, i32::MIN as f32]);
    }
}
