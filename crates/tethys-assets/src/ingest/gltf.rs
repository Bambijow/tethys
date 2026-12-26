//! Pure-Rust sandboxed glTF 2.0 / GLB quarantine, external URI confinement, Y-up metric scene
//! hierarchy baking, MikkTSpace tangent generation, skeleton/socket/animation extraction,
//! automatic quality warnings (`RFC-005 §5`), and `< 250`-token semantic manifest emission.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read as _;
use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64_STD, STANDARD_NO_PAD as BASE64_NO_PAD};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use serde_json::Value;
use tethys_core::math::canonicalize_zero_f32;

use crate::cooked::{
    AnimChannelTrack, AnimInterpolation, AnimMarker, AnimTargetProperty, CookedAnimClip,
    CookedAnimSet, CookedJoint, CookedMesh, CookedMeshLod, CookedSkeleton, CookedSubmesh,
    CookedVertex,
};
use crate::error::{AssetError, AssetResult};
use crate::ingest::collider::{
    MeshTopologySummary, analyze_mesh_topology, bake_collider, select_default_collider_mode,
};
use crate::ingest::mesh_opt::{
    build_lod_chain, canonicalize_vertex, generate_mikktspace_tangents, normalize_skin_weights,
};
use crate::ingest::sdf::bake_mesh_sdf;
use crate::ingest::{CookedAssetArtifacts, IngestContext, IngestFormatResult};
use crate::manifest::{
    AnimMarkerManifest, AnimationManifest, AssetKind, AssetManifest, AssetWarning,
    AssetWarningCode, Bounds3M, LodSummary, SkeletonManifest,
};
use crate::options::{
    DEFAULT_VHACD_MAX_HULLS, normalize_and_validate_asset_path, validate_symbol_identifier,
};

/// Maximum permitted byte size (`64 MiB`) of any single `.glb` `BIN` chunk, `data:` URI buffer,
/// or external `.bin` / image resource.
pub const MAX_GLB_BUFFER_BYTES: usize = 64 * 1024 * 1024;

/// Maximum permitted cumulative byte size (`128 MiB`) across all buffers and external/embedded
/// images referenced by a single `.gltf` / `.glb` asset.
pub const MAX_CUMULATIVE_GLTF_BUFFER_BYTES: usize = 128 * 1024 * 1024;

/// Maximum permitted vertex count (`4_000_000`) across all primitives in a single ingested mesh.
const MAX_GLTF_TOTAL_VERTICES: usize = 4_000_000;

/// Maximum permitted scene-graph recursion depth (`256`) to guard against malformed deep trees.
const MAX_SCENE_GRAPH_DEPTH: usize = 256;

const MIN_NODE_MATRIX_ABS_DET: f32 = 1e-12;
const EXTREME_SCALE_MAX_M: f32 = 100.0;
const EXTREME_SCALE_MIN_M: f32 = 0.01;
const SMALL_PROP_MAX_EXTENT_M: f32 = 2.0;
const HIGH_DENSITY_SMALL_PROP_TRIS: u32 = 10_000;
const HIGH_DENSITY_MIN_TRIS_FLOOR: u32 = 64;
const HIGH_DENSITY_TRIS_PER_M3: f32 = 25_000.0;

/// Quarantines, validates, normalizes, optimizes (`LOD0..=LOD3`), bakes Rapier 3D colliders, and
/// cooks a `.glb` or `.gltf` 3D asset without ever invoking `gltf::import(path)`.
pub fn ingest_gltf(ctx: &IngestContext, raw_bytes: &[u8]) -> AssetResult<IngestFormatResult> {
    if raw_bytes.is_empty() {
        return Err(AssetError::unsupported_format(
            "gltf",
            format!(
                "empty 0-byte payload is not a valid glTF 2.0 or GLB container for '{}'",
                ctx.asset_id
            ),
        ));
    }
    if raw_bytes.len() > MAX_CUMULATIVE_GLTF_BUFFER_BYTES {
        return Err(AssetError::memory_limit(
            "gltf raw input",
            raw_bytes.len() as u64,
            MAX_CUMULATIVE_GLTF_BUFFER_BYTES as u64,
        ));
    }

    ctx.options.validate()?;
    let norm_asset_id = normalize_and_validate_asset_path(&ctx.asset_id)?;

    // Pre-scan binary GLB chunk headers and JSON URI/size bounds BEFORE `Gltf::from_slice`.
    preflight_glb_chunk_bounds(raw_bytes)?;
    preflight_gltf_json_uris_and_limits(&norm_asset_id, raw_bytes)?;

    let gltf = gltf::Gltf::from_slice(raw_bytes)
        .map_err(|err| AssetError::parse("gltf", err.to_string()))?;
    let doc = &gltf.document;

    let mut dependency_set = BTreeSet::new();
    let mut cumulative_bytes = 0_usize;

    let buffers = load_sandboxed_buffers(
        ctx,
        &norm_asset_id,
        doc,
        gltf.blob.as_deref(),
        &mut dependency_set,
        &mut cumulative_bytes,
    )?;

    validate_and_track_images(
        ctx,
        &norm_asset_id,
        doc,
        &buffers,
        &mut dependency_set,
        &mut cumulative_bytes,
    )?;

    validate_buffer_views_and_accessors(doc, &buffers)?;

    let global_scale = canonicalize_zero_f32(ctx.options.scale_override.unwrap_or(1.0));
    let scene_graph = extract_validated_scene_graph(doc)?;

    // Determine whether this document defines any skins to classify `MeshRigged` vs `MeshStatic`.
    let has_skins = doc.skins().len() > 0;
    let kind = if has_skins {
        AssetKind::MeshRigged
    } else {
        AssetKind::MeshStatic
    };

    let (cooked_skeleton, skeleton_manifest, node_to_joint, skin_joint_remaps) = if has_skins {
        let (skel, skel_man, map, remaps) =
            extract_skeleton_and_sockets(doc, &buffers, &scene_graph, global_scale)?;
        (Some(skel), Some(skel_man), map, remaps)
    } else {
        (None, None, BTreeMap::new(), Vec::new())
    };

    let (raw_lod0, materials) = extract_normalized_lod0(
        doc,
        &buffers,
        &scene_graph,
        kind,
        &node_to_joint,
        &skin_joint_remaps,
        global_scale,
    )?;

    let lods = build_lod_chain(&raw_lod0, ctx.options.fast_preview)?;
    let lod0_ref = lods
        .first()
        .ok_or_else(|| AssetError::parse("gltf", "mesh LOD builder returned an empty LOD chain"))?;
    if lod0_ref.vertices.is_empty() || lod0_ref.indices.is_empty() {
        return Err(AssetError::parse(
            "gltf",
            "glTF asset contains zero valid non-degenerate triangles",
        ));
    }

    let collider_positions: Vec<[f32; 3]> = lod0_ref.vertices.iter().map(|v| v.pos).collect();
    let collider_indices: Vec<[u32; 3]> = lod0_ref
        .indices
        .chunks_exact(3)
        .map(|tri| [tri[0], tri[1], tri[2]])
        .collect();

    let topo = analyze_mesh_topology(&collider_positions, &collider_indices)?;

    let effective_collider_mode = match ctx.options.collider_mode {
        Some(explicit) => explicit,
        None => select_default_collider_mode(kind, &collider_positions, &collider_indices)?,
    };
    let vhacd_max_hulls = ctx
        .options
        .vhacd_max_hulls
        .unwrap_or(DEFAULT_VHACD_MAX_HULLS);
    let (cooked_collider, collider_manifest) = bake_collider(
        &collider_positions,
        &collider_indices,
        effective_collider_mode,
        vhacd_max_hulls,
    )?;

    let cooked_mesh = CookedMesh {
        lods,
        materials: materials.clone(),
        bounds_min: topo.bounds_min,
        bounds_max: topo.bounds_max,
    };
    cooked_mesh.validate()?;

    // Defer local SDF baking out of `CookQuality::Preview` (`fast_preview: true`) so foreground
    // preview ingestion stays snappy while generation-fenced background Final upgrades cook
    // `sdf.tsdf` and publish the upgraded manifest.
    let cooked_sdf = if ctx.options.fast_preview {
        None
    } else {
        Some(bake_mesh_sdf(
            &collider_positions,
            &collider_indices,
            &topo,
        )?)
    };

    let (cooked_animations, animation_manifests) =
        extract_animations(doc, &buffers, &node_to_joint, global_scale)?;

    let lod_summaries: Vec<LodSummary> = cooked_mesh
        .lods
        .iter()
        .map(|lod| LodSummary {
            level: lod.level,
            triangles: lod.triangle_count(),
        })
        .collect();

    let lod0_triangles = cooked_mesh.lods[0].triangle_count();
    let warnings = build_automatic_warnings(kind, &topo, lod0_triangles);

    let mut cooked_artifacts = BTreeMap::new();
    cooked_artifacts.insert("mesh".to_owned(), ctx.cooked_relative_path("mesh.tmesh"));
    if cooked_collider.is_some() {
        cooked_artifacts.insert(
            "collider".to_owned(),
            ctx.cooked_relative_path("collider.tcol"),
        );
    }
    if cooked_sdf.is_some() {
        cooked_artifacts.insert("sdf".to_owned(), ctx.cooked_relative_path("sdf.tsdf"));
    }
    if cooked_skeleton.is_some() {
        cooked_artifacts.insert(
            "skeleton".to_owned(),
            ctx.cooked_relative_path("skeleton.tskel"),
        );
    }
    if cooked_animations.is_some() {
        cooked_artifacts.insert(
            "animations".to_owned(),
            ctx.cooked_relative_path("animations.tanim"),
        );
    }

    let bounds_m = Bounds3M::from_min_max(topo.bounds_min, topo.bounds_max);
    let pivot = classify_pivot(topo.bounds_min, topo.bounds_max);

    let manifest = AssetManifest {
        asset_id: norm_asset_id,
        content_hash: ctx.content_hash.clone(),
        kind,
        cook_quality: ctx.cook_quality(),
        bounds_m: Some(bounds_m),
        pivot: Some(pivot),
        lods: lod_summaries,
        collider: Some(collider_manifest),
        materials,
        skeleton: skeleton_manifest,
        animations: animation_manifests,
        sprite: None,
        texture: None,
        audio: None,
        cooked_artifacts,
        warnings,
    };
    manifest.validate()?;

    let artifacts = CookedAssetArtifacts {
        mesh: Some(cooked_mesh),
        skeleton: cooked_skeleton,
        animations: cooked_animations,
        collider: cooked_collider,
        sdf: cooked_sdf,
        ..CookedAssetArtifacts::default()
    };

    Ok(IngestFormatResult {
        manifest,
        artifacts,
        dependency_paths: dependency_set.into_iter().collect(),
    })
}

// =============================================================================
// 1. Sandboxed Buffer & Image Loading (`MAX_GLB_BUFFER_BYTES` & Path Hygiene)
// =============================================================================

fn preflight_glb_chunk_bounds(raw_bytes: &[u8]) -> AssetResult<()> {
    if raw_bytes.len() < 12 || &raw_bytes[0..4] != b"glTF" {
        return Ok(());
    }
    let total_declared =
        u32::from_le_bytes([raw_bytes[8], raw_bytes[9], raw_bytes[10], raw_bytes[11]]) as usize;
    if total_declared > MAX_CUMULATIVE_GLTF_BUFFER_BYTES {
        return Err(AssetError::memory_limit(
            "glb header total length",
            total_declared as u64,
            MAX_CUMULATIVE_GLTF_BUFFER_BYTES as u64,
        ));
    }

    let mut offset = 12_usize;
    while offset.saturating_add(8) <= raw_bytes.len() {
        let chunk_len = u32::from_le_bytes([
            raw_bytes[offset],
            raw_bytes[offset + 1],
            raw_bytes[offset + 2],
            raw_bytes[offset + 3],
        ]) as usize;
        let chunk_type = &raw_bytes[offset + 4..offset + 8];
        if chunk_type == b"BIN\0" && chunk_len > MAX_GLB_BUFFER_BYTES {
            return Err(AssetError::memory_limit(
                "glb BIN chunk",
                chunk_len as u64,
                MAX_GLB_BUFFER_BYTES as u64,
            ));
        }
        if chunk_len > MAX_CUMULATIVE_GLTF_BUFFER_BYTES {
            return Err(AssetError::memory_limit(
                "glb chunk",
                chunk_len as u64,
                MAX_CUMULATIVE_GLTF_BUFFER_BYTES as u64,
            ));
        }
        let Some(next) = offset.checked_add(8).and_then(|o| o.checked_add(chunk_len)) else {
            return Err(AssetError::parse("gltf", "GLB chunk length overflow"));
        };
        offset = next;
    }
    Ok(())
}

fn preflight_gltf_json_uris_and_limits(norm_asset_id: &str, raw_bytes: &[u8]) -> AssetResult<()> {
    if raw_bytes.starts_with(b"glTF") {
        return Ok(());
    }
    let Ok(Value::Object(root)) = serde_json::from_slice::<Value>(raw_bytes) else {
        return Ok(());
    };

    if let Some(buffers) = root.get("buffers").and_then(Value::as_array) {
        let mut declared_cum = 0_u64;
        for (bi, buf_val) in buffers.iter().enumerate() {
            if let Some(uri) = buf_val.get("uri").and_then(Value::as_str)
                && strip_base64_data_uri(uri, "application/")?.is_none()
            {
                let _ = resolve_sandboxed_gltf_relative_uri(norm_asset_id, uri)?;
            }
            if let Some(byte_len) = buf_val.get("byteLength").and_then(Value::as_u64) {
                if byte_len > MAX_GLB_BUFFER_BYTES as u64 {
                    return Err(AssetError::memory_limit(
                        format!("gltf buffer #{bi}"),
                        byte_len,
                        MAX_GLB_BUFFER_BYTES as u64,
                    ));
                }
                declared_cum = declared_cum.saturating_add(byte_len);
                if declared_cum > MAX_CUMULATIVE_GLTF_BUFFER_BYTES as u64 {
                    return Err(AssetError::memory_limit(
                        "gltf cumulative declared buffers",
                        declared_cum,
                        MAX_CUMULATIVE_GLTF_BUFFER_BYTES as u64,
                    ));
                }
            }
        }
    }

    if let Some(images) = root.get("images").and_then(Value::as_array) {
        for img_val in images {
            if let Some(uri) = img_val.get("uri").and_then(Value::as_str)
                && strip_base64_data_uri(uri, "image/")?.is_none()
            {
                let _ = resolve_sandboxed_gltf_relative_uri(norm_asset_id, uri)?;
            }
        }
    }

    Ok(())
}

fn load_sandboxed_buffers(
    ctx: &IngestContext,
    norm_asset_id: &str,
    doc: &gltf::Document,
    glb_blob: Option<&[u8]>,
    dependency_set: &mut BTreeSet<String>,
    cumulative_bytes: &mut usize,
) -> AssetResult<Vec<Vec<u8>>> {
    // Pass 1: enforce per-buffer (64 MiB) and cumulative (128 MiB) declared byte bounds BEFORE
    // decoding `data:` URIs, reading external files, or allocating `Vec`s!
    let mut declared_total = 0_usize;
    let mut buffer_count = 0_usize;
    for buffer in doc.buffers() {
        buffer_count += 1;
        let declared_len = buffer.length();
        if declared_len > MAX_GLB_BUFFER_BYTES {
            return Err(AssetError::memory_limit(
                format!("gltf buffer #{}", buffer.index()),
                declared_len as u64,
                MAX_GLB_BUFFER_BYTES as u64,
            ));
        }
        declared_total = declared_total.saturating_add(declared_len);
        if declared_total > MAX_CUMULATIVE_GLTF_BUFFER_BYTES {
            return Err(AssetError::memory_limit(
                "gltf cumulative declared buffers",
                declared_total as u64,
                MAX_CUMULATIVE_GLTF_BUFFER_BYTES as u64,
            ));
        }
    }

    let mut out = Vec::with_capacity(buffer_count);
    for buffer in doc.buffers() {
        let declared_len = buffer.length();
        let bytes = match buffer.source() {
            gltf::buffer::Source::Bin => {
                let blob = glb_blob.ok_or_else(|| {
                    AssetError::parse(
                        "gltf",
                        format!(
                            "buffer #{} references GLB BIN chunk, but no BIN chunk exists",
                            buffer.index()
                        ),
                    )
                })?;
                if blob.len() > MAX_GLB_BUFFER_BYTES {
                    return Err(AssetError::memory_limit(
                        "glb BIN chunk",
                        blob.len() as u64,
                        MAX_GLB_BUFFER_BYTES as u64,
                    ));
                }
                if blob.len() < declared_len {
                    return Err(AssetError::parse(
                        "gltf",
                        format!(
                            "GLB BIN chunk ({} bytes) is shorter than buffer #{} byteLength ({declared_len})",
                            blob.len(),
                            buffer.index()
                        ),
                    ));
                }
                account_cumulative_bytes(
                    cumulative_bytes,
                    declared_len,
                    "gltf cumulative buffers",
                )?;
                blob[..declared_len].to_vec()
            }
            gltf::buffer::Source::Uri(uri) => {
                if let Some(b64_payload) = strip_base64_data_uri(uri, "application/")? {
                    let decoded = decode_bounded_base64(
                        b64_payload,
                        declared_len,
                        cumulative_bytes,
                        &format!("gltf data: buffer #{}", buffer.index()),
                    )?;
                    if decoded.len() < declared_len {
                        return Err(AssetError::parse(
                            "gltf",
                            format!(
                                "data: URI buffer #{} decoded {} bytes, expected at least {declared_len}",
                                buffer.index(),
                                decoded.len()
                            ),
                        ));
                    }
                    decoded
                } else {
                    let (resolved_rel, disk_bytes) = read_sandboxed_external_resource(
                        ctx,
                        norm_asset_id,
                        uri,
                        cumulative_bytes,
                        &format!("gltf external buffer #{}", buffer.index()),
                    )?;
                    if disk_bytes.len() < declared_len {
                        return Err(AssetError::parse(
                            "gltf",
                            format!(
                                "external buffer '{}' ({} bytes) is shorter than declared byteLength ({declared_len})",
                                resolved_rel,
                                disk_bytes.len()
                            ),
                        ));
                    }
                    dependency_set.insert(resolved_rel);
                    disk_bytes
                }
            }
        };
        out.push(bytes);
    }

    Ok(out)
}

fn validate_and_track_images(
    ctx: &IngestContext,
    norm_asset_id: &str,
    doc: &gltf::Document,
    buffers: &[Vec<u8>],
    dependency_set: &mut BTreeSet<String>,
    cumulative_bytes: &mut usize,
) -> AssetResult<()> {
    for image in doc.images() {
        match image.source() {
            gltf::image::Source::View { view, .. } => {
                let buf = buffers.get(view.buffer().index()).ok_or_else(|| {
                    AssetError::parse(
                        "gltf",
                        format!(
                            "image #{} references missing buffer #{}",
                            image.index(),
                            view.buffer().index()
                        ),
                    )
                })?;
                let end = view.offset().checked_add(view.length()).ok_or_else(|| {
                    AssetError::parse("gltf", "image bufferView offset+length overflow")
                })?;
                if end > buf.len() {
                    return Err(AssetError::parse(
                        "gltf",
                        format!("image #{} bufferView exceeds buffer bounds", image.index()),
                    ));
                }
            }
            gltf::image::Source::Uri { uri, .. } => {
                if let Some(b64_payload) = strip_base64_data_uri(uri, "image/")? {
                    let _ = decode_bounded_base64(
                        b64_payload,
                        0,
                        cumulative_bytes,
                        &format!("gltf data: image #{}", image.index()),
                    )?;
                } else {
                    let (resolved_rel, _bytes) = read_sandboxed_external_resource(
                        ctx,
                        norm_asset_id,
                        uri,
                        cumulative_bytes,
                        &format!("gltf external image #{}", image.index()),
                    )?;
                    dependency_set.insert(resolved_rel);
                }
            }
        }
    }
    Ok(())
}

/// Checks whether `uri` is an RFC 2397 `data:<mime>;base64,<payload>` URI.
///
/// Any other URI containing `:` (such as `http://`, `https://`, `file://`, `C:/`, or malformed
/// `data:` without `;base64,`) is rejected or routed to path validation so external scheme escapes
/// deterministically fail with `ERR_ASSET_INVALID_PATH`.
fn strip_base64_data_uri<'a>(
    uri: &'a str,
    expected_mime_prefix: &str,
) -> AssetResult<Option<&'a str>> {
    if !uri.starts_with("data:") {
        return Ok(None);
    }
    let rest = &uri["data:".len()..];
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(AssetError::invalid_path(
            uri,
            "malformed data: URI missing ',' separator",
        ));
    };
    let Some(mime) = meta.strip_suffix(";base64") else {
        return Err(AssetError::invalid_path(
            uri,
            "only ';base64' data: URIs are permitted in sandboxed glTF ingestion",
        ));
    };
    let mime_lower = mime.to_ascii_lowercase();
    if !mime_lower.is_empty()
        && !mime_lower.starts_with(expected_mime_prefix)
        && !mime_lower.starts_with("application/octet-stream")
        && !mime_lower.starts_with("application/gltf-buffer")
    {
        return Err(AssetError::parse(
            "gltf",
            format!("unsupported data: URI media type '{mime}'"),
        ));
    }
    Ok(Some(
        payload.trim_matches(|c: char| c.is_ascii_whitespace()),
    ))
}

fn decode_bounded_base64(
    b64_payload: &str,
    declared_hint: usize,
    cumulative_bytes: &mut usize,
    context: &str,
) -> AssetResult<Vec<u8>> {
    // Upper bound on decoded byte count BEFORE allocating or running base64 decoder.
    let max_possible_decoded = (b64_payload.len() / 4).saturating_mul(3).saturating_add(3);
    let check_size = declared_hint.max(b64_payload.len().saturating_mul(3) / 4);
    if check_size > MAX_GLB_BUFFER_BYTES || max_possible_decoded > MAX_GLB_BUFFER_BYTES + 16 {
        return Err(AssetError::memory_limit(
            context,
            check_size as u64,
            MAX_GLB_BUFFER_BYTES as u64,
        ));
    }
    if cumulative_bytes.saturating_add(check_size) > MAX_CUMULATIVE_GLTF_BUFFER_BYTES {
        return Err(AssetError::memory_limit(
            context,
            cumulative_bytes.saturating_add(check_size) as u64,
            MAX_CUMULATIVE_GLTF_BUFFER_BYTES as u64,
        ));
    }

    let decoded = BASE64_STD
        .decode(b64_payload)
        .or_else(|_| BASE64_NO_PAD.decode(b64_payload))
        .map_err(|err| AssetError::parse("gltf", format!("invalid base64 in {context}: {err}")))?;

    if decoded.len() > MAX_GLB_BUFFER_BYTES {
        return Err(AssetError::memory_limit(
            context,
            decoded.len() as u64,
            MAX_GLB_BUFFER_BYTES as u64,
        ));
    }
    account_cumulative_bytes(cumulative_bytes, decoded.len(), context)?;
    Ok(decoded)
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_sandboxed_uri(raw_uri: &str) -> AssetResult<String> {
    let bytes = raw_uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(AssetError::invalid_path(
                    raw_uri,
                    "malformed truncated percent-escape in glTF external URI",
                ));
            }
            let (Some(hi), Some(lo)) = (
                decode_hex_nibble(bytes[i + 1]),
                decode_hex_nibble(bytes[i + 2]),
            ) else {
                return Err(AssetError::invalid_path(
                    raw_uri,
                    "malformed non-hex percent-escape in glTF external URI",
                ));
            };
            let decoded_byte = (hi << 4) | lo;
            if decoded_byte < 0x20 || decoded_byte == 0x7F {
                return Err(AssetError::invalid_path(
                    raw_uri,
                    "percent-encoded NUL or ASCII control byte is forbidden in glTF external URIs",
                ));
            }
            if matches!(decoded_byte, b'.' | b'/' | b'\\' | b':') {
                return Err(AssetError::invalid_path(
                    raw_uri,
                    "percent-encoded traversal, separator, or ':' character is forbidden in glTF external URIs",
                ));
            }
            out.push(decoded_byte);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }

    let decoded = String::from_utf8(out).map_err(|_| {
        AssetError::invalid_path(
            raw_uri,
            "percent-decoded glTF external URI is not valid UTF-8",
        )
    })?;

    if decoded.bytes().any(|b| b < 0x20 || b == 0x7F) || decoded.chars().any(char::is_control) {
        return Err(AssetError::invalid_path(
            raw_uri,
            "decoded glTF external URI contains forbidden control characters",
        ));
    }
    if decoded.contains('\\') || decoded.contains(':') || decoded.starts_with('/') {
        return Err(AssetError::invalid_path(
            raw_uri,
            "decoded glTF external URI contains forbidden separator, scheme, or absolute prefix",
        ));
    }
    if decoded.split('/').any(|seg| seg == "..") {
        return Err(AssetError::invalid_path(
            raw_uri,
            "decoded glTF external URI contains forbidden '..' traversal",
        ));
    }

    Ok(decoded)
}

fn resolve_sandboxed_gltf_relative_uri(norm_asset_id: &str, raw_uri: &str) -> AssetResult<String> {
    if raw_uri.is_empty() {
        return Err(AssetError::invalid_path(
            raw_uri,
            "glTF external URI must not be empty",
        ));
    }
    if raw_uri.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(AssetError::invalid_path(
            raw_uri,
            "NUL and ASCII control bytes are forbidden in glTF external URIs",
        ));
    }
    if raw_uri.contains('\\') {
        return Err(AssetError::invalid_path(
            raw_uri,
            "backslashes ('\\') are forbidden in glTF external URIs",
        ));
    }
    if raw_uri.contains(':') {
        return Err(AssetError::invalid_path(
            raw_uri,
            "URI schemes and ':' are forbidden in sandboxed glTF external URIs",
        ));
    }
    if raw_uri.starts_with('/') {
        return Err(AssetError::invalid_path(
            raw_uri,
            "absolute paths are forbidden in sandboxed glTF external URIs",
        ));
    }
    if raw_uri.contains('?') || raw_uri.contains('#') {
        return Err(AssetError::invalid_path(
            raw_uri,
            "query strings and fragments are forbidden in glTF external URIs",
        ));
    }
    if raw_uri.split('/').any(|seg| seg == "..") {
        return Err(AssetError::invalid_path(
            raw_uri,
            "parent traversal ('..') is forbidden in glTF external URIs",
        ));
    }
    // Reject percent-encoded traversal, path-separator, or NUL tricks (`%2e`, `%2f`, `%5c`, `%00`)
    // BEFORE RFC 3986 percent-decoding.
    let lower_uri = raw_uri.to_ascii_lowercase();
    if lower_uri.contains("%2e")
        || lower_uri.contains("%2f")
        || lower_uri.contains("%5c")
        || lower_uri.contains("%00")
    {
        return Err(AssetError::invalid_path(
            raw_uri,
            "percent-encoded traversal, separator, or NUL characters are forbidden in glTF URIs",
        ));
    }

    let decoded_uri = percent_decode_sandboxed_uri(raw_uri)?;
    let clean_sub = normalize_and_validate_asset_path(&decoded_uri)?;
    let joined = match norm_asset_id.rsplit_once('/') {
        Some((parent_dir, _file_name)) if !parent_dir.is_empty() => {
            format!("{parent_dir}/{clean_sub}")
        }
        _ => clean_sub,
    };
    normalize_and_validate_asset_path(&joined)
}

fn read_sandboxed_external_resource(
    ctx: &IngestContext,
    norm_asset_id: &str,
    raw_uri: &str,
    cumulative_bytes: &mut usize,
    context: &str,
) -> AssetResult<(String, Vec<u8>)> {
    let resolved_rel = resolve_sandboxed_gltf_relative_uri(norm_asset_id, raw_uri)?;
    let full_path = ctx.project_root.join(&resolved_rel);
    let label = full_path.display().to_string();

    // Reject symlinks on any intermediate directory or target file inside `project_root`.
    verify_no_symlink_components(&ctx.project_root, &resolved_rel)?;

    let meta = std::fs::symlink_metadata(&full_path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            AssetError::not_found(&resolved_rel)
        } else {
            AssetError::io(&label, err)
        }
    })?;

    if meta.file_type().is_symlink() {
        return Err(AssetError::invalid_path(
            raw_uri,
            "symlink external glTF resources are forbidden",
        ));
    }
    if !meta.is_file() {
        return Err(AssetError::invalid_path(
            raw_uri,
            "external glTF URI does not point to a regular file",
        ));
    }

    // Confirm canonical path remains strictly inside canonical `ctx.project_root`.
    let canon_root = std::fs::canonicalize(&ctx.project_root)
        .map_err(|err| AssetError::io(ctx.project_root.display().to_string(), err))?;
    let canon_target =
        std::fs::canonicalize(&full_path).map_err(|err| AssetError::io(&label, err))?;
    if !canon_target.starts_with(&canon_root) {
        return Err(AssetError::invalid_path(
            raw_uri,
            "resolved glTF dependency escapes project_root",
        ));
    }

    let file_len = meta.len();
    if file_len > MAX_GLB_BUFFER_BYTES as u64 {
        return Err(AssetError::memory_limit(
            context,
            file_len,
            MAX_GLB_BUFFER_BYTES as u64,
        ));
    }
    let next_cum = (*cumulative_bytes as u64).saturating_add(file_len);
    if next_cum > MAX_CUMULATIVE_GLTF_BUFFER_BYTES as u64 {
        return Err(AssetError::memory_limit(
            context,
            next_cum,
            MAX_CUMULATIVE_GLTF_BUFFER_BYTES as u64,
        ));
    }

    let file = std::fs::File::open(&canon_target).map_err(|err| AssetError::io(&label, err))?;
    let remaining_cum = MAX_CUMULATIVE_GLTF_BUFFER_BYTES.saturating_sub(*cumulative_bytes);
    let read_limit = MAX_GLB_BUFFER_BYTES.min(remaining_cum);
    let mut bytes = Vec::with_capacity((file_len as usize).min(read_limit));
    file.take((read_limit as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|err| AssetError::io(&label, err))?;
    if bytes.len() > MAX_GLB_BUFFER_BYTES {
        return Err(AssetError::memory_limit(
            context,
            bytes.len() as u64,
            MAX_GLB_BUFFER_BYTES as u64,
        ));
    }
    account_cumulative_bytes(cumulative_bytes, bytes.len(), context)?;
    Ok((resolved_rel, bytes))
}

fn verify_no_symlink_components(project_root: &Path, resolved_rel: &str) -> AssetResult<()> {
    let mut cur = project_root.to_path_buf();
    for segment in resolved_rel.split('/') {
        cur.push(segment);
        if let Ok(meta) = std::fs::symlink_metadata(&cur)
            && meta.file_type().is_symlink()
        {
            return Err(AssetError::invalid_path(
                resolved_rel,
                "symlink path component inside project_root is forbidden",
            ));
        }
    }
    Ok(())
}

fn account_cumulative_bytes(
    cumulative_bytes: &mut usize,
    added: usize,
    context: &str,
) -> AssetResult<()> {
    let next = cumulative_bytes.saturating_add(added);
    if next > MAX_CUMULATIVE_GLTF_BUFFER_BYTES {
        return Err(AssetError::memory_limit(
            context,
            next as u64,
            MAX_CUMULATIVE_GLTF_BUFFER_BYTES as u64,
        ));
    }
    *cumulative_bytes = next;
    Ok(())
}

fn validate_buffer_views_and_accessors(
    doc: &gltf::Document,
    buffers: &[Vec<u8>],
) -> AssetResult<()> {
    for view in doc.views() {
        let buf_idx = view.buffer().index();
        let buf = buffers.get(buf_idx).ok_or_else(|| {
            AssetError::parse(
                "gltf",
                format!(
                    "bufferView #{} references out-of-range buffer #{buf_idx}",
                    view.index()
                ),
            )
        })?;
        let end = view.offset().checked_add(view.length()).ok_or_else(|| {
            AssetError::parse(
                "gltf",
                format!("bufferView #{} byte offset+length overflow", view.index()),
            )
        })?;
        if end > buf.len() {
            return Err(AssetError::parse(
                "gltf",
                format!(
                    "bufferView #{} range (..{end}) exceeds buffer #{buf_idx} length ({})",
                    view.index(),
                    buf.len()
                ),
            ));
        }
    }

    for acc in doc.accessors() {
        let count = acc.count();
        let elem_size = acc.size();
        if let Some(view) = acc.view() {
            let stride = view.stride().unwrap_or(elem_size);
            if stride < elem_size {
                return Err(AssetError::parse(
                    "gltf",
                    format!(
                        "accessor #{} bufferView stride ({stride}) < element size ({elem_size})",
                        acc.index()
                    ),
                ));
            }
            if count > 0 {
                let span = (count - 1)
                    .checked_mul(stride)
                    .and_then(|s| s.checked_add(elem_size))
                    .and_then(|s| acc.offset().checked_add(s))
                    .ok_or_else(|| {
                        AssetError::parse(
                            "gltf",
                            format!("accessor #{} byte span overflow", acc.index()),
                        )
                    })?;
                if span > view.length() {
                    return Err(AssetError::parse(
                        "gltf",
                        format!(
                            "accessor #{} byte span ({span}) exceeds bufferView #{} length ({})",
                            acc.index(),
                            view.index(),
                            view.length()
                        ),
                    ));
                }
            }
        }
        if let Some(sparse) = acc.sparse() {
            let scount = sparse.count();
            if scount > count {
                return Err(AssetError::parse(
                    "gltf",
                    format!(
                        "sparse accessor #{} count ({scount}) exceeds base count ({count})",
                        acc.index()
                    ),
                ));
            }
            let idx_elem = match sparse.indices().index_type() {
                gltf::accessor::sparse::IndexType::U8 => 1_usize,
                gltf::accessor::sparse::IndexType::U16 => 2_usize,
                gltf::accessor::sparse::IndexType::U32 => 4_usize,
            };
            let idx_view = sparse.indices().view();
            let idx_end = scount
                .checked_mul(idx_elem)
                .and_then(|s| sparse.indices().offset().checked_add(s))
                .ok_or_else(|| AssetError::parse("gltf", "sparse indices span overflow"))?;
            if idx_end > idx_view.length() {
                return Err(AssetError::parse(
                    "gltf",
                    format!("sparse accessor #{} indices exceed bufferView", acc.index()),
                ));
            }
            let val_view = sparse.values().view();
            let val_stride = val_view.stride().unwrap_or(elem_size);
            if scount > 0 {
                let val_end = (scount - 1)
                    .checked_mul(val_stride)
                    .and_then(|s| s.checked_add(elem_size))
                    .and_then(|s| sparse.values().offset().checked_add(s))
                    .ok_or_else(|| AssetError::parse("gltf", "sparse values span overflow"))?;
                if val_end > val_view.length() {
                    return Err(AssetError::parse(
                        "gltf",
                        format!("sparse accessor #{} values exceed bufferView", acc.index()),
                    ));
                }
            }
        }
    }

    Ok(())
}

// =============================================================================
// 2. Validated Y-Up Right-Handed Scene Graph & Node Transforms
// =============================================================================

#[derive(Clone, Debug)]
struct SceneGraph {
    parent_of: Vec<Option<usize>>,
    children_of: Vec<Vec<usize>>,
    world_matrices: Vec<Mat4>,
    active_mesh_nodes: Vec<usize>,
}

fn extract_validated_scene_graph(doc: &gltf::Document) -> AssetResult<SceneGraph> {
    let node_count = doc.nodes().len();
    let mut local_matrices = vec![Mat4::IDENTITY; node_count];
    let mut parent_of = vec![None; node_count];
    let mut children_of = vec![Vec::new(); node_count];

    for node in doc.nodes() {
        let ni = node.index();
        local_matrices[ni] = validate_node_transform(&node)?;
        for child in node.children() {
            let ci = child.index();
            if ci == ni || parent_of[ci].is_some() {
                return Err(AssetError::parse(
                    "gltf",
                    format!("glTF node #{ci} has multiple parents or self-parent cycle"),
                ));
            }
            parent_of[ci] = Some(ni);
            children_of[ni].push(ci);
        }
    }

    let mut world_matrices = vec![Mat4::IDENTITY; node_count];
    let mut visit_state = vec![0_u8; node_count]; // 0 = unvisited, 1 = visiting, 2 = done

    for (root_idx, parent) in parent_of.iter().enumerate() {
        if parent.is_none() {
            compute_world_transforms_recursive(
                root_idx,
                Mat4::IDENTITY,
                0,
                &local_matrices,
                &children_of,
                &mut visit_state,
                &mut world_matrices,
            )?;
        }
    }

    // Any remaining unvisited node implies a disconnected cycle in `nodes[].children`!
    if visit_state.iter().any(|&s| s != 2) {
        return Err(AssetError::parse(
            "gltf",
            "cyclic node hierarchy detected in glTF scene graph",
        ));
    }

    // Collect mesh-bearing nodes reachable from the active scene (falling back to all root nodes if
    // the active scene contains no meshes).
    let mut active_mesh_nodes = Vec::new();
    let mut seen_nodes = BTreeSet::new();
    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for root in scene.nodes() {
            collect_scene_mesh_nodes(
                root.index(),
                doc,
                &children_of,
                &mut seen_nodes,
                &mut active_mesh_nodes,
            );
        }
    }
    if active_mesh_nodes.is_empty() {
        for (ni, parent) in parent_of.iter().enumerate() {
            if parent.is_none() {
                collect_scene_mesh_nodes(
                    ni,
                    doc,
                    &children_of,
                    &mut seen_nodes,
                    &mut active_mesh_nodes,
                );
            }
        }
    }

    Ok(SceneGraph {
        parent_of,
        children_of,
        world_matrices,
        active_mesh_nodes,
    })
}

fn validate_node_transform(node: &gltf::Node<'_>) -> AssetResult<Mat4> {
    let mat = match node.transform() {
        gltf::scene::Transform::Matrix { matrix } => {
            for col in &matrix {
                for &v in col {
                    if !v.is_finite() {
                        return Err(AssetError::parse(
                            "gltf",
                            format!("node #{} matrix contains non-finite float", node.index()),
                        ));
                    }
                }
            }
            // Reject projective non-affine matrices (`row 3 != [0, 0, 0, 1]`).
            if matrix[0][3].abs() > 1e-5
                || matrix[1][3].abs() > 1e-5
                || matrix[2][3].abs() > 1e-5
                || (matrix[3][3] - 1.0).abs() > 1e-4
            {
                return Err(AssetError::parse(
                    "gltf",
                    format!(
                        "node #{} matrix is non-affine (invalid homogeneous basis row)",
                        node.index()
                    ),
                ));
            }
            Mat4::from_cols_array_2d(&matrix)
        }
        gltf::scene::Transform::Decomposed {
            translation,
            rotation,
            scale,
        } => {
            if !translation.iter().all(|v| v.is_finite())
                || !rotation.iter().all(|v| v.is_finite())
                || !scale.iter().all(|v| v.is_finite())
            {
                return Err(AssetError::parse(
                    "gltf",
                    format!("node #{} TRS contains non-finite float", node.index()),
                ));
            }
            if scale.iter().any(|&s| s.abs() < 1e-7) {
                return Err(AssetError::invalid_scale(format!(
                    "node #{} has near-zero degenerate scale {:?}",
                    node.index(),
                    scale
                )));
            }
            let raw_q = Quat::from_array(rotation);
            if raw_q.length_squared() < 1e-12 {
                return Err(AssetError::parse(
                    "gltf",
                    format!("node #{} rotation quaternion has zero length", node.index()),
                ));
            }
            let unit_q = raw_q.normalize();
            Mat4::from_scale_rotation_translation(
                Vec3::from_array(scale),
                unit_q,
                Vec3::from_array(translation),
            )
        }
    };

    let det = mat.determinant();
    if !det.is_finite() || det.abs() < MIN_NODE_MATRIX_ABS_DET {
        return Err(AssetError::invalid_scale(format!(
            "node #{} transform matrix is singular (det = {det})",
            node.index()
        )));
    }
    Ok(mat)
}

fn compute_world_transforms_recursive(
    node_idx: usize,
    parent_world: Mat4,
    depth: usize,
    local_matrices: &[Mat4],
    children_of: &[Vec<usize>],
    visit_state: &mut [u8],
    world_matrices: &mut [Mat4],
) -> AssetResult<()> {
    if depth > MAX_SCENE_GRAPH_DEPTH {
        return Err(AssetError::parse(
            "gltf",
            format!("scene graph depth exceeds {MAX_SCENE_GRAPH_DEPTH}"),
        ));
    }
    if visit_state[node_idx] == 1 {
        return Err(AssetError::parse(
            "gltf",
            "cycle detected in glTF node hierarchy",
        ));
    }
    if visit_state[node_idx] == 2 {
        return Ok(());
    }
    visit_state[node_idx] = 1;
    let world = parent_world * local_matrices[node_idx];
    let det = world.determinant();
    if !det.is_finite() || det.abs() < MIN_NODE_MATRIX_ABS_DET {
        return Err(AssetError::invalid_scale(format!(
            "node #{node_idx} world transform is singular or non-finite"
        )));
    }
    world_matrices[node_idx] = world;

    for &child_idx in &children_of[node_idx] {
        compute_world_transforms_recursive(
            child_idx,
            world,
            depth + 1,
            local_matrices,
            children_of,
            visit_state,
            world_matrices,
        )?;
    }
    visit_state[node_idx] = 2;
    Ok(())
}

fn collect_scene_mesh_nodes(
    node_idx: usize,
    doc: &gltf::Document,
    children_of: &[Vec<usize>],
    seen: &mut BTreeSet<usize>,
    out: &mut Vec<usize>,
) {
    if !seen.insert(node_idx) {
        return;
    }
    if let Some(node) = doc.nodes().nth(node_idx)
        && node.mesh().is_some()
    {
        out.push(node_idx);
    }
    for &child in &children_of[node_idx] {
        collect_scene_mesh_nodes(child, doc, children_of, seen, out);
    }
}

// =============================================================================
// 3. Skeleton, Sockets, & Compact Hierarchy (`CookedSkeleton` -> `.tskel`)
// =============================================================================

type ExtractedSkeleton = (
    CookedSkeleton,
    SkeletonManifest,
    BTreeMap<usize, u32>,
    Vec<Vec<u16>>,
);

fn extract_skeleton_and_sockets(
    doc: &gltf::Document,
    buffers: &[Vec<u8>],
    scene_graph: &SceneGraph,
    global_scale: f32,
) -> AssetResult<ExtractedSkeleton> {
    let mut node_to_joint: BTreeMap<usize, u32> = BTreeMap::new();
    let mut unified_joint_entries: Vec<(gltf::Node<'_>, [f32; 16])> = Vec::new();
    let mut skin_joint_remaps: Vec<Vec<u16>> = Vec::with_capacity(doc.skins().len());

    // Build unified skeleton across ALL document skins, preserving `skins[0]`'s joint order first
    // and appending any additional unique joint nodes from `skins[1..]` deterministically.
    for skin in doc.skins() {
        let skin_joints: Vec<gltf::Node<'_>> = skin.joints().collect();
        if skin_joints.is_empty() {
            return Err(AssetError::parse(
                "gltf",
                format!("skin #{} contains zero joints", skin.index()),
            ));
        }

        let reader = skin.reader(|buf| buffers.get(buf.index()).map(Vec::as_slice));
        let ibms: Vec<[[f32; 4]; 4]> = match reader.read_inverse_bind_matrices() {
            Some(iter) => iter.collect(),
            None => vec![Mat4::IDENTITY.to_cols_array_2d(); skin_joints.len()],
        };
        if ibms.len() != skin_joints.len() {
            return Err(AssetError::parse(
                "gltf",
                format!(
                    "skin #{} inverseBindMatrices count ({}) != joints count ({})",
                    skin.index(),
                    ibms.len(),
                    skin_joints.len()
                ),
            ));
        }

        let mut seen_in_skin: BTreeSet<usize> = BTreeSet::new();
        let mut remap: Vec<u16> = Vec::with_capacity(skin_joints.len());
        for (ji, jnode) in skin_joints.into_iter().enumerate() {
            let node_idx = jnode.index();
            if !seen_in_skin.insert(node_idx) {
                return Err(AssetError::parse(
                    "gltf",
                    format!(
                        "skin #{} lists duplicate joint node #{node_idx}",
                        skin.index()
                    ),
                ));
            }
            let ibm = scale_and_canonicalize_ibm(&ibms[ji], global_scale)?;
            let unified_idx = match node_to_joint.get(&node_idx) {
                Some(&existing) => existing,
                None => {
                    let next = unified_joint_entries.len();
                    let next_u32 = u32::try_from(next).map_err(|_| {
                        AssetError::parse("gltf", "unified skeleton joint count overflow")
                    })?;
                    node_to_joint.insert(node_idx, next_u32);
                    unified_joint_entries.push((jnode, ibm));
                    next_u32
                }
            };
            let unified_u16 = u16::try_from(unified_idx).map_err(|_| {
                AssetError::parse(
                    "gltf",
                    format!("unified joint index {unified_idx} exceeds u16 maximum"),
                )
            })?;
            remap.push(unified_u16);
        }
        skin_joint_remaps.push(remap);
    }

    let mut used_names: BTreeSet<String> = BTreeSet::new();
    let mut joints: Vec<CookedJoint> = Vec::with_capacity(unified_joint_entries.len());

    for (ji, (jnode, ibm)) in unified_joint_entries.iter().enumerate() {
        let name = allocate_unique_joint_name(jnode, ji, &mut used_names)?;
        let parent =
            find_nearest_joint_ancestor(jnode.index(), &scene_graph.parent_of, &node_to_joint);
        let is_socket = detect_socket_node(&name, jnode.extras().as_deref());
        joints.push(CookedJoint {
            name,
            parent,
            inverse_bind_matrix: *ibm,
            is_socket,
        });
    }

    // Also attach any explicit non-mesh child socket helper nodes parented under skin joints!
    for (jnode, _) in &unified_joint_entries {
        collect_extra_child_socket_nodes(
            jnode.index(),
            doc,
            scene_graph,
            global_scale,
            &mut node_to_joint,
            &mut used_names,
            &mut joints,
        )?;
    }

    // Build deterministic socket list (preserving joint order, ensuring `"root"` is included if present).
    let mut sockets = Vec::new();
    let mut seen_sockets = BTreeSet::new();
    for j in &joints {
        if j.is_socket && seen_sockets.insert(j.name.clone()) {
            sockets.push(j.name.clone());
        }
    }

    let hierarchy_compact = build_compact_hierarchy_string(&joints);

    let cooked = CookedSkeleton {
        joints,
        sockets: sockets.clone(),
        hierarchy_compact: hierarchy_compact.clone(),
    };
    cooked.validate()?;

    // Omit `SkeletonManifest::bones` whenever `hierarchy_compact` already losslessly encodes all
    // bone names (saving ~60+ tokens in `AssetManifest`!).
    let actual_bone_set: BTreeSet<String> = cooked
        .joints
        .iter()
        .map(|j| j.name.clone())
        .chain(sockets.iter().cloned())
        .collect();
    let mut skel_manifest = SkeletonManifest {
        bone_count: cooked.joints.len() as u32,
        bones: Vec::new(),
        sockets,
        hierarchy_compact,
    };
    if skel_manifest.all_bones_and_sockets() != actual_bone_set {
        skel_manifest.bones = cooked.joints.iter().map(|j| j.name.clone()).collect();
    }

    Ok((cooked, skel_manifest, node_to_joint, skin_joint_remaps))
}

fn allocate_unique_joint_name(
    node: &gltf::Node<'_>,
    fallback_idx: usize,
    used_names: &mut BTreeSet<String>,
) -> AssetResult<String> {
    let base = node
        .name()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("joint_{fallback_idx}"));
    validate_symbol_identifier(&base)?;

    if used_names.insert(base.clone()) {
        return Ok(base);
    }
    let mut suffix = 1_usize;
    loop {
        let candidate = format!("{base}_{suffix}");
        validate_symbol_identifier(&candidate)?;
        if used_names.insert(candidate.clone()) {
            return Ok(candidate);
        }
        suffix += 1;
    }
}

fn find_nearest_joint_ancestor(
    start_node_idx: usize,
    parent_of: &[Option<usize>],
    node_to_joint: &BTreeMap<usize, u32>,
) -> Option<u32> {
    let mut cur = parent_of[start_node_idx];
    while let Some(p_idx) = cur {
        if let Some(&j_idx) = node_to_joint.get(&p_idx) {
            return Some(j_idx);
        }
        cur = parent_of[p_idx];
    }
    None
}

fn scale_and_canonicalize_ibm(raw: &[[f32; 4]; 4], global_scale: f32) -> AssetResult<[f32; 16]> {
    let mut flat = [0.0_f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let v = raw[col][row];
            if !v.is_finite() {
                return Err(AssetError::parse(
                    "gltf",
                    "inverseBindMatrix contains non-finite float",
                ));
            }
            let scaled = if col == 3 && row < 3 {
                v * global_scale
            } else {
                v
            };
            flat[col * 4 + row] = canonicalize_zero_f32(scaled);
        }
    }
    Ok(flat)
}

fn collect_extra_child_socket_nodes(
    parent_node_idx: usize,
    doc: &gltf::Document,
    scene_graph: &SceneGraph,
    global_scale: f32,
    node_to_joint: &mut BTreeMap<usize, u32>,
    used_names: &mut BTreeSet<String>,
    joints: &mut Vec<CookedJoint>,
) -> AssetResult<()> {
    for &child_node_idx in &scene_graph.children_of[parent_node_idx] {
        if node_to_joint.contains_key(&child_node_idx) {
            continue;
        }
        let Some(cnode) = doc.nodes().nth(child_node_idx) else {
            continue;
        };
        if cnode.mesh().is_none() {
            let raw_name = cnode.name().map(str::trim).unwrap_or("");
            let explicit_extra = extras_socket_flag(cnode.extras().as_deref()) == Some(true);
            let named_socket = !raw_name.is_empty()
                && (raw_name.to_ascii_lowercase().contains("socket")
                    || raw_name.to_ascii_lowercase().contains("attach"));
            if explicit_extra || named_socket {
                let next_ji = joints.len();
                let name = allocate_unique_joint_name(&cnode, next_ji, used_names)?;
                let parent_joint = find_nearest_joint_ancestor(
                    child_node_idx,
                    &scene_graph.parent_of,
                    node_to_joint,
                );
                let inv_world = scene_graph.world_matrices[child_node_idx].inverse();
                let ibm = scale_and_canonicalize_ibm(&inv_world.to_cols_array_2d(), global_scale)?;
                node_to_joint.insert(child_node_idx, next_ji as u32);
                joints.push(CookedJoint {
                    name,
                    parent: parent_joint,
                    inverse_bind_matrix: ibm,
                    is_socket: true,
                });
            }
        }
        collect_extra_child_socket_nodes(
            child_node_idx,
            doc,
            scene_graph,
            global_scale,
            node_to_joint,
            used_names,
            joints,
        )?;
    }
    Ok(())
}

fn extras_socket_flag(extras: Option<&serde_json::value::RawValue>) -> Option<bool> {
    let raw = extras?;
    let val: Value = serde_json::from_str(raw.get()).ok()?;
    let obj = val.as_object()?;
    obj.get("sim_socket")
        .and_then(Value::as_bool)
        .or_else(|| obj.get("socket").and_then(Value::as_bool))
}

fn detect_socket_node(name: &str, extras: Option<&serde_json::value::RawValue>) -> bool {
    if let Some(explicit) = extras_socket_flag(extras) {
        return explicit;
    }

    let lower = name.to_ascii_lowercase();
    if lower == "root" || lower == "head" {
        return true;
    }

    // Split namespace/punctuation delimiters (`mixamorig:RightHand` -> `["mixamorig", "righthand"]`,
    // `hand_r` -> `["hand", "r"]`).
    let stripped = lower.split([':', '|']).next_back().unwrap_or(&lower);
    if stripped == "root"
        || stripped == "head"
        || stripped == "hand"
        || stripped == "lefthand"
        || stripped == "righthand"
        || stripped == "leftwrist"
        || stripped == "rightwrist"
    {
        return true;
    }

    let tokens: Vec<&str> = stripped
        .split(['_', '-', '.', ' '])
        .filter(|t| !t.is_empty())
        .collect();
    for &tok in &tokens {
        if matches!(
            tok,
            "socket" | "attach" | "mount" | "weapon" | "grip" | "muzzle"
        ) {
            return true;
        }
    }
    tokens.contains(&"hand")
        || tokens.contains(&"wrist")
        || tokens == ["head"]
        || tokens == ["root"]
}

fn build_compact_hierarchy_string(joints: &[CookedJoint]) -> String {
    let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); joints.len()];
    let mut roots: Vec<usize> = Vec::new();

    for (idx, joint) in joints.iter().enumerate() {
        match joint.parent {
            Some(p) if (p as usize) < joints.len() && (p as usize) != idx => {
                children_of[p as usize].push(idx);
            }
            _ => roots.push(idx),
        }
    }
    if roots.is_empty() && !joints.is_empty() {
        roots.push(0);
    }

    let mut visited = BTreeSet::new();
    roots
        .iter()
        .map(|&r| format_joint_subtree(r, joints, &children_of, &mut visited))
        .collect::<Vec<_>>()
        .join(",")
}

fn format_joint_subtree(
    idx: usize,
    joints: &[CookedJoint],
    children_of: &[Vec<usize>],
    visited: &mut BTreeSet<usize>,
) -> String {
    if !visited.insert(idx) {
        return joints[idx].name.clone();
    }
    let name = &joints[idx].name;
    let kids = &children_of[idx];
    match kids.len() {
        0 => name.clone(),
        1 => format!(
            "{name}>{}",
            format_joint_subtree(kids[0], joints, children_of, visited)
        ),
        _ => {
            let inner = kids
                .iter()
                .map(|&c| format_joint_subtree(c, joints, children_of, visited))
                .collect::<Vec<_>>()
                .join(",");
            format!("{name}>({inner})")
        }
    }
}

// =============================================================================
// 4. Mesh Geometry, Unit Normals, MikkTSpace Tangents, & Material Slots
// =============================================================================

struct MeshInstance<'a> {
    mesh: gltf::Mesh<'a>,
    world_xf: Mat4,
    skin_index: Option<usize>,
    rigid_joint: Option<u16>,
}

#[allow(clippy::too_many_arguments)]
fn extract_normalized_lod0(
    doc: &gltf::Document,
    buffers: &[Vec<u8>],
    scene_graph: &SceneGraph,
    kind: AssetKind,
    node_to_joint: &BTreeMap<usize, u32>,
    skin_joint_remaps: &[Vec<u16>],
    global_scale: f32,
) -> AssetResult<(CookedMeshLod, Vec<String>)> {
    let scale_mat = Mat4::from_scale(Vec3::splat(global_scale));

    // Build mesh instance list preserving each skinned node's actual `skin_index`.
    let mut instances: Vec<MeshInstance<'_>> = Vec::new();
    if !scene_graph.active_mesh_nodes.is_empty() {
        for &ni in &scene_graph.active_mesh_nodes {
            let node = doc
                .nodes()
                .nth(ni)
                .ok_or_else(|| AssetError::parse("gltf", "missing active mesh node"))?;
            let Some(mesh) = node.mesh() else {
                continue;
            };
            if kind == AssetKind::MeshRigged {
                if let Some(skin) = node.skin() {
                    let skin_idx = skin.index();
                    let fallback_joint = skin_joint_remaps
                        .get(skin_idx)
                        .and_then(|m| m.first().copied())
                        .unwrap_or(0);
                    // glTF 2.0 §3.7.3.3: skinned mesh vertices remain in bind-pose mesh space!
                    instances.push(MeshInstance {
                        mesh,
                        world_xf: scale_mat,
                        skin_index: Some(skin_idx),
                        rigid_joint: Some(fallback_joint),
                    });
                } else {
                    let attached_joint_u32 = node_to_joint
                        .get(&ni)
                        .copied()
                        .or_else(|| {
                            find_nearest_joint_ancestor(ni, &scene_graph.parent_of, node_to_joint)
                        })
                        .unwrap_or(0);
                    let attached_joint = u16::try_from(attached_joint_u32).map_err(|_| {
                        AssetError::parse(
                            "gltf",
                            format!(
                                "attached joint index {attached_joint_u32} exceeds u16 maximum"
                            ),
                        )
                    })?;
                    instances.push(MeshInstance {
                        mesh,
                        world_xf: scale_mat * scene_graph.world_matrices[ni],
                        skin_index: None,
                        rigid_joint: Some(attached_joint),
                    });
                }
            } else {
                instances.push(MeshInstance {
                    mesh,
                    world_xf: scale_mat * scene_graph.world_matrices[ni],
                    skin_index: None,
                    rigid_joint: None,
                });
            }
        }
    } else {
        let fallback_skin =
            (kind == AssetKind::MeshRigged && !skin_joint_remaps.is_empty()).then_some(0);
        let fallback_j = (kind == AssetKind::MeshRigged).then_some(0_u16);
        for mesh in doc.meshes() {
            instances.push(MeshInstance {
                mesh,
                world_xf: scale_mat,
                skin_index: fallback_skin,
                rigid_joint: fallback_j,
            });
        }
    }

    if instances.is_empty() {
        return Err(AssetError::parse(
            "gltf",
            "glTF document contains zero meshes",
        ));
    }

    // Pre-assign deterministic names for all glTF materials (`material.name()` or `"material_<i>"`).
    let doc_mat_count = doc.materials().len();
    let mut mat_slot_names = Vec::with_capacity(doc_mat_count);
    for (mi, mat) in doc.materials().enumerate() {
        let name = mat
            .name()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("material_{mi}"));
        validate_symbol_identifier(&name)?;
        mat_slot_names.push(name);
    }
    let default_mat_name = if mat_slot_names.is_empty() {
        "material_0".to_owned()
    } else if !mat_slot_names.iter().any(|m| m == "material_default") {
        "material_default".to_owned()
    } else {
        format!("material_{doc_mat_count}")
    };

    let mut ordered_materials: Vec<String> = Vec::new();
    let mut mat_bucket_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut mat_index_buckets: Vec<Vec<u32>> = Vec::new();
    let mut all_vertices: Vec<CookedVertex> = Vec::new();

    for inst in instances {
        for prim in inst.mesh.primitives() {
            let mat_name = match prim.material().index() {
                Some(mi) => mat_slot_names[mi].clone(),
                None => default_mat_name.clone(),
            };
            validate_symbol_identifier(&mat_name)?;

            let (prim_verts, prim_indices) = extract_single_primitive(
                &prim,
                buffers,
                inst.world_xf,
                kind,
                inst.skin_index,
                skin_joint_remaps,
                inst.rigid_joint,
            )?;
            if prim_verts.is_empty() || prim_indices.is_empty() {
                continue;
            }
            if all_vertices.len().saturating_add(prim_verts.len()) > MAX_GLTF_TOTAL_VERTICES {
                return Err(AssetError::memory_limit(
                    "gltf total mesh vertices",
                    all_vertices.len().saturating_add(prim_verts.len()) as u64,
                    MAX_GLTF_TOTAL_VERTICES as u64,
                ));
            }

            let bucket_idx = match mat_bucket_map.get(&mat_name) {
                Some(&bi) => bi,
                None => {
                    let bi = ordered_materials.len();
                    ordered_materials.push(mat_name.clone());
                    mat_bucket_map.insert(mat_name, bi);
                    mat_index_buckets.push(Vec::new());
                    bi
                }
            };

            let base_v = all_vertices.len() as u32;
            all_vertices.extend(prim_verts);
            let bucket = &mut mat_index_buckets[bucket_idx];
            bucket.reserve(prim_indices.len());
            for local_i in prim_indices {
                bucket.push(base_v + local_i);
            }
        }
    }

    if all_vertices.is_empty() || mat_index_buckets.iter().all(Vec::is_empty) {
        return Err(AssetError::parse(
            "gltf",
            "glTF meshes contain zero triangles",
        ));
    }

    let mut flat_indices = Vec::new();
    let mut submeshes = Vec::with_capacity(ordered_materials.len());
    let mut active_materials = Vec::with_capacity(ordered_materials.len());

    for (mi, bucket) in mat_index_buckets.into_iter().enumerate() {
        if bucket.is_empty() {
            continue;
        }
        let first_index = flat_indices.len() as u32;
        let index_count = bucket.len() as u32;
        flat_indices.extend_from_slice(&bucket);
        let mat_name = ordered_materials[mi].clone();
        active_materials.push(mat_name.clone());
        submeshes.push(CookedSubmesh {
            material: mat_name,
            first_index,
            index_count,
        });
    }

    let lod0 = CookedMeshLod {
        level: 0,
        vertices: all_vertices,
        indices: flat_indices,
        submeshes,
    };
    Ok((lod0, active_materials))
}

#[allow(clippy::too_many_arguments)]
fn extract_single_primitive(
    prim: &gltf::Primitive<'_>,
    buffers: &[Vec<u8>],
    world_xf: Mat4,
    kind: AssetKind,
    skin_index: Option<usize>,
    skin_joint_remaps: &[Vec<u16>],
    rigid_joint: Option<u16>,
) -> AssetResult<(Vec<CookedVertex>, Vec<u32>)> {
    let reader = prim.reader(|buf| buffers.get(buf.index()).map(Vec::as_slice));

    let raw_positions: Vec<[f32; 3]> = reader
        .read_positions()
        .ok_or_else(|| AssetError::parse("gltf", "mesh primitive is missing POSITION attribute"))?
        .collect();
    let vcount = raw_positions.len();
    if vcount == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if vcount > MAX_GLTF_TOTAL_VERTICES {
        return Err(AssetError::memory_limit(
            "gltf primitive vertices",
            vcount as u64,
            MAX_GLTF_TOTAL_VERTICES as u64,
        ));
    }

    // Validate finite positions and transform into world/metric space.
    let mut positions = Vec::with_capacity(vcount);
    for (vi, &p) in raw_positions.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(AssetError::parse(
                "gltf",
                format!("vertex {vi} POSITION contains NaN or Inf"),
            ));
        }
        let tp = world_xf.transform_point3(Vec3::from_array(p));
        if !tp.is_finite() {
            return Err(AssetError::parse(
                "gltf",
                format!("transformed vertex {vi} POSITION overflowed"),
            ));
        }
        positions.push([
            canonicalize_zero_f32(tp.x),
            canonicalize_zero_f32(tp.y),
            canonicalize_zero_f32(tp.z),
        ]);
    }

    // Triangulate indices according to `prim.mode()`, flipping winding when `det(world_xf) < 0`.
    let raw_indices: Vec<u32> = match reader.read_indices() {
        Some(iter) => iter.into_u32().collect(),
        None => (0..(vcount as u32)).collect(),
    };
    for &idx in &raw_indices {
        if (idx as usize) >= vcount {
            return Err(AssetError::parse(
                "gltf",
                format!("primitive index {idx} out of bounds for {vcount} vertices"),
            ));
        }
    }

    let is_mirrored = world_xf.determinant() < 0.0;
    let mut indices = triangulate_primitive_indices(prim.mode(), &raw_indices)?;
    if indices.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if is_mirrored {
        for tri in indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }

    // Extract or compute unit-validated normals.
    let linear_3x3 = Mat3::from_mat4(world_xf);
    let normal_mat = linear_3x3.inverse().transpose();

    let normals: Vec<[f32; 3]> = if let Some(norm_iter) = reader.read_normals() {
        let raw_normals: Vec<[f32; 3]> = norm_iter.collect();
        if raw_normals.len() != vcount {
            return Err(AssetError::parse(
                "gltf",
                "NORMAL count does not match POSITION count",
            ));
        }
        let mut fallback_smooth: Option<Vec<[f32; 3]>> = None;
        let mut out_n = Vec::with_capacity(vcount);
        for (vi, &rn) in raw_normals.iter().enumerate() {
            if !rn[0].is_finite() || !rn[1].is_finite() || !rn[2].is_finite() {
                return Err(AssetError::parse(
                    "gltf",
                    format!("vertex {vi} NORMAL contains NaN or Inf"),
                ));
            }
            let tn = normal_mat * Vec3::from_array(rn);
            if let Some(unit) = tn.try_normalize() {
                out_n.push([
                    canonicalize_zero_f32(unit.x),
                    canonicalize_zero_f32(unit.y),
                    canonicalize_zero_f32(unit.z),
                ]);
            } else {
                let smooth = fallback_smooth
                    .get_or_insert_with(|| compute_smooth_vertex_normals(&positions, &indices));
                out_n.push(smooth[vi]);
            }
        }
        out_n
    } else {
        compute_smooth_vertex_normals(&positions, &indices)
    };

    // Extract UV0 (`TEXCOORD_0`).
    let uvs: Vec<[f32; 2]> = if let Some(uv_iter) = reader.read_tex_coords(0) {
        let raw_uvs: Vec<[f32; 2]> = uv_iter.into_f32().collect();
        if raw_uvs.len() != vcount {
            return Err(AssetError::parse(
                "gltf",
                "TEXCOORD_0 count does not match POSITION count",
            ));
        }
        let mut out_uv = Vec::with_capacity(vcount);
        for (vi, &uv) in raw_uvs.iter().enumerate() {
            if !uv[0].is_finite() || !uv[1].is_finite() {
                return Err(AssetError::parse(
                    "gltf",
                    format!("vertex {vi} TEXCOORD_0 contains NaN or Inf"),
                ));
            }
            out_uv.push([canonicalize_zero_f32(uv[0]), canonicalize_zero_f32(uv[1])]);
        }
        out_uv
    } else {
        vec![[0.0, 0.0]; vcount]
    };

    // Extract optional `TANGENT` (or mark absent so MikkTSpace tangents are generated below).
    let explicit_tangents: Option<Vec<[f32; 4]>> = if let Some(tan_iter) = reader.read_tangents() {
        let raw_tans: Vec<[f32; 4]> = tan_iter.collect();
        if raw_tans.len() != vcount {
            return Err(AssetError::parse(
                "gltf",
                "TANGENT count does not match POSITION count",
            ));
        }
        let handedness_flip = if is_mirrored { -1.0_f32 } else { 1.0_f32 };
        let mut out_t = Vec::with_capacity(vcount);
        for (vi, &rt) in raw_tans.iter().enumerate() {
            if !rt.iter().all(|c| c.is_finite()) {
                return Err(AssetError::parse(
                    "gltf",
                    format!("vertex {vi} TANGENT contains NaN or Inf"),
                ));
            }
            let tv = linear_3x3 * Vec3::new(rt[0], rt[1], rt[2]);
            let sign_w = (if rt[3] < 0.0 { -1.0 } else { 1.0 }) * handedness_flip;
            out_t.push([tv.x, tv.y, tv.z, sign_w]);
        }
        Some(out_t)
    } else {
        None
    };

    // Extract `JOINTS_0` / `WEIGHTS_0` when rigged, remapping through this instance's own skin
    // into the unified `CookedSkeleton` joint space & normalizing `sum == 1.0`.
    let skin_attrs: Option<Vec<([u16; 4], [f32; 4])>> = if kind == AssetKind::MeshRigged {
        if let Some(si) = skin_index {
            let remap = skin_joint_remaps.get(si).ok_or_else(|| {
                AssetError::parse(
                    "gltf",
                    format!("mesh node references out-of-range skin #{si}"),
                )
            })?;
            let skin_joint_len = remap.len();

            let joints_opt: Option<Vec<[u16; 4]>> =
                reader.read_joints(0).map(|it| it.into_u16().collect());
            let weights_opt: Option<Vec<[f32; 4]>> =
                reader.read_weights(0).map(|it| it.into_f32().collect());

            match (joints_opt, weights_opt) {
                (Some(j_vec), Some(w_vec)) => {
                    if j_vec.len() != vcount || w_vec.len() != vcount {
                        return Err(AssetError::parse(
                            "gltf",
                            "JOINTS_0 / WEIGHTS_0 count does not match POSITION count",
                        ));
                    }
                    let mut pairs = Vec::with_capacity(vcount);
                    for vi in 0..vcount {
                        let rj = j_vec[vi];
                        let rw = w_vec[vi];
                        let mut remapped_j = [0_u16; 4];
                        for k in 0..4 {
                            if !rw[k].is_finite() {
                                return Err(AssetError::parse(
                                    "gltf",
                                    format!("vertex {vi} WEIGHTS_0 contains NaN or Inf"),
                                ));
                            }
                            if rw[k] > 0.0 {
                                let local_j = rj[k] as usize;
                                let Some(&unified_j) = remap.get(local_j) else {
                                    return Err(AssetError::parse(
                                        "gltf",
                                        format!(
                                            "vertex {vi} JOINTS_0 index {local_j} out of bounds for skin #{si} ({skin_joint_len} joints)"
                                        ),
                                    ));
                                };
                                remapped_j[k] = unified_j;
                            }
                        }
                        pairs.push(normalize_skin_weights(remapped_j, rw)?);
                    }
                    Some(pairs)
                }
                (None, None) => {
                    let fj = rigid_joint.unwrap_or(0);
                    Some(vec![([fj, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]); vcount])
                }
                _ => {
                    return Err(AssetError::parse(
                        "gltf",
                        "rigged primitive must provide both JOINTS_0 and WEIGHTS_0 (or neither)",
                    ));
                }
            }
        } else {
            let fj = rigid_joint.unwrap_or(0);
            Some(vec![([fj, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]); vcount])
        }
    } else {
        None
    };

    let mut vertices = Vec::with_capacity(vcount);
    for vi in 0..vcount {
        let tangent = explicit_tangents
            .as_ref()
            .map_or([1.0, 0.0, 0.0, 1.0], |t| t[vi]);
        let (joints, weights) = match &skin_attrs {
            Some(pairs) => (Some(pairs[vi].0), Some(pairs[vi].1)),
            None => (None, None),
        };
        vertices.push(CookedVertex {
            pos: positions[vi],
            normal: normals[vi],
            tangent,
            uv0: uvs[vi],
            joints,
            weights,
        });
    }

    if explicit_tangents.is_none() {
        generate_mikktspace_tangents(&mut vertices, &indices)?;
    }
    for v in &mut vertices {
        canonicalize_vertex(v)?;
    }

    Ok((vertices, indices))
}

fn triangulate_primitive_indices(
    mode: gltf::mesh::Mode,
    raw_indices: &[u32],
) -> AssetResult<Vec<u32>> {
    match mode {
        gltf::mesh::Mode::Triangles => {
            if raw_indices.len() % 3 != 0 {
                return Err(AssetError::parse(
                    "gltf",
                    format!(
                        "TRIANGLES primitive index count ({}) is not a multiple of 3",
                        raw_indices.len()
                    ),
                ));
            }
            Ok(raw_indices.to_vec())
        }
        gltf::mesh::Mode::TriangleStrip => {
            if raw_indices.len() < 3 {
                return Ok(Vec::new());
            }
            let mut out = Vec::with_capacity((raw_indices.len() - 2) * 3);
            for i in 0..(raw_indices.len() - 2) {
                if i % 2 == 0 {
                    out.extend_from_slice(&[
                        raw_indices[i],
                        raw_indices[i + 1],
                        raw_indices[i + 2],
                    ]);
                } else {
                    out.extend_from_slice(&[
                        raw_indices[i + 1],
                        raw_indices[i],
                        raw_indices[i + 2],
                    ]);
                }
            }
            Ok(out)
        }
        gltf::mesh::Mode::TriangleFan => {
            if raw_indices.len() < 3 {
                return Ok(Vec::new());
            }
            let mut out = Vec::with_capacity((raw_indices.len() - 2) * 3);
            let center = raw_indices[0];
            for i in 1..(raw_indices.len() - 1) {
                out.extend_from_slice(&[center, raw_indices[i], raw_indices[i + 1]]);
            }
            Ok(out)
        }
        other => Err(AssetError::unsupported_format(
            "gltf",
            format!("non-triangle glTF primitive mode {other:?} is unsupported"),
        )),
    }
}

fn compute_smooth_vertex_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let face_n = (p1 - p0).cross(p2 - p0);
        acc[i0] += face_n;
        acc[i1] += face_n;
        acc[i2] += face_n;
    }
    acc.into_iter()
        .map(|n| {
            let unit = n.try_normalize().unwrap_or(Vec3::Y);
            [
                canonicalize_zero_f32(unit.x),
                canonicalize_zero_f32(unit.y),
                canonicalize_zero_f32(unit.z),
            ]
        })
        .collect()
}

// =============================================================================
// 5. Animations & Frame Markers (`CookedAnimSet` -> `.tanim`)
// =============================================================================

fn extract_animations(
    doc: &gltf::Document,
    buffers: &[Vec<u8>],
    node_to_joint: &BTreeMap<usize, u32>,
    global_scale: f32,
) -> AssetResult<(Option<CookedAnimSet>, Vec<AnimationManifest>)> {
    if doc.animations().len() == 0 || node_to_joint.is_empty() {
        return Ok((None, Vec::new()));
    }

    let mut used_clip_names = BTreeSet::new();
    let mut clips = Vec::with_capacity(doc.animations().len());
    let mut manifests = Vec::with_capacity(doc.animations().len());

    for (ai, anim) in doc.animations().enumerate() {
        let base_name = anim
            .name()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("anim_{ai}"));
        validate_symbol_identifier(&base_name)?;

        let name = if used_clip_names.insert(base_name.clone()) {
            base_name
        } else {
            let mut sfx = 1_usize;
            loop {
                let cand = format!("{base_name}_{sfx}");
                validate_symbol_identifier(&cand)?;
                if used_clip_names.insert(cand.clone()) {
                    break cand;
                }
                sfx += 1;
            }
        };

        let (extras_loop, markers, extras_duration_opt) =
            parse_animation_extras(anim.extras().as_deref())?;

        let mut max_time_s = extras_duration_opt.unwrap_or(0.0_f32);
        let mut channels = Vec::new();

        for ch in anim.channels() {
            let target = ch.target();
            let target_node = target.node().index();
            let Some(&joint_index) = node_to_joint.get(&target_node) else {
                // Skip non-joint targets (e.g. Blender Armature root, cameras, static mesh nodes)
                // so they never alias an unrelated `CookedSkeleton::joints` entry.
                continue;
            };

            let interpolation = match ch.sampler().interpolation() {
                gltf::animation::Interpolation::Linear => AnimInterpolation::Linear,
                gltf::animation::Interpolation::Step => AnimInterpolation::Step,
                gltf::animation::Interpolation::CubicSpline => AnimInterpolation::CubicSpline,
            };

            let reader = ch.reader(|buf| buffers.get(buf.index()).map(Vec::as_slice));
            let Some(inputs_iter) = reader.read_inputs() else {
                continue;
            };
            let Some(outputs) = reader.read_outputs() else {
                continue;
            };

            let mut times_s = Vec::new();
            for raw_t in inputs_iter {
                if !raw_t.is_finite() || raw_t < -1e-5 {
                    return Err(AssetError::parse(
                        "gltf",
                        format!("animation '{name}' has invalid timestamp {raw_t}"),
                    ));
                }
                let t = canonicalize_zero_f32(raw_t.max(0.0));
                if t > max_time_s {
                    max_time_s = t;
                }
                times_s.push(t);
            }

            let (property, values) = match outputs {
                gltf::animation::util::ReadOutputs::Translations(iter) => {
                    let mut vals = Vec::with_capacity(times_s.len() * 3);
                    for v in iter {
                        for c in v {
                            if !c.is_finite() {
                                return Err(AssetError::parse(
                                    "gltf",
                                    format!("animation '{name}' translation contains NaN/Inf"),
                                ));
                            }
                            vals.push(canonicalize_zero_f32(c * global_scale));
                        }
                    }
                    (AnimTargetProperty::Translation, vals)
                }
                gltf::animation::util::ReadOutputs::Rotations(iter) => {
                    let is_cubic = interpolation == AnimInterpolation::CubicSpline;
                    let mut vals = Vec::with_capacity(times_s.len() * 4);
                    for q_arr in iter.into_f32() {
                        if !q_arr.iter().all(|c| c.is_finite()) {
                            return Err(AssetError::parse(
                                "gltf",
                                format!("animation '{name}' rotation contains NaN/Inf"),
                            ));
                        }
                        if is_cubic {
                            for c in q_arr {
                                vals.push(canonicalize_zero_f32(c));
                            }
                        } else {
                            let v4 = Vec4::from_array(q_arr);
                            let norm = v4.try_normalize().unwrap_or(Vec4::W);
                            vals.extend_from_slice(&[
                                canonicalize_zero_f32(norm.x),
                                canonicalize_zero_f32(norm.y),
                                canonicalize_zero_f32(norm.z),
                                canonicalize_zero_f32(norm.w),
                            ]);
                        }
                    }
                    (AnimTargetProperty::Rotation, vals)
                }
                gltf::animation::util::ReadOutputs::Scales(iter) => {
                    let mut vals = Vec::with_capacity(times_s.len() * 3);
                    for v in iter {
                        for c in v {
                            if !c.is_finite() {
                                return Err(AssetError::parse(
                                    "gltf",
                                    format!("animation '{name}' scale contains NaN/Inf"),
                                ));
                            }
                            vals.push(canonicalize_zero_f32(c));
                        }
                    }
                    (AnimTargetProperty::Scale, vals)
                }
                gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => {
                    continue;
                }
            };

            channels.push(AnimChannelTrack {
                joint_index,
                property,
                interpolation,
                times_s,
                values,
            });
        }

        if channels.is_empty() && markers.is_empty() {
            continue;
        }

        let duration_s = canonicalize_zero_f32(max_time_s.max(0.0));
        let ticks_60hz = (duration_s * 60.0).round() as u32;
        let looping = extras_loop.unwrap_or_else(|| infer_clip_looping(&name));

        let marker_manifests: Vec<AnimMarkerManifest> = markers
            .iter()
            .map(|m| AnimMarkerManifest {
                name: m.name.clone(),
                tick: m.tick,
            })
            .collect();

        clips.push(CookedAnimClip {
            name: name.clone(),
            duration_s,
            ticks_60hz,
            looping,
            markers,
            channels,
        });
        manifests.push(AnimationManifest {
            name,
            duration_s,
            ticks_60hz,
            looping,
            markers: marker_manifests,
        });
    }

    if clips.is_empty() {
        return Ok((None, Vec::new()));
    }

    let anim_set = CookedAnimSet { clips };
    anim_set.validate()?;
    Ok((Some(anim_set), manifests))
}

fn parse_animation_extras(
    extras: Option<&serde_json::value::RawValue>,
) -> AssetResult<(Option<bool>, Vec<AnimMarker>, Option<f32>)> {
    let Some(raw) = extras else {
        return Ok((None, Vec::new(), None));
    };
    let val: Value = serde_json::from_str(raw.get()).map_err(|err| {
        AssetError::parse("gltf", format!("invalid animation extras JSON: {err}"))
    })?;
    let Some(obj) = val.as_object() else {
        return Ok((None, Vec::new(), None));
    };

    let looping = obj
        .get("loop")
        .and_then(Value::as_bool)
        .or_else(|| obj.get("looping").and_then(Value::as_bool));

    let duration_opt = obj
        .get("duration_s")
        .and_then(Value::as_f64)
        .filter(|d| d.is_finite() && *d >= 0.0)
        .map(|d| d as f32);

    let mut markers = Vec::new();
    if let Some(arr) = obj.get("markers").and_then(Value::as_array) {
        for item in arr {
            let m_obj = item.as_object().ok_or_else(|| {
                AssetError::parse(
                    "gltf",
                    "animation extras marker entry must be a JSON object",
                )
            })?;
            let m_name = m_obj
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| AssetError::parse("gltf", "animation marker missing 'name'"))?;
            validate_symbol_identifier(m_name)?;

            let tick = if let Some(t) = m_obj.get("tick").and_then(Value::as_u64) {
                u32::try_from(t)
                    .map_err(|_| AssetError::parse("gltf", "animation marker tick overflow"))?
            } else if let Some(ts) = m_obj.get("time_s").and_then(Value::as_f64) {
                if !ts.is_finite() || ts < 0.0 {
                    return Err(AssetError::parse("gltf", "invalid animation marker time_s"));
                }
                (ts * 60.0).round() as u32
            } else {
                return Err(AssetError::parse(
                    "gltf",
                    format!("animation marker '{m_name}' missing 'tick'"),
                ));
            };

            markers.push(AnimMarker {
                name: m_name.to_owned(),
                tick,
            });
        }
    }

    Ok((looping, markers, duration_opt))
}

fn infer_clip_looping(clip_name: &str) -> bool {
    let lower = clip_name.to_ascii_lowercase();
    for kw in [
        "idle", "walk", "run", "sprint", "jog", "loop", "breathe", "swim", "fly", "hover",
        "patrol", "strafe",
    ] {
        if lower.contains(kw) {
            return true;
        }
    }
    false
}

// =============================================================================
// 6. Automatic Warnings (`RFC-005 §5`) & Pivot Classification
// =============================================================================

fn build_automatic_warnings(
    kind: AssetKind,
    topo: &MeshTopologySummary,
    lod0_triangles: u32,
) -> Vec<AssetWarning> {
    let mut warnings = Vec::new();

    if topo.valid_triangles > 0
        && (topo.max_extent > EXTREME_SCALE_MAX_M || topo.max_extent < EXTREME_SCALE_MIN_M)
    {
        warnings.push(AssetWarning {
            code: AssetWarningCode::ExtremeScale,
            message: format!(
                "max extent {:.4} m outside [0.01, 100.0] m",
                topo.max_extent
            ),
        });
    }

    if kind == AssetKind::MeshStatic
        && (topo.open_boundary_edges > 0 || topo.non_manifold_edges > 0)
    {
        warnings.push(AssetWarning {
            code: AssetWarningCode::OpenNonManifoldWall,
            message: format!(
                "{} boundary and {} non-manifold edges",
                topo.open_boundary_edges, topo.non_manifold_edges
            ),
        });
    }

    if topo.max_extent > 0.0 && topo.max_extent < SMALL_PROP_MAX_EXTENT_M {
        let min_axis = (topo.max_extent * 0.05).max(1e-4);
        let dx = (topo.bounds_max[0] - topo.bounds_min[0]).max(min_axis);
        let dy = (topo.bounds_max[1] - topo.bounds_min[1]).max(min_axis);
        let dz = (topo.bounds_max[2] - topo.bounds_min[2]).max(min_axis);
        let eff_vol = dx * dy * dz;
        let density = (lod0_triangles as f32) / eff_vol.max(1e-9);

        if lod0_triangles > HIGH_DENSITY_SMALL_PROP_TRIS
            || (lod0_triangles >= HIGH_DENSITY_MIN_TRIS_FLOOR && density > HIGH_DENSITY_TRIS_PER_M3)
        {
            warnings.push(AssetWarning {
                code: AssetWarningCode::HighTriangleDensity,
                message: format!(
                    "{lod0_triangles} tris in {:.2} m extent ({:.0} tris/m^3)",
                    topo.max_extent, density
                ),
            });
        }
    }

    warnings
}

fn classify_pivot(min: [f32; 3], max: [f32; 3]) -> String {
    let ext = (max[0] - min[0])
        .max(max[1] - min[1])
        .max(max[2] - min[2])
        .max(1e-4);
    let cx = (min[0] + max[0]) * 0.5;
    let cy = (min[1] + max[1]) * 0.5;
    let cz = (min[2] + max[2]) * 0.5;

    if min[1].abs() <= 0.05 * ext && cx.abs() <= 0.1 * ext && cz.abs() <= 0.1 * ext {
        "bottom_center".to_owned()
    } else if cx.abs() <= 0.1 * ext && cy.abs() <= 0.1 * ext && cz.abs() <= 0.1 * ext {
        "center".to_owned()
    } else {
        "origin".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{AssetCache, atomic_write_bytes};
    use crate::cooked::{CookedAnimSet, CookedCollider, CookedMesh, CookedSkeleton};
    use crate::manifest::{CookQuality, MANIFEST_TARGET_MAX_TOKENS, estimate_manifest_tokens};
    use crate::options::{ColliderMode, IngestOptions};
    use crate::schema::validate_manifest_json;
    use glam::Vec3;
    use rapier3d::math::Isometry;
    use rapier3d::na::{Point3, Vector3};
    use rapier3d::parry::query::Ray;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static GLTF_TEST_NONCE: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let pid = std::process::id();
            let seq = GLTF_TEST_NONCE.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("tethys_gltf_ingest_test_{label}_{pid}_{seq}"));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Deterministic programmatic binary `.glb` builder packing `gltf_json` + `bin_chunk`.
    struct GlbBinBuilder {
        buf: Vec<u8>,
        views: Vec<Value>,
        accessors: Vec<Value>,
    }

    impl GlbBinBuilder {
        fn new() -> Self {
            Self {
                buf: Vec::new(),
                views: Vec::new(),
                accessors: Vec::new(),
            }
        }

        fn align4(&mut self) {
            while !self.buf.len().is_multiple_of(4) {
                self.buf.push(0);
            }
        }

        fn push_view(&mut self, raw: &[u8], target: Option<u32>) -> usize {
            self.align4();
            let offset = self.buf.len();
            self.buf.extend_from_slice(raw);
            let idx = self.views.len();
            let mut v = json!({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": raw.len(),
            });
            if let Some(t) = target {
                v["target"] = json!(t);
            }
            self.views.push(v);
            idx
        }

        fn push_positions(&mut self, positions: &[[f32; 3]]) -> usize {
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            let mut bytes = Vec::with_capacity(positions.len() * 12);
            for p in positions {
                for a in 0..3 {
                    min[a] = min[a].min(p[a]);
                    max[a] = max[a].max(p[a]);
                    bytes.extend_from_slice(&p[a].to_le_bytes());
                }
            }
            let view = self.push_view(&bytes, Some(34962));
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": positions.len(),
                "type": "VEC3",
                "min": min,
                "max": max,
            }));
            acc
        }

        fn push_vec3(&mut self, items: &[[f32; 3]]) -> usize {
            let mut bytes = Vec::with_capacity(items.len() * 12);
            for v in items {
                for c in v {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let view = self.push_view(&bytes, None);
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": items.len(),
                "type": "VEC3",
            }));
            acc
        }

        fn push_vec4(&mut self, items: &[[f32; 4]]) -> usize {
            let mut bytes = Vec::with_capacity(items.len() * 16);
            for v in items {
                for c in v {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let view = self.push_view(&bytes, None);
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": items.len(),
                "type": "VEC4",
            }));
            acc
        }

        fn push_uvs(&mut self, uvs: &[[f32; 2]]) -> usize {
            let mut bytes = Vec::with_capacity(uvs.len() * 8);
            for uv in uvs {
                bytes.extend_from_slice(&uv[0].to_le_bytes());
                bytes.extend_from_slice(&uv[1].to_le_bytes());
            }
            let view = self.push_view(&bytes, Some(34962));
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": uvs.len(),
                "type": "VEC2",
            }));
            acc
        }

        fn push_joints_u16(&mut self, joints: &[[u16; 4]]) -> usize {
            let mut bytes = Vec::with_capacity(joints.len() * 8);
            for j in joints {
                for c in j {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let view = self.push_view(&bytes, Some(34962));
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5123,
                "count": joints.len(),
                "type": "VEC4",
            }));
            acc
        }

        fn push_scalars(&mut self, vals: &[f32]) -> usize {
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                min = min.min(v);
                max = max.max(v);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let view = self.push_view(&bytes, None);
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": vals.len(),
                "type": "SCALAR",
                "min": [min],
                "max": [max],
            }));
            acc
        }

        fn push_mat4s(&mut self, mats: &[[f32; 16]]) -> usize {
            let mut bytes = Vec::with_capacity(mats.len() * 64);
            for m in mats {
                for c in m {
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let view = self.push_view(&bytes, None);
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5126,
                "count": mats.len(),
                "type": "MAT4",
            }));
            acc
        }

        fn push_indices_u32(&mut self, indices: &[u32]) -> usize {
            let mut bytes = Vec::with_capacity(indices.len() * 4);
            for &i in indices {
                bytes.extend_from_slice(&i.to_le_bytes());
            }
            let view = self.push_view(&bytes, Some(34963));
            let acc = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": view,
                "componentType": 5125,
                "count": indices.len(),
                "type": "SCALAR",
            }));
            acc
        }

        fn finish_glb(mut self, mut root_doc: Value) -> Vec<u8> {
            self.align4();
            root_doc["asset"] = json!({ "version": "2.0" });
            root_doc["buffers"] = json!([{ "byteLength": self.buf.len() }]);
            root_doc["bufferViews"] = Value::Array(self.views);
            root_doc["accessors"] = Value::Array(self.accessors);

            let mut json_bytes = serde_json::to_vec(&root_doc).expect("serialize glTF JSON");
            while !json_bytes.len().is_multiple_of(4) {
                json_bytes.push(b' ');
            }

            let total_len = 12 + 8 + json_bytes.len() + 8 + self.buf.len();
            let mut glb = Vec::with_capacity(total_len);
            glb.extend_from_slice(b"glTF");
            glb.extend_from_slice(&2_u32.to_le_bytes());
            glb.extend_from_slice(&(total_len as u32).to_le_bytes());

            glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
            glb.extend_from_slice(b"JSON");
            glb.extend_from_slice(&json_bytes);

            glb.extend_from_slice(&(self.buf.len() as u32).to_le_bytes());
            glb.extend_from_slice(b"BIN\0");
            glb.extend_from_slice(&self.buf);
            glb
        }
    }

    /// Builds a watertight 2-manifold 3D doorway wall `.glb` (`x in [-2, 2], y in [0, 3],
    /// z in [-0.5, 0.5]`) with a clean open doorway cutout (`x in [-0.6, 0.6], y in [0, 2]`).
    fn build_doorway_wall_glb() -> Vec<u8> {
        let xs = [-2.0_f32, -0.6, 0.6, 2.0];
        let ys = [0.0_f32, 2.0, 3.0];
        let zs = [-0.5_f32, 0.5];

        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        let mut vid = [[[0_u32; 2]; 3]; 4];
        for (ix, &x) in xs.iter().enumerate() {
            for (iy, &y) in ys.iter().enumerate() {
                for (iz, &z) in zs.iter().enumerate() {
                    vid[ix][iy][iz] = positions.len() as u32;
                    positions.push([x, y, z]);
                    uvs.push([(x + 2.0) * 0.25, y / 3.0]);
                }
            }
        }

        let mut indices = Vec::new();
        let mut push_quad = |a: u32, b: u32, c: u32, d: u32| {
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        };

        // Front (+Z = iz 1) and Back (-Z = iz 0) faces for all 5 solid arch cells (skipping doorway cell (1, 0)).
        for (cx, cy) in [(0, 0), (2, 0), (0, 1), (1, 1), (2, 1)] {
            // Front (+Z outward)
            push_quad(
                vid[cx][cy][1],
                vid[cx + 1][cy][1],
                vid[cx + 1][cy + 1][1],
                vid[cx][cy + 1][1],
            );
            // Back (-Z outward)
            push_quad(
                vid[cx + 1][cy][0],
                vid[cx][cy][0],
                vid[cx][cy + 1][0],
                vid[cx + 1][cy + 1][0],
            );
        }

        // Side rim quads around the closed outer & doorway perimeter (`(x_a, y_a) -> (x_b, y_b)`
        // traversed clockwise in XY so `(b_back - a_back) x (a_front - a_back)` points outward!).
        let rim_segments = [
            // Outer perimeter (clockwise when viewed from +Z -> outward normal)
            ((0, 0), (0, 1)),
            ((0, 1), (0, 2)),
            ((0, 2), (1, 2)),
            ((1, 2), (2, 2)),
            ((2, 2), (3, 2)),
            ((3, 2), (3, 1)),
            ((3, 1), (3, 0)),
            ((3, 0), (2, 0)),
            // Inner doorway arch (counter-clockwise around hole -> normal points into doorway opening!)
            ((2, 0), (2, 1)),
            ((2, 1), (1, 1)),
            ((1, 1), (1, 0)),
            // Left foot bottom
            ((1, 0), (0, 0)),
        ];
        for ((xa, ya), (xb, yb)) in rim_segments {
            push_quad(
                vid[xa][ya][0],
                vid[xa][ya][1],
                vid[xb][yb][1],
                vid[xb][yb][0],
            );
        }

        let mut b = GlbBinBuilder::new();
        let pos_acc = b.push_positions(&positions);
        let uv_acc = b.push_uvs(&uvs);
        let idx_acc = b.push_indices_u32(&indices);

        b.finish_glb(json!({
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "DoorwayWall", "mesh": 0 }],
            "materials": [{ "name": "wall_stone" }],
            "meshes": [{
                "name": "DoorwayMesh",
                "primitives": [{
                    "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                    "indices": idx_acc,
                    "material": 0
                }]
            }]
        }))
    }

    /// Builds a rigged character `.glb` with:
    /// - Skeleton: `root>hips>(spine>chest>(head,hand_l,hand_r),thigh_l,thigh_r)` + explicit
    ///   `{"sim_socket": true}` weapon socket node.
    /// - 2 materials (`armor_steel`, `cape_cloth`) across a subdivided 288-triangle skinned torso
    ///   (with unnormalized raw weights to verify normalization across `LOD0..=LOD3`).
    /// - 2 animation clips (`idle` looping, `slash_01` non-looping with `hitbox_open` &
    ///   `hitbox_close` markers).
    fn build_rigged_knight_glb() -> Vec<u8> {
        let mut b = GlbBinBuilder::new();

        // 9 skin joints:
        // 0: root -> [1: hips]
        // 1: hips -> [2: spine, 7: thigh_l, 8: thigh_r]
        // 2: spine -> [3: chest]
        // 3: chest -> [4: head, 5: hand_l, 6: hand_r]
        // Plus node 9: `weapon_mount` (extra child socket under `hand_r` with `{"sim_socket": true}`),
        // and node 10: skinned mesh node.
        let id_mat = Mat4::IDENTITY.to_cols_array();
        let ibm_acc = b.push_mat4s(&[id_mat; 9]);

        const RINGS: usize = 12;
        const SEGS: usize = 12;
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut joints = Vec::new();
        let mut weights = Vec::new();

        for r in 0..=RINGS {
            let v = (r as f32) / (RINGS as f32);
            let y = 1.8 * v;
            for s in 0..SEGS {
                let angle = (s as f32) * core::f32::consts::TAU / (SEGS as f32);
                let (sin_a, cos_a) = angle.sin_cos();
                positions.push([0.35 * cos_a, y, 0.35 * sin_a]);
                normals.push([cos_a, 0.0, sin_a]);
                uvs.push([(s as f32) / (SEGS as f32), v]);
                joints.push([1_u16, 2, 3, 4]);
                // Intentionally non-unit raw weights (sum != 1.0) to test normalization!
                weights.push([(1.0 - v) * 2.0 + 0.1, 0.8, v * 1.5, 0.2]);
            }
        }

        let mut armor_indices = Vec::new();
        let mut cape_indices = Vec::new();
        for r in 0..RINGS {
            for s in 0..SEGS {
                let next_s = (s + 1) % SEGS;
                let i00 = (r * SEGS + s) as u32;
                let i10 = (r * SEGS + next_s) as u32;
                let i01 = ((r + 1) * SEGS + s) as u32;
                let i11 = ((r + 1) * SEGS + next_s) as u32;
                let target = if r < RINGS / 2 {
                    &mut armor_indices
                } else {
                    &mut cape_indices
                };
                target.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }

        let pos_acc = b.push_positions(&positions);
        let norm_acc = b.push_vec3(&normals);
        let uv_acc = b.push_uvs(&uvs);
        let j_acc = b.push_joints_u16(&joints);
        let w_acc = b.push_vec4(&weights);
        let armor_idx_acc = b.push_indices_u32(&armor_indices);
        let cape_idx_acc = b.push_indices_u32(&cape_indices);

        // Animation 0: `idle` (duration 1.6s -> 96 ticks, looping inferred true)
        let idle_times_acc = b.push_scalars(&[0.0, 0.8, 1.6]);
        let idle_trans_acc = b.push_vec3(&[[0.0, 0.9, 0.0], [0.0, 0.92, 0.0], [0.0, 0.9, 0.0]]);

        // Animation 1: `slash_01` (duration 0.45s -> 27 ticks, looping false, 2 hitbox markers)
        let slash_times_acc = b.push_scalars(&[0.0, 0.2, 0.45]);
        let slash_rot_acc = b.push_vec4(&[
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.70710677, 0.0, 0.70710677],
            [0.0, 0.0, 0.0, 1.0],
        ]);

        b.finish_glb(json!({
            "scene": 0,
            "scenes": [{ "nodes": [0, 10] }],
            "nodes": [
                { "name": "root", "children": [1] },
                { "name": "hips", "translation": [0.0, 0.9, 0.0], "children": [2, 7, 8] },
                { "name": "spine", "translation": [0.0, 0.2, 0.0], "children": [3] },
                { "name": "chest", "translation": [0.0, 0.25, 0.0], "children": [4, 5, 6] },
                { "name": "head", "translation": [0.0, 0.3, 0.0] },
                { "name": "hand_l", "translation": [-0.45, 0.0, 0.0] },
                { "name": "hand_r", "translation": [0.45, 0.0, 0.0], "children": [9] },
                { "name": "thigh_l", "translation": [-0.18, -0.45, 0.0] },
                { "name": "thigh_r", "translation": [0.18, -0.45, 0.0] },
                { "name": "weapon_blade_tip", "translation": [0.1, 0.0, 0.0], "extras": { "sim_socket": true } },
                { "name": "KnightMeshNode", "mesh": 0, "skin": 0 }
            ],
            "skins": [{
                "name": "KnightArmature",
                "skeleton": 0,
                "joints": [0, 1, 2, 3, 4, 5, 6, 7, 8],
                "inverseBindMatrices": ibm_acc
            }],
            "materials": [
                { "name": "armor_steel" },
                { "name": "cape_cloth" }
            ],
            "meshes": [{
                "name": "KnightBody",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": norm_acc,
                            "TEXCOORD_0": uv_acc,
                            "JOINTS_0": j_acc,
                            "WEIGHTS_0": w_acc
                        },
                        "indices": armor_idx_acc,
                        "material": 0
                    },
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": norm_acc,
                            "TEXCOORD_0": uv_acc,
                            "JOINTS_0": j_acc,
                            "WEIGHTS_0": w_acc
                        },
                        "indices": cape_idx_acc,
                        "material": 1
                    }
                ]
            }],
            "animations": [
                {
                    "name": "idle",
                    "samplers": [{
                        "input": idle_times_acc,
                        "output": idle_trans_acc,
                        "interpolation": "LINEAR"
                    }],
                    "channels": [{
                        "sampler": 0,
                        "target": { "node": 1, "path": "translation" }
                    }]
                },
                {
                    "name": "slash_01",
                    "extras": {
                        "loop": false,
                        "markers": [
                            { "name": "hitbox_open", "tick": 9 },
                            { "name": "hitbox_close", "tick": 16 }
                        ]
                    },
                    "samplers": [{
                        "input": slash_times_acc,
                        "output": slash_rot_acc,
                        "interpolation": "LINEAR"
                    }],
                    "channels": [{
                        "sampler": 0,
                        "target": { "node": 6, "path": "rotation" }
                    }]
                }
            ]
        }))
    }

    #[test]
    fn static_doorway_glb_trimesh_preserves_opening_while_convex_hull_seals_it() {
        let dir = TempDir::new("doorway_glb");
        let glb = build_doorway_wall_glb();

        // 1. Default ingestion selects `TrimeshStatic`, keeps manifest < 250 tokens, and passes JSON Schema.
        let ctx_trimesh = IngestContext::new(
            dir.path(),
            "env/doorway.glb",
            "b3_0123456789abcdef",
            IngestOptions::default(),
        );
        let res_trimesh = ingest_gltf(&ctx_trimesh, &glb).unwrap();
        assert_eq!(res_trimesh.manifest.kind, AssetKind::MeshStatic);
        assert_eq!(res_trimesh.manifest.cook_quality, CookQuality::Final);
        assert!(
            res_trimesh.manifest.warnings.is_empty(),
            "watertight 2-manifold doorway arch must emit zero topology warnings: {:?}",
            res_trimesh.manifest.warnings
        );
        assert_eq!(
            res_trimesh.manifest.collider.as_ref().unwrap().mode,
            ColliderMode::TrimeshStatic
        );
        assert_eq!(res_trimesh.manifest.materials, vec!["wall_stone"]);
        assert!(res_trimesh.dependency_paths.is_empty());

        let json_val = res_trimesh.manifest.to_canonical_json_value().unwrap();
        validate_manifest_json(&json_val).unwrap();
        let llm_projected = res_trimesh
            .manifest
            .pruned_for_token_budget(MANIFEST_TARGET_MAX_TOKENS - 1);
        validate_manifest_json(&llm_projected.to_canonical_json_value().unwrap()).unwrap();
        let tokens = estimate_manifest_tokens(&llm_projected);
        assert!(
            tokens < MANIFEST_TARGET_MAX_TOKENS,
            "static doorway LLM manifest projection must be < {MANIFEST_TARGET_MAX_TOKENS} tokens, got {tokens}"
        );

        // Also verify `fast_preview: true` emits single-LOD `CookQuality::Preview` and stays < 250
        // tokens under the LLM-facing token-budget projection (and directly when visual-only).
        let res_preview = ingest_gltf(
            &IngestContext::new(
                dir.path(),
                "env/doorway.glb",
                "b3_0123456789abcdef",
                IngestOptions {
                    fast_preview: true,
                    collider_mode: Some(ColliderMode::None),
                    ..IngestOptions::default()
                },
            ),
            &glb,
        )
        .unwrap();
        assert_eq!(res_preview.manifest.cook_quality, CookQuality::Preview);
        assert_eq!(res_preview.manifest.lods.len(), 1);
        assert!(
            estimate_manifest_tokens(&res_preview.manifest) < MANIFEST_TARGET_MAX_TOKENS,
            "single-artifact static doorway manifest must be < 250 tokens even unpruned"
        );

        // Verify `.tmesh` and `.tcol` binary encode/decode round-trip.
        let mesh_bytes = res_trimesh
            .artifacts
            .mesh
            .as_ref()
            .unwrap()
            .encode_bytes()
            .unwrap();
        let decoded_mesh = CookedMesh::decode_bytes(&mesh_bytes).unwrap();
        assert_eq!(decoded_mesh.materials, res_trimesh.manifest.materials);
        for v in &decoded_mesh.lods[0].vertices {
            let n_len = Vec3::from_array(v.normal).length();
            let t_len = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]).length();
            assert!((n_len - 1.0).abs() < 1e-4);
            assert!((t_len - 1.0).abs() < 1e-4);
        }

        let tcol_bytes = res_trimesh
            .artifacts
            .collider
            .as_ref()
            .unwrap()
            .encode_bytes()
            .unwrap();
        let trimesh_col = CookedCollider::decode_bytes(&tcol_bytes).unwrap();
        let trimesh_shape = trimesh_col.to_rapier_shared_shape(Vec3::ONE).unwrap();

        // 2. Explicit `ConvexHull` seals the doorway opening!
        let ctx_hull = IngestContext::new(
            dir.path(),
            "env/doorway_wall.glb",
            "b3_0123456789abcdef0123456789abcdef",
            IngestOptions {
                collider_mode: Some(ColliderMode::ConvexHull),
                ..IngestOptions::default()
            },
        );
        let res_hull = ingest_gltf(&ctx_hull, &glb).unwrap();
        let hull_shape = res_hull
            .artifacts
            .collider
            .as_ref()
            .unwrap()
            .to_rapier_shared_shape(Vec3::ONE)
            .unwrap();

        let iso = Isometry::identity();
        let ray_through_door = Ray::new(Point3::new(0.0, 1.0, -2.0), Vector3::new(0.0, 0.0, 1.0));
        let ray_into_pillar = Ray::new(Point3::new(-1.3, 1.0, -2.0), Vector3::new(0.0, 0.0, 1.0));
        let doorway_center_pt = Point3::new(0.0, 1.0, 0.0);

        assert!(
            trimesh_shape
                .cast_ray(&iso, &ray_through_door, 10.0, true)
                .is_none(),
            "trimesh_static MUST keep the open doorway passable to rays"
        );
        assert!(
            trimesh_shape
                .cast_ray(&iso, &ray_into_pillar, 10.0, true)
                .is_some(),
            "trimesh_static MUST block rays hitting solid pillars"
        );
        let proj = trimesh_shape.project_point(&iso, &doorway_center_pt, true);
        let dist_to_wall = (proj.point - doorway_center_pt).norm();
        assert!(
            dist_to_wall >= 0.59,
            "point at center of doorway must remain >= 0.6m clear of pillars/lintel, got {dist_to_wall}"
        );

        assert!(
            hull_shape
                .cast_ray(&iso, &ray_through_door, 10.0, true)
                .is_some(),
            "convex_hull seals the concave doorway opening"
        );
        assert!(
            hull_shape.contains_point(&iso, &doorway_center_pt),
            "convex_hull encloses the doorway center point inside solid hull volume"
        );
    }

    #[test]
    fn rigged_character_glb_parity_lods_normalized_weights_and_token_budget() {
        let dir = TempDir::new("rigged_knight");
        let glb = build_rigged_knight_glb();

        // 1. `fast_preview: true` emits ONLY LOD0 with `CookQuality::Preview`.
        let preview_ctx = IngestContext::new(
            dir.path(),
            "characters/knight.glb",
            "b3_9e1c4a0123456789",
            IngestOptions {
                fast_preview: true,
                ..IngestOptions::default()
            },
        );
        let preview_res = ingest_gltf(&preview_ctx, &glb).unwrap();
        assert_eq!(preview_res.manifest.cook_quality, CookQuality::Preview);
        assert_eq!(preview_res.manifest.lods.len(), 1);
        assert_eq!(preview_res.artifacts.mesh.as_ref().unwrap().lods.len(), 1);

        // 2. Full production cook (`fast_preview: false`) emits `LOD0..=LOD3` + `.tskel` + `.tanim` + `.tcol`.
        let final_ctx = IngestContext::new(
            dir.path(),
            "characters/knight.glb",
            "b3_9e1c4a0123456789",
            IngestOptions::default(),
        );
        let res = ingest_gltf(&final_ctx, &glb).unwrap();
        assert_eq!(res.manifest.kind, AssetKind::MeshRigged);
        assert_eq!(res.manifest.cook_quality, CookQuality::Final);
        assert_eq!(
            res.manifest.collider.as_ref().unwrap().mode,
            ColliderMode::PrimitiveFit
        );
        assert_eq!(
            res.manifest.collider.as_ref().unwrap().shape.as_deref(),
            Some("capsule")
        );

        // Verify `.tmesh`, `.tskel`, and `.tanim` binary codec round-trips.
        let mesh =
            CookedMesh::decode_bytes(&res.artifacts.mesh.as_ref().unwrap().encode_bytes().unwrap())
                .unwrap();
        let skel = CookedSkeleton::decode_bytes(
            &res.artifacts
                .skeleton
                .as_ref()
                .unwrap()
                .encode_bytes()
                .unwrap(),
        )
        .unwrap();
        let anims = CookedAnimSet::decode_bytes(
            &res.artifacts
                .animations
                .as_ref()
                .unwrap()
                .encode_bytes()
                .unwrap(),
        )
        .unwrap();

        // Check compact hierarchy & sockets (`root`, `head`, `hand_l`, `hand_r`, `weapon_blade_tip`).
        assert_eq!(
            skel.hierarchy_compact,
            "root>hips>(spine>chest>(head,hand_l,hand_r>weapon_blade_tip),thigh_l,thigh_r)"
        );
        for expected_sock in ["root", "head", "hand_l", "hand_r", "weapon_blade_tip"] {
            assert!(
                skel.sockets.iter().any(|s| s == expected_sock),
                "expected socket '{expected_sock}' in {:?}",
                skel.sockets
            );
        }

        // Check 100% parity between `AssetManifest` and cooked `.tmesh` / `.tskel` / `.tanim`!
        assert_eq!(res.manifest.materials, vec!["armor_steel", "cape_cloth"]);
        assert_eq!(res.manifest.materials, mesh.materials);

        let skel_man = res.manifest.skeleton.as_ref().unwrap();
        assert_eq!(skel_man.bone_count, skel.joints.len() as u32);
        assert_eq!(skel_man.sockets, skel.sockets);
        assert_eq!(skel_man.hierarchy_compact, skel.hierarchy_compact);
        let cooked_bone_set: BTreeSet<String> =
            skel.joints.iter().map(|j| j.name.clone()).collect();
        assert_eq!(skel_man.all_bones_and_sockets(), cooked_bone_set);

        assert_eq!(res.manifest.animations.len(), 2);
        assert_eq!(anims.clips.len(), 2);
        for (m_clip, c_clip) in res.manifest.animations.iter().zip(anims.clips.iter()) {
            assert_eq!(m_clip.name, c_clip.name);
            assert_eq!(m_clip.ticks_60hz, c_clip.ticks_60hz);
            assert_eq!(m_clip.looping, c_clip.looping);
            assert!((m_clip.duration_s - c_clip.duration_s).abs() < 1e-6);
            assert_eq!(m_clip.markers.len(), c_clip.markers.len());
            for (mm, cm) in m_clip.markers.iter().zip(c_clip.markers.iter()) {
                assert_eq!(mm.name, cm.name);
                assert_eq!(mm.tick, cm.tick);
            }
        }
        assert_eq!(res.manifest.animations[0].name, "idle");
        assert!(res.manifest.animations[0].looping);
        assert_eq!(res.manifest.animations[0].ticks_60hz, 96);
        assert_eq!(res.manifest.animations[1].name, "slash_01");
        assert!(!res.manifest.animations[1].looping);
        assert_eq!(res.manifest.animations[1].ticks_60hz, 27);
        assert_eq!(res.manifest.animations[1].markers.len(), 2);

        // Check `cooked_artifacts` keys.
        for key in ["mesh", "collider", "sdf", "skeleton", "animations"] {
            assert!(
                res.manifest.cooked_artifacts.contains_key(key),
                "missing cooked_artifacts['{key}']"
            );
        }
        assert!(!preview_res.manifest.cooked_artifacts.contains_key("sdf"));
        assert!(preview_res.artifacts.sdf.is_none());
        assert!(res.artifacts.sdf.is_some());

        // Check `LOD0..=LOD3` generation and normalized bone weights (`sum == 1.0`) on every vertex!
        assert_eq!(mesh.lods.len(), 4);
        for lod in &mesh.lods {
            assert!(lod.triangle_count() > 0);
            for v in &lod.vertices {
                let w = v.weights.expect("skinned LOD vertex must retain weights");
                let sum: f32 = w.iter().sum();
                assert!(
                    (sum - 1.0).abs() <= 1e-5,
                    "LOD{} vertex bone weight sum {sum} != 1.0",
                    lod.level
                );
            }
        }

        // Validate JSON Schema Draft 2020-12 and `< 250` LLM token budget!
        res.manifest.validate().unwrap();
        validate_manifest_json(&res.manifest.to_canonical_json_value().unwrap()).unwrap();
        let llm_manifest = res
            .manifest
            .pruned_for_token_budget(MANIFEST_TARGET_MAX_TOKENS - 1);
        llm_manifest.validate().unwrap();
        validate_manifest_json(&llm_manifest.to_canonical_json_value().unwrap()).unwrap();
        assert!(estimate_manifest_tokens(&llm_manifest) < MANIFEST_TARGET_MAX_TOKENS);
    }

    #[test]
    fn open_doorway_wall_glb_preserves_boundary_across_lods_and_emits_open_wall_warning() {
        let dir = TempDir::new("open_doorway_lods");
        const NX: usize = 8;
        const NY: usize = 6;
        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        let mut grid = vec![vec![0_u32; NX + 1]; NY + 1];

        for (iy, row) in grid.iter_mut().enumerate() {
            for (ix, slot) in row.iter_mut().enumerate() {
                let u = (ix as f32) / (NX as f32);
                let v = (iy as f32) / (NY as f32);
                *slot = positions.len() as u32;
                positions.push([-2.0 + 4.0 * u, 3.0 * v, 0.0]);
                uvs.push([u, v]);
            }
        }
        let mut indices = Vec::new();
        for iy in 0..NY {
            for ix in 0..NX {
                if (3..5).contains(&ix) && iy < 4 {
                    continue;
                }
                let i00 = grid[iy][ix];
                let i10 = grid[iy][ix + 1];
                let i01 = grid[iy + 1][ix];
                let i11 = grid[iy + 1][ix + 1];
                indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
            }
        }

        let mut b = GlbBinBuilder::new();
        let pos_acc = b.push_positions(&positions);
        let uv_acc = b.push_uvs(&uvs);
        let idx_acc = b.push_indices_u32(&indices);
        let glb = b.finish_glb(json!({
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "materials": [{ "name": "plaster_wall" }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": pos_acc, "TEXCOORD_0": uv_acc },
                    "indices": idx_acc,
                    "material": 0
                }]
            }]
        }));

        let ctx = IngestContext::new(
            dir.path(),
            "rooms/corridor_door.glb",
            "b3_abcdef0123456789",
            IngestOptions::default(),
        );
        let res = ingest_gltf(&ctx, &glb).unwrap();
        assert!(
            res.manifest
                .warnings
                .iter()
                .any(|w| w.code == AssetWarningCode::OpenNonManifoldWall),
            "single-sided open wall must trigger OPEN_NON_MANIFOLD_WALL warning"
        );

        let lods = &res.artifacts.mesh.as_ref().unwrap().lods;
        assert!(lods.len() >= 3);

        let boundary_edges_of = |lod: &CookedMeshLod| -> BTreeSet<([i64; 3], [i64; 3])> {
            let mut map: BTreeMap<([i64; 3], [i64; 3]), u32> = BTreeMap::new();
            let q = |p: [f32; 3]| -> [i64; 3] {
                [
                    (f64::from(p[0]) * 10_000.0).round() as i64,
                    (f64::from(p[1]) * 10_000.0).round() as i64,
                    (f64::from(p[2]) * 10_000.0).round() as i64,
                ]
            };
            for tri in lod.indices.chunks_exact(3) {
                let pts = [
                    q(lod.vertices[tri[0] as usize].pos),
                    q(lod.vertices[tri[1] as usize].pos),
                    q(lod.vertices[tri[2] as usize].pos),
                ];
                for k in 0..3 {
                    let a = pts[k];
                    let b = pts[(k + 1) % 3];
                    let e = if a < b { (a, b) } else { (b, a) };
                    *map.entry(e).or_insert(0) += 1;
                }
            }
            map.into_iter()
                .filter_map(|(e, c)| (c == 1).then_some(e))
                .collect()
        };

        let lod0_boundary = boundary_edges_of(&lods[0]);
        assert!(!lod0_boundary.is_empty());
        for lod in lods.iter().skip(1) {
            assert_eq!(
                boundary_edges_of(lod),
                lod0_boundary,
                "open doorway boundary must remain 100% preserved at LOD{}",
                lod.level
            );
        }
    }

    #[test]
    fn sandboxed_gltf_rejects_traversal_and_remote_uris_while_tracking_valid_external_deps() {
        let dir = TempDir::new("sandbox_uris");
        let root = dir.path();

        let make_gltf_with_buffer_uri = |uri: &str, byte_len: usize| -> Vec<u8> {
            serde_json::to_vec(&json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "uri": uri, "byteLength": byte_len }],
                "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
                "accessors": [{
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0]
                }],
                "meshes": [{
                    "primitives": [{ "attributes": { "POSITION": 0 } }]
                }],
                "scenes": [{ "nodes": [0] }],
                "nodes": [{ "mesh": 0 }]
            }))
            .unwrap()
        };

        let ctx = IngestContext::new(
            root,
            "models/prop.gltf",
            "b3_1234567890abcdef1234567890abcdef",
            IngestOptions::default(),
        );

        // 1. Traversal, absolute, backslash, and scheme URIs MUST fail with `ERR_ASSET_INVALID_PATH`!
        for forbidden_uri in [
            "../../etc/passwd",
            "../outside.bin",
            "/etc/passwd",
            "http://evil.com/a.bin",
            "https://evil.com/a.bin",
            "file:///etc/passwd",
            "sub\\evil.bin",
            "%2e%2e/secret.bin",
        ] {
            let bad_gltf = make_gltf_with_buffer_uri(forbidden_uri, 36);
            let err = ingest_gltf(&ctx, &bad_gltf).unwrap_err();
            assert_eq!(
                err.code(),
                "ERR_ASSET_INVALID_PATH",
                "URI '{forbidden_uri}' must fail with ERR_ASSET_INVALID_PATH, got {err:?}"
            );
        }

        // Also verify `images[].uri` rejects traversal / remote URIs with `ERR_ASSET_INVALID_PATH`!
        let mut raw_tri = Vec::new();
        for p in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                raw_tri.extend_from_slice(&c.to_le_bytes());
            }
        }
        let b64_tri = format!(
            "data:application/octet-stream;base64,{}",
            BASE64_STD.encode(&raw_tri)
        );
        let bad_img_gltf = serde_json::to_vec(&json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": b64_tri, "byteLength": 36 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0.0, 0.0, 0.0],
                "max": [1.0, 1.0, 0.0]
            }],
            "images": [{ "uri": "http://evil.com/tex.png" }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
        }))
        .unwrap();
        assert_eq!(
            ingest_gltf(&ctx, &bad_img_gltf).unwrap_err().code(),
            "ERR_ASSET_INVALID_PATH"
        );

        // 2. Oversized declared buffer (`> 64 MiB`) rejected BEFORE reading or decoding!
        let huge_gltf = make_gltf_with_buffer_uri("prop.bin", MAX_GLB_BUFFER_BYTES + 1024);
        assert_eq!(
            ingest_gltf(&ctx, &huge_gltf).unwrap_err().code(),
            "ERR_ASSET_MEMORY_LIMIT"
        );

        // 3. Valid external `.bin` and `.png` inside `ctx.project_root` load cleanly, populate
        //    sorted deduplicated `dependency_paths`, and integrate with `AssetCache::store_with_deps`!
        let valid_gltf_bytes = serde_json::to_vec(&json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": "./buffers/prop.bin", "byteLength": 36 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0.0, 0.0, 0.0],
                "max": [1.0, 1.0, 0.0]
            }],
            "images": [{ "uri": "tex/albedo.png" }],
            "materials": [{ "name": "stone_mat" }],
            "meshes": [{
                "primitives": [{ "attributes": { "POSITION": 0 }, "material": 0 }]
            }],
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }]
        }))
        .unwrap();

        atomic_write_bytes(&root.join("models/prop.gltf"), &valid_gltf_bytes).unwrap();
        atomic_write_bytes(&root.join("models/buffers/prop.bin"), &raw_tri).unwrap();
        atomic_write_bytes(&root.join("models/tex/albedo.png"), b"PNG_STUB_BYTES").unwrap();

        let cache = AssetCache::open(root).unwrap();
        let (_, _, key) = cache
            .compute_lookup_key_for_asset("models/prop.gltf", &IngestOptions::default())
            .unwrap();
        let real_ctx = IngestContext::new(root, "models/prop.gltf", &key, IngestOptions::default());
        let res = ingest_gltf(&real_ctx, &valid_gltf_bytes).unwrap();
        assert_eq!(
            res.dependency_paths,
            vec![
                "models/buffers/prop.bin".to_owned(),
                "models/tex/albedo.png".to_owned()
            ]
        );

        // Persist cooked artifacts and store in `AssetCache` with `res.dependency_paths`.
        let tmesh_rel = &res.manifest.cooked_artifacts["mesh"];
        let tcol_rel = &res.manifest.cooked_artifacts["collider"];
        let tsdf_rel = &res.manifest.cooked_artifacts["sdf"];
        res.artifacts
            .mesh
            .as_ref()
            .unwrap()
            .write_to_file(&root.join(tmesh_rel))
            .unwrap();
        res.artifacts
            .collider
            .as_ref()
            .unwrap()
            .write_to_file(&root.join(tcol_rel))
            .unwrap();
        res.artifacts
            .sdf
            .as_ref()
            .unwrap()
            .write_to_file(&root.join(tsdf_rel))
            .unwrap();
        cache
            .store_with_deps(
                "models/prop.gltf",
                &IngestOptions::default(),
                &res.manifest,
                &res.dependency_paths,
            )
            .unwrap();
        assert!(
            cache
                .lookup_fast("models/prop.gltf", &IngestOptions::default(), true)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn automatic_warnings_vhacd_primitive_fit_scale_override_and_nan_neg_zero_hygiene() {
        let dir = TempDir::new("warnings_and_modes");

        let make_scaled_cube_glb = |half_ext: f32, subdiv: usize| -> Vec<u8> {
            let mut positions = Vec::new();
            let mut indices = Vec::new();
            // Build 6 faces of an axis-aligned cube `[-half_ext, half_ext]^3`, each subdivided `subdiv x subdiv`.
            let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
                ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
                ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
                ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ];
            for (n, u_ax, v_ax) in faces {
                let base = positions.len() as u32;
                let nv = Vec3::from_array(n);
                let uv = Vec3::from_array(u_ax);
                let vv = Vec3::from_array(v_ax);
                for iy in 0..=subdiv {
                    for ix in 0..=subdiv {
                        let su = -1.0 + 2.0 * (ix as f32) / (subdiv as f32);
                        let sv = -1.0 + 2.0 * (iy as f32) / (subdiv as f32);
                        let p = (nv + uv * su + vv * sv) * half_ext;
                        positions.push([if p.x == 0.0 { -0.0 } else { p.x }, p.y, p.z]);
                    }
                }
                let stride = (subdiv + 1) as u32;
                for iy in 0..(subdiv as u32) {
                    for ix in 0..(subdiv as u32) {
                        let i00 = base + iy * stride + ix;
                        let i10 = i00 + 1;
                        let i01 = i00 + stride;
                        let i11 = i01 + 1;
                        indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
                    }
                }
            }
            let mut b = GlbBinBuilder::new();
            let pos_acc = b.push_positions(&positions);
            let idx_acc = b.push_indices_u32(&indices);
            b.finish_glb(json!({
                "scene": 0,
                "scenes": [{ "nodes": [0] }],
                "nodes": [{ "mesh": 0 }],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": pos_acc }, "indices": idx_acc }] }]
            }))
        };

        // 1. `EXTREME_SCALE` (> 100 m): 160 m cube (`half_ext = 80.0`) emits `EXTREME_SCALE`,
        //    and `scale_override: Some(0.01)` normalizes it to 1.6 m (clearing `EXTREME_SCALE`!).
        let giant_glb = make_scaled_cube_glb(80.0, 1);
        let res_giant = ingest_gltf(
            &IngestContext::new(
                dir.path(),
                "props/giant.glb",
                "b3_aaaa111122223333",
                IngestOptions::default(),
            ),
            &giant_glb,
        )
        .unwrap();
        assert!(
            res_giant
                .manifest
                .warnings
                .iter()
                .any(|w| w.code == AssetWarningCode::ExtremeScale)
        );

        let res_rescaled = ingest_gltf(
            &IngestContext::new(
                dir.path(),
                "props/giant.glb",
                "b3_aaaa111122223333",
                IngestOptions {
                    scale_override: Some(0.01),
                    ..IngestOptions::default()
                },
            ),
            &giant_glb,
        )
        .unwrap();
        assert!(
            !res_rescaled
                .manifest
                .warnings
                .iter()
                .any(|w| w.code == AssetWarningCode::ExtremeScale)
        );
        assert!((res_rescaled.manifest.bounds_m.unwrap().size[0] - 1.6).abs() < 1e-4);

        // 2. `EXTREME_SCALE` (< 0.01 m): 0.004 m cube (`half_ext = 0.002`).
        let tiny_glb = make_scaled_cube_glb(0.002, 1);
        let res_tiny = ingest_gltf(
            &IngestContext::new(
                dir.path(),
                "props/tiny.glb",
                "b3_bbbb111122223333",
                IngestOptions::default(),
            ),
            &tiny_glb,
        )
        .unwrap();
        assert!(
            res_tiny
                .manifest
                .warnings
                .iter()
                .any(|w| w.code == AssetWarningCode::ExtremeScale)
        );

        // 3. `HIGH_TRIANGLE_DENSITY`: 0.2 m small prop (`half_ext = 0.1`, `vol = 0.008 m^3`) with
        //    `6 * 2 * 6^2 = 432` triangles (`54_000 tris/m^3 > 25_000 tris/m^3`), closed manifold
        //    (so NO `OPEN_NON_MANIFOLD_WALL`), plus `-0.0 -> +0.0` canonicalization check!
        let dense_glb = make_scaled_cube_glb(0.1, 6);
        let res_dense = ingest_gltf(
            &IngestContext::new(
                dir.path(),
                "props/gem.glb",
                "b3_cccc111122223333",
                IngestOptions {
                    collider_mode: Some(ColliderMode::PrimitiveFit),
                    ..IngestOptions::default()
                },
            ),
            &dense_glb,
        )
        .unwrap();
        assert!(
            res_dense
                .manifest
                .warnings
                .iter()
                .any(|w| w.code == AssetWarningCode::HighTriangleDensity)
        );
        assert!(
            !res_dense
                .manifest
                .warnings
                .iter()
                .any(|w| w.code == AssetWarningCode::OpenNonManifoldWall)
        );
        assert_eq!(
            res_dense.manifest.collider.as_ref().unwrap().mode,
            ColliderMode::PrimitiveFit
        );
        for v in &res_dense.artifacts.mesh.as_ref().unwrap().lods[0].vertices {
            for c in v.pos {
                if c == 0.0 {
                    assert_eq!(
                        c.to_bits(),
                        0.0_f32.to_bits(),
                        "-0.0 must canonicalize to +0.0"
                    );
                }
            }
        }

        // 4. `CompoundVhacd` and `ColliderMode::None` on concave doorway `.glb`.
        let doorway_glb = build_doorway_wall_glb();
        let res_vhacd = ingest_gltf(
            &IngestContext::new(
                dir.path(),
                "props/arch.glb",
                "b3_dddd111122223333",
                IngestOptions {
                    collider_mode: Some(ColliderMode::CompoundVhacd),
                    vhacd_max_hulls: Some(6),
                    ..IngestOptions::default()
                },
            ),
            &doorway_glb,
        )
        .unwrap();
        let col_man = res_vhacd.manifest.collider.as_ref().unwrap();
        assert_eq!(col_man.mode, ColliderMode::CompoundVhacd);
        assert!((1..=6).contains(&col_man.hull_count.unwrap()));
        assert!(col_man.volumetric_error_ratio.unwrap() >= 0.0);

        let res_none = ingest_gltf(
            &IngestContext::new(
                dir.path(),
                "props/foliage.glb",
                "b3_eeee111122223333",
                IngestOptions {
                    collider_mode: Some(ColliderMode::None),
                    ..IngestOptions::default()
                },
            ),
            &doorway_glb,
        )
        .unwrap();
        assert!(res_none.artifacts.collider.is_none());
        assert!(!res_none.manifest.cooked_artifacts.contains_key("collider"));
        assert_eq!(
            res_none.manifest.collider.as_ref().unwrap().mode,
            ColliderMode::None
        );

        // 5. `NaN` geometry MUST be rejected cleanly with `ERR_ASSET_PARSE`!
        let mut nan_builder = GlbBinBuilder::new();
        let mut nan_pos_bytes = Vec::new();
        for c in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, f32::NAN, 0.0] {
            nan_pos_bytes.extend_from_slice(&c.to_le_bytes());
        }
        let nan_view = nan_builder.push_view(&nan_pos_bytes, Some(34962));
        nan_builder.accessors.push(json!({
            "bufferView": nan_view,
            "componentType": 5126,
            "count": 3,
            "type": "VEC3"
        }));
        let nan_glb = nan_builder.finish_glb(json!({
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
        }));
        let nan_err = ingest_gltf(
            &IngestContext::new(
                dir.path(),
                "props/nan.glb",
                "b3_ffff111122223333",
                IngestOptions::default(),
            ),
            &nan_glb,
        )
        .unwrap_err();
        assert_eq!(nan_err.code(), "ERR_ASSET_PARSE");
    }

    #[test]
    fn non_joint_animation_channel_does_not_alias_skeleton_joint() {
        let dir = TempDir::new("non_joint_anim_channel");

        // Node 0: "Armature" (non-joint container node!) -> if aliased via raw node index it would
        // collide with skeleton joint 0 ("root")!
        // Node 1: "root"  -> skeleton joint 0
        // Node 2: "spine" -> skeleton joint 1
        // Node 3: "MeshNode" (skinned mesh node, non-joint)
        let mut b = GlbBinBuilder::new();
        let id_mat = Mat4::IDENTITY.to_cols_array();
        let ibm_acc = b.push_mat4s(&[id_mat; 2]);
        let pos_acc = b.push_positions(&[[-0.4, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 1.2, 0.0]]);
        let j_acc = b.push_joints_u16(&[[0, 1, 0, 0]; 3]);
        let w_acc = b.push_vec4(&[[0.5, 0.5, 0.0, 0.0]; 3]);
        let idx_acc = b.push_indices_u32(&[0, 1, 2]);

        let times_acc = b.push_scalars(&[0.0, 0.5, 1.0]);
        let arm_trans_acc = b.push_vec3(&[[99.0, 0.0, 0.0], [100.0, 0.0, 0.0], [99.0, 0.0, 0.0]]);
        let mesh_scale_acc = b.push_vec3(&[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]]);
        let spine_rot_acc = b.push_vec4(&[
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.38268343, 0.0, 0.9238795],
            [0.0, 0.0, 0.0, 1.0],
        ]);

        let rigged_glb = b.finish_glb(json!({
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "name": "Armature", "children": [1, 3] },
                { "name": "root", "children": [2] },
                { "name": "spine", "translation": [0.0, 0.6, 0.0] },
                { "name": "MeshNode", "mesh": 0, "skin": 0 }
            ],
            "skins": [{
                "name": "RigSkin",
                "skeleton": 1,
                "joints": [1, 2],
                "inverseBindMatrices": ibm_acc
            }],
            "meshes": [{
                "primitives": [{
                    "attributes": {
                        "POSITION": pos_acc,
                        "JOINTS_0": j_acc,
                        "WEIGHTS_0": w_acc
                    },
                    "indices": idx_acc
                }]
            }],
            "animations": [
                {
                    "name": "walk",
                    "samplers": [
                        { "input": times_acc, "output": arm_trans_acc, "interpolation": "LINEAR" },
                        { "input": times_acc, "output": mesh_scale_acc, "interpolation": "LINEAR" },
                        { "input": times_acc, "output": spine_rot_acc, "interpolation": "LINEAR" }
                    ],
                    "channels": [
                        { "sampler": 0, "target": { "node": 0, "path": "translation" } },
                        { "sampler": 1, "target": { "node": 3, "path": "scale" } },
                        { "sampler": 2, "target": { "node": 2, "path": "rotation" } }
                    ]
                },
                {
                    "name": "armature_only",
                    "samplers": [
                        { "input": times_acc, "output": arm_trans_acc, "interpolation": "LINEAR" }
                    ],
                    "channels": [
                        { "sampler": 0, "target": { "node": 0, "path": "translation" } }
                    ]
                }
            ]
        }));

        let ctx = IngestContext::new(
            dir.path(),
            "characters/armature_anim.glb",
            "b3_1122334455667788",
            IngestOptions {
                fast_preview: true,
                ..IngestOptions::default()
            },
        );
        let res = ingest_gltf(&ctx, &rigged_glb).unwrap();
        let skel = res.artifacts.skeleton.as_ref().unwrap();
        let joint_names: Vec<&str> = skel.joints.iter().map(|j| j.name.as_str()).collect();
        assert_eq!(joint_names, vec!["root", "spine"]);

        let anims = res.artifacts.animations.as_ref().unwrap();
        assert_eq!(
            anims.clips.len(),
            1,
            "non-joint-only clip must not emit empty ghost animation clip"
        );
        let walk = &anims.clips[0];
        assert_eq!(walk.name, "walk");
        assert_eq!(
            walk.channels.len(),
            1,
            "Armature (node 0) and MeshNode (node 3) channels must be skipped"
        );
        let track = &walk.channels[0];
        assert_eq!(
            track.joint_index, 1,
            "only real 'spine' joint (index 1) must be emitted; Armature node 0 must NOT alias joint 0"
        );
        assert_eq!(track.property, AnimTargetProperty::Rotation);
        assert!(
            walk.channels
                .iter()
                .all(|ch| (ch.joint_index as usize) < skel.joints.len() && ch.joint_index != 0)
        );

        // Also verify a static glTF (no skeleton) with a node animation emits zero bogus bone tracks.
        let mut sb = GlbBinBuilder::new();
        let spos_acc = sb.push_positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let sidx_acc = sb.push_indices_u32(&[0, 1, 2]);
        let stimes_acc = sb.push_scalars(&[0.0, 1.0]);
        let strans_acc = sb.push_vec3(&[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let static_anim_glb = sb.finish_glb(json!({
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "SpinningProp", "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": spos_acc }, "indices": sidx_acc }] }],
            "animations": [{
                "name": "bob",
                "samplers": [{ "input": stimes_acc, "output": strans_acc, "interpolation": "LINEAR" }],
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }]
            }]
        }));
        let static_res = ingest_gltf(
            &IngestContext::new(
                dir.path(),
                "props/static_bob.glb",
                "b3_8877665544332211",
                IngestOptions {
                    fast_preview: true,
                    ..IngestOptions::default()
                },
            ),
            &static_anim_glb,
        )
        .unwrap();
        assert_eq!(static_res.manifest.kind, AssetKind::MeshStatic);
        assert!(static_res.artifacts.animations.is_none());
        assert!(static_res.manifest.animations.is_empty());
        assert!(
            !static_res
                .manifest
                .cooked_artifacts
                .contains_key("animations")
        );
    }

    #[test]
    fn gltf_external_uri_percent_encoded_space_resolves_safely() {
        let dir = TempDir::new("percent_encoded_uri");
        let root = dir.path();

        let mut raw_tri = Vec::new();
        for p in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                raw_tri.extend_from_slice(&c.to_le_bytes());
            }
        }
        atomic_write_bytes(&root.join("sub dir/mesh data.bin"), &raw_tri).unwrap();
        atomic_write_bytes(&root.join("sub dir/albedo map.png"), b"PNG_STUB").unwrap();

        let make_gltf = |buf_uri: &str, img_uri: Option<&str>| -> Vec<u8> {
            let mut doc = json!({
                "asset": { "version": "2.0" },
                "buffers": [{ "uri": buf_uri, "byteLength": 36 }],
                "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
                "accessors": [{
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0]
                }],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
                "scenes": [{ "nodes": [0] }],
                "nodes": [{ "mesh": 0 }]
            });
            if let Some(iu) = img_uri {
                doc["images"] = json!([{ "uri": iu }]);
            }
            serde_json::to_vec(&doc).unwrap()
        };

        let ctx = IngestContext::new(
            root,
            "prop.gltf",
            "b3_aabbccddeeff0011",
            IngestOptions {
                fast_preview: true,
                ..IngestOptions::default()
            },
        );

        let valid_gltf = make_gltf(
            "sub%20dir/mesh%20data.bin",
            Some("sub%20dir/albedo%20map.png"),
        );
        let res = ingest_gltf(&ctx, &valid_gltf).unwrap();
        assert_eq!(
            res.dependency_paths,
            vec![
                "sub dir/albedo map.png".to_owned(),
                "sub dir/mesh data.bin".to_owned(),
            ]
        );

        for forbidden_uri in [
            "%2e%2e/secret.bin",
            "%2E%2E/secret.bin",
            "%00bad.bin",
            "sub%2fsecret.bin",
            "sub%5csecret.bin",
            "sub%0abad.bin",
            "sub%7fbad.bin",
            "C%3a/evil.bin",
            "bad%2.bin",
            "bad%ZZ.bin",
            "bad%FF.bin",
            "../secret.bin",
        ] {
            let bad_gltf = make_gltf(forbidden_uri, None);
            let err = ingest_gltf(&ctx, &bad_gltf).unwrap_err();
            assert_eq!(
                err.code(),
                "ERR_ASSET_INVALID_PATH",
                "malicious/malformed URI '{forbidden_uri}' must fail with ERR_ASSET_INVALID_PATH, got {err:?}"
            );
        }
    }

    #[test]
    fn multi_skin_meshes_remap_joints_to_unified_skeleton() {
        let dir = TempDir::new("multi_skin_remap");

        let build_multi_skin_glb = |bad_skin0_oob_joint: bool| -> Vec<u8> {
            let mut b = GlbBinBuilder::new();
            let id_mat = Mat4::IDENTITY.to_cols_array();
            // skins[0]: [0: root, 1: spine, 2: head]
            // skins[1]: [2: head, 1: spine, 0: root, 3: cape_tip] (reversed + extra unique joint)
            let ibm0_acc = b.push_mat4s(&[id_mat; 3]);
            let ibm1_acc = b.push_mat4s(&[id_mat; 4]);

            // Mesh 0 (bound to skins[0]) at negative X
            let pos0_acc =
                b.push_positions(&[[-1.0, 0.0, 0.0], [-0.2, 0.0, 0.0], [-0.6, 1.0, 0.0]]);
            let j0 = if bad_skin0_oob_joint {
                // Local joint 3 is out of bounds for skins[0] (len 3), even though unified skeleton has 4 joints!
                [[3_u16, 0, 0, 0]; 3]
            } else {
                [[0_u16, 1, 0, 0]; 3]
            };
            let w0 = if bad_skin0_oob_joint {
                [[1.0_f32, 0.0, 0.0, 0.0]; 3]
            } else {
                [[0.75_f32, 0.25, 0.0, 0.0]; 3]
            };
            let j0_acc = b.push_joints_u16(&j0);
            let w0_acc = b.push_vec4(&w0);
            let idx0_acc = b.push_indices_u32(&[0, 1, 2]);

            // Mesh 1 (bound to skins[1]) at positive X:
            // - Triangle A (y in [0.0, 1.0]): local [0, 3] -> unified [2 (head), 3 (cape_tip)], weights [0.6, 0.4]
            // - Triangle B (y in [1.5, 2.5]): local [2, 1] -> unified [0 (root), 1 (spine)], weights [0.8, 0.2]
            let pos1_acc = b.push_positions(&[
                [0.2, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.6, 1.0, 0.0],
                [0.2, 1.5, 0.0],
                [1.0, 1.5, 0.0],
                [0.6, 2.5, 0.0],
            ]);
            let j1_acc = b.push_joints_u16(&[
                [0, 3, 0, 0],
                [0, 3, 0, 0],
                [0, 3, 0, 0],
                [2, 1, 0, 0],
                [2, 1, 0, 0],
                [2, 1, 0, 0],
            ]);
            let w1_acc = b.push_vec4(&[
                [0.6, 0.4, 0.0, 0.0],
                [0.6, 0.4, 0.0, 0.0],
                [0.6, 0.4, 0.0, 0.0],
                [0.8, 0.2, 0.0, 0.0],
                [0.8, 0.2, 0.0, 0.0],
                [0.8, 0.2, 0.0, 0.0],
            ]);
            let idx1_acc = b.push_indices_u32(&[0, 1, 2, 3, 4, 5]);

            b.finish_glb(json!({
                "scene": 0,
                "scenes": [{ "nodes": [0, 4, 5] }],
                "nodes": [
                    { "name": "root", "children": [1] },
                    { "name": "spine", "translation": [0.0, 0.5, 0.0], "children": [2, 3] },
                    { "name": "head", "translation": [0.0, 0.5, 0.0] },
                    { "name": "cape_tip", "translation": [0.0, -0.3, -0.2] },
                    { "name": "BodyMeshNode", "mesh": 0, "skin": 0 },
                    { "name": "CapeMeshNode", "mesh": 1, "skin": 1 }
                ],
                "skins": [
                    {
                        "name": "BodySkin",
                        "skeleton": 0,
                        "joints": [0, 1, 2],
                        "inverseBindMatrices": ibm0_acc
                    },
                    {
                        "name": "CapeSkinReversed",
                        "skeleton": 0,
                        "joints": [2, 1, 0, 3],
                        "inverseBindMatrices": ibm1_acc
                    }
                ],
                "materials": [
                    { "name": "body_mat" },
                    { "name": "cape_mat" }
                ],
                "meshes": [
                    {
                        "name": "BodyMesh",
                        "primitives": [{
                            "attributes": {
                                "POSITION": pos0_acc,
                                "JOINTS_0": j0_acc,
                                "WEIGHTS_0": w0_acc
                            },
                            "indices": idx0_acc,
                            "material": 0
                        }]
                    },
                    {
                        "name": "CapeMesh",
                        "primitives": [{
                            "attributes": {
                                "POSITION": pos1_acc,
                                "JOINTS_0": j1_acc,
                                "WEIGHTS_0": w1_acc
                            },
                            "indices": idx1_acc,
                            "material": 1
                        }]
                    }
                ]
            }))
        };

        let ctx = IngestContext::new(
            dir.path(),
            "characters/multi_skin.glb",
            "b3_5566778899aabbcc",
            IngestOptions {
                fast_preview: true,
                ..IngestOptions::default()
            },
        );
        let res = ingest_gltf(&ctx, &build_multi_skin_glb(false)).unwrap();

        let skel = res.artifacts.skeleton.as_ref().unwrap();
        let joint_names: Vec<&str> = skel.joints.iter().map(|j| j.name.as_str()).collect();
        assert_eq!(
            joint_names,
            vec!["root", "spine", "head", "cape_tip"],
            "unified skeleton must preserve skins[0] order then append unique joints from skins[1..]"
        );
        assert_eq!(
            skel.joints[3].parent,
            Some(1),
            "cape_tip parent must resolve to spine (1)"
        );

        let lod0 = &res.artifacts.mesh.as_ref().unwrap().lods[0];
        let body_sub = lod0
            .submeshes
            .iter()
            .find(|s| s.material == "body_mat")
            .unwrap();
        let cape_sub = lod0
            .submeshes
            .iter()
            .find(|s| s.material == "cape_mat")
            .unwrap();

        let body_range = (body_sub.first_index as usize)
            ..((body_sub.first_index + body_sub.index_count) as usize);
        for &vi in &lod0.indices[body_range] {
            let v = &lod0.vertices[vi as usize];
            assert_eq!(v.joints, Some([0, 1, 0, 0]));
            let w = v.weights.unwrap();
            assert!((w[0] - 0.75).abs() < 1e-5);
            assert!((w[1] - 0.25).abs() < 1e-5);
        }

        let cape_range = (cape_sub.first_index as usize)
            ..((cape_sub.first_index + cape_sub.index_count) as usize);
        let mut saw_tri_a = 0_usize;
        let mut saw_tri_b = 0_usize;
        for &vi in &lod0.indices[cape_range] {
            let v = &lod0.vertices[vi as usize];
            let w = v.weights.unwrap();
            if v.pos[1] < 1.25 {
                // Triangle A: skins[1] local [0, 3] -> unified [2 (head), 3 (cape_tip)]
                assert_eq!(
                    v.joints,
                    Some([2, 3, 0, 0]),
                    "mesh 2 vertex at {:?} must remap local [0, 3] -> unified [2, 3]",
                    v.pos
                );
                assert!((w[0] - 0.6).abs() < 1e-5);
                assert!((w[1] - 0.4).abs() < 1e-5);
                saw_tri_a += 1;
            } else {
                // Triangle B: skins[1] local [2, 1] -> unified [0 (root), 1 (spine)]
                assert_eq!(
                    v.joints,
                    Some([0, 1, 0, 0]),
                    "mesh 2 vertex at {:?} must remap local [2, 1] -> unified [0, 1]",
                    v.pos
                );
                assert!((w[0] - 0.8).abs() < 1e-5);
                assert!((w[1] - 0.2).abs() < 1e-5);
                saw_tri_b += 1;
            }
        }
        assert_eq!(saw_tri_a, 3);
        assert_eq!(saw_tri_b, 3);

        // Out-of-bounds joint index for skins[0] MUST fail with ERR_ASSET_PARSE!
        let err = ingest_gltf(&ctx, &build_multi_skin_glb(true)).unwrap_err();
        assert_eq!(err.code(), "ERR_ASSET_PARSE");
    }
}
