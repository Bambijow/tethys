//! Compact (`< 250` token target) semantic `AssetManifest` model (`RFC-005 §5`) and zero-dependency
//! conservative BPE token estimator.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use tethys_core::math::canonicalize_zero_f32;

use crate::cooked::AudioEncoding;
use crate::error::{AssetError, AssetResult};
use crate::options::{
    ColliderMode, TextureColorSpace, TextureFilter, normalize_and_validate_asset_path,
    validate_symbol_identifier,
};

/// Target maximum BPE token budget for typical serialized `*.manifest.json` files (`RFC-005 §5`).
pub const MANIFEST_TARGET_MAX_TOKENS: usize = 250;

/// High-level semantic asset classification (`RFC-005 §5`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetKind {
    /// Non-skeletal 3D mesh (`.glb` / `.gltf`).
    MeshStatic,
    /// Skeletal rigged 3D mesh with joints and optional animation clips (`.glb` / `.gltf`).
    MeshRigged,
    /// Packed 2D / HD-2D sprite atlas and flipbook (`.aseprite`).
    SpriteAtlas,
    /// Standalone 2D texture (`.png` / `.ktx2`).
    Texture,
    /// Normalized 48 kHz audio clip or stream (`.wav` / `.ogg`).
    Audio,
}

impl AssetKind {
    /// Returns the canonical `snake_case` wire string.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MeshStatic => "mesh_static",
            Self::MeshRigged => "mesh_rigged",
            Self::SpriteAtlas => "sprite_atlas",
            Self::Texture => "texture",
            Self::Audio => "audio",
        }
    }
}

/// Two-tier cook fidelity classification (`fast_preview` vs final release cook).
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CookQuality {
    /// Synchronous fast-preview cook (LOD0, uncompressed KTX2 preview, deferred SDF).
    Preview,
    /// Full production cook (LOD0..LOD3, Zstd/compressed KTX2, full validation).
    #[default]
    Final,
}

impl CookQuality {
    /// Returns the canonical `snake_case` wire string.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preview => "preview",
            Self::Final => "final",
        }
    }
}

/// Axis-aligned 3D metric bounding box (`RFC-005 §5`, 1 unit = 1 meter).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bounds3M {
    /// Minimum corner `[x, y, z]` in meters.
    pub min: [f32; 3],
    /// Maximum corner `[x, y, z]` in meters.
    pub max: [f32; 3],
    /// Extents `[max.x - min.x, max.y - min.y, max.z - min.z]` in meters.
    pub size: [f32; 3],
}

impl Bounds3M {
    /// Constructs a [`Bounds3M`] from `min` and `max`, computing `size = max - min` and
    /// canonicalizing `-0.0 -> +0.0`.
    pub fn from_min_max(min: [f32; 3], max: [f32; 3]) -> Self {
        Self {
            min: [
                canonicalize_zero_f32(min[0]),
                canonicalize_zero_f32(min[1]),
                canonicalize_zero_f32(min[2]),
            ],
            max: [
                canonicalize_zero_f32(max[0]),
                canonicalize_zero_f32(max[1]),
                canonicalize_zero_f32(max[2]),
            ],
            size: [
                canonicalize_zero_f32(max[0] - min[0]),
                canonicalize_zero_f32(max[1] - min[1]),
                canonicalize_zero_f32(max[2] - min[2]),
            ],
        }
    }
}

/// Per-LOD triangle count summary in [`AssetManifest`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LodSummary {
    /// LOD index (`0..=3`, where `0` is highest detail).
    pub level: u8,
    /// Number of triangles in this LOD.
    pub triangles: u32,
}

/// Compact Rapier collider summary in [`AssetManifest`] (`RFC-005 §3 & §5`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColliderManifest {
    /// Applied collider generation policy.
    pub mode: ColliderMode,
    /// Semantic shape descriptor (`"trimesh"`, `"convex_hull"`, `"compound_vhacd"`, `"box"`,
    /// `"sphere"`, `"capsule"`, `"none"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<String>,
    /// Triangle count (for `trimesh_static`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triangles: Option<u32>,
    /// Vertex/point count (for `trimesh_static` or `convex_hull`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vertices: Option<u32>,
    /// Convex hull count (for `compound_vhacd`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hull_count: Option<u32>,
    /// Volumetric approximation error ratio `[0.0, 1.0]` (for `compound_vhacd`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volumetric_error_ratio: Option<f32>,
    /// Fitted cuboid half-extents `[hx, hy, hz]` in meters (for `primitive_fit` box).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_extents_m: Option<[f32; 3]>,
    /// Fitted radius in meters (for `primitive_fit` sphere or capsule).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_m: Option<f32>,
    /// Fitted cylinder half-height in meters (for `primitive_fit` Y-capsule).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_height_m: Option<f32>,
    /// Optional local center offset `[cx, cy, cz]` in meters when non-zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center_m: Option<[f32; 3]>,
}

/// Compact skeletal hierarchy summary in [`AssetManifest`] (`RFC-005 §5`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkeletonManifest {
    /// Total number of joints in the cooked skeleton.
    pub bone_count: u32,
    /// Optional explicit list of bone names (omitted when `hierarchy_compact` already encodes all
    /// bone identifiers without special punctuation).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bones: Vec<String>,
    /// Named attachment sockets (e.g. `["hand_r", "hand_l", "head", "root"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sockets: Vec<String>,
    /// Token-compact parent-child tree representation (e.g. `"root>hips>(spine>head,leg_l)"`).
    pub hierarchy_compact: String,
}

impl SkeletonManifest {
    /// Extracts the deterministic set of all bone and socket identifiers referenced by this
    /// skeleton manifest (`bones`, `sockets`, and nodes parsed from `hierarchy_compact`).
    pub fn all_bones_and_sockets(&self) -> BTreeSet<String> {
        let mut set = BTreeSet::new();
        for b in &self.bones {
            if !b.is_empty() {
                set.insert(b.clone());
            }
        }
        for s in &self.sockets {
            if !s.is_empty() {
                set.insert(s.clone());
            }
        }
        for token in self
            .hierarchy_compact
            .split(['>', '(', ')', ','])
            .map(str::trim)
        {
            if !token.is_empty() {
                set.insert(token.to_owned());
            }
        }
        set
    }
}

/// Frame-accurate animation event marker at 60 Hz simulation ticks (`RFC-005 §5`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimMarkerManifest {
    /// Semantic marker name (e.g. `"hitbox_open"`).
    pub name: String,
    /// 0-based 60 Hz clip tick at which the marker fires.
    pub tick: u32,
}

/// Compact animation clip summary in [`AssetManifest`] (`RFC-005 §5`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnimationManifest {
    /// Clip identifier (e.g. `"idle"`, `"slash_01"`, `"Armature|Run"`).
    pub name: String,
    /// Clip duration in seconds.
    pub duration_s: f32,
    /// Exact clip duration rounded to 60 Hz fixed simulation ticks.
    pub ticks_60hz: u32,
    /// Whether the clip loops seamlessly (`"loop"` in canonical JSON).
    #[serde(rename = "loop")]
    pub looping: bool,
    /// Optional frame markers authored on the clip.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub markers: Vec<AnimMarkerManifest>,
}

/// Per-tag flipbook summary inside [`SpriteManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpriteTagManifest {
    /// Animation tag name from Aseprite.
    pub name: String,
    /// Number of frames in this tag.
    pub frames: u32,
    /// Total playback duration of this tag in milliseconds.
    pub duration_ms: u32,
    /// Whether this flipbook tag loops (`"loop"` in canonical JSON).
    #[serde(rename = "loop")]
    pub looping: bool,
}

/// Compact Aseprite sprite atlas and flipbook summary in [`AssetManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpriteManifest {
    /// Packed atlas texture width in pixels.
    pub atlas_width: u32,
    /// Packed atlas texture height in pixels.
    pub atlas_height: u32,
    /// Total number of packed sprite frames.
    pub frames: u32,
    /// Extracted channel layers (e.g. `["albedo", "normal", "emissive"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<String>,
    /// Extracted animation tags.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<SpriteTagManifest>,
}

/// Compact texture metadata summary in [`AssetManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextureManifest {
    /// Base mip level width in pixels.
    pub width: u32,
    /// Base mip level height in pixels.
    pub height: u32,
    /// Transfer curve (`srgb` vs `linear`).
    pub color_space: TextureColorSpace,
    /// Recommended sampler filter (`linear` vs `nearest`).
    pub filter: TextureFilter,
    /// Number of mipmap levels stored in the cooked KTX2 container.
    pub mip_levels: u32,
    /// KTX2 supercompression scheme (`"none"`, `"zstd"`, `"basis_lz"`).
    pub supercompression: String,
}

/// Compact audio metadata summary in [`AssetManifest`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioManifest {
    /// Normalized output sample rate in Hz (`48000`).
    pub sample_rate: u32,
    /// Channel count (`1` mono or `2` stereo).
    pub channels: u16,
    /// Clip duration in seconds.
    pub duration_s: f32,
    /// Cooked binary audio payload encoding (`pcm16` vs `qoa`).
    pub encoding: AudioEncoding,
    /// Optional `[loop_start_frame, loop_end_frame]` sample-accurate loop region.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_points: Option<[u64; 2]>,
}

/// Machine-readable automatic ingestion warning codes (`RFC-005 §5`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AssetWarningCode {
    /// Entity extent `> 100 m` or `< 0.01 m` (common Blender cm-vs-m export mismatch).
    ExtremeScale,
    /// Open or single-sided wall geometry risking Zero-Bake GI light leaks.
    OpenNonManifoldWall,
    /// Sprite ingested under `Hd2D` profile without a `normal` layer.
    MissingNormalMapOnHd2dSprite,
    /// Excessive triangle density relative to metric bounding volume.
    HighTriangleDensity,
}

impl AssetWarningCode {
    /// Returns the canonical `SCREAMING_SNAKE_CASE` warning code string.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExtremeScale => "EXTREME_SCALE",
            Self::OpenNonManifoldWall => "OPEN_NON_MANIFOLD_WALL",
            Self::MissingNormalMapOnHd2dSprite => "MISSING_NORMAL_MAP_ON_HD2D_SPRITE",
            Self::HighTriangleDensity => "HIGH_TRIANGLE_DENSITY",
        }
    }
}

/// Actionable warning surfaced to AI agents in [`AssetManifest::warnings`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssetWarning {
    /// Stable warning code.
    pub code: AssetWarningCode,
    /// Concise human/LLM-readable diagnostic message.
    pub message: String,
}

/// Semantic JSON manifest (`*.manifest.json`) emitted by `asset.ingest` (`RFC-005 §5`).
///
/// Omits empty optional fields so typical manifests stay well under [`MANIFEST_TARGET_MAX_TOKENS`]
/// (`250` tokens).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssetManifest {
    /// Canonical workspace-relative source asset path (e.g. `"characters/knight.glb"`).
    pub asset_id: String,
    /// Content-addressed BLAKE3 digest (`"b3_<lowercase_hex>"`).
    pub content_hash: String,
    /// Semantic asset kind.
    pub kind: AssetKind,
    /// Cook fidelity tier (`"preview"` or `"final"`).
    pub cook_quality: CookQuality,
    /// Metric 3D bounding box for 3D meshes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds_m: Option<Bounds3M>,
    /// Semantic pivot classification (e.g. `"bottom_center"`, `"center"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pivot: Option<String>,
    /// Per-LOD triangle summaries (`0..=3`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lods: Vec<LodSummary>,
    /// Cooked physics collider summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collider: Option<ColliderManifest>,
    /// Named material slots exposed by the mesh.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub materials: Vec<String>,
    /// Skeletal rig summary for `MeshRigged` assets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skeleton: Option<SkeletonManifest>,
    /// Animation clip summaries for rigged meshes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub animations: Vec<AnimationManifest>,
    /// Sprite atlas and flipbook summary for `.aseprite` assets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sprite: Option<SpriteManifest>,
    /// Texture metadata summary for `.png` / `.ktx2` assets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture: Option<TextureManifest>,
    /// Audio metadata summary for `.wav` / `.ogg` assets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioManifest>,
    /// Map of artifact role (`"mesh"`, `"collider"`, `"skeleton"`, `"animations"`, `"atlas"`,
    /// `"flipbook"`, `"texture"`, `"audio"`, etc.) to relative `.tethys/cooked/...` file path.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cooked_artifacts: BTreeMap<String, String>,
    /// Automatic quality/scale/topology warnings surfaced to agents.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<AssetWarning>,
}

impl AssetManifest {
    /// Validates all structural, identifier, path, and Draft 2020-12 schema invariants on `self`.
    pub fn validate(&self) -> AssetResult<()> {
        let normalized_id = normalize_and_validate_asset_path(&self.asset_id)?;
        if normalized_id != self.asset_id {
            return Err(AssetError::schema_violation(
                "/asset_id",
                format!(
                    "asset_id '{}' must be canonicalized as '{normalized_id}'",
                    self.asset_id
                ),
            ));
        }

        for mat in &self.materials {
            validate_symbol_identifier(mat)?;
        }
        if let Some(skel) = &self.skeleton {
            for bone in &skel.bones {
                validate_symbol_identifier(bone)?;
            }
            for sock in &skel.sockets {
                validate_symbol_identifier(sock)?;
            }
        }
        for anim in &self.animations {
            validate_symbol_identifier(&anim.name)?;
            for marker in &anim.markers {
                validate_symbol_identifier(&marker.name)?;
            }
        }
        if let Some(sprite) = &self.sprite {
            for layer in &sprite.layers {
                validate_symbol_identifier(layer)?;
            }
            for tag in &sprite.tags {
                validate_symbol_identifier(&tag.name)?;
            }
        }
        for (role, rel_path) in &self.cooked_artifacts {
            validate_symbol_identifier(role)?;
            let norm = normalize_and_validate_asset_path(rel_path)?;
            if norm != *rel_path {
                return Err(AssetError::schema_violation(
                    format!("/cooked_artifacts/{role}"),
                    format!("cooked artifact path '{rel_path}' must be canonicalized as '{norm}'"),
                ));
            }
        }

        let val = self.to_canonical_json_value()?;
        crate::schema::validate_manifest_json(&val)
    }

    /// Converts `self` into a canonical [`serde_json::Value`] with lexicographically sorted keys,
    /// `1e-3` float quantization (`-0.0 -> +0.0`), and finite number validation.
    pub fn to_canonical_json_value(&self) -> AssetResult<Value> {
        let raw = serde_json::to_value(self)
            .map_err(|err| AssetError::schema_violation("", err.to_string()))?;
        canonicalize_manifest_value(&raw, "")
    }

    /// Serializes `self` into compact, sorted-key canonical JSON text.
    pub fn to_compact_canonical_json(&self) -> AssetResult<String> {
        let val = self.to_canonical_json_value()?;
        serde_json::to_string(&val).map_err(|err| AssetError::schema_violation("", err.to_string()))
    }

    /// Serializes `self` into pretty-printed, sorted-key canonical JSON text ending with `'\n'`.
    pub fn to_pretty_canonical_json(&self) -> AssetResult<String> {
        let val = self.to_canonical_json_value()?;
        let mut s = serde_json::to_string_pretty(&val)
            .map_err(|err| AssetError::schema_violation("", err.to_string()))?;
        s.push('\n');
        Ok(s)
    }

    /// Returns an LLM-facing projection of `self` deterministically pruned to fit within
    /// `max_tokens` under [`estimate_manifest_tokens`] while remaining valid against
    /// [`crate::schema::MANIFEST_JSON_SCHEMA`].
    ///
    /// Retention priority (lowest dropped first):
    /// 1. Internal `cooked_artifacts` paths (agents bind by `asset_id`, never `.tethys/cooked/`).
    /// 2. Secondary LOD levels (`level > 0`).
    /// 3. Optional `pivot` label and animation frame `markers`.
    /// 4. Trailing `animations` / `materials` / `warnings` entries if an asset has dozens of clips.
    pub fn pruned_for_token_budget(&self, max_tokens: usize) -> Self {
        let mut candidate = self.clone();
        if estimate_manifest_tokens(&candidate) <= max_tokens {
            return candidate;
        }
        candidate.cooked_artifacts.clear();
        if estimate_manifest_tokens(&candidate) <= max_tokens {
            return candidate;
        }
        candidate.lods.retain(|l| l.level == 0);
        if estimate_manifest_tokens(&candidate) <= max_tokens {
            return candidate;
        }
        candidate.pivot = None;
        for anim in &mut candidate.animations {
            anim.markers.clear();
        }
        if estimate_manifest_tokens(&candidate) <= max_tokens {
            return candidate;
        }
        while candidate.animations.len() > 1 && estimate_manifest_tokens(&candidate) > max_tokens {
            candidate.animations.pop();
        }
        while candidate.materials.len() > 1 && estimate_manifest_tokens(&candidate) > max_tokens {
            candidate.materials.pop();
        }
        if estimate_manifest_tokens(&candidate) > max_tokens {
            candidate.bounds_m = None;
        }
        if estimate_manifest_tokens(&candidate) > max_tokens
            && let Some(ref mut col) = candidate.collider
        {
            col.radius_m = None;
            col.half_height_m = None;
            col.half_extents_m = None;
            col.center_m = None;
            col.triangles = None;
            col.vertices = None;
            col.hull_count = None;
            col.volumetric_error_ratio = None;
        }
        if estimate_manifest_tokens(&candidate) > max_tokens {
            candidate.lods.clear();
        }
        if estimate_manifest_tokens(&candidate) > max_tokens
            && let Some(ref mut skel) = candidate.skeleton
        {
            skel.sockets.clear();
            skel.bones.clear();
        }
        if estimate_manifest_tokens(&candidate) > max_tokens {
            candidate.animations.clear();
        }
        if estimate_manifest_tokens(&candidate) > max_tokens {
            candidate.materials.clear();
        }
        if estimate_manifest_tokens(&candidate) > max_tokens {
            candidate.collider = None;
            candidate.skeleton = None;
        }
        candidate
    }
}

fn quantize_1e3(raw: f64) -> f64 {
    let rounded = (raw * 1_000.0).round() / 1_000.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

fn canonicalize_manifest_value(val: &Value, json_path: &str) -> AssetResult<Value> {
    match val {
        Value::Null => Ok(Value::Null),
        Value::Bool(b) => Ok(Value::Bool(*b)),
        Value::String(s) => Ok(Value::String(s.clone())),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                Ok(Value::Number(n.clone()))
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(AssetError::schema_violation(
                        json_path,
                        "non-finite floating-point value in AssetManifest",
                    ));
                }
                let q = quantize_1e3(f);
                if q.fract() == 0.0 && q >= (i64::MIN as f64) && q <= (i64::MAX as f64) {
                    Ok(Value::Number(Number::from(q as i64)))
                } else {
                    let num = Number::from_f64(q).ok_or_else(|| {
                        AssetError::schema_violation(
                            json_path,
                            "non-finite quantized floating-point value in AssetManifest",
                        )
                    })?;
                    Ok(Value::Number(num))
                }
            } else {
                Err(AssetError::schema_violation(
                    json_path,
                    "non-finite number in AssetManifest",
                ))
            }
        }
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                let child_path = format!("{json_path}/{i}");
                out.push(canonicalize_manifest_value(item, &child_path)?);
            }
            Ok(Value::Array(out))
        }
        Value::Object(obj) => {
            let sorted: BTreeMap<&str, &Value> = obj.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                let child_path = format!("{json_path}/{k}");
                out.insert(k.to_owned(), canonicalize_manifest_value(v, &child_path)?);
            }
            Ok(Value::Object(out))
        }
    }
}

/// Conservatively estimates the LLM BPE token count of a UTF-8 JSON string without external
/// tokenizer dependencies (matching Open-Argus `estimate_json_tokens` accounting).
///
/// - Structural punctuation (`{`, `}`, `[`, `]`, `:`, `,`) counts as `1` token each.
/// - Strings count as `1` framing token plus `ceil(inner_utf8_bytes / 2.5)`.
/// - Numbers count as `max(1, ceil(num_bytes / 2.5))` plus `1` extra token when `.` or `e`/`E`
///   is present.
/// - `true`, `false`, and `null` count as `1` token each.
pub fn estimate_json_tokens(json: &str) -> usize {
    let bytes = json.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = 0usize;

    while i < len {
        match bytes[i] {
            b' ' | b'\t' | b'\n' | b'\r' => {
                i += 1;
            }
            b'{' | b'}' | b'[' | b']' | b':' | b',' => {
                tokens += 1;
                i += 1;
            }
            b'"' => {
                let content_start = i + 1;
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(len);
                    } else if bytes[i] == b'"' {
                        break;
                    } else {
                        i += 1;
                    }
                }
                let inner_bytes = i.saturating_sub(content_start);
                tokens += 1 + (inner_bytes * 2).div_ceil(5);
                if i < len && bytes[i] == b'"' {
                    i += 1;
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                let mut has_dot_or_exp = false;
                i += 1;
                while i < len {
                    match bytes[i] {
                        b'0'..=b'9' | b'+' | b'-' => i += 1,
                        b'.' | b'e' | b'E' => {
                            has_dot_or_exp = true;
                            i += 1;
                        }
                        _ => break,
                    }
                }
                let num_bytes = i - start;
                let base = (num_bytes * 2).div_ceil(5).max(1);
                tokens += base + usize::from(has_dot_or_exp);
            }
            b't' if bytes[i..].starts_with(b"true") => {
                tokens += 1;
                i += 4;
            }
            b'f' if bytes[i..].starts_with(b"false") => {
                tokens += 1;
                i += 5;
            }
            b'n' if bytes[i..].starts_with(b"null") => {
                tokens += 1;
                i += 4;
            }
            _ => {
                tokens += 1;
                i += 1;
            }
        }
    }

    tokens
}

/// Conservatively estimates the LLM BPE token count of `manifest` in compact canonical JSON form.
pub fn estimate_manifest_tokens(manifest: &AssetManifest) -> usize {
    match manifest.to_compact_canonical_json() {
        Ok(json) => estimate_json_tokens(&json),
        Err(_) => {
            let fallback = serde_json::to_string(manifest).unwrap_or_default();
            estimate_json_tokens(&fallback)
        }
    }
}
