//! Asset path normalization, symbol identifier hygiene, declarative `.import.json` sidecar
//! options, and deterministic canonical JSON serialization for cache key derivation.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use tethys_core::math::canonicalize_zero_f32;

use crate::error::{AssetError, AssetResult};

/// Version tag mixed into every composite BLAKE3 asset cache lookup key.
pub const INGEST_PIPELINE_VERSION: &str = "tethys-assets-v1";

/// Maximum UTF-8 byte length permitted for symbol/slot identifiers (bones, sockets, clips, tags,
/// and material slot names).
pub const MAX_SYMBOL_IDENTIFIER_LEN: usize = 128;

/// Maximum UTF-8 byte length permitted for normalized relative asset paths.
pub const MAX_ASSET_PATH_LEN: usize = 512;

/// Minimum strictly positive scale override permitted in [`IngestOptions`].
pub const MIN_IMPORT_SCALE_OVERRIDE: f32 = 1e-6;

/// Default maximum convex hull count for V-HACD compound decomposition (`RFC-005 §3`).
pub const DEFAULT_VHACD_MAX_HULLS: u32 = 16;

/// Maximum permitted V-HACD convex hull count.
pub const MAX_VHACD_HULLS_LIMIT: u32 = 64;

/// Normalizes and validates a workspace-relative asset path:
/// - Replaces Windows backslashes (`\`) with forward slashes (`/`).
/// - Rejects NUL or ASCII control characters (`< 0x20` or `0x7F`), colons (`:`), and empty `//`
///   segments.
/// - Rejects leading `/` or trailing `/`.
/// - Strips repeated leading `./` prefixes (`"././a/b.glb"` -> `"a/b.glb"`).
/// - Rejects empty paths, `.` segments, and `..` traversal segments.
pub fn normalize_and_validate_asset_path(raw: &str) -> AssetResult<String> {
    if raw.is_empty() {
        return Err(AssetError::invalid_path(
            raw,
            "asset path must not be empty",
        ));
    }
    if raw.len() > MAX_ASSET_PATH_LEN {
        return Err(AssetError::invalid_path(
            raw,
            format!("asset path exceeds {MAX_ASSET_PATH_LEN} bytes"),
        ));
    }
    if raw.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(AssetError::invalid_path(
            raw,
            "asset path contains forbidden NUL or ASCII control bytes",
        ));
    }
    if raw.contains(':') {
        return Err(AssetError::invalid_path(
            raw,
            "asset path must not contain ':'",
        ));
    }

    let slash_normalized = if raw.contains('\\') {
        raw.replace('\\', "/")
    } else {
        raw.to_owned()
    };

    if slash_normalized.starts_with('/') {
        return Err(AssetError::invalid_path(
            raw,
            "asset path must be relative (leading '/' is forbidden)",
        ));
    }
    if slash_normalized.ends_with('/') {
        return Err(AssetError::invalid_path(
            raw,
            "asset path must not have a trailing '/'",
        ));
    }
    if slash_normalized.contains("//") {
        return Err(AssetError::invalid_path(
            raw,
            "asset path must not contain empty '//' segments",
        ));
    }

    let mut stripped = slash_normalized.as_str();
    while let Some(rest) = stripped.strip_prefix("./") {
        stripped = rest;
    }

    if stripped.is_empty() || stripped.starts_with('/') {
        return Err(AssetError::invalid_path(
            raw,
            "asset path resolves to empty after stripping leading './'",
        ));
    }

    for segment in stripped.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(AssetError::invalid_path(
                raw,
                format!("asset path contains forbidden segment '{segment}'"),
            ));
        }
    }

    Ok(stripped.to_owned())
}

/// Validates a non-file symbol or slot identifier (e.g. glTF bone/joint, socket, animation clip,
/// material slot name, or flipbook tag).
///
/// Rules:
/// - Non-empty UTF-8 within `1..=128` bytes ([`MAX_SYMBOL_IDENTIFIER_LEN`]).
/// - Free of NUL (`\0`) and Unicode/ASCII control characters (`char::is_control`).
/// - Explicitly **allows** `:` and `|` (such as `mixamorig:RightHand` or `Armature|Idle`).
pub fn validate_symbol_identifier(raw: &str) -> AssetResult<()> {
    if raw.is_empty() {
        return Err(AssetError::invalid_identifier(
            raw,
            "symbol identifier must not be empty",
        ));
    }
    if raw.len() > MAX_SYMBOL_IDENTIFIER_LEN {
        return Err(AssetError::invalid_identifier(
            raw,
            format!(
                "symbol identifier length ({} bytes) exceeds maximum ({MAX_SYMBOL_IDENTIFIER_LEN} bytes)",
                raw.len()
            ),
        ));
    }
    if raw.bytes().any(|b| b < 0x20 || b == 0x7F) || raw.chars().any(char::is_control) {
        return Err(AssetError::invalid_identifier(
            raw,
            "symbol identifier contains forbidden NUL or control characters",
        ));
    }
    Ok(())
}

/// Declarative Rapier 3D collider generation policy (`RFC-005 §3`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColliderMode {
    /// Exact triangle mesh for static environments/architecture (preserves doorways and corridors).
    TrimeshStatic,
    /// Single convex hull for small dynamic props.
    ConvexHull,
    /// Compound V-HACD convex decomposition for concave dynamic props.
    CompoundVhacd,
    /// Automatic axis-aligned Box / Sphere / Y-Capsule fit.
    PrimitiveFit,
    /// Visual-only asset with no physics collider.
    None,
}

impl ColliderMode {
    /// Returns the canonical `snake_case` wire name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TrimeshStatic => "trimesh_static",
            Self::ConvexHull => "convex_hull",
            Self::CompoundVhacd => "compound_vhacd",
            Self::PrimitiveFit => "primitive_fit",
            Self::None => "none",
        }
    }
}

/// Texture color-space transfer curve (`RFC-005 §2`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureColorSpace {
    /// Perceptual sRGB transfer curve (albedo, emissive, UI art).
    Srgb,
    /// Linear data channels (normal, roughness, metallic, occlusion, SDF).
    Linear,
}

impl TextureColorSpace {
    /// Returns the canonical `snake_case` wire name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::Linear => "linear",
        }
    }
}

/// Default texture sampling filter mode (`RFC-005 §2`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureFilter {
    /// Trilinear / bilinear filtering with full mipmap chain.
    Linear,
    /// Crisp nearest-neighbor sampling (disables blurry mip bleeding on pixel art).
    Nearest,
}

impl TextureFilter {
    /// Returns the canonical `snake_case` wire name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Nearest => "nearest",
        }
    }
}

/// Project dimensionality profile influencing ingestion warnings (e.g. `Hd2D` normal-map checks).
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum AssetProjectProfile {
    /// Pure 2D game profile.
    #[serde(alias = "pure_2d", alias = "pure2d")]
    Pure2D,
    /// 2.5D side-scroller profile.
    #[serde(alias = "side_25d", alias = "side25d")]
    Side25D,
    /// HD-2D diorama profile (flags sprites lacking normal maps).
    #[serde(alias = "hd_2d", alias = "hd2d")]
    Hd2D,
    /// Full 3D game profile (default).
    #[default]
    #[serde(alias = "full_3d", alias = "full3d")]
    Full3D,
}

impl AssetProjectProfile {
    /// Returns the canonical PascalCase profile string matching `project.toml`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pure2D => "Pure2D",
            Self::Side25D => "Side25D",
            Self::Hd2D => "Hd2D",
            Self::Full3D => "Full3D",
        }
    }
}

/// Declarative per-asset ingestion options (also deserializable from `<asset>.import.json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IngestOptions {
    /// Optional explicit Rapier collider generation mode override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collider_mode: Option<ColliderMode>,
    /// Optional uniform metric scale multiplier applied during mesh/collider normalization (`> 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_override: Option<f32>,
    /// Optional explicit color-space override for textures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_space: Option<TextureColorSpace>,
    /// Optional explicit texture sampling filter override (`linear` vs `nearest`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<TextureFilter>,
    /// When `true`, requests fast synchronous `Preview` cooking (LOD0 + uncompressed texture)
    /// while permitting instant reuse of an already-cached `Final` artifact.
    #[serde(default)]
    pub fast_preview: bool,
    /// Optional maximum convex hull budget for `ColliderMode::CompoundVhacd` (`1..=64`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vhacd_max_hulls: Option<u32>,
    /// Target project profile (`Pure2D`, `Side25D`, `Hd2D`, `Full3D`).
    #[serde(default)]
    pub project_profile: AssetProjectProfile,
}

/// Partial sidecar representation preserving whether `project_profile` and `fast_preview` were
/// explicitly authored in `<asset>.import.json`.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawSidecarOptions {
    collider_mode: Option<ColliderMode>,
    scale_override: Option<f32>,
    color_space: Option<TextureColorSpace>,
    filter: Option<TextureFilter>,
    fast_preview: Option<bool>,
    vhacd_max_hulls: Option<u32>,
    project_profile: Option<AssetProjectProfile>,
}

impl IngestOptions {
    /// Validates numeric finiteness and domain bounds on these options.
    pub fn validate(&self) -> AssetResult<()> {
        if let Some(scale) = self.scale_override {
            if !scale.is_finite() || scale < MIN_IMPORT_SCALE_OVERRIDE {
                return Err(AssetError::invalid_scale(format!(
                    "scale_override ({scale}) must be finite and >= {MIN_IMPORT_SCALE_OVERRIDE}"
                )));
            }
        }
        if let Some(max_hulls) = self.vhacd_max_hulls {
            if max_hulls == 0 || max_hulls > MAX_VHACD_HULLS_LIMIT {
                return Err(AssetError::schema_violation(
                    "/vhacd_max_hulls",
                    format!("vhacd_max_hulls ({max_hulls}) must be in 1..={MAX_VHACD_HULLS_LIMIT}"),
                ));
            }
        }
        Ok(())
    }

    /// Parses `<asset>.import.json` JSON text (validating against Draft 2020-12 import options
    /// rules) and merges it with `self` (explicit call-site `Some(_)` overrides sidecar defaults;
    /// explicit sidecar values take effect whenever call-site fields are unset).
    pub fn merge_sidecar_json(&self, sidecar_json: &str) -> AssetResult<Self> {
        let raw_val: Value = serde_json::from_str(sidecar_json)
            .map_err(|err| AssetError::parse("import.json", err.to_string()))?;
        crate::schema::validate_import_options_json(&raw_val)?;
        let sidecar: RawSidecarOptions = serde_json::from_value(raw_val)
            .map_err(|err| AssetError::parse("import.json", err.to_string()))?;

        let merged = Self {
            collider_mode: self.collider_mode.or(sidecar.collider_mode),
            scale_override: self
                .scale_override
                .or(sidecar.scale_override)
                .map(canonicalize_zero_f32),
            color_space: self.color_space.or(sidecar.color_space),
            filter: self.filter.or(sidecar.filter),
            fast_preview: self.fast_preview || sidecar.fast_preview.unwrap_or(false),
            vhacd_max_hulls: self.vhacd_max_hulls.or(sidecar.vhacd_max_hulls),
            project_profile: match sidecar.project_profile {
                Some(sidecar_profile) if self.project_profile == AssetProjectProfile::default() => {
                    sidecar_profile
                }
                _ => self.project_profile,
            },
        };
        merged.validate()?;
        Ok(merged)
    }

    /// Loads `<source_file>.import.json` if present on disk and merges it with `self`.
    pub fn resolve_with_sidecar_on_disk(&self, source_file: &Path) -> AssetResult<Self> {
        let sidecar_path = sidecar_import_path(source_file);
        match std::fs::symlink_metadata(&sidecar_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(AssetError::invalid_path(
                        sidecar_path.display().to_string(),
                        "symlink .import.json sidecar is forbidden",
                    ));
                }
                let text = std::fs::read_to_string(&sidecar_path)
                    .map_err(|err| AssetError::io(sidecar_path.display().to_string(), err))?;
                self.merge_sidecar_json(&text)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let mut clean = self.clone();
                if let Some(s) = &mut clean.scale_override {
                    *s = canonicalize_zero_f32(*s);
                }
                clean.validate()?;
                Ok(clean)
            }
            Err(err) => Err(AssetError::io(sidecar_path.display().to_string(), err)),
        }
    }

    /// Serializes all content-affecting semantic options into deterministic, sorted-key compact
    /// JSON (`-0.0 -> +0.0`, finite floats enforced).
    ///
    /// Excludes the tier-selection flag `fast_preview` so `CookQuality::Preview` and
    /// `CookQuality::Final` share the same composite cache key while storing distinct tier records
    /// (allowing `fast_preview: true` to reuse an already-cooked `Final` artifact, while
    /// `require_final: true` never accepts a `Preview` record).
    pub fn canonical_options_json(&self) -> AssetResult<String> {
        self.validate()?;

        // Insert keys in strict UTF-8 lexicographic order.
        let mut map = Map::with_capacity(6);
        map.insert(
            "collider_mode".to_owned(),
            match self.collider_mode {
                Some(m) => Value::String(m.as_str().to_owned()),
                None => Value::Null,
            },
        );
        map.insert(
            "color_space".to_owned(),
            match self.color_space {
                Some(cs) => Value::String(cs.as_str().to_owned()),
                None => Value::Null,
            },
        );
        map.insert(
            "filter".to_owned(),
            match self.filter {
                Some(f) => Value::String(f.as_str().to_owned()),
                None => Value::Null,
            },
        );
        map.insert(
            "project_profile".to_owned(),
            Value::String(self.project_profile.as_str().to_owned()),
        );
        map.insert(
            "scale_override".to_owned(),
            match self.scale_override {
                Some(s) => {
                    let clean = canonicalize_zero_f32(s);
                    let formatted =
                        serde_json::to_string(&clean).expect("validated finite f32 serializes");
                    let num: Number = serde_json::from_str(&formatted)
                        .expect("serialized finite f32 parses as Number");
                    Value::Number(num)
                }
                None => Value::Null,
            },
        );
        map.insert(
            "vhacd_max_hulls".to_owned(),
            match self.vhacd_max_hulls {
                Some(h) => Value::Number(Number::from(h)),
                None => Value::Null,
            },
        );

        serde_json::to_string(&Value::Object(map))
            .map_err(|err| AssetError::parse("canonical_options_json", err.to_string()))
    }
}

/// Computes the `<asset>.import.json` sidecar filesystem path for `source_file`
/// (e.g. `/proj/characters/knight.glb` -> `/proj/characters/knight.glb.import.json`).
pub fn sidecar_import_path(source_file: &Path) -> std::path::PathBuf {
    let mut os = source_file.as_os_str().to_os_string();
    os.push(".import.json");
    std::path::PathBuf::from(os)
}
