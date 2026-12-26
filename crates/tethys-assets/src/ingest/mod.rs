//! Feature-gated (`#[cfg(feature = "ingest")]`) asset quarantine and format-specific normalization
//! contracts shared across parallel ingestion modules.

pub mod aseprite;
pub mod audio;
pub mod collider;
pub mod gltf;
pub mod mesh_opt;
pub mod sdf;
pub mod texture;

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::cooked::{
    CookedAnimSet, CookedAtlas, CookedAudio, CookedCollider, CookedFlipbook, CookedMesh,
    CookedMeshSdf, CookedSkeleton,
};
use crate::error::{AssetError, AssetResult};
use crate::manifest::{AssetManifest, CookQuality};
use crate::options::IngestOptions;

/// Supported raw source asset formats quarantined by `asset.ingest` (`RFC-005 §2`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum SourceAssetFormat {
    /// Binary or JSON glTF 2.0 3D scene/model (`.glb`, `.gltf`).
    Gltf,
    /// Aseprite multi-layer animated sprite document (`.aseprite`, `.ase`).
    Aseprite,
    /// Raw 2D image or pre-packaged KTX 2.0 container (`.png`, `.ktx2`).
    Texture,
    /// Uncompressed WAV or Vorbis OGG audio clip (`.wav`, `.ogg`).
    Audio,
}

impl SourceAssetFormat {
    /// Classifies a normalized relative asset path by its lowercase file extension.
    pub fn from_asset_path(asset_path: &str) -> AssetResult<Self> {
        let lower = asset_path.to_ascii_lowercase();
        if lower.ends_with(".glb") || lower.ends_with(".gltf") {
            Ok(Self::Gltf)
        } else if lower.ends_with(".aseprite") || lower.ends_with(".ase") {
            Ok(Self::Aseprite)
        } else if lower.ends_with(".png") || lower.ends_with(".ktx2") {
            Ok(Self::Texture)
        } else if lower.ends_with(".wav") || lower.ends_with(".ogg") {
            Ok(Self::Audio)
        } else {
            Err(AssetError::unsupported_format(
                asset_path,
                "supported 1.0 extensions: .glb, .gltf, .aseprite, .ase, .png, .ktx2, .wav, .ogg",
            ))
        }
    }
}

/// Immutable per-asset execution context passed into each format-specific ingestion module.
#[derive(Clone, Debug)]
pub struct IngestContext {
    /// Project workspace root directory (`<project_root>`).
    pub project_root: PathBuf,
    /// Canonical workspace-relative asset identifier (e.g. `"characters/knight.glb"`).
    pub asset_id: String,
    /// Full disk path to the raw source asset (`project_root.join(&asset_id)`).
    pub source_path: PathBuf,
    /// Content-addressed BLAKE3 key (`"b3_<64 hex>"`) for naming cooked artifacts and manifest.
    pub content_hash: String,
    /// Effective merged `.import.json` + call-site ingestion options.
    pub options: IngestOptions,
}

impl IngestContext {
    /// Constructs a new [`IngestContext`].
    pub fn new(
        project_root: impl Into<PathBuf>,
        asset_id: impl Into<String>,
        content_hash: impl Into<String>,
        options: IngestOptions,
    ) -> Self {
        let project_root = project_root.into();
        let asset_id = asset_id.into();
        let source_path = project_root.join(&asset_id);
        Self {
            project_root,
            asset_id,
            source_path,
            content_hash: content_hash.into(),
            options,
        }
    }

    /// Returns [`CookQuality::Preview`] when `options.fast_preview` is `true`, otherwise
    /// [`CookQuality::Final`].
    #[inline]
    pub const fn cook_quality(&self) -> CookQuality {
        if self.options.fast_preview {
            CookQuality::Preview
        } else {
            CookQuality::Final
        }
    }

    /// Formats a canonical workspace-relative `.tethys/cooked/<short_hash>/<tier>/<file_name>`
    /// path (using the 16-hex-char BLAKE3 prefix to keep manifest token budgets compact).
    pub fn cooked_relative_path(&self, file_name: &str) -> String {
        self.cooked_relative_path_for_tier(self.cook_quality(), file_name)
    }

    pub(crate) fn cooked_relative_path_for_tier(
        &self,
        tier: CookQuality,
        file_name: &str,
    ) -> String {
        let hex_part = self
            .content_hash
            .strip_prefix("b3_")
            .unwrap_or(&self.content_hash);
        let short = if hex_part.len() > 16 {
            &hex_part[..16]
        } else {
            hex_part
        };
        format!(".tethys/cooked/{short}/{}/{file_name}", tier.as_str())
    }
}

/// In-memory bundle of cooked binary artifacts produced by a format ingestion handler before
/// atomic persistence to `.tethys/cooked/`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CookedAssetArtifacts {
    /// Optional cooked 3D mesh (`*.tmesh`).
    pub mesh: Option<CookedMesh>,
    /// Optional cooked skeletal hierarchy (`*.tskel`).
    pub skeleton: Option<CookedSkeleton>,
    /// Optional cooked animation clip set (`*.tanim`).
    pub animations: Option<CookedAnimSet>,
    /// Optional cooked Rapier 3D collider (`*.tcol`).
    pub collider: Option<CookedCollider>,
    /// Optional cooked local-space 3D signed distance field (`*.tsdf`).
    pub sdf: Option<CookedMeshSdf>,
    /// Optional cooked 2D/HD-2D sprite atlas layout (`*.tatlas`).
    pub atlas: Option<CookedAtlas>,
    /// Optional cooked sprite animation flipbook (`*.tflipbook`).
    pub flipbook: Option<CookedFlipbook>,
    /// Optional standalone cooked KTX 2.0 texture container bytes (`*.ktx2`).
    pub texture_ktx2: Option<Vec<u8>>,
    /// Optional per-channel cooked KTX 2.0 atlas textures keyed by layer role
    /// (`"albedo"`, `"normal"`, `"emissive"` -> `*.ktx2` bytes).
    pub layer_textures_ktx2: BTreeMap<String, Vec<u8>>,
    /// Optional cooked 48 kHz audio artifact (`*.taudio`).
    pub audio: Option<CookedAudio>,
    /// Optional additional named binary artifacts keyed by canonical relative cooked path.
    pub extra_files: BTreeMap<String, Vec<u8>>,
}

/// Output returned by `ingest_gltf`, `ingest_aseprite`, `ingest_texture`, and `ingest_audio`.
#[derive(Clone, Debug, PartialEq)]
pub struct IngestFormatResult {
    /// Semantic JSON manifest summarizing the cooked asset (`< 250` token target).
    pub manifest: AssetManifest,
    /// Cooked binary payloads ready to be written atomically under `.tethys/cooked/`.
    pub artifacts: CookedAssetArtifacts,
    /// Workspace-relative paths of external source files read while cooking this asset (e.g.
    /// external `.bin` buffers or texture images referenced by a `.gltf` JSON document) that must
    /// be tracked for cache invalidation.
    pub dependency_paths: Vec<String>,
}
