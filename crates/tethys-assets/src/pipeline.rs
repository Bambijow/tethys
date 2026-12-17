//! Parallel `rayon`-backed `asset.ingest` pipeline stub (full implementation owned by T3).

use std::path::{Path, PathBuf};

use rayon as _;

use crate::cache::AssetCache;
use crate::error::{AssetError, AssetResult};
use crate::manifest::AssetManifest;
use crate::options::IngestOptions;

/// High-level asset ingestion coordinator backed by [`AssetCache`] and `rayon` batch execution.
#[derive(Debug)]
pub struct AssetPipeline {
    project_root: PathBuf,
    cache: AssetCache,
}

impl AssetPipeline {
    /// Opens an [`AssetPipeline`] rooted at `project_root`.
    pub fn open(project_root: impl Into<PathBuf>) -> AssetResult<Self> {
        let project_root = project_root.into();
        let cache = AssetCache::open(project_root.clone())?;
        Ok(Self {
            project_root,
            cache,
        })
    }

    /// Returns the workspace root directory.
    #[inline]
    pub fn project_root(&self) -> &Path {
        &self.project_root
    }

    /// Returns a reference to the backing [`AssetCache`].
    #[inline]
    pub fn cache(&self) -> &AssetCache {
        &self.cache
    }

    /// Ingests a single relative asset path (minimal T1 stub; full orchestration owned by T3).
    pub fn ingest_asset(
        &self,
        rel_asset_path: &str,
        _options: &IngestOptions,
    ) -> AssetResult<AssetManifest> {
        Err(AssetError::unsupported(format!(
            "AssetPipeline::ingest_asset stub not yet implemented for '{rel_asset_path}'"
        )))
    }

    /// Ingests a batch of relative asset paths in parallel (minimal T1 stub; full orchestration
    /// owned by T3).
    pub fn ingest_batch(
        &self,
        rel_asset_paths: &[String],
        _options: &IngestOptions,
    ) -> AssetResult<Vec<AssetManifest>> {
        Err(AssetError::unsupported(format!(
            "AssetPipeline::ingest_batch stub not yet implemented ({} asset(s))",
            rel_asset_paths.len()
        )))
    }
}
