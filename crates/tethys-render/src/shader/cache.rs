//! Hermetic composite BLAKE3 shader compilation cache (`SlangShaderCache`).
//!
//! Caches both `Ok(CompiledShaderArtifact)` and `Err(Vec<ShaderDiagnostic>)` in deterministic
//! `BTreeMap` RAM storage plus optional atomic temp-file + rename disk persistence on native
//! targets.

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::shader::model::{CompiledShaderArtifact, ShaderDiagnostic, ShaderPipelineProfile};

/// Schema version mixed into every [`compute_slang_cache_key`] digest.
///
/// Bump this constant whenever cache serialization, reflection layout, or validation rules change.
pub const SLANG_CACHE_SCHEMA_VERSION: &str = "tethys.slang_core_cache.v3";

/// Cached compilation result stored for both successful and failed `Slang-Core` compilations.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CachedCompileOutcome {
    /// Successful precompiled artifact (`wgsl`, passive `spirv`, and `reflection`).
    Ok {
        /// Precompiled shader artifact.
        artifact: CompiledShaderArtifact,
    },
    /// Cached structured compiler/portability/reflection error diagnostics.
    Err {
        /// Ordered list of failure diagnostics.
        diagnostics: Vec<ShaderDiagnostic>,
    },
}

impl From<Result<CompiledShaderArtifact, Vec<ShaderDiagnostic>>> for CachedCompileOutcome {
    fn from(res: Result<CompiledShaderArtifact, Vec<ShaderDiagnostic>>) -> Self {
        match res {
            Ok(artifact) => Self::Ok { artifact },
            Err(diagnostics) => Self::Err { diagnostics },
        }
    }
}

impl CachedCompileOutcome {
    /// Converts this cached entry back into `Result<CompiledShaderArtifact, Vec<ShaderDiagnostic>>`.
    pub fn to_result(&self) -> Result<CompiledShaderArtifact, Vec<ShaderDiagnostic>> {
        match self {
            Self::Ok { artifact } => Ok(artifact.clone()),
            Self::Err { diagnostics } => Err(diagnostics.clone()),
        }
    }

    /// Converts this cached entry back into `Result<CompiledShaderArtifact, Vec<ShaderDiagnostic>>`,
    /// stamping `canonical_path` onto `artifact.path` or every diagnostic's `file` field.
    pub fn to_result_for_path(
        &self,
        canonical_path: &str,
    ) -> Result<CompiledShaderArtifact, Vec<ShaderDiagnostic>> {
        match self {
            Self::Ok { artifact } => {
                let mut stamped = artifact.clone();
                stamped.path = canonical_path.to_owned();
                Ok(stamped)
            }
            Self::Err { diagnostics } => {
                let mut stamped = diagnostics.clone();
                for diag in &mut stamped {
                    diag.file = canonical_path.to_owned();
                }
                Err(stamped)
            }
        }
    }
}

/// Computes the hermetic composite BLAKE3 cache key:
/// `BLAKE3(schema_version || "\0" || slangc_version_fingerprint || "\0" || BLAKE3(prelude_source) || "\0" || profile || "\0" || BLAKE3(user_source))`.
pub fn compute_slang_cache_key(
    schema_version: &str,
    slangc_version_fingerprint: &str,
    prelude_source: &str,
    profile: ShaderPipelineProfile,
    user_source: &str,
) -> String {
    let prelude_digest = blake3::hash(prelude_source.as_bytes()).to_hex();
    let user_digest = blake3::hash(user_source.as_bytes()).to_hex();

    let mut hasher = blake3::Hasher::new();
    hasher.update(schema_version.as_bytes());
    hasher.update(&[0]);
    hasher.update(slangc_version_fingerprint.as_bytes());
    hasher.update(&[0]);
    hasher.update(prelude_digest.as_bytes());
    hasher.update(&[0]);
    hasher.update(profile.as_str().as_bytes());
    hasher.update(&[0]);
    hasher.update(user_digest.as_bytes());
    hasher.finalize().to_hex().to_string()
}

/// Deterministic in-memory + optional atomic-disk `Slang-Core` compilation cache.
#[derive(Clone, Debug, Default)]
pub struct SlangShaderCache {
    entries: BTreeMap<String, CachedCompileOutcome>,
    #[cfg(not(target_arch = "wasm32"))]
    cache_dir: Option<PathBuf>,
}

impl SlangShaderCache {
    /// Creates an in-memory-only [`SlangShaderCache`].
    #[must_use]
    pub const fn new_in_memory() -> Self {
        Self {
            entries: BTreeMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            cache_dir: None,
        }
    }

    /// Creates a [`SlangShaderCache`] backed by atomic JSON persistence under `cache_dir`.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_disk_dir(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            entries: BTreeMap::new(),
            cache_dir: Some(cache_dir.into()),
        }
    }

    /// Returns the number of entries currently resident in the in-memory `BTreeMap` cache.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero entries are resident in RAM.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all in-memory cache entries (does not delete disk files).
    pub fn clear_memory(&mut self) {
        self.entries.clear();
    }

    /// Looks up `cache_key` in RAM first, then (on native targets with `cache_dir` configured)
    /// attempts to hydrate from `<cache_dir>/<cache_key>.json`.
    pub fn get(&mut self, cache_key: &str) -> Option<CachedCompileOutcome> {
        if let Some(hit) = self.entries.get(cache_key) {
            return Some(hit.clone());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref dir) = self.cache_dir
            && let Some(loaded) = load_disk_entry(dir, cache_key)
        {
            self.entries.insert(cache_key.to_owned(), loaded.clone());
            return Some(loaded);
        }
        None
    }

    /// Stores `outcome` under `cache_key` in RAM and (when `cache_dir` is configured on native)
    /// atomically persists `<cache_dir>/<cache_key>.json` via temp-file + rename.
    pub fn insert(&mut self, cache_key: String, outcome: CachedCompileOutcome) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref dir) = self.cache_dir {
            let _ = persist_disk_entry(dir, &cache_key, &outcome);
        }
        self.entries.insert(cache_key, outcome);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn is_safe_cache_key(key: &str) -> bool {
    !key.is_empty() && key.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(not(target_arch = "wasm32"))]
fn load_disk_entry(dir: &Path, cache_key: &str) -> Option<CachedCompileOutcome> {
    if !is_safe_cache_key(cache_key) {
        return None;
    }
    let path = dir.join(format!("{cache_key}.json"));
    let bytes = std::fs::read(&path).ok()?;
    serde_json::from_slice::<CachedCompileOutcome>(&bytes).ok()
}

#[cfg(not(target_arch = "wasm32"))]
fn persist_disk_entry(
    dir: &Path,
    cache_key: &str,
    outcome: &CachedCompileOutcome,
) -> std::io::Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if !is_safe_cache_key(cache_key) {
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    let bytes = serde_json::to_vec(outcome)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(
        ".tmp.{cache_key}.{}.{seq}.json",
        std::process::id()
    ));
    let final_path = dir.join(format!("{cache_key}.json"));
    std::fs::write(&tmp_path, bytes)?;
    if let Err(err) = std::fs::rename(&tmp_path, &final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}
