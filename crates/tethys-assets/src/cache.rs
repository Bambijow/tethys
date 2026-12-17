//! Two-tier (`Preview` vs `Final`) content-addressed BLAKE3 asset cache with a Git-style
//! racy-clean `stat-index.json` source-byte memoizer and concurrent-safe `temp -> rename` writer.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{AssetError, AssetResult};
use crate::manifest::{AssetManifest, CookQuality};
use crate::options::{INGEST_PIPELINE_VERSION, IngestOptions, normalize_and_validate_asset_path};
use crate::schema::is_valid_blake3_hash_tag;

/// Process-local monotonic counter guaranteeing unique sibling temp filenames under concurrent
/// `rayon` writes.
static ATOMIC_WRITE_NONCE: AtomicU64 = AtomicU64::new(0);

/// Domain separation prefix for composite BLAKE3 cache lookup keys.
const COMPOSITE_CACHE_KEY_DOMAIN: &[u8] = b"tethys.assets.composite_cache_key.v1";

/// Atomically writes `bytes` to `target_path` by writing to a unique sibling temporary file in the
/// same parent directory (`.<name>.tethys-tmp-<pid>-<nonce>`), flushing, and calling
/// [`std::fs::rename`].
///
/// Safe under concurrent multi-threaded `rayon` writes to the same or identical target paths.
pub fn atomic_write_bytes(target_path: &Path, bytes: &[u8]) -> AssetResult<()> {
    let target_label = target_path.display().to_string();
    let parent = target_path.parent().ok_or_else(|| {
        AssetError::invalid_path(&target_label, "target file path has no parent directory")
    })?;
    if !parent.as_os_str().is_empty() {
        std::fs::create_dir_all(parent)
            .map_err(|err| AssetError::io(parent.display().to_string(), err))?;
    }

    let file_name = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    let pid = std::process::id();
    let nonce = ATOMIC_WRITE_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tethys-tmp-{pid}-{nonce}"));

    let write_res = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.flush()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(AssetError::io(target_label, err));
    }

    if let Err(err) = std::fs::rename(&tmp_path, target_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(AssetError::io(target_label, err));
    }

    Ok(())
}

/// Computes `"b3_<64 lowercase hex>"` over raw `bytes`.
pub fn blake3_bytes_tag(bytes: &[u8]) -> String {
    format!("b3_{}", blake3::hash(bytes).to_hex())
}

/// Computes the canonical Rev 1 composite cache lookup key:
/// `BLAKE3(source_bytes_hash || canonical_options_json || project_profile || INGEST_PIPELINE_VERSION)`
/// using length-prefixed framing to prevent field boundary ambiguity.
pub fn compute_composite_cache_key(
    source_bytes_hash: &str,
    effective_options: &IngestOptions,
) -> AssetResult<String> {
    if !is_valid_blake3_hash_tag(source_bytes_hash) {
        return Err(AssetError::cache_corrupt(
            None,
            format!("invalid source_bytes_hash '{source_bytes_hash}'"),
        ));
    }
    let canonical_opts = effective_options.canonical_options_json()?;
    let profile_str = effective_options.project_profile.as_str();

    let mut hasher = blake3::Hasher::new();
    for segment in [
        COMPOSITE_CACHE_KEY_DOMAIN,
        source_bytes_hash.as_bytes(),
        canonical_opts.as_bytes(),
        profile_str.as_bytes(),
        INGEST_PIPELINE_VERSION.as_bytes(),
    ] {
        hasher.update(&(segment.len() as u64).to_le_bytes());
        hasher.update(segment);
    }

    Ok(format!("b3_{}", hasher.finalize().to_hex()))
}

/// Per-source-file `(len, mtime)` -> `source_bytes_hash` memoization entry in [`StatIndex`].
///
/// **Rev 1 Invariant**: `(len, mtime_sec, mtime_nanos)` ONLY memoizes `source_bytes_hash` — NEVER
/// the composite lookup key!
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatIndexEntry {
    /// Source file byte length at the time `source_bytes_hash` was computed.
    pub len: u64,
    /// File modification timestamp seconds since `UNIX_EPOCH`.
    pub mtime_sec: u64,
    /// File modification timestamp subsecond nanoseconds (`0..1_000_000_000`).
    pub mtime_nanos: u32,
    /// Raw source file content digest (`"b3_<64 hex>"`).
    pub source_bytes_hash: String,
}

/// Persisted `.tethys/cache/stat-index.json` document with Git-style racy-clean `written_at` guard.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatIndex {
    /// Timestamp (`UNIX_EPOCH` seconds) when this index was persisted.
    pub written_at_sec: u64,
    /// Subsecond nanoseconds (`0..1_000_000_000`) when this index was persisted.
    pub written_at_nanos: u32,
    /// Map from canonical relative asset path to its [`StatIndexEntry`].
    #[serde(default)]
    pub entries: BTreeMap<String, StatIndexEntry>,
}

impl StatIndex {
    /// Returns `true` if `(mtime_sec, mtime_nanos)` is racily close to or newer than
    /// `stat-index.json`'s filesystem modification timestamp `(self.written_at_sec,
    /// self.written_at_nanos)`.
    ///
    /// Treats any entry in the same whole second (`mtime_sec >= self.written_at_sec`) OR with
    /// `(mtime_sec, mtime_nanos) >= (self.written_at_sec, self.written_at_nanos)` as racy so both
    /// coarse 1-second filesystems (`index_mtime_nanos == 0`) and same-tick/same-second rewrites
    /// always fall back to raw BLAKE3 hashing.
    #[inline]
    pub fn is_mtime_racy(&self, mtime_sec: u64, mtime_nanos: u32) -> bool {
        mtime_sec >= self.written_at_sec
            || (mtime_sec, mtime_nanos) >= (self.written_at_sec, self.written_at_nanos)
    }

    /// Returns `true` if `entry` is clean and safe to reuse without re-reading file bytes:
    /// - `disk_len == entry.len`
    /// - `(disk_mtime_sec, disk_mtime_nanos) == (entry.mtime_sec, entry.mtime_nanos)`
    /// - **Racy-clean guard**: `!self.is_mtime_racy(disk_mtime_sec, disk_mtime_nanos)` against
    ///   `stat-index.json`'s own filesystem-domain modification timestamp
    /// - `entry.source_bytes_hash` is a valid `"b3_<hex>"` tag.
    #[inline]
    pub fn is_entry_racy_clean(
        &self,
        entry: &StatIndexEntry,
        disk_len: u64,
        disk_mtime_sec: u64,
        disk_mtime_nanos: u32,
    ) -> bool {
        disk_len == entry.len
            && (disk_mtime_sec, disk_mtime_nanos) == (entry.mtime_sec, entry.mtime_nanos)
            && !self.is_mtime_racy(disk_mtime_sec, disk_mtime_nanos)
            && is_valid_blake3_hash_tag(&entry.source_bytes_hash)
    }

    /// Drops all entries whose modification timestamp is racily close to or newer than
    /// `(self.written_at_sec, self.written_at_nanos)`. Returns `true` if any entry was removed.
    fn prune_racy_entries(&mut self) -> bool {
        let before = self.entries.len();
        let probe = StatIndex {
            written_at_sec: self.written_at_sec,
            written_at_nanos: self.written_at_nanos,
            entries: BTreeMap::new(),
        };
        self.entries
            .retain(|_, entry| !probe.is_mtime_racy(entry.mtime_sec, entry.mtime_nanos));
        self.entries.len() != before
    }
}

/// Persisted cache record under `.tethys/cache/<composite_key>.{preview,final}.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedAssetRecord {
    /// Composite cache lookup key (`"b3_<64 hex>"`).
    pub composite_key: String,
    /// Raw source bytes hash (`"b3_<64 hex>"`).
    pub source_bytes_hash: String,
    /// Cook fidelity tier (`Preview` or `Final`).
    pub cook_quality: CookQuality,
    /// Pipeline version tag (`INGEST_PIPELINE_VERSION`).
    pub pipeline_version: String,
    /// Validated semantic asset manifest.
    pub manifest: AssetManifest,
    /// Sorted normalized external source dependency paths (`rel_path -> source_bytes_hash`)
    /// verified on every cache lookup (e.g. `.bin` buffers referenced by a `.gltf` asset).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dependency_hashes: BTreeMap<String, String>,
}

/// Outcome of [`AssetCache::resolve_source_hash_detailed`], exposing whether raw disk bytes had to
/// be hashed or the racy-clean `stat-index.json` fast path succeeded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceHashResolution {
    /// Computed or memoized `"b3_<64 hex>"` digest of the source asset file bytes.
    pub source_bytes_hash: String,
    /// `true` when `stat-index.json` satisfied the lookup without reading the asset's bytes.
    pub used_stat_fast_path: bool,
}

/// Thread-safe, content-addressed two-tier BLAKE3 cache rooted at `<project_root>/.tethys/cache`.
#[derive(Debug)]
pub struct AssetCache {
    project_root: PathBuf,
    cache_dir: PathBuf,
    stat_index_path: PathBuf,
    stat_lock: Mutex<StatIndex>,
}

impl AssetCache {
    /// Opens (or initializes) an [`AssetCache`] rooted at `project_root`
    /// (`<project_root>/.tethys/cache`).
    pub fn open(project_root: impl Into<PathBuf>) -> AssetResult<Self> {
        let project_root = project_root.into();
        let cache_dir = project_root.join(".tethys").join("cache");
        let stat_index_path = cache_dir.join("stat-index.json");

        let initial_index = if stat_index_path.is_file() {
            let fs_mtime = std::fs::symlink_metadata(&stat_index_path)
                .ok()
                .and_then(|meta| file_mtime_unix(&meta));
            let mut loaded = std::fs::read_to_string(&stat_index_path)
                .ok()
                .and_then(|s| serde_json::from_str::<StatIndex>(&s).ok())
                .unwrap_or_default();
            match fs_mtime {
                Some((fs_sec, fs_nanos)) => {
                    if (loaded.written_at_sec == 0 && loaded.written_at_nanos == 0)
                        || (fs_sec, fs_nanos) < (loaded.written_at_sec, loaded.written_at_nanos)
                    {
                        loaded.written_at_sec = fs_sec;
                        loaded.written_at_nanos = fs_nanos;
                    }
                }
                None => {
                    loaded.written_at_sec = 0;
                    loaded.written_at_nanos = 0;
                }
            }
            // Smudge/drop any racily-clean entries on load so files modified in the same
            // filesystem tick as `stat-index.json` always fall back to raw BLAKE3 hashing.
            let written_sec = loaded.written_at_sec;
            let written_nanos = loaded.written_at_nanos;
            loaded.entries.retain(|_, entry| {
                entry.mtime_sec < written_sec
                    && (entry.mtime_sec, entry.mtime_nanos) < (written_sec, written_nanos)
                    && is_valid_blake3_hash_tag(&entry.source_bytes_hash)
            });
            loaded
        } else {
            StatIndex::default()
        };

        Ok(Self {
            project_root,
            cache_dir,
            stat_index_path,
            stat_lock: Mutex::new(initial_index),
        })
    }

    /// Returns the project workspace root directory.
    #[inline]
    pub fn project_root(&self) -> &Path {
        &self.project_root
    }

    /// Returns `<project_root>/.tethys/cache`.
    #[inline]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Returns `<project_root>/.tethys/cache/stat-index.json`.
    #[inline]
    pub fn stat_index_path(&self) -> &Path {
        &self.stat_index_path
    }

    /// Returns a snapshot of the current in-memory [`StatIndex`].
    pub fn stat_index_snapshot(&self) -> StatIndex {
        self.stat_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Persists the current [`StatIndex`] to `.tethys/cache/stat-index.json`, anchors
    /// `written_at` to the filesystem's **own** modification timestamp of `stat-index.json`
    /// (`std::fs::symlink_metadata(&self.stat_index_path)?.modified()`), and smudges/drops any
    /// entries that are racy relative to that timestamp (re-writing the pruned index atomically if
    /// any entries were dropped) so a future flush in a later second can never promote a racy
    /// entry to clean.
    pub fn flush_stat_index(&self) -> AssetResult<()> {
        let mut guard = self
            .stat_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            guard.written_at_sec = 0;
            guard.written_at_nanos = 0;
            let serialized = serde_json::to_vec_pretty(&*guard)
                .map_err(|err| AssetError::cache_corrupt(None, err.to_string()))?;
            atomic_write_bytes(&self.stat_index_path, &serialized)?;

            let meta = std::fs::symlink_metadata(&self.stat_index_path)
                .map_err(|err| AssetError::io(self.stat_index_path.display().to_string(), err))?;
            let (fs_sec, fs_nanos) = file_mtime_unix(&meta).unwrap_or((0, 0));
            guard.written_at_sec = fs_sec;
            guard.written_at_nanos = fs_nanos;

            if !guard.prune_racy_entries() {
                break;
            }
        }
        Ok(())
    }

    /// Persists the current [`StatIndex`] with an explicit `(written_at_sec, written_at_nanos)`
    /// timestamp (also useful for deterministic racy-clean testing without wall-clock sleeps).
    pub fn flush_stat_index_at(
        &self,
        written_at_sec: u64,
        written_at_nanos: u32,
    ) -> AssetResult<()> {
        let serialized = {
            let mut guard = self
                .stat_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.written_at_sec = written_at_sec;
            guard.written_at_nanos = written_at_nanos;
            serde_json::to_vec_pretty(&*guard)
                .map_err(|err| AssetError::cache_corrupt(None, err.to_string()))?
        };
        atomic_write_bytes(&self.stat_index_path, &serialized)
    }

    /// Resolves `source_bytes_hash` for `rel_asset_path`, applying the Git-style racy-clean guard
    /// and falling back to full BLAKE3 byte hashing whenever `mtime >= stat_index.written_at`,
    /// `mtime` differs, `len` differs, or metadata is unavailable.
    pub fn resolve_source_hash(&self, rel_asset_path: &str) -> AssetResult<String> {
        Ok(self
            .resolve_source_hash_detailed(rel_asset_path)?
            .source_bytes_hash)
    }

    /// Detailed variant of [`Self::resolve_source_hash`] reporting whether the `stat-index.json`
    /// fast path was taken.
    pub fn resolve_source_hash_detailed(
        &self,
        rel_asset_path: &str,
    ) -> AssetResult<SourceHashResolution> {
        let norm_rel = normalize_and_validate_asset_path(rel_asset_path)?;
        let abs_path = self.project_root.join(&norm_rel);
        let label = abs_path.display().to_string();

        let meta = std::fs::symlink_metadata(&abs_path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                AssetError::not_found(&norm_rel)
            } else {
                AssetError::io(&label, err)
            }
        })?;
        if meta.file_type().is_symlink() {
            return Err(AssetError::invalid_path(
                &norm_rel,
                "symlink asset files are forbidden",
            ));
        }
        if !meta.is_file() {
            return Err(AssetError::invalid_path(
                &norm_rel,
                "asset path is not a regular file",
            ));
        }

        let stat_tuple = file_stat_unix(&meta);

        if let Some((disk_len, mtime_sec, mtime_nanos)) = stat_tuple {
            let mut guard = self
                .stat_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let is_clean_hit = guard.entries.get(&norm_rel).map(|entry| {
                if guard.is_entry_racy_clean(entry, disk_len, mtime_sec, mtime_nanos) {
                    Ok(entry.source_bytes_hash.clone())
                } else {
                    Err(guard.is_mtime_racy(entry.mtime_sec, entry.mtime_nanos))
                }
            });
            match is_clean_hit {
                Some(Ok(source_bytes_hash)) => {
                    return Ok(SourceHashResolution {
                        source_bytes_hash,
                        used_stat_fast_path: true,
                    });
                }
                Some(Err(true)) => {
                    // Smudge/drop racily-clean entry before re-hashing from disk.
                    guard.entries.remove(&norm_rel);
                }
                _ => {}
            }
        }

        // Fall back to raw BLAKE3 byte hashing of the file on disk!
        let bytes = std::fs::read(&abs_path).map_err(|err| AssetError::io(&label, err))?;
        let source_bytes_hash = blake3_bytes_tag(&bytes);

        if let Some((_, mtime_sec, mtime_nanos)) = stat_tuple {
            let mut guard = self
                .stat_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.entries.insert(
                norm_rel,
                StatIndexEntry {
                    len: bytes.len() as u64,
                    mtime_sec,
                    mtime_nanos,
                    source_bytes_hash: source_bytes_hash.clone(),
                },
            );
        }

        Ok(SourceHashResolution {
            source_bytes_hash,
            used_stat_fast_path: false,
        })
    }

    /// Computes `(source_bytes_hash, effective_options, composite_key)` for `rel_asset_path`,
    /// automatically merging any `<asset>.import.json` sidecar present on disk with `call_options`.
    pub fn compute_lookup_key_for_asset(
        &self,
        rel_asset_path: &str,
        call_options: &IngestOptions,
    ) -> AssetResult<(String, IngestOptions, String)> {
        let norm_rel = normalize_and_validate_asset_path(rel_asset_path)?;
        let source_abs = self.project_root.join(&norm_rel);
        let source_bytes_hash = self.resolve_source_hash(&norm_rel)?;
        let effective_options = call_options.resolve_with_sidecar_on_disk(&source_abs)?;
        let composite_key = compute_composite_cache_key(&source_bytes_hash, &effective_options)?;
        Ok((source_bytes_hash, effective_options, composite_key))
    }

    /// Performs a fast two-tier cache lookup for `rel_asset_path` with `call_options`:
    /// - Merges `<asset>.import.json` sidecar on disk into `call_options` before deriving the
    ///   composite BLAKE3 key (mutating `.import.json` always invalidates the key).
    /// - When `require_final` is `true`, **never** returns a [`CookQuality::Preview`] entry.
    /// - When `require_final` is `false` (`fast_preview: true`), prefers an already-cached
    ///   [`CookQuality::Final`] entry over [`CookQuality::Preview`].
    /// - Re-verifies every tracked external dependency in `record.dependency_hashes` via the same
    ///   racy-clean [`Self::resolve_source_hash`] guard (missing or modified dependency => MISS).
    /// - Always rebinds `record.manifest.asset_id` to the canonical queried `rel_asset_path` so
    ///   byte-identical assets share cooked artifacts without leaking each other's `asset_id`.
    /// - Verifies that **every** path in `manifest.cooked_artifacts` exists as a regular file on
    ///   disk under `project_root` before returning a hit!
    pub fn lookup_fast(
        &self,
        rel_asset_path: &str,
        call_options: &IngestOptions,
        require_final: bool,
    ) -> AssetResult<Option<CachedAssetRecord>> {
        let norm_rel = normalize_and_validate_asset_path(rel_asset_path)?;
        let (source_bytes_hash, _effective, composite_key) =
            self.compute_lookup_key_for_asset(&norm_rel, call_options)?;

        // Always check `Final` first (satisfies both `require_final: true` and `false`!).
        if let Some(record) = self.try_load_verified_tier(
            &norm_rel,
            &composite_key,
            &source_bytes_hash,
            CookQuality::Final,
        )? {
            return Ok(Some(record));
        }

        if require_final {
            return Ok(None);
        }

        self.try_load_verified_tier(
            &norm_rel,
            &composite_key,
            &source_bytes_hash,
            CookQuality::Preview,
        )
    }

    /// Atomically stores a cooked [`AssetManifest`] in the appropriate tier (`Preview` or `Final`)
    /// under its composite BLAKE3 key and flushes `stat-index.json`.
    pub fn store(
        &self,
        rel_asset_path: &str,
        call_options: &IngestOptions,
        manifest: &AssetManifest,
    ) -> AssetResult<CachedAssetRecord> {
        self.store_with_deps(rel_asset_path, call_options, manifest, &[])
    }

    /// Atomically stores a cooked [`AssetManifest`] along with resolved BLAKE3 hashes for external
    /// source dependencies (`dep_rel_paths`, e.g. `.bin` buffers or texture files referenced by a
    /// `.gltf` JSON document) and flushes `stat-index.json`.
    pub fn store_with_deps(
        &self,
        rel_asset_path: &str,
        call_options: &IngestOptions,
        manifest: &AssetManifest,
        dep_rel_paths: &[String],
    ) -> AssetResult<CachedAssetRecord> {
        manifest.validate()?;
        let (source_bytes_hash, _effective, composite_key) =
            self.compute_lookup_key_for_asset(rel_asset_path, call_options)?;
        self.verify_all_cooked_artifacts_exist(manifest)?;

        let mut dependency_hashes = BTreeMap::new();
        for dep_path in dep_rel_paths {
            let norm_dep = normalize_and_validate_asset_path(dep_path)?;
            let dep_hash = self.resolve_source_hash(&norm_dep)?;
            dependency_hashes.insert(norm_dep, dep_hash);
        }

        let record = CachedAssetRecord {
            composite_key: composite_key.clone(),
            source_bytes_hash,
            cook_quality: manifest.cook_quality,
            pipeline_version: INGEST_PIPELINE_VERSION.to_owned(),
            manifest: manifest.clone(),
            dependency_hashes,
        };

        let record_path = self.tier_record_path(&composite_key, manifest.cook_quality);
        let bytes = serde_json::to_vec_pretty(&record)
            .map_err(|err| AssetError::cache_corrupt(None, err.to_string()))?;
        atomic_write_bytes(&record_path, &bytes)?;
        self.flush_stat_index()?;

        Ok(record)
    }

    fn tier_record_path(&self, composite_key: &str, tier: CookQuality) -> PathBuf {
        let suffix = match tier {
            CookQuality::Preview => "preview",
            CookQuality::Final => "final",
        };
        self.cache_dir
            .join(format!("{composite_key}.{suffix}.json"))
    }

    fn try_load_verified_tier(
        &self,
        norm_rel: &str,
        composite_key: &str,
        expected_source_hash: &str,
        expected_tier: CookQuality,
    ) -> AssetResult<Option<CachedAssetRecord>> {
        let path = self.tier_record_path(composite_key, expected_tier);
        if !path.is_file() {
            return Ok(None);
        }
        let raw = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(_) => return Ok(None),
        };
        let Ok(mut record) = serde_json::from_str::<CachedAssetRecord>(&raw) else {
            return Ok(None);
        };

        if record.composite_key != composite_key
            || record.source_bytes_hash != expected_source_hash
            || record.cook_quality != expected_tier
            || record.manifest.cook_quality != expected_tier
            || record.pipeline_version != INGEST_PIPELINE_VERSION
        {
            return Ok(None);
        }

        // Guard against cross-directory aliasing when external relative dependencies exist (e.g.
        // two identical `.gltf` JSON files in different folders pointing to different sibling `.bin`
        // files).
        if !record.dependency_hashes.is_empty()
            && parent_rel_dir(&record.manifest.asset_id) != parent_rel_dir(norm_rel)
        {
            return Ok(None);
        }

        // Re-verify every tracked external dependency via the racy-clean stat/BLAKE3 resolver.
        for (dep_path, expected_dep_hash) in &record.dependency_hashes {
            if !is_valid_blake3_hash_tag(expected_dep_hash) {
                return Ok(None);
            }
            match self.resolve_source_hash(dep_path) {
                Ok(actual_hash) if actual_hash == *expected_dep_hash => {}
                _ => return Ok(None),
            }
        }

        // Always rebind `manifest.asset_id` to the queried canonical relative asset path so
        // byte-identical assets share content-addressed cooked artifacts without leaking IDs.
        record.manifest.asset_id = norm_rel.to_owned();

        if record.manifest.validate().is_err() {
            return Ok(None);
        }

        if self
            .verify_all_cooked_artifacts_exist(&record.manifest)
            .is_err()
        {
            return Ok(None);
        }

        Ok(Some(record))
    }

    fn verify_all_cooked_artifacts_exist(&self, manifest: &AssetManifest) -> AssetResult<()> {
        for rel_artifact in manifest.cooked_artifacts.values() {
            let norm = normalize_and_validate_asset_path(rel_artifact)?;
            let abs = self.project_root.join(&norm);
            let meta =
                std::fs::symlink_metadata(&abs).map_err(|_| AssetError::not_found(rel_artifact))?;
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(AssetError::not_found(rel_artifact));
            }
        }
        Ok(())
    }
}

fn parent_rel_dir(rel_path: &str) -> &str {
    match rel_path.rsplit_once('/') {
        Some((dir, _)) => dir,
        None => "",
    }
}

#[allow(clippy::disallowed_types)]
fn file_mtime_unix(meta: &std::fs::Metadata) -> Option<(u64, u32)> {
    let mtime = meta.modified().ok()?;
    let dur = mtime.duration_since(std::time::UNIX_EPOCH).ok()?;
    Some((dur.as_secs(), dur.subsec_nanos()))
}

#[allow(clippy::disallowed_types)]
fn file_stat_unix(meta: &std::fs::Metadata) -> Option<(u64, u64, u32)> {
    let (sec, nanos) = file_mtime_unix(meta)?;
    Some((meta.len(), sec, nanos))
}
