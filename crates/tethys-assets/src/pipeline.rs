//! Memory-bounded parallel `rayon` `asset.ingest` pipeline with per-asset monotonic generation
//! fencing, background `fast_preview` -> `Final` upgrades, and atomic catalog publication hooks.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use rayon::prelude::*;

use crate::cache::{AssetCache, atomic_write_bytes, blake3_bytes_tag, compute_composite_cache_key};
use crate::cooked::MAX_COOKED_BYTES;
use crate::error::{AssetError, AssetResult};
use crate::ingest::aseprite::{ingest_aseprite, peek_aseprite_heavy};
use crate::ingest::audio::ingest_audio;
use crate::ingest::gltf::ingest_gltf;
use crate::ingest::texture::{ingest_texture, peek_texture_dimensions};
use crate::ingest::{IngestContext, IngestFormatResult, SourceAssetFormat};
use crate::manifest::{AssetManifest, CookQuality};
use crate::options::{IngestOptions, normalize_and_validate_asset_path};

/// Default maximum number of concurrent memory-heavy ingestion tasks (`.glb`/`.gltf` VHACD or
/// `>= 2048px` textures) permitted simultaneously inside `rayon` batches.
pub const DEFAULT_MAX_HEAVY_CONCURRENCY: usize = 2;

/// Minimum width or height in pixels (`2048`) at which a texture is classified as memory-heavy.
pub const HEAVY_TEXTURE_DIM_THRESHOLD: u32 = 2048;

/// Atomic callback invoked whenever an asset ingest or generation-fenced background `fast_preview`
/// upgrade commits its cooked artifacts and manifest (enabling `tethys-mcp` to publish a bumped
/// `Arc<AssetCatalog>`).
pub type CatalogPublishHook = Arc<dyn Fn(&AssetManifest) + Send + Sync>;

/// Detailed result returned for a single ingested asset by [`AssetPipeline::ingest_asset_detailed`]
/// and [`AssetPipeline::ingest_batch_detailed`].
#[derive(Clone, Debug, PartialEq)]
pub struct IngestAssetOutcome {
    /// Committed semantic asset manifest (`Preview` or `Final`).
    pub manifest: AssetManifest,
    /// `true` when satisfied directly from [`AssetCache`] with zero cooking.
    pub cache_hit: bool,
    /// `true` when a generation-fenced background `Preview -> Final` upgrade was spawned.
    pub background_upgrade_scheduled: bool,
    /// Monotonic per-asset ingestion generation assigned to this operation.
    pub generation: u64,
}

/// Aggregated batch result returned by [`AssetPipeline::ingest_batch_detailed`].
#[derive(Clone, Debug, PartialEq)]
pub struct IngestBatchOutcome {
    /// Per-asset outcomes in the exact order of input paths.
    pub outcomes: Vec<IngestAssetOutcome>,
    /// Number of assets served directly from cache.
    pub cache_hits: usize,
    /// Number of assets freshly cooked during this batch.
    pub cooked_count: usize,
    /// Number of generation-fenced background upgrades spawned during this batch.
    pub background_upgrades_scheduled: usize,
}

/// Lightweight counting semaphore (`Mutex` + `Condvar`) bounding concurrent memory-heavy
/// ingestion tasks so parallel `rayon` batches cannot spike RSS into OOM.
struct HeavyJobSemaphore {
    state: Mutex<(usize, usize)>, // (active, max_permits)
    cvar: Condvar,
}

impl HeavyJobSemaphore {
    fn new(max_permits: usize) -> Self {
        Self {
            state: Mutex::new((0, max_permits.max(1))),
            cvar: Condvar::new(),
        }
    }

    fn set_max_permits(&self, max_permits: usize) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.1 = max_permits.max(1);
        self.cvar.notify_all();
    }

    fn acquire(&self) -> HeavyPermit<'_> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while guard.0 >= guard.1 {
            guard = self
                .cvar
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        guard.0 += 1;
        HeavyPermit { sem: self }
    }
}

struct HeavyPermit<'a> {
    sem: &'a HeavyJobSemaphore,
}

impl Drop for HeavyPermit<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .sem
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.0 = guard.0.saturating_sub(1);
        self.sem.cvar.notify_one();
    }
}

#[cfg(test)]
type BgBeforeCommitTestHook = Arc<dyn Fn(&str, u64) + Send + Sync>;

struct PipelineState {
    project_root: PathBuf,
    cache: AssetCache,
    /// Per-asset monotonic generation counter. Never held across CPU or disk work.
    generations: Mutex<BTreeMap<String, u64>>,
    /// Short critical-section lock serializing atomic commit check + publish per pipeline so a
    /// superseded background upgrade can never write stale artifacts or fire a stale hook.
    commit_lock: Mutex<()>,
    heavy_sem: HeavyJobSemaphore,
    publish_hook: Mutex<Option<CatalogPublishHook>>,
    active_bg_jobs: AtomicUsize,
    #[cfg(test)]
    bg_before_commit_hook: Mutex<Option<BgBeforeCommitTestHook>>,
}

impl PipelineState {
    fn bump_generation(&self, norm_rel: &str) -> u64 {
        let mut guard = self
            .generations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.entry(norm_rel.to_owned()).or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }

    fn current_generation(&self, norm_rel: &str) -> u64 {
        let guard = self
            .generations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(norm_rel).copied().unwrap_or(0)
    }

    fn invoke_publish_hook(&self, manifest: &AssetManifest) {
        let hook = self
            .publish_hook
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(cb) = hook {
            cb(manifest);
        }
    }

    fn manifest_path_for_norm(&self, norm_rel: &str) -> PathBuf {
        let mut os = self
            .project_root
            .join(".tethys")
            .join("manifests")
            .join(norm_rel)
            .into_os_string();
        os.push(".manifest.json");
        PathBuf::from(os)
    }
}

struct ActiveJobGuard {
    state: Arc<PipelineState>,
}

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        self.state.active_bg_jobs.fetch_sub(1, Ordering::AcqRel);
    }
}

/// High-level parallel `rayon`-backed asset ingestion coordinator with two-tier BLAKE3 caching,
/// memory-bounded heavy concurrency, generation-fenced background `fast_preview` upgrades, and
/// atomic catalog publication callbacks.
pub struct AssetPipeline {
    state: Arc<PipelineState>,
    bg_handles: Mutex<Vec<JoinHandle<()>>>,
}

impl core::fmt::Debug for AssetPipeline {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AssetPipeline")
            .field("project_root", &self.state.project_root)
            .field("cache", &self.state.cache)
            .field(
                "pending_background_jobs",
                &self.state.active_bg_jobs.load(Ordering::Acquire),
            )
            .finish()
    }
}

impl Drop for AssetPipeline {
    fn drop(&mut self) {
        self.wait_background_jobs();
    }
}

impl AssetPipeline {
    /// Opens an [`AssetPipeline`] rooted at `project_root` with default heavy concurrency (`2`).
    pub fn open(project_root: impl Into<PathBuf>) -> AssetResult<Self> {
        let project_root = project_root.into();
        let cache = AssetCache::open(project_root.clone())?;
        Ok(Self {
            state: Arc::new(PipelineState {
                project_root,
                cache,
                generations: Mutex::new(BTreeMap::new()),
                commit_lock: Mutex::new(()),
                heavy_sem: HeavyJobSemaphore::new(DEFAULT_MAX_HEAVY_CONCURRENCY),
                publish_hook: Mutex::new(None),
                active_bg_jobs: AtomicUsize::new(0),
                #[cfg(test)]
                bg_before_commit_hook: Mutex::new(None),
            }),
            bg_handles: Mutex::new(Vec::new()),
        })
    }

    /// Configures a [`CatalogPublishHook`] invoked atomically on every committed ingest and every
    /// committed generation-fenced background `fast_preview` upgrade.
    pub fn with_publish_hook(self, hook: CatalogPublishHook) -> Self {
        {
            let mut guard = self
                .state
                .publish_hook
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = Some(hook);
        }
        self
    }

    /// Configures the maximum number of concurrent memory-heavy ingestion jobs (`>= 1`).
    pub fn with_max_heavy_concurrency(self, max_permits: usize) -> Self {
        self.state.heavy_sem.set_max_permits(max_permits);
        self
    }

    /// Returns the workspace root directory.
    #[inline]
    pub fn project_root(&self) -> &Path {
        &self.state.project_root
    }

    /// Returns a reference to the backing [`AssetCache`].
    #[inline]
    pub fn cache(&self) -> &AssetCache {
        &self.state.cache
    }

    /// Returns the canonical `.tethys/manifests/<asset>.manifest.json` path for `rel_asset_path`.
    pub fn manifest_path(&self, rel_asset_path: &str) -> AssetResult<PathBuf> {
        let norm_rel = normalize_and_validate_asset_path(rel_asset_path)?;
        Ok(self.state.manifest_path_for_norm(&norm_rel))
    }

    /// Returns the current monotonic ingestion generation for `rel_asset_path` (`0` if never
    /// ingested during this pipeline session).
    pub fn current_generation(&self, rel_asset_path: &str) -> u64 {
        match normalize_and_validate_asset_path(rel_asset_path) {
            Ok(norm) => self.state.current_generation(&norm),
            Err(_) => 0,
        }
    }

    /// Returns the number of currently active background `fast_preview` upgrade jobs.
    #[inline]
    pub fn pending_background_jobs(&self) -> usize {
        self.state.active_bg_jobs.load(Ordering::Acquire)
    }

    /// Blocks until all spawned background `fast_preview` upgrade jobs have completed cleanly.
    pub fn wait_background_jobs(&self) {
        let handles = {
            let mut guard = self
                .bg_handles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            core::mem::take(&mut *guard)
        };
        for handle in handles {
            let _ = handle.join();
        }
    }

    /// Ingests a single relative asset path, returning its committed [`AssetManifest`].
    pub fn ingest_asset(
        &self,
        rel_asset_path: &str,
        options: &IngestOptions,
    ) -> AssetResult<AssetManifest> {
        Ok(self
            .ingest_asset_detailed(rel_asset_path, options)?
            .manifest)
    }

    /// Ingests a single relative asset path with detailed cache/generation/background-upgrade
    /// metadata.
    pub fn ingest_asset_detailed(
        &self,
        rel_asset_path: &str,
        options: &IngestOptions,
    ) -> AssetResult<IngestAssetOutcome> {
        let norm_rel = normalize_and_validate_asset_path(rel_asset_path)?;
        options.validate()?;
        let generation = self.state.bump_generation(&norm_rel);
        self.execute_single_asset(&norm_rel, options, generation)
    }

    /// Ingests a batch of relative asset paths in parallel using `rayon`, preserving input order.
    pub fn ingest_batch(
        &self,
        rel_asset_paths: &[String],
        options: &IngestOptions,
    ) -> AssetResult<Vec<AssetManifest>> {
        let batch = self.ingest_batch_detailed(rel_asset_paths, options)?;
        Ok(batch.outcomes.into_iter().map(|o| o.manifest).collect())
    }

    /// Ingests a batch of relative asset paths in parallel using `rayon` with memory-bounded heavy
    /// concurrency and detailed per-asset cache/upgrade metrics.
    pub fn ingest_batch_detailed(
        &self,
        rel_asset_paths: &[String],
        options: &IngestOptions,
    ) -> AssetResult<IngestBatchOutcome> {
        options.validate()?;

        // Normalize all paths and monotonically bump per-asset generations BEFORE parallel work!
        let mut jobs: Vec<(String, u64)> = Vec::with_capacity(rel_asset_paths.len());
        for raw_path in rel_asset_paths {
            let norm_rel = normalize_and_validate_asset_path(raw_path)?;
            let generation = self.state.bump_generation(&norm_rel);
            jobs.push((norm_rel, generation));
        }

        let outcomes: Vec<IngestAssetOutcome> = jobs
            .into_par_iter()
            .map(|(norm_rel, generation)| self.execute_single_asset(&norm_rel, options, generation))
            .collect::<AssetResult<Vec<_>>>()?;

        let mut cache_hits = 0usize;
        let mut cooked_count = 0usize;
        let mut background_upgrades_scheduled = 0usize;
        for outcome in &outcomes {
            if outcome.cache_hit {
                cache_hits += 1;
            } else {
                cooked_count += 1;
            }
            if outcome.background_upgrade_scheduled {
                background_upgrades_scheduled += 1;
            }
        }

        Ok(IngestBatchOutcome {
            outcomes,
            cache_hits,
            cooked_count,
            background_upgrades_scheduled,
        })
    }

    fn execute_single_asset(
        &self,
        norm_rel: &str,
        call_options: &IngestOptions,
        generation: u64,
    ) -> AssetResult<IngestAssetOutcome> {
        let source_abs = self.state.project_root.join(norm_rel);
        let merged_options = call_options.resolve_with_sidecar_on_disk(&source_abs)?;
        let require_final = !merged_options.fast_preview;

        // 1. Fast cache path (zero cooking on hit; fast_preview: false NEVER accepts Preview;
        //    fast_preview: true reuses Final when already cached).
        if let Some(record) =
            self.state
                .cache
                .lookup_fast(norm_rel, &merged_options, require_final)?
        {
            return Ok(IngestAssetOutcome {
                manifest: record.manifest,
                cache_hit: true,
                background_upgrade_scheduled: false,
                generation,
            });
        }

        // 2. Cache miss -> validate format, read raw source bytes, cook.
        let format = SourceAssetFormat::from_asset_path(norm_rel)?;
        let raw_bytes = read_source_file_bounded(&source_abs, norm_rel)?;
        let source_bytes_hash = blake3_bytes_tag(&raw_bytes);
        let content_hash = compute_composite_cache_key(&source_bytes_hash, &merged_options)?;

        let result = cook_format_bounded(
            &self.state,
            format,
            norm_rel,
            &content_hash,
            &merged_options,
            &raw_bytes,
        )?;

        // 3. Commit cooked artifacts + .manifest.json + cache record + publish hook atomically
        //    (respecting generation ordering if another ingest raced for the same asset).
        let committed = commit_if_current_generation(
            &self.state,
            norm_rel,
            &merged_options,
            &result,
            generation,
        )?;

        // 4. Generation-fenced background `fast_preview` -> `Final` upgrade.
        let mut background_upgrade_scheduled = false;
        if committed
            && merged_options.fast_preview
            && result.manifest.cook_quality == CookQuality::Preview
        {
            self.spawn_background_upgrade(
                norm_rel.to_owned(),
                merged_options,
                source_bytes_hash,
                generation,
            );
            background_upgrade_scheduled = true;
        }

        Ok(IngestAssetOutcome {
            manifest: result.manifest,
            cache_hit: false,
            background_upgrade_scheduled,
            generation,
        })
    }

    fn spawn_background_upgrade(
        &self,
        norm_rel: String,
        preview_options: IngestOptions,
        expected_source_hash: String,
        generation: u64,
    ) {
        self.state.active_bg_jobs.fetch_add(1, Ordering::AcqRel);
        let state = Arc::clone(&self.state);

        let spawn_res = std::thread::Builder::new()
            .name(format!("tethys-bg-upgrade-g{generation}"))
            .spawn(move || {
                let _guard = ActiveJobGuard {
                    state: Arc::clone(&state),
                };

                // Early generation fence before doing any work.
                if state.current_generation(&norm_rel) != generation {
                    return;
                }

                let mut final_options = preview_options;
                final_options.fast_preview = false;

                let source_abs = state.project_root.join(&norm_rel);
                let Ok(format) = SourceAssetFormat::from_asset_path(&norm_rel) else {
                    return;
                };
                let Ok(raw_bytes) = read_source_file_bounded(&source_abs, &norm_rel) else {
                    return;
                };

                // Verify source file bytes have not changed underneath the background upgrade.
                let current_source_hash = blake3_bytes_tag(&raw_bytes);
                if current_source_hash != expected_source_hash {
                    return;
                }

                let Ok(content_hash) =
                    compute_composite_cache_key(&current_source_hash, &final_options)
                else {
                    return;
                };

                let Ok(final_result) = cook_format_bounded(
                    &state,
                    format,
                    &norm_rel,
                    &content_hash,
                    &final_options,
                    &raw_bytes,
                ) else {
                    return;
                };

                #[cfg(test)]
                {
                    let hook = state
                        .bg_before_commit_hook
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .clone();
                    if let Some(cb) = hook {
                        cb(&norm_rel, generation);
                    }
                }

                // STRICT GENERATION FENCE BEFORE TOUCHING DISK OR CATALOG:
                // If a newer generation was queued or committed while this upgrade was cooking,
                // abort cleanly without writing cooked files, manifest, cache, or firing the hook!
                let _ = commit_if_current_generation(
                    &state,
                    &norm_rel,
                    &final_options,
                    &final_result,
                    generation,
                );
            });

        match spawn_res {
            Ok(handle) => {
                let mut handles = self
                    .bg_handles
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                // Reap any already-finished handles so the vector stays bounded.
                handles.retain(|h| !h.is_finished());
                handles.push(handle);
            }
            Err(_) => {
                self.state.active_bg_jobs.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
}

fn read_source_file_bounded(source_abs: &Path, norm_rel: &str) -> AssetResult<Vec<u8>> {
    let label = source_abs.display().to_string();
    let meta = std::fs::symlink_metadata(source_abs).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            AssetError::not_found(norm_rel)
        } else {
            AssetError::io(&label, err)
        }
    })?;
    if meta.file_type().is_symlink() {
        return Err(AssetError::invalid_path(
            norm_rel,
            "symlink source asset files are forbidden",
        ));
    }
    if !meta.is_file() {
        return Err(AssetError::invalid_path(
            norm_rel,
            "source asset path is not a regular file",
        ));
    }
    if meta.len() > MAX_COOKED_BYTES as u64 {
        return Err(AssetError::memory_limit(
            format!("source asset '{norm_rel}'"),
            meta.len(),
            MAX_COOKED_BYTES as u64,
        ));
    }
    std::fs::read(source_abs).map_err(|err| AssetError::io(&label, err))
}

fn is_heavy_asset(format: SourceAssetFormat, raw_bytes: &[u8]) -> bool {
    match format {
        SourceAssetFormat::Gltf => true,
        SourceAssetFormat::Texture => peek_texture_dimensions(raw_bytes).is_some_and(|(w, h)| {
            w >= HEAVY_TEXTURE_DIM_THRESHOLD || h >= HEAVY_TEXTURE_DIM_THRESHOLD
        }),
        SourceAssetFormat::Aseprite => peek_aseprite_heavy(raw_bytes),
        SourceAssetFormat::Audio => false,
    }
}

fn cook_format_bounded(
    state: &PipelineState,
    format: SourceAssetFormat,
    norm_rel: &str,
    content_hash: &str,
    options: &IngestOptions,
    raw_bytes: &[u8],
) -> AssetResult<IngestFormatResult> {
    let _heavy_permit = if is_heavy_asset(format, raw_bytes) {
        Some(state.heavy_sem.acquire())
    } else {
        None
    };

    let ctx = IngestContext::new(&state.project_root, norm_rel, content_hash, options.clone());

    match format {
        SourceAssetFormat::Gltf => ingest_gltf(&ctx, raw_bytes),
        SourceAssetFormat::Aseprite => ingest_aseprite(&ctx, raw_bytes),
        SourceAssetFormat::Texture => ingest_texture(&ctx, raw_bytes),
        SourceAssetFormat::Audio => ingest_audio(&ctx, raw_bytes),
    }
}

/// Atomically persists all cooked artifacts, `.manifest.json`, cache record, and invokes
/// [`CatalogPublishHook`] **if and only if** `norm_rel`'s current generation still equals
/// `expected_generation`.
///
/// Returns `Ok(true)` when committed, or `Ok(false)` when aborted cleanly because a newer
/// generation superseded `expected_generation` (touching zero files and never firing the hook).
fn commit_if_current_generation(
    state: &PipelineState,
    norm_rel: &str,
    effective_options: &IngestOptions,
    result: &IngestFormatResult,
    expected_generation: u64,
) -> AssetResult<bool> {
    result.manifest.validate()?;

    let _commit_guard = state
        .commit_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // Generation fence BEFORE writing ANY file or touching cache/catalog!
    if state.current_generation(norm_rel) != expected_generation {
        return Ok(false);
    }

    persist_cooked_artifacts(&state.project_root, result)?;

    let manifest_path = state.manifest_path_for_norm(norm_rel);
    let manifest_json = result.manifest.to_pretty_canonical_json()?;
    atomic_write_bytes(&manifest_path, manifest_json.as_bytes())?;

    if result.dependency_paths.is_empty() {
        state
            .cache
            .store(norm_rel, effective_options, &result.manifest)?;
    } else {
        state.cache.store_with_deps(
            norm_rel,
            effective_options,
            &result.manifest,
            &result.dependency_paths,
        )?;
    }

    state.invoke_publish_hook(&result.manifest);
    Ok(true)
}

fn persist_cooked_artifacts(project_root: &Path, result: &IngestFormatResult) -> AssetResult<()> {
    let arts = &result.artifacts;
    let map = &result.manifest.cooked_artifacts;

    let resolve_role = |role: &str| -> AssetResult<PathBuf> {
        let rel = map.get(role).ok_or_else(|| {
            AssetError::schema_violation(
                format!("/cooked_artifacts/{role}"),
                format!("manifest missing cooked_artifacts path for role '{role}'"),
            )
        })?;
        let norm = normalize_and_validate_asset_path(rel)?;
        Ok(project_root.join(norm))
    };

    if let Some(ref mesh) = arts.mesh {
        mesh.write_to_file(&resolve_role("mesh")?)?;
    }
    if let Some(ref skeleton) = arts.skeleton {
        skeleton.write_to_file(&resolve_role("skeleton")?)?;
    }
    if let Some(ref animations) = arts.animations {
        animations.write_to_file(&resolve_role("animations")?)?;
    }
    if let Some(ref collider) = arts.collider {
        collider.write_to_file(&resolve_role("collider")?)?;
    }
    if let Some(ref atlas) = arts.atlas {
        atlas.write_to_file(&resolve_role("atlas")?)?;
    }
    if let Some(ref flipbook) = arts.flipbook {
        flipbook.write_to_file(&resolve_role("flipbook")?)?;
    }
    if let Some(ref ktx2_bytes) = arts.texture_ktx2 {
        atomic_write_bytes(&resolve_role("texture")?, ktx2_bytes)?;
    }
    for (layer_role, ktx2_bytes) in &arts.layer_textures_ktx2 {
        atomic_write_bytes(&resolve_role(layer_role)?, ktx2_bytes)?;
    }
    if let Some(ref audio) = arts.audio {
        audio.write_to_file(&resolve_role("audio")?)?;
    }
    for (rel_path, bytes) in &arts.extra_files {
        let norm = normalize_and_validate_asset_path(rel_path)?;
        atomic_write_bytes(&project_root.join(norm), bytes)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::AssetCatalog;
    use crate::cooked::{
        KTX2_SUPERCOMPRESSION_NONE, KTX2_SUPERCOMPRESSION_ZSTD, Ktx2HeaderSummary,
    };
    use crate::ingest::aseprite::{ASEPRITE_FRAME_MAGIC, ASEPRITE_HEADER_SIZE, ASEPRITE_MAGIC};
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::{Cursor, Write};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Barrier, Mutex};

    static PIPELINE_TEST_NONCE: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let pid = std::process::id();
            let n = PIPELINE_TEST_NONCE.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("tethys_pipeline_test_{prefix}_{pid}_{n}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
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

    fn make_png(width: u32, height: u32, color: [u8; 4]) -> Vec<u8> {
        let rgba: Vec<u8> = (0..(width * height)).flat_map(|_| color).collect();
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, width, height);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&rgba).unwrap();
        }
        out
    }

    fn make_wav(sample_rate: u32, frames: usize) -> Vec<u8> {
        let mut cur = Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut w = hound::WavWriter::new(&mut cur, spec).unwrap();
            for i in 0..frames {
                let s = ((i as f32 * 0.1).sin() * 12000.0) as i16;
                w.write_sample(s).unwrap();
            }
            w.finalize().unwrap();
        }
        cur.into_inner()
    }

    fn make_tiny_aseprite() -> Vec<u8> {
        let mut layer_body = Vec::new();
        layer_body.extend_from_slice(&1_u16.to_le_bytes()); // visible
        layer_body.extend_from_slice(&0_u16.to_le_bytes()); // normal
        layer_body.extend_from_slice(&0_u16.to_le_bytes());
        layer_body.extend_from_slice(&0_u16.to_le_bytes());
        layer_body.extend_from_slice(&0_u16.to_le_bytes());
        layer_body.extend_from_slice(&0_u16.to_le_bytes());
        layer_body.push(255);
        layer_body.extend_from_slice(&[0u8; 3]);
        layer_body.extend_from_slice(&6_u16.to_le_bytes());
        layer_body.extend_from_slice(b"albedo");
        let mut layer_chunk = Vec::new();
        layer_chunk.extend_from_slice(&((6 + layer_body.len()) as u32).to_le_bytes());
        layer_chunk.extend_from_slice(&0x2004_u16.to_le_bytes());
        layer_chunk.extend_from_slice(&layer_body);

        let rgba = [255u8; 8 * 8 * 4];
        let mut zenc = ZlibEncoder::new(Vec::new(), Compression::default());
        zenc.write_all(&rgba).unwrap();
        let comp = zenc.finish().unwrap();
        let mut cel_body = Vec::new();
        cel_body.extend_from_slice(&0_u16.to_le_bytes());
        cel_body.extend_from_slice(&0_i16.to_le_bytes());
        cel_body.extend_from_slice(&0_i16.to_le_bytes());
        cel_body.push(255);
        cel_body.extend_from_slice(&2_u16.to_le_bytes());
        cel_body.extend_from_slice(&0_i16.to_le_bytes());
        cel_body.extend_from_slice(&[0u8; 5]);
        cel_body.extend_from_slice(&8_u16.to_le_bytes());
        cel_body.extend_from_slice(&8_u16.to_le_bytes());
        cel_body.extend_from_slice(&comp);
        let mut cel_chunk = Vec::new();
        cel_chunk.extend_from_slice(&((6 + cel_body.len()) as u32).to_le_bytes());
        cel_chunk.extend_from_slice(&0x2005_u16.to_le_bytes());
        cel_chunk.extend_from_slice(&cel_body);

        let chunk_data = [layer_chunk, cel_chunk].concat();
        let mut frame = Vec::new();
        frame.extend_from_slice(&((16 + chunk_data.len()) as u32).to_le_bytes());
        frame.extend_from_slice(&ASEPRITE_FRAME_MAGIC.to_le_bytes());
        frame.extend_from_slice(&2_u16.to_le_bytes());
        frame.extend_from_slice(&100_u16.to_le_bytes());
        frame.extend_from_slice(&[0u8; 2]);
        frame.extend_from_slice(&2_u32.to_le_bytes());
        frame.extend_from_slice(&chunk_data);

        let mut file = vec![0u8; ASEPRITE_HEADER_SIZE];
        let total = (ASEPRITE_HEADER_SIZE + frame.len()) as u32;
        file[0..4].copy_from_slice(&total.to_le_bytes());
        file[4..6].copy_from_slice(&ASEPRITE_MAGIC.to_le_bytes());
        file[6..8].copy_from_slice(&1_u16.to_le_bytes());
        file[8..10].copy_from_slice(&8_u16.to_le_bytes());
        file[10..12].copy_from_slice(&8_u16.to_le_bytes());
        file[12..14].copy_from_slice(&32_u16.to_le_bytes());
        file[14..18].copy_from_slice(&1_u32.to_le_bytes());
        file.extend_from_slice(&frame);
        file
    }

    #[test]
    fn parallel_mixed_batch_and_second_batch_100_percent_cache_hit() {
        let dir = TempDir::new("mixed_batch");
        let root = dir.path();

        let paths = vec![
            "sprites/hero.aseprite".to_owned(),
            "textures/wall_albedo.png".to_owned(),
            "textures/wall_normal.png".to_owned(),
            "audio/click.wav".to_owned(),
        ];

        atomic_write_bytes(&root.join(&paths[0]), &make_tiny_aseprite()).unwrap();
        atomic_write_bytes(
            &root.join(&paths[1]),
            &make_png(16, 16, [200, 100, 50, 255]),
        )
        .unwrap();
        atomic_write_bytes(
            &root.join(&paths[2]),
            &make_png(16, 16, [128, 128, 255, 255]),
        )
        .unwrap();
        atomic_write_bytes(&root.join(&paths[3]), &make_wav(48_000, 2_400)).unwrap();

        let published = Arc::new(Mutex::new(Vec::<String>::new()));
        let pub_clone = Arc::clone(&published);
        let pipeline = AssetPipeline::open(root)
            .unwrap()
            .with_publish_hook(Arc::new(move |m| {
                pub_clone.lock().unwrap().push(m.asset_id.clone());
            }));

        // 1st batch: all 4 freshly cooked
        let batch1 = pipeline
            .ingest_batch_detailed(&paths, &IngestOptions::default())
            .unwrap();
        assert_eq!(batch1.outcomes.len(), 4);
        assert_eq!(batch1.cache_hits, 0);
        assert_eq!(batch1.cooked_count, 4);
        assert_eq!(batch1.background_upgrades_scheduled, 0);
        assert_eq!(published.lock().unwrap().len(), 4);

        // Verify AssetCatalog::load_from_project_root discovers all 4 committed manifests!
        let catalog = AssetCatalog::load_from_project_root(root).unwrap();
        assert_eq!(catalog.len(), 4);
        for p in &paths {
            assert!(catalog.get(p).is_some(), "catalog missing '{p}'");
        }

        // 2nd batch: 100% cache hit, ZERO cooking!
        let batch2 = pipeline
            .ingest_batch_detailed(&paths, &IngestOptions::default())
            .unwrap();
        assert_eq!(batch2.outcomes.len(), 4);
        assert_eq!(batch2.cache_hits, 4);
        assert_eq!(batch2.cooked_count, 0);
        assert_eq!(published.lock().unwrap().len(), 4);
    }

    #[test]
    fn fast_preview_background_upgrade_fires_publish_hook_with_final_quality() {
        let dir = TempDir::new("fast_preview_upgrade");
        let root = dir.path();
        let tex_rel = "textures/tile_albedo.png";
        atomic_write_bytes(&root.join(tex_rel), &make_png(32, 32, [40, 120, 220, 255])).unwrap();

        let published = Arc::new(Mutex::new(Vec::<(String, CookQuality, String)>::new()));
        let pub_clone = Arc::clone(&published);
        let pipeline = AssetPipeline::open(root)
            .unwrap()
            .with_publish_hook(Arc::new(move |m| {
                let supercomp = m
                    .texture
                    .as_ref()
                    .map(|t| t.supercompression.clone())
                    .unwrap_or_default();
                pub_clone
                    .lock()
                    .unwrap()
                    .push((m.asset_id.clone(), m.cook_quality, supercomp));
            }));

        let preview_opts = IngestOptions {
            fast_preview: true,
            ..IngestOptions::default()
        };

        let outcome = pipeline
            .ingest_asset_detailed(tex_rel, &preview_opts)
            .unwrap();
        assert!(!outcome.cache_hit);
        assert!(outcome.background_upgrade_scheduled);
        assert_eq!(outcome.manifest.cook_quality, CookQuality::Preview);
        assert_eq!(
            outcome.manifest.texture.as_ref().unwrap().supercompression,
            "none"
        );
        let preview_ktx =
            std::fs::read(root.join(&outcome.manifest.cooked_artifacts["texture"])).unwrap();
        assert_eq!(
            Ktx2HeaderSummary::parse_bytes(&preview_ktx)
                .unwrap()
                .supercompression_scheme,
            KTX2_SUPERCOMPRESSION_NONE
        );

        // Wait deterministically for background upgrade to finish.
        pipeline.wait_background_jobs();
        assert_eq!(pipeline.pending_background_jobs(), 0);

        let events = published.lock().unwrap().clone();
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0],
            (tex_rel.to_owned(), CookQuality::Preview, "none".to_owned())
        );
        assert_eq!(
            events[1],
            (tex_rel.to_owned(), CookQuality::Final, "zstd".to_owned())
        );

        // A subsequent `fast_preview: false` call MUST hit the upgraded Final cache entry!
        let hit_final = pipeline
            .ingest_asset_detailed(tex_rel, &IngestOptions::default())
            .unwrap();
        assert!(hit_final.cache_hit);
        assert_eq!(hit_final.manifest.cook_quality, CookQuality::Final);
        let final_ktx =
            std::fs::read(root.join(&hit_final.manifest.cooked_artifacts["texture"])).unwrap();
        assert_eq!(
            Ktx2HeaderSummary::parse_bytes(&final_ktx)
                .unwrap()
                .supercompression_scheme,
            KTX2_SUPERCOMPRESSION_ZSTD
        );
    }

    #[test]
    fn generation_fence_aborts_v1_background_upgrade_when_v2_is_ingested() {
        let dir = TempDir::new("generation_fence");
        let root = dir.path();
        let tex_rel = "textures/dynamic_prop.png";
        let tex_abs = root.join(tex_rel);

        // Write v1 bytes
        atomic_write_bytes(&tex_abs, &make_png(16, 16, [255, 0, 0, 255])).unwrap();

        let published = Arc::new(Mutex::new(Vec::<(String, CookQuality)>::new()));
        let pub_clone = Arc::clone(&published);
        let pipeline = AssetPipeline::open(root)
            .unwrap()
            .with_publish_hook(Arc::new(move |m| {
                pub_clone
                    .lock()
                    .unwrap()
                    .push((m.content_hash.clone(), m.cook_quality));
            }));

        // Deterministically pause v1 background upgrade right before its commit fence so v2 is
        // guaranteed to be ingested while v1's upgrade is in-flight!
        let entered_v1_bg = Arc::new(Barrier::new(2));
        let release_v1_bg = Arc::new(Barrier::new(2));
        {
            let b_enter = Arc::clone(&entered_v1_bg);
            let b_release = Arc::clone(&release_v1_bg);
            *pipeline.state.bg_before_commit_hook.lock().unwrap() =
                Some(Arc::new(move |_asset, generation| {
                    if generation == 1 {
                        b_enter.wait();
                        b_release.wait();
                    }
                }));
        }

        let preview_opts = IngestOptions {
            fast_preview: true,
            ..IngestOptions::default()
        };

        // 1. Ingest v1 in fast_preview mode -> generation 1, spawns v1 background upgrade.
        let v1_out = pipeline
            .ingest_asset_detailed(tex_rel, &preview_opts)
            .unwrap();
        assert_eq!(v1_out.generation, 1);
        assert!(v1_out.background_upgrade_scheduled);
        let v1_hash = v1_out.manifest.content_hash.clone();

        // Wait until v1 background upgrade has finished cooking and reached the pre-commit fence.
        entered_v1_bg.wait();

        // 2. Mutate file on disk to v2 and ingest v2 in Final mode -> generation 2!
        atomic_write_bytes(&tex_abs, &make_png(16, 16, [0, 255, 0, 255])).unwrap();
        let v2_out = pipeline
            .ingest_asset_detailed(tex_rel, &IngestOptions::default())
            .unwrap();
        assert_eq!(v2_out.generation, 2);
        assert_eq!(v2_out.manifest.cook_quality, CookQuality::Final);
        let v2_hash = v2_out.manifest.content_hash.clone();
        assert_ne!(v1_hash, v2_hash);

        // 3. Release v1 background upgrade -> generation fence MUST abort cleanly!
        release_v1_bg.wait();
        pipeline.wait_background_jobs();

        // Verify v1's Final manifest was NEVER published and NEVER overwrote disk!
        let events = published.lock().unwrap().clone();
        assert_eq!(
            events,
            vec![
                (v1_hash.clone(), CookQuality::Preview),
                (v2_hash.clone(), CookQuality::Final),
            ],
            "v1 background Final upgrade must NOT publish after v2 superseded generation 1"
        );

        // Verify on-disk manifest still belongs to v2!
        let disk_manifest_text =
            std::fs::read_to_string(pipeline.manifest_path(tex_rel).unwrap()).unwrap();
        let disk_manifest: AssetManifest = serde_json::from_str(&disk_manifest_text).unwrap();
        assert_eq!(disk_manifest.content_hash, v2_hash);
        assert_eq!(disk_manifest.cook_quality, CookQuality::Final);

        // Verify v1's final cooked directory was NEVER written to disk!
        let v1_short = &v1_hash.strip_prefix("b3_").unwrap()[..16];
        let v1_final_dir = root.join(".tethys/cooked").join(v1_short).join("final");
        assert!(
            !v1_final_dir.exists(),
            "aborted v1 background upgrade must not write final artifacts to disk"
        );
    }
}
