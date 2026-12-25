//! Memory-bounded parallel `rayon` `asset.ingest` pipeline with per-asset monotonic generation
//! fencing, background `fast_preview` -> `Final` upgrades, and atomic catalog publication hooks.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use rayon::prelude::*;

use crate::cache::{
    AssetCache, CachedAssetRecord, atomic_write_bytes, blake3_bytes_tag,
    compute_composite_cache_key,
};
use crate::cooked::MAX_COOKED_BYTES;
use crate::error::{AssetError, AssetResult};
use crate::ingest::aseprite::{ingest_aseprite, peek_aseprite_heavy};
use crate::ingest::audio::ingest_audio;
use crate::ingest::gltf::ingest_gltf;
use crate::ingest::texture::{ingest_texture, peek_texture_dimensions};
use crate::ingest::{IngestContext, IngestFormatResult, SourceAssetFormat};
use crate::manifest::{AssetManifest, CookQuality};
use crate::options::{INGEST_PIPELINE_VERSION, IngestOptions, normalize_and_validate_asset_path};

/// Default maximum number of concurrent memory-heavy ingestion tasks (`.glb`/`.gltf` VHACD,
/// `>= 2048px` textures/sprites, or `> 4 MiB` audio files) permitted simultaneously.
pub const DEFAULT_MAX_HEAVY_CONCURRENCY: usize = 2;

/// Default fixed worker thread count for the bounded background `fast_preview` upgrade pool.
pub const DEFAULT_BACKGROUND_POOL_THREADS: usize = 2;

/// Minimum width or height in pixels (`2048`) at which a texture is classified as memory-heavy.
pub const HEAVY_TEXTURE_DIM_THRESHOLD: u32 = 2048;

/// Source byte threshold (`4 MiB`) above which an audio file is classified as memory-heavy.
pub const HEAVY_AUDIO_BYTES_THRESHOLD: usize = 4 * 1024 * 1024;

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
    /// `true` when a generation-fenced background `Preview -> Final` upgrade was queued.
    pub background_upgrade_scheduled: bool,
    /// Monotonic per-asset ingestion generation observed/assigned for this operation.
    pub generation: u64,
    /// `true` when this operation remained the latest generation for the asset (committed
    /// `.manifest.json` and fired `CatalogPublishHook`, or satisfied a non-superseded cache hit);
    /// `false` when a newer foreground ingest superseded this cook mid-flight (content- and
    /// tier-addressed cooked artifacts and cache record are still persisted atomically so
    /// `manifest.cooked_artifacts` always exist on disk, while `.manifest.json` overwrite and
    /// `CatalogPublishHook` publication were suppressed).
    pub committed_as_latest: bool,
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
type BeforeCommitTestHook = Arc<dyn Fn(&str, u64) + Send + Sync>;

#[derive(Default)]
struct GenerationTracker {
    generations: BTreeMap<String, u64>,
    in_flight_upgrades: BTreeSet<(String, u64)>,
}

struct BackgroundJobTracker {
    pending_atomic: AtomicUsize,
    pending_lock: Mutex<usize>,
    idle_cvar: Condvar,
}

impl BackgroundJobTracker {
    fn new() -> Self {
        Self {
            pending_atomic: AtomicUsize::new(0),
            pending_lock: Mutex::new(0),
            idle_cvar: Condvar::new(),
        }
    }

    #[inline]
    fn pending(&self) -> usize {
        self.pending_atomic.load(Ordering::Acquire)
    }

    fn increment(&self) {
        let mut count = self
            .pending_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *count += 1;
        self.pending_atomic.store(*count, Ordering::Release);
    }

    fn decrement(&self) {
        let mut count = self
            .pending_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *count = count.saturating_sub(1);
        self.pending_atomic.store(*count, Ordering::Release);
        if *count == 0 {
            self.idle_cvar.notify_all();
        }
    }

    fn wait_until_idle(&self) {
        let mut count = self
            .pending_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while *count > 0 {
            count = self
                .idle_cvar
                .wait(count)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

struct PipelineState {
    project_root: PathBuf,
    cache: AssetCache,
    /// Per-asset monotonic generation counter and in-flight upgrade deduplication set.
    /// Never held across CPU or disk work.
    tracker: Mutex<GenerationTracker>,
    /// Short critical-section lock serializing atomic commit check + disk/cache writes per
    /// pipeline. Always released BEFORE invoking `publish_hook` so re-entrant hooks cannot
    /// deadlock.
    commit_lock: Mutex<()>,
    heavy_sem: HeavyJobSemaphore,
    publish_hook: Mutex<Option<CatalogPublishHook>>,
    bg_jobs: BackgroundJobTracker,
    #[cfg(test)]
    bg_before_commit_hook: Mutex<Option<BeforeCommitTestHook>>,
    #[cfg(test)]
    fg_before_commit_hook: Mutex<Option<BeforeCommitTestHook>>,
}

impl PipelineState {
    fn bump_generation(&self, norm_rel: &str) -> u64 {
        let mut guard = self
            .tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.generations.entry(norm_rel.to_owned()).or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }

    fn current_generation(&self, norm_rel: &str) -> u64 {
        let guard = self
            .tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.generations.get(norm_rel).copied().unwrap_or(0)
    }

    /// Atomically verifies `norm_rel`'s generation still equals `expected_generation` AND claims
    /// the `(norm_rel, expected_generation)` slot in `in_flight_upgrades` so repeated calls never
    /// enqueue duplicate background upgrades.
    fn try_claim_background_upgrade(&self, norm_rel: &str, expected_generation: u64) -> bool {
        let mut guard = self
            .tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let current = guard.generations.get(norm_rel).copied().unwrap_or(0);
        if current != expected_generation {
            return false;
        }
        guard
            .in_flight_upgrades
            .insert((norm_rel.to_owned(), expected_generation))
    }

    fn release_background_upgrade(&self, norm_rel: &str, job_generation: u64) {
        let mut guard = self
            .tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .in_flight_upgrades
            .remove(&(norm_rel.to_owned(), job_generation));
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

struct ActiveBgJobGuard {
    state: Arc<PipelineState>,
    norm_rel: String,
    generation: u64,
}

impl Drop for ActiveBgJobGuard {
    fn drop(&mut self) {
        // Release deduplication slot BEFORE notifying `wait_background_jobs()` waiters.
        self.state
            .release_background_upgrade(&self.norm_rel, self.generation);
        self.state.bg_jobs.decrement();
    }
}

/// High-level parallel `rayon`-backed asset ingestion coordinator with two-tier BLAKE3 caching,
/// memory-bounded heavy concurrency, generation-fenced background `fast_preview` upgrades on a
/// fixed-size bounded pool, and atomic catalog publication callbacks.
pub struct AssetPipeline {
    state: Arc<PipelineState>,
    bg_pool: rayon::ThreadPool,
}

impl core::fmt::Debug for AssetPipeline {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AssetPipeline")
            .field("project_root", &self.state.project_root)
            .field("cache", &self.state.cache)
            .field("pending_background_jobs", &self.state.bg_jobs.pending())
            .finish()
    }
}

impl Drop for AssetPipeline {
    fn drop(&mut self) {
        self.wait_background_jobs();
    }
}

impl AssetPipeline {
    /// Opens an [`AssetPipeline`] rooted at `project_root` with default heavy concurrency (`2`)
    /// and a fixed-size bounded background upgrade pool (`2` worker threads).
    pub fn open(project_root: impl Into<PathBuf>) -> AssetResult<Self> {
        let project_root = project_root.into();
        let cache = AssetCache::open(project_root.clone())?;
        let bg_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(DEFAULT_BACKGROUND_POOL_THREADS)
            .thread_name(|i| format!("tethys-asset-bg-{i}"))
            .build()
            .map_err(|err| AssetError::io("background_upgrade_pool", err))?;

        Ok(Self {
            state: Arc::new(PipelineState {
                project_root,
                cache,
                tracker: Mutex::new(GenerationTracker::default()),
                commit_lock: Mutex::new(()),
                heavy_sem: HeavyJobSemaphore::new(DEFAULT_MAX_HEAVY_CONCURRENCY),
                publish_hook: Mutex::new(None),
                bg_jobs: BackgroundJobTracker::new(),
                #[cfg(test)]
                bg_before_commit_hook: Mutex::new(None),
                #[cfg(test)]
                fg_before_commit_hook: Mutex::new(None),
            }),
            bg_pool,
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

    /// Returns the number of currently queued or active background `fast_preview` upgrade jobs.
    #[inline]
    pub fn pending_background_jobs(&self) -> usize {
        self.state.bg_jobs.pending()
    }

    /// Blocks until all queued and active background `fast_preview` upgrade jobs have completed
    /// cleanly.
    pub fn wait_background_jobs(&self) {
        self.state.bg_jobs.wait_until_idle();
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
        self.execute_single_asset(&norm_rel, options)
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

        // Normalize and validate ALL batch paths BEFORE bumping any generation or starting work!
        let mut norm_paths: Vec<String> = Vec::with_capacity(rel_asset_paths.len());
        for raw_path in rel_asset_paths {
            norm_paths.push(normalize_and_validate_asset_path(raw_path)?);
        }

        let outcomes: Vec<IngestAssetOutcome> = norm_paths
            .into_par_iter()
            .map(|norm_rel| self.execute_single_asset(&norm_rel, options))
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
    ) -> AssetResult<IngestAssetOutcome> {
        let source_abs = self.state.project_root.join(norm_rel);
        let merged_options = call_options.resolve_with_sidecar_on_disk(&source_abs)?;
        let require_final = !merged_options.fast_preview;

        // 1. Fast cache path (zero cooking on hit; does NOT bump generation so in-flight
        //    background upgrades are never cancelled by cache hits!).
        //    `fast_preview: false` NEVER accepts Preview; `fast_preview: true` prefers Final when
        //    already cached, and if only Preview is cached schedules a deduplicated upgrade.
        let gen_before_lookup = self.state.current_generation(norm_rel);
        if let Some(record) =
            self.state
                .cache
                .lookup_fast(norm_rel, &merged_options, require_final)?
        {
            let mut background_upgrade_scheduled = false;
            if merged_options.fast_preview && record.cook_quality == CookQuality::Preview {
                background_upgrade_scheduled = self.try_schedule_background_upgrade(
                    norm_rel,
                    merged_options,
                    record.source_bytes_hash,
                    gen_before_lookup,
                );
            }
            let committed_as_latest = self.state.current_generation(norm_rel) == gen_before_lookup;
            return Ok(IngestAssetOutcome {
                manifest: record.manifest,
                cache_hit: true,
                background_upgrade_scheduled,
                generation: gen_before_lookup,
                committed_as_latest,
            });
        }

        // 2. Cache miss -> validate format & read raw source bytes BEFORE bumping generation.
        let format = SourceAssetFormat::from_asset_path(norm_rel)?;
        let raw_bytes = read_source_file_bounded(&source_abs, norm_rel)?;
        let source_bytes_hash = blake3_bytes_tag(&raw_bytes);
        let content_hash = compute_composite_cache_key(&source_bytes_hash, &merged_options)?;

        // Only bump generation when a foreground call actually misses cache and cooks.
        let generation = self.state.bump_generation(norm_rel);

        let result = cook_format_bounded(
            &self.state,
            format,
            norm_rel,
            &content_hash,
            &merged_options,
            &raw_bytes,
        )?;

        #[cfg(test)]
        {
            let hook = self
                .state
                .fg_before_commit_hook
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if let Some(cb) = hook {
                cb(norm_rel, generation);
            }
        }

        // 3. Persist cooked artifacts & cache record atomically. If this generation is still
        //    latest, also update `.manifest.json` and invoke `CatalogPublishHook` (AFTER releasing
        //    `commit_lock`). If superseded mid-cook, cooked artifacts & cache record are still
        //    written so the returned outcome never points to missing files, while `.manifest.json`
        //    and `CatalogPublishHook` are suppressed.
        let committed_as_latest = commit_foreground(
            &self.state,
            norm_rel,
            &source_bytes_hash,
            &merged_options,
            &result,
            generation,
        )?;

        // 4. Generation-fenced, deduplicated background `fast_preview` -> `Final` upgrade on the
        //    bounded background pool (scheduled AFTER Preview publish hook completes so hook
        //    observers see `[Preview, Final]` in causal order).
        let mut background_upgrade_scheduled = false;
        if committed_as_latest
            && merged_options.fast_preview
            && result.manifest.cook_quality == CookQuality::Preview
        {
            background_upgrade_scheduled = self.try_schedule_background_upgrade(
                norm_rel,
                merged_options,
                source_bytes_hash,
                generation,
            );
        }

        Ok(IngestAssetOutcome {
            manifest: result.manifest,
            cache_hit: false,
            background_upgrade_scheduled,
            generation,
            committed_as_latest,
        })
    }

    fn try_schedule_background_upgrade(
        &self,
        norm_rel: &str,
        preview_options: IngestOptions,
        expected_source_hash: String,
        generation: u64,
    ) -> bool {
        if !self
            .state
            .try_claim_background_upgrade(norm_rel, generation)
        {
            return false;
        }

        self.state.bg_jobs.increment();
        let state = Arc::clone(&self.state);
        let norm_rel_owned = norm_rel.to_owned();

        self.bg_pool.spawn(move || {
            let _guard = ActiveBgJobGuard {
                state: Arc::clone(&state),
                norm_rel: norm_rel_owned.clone(),
                generation,
            };

            // Early generation fence before doing any work.
            if state.current_generation(&norm_rel_owned) != generation {
                return;
            }

            let mut final_options = preview_options;
            final_options.fast_preview = false;

            let source_abs = state.project_root.join(&norm_rel_owned);
            let Ok(format) = SourceAssetFormat::from_asset_path(&norm_rel_owned) else {
                return;
            };
            let Ok(raw_bytes) = read_source_file_bounded(&source_abs, &norm_rel_owned) else {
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
                &norm_rel_owned,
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
                    cb(&norm_rel_owned, generation);
                }
            }

            // STRICT GENERATION FENCE BEFORE TOUCHING DISK OR CATALOG:
            // If a newer generation was queued or committed while this upgrade was cooking,
            // abort cleanly without writing cooked files, manifest, cache, or firing the hook!
            let _ = commit_background_if_current_generation(
                &state,
                &norm_rel_owned,
                &current_source_hash,
                &final_options,
                &final_result,
                generation,
            );
        });

        true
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
        SourceAssetFormat::Audio => raw_bytes.len() > HEAVY_AUDIO_BYTES_THRESHOLD,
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

/// Atomically persists a **foreground** cook's content- and tier-addressed cooked artifacts and
/// cache record.
///
/// - When `norm_rel`'s current generation still equals `expected_generation`: also writes
///   `.tethys/manifests/<asset>.manifest.json`, releases `commit_lock`, invokes
///   [`CatalogPublishHook`], and returns `Ok(true)`.
/// - When a newer generation superseded `expected_generation` mid-cook: STILL persists the
///   content- and tier-addressed cooked artifacts and cache record so the returned
///   [`IngestAssetOutcome`] never points to non-existent files, suppresses overwriting
///   `.manifest.json` and firing [`CatalogPublishHook`], and returns `Ok(false)`.
fn commit_foreground(
    state: &PipelineState,
    norm_rel: &str,
    source_bytes_hash: &str,
    effective_options: &IngestOptions,
    result: &IngestFormatResult,
    expected_generation: u64,
) -> AssetResult<bool> {
    result.manifest.validate()?;

    let committed_as_latest = {
        let _commit_guard = state
            .commit_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // Always persist content- and tier-addressed cooked artifacts atomically so the returned
        // foreground `IngestAssetOutcome` never points to missing files on disk.
        persist_cooked_artifacts(&state.project_root, result)?;

        let is_latest = state.current_generation(norm_rel) == expected_generation;
        if is_latest {
            let manifest_path = state.manifest_path_for_norm(norm_rel);
            let manifest_json = result.manifest.to_pretty_canonical_json()?;
            atomic_write_bytes(&manifest_path, manifest_json.as_bytes())?;
        }
        store_cache_record_safe(
            state,
            norm_rel,
            source_bytes_hash,
            effective_options,
            result,
            is_latest,
        )?;
        is_latest
    };

    // Always invoke CatalogPublishHook AFTER releasing `commit_lock` so re-entrant hooks cannot
    // deadlock!
    if committed_as_latest {
        state.invoke_publish_hook(&result.manifest);
    }
    Ok(committed_as_latest)
}

/// Atomically persists a **background** `fast_preview` upgrade's cooked artifacts,
/// `.manifest.json`, cache record, and invokes [`CatalogPublishHook`] **if and only if**
/// `norm_rel`'s current generation still equals `expected_generation`.
///
/// Returns `Ok(true)` when committed, or `Ok(false)` when aborted cleanly because a newer
/// generation superseded `expected_generation` (touching zero files, cache entries, or hooks).
fn commit_background_if_current_generation(
    state: &PipelineState,
    norm_rel: &str,
    source_bytes_hash: &str,
    effective_options: &IngestOptions,
    result: &IngestFormatResult,
    expected_generation: u64,
) -> AssetResult<bool> {
    result.manifest.validate()?;

    let committed = {
        let _commit_guard = state
            .commit_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // Strict generation fence BEFORE writing ANY file or touching cache/catalog!
        if state.current_generation(norm_rel) != expected_generation {
            return Ok(false);
        }

        persist_cooked_artifacts(&state.project_root, result)?;

        let manifest_path = state.manifest_path_for_norm(norm_rel);
        let manifest_json = result.manifest.to_pretty_canonical_json()?;
        atomic_write_bytes(&manifest_path, manifest_json.as_bytes())?;

        store_cache_record_safe(
            state,
            norm_rel,
            source_bytes_hash,
            effective_options,
            result,
            true,
        )?;
        true
    };

    // Always invoke CatalogPublishHook AFTER releasing `commit_lock` so re-entrant hooks cannot
    // deadlock!
    if committed {
        state.invoke_publish_hook(&result.manifest);
    }
    Ok(committed)
}

fn store_cache_record_safe(
    state: &PipelineState,
    norm_rel: &str,
    source_bytes_hash: &str,
    effective_options: &IngestOptions,
    result: &IngestFormatResult,
    update_stat_index: bool,
) -> AssetResult<()> {
    if update_stat_index {
        let disk_matches = state
            .cache
            .compute_lookup_key_for_asset(norm_rel, effective_options)
            .is_ok_and(|(disk_src_hash, _, disk_key)| {
                disk_src_hash == source_bytes_hash && disk_key == result.manifest.content_hash
            });
        if disk_matches {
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
            return Ok(());
        }
    }

    // Content- and tier-addressed direct cache write using the exact cooked `content_hash` and
    // `source_bytes_hash` so a superseded cook never overwrites a newer version's cache key or
    // `stat-index.json` entry. Skip direct write when external dependencies exist because on-disk
    // dependency files may no longer match the superseded cook.
    if !result.dependency_paths.is_empty() {
        return Ok(());
    }

    let record = CachedAssetRecord {
        composite_key: result.manifest.content_hash.clone(),
        source_bytes_hash: source_bytes_hash.to_owned(),
        cook_quality: result.manifest.cook_quality,
        pipeline_version: INGEST_PIPELINE_VERSION.to_owned(),
        manifest: result.manifest.clone(),
        dependency_hashes: BTreeMap::new(),
    };
    let tier_suffix = result.manifest.cook_quality.as_str();
    let record_path = state
        .cache
        .cache_dir()
        .join(format!("{}.{}.json", record.composite_key, tier_suffix));
    let bytes = serde_json::to_vec_pretty(&record)
        .map_err(|err| AssetError::cache_corrupt(None, err.to_string()))?;
    atomic_write_bytes(&record_path, &bytes)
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
    if let Some(ref sdf) = arts.sdf {
        sdf.write_to_file(&resolve_role("sdf")?)?;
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

    #[test]
    fn repeated_fast_preview_cache_hit_and_invalid_batch_preserve_upgrade_and_reopen_upgrades() {
        let dir = TempDir::new("cache_hit_upgrade");
        let root = dir.path();
        let tex_rel = "textures/repeated_preview.png";
        atomic_write_bytes(&root.join(tex_rel), &make_png(16, 16, [20, 180, 90, 255])).unwrap();

        let published = Arc::new(Mutex::new(Vec::<CookQuality>::new()));
        let pub_clone = Arc::clone(&published);
        let pipeline = AssetPipeline::open(root)
            .unwrap()
            .with_publish_hook(Arc::new(move |m| {
                pub_clone.lock().unwrap().push(m.cook_quality);
            }));

        // Pause gen-1 background upgrade before commit so we can test cache hits + invalid batch
        // while the upgrade is in-flight.
        let entered_bg = Arc::new(Barrier::new(2));
        let release_bg = Arc::new(Barrier::new(2));
        {
            let b_enter = Arc::clone(&entered_bg);
            let b_release = Arc::clone(&release_bg);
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

        // 1. Initial miss -> generation 1, schedules background upgrade.
        let first = pipeline
            .ingest_asset_detailed(tex_rel, &preview_opts)
            .unwrap();
        assert!(!first.cache_hit);
        assert!(first.background_upgrade_scheduled);
        assert!(first.committed_as_latest);
        assert_eq!(first.generation, 1);
        assert_eq!(first.manifest.cook_quality, CookQuality::Preview);

        entered_bg.wait();

        // 2. Repeated `fast_preview: true` cache hit while upgrade is in-flight:
        //    - MUST NOT bump generation (still 1)
        //    - MUST deduplicate (does not schedule a 2nd upgrade)
        let second = pipeline
            .ingest_asset_detailed(tex_rel, &preview_opts)
            .unwrap();
        assert!(second.cache_hit);
        assert!(!second.background_upgrade_scheduled);
        assert!(second.committed_as_latest);
        assert_eq!(second.generation, 1);
        assert_eq!(pipeline.current_generation(tex_rel), 1);

        // 3. Batch containing `tex_rel` + an invalid traversal path MUST fail validation BEFORE
        //    bumping any generation (generation stays 1).
        let bad_batch = pipeline
            .ingest_batch_detailed(
                &[tex_rel.to_owned(), "../escape.png".to_owned()],
                &IngestOptions::default(),
            )
            .unwrap_err();
        assert_eq!(bad_batch.code(), "ERR_ASSET_INVALID_PATH");
        assert_eq!(pipeline.current_generation(tex_rel), 1);

        // 4. Release background upgrade -> MUST still commit Final and fire CatalogPublishHook!
        release_bg.wait();
        pipeline.wait_background_jobs();
        assert_eq!(
            *published.lock().unwrap(),
            vec![CookQuality::Preview, CookQuality::Final]
        );

        // 5. Reopened pipeline with ONLY a cached Preview entry (simulate prior session before
        //    Final existed by removing the Final cache record): `fast_preview: true` cache hit
        //    MUST schedule a deduplicated background upgrade and fire CatalogPublishHook with
        //    CookQuality::Final!
        let final_cache_file = root
            .join(".tethys/cache")
            .join(format!("{}.final.json", first.manifest.content_hash));
        std::fs::remove_file(&final_cache_file).unwrap();

        let published2 = Arc::new(Mutex::new(Vec::<CookQuality>::new()));
        let pub2_clone = Arc::clone(&published2);
        let reopened = AssetPipeline::open(root)
            .unwrap()
            .with_publish_hook(Arc::new(move |m| {
                pub2_clone.lock().unwrap().push(m.cook_quality);
            }));

        let enter_reopen = Arc::new(Barrier::new(2));
        let release_reopen = Arc::new(Barrier::new(2));
        {
            let b_enter = Arc::clone(&enter_reopen);
            let b_release = Arc::clone(&release_reopen);
            *reopened.state.bg_before_commit_hook.lock().unwrap() =
                Some(Arc::new(move |_asset, generation| {
                    if generation == 0 {
                        b_enter.wait();
                        b_release.wait();
                    }
                }));
        }

        let hit_reopen_1 = reopened
            .ingest_asset_detailed(tex_rel, &preview_opts)
            .unwrap();
        assert!(hit_reopen_1.cache_hit);
        assert!(hit_reopen_1.background_upgrade_scheduled);
        assert_eq!(hit_reopen_1.generation, 0);
        assert_eq!(hit_reopen_1.manifest.cook_quality, CookQuality::Preview);

        enter_reopen.wait();

        // Repeated hit on reopened pipeline while gen-0 upgrade is in-flight is deduplicated!
        let hit_reopen_2 = reopened
            .ingest_asset_detailed(tex_rel, &preview_opts)
            .unwrap();
        assert!(hit_reopen_2.cache_hit);
        assert!(!hit_reopen_2.background_upgrade_scheduled);
        assert_eq!(hit_reopen_2.generation, 0);

        release_reopen.wait();
        reopened.wait_background_jobs();
        assert_eq!(*published2.lock().unwrap(), vec![CookQuality::Final]);
    }

    #[test]
    fn bounded_background_pool_upgrades_many_assets_and_classifies_heavy_audio() {
        let dir = TempDir::new("bounded_bg_pool");
        let root = dir.path();

        let mut paths = Vec::new();
        for i in 0..6u8 {
            let rel = format!("textures/tile_{i}.png");
            atomic_write_bytes(&root.join(&rel), &make_png(16, 16, [i * 30, 100, 200, 255]))
                .unwrap();
            paths.push(rel);
        }

        let final_count = Arc::new(AtomicUsize::new(0));
        let fc_clone = Arc::clone(&final_count);
        let pipeline = AssetPipeline::open(root)
            .unwrap()
            .with_publish_hook(Arc::new(move |m| {
                if m.cook_quality == CookQuality::Final {
                    fc_clone.fetch_add(1, Ordering::AcqRel);
                }
            }));

        let preview_opts = IngestOptions {
            fast_preview: true,
            ..IngestOptions::default()
        };
        let batch = pipeline
            .ingest_batch_detailed(&paths, &preview_opts)
            .unwrap();
        assert_eq!(batch.cooked_count, 6);
        assert_eq!(batch.background_upgrades_scheduled, 6);

        pipeline.wait_background_jobs();
        assert_eq!(pipeline.pending_background_jobs(), 0);
        assert_eq!(final_count.load(Ordering::Acquire), 6);

        // Verify heavy-audio classification (> 4 MiB acquires heavy permit).
        let small_audio = vec![0u8; HEAVY_AUDIO_BYTES_THRESHOLD];
        let large_audio = vec![0u8; HEAVY_AUDIO_BYTES_THRESHOLD + 1];
        assert!(!is_heavy_asset(SourceAssetFormat::Audio, &small_audio));
        assert!(is_heavy_asset(SourceAssetFormat::Audio, &large_audio));
    }

    #[test]
    fn superseded_foreground_final_cook_persists_artifacts_without_clobbering_latest_or_hook() {
        let dir = TempDir::new("superseded_fg");
        let root = dir.path();
        let tex_rel = "textures/race_fg.png";
        let tex_abs = root.join(tex_rel);

        atomic_write_bytes(&tex_abs, &make_png(16, 16, [255, 0, 0, 255])).unwrap();

        let published = Arc::new(Mutex::new(Vec::<(String, CookQuality)>::new()));
        let pub_clone = Arc::clone(&published);
        let pipeline = Arc::new(
            AssetPipeline::open(root)
                .unwrap()
                .with_publish_hook(Arc::new(move |m| {
                    pub_clone
                        .lock()
                        .unwrap()
                        .push((m.content_hash.clone(), m.cook_quality));
                })),
        );

        let entered_v1_fg = Arc::new(Barrier::new(2));
        let release_v1_fg = Arc::new(Barrier::new(2));
        {
            let b_enter = Arc::clone(&entered_v1_fg);
            let b_release = Arc::clone(&release_v1_fg);
            *pipeline.state.fg_before_commit_hook.lock().unwrap() =
                Some(Arc::new(move |_asset, generation| {
                    if generation == 1 {
                        b_enter.wait();
                        b_release.wait();
                    }
                }));
        }

        // 1. Start v1 foreground Final cook on a worker thread (gets generation 1).
        let p_v1 = Arc::clone(&pipeline);
        let rel_v1 = tex_rel.to_owned();
        let v1_handle = std::thread::spawn(move || {
            p_v1.ingest_asset_detailed(&rel_v1, &IngestOptions::default())
                .unwrap()
        });

        // Wait until v1 has finished cooking Final and paused right before commit.
        entered_v1_fg.wait();

        // 2. Mutate file to v2 and commit v2 Final on the main thread (gets generation 2).
        atomic_write_bytes(&tex_abs, &make_png(16, 16, [0, 0, 255, 255])).unwrap();
        let v2_out = pipeline
            .ingest_asset_detailed(tex_rel, &IngestOptions::default())
            .unwrap();
        assert_eq!(v2_out.generation, 2);
        assert!(v2_out.committed_as_latest);
        assert_eq!(v2_out.manifest.cook_quality, CookQuality::Final);
        let v2_hash = v2_out.manifest.content_hash.clone();

        // 3. Release superseded v1 foreground Final cook.
        release_v1_fg.wait();
        let v1_out = v1_handle.join().unwrap();
        assert_eq!(v1_out.generation, 1);
        assert!(!v1_out.cache_hit);
        assert!(!v1_out.committed_as_latest);
        assert_eq!(v1_out.manifest.cook_quality, CookQuality::Final);
        let v1_hash = v1_out.manifest.content_hash.clone();
        assert_ne!(v1_hash, v2_hash);

        // 4. Superseded v1's cooked artifacts MUST exist on disk and decode cleanly!
        for rel_art in v1_out.manifest.cooked_artifacts.values() {
            let art_bytes = std::fs::read(root.join(rel_art))
                .expect("superseded foreground outcome must have valid cooked artifact on disk");
            assert_eq!(
                Ktx2HeaderSummary::parse_bytes(&art_bytes)
                    .unwrap()
                    .supercompression_scheme,
                KTX2_SUPERCOMPRESSION_ZSTD
            );
        }
        // v1's content-addressed cache record MUST also exist on disk!
        let v1_cache_path = root
            .join(".tethys/cache")
            .join(format!("{v1_hash}.final.json"));
        assert!(
            v1_cache_path.is_file(),
            "superseded foreground cook must persist its own content-addressed cache record"
        );

        // 5. On-disk `.manifest.json` MUST still belong to v2 (never clobbered by v1)!
        let disk_manifest_text =
            std::fs::read_to_string(pipeline.manifest_path(tex_rel).unwrap()).unwrap();
        let disk_manifest: AssetManifest = serde_json::from_str(&disk_manifest_text).unwrap();
        assert_eq!(disk_manifest.content_hash, v2_hash);

        // 6. CatalogPublishHook MUST ONLY have fired for v2 (suppressed for superseded v1)!
        assert_eq!(
            *published.lock().unwrap(),
            vec![(v2_hash.clone(), CookQuality::Final)]
        );

        // 7. Subsequent lookup for v2 on disk still hits v2's unpoisoned Final cache!
        let v2_hit = pipeline
            .ingest_asset_detailed(tex_rel, &IngestOptions::default())
            .unwrap();
        assert!(v2_hit.cache_hit);
        assert_eq!(v2_hit.manifest.content_hash, v2_hash);
    }

    #[test]
    fn reentrant_catalog_publish_hook_does_not_deadlock() {
        let dir = TempDir::new("reentrant_hook");
        let root = dir.path();
        let tex_a = "textures/a.png";
        let tex_b = "textures/b.png";
        atomic_write_bytes(&root.join(tex_a), &make_png(8, 8, [10, 20, 30, 255])).unwrap();
        atomic_write_bytes(&root.join(tex_b), &make_png(8, 8, [40, 50, 60, 255])).unwrap();

        let pipeline = Arc::new(AssetPipeline::open(root).unwrap());
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));

        let p_weak = Arc::downgrade(&pipeline);
        let seen_clone = Arc::clone(&seen);
        {
            let mut hook_slot = pipeline.state.publish_hook.lock().unwrap();
            *hook_slot = Some(Arc::new(move |m| {
                seen_clone.lock().unwrap().push(m.asset_id.clone());
                if m.asset_id == tex_a
                    && let Some(p) = p_weak.upgrade()
                {
                    // Re-entrantly ingest `tex_b` from inside CatalogPublishHook!
                    // Must NOT deadlock because `commit_lock` was released prior to hook call.
                    p.ingest_asset(tex_b, &IngestOptions::default()).unwrap();
                }
            }));
        }

        pipeline
            .ingest_asset(tex_a, &IngestOptions::default())
            .unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            vec![tex_a.to_owned(), tex_b.to_owned()]
        );
    }

    fn make_unit_cube_glb() -> Vec<u8> {
        let positions: [[f32; 3]; 8] = [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];
        let indices: [u32; 36] = [
            4, 5, 6, 4, 6, 7, // +Z
            1, 0, 3, 1, 3, 2, // -Z
            5, 1, 2, 5, 2, 6, // +X
            0, 4, 7, 0, 7, 3, // -X
            7, 6, 2, 7, 2, 3, // +Y
            0, 1, 5, 0, 5, 4, // -Y
        ];

        let mut bin = Vec::new();
        for p in &positions {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let pos_len = bin.len();
        let idx_offset = bin.len();
        for i in &indices {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let idx_len = bin.len() - idx_offset;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json_doc = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": pos_len, "target": 34962 },
                { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_len, "target": 34963 }
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": positions.len(),
                    "type": "VEC3",
                    "min": [-0.5, -0.5, -0.5],
                    "max": [0.5, 0.5, 0.5]
                },
                {
                    "bufferView": 1,
                    "componentType": 5125,
                    "count": indices.len(),
                    "type": "SCALAR"
                }
            ],
            "materials": [{ "name": "crate_steel" }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0 },
                    "indices": 1,
                    "material": 0
                }]
            }],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        });
        let mut json_bytes = serde_json::to_vec(&json_doc).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);
        glb
    }

    #[test]
    fn fast_preview_glb_defers_sdf_to_background_final_upgrade_and_catalog_loads_tsdf() {
        let dir = TempDir::new("fast_preview_glb_sdf");
        let root = dir.path();
        let glb_rel = "props/unit_crate.glb";
        atomic_write_bytes(&root.join(glb_rel), &make_unit_cube_glb()).unwrap();

        let published = Arc::new(Mutex::new(Vec::<(CookQuality, Option<String>)>::new()));
        let pub_clone = Arc::clone(&published);
        let pipeline = AssetPipeline::open(root)
            .unwrap()
            .with_publish_hook(Arc::new(move |m| {
                pub_clone
                    .lock()
                    .unwrap()
                    .push((m.cook_quality, m.cooked_artifacts.get("sdf").cloned()));
            }));

        let preview_opts = IngestOptions {
            fast_preview: true,
            ..IngestOptions::default()
        };

        // 1. Immediate foreground Preview MUST skip SDF baking and omit `"sdf"`.
        let preview_out = pipeline
            .ingest_asset_detailed(glb_rel, &preview_opts)
            .unwrap();
        assert!(!preview_out.cache_hit);
        assert!(preview_out.background_upgrade_scheduled);
        assert_eq!(preview_out.manifest.cook_quality, CookQuality::Preview);
        assert!(
            !preview_out.manifest.cooked_artifacts.contains_key("sdf"),
            "Preview manifest must omit 'sdf' cooked_artifacts entry"
        );

        // 2. Wait for background Final upgrade to bake and persist `sdf.tsdf`.
        pipeline.wait_background_jobs();
        assert_eq!(pipeline.pending_background_jobs(), 0);

        let events = published.lock().unwrap().clone();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].0, CookQuality::Preview);
        assert!(events[0].1.is_none());
        assert_eq!(events[1].0, CookQuality::Final);
        let sdf_rel = events[1]
            .1
            .as_deref()
            .expect("Final background upgrade must populate cooked_artifacts['sdf']");
        assert!(sdf_rel.ends_with("/final/sdf.tsdf"));
        assert!(
            root.join(sdf_rel).is_file(),
            "background Final upgrade must write sdf.tsdf to disk"
        );

        // 3. Load via AssetCatalog::load_from_project_root + AssetCatalog::load_cooked_sdf.
        let catalog = AssetCatalog::load_from_project_root(root).unwrap();
        let manifest = catalog
            .get(glb_rel)
            .expect("catalog must contain crate manifest");
        assert_eq!(manifest.cook_quality, CookQuality::Final);
        assert_eq!(
            manifest.cooked_artifacts.get("sdf").map(String::as_str),
            Some(sdf_rel)
        );

        let sdf_by_path = catalog.load_cooked_sdf(glb_rel).unwrap();
        let sdf_by_hash = catalog.load_cooked_sdf(&manifest.content_hash).unwrap();
        let sdf_by_direct_tsdf = catalog.load_cooked_sdf(sdf_rel).unwrap();
        assert_eq!(sdf_by_path, sdf_by_hash);
        assert_eq!(sdf_by_path, sdf_by_direct_tsdf);
        assert!(sdf_by_path.is_closed_manifold);
        assert!(sdf_by_path.sample_trilinear([0.0, 0.0, 0.0]) < -0.4);
        assert!(sdf_by_path.sample_trilinear([1.0, 0.0, 0.0]) > 0.4);

        // 4. Verify in-memory SDF helper works cleanly even without project_root.
        let mut mem_catalog = AssetCatalog::new(None);
        mem_catalog.upsert(manifest.clone()).unwrap();
        mem_catalog.insert_in_memory_sdf(manifest.content_hash.clone(), sdf_by_path.clone());
        assert_eq!(mem_catalog.load_cooked_sdf(glb_rel).unwrap(), sdf_by_path);
    }
}
