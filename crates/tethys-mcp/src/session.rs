//! Thread-safe 32-session Copy-on-Write RAM [`SimSession`] pool, mutable `head`
//! [`SharedProjectBase`] revision management, 3-way semantic ChangeSet staging & atomic disk
//! commits, per-scene `Arc<StaticColliders>` invalidation, transport-scoped lease reclamation,
//! and poisoned mutex slot recovery.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs::OpenOptions;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tethys_argus::{
    CheckDiagnostic, CheckOptions, CheckSeverity, RecordedRun, ShaderMaterialBindingUsage,
    ShaderPreFlightValidator, build_static_colliders, build_static_colliders_with_assets,
    critic_check_with_assets_and_shaders,
};
use tethys_assets::pipeline::{CatalogPublishHook, IngestBatchOutcome};
use tethys_assets::{
    AssetCatalog, AssetError, AssetManifest, AssetPipeline, CookQuality, IngestOptions,
};
use tethys_core::StateHasher;
use tethys_ecs::World;
use tethys_render::shader::SlangBackendError;
use tethys_render::{
    CompiledShaderArtifact, ERR_SHADER_BINDING_INCOMPATIBLE, ERR_SLANG_COMPILE, LibSlangCliBackend,
    RawSlangCompileOutput, ShaderDiagnostic, ShaderDiagnosticSeverity, ShaderPipelineProfile,
    SlangCompilerBackend, SlangShaderCache, SlangShaderCompiler,
    validate_reflection_against_pipeline,
};
use tethys_scene::{
    CHANGESET_SCHEMA_VERSION, ChangeSetStatus, ComponentMap, CriticCheckSummary, CriticPlaySummary,
    DEFAULT_CHANGESETS_DIR, EntityAssetBindings, FieldConflict, PatchReceipt, PendingChangeSet,
    ProjectWorkspace, ScenePatch, WorkspaceCommitLock, blake3_scripts_digest,
    blake3_shaders_digest, normalize_text_lf, resolve_entity, three_way_merge_text_files,
    three_way_merge_workspaces, validate_relative_path,
};
use tethys_script::{
    ComponentCatalog, ScriptPhase, ScriptRuntime, ValidatorConfig, register_script_events,
    validate_script,
};
use tethys_sim::{
    ColliderFlags, SimClock, StaticColliders, WorldProfileConfig, register_sim_defaults,
};

use crate::error::{McpError, McpResult};
use crate::screenshot::OffscreenScreenshotEngine;

/// Default maximum concurrent `SimSession` slots in [`SessionPool`] (`32`).
pub const DEFAULT_MAX_SESSIONS: usize = 32;

/// Default maximum retained [`RecordedRun`] artifacts per [`SimSession`] (`16`).
pub const DEFAULT_MAX_RUNS_PER_SESSION: usize = 16;

/// Maximum count of finalized (`Approved`, `Reverted`, or `Conflict`) ChangeSet metadata entries
/// retained in memory per [`SessionPool`] (`64`). Heavy ancestor snapshots are dropped immediately
/// upon finalization regardless of this cap.
pub const MAX_RETAINED_COMMITTED_CHANGESETS: usize = 64;

/// Default minimum cap on concurrently staged `PendingReview` ChangeSet entries per
/// [`SessionPool`] (`32`; effective pool cap is `max_sessions.max(MAX_PENDING_CHANGESETS)`).
pub const MAX_PENDING_CHANGESETS: usize = 32;

/// Temp filename suffix used during atomic ChangeSet spooling (`.tmp-<pid>-<seq>.part`),
/// intentionally distinct from `.changeset.json` so crash leftovers are ignored by scanners.
const SPOOL_TEMP_SUFFIX: &str = ".part";

/// Process-local monotonic counter for collision-free atomic temp file creation.
static ATOMIC_TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Domain-separation prefix for deterministic script bundle hashing.
const SCRIPTS_HASH_DOMAIN: &[u8] = b"tethys.mcp.scripts_bundle.v1";

/// Domain-separation prefix for deterministic ChangeSet identifier hashing.
const CHANGESET_ID_HASH_DOMAIN: &[u8] = b"tethys.mcp.changeset_id.v1";

/// Simulation session identifier (e.g. `"sim_0001"`), strictly distinct from
/// [`TransportSessionId`].
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SimSessionId(pub String);

impl SimSessionId {
    /// Returns the underlying string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SimSessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for SimSessionId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for SimSessionId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

/// Transport connection/session identifier (`Mcp-Session-Id` on HTTP or stdio pipe lease),
/// strictly distinct from [`SimSessionId`].
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TransportSessionId(pub String);

impl TransportSessionId {
    /// Returns the underlying string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TransportSessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for TransportSessionId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for TransportSessionId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

/// Validates a workspace-relative Luau script path (`scripts/**/*.luau`), rejecting traversal,
/// absolute paths, backslashes, NUL/control bytes, and non-`scripts/` or non-`.luau` paths.
pub fn validate_script_path(path: &str) -> McpResult<()> {
    let _ = validate_relative_path(path, "/path").map_err(|err| McpError::InvalidPath {
        path: path.to_owned(),
        reason: err.message,
    })?;
    let Some(rest) = path.strip_prefix("scripts/") else {
        return Err(McpError::InvalidPath {
            path: path.to_owned(),
            reason: "script path must start with 'scripts/'".to_owned(),
        });
    };
    let Some(stem) = rest.strip_suffix(".luau") else {
        return Err(McpError::InvalidPath {
            path: path.to_owned(),
            reason: "script path must end with '.luau'".to_owned(),
        });
    };
    let file_stem = stem.rsplit('/').next().unwrap_or(stem);
    if stem.is_empty() || file_stem.is_empty() {
        return Err(McpError::InvalidPath {
            path: path.to_owned(),
            reason: "script filename stem before '.luau' must not be empty".to_owned(),
        });
    }
    Ok(())
}

/// Validates a workspace-relative `Slang-Core` shader path (`shaders/**/*.slang`), delegating
/// traversal, prefix, suffix, and stem checks to [`tethys_scene::validate_shader_path`].
pub fn validate_shader_path(path: &str) -> McpResult<String> {
    tethys_scene::validate_shader_path(path, "/path").map_err(|err| McpError::InvalidPath {
        path: path.to_owned(),
        reason: err.message,
    })
}

/// Fallback [`SlangCompilerBackend`] used when native `slangc` is unavailable on the host.
///
/// The lexical `Slang-Core` pre-scanner still executes before this backend is reached; any
/// shader reaching backend compilation receives a non-cached [`SlangBackendError::Infra`]
/// diagnostic with code [`ERR_SLANG_COMPILE`].
#[derive(Clone, Debug)]
struct UnavailableSlangBackend {
    reason: String,
    hint: Option<String>,
}

impl SlangCompilerBackend for UnavailableSlangBackend {
    fn version_fingerprint(&self) -> &str {
        "slangc:unavailable"
    }

    fn compile_slang_source(
        &self,
        canonical_path: &str,
        _composed_source: &str,
        _profile: ShaderPipelineProfile,
    ) -> Result<RawSlangCompileOutput, SlangBackendError> {
        Err(SlangBackendError::Infra(ShaderDiagnostic::error(
            ERR_SLANG_COMPILE,
            canonical_path,
            None,
            self.reason.clone(),
            self.hint.clone(),
        )))
    }
}

/// Cloneable type-erased [`SlangCompilerBackend`] wrapper supporting both auto-discovered native
/// `slangc` ([`LibSlangCliBackend`]) and deterministic mock backends in tests.
#[derive(Clone)]
pub struct DynamicSlangBackend(Arc<dyn SlangCompilerBackend>);

impl fmt::Debug for DynamicSlangBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicSlangBackend")
            .field("version_fingerprint", &self.0.version_fingerprint())
            .finish()
    }
}

impl DynamicSlangBackend {
    /// Wraps an arbitrary [`SlangCompilerBackend`] implementation.
    pub fn new<B: SlangCompilerBackend + 'static>(backend: B) -> Self {
        Self(Arc::new(backend))
    }

    /// Auto-discovers native `slangc` via [`LibSlangCliBackend::discover`], falling back cleanly
    /// to a structured non-cached [`ERR_SLANG_COMPILE`] backend when `slangc` is absent.
    pub fn discover_or_unavailable() -> Self {
        match LibSlangCliBackend::discover() {
            Ok(cli) => Self::new(cli),
            Err(diag) => Self::new(UnavailableSlangBackend {
                reason: diag.message,
                hint: diag.hint,
            }),
        }
    }
}

impl SlangCompilerBackend for DynamicSlangBackend {
    fn version_fingerprint(&self) -> &str {
        self.0.version_fingerprint()
    }

    fn compile_slang_source(
        &self,
        canonical_path: &str,
        composed_source: &str,
        profile: ShaderPipelineProfile,
    ) -> Result<RawSlangCompileOutput, SlangBackendError> {
        self.0
            .compile_slang_source(canonical_path, composed_source, profile)
    }
}

/// Converts a [`ShaderDiagnostic`] into a [`CheckDiagnostic`], preserving exact `code`,
/// `severity`, `file`, `line`, `message`, `hint`, and optional `entity`.
fn shader_diag_to_check_diag(diag: ShaderDiagnostic, entity: Option<String>) -> CheckDiagnostic {
    CheckDiagnostic {
        code: diag.code,
        severity: match diag.severity {
            ShaderDiagnosticSeverity::Error => CheckSeverity::Error,
            ShaderDiagnosticSeverity::Warning => CheckSeverity::Warning,
        },
        file: diag.file,
        entity,
        line: diag.line,
        message: diag.message,
        hint: diag.hint,
    }
}

/// Shared [`ShaderPreFlightValidator`] backed by [`SlangShaderCompiler`] and its composite BLAKE3
/// [`SlangShaderCache`], consumed by both MCP `critic.check` and CLI `tethys check`.
#[derive(Clone, Debug)]
pub struct SlangPreFlightValidator {
    compiler: Arc<Mutex<SlangShaderCompiler<DynamicSlangBackend>>>,
    profiles: BTreeMap<String, ShaderPipelineProfile>,
}

impl SlangPreFlightValidator {
    /// Creates a [`SlangPreFlightValidator`] sharing an existing `compiler` mutex.
    pub fn new(compiler: Arc<Mutex<SlangShaderCompiler<DynamicSlangBackend>>>) -> Self {
        Self {
            compiler,
            profiles: BTreeMap::new(),
        }
    }

    /// Attaches per-shader [`ShaderPipelineProfile`] overrides keyed by canonical shader path so
    /// non-`ForwardMesh` shaders (e.g. `Compute`, `PostProcess`) are validated under their
    /// declared profile. Paths absent from `profiles` default to
    /// [`ShaderPipelineProfile::ForwardMesh`].
    #[must_use]
    pub fn with_profiles(mut self, profiles: BTreeMap<String, ShaderPipelineProfile>) -> Self {
        self.profiles = profiles;
        self
    }

    /// Creates a [`SlangPreFlightValidator`] using auto-discovered `slangc` (or clean unavailable
    /// fallback) and `cache`.
    pub fn discover_with_cache(cache: SlangShaderCache) -> Self {
        Self::with_backend_and_cache(DynamicSlangBackend::discover_or_unavailable(), cache)
    }

    /// Creates a [`SlangPreFlightValidator`] backed by an explicit [`SlangCompilerBackend`] and
    /// [`SlangShaderCache`] (useful for deterministic unit and integration testing).
    pub fn with_backend_and_cache<B: SlangCompilerBackend + 'static>(
        backend: B,
        cache: SlangShaderCache,
    ) -> Self {
        let compiler = SlangShaderCompiler::new(DynamicSlangBackend::new(backend), cache);
        Self::new(Arc::new(Mutex::new(compiler)))
    }

    /// Returns a shared handle to the underlying [`SlangShaderCompiler`].
    #[inline]
    pub fn compiler(&self) -> &Arc<Mutex<SlangShaderCompiler<DynamicSlangBackend>>> {
        &self.compiler
    }
}

impl ShaderPreFlightValidator for SlangPreFlightValidator {
    fn validate_shaders(
        &self,
        shaders: &BTreeMap<String, String>,
        usages: &[ShaderMaterialBindingUsage],
    ) -> Vec<CheckDiagnostic> {
        let mut compiler = self.compiler.lock().unwrap_or_else(PoisonError::into_inner);
        let mut diagnostics = Vec::new();
        let mut compiled_artifacts: BTreeMap<String, CompiledShaderArtifact> = BTreeMap::new();

        for (path, source) in shaders {
            // Invalid shader path keys are already reported by `tethys-argus` as
            // `ERR_INVALID_SHADER_PATH`; skip them cleanly to avoid duplicate diagnostics.
            if tethys_scene::validate_shader_path(path, "/shaders").is_err() {
                continue;
            }
            let profile = self
                .profiles
                .get(path)
                .copied()
                .unwrap_or(ShaderPipelineProfile::ForwardMesh);
            match compiler.compile(path, source, profile) {
                Ok(artifact) => {
                    compiled_artifacts.insert(path.clone(), artifact);
                }
                Err(diags) => {
                    for diag in diags {
                        diagnostics.push(shader_diag_to_check_diag(diag, None));
                    }
                }
            }
        }

        // Entity usages always bind `ForwardMesh` shaders; validating against `ForwardMesh`
        // checks material-slot compatibility and rejects entities binding Compute/PostProcess
        // shaders.
        for usage in usages {
            if tethys_scene::validate_shader_path(&usage.shader, "/assets/shader").is_err() {
                continue;
            }
            if let Some(artifact) = compiled_artifacts.get(&usage.shader) {
                let refl_diags = validate_reflection_against_pipeline(
                    &usage.shader,
                    &artifact.reflection,
                    ShaderPipelineProfile::ForwardMesh,
                    Some(&usage.material_slots),
                );
                let has_refl_errors = refl_diags
                    .iter()
                    .any(|d| d.severity == ShaderDiagnosticSeverity::Error);
                for diag in refl_diags {
                    diagnostics.push(shader_diag_to_check_diag(diag, Some(usage.entity.clone())));
                }
                if !has_refl_errors && artifact.profile != ShaderPipelineProfile::ForwardMesh {
                    diagnostics.push(shader_diag_to_check_diag(
                        ShaderDiagnostic::error(
                            ERR_SHADER_BINDING_INCOMPATIBLE,
                            usage.shader.clone(),
                            None,
                            format!(
                                "entity shader '{}' was compiled with profile '{}' (expected 'forward_mesh')",
                                usage.shader,
                                artifact.profile.as_str()
                            ),
                            Some(
                                "Re-upload the shader with profile 'forward_mesh' before binding it to an entity."
                                    .to_owned(),
                            ),
                        ),
                        Some(usage.entity.clone()),
                    ));
                }
            }
        }

        diagnostics
    }
}

/// Non-blocking, generation-fenced asset quarantine and atomic `Arc<AssetCatalog>` publication
/// coordinator shared across [`SharedProjectBase`] and all forked [`SimSession`]s.
///
/// - Foreground `asset.ingest` runs `rayon` parallel cooking completely outside `SessionPool` and
///   `SimSession` locks.
/// - Both foreground commits and background `fast_preview -> Final` upgrades atomically publish a
///   new `Arc<AssetCatalog>` snapshot with an incremented `catalog_rev`.
/// - Active `SimSession`s read [`AssetStore::catalog_snapshot`] via a nanosecond `RwLock::read`
///   `Arc::clone` with zero blocking.
pub struct AssetStore {
    project_root: Option<PathBuf>,
    pipeline: Option<Arc<AssetPipeline>>,
    catalog: Arc<RwLock<Arc<AssetCatalog>>>,
    publish_lock: Arc<Mutex<()>>,
}

impl fmt::Debug for AssetStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let snap = self.catalog_snapshot();
        f.debug_struct("AssetStore")
            .field("project_root", &self.project_root)
            .field("has_pipeline", &self.pipeline.is_some())
            .field("catalog_rev", &snap.catalog_rev())
            .field("asset_count", &snap.len())
            .finish()
    }
}

fn publish_manifest_unlocked(catalog_lock: &RwLock<Arc<AssetCatalog>>, manifest: &AssetManifest) {
    let current = catalog_lock
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    if let Some(existing) = current.get(&manifest.asset_id) {
        if existing == manifest {
            return;
        }
        // Never downgrade an already-published `Final` manifest back to `Preview` for the same
        // `content_hash` (e.g. out-of-order hook delivery or multi-asset batch completion).
        if existing.content_hash == manifest.content_hash
            && existing.cook_quality == CookQuality::Final
            && manifest.cook_quality == CookQuality::Preview
        {
            return;
        }
    }
    let mut next = (*current).clone();
    if next.upsert(manifest.clone()).is_ok() {
        let mut write_guard = catalog_lock.write().unwrap_or_else(PoisonError::into_inner);
        *write_guard = Arc::new(next);
    }
}

fn publish_manifest_atomic(
    catalog_lock: &RwLock<Arc<AssetCatalog>>,
    publish_lock: &Mutex<()>,
    manifest: &AssetManifest,
) {
    let _guard = publish_lock.lock().unwrap_or_else(PoisonError::into_inner);
    publish_manifest_unlocked(catalog_lock, manifest);
}

impl AssetStore {
    /// Opens a disk-backed [`AssetStore`] rooted at `project_root`, loading any pre-existing
    /// `.tethys/manifests/` entries into [`AssetCatalog`] and wiring a [`CatalogPublishHook`] onto
    /// [`AssetPipeline`] for atomic foreground + background upgrade publication.
    pub fn open(project_root: impl Into<PathBuf>) -> McpResult<Arc<Self>> {
        let root = project_root.into();
        let initial_catalog = AssetCatalog::load_from_project_root(root.clone())?;
        let catalog = Arc::new(RwLock::new(Arc::new(initial_catalog)));
        let publish_lock = Arc::new(Mutex::new(()));

        let hook_catalog = Arc::clone(&catalog);
        let hook_lock = Arc::clone(&publish_lock);
        let hook: CatalogPublishHook = Arc::new(move |manifest: &AssetManifest| {
            publish_manifest_atomic(&hook_catalog, &hook_lock, manifest);
        });

        let pipeline = AssetPipeline::open(root.clone())?.with_publish_hook(hook);

        Ok(Arc::new(Self {
            project_root: Some(root),
            pipeline: Some(Arc::new(pipeline)),
            catalog,
            publish_lock,
        }))
    }

    /// Creates a pure in-memory [`AssetStore`] with an empty [`AssetCatalog`] and no disk
    /// ingestion pipeline.
    pub fn empty_in_memory() -> Arc<Self> {
        Self::from_catalog(AssetCatalog::new(None))
    }

    /// Creates an [`AssetStore`] seeded with `initial_catalog` (and no disk ingestion pipeline).
    pub fn from_catalog(initial_catalog: AssetCatalog) -> Arc<Self> {
        Arc::new(Self {
            project_root: initial_catalog.project_root().map(Path::to_path_buf),
            pipeline: None,
            catalog: Arc::new(RwLock::new(Arc::new(initial_catalog))),
            publish_lock: Arc::new(Mutex::new(())),
        })
    }

    /// Returns the optional canonical project root directory on disk.
    #[inline]
    pub fn project_root(&self) -> Option<&Path> {
        self.project_root.as_deref()
    }

    /// Returns the optional disk-backed [`AssetPipeline`].
    #[inline]
    pub fn pipeline(&self) -> Option<&Arc<AssetPipeline>> {
        self.pipeline.as_ref()
    }

    /// Atomically clones the current immutable `Arc<AssetCatalog>` snapshot without blocking on
    /// in-flight `rayon` ingestion jobs.
    #[inline]
    pub fn catalog_snapshot(&self) -> Arc<AssetCatalog> {
        self.catalog
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Returns the current `catalog_rev` of the published [`AssetCatalog`].
    #[inline]
    pub fn catalog_rev(&self) -> u64 {
        self.catalog_snapshot().catalog_rev()
    }

    /// Atomically inserts or updates a validated [`AssetManifest`] in the published
    /// [`AssetCatalog`], returning the updated `catalog_rev`.
    pub fn upsert_manifest(&self, manifest: AssetManifest) -> McpResult<u64> {
        manifest.validate()?;
        let _guard = self
            .publish_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.catalog_snapshot();
        let mut next = (*current).clone();
        next.upsert(manifest)?;
        let rev = next.catalog_rev();
        let mut write_guard = self.catalog.write().unwrap_or_else(PoisonError::into_inner);
        *write_guard = Arc::new(next);
        Ok(rev)
    }

    /// Executes parallel `rayon` ingestion via [`AssetPipeline::ingest_batch_detailed`] completely
    /// outside any session/pool locks, ensures all committed outcomes (including cache hits) are
    /// published in [`AssetCatalog`], and returns `(batch_outcome, current_catalog_rev)`.
    pub fn ingest_batch(
        &self,
        rel_asset_paths: &[String],
        options: &IngestOptions,
    ) -> McpResult<(IngestBatchOutcome, u64)> {
        let pipeline = self.pipeline.as_ref().ok_or_else(|| {
            McpError::from(AssetError::io(
                "project_root",
                "asset.ingest requires a disk-backed project workspace (SharedProjectBase::load_from_dir)",
            ))
        })?;

        let batch = pipeline.ingest_batch_detailed(rel_asset_paths, options)?;
        for outcome in &batch.outcomes {
            // Non-cache-hit foreground commits were already published atomically under
            // `publish_lock` by `AssetPipeline`'s `CatalogPublishHook`; re-publishing them here
            // would risk overwriting a newer concurrent generation or a background
            // `fast_preview -> Final` upgrade that committed while the rest of the batch ran.
            if !outcome.cache_hit || !outcome.committed_as_latest {
                continue;
            }
            let _guard = self
                .publish_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if pipeline.current_generation(&outcome.manifest.asset_id) != outcome.generation {
                continue;
            }
            publish_manifest_unlocked(&self.catalog, &outcome.manifest);
        }
        Ok((batch, self.catalog_rev()))
    }

    /// Blocks until any queued or active background `fast_preview -> Final` upgrade jobs complete.
    pub fn wait_background_jobs(&self) {
        if let Some(ref pipeline) = self.pipeline {
            pipeline.wait_background_jobs();
        }
    }
}

/// Immutable startup snapshot shared read-only via `Arc` across all forked [`SimSession`]s.
#[derive(Debug)]
pub struct SharedProjectBase {
    /// Optional canonical project workspace directory on disk (populated by [`Self::load_from_dir`]).
    pub project_root: Option<PathBuf>,
    /// Thread-safe asset ingestion pipeline and atomic `Arc<AssetCatalog>` store.
    pub asset_store: Arc<AssetStore>,
    /// Validated, canonicalized baseline project workspace.
    pub workspace: ProjectWorkspace,
    /// Baseline Luau source map keyed by canonical workspace-relative path (`scripts/**/*.luau`).
    pub scripts: BTreeMap<String, String>,
    /// Baseline `Slang-Core` shader source map keyed by canonical workspace-relative path
    /// (`shaders/**/*.slang`).
    pub shaders: BTreeMap<String, String>,
    /// Shared composite BLAKE3 cached [`SlangShaderCompiler`] backing both `shader.put` and
    /// `critic.check`.
    shader_compiler: Arc<Mutex<SlangShaderCompiler<DynamicSlangBackend>>>,
    /// Precomputed baseline workspace revision hash (`"rev_..."`).
    pub base_rev: String,
    /// Precomputed BLAKE3 digest of canonical `(script_path, source)` pairs (`"srev_..."`).
    pub scripts_rev: String,
    /// Wire-compatible BLAKE3 scripts digest (`"scripts_..."`) shared with `PendingChangeSet`.
    pub scripts_digest: String,
    /// Wire-compatible BLAKE3 shaders digest (`"shaders_..."`) shared with `PendingChangeSet`.
    pub shaders_digest: String,
    /// Pre-built per-scene `Arc<StaticColliders>` keyed by canonical scene directory
    /// (e.g. `"scenes/arena"`), shared in `O(1)` across all forked sessions until a static
    /// collider in that scene is patched or `catalog_rev` advances.
    pub static_colliders: BTreeMap<String, Arc<StaticColliders>>,
    static_colliders_catalog_rev: u64,
}

impl SharedProjectBase {
    /// Loads a [`SharedProjectBase`] once from a project directory `root` on disk, discovering
    /// all `ProjectWorkspace` files, `scripts/**/*.luau`, `shaders/**/*.slang`, and
    /// `.tethys/manifests/` with strict symlink and root-escape rejection.
    pub fn load_from_dir(root: &Path) -> McpResult<Arc<Self>> {
        let workspace = ProjectWorkspace::load_from_dir(root)?;
        let root_label = root.display().to_string();
        let canonical_root = std::fs::canonicalize(root).map_err(|err| McpError::Io {
            reason: format!("failed to canonicalize workspace root '{root_label}': {err}"),
        })?;

        let mut scripts = BTreeMap::new();
        let scripts_dir = root.join("scripts");
        if std::fs::symlink_metadata(&scripts_dir).is_ok() {
            collect_luau_scripts_recursive(&scripts_dir, "scripts", &canonical_root, &mut scripts)?;
        }

        let mut shaders = BTreeMap::new();
        let shaders_dir = root.join("shaders");
        if std::fs::symlink_metadata(&shaders_dir).is_ok() {
            collect_slang_shaders_recursive(
                &shaders_dir,
                "shaders",
                &canonical_root,
                &mut shaders,
            )?;
        }

        let shader_cache_dir = canonical_root.join(".tethys").join("cache").join("shaders");
        let shader_compiler = Arc::new(Mutex::new(SlangShaderCompiler::new(
            DynamicSlangBackend::discover_or_unavailable(),
            SlangShaderCache::with_disk_dir(shader_cache_dir),
        )));

        let asset_store = AssetStore::open(canonical_root.clone())?;
        Self::build_with_assets_and_shaders(
            workspace,
            scripts,
            shaders,
            Some(canonical_root),
            asset_store,
            shader_compiler,
        )
    }

    /// Constructs a [`SharedProjectBase`] purely in memory from an already validated
    /// [`ProjectWorkspace`] and `scripts` map, precomputing `base_rev` and per-scene
    /// `Arc<StaticColliders>`.
    pub fn from_in_memory(
        workspace: ProjectWorkspace,
        scripts: BTreeMap<String, String>,
    ) -> McpResult<Arc<Self>> {
        Self::from_in_memory_with_shaders(workspace, scripts, BTreeMap::new())
    }

    /// Constructs a [`SharedProjectBase`] purely in memory with explicit `shaders`
    /// (`shaders/**/*.slang`).
    pub fn from_in_memory_with_shaders(
        workspace: ProjectWorkspace,
        scripts: BTreeMap<String, String>,
        shaders: BTreeMap<String, String>,
    ) -> McpResult<Arc<Self>> {
        Self::from_in_memory_with_shaders_and_backend(
            workspace,
            scripts,
            shaders,
            DynamicSlangBackend::discover_or_unavailable(),
        )
    }

    /// Constructs a [`SharedProjectBase`] purely in memory with explicit `shaders` and a custom
    /// [`SlangCompilerBackend`] (e.g. a deterministic mock backend for tests).
    pub fn from_in_memory_with_shaders_and_backend<B: SlangCompilerBackend + 'static>(
        workspace: ProjectWorkspace,
        scripts: BTreeMap<String, String>,
        shaders: BTreeMap<String, String>,
        backend: B,
    ) -> McpResult<Arc<Self>> {
        let shader_compiler = Arc::new(Mutex::new(SlangShaderCompiler::new(
            DynamicSlangBackend::new(backend),
            SlangShaderCache::new_in_memory(),
        )));
        Self::build_with_assets_and_shaders(
            workspace,
            scripts,
            shaders,
            None,
            AssetStore::empty_in_memory(),
            shader_compiler,
        )
    }

    /// Constructs a [`SharedProjectBase`] in memory seeded with a pre-populated [`AssetCatalog`].
    pub fn from_in_memory_with_assets(
        workspace: ProjectWorkspace,
        scripts: BTreeMap<String, String>,
        catalog: AssetCatalog,
    ) -> McpResult<Arc<Self>> {
        let root = catalog.project_root().map(Path::to_path_buf);
        let shader_compiler = Arc::new(Mutex::new(SlangShaderCompiler::new(
            DynamicSlangBackend::discover_or_unavailable(),
            SlangShaderCache::new_in_memory(),
        )));
        Self::build_with_assets_and_shaders(
            workspace,
            scripts,
            BTreeMap::new(),
            root,
            AssetStore::from_catalog(catalog),
            shader_compiler,
        )
    }

    /// Constructs a [`SharedProjectBase`] in memory seeded with a pre-populated [`AssetCatalog`],
    /// explicit `shaders`, and a custom [`SlangCompilerBackend`].
    pub fn from_in_memory_with_assets_shaders_and_backend<B: SlangCompilerBackend + 'static>(
        workspace: ProjectWorkspace,
        scripts: BTreeMap<String, String>,
        shaders: BTreeMap<String, String>,
        catalog: AssetCatalog,
        backend: B,
    ) -> McpResult<Arc<Self>> {
        let root = catalog.project_root().map(Path::to_path_buf);
        let shader_compiler = Arc::new(Mutex::new(SlangShaderCompiler::new(
            DynamicSlangBackend::new(backend),
            SlangShaderCache::new_in_memory(),
        )));
        Self::build_with_assets_and_shaders(
            workspace,
            scripts,
            shaders,
            root,
            AssetStore::from_catalog(catalog),
            shader_compiler,
        )
    }

    fn build_with_assets_and_shaders(
        mut workspace: ProjectWorkspace,
        scripts: BTreeMap<String, String>,
        shaders: BTreeMap<String, String>,
        project_root: Option<PathBuf>,
        asset_store: Arc<AssetStore>,
        shader_compiler: Arc<Mutex<SlangShaderCompiler<DynamicSlangBackend>>>,
    ) -> McpResult<Arc<Self>> {
        workspace.validate_and_canonicalize()?;
        for path in scripts.keys() {
            validate_script_path(path)?;
        }
        for path in shaders.keys() {
            let _ = validate_shader_path(path)?;
        }

        let base_rev = workspace.revision_hash()?;
        let scripts_rev = compute_scripts_hash(&scripts);
        let scripts_digest = blake3_scripts_digest(&scripts);
        let shaders_digest = blake3_shaders_digest(&shaders);

        let initial_catalog = asset_store.catalog_snapshot();
        let static_colliders_catalog_rev = initial_catalog.catalog_rev();
        let mut static_colliders = BTreeMap::new();
        for scene_dir in workspace.scenes.keys() {
            match build_static_colliders_with_assets(
                &workspace,
                scene_dir,
                Some(initial_catalog.as_ref()),
            ) {
                Ok(built) => {
                    static_colliders.insert(scene_dir.clone(), built);
                }
                Err(err) => {
                    // Verify primitive static colliders still validate cleanly; if a scene binds
                    // an un-ingested cooked collider asset at startup before `asset.ingest` runs,
                    // defer caching that scene until `asset.ingest` populates the catalog.
                    let _ = build_static_colliders(&workspace, scene_dir)?;
                    let _ = err;
                }
            }
        }

        Ok(Arc::new(Self {
            project_root,
            asset_store,
            workspace,
            scripts,
            shaders,
            shader_compiler,
            base_rev,
            scripts_rev,
            scripts_digest,
            shaders_digest,
            static_colliders,
            static_colliders_catalog_rev,
        }))
    }

    pub(crate) fn rebuild_from_parts(
        workspace: ProjectWorkspace,
        scripts: BTreeMap<String, String>,
        shaders: BTreeMap<String, String>,
        project_root: Option<PathBuf>,
        asset_store: Arc<AssetStore>,
        shader_compiler: Arc<Mutex<SlangShaderCompiler<DynamicSlangBackend>>>,
    ) -> McpResult<Arc<Self>> {
        Self::build_with_assets_and_shaders(
            workspace,
            scripts,
            shaders,
            project_root,
            asset_store,
            shader_compiler,
        )
    }

    /// Returns a shared reference to the backing [`SlangShaderCompiler`] mutex.
    #[inline]
    pub fn shader_compiler(&self) -> &Arc<Mutex<SlangShaderCompiler<DynamicSlangBackend>>> {
        &self.shader_compiler
    }

    /// Returns a [`SlangPreFlightValidator`] backed by this project's shared cached shader
    /// compiler.
    #[inline]
    pub fn shader_validator(&self) -> SlangPreFlightValidator {
        SlangPreFlightValidator::new(Arc::clone(&self.shader_compiler))
    }

    /// Returns a shared reference to the backing [`AssetStore`].
    #[inline]
    pub fn asset_store(&self) -> &Arc<AssetStore> {
        &self.asset_store
    }

    /// Atomically snapshots the current published `Arc<AssetCatalog>`.
    #[inline]
    pub fn asset_catalog_snapshot(&self) -> Arc<AssetCatalog> {
        self.asset_store.catalog_snapshot()
    }
}

fn compute_scripts_hash(scripts: &BTreeMap<String, String>) -> String {
    let mut hasher = StateHasher::new();
    hasher.update_bytes(SCRIPTS_HASH_DOMAIN);
    hasher.update_u64(scripts.len() as u64);
    for (path, source) in scripts {
        hasher.update_str(path);
        hasher.update_str(source);
    }
    let hex = hasher.finish().to_hex();
    format!("srev_{}", &hex[..16])
}

struct WorkspaceTextFileSpec {
    root_subdir: &'static str,
    extension: &'static str,
    kind_label: &'static str,
    validate_path: fn(&str) -> McpResult<()>,
}

fn validate_shader_path_unit(path: &str) -> McpResult<()> {
    validate_shader_path(path).map(|_| ())
}

fn collect_workspace_text_files_recursive(
    dir: &Path,
    rel_dir: &str,
    canonical_root: &Path,
    spec: &WorkspaceTextFileSpec,
    out: &mut BTreeMap<String, String>,
) -> McpResult<()> {
    let root_subdir = spec.root_subdir;
    let dir_meta = std::fs::symlink_metadata(dir).map_err(|err| McpError::Io {
        reason: format!("failed to inspect directory '{rel_dir}': {err}"),
    })?;
    if dir_meta.file_type().is_symlink() {
        return Err(McpError::InvalidPath {
            path: rel_dir.to_owned(),
            reason: format!("symlink directories are forbidden inside workspace '{root_subdir}/'"),
        });
    }
    if !dir_meta.is_dir() {
        return Err(McpError::InvalidPath {
            path: rel_dir.to_owned(),
            reason: format!("expected directory inside workspace '{root_subdir}/'"),
        });
    }
    let canonical_dir = std::fs::canonicalize(dir).map_err(|err| McpError::Io {
        reason: format!("failed to canonicalize directory '{rel_dir}': {err}"),
    })?;
    if !canonical_dir.starts_with(canonical_root) {
        return Err(McpError::InvalidPath {
            path: rel_dir.to_owned(),
            reason: "directory escapes workspace root".to_owned(),
        });
    }

    let read_dir = std::fs::read_dir(dir).map_err(|err| McpError::Io {
        reason: format!("failed to read directory '{rel_dir}': {err}"),
    })?;

    let mut sorted_entries = BTreeMap::new();
    for entry_res in read_dir {
        let entry = entry_res.map_err(|err| McpError::Io {
            reason: format!("failed reading directory entry in '{rel_dir}': {err}"),
        })?;
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            return Err(McpError::InvalidPath {
                path: rel_dir.to_owned(),
                reason: format!("non-UTF-8 filename inside '{root_subdir}/' is forbidden"),
            });
        };
        sorted_entries.insert(name_str.to_owned(), entry.path());
    }

    for (name, entry_path) in sorted_entries {
        let rel_path = format!("{rel_dir}/{name}");
        let meta = std::fs::symlink_metadata(&entry_path).map_err(|err| McpError::Io {
            reason: format!("failed to stat '{rel_path}': {err}"),
        })?;
        if meta.file_type().is_symlink() {
            return Err(McpError::InvalidPath {
                path: rel_path,
                reason: format!("symlink files are forbidden inside workspace '{root_subdir}/'"),
            });
        }
        if meta.is_dir() {
            collect_workspace_text_files_recursive(
                &entry_path,
                &rel_path,
                canonical_root,
                spec,
                out,
            )?;
        } else if meta.is_file() && rel_path.ends_with(spec.extension) {
            (spec.validate_path)(&rel_path)?;
            let canonical_file =
                std::fs::canonicalize(&entry_path).map_err(|err| McpError::Io {
                    reason: format!("failed to canonicalize '{rel_path}': {err}"),
                })?;
            if !canonical_file.starts_with(canonical_root) {
                return Err(McpError::InvalidPath {
                    path: rel_path,
                    reason: format!("{} file escapes workspace root", spec.kind_label),
                });
            }
            let content = std::fs::read_to_string(&entry_path).map_err(|err| McpError::Io {
                reason: format!("failed to read '{rel_path}': {err}"),
            })?;
            out.insert(rel_path, content);
        }
    }

    Ok(())
}

fn collect_luau_scripts_recursive(
    dir: &Path,
    rel_dir: &str,
    canonical_root: &Path,
    out: &mut BTreeMap<String, String>,
) -> McpResult<()> {
    const SPEC: WorkspaceTextFileSpec = WorkspaceTextFileSpec {
        root_subdir: "scripts",
        extension: ".luau",
        kind_label: "script",
        validate_path: validate_script_path,
    };
    collect_workspace_text_files_recursive(dir, rel_dir, canonical_root, &SPEC, out)
}

fn collect_project_luau_scripts(project_root: &Path) -> McpResult<BTreeMap<String, String>> {
    let root_label = project_root.display().to_string();
    let canonical_root = std::fs::canonicalize(project_root).map_err(|err| McpError::Io {
        reason: format!("failed to canonicalize workspace root '{root_label}': {err}"),
    })?;

    let mut scripts = BTreeMap::new();
    let scripts_dir = project_root.join("scripts");
    if std::fs::symlink_metadata(&scripts_dir).is_ok() {
        collect_luau_scripts_recursive(&scripts_dir, "scripts", &canonical_root, &mut scripts)?;
    }
    Ok(scripts)
}

/// Safely discovers all `shaders/**/*.slang` files under `project_root/shaders`, rejecting
/// symlinks, non-UTF-8 filenames, invalid shader paths, and canonical-root escapes.
///
/// Returns an empty map cleanly when `project_root/shaders` does not exist.
pub fn collect_project_slang_shaders(project_root: &Path) -> McpResult<BTreeMap<String, String>> {
    let root_label = project_root.display().to_string();
    let canonical_root = std::fs::canonicalize(project_root).map_err(|err| McpError::Io {
        reason: format!("failed to canonicalize workspace root '{root_label}': {err}"),
    })?;

    let mut shaders = BTreeMap::new();
    let shaders_dir = project_root.join("shaders");
    if std::fs::symlink_metadata(&shaders_dir).is_ok() {
        collect_slang_shaders_recursive(&shaders_dir, "shaders", &canonical_root, &mut shaders)?;
    }
    Ok(shaders)
}

/// Safely walks `dir` (`rel_dir` relative to `canonical_root`) collecting all `shaders/**/*.slang`
/// source files while strictly rejecting symlinks, non-UTF-8 filenames, and root escapes.
pub fn collect_slang_shaders_recursive(
    dir: &Path,
    rel_dir: &str,
    canonical_root: &Path,
    out: &mut BTreeMap<String, String>,
) -> McpResult<()> {
    const SPEC: WorkspaceTextFileSpec = WorkspaceTextFileSpec {
        root_subdir: "shaders",
        extension: ".slang",
        kind_label: "shader",
        validate_path: validate_shader_path_unit,
    };
    collect_workspace_text_files_recursive(dir, rel_dir, canonical_root, &SPEC, out)
}

/// Output summary returned by `changeset.propose` when pre-flight validation and dry-run 3-way
/// merge succeed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChangeSetProposeOutcome {
    /// Deterministic staged ChangeSet identifier (`"cs_XXXX_<short_hash>"`).
    pub changeset_id: String,
    /// Lifecycle status (`ChangeSetStatus::PendingReview`).
    pub status: ChangeSetStatus,
    /// Common ancestor revision hash (`base_rev`) from which the proposing session forked.
    pub base_rev: String,
    /// Current `head` revision hash observed during dry-run 3-way merge.
    pub head_rev: String,
    /// `true` when `head` had advanced beyond `base_rev` and dry-run 3-way merge resolved cleanly.
    pub merged_automatically: bool,
    /// Static `critic.check` verification summary attached to the staged ChangeSet.
    pub critic_check: CriticCheckSummary,
    /// Optional deterministic `critic.play` verification summary when `critic_report_id` was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub critic_play: Option<CriticPlaySummary>,
}

/// Output summary returned by `workspace.commit_changeset` upon atomic approval & head advance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChangeSetCommitOutcome {
    /// Committed staged ChangeSet identifier.
    pub changeset_id: String,
    /// Lifecycle status (`ChangeSetStatus::Approved`).
    pub status: ChangeSetStatus,
    /// Common ancestor revision hash (`base_rev`) recorded in the ChangeSet.
    pub base_rev: String,
    /// Workspace `head` revision hash immediately prior to this commit (post disk-authority sync).
    pub prev_head_rev: String,
    /// Newly published workspace `head` revision hash.
    pub head_rev: String,
    /// `true` when `prev_head_rev` (or scripts/shaders) had diverged from the ChangeSet's fork
    /// baseline and 3-way semantic merge resolved cleanly.
    pub merged_automatically: bool,
    /// `true` when merged files and ChangeSet metadata were atomically persisted to disk.
    pub persisted_to_disk: bool,
    /// Post-merge `critic.check` verification summary.
    pub critic_check: CriticCheckSummary,
}

/// Output summary of a [`SimSession::put_script`] RAM update and hot-reload.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptPutOutcome {
    /// Canonical workspace-relative script path (`scripts/**/*.luau`).
    pub path: String,
    /// Active phase (`PrePhysics` or `PostPhysics`) in which the script is registered.
    pub phase: ScriptPhase,
    /// Sorted set of component names statically queried via `world:query`.
    pub queried_components: BTreeSet<String>,
    /// Sorted set of exported module function names.
    pub exported_functions: BTreeSet<String>,
    /// Wall-clock bytecode compile & VM hot-reload duration in milliseconds.
    pub hot_reload_ms: f64,
}

/// Canonical per-scene fingerprint of all static-collider entities (`ColliderFlags::STATIC`),
/// their resolved components, and their ancestor transform chains.
#[derive(Clone, Debug, PartialEq)]
struct SceneStaticSignature {
    static_entities: Vec<StaticEntityEntry>,
}

#[derive(Clone, Debug, PartialEq)]
struct AncestorPoseEntry {
    id: String,
    transform: Option<BTreeMap<String, Value>>,
    global_transform: Option<BTreeMap<String, Value>>,
}

#[derive(Clone, Debug, PartialEq)]
struct StaticEntityEntry {
    id: String,
    layer: String,
    hydration_rank: usize,
    components: ComponentMap,
    assets: EntityAssetBindings,
    ancestors: Vec<AncestorPoseEntry>,
}

fn compute_scene_static_signatures(
    workspace: &ProjectWorkspace,
) -> McpResult<BTreeMap<String, SceneStaticSignature>> {
    let mut out = BTreeMap::new();

    for (scene_dir, loaded_scene) in &workspace.scenes {
        let mut resolved_by_id = BTreeMap::new();
        for (layer_index, (layer_name, layer_doc)) in loaded_scene.ordered_layers().enumerate() {
            for entity_spec in &layer_doc.entities {
                let resolved = resolve_entity(
                    entity_spec,
                    layer_name,
                    &workspace.resolved_prefabs,
                    &workspace.registry,
                )?;
                if resolved_by_id
                    .insert(resolved.id.clone(), (layer_index, resolved))
                    .is_some()
                {
                    return Err(McpError::Internal {
                        reason: format!(
                            "duplicate entity id while computing static signature for scene '{scene_dir}'"
                        ),
                    });
                }
            }
        }

        // Compute every entity's topological depth across all layers and sort by
        // `(topological_depth, layer_index, id)` to match `ProjectWorkspace::hydrate_scene_into_world`
        // so any entity insertion/removal that shifts a static collider's hydrated `EntityId`
        // deterministically invalidates the cached `Arc<StaticColliders>`.
        let mut hydration_order: Vec<(usize, usize, String)> =
            Vec::with_capacity(resolved_by_id.len());
        for (id, (layer_index, resolved)) in &resolved_by_id {
            let mut depth = 0usize;
            let mut cursor = resolved.parent.as_deref();
            let mut visited = BTreeSet::from([id.as_str()]);
            while let Some(parent_id) = cursor {
                if !visited.insert(parent_id) {
                    return Err(McpError::Internal {
                        reason: format!(
                            "hierarchy cycle detected at entity '{parent_id}' in scene '{scene_dir}'"
                        ),
                    });
                }
                let Some((_, parent_ent)) = resolved_by_id.get(parent_id) else {
                    return Err(McpError::Internal {
                        reason: format!(
                            "missing parent '{parent_id}' referenced by entity '{id}' in scene '{scene_dir}'"
                        ),
                    });
                };
                depth += 1;
                cursor = parent_ent.parent.as_deref();
            }
            hydration_order.push((depth, *layer_index, id.clone()));
        }

        hydration_order.sort_by(|a, b| (a.0, a.1, a.2.as_str()).cmp(&(b.0, b.1, b.2.as_str())));

        let mut static_entities = Vec::new();
        for (hydration_rank, (_, _, id)) in hydration_order.into_iter().enumerate() {
            let (_, resolved) = &resolved_by_id[&id];
            let is_static_collider = resolved
                .components
                .get("Collider")
                .and_then(|c| c.get("flags"))
                .and_then(Value::as_u64)
                .is_some_and(|flags| (flags & u64::from(ColliderFlags::STATIC)) != 0);
            let has_asset_collider = resolved.assets.collider_mesh.is_some()
                || (resolved.assets.uses_mesh_collider() && resolved.assets.mesh.is_some());
            let has_non_fixed_rb = resolved
                .components
                .get("RigidBody")
                .and_then(|rb| rb.get("body_type"))
                .and_then(Value::as_u64)
                .is_some_and(|bt| bt != 1);
            let explicit_asset_static = resolved
                .assets
                .collider_flags
                .is_some_and(|f| (f & ColliderFlags::STATIC) != 0);
            let is_static_asset =
                has_asset_collider && (!has_non_fixed_rb || explicit_asset_static);
            if !is_static_collider && !is_static_asset {
                continue;
            }

            let mut ancestors = Vec::new();
            let mut cursor = resolved.parent.as_deref();
            let mut visited = BTreeSet::from([id.as_str()]);
            while let Some(parent_id) = cursor {
                if !visited.insert(parent_id) {
                    break;
                }
                if let Some((_, parent_ent)) = resolved_by_id.get(parent_id) {
                    ancestors.push(AncestorPoseEntry {
                        id: parent_ent.id.clone(),
                        transform: parent_ent.components.get("Transform3D").cloned(),
                        global_transform: parent_ent.components.get("GlobalTransform3D").cloned(),
                    });
                    cursor = parent_ent.parent.as_deref();
                } else {
                    break;
                }
            }

            static_entities.push(StaticEntityEntry {
                id: resolved.id.clone(),
                layer: resolved.layer.clone(),
                hydration_rank,
                components: resolved.components.clone(),
                assets: resolved.assets.clone(),
                ancestors,
            });
        }

        out.insert(scene_dir.clone(), SceneStaticSignature { static_entities });
    }

    Ok(out)
}

/// Isolated Copy-on-Write in-memory simulation and authoring session forked from
/// [`SharedProjectBase`].
///
/// All mutations (`scene.patch`, `script.put`, `shader.put`) and playtest runs (`critic.check`,
/// `critic.play`, `argus.*`) operate 100% in RAM without touching the filesystem.
#[derive(Debug)]
pub struct SimSession {
    id: SimSessionId,
    /// Immutable `Arc<SharedProjectBase>` ancestor snapshot cloned in `O(1)` at `session.fork`
    /// time (dropped immediately when this session is closed, evicted, or reclaimed).
    fork_base: Arc<SharedProjectBase>,
    /// Revision hash of [`Self::fork_base`] at fork time.
    base_rev: String,
    /// Ordered [`ScenePatch`] transactions successfully applied to this session overlay.
    scene_patches: Vec<ScenePatch>,
    /// LF-normalized Luau scripts written via `script.put` in this session.
    script_puts: BTreeMap<String, String>,
    /// LF-normalized Slang shaders written via `shader.put` in this session.
    shader_puts: BTreeMap<String, String>,
    /// Private CoW project workspace overlay.
    pub workspace: ProjectWorkspace,
    /// Private CoW Luau script source overlay.
    pub scripts: BTreeMap<String, String>,
    /// Private CoW `Slang-Core` shader source overlay (`shaders/**/*.slang`).
    pub shaders: BTreeMap<String, String>,
    /// Private RAM-only compiled shader artifacts committed via `shader.put`.
    pub compiled_shaders: BTreeMap<String, Arc<CompiledShaderArtifact>>,
    /// Monotonic per-session revision counter bumped on every committed `shader.put`.
    pub shader_rev: u64,
    /// Active default canonical scene directory (e.g. `"scenes/arena"`).
    pub scene: String,
    asset_store: Arc<AssetStore>,
    /// Per-scene `(catalog_rev, Arc<StaticColliders>)` handles cloned in `O(1)` from
    /// [`SharedProjectBase`] and selectively invalidated per scene on `scene.patch` or
    /// `catalog_rev` advancement.
    static_colliders_cache: BTreeMap<String, (u64, Arc<StaticColliders>)>,
    /// Warm sandboxed Luau [`ScriptRuntime`] cached for `<= 5 ms` `script.put` hot-reloads.
    cached_runtime: Option<ScriptRuntime>,
    /// Bounded FIFO/LRU map of retained [`RecordedRun`] artifacts paired with their play-time
    /// `Arc<AssetCatalog>` snapshots, keyed by `run_id`.
    runs: BTreeMap<String, (RecordedRun, Arc<AssetCatalog>)>,
    run_order: VecDeque<String>,
    max_runs_per_session: usize,
    next_run_seq: u64,
    cancel: Arc<AtomicBool>,
}

impl SimSession {
    fn new(
        id: SimSessionId,
        base: Arc<SharedProjectBase>,
        active_scene: String,
        max_runs_per_session: usize,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        // O(1) per-scene Arc::clone of pre-built StaticColliders handles!
        let mut static_colliders_cache = BTreeMap::new();
        for (scene_dir, arc) in &base.static_colliders {
            static_colliders_cache.insert(
                scene_dir.clone(),
                (base.static_colliders_catalog_rev, Arc::clone(arc)),
            );
        }

        let base_rev = base.base_rev.clone();
        let workspace = base.workspace.clone();
        let scripts = base.scripts.clone();
        let shaders = base.shaders.clone();
        let asset_store = Arc::clone(&base.asset_store);

        Self {
            id,
            fork_base: base,
            base_rev,
            scene_patches: Vec::new(),
            script_puts: BTreeMap::new(),
            shader_puts: BTreeMap::new(),
            workspace,
            scripts,
            shaders,
            compiled_shaders: BTreeMap::new(),
            shader_rev: 0,
            scene: active_scene,
            asset_store,
            static_colliders_cache,
            cached_runtime: None,
            runs: BTreeMap::new(),
            run_order: VecDeque::new(),
            max_runs_per_session: max_runs_per_session.max(1),
            next_run_seq: 1,
            cancel,
        }
    }

    /// Returns this session's unique [`SimSessionId`].
    #[inline]
    pub fn id(&self) -> &SimSessionId {
        &self.id
    }

    /// Returns the immutable [`SharedProjectBase`] ancestor snapshot cloned at `session.fork`.
    #[inline]
    pub fn fork_base(&self) -> &Arc<SharedProjectBase> {
        &self.fork_base
    }

    /// Returns the baseline revision hash (`base_rev`) from which this session forked.
    #[inline]
    pub fn base_rev(&self) -> &str {
        &self.base_rev
    }

    /// Returns the ordered [`ScenePatch`] transactions recorded in this session.
    #[inline]
    pub fn scene_patches(&self) -> &[ScenePatch] {
        &self.scene_patches
    }

    /// Returns the LF-normalized Luau script overlays recorded via `script.put`.
    #[inline]
    pub fn script_puts(&self) -> &BTreeMap<String, String> {
        &self.script_puts
    }

    /// Returns the LF-normalized Slang shader overlays recorded via `shader.put`.
    #[inline]
    pub fn shader_puts(&self) -> &BTreeMap<String, String> {
        &self.shader_puts
    }

    /// Atomically commits a compiled Slang shader into the session's RAM overlay and records an
    /// LF-normalized copy into [`Self::shader_puts`], returning the incremented `shader_rev`.
    pub fn record_shader_put(
        &mut self,
        canonical_path: String,
        source: String,
        artifact: Arc<CompiledShaderArtifact>,
    ) -> u64 {
        let normalized = normalize_text_lf(&source);
        self.shaders
            .insert(canonical_path.clone(), normalized.clone());
        self.shader_puts.insert(canonical_path.clone(), normalized);
        self.compiled_shaders.insert(canonical_path, artifact);
        self.shader_rev = self.shader_rev.saturating_add(1);
        self.shader_rev
    }

    /// Returns the cooperative cancellation flag bound to this session.
    #[inline]
    pub fn cancel_flag(&self) -> &Arc<AtomicBool> {
        &self.cancel
    }

    /// Returns a read-only reference to the currently cached `Arc<StaticColliders>` for
    /// `scene_path` (`None` if invalidated by `scene.patch` or `catalog_rev` advancement).
    pub fn cached_static_colliders(&self, scene_path: &str) -> Option<&Arc<StaticColliders>> {
        let (scene_dir, _) = self.workspace.lookup_scene(scene_path)?;
        let (cached_rev, arc) = self.static_colliders_cache.get(scene_dir)?;
        (*cached_rev == self.asset_store.catalog_rev()).then_some(arc)
    }

    /// Looks up the cached `Arc<StaticColliders>` for `scene_path` against the latest published
    /// [`AssetCatalog`] snapshot, lazily rebuilding if invalidated.
    pub fn get_or_build_static_colliders(
        &mut self,
        scene_path: &str,
    ) -> McpResult<Arc<StaticColliders>> {
        let catalog = self.asset_store.catalog_snapshot();
        self.get_or_build_static_colliders_with_assets(scene_path, catalog.as_ref())
    }

    /// Looks up the cached `Arc<StaticColliders>` for `scene_path` at `catalog.catalog_rev()`,
    /// lazily rebuilding and caching a session-local `Arc<StaticColliders>` when the scene was
    /// invalidated by `scene.patch` or when `catalog.catalog_rev()` advanced.
    pub fn get_or_build_static_colliders_with_assets(
        &mut self,
        scene_path: &str,
        catalog: &AssetCatalog,
    ) -> McpResult<Arc<StaticColliders>> {
        let (scene_dir_ref, _) = self.workspace.lookup_scene(scene_path).ok_or_else(|| {
            McpError::Scene(Box::new(tethys_scene::SceneError::new(
                tethys_scene::SceneErrorCode::ErrSceneNotFound,
                "/scene",
                format!("scene '{scene_path}' not found in workspace"),
            )))
        })?;
        let scene_dir = scene_dir_ref.to_owned();
        let target_rev = catalog.catalog_rev();

        if let Some((cached_rev, existing)) = self.static_colliders_cache.get(&scene_dir)
            && *cached_rev == target_rev
        {
            return Ok(Arc::clone(existing));
        }

        let rebuilt =
            build_static_colliders_with_assets(&self.workspace, &scene_dir, Some(catalog))?;
        self.static_colliders_cache
            .insert(scene_dir, (target_rev, Arc::clone(&rebuilt)));
        Ok(rebuilt)
    }

    /// Applies a [`ScenePatch`] transaction atomically in RAM, preserving all cached
    /// `Arc<StaticColliders>` on rollback and invalidating ONLY scenes whose static-collider
    /// geometry or ancestor transforms changed on commit.
    pub fn apply_scene_patch(
        &mut self,
        patch: &ScenePatch,
    ) -> McpResult<(PatchReceipt, Vec<String>)> {
        // Check base_rev up front so `ERR_BASE_REV_MISMATCH` maps cleanly to McpError::BaseRevMismatch.
        if let Some(ref expected_rev) = patch.base_rev {
            let current_rev = self.workspace.revision_hash()?;
            if expected_rev != &current_rev {
                return Err(McpError::BaseRevMismatch {
                    expected: expected_rev.clone(),
                    actual: current_rev,
                });
            }
        }

        let before_sigs = compute_scene_static_signatures(&self.workspace).ok();
        let prev_resolved_prefabs = self.workspace.resolved_prefabs.clone();

        // Transactional RAM apply: on error, `self.workspace`, `self.static_colliders_cache`,
        // `self.scene_patches`, and `self.cached_runtime` remain completely untouched!
        let receipt = self.workspace.apply_patch(patch)?;
        self.scene_patches.push(patch.clone());

        let invalidated_scenes = match (
            before_sigs,
            compute_scene_static_signatures(&self.workspace),
        ) {
            (Some(before_sigs), Ok(after_sigs)) => {
                let mut invalidated = Vec::new();
                for (scene_dir, after_sig) in &after_sigs {
                    if before_sigs.get(scene_dir) != Some(after_sig) {
                        self.static_colliders_cache.remove(scene_dir);
                        invalidated.push(scene_dir.clone());
                    }
                }
                // Clean up any scene keys no longer present in `workspace.scenes`.
                let stale_keys: Vec<String> = self
                    .static_colliders_cache
                    .keys()
                    .filter(|k| !self.workspace.scenes.contains_key(*k))
                    .cloned()
                    .collect();
                for stale in stale_keys {
                    self.static_colliders_cache.remove(&stale);
                    if !invalidated.contains(&stale) {
                        invalidated.push(stale);
                    }
                }
                invalidated.sort();
                invalidated
            }
            _ => {
                // Conservatively invalidate ALL cached `Arc<StaticColliders>` if signature
                // recomputation failed for any reason after the patch committed.
                let all_keys: BTreeSet<String> = self
                    .static_colliders_cache
                    .keys()
                    .chain(self.workspace.scenes.keys())
                    .cloned()
                    .collect();
                self.static_colliders_cache.clear();
                all_keys.into_iter().collect()
            }
        };

        // Refresh the cached ScriptRuntime's pre-baked prefab spawner if any prefab changed.
        if self.workspace.resolved_prefabs != prev_resolved_prefabs
            && let Some(ref mut rt) = self.cached_runtime
        {
            rt.set_prefab_spawner(Box::new(self.workspace.prefab_spawner()));
        }

        Ok((receipt, invalidated_scenes))
    }

    /// Validates a Luau script (`--!strict`, stateless purity, [`ComponentCatalog`] conformance),
    /// compiles and hot-reloads the session's warm [`ScriptRuntime`], and commits the updated
    /// script into the RAM overlay only if all checks succeed.
    pub fn put_script<F>(
        &mut self,
        path: &str,
        source: &str,
        requested_phase: Option<ScriptPhase>,
        measure_ms: F,
    ) -> McpResult<ScriptPutOutcome>
    where
        F: FnOnce(&mut dyn FnMut() -> McpResult<()>) -> (McpResult<()>, f64),
    {
        validate_script_path(path)?;

        let catalog = self.build_catalog()?;
        let validated = validate_script(path, source, Some(&catalog), &ValidatorConfig::default())?;

        let in_pre = self
            .workspace
            .config
            .scripts
            .pre_physics
            .iter()
            .any(|p| p == path);
        let in_post = self
            .workspace
            .config
            .scripts
            .post_physics
            .iter()
            .any(|p| p == path);

        let target_phase = match requested_phase {
            Some(explicit) => explicit,
            None => {
                if in_post && !in_pre {
                    ScriptPhase::PostPhysics
                } else {
                    ScriptPhase::PrePhysics
                }
            }
        };

        let phase_switched = (target_phase == ScriptPhase::PrePhysics && in_post)
            || (target_phase == ScriptPhase::PostPhysics && in_pre);

        // Warm existing runtime before measuring the single-script hot-reload when uninitialized
        // and not switching phases, so `hot_reload_ms` measures the script reload accurately.
        if self.cached_runtime.is_none() && !phase_switched {
            self.try_warm_existing_runtime(&catalog);
        }

        let mut reload_err: Option<McpError> = None;
        let (res, hot_reload_ms) = measure_ms(&mut || {
            if phase_switched {
                // Build a clean runtime reflecting the phase migration before mutating state.
                let mut staged_pre = self.workspace.config.scripts.pre_physics.clone();
                let mut staged_post = self.workspace.config.scripts.post_physics.clone();
                staged_pre.retain(|p| p != path);
                staged_post.retain(|p| p != path);
                match target_phase {
                    ScriptPhase::PrePhysics => staged_pre.push(path.to_owned()),
                    ScriptPhase::PostPhysics => staged_post.push(path.to_owned()),
                }

                let mut staged_scripts = self.scripts.clone();
                staged_scripts.insert(path.to_owned(), source.to_owned());

                let fresh_rt = build_warm_runtime(
                    &catalog,
                    &self.workspace,
                    &staged_pre,
                    &staged_post,
                    &staged_scripts,
                    path,
                    target_phase,
                    source,
                )?;
                self.cached_runtime = Some(fresh_rt);
                return Ok(());
            }

            if let Some(ref mut rt) = self.cached_runtime {
                if rt.has_script(path) {
                    rt.hot_reload(path, source)?;
                } else {
                    rt.load_script(path, target_phase, source)?;
                }
                Ok(())
            } else {
                let mut staged_scripts = self.scripts.clone();
                staged_scripts.insert(path.to_owned(), source.to_owned());
                let mut staged_pre = self.workspace.config.scripts.pre_physics.clone();
                let mut staged_post = self.workspace.config.scripts.post_physics.clone();
                if !in_pre && !in_post {
                    match target_phase {
                        ScriptPhase::PrePhysics => staged_pre.push(path.to_owned()),
                        ScriptPhase::PostPhysics => staged_post.push(path.to_owned()),
                    }
                }
                let fresh_rt = build_warm_runtime(
                    &catalog,
                    &self.workspace,
                    &staged_pre,
                    &staged_post,
                    &staged_scripts,
                    path,
                    target_phase,
                    source,
                )?;
                self.cached_runtime = Some(fresh_rt);
                Ok(())
            }
        });

        if let Err(err) = res {
            reload_err = Some(err);
        }
        if let Some(err) = reload_err {
            return Err(err);
        }

        // Commit RAM script source and phase registration atomically after VM validation succeeds.
        // Normalize line endings with `normalize_text_lf` so cross-platform agents produce
        // identical `PendingChangeSet` JSON payloads.
        let normalized_source = normalize_text_lf(source);
        self.scripts
            .insert(path.to_owned(), normalized_source.clone());
        self.script_puts.insert(path.to_owned(), normalized_source);
        if phase_switched {
            self.workspace
                .config
                .scripts
                .pre_physics
                .retain(|p| p != path);
            self.workspace
                .config
                .scripts
                .post_physics
                .retain(|p| p != path);
        }
        match target_phase {
            ScriptPhase::PrePhysics => {
                if !self
                    .workspace
                    .config
                    .scripts
                    .pre_physics
                    .iter()
                    .any(|p| p == path)
                {
                    self.workspace
                        .config
                        .scripts
                        .pre_physics
                        .push(path.to_owned());
                }
            }
            ScriptPhase::PostPhysics => {
                if !self
                    .workspace
                    .config
                    .scripts
                    .post_physics
                    .iter()
                    .any(|p| p == path)
                {
                    self.workspace
                        .config
                        .scripts
                        .post_physics
                        .push(path.to_owned());
                }
            }
        }

        Ok(ScriptPutOutcome {
            path: path.to_owned(),
            phase: target_phase,
            queried_components: validated.queried_components,
            exported_functions: validated.exported_functions,
            hot_reload_ms,
        })
    }

    /// Returns a shared reference to the session's cached [`ScriptRuntime`], if initialized.
    #[inline]
    pub fn cached_runtime(&self) -> Option<&ScriptRuntime> {
        self.cached_runtime.as_ref()
    }

    /// Inserts a [`RecordedRun`] paired with its play-time [`AssetCatalog`] snapshot under a
    /// deterministic `"run_XXXX"` identifier, evicting the oldest retained run when exceeding
    /// `max_runs_per_session`.
    pub fn insert_run_with_catalog(
        &mut self,
        run: RecordedRun,
        catalog: Arc<AssetCatalog>,
    ) -> String {
        let run_id = format!("run_{:04}", self.next_run_seq);
        self.next_run_seq = self.next_run_seq.saturating_add(1);

        self.runs.insert(run_id.clone(), (run, catalog));
        self.run_order.push_back(run_id.clone());

        while self.runs.len() > self.max_runs_per_session {
            if let Some(oldest_id) = self.run_order.pop_front() {
                self.runs.remove(&oldest_id);
            } else {
                break;
            }
        }

        run_id
    }

    /// Inserts a [`RecordedRun`] under a deterministic `"run_XXXX"` identifier using the current
    /// published [`AssetCatalog`] snapshot, evicting the oldest retained run when exceeding
    /// `max_runs_per_session`.
    pub fn insert_run(&mut self, run: RecordedRun) -> String {
        let catalog = self.asset_store.catalog_snapshot();
        self.insert_run_with_catalog(run, catalog)
    }

    /// Looks up a retained [`RecordedRun`] by `run_id`.
    pub fn get_run(&self, run_id: &str) -> McpResult<&RecordedRun> {
        self.runs
            .get(run_id)
            .map(|(run, _)| run)
            .ok_or_else(|| McpError::RunNotFound {
                session_id: self.id.0.clone(),
                run_id: run_id.to_owned(),
            })
    }

    /// Looks up a retained [`RecordedRun`] and its immutable play-time [`AssetCatalog`] snapshot
    /// by `run_id`.
    pub fn get_run_with_catalog(
        &self,
        run_id: &str,
    ) -> McpResult<(&RecordedRun, Arc<AssetCatalog>)> {
        self.runs
            .get(run_id)
            .map(|(run, catalog)| (run, Arc::clone(catalog)))
            .ok_or_else(|| McpError::RunNotFound {
                session_id: self.id.0.clone(),
                run_id: run_id.to_owned(),
            })
    }

    /// Returns the number of currently retained [`RecordedRun`]s in this session.
    #[inline]
    pub fn retained_run_count(&self) -> usize {
        self.runs.len()
    }

    fn build_catalog(&self) -> McpResult<ComponentCatalog> {
        let fixed_tick = self.workspace.config.to_fixed_tick()?;
        let clock = SimClock::from_fixed_tick(fixed_tick).map_err(tethys_argus::ArgusError::Sim)?;
        let profile: WorldProfileConfig = self.workspace.config.to_world_profile_config()?;

        let mut probe_world = World::with_seed(0);
        register_sim_defaults(&mut probe_world, clock, profile)
            .map_err(tethys_argus::ArgusError::Sim)?;
        register_script_events(&mut probe_world)?;
        if let Some(ref schema) = self.workspace.component_schema {
            schema.stage_into_world(&mut probe_world)?;
        }
        probe_world.seal().map_err(tethys_argus::ArgusError::Ecs)?;
        Ok(ComponentCatalog::from_sealed_world(
            &probe_world,
            self.workspace.component_schema.as_ref(),
        )?)
    }

    fn try_warm_existing_runtime(&mut self, catalog: &ComponentCatalog) {
        let Ok(mut rt) = ScriptRuntime::with_defaults(catalog.clone()) else {
            return;
        };
        rt.set_prefab_spawner(Box::new(self.workspace.prefab_spawner()));

        for path in &self.workspace.config.scripts.pre_physics {
            let Some(src) = self.scripts.get(path) else {
                return;
            };
            if rt.load_script(path, ScriptPhase::PrePhysics, src).is_err() {
                return;
            }
        }
        for path in &self.workspace.config.scripts.post_physics {
            let Some(src) = self.scripts.get(path) else {
                return;
            };
            if rt.load_script(path, ScriptPhase::PostPhysics, src).is_err() {
                return;
            }
        }
        self.cached_runtime = Some(rt);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_warm_runtime(
    catalog: &ComponentCatalog,
    workspace: &ProjectWorkspace,
    pre_paths: &[String],
    post_paths: &[String],
    scripts_map: &BTreeMap<String, String>,
    target_path: &str,
    target_phase: ScriptPhase,
    target_source: &str,
) -> McpResult<ScriptRuntime> {
    // Always verify target script bytecode compilation, module freeze, and phase entry function!
    let mut probe_rt = ScriptRuntime::with_defaults(catalog.clone())?;
    probe_rt.set_prefab_spawner(Box::new(workspace.prefab_spawner()));
    probe_rt.load_script(target_path, target_phase, target_source)?;

    // Attempt to build the full ordered runtime across all registered scripts; if all sibling
    // scripts are valid, cache the full runtime, otherwise cache `probe_rt` containing `target_path`.
    let mut full_rt = ScriptRuntime::with_defaults(catalog.clone())?;
    full_rt.set_prefab_spawner(Box::new(workspace.prefab_spawner()));
    let mut all_siblings_ok = true;
    'phases: for (paths, phase) in [
        (pre_paths, ScriptPhase::PrePhysics),
        (post_paths, ScriptPhase::PostPhysics),
    ] {
        for p in paths {
            if scripts_map
                .get(p)
                .is_none_or(|src| full_rt.load_script(p, phase, src).is_err())
            {
                all_siblings_ok = false;
                break 'phases;
            }
        }
    }

    if all_siblings_ok {
        Ok(full_rt)
    } else {
        Ok(probe_rt)
    }
}

struct SessionEntry {
    session: Arc<Mutex<SimSession>>,
    cancel: Arc<AtomicBool>,
    owner_transport: Option<TransportSessionId>,
}

#[derive(Default)]
struct PoolState {
    sessions: BTreeMap<SimSessionId, SessionEntry>,
    transport_leases: BTreeMap<TransportSessionId, BTreeSet<SimSessionId>>,
    live_transports: BTreeSet<TransportSessionId>,
}

impl PoolState {
    fn evict_session(&mut self, session_id: &SimSessionId) -> Option<SessionEntry> {
        let entry = self.sessions.remove(session_id)?;
        entry.cancel.store(true, Ordering::SeqCst);
        if let Some(ref owner) = entry.owner_transport
            && let Some(leased) = self.transport_leases.get_mut(owner)
        {
            leased.remove(session_id);
            if leased.is_empty() {
                self.transport_leases.remove(owner);
            }
        }
        Some(entry)
    }

    fn sweep_poisoned(&mut self) -> usize {
        let poisoned_ids: Vec<SimSessionId> = self
            .sessions
            .iter()
            .filter(|(_, entry)| entry.session.is_poisoned())
            .map(|(id, _)| id.clone())
            .collect();
        let count = poisoned_ids.len();
        for id in poisoned_ids {
            let _ = self.evict_session(&id);
        }
        count
    }
}

struct StagedIncomingPayload {
    fork_base: Arc<SharedProjectBase>,
    workspace: ProjectWorkspace,
    scripts: BTreeMap<String, String>,
    shaders: BTreeMap<String, String>,
    shader_profiles: BTreeMap<String, ShaderPipelineProfile>,
}

struct StagedChangeSetEntry {
    changeset: PendingChangeSet,
    /// Originating simulation session ID, used to prioritize eviction of abandoned proposals once
    /// the authoring session closes or its owning transport is reclaimed.
    source_session_id: SimSessionId,
    /// Optional originating transport lease ID.
    owner_transport: Option<TransportSessionId>,
    /// `true` once `source_session_id` has been closed/evicted or `owner_transport` reclaimed.
    source_closed: bool,
    /// Heavy ancestor & incoming snapshots retained ONLY while `changeset.status` is
    /// [`ChangeSetStatus::PendingReview`]; dropped immediately upon transitioning to `Approved`,
    /// `Reverted`, or `Conflict` (or upon pending-cap eviction) to enforce strictly bounded
    /// session memory.
    pending_payload: Option<StagedIncomingPayload>,
}

#[derive(Default)]
struct ChangeSetStore {
    entries: BTreeMap<String, StagedChangeSetEntry>,
    pending_order: VecDeque<String>,
    finalized_order: VecDeque<String>,
}

impl ChangeSetStore {
    fn pending_count(&self) -> usize {
        self.pending_order.len()
    }

    fn stage_pending(
        &mut self,
        changeset_id: String,
        entry: StagedChangeSetEntry,
        max_pending: usize,
    ) {
        let cap = max_pending.max(1);
        while self.pending_order.len() >= cap {
            // Prefer evicting the oldest pending entry whose originating session or transport
            // has already closed/reclaimed; otherwise evict the oldest pending entry FIFO so
            // heavy ancestor snapshots (`Arc<SharedProjectBase>`, cloned workspaces/scripts)
            // remain strictly bounded.
            let evict_idx = self
                .pending_order
                .iter()
                .position(|id| self.entries.get(id).is_some_and(|e| e.source_closed))
                .unwrap_or(0);
            if let Some(evicted_id) = self.pending_order.remove(evict_idx) {
                let _ = self.entries.remove(&evicted_id);
            }
        }
        self.entries.insert(changeset_id.clone(), entry);
        self.pending_order.push_back(changeset_id);
    }

    fn mark_session_closed(&mut self, session_id: &SimSessionId) {
        for id in &self.pending_order {
            if let Some(entry) = self.entries.get_mut(id)
                && entry.source_session_id == *session_id
            {
                entry.source_closed = true;
            }
        }
    }

    fn mark_transport_reclaimed(&mut self, transport_id: &TransportSessionId) {
        for id in &self.pending_order {
            if let Some(entry) = self.entries.get_mut(id)
                && entry.owner_transport.as_ref() == Some(transport_id)
            {
                entry.source_closed = true;
            }
        }
    }

    fn mark_all_sources_closed(&mut self) {
        for id in &self.pending_order {
            if let Some(entry) = self.entries.get_mut(id) {
                entry.source_closed = true;
            }
        }
    }

    fn mark_finalized(&mut self, changeset_id: &str) {
        if let Some(pos) = self.pending_order.iter().position(|id| id == changeset_id) {
            let _ = self.pending_order.remove(pos);
        }
        let Some(entry) = self.entries.get_mut(changeset_id) else {
            return;
        };
        entry.pending_payload = None;
        if !self.finalized_order.iter().any(|id| id == changeset_id) {
            self.finalized_order.push_back(changeset_id.to_owned());
        }
        while self.finalized_order.len() > MAX_RETAINED_COMMITTED_CHANGESETS {
            if let Some(oldest_id) = self.finalized_order.pop_front()
                && self
                    .entries
                    .get(&oldest_id)
                    .is_some_and(|e| e.changeset.status != ChangeSetStatus::PendingReview)
            {
                self.entries.remove(&oldest_id);
            }
        }
    }
}

/// Thread-safe bounded Copy-on-Write RAM [`SimSession`] pool (`32` sessions by default).
///
/// Holds the pool mutex only for brief `O(log N)` table lookups so concurrent sessions run
/// `critic.play`, `critic.check`, `scene.patch`, and `script.put` completely in parallel without
/// cross-session lock contention. Commits serialize on a dedicated `commit_lock` without blocking
/// read-only queries or playtests.
pub struct SessionPool {
    head: RwLock<Arc<SharedProjectBase>>,
    asset_store: Arc<AssetStore>,
    shader_compiler: Arc<Mutex<SlangShaderCompiler<DynamicSlangBackend>>>,
    commit_lock: Mutex<()>,
    max_sessions: usize,
    max_runs_per_session: usize,
    next_session_seq: AtomicU64,
    next_transport_seq: AtomicU64,
    next_changeset_seq: AtomicU64,
    state: Mutex<PoolState>,
    changesets: Mutex<ChangeSetStore>,
    renderer: Mutex<Option<OffscreenScreenshotEngine>>,
    renderer_initialized: AtomicBool,
}

impl fmt::Debug for SessionPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let head = self.head();
        f.debug_struct("SessionPool")
            .field("head_rev", &head.base_rev)
            .field("max_sessions", &self.max_sessions)
            .field("max_runs_per_session", &self.max_runs_per_session)
            .field("active_sessions", &self.active_sessions())
            .field("renderer_initialized", &self.has_initialized_renderer())
            .finish()
    }
}

impl SessionPool {
    /// Creates a [`SessionPool`] with [`DEFAULT_MAX_SESSIONS`] (`32`) and
    /// [`DEFAULT_MAX_RUNS_PER_SESSION`] (`16`).
    pub fn new(base: Arc<SharedProjectBase>) -> Arc<Self> {
        Self::with_limits(base, DEFAULT_MAX_SESSIONS, DEFAULT_MAX_RUNS_PER_SESSION)
    }

    /// Creates a [`SessionPool`] with custom `max_sessions` and `max_runs_per_session` limits.
    pub fn with_limits(
        base: Arc<SharedProjectBase>,
        max_sessions: usize,
        max_runs_per_session: usize,
    ) -> Arc<Self> {
        let asset_store = Arc::clone(&base.asset_store);
        let shader_compiler = Arc::clone(&base.shader_compiler);
        Arc::new(Self {
            head: RwLock::new(base),
            asset_store,
            shader_compiler,
            commit_lock: Mutex::new(()),
            max_sessions,
            max_runs_per_session: max_runs_per_session.max(1),
            next_session_seq: AtomicU64::new(1),
            next_transport_seq: AtomicU64::new(1),
            next_changeset_seq: AtomicU64::new(1),
            state: Mutex::new(PoolState::default()),
            changesets: Mutex::new(ChangeSetStore::default()),
            renderer: Mutex::new(None),
            renderer_initialized: AtomicBool::new(false),
        })
    }

    /// Returns `true` if the lazy offscreen `wgpu` screenshot engine has been initialized for
    /// this pool (`false` on all purely headless sessions and failed pre-GPU validations).
    #[inline]
    pub fn has_initialized_renderer(&self) -> bool {
        self.renderer_initialized.load(Ordering::Acquire)
    }

    /// Returns the number of cached custom shader render pipelines currently retained by the
    /// pool's lazy [`OffscreenScreenshotEngine`] (`0` if uninitialized).
    pub fn custom_pipeline_cache_len(&self) -> usize {
        let guard = self.renderer.lock().unwrap_or_else(PoisonError::into_inner);
        guard
            .as_ref()
            .map_or(0, OffscreenScreenshotEngine::custom_pipeline_cache_len)
    }

    /// Acquires the lazy offscreen [`OffscreenScreenshotEngine`], constructing it on first valid
    /// use (or recovering cleanly if the mutex was previously poisoned) and executing `f`.
    ///
    /// Callers MUST release any [`SimSession`] lock before invoking this method.
    pub(crate) fn with_offscreen_renderer<T, F>(
        &self,
        width: u32,
        height: u32,
        f: F,
    ) -> McpResult<T>
    where
        F: FnOnce(&mut OffscreenScreenshotEngine) -> McpResult<T>,
    {
        let mut guard = match self.renderer.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                let mut g = poisoned.into_inner();
                *g = None;
                self.renderer_initialized.store(false, Ordering::Release);
                self.renderer.clear_poison();
                g
            }
        };

        if guard.is_none() {
            let engine = OffscreenScreenshotEngine::new(width, height)?;
            *guard = Some(engine);
            self.renderer_initialized.store(true, Ordering::Release);
        }

        let engine = guard.as_mut().ok_or_else(|| McpError::Internal {
            reason: "offscreen screenshot renderer missing after initialization".to_owned(),
        })?;
        f(engine)
    }

    /// Atomically snapshots the current latest committed `head` [`SharedProjectBase`].
    #[inline]
    pub fn head(&self) -> Arc<SharedProjectBase> {
        self.head
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Alias for [`Self::head`]: returns an `Arc` snapshot of the latest committed
    /// [`SharedProjectBase`].
    #[inline]
    pub fn base(&self) -> Arc<SharedProjectBase> {
        self.head()
    }

    /// Returns a shared reference to the backing [`AssetStore`].
    #[inline]
    pub fn asset_store(&self) -> &Arc<AssetStore> {
        &self.asset_store
    }

    /// Atomically snapshots the current published `Arc<AssetCatalog>`.
    #[inline]
    pub fn asset_catalog_snapshot(&self) -> Arc<AssetCatalog> {
        self.asset_store.catalog_snapshot()
    }

    /// Returns a clone of the metadata for a staged ChangeSet if retained in memory.
    pub fn get_staged_changeset(&self, changeset_id: &str) -> Option<PendingChangeSet> {
        let store = self.lock_changesets();
        store.entries.get(changeset_id).map(|e| e.changeset.clone())
    }

    /// Returns the maximum number of concurrently retained `PendingReview` ChangeSet entries
    /// allowed in memory before oldest (preferring closed/reclaimed sources) entries are evicted.
    #[inline]
    pub fn max_pending_changesets(&self) -> usize {
        self.max_sessions.max(MAX_PENDING_CHANGESETS)
    }

    /// Returns the current number of staged `PendingReview` ChangeSet entries held in memory.
    pub fn pending_changeset_count(&self) -> usize {
        let store = self.lock_changesets();
        store.pending_count()
    }

    /// Returns the configured maximum concurrent [`SimSession`] capacity.
    #[inline]
    pub fn max_sessions(&self) -> usize {
        self.max_sessions
    }

    /// Returns the configured maximum retained [`RecordedRun`] count per [`SimSession`].
    #[inline]
    pub fn max_runs_per_session(&self) -> usize {
        self.max_runs_per_session
    }

    /// Returns the current number of active (non-poisoned) [`SimSession`]s in the pool.
    pub fn active_sessions(&self) -> usize {
        let mut guard = self.lock_state();
        let _ = guard.sweep_poisoned();
        guard.sessions.len()
    }

    /// Allocates a cryptographically unguessable 128-bit HTTP [`TransportSessionId`] formatted as
    /// `"mcp_http_<32 lowercase hex chars>"`.
    pub fn allocate_http_transport_id(&self) -> TransportSessionId {
        #[cfg(unix)]
        {
            use std::io::Read;
            let mut bytes = [0u8; 16];
            if let Ok(mut file) = std::fs::File::open("/dev/urandom")
                && file.read_exact(&mut bytes).is_ok()
            {
                return TransportSessionId(format!("mcp_http_{}", encode_hex_lower_16(&bytes)));
            }
        }

        let seq = self.next_transport_seq.fetch_add(1, Ordering::SeqCst);
        let mut hasher = StateHasher::new();
        hasher.update_bytes(b"tethys.mcp.http_session_id.v1");
        hasher.update_u64(u64::from(std::process::id()));
        hasher.update_u64(seq);
        hasher.update_u64(std::ptr::from_ref(self) as usize as u64);
        hasher.update_u64(std::ptr::from_ref(&seq) as usize as u64);
        hasher.update_u64(crate::monotonic_now_ms());
        let hex = hasher.finish().to_hex();
        TransportSessionId(format!("mcp_http_{}", &hex[..32]))
    }

    /// Allocates a unique [`TransportSessionId`] with the given transport `prefix` (e.g. `"stdio"`
    /// or `"http"`).
    ///
    /// HTTP transport IDs (`"http"`) use 128 bits of OS entropy (`mcp_http_<32 hex chars>`), while
    /// local stdio transport IDs remain sequential (`mcp_stdio_{seq:04}`).
    pub fn allocate_transport_id(&self, prefix: &str) -> TransportSessionId {
        if prefix == "http" {
            return self.allocate_http_transport_id();
        }
        let seq = self.next_transport_seq.fetch_add(1, Ordering::SeqCst);
        TransportSessionId(format!("mcp_{prefix}_{seq:04}"))
    }

    /// Registers `transport_id` as an active live transport permitted to fork and own
    /// [`SimSession`]s until [`SessionPool::reclaim_transport`] or
    /// [`SessionPool::reclaim_all_sessions`] is called.
    pub fn register_transport(&self, transport_id: &TransportSessionId) {
        let mut state = self.lock_state();
        state.live_transports.insert(transport_id.clone());
    }

    /// Returns the number of currently registered live transports in the pool.
    pub fn live_transport_count(&self) -> usize {
        let state = self.lock_state();
        state.live_transports.len()
    }

    /// Forks a new Copy-on-Write [`SimSession`] from the latest committed `head`
    /// [`SharedProjectBase`], validating optional `base_rev` and `scene`, enforcing
    /// `max_sessions`, and optionally binding ownership to `owner_transport` for automatic
    /// disconnect reclamation.
    pub fn fork_session(
        &self,
        expected_base_rev: Option<&str>,
        requested_scene: Option<&str>,
        owner_transport: Option<TransportSessionId>,
    ) -> McpResult<(SimSessionId, String, String)> {
        let head = self.head();
        if let Some(expected) = expected_base_rev
            && expected != head.base_rev
        {
            return Err(McpError::BaseRevMismatch {
                expected: expected.to_owned(),
                actual: head.base_rev.clone(),
            });
        }

        let active_scene = Self::resolve_fork_scene_for_base(&head, requested_scene)?;

        // Fast pre-check under a brief pool lock before cloning workspace/scripts so full pools
        // or non-live transports fail immediately without unnecessary CoW allocation.
        {
            let mut state = self.lock_state();
            let _ = state.sweep_poisoned();

            if let Some(ref tid) = owner_transport
                && !state.live_transports.contains(tid)
            {
                return Err(McpError::SessionNotFound {
                    session_id: tid.0.clone(),
                });
            }

            let active_count = state.sessions.len();
            if active_count >= self.max_sessions {
                return Err(McpError::SessionPoolFull {
                    active: active_count,
                    max: self.max_sessions,
                });
            }
        }

        // Perform workspace/script cloning outside the global pool mutex so concurrent session
        // lookups are never blocked by `session.fork`.
        let seq = self.next_session_seq.fetch_add(1, Ordering::SeqCst);
        let session_id = SimSessionId(format!("sim_{seq:04}"));
        let cancel = Arc::new(AtomicBool::new(false));
        let fork_rev = head.base_rev.clone();
        let session = SimSession::new(
            session_id.clone(),
            head,
            active_scene.clone(),
            self.max_runs_per_session,
            Arc::clone(&cancel),
        );
        let session_arc = Arc::new(Mutex::new(session));

        // Atomically re-verify transport liveness and capacity under the pool lock before commit.
        let mut state = self.lock_state();
        let _ = state.sweep_poisoned();

        if let Some(ref tid) = owner_transport
            && !state.live_transports.contains(tid)
        {
            cancel.store(true, Ordering::SeqCst);
            return Err(McpError::SessionNotFound {
                session_id: tid.0.clone(),
            });
        }

        let active_count = state.sessions.len();
        if active_count >= self.max_sessions {
            cancel.store(true, Ordering::SeqCst);
            return Err(McpError::SessionPoolFull {
                active: active_count,
                max: self.max_sessions,
            });
        }

        if let Some(ref transport_id) = owner_transport {
            state
                .transport_leases
                .entry(transport_id.clone())
                .or_default()
                .insert(session_id.clone());
        }

        state.sessions.insert(
            session_id.clone(),
            SessionEntry {
                session: session_arc,
                cancel,
                owner_transport,
            },
        );

        Ok((session_id, fork_rev, active_scene))
    }

    /// Closes an active [`SimSession`] owned by `caller_transport`, setting its cooperative
    /// cancellation flag and immediately releasing its pool slot.
    pub fn close_session(
        &self,
        session_id: &SimSessionId,
        caller_transport: Option<&TransportSessionId>,
    ) -> McpResult<()> {
        {
            let mut state = self.lock_state();
            let is_owner = state
                .sessions
                .get(session_id)
                .is_some_and(|entry| entry.owner_transport.as_ref() == caller_transport);
            if !is_owner {
                return Err(McpError::SessionNotFound {
                    session_id: session_id.0.clone(),
                });
            }
            let _ = state.evict_session(session_id);
        }
        self.lock_changesets().mark_session_closed(session_id);
        Ok(())
    }

    /// Cancels and reclaims all [`SimSession`]s leased to `transport_id`, removes `transport_id`
    /// from the live transport set so concurrent in-flight `fork_session` calls cannot leak a
    /// zombie session, immediately frees their pool slots, and returns the number of reclaimed
    /// sessions.
    pub fn reclaim_transport(&self, transport_id: &TransportSessionId) -> usize {
        let reclaimed = {
            let mut state = self.lock_state();
            state.live_transports.remove(transport_id);
            let mut reclaimed = 0usize;

            if let Some(owned_ids) = state.transport_leases.remove(transport_id) {
                for sim_id in owned_ids {
                    if let Some(entry) = state.sessions.remove(&sim_id) {
                        entry.cancel.store(true, Ordering::SeqCst);
                        reclaimed += 1;
                    }
                }
            }

            // Defensive sweep in case any entry carries `owner_transport == Some(transport_id)`.
            let residual: Vec<SimSessionId> = state
                .sessions
                .iter()
                .filter(|(_, entry)| entry.owner_transport.as_ref() == Some(transport_id))
                .map(|(id, _)| id.clone())
                .collect();
            for sim_id in residual {
                if let Some(entry) = state.sessions.remove(&sim_id) {
                    entry.cancel.store(true, Ordering::SeqCst);
                    reclaimed += 1;
                }
            }

            reclaimed
        };

        self.lock_changesets()
            .mark_transport_reclaimed(transport_id);
        reclaimed
    }

    /// Cancels and drains ALL active [`SimSession`] entries in the pool directly (setting
    /// `cancel = true` on every entry and clearing all live transport registrations), returning
    /// the number of drained sessions.
    pub fn reclaim_all_sessions(&self) -> usize {
        let count = {
            let mut state = self.lock_state();
            let drained = core::mem::take(&mut state.sessions);
            let count = drained.len();
            state.transport_leases.clear();
            state.live_transports.clear();
            for (_, entry) in drained {
                entry.cancel.store(true, Ordering::SeqCst);
            }
            count
        };
        self.lock_changesets().mark_all_sources_closed();
        count
    }

    /// Looks up `session_id` under a brief pool lock (enforcing per-transport ownership against
    /// `caller_transport`), drops the pool lock immediately, locks ONLY the target session's
    /// `Mutex<SimSession>`, and executes `f`.
    ///
    /// If the target session's mutex was poisoned by a prior panic — or if `f` itself panics —
    /// the session is cancelled, cleanly evicted from the pool so the 16-slot capacity never leaks,
    /// and a structured [`McpError::Internal`] (`ERR_INTERNAL`) is returned.
    pub fn with_session<T, F>(
        &self,
        session_id: &SimSessionId,
        caller_transport: Option<&TransportSessionId>,
        f: F,
    ) -> McpResult<T>
    where
        F: FnOnce(&mut SimSession, &Arc<AtomicBool>) -> McpResult<T>,
    {
        let (session_arc, cancel_arc) = {
            let state = self.lock_state();
            let entry = state
                .sessions
                .get(session_id)
                .filter(|entry| entry.owner_transport.as_ref() == caller_transport)
                .ok_or_else(|| McpError::SessionNotFound {
                    session_id: session_id.0.clone(),
                })?;
            (Arc::clone(&entry.session), Arc::clone(&entry.cancel))
        };

        if session_arc.is_poisoned() {
            self.evict_if_matching(session_id, &session_arc);
            return Err(McpError::Internal {
                reason: format!(
                    "session '{}' mutex was poisoned and has been evicted",
                    session_id.0
                ),
            });
        }

        let guard = match session_arc.lock() {
            Ok(g) => g,
            Err(_poisoned) => {
                self.evict_if_matching(session_id, &session_arc);
                return Err(McpError::Internal {
                    reason: format!(
                        "session '{}' mutex was poisoned and has been evicted",
                        session_id.0
                    ),
                });
            }
        };

        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let mut session_guard = guard;
            f(&mut session_guard, &cancel_arc)
        }));

        match outcome {
            Ok(res) => res,
            Err(_panic_payload) => {
                cancel_arc.store(true, Ordering::SeqCst);
                self.evict_if_matching(session_id, &session_arc);
                Err(McpError::Internal {
                    reason: format!(
                        "panic caught while executing on session '{}'; session evicted",
                        session_id.0
                    ),
                })
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn raw_session_mutex(
        &self,
        session_id: &SimSessionId,
    ) -> Option<Arc<Mutex<SimSession>>> {
        let state = self.lock_state();
        state
            .sessions
            .get(session_id)
            .map(|e| Arc::clone(&e.session))
    }

    fn evict_if_matching(&self, session_id: &SimSessionId, target_arc: &Arc<Mutex<SimSession>>) {
        let evicted = {
            let mut state = self.lock_state();
            let matches = state
                .sessions
                .get(session_id)
                .is_some_and(|e| Arc::ptr_eq(&e.session, target_arc));
            if matches {
                let _ = state.evict_session(session_id);
                true
            } else {
                false
            }
        };
        if evicted {
            self.lock_changesets().mark_session_closed(session_id);
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_changesets(&self) -> std::sync::MutexGuard<'_, ChangeSetStore> {
        self.changesets
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn resolve_fork_scene_for_base(
        base: &SharedProjectBase,
        requested_scene: Option<&str>,
    ) -> McpResult<String> {
        if let Some(target) = requested_scene {
            let (scene_dir, _) = base.workspace.lookup_scene(target).ok_or_else(|| {
                McpError::Scene(Box::new(tethys_scene::SceneError::new(
                    tethys_scene::SceneErrorCode::ErrSceneNotFound,
                    "/scene",
                    format!("scene '{target}' not found in workspace"),
                )))
            })?;
            return Ok(scene_dir.to_owned());
        }

        if let Some(ref entry_scene) = base.workspace.config.entry_scene
            && let Some((scene_dir, _)) = base.workspace.lookup_scene(entry_scene)
        {
            return Ok(scene_dir.to_owned());
        }

        if let Some(first_scene) = base.workspace.scenes.keys().next() {
            return Ok(first_scene.clone());
        }

        Ok(String::new())
    }

    /// Validates a [`SimSession`] overlay with `critic.check`, verifies optional
    /// `critic_report_id`, runs a dry-run 3-way semantic + text merge against `head` followed by
    /// post-merge `critic.check`, atomically spools `<changeset_id>.changeset.json` under
    /// `.tethys/changesets/` (when disk-backed) with zero workspace file writes, and stages the
    /// pending ChangeSet in the pool.
    pub fn propose_changeset(
        &self,
        session_id: &SimSessionId,
        caller_transport: Option<&TransportSessionId>,
        summary: String,
        critic_report_id: Option<&str>,
        agent_id: Option<String>,
    ) -> McpResult<ChangeSetProposeOutcome> {
        // 1. Snapshot the session's overlay and optional passing playtest summary under a brief
        //    session lock, then release the session lock before heavy validation/merge work.
        let (
            fork_base,
            base_rev,
            incoming_workspace,
            incoming_scripts,
            incoming_shaders,
            scene_patches,
            script_puts,
            shader_puts,
            shader_profiles,
            critic_play,
        ) = self.with_session(session_id, caller_transport, |session, _cancel| {
            let play_summary = if let Some(run_id) = critic_report_id {
                let run = session.get_run(run_id)?;
                if !run.report.passed {
                    return Err(McpError::InvalidParams {
                        reason: format!(
                            "critic.play run '{run_id}' did not pass ({} failed assertion(s)); \
                             cannot propose a failing playtest report",
                            run.report.failed_assertions.len()
                        ),
                    });
                }
                Some(build_critic_play_summary(run_id, &run.report))
            } else {
                None
            };

            let shader_profiles: BTreeMap<String, ShaderPipelineProfile> = session
                .compiled_shaders
                .iter()
                .map(|(path, artifact)| (path.clone(), artifact.profile))
                .collect();

            Ok((
                Arc::clone(&session.fork_base),
                session.base_rev.clone(),
                session.workspace.clone(),
                session.scripts.clone(),
                session.shaders.clone(),
                session.scene_patches.clone(),
                session.script_puts.clone(),
                session.shader_puts.clone(),
                shader_profiles,
                play_summary,
            ))
        })?;

        let catalog = self.asset_catalog_snapshot();
        let validator = SlangPreFlightValidator::new(Arc::clone(&self.shader_compiler))
            .with_profiles(shader_profiles.clone());

        // 2. Run `critic.check` on the session's own overlay. Any error rejects with ZERO staging
        //    and ZERO disk writes.
        let _overlay_check = run_critic_check_gate(
            &incoming_workspace,
            &incoming_scripts,
            &incoming_shaders,
            catalog.as_ref(),
            &validator,
        )?;

        // 3. Dry-run 3-way semantic + text merge against the latest `head` snapshot.
        let current_head = self.head();
        let ThreeWayMergeBundle {
            workspace: merged_workspace,
            scripts: merged_scripts,
            shaders: merged_shaders,
            merged_automatically,
        } = run_three_way_merge(
            &fork_base,
            &current_head,
            &incoming_workspace,
            &incoming_scripts,
            &incoming_shaders,
        )?;

        // 4. Post-merge `critic.check` on the dry-run merged state.
        let post_merge_check = run_critic_check_gate(
            &merged_workspace,
            &merged_scripts,
            &merged_shaders,
            catalog.as_ref(),
            &validator,
        )?;

        // 5. Build & validate `PendingChangeSet` before touching disk or pool state.
        let incoming_rev = incoming_workspace.revision_hash()?;
        let incoming_scripts_digest = blake3_scripts_digest(&incoming_scripts);
        let incoming_shaders_digest = blake3_shaders_digest(&incoming_shaders);
        let seq = self.next_changeset_seq.fetch_add(1, Ordering::SeqCst);
        let changeset_id = allocate_changeset_id(
            seq,
            &base_rev,
            &incoming_rev,
            &incoming_scripts_digest,
            &incoming_shaders_digest,
            &summary,
            agent_id.as_deref(),
        );

        let changeset = PendingChangeSet {
            schema_version: CHANGESET_SCHEMA_VERSION,
            changeset_id: changeset_id.clone(),
            base_rev: base_rev.clone(),
            base_scripts_digest: Some(fork_base.scripts_digest.clone()),
            summary,
            status: ChangeSetStatus::PendingReview,
            critic_check: Some(post_merge_check.clone()),
            critic_play: critic_play.clone(),
            scene_patches,
            script_puts,
            removed_scripts: BTreeSet::new(),
            approved_rev: None,
            approved_scripts_digest: None,
            agent_id,
            base_shaders_digest: Some(fork_base.shaders_digest.clone()),
            shader_puts,
            removed_shaders: BTreeSet::new(),
            approved_shaders_digest: None,
            conflicts: Vec::new(),
        };
        changeset.validate_invariants()?;

        // 6. Atomically spool `<changeset_id>.changeset.json` under `.tethys/changesets/` when
        //    disk-backed. NEVER write or touch any workspace game file during propose!
        if let Some(ref project_root) = current_head.project_root {
            let _ = spool_changeset_atomic(project_root, &changeset)?;
        }

        // 7. Stage pending entry in memory with bounded pending-queue eviction.
        {
            let max_pending = self.max_pending_changesets();
            let mut store = self.lock_changesets();
            store.stage_pending(
                changeset_id.clone(),
                StagedChangeSetEntry {
                    changeset,
                    source_session_id: session_id.clone(),
                    owner_transport: caller_transport.cloned(),
                    source_closed: false,
                    pending_payload: Some(StagedIncomingPayload {
                        fork_base,
                        workspace: incoming_workspace,
                        scripts: incoming_scripts,
                        shaders: incoming_shaders,
                        shader_profiles,
                    }),
                },
                max_pending,
            );
        }

        Ok(ChangeSetProposeOutcome {
            changeset_id,
            status: ChangeSetStatus::PendingReview,
            base_rev,
            head_rev: current_head.base_rev.clone(),
            merged_automatically,
            critic_check: post_merge_check,
            critic_play,
        })
    }

    /// Serializes on `commit_lock`, reconciles on-disk authority (reloading a fresh `head` if an
    /// external process mutated workspace/scripts/shaders on disk), re-runs 3-way semantic + text
    /// merge and post-merge `critic.check`, atomically persists merged workspace/scripts/shaders
    /// and ChangeSet metadata with full rollback on I/O failure, publishes the new `head`, and
    /// immediately drops heavy ancestor snapshots to maintain bounded session memory.
    pub fn commit_changeset(
        &self,
        changeset_id: &str,
        persist_to_disk: Option<bool>,
    ) -> McpResult<ChangeSetCommitOutcome> {
        let _commit_guard = self
            .commit_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);

        let mut current_head = self.head();

        // Disk-backed pools enforce disk authority: permitting a RAM-only commit (`persist_to_disk
        // = false`) would advance in-memory `head` ahead of disk, causing the next persisting
        // commit to reload disk and silently drop the unpersisted commit during 3-way merge.
        if persist_to_disk == Some(false) && current_head.project_root.is_some() {
            return Err(McpError::InvalidParams {
                reason: "persist_to_disk=false is forbidden on disk-backed workspaces because \
                         disk-backed pools enforce disk authority; use an in-memory SessionPool \
                         or changeset.propose for RAM-only staging"
                    .to_owned(),
            });
        }

        // 1. Look up staged pending ChangeSet and clone payload without holding `changesets` lock
        //    across disk I/O, merge, or `critic.check`.
        let (
            staged_changeset,
            fork_base,
            incoming_workspace,
            incoming_scripts,
            incoming_shaders,
            shader_profiles,
        ) = {
            let store = self.lock_changesets();
            let entry =
                store
                    .entries
                    .get(changeset_id)
                    .ok_or_else(|| McpError::ChangeSetNotFound {
                        changeset_id: changeset_id.to_owned(),
                    })?;
            if entry.changeset.status != ChangeSetStatus::PendingReview {
                return Err(McpError::InvalidParams {
                    reason: format!(
                        "changeset '{changeset_id}' cannot be committed from status '{:?}' \
                         (expected 'PendingReview')",
                        entry.changeset.status
                    ),
                });
            }
            let payload = entry
                .pending_payload
                .as_ref()
                .ok_or_else(|| McpError::Internal {
                    reason: format!("pending changeset '{changeset_id}' is missing staged payload"),
                })?;
            (
                entry.changeset.clone(),
                Arc::clone(&payload.fork_base),
                payload.workspace.clone(),
                payload.scripts.clone(),
                payload.shaders.clone(),
                payload.shader_profiles.clone(),
            )
        };

        let should_persist = persist_to_disk.unwrap_or(true);

        // 1a. Cross-Process Commit Lock: when disk-backed, acquire `<root>/.tethys/commit.lock`
        //     BEFORE reading on-disk spool/workspace/scripts/shaders and hold the RAII guard
        //     across the entire read -> reload -> 3-way merge -> critic.check -> atomic disk
        //     persist -> spool status update -> head publication critical section.
        let _workspace_commit_lock = if let Some(ref project_root) = current_head.project_root {
            Some(WorkspaceCommitLock::acquire(project_root)?)
        } else {
            None
        };

        // 1b. Cross-Process Spool Status Check: when disk-backed, re-read
        //     `.tethys/changesets/<id>.changeset.json` before doing any merge or file writes. If
        //     an external reviewer (e.g. `tethys-player`) already marked the ChangeSet `Reverted`,
        //     `Approved`, or `Conflict` on disk — or deleted the spool file to discard it —
        //     synchronize in-memory state (releasing heavy snapshots) and refuse to commit without
        //     touching workspace files or overwriting/recreating the spool file.
        if let Some(ref project_root) = current_head.project_root {
            self.ensure_spooled_changeset_still_pending(project_root, changeset_id)?;
        }

        // 2. Cross-Process Disk Authority Check: when disk-backed and persisting, inspect on-disk
        //    workspace/scripts/shaders fingerprint. If an external process (e.g. `tethys-player`)
        //    modified disk since our last `head`, reload a fresh `SharedProjectBase` from disk
        //    and publish it as `head` BEFORE running 3-way merge!
        if should_persist && let Some(ref project_root) = current_head.project_root {
            let disk_workspace = ProjectWorkspace::load_from_dir(project_root)?;
            let disk_scripts = collect_project_luau_scripts(project_root)?;
            let disk_shaders = collect_project_slang_shaders(project_root)?;

            let disk_rev = disk_workspace.revision_hash()?;
            let disk_scripts_digest = blake3_scripts_digest(&disk_scripts);
            let disk_shaders_digest = blake3_shaders_digest(&disk_shaders);

            if disk_rev != current_head.base_rev
                || disk_scripts_digest != current_head.scripts_digest
                || disk_shaders_digest != current_head.shaders_digest
            {
                let fresh_head = SharedProjectBase::rebuild_from_parts(
                    disk_workspace,
                    disk_scripts,
                    disk_shaders,
                    Some(project_root.clone()),
                    Arc::clone(&self.asset_store),
                    Arc::clone(&self.shader_compiler),
                )?;
                {
                    let mut head_guard = self.head.write().unwrap_or_else(PoisonError::into_inner);
                    *head_guard = Arc::clone(&fresh_head);
                }
                current_head = fresh_head;
            }
        }

        // 3. Re-run 3-way semantic + text merge against `current_head`.
        let ThreeWayMergeBundle {
            workspace: merged_workspace,
            scripts: merged_scripts,
            shaders: merged_shaders,
            merged_automatically,
        } = match run_three_way_merge(
            &fork_base,
            &current_head,
            &incoming_workspace,
            &incoming_scripts,
            &incoming_shaders,
        ) {
            Ok(merged) => merged,
            Err(McpError::MergeConflict {
                base_rev,
                head_rev,
                conflicts,
            }) => {
                // Mark staged ChangeSet `Conflict`, record structured conflicts, and drop
                // heavy ancestor snapshots immediately with ZERO disk writes!
                let mut store = self.lock_changesets();
                if let Some(entry) = store.entries.get_mut(changeset_id) {
                    entry.changeset.status = ChangeSetStatus::Conflict;
                    entry.changeset.conflicts = conflicts.clone();
                }
                store.mark_finalized(changeset_id);
                return Err(McpError::MergeConflict {
                    base_rev,
                    head_rev,
                    conflicts,
                });
            }
            Err(other) => return Err(other),
        };

        // 4. Re-run `critic.check` on the post-merge workspace + scripts + shaders.
        let catalog = self.asset_catalog_snapshot();
        let validator = SlangPreFlightValidator::new(Arc::clone(&self.shader_compiler))
            .with_profiles(shader_profiles);
        let post_merge_check = run_critic_check_gate(
            &merged_workspace,
            &merged_scripts,
            &merged_shaders,
            catalog.as_ref(),
            &validator,
        )?;

        // 5. Build the new `SharedProjectBase` and approved metadata BEFORE touching disk so any
        //    validation or collider-build failure performs zero disk writes.
        let new_head = SharedProjectBase::rebuild_from_parts(
            merged_workspace,
            merged_scripts,
            merged_shaders,
            current_head.project_root.clone(),
            Arc::clone(&self.asset_store),
            Arc::clone(&self.shader_compiler),
        )?;

        let prev_head_rev = current_head.base_rev.clone();
        let new_head_rev = new_head.base_rev.clone();
        let base_rev = staged_changeset.base_rev.clone();

        let mut approved_changeset = staged_changeset;
        approved_changeset.status = ChangeSetStatus::Approved;
        approved_changeset.approved_rev = Some(new_head_rev.clone());
        approved_changeset.approved_scripts_digest = Some(new_head.scripts_digest.clone());
        approved_changeset.approved_shaders_digest = Some(new_head.shaders_digest.clone());
        approved_changeset.critic_check = Some(post_merge_check.clone());
        approved_changeset.conflicts.clear();
        approved_changeset.validate_invariants()?;

        // 6. Re-check on-disk spool status immediately before persisting (narrowing the
        //    cross-process external-revert window under `commit_lock`), then atomically persist
        //    merged workspace + scripts + shaders + approved ChangeSet metadata to disk (with
        //    full rollback to `current_head` on any mid-commit I/O error).
        let persisted_to_disk =
            if should_persist && let Some(ref project_root) = current_head.project_root {
                self.ensure_spooled_changeset_still_pending(project_root, changeset_id)?;
                persist_commit_to_disk_with_rollback(
                    project_root,
                    &current_head,
                    &new_head,
                    &approved_changeset,
                )?;
                true
            } else {
                false
            };

        // 7. Publish the new `Arc<SharedProjectBase>` as `pool.head`, mark ChangeSet `Approved`,
        //    and immediately release heavy ancestor snapshots.
        {
            let mut head_guard = self.head.write().unwrap_or_else(PoisonError::into_inner);
            *head_guard = new_head;
        }
        {
            let mut store = self.lock_changesets();
            if let Some(entry) = store.entries.get_mut(changeset_id) {
                entry.changeset = approved_changeset;
            }
            store.mark_finalized(changeset_id);
        }

        Ok(ChangeSetCommitOutcome {
            changeset_id: changeset_id.to_owned(),
            status: ChangeSetStatus::Approved,
            base_rev,
            prev_head_rev,
            head_rev: new_head_rev,
            merged_automatically,
            persisted_to_disk,
            critic_check: post_merge_check,
        })
    }

    fn ensure_spooled_changeset_still_pending(
        &self,
        project_root: &Path,
        changeset_id: &str,
    ) -> McpResult<()> {
        match read_spooled_changeset_if_exists(project_root, changeset_id)? {
            Some(disk_cs) => {
                if disk_cs.status != ChangeSetStatus::PendingReview {
                    {
                        let mut store = self.lock_changesets();
                        if let Some(entry) = store.entries.get_mut(changeset_id) {
                            entry.changeset.status = disk_cs.status;
                            if disk_cs.approved_rev.is_some() {
                                entry.changeset.approved_rev = disk_cs.approved_rev;
                            }
                            if disk_cs.approved_scripts_digest.is_some() {
                                entry.changeset.approved_scripts_digest =
                                    disk_cs.approved_scripts_digest;
                            }
                            if disk_cs.approved_shaders_digest.is_some() {
                                entry.changeset.approved_shaders_digest =
                                    disk_cs.approved_shaders_digest;
                            }
                            if !disk_cs.conflicts.is_empty() {
                                entry.changeset.conflicts = disk_cs.conflicts;
                            }
                        }
                        store.mark_finalized(changeset_id);
                    }
                    return Err(McpError::InvalidParams {
                        reason: format!(
                            "changeset '{changeset_id}' cannot be committed because on-disk spool status \
                             is '{:?}' (expected 'PendingReview')",
                            disk_cs.status
                        ),
                    });
                }
                Ok(())
            }
            None => {
                {
                    let mut store = self.lock_changesets();
                    if let Some(entry) = store.entries.get_mut(changeset_id) {
                        entry.changeset.status = ChangeSetStatus::Reverted;
                        entry.changeset.conflicts.clear();
                    }
                    store.mark_finalized(changeset_id);
                }
                Err(McpError::InvalidParams {
                    reason: format!(
                        "changeset '{changeset_id}' cannot be committed because its spooled file \
                         '{DEFAULT_CHANGESETS_DIR}/{changeset_id}.changeset.json' was deleted from disk"
                    ),
                })
            }
        }
    }
}

fn build_critic_play_summary(run_id: &str, report: &tethys_argus::PlayReport) -> CriticPlaySummary {
    let mut assertions_passed = 0usize;
    let mut assertions_failed = 0usize;
    for seed_res in &report.seed_results {
        for assertion in &seed_res.assertions {
            if assertion.passed {
                assertions_passed += 1;
            } else {
                assertions_failed += 1;
            }
        }
    }
    CriticPlaySummary {
        passed: report.passed,
        run_id: Some(run_id.to_owned()),
        seeds_run: report.seeds_run,
        ticks_executed: report.total_ticks,
        assertions_passed,
        assertions_failed,
        summary: format!(
            "critic.play passed ({} seed(s), {} tick(s), {} assertion(s) passed)",
            report.seeds_run, report.total_ticks, assertions_passed
        ),
        replay_path: None,
    }
}

fn run_critic_check_gate(
    workspace: &ProjectWorkspace,
    scripts: &BTreeMap<String, String>,
    shaders: &BTreeMap<String, String>,
    catalog: &AssetCatalog,
    validator: &SlangPreFlightValidator,
) -> McpResult<CriticCheckSummary> {
    let report = critic_check_with_assets_and_shaders(
        workspace,
        scripts,
        shaders,
        &CheckOptions::default(),
        Some(catalog),
        Some(validator),
    );
    let error_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == CheckSeverity::Error)
        .count();
    let warning_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == CheckSeverity::Warning)
        .count();

    if !report.ok || error_count > 0 {
        let diagnostics_val =
            serde_json::to_value(&report.diagnostics).unwrap_or_else(|_| Value::Array(Vec::new()));
        return Err(McpError::CriticCheckFailed {
            error_count: error_count.max(1),
            diagnostics: diagnostics_val,
        });
    }

    Ok(CriticCheckSummary {
        passed: true,
        error_count: 0,
        warning_count,
        summary: format!(
            "critic.check passed ({} scene(s), {} entity(ies), {} script(s), {} shader(s), {} warning(s))",
            report.checked_scenes.len(),
            report.checked_entities,
            report.checked_scripts,
            report.checked_shaders,
            warning_count
        ),
    })
}

struct ThreeWayMergeBundle {
    workspace: ProjectWorkspace,
    scripts: BTreeMap<String, String>,
    shaders: BTreeMap<String, String>,
    merged_automatically: bool,
}

fn run_three_way_merge(
    fork_base: &SharedProjectBase,
    current_head: &SharedProjectBase,
    incoming_workspace: &ProjectWorkspace,
    incoming_scripts: &BTreeMap<String, String>,
    incoming_shaders: &BTreeMap<String, String>,
) -> McpResult<ThreeWayMergeBundle> {
    let ws_res = three_way_merge_workspaces(
        &fork_base.workspace,
        &current_head.workspace,
        incoming_workspace,
    )?;
    let scripts_res =
        three_way_merge_text_files(&fork_base.scripts, &current_head.scripts, incoming_scripts);
    let shaders_res =
        three_way_merge_text_files(&fork_base.shaders, &current_head.shaders, incoming_shaders);

    let mut all_conflicts: Vec<FieldConflict> = Vec::new();
    let merged_workspace = match ws_res {
        Ok(outcome) => Some(outcome.workspace),
        Err(ws_conflicts) => {
            all_conflicts.extend(ws_conflicts);
            None
        }
    };
    let merged_scripts = match scripts_res {
        Ok(outcome) => Some(outcome.files),
        Err(script_conflicts) => {
            all_conflicts.extend(script_conflicts);
            None
        }
    };
    let merged_shaders = match shaders_res {
        Ok(outcome) => Some(outcome.files),
        Err(shader_conflicts) => {
            all_conflicts.extend(shader_conflicts);
            None
        }
    };

    if !all_conflicts.is_empty() {
        all_conflicts.sort_by(|a, b| {
            (a.file.as_str(), a.path.as_str()).cmp(&(b.file.as_str(), b.path.as_str()))
        });
        return Err(McpError::MergeConflict {
            base_rev: fork_base.base_rev.clone(),
            head_rev: current_head.base_rev.clone(),
            conflicts: all_conflicts,
        });
    }

    let mut merged_ws = merged_workspace.ok_or_else(|| McpError::Internal {
        reason: "merged workspace missing after conflict-free 3-way merge".to_owned(),
    })?;
    merged_ws.validate_and_canonicalize()?;

    let merged_scripts_map = merged_scripts.ok_or_else(|| McpError::Internal {
        reason: "merged scripts map missing after conflict-free 3-way merge".to_owned(),
    })?;
    let merged_shaders_map = merged_shaders.ok_or_else(|| McpError::Internal {
        reason: "merged shaders map missing after conflict-free 3-way merge".to_owned(),
    })?;

    let head_diverged = current_head.base_rev != fork_base.base_rev
        || current_head.scripts_digest != fork_base.scripts_digest
        || current_head.shaders_digest != fork_base.shaders_digest;

    Ok(ThreeWayMergeBundle {
        workspace: merged_ws,
        scripts: merged_scripts_map,
        shaders: merged_shaders_map,
        merged_automatically: head_diverged,
    })
}

fn allocate_changeset_id(
    seq: u64,
    base_rev: &str,
    incoming_rev: &str,
    scripts_digest: &str,
    shaders_digest: &str,
    summary: &str,
    agent_id: Option<&str>,
) -> String {
    let mut hasher = StateHasher::new();
    hasher.update_bytes(CHANGESET_ID_HASH_DOMAIN);
    hasher.update_u64(seq);
    hasher.update_str(base_rev);
    hasher.update_str(incoming_rev);
    hasher.update_str(scripts_digest);
    hasher.update_str(shaders_digest);
    hasher.update_str(summary);
    if let Some(aid) = agent_id {
        hasher.update_str(aid);
    }
    let hex = hasher.finish().to_hex();
    format!("cs_{seq:04}_{}", &hex[..8])
}

fn ensure_safe_dir_within_root(canonical_root: &Path, rel_dir: &str) -> McpResult<PathBuf> {
    let mut cursor = canonical_root.to_path_buf();
    for segment in rel_dir.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." || segment.contains('\0') {
            return Err(McpError::InvalidPath {
                path: rel_dir.to_owned(),
                reason: format!("invalid directory path segment '{segment}'"),
            });
        }
        cursor.push(segment);
        match std::fs::symlink_metadata(&cursor) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(McpError::InvalidPath {
                        path: rel_dir.to_owned(),
                        reason: format!("symlink directory forbidden at '{segment}'"),
                    });
                }
                if !meta.is_dir() {
                    return Err(McpError::InvalidPath {
                        path: rel_dir.to_owned(),
                        reason: format!("expected directory at '{segment}'"),
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                std::fs::create_dir(&cursor).map_err(|io_err| McpError::Io {
                    reason: format!("failed to create directory '{rel_dir}': {io_err}"),
                })?;
            }
            Err(err) => {
                return Err(McpError::Io {
                    reason: format!("failed to inspect directory '{rel_dir}': {err}"),
                });
            }
        }
    }

    let canonical_dir = std::fs::canonicalize(&cursor).map_err(|err| McpError::Io {
        reason: format!("failed to canonicalize directory '{rel_dir}': {err}"),
    })?;
    if !canonical_dir.starts_with(canonical_root) {
        return Err(McpError::InvalidPath {
            path: rel_dir.to_owned(),
            reason: "directory escapes workspace root".to_owned(),
        });
    }
    Ok(canonical_dir)
}

fn format_atomic_temp_name(tmp_prefix: &str, pid: u32, seq: u64, tmp_suffix: &str) -> String {
    format!("{tmp_prefix}-{pid}-{seq}{tmp_suffix}")
}

fn write_atomic_file_in_dir(
    dir: &Path,
    final_name: &str,
    tmp_prefix: &str,
    tmp_suffix: &str,
    bytes: &[u8],
) -> McpResult<PathBuf> {
    let final_path = dir.join(final_name);
    if let Ok(meta) = std::fs::symlink_metadata(&final_path)
        && meta.file_type().is_symlink()
    {
        return Err(McpError::InvalidPath {
            path: final_name.to_owned(),
            reason: "refusing to overwrite symlink target".to_owned(),
        });
    }

    let pid = std::process::id();
    let seq = ATOMIC_TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
    let tmp_name = format_atomic_temp_name(tmp_prefix, pid, seq, tmp_suffix);
    let tmp_path = dir.join(tmp_name);

    let write_res: std::io::Result<()> = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp_path, &final_path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(McpError::Io {
            reason: format!("atomic write failed for '{}': {err}", final_path.display()),
        });
    }

    Ok(final_path)
}

fn spool_changeset_atomic(project_root: &Path, changeset: &PendingChangeSet) -> McpResult<PathBuf> {
    let canonical_root = std::fs::canonicalize(project_root).map_err(|err| McpError::Io {
        reason: format!(
            "failed to canonicalize workspace root '{}': {err}",
            project_root.display()
        ),
    })?;
    let changesets_dir = ensure_safe_dir_within_root(&canonical_root, DEFAULT_CHANGESETS_DIR)?;
    let canonical_json = changeset.to_canonical_json()?;
    let final_name = format!("{}.changeset.json", changeset.changeset_id);
    write_atomic_file_in_dir(
        &changesets_dir,
        &final_name,
        ".tmp",
        SPOOL_TEMP_SUFFIX,
        canonical_json.as_bytes(),
    )
}

fn read_spooled_changeset_if_exists(
    project_root: &Path,
    changeset_id: &str,
) -> McpResult<Option<PendingChangeSet>> {
    if changeset_id.is_empty()
        || changeset_id.contains('/')
        || changeset_id.contains('\\')
        || changeset_id.contains('\0')
        || changeset_id == "."
        || changeset_id == ".."
    {
        return Err(McpError::InvalidPath {
            path: changeset_id.to_owned(),
            reason: "invalid changeset_id for spool lookup".to_owned(),
        });
    }

    let canonical_root = std::fs::canonicalize(project_root).map_err(|err| McpError::Io {
        reason: format!(
            "failed to canonicalize workspace root '{}': {err}",
            project_root.display()
        ),
    })?;

    let mut cursor = canonical_root.clone();
    for segment in DEFAULT_CHANGESETS_DIR.split('/') {
        cursor.push(segment);
        match std::fs::symlink_metadata(&cursor) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(McpError::InvalidPath {
                        path: DEFAULT_CHANGESETS_DIR.to_owned(),
                        reason: format!("symlink directory forbidden at '{segment}'"),
                    });
                }
                if !meta.is_dir() {
                    return Err(McpError::InvalidPath {
                        path: DEFAULT_CHANGESETS_DIR.to_owned(),
                        reason: format!("expected directory at '{segment}'"),
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                return Err(McpError::Io {
                    reason: format!(
                        "failed to inspect changesets directory '{DEFAULT_CHANGESETS_DIR}': {err}"
                    ),
                });
            }
        }
    }

    let file_name = format!("{changeset_id}.changeset.json");
    let spool_path = cursor.join(&file_name);
    let rel_spool = format!("{DEFAULT_CHANGESETS_DIR}/{file_name}");
    match std::fs::symlink_metadata(&spool_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(McpError::InvalidPath {
                    path: rel_spool,
                    reason: "spooled changeset must be a regular non-symlink file".to_owned(),
                });
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(McpError::Io {
                reason: format!("failed to inspect spooled changeset '{rel_spool}': {err}"),
            });
        }
    }

    let canonical_spool = std::fs::canonicalize(&spool_path).map_err(|err| McpError::Io {
        reason: format!("failed to canonicalize spooled changeset '{rel_spool}': {err}"),
    })?;
    if !canonical_spool.starts_with(&canonical_root) {
        return Err(McpError::InvalidPath {
            path: rel_spool,
            reason: "spooled changeset escapes workspace root".to_owned(),
        });
    }

    let raw = std::fs::read_to_string(&canonical_spool).map_err(|err| McpError::Io {
        reason: format!("failed to read spooled changeset '{rel_spool}': {err}"),
    })?;
    let parsed: PendingChangeSet = serde_json::from_str(&raw).map_err(|err| McpError::Io {
        reason: format!("failed to parse spooled changeset '{rel_spool}': {err}"),
    })?;
    Ok(Some(parsed))
}

fn write_workspace_text_file_atomic(
    canonical_root: &Path,
    rel_path: &str,
    content: &str,
) -> McpResult<()> {
    let _ = validate_relative_path(rel_path, "/path").map_err(|err| McpError::InvalidPath {
        path: rel_path.to_owned(),
        reason: err.message,
    })?;
    let (parent_rel, file_name) = match rel_path.rsplit_once('/') {
        Some((p, f)) if !p.is_empty() && !f.is_empty() => (p, f),
        _ => {
            return Err(McpError::InvalidPath {
                path: rel_path.to_owned(),
                reason: "workspace text file must reside inside a subdirectory".to_owned(),
            });
        }
    };
    let parent_dir = ensure_safe_dir_within_root(canonical_root, parent_rel)?;
    let _ = write_atomic_file_in_dir(
        &parent_dir,
        file_name,
        ".tmp",
        ".tethys",
        content.as_bytes(),
    )?;
    Ok(())
}

fn remove_workspace_text_file_checked(canonical_root: &Path, rel_path: &str) -> McpResult<()> {
    let _ = validate_relative_path(rel_path, "/path").map_err(|err| McpError::InvalidPath {
        path: rel_path.to_owned(),
        reason: err.message,
    })?;
    let target = canonical_root.join(rel_path);
    match std::fs::symlink_metadata(&target) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(McpError::InvalidPath {
                    path: rel_path.to_owned(),
                    reason: "refusing to remove non-regular or symlink file".to_owned(),
                });
            }
            let canonical_file = std::fs::canonicalize(&target).map_err(|err| McpError::Io {
                reason: format!("failed to canonicalize '{rel_path}': {err}"),
            })?;
            if !canonical_file.starts_with(canonical_root) {
                return Err(McpError::InvalidPath {
                    path: rel_path.to_owned(),
                    reason: "file escapes workspace root".to_owned(),
                });
            }
            std::fs::remove_file(&canonical_file).map_err(|err| McpError::Io {
                reason: format!("failed to remove '{rel_path}': {err}"),
            })?;
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(McpError::Io {
            reason: format!("failed to inspect '{rel_path}': {err}"),
        }),
    }
}

fn sync_text_map_to_disk(
    canonical_root: &Path,
    prev_files: &BTreeMap<String, String>,
    next_files: &BTreeMap<String, String>,
) -> McpResult<()> {
    for (rel_path, content) in next_files {
        if prev_files.get(rel_path) != Some(content) {
            write_workspace_text_file_atomic(canonical_root, rel_path, content)?;
        }
    }
    for rel_path in prev_files.keys() {
        if !next_files.contains_key(rel_path) {
            remove_workspace_text_file_checked(canonical_root, rel_path)?;
        }
    }
    Ok(())
}

fn write_workspace_file_atomic_any_depth(
    canonical_root: &Path,
    rel_path: &str,
    content: &str,
) -> McpResult<()> {
    let _ = validate_relative_path(rel_path, "/path").map_err(|err| McpError::InvalidPath {
        path: rel_path.to_owned(),
        reason: err.message,
    })?;
    let (parent_dir, file_name) = match rel_path.rsplit_once('/') {
        Some((p, f)) if !p.is_empty() && !f.is_empty() => {
            (ensure_safe_dir_within_root(canonical_root, p)?, f)
        }
        None if !rel_path.is_empty() => (canonical_root.to_path_buf(), rel_path),
        _ => {
            return Err(McpError::InvalidPath {
                path: rel_path.to_owned(),
                reason: "invalid workspace relative file path".to_owned(),
            });
        }
    };
    let _ = write_atomic_file_in_dir(
        &parent_dir,
        file_name,
        ".tmp",
        ".tethys",
        content.as_bytes(),
    )?;
    Ok(())
}

fn rollback_text_map_best_effort(
    canonical_root: &Path,
    attempted_files: &BTreeMap<String, String>,
    baseline_files: &BTreeMap<String, String>,
    rollback_errors: &mut Vec<String>,
) {
    // 1. Attempt removal of EVERY newly added file regardless of individual failures.
    for rel_path in attempted_files.keys() {
        if !baseline_files.contains_key(rel_path)
            && let Err(err) = remove_workspace_text_file_checked(canonical_root, rel_path)
        {
            rollback_errors.push(format!("remove '{rel_path}': {err}"));
        }
    }
    // 2. Attempt restoration of EVERY modified or deleted baseline file regardless of individual
    //    failures.
    for (rel_path, baseline_content) in baseline_files {
        if attempted_files.get(rel_path) != Some(baseline_content)
            && let Err(err) =
                write_workspace_text_file_atomic(canonical_root, rel_path, baseline_content)
        {
            rollback_errors.push(format!("restore '{rel_path}': {err}"));
        }
    }
}

fn rollback_commit_best_effort(
    canonical_root: &Path,
    prev_head: &SharedProjectBase,
    new_head: &SharedProjectBase,
) -> Vec<String> {
    let mut rollback_errors = Vec::new();

    if let Err(ws_err) = prev_head.workspace.save_to_dir(canonical_root) {
        rollback_errors.push(format!("workspace save_to_dir: {ws_err}"));
        match (
            prev_head.workspace.serialize_canonical_files(),
            new_head.workspace.serialize_canonical_files(),
        ) {
            (Ok(baseline_ws), Ok(attempted_ws)) => {
                for rel_path in attempted_ws.keys() {
                    if !baseline_ws.contains_key(rel_path)
                        && let Err(err) =
                            remove_workspace_text_file_checked(canonical_root, rel_path)
                    {
                        rollback_errors.push(format!("remove '{rel_path}': {err}"));
                    }
                }
                for (rel_path, baseline_content) in &baseline_ws {
                    if attempted_ws.get(rel_path) != Some(baseline_content)
                        && let Err(err) = write_workspace_file_atomic_any_depth(
                            canonical_root,
                            rel_path,
                            baseline_content,
                        )
                    {
                        rollback_errors.push(format!("restore '{rel_path}': {err}"));
                    }
                }
            }
            (Err(err), _) | (_, Err(err)) => {
                rollback_errors.push(format!("serialize workspace for rollback: {err}"));
            }
        }
    }

    rollback_text_map_best_effort(
        canonical_root,
        &new_head.scripts,
        &prev_head.scripts,
        &mut rollback_errors,
    );
    rollback_text_map_best_effort(
        canonical_root,
        &new_head.shaders,
        &prev_head.shaders,
        &mut rollback_errors,
    );

    rollback_errors
}

fn persist_commit_to_disk_with_rollback(
    project_root: &Path,
    prev_head: &SharedProjectBase,
    new_head: &SharedProjectBase,
    approved_changeset: &PendingChangeSet,
) -> McpResult<()> {
    let canonical_root = std::fs::canonicalize(project_root).map_err(|err| McpError::Io {
        reason: format!(
            "failed to canonicalize workspace root '{}': {err}",
            project_root.display()
        ),
    })?;

    let apply_res: McpResult<()> = (|| {
        new_head.workspace.save_to_dir(&canonical_root)?;
        sync_text_map_to_disk(&canonical_root, &prev_head.scripts, &new_head.scripts)?;
        sync_text_map_to_disk(&canonical_root, &prev_head.shaders, &new_head.shaders)?;
        let _ = spool_changeset_atomic(&canonical_root, approved_changeset)?;
        Ok(())
    })();

    if let Err(cause) = apply_res {
        let rollback_errors = rollback_commit_best_effort(&canonical_root, prev_head, new_head);
        if rollback_errors.is_empty() {
            return Err(cause);
        }
        return Err(McpError::Io {
            reason: format!(
                "commit persistence failed ({cause}); rollback encountered {} error(s): {}",
                rollback_errors.len(),
                rollback_errors.join("; ")
            ),
        });
    }

    Ok(())
}

#[cfg(unix)]
fn encode_hex_lower_16(bytes: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

/// RAII lease guard that registers a transport on construction and automatically calls
/// [`SessionPool::reclaim_transport`] on drop (`EOF`, transport error, or panic unwind).
#[derive(Debug)]
pub struct TransportLeaseGuard {
    pool: Arc<SessionPool>,
    transport_id: TransportSessionId,
}

impl TransportLeaseGuard {
    /// Creates a new RAII [`TransportLeaseGuard`] bound to `(pool, transport_id)` and registers
    /// `transport_id` as live in `pool`.
    pub fn new(pool: Arc<SessionPool>, transport_id: TransportSessionId) -> Self {
        pool.register_transport(&transport_id);
        Self { pool, transport_id }
    }

    /// Returns the guarded [`TransportSessionId`].
    #[inline]
    pub fn transport_id(&self) -> &TransportSessionId {
        &self.transport_id
    }
}

impl Drop for TransportLeaseGuard {
    fn drop(&mut self) {
        let _ = self.pool.reclaim_transport(&self.transport_id);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::PathBuf;
    use std::thread;

    use serde_json::json;
    use tethys_scene::PatchOp;

    use super::*;

    static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempTestDir {
        path: PathBuf,
    }

    impl TempTestDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::SeqCst);
            let dir = std::env::temp_dir()
                .join(format!("tethys_mcp_{label}_{}_{seq}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self { path: dir }
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    pub(crate) fn multi_scene_fixture() -> (BTreeMap<String, String>, BTreeMap<String, String>) {
        let project_toml = r#"
schema_version = 1
name = "mcp_multi_scene_fixture"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space"]

[input.actions.spawn_orb]
keys = ["key_e"]

[scripts]
pre_physics = ["scripts/controller.luau"]
post_physics = ["scripts/post_observe.luau"]
"#
        .to_owned();

        let components_json = r#"{
            "schema_version": 1,
            "components": {
                "ActorScore": {
                    "fields": [
                        { "name": "jumps", "type": "u32", "default": 0 },
                        { "name": "alive_flag", "type": "bool", "default": true },
                        { "name": "impulse", "type": "f32", "default": 0.0 }
                    ]
                }
            }
        }"#
        .to_owned();

        let orb_prefab = r#"{
            "schema_version": 1,
            "id": "OrbPrefab",
            "components": {
                "Transform3D": { "pos": [0.0, 4.0, 0.0] },
                "RigidBody": { "body_type": 0 },
                "Collider": { "shape_kind": 1, "half_extents": [0.25, 0.25, 0.25] }
            }
        }"#
        .to_owned();

        let static_pillar_prefab = format!(
            r#"{{
                "schema_version": 1,
                "id": "StaticPillarPrefab",
                "components": {{
                    "Transform3D": {{ "pos": [4.0, 0.0, 0.0] }},
                    "Collider": {{
                        "shape_kind": 0,
                        "flags": {},
                        "half_extents": [0.5, 2.0, 0.5]
                    }}
                }}
            }}"#,
            ColliderFlags::STATIC
        );

        let hud_ui = r#"{
            "schema_version": 1,
            "root": {
                "id": "Root",
                "style": {
                    "width": { "px": 1280.0 },
                    "height": { "px": 720.0 }
                },
                "children": [
                    {
                        "id": "PauseModal",
                        "z_index": 50,
                        "visible": false,
                        "interactive": true,
                        "modal": true,
                        "style": {
                            "position": "absolute",
                            "inset": {
                                "left": { "px": 100.0 },
                                "top": { "px": 100.0 },
                                "right": "auto",
                                "bottom": "auto"
                            },
                            "width": { "px": 300.0 },
                            "height": { "px": 200.0 }
                        }
                    }
                ]
            }
        }"#
        .to_owned();

        let arena_scene = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "orthographic",
                "pos": [0.0, 2.0, 10.0],
                "target": [0.0, 2.0, 0.0],
                "ortho_height": 12.0
            },
            "layers": ["terrain", "actors"],
            "ui": ["ui/hud.ui.json"]
        }"#
        .to_owned();

        let arena_terrain = format!(
            r#"{{
                "schema_version": 1,
                "name": "terrain",
                "entities": [
                    {{
                        "id": "floor_root",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, -2.0, 0.0] }}
                        }}
                    }},
                    {{
                        "id": "floor_slab",
                        "parent": "floor_root",
                        "components": {{
                            "Transform3D": {{ "pos": [0.0, 1.0, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [20.0, 0.5, 0.0]
                            }}
                        }}
                    }},
                    {{
                        "id": "high_ledge",
                        "components": {{
                            "Transform3D": {{ "pos": [8.0, 6.0, 0.0] }},
                            "Collider": {{
                                "shape_kind": 0,
                                "flags": {},
                                "half_extents": [1.5, 0.5, 0.0]
                            }}
                        }}
                    }}
                ]
            }}"#,
            ColliderFlags::STATIC,
            ColliderFlags::STATIC
        );

        let arena_actors = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "hero",
                    "components": {
                        "Transform3D": { "pos": [0.0, 0.5, 0.0] },
                        "RigidBody": { "body_type": 0 },
                        "Collider": { "shape_kind": 1, "half_extents": [0.5, 0.5, 0.5] },
                        "ActorScore": { "jumps": 0, "alive_flag": true, "impulse": 0.0 }
                    }
                },
                {
                    "id": "orb_01",
                    "prefab": "prefabs/orb.prefab.json",
                    "overrides": {
                        "Transform3D": { "pos": [-3.0, 3.0, 0.0] }
                    }
                }
            ]
        }"#
        .to_owned();

        let vault_scene = r#"{
            "schema_version": 1,
            "id": "vault",
            "camera": {
                "projection": "orthographic",
                "pos": [0.0, 0.0, 10.0],
                "target": [0.0, 0.0, 0.0],
                "ortho_height": 10.0
            },
            "layers": ["main"]
        }"#
        .to_owned();

        let vault_main = r#"{
            "schema_version": 1,
            "name": "main",
            "entities": [
                {
                    "id": "vault_pillar",
                    "prefab": "prefabs/static_pillar.prefab.json"
                }
            ]
        }"#
        .to_owned();

        let files = BTreeMap::from([
            ("project.toml".to_owned(), project_toml),
            ("schemas/components.json".to_owned(), components_json),
            ("prefabs/orb.prefab.json".to_owned(), orb_prefab),
            (
                "prefabs/static_pillar.prefab.json".to_owned(),
                static_pillar_prefab,
            ),
            ("ui/hud.ui.json".to_owned(), hud_ui),
            ("scenes/arena/scene.json".to_owned(), arena_scene),
            (
                "scenes/arena/layers/terrain.layer.json".to_owned(),
                arena_terrain,
            ),
            (
                "scenes/arena/layers/actors.layer.json".to_owned(),
                arena_actors,
            ),
            ("scenes/vault/scene.json".to_owned(), vault_scene),
            ("scenes/vault/layers/main.layer.json".to_owned(), vault_main),
        ]);

        let controller_luau = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
    local jumped: boolean = tethys.input.just_pressed("jump")
    local spawn_now: boolean = tethys.input.just_pressed("spawn_orb")
    if jumped then
        tethys.guard("can_jump", true, { tick = tethys.tick() })
        world:query({ "RigidBody", "ActorScore" }, function(batch)
            if batch.count > 0 then
                local rbuf = batch.RigidBody.buffer
                local vy_off: number = batch.RigidBody.offsets.linear_velocity_y
                buffer.writef32(rbuf, vy_off, 5.5)

                local sbuf = batch.ActorScore.buffer
                local j_off: number = batch.ActorScore.offsets.jumps
                local cur: number = buffer.readu32(sbuf, j_off)
                buffer.writeu32(sbuf, j_off, cur + 1)
            end
        end)
    end
    if spawn_now then
        cmd:spawn("prefabs/orb.prefab.json", {
            Transform3D = { pos = { 1.5, 5.0, 0.0 } },
        })
    end
end

return M
"#
        .to_owned();

        let post_luau = r#"--!strict
local M = {}

function M.on_post_physics(world: World, _cmd: CommandBuffer): ()
    local cols = world:collisions()
    if cols.count > 0 then
        tethys.guard("contact_observed", true, { n = cols.count })
    end
end

return M
"#
        .to_owned();

        let scripts = BTreeMap::from([
            ("scripts/controller.luau".to_owned(), controller_luau),
            ("scripts/post_observe.luau".to_owned(), post_luau),
        ]);

        (files, scripts)
    }

    pub(crate) fn build_test_pool() -> Arc<SessionPool> {
        let (files, scripts) = multi_scene_fixture();
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let base = SharedProjectBase::from_in_memory(ws, scripts).unwrap();
        SessionPool::new(base)
    }

    #[test]
    fn thirty_two_concurrent_forks_succeed_thirty_third_fails_and_closing_frees_slot() {
        let pool = build_test_pool();
        assert_eq!(pool.max_sessions(), DEFAULT_MAX_SESSIONS);
        assert_eq!(DEFAULT_MAX_SESSIONS, 32);
        assert_eq!(pool.active_sessions(), 0);

        // Wrong base_rev fails cleanly before consuming a slot.
        let bad_rev = pool
            .fork_session(Some("rev_0000000000000000"), None, None)
            .unwrap_err();
        assert_eq!(bad_rev.code(), "ERR_BASE_REV_MISMATCH");
        assert_eq!(pool.active_sessions(), 0);

        // Fork 32 concurrent sessions in parallel across 32 OS threads.
        let mut handles = Vec::new();
        for _ in 0..32 {
            let p = Arc::clone(&pool);
            handles.push(thread::spawn(move || p.fork_session(None, None, None)));
        }

        let mut forked_ids = Vec::new();
        for h in handles {
            let (sim_id, rev, scene) = h.join().unwrap().unwrap();
            assert_eq!(rev, pool.base().base_rev);
            assert_eq!(scene, "scenes/arena");
            forked_ids.push(sim_id);
        }
        assert_eq!(forked_ids.len(), 32);
        assert_eq!(pool.active_sessions(), 32);

        // 33rd concurrent session MUST fail with ERR_SESSION_POOL_FULL.
        let err_33 = pool.fork_session(None, None, None).unwrap_err();
        assert_eq!(err_33.code(), "ERR_SESSION_POOL_FULL");
        assert_eq!(err_33.json_rpc_code(), -32001);

        // Close 1 session -> frees slot -> next fork succeeds immediately.
        pool.close_session(&forked_ids[0], None).unwrap();
        assert_eq!(pool.active_sessions(), 31);

        // Closing the same session twice returns ERR_SESSION_NOT_FOUND.
        let close_again = pool.close_session(&forked_ids[0], None).unwrap_err();
        assert_eq!(close_again.code(), "ERR_SESSION_NOT_FOUND");

        let (replacement_id, _, vault_scene) = pool
            .fork_session(Some(&pool.base().base_rev), Some("vault"), None)
            .unwrap();
        assert_eq!(vault_scene, "scenes/vault");
        assert_eq!(pool.active_sessions(), 32);

        // Clean up remaining slots.
        pool.close_session(&replacement_id, None).unwrap();
        for id in &forked_ids[1..] {
            pool.close_session(id, None).unwrap();
        }
        assert_eq!(pool.active_sessions(), 0);
    }

    #[test]
    fn per_scene_cow_static_colliders_share_arcs_invalidate_selectively_and_preserve_on_rollback() {
        let pool = build_test_pool();
        let base_arena_arc = Arc::clone(&pool.base().static_colliders["scenes/arena"]);
        let base_vault_arc = Arc::clone(&pool.base().static_colliders["scenes/vault"]);

        let (sim_id, _, _) = pool.fork_session(None, Some("scenes/arena"), None).unwrap();

        // 1. Right after fork: O(1) Arc::ptr_eq sharing on EVERY scene!
        pool.with_session(&sim_id, None, |session, _| {
            assert!(Arc::ptr_eq(
                &base_arena_arc,
                session.cached_static_colliders("scenes/arena").unwrap()
            ));
            assert!(Arc::ptr_eq(
                &base_vault_arc,
                session.cached_static_colliders("scenes/vault").unwrap()
            ));
            Ok(())
        })
        .unwrap();

        // 2a. Non-shifting dynamic mutation (`update_component` on dynamic `hero` AND spawning a
        //     depth-2 dynamic child parented to depth-1 `floor_slab`, which sorts strictly AFTER
        //     every static entity in `scenes/arena`): MUST keep `Arc::ptr_eq` cache hits on BOTH
        //     `scenes/arena` and `scenes/vault`!
        pool.with_session(&sim_id, None, |session, _| {
            let non_shifting_patch = ScenePatch {
                schema_version: 1,
                base_rev: None,
                scene: Some("scenes/arena".to_owned()),
                ops: vec![
                    PatchOp::UpdateComponent {
                        layer: Some("actors".to_owned()),
                        entity: "hero".to_owned(),
                        component: "Transform3D".to_owned(),
                        fields: BTreeMap::from([("pos".to_owned(), json!([1.25, 3.5, 0.0]))]),
                    },
                    PatchOp::SpawnEntity {
                        layer: Some("actors".to_owned()),
                        entity: "hero_trail_orb".to_owned(),
                        parent: Some("floor_slab".to_owned()),
                        prefab: Some("prefabs/orb.prefab.json".to_owned()),
                        components: BTreeMap::new(),
                        overrides: BTreeMap::new(),
                        removed_components: BTreeSet::new(),
                        assets: Default::default(),
                    },
                ],
            };
            let (_receipt, invalidated) = session.apply_scene_patch(&non_shifting_patch)?;
            assert!(
                invalidated.is_empty(),
                "non-shifting dynamic patch must not invalidate any StaticColliders: {invalidated:?}"
            );
            assert!(Arc::ptr_eq(
                &base_arena_arc,
                session.cached_static_colliders("scenes/arena").unwrap()
            ));
            assert!(Arc::ptr_eq(
                &base_vault_arc,
                session.cached_static_colliders("scenes/vault").unwrap()
            ));
            Ok(())
        })
        .unwrap();

        // 2b. Shifting dynamic mutation: spawning depth-0 `aaa_dynamic_actor` sorts BEFORE
        //     depth-1 static `floor_slab`, shifting `floor_slab`'s hydrated `EntityId`!
        //     MUST invalidate ONLY `scenes/arena` while keeping `scenes/vault`'s `Arc::ptr_eq`
        //     intact!
        pool.with_session(&sim_id, None, |session, _| {
            let rank_shifting_patch = ScenePatch {
                schema_version: 1,
                base_rev: None,
                scene: Some("scenes/arena".to_owned()),
                ops: vec![PatchOp::SpawnEntity {
                    layer: Some("actors".to_owned()),
                    entity: "aaa_dynamic_actor".to_owned(),
                    parent: None,
                    prefab: Some("prefabs/orb.prefab.json".to_owned()),
                    components: BTreeMap::new(),
                    overrides: BTreeMap::new(),
                    removed_components: BTreeSet::new(),
                    assets: Default::default(),
                }],
            };
            let (_receipt, invalidated) = session.apply_scene_patch(&rank_shifting_patch)?;
            assert_eq!(
                invalidated,
                vec!["scenes/arena".to_owned()],
                "depth-0 spawn shifting depth-1 static floor_slab rank must invalidate scenes/arena"
            );
            assert!(session.cached_static_colliders("scenes/arena").is_none());
            assert!(Arc::ptr_eq(
                &base_vault_arc,
                session.cached_static_colliders("scenes/vault").unwrap()
            ));

            // Rebuild `scenes/arena` cache so subsequent rollback/static-mutation checks can
            // assert `Arc::ptr_eq` against the rebuilt session-local Arc.
            let rebuilt_after_shift = session.get_or_build_static_colliders("scenes/arena")?;
            assert!(!Arc::ptr_eq(&base_arena_arc, &rebuilt_after_shift));
            Ok(())
        })
        .unwrap();

        // 3. Failing multi-op scene.patch that touches static `floor_slab` in op 0 and fails on
        //    op 1 (unknown entity) -> atomic rollback MUST preserve both cached Arcs untouched!
        pool.with_session(&sim_id, None, |session, _| {
            let arena_before_rollback =
                Arc::clone(session.cached_static_colliders("scenes/arena").unwrap());
            let failing_patch = ScenePatch {
                schema_version: 1,
                base_rev: None,
                scene: Some("scenes/arena".to_owned()),
                ops: vec![
                    PatchOp::UpdateComponent {
                        layer: Some("terrain".to_owned()),
                        entity: "floor_slab".to_owned(),
                        component: "Collider".to_owned(),
                        fields: BTreeMap::from([(
                            "half_extents".to_owned(),
                            json!([50.0, 1.0, 0.0]),
                        )]),
                    },
                    PatchOp::DespawnEntity {
                        layer: Some("terrain".to_owned()),
                        entity: "non_existent_entity".to_owned(),
                        cascade: false,
                    },
                ],
            };
            let err = session.apply_scene_patch(&failing_patch).unwrap_err();
            assert_eq!(err.code(), "ERR_SCENE_ERROR");
            assert!(Arc::ptr_eq(
                &arena_before_rollback,
                session.cached_static_colliders("scenes/arena").unwrap()
            ));
            assert!(Arc::ptr_eq(
                &base_vault_arc,
                session.cached_static_colliders("scenes/vault").unwrap()
            ));
            Ok(())
        })
        .unwrap();

        // 4. Committed static-collider patch on `scenes/arena` (moving `floor_root`, the parent
        //    of static `floor_slab`!) -> invalidates ONLY `scenes/arena`, keeping `scenes/vault`
        //    sharing `SharedProjectBase`'s `Arc<StaticColliders>`!
        pool.with_session(&sim_id, None, |session, _| {
            let arena_before_move =
                Arc::clone(session.cached_static_colliders("scenes/arena").unwrap());
            let parent_move_patch = ScenePatch {
                schema_version: 1,
                base_rev: None,
                scene: Some("scenes/arena".to_owned()),
                ops: vec![PatchOp::UpdateComponent {
                    layer: Some("terrain".to_owned()),
                    entity: "floor_root".to_owned(),
                    component: "Transform3D".to_owned(),
                    fields: BTreeMap::from([("pos".to_owned(), json!([0.0, -3.5, 0.0]))]),
                }],
            };
            let (_receipt, invalidated) = session.apply_scene_patch(&parent_move_patch)?;
            assert_eq!(invalidated, vec!["scenes/arena".to_owned()]);
            assert!(session.cached_static_colliders("scenes/arena").is_none());
            // `scenes/vault` MUST still share the exact baseline Arc!
            assert!(Arc::ptr_eq(
                &base_vault_arc,
                session.cached_static_colliders("scenes/vault").unwrap()
            ));

            // Lazy rebuild of `scenes/arena` creates a new session-local Arc while `SharedProjectBase`
            // and `scenes/vault` remain untouched.
            let rebuilt_arena = session.get_or_build_static_colliders("scenes/arena")?;
            assert!(!Arc::ptr_eq(&arena_before_move, &rebuilt_arena));
            assert!(Arc::ptr_eq(
                &rebuilt_arena,
                session.cached_static_colliders("scenes/arena").unwrap()
            ));
            assert!(Arc::ptr_eq(
                &base_vault_arc,
                session.cached_static_colliders("scenes/vault").unwrap()
            ));
            Ok(())
        })
        .unwrap();

        // 5. Updating `StaticPillarPrefab` (instantiated only in `scenes/vault`) invalidates
        //    ONLY `scenes/vault`, leaving `scenes/arena`'s rebuilt session Arc untouched!
        pool.with_session(&sim_id, None, |session, _| {
            let arena_before = Arc::clone(session.cached_static_colliders("scenes/arena").unwrap());
            let prefab_patch = ScenePatch {
                schema_version: 1,
                base_rev: None,
                scene: None,
                ops: vec![PatchOp::UpdatePrefab {
                    prefab: "prefabs/static_pillar.prefab.json".to_owned(),
                    extends: None,
                    set_components: BTreeMap::from([(
                        "Collider".to_owned(),
                        BTreeMap::from([("half_extents".to_owned(), json!([1.0, 3.0, 1.0]))]),
                    )]),
                    remove_components: BTreeSet::new(),
                    assets: Default::default(),
                }],
            };
            let (_receipt, invalidated) = session.apply_scene_patch(&prefab_patch)?;
            assert_eq!(invalidated, vec!["scenes/vault".to_owned()]);
            assert!(session.cached_static_colliders("scenes/vault").is_none());
            assert!(Arc::ptr_eq(
                &arena_before,
                session.cached_static_colliders("scenes/arena").unwrap()
            ));
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn reclaim_transport_cancels_owned_sessions_and_poisoned_session_mutex_never_leaks_slot() {
        let pool = build_test_pool();
        let transport_a = pool.allocate_transport_id("http");
        let transport_b = pool.allocate_transport_id("http");
        pool.register_transport(&transport_a);
        pool.register_transport(&transport_b);
        assert_eq!(pool.live_transport_count(), 2);

        let mut a_cancels = Vec::new();
        for _ in 0..20 {
            let (id, _, _) = pool
                .fork_session(None, None, Some(transport_a.clone()))
                .unwrap();
            let cancel = pool
                .with_session(&id, Some(&transport_a), |s, _| {
                    Ok(Arc::clone(s.cancel_flag()))
                })
                .unwrap();
            a_cancels.push((id, cancel));
        }
        let mut b_ids = Vec::new();
        for _ in 0..12 {
            let (id, _, _) = pool
                .fork_session(None, None, Some(transport_b.clone()))
                .unwrap();
            b_ids.push(id);
        }
        assert_eq!(pool.active_sessions(), 32);
        assert_eq!(
            pool.fork_session(None, None, None).unwrap_err().code(),
            "ERR_SESSION_POOL_FULL"
        );

        // Reclaiming transport A cancels all 20 of A's sessions and frees 20 slots immediately.
        let reclaimed = pool.reclaim_transport(&transport_a);
        assert_eq!(reclaimed, 20);
        assert_eq!(pool.live_transport_count(), 1);
        assert_eq!(pool.active_sessions(), 12);
        for (id, cancel) in &a_cancels {
            assert!(cancel.load(Ordering::SeqCst));
            assert_eq!(
                pool.with_session(id, Some(&transport_a), |_, _| Ok(()))
                    .unwrap_err()
                    .code(),
                "ERR_SESSION_NOT_FOUND"
            );
        }

        // Revoked transport A must NOT be allowed to fork new sessions.
        assert_eq!(
            pool.fork_session(None, None, Some(transport_a.clone()))
                .unwrap_err()
                .code(),
            "ERR_SESSION_NOT_FOUND"
        );

        // Fill pool back up to 32/32 so we can test poison recovery under full capacity!
        let mut extra_ids = Vec::new();
        for _ in 0..20 {
            let (id, _, _) = pool.fork_session(None, None, None).unwrap();
            extra_ids.push(id);
        }
        assert_eq!(pool.active_sessions(), 32);

        // Case A: External thread panics while holding `b_ids[0]`'s Mutex<SimSession>.
        let poisoned_id_1 = b_ids[0].clone();
        let raw_mtx_1 = pool.raw_session_mutex(&poisoned_id_1).unwrap();
        let join_err = thread::spawn(move || {
            let _guard = raw_mtx_1.lock().unwrap();
            panic!("simulated worker panic holding session lock 1");
        })
        .join();
        assert!(join_err.is_err());

        // Calling `with_session` on the poisoned session detects poison, evicts it, and returns ERR_INTERNAL.
        let poison_err = pool
            .with_session(&poisoned_id_1, Some(&transport_b), |_, _| Ok(()))
            .unwrap_err();
        assert_eq!(poison_err.code(), "ERR_INTERNAL");
        assert_eq!(pool.active_sessions(), 31);

        // Slot was freed: fork a new session back to 32/32!
        let (refill_1, _, _) = pool.fork_session(None, None, None).unwrap();
        assert_eq!(pool.active_sessions(), 32);

        // Case B: External thread panics while holding `b_ids[1]`'s Mutex when pool is 32/32,
        // and the NEXT call is `fork_session` directly -> `sweep_poisoned` evicts the poisoned
        // slot automatically so capacity never wedges!
        let poisoned_id_2 = b_ids[1].clone();
        let raw_mtx_2 = pool.raw_session_mutex(&poisoned_id_2).unwrap();
        let _ = thread::spawn(move || {
            let _guard = raw_mtx_2.lock().unwrap();
            panic!("simulated worker panic holding session lock 2");
        })
        .join();

        let (refill_2, _, _) = pool
            .fork_session(None, None, None)
            .expect("fork_session must sweep poisoned session and not wedge at 32/32");
        assert_eq!(pool.active_sessions(), 32);

        // Case C: Panic inside `with_session` closure itself is caught, returns ERR_INTERNAL,
        // and evicts the session cleanly!
        let panic_in_closure_err = pool
            .with_session(&refill_2, None, |_, _| -> McpResult<()> {
                panic!("simulated panic inside with_session closure");
            })
            .unwrap_err();
        assert_eq!(panic_in_closure_err.code(), "ERR_INTERNAL");
        assert_eq!(pool.active_sessions(), 31);

        let _ = pool.close_session(&refill_1, None);
        let _ = pool.reclaim_transport(&transport_b);
        for id in extra_ids {
            let _ = pool.close_session(&id, None);
        }
        assert_eq!(pool.active_sessions(), 0);
        assert_eq!(pool.live_transport_count(), 0);
    }

    #[test]
    fn load_from_dir_loads_scripts_rejects_symlinks_and_performs_zero_disk_writes() {
        let tmp = TempTestDir::new("load_dir");
        let (files, scripts) = multi_scene_fixture();
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        ws.save_to_dir(&tmp.path).unwrap();

        let scripts_dir = tmp.path.join("scripts");
        std::fs::create_dir_all(&scripts_dir).unwrap();
        for (rel_path, src) in &scripts {
            std::fs::write(tmp.path.join(rel_path), src.as_bytes()).unwrap();
        }

        let base = SharedProjectBase::load_from_dir(&tmp.path).unwrap();
        assert_eq!(base.scripts.len(), 2);

        // Snapshot exact disk byte contents of every file in the directory tree.
        let snapshot_disk = |root: &Path| -> BTreeMap<PathBuf, Vec<u8>> {
            fn walk(dir: &Path, acc: &mut BTreeMap<PathBuf, Vec<u8>>) {
                for entry in std::fs::read_dir(dir).unwrap() {
                    let entry = entry.unwrap();
                    let p = entry.path();
                    if p.is_dir() {
                        walk(&p, acc);
                    } else {
                        acc.insert(p.clone(), std::fs::read(&p).unwrap());
                    }
                }
            }
            let mut map = BTreeMap::new();
            walk(root, &mut map);
            map
        };

        let before_disk = snapshot_disk(&tmp.path);
        let pool = SessionPool::new(base);
        let (sim_id, _, _) = pool.fork_session(None, None, None).unwrap();

        pool.with_session(&sim_id, None, |session, _| {
            let patch = ScenePatch {
                schema_version: 1,
                base_rev: None,
                scene: Some("scenes/arena".to_owned()),
                ops: vec![PatchOp::UpdateComponent {
                    layer: Some("actors".to_owned()),
                    entity: "hero".to_owned(),
                    component: "Transform3D".to_owned(),
                    fields: BTreeMap::from([("pos".to_owned(), json!([4.0, 5.0, 0.0]))]),
                }],
            };
            session.apply_scene_patch(&patch)?;
            session.put_script(
                "scripts/new_ram_only.luau",
                "--!strict\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): ()\nend\nreturn M\n",
                Some(ScriptPhase::PrePhysics),
                |op| (op(), 0.1),
            )?;
            Ok(())
        })
        .unwrap();

        let after_disk = snapshot_disk(&tmp.path);
        assert_eq!(
            before_disk, after_disk,
            "session mutations must perform ZERO disk writes"
        );
        assert!(!tmp.path.join("scripts/new_ram_only.luau").exists());

        // Symlink inside `scripts/` must be rejected on `SharedProjectBase::load_from_dir`.
        #[cfg(unix)]
        {
            let outside_file = std::env::temp_dir()
                .join(format!("tethys_outside_secret_{}.luau", std::process::id()));
            std::fs::write(&outside_file, b"--!strict\nreturn {}\n").unwrap();
            let symlink_path = scripts_dir.join("escape_link.luau");
            std::os::unix::fs::symlink(&outside_file, &symlink_path).unwrap();

            let sym_err = SharedProjectBase::load_from_dir(&tmp.path).unwrap_err();
            let _ = std::fs::remove_file(&outside_file);
            assert_eq!(sym_err.code(), "ERR_INVALID_PATH");
        }
    }

    #[test]
    fn sixteen_parallel_sessions_patch_hot_reload_and_play_without_contention_and_evict_runs_fifo()
    {
        let (files, scripts) = multi_scene_fixture();
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        let base = SharedProjectBase::from_in_memory(ws, scripts).unwrap();
        let pool = SessionPool::with_limits(base, 16, 2);

        // 1. 16 concurrent threads each fork, apply a disjoint RAM patch, and run critic.play!
        let mut threads = Vec::new();
        for worker_idx in 0..16usize {
            let p = Arc::clone(&pool);
            threads.push(thread::spawn(move || {
                let (sim_id, _, _) = p.fork_session(None, None, None).unwrap();
                let x_offset = (worker_idx as f32) * 0.5;
                let patch_res = crate::tools::call_tool(
                    &p,
                    None,
                    "scene.patch",
                    json!({
                        "session_id": sim_id.as_str(),
                        "ops": [
                            {
                                "op": "update_component",
                                "layer": "actors",
                                "entity": "hero",
                                "component": "Transform3D",
                                "fields": { "pos": [x_offset, 1.0, 0.0] }
                            }
                        ]
                    }),
                )
                .unwrap();
                assert_eq!(patch_res["applied_ops"], 1);

                let play_res = crate::tools::call_tool(
                    &p,
                    None,
                    "critic.play",
                    json!({
                        "session_id": sim_id.as_str(),
                        "max_ticks": 15,
                        "seeds": [worker_idx as u64],
                        "scenario": { "kind": "timeline", "entries": [] },
                        "invariants": [
                            { "kind": "no_script_errors", "id": "ok" }
                        ]
                    }),
                )
                .unwrap();
                assert_eq!(play_res["passed"], true);
                sim_id
            }));
        }

        let mut ids = Vec::new();
        for t in threads {
            ids.push(t.join().unwrap());
        }

        // 2. Verify `max_runs_per_session = 2` evicts `run_0001` once `run_0002` and `run_0003` run!
        let target_sim = &ids[0];
        for expected_run in ["run_0002", "run_0003"] {
            let play_res = crate::tools::call_tool(
                &pool,
                None,
                "critic.play",
                json!({
                    "session_id": target_sim.as_str(),
                    "max_ticks": 5,
                    "scenario": { "kind": "timeline", "entries": [] }
                }),
            )
            .unwrap();
            assert_eq!(play_res["run_id"], expected_run);
        }

        let evicted_err = crate::tools::call_tool(
            &pool,
            None,
            "argus.diff_entity",
            json!({
                "session_id": target_sim.as_str(),
                "run_id": "run_0001",
                "entity": "hero",
                "tick_a": 0,
                "tick_b": 1
            }),
        )
        .unwrap_err();
        assert_eq!(evicted_err.code(), "ERR_RUN_NOT_FOUND");

        // `run_0002` and `run_0003` remain retained.
        for retained in ["run_0002", "run_0003"] {
            let ok = crate::tools::call_tool(
                &pool,
                None,
                "argus.diff_entity",
                json!({
                    "session_id": target_sim.as_str(),
                    "run_id": retained,
                    "entity": "hero",
                    "tick_a": 0,
                    "tick_b": 1
                }),
            )
            .unwrap();
            assert_eq!(ok["entity"], "hero");
        }

        for id in ids {
            pool.close_session(&id, None).unwrap();
        }
        assert_eq!(pool.active_sessions(), 0);
    }

    #[test]
    fn per_transport_ownership_blocks_cross_client_tool_calls_and_reclaim_all_drains_pool() {
        let pool = build_test_pool();
        let client_a = pool.allocate_transport_id("http");
        let client_b = pool.allocate_transport_id("http");
        pool.register_transport(&client_a);
        pool.register_transport(&client_b);
        assert_eq!(pool.live_transport_count(), 2);

        // Client A forks a SimSession via `session.fork`.
        let fork_a =
            crate::tools::call_tool(&pool, Some(&client_a), "session.fork", json!({})).unwrap();
        let sim_a = fork_a["session_id"].as_str().unwrap().to_owned();

        // Client B MUST NOT be able to `scene.inspect`, `scene.patch`, `critic.play`, or
        // `session.close` Client A's SimSession (every call returns ERR_SESSION_NOT_FOUND).
        let err_inspect = crate::tools::call_tool(
            &pool,
            Some(&client_b),
            "scene.inspect",
            json!({ "session_id": sim_a, "entity": "hero" }),
        )
        .unwrap_err();
        assert_eq!(err_inspect.code(), "ERR_SESSION_NOT_FOUND");

        let err_patch = crate::tools::call_tool(
            &pool,
            Some(&client_b),
            "scene.patch",
            json!({
                "session_id": sim_a,
                "ops": [{
                    "op": "update_component",
                    "layer": "actors",
                    "entity": "hero",
                    "component": "Transform3D",
                    "fields": { "pos": [9.0, 9.0, 0.0] }
                }]
            }),
        )
        .unwrap_err();
        assert_eq!(err_patch.code(), "ERR_SESSION_NOT_FOUND");

        let err_play = crate::tools::call_tool(
            &pool,
            Some(&client_b),
            "critic.play",
            json!({
                "session_id": sim_a,
                "max_ticks": 5,
                "scenario": { "kind": "timeline", "entries": [] }
            }),
        )
        .unwrap_err();
        assert_eq!(err_play.code(), "ERR_SESSION_NOT_FOUND");

        let err_close = crate::tools::call_tool(
            &pool,
            Some(&client_b),
            "session.close",
            json!({ "session_id": sim_a }),
        )
        .unwrap_err();
        assert_eq!(err_close.code(), "ERR_SESSION_NOT_FOUND");

        // Direct Rust API caller with `caller_transport = None` also cannot touch Client A's session.
        let err_direct = pool
            .with_session(&SimSessionId(sim_a.clone()), None, |_, _| Ok(()))
            .unwrap_err();
        assert_eq!(err_direct.code(), "ERR_SESSION_NOT_FOUND");

        // Client A can still inspect its own session untouched.
        let ok_inspect = crate::tools::call_tool(
            &pool,
            Some(&client_a),
            "scene.inspect",
            json!({ "session_id": sim_a, "entity": "hero" }),
        )
        .unwrap();
        assert_eq!(ok_inspect["entity"], "hero");

        // Also fork an unowned direct-API session and verify `reclaim_all_sessions` drains ALL
        // entries directly and cancels both.
        let (unowned_id, _, _) = pool.fork_session(None, None, None).unwrap();
        let cancel_a = pool
            .with_session(&SimSessionId(sim_a.clone()), Some(&client_a), |s, _| {
                Ok(Arc::clone(s.cancel_flag()))
            })
            .unwrap();
        let cancel_unowned = pool
            .with_session(&unowned_id, None, |s, _| Ok(Arc::clone(s.cancel_flag())))
            .unwrap();

        assert_eq!(pool.active_sessions(), 2);
        let drained = pool.reclaim_all_sessions();
        assert_eq!(drained, 2);
        assert_eq!(pool.active_sessions(), 0);
        assert_eq!(pool.live_transport_count(), 0);
        assert!(cancel_a.load(Ordering::SeqCst));
        assert!(cancel_unowned.load(Ordering::SeqCst));
    }

    fn make_test_rgba_png(width: u32, height: u32, seed: u8) -> Vec<u8> {
        fn crc32_ieee(bytes: &[u8]) -> u32 {
            let mut crc: u32 = 0xFFFF_FFFF;
            for &b in bytes {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        }
        fn push_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let crc_start = out.len();
            out.extend_from_slice(chunk_type);
            out.extend_from_slice(data);
            let crc = crc32_ieee(&out[crc_start..]);
            out.extend_from_slice(&crc.to_be_bytes());
        }

        let row_bytes = 1 + (width as usize) * 4;
        let raw_len = row_bytes * (height as usize);
        assert!(raw_len <= 65_535);
        let mut raw = Vec::with_capacity(raw_len);
        for y in 0..height {
            raw.push(0); // Filter type 0 (None)
            for x in 0..width {
                raw.push(((x * 13 + y * 7) as u8).wrapping_add(seed));
                raw.push(((x * 5 + y * 17) as u8).wrapping_add(seed.wrapping_mul(3)));
                raw.push(((x * 11 + y * 3) as u8).wrapping_add(seed.wrapping_mul(5)));
                raw.push(255);
            }
        }

        let mut s1: u32 = 1;
        let mut s2: u32 = 0;
        for &b in &raw {
            s1 = (s1 + u32::from(b)) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        let adler = (s2 << 16) | s1;

        let len16 = raw.len() as u16;
        let nlen16 = !len16;
        let mut zlib_stream = Vec::with_capacity(2 + 5 + raw.len() + 4);
        zlib_stream.extend_from_slice(&[0x78, 0x01, 0x01]);
        zlib_stream.extend_from_slice(&len16.to_le_bytes());
        zlib_stream.extend_from_slice(&nlen16.to_le_bytes());
        zlib_stream.extend_from_slice(&raw);
        zlib_stream.extend_from_slice(&adler.to_be_bytes());

        let mut png = Vec::new();
        png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib_stream);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    fn write_file_atomic(path: &std::path::Path, bytes: &[u8]) {
        let parent = path
            .parent()
            .expect("atomic write target must have a parent");
        let file_name = path
            .file_name()
            .expect("atomic write target must have a file name")
            .to_string_lossy();
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
        std::fs::write(&tmp_path, bytes).unwrap();
        std::fs::rename(&tmp_path, path).unwrap();
    }

    #[test]
    fn asset_store_ingest_batch_never_downgrades_final_to_preview_or_overwrites_newer_generation() {
        let tmp = TempTestDir::new("asset_batch_fence");
        let (files, scripts) = multi_scene_fixture();
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        ws.save_to_dir(&tmp.path).unwrap();
        let scripts_dir = tmp.path.join("scripts");
        std::fs::create_dir_all(&scripts_dir).unwrap();
        for (rel_path, src) in &scripts {
            std::fs::write(tmp.path.join(rel_path), src.as_bytes()).unwrap();
        }

        let tex_dir = tmp.path.join("textures");
        std::fs::create_dir_all(&tex_dir).unwrap();
        std::fs::write(tex_dir.join("a_small.png"), make_test_rgba_png(4, 4, 11)).unwrap();
        std::fs::write(tex_dir.join("b_large.png"), make_test_rgba_png(64, 64, 29)).unwrap();
        std::fs::write(tex_dir.join("c_large.png"), make_test_rgba_png(64, 64, 53)).unwrap();
        std::fs::write(tex_dir.join("d_large.png"), make_test_rgba_png(64, 64, 71)).unwrap();

        let base = SharedProjectBase::load_from_dir(&tmp.path).unwrap();
        let pool = SessionPool::new(base);
        let store = Arc::clone(pool.asset_store());

        // 1. Multi-asset `fast_preview: true` batch (small asset A + larger assets B/C/D):
        //    Even if A's background `Preview -> Final` upgrade commits BEFORE the batch finishes
        //    cooking B/C/D, `AssetStore::ingest_batch` must NEVER revert A back to `Preview`!
        let batch_paths = vec![
            "textures/a_small.png".to_owned(),
            "textures/b_large.png".to_owned(),
            "textures/c_large.png".to_owned(),
            "textures/d_large.png".to_owned(),
        ];
        let preview_opts = IngestOptions {
            fast_preview: true,
            ..IngestOptions::default()
        };
        let (batch, _) = store.ingest_batch(&batch_paths, &preview_opts).unwrap();
        assert_eq!(batch.outcomes.len(), 4);

        let disk_manifest_path = tmp
            .path
            .join(".tethys/manifests/textures/a_small.png.manifest.json");

        store.wait_background_jobs();

        // After background upgrades finish, disk manifest, `asset_catalog_snapshot()`, and
        // `asset.manifest` must all report `CookQuality::Final` for asset A.
        let disk_a: AssetManifest =
            serde_json::from_slice(&std::fs::read(&disk_manifest_path).unwrap()).unwrap();
        assert_eq!(disk_a.cook_quality, CookQuality::Final);
        let snap_final = pool.asset_catalog_snapshot();
        let final_a = snap_final.get("textures/a_small.png").unwrap().clone();
        assert_eq!(final_a.cook_quality, CookQuality::Final);
        let manifest_json = crate::tools::call_tool(
            &pool,
            None,
            "asset.manifest",
            json!({ "handle_or_path": "textures/a_small.png" }),
        )
        .unwrap();
        assert_eq!(manifest_json["cook_quality"], "final");

        // Deterministically exercise `ingest_batch`'s post-loop without any background-thread race:
        // re-running `fast_preview: true` on the already-upgraded `Final` asset A must never revert
        // it back to `Preview`.
        let (recheck_batch, _) = store.ingest_batch(&batch_paths, &preview_opts).unwrap();
        assert_eq!(recheck_batch.outcomes.len(), 4);
        assert_eq!(
            pool.asset_catalog_snapshot()
                .get("textures/a_small.png")
                .unwrap()
                .cook_quality,
            CookQuality::Final,
            "post-loop must never revert already-upgraded Final asset A back to Preview"
        );

        // 2. Direct `Final -> Preview` downgrade guard in `publish_manifest_atomic`:
        //    Attempting to publish a `Preview` manifest with the same `content_hash` over an
        //    existing `Final` entry must be ignored without bumping `catalog_rev`.
        let rev_before_downgrade = store.catalog_rev();
        let mut stale_preview_a = final_a.clone();
        stale_preview_a.cook_quality = CookQuality::Preview;
        publish_manifest_atomic(&store.catalog, &store.publish_lock, &stale_preview_a);
        assert_eq!(store.catalog_rev(), rev_before_downgrade);
        assert_eq!(
            pool.asset_catalog_snapshot()
                .get("textures/a_small.png")
                .unwrap()
                .cook_quality,
            CookQuality::Final
        );

        // 3. Re-ingesting with `fast_preview: true` (cache-hit path) must retain `CookQuality::Final`.
        let (cached_batch, _) = store.ingest_batch(&batch_paths, &preview_opts).unwrap();
        assert_eq!(cached_batch.cache_hits, 4);
        assert_eq!(
            pool.asset_catalog_snapshot()
                .get("textures/a_small.png")
                .unwrap()
                .cook_quality,
            CookQuality::Final
        );
        let manifest_after_cache = crate::tools::call_tool(
            &pool,
            None,
            "asset.manifest",
            json!({ "handle_or_path": "textures/a_small.png" }),
        )
        .unwrap();
        assert_eq!(manifest_after_cache["cook_quality"], "final");

        // 4. Concurrent multi-asset batch (gen-1) vs. newer `Final` ingest (gen-2):
        //    Update `a_small.png` to v2 and start a `fast_preview: true` batch on A + fresh
        //    uncached assets, while concurrently updating `a_small.png` to v3 and running a
        //    `fast_preview: false` (`Final`) ingest. Once both finish, the catalog and
        //    `asset.manifest` must retain `CookQuality::Final` matching the latest committed
        //    disk manifest (never reverted to Preview or a superseded generation).
        std::fs::write(tex_dir.join("a_small.png"), make_test_rgba_png(4, 4, 101)).unwrap();
        std::fs::write(tex_dir.join("e_large.png"), make_test_rgba_png(64, 64, 97)).unwrap();
        let pipeline_ref = store.pipeline.as_ref().unwrap();
        let gen_before_v2 = pipeline_ref.current_generation("textures/a_small.png");
        let store_bg = Arc::clone(&store);
        let batch_handle = thread::spawn(move || {
            store_bg
                .ingest_batch(
                    &[
                        "textures/a_small.png".to_owned(),
                        "textures/e_large.png".to_owned(),
                    ],
                    &IngestOptions {
                        fast_preview: true,
                        ..IngestOptions::default()
                    },
                )
                .unwrap()
        });

        // Ensure the gen-1 batch has read v2 and claimed its generation before v3 (gen-2) starts.
        while pipeline_ref.current_generation("textures/a_small.png") == gen_before_v2 {
            thread::yield_now();
        }

        write_file_atomic(&tex_dir.join("a_small.png"), &make_test_rgba_png(4, 4, 202));
        let (v3_batch, _) = store
            .ingest_batch(
                &["textures/a_small.png".to_owned()],
                &IngestOptions {
                    fast_preview: false,
                    ..IngestOptions::default()
                },
            )
            .unwrap();
        assert_eq!(
            v3_batch.outcomes[0].manifest.cook_quality,
            CookQuality::Final
        );

        let _ = batch_handle.join().unwrap();
        store.wait_background_jobs();

        let disk_latest: AssetManifest =
            serde_json::from_slice(&std::fs::read(&disk_manifest_path).unwrap()).unwrap();
        assert_eq!(disk_latest.cook_quality, CookQuality::Final);
        let snap_latest = pool.asset_catalog_snapshot();
        let cat_latest = snap_latest.get("textures/a_small.png").unwrap();
        assert_eq!(cat_latest.cook_quality, CookQuality::Final);
        assert_eq!(cat_latest.content_hash, disk_latest.content_hash);
        let manifest_latest = crate::tools::call_tool(
            &pool,
            None,
            "asset.manifest",
            json!({ "handle_or_path": "textures/a_small.png" }),
        )
        .unwrap();
        assert_eq!(manifest_latest["cook_quality"], "final");
        assert_eq!(manifest_latest["content_hash"], disk_latest.content_hash);
    }

    #[test]
    fn offscreen_renderer_mutex_recovers_from_poison() {
        let _lavapipe_guard = crate::LAVAPIPE_TEST_MUTEX
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let pool = build_test_pool();

        let pool_poison = Arc::clone(&pool);
        let handle = thread::spawn(move || {
            let _guard = pool_poison.renderer.lock().unwrap();
            panic!("simulated renderer panic while holding mutex");
        });
        assert!(handle.join().is_err(), "poisoning thread must panic");
        assert!(
            pool.renderer.is_poisoned(),
            "renderer mutex must be poisoned after panic"
        );

        let result = pool.with_offscreen_renderer(64, 64, |_engine| Ok(42u32));
        assert!(
            !pool.renderer.is_poisoned(),
            "with_offscreen_renderer must clear mutex poison on recovery"
        );

        match result {
            Ok(val) => {
                assert_eq!(val, 42);
                assert!(pool.has_initialized_renderer());
            }
            Err(McpError::Render(ref render_err))
                if render_err.code() == "ERR_RENDER_NO_ADAPTER"
                    && std::env::var("TETHYS_REQUIRE_LAVAPIPE")
                        .ok()
                        .is_none_or(|v| v != "1") =>
            {
                assert!(!pool.has_initialized_renderer());
            }
            Err(other) => panic!(
                "expected renderer poison recovery to succeed (or skip without adapter), got: {other:?}"
            ),
        }
    }

    #[test]
    fn recorded_run_retains_immutable_play_time_asset_catalog_snapshot() {
        use tethys_assets::{AssetKind, Bounds3M};

        let pool = build_test_pool();
        let (sim_id, _, _) = pool.fork_session(None, None, None).unwrap();

        let rev_before_play = pool.asset_catalog_snapshot().catalog_rev();
        let play_res = crate::tools::call_tool(
            &pool,
            None,
            "critic.play",
            json!({
                "session_id": sim_id.as_str(),
                "max_ticks": 5,
                "seeds": [1],
                "scenario": { "kind": "timeline", "entries": [] }
            }),
        )
        .unwrap();
        let run_id_v1 = play_res["run_id"].as_str().unwrap().to_owned();

        // Mutate/publish a new manifest into `AssetStore` AFTER `critic.play`.
        let post_play_manifest = AssetManifest {
            asset_id: "props/post_play_crate.glb".to_owned(),
            content_hash: "b3_1111111111111111111111111111111111111111111111111111111111111111"
                .to_owned(),
            kind: AssetKind::MeshStatic,
            cook_quality: CookQuality::Final,
            bounds_m: Some(Bounds3M::from_min_max([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])),
            pivot: Some("center".to_owned()),
            lods: Vec::new(),
            collider: None,
            materials: Vec::new(),
            skeleton: None,
            animations: Vec::new(),
            sprite: None,
            texture: None,
            audio: None,
            cooked_artifacts: BTreeMap::from([(
                "mesh".to_owned(),
                ".tethys/cooked/post_play_crate/mesh.tmesh".to_owned(),
            )]),
            warnings: Vec::new(),
        };
        let rev_after_upsert = pool
            .asset_store()
            .upsert_manifest(post_play_manifest)
            .unwrap();
        assert!(rev_after_upsert > rev_before_play);

        // Live catalog reflects the new asset...
        let live_catalog = pool.asset_catalog_snapshot();
        assert_eq!(live_catalog.catalog_rev(), rev_after_upsert);
        assert!(live_catalog.get("props/post_play_crate.glb").is_some());

        // ...while the historical `run_id_v1` still resolves its immutable play-time snapshot!
        let historical_catalog = pool
            .with_session(&sim_id, None, |session, _| {
                let (_run, cat) = session.get_run_with_catalog(&run_id_v1)?;
                Ok(cat)
            })
            .unwrap();
        assert_eq!(historical_catalog.catalog_rev(), rev_before_play);
        assert!(
            historical_catalog
                .get("props/post_play_crate.glb")
                .is_none(),
            "post-play AssetStore mutation must not alter historical run's play-time AssetCatalog"
        );

        // A subsequent `critic.play` captures the updated catalog snapshot.
        let play_res_v2 = crate::tools::call_tool(
            &pool,
            None,
            "critic.play",
            json!({
                "session_id": sim_id.as_str(),
                "max_ticks": 5,
                "seeds": [1],
                "scenario": { "kind": "timeline", "entries": [] }
            }),
        )
        .unwrap();
        let run_id_v2 = play_res_v2["run_id"].as_str().unwrap().to_owned();
        let v2_catalog = pool
            .with_session(&sim_id, None, |session, _| {
                let (_run, cat) = session.get_run_with_catalog(&run_id_v2)?;
                Ok(cat)
            })
            .unwrap();
        assert_eq!(v2_catalog.catalog_rev(), rev_after_upsert);
        assert!(v2_catalog.get("props/post_play_crate.glb").is_some());
    }

    #[test]
    fn collect_project_slang_shaders_discovers_nested_and_rejects_symlinks() {
        let tmp = TempTestDir::new("slang_collect");
        let shaders_dir = tmp.path.join("shaders").join("water");
        std::fs::create_dir_all(&shaders_dir).unwrap();
        std::fs::write(
            tmp.path.join("shaders").join("toon.slang"),
            "// toon shader\n",
        )
        .unwrap();
        std::fs::write(shaders_dir.join("ripples.slang"), "// ripples shader\n").unwrap();
        std::fs::write(tmp.path.join("shaders").join("README.txt"), "ignored\n").unwrap();

        let collected = collect_project_slang_shaders(&tmp.path).unwrap();
        assert_eq!(collected.len(), 2);
        assert_eq!(collected["shaders/toon.slang"], "// toon shader\n");
        assert_eq!(
            collected["shaders/water/ripples.slang"],
            "// ripples shader\n"
        );

        #[cfg(unix)]
        {
            let outside = TempTestDir::new("slang_outside");
            let secret = outside.path.join("escape.slang");
            std::fs::write(&secret, "// escaped\n").unwrap();
            let link_path = tmp.path.join("shaders").join("link.slang");
            std::os::unix::fs::symlink(&secret, &link_path).unwrap();

            let err = collect_project_slang_shaders(&tmp.path).unwrap_err();
            assert_eq!(err.code(), "ERR_INVALID_PATH");
        }
    }

    #[test]
    fn spool_temp_filename_uses_part_suffix_not_changeset_json() {
        let tmp_name = format_atomic_temp_name(".tmp", 1234, 7, SPOOL_TEMP_SUFFIX);
        assert_eq!(tmp_name, ".tmp-1234-7.part");
        assert!(
            !tmp_name.ends_with(".changeset.json"),
            "atomic spool temp file must never end with '.changeset.json'"
        );
    }

    #[test]
    fn mid_commit_script_collision_runs_complete_rollback_removing_new_files_and_surfacing_errors()
    {
        let tmp = TempTestDir::new("commit_rollback");
        let (files, scripts) = multi_scene_fixture();
        let ws = ProjectWorkspace::load_from_files(&files).unwrap();
        ws.save_to_dir(&tmp.path).unwrap();

        let scripts_dir = tmp.path.join("scripts");
        std::fs::create_dir_all(&scripts_dir).unwrap();
        for (rel_path, src) in &scripts {
            std::fs::write(tmp.path.join(rel_path), src.as_bytes()).unwrap();
        }
        // Add a baseline script that sorts BEFORE `scripts/b.luau` so the apply phase modifies
        // it on disk before hitting the `scripts/b.luau` collision, verifying rollback restores
        // baseline scripts even after encountering a rollback error on `scripts/b.luau`.
        let baseline_existing_script = "--!strict\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): ()\nend\nreturn M\n";
        std::fs::write(
            tmp.path.join("scripts/00_existing.luau"),
            baseline_existing_script.as_bytes(),
        )
        .unwrap();

        let base = SharedProjectBase::load_from_dir(&tmp.path).unwrap();
        let rev_0 = base.base_rev.clone();
        let pool = SessionPool::new(base);
        let (sim_id, _, _) = pool.fork_session(None, None, None).unwrap();

        // Mutate workspace, modify baseline `scripts/00_existing.luau`, and add two brand-new
        // scripts: `scripts/a.luau` (sorts before `b.luau`, so it is written before failure) and
        // `scripts/b.luau` (which will collide with a directory on disk).
        pool.with_session(&sim_id, None, |session, _| {
            let patch = ScenePatch {
                schema_version: 1,
                base_rev: None,
                scene: Some("scenes/arena".to_owned()),
                ops: vec![PatchOp::UpdateComponent {
                    layer: Some("actors".to_owned()),
                    entity: "hero".to_owned(),
                    component: "Transform3D".to_owned(),
                    fields: BTreeMap::from([("pos".to_owned(), json!([7.0, 2.0, 0.0]))]),
                }],
            };
            session.apply_scene_patch(&patch)?;

            let valid_helper = "--!strict\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): ()\nend\nreturn M\n";
            let modified_existing = "--!strict\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): ()\n    local _x = 1\nend\nreturn M\n";
            session.put_script(
                "scripts/00_existing.luau",
                modified_existing,
                None,
                |op| (op(), 0.1),
            )?;
            session.put_script("scripts/a.luau", valid_helper, None, |op| (op(), 0.1))?;
            session.put_script("scripts/b.luau", valid_helper, None, |op| (op(), 0.1))?;
            Ok(())
        })
        .unwrap();

        let proposed = pool
            .propose_changeset(&sim_id, None, "rollback test".to_owned(), None, None)
            .unwrap();

        // Inject a persistent collision at `scripts/b.luau` (an empty directory) so writing
        // `scripts/00_existing.luau` and `scripts/a.luau` succeeds, writing `scripts/b.luau` fails
        // mid-commit, and rolling back `scripts/b.luau` also reports a non-regular-file removal
        // error while `scripts/a.luau`, `scripts/00_existing.luau`, and workspace files must ALL
        // still be cleanly rolled back!
        let colliding_b = tmp.path.join("scripts/b.luau");
        std::fs::create_dir(&colliding_b).unwrap();

        let err = pool
            .commit_changeset(&proposed.changeset_id, None)
            .unwrap_err();
        assert_eq!(err.code(), "ERR_IO");
        let msg = err.to_string();
        assert!(
            msg.contains("commit persistence failed"),
            "combined Io error must preserve commit failure context, got: {msg}"
        );
        assert!(
            msg.contains("rollback encountered") && msg.contains("scripts/b.luau"),
            "combined Io error must surface rollback failure details, got: {msg}"
        );

        // 1. Newly added `scripts/a.luau` MUST have been removed (no orphan file on disk)!
        assert!(
            !tmp.path.join("scripts/a.luau").exists(),
            "orphan newly-added scripts/a.luau must be cleanly removed during rollback"
        );
        // 2. Modified baseline script `scripts/00_existing.luau` MUST be restored to baseline!
        assert_eq!(
            std::fs::read_to_string(tmp.path.join("scripts/00_existing.luau")).unwrap(),
            baseline_existing_script,
            "modified baseline script must be restored on rollback"
        );
        // 3. Workspace files on disk MUST be restored to baseline `rev_0`!
        let reloaded_ws = ProjectWorkspace::load_from_dir(&tmp.path).unwrap();
        assert_eq!(reloaded_ws.revision_hash().unwrap(), rev_0);
        // 4. In-memory `pool.head()` MUST NOT have advanced and spool status remains PendingReview!
        assert_eq!(pool.head().base_rev, rev_0);
        let spool_path = tmp
            .path
            .join(DEFAULT_CHANGESETS_DIR)
            .join(format!("{}.changeset.json", proposed.changeset_id));
        let spooled: PendingChangeSet =
            serde_json::from_str(&std::fs::read_to_string(&spool_path).unwrap()).unwrap();
        assert_eq!(spooled.status, ChangeSetStatus::PendingReview);
    }
}
