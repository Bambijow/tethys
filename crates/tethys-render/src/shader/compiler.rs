//! `Slang-Core` compiler facade, backend trait, native Khronos `slangc` CLI backend, diagnostic
//! parser, dual `naga 25.0.1` ground-truth verifier, and hermetic composite BLAKE3 cache pipeline.
//!
//! Only compiled when the dev/build `slang-compiler` feature is enabled. The native process /
//! filesystem backend ([`LibSlangCliBackend`]) is additionally gated to `not(target_arch = "wasm32")`.

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::process::Command;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

use crate::shader::cache::{
    CachedCompileOutcome, SLANG_CACHE_SCHEMA_VERSION, SlangShaderCache, compute_slang_cache_key,
};
use crate::shader::model::{
    CompiledShaderArtifact, ERR_SLANG_COMPILE, ERR_SLANG_SYNTAX, ShaderDiagnostic,
    ShaderDiagnosticSeverity, ShaderPipelineProfile,
};
use crate::shader::naga_audit::{
    cross_check_spirv_wgsl_reflection, parse_and_audit_spirv, parse_and_audit_wgsl,
    parse_slang_reflection_json, reconcile_reflections,
};
use crate::shader::prelude::{
    compose_slang_core_source, normalize_shader_line_endings, prelude_for_profile,
};
use crate::shader::scanner::scan_slang_core_portability;

/// SPIR-V binary magic word (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Base CLI arguments passed to `slangc` for SPIR-V compilation (column-major matrix ABI pinned).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const SLANGC_SPIRV_ARGS: &[&str] = &[
    "-target",
    "spirv",
    "-emit-spirv-directly",
    "-fvk-use-entrypoint-name",
    "-matrix-layout-column-major",
];

/// Base CLI arguments passed to `slangc` for WebGPU Core WGSL compilation (column-major matrix ABI pinned).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const SLANGC_WGSL_ARGS: &[&str] = &["-target", "wgsl", "-matrix-layout-column-major"];

/// Backend failure classification distinguishing deterministic source diagnostics (safe to
/// negatively cache) from transient infrastructure/I/O failures (never cached).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SlangBackendError {
    /// Deterministic source-caused compiler diagnostics (e.g. parsed `slangc` syntax/semantic errors).
    Diagnostics(Vec<ShaderDiagnostic>),
    /// Transient infrastructure, process-spawn, missing-tool, or filesystem I/O failure.
    /// Never inserted into RAM or disk caches.
    Infra(ShaderDiagnostic),
}

/// Raw compiler output produced by a [`SlangCompilerBackend`] prior to dual `naga` ground-truth
/// verification and `SharedPipelineLayouts` reflection checking.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RawSlangCompileOutput {
    /// Compiled SPIR-V words (little-endian `u32` stream starting with [`SPIRV_MAGIC`]).
    pub spirv: Vec<u32>,
    /// Compiled WebGPU Core WGSL source text.
    pub wgsl: String,
    /// Optional raw Khronos Slang `-reflection-json` payload.
    pub reflection_json: Option<String>,
}

/// Pluggable backend compiling composed `Slang-Core` source to SPIR-V + WGSL + reflection JSON.
pub trait SlangCompilerBackend: Send + Sync {
    /// Returns a deterministic compiler version fingerprint mixed into the composite BLAKE3 cache key.
    fn version_fingerprint(&self) -> &str;

    /// Compiles `composed_source` (which already contains the bundled prelude and `#line 1`) into
    /// SPIR-V, WGSL, and optional Slang reflection JSON.
    fn compile_slang_source(
        &self,
        canonical_path: &str,
        composed_source: &str,
        profile: ShaderPipelineProfile,
    ) -> Result<RawSlangCompileOutput, SlangBackendError>;
}

/// High-level `Slang-Core` compiler orchestrating:
/// 1. LF line-ending normalization
/// 2. Composite BLAKE3 cache lookup (hits on both `Ok` artifacts and `Err` diagnostics)
/// 3. Comment/string-aware lexical pre-scan (`#include`/`import`, `Slang-RT`, non-WebGPU)
/// 4. Bundled prelude + `#line 1 "<canonical_path>"` composition
/// 5. Backend compilation to SPIR-V + WGSL + reflection JSON
/// 6. Dual `naga 25.0.1` (`Capabilities::empty()`) validation + lowered-IR ground-truth audit
/// 7. `SharedPipelineLayouts` reflection binding compatibility verification
#[derive(Debug)]
pub struct SlangShaderCompiler<B: SlangCompilerBackend> {
    backend: B,
    cache: SlangShaderCache,
}

impl<B: SlangCompilerBackend> SlangShaderCompiler<B> {
    /// Creates a new compiler wrapping `backend` with `cache`.
    #[must_use]
    pub fn new(backend: B, cache: SlangShaderCache) -> Self {
        Self { backend, cache }
    }

    /// Returns a reference to the underlying [`SlangCompilerBackend`].
    #[inline]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns a reference to the underlying [`SlangShaderCache`].
    #[inline]
    pub fn cache(&self) -> &SlangShaderCache {
        &self.cache
    }

    /// Returns a mutable reference to the underlying [`SlangShaderCache`].
    #[inline]
    pub fn cache_mut(&mut self) -> &mut SlangShaderCache {
        &mut self.cache
    }

    /// Computes the composite BLAKE3 cache key for `(user_source, profile)` using this compiler's
    /// active backend version fingerprint and bundled prelude.
    pub fn cache_key_for(&self, user_source: &str, profile: ShaderPipelineProfile) -> String {
        let normalized = normalize_shader_line_endings(user_source);
        compute_slang_cache_key(
            SLANG_CACHE_SCHEMA_VERSION,
            self.backend.version_fingerprint(),
            prelude_for_profile(profile),
            profile,
            &normalized,
        )
    }

    /// Compiles `user_source` (identified by `canonical_path`) for `profile`, serving cached
    /// `Ok`/deterministic-`Err` outcomes in O(1) on warm cache hits (stamping `canonical_path`
    /// onto every returned artifact or diagnostic) and never negatively caching transient
    /// [`SlangBackendError::Infra`] failures.
    pub fn compile(
        &mut self,
        canonical_path: &str,
        user_source: &str,
        profile: ShaderPipelineProfile,
    ) -> Result<CompiledShaderArtifact, Vec<ShaderDiagnostic>> {
        let normalized = normalize_shader_line_endings(user_source);
        let cache_key = compute_slang_cache_key(
            SLANG_CACHE_SCHEMA_VERSION,
            self.backend.version_fingerprint(),
            prelude_for_profile(profile),
            profile,
            &normalized,
        );

        if let Some(hit) = self.cache.get(&cache_key) {
            return hit.to_result_for_path(canonical_path);
        }

        match self.compile_uncached(canonical_path, &normalized, profile) {
            Ok(artifact) => {
                self.cache.insert(
                    cache_key,
                    CachedCompileOutcome::Ok {
                        artifact: artifact.clone(),
                    },
                );
                Ok(artifact)
            }
            Err(SlangBackendError::Diagnostics(diags)) => {
                self.cache.insert(
                    cache_key,
                    CachedCompileOutcome::Err {
                        diagnostics: diags.clone(),
                    },
                );
                Err(diags)
            }
            Err(SlangBackendError::Infra(diag)) => {
                // Never insert transient infrastructure/I/O errors into RAM or disk cache.
                Err(vec![diag])
            }
        }
    }

    fn compile_uncached(
        &self,
        canonical_path: &str,
        normalized_user_source: &str,
        profile: ShaderPipelineProfile,
    ) -> Result<CompiledShaderArtifact, SlangBackendError> {
        // 1. Hermetic lexical pre-scanner (exact 1-based line numbers).
        let scan_diags = scan_slang_core_portability(canonical_path, normalized_user_source);
        if scan_diags
            .iter()
            .any(|d| d.severity == ShaderDiagnosticSeverity::Error)
        {
            return Err(SlangBackendError::Diagnostics(scan_diags));
        }

        // 2. Compose prelude + `#line 1 "<canonical_path>"` + user source.
        let composed = compose_slang_core_source(canonical_path, normalized_user_source, profile);

        // 3. Backend compilation (SPIR-V + WGSL + reflection JSON).
        let raw = self
            .backend
            .compile_slang_source(canonical_path, &composed, profile)?;

        if raw.spirv.first().copied() != Some(SPIRV_MAGIC) {
            return Err(SlangBackendError::Infra(ShaderDiagnostic::error(
                ERR_SLANG_COMPILE,
                canonical_path,
                None,
                "compiled SPIR-V binary is empty or missing magic header 0x07230203",
                Some(
                    "Verify `slangc -target spirv` succeeded and produced a valid SPIR-V binary."
                        .to_owned(),
                ),
            )));
        }

        // 4. Dual `naga 25.0.1` (`Capabilities::empty()`) lowered-IR ground-truth verification.
        let wgsl_report = parse_and_audit_wgsl(canonical_path, &raw.wgsl, profile)
            .map_err(SlangBackendError::Diagnostics)?;
        let spv_report = parse_and_audit_spirv(canonical_path, &raw.spirv, profile)
            .map_err(SlangBackendError::Diagnostics)?;

        let cross_diags = cross_check_spirv_wgsl_reflection(
            canonical_path,
            &wgsl_report.reflection,
            &spv_report.reflection,
        );

        let mut all_diags = Vec::new();
        for diag in wgsl_report
            .diagnostics
            .into_iter()
            .chain(spv_report.diagnostics)
            .chain(cross_diags)
        {
            if !all_diags.contains(&diag) {
                all_diags.push(diag);
            }
        }
        if all_diags
            .iter()
            .any(|d| d.severity == ShaderDiagnosticSeverity::Error)
        {
            return Err(SlangBackendError::Diagnostics(all_diags));
        }

        // 5. Reconcile authoritative lowered-IR reflection with optional Slang JSON reflection.
        let slang_refl = raw
            .reflection_json
            .as_deref()
            .and_then(|json| parse_slang_reflection_json(json).ok());
        let reflection = reconcile_reflections(&wgsl_report.reflection, slang_refl.as_ref());

        let content_hash = blake3::hash(normalized_user_source.as_bytes())
            .to_hex()
            .to_string();

        Ok(CompiledShaderArtifact {
            path: canonical_path.to_owned(),
            content_hash,
            profile,
            spirv: raw.spirv,
            wgsl: raw.wgsl,
            reflection,
        })
    }
}

enum RustDiagHeader {
    Diagnostic {
        severity: ShaderDiagnosticSeverity,
        has_code: bool,
        message: String,
    },
    Note,
}

struct PendingRustDiag {
    severity: ShaderDiagnosticSeverity,
    has_code: bool,
    message: String,
    primary_loc: Option<(String, Option<u32>)>,
    user_loc: Option<(String, Option<u32>)>,
    detail: Option<String>,
    in_note: bool,
}

impl PendingRustDiag {
    fn finish(self, default_file: &str) -> Option<ShaderDiagnostic> {
        if !self.has_code && self.primary_loc.is_none() && self.user_loc.is_none() {
            return None;
        }
        let (file, line) = if let Some((f, l)) = self.user_loc {
            (f, l)
        } else if let Some((f, l)) = self.primary_loc {
            (f, l)
        } else {
            (default_file.to_owned(), None)
        };
        let message = match self.detail {
            Some(detail) if detail.starts_with(&self.message) => detail,
            Some(detail) if !self.message.contains(&detail) => {
                if self.message.is_empty() {
                    detail
                } else {
                    format!("{}: {detail}", self.message)
                }
            }
            _ => self.message,
        };
        Some(ShaderDiagnostic {
            code: ERR_SLANG_SYNTAX.to_owned(),
            severity: self.severity,
            file,
            line,
            message,
            hint: None,
        })
    }
}

fn paths_match(reported: &str, canonical: &str) -> bool {
    let norm_reported = reported.replace('\\', "/");
    let norm_canonical = canonical.replace('\\', "/");
    norm_reported == norm_canonical
        || norm_reported
            .strip_prefix("./")
            .is_some_and(|stripped| stripped == norm_canonical)
        || norm_canonical
            .strip_prefix("./")
            .is_some_and(|stripped| norm_reported == stripped)
}

fn split_file_and_line(location: &str) -> Option<(String, u32)> {
    let parts: Vec<&str> = location.rsplitn(3, ':').collect();
    if let [col_str, line_str, file_part] = parts.as_slice()
        && col_str.parse::<u32>().is_ok()
        && let Ok(line_num) = line_str.parse::<u32>()
    {
        let file = file_part.trim();
        if !file.is_empty() {
            return Some((file.to_owned(), line_num));
        }
    }
    if let Some((file_part, line_str)) = location.rsplit_once(':')
        && let Ok(line_num) = line_str.parse::<u32>()
    {
        let file = file_part.trim();
        if !file.is_empty() {
            return Some((file.to_owned(), line_num));
        }
    }
    None
}

fn parse_rust_location_line(trimmed: &str) -> Option<(String, Option<u32>)> {
    let rest = trimmed.strip_prefix("-->")?.trim();
    if rest.is_empty() {
        return None;
    }
    split_file_and_line(rest).map(|(file, line)| (file, Some(line)))
}

fn parse_rust_style_header(trimmed: &str) -> Option<RustDiagHeader> {
    if let Some(rest) = trimmed.strip_prefix("note")
        && (rest.starts_with(':') || (rest.starts_with('[') && rest.contains("]:")))
    {
        return Some(RustDiagHeader::Note);
    }
    for (prefix, severity) in [
        ("fatal error", ShaderDiagnosticSeverity::Error),
        ("error", ShaderDiagnosticSeverity::Error),
        ("warning", ShaderDiagnosticSeverity::Warning),
    ] {
        let Some(rest) = trimmed.strip_prefix(prefix) else {
            continue;
        };
        if let Some(msg) = rest.strip_prefix(':') {
            return Some(RustDiagHeader::Diagnostic {
                severity,
                has_code: false,
                message: msg.trim().to_owned(),
            });
        }
        if let Some(after_open) = rest.strip_prefix('[')
            && let Some((code_part, after_close)) = after_open.split_once("]:")
            && !code_part.trim().is_empty()
        {
            return Some(RustDiagHeader::Diagnostic {
                severity,
                has_code: true,
                message: after_close.trim().to_owned(),
            });
        }
    }
    None
}

fn is_rust_diag_body_line(trimmed: &str) -> bool {
    if trimmed.starts_with('|') {
        return true;
    }
    if trimmed.ends_with('\'')
        && trimmed.len() >= 2
        && trimmed[..trimmed.len() - 1].chars().all(|c| c == '-')
    {
        return true;
    }
    if let Some((left, _)) = trimmed.split_once('|') {
        let left_trimmed = left.trim();
        if !left_trimmed.is_empty() && left_trimmed.chars().all(|c| c.is_ascii_digit()) {
            return true;
        }
    }
    false
}

fn extract_rust_annotation_detail(trimmed: &str) -> Option<&str> {
    let after_bar = trimmed.strip_prefix('|')?.trim();
    if after_bar.is_empty() {
        return None;
    }
    let after_carets = after_bar.trim_start_matches(['^', '~', '-']).trim();
    if after_carets.is_empty() {
        return None;
    }
    Some(after_carets)
}

/// Parses only structured `slangc` diagnostic blocks/lines:
/// - Legacy single-line `<path>(<line>): error/warning ...` and `<path>:<line>:<col>: error/warning: ...`
/// - `slangc v2026+` Rust-style multi-line `error[E...]: ...` / `warning[E...]: ...` + `--> path:line:col`
///   with `note:` continuation frames (preferring the user's `default_file` location when present).
///
/// Does not synthesize a fallback entry for unstructured stderr.
fn parse_structured_slangc_stderr(default_file: &str, stderr: &str) -> Vec<ShaderDiagnostic> {
    let mut diagnostics = Vec::new();
    let mut active_rust: Option<PendingRustDiag> = None;

    for raw_line in stderr.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some((file, line)) = parse_rust_location_line(trimmed) {
            if let Some(diag) = active_rust.as_mut() {
                if !diag.in_note && diag.primary_loc.is_none() {
                    diag.primary_loc = Some((file.clone(), line));
                }
                if diag.user_loc.is_none() && paths_match(&file, default_file) {
                    diag.user_loc = Some((file, line));
                }
            }
            continue;
        }

        if let Some(header) = parse_rust_style_header(trimmed) {
            match header {
                RustDiagHeader::Note => {
                    if let Some(diag) = active_rust.as_mut() {
                        diag.in_note = true;
                    }
                }
                RustDiagHeader::Diagnostic {
                    severity,
                    has_code,
                    message,
                } => {
                    if let Some(prev) = active_rust.take().and_then(|d| d.finish(default_file)) {
                        diagnostics.push(prev);
                    }
                    active_rust = Some(PendingRustDiag {
                        severity,
                        has_code,
                        message,
                        primary_loc: None,
                        user_loc: None,
                        detail: None,
                        in_note: false,
                    });
                }
            }
            continue;
        }

        if let Some(diag) = active_rust.as_mut()
            && is_rust_diag_body_line(trimmed)
        {
            if !diag.in_note
                && diag.detail.is_none()
                && let Some(detail) = extract_rust_annotation_detail(trimmed)
            {
                diag.detail = Some(detail.to_owned());
            }
            continue;
        }

        if let Some(diag) = parse_single_slangc_diagnostic_line(default_file, trimmed) {
            if let Some(prev) = active_rust.take().and_then(|d| d.finish(default_file)) {
                diagnostics.push(prev);
            }
            diagnostics.push(diag);
        }
    }

    if let Some(prev) = active_rust.take().and_then(|d| d.finish(default_file)) {
        diagnostics.push(prev);
    }

    diagnostics
}

/// Parses `slangc` stderr diagnostics (legacy single-line `<path>(<line>): error <id>: <msg>` /
/// `<path>:<line>:<col>: error: <msg>` and `slangc v2026+` Rust-style multi-line `error[E...]: ...`
/// + `--> <path>:<line>:<col>`) into structured [`ShaderDiagnostic`] entries.
pub fn parse_slangc_stderr(default_file: &str, stderr: &str) -> Vec<ShaderDiagnostic> {
    let mut diagnostics = parse_structured_slangc_stderr(default_file, stderr);
    if diagnostics.is_empty() && !stderr.trim().is_empty() {
        diagnostics.push(ShaderDiagnostic::error(
            ERR_SLANG_COMPILE,
            default_file,
            None,
            stderr.trim().to_owned(),
            Some(
                "Inspect the Slang compiler message and ensure valid Slang-Core syntax.".to_owned(),
            ),
        ));
    }
    diagnostics
}

fn parse_single_slangc_diagnostic_line(
    default_file: &str,
    line_text: &str,
) -> Option<ShaderDiagnostic> {
    // Pattern A: `<file>(<line>): error <id>: <msg>` or `<file>(<line>): warning <id>: <msg>`
    if let Some(open_paren) = line_text.find('(')
        && let Some(close_rel) = line_text[open_paren + 1..].find("):")
    {
        let close_paren = open_paren + 1 + close_rel;
        let file_part = line_text[..open_paren].trim();
        let line_num_str = line_text[open_paren + 1..close_paren].trim();
        if let Ok(line_num) = line_num_str.parse::<u32>() {
            let rest = line_text[close_paren + 2..].trim();
            if let Some((severity, msg)) = split_severity_and_message(rest) {
                let file = if file_part.is_empty() {
                    default_file.to_owned()
                } else {
                    file_part.to_owned()
                };
                return Some(ShaderDiagnostic {
                    code: ERR_SLANG_SYNTAX.to_owned(),
                    severity,
                    file,
                    line: Some(line_num),
                    message: msg.to_owned(),
                    hint: None,
                });
            }
        }
    }

    // Pattern B: `<file>:<line>:<col>: error: <msg>` or `<file>:<line>: error: <msg>`
    // Locate severity marker first so Windows drive letters (`C:\...`) or paths with colons work cleanly.
    for (marker, severity) in [
        (": error", ShaderDiagnosticSeverity::Error),
        (": fatal error", ShaderDiagnosticSeverity::Error),
        (": warning", ShaderDiagnosticSeverity::Warning),
    ] {
        if let Some(sev_pos) = line_text.find(marker) {
            let prefix = &line_text[..sev_pos];
            let after_marker = line_text[sev_pos + 2..].trim();
            let msg = after_marker
                .find(':')
                .map_or(after_marker, |idx| after_marker[idx + 1..].trim());

            let parts: Vec<&str> = prefix.rsplitn(3, ':').collect();
            let (file, line_num) = match parts.as_slice() {
                [col_or_line, maybe_line, file_prefix]
                    if col_or_line.parse::<u32>().is_ok() && maybe_line.parse::<u32>().is_ok() =>
                {
                    (
                        (*file_prefix).trim().to_owned(),
                        maybe_line.parse::<u32>().ok(),
                    )
                }
                [maybe_line, file_prefix] if maybe_line.parse::<u32>().is_ok() => (
                    (*file_prefix).trim().to_owned(),
                    maybe_line.parse::<u32>().ok(),
                ),
                _ => (default_file.to_owned(), None),
            };
            let file = if file.is_empty() {
                default_file.to_owned()
            } else {
                file
            };
            return Some(ShaderDiagnostic {
                code: ERR_SLANG_SYNTAX.to_owned(),
                severity,
                file,
                line: line_num,
                message: msg.to_owned(),
                hint: None,
            });
        }
    }

    None
}

fn split_severity_and_message(rest: &str) -> Option<(ShaderDiagnosticSeverity, &str)> {
    for (prefix, severity) in [
        ("fatal error", ShaderDiagnosticSeverity::Error),
        ("error", ShaderDiagnosticSeverity::Error),
        ("warning", ShaderDiagnosticSeverity::Warning),
    ] {
        if let Some(after) = rest.strip_prefix(prefix)
            && let Some(colon) = after.find(':')
        {
            return Some((severity, after[colon + 1..].trim()));
        }
    }
    None
}

/// Discovers a native Khronos `slangc` executable in canonical precedence order:
/// `TETHYS_SLANGC` -> `SLANG_DIR/bin/slangc` -> `VULKAN_SDK/bin/slangc` -> `PATH`.
#[cfg(not(target_arch = "wasm32"))]
pub fn discover_slangc_binary() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "slangc.exe"
    } else {
        "slangc"
    };

    if let Ok(explicit) = std::env::var("TETHYS_SLANGC")
        && !explicit.trim().is_empty()
    {
        let candidate = PathBuf::from(explicit);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    for env_dir in ["SLANG_DIR", "VULKAN_SDK"] {
        if let Ok(root) = std::env::var(env_dir)
            && !root.trim().is_empty()
        {
            let candidate = PathBuf::from(root).join("bin").join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct ScopedTempDir {
    path: PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl ScopedTempDir {
    pub(crate) fn create(prefix: &str) -> std::io::Result<Self> {
        Self::create_in(&std::env::temp_dir(), prefix)
    }

    pub(crate) fn create_in(base_dir: &Path, prefix: &str) -> std::io::Result<Self> {
        static NONCE: AtomicU64 = AtomicU64::new(0);
        const MAX_ATTEMPTS: usize = 1024;
        let pid = std::process::id();
        for _ in 0..MAX_ATTEMPTS {
            let seq = NONCE.fetch_add(1, Ordering::Relaxed);
            let path = base_dir.join(format!("{prefix}_{pid}_{seq}"));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "failed to exclusively create scoped temp dir with prefix '{prefix}' after {MAX_ATTEMPTS} attempts"
            ),
        ))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Native Khronos `slangc` CLI backend emitting SPIR-V, WGSL, and official Slang reflection JSON
/// inside an RAII-cleaned temporary workspace directory.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
pub struct LibSlangCliBackend {
    slangc_path: PathBuf,
    version_fingerprint: String,
}

#[cfg(not(target_arch = "wasm32"))]
impl LibSlangCliBackend {
    /// Auto-discovers `slangc` (`TETHYS_SLANGC` -> `SLANG_DIR` -> `VULKAN_SDK` -> `PATH`) and
    /// captures its `slangc -v` version fingerprint once at initialization.
    pub fn discover() -> Result<Self, ShaderDiagnostic> {
        let path = discover_slangc_binary().ok_or_else(|| {
            ShaderDiagnostic::error(
                ERR_SLANG_COMPILE,
                "<slangc>",
                None,
                "Khronos `slangc` compiler executable was not found",
                Some(
                    "Install Khronos Slang or set `TETHYS_SLANGC` / `SLANG_DIR` / `VULKAN_SDK`."
                        .to_owned(),
                ),
            )
        })?;
        Self::from_path(path)
    }

    /// Initializes a [`LibSlangCliBackend`] from an explicit `slangc` executable path.
    pub fn from_path(slangc_path: PathBuf) -> Result<Self, ShaderDiagnostic> {
        let output = Command::new(&slangc_path)
            .arg("-v")
            .output()
            .map_err(|err| {
                ShaderDiagnostic::error(
                    ERR_SLANG_COMPILE,
                    "<slangc>",
                    None,
                    format!(
                        "failed to query version from `{}`: {err}",
                        slangc_path.display()
                    ),
                    Some(
                        "Verify `slangc` is executable and has required shared libraries."
                            .to_owned(),
                    ),
                )
            })?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let raw_version = if !stdout.trim().is_empty() {
            stdout.trim().to_owned()
        } else if !stderr.trim().is_empty() {
            stderr.trim().to_owned()
        } else {
            "slangc-unknown-version".to_owned()
        };
        let version_fingerprint = format!("slangc:{raw_version}");
        Ok(Self {
            slangc_path,
            version_fingerprint,
        })
    }

    /// Returns the discovered `slangc` executable path.
    #[inline]
    pub fn slangc_path(&self) -> &Path {
        &self.slangc_path
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl SlangCompilerBackend for LibSlangCliBackend {
    fn version_fingerprint(&self) -> &str {
        &self.version_fingerprint
    }

    fn compile_slang_source(
        &self,
        canonical_path: &str,
        composed_source: &str,
        _profile: ShaderPipelineProfile,
    ) -> Result<RawSlangCompileOutput, SlangBackendError> {
        let temp_dir = ScopedTempDir::create("tethys_slangc").map_err(|err| {
            SlangBackendError::Infra(ShaderDiagnostic::error(
                ERR_SLANG_COMPILE,
                canonical_path,
                None,
                format!("failed to create scoped temp dir for slangc: {err}"),
                None,
            ))
        })?;

        let input_path = temp_dir.path().join("shader.slang");
        let spv_path = temp_dir.path().join("shader.spv");
        let wgsl_path = temp_dir.path().join("shader.wgsl");
        let refl_path = temp_dir.path().join("shader.reflection.json");

        std::fs::write(&input_path, composed_source).map_err(|err| {
            SlangBackendError::Infra(ShaderDiagnostic::error(
                ERR_SLANG_COMPILE,
                canonical_path,
                None,
                format!("failed to write temporary slang input: {err}"),
                None,
            ))
        })?;

        // 1. Emit SPIR-V + official Slang JSON reflection with pinned column-major matrix layout.
        let spv_out = Command::new(&self.slangc_path)
            .arg(&input_path)
            .args(SLANGC_SPIRV_ARGS)
            .arg("-o")
            .arg(&spv_path)
            .arg("-reflection-json")
            .arg(&refl_path)
            .output()
            .map_err(|err| {
                SlangBackendError::Infra(ShaderDiagnostic::error(
                    ERR_SLANG_COMPILE,
                    canonical_path,
                    None,
                    format!("failed to execute slangc (spirv target): {err}"),
                    None,
                ))
            })?;
        if !spv_out.status.success() {
            let stderr = String::from_utf8_lossy(&spv_out.stderr);
            let diags = parse_structured_slangc_stderr(canonical_path, &stderr);
            if !diags.is_empty() {
                return Err(SlangBackendError::Diagnostics(diags));
            }
            let detail = if stderr.trim().is_empty() {
                format!("slangc SPIR-V compilation exited with {}", spv_out.status)
            } else {
                format!(
                    "slangc SPIR-V compilation exited with {} without structured diagnostics: {}",
                    spv_out.status,
                    stderr.trim()
                )
            };
            return Err(SlangBackendError::Infra(ShaderDiagnostic::error(
                ERR_SLANG_COMPILE,
                canonical_path,
                None,
                detail,
                None,
            )));
        }

        // 2. Emit WebGPU Core WGSL with pinned column-major matrix layout.
        let wgsl_out = Command::new(&self.slangc_path)
            .arg(&input_path)
            .args(SLANGC_WGSL_ARGS)
            .arg("-o")
            .arg(&wgsl_path)
            .output()
            .map_err(|err| {
                SlangBackendError::Infra(ShaderDiagnostic::error(
                    ERR_SLANG_COMPILE,
                    canonical_path,
                    None,
                    format!("failed to execute slangc (wgsl target): {err}"),
                    None,
                ))
            })?;
        if !wgsl_out.status.success() {
            let stderr = String::from_utf8_lossy(&wgsl_out.stderr);
            let diags = parse_structured_slangc_stderr(canonical_path, &stderr);
            if !diags.is_empty() {
                return Err(SlangBackendError::Diagnostics(diags));
            }
            let detail = if stderr.trim().is_empty() {
                format!("slangc WGSL compilation exited with {}", wgsl_out.status)
            } else {
                format!(
                    "slangc WGSL compilation exited with {} without structured diagnostics: {}",
                    wgsl_out.status,
                    stderr.trim()
                )
            };
            return Err(SlangBackendError::Infra(ShaderDiagnostic::error(
                ERR_SLANG_COMPILE,
                canonical_path,
                None,
                detail,
                None,
            )));
        }

        let spv_bytes = std::fs::read(&spv_path).map_err(|err| {
            SlangBackendError::Infra(ShaderDiagnostic::error(
                ERR_SLANG_COMPILE,
                canonical_path,
                None,
                format!("failed to read compiled SPIR-V output: {err}"),
                None,
            ))
        })?;
        if spv_bytes.len() % 4 != 0 || spv_bytes.is_empty() {
            return Err(SlangBackendError::Infra(ShaderDiagnostic::error(
                ERR_SLANG_COMPILE,
                canonical_path,
                None,
                format!(
                    "compiled SPIR-V byte length ({}) is empty or not a multiple of 4",
                    spv_bytes.len()
                ),
                None,
            )));
        }
        let spirv: Vec<u32> = spv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let wgsl = std::fs::read_to_string(&wgsl_path).map_err(|err| {
            SlangBackendError::Infra(ShaderDiagnostic::error(
                ERR_SLANG_COMPILE,
                canonical_path,
                None,
                format!("failed to read compiled WGSL output: {err}"),
                None,
            ))
        })?;

        let reflection_json = std::fs::read_to_string(&refl_path).ok();

        Ok(RawSlangCompileOutput {
            spirv,
            wgsl,
            reflection_json,
        })
    }
}
