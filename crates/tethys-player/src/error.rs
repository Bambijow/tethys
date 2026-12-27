//! Structured error types ([`PlayerError`], [`PlayerResult`]) and stable uppercase machine error
//! codes for `tethys-player`.

use tethys_argus::ArgusError;
use tethys_assets::AssetError;
use tethys_audio::AudioError;
use tethys_render::RenderError;
use tethys_scene::SceneError;
use tethys_script::ScriptError;
use tethys_sim::SimError;

/// Convenience result alias for `tethys-player` operations.
pub type PlayerResult<T> = Result<T, PlayerError>;

/// Structured error returned by `tethys-player` ChangeSet staging, diffing, atomic review
/// persistence, time-travel inspection, and interactive windowing/overlay lifecycle.
#[derive(Debug, thiserror::Error)]
pub enum PlayerError {
    /// Filesystem or OS I/O failure.
    #[error("player I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Upstream `tethys-scene` workspace, validation, or patch failure.
    #[error("scene error: {0}")]
    Scene(#[from] SceneError),

    /// Upstream `tethys-argus` simulation bootstrap, replay, or inspection failure.
    #[error("argus error: {0}")]
    Argus(#[from] ArgusError),

    /// Upstream `tethys-render` GPU/presentation failure.
    #[error("render error: {0}")]
    Render(#[from] RenderError),

    /// Upstream `tethys-audio` mixer or backend failure.
    #[error("audio error: {0}")]
    Audio(#[from] AudioError),

    /// Upstream `tethys-script` Luau validation, compilation, or runtime failure.
    #[error("script error: {0}")]
    Script(#[from] ScriptError),

    /// Upstream `tethys-sim` simulation world or UI layout failure.
    #[error("sim error: {0}")]
    Sim(#[from] SimError),

    /// Upstream `tethys-assets` runtime asset catalog or codec failure.
    #[error("asset error: {0}")]
    Asset(#[from] AssetError),

    /// Malformed, unsupported, or structurally invalid ChangeSet payload.
    #[error("invalid changeset: {reason}")]
    InvalidChangeSet {
        /// Human-readable reason explaining why the ChangeSet was rejected.
        reason: String,
    },

    /// Unsafe, escaping, non-conforming, or symlink-traversing workspace path.
    #[error("path escape rejected for '{path}': {reason}")]
    PathEscape {
        /// Offending workspace-relative or raw path string.
        path: String,
        /// Human-readable explanation of the containment violation.
        reason: String,
    },

    /// Optimistic-concurrency revision mismatch detected before mutating disk.
    #[error("stale revision during {operation}: expected '{expected}', found '{actual}'")]
    StaleRevision {
        /// Revision hash expected by the operation precondition.
        expected: String,
        /// Current revision hash observed on disk.
        actual: String,
        /// Name of the guarded operation (e.g. `"approve"` or `"revert"`).
        operation: &'static str,
    },

    /// Invalid ChangeSet lifecycle state transition.
    #[error("invalid changeset state: {reason}")]
    ChangeSetState {
        /// Human-readable explanation of the disallowed state transition.
        reason: String,
    },

    /// A guarded commit or revert operation failed AND its recovery rollback/roll-forward also
    /// failed, leaving on-disk state potentially inconsistent.
    #[error("{operation} failed ({cause}); recovery rollback also failed ({rollback_error})")]
    RollbackFailed {
        /// Name of the guarded operation (e.g. `"approve"` or `"revert"`).
        operation: &'static str,
        /// Primary failure that triggered recovery.
        cause: String,
        /// Secondary failure encountered while rolling back or rolling forward.
        rollback_error: String,
    },

    /// Flight-recorder scrubbing, replay seeking, or time-travel error.
    #[error("time-travel error: {reason}")]
    TimeTravel {
        /// Human-readable explanation of the time-travel error.
        reason: String,
    },

    /// Interactive window creation, surface configuration, or event-loop error.
    #[error("window error: {reason}")]
    Window {
        /// Human-readable explanation of the windowing failure.
        reason: String,
    },

    /// Invalid player runtime configuration or startup option.
    #[error("player configuration error: {reason}")]
    Config {
        /// Human-readable explanation of the configuration error.
        reason: String,
    },

    /// Semantic 3-way merge conflict encountered while previewing or approving a ChangeSet.
    #[error(
        "merge conflict for changeset '{changeset_id}' ({} conflict(s))",
        conflicts.len()
    )]
    MergeConflict {
        /// Identifier of the conflicting ChangeSet.
        changeset_id: String,
        /// Deterministically sorted structured field or text merge conflicts.
        conflicts: Vec<tethys_scene::FieldConflict>,
    },

    /// Post-merge `critic.check` static/geometric validation failed prior to committing to disk.
    #[error(
        "critic.check failed for changeset '{changeset_id}' ({error_count} error(s)): {summary}"
    )]
    CriticCheckFailed {
        /// Identifier of the ChangeSet that failed post-merge validation.
        changeset_id: String,
        /// Count of blocking error-severity diagnostics reported by `critic.check`.
        error_count: usize,
        /// Concise summary of the blocking diagnostic(s).
        summary: String,
    },
}

impl PlayerError {
    /// Returns the stable `SCREAMING_SNAKE_CASE` machine-readable error code for this error.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Io(_) => "PLAYER_IO",
            Self::Scene(_) => "PLAYER_SCENE",
            Self::Argus(_) => "PLAYER_ARGUS",
            Self::Render(_) => "PLAYER_RENDER",
            Self::Audio(_) => "PLAYER_AUDIO",
            Self::Script(_) => "PLAYER_SCRIPT",
            Self::Sim(_) => "PLAYER_SIM",
            Self::Asset(_) => "PLAYER_ASSET",
            Self::InvalidChangeSet { .. } => "PLAYER_INVALID_CHANGESET",
            Self::PathEscape { .. } => "PLAYER_PATH_ESCAPE",
            Self::StaleRevision { .. } => "PLAYER_STALE_REVISION",
            Self::ChangeSetState { .. } => "PLAYER_CHANGESET_STATE",
            Self::RollbackFailed { .. } => "PLAYER_ROLLBACK_FAILED",
            Self::TimeTravel { .. } => "PLAYER_TIME_TRAVEL",
            Self::Window { .. } => "PLAYER_WINDOW",
            Self::Config { .. } => "PLAYER_CONFIG",
            Self::MergeConflict { .. } => "PLAYER_MERGE_CONFLICT",
            Self::CriticCheckFailed { .. } => "PLAYER_CRITIC_CHECK_FAILED",
        }
    }
}
