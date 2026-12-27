//! Presentation-plane interactive player foundation, feature-gated `egui 0.32` overlay wiring,
//! isolated monotonic wall-clock timing, and atomic ChangeSet review engine for Tethys.
//!
//! # Feature Split
//! - `default = ["player-overlay"]`: enables `egui`, `egui-wgpu`, and `egui-winit` for the
//!   interactive developer/review overlay.
//! - `--no-default-features`: strips all `egui*` crates completely for standalone exported game
//!   builds while retaining runtime playback and ChangeSet engine primitives.

#![deny(missing_docs)]
// `PlayerError` embeds `tethys_scene::SceneError` (128 bytes) and is returned only on cold
// lifecycle, review, and windowing paths, never inside per-tick loops.
#![allow(clippy::result_large_err)]

use glam as _;
#[cfg(feature = "player-overlay")]
use {egui as _, egui_wgpu as _, egui_winit as _};

pub mod app;
pub mod changeset;
pub mod clock;
pub mod error;
pub mod input;
#[cfg(feature = "player-overlay")]
pub mod overlay;
pub mod scene_bridge;
pub mod session;

#[cfg(test)]
pub(crate) static LAVAPIPE_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub use app::{
    BootMetrics, DEFAULT_PLAYER_HEIGHT, DEFAULT_PLAYER_TITLE, DEFAULT_PLAYER_WIDTH,
    HeadlessRunReport, PlayerLaunchConfig, run_headless, run_windowed,
};
pub use changeset::{
    ApproveReceipt, CHANGESET_SCHEMA_VERSION, ChangeSetComparisonReport, ChangeSetPreviewOutcome,
    ChangeSetQueue, ChangeSetReviewManager, ChangeSetStatus, CriticCheckSummary, CriticPlaySummary,
    DEFAULT_CHANGESETS_DIR, DEFAULT_QUEUE_REFRESH_INTERVAL_MS, DocumentDiffKind,
    DocumentDiffSummary, EntityDiffKind, EntitySemanticDiff, FieldChange, FieldConflict,
    MAX_KNOWN_BASES, MergeReport, PendingChangeSet, RevertReceipt, ScriptDiffKind,
    ScriptSemanticDiff, SemanticDiffReport, blake3_scripts_digest, blake3_shaders_digest,
    compute_semantic_diff, compute_semantic_diff_with_shaders, compute_workspace_and_scripts_rev,
    load_project_scripts, load_project_shaders, normalize_text_lf, validate_contained_replay_path,
    validate_contained_script_path, validate_contained_shader_path,
};
pub use clock::MonotonicTimer;
pub use error::{PlayerError, PlayerResult};
pub use input::{
    InputState, MAX_PENDING_INPUT_EVENTS, OverlayInputGate, map_winit_key, map_winit_mouse_button,
};
#[cfg(feature = "player-overlay")]
pub use overlay::{
    ChangeSetComparisonView, ChangeSetOverlayView, ChangeSetQueueItemView, OverlayAction,
    OverlayLayoutReport, OverlaySnapshot, OverlayUiState, apply_overlay_actions, draw_overlay,
    overlay_input_gate_for_window_event, overlay_input_gate_from_context,
};
pub use scene_bridge::{
    DebugToggles, MAX_CACHED_GPU_MESHES, MAX_CACHED_GPU_TEXTURES, MAX_CACHED_VRAM_BYTES,
    RenderSceneContext, ResolvedSpriteUv, SceneRenderBridge, build_render_camera,
    resolve_flipbook_uv_for_entity, resolve_flipbook_uv_for_entity_at_tick, select_flipbook_frame,
    validate_flipbook_clip_hashes,
};
pub use session::{
    DEFAULT_CHECKPOINT_RING_SLOTS, MIN_CHECKPOINT_RING_SLOTS, PlaybackMode, PlayerAudioBackend,
    PlayerMetrics, PlayerSession, PlayerSessionConfig,
};

/// Returns `true` when compiled with the `player-overlay` (`egui 0.32`) feature enabled.
#[must_use]
pub const fn overlay_enabled() -> bool {
    cfg!(feature = "player-overlay")
}

/// Returns `true` when compiled with the `standalone-runtime` feature enabled (strictly excluding
/// `egui*`, `tethys-render/slang-compiler`, and `libslang`).
#[must_use]
pub const fn standalone_runtime_enabled() -> bool {
    cfg!(feature = "standalone-runtime")
}

/// Builds deterministic [`egui::FontDefinitions`] populated with `tethys-render`'s bundled
/// [`tethys_render::DEFAULT_UI_FONT_BYTES`] (Noto Mono Regular) so the overlay renders crisp text
/// without pulling `epaint_default_fonts` (`Ubuntu-font-1.0`).
#[cfg(feature = "player-overlay")]
#[must_use]
pub fn default_overlay_font_definitions() -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::empty();
    let font_key = "tethys_default_ui".to_owned();
    fonts.font_data.insert(
        font_key.clone(),
        std::sync::Arc::new(egui::FontData::from_static(
            tethys_render::DEFAULT_UI_FONT_BYTES,
        )),
    );
    fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default()
        .push(font_key.clone());
    fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default()
        .push(font_key);
    fonts
}

#[cfg(test)]
mod runtime_feature_tests {
    use super::*;

    #[test]
    fn standalone_runtime_feature_excludes_slang_compiler_and_matches_render() {
        assert_eq!(
            standalone_runtime_enabled(),
            cfg!(feature = "standalone-runtime")
        );
        assert_eq!(
            standalone_runtime_enabled(),
            tethys_render::standalone_runtime_enabled()
        );
        // Workspace-wide `cargo test --workspace` unifies `tethys-render/slang-compiler`
        // from dev crates (`tethys-mcp`/`tethys-cli`), whereas standalone builds
        // (`-p tethys-player --no-default-features --features standalone-runtime`)
        // strictly exclude both `slang-compiler` and `player-overlay`.
        if standalone_runtime_enabled() {
            assert!(
                !tethys_render::slang_compiler_enabled(),
                "standalone-runtime builds must never enable tethys-render/slang-compiler"
            );
            assert!(
                !overlay_enabled(),
                "standalone-runtime builds must exclude player-overlay / egui*"
            );
        }
    }
}

#[cfg(all(test, feature = "player-overlay"))]
mod overlay_tests {
    use super::*;

    #[test]
    fn default_overlay_fonts_register_proportional_and_monospace() {
        assert!(overlay_enabled());
        let fonts = default_overlay_font_definitions();
        assert!(fonts.font_data.contains_key("tethys_default_ui"));
        assert!(!fonts.families[&egui::FontFamily::Proportional].is_empty());
        assert!(!fonts.families[&egui::FontFamily::Monospace].is_empty());
    }
}
