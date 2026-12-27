//! End-to-End Lavapipe Acceptance Suite for Issue #22 (`T-22`: `argus.lighting_audit`,
//! `DebugView::Overdraw`, & Deterministic Architectural GPU Budgets in `critic.play`).
//!
//! Proves all six acceptance criteria (AC-1..AC-6) end-to-end via MCP JSON-RPC under Lavapipe
//! (`TETHYS_REQUIRE_LAVAPIPE=1`):
//! - **AC-1**: Underexposed scene returns pure JSON with ZERO image attachments/fields,
//!   `crushed_pixels_pct > 80.0`, `diagnostics.underexposed == true`, 16-bin `log2_histogram`
//!   summing to `width * height`, and finite luminance percentiles in `[0.0, 1.0]`.
//! - **AC-2**: Overexposed scene returns pure JSON with `burned_pixels_pct > 50.0` and
//!   `diagnostics.overexposed == true`.
//! - **AC-3**: Low focus contrast trap (`contrast_ratio < 1.5`, `low_focus_contrast == true`) vs
//!   high focus contrast control (`contrast_ratio > 3.0`, `low_focus_contrast == false`), plus
//!   `upscaler: "mit_tsr"` at `render_scale: 0.5` proving aligned display-space vs internal-space
//!   remapping.
//! - **AC-4**: High overdraw trap (6+ overlapping layers) yields `overdraw_ratio > 4.0`,
//!   `max_overdraw >= 6`, `pixels_over_threshold > 0`, `excessive_overdraw == true`, matching
//!   `frame_counters.overdraw_ratio`, plus non-blank colored PNG from `argus.screenshot` with
//!   `debug_view: "overdraw"`.
//! - **AC-5**: `critic.play` architectural GPU budgets: zero GPU wake when no GPU budgets are set,
//!   `max_sim_tick_us: 1` never fails, generous budgets pass, exact counter isolation
//!   (`draw_calls`/`triangles` identical with vs without `max_overdraw_ratio`), and individual
//!   deterministic failures for each of `max_draw_calls`, `max_triangles`, `max_overdraw_ratio`,
//!   and `max_vram_estimate_mb`.
//! - **AC-6**: Byte-for-byte identical JSON output across repeated `argus.lighting_audit` calls
//!   under Lavapipe.

#![deny(missing_docs)]

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use serde_json::{Value, json};
use tethys_mcp::{
    DispatchOutcome, SessionPool, SharedProjectBase, call_tool_with_attachments,
    dispatch_json_rpc_value,
};
use tethys_render::{AdapterPreference, RenderDevice, RenderDeviceConfig};

/// Process-local lock serializing Lavapipe GPU tests so Mesa/Lavapipe driver teardown never races
/// across parallel `cargo test` threads.
static LAVAPIPE_TEST_MUTEX: Mutex<()> = Mutex::new(());
static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_lighting_audit_acceptance_{prefix}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        std::fs::create_dir_all(&dir).expect("create temp acceptance dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn lock_lavapipe() -> std::sync::MutexGuard<'static, ()> {
    LAVAPIPE_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn require_lavapipe_enabled() -> bool {
    std::env::var("TETHYS_REQUIRE_LAVAPIPE")
        .ok()
        .is_some_and(|v| v == "1")
}

fn probe_lavapipe_or_skip() -> bool {
    match RenderDevice::new_offscreen(
        RenderDeviceConfig::default().with_preference(AdapterPreference::SoftwareFallback),
    ) {
        Ok(_dev) => true,
        Err(err) if require_lavapipe_enabled() => {
            panic!("TETHYS_REQUIRE_LAVAPIPE=1 but RenderDevice::new_offscreen failed: {err}")
        }
        Err(_) => false,
    }
}

fn write_file(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent dirs");
    }
    std::fs::write(path, contents.as_bytes()).expect("write temp project file");
}

fn write_scene_project(root: &Path, environment: Value, camera: Value, entities: Value) {
    let project_toml = r#"schema_version = 1
name = "lighting-audit-acceptance"
profile = "Full3D"
physics_plane = "XZ"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/stage/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
    write_file(&root.join("project.toml"), project_toml);
    write_file(
        &root.join("scenes/stage/scene.json"),
        &serde_json::to_string_pretty(&json!({
            "schema_version": 1,
            "id": "stage",
            "layers": ["main"],
            "camera": camera,
            "environment": environment,
        }))
        .expect("serialize scene.json"),
    );
    write_file(
        &root.join("scenes/stage/layers/main.layer.json"),
        &serde_json::to_string_pretty(&json!({
            "schema_version": 1,
            "name": "main",
            "entities": entities,
        }))
        .expect("serialize main.layer.json"),
    );
}

fn default_front_camera() -> Value {
    json!({
        "projection": "perspective",
        "pos": [0.0, 0.0, 6.0],
        "target": [0.0, 0.0, 0.0],
        "up": [0.0, 1.0, 0.0],
        "fov_deg": 50.0,
        "near": 0.1,
        "far": 100.0
    })
}

fn rpc_call_raw(pool: &Arc<SessionPool>, id: u64, tool: &str, args: Value) -> Value {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": tool,
            "arguments": args
        }
    });
    match dispatch_json_rpc_value(pool, None, req) {
        DispatchOutcome::Response(resp) => resp,
        other => panic!("expected JSON-RPC response for tool '{tool}', got {other:?}"),
    }
}

fn rpc_call_ok(pool: &Arc<SessionPool>, id: u64, tool: &str, args: Value) -> (Value, Vec<Value>) {
    let resp = rpc_call_raw(pool, id, tool, args);
    assert!(
        resp.get("error").is_none(),
        "unexpected JSON-RPC error for tool '{tool}': {resp}"
    );
    let result = resp
        .get("result")
        .unwrap_or_else(|| panic!("missing result for tool '{tool}': {resp}"));
    assert_ne!(
        result.get("isError").and_then(Value::as_bool),
        Some(true),
        "tool '{tool}' returned isError=true: {resp}"
    );
    let structured = result
        .get("structuredContent")
        .cloned()
        .unwrap_or_else(|| panic!("missing structuredContent for tool '{tool}': {resp}"));
    let content = result
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    (structured, content)
}

fn assert_no_image_fields_or_attachments(value: &Value, path: &str) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let forbidden = matches!(
                    k.as_str(),
                    "image" | "data" | "base64_data" | "image_blake3" | "mime_type" | "mimeType"
                );
                assert!(
                    !forbidden,
                    "forbidden image/base64 field '{k}' found at {path}.{k} in pure-JSON response"
                );
                let child_path = format!("{path}.{k}");
                assert_no_image_fields_or_attachments(v, &child_path);
            }
        }
        Value::Array(arr) => {
            for (idx, item) in arr.iter().enumerate() {
                let child_path = format!("{path}[{idx}]");
                assert_no_image_fields_or_attachments(item, &child_path);
            }
        }
        Value::String(s) => {
            assert!(
                !s.starts_with("iVBORw0KGgo") && !s.contains("data:image/"),
                "unexpected base64 PNG/data-URI payload at {path}"
            );
        }
        _ => {}
    }
}

fn decode_png_rgba8(png_bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let decoder = png::Decoder::new(Cursor::new(png_bytes));
    let mut reader = decoder.read_info().expect("decode PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    buf.truncate(info.buffer_size());
    assert_eq!(
        info.color_type,
        png::ColorType::Rgba,
        "expected RGBA PNG output"
    );
    (info.width, info.height, buf)
}

fn extract_screenshot_rgba8(content: &[Value]) -> (u32, u32, Vec<u8>) {
    let img_item = content
        .iter()
        .find(|item| item.get("type").and_then(Value::as_str) == Some("image"))
        .expect("expected MCP image content block in argus.screenshot response");
    let b64 = img_item
        .get("data")
        .and_then(Value::as_str)
        .expect("expected base64 'data' field on MCP image content block");
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("decode base64 PNG");
    decode_png_rgba8(&png_bytes)
}

fn fork_and_play(pool: &Arc<SessionPool>, req_id: &mut u64, max_ticks: u64) -> (String, String) {
    let id1 = *req_id;
    *req_id += 1;
    let (fork_out, _) = rpc_call_ok(pool, id1, "session.fork", json!({}));
    let sid = fork_out["session_id"].as_str().unwrap().to_owned();

    let id2 = *req_id;
    *req_id += 1;
    let (play_out, _) = rpc_call_ok(
        pool,
        id2,
        "critic.play",
        json!({
            "session_id": sid,
            "max_ticks": max_ticks,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] }
        }),
    );
    assert_eq!(play_out["passed"], true);
    let run_id = play_out["run_id"].as_str().unwrap().to_owned();
    (sid, run_id)
}

// =============================================================================
// AC-1: Underexposed Trap Scene -> Pure JSON, ZERO Image Tokens
// =============================================================================

#[test]
fn ac1_underexposed_scene_pure_json_zero_images() {
    let _gpu_guard = lock_lavapipe();
    if !probe_lavapipe_or_skip() {
        return;
    }

    let tmp = TempDirGuard::new("ac1_underexposed");
    write_scene_project(
        tmp.path(),
        json!({
            "ambient_color": [0.0, 0.0, 0.0],
            "ambient_intensity": 0.0,
            "clear_color": [0.0, 0.0, 0.0, 1.0]
        }),
        json!({
            "projection": "perspective",
            "pos": [0.0, 0.0, 12.0],
            "target": [0.0, 0.0, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fov_deg": 50.0,
            "near": 0.1,
            "far": 100.0
        }),
        json!([
            {
                "id": "hero",
                "components": {
                    "Transform3D": { "pos": [0.0, 0.0, 0.0] },
                    "Collider": { "shape_kind": 0, "half_extents": [0.25, 0.25, 0.25], "flags": 1 }
                }
            }
        ]),
    );

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load AC-1 project");
    let pool = SessionPool::new(base);
    let mut req_id = 1u64;
    let (sid, run_id) = fork_and_play(&pool, &mut req_id, 2);

    let width = 96u64;
    let height = 64u64;
    let audit_args = json!({
        "session_id": sid,
        "run_id": run_id,
        "tick": 0,
        "resolution": [width, height]
    });

    // Verify via direct tool API that zero image attachments are produced.
    let direct_out =
        call_tool_with_attachments(&pool, None, "argus.lighting_audit", audit_args.clone())
            .expect("call_tool_with_attachments argus.lighting_audit");
    assert!(
        direct_out.image.is_none(),
        "AC-1: argus.lighting_audit must attach ZERO images"
    );

    // Verify via full JSON-RPC dispatch that no image content blocks or base64 fields exist.
    let (structured, content) = rpc_call_ok(&pool, req_id, "argus.lighting_audit", audit_args);
    assert!(
        !content
            .iter()
            .any(|item| item.get("type").and_then(Value::as_str) == Some("image")),
        "AC-1: JSON-RPC content must contain ZERO image blocks: {content:?}"
    );
    assert_no_image_fields_or_attachments(&structured, "structuredContent");
    for (idx, item) in content.iter().enumerate() {
        assert_no_image_fields_or_attachments(item, &format!("content[{idx}]"));
    }

    let lum = &structured["luminance"];
    let crushed_pct = lum["crushed_pixels_pct"].as_f64().unwrap();
    assert!(
        crushed_pct > 80.0,
        "AC-1: expected crushed_pixels_pct > 80.0 on dark scene, got {crushed_pct}"
    );
    assert_eq!(
        structured["diagnostics"]["underexposed"], true,
        "AC-1: expected diagnostics.underexposed == true"
    );

    let hist = lum["log2_histogram"]
        .as_array()
        .expect("log2_histogram array");
    assert_eq!(hist.len(), 16, "AC-1: log2_histogram must have 16 bins");
    let hist_sum: u64 = hist.iter().map(|v| v.as_u64().unwrap()).sum();
    assert_eq!(
        hist_sum,
        width * height,
        "AC-1: log2_histogram sum ({hist_sum}) must equal width*height ({})",
        width * height
    );

    for key in ["mean", "median", "p95"] {
        let v = lum[key].as_f64().unwrap();
        assert!(
            v.is_finite() && (0.0..=1.0).contains(&v),
            "AC-1: luminance.{key} must be finite in [0.0, 1.0], got {v}"
        );
    }
}

// =============================================================================
// AC-2: Overexposed Trap Scene -> Burned Highlights
// =============================================================================

#[test]
fn ac2_overexposed_scene_burned_highlights() {
    let _gpu_guard = lock_lavapipe();
    if !probe_lavapipe_or_skip() {
        return;
    }

    let tmp = TempDirGuard::new("ac2_overexposed");
    write_scene_project(
        tmp.path(),
        json!({
            "ambient_color": [1.0, 1.0, 1.0],
            "ambient_intensity": 80.0,
            "clear_color": [1.0, 1.0, 1.0, 1.0]
        }),
        default_front_camera(),
        json!([
            {
                "id": "bright_wall",
                "components": {
                    "Transform3D": { "pos": [0.0, 0.0, 0.0] },
                    "Collider": { "shape_kind": 0, "half_extents": [10.0, 10.0, 0.25], "flags": 1 }
                }
            }
        ]),
    );

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load AC-2 project");
    let pool = SessionPool::new(base);
    let mut req_id = 1u64;
    let (sid, run_id) = fork_and_play(&pool, &mut req_id, 2);

    let audit_args = json!({
        "session_id": sid,
        "run_id": run_id,
        "tick": 0,
        "resolution": [96, 64]
    });
    let direct_out =
        call_tool_with_attachments(&pool, None, "argus.lighting_audit", audit_args.clone())
            .expect("argus.lighting_audit");
    assert!(
        direct_out.image.is_none(),
        "AC-2: argus.lighting_audit must attach ZERO images"
    );

    let (structured, _) = rpc_call_ok(&pool, req_id, "argus.lighting_audit", audit_args);
    let burned_pct = structured["luminance"]["burned_pixels_pct"]
        .as_f64()
        .unwrap();
    assert!(
        burned_pct > 50.0,
        "AC-2: expected burned_pixels_pct > 50.0 on overexposed scene, got {burned_pct}"
    );
    assert_eq!(
        structured["diagnostics"]["overexposed"], true,
        "AC-2: expected diagnostics.overexposed == true"
    );
}

// =============================================================================
// AC-3: Low Focus Contrast Trap vs High Contrast Control & `render_scale = 0.5`
// =============================================================================

#[test]
fn ac3_low_focus_contrast_and_upscaled_render_scale_alignment() {
    let _gpu_guard = lock_lavapipe();
    if !probe_lavapipe_or_skip() {
        return;
    }

    // Part A: Low contrast trap — `hero` and `backdrop_wall` share identical static proxy material
    // (`flags: 1`) under high ambient so hero silhouette and background halo luminance nearly match.
    {
        let tmp_low = TempDirGuard::new("ac3_low_contrast");
        write_scene_project(
            tmp_low.path(),
            json!({
                "ambient_color": [1.0, 1.0, 1.0],
                "ambient_intensity": 1.6,
                "clear_color": [0.35, 0.40, 0.37, 1.0]
            }),
            default_front_camera(),
            json!([
                {
                    "id": "backdrop_wall",
                    "components": {
                        "Transform3D": { "pos": [0.0, 0.0, -3.5] },
                        "Collider": { "shape_kind": 0, "half_extents": [10.0, 10.0, 0.25], "flags": 1 }
                    }
                },
                {
                    "id": "hero",
                    "components": {
                        "Transform3D": { "pos": [0.0, 0.0, 0.0] },
                        "Collider": { "shape_kind": 0, "half_extents": [0.8, 0.8, 0.2], "flags": 1 }
                    }
                }
            ]),
        );

        let base = SharedProjectBase::load_from_dir(tmp_low.path()).expect("load low-contrast");
        let pool = SessionPool::new(base);
        let mut req_id = 1u64;
        let (sid, run_id) = fork_and_play(&pool, &mut req_id, 2);

        let (low_audit, _) = rpc_call_ok(
            &pool,
            req_id,
            "argus.lighting_audit",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 0,
                "resolution": [128, 128],
                "focus_entity": "hero"
            }),
        );
        let fc = &low_audit["focus_contrast"];
        assert_eq!(fc["entity_name"], "hero");
        assert!(
            fc["silhouette_pixels"].as_u64().unwrap() > 0,
            "AC-3A: expected hero silhouette_pixels > 0: {fc}"
        );
        assert!(
            fc["background_pixels"].as_u64().unwrap() > 0,
            "AC-3A: expected hero background_pixels > 0: {fc}"
        );
        assert_eq!(
            fc["occluded_or_absent"], false,
            "AC-3A: hero must be visible (occluded_or_absent == false)"
        );
        let ratio = fc["contrast_ratio"].as_f64().unwrap();
        assert!(
            ratio < 1.5,
            "AC-3A: expected low contrast_ratio < 1.5, got {ratio} ({fc})"
        );
        assert_eq!(
            low_audit["diagnostics"]["low_focus_contrast"], true,
            "AC-3A: expected diagnostics.low_focus_contrast == true"
        );
    }

    // Part B (High contrast control) & Part C (`mit_tsr` at `render_scale = 0.5` alignment):
    // Bright lit `hero` against a near-black backdrop gives strong contrast (> 3.0).
    {
        let tmp_high = TempDirGuard::new("ac3_high_contrast");
        write_scene_project(
            tmp_high.path(),
            json!({
                "ambient_color": [1.0, 1.0, 1.0],
                "ambient_intensity": 2.2,
                "clear_color": [0.01, 0.01, 0.01, 1.0]
            }),
            default_front_camera(),
            json!([
                {
                    "id": "hero",
                    "components": {
                        "Transform3D": { "pos": [0.0, 0.0, 0.0] },
                        "Collider": { "shape_kind": 0, "half_extents": [0.8, 0.8, 0.25], "flags": 0 }
                    }
                }
            ]),
        );

        let base = SharedProjectBase::load_from_dir(tmp_high.path()).expect("load high-contrast");
        let pool = SessionPool::new(base);
        let mut req_id = 1u64;
        let (sid, run_id) = fork_and_play(&pool, &mut req_id, 4);

        let (native_audit, _) = rpc_call_ok(
            &pool,
            req_id,
            "argus.lighting_audit",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 2,
                "resolution": [128, 128],
                "focus_entity": "hero",
                "upscaler": "passthrough"
            }),
        );
        req_id += 1;

        let native_fc = &native_audit["focus_contrast"];
        let native_ratio = native_fc["contrast_ratio"].as_f64().unwrap();
        assert!(
            native_ratio > 3.0,
            "AC-3B: expected high contrast_ratio > 3.0, got {native_ratio} ({native_fc})"
        );
        assert_eq!(
            native_audit["diagnostics"]["low_focus_contrast"], false,
            "AC-3B: expected diagnostics.low_focus_contrast == false"
        );

        let (tsr_audit, _) = rpc_call_ok(
            &pool,
            req_id,
            "argus.lighting_audit",
            json!({
                "session_id": sid,
                "run_id": run_id,
                "tick": 2,
                "resolution": [128, 128],
                "focus_entity": "hero",
                "upscaler": "mit_tsr",
                "render_scale": 0.5
            }),
        );

        let out_res = tsr_audit["resolution"].as_array().unwrap();
        let int_res = tsr_audit["internal_resolution"].as_array().unwrap();
        let out_w = out_res[0].as_u64().unwrap();
        let int_w = int_res[0].as_u64().unwrap();
        let int_h = int_res[1].as_u64().unwrap();
        assert!(
            int_w < out_w,
            "AC-3C: expected internal_resolution[0] ({int_w}) < resolution[0] ({out_w})"
        );
        assert_eq!(
            tsr_audit["overdraw"]["total_internal_pixels"]
                .as_u64()
                .unwrap(),
            int_w * int_h,
            "AC-3C: overdraw.total_internal_pixels must equal internal_w * internal_h"
        );

        let tsr_fc = &tsr_audit["focus_contrast"];
        let tsr_ratio = tsr_fc["contrast_ratio"].as_f64().unwrap();
        assert!(
            tsr_ratio > 3.0,
            "AC-3C: upscaled mit_tsr contrast_ratio must stay > 3.0 (got {tsr_ratio})"
        );
        assert_eq!(
            tsr_audit["diagnostics"]["low_focus_contrast"], false,
            "AC-3C: upscaled mit_tsr must preserve low_focus_contrast == false"
        );
        let native_focus_lum = native_fc["focus_mean_luminance"].as_f64().unwrap();
        let tsr_focus_lum = tsr_fc["focus_mean_luminance"].as_f64().unwrap();
        assert!(
            (tsr_focus_lum - native_focus_lum).abs() < 0.12,
            "AC-3C: mit_tsr 0.5x focus_mean_luminance ({tsr_focus_lum}) diverged from native ({native_focus_lum}) — check display/internal mask alignment"
        );
        let native_sil = native_fc["silhouette_pixels"].as_u64().unwrap() as f64;
        let tsr_sil = tsr_fc["silhouette_pixels"].as_u64().unwrap() as f64;
        let sil_rel_diff = (tsr_sil - native_sil).abs() / native_sil.max(1.0);
        assert!(
            sil_rel_diff < 0.15,
            "AC-3C: mit_tsr 0.5x silhouette_pixels ({tsr_sil}) diverged from native ({native_sil})"
        );

        let native_ov = native_audit["overdraw"]["overdraw_ratio"].as_f64().unwrap();
        let tsr_ov = tsr_audit["overdraw"]["overdraw_ratio"].as_f64().unwrap();
        assert!(
            (tsr_ov - native_ov).abs() < 0.25,
            "AC-3C: mit_tsr 0.5x overdraw_ratio ({tsr_ov}) diverged too far from native ({native_ov})"
        );
    }
}

// =============================================================================
// AC-4: High Overdraw Trap & `debug_view: "overdraw"` Heatmap PNG
// =============================================================================

#[test]
fn ac4_high_overdraw_trap_and_overdraw_debug_view_heatmap() {
    let _gpu_guard = lock_lavapipe();
    if !probe_lavapipe_or_skip() {
        return;
    }

    let tmp = TempDirGuard::new("ac4_overdraw");
    // 7 stacked transparent (`flags: 2`, AlphaMode::Blend) layers spanning the full viewport.
    let mut entities = Vec::new();
    for i in 0..7 {
        let z = -0.3 * (i as f64);
        entities.push(json!({
            "id": format!("layer_{i}"),
            "components": {
                "Transform3D": { "pos": [0.0, 0.0, z] },
                "Collider": { "shape_kind": 0, "half_extents": [6.0, 6.0, 0.04], "flags": 2 }
            }
        }));
    }

    write_scene_project(
        tmp.path(),
        json!({
            "ambient_color": [0.8, 0.8, 0.8],
            "ambient_intensity": 0.5,
            "clear_color": [0.05, 0.06, 0.08, 1.0]
        }),
        default_front_camera(),
        Value::Array(entities),
    );

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load AC-4 project");
    let pool = SessionPool::new(base);
    let mut req_id = 1u64;
    let (sid, run_id) = fork_and_play(&pool, &mut req_id, 2);

    let (audit, _) = rpc_call_ok(
        &pool,
        req_id,
        "argus.lighting_audit",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 0,
            "resolution": [96, 64]
        }),
    );
    req_id += 1;

    let ov = &audit["overdraw"];
    let ov_ratio = ov["overdraw_ratio"].as_f64().unwrap();
    let max_ov = ov["max_overdraw"].as_u64().unwrap();
    let pixels_over = ov["pixels_over_threshold"].as_u64().unwrap();
    assert!(
        ov_ratio > 4.0,
        "AC-4: expected overdraw_ratio > 4.0 for 7 stacked layers, got {ov_ratio}"
    );
    assert!(
        max_ov >= 6,
        "AC-4: expected max_overdraw >= 6, got {max_ov}"
    );
    assert!(
        pixels_over > 0,
        "AC-4: expected pixels_over_threshold > 0, got {pixels_over}"
    );
    assert_eq!(
        audit["diagnostics"]["excessive_overdraw"], true,
        "AC-4: expected diagnostics.excessive_overdraw == true"
    );
    let fc_ov_ratio = audit["frame_counters"]["overdraw_ratio"].as_f64().unwrap();
    assert!(
        (fc_ov_ratio - ov_ratio).abs() < 1e-5,
        "AC-4: frame_counters.overdraw_ratio ({fc_ov_ratio}) must match overdraw.overdraw_ratio ({ov_ratio})"
    );

    // Call `argus.screenshot` with `debug_view: "overdraw"` and verify colored heatmap PNG.
    let (shot_struct, shot_content) = rpc_call_ok(
        &pool,
        req_id,
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_id,
            "tick": 0,
            "resolution": [96, 64],
            "debug_view": "overdraw"
        }),
    );
    assert_eq!(shot_struct["debug_view"], "overdraw");
    let (w, h, rgba) = extract_screenshot_rgba8(&shot_content);
    assert_eq!((w, h), (96, 64));
    let colored_px = rgba
        .chunks_exact(4)
        .filter(|px| px[0] > 20 || px[1] > 20 || px[2] > 20)
        .count();
    assert!(
        colored_px > ((w * h) as usize / 2),
        "AC-4: overdraw heatmap PNG must contain non-blank colored pixels (got {colored_px}/{})",
        w * h
    );
}

// =============================================================================
// AC-5: `critic.play` Architectural GPU Budgets, Counter Isolation & Timing
// =============================================================================

#[test]
fn ac5_critic_play_architectural_gpu_budgets_counter_isolation_and_lavapipe_timing() {
    let _gpu_guard = lock_lavapipe();
    if !probe_lavapipe_or_skip() {
        return;
    }

    let tmp = TempDirGuard::new("ac5_gpu_budgets");
    write_scene_project(
        tmp.path(),
        json!({
            "ambient_color": [0.6, 0.6, 0.65],
            "ambient_intensity": 0.4,
            "clear_color": [0.06, 0.08, 0.12, 1.0]
        }),
        default_front_camera(),
        json!([
            {
                "id": "floor",
                "components": {
                    "Transform3D": { "pos": [0.0, -1.0, 0.0] },
                    "Collider": { "shape_kind": 0, "half_extents": [4.0, 0.25, 4.0], "flags": 1 }
                }
            },
            {
                "id": "hero",
                "components": {
                    "Transform3D": { "pos": [0.0, 0.0, 0.0] },
                    "Collider": { "shape_kind": 0, "half_extents": [0.7, 0.7, 0.7], "flags": 0 }
                }
            }
        ]),
    );

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load AC-5 project");
    let pool = SessionPool::new(base);
    let mut req_id = 1u64;
    let next_id = |id: &mut u64| {
        let cur = *id;
        *id += 1;
        cur
    };

    let (fork_out, _) = rpc_call_ok(&pool, next_id(&mut req_id), "session.fork", json!({}));
    let sid = fork_out["session_id"].as_str().unwrap().to_owned();

    // 1. Plain `critic.play` WITHOUT GPU budgets -> passed == true & zero GPU wake!
    let (plain_play, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.play",
        json!({
            "session_id": sid,
            "max_ticks": 4,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] }
        }),
    );
    assert_eq!(plain_play["passed"], true);
    assert!(plain_play.get("gpu_budget_evaluation").is_none());
    assert!(
        !pool.has_initialized_renderer(),
        "AC-5: critic.play without GPU budgets must NOT wake the offscreen GPU renderer"
    );

    // 2. Impossible wall-clock `max_sim_tick_us: 1` -> NEVER blocks or wakes GPU!
    let (timing_play, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.play",
        json!({
            "session_id": sid,
            "max_ticks": 4,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] },
            "budgets": { "max_sim_tick_us": 1 }
        }),
    );
    assert_eq!(
        timing_play["passed"], true,
        "AC-5: max_sim_tick_us wall-clock timing must NEVER fail critic.play"
    );
    let timing_violations = timing_play["seed_results"][0]["budget_violations"]
        .as_array()
        .unwrap();
    assert!(
        timing_violations.is_empty(),
        "AC-5: max_sim_tick_us must not emit budget_violations: {timing_violations:?}"
    );
    assert!(
        !pool.has_initialized_renderer(),
        "AC-5: max_sim_tick_us alone must NOT wake the offscreen GPU renderer"
    );

    // 3. Counter isolation check: run with `max_draw_calls` + `max_triangles` ONLY, then WITH
    //    `max_overdraw_ratio` added, and assert observed `draw_calls` and `triangles` are IDENTICAL.
    let (no_ov_play, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.play",
        json!({
            "session_id": sid,
            "max_ticks": 4,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] },
            "budgets": {
                "max_draw_calls": 10000,
                "max_triangles": 1000000,
                "gpu_budget_ticks": [0]
            }
        }),
    );
    assert_eq!(no_ov_play["passed"], true);
    let obs_no_ov = &no_ov_play["gpu_budget_evaluation"]["samples"][0]["observation"];

    let (with_ov_play, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.play",
        json!({
            "session_id": sid,
            "max_ticks": 4,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] },
            "budgets": {
                "max_draw_calls": 10000,
                "max_triangles": 1000000,
                "max_overdraw_ratio": 100.0,
                "max_vram_estimate_mb": 4096.0,
                "gpu_budget_ticks": [0]
            }
        }),
    );
    assert_eq!(
        with_ov_play["passed"], true,
        "AC-5: generous GPU budgets must pass: {with_ov_play}"
    );
    let obs_with_ov = &with_ov_play["gpu_budget_evaluation"]["samples"][0]["observation"];

    assert_eq!(
        obs_no_ov["draw_calls"], obs_with_ov["draw_calls"],
        "AC-5 counter isolation: draw_calls must be identical with vs without max_overdraw_ratio"
    );
    assert_eq!(
        obs_no_ov["triangles"], obs_with_ov["triangles"],
        "AC-5 counter isolation: triangles must be identical with vs without max_overdraw_ratio"
    );
    assert!(
        obs_with_ov["draw_calls"].as_u64().unwrap() > 0
            && obs_with_ov["triangles"].as_u64().unwrap() > 0,
        "AC-5: expected positive observed draw_calls and triangles: {obs_with_ov}"
    );

    // 4. Tight budget failure checks: exceeding each architectural GPU budget individually flips
    //    `passed == false` with a deterministic non-empty `budget_violations` message.
    for (label, tight_budget) in [
        (
            "max_draw_calls",
            json!({ "max_draw_calls": 0, "gpu_budget_ticks": [0] }),
        ),
        (
            "max_triangles",
            json!({ "max_triangles": 0, "gpu_budget_ticks": [0] }),
        ),
        (
            "max_overdraw_ratio",
            json!({ "max_overdraw_ratio": 0.0, "gpu_budget_ticks": [0] }),
        ),
        (
            "max_vram_estimate_mb",
            json!({ "max_vram_estimate_mb": 0.0, "gpu_budget_ticks": [0] }),
        ),
    ] {
        let (fail_play, _) = rpc_call_ok(
            &pool,
            next_id(&mut req_id),
            "critic.play",
            json!({
                "session_id": sid,
                "max_ticks": 4,
                "seeds": [1],
                "scenario": { "kind": "timeline", "entries": [] },
                "budgets": tight_budget
            }),
        );
        assert_eq!(
            fail_play["passed"], false,
            "AC-5: tight '{label}' budget must fail critic.play"
        );
        let violations = fail_play["seed_results"][0]["budget_violations"]
            .as_array()
            .expect("budget_violations array");
        assert!(
            !violations.is_empty(),
            "AC-5: tight '{label}' budget must emit non-empty budget_violations"
        );
    }
}

// =============================================================================
// AC-6: Lavapipe Byte-for-Byte JSON Determinism
// =============================================================================

#[test]
fn ac6_lavapipe_byte_determinism() {
    let _gpu_guard = lock_lavapipe();
    if !probe_lavapipe_or_skip() {
        return;
    }

    let tmp = TempDirGuard::new("ac6_determinism");
    write_scene_project(
        tmp.path(),
        json!({
            "ambient_color": [0.45, 0.50, 0.55],
            "ambient_intensity": 0.5,
            "clear_color": [0.07, 0.09, 0.13, 1.0]
        }),
        default_front_camera(),
        json!([
            {
                "id": "floor",
                "components": {
                    "Transform3D": { "pos": [0.0, -1.2, 0.0] },
                    "Collider": { "shape_kind": 0, "half_extents": [4.0, 0.25, 4.0], "flags": 1 }
                }
            },
            {
                "id": "hero",
                "components": {
                    "Transform3D": { "pos": [0.0, 0.0, 0.0] },
                    "Collider": { "shape_kind": 0, "half_extents": [0.6, 0.8, 0.6], "flags": 0 }
                }
            }
        ]),
    );

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load AC-6 project");
    let pool = SessionPool::new(base);
    let mut req_id = 1u64;
    let (sid, run_id) = fork_and_play(&pool, &mut req_id, 4);

    let args = json!({
        "session_id": sid,
        "run_id": run_id,
        "tick": 2,
        "resolution": [96, 64],
        "focus_entity": "hero",
        "overdraw_threshold": 4
    });

    let (audit_a, _) = rpc_call_ok(&pool, req_id, "argus.lighting_audit", args.clone());
    req_id += 1;
    let (audit_b, _) = rpc_call_ok(&pool, req_id, "argus.lighting_audit", args);

    let bytes_a = serde_json::to_vec(&audit_a).expect("serialize audit A");
    let bytes_b = serde_json::to_vec(&audit_b).expect("serialize audit B");
    assert_eq!(
        bytes_a, bytes_b,
        "AC-6: repeated argus.lighting_audit calls on the same tick must be byte-for-byte identical"
    );
}
