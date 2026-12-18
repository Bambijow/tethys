//! Lavapipe CI end-to-end acceptance suite for MCP tool #16 (`argus.screenshot`), lazy offscreen
//! `wgpu` initialization, multimodal MCP `image` content blocks, dynamic odd-width resolution
//! resizing, `DebugView` modes, lossless WebP encoding, post-play `scene.patch` immunity, and
//! zero-disk-write guarantees.
//!
//! Set `TETHYS_REQUIRE_LAVAPIPE=1` to fail hard whenever no compatible GPU / Lavapipe adapter is
//! available.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use base64::Engine as _;
use serde_json::{Value, json};
use tethys_mcp::{DispatchOutcome, SessionPool, SharedProjectBase, dispatch_json_rpc_value};
use tethys_scene::ProjectWorkspace;
use tethys_sim::ColliderFlags;

static LAVAPIPE_MUTEX: Mutex<()> = Mutex::new(());
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn lock_gpu() -> MutexGuard<'static, ()> {
    match LAVAPIPE_MUTEX.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn require_lavapipe() -> bool {
    std::env::var("TETHYS_REQUIRE_LAVAPIPE")
        .ok()
        .is_some_and(|v| v == "1")
}

fn call_rpc_tool_raw(pool: &Arc<SessionPool>, id: i64, name: &str, args: Value) -> Value {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": args
        }
    });
    let DispatchOutcome::Response(resp) = dispatch_json_rpc_value(pool, None, req) else {
        panic!("expected JSON-RPC response for tool '{name}'");
    };
    assert_eq!(resp["jsonrpc"], "2.0");
    assert_eq!(resp["id"], json!(id));
    assert!(
        resp.get("error").is_none(),
        "unexpected JSON-RPC protocol error for '{name}': {resp}"
    );
    resp["result"].clone()
}

/// Calls `argus.screenshot` via MCP JSON-RPC. If no GPU/Lavapipe adapter is available and
/// `TETHYS_REQUIRE_LAVAPIPE != "1"`, returns `None` so local machines without Vulkan can skip;
/// when `TETHYS_REQUIRE_LAVAPIPE=1`, panics loudly on any failure.
fn call_screenshot_or_skip(pool: &Arc<SessionPool>, id: i64, args: Value) -> Option<Value> {
    let result = call_rpc_tool_raw(pool, id, "argus.screenshot", args);
    if result["isError"].as_bool() == Some(true) {
        let upstream = result["structuredContent"]["upstream_code"]
            .as_str()
            .unwrap_or("");
        if upstream == "ERR_RENDER_NO_ADAPTER" && !require_lavapipe() {
            eprintln!(
                "skipping argus.screenshot Lavapipe E2E test (set TETHYS_REQUIRE_LAVAPIPE=1 to fail hard): {}",
                result["structuredContent"]
            );
            return None;
        }
        panic!(
            "argus.screenshot unexpectedly failed: {}",
            result["structuredContent"]
        );
    }
    Some(result)
}

fn decode_png_rgba(png_bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut decoder = png::Decoder::new(Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = decoder.read_info().expect("decode PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    assert_eq!(
        info.color_type,
        png::ColorType::Rgba,
        "expected RGBA PNG output"
    );
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    buf.truncate(info.buffer_size());
    assert_eq!(
        buf.len(),
        (info.width as usize) * (info.height as usize) * 4,
        "decoded RGBA buffer length mismatch"
    );
    (info.width, info.height, buf)
}

fn count_distinct_rgba_colors(rgba: &[u8]) -> usize {
    let mut colors = BTreeSet::new();
    for px in rgba.chunks_exact(4) {
        colors.insert([px[0], px[1], px[2], px[3]]);
        if colors.len() >= 64 {
            break;
        }
    }
    colors.len()
}

fn build_screenshot_fixture() -> (BTreeMap<String, String>, BTreeMap<String, String>) {
    let project_toml = r#"
schema_version = 1
name = "mcp_screenshot_e2e"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
pre_physics = ["scripts/mover.luau"]
"#;

    let hud_ui = r#"{
        "schema_version": 1,
        "root": {
            "id": "HudRoot",
            "style": {
                "width": { "percent": 100.0 },
                "height": { "percent": 100.0 }
            },
            "children": [
                {
                    "id": "StatusLabel",
                    "z_index": 10,
                    "visible": true,
                    "style": {
                        "position": "absolute",
                        "inset": {
                            "left": { "px": 12.0 },
                            "top": { "px": 10.0 },
                            "right": "auto",
                            "bottom": "auto"
                        },
                        "width": { "px": 160.0 },
                        "height": { "px": 24.0 }
                    },
                    "text": {
                        "content": "ARGUS HUD OK",
                        "font_size": 14.0
                    }
                }
            ]
        }
    }"#;

    let scene_json = r#"{
        "schema_version": 1,
        "id": "arena",
        "camera": {
            "projection": "perspective",
            "pos": [0.0, 3.2, 9.5],
            "target": [0.0, 1.0, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fov_deg": 60.0,
            "near": 0.1,
            "far": 100.0
        },
        "environment": {
            "ambient_color": [0.9, 0.92, 1.0],
            "ambient_intensity": 0.25,
            "clear_color": [0.06, 0.08, 0.12, 1.0],
            "fog_enabled": false
        },
        "layers": ["world", "actors"],
        "ui": ["ui/hud.ui.json"]
    }"#;

    let static_flag = ColliderFlags::STATIC;
    let trigger_flag = ColliderFlags::STATIC | ColliderFlags::SENSOR;

    let world_layer = format!(
        r#"{{
            "schema_version": 1,
            "name": "world",
            "entities": [
                {{
                    "id": "floor",
                    "components": {{
                        "Transform3D": {{ "pos": [0.0, -0.5, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {static_flag},
                            "half_extents": [10.0, 0.5, 10.0]
                        }}
                    }}
                }},
                {{
                    "id": "door_14",
                    "components": {{
                        "Transform3D": {{ "pos": [0.5, 1.4, -1.2] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {static_flag},
                            "half_extents": [0.6, 1.4, 0.25]
                        }}
                    }}
                }},
                {{
                    "id": "goal_trigger",
                    "components": {{
                        "Transform3D": {{ "pos": [2.8, 1.2, 0.0] }},
                        "Collider": {{
                            "shape_kind": 0,
                            "flags": {trigger_flag},
                            "half_extents": [0.9, 1.2, 0.9]
                        }}
                    }}
                }}
            ]
        }}"#
    );

    let actors_layer = r#"{
        "schema_version": 1,
        "name": "actors",
        "entities": [
            {
                "id": "hero",
                "components": {
                    "Transform3D": { "pos": [-2.8, 0.75, 0.0] },
                    "RigidBody": { "body_type": 0 },
                    "Collider": {
                        "shape_kind": 1,
                        "half_extents": [0.55, 0.55, 0.55]
                    }
                }
            }
        ]
    }"#;

    // Drive `hero` smoothly across the arena with a guaranteed non-zero velocity at tick 120.
    let mover_script = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    world:query({ "RigidBody" }, function(batch)
        if batch.count > 0 then
            local rbuf = batch.RigidBody.buffer
            local vx_off: number = batch.RigidBody.offsets.linear_velocity_x
            local vy_off: number = batch.RigidBody.offsets.linear_velocity_y
            local tick: number = tethys.tick()
            if tick < 120 then
                buffer.writef32(rbuf, vx_off, 1.4)
                if tick == 105 then
                    buffer.writef32(rbuf, vy_off, 4.5)
                end
            end
        end
    end)
end

return M
"#;

    let files = BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        ("ui/hud.ui.json".to_owned(), hud_ui.to_owned()),
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/arena/layers/world.layer.json".to_owned(),
            world_layer,
        ),
        (
            "scenes/arena/layers/actors.layer.json".to_owned(),
            actors_layer.to_owned(),
        ),
    ]);
    let scripts = BTreeMap::from([("scripts/mover.luau".to_owned(), mover_script.to_owned())]);
    (files, scripts)
}

fn build_in_memory_pool() -> Arc<SessionPool> {
    let (files, scripts) = build_screenshot_fixture();
    let ws = ProjectWorkspace::load_from_files(&files).expect("load fixture workspace");
    let base = SharedProjectBase::from_in_memory(ws, scripts).expect("build SharedProjectBase");
    SessionPool::new(base)
}

fn fork_and_play(pool: &Arc<SessionPool>, max_ticks: u64) -> (String, String) {
    let fork = call_rpc_tool_raw(pool, 1, "session.fork", json!({}));
    assert_eq!(fork["isError"], false, "session.fork failed: {fork}");
    let session_id = fork["structuredContent"]["session_id"]
        .as_str()
        .unwrap()
        .to_owned();

    let play = call_rpc_tool_raw(
        pool,
        2,
        "critic.play",
        json!({
            "session_id": session_id,
            "scenario": { "kind": "timeline", "entries": [] },
            "seeds": [7],
            "max_ticks": max_ticks
        }),
    );
    assert_eq!(play["isError"], false, "critic.play failed: {play}");
    let run_id = play["structuredContent"]["run_id"]
        .as_str()
        .unwrap()
        .to_owned();

    (session_id, run_id)
}

fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(dir: &Path, acc: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).expect("read_dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                walk(&path, acc);
            } else {
                acc.insert(path.clone(), std::fs::read(&path).expect("read file"));
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, &mut out);
    out
}

#[test]
fn mcp_argus_screenshot_at_tick_120_with_set_of_mark_colliders_and_velocities() {
    let _gpu_guard = lock_gpu();
    let pool = build_in_memory_pool();
    let (session_id, run_id) = fork_and_play(&pool, 120);

    let Some(res_overlays) = call_screenshot_or_skip(
        &pool,
        10,
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 120,
            "overlays": ["set_of_mark", "colliders", "velocities"]
        }),
    ) else {
        return;
    };

    assert_eq!(res_overlays["isError"], false);
    let content = res_overlays["content"].as_array().expect("content array");
    assert_eq!(content.len(), 2, "expected text + image content blocks");
    assert_eq!(content[0]["type"], "text");
    assert_eq!(content[1]["type"], "image");
    assert_eq!(content[1]["mimeType"], "image/png");

    let structured = &res_overlays["structuredContent"];
    let parsed_text: Value =
        serde_json::from_str(content[0]["text"].as_str().unwrap()).expect("parse content[0].text");
    assert_eq!(&parsed_text, structured);

    assert_eq!(structured["session_id"], session_id);
    assert_eq!(structured["run_id"], run_id);
    assert_eq!(structured["tick"], 120);
    assert_eq!(structured["scene"], "scenes/arena");
    assert_eq!(structured["width"], 640);
    assert_eq!(structured["height"], 360);
    assert_eq!(structured["format"], "png");
    assert_eq!(structured["mime_type"], "image/png");
    assert_eq!(structured["debug_view"], "final");
    assert_eq!(
        structured["overlays"],
        json!(["colliders", "set_of_mark", "velocities"])
    );
    assert_eq!(
        structured["image_blake3"].as_str().unwrap().len(),
        64,
        "image_blake3 must be 64 lowercase hex chars"
    );
    assert!(structured["frame_counters"]["draw_calls"].as_u64().unwrap() > 0);
    assert!(structured["frame_counters"]["triangles"].as_u64().unwrap() > 0);
    assert!(
        structured["frame_counters"]["executed_passes"]
            .as_u64()
            .unwrap()
            > 0
    );

    let b64 = content[1]["data"].as_str().expect("base64 data string");
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("decode base64 PNG");
    assert_eq!(
        structured["byte_len"].as_u64().unwrap() as usize,
        png_bytes.len()
    );

    let (w, h, rgba_overlays) = decode_png_rgba(&png_bytes);
    assert_eq!((w, h), (640, 360));
    assert!(
        count_distinct_rgba_colors(&rgba_overlays) >= 8,
        "rendered screenshot must contain rich non-uniform pixels"
    );

    let som_map = structured["set_of_mark"]
        .as_object()
        .expect("set_of_mark object");
    let som_values: BTreeSet<&str> = som_map.values().filter_map(Value::as_str).collect();
    assert!(
        som_values.contains("door_14"),
        "expected 'door_14' in set_of_mark: {som_map:?}"
    );
    assert!(
        som_values.contains("hero"),
        "expected 'hero' in set_of_mark: {som_map:?}"
    );

    let som_entries = structured["set_of_mark_entries"]
        .as_array()
        .expect("set_of_mark_entries array");
    assert_eq!(som_entries.len(), som_map.len());
    for entry in som_entries {
        let bbox = entry["bbox_px"].as_array().expect("bbox_px array");
        assert_eq!(bbox.len(), 4);
        let x = bbox[0].as_u64().unwrap();
        let y = bbox[1].as_u64().unwrap();
        let bw = bbox[2].as_u64().unwrap();
        let bh = bbox[3].as_u64().unwrap();
        assert!(bw >= 1 && bh >= 1, "bbox must have non-zero size: {entry}");
        assert!(
            x + bw <= 640 && y + bh <= 360,
            "bbox out of bounds: {entry}"
        );
    }

    // Compare against an overlay-free capture at tick 120: pixels MUST visibly differ.
    let res_plain = call_screenshot_or_skip(
        &pool,
        11,
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 120,
            "overlays": []
        }),
    )
    .expect("overlay-free screenshot");
    assert_eq!(res_plain["structuredContent"]["set_of_mark"], json!({}));
    assert_eq!(
        res_plain["structuredContent"]["set_of_mark_entries"],
        json!([])
    );
    assert_ne!(
        res_plain["structuredContent"]["image_blake3"], structured["image_blake3"],
        "overlay capture must visually differ from overlay-free capture"
    );
    let plain_png = base64::engine::general_purpose::STANDARD
        .decode(res_plain["content"][1]["data"].as_str().unwrap())
        .unwrap();
    let (_, _, rgba_plain) = decode_png_rgba(&plain_png);
    let differing_pixels = rgba_overlays
        .chunks_exact(4)
        .zip(rgba_plain.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        differing_pixels >= 500,
        "expected >= 500 differing pixels between overlay and overlay-free renders, got {differing_pixels}"
    );
}

#[test]
fn headless_play_and_invalid_screenshot_never_initialize_gpu() {
    let _gpu_guard = lock_gpu();
    let pool = build_in_memory_pool();
    assert!(!pool.has_initialized_renderer());

    // Headless MCP workflow: session.fork, critic.check, critic.play, argus.diff_entity.
    let (session_id, run_id) = fork_and_play(&pool, 20);
    assert!(!pool.has_initialized_renderer());

    let check = call_rpc_tool_raw(
        &pool,
        3,
        "critic.check",
        json!({ "session_id": session_id }),
    );
    assert_eq!(check["isError"], false);
    assert!(!pool.has_initialized_renderer());

    let diff = call_rpc_tool_raw(
        &pool,
        4,
        "argus.diff_entity",
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "entity": "hero",
            "tick_a": 0,
            "tick_b": 20
        }),
    );
    assert_eq!(diff["isError"], false);
    assert!(!pool.has_initialized_renderer());

    // Invalid argus.screenshot calls MUST fail cleanly BEFORE initializing `wgpu`!
    let bad_run = call_rpc_tool_raw(
        &pool,
        5,
        "argus.screenshot",
        json!({
            "session_id": session_id,
            "run_id": "run_9999",
            "tick": 0
        }),
    );
    assert_eq!(bad_run["isError"], true);
    assert_eq!(bad_run["structuredContent"]["code"], "ERR_RUN_NOT_FOUND");
    assert!(!pool.has_initialized_renderer());

    let bad_tick = call_rpc_tool_raw(
        &pool,
        6,
        "argus.screenshot",
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 9999
        }),
    );
    assert_eq!(bad_tick["isError"], true);
    assert_eq!(bad_tick["structuredContent"]["code"], "ERR_ARGUS_ERROR");
    assert_eq!(
        bad_tick["structuredContent"]["upstream_code"],
        "ARGUS_TICK_OUT_OF_RANGE"
    );
    assert!(!pool.has_initialized_renderer());

    for (idx, bad_res) in [[0u32, 360], [4096, 360], [640, 0], [640, 2049]]
        .into_iter()
        .enumerate()
    {
        let res = call_rpc_tool_raw(
            &pool,
            10 + idx as i64,
            "argus.screenshot",
            json!({
                "session_id": session_id,
                "run_id": run_id,
                "tick": 10,
                "resolution": bad_res
            }),
        );
        assert_eq!(res["isError"], true);
        assert_eq!(res["structuredContent"]["code"], "ERR_INVALID_PARAMS");
        assert!(
            !pool.has_initialized_renderer(),
            "bad resolution {bad_res:?} must never initialize GPU"
        );
    }

    for (idx, deferred) in ["motion_vectors", "reactive_mask", "overdraw", "gi_probes"]
        .into_iter()
        .enumerate()
    {
        let res = call_rpc_tool_raw(
            &pool,
            20 + idx as i64,
            "argus.screenshot",
            json!({
                "session_id": session_id,
                "run_id": run_id,
                "tick": 10,
                "debug_view": deferred
            }),
        );
        assert_eq!(res["isError"], true);
        assert_eq!(res["structuredContent"]["code"], "ERR_INVALID_PARAMS");
        assert!(
            !pool.has_initialized_renderer(),
            "deferred debug_view '{deferred}' must never initialize GPU"
        );
    }

    // Invalid camera override (coincident pos == target) must also fail before GPU init!
    let bad_cam = call_rpc_tool_raw(
        &pool,
        30,
        "argus.screenshot",
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 10,
            "camera": {
                "pos": [1.0, 2.0, 3.0],
                "target": [1.0, 2.0, 3.0]
            }
        }),
    );
    assert_eq!(bad_cam["isError"], true);
    assert_eq!(bad_cam["structuredContent"]["code"], "ERR_INVALID_PARAMS");
    assert!(!pool.has_initialized_renderer());

    // Finally, one valid `argus.screenshot` call lazily wakes the GPU engine!
    let Some(valid) = call_screenshot_or_skip(
        &pool,
        40,
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 10
        }),
    ) else {
        return;
    };
    assert_eq!(valid["isError"], false);
    assert!(
        pool.has_initialized_renderer(),
        "valid argus.screenshot must set has_initialized_renderer() == true"
    );
}

#[test]
fn consecutive_screenshots_handle_dynamic_non_aligned_resize() {
    let _gpu_guard = lock_gpu();
    let pool = build_in_memory_pool();
    let (session_id, run_id) = fork_and_play(&pool, 25);

    let Some(res_a) = call_screenshot_or_skip(
        &pool,
        10,
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 25,
            "resolution": [640, 360],
            "overlays": ["set_of_mark", "colliders"]
        }),
    ) else {
        return;
    };

    let res_b = call_screenshot_or_skip(
        &pool,
        11,
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 25,
            "resolution": [333, 217],
            "overlays": ["set_of_mark", "colliders"]
        }),
    )
    .expect("333x217 screenshot");

    let res_b_repeat = call_screenshot_or_skip(
        &pool,
        12,
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 25,
            "resolution": [333, 217],
            "overlays": ["set_of_mark", "colliders"]
        }),
    )
    .expect("repeated 333x217 screenshot");

    for (res, expected_w, expected_h) in [(&res_a, 640u32, 360u32), (&res_b, 333u32, 217u32)] {
        assert_eq!(res["isError"], false);
        assert_eq!(res["structuredContent"]["width"], expected_w);
        assert_eq!(res["structuredContent"]["height"], expected_h);

        let png_bytes = base64::engine::general_purpose::STANDARD
            .decode(res["content"][1]["data"].as_str().unwrap())
            .expect("decode PNG base64");
        let (w, h, rgba) = decode_png_rgba(&png_bytes);
        assert_eq!((w, h), (expected_w, expected_h));
        assert_eq!(
            rgba.len(),
            (expected_w as usize) * (expected_h as usize) * 4
        );
        assert!(count_distinct_rgba_colors(&rgba) >= 8);

        let entries = res["structuredContent"]["set_of_mark_entries"]
            .as_array()
            .expect("set_of_mark_entries");
        assert!(!entries.is_empty());
        for entry in entries {
            let bbox = entry["bbox_px"].as_array().unwrap();
            let x = bbox[0].as_u64().unwrap();
            let y = bbox[1].as_u64().unwrap();
            let bw = bbox[2].as_u64().unwrap();
            let bh = bbox[3].as_u64().unwrap();
            assert!(bw >= 1 && bh >= 1);
            assert!(
                x + bw <= u64::from(expected_w) && y + bh <= u64::from(expected_h),
                "Set-of-Mark bbox out of bounds for {expected_w}x{expected_h}: {entry}"
            );
        }
    }

    assert_eq!(
        res_b["structuredContent"]["image_blake3"],
        res_b_repeat["structuredContent"]["image_blake3"],
        "repeated odd-width screenshots must be bit-for-bit deterministic"
    );
}

#[test]
fn debug_views_webp_post_play_patch_immunity_and_zero_disk_writes() {
    let _gpu_guard = lock_gpu();

    let seq = TMP_SEQ.fetch_add(1, Ordering::SeqCst);
    let root_dir = std::env::temp_dir().join(format!(
        "tethys_mcp_screenshot_disk_{}_{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root_dir);
    std::fs::create_dir_all(&root_dir).expect("create temp project dir");

    let (files, scripts) = build_screenshot_fixture();
    let ws = ProjectWorkspace::load_from_files(&files).expect("load fixture workspace");
    ws.save_to_dir(&root_dir).expect("save workspace to disk");
    std::fs::create_dir_all(root_dir.join("scripts")).expect("create scripts dir");
    for (rel, src) in &scripts {
        std::fs::write(root_dir.join(rel), src.as_bytes()).expect("write script");
    }

    let disk_before = snapshot_tree(&root_dir);

    let base =
        SharedProjectBase::load_from_dir(&root_dir).expect("load SharedProjectBase from disk");
    let pool = SessionPool::new(base);
    let (session_id, run_id) = fork_and_play(&pool, 30);

    // 1. All 4 DebugView modes (`final`, `albedo`, `normals`, `depth`) must produce distinct
    //    non-empty valid PNGs.
    let mut view_hashes = BTreeSet::new();
    for (idx, view) in ["final", "albedo", "normals", "depth"]
        .into_iter()
        .enumerate()
    {
        let Some(res) = call_screenshot_or_skip(
            &pool,
            10 + idx as i64,
            json!({
                "session_id": session_id,
                "run_id": run_id,
                "tick": 30,
                "debug_view": view
            }),
        ) else {
            let _ = std::fs::remove_dir_all(&root_dir);
            return;
        };
        assert_eq!(res["structuredContent"]["debug_view"], view);
        let png_bytes = base64::engine::general_purpose::STANDARD
            .decode(res["content"][1]["data"].as_str().unwrap())
            .expect("decode PNG base64");
        let (w, h, rgba) = decode_png_rgba(&png_bytes);
        assert_eq!((w, h), (640, 360));
        assert!(
            count_distinct_rgba_colors(&rgba) >= 2,
            "debug_view '{view}' must render non-empty geometry"
        );
        let hash = res["structuredContent"]["image_blake3"]
            .as_str()
            .unwrap()
            .to_owned();
        view_hashes.insert(hash);
    }
    assert_eq!(
        view_hashes.len(),
        4,
        "all 4 DebugView modes must produce distinct image digests"
    );

    // 2. Lossless WebP encoding (`RIFF....WEBP` + `VP8L`).
    let res_webp = call_screenshot_or_skip(
        &pool,
        20,
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 30,
            "format": "webp"
        }),
    )
    .expect("webp screenshot");
    assert_eq!(res_webp["content"][1]["type"], "image");
    assert_eq!(res_webp["content"][1]["mimeType"], "image/webp");
    assert_eq!(res_webp["structuredContent"]["format"], "webp");
    assert_eq!(res_webp["structuredContent"]["mime_type"], "image/webp");
    let webp_bytes = base64::engine::general_purpose::STANDARD
        .decode(res_webp["content"][1]["data"].as_str().unwrap())
        .expect("decode WebP base64");
    assert!(webp_bytes.len() > 32);
    assert_eq!(&webp_bytes[0..4], b"RIFF");
    assert_eq!(&webp_bytes[8..12], b"WEBP");
    assert_eq!(&webp_bytes[12..16], b"VP8L");
    assert_eq!(
        res_webp["structuredContent"]["byte_len"].as_u64().unwrap() as usize,
        webp_bytes.len()
    );

    // 3. Post-play `scene.patch` immunity: mutate entities/colliders/scene AFTER `critic.play`
    //    and assert the historical `run_id` screenshot is bit-for-bit identical!
    let before_patch = call_screenshot_or_skip(
        &pool,
        30,
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 30,
            "overlays": ["set_of_mark", "colliders"]
        }),
    )
    .expect("pre-patch historical screenshot");

    let patch_res = call_rpc_tool_raw(
        &pool,
        31,
        "scene.patch",
        json!({
            "session_id": session_id,
            "ops": [
                {
                    "op": "update_component",
                    "layer": "world",
                    "entity": "door_14",
                    "component": "Transform3D",
                    "fields": { "pos": [99.0, 99.0, 99.0] }
                },
                {
                    "op": "update_component",
                    "layer": "world",
                    "entity": "door_14",
                    "component": "Collider",
                    "fields": { "half_extents": [5.0, 5.0, 5.0] }
                },
                {
                    "op": "spawn_entity",
                    "layer": "world",
                    "entity": "post_patch_blocker",
                    "components": {
                        "Transform3D": { "pos": [0.0, 2.0, 4.0] },
                        "Collider": {
                            "shape_kind": 0,
                            "flags": ColliderFlags::STATIC,
                            "half_extents": [3.0, 3.0, 3.0]
                        }
                    }
                }
            ]
        }),
    );
    assert_eq!(
        patch_res["isError"], false,
        "post-play scene.patch failed: {patch_res}"
    );

    let after_patch = call_screenshot_or_skip(
        &pool,
        32,
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 30,
            "overlays": ["set_of_mark", "colliders"]
        }),
    )
    .expect("post-patch historical screenshot");

    assert_eq!(
        after_patch["structuredContent"]["image_blake3"],
        before_patch["structuredContent"]["image_blake3"],
        "historical run screenshot must be bit-for-bit immune to post-play scene.patch mutations"
    );
    assert_eq!(
        after_patch["structuredContent"]["set_of_mark"],
        before_patch["structuredContent"]["set_of_mark"]
    );
    assert_eq!(
        after_patch["structuredContent"]["set_of_mark_entries"],
        before_patch["structuredContent"]["set_of_mark_entries"]
    );

    // 3b. Post-play `AssetStore` mutation immunity: publishing a new manifest into `AssetStore`
    //     after `critic.play` must NOT alter the historical `run_id` screenshot or play-time
    //     `AssetCatalog` snapshot.
    let rev_before_asset_pub = pool.asset_catalog_snapshot().catalog_rev();
    let post_play_manifest = tethys_assets::AssetManifest {
        asset_id: "props/post_play_override.glb".to_owned(),
        content_hash: "b3_2222222222222222222222222222222222222222222222222222222222222222"
            .to_owned(),
        kind: tethys_assets::AssetKind::MeshStatic,
        cook_quality: tethys_assets::CookQuality::Final,
        bounds_m: Some(tethys_assets::Bounds3M::from_min_max(
            [-0.5, -0.5, -0.5],
            [0.5, 0.5, 0.5],
        )),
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
            ".tethys/cooked/post_play_override/mesh.tmesh".to_owned(),
        )]),
        warnings: Vec::new(),
    };
    let rev_after_asset_pub = pool
        .asset_store()
        .upsert_manifest(post_play_manifest)
        .expect("upsert post-play manifest");
    assert!(rev_after_asset_pub > rev_before_asset_pub);

    let after_asset_pub = call_screenshot_or_skip(
        &pool,
        33,
        json!({
            "session_id": session_id,
            "run_id": run_id,
            "tick": 30,
            "overlays": ["set_of_mark", "colliders"]
        }),
    )
    .expect("post-asset-upsert historical screenshot");
    assert_eq!(
        after_asset_pub["structuredContent"]["image_blake3"],
        before_patch["structuredContent"]["image_blake3"],
        "historical run screenshot must remain bit-for-bit identical after post-play AssetStore mutation"
    );

    // 4. Zero disk writes under `root_dir`!
    let disk_after = snapshot_tree(&root_dir);
    assert_eq!(
        disk_before, disk_after,
        "argus.screenshot and MCP tools must write ZERO files to the disk-backed project directory"
    );

    let _ = std::fs::remove_dir_all(&root_dir);
}
