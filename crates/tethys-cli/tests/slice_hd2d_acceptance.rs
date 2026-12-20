//! Black-box acceptance suite for `examples/slice-hd2d/` verifying the full agentic MCP
//! dogfooding loop, Lavapipe offscreen rendering, `tethys-player` runtime playback (cooked Zstd
//! KTX2 textures, phase-anchored flipbooks, mid-air pause freeze, time-travel + rollback audio
//! deduplication), CLI `check`/`play` subprocesses, and zero game-specific Rust in engine crates.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use serde_json::{Value, json};
use tethys_assets::{CookedFlipbook, normalize_and_validate_asset_path};
use tethys_core::StateHash;
use tethys_ecs::EntityId;
use tethys_mcp::{
    DEFAULT_MAX_RUNS_PER_SESSION, DEFAULT_MAX_SESSIONS, DispatchOutcome, SessionPool,
    SharedProjectBase, dispatch_json_rpc_value,
};
use tethys_player::{
    PlaybackMode, PlayerSession, PlayerSessionConfig, SceneRenderBridge,
    resolve_flipbook_uv_for_entity,
};
use tethys_render::{OffscreenTarget, RenderDevice, RenderDeviceConfig};
use tethys_sim::{CharacterController2D, Transform3D};
use winit::keyboard::KeyCode;

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

static TEMP_DIR_NONCE: AtomicU64 = AtomicU64::new(0);
static HEAVY_TEST_MUTEX: Mutex<()> = Mutex::new(());

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let pid = std::process::id();
        let nonce = TEMP_DIR_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("tethys_slice_hd2d_t4_{prefix}_{pid}_{nonce}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create isolated temp dir");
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

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn slice_hd2d_dir() -> PathBuf {
    repo_root().join("examples/slice-hd2d")
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).expect("create dst dir");
    for entry in std::fs::read_dir(src).expect("read src dir") {
        let entry = entry.expect("dir entry");
        let ty = entry.file_type().expect("file type");
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path);
        } else if ty.is_file() {
            std::fs::copy(entry.path(), &dst_path).expect("copy file");
        }
    }
}

fn rpc_call_tool(
    pool: &Arc<SessionPool>,
    req_id: u64,
    tool_name: &str,
    arguments: Value,
) -> (Value, Vec<Value>) {
    let payload = json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": arguments,
        }
    });
    let outcome = dispatch_json_rpc_value(pool, None, payload);
    let DispatchOutcome::Response(resp) = outcome else {
        panic!("expected JSON-RPC Response for tool '{tool_name}'");
    };
    assert!(
        resp.get("error").is_none(),
        "unexpected JSON-RPC error for '{tool_name}': {resp}"
    );
    let result = resp
        .get("result")
        .unwrap_or_else(|| panic!("missing result for '{tool_name}': {resp}"));
    assert_eq!(
        result.get("isError").and_then(Value::as_bool),
        Some(false),
        "tool '{tool_name}' returned isError=true: {result}"
    );
    let structured = result
        .get("structuredContent")
        .cloned()
        .unwrap_or_else(|| panic!("missing structuredContent for '{tool_name}': {result}"));
    let content = result
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    (structured, content)
}

fn load_contract_as_play_args(contract_path: &Path, session_id: &str) -> Value {
    let raw = std::fs::read_to_string(contract_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", contract_path.display()));
    let mut val: Value = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {}: {e}", contract_path.display()));
    val.as_object_mut()
        .expect("contract JSON must be an object")
        .insert(
            "session_id".to_owned(),
            Value::String(session_id.to_owned()),
        );
    val
}

fn count_distinct_png_rgb_colors(png_bytes: &[u8]) -> (u32, u32, usize) {
    assert!(
        png_bytes.len() >= PNG_MAGIC.len() && &png_bytes[..8] == PNG_MAGIC,
        "buffer does not start with valid PNG magic bytes"
    );
    let decoder = png::Decoder::new(Cursor::new(png_bytes));
    let mut reader = decoder.read_info().expect("read PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("decode PNG pixels");
    let pixels = &buf[..info.buffer_size()];
    let stride = match info.color_type {
        png::ColorType::Rgba => 4,
        png::ColorType::Rgb => 3,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Grayscale => 1,
        other => panic!("unexpected PNG color type: {other:?}"),
    };
    let mut colors = BTreeSet::new();
    for px in pixels.chunks_exact(stride) {
        let rgb = match stride {
            4 | 3 => [px[0], px[1], px[2]],
            2 | 1 => [px[0], px[0], px[0]],
            _ => unreachable!(),
        };
        colors.insert(rgb);
    }
    (info.width, info.height, colors.len())
}

fn count_distinct_rgba_colors(rgba: &[u8]) -> usize {
    let mut colors = BTreeSet::new();
    for px in rgba.chunks_exact(4) {
        colors.insert([px[0], px[1], px[2]]);
    }
    colors.len()
}

fn find_entity_by_name(session: &PlayerSession, name: &str) -> EntityId {
    session
        .booted()
        .sim
        .world()
        .iter_entities()
        .find(|&e| session.booted().sim.world().stable_name(e) == Some(name))
        .unwrap_or_else(|| panic!("entity '{name}' not found in live world"))
}

fn step_one_live_tick(
    session: &mut PlayerSession,
    live_hashes: &mut BTreeMap<u64, StateHash>,
) -> u64 {
    let dt = session.fixed_dt_secs();
    let stepped = session
        .advance_real_time(dt)
        .expect("advance_real_time(fixed_dt)");
    assert_eq!(stepped, 1, "expected exactly 1 fixed tick per step");
    let tick = session
        .booted()
        .sim
        .tick()
        .expect("read live simulation tick");
    live_hashes.insert(tick, session.booted().sim.world().state_hash());
    tick
}

#[test]
fn slice_hd2d_mcp_dogfooding_loop_and_lavapipe_screenshot() {
    let _serial_guard = HEAVY_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let tmp = TempDirGuard::new("mcp_loop");
    copy_dir_recursive(&slice_hd2d_dir(), tmp.path());

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load slice-hd2d base");
    let pool = Arc::new(SessionPool::with_limits(
        base,
        DEFAULT_MAX_SESSIONS,
        DEFAULT_MAX_RUNS_PER_SESSION,
    ));

    let mut req_id = 1_u64;

    // 1. `asset.ingest` on `hero.aseprite` and `jump.wav`: 0 warnings (no HD-2D normal-map
    //    warning), and second call hits BLAKE3 cache (`cache_hit == true`).
    let ingest_args = json!({
        "paths": [
            "assets/sprites/hero.aseprite",
            "assets/audio/jump.wav"
        ]
    });
    let (ingest_1, _) = rpc_call_tool(&pool, req_id, "asset.ingest", ingest_args.clone());
    req_id += 1;
    assert_eq!(ingest_1["total"].as_u64(), Some(2));
    for item in ingest_1["ingested"].as_array().expect("ingested array") {
        let warnings = item["warnings"].as_array().expect("warnings array");
        assert!(
            warnings.is_empty(),
            "expected 0 ingest warnings for {:?}, got: {warnings:?}",
            item["asset_id"]
        );
    }

    let (ingest_2, _) = rpc_call_tool(&pool, req_id, "asset.ingest", ingest_args);
    req_id += 1;
    assert_eq!(
        ingest_2["cache_hits"].as_u64(),
        Some(2),
        "second asset.ingest must hit BLAKE3 cache for both assets: {ingest_2}"
    );
    for item in ingest_2["ingested"]
        .as_array()
        .expect("second ingested array")
    {
        assert_eq!(
            item["cache_hit"].as_bool(),
            Some(true),
            "expected cache_hit == true on second ingest for {:?}: {item}",
            item["asset_id"]
        );
        assert!(
            item["warnings"].as_array().expect("warnings").is_empty(),
            "expected 0 warnings on cached ingest: {item}"
        );
    }

    // 2. `session.fork` + `critic.check`: passed with 0 errors and 0 warnings.
    let (fork_out, _) = rpc_call_tool(&pool, req_id, "session.fork", json!({}));
    req_id += 1;
    let session_id = fork_out["session_id"]
        .as_str()
        .expect("session_id")
        .to_owned();

    let (check_out, _) = rpc_call_tool(
        &pool,
        req_id,
        "critic.check",
        json!({ "session_id": session_id }),
    );
    req_id += 1;
    assert_eq!(
        check_out["ok"].as_bool(),
        Some(true),
        "critic.check failed: {check_out}"
    );
    let diagnostics = check_out["diagnostics"]
        .as_array()
        .expect("diagnostics array");
    let error_count = diagnostics
        .iter()
        .filter(|d| d["severity"].as_str() == Some("error"))
        .count();
    let warning_count = diagnostics
        .iter()
        .filter(|d| d["severity"].as_str() == Some("warning"))
        .count();
    assert_eq!(
        error_count, 0,
        "unexpected critic.check errors: {diagnostics:?}"
    );
    assert_eq!(
        warning_count, 0,
        "unexpected critic.check warnings: {diagnostics:?}"
    );

    // 3. `critic.play` on ALL 3 contracts: 100% PASS across all seeds & determinism checks.
    let contracts_dir = tmp.path().join("contracts");
    let mut contract_files: Vec<PathBuf> = std::fs::read_dir(&contracts_dir)
        .expect("read contracts dir")
        .map(|e| e.expect("entry").path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".play.json"))
        })
        .collect();
    contract_files.sort();
    assert_eq!(
        contract_files.len(),
        3,
        "expected exactly 3 contracts in slice-hd2d/contracts"
    );

    let mut run_ids: BTreeMap<String, String> = BTreeMap::new();
    for contract_path in &contract_files {
        let file_name = contract_path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("contract filename")
            .to_owned();
        let play_args = load_contract_as_play_args(contract_path, &session_id);
        let (play_out, _) = rpc_call_tool(&pool, req_id, "critic.play", play_args);
        req_id += 1;

        assert_eq!(
            play_out["passed"].as_bool(),
            Some(true),
            "contract '{file_name}' failed: {play_out}"
        );
        assert!(
            play_out["failed_assertions"]
                .as_array()
                .expect("failed_assertions")
                .is_empty(),
            "contract '{file_name}' reported failed assertions: {play_out}"
        );
        let seed_results = play_out["seed_results"].as_array().expect("seed_results");
        assert!(
            !seed_results.is_empty(),
            "contract '{file_name}' ran zero seeds"
        );
        for sr in seed_results {
            assert_eq!(
                sr["passed"].as_bool(),
                Some(true),
                "seed failed in '{file_name}': {sr}"
            );
            for assertion in sr["assertions"].as_array().expect("assertions") {
                assert_eq!(
                    assertion["passed"].as_bool(),
                    Some(true),
                    "assertion failed in '{file_name}': {assertion}"
                );
            }
        }
        let run_id = play_out["run_id"]
            .as_str()
            .expect("critic.play run_id")
            .to_owned();
        run_ids.insert(file_name, run_id);
    }

    // 4. Negative dogfooding proof: lower JUMP_SPEED from 10.5 -> 2.0 via `session.fork` +
    //    `script.put` -> `critic.play` FAILS -> `argus.diagnose_failure` reports finite non-zero
    //    `missing_horizontal_m` or `missing_vertical_m` -> restore 10.5 -> re-run PASSES!
    let (neg_fork, _) = rpc_call_tool(&pool, req_id, "session.fork", json!({}));
    req_id += 1;
    let neg_session_id = neg_fork["session_id"]
        .as_str()
        .expect("neg session_id")
        .to_owned();

    let movement_src = std::fs::read_to_string(tmp.path().join("scripts/player_movement.luau"))
        .expect("read player_movement.luau");
    assert!(
        movement_src.contains("local JUMP_SPEED: number = 10.5"),
        "expected JUMP_SPEED = 10.5 constant in player_movement.luau"
    );
    let nerfed_src = movement_src.replacen(
        "local JUMP_SPEED: number = 10.5",
        "local JUMP_SPEED: number = 2.0",
        1,
    );
    assert_ne!(movement_src, nerfed_src);

    let (put_nerfed, _) = rpc_call_tool(
        &pool,
        req_id,
        "script.put",
        json!({
            "session_id": neg_session_id,
            "path": "scripts/player_movement.luau",
            "source": nerfed_src,
        }),
    );
    req_id += 1;
    assert_eq!(put_nerfed["validated"].as_bool(), Some(true));

    let c01_path = contracts_dir.join("01_movement_and_coyote_jump.play.json");
    let (neg_play_out, _) = rpc_call_tool(
        &pool,
        req_id,
        "critic.play",
        load_contract_as_play_args(&c01_path, &neg_session_id),
    );
    req_id += 1;
    assert_eq!(
        neg_play_out["passed"].as_bool(),
        Some(false),
        "expected contract 01 to FAIL with JUMP_SPEED = 2.0: {neg_play_out}"
    );
    let failed_ids: Vec<&str> = neg_play_out["failed_assertions"]
        .as_array()
        .expect("failed_assertions")
        .iter()
        .filter_map(|item| item["id"].as_str())
        .collect();
    assert!(
        failed_ids.contains(&"reach_mid_ledge"),
        "expected 'reach_mid_ledge' in failed_assertions, got: {failed_ids:?}"
    );
    let failed_run_id = neg_play_out["run_id"]
        .as_str()
        .expect("failed run_id")
        .to_owned();

    let (diag_out, _) = rpc_call_tool(
        &pool,
        req_id,
        "argus.diagnose_failure",
        json!({
            "session_id": neg_session_id,
            "run_id": failed_run_id,
            "assertion_id": "reach_mid_ledge",
        }),
    );
    req_id += 1;
    assert_eq!(
        diag_out["assertion_id"].as_str(),
        Some("reach_mid_ledge"),
        "unexpected diagnosis assertion_id: {diag_out}"
    );
    let closest = &diag_out["reach"]["closest_approach"];
    let missing_h = closest["missing_horizontal_m"]
        .as_f64()
        .unwrap_or_else(|| panic!("missing missing_horizontal_m in diagnosis: {diag_out}"));
    let missing_v = closest["missing_vertical_m"]
        .as_f64()
        .unwrap_or_else(|| panic!("missing missing_vertical_m in diagnosis: {diag_out}"));
    assert!(
        missing_h.is_finite() && missing_v.is_finite() && (missing_h > 0.0 || missing_v > 0.0),
        "expected finite non-zero missing_horizontal_m ({missing_h}) or missing_vertical_m ({missing_v}): {diag_out}"
    );

    // Restore original JUMP_SPEED = 10.5 and verify contract 01 passes again.
    let (put_restored, _) = rpc_call_tool(
        &pool,
        req_id,
        "script.put",
        json!({
            "session_id": neg_session_id,
            "path": "scripts/player_movement.luau",
            "source": movement_src,
        }),
    );
    req_id += 1;
    assert_eq!(put_restored["validated"].as_bool(), Some(true));

    let (restored_play_out, _) = rpc_call_tool(
        &pool,
        req_id,
        "critic.play",
        load_contract_as_play_args(&c01_path, &neg_session_id),
    );
    req_id += 1;
    assert_eq!(
        restored_play_out["passed"].as_bool(),
        Some(true),
        "expected contract 01 to PASS after restoring JUMP_SPEED = 10.5: {restored_play_out}"
    );

    // 5. `argus.trace_input` pause proof on contract 03 recorded run: paused `move_right` (tick
    //    23) and `jump` (tick 28) are consumed by `PauseModal` at `z_index == 100`.
    let run_id_03 = run_ids
        .get("03_pause_ui_blocks_input.play.json")
        .expect("run_id for contract 03");
    for (tick, action) in [(23_u64, "move_right"), (28_u64, "jump")] {
        let (trace_out, _) = rpc_call_tool(
            &pool,
            req_id,
            "argus.trace_input",
            json!({
                "session_id": session_id,
                "run_id": run_id_03,
                "tick": tick,
                "action": action,
            }),
        );
        req_id += 1;
        assert_eq!(
            trace_out["outcome"].as_str(),
            Some("consumed_by_ui"),
            "expected outcome=consumed_by_ui for tick {tick} action '{action}': {trace_out}"
        );
        let ui_stage = trace_out["stages"]
            .as_array()
            .expect("stages array")
            .iter()
            .find(|st| st["stage"].as_str() == Some("ui_taffy"))
            .unwrap_or_else(|| panic!("missing ui_taffy stage in trace_input: {trace_out}"));
        assert_eq!(
            ui_stage["result"].as_str(),
            Some("consumed"),
            "expected ui_taffy result == 'consumed': {trace_out}"
        );
        assert_eq!(
            ui_stage["consumed_by"].as_str(),
            Some("PauseModal"),
            "expected consumed_by == 'PauseModal': {trace_out}"
        );
        assert_eq!(
            ui_stage["z_index"].as_i64(),
            Some(100),
            "expected z_index == 100: {trace_out}"
        );
    }

    // 6. `argus.screenshot` under Lavapipe with `set_of_mark` + `colliders` overlays: valid PNG
    //    magic bytes, non-blank multi-color pixels, and SetOfMark containing `hero` & `goal_beacon`.
    let run_id_01 = run_ids
        .get("01_movement_and_coyote_jump.play.json")
        .expect("run_id for contract 01");
    let (shot_out, shot_content) = rpc_call_tool(
        &pool,
        req_id,
        "argus.screenshot",
        json!({
            "session_id": session_id,
            "run_id": run_id_01,
            "tick": 30,
            "overlays": ["set_of_mark", "colliders"],
            "format": "png",
        }),
    );

    let image_block = shot_content
        .iter()
        .find(|blk| blk["type"].as_str() == Some("image"))
        .unwrap_or_else(|| {
            panic!("missing image block in argus.screenshot content: {shot_content:?}")
        });
    assert_eq!(image_block["mimeType"].as_str(), Some("image/png"));
    let b64_data = image_block["data"].as_str().expect("base64 image data");
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(b64_data)
        .expect("decode base64 PNG");

    let (w, h, distinct_colors) = count_distinct_png_rgb_colors(&png_bytes);
    assert!(
        w >= 320 && h >= 180,
        "unexpected screenshot dimensions {w}x{h}"
    );
    assert!(
        distinct_colors >= 8,
        "expected non-blank multi-color Lavapipe screenshot, found only {distinct_colors} distinct RGB colors"
    );

    let som_entities: BTreeSet<&str> = shot_out["set_of_mark_entries"]
        .as_array()
        .expect("set_of_mark_entries")
        .iter()
        .filter_map(|e| e["entity"].as_str())
        .collect();
    assert!(
        som_entities.contains("hero"),
        "expected 'hero' in SetOfMark table, got: {som_entities:?}"
    );
    assert!(
        som_entities.contains("goal_beacon"),
        "expected 'goal_beacon' in SetOfMark table, got: {som_entities:?}"
    );
}

#[test]
fn slice_hd2d_playable_in_tethys_player_with_time_travel_audio_and_flipbook() {
    let _serial_guard = HEAVY_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let project_dir = slice_hd2d_dir();
    let mut cfg = PlayerSessionConfig::new(&project_dir);
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open slice-hd2d in PlayerSession");

    // 1. Cold boot budget & real cooked Zstd KTX2 texture upload in `SceneRenderBridge`.
    assert!(
        session.metrics().cold_boot_ms <= 1000.0,
        "expected cold_boot_ms <= 1000.0 ms, got {:.2} ms",
        session.metrics().cold_boot_ms
    );

    let device = RenderDevice::new_offscreen(RenderDeviceConfig::default())
        .expect("offscreen RenderDevice (Lavapipe / GPU)");
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let (width, height) = (640_u32, 360_u32);
    let target = OffscreenTarget::new(&device, width, height, format).expect("offscreen target");
    let mut bridge = SceneRenderBridge::new(&device, format).expect("SceneRenderBridge");

    let (counters, _som) = session
        .render_to_target(
            &mut bridge,
            &device,
            target.texture(),
            target.view(),
            width,
            height,
            format,
            1.0,
        )
        .expect("render initial frame in tethys-player");
    assert!(counters.draw_calls > 0, "expected non-zero draw_calls");
    assert!(
        bridge.cached_texture_count() >= 5,
        "expected >= 5 cooked Zstd KTX2 textures uploaded to GPU in tethys-player, got {}",
        bridge.cached_texture_count()
    );

    let initial_rgba = target
        .readback_rgba8(&device)
        .expect("readback initial RGBA8");
    let distinct_initial = count_distinct_rgba_colors(&initial_rgba);
    assert!(
        distinct_initial >= 8,
        "expected non-blank multi-color initial player frame, found only {distinct_initial} distinct RGB colors"
    );

    // Load hero's cooked flipbook metadata so assertions verify exact frame indices & durations.
    let hero = find_entity_by_name(&session, "hero");
    let hero_bindings = session
        .entity_assets()
        .get("hero")
        .expect("hero entity asset bindings")
        .clone();
    let hero_asset_id = hero_bindings
        .flipbook
        .as_deref()
        .expect("hero flipbook asset id");
    let hero_manifest = session
        .asset_catalog()
        .get(hero_asset_id)
        .expect("hero asset manifest");
    let hero_fb_rel = normalize_and_validate_asset_path(
        hero_manifest
            .cooked_artifacts
            .get("flipbook")
            .expect("hero cooked flipbook artifact"),
    )
    .expect("valid flipbook rel path");
    let hero_flipbook =
        CookedFlipbook::read_from_file(&project_dir.join(hero_fb_rel)).expect("read hero flipbook");
    let jump_tag = hero_flipbook
        .tags
        .iter()
        .find(|t| t.name == "jump")
        .expect("hero jump tag");
    assert!(!jump_tag.looping, "hero jump tag must be one-shot");
    assert!(
        jump_tag.frames.len() >= 2,
        "hero jump tag must have >= 2 frames"
    );
    let jump_frame0 = jump_tag.frames[0].sprite_index;
    let jump_frame1 = jump_tag.frames[1].sprite_index;
    let jump_frame_last = jump_tag
        .frames
        .last()
        .expect("last jump frame")
        .sprite_index;
    let jump_frame0_ticks = u64::from(jump_tag.frames[0].duration_ticks_60hz.max(1));
    let total_jump_ticks: u64 = jump_tag
        .frames
        .iter()
        .map(|f| u64::from(f.duration_ticks_60hz.max(1)))
        .sum();

    let mut live_hashes: BTreeMap<u64, StateHash> = BTreeMap::new();
    live_hashes.insert(0, session.booted().sim.world().state_hash());

    // 2. Looping `run` flipbook probe: hold KeyD for 10 ticks (0..10), verifying `run` UVs cycle.
    session.input_mut().on_key_event(KeyCode::KeyD, true, false);
    let mut run_sprite_indices = BTreeSet::new();
    for _ in 0..10 {
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
        let uv = resolve_flipbook_uv_for_entity(
            session.booted().sim.world(),
            hero,
            session.asset_catalog(),
            &hero_bindings,
        )
        .expect("resolve hero run uv")
        .expect("hero run uv present");
        run_sprite_indices.insert(uv.sprite_index);
    }
    assert!(
        run_sprite_indices.len() >= 2,
        "expected looping 'run' clip to cycle across >= 2 distinct frames, saw {run_sprite_indices:?}"
    );

    // Release KeyD so hero stays safely over `start_ledge` during the mid-air jump/pause probes.
    session
        .input_mut()
        .on_key_event(KeyCode::KeyD, false, false);

    // 3. One-shot phase-anchored `jump` probe at tick T_jump = 10 (`10 % total_jump_ticks != 0`!).
    let t_jump = session.booted().sim.tick().expect("pre-jump tick");
    assert_eq!(t_jump, 10);
    assert_ne!(
        t_jump % total_jump_ticks,
        0,
        "T_jump ({t_jump}) must not be a multiple of total_jump_ticks ({total_jump_ticks})"
    );
    // Also ensure `t_jump + 1` modulo total_jump_ticks would have picked a DIFFERENT frame if
    // unanchored (`(11 % 12) >= 6` -> frame 1 instead of frame 0!).
    assert!(
        ((t_jump + 1) % total_jump_ticks) >= jump_frame0_ticks,
        "expected unanchored tick%total at tick {} to disagree with frame 0",
        t_jump + 1
    );

    session
        .input_mut()
        .on_key_event(KeyCode::Space, true, false);
    let post_jump_tick = step_one_live_tick(&mut session, &mut live_hashes);
    assert_eq!(post_jump_tick, t_jump + 1);
    session
        .input_mut()
        .on_key_event(KeyCode::Space, false, false);

    let uv_after_jump = resolve_flipbook_uv_for_entity(
        session.booted().sim.world(),
        hero,
        session.asset_catalog(),
        &hero_bindings,
    )
    .expect("resolve hero jump frame 0")
    .expect("hero jump uv present");
    assert_eq!(
        uv_after_jump.sprite_index, jump_frame0,
        "expected phase-anchored jump frame 0 (sprite {jump_frame0}) at tick {post_jump_tick}, got {}",
        uv_after_jump.sprite_index
    );

    // Step 1 more tick mid-air (elapsed = 2 < jump_frame0_ticks == 6, still in jump frame 0).
    let _ = step_one_live_tick(&mut session, &mut live_hashes);

    // 4. Mid-air pause UV & position freeze probe (Revision 3):
    //    Press Escape while mid-jump -> PauseModal opens -> inject move_right + jump across 16
    //    paused ticks -> assert bit-exact Transform3D.pos AND identical flipbook UV on EVERY
    //    paused tick -> press Escape to unpause -> assert movement + UV progression resume!
    session
        .input_mut()
        .on_key_event(KeyCode::Escape, true, false);
    let _ = step_one_live_tick(&mut session, &mut live_hashes);
    session
        .input_mut()
        .on_key_event(KeyCode::Escape, false, false);

    let frozen_pos = session
        .booted()
        .sim
        .world()
        .get::<Transform3D>(hero)
        .expect("read hero Transform3D")
        .expect("hero has Transform3D")
        .pos;
    let frozen_uv = resolve_flipbook_uv_for_entity(
        session.booted().sim.world(),
        hero,
        session.asset_catalog(),
        &hero_bindings,
    )
    .expect("resolve frozen hero uv")
    .expect("frozen hero uv present");
    assert_eq!(
        frozen_uv.sprite_index, jump_frame0,
        "hero should enter pause while still on jump frame 0 so UV freeze is non-trivial"
    );

    for paused_step in 0..16_u32 {
        match paused_step {
            0 => session.input_mut().on_key_event(KeyCode::KeyD, true, false),
            4 => session
                .input_mut()
                .on_key_event(KeyCode::Space, true, false),
            6 => session
                .input_mut()
                .on_key_event(KeyCode::Space, false, false),
            10 => session
                .input_mut()
                .on_key_event(KeyCode::Space, true, false),
            12 => session
                .input_mut()
                .on_key_event(KeyCode::Space, false, false),
            15 => session
                .input_mut()
                .on_key_event(KeyCode::KeyD, false, false),
            _ => {}
        }
        let tick = step_one_live_tick(&mut session, &mut live_hashes);
        let cur_pos = session
            .booted()
            .sim
            .world()
            .get::<Transform3D>(hero)
            .expect("read hero Transform3D while paused")
            .expect("hero Transform3D")
            .pos;
        let cur_uv = resolve_flipbook_uv_for_entity(
            session.booted().sim.world(),
            hero,
            session.asset_catalog(),
            &hero_bindings,
        )
        .expect("resolve hero uv while paused")
        .expect("hero uv present while paused");

        assert_eq!(
            [
                cur_pos[0].to_bits(),
                cur_pos[1].to_bits(),
                cur_pos[2].to_bits()
            ],
            [
                frozen_pos[0].to_bits(),
                frozen_pos[1].to_bits(),
                frozen_pos[2].to_bits()
            ],
            "hero Transform3D.pos drifted on paused tick {tick} (step {paused_step})"
        );
        assert_eq!(
            cur_uv, frozen_uv,
            "hero flipbook UV changed on paused tick {tick} (step {paused_step})"
        );
    }

    // Dismiss PauseModal with Escape.
    session
        .input_mut()
        .on_key_event(KeyCode::Escape, true, false);
    let _ = step_one_live_tick(&mut session, &mut live_hashes);
    session
        .input_mut()
        .on_key_event(KeyCode::Escape, false, false);

    // Step forward while still mid-air: verify position resumes moving AND jump clip advances to
    // `jump.frames[1]` and then clamps at `jump.frames.last()` once `elapsed >= total_jump_ticks`!
    let mut saw_moved_after_unpause = false;
    let mut saw_jump_frame1 = false;
    let mut saw_clamped_after_total = false;
    for after_step in 1..=20_u64 {
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
        let cur_pos = session
            .booted()
            .sim
            .world()
            .get::<Transform3D>(hero)
            .expect("read hero Transform3D after unpause")
            .expect("hero Transform3D")
            .pos;
        if (cur_pos[1] - frozen_pos[1]).abs() > 1e-3 {
            saw_moved_after_unpause = true;
        }
        let cur_uv = resolve_flipbook_uv_for_entity(
            session.booted().sim.world(),
            hero,
            session.asset_catalog(),
            &hero_bindings,
        )
        .expect("resolve hero uv after unpause")
        .expect("hero uv present");
        if cur_uv.sprite_index == jump_frame1 {
            saw_jump_frame1 = true;
        }
        if after_step >= total_jump_ticks {
            assert_eq!(
                cur_uv.sprite_index, jump_frame_last,
                "one-shot jump clip must clamp at last frame ({jump_frame_last}) once elapsed >= total_jump_ticks"
            );
            saw_clamped_after_total = true;
        }
    }
    assert!(
        saw_moved_after_unpause,
        "hero must resume moving after Escape dismisses PauseModal"
    );
    assert!(
        saw_jump_frame1,
        "jump clip must advance from frame 0 ({jump_frame0}) to frame 1 ({jump_frame1}) after unpause"
    );
    assert!(
        saw_clamped_after_total,
        "one-shot jump clip must clamp cleanly at last frame ({jump_frame_last})"
    );

    // 5. Let hero land back on `start_ledge`, perform a clean second jump, and step 15 more ticks
    //    so a real `jump.wav` cue is strictly inside the last 30 ticks `[latest - 30 ..= latest]`!
    let mut landed = false;
    for _ in 0..80 {
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
        let cc = session
            .booted()
            .sim
            .world()
            .get::<CharacterController2D>(hero)
            .expect("read hero CharacterController2D")
            .expect("hero CharacterController2D");
        if (cc.flags & 1) != 0 {
            landed = true;
            break;
        }
    }
    assert!(landed, "hero should land back on start_ledge");

    // Step 15 grounded ticks, then jump at `t_jump2`, then step 15 ticks (30 ticks total after
    // `t_back`, with `t_jump2` squarely inside `(t_back .. latest)`).
    let mut replay_events: BTreeMap<u64, Vec<(KeyCode, bool)>> = BTreeMap::new();
    for _ in 0..15 {
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
    }
    let t_jump2 = session.booted().sim.tick().expect("pre-jump2 tick");
    replay_events.insert(t_jump2, vec![(KeyCode::Space, true)]);
    replay_events.insert(t_jump2 + 1, vec![(KeyCode::Space, false)]);

    session
        .input_mut()
        .on_key_event(KeyCode::Space, true, false);
    let _ = step_one_live_tick(&mut session, &mut live_hashes);
    session
        .input_mut()
        .on_key_event(KeyCode::Space, false, false);
    for _ in 0..14 {
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
    }

    // 6. Time-Travel & Rollback/Scrub Audio Discipline (Revision 3):
    let audio_stats_before = session.audio().stats();
    assert!(
        audio_stats_before.played_count > 0,
        "expected Luau cmd:emit_audio to trigger real SoundBank voices, got played_count == 0"
    );
    assert_eq!(
        audio_stats_before.missing_sound_count, 0,
        "expected 0 missing SoundBank cues, got {}",
        audio_stats_before.missing_sound_count
    );
    let played_before_scrub = audio_stats_before.played_count;

    let latest = session.booted().sim.tick().expect("latest tick");
    let t_back = latest - 30;
    assert!(
        t_back < t_jump2 && t_jump2 < latest,
        "expected jump2 tick ({t_jump2}) strictly inside rollback window ({t_back}..{latest})"
    );
    let expected_hash_at_latest = live_hashes[&latest];
    let expected_hash_at_back = live_hashes[&t_back];

    // Exercise pause(), step_backward(), step_forward(), and scrub_to(t_back) with bit-exact
    // World::state_hash() parity against original live history!
    let paused_tick = session.pause().expect("pause");
    assert_eq!(paused_tick, latest);
    assert_eq!(session.mode(), PlaybackMode::Paused { view_tick: latest });
    assert_eq!(
        session.scratch_world().state_hash(),
        expected_hash_at_latest,
        "pause() reconstructed state_hash mismatch at tick {latest}"
    );

    let back_one = session.step_backward().expect("step_backward");
    assert_eq!(back_one, latest - 1);
    assert_eq!(
        session.scratch_world().state_hash(),
        live_hashes[&(latest - 1)],
        "step_backward() state_hash mismatch"
    );

    let fwd_one = session.step_forward().expect("step_forward");
    assert_eq!(fwd_one, latest);
    assert_eq!(
        session.scratch_world().state_hash(),
        expected_hash_at_latest,
        "step_forward() state_hash mismatch"
    );

    let scrubbed = session.scrub_to(t_back).expect("scrub_to(t_back)");
    assert_eq!(scrubbed, t_back);
    assert_eq!(
        session.scratch_world().state_hash(),
        expected_hash_at_back,
        "scrub_to({t_back}) bit-exact World::state_hash() mismatch"
    );

    // Branch live control from `t_back` and replay the exact same inputs forward across `t_jump2`
    // up to `latest`: ZERO duplicate Kira voice replay!
    let branched_tick = session.take_control().expect("take_control at t_back");
    assert_eq!(branched_tick, t_back);
    assert_eq!(session.mode(), PlaybackMode::Live);
    assert_eq!(
        session.booted().sim.world().state_hash(),
        expected_hash_at_back
    );

    for pre_tick in t_back..latest {
        if let Some(ops) = replay_events.get(&pre_tick) {
            for &(key, pressed) in ops {
                session.input_mut().on_key_event(key, pressed, false);
            }
        }
        let stepped = session
            .advance_real_time(session.fixed_dt_secs())
            .expect("replay step after take_control");
        assert_eq!(stepped, 1);
    }
    assert_eq!(
        session.booted().sim.world().state_hash(),
        expected_hash_at_latest,
        "replaying identical inputs after take_control must reproduce exact live state_hash"
    );
    assert_eq!(
        session.audio().stats().played_count,
        played_before_scrub,
        "replaying across already-presented ticks ({t_back}..={latest}) must NOT replay duplicate audio voices"
    );

    // Trigger a brand-new sound at a new tick beyond the high-water mark (`latest + 1`) and
    // verify `played_count` increments cleanly!
    session
        .input_mut()
        .on_key_event(KeyCode::Escape, true, false);
    let _ = session
        .advance_real_time(session.fixed_dt_secs())
        .expect("new branched tick after high-water");
    session
        .input_mut()
        .on_key_event(KeyCode::Escape, false, false);
    assert!(
        session.audio().stats().played_count > played_before_scrub,
        "expected a newly triggered sound beyond the scrub window to increment played_count (before={played_before_scrub}, after={})",
        session.audio().stats().played_count
    );
    assert_eq!(session.audio().stats().missing_sound_count, 0);
}

#[test]
fn slice_hd2d_cli_check_and_headless_play_subprocesses() {
    let _serial_guard = HEAVY_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let bin = env!("CARGO_BIN_EXE_tethys");
    let project = slice_hd2d_dir();

    // 1. `tethys check --project <repo_root>/examples/slice-hd2d --json`
    let check_output = Command::new(bin)
        .args(["check", "--project"])
        .arg(&project)
        .arg("--json")
        .output()
        .expect("spawn tethys check");
    assert!(
        check_output.status.success(),
        "tethys check failed (status={:?}):\nstdout:\n{}\nstderr:\n{}",
        check_output.status.code(),
        String::from_utf8_lossy(&check_output.stdout),
        String::from_utf8_lossy(&check_output.stderr),
    );
    let check_json: Value =
        serde_json::from_slice(&check_output.stdout).expect("parse tethys check --json output");
    assert_eq!(
        check_json["ok"].as_bool(),
        Some(true),
        "tethys check JSON ok != true: {check_json}"
    );
    let diags = check_json["diagnostics"]
        .as_array()
        .expect("diagnostics array");
    let err_count = diags
        .iter()
        .filter(|d| d["severity"].as_str() == Some("error"))
        .count();
    let warn_count = diags
        .iter()
        .filter(|d| d["severity"].as_str() == Some("warning"))
        .count();
    assert_eq!(err_count, 0, "expected 0 errors in tethys check: {diags:?}");
    assert_eq!(
        warn_count, 0,
        "expected 0 warnings in tethys check: {diags:?}"
    );

    // 2. `tethys play --project <repo_root>/examples/slice-hd2d --headless --software
    //    --screenshot-out <tmp.png> --overlays set_of_mark,colliders`
    let tmp = TempDirGuard::new("cli_play");
    let screenshot_path = tmp.path().join("slice_hd2d_cli.png");
    let play_output = Command::new(bin)
        .args(["play", "--project"])
        .arg(&project)
        .args(["--headless", "--software", "--screenshot-out"])
        .arg(&screenshot_path)
        .args(["--overlays", "set_of_mark,colliders"])
        .output()
        .expect("spawn tethys play");
    let stdout = String::from_utf8_lossy(&play_output.stdout);
    let stderr = String::from_utf8_lossy(&play_output.stderr);
    assert!(
        play_output.status.success(),
        "tethys play --headless failed (status={:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        play_output.status.code(),
    );

    for contract_name in [
        "01_movement_and_coyote_jump.play.json",
        "02_collect_and_goal.play.json",
        "03_pause_ui_blocks_input.play.json",
    ] {
        let expected_needle = format!("name=\"{contract_name}\" status=PASS");
        assert!(
            stdout.contains(&expected_needle),
            "expected '{expected_needle}' in tethys play output:\n{stdout}"
        );
    }

    let png_bytes = std::fs::read(&screenshot_path).expect("read CLI screenshot PNG");
    assert!(
        png_bytes.len() > 2_000,
        "expected non-trivial CLI screenshot PNG size, got {} bytes",
        png_bytes.len()
    );
    let (_w, _h, distinct_colors) = count_distinct_png_rgb_colors(&png_bytes);
    assert!(
        distinct_colors >= 8,
        "expected non-blank multi-color CLI screenshot PNG, got {distinct_colors} distinct colors"
    );
}

#[test]
fn zero_game_specific_rust_in_engine_crates() {
    let crates_dir = repo_root().join("crates");
    let mut violations: Vec<String> = Vec::new();

    fn scan_src_dir(dir: &Path, root: &Path, violations: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            let ty = entry.file_type().expect("file type");
            if ty.is_dir() {
                scan_src_dir(&path, root, violations);
            } else if ty.is_file() && path.extension().and_then(|e| e.to_str()) == Some("rs") {
                let text = std::fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
                let lower = text.to_ascii_lowercase();
                if lower.contains("slice-hd2d") || lower.contains("slice_hd2d") {
                    let rel = path.strip_prefix(root).unwrap_or(&path);
                    violations.push(rel.display().to_string());
                }
            }
        }
    }

    for entry in std::fs::read_dir(&crates_dir).expect("read crates dir") {
        let entry = entry.expect("crate dir entry");
        let src_dir = entry.path().join("src");
        if src_dir.is_dir() {
            scan_src_dir(&src_dir, &repo_root(), &mut violations);
        }
    }

    assert!(
        violations.is_empty(),
        "found forbidden game-specific 'slice-hd2d'/'slice_hd2d' references in engine crate src/: {violations:?}"
    );
}
