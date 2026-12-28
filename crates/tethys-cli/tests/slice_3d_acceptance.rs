//! Black-box acceptance suite for `examples/slice-3d/` verifying the full agentic MCP
//! dogfooding loop, Lavapipe offscreen rendering, `tethys-player` runtime playback (cooked Zstd
//! KTX2 textures & skinned glTF meshes, Forward+ punctual lights, multi-tick mid-attack pause
//! freeze bit-identity, Top-Down finite camera matrices + `AudioListener` basis + cross-bridge
//! `SceneRenderBridge` == `OffscreenScreenshotEngine` RGBA8 BLAKE3 digest parity, time-travel +
//! rollback audio deduplication), Exit Gate M2 dual-slice CLI `check`/`play` subprocesses, and
//! zero game-specific Rust in engine crates.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use serde_json::{Value, json};
use tethys_argus::RecordedSceneSnapshot;
use tethys_audio::AudioListener;
use tethys_core::StateHash;
use tethys_core::math::{Mat4, Vec3};
use tethys_ecs::EntityId;
use tethys_mcp::screenshot::{ScreenshotRequestData, build_and_validate_render_camera_for_world};
use tethys_mcp::{
    DEFAULT_MAX_RUNS_PER_SESSION, DEFAULT_MAX_SESSIONS, DispatchOutcome, OffscreenScreenshotEngine,
    SessionPool, SharedProjectBase, dispatch_json_rpc_value,
};
use tethys_player::{
    DebugToggles, PlaybackMode, PlayerSession, PlayerSessionConfig, RenderSceneContext,
    SceneRenderBridge,
};
use tethys_render::{
    AdapterPreference, CameraMatrices, DebugView, OffscreenTarget, PresentationExtractor,
    RenderDevice, RenderDeviceConfig, ScreenshotFormat, blake3_rgba8_digest,
};
use tethys_sim::{SkeletalAnimState, Transform3D, WorldProfile, WorldProfileConfig, anim_clip_id};
use winit::keyboard::KeyCode;

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

static TEMP_DIR_NONCE: AtomicU64 = AtomicU64::new(0);
static HEAVY_TEST_MUTEX: Mutex<()> = Mutex::new(());

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let pid = std::process::id();
        let nonce = TEMP_DIR_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("tethys_slice_3d_t4_{prefix}_{pid}_{nonce}"));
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

fn slice_3d_dir() -> PathBuf {
    repo_root().join("examples/slice-3d")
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

fn decode_png_rgba8(png_bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    assert!(
        png_bytes.len() >= PNG_MAGIC.len() && &png_bytes[..8] == PNG_MAGIC,
        "buffer does not start with valid PNG magic bytes"
    );
    let decoder = png::Decoder::new(Cursor::new(png_bytes));
    let mut reader = decoder.read_info().expect("read PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("decode PNG pixels");
    buf.truncate(info.buffer_size());
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for px in buf.chunks_exact(3) {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for px in buf.chunks_exact(2) {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for &g in &buf {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        other => panic!("unexpected PNG color type: {other:?}"),
    };
    (info.width, info.height, rgba)
}

fn count_distinct_png_rgb_colors(png_bytes: &[u8]) -> (u32, u32, usize) {
    let (w, h, rgba) = decode_png_rgba8(png_bytes);
    (w, h, count_distinct_rgba_colors(&rgba))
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

fn mat4_bits(m: &Mat4) -> [u32; 16] {
    m.to_cols_array().map(f32::to_bits)
}

fn assert_mat4_finite(m: &Mat4, label: &str) {
    assert!(
        m.to_cols_array().iter().all(|v| v.is_finite()),
        "{label} contains non-finite element(s): {m:?}"
    );
}

fn assert_vec3_finite(v: Vec3, label: &str) {
    assert!(
        v.is_finite(),
        "{label} contains non-finite component(s): {v:?}"
    );
}

fn assert_camera_matrices_finite(mats: &CameraMatrices, mode_label: &str) {
    assert_mat4_finite(&mats.view, &format!("{mode_label}.view"));
    assert_mat4_finite(&mats.proj, &format!("{mode_label}.proj"));
    assert_mat4_finite(&mats.view_proj, &format!("{mode_label}.view_proj"));
    assert_mat4_finite(&mats.inv_proj, &format!("{mode_label}.inv_proj"));
    assert_mat4_finite(&mats.inv_view_proj, &format!("{mode_label}.inv_view_proj"));
    assert_vec3_finite(mats.forward, &format!("{mode_label}.forward"));
    assert_vec3_finite(mats.right, &format!("{mode_label}.right"));
    assert_vec3_finite(mats.up, &format!("{mode_label}.up"));

    assert!(
        (mats.forward.length() - 1.0).abs() < 1e-3,
        "{mode_label}.forward not unit length: {:?}",
        mats.forward
    );
    assert!(
        (mats.right.length() - 1.0).abs() < 1e-3,
        "{mode_label}.right not unit length: {:?}",
        mats.right
    );
    assert!(
        (mats.up.length() - 1.0).abs() < 1e-3,
        "{mode_label}.up not unit length: {:?}",
        mats.up
    );
}

fn assert_audio_listener_finite_orthonormal(listener: &AudioListener, mode_label: &str) {
    let pos = Vec3::from_array(listener.position);
    let fwd = Vec3::from_array(listener.forward);
    let up = Vec3::from_array(listener.up);

    assert_vec3_finite(pos, &format!("{mode_label}.audio_listener.position"));
    assert_vec3_finite(fwd, &format!("{mode_label}.audio_listener.forward"));
    assert_vec3_finite(up, &format!("{mode_label}.audio_listener.up"));

    assert!(
        (fwd.length() - 1.0).abs() < 1e-3,
        "{mode_label}.audio_listener.forward not unit length: {fwd:?}"
    );
    assert!(
        (up.length() - 1.0).abs() < 1e-3,
        "{mode_label}.audio_listener.up not unit length: {up:?}"
    );
    assert!(
        fwd.dot(up).abs() < 1e-3,
        "{mode_label}.audio_listener forward & up not orthogonal: dot={}",
        fwd.dot(up)
    );
    let right = fwd.cross(up);
    assert!(
        right.is_finite() && (right.length() - 1.0).abs() < 1e-3,
        "{mode_label}.audio_listener right basis degenerate: {right:?}"
    );
}

#[test]
fn slice_3d_mcp_dogfooding_loop_and_lavapipe_screenshot() {
    let _serial_guard = HEAVY_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let tmp = TempDirGuard::new("mcp_loop");
    copy_dir_recursive(&slice_3d_dir(), tmp.path());

    let base = SharedProjectBase::load_from_dir(tmp.path()).expect("load slice-3d base");
    let pool = Arc::new(SessionPool::with_limits(
        base,
        DEFAULT_MAX_SESSIONS,
        DEFAULT_MAX_RUNS_PER_SESSION,
    ));

    let mut req_id = 1_u64;

    // 1. `asset.ingest` re-ingest on `hero.glb` and `arena.glb`: 0 warnings and 100% BLAKE3
    //    cache hit (`cache_hit == true`) on re-ingest.
    let ingest_args = json!({
        "paths": [
            "assets/meshes/hero.glb",
            "assets/meshes/arena.glb"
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
        "re-ingest must hit BLAKE3 cache for both glTF meshes: {ingest_2}"
    );
    for item in ingest_2["ingested"]
        .as_array()
        .expect("second ingested array")
    {
        assert_eq!(
            item["cache_hit"].as_bool(),
            Some(true),
            "expected cache_hit == true on re-ingest for {:?}: {item}",
            item["asset_id"]
        );
        assert!(
            item["warnings"].as_array().expect("warnings").is_empty(),
            "expected 0 warnings on cached re-ingest: {item}"
        );
    }

    // 2. `session.fork` + `critic.check`: ok == true, 0 errors, 0 warnings.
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

    // 3. `critic.play` on ALL 3 contracts: 100% PASS across multi-seed + rollback.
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
        "expected exactly 3 contracts in slice-3d/contracts"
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
            seed_results.len() >= 2,
            "contract '{file_name}' expected >= 2 seeds, got {}",
            seed_results.len()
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

    // 4. Negative dogfooding proof: lower MOVE_SPEED from 5.5 -> 0.5 via `session.fork` +
    //    `script.put` -> `critic.play` on `01_movement_and_doorway` FAILS -> `argus.diagnose_failure`
    //    returns finite non-zero spatial reach delta -> restore 5.5 -> re-run PASSES!
    let (neg_fork, _) = rpc_call_tool(&pool, req_id, "session.fork", json!({}));
    req_id += 1;
    let neg_session_id = neg_fork["session_id"]
        .as_str()
        .expect("neg session_id")
        .to_owned();

    let player_src = std::fs::read_to_string(tmp.path().join("scripts/player_3d.luau"))
        .expect("read player_3d.luau");
    assert!(
        player_src.contains("local MOVE_SPEED: number = 5.5"),
        "expected MOVE_SPEED = 5.5 constant in player_3d.luau"
    );
    let nerfed_src = player_src.replacen(
        "local MOVE_SPEED: number = 5.5",
        "local MOVE_SPEED: number = 0.5",
        1,
    );
    assert_ne!(player_src, nerfed_src);

    let (put_nerfed, _) = rpc_call_tool(
        &pool,
        req_id,
        "script.put",
        json!({
            "session_id": neg_session_id,
            "path": "scripts/player_3d.luau",
            "source": nerfed_src,
        }),
    );
    req_id += 1;
    assert_eq!(put_nerfed["validated"].as_bool(), Some(true));

    let c01_path = contracts_dir.join("01_movement_and_doorway.play.json");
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
        "expected contract 01 to FAIL with MOVE_SPEED = 0.5: {neg_play_out}"
    );
    let failed_ids: Vec<&str> = neg_play_out["failed_assertions"]
        .as_array()
        .expect("failed_assertions")
        .iter()
        .filter_map(|item| item["id"].as_str())
        .collect();
    assert!(
        failed_ids.contains(&"reach_inner_sanctum"),
        "expected 'reach_inner_sanctum' in failed_assertions, got: {failed_ids:?}"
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
            "assertion_id": "reach_inner_sanctum",
        }),
    );
    req_id += 1;
    assert_eq!(
        diag_out["assertion_id"].as_str(),
        Some("reach_inner_sanctum"),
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
        "expected finite non-zero spatial reach delta (missing_h={missing_h}, missing_v={missing_v}): {diag_out}"
    );

    // Restore original MOVE_SPEED = 5.5 and verify contract 01 passes again.
    let (put_restored, _) = rpc_call_tool(
        &pool,
        req_id,
        "script.put",
        json!({
            "session_id": neg_session_id,
            "path": "scripts/player_3d.luau",
            "source": player_src,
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
        "expected contract 01 to PASS after restoring MOVE_SPEED = 5.5: {restored_play_out}"
    );

    // 5. `argus.trace_input` pause proof on contract 03 recorded run: paused `move_forward`
    //    (tick 26) and `attack` (tick 29) are consumed by `PauseModal` at `z_index == 100`.
    let run_id_03 = run_ids
        .get("03_pause_ui_blocks_input.play.json")
        .expect("run_id for contract 03");
    for (tick, action) in [(26_u64, "move_forward"), (29_u64, "attack")] {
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
    //    (`>= 8` distinct RGB colors) and SetOfMark badges covering arena/hero/crystals/beacon.
    let run_id_01 = run_ids
        .get("01_movement_and_doorway.play.json")
        .expect("run_id for contract 01");
    let (shot_out, shot_content) = rpc_call_tool(
        &pool,
        req_id,
        "argus.screenshot",
        json!({
            "session_id": session_id,
            "run_id": run_id_01,
            "tick": 5,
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
    for expected in ["arena", "hero", "crystal_1", "crystal_2", "goal_beacon"] {
        assert!(
            som_entities.contains(expected),
            "expected '{expected}' in SetOfMark table, got: {som_entities:?}"
        );
    }
}

#[test]
fn slice_3d_playable_in_tethys_player_time_travel_skinning_pause_freeze_and_topdown_parity() {
    let _serial_guard = HEAVY_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let project_dir = slice_3d_dir();
    let mut cfg = PlayerSessionConfig::new(&project_dir);
    cfg.prefer_silent_audio = true;
    let mut session = PlayerSession::open(cfg, None).expect("open slice-3d in PlayerSession");

    // 1. Cold boot budget & real cooked GPU mesh/texture uploads + Forward+ punctual lights.
    assert!(
        session.metrics().cold_boot_ms <= 1000.0,
        "expected cold_boot_ms <= 1000.0 ms, got {:.2} ms",
        session.metrics().cold_boot_ms
    );

    let device = RenderDevice::new_offscreen(
        RenderDeviceConfig::default().with_preference(AdapterPreference::SoftwareFallback),
    )
    .expect("offscreen RenderDevice (Lavapipe)");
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
        bridge.cached_mesh_count() >= 4,
        "expected >= 4 cooked GPU meshes uploaded in tethys-player, got {}",
        bridge.cached_mesh_count()
    );
    assert!(
        bridge.cached_texture_count() >= 4,
        "expected >= 4 cooked Zstd KTX2 textures uploaded in tethys-player, got {}",
        bridge.cached_texture_count()
    );
    assert!(
        bridge.last_punctual_light_count() >= 1,
        "expected >= 1 Forward+ punctual light, got {}",
        bridge.last_punctual_light_count()
    );

    let initial_rgba = target
        .readback_rgba8(&device)
        .expect("readback initial RGBA8");
    let distinct_initial = count_distinct_rgba_colors(&initial_rgba);
    assert!(
        distinct_initial >= 8,
        "expected non-blank multi-color initial 3D player frame, found only {distinct_initial} distinct RGB colors"
    );

    let hero = find_entity_by_name(&session, "hero");
    let attack_clip_hash = anim_clip_id("attack");

    let mut live_hashes: BTreeMap<u64, StateHash> = BTreeMap::new();
    live_hashes.insert(0, session.booted().sim.world().state_hash());

    // 2. Multi-Tick Mid-Attack Pause Freeze Proof (Revision 2 Amendment T4.1):
    //    Drive PlayerSession to a non-zero tick (10 ticks), then trigger `attack` (`Space`).
    for _ in 0..10 {
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
    }
    let pre_attack_tick = session.booted().sim.tick().expect("pre-attack tick");
    assert_eq!(pre_attack_tick, 10);

    session
        .input_mut()
        .on_key_event(KeyCode::Space, true, false);
    let transition_tick = step_one_live_tick(&mut session, &mut live_hashes);
    session
        .input_mut()
        .on_key_event(KeyCode::Space, false, false);

    let anim_at_start = session
        .booted()
        .sim
        .world()
        .get::<SkeletalAnimState>(hero)
        .expect("read hero SkeletalAnimState")
        .expect("hero has SkeletalAnimState");
    assert_eq!(
        anim_at_start.clip_hash, attack_clip_hash,
        "expected SkeletalAnimState.clip_hash == anim_clip_id(\"attack\")"
    );
    assert_eq!(
        anim_at_start.flags, 0,
        "expected one-shot attack clip (flags == 0, NOT looping)"
    );
    assert!(
        anim_at_start.start_tick == pre_attack_tick || anim_at_start.start_tick == transition_tick,
        "expected start_tick ({}) anchored at attack transition ({pre_attack_tick} or {transition_tick})",
        anim_at_start.start_tick
    );
    let initial_elapsed = transition_tick.saturating_sub(anim_at_start.start_tick);
    assert!(
        initial_elapsed <= 1,
        "expected attack clip to start at normalized time ~0.0 (elapsed <= 1 tick), got {initial_elapsed}"
    );

    // Advance 5 ticks mid-swing (strictly inside `(0, 24)` attack duration).
    for _ in 0..5 {
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
    }

    // Trigger Escape to open PauseModal at tick `t_pause`.
    session
        .input_mut()
        .on_key_event(KeyCode::Escape, true, false);
    let t_pause = step_one_live_tick(&mut session, &mut live_hashes);
    session
        .input_mut()
        .on_key_event(KeyCode::Escape, false, false);

    // Render at `t_pause` and capture hero position bits + skeletal joint palette bits.
    let _ = session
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
        .expect("render at t_pause");

    let frozen_pos = session
        .booted()
        .sim
        .world()
        .get::<Transform3D>(hero)
        .expect("read hero Transform3D at t_pause")
        .expect("hero Transform3D")
        .pos;
    let anim_at_pause = session
        .booted()
        .sim
        .world()
        .get::<SkeletalAnimState>(hero)
        .expect("read hero SkeletalAnimState at t_pause")
        .expect("hero SkeletalAnimState");
    assert_eq!(anim_at_pause.clip_hash, attack_clip_hash);
    assert_eq!(anim_at_pause.flags, 0);
    let elapsed_at_pause = t_pause.saturating_sub(anim_at_pause.start_tick);
    assert!(
        elapsed_at_pause > 0 && elapsed_at_pause < 24,
        "expected mid-swing elapsed_at_pause strictly in (0, 24), got {elapsed_at_pause}"
    );

    let frozen_palettes: Vec<Mat4> = bridge.last_joint_palettes().to_vec();
    assert!(
        !frozen_palettes.is_empty(),
        "expected non-empty joint_palettes from SceneRenderBridge"
    );
    assert!(
        frozen_palettes
            .iter()
            .any(|m| !m.abs_diff_eq(Mat4::IDENTITY, 1e-3)),
        "expected non-identity joint_palettes during mid-swing attack at t_pause={t_pause}"
    );

    // Step 10 consecutive paused ticks (`t_pause + 1 ..= t_pause + 10`) while injecting movement +
    // attack inputs.
    for paused_step in 0..10_u32 {
        match paused_step {
            0 => session.input_mut().on_key_event(KeyCode::KeyW, true, false),
            2 => session.input_mut().on_key_event(KeyCode::KeyD, true, false),
            3 => session
                .input_mut()
                .on_key_event(KeyCode::Space, true, false),
            5 => session
                .input_mut()
                .on_key_event(KeyCode::Space, false, false),
            6 => session.input_mut().on_key_event(KeyCode::KeyJ, true, false),
            8 => session
                .input_mut()
                .on_key_event(KeyCode::KeyJ, false, false),
            9 => {
                session
                    .input_mut()
                    .on_key_event(KeyCode::KeyW, false, false);
                session
                    .input_mut()
                    .on_key_event(KeyCode::KeyD, false, false);
            }
            _ => {}
        }
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
    }

    let t_paused_end = session.booted().sim.tick().expect("t_paused_end tick");
    assert_eq!(t_paused_end, t_pause + 10);

    let _ = session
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
        .expect("render at t_pause + 10");

    let pos_after_10_paused = session
        .booted()
        .sim
        .world()
        .get::<Transform3D>(hero)
        .expect("read hero Transform3D at t_pause + 10")
        .expect("hero Transform3D")
        .pos;
    assert_eq!(
        pos_after_10_paused.map(f32::to_bits),
        frozen_pos.map(f32::to_bits),
        "hero Transform3D.pos drifted across 10 paused ticks"
    );

    let palettes_after_10_paused = bridge.last_joint_palettes();
    assert_eq!(
        palettes_after_10_paused.len(),
        frozen_palettes.len(),
        "joint palette count changed while paused"
    );
    for (idx, (got, expected)) in palettes_after_10_paused
        .iter()
        .zip(frozen_palettes.iter())
        .enumerate()
    {
        assert_eq!(
            mat4_bits(got),
            mat4_bits(expected),
            "joint palette[{idx}] drifted across 10 paused ticks (t_pause={t_pause}, t_paused_end={t_paused_end})"
        );
    }

    // Unpause (`Escape`) and step to `t_pause + 11` (first unpaused tick): verify elapsed ticks
    // advance by exactly +1 (resuming from frame `t_pause + 1` rather than jumping ahead 11 ticks!)
    // and joint palettes cleanly advance past the paused pose.
    session
        .input_mut()
        .on_key_event(KeyCode::Escape, true, false);
    let t_unpause = step_one_live_tick(&mut session, &mut live_hashes);
    session
        .input_mut()
        .on_key_event(KeyCode::Escape, false, false);
    assert_eq!(t_unpause, t_pause + 11);

    let anim_after_unpause = session
        .booted()
        .sim
        .world()
        .get::<SkeletalAnimState>(hero)
        .expect("read hero SkeletalAnimState after unpause")
        .expect("hero SkeletalAnimState");
    assert_eq!(
        anim_after_unpause.clip_hash, attack_clip_hash,
        "attack clip must still be active on first unpaused tick"
    );
    assert_eq!(anim_after_unpause.flags, 0);
    let elapsed_after_unpause = t_unpause.saturating_sub(anim_after_unpause.start_tick);
    assert_eq!(
        elapsed_after_unpause,
        elapsed_at_pause + 1,
        "expected SkeletalAnimState elapsed on first unpaused tick ({t_unpause}) to be elapsed_at_pause + 1 ({}), got {elapsed_after_unpause}",
        elapsed_at_pause + 1
    );

    let _ = session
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
        .expect("render at t_pause + 11");
    let palettes_after_unpause = bridge.last_joint_palettes();
    assert_eq!(palettes_after_unpause.len(), frozen_palettes.len());
    let pose_advanced = palettes_after_unpause
        .iter()
        .zip(frozen_palettes.iter())
        .any(|(a, b)| mat4_bits(a) != mat4_bits(b));
    assert!(
        pose_advanced,
        "expected skeletal joint_palettes to advance past the paused pose after unpause"
    );

    // 3. Top-Down Finite Matrix, `AudioListener` Basis & Cross-Bridge Digest Parity Proof
    //    (Revision 2 Amendment T4.2):
    //    First verify TPS mode (`mode == 0`) matrices + AudioListener.
    let tps_cam = bridge
        .last_resolved_camera()
        .expect("SceneRenderBridge must record last_resolved_camera in TPS mode");
    let tps_mats = tps_cam
        .compute_camera_matrices([width, height], WorldProfile::Full3D)
        .expect("TPS compute_camera_matrices");
    assert_camera_matrices_finite(&tps_mats, "TPS");
    let tps_listener = session.resolved_audio_listener();
    assert_audio_listener_finite_orthonormal(&tps_listener, "TPS");

    // Toggle `camera_toggle` (`KeyCode::KeyC`) to switch from TPS (`mode == 0`) to Top-Down (`mode == 1`).
    session.input_mut().on_key_event(KeyCode::KeyC, true, false);
    let topdown_tick = step_one_live_tick(&mut session, &mut live_hashes);
    session
        .input_mut()
        .on_key_event(KeyCode::KeyC, false, false);

    let _ = session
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
        .expect("render Top-Down frame");

    let topdown_cam = bridge
        .last_resolved_camera()
        .expect("SceneRenderBridge must record last_resolved_camera in Top-Down mode");
    assert!(
        topdown_cam.up[2] < -0.5,
        "expected Top-Down camera up.z < -0.5 after KeyC toggle, got {:?}",
        topdown_cam.up
    );
    let topdown_mats = topdown_cam
        .compute_camera_matrices([width, height], WorldProfile::Full3D)
        .expect("Top-Down compute_camera_matrices");
    assert_camera_matrices_finite(&topdown_mats, "Top-Down");
    let topdown_listener = session.resolved_audio_listener();
    assert_audio_listener_finite_orthonormal(&topdown_listener, "Top-Down");

    // Cross-Bridge Digest Parity: render the exact Top-Down world snapshot (overlays = empty,
    // DebugView::Final, 640x360) through BOTH `SceneRenderBridge` AND `OffscreenScreenshotEngine`
    // on Lavapipe and assert bit-identical RGBA8 BLAKE3 digests!
    let mut mcp_world = session
        .booted()
        .build_scratch_world(session.active_workspace())
        .expect("build scratch world for Top-Down parity");
    let topdown_kf = session
        .booted()
        .sim
        .world()
        .capture_keyframe(topdown_tick)
        .expect("capture Top-Down keyframe");
    mcp_world
        .restore_keyframe(&topdown_kf)
        .expect("restore Top-Down keyframe");

    let parity_scene_ctx = RenderSceneContext {
        camera_spec: session.scene_camera(),
        environment: session.scene_environment(),
        world_profile: session.world_profile(),
        physics_plane: session.physics_plane(),
        entity_assets: session.entity_assets(),
        geometry: session.scene_geometry(),
        catalog: session.asset_catalog(),
        ui_tree: None,
        scale_factor: 1.0,
        nav_world: None,
        nav_runtime: None,
    };
    let mut parity_extractor = PresentationExtractor::new();
    let parity_toggles = DebugToggles::default();
    let _ = bridge
        .render_world_to_target(
            &device,
            &mcp_world,
            &parity_scene_ctx,
            &mut parity_extractor,
            topdown_tick,
            1.0,
            &parity_toggles,
            target.texture(),
            target.view(),
            width,
            height,
            format,
        )
        .expect("SceneRenderBridge Top-Down parity render");
    let bridge_rgba = target
        .readback_rgba8(&device)
        .expect("readback SceneRenderBridge Top-Down RGBA8");
    let bridge_digest = blake3_rgba8_digest(&bridge_rgba);

    let mcp_camera = build_and_validate_render_camera_for_world(
        &mcp_world,
        session.scene_camera(),
        None,
        [width, height],
        session.world_profile(),
    )
    .expect("build_and_validate_render_camera_for_world");
    let snapshot = RecordedSceneSnapshot {
        camera: session.scene_camera().clone(),
        environment: session.scene_environment().clone(),
        world_profile: WorldProfileConfig::full_3d(),
        entity_assets: session.entity_assets().clone(),
        ui_document: None,
    };
    let req = ScreenshotRequestData {
        tick: topdown_tick,
        scene: "scenes/arena/scene.json".to_owned(),
        world: mcp_world,
        scene_snapshot: snapshot,
        geometry: session.scene_geometry().clone(),
        catalog: Arc::new(session.asset_catalog().clone()),
        camera: mcp_camera,
        width,
        height,
        overlays: BTreeSet::new(),
        debug_view: DebugView::Final,
        format: ScreenshotFormat::Png,
        temporal_prefix: Vec::new(),
        upscaler_mode: tethys_render::TemporalUpscalerMode::Passthrough,
        nav_world: None,
        bot_path: Vec::new(),
    };
    let mut screenshot_engine = OffscreenScreenshotEngine::new_with_preference(
        width,
        height,
        AdapterPreference::SoftwareFallback,
    )
    .expect("OffscreenScreenshotEngine (Lavapipe)");
    let capture = screenshot_engine
        .capture_screenshot(&req)
        .expect("OffscreenScreenshotEngine Top-Down capture");
    let (_cap_w, _cap_h, mcp_rgba) = decode_png_rgba8(&capture.encoded_bytes);
    let mcp_digest = blake3_rgba8_digest(&mcp_rgba);

    assert_eq!(
        bridge_digest, mcp_digest,
        "SceneRenderBridge and OffscreenScreenshotEngine MUST produce bit-identical Top-Down RGBA8 BLAKE3 digests!"
    );

    // 4. Time-Travel & Rollback/Scrub Audio Discipline:
    //    Let the previous attack finish, then trigger a clean second attack strictly inside the
    //    last 30 ticks `[latest - 30 ..= latest]` so `attack.wav` sits inside the rollback window.
    for _ in 0..25 {
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
    }

    let mut replay_events: BTreeMap<u64, Vec<(KeyCode, bool)>> = BTreeMap::new();
    for _ in 0..10 {
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
    }
    let t_attack2 = session.booted().sim.tick().expect("pre-attack2 tick");
    replay_events.insert(t_attack2, vec![(KeyCode::Space, true)]);
    replay_events.insert(t_attack2 + 1, vec![(KeyCode::Space, false)]);

    session
        .input_mut()
        .on_key_event(KeyCode::Space, true, false);
    let _ = step_one_live_tick(&mut session, &mut live_hashes);
    session
        .input_mut()
        .on_key_event(KeyCode::Space, false, false);
    for _ in 0..19 {
        let _ = step_one_live_tick(&mut session, &mut live_hashes);
    }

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
        t_back < t_attack2 && t_attack2 < latest,
        "expected attack2 tick ({t_attack2}) strictly inside rollback window ({t_back}..{latest})"
    );
    let expected_hash_at_latest = live_hashes[&latest];
    let expected_hash_at_back = live_hashes[&t_back];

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

    // Trigger a brand-new sound beyond the high-water mark (`latest + 1`) and verify `played_count`
    // increments cleanly.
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

fn run_cli_slice_verification(
    bin: &str,
    project: &Path,
    require_zero_warnings: bool,
    expected_contracts: &[&str],
    screenshot_path: &Path,
) {
    let check_output = Command::new(bin)
        .args(["check", "--project"])
        .arg(project)
        .arg("--json")
        .output()
        .expect("spawn tethys check");
    assert!(
        check_output.status.success(),
        "tethys check failed for {} (status={:?}):\nstdout:\n{}\nstderr:\n{}",
        project.display(),
        check_output.status.code(),
        String::from_utf8_lossy(&check_output.stdout),
        String::from_utf8_lossy(&check_output.stderr),
    );
    let check_json: Value =
        serde_json::from_slice(&check_output.stdout).expect("parse tethys check --json output");
    assert_eq!(
        check_json["ok"].as_bool(),
        Some(true),
        "tethys check JSON ok != true for {}: {check_json}",
        project.display()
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
    assert_eq!(
        err_count,
        0,
        "expected 0 errors in tethys check for {}: {diags:?}",
        project.display()
    );
    if require_zero_warnings {
        assert_eq!(
            warn_count,
            0,
            "expected 0 warnings in tethys check for {}: {diags:?}",
            project.display()
        );
    }

    let play_output = Command::new(bin)
        .args(["play", "--project"])
        .arg(project)
        .args(["--headless", "--software", "--screenshot-out"])
        .arg(screenshot_path)
        .args(["--overlays", "set_of_mark,colliders"])
        .output()
        .expect("spawn tethys play");
    let stdout = String::from_utf8_lossy(&play_output.stdout);
    let stderr = String::from_utf8_lossy(&play_output.stderr);
    assert!(
        play_output.status.success(),
        "tethys play --headless failed for {} (status={:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        project.display(),
        play_output.status.code(),
    );

    for contract_name in expected_contracts {
        let expected_needle = format!("name=\"{contract_name}\" status=PASS");
        assert!(
            stdout.contains(&expected_needle),
            "expected '{expected_needle}' in tethys play output for {}:\n{stdout}",
            project.display()
        );
    }

    let png_bytes = std::fs::read(screenshot_path).expect("read CLI screenshot PNG");
    assert!(
        png_bytes.len() > 2_000,
        "expected non-trivial CLI screenshot PNG size for {}, got {} bytes",
        project.display(),
        png_bytes.len()
    );
    let (_w, _h, distinct_colors) = count_distinct_png_rgb_colors(&png_bytes);
    assert!(
        distinct_colors >= 8,
        "expected non-blank multi-color CLI screenshot PNG for {}, got {distinct_colors} distinct colors",
        project.display()
    );
}

#[test]
fn exit_gate_m2_cli_check_and_headless_play_both_slices() {
    let _serial_guard = HEAVY_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let bin = env!("CARGO_BIN_EXE_tethys");
    let tmp = TempDirGuard::new("exit_gate_m2");

    // 1. Verify `examples/slice-hd2d`
    run_cli_slice_verification(
        bin,
        &slice_hd2d_dir(),
        false,
        &[
            "01_movement_and_coyote_jump.play.json",
            "02_collect_and_goal.play.json",
            "03_pause_ui_blocks_input.play.json",
        ],
        &tmp.path().join("slice_hd2d_m2.png"),
    );

    // 2. Verify `examples/slice-3d`
    run_cli_slice_verification(
        bin,
        &slice_3d_dir(),
        true,
        &[
            "01_movement_and_doorway.play.json",
            "02_attack_crystals_and_goal.play.json",
            "03_pause_ui_blocks_input.play.json",
        ],
        &tmp.path().join("slice_3d_m2.png"),
    );
}

#[test]
fn zero_game_specific_rust_in_engine_crates_slice_3d() {
    let crates_dir = repo_root().join("crates");
    let mut violations: Vec<String> = Vec::new();

    const FORBIDDEN_EVERYWHERE: &[&str] = &[
        "slice-3d",
        "slice_3d",
        "crystal_1",
        "crystal_2",
        "arena_combat_and_goal",
        "camera_follow",
        "player_3d",
    ];
    const FORBIDDEN_PROD: &[&str] = &["goal_beacon"];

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
                let prod_lower = lower
                    .split("\n#[cfg(test)]\nmod tests")
                    .next()
                    .unwrap_or(&lower);
                let rel = path.strip_prefix(root).unwrap_or(&path);

                for needle in FORBIDDEN_EVERYWHERE {
                    if lower.contains(needle) {
                        violations.push(format!("{}: contains '{needle}'", rel.display()));
                    }
                }
                for needle in FORBIDDEN_PROD {
                    if prod_lower.contains(needle) {
                        violations.push(format!(
                            "{}: production code contains '{needle}'",
                            rel.display()
                        ));
                    }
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
        "found forbidden game-specific slice-3d references in engine crate src/: {violations:?}"
    );
}
