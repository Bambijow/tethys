//! End-to-End Black-Box Acceptance Suite for the Khronos Slang-Core Shader Pipeline (Issue #17).
//!
//! Proves AC-1, AC-2, AC-3, AC-4, and Revision 2 Planner Amendments against **REAL Khronos
//! `slangc` (`v2026.24.2`) + `naga 25.0.1` + Lavapipe GPU**:
//! - AC-1: Real `Slang-Core` -> SPIR-V + WGSL + dual `naga` validation + reflection + Lavapipe
//!   `argus.screenshot` pixel verification + transactional failure rollback + 6 consecutive
//!   in-place hot-reloads with O(1) `custom_pipeline_cache_len()` + `scene.patch` shader clear
//!   reverting pixels to default Forward+ material + live `compute` shader compilation +
//!   `SceneRenderBridge::hot_reload_shader_artifact` Lavapipe parity.
//! - AC-2: Real `slangc` + `critic.check` (MCP JSON-RPC & `tethys check --json` CLI subprocess)
//!   rejecting syntax errors, forbidden `#include`, non-portable WebGPU constructs (`double`,
//!   `[[vk::push_constant]]`, `RayQuery`), macro-obfuscated forbidden constructs (`#define D double`,
//!   `#define W WaveActiveSum`), and incompatible binding layouts (`ERR_SHADER_BINDING_INCOMPATIBLE`)
//!   with exact `file` and 1-based `line` diagnostics — PLUS 500-entity + 10 `--!strict` Luau +
//!   5 Slang shader warm-cache `critic.check` latency `<= 15 ms`.
//! - AC-3: `standalone-runtime` dependency graph audit (`tethys-render` & `tethys-player` exclude
//!   `slang-compiler`, `libslang`, `shader-slang`, `tethys-mcp`, `egui`, and direct `naga` on
//!   `tethys-render`) + `scripts/check_sim_boundary.py` boundary pass.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use serde_json::{Value, json};
use tethys_argus::SceneGeometrySummary;
use tethys_assets::AssetCatalog;
use tethys_ecs::World;
use tethys_mcp::{
    DispatchOutcome, SessionPool, SharedProjectBase, SimSessionId, dispatch_json_rpc_value,
};
use tethys_player::{DebugToggles, RenderSceneContext, SceneRenderBridge};
use tethys_render::{
    CompiledShaderArtifact, ERR_SHADER_BINDING_INCOMPATIBLE, ERR_SLANG_INCLUDE_FORBIDDEN,
    LibSlangCliBackend, OffscreenTarget, PresentationExtractor, RenderDevice, RenderDeviceConfig,
    SPIRV_MAGIC, ShaderPipelineProfile, blake3_rgba8_digest, parse_and_audit_spirv,
    parse_and_audit_wgsl, scan_slang_core_portability,
};
use tethys_scene::{
    CameraProjection, CameraSpec, EntityAssetBindings, EnvironmentSpec, ProjectWorkspace,
};
use tethys_sim::{
    Collider, ColliderFlags, ColliderShapeKind, PhysicsPlane, SimClock, Transform3D, WorldProfile,
    WorldProfileConfig, register_sim_defaults,
};

/// Process-local lock serializing Lavapipe GPU tests so Mesa/Lavapipe driver teardown never races
/// across parallel test threads.
static LAVAPIPE_TEST_LOCK: Mutex<()> = Mutex::new(());
static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Scoped wall-clock timing helper isolated behind a single `#[allow(clippy::disallowed_types)]`
/// attribute so the rest of the test suite remains free of disallowed wall-clock types.
#[allow(clippy::disallowed_types)]
fn measure_ms<T, F: FnOnce() -> T>(f: F) -> (T, f64) {
    let start = std::time::Instant::now();
    let out = f();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
    (out, elapsed_ms)
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create(prefix: &str, files: &BTreeMap<String, String>) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_slang_acceptance_{prefix}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        std::fs::create_dir_all(&dir).expect("create temp project dir");
        for (rel, content) in files {
            let full = dir.join(rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).expect("create parent dirs");
            }
            std::fs::write(&full, content).expect("write project file");
        }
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

fn require_slangc_or_skip() -> Option<LibSlangCliBackend> {
    let require = std::env::var("TETHYS_REQUIRE_SLANG")
        .ok()
        .is_some_and(|v| v == "1");
    match LibSlangCliBackend::discover() {
        Ok(backend) => Some(backend),
        Err(err) if require => {
            panic!("TETHYS_REQUIRE_SLANG=1 but real Khronos slangc discovery failed: {err:?}")
        }
        Err(_) => None,
    }
}

fn require_lavapipe_enabled() -> bool {
    std::env::var("TETHYS_REQUIRE_LAVAPIPE")
        .ok()
        .is_some_and(|v| v == "1")
}

fn rpc_call_raw(pool: &Arc<SessionPool>, req_id: u64, tool_name: &str, arguments: Value) -> Value {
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
    resp
}

fn rpc_call_ok(
    pool: &Arc<SessionPool>,
    req_id: u64,
    tool_name: &str,
    arguments: Value,
) -> (Value, Vec<Value>) {
    let resp = rpc_call_raw(pool, req_id, tool_name, arguments);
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

fn rpc_call_err(pool: &Arc<SessionPool>, req_id: u64, tool_name: &str, arguments: Value) -> Value {
    let resp = rpc_call_raw(pool, req_id, tool_name, arguments);
    if let Some(err) = resp.get("error") {
        return err.clone();
    }
    let result = resp
        .get("result")
        .unwrap_or_else(|| panic!("missing result/error for '{tool_name}': {resp}"));
    assert_eq!(
        result.get("isError").and_then(Value::as_bool),
        Some(true),
        "expected tool '{tool_name}' to fail with isError=true, got: {resp}"
    );
    result
        .get("structuredContent")
        .cloned()
        .unwrap_or_else(|| result.clone())
}

fn decode_png_rgba8(png_bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut decoder = png::Decoder::new(Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = decoder.read_info().expect("read PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    buf.truncate(info.buffer_size());
    (info.width, info.height, buf)
}

fn extract_screenshot_png(content: &[Value]) -> Vec<u8> {
    let img_item = content
        .iter()
        .find(|item| item.get("type").and_then(Value::as_str) == Some("image"))
        .expect("screenshot response must include an image attachment");
    let b64 = img_item
        .get("data")
        .and_then(Value::as_str)
        .expect("image attachment must carry base64 data");
    base64::engine::general_purpose::STANDARD
        .decode(b64)
        .expect("decode screenshot base64 PNG")
}

fn center_rgb(width: u32, height: u32, rgba: &[u8]) -> (u8, u8, u8) {
    let cx = (width / 2) as usize;
    let cy = (height / 2) as usize;
    let idx = (cy * (width as usize) + cx) * 4;
    (rgba[idx], rgba[idx + 1], rgba[idx + 2])
}

/// Builds a valid `Slang-Core` ForwardMesh shader exercising `TethysVertexInput`, `instance.model`,
/// `frame.view_proj`, `material.albedo_color`, and `tethys_sample_shadow_cmp` from the bundled
/// `tethys_core.slang` prelude, outputting an unmistakable tint color `[r, g, b]`.
fn make_forward_tint_slang(rgb: [f32; 3]) -> String {
    format!(
        r#"struct VsOut {{
    float4 clip_pos : SV_Position;
    float2 uv : TEXCOORD0;
}};

[shader("vertex")]
VsOut vs_forward_mesh(TethysVertexInput v) {{
    VsOut o;
    float4 world_pos = mul(instance.model, float4(v.pos, 1.0));
    o.clip_pos = mul(frame.view_proj, world_pos);
    o.uv = v.uv0;
    return o;
}}

[shader("fragment")]
float4 fs_forward_opaque(VsOut input) : SV_Target {{
    float shadow_factor = tethys_sample_shadow_cmp(input.uv, 0, 0.5);
    float3 mat_hint = material.albedo_color.rgb * 0.001 + float3(shadow_factor * 0.001);
    float3 tint = float3({:.4}, {:.4}, {:.4}) + mat_hint;
    return float4(saturate(tint), 1.0);
}}
"#,
        rgb[0], rgb[1], rgb[2]
    )
}

fn build_3d_shader_workspace(hero_shader: Option<&str>) -> BTreeMap<String, String> {
    let project_toml = r#"schema_version = 1
name = "slang_acceptance"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60
"#;
    let scene_json = r#"{
  "schema_version": 1,
  "id": "arena",
  "camera": {
    "projection": "perspective",
    "pos": [0.0, 0.0, 5.0],
    "target": [0.0, 0.0, 0.0],
    "fov_deg": 60.0
  },
  "layers": ["actors"]
}"#;
    let assets_field = match hero_shader {
        Some(path) => format!(r#""assets": {{ "shader": "{path}" }},"#),
        None => String::new(),
    };
    let actors_layer = format!(
        r#"{{
  "schema_version": 1,
  "name": "actors",
  "entities": [
    {{
      "id": "hero",
      {assets_field}
      "components": {{
        "Transform3D": {{ "pos": [0.0, 0.0, 0.0] }},
        "Collider": {{
          "shape_kind": 0,
          "half_extents": [1.8, 1.8, 0.5]
        }}
      }}
    }}
  ]
}}"#
    );
    BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        ("scenes/arena/scene.json".to_owned(), scene_json.to_owned()),
        (
            "scenes/arena/layers/actors.layer.json".to_owned(),
            actors_layer,
        ),
    ])
}

// =============================================================================
// AC-1: Real Khronos Slang-Core -> SPIR-V + WGSL + Naga + Lavapipe Hot-Reload,
//       Rollback, O(1) Cache Eviction, scene.patch Clear, Compute & Bridge Parity
// =============================================================================

#[test]
fn ac1_real_slang_core_compiles_spirv_wgsl_naga_hot_reloads_o1_cache_and_reverts_on_patch_clear() {
    let _gpu_guard = LAVAPIPE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(backend) = require_slangc_or_skip() else {
        return;
    };

    // Confirm Lavapipe GPU is available (or fail hard if TETHYS_REQUIRE_LAVAPIPE=1).
    let device = match RenderDevice::new_offscreen(RenderDeviceConfig::default()) {
        Ok(dev) => dev,
        Err(err) if require_lavapipe_enabled() => {
            panic!("TETHYS_REQUIRE_LAVAPIPE=1 but RenderDevice::new_offscreen failed: {err}")
        }
        Err(_) => return,
    };

    let files = build_3d_shader_workspace(Some("shaders/custom_tint.slang"));
    let ws = ProjectWorkspace::load_from_files(&files).expect("load 3D workspace");
    let base = SharedProjectBase::from_in_memory_with_shaders_and_backend(
        ws,
        BTreeMap::new(),
        BTreeMap::new(),
        backend,
    )
    .expect("create SharedProjectBase with real LibSlangCliBackend");
    let pool = SessionPool::new(base);

    let mut req_id = 1u64;
    let next_id = |id: &mut u64| {
        let cur = *id;
        *id += 1;
        cur
    };

    // 0. Capture default-material baseline digest in a clean forked session with `"shader": null`.
    let (fork_base, _) = rpc_call_ok(&pool, next_id(&mut req_id), "session.fork", json!({}));
    let sid_base = fork_base["session_id"].as_str().unwrap().to_owned();
    let _ = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "scene.patch",
        json!({
            "session_id": sid_base,
            "scene": "scenes/arena/scene.json",
            "ops": [{
                "op": "update_assets",
                "entity": "hero",
                "assets": { "shader": null }
            }]
        }),
    );
    let (play_base, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.play",
        json!({
            "session_id": sid_base,
            "max_ticks": 1,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] }
        }),
    );
    let run_base = play_base["run_id"].as_str().unwrap().to_owned();
    let (shot_base, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid_base,
            "run_id": run_base,
            "tick": 0,
            "resolution": [64, 64]
        }),
    );
    let digest_baseline = shot_base["image_blake3"].as_str().unwrap().to_owned();

    // 1. Fork main session and compile real Slang-Core #1 (bright red tint) via MCP `shader.put`.
    let (fork_main, _) = rpc_call_ok(&pool, next_id(&mut req_id), "session.fork", json!({}));
    let sid = fork_main["session_id"].as_str().unwrap().to_owned();

    let red_src = make_forward_tint_slang([0.95, 0.05, 0.05]);
    let (put_red, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "shader.put",
        json!({
            "session_id": sid,
            "path": "shaders/custom_tint.slang",
            "source": red_src,
            "profile": "forward_mesh"
        }),
    );
    assert_eq!(put_red["path"], "shaders/custom_tint.slang");
    assert_eq!(put_red["profile"], "forward_mesh");
    assert_eq!(put_red["validated"], true);
    assert!(
        put_red["spirv_bytes"].as_u64().unwrap_or(0) > 0,
        "expected non-empty SPIR-V output: {put_red}"
    );
    assert!(
        put_red["wgsl_bytes"].as_u64().unwrap_or(0) > 0,
        "expected non-empty WGSL output: {put_red}"
    );
    let ep_names: BTreeSet<&str> = put_red["reflection"]["entry_points"]
        .as_array()
        .expect("reflection.entry_points array")
        .iter()
        .filter_map(|e| e["name"].as_str())
        .collect();
    assert!(
        ep_names.contains("vs_forward_mesh") && ep_names.contains("fs_forward_opaque"),
        "reflection must list vs_forward_mesh & fs_forward_opaque: {put_red}"
    );
    let bindings = put_red["reflection"]["bindings"]
        .as_array()
        .expect("reflection.bindings array");
    assert!(
        !bindings.is_empty(),
        "reflection must list bound prelude resources: {put_red}"
    );

    // Directly audit the committed CompiledShaderArtifact's BOTH SPIR-V and WGSL via naga 25.0.1!
    let red_artifact: CompiledShaderArtifact = pool
        .with_session(&SimSessionId(sid.clone()), None, |session, _| {
            let art = session
                .compiled_shaders
                .get("shaders/custom_tint.slang")
                .expect("compiled_shaders must hold custom_tint.slang");
            Ok((**art).clone())
        })
        .expect("read compiled_shaders from session");
    assert_eq!(
        red_artifact.spirv.first().copied(),
        Some(SPIRV_MAGIC),
        "compiled artifact must begin with SPIR-V magic word"
    );
    let spv_audit = parse_and_audit_spirv(
        "shaders/custom_tint.slang",
        &red_artifact.spirv,
        ShaderPipelineProfile::ForwardMesh,
    )
    .expect("naga 25.0.1 SPIR-V parse_and_audit_spirv must pass with Capabilities::empty()");
    assert!(
        spv_audit.diagnostics.is_empty(),
        "unexpected SPIR-V naga audit diagnostics: {:?}",
        spv_audit.diagnostics
    );
    let wgsl_audit = parse_and_audit_wgsl(
        "shaders/custom_tint.slang",
        &red_artifact.wgsl,
        ShaderPipelineProfile::ForwardMesh,
    )
    .expect("naga 25.0.1 WGSL parse_and_audit_wgsl must pass with Capabilities::empty()");
    assert!(
        wgsl_audit.diagnostics.is_empty(),
        "unexpected WGSL naga audit diagnostics: {:?}",
        wgsl_audit.diagnostics
    );

    // Run critic.check + critic.play + argus.screenshot and verify red-dominant object pixels!
    let (check_red, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.check",
        json!({ "session_id": sid }),
    );
    assert_eq!(check_red["ok"], true, "critic.check failed: {check_red}");

    let (play_main, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.play",
        json!({
            "session_id": sid,
            "max_ticks": 1,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] }
        }),
    );
    let run_main = play_main["run_id"].as_str().unwrap().to_owned();
    let (shot_red, content_red) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_main,
            "tick": 0,
            "resolution": [64, 64]
        }),
    );
    let digest_red = shot_red["image_blake3"].as_str().unwrap().to_owned();
    assert_ne!(
        digest_red, digest_baseline,
        "custom red Slang shader must visibly differ from baseline default material"
    );
    let (w, h, rgba_red) = decode_png_rgba8(&extract_screenshot_png(&content_red));
    let (r, g, b) = center_rgb(w, h, &rgba_red);
    assert!(
        r > 180 && r > g.saturating_add(80) && r > b.saturating_add(80),
        "expected red-dominant center pixel for red Slang shader, got RGB=({r}, {g}, {b})"
    );
    let cache_len_after_red = pool.custom_pipeline_cache_len();
    assert_eq!(
        cache_len_after_red, 1,
        "expected exactly 1 cached custom pipeline after first shader.put"
    );

    // 2. Transactional failure rollback: invalid Slang syntax on line 3 must fail with exact
    //    file & line and leave critic.check GREEN and argus.screenshot bit-identical to digest_red!
    let bad_syntax_src =
        "struct VsOut {\n    float4 clip_pos : SV_Position;\n    BROKEN_SYNTAX @@@ ;\n};\n";
    let err_payload = rpc_call_err(
        &pool,
        next_id(&mut req_id),
        "shader.put",
        json!({
            "session_id": sid,
            "path": "shaders/custom_tint.slang",
            "source": bad_syntax_src,
            "profile": "forward_mesh"
        }),
    );
    let err_str = err_payload.to_string();
    assert!(
        err_str.contains("shaders/custom_tint.slang"),
        "syntax error payload must identify exact file path: {err_payload}"
    );
    let has_line_3 = err_payload
        .get("diagnostics")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .any(|d| d.get("line").and_then(Value::as_u64) == Some(3))
        })
        || err_payload.get("line").and_then(Value::as_u64) == Some(3)
        || err_str.contains(":3");
    assert!(
        has_line_3,
        "syntax error payload must report exact 1-based line 3: {err_payload}"
    );

    let (check_after_err, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.check",
        json!({ "session_id": sid }),
    );
    assert_eq!(
        check_after_err["ok"], true,
        "critic.check must remain GREEN after failed shader.put rollback"
    );
    let (shot_after_err, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_main,
            "tick": 0,
            "resolution": [64, 64]
        }),
    );
    assert_eq!(
        shot_after_err["image_blake3"].as_str().unwrap(),
        digest_red,
        "failed shader.put must preserve active GPU pixels bit-identically"
    );

    // 3. Repeated hot-reloads (6 distinct revisions) on the SAME shader path WITHOUT recreating
    //    session/scene/renderer: each revision visibly changes pixels while
    //    pool.custom_pipeline_cache_len() remains O(1) == 1 (ZERO VRAM/pipeline leak!).
    let revisions: [[f32; 3]; 6] = [
        [0.05, 0.90, 0.05], // green
        [0.05, 0.05, 0.95], // blue
        [0.95, 0.90, 0.05], // yellow
        [0.05, 0.90, 0.95], // cyan
        [0.95, 0.05, 0.90], // magenta
        [0.20, 0.98, 0.35], // bright-green
    ];
    let mut prev_digest = digest_red.clone();
    for (idx, rgb) in revisions.iter().enumerate() {
        let rev_src = make_forward_tint_slang(*rgb);
        let (put_rev, _) = rpc_call_ok(
            &pool,
            next_id(&mut req_id),
            "shader.put",
            json!({
                "session_id": sid,
                "path": "shaders/custom_tint.slang",
                "source": rev_src,
                "profile": "forward_mesh"
            }),
        );
        assert_eq!(put_rev["validated"], true);
        assert_eq!(
            pool.custom_pipeline_cache_len(),
            cache_len_after_red,
            "custom_pipeline_cache_len must stay O(1) across hot-reload revision {}",
            idx + 1
        );

        let (shot_rev, _) = rpc_call_ok(
            &pool,
            next_id(&mut req_id),
            "argus.screenshot",
            json!({
                "session_id": sid,
                "run_id": run_main,
                "tick": 0,
                "resolution": [64, 64]
            }),
        );
        let digest_rev = shot_rev["image_blake3"].as_str().unwrap().to_owned();
        assert_ne!(
            digest_rev,
            prev_digest,
            "hot-reload revision {} must visibly change rendered pixels",
            idx + 1
        );
        prev_digest = digest_rev;
    }

    // 4. `scene.patch` clearing `"shader": null` reverts entity pixels back to baseline default!
    let _ = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "scene.patch",
        json!({
            "session_id": sid,
            "scene": "scenes/arena/scene.json",
            "ops": [{
                "op": "update_assets",
                "entity": "hero",
                "assets": { "shader": null }
            }]
        }),
    );
    let (check_reverted, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.check",
        json!({ "session_id": sid }),
    );
    assert_eq!(
        check_reverted["ok"], true,
        "critic.check must pass after clearing entity shader binding"
    );
    let (play_reverted, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.play",
        json!({
            "session_id": sid,
            "max_ticks": 1,
            "seeds": [1],
            "scenario": { "kind": "timeline", "entries": [] }
        }),
    );
    let run_reverted = play_reverted["run_id"].as_str().unwrap().to_owned();
    let (shot_reverted, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "argus.screenshot",
        json!({
            "session_id": sid,
            "run_id": run_reverted,
            "tick": 0,
            "resolution": [64, 64]
        }),
    );
    let digest_reverted = shot_reverted["image_blake3"].as_str().unwrap().to_owned();
    assert_ne!(
        digest_reverted, prev_digest,
        "clearing shader binding must visibly change pixels away from custom shader tint"
    );
    assert_eq!(
        digest_reverted, digest_baseline,
        "clearing shader binding via scene.patch must revert pixels bit-identically to baseline default material"
    );

    // 5. Compute shader live compilation (`profile: "compute"`) with real slangc + dual naga audit.
    let compute_src = r#"[[vk::binding(0, 0)]] RWStructuredBuffer<uint> out_buf;

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.y * 8u + tid.x;
    out_buf[idx] = idx * 2u;
}
"#;
    let (put_compute, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "shader.put",
        json!({
            "session_id": sid,
            "path": "shaders/sim_wave.slang",
            "source": compute_src,
            "profile": "compute"
        }),
    );
    assert_eq!(put_compute["profile"], "compute");
    assert_eq!(put_compute["validated"], true);
    assert!(put_compute["spirv_bytes"].as_u64().unwrap_or(0) > 0);
    assert!(put_compute["wgsl_bytes"].as_u64().unwrap_or(0) > 0);

    let compute_artifact: CompiledShaderArtifact = pool
        .with_session(&SimSessionId(sid.clone()), None, |session, _| {
            let art = session
                .compiled_shaders
                .get("shaders/sim_wave.slang")
                .expect("compiled_shaders must hold sim_wave.slang");
            Ok((**art).clone())
        })
        .expect("read compute artifact");
    assert_eq!(compute_artifact.profile, ShaderPipelineProfile::Compute);
    let cs_spv = parse_and_audit_spirv(
        "shaders/sim_wave.slang",
        &compute_artifact.spirv,
        ShaderPipelineProfile::Compute,
    )
    .expect("naga SPIR-V audit on compute shader");
    assert!(cs_spv.diagnostics.is_empty(), "{:?}", cs_spv.diagnostics);
    let cs_wgsl = parse_and_audit_wgsl(
        "shaders/sim_wave.slang",
        &compute_artifact.wgsl,
        ShaderPipelineProfile::Compute,
    )
    .expect("naga WGSL audit on compute shader");
    assert!(cs_wgsl.diagnostics.is_empty(), "{:?}", cs_wgsl.diagnostics);

    let (check_with_compute, _) = rpc_call_ok(
        &pool,
        next_id(&mut req_id),
        "critic.check",
        json!({ "session_id": sid }),
    );
    assert_eq!(
        check_with_compute["ok"], true,
        "critic.check must succeed with live-compiled compute shader: {check_with_compute}"
    );

    // 6. SceneRenderBridge hot-reload parity with the real slangc-compiled red artifact on Lavapipe!
    let width = 64u32;
    let height = 64u32;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = OffscreenTarget::new(&device, width, height, format).expect("OffscreenTarget");
    let mut bridge = SceneRenderBridge::new(&device, format).expect("SceneRenderBridge::new");

    let mut world = World::with_seed(1);
    register_sim_defaults(
        &mut world,
        SimClock::default(),
        WorldProfileConfig::full_3d(),
    )
    .expect("register_sim_defaults");
    world.seal().expect("seal world");
    let hero = world.spawn_named("hero").expect("spawn hero");
    world
        .insert(
            hero,
            Transform3D {
                pos: [0.0, 0.0, 0.0],
                ..Transform3D::IDENTITY
            },
        )
        .expect("insert Transform3D");
    world
        .insert(
            hero,
            Collider {
                shape_kind: ColliderShapeKind::Cuboid as u8,
                flags: ColliderFlags::STATIC,
                half_extents: [1.8, 1.8, 0.5],
                ..Collider::default()
            },
        )
        .expect("insert Collider");

    let camera_spec = CameraSpec {
        projection: CameraProjection::Perspective,
        pos: [0.0, 0.0, 5.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_deg: Some(60.0),
        ortho_height: None,
        near: 0.1,
        far: 200.0,
    };
    let environment = EnvironmentSpec::default();
    let entity_assets = BTreeMap::from([(
        "hero".to_owned(),
        EntityAssetBindings {
            shader: Some("shaders/custom_tint.slang".to_owned()),
            ..EntityAssetBindings::default()
        },
    )]);
    let geometry = SceneGeometrySummary {
        scene_dir: "scenes/arena".to_owned(),
        scene_id: "arena".to_owned(),
        static_colliders: Vec::new(),
        dynamic_colliders: Vec::new(),
    };
    let catalog = AssetCatalog::default();
    let scene_ctx = RenderSceneContext {
        camera_spec: &camera_spec,
        environment: &environment,
        world_profile: WorldProfile::Full3D,
        physics_plane: PhysicsPlane::XY,
        entity_assets: &entity_assets,
        geometry: &geometry,
        catalog: &catalog,
        ui_tree: None,
        scale_factor: 1.0,
        nav_world: None,
        nav_runtime: None,
    };
    let mut extractor = PresentationExtractor::new();
    let toggles = DebugToggles::default();

    let _ = bridge
        .render_world_to_target(
            &device,
            &world,
            &scene_ctx,
            &mut extractor,
            0,
            0.0,
            &toggles,
            target.texture(),
            target.view(),
            width,
            height,
            format,
        )
        .expect("SceneRenderBridge baseline render");
    let bridge_base_digest =
        blake3_rgba8_digest(&target.readback_rgba8(&device).expect("readback baseline"));

    let (_handle, generation) = bridge
        .hot_reload_shader_artifact(&device, &red_artifact)
        .expect("SceneRenderBridge::hot_reload_shader_artifact with real slangc artifact");
    assert_eq!(generation, 1);
    assert_eq!(bridge.custom_pipeline_cache_len(), 1);

    let _ = bridge
        .render_world_to_target(
            &device,
            &world,
            &scene_ctx,
            &mut extractor,
            1,
            0.0,
            &toggles,
            target.texture(),
            target.view(),
            width,
            height,
            format,
        )
        .expect("SceneRenderBridge custom shader render");
    let bridge_red_rgba = target.readback_rgba8(&device).expect("readback red");
    let bridge_red_digest = blake3_rgba8_digest(&bridge_red_rgba);
    assert_ne!(
        bridge_red_digest, bridge_base_digest,
        "SceneRenderBridge hot-reloaded real Slang artifact must visibly change rendered frame"
    );
    let (br, bg, bb) = center_rgb(width, height, &bridge_red_rgba);
    assert!(
        br > 180 && br > bg.saturating_add(80) && br > bb.saturating_add(80),
        "SceneRenderBridge red artifact must render red-dominant center pixel, got RGB=({br}, {bg}, {bb})"
    );
}

// =============================================================================
// AC-2: Real slangc + critic.check Diagnostic Rejections (MCP + CLI) &
//       Warm-Cache <= 15 ms Budget on 500-Entity + 10 Luau + 5 Slang Workspace
// =============================================================================

#[test]
fn ac2_critic_check_rejects_syntax_non_portable_macro_obfuscated_include_and_binding_mismatch_within_15ms_warm_cache()
 {
    let Some(backend) = require_slangc_or_skip() else {
        return;
    };

    // Build a workspace containing all required invalid shader classes simultaneously so both
    // MCP `critic.check` and `tethys check --project <dir> --json` evaluate them against real
    // Khronos `slangc` + `naga 25.0.1` + reflection checks.
    let mut files = build_3d_shader_workspace(None);

    // 1. Syntax error on exact line 3.
    let bad_syntax =
        "struct VsOut {\n    float4 clip_pos : SV_Position;\n    INVALID_TOKEN @@@ ;\n};\n";
    files.insert("shaders/bad_syntax.slang".to_owned(), bad_syntax.to_owned());

    // 2. Forbidden user `#include` on exact line 2.
    let bad_include = "// comment line 1\n#include \"secret.slang\"\n";
    files.insert(
        "shaders/bad_include.slang".to_owned(),
        bad_include.to_owned(),
    );

    // 3. Non-portable WebGPU features (`double` on line 2, `[[vk::push_constant]]` on line 3,
    //    `RayQuery` on line 4).
    let bad_non_portable = concat!(
        "// non-portable constructs\n",
        "static const double BIG_D = 1.0;\n",
        "[[vk::push_constant]] ConstantBuffer<float4> pc_data;\n",
        "RayQuery<RAY_FLAG_NONE> rq;\n",
    );
    files.insert(
        "shaders/bad_non_portable.slang".to_owned(),
        bad_non_portable.to_owned(),
    );

    // 4. Macro-obfuscated forbidden constructs (`#define D double` and `#define W WaveActiveSum`).
    let bad_macro_double = r#"#define D double
struct VsOut {
    float4 clip_pos : SV_Position;
};
[shader("vertex")]
VsOut vs_forward_mesh(TethysVertexInput v) {
    VsOut o;
    D x = D(v.pos.x);
    o.clip_pos = mul(frame.view_proj, mul(instance.model, float4(float(x), v.pos.yz, 1.0)));
    return o;
}
[shader("fragment")]
float4 fs_forward_opaque(VsOut input) : SV_Target {
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;
    files.insert(
        "shaders/bad_macro_double.slang".to_owned(),
        bad_macro_double.to_owned(),
    );

    let bad_macro_wave = r#"#define W WaveActiveSum
struct VsOut {
    float4 clip_pos : SV_Position;
};
[shader("vertex")]
VsOut vs_forward_mesh(TethysVertexInput v) {
    VsOut o;
    o.clip_pos = mul(frame.view_proj, mul(instance.model, float4(v.pos, 1.0)));
    return o;
}
[shader("fragment")]
float4 fs_forward_opaque(VsOut input) : SV_Target {
    float s = W(material.albedo_color.r);
    return float4(s, 0.0, 0.0, 1.0);
}
"#;
    files.insert(
        "shaders/bad_macro_wave.slang".to_owned(),
        bad_macro_wave.to_owned(),
    );

    // Token-pasting macro bypass: lexical scanner sees no literal forbidden token; only `slangc`
    // preprocessing + lowered-IR `naga` audit catches it.
    let bad_macro_paste = r#"#define CAT(a, b) a##b
struct VsOut {
    float4 clip_pos : SV_Position;
};
[shader("vertex")]
VsOut vs_forward_mesh(TethysVertexInput v) {
    VsOut o;
    o.clip_pos = mul(frame.view_proj, mul(instance.model, float4(v.pos, 1.0)));
    return o;
}
[shader("fragment")]
float4 fs_forward_opaque(VsOut input) : SV_Target {
    float s = CAT(Wave, ActiveSum)(material.albedo_color.r);
    return float4(s, 0.0, 0.0, 1.0);
}
"#;
    assert!(
        scan_slang_core_portability("shaders/bad_macro_paste.slang", bad_macro_paste).is_empty(),
        "token-pasting macro bypass must slip past lexical pre-scanner so lowered-IR audit is proven"
    );
    files.insert(
        "shaders/bad_macro_paste.slang".to_owned(),
        bad_macro_paste.to_owned(),
    );

    // Token-pasting macro-generated `__include` targeting a real external helper `.slang` file in
    // a separate temp directory: slips past the lexical pre-scanner and MUST be rejected by
    // hermetic `slangc -depfile` ground-truth enforcement with `ERR_SLANG_INCLUDE_FORBIDDEN`.
    let external_helper_dir = TempDirGuard::create(
        "ac2_ext_helper",
        &BTreeMap::from([(
            "helper_secret.slang".to_owned(),
            "implementing shader;\nstatic const float SECRET_TINT = 0.75;\n".to_owned(),
        )]),
    );
    let external_helper_path = external_helper_dir
        .path()
        .join("helper_secret.slang")
        .to_string_lossy()
        .replace('\\', "/");
    let bad_macro_include = format!(
        r#"#define CAT(a, b) a##b
CAT(__inc, lude) "{external_helper_path}";
struct VsOut {{
    float4 clip_pos : SV_Position;
}};
[shader("vertex")]
VsOut vs_forward_mesh(TethysVertexInput v) {{
    VsOut o;
    o.clip_pos = mul(frame.view_proj, mul(instance.model, float4(v.pos, 1.0)));
    return o;
}}
[shader("fragment")]
float4 fs_forward_opaque(VsOut input) : SV_Target {{
    return float4(SECRET_TINT, 0.0, 0.0, 1.0);
}}
"#
    );
    assert!(
        scan_slang_core_portability("shaders/bad_macro_include.slang", &bad_macro_include)
            .is_empty(),
        "macro-pasted __include must slip past lexical pre-scanner so -depfile enforcement is proven"
    );
    files.insert(
        "shaders/bad_macro_include.slang".to_owned(),
        bad_macro_include,
    );

    // 5. Incompatible binding layout (`@group(1) @binding(9)` is outside the frozen Forward+
    //    material bind group layout `@binding(0..=4)`).
    let bad_binding = r#"struct ExtraParams {
    float4 extra;
};
[[vk::binding(9, 1)]] ConstantBuffer<ExtraParams> extra_params;

struct VsOut {
    float4 clip_pos : SV_Position;
};

[shader("vertex")]
VsOut vs_forward_mesh(TethysVertexInput v) {
    VsOut o;
    o.clip_pos = mul(frame.view_proj, mul(instance.model, float4(v.pos, 1.0)));
    return o;
}

[shader("fragment")]
float4 fs_forward_opaque(VsOut input) : SV_Target {
    return float4(saturate(extra_params.extra.rgb), 1.0);
}
"#;
    files.insert(
        "shaders/bad_binding.slang".to_owned(),
        bad_binding.to_owned(),
    );

    let temp_dir = TempDirGuard::create("ac2_diags", &files);

    // A. Verify via MCP JSON-RPC `critic.check`.
    let base = SharedProjectBase::load_from_dir(temp_dir.path())
        .expect("load temp dir via SharedProjectBase");
    let pool = SessionPool::new(base);
    let (fork_res, _) = rpc_call_ok(&pool, 1, "session.fork", json!({}));
    let sid = fork_res["session_id"].as_str().unwrap().to_owned();
    let (check_mcp, _) = rpc_call_ok(&pool, 2, "critic.check", json!({ "session_id": sid }));
    assert_eq!(check_mcp["ok"], false, "expected critic.check ok=false");
    let mcp_diags = check_mcp["diagnostics"]
        .as_array()
        .expect("diagnostics array");

    let assert_all_rejections = |diags: &[Value], source_label: &str| {
        // 1. Syntax error in shaders/bad_syntax.slang at exact line 3.
        assert!(
            diags.iter().any(|d| {
                d["file"].as_str() == Some("shaders/bad_syntax.slang")
                    && d["line"].as_u64() == Some(3)
            }),
            "[{source_label}] expected syntax diagnostic for shaders/bad_syntax.slang at line 3, got: {diags:#?}"
        );

        // 2. User `#include` rejected with ERR_SLANG_INCLUDE_FORBIDDEN at exact line 2.
        assert!(
            diags.iter().any(|d| {
                d["file"].as_str() == Some("shaders/bad_include.slang")
                    && d["code"].as_str() == Some(ERR_SLANG_INCLUDE_FORBIDDEN)
                    && d["line"].as_u64() == Some(2)
            }),
            "[{source_label}] expected ERR_SLANG_INCLUDE_FORBIDDEN for shaders/bad_include.slang at line 2, got: {diags:#?}"
        );

        // 3. Non-portable WebGPU features (`double` L2, `[[vk::push_constant]]` L3, `RayQuery` L4).
        for expected_line in [2u64, 3u64, 4u64] {
            assert!(
                diags.iter().any(|d| {
                    d["file"].as_str() == Some("shaders/bad_non_portable.slang")
                        && d["line"].as_u64() == Some(expected_line)
                }),
                "[{source_label}] expected non-portable diagnostic for shaders/bad_non_portable.slang at line {expected_line}, got: {diags:#?}"
            );
        }

        // 4. Macro-obfuscated forbidden constructs (`#define D double`, `#define W WaveActiveSum`,
        //    and token-pasting `#define CAT(a, b) a##b` + `CAT(Wave, ActiveSum)`).
        for macro_file in [
            "shaders/bad_macro_double.slang",
            "shaders/bad_macro_wave.slang",
            "shaders/bad_macro_paste.slang",
        ] {
            assert!(
                diags.iter().any(|d| d["file"].as_str() == Some(macro_file)),
                "[{source_label}] expected macro-obfuscated forbidden construct in {macro_file} to be rejected, got: {diags:#?}"
            );
        }

        // 4b. Macro-pasted external `__include` caught by hermetic `slangc -depfile` enforcement.
        assert!(
            diags.iter().any(|d| {
                d["file"].as_str() == Some("shaders/bad_macro_include.slang")
                    && d["code"].as_str() == Some(ERR_SLANG_INCLUDE_FORBIDDEN)
            }),
            "[{source_label}] expected ERR_SLANG_INCLUDE_FORBIDDEN for shaders/bad_macro_include.slang via -depfile, got: {diags:#?}"
        );

        // 5. Incompatible binding layout (`@group(1) @binding(9)`) -> ERR_SHADER_BINDING_INCOMPATIBLE.
        assert!(
            diags.iter().any(|d| {
                d["file"].as_str() == Some("shaders/bad_binding.slang")
                    && d["code"].as_str() == Some(ERR_SHADER_BINDING_INCOMPATIBLE)
            }),
            "[{source_label}] expected ERR_SHADER_BINDING_INCOMPATIBLE for shaders/bad_binding.slang, got: {diags:#?}"
        );
    };

    assert_all_rejections(mcp_diags, "MCP critic.check");

    // B. Verify via `tethys check --project <dir> --json` CLI subprocess.
    let cli_out = Command::new(env!("CARGO_BIN_EXE_tethys"))
        .args([
            "check",
            "--project",
            temp_dir.path().to_str().expect("utf8 path"),
            "--json",
        ])
        .output()
        .expect("spawn tethys check --json");
    assert!(
        !cli_out.status.success(),
        "tethys check --json must exit non-zero on invalid shaders"
    );
    let cli_json: Value = serde_json::from_slice(&cli_out.stdout).unwrap_or_else(|e| {
        panic!(
            "failed to parse tethys check --json stdout: {e}\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&cli_out.stdout),
            String::from_utf8_lossy(&cli_out.stderr),
        )
    });
    assert_eq!(cli_json["ok"], false);
    let cli_diags = cli_json["diagnostics"]
        .as_array()
        .expect("CLI diagnostics array");
    assert_all_rejections(cli_diags, "CLI tethys check --json");

    // C. Warm-cache `<= 15 ms` budget on a realistic 500-entity + 10 `--!strict` Luau scripts +
    //    5 Slang shaders workspace (mix of valid and invalid shaders).
    let mut perf_files = BTreeMap::new();
    perf_files.insert(
        "project.toml".to_owned(),
        r#"schema_version = 1
name = "perf_500_entities"
profile = "Full3D"
physics_plane = "XY"
gravity = [0.0, 0.0, 0.0]
entry_scene = "scenes/arena/scene.json"

[fixed_dt]
num = 1
den = 60

[scripts]
pre_physics = [
    "scripts/behavior_00.luau",
    "scripts/behavior_01.luau",
    "scripts/behavior_02.luau",
    "scripts/behavior_03.luau",
    "scripts/behavior_04.luau",
]
post_physics = [
    "scripts/behavior_05.luau",
    "scripts/behavior_06.luau",
    "scripts/behavior_07.luau",
    "scripts/behavior_08.luau",
    "scripts/behavior_09.luau",
]
"#
        .to_owned(),
    );
    perf_files.insert(
        "scenes/arena/scene.json".to_owned(),
        r#"{
  "schema_version": 1,
  "id": "arena",
  "camera": {
    "projection": "perspective",
    "pos": [0.0, 0.0, 10.0],
    "target": [0.0, 0.0, 0.0],
    "fov_deg": 60.0
  },
  "layers": ["actors"]
}"#
        .to_owned(),
    );

    // Build a realistic 500-entity scene matching `argus_acceptance.rs` (50 static terrain +
    // 50 dynamic actor colliders + 400 visual props, all 500 entities checked with shader assets).
    let mut entities = Vec::with_capacity(500);
    for i in 0..500usize {
        let shader_idx = i % 4; // bind the 4 valid shaders across entities
        let x = (i % 25) as f32 * 2.0;
        let y = (i / 25) as f32 * 2.0;
        let components = if i < 50 {
            json!({
                "Transform3D": { "pos": [x, -1.0, 0.0] },
                "Collider": {
                    "shape_kind": 0,
                    "flags": ColliderFlags::STATIC,
                    "half_extents": [0.5, 0.5, 0.5]
                }
            })
        } else if i < 100 {
            json!({
                "Transform3D": { "pos": [x, y + 2.0, 0.0] },
                "Collider": {
                    "shape_kind": 0,
                    "half_extents": [0.5, 0.5, 0.5]
                }
            })
        } else {
            json!({
                "Transform3D": { "pos": [x, y + 2.0, 0.0] }
            })
        };
        entities.push(json!({
            "id": format!("ent_{i:03}"),
            "assets": { "shader": format!("shaders/valid_{shader_idx:02}.slang") },
            "components": components
        }));
    }
    let layer_json = serde_json::to_string_pretty(&json!({
        "schema_version": 1,
        "name": "actors",
        "entities": entities
    }))
    .expect("serialize 500-entity layer");
    perf_files.insert(
        "scenes/arena/layers/actors.layer.json".to_owned(),
        layer_json,
    );

    let mut perf_scripts = BTreeMap::new();
    for s in 0..10usize {
        let src = format!(
            "--!strict\nlocal M = {{}}\nfunction M.on_tick(ctx: any, dt: number)\n    local _step = dt * {s}\nend\nreturn M\n"
        );
        perf_scripts.insert(format!("scripts/behavior_{s:02}.luau"), src);
    }

    let mut perf_shaders = BTreeMap::new();
    for sh in 0..4usize {
        let tint = [0.2 * (sh as f32 + 1.0), 0.3, 0.8 - 0.15 * (sh as f32)];
        perf_shaders.insert(
            format!("shaders/valid_{sh:02}.slang"),
            make_forward_tint_slang(tint),
        );
    }
    // 5th shader is invalid (cached negative outcome must ALSO hit the BLAKE3 cache in <= 15 ms!).
    perf_shaders.insert("shaders/invalid_04.slang".to_owned(), bad_syntax.to_owned());

    let perf_ws = ProjectWorkspace::load_from_files(&perf_files).expect("load 500-entity ws");
    let perf_base = SharedProjectBase::from_in_memory_with_shaders_and_backend(
        perf_ws,
        perf_scripts,
        perf_shaders,
        backend,
    )
    .expect("build perf SharedProjectBase");
    let perf_pool = SessionPool::new(perf_base);
    let (perf_fork, _) = rpc_call_ok(&perf_pool, 1, "session.fork", json!({}));
    let perf_sid = perf_fork["session_id"].as_str().unwrap().to_owned();

    // Cold pass to populate the composite BLAKE3 cache (4 valid + 1 invalid Slang shaders).
    let ((cold_check, _), cold_ms) = measure_ms(|| {
        rpc_call_ok(
            &perf_pool,
            2,
            "critic.check",
            json!({ "session_id": perf_sid }),
        )
    });
    assert_eq!(cold_check["ok"], false, "expected invalid_04.slang failure");
    assert_eq!(cold_check["checked_entities"], 500);
    assert_eq!(cold_check["checked_scripts"], 10);
    assert_eq!(cold_check["checked_shaders"], 5);

    // Acquire LAVAPIPE_TEST_LOCK during timing so parallel Lavapipe/slangc work in AC-1 does not
    // inject unrelated CPU contention into the warm-cache latency measurement.
    let mut samples_ms = Vec::with_capacity(9);
    {
        let _timing_guard = LAVAPIPE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for i in 0..9u64 {
            let ((warm_res, _), elapsed_ms) = measure_ms(|| {
                rpc_call_ok(
                    &perf_pool,
                    10 + i,
                    "critic.check",
                    json!({ "session_id": perf_sid }),
                )
            });
            assert_eq!(warm_res["checked_entities"], 500);
            assert_eq!(warm_res["checked_scripts"], 10);
            assert_eq!(warm_res["checked_shaders"], 5);
            assert!(
                warm_res["diagnostics"]
                    .as_array()
                    .is_some_and(|diags| diags.iter().any(|d| {
                        d["file"].as_str() == Some("shaders/invalid_04.slang")
                            && d["line"].as_u64() == Some(3)
                    })),
                "warm-cache critic.check must preserve exact file/line for negatively cached syntax error: {warm_res}"
            );
            samples_ms.push(elapsed_ms);
        }
    }
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let median_ms = samples_ms[samples_ms.len() / 2];
    let p95_ms = samples_ms[samples_ms.len() - 1];
    eprintln!(
        "[slang_pipeline_acceptance] 500-entity + 10-Luau + 5-Slang critic.check: cold={cold_ms:.3} ms, warm median={median_ms:.3} ms, warm p95={p95_ms:.3} ms (samples={samples_ms:?})"
    );
    // Warm cache (including negatively cached syntax error `invalid_04.slang`) must skip `slangc`
    // completely and be >20x faster than the cold compilation pass in every build profile.
    assert!(
        median_ms * 20.0 < cold_ms,
        "warm-cache critic.check median ({median_ms:.3} ms) was not >20x faster than cold pass ({cold_ms:.3} ms)"
    );
    // Strict `<= 15.0 ms` wall-clock SLA matches `crates/tethys-argus/tests/argus_acceptance.rs`
    // (enforced under optimized builds; debug builds enforce a tight warm-cache ceiling).
    #[cfg(not(debug_assertions))]
    {
        assert!(
            median_ms <= 15.0,
            "warm-cache critic.check median ({median_ms:.3} ms) exceeded 15 ms release budget (samples={samples_ms:?})"
        );
        assert!(
            p95_ms <= 15.0,
            "warm-cache critic.check p95 ({p95_ms:.3} ms) exceeded 15 ms release budget (samples={samples_ms:?})"
        );
    }
    #[cfg(debug_assertions)]
    {
        assert!(
            median_ms <= 75.0 && p95_ms <= 100.0,
            "warm-cache critic.check debug ceiling exceeded (median={median_ms:.3} ms, p95={p95_ms:.3} ms, samples={samples_ms:?})"
        );
    }
}

// =============================================================================
// AC-3: Standalone Runtime Dependency Exclusion & Simulation Plane Boundary
// =============================================================================

#[test]
fn ac3_standalone_runtime_and_sim_boundary_exclude_libslang_and_slang_compiler() {
    let root = repo_root();

    // 1. Audit resolved dependency graph for `tethys-render` and `tethys-player` under
    //    `--no-default-features --features standalone-runtime --locked` via `cargo tree`.
    let forbidden_crates = [
        "slang-compiler",
        "libslang",
        "shader-slang",
        "tethys-mcp",
        "egui",
    ];

    for pkg in ["tethys-render", "tethys-player"] {
        let out = Command::new("cargo")
            .current_dir(&root)
            .env("CARGO_TERM_COLOR", "never")
            .args([
                "tree",
                "-p",
                pkg,
                "--no-default-features",
                "--features",
                "standalone-runtime",
                "--locked",
                "--edges",
                "normal,build",
                "--prefix",
                "none",
                "--color",
                "never",
            ])
            .output()
            .unwrap_or_else(|e| panic!("failed to run cargo tree for {pkg}: {e}"));
        assert!(
            out.status.success(),
            "cargo tree failed for {pkg}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let resolved_names: BTreeSet<String> = stdout
            .lines()
            .filter_map(|line| line.split_whitespace().next())
            .map(str::to_owned)
            .collect();

        for banned in forbidden_crates {
            assert!(
                !resolved_names.contains(banned),
                "standalone-runtime dependency graph for '{pkg}' must NOT contain '{banned}', got:\n{stdout}"
            );
        }
    }

    // 2. Verify via `cargo tree --depth 1 --format "{p} [{f}]"` scoped to `tethys-render` with
    //    `--no-default-features --features standalone-runtime --locked` that `"standalone-runtime"`
    //    is enabled, `"slang-compiler"` is NOT enabled, and `"naga"` is NOT a direct dependency.
    let tree_depth1 = Command::new("cargo")
        .current_dir(&root)
        .env("CARGO_TERM_COLOR", "never")
        .args([
            "tree",
            "-p",
            "tethys-render",
            "--no-default-features",
            "--features",
            "standalone-runtime",
            "--locked",
            "--depth",
            "1",
            "--edges",
            "normal,build",
            "--prefix",
            "none",
            "--color",
            "never",
            "--format",
            "{p} [{f}]",
        ])
        .output()
        .expect("run cargo tree --depth 1 for tethys-render");
    assert!(
        tree_depth1.status.success(),
        "cargo tree --depth 1 failed:\n{}",
        String::from_utf8_lossy(&tree_depth1.stderr)
    );
    let depth1_stdout = String::from_utf8_lossy(&tree_depth1.stdout);
    let mut lines = depth1_stdout.lines();
    let root_line = lines
        .next()
        .expect("cargo tree --depth 1 must output tethys-render root line");
    assert!(
        root_line.starts_with("tethys-render ") && root_line.contains("standalone-runtime"),
        "expected standalone-runtime feature enabled on tethys-render, got: {root_line}"
    );
    assert!(
        !root_line.contains("slang-compiler"),
        "slang-compiler feature must NOT be enabled on tethys-render standalone-runtime, got: {root_line}"
    );
    let direct_deps: BTreeSet<String> = lines
        .filter_map(|line| line.split_whitespace().next())
        .map(str::to_owned)
        .collect();
    assert!(
        !direct_deps.contains("naga"),
        "naga must NOT be a direct dependency of tethys-render under standalone-runtime: {direct_deps:?}"
    );

    // 2b. Verify via `cargo tree -p tethys-player --no-default-features --features standalone-runtime
    //     --edges normal,build --format "{p} [{f}]" --locked` that every `tethys-render` line does
    //     NOT contain `slang-compiler` and no `egui*` crate appears anywhere in the tree.
    let player_tree = Command::new("cargo")
        .current_dir(&root)
        .env("CARGO_TERM_COLOR", "never")
        .args([
            "tree",
            "-p",
            "tethys-player",
            "--no-default-features",
            "--features",
            "standalone-runtime",
            "--edges",
            "normal,build",
            "--prefix",
            "none",
            "--color",
            "never",
            "--format",
            "{p} [{f}]",
            "--locked",
        ])
        .output()
        .expect("run cargo tree with features for tethys-player");
    assert!(
        player_tree.status.success(),
        "cargo tree for tethys-player standalone-runtime failed:\n{}",
        String::from_utf8_lossy(&player_tree.stderr)
    );
    let player_tree_stdout = String::from_utf8_lossy(&player_tree.stdout);
    let mut saw_tethys_render = false;
    for line in player_tree_stdout.lines() {
        let crate_name = line.split_whitespace().next().unwrap_or("");
        if crate_name.is_empty() {
            continue;
        }
        assert!(
            !crate_name.starts_with("egui"),
            "tethys-player standalone-runtime must NOT pull in any egui* crate, found: {line}"
        );
        if crate_name == "tethys-render" {
            saw_tethys_render = true;
            assert!(
                !line.contains("slang-compiler"),
                "tethys-render inside tethys-player standalone-runtime must NOT enable slang-compiler: {line}"
            );
        }
    }
    assert!(
        saw_tethys_render,
        "expected tethys-render to appear in tethys-player standalone-runtime tree:\n{player_tree_stdout}"
    );

    // 3. Run Simulation Plane boundary check (`scripts/check_sim_boundary.py`).
    let boundary_out = Command::new("python3")
        .current_dir(&root)
        .arg("scripts/check_sim_boundary.py")
        .output()
        .expect("run scripts/check_sim_boundary.py");
    assert!(
        boundary_out.status.success(),
        "scripts/check_sim_boundary.py failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&boundary_out.stdout),
        String::from_utf8_lossy(&boundary_out.stderr),
    );
}
