//! Deterministic `tethys.d.luau` type definition generator and optional native `luau-analyze`
//! CLI integration.
//!
//! All subprocess and temporary-file operations are strictly gated behind
//! `#[cfg(not(target_arch = "wasm32"))]` so `tethys-script` remains `wasm32-unknown-unknown` clean.

use core::fmt::Write as _;

use crate::error::{DiagnosticSeverity, ScriptDiagnostic, ScriptResult};
use crate::schema::{ComponentCatalog, PodFieldType};
use crate::validator::LuauAnalyzeMode;

/// Generates deterministic `tethys.d.luau` Luau `--!strict` type definitions for the Tethys
/// Simulation Plane runtime globals (`tethys.input`, `tethys.rng`, `tethys.guard`, `tethys.tick`,
/// `tethys.dt`, `tethys.audio`, `tethys.anim`, `tethys.nav`, `tethys.ui`), core handles (`World`,
/// `CommandBuffer`, `EntityId`, `Handle`, math vectors), and all components registered in
/// `catalog`.
pub fn generate_tethys_definitions(catalog: Option<&ComponentCatalog>) -> String {
    let mut out = String::from(
        "-- Generated deterministically by tethys-script validator\n\
         export type EntityId = number\n\
         export type Handle = number\n\
         export type Vec2 = { x: number, y: number }\n\
         export type Vec3 = { x: number, y: number, z: number }\n\
         export type Vec4 = { x: number, y: number, z: number, w: number }\n\
         export type Quat = { x: number, y: number, z: number, w: number }\n\
         \n\
         export type InputReader = {\n\
         \tis_pressed: (action: string) -> boolean,\n\
         \tjust_pressed: (action: string) -> boolean,\n\
         \tjust_released: (action: string) -> boolean,\n\
         \tvalue: (action: string) -> number,\n\
         }\n\
         \n\
         export type AudioHelpers = {\n\
         \tcue_id: (asset_id: string) -> number,\n\
         }\n\
         \n\
         export type AnimHelpers = {\n\
         \tFLAG_FINISHED: number,\n\
         \tFLAG_LOOP: number,\n\
         \tFLAG_PLAYING: number,\n\
         \tPLAYER_FLAG_FINISHED: number,\n\
         \tPLAYER_FLAG_LOOP: number,\n\
         \tPLAYER_FLAG_PLAYING: number,\n\
         \tclip_id: (tag_name: string) -> number,\n\
         \tevent_id: (name: string) -> number,\n\
         \tsocket_id: (name: string) -> number,\n\
         }\n\
         \n\
         export type NavReader = {\n\
         \tfind_path: (sx: number, sy: number, sz: number, gx: number, gy: number, gz: number) -> { vector }?,\n\
         \tis_walkable: (x: number, y: number, z: number) -> boolean,\n\
         \tnearest_point: (x: number, y: number, z: number) -> vector?,\n\
         }\n\
         \n\
         export type AnimEventsView = {\n\
         \tcount: number,\n\
         \tstride: number,\n\
         \tbuffer: buffer,\n\
         \toffsets: {\n\
         \t\tanim_tick: number,\n\
         \t\tclip_handle: number,\n\
         \t\tentity: number,\n\
         \t\tentity_generation: number,\n\
         \t\tentity_index: number,\n\
         \t\tevent_id: number,\n\
         \t\tflags: number,\n\
         \t\tsim_tick: number,\n\
         \t},\n\
         }\n\
         \n\
         export type UiReader = {\n\
         \tis_visible: (node_id: string) -> boolean,\n\
         \tis_modal_active: () -> boolean,\n\
         \taction_just_pressed: (action: string) -> boolean,\n\
         }\n\
         \n\
         export type DeterministicRng = {\n\
         \tnext_u32: (self: DeterministicRng) -> number,\n\
         \tnext_u64: (self: DeterministicRng) -> number,\n\
         \tnext_f32: (self: DeterministicRng) -> number,\n\
         \tnext_f64: (self: DeterministicRng) -> number,\n\
         \tnext_bool: (self: DeterministicRng) -> boolean,\n\
         \tbool: (self: DeterministicRng) -> boolean,\n\
         \trange_u32: (self: DeterministicRng, min: number, max: number) -> number,\n\
         \trange_i32: (self: DeterministicRng, min: number, max: number) -> number,\n\
         \trange_f32: (self: DeterministicRng, min: number, max: number) -> number,\n\
         }\n\
         \n\
         export type GuardRecorder = (name: string, condition: boolean, metrics: { [string]: number }?) -> boolean\n\
         \n\
         export type CommandBuffer = {\n\
         \tspawn: (self: CommandBuffer, prefab: string, overrides: { [string]: { [string]: any } }?) -> (),\n\
         \tdespawn: (self: CommandBuffer, entity_index_or_table: any, generation: number?) -> (),\n\
         \temit_audio: (self: CommandBuffer, event_id: number, pos_or_x: any, ...any) -> (),\n\
         \tguard: (self: CommandBuffer, name: string, condition: boolean, metrics: { [string]: number }?) -> (),\n\
         \tset_ui_visible: (self: CommandBuffer, node_id: string, visible: boolean) -> (),\n\
         \tset_ui_text: (self: CommandBuffer, node_id: string, text: string) -> (),\n\
         }\n\
         \n\
         export type World = {\n\
         \tquery: (self: World, components: { string }, callback: (...any) -> ()) -> (),\n\
         \tcollisions: (self: World) -> (buffer, number),\n\
         \tanim_events: (self: World) -> AnimEventsView,\n\
         }\n\
         \n\
         declare tethys: {\n\
         \tanim: AnimHelpers,\n\
         \taudio: AudioHelpers,\n\
         \tdt: () -> number,\n\
         \tguard: GuardRecorder,\n\
         \tinput: InputReader,\n\
         \tnav: NavReader,\n\
         \trng: DeterministicRng,\n\
         \ttick: () -> number,\n\
         \tui: UiReader,\n\
         }\n",
    );

    if let Some(cat) = catalog {
        let mut layouts: Vec<_> = cat.iter().collect();
        layouts.sort_by(|a, b| a.name.cmp(&b.name));
        if !layouts.is_empty() {
            out.push('\n');
        }
        for layout in layouts {
            let _ = writeln!(out, "export type {} = {{", layout.name);
            for field in &layout.fields {
                let luau_ty = pod_field_to_luau_type(field.field_type);
                let _ = writeln!(out, "\t{}: {},", field.name, luau_ty);
            }
            out.push_str("}\n");
        }
    }

    out
}

const fn pod_field_to_luau_type(ty: PodFieldType) -> &'static str {
    match ty {
        PodFieldType::F32
        | PodFieldType::F64
        | PodFieldType::I32
        | PodFieldType::U32
        | PodFieldType::I64
        | PodFieldType::U64
        | PodFieldType::I16
        | PodFieldType::U16
        | PodFieldType::I8
        | PodFieldType::U8 => "number",
        PodFieldType::Bool => "boolean",
        PodFieldType::Vec2 => "Vec2",
        PodFieldType::Vec3 => "Vec3",
        PodFieldType::Vec4 => "Vec4",
        PodFieldType::Quat => "Quat",
        PodFieldType::Entity => "EntityId",
        PodFieldType::Handle => "Handle",
    }
}

/// Parses `luau-analyze --formatter=plain` diagnostic lines (`file(line,col): Kind: message`)
/// into structured [`ScriptDiagnostic`] entries.
pub(crate) fn parse_luau_analyze_output(output: &str, logical_file: &str) -> Vec<ScriptDiagnostic> {
    let mut diagnostics = Vec::new();
    for raw_line in output.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(diag) = parse_plain_diagnostic_line(line, logical_file) {
            diagnostics.push(diag);
        }
    }
    diagnostics
}

fn parse_plain_diagnostic_line(line: &str, logical_file: &str) -> Option<ScriptDiagnostic> {
    // Format: `<path>(<line>,<col>): <Kind>: <message>`
    // Also tolerate `<path>(<line>,<col>-<end>): <Kind>: <message>`
    let open_paren = line.find('(')?;
    let rest_after_open = &line[open_paren + 1..];
    let close_paren = rest_after_open.find("):")?;
    let coords = &rest_after_open[..close_paren];
    let line_num = coords
        .split(',')
        .next()
        .and_then(|s| s.trim().parse::<u32>().ok());

    let after_colon = rest_after_open[close_paren + 2..].trim();
    let (kind_part, message_part) = if let Some((k, m)) = after_colon.split_once(':') {
        (k.trim(), m.trim())
    } else {
        ("Error", after_colon)
    };

    let lower_kind = kind_part.to_ascii_lowercase();
    let severity = if lower_kind.contains("warning") {
        DiagnosticSeverity::Warning
    } else {
        DiagnosticSeverity::Error
    };

    let code = if lower_kind.contains("syntax") {
        "SYNTAX_ERROR"
    } else if lower_kind.contains("warning") {
        "LUAU_ANALYZE_WARNING"
    } else {
        "LUAU_ANALYZE_ERROR"
    };

    Some(ScriptDiagnostic {
        code: code.to_owned(),
        severity,
        file: logical_file.to_owned(),
        line: line_num,
        message: if message_part.is_empty() {
            after_colon.to_owned()
        } else {
            format!("{kind_part}: {message_part}")
        },
        hint: None,
    })
}

/// Runs optional external `luau-analyze` verification on native targets.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn run_external_luau_analyze(
    script_name: &str,
    source: &str,
    catalog: Option<&ComponentCatalog>,
    mode: &LuauAnalyzeMode,
) -> ScriptResult<Vec<ScriptDiagnostic>> {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn find_luau_analyze_on_path() -> Option<PathBuf> {
        let bin_name = if cfg!(windows) {
            "luau-analyze.exe"
        } else {
            "luau-analyze"
        };
        let path_var = std::env::var_os("PATH")?;
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    let binary: PathBuf = match mode {
        LuauAnalyzeMode::BuiltinOnly => return Ok(Vec::new()),
        LuauAnalyzeMode::Auto => match find_luau_analyze_on_path() {
            Some(path) => path,
            None => return Ok(Vec::new()),
        },
        LuauAnalyzeMode::ExternalCli(path) => path.clone(),
    };

    const MAX_TEMP_DIR_ATTEMPTS: usize = 64;
    let base_temp = std::env::temp_dir();
    let pid = std::process::id();
    let mut created_dir: Option<PathBuf> = None;
    let mut last_err: Option<std::io::Error> = None;

    for _ in 0..MAX_TEMP_DIR_ATTEMPTS {
        let unique_id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = base_temp.join(format!("tethys_luau_analyze_{pid}_{unique_id}"));
        match std::fs::create_dir(&candidate) {
            Ok(()) => {
                created_dir = Some(candidate);
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                last_err = Some(err);
            }
            Err(err) => {
                last_err = Some(err);
                break;
            }
        }
    }

    let Some(temp_dir) = created_dir else {
        let err_msg = last_err.map_or_else(
            || "exhausted temporary directory creation attempts".to_owned(),
            |e| e.to_string(),
        );
        return Ok(vec![ScriptDiagnostic {
            code: "LUAU_ANALYZE_ERROR".to_owned(),
            severity: DiagnosticSeverity::Error,
            file: script_name.to_owned(),
            line: None,
            message: format!("failed to create temporary directory for luau-analyze: {err_msg}"),
            hint: None,
        }]);
    };
    let _guard = TempDirGuard(temp_dir.clone());

    let defs_path = temp_dir.join("tethys.d.luau");
    let script_path = temp_dir.join("script.luau");
    let defs_content = generate_tethys_definitions(catalog);

    if let Err(err) = std::fs::write(&defs_path, defs_content) {
        return Ok(vec![ScriptDiagnostic {
            code: "LUAU_ANALYZE_ERROR".to_owned(),
            severity: DiagnosticSeverity::Error,
            file: script_name.to_owned(),
            line: None,
            message: format!("failed to write tethys.d.luau definitions: {err}"),
            hint: None,
        }]);
    }
    if let Err(err) = std::fs::write(&script_path, source) {
        return Ok(vec![ScriptDiagnostic {
            code: "LUAU_ANALYZE_ERROR".to_owned(),
            severity: DiagnosticSeverity::Error,
            file: script_name.to_owned(),
            line: None,
            message: format!("failed to write temporary script for luau-analyze: {err}"),
            hint: None,
        }]);
    }

    let output = Command::new(&binary)
        .arg("--formatter=plain")
        .arg(format!("--defs={}", defs_path.display()))
        .arg(&script_path)
        .output();

    match output {
        Ok(out) => {
            let mut combined = String::from_utf8_lossy(&out.stdout).into_owned();
            if !out.stderr.is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str(&String::from_utf8_lossy(&out.stderr));
            }
            let mut diags = parse_luau_analyze_output(&combined, script_name);
            if !out.status.success() && diags.is_empty() {
                let bin_display: &Path = &binary;
                diags.push(ScriptDiagnostic {
                    code: "LUAU_ANALYZE_ERROR".to_owned(),
                    severity: DiagnosticSeverity::Error,
                    file: script_name.to_owned(),
                    line: None,
                    message: format!(
                        "luau-analyze ({}) exited with status {}: {}",
                        bin_display.display(),
                        out.status,
                        combined.trim()
                    ),
                    hint: None,
                });
            }
            Ok(diags)
        }
        Err(err) => Ok(vec![ScriptDiagnostic {
            code: "LUAU_ANALYZE_ERROR".to_owned(),
            severity: DiagnosticSeverity::Error,
            file: script_name.to_owned(),
            line: None,
            message: format!(
                "failed to invoke luau-analyze at '{}': {err}",
                binary.display()
            ),
            hint: Some("install luau-analyze or use LuauAnalyzeMode::BuiltinOnly".to_owned()),
        }]),
    }
}

/// No-op stub on `wasm32` targets where external process execution is unavailable.
#[cfg(target_arch = "wasm32")]
pub(crate) fn run_external_luau_analyze(
    _script_name: &str,
    _source: &str,
    _catalog: Option<&ComponentCatalog>,
    _mode: &LuauAnalyzeMode,
) -> ScriptResult<Vec<ScriptDiagnostic>> {
    Ok(Vec::new())
}
