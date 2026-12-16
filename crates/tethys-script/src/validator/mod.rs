//! Fast, pure-Rust, `wasm32`-compatible Luau `--!strict` static validator and hardened stateless
//! module purity pass.
//!
//! # Pipeline
//! [`validate_script`] executes the following deterministic checks in order:
//! 1. **Mandatory `--!strict` directive** (`MISSING_STRICT_DIRECTIVE`): the first non-empty line
//!    (allowing leading whitespace and optional UTF-8 BOM) must be `--!strict`, with no subsequent
//!    `--!nonstrict` or `--!nocheck` override.
//! 2. **Luau bytecode compiler syntax check** (`SYNTAX_ERROR`, when
//!    [`ValidatorConfig::check_compiler_syntax`] is `true`): runs `mlua::Compiler` to guarantee
//!    full upstream Luau syntax validity.
//! 3. **Scoped `--!strict` lexer & parser** (`UNSUPPORTED_SYNTAX` / `SYNTAX_ERROR`): parses the
//!    documented Tethys `--!strict` Luau grammar subset (see [`lexer`] and [`parser`] docs) and
//!    emits explicit deterministic diagnostics on unsupported constructs (backtick interpolated
//!    strings, generic type parameter lists `<T>`, `typeof(...)` type annotations, variadic type
//!    packs `...T`, and unknown tokens) rather than silently misparsing.
//! 4. **Hardened stateless purity, sandbox disallowlist, type/arity & component catalog pass**:
//!    enforces zero mutable module state (`MUTABLE_MODULE_STATE`), sandboxed globals/APIs
//!    (`FORBIDDEN_GLOBAL`, `FORBIDDEN_API`, `UNDECLARED_GLOBAL`, `GLOBAL_ASSIGNMENT`), in-process
//!    `--!strict` type/arity checks (`TYPE_MISMATCH`, `ARITY_MISMATCH`), and [`ComponentCatalog`]
//!    verification on `world:query({ ... }, ...)` (`UNKNOWN_COMPONENT`).
//! 5. **Optional native `luau-analyze` CLI check** (`#[cfg(not(target_arch = "wasm32"))]`),
//!    controlled by [`ValidatorConfig::luau_analyze`].

use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::error::{DiagnosticSeverity, ScriptDiagnostic, ScriptError, ScriptResult};
use crate::schema::ComponentCatalog;

pub(crate) mod checker;
pub(crate) mod lexer;
pub mod luau_analyze;
pub(crate) mod parser;

pub use luau_analyze::generate_tethys_definitions;

/// Controls optional external `luau-analyze` CLI integration during [`validate_script`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum LuauAnalyzeMode {
    /// Run only the fast in-process Rust validator (default; `< 1 ms`, `wasm32`-compatible).
    #[default]
    BuiltinOnly,
    /// Run the in-process validator and also invoke `luau-analyze` if available on `PATH`
    /// (native targets only; no-op on `wasm32`).
    Auto,
    /// Run the in-process validator and also invoke `luau-analyze` at the specified binary path
    /// (native targets only; no-op on `wasm32`).
    ExternalCli(PathBuf),
}

/// Configuration for [`validate_script`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidatorConfig {
    /// External `luau-analyze` CLI execution mode.
    pub luau_analyze: LuauAnalyzeMode,
    /// Whether to run `mlua::Compiler` to verify full Luau syntax validity.
    pub check_compiler_syntax: bool,
}

impl Default for ValidatorConfig {
    fn default() -> Self {
        Self {
            luau_analyze: LuauAnalyzeMode::BuiltinOnly,
            check_compiler_syntax: true,
        }
    }
}

/// Summary metadata returned when a script passes [`validate_script`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidatedScript {
    /// Logical script name or path provided to [`validate_script`].
    pub script_name: String,
    /// Sorted set of component names statically queried via `world:query({ ... }, ...)`.
    pub queried_components: BTreeSet<String>,
    /// Sorted set of module-exported function names.
    pub exported_functions: BTreeSet<String>,
}

/// Validates a Luau script statically against the Tethys `--!strict` grammar subset, stateless
/// module purity rules, deterministic sandbox disallowlist, in-process type/arity checks, and
/// optional [`ComponentCatalog`] component names.
///
/// Diagnostics are sorted deterministically by `(line.unwrap_or(0), code, message)`. If any
/// diagnostic has [`DiagnosticSeverity::Error`], returns
/// [`ScriptError::StaticValidationFailed`].
pub fn validate_script(
    script_name: &str,
    source: &str,
    catalog: Option<&ComponentCatalog>,
    config: &ValidatorConfig,
) -> ScriptResult<ValidatedScript> {
    let mut diagnostics = Vec::new();

    let source_no_bom = source.strip_prefix('\u{FEFF}').unwrap_or(source);

    // 1. Mandatory `--!strict` header directive check.
    check_strict_directive(script_name, source_no_bom, &mut diagnostics);

    // 2. Optional `mlua::Compiler` syntax check.
    let mut compiler_syntax_failed = false;
    if config.check_compiler_syntax {
        let compiler = mlua::Compiler::new()
            .set_optimization_level(0)
            .set_debug_level(1);
        if let Err(err) = compiler.compile(source_no_bom) {
            compiler_syntax_failed = true;
            let err_text = err.to_string();
            let line = extract_luau_error_line(&err_text);
            diagnostics.push(ScriptDiagnostic {
                code: "SYNTAX_ERROR".to_owned(),
                severity: DiagnosticSeverity::Error,
                file: script_name.to_owned(),
                line,
                message: err_text,
                hint: Some("fix the Luau syntax error before re-validating".to_owned()),
            });
        }
    }

    // 3. Lexer & scoped `--!strict` parser.
    let lex_out = lexer::tokenize(script_name, source_no_bom);
    let mut has_lex_errors = false;
    for diag in lex_out.diagnostics {
        if diag.severity == DiagnosticSeverity::Error {
            has_lex_errors = true;
        }
        if compiler_syntax_failed && diag.code == "SYNTAX_ERROR" {
            continue;
        }
        diagnostics.push(diag);
    }

    let mut queried_components = BTreeSet::new();
    let mut exported_functions = BTreeSet::new();

    if !compiler_syntax_failed {
        let parse_out = parser::parse(script_name, &lex_out.tokens);
        let has_parse_syntax_errors = parse_out
            .diagnostics
            .iter()
            .any(|d| d.severity == DiagnosticSeverity::Error && d.code == "SYNTAX_ERROR");
        diagnostics.extend(parse_out.diagnostics);

        // 4. Hardened stateless purity, sandbox, type/arity & catalog checker.
        // Run whenever the AST parsed without fatal syntax errors (even if lex/parse reported
        // UNSUPPORTED_SYNTAX, so callers get complete feedback in a single pass).
        if !has_parse_syntax_errors {
            let check_out = checker::check_chunk(script_name, &parse_out.chunk, catalog);
            diagnostics.extend(check_out.diagnostics);
            queried_components = check_out.queried_components;
            exported_functions = check_out.exported_functions;
        }

        // 5. Optional native `luau-analyze` CLI check.
        if !has_lex_errors && !has_parse_syntax_errors {
            let ext_diags = luau_analyze::run_external_luau_analyze(
                script_name,
                source,
                catalog,
                &config.luau_analyze,
            )?;
            diagnostics.extend(ext_diags);
        }
    }

    // Deterministic ordering and deduplication.
    diagnostics.sort_by(|a, b| {
        (a.line.unwrap_or(0), a.code.as_str(), a.message.as_str()).cmp(&(
            b.line.unwrap_or(0),
            b.code.as_str(),
            b.message.as_str(),
        ))
    });
    diagnostics.dedup();

    if diagnostics
        .iter()
        .any(|d| d.severity == DiagnosticSeverity::Error)
    {
        return Err(ScriptError::StaticValidationFailed { diagnostics });
    }

    Ok(ValidatedScript {
        script_name: script_name.to_owned(),
        queried_components,
        exported_functions,
    })
}

fn check_strict_directive(
    script_name: &str,
    source: &str,
    diagnostics: &mut Vec<ScriptDiagnostic>,
) {
    let trimmed_bom = source.strip_prefix('\u{FEFF}').unwrap_or(source);
    let mut found_first = false;

    for (idx, raw_line) in trimmed_bom.lines().enumerate() {
        let line_no = u32::try_from(idx + 1).unwrap_or(u32::MAX);
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if !found_first {
            found_first = true;
            if line == "--!strict" {
                continue;
            }
            let message = if line == "--!nonstrict" || line == "--!nocheck" {
                format!("directive '{line}' is forbidden; scripts must begin with '--!strict'")
            } else {
                "first non-empty line must be the '--!strict' type-checking directive".to_owned()
            };
            diagnostics.push(ScriptDiagnostic {
                code: "MISSING_STRICT_DIRECTIVE".to_owned(),
                severity: DiagnosticSeverity::Error,
                file: script_name.to_owned(),
                line: Some(line_no),
                message,
                hint: Some("add '--!strict' as the first line of the script".to_owned()),
            });
            return;
        }

        // After a valid `--!strict` header line, inspect any subsequent `--!...` directive lines
        // before code begins so `--!nonstrict` / `--!nocheck` cannot override strict mode.
        if let Some(directive) = line.strip_prefix("--!") {
            let mode = directive.trim();
            if mode == "nonstrict" || mode == "nocheck" {
                diagnostics.push(ScriptDiagnostic {
                    code: "MISSING_STRICT_DIRECTIVE".to_owned(),
                    severity: DiagnosticSeverity::Error,
                    file: script_name.to_owned(),
                    line: Some(line_no),
                    message: format!(
                        "directive '--!{mode}' overrides '--!strict' and is forbidden"
                    ),
                    hint: Some("remove '--!nonstrict' and '--!nocheck' directives".to_owned()),
                });
            }
        } else if !line.starts_with("--") {
            break;
        }
    }

    if !found_first {
        diagnostics.push(ScriptDiagnostic {
            code: "MISSING_STRICT_DIRECTIVE".to_owned(),
            severity: DiagnosticSeverity::Error,
            file: script_name.to_owned(),
            line: Some(1),
            message: "empty script is missing mandatory '--!strict' directive".to_owned(),
            hint: Some("add '--!strict' as the first line of the script".to_owned()),
        });
    }
}

fn extract_luau_error_line(err: &str) -> Option<u32> {
    let bytes = err.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b':' {
            let mut start = i + 1;
            while start < bytes.len() && bytes[start] == b' ' {
                start += 1;
            }
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > start && end < bytes.len() && bytes[end] == b':' {
                if let Ok(num) = err[start..end].parse::<u32>() {
                    return Some(num);
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::ComponentSchemaFile;
    use tethys_ecs::World;
    use tethys_sim::{SimClock, WorldProfileConfig, register_sim_defaults};

    fn sample_catalog() -> ComponentCatalog {
        let mut world = World::new();
        register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d()).unwrap();
        let schema_json = r#"{
            "schema_version": 1,
            "components": {
                "Health": {
                    "fields": [
                        { "name": "current", "type": "f32", "default": 100.0 },
                        { "name": "max", "type": "f32", "default": 100.0 }
                    ]
                },
                "Velocity": {
                    "fields": [
                        { "name": "linear", "type": "vec3", "default": [0.0, 0.0, 0.0] }
                    ]
                }
            }
        }"#;
        let schema = ComponentSchemaFile::from_json_str(schema_json).unwrap();
        schema.stage_into_world(&mut world).unwrap();
        world.seal().unwrap();
        ComponentCatalog::from_sealed_world(&world, Some(&schema)).unwrap()
    }

    fn expect_error_code(
        source: &str,
        catalog: Option<&ComponentCatalog>,
        expected_code: &str,
    ) -> Vec<ScriptDiagnostic> {
        let err = validate_script("test.luau", source, catalog, &ValidatorConfig::default())
            .expect_err("expected static validation failure");
        match err {
            ScriptError::StaticValidationFailed { diagnostics } => {
                assert!(
                    diagnostics.iter().any(|d| d.code == expected_code),
                    "expected diagnostic code '{expected_code}', got: {diagnostics:#?}"
                );
                diagnostics
            }
            other => panic!("expected StaticValidationFailed, got: {other:?}"),
        }
    }

    #[test]
    fn valid_strict_module_with_return_table_and_frozen_constants() {
        let catalog = sample_catalog();
        let src = r#"
--!strict
export type StepInput = {
    dt: number,
    gravity: number,
}

local GRAVITY: number = -9.81
local CONFIG = table.freeze({
    max_speed = 25.0,
    label = "movement",
    nested = table.freeze({ damping = 0.98 }),
})

local function clamp_speed(v: number, limit: number): number
    local clamped: number = math.clamp(v, -limit, limit)
    return clamped
end

local function step(world: World, cmd: CommandBuffer, dt: number): ()
    local local_acc: number = 0
    local scratch = { count = 0 }
    local scratch_buf = buffer.create(16)
    buffer.writef32(scratch_buf, 0, dt)
    table.insert(scratch, 1)

    local roll = tethys.rng:next_f32()
    local ok: boolean = tethys.guard:check("finite_dt", dt >= 0)
    local pcall_ok: boolean, _ = pcall(clamp_speed, roll, CONFIG.max_speed)
    if ok and pcall_ok then
        local_acc += GRAVITY * dt
    end

    world:query({ "Transform3D", "Health", "Velocity" }, function(entity: EntityId, t: Transform3D, h: Health, v: Velocity)
        local speed: number = clamp_speed(local_acc, CONFIG.max_speed)
        local tag: string = if speed > 0 then "up" else "down"
        local _len: number = #tag
        scratch.count += 1
    end)
end

return {
    step = step,
}
"#;
        let validated = validate_script(
            "scripts/move.luau",
            src,
            Some(&catalog),
            &ValidatorConfig::default(),
        )
        .expect("valid script should pass");

        assert_eq!(validated.script_name, "scripts/move.luau");
        assert_eq!(
            validated.queried_components,
            BTreeSet::from([
                "Health".to_owned(),
                "Transform3D".to_owned(),
                "Velocity".to_owned(),
            ])
        );
        assert_eq!(
            validated.exported_functions,
            BTreeSet::from(["step".to_owned()])
        );
    }

    #[test]
    fn valid_strict_module_with_export_table_pattern_and_bom() {
        let catalog = sample_catalog();
        let src = "\u{FEFF}  --!strict  \n\
local M = {}\n\
M.VERSION = 1\n\
M.WEIGHTS = table.freeze({ 1, 2, 3 })\n\
\n\
function M.init(world: World): ()\n\
    world:query({ \"Transform3D\" }, function(e: EntityId, t: Transform3D)\n\
        local _ = t\n\
    end)\n\
end\n\
\n\
function M.step(dt: number): number\n\
    local sum: number = 0\n\
    for i: number = 1, 4, 1 do\n\
        sum += i * dt\n\
    end\n\
    return sum\n\
end\n\
\n\
return M\n";
        let validated = validate_script(
            "scripts/mod_pattern.luau",
            src,
            Some(&catalog),
            &ValidatorConfig::default(),
        )
        .expect("valid M = {} module should pass");

        assert_eq!(
            validated.exported_functions,
            BTreeSet::from(["init".to_owned(), "step".to_owned()])
        );
        assert_eq!(
            validated.queried_components,
            BTreeSet::from(["Transform3D".to_owned()])
        );
    }

    #[test]
    fn rejects_missing_or_non_strict_directives() {
        expect_error_code(
            "local x: number = 1\nreturn {}\n",
            None,
            "MISSING_STRICT_DIRECTIVE",
        );
        expect_error_code(
            "--!nonstrict\nlocal x: number = 1\nreturn {}\n",
            None,
            "MISSING_STRICT_DIRECTIVE",
        );
        expect_error_code(
            "--!nocheck\nlocal x: number = 1\nreturn {}\n",
            None,
            "MISSING_STRICT_DIRECTIVE",
        );
        expect_error_code(
            "local x: number = 1\n--!strict\nreturn {}\n",
            None,
            "MISSING_STRICT_DIRECTIVE",
        );
        expect_error_code(
            "--!strict\n--!nonstrict\nlocal x: number = 1\nreturn {}\n",
            None,
            "MISSING_STRICT_DIRECTIVE",
        );
        expect_error_code("   \n  \n", None, "MISSING_STRICT_DIRECTIVE");
    }

    #[test]
    fn rejects_mutable_module_scalars_top_level_and_upvalues() {
        // Top-level reassignment
        expect_error_code(
            "--!strict\nlocal x: number = 1\nx = 2\nreturn {}\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
        // Upvalue reassignment inside function
        expect_error_code(
            "--!strict\nlocal counter: number = 0\nlocal function step(): number\n    counter += 1\n    return counter\nend\nreturn { step = step }\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
        // Upvalue inside top-level `do ... end` block
        expect_error_code(
            "--!strict\nlocal M = {}\ndo\n    local hidden: number = 0\n    function M.inc(): number\n        hidden = hidden + 1\n        return hidden\n    end\nend\nreturn M\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
    }

    #[test]
    fn rejects_mutable_module_tables_and_buffers() {
        // Unfrozen non-export table
        expect_error_code(
            "--!strict\nlocal state = { count = 0 }\nlocal function step(): number\n    return state.count\nend\nreturn { step = step }\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
        // Field write to module table inside function
        expect_error_code(
            "--!strict\nlocal M = {}\nfunction M.step()\n    M.count = 1\nend\nreturn M\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
        // Index write to module table inside function
        expect_error_code(
            "--!strict\nlocal CFG = table.freeze({ 1, 2 })\nlocal function step()\n    CFG[1] = 99\nend\nreturn { step = step }\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
        // table.insert / remove / clear / sort / move targeting module table
        for mutator_call in [
            "table.insert(CFG, 3)",
            "table.remove(CFG, 1)",
            "table.clear(CFG)",
            "table.sort(CFG)",
            "table.move({ 1, 2 }, 1, 2, 1, CFG)",
            "pcall(table.insert, CFG, 3)",
        ] {
            let src = format!(
                "--!strict\nlocal CFG = table.freeze({{ 1, 2 }})\nlocal function step()\n    {mutator_call}\nend\nreturn {{ step = step }}\n"
            );
            expect_error_code(&src, None, "MUTABLE_MODULE_STATE");
        }
        // Aliasing bypass: `local alias = M; alias.x = 1`
        expect_error_code(
            "--!strict\nlocal M = {}\nfunction M.step()\n    local alias = M\n    alias.x = 1\nend\nreturn M\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
        // Aliasing bypass: `local ins = table.insert; ins(CFG, 1)`
        expect_error_code(
            "--!strict\nlocal CFG = table.freeze({ 1 })\nlocal function step()\n    local ins = table.insert\n    ins(CFG, 2)\nend\nreturn { step = step }\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
        // Shallow table.freeze with unfrozen nested table
        expect_error_code(
            "--!strict\nlocal CFG = table.freeze({ nested = { count = 0 } })\nreturn { cfg = CFG }\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
        // Module-level buffer.create and buffer.fromstring
        expect_error_code(
            "--!strict\nlocal BUF = buffer.create(64)\nreturn {}\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
        expect_error_code(
            "--!strict\nlocal BUF = buffer.fromstring(\"abc\")\nreturn {}\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
        // Module-level table.create / table.clone without freeze
        expect_error_code(
            "--!strict\nlocal T = table.create(10, 0)\nreturn {}\n",
            None,
            "MUTABLE_MODULE_STATE",
        );
    }

    #[test]
    fn rejects_global_writes_undeclared_reads_and_forbidden_apis() {
        // Global assignment
        expect_error_code(
            "--!strict\nfoo = 42\nreturn {}\n",
            None,
            "GLOBAL_ASSIGNMENT",
        );
        expect_error_code(
            "--!strict\nfunction global_fn() end\nreturn {}\n",
            None,
            "GLOBAL_ASSIGNMENT",
        );
        // Undeclared global read
        expect_error_code(
            "--!strict\nlocal x = mystery_var\nreturn {}\n",
            None,
            "UNDECLARED_GLOBAL",
        );

        // Forbidden globals
        for call in [
            "setmetatable({}, {})",
            "getmetatable({})",
            "rawequal(1, 1)",
            "rawset({}, \"a\", 1)",
            "rawget({}, \"a\")",
            "collectgarbage()",
            "require(\"foo\")",
            "loadstring(\"return 1\")",
            "getfenv()",
            "setfenv(1, {})",
        ] {
            let src = format!(
                "--!strict\nlocal function f()\n    local _ = {call}\nend\nreturn {{ f = f }}\n"
            );
            expect_error_code(&src, None, "FORBIDDEN_GLOBAL");
        }

        // Forbidden API members
        for call in [
            "coroutine.create(function() end)",
            "coroutine.wrap(function() end)",
            "os.clock()",
            "os.time()",
            "os.date()",
            "math.random()",
            "math.randomseed(1)",
            "math[\"random\"]()",
            "io.open(\"x\")",
            "debug.info(1, \"n\")",
            "debug.traceback()",
        ] {
            let src = format!(
                "--!strict\nlocal function f()\n    local _ = {call}\nend\nreturn {{ f = f }}\n"
            );
            expect_error_code(&src, None, "FORBIDDEN_API");
        }

        // Aliased math.random bypass
        expect_error_code(
            "--!strict\nlocal function f()\n    local m = math\n    local _ = m.random()\nend\nreturn { f = f }\n",
            None,
            "FORBIDDEN_API",
        );
    }

    #[test]
    fn rejects_type_and_arity_mismatches() {
        // Local annotation mismatch
        expect_error_code(
            "--!strict\nlocal x: number = \"oops\"\nreturn {}\n",
            None,
            "TYPE_MISMATCH",
        );
        expect_error_code(
            "--!strict\nlocal flag: boolean = 123\nreturn {}\n",
            None,
            "TYPE_MISMATCH",
        );
        expect_error_code(
            "--!strict\nlocal s: string = true\nreturn {}\n",
            None,
            "TYPE_MISMATCH",
        );
        // Arithmetic type mismatch
        expect_error_code(
            "--!strict\nlocal x = 1 + \"two\"\nreturn {}\n",
            None,
            "TYPE_MISMATCH",
        );
        // Length operator on number
        expect_error_code(
            "--!strict\nlocal n = #42\nreturn {}\n",
            None,
            "TYPE_MISMATCH",
        );
        // Return type mismatch
        expect_error_code(
            "--!strict\nlocal function f(): number\n    return \"bad\"\nend\nreturn { f = f }\n",
            None,
            "TYPE_MISMATCH",
        );
        // Argument type mismatch
        expect_error_code(
            "--!strict\nlocal function add(a: number, b: number): number\n    return a + b\nend\nlocal function run(): number\n    return add(1, \"two\")\nend\nreturn { run = run }\n",
            None,
            "TYPE_MISMATCH",
        );
        // Arity mismatch (too few / too many)
        expect_error_code(
            "--!strict\nlocal function add(a: number, b: number): number\n    return a + b\nend\nlocal function run(): number\n    return add(1)\nend\nreturn { run = run }\n",
            None,
            "ARITY_MISMATCH",
        );
        expect_error_code(
            "--!strict\nlocal function add(a: number, b: number): number\n    return a + b\nend\nlocal function run(): number\n    return add(1, 2, 3)\nend\nreturn { run = run }\n",
            None,
            "ARITY_MISMATCH",
        );
    }

    #[test]
    fn validates_world_query_components_against_catalog() {
        let catalog = sample_catalog();
        let src = r#"
--!strict
local function step(world: World): ()
    world:query({ "Transform3D", "NonExistentComponent" }, function(e, t, x)
        local _ = t
        local _ = x
    end)
end
return { step = step }
"#;
        let diags = expect_error_code(src, Some(&catalog), "UNKNOWN_COMPONENT");
        assert!(diags[0].message.contains("NonExistentComponent"));
        assert_eq!(diags[0].line, Some(4));
    }

    #[test]
    fn emits_deterministic_unsupported_syntax_diagnostics() {
        // Generic function parameter list
        expect_error_code(
            "--!strict\nlocal function id<T>(x: T): T\n    return x\nend\nreturn { id = id }\n",
            None,
            "UNSUPPORTED_SYNTAX",
        );
        // Generic type alias
        expect_error_code(
            "--!strict\ntype Box<T> = { value: T }\nreturn {}\n",
            None,
            "UNSUPPORTED_SYNTAX",
        );
        // Backtick interpolated string
        expect_error_code(
            "--!strict\nlocal name = \"tethys\"\nlocal msg = `hello {name}`\nreturn {}\n",
            None,
            "UNSUPPORTED_SYNTAX",
        );
        // typeof(...) type annotation
        expect_error_code(
            "--!strict\nlocal x = 1\nlocal y: typeof(x) = 2\nreturn {}\n",
            None,
            "UNSUPPORTED_SYNTAX",
        );
        // Variadic type pack
        expect_error_code(
            "--!strict\ntype Fn = (...number) -> ()\nreturn {}\n",
            None,
            "UNSUPPORTED_SYNTAX",
        );
    }

    #[test]
    fn catches_real_luau_syntax_errors_via_compiler() {
        let diags = expect_error_code("--!strict\nlocal x =\nreturn {}\n", None, "SYNTAX_ERROR");
        assert!(diags[0].line.is_some());
    }

    #[test]
    fn generates_deterministic_tethys_definitions_and_parses_luau_analyze_output() {
        let catalog = sample_catalog();
        let defs1 = generate_tethys_definitions(Some(&catalog));
        let defs2 = generate_tethys_definitions(Some(&catalog));
        assert_eq!(defs1, defs2);
        assert!(defs1.contains("declare tethys:"));
        assert!(defs1.contains("rng: DeterministicRng"));
        assert!(defs1.contains("guard: GuardRecorder"));
        assert!(defs1.contains("export type World ="));
        assert!(defs1.contains("export type CommandBuffer ="));
        assert!(defs1.contains("export type Transform3D ="));
        assert!(defs1.contains("export type Health ="));
        assert!(defs1.contains("export type Velocity ="));

        let sample_output = "\
/tmp/script.luau(12,5): TypeError: Type 'string' could not be converted into 'number'
/tmp/script.luau(20,1): Warning: Unused variable 'foo'
";
        let parsed = luau_analyze::parse_luau_analyze_output(sample_output, "scripts/ai.luau");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].code, "LUAU_ANALYZE_ERROR");
        assert_eq!(parsed[0].severity, DiagnosticSeverity::Error);
        assert_eq!(parsed[0].file, "scripts/ai.luau");
        assert_eq!(parsed[0].line, Some(12));
        assert_eq!(parsed[1].code, "LUAU_ANALYZE_WARNING");
        assert_eq!(parsed[1].severity, DiagnosticSeverity::Warning);
        assert_eq!(parsed[1].line, Some(20));
    }

    #[test]
    fn supports_full_scoped_grammar_features_and_frozen_return() {
        let src = r#"
--!strict
--[[ Block comment
     spanning multiple lines ]]
type Mode = "idle" | "active"
export type Callback = (value: number, label: string?) -> (boolean, number)
type Map = { [string]: number }
type Arr = { number }

local HEX: number = 0xFF_00
local BIN: number = 0b1010_0101
local DEC: number = 1_000.5e-1
local LONG: string = [=[hello
world]=]

local function helper(value: number, label: string?): (boolean, number)
    local t_kind: string = type(value)
    local t_luau: string = typeof(value)
    local _check: boolean = t_kind == "number" and t_luau == "number"
    local sum: number = (HEX + BIN + DEC) :: number
    local i: number = 0
    while i < 3 do
        i += 1
        if i == 2 then
            continue
        end
        sum += i
    end
    repeat
        i -= 1
        if i == 0 then
            break
        end
    until i <= 0
    local items: { number } = { 1, 2, 3 }
    for _, v in ipairs(items) do
        sum += v
    end
    local _note: string = (label or LONG) .. "!"
    return true, sum
end

return table.freeze({
    helper = helper,
})
"#;
        let validated = validate_script(
            "scripts/grammar.luau",
            src,
            None,
            &ValidatorConfig::default(),
        )
        .expect("all supported grammar constructs should pass");
        assert_eq!(
            validated.exported_functions,
            BTreeSet::from(["helper".to_owned()])
        );
    }

    #[test]
    fn emits_unsupported_syntax_for_unknown_tokens_and_sorts_diagnostics_deterministically() {
        let config_no_compiler = ValidatorConfig {
            luau_analyze: LuauAnalyzeMode::BuiltinOnly,
            check_compiler_syntax: false,
        };
        let err = validate_script(
            "bad.luau",
            "--!strict\nlocal x = $bad\nreturn {}\n",
            None,
            &config_no_compiler,
        )
        .expect_err("unknown token '$' must fail");
        match err {
            ScriptError::StaticValidationFailed { diagnostics } => {
                assert!(diagnostics.iter().any(|d| d.code == "UNSUPPORTED_SYNTAX"));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        // Multiple errors across lines must be deterministically sorted by (line, code, message).
        let multi_src = "foo = 1\nlocal a: number = \"str\"\nlocal b = os.clock()\n";
        let err1 = validate_script("multi.luau", multi_src, None, &ValidatorConfig::default())
            .expect_err("multi-error script must fail");
        let err2 = validate_script("multi.luau", multi_src, None, &ValidatorConfig::default())
            .expect_err("multi-error script must fail");
        assert_eq!(err1, err2);
        if let ScriptError::StaticValidationFailed { diagnostics } = err1 {
            assert!(diagnostics.len() >= 3);
            for pair in diagnostics.windows(2) {
                let k0 = (
                    pair[0].line.unwrap_or(0),
                    pair[0].code.as_str(),
                    pair[0].message.as_str(),
                );
                let k1 = (
                    pair[1].line.unwrap_or(0),
                    pair[1].code.as_str(),
                    pair[1].message.as_str(),
                );
                assert!(
                    k0 <= k1,
                    "diagnostics out of deterministic order: {k0:?} > {k1:?}"
                );
            }
        }
    }

    #[test]
    fn external_luau_analyze_modes_behave_cleanly() {
        let valid_src = "--!strict\nlocal function f(): number return 1 end\nreturn { f = f }\n";
        let auto_cfg = ValidatorConfig {
            luau_analyze: LuauAnalyzeMode::Auto,
            check_compiler_syntax: true,
        };
        validate_script("auto.luau", valid_src, None, &auto_cfg)
            .expect("Auto mode should pass gracefully whether luau-analyze is installed or absent");

        let missing_cfg = ValidatorConfig {
            luau_analyze: LuauAnalyzeMode::ExternalCli(PathBuf::from(
                "/nonexistent/tethys-luau-analyze-bin",
            )),
            check_compiler_syntax: true,
        };
        let err = validate_script("ext.luau", valid_src, None, &missing_cfg)
            .expect_err("missing ExternalCli binary must report diagnostic");
        match err {
            ScriptError::StaticValidationFailed { diagnostics } => {
                assert!(diagnostics.iter().any(|d| d.code == "LUAU_ANALYZE_ERROR"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}
