//! Hermetic, comment- and string-aware lexical pre-scanner for `Slang-Core` WebGPU Core
//! portability.
//!
//! Normalizes `\r\n` -> `\n` (1:1 line preservation), tracks exact 1-based line numbers across
//! multi-line comments and `\` line continuations, and rejects:
//! - External `#include`, `import`, `__include`, `__import`, `implementing`, and `__implementing`
//!   module-composition directives (`ERR_SLANG_INCLUDE_FORBIDDEN`)
//! - `Slang-RT` ray-tracing stages and types (`ERR_SLANG_UNSUPPORTED_PROFILE`)
//! - Non-WebGPU constructs (`double`/`float64_t`, `[[vk::push_constant]]`, `Wave*` subgroup
//!   intrinsics, `NonUniformResourceIndex`, unsized descriptor arrays, 64-bit atomics,
//!   `globallycoherent`, geometry/tessellation/mesh shader stages) (`ERR_SLANG_NON_PORTABLE_WEBGPU`).

use crate::shader::model::{
    ERR_SLANG_INCLUDE_FORBIDDEN, ERR_SLANG_NON_PORTABLE_WEBGPU, ERR_SLANG_UNSUPPORTED_PROFILE,
    ShaderDiagnostic,
};
use crate::shader::prelude::normalize_shader_line_endings;

#[derive(Clone, Debug, Eq, PartialEq)]
enum TokenKind {
    Ident(String),
    StringLit(String),
    Hash,
    DoubleColon,
    Punct(char),
}

#[derive(Clone, Debug)]
struct LexToken {
    kind: TokenKind,
    line: u32,
    at_line_start: bool,
}

const FORBIDDEN_MODULE_COMPOSITION_IDENTIFIERS: &[&str] =
    &["__include", "__import", "__implementing"];

const SLANG_RT_IDENTIFIERS: &[&str] = &[
    "RayQuery",
    "RaytracingAccelerationStructure",
    "TraceRay",
    "ReportHit",
    "CallShader",
    "AcceptHitAndEndSearch",
    "IgnoreHit",
];

const SLANG_RT_SHADER_STAGES: &[&str] = &[
    "raygeneration",
    "miss",
    "closesthit",
    "anyhit",
    "intersection",
    "callable",
];

const NON_WEBGPU_SHADER_STAGES: &[&str] = &["geometry", "hull", "domain", "mesh", "amplification"];

const NON_WEBGPU_IDENTIFIERS: &[&str] = &[
    "double",
    "float64_t",
    "double2",
    "double3",
    "double4",
    "double2x2",
    "double3x3",
    "double4x4",
    "NonUniformResourceIndex",
    "globallycoherent",
];

const INT64_ATOMIC_INTRINSICS: &[&str] = &[
    "InterlockedAdd64",
    "InterlockedMin64",
    "InterlockedMax64",
    "InterlockedAnd64",
    "InterlockedOr64",
    "InterlockedXor64",
    "InterlockedExchange64",
    "InterlockedCompareExchange64",
    "InterlockedCompareStore64",
];

const DESCRIPTOR_RESOURCE_TYPES: &[&str] = &[
    "Texture1D",
    "Texture1DArray",
    "Texture2D",
    "Texture2DArray",
    "Texture2DMS",
    "Texture2DMSArray",
    "Texture3D",
    "TextureCube",
    "TextureCubeArray",
    "RWTexture1D",
    "RWTexture2D",
    "RWTexture2DArray",
    "RWTexture3D",
    "SamplerState",
    "SamplerComparisonState",
    "ConstantBuffer",
    "StructuredBuffer",
    "RWStructuredBuffer",
    "ByteAddressBuffer",
    "RWByteAddressBuffer",
];

fn is_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_'
}

fn is_ident_continue(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn tokenize_slang(source: &str) -> Vec<LexToken> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0_usize;
    let mut line: u32 = 1;
    let mut at_line_start = true;
    let mut tokens = Vec::new();

    while i < len {
        let b = bytes[i];

        // Newline
        if b == b'\n' {
            line = line.saturating_add(1);
            at_line_start = true;
            i += 1;
            continue;
        }

        // Backslash line continuation (`\` followed by `\n`)
        if b == b'\\' && i + 1 < len && bytes[i + 1] == b'\n' {
            line = line.saturating_add(1);
            i += 2;
            continue;
        }

        // Horizontal whitespace
        if b == b' ' || b == b'\t' || b == 0x0b || b == 0x0c {
            i += 1;
            continue;
        }

        // Line comment `// ...`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                if bytes[i] == b'\\' && i + 1 < len && bytes[i + 1] == b'\n' {
                    line = line.saturating_add(1);
                    i += 2;
                    continue;
                }
                i += 1;
            }
            continue;
        }

        // Block comment `/* ... */`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i < len {
                if bytes[i] == b'\n' {
                    line = line.saturating_add(1);
                    i += 1;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    i += 2;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // Double-quoted string literal
        if b == b'"' {
            let start_line = line;
            let was_line_start = at_line_start;
            at_line_start = false;
            i += 1;
            let mut val = String::new();
            while i < len {
                let c = bytes[i];
                if c == b'\\' && i + 1 < len {
                    if let Some(ch) = source[i + 1..].chars().next() {
                        if ch == '\n' {
                            line = line.saturating_add(1);
                        } else {
                            val.push(ch);
                        }
                        i += 1 + ch.len_utf8();
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if c == b'"' {
                    i += 1;
                    break;
                }
                if c == b'\n' {
                    line = line.saturating_add(1);
                    i += 1;
                    break;
                }
                let ch = source[i..].chars().next().unwrap_or('\0');
                val.push(ch);
                i += ch.len_utf8();
            }
            tokens.push(LexToken {
                kind: TokenKind::StringLit(val),
                line: start_line,
                at_line_start: was_line_start,
            });
            continue;
        }

        // Single-quoted character literal (skip contents cleanly)
        if b == b'\'' {
            at_line_start = false;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    if let Some(ch) = source[i + 1..].chars().next() {
                        if ch == '\n' {
                            line = line.saturating_add(1);
                        }
                        i += 1 + ch.len_utf8();
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if bytes[i] == b'\'' {
                    i += 1;
                    break;
                }
                if bytes[i] == b'\n' {
                    line = line.saturating_add(1);
                    i += 1;
                    break;
                }
                let ch = source[i..].chars().next().unwrap_or('\0');
                i += ch.len_utf8();
            }
            continue;
        }

        let start_line = line;
        let was_line_start = at_line_start;
        at_line_start = false;

        // `#` preprocessor token
        if b == b'#' {
            tokens.push(LexToken {
                kind: TokenKind::Hash,
                line: start_line,
                at_line_start: was_line_start,
            });
            i += 1;
            continue;
        }

        // `::` scope operator
        if b == b':' && i + 1 < len && bytes[i + 1] == b':' {
            tokens.push(LexToken {
                kind: TokenKind::DoubleColon,
                line: start_line,
                at_line_start: was_line_start,
            });
            i += 2;
            continue;
        }

        // Identifier
        let ch = source[i..].chars().next().unwrap_or('\0');
        if is_ident_start(ch) {
            let mut ident = String::new();
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len && bytes[i + 1] == b'\n' {
                    line = line.saturating_add(1);
                    i += 2;
                    continue;
                }
                let next_ch = source[i..].chars().next().unwrap_or('\0');
                if is_ident_continue(next_ch) {
                    ident.push(next_ch);
                    i += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(LexToken {
                kind: TokenKind::Ident(ident),
                line: start_line,
                at_line_start: was_line_start,
            });
            continue;
        }

        // Single-character punctuation
        if ch.is_ascii_punctuation() {
            tokens.push(LexToken {
                kind: TokenKind::Punct(ch),
                line: start_line,
                at_line_start: was_line_start,
            });
        }
        i += ch.len_utf8();
    }

    tokens
}

fn is_wave_intrinsic(ident: &str) -> bool {
    ident.starts_with("Wave") && ident.len() > 4 && ident.as_bytes()[4].is_ascii_uppercase()
}

fn is_int64_type(ident: &str) -> bool {
    matches!(ident, "int64_t" | "uint64_t")
}

/// Scans `user_source` for forbidden `#include`/`import` directives, `Slang-RT` constructs, and
/// non-portable non-WebGPU constructs while ignoring comments and string literal payloads.
///
/// Always reports exact 1-based line numbers after normalizing `\r\n` -> `\n`.
pub fn scan_slang_core_portability(path: &str, user_source: &str) -> Vec<ShaderDiagnostic> {
    let normalized = normalize_shader_line_endings(user_source);
    let tokens = tokenize_slang(&normalized);
    let mut diagnostics = Vec::new();

    let mut i = 0_usize;
    while i < tokens.len() {
        let tok = &tokens[i];

        // 1. Preprocessor `#include`
        if tok.kind == TokenKind::Hash
            && tok.at_line_start
            && let Some(next) = tokens.get(i + 1)
            && let TokenKind::Ident(ref directive) = next.kind
            && directive == "include"
        {
            diagnostics.push(ShaderDiagnostic::error(
                ERR_SLANG_INCLUDE_FORBIDDEN,
                path,
                Some(tok.line),
                "forbidden preprocessor `#include` directive in Slang-Core shader",
                Some(
                    "Slang-Core shaders are self-contained single-file modules; external #include and import are forbidden."
                        .to_owned(),
                ),
            ));
            i += 2;
            continue;
        }

        // 2. `[shader("<stage>")]` attribute inspection
        if tok.kind == TokenKind::Punct('[')
            && let Some(t1) = tokens.get(i + 1)
            && let TokenKind::Ident(ref attr_name) = t1.kind
            && attr_name == "shader"
            && let Some(t2) = tokens.get(i + 2)
            && t2.kind == TokenKind::Punct('(')
            && let Some(t3) = tokens.get(i + 3)
            && let TokenKind::StringLit(ref stage_str) = t3.kind
        {
            let stage_lower = stage_str.to_ascii_lowercase();
            if SLANG_RT_SHADER_STAGES.contains(&stage_lower.as_str()) {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_UNSUPPORTED_PROFILE,
                    path,
                    Some(tok.line),
                    format!(
                        "ray-tracing shader stage `[shader(\"{stage_str}\")]` belongs to Slang-RT and is not supported in Slang-Core"
                    ),
                    Some(
                        "Use only WebGPU Core shader stages: `vertex`, `fragment`, or `compute`."
                            .to_owned(),
                    ),
                ));
            } else if NON_WEBGPU_SHADER_STAGES.contains(&stage_lower.as_str()) {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_NON_PORTABLE_WEBGPU,
                    path,
                    Some(tok.line),
                    format!(
                        "shader stage `[shader(\"{stage_str}\")]` is not supported in WebGPU Core"
                    ),
                    Some(
                        "Use only WebGPU Core shader stages: `vertex`, `fragment`, or `compute`."
                            .to_owned(),
                    ),
                ));
            }
            i += 4;
            continue;
        }

        // 3. `[[vk::push_constant]]` / `vk::push_constant`
        if let TokenKind::Ident(ref id) = tok.kind
            && id == "vk"
            && tokens
                .get(i + 1)
                .is_some_and(|t| t.kind == TokenKind::DoubleColon)
            && let Some(t2) = tokens.get(i + 2)
            && let TokenKind::Ident(ref attr) = t2.kind
            && attr == "push_constant"
        {
            diagnostics.push(ShaderDiagnostic::error(
                ERR_SLANG_NON_PORTABLE_WEBGPU,
                path,
                Some(tok.line),
                "`vk::push_constant` is not portable to WebGPU Core",
                Some(
                    "Use uniform buffers bound through SharedPipelineLayouts instead of push constants."
                        .to_owned(),
                ),
            ));
            i += 3;
            continue;
        }

        if let TokenKind::Ident(ref id) = tok.kind {
            // 4a. Unconditionally forbidden Slang module-composition identifiers (`__include`,
            //     `__import`, `__implementing`)
            if FORBIDDEN_MODULE_COMPOSITION_IDENTIFIERS.contains(&id.as_str()) {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_INCLUDE_FORBIDDEN,
                    path,
                    Some(tok.line),
                    format!("forbidden `{id}` module composition directive in Slang-Core shader"),
                    Some(
                        "Slang-Core shaders are self-contained single-file modules; external #include, import, __include, __import, implementing, and __implementing are forbidden."
                            .to_owned(),
                    ),
                ));
                i += 1;
                continue;
            }

            // 4b. Module `import` / `implementing` directive (avoid false positive on member access)
            if id == "import" || id == "implementing" {
                let preceded_by_member_op = i > 0
                    && matches!(
                        tokens[i - 1].kind,
                        TokenKind::Punct('.') | TokenKind::DoubleColon
                    );
                let followed_by_value_op = tokens.get(i + 1).is_some_and(|t| {
                    matches!(
                        t.kind,
                        TokenKind::Punct('(') | TokenKind::Punct('=') | TokenKind::Punct(':')
                    )
                });
                if !preceded_by_member_op && !followed_by_value_op {
                    diagnostics.push(ShaderDiagnostic::error(
                        ERR_SLANG_INCLUDE_FORBIDDEN,
                        path,
                        Some(tok.line),
                        format!("forbidden `{id}` statement in Slang-Core shader"),
                        Some(
                            "Slang-Core shaders are self-contained single-file modules; external #include, import, __include, __import, implementing, and __implementing are forbidden."
                                .to_owned(),
                        ),
                    ));
                    i += 1;
                    continue;
                }
            }

            // 5. `Slang-RT` identifiers
            if SLANG_RT_IDENTIFIERS.contains(&id.as_str()) {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_UNSUPPORTED_PROFILE,
                    path,
                    Some(tok.line),
                    format!("Slang-RT construct `{id}` is outside the portable Slang-Core profile"),
                    Some(
                        "Remove ray-tracing intrinsics/types to stay within portable WebGPU Core."
                            .to_owned(),
                    ),
                ));
                i += 1;
                continue;
            }

            // 6. Non-WebGPU scalar/qualifier identifiers
            if NON_WEBGPU_IDENTIFIERS.contains(&id.as_str()) {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_NON_PORTABLE_WEBGPU,
                    path,
                    Some(tok.line),
                    format!("construct `{id}` is not supported in WebGPU Core"),
                    Some(
                        "Use 32-bit `float`/`float4` types and uniform/static WebGPU Core bindings."
                            .to_owned(),
                    ),
                ));
                i += 1;
                continue;
            }

            // 7. `Wave*` subgroup intrinsics
            if is_wave_intrinsic(id) {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_NON_PORTABLE_WEBGPU,
                    path,
                    Some(tok.line),
                    format!("subgroup intrinsic `{id}` is not portable to WebGPU Core"),
                    Some(
                        "Avoid `Wave*` subgroup intrinsics or emulate reductions with workgroup shared memory."
                            .to_owned(),
                    ),
                ));
                i += 1;
                continue;
            }

            // 8. 64-bit integer atomics (`Interlocked*64` or `Atomic<int64_t|uint64_t>`)
            if INT64_ATOMIC_INTRINSICS.contains(&id.as_str()) {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_NON_PORTABLE_WEBGPU,
                    path,
                    Some(tok.line),
                    format!("64-bit atomic intrinsic `{id}` is not supported in WebGPU Core"),
                    Some("Use 32-bit `uint`/`int` atomics only.".to_owned()),
                ));
                i += 1;
                continue;
            }
            if id == "Atomic"
                && tokens
                    .get(i + 1)
                    .is_some_and(|t| t.kind == TokenKind::Punct('<'))
                && let Some(t2) = tokens.get(i + 2)
                && let TokenKind::Ident(ref inner_ty) = t2.kind
                && is_int64_type(inner_ty)
            {
                diagnostics.push(ShaderDiagnostic::error(
                    ERR_SLANG_NON_PORTABLE_WEBGPU,
                    path,
                    Some(tok.line),
                    format!(
                        "64-bit atomic type `Atomic<{inner_ty}>` is not supported in WebGPU Core"
                    ),
                    Some("Use `Atomic<uint>` or `Atomic<int>` (32-bit atomics).".to_owned()),
                ));
                i += 3;
                continue;
            }

            // 9. Unsized descriptor arrays (`Texture2D name[]`, `Texture2D<float4> name[]`, `SamplerState s[]`, ...)
            if DESCRIPTOR_RESOURCE_TYPES.contains(&id.as_str()) {
                let mut cursor = i + 1;
                if tokens
                    .get(cursor)
                    .is_some_and(|t| t.kind == TokenKind::Punct('<'))
                {
                    let mut depth: i32 = 1;
                    cursor += 1;
                    while cursor < tokens.len() && depth > 0 {
                        match tokens[cursor].kind {
                            TokenKind::Punct('<') => depth += 1,
                            TokenKind::Punct('>') => depth -= 1,
                            _ => {}
                        }
                        cursor += 1;
                    }
                }
                if let Some(name_tok) = tokens.get(cursor)
                    && matches!(name_tok.kind, TokenKind::Ident(_))
                    && tokens
                        .get(cursor + 1)
                        .is_some_and(|t| t.kind == TokenKind::Punct('['))
                    && tokens
                        .get(cursor + 2)
                        .is_some_and(|t| t.kind == TokenKind::Punct(']'))
                {
                    diagnostics.push(ShaderDiagnostic::error(
                        ERR_SLANG_NON_PORTABLE_WEBGPU,
                        path,
                        Some(tok.line),
                        format!(
                            "unsized descriptor array `{id} ...[]` is not supported in WebGPU Core"
                        ),
                        Some(
                            "Bind fixed SharedPipelineLayouts texture/sampler slots rather than bindless descriptor arrays."
                                .to_owned(),
                        ),
                    ));
                }
            }
        }

        i += 1;
    }

    diagnostics
}
