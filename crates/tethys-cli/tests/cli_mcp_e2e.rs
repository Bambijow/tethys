//! Real `tethys` CLI subprocess End-to-End Integration Suite (`stdio` & `http` transports).
//!
//! Proves Exit Gate M1 against the compiled `tethys` binary (`env!("CARGO_BIN_EXE_tethys")`):
//! 1. `tethys mcp --project <dir> --transport stdio`:
//!    - Complete Exit Gate M1 loop (`initialize` -> `session.fork` -> `scene.patch` ->
//!      `script.put` -> `critic.check` -> `critic.play` (fails with `> 150` post-landing ticks) ->
//!      `argus.diagnose_failure` (`±0.01 m`, `<= 600` tokens) -> `script.put` (fix) ->
//!      `critic.play` (GREEN!)).
//!    - Every single line emitted on `stdout` parses strictly as valid JSON-RPC 2.0 (zero stray
//!      logs/banner/panic bytes).
//!    - Closing `stdin` (`EOF`) WITHOUT calling `session.close` exits cleanly with exit code `0`.
//!    - Zero disk writes in `<tmp_project>`.
//! 2. `tethys mcp --project <dir> --transport http --bind 127.0.0.1:0 --auth-token <secret>`:
//!    - Reads `http://127.0.0.1:<port>/mcp` from `stderr`, verifies `stdout` is 0 bytes and
//!      `stderr` NEVER contains `<secret>`.
//!    - Unauthenticated `POST /mcp` returns `401 Unauthorized`.
//!    - Authenticated `initialize` -> `project.info` -> `DELETE /mcp` returns `200`/`204`,
//!      followed by clean child termination and zero disk writes.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII temporary project directory guard ensuring zero temp-file leaks.
struct TempProjectDir {
    path: PathBuf,
}

impl TempProjectDir {
    fn create(prefix: &str, files: &BTreeMap<String, String>) -> Self {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "tethys_cli_e2e_{prefix}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).expect("create temp project dir");
        for (rel, content) in files {
            let full = dir.join(rel);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).expect("create parent dirs");
            }
            fs::write(&full, content).expect("write project file");
        }
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempProjectDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// RAII subprocess guard ensuring spawned `tethys` child processes are always reaped.
struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn as_mut(&mut self) -> &mut Child {
        self.child.as_mut().expect("child still active")
    }

    fn take(mut self) -> Child {
        self.child.take().expect("child still active")
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Deterministic on-disk snapshot proving zero disk writes.
#[allow(clippy::disallowed_types)]
fn snapshot_disk_tree(root: &Path) -> BTreeMap<String, (Vec<u8>, std::time::SystemTime)> {
    fn walk(
        base: &Path,
        curr: &Path,
        out: &mut BTreeMap<String, (Vec<u8>, std::time::SystemTime)>,
    ) {
        let mut entries: Vec<_> = fs::read_dir(curr)
            .expect("read_dir")
            .map(|e| e.expect("dir entry"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let p = entry.path();
            let meta = fs::metadata(&p).expect("metadata");
            if meta.is_dir() {
                walk(base, &p, out);
            } else {
                let rel = p
                    .strip_prefix(base)
                    .expect("strip_prefix")
                    .to_string_lossy()
                    .replace('\\', "/");
                let bytes = fs::read(&p).expect("read file");
                let mtime = meta.modified().expect("mtime");
                out.insert(rel, (bytes, mtime));
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

// =============================================================================
// Minimal Strict Pure-Std JSON Parser + Structural Token Estimator
// =============================================================================

#[derive(Clone, Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(map) => map.get(key),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        self.as_f64().map(|n| n as u64)
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> Result<JsonVal, String> {
        let mut p = Self {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing bytes at offset {}", p.pos));
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err("unterminated escape".to_owned());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("truncated \\u escape".to_owned());
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| "invalid utf8 in \\u".to_owned())?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| "invalid hex in \\u".to_owned())?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                        other => return Err(format!("invalid escape \\{}", other as char)),
                    }
                }
                _ => {
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| "invalid utf-8 in string".to_owned())?;
                    let ch = s.chars().next().ok_or("eof in string")?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("unterminated string".to_owned())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "utf8")?;
        let n: f64 = s.parse().map_err(|e| format!("bad number '{s}': {e}"))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => return Err(format!("expected ',' or ']' in array, got {other:?}")),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                other => return Err(format!("expected ',' or '}}' in object, got {other:?}")),
            }
        }
    }
}

/// Exact structural token estimator matching `tethys_argus::estimate_json_tokens`.
fn estimate_json_tokens(json: &str) -> usize {
    let bytes = json.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = 0usize;
    while i < len {
        match bytes[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'{' | b'}' | b'[' | b']' | b':' | b',' => {
                tokens += 1;
                i += 1;
            }
            b'"' => {
                let start = i + 1;
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(len);
                    } else if bytes[i] == b'"' {
                        break;
                    } else {
                        i += 1;
                    }
                }
                let inner = i.saturating_sub(start);
                tokens += 1 + (inner * 2).div_ceil(5);
                if i < len && bytes[i] == b'"' {
                    i += 1;
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                let mut has_dot_or_exp = false;
                i += 1;
                while i < len {
                    match bytes[i] {
                        b'0'..=b'9' | b'+' | b'-' => i += 1,
                        b'.' | b'e' | b'E' => {
                            has_dot_or_exp = true;
                            i += 1;
                        }
                        _ => break,
                    }
                }
                let num_bytes = i - start;
                tokens += (num_bytes * 2).div_ceil(5).max(1) + usize::from(has_dot_or_exp);
            }
            b't' if bytes[i..].starts_with(b"true") => {
                tokens += 1;
                i += 4;
            }
            b'f' if bytes[i..].starts_with(b"false") => {
                tokens += 1;
                i += 5;
            }
            b'n' if bytes[i..].starts_with(b"null") => {
                tokens += 1;
                i += 4;
            }
            _ => {
                tokens += 1;
                i += 1;
            }
        }
    }
    tokens
}

fn json_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn base_cli_project_files() -> BTreeMap<String, String> {
    let project_toml = r#"
schema_version = 1
name = "cli_mcp_e2e_platformer"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/level_01/scene.json"

[fixed_dt]
num = 1
den = 60

[input]
include_default_ui_bindings = true

[input.actions.jump]
keys = ["space"]

[scripts]
pre_physics = ["scripts/controller.luau"]
"#;
    let components_json = r#"{
        "schema_version": 1,
        "components": {
            "JumpState": {
                "fields": [
                    { "name": "jumped", "type": "bool", "default": false },
                    { "name": "jump_count", "type": "u32", "default": 0 }
                ]
            }
        }
    }"#;
    let scene_json = r#"{
        "schema_version": 1,
        "id": "level_01",
        "camera": {
            "projection": "orthographic",
            "pos": [4.0, 2.0, 12.0],
            "target": [4.0, 1.0, 0.0],
            "ortho_height": 10.0
        },
        "layers": ["world"],
        "ui": []
    }"#;
    // `ColliderFlags::STATIC == 1`.
    let world_layer = r#"{
        "schema_version": 1,
        "name": "world",
        "entities": [
            {
                "id": "ground_floor",
                "components": {
                    "Transform3D": { "pos": [4.0, -0.5, 0.0] },
                    "Collider": {
                        "shape_kind": 0,
                        "flags": 1,
                        "half_extents": [10.0, 0.5, 1.0]
                    }
                }
            }
        ]
    }"#;
    let initial_script = r#"--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
end

return M
"#;
    BTreeMap::from([
        ("project.toml".to_owned(), project_toml.to_owned()),
        (
            "schemas/components.json".to_owned(),
            components_json.to_owned(),
        ),
        (
            "scenes/level_01/scene.json".to_owned(),
            scene_json.to_owned(),
        ),
        (
            "scenes/level_01/layers/world.layer.json".to_owned(),
            world_layer.to_owned(),
        ),
        (
            "scripts/controller.luau".to_owned(),
            initial_script.to_owned(),
        ),
    ])
}

fn send_stdio_rpc(
    stdin: &mut impl Write,
    stdout: &mut BufReader<impl Read>,
    raw_json_line: &str,
) -> (String, JsonVal) {
    writeln!(stdin, "{raw_json_line}").expect("write JSON-RPC line to child stdin");
    stdin.flush().expect("flush child stdin");

    let mut line = String::new();
    let n = stdout
        .read_line(&mut line)
        .expect("read JSON-RPC response line from child stdout");
    assert!(n > 0, "unexpected EOF on child stdout");
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let parsed = JsonParser::parse(trimmed)
        .unwrap_or_else(|e| panic!("stdout line is NOT valid JSON-RPC 2.0: {e}\nline: {trimmed}"));
    assert_eq!(
        parsed.get("jsonrpc").and_then(JsonVal::as_str),
        Some("2.0"),
        "every stdout line must be JSON-RPC 2.0: {trimmed}"
    );
    (trimmed.to_owned(), parsed)
}

fn send_http(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> (u16, BTreeMap<String, String>, String) {
    let mut stream = TcpStream::connect(addr).expect("connect to CLI HTTP server");
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .expect("set_read_timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .expect("set_write_timeout");

    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(b) = body {
        req.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    if let Some(b) = body {
        req.push_str(b);
    }
    stream.write_all(req.as_bytes()).expect("write HTTP");
    stream.flush().expect("flush HTTP");

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).expect("read status");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("HTTP status code")
        .parse()
        .expect("u16 status");

    let mut hdrs = BTreeMap::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read hdr");
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }
    let mut resp_body = String::new();
    reader.read_to_string(&mut resp_body).expect("read body");
    (status, hdrs, resp_body)
}

// =============================================================================
// 1. Exit Gate M1 over real `tethys mcp --transport stdio` subprocess
// =============================================================================

#[test]
fn cli_stdio_exit_gate_m1_pure_stdout_and_clean_eof_reclamation() {
    let tmp = TempProjectDir::create("stdio_m1", &base_cli_project_files());
    let disk_before = snapshot_disk_tree(tmp.path());

    let child = Command::new(env!("CARGO_BIN_EXE_tethys"))
        .args([
            "mcp",
            "--project",
            tmp.path().to_str().expect("utf8 path"),
            "--transport",
            "stdio",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn tethys mcp stdio");

    let mut guard = ChildGuard::new(child);
    let mut stdin = guard.as_mut().stdin.take().expect("child stdin");
    let stdout_pipe = guard.as_mut().stdout.take().expect("child stdout");
    let mut stdout = BufReader::new(stdout_pipe);

    // 1. `initialize`
    let (_, init_rpc) = send_stdio_rpc(
        &mut stdin,
        &mut stdout,
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"cli-stdio-e2e","version":"1.0"}}}"#,
    );
    assert!(init_rpc.get("result").is_some());

    // 2. `session.fork`
    let (_, fork_rpc) = send_stdio_rpc(
        &mut stdin,
        &mut stdout,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"session.fork","arguments":{}}}"#,
    );
    let session_id = fork_rpc
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .and_then(|s| s.get("session_id"))
        .and_then(JsonVal::as_str)
        .expect("session_id")
        .to_owned();

    // 3. `scene.patch` (adds solid `target_ledge` + dynamic `player`)
    let patch_req = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"scene.patch","arguments":{{"session_id":{},"ops":[{{"op":"spawn_entity","entity":"target_ledge","components":{{"Transform3D":{{"pos":[7.5,1.5,0.0]}},"Collider":{{"shape_kind":0,"flags":1,"half_extents":[1.5,0.5,1.0]}}}}}},{{"op":"spawn_entity","entity":"player","components":{{"Transform3D":{{"pos":[2.0,0.5,0.0]}},"RigidBody":{{"body_type":0,"linear_damping":0.0,"gravity_scale":1.0}},"Collider":{{"shape_kind":0,"half_extents":[0.5,0.5,0.5]}},"JumpState":{{"jumped":false,"jump_count":0}}}}}}]}}}}}}"#,
        json_escape(&session_id)
    );
    let (_, patch_rpc) = send_stdio_rpc(&mut stdin, &mut stdout, &patch_req);
    assert_eq!(
        patch_rpc
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(JsonVal::as_bool),
        Some(false)
    );

    // 4. `script.put` (intentionally too-short jump)
    let short_luau = r#"--!strict
local M = {}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        world:query({ "RigidBody", "JumpState" }, function(batch)
            for i = 0, batch.count - 1 do
                local jbuf = batch.JumpState.buffer
                local jbase: number = i * batch.JumpState.stride
                if buffer.readu8(jbuf, jbase + batch.JumpState.offsets.jumped) == 0 then
                    local rbuf = batch.RigidBody.buffer
                    local rbase: number = i * batch.RigidBody.stride
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_x, 2.6)
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_y, 5.4)
                    buffer.writeu8(jbuf, jbase + batch.JumpState.offsets.jumped, 1)
                end
            end
        end)
    end
end

return M
"#;
    let put1_req = format!(
        r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"script.put","arguments":{{"session_id":{},"path":"scripts/controller.luau","source":{}}}}}}}"#,
        json_escape(&session_id),
        json_escape(short_luau)
    );
    let (_, put1_rpc) = send_stdio_rpc(&mut stdin, &mut stdout, &put1_req);
    assert_eq!(
        put1_rpc
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .and_then(|s| s.get("validated"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // 5. `critic.check`
    let chk_req = format!(
        r#"{{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"critic.check","arguments":{{"session_id":{}}}}}}}"#,
        json_escape(&session_id)
    );
    let (_, chk_rpc) = send_stdio_rpc(&mut stdin, &mut stdout, &chk_req);
    assert_eq!(
        chk_rpc
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .and_then(|s| s.get("ok"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // 6. `critic.play` (fails `reach_ledge` with > 150 post-landing ticks)
    let max_ticks = 260u64;
    let play_req = format!(
        r#"{{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{{"name":"critic.play","arguments":{{"session_id":{},"scenario":{{"kind":"timeline","entries":[{{"tick_start":2,"tick_end":4,"action":"jump"}}]}},"seeds":[42],"max_ticks":{max_ticks},"invariants":[{{"kind":"reach_entity_or_zone","id":"reach_ledge","entity":"player","target_entity":"target_ledge","before_tick":{max_ticks}}}]}}}}}}"#,
        json_escape(&session_id)
    );
    let (_, play1_rpc) = send_stdio_rpc(&mut stdin, &mut stdout, &play_req);
    let play1_sc = play1_rpc
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .expect("play1 structuredContent");
    assert_eq!(
        play1_sc.get("passed").and_then(JsonVal::as_bool),
        Some(false)
    );
    let run_id = play1_sc
        .get("run_id")
        .and_then(JsonVal::as_str)
        .expect("run_id")
        .to_owned();

    // 7. `argus.diagnose_failure` (asserts `±0.01 m` & `<= 600` tokens)
    let diag_req = format!(
        r#"{{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{{"name":"argus.diagnose_failure","arguments":{{"session_id":{},"run_id":{},"assertion_id":"reach_ledge"}}}}}}"#,
        json_escape(&session_id),
        json_escape(&run_id)
    );
    let (_, diag_rpc) = send_stdio_rpc(&mut stdin, &mut stdout, &diag_req);
    let diag_text = diag_rpc
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(JsonVal::as_arr)
        .and_then(|a| a.first())
        .and_then(|c| c.get("text"))
        .and_then(JsonVal::as_str)
        .expect("diagnose_failure text content");
    let diag_tokens = estimate_json_tokens(diag_text);
    assert!(
        diag_tokens <= 600,
        "diagnose_failure must be <= 600 tokens, got {diag_tokens}"
    );
    let diag_sc = diag_rpc
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .expect("diag structuredContent");
    let closest = diag_sc
        .get("reach")
        .and_then(|r| r.get("closest_approach"))
        .expect("closest_approach");
    let t_closest = closest.get("tick").and_then(JsonVal::as_u64).expect("tick");
    assert!(
        t_closest < max_ticks - 120,
        "t_closest ({t_closest}) must be strictly outside [fail_tick - 120, fail_tick]"
    );
    let mover_x = closest
        .get("mover_pos")
        .and_then(JsonVal::as_arr)
        .and_then(|a| a.first())
        .and_then(JsonVal::as_f64)
        .expect("mover_pos.x");
    let missing_h = closest
        .get("missing_horizontal_m")
        .and_then(JsonVal::as_f64)
        .expect("missing_horizontal_m");
    let expected_missing_h = (6.0 - (mover_x + 0.5)).max(0.0);
    assert!(
        (missing_h - expected_missing_h).abs() <= 0.01,
        "missing_horizontal_m ({missing_h}) must match ground truth ({expected_missing_h}) within ±0.01 m"
    );

    // 8. `script.put` (fix jump velocity)
    let fixed_vx = 2.6 + missing_h + 1.5;
    let fixed_luau = format!(
        r#"--!strict
local M = {{}}

function M.on_pre_physics(world: World, _cmd: CommandBuffer): ()
    if tethys.input.just_pressed("jump") then
        world:query({{ "RigidBody", "JumpState" }}, function(batch)
            for i = 0, batch.count - 1 do
                local jbuf = batch.JumpState.buffer
                local jbase: number = i * batch.JumpState.stride
                if buffer.readu8(jbuf, jbase + batch.JumpState.offsets.jumped) == 0 then
                    local rbuf = batch.RigidBody.buffer
                    local rbase: number = i * batch.RigidBody.stride
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_x, {fixed_vx:.2})
                    buffer.writef32(rbuf, rbase + batch.RigidBody.offsets.linear_velocity_y, 7.6)
                    buffer.writeu8(jbuf, jbase + batch.JumpState.offsets.jumped, 1)
                end
            end
        end)
    end
end

return M
"#
    );
    let put2_req = format!(
        r#"{{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{{"name":"script.put","arguments":{{"session_id":{},"path":"scripts/controller.luau","source":{}}}}}}}"#,
        json_escape(&session_id),
        json_escape(&fixed_luau)
    );
    let (_, put2_rpc) = send_stdio_rpc(&mut stdin, &mut stdout, &put2_req);
    assert_eq!(
        put2_rpc
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .and_then(|s| s.get("validated"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // 9. `critic.play` -> GREEN!
    let play2_req = play_req.replace(r#""id":6"#, r#""id":9"#);
    let (_, play2_rpc) = send_stdio_rpc(&mut stdin, &mut stdout, &play2_req);
    assert_eq!(
        play2_rpc
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .and_then(|s| s.get("passed"))
            .and_then(JsonVal::as_bool),
        Some(true),
        "patched jump must pass reach_ledge GREEN"
    );

    // Close `stdin` (EOF) WITHOUT calling `session.close`!
    drop(stdin);

    // Ensure ZERO trailing stray bytes on `stdout` before EOF!
    let mut leftover_stdout = String::new();
    stdout
        .read_to_string(&mut leftover_stdout)
        .expect("drain stdout");
    assert!(
        leftover_stdout.is_empty(),
        "stdout must contain zero stray bytes after final JSON-RPC response, got: {leftover_stdout:?}"
    );

    let mut child = guard.take();
    let status = child.wait().expect("wait on stdio child");
    assert_eq!(
        status.code(),
        Some(0),
        "tethys mcp stdio must exit cleanly with code 0 on stdin EOF"
    );

    assert_eq!(
        snapshot_disk_tree(tmp.path()),
        disk_before,
        "CLI stdio session must perform zero disk writes"
    );
}

// =============================================================================
// 2. Real `tethys mcp --transport http --bind 127.0.0.1:0 --auth-token <secret>`
// =============================================================================

#[test]
fn cli_http_subprocess_auth_redaction_stdout_purity_and_delete_mcp() {
    let tmp = TempProjectDir::create("http_subproc", &base_cli_project_files());
    let disk_before = snapshot_disk_tree(tmp.path());
    let secret = "super-secret-cli-bearer-token-9999";

    let child = Command::new(env!("CARGO_BIN_EXE_tethys"))
        .args([
            "mcp",
            "--project",
            tmp.path().to_str().expect("utf8 path"),
            "--transport",
            "http",
            "--bind",
            "127.0.0.1:0",
            "--auth-token",
            secret,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn tethys mcp http");

    let mut guard = ChildGuard::new(child);
    let mut stdout_pipe = guard.as_mut().stdout.take().expect("http stdout");
    let stderr_pipe = guard.as_mut().stderr.take().expect("http stderr");
    let mut stderr_reader = BufReader::new(stderr_pipe);

    // Read listening line `tethys-mcp listening on http://127.0.0.1:<port>/mcp` from `stderr`.
    let mut first_err_line = String::new();
    stderr_reader
        .read_line(&mut first_err_line)
        .expect("read listening URL from stderr");
    assert!(
        !first_err_line.contains(secret),
        "stderr MUST NEVER leak auth secret"
    );
    let url_start = first_err_line
        .find("http://127.0.0.1:")
        .unwrap_or_else(|| panic!("expected listening URL on stderr, got: {first_err_line:?}"));
    let url = first_err_line[url_start..].trim();
    let host_port = url
        .strip_prefix("http://")
        .and_then(|s| s.strip_suffix("/mcp"))
        .unwrap_or_else(|| panic!("unexpected listening URL format: {url:?}"));
    let addr: SocketAddr = host_port.parse().expect("parse SocketAddr");

    // 1. Unauthenticated POST /mcp -> 401 Unauthorized.
    let init_body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"http-cli-e2e","version":"1.0"}}}"#;
    let (unauth_status, _, _) = send_http(
        addr,
        "POST",
        "/mcp",
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/json"),
        ],
        Some(init_body),
    );
    assert_eq!(
        unauth_status, 401,
        "unauthenticated POST /mcp must return 401 Unauthorized"
    );

    // 2. Authenticated `initialize` -> `project.info` -> `DELETE /mcp`.
    let auth_header = format!("Bearer {secret}");
    let (init_status, init_hdrs, init_resp_body) = send_http(
        addr,
        "POST",
        "/mcp",
        &[
            ("Authorization", &auth_header),
            ("Content-Type", "application/json"),
            ("Accept", "application/json"),
        ],
        Some(init_body),
    );
    assert_eq!(init_status, 200, "authenticated initialize must return 200");
    let _ = JsonParser::parse(&init_resp_body).expect("valid initialize JSON");
    let mcp_sid = init_hdrs
        .get("mcp-session-id")
        .expect("Mcp-Session-Id header")
        .clone();

    let info_body = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"project.info","arguments":{}}}"#;
    let (info_status, _, info_resp_body) = send_http(
        addr,
        "POST",
        "/mcp",
        &[
            ("Authorization", &auth_header),
            ("Mcp-Session-Id", &mcp_sid),
            ("Content-Type", "application/json"),
            ("Accept", "application/json"),
        ],
        Some(info_body),
    );
    assert_eq!(info_status, 200);
    let info_json = JsonParser::parse(&info_resp_body).expect("valid project.info JSON");
    assert_eq!(
        info_json
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .and_then(|s| s.get("name"))
            .and_then(JsonVal::as_str),
        Some("cli_mcp_e2e_platformer")
    );

    let (del_status, _, _) = send_http(
        addr,
        "DELETE",
        "/mcp",
        &[
            ("Authorization", &auth_header),
            ("Mcp-Session-Id", &mcp_sid),
        ],
        None,
    );
    assert!(
        del_status == 200 || del_status == 204,
        "DELETE /mcp must return 200 or 204, got {del_status}"
    );

    // Cleanly terminate child process and verify stdout == 0 bytes and stderr never leaked secret.
    let mut child = guard.take();
    let _ = child.kill();
    let _ = child.wait();

    let mut stdout_bytes = Vec::new();
    stdout_pipe
        .read_to_end(&mut stdout_bytes)
        .expect("read child stdout");
    assert!(
        stdout_bytes.is_empty(),
        "HTTP subprocess stdout must be 0 bytes, got {} bytes",
        stdout_bytes.len()
    );

    let mut rest_stderr = String::new();
    stderr_reader
        .read_to_string(&mut rest_stderr)
        .expect("read remaining stderr");
    let full_stderr = format!("{first_err_line}{rest_stderr}");
    assert!(
        !full_stderr.contains(secret),
        "stderr MUST NEVER contain auth secret"
    );

    assert_eq!(
        snapshot_disk_tree(tmp.path()),
        disk_before,
        "CLI HTTP subprocess must perform zero disk writes"
    );
}
