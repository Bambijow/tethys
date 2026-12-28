//! Command-line entry point (`tethys`) for Tethys workspace validation, simulation, and MCP hosting.

#![deny(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt;
use std::io::{self, Write};
use std::panic::PanicHookInfo;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use tethys_argus::{
    CheckOptions, CheckSeverity, PlayBudgets, PlayRequest, PlayScenario, RecordedRun,
    critic_check_with_assets_and_shaders, critic_play_with_assets,
};
use tethys_assets::{AssetCatalog, atomic_write_bytes};
use tethys_mcp::screenshot::{ScreenshotRequestData, build_and_validate_render_camera_for_world};
use tethys_mcp::{
    DEFAULT_HTTP_BIND, DEFAULT_HTTP_MAX_CONNECTIONS, DEFAULT_HTTP_READ_TIMEOUT_MS,
    DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_MS, DEFAULT_HTTP_WRITE_TIMEOUT_MS,
    DEFAULT_MAX_RUNS_PER_SESSION, DEFAULT_MAX_SESSIONS, DEFAULT_SCREENSHOT_HEIGHT,
    DEFAULT_SCREENSHOT_WIDTH, HttpServerConfig, McpResult, OffscreenScreenshotEngine, SessionPool,
    SharedProjectBase, SlangPreFlightValidator, collect_project_slang_shaders,
    prepare_gpu_budget_tick_requests, serve_http, serve_stdio,
};
use tethys_player::{
    DEFAULT_PLAYER_HEIGHT, DEFAULT_PLAYER_WIDTH, MonotonicTimer, PlayerLaunchConfig,
    load_project_scripts, run_headless, run_windowed,
};
use tethys_render::{
    AdapterPreference, ArgusOverlayKind, DebugView, ScreenshotFormat, SlangShaderCache,
};
use tethys_scene::ProjectWorkspace;

/// Environment variable read as a fallback when `--auth-token` is omitted.
const AUTH_TOKEN_ENV_VAR: &str = "TETHYS_MCP_AUTH_TOKEN";

/// Package version reported by `tethys --version`.
const CLI_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Exit code for successful execution.
const EXIT_OK: u8 = 0;

/// Exit code for runtime failures (project load, bind, I/O).
const EXIT_RUNTIME_ERROR: u8 = 1;

/// Exit code for CLI argument/usage errors.
const EXIT_USAGE_ERROR: u8 = 2;

/// Placeholder rendered in place of configured authentication secrets.
const REDACTED_MARKER: &str = "[REDACTED]";

const TOP_LEVEL_USAGE: &str = "\
Usage: tethys <COMMAND> [OPTIONS]

Commands:
  check      Validate project scenes, scripts, assets, and Frame-0 geometry
  mcp        Run the Tethys Model Context Protocol (MCP) server
  play       Launch the interactive Tethys player (or headless verification runner)

Options:
  -h, --help       Print help information
  -V, --version    Print version information
";

const CHECK_USAGE: &str = "\
Usage: tethys check [OPTIONS]

Options:
  --project <dir>    Project directory to validate (default: .)
  --json             Emit structured JSON CheckReport
  -h, --help         Print help information
";

const PLAY_USAGE: &str = "\
Usage: tethys play [OPTIONS]

Options:
  --project <dir>           Project directory to load (default: .)
  --scene <path-or-id>      Scene path or semantic ID to open (optional)
  --replay <path>           Path to a .tethys-replay file to load (optional)
  --changeset <path>        Path to a staged *.changeset.json file (optional)
  --seed <u64>              Deterministic simulation RNG seed (default: 0)
  --width <px>              Window or offscreen width in pixels (default: 1280, >= 1)
  --height <px>             Window or offscreen height in pixels (default: 720, >= 1)
  --software                Force software fallback adapter (Lavapipe)
  --headless                Run headless verification without opening a window
  --contracts <path>        Path to a *.play.json file or directory of *.play.json contracts
  --screenshot-out <path>   Capture a headless PNG screenshot to <path>
  --screenshot-tick <u64>   Target simulation tick for --screenshot-out (optional)
  --overlays <csv>          Comma-separated overlays (set_of_mark,colliders,velocities,navmesh,none)
  --headless-frames <n>     Run headlessly for <n> frames (>= 1) and print summary
  -h, --help                Print help information
";

const MCP_USAGE: &str = "\
Usage: tethys mcp [OPTIONS]

Options:
  --project <dir>                  Project directory to load (default: .)
  --transport <stdio|http>         MCP transport mode (default: stdio)
  --bind <host:port>               HTTP bind address (default: 127.0.0.1:8787)
  --auth-token <token>             Bearer auth token for HTTP mode (or TETHYS_MCP_AUTH_TOKEN)
  --max-sessions <n>               Maximum concurrent simulation sessions (default: 32, >= 1)
  --max-connections <n>            Maximum concurrent HTTP/SSE connections (default: 64, >= 1)
  --read-timeout-ms <ms>           HTTP socket read timeout in milliseconds (default: 30000)
  --write-timeout-ms <ms>          HTTP socket write timeout in milliseconds (default: 30000)
  --session-idle-timeout-ms <ms>   HTTP session idle expiry in milliseconds (default: 300000)
  -h, --help                       Print help information
";

/// Supported MCP transport modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TransportKind {
    /// Newline-delimited JSON-RPC 2.0 over `stdin`/`stdout`.
    Stdio,
    /// Hardened Streamable HTTP/1.1 & SSE server on `/mcp`.
    Http,
}

/// Parsed CLI configuration for `tethys mcp`.
#[derive(Clone, PartialEq, Eq)]
struct McpCliArgs {
    project: PathBuf,
    transport: TransportKind,
    bind: String,
    auth_token: Option<String>,
    max_sessions: usize,
    max_connections: usize,
    read_timeout_ms: u64,
    write_timeout_ms: u64,
    session_idle_timeout_ms: u64,
}

impl McpCliArgs {
    fn to_http_config(&self) -> HttpServerConfig {
        HttpServerConfig {
            bind: self.bind.clone(),
            auth_token: self.auth_token.clone(),
            max_connections: self.max_connections,
            read_timeout_ms: self.read_timeout_ms,
            write_timeout_ms: self.write_timeout_ms,
            session_idle_timeout_ms: self.session_idle_timeout_ms,
            ..HttpServerConfig::default()
        }
    }
}

impl fmt::Debug for McpCliArgs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_auth: Option<&str> = self.auth_token.as_deref().map(|_| REDACTED_MARKER);
        f.debug_struct("McpCliArgs")
            .field("project", &self.project)
            .field("transport", &self.transport)
            .field("bind", &self.bind)
            .field("auth_token", &redacted_auth)
            .field("max_sessions", &self.max_sessions)
            .field("max_connections", &self.max_connections)
            .field("read_timeout_ms", &self.read_timeout_ms)
            .field("write_timeout_ms", &self.write_timeout_ms)
            .field("session_idle_timeout_ms", &self.session_idle_timeout_ms)
            .finish()
    }
}

/// Parsed CLI configuration for `tethys check`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CheckCliArgs {
    project: PathBuf,
    json: bool,
}

/// Parsed CLI configuration for `tethys play`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PlayCliArgs {
    project: PathBuf,
    scene: Option<String>,
    replay: Option<PathBuf>,
    changeset: Option<PathBuf>,
    seed: u64,
    width: u32,
    height: u32,
    software: bool,
    headless: bool,
    contracts: Option<PathBuf>,
    screenshot_out: Option<PathBuf>,
    screenshot_tick: Option<u64>,
    overlays: BTreeSet<ArgusOverlayKind>,
    headless_frames: Option<u32>,
}

impl PlayCliArgs {
    fn to_launch_config(&self) -> PlayerLaunchConfig {
        let mut cfg = PlayerLaunchConfig::new(&self.project);
        cfg.scene = self.scene.clone();
        cfg.replay_path = self.replay.clone();
        cfg.changeset_path = self.changeset.clone();
        cfg.seed = self.seed;
        cfg.width = self.width;
        cfg.height = self.height;
        cfg.prefer_software = self.software;
        cfg.prefer_silent_audio = self.headless || self.headless_frames.is_some();
        cfg
    }
}

/// Parsed top-level CLI command.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CliCommand {
    HelpTopLevel,
    HelpCheck,
    HelpMcp,
    HelpPlay,
    Version,
    Check(CheckCliArgs),
    Mcp(McpCliArgs),
    Play(PlayCliArgs),
}

/// Actionable CLI parsing error.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CliParseError(String);

impl fmt::Display for CliParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Replaces all occurrences of a non-empty `secret` in `text` with `"[REDACTED]"`.
fn redact_secret(text: &str, secret: Option<&str>) -> String {
    match secret {
        Some(token) if !token.is_empty() => text.replace(token, REDACTED_MARKER),
        _ => text.to_owned(),
    }
}

fn format_panic_report(info: &PanicHookInfo<'_>, secret: Option<&str>) -> String {
    let payload = if let Some(msg) = info.payload().downcast_ref::<&str>() {
        (*msg).to_owned()
    } else if let Some(msg) = info.payload().downcast_ref::<String>() {
        msg.clone()
    } else {
        "<non-string panic payload>".to_owned()
    };

    let raw = match info.location() {
        Some(loc) => format!(
            "tethys panic at {}:{}:{}: {payload}",
            loc.file(),
            loc.line(),
            loc.column()
        ),
        None => format!("tethys panic: {payload}"),
    };

    redact_secret(&raw, secret)
}

/// Installs a panic hook that writes diagnostics exclusively to `stderr` and scrubs any
/// configured auth token before emission so `stdout` remains strictly pure.
fn install_stderr_panic_hook(secret: Option<String>) {
    std::panic::set_hook(Box::new(move |info| {
        let report = format_panic_report(info, secret.as_deref());
        let mut stderr = io::stderr().lock();
        let _ = writeln!(stderr, "{report}");
        let _ = stderr.flush();
    }));
}

fn split_flag_arg(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((flag, val)) => (flag, Some(val)),
        None => (arg, None),
    }
}

fn next_flag_value<I>(
    flag: &str,
    inline: Option<&str>,
    iter: &mut I,
) -> Result<String, CliParseError>
where
    I: Iterator<Item = String>,
{
    if let Some(val) = inline {
        return Ok(val.to_owned());
    }
    iter.next()
        .ok_or_else(|| CliParseError(format!("missing value for option '{flag}'")))
}

fn parse_positive_usize(flag: &str, raw: &str) -> Result<usize, CliParseError> {
    let parsed = raw
        .parse::<usize>()
        .map_err(|_| CliParseError(format!("invalid integer for '{flag}': '{raw}'")))?;
    if parsed == 0 {
        return Err(CliParseError(format!("'{flag}' must be >= 1, got 0")));
    }
    Ok(parsed)
}

fn parse_positive_u32(flag: &str, raw: &str) -> Result<u32, CliParseError> {
    let parsed = raw
        .parse::<u32>()
        .map_err(|_| CliParseError(format!("invalid integer for '{flag}': '{raw}'")))?;
    if parsed == 0 {
        return Err(CliParseError(format!("'{flag}' must be >= 1, got 0")));
    }
    Ok(parsed)
}

fn parse_u64(flag: &str, raw: &str) -> Result<u64, CliParseError> {
    raw.parse::<u64>().map_err(|_| {
        CliParseError(format!(
            "invalid non-negative integer for '{flag}': '{raw}'"
        ))
    })
}

fn parse_overlays_csv(flag: &str, raw: &str) -> Result<BTreeSet<ArgusOverlayKind>, CliParseError> {
    if raw.trim().is_empty() {
        return Err(CliParseError(format!(
            "'{flag}' must not be empty (expected set_of_mark, colliders, velocities, navmesh, or none)"
        )));
    }
    let mut overlays = BTreeSet::new();
    let mut saw_none = false;
    for part in raw.split(',') {
        let token = part.trim();
        match token {
            "set_of_mark" => {
                overlays.insert(ArgusOverlayKind::SetOfMark);
            }
            "colliders" => {
                overlays.insert(ArgusOverlayKind::Colliders);
            }
            "velocities" => {
                overlays.insert(ArgusOverlayKind::Velocities);
            }
            "navmesh" => {
                overlays.insert(ArgusOverlayKind::Navmesh);
            }
            "none" => {
                saw_none = true;
            }
            "" => {
                return Err(CliParseError(format!(
                    "empty overlay entry in '{flag}': '{raw}'"
                )));
            }
            other => {
                return Err(CliParseError(format!(
                    "unknown overlay '{other}' for '{flag}' (expected set_of_mark, colliders, velocities, navmesh, or none)"
                )));
            }
        }
    }
    if saw_none && !overlays.is_empty() {
        return Err(CliParseError(format!(
            "'none' cannot be combined with other overlays in '{flag}': '{raw}'"
        )));
    }
    Ok(overlays)
}

fn parse_cli_args<I, S>(
    args: I,
    env_auth_token: Option<String>,
) -> Result<CliCommand, CliParseError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut iter = args.into_iter().map(Into::into);
    let Some(first) = iter.next() else {
        return Err(CliParseError(
            "missing subcommand (expected 'check', 'mcp', or 'play'; run 'tethys --help' for usage)"
                .to_owned(),
        ));
    };

    match first.as_str() {
        "-h" | "--help" => Ok(CliCommand::HelpTopLevel),
        "-V" | "--version" => Ok(CliCommand::Version),
        "check" => parse_check_args(iter),
        "mcp" => parse_mcp_args(iter, env_auth_token),
        "play" => parse_play_args(iter),
        other => Err(CliParseError(format!(
            "unknown subcommand or option '{other}' (run 'tethys --help' for usage)"
        ))),
    }
}

fn parse_check_args<I>(mut iter: I) -> Result<CliCommand, CliParseError>
where
    I: Iterator<Item = String>,
{
    let mut project = PathBuf::from(".");
    let mut json = false;

    while let Some(arg) = iter.next() {
        let (flag, inline) = split_flag_arg(&arg);
        match flag {
            "-h" | "--help" => return Ok(CliCommand::HelpCheck),
            "--project" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                if val.is_empty() {
                    return Err(CliParseError(
                        "'--project' path must not be empty".to_owned(),
                    ));
                }
                project = PathBuf::from(val);
            }
            "--json" => {
                if let Some(val) = inline {
                    return Err(CliParseError(format!(
                        "'--json' is a boolean flag and does not take a value ('{val}')"
                    )));
                }
                json = true;
            }
            other => {
                return Err(CliParseError(format!(
                    "unknown option or unexpected argument '{other}' (run 'tethys check --help' for usage)"
                )));
            }
        }
    }

    Ok(CliCommand::Check(CheckCliArgs { project, json }))
}

fn parse_play_args<I>(mut iter: I) -> Result<CliCommand, CliParseError>
where
    I: Iterator<Item = String>,
{
    let mut project = PathBuf::from(".");
    let mut scene: Option<String> = None;
    let mut replay: Option<PathBuf> = None;
    let mut changeset: Option<PathBuf> = None;
    let mut seed: u64 = 0;
    let mut width: u32 = DEFAULT_PLAYER_WIDTH;
    let mut height: u32 = DEFAULT_PLAYER_HEIGHT;
    let mut software = false;
    let mut headless = false;
    let mut contracts: Option<PathBuf> = None;
    let mut screenshot_out: Option<PathBuf> = None;
    let mut screenshot_tick: Option<u64> = None;
    let mut overlays: BTreeSet<ArgusOverlayKind> = BTreeSet::new();
    let mut headless_frames: Option<u32> = None;

    while let Some(arg) = iter.next() {
        let (flag, inline) = split_flag_arg(&arg);
        match flag {
            "-h" | "--help" => return Ok(CliCommand::HelpPlay),
            "--project" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                if val.is_empty() {
                    return Err(CliParseError(
                        "'--project' path must not be empty".to_owned(),
                    ));
                }
                project = PathBuf::from(val);
            }
            "--scene" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                if val.is_empty() {
                    return Err(CliParseError("'--scene' must not be empty".to_owned()));
                }
                scene = Some(val);
            }
            "--replay" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                if val.is_empty() {
                    return Err(CliParseError(
                        "'--replay' path must not be empty".to_owned(),
                    ));
                }
                replay = Some(PathBuf::from(val));
            }
            "--changeset" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                if val.is_empty() {
                    return Err(CliParseError(
                        "'--changeset' path must not be empty".to_owned(),
                    ));
                }
                changeset = Some(PathBuf::from(val));
            }
            "--seed" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                seed = parse_u64(flag, &val)?;
            }
            "--width" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                width = parse_positive_u32(flag, &val)?;
            }
            "--height" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                height = parse_positive_u32(flag, &val)?;
            }
            "--software" => {
                if let Some(val) = inline {
                    return Err(CliParseError(format!(
                        "'--software' is a boolean flag and does not take a value ('{val}')"
                    )));
                }
                software = true;
            }
            "--headless" => {
                if let Some(val) = inline {
                    return Err(CliParseError(format!(
                        "'--headless' is a boolean flag and does not take a value ('{val}')"
                    )));
                }
                headless = true;
            }
            "--contracts" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                if val.is_empty() {
                    return Err(CliParseError(
                        "'--contracts' path must not be empty".to_owned(),
                    ));
                }
                contracts = Some(PathBuf::from(val));
            }
            "--screenshot-out" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                if val.is_empty() {
                    return Err(CliParseError(
                        "'--screenshot-out' path must not be empty".to_owned(),
                    ));
                }
                screenshot_out = Some(PathBuf::from(val));
            }
            "--screenshot-tick" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                screenshot_tick = Some(parse_u64(flag, &val)?);
            }
            "--overlays" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                overlays = parse_overlays_csv(flag, &val)?;
            }
            "--headless-frames" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                headless_frames = Some(parse_positive_u32(flag, &val)?);
            }
            other => {
                return Err(CliParseError(format!(
                    "unknown option or unexpected argument '{other}' (run 'tethys play --help' for usage)"
                )));
            }
        }
    }

    Ok(CliCommand::Play(PlayCliArgs {
        project,
        scene,
        replay,
        changeset,
        seed,
        width,
        height,
        software,
        headless,
        contracts,
        screenshot_out,
        screenshot_tick,
        overlays,
        headless_frames,
    }))
}

fn parse_mcp_args<I>(
    mut iter: I,
    env_auth_token: Option<String>,
) -> Result<CliCommand, CliParseError>
where
    I: Iterator<Item = String>,
{
    let mut project = PathBuf::from(".");
    let mut transport = TransportKind::Stdio;
    let mut bind = DEFAULT_HTTP_BIND.to_owned();
    let mut cli_auth_token: Option<String> = None;
    let mut max_sessions = DEFAULT_MAX_SESSIONS;
    let mut max_connections = DEFAULT_HTTP_MAX_CONNECTIONS;
    let mut read_timeout_ms = DEFAULT_HTTP_READ_TIMEOUT_MS;
    let mut write_timeout_ms = DEFAULT_HTTP_WRITE_TIMEOUT_MS;
    let mut session_idle_timeout_ms = DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_MS;

    while let Some(arg) = iter.next() {
        let (flag, inline) = split_flag_arg(&arg);
        match flag {
            "-h" | "--help" => return Ok(CliCommand::HelpMcp),
            "--project" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                if val.is_empty() {
                    return Err(CliParseError(
                        "'--project' path must not be empty".to_owned(),
                    ));
                }
                project = PathBuf::from(val);
            }
            "--transport" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                transport = match val.as_str() {
                    "stdio" => TransportKind::Stdio,
                    "http" => TransportKind::Http,
                    other => {
                        return Err(CliParseError(format!(
                            "invalid '--transport' value '{other}' (expected 'stdio' or 'http')"
                        )));
                    }
                };
            }
            "--bind" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                if val.is_empty() {
                    return Err(CliParseError(
                        "'--bind' address must not be empty".to_owned(),
                    ));
                }
                bind = val;
            }
            "--auth-token" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                if val.is_empty() {
                    return Err(CliParseError("'--auth-token' must not be empty".to_owned()));
                }
                cli_auth_token = Some(val);
            }
            "--max-sessions" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                max_sessions = parse_positive_usize(flag, &val)?;
            }
            "--max-connections" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                max_connections = parse_positive_usize(flag, &val)?;
            }
            "--read-timeout-ms" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                read_timeout_ms = parse_u64(flag, &val)?;
            }
            "--write-timeout-ms" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                write_timeout_ms = parse_u64(flag, &val)?;
            }
            "--session-idle-timeout-ms" => {
                let val = next_flag_value(flag, inline, &mut iter)?;
                session_idle_timeout_ms = parse_u64(flag, &val)?;
            }
            other => {
                return Err(CliParseError(format!(
                    "unknown option or unexpected argument '{other}' (run 'tethys mcp --help' for usage)"
                )));
            }
        }
    }

    let auth_token = match cli_auth_token {
        Some(token) => Some(token),
        None => match env_auth_token {
            Some(token) if token.is_empty() => {
                return Err(CliParseError(format!(
                    "environment variable '{AUTH_TOKEN_ENV_VAR}' must not be empty"
                )));
            }
            other => other,
        },
    };

    Ok(CliCommand::Mcp(McpCliArgs {
        project,
        transport,
        bind,
        auth_token,
        max_sessions,
        max_connections,
        read_timeout_ms,
        write_timeout_ms,
        session_idle_timeout_ms,
    }))
}

fn run_mcp(args: &McpCliArgs) -> McpResult<()> {
    install_stderr_panic_hook(args.auth_token.clone());

    let base = SharedProjectBase::load_from_dir(&args.project)?;
    let pool = SessionPool::with_limits(base, args.max_sessions, DEFAULT_MAX_RUNS_PER_SESSION);

    match args.transport {
        TransportKind::Stdio => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            serve_stdio(pool, stdin.lock(), stdout.lock())
        }
        TransportKind::Http => {
            let http_config = args.to_http_config();
            let handle = serve_http(pool, http_config)?;
            {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(
                    stderr,
                    "tethys-mcp listening on http://{}/mcp",
                    handle.local_addr()
                );
                let _ = stderr.flush();
            }

            // `HttpServerHandle::join` signals immediate shutdown, so keep the handle live
            // while parking the main thread until process termination.
            let keep_running = AtomicBool::new(true);
            while keep_running.load(Ordering::Relaxed) {
                thread::park();
            }
            handle.join()
        }
    }
}

fn write_error_line<W: Write>(err_out: &mut W, message: &str, secret: Option<&str>) {
    let scrubbed = redact_secret(message, secret);
    let _ = writeln!(err_out, "error: {scrubbed}");
    let _ = err_out.flush();
}

fn dispatch_non_server_command<WOut: Write>(cmd: &CliCommand, out: &mut WOut) -> Option<u8> {
    match cmd {
        CliCommand::HelpTopLevel => {
            let _ = out.write_all(TOP_LEVEL_USAGE.as_bytes());
            let _ = out.flush();
            Some(EXIT_OK)
        }
        CliCommand::HelpCheck => {
            let _ = out.write_all(CHECK_USAGE.as_bytes());
            let _ = out.flush();
            Some(EXIT_OK)
        }
        CliCommand::HelpMcp => {
            let _ = out.write_all(MCP_USAGE.as_bytes());
            let _ = out.flush();
            Some(EXIT_OK)
        }
        CliCommand::HelpPlay => {
            let _ = out.write_all(PLAY_USAGE.as_bytes());
            let _ = out.flush();
            Some(EXIT_OK)
        }
        CliCommand::Version => {
            let _ = writeln!(out, "tethys {CLI_VERSION}");
            let _ = out.flush();
            Some(EXIT_OK)
        }
        CliCommand::Check(_) | CliCommand::Mcp(_) | CliCommand::Play(_) => None,
    }
}

fn run_check<WOut: Write>(args: &CheckCliArgs, out: &mut WOut) -> Result<bool, String> {
    let workspace = ProjectWorkspace::load_from_dir(&args.project).map_err(|e| e.to_string())?;
    let scripts = load_project_scripts(&args.project).map_err(|e| e.to_string())?;
    let shaders = collect_project_slang_shaders(&args.project).map_err(|e| e.to_string())?;
    let catalog = AssetCatalog::load_from_project_root(&args.project).map_err(|e| e.to_string())?;

    let shader_cache_dir = args.project.join(".tethys").join("cache").join("shaders");
    let shader_validator = SlangPreFlightValidator::discover_with_cache(
        SlangShaderCache::with_disk_dir(shader_cache_dir),
    );

    let report = critic_check_with_assets_and_shaders(
        &workspace,
        &scripts,
        &shaders,
        &CheckOptions::default(),
        Some(&catalog),
        Some(&shader_validator),
    );
    let error_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == CheckSeverity::Error)
        .count();
    let warning_count = report
        .diagnostics
        .iter()
        .filter(|d| d.severity == CheckSeverity::Warning)
        .count();
    let passed = report.ok && error_count == 0;

    if args.json {
        let json_text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        let _ = writeln!(out, "{json_text}");
    } else {
        let status = if passed { "PASS" } else { "FAIL" };
        let _ = writeln!(
            out,
            "tethys check: {status} (scenes={}, scripts={}, shaders={}, entities={}, errors={error_count}, warnings={warning_count})",
            report.checked_scenes.len(),
            report.checked_scripts,
            report.checked_shaders,
            report.checked_entities,
        );
        for diag in &report.diagnostics {
            let sev = match diag.severity {
                CheckSeverity::Error => "error",
                CheckSeverity::Warning => "warning",
            };
            let loc = match (diag.line, diag.entity.as_deref()) {
                (Some(line), Some(ent)) => format!("{}:{line} [entity={ent}]", diag.file),
                (Some(line), None) => format!("{}:{line}", diag.file),
                (None, Some(ent)) => format!("{} [entity={ent}]", diag.file),
                (None, None) => diag.file.clone(),
            };
            let _ = writeln!(out, "  [{sev}] {} ({loc}): {}", diag.code, diag.message);
        }
    }
    let _ = out.flush();
    Ok(passed)
}

fn collect_play_contracts_in_dir(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut paths = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|e| {
        format!(
            "failed to read contracts directory '{}': {e}",
            dir.display()
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| {
            format!(
                "failed to read entry in contracts directory '{}': {e}",
                dir.display()
            )
        })?;
        let path = entry.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.ends_with(".play.json"))
        {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

fn discover_contract_paths(
    project: &Path,
    explicit: Option<&Path>,
) -> Result<Vec<PathBuf>, String> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(vec![path.to_path_buf()]);
        }
        if path.is_dir() {
            let found = collect_play_contracts_in_dir(path)?;
            if found.is_empty() {
                return Err(format!(
                    "no *.play.json contract files found in directory '{}'",
                    path.display()
                ));
            }
            return Ok(found);
        }
        return Err(format!(
            "contracts path '{}' does not exist",
            path.display()
        ));
    }

    let default_dir = project.join("contracts");
    if default_dir.is_dir() {
        return collect_play_contracts_in_dir(&default_dir);
    }
    Ok(Vec::new())
}

fn capture_and_write_headless_screenshot<WOut: Write>(
    args: &PlayCliArgs,
    recorded_run: &RecordedRun,
    catalog: &Arc<AssetCatalog>,
    screenshot_out: &Path,
    out: &mut WOut,
) -> Result<(), String> {
    let (oldest, latest) = recorded_run.recorder.tick_range().unwrap_or((0, 0));
    let target_tick = match args.screenshot_tick {
        Some(t) if t >= oldest && t <= latest => t,
        Some(t) => {
            return Err(format!(
                "--screenshot-tick {t} is outside recorded run tick range {oldest}..={latest}"
            ));
        }
        None => latest,
    };

    let mut world = recorded_run
        .build_scratch_world()
        .map_err(|e| e.to_string())?;
    recorded_run
        .recorder
        .reconstruct_ecs_at(target_tick, &mut world)
        .map_err(|e| e.to_string())?;

    let world_profile = recorded_run
        .scene_snapshot
        .world_profile
        .world_profile()
        .map_err(|e| e.to_string())?;
    let camera = build_and_validate_render_camera_for_world(
        &world,
        &recorded_run.scene_snapshot.camera,
        None,
        [args.width, args.height],
        world_profile,
    )
    .map_err(|e| e.to_string())?;

    let request_data = ScreenshotRequestData {
        tick: target_tick,
        scene: recorded_run.report.scene.clone(),
        world,
        scene_snapshot: recorded_run.scene_snapshot.clone(),
        geometry: recorded_run.geometry.clone(),
        catalog: Arc::clone(catalog),
        camera,
        width: args.width,
        height: args.height,
        overlays: args.overlays.clone(),
        debug_view: DebugView::Final,
        format: ScreenshotFormat::Png,
        temporal_prefix: Vec::new(),
        upscaler_mode: tethys_render::TemporalUpscalerMode::Passthrough,
        nav_world: (!recorded_run.nav_world.is_none()).then(|| recorded_run.nav_world.clone()),
        bot_path: recorded_run.bot_path.clone(),
    };

    let pref = if args.software {
        AdapterPreference::SoftwareFallback
    } else {
        AdapterPreference::Auto
    };
    let mut engine = OffscreenScreenshotEngine::new_with_preference(args.width, args.height, pref)
        .map_err(|e| e.to_string())?;
    let capture = engine
        .capture_screenshot(&request_data)
        .map_err(|e| e.to_string())?;

    atomic_write_bytes(screenshot_out, &capture.encoded_bytes).map_err(|e| e.to_string())?;

    let mut overlay_names: Vec<&'static str> = args.overlays.iter().map(|k| k.as_str()).collect();
    overlay_names.sort_unstable();
    let overlays_display = if overlay_names.is_empty() {
        "none".to_owned()
    } else {
        overlay_names.join(",")
    };
    let _ = writeln!(
        out,
        "tethys play screenshot: out=\"{}\" tick={target_tick} size={}x{} bytes={} overlays={overlays_display} som_badges={} adapter=\"{}\" software={}",
        screenshot_out.display(),
        capture.width,
        capture.height,
        capture.encoded_bytes.len(),
        capture.set_of_mark.entries.len(),
        capture.adapter_name,
        capture.adapter_is_software,
    );
    let _ = out.flush();
    Ok(())
}

fn run_play_headless_frames<WOut: Write>(
    args: &PlayCliArgs,
    frames: u32,
    out: &mut WOut,
) -> Result<(), String> {
    let report = run_headless(args.to_launch_config(), frames).map_err(|e| e.to_string())?;
    let _ = writeln!(
        out,
        "tethys play headless: frames={} tick={} size={}x{} draws={} cold_boot_ms={:.1} overlay={} adapter=\"{}\" software={}",
        report.frames_rendered,
        report.final_tick,
        report.width,
        report.height,
        report.final_counters.draw_calls,
        report.boot_metrics.total_cold_boot_ms,
        report.overlay_rendered,
        report.adapter_name,
        report.adapter_is_software,
    );
    let _ = out.flush();
    Ok(())
}

fn run_play<WOut: Write>(args: &PlayCliArgs, out: &mut WOut) -> Result<(), String> {
    if args.headless {
        let contract_paths = discover_contract_paths(&args.project, args.contracts.as_deref())?;
        let mut any_contract_failed = false;
        let mut first_recorded_run: Option<RecordedRun> = None;

        if !contract_paths.is_empty() || args.screenshot_out.is_some() {
            let workspace =
                ProjectWorkspace::load_from_dir(&args.project).map_err(|e| e.to_string())?;
            let scripts = load_project_scripts(&args.project).map_err(|e| e.to_string())?;
            let catalog = Arc::new(
                AssetCatalog::load_from_project_root(&args.project).map_err(|e| e.to_string())?,
            );
            let mut gpu_budget_engine: Option<OffscreenScreenshotEngine> = None;

            for contract_path in &contract_paths {
                let raw = std::fs::read_to_string(contract_path).map_err(|e| {
                    format!(
                        "failed to read play contract '{}': {e}",
                        contract_path.display()
                    )
                })?;
                let request: PlayRequest = serde_json::from_str(&raw).map_err(|e| {
                    format!(
                        "failed to parse play contract '{}': {e}",
                        contract_path.display()
                    )
                })?;

                let timer = MonotonicTimer::start();
                let outcome = critic_play_with_assets(
                    &workspace,
                    &scripts,
                    &request,
                    None,
                    Some(catalog.as_ref()),
                    None,
                )
                .map_err(|e| {
                    format!(
                        "play contract '{}' execution error: {e}",
                        contract_path.display()
                    )
                })?;
                let elapsed_secs = timer.elapsed_secs_f64().max(1e-9);
                let ticks_per_sec = (outcome.report.total_ticks as f64) / elapsed_secs;

                let mut gpu_budget_violations: Vec<String> = Vec::new();
                if request.budgets.has_gpu_budgets() {
                    let retained_ticks = outcome
                        .report
                        .seed_results
                        .iter()
                        .find(|s| s.seed == outcome.report.retained_seed)
                        .map_or(outcome.report.total_ticks, |s| s.ticks_executed);
                    let sampled_ticks = request.budgets.resolved_gpu_budget_ticks(retained_ticks);
                    let gpu_requests = prepare_gpu_budget_tick_requests(
                        &outcome.recorded_run,
                        &catalog,
                        &sampled_ticks,
                        DEFAULT_SCREENSHOT_WIDTH,
                        DEFAULT_SCREENSHOT_HEIGHT,
                    )
                    .map_err(|e| {
                        format!(
                            "play contract '{}' GPU budget preparation error: {e}",
                            contract_path.display()
                        )
                    })?;

                    let engine = match gpu_budget_engine.as_mut() {
                        Some(engine) => engine,
                        None => {
                            let pref = if args.software {
                                AdapterPreference::SoftwareFallback
                            } else {
                                AdapterPreference::Auto
                            };
                            let created = OffscreenScreenshotEngine::new_with_preference(
                                DEFAULT_SCREENSHOT_WIDTH,
                                DEFAULT_SCREENSHOT_HEIGHT,
                                pref,
                            )
                            .map_err(|e| {
                                format!(
                                    "play contract '{}' GPU budget renderer init error: {e}",
                                    contract_path.display()
                                )
                            })?;
                            gpu_budget_engine.insert(created)
                        }
                    };

                    let empty_shaders = BTreeMap::new();
                    let gpu_eval = engine
                        .evaluate_gpu_budget_requests(
                            &gpu_requests,
                            &request.budgets,
                            &empty_shaders,
                            None,
                        )
                        .map_err(|e| {
                            format!(
                                "play contract '{}' GPU budget evaluation error: {e}",
                                contract_path.display()
                            )
                        })?;
                    gpu_budget_violations = gpu_eval.violations;
                }

                let mut assertions_passed: usize = 0;
                let mut assertions_failed: usize = 0;
                for sr in &outcome.report.seed_results {
                    for a in &sr.assertions {
                        if a.passed {
                            assertions_passed += 1;
                        } else {
                            assertions_failed += 1;
                        }
                    }
                }

                let name = contract_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("contract");
                let contract_passed = outcome.report.passed && gpu_budget_violations.is_empty();
                let status = if contract_passed { "PASS" } else { "FAIL" };
                let _ = writeln!(
                    out,
                    "tethys play contract: name=\"{name}\" status={status} seeds={} ticks={} assertions_passed={assertions_passed} assertions_failed={assertions_failed} ticks_per_sec={ticks_per_sec:.0}",
                    outcome.report.seeds_run, outcome.report.total_ticks,
                );
                if !contract_passed {
                    any_contract_failed = true;
                    for fail in &outcome.report.failed_assertions {
                        let _ = writeln!(
                            out,
                            "  [fail] {} ({}) tick={:?}: {}",
                            fail.id, fail.kind, fail.fail_tick, fail.detail
                        );
                    }
                    for sr in &outcome.report.seed_results {
                        for bv in &sr.budget_violations {
                            let _ = writeln!(out, "  [budget] seed={}: {bv}", sr.seed);
                        }
                    }
                    for gv in &gpu_budget_violations {
                        let _ = writeln!(
                            out,
                            "  [gpu-budget] seed={}: {gv}",
                            outcome.report.retained_seed
                        );
                    }
                }

                if first_recorded_run.is_none() {
                    first_recorded_run = Some(outcome.recorded_run);
                }
            }
            let _ = out.flush();

            if let Some(ref screenshot_out) = args.screenshot_out {
                let recorded_run = match first_recorded_run {
                    Some(run) => run,
                    None => {
                        let fallback_req = PlayRequest {
                            scene: args.scene.clone(),
                            scenario: PlayScenario::Timeline {
                                entries: Vec::new(),
                            },
                            seeds: vec![args.seed],
                            max_ticks: args.screenshot_tick.unwrap_or(0),
                            invariants: Vec::new(),
                            budgets: PlayBudgets::default(),
                            recorder_config: None,
                            limits: None,
                            network_sim: None,
                        };
                        critic_play_with_assets(
                            &workspace,
                            &scripts,
                            &fallback_req,
                            None,
                            Some(catalog.as_ref()),
                            None,
                        )
                        .map_err(|e| e.to_string())?
                        .recorded_run
                    }
                };
                capture_and_write_headless_screenshot(
                    args,
                    &recorded_run,
                    &catalog,
                    screenshot_out,
                    out,
                )?;
            }
        }

        if let Some(frames) = args.headless_frames {
            run_play_headless_frames(args, frames, out)?;
        } else if contract_paths.is_empty() && args.screenshot_out.is_none() {
            run_play_headless_frames(args, 1, out)?;
        }

        if any_contract_failed {
            return Err("one or more play contracts failed".to_owned());
        }
        return Ok(());
    }

    if let Some(frames) = args.headless_frames {
        run_play_headless_frames(args, frames, out)?;
    } else if args.contracts.is_some() || args.screenshot_out.is_some() {
        return Err("'--contracts' and '--screenshot-out' require '--headless'".to_owned());
    } else {
        let _ = run_windowed(args.to_launch_config()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn execute_cli<I, S, WOut, WErr>(
    args: I,
    env_auth_token: Option<String>,
    out: &mut WOut,
    err: &mut WErr,
) -> u8
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
    WOut: Write,
    WErr: Write,
{
    let env_secret_for_errors = env_auth_token.clone();
    let command = match parse_cli_args(args, env_auth_token) {
        Ok(cmd) => cmd,
        Err(parse_err) => {
            write_error_line(
                err,
                &parse_err.to_string(),
                env_secret_for_errors.as_deref(),
            );
            return EXIT_USAGE_ERROR;
        }
    };

    if let Some(code) = dispatch_non_server_command(&command, out) {
        return code;
    }

    match command {
        CliCommand::Check(check_args) => match run_check(&check_args, out) {
            Ok(true) => {}
            Ok(false) => return EXIT_RUNTIME_ERROR,
            Err(check_err) => {
                write_error_line(err, &check_err, env_secret_for_errors.as_deref());
                return EXIT_RUNTIME_ERROR;
            }
        },
        CliCommand::Mcp(mcp_args) => {
            if let Err(mcp_err) = run_mcp(&mcp_args) {
                write_error_line(err, &mcp_err.to_string(), mcp_args.auth_token.as_deref());
                return EXIT_RUNTIME_ERROR;
            }
        }
        CliCommand::Play(play_args) => {
            if let Err(play_err) = run_play(&play_args, out) {
                write_error_line(err, &play_err, env_secret_for_errors.as_deref());
                return EXIT_RUNTIME_ERROR;
            }
        }
        _ => {}
    }

    EXIT_OK
}

fn main() -> ExitCode {
    let env_auth_token = env::var(AUTH_TOKEN_ENV_VAR).ok();
    install_stderr_panic_hook(env_auth_token.clone());

    let mut stdout = io::stdout();
    let mut stderr = io::stderr();
    let code = execute_cli(
        env::args().skip(1),
        env_auth_token,
        &mut stdout,
        &mut stderr,
    );
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str], env_token: Option<&str>) -> Result<CliCommand, CliParseError> {
        parse_cli_args(args.iter().copied(), env_token.map(str::to_owned))
    }

    #[test]
    fn mcp_defaults_match_tethys_mcp_constants() {
        let cmd = parse(&["mcp"], None).expect("default `tethys mcp` should parse");
        assert_eq!(
            cmd,
            CliCommand::Mcp(McpCliArgs {
                project: PathBuf::from("."),
                transport: TransportKind::Stdio,
                bind: DEFAULT_HTTP_BIND.to_owned(),
                auth_token: None,
                max_sessions: DEFAULT_MAX_SESSIONS,
                max_connections: DEFAULT_HTTP_MAX_CONNECTIONS,
                read_timeout_ms: DEFAULT_HTTP_READ_TIMEOUT_MS,
                write_timeout_ms: DEFAULT_HTTP_WRITE_TIMEOUT_MS,
                session_idle_timeout_ms: DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_MS,
            })
        );
        assert!(
            MCP_USAGE.contains(&format!("(default: {DEFAULT_MAX_SESSIONS}, >= 1)")),
            "MCP_USAGE must document DEFAULT_MAX_SESSIONS ({DEFAULT_MAX_SESSIONS})"
        );
    }

    #[test]
    fn mcp_parses_explicit_flags_and_passes_http_config() {
        let cmd = parse(
            &[
                "mcp",
                "--project",
                "/tmp/my-game",
                "--transport",
                "http",
                "--bind",
                "127.0.0.1:0",
                "--max-sessions",
                "32",
                "--max-connections",
                "12",
                "--read-timeout-ms",
                "5000",
                "--write-timeout-ms",
                "6000",
                "--session-idle-timeout-ms",
                "45000",
                "--auth-token",
                "super-secret-token",
            ],
            None,
        )
        .expect("explicit flags should parse");

        let CliCommand::Mcp(args) = cmd else {
            panic!("expected Mcp command");
        };
        assert_eq!(args.project, PathBuf::from("/tmp/my-game"));
        assert_eq!(args.transport, TransportKind::Http);
        assert_eq!(args.bind, "127.0.0.1:0");
        assert_eq!(args.max_sessions, 32);
        assert_eq!(args.max_connections, 12);
        assert_eq!(args.read_timeout_ms, 5_000);
        assert_eq!(args.write_timeout_ms, 6_000);
        assert_eq!(args.session_idle_timeout_ms, 45_000);
        assert_eq!(args.auth_token.as_deref(), Some("super-secret-token"));

        let cfg = args.to_http_config();
        assert_eq!(cfg.bind, "127.0.0.1:0");
        assert_eq!(cfg.auth_token.as_deref(), Some("super-secret-token"));
        assert_eq!(cfg.max_connections, 12);
        assert_eq!(cfg.read_timeout_ms, 5_000);
        assert_eq!(cfg.write_timeout_ms, 6_000);
        assert_eq!(cfg.session_idle_timeout_ms, 45_000);
    }

    #[test]
    fn mcp_supports_equals_flag_syntax() {
        let cmd = parse(
            &[
                "mcp",
                "--project=/tmp/eq-game",
                "--transport=http",
                "--bind=127.0.0.1:9999",
                "--max-sessions=4",
                "--auth-token=eq-secret",
            ],
            None,
        )
        .expect("`--flag=value` syntax should parse");

        let CliCommand::Mcp(args) = cmd else {
            panic!("expected Mcp command");
        };
        assert_eq!(args.project, PathBuf::from("/tmp/eq-game"));
        assert_eq!(args.transport, TransportKind::Http);
        assert_eq!(args.bind, "127.0.0.1:9999");
        assert_eq!(args.max_sessions, 4);
        assert_eq!(args.auth_token.as_deref(), Some("eq-secret"));
    }

    #[test]
    fn mcp_uses_env_auth_token_fallback_and_cli_override() {
        let cmd = parse(&["mcp", "--transport", "http"], Some("env-token-123"))
            .expect("env fallback should succeed");
        let CliCommand::Mcp(args) = cmd else {
            panic!("expected Mcp command");
        };
        assert_eq!(args.auth_token.as_deref(), Some("env-token-123"));

        let overridden = parse(
            &["mcp", "--auth-token", "cli-token-456"],
            Some("env-token-123"),
        )
        .expect("CLI --auth-token should override env");
        let CliCommand::Mcp(overridden_args) = overridden else {
            panic!("expected Mcp command");
        };
        assert_eq!(overridden_args.auth_token.as_deref(), Some("cli-token-456"));

        let overrides_empty_env = parse(&["mcp", "--auth-token", "cli-token-789"], Some(""))
            .expect("CLI --auth-token should override empty env var");
        let CliCommand::Mcp(overrides_empty_args) = overrides_empty_env else {
            panic!("expected Mcp command");
        };
        assert_eq!(
            overrides_empty_args.auth_token.as_deref(),
            Some("cli-token-789")
        );
    }

    #[test]
    fn mcp_rejects_invalid_arguments_and_empty_auth_tokens() {
        let err = parse(&["mcp", "--max-sessions", "0"], None).unwrap_err();
        assert!(err.to_string().contains("--max-sessions"));

        let err = parse(&["mcp", "--max-connections", "0"], None).unwrap_err();
        assert!(err.to_string().contains("--max-connections"));

        let err = parse(&["mcp", "--transport", "websocket"], None).unwrap_err();
        assert!(err.to_string().contains("websocket"));

        let err = parse(&["mcp", "--unknown-flag"], None).unwrap_err();
        assert!(err.to_string().contains("--unknown-flag"));

        let err = parse(&["mcp", "--bind"], None).unwrap_err();
        assert!(err.to_string().contains("missing value"));

        let err = parse(&["mcp", "--auth-token", ""], None).unwrap_err();
        assert!(err.to_string().contains("--auth-token"));

        let err = parse(&["mcp", "--auth-token="], None).unwrap_err();
        assert!(err.to_string().contains("--auth-token"));

        let err = parse(&["mcp"], Some("")).unwrap_err();
        assert!(err.to_string().contains(AUTH_TOKEN_ENV_VAR));

        let err = parse(&[], None).unwrap_err();
        assert!(err.to_string().contains("missing subcommand"));

        let err = parse(&["bogus"], None).unwrap_err();
        assert!(err.to_string().contains("bogus"));
    }

    #[test]
    fn debug_formatting_and_redact_secret_never_leak_auth_token() {
        let secret = "tethys_live_secret_9f8e7d6c5b4a";
        let cmd = parse(
            &["mcp", "--transport", "http", "--auth-token", secret],
            None,
        )
        .expect("valid args");
        let CliCommand::Mcp(args) = cmd else {
            panic!("expected Mcp command");
        };

        let rendered = format!("{args:?}");
        assert!(
            !rendered.contains(secret),
            "Debug output must never contain raw secret: {rendered}"
        );
        assert!(
            rendered.contains("Some(\"[REDACTED]\")"),
            "Debug output must render redacted marker: {rendered}"
        );

        let no_secret_cmd = parse(&["mcp"], None).expect("default args");
        let CliCommand::Mcp(no_secret_args) = no_secret_cmd else {
            panic!("expected Mcp command");
        };
        let rendered_none = format!("{no_secret_args:?}");
        assert!(rendered_none.contains("auth_token: None"));

        let msg = format!("Authorization: Bearer {secret} failed for token={secret}");
        let scrubbed = redact_secret(&msg, Some(secret));
        assert!(!scrubbed.contains(secret));
        assert_eq!(
            scrubbed,
            "Authorization: Bearer [REDACTED] failed for token=[REDACTED]"
        );

        assert_eq!(redact_secret("plain message", None), "plain message");
        assert_eq!(redact_secret("plain message", Some("")), "plain message");
    }

    #[test]
    fn help_and_version_return_exit_code_zero_and_parse_errors_return_two() {
        for flag_set in [
            &["--help"][..],
            &["-h"][..],
            &["--version"][..],
            &["-V"][..],
            &["mcp", "--help"][..],
            &["mcp", "-h"][..],
        ] {
            let mut out = Vec::new();
            let mut err = Vec::new();
            let code = execute_cli(flag_set.iter().copied(), None, &mut out, &mut err);
            assert_eq!(code, EXIT_OK, "expected exit code 0 for {flag_set:?}");
            assert!(
                !out.is_empty(),
                "expected output on stdout for {flag_set:?}"
            );
            assert!(err.is_empty(), "expected empty stderr for {flag_set:?}");
        }

        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute_cli(["mcp", "--bogus-flag"], None, &mut out, &mut err);
        assert_eq!(code, EXIT_USAGE_ERROR);
        assert!(out.is_empty());
        let err_text = String::from_utf8(err).expect("stderr utf8");
        assert!(err_text.contains("--bogus-flag"));
    }

    #[test]
    fn play_cli_parses_defaults_explicit_flags_equals_syntax_and_rejects_invalid_args() {
        // Defaults
        let cmd = parse(&["play"], None).expect("default `tethys play` should parse");
        assert_eq!(
            cmd,
            CliCommand::Play(PlayCliArgs {
                project: PathBuf::from("."),
                scene: None,
                replay: None,
                changeset: None,
                seed: 0,
                width: DEFAULT_PLAYER_WIDTH,
                height: DEFAULT_PLAYER_HEIGHT,
                software: false,
                headless: false,
                contracts: None,
                screenshot_out: None,
                screenshot_tick: None,
                overlays: BTreeSet::new(),
                headless_frames: None,
            })
        );

        // Help output returns exit code 0
        for help_args in [&["play", "--help"][..], &["play", "-h"][..]] {
            let mut out = Vec::new();
            let mut err = Vec::new();
            let code = execute_cli(help_args.iter().copied(), None, &mut out, &mut err);
            assert_eq!(code, EXIT_OK);
            let help_text = String::from_utf8(out).unwrap();
            assert!(help_text.contains("--headless-frames"));
            assert!(help_text.contains("--headless"));
            assert!(help_text.contains("--contracts"));
            assert!(help_text.contains("--screenshot-out"));
            assert!(help_text.contains("--overlays"));
            assert!(err.is_empty());
        }

        // Explicit flags
        let explicit = parse(
            &[
                "play",
                "--project",
                "/tmp/game",
                "--scene",
                "scenes/level_01/scene.json",
                "--replay",
                "/tmp/game/run.tethys-replay",
                "--changeset",
                "/tmp/game/.tethys/changesets/cs1.changeset.json",
                "--seed",
                "42",
                "--width",
                "1920",
                "--height",
                "1080",
                "--software",
                "--headless",
                "--contracts",
                "/tmp/game/contracts",
                "--screenshot-out",
                "/tmp/game/out.png",
                "--screenshot-tick",
                "15",
                "--overlays",
                "set_of_mark,colliders",
                "--headless-frames",
                "3",
            ],
            None,
        )
        .expect("explicit play flags should parse");
        let CliCommand::Play(args) = explicit else {
            panic!("expected Play command");
        };
        assert_eq!(args.project, PathBuf::from("/tmp/game"));
        assert_eq!(args.scene.as_deref(), Some("scenes/level_01/scene.json"));
        assert_eq!(
            args.replay.as_deref(),
            Some(std::path::Path::new("/tmp/game/run.tethys-replay"))
        );
        assert_eq!(
            args.changeset.as_deref(),
            Some(std::path::Path::new(
                "/tmp/game/.tethys/changesets/cs1.changeset.json"
            ))
        );
        assert_eq!(args.seed, 42);
        assert_eq!(args.width, 1920);
        assert_eq!(args.height, 1080);
        assert!(args.software);
        assert!(args.headless);
        assert_eq!(
            args.contracts.as_deref(),
            Some(std::path::Path::new("/tmp/game/contracts"))
        );
        assert_eq!(
            args.screenshot_out.as_deref(),
            Some(std::path::Path::new("/tmp/game/out.png"))
        );
        assert_eq!(args.screenshot_tick, Some(15));
        assert_eq!(
            args.overlays,
            BTreeSet::from([ArgusOverlayKind::SetOfMark, ArgusOverlayKind::Colliders])
        );
        assert_eq!(args.headless_frames, Some(3));

        // `--flag=value` syntax + `none` overlay
        let equals = parse(
            &[
                "play",
                "--project=/tmp/eq",
                "--scene=arena",
                "--seed=99",
                "--width=640",
                "--height=360",
                "--headless",
                "--contracts=/tmp/eq/smoke.play.json",
                "--screenshot-out=/tmp/eq/shot.png",
                "--screenshot-tick=0",
                "--overlays=none",
                "--headless-frames=2",
            ],
            None,
        )
        .expect("equals syntax should parse");
        let CliCommand::Play(eq_args) = equals else {
            panic!("expected Play command");
        };
        assert_eq!(eq_args.project, PathBuf::from("/tmp/eq"));
        assert_eq!(eq_args.scene.as_deref(), Some("arena"));
        assert_eq!(eq_args.seed, 99);
        assert_eq!(eq_args.width, 640);
        assert_eq!(eq_args.height, 360);
        assert!(eq_args.headless);
        assert!(eq_args.overlays.is_empty());
        assert_eq!(eq_args.headless_frames, Some(2));

        // Invalid values rejected
        assert!(parse(&["play", "--width", "0"], None).is_err());
        assert!(parse(&["play", "--height", "0"], None).is_err());
        assert!(parse(&["play", "--seed", "not-a-number"], None).is_err());
        assert!(parse(&["play", "--headless-frames", "0"], None).is_err());
        assert!(parse(&["play", "--headless-frames", "abc"], None).is_err());
        assert!(parse(&["play", "--software=true"], None).is_err());
        assert!(parse(&["play", "--headless=true"], None).is_err());
        assert!(parse(&["play", "--contracts", ""], None).is_err());
        assert!(parse(&["play", "--screenshot-out", ""], None).is_err());
        assert!(parse(&["play", "--screenshot-tick", "nope"], None).is_err());
        assert!(parse(&["play", "--overlays", ""], None).is_err());
        assert!(parse(&["play", "--overlays", "bogus_overlay"], None).is_err());
        assert!(parse(&["play", "--overlays", "none,colliders"], None).is_err());
        assert!(parse(&["play", "--overlays", "colliders,"], None).is_err());
        assert!(parse(&["play", "--unknown-play-flag"], None).is_err());
        assert!(parse(&["play", "--project", ""], None).is_err());
        assert!(parse(&["play", "--scene", ""], None).is_err());

        // Unknown overlay returns exit code 2 via execute_cli
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute_cli(
            ["play", "--headless", "--overlays", "unknown_layer"],
            None,
            &mut out,
            &mut err,
        );
        assert_eq!(code, EXIT_USAGE_ERROR);
        assert!(out.is_empty());
        assert!(String::from_utf8(err).unwrap().contains("unknown_layer"));
    }

    #[test]
    fn check_cli_parses_flags_and_rejects_invalid_args() {
        let default_cmd = parse(&["check"], None).expect("default `tethys check`");
        assert_eq!(
            default_cmd,
            CliCommand::Check(CheckCliArgs {
                project: PathBuf::from("."),
                json: false,
            })
        );

        let explicit = parse(&["check", "--project", "/tmp/proj", "--json"], None)
            .expect("explicit check args");
        assert_eq!(
            explicit,
            CliCommand::Check(CheckCliArgs {
                project: PathBuf::from("/tmp/proj"),
                json: true,
            })
        );

        let eq = parse(&["check", "--project=/tmp/eq"], None).expect("equals check args");
        assert_eq!(
            eq,
            CliCommand::Check(CheckCliArgs {
                project: PathBuf::from("/tmp/eq"),
                json: false,
            })
        );

        for help_args in [&["check", "--help"][..], &["check", "-h"][..]] {
            let mut out = Vec::new();
            let mut err = Vec::new();
            let code = execute_cli(help_args.iter().copied(), None, &mut out, &mut err);
            assert_eq!(code, EXIT_OK);
            assert!(String::from_utf8(out).unwrap().contains("--json"));
            assert!(err.is_empty());
        }

        assert!(parse(&["check", "--project", ""], None).is_err());
        assert!(parse(&["check", "--json=true"], None).is_err());
        assert!(parse(&["check", "--unknown"], None).is_err());

        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute_cli(["check", "--bad-flag"], None, &mut out, &mut err);
        assert_eq!(code, EXIT_USAGE_ERROR);
    }

    struct TempCliProject(PathBuf);

    impl TempCliProject {
        fn new(prefix: &str) -> Self {
            use std::sync::atomic::AtomicU64;
            static NONCE: AtomicU64 = AtomicU64::new(0);
            let pid = std::process::id();
            let n = NONCE.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("tethys_cli_test_{prefix}_{pid}_{n}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp cli project");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempCliProject {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_cli_test_project(root: &Path, script_body: &str) {
        let project_toml = r#"
schema_version = 1
name = "cli_verify_test"
profile = "Pure2D"
physics_plane = "XY"
gravity = [0.0, -9.81, 0.0]
entry_scene = "scenes/arena/scene.json"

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

        let scene_json = r#"{
            "schema_version": 1,
            "id": "arena",
            "camera": {
                "projection": "orthographic",
                "pos": [0.0, 2.0, 10.0],
                "target": [0.0, 2.0, 0.0],
                "ortho_height": 10.0
            },
            "layers": ["terrain", "actors"],
            "ui": []
        }"#;

        let terrain_layer = r#"{
            "schema_version": 1,
            "name": "terrain",
            "entities": [
                {
                    "id": "floor",
                    "components": {
                        "Transform3D": { "pos": [0.0, -1.0, 0.0] },
                        "Collider": {
                            "shape_kind": 0,
                            "flags": 1,
                            "half_extents": [20.0, 0.5, 1.0]
                        }
                    }
                }
            ]
        }"#;

        let actors_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "hero",
                    "components": {
                        "Transform3D": { "pos": [0.0, 2.0, 0.0] },
                        "RigidBody": { "body_type": 0 },
                        "Collider": {
                            "shape_kind": 1,
                            "half_extents": [0.5, 0.5, 0.5]
                        }
                    }
                }
            ]
        }"#;

        std::fs::create_dir_all(root.join("scenes/arena/layers")).expect("layers dir");
        std::fs::create_dir_all(root.join("scripts")).expect("scripts dir");
        std::fs::write(root.join("project.toml"), project_toml).expect("write project.toml");
        std::fs::write(root.join("scenes/arena/scene.json"), scene_json).expect("write scene");
        std::fs::write(
            root.join("scenes/arena/layers/terrain.layer.json"),
            terrain_layer,
        )
        .expect("write terrain");
        std::fs::write(
            root.join("scenes/arena/layers/actors.layer.json"),
            actors_layer,
        )
        .expect("write actors");
        std::fs::write(root.join("scripts/controller.luau"), script_body).expect("write script");
    }

    #[test]
    fn check_command_passes_on_valid_project_and_fails_on_invalid_script() {
        let dir = TempCliProject::new("check_exec");
        let valid_script = r#"
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
end

return M
"#;
        write_cli_test_project(dir.path(), valid_script);

        // 1. Human-readable PASS (exit 0)
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute_cli(
            ["check", "--project", dir.path().to_str().unwrap()],
            None,
            &mut out,
            &mut err,
        );
        assert_eq!(code, EXIT_OK, "stderr: {}", String::from_utf8_lossy(&err));
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("tethys check: PASS"), "output: {text}");

        // 2. JSON PASS (exit 0)
        let mut out_json = Vec::new();
        let mut err_json = Vec::new();
        let code_json = execute_cli(
            ["check", "--project", dir.path().to_str().unwrap(), "--json"],
            None,
            &mut out_json,
            &mut err_json,
        );
        assert_eq!(code_json, EXIT_OK);
        let report: tethys_argus::CheckReport =
            serde_json::from_slice(&out_json).expect("valid CheckReport JSON");
        assert!(report.ok);

        // 3. Invalid script (missing `--!strict`) -> exit 1 with diagnostic in text and JSON
        std::fs::write(
            dir.path().join("scripts/controller.luau"),
            "local M = {}\nreturn M\n",
        )
        .expect("write invalid script");
        let mut fail_out = Vec::new();
        let mut fail_err = Vec::new();
        let fail_code = execute_cli(
            ["check", "--project", dir.path().to_str().unwrap()],
            None,
            &mut fail_out,
            &mut fail_err,
        );
        assert_eq!(fail_code, EXIT_RUNTIME_ERROR);
        let fail_text = String::from_utf8(fail_out).unwrap();
        assert!(fail_text.contains("tethys check: FAIL"));
        assert!(fail_text.contains("[error]"));
    }

    #[test]
    fn play_headless_executes_contracts_and_writes_lavapipe_png_screenshot() {
        let dir = TempCliProject::new("play_headless_contracts");
        let valid_script = r#"
--!strict
local M = {}

function M.on_pre_physics(_world: World, _cmd: CommandBuffer): ()
end

return M
"#;
        write_cli_test_project(dir.path(), valid_script);

        // Auto-discovered contract under `<project>/contracts/*.play.json`.
        let contracts_dir = dir.path().join("contracts");
        std::fs::create_dir_all(&contracts_dir).expect("contracts dir");
        let pass_contract = r#"{
            "scene": "scenes/arena",
            "scenario": { "kind": "timeline", "entries": [] },
            "seeds": [1],
            "max_ticks": 20,
            "invariants": [
                { "kind": "no_script_errors", "id": "no_err" },
                { "kind": "stay_within_bounds", "id": "hero_bounds", "entity": "hero", "aabb": { "min": [-5.0, -2.0, -5.0], "max": [5.0, 10.0, 5.0] } }
            ]
        }"#;
        std::fs::write(contracts_dir.join("01_smoke.play.json"), pass_contract)
            .expect("write pass contract");

        let shot_path = dir.path().join("artifacts/frame.png");
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute_cli(
            [
                "play",
                "--headless",
                "--software",
                "--project",
                dir.path().to_str().unwrap(),
                "--width",
                "320",
                "--height",
                "180",
                "--overlays",
                "set_of_mark,colliders",
                "--screenshot-tick",
                "10",
                "--screenshot-out",
                shot_path.to_str().unwrap(),
            ],
            None,
            &mut out,
            &mut err,
        );
        assert_eq!(code, EXIT_OK, "stderr: {}", String::from_utf8_lossy(&err));
        let out_text = String::from_utf8(out).unwrap();
        assert!(
            out_text.contains("01_smoke.play.json") && out_text.contains("status=PASS"),
            "unexpected stdout: {out_text}"
        );
        assert!(
            out_text.contains("tethys play screenshot:") && out_text.contains("size=320x180"),
            "unexpected stdout: {out_text}"
        );

        let png_bytes = std::fs::read(&shot_path).expect("screenshot PNG exists");
        assert!(png_bytes.len() > 64);
        assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n", "valid PNG header");

        // Failing contract explicitly passed via `--contracts` must exit 1!
        let fail_contract_path = dir.path().join("fail.play.json");
        let fail_contract = r#"{
            "scene": "scenes/arena",
            "scenario": { "kind": "timeline", "entries": [] },
            "seeds": [1],
            "max_ticks": 10,
            "invariants": [
                { "kind": "stay_within_bounds", "id": "impossible_bounds", "entity": "hero", "aabb": { "min": [50.0, 50.0, -5.0], "max": [60.0, 60.0, 5.0] } }
            ]
        }"#;
        std::fs::write(&fail_contract_path, fail_contract).expect("write fail contract");

        let mut fail_out = Vec::new();
        let mut fail_err = Vec::new();
        let fail_code = execute_cli(
            [
                "play",
                "--headless",
                "--project",
                dir.path().to_str().unwrap(),
                "--contracts",
                fail_contract_path.to_str().unwrap(),
            ],
            None,
            &mut fail_out,
            &mut fail_err,
        );
        assert_eq!(fail_code, EXIT_RUNTIME_ERROR);
        let fail_text = String::from_utf8(fail_out).unwrap();
        assert!(fail_text.contains("status=FAIL"), "output: {fail_text}");
    }

    #[test]
    fn scene_render_bridge_and_offscreen_screenshot_engine_produce_identical_rgba8_digest_on_3d_world()
     {
        use std::collections::BTreeMap;

        use serde_json::json;
        use tethys_argus::{RecordedSceneSnapshot, SceneGeometrySummary};
        use tethys_assets::{AssetPipeline, AssetProjectProfile, ColliderMode, IngestOptions};
        use tethys_core::math::{Mat4, Quat, Vec3};
        use tethys_ecs::World;
        use tethys_player::{DebugToggles, RenderSceneContext, SceneRenderBridge};
        use tethys_render::{
            OffscreenTarget, PresentationExtractor, RenderDevice, RenderDeviceConfig,
            blake3_rgba8_digest,
        };
        use tethys_scene::{CameraSpec, EntityAssetBindings, EnvironmentSpec};
        use tethys_sim::{
            CAMERA3D_FLAG_ACTIVE, Camera3D, GlobalTransform3D, POINT_LIGHT_FLAG_ACTIVE,
            PhysicsPlane, PointLight, SKELETAL_ANIM_FLAG_LOOP, SimClock, SkeletalAnimState,
            Transform3D, WorldProfile, WorldProfileConfig, anim_clip_id, register_sim_defaults,
        };

        // 1. Create a temporary workspace with a real rigged skinned `.glb` + colorful `.png` albedo.
        let dir = TempCliProject::new("bridge_mcp_3d_parity");
        let assets_dir = dir.path().join("assets");
        std::fs::create_dir_all(&assets_dir).expect("create assets dir");

        // Encode an 8x8 warm-gold RGBA PNG via the `png` crate.
        let mut png_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png_bytes, 8, 8);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("png header");
            let mut pixels = Vec::with_capacity(8 * 8 * 4);
            for y in 0..8u8 {
                for x in 0..8u8 {
                    let stripe = if (x + y) % 2 == 0 { 235 } else { 150 };
                    pixels.extend_from_slice(&[stripe, 170, 75, 255]);
                }
            }
            writer.write_image_data(&pixels).expect("png pixels");
        }
        std::fs::write(assets_dir.join("hero_albedo.png"), &png_bytes).expect("write png");

        // Build a minimal valid rigged `.glb` with 2 joints (`root`, `arm`), UVs, normals, skinning
        // weights, and a 90-degree rotation animation `Armature|Wave`.
        let mut bin = Vec::<u8>::new();
        let mut views = Vec::<serde_json::Value>::new();
        let mut accessors = Vec::<serde_json::Value>::new();

        let push_view = |bin: &mut Vec<u8>,
                         views: &mut Vec<serde_json::Value>,
                         data: &[u8],
                         target: Option<u32>|
         -> usize {
            while !bin.len().is_multiple_of(4) {
                bin.push(0);
            }
            let offset = bin.len();
            bin.extend_from_slice(data);
            let idx = views.len();
            let mut obj = json!({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": data.len(),
            });
            if let Some(t) = target {
                obj["target"] = json!(t);
            }
            views.push(obj);
            idx
        };

        // Top-facing diamond + wing prism visible clearly from Top-Down camera at y=6!
        let positions: [[f32; 3]; 6] = [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
            [0.0, 0.8, 0.0],
            [2.0, 0.4, 0.0],
        ];
        let uvs: [[f32; 2]; 6] = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.5],
            [1.0, 0.5],
        ];
        let indices: [u32; 24] = [
            0, 4, 1, 1, 4, 2, 2, 4, 3, 3, 4, 0, // center pyramid
            1, 5, 2, 1, 4, 5, 5, 4, 2, 0, 3, 2, // animated wing + base
        ];
        let joints: [[u16; 4]; 6] = [
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
        ];
        let weights: [[f32; 4]; 6] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ];

        // Positions accessor
        let mut pos_bytes = Vec::new();
        let mut pos_min = [f32::INFINITY; 3];
        let mut pos_max = [f32::NEG_INFINITY; 3];
        for p in &positions {
            for a in 0..3 {
                pos_min[a] = pos_min[a].min(p[a]);
                pos_max[a] = pos_max[a].max(p[a]);
                pos_bytes.extend_from_slice(&p[a].to_le_bytes());
            }
        }
        let pos_v = push_view(&mut bin, &mut views, &pos_bytes, Some(34962));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_v,
            "componentType": 5126,
            "count": positions.len(),
            "type": "VEC3",
            "min": pos_min,
            "max": pos_max,
        }));

        // UV accessor
        let mut uv_bytes = Vec::new();
        for uv in &uvs {
            uv_bytes.extend_from_slice(&uv[0].to_le_bytes());
            uv_bytes.extend_from_slice(&uv[1].to_le_bytes());
        }
        let uv_v = push_view(&mut bin, &mut views, &uv_bytes, Some(34962));
        let uv_acc = accessors.len();
        accessors.push(json!({
            "bufferView": uv_v,
            "componentType": 5126,
            "count": uvs.len(),
            "type": "VEC2",
        }));

        // Indices accessor
        let mut idx_bytes = Vec::new();
        for &i in &indices {
            idx_bytes.extend_from_slice(&i.to_le_bytes());
        }
        let idx_v = push_view(&mut bin, &mut views, &idx_bytes, Some(34963));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_v,
            "componentType": 5125,
            "count": indices.len(),
            "type": "SCALAR",
        }));

        // JOINTS_0 accessor
        let mut j_bytes = Vec::new();
        for j in &joints {
            for &c in j {
                j_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let j_v = push_view(&mut bin, &mut views, &j_bytes, Some(34962));
        let j_acc = accessors.len();
        accessors.push(json!({
            "bufferView": j_v,
            "componentType": 5123,
            "count": joints.len(),
            "type": "VEC4",
        }));

        // WEIGHTS_0 accessor
        let mut w_bytes = Vec::new();
        for w in &weights {
            for &c in w {
                w_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let w_v = push_view(&mut bin, &mut views, &w_bytes, Some(34962));
        let w_acc = accessors.len();
        accessors.push(json!({
            "bufferView": w_v,
            "componentType": 5126,
            "count": weights.len(),
            "type": "VEC4",
        }));

        // Inverse bind matrices (2 joints: root at origin, arm offset at +1 X)
        let root_bind = Mat4::IDENTITY;
        let arm_bind = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));
        let mut ibm_bytes = Vec::new();
        for m in [root_bind.inverse(), arm_bind.inverse()] {
            for c in m.to_cols_array() {
                ibm_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let ibm_v = push_view(&mut bin, &mut views, &ibm_bytes, None);
        let ibm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": ibm_v,
            "componentType": 5126,
            "count": 2,
            "type": "MAT4",
        }));

        // Animation timestamps [0.0, 1.0]
        let times = [0.0_f32, 1.0_f32];
        let mut t_bytes = Vec::new();
        for t in times {
            t_bytes.extend_from_slice(&t.to_le_bytes());
        }
        let t_v = push_view(&mut bin, &mut views, &t_bytes, None);
        let t_acc = accessors.len();
        accessors.push(json!({
            "bufferView": t_v,
            "componentType": 5126,
            "count": 2,
            "type": "SCALAR",
            "min": [0.0],
            "max": [1.0],
        }));

        // Animation rotation keyframes: identity -> +90 deg around Y
        let q0 = Quat::IDENTITY;
        let q1 = Quat::from_rotation_y(core::f32::consts::FRAC_PI_2);
        let mut r_bytes = Vec::new();
        for q in [q0, q1] {
            for c in [q.x, q.y, q.z, q.w] {
                r_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let r_v = push_view(&mut bin, &mut views, &r_bytes, None);
        let r_acc = accessors.len();
        accessors.push(json!({
            "bufferView": r_v,
            "componentType": 5126,
            "count": 2,
            "type": "VEC4",
        }));

        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let doc = json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": views,
            "accessors": accessors,
            "scene": 0,
            "scenes": [{ "nodes": [0, 2] }],
            "nodes": [
                { "name": "root", "children": [1] },
                { "name": "arm", "translation": [1.0, 0.0, 0.0] },
                { "name": "HeroMeshNode", "mesh": 0, "skin": 0 }
            ],
            "skins": [{
                "inverseBindMatrices": ibm_acc,
                "joints": [0, 1],
                "skeleton": 0
            }],
            "materials": [{ "name": "hero_mat" }],
            "meshes": [{
                "name": "HeroMesh",
                "primitives": [{
                    "attributes": {
                        "POSITION": pos_acc,
                        "TEXCOORD_0": uv_acc,
                        "JOINTS_0": j_acc,
                        "WEIGHTS_0": w_acc
                    },
                    "indices": idx_acc,
                    "material": 0
                }]
            }],
            "animations": [{
                "name": "Armature|Wave",
                "samplers": [{
                    "input": t_acc,
                    "output": r_acc,
                    "interpolation": "LINEAR"
                }],
                "channels": [{
                    "sampler": 0,
                    "target": { "node": 1, "path": "rotation" }
                }]
            }]
        });
        let mut json_bytes = serde_json::to_vec(&doc).expect("serialize glb json");
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);
        std::fs::write(assets_dir.join("hero.glb"), &glb).expect("write glb");

        // Ingest both assets into `.tethys/cooked/` and load the published `AssetCatalog`.
        let pipeline = AssetPipeline::open(dir.path()).expect("open AssetPipeline");
        let opts = IngestOptions {
            collider_mode: Some(ColliderMode::None),
            project_profile: AssetProjectProfile::Full3D,
            ..IngestOptions::default()
        };
        let _ = pipeline
            .ingest_batch(
                &[
                    "assets/hero.glb".to_owned(),
                    "assets/hero_albedo.png".to_owned(),
                ],
                &opts,
            )
            .expect("ingest skinned glb + albedo png");
        let catalog = Arc::new(
            AssetCatalog::load_from_project_root(dir.path()).expect("load published catalog"),
        );

        // 2. Build a deterministic 3D World with:
        //    - Active vertical Top-Down Camera3D (`up = [0, 1, 0]` collinearity guard!)
        //    - Active PointLight
        //    - Skinned entity with `SkeletalAnimState` + Toon/KTX2 material binding.
        let build_test_world = || -> World {
            let mut world = World::with_seed(99);
            register_sim_defaults(&mut world, SimClock::HZ_60, WorldProfileConfig::full_3d())
                .expect("register sim defaults");
            world.seal().expect("seal world");

            let cam_ent = world.spawn();
            world.set_stable_name(cam_ent, "top_down_cam").unwrap();
            world
                .insert(
                    cam_ent,
                    Transform3D::from_pos_rot_scale(
                        Vec3::new(0.0, 6.0, 0.0),
                        Quat::IDENTITY,
                        Vec3::ONE,
                    ),
                )
                .unwrap();
            world
                .insert(
                    cam_ent,
                    Camera3D {
                        target: [0.0, 0.0, 0.0],
                        up: [0.0, 1.0, 0.0],
                        fov_deg: 50.0,
                        near: 0.1,
                        far: 100.0,
                        flags: CAMERA3D_FLAG_ACTIVE,
                    },
                )
                .unwrap();

            let light_ent = world.spawn();
            world.set_stable_name(light_ent, "key_point").unwrap();
            world
                .insert(
                    light_ent,
                    Transform3D::from_pos_rot_scale(
                        Vec3::new(1.5, 2.5, 1.5),
                        Quat::IDENTITY,
                        Vec3::ONE,
                    ),
                )
                .unwrap();
            world
                .insert(
                    light_ent,
                    PointLight {
                        color: [1.0, 0.85, 0.6],
                        intensity: 18.0,
                        range: 15.0,
                        flags: POINT_LIGHT_FLAG_ACTIVE,
                    },
                )
                .unwrap();

            let hero_ent = world.spawn();
            world.set_stable_name(hero_ent, "hero").unwrap();
            world
                .insert(
                    hero_ent,
                    Transform3D::from_pos_rot_scale(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
                )
                .unwrap();
            world
                .insert(hero_ent, GlobalTransform3D::from_mat4(Mat4::IDENTITY))
                .unwrap();
            world
                .insert(
                    hero_ent,
                    SkeletalAnimState {
                        start_tick: 0,
                        clip_hash: anim_clip_id("Armature|Wave"),
                        flags: SKELETAL_ANIM_FLAG_LOOP,
                    },
                )
                .unwrap();

            world
        };

        let mut entity_assets = BTreeMap::new();
        let mut materials = BTreeMap::new();
        materials.insert("albedo".to_owned(), "assets/hero_albedo.png".to_owned());
        entity_assets.insert(
            "hero".to_owned(),
            EntityAssetBindings {
                mesh: Some("assets/hero.glb".to_owned()),
                materials,
                shading: Some("toon".to_owned()),
                anim_clip: Some("Armature|Wave".to_owned()),
                ..EntityAssetBindings::default()
            },
        );

        let fallback_cam = CameraSpec {
            pos: [0.0, 2.0, 10.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            ..CameraSpec::default()
        };
        let env = EnvironmentSpec::default();
        let geometry = SceneGeometrySummary {
            scene_dir: "scenes/test".to_owned(),
            scene_id: "test".to_owned(),
            static_colliders: Vec::new(),
            dynamic_colliders: Vec::new(),
        };
        let width = 160u32;
        let height = 120u32;
        let tick = 15u64; // 0.25s -> 22.5 deg bone rotation (non-identity!)
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;

        // 3. Render via `tethys-player::SceneRenderBridge` on Lavapipe.
        let bridge_world = build_test_world();
        let device = RenderDevice::new_offscreen(
            RenderDeviceConfig::default().with_preference(AdapterPreference::SoftwareFallback),
        )
        .expect("Lavapipe offscreen device");
        let target =
            OffscreenTarget::new(&device, width, height, format).expect("offscreen target");
        let mut bridge = SceneRenderBridge::new(&device, format).expect("SceneRenderBridge");
        let mut extractor = PresentationExtractor::new();
        let scene_ctx = RenderSceneContext {
            camera_spec: &fallback_cam,
            environment: &env,
            world_profile: WorldProfile::Full3D,
            physics_plane: PhysicsPlane::XZ,
            entity_assets: &entity_assets,
            geometry: &geometry,
            catalog: catalog.as_ref(),
            ui_tree: None,
            scale_factor: 1.0,
            nav_world: None,
            nav_runtime: None,
        };
        let toggles = DebugToggles::default();
        let (_counters, _som) = bridge
            .render_world_to_target(
                &device,
                &bridge_world,
                &scene_ctx,
                &mut extractor,
                tick,
                1.0,
                &toggles,
                target.texture(),
                target.view(),
                width,
                height,
                format,
            )
            .expect("SceneRenderBridge render");
        let bridge_rgba = target
            .readback_rgba8(&device)
            .expect("bridge RGBA8 readback");
        let bridge_digest = blake3_rgba8_digest(&bridge_rgba);

        // Verify SceneRenderBridge inspection getters reflect active Top-Down Camera3D, PointLight,
        // and non-identity skeletal pose!
        let resolved_cam = bridge
            .last_resolved_camera()
            .expect("SceneRenderBridge must record last_resolved_camera");
        assert_eq!(resolved_cam.position, [0.0, 6.0, 0.0]);
        assert_eq!(resolved_cam.up, [0.0, 0.0, -1.0]);
        assert_eq!(bridge.last_punctual_light_count(), 1);
        assert_eq!(bridge.last_joint_palettes().len(), 2);
        assert!(
            !bridge.last_joint_palettes()[1].abs_diff_eq(Mat4::IDENTITY, 1e-3),
            "expected non-identity animated joint 1 skin matrix at tick {tick}"
        );
        assert!(bridge.cached_mesh_count() >= 1);
        assert!(bridge.cached_texture_count() >= 1);

        // 4. Render via `tethys-mcp::OffscreenScreenshotEngine` on Lavapipe.
        let mcp_world = build_test_world();
        let mcp_camera = build_and_validate_render_camera_for_world(
            &mcp_world,
            &fallback_cam,
            None,
            [width, height],
            WorldProfile::Full3D,
        )
        .expect("build_and_validate_render_camera_for_world");
        assert_eq!(mcp_camera, resolved_cam);

        let snapshot = RecordedSceneSnapshot {
            camera: fallback_cam,
            environment: env,
            world_profile: WorldProfileConfig::full_3d(),
            entity_assets,
            ui_document: None,
        };
        let req = ScreenshotRequestData {
            tick,
            scene: "scenes/test".to_owned(),
            world: mcp_world,
            scene_snapshot: snapshot,
            geometry,
            catalog,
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
        let mut engine = OffscreenScreenshotEngine::new_with_preference(
            width,
            height,
            AdapterPreference::SoftwareFallback,
        )
        .expect("OffscreenScreenshotEngine");
        let capture = engine
            .capture_screenshot(&req)
            .expect("OffscreenScreenshotEngine capture");

        // Decode lossless PNG back to raw RGBA8 and assert bit-for-bit BLAKE3 parity!
        let decoder = png::Decoder::new(capture.encoded_bytes.as_slice());
        let mut reader = decoder.read_info().expect("png info");
        let mut mcp_rgba = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut mcp_rgba).expect("png frame");
        mcp_rgba.truncate(info.buffer_size());
        let mcp_digest = blake3_rgba8_digest(&mcp_rgba);

        assert_eq!(
            bridge_digest, mcp_digest,
            "SceneRenderBridge and OffscreenScreenshotEngine MUST produce bit-identical RGBA8 BLAKE3 digests!"
        );

        // Ensure the frame is genuinely non-blank (skinned Toon/KTX2 mesh + PointLight rendered).
        let distinct_colors: BTreeSet<[u8; 4]> = bridge_rgba
            .chunks_exact(4)
            .map(|px| [px[0], px[1], px[2], px[3]])
            .collect();
        assert!(
            distinct_colors.len() >= 4,
            "expected non-blank shaded 3D render, got only {} distinct colors",
            distinct_colors.len()
        );
    }

    #[test]
    fn tethys_check_validates_shaders_missing_and_non_portable_with_exact_file_line() {
        let tmp = TempCliProject::new("check_shaders");
        let valid_script = "--!strict\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): () end\nreturn M\n";
        write_cli_test_project(tmp.path(), valid_script);

        // Bind a missing shader on `hero` in `scenes/arena/layers/actors.layer.json` AND place a
        // non-portable `#include` + `RayQuery` shader inside `shaders/bad_rt.slang`.
        let actors_layer = r#"{
            "schema_version": 1,
            "name": "actors",
            "entities": [
                {
                    "id": "hero",
                    "assets": {
                        "shader": "shaders/missing.slang"
                    },
                    "components": {
                        "Transform3D": { "pos": [0.0, 2.0, 0.0] }
                    }
                }
            ]
        }"#;
        std::fs::write(
            tmp.path().join("scenes/arena/layers/actors.layer.json"),
            actors_layer,
        )
        .unwrap();

        std::fs::create_dir_all(tmp.path().join("shaders")).unwrap();
        std::fs::write(
            tmp.path().join("shaders/bad_rt.slang"),
            "// line 1 ok\n#include \"forbidden.slang\"\nRayQuery<0> q;\n",
        )
        .unwrap();

        let mut json_out = Vec::new();
        let mut json_err = Vec::new();
        let code = execute_cli(
            ["check", "--project", tmp.path().to_str().unwrap(), "--json"],
            None,
            &mut json_out,
            &mut json_err,
        );
        assert_eq!(code, EXIT_RUNTIME_ERROR);
        assert!(json_err.is_empty());

        let parsed: serde_json::Value =
            serde_json::from_slice(&json_out).expect("valid JSON CheckReport");
        assert_eq!(parsed["ok"], false);
        assert_eq!(parsed["checked_shaders"], 1);

        let diags = parsed["diagnostics"].as_array().expect("diagnostics array");
        assert!(
            diags.iter().any(|d| d["code"] == "ERR_SHADER_NOT_FOUND"),
            "expected ERR_SHADER_NOT_FOUND in {diags:?}"
        );

        let inc_diag = diags
            .iter()
            .find(|d| d["code"] == tethys_render::ERR_SLANG_INCLUDE_FORBIDDEN)
            .expect("expected ERR_SLANG_INCLUDE_FORBIDDEN");
        assert_eq!(inc_diag["file"], "shaders/bad_rt.slang");
        assert_eq!(inc_diag["line"], 2);

        let rt_diag = diags
            .iter()
            .find(|d| d["code"] == tethys_render::ERR_SLANG_UNSUPPORTED_PROFILE)
            .expect("expected ERR_SLANG_UNSUPPORTED_PROFILE");
        assert_eq!(rt_diag["file"], "shaders/bad_rt.slang");
        assert_eq!(rt_diag["line"], 3);

        // Also verify text summary includes `shaders=1`.
        let mut text_out = Vec::new();
        let mut text_err = Vec::new();
        let text_code = execute_cli(
            ["check", "--project", tmp.path().to_str().unwrap()],
            None,
            &mut text_out,
            &mut text_err,
        );
        assert_eq!(text_code, EXIT_RUNTIME_ERROR);
        let text = String::from_utf8(text_out).unwrap();
        assert!(
            text.contains("shaders=1"),
            "expected 'shaders=1' in check text summary: {text}"
        );
    }

    #[test]
    fn parse_play_overlays_accepts_navmesh_alone_and_combined() {
        assert!(PLAY_USAGE.contains("navmesh"));

        let single = parse_overlays_csv("--overlays", "navmesh").expect("parse navmesh");
        assert_eq!(single.len(), 1);
        assert!(single.contains(&ArgusOverlayKind::Navmesh));

        let combined = parse_overlays_csv("--overlays", "set_of_mark,navmesh")
            .expect("parse set_of_mark,navmesh");
        assert_eq!(combined.len(), 2);
        assert!(combined.contains(&ArgusOverlayKind::SetOfMark));
        assert!(combined.contains(&ArgusOverlayKind::Navmesh));

        let err = parse_overlays_csv("--overlays", "unknown_layer")
            .expect_err("unknown overlay must fail");
        assert!(err.0.contains("navmesh"));
    }

    #[test]
    fn tethys_play_headless_contracts_enforces_architectural_gpu_budgets() {
        let require_lavapipe = env::var("TETHYS_REQUIRE_LAVAPIPE")
            .ok()
            .is_some_and(|v| v == "1");
        if tethys_render::RenderDevice::new_offscreen(
            tethys_render::RenderDeviceConfig::default()
                .with_preference(AdapterPreference::SoftwareFallback),
        )
        .is_err()
        {
            assert!(
                !require_lavapipe,
                "TETHYS_REQUIRE_LAVAPIPE=1 but offscreen Lavapipe device unavailable"
            );
            return;
        }

        let tmp = TempCliProject::new("play_contracts_gpu_budgets");
        let valid_script = "--!strict\nlocal M = {}\nfunction M.on_pre_physics(_w: World, _c: CommandBuffer): () end\nreturn M\n";
        write_cli_test_project(tmp.path(), valid_script);

        let contracts_dir = tmp.path().join("contracts");
        std::fs::create_dir_all(&contracts_dir).unwrap();

        let generous_path = contracts_dir.join("generous.play.json");
        std::fs::write(
            &generous_path,
            r#"{
                "scenario": { "kind": "timeline", "entries": [] },
                "seeds": [1],
                "max_ticks": 4,
                "budgets": {
                    "max_sim_tick_us": 1,
                    "max_draw_calls": 10000,
                    "max_triangles": 1000000,
                    "max_overdraw_ratio": 100.0,
                    "max_vram_estimate_mb": 4096.0,
                    "gpu_budget_ticks": [0]
                }
            }"#,
        )
        .unwrap();

        let mut pass_out = Vec::new();
        let mut pass_err = Vec::new();
        let pass_code = execute_cli(
            [
                "play",
                "--project",
                tmp.path().to_str().unwrap(),
                "--headless",
                "--software",
                "--width",
                "96",
                "--height",
                "64",
                "--contracts",
                generous_path.to_str().unwrap(),
            ],
            None,
            &mut pass_out,
            &mut pass_err,
        );
        let pass_stdout = String::from_utf8(pass_out).unwrap();
        let pass_stderr = String::from_utf8(pass_err).unwrap();
        assert_eq!(
            pass_code, EXIT_OK,
            "generous GPU budget contract should pass; stdout={pass_stdout} stderr={pass_stderr}"
        );
        assert!(
            pass_stdout.contains("status=PASS"),
            "expected status=PASS in stdout: {pass_stdout}"
        );

        let tight_path = contracts_dir.join("tight.play.json");
        std::fs::write(
            &tight_path,
            r#"{
                "scenario": { "kind": "timeline", "entries": [] },
                "seeds": [1],
                "max_ticks": 4,
                "budgets": {
                    "max_draw_calls": 0,
                    "max_vram_estimate_mb": 0.0001,
                    "gpu_budget_ticks": [0]
                }
            }"#,
        )
        .unwrap();

        let run_tight_at_resolution = |w: &str, h: &str| -> Vec<String> {
            let mut fail_out = Vec::new();
            let mut fail_err = Vec::new();
            let fail_code = execute_cli(
                [
                    "play",
                    "--project",
                    tmp.path().to_str().unwrap(),
                    "--headless",
                    "--software",
                    "--width",
                    w,
                    "--height",
                    h,
                    "--contracts",
                    tight_path.to_str().unwrap(),
                ],
                None,
                &mut fail_out,
                &mut fail_err,
            );
            let fail_stdout = String::from_utf8(fail_out).unwrap();
            assert_eq!(
                fail_code, EXIT_RUNTIME_ERROR,
                "tight GPU budget contract must fail at {w}x{h}; stdout={fail_stdout}"
            );
            assert!(
                fail_stdout.contains("status=FAIL") && fail_stdout.contains("[gpu-budget]"),
                "expected status=FAIL and [gpu-budget] violation at {w}x{h}; stdout={fail_stdout}"
            );
            fail_stdout
                .lines()
                .filter(|line| line.contains("[gpu-budget]"))
                .map(str::to_owned)
                .collect()
        };

        let small_res_violations = run_tight_at_resolution("96", "64");
        let canonical_res_violations = run_tight_at_resolution(
            &DEFAULT_SCREENSHOT_WIDTH.to_string(),
            &DEFAULT_SCREENSHOT_HEIGHT.to_string(),
        );
        let large_res_violations = run_tight_at_resolution("1280", "720");

        assert!(
            small_res_violations
                .iter()
                .any(|line| line.contains("vram_estimate_mb")),
            "expected vram_estimate_mb violation line: {small_res_violations:?}"
        );
        assert_eq!(
            small_res_violations, canonical_res_violations,
            "CLI --contracts GPU budget evaluation must ignore --width/--height and match canonical 640x360 MCP resolution"
        );
        assert_eq!(
            large_res_violations, canonical_res_violations,
            "CLI --contracts GPU budget evaluation at 1280x720 must match canonical 640x360 MCP resolution"
        );
    }
}
