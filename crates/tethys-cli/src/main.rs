//! Command-line entry point (`tethys`) for Tethys workspace validation, simulation, and MCP hosting.

#![deny(missing_docs)]

use std::env;
use std::fmt;
use std::io::{self, Write};
use std::panic::PanicHookInfo;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use tethys_mcp::{
    DEFAULT_HTTP_BIND, DEFAULT_HTTP_MAX_CONNECTIONS, DEFAULT_HTTP_READ_TIMEOUT_MS,
    DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_MS, DEFAULT_HTTP_WRITE_TIMEOUT_MS,
    DEFAULT_MAX_RUNS_PER_SESSION, DEFAULT_MAX_SESSIONS, HttpServerConfig, McpResult, SessionPool,
    SharedProjectBase, serve_http, serve_stdio,
};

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
  mcp        Run the Tethys Model Context Protocol (MCP) server

Options:
  -h, --help       Print help information
  -V, --version    Print version information
";

const MCP_USAGE: &str = "\
Usage: tethys mcp [OPTIONS]

Options:
  --project <dir>                  Project directory to load (default: .)
  --transport <stdio|http>         MCP transport mode (default: stdio)
  --bind <host:port>               HTTP bind address (default: 127.0.0.1:8787)
  --auth-token <token>             Bearer auth token for HTTP mode (or TETHYS_MCP_AUTH_TOKEN)
  --max-sessions <n>               Maximum concurrent simulation sessions (default: 16, >= 1)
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

/// Parsed top-level CLI command.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CliCommand {
    HelpTopLevel,
    HelpMcp,
    Version,
    Mcp(McpCliArgs),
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

fn parse_u64(flag: &str, raw: &str) -> Result<u64, CliParseError> {
    raw.parse::<u64>().map_err(|_| {
        CliParseError(format!(
            "invalid non-negative integer for '{flag}': '{raw}'"
        ))
    })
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
            "missing subcommand (expected 'mcp'; run 'tethys --help' for usage)".to_owned(),
        ));
    };

    match first.as_str() {
        "-h" | "--help" => Ok(CliCommand::HelpTopLevel),
        "-V" | "--version" => Ok(CliCommand::Version),
        "mcp" => parse_mcp_args(iter, env_auth_token),
        other => Err(CliParseError(format!(
            "unknown subcommand or option '{other}' (run 'tethys --help' for usage)"
        ))),
    }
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
        CliCommand::HelpMcp => {
            let _ = out.write_all(MCP_USAGE.as_bytes());
            let _ = out.flush();
            Some(EXIT_OK)
        }
        CliCommand::Version => {
            let _ = writeln!(out, "tethys {CLI_VERSION}");
            let _ = out.flush();
            Some(EXIT_OK)
        }
        CliCommand::Mcp(_) => None,
    }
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

    let CliCommand::Mcp(mcp_args) = command else {
        return EXIT_OK;
    };

    if let Err(mcp_err) = run_mcp(&mcp_args) {
        write_error_line(err, &mcp_err.to_string(), mcp_args.auth_token.as_deref());
        return EXIT_RUNTIME_ERROR;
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
}
