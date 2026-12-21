//! Pure newline-delimited JSON-RPC 2.0 stdio transport with bounded line buffering (`8 MiB`
//! default), per-frame writer flushing, and automatic RAII [`TransportLeaseGuard`] session
//! reclamation on `EOF`, error, or panic unwind.

use std::io::{BufRead, Write};
use std::sync::Arc;

use crate::error::{McpError, McpResult};
use crate::protocol::{DispatchOutcome, build_error_response, dispatch_json_rpc_str};
use crate::session::{SessionPool, TransportLeaseGuard};

/// Default maximum byte length of a single stdio JSON-RPC line (`8 MiB`).
pub const DEFAULT_MAX_STDIO_LINE_BYTES: usize = 8 * 1024 * 1024;

/// Serves MCP JSON-RPC 2.0 frames over `reader` and `writer` using
/// [`DEFAULT_MAX_STDIO_LINE_BYTES`] (`8 MiB`) and automatic session lease reclamation on exit.
pub fn serve_stdio<R: BufRead, W: Write>(
    pool: Arc<SessionPool>,
    reader: R,
    writer: W,
) -> McpResult<()> {
    serve_stdio_with_max_line(pool, reader, writer, DEFAULT_MAX_STDIO_LINE_BYTES)
}

/// Serves MCP JSON-RPC 2.0 frames over `reader` and `writer` with a custom `max_line_bytes`
/// ceiling and automatic RAII [`TransportLeaseGuard`] reclamation on `EOF`, I/O error, or unwind.
pub fn serve_stdio_with_max_line<R: BufRead, W: Write>(
    pool: Arc<SessionPool>,
    mut reader: R,
    mut writer: W,
    max_line_bytes: usize,
) -> McpResult<()> {
    let effective_limit = max_line_bytes.max(64);
    let transport_id = pool.allocate_transport_id("stdio");
    let lease_guard = TransportLeaseGuard::new(Arc::clone(&pool), transport_id);

    let mut line_buf: Vec<u8> = Vec::new();

    loop {
        line_buf.clear();
        let outcome = read_bounded_line(&mut reader, &mut line_buf, effective_limit)?;
        match outcome {
            BoundedLineRead::Eof => break,
            BoundedLineRead::Oversized => {
                let err = McpError::Protocol {
                    reason: format!(
                        "JSON-RPC stdio frame exceeded maximum line length ({effective_limit} bytes)"
                    ),
                };
                let resp = build_error_response(serde_json::Value::Null, &err);
                write_json_line(&mut writer, &resp)?;
                continue;
            }
            BoundedLineRead::Line => {}
        }

        if line_buf.last() == Some(&b'\r') {
            line_buf.pop();
        }

        let Ok(raw_str) = std::str::from_utf8(&line_buf) else {
            let err = McpError::ParseError {
                reason: "stdio frame is not valid UTF-8".to_owned(),
            };
            let resp = build_error_response(serde_json::Value::Null, &err);
            write_json_line(&mut writer, &resp)?;
            continue;
        };

        let trimmed = raw_str.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let DispatchOutcome::Response(resp_val) =
            dispatch_json_rpc_str(&pool, Some(lease_guard.transport_id()), trimmed)
        {
            write_json_line(&mut writer, &resp_val)?;
        }
    }

    Ok(())
}

enum BoundedLineRead {
    Line,
    Oversized,
    Eof,
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> McpResult<BoundedLineRead> {
    let mut oversized = false;

    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if oversized {
                return Ok(BoundedLineRead::Oversized);
            }
            if out.is_empty() {
                return Ok(BoundedLineRead::Eof);
            }
            return Ok(BoundedLineRead::Line);
        }

        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            if !oversized {
                if out.len().saturating_add(nl_pos) > max_bytes {
                    oversized = true;
                    out.clear();
                } else {
                    out.extend_from_slice(&available[..nl_pos]);
                }
            }
            reader.consume(nl_pos + 1);
            return if oversized {
                Ok(BoundedLineRead::Oversized)
            } else {
                Ok(BoundedLineRead::Line)
            };
        }

        let chunk_len = available.len();
        if !oversized {
            if out.len().saturating_add(chunk_len) > max_bytes {
                oversized = true;
                out.clear();
            } else {
                out.extend_from_slice(available);
            }
        }
        reader.consume(chunk_len);
    }
}

fn write_json_line<W: Write>(writer: &mut W, value: &serde_json::Value) -> McpResult<()> {
    let serialized = serde_json::to_string(value).map_err(|err| McpError::Internal {
        reason: format!("failed to serialize JSON-RPC response: {err}"),
    })?;
    writer.write_all(serialized.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use serde_json::{Value, json};

    use super::*;
    use crate::session::tests::build_test_pool;

    #[test]
    fn stdio_roundtrip_flushes_frames_skips_notifications_and_reclaims_unclosed_sessions_on_eof() {
        let pool = build_test_pool();
        assert_eq!(pool.active_sessions(), 0);

        // Send `initialize` -> empty line -> `notifications/initialized` -> `tools/list` ->
        // `tools/call` (`session.fork` WITHOUT `session.close`) -> `EOF`!
        let frames = [
            serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }))
            .unwrap(),
            String::new(),
            "   \r".to_owned(),
            serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }))
            .unwrap(),
            serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list"
            }))
            .unwrap(),
            serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "session.fork",
                    "arguments": {}
                }
            }))
            .unwrap(),
            serde_json::to_string(&json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "project.info",
                    "arguments": {}
                }
            }))
            .unwrap(),
        ];

        let input_wire = format!("{}\n", frames.join("\n"));
        let reader = Cursor::new(input_wire.into_bytes());
        let mut output_buf: Vec<u8> = Vec::new();

        serve_stdio(Arc::clone(&pool), reader, &mut output_buf).unwrap();

        // Immediately upon EOF return, `TransportLeaseGuard` MUST have reclaimed the unclosed
        // `SimSession` forked in request #3 and unregistered the stdio transport!
        assert_eq!(
            pool.active_sessions(),
            0,
            "TransportLeaseGuard must reclaim unclosed stdio SimSessions on EOF"
        );
        assert_eq!(
            pool.live_transport_count(),
            0,
            "TransportLeaseGuard must unregister stdio transport on EOF"
        );

        let output_text = String::from_utf8(output_buf).unwrap();
        let lines: Vec<&str> = output_text.lines().collect();
        // Exactly 4 responses (`initialize`, `tools/list`, `session.fork`, `project.info`) —
        // zero output lines for empty lines or `notifications/initialized`!
        assert_eq!(lines.len(), 4, "unexpected stdio output lines: {lines:?}");

        let r1: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(r1["id"], 1);
        assert_eq!(r1["result"]["protocolVersion"], "2025-03-26");

        let r2: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(r2["id"], 2);
        assert_eq!(r2["result"]["tools"].as_array().unwrap().len(), 17);

        let r3: Value = serde_json::from_str(lines[2]).unwrap();
        assert_eq!(r3["id"], 3);
        assert_eq!(r3["result"]["isError"], false);
        assert!(
            r3["result"]["structuredContent"]["session_id"]
                .as_str()
                .unwrap()
                .starts_with("sim_")
        );

        // During request #4 (before EOF), `active_sessions` WAS 1!
        let r4: Value = serde_json::from_str(lines[3]).unwrap();
        assert_eq!(r4["id"], 4);
        assert_eq!(
            r4["result"]["structuredContent"]["active_sessions"],
            json!(1)
        );
    }

    #[test]
    fn stdio_enforces_bounded_line_length_without_aborting_subsequent_frames() {
        let pool = build_test_pool();
        let oversized = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\",\"pad\":\"{}\"}}",
            "x".repeat(512)
        );
        let valid_ping =
            serde_json::to_string(&json!({"jsonrpc": "2.0", "id": 2, "method": "ping"})).unwrap();
        let wire = format!("{oversized}\n{valid_ping}\n");

        let mut out = Vec::new();
        serve_stdio_with_max_line(pool, Cursor::new(wire.into_bytes()), &mut out, 128).unwrap();

        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);

        let err_resp: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(err_resp["error"]["code"], -32600);

        let ok_resp: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(ok_resp["id"], 2);
        assert_eq!(ok_resp["result"], json!({}));
    }
}
