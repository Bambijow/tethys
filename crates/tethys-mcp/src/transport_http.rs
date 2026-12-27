//! Hardened pure-`std::net::TcpListener` MCP Streamable HTTP/1.1 & Server-Sent Events (SSE)
//! transport on `/mcp`.
//!
//! Enforces bounded concurrent worker/SSE connections (`503 Service Unavailable`), socket
//! read/write timeouts, ASCII case-insensitive header parsing, strict `Content-Length` framing
//! over a single persistent `BufReader` per connection (zero over-reading across keep-alive
//! requests), `501 Not Implemented` on `Transfer-Encoding: chunked`, `411 Length Required` on
//! `POST` missing `Content-Length`, `413 Payload Too Large` on oversized bodies, constant-time
//! Bearer token authentication with `[REDACTED]` `Debug` formatting, and `DELETE /mcp` transport
//! lease reclamation.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::{Value, json};

use crate::error::{JSONRPC_MERGE_CONFLICT, McpError, McpResult};
use crate::monotonic_now_ms;
use crate::protocol::{
    DispatchOutcome, build_error_response, dispatch_json_rpc_value, is_initialize_payload,
};
use crate::session::{SessionPool, TransportSessionId};

/// Default bind address for the MCP Streamable HTTP server (`"127.0.0.1:8787"`).
pub const DEFAULT_HTTP_BIND: &str = "127.0.0.1:8787";
/// Default maximum concurrent HTTP + SSE connections (`64`).
pub const DEFAULT_HTTP_MAX_CONNECTIONS: usize = 64;
/// Default maximum HTTP request body size (`8 MiB`).
pub const DEFAULT_HTTP_MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
/// Default socket read timeout in milliseconds (`30_000` ms = 30 s).
pub const DEFAULT_HTTP_READ_TIMEOUT_MS: u64 = 30_000;
/// Default socket write timeout in milliseconds (`30_000` ms = 30 s).
pub const DEFAULT_HTTP_WRITE_TIMEOUT_MS: u64 = 30_000;
/// Default HTTP session idle expiry timeout in milliseconds (`300_000` ms = 5 minutes).
pub const DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_MS: u64 = 300_000;
/// Default maximum tracked HTTP `Mcp-Session-Id` entries (`128`).
pub const DEFAULT_HTTP_MAX_SESSIONS: usize = DEFAULT_HTTP_MAX_CONNECTIONS * 2;

/// Maximum permitted HTTP request header block size (`64 KiB`).
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
/// Polling slice duration for open `GET /mcp` SSE streams (`100` ms).
const SSE_POLL_INTERVAL_MS: u64 = 100;

/// Configuration for the hardened pure-`std::net::TcpListener` MCP Streamable HTTP/SSE server.
#[derive(Clone, PartialEq, Eq)]
pub struct HttpServerConfig {
    /// Local socket bind address (e.g. `"127.0.0.1:8787"` or `"127.0.0.1:0"`).
    pub bind: String,
    /// Optional Bearer authentication secret (redacted as `"[REDACTED]"` in `Debug` output).
    pub auth_token: Option<String>,
    /// Hard cap on concurrent active TCP connections (`503 Service Unavailable` when full).
    pub max_connections: usize,
    /// Hard cap on `Content-Length` request bodies in bytes (`413 Payload Too Large` when exceeded).
    pub max_body_bytes: usize,
    /// Per-socket read timeout in milliseconds (`0` disables timeout).
    pub read_timeout_ms: u64,
    /// Per-socket write timeout in milliseconds (`0` disables timeout).
    pub write_timeout_ms: u64,
    /// Idle timeout in milliseconds after which inactive HTTP sessions and their leased
    /// `SimSession`s are automatically reclaimed (`0` disables idle expiry).
    pub session_idle_timeout_ms: u64,
    /// Maximum tracked concurrent HTTP `Mcp-Session-Id` entries (`0` derives
    /// `max_connections.saturating_mul(2).max(32)`).
    pub max_http_sessions: usize,
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        Self {
            bind: DEFAULT_HTTP_BIND.to_owned(),
            auth_token: None,
            max_connections: DEFAULT_HTTP_MAX_CONNECTIONS,
            max_body_bytes: DEFAULT_HTTP_MAX_BODY_BYTES,
            read_timeout_ms: DEFAULT_HTTP_READ_TIMEOUT_MS,
            write_timeout_ms: DEFAULT_HTTP_WRITE_TIMEOUT_MS,
            session_idle_timeout_ms: DEFAULT_HTTP_SESSION_IDLE_TIMEOUT_MS,
            max_http_sessions: DEFAULT_HTTP_MAX_CONNECTIONS.saturating_mul(2).max(32),
        }
    }
}

impl fmt::Debug for HttpServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_auth = if self.auth_token.is_some() {
            "[REDACTED]"
        } else {
            "[NONE:REDACTED]"
        };
        f.debug_struct("HttpServerConfig")
            .field("bind", &self.bind)
            .field("auth_token", &redacted_auth)
            .field("max_connections", &self.max_connections)
            .field("max_body_bytes", &self.max_body_bytes)
            .field("read_timeout_ms", &self.read_timeout_ms)
            .field("write_timeout_ms", &self.write_timeout_ms)
            .field("session_idle_timeout_ms", &self.session_idle_timeout_ms)
            .field("max_http_sessions", &self.max_http_sessions)
            .finish()
    }
}

#[derive(Clone, Copy, Debug)]
struct HttpSessionMeta {
    last_activity_ms: u64,
    last_activity_seq: u64,
}

struct ActiveStreamEntry {
    stream: TcpStream,
    sse_session: Option<TransportSessionId>,
}

struct SharedHttpState {
    pool: Arc<SessionPool>,
    config: HttpServerConfig,
    shutdown: AtomicBool,
    active_connections: AtomicUsize,
    next_stream_id: AtomicU64,
    next_activity_seq: AtomicU64,
    http_sessions: Mutex<BTreeMap<TransportSessionId, HttpSessionMeta>>,
    active_streams: Mutex<BTreeMap<u64, ActiveStreamEntry>>,
}

impl SharedHttpState {
    fn effective_max_http_sessions(&self) -> usize {
        if self.config.max_http_sessions == 0 {
            self.config.max_connections.saturating_mul(2).max(32)
        } else {
            self.config.max_http_sessions
        }
    }

    fn is_meta_expired(&self, meta: HttpSessionMeta, now_ms: u64) -> bool {
        let timeout = self.config.session_idle_timeout_ms;
        timeout > 0 && now_ms.saturating_sub(meta.last_activity_ms) >= timeout
    }

    fn sweep_expired_http_sessions(&self) -> usize {
        if self.config.session_idle_timeout_ms == 0 {
            return 0;
        }
        let now = monotonic_now_ms();
        let expired: Vec<TransportSessionId> = {
            let mut sessions = self.lock_sessions();
            let expired_ids: Vec<TransportSessionId> = sessions
                .iter()
                .filter(|&(_, &meta)| self.is_meta_expired(meta, now))
                .map(|(tid, _)| tid.clone())
                .collect();
            for tid in &expired_ids {
                sessions.remove(tid);
            }
            expired_ids
        };

        let count = expired.len();
        for tid in expired {
            self.close_sse_streams_for_session(&tid);
            let _ = self.pool.reclaim_transport(&tid);
        }
        count
    }

    fn create_http_session(&self) -> TransportSessionId {
        let _ = self.sweep_expired_http_sessions();
        let now = monotonic_now_ms();
        let seq = self.next_activity_seq.fetch_add(1, Ordering::SeqCst);
        let tid = self.pool.allocate_http_transport_id();
        self.pool.register_transport(&tid);
        let limit = self.effective_max_http_sessions();

        let evicted: Vec<TransportSessionId> = {
            let mut sessions = self.lock_sessions();
            let mut evicted_ids = Vec::new();
            while sessions.len() >= limit {
                let oldest = sessions
                    .iter()
                    .min_by_key(|(_, meta)| (meta.last_activity_ms, meta.last_activity_seq))
                    .map(|(k, _)| k.clone());
                let Some(old_tid) = oldest else {
                    break;
                };
                sessions.remove(&old_tid);
                evicted_ids.push(old_tid);
            }
            sessions.insert(
                tid.clone(),
                HttpSessionMeta {
                    last_activity_ms: now,
                    last_activity_seq: seq,
                },
            );
            evicted_ids
        };

        for old_tid in evicted {
            self.close_sse_streams_for_session(&old_tid);
            let _ = self.pool.reclaim_transport(&old_tid);
        }
        tid
    }

    fn touch_http_session(&self, tid: &TransportSessionId) -> bool {
        let now = monotonic_now_ms();
        let expired = {
            let mut sessions = self.lock_sessions();
            let Some(meta) = sessions.get_mut(tid) else {
                return false;
            };
            if self.is_meta_expired(*meta, now) {
                sessions.remove(tid);
                true
            } else {
                meta.last_activity_ms = now;
                meta.last_activity_seq = self.next_activity_seq.fetch_add(1, Ordering::SeqCst);
                return true;
            }
        };

        if expired {
            self.close_sse_streams_for_session(tid);
            let _ = self.pool.reclaim_transport(tid);
        }
        false
    }

    fn has_http_session(&self, tid: &TransportSessionId) -> bool {
        let now = monotonic_now_ms();
        let expired = {
            let mut sessions = self.lock_sessions();
            let Some(&meta) = sessions.get(tid) else {
                return false;
            };
            if self.is_meta_expired(meta, now) {
                sessions.remove(tid);
                true
            } else {
                return true;
            }
        };

        if expired {
            self.close_sse_streams_for_session(tid);
            let _ = self.pool.reclaim_transport(tid);
        }
        false
    }

    fn remove_http_session(&self, tid: &TransportSessionId) -> bool {
        let _ = self.sweep_expired_http_sessions();
        let removed = self.lock_sessions().remove(tid).is_some();
        if removed {
            self.close_sse_streams_for_session(tid);
        }
        removed
    }

    fn register_active_stream(&self, stream: TcpStream) -> u64 {
        let id = self.next_stream_id.fetch_add(1, Ordering::SeqCst);
        self.lock_streams().insert(
            id,
            ActiveStreamEntry {
                stream,
                sse_session: None,
            },
        );
        id
    }

    fn mark_stream_as_sse(&self, stream_id: u64, tid: TransportSessionId) {
        if let Some(entry) = self.lock_streams().get_mut(&stream_id) {
            entry.sse_session = Some(tid);
        }
    }

    fn unregister_active_stream(&self, stream_id: u64) {
        self.lock_streams().remove(&stream_id);
    }

    fn close_sse_streams_for_session(&self, target_tid: &TransportSessionId) {
        let matching: Vec<TcpStream> = {
            let mut streams = self.lock_streams();
            let matching_ids: Vec<u64> = streams
                .iter()
                .filter_map(|(&id, entry)| {
                    (entry.sse_session.as_ref() == Some(target_tid)).then_some(id)
                })
                .collect();
            matching_ids
                .into_iter()
                .filter_map(|id| streams.remove(&id).map(|e| e.stream))
                .collect()
        };
        for sock in matching {
            let _ = sock.shutdown(Shutdown::Both);
        }
    }

    fn close_all_active_streams(&self) {
        let drained = {
            let mut streams = self.lock_streams();
            core::mem::take(&mut *streams)
        };
        for (_, entry) in drained {
            let _ = entry.stream.shutdown(Shutdown::Both);
        }
    }

    fn reclaim_all_sessions(&self) {
        let all: BTreeMap<TransportSessionId, HttpSessionMeta> =
            core::mem::take(&mut *self.lock_sessions());
        for tid in all.into_keys() {
            let _ = self.pool.reclaim_transport(&tid);
        }
        let _ = self.pool.reclaim_all_sessions();
    }

    fn lock_sessions(
        &self,
    ) -> std::sync::MutexGuard<'_, BTreeMap<TransportSessionId, HttpSessionMeta>> {
        self.http_sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_streams(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, ActiveStreamEntry>> {
        self.active_streams
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

struct ActiveStreamGuard {
    state: Arc<SharedHttpState>,
    stream_id: u64,
}

impl ActiveStreamGuard {
    fn register(state: &Arc<SharedHttpState>, stream: TcpStream) -> Self {
        let stream_id = state.register_active_stream(stream);
        Self {
            state: Arc::clone(state),
            stream_id,
        }
    }
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        self.state.unregister_active_stream(self.stream_id);
    }
}

struct ConnectionSlotGuard {
    state: Arc<SharedHttpState>,
}

impl Drop for ConnectionSlotGuard {
    fn drop(&mut self) {
        self.state.active_connections.fetch_sub(1, Ordering::SeqCst);
    }
}

fn try_acquire_connection_slot(state: &Arc<SharedHttpState>) -> Option<ConnectionSlotGuard> {
    let limit = state.config.max_connections;
    if limit == 0 {
        return None;
    }
    loop {
        let cur = state.active_connections.load(Ordering::SeqCst);
        if cur >= limit {
            return None;
        }
        if state
            .active_connections
            .compare_exchange(cur, cur + 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Some(ConnectionSlotGuard {
                state: Arc::clone(state),
            });
        }
    }
}

/// Running handle for a pure-`std::net::TcpListener` MCP Streamable HTTP/SSE server.
pub struct HttpServerHandle {
    local_addr: SocketAddr,
    state: Arc<SharedHttpState>,
    accept_thread: Option<JoinHandle<()>>,
    workers: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl fmt::Debug for HttpServerHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpServerHandle")
            .field("local_addr", &self.local_addr)
            .field(
                "active_connections",
                &self.state.active_connections.load(Ordering::SeqCst),
            )
            .field("shutdown", &self.state.shutdown.load(Ordering::SeqCst))
            .finish()
    }
}

/// Binds and starts the MCP Streamable HTTP/SSE server on `config.bind`.
pub fn serve_http(pool: Arc<SessionPool>, config: HttpServerConfig) -> McpResult<HttpServerHandle> {
    HttpServerHandle::bind(pool, config)
}

impl HttpServerHandle {
    /// Binds a `TcpListener` synchronously and spawns the bounded accept loop.
    pub fn bind(pool: Arc<SessionPool>, config: HttpServerConfig) -> McpResult<Self> {
        let listener = TcpListener::bind(&config.bind)?;
        let local_addr = listener.local_addr()?;

        let state = Arc::new(SharedHttpState {
            pool,
            config,
            shutdown: AtomicBool::new(false),
            active_connections: AtomicUsize::new(0),
            next_stream_id: AtomicU64::new(1),
            next_activity_seq: AtomicU64::new(1),
            http_sessions: Mutex::new(BTreeMap::new()),
            active_streams: Mutex::new(BTreeMap::new()),
        });
        let workers: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

        let accept_state = Arc::clone(&state);
        let accept_workers = Arc::clone(&workers);
        let accept_thread = thread::Builder::new()
            .name("tethys-mcp-http-accept".to_owned())
            .spawn(move || run_accept_loop(listener, accept_state, accept_workers))
            .map_err(|err| McpError::Io {
                reason: format!("failed to spawn HTTP accept thread: {err}"),
            })?;

        Ok(Self {
            local_addr,
            state,
            accept_thread: Some(accept_thread),
            workers,
        })
    }

    /// Returns the bound local [`SocketAddr`] (useful when binding `"127.0.0.1:0"` in tests).
    #[inline]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the number of currently active worker/SSE TCP connections.
    #[inline]
    pub fn active_connections(&self) -> usize {
        self.state.active_connections.load(Ordering::SeqCst)
    }

    /// Signals cooperative server shutdown, wakes the accept listener and all active keep-alive
    /// or SSE TCP connections, and reclaims any remaining `SimSession`s.
    pub fn shutdown(&self) {
        let was_running = !self.state.shutdown.swap(true, Ordering::SeqCst);
        self.state.close_all_active_streams();
        if was_running {
            let _ = TcpStream::connect_timeout(&self.local_addr, Duration::from_millis(100));
        }
        self.state.reclaim_all_sessions();
    }

    /// Signals shutdown and waits for the accept thread and all active worker threads to finish.
    pub fn join(mut self) -> McpResult<()> {
        self.shutdown_and_join_inner();
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn tracked_http_session_count(&self) -> usize {
        self.state.lock_sessions().len()
    }

    fn shutdown_and_join_inner(&mut self) {
        self.shutdown();
        if let Some(accept_handle) = self.accept_thread.take() {
            let _ = accept_handle.join();
        }
        // Close any stream accepted concurrently with `shutdown()` before joining workers.
        self.state.close_all_active_streams();
        let handles: Vec<JoinHandle<()>> = {
            let mut guard = self.workers.lock().unwrap_or_else(PoisonError::into_inner);
            core::mem::take(&mut *guard)
        };
        for handle in handles {
            let _ = handle.join();
        }
        self.state.reclaim_all_sessions();
    }
}

impl Drop for HttpServerHandle {
    fn drop(&mut self) {
        self.shutdown_and_join_inner();
    }
}

fn timeout_duration(ms: u64) -> Option<Duration> {
    (ms > 0).then(|| Duration::from_millis(ms))
}

fn run_accept_loop(
    listener: TcpListener,
    state: Arc<SharedHttpState>,
    workers: Arc<Mutex<Vec<JoinHandle<()>>>>,
) {
    loop {
        if state.shutdown.load(Ordering::SeqCst) {
            break;
        }

        let (mut stream, _peer) = match listener.accept() {
            Ok(pair) => pair,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => {
                if state.shutdown.load(Ordering::SeqCst) {
                    break;
                }
                thread::sleep(Duration::from_millis(5));
                continue;
            }
        };

        if state.shutdown.load(Ordering::SeqCst) {
            break;
        }

        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(timeout_duration(state.config.read_timeout_ms));
        let _ = stream.set_write_timeout(timeout_duration(state.config.write_timeout_ms));

        let Some(slot_guard) = try_acquire_connection_slot(&state) else {
            // At max_connections: immediately write 503 Service Unavailable and close without
            // spawning an unbounded worker thread!
            let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
            let body = br#"{"code":"ERR_SESSION_POOL_FULL","message":"HTTP server max_connections limit reached"}"#;
            let _ = write_http_response(
                &mut stream,
                503,
                "Service Unavailable",
                &[("Content-Type", "application/json")],
                body,
                false,
            );
            let _ = stream.shutdown(Shutdown::Both);
            continue;
        };

        let Ok(shutdown_clone) = stream.try_clone() else {
            let _ = stream.shutdown(Shutdown::Both);
            continue;
        };
        let stream_guard = ActiveStreamGuard::register(&state, shutdown_clone);
        if state.shutdown.load(Ordering::SeqCst) {
            let _ = stream.shutdown(Shutdown::Both);
            break;
        }

        // Prune already-completed worker JoinHandles before recording the new worker.
        {
            let mut guard = workers.lock().unwrap_or_else(PoisonError::into_inner);
            guard.retain(|h| !h.is_finished());
        }

        let worker_state = Arc::clone(&state);
        if let Ok(handle) = thread::Builder::new()
            .name("tethys-mcp-http-worker".to_owned())
            .spawn(move || {
                let _slot = slot_guard;
                let stream_id = stream_guard.stream_id;
                let _active_stream = stream_guard;
                handle_connection(stream, stream_id, &worker_state);
            })
        {
            let mut guard = workers.lock().unwrap_or_else(PoisonError::into_inner);
            guard.push(handle);
        }
    }
}

struct ParsedRequestHead {
    method: String,
    path: String,
    http_version: String,
    headers: BTreeMap<String, String>,
    duplicate_conflicting_content_length: bool,
}

enum ReadHeadOutcome {
    Eof,
    Timeout,
    HeaderTooLarge,
    Malformed,
    Head(ParsedRequestHead),
}

fn read_request_head<R: BufRead>(reader: &mut R) -> ReadHeadOutcome {
    let mut head_buf: Vec<u8> = Vec::with_capacity(512);

    loop {
        let available = match reader.fill_buf() {
            Ok(slice) => slice,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err)
                if err.kind() == ErrorKind::WouldBlock || err.kind() == ErrorKind::TimedOut =>
            {
                return ReadHeadOutcome::Timeout;
            }
            Err(_) => {
                return if head_buf.is_empty() {
                    ReadHeadOutcome::Eof
                } else {
                    ReadHeadOutcome::Malformed
                };
            }
        };

        if available.is_empty() {
            return if head_buf.is_empty() {
                ReadHeadOutcome::Eof
            } else {
                ReadHeadOutcome::Malformed
            };
        }

        // Consume strictly up to the end of `\r\n\r\n` so zero body or pipelined next-request
        // bytes are ever over-read or discarded!
        let mut consumed = 0usize;
        let mut found_terminator = false;
        for &byte in available {
            head_buf.push(byte);
            consumed += 1;
            if head_buf.len() > MAX_HTTP_HEADER_BYTES {
                reader.consume(consumed);
                return ReadHeadOutcome::HeaderTooLarge;
            }
            if head_buf.ends_with(b"\r\n\r\n") {
                found_terminator = true;
                break;
            }
        }
        reader.consume(consumed);

        if found_terminator {
            break;
        }
    }

    let raw_head = &head_buf[..head_buf.len() - 4];
    let Ok(head_str) = std::str::from_utf8(raw_head) else {
        return ReadHeadOutcome::Malformed;
    };

    let mut lines = head_str.split("\r\n");
    let Some(request_line) = lines.next() else {
        return ReadHeadOutcome::Malformed;
    };

    let mut req_parts = request_line.split_whitespace();
    let (Some(method), Some(raw_target), Some(version)) =
        (req_parts.next(), req_parts.next(), req_parts.next())
    else {
        return ReadHeadOutcome::Malformed;
    };
    if req_parts.next().is_some() || (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return ReadHeadOutcome::Malformed;
    }

    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_owned();
    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    let mut duplicate_conflicting_content_length = false;

    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((raw_name, raw_value)) = line.split_once(':') else {
            return ReadHeadOutcome::Malformed;
        };
        let name = raw_name.trim().to_ascii_lowercase();
        if name.is_empty() {
            return ReadHeadOutcome::Malformed;
        }
        let value = raw_value.trim().to_owned();

        if let Some(existing) = headers.get_mut(&name) {
            if name == "content-length" {
                if existing != &value {
                    duplicate_conflicting_content_length = true;
                }
            } else {
                existing.push_str(", ");
                existing.push_str(&value);
            }
        } else {
            headers.insert(name, value);
        }
    }

    ReadHeadOutcome::Head(ParsedRequestHead {
        method: method.to_owned(),
        path,
        http_version: version.to_owned(),
        headers,
        duplicate_conflicting_content_length,
    })
}

fn should_keep_alive(http_version: &str, connection_header: Option<&str>) -> bool {
    let has_token = |needle: &str| -> bool {
        connection_header.is_some_and(|hdr| {
            hdr.split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case(needle))
        })
    };

    if has_token("close") {
        return false;
    }
    if http_version == "HTTP/1.1" {
        true
    } else {
        has_token("keep-alive")
    }
}

/// Constant-time byte slice equality check using XOR accumulation without short-circuiting
/// content comparison on length mismatches.
pub fn constant_time_bytes_eq(provided: &[u8], expected: &[u8]) -> bool {
    let mut diff: usize = provided.len() ^ expected.len();
    for (idx, &exp_byte) in expected.iter().enumerate() {
        let prov_byte = provided.get(idx).copied().unwrap_or(0);
        diff |= usize::from(prov_byte ^ exp_byte);
    }
    diff == 0
}

/// Validates an HTTP `Authorization` header against `expected_token` using constant-time byte XOR
/// accumulation.
pub fn verify_bearer_auth(auth_header: Option<&str>, expected_token: &str) -> bool {
    let (has_bearer_scheme, candidate_bytes) = match auth_header {
        Some(raw) if raw.len() >= 7 && raw.as_bytes()[..7].eq_ignore_ascii_case(b"bearer ") => {
            (true, &raw.as_bytes()[7..])
        }
        _ => (false, &[][..]),
    };
    let token_matches = constant_time_bytes_eq(candidate_bytes, expected_token.as_bytes());
    has_bearer_scheme && token_matches
}

/// Determines whether the client's `Accept` header requests `text/event-stream` over plain
/// `application/json`.
pub fn prefers_sse_response(accept_header: Option<&str>) -> bool {
    let Some(accept) = accept_header else {
        return false;
    };

    let mut sse_choice: Option<(f32, usize)> = None;
    let mut json_choice: Option<(f32, usize)> = None;

    for (order_idx, raw_item) in accept.split(',').enumerate() {
        let mut params = raw_item.split(';');
        let Some(media_raw) = params.next() else {
            continue;
        };
        let media = media_raw.trim().to_ascii_lowercase();

        let mut q = 1.0_f32;
        for param in params {
            let trimmed = param.trim();
            if trimmed.len() >= 2
                && trimmed[..2].eq_ignore_ascii_case("q=")
                && let Ok(parsed_q) = trimmed[2..].trim().parse::<f32>()
                && parsed_q.is_finite()
            {
                q = parsed_q.clamp(0.0, 1.0);
            }
        }

        if media == "text/event-stream" {
            if sse_choice.is_none_or(|(prev_q, _)| q > prev_q) {
                sse_choice = Some((q, order_idx));
            }
        } else if media == "application/json" && json_choice.is_none_or(|(prev_q, _)| q > prev_q) {
            json_choice = Some((q, order_idx));
        }
    }

    let Some((sse_q, sse_idx)) = sse_choice else {
        return false;
    };
    if sse_q <= 0.0 {
        return false;
    }

    match json_choice {
        None => true,
        Some((json_q, _)) if sse_q > json_q => true,
        Some((json_q, _)) if json_q > sse_q => false,
        Some((_, json_idx)) => sse_idx < json_idx,
    }
}

fn handle_connection(mut writer: TcpStream, stream_id: u64, state: &Arc<SharedHttpState>) {
    let Ok(reader_sock) = writer.try_clone() else {
        return;
    };
    // Single persistent BufReader for the entire keep-alive connection lifetime!
    let mut reader = BufReader::new(reader_sock);

    while !state.shutdown.load(Ordering::SeqCst) {
        let head = match read_request_head(&mut reader) {
            ReadHeadOutcome::Eof | ReadHeadOutcome::Timeout => break,
            ReadHeadOutcome::HeaderTooLarge => {
                if !state.shutdown.load(Ordering::SeqCst) {
                    let _ = write_json_status(
                        &mut writer,
                        431,
                        "Request Header Fields Too Large",
                        &[],
                        &json!({"code": "ERR_PROTOCOL", "message": "HTTP headers exceed 64 KiB limit"}),
                        false,
                    );
                }
                break;
            }
            ReadHeadOutcome::Malformed => {
                if !state.shutdown.load(Ordering::SeqCst) {
                    let _ = write_json_status(
                        &mut writer,
                        400,
                        "Bad Request",
                        &[],
                        &json!({"code": "ERR_PROTOCOL", "message": "malformed HTTP/1.1 request"}),
                        false,
                    );
                }
                break;
            }
            ReadHeadOutcome::Head(parsed) => parsed,
        };

        let keep_alive = should_keep_alive(
            &head.http_version,
            head.headers.get("connection").map(String::as_str),
        );

        // 1. Constant-time Bearer authentication check right after headers and BEFORE reading any
        //    request body so unauthenticated callers cannot force reading up to `max_body_bytes`!
        if let Some(ref expected_token) = state.config.auth_token {
            let auth_hdr = head.headers.get("authorization").map(String::as_str);
            if !verify_bearer_auth(auth_hdr, expected_token) {
                let _ = write_json_status(
                    &mut writer,
                    401,
                    "Unauthorized",
                    &[("WWW-Authenticate", "Bearer")],
                    &json!({
                        "code": "ERR_UNAUTHORIZED",
                        "message": "missing or invalid Bearer authentication token"
                    }),
                    false,
                );
                break;
            }
        }

        // 2. Reject `Transfer-Encoding` (e.g. `chunked`) immediately with `501 Not Implemented`.
        if head.headers.contains_key("transfer-encoding") {
            let _ = write_json_status(
                &mut writer,
                501,
                "Not Implemented",
                &[],
                &json!({
                    "code": "ERR_PROTOCOL",
                    "message": "Transfer-Encoding is not supported; provide an explicit Content-Length"
                }),
                false,
            );
            break;
        }

        if head.duplicate_conflicting_content_length {
            let _ = write_json_status(
                &mut writer,
                400,
                "Bad Request",
                &[],
                &json!({
                    "code": "ERR_PROTOCOL",
                    "message": "conflicting duplicate Content-Length headers"
                }),
                false,
            );
            break;
        }

        // 3. Enforce strict `Content-Length` framing without over-reading!
        let body: Vec<u8> = match head.headers.get("content-length") {
            None => {
                if head.method.eq_ignore_ascii_case("POST") {
                    let _ = write_json_status(
                        &mut writer,
                        411,
                        "Length Required",
                        &[],
                        &json!({
                            "code": "ERR_PROTOCOL",
                            "message": "POST /mcp requires an explicit Content-Length header"
                        }),
                        false,
                    );
                    break;
                }
                Vec::new()
            }
            Some(cl_raw) => {
                let Ok(content_len) = cl_raw.parse::<usize>() else {
                    let _ = write_json_status(
                        &mut writer,
                        400,
                        "Bad Request",
                        &[],
                        &json!({
                            "code": "ERR_PROTOCOL",
                            "message": "invalid Content-Length integer"
                        }),
                        false,
                    );
                    break;
                };
                if content_len > state.config.max_body_bytes {
                    let _ = write_json_status(
                        &mut writer,
                        413,
                        "Payload Too Large",
                        &[],
                        &json!({
                            "code": "ERR_PROTOCOL",
                            "message": format!(
                                "Content-Length ({content_len}) exceeds max_body_bytes ({})",
                                state.config.max_body_bytes
                            )
                        }),
                        false,
                    );
                    break;
                }
                let mut buf = vec![0u8; content_len];
                if content_len > 0 && reader.read_exact(&mut buf).is_err() {
                    if !state.shutdown.load(Ordering::SeqCst) {
                        let _ = write_json_status(
                            &mut writer,
                            400,
                            "Bad Request",
                            &[],
                            &json!({
                                "code": "ERR_PROTOCOL",
                                "message": "unexpected EOF or timeout reading request body"
                            }),
                            false,
                        );
                    }
                    break;
                }
                buf
            }
        };

        // 4. Route matching (`/mcp`).
        if head.path != "/mcp" {
            if write_json_status(
                &mut writer,
                404,
                "Not Found",
                &[],
                &json!({
                    "code": "ERR_PROTOCOL",
                    "message": format!("unknown endpoint '{}'; expected '/mcp'", head.path)
                }),
                keep_alive,
            )
            .is_err()
                || !keep_alive
            {
                break;
            }
            continue;
        }

        // 5. Method dispatch on `/mcp`.
        if head.method.eq_ignore_ascii_case("POST") {
            let ok = handle_post_mcp(&mut writer, state, &head.headers, &body, keep_alive);
            if ok.is_err() || !keep_alive {
                break;
            }
        } else if head.method.eq_ignore_ascii_case("GET") {
            match handle_get_mcp(
                &mut writer,
                &mut reader,
                stream_id,
                state,
                &head.headers,
                keep_alive,
            ) {
                Ok(true) | Err(_) => break,
                Ok(false) => {
                    if !keep_alive {
                        break;
                    }
                }
            }
        } else if head.method.eq_ignore_ascii_case("DELETE") {
            let ok = handle_delete_mcp(&mut writer, state, &head.headers, keep_alive);
            if ok.is_err() || !keep_alive {
                break;
            }
        } else if write_json_status(
            &mut writer,
            405,
            "Method Not Allowed",
            &[("Allow", "GET, POST, DELETE")],
            &json!({
                "code": "ERR_PROTOCOL",
                "message": format!("HTTP method '{}' not allowed on '/mcp'", head.method)
            }),
            keep_alive,
        )
        .is_err()
            || !keep_alive
        {
            break;
        }
    }

    let _ = writer.shutdown(Shutdown::Both);
}

enum PostSessionResolution {
    Active(TransportSessionId),
    MissingForNonInit,
    UnknownOrExpired,
}

fn resolve_or_create_post_session(
    state: &SharedHttpState,
    supplied_header: Option<&str>,
    is_init: bool,
) -> PostSessionResolution {
    match supplied_header.map(str::trim).filter(|s| !s.is_empty()) {
        Some(existing) => {
            let tid = TransportSessionId(existing.to_owned());
            if state.touch_http_session(&tid) {
                PostSessionResolution::Active(tid)
            } else {
                PostSessionResolution::UnknownOrExpired
            }
        }
        None => {
            if is_init {
                PostSessionResolution::Active(state.create_http_session())
            } else {
                PostSessionResolution::MissingForNonInit
            }
        }
    }
}

fn payload_calls_session_fork(payload: &Value) -> bool {
    match payload {
        Value::Object(obj) => {
            obj.get("method").and_then(Value::as_str) == Some("tools/call")
                && obj
                    .get("params")
                    .and_then(|p| p.get("name"))
                    .and_then(Value::as_str)
                    == Some("session.fork")
        }
        Value::Array(items) => items.iter().any(payload_calls_session_fork),
        _ => false,
    }
}

fn is_single_session_fork_request(payload: &Value) -> bool {
    matches!(payload, Value::Object(_)) && payload_calls_session_fork(payload)
}

fn is_pool_full_outcome(outcome: &DispatchOutcome) -> bool {
    let DispatchOutcome::Response(resp) = outcome else {
        return false;
    };
    resp.get("result")
        .and_then(|r| r.get("isError"))
        .and_then(Value::as_bool)
        == Some(true)
        && resp
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .and_then(|sc| sc.get("code"))
            .and_then(Value::as_str)
            == Some("ERR_SESSION_POOL_FULL")
}

fn is_merge_conflict_response(resp: &Value) -> bool {
    match resp {
        Value::Object(obj) => {
            if obj
                .get("error")
                .and_then(|e| e.get("code"))
                .and_then(Value::as_i64)
                == Some(i64::from(JSONRPC_MERGE_CONFLICT))
            {
                return true;
            }
            let Some(result) = obj.get("result") else {
                return false;
            };
            if result.get("isError").and_then(Value::as_bool) != Some(true) {
                return false;
            }
            let Some(sc) = result.get("structuredContent") else {
                return false;
            };
            sc.get("http_status").and_then(Value::as_u64) == Some(409)
                || sc.get("code").and_then(Value::as_str) == Some("ERR_MERGE_CONFLICT")
        }
        Value::Array(items) => items.iter().any(is_merge_conflict_response),
        _ => false,
    }
}

fn handle_post_mcp(
    writer: &mut TcpStream,
    state: &SharedHttpState,
    headers: &BTreeMap<String, String>,
    body: &[u8],
    keep_alive: bool,
) -> std::io::Result<()> {
    let supplied_tid = headers.get("mcp-session-id").map(String::as_str);
    let use_sse = prefers_sse_response(headers.get("accept").map(String::as_str));

    let parsed_json = serde_json::from_slice::<Value>(body);
    let is_init = parsed_json.as_ref().is_ok_and(is_initialize_payload);

    let transport_id = match resolve_or_create_post_session(state, supplied_tid, is_init) {
        PostSessionResolution::Active(tid) => tid,
        PostSessionResolution::MissingForNonInit => {
            return write_json_status(
                writer,
                400,
                "Bad Request",
                &[],
                &json!({
                    "code": "ERR_INVALID_PARAMS",
                    "message": "POST /mcp requires an Mcp-Session-Id header for non-initialize requests"
                }),
                keep_alive,
            );
        }
        PostSessionResolution::UnknownOrExpired => {
            return write_json_status(
                writer,
                404,
                "Not Found",
                &[],
                &json!({
                    "code": "ERR_SESSION_NOT_FOUND",
                    "message": "unknown or expired Mcp-Session-Id"
                }),
                keep_alive,
            );
        }
    };

    let outcome = match parsed_json {
        Ok(payload) => {
            let calls_fork = payload_calls_session_fork(&payload);
            if calls_fork && state.pool.active_sessions() >= state.pool.max_sessions() {
                let _ = state.sweep_expired_http_sessions();
            }
            let retry_payload = is_single_session_fork_request(&payload).then(|| payload.clone());
            let first = dispatch_json_rpc_value(&state.pool, Some(&transport_id), payload);
            if is_pool_full_outcome(&first)
                && state.sweep_expired_http_sessions() > 0
                && let Some(retry_val) = retry_payload
            {
                dispatch_json_rpc_value(&state.pool, Some(&transport_id), retry_val)
            } else {
                first
            }
        }
        Err(err) => {
            let mcp_err = McpError::ParseError {
                reason: err.to_string(),
            };
            DispatchOutcome::Response(build_error_response(Value::Null, &mcp_err))
        }
    };

    match outcome {
        DispatchOutcome::Notification => write_http_response(
            writer,
            202,
            "Accepted",
            &[("Mcp-Session-Id", transport_id.as_str())],
            b"",
            keep_alive,
        ),
        DispatchOutcome::Response(resp_val) => {
            let (status_code, reason) = if is_merge_conflict_response(&resp_val) {
                (409, "Conflict")
            } else {
                (200, "OK")
            };
            let json_line = serde_json::to_string(&resp_val).unwrap_or_else(|_| "{}".to_owned());
            if use_sse {
                let sse_payload = format!("event: message\ndata: {json_line}\n\n");
                write_http_response(
                    writer,
                    status_code,
                    reason,
                    &[
                        ("Content-Type", "text/event-stream"),
                        ("Cache-Control", "no-cache"),
                        ("Mcp-Session-Id", transport_id.as_str()),
                    ],
                    sse_payload.as_bytes(),
                    keep_alive,
                )
            } else {
                write_http_response(
                    writer,
                    status_code,
                    reason,
                    &[
                        ("Content-Type", "application/json"),
                        ("Mcp-Session-Id", transport_id.as_str()),
                    ],
                    json_line.as_bytes(),
                    keep_alive,
                )
            }
        }
    }
}

fn handle_get_mcp(
    writer: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    stream_id: u64,
    state: &Arc<SharedHttpState>,
    headers: &BTreeMap<String, String>,
    keep_alive: bool,
) -> std::io::Result<bool> {
    let Some(existing) = headers
        .get("mcp-session-id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    else {
        write_json_status(
            writer,
            400,
            "Bad Request",
            &[],
            &json!({
                "code": "ERR_INVALID_PARAMS",
                "message": "GET /mcp requires an Mcp-Session-Id header"
            }),
            keep_alive,
        )?;
        return Ok(false);
    };

    let transport_id = TransportSessionId(existing.to_owned());
    if !state.touch_http_session(&transport_id) {
        write_json_status(
            writer,
            404,
            "Not Found",
            &[],
            &json!({
                "code": "ERR_SESSION_NOT_FOUND",
                "message": "unknown or expired Mcp-Session-Id"
            }),
            keep_alive,
        )?;
        return Ok(false);
    }

    let header_block = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nMcp-Session-Id: {}\r\n\r\n: connected\n\n",
        transport_id.as_str()
    );
    writer.write_all(header_block.as_bytes())?;
    writer.flush()?;

    state.mark_stream_as_sse(stream_id, transport_id.clone());

    let _ = reader
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(SSE_POLL_INTERVAL_MS)));

    let max_idle_slices = if state.config.read_timeout_ms == 0 {
        u64::MAX
    } else {
        (state.config.read_timeout_ms / SSE_POLL_INTERVAL_MS).max(1)
    };
    let mut idle_slices = 0u64;
    let mut probe = [0u8; 16];

    while !state.shutdown.load(Ordering::SeqCst) && state.has_http_session(&transport_id) {
        match reader.get_mut().read(&mut probe) {
            Ok(0) => break, // Client closed the SSE connection cleanly.
            Ok(_) => {
                idle_slices = 0;
            }
            Err(err)
                if err.kind() == ErrorKind::WouldBlock || err.kind() == ErrorKind::TimedOut =>
            {
                idle_slices = idle_slices.saturating_add(1);
                if idle_slices >= max_idle_slices {
                    break;
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }

    Ok(true)
}

fn handle_delete_mcp(
    writer: &mut TcpStream,
    state: &SharedHttpState,
    headers: &BTreeMap<String, String>,
    keep_alive: bool,
) -> std::io::Result<()> {
    let Some(raw_tid) = headers
        .get("mcp-session-id")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    else {
        return write_json_status(
            writer,
            400,
            "Bad Request",
            &[],
            &json!({
                "code": "ERR_INVALID_PARAMS",
                "message": "DELETE /mcp requires an Mcp-Session-Id header"
            }),
            keep_alive,
        );
    };

    let tid = TransportSessionId(raw_tid.to_owned());
    if !state.remove_http_session(&tid) {
        return write_json_status(
            writer,
            404,
            "Not Found",
            &[],
            &json!({
                "code": "ERR_SESSION_NOT_FOUND",
                "message": "unknown or already terminated Mcp-Session-Id"
            }),
            keep_alive,
        );
    }

    let _ = state.pool.reclaim_transport(&tid);
    write_no_content_response(writer, &[("Mcp-Session-Id", tid.as_str())], keep_alive)
}

fn write_json_status(
    writer: &mut TcpStream,
    status_code: u16,
    reason: &str,
    extra_headers: &[(&str, &str)],
    payload: &Value,
    keep_alive: bool,
) -> std::io::Result<()> {
    let body = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    let mut headers = Vec::with_capacity(extra_headers.len() + 1);
    headers.push(("Content-Type", "application/json"));
    headers.extend_from_slice(extra_headers);
    write_http_response(writer, status_code, reason, &headers, &body, keep_alive)
}

fn write_no_content_response(
    writer: &mut TcpStream,
    extra_headers: &[(&str, &str)],
    keep_alive: bool,
) -> std::io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let mut head = format!("HTTP/1.1 204 No Content\r\nConnection: {conn}\r\n");
    for (k, v) in extra_headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    writer.write_all(head.as_bytes())?;
    writer.flush()
}

fn write_http_response(
    writer: &mut TcpStream,
    status_code: u16,
    reason: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
    keep_alive: bool,
) -> std::io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let mut head = format!(
        "HTTP/1.1 {status_code} {reason}\r\nContent-Length: {}\r\nConnection: {conn}\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    writer.write_all(head.as_bytes())?;
    if !body.is_empty() {
        writer.write_all(body)?;
    }
    writer.flush()
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;

    use serde_json::{Value, json};

    use super::*;
    use crate::session::tests::build_test_pool;

    #[derive(Debug)]
    struct RawHttpResponse {
        status: u16,
        headers: BTreeMap<String, String>,
        body: Vec<u8>,
    }

    impl RawHttpResponse {
        fn body_str(&self) -> &str {
            std::str::from_utf8(&self.body).unwrap()
        }

        fn body_json(&self) -> Value {
            serde_json::from_slice(&self.body).unwrap()
        }
    }

    fn read_raw_http_response(reader: &mut BufReader<TcpStream>) -> RawHttpResponse {
        let mut head = Vec::new();
        loop {
            let avail = reader.fill_buf().unwrap();
            assert!(
                !avail.is_empty(),
                "unexpected EOF reading HTTP response head"
            );
            let mut consumed = 0usize;
            let mut done = false;
            for &b in avail {
                head.push(b);
                consumed += 1;
                if head.ends_with(b"\r\n\r\n") {
                    done = true;
                    break;
                }
            }
            reader.consume(consumed);
            if done {
                break;
            }
        }

        let head_str = std::str::from_utf8(&head[..head.len() - 4]).unwrap();
        let mut lines = head_str.split("\r\n");
        let status_line = lines.next().unwrap();
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();

        let mut headers = BTreeMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }

        let body_len = if status == 204 {
            0
        } else {
            headers
                .get("content-length")
                .map_or(0, |v| v.parse::<usize>().unwrap())
        };
        let mut body = vec![0u8; body_len];
        if body_len > 0 {
            reader.read_exact(&mut body).unwrap();
        }

        RawHttpResponse {
            status,
            headers,
            body,
        }
    }

    #[test]
    fn http_post_json_and_sse_case_insensitive_headers_pipelined_keepalive_411_413_and_501() {
        let pool = build_test_pool();
        let server = serve_http(
            Arc::clone(&pool),
            HttpServerConfig {
                bind: "127.0.0.1:0".to_owned(),
                auth_token: None,
                max_connections: 16,
                max_body_bytes: 2048,
                read_timeout_ms: 5_000,
                write_timeout_ms: 5_000,
                ..HttpServerConfig::default()
            },
        )
        .unwrap();
        let addr = server.local_addr();

        // 1. Initialize on a persistent keep-alive TCP socket with mixed-case headers, then send a
        //    pipelined burst (`notifications/initialized` + `tools/list` with SSE Accept + `ping`)
        //    in ONE `write_all` call to prove zero over-reading across strict `Content-Length`
        //    boundaries!
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut reader = BufReader::new(sock.try_clone().unwrap());

        let b1 = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        }))
        .unwrap();
        let init_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\ncOnTeNt-LeNgTh: {}\r\naCcEpT: application/json\r\ncOnNeCtIoN: keep-alive\r\n\r\n{}",
            b1.len(),
            b1
        );
        sock.write_all(init_req.as_bytes()).unwrap();
        sock.flush().unwrap();

        let resp1 = read_raw_http_response(&mut reader);
        assert_eq!(resp1.status, 200);
        assert_eq!(resp1.headers["content-type"], "application/json");
        let mcp_sid = resp1.headers["mcp-session-id"].clone();
        assert!(mcp_sid.starts_with("mcp_http_"));
        assert_eq!(resp1.body_json()["result"]["protocolVersion"], "2025-03-26");

        let b2 = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .unwrap();
        let b3 = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }))
        .unwrap();
        let b4 = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "ping"
        }))
        .unwrap();

        let pipelined_burst = format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {mcp_sid}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}\
             POST /mcp HTTP/1.1\r\nHost: localhost\r\nMCP-SESSION-ID: {mcp_sid}\r\nCONTENT-LENGTH: {}\r\nACCEPT: TEXT/EVENT-STREAM\r\nCONNECTION: keep-alive\r\n\r\n{}\
             POST /mcp HTTP/1.1\r\nHost: localhost\r\nmCp-SeSsIoN-iD: {mcp_sid}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            b2.len(),
            b2,
            b3.len(),
            b3,
            b4.len(),
            b4
        );
        sock.write_all(pipelined_burst.as_bytes()).unwrap();
        sock.flush().unwrap();

        let resp2 = read_raw_http_response(&mut reader);
        assert_eq!(resp2.status, 202);
        assert!(resp2.body.is_empty());
        assert_eq!(resp2.headers["mcp-session-id"], mcp_sid);

        let resp3 = read_raw_http_response(&mut reader);
        assert_eq!(resp3.status, 200);
        assert_eq!(resp3.headers["content-type"], "text/event-stream");
        let sse_text = resp3.body_str();
        assert!(
            sse_text.starts_with("event: message\ndata: "),
            "unexpected SSE framing: {sse_text}"
        );
        assert!(sse_text.ends_with("\n\n"));
        let data_json_str = sse_text
            .trim_start_matches("event: message\ndata: ")
            .trim_end();
        let parsed_sse: Value = serde_json::from_str(data_json_str).unwrap();
        assert_eq!(parsed_sse["result"]["tools"].as_array().unwrap().len(), 20);

        let resp4 = read_raw_http_response(&mut reader);
        assert_eq!(resp4.status, 200);
        assert_eq!(resp4.headers["mcp-session-id"], mcp_sid);
        assert_eq!(resp4.body_json()["result"], json!({}));
        drop(reader);
        drop(sock);

        // 2. Missing Content-Length on POST /mcp -> 411 Length Required!
        let mut s_411 = TcpStream::connect(addr).unwrap();
        s_411
            .write_all(b"POST /mcp HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut r_411 = BufReader::new(s_411);
        let resp_411 = read_raw_http_response(&mut r_411);
        assert_eq!(resp_411.status, 411);

        // 3. Transfer-Encoding: chunked -> 501 Not Implemented!
        let mut s_501 = TcpStream::connect(addr).unwrap();
        s_501
            .write_all(
                b"POST /mcp HTTP/1.1\r\nHost: localhost\r\ntRaNsFeR-eNcOdInG: chunked\r\n\r\n",
            )
            .unwrap();
        let mut r_501 = BufReader::new(s_501);
        let resp_501 = read_raw_http_response(&mut r_501);
        assert_eq!(resp_501.status, 501);

        // 4. Oversized Content-Length (> 2048) -> 413 Payload Too Large!
        let mut s_413 = TcpStream::connect(addr).unwrap();
        s_413
            .write_all(b"POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9999\r\n\r\n")
            .unwrap();
        let mut r_413 = BufReader::new(s_413);
        let resp_413 = read_raw_http_response(&mut r_413);
        assert_eq!(resp_413.status, 413);

        // 5. Unknown path -> 404 Not Found; unknown method -> 405 Method Not Allowed.
        let mut s_404 = TcpStream::connect(addr).unwrap();
        s_404
            .write_all(b"GET /wrong HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut r_404 = BufReader::new(s_404);
        assert_eq!(read_raw_http_response(&mut r_404).status, 404);

        let mut s_405 = TcpStream::connect(addr).unwrap();
        s_405
            .write_all(b"PUT /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut r_405 = BufReader::new(s_405);
        assert_eq!(read_raw_http_response(&mut r_405).status, 405);

        server.join().unwrap();
    }

    #[test]
    fn http_bearer_auth_enforces_constant_time_token_and_redacts_debug_output() {
        let secret = "super_secret_tethys_token_998877";
        let cfg = HttpServerConfig {
            bind: "127.0.0.1:0".to_owned(),
            auth_token: Some(secret.to_owned()),
            max_connections: 8,
            ..HttpServerConfig::default()
        };

        // Custom Debug MUST print "[REDACTED]" and NEVER expose the raw secret!
        let debug_text = format!("{cfg:?}");
        assert!(
            debug_text.contains("[REDACTED]"),
            "Debug output must contain [REDACTED]: {debug_text}"
        );
        assert!(
            !debug_text.contains(secret),
            "Debug output LEAKED secret token: {debug_text}"
        );

        let pool = build_test_pool();
        let server = serve_http(pool, cfg).unwrap();
        let addr = server.local_addr();
        let init_body = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        }))
        .unwrap();

        // 1. Missing Authorization header with a huge Content-Length and ZERO body sent MUST
        //    return 401 Unauthorized immediately BEFORE attempting to read the request body!
        let mut s_missing = TcpStream::connect(addr).unwrap();
        s_missing
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        write!(
            s_missing,
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1048576\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut r_missing = BufReader::new(s_missing);
        assert_eq!(read_raw_http_response(&mut r_missing).status, 401);

        // 2. Wrong Bearer token (same length AND different length) -> 401 Unauthorized
        for wrong in [
            "super_secret_tethys_token_998870",
            "short",
            "super_secret_tethys_token_998877_extra",
        ] {
            let mut s_wrong = TcpStream::connect(addr).unwrap();
            write!(
                s_wrong,
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\naUtHoRiZaTiOn: Bearer {wrong}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                init_body.len(),
                init_body
            )
            .unwrap();
            let mut r_wrong = BufReader::new(s_wrong);
            assert_eq!(read_raw_http_response(&mut r_wrong).status, 401);
        }

        // 3. Valid Bearer token on `initialize` -> 200 OK with `Mcp-Session-Id`.
        let mut s_valid = TcpStream::connect(addr).unwrap();
        write!(
            s_valid,
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {secret}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            init_body.len(),
            init_body
        )
        .unwrap();
        let mut r_valid = BufReader::new(s_valid);
        let ok_resp = read_raw_http_response(&mut r_valid);
        assert_eq!(ok_resp.status, 200);
        assert_eq!(
            ok_resp.body_json()["result"]["protocolVersion"],
            "2025-03-26"
        );

        server.join().unwrap();
    }

    #[test]
    fn http_delete_reclaims_unclosed_sim_sessions_and_max_connections_returns_503() {
        let pool = build_test_pool();
        let server = serve_http(
            Arc::clone(&pool),
            HttpServerConfig {
                bind: "127.0.0.1:0".to_owned(),
                auth_token: None,
                max_connections: 2,
                read_timeout_ms: 5_000,
                write_timeout_ms: 5_000,
                ..HttpServerConfig::default()
            },
        )
        .unwrap();
        let addr = server.local_addr();

        // Helper for single HTTP POST JSON-RPC call.
        let wait_idle_connections = || {
            let start = monotonic_now_ms();
            while server.active_connections() > 0
                && monotonic_now_ms().saturating_sub(start) < 2_000
            {
                thread::sleep(Duration::from_millis(1));
            }
        };

        let post_rpc_raw = |wait_for_slot: bool,
                            sid: Option<&str>,
                            body_val: Value|
         -> RawHttpResponse {
            if wait_for_slot {
                wait_idle_connections();
            }
            let body = serde_json::to_string(&body_val).unwrap();
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let sid_hdr = sid
                .map(|id| format!("Mcp-Session-Id: {id}\r\n"))
                .unwrap_or_default();
            // Ignore EPIPE/ECONNRESET when testing early `503 Service Unavailable` rejection.
            let _ = write!(
                s,
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\n{sid_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let mut r = BufReader::new(s);
            read_raw_http_response(&mut r)
        };
        let post_rpc = |sid: Option<&str>, body_val: Value| -> RawHttpResponse {
            post_rpc_raw(true, sid, body_val)
        };

        // 1. Initialize Client A and fork all 16 SimSession slots WITHOUT closing any of them!
        let init_a = post_rpc(
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }),
        );
        assert_eq!(init_a.status, 200);
        let sid_a = init_a.headers["mcp-session-id"].clone();

        for idx in 0..crate::DEFAULT_MAX_SESSIONS {
            let fork_resp = post_rpc(
                Some(&sid_a),
                json!({
                    "jsonrpc": "2.0",
                    "id": 100 + idx,
                    "method": "tools/call",
                    "params": { "name": "session.fork", "arguments": {} }
                }),
            );
            assert_eq!(fork_resp.status, 200);
            assert_eq!(fork_resp.body_json()["result"]["isError"], false);
        }
        assert_eq!(pool.active_sessions(), crate::DEFAULT_MAX_SESSIONS);

        // 33rd fork fails with ERR_SESSION_POOL_FULL (`isError: true`).
        let full_resp = post_rpc(
            Some(&sid_a),
            json!({
                "jsonrpc": "2.0",
                "id": 200,
                "method": "tools/call",
                "params": { "name": "session.fork", "arguments": {} }
            }),
        );
        assert_eq!(full_resp.status, 200);
        let full_json = full_resp.body_json();
        assert_eq!(full_json["result"]["isError"], true);
        assert_eq!(
            full_json["result"]["structuredContent"]["code"],
            "ERR_SESSION_POOL_FULL"
        );

        // 2. Send `DELETE /mcp` with Client A's `Mcp-Session-Id` -> `204 No Content` and all 32
        //    SimSessions are reclaimed immediately!
        wait_idle_connections();
        let mut del_sock = TcpStream::connect(addr).unwrap();
        write!(
            del_sock,
            "DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {sid_a}\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut del_reader = BufReader::new(del_sock);
        let del_resp = read_raw_http_response(&mut del_reader);
        assert_eq!(del_resp.status, 204);
        assert_eq!(pool.active_sessions(), 0);

        // Using deleted `sid_a` now returns 404 Not Found.
        let stale_resp = post_rpc(
            Some(&sid_a),
            json!({ "jsonrpc": "2.0", "id": 300, "method": "ping" }),
        );
        assert_eq!(stale_resp.status, 404);

        // Subsequent Client B can immediately fork a fresh SimSession!
        let init_b = post_rpc(
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }),
        );
        let sid_b = init_b.headers["mcp-session-id"].clone();
        let fork_b = post_rpc(
            Some(&sid_b),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": { "name": "session.fork", "arguments": {} }
            }),
        );
        assert_eq!(fork_b.status, 200);
        assert_eq!(fork_b.body_json()["result"]["isError"], false);
        assert_eq!(pool.active_sessions(), 1);

        // 3. Bounded `max_connections = 2`: open 2 concurrent `GET /mcp` SSE streams with valid
        //    `Mcp-Session-Id` and verify both receive `: connected\n\n`, while a 3rd concurrent
        //    connection immediately gets `503 Service Unavailable`!
        let open_sse = |sid: &str| -> BufReader<TcpStream> {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            write!(
                s,
                "GET /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {sid}\r\nAccept: text/event-stream\r\n\r\n"
            )
            .unwrap();
            let mut r = BufReader::new(s);
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            assert!(
                line.starts_with("HTTP/1.1 200"),
                "expected 200 OK SSE stream, got {line}"
            );
            loop {
                line.clear();
                r.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
            }
            line.clear();
            r.read_line(&mut line).unwrap();
            assert_eq!(line, ": connected\n");
            r
        };

        wait_idle_connections();
        let sse_1 = open_sse(&sid_b);
        let sse_2 = open_sse(&sid_b);

        // With 2 SSE connections held open (`max_connections == 2`), a 3rd connection MUST
        // immediately receive `503 Service Unavailable`!
        let resp_503 = post_rpc_raw(
            false,
            Some(&sid_b),
            json!({ "jsonrpc": "2.0", "id": 99, "method": "ping" }),
        );
        assert_eq!(resp_503.status, 503);

        drop(sse_1);
        drop(sse_2);

        // Server shutdown also reclaims Client B's remaining unclosed SimSession!
        server.join().unwrap();
        assert_eq!(pool.active_sessions(), 0);
    }

    #[test]
    fn http_delete_ignores_stdio_and_unknown_sessions_without_reclaiming_stdio() {
        let pool = build_test_pool();
        let stdio_tid = pool.allocate_transport_id("stdio");
        pool.register_transport(&stdio_tid);
        let (stdio_sim_id, _, _) = pool
            .fork_session(None, None, Some(stdio_tid.clone()))
            .unwrap();
        let stdio_cancel = pool
            .with_session(&stdio_sim_id, Some(&stdio_tid), |s, _| {
                Ok(Arc::clone(s.cancel_flag()))
            })
            .unwrap();

        let server = serve_http(
            Arc::clone(&pool),
            HttpServerConfig {
                bind: "127.0.0.1:0".to_owned(),
                ..HttpServerConfig::default()
            },
        )
        .unwrap();
        let addr = server.local_addr();

        // Attempting `DELETE /mcp` with the stdio transport ID OR an unknown ID MUST return 404
        // and MUST NOT cancel or reclaim the stdio client's `SimSession`!
        for target_tid in [stdio_tid.as_str(), "mcp_http_9999"] {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            write!(
                s,
                "DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {target_tid}\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            let mut r = BufReader::new(s);
            let resp = read_raw_http_response(&mut r);
            assert_eq!(
                resp.status, 404,
                "DELETE /mcp for non-HTTP session '{target_tid}' must return 404"
            );
        }

        // Stdio SimSession MUST still be active, uncancelled, and accessible by its stdio transport!
        assert_eq!(pool.active_sessions(), 1);
        assert!(!stdio_cancel.load(Ordering::SeqCst));
        let inspected = crate::tools::call_tool(
            &pool,
            Some(&stdio_tid),
            "scene.inspect",
            json!({ "session_id": stdio_sim_id.as_str(), "entity": "hero" }),
        )
        .unwrap();
        assert_eq!(inspected["entity"], "hero");

        server.join().unwrap();
    }

    #[test]
    fn http_rejects_headerless_non_initialize_post_and_get_without_leaking_sessions() {
        let pool = build_test_pool();
        let server = serve_http(
            Arc::clone(&pool),
            HttpServerConfig {
                bind: "127.0.0.1:0".to_owned(),
                ..HttpServerConfig::default()
            },
        )
        .unwrap();
        let addr = server.local_addr();

        // 1. Headerless non-`initialize` POST /mcp -> 400 Bad Request, zero leaked sessions!
        for body in [
            serde_json::to_string(&json!({"jsonrpc": "2.0", "id": 1, "method": "ping"})).unwrap(),
            serde_json::to_string(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
                .unwrap(),
            "{invalid json".to_owned(),
        ] {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            write!(
                s,
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            let mut r = BufReader::new(s);
            assert_eq!(read_raw_http_response(&mut r).status, 400);
        }

        // 2. Headerless GET /mcp -> 400 Bad Request, zero leaked sessions!
        {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            s.write_all(
                b"GET /mcp HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
            let mut r = BufReader::new(s);
            assert_eq!(read_raw_http_response(&mut r).status, 400);
        }

        assert_eq!(
            server.tracked_http_session_count(),
            0,
            "headerless non-initialize POST /mcp and GET /mcp must not leak http_sessions entries"
        );

        // 3. Unknown Mcp-Session-Id on POST /mcp and GET /mcp -> 404 Not Found.
        let ping_body =
            serde_json::to_string(&json!({"jsonrpc": "2.0", "id": 3, "method": "ping"})).unwrap();
        {
            let mut s = TcpStream::connect(addr).unwrap();
            write!(
                s,
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: mcp_http_missing\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ping_body}",
                ping_body.len()
            )
            .unwrap();
            let mut r = BufReader::new(s);
            assert_eq!(read_raw_http_response(&mut r).status, 404);
        }
        {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(
                b"GET /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: mcp_http_missing\r\nAccept: text/event-stream\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
            let mut r = BufReader::new(s);
            assert_eq!(read_raw_http_response(&mut r).status, 404);
        }

        assert_eq!(server.tracked_http_session_count(), 0);
        server.join().unwrap();
    }

    #[test]
    fn http_idle_session_expiry_and_max_http_sessions_reclaim_abandoned_sim_sessions() {
        const IDLE_TIMEOUT_MS: u64 = 3_000;

        let base_pool = build_test_pool();
        let pool =
            SessionPool::with_limits(base_pool.base(), 2, crate::DEFAULT_MAX_RUNS_PER_SESSION);
        let server = serve_http(
            Arc::clone(&pool),
            HttpServerConfig {
                bind: "127.0.0.1:0".to_owned(),
                session_idle_timeout_ms: IDLE_TIMEOUT_MS,
                max_http_sessions: 2,
                ..HttpServerConfig::default()
            },
        )
        .unwrap();
        let addr = server.local_addr();

        let open_conn = || -> BufReader<TcpStream> {
            let s = TcpStream::connect(addr).unwrap();
            s.set_nodelay(true).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            BufReader::new(s)
        };

        let post_rpc = |conn: &mut BufReader<TcpStream>,
                        sid: Option<&str>,
                        body_val: Value|
         -> RawHttpResponse {
            let body = serde_json::to_string(&body_val).unwrap();
            let sid_hdr = sid
                .map(|id| format!("Mcp-Session-Id: {id}\r\n"))
                .unwrap_or_default();
            write!(
                    conn.get_mut(),
                    "POST /mcp HTTP/1.1\r\nHost: localhost\r\n{sid_hdr}Content-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            read_raw_http_response(conn)
        };

        // 1. Client A initializes and exhausts all SimSession slots on one keep-alive connection,
        //    then abandons its session.
        let sid_a = {
            let mut conn_a = open_conn();
            let init_a = post_rpc(
                &mut conn_a,
                None,
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": { "protocolVersion": "2025-03-26" }
                }),
            );
            assert_eq!(init_a.status, 200);
            let sid = init_a.headers["mcp-session-id"].clone();

            for idx in 0..2 {
                let resp = post_rpc(
                    &mut conn_a,
                    Some(&sid),
                    json!({
                        "jsonrpc": "2.0",
                        "id": 10 + idx,
                        "method": "tools/call",
                        "params": { "name": "session.fork", "arguments": {} }
                    }),
                );
                assert_eq!(resp.status, 200);
                assert_eq!(resp.body_json()["result"]["isError"], false);
            }
            sid
        };
        let _ = sid_a;
        assert_eq!(pool.active_sessions(), 2);

        // Wait past `IDLE_TIMEOUT_MS` using the server's own monotonic millisecond clock.
        let a_idle_since = monotonic_now_ms();
        while monotonic_now_ms().saturating_sub(a_idle_since) < IDLE_TIMEOUT_MS + 150 {
            thread::sleep(Duration::from_millis(100));
        }

        // 2. New Client B initializes -> expired Client A is swept automatically and all
        //    abandoned SimSessions are reclaimed so Client B can immediately fork!
        let b_idle_since = {
            let mut conn_b = open_conn();
            let init_b = post_rpc(
                &mut conn_b,
                None,
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": { "protocolVersion": "2025-03-26" }
                }),
            );
            assert_eq!(init_b.status, 200);
            let sid_b = init_b.headers["mcp-session-id"].clone();
            assert_eq!(pool.active_sessions(), 0);

            for idx in 0..2 {
                let resp = post_rpc(
                    &mut conn_b,
                    Some(&sid_b),
                    json!({
                        "jsonrpc": "2.0",
                        "id": 100 + idx,
                        "method": "tools/call",
                        "params": { "name": "session.fork", "arguments": {} }
                    }),
                );
                assert_eq!(resp.status, 200);
                assert_eq!(resp.body_json()["result"]["isError"], false);
            }
            monotonic_now_ms()
        };
        assert_eq!(pool.active_sessions(), 2);

        // 3. Test sweep triggered by `session.fork` hitting a full pool while Client C stays active!
        let mut conn_c = open_conn();
        let init_c = post_rpc(
            &mut conn_c,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }),
        );
        assert_eq!(init_c.status, 200);
        let sid_c = init_c.headers["mcp-session-id"].clone();

        // Keep Client C active with periodic pings until Client B's idle duration exceeds `IDLE_TIMEOUT_MS`!
        let mut step = 0i64;
        while monotonic_now_ms().saturating_sub(b_idle_since) < IDLE_TIMEOUT_MS + 150 {
            thread::sleep(Duration::from_millis(250));
            step += 1;
            let ping_c = post_rpc(
                &mut conn_c,
                Some(&sid_c),
                json!({ "jsonrpc": "2.0", "id": 200 + step, "method": "ping" }),
            );
            assert_eq!(ping_c.status, 200);
        }

        // Now Client C calls `session.fork` directly (without `initialize`) -> pool-full sweep
        // reclaims expired Client B's SimSessions and Client C's fork succeeds immediately!
        let fork_c = post_rpc(
            &mut conn_c,
            Some(&sid_c),
            json!({
                "jsonrpc": "2.0",
                "id": 210,
                "method": "tools/call",
                "params": { "name": "session.fork", "arguments": {} }
            }),
        );
        assert_eq!(fork_c.status, 200);
        assert_eq!(fork_c.body_json()["result"]["isError"], false);
        assert_eq!(pool.active_sessions(), 1);

        // 4. `max_http_sessions = 2` evicts the oldest idle entry + reclaims its SimSessions when
        //    a 3rd concurrent HTTP session initializes!
        let mut conn_d = open_conn();
        let init_d = post_rpc(
            &mut conn_d,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }),
        );
        assert_eq!(init_d.status, 200);
        assert_eq!(server.tracked_http_session_count(), 2);

        let mut conn_e = open_conn();
        let init_e = post_rpc(
            &mut conn_e,
            None,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26" }
            }),
        );
        assert_eq!(init_e.status, 200);
        assert_eq!(server.tracked_http_session_count(), 2);
        // Oldest session (`sid_c`) was evicted and its SimSession was reclaimed!
        assert_eq!(pool.active_sessions(), 0);
        assert_eq!(
            post_rpc(
                &mut conn_c,
                Some(&sid_c),
                json!({ "jsonrpc": "2.0", "id": 999, "method": "ping" }),
            )
            .status,
            404
        );

        drop((conn_c, conn_d, conn_e));
        server.join().unwrap();
    }

    #[test]
    fn http_shutdown_wakes_idle_keepalive_connection_with_zero_read_timeout() {
        let pool = build_test_pool();
        let server = serve_http(
            Arc::clone(&pool),
            HttpServerConfig {
                bind: "127.0.0.1:0".to_owned(),
                read_timeout_ms: 0,
                write_timeout_ms: 0,
                ..HttpServerConfig::default()
            },
        )
        .unwrap();
        let addr = server.local_addr();

        // Open a keep-alive HTTP connection, complete one request, and leave the socket open and
        // completely idle so the server worker thread is blocked in `reader.fill_buf()` with no
        // read timeout!
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut reader = BufReader::new(sock.try_clone().unwrap());

        let init_body = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        }))
        .unwrap();
        write!(
            sock,
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{init_body}",
            init_body.len()
        )
        .unwrap();
        sock.flush().unwrap();

        let resp = read_raw_http_response(&mut reader);
        assert_eq!(resp.status, 200);

        // Give the server worker a moment to enter blocking `reader.fill_buf()` on the next request.
        thread::sleep(Duration::from_millis(25));

        let start_ms = monotonic_now_ms();
        drop(server);
        let elapsed_ms = monotonic_now_ms().saturating_sub(start_ms);

        assert!(
            elapsed_ms < 1_000,
            "HttpServerHandle drop/shutdown must wake idle keep-alive workers immediately (took {elapsed_ms} ms)"
        );
        assert_eq!(pool.active_sessions(), 0);
        assert_eq!(pool.live_transport_count(), 0);

        drop(reader);
        drop(sock);
    }

    #[test]
    fn http_initialize_issues_128bit_random_session_id_and_rejects_sequential_guess() {
        let pool = build_test_pool();
        let server = serve_http(
            Arc::clone(&pool),
            HttpServerConfig {
                bind: "127.0.0.1:0".to_owned(),
                ..HttpServerConfig::default()
            },
        )
        .unwrap();
        let addr = server.local_addr();

        let post_rpc = |sid: Option<&str>, body_val: Value| -> RawHttpResponse {
            let body = serde_json::to_string(&body_val).unwrap();
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let sid_hdr = sid
                .map(|id| format!("Mcp-Session-Id: {id}\r\n"))
                .unwrap_or_default();
            write!(
                s,
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\n{sid_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            let mut r = BufReader::new(s);
            read_raw_http_response(&mut r)
        };

        let init_payload = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        });

        let resp1 = post_rpc(None, init_payload.clone());
        assert_eq!(resp1.status, 200);
        let sid1 = resp1.headers["mcp-session-id"].clone();
        assert_ne!(sid1, "mcp_http_0001");
        let hex1 = sid1
            .strip_prefix("mcp_http_")
            .expect("Mcp-Session-Id must start with 'mcp_http_'");
        assert_eq!(
            hex1.len(),
            32,
            "HTTP Mcp-Session-Id must contain 32 lowercase hex chars (128 bits), got '{sid1}'"
        );
        assert!(
            hex1.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "HTTP Mcp-Session-Id suffix must be lowercase hex, got '{sid1}'"
        );

        let resp2 = post_rpc(None, init_payload);
        assert_eq!(resp2.status, 200);
        let sid2 = resp2.headers["mcp-session-id"].clone();
        assert_ne!(sid1, sid2, "consecutive HTTP session IDs must be distinct");

        // Guessing sequential `mcp_http_0001` MUST be rejected with 404 Not Found.
        let guessed_resp = post_rpc(
            Some("mcp_http_0001"),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }),
        );
        assert_eq!(guessed_resp.status, 404);

        server.join().unwrap();
        assert_eq!(pool.live_transport_count(), 0);
    }

    #[test]
    fn http_fifty_initialize_delete_cycles_leave_zero_live_transports_and_bounded_state() {
        let pool = build_test_pool();
        let server = serve_http(
            Arc::clone(&pool),
            HttpServerConfig {
                bind: "127.0.0.1:0".to_owned(),
                ..HttpServerConfig::default()
            },
        )
        .unwrap();
        let addr = server.local_addr();

        let init_body = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        }))
        .unwrap();

        for cycle in 0..50usize {
            let mut s_init = TcpStream::connect(addr).unwrap();
            s_init
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            write!(
                s_init,
                "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{init_body}",
                init_body.len()
            )
            .unwrap();
            let mut r_init = BufReader::new(s_init);
            let init_resp = read_raw_http_response(&mut r_init);
            assert_eq!(init_resp.status, 200, "cycle {cycle} initialize failed");
            let sid = init_resp.headers["mcp-session-id"].clone();
            assert_eq!(pool.live_transport_count(), 1);
            assert_eq!(server.tracked_http_session_count(), 1);

            let mut s_del = TcpStream::connect(addr).unwrap();
            s_del
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            write!(
                s_del,
                "DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {sid}\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            let mut r_del = BufReader::new(s_del);
            let del_resp = read_raw_http_response(&mut r_del);
            assert_eq!(del_resp.status, 204, "cycle {cycle} DELETE /mcp failed");
            assert_eq!(pool.live_transport_count(), 0);
            assert_eq!(server.tracked_http_session_count(), 0);
        }

        assert_eq!(pool.live_transport_count(), 0);
        assert_eq!(pool.active_sessions(), 0);
        assert_eq!(server.tracked_http_session_count(), 0);

        server.join().unwrap();
    }
}
