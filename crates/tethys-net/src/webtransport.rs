//! Browser WebTransport (`wasm32`) backend implementing synchronous [`NetTransport`].
//!
//! This module binds the standard browser `WebTransport`, `WebTransportDatagramDuplexStream`,
//! `ReadableStreamDefaultReader`, and `WritableStreamDefaultWriter` APIs purely via
//! `wasm-bindgen`, `js-sys`, and `wasm-bindgen-futures` — requiring **zero** `unsafe` code and
//! **zero** `web-sys` unstable flags (`--cfg=web_sys_unstable_apis` is never needed).
//!
//! Async browser stream tasks bridge into the synchronous [`NetTransport`] surface strictly
//! through bounded `VecDeque` ring buffers backed by `BridgeConfig` capacities. Saturated
//! outbound sends immediately return [`NetError::Backpressure`].

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use js_sys::{Array, Function, Object, Promise, Reflect, Uint8Array};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::{JsFuture, spawn_local};

use crate::error::{NetError, NetResult};
use crate::relay_protocol::{MAX_DATAGRAM_BYTES, MAX_RELIABLE_FRAME_BYTES};
use crate::transport::{BridgeConfig, ChannelId, NetEvent, NetTransport, PeerId};

/// Byte length of the reliable unidirectional stream frame header:
/// `[channel_id: u16 BE][payload_len: u32 BE]`.
const RELIABLE_HEADER_LEN: usize = 6;

/// Peer identifier representing the remote WebTransport server.
const SERVER_PEER_ID: PeerId = PeerId(1);

/// Default local peer identifier for a browser WebTransport client.
const LOCAL_PEER_ID: PeerId = PeerId(2);

/// Configuration for connecting a browser [`WebTransportClient`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WebTransportConfig {
    /// Target `https://` WebTransport endpoint URL.
    pub url: String,
    /// Optional SHA-256 hashes of self-signed server certificates (`serverCertificateHashes`).
    pub server_certificate_hashes: Vec<[u8; 32]>,
    /// Bounded async-to-sync bridge queue capacities.
    pub bridge: BridgeConfig,
    /// Maximum allowed datagram payload size in bytes (`1..=MAX_DATAGRAM_BYTES`).
    pub max_datagram_bytes: usize,
    /// Maximum allowed reliable frame payload size in bytes (`1..=MAX_RELIABLE_FRAME_BYTES`).
    pub max_reliable_bytes: usize,
}

impl WebTransportConfig {
    /// Creates a configuration for `url` using default bounded bridge and protocol payload caps.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            server_certificate_hashes: Vec::new(),
            bridge: BridgeConfig::default(),
            max_datagram_bytes: MAX_DATAGRAM_BYTES,
            max_reliable_bytes: MAX_RELIABLE_FRAME_BYTES,
        }
    }

    /// Validates the URL, bounded bridge capacities, and payload caps.
    pub fn validate(&self) -> NetResult<()> {
        if self.url.is_empty() || !self.url.starts_with("https://") {
            return Err(NetError::InvalidConfig(
                "WebTransportConfig::url must be a non-empty https:// URL".to_owned(),
            ));
        }
        self.bridge.validate()?;
        if self.max_datagram_bytes == 0 || self.max_datagram_bytes > MAX_DATAGRAM_BYTES {
            return Err(NetError::InvalidConfig(format!(
                "max_datagram_bytes ({}) must be in 1..={MAX_DATAGRAM_BYTES}",
                self.max_datagram_bytes
            )));
        }
        if self.max_reliable_bytes == 0 || self.max_reliable_bytes > MAX_RELIABLE_FRAME_BYTES {
            return Err(NetError::InvalidConfig(format!(
                "max_reliable_bytes ({}) must be in 1..={MAX_RELIABLE_FRAME_BYTES}",
                self.max_reliable_bytes
            )));
        }
        Ok(())
    }
}

/// Safe wrapper around the browser `WebTransport` object using `js_sys::Reflect`.
#[derive(Clone)]
struct WebTransport {
    raw: JsValue,
}

/// Safe wrapper around the browser `WebTransportDatagramDuplexStream` object.
#[derive(Clone)]
struct WebTransportDatagramDuplexStream {
    raw: JsValue,
}

/// Safe wrapper around a WHATWG `ReadableStreamDefaultReader`.
#[derive(Clone)]
struct ReadableStreamDefaultReader {
    raw: JsValue,
}

/// Safe wrapper around a WHATWG `WritableStreamDefaultWriter`.
#[derive(Clone)]
struct WritableStreamDefaultWriter {
    raw: JsValue,
}

fn js_error_string(val: JsValue) -> String {
    val.as_string()
        .or_else(|| {
            Reflect::get(&val, &JsValue::from_str("message"))
                .ok()
                .and_then(|m| m.as_string())
        })
        .unwrap_or_else(|| format!("{val:?}"))
}

fn js_get(target: &JsValue, prop: &str) -> NetResult<JsValue> {
    Reflect::get(target, &JsValue::from_str(prop)).map_err(|err| {
        NetError::Transport(format!(
            "JS property `{prop}` lookup failed: {}",
            js_error_string(err)
        ))
    })
}

fn js_call0(target: &JsValue, method: &str) -> NetResult<JsValue> {
    let func_val = js_get(target, method)?;
    let func: Function = func_val
        .dyn_into()
        .map_err(|_| NetError::Transport(format!("JS member `{method}` is not a function")))?;
    let args = Array::new();
    Reflect::apply(&func, target, &args).map_err(|err| {
        NetError::Transport(format!(
            "JS call `{method}()` failed: {}",
            js_error_string(err)
        ))
    })
}

fn js_call1(target: &JsValue, method: &str, arg0: &JsValue) -> NetResult<JsValue> {
    let func_val = js_get(target, method)?;
    let func: Function = func_val
        .dyn_into()
        .map_err(|_| NetError::Transport(format!("JS member `{method}` is not a function")))?;
    let args = Array::of1(arg0);
    Reflect::apply(&func, target, &args).map_err(|err| {
        NetError::Transport(format!(
            "JS call `{method}(arg)` failed: {}",
            js_error_string(err)
        ))
    })
}

fn js_to_promise(val: JsValue, ctx: &str) -> NetResult<Promise> {
    val.dyn_into::<Promise>()
        .map_err(|_| NetError::Transport(format!("expected Promise from `{ctx}`")))
}

impl WebTransport {
    fn new(url: &str, cert_hashes: &[[u8; 32]]) -> NetResult<Self> {
        let global: JsValue = js_sys::global().into();
        let ctor_val = js_get(&global, "WebTransport")?;
        if ctor_val.is_undefined() || ctor_val.is_null() {
            return Err(NetError::Unsupported(
                "browser global `WebTransport` is unavailable".to_owned(),
            ));
        }
        let ctor: Function = ctor_val
            .dyn_into()
            .map_err(|_| NetError::Unsupported("`WebTransport` is not a constructor".to_owned()))?;

        let args = Array::new();
        args.push(&JsValue::from_str(url));

        if !cert_hashes.is_empty() {
            let options = Object::new();
            let hashes = Array::new();
            for hash in cert_hashes {
                let entry = Object::new();
                Reflect::set(
                    &entry,
                    &JsValue::from_str("algorithm"),
                    &JsValue::from_str("sha-256"),
                )
                .map_err(|err| NetError::Transport(js_error_string(err)))?;
                let bytes = Uint8Array::from(hash.as_slice());
                Reflect::set(&entry, &JsValue::from_str("value"), &bytes.into())
                    .map_err(|err| NetError::Transport(js_error_string(err)))?;
                hashes.push(&entry.into());
            }
            Reflect::set(
                &options,
                &JsValue::from_str("serverCertificateHashes"),
                &hashes.into(),
            )
            .map_err(|err| NetError::Transport(js_error_string(err)))?;
            args.push(&options.into());
        }

        let raw = Reflect::construct(&ctor, &args).map_err(|err| {
            NetError::Transport(format!(
                "new WebTransport() failed: {}",
                js_error_string(err)
            ))
        })?;
        Ok(Self { raw })
    }

    fn ready(&self) -> NetResult<Promise> {
        js_to_promise(js_get(&self.raw, "ready")?, "WebTransport.ready")
    }

    fn closed(&self) -> NetResult<Promise> {
        js_to_promise(js_get(&self.raw, "closed")?, "WebTransport.closed")
    }

    fn datagrams(&self) -> NetResult<WebTransportDatagramDuplexStream> {
        Ok(WebTransportDatagramDuplexStream {
            raw: js_get(&self.raw, "datagrams")?,
        })
    }

    fn incoming_unidirectional_streams_reader(&self) -> NetResult<ReadableStreamDefaultReader> {
        let streams = js_get(&self.raw, "incomingUnidirectionalStreams")?;
        let reader = js_call0(&streams, "getReader")?;
        Ok(ReadableStreamDefaultReader { raw: reader })
    }

    async fn create_unidirectional_stream_writer(&self) -> NetResult<WritableStreamDefaultWriter> {
        let promise = js_to_promise(
            js_call0(&self.raw, "createUnidirectionalStream")?,
            "WebTransport.createUnidirectionalStream",
        )?;
        let stream = JsFuture::from(promise).await.map_err(|err| {
            NetError::Transport(format!(
                "createUnidirectionalStream failed: {}",
                js_error_string(err)
            ))
        })?;
        let writer = js_call0(&stream, "getWriter")?;
        Ok(WritableStreamDefaultWriter { raw: writer })
    }

    fn close(&self, reason: &str) {
        let close_info = Object::new();
        let _ = Reflect::set(
            &close_info,
            &JsValue::from_str("closeCode"),
            &JsValue::from_f64(0.0),
        );
        let _ = Reflect::set(
            &close_info,
            &JsValue::from_str("reason"),
            &JsValue::from_str(reason),
        );
        let _ = js_call1(&self.raw, "close", &close_info.into());
    }
}

impl WebTransportDatagramDuplexStream {
    fn readable_reader(&self) -> NetResult<ReadableStreamDefaultReader> {
        let readable = js_get(&self.raw, "readable")?;
        let reader = js_call0(&readable, "getReader")?;
        Ok(ReadableStreamDefaultReader { raw: reader })
    }

    fn writable_writer(&self) -> NetResult<WritableStreamDefaultWriter> {
        let writable = js_get(&self.raw, "writable")?;
        let writer = js_call0(&writable, "getWriter")?;
        Ok(WritableStreamDefaultWriter { raw: writer })
    }
}

impl ReadableStreamDefaultReader {
    async fn read(&self) -> NetResult<Option<JsValue>> {
        let promise = js_to_promise(
            js_call0(&self.raw, "read")?,
            "ReadableStreamDefaultReader.read",
        )?;
        let result = JsFuture::from(promise).await.map_err(|err| {
            NetError::Transport(format!("stream read failed: {}", js_error_string(err)))
        })?;
        let done = js_get(&result, "done")?.as_bool().unwrap_or(true);
        if done {
            return Ok(None);
        }
        let value = js_get(&result, "value")?;
        Ok(Some(value))
    }

    fn reader_from_stream(stream: &JsValue) -> NetResult<Self> {
        let reader = js_call0(stream, "getReader")?;
        Ok(Self { raw: reader })
    }
}

impl WritableStreamDefaultWriter {
    async fn write_bytes(&self, bytes: &[u8]) -> NetResult<()> {
        let array = Uint8Array::from(bytes);
        let promise = js_to_promise(
            js_call1(&self.raw, "write", &array.into())?,
            "WritableStreamDefaultWriter.write",
        )?;
        JsFuture::from(promise).await.map_err(|err| {
            NetError::Transport(format!("stream write failed: {}", js_error_string(err)))
        })?;
        Ok(())
    }
}

enum OutboundCommand {
    SendDatagram { payload: Bytes },
    SendReliable { channel: ChannelId, payload: Bytes },
    Disconnect { reason: String },
}

struct BoundedBridgeState {
    inbound: VecDeque<NetEvent>,
    max_inbound: usize,
    outbound: VecDeque<OutboundCommand>,
    max_outbound: usize,
    outbound_waker: Option<Waker>,
    inbound_wakers: VecDeque<Waker>,
    closed: bool,
    disconnect_emitted: bool,
}

impl BoundedBridgeState {
    fn new(bridge: BridgeConfig) -> Self {
        Self {
            inbound: VecDeque::with_capacity(bridge.max_inbound_events.min(256)),
            max_inbound: bridge.max_inbound_events,
            outbound: VecDeque::with_capacity(bridge.max_outbound_commands.min(256)),
            max_outbound: bridge.max_outbound_commands,
            outbound_waker: None,
            inbound_wakers: VecDeque::new(),
            closed: false,
            disconnect_emitted: false,
        }
    }

    fn try_push_datagram(&mut self, event: NetEvent) {
        if self.inbound.len() < self.max_inbound {
            self.inbound.push_back(event);
        }
    }

    fn push_lifecycle_bounded(&mut self, event: NetEvent) {
        if self.inbound.len() >= self.max_inbound {
            // Preserve bounded capacity by evicting the oldest unreliable datagram if present.
            if let Some(idx) = self
                .inbound
                .iter()
                .position(|ev| matches!(ev, NetEvent::Datagram { .. }))
            {
                let _ = self.inbound.remove(idx);
            } else {
                return;
            }
        }
        self.inbound.push_back(event);
    }

    fn wake_outbound(&mut self) {
        if let Some(waker) = self.outbound_waker.take() {
            waker.wake();
        }
    }

    fn wake_inbound_waiters(&mut self) {
        while let Some(waker) = self.inbound_wakers.pop_front() {
            waker.wake();
        }
    }

    fn mark_closed(&mut self, reason: String) {
        self.closed = true;
        if !self.disconnect_emitted {
            self.disconnect_emitted = true;
            self.push_lifecycle_bounded(NetEvent::PeerDisconnected {
                peer: SERVER_PEER_ID,
                reason,
            });
        }
        self.wake_outbound();
        self.wake_inbound_waiters();
    }
}

struct NextOutboundCommand {
    state: Rc<RefCell<BoundedBridgeState>>,
}

impl Future for NextOutboundCommand {
    type Output = Option<OutboundCommand>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut st = self.state.borrow_mut();
        if let Some(cmd) = st.outbound.pop_front() {
            Poll::Ready(Some(cmd))
        } else if st.closed {
            Poll::Ready(None)
        } else {
            st.outbound_waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

struct PushInboundReliable {
    state: Rc<RefCell<BoundedBridgeState>>,
    event: Option<NetEvent>,
}

impl Future for PushInboundReliable {
    type Output = bool;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let mut st = this.state.borrow_mut();
        if st.closed {
            return Poll::Ready(false);
        }
        if st.inbound.len() < st.max_inbound {
            if let Some(ev) = this.event.take() {
                st.inbound.push_back(ev);
            }
            Poll::Ready(true)
        } else {
            st.inbound_wakers.push_back(cx.waker().clone());
            Poll::Pending
        }
    }
}

/// Synchronous [`NetTransport`] client backed by browser `WebTransport` and bounded queues.
pub struct WebTransportClient {
    url: String,
    max_datagram_bytes: usize,
    max_reliable_bytes: usize,
    connected_peers: BTreeSet<PeerId>,
    transport: WebTransport,
    state: Rc<RefCell<BoundedBridgeState>>,
}

impl WebTransportClient {
    /// Initiates a browser `WebTransport` session and spawns local async reader/writer tasks.
    ///
    /// Handshake completion (`transport.ready`) is delivered synchronously on [`NetTransport::poll`]
    /// as [`NetEvent::PeerConnected`].
    pub fn connect(config: WebTransportConfig) -> NetResult<Self> {
        config.validate()?;
        let transport = WebTransport::new(&config.url, &config.server_certificate_hashes)?;
        let state = Rc::new(RefCell::new(BoundedBridgeState::new(config.bridge)));

        let ready_transport = transport.clone();
        let ready_state = Rc::clone(&state);
        let max_dgram = config.max_datagram_bytes;
        let max_rel = config.max_reliable_bytes;

        spawn_local(async move {
            let ready_promise = match ready_transport.ready() {
                Ok(p) => p,
                Err(err) => {
                    ready_state.borrow_mut().mark_closed(err.to_string());
                    return;
                }
            };

            if let Err(err) = JsFuture::from(ready_promise).await {
                ready_state.borrow_mut().mark_closed(format!(
                    "WebTransport ready failed: {}",
                    js_error_string(err)
                ));
                return;
            }

            {
                let mut st = ready_state.borrow_mut();
                if st.closed {
                    return;
                }
                st.push_lifecycle_bounded(NetEvent::PeerConnected {
                    peer: SERVER_PEER_ID,
                });
            }

            // Spawn `closed` promise monitor.
            if let Ok(closed_promise) = ready_transport.closed() {
                let close_state = Rc::clone(&ready_state);
                spawn_local(async move {
                    let reason = match JsFuture::from(closed_promise).await {
                        Ok(_) => "WebTransport closed".to_owned(),
                        Err(err) => {
                            format!("WebTransport closed with error: {}", js_error_string(err))
                        }
                    };
                    close_state.borrow_mut().mark_closed(reason);
                });
            }

            // Spawn inbound datagram reader.
            if let Ok(datagrams) = ready_transport.datagrams() {
                if let Ok(reader) = datagrams.readable_reader() {
                    let dgram_state = Rc::clone(&ready_state);
                    spawn_local(async move {
                        while let Ok(Some(chunk)) = reader.read().await {
                            if dgram_state.borrow().closed {
                                break;
                            }
                            if let Ok(arr) = chunk.dyn_into::<Uint8Array>() {
                                let len = arr.length() as usize;
                                if len <= max_dgram {
                                    let bytes = Bytes::from(arr.to_vec());
                                    dgram_state.borrow_mut().try_push_datagram(
                                        NetEvent::Datagram {
                                            from: SERVER_PEER_ID,
                                            payload: bytes,
                                        },
                                    );
                                }
                            }
                        }
                    });
                }

                // Spawn bounded outbound writer task.
                if let Ok(dgram_writer) = datagrams.writable_writer() {
                    let out_transport = ready_transport.clone();
                    let out_state = Rc::clone(&ready_state);
                    spawn_local(async move {
                        run_outbound_writer(out_transport, dgram_writer, out_state).await;
                    });
                }
            }

            // Spawn inbound unidirectional stream acceptor + per-stream frame decoders.
            if let Ok(uni_reader) = ready_transport.incoming_unidirectional_streams_reader() {
                let uni_state = Rc::clone(&ready_state);
                let uni_transport = ready_transport.clone();
                spawn_local(async move {
                    while let Ok(Some(stream_val)) = uni_reader.read().await {
                        if uni_state.borrow().closed {
                            break;
                        }
                        if let Ok(stream_reader) =
                            ReadableStreamDefaultReader::reader_from_stream(&stream_val)
                        {
                            let s_state = Rc::clone(&uni_state);
                            let s_transport = uni_transport.clone();
                            spawn_local(async move {
                                if let Err(err) =
                                    read_inbound_uni_stream(stream_reader, max_rel, &s_state).await
                                {
                                    if matches!(
                                        err,
                                        NetError::PayloadTooLarge { .. } | NetError::Protocol(_)
                                    ) {
                                        s_transport.close("reliable frame protocol error");
                                        s_state.borrow_mut().mark_closed(err.to_string());
                                    }
                                }
                            });
                        }
                    }
                });
            }
        });

        Ok(Self {
            url: config.url,
            max_datagram_bytes: config.max_datagram_bytes,
            max_reliable_bytes: config.max_reliable_bytes,
            connected_peers: BTreeSet::new(),
            transport,
            state,
        })
    }

    /// Returns the WebTransport URL configured for this client.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Cleanly closes the browser `WebTransport` session and wakes background tasks to exit.
    pub fn shutdown(&mut self) {
        self.transport.close("shutdown");
        self.state.borrow_mut().mark_closed("shutdown".to_owned());
        self.connected_peers.clear();
    }
}

impl Drop for WebTransportClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl NetTransport for WebTransportClient {
    fn local_peer_id(&self) -> PeerId {
        LOCAL_PEER_ID
    }

    fn connected_peers(&self, out_peers: &mut Vec<PeerId>) {
        out_peers.extend(self.connected_peers.iter().copied());
    }

    fn send_datagram(&mut self, to: PeerId, payload: Bytes) -> NetResult<()> {
        if payload.len() > self.max_datagram_bytes {
            return Err(NetError::PayloadTooLarge {
                size: payload.len(),
                max: self.max_datagram_bytes,
            });
        }
        let mut st = self.state.borrow_mut();
        if st.closed {
            return Err(NetError::Disconnected(
                "WebTransport session is closed".to_owned(),
            ));
        }
        if !self.connected_peers.contains(&to) {
            return Err(NetError::UnknownPeer(to));
        }
        if st.outbound.len() >= st.max_outbound {
            return Err(NetError::Backpressure(
                "WebTransport outbound command queue is full".to_owned(),
            ));
        }
        st.outbound
            .push_back(OutboundCommand::SendDatagram { payload });
        st.wake_outbound();
        Ok(())
    }

    fn send_reliable(&mut self, to: PeerId, channel: ChannelId, payload: Bytes) -> NetResult<()> {
        if payload.len() > self.max_reliable_bytes {
            return Err(NetError::PayloadTooLarge {
                size: payload.len(),
                max: self.max_reliable_bytes,
            });
        }
        let mut st = self.state.borrow_mut();
        if st.closed {
            return Err(NetError::Disconnected(
                "WebTransport session is closed".to_owned(),
            ));
        }
        if !self.connected_peers.contains(&to) {
            return Err(NetError::UnknownPeer(to));
        }
        if st.outbound.len() >= st.max_outbound {
            return Err(NetError::Backpressure(
                "WebTransport outbound command queue is full".to_owned(),
            ));
        }
        st.outbound
            .push_back(OutboundCommand::SendReliable { channel, payload });
        st.wake_outbound();
        Ok(())
    }

    fn poll(&mut self, out_events: &mut Vec<NetEvent>) -> NetResult<()> {
        let mut st = self.state.borrow_mut();
        let mut drained = false;
        while let Some(event) = st.inbound.pop_front() {
            drained = true;
            match &event {
                NetEvent::PeerConnected { peer } => {
                    self.connected_peers.insert(*peer);
                }
                NetEvent::PeerDisconnected { peer, .. } => {
                    self.connected_peers.remove(peer);
                }
                NetEvent::Datagram { .. } | NetEvent::Reliable { .. } => {}
            }
            out_events.push(event);
        }
        if drained {
            st.wake_inbound_waiters();
        }
        Ok(())
    }

    fn disconnect_peer(&mut self, peer: PeerId, reason: &str) -> NetResult<()> {
        let mut st = self.state.borrow_mut();
        if st.closed {
            return Err(NetError::Disconnected(
                "WebTransport session is closed".to_owned(),
            ));
        }
        if !self.connected_peers.contains(&peer) {
            return Err(NetError::UnknownPeer(peer));
        }
        if st.outbound.len() >= st.max_outbound {
            return Err(NetError::Backpressure(
                "WebTransport outbound command queue is full".to_owned(),
            ));
        }
        st.outbound.push_back(OutboundCommand::Disconnect {
            reason: reason.to_owned(),
        });
        st.wake_outbound();
        Ok(())
    }
}

async fn run_outbound_writer(
    transport: WebTransport,
    dgram_writer: WritableStreamDefaultWriter,
    state: Rc<RefCell<BoundedBridgeState>>,
) {
    let mut channel_writers: BTreeMap<ChannelId, WritableStreamDefaultWriter> = BTreeMap::new();

    while let Some(cmd) = (NextOutboundCommand {
        state: Rc::clone(&state),
    })
    .await
    {
        match cmd {
            OutboundCommand::SendDatagram { payload } => {
                let _ = dgram_writer.write_bytes(&payload).await;
            }
            OutboundCommand::SendReliable { channel, payload } => {
                let writer = match channel_writers.entry(channel) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        match transport.create_unidirectional_stream_writer().await {
                            Ok(writer) => entry.insert(writer),
                            Err(_) => continue,
                        }
                    }
                };
                let Ok(len_u32) = u32::try_from(payload.len()) else {
                    continue;
                };
                let mut frame = Vec::with_capacity(RELIABLE_HEADER_LEN + payload.len());
                frame.extend_from_slice(&channel.0.to_be_bytes());
                frame.extend_from_slice(&len_u32.to_be_bytes());
                frame.extend_from_slice(&payload);
                if writer.write_bytes(&frame).await.is_err() {
                    channel_writers.remove(&channel);
                }
            }
            OutboundCommand::Disconnect { reason } => {
                transport.close(&reason);
                state.borrow_mut().mark_closed(reason);
                break;
            }
        }
    }
}

async fn read_exact_from_stream(
    reader: &ReadableStreamDefaultReader,
    pending: &mut VecDeque<u8>,
    out: &mut [u8],
) -> NetResult<bool> {
    while pending.len() < out.len() {
        match reader.read().await? {
            Some(chunk) => {
                let arr: Uint8Array = chunk.dyn_into().map_err(|_| {
                    NetError::Protocol("WebTransport stream chunk was not a Uint8Array".to_owned())
                })?;
                pending.extend(arr.to_vec());
            }
            None => {
                if pending.is_empty() {
                    return Ok(false);
                }
                return Err(NetError::Protocol(format!(
                    "truncated WebTransport reliable frame (have {} of {} bytes)",
                    pending.len(),
                    out.len()
                )));
            }
        }
    }
    for byte in out.iter_mut() {
        *byte = pending.pop_front().expect("checked pending.len()");
    }
    Ok(true)
}

async fn read_inbound_uni_stream(
    reader: ReadableStreamDefaultReader,
    max_reliable_bytes: usize,
    state: &Rc<RefCell<BoundedBridgeState>>,
) -> NetResult<()> {
    let hard_max = max_reliable_bytes.min(MAX_RELIABLE_FRAME_BYTES);
    let mut pending: VecDeque<u8> = VecDeque::new();

    loop {
        let mut header = [0u8; RELIABLE_HEADER_LEN];
        if !read_exact_from_stream(&reader, &mut pending, &mut header).await? {
            return Ok(());
        }

        let channel = ChannelId(u16::from_be_bytes([header[0], header[1]]));
        let payload_len = u32::from_be_bytes([header[2], header[3], header[4], header[5]]) as usize;
        // Enforce hard pre-allocation upper bound before allocating payload memory.
        if payload_len > hard_max {
            return Err(NetError::PayloadTooLarge {
                size: payload_len,
                max: hard_max,
            });
        }

        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 && !read_exact_from_stream(&reader, &mut pending, &mut payload).await? {
            return Err(NetError::Protocol(
                "unexpected EOF reading WebTransport reliable frame payload".to_owned(),
            ));
        }

        let pushed = PushInboundReliable {
            state: Rc::clone(state),
            event: Some(NetEvent::Reliable {
                from: SERVER_PEER_ID,
                channel,
                payload: Bytes::from(payload),
            }),
        }
        .await;
        if !pushed {
            return Ok(());
        }
    }
}
