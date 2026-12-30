//! Simulation-Plane networking primitives for Tethys.
//!
//! `tethys-net` provides:
//! - A strictly synchronous, sans-IO [`NetTransport`] trait with caller-owned scratch polling.
//! - A deterministic in-memory [`SimNetwork`] and [`SimEndpoint`] driven by an isolated
//!   domain-separated [`tethys_core::SimRng`] and explicit virtual clock, modeling per-stream
//!   Head-of-Line (HoL) blocking and retransmission delay penalties.
//! - An anti-spoofing binary [`relay_protocol`] wire codec separating client-to-relay and
//!   relay-to-client envelopes with pre-allocation upper bounds.
//! - Optional target-gated native QUIC (`quic`, non-`wasm32`) and browser WebTransport
//!   (`webtransport`, `wasm32`) backends bridged exclusively through bounded queues.

#![deny(missing_docs)]

pub mod error;
pub mod prediction;
#[cfg(all(feature = "quic", not(target_arch = "wasm32")))]
pub mod quic;
pub mod relay_protocol;
pub mod rollback;
pub mod sim_network;
pub mod transport;
#[cfg(all(feature = "webtransport", target_arch = "wasm32"))]
pub mod webtransport;

pub use error::{NetError, NetResult};
pub use prediction::{
    AuthoritativeSimulation, ClientInputDatagram, ClientStepOutcome, DEFAULT_AOI_HYSTERESIS,
    DEFAULT_AOI_RADIUS, DEFAULT_BASELINE_HISTORY, DEFAULT_INTERPOLATION_DELAY_TICKS,
    DEFAULT_MAX_FUTURE_INPUT_TICKS, DEFAULT_MAX_PREDICTION_WINDOW,
    DEFAULT_MAX_REPLAY_STEPS_PER_TICK, DEFAULT_MAX_SNAPSHOT_UNCOMPRESSED_BYTES,
    DEFAULT_MAX_STARVATION_REPEAT_TICKS, DEFAULT_MIN_ZSTD_PAYLOAD_BYTES,
    DEFAULT_RECONCILIATION_EPSILON, DEFAULT_RESYNC_CHUNK_PAYLOAD_BYTES, DEFAULT_SIM_TICK_RATE_HZ,
    DEFAULT_SMOOTHING_DECAY, DEFAULT_SNAP_THRESHOLD, DEFAULT_SNAPSHOT_RATE_HZ,
    EncodedSnapshotFrame, EntityDelta, EntityDeltaMask, MAX_CUSTOM_STATE_BYTES,
    MAX_ENTITIES_PER_SNAPSHOT, MAX_PREDICTION_CLIENTS, MAX_PREDICTION_SNAPSHOT_UNCOMPRESSED_BYTES,
    MAX_REDUNDANT_INPUTS, MAX_REDUNDANT_INPUTS_LIMIT, MAX_SNAPSHOT_RATE_HZ, MIN_PREDICTION_CLIENTS,
    MIN_SNAPSHOT_RATE_HZ, NetEntityId, NoopPredictionObserver, PREDICTION_RESYNC_CHUNK_HEADER_LEN,
    PREDICTION_SNAPSHOT_HEADER_LEN, PREDICTION_WIRE_MAGIC, PREDICTION_WIRE_VERSION,
    PlayerMoveInput, PredictedClientSimulation, PredictionClient, PredictionClientConfig,
    PredictionClientStats, PredictionControlMessage, PredictionInput, PredictionObserver,
    PredictionResyncChunkHeader, PredictionServer, PredictionServerConfig, PredictionServerStats,
    PredictionWireScratch, RemoteEntitySnapshot, ReplicatedEntityState, ServerTickOutcome,
    SnapshotPayload, SpatialAoiGrid, apply_entity_delta, decode_client_input_datagram,
    decode_prediction_control, decode_snapshot_frame, decode_snapshot_frame_with_scratch,
    decode_snapshot_resync_chunk, diff_entity_state, encode_client_input_datagram_into,
    encode_prediction_control_into, encode_snapshot_frame_into, encode_snapshot_resync_chunks_into,
    max_prediction_encoded_snapshot_bytes, max_prediction_resync_chunks,
};
#[cfg(all(feature = "quic", not(target_arch = "wasm32")))]
pub use quic::{
    QuicCertPair, QuicClientConfig, QuicRelayClient, QuicServerConfig, QuicTransport,
    TETHYS_QUIC_ALPN, generate_self_signed_cert,
};
pub use relay_protocol::{
    ClientToRelay, DIRECTION_CLIENT_TO_RELAY, DIRECTION_RELAY_TO_CLIENT, MAX_DATAGRAM_BYTES,
    MAX_PEERS_PER_ROOM, MAX_RELIABLE_FRAME_BYTES, MAX_ROOM_ID_BYTES, MAX_TOKEN_BYTES, RELAY_MAGIC,
    RELAY_PROTOCOL_VERSION, RelayTarget, RelayToClient, decode_client_datagram,
    decode_client_frame, decode_relay_datagram, decode_relay_frame, encode_client_datagram,
    encode_client_frame, encode_relay_datagram, encode_relay_frame,
};
pub use rollback::{
    ControlMessage, DEFAULT_CHECKSUM_INTERVAL, DEFAULT_INPUT_REDUNDANCY,
    DEFAULT_MAX_CATCHUP_STEPS_PER_TICK, DEFAULT_MAX_ROLLBACK_FRAMES, DEFAULT_RESYNC_COOLDOWN_TICKS,
    DEFAULT_ZSTD_COMPRESSION_LEVEL, DesyncRecoveredEvent, InputDatagram, MAX_INPUT_DELAY,
    MAX_INPUT_ENTRIES_PER_DATAGRAM, MAX_INPUT_REDUNDANCY, MAX_RESYNC_CHUNK_PAYLOAD_BYTES,
    MAX_RESYNC_CHUNKS, MAX_RESYNC_UNCOMPRESSED_BYTES, MAX_ROLLBACK_FRAMES_LIMIT,
    MAX_ROLLBACK_PEERS, MIN_ROLLBACK_PEERS, NoopRollbackObserver, RESYNC_CHUNK_HEADER_LEN,
    RESYNC_SNAPSHOT_HEADER_LEN, ROLLBACK_WIRE_MAGIC, ROLLBACK_WIRE_VERSION, ResyncChunkHeader,
    ResyncSnapshotHeader, ResyncWireFrame, RollbackConfig, RollbackInput, RollbackObserver,
    RollbackSession, RollbackSimulation, RollbackStats, RollbackStepOutcome, SnapshotCodec,
    SnapshotCodecMask, ZSTD_FRAME_MAGIC, compress_snapshot_payload, decode_control_message,
    decode_input_datagram, decode_resync_chunk_frame, decode_resync_frame_header,
    decode_resync_frame_into, decode_resync_wire_frame, encode_control_message,
    encode_control_message_into, encode_input_datagram_into, encode_resync_chunks,
    encode_resync_frame_from_encoded, max_resync_encoded_frame_bytes,
};
pub use sim_network::{
    NET_SIM_RNG_SALT, NetworkSimConfig, NetworkSimStats, SimEndpoint, SimNetwork,
};
pub use transport::{BridgeConfig, ChannelId, NetEvent, NetTransport, PeerId, PlatformSend};
#[cfg(all(feature = "webtransport", target_arch = "wasm32"))]
pub use webtransport::{WebTransportClient, WebTransportConfig};
