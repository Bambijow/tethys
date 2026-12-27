//! Structured error types for `tethys-net`.

use thiserror::Error;

use crate::transport::PeerId;

/// Convenience result alias for fallible `tethys-net` operations.
pub type NetResult<T> = Result<T, NetError>;

/// Structured errors returned by `tethys-net` transports, simulators, and wire codecs.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NetError {
    /// A network or simulator configuration parameter was out of range or invalid.
    #[error("invalid network configuration: {0}")]
    InvalidConfig(String),

    /// A target or referenced peer is not registered in the active session.
    #[error("unknown peer: {0}")]
    UnknownPeer(PeerId),

    /// The local endpoint or target peer has been disconnected.
    #[error("peer disconnected: {0}")]
    Disconnected(String),

    /// A payload or frame length exceeded the configured or protocol hard cap.
    #[error("payload too large: {size} bytes exceeds limit of {max} bytes")]
    PayloadTooLarge {
        /// Observed payload or frame length in bytes.
        size: usize,
        /// Maximum permitted length in bytes.
        max: usize,
    },

    /// A send or receive buffer could not accept more work without dropping or stalling.
    #[error("transport backpressure: {0}")]
    Backpressure(String),

    /// A wire message violated protocol framing, direction, UTF-8, or invariant rules.
    #[error("protocol error: {0}")]
    Protocol(String),

    /// An underlying transport operation failed.
    #[error("transport error: {0}")]
    Transport(String),

    /// The requested operation is unsupported by this transport implementation.
    #[error("unsupported operation: {0}")]
    Unsupported(String),
}

impl NetError {
    /// Returns a stable uppercase snake-case machine-readable error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidConfig(_) => "NET_INVALID_CONFIG",
            Self::UnknownPeer(_) => "NET_UNKNOWN_PEER",
            Self::Disconnected(_) => "NET_DISCONNECTED",
            Self::PayloadTooLarge { .. } => "NET_PAYLOAD_TOO_LARGE",
            Self::Backpressure(_) => "NET_BACKPRESSURE",
            Self::Protocol(_) => "NET_PROTOCOL",
            Self::Transport(_) => "NET_TRANSPORT",
            Self::Unsupported(_) => "NET_UNSUPPORTED",
        }
    }
}
