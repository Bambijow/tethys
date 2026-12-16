//! Structured error types for `tethys-core`.

use thiserror::Error;

/// Convenience result alias for fallible `tethys-core` operations.
pub type CoreResult<T> = Result<T, CoreError>;

/// Structured errors returned by deterministic `tethys-core` primitives.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoreError {
    /// A fixed timestep had a zero numerator or zero denominator.
    #[error("invalid fixed timestep {dt_num}/{dt_den}: numerator and denominator must be non-zero")]
    InvalidTimestep {
        /// Timestep numerator in seconds.
        dt_num: u32,
        /// Timestep denominator in seconds.
        dt_den: u32,
    },

    /// Advancing a fixed tick counter would overflow `u64::MAX`.
    #[error("fixed tick overflow at tick {tick}")]
    TickOverflow {
        /// Tick value at which the overflow was attempted.
        tick: u64,
    },

    /// A generational handle component was out of range or reserved.
    #[error("invalid handle (index={index}, generation={generation})")]
    InvalidHandle {
        /// Requested slot index.
        index: u32,
        /// Requested slot generation.
        generation: u16,
    },

    /// Parsing a hex-encoded [`crate::StateHash`] failed.
    #[error("invalid state hash hex: {reason}")]
    InvalidHashHex {
        /// Static description of why the hex string was rejected.
        reason: &'static str,
    },

    /// A floating-point input was NaN or infinite where a finite value is required.
    #[error("non-finite floating-point value for {label}")]
    NonFiniteValue {
        /// Static label identifying the rejected input.
        label: &'static str,
    },

    /// A numeric range was empty, inverted, or unrepresentable.
    #[error("invalid range for {label}")]
    InvalidRange {
        /// Static label identifying the rejected range.
        label: &'static str,
    },

    /// A quaternion's squared length deviated from `1.0` beyond the unit tolerance.
    #[error("unnormalized quaternion (length_sq_bits=0x{length_sq_bits:08x})")]
    UnnormalizedQuaternion {
        /// Canonical IEEE 754 `f32` bit pattern of the measured squared length.
        length_sq_bits: u32,
    },
}

impl CoreError {
    /// Returns a stable uppercase snake-case machine-readable error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidTimestep { .. } => "CORE_INVALID_TIMESTEP",
            Self::TickOverflow { .. } => "CORE_TICK_OVERFLOW",
            Self::InvalidHandle { .. } => "CORE_INVALID_HANDLE",
            Self::InvalidHashHex { .. } => "CORE_INVALID_HASH_HEX",
            Self::NonFiniteValue { .. } => "CORE_NON_FINITE_VALUE",
            Self::InvalidRange { .. } => "CORE_INVALID_RANGE",
            Self::UnnormalizedQuaternion { .. } => "CORE_UNNORMALIZED_QUATERNION",
        }
    }
}
