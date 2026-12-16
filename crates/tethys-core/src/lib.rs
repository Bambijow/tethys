//! Core deterministic types, math, and simulation primitives for Tethys.
//!
//! `tethys-core` has zero mutable global singletons and enforces cross-ISA floating-point,
//! PRNG, handle, timestep, and state-hashing determinism across `x86_64` and `aarch64`.

#![deny(missing_docs)]

pub mod error;
pub mod handle;
pub mod hash;
pub mod math;
pub mod rng;
pub mod tick;

pub use error::{CoreError, CoreResult};
pub use handle::Handle;
pub use hash::{StateHash, StateHasher};
pub use rng::{SimRng, SimRngState};
pub use tick::FixedTick;
