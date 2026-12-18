//! Thin `wgpu` rendering hardware interface (RHI) backend abstractions.

pub mod device;
pub mod offscreen;
pub mod surface;

pub use device::{AdapterInfoSummary, AdapterPreference, RenderDevice, RenderDeviceConfig};
pub use offscreen::{
    OffscreenTarget, blake3_rgba8_digest, padded_bytes_per_row, strip_row_padding,
};
pub use surface::{
    SurfaceAcquireOutcome, SurfaceExtentState, SurfaceResizeAction, WindowedSurface,
};
