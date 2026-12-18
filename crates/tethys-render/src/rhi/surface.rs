//! Windowed swapchain surface wrapper with a zero-`unsafe` constructor and zero-extent
//! minimize guard.
//!
//! Calling `wgpu::Surface::configure` with zero width or height panics in `wgpu`.
//! [`SurfaceExtentState`] and [`WindowedSurface`] enforce a strict minimize latch that
//! suppresses reconfiguration and frame acquisition until both surface extents are non-zero.

#[cfg(feature = "windowed")]
use std::sync::Arc;

use crate::error::{RenderError, RenderResult};

/// Deterministic action emitted by [`SurfaceExtentState`] when a surface is created or resized.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SurfaceResizeAction {
    /// Surface has a valid non-zero extent `(width, height)` and must be configured.
    Configure(u32, u32),
    /// Surface has zero width or zero height; latch minimized without configuring the swapchain.
    LatchMinimized,
}

/// Pure, GPU-free state machine governing swapchain resize and zero-extent minimize latching.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SurfaceExtentState {
    extent: [u32; 2],
    minimized: bool,
}

impl SurfaceExtentState {
    /// Initializes extent tracking for `(width, height)` and returns the required initial action.
    ///
    /// If either dimension is zero, starts latched in the minimized state so callers skip
    /// `wgpu::Surface::configure` instead of panicking.
    #[inline]
    pub const fn new(width: u32, height: u32) -> (Self, SurfaceResizeAction) {
        if width == 0 || height == 0 {
            (
                Self {
                    extent: [width, height],
                    minimized: true,
                },
                SurfaceResizeAction::LatchMinimized,
            )
        } else {
            (
                Self {
                    extent: [width, height],
                    minimized: false,
                },
                SurfaceResizeAction::Configure(width, height),
            )
        }
    }

    /// Applies a new `(width, height)` resize event and returns whether the surface must be
    /// reconfigured or latched minimized.
    #[inline]
    pub fn apply_resize(&mut self, width: u32, height: u32) -> SurfaceResizeAction {
        self.extent = [width, height];
        if width == 0 || height == 0 {
            self.minimized = true;
            SurfaceResizeAction::LatchMinimized
        } else {
            self.minimized = false;
            SurfaceResizeAction::Configure(width, height)
        }
    }

    /// Returns `true` when the surface is minimized or has a zero extent.
    #[inline]
    pub const fn is_minimized(&self) -> bool {
        self.minimized || self.extent[0] == 0 || self.extent[1] == 0
    }

    /// Returns the most recently observed `[width, height]` surface dimensions.
    #[inline]
    pub const fn extent(&self) -> [u32; 2] {
        self.extent
    }

    /// Returns the most recently observed surface width in physical pixels.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.extent[0]
    }

    /// Returns the most recently observed surface height in physical pixels.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.extent[1]
    }
}

/// Outcome of attempting to acquire the next swapchain texture from [`WindowedSurface`].
#[derive(Debug)]
pub enum SurfaceAcquireOutcome {
    /// A valid swapchain frame texture was acquired and is ready for rendering.
    Ready(wgpu::SurfaceTexture),
    /// The window/surface is minimized or zero-sized; callers should skip rendering cleanly.
    Minimized,
    /// The swapchain was lost or outdated and has been reconfigured; callers should retry.
    ReconfiguredRetry,
}

/// Safe, zero-`unsafe` wrapper around `wgpu::Surface<'static>` with swapchain configuration
/// tracking and a zero-extent minimize guard.
#[derive(Debug)]
pub struct WindowedSurface {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    extent_state: SurfaceExtentState,
}

impl WindowedSurface {
    /// Wraps a created `wgpu::Surface<'static>`, selects a compatible swapchain format and
    /// present mode, and configures the surface when `(width, height)` are both non-zero.
    ///
    /// If `width == 0 || height == 0`, starts latched minimized without calling
    /// `wgpu::Surface::configure`.
    pub fn from_surface(
        surface: wgpu::Surface<'static>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> RenderResult<Self> {
        let caps = surface.get_capabilities(adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| {
                RenderError::surface_config(
                    "surface does not expose any supported texture formats for the selected adapter",
                )
            })?;

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes.first().copied().ok_or_else(|| {
                RenderError::surface_config(
                    "surface does not expose any supported present modes for the selected adapter",
                )
            })?
        };

        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let (extent_state, action) = SurfaceExtentState::new(width, height);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        };

        if let SurfaceResizeAction::Configure(_, _) = action {
            surface.configure(device, &config);
        }

        Ok(Self {
            surface,
            config,
            extent_state,
        })
    }

    /// Creates and configures a [`WindowedSurface`] from an owned `Arc<winit::window::Window>`
    /// using zero `unsafe` code.
    #[cfg(feature = "windowed")]
    pub fn new_from_window(
        instance: &wgpu::Instance,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        window: Arc<winit::window::Window>,
    ) -> RenderResult<Self> {
        let inner_size = window.inner_size();
        let surface = instance.create_surface(window).map_err(|err| {
            RenderError::surface_config(format!("failed to create winit surface: {err}"))
        })?;
        Self::from_surface(
            surface,
            adapter,
            device,
            inner_size.width,
            inner_size.height,
        )
    }

    /// Updates surface dimensions, latching minimized on zero width or height without invoking
    /// `wgpu::Surface::configure`.
    ///
    /// When restored to non-zero `(width, height)`, clears the minimized latch, updates the
    /// swapchain configuration, and reconfigures the surface.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.config.width = width;
        self.config.height = height;
        match self.extent_state.apply_resize(width, height) {
            SurfaceResizeAction::LatchMinimized => {}
            SurfaceResizeAction::Configure(_, _) => {
                self.surface.configure(device, &self.config);
            }
        }
    }

    /// Acquires the next swapchain texture for rendering.
    ///
    /// Returns [`SurfaceAcquireOutcome::Minimized`] immediately while minimized or zero-sized,
    /// reconfigures and returns [`SurfaceAcquireOutcome::ReconfiguredRetry`] on `Lost`/`Outdated`,
    /// and maps other acquisition failures to [`crate::error::RenderErrorCode::ErrRenderSurfaceAcquire`].
    pub fn acquire_frame(&mut self, device: &wgpu::Device) -> RenderResult<SurfaceAcquireOutcome> {
        if self.is_minimized() {
            return Ok(SurfaceAcquireOutcome::Minimized);
        }

        match self.surface.get_current_texture() {
            Ok(texture) => Ok(SurfaceAcquireOutcome::Ready(texture)),
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                if !self.is_minimized() && self.config.width > 0 && self.config.height > 0 {
                    self.surface.configure(device, &self.config);
                }
                Ok(SurfaceAcquireOutcome::ReconfiguredRetry)
            }
            Err(err) => Err(RenderError::surface_acquire(format!(
                "swapchain frame acquisition failed: {err}"
            ))),
        }
    }

    /// Returns a reference to the underlying `wgpu::Surface<'static>`.
    #[inline]
    pub fn surface(&self) -> &wgpu::Surface<'static> {
        &self.surface
    }

    /// Returns the active `wgpu::SurfaceConfiguration`.
    #[inline]
    pub fn config(&self) -> &wgpu::SurfaceConfiguration {
        &self.config
    }

    /// Returns the selected swapchain texture format.
    #[inline]
    pub const fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// Returns the most recently observed `[width, height]` extent.
    #[inline]
    pub const fn extent(&self) -> [u32; 2] {
        self.extent_state.extent()
    }

    /// Returns `true` if the surface is currently latched minimized or has zero extent.
    #[inline]
    pub const fn is_minimized(&self) -> bool {
        self.extent_state.is_minimized()
    }

    /// Returns a copy of the pure [`SurfaceExtentState`] tracking this surface.
    #[inline]
    pub const fn extent_state(&self) -> SurfaceExtentState {
        self.extent_state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_extent_state_latches_minimized_on_zero_extent_and_recovers() {
        let (mut state, init_action) = SurfaceExtentState::new(1280, 720);
        assert_eq!(init_action, SurfaceResizeAction::Configure(1280, 720));
        assert!(!state.is_minimized());
        assert_eq!(state.extent(), [1280, 720]);
        assert_eq!(state.width(), 1280);
        assert_eq!(state.height(), 720);

        // Minimize to 0x0 must latch minimized without configuring.
        assert_eq!(
            state.apply_resize(0, 0),
            SurfaceResizeAction::LatchMinimized
        );
        assert!(state.is_minimized());
        assert_eq!(state.extent(), [0, 0]);

        // Partially zero resizes stay latched minimized.
        assert_eq!(
            state.apply_resize(800, 0),
            SurfaceResizeAction::LatchMinimized
        );
        assert!(state.is_minimized());
        assert_eq!(
            state.apply_resize(0, 600),
            SurfaceResizeAction::LatchMinimized
        );
        assert!(state.is_minimized());

        // Restoring non-zero dimensions clears the latch and triggers configure.
        assert_eq!(
            state.apply_resize(1920, 1080),
            SurfaceResizeAction::Configure(1920, 1080)
        );
        assert!(!state.is_minimized());
        assert_eq!(state.extent(), [1920, 1080]);
    }

    #[test]
    fn zero_initial_extent_starts_latched_minimized() {
        for (w, h) in [(0, 0), (0, 720), (1280, 0)] {
            let (mut state, action) = SurfaceExtentState::new(w, h);
            assert_eq!(action, SurfaceResizeAction::LatchMinimized);
            assert!(state.is_minimized());
            assert_eq!(state.extent(), [w, h]);

            assert_eq!(
                state.apply_resize(640, 360),
                SurfaceResizeAction::Configure(640, 360)
            );
            assert!(!state.is_minimized());
        }
    }
}
