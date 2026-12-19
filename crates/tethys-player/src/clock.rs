//! Isolated Presentation/Tooling-Plane monotonic wall-clock timing helper.
//!
//! All [`std::time::Instant`] usage in `tethys-player` is confined to this module so that every
//! other module remains strictly free of `clippy::disallowed_types` allow attributes.

/// Monotonic wall-clock stopwatch for frame pacing, UI telemetry, and interactive playback timing.
///
/// Never feed values from [`MonotonicTimer`] into Simulation Plane state; use it strictly for
/// Presentation Plane frame accumulators and HUD readouts.
#[allow(clippy::disallowed_types)]
#[derive(Clone, Copy, Debug)]
pub struct MonotonicTimer {
    start: std::time::Instant,
}

#[allow(clippy::disallowed_types)]
impl MonotonicTimer {
    /// Starts a new [`MonotonicTimer`] anchored at the current monotonic instant.
    #[must_use]
    pub fn start() -> Self {
        Self {
            start: std::time::Instant::now(),
        }
    }

    /// Returns elapsed wall-clock seconds since the timer was started or last reset.
    #[must_use]
    pub fn elapsed_secs_f64(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    /// Returns elapsed wall-clock milliseconds as `f64` since the timer was started or last reset.
    #[must_use]
    pub fn elapsed_ms(&self) -> f64 {
        self.start.elapsed().as_secs_f64() * 1_000.0
    }

    /// Returns elapsed wall-clock microseconds since the timer was started or last reset,
    /// saturating at [`u64::MAX`].
    #[must_use]
    pub fn elapsed_us(&self) -> u64 {
        u64::try_from(self.start.elapsed().as_micros()).unwrap_or(u64::MAX)
    }

    /// Resets the timer anchor to now and returns elapsed wall-clock seconds as `f64`.
    pub fn reset(&mut self) -> f64 {
        let now = std::time::Instant::now();
        let elapsed = now.saturating_duration_since(self.start).as_secs_f64();
        self.start = now;
        elapsed
    }
}

#[allow(clippy::disallowed_types)]
impl Default for MonotonicTimer {
    fn default() -> Self {
        Self::start()
    }
}
