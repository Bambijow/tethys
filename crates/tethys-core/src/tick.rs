//! `Zeroable`-safe monotonic fixed-timestep clock with exact `u128` rational elapsed time.

use crate::error::{CoreError, CoreResult};

/// Fixed simulation tick counter paired with a rational timestep `dt_num / dt_den` seconds.
///
/// Because `FixedTick` derives [`bytemuck::Zeroable`] and [`bytemuck::Pod`], a zero-initialized
/// instance has `dt_num == 0` and `dt_den == 0`. Every arithmetic and progression helper
/// validates `self` before dividing or advancing so corrupted/zeroed instances never panic
/// or produce `NaN`.
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct FixedTick {
    tick: u64,
    dt_num: u32,
    dt_den: u32,
}

const _: () = {
    assert!(core::mem::size_of::<FixedTick>() == 16);
    assert!(core::mem::align_of::<FixedTick>() == 8);
};

impl FixedTick {
    /// Preset starting at tick `0` with a `1/30` second timestep (30 Hz).
    pub const HZ_30: Self = Self {
        tick: 0,
        dt_num: 1,
        dt_den: 30,
    };

    /// Preset starting at tick `0` with a `1/60` second timestep (60 Hz).
    pub const HZ_60: Self = Self {
        tick: 0,
        dt_num: 1,
        dt_den: 60,
    };

    /// Preset starting at tick `0` with a `1/120` second timestep (120 Hz).
    pub const HZ_120: Self = Self {
        tick: 0,
        dt_num: 1,
        dt_den: 120,
    };

    /// Creates a new [`FixedTick`] starting at tick `0` with rational timestep `dt_num / dt_den`.
    pub fn new(dt_num: u32, dt_den: u32) -> CoreResult<Self> {
        Self::with_tick(0, dt_num, dt_den)
    }

    /// Creates a new [`FixedTick`] starting at tick `0` with frequency `hz` (`1 / hz` seconds).
    pub fn from_hz(hz: u32) -> CoreResult<Self> {
        Self::with_tick(0, 1, hz)
    }

    /// Creates a new [`FixedTick`] at `tick` with rational timestep `dt_num / dt_den`.
    pub fn with_tick(tick: u64, dt_num: u32, dt_den: u32) -> CoreResult<Self> {
        if dt_num == 0 || dt_den == 0 {
            return Err(CoreError::InvalidTimestep { dt_num, dt_den });
        }
        Ok(Self {
            tick,
            dt_num,
            dt_den,
        })
    }

    /// Returns `true` if both `dt_num` and `dt_den` are non-zero.
    pub const fn is_valid(&self) -> bool {
        self.dt_num != 0 && self.dt_den != 0
    }

    /// Validates that `dt_num` and `dt_den` are non-zero.
    pub fn validate(&self) -> CoreResult<()> {
        if self.is_valid() {
            Ok(())
        } else {
            Err(CoreError::InvalidTimestep {
                dt_num: self.dt_num,
                dt_den: self.dt_den,
            })
        }
    }

    /// Returns the current monotonic tick index.
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns the rational timestep numerator.
    pub const fn dt_num(&self) -> u32 {
        self.dt_num
    }

    /// Returns the rational timestep denominator.
    pub const fn dt_den(&self) -> u32 {
        self.dt_den
    }

    /// Returns the fixed timestep duration in seconds as `f32`.
    pub fn dt_secs_f32(&self) -> CoreResult<f32> {
        Ok(self.dt_secs_f64()? as f32)
    }

    /// Returns the fixed timestep duration in seconds as `f64`.
    pub fn dt_secs_f64(&self) -> CoreResult<f64> {
        self.validate()?;
        Ok(f64::from(self.dt_num) / f64::from(self.dt_den))
    }

    /// Returns the simulation tick rate in Hertz (`dt_den / dt_num`) as `f64`.
    pub fn hz_f64(&self) -> CoreResult<f64> {
        self.validate()?;
        Ok(f64::from(self.dt_den) / f64::from(self.dt_num))
    }

    /// Returns the exact elapsed simulation time as `(numerator, denominator)` in seconds,
    /// computed as `(u128::from(tick) * u128::from(dt_num), dt_den)`.
    pub fn elapsed_rational(&self) -> CoreResult<(u128, u32)> {
        self.validate()?;
        let numerator = u128::from(self.tick) * u128::from(self.dt_num);
        Ok((numerator, self.dt_den))
    }

    /// Returns the elapsed simulation time in seconds as `f64`, derived from
    /// [`Self::elapsed_rational`] without accumulating floating-point step error.
    pub fn elapsed_secs_f64(&self) -> CoreResult<f64> {
        let (numerator, denominator) = self.elapsed_rational()?;
        Ok((numerator as f64) / f64::from(denominator))
    }

    /// Returns the elapsed simulation time in seconds as `f32`, derived from
    /// [`Self::elapsed_secs_f64`].
    pub fn elapsed_secs_f32(&self) -> CoreResult<f32> {
        Ok(self.elapsed_secs_f64()? as f32)
    }

    /// Advances the tick counter by `1`, failing on invalid timestep or `u64` overflow.
    pub fn checked_advance(&self) -> CoreResult<Self> {
        self.checked_advance_by(1)
    }

    /// Advances the tick counter by `steps`, failing on invalid timestep or `u64` overflow.
    pub fn checked_advance_by(&self, steps: u64) -> CoreResult<Self> {
        self.validate()?;
        let next_tick = self
            .tick
            .checked_add(steps)
            .ok_or(CoreError::TickOverflow { tick: self.tick })?;
        Ok(Self {
            tick: next_tick,
            dt_num: self.dt_num,
            dt_den: self.dt_den,
        })
    }
}
