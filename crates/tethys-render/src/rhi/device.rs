//! Thin `wgpu` device, adapter selection, and async/native initialization wrapper.
//!
//! Async constructors ([`RenderDevice::new_offscreen_async`], [`RenderDevice::new_for_surface_async`])
//! compile on all targets including `wasm32-unknown-unknown`. Blocking `pollster`-backed wrappers
//! ([`RenderDevice::new_offscreen`], [`RenderDevice::new_for_surface`]) are strictly gated under
//! `#[cfg(not(target_arch = "wasm32"))]`.

#[cfg(feature = "windowed")]
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{RenderError, RenderResult};
use crate::resource::RenderProfile;
use crate::rhi::surface::WindowedSurface;

/// Policy controlling how [`RenderDevice`] selects a `wgpu::Adapter`.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum AdapterPreference {
    /// Prefer a hardware GPU adapter and fall back to a software rasterizer when unavailable.
    #[default]
    Auto,
    /// Require a hardware GPU adapter and reject CPU/software adapters (`DeviceType::Cpu`).
    HardwareOnly,
    /// Explicitly request a software fallback adapter (preferring Vulkan Lavapipe on Linux,
    /// then falling back across all enabled backends).
    SoftwareFallback,
}

/// Configuration parameters for initializing a [`RenderDevice`].
#[derive(Clone, Debug)]
pub struct RenderDeviceConfig {
    /// Adapter selection preference (`Auto`, `HardwareOnly`, or `SoftwareFallback`).
    pub preference: AdapterPreference,
    /// Required `wgpu` device features.
    pub required_features: wgpu::Features,
    /// Required `wgpu` device limits.
    pub required_limits: wgpu::Limits,
    /// Declarative rendering execution profile (`WebLite` or `IndieStandard`).
    pub profile: RenderProfile,
}

impl Default for RenderDeviceConfig {
    fn default() -> Self {
        Self {
            preference: AdapterPreference::Auto,
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            profile: RenderProfile::IndieStandard,
        }
    }
}

impl RenderDeviceConfig {
    /// Returns a copy of this configuration with `preference` updated.
    #[inline]
    pub fn with_preference(mut self, preference: AdapterPreference) -> Self {
        self.preference = preference;
        self
    }

    /// Returns a copy of this configuration with `required_features` updated.
    #[inline]
    pub fn with_required_features(mut self, required_features: wgpu::Features) -> Self {
        self.required_features = required_features;
        self
    }

    /// Returns a copy of this configuration with `required_limits` updated.
    #[inline]
    pub fn with_required_limits(mut self, required_limits: wgpu::Limits) -> Self {
        self.required_limits = required_limits;
        self
    }

    /// Returns a copy of this configuration with `profile` updated.
    #[inline]
    pub fn with_profile(mut self, profile: RenderProfile) -> Self {
        self.profile = profile;
        self
    }
}

/// Deterministic summary of the selected `wgpu::Adapter` metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AdapterInfoSummary {
    /// Human-readable adapter name.
    pub name: String,
    /// PCI vendor identifier (`0` if unavailable).
    pub vendor: u32,
    /// PCI device identifier (`0` if unavailable).
    pub device: u32,
    /// Hardware/software device classification.
    pub device_type: wgpu::DeviceType,
    /// Active `wgpu` graphics backend.
    pub backend: wgpu::Backend,
    /// Driver identifier reported by the graphics backend.
    pub driver: String,
    /// `true` when the adapter is classified as a CPU/software rasterizer.
    pub is_software: bool,
}

impl AdapterInfoSummary {
    /// Extracts an [`AdapterInfoSummary`] from `wgpu::AdapterInfo`.
    pub fn from_adapter_info(info: wgpu::AdapterInfo) -> Self {
        let is_software = info.device_type == wgpu::DeviceType::Cpu;
        Self {
            name: info.name,
            vendor: info.vendor,
            device: info.device,
            device_type: info.device_type,
            backend: info.backend,
            driver: info.driver,
            is_software,
        }
    }
}

impl From<wgpu::AdapterInfo> for AdapterInfoSummary {
    fn from(info: wgpu::AdapterInfo) -> Self {
        Self::from_adapter_info(info)
    }
}

/// Owned thin `wgpu` RHI device context holding the instance, adapter, logical device, queue,
/// adapter diagnostics, and declarative [`RenderProfile`].
#[derive(Debug)]
pub struct RenderDevice {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: AdapterInfoSummary,
    profile: RenderProfile,
}

impl RenderDevice {
    /// Asynchronously creates an offscreen [`RenderDevice`] without requiring a window surface.
    ///
    /// Available on all targets (native and `wasm32-unknown-unknown`).
    pub async fn new_offscreen_async(config: RenderDeviceConfig) -> RenderResult<Self> {
        let (instance, adapter) = select_offscreen_adapter(config.preference).await?;
        let adapter_info = AdapterInfoSummary::from_adapter_info(adapter.get_info());
        let (device, queue) = request_logical_device(&adapter, &config).await?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            adapter_info,
            profile: config.profile,
        })
    }

    /// Synchronously creates an offscreen [`RenderDevice`] using `pollster::block_on`.
    ///
    /// Strictly gated to native (non-`wasm32`) targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_offscreen(config: RenderDeviceConfig) -> RenderResult<Self> {
        pollster::block_on(Self::new_offscreen_async(config))
    }

    /// Asynchronously creates a [`RenderDevice`] paired with a zero-`unsafe` [`WindowedSurface`].
    ///
    /// If `width == 0 || height == 0`, the returned [`WindowedSurface`] starts latched minimized
    /// without invoking `wgpu::Surface::configure`. Available on all targets (native and
    /// `wasm32-unknown-unknown`).
    pub async fn new_for_surface_async(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        config: RenderDeviceConfig,
        width: u32,
        height: u32,
    ) -> RenderResult<(Self, WindowedSurface)> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let surface = instance.create_surface(target).map_err(|err| {
            RenderError::surface_config(format!("failed to create wgpu surface: {err}"))
        })?;

        let adapter = select_surface_adapter(&instance, &surface, config.preference).await?;
        let adapter_info = AdapterInfoSummary::from_adapter_info(adapter.get_info());
        let (device, queue) = request_logical_device(&adapter, &config).await?;
        let windowed_surface =
            WindowedSurface::from_surface(surface, &adapter, &device, width, height)?;

        let render_device = Self {
            instance,
            adapter,
            device,
            queue,
            adapter_info,
            profile: config.profile,
        };

        Ok((render_device, windowed_surface))
    }

    /// Synchronously creates a [`RenderDevice`] paired with a [`WindowedSurface`] using
    /// `pollster::block_on`.
    ///
    /// Strictly gated to native (non-`wasm32`) targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_for_surface(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        config: RenderDeviceConfig,
        width: u32,
        height: u32,
    ) -> RenderResult<(Self, WindowedSurface)> {
        pollster::block_on(Self::new_for_surface_async(target, config, width, height))
    }

    /// Asynchronously creates a [`RenderDevice`] and [`WindowedSurface`] for an owned
    /// `Arc<winit::window::Window>` using zero `unsafe` code.
    #[cfg(feature = "windowed")]
    pub async fn new_for_window_async(
        window: Arc<winit::window::Window>,
        config: RenderDeviceConfig,
    ) -> RenderResult<(Self, WindowedSurface)> {
        let size = window.inner_size();
        Self::new_for_surface_async(window, config, size.width, size.height).await
    }

    /// Synchronously creates a [`RenderDevice`] and [`WindowedSurface`] for an owned
    /// `Arc<winit::window::Window>` using `pollster::block_on`.
    #[cfg(all(feature = "windowed", not(target_arch = "wasm32")))]
    pub fn new_for_window(
        window: Arc<winit::window::Window>,
        config: RenderDeviceConfig,
    ) -> RenderResult<(Self, WindowedSurface)> {
        pollster::block_on(Self::new_for_window_async(window, config))
    }

    /// Returns a reference to the underlying `wgpu::Instance`.
    #[inline]
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    /// Returns a reference to the selected `wgpu::Adapter`.
    #[inline]
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    /// Returns a reference to the logical `wgpu::Device`.
    #[inline]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Returns a reference to the logical `wgpu::Queue`.
    #[inline]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Returns the deterministic [`AdapterInfoSummary`] for the active adapter.
    #[inline]
    pub fn adapter_info(&self) -> &AdapterInfoSummary {
        &self.adapter_info
    }

    /// Returns the declarative [`RenderProfile`] configured on this device.
    #[inline]
    pub const fn profile(&self) -> RenderProfile {
        self.profile
    }
}

async fn request_logical_device(
    adapter: &wgpu::Adapter,
    config: &RenderDeviceConfig,
) -> RenderResult<(wgpu::Device, wgpu::Queue)> {
    adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("tethys-render-device"),
            required_features: config.required_features,
            required_limits: config.required_limits.clone(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })
        .await
        .map_err(|err| {
            RenderError::device_request(format!("wgpu::Adapter::request_device failed: {err}"))
        })
}

async fn try_offscreen_software_fallback() -> Result<(wgpu::Instance, wgpu::Adapter), String> {
    let mut errors: Vec<String> = Vec::new();

    // Prefer Vulkan fallback (Lavapipe on Linux) when the Vulkan backend feature is compiled in.
    if wgpu::Instance::enabled_backend_features().contains(wgpu::Backends::VULKAN) {
        let vk_instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        match vk_instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            })
            .await
        {
            Ok(adapter) => return Ok((vk_instance, adapter)),
            Err(err) => errors.push(format!("vulkan fallback: {err}")),
        }
    }

    let all_instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    match all_instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        })
        .await
    {
        Ok(adapter) => Ok((all_instance, adapter)),
        Err(err) => {
            errors.push(format!("all-backends fallback: {err}"));
            Err(errors.join("; "))
        }
    }
}

async fn select_offscreen_adapter(
    preference: AdapterPreference,
) -> RenderResult<(wgpu::Instance, wgpu::Adapter)> {
    match preference {
        AdapterPreference::SoftwareFallback => {
            try_offscreen_software_fallback().await.map_err(|reason| {
                RenderError::no_adapter(format!(
                    "no software fallback adapter available ({reason})"
                ))
            })
        }
        AdapterPreference::HardwareOnly => {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                ..Default::default()
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
                .map_err(|err| {
                    RenderError::no_adapter(format!("hardware adapter request failed: {err}"))
                })?;

            let info = adapter.get_info();
            if info.device_type == wgpu::DeviceType::Cpu {
                return Err(RenderError::no_adapter(format!(
                    "hardware-only preference rejected CPU/software adapter '{}'",
                    info.name
                )));
            }
            Ok((instance, adapter))
        }
        AdapterPreference::Auto => {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                ..Default::default()
            });
            match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
            {
                Ok(adapter) => Ok((instance, adapter)),
                Err(hw_err) => try_offscreen_software_fallback().await.map_err(|sw_err| {
                    RenderError::no_adapter(format!(
                        "auto adapter selection failed (hardware: {hw_err}; fallback: {sw_err})"
                    ))
                }),
            }
        }
    }
}

async fn select_surface_adapter(
    instance: &wgpu::Instance,
    surface: &wgpu::Surface<'static>,
    preference: AdapterPreference,
) -> RenderResult<wgpu::Adapter> {
    match preference {
        AdapterPreference::SoftwareFallback => instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: Some(surface),
                force_fallback_adapter: true,
            })
            .await
            .map_err(|err| {
                RenderError::no_adapter(format!(
                    "no software fallback adapter compatible with surface: {err}"
                ))
            }),
        AdapterPreference::HardwareOnly => {
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(surface),
                    force_fallback_adapter: false,
                })
                .await
                .map_err(|err| {
                    RenderError::no_adapter(format!(
                        "no hardware adapter compatible with surface: {err}"
                    ))
                })?;
            let info = adapter.get_info();
            if info.device_type == wgpu::DeviceType::Cpu {
                return Err(RenderError::no_adapter(format!(
                    "hardware-only preference rejected CPU/software adapter '{}' for surface",
                    info.name
                )));
            }
            Ok(adapter)
        }
        AdapterPreference::Auto => match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(surface),
                force_fallback_adapter: false,
            })
            .await
        {
            Ok(adapter) => Ok(adapter),
            Err(hw_err) => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: Some(surface),
                    force_fallback_adapter: true,
                })
                .await
                .map_err(|sw_err| {
                    RenderError::no_adapter(format!(
                        "auto surface adapter selection failed (hardware: {hw_err}; fallback: {sw_err})"
                    ))
                }),
        },
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
static LAVAPIPE_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Acquires a serialized Lavapipe software fallback [`RenderDevice`] for unit tests.
///
/// Holds a global `MutexGuard` for the lifetime of the returned tuple so concurrent test threads
/// never overlap `vkCreateDevice`/`vkDestroyDevice` inside Mesa Lavapipe. Honors
/// `TETHYS_REQUIRE_LAVAPIPE=1` by panicking when initialization fails.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn acquire_lavapipe_test_device()
-> Option<(std::sync::MutexGuard<'static, ()>, RenderDevice)> {
    let guard = LAVAPIPE_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let require = std::env::var("TETHYS_REQUIRE_LAVAPIPE")
        .ok()
        .is_some_and(|v| v == "1");
    let cfg = RenderDeviceConfig {
        preference: AdapterPreference::SoftwareFallback,
        ..RenderDeviceConfig::default()
    };
    match RenderDevice::new_offscreen(cfg) {
        Ok(dev) => Some((guard, dev)),
        Err(err) if require => panic!("TETHYS_REQUIRE_LAVAPIPE=1: Lavapipe init failed: {err}"),
        Err(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_render_device_config_matches_spec() {
        let cfg = RenderDeviceConfig::default();
        assert_eq!(cfg.preference, AdapterPreference::Auto);
        assert_eq!(cfg.required_features, wgpu::Features::empty());
        assert_eq!(cfg.required_limits, wgpu::Limits::default());
        assert_eq!(cfg.profile, RenderProfile::IndieStandard);

        let custom = cfg
            .with_preference(AdapterPreference::SoftwareFallback)
            .with_profile(RenderProfile::WebLite);
        assert_eq!(custom.preference, AdapterPreference::SoftwareFallback);
        assert_eq!(custom.profile, RenderProfile::WebLite);
    }

    #[test]
    fn adapter_info_summary_marks_cpu_as_software() {
        let cpu_info = wgpu::AdapterInfo {
            name: "llvmpipe".to_string(),
            vendor: 0x10005,
            device: 0,
            device_type: wgpu::DeviceType::Cpu,
            driver: "llvmpipe".to_string(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
        };
        let summary = AdapterInfoSummary::from(cpu_info);
        assert!(summary.is_software);
        assert_eq!(summary.name, "llvmpipe");
        assert_eq!(summary.backend, wgpu::Backend::Vulkan);

        let gpu_info = wgpu::AdapterInfo {
            name: "Discrete GPU".to_string(),
            vendor: 0x10DE,
            device: 0x2204,
            device_type: wgpu::DeviceType::DiscreteGpu,
            driver: "vulkan".to_string(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
        };
        let gpu_summary = AdapterInfoSummary::from(gpu_info);
        assert!(!gpu_summary.is_software);
    }
}
