//! Browser `wgpu` viewport driver with automatic WebGPU -> WebGL2 probing.

use std::fmt;

use calibr_view::{CadScene, LiveFrameOverrides, RenderConfig, WgpuViewportPipeline};
use web_sys::HtmlCanvasElement;

/// Hardware-accelerated browser CAD viewport backed by `wgpu` (WebGPU or WebGL2).
pub struct WebGpuViewport {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    pipeline: WgpuViewportPipeline,
    backend_label: &'static str,
}

impl fmt::Debug for WebGpuViewport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebGpuViewport")
            .field("backend_label", &self.backend_label)
            .field("width", &self.config.width)
            .field("height", &self.config.height)
            .field("format", &self.config.format)
            .finish()
    }
}

impl WebGpuViewport {
    /// Attempts to initialize a `wgpu` canvas viewport, probing WebGPU first and falling back
    /// to WebGL2 when compiled in and supported by the browser.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic error string when no supported GPU backend or canvas surface is available.
    pub async fn try_init(
        canvas: HtmlCanvasElement,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let enabled = wgpu::Instance::enabled_backend_features();
        let mut errors = Vec::new();

        if enabled.contains(wgpu::Backends::BROWSER_WEBGPU) {
            match Self::try_init_webgpu(&canvas, width, height).await {
                Ok(viewport) => return Ok(viewport),
                Err(err) => errors.push(err),
            }
        } else {
            errors.push("WebGPU backend feature is disabled in build".to_string());
        }

        if enabled.contains(wgpu::Backends::GL) {
            match Self::try_init_webgl2(&canvas, width, height).await {
                Ok(viewport) => return Ok(viewport),
                Err(err) => errors.push(err),
            }
        } else {
            errors.push("WebGL2 backend feature is disabled in build".to_string());
        }

        Err(errors.join("; "))
    }

    async fn try_init_webgpu(
        canvas: &HtmlCanvasElement,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        // Probe adapter before calling getContext("webgpu") so unavailable WebGPU does not lock
        // the canvas away from WebGL2 or 2D software rendering fallback.
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("WebGPU adapter unavailable: {e}"))?;

        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| format!("WebGPU surface creation failed: {e}"))?;
        if !adapter.is_surface_supported(&surface) {
            return Err("WebGPU adapter does not support canvas surface".to_string());
        }

        let limits = wgpu::Limits::default().using_resolution(adapter.limits());
        Self::finish_init(surface, adapter, width, height, limits, "WebGPU").await
    }

    async fn try_init_webgl2(
        canvas: &HtmlCanvasElement,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::GL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| format!("WebGL2 surface creation failed: {e}"))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("WebGL2 adapter unavailable: {e}"))?;

        let limits = wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits());
        Self::finish_init(surface, adapter, width, height, limits, "WebGL2").await
    }

    async fn finish_init(
        surface: wgpu::Surface<'static>,
        adapter: wgpu::Adapter,
        width: u32,
        height: u32,
        required_limits: wgpu::Limits,
        backend_label: &'static str,
    ) -> Result<Self, String> {
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("calibr_web_device"),
                required_features: wgpu::Features::empty(),
                required_limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|e| format!("{backend_label} device creation failed: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = select_surface_format(&caps.formats)
            .ok_or_else(|| format!("{backend_label} surface reported no supported formats"))?;
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo)
        };
        let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            caps.alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto)
        };

        let max_dim = device.limits().max_texture_dimension_2d.max(1);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: width.clamp(1, max_dim),
            height: height.clamp(1, max_dim),
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        };
        surface.configure(&device, &config);

        let pipeline =
            WgpuViewportPipeline::new(&device, format, wgpu::TextureFormat::Depth32Float, 1);

        Ok(Self {
            device,
            queue,
            surface,
            config,
            pipeline,
            backend_label,
        })
    }

    /// Reconfigures the backing canvas surface when `width` or `height` changes.
    pub fn resize(&mut self, width: u32, height: u32) {
        let max_dim = self.device.limits().max_texture_dimension_2d.max(1);
        let next_w = width.clamp(1, max_dim);
        let next_h = height.clamp(1, max_dim);
        if next_w == self.config.width && next_h == self.config.height {
            return;
        }
        self.config.width = next_w;
        self.config.height = next_h;
        self.surface.configure(&self.device, &self.config);
    }

    /// Renders `scene` directly to the browser GPU surface and presents the frame.
    ///
    /// # Errors
    ///
    /// Returns a formatted error string when texture acquisition or GPU rendering fails.
    pub fn render_scene(
        &mut self,
        scene: &CadScene,
        cfg: &RenderConfig,
        dpr: f32,
    ) -> Result<(), String> {
        self.resize(cfg.width, cfg.height);
        let effective_dpr = if dpr.is_finite() && dpr > 0.0 {
            dpr.clamp(0.5, 4.0)
        } else {
            cfg.effective_dpi_scale()
        };
        self.pipeline.set_dpi_scale(effective_dpr);

        let (surface_texture, suboptimal) = self.acquire_surface_texture()?;
        let Some(surface_texture) = surface_texture else {
            return Ok(());
        };

        let view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.pipeline
            .render_to_texture_view_with_overrides(
                &self.device,
                &self.queue,
                &view,
                self.config.width,
                self.config.height,
                scene,
                &LiveFrameOverrides::default(),
                scene.theme,
                None,
                &[],
                effective_dpr,
            )
            .map_err(|e| format!("{} render failed: {e}", self.backend_label))?;
        drop(view);

        self.queue.present(surface_texture);
        if suboptimal {
            self.surface.configure(&self.device, &self.config);
        }
        Ok(())
    }

    /// Returns the active GPU backend label (`"WebGPU"` or `"WebGL2"`).
    #[must_use]
    pub const fn backend_label(&self) -> &'static str {
        self.backend_label
    }

    fn acquire_surface_texture(&self) -> Result<(Option<wgpu::SurfaceTexture>, bool), String> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex) => Ok((Some(tex), false)),
            wgpu::CurrentSurfaceTexture::Suboptimal(tex) => Ok((Some(tex), true)),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                Ok((None, false))
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(tex) => Ok((Some(tex), false)),
                    wgpu::CurrentSurfaceTexture::Suboptimal(tex) => Ok((Some(tex), true)),
                    wgpu::CurrentSurfaceTexture::Timeout
                    | wgpu::CurrentSurfaceTexture::Occluded => Ok((None, false)),
                    other => Err(format!(
                        "{} surface re-acquire failed after Outdated: {other:?}",
                        self.backend_label
                    )),
                }
            }
            other => Err(format!(
                "{} surface texture unavailable: {other:?}",
                self.backend_label
            )),
        }
    }
}

/// Selects a non-sRGB surface format because `WgpuViewportPipeline` shaders output sRGB-encoded values.
fn select_surface_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
    formats
        .iter()
        .copied()
        .find(|f| {
            matches!(
                f,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
            )
        })
        .or_else(|| formats.iter().copied().find(|f| !f.is_srgb()))
        .or_else(|| formats.first().copied())
}
