//! Live `ViewportHost` bridge, `wgpu` texture readback, and viewport/studio PNG capture.

use std::sync::{Arc, Mutex, OnceLock};

use anyrender_vello_gpu::wgpu;
use calibr::ai::ViewportHost;
use calibr::view::{PickEntity, SceneBvh, WgpuViewportPipeline};
use serde_json::{Value, json};
use wgpu_context::DeviceHandle;

use crate::render_studio::encode_rgba8_to_png;
use crate::screenshots::render_state_rgba8;
use crate::viewport_bridge::{
    SharedViewportBridge, ViewportSnapshot, build_overlay_3d_lines, build_overlay_scene,
    render_snapshot_rgba8,
};

const MAX_CAPTURE_DIMENSION: u32 = 16_384;

struct CachedWgpuRenderer {
    handle: DeviceHandle,
    pipeline: WgpuViewportPipeline,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    staging_buffer: Option<(wgpu::Buffer, u64)>,
}

/// Live [`ViewportHost`] backed by [`SharedViewportBridge`].
///
/// Captures `"viewport"` screenshots via `wgpu` offscreen rendering with CPU fallback when no
/// adapter exists, and `"studio"` screenshots via headless Dioxus/Blitz rendering.
pub struct LiveViewportHost {
    bridge: SharedViewportBridge,
    headless_device: OnceLock<Option<DeviceHandle>>,
    wgpu_cache: Mutex<Option<CachedWgpuRenderer>>,
}

impl std::fmt::Debug for LiveViewportHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveViewportHost").finish_non_exhaustive()
    }
}

impl LiveViewportHost {
    /// Creates a [`LiveViewportHost`] reading snapshots and GPU handles from `bridge`.
    #[must_use]
    pub fn new(bridge: SharedViewportBridge) -> Self {
        Self {
            bridge,
            headless_device: OnceLock::new(),
            wgpu_cache: Mutex::new(None),
        }
    }

    fn resolve_wgpu_device(&self, live_device: Option<DeviceHandle>) -> Option<DeviceHandle> {
        if let Some(handle) = live_device {
            return Some(handle);
        }
        self.headless_device
            .get_or_init(create_headless_device)
            .clone()
    }

    fn render_viewport_wgpu(
        &self,
        handle: &DeviceHandle,
        snap: &ViewportSnapshot,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let max_dim = handle.device.limits().max_texture_dimension_2d;
        if width > max_dim || height > max_dim {
            return Err(format!(
                "screenshot dimensions {width}x{height} exceed GPU max_texture_dimension_2d ({max_dim})"
            ));
        }

        let overlay = build_overlay_scene(snap, width, height, 1.0, false);
        let overlay_3d = build_overlay_3d_lines(snap);

        let rgba = {
            let mut cache_guard = self
                .wgpu_cache
                .lock()
                .map_err(|_| "wgpu screenshot renderer lock poisoned".to_string())?;
            let needs_rebuild = cache_guard
                .as_ref()
                .is_none_or(|cache| cache.handle.device != handle.device);
            if needs_rebuild {
                let pipeline = WgpuViewportPipeline::new(
                    &handle.device,
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureFormat::Depth32Float,
                    1,
                );
                let (texture, view) = create_capture_texture(&handle.device, width, height);
                *cache_guard = Some(CachedWgpuRenderer {
                    handle: handle.clone(),
                    pipeline,
                    texture,
                    view,
                    width,
                    height,
                    staging_buffer: None,
                });
            }

            let cache = cache_guard
                .as_mut()
                .ok_or_else(|| "wgpu screenshot renderer cache uninitialized".to_string())?;
            if cache.width != width || cache.height != height {
                let (texture, view) = create_capture_texture(&cache.handle.device, width, height);
                cache.texture = texture;
                cache.view = view;
                cache.width = width;
                cache.height = height;
            }

            cache.pipeline.set_dpi_scale(1.0);
            cache
                .pipeline
                .render_to_texture_view_with_overlay(
                    &cache.handle.device,
                    &cache.handle.queue,
                    &cache.view,
                    width,
                    height,
                    snap.scene.as_ref(),
                    snap.theme,
                    Some(&overlay),
                    &overlay_3d,
                )
                .map_err(|err| format!("wgpu viewport render failed: {err}"))?;

            readback_wgpu_texture_rgba8_with_staging(
                &cache.handle.device,
                &cache.handle.queue,
                &cache.texture,
                width,
                height,
                &mut cache.staging_buffer,
            )?
        };
        encode_rgba8_to_png(width, height, &rgba)
    }
}

impl ViewportHost for LiveViewportHost {
    fn pick_ray(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<Value> {
        let scene = {
            let guard = self.bridge.lock().ok()?;
            Arc::clone(&guard.latest.scene)
        };
        let bvh = SceneBvh::build(&scene);
        let hits = bvh.pick_ray(origin, dir, 0.5, 0.75);
        let hit = hits.first()?;
        let (entity, index) = match hit.entity {
            PickEntity::Vertex(id) => ("vertex", id.index()),
            PickEntity::Edge(id) => ("edge", id.index()),
            PickEntity::Face(id) => ("face", id.index()),
        };
        Some(json!({
            "body_id": hit.body_id.0,
            "entity": entity,
            "index": index,
            "point": hit.point,
            "normal": hit.normal,
            "distance": hit.distance,
        }))
    }

    fn camera_snapshot(&self) -> Value {
        let Ok(guard) = self.bridge.lock() else {
            return json!({
                "headless": true,
                "eye": [0.0, 0.0, 100.0],
                "target": [0.0, 0.0, 0.0],
                "up": [0.0, 1.0, 0.0],
            });
        };
        let cam = &guard.latest.scene.camera;
        json!({
            "headless": guard.gpu_device.is_none(),
            "eye": cam.eye,
            "target": cam.target,
            "up": cam.up,
            "fov_y": cam.fov_y,
            "projection": format!("{:?}", cam.projection),
            "viewport_size": guard.last_size,
        })
    }

    fn capture_png(&self, width: u32, height: u32) -> Result<Vec<u8>, String> {
        self.capture_png_with_mode(width, height, "viewport")
    }

    fn capture_png_with_mode(
        &self,
        width: u32,
        height: u32,
        mode: &str,
    ) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "screenshot dimensions must be positive, got {width}x{height}"
            ));
        }
        if width > MAX_CAPTURE_DIMENSION || height > MAX_CAPTURE_DIMENSION {
            return Err(format!(
                "screenshot dimensions {width}x{height} exceed maximum supported dimension ({MAX_CAPTURE_DIMENSION})"
            ));
        }

        match mode {
            "viewport" => {
                let (snap, live_device) = {
                    let guard = self
                        .bridge
                        .lock()
                        .map_err(|_| "viewport bridge lock poisoned".to_string())?;
                    (Arc::clone(&guard.latest), guard.gpu_device.clone())
                };
                if snap.scene.drawing_sheet.is_none()
                    && let Some(handle) = self.resolve_wgpu_device(live_device)
                {
                    return self.render_viewport_wgpu(&handle, &snap, width, height);
                }
                let rgba = render_snapshot_rgba8(&snap, width, height, 2)
                    .ok_or_else(|| format!("CPU viewport render failed for {width}x{height}"))?;
                encode_rgba8_to_png(width, height, &rgba)
            }
            "studio" => {
                let (provider, fallback_state) = {
                    let guard = self
                        .bridge
                        .lock()
                        .map_err(|_| "viewport bridge lock poisoned".to_string())?;
                    (
                        guard.studio_snapshot_provider.clone(),
                        guard.studio_state.clone(),
                    )
                };
                let studio_state = match provider {
                    Some(fetch) => fetch()?,
                    None => fallback_state.ok_or_else(|| {
                        "studio state snapshot is unavailable for studio mode capture".to_string()
                    })?,
                };
                let (rgba, _metrics) = render_state_rgba8(&studio_state, width, height)
                    .map_err(|err| format!("studio PNG capture failed: {err}"))?;
                encode_rgba8_to_png(width, height, &rgba)
            }
            other => Err(format!(
                "unsupported screenshot mode `{other}`; expected \"viewport\" or \"studio\""
            )),
        }
    }
}

/// Reads back straight `Rgba8Unorm` texels (`width * height * 4` bytes) from a `COPY_SRC` `wgpu::Texture`.
///
/// Handles 256-byte `COPY_BYTES_PER_ROW_ALIGNMENT` padding and unpads rows into tightly packed RGBA8 bytes.
///
/// # Errors
///
/// Returns an error string if dimensions are zero, sizes overflow, mapping fails, or target is `wasm32`.
pub fn readback_wgpu_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let mut staging_cache = None;
    readback_wgpu_texture_rgba8_with_staging(
        device,
        queue,
        texture,
        width,
        height,
        &mut staging_cache,
    )
}

/// Reads back straight `Rgba8Unorm` texels from a `COPY_SRC` `wgpu::Texture`, reusing `staging_cache`
/// across frames and reallocating only when `buffer_size` grows.
///
/// # Errors
///
/// Returns an error string if dimensions are zero, sizes overflow, mapping fails, or target is `wasm32`.
pub fn readback_wgpu_texture_rgba8_with_staging(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    staging_cache: &mut Option<(wgpu::Buffer, u64)>,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err(format!(
            "texture readback dimensions must be positive, got {width}x{height}"
        ));
    }

    let unpadded_bytes_per_row = width
        .checked_mul(4)
        .ok_or_else(|| "texture readback row byte width overflow".to_string())?;
    let padded_bytes_per_row = unpadded_bytes_per_row
        .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        .ok_or_else(|| "texture readback padded row byte width overflow".to_string())?;
    let buffer_size = u64::from(padded_bytes_per_row)
        .checked_mul(u64::from(height))
        .ok_or_else(|| "texture readback staging buffer size overflow".to_string())?;

    let needs_alloc = staging_cache
        .as_ref()
        .is_none_or(|(_, cap)| *cap < buffer_size);
    if needs_alloc {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibr_viewport_readback_staging"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        *staging_cache = Some((buffer, buffer_size));
    }

    let staging = &staging_cache
        .as_ref()
        .ok_or_else(|| "wgpu readback staging buffer cache uninitialized".to_string())?
        .0;

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("calibr_viewport_readback_encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    #[cfg(target_arch = "wasm32")]
    {
        let _ = (staging, unpadded_bytes_per_row, padded_bytes_per_row);
        Err("synchronous wgpu texture readback is unsupported on wasm32".to_string())
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let slice = staging.slice(..buffer_size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res.map_err(|err| format!("staging buffer map_async failed: {err}")));
        });

        if let Err(err) = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(60)),
        }) {
            staging_cache.take();
            return Err(format!(
                "wgpu device poll failed during texture readback: {err}"
            ));
        }

        let map_res = match rx.recv() {
            Ok(res) => res,
            Err(_) => {
                staging_cache.take();
                return Err("wgpu texture readback map_async callback dropped".to_string());
            }
        };
        if let Err(err) = map_res {
            staging_cache.take();
            return Err(err);
        }

        let rgba = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|err| format!("staging buffer get_mapped_range failed: {err}"))?;
            let unpadded = unpadded_bytes_per_row as usize;
            let padded = padded_bytes_per_row as usize;
            let total_len = unpadded
                .checked_mul(height as usize)
                .ok_or_else(|| "texture readback output buffer size overflow".to_string())?;
            let mut out = Vec::with_capacity(total_len);
            if unpadded == padded {
                let all_rows = mapped.get(..total_len).ok_or_else(|| {
                    format!(
                        "mapped staging buffer truncated ({total_len} > {})",
                        mapped.len()
                    )
                })?;
                out.extend_from_slice(all_rows);
            } else {
                for row in 0..(height as usize) {
                    let start = row * padded;
                    let end = start + unpadded;
                    let row_slice = mapped.get(start..end).ok_or_else(|| {
                        format!(
                            "mapped staging buffer truncated at row {row} ({end} > {})",
                            mapped.len()
                        )
                    })?;
                    out.extend_from_slice(row_slice);
                }
            }
            out
        };
        staging.unmap();
        Ok(rgba)
    }
}

fn create_capture_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("calibr_viewport_capture_texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

#[cfg(not(target_arch = "wasm32"))]
fn block_on_wgpu_init<F: std::future::Future + Send>(fut: F) -> Result<F::Output, String>
where
    F::Output: Send,
{
    let run = || {
        let rt = crate::state::shared_axp_tokio_rt()
            .map_err(|err| format!("failed to acquire tokio runtime: {err}"))?;
        Ok(rt.block_on(fut))
    };
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|scope| {
            scope
                .spawn(run)
                .join()
                .map_err(|_| "wgpu headless initialization thread panicked".to_string())?
        })
    } else {
        run()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn create_headless_device() -> Option<DeviceHandle> {
    let ctx = wgpu_context::WGPUContext::new();
    let fut = DeviceHandle::new_from_compatible_surface(ctx.instance, None, None, None);
    block_on_wgpu_init(fut).ok().and_then(Result::ok)
}

#[cfg(target_arch = "wasm32")]
fn create_headless_device() -> Option<DeviceHandle> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::icons::CadIcon;
    use crate::error::AppError;
    use crate::state::StudioState;
    use crate::viewport_bridge::new_shared_bridge;

    fn decode_png_dimensions(png_bytes: &[u8]) -> Result<(u32, u32), AppError> {
        let decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
        let reader = decoder
            .read_info()
            .map_err(|err| AppError::Render(format!("PNG decode failed: {err}")))?;
        let info = reader.info();
        Ok((info.width, info.height))
    }

    #[test]
    fn live_viewport_host_validates_dimensions_and_mode() {
        let state = StudioState::blank();
        let bridge = new_shared_bridge(&state);
        let host = LiveViewportHost::new(bridge);

        assert!(host.capture_png_with_mode(0, 120, "viewport").is_err());
        assert!(host.capture_png_with_mode(160, 0, "viewport").is_err());
        assert!(
            host.capture_png_with_mode(MAX_CAPTURE_DIMENSION + 1, 120, "viewport")
                .is_err()
        );
        assert!(
            host.capture_png_with_mode(160, MAX_CAPTURE_DIMENSION + 1, "studio")
                .is_err()
        );
        let bad = host.capture_png_with_mode(160, 120, "invalid");
        assert!(bad.is_err());
        assert!(
            bad.err()
                .is_some_and(|msg| msg.contains("unsupported screenshot mode"))
        );
    }

    #[test]
    fn live_viewport_host_captures_viewport_and_studio_pngs() -> Result<(), AppError> {
        let mut state = StudioState::blank();
        state.open_sample("mounting-bracket")?;
        let bridge = new_shared_bridge(&state);
        let host = LiveViewportHost::new(bridge);

        let vp_png = host
            .capture_png_with_mode(320, 240, "viewport")
            .map_err(AppError::Render)?;
        assert!(vp_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(decode_png_dimensions(&vp_png)?, (320, 240));

        let studio_png = host
            .capture_png_with_mode(640, 400, "studio")
            .map_err(AppError::Render)?;
        assert!(studio_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(decode_png_dimensions(&studio_png)?, (640, 400));
        assert_ne!(vp_png, studio_png);

        let cam = host.camera_snapshot();
        assert!(cam.get("eye").is_some());
        assert!(cam.get("target").is_some());
        assert!(cam.get("up").is_some());
        Ok(())
    }

    #[test]
    fn studio_snapshot_provider_runs_only_on_demand_for_studio_mode() -> Result<(), AppError> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut state = StudioState::blank();
        state.open_sample("mounting-bracket")?;
        let bridge = new_shared_bridge(&state);
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        let state_snapshot = crate::viewport_bridge::snapshot_studio_state(&state);
        if let Ok(mut guard) = bridge.lock() {
            guard.studio_snapshot_provider = Some(Arc::new(move || {
                calls_cb.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::clone(&state_snapshot))
            }));
            guard.studio_state = None;
        }

        state.bump_sketch_revision();
        crate::viewport_bridge::sync_bridge(&bridge, &state);
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let host = LiveViewportHost::new(bridge);
        let vp_png = host
            .capture_png_with_mode(320, 200, "viewport")
            .map_err(AppError::Render)?;
        assert_eq!(decode_png_dimensions(&vp_png)?, (320, 200));
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let studio_png = host
            .capture_png_with_mode(320, 200, "studio")
            .map_err(AppError::Render)?;
        assert_eq!(decode_png_dimensions(&studio_png)?, (320, 200));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[test]
    fn live_viewport_host_viewport_capture_reflects_sketch_rubber_band() -> Result<(), AppError> {
        let mut state = StudioState::blank();
        state.scene.camera.projection = calibr::view::ProjectionMode::Orthographic;
        state.snap_view(calibr::view::StandardView::Top);
        state.active_sketch = Some((
            calibr::sketch::Sketch2d::new(calibr::sketch::SketchPlane::xy()),
            calibr::sketch::IconCullConfig::default(),
        ));
        state.active_tool = Some(CadIcon::Line);
        state.bump_sketch_revision();

        let bridge = new_shared_bridge(&state);
        let host = LiveViewportHost::new(Arc::clone(&bridge));
        let base_png = host
            .capture_png_with_mode(240, 180, "viewport")
            .map_err(AppError::Render)?;

        state.sketch_draw_anchor = Some([-20.0, -10.0]);
        state.sketch_hover_point = Some([25.0, 15.0]);
        state.bump_sketch_revision();
        crate::viewport_bridge::sync_bridge(&bridge, &state);

        let preview_png = host
            .capture_png_with_mode(240, 180, "viewport")
            .map_err(AppError::Render)?;
        assert!(base_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(preview_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_ne!(base_png, preview_png);
        Ok(())
    }

    #[test]
    fn wgpu_offscreen_copy_src_readback_produces_non_black_non_identical_pngs()
    -> Result<(), AppError> {
        let Some(handle) = create_headless_device() else {
            eprintln!(
                "skipping wgpu_offscreen_copy_src_readback_produces_non_black_non_identical_pngs: no wgpu adapter available"
            );
            return Ok(());
        };

        let width = 300_u32;
        let height = 200_u32;
        let mut pipeline = WgpuViewportPipeline::new(
            &handle.device,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Depth32Float,
            1,
        );
        let (texture, view) = create_capture_texture(&handle.device, width, height);

        let empty_state = StudioState::blank();
        let empty_snap = ViewportSnapshot::from_state(&empty_state);
        let empty_overlay = build_overlay_scene(&empty_snap, width, height, 1.0, false);
        let empty_lines = build_overlay_3d_lines(&empty_snap);
        pipeline
            .render_to_texture_view_with_overlay(
                &handle.device,
                &handle.queue,
                &view,
                width,
                height,
                empty_snap.scene.as_ref(),
                empty_snap.theme,
                Some(&empty_overlay),
                &empty_lines,
            )
            .map_err(|err| AppError::Render(format!("wgpu empty render failed: {err}")))?;
        let empty_rgba =
            readback_wgpu_texture_rgba8(&handle.device, &handle.queue, &texture, width, height)
                .map_err(AppError::Render)?;
        assert_eq!(empty_rgba.len(), (width as usize) * (height as usize) * 4);
        assert!(
            empty_rgba
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
        );
        let empty_png =
            encode_rgba8_to_png(width, height, &empty_rgba).map_err(AppError::Render)?;
        assert!(empty_png.starts_with(b"\x89PNG\r\n\x1a\n"));

        let mut box_state = StudioState::blank();
        box_state.open_sample("mounting-bracket")?;
        box_state.active_sketch = Some((
            calibr::sketch::Sketch2d::new(calibr::sketch::SketchPlane::xy()),
            calibr::sketch::IconCullConfig::default(),
        ));
        box_state.active_tool = Some(CadIcon::Line);
        box_state.sketch_draw_anchor = Some([-15.0, -10.0]);
        box_state.sketch_hover_point = Some([25.0, 20.0]);
        box_state.bump_sketch_revision();

        let box_snap = ViewportSnapshot::from_state(&box_state);
        let box_overlay = build_overlay_scene(&box_snap, width, height, 1.0, false);
        let box_lines = build_overlay_3d_lines(&box_snap);
        pipeline
            .render_to_texture_view_with_overlay(
                &handle.device,
                &handle.queue,
                &view,
                width,
                height,
                box_snap.scene.as_ref(),
                box_snap.theme,
                Some(&box_overlay),
                &box_lines,
            )
            .map_err(|err| AppError::Render(format!("wgpu box+sketch render failed: {err}")))?;
        let box_rgba =
            readback_wgpu_texture_rgba8(&handle.device, &handle.queue, &texture, width, height)
                .map_err(AppError::Render)?;
        assert_eq!(box_rgba.len(), (width as usize) * (height as usize) * 4);
        assert!(
            box_rgba
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
        );
        let box_png = encode_rgba8_to_png(width, height, &box_rgba).map_err(AppError::Render)?;
        assert!(box_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_ne!(empty_rgba, box_rgba);
        assert_ne!(empty_png, box_png);

        let max_dim = handle.device.limits().max_texture_dimension_2d;
        let bridge = new_shared_bridge(&box_state);
        if let Ok(mut guard) = bridge.lock() {
            guard.gpu_device = Some(handle);
        }
        let host = LiveViewportHost::new(bridge);
        let oversized = host.capture_png_with_mode(max_dim.saturating_add(1), 64, "viewport");
        assert!(oversized.is_err());
        Ok(())
    }
}
