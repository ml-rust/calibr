//! Custom `dioxus-native` 3D CAD viewport bridge supporting zero-readback `wgpu` texture upload and headless CPU compositing.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyrender::{AntiAliasing, Paint, PaintScene, RenderContext, ResourceId, Scene};
use anyrender_vello_gpu::wgpu;
use blitz_dom::node::ComputedStyles;
use calibr::model::LifecycleState;
use calibr::sketch::{IconCullConfig, Sketch2d};
use calibr::view::{
    CadScene, MeasurePrecision, MeasureResult, OverlayPrimitive, OverlayScene, RenderConfig,
    ThemeMode, ThemePalette, render_scene,
};
use dioxus_native::Widget;
use kurbo::{Affine, Rect};
use peniko::{Blob, Color, Fill, ImageAlphaType, ImageBrush, ImageData, ImageFormat, ImageSampler};
use wgpu_context::DeviceHandle;

use crate::state::{StudioState, WorldCallout};

const DARK_CLEAR_RGBA_U8: [u8; 4] = [17, 20, 25, 255];
const LIGHT_CLEAR_RGBA_U8: [u8; 4] = [243, 245, 248, 255];

/// Immutable frame snapshot synchronized from [`StudioState`] into [`CalibrViewportWidget`].
#[derive(Debug, Clone)]
pub struct ViewportSnapshot {
    /// Complete 3D CAD scene graph, camera, shading mode, section planes, and highlights.
    pub scene: CadScene,
    /// Pre-populated custom 2D viewport overlay primitives.
    pub overlay: OverlayScene,
    /// Active UI and viewport color theme.
    pub theme: ThemeMode,
    /// Document lifecycle state (controls ViewCube visibility in read-only released mode).
    pub lifecycle: LifecycleState,
    /// Optional live `Sketch2d` projected onto the viewport.
    pub active_sketch: Option<(Sketch2d, IconCullConfig)>,
    /// Optional 3D measurement probes projected onto the viewport.
    pub active_measures: Vec<(MeasureResult, MeasurePrecision)>,
    /// Optional world-space direct-edit triad anchor.
    pub world_triad_anchor: Option<[f64; 3]>,
    /// World-anchored dimension callouts projected at render time.
    pub world_callouts: Vec<WorldCallout>,
    /// World-anchored colored dimension callouts projected at render time.
    pub colored_callouts: Vec<(WorldCallout, [f32; 4])>,
    /// World-space dashed witness line segments.
    pub witness_lines: Vec<([f64; 3], [f64; 3], [f32; 4])>,
    /// Monotonic revision counter bumped on every visual change.
    pub scene_revision: u64,
}

impl ViewportSnapshot {
    /// Captures a [`ViewportSnapshot`] from `state`.
    #[must_use]
    pub fn from_state(state: &StudioState) -> Self {
        Self {
            scene: state.scene.clone(),
            overlay: state.overlay.clone(),
            theme: state.theme,
            lifecycle: state.lifecycle,
            active_sketch: state.active_sketch.clone(),
            active_measures: state.active_measures.clone(),
            world_triad_anchor: state.world_triad_anchor,
            world_callouts: state.world_callouts.clone(),
            colored_callouts: state.colored_callouts.clone(),
            witness_lines: state.witness_lines.clone(),
            scene_revision: state.scene_revision,
        }
    }
}

/// Thread-safe shared state between Dioxus reactive components and [`CalibrViewportWidget`].
#[derive(Debug)]
pub struct ViewportBridgeState {
    /// Latest synchronized [`ViewportSnapshot`].
    pub latest: ViewportSnapshot,
    /// Last painted physical pixel dimensions `(width, height)` reported by Blitz layout.
    pub last_size: (u32, u32),
    /// Whether a redraw is pending for the next paint cycle.
    pub dirty: bool,
    /// Real measured duration of the most recent viewport render in milliseconds.
    pub last_render_ms: Option<f64>,
}

/// Shared handle to [`ViewportBridgeState`].
pub type SharedViewportBridge = Arc<Mutex<ViewportBridgeState>>;

/// Creates a [`SharedViewportBridge`] initialized from `state`.
#[must_use]
pub fn new_shared_bridge(state: &StudioState) -> SharedViewportBridge {
    Arc::new(Mutex::new(ViewportBridgeState {
        latest: ViewportSnapshot::from_state(state),
        last_size: state.viewport_size,
        dirty: true,
        last_render_ms: state.last_render_ms,
    }))
}

/// Synchronizes `bridge` with the latest [`ViewportSnapshot`] from `state`.
pub fn sync_bridge(bridge: &SharedViewportBridge, state: &StudioState) {
    if let Ok(mut guard) = bridge.lock()
        && (guard.latest.scene_revision != state.scene_revision
            || guard.latest.theme != state.theme
            || guard.latest.lifecycle != state.lifecycle)
    {
        guard.latest = ViewportSnapshot::from_state(state);
        guard.dirty = true;
    }
}

/// Reads the last painted viewport dimensions `(width, height)` from `bridge`.
#[must_use]
pub fn bridge_size(bridge: &SharedViewportBridge) -> Option<(u32, u32)> {
    bridge.lock().ok().map(|guard| guard.last_size)
}

/// Reads the last measured viewport render time in milliseconds from `bridge`.
#[must_use]
pub fn bridge_render_ms(bridge: &SharedViewportBridge) -> Option<f64> {
    bridge.lock().ok().and_then(|guard| guard.last_render_ms)
}

/// Builds the combined screen-space [`OverlayScene`] for `snap` at `vp_w x vp_h`.
fn build_overlay_scene(snap: &ViewportSnapshot, vp_w: u32, vp_h: u32) -> OverlayScene {
    let mut combined = OverlayScene::new();

    if let Some((sketch, icon_cfg)) = &snap.active_sketch
        && let Ok(sk_ov) = OverlayScene::from_sketch(
            sketch,
            &snap.scene.camera,
            vp_w,
            vp_h,
            snap.theme,
            1e-9,
            icon_cfg,
        )
    {
        combined.primitives.extend(sk_ov.primitives);
    }

    for &(res, prec) in &snap.active_measures {
        let before = combined.primitives.len();
        combined.push_measure_callout(&res, prec, &snap.scene.camera, vp_w, vp_h, snap.theme);
        if res.center_distance_mm.is_some() {
            for prim in combined.primitives.iter_mut().skip(before) {
                if let OverlayPrimitive::DimensionCallout { label, .. } = prim {
                    *label = format!("Min Gap: {label}");
                }
            }
        }
    }

    if let Some(anchor) = snap.world_triad_anchor
        && let Some(px) = snap.scene.camera.project_point(anchor, vp_w, vp_h)
    {
        combined.push_triad(&snap.scene.camera, [px[0], px[1]], 44.0);
    }

    let vp_pal = ThemePalette::for_mode(snap.theme);
    for (wa, wb, col) in &snap.witness_lines {
        if let (Some(pa), Some(pb)) = (
            snap.scene.camera.project_point(*wa, vp_w, vp_h),
            snap.scene.camera.project_point(*wb, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::Line {
                start: [pa[0], pa[1]],
                end: [pb[0], pb[1]],
                color: *col,
                width: 1.0,
                dashed: true,
            });
        }
    }

    let callout_col = vp_pal.text_fg;
    for (wa, wb, wt, label) in &snap.world_callouts {
        if let (Some(pa), Some(pb), Some(pt)) = (
            snap.scene.camera.project_point(*wa, vp_w, vp_h),
            snap.scene.camera.project_point(*wb, vp_w, vp_h),
            snap.scene.camera.project_point(*wt, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::DimensionCallout {
                anchor_a: [pa[0], pa[1]],
                anchor_b: [pb[0], pb[1]],
                text_pos: [pt[0], pt[1]],
                label: label.clone(),
                color: callout_col,
            });
        }
    }

    for ((wa, wb, wt, label), col) in &snap.colored_callouts {
        if let (Some(pa), Some(pb), Some(pt)) = (
            snap.scene.camera.project_point(*wa, vp_w, vp_h),
            snap.scene.camera.project_point(*wb, vp_w, vp_h),
            snap.scene.camera.project_point(*wt, vp_w, vp_h),
        ) {
            combined.push(OverlayPrimitive::DimensionCallout {
                anchor_a: [pa[0], pa[1]],
                anchor_b: [pb[0], pb[1]],
                text_pos: [pt[0], pt[1]],
                label: label.clone(),
                color: *col,
            });
        }
    }

    combined.primitives.extend(snap.overlay.primitives.clone());
    combined
}

/// Renders `snap` into straight-alpha RGBA8 pixels (`width * height * 4` bytes) using `calibr-view`.
#[must_use]
pub fn render_snapshot_rgba8(
    snap: &ViewportSnapshot,
    width: u32,
    height: u32,
    supersample: u8,
) -> Option<Vec<u8>> {
    if width == 0 || height == 0 {
        return None;
    }
    let mut scene = snap.scene.clone();
    scene.theme = snap.theme;
    if snap.lifecycle == LifecycleState::Released && scene.show_viewcube {
        scene.show_viewcube = false;
    }
    let overlay = build_overlay_scene(snap, width, height);
    let frame = render_scene(
        &scene,
        Some(&overlay),
        &RenderConfig {
            width,
            height,
            supersample: supersample.clamp(1, 2),
        },
    )
    .ok()?;
    Some(frame.rgba)
}

/// GPU texture target registered with `anyrender_vello_gpu`'s shared `wgpu` device.
struct GpuTextureTarget {
    handle: DeviceHandle,
    width: u32,
    height: u32,
    texture: wgpu::Texture,
    resource_id: ResourceId,
    uploaded_revision: u64,
    uploaded_theme: ThemeMode,
}

impl GpuTextureTarget {
    fn create(
        handle: DeviceHandle,
        render_ctx: &mut dyn RenderContext,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        let texture = handle.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("calibr-app viewport rgba8 texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let resource_id = render_ctx
            .try_register_custom_resource(Box::new(view))
            .ok()?;
        Some(Self {
            handle,
            width,
            height,
            texture,
            resource_id,
            uploaded_revision: 0,
            uploaded_theme: ThemeMode::Dark,
        })
    }

    fn upload_rgba(&mut self, rgba: &[u8], revision: u64, theme: ThemeMode) {
        self.handle.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width.saturating_mul(4)),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.uploaded_revision = revision;
        self.uploaded_theme = theme;
    }
}

/// Custom `dioxus-native` [`Widget`] rendering `calibr-view` scenes onto GPU textures or headless CPU blobs.
pub struct CalibrViewportWidget {
    bridge: SharedViewportBridge,
    gpu_target: Option<GpuTextureTarget>,
    pending_unregister: Vec<ResourceId>,
    last_frame_revision: u64,
    last_frame_size: (u32, u32),
    last_frame_theme: ThemeMode,
    cached_blob: Option<Blob<u8>>,
}

impl CalibrViewportWidget {
    /// Creates a [`CalibrViewportWidget`] bound to `bridge`.
    #[must_use]
    pub fn new(bridge: SharedViewportBridge) -> Self {
        Self {
            bridge,
            gpu_target: None,
            pending_unregister: Vec::new(),
            last_frame_revision: 0,
            last_frame_size: (0, 0),
            last_frame_theme: ThemeMode::Dark,
            cached_blob: None,
        }
    }

    fn is_cache_valid(&self, snap: &ViewportSnapshot, width: u32, height: u32) -> bool {
        self.cached_blob.is_some()
            && self.last_frame_revision == snap.scene_revision
            && self.last_frame_size == (width, height)
            && self.last_frame_theme == snap.theme
    }

    fn render_gpu_resource(
        &mut self,
        render_ctx: &mut dyn RenderContext,
        snap: &ViewportSnapshot,
        width: u32,
        height: u32,
    ) -> Option<(ResourceId, Option<f64>)> {
        let needs_recreate = self
            .gpu_target
            .as_ref()
            .is_none_or(|t| t.width != width || t.height != height);
        if needs_recreate {
            if let Some(old) = self.gpu_target.take() {
                render_ctx.unregister_resource(old.resource_id);
            }
            let ctx_any = render_ctx.renderer_specific_context()?;
            let device_handle = ctx_any.downcast::<DeviceHandle>().ok()?;
            self.gpu_target = GpuTextureTarget::create(*device_handle, render_ctx, width, height);
        }

        let target = self.gpu_target.as_mut()?;
        let mut measured_ms = None;
        if target.uploaded_revision != snap.scene_revision || target.uploaded_theme != snap.theme {
            let t0 = Instant::now();
            let rgba = render_snapshot_rgba8(snap, width, height, 1)?;
            target.upload_rgba(&rgba, snap.scene_revision, snap.theme);
            measured_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        self.last_frame_revision = snap.scene_revision;
        self.last_frame_size = (width, height);
        self.last_frame_theme = snap.theme;
        Some((target.resource_id, measured_ms))
    }

    fn render_cpu_frame(
        &mut self,
        snap: &ViewportSnapshot,
        width: u32,
        height: u32,
    ) -> Option<(Blob<u8>, Option<f64>)> {
        if width == 0 || height == 0 {
            return None;
        }
        if self.is_cache_valid(snap, width, height) {
            return self.cached_blob.clone().map(|b| (b, None));
        }
        let t0 = Instant::now();
        let rgba = render_snapshot_rgba8(snap, width, height, 2)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let blob = Blob::from(rgba);
        self.cached_blob = Some(blob.clone());
        self.last_frame_revision = snap.scene_revision;
        self.last_frame_size = (width, height);
        self.last_frame_theme = snap.theme;
        Some((blob, Some(elapsed_ms)))
    }
}

impl Widget for CalibrViewportWidget {
    fn destroy_surfaces(&mut self) {
        self.cached_blob = None;
        if let Some(target) = self.gpu_target.take() {
            self.pending_unregister.push(target.resource_id);
        }
    }

    fn requires_redraw(&self) -> bool {
        self.bridge.lock().ok().is_some_and(|guard| {
            guard.dirty
                || guard.latest.scene_revision != self.last_frame_revision
                || guard.latest.theme != self.last_frame_theme
        })
    }

    fn paint(
        &mut self,
        render_ctx: &mut dyn RenderContext,
        _styles: &ComputedStyles,
        width: u32,
        height: u32,
        _scale: f64,
    ) -> Scene {
        for old_id in self.pending_unregister.drain(..) {
            render_ctx.unregister_resource(old_id);
        }

        let mut out = Scene::new();
        if width == 0 || height == 0 {
            return out;
        }

        let snap = match self.bridge.lock() {
            Ok(mut guard) => {
                guard.last_size = (width, height);
                guard.dirty = false;
                guard.latest.clone()
            }
            Err(_) => return out,
        };

        let bounds = Rect::new(0.0, 0.0, f64::from(width), f64::from(height));

        if let Some((resource_id, measured_ms)) =
            self.render_gpu_resource(render_ctx, &snap, width, height)
        {
            if let Some(ms) = measured_ms
                && let Ok(mut guard) = self.bridge.lock()
            {
                guard.last_render_ms = Some(ms);
            }
            out.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Paint::Resource(ImageBrush {
                    image: resource_id,
                    sampler: ImageSampler::default(),
                }),
                None,
                &bounds,
                AntiAliasing::Disabled,
            );
            return out;
        }

        if let Some((data, measured_ms)) = self.render_cpu_frame(&snap, width, height) {
            if let Some(ms) = measured_ms
                && let Ok(mut guard) = self.bridge.lock()
            {
                guard.last_render_ms = Some(ms);
            }
            let image = ImageData {
                data,
                format: ImageFormat::Rgba8,
                alpha_type: ImageAlphaType::Alpha,
                width,
                height,
            };
            let brush = ImageBrush::new(image);
            out.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Paint::Image(brush.as_ref()),
                None,
                &bounds,
                AntiAliasing::Disabled,
            );
        } else {
            let bg = match snap.theme {
                ThemeMode::Dark => DARK_CLEAR_RGBA_U8,
                ThemeMode::Light => LIGHT_CLEAR_RGBA_U8,
            };
            out.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Paint::Solid(Color::from_rgba8(bg[0], bg[1], bg[2], bg[3])),
                None,
                &bounds,
                AntiAliasing::Disabled,
            );
        }

        out
    }
}
