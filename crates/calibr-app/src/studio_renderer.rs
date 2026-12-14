//! Persistent single-document Studio UI + viewport renderer for fast video and interactive capture.

use std::io::Write;
use std::sync::Arc;

use anyrender::ImageRenderer as _;
use anyrender_vello_cpu::VelloCpuImageRenderer;
use blitz_dom::Document as _;
use blitz_traits::shell::{ColorScheme, Viewport};
use calibr::view::ThemeMode;
use calibr_axp::UiTreeSnapshot;
use dioxus_native::DioxusDocument;
use dioxus_native::DocumentConfig;
use dioxus_native::prelude::VirtualDom;

use crate::components::root::{MountedRootHandle, mount_persistent_studio_document};
use crate::components::{StudioRoot, StudioRootProps};
use crate::screenshots::{build_bundled_font_ctx, unpremultiply_rgba8};
use crate::state::{InitialStudioState, StudioState, WorkspaceMode, compute_layout};
use crate::viewport_bridge::{
    SharedViewportBridge, ViewportSnapshot, build_overlay_scene, new_shared_bridge,
    render_snapshot_rgba8_with_overlay, sync_bridge,
};

/// Screen-space synthetic pointer cursor and optional click-ripple state in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyntheticPointer {
    /// Cursor hotspot X coordinate in physical framebuffer pixels.
    pub x: f32,
    /// Cursor hotspot Y coordinate in physical framebuffer pixels.
    pub y: f32,
    /// Normalized click-ripple progress in `0.0..=1.0`, if a click animation is active.
    pub click_progress: Option<f32>,
}

/// Resolves the physical framebuffer center of `semantic_id` from a `UiTreeSnapshot`.
#[must_use]
pub fn resolve_pointer_from_ui_tree(
    tree: &UiTreeSnapshot,
    semantic_id: &str,
    click_progress: Option<f32>,
) -> Option<SyntheticPointer> {
    let elem = tree
        .elements
        .iter()
        .find(|el| el.id == semantic_id && el.visible)?;
    let [rx, ry, rw, rh] = elem.rect_physical;
    if rw <= 0 || rh <= 0 {
        return None;
    }
    let local_x = (rx - tree.window_geometry.x) as f32 + (rw as f32) * 0.5;
    let local_y = (ry - tree.window_geometry.y) as f32 + (rh as f32) * 0.5;
    Some(SyntheticPointer {
        x: local_x,
        y: local_y,
        click_progress,
    })
}

struct DomOverlayCache {
    dom_digest: [u8; 32],
    viewport_rect: [u32; 4],
    rgba_pm: Vec<u8>,
}

/// Persistent single-instance Dioxus + Blitz + Vello CPU renderer for Calibr Studio frames.
///
/// Reuses one `DioxusDocument`, one `FontContext`, one `VelloCpuImageRenderer`, one
/// `SharedViewportBridge`, and one preallocated RGBA8 base buffer across sequential frames.
pub struct PersistentStudioRenderer {
    doc: DioxusDocument,
    mounted: MountedRootHandle,
    renderer: VelloCpuImageRenderer,
    bridge: SharedViewportBridge,
    rgba: Vec<u8>,
    output_rgba: Vec<u8>,
    overlay_black_rgba: Vec<u8>,
    overlay_white_rgba: Vec<u8>,
    dom_overlay: Option<DomOverlayCache>,
    logical_width: u32,
    logical_height: u32,
    phys_width: u32,
    phys_height: u32,
    scale: f32,
    last_dom_digest: Option<[u8; 32]>,
    last_open_popover_id: Option<String>,
    last_base_digest: Option<[u8; 32]>,
    last_base_motion: Option<bool>,
    base_generation: u64,
    cached_output_key: Option<(u64, PointerCacheKey)>,
    last_pointer_dirty_rect: Option<[u32; 4]>,
    settle_count: u64,
    raster_count: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PointerCacheKey {
    x_bits: u32,
    y_bits: u32,
    click_bits: Option<u32>,
}

impl From<SyntheticPointer> for PointerCacheKey {
    fn from(ptr: SyntheticPointer) -> Self {
        Self {
            x_bits: ptr.x.to_bits(),
            y_bits: ptr.y.to_bits(),
            click_bits: ptr.click_progress.map(f32::to_bits),
        }
    }
}

impl std::fmt::Debug for PersistentStudioRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistentStudioRenderer")
            .field("logical_width", &self.logical_width)
            .field("logical_height", &self.logical_height)
            .field("phys_width", &self.phys_width)
            .field("phys_height", &self.phys_height)
            .field("scale", &self.scale)
            .field("settle_count", &self.settle_count)
            .field("raster_count", &self.raster_count)
            .finish_non_exhaustive()
    }
}

impl PersistentStudioRenderer {
    /// Builds a persistent Studio renderer at logical `(width, height)` and HiDPI `scale`.
    ///
    /// # Errors
    ///
    /// Returns an error string if dimensions or `scale` are non-positive, exceed `u16::MAX`, or
    /// `DioxusDocument` mount fails.
    pub fn new(
        initial_state: &StudioState,
        width: u32,
        height: u32,
        scale: f32,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 || !scale.is_finite() || scale <= 0.0 {
            return Err(format!(
                "studio renderer dimensions and scale must be positive, got {width}x{height}@{scale}"
            ));
        }
        let phys_width = ((width as f32) * scale).round() as u32;
        let phys_height = ((height as f32) * scale).round() as u32;
        if phys_width == 0
            || phys_height == 0
            || phys_width > u32::from(u16::MAX)
            || phys_height > u32::from(u16::MAX)
        {
            return Err(format!(
                "scaled studio renderer dimensions exceed u16::MAX, got {phys_width}x{phys_height}"
            ));
        }

        let metrics = compute_layout(initial_state, width, height);
        let mut owned = prepare_render_state(initial_state, metrics.viewport_rect);
        let bridge = new_shared_bridge(&owned);
        owned.viewport_bridge = Some(Arc::clone(&bridge));
        let (initial_dom_digest, _initial_base_digest) =
            state_render_digests(initial_state, metrics.viewport_rect);

        let vdom = VirtualDom::new_with_props(
            StudioRoot,
            StudioRootProps {
                initial_state: InitialStudioState(Arc::new(owned)),
            },
        );
        let color_scheme = match initial_state.theme {
            ThemeMode::Dark => ColorScheme::Dark,
            ThemeMode::Light => ColorScheme::Light,
        };
        let config = DocumentConfig {
            viewport: Some(Viewport::new(phys_width, phys_height, scale, color_scheme)),
            font_ctx: Some(build_bundled_font_ctx()),
            ..Default::default()
        };

        let (mut doc, mounted) = mount_persistent_studio_document(vdom, config)?;
        doc.resolve_and_settle(0.0, None);

        let pixel_bytes = (phys_width as usize)
            .checked_mul(phys_height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| "studio renderer RGBA buffer size overflow".to_string())?;

        let mut renderer = Self {
            doc,
            mounted,
            renderer: VelloCpuImageRenderer::new(phys_width, phys_height),
            bridge,
            rgba: Vec::with_capacity(pixel_bytes),
            output_rgba: Vec::with_capacity(pixel_bytes),
            overlay_black_rgba: Vec::with_capacity(pixel_bytes),
            overlay_white_rgba: Vec::with_capacity(pixel_bytes),
            dom_overlay: None,
            logical_width: width,
            logical_height: height,
            phys_width,
            phys_height,
            scale,
            last_dom_digest: Some(initial_dom_digest),
            last_open_popover_id: initial_state.open_popover_id.clone(),
            last_base_digest: None,
            last_base_motion: None,
            base_generation: 0,
            cached_output_key: None,
            last_pointer_dirty_rect: None,
            settle_count: 1,
            raster_count: 0,
        };
        renderer.sync_open_popover_layout(initial_state, metrics.viewport_rect);
        Ok(renderer)
    }

    fn element_rect_logical(&self, semantic_id: &str) -> Option<[f32; 4]> {
        let inner = self.doc.inner.borrow();
        let node_id = inner.get_element_by_id(semantic_id)?;
        let rect = inner.get_client_bounding_rect(node_id)?;
        let x = rect.x as f32;
        let y = rect.y as f32;
        let w = rect.width as f32;
        let h = rect.height as f32;
        if x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite() && w > 0.5 && h > 0.5 {
            Some([x, y, w, h])
        } else {
            None
        }
    }

    fn sync_open_popover_layout(&mut self, state: &StudioState, viewport_rect: [u32; 4]) {
        if let Some(ref pop_id) = state.open_popover_id {
            let mut rect_updated = false;
            if let Some(rect) = self.element_rect_logical(pop_id)
                && let Ok(mut guard) = state.live_dom_rects.lock()
            {
                let differs = guard.get(pop_id).is_none_or(|prev| {
                    (prev[0] - rect[0]).abs() > 0.5
                        || (prev[1] - rect[1]).abs() > 0.5
                        || (prev[2] - rect[2]).abs() > 0.5
                        || (prev[3] - rect[3]).abs() > 0.5
                });
                if differs {
                    guard.insert(pop_id.clone(), rect);
                    rect_updated = true;
                }
            }
            let portal_open = self.element_rect_physical("shell.overlay_portal").is_some();
            if !portal_open || rect_updated {
                let next_state = prepare_render_state(state, viewport_rect);
                *self.mounted.pending_state.borrow_mut() = Some(next_state);
                if let Some(waker) = self.mounted.waker.borrow().as_ref() {
                    waker.wake_by_ref();
                }
                let _ = self.doc.poll(None);
                self.doc.resolve_and_settle(0.0, None);
                self.settle_count = self.settle_count.saturating_add(1);
            }
        } else if self.last_open_popover_id.is_some()
            && self.element_rect_physical("shell.overlay_portal").is_some()
        {
            let _ = self.doc.poll(None);
            self.doc.resolve_and_settle(0.0, None);
            self.settle_count = self.settle_count.saturating_add(1);
        }
        self.last_open_popover_id = state.open_popover_id.clone();
    }

    /// Physical framebuffer dimensions `(width, height)` in pixels.
    #[must_use]
    pub const fn physical_dimensions(&self) -> (u32, u32) {
        (self.phys_width, self.phys_height)
    }

    /// Returns the laid-out physical framebuffer bounding rect `[x, y, width, height]`
    /// for `semantic_id` from the settled Blitz DOM, or `None` if absent or zero-sized.
    #[must_use]
    pub fn element_rect_physical(&self, semantic_id: &str) -> Option<[f32; 4]> {
        let inner = self.doc.inner.borrow();
        let node_id = inner.get_element_by_id(semantic_id)?;
        let rect = inner.get_client_bounding_rect(node_id)?;
        let x = rect.x as f32 * self.scale;
        let y = rect.y as f32 * self.scale;
        let w = rect.width as f32 * self.scale;
        let h = rect.height as f32 * self.scale;
        if x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite() && w > 0.5 && h > 0.5 {
            Some([x, y, w, h])
        } else {
            None
        }
    }

    /// Number of DOM settle passes executed across this renderer's lifetime.
    #[must_use]
    pub const fn settle_count(&self) -> u64 {
        self.settle_count
    }

    /// Number of `VelloCpuImageRenderer` scene rasterizations executed across this renderer's lifetime.
    #[must_use]
    pub const fn raster_count(&self) -> u64 {
        self.raster_count
    }

    /// Base RGBA8 buffer pointer address and byte capacity (for zero-reallocation checks).
    #[must_use]
    pub fn rgba_buffer_stats(&self) -> (usize, usize) {
        (self.rgba.as_ptr() as usize, self.rgba.capacity())
    }

    /// Renders `state` into straight-alpha RGBA8 pixels, caching unchanged base frames and
    /// compositing optional `pointer` onto a separate output buffer.
    ///
    /// Sets `cpu_supersample` to `1` during `motion` frames and `2` for crisp stills.
    ///
    /// # Errors
    ///
    /// Returns an error string if the shared bridge lock is poisoned.
    pub fn render_frame(
        &mut self,
        state: &StudioState,
        motion: bool,
        pointer: Option<SyntheticPointer>,
    ) -> Result<&[u8], String> {
        let metrics = compute_layout(state, self.logical_width, self.logical_height);
        let (dom_digest, base_digest) = state_render_digests(state, metrics.viewport_rect);

        let supersample = if motion { 1 } else { 2 };
        let dom_changed = self.last_dom_digest != Some(dom_digest);
        let base_changed = dom_changed
            || self.last_base_digest != Some(base_digest)
            || self.last_base_motion != Some(motion);
        let expected_bytes = (self.phys_width as usize)
            .saturating_mul(self.phys_height as usize)
            .saturating_mul(4);
        let can_use_viewport_fast_path = !dom_changed
            && base_changed
            && motion
            && self.last_base_digest.is_some()
            && self.rgba.len() == expected_bytes
            && state.workspace != WorkspaceMode::Drawing
            && self
                .dom_overlay
                .as_ref()
                .is_some_and(|ov| ov.dom_digest == dom_digest);

        if base_changed {
            let mut guard = self
                .bridge
                .lock()
                .map_err(|_| "viewport bridge lock poisoned".to_string())?;
            if guard.cpu_supersample != supersample {
                guard.cpu_supersample = supersample;
                guard.dirty = true;
            }
        }

        let mut fast_pathed = false;
        if dom_changed {
            let next_state = prepare_render_state(state, metrics.viewport_rect);
            *self.mounted.pending_state.borrow_mut() = Some(next_state);
            if let Some(waker) = self.mounted.waker.borrow().as_ref() {
                waker.wake_by_ref();
            }
            let _ = self.doc.poll(None);
            self.doc.resolve_and_settle(0.0, None);
            self.last_dom_digest = Some(dom_digest);
            self.settle_count = self.settle_count.saturating_add(1);
            self.sync_open_popover_layout(state, metrics.viewport_rect);
        } else if base_changed {
            let next_state = prepare_render_state(state, metrics.viewport_rect);
            sync_bridge(&self.bridge, &next_state);
            if can_use_viewport_fast_path && let Some(ov) = self.dom_overlay.as_ref() {
                let [_, _, vw, vh] = ov.viewport_rect;
                let snap = ViewportSnapshot::from_state(&next_state);
                let overlay_scene = build_overlay_scene(&snap, vw, vh, self.scale, true);
                if let Some(vp_rgba) =
                    render_snapshot_rgba8_with_overlay(&snap, &overlay_scene, vw, vh, 1)
                {
                    blit_subrect_with_premultiplied_overlay(
                        &mut self.rgba,
                        self.phys_width,
                        ov.viewport_rect,
                        &vp_rgba,
                        &ov.rgba_pm,
                    );
                    self.last_base_digest = Some(base_digest);
                    self.last_base_motion = Some(motion);
                    self.base_generation = self.base_generation.saturating_add(1);
                    self.cached_output_key = None;
                    self.last_pointer_dirty_rect = None;
                    fast_pathed = true;
                }
            }
        }

        if base_changed && !fast_pathed {
            let phys_w = self.phys_width;
            let phys_h = self.phys_height;
            let scale = f64::from(self.scale);
            let mut inner = self.doc.inner.borrow_mut();
            self.renderer.render_to_vec(
                |painter| {
                    blitz_paint::paint_scene(painter, &mut inner, scale, phys_w, phys_h, 0, 0);
                },
                &mut self.rgba,
            );
            drop(inner);
            unpremultiply_rgba8(&mut self.rgba);
            self.last_base_digest = Some(base_digest);
            self.last_base_motion = Some(motion);
            self.base_generation = self.base_generation.saturating_add(1);
            self.cached_output_key = None;
            self.last_pointer_dirty_rect = None;
            self.raster_count = self.raster_count.saturating_add(1);

            if state.workspace == WorkspaceMode::Drawing {
                self.dom_overlay = None;
            } else if dom_changed
                || self
                    .dom_overlay
                    .as_ref()
                    .is_none_or(|ov| ov.dom_digest != dom_digest)
            {
                self.refresh_dom_overlay(dom_digest)?;
            }
        }

        match pointer {
            None => Ok(&self.rgba),
            Some(ptr) => {
                let key = (self.base_generation, PointerCacheKey::from(ptr));
                if self.cached_output_key != Some(key) {
                    let can_patch = self
                        .cached_output_key
                        .is_some_and(|(cached_gen, _)| cached_gen == self.base_generation)
                        && self.output_rgba.len() == self.rgba.len();
                    if can_patch {
                        if let Some(prev_rect) = self.last_pointer_dirty_rect {
                            restore_rect_rgba8(
                                &mut self.output_rgba,
                                &self.rgba,
                                self.phys_width,
                                prev_rect,
                            );
                        }
                    } else {
                        self.output_rgba.resize(self.rgba.len(), 0);
                        self.output_rgba.copy_from_slice(&self.rgba);
                    }
                    self.last_pointer_dirty_rect = composite_synthetic_pointer(
                        &mut self.output_rgba,
                        self.phys_width,
                        self.phys_height,
                        self.scale,
                        ptr,
                    );
                    self.cached_output_key = Some(key);
                }
                Ok(&self.output_rgba)
            }
        }
    }

    fn refresh_dom_overlay(&mut self, dom_digest: [u8; 32]) -> Result<(), String> {
        let Some(rect_f) = self.element_rect_physical("viewport.surface") else {
            self.dom_overlay = None;
            return Ok(());
        };
        let bridge_phys = self
            .bridge
            .lock()
            .map_err(|_| "viewport bridge lock poisoned".to_string())?
            .last_phys_size;
        let vx = (rect_f[0].round().max(0.0) as u32).min(self.phys_width);
        let vy = (rect_f[1].round().max(0.0) as u32).min(self.phys_height);
        let raw_vw = if bridge_phys.0 > 0 {
            bridge_phys.0
        } else {
            rect_f[2].round().max(0.0) as u32
        };
        let raw_vh = if bridge_phys.1 > 0 {
            bridge_phys.1
        } else {
            rect_f[3].round().max(0.0) as u32
        };
        let vw = raw_vw.min(self.phys_width.saturating_sub(vx));
        let vh = raw_vh.min(self.phys_height.saturating_sub(vy));
        if vw == 0 || vh == 0 {
            self.dom_overlay = None;
            return Ok(());
        }

        let phys_w = self.phys_width;
        let phys_h = self.phys_height;
        let scale = f64::from(self.scale);

        {
            let mut guard = self
                .bridge
                .lock()
                .map_err(|_| "viewport bridge lock poisoned".to_string())?;
            guard.solid_bg_override = Some([0, 0, 0, 255]);
        }
        {
            let mut inner = self.doc.inner.borrow_mut();
            self.renderer.render_to_vec(
                |painter| {
                    blitz_paint::paint_scene(painter, &mut inner, scale, phys_w, phys_h, 0, 0);
                },
                &mut self.overlay_black_rgba,
            );
        }

        {
            let mut guard = self
                .bridge
                .lock()
                .map_err(|_| "viewport bridge lock poisoned".to_string())?;
            guard.solid_bg_override = Some([255, 255, 255, 255]);
        }
        {
            let mut inner = self.doc.inner.borrow_mut();
            self.renderer.render_to_vec(
                |painter| {
                    blitz_paint::paint_scene(painter, &mut inner, scale, phys_w, phys_h, 0, 0);
                },
                &mut self.overlay_white_rgba,
            );
        }

        {
            let mut guard = self
                .bridge
                .lock()
                .map_err(|_| "viewport bridge lock poisoned".to_string())?;
            guard.solid_bg_override = None;
        }

        let overlay_bytes = (vw as usize).saturating_mul(vh as usize).saturating_mul(4);
        let mut rgba_pm = self.dom_overlay.take().map_or_else(Vec::new, |mut ov| {
            ov.rgba_pm.clear();
            ov.rgba_pm
        });
        rgba_pm.resize(overlay_bytes, 0);
        let full_stride = (phys_w as usize).saturating_mul(4);
        let sub_stride = (vw as usize).saturating_mul(4);
        for row in 0..vh as usize {
            let full_off = (vy as usize)
                .saturating_add(row)
                .saturating_mul(full_stride)
                .saturating_add((vx as usize).saturating_mul(4));
            let sub_off = row.saturating_mul(sub_stride);
            let Some(b_row) = self.overlay_black_rgba.get(full_off..full_off + sub_stride) else {
                continue;
            };
            let Some(w_row) = self.overlay_white_rgba.get(full_off..full_off + sub_stride) else {
                continue;
            };
            let Some(dst_row) = rgba_pm.get_mut(sub_off..sub_off + sub_stride) else {
                continue;
            };
            for ((b_px, w_px), dst_px) in b_row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(w_row.as_chunks::<4>().0.iter())
                .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
            {
                let dr = w_px[0].saturating_sub(b_px[0]);
                let dg = w_px[1].saturating_sub(b_px[1]);
                let db = w_px[2].saturating_sub(b_px[2]);
                let a = ((255_u16.saturating_sub(u16::from(dr))
                    + 255_u16.saturating_sub(u16::from(dg))
                    + 255_u16.saturating_sub(u16::from(db))
                    + 1)
                    / 3)
                .min(255) as u8;
                if a == 0 {
                    *dst_px = [0, 0, 0, 0];
                } else {
                    dst_px[0] = b_px[0].min(a);
                    dst_px[1] = b_px[1].min(a);
                    dst_px[2] = b_px[2].min(a);
                    dst_px[3] = a;
                }
            }
        }

        self.dom_overlay = Some(DomOverlayCache {
            dom_digest,
            viewport_rect: [vx, vy, vw, vh],
            rgba_pm,
        });
        Ok(())
    }
}

fn prepare_render_state(state: &StudioState, viewport_rect: [u32; 4]) -> StudioState {
    let mut owned = state.clone();
    owned.automation_enabled = false;
    #[cfg(not(target_arch = "wasm32"))]
    {
        owned.axp_host = None;
        owned.viewport_bridge = None;
        owned.live_controller = None;
    }
    owned.set_viewport_size(viewport_rect[2], viewport_rect[3]);
    owned
}

struct HasherWriter<'a>(&'a mut blake3::Hasher);

impl Write for HasherWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn hash_str(h: &mut blake3::Hasher, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_f64_slice(h: &mut blake3::Hasher, vals: &[f64]) {
    for &v in vals {
        h.update(&v.to_bits().to_le_bytes());
    }
}

fn state_render_digests(state: &StudioState, viewport_rect: [u32; 4]) -> ([u8; 32], [u8; 32]) {
    let mut dom_h = blake3::Hasher::new();
    dom_h.update(&state.geometry_revision.to_le_bytes());
    dom_h.update(&viewport_rect[2].to_le_bytes());
    dom_h.update(&viewport_rect[3].to_le_bytes());
    dom_h.update(&state.dpi_scale.to_bits().to_le_bytes());
    dom_h.update(&state.ui_zoom_percent.to_le_bytes());
    if let Some(digest) = state.last_eval_digest {
        dom_h.update(&[1]);
        dom_h.update(&digest.0);
    } else {
        dom_h.update(&[0]);
    }

    let dom_flags = u16::from(state.zen_mode)
        | (u16::from(state.left_dock_open) << 1)
        | (u16::from(state.show_start_hub) << 2)
        | (u16::from(state.startup_modal) << 3)
        | (u16::from(state.dirty_close_prompt) << 4)
        | (u16::from(state.active_mode_pill_open) << 5)
        | (u16::from(state.nav_menu_open) << 6)
        | (u16::from(state.exploded_view) << 7)
        | (u16::from(state.copilot.open) << 8)
        | (u16::from(state.osnap_enabled) << 9)
        | (u16::from(state.ortho_enabled) << 10)
        | (u16::from(state.import_in_progress) << 11)
        | (u16::from(state.wal_recovery_available) << 12)
        | (u16::from(state.pending_sketch_plane_pick) << 13)
        | (u16::from(state.scene.drawing_sheet.is_some()) << 14)
        | (u16::from(state.active_sketch.is_some()) << 15);
    dom_h.update(&dom_flags.to_le_bytes());
    dom_h.update(&state.sketch_plane_offset_mm.to_bits().to_le_bytes());
    dom_h.update(&state.explode_factor.to_bits().to_le_bytes());
    if let Some(step_id) = state.explode_selected_step {
        dom_h.update(&[1]);
        dom_h.update(&(step_id as u64).to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }
    if let Some(body_id) = state.explode_draft_body_id {
        dom_h.update(&[1]);
        dom_h.update(&body_id.to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }
    hash_str(&mut dom_h, &state.explode_draft_axis);
    hash_str(&mut dom_h, &state.explode_draft_distance_text);
    dom_h.update(&(state.explode_steps.len() as u64).to_le_bytes());
    for step in &state.explode_steps {
        dom_h.update(&(step.id as u64).to_le_bytes());
        hash_str(&mut dom_h, &step.label);
        dom_h.update(&step.body_id.to_le_bytes());
        hash_f64_slice(&mut dom_h, &step.axis);
        dom_h.update(&step.distance_mm.to_bits().to_le_bytes());
    }
    dom_h.update(&(state.collapsed_bodies.len() as u64).to_le_bytes());
    for &bid in &state.collapsed_bodies {
        dom_h.update(&bid.to_le_bytes());
    }
    dom_h.update(&(state.hole_bodies.len() as u64).to_le_bytes());
    for &bid in &state.hole_bodies {
        dom_h.update(&bid.to_le_bytes());
    }
    let cam = &state.scene.camera;
    hash_f64_slice(
        &mut dom_h,
        &[cam.focal_length_mm, cam.f_stop, cam.focus_distance_mm],
    );
    dom_h.update(&[
        u8::from(state.design_study.running),
        u8::from(state.render_studio.running),
    ]);
    dom_h.update(&state.render_studio.samples_completed.to_le_bytes());
    if let Some((rw, rh, ref bytes)) = state.render_studio.last_frame_rgba {
        dom_h.update(&[1]);
        dom_h.update(&rw.to_le_bytes());
        dom_h.update(&rh.to_le_bytes());
        dom_h.update(&(bytes.len() as u64).to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }

    hash_str(&mut dom_h, &state.doc_title);
    hash_str(&mut dom_h, &state.active_config);
    hash_str(&mut dom_h, &state.fps_label);
    hash_str(&mut dom_h, &state.selection_label);
    hash_str(&mut dom_h, &state.sketch_dof_label);
    hash_str(&mut dom_h, &state.unit_label);
    hash_str(&mut dom_h, &state.drafting_command_input);
    hash_str(&mut dom_h, &state.active_layer);
    hash_str(&mut dom_h, &state.export_path);
    hash_str(&mut dom_h, &state.copilot.prompt_input);
    if let Some(ref pop_id) = state.open_popover_id {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, pop_id);
    } else {
        dom_h.update(&[0]);
    }

    let mut w = HasherWriter(&mut dom_h);
    let _ = serde_json::to_writer(&mut w, &state.theme);
    let _ = serde_json::to_writer(&mut w, &state.lifecycle);
    let _ = serde_json::to_writer(&mut w, &state.workspace);
    let _ = serde_json::to_writer(&mut w, &state.active_profile);
    let _ = serde_json::to_writer(&mut w, &state.active_tool);
    let _ = serde_json::to_writer(&mut w, &state.nav_preset);
    let _ = serde_json::to_writer(&mut w, &state.inspector);
    let _ = serde_json::to_writer(&mut w, &state.toast);
    let _ = serde_json::to_writer(&mut w, &state.command_palette);
    let _ = serde_json::to_writer(&mut w, &state.cascade_dialog);
    let _ = serde_json::to_writer(&mut w, &state.cascade_blocked_feature);
    let _ = serde_json::to_writer(&mut w, &state.rollback_index);
    let _ = serde_json::to_writer(&mut w, &state.collapsed_features);
    let _ = serde_json::to_writer(&mut w, &state.renaming_feature);
    let _ = serde_json::to_writer(&mut w, &state.hovered_feature_id);
    let _ = serde_json::to_writer(&mut w, &state.mass_summary);
    let _ = serde_json::to_writer(&mut w, &state.copilot.active_tab);
    let _ = serde_json::to_writer(&mut w, &state.copilot.popup);
    let _ = serde_json::to_writer(&mut w, &state.active_sim_collector);
    let _ = serde_json::to_writer(&mut w, &state.active_part_collector);
    let _ = serde_json::to_writer(&mut w, &state.scene.shading);
    let _ = serde_json::to_writer(&mut w, &state.scene.hdri_env);
    let _ = serde_json::to_writer(&mut w, &cam.projection);
    let _ = serde_json::to_writer(&mut w, &state.design_study);
    let _ = serde_json::to_writer(&mut w, &state.ergo);
    let _ = serde_json::to_writer(&mut w, &state.ergo.report);
    let _ = serde_json::to_writer(&mut w, &state.print_preflight);
    let _ = serde_json::to_writer(&mut w, &state.render_studio);
    let _ = serde_json::to_writer(&mut w, &state.paper_sheets);
    let _ = serde_json::to_writer(&mut w, &state.drawing_setup_tab);
    let _ = serde_json::to_writer(&mut w, &state.assembly_instance_transforms);
    let _ = serde_json::to_writer(&mut w, &state.assembly_mates);
    let _ = serde_json::to_writer(&mut w, &state.assembly_bom_kind);
    let _ = serde_json::to_writer(&mut w, &state.assembly_last_bom);
    let _ = serde_json::to_writer(&mut w, &state.assembly_last_interference);
    let sim = &state.sim_setup;
    let _ = serde_json::to_writer(&mut w, &sim.study_kind);
    let _ = serde_json::to_writer(&mut w, &sim.element_order);
    let _ = serde_json::to_writer(&mut w, &sim.plot_mode);
    let _ = serde_json::to_writer(&mut w, &sim.load_kind);
    let _ = serde_json::to_writer(&mut w, &sim.load_direction);
    let _ = serde_json::to_writer(&mut w, &sim.min_fos);
    let _ = serde_json::to_writer(&mut w, &sim.last_probe);
    let _ = serde_json::to_writer(&mut w, &sim.total_applied_load_n);
    let _ = serde_json::to_writer(&mut w, &sim.total_reaction_n);
    let _ = serde_json::to_writer(&mut w, &sim.reaction_balance_residual_n);
    let _ = serde_json::to_writer(&mut w, &sim.net_applied_moment_nm);
    let _ = serde_json::to_writer(&mut w, &sim.net_reaction_moment_nm);
    let _ = serde_json::to_writer(&mut w, &sim.moment_balance_residual_n_m);
    let _ = serde_json::to_writer(&mut w, &sim.supports);
    let _ = serde_json::to_writer(&mut w, &sim.loads);
    let _ = serde_json::to_writer(&mut w, &sim.mesh_controls);
    dom_h.update(&[u8::from(
        sim.active_tab == crate::state::SimSetupTab::Results,
    )]);
    dom_h.update(&(sim.active_support_idx as u64).to_le_bytes());
    dom_h.update(&(sim.active_load_idx as u64).to_le_bytes());
    hash_str(&mut dom_h, &sim.material_id);
    hash_str(&mut dom_h, &sim.material_name);
    hash_str(&mut dom_h, &sim.fixed_set);
    hash_str(&mut dom_h, &sim.load_set);
    hash_f64_slice(
        &mut dom_h,
        &[
            sim.youngs_modulus_mpa,
            sim.poissons_ratio,
            sim.yield_mpa,
            sim.fos_threshold,
            sim.iso_clip_min,
            sim.load_pressure_mpa,
            sim.load_torque_nm,
        ],
    );
    hash_f64_slice(&mut dom_h, &sim.load_force_n);
    dom_h.update(&[u8::from(sim.iso_clip_enabled)]);
    dom_h.update(&[
        u8::from(sim.materials_section_open),
        u8::from(sim.supports_section_open),
        u8::from(sim.loads_section_open),
    ]);
    dom_h.update(
        &sim.expanded_material_body
            .map_or(u64::MAX, |b| b.0)
            .to_le_bytes(),
    );
    dom_h.update(&sim.expanded_support_id.unwrap_or(u64::MAX).to_le_bytes());
    dom_h.update(&sim.expanded_load_id.unwrap_or(u64::MAX).to_le_bytes());
    dom_h.update(
        &sim.material_modal_target_body
            .map_or(u64::MAX, |b| b.0)
            .to_le_bytes(),
    );
    dom_h.update(&(sim.body_materials.len() as u64).to_le_bytes());
    for (bid, mat) in &sim.body_materials {
        dom_h.update(&bid.0.to_le_bytes());
        hash_str(&mut dom_h, &mat.material_id);
        hash_str(&mut dom_h, &mat.material_name);
        hash_f64_slice(
            &mut dom_h,
            &[
                mat.youngs_modulus_mpa,
                mat.poissons_ratio,
                mat.yield_strength_mpa,
                mat.density_kg_m3,
                mat.thermal_conductivity,
                mat.cte,
            ],
        );
    }
    let mat_modal = &state.material_library_modal;
    dom_h.update(&[u8::from(mat_modal.open)]);
    hash_str(&mut dom_h, &mat_modal.category);
    hash_str(&mut dom_h, &mat_modal.search);
    hash_str(&mut dom_h, &mat_modal.preview_slug);
    let dt_modal = &state.design_table_modal;
    dom_h.update(&[u8::from(dt_modal.open)]);
    hash_str(&mut dom_h, &dt_modal.new_config_name);
    dom_h.update(
        &dt_modal
            .selected_config_id
            .unwrap_or(u64::MAX)
            .to_le_bytes(),
    );

    if let Some(hud) = &state.dim_hud {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, &hud.title);
        dom_h.update(&(hud.active_idx as u64).to_le_bytes());
        for (name, draft) in &hud.fields {
            hash_str(&mut dom_h, name);
            hash_str(&mut dom_h, draft);
        }
    } else {
        dom_h.update(&[0]);
    }
    if let Some(menu) = &state.context_menu {
        dom_h.update(&[1]);
        hash_f64_slice(&mut dom_h, &[menu.x, menu.y]);
        dom_h.update(&menu.body_id.map_or(u64::MAX, |id| id.0).to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }
    if let Some(prompt) = &state.file_prompt {
        dom_h.update(&[
            1,
            u8::from(matches!(prompt.mode, crate::state::FilePromptMode::Open)),
        ]);
        hash_str(&mut dom_h, &prompt.path_input);
    } else {
        dom_h.update(&[0]);
    }
    if let Some(tut) = &state.active_tutorial {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, &tut.id);
        hash_str(&mut dom_h, &tut.title);
        dom_h.update(&(tut.steps.len() as u64).to_le_bytes());
        dom_h.update(&(tut.current_step as u64).to_le_bytes());
        if let Some(target_id) = tut
            .current_step_ref()
            .and_then(|step| step.target_semantic_id.as_deref())
        {
            dom_h.update(&[1]);
            hash_str(&mut dom_h, target_id);
        } else {
            dom_h.update(&[0]);
        }
    } else {
        dom_h.update(&[0]);
    }
    if let Some((icon, title, shortcut, desc)) = &state.tooltip {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, &format!("{icon:?}"));
        hash_str(&mut dom_h, title);
        hash_str(&mut dom_h, shortcut);
        hash_str(&mut dom_h, desc);
    } else {
        dom_h.update(&[0]);
    }
    dom_h.update(&[u8::from(state.copilot.is_running)]);
    dom_h.update(&(state.active_sheet_index as u64).to_le_bytes());
    dom_h.update(&(state.assembly_components.len() as u64).to_le_bytes());
    for comp in state.assembly_components.values() {
        dom_h.update(&comp.body_id.0.to_le_bytes());
        hash_str(&mut dom_h, &comp.name);
        hash_str(&mut dom_h, &comp.part_number);
        hash_str(&mut dom_h, &comp.material);
        hash_f64_slice(&mut dom_h, &[comp.density_kg_m3]);
        dom_h.update(&[u8::from(comp.is_fastener), u8::from(comp.is_buy_cots)]);
        if let Some(sku) = &comp.vendor_sku {
            dom_h.update(&[1]);
            hash_str(&mut dom_h, sku);
        } else {
            dom_h.update(&[0]);
        }
    }
    for sheet in &state.paper_sheets {
        if let Some(render) = &sheet.cached_render {
            dom_h.update(&[1, u8::from(render.title_block.third_angle)]);
            dom_h.update(&(render.views.len() as u64).to_le_bytes());
            hash_str(&mut dom_h, &render.sheet_size_label);
            hash_str(&mut dom_h, &render.title_block.title);
        } else {
            dom_h.update(&[0]);
        }
    }
    dom_h.update(
        &state
            .isolated_body
            .map_or(u64::MAX, |id| id.0)
            .to_le_bytes(),
    );
    if let Some(last_msg) = state.copilot.messages.last() {
        dom_h.update(&[
            1,
            u8::from(last_msg.is_user),
            u8::from(last_msg.traces_expanded),
        ]);
        hash_str(&mut dom_h, &last_msg.text);
        dom_h.update(&(last_msg.tool_traces.len() as u64).to_le_bytes());
    } else {
        dom_h.update(&[0]);
    }

    dom_h.update(&(state.features.len() as u64).to_le_bytes());
    for feat in &state.features {
        dom_h.update(&feat.id.to_le_bytes());
        hash_str(&mut dom_h, &feat.label);
        dom_h.update(&[u8::from(feat.suppressed), u8::from(feat.rolled_back)]);
    }
    dom_h.update(&(state.bodies.len() as u64).to_le_bytes());
    for body in &state.bodies {
        dom_h.update(&body.id.to_le_bytes());
        hash_str(&mut dom_h, &body.label);
        dom_h.update(&[u8::from(body.visible), u8::from(body.is_open_surface)]);
    }
    dom_h.update(&(state.params.len() as u64).to_le_bytes());
    for param in &state.params {
        hash_str(&mut dom_h, &param.name);
        hash_str(&mut dom_h, &param.expr);
        hash_str(&mut dom_h, &param.value);
        dom_h.update(&[u8::from(param.error.is_some())]);
        if let Some(err) = &param.error {
            hash_str(&mut dom_h, err);
        }
    }
    dom_h.update(&(state.copilot.messages.len() as u64).to_le_bytes());
    dom_h.update(&(state.rollback_index.unwrap_or(usize::MAX) as u64).to_le_bytes());
    if let Some(ref fid) = state.focused_semantic_id {
        dom_h.update(&[1]);
        hash_str(&mut dom_h, fid);
    } else {
        dom_h.update(&[0]);
    }
    if let (Some(anchor), Some(hover)) = (state.sketch_draw_anchor, state.sketch_hover_point) {
        dom_h.update(&[1]);
        hash_f64_slice(&mut dom_h, &anchor);
        hash_f64_slice(&mut dom_h, &hover);
    } else {
        dom_h.update(&[0]);
    }
    dom_h.update(&[u8::from(state.sketch_construction_mode)]);
    dom_h.update(
        &state
            .selected_sketch_constraint
            .map_or(u64::MAX, |id| u64::from(id.0))
            .to_le_bytes(),
    );
    dom_h.update(
        &state
            .hovered_sketch_constraint
            .map_or(u64::MAX, |id| u64::from(id.0))
            .to_le_bytes(),
    );
    if let Some(ref edit) = state.sketch_dim_edit {
        dom_h.update(&[1, u8::from(edit.driven)]);
        dom_h.update(&edit.constraint_id.0.to_le_bytes());
        hash_str(&mut dom_h, &edit.expr_text);
        hash_str(&mut dom_h, &edit.unit);
        hash_f64_slice(&mut dom_h, &edit.screen_pos);
        if let Some(ref err) = edit.error {
            dom_h.update(&[1]);
            hash_str(&mut dom_h, err);
        } else {
            dom_h.update(&[0]);
        }
    } else {
        dom_h.update(&[0]);
    }
    let dom_digest = *dom_h.finalize().as_bytes();

    // Base (viewport + DOM) digest extends `dom_digest` with viewport-only camera/scene/overlay fields.
    let mut base_h = blake3::Hasher::new();
    base_h.update(&dom_digest);
    base_h.update(&state.scene_revision.to_le_bytes());
    base_h.update(&state.sketch_revision.to_le_bytes());
    let cam = &state.scene.camera;
    hash_f64_slice(&mut base_h, &cam.eye);
    hash_f64_slice(&mut base_h, &cam.target);
    hash_f64_slice(&mut base_h, &cam.up);
    hash_f64_slice(
        &mut base_h,
        &[cam.fov_y, cam.ortho_half_height, cam.near, cam.far],
    );
    let vp_flags = u8::from(state.viewcube_hovered)
        | (u8::from(state.show_contrast_matrix) << 1)
        | (u8::from(state.show_curvature_combs) << 2)
        | (u8::from(state.active_sketch.is_some()) << 3);
    base_h.update(&[vp_flags]);
    base_h.update(&(state.active_measures.len() as u64).to_le_bytes());
    base_h.update(&(state.active_gizmo_handles.len() as u64).to_le_bytes());
    let mut bw = HasherWriter(&mut base_h);
    let _ = serde_json::to_writer(&mut bw, &state.overlay);
    if let Some(anchor) = state.sketch_draw_anchor {
        hash_f64_slice(&mut base_h, &anchor);
    }
    if let Some(hover) = state.sketch_hover_point {
        hash_f64_slice(&mut base_h, &hover);
    }

    (dom_digest, *base_h.finalize().as_bytes())
}

fn restore_rect_rgba8(dst: &mut [u8], src: &[u8], width: u32, rect: [u32; 4]) {
    let [rx, ry, rw, rh] = rect;
    if rw == 0 || rh == 0 || width == 0 {
        return;
    }
    let row_bytes = (rw as usize).saturating_mul(4);
    let stride = (width as usize).saturating_mul(4);
    for row in ry..ry.saturating_add(rh) {
        let start = (row as usize)
            .saturating_mul(stride)
            .saturating_add((rx as usize).saturating_mul(4));
        let end = start.saturating_add(row_bytes);
        if let (Some(dst_slice), Some(src_slice)) = (dst.get_mut(start..end), src.get(start..end)) {
            dst_slice.copy_from_slice(src_slice);
        }
    }
}

fn blit_subrect_with_premultiplied_overlay(
    dst: &mut [u8],
    dst_width: u32,
    rect: [u32; 4],
    vp_rgba: &[u8],
    overlay_pm: &[u8],
) {
    let [vx, vy, vw, vh] = rect;
    if vw == 0 || vh == 0 || dst_width == 0 {
        return;
    }
    let dst_stride = (dst_width as usize).saturating_mul(4);
    let sub_stride = (vw as usize).saturating_mul(4);
    for row in 0..vh as usize {
        let dst_off = (vy as usize)
            .saturating_add(row)
            .saturating_mul(dst_stride)
            .saturating_add((vx as usize).saturating_mul(4));
        let sub_off = row.saturating_mul(sub_stride);
        let Some(dst_row) = dst.get_mut(dst_off..dst_off + sub_stride) else {
            continue;
        };
        let Some(src_row) = vp_rgba.get(sub_off..sub_off + sub_stride) else {
            continue;
        };
        let Some(ov_row) = overlay_pm.get(sub_off..sub_off + sub_stride) else {
            continue;
        };
        for ((dst_px, src_px), ov_px) in dst_row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_row.as_chunks::<4>().0.iter())
            .zip(ov_row.as_chunks::<4>().0.iter())
        {
            let a = ov_px[3];
            if a == 0 {
                *dst_px = *src_px;
            } else if a == 255 {
                dst_px[0] = ov_px[0];
                dst_px[1] = ov_px[1];
                dst_px[2] = ov_px[2];
                dst_px[3] = 255;
            } else {
                let inv = 255_u16 - u16::from(a);
                dst_px[0] =
                    (u16::from(ov_px[0]) + (u16::from(src_px[0]) * inv + 127) / 255).min(255) as u8;
                dst_px[1] =
                    (u16::from(ov_px[1]) + (u16::from(src_px[1]) * inv + 127) / 255).min(255) as u8;
                dst_px[2] =
                    (u16::from(ov_px[2]) + (u16::from(src_px[2]) * inv + 127) / 255).min(255) as u8;
                dst_px[3] = 255;
            }
        }
    }
}

/// Composites an anti-aliased pointer arrow and optional expanding click-ripple onto straight
/// RGBA8 `rgba`, returning the physical dirty bounding rect `[x, y, width, height]` touched.
fn composite_synthetic_pointer(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    scale: f32,
    pointer: SyntheticPointer,
) -> Option<[u32; 4]> {
    if width == 0 || height == 0 || !pointer.x.is_finite() || !pointer.y.is_finite() {
        return None;
    }
    let s = scale.clamp(0.75, 3.0);
    let mut dirty_bounds: Option<[i32; 4]> = None;
    let mut expand_dirty = |x0: i32, y0: i32, x1: i32, y1: i32| {
        if x0 <= x1 && y0 <= y1 {
            dirty_bounds = Some(match dirty_bounds {
                None => [x0, y0, x1, y1],
                Some([bx0, by0, bx1, by1]) => [bx0.min(x0), by0.min(y0), bx1.max(x1), by1.max(y1)],
            });
        }
    };

    // 1. Two concentric high-contrast click-ripple rings + inner press-dot pulse beneath the arrow cursor.
    if let Some(progress) = pointer.click_progress
        && progress.is_finite()
    {
        let t = progress.clamp(0.0, 1.0);
        let primary_radius = (4.0 + 24.0 * ease_out_cubic(t)) * s;
        let primary_half_stroke = 1.40 * s;
        let primary_halo_half_stroke = 1.85 * s;
        let primary_alpha = ripple_alpha_envelope(t);

        let secondary = (t > 0.18)
            .then(|| {
                let t2 = ((t - 0.18) / 0.82).clamp(0.0, 1.0);
                let radius = (4.0 + 22.0 * ease_out_cubic(t2)) * s;
                let half_stroke = 1.15 * s;
                let alpha = 0.78 * ripple_alpha_envelope(t2);
                (radius, half_stroke, alpha)
            })
            .filter(|&(_, _, a)| a > 0.002);

        let press_dot = (t < 0.30)
            .then(|| {
                let dt = (t / 0.30).clamp(0.0, 1.0);
                let radius = (5.0 - 1.5 * dt) * s;
                let fade = ((dt - 0.5).max(0.0) * 2.0).clamp(0.0, 1.0);
                let alpha = 1.0 - fade * fade * (3.0 - 2.0 * fade);
                (radius, alpha)
            })
            .filter(|&(_, a)| a > 0.002);

        let mut max_reach = 0.0_f32;
        if primary_alpha > 0.002 {
            max_reach = max_reach.max(primary_radius + primary_halo_half_stroke + 0.75);
        }
        if let Some((r2, hw2, _)) = secondary {
            max_reach = max_reach.max(r2 + hw2 + 0.75);
        }
        if let Some((r_dot, _)) = press_dot {
            max_reach = max_reach.max(r_dot + 0.75);
        }

        if max_reach > 0.0 {
            let pad = max_reach + 1.5;
            let x0 = ((pointer.x - pad).floor() as i32).max(0);
            let y0 = ((pointer.y - pad).floor() as i32).max(0);
            let x1 = ((pointer.x + pad).ceil() as i32).min(width as i32 - 1);
            let y1 = ((pointer.y + pad).ceil() as i32).min(height as i32 - 1);
            expand_dirty(x0, y0, x1, y1);
            for py in y0..=y1 {
                for px in x0..=x1 {
                    let dx = (px as f32 + 0.5) - pointer.x;
                    let dy = (py as f32 + 0.5) - pointer.y;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if let Some((r_dot, a_dot)) = press_dot {
                        let cov = (r_dot + 0.65 - dist).clamp(0.0, 1.0);
                        let a = cov * a_dot;
                        if a > 0.002 {
                            blend_rgba_pixel(rgba, width, px as u32, py as u32, [2, 132, 199], a);
                        }
                        let inner_cov = (r_dot * 0.58 + 0.65 - dist).clamp(0.0, 1.0);
                        let inner_a = inner_cov * a_dot;
                        if inner_a > 0.002 {
                            blend_rgba_pixel(
                                rgba,
                                width,
                                px as u32,
                                py as u32,
                                [14, 165, 233],
                                inner_a,
                            );
                        }
                    }
                    if let Some((r2, hw2, a2)) = secondary {
                        let cov = (hw2 + 0.75 - (dist - r2).abs()).clamp(0.0, 1.0);
                        let a = cov * a2;
                        if a > 0.002 {
                            blend_rgba_pixel(rgba, width, px as u32, py as u32, [2, 132, 199], a);
                        }
                    }
                    if primary_alpha > 0.002 {
                        let delta = (dist - primary_radius).abs();
                        let halo_cov = (primary_halo_half_stroke + 0.75 - delta).clamp(0.0, 1.0);
                        let halo_a = halo_cov * primary_alpha * 0.45;
                        if halo_a > 0.002 {
                            blend_rgba_pixel(
                                rgba,
                                width,
                                px as u32,
                                py as u32,
                                [7, 89, 133],
                                halo_a,
                            );
                        }
                        let cov = (primary_half_stroke + 0.75 - delta).clamp(0.0, 1.0);
                        let a = cov * primary_alpha;
                        if a > 0.002 {
                            blend_rgba_pixel(rgba, width, px as u32, py as u32, [14, 165, 233], a);
                        }
                    }
                }
            }
        }
    }

    // 2. Anti-aliased CAD pointer arrow polygon with dark outline and drop shadow.
    const ARROW_VERTS: [[f32; 2]; 7] = [
        [0.0, 0.0],
        [0.0, 16.5],
        [4.2, 12.6],
        [6.8, 18.5],
        [9.2, 17.4],
        [6.6, 11.6],
        [11.6, 11.4],
    ];
    let verts = ARROW_VERTS.map(|[vx, vy]| [pointer.x + vx * s, pointer.y + vy * s]);
    let min_x = ((pointer.x - 3.0 * s).floor() as i32).max(0);
    let min_y = ((pointer.y - 3.0 * s).floor() as i32).max(0);
    let max_x = ((pointer.x + 14.5 * s).ceil() as i32).min(width as i32 - 1);
    let max_y = ((pointer.y + 21.5 * s).ceil() as i32).min(height as i32 - 1);
    expand_dirty(min_x, min_y, max_x, max_y);

    let outline_w = 1.25 * s;
    for py in min_y..=max_y {
        for px in min_x..=max_x {
            let p = [px as f32 + 0.5, py as f32 + 0.5];
            let shadow_d = sd_polygon([p[0] - 1.2 * s, p[1] - 1.5 * s], &verts);
            let shadow_cov = (outline_w + 0.9 - shadow_d).clamp(0.0, 1.0);
            if shadow_cov > 0.002 {
                blend_rgba_pixel(
                    rgba,
                    width,
                    px as u32,
                    py as u32,
                    [0, 0, 0],
                    shadow_cov * 0.28,
                );
            }

            let d = sd_polygon(p, &verts);
            let outline_cov = (outline_w + 0.65 - d).clamp(0.0, 1.0);
            if outline_cov > 0.002 {
                blend_rgba_pixel(rgba, width, px as u32, py as u32, [15, 23, 42], outline_cov);
            }
            let fill_cov = (0.65 - d).clamp(0.0, 1.0);
            if fill_cov > 0.002 {
                blend_rgba_pixel(rgba, width, px as u32, py as u32, [255, 255, 255], fill_cov);
            }
        }
    }

    dirty_bounds.map(|[x0, y0, x1, y1]| {
        [
            x0 as u32,
            y0 as u32,
            (x1 - x0 + 1) as u32,
            (y1 - y0 + 1) as u32,
        ]
    })
}

fn ease_out_cubic(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    1.0 - (1.0 - u).powi(3)
}

fn ripple_alpha_envelope(phase: f32) -> f32 {
    let t = phase.clamp(0.0, 1.0);
    if t <= 0.65 {
        1.0
    } else {
        let fade = ((t - 0.65) / 0.35).clamp(0.0, 1.0);
        1.0 - fade * fade * (3.0 - 2.0 * fade)
    }
}

fn sd_polygon(p: [f32; 2], verts: &[[f32; 2]; 7]) -> f32 {
    let mut min_d2 = f32::INFINITY;
    let mut inside = false;
    let n = verts.len();
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        let e = [b[0] - a[0], b[1] - a[1]];
        let w = [p[0] - a[0], p[1] - a[1]];
        let denom = e[0] * e[0] + e[1] * e[1];
        let t = if denom > 1e-8 {
            ((w[0] * e[0] + w[1] * e[1]) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let proj = [w[0] - e[0] * t, w[1] - e[1] * t];
        min_d2 = min_d2.min(proj[0] * proj[0] + proj[1] * proj[1]);

        let cond_y = (a[1] > p[1]) != (b[1] > p[1]);
        if cond_y {
            let x_cross = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_cross {
                inside = !inside;
            }
        }
    }
    let d = min_d2.sqrt();
    if inside { -d } else { d }
}

#[inline]
fn blend_rgba_pixel(rgba: &mut [u8], width: u32, px: u32, py: u32, rgb: [u8; 3], alpha: f32) {
    let Some(idx) = (py as usize)
        .checked_mul(width as usize)
        .and_then(|row| row.checked_add(px as usize))
        .and_then(|p| p.checked_mul(4))
    else {
        return;
    };
    let Some(dst) = rgba.get_mut(idx..idx + 4) else {
        return;
    };
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    dst[0] = (f32::from(rgb[0]) * a + f32::from(dst[0]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[1] = (f32::from(rgb[1]) * a + f32::from(dst[1]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[2] = (f32::from(rgb[2]) * a + f32::from(dst[2]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    dst[3] = (255.0 * a + f32::from(dst[3]) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
}

#[cfg(test)]
mod tests {
    use calibr::view::ThemeMode;
    use calibr_axp::{UiElementRect, UiTreeSnapshot, WindowGeometry};

    use super::*;

    fn has_non_black(rgba: &[u8]) -> bool {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
    }

    #[test]
    fn persistent_studio_renderer_caches_unchanged_reuses_buffer_and_composites_pointer()
    -> Result<(), String> {
        let mut state = StudioState::blank();
        state.doc_title = "bracket.calibr".to_string();
        let mut renderer = PersistentStudioRenderer::new(&state, 480, 320, 1.0)?;

        let frame0 = renderer.render_frame(&state, true, None)?.to_vec();
        assert_eq!(frame0.len(), 480 * 320 * 4);
        assert!(has_non_black(&frame0));
        let (addr0, cap0) = renderer.rgba_buffer_stats();
        let settles_after_0 = renderer.settle_count();
        let rasters_after_0 = renderer.raster_count();
        assert_eq!(settles_after_0, 1);
        assert_eq!(rasters_after_0, 1);

        // Identical state + motion + no pointer hits cached base frame cleanly.
        let frame_cached = renderer.render_frame(&state, true, None)?;
        assert_eq!(frame_cached, frame0.as_slice());
        assert_eq!(renderer.settle_count(), settles_after_0);
        assert_eq!(renderer.raster_count(), rasters_after_0);

        // Synthetic pointer + click ripple composites without re-settling or re-rasterizing DOM.
        let ptr = SyntheticPointer {
            x: 120.0,
            y: 90.0,
            click_progress: Some(0.4),
        };
        let frame_ptr = renderer.render_frame(&state, true, Some(ptr))?.to_vec();
        assert_ne!(frame_ptr, frame0);
        assert_eq!(renderer.settle_count(), settles_after_0);
        assert_eq!(renderer.raster_count(), rasters_after_0);

        // Removing pointer still returns the untouched cached base frame.
        let frame_after_ptr = renderer.render_frame(&state, true, None)?;
        assert_eq!(frame_after_ptr, frame0.as_slice());
        assert_eq!(renderer.settle_count(), settles_after_0);
        assert_eq!(renderer.raster_count(), rasters_after_0);

        // Switching `motion` from true -> false updates supersample and re-rasterizes without DOM settle.
        let frame_still = renderer.render_frame(&state, false, None)?.to_vec();
        assert_eq!(frame_still.len(), 480 * 320 * 4);
        assert_eq!(renderer.settle_count(), settles_after_0);
        assert_eq!(renderer.raster_count(), rasters_after_0 + 1);
        assert_eq!(renderer.rgba_buffer_stats(), (addr0, cap0));

        // Mutating StudioState re-settles once and produces distinct pixels with zero buffer reallocation.
        state.theme = ThemeMode::Light;
        state.doc_title = "housing.calibr".to_string();
        state.scene_revision = state.scene_revision.saturating_add(1);
        let frame_light = renderer.render_frame(&state, false, None)?.to_vec();
        assert!(has_non_black(&frame_light));
        assert_ne!(frame_light, frame_still);
        assert_eq!(renderer.settle_count(), settles_after_0 + 1);
        assert_eq!(renderer.raster_count(), rasters_after_0 + 2);
        assert_eq!(renderer.rgba_buffer_stats(), (addr0, cap0));
        Ok(())
    }

    #[test]
    fn resolve_pointer_from_ui_tree_computes_visible_element_center() {
        let tree = UiTreeSnapshot {
            window_geometry: WindowGeometry {
                x: 100,
                y: 50,
                w: 1280,
                h: 720,
                scale: 1.0,
            },
            safe_open_center: [640, 360],
            elements: vec![
                UiElementRect {
                    id: "tool.hidden".to_string(),
                    role: "button".to_string(),
                    enabled: false,
                    visible: false,
                    rect_physical: [200, 100, 40, 20],
                },
                UiElementRect {
                    id: "tool.extrude".to_string(),
                    role: "button".to_string(),
                    enabled: true,
                    visible: true,
                    rect_physical: [220, 130, 60, 30],
                },
            ],
        };

        assert!(resolve_pointer_from_ui_tree(&tree, "tool.hidden", None).is_none());
        assert!(resolve_pointer_from_ui_tree(&tree, "tool.missing", None).is_none());
        assert_eq!(
            resolve_pointer_from_ui_tree(&tree, "tool.extrude", Some(0.25)),
            Some(SyntheticPointer {
                x: 150.0,
                y: 95.0,
                click_progress: Some(0.25),
            })
        );
    }

    #[test]
    fn element_rect_physical_resolves_distinct_topbar_controls_and_scales_hidpi()
    -> Result<(), String> {
        let mut state = StudioState::blank();
        let _ = state.new_document_tab();

        let renderer_1x = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
        assert_eq!(renderer_1x.physical_dimensions(), (1280, 720));
        let sw_1x = renderer_1x
            .element_rect_physical("topbar.workspace-switcher")
            .ok_or_else(|| "missing topbar.workspace-switcher at 1280x720@1.0".to_owned())?;
        let tab0_1x = renderer_1x
            .element_rect_physical("topbar.doc-tab.0")
            .ok_or_else(|| "missing topbar.doc-tab.0 at 1280x720@1.0".to_owned())?;
        let tab1_1x = renderer_1x
            .element_rect_physical("topbar.doc-tab.1")
            .ok_or_else(|| "missing topbar.doc-tab.1 at 1280x720@1.0".to_owned())?;
        assert!(renderer_1x.element_rect_physical("left.tree").is_none());

        let expected_1x = crate::screenshots::inspect_rendered_dom_rects(
            &state,
            1280,
            720,
            1.0,
            &[
                "topbar.workspace-switcher",
                "topbar.doc-tab.0",
                "topbar.doc-tab.1",
            ],
        )
        .map_err(|err| err.to_string())?;
        let actual_sw_1x = expected_1x
            .get("topbar.workspace-switcher")
            .ok_or_else(|| "missing inspect rect for topbar.workspace-switcher".to_owned())?;
        for (i, (&got, &exp)) in sw_1x.iter().zip(actual_sw_1x.iter()).enumerate() {
            assert!(
                (got - exp).abs() <= 0.5,
                "element_rect_physical mismatch at index {i}: {sw_1x:?} vs {actual_sw_1x:?}"
            );
        }
        assert!(
            sw_1x[0] + sw_1x[2] <= tab0_1x[0] + 1.0,
            "expected workspace-switcher ({sw_1x:?}) left of doc-tab.0 ({tab0_1x:?})"
        );
        assert!(
            tab0_1x[0] + tab0_1x[2] <= tab1_1x[0] + 1.0,
            "expected doc-tab.0 ({tab0_1x:?}) left of doc-tab.1 ({tab1_1x:?})"
        );

        let renderer_2x = PersistentStudioRenderer::new(&state, 1280, 720, 2.0)?;
        assert_eq!(renderer_2x.physical_dimensions(), (2560, 1440));
        let sw_2x = renderer_2x
            .element_rect_physical("topbar.workspace-switcher")
            .ok_or_else(|| "missing topbar.workspace-switcher at 2560x1440@2.0".to_owned())?;
        let tab0_2x = renderer_2x
            .element_rect_physical("topbar.doc-tab.0")
            .ok_or_else(|| "missing topbar.doc-tab.0 at 2560x1440@2.0".to_owned())?;
        for (i, (&got_2x, &got_1x)) in sw_2x.iter().zip(sw_1x.iter()).enumerate() {
            assert!(
                (got_2x - got_1x * 2.0).abs() <= 1.0,
                "expected 2x physical scaling at index {i}: 1x={sw_1x:?}, 2x={sw_2x:?}"
            );
        }
        assert!(
            sw_2x[0] + sw_2x[2] <= tab0_2x[0] + 2.0,
            "expected 2x workspace-switcher ({sw_2x:?}) left of doc-tab.0 ({tab0_2x:?})"
        );
        Ok(())
    }

    #[test]
    fn top_bar_sections_and_sketch_ribbon_do_not_clip_at_1024x768_and_2560x1440()
    -> Result<(), String> {
        let mut state = StudioState::blank();
        state.doc_title = "mounting_bracket.calibr".to_string();

        for (w, h, scale, expected_phys) in [
            (1024_u32, 768_u32, 1.0_f32, (1024_u32, 768_u32)),
            (1280_u32, 720_u32, 1.0_f32, (1280_u32, 720_u32)),
            (1280_u32, 720_u32, 2.0_f32, (2560_u32, 1440_u32)),
        ] {
            let renderer = PersistentStudioRenderer::new(&state, w, h, scale)?;
            assert_eq!(renderer.physical_dimensions(), expected_phys);

            let switcher = renderer
                .element_rect_physical("topbar.workspace-switcher")
                .ok_or_else(|| format!("missing topbar.workspace-switcher at {w}x{h}@{scale}"))?;
            let tabs = renderer
                .element_rect_physical("topbar.doc-tabs")
                .ok_or_else(|| format!("missing topbar.doc-tabs at {w}x{h}@{scale}"))?;
            let tab_new = renderer
                .element_rect_physical("topbar.doc-new")
                .ok_or_else(|| format!("missing topbar.doc-new at {w}x{h}@{scale}"))?;
            let home = renderer
                .element_rect_physical("topbar.home")
                .ok_or_else(|| format!("missing topbar.home at {w}x{h}@{scale}"))?;
            let create_sketch = renderer
                .element_rect_physical("tool.create-sketch")
                .ok_or_else(|| format!("missing tool.create-sketch at {w}x{h}@{scale}"))?;

            assert!(
                switcher[0] + switcher[2] <= tabs[0] + 1.0,
                "{w}x{h}@{scale}: workspace-switcher ({switcher:?}) overlaps doc-tabs ({tabs:?})"
            );
            assert!(
                tabs[0] + tabs[2] <= home[0] + 1.0,
                "{w}x{h}@{scale}: doc-tabs ({tabs:?}) overlaps topbar.home ({home:?})"
            );
            assert!(
                tab_new[0] + tab_new[2] <= home[0] + 1.0,
                "{w}x{h}@{scale}: doc-new ({tab_new:?}) overlaps topbar.home ({home:?})"
            );
            assert!(
                create_sketch[0] >= 0.0 && create_sketch[2] > 0.0,
                "{w}x{h}@{scale}: invalid tool.create-sketch rect {create_sketch:?}"
            );
        }

        // Contextual Sketch ribbon must fit with zero right-edge clipping at 1024x768@1.0 and 2560x1440@2.0.
        let mut sketch_state = StudioState::blank();
        sketch_state.enter_sketch_session();
        sketch_state
            .sketch_start_with_offset(Some("xy"), None, None)
            .map_err(|e| e.to_string())?;
        for (w, h, scale) in [(1024_u32, 768_u32, 1.0_f32), (1280_u32, 720_u32, 2.0_f32)] {
            let renderer = PersistentStudioRenderer::new(&sketch_state, w, h, scale)?;
            let phys_w = (w as f32) * scale;
            for id in [
                "tool.finish-sketch",
                "tool.cancel-sketch",
                "tool.line",
                "tool.dimension",
                "tool.region",
            ] {
                let rect = renderer
                    .element_rect_physical(id)
                    .ok_or_else(|| format!("missing {id} in sketch ribbon at {w}x{h}@{scale}"))?;
                assert!(
                    rect[0] >= 0.0 && rect[0] + rect[2] <= phys_w + 1.0,
                    "{w}x{h}@{scale}: sketch tool '{id}' clipped edge ({rect:?}, phys_w={phys_w})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn inspector_and_toolbar_semantic_ids_resolve_physical_rects() -> Result<(), String> {
        use crate::state::FeatureBuilderKind;

        // 1. FeatureBuilder semantic IDs: feature.primary, feature.merge, feature.apply, feature.close.
        let mut fb_state = StudioState::default();
        fb_state.open_feature_builder(FeatureBuilderKind::Extrude);
        let fb_renderer = PersistentStudioRenderer::new(&fb_state, 1280, 720, 1.0)?;
        for id in [
            "feature.primary",
            "feature.merge",
            "feature.symmetric",
            "feature.apply",
            "feature.close",
        ] {
            assert!(
                fb_renderer.element_rect_physical(id).is_some(),
                "missing FeatureBuilder semantic element '{id}'"
            );
        }

        // 2. SimSetup semantic IDs + Sim toolbar tool.fea.
        let mut sim_state = StudioState::default();
        sim_state.set_workspace(WorkspaceMode::Sim);
        sim_state.open_sim_setup_inspector();
        let mut sim_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 1.0)?;
        for id in [
            "tool.fea",
            "sim.tab.setup",
            "sim.tab.results",
            "sim.study_kind",
            "sim.material",
            "sim.order.tet4",
            "sim.order.tet10",
            "sim.fixed_set",
            "sim.load_set",
            "sim.load_kind",
            "sim.load_direction",
            "sim.force_fz",
            "sim.mesh",
            "sim.run_study",
        ] {
            assert!(
                sim_renderer.element_rect_physical(id).is_some(),
                "missing SimSetup Setup-tab semantic element '{id}'"
            );
        }
        sim_state.sim_setup.active_tab = crate::state::SimSetupTab::Results;
        let _ = sim_renderer.render_frame(&sim_state, false, None)?;
        for id in [
            "sim.mesh",
            "sim.run_study",
            "sim.plot.von_mises",
            "sim.plot.displacement",
            "sim.plot.fos",
            "sim.iso_clip",
            "sim.probe",
        ] {
            assert!(
                sim_renderer.element_rect_physical(id).is_some(),
                "missing SimSetup Results-tab semantic element '{id}'"
            );
        }

        // 3. Drawing toolbar tool.base-view.
        let mut draw_state = StudioState::default();
        draw_state.set_workspace(WorkspaceMode::Drawing);
        let draw_renderer = PersistentStudioRenderer::new(&draw_state, 1280, 720, 1.0)?;
        assert!(
            draw_renderer
                .element_rect_physical("tool.base-view")
                .is_some(),
            "missing Drawing toolbar semantic element 'tool.base-view'"
        );
        Ok(())
    }

    #[test]
    fn dirty_rect_pointer_compositing_is_bit_exact_across_sequential_moves() -> Result<(), String> {
        let state = StudioState::blank();
        for scale in [1.0_f32, 2.0_f32] {
            let mut renderer = PersistentStudioRenderer::new(&state, 480, 320, scale)?;
            let (phys_w, phys_h) = renderer.physical_dimensions();
            let base = renderer.render_frame(&state, true, None)?.to_vec();
            let rasters0 = renderer.raster_count();
            let settles0 = renderer.settle_count();

            let sequence = [
                SyntheticPointer {
                    x: 120.0 * scale,
                    y: 90.0 * scale,
                    click_progress: None,
                },
                SyntheticPointer {
                    x: 2.0,
                    y: 2.0,
                    click_progress: Some(0.15),
                },
                SyntheticPointer {
                    x: 240.0 * scale,
                    y: 160.0 * scale,
                    click_progress: Some(0.85),
                },
                SyntheticPointer {
                    x: -100.0,
                    y: -100.0,
                    click_progress: None,
                },
                SyntheticPointer {
                    x: (phys_w as f32) - 4.0,
                    y: (phys_h as f32) - 5.0,
                    click_progress: Some(0.45),
                },
            ];

            for ptr in sequence {
                let got = renderer.render_frame(&state, true, Some(ptr))?;
                let mut expected = base.clone();
                let _ = composite_synthetic_pointer(&mut expected, phys_w, phys_h, scale, ptr);
                assert_eq!(
                    got,
                    expected.as_slice(),
                    "dirty-rect pointer compositing differed from full copy at scale={scale} ptr={ptr:?}"
                );
                assert_eq!(renderer.raster_count(), rasters0);
                assert_eq!(renderer.settle_count(), settles0);
            }
        }
        Ok(())
    }

    #[test]
    fn click_ripple_covers_two_ring_bounds_and_fades_after_hold() -> Result<(), String> {
        let w = 200u32;
        let h = 200u32;
        let cx = 100.0_f32;
        let cy = 100.0_f32;
        let base = vec![0u8; (w * h * 4) as usize];

        let mut at_065 = base.clone();
        let rect_065 = composite_synthetic_pointer(
            &mut at_065,
            w,
            h,
            1.0,
            SyntheticPointer {
                x: cx,
                y: cy,
                click_progress: Some(0.65),
            },
        )
        .ok_or_else(|| "expected dirty rect at t=0.65".to_owned())?;
        assert!(
            rect_065[2] >= 56 && rect_065[3] >= 56,
            "dirty rect must cover full two-ring ripple bounds, got {rect_065:?}"
        );

        let mut at_015 = base.clone();
        let _ = composite_synthetic_pointer(
            &mut at_015,
            w,
            h,
            1.0,
            SyntheticPointer {
                x: cx,
                y: cy,
                click_progress: Some(0.15),
            },
        );
        // Inner press dot at (-3, -3) away from arrow body must be lit during 0.0..0.30.
        let dot_off = (97 * w as usize + 97) * 4;
        assert!(
            at_015[dot_off + 2] > 0,
            "expected press-dot pixel at t=0.15"
        );

        let mut at_055 = base.clone();
        let _ = composite_synthetic_pointer(
            &mut at_055,
            w,
            h,
            1.0,
            SyntheticPointer {
                x: cx,
                y: cy,
                click_progress: Some(0.55),
            },
        );
        // Secondary trailing ring (t2=(0.55-0.18)/0.82≈0.45, radius≈22px) and primary (radius≈26px)
        // both contribute to the left of the arrow at y=100.
        let sec_r = (4.0 + 22.0 * ease_out_cubic((0.55 - 0.18) / 0.82)).round() as usize;
        let pri_r = (4.0 + 24.0 * ease_out_cubic(0.55)).round() as usize;
        let sec_off = (100 * w as usize + (100 - sec_r)) * 4;
        let pri_off = (100 * w as usize + (100 - pri_r)) * 4;
        assert!(at_055[sec_off + 2] > 0, "expected secondary ring pixel");
        assert!(at_055[pri_off + 2] > 0, "expected primary ring pixel");

        let mut at_100 = base.clone();
        let _ = composite_synthetic_pointer(
            &mut at_100,
            w,
            h,
            1.0,
            SyntheticPointer {
                x: cx,
                y: cy,
                click_progress: Some(1.0),
            },
        );
        let mut arrow_only = base;
        let _ = composite_synthetic_pointer(
            &mut arrow_only,
            w,
            h,
            1.0,
            SyntheticPointer {
                x: cx,
                y: cy,
                click_progress: None,
            },
        );
        assert_eq!(at_100, arrow_only, "ripple must fade to zero by t=1.0");
        Ok(())
    }

    #[test]
    fn viewport_rect_only_camera_motion_keeps_raster_count_and_preserves_dom_hud()
    -> Result<(), String> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
        let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;

        let frame0 = renderer.render_frame(&state, true, None)?.to_vec();
        let rasters0 = renderer.raster_count();
        let settles0 = renderer.settle_count();
        assert_eq!(rasters0, 1);

        let hud_fit = renderer
            .element_rect_physical("hud.fit")
            .ok_or_else(|| "missing hud.fit element rect".to_owned())?;

        // Orbit camera during motion=true: hits viewport-rect-only fast path without Blitz paint_scene.
        state.orbit_by(35.0, 20.0);
        let frame1 = renderer.render_frame(&state, true, None)?.to_vec();
        assert_eq!(renderer.raster_count(), rasters0);
        assert_eq!(renderer.settle_count(), settles0);
        assert_ne!(frame1, frame0, "3D viewport pixels should update on orbit");

        // Compare against a fresh full Blitz rasterization of the same orbited state.
        let mut ref_renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
        let ref_frame = ref_renderer.render_frame(&state, true, None)?.to_vec();
        let x0 = (hud_fit[0].ceil() as usize).saturating_add(1);
        let y0 = (hud_fit[1].ceil() as usize).saturating_add(1);
        let x1 = ((hud_fit[0] + hud_fit[2]).floor() as usize).saturating_sub(1);
        let y1 = ((hud_fit[1] + hud_fit[3]).floor() as usize).saturating_sub(1);
        assert!(x1 > x0 && y1 > y0, "invalid hud.fit interior bounds");

        let mut max_diff = 0u8;
        for y in y0..y1 {
            for x in x0..x1 {
                let off = (y * 1280 + x) * 4;
                for c in 0..3 {
                    let diff = frame1[off + c].abs_diff(ref_frame[off + c]);
                    max_diff = max_diff.max(diff);
                }
            }
        }
        assert!(
            max_diff <= 2,
            "floating hud.fit pixels diverged from full render by {max_diff} (> 2)"
        );

        // Settled frame (motion=false) runs full supersample=2 render as before.
        let _settled = renderer.render_frame(&state, false, None)?;
        assert_eq!(renderer.raster_count(), rasters0 + 1);
        Ok(())
    }

    #[test]
    fn sim_setup_mesh_and_run_buttons_do_not_clip_at_1440p_2x_and_drawing_hides_3d_hud()
    -> Result<(), String> {
        let mut sim_state = StudioState::default();
        sim_state.set_workspace(WorkspaceMode::Sim);
        sim_state.open_sim_setup_inspector();
        sim_state
            .sim_set_fixed_support(Some("X-min"), None)
            .map_err(|e| format!("sim_set_fixed_support failed: {e}"))?;
        sim_state
            .sim_set_load(Some([0.0, 0.0, -1000.0]), Some("X-max"), None)
            .map_err(|e| format!("sim_set_load failed: {e}"))?;
        sim_state
            .sim_generate_mesh()
            .map_err(|e| format!("sim_generate_mesh failed: {e}"))?;
        sim_state
            .run_live_fea()
            .map_err(|e| format!("run_live_fea failed: {e}"))?;
        let mut sim_renderer = PersistentStudioRenderer::new(&sim_state, 2560, 1440, 2.0)?;
        let (_, sim_phys_h) = sim_renderer.physical_dimensions();
        for id in [
            "sim.mesh",
            "sim.run_study",
            "sim.plot.von_mises",
            "sim.plot.displacement",
            "sim.reactions_f",
        ] {
            let rect = sim_renderer
                .element_rect_physical(id)
                .ok_or_else(|| format!("missing '{id}' on Results tab at 2560x1440@2.0x"))?;
            assert!(
                rect[1] >= 0.0 && rect[1] + rect[3] <= (sim_phys_h as f32) - 56.0,
                "'{id}' clipped vertically at 2560x1440@2.0x (phys_h={sim_phys_h}): {rect:?}"
            );
        }
        sim_state.sim_setup.active_tab = crate::state::SimSetupTab::Setup;
        let _ = sim_renderer.render_frame(&sim_state, false, None)?;
        for id in ["sim.study_kind", "sim.mesh", "sim.run_study"] {
            let rect = sim_renderer
                .element_rect_physical(id)
                .ok_or_else(|| format!("missing '{id}' on Setup tab at 2560x1440@2.0x"))?;
            assert!(
                rect[1] >= 0.0 && rect[1] + rect[3] <= (sim_phys_h as f32) - 56.0,
                "'{id}' clipped vertically on Setup tab at 2560x1440@2.0x: {rect:?}"
            );
        }

        // Also verify sticky footer (`sim.mesh` & `sim.run_study`) and active Results readouts stay pinned and unclipped at 1440p physical (`1280x720@2.0x`).
        sim_state.sim_setup.active_tab = crate::state::SimSetupTab::Results;
        let mut sim_1440p_renderer = PersistentStudioRenderer::new(&sim_state, 1280, 720, 2.0)?;
        for id in [
            "sim.mesh",
            "sim.run_study",
            "sim.plot.von_mises",
            "sim.plot.displacement",
            "sim.reactions_f",
        ] {
            let rect = sim_1440p_renderer
                .element_rect_physical(id)
                .ok_or_else(|| format!("missing '{id}' on Results tab at 1280x720@2.0x"))?;
            assert!(
                rect[1] >= 0.0 && rect[1] + rect[3] <= 1440.0 - 56.0,
                "'{id}' clipped vertically on Results tab at 1440p@2.0x: {rect:?}"
            );
        }
        sim_state.sim_setup.active_tab = crate::state::SimSetupTab::Setup;
        let _ = sim_1440p_renderer.render_frame(&sim_state, false, None)?;
        for id in ["sim.study_kind", "sim.mesh", "sim.run_study"] {
            let rect = sim_1440p_renderer
                .element_rect_physical(id)
                .ok_or_else(|| format!("missing '{id}' on Setup tab at 1280x720@2.0x"))?;
            assert!(
                rect[1] >= 0.0 && rect[1] + rect[3] <= 1440.0 - 56.0,
                "'{id}' clipped vertically on Setup tab at 1440p@2.0x: {rect:?}"
            );
        }

        let mut draw_state = StudioState::default();
        draw_state.set_workspace(WorkspaceMode::Drawing);
        let draw_renderer = PersistentStudioRenderer::new(&draw_state, 1280, 720, 1.0)?;
        for hud_id in ["hud.shading", "hud.projection", "hud.fit", "hud.iso"] {
            assert!(
                draw_renderer.element_rect_physical(hud_id).is_none(),
                "3D HUD '{hud_id}' leaked into empty Drawing workspace"
            );
        }
        assert!(
            draw_renderer
                .element_rect_physical("drawing.empty_prompt")
                .is_some(),
            "missing 'drawing.empty_prompt' in empty Drawing workspace"
        );

        let mut datum_state = StudioState::blank();
        datum_state.enter_sketch_session();
        let datum_renderer = PersistentStudioRenderer::new(&datum_state, 1280, 720, 1.0)?;
        for sem_id in [
            "sketch.pick_plane.xy",
            "sketch.pick_plane.xz",
            "sketch.pick_plane.yz",
            "sketch.pick_plane.offset",
            "sketch.pick_plane.cancel",
            "tool.sketch-pick-prompt",
            "tool.cancel-sketch",
        ] {
            assert!(
                datum_renderer.element_rect_physical(sem_id).is_some(),
                "missing datum-plane picker element '{sem_id}'"
            );
        }
        for hidden_id in [
            "tool.finish-sketch",
            "tool.line",
            "tool.rect",
            "tool.region",
        ] {
            assert!(
                datum_renderer.element_rect_physical(hidden_id).is_none(),
                "gated sketch ribbon must hide '{hidden_id}' while pending_sketch_plane_pick is true"
            );
        }
        datum_state
            .sketch_start_with_offset(Some("xy"), None, None)
            .map_err(|e| e.to_string())?;
        let active_sketch_renderer = PersistentStudioRenderer::new(&datum_state, 1280, 720, 1.0)?;
        for active_id in [
            "tool.finish-sketch",
            "tool.cancel-sketch",
            "tool.line",
            "tool.region",
        ] {
            assert!(
                active_sketch_renderer
                    .element_rect_physical(active_id)
                    .is_some(),
                "expected '{active_id}' after SketchStart"
            );
        }
        Ok(())
    }

    #[test]
    fn state_render_digests_invalidates_dom_on_sim_sketch_and_drawing_changes() -> Result<(), String>
    {
        use crate::state::{SimCollectorTarget, SimStudyKind};
        use calibr::sim::ElementOrder;

        let mut state = StudioState::default();
        state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
        let vp = [0, 0, 1280, 720];

        let d0 = state_render_digests(&state, vp).0;

        state.active_sim_collector = Some(SimCollectorTarget::Fixed);
        let d_collector = state_render_digests(&state, vp).0;
        assert_ne!(
            d0, d_collector,
            "active_sim_collector must invalidate dom_h"
        );

        state.pending_sketch_plane_pick = true;
        let d_pick = state_render_digests(&state, vp).0;
        assert_ne!(
            d_collector, d_pick,
            "pending_sketch_plane_pick must invalidate dom_h"
        );

        state.sketch_plane_offset_mm = 15.0;
        let d_offset = state_render_digests(&state, vp).0;
        assert_ne!(
            d_pick, d_offset,
            "sketch_plane_offset_mm must invalidate dom_h"
        );

        state.sim_setup.element_order = ElementOrder::Tet10Curved;
        let d_order = state_render_digests(&state, vp).0;
        assert_ne!(
            d_offset, d_order,
            "sim_setup.element_order must invalidate dom_h"
        );

        state.sim_setup.study_kind = SimStudyKind::Modal;
        let d_study = state_render_digests(&state, vp).0;
        assert_ne!(
            d_order, d_study,
            "sim_setup.study_kind must invalidate dom_h"
        );

        state.sim_setup.fixed_set = "X-min".to_owned();
        let d_fixed = state_render_digests(&state, vp).0;
        assert_ne!(
            d_study, d_fixed,
            "sim_setup.fixed_set must invalidate dom_h"
        );

        let _ = state
            .rebuild_drawing_sheet(false, true, true)
            .map_err(|e| e.to_string())?;
        let d_sheet = state_render_digests(&state, vp).0;
        assert_ne!(
            d_fixed, d_sheet,
            "scene.drawing_sheet must invalidate dom_h"
        );

        state.open_popover_id = Some("topbar.workspace-switcher".to_owned());
        let d_pop = state_render_digests(&state, vp).0;
        assert_ne!(d_sheet, d_pop, "open_popover_id must invalidate dom_h");
        Ok(())
    }

    #[test]
    fn state_render_digests_invalidates_dom_on_hud_explode_tree_and_panel_states()
    -> Result<(), String> {
        use crate::render_studio::RenderQualityPreset;
        use crate::state::ExplodeStepEntry;
        use crate::study::StudyMethodKind;
        use calibr::view::{HdriEnvironment, ProjectionMode, ShadingMode};
        use calibr_ergo::PostureMode;

        let mut state = StudioState::default();
        state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
        let vp = [0, 0, 1280, 720];

        let d0 = state_render_digests(&state, vp);
        assert_eq!(
            d0,
            state_render_digests(&state, vp),
            "digest must be deterministic"
        );
        let mut prev = d0.0;

        state.scene.shading = ShadingMode::Wireframe;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "scene.shading must invalidate dom_h");
        prev = d;

        state.scene.camera.projection = ProjectionMode::Orthographic;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "camera.projection must invalidate dom_h");
        prev = d;

        state.explode_factor = 0.45;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "explode_factor must invalidate dom_h");
        prev = d;

        state.explode_steps.push(ExplodeStepEntry {
            id: 1,
            label: "Block".to_owned(),
            body_id: 1,
            axis: [1.0, 0.0, 0.0],
            distance_mm: 40.0,
        });
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "explode_steps must invalidate dom_h");
        prev = d;

        state.explode_selected_step = Some(1);
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "explode_selected_step must invalidate dom_h");
        prev = d;

        state.explode_draft_body_id = Some(1);
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "explode_draft_body_id must invalidate dom_h");
        prev = d;

        state.explode_draft_axis = "+Y".to_owned();
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "explode_draft_axis must invalidate dom_h");
        prev = d;

        state.explode_draft_distance_text = "75 mm".to_owned();
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "explode_draft_distance_text must invalidate dom_h");
        prev = d;

        state.collapsed_bodies.insert(1);
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "collapsed_bodies must invalidate dom_h");
        prev = d;

        state.hole_bodies.insert(1);
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "hole_bodies must invalidate dom_h");
        prev = d;

        state.render_studio.preset = RenderQualityPreset::Production;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "render_studio must invalidate dom_h");
        prev = d;

        state.scene.hdri_env = HdriEnvironment::OvercastOutdoor;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "scene.hdri_env must invalidate dom_h");
        prev = d;

        state.scene.camera.focal_length_mm = 85.0;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "camera.focal_length_mm must invalidate dom_h");
        prev = d;

        state.scene.camera.f_stop = 2.8;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "camera.f_stop must invalidate dom_h");
        prev = d;

        state.scene.camera.focus_distance_mm = 240.0;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "camera.focus_distance_mm must invalidate dom_h");
        prev = d;

        state.design_study.method = StudyMethodKind::Nsga2;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "design_study must invalidate dom_h");
        prev = d;

        state.ergo.posture = PostureMode::Seated;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "ergo must invalidate dom_h");
        prev = d;

        state.recompute_ergonomics();
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "ergo.report must invalidate dom_h");
        prev = d;

        state.print_preflight.config.max_overhang_deg = 30.0;
        let d = state_render_digests(&state, vp).0;
        assert_ne!(prev, d, "print_preflight must invalidate dom_h");
        let _ = prev;
        Ok(())
    }

    #[test]
    fn tool_setup_inspector_exposes_semantic_ids_for_all_controls() -> Result<(), String> {
        use crate::state::ToolSetupKind;

        let mut state = StudioState::default();
        state.open_tool_setup(ToolSetupKind::AddBox);
        let box_renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
        for id in [
            "tool_setup.primary",
            "tool_setup.secondary",
            "tool_setup.tertiary",
            "tool_setup.apply",
            "tool_setup.cancel",
        ] {
            assert!(
                box_renderer.element_rect_physical(id).is_some(),
                "expected '{id}' for AddBox ToolSetup"
            );
        }

        state.open_tool_setup(ToolSetupKind::LinearPattern);
        let pattern_renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
        for id in [
            "tool_setup.primary",
            "tool_setup.secondary",
            "tool_setup.axis.x",
            "tool_setup.axis.y",
            "tool_setup.axis.z",
            "tool_setup.apply",
            "tool_setup.cancel",
        ] {
            assert!(
                pattern_renderer.element_rect_physical(id).is_some(),
                "expected '{id}' for LinearPattern ToolSetup"
            );
        }

        state.open_tool_setup(ToolSetupKind::Boolean);
        let bool_renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
        for id in [
            "tool_setup.mode.union",
            "tool_setup.mode.cut",
            "tool_setup.mode.intersect",
            "tool_setup.apply",
            "tool_setup.cancel",
        ] {
            assert!(
                bool_renderer.element_rect_physical(id).is_some(),
                "expected '{id}' for Boolean ToolSetup"
            );
        }
        Ok(())
    }

    #[test]
    fn drawing_insert_base_view_and_datum_picker_rects_are_centered_without_translate_offset()
    -> Result<(), String> {
        let mut draw_state = StudioState::default();
        draw_state.set_workspace(WorkspaceMode::Drawing);
        let draw_vp = compute_layout(&draw_state, 1280, 720).viewport_rect;
        let vp_cx = draw_vp[0] as f32 + (draw_vp[2] as f32) * 0.5;
        let draw_renderer = PersistentStudioRenderer::new(&draw_state, 1280, 720, 1.0)?;
        let empty_prompt = draw_renderer
            .element_rect_physical("drawing.empty_prompt")
            .ok_or_else(|| "missing drawing.empty_prompt".to_owned())?;
        let empty_cx = empty_prompt[0] + empty_prompt[2] * 0.5;
        assert!(
            empty_prompt[0] < vp_cx && empty_prompt[0] + empty_prompt[2] > vp_cx,
            "drawing.empty_prompt {empty_prompt:?} must span viewport center x={vp_cx}"
        );
        assert!(
            (empty_cx - vp_cx).abs() < 4.0,
            "drawing.empty_prompt center {empty_cx} diverged from viewport center {vp_cx}"
        );

        let mut datum_state = StudioState::blank();
        datum_state.enter_sketch_session();
        let datum_vp = compute_layout(&datum_state, 1280, 720).viewport_rect;
        let datum_vp_cx = datum_vp[0] as f32 + (datum_vp[2] as f32) * 0.5;
        let datum_renderer = PersistentStudioRenderer::new(&datum_state, 1280, 720, 1.0)?;
        let xy_rect = datum_renderer
            .element_rect_physical("sketch.pick_plane.xy")
            .ok_or_else(|| "missing sketch.pick_plane.xy".to_owned())?;
        let cancel_rect = datum_renderer
            .element_rect_physical("sketch.pick_plane.cancel")
            .ok_or_else(|| "missing sketch.pick_plane.cancel".to_owned())?;
        assert!(
            xy_rect[0] < datum_vp_cx && cancel_rect[0] + cancel_rect[2] > datum_vp_cx,
            "datum-picker-bar buttons xy={xy_rect:?} cancel={cancel_rect:?} must span viewport center x={datum_vp_cx}"
        );
        Ok(())
    }

    #[test]
    fn open_popover_id_syncs_workspace_switcher_and_searchable_sim_material_dropdowns()
    -> Result<(), String> {
        let mut state = StudioState::default();
        let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
        assert!(
            renderer.element_rect_physical("workspace.sim").is_none(),
            "workspace.sim option must be closed initially"
        );

        state.open_popover_id = Some("topbar.workspace-switcher".to_owned());
        let _ = renderer.render_frame(&state, false, None)?;
        let portal_rect = renderer
            .element_rect_physical("shell.overlay_portal")
            .ok_or_else(|| "missing shell.overlay_portal when popover open".to_owned())?;
        assert!(portal_rect[2] > 100.0 && portal_rect[3] > 100.0);
        let trigger_rect = renderer
            .element_rect_physical("topbar.workspace-switcher")
            .ok_or_else(|| "missing topbar.workspace-switcher".to_owned())?;
        let sim_opt_rect = renderer
            .element_rect_physical("workspace.sim")
            .ok_or_else(|| "missing workspace.sim option when popover open".to_owned())?;
        let draw_opt_rect = renderer
            .element_rect_physical("workspace.drawing")
            .ok_or_else(|| "missing workspace.drawing option when popover open".to_owned())?;
        assert!(
            sim_opt_rect[1] > trigger_rect[1] + trigger_rect[3]
                && (sim_opt_rect[0] - trigger_rect[0]).abs() < 24.0,
            "workspace.sim {sim_opt_rect:?} should anchor below trigger {trigger_rect:?}"
        );
        assert!(draw_opt_rect[1] > draw_opt_rect[3]);

        state.set_workspace(WorkspaceMode::Sim);
        assert!(
            state.open_popover_id.is_none(),
            "set_workspace must clear open_popover_id"
        );
        state.open_sim_setup_inspector();
        state.material_library_modal.open = true;
        state.material_library_modal.category = "all".to_owned();
        state.material_library_modal.search.clear();
        state.material_library_modal.preview_slug = state.sim_setup.material_id.clone();
        let _ = renderer.render_frame(&state, false, None)?;
        let mat_trigger = renderer
            .element_rect_physical("sim.material")
            .ok_or_else(|| "missing sim.material trigger".to_owned())?;
        let search_rect = renderer
            .element_rect_physical("sim.material.search")
            .ok_or_else(|| "missing sim.material.search input".to_owned())?;
        let al_rect = renderer
            .element_rect_physical("sim.mat.al_6061_t6")
            .ok_or_else(|| "missing sim.mat.al_6061_t6 row".to_owned())?;
        let apply_rect = renderer
            .element_rect_physical("sim.material.apply")
            .ok_or_else(|| "missing sim.material.apply button".to_owned())?;
        assert!(
            mat_trigger[2] > 0.0
                && search_rect[2] > 0.0
                && al_rect[2] > 0.0
                && apply_rect[2] > 0.0
                && apply_rect[1] > al_rect[1],
            "material modal rects must be positive and non-clipped: trigger={mat_trigger:?} search={search_rect:?} al={al_rect:?} apply={apply_rect:?}"
        );

        state.dismiss_overlays();
        assert!(
            !state.material_library_modal.open,
            "dismiss_overlays must close material_library_modal"
        );
        let _ = renderer.render_frame(&state, false, None)?;
        assert!(
            renderer
                .element_rect_physical("sim.material.apply")
                .is_none(),
            "material modal must unmount after dismiss_overlays"
        );
        Ok(())
    }

    #[test]
    fn status_bar_affordance_classes_hide_timeline_when_tree_open_and_topbar_shows_fea()
    -> Result<(), String> {
        use crate::state::FeatureTreeRow;

        fn collect_dom_summary(renderer: &PersistentStudioRenderer) -> (bool, bool, bool, String) {
            let inner = renderer.doc.inner.borrow();
            let mut has_status_chip = false;
            let mut has_status_readout = false;
            let mut has_timeline_chip = false;
            let mut full_text = String::new();
            inner.visit(|_id, node| {
                if let Some(el) = node.element_data() {
                    if let Some(cls) = el.attr(blitz_dom::local_name!("class")) {
                        for tok in cls.split_whitespace() {
                            if tok == "status-chip" {
                                has_status_chip = true;
                            } else if tok == "status-readout" {
                                has_status_readout = true;
                            } else if tok == "timeline-chip" {
                                has_timeline_chip = true;
                            }
                        }
                    }
                } else if let Some(txt) = node.text_data() {
                    full_text.push_str(&txt.content);
                    full_text.push(' ');
                }
            });
            (
                has_status_chip,
                has_status_readout,
                has_timeline_chip,
                full_text,
            )
        }

        let mut state = StudioState {
            left_dock_open: true,
            fps_label: "1166.6 ms".to_owned(),
            last_render_ms: Some(1166.6),
            open_popover_id: Some("topbar.workspace-switcher".to_owned()),
            ..StudioState::default()
        };
        state.features.push(FeatureTreeRow {
            id: 1,
            body_id: Some(1),
            icon: crate::components::icons::CadIcon::Extrude,
            label: "Extrude Base".to_owned(),
            suppressed: false,
            rolled_back: false,
            has_error: false,
            is_selected: false,
        });

        let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
        for sem_id in [
            "status.osnap",
            "status.ortho",
            "status.nav-preset",
            "status.ui-zoom",
        ] {
            assert!(
                renderer.element_rect_physical(sem_id).is_some(),
                "missing status semantic id '{sem_id}'"
            );
        }

        let (has_chip, has_readout, has_timeline, text) = collect_dom_summary(&renderer);
        assert!(
            !has_chip,
            "status bar must not render bordered .status-chip"
        );
        assert!(
            has_readout,
            "status bar must render borderless .status-readout spans"
        );
        assert!(
            !has_timeline,
            "redundant .timeline-chip strip must hide when left Feature Tree is open"
        );
        assert!(
            !text.contains("1166.6 ms"),
            "conflicting raw frame timer must not render in status bar"
        );
        assert!(
            !text.contains("FEA/CFD"),
            "TopBar workspace switcher must not advertise unimplemented CFD"
        );
        assert!(
            text.contains("FEA") && text.contains('▾'),
            "TopBar must show FEA and status pickers must include ▾ chevron"
        );

        state.left_dock_open = false;
        let _ = renderer.render_frame(&state, false, None)?;
        let (_chip2, _readout2, has_timeline_closed, _text2) = collect_dom_summary(&renderer);
        assert!(
            !has_timeline_closed,
            "status bar must not render .timeline-chip even when left Feature Tree is collapsed"
        );
        Ok(())
    }

    #[test]
    fn g0d4_global_control_sweep_removes_mode_chips_and_wires_virtual_primitives()
    -> Result<(), String> {
        use crate::state::{BodyTreeRow, InspectorPanel, ParamRow, StudioState};

        let component_sources = [
            ("inspector.rs", include_str!("components/inspector.rs")),
            ("viewport.rs", include_str!("components/viewport.rs")),
            (
                "design_study_panel.rs",
                include_str!("components/design_study_panel.rs"),
            ),
            ("ergo_panel.rs", include_str!("components/ergo_panel.rs")),
            (
                "render_studio_panel.rs",
                include_str!("components/render_studio_panel.rs"),
            ),
            ("assistant.rs", include_str!("components/assistant.rs")),
            ("sidebar.rs", include_str!("components/sidebar.rs")),
        ];
        for (name, src) in component_sources {
            assert!(
                !src.contains("mode-chip"),
                "{name} must not contain legacy .mode-chip controls"
            );
        }

        fn dom_has_classes(renderer: &PersistentStudioRenderer) -> (bool, bool, bool, bool, bool) {
            let inner = renderer.doc.inner.borrow();
            let mut has_mode_chip = false;
            let mut has_vtree = false;
            let mut has_vgrid = false;
            let mut has_slider = false;
            let mut has_popover = false;
            inner.visit(|_id, node| {
                if let Some(el) = node.element_data()
                    && let Some(cls) = el.attr(blitz_dom::local_name!("class"))
                {
                    for tok in cls.split_whitespace() {
                        match tok {
                            "mode-chip" => has_mode_chip = true,
                            "virtual-tree" => has_vtree = true,
                            "virtual-grid" => has_vgrid = true,
                            "numeric-slider" => has_slider = true,
                            "popover-select-trigger" => has_popover = true,
                            _ => {}
                        }
                    }
                }
            });
            (has_mode_chip, has_vtree, has_vgrid, has_slider, has_popover)
        }

        let mut state = StudioState {
            left_dock_open: true,
            inspector: InspectorPanel::ExplodedView,
            ..StudioState::default()
        };
        state.bodies.push(BodyTreeRow {
            id: 1,
            label: "Bracket".to_owned(),
            visible: true,
            is_open_surface: false,
            color_hex: [180, 190, 200],
        });
        state.params.push(ParamRow {
            name: "width".to_owned(),
            expr: "40.0 mm".to_owned(),
            value: "40.0 mm".to_owned(),
            error: None,
        });

        let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
        let (has_mode_chip, has_vtree, has_vgrid, has_slider, has_popover) =
            dom_has_classes(&renderer);
        assert!(!has_mode_chip, "rendered DOM must not contain .mode-chip");
        assert!(has_vtree, "sidebar Bodies must render VirtualTree");
        assert!(has_vgrid, "sidebar Parameters must render VirtualDataGrid");
        assert!(has_slider, "ExplodedView must render NumericSlider");
        assert!(
            has_popover,
            "HUD/StatusBar/ExplodedView must render PopoverSelect"
        );
        for sem_id in [
            "hud.shading",
            "status.nav-preset",
            "status.ui-zoom",
            "sidebar.bodies.tree",
            "sidebar.params.grid",
            "explode.factor",
            "explode.part",
            "explode.distance",
        ] {
            assert!(
                renderer.element_rect_physical(sem_id).is_some(),
                "missing semantic id '{sem_id}'"
            );
        }

        for panel in [
            InspectorPanel::DesignStudy,
            InspectorPanel::Ergonomics,
            InspectorPanel::PrintPreflight,
            InspectorPanel::RenderStudio,
            InspectorPanel::CamSetup,
            InspectorPanel::MotionSetup,
        ] {
            state.inspector = panel;
            let _ = renderer.render_frame(&state, false, None)?;
            let (mc, _, _, _, _) = dom_has_classes(&renderer);
            assert!(!mc, "inspector panel must not render .mode-chip");
        }

        state.design_table_modal.open = true;
        let _ = renderer.render_frame(&state, false, None)?;
        let (mc_dt, _, vgrid_dt, _, _) = dom_has_classes(&renderer);
        assert!(!mc_dt, "design_table modal must not render .mode-chip");
        assert!(vgrid_dt, "design_table modal must render VirtualDataGrid");
        assert!(
            renderer
                .element_rect_physical("design_table.modal")
                .is_some(),
            "missing semantic id 'design_table.modal'"
        );
        assert!(
            renderer
                .element_rect_physical("design_table.grid")
                .is_some(),
            "missing semantic id 'design_table.grid'"
        );
        state.dismiss_overlays();
        assert!(
            !state.design_table_modal.open,
            "dismiss_overlays must close design_table_modal"
        );
        Ok(())
    }

    #[test]
    fn sim_setup_multi_item_ui_digest_patch_and_equilibrium_coverage() -> Result<(), String> {
        use crate::state::{SimMeshControlItem, SimTargetRegion, WorkspaceMode};
        use calibr_axp::StudioAction;

        fn collect_sim_dom_text_and_mode_chip(
            renderer: &PersistentStudioRenderer,
        ) -> (bool, String) {
            let inner = renderer.doc.inner.borrow();
            let mut has_mode_chip = false;
            let mut text = String::new();
            inner.visit(|_id, node| {
                if let Some(el) = node.element_data() {
                    if let Some(cls) = el.attr(blitz_dom::local_name!("class"))
                        && cls.split_whitespace().any(|t| t == "mode-chip")
                    {
                        has_mode_chip = true;
                    }
                } else if let Some(t) = node.text_data() {
                    text.push_str(&t.content);
                    text.push(' ');
                }
            });
            (has_mode_chip, text)
        }

        let mut state = StudioState::default();
        state.set_workspace(WorkspaceMode::Sim);
        state.open_sim_setup_inspector();
        let vp = compute_layout(&state, 1600, 1200).viewport_rect;
        let mut prev_dom_h = state_render_digests(&state, vp).0;

        let add_support_fixed: StudioAction = serde_json::from_value(serde_json::json!({
            "action": "sim_add_support",
            "kind": "fixed",
            "face_set": "X-min"
        }))
        .map_err(|e| format!("parse SimAddSupport fixed: {e}"))?;
        let res_sup_0 = state
            .dispatch_human_action(&add_support_fixed)
            .map_err(|e| format!("SimAddSupport fixed error: {e}"))?;
        assert!(
            res_sup_0.ok,
            "SimAddSupport fixed failed: {}",
            res_sup_0.summary
        );
        let add_support_empty: StudioAction = serde_json::from_value(serde_json::json!({
            "action": "sim_add_support",
            "kind": "roller"
        }))
        .map_err(|e| format!("parse SimAddSupport roller: {e}"))?;
        let res_sup_1 = state
            .dispatch_human_action(&add_support_empty)
            .map_err(|e| format!("SimAddSupport roller error: {e}"))?;
        assert!(
            res_sup_1.ok,
            "SimAddSupport roller failed: {}",
            res_sup_1.summary
        );
        assert_eq!(state.sim_setup.supports.len(), 2);
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(prev_dom_h, dom_h, "adding support must invalidate dom_h");
        prev_dom_h = dom_h;

        let add_load_force: StudioAction = serde_json::from_value(serde_json::json!({
            "action": "sim_add_load",
            "kind": "distributed_force",
            "face_set": "Z-max",
            "force_n": [0.0, 0.0, -500.0]
        }))
        .map_err(|e| format!("parse SimAddLoad force: {e}"))?;
        let res_load_0 = state
            .dispatch_human_action(&add_load_force)
            .map_err(|e| format!("SimAddLoad force error: {e}"))?;
        assert!(
            res_load_0.ok,
            "SimAddLoad force failed: {}",
            res_load_0.summary
        );
        let add_load_empty: StudioAction = serde_json::from_value(serde_json::json!({
            "action": "sim_add_load",
            "kind": "pressure",
            "pressure_mpa": 2.5
        }))
        .map_err(|e| format!("parse SimAddLoad pressure: {e}"))?;
        let res_load_1 = state
            .dispatch_human_action(&add_load_empty)
            .map_err(|e| format!("SimAddLoad pressure error: {e}"))?;
        assert!(
            res_load_1.ok,
            "SimAddLoad pressure failed: {}",
            res_load_1.summary
        );
        assert_eq!(state.sim_setup.loads.len(), 2);
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(prev_dom_h, dom_h, "adding load must invalidate dom_h");
        prev_dom_h = dom_h;

        state.sim_setup.active_support_idx = 0;
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "active_support_idx change must invalidate dom_h"
        );
        prev_dom_h = dom_h;

        state.sim_setup.active_load_idx = 0;
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "active_load_idx change must invalidate dom_h"
        );
        prev_dom_h = dom_h;

        state.sim_setup.mesh_controls.push(SimMeshControlItem {
            id: 7,
            name: "Control 1".to_owned(),
            enabled: true,
            target: SimTargetRegion::CircularPatch {
                face: "Z-max".to_owned(),
                center_mm: [10.0, 0.0, 5.0],
                diameter_mm: 10.0,
            },
            target_edge_mm: 2.0,
            growth_rate: 1.35,
            radius_mm: None,
        });
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "mesh_controls change must invalidate dom_h"
        );
        prev_dom_h = dom_h;

        state.sim_setup.total_applied_load_n = Some([0.0, 0.0, -500.0]);
        state.sim_setup.total_reaction_n = Some([0.0, 0.0, 500.0]);
        state.sim_setup.reaction_balance_residual_n = Some(1.0e-5);
        state.sim_setup.net_applied_moment_nm = Some([0.0, 12.5, 0.0]);
        state.sim_setup.net_reaction_moment_nm = Some([0.0, -12.5, 0.0]);
        state.sim_setup.moment_balance_residual_n_m = Some(2.0e-6);
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "equilibrium moment readout change must invalidate dom_h"
        );

        let mut renderer = PersistentStudioRenderer::new(&state, 1600, 1200, 1.0)?;
        for sem_id in [
            "sim.tab.setup",
            "sim.tab.results",
            "sim.materials.toggle",
            "sim.material",
            "sim.supports.toggle",
            "sim.support.add",
            "sim.support.item.0",
            "sim.support.item.1",
            "sim.support.toggle.0",
            "sim.loads.toggle",
            "sim.load.add",
            "sim.load.item.0",
            "sim.load.item.1",
            "sim.load.toggle.0",
            "sim.load_kind",
            "sim.load_target_kind",
            "sim.load_set",
            "sim.load_direction",
            "sim.force_fz",
            "sim.mesh_controls.count",
            "sim.mesh",
            "sim.run_study",
        ] {
            assert!(
                renderer.element_rect_physical(sem_id).is_some(),
                "missing SimSetup Setup-tab semantic id '{sem_id}'"
            );
        }
        assert!(
            renderer.element_rect_physical("sim.support.kind").is_none(),
            "inactive support form must auto-collapse while a load row is expanded"
        );
        assert!(
            renderer.element_rect_physical("sim.fixed_set").is_none(),
            "inactive support collector must auto-collapse while a load row is expanded"
        );

        let sel_sup_0: StudioAction = serde_json::from_value(serde_json::json!({
            "action": "sim_select_support",
            "index": 0
        }))
        .map_err(|e| format!("parse SimSelectSupport: {e}"))?;
        let res_sel_sup = state
            .dispatch_human_action(&sel_sup_0)
            .map_err(|e| format!("SimSelectSupport error: {e}"))?;
        assert!(res_sel_sup.ok);
        let _ = renderer.render_frame(&state, false, None)?;
        assert!(
            renderer.element_rect_physical("sim.support.kind").is_some()
                && renderer.element_rect_physical("sim.fixed_set").is_some(),
            "selecting support must expand support form and collector"
        );
        assert!(
            renderer.element_rect_physical("sim.load_kind").is_none()
                && renderer.element_rect_physical("sim.load_set").is_none(),
            "selecting support must auto-collapse inactive load form"
        );

        let (has_mc_setup, _) = collect_sim_dom_text_and_mode_chip(&renderer);
        assert!(
            !has_mc_setup,
            "SimSetup Setup tab must not render .mode-chip"
        );

        state.sim_setup.active_tab = crate::state::SimSetupTab::Results;
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "SimSetup active_tab switch must invalidate dom_h"
        );
        let _ = renderer.render_frame(&state, false, None)?;
        for sem_id in [
            "sim.mesh",
            "sim.run_study",
            "sim.plot.von_mises",
            "sim.plot.displacement",
            "sim.plot.fos",
            "sim.iso_clip",
            "sim.probe",
            "sim.reactions_f",
        ] {
            assert!(
                renderer.element_rect_physical(sem_id).is_some(),
                "missing SimSetup Results-tab semantic id '{sem_id}'"
            );
        }

        let (has_mc_results, text_results) = collect_sim_dom_text_and_mode_chip(&renderer);
        assert!(
            !has_mc_results,
            "SimSetup Results tab must not render .mode-chip"
        );
        assert!(
            text_results.contains("ΣM (N·m)") && text_results.contains("||ΣM_app+ΣM_react||"),
            "SimSetup inspector must display moment equilibrium readouts; got: {text_results}"
        );

        state.sim_setup.active_tab = crate::state::SimSetupTab::Setup;
        let sel_load_0: StudioAction = serde_json::from_value(serde_json::json!({
            "action": "sim_select_load",
            "index": 0
        }))
        .map_err(|e| format!("parse SimSelectLoad: {e}"))?;
        let res_sel_ld = state
            .dispatch_human_action(&sel_load_0)
            .map_err(|e| format!("SimSelectLoad error: {e}"))?;
        assert!(res_sel_ld.ok);
        state.sim_setup.loads[0].target = SimTargetRegion::CircularPatch {
            face: "Z-max".to_owned(),
            center_mm: [12.0, 4.0, 10.0],
            diameter_mm: 10.0,
        };
        state.sim_setup.reconcile_legacy_sync();
        let _ = renderer.render_frame(&state, false, None)?;
        let (has_mc_patch, text_patch) = collect_sim_dom_text_and_mode_chip(&renderer);
        assert!(
            !has_mc_patch,
            "CircularPatch editor must not render .mode-chip"
        );
        assert!(
            text_patch.contains("Patch ØD") && text_patch.contains("Center X"),
            "CircularPatch mode must render Patch ØD and Center X inputs; got: {text_patch}"
        );
        assert!(
            renderer.element_rect_physical("sim.load_set").is_some(),
            "sim.load_set collector must remain visible for CircularPatch host face"
        );
        Ok(())
    }

    #[test]
    fn sim_setup_collapsible_layer_tree_and_per_body_materials() -> Result<(), String> {
        use crate::state::SimBodyMaterial;
        use calibr::model::{BodyId, CstDocument};
        use calibr_axp::StudioAction;

        fn collect_dom_text(renderer: &PersistentStudioRenderer) -> String {
            let inner = renderer.doc.inner.borrow();
            let mut text = String::new();
            inner.visit(|_id, node| {
                if let Some(t) = node.text_data() {
                    text.push_str(&t.content);
                    text.push(' ');
                }
            });
            text
        }

        // 1. Single-body study still renders `MATERIALS (1)` as a collapsible layer tree.
        let mut single_state = StudioState::default();
        single_state.set_workspace(WorkspaceMode::Sim);
        single_state.open_sim_setup_inspector();
        let mut renderer = PersistentStudioRenderer::new(&single_state, 1600, 1200, 1.0)?;
        for sem_id in [
            "sim.materials.toggle",
            "sim.material.row.1",
            "sim.material.expand.1",
            "sim.material",
        ] {
            assert!(
                renderer.element_rect_physical(sem_id).is_some(),
                "single-body SimSetup must render layer tree id '{sem_id}'"
            );
        }
        let text_single = collect_dom_text(&renderer);
        assert!(
            text_single.contains("Materials (1)"),
            "single-body header must read Materials (1); got: {text_single}"
        );
        assert!(
            !text_single.contains("68.9 GPa"),
            "collapsed body material row must hide E/ν/σy telemetry until chevron expanded"
        );

        let vp = compute_layout(&single_state, 1600, 1200).viewport_rect;
        let h_before_expand = state_render_digests(&single_state, vp).0;
        single_state.sim_setup.expanded_material_body = Some(BodyId(1));
        let h_after_expand = state_render_digests(&single_state, vp).0;
        assert_ne!(
            h_before_expand, h_after_expand,
            "expanded_material_body must invalidate dom_h"
        );
        let _ = renderer.render_frame(&single_state, false, None)?;
        let text_expanded = collect_dom_text(&renderer);
        assert!(
            text_expanded.contains("68.9 GPa"),
            "expanded body material row must show E 68.9 GPa telemetry; got: {text_expanded}"
        );

        // Collapsing the Materials section hides its child rows and invalidates dom_h.
        single_state.sim_setup.materials_section_open = false;
        let h_after_collapse = state_render_digests(&single_state, vp).0;
        assert_ne!(
            h_after_expand, h_after_collapse,
            "materials_section_open toggle must invalidate dom_h"
        );
        let _ = renderer.render_frame(&single_state, false, None)?;
        assert!(
            renderer.element_rect_physical("sim.material").is_none(),
            "collapsing MATERIALS section must hide body material rows"
        );

        // 2. Multi-body study renders one layer row per solid body and targets Body 2 via modal.
        let two_body_src = concat!(
            "calibr 1\nunits mm\nlifecycle in_work\n",
            "body 1 \"Bracket\"\n",
            "feature 1 sketch \"Sk1\" {\n    plane = xy\n    width = 20 mm\n    height = 20 mm\n}\n",
            "feature 2 extrude \"Pad1\" body=1 deps=1 {\n",
            "    plane = xy\n    width = 20 mm\n    height = 20 mm\n    distance = 10 mm\n",
            "}\n",
            "body 2 \"Connector\"\n",
            "feature 3 sketch \"Sk2\" {\n    plane = xy\n    width = 20 mm\n    height = 20 mm\n}\n",
            "feature 4 extrude \"Pad2\" body=2 deps=3 {\n",
            "    plane = xy\n    width = 20 mm\n    height = 20 mm\n    distance = 10 mm\n",
            "}\n",
        );
        let mut multi_state = StudioState::default();
        multi_state.history.doc = CstDocument::parse(two_body_src).map_err(|e| e.to_string())?;
        multi_state.active_config_id = None;
        let _ = multi_state
            .evaluate_and_sync_scene()
            .map_err(|e| e.to_string())?;
        multi_state.set_workspace(WorkspaceMode::Sim);
        multi_state.open_sim_setup_inspector();
        let mut multi_renderer = PersistentStudioRenderer::new(&multi_state, 1600, 1200, 1.0)?;
        for sem_id in [
            "sim.material",
            "sim.material.row.1",
            "sim.material.row.2",
            "sim.material.body.2",
        ] {
            assert!(
                multi_renderer.element_rect_physical(sem_id).is_some(),
                "two-body SimSetup must render '{sem_id}'"
            );
        }
        let text_two = collect_dom_text(&multi_renderer);
        assert!(
            text_two.contains("Materials (2)")
                && text_two.contains("Bracket")
                && text_two.contains("Connector"),
            "two-body Materials tree must display both body names; got: {text_two}"
        );

        let vp2 = compute_layout(&multi_state, 1600, 1200).viewport_rect;
        let h_modal_0 = state_render_digests(&multi_state, vp2).0;
        multi_state.sim_setup.material_modal_target_body = Some(BodyId(2));
        multi_state.material_library_modal.open = true;
        multi_state.material_library_modal.preview_slug = "abs_fdm".to_owned();
        let h_modal_1 = state_render_digests(&multi_state, vp2).0;
        assert_ne!(
            h_modal_0, h_modal_1,
            "material_modal_target_body change must invalidate dom_h"
        );
        let _ = multi_renderer.render_frame(&multi_state, false, None)?;
        let modal_text = collect_dom_text(&multi_renderer);
        assert!(
            modal_text.contains("Material Library — Connector"),
            "Material Library modal header must show target body name; got: {modal_text}"
        );

        let apply_abs = StudioAction::SimApplyMaterial {
            slug: "abs_fdm".to_owned(),
        };
        let res_abs = multi_state
            .dispatch_human_action(&apply_abs)
            .map_err(|e| format!("SimApplyMaterial error: {e}"))?;
        assert!(res_abs.ok);
        assert_eq!(multi_state.sim_setup.material_id, "al_6061_t6");
        assert_eq!(
            multi_state
                .sim_setup
                .effective_material_for_body(BodyId(2))
                .material_id,
            "abs_fdm"
        );
        let h_after_body_mat = state_render_digests(&multi_state, vp2).0;
        assert_ne!(h_modal_1, h_after_body_mat);

        // Verify direct body_materials mutation also invalidates dom_h.
        let h_before_mut = state_render_digests(&multi_state, vp2).0;
        if let Some(steel) = SimBodyMaterial::from_slug("steel_1045") {
            multi_state
                .sim_setup
                .body_materials
                .insert(BodyId(2), steel);
        }
        assert_ne!(
            h_before_mut,
            state_render_digests(&multi_state, vp2).0,
            "body_materials map edit must invalidate dom_h"
        );
        Ok(())
    }

    #[test]
    fn sketch_ui_state_invalidates_dom_h_and_dim_edit_blur_preserves_cancel_and_driven()
    -> Result<(), String> {
        use blitz_dom::Document as _;
        use blitz_traits::events::{
            BlitzKeyEvent, BlitzPointerEvent, BlitzPointerId, KeyState, MouseEventButton,
            MouseEventButtons, Point, PointerCoords, PointerDetails, UiEvent,
        };
        use calibr::sketch::{PointHandle, Sketch2d, SketchConstraint, SketchPlane};
        use calibr::view::{ProjectionMode, StandardView};
        use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
            Code, Key, Location, Modifiers, NamedKey,
        };

        let collect_text_by_id = |renderer: &PersistentStudioRenderer, id: &str| -> String {
            let inner = renderer.doc.inner.borrow();
            let Some(root_id) = inner.get_element_by_id(id) else {
                return String::new();
            };
            let mut text = String::new();
            let mut stack = vec![root_id];
            while let Some(nid) = stack.pop() {
                if let Some(node) = inner.get_node(nid) {
                    if let Some(t) = node.text_data() {
                        text.push_str(&t.content);
                    }
                    for &child in node.children.iter().rev() {
                        stack.push(child);
                    }
                }
            }
            text
        };

        let make_pointer = |x: f32, y: f32, buttons: MouseEventButtons| BlitzPointerEvent {
            id: BlitzPointerId::mouse(),
            is_primary: true,
            coords: PointerCoords {
                page_x: x,
                page_y: y,
                screen_x: x,
                screen_y: y,
                client_x: x,
                client_y: y,
            },
            button: MouseEventButton::Main,
            buttons,
            mods: Modifiers::empty(),
            details: PointerDetails::default(),
            element: Point { x, y },
            active_pointers: Default::default(),
        };

        let click_id = |renderer: &mut PersistentStudioRenderer, id: &str| -> Result<(), String> {
            let rect = renderer
                .element_rect_logical(id)
                .ok_or_else(|| format!("missing element '{id}'"))?;
            let cx = rect[0] + rect[2] * 0.5;
            let cy = rect[1] + rect[3] * 0.5;
            renderer
                .doc
                .handle_ui_event(UiEvent::PointerDown(make_pointer(
                    cx,
                    cy,
                    MouseEventButtons::Primary,
                )));
            renderer
                .doc
                .handle_ui_event(UiEvent::PointerUp(make_pointer(
                    cx,
                    cy,
                    MouseEventButtons::None,
                )));
            let _ = renderer.doc.poll(None);
            renderer.doc.resolve_and_settle(0.0, None);
            Ok(())
        };

        let mut state = StudioState::blank();
        state.set_workspace(WorkspaceMode::Sketch);
        state.scene.camera.projection = ProjectionMode::Orthographic;
        state.snap_view(StandardView::Top);
        let mut sk = Sketch2d::new(SketchPlane::xy());
        let p0 = sk
            .add_point([0.0, 0.0], true, false)
            .map_err(|e| e.to_string())?;
        let p1 = sk
            .add_point([10.0, 0.0], false, false)
            .map_err(|e| e.to_string())?;
        let seg = sk
            .add_line([0.0, 0.0], [10.0, 0.0], false, false)
            .map_err(|e| e.to_string())?;
        let dim_cid = sk
            .add_constraint(SketchConstraint::HorizontalDistance(
                PointHandle::Point(p0),
                PointHandle::Point(p1),
                10.0,
            ))
            .map_err(|e| e.to_string())?;
        let glyph_cid = sk
            .add_constraint(SketchConstraint::Horizontal(seg))
            .map_err(|e| e.to_string())?;
        state.active_sketch = Some((sk, Default::default()));
        state.pending_sketch_plane_pick = false;
        state.bump_sketch_revision();

        let vp = compute_layout(&state, 1280, 800).viewport_rect;
        let mut prev_dom_h = state_render_digests(&state, vp).0;

        state.sketch_construction_mode = true;
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "sketch_construction_mode must invalidate dom_h"
        );
        prev_dom_h = dom_h;

        state.hovered_sketch_constraint = Some(glyph_cid);
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "hovered_sketch_constraint must invalidate dom_h"
        );
        prev_dom_h = dom_h;

        state.selected_sketch_constraint = Some(glyph_cid);
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "selected_sketch_constraint must invalidate dom_h"
        );
        prev_dom_h = dom_h;

        assert!(state.open_sketch_dim_edit(dim_cid, [240.0, 200.0]));
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "opening sketch_dim_edit must invalidate dom_h"
        );
        prev_dom_h = dom_h;

        if let Some(ref mut edit) = state.sketch_dim_edit {
            edit.expr_text = "25.0".to_owned();
        }
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "sketch_dim_edit.expr_text change must invalidate dom_h"
        );
        prev_dom_h = dom_h;

        if let Some(ref mut edit) = state.sketch_dim_edit {
            edit.driven = true;
        }
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "sketch_dim_edit.driven change must invalidate dom_h"
        );
        prev_dom_h = dom_h;

        if let Some(ref mut edit) = state.sketch_dim_edit {
            edit.error = Some("bad expr".to_owned());
        }
        let dom_h = state_render_digests(&state, vp).0;
        assert_ne!(
            prev_dom_h, dom_h,
            "sketch_dim_edit.error change must invalidate dom_h"
        );

        // Verify #sketch.constraint_pill renders when a constraint is selected and dim_edit is closed.
        state.sketch_dim_edit = None;
        let pill_renderer = PersistentStudioRenderer::new(&state, 1280, 800, 1.0)?;
        assert!(
            pill_renderer
                .element_rect_physical("sketch.constraint_pill")
                .is_some()
        );

        // Reset edit to driving "10.00" and verify DOM popover blur/Driven/Cancel behavior.
        assert!(state.open_sketch_dim_edit(dim_cid, [240.0, 200.0]));
        let mut renderer = PersistentStudioRenderer::new(&state, 1280, 800, 1.0)?;
        assert!(
            renderer
                .element_rect_physical("sketch.dim_edit.popover")
                .is_some()
        );
        assert_eq!(
            collect_text_by_id(&renderer, "sketch.dim_edit.driven"),
            "Driving"
        );

        // Focus input, type a draft value ("42"), then click Driven:
        // blur MUST NOT prematurely commit "42" or close the popover, and Driven must persist.
        click_id(&mut renderer, "sketch.dim_edit")
            .map_err(|e| format!("initial focus click: {e}"))?;
        for ch in ["4", "2"] {
            renderer
                .doc
                .handle_ui_event(UiEvent::KeyDown(BlitzKeyEvent {
                    key: Key::Character(ch.into()),
                    code: Code::Digit4,
                    modifiers: Modifiers::empty(),
                    location: Location::Standard,
                    is_auto_repeating: false,
                    is_composing: false,
                    state: KeyState::Pressed,
                    text: Some(ch.into()),
                }));
        }
        let _ = renderer.doc.poll(None);
        renderer.doc.resolve_and_settle(0.0, None);

        click_id(&mut renderer, "sketch.dim_edit.driven")
            .map_err(|e| format!("driven click: {e}"))?;
        assert!(
            renderer
                .element_rect_physical("sketch.dim_edit.popover")
                .is_some(),
            "clicking Driven must blur input without closing #sketch.dim_edit.popover"
        );
        assert_eq!(
            collect_text_by_id(&renderer, "sketch.dim_edit.driven"),
            "Driven",
            "Driven toggle must persist in DOM"
        );

        // Clicking Cancel closes popover cleanly without committing draft expression.
        click_id(&mut renderer, "sketch.dim_edit.cancel")
            .map_err(|e| format!("cancel click: {e}"))?;
        assert!(
            renderer
                .element_rect_physical("sketch.dim_edit.popover")
                .is_none(),
            "clicking Cancel must close #sketch.dim_edit.popover"
        );
        let bridge_snap = renderer
            .bridge
            .lock()
            .map_err(|e| e.to_string())?
            .latest
            .clone();
        let (sk_after, _) = bridge_snap
            .active_sketch
            .as_ref()
            .ok_or_else(|| "missing active_sketch on bridge".to_owned())?;
        assert!(
            (sk_after.get_point(p1).map_err(|e| e.to_string())?.xy[0] - 10.0).abs() < 1e-6,
            "Cancel must preserve original constraint value (10.0 mm)"
        );

        // Sync host state with closed popover, then re-open, type "24", and press Enter to commit.
        state.sketch_dim_edit = None;
        let _ = renderer.render_frame(&state, false, None)?;
        assert!(state.open_sketch_dim_edit(dim_cid, [260.0, 220.0]));
        let _ = renderer.render_frame(&state, false, None)?;
        click_id(&mut renderer, "sketch.dim_edit")
            .map_err(|e| format!("reopen focus click: {e}"))?;
        renderer
            .doc
            .handle_ui_event(UiEvent::KeyDown(BlitzKeyEvent {
                key: Key::Named(NamedKey::Enter),
                code: Code::Enter,
                modifiers: Modifiers::empty(),
                location: Location::Standard,
                is_auto_repeating: false,
                is_composing: false,
                state: KeyState::Pressed,
                text: None,
            }));
        let _ = renderer.doc.poll(None);
        renderer.doc.resolve_and_settle(0.0, None);
        assert!(
            renderer
                .element_rect_physical("sketch.dim_edit.popover")
                .is_none(),
            "pressing Enter must commit and close #sketch.dim_edit.popover"
        );
        Ok(())
    }

    #[test]
    fn g1d2_virtual_feature_tree_rollback_cascade_and_part_collectors_dom() -> Result<(), String> {
        use crate::state::{
            FeatureBuilderKind, InspectorPanel, PartCollectorTarget, ToolSetupKind,
        };
        use calibr::model::CstDocument;

        let src = concat!(
            "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Plate\"\n",
            "config 1 \"Default\" {\n}\n",
            "feature 1 box \"Base 1\" body=1 {\n",
            "    width = 40 mm\n    depth = 30 mm\n    height = 10 mm\n}\n",
            "feature 2 hole \"Mount Hole\" body=1 deps=1 {\n",
            "    diameter = 6 mm\n    depth = through\n    entry_point = [20 mm, 15 mm, 10 mm]\n    direction = [0, 0, -1]\n}\n",
            "feature 3 fillet \"Fillet 3\" body=1 deps=2 {\n",
            "    radius = 1 mm\n    edges = sharp\n}\n",
        );
        let mut state = StudioState::default();
        state.history.doc = CstDocument::parse(src).map_err(|e| e.to_string())?;
        let _ = state.evaluate_and_sync_scene().map_err(|e| e.to_string())?;
        state.left_dock_open = true;
        state.rollback_index = Some(1);
        state.hovered_feature_id = Some(2);
        state.cascade_dialog = Some(("Extrude 2".to_string(), vec!["Fillet 3".to_string()]));
        state.cascade_blocked_feature = Some((2, vec![3]));

        let mut renderer = PersistentStudioRenderer::new(&state, 1280, 720, 1.0)?;
        for sem_id in [
            "sidebar.features.tree",
            "sidebar.rollback_bar",
            "cascade.suppress_dependents",
            "cascade.cancel",
        ] {
            assert!(
                renderer.element_rect_physical(sem_id).is_some(),
                "missing G1.2 semantic id '{sem_id}'"
            );
        }

        // Open FeatureBuilder(Extrude) with OffsetFromSurface + Direction 2 + Thin Feature.
        state.cascade_dialog = None;
        state.open_feature_builder(FeatureBuilderKind::Extrude);
        if let InspectorPanel::FeatureBuilder(ref mut fb) = state.inspector {
            fb.end_condition = "Offset from Surface".to_string();
            fb.direction2_enabled = true;
            fb.thin_feature = true;
        }
        let _ = renderer.render_frame(&state, false, None)?;
        for sem_id in [
            "feature.collector.body",
            "feature.end_condition",
            "feature.collector.face",
            "feature.offset_from_surface",
            "feature.draft_angle",
            "feature.direction2",
            "feature.direction2_distance",
            "feature.thin_feature",
            "feature.thin_wall",
            "feature.apply",
        ] {
            assert!(
                renderer.element_rect_physical(sem_id).is_some(),
                "missing Extrude collector/SOTA semantic id '{sem_id}'"
            );
        }

        // Open FeatureBuilder(Hole) with ISO Metric standard -> verify PopoverSelects.
        state.open_feature_builder(FeatureBuilderKind::Hole);
        if let InspectorPanel::FeatureBuilder(ref mut fb) = state.inspector {
            fb.hole_standard = "ISO Metric".to_string();
        }
        let _ = renderer.render_frame(&state, false, None)?;
        for sem_id in [
            "feature.collector.face",
            "feature.hole_standard",
            "feature.hole_kind",
            "feature.hole_size",
            "feature.hole_fit",
        ] {
            assert!(
                renderer.element_rect_physical(sem_id).is_some(),
                "missing Hole Wizard semantic id '{sem_id}'"
            );
        }

        // Open ToolSetup(CircularPattern) -> verify Class B axis collector, equal_spacing & skip input.
        state.open_tool_setup(ToolSetupKind::CircularPattern);
        let _ = renderer.render_frame(&state, false, None)?;
        for sem_id in [
            "tool.pattern",
            "tool_setup.collector.body",
            "tool_setup.collector.axis",
            "tool_setup.primary",
            "tool_setup.secondary",
            "tool_setup.equal_spacing",
            "tool_setup.skip_instances",
            "tool_setup.apply",
        ] {
            assert!(
                renderer.element_rect_physical(sem_id).is_some(),
                "missing CircularPattern semantic id '{sem_id}'"
            );
        }

        // Rollback before a nested sketch at index 0 must still render `sidebar.rollback_bar`.
        let nested_sketch_src = concat!(
            "calibr 1\nunits mm\nlifecycle in_work\nbody 1 \"Plate\"\n",
            "feature 1 sketch \"Sk1\" {\n    plane = xy\n    width = 20 mm\n    height = 20 mm\n}\n",
            "feature 2 extrude \"Boss\" body=1 deps=1 {\n",
            "    plane = xy\n    width = 20 mm\n    height = 20 mm\n    distance = 10 mm\n",
            "}\n",
        );
        let mut nested_state = StudioState::default();
        nested_state.history.doc =
            CstDocument::parse(nested_sketch_src).map_err(|e| e.to_string())?;
        nested_state.active_config_id = None;
        let _ = nested_state
            .evaluate_and_sync_scene()
            .map_err(|e| e.to_string())?;
        nested_state.left_dock_open = true;
        nested_state.rollback_index = Some(0);
        let nested_renderer = PersistentStudioRenderer::new(&nested_state, 1280, 720, 1.0)?;
        assert!(
            nested_renderer
                .element_rect_physical("sidebar.rollback_bar")
                .is_some(),
            "sidebar.rollback_bar must stay visible when rolled back at nested sketch"
        );

        // Verify dom_h invalidation on G1.2 UI state mutations.
        let rect = [0, 0, 1280, 720];
        let base_h = state_render_digests(&state, rect).0;
        state.active_part_collector = Some(PartCollectorTarget::ToolAxis);
        let after_col = state_render_digests(&state, rect).0;
        assert_ne!(base_h, after_col, "active_part_collector must update dom_h");

        state.renaming_feature = Some((2, "Renamed".to_string()));
        let after_ren = state_render_digests(&state, rect).0;
        assert_ne!(after_col, after_ren, "renaming_feature must update dom_h");

        state.collapsed_features.insert(2);
        let after_colp = state_render_digests(&state, rect).0;
        assert_ne!(
            after_ren, after_colp,
            "collapsed_features must update dom_h"
        );

        state.hovered_feature_id = Some(3);
        let after_hov = state_render_digests(&state, rect).0;
        assert_ne!(
            after_colp, after_hov,
            "hovered_feature_id must update dom_h"
        );
        Ok(())
    }
}
