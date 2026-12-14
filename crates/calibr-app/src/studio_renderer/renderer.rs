use std::sync::Arc;

use anyrender::ImageRenderer as _;
use anyrender_vello_cpu::VelloCpuImageRenderer;
use blitz_dom::Document as _;
use blitz_traits::shell::{ColorScheme, Viewport};
use calibr::view::ThemeMode;
use dioxus_native::DioxusDocument;
use dioxus_native::DocumentConfig;
use dioxus_native::prelude::VirtualDom;

use super::digests::{prepare_render_state, state_render_digests};
use super::pointer::{
    SyntheticPointer, blit_subrect_with_premultiplied_overlay, composite_synthetic_pointer,
    restore_rect_rgba8,
};
use crate::components::root::{MountedRootHandle, mount_persistent_studio_document};
use crate::components::{StudioRoot, StudioRootProps};
use crate::screenshots::{build_bundled_font_ctx, unpremultiply_rgba8};
use crate::state::{InitialStudioState, StudioState, WorkspaceMode, compute_layout};
use crate::viewport_bridge::{
    SharedViewportBridge, ViewportSnapshot, build_overlay_scene, new_shared_bridge,
    render_snapshot_rgba8_with_overlay, sync_bridge,
};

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
    pub(super) doc: DioxusDocument,
    mounted: MountedRootHandle,
    renderer: VelloCpuImageRenderer,
    pub(super) bridge: SharedViewportBridge,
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

    pub(super) fn element_rect_logical(&self, semantic_id: &str) -> Option<[f32; 4]> {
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
