use std::sync::Arc;

use anyrender::ImageRenderer as _;
use anyrender_vello_cpu::VelloCpuImageRenderer;
use blitz_dom::Document as _;
use blitz_traits::events::{
    BlitzImeEvent, BlitzKeyEvent, BlitzPointerEvent, BlitzPointerId, KeyState, MouseEventButton,
    MouseEventButtons, Point, PointerCoords, PointerDetails, UiEvent,
};
use blitz_traits::shell::{ColorScheme, Viewport};
use calibr::view::ThemeMode;
use dioxus_native::DioxusDocument;
use dioxus_native::DocumentConfig;
use dioxus_native::prelude::VirtualDom;
use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Code, Key, Location, Modifiers, NamedKey,
};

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

    /// Logical window dimensions `(width, height)` and HiDPI UI `scale`.
    #[must_use]
    pub const fn logical_dimensions_and_scale(&self) -> (u32, u32, f32) {
        (self.logical_width, self.logical_height, self.scale)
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

    /// Pulls live [`StudioState`] from the mounted `StudioRoot` signal back into `state`
    /// and invalidates cached frame digests so the next `render_frame` reflects DOM mutations.
    pub fn sync_state_from_mounted(&mut self, state: &mut StudioState) -> bool {
        let Some(mut live) = self.mounted.read_state() else {
            return false;
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            live.automation_enabled = state.automation_enabled;
            live.axp_host = state.axp_host.take();
            live.viewport_bridge = state.viewport_bridge.take();
            live.live_controller = state.live_controller.take();
        }
        *state = live;
        self.last_dom_digest = None;
        self.last_base_digest = None;
        self.last_base_motion = None;
        self.cached_output_key = None;
        self.last_pointer_dirty_rect = None;
        self.dom_overlay = None;
        true
    }

    /// Polls pending Dioxus updates and settles Blitz layout until idle (up to 4 passes).
    pub fn poll_and_settle(&mut self) {
        for pass in 0..4 {
            let changed = self.doc.poll(None);
            self.doc.resolve_and_settle(0.0, None);
            self.settle_count = self.settle_count.saturating_add(1);
            if pass > 0 && !changed {
                break;
            }
        }
    }

    /// Pushes `state` into the mounted `StudioRoot` signal and `ViewportLiveSlice`,
    /// polling and settling layout so event handlers observe up-to-date camera/selection state.
    pub fn sync_mounted_from_state(&mut self, state: &StudioState) {
        let metrics = compute_layout(state, self.logical_width, self.logical_height);
        let mut next_state = prepare_render_state(state, metrics.viewport_rect);
        let vp_logical = self
            .element_rect_logical("viewport.surface")
            .map(|[_, _, w, h]| (w.round().max(1.0) as u32, h.round().max(1.0) as u32))
            .unwrap_or((metrics.viewport_rect[2], metrics.viewport_rect[3]));
        next_state.set_viewport_size(vp_logical.0, vp_logical.1);
        if let Ok(mut guard) = self.bridge.lock() {
            guard.last_size = vp_logical;
        }
        sync_bridge(&self.bridge, &next_state);
        *self.mounted.pending_state.borrow_mut() = Some(next_state);
        if let Some(waker) = self.mounted.waker.borrow().as_ref() {
            waker.wake_by_ref();
        }
        self.poll_and_settle();
        self.sync_open_popover_layout(state, metrics.viewport_rect);
        self.last_dom_digest = None;
        self.last_base_digest = None;
    }

    /// Clicks the visible DOM element `target_id` through Blitz pointer events, settles layout,
    /// and syncs DOM-driven state back into `state`.
    ///
    /// Returns the clicked center in physical framebuffer pixels `[x, y]`.
    ///
    /// # Errors
    ///
    /// Returns an error string if `target_id` is missing, disabled, hidden, outside the viewport,
    /// or occluded by another element.
    pub fn ui_click_id(
        &mut self,
        target_id: &str,
        state: &mut StudioState,
    ) -> Result<[f32; 2], String> {
        let [cx, cy] = self.resolve_visible_element_center_logical(target_id, false)?;
        self.dispatch_click_at_logical(cx, cy);
        self.poll_and_settle();
        let _ = self.sync_state_from_mounted(state);
        Ok([cx * self.scale, cy * self.scale])
    }

    /// Dispatches real pointer events at logical window coordinates `(lx, ly)`, settles layout,
    /// and syncs DOM-driven state back into `state`.
    ///
    /// Returns the clicked position in physical framebuffer pixels `[x, y]`.
    ///
    /// # Errors
    ///
    /// Returns an error string if `(lx, ly)` is non-finite or outside window bounds.
    pub fn ui_click_at_logical(
        &mut self,
        lx: f32,
        ly: f32,
        state: &mut StudioState,
    ) -> Result<[f32; 2], String> {
        if !lx.is_finite()
            || !ly.is_finite()
            || lx < 0.0
            || ly < 0.0
            || lx > self.logical_width as f32
            || ly > self.logical_height as f32
        {
            return Err(format!(
                "click coordinate ({lx:.1}, {ly:.1}) is outside window {}x{}",
                self.logical_width, self.logical_height
            ));
        }
        self.sync_mounted_from_state(state);
        self.dispatch_click_at_logical(lx, ly);
        self.poll_and_settle();
        let _ = self.sync_state_from_mounted(state);
        Ok([lx * self.scale, ly * self.scale])
    }

    /// Clicks to focus the visible text input `target_id`, selects all and clears existing text,
    /// enters `text` through real key/IME events, optionally presses `Enter`, settles, and syncs
    /// live state back into `state`.
    ///
    /// Returns the clicked center in physical framebuffer pixels `[x, y]`.
    ///
    /// # Errors
    ///
    /// Returns an error string if `target_id` is missing, disabled, not an editable text input,
    /// hidden, outside the viewport, or occluded.
    pub fn ui_type_into_id(
        &mut self,
        target_id: &str,
        text: &str,
        submit: bool,
        state: &mut StudioState,
    ) -> Result<[f32; 2], String> {
        let [cx, cy] = self.resolve_visible_element_center_logical(target_id, true)?;
        self.dispatch_click_at_logical(cx, cy);
        self.poll_and_settle();

        #[cfg(target_os = "macos")]
        let action_mod = Modifiers::META;
        #[cfg(not(target_os = "macos"))]
        let action_mod = Modifiers::CONTROL;

        self.dispatch_key_down(Key::Character("a".into()), Code::KeyA, action_mod, None);
        #[cfg(target_os = "macos")]
        self.dispatch_key_down(
            Key::Named(NamedKey::Delete),
            Code::Delete,
            Modifiers::empty(),
            None,
        );
        #[cfg(not(target_os = "macos"))]
        self.dispatch_key_down(
            Key::Named(NamedKey::Backspace),
            Code::Backspace,
            Modifiers::empty(),
            None,
        );

        self.doc
            .handle_ui_event(UiEvent::Ime(BlitzImeEvent::Commit(text.to_owned())));
        self.poll_and_settle();

        if submit {
            self.dispatch_key_down(
                Key::Named(NamedKey::Enter),
                Code::Enter,
                Modifiers::empty(),
                None,
            );
            self.poll_and_settle();
        }

        let _ = self.sync_state_from_mounted(state);
        Ok([cx * self.scale, cy * self.scale])
    }

    /// Clicks the visible `PopoverSelect` trigger `trigger_id`, settles `#shell.overlay_portal`,
    /// clicks `option_id`, settles again, and syncs live state back into `state`.
    ///
    /// Returns the clicked option center in physical framebuffer pixels `[x, y]`.
    ///
    /// # Errors
    ///
    /// Returns an error string if `trigger_id` fails to open `#shell.overlay_portal`, or if either
    /// element is missing, disabled, hidden, outside the viewport, or occluded.
    pub fn ui_select_popover_option(
        &mut self,
        trigger_id: &str,
        option_id: &str,
        state: &mut StudioState,
    ) -> Result<[f32; 2], String> {
        let [tx, ty] = self.resolve_visible_element_center_logical(trigger_id, false)?;
        self.dispatch_click_at_logical(tx, ty);
        self.poll_and_settle();

        if self.element_rect_logical("shell.overlay_portal").is_none() {
            return Err(format!(
                "clicking trigger `{trigger_id}` did not open #shell.overlay_portal"
            ));
        }

        let [ox, oy] = self.resolve_visible_element_center_logical(option_id, false)?;
        self.dispatch_click_at_logical(ox, oy);
        self.poll_and_settle();
        let _ = self.sync_state_from_mounted(state);
        Ok([ox * self.scale, oy * self.scale])
    }

    /// Sends a real `KeyDown` event for `key` (such as `"Enter"`, `"Escape"`, `"Tab"`,
    /// `"Backspace"`, or a single character), settles Dioxus + Blitz, and syncs live state.
    ///
    /// # Errors
    ///
    /// Returns an error string if `key` is empty or unsupported.
    pub fn ui_key_press(&mut self, key: &str, state: &mut StudioState) -> Result<(), String> {
        let (parsed_key, code, text) = parse_ui_key(key)?;
        {
            let mut inner = self.doc.inner.borrow_mut();
            let focus_popover = matches!(parsed_key, Key::Named(NamedKey::Escape))
                || inner.get_focussed_node_id().is_none();
            if focus_popover
                && let Some(popover_id) = inner.get_element_by_id("shell.overlay_popover")
            {
                inner.set_focus_to(popover_id);
            }
        }
        #[cfg(target_os = "macos")]
        if matches!(parsed_key, Key::Named(NamedKey::Backspace)) {
            self.dispatch_key_down(parsed_key, code, Modifiers::empty(), text.as_deref());
            self.doc
                .handle_ui_event(UiEvent::AppleStandardKeybinding("deleteBackward:".into()));
        } else {
            self.dispatch_key_down(parsed_key, code, Modifiers::empty(), text.as_deref());
        }
        #[cfg(not(target_os = "macos"))]
        self.dispatch_key_down(parsed_key, code, Modifiers::empty(), text.as_deref());
        self.poll_and_settle();
        let _ = self.sync_state_from_mounted(state);
        Ok(())
    }

    fn make_mouse_pointer_event(
        x: f32,
        y: f32,
        button: MouseEventButton,
        buttons: MouseEventButtons,
    ) -> BlitzPointerEvent {
        BlitzPointerEvent {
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
            button,
            buttons,
            mods: Modifiers::empty(),
            details: PointerDetails::default(),
            element: Point { x, y },
            active_pointers: Default::default(),
        }
    }

    fn dispatch_click_at_logical(&mut self, cx: f32, cy: f32) {
        self.doc
            .handle_ui_event(UiEvent::PointerMove(Self::make_mouse_pointer_event(
                cx,
                cy,
                MouseEventButton::Main,
                MouseEventButtons::None,
            )));
        self.doc
            .handle_ui_event(UiEvent::PointerDown(Self::make_mouse_pointer_event(
                cx,
                cy,
                MouseEventButton::Main,
                MouseEventButtons::Primary,
            )));
        self.doc
            .handle_ui_event(UiEvent::PointerUp(Self::make_mouse_pointer_event(
                cx,
                cy,
                MouseEventButton::Main,
                MouseEventButtons::None,
            )));
    }

    fn dispatch_key_down(
        &mut self,
        key: Key,
        code: Code,
        modifiers: Modifiers,
        text: Option<&str>,
    ) {
        self.doc.handle_ui_event(UiEvent::KeyDown(BlitzKeyEvent {
            key,
            code,
            modifiers,
            location: Location::Standard,
            is_auto_repeating: false,
            is_composing: false,
            state: KeyState::Pressed,
            text: text.map(Into::into),
        }));
    }

    fn resolve_visible_element_center_logical(
        &self,
        target_id: &str,
        require_text_input: bool,
    ) -> Result<[f32; 2], String> {
        let inner = self.doc.inner.borrow();
        let node_id = inner
            .get_element_by_id(target_id)
            .ok_or_else(|| format!("DOM element `{target_id}` not found"))?;
        let node = inner
            .get_node(node_id)
            .ok_or_else(|| format!("DOM element `{target_id}` node missing"))?;
        let el = node
            .element_data()
            .ok_or_else(|| format!("DOM node `{target_id}` is not an element"))?;
        if el.attr(blitz_dom::local_name!("disabled")).is_some() {
            return Err(format!("DOM element `{target_id}` is disabled"));
        }
        if require_text_input && el.text_input_data().is_none() {
            return Err(format!(
                "DOM element `{target_id}` is not an editable text input or textarea"
            ));
        }
        let rect = inner
            .get_client_bounding_rect(node_id)
            .ok_or_else(|| format!("DOM element `{target_id}` has no layout bounding rect"))?;
        let x = rect.x as f32;
        let y = rect.y as f32;
        let w = rect.width as f32;
        let h = rect.height as f32;
        if !x.is_finite()
            || !y.is_finite()
            || !w.is_finite()
            || !h.is_finite()
            || w <= 0.5
            || h <= 0.5
        {
            return Err(format!(
                "DOM element `{target_id}` is not visible (rect [{x}, {y}, {w}, {h}])"
            ));
        }
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        if cx < 0.0 || cy < 0.0 || cx > self.logical_width as f32 || cy > self.logical_height as f32
        {
            return Err(format!(
                "DOM element `{target_id}` center ({cx:.1}, {cy:.1}) is outside viewport {}x{}",
                self.logical_width, self.logical_height
            ));
        }
        let hit = inner.hit(cx, cy).ok_or_else(|| {
            format!("DOM element `{target_id}` is not hittable at ({cx:.1}, {cy:.1})")
        })?;
        if !inner.node_chain(hit.node_id).contains(&node_id) {
            let hit_desc = inner
                .get_node(hit.node_id)
                .and_then(|n| n.element_data())
                .map(|el| {
                    let id = el.id.as_deref().unwrap_or("");
                    let cls = el.attr(blitz_dom::local_name!("class")).unwrap_or("");
                    format!("<{} id=\"{id}\" class=\"{cls}\">", el.name.local)
                })
                .unwrap_or_else(|| format!("node#{}", hit.node_id));
            return Err(format!(
                "DOM element `{target_id}` is occluded at ({cx:.1}, {cy:.1}) by {hit_desc}"
            ));
        }
        Ok([cx, cy])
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

fn parse_ui_key(raw: &str) -> Result<(Key, Code, Option<String>), String> {
    if matches!(raw, " " | "Space" | "space") {
        return Ok((
            Key::Character(" ".into()),
            Code::Space,
            Some(" ".to_owned()),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("ui_key_press key must not be empty".to_owned());
    }
    let named = match trimmed.to_ascii_lowercase().as_str() {
        "enter" | "return" => Some((Key::Named(NamedKey::Enter), Code::Enter)),
        "escape" | "esc" => Some((Key::Named(NamedKey::Escape), Code::Escape)),
        "tab" => Some((Key::Named(NamedKey::Tab), Code::Tab)),
        "backspace" => Some((Key::Named(NamedKey::Backspace), Code::Backspace)),
        "delete" | "del" => Some((Key::Named(NamedKey::Delete), Code::Delete)),
        "arrowup" | "up" => Some((Key::Named(NamedKey::ArrowUp), Code::ArrowUp)),
        "arrowdown" | "down" => Some((Key::Named(NamedKey::ArrowDown), Code::ArrowDown)),
        "arrowleft" | "left" => Some((Key::Named(NamedKey::ArrowLeft), Code::ArrowLeft)),
        "arrowright" | "right" => Some((Key::Named(NamedKey::ArrowRight), Code::ArrowRight)),
        "home" => Some((Key::Named(NamedKey::Home), Code::Home)),
        "end" => Some((Key::Named(NamedKey::End), Code::End)),
        _ => None,
    };
    if let Some((k, c)) = named {
        return Ok((k, c, None));
    }
    let mut chars = raw.chars();
    if let (Some(ch), None) = (chars.next(), chars.next()) {
        let text = ch.to_string();
        return Ok((Key::Character(text.clone()), char_to_code(ch), Some(text)));
    }
    Err(format!("unsupported ui_key_press key `{raw}`"))
}

const fn char_to_code(ch: char) -> Code {
    match ch.to_ascii_lowercase() {
        'a' => Code::KeyA,
        'b' => Code::KeyB,
        'c' => Code::KeyC,
        'd' => Code::KeyD,
        'e' => Code::KeyE,
        'f' => Code::KeyF,
        'g' => Code::KeyG,
        'h' => Code::KeyH,
        'i' => Code::KeyI,
        'j' => Code::KeyJ,
        'k' => Code::KeyK,
        'l' => Code::KeyL,
        'm' => Code::KeyM,
        'n' => Code::KeyN,
        'o' => Code::KeyO,
        'p' => Code::KeyP,
        'q' => Code::KeyQ,
        'r' => Code::KeyR,
        's' => Code::KeyS,
        't' => Code::KeyT,
        'u' => Code::KeyU,
        'v' => Code::KeyV,
        'w' => Code::KeyW,
        'x' => Code::KeyX,
        'y' => Code::KeyY,
        'z' => Code::KeyZ,
        '0' => Code::Digit0,
        '1' => Code::Digit1,
        '2' => Code::Digit2,
        '3' => Code::Digit3,
        '4' => Code::Digit4,
        '5' => Code::Digit5,
        '6' => Code::Digit6,
        '7' => Code::Digit7,
        '8' => Code::Digit8,
        '9' => Code::Digit9,
        '.' => Code::Period,
        '-' => Code::Minus,
        '/' => Code::Slash,
        ',' => Code::Comma,
        '=' => Code::Equal,
        ' ' => Code::Space,
        _ => Code::Unidentified,
    }
}
