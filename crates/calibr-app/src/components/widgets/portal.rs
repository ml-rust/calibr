//! Top-level shell overlay portal (`ShellOverlayPortal`) and viewport-clamping helpers.
//!
//! Renders popovers outside `overflow: hidden` panes (`.top-bar`, `.tool-strip`,
//! `.left-sidebar`, `.inspector-scroll`) with click-outside dismissal (`z-index: 900`,
//! below `tutorial.spotlight` `950`).

use std::sync::Arc;

use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Key as KbKey, NamedKey as KbNamedKey,
};
use dioxus_native::prelude::*;
use dioxus_native::winit::window::Window;

use crate::state::{StudioState, compute_layout};

const PORTAL_MARGIN_PX: f32 = 8.0;
const PORTAL_ANCHOR_GAP_PX: f32 = 4.0;
const PORTAL_ITEM_HEIGHT_PX: f32 = 28.0;
const PORTAL_CHROME_PAD_PX: f32 = 10.0;
const DEFAULT_POPOVER_WIDTH_PX: f32 = 180.0;
const DEFAULT_POPOVER_MAX_HEIGHT_PX: f32 = 280.0;

/// Single selectable entry rendered inside [`ShellOverlayPortal`] by [`super::PopoverSelect`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectOption {
    /// Stable value emitted to the selection callback.
    pub value: String,
    /// Human-readable option label.
    pub label: String,
    /// Optional trailing shortcut or hint text.
    pub hint: Option<String>,
    /// Optional semantic DOM ID exposed on the option button.
    pub semantic_id: Option<String>,
    /// Whether the option cannot be chosen.
    pub disabled: bool,
}

impl SelectOption {
    /// Creates an enabled [`SelectOption`] with `value` and `label`.
    #[must_use]
    pub fn new(value: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            label: label.into(),
            hint: None,
            semantic_id: None,
            disabled: false,
        }
    }

    /// Attaches a trailing shortcut or hint badge to this option.
    #[must_use]
    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    /// Attaches a semantic DOM ID to this option button.
    #[must_use]
    pub fn with_semantic_id(mut self, id: impl Into<String>) -> Self {
        self.semantic_id = Some(id.into());
        self
    }

    /// Marks this option as disabled when `disabled` is `true`.
    #[must_use]
    pub fn with_disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
}

/// Active overlay payload rendered by [`ShellOverlayPortal`].
#[derive(Debug, Clone, PartialEq)]
pub enum OverlayPortalKind {
    /// Dropdown option list opened by [`super::PopoverSelect`].
    Select(Vec<SelectOption>),
}

/// Shared reactive state for the top-level shell overlay portal.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayPortalState {
    /// Identifier of the trigger element that currently owns the portal, if open.
    pub active_id: Option<String>,
    /// Logical CSS bounding rect `[x, y, width, height]` of the anchor element.
    pub anchor_rect: [f32; 4],
    /// Active popover payload and items.
    pub kind: Option<OverlayPortalKind>,
    /// Currently selected option value.
    pub selected: String,
    /// Keyboard-highlighted option index within the active list.
    pub highlighted_idx: usize,
    /// Preferred popover width in logical CSS pixels.
    pub preferred_width: f32,
    /// Maximum popover height in logical CSS pixels.
    pub max_height: f32,
    /// Selection callback invoked when the user activates an option.
    pub on_select: Option<Callback<String>>,
}

impl Default for OverlayPortalState {
    fn default() -> Self {
        Self {
            active_id: None,
            anchor_rect: [0.0; 4],
            kind: None,
            selected: String::new(),
            highlighted_idx: 0,
            preferred_width: DEFAULT_POPOVER_WIDTH_PX,
            max_height: DEFAULT_POPOVER_MAX_HEIGHT_PX,
            on_select: None,
        }
    }
}

impl OverlayPortalState {
    /// Returns `true` when an overlay popover is currently open.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.active_id.is_some() && self.kind.is_some()
    }

    /// Returns `true` when the portal is open for `id`.
    #[must_use]
    pub fn is_open_for(&self, id: &str) -> bool {
        self.active_id.as_deref() == Some(id) && self.kind.is_some()
    }

    /// Opens a [`OverlayPortalKind::Select`] popover anchored to `anchor_rect`.
    pub fn open_select(
        &mut self,
        id: impl Into<String>,
        anchor_rect: [f32; 4],
        options: Vec<SelectOption>,
        selected: impl Into<String>,
        preferred_width: Option<f32>,
        on_select: Option<Callback<String>>,
    ) {
        let selected = selected.into();
        let highlighted_idx = options
            .iter()
            .position(|opt| !opt.disabled && opt.value == selected)
            .or_else(|| options.iter().position(|opt| !opt.disabled))
            .unwrap_or(0);
        let width_hint = preferred_width
            .filter(|w| w.is_finite() && *w > 0.0)
            .unwrap_or_else(|| anchor_rect[2].max(DEFAULT_POPOVER_WIDTH_PX));
        self.active_id = Some(id.into());
        self.anchor_rect = anchor_rect;
        self.kind = Some(OverlayPortalKind::Select(options));
        self.selected = selected;
        self.highlighted_idx = highlighted_idx;
        self.preferred_width = width_hint;
        self.max_height = DEFAULT_POPOVER_MAX_HEIGHT_PX;
        self.on_select = on_select;
    }

    /// Updates the anchor rect when the active portal ID matches `id`.
    pub fn update_anchor_rect_if_active(&mut self, id: &str, anchor_rect: [f32; 4]) {
        if self.active_id.as_deref() == Some(id) {
            self.anchor_rect = anchor_rect;
            if self.preferred_width < anchor_rect[2] {
                self.preferred_width = anchor_rect[2];
            }
        }
    }

    /// Closes any open popover and clears transient callback state.
    pub fn close(&mut self) {
        self.active_id = None;
        self.kind = None;
        self.highlighted_idx = 0;
        self.on_select = None;
    }

    /// Moves keyboard highlight by `delta` (`+1` or `-1`), skipping disabled entries and wrapping.
    pub fn move_highlight(&mut self, delta: isize) {
        let Some(OverlayPortalKind::Select(options)) = &self.kind else {
            return;
        };
        let len = options.len();
        if len == 0 || options.iter().all(|o| o.disabled) {
            return;
        }
        let step: isize = if delta < 0 { -1 } else { 1 };
        let mut idx = self.highlighted_idx.min(len - 1) as isize;
        for _ in 0..len {
            idx = (idx + step).rem_euclid(len as isize);
            if let Some(opt) = options.get(idx as usize)
                && !opt.disabled
            {
                self.highlighted_idx = idx as usize;
                return;
            }
        }
    }

    /// Closes the portal and returns `(selected_value, on_select_callback)` for the highlighted
    /// enabled option (or a specific index when `idx_override` is provided).
    pub fn take_selection(
        &mut self,
        idx_override: Option<usize>,
    ) -> Option<(String, Option<Callback<String>>)> {
        let target_idx = idx_override.unwrap_or(self.highlighted_idx);
        let value = match &self.kind {
            Some(OverlayPortalKind::Select(options)) => options
                .get(target_idx)
                .filter(|opt| !opt.disabled)
                .map(|opt| opt.value.clone()),
            None => None,
        }?;
        let cb = self.on_select;
        self.close();
        Some((value, cb))
    }
}

fn sanitize_pos(val: f32) -> f32 {
    if val.is_finite() { val } else { 0.0 }
}

fn sanitize_dim(val: f32, fallback: f32) -> f32 {
    if val.is_finite() && val > 0.0 {
        val
    } else {
        fallback
    }
}

/// Clamps a popover rectangle anchored to `anchor_rect` (`[x, y, width, height]`) against
/// `viewport_size` (`(width, height)` in logical CSS pixels) with `margin` edge padding.
///
/// Places the popover below `anchor_rect` by default, flips above `anchor_rect` when below
/// overflows and above fits, and clamps all four edges within `[margin, viewport - margin]`.
#[must_use]
pub fn clamp_popover_rect(
    anchor_rect: [f32; 4],
    popover_size: [f32; 2],
    viewport_size: (f32, f32),
    margin: f32,
) -> [f32; 4] {
    let safe_margin = if margin.is_finite() && margin >= 0.0 {
        margin
    } else {
        0.0
    };
    let vp_w = sanitize_dim(viewport_size.0, 1.0);
    let vp_h = sanitize_dim(viewport_size.1, 1.0);
    let eff_margin_x = safe_margin.min((vp_w - 1.0).max(0.0) * 0.5);
    let eff_margin_y = safe_margin.min((vp_h - 1.0).max(0.0) * 0.5);

    let avail_w = (vp_w - 2.0 * eff_margin_x).max(1.0);
    let avail_h = (vp_h - 2.0 * eff_margin_y).max(1.0);

    let pop_w = sanitize_dim(popover_size[0], 1.0).min(avail_w);
    let pop_h = sanitize_dim(popover_size[1], 1.0).min(avail_h);

    let ax = sanitize_pos(anchor_rect[0]);
    let ay = sanitize_pos(anchor_rect[1]);
    let ah = sanitize_pos(anchor_rect[3]).max(0.0);

    let max_x = (vp_w - eff_margin_x - pop_w).max(eff_margin_x);
    let x = ax.clamp(eff_margin_x, max_x);

    let below_y = ay + ah + PORTAL_ANCHOR_GAP_PX;
    let above_y = ay - pop_h - PORTAL_ANCHOR_GAP_PX;
    let max_y = (vp_h - eff_margin_y - pop_h).max(eff_margin_y);

    let preferred_y = if below_y + pop_h <= vp_h - eff_margin_y {
        below_y
    } else if above_y >= eff_margin_y {
        above_y
    } else {
        below_y
    };
    let y = preferred_y.clamp(eff_margin_y, max_y);

    [x, y, pop_w, pop_h]
}

fn logical_shell_viewport(state: &StudioState, window_ctx: Option<&Arc<dyn Window>>) -> (f32, f32) {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(win) = window_ctx {
        let raw_scale = win.scale_factor();
        let scale = if raw_scale.is_finite() && raw_scale > 0.0 {
            raw_scale as f32
        } else {
            1.0
        };
        let sz = win.surface_size();
        return (
            (sz.width as f32 / scale).max(1.0),
            (sz.height as f32 / scale).max(1.0),
        );
    }
    #[cfg(target_arch = "wasm32")]
    let _ = window_ctx;

    let metrics = compute_layout(state, 0, 0);
    let scale = if state.dpi_scale.is_finite() && state.dpi_scale > 0.0 {
        state.dpi_scale
    } else {
        1.0
    };
    let vp_w = state.viewport_size.0.max(1) as f32 / scale;
    let vp_h = state.viewport_size.1.max(1) as f32 / scale;
    (
        (vp_w + metrics.left_dock_px as f32 + metrics.right_inspector_px as f32).max(1.0),
        (vp_h + metrics.top_bar_px as f32 + metrics.bottom_bar_px as f32).max(1.0),
    )
}

/// Top-level shell overlay portal rendered inside `div.studio-shell` outside `overflow: hidden` panes.
#[component]
pub fn ShellOverlayPortal() -> Element {
    let mut portal = use_context::<Signal<OverlayPortalState>>();
    let state = use_context::<Signal<StudioState>>();
    let window_ctx = try_consume_context::<Arc<dyn Window>>();
    let has_window = window_ctx.is_some();

    let snap = portal.read().clone();
    let Some(kind) = snap.kind else {
        return rsx! {};
    };
    let Some(active_id) = snap.active_id else {
        return rsx! {};
    };

    let viewport_size = {
        let app = state.read();
        logical_shell_viewport(&app, window_ctx.as_ref())
    };

    match kind {
        OverlayPortalKind::Select(options) => {
            let estimated_h = ((options.len().max(1) as f32) * PORTAL_ITEM_HEIGHT_PX
                + PORTAL_CHROME_PAD_PX)
                .min(snap.max_height);
            let clamped = clamp_popover_rect(
                snap.anchor_rect,
                [snap.preferred_width, estimated_h],
                viewport_size,
                PORTAL_MARGIN_PX,
            );
            let left_px = clamped[0];
            let top_px = clamped[1];
            let width_px = clamped[2];
            let max_h_px = clamped[3];

            rsx! {
                div {
                    id: "shell.overlay_portal",
                    class: "shell-overlay-portal",
                    "data-anchor-id": "{active_id}",
                    onmousedown: move |_| {
                        portal.write().close();
                    },
                    div {
                        class: "shell-overlay-popover",
                        tabindex: "0",
                        style: "left: {left_px:.1}px; top: {top_px:.1}px; width: {width_px:.1}px; max-height: {max_h_px:.1}px;",
                        onmousedown: move |evt| {
                            evt.stop_propagation();
                        },
                        onkeydown: move |evt: KeyboardEvent| {
                            if has_window {
                                return;
                            }
                            match evt.key() {
                                KbKey::Named(KbNamedKey::ArrowDown) => {
                                    evt.prevent_default();
                                    portal.write().move_highlight(1);
                                }
                                KbKey::Named(KbNamedKey::ArrowUp) => {
                                    evt.prevent_default();
                                    portal.write().move_highlight(-1);
                                }
                                KbKey::Named(KbNamedKey::Enter) => {
                                    evt.prevent_default();
                                    if let Some((val, Some(cb))) =
                                        portal.write().take_selection(None)
                                    {
                                        cb.call(val);
                                    }
                                }
                                KbKey::Named(KbNamedKey::Escape) => {
                                    evt.prevent_default();
                                    portal.write().close();
                                }
                                _ => {}
                            }
                        },
                        div { class: "shell-overlay-list",
                            for (idx, opt) in options.iter().enumerate() {
                                {
                                    let is_selected = opt.value == snap.selected;
                                    let is_highlighted = idx == snap.highlighted_idx;
                                    let is_disabled = opt.disabled;
                                    let mut cls = String::from("shell-overlay-item");
                                    if is_selected {
                                        cls.push_str(" selected");
                                    }
                                    if is_highlighted {
                                        cls.push_str(" highlighted");
                                    }
                                    if is_disabled {
                                        cls.push_str(" disabled");
                                    }
                                    let item_id = opt
                                        .semantic_id
                                        .clone()
                                        .unwrap_or_else(|| format!("{active_id}.opt.{idx}"));
                                    let hint_text = opt.hint.clone();
                                    rsx! {
                                        button {
                                            key: "portal-opt-{idx}-{opt.value}",
                                            id: "{item_id}",
                                            class: "{cls}",
                                            disabled: is_disabled,
                                            onmouseenter: move |_| {
                                                if !is_disabled {
                                                    portal.write().highlighted_idx = idx;
                                                }
                                            },
                                            onclick: move |_| {
                                                if is_disabled {
                                                    return;
                                                }
                                                if let Some((val, Some(cb))) =
                                                    portal.write().take_selection(Some(idx))
                                                {
                                                    cb.call(val);
                                                }
                                            },
                                            span { class: "shell-overlay-item-label", "{opt.label}" }
                                            if let Some(ref hint) = hint_text {
                                                span { class: "shell-overlay-item-hint mono", "{hint}" }
                                            }
                                            if is_selected {
                                                span { class: "shell-overlay-item-check", "✓" }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PORTAL_ANCHOR_GAP_PX, clamp_popover_rect};

    #[test]
    fn clamp_popover_rect_places_below_when_space_available() {
        let rect = clamp_popover_rect(
            [40.0, 32.0, 120.0, 24.0],
            [180.0, 140.0],
            (1280.0, 720.0),
            8.0,
        );
        assert_eq!(
            rect,
            [40.0, 32.0 + 24.0 + PORTAL_ANCHOR_GAP_PX, 180.0, 140.0]
        );
    }

    #[test]
    fn clamp_popover_rect_clamps_right_and_bottom_edges() {
        let rect = clamp_popover_rect(
            [1200.0, 690.0, 100.0, 24.0],
            [200.0, 160.0],
            (1280.0, 720.0),
            8.0,
        );
        // Right edge: 1280 - 8 - 200 = 1072
        assert!((rect[0] - 1072.0).abs() < 1e-4);
        // Flips above anchor: 690 - 160 - 4 = 526
        assert!((rect[1] - (690.0 - 160.0 - PORTAL_ANCHOR_GAP_PX)).abs() < 1e-4);
        assert!(rect[0] + rect[2] <= 1280.0 - 8.0 + 1e-4);
        assert!(rect[1] + rect[3] <= 720.0 - 8.0 + 1e-4);
    }

    #[test]
    fn clamp_popover_rect_clamps_left_and_top_edges() {
        let rect = clamp_popover_rect(
            [-30.0, -12.0, 80.0, 10.0],
            [180.0, 120.0],
            (1024.0, 768.0),
            8.0,
        );
        assert!((rect[0] - 8.0).abs() < 1e-4);
        assert!((rect[1] - 8.0).abs() < 1e-4);
    }

    #[test]
    fn clamp_popover_rect_shrinks_oversized_popover_within_viewport() {
        let rect = clamp_popover_rect(
            [50.0, 50.0, 60.0, 20.0],
            [500.0, 400.0],
            (320.0, 240.0),
            8.0,
        );
        assert!((rect[0] - 8.0).abs() < 1e-4);
        assert!((rect[1] - 8.0).abs() < 1e-4);
        assert!((rect[2] - 304.0).abs() < 1e-4);
        assert!((rect[3] - 224.0).abs() < 1e-4);
    }
}
