//! Windowed [`VirtualList`] and [`VirtualTree`] Blitz primitives with pure slice calculation.

use dioxus_native::prelude::*;

/// Visible row window `[start, end)` and top/bottom spacer heights computed by [`compute_virtual_window`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VirtualWindow {
    /// Inclusive first row index to render.
    pub start: usize,
    /// Exclusive end row index to render.
    pub end: usize,
    /// Spacer height above the visible window in logical CSS pixels.
    pub top_spacer_px: f32,
    /// Spacer height below the visible window in logical CSS pixels.
    pub bottom_spacer_px: f32,
}

/// Computes the visible `[start, end)` row window and top/bottom spacer heights for a
/// fixed-row-height virtualized scroller.
#[must_use]
pub fn compute_virtual_window(
    scroll_top: f32,
    viewport_height: f32,
    row_height: f32,
    total_count: usize,
    overscan: usize,
) -> VirtualWindow {
    if total_count == 0 || !row_height.is_finite() || row_height <= 0.0 {
        return VirtualWindow {
            start: 0,
            end: 0,
            top_spacer_px: 0.0,
            bottom_spacer_px: 0.0,
        };
    }

    let safe_scroll = if scroll_top.is_finite() {
        scroll_top.max(0.0)
    } else {
        0.0
    };
    let safe_viewport = if viewport_height.is_finite() {
        viewport_height.max(0.0)
    } else {
        0.0
    };

    let first_visible = ((safe_scroll / row_height).floor() as usize).min(total_count);
    let visible_rows = if safe_viewport <= 0.0 {
        0
    } else {
        ((safe_viewport / row_height).ceil() as usize).saturating_add(1)
    };
    let raw_end = first_visible.saturating_add(visible_rows).min(total_count);
    let start = first_visible.saturating_sub(overscan).min(raw_end);
    let end = raw_end.saturating_add(overscan).min(total_count);

    VirtualWindow {
        start,
        end,
        top_spacer_px: (start as f32) * row_height,
        bottom_spacer_px: ((total_count - end) as f32) * row_height,
    }
}

/// Props for [`VirtualList`].
#[derive(Props, Clone, PartialEq)]
pub struct VirtualListProps {
    /// Stable semantic ID for the scrollable list container.
    pub id: String,
    /// Fixed height of each row in logical CSS pixels.
    pub row_height_px: f32,
    /// Viewport height of the scroll container in logical CSS pixels.
    pub viewport_height_px: f32,
    /// Total number of items in the virtualized list.
    pub total_count: usize,
    /// Extra rows rendered above and below the visible viewport slice.
    #[props(default = 4)]
    pub overscan: usize,
    /// Optional externally managed scroll offset signal.
    #[props(default)]
    pub scroll_top: Option<Signal<f32>>,
    /// Row renderer invoked only for indices in `win.start..win.end`.
    pub render_row: Callback<usize, Element>,
}

/// Fixed-row-height virtualized list that renders only visible rows plus `overscan`.
#[component]
pub fn VirtualList(props: VirtualListProps) -> Element {
    let internal_scroll = use_signal(|| 0.0_f32);
    let mut scroll_sig = props.scroll_top.unwrap_or(internal_scroll);

    let safe_vh = if props.viewport_height_px.is_finite() && props.viewport_height_px > 0.0 {
        props.viewport_height_px
    } else {
        1.0
    };
    let win = compute_virtual_window(
        *scroll_sig.read(),
        safe_vh,
        props.row_height_px,
        props.total_count,
        props.overscan,
    );

    rsx! {
        div {
            id: "{props.id}",
            class: "virtual-list",
            style: "height: {safe_vh:.1}px;",
            onscroll: move |evt: ScrollEvent| {
                scroll_sig.set(evt.scroll_top() as f32);
            },
            if win.top_spacer_px > 0.0 {
                div {
                    class: "virtual-spacer",
                    style: "height: {win.top_spacer_px:.1}px;",
                }
            }
            for idx in win.start..win.end {
                {props.render_row.call(idx)}
            }
            if win.bottom_spacer_px > 0.0 {
                div {
                    class: "virtual-spacer",
                    style: "height: {win.bottom_spacer_px:.1}px;",
                }
            }
        }
    }
}

/// Flattened visible tree row entry rendered by [`VirtualTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualTreeNode {
    /// Stable unique node identifier.
    pub id: String,
    /// Display text for the row.
    pub label: String,
    /// Nesting depth (`0` for root rows).
    pub depth: usize,
    /// Whether this node can expand or collapse children.
    pub has_children: bool,
    /// Whether child nodes are currently expanded.
    pub expanded: bool,
    /// Whether this row is currently selected.
    pub selected: bool,
    /// Optional trailing status badge text (`"✓"`, `"!"`, `"×"`).
    pub badge: Option<String>,
    /// Optional badge tone (`"ok"`, `"warn"`, `"err"`).
    pub badge_tone: Option<String>,
}

/// Props for [`VirtualTree`].
#[derive(Props, Clone, PartialEq)]
pub struct VirtualTreeProps {
    /// Stable semantic ID for the tree container.
    pub id: String,
    /// Pre-flattened visible tree nodes.
    pub nodes: Vec<VirtualTreeNode>,
    /// Fixed height per row in logical CSS pixels.
    pub row_height_px: f32,
    /// Viewport height of the scrollable tree in logical CSS pixels.
    pub viewport_height_px: f32,
    /// Extra rows rendered above and below the visible slice.
    #[props(default = 4)]
    pub overscan: usize,
    /// Callback invoked with `node.id` when the expand/collapse disclosure is clicked.
    pub on_toggle: EventHandler<String>,
    /// Callback invoked with `node.id` when a tree row is selected.
    pub on_select: EventHandler<String>,
}

/// Fixed-row-height virtualized tree for large feature, assembly, and CAE study hierarchies.
#[component]
pub fn VirtualTree(props: VirtualTreeProps) -> Element {
    let mut scroll_sig = use_signal(|| 0.0_f32);
    let safe_vh = if props.viewport_height_px.is_finite() && props.viewport_height_px > 0.0 {
        props.viewport_height_px
    } else {
        1.0
    };
    let safe_rh = if props.row_height_px.is_finite() && props.row_height_px > 0.0 {
        props.row_height_px
    } else {
        24.0
    };
    let win = compute_virtual_window(
        *scroll_sig.read(),
        safe_vh,
        safe_rh,
        props.nodes.len(),
        props.overscan,
    );

    rsx! {
        div {
            id: "{props.id}",
            class: "virtual-list virtual-tree",
            style: "height: {safe_vh:.1}px;",
            onscroll: move |evt: ScrollEvent| {
                scroll_sig.set(evt.scroll_top() as f32);
            },
            if win.top_spacer_px > 0.0 {
                div {
                    class: "virtual-spacer",
                    style: "height: {win.top_spacer_px:.1}px;",
                }
            }
            for idx in win.start..win.end {
                if let Some(node) = props.nodes.get(idx) {
                    {
                        let node_id_toggle = node.id.clone();
                        let node_id_select = node.id.clone();
                        let indent_px = 6 + node.depth * 14;
                        let row_cls = if node.selected {
                            "virtual-tree-row selected"
                        } else {
                            "virtual-tree-row"
                        };
                        let badge_cls = match node.badge_tone.as_deref() {
                            Some("ok") => "virtual-tree-badge is-ok",
                            Some("warn") => "virtual-tree-badge is-warn",
                            Some("err") => "virtual-tree-badge is-err",
                            _ => "virtual-tree-badge",
                        };
                        rsx! {
                            div {
                                key: "vtree-{node.id}",
                                id: "{props.id}.{node.id}",
                                class: "{row_cls}",
                                style: "height: {safe_rh:.1}px; padding-left: {indent_px}px;",
                                onclick: move |_| {
                                    props.on_select.call(node_id_select.clone());
                                },
                                if node.has_children {
                                    button {
                                        class: "virtual-tree-disclosure",
                                        onclick: move |evt| {
                                            evt.stop_propagation();
                                            props.on_toggle.call(node_id_toggle.clone());
                                        },
                                        if node.expanded { "▾" } else { "▸" }
                                    }
                                } else {
                                    span { class: "virtual-tree-disclosure-spacer" }
                                }
                                span { class: "virtual-tree-label", "{node.label}" }
                                if let Some(ref badge) = node.badge {
                                    span { class: "{badge_cls}", "{badge}" }
                                }
                            }
                        }
                    }
                }
            }
            if win.bottom_spacer_px > 0.0 {
                div {
                    class: "virtual-spacer",
                    style: "height: {win.bottom_spacer_px:.1}px;",
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::compute_virtual_window;

    #[test]
    fn compute_virtual_window_handles_zero_items() {
        let w = compute_virtual_window(120.0, 240.0, 24.0, 0, 4);
        assert_eq!(w.start, 0);
        assert_eq!(w.end, 0);
        assert!((w.top_spacer_px - 0.0).abs() < 1e-4);
        assert!((w.bottom_spacer_px - 0.0).abs() < 1e-4);
    }

    #[test]
    fn compute_virtual_window_slices_5000_items_at_top_mid_and_bottom() {
        let total = 5000;
        let row_h = 24.0;
        let vp_h = 240.0;
        let overscan = 4;

        let top = compute_virtual_window(0.0, vp_h, row_h, total, overscan);
        assert_eq!(top.start, 0);
        assert_eq!(top.end, 15);
        assert!((top.top_spacer_px - 0.0).abs() < 1e-4);
        assert!((top.bottom_spacer_px - (5000 - 15) as f32 * row_h).abs() < 1e-2);

        let mid = compute_virtual_window(24_000.0, vp_h, row_h, total, overscan);
        assert_eq!(mid.start, 996);
        assert_eq!(mid.end, 1015);
        assert!((mid.top_spacer_px - 996.0 * row_h).abs() < 1e-2);
        assert!((mid.bottom_spacer_px - (5000 - 1015) as f32 * row_h).abs() < 1e-2);

        let bottom_scroll = (total as f32) * row_h - vp_h;
        let bottom = compute_virtual_window(bottom_scroll, vp_h, row_h, total, overscan);
        assert_eq!(bottom.start, 4986);
        assert_eq!(bottom.end, 5000);
        assert!((bottom.top_spacer_px - 4986.0 * row_h).abs() < 1e-2);
        assert!((bottom.bottom_spacer_px - 0.0).abs() < 1e-4);
    }

    #[test]
    fn compute_virtual_window_clamps_overscan_to_bounds() {
        let w = compute_virtual_window(48.0, 120.0, 24.0, 12, 10_000);
        assert_eq!(w.start, 0);
        assert_eq!(w.end, 12);
        assert!((w.top_spacer_px - 0.0).abs() < 1e-4);
        assert!((w.bottom_spacer_px - 0.0).abs() < 1e-4);
    }
}
