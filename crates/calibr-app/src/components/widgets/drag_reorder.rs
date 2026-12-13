//! Pointer-capture [`PointerDragReorder`] primitive and pure drop-index math.

use std::rc::Rc;

use blitz_traits::events::BlitzPointerId;
use dioxus_native::NodeHandle;
use dioxus_native::prelude::*;

/// Active pointer-drag state tracked by [`PointerDragReorder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DragReorderState {
    /// Original index of the item being dragged.
    pub source_idx: usize,
    /// Current insertion slot (`0..=item_count`).
    pub drop_idx: usize,
}

/// Computes the insertion slot index (`0..=item_count`) from `start_y` and `current_y`
/// across rows of fixed `row_height`.
#[must_use]
pub fn compute_drop_index(
    start_y: f32,
    current_y: f32,
    row_height: f32,
    item_count: usize,
) -> usize {
    if item_count == 0 || !row_height.is_finite() || row_height <= 0.0 {
        return 0;
    }
    let s = if start_y.is_finite() { start_y } else { 0.0 };
    let c = if current_y.is_finite() { current_y } else { s };
    let rel = c - s;
    if rel <= 0.0 {
        return 0;
    }
    let raw = (rel / row_height).round() as isize;
    raw.clamp(0, item_count as isize) as usize
}

/// Converts a `(source_idx, drop_slot)` pair into the final `(from_idx, to_idx)` move target.
#[must_use]
pub fn resolve_reorder_target(source_idx: usize, drop_slot: usize, item_count: usize) -> usize {
    if item_count == 0 {
        return 0;
    }
    let max_idx = item_count - 1;
    let target = if drop_slot > source_idx {
        drop_slot.saturating_sub(1)
    } else {
        drop_slot
    };
    target.min(max_idx)
}

/// Props for [`PointerDragReorder`].
#[derive(Props, Clone, PartialEq)]
pub struct PointerDragReorderProps {
    /// Stable semantic ID for the reorderable list container.
    pub id: String,
    /// Number of items in the reorderable list.
    pub item_count: usize,
    /// Fixed height of each row in logical CSS pixels.
    pub row_height_px: f32,
    /// Row content renderer invoked for `0..item_count`.
    pub render_row: Callback<usize, Element>,
    /// Callback invoked with `(from_idx, to_idx)` when a drag changes an item's order.
    pub on_reorder: EventHandler<(usize, usize)>,
}

/// Pointer-capture drag-reorder list primitive with a live drop-line indicator.
#[component]
pub fn PointerDragReorder(props: PointerDragReorderProps) -> Element {
    let mut container_mounted = use_signal(|| None::<Rc<MountedData>>);
    let mut drag_state = use_signal(|| None::<DragReorderState>);
    let safe_rh = if props.row_height_px.is_finite() && props.row_height_px > 0.0 {
        props.row_height_px
    } else {
        28.0
    };
    let item_count = props.item_count;
    let active_drag = *drag_state.read();

    rsx! {
        div {
            id: "{props.id}",
            class: if active_drag.is_some() {
                "drag-reorder-list is-dragging"
            } else {
                "drag-reorder-list"
            },
            onmounted: move |evt| {
                container_mounted.set(Some(evt.data()));
            },
            onpointermove: move |evt: PointerEvent| {
                let Some(cur) = *drag_state.read() else {
                    return;
                };
                let next_drop = compute_drop_index(
                    0.0,
                    evt.element_coordinates().y as f32,
                    safe_rh,
                    item_count,
                );
                if next_drop != cur.drop_idx {
                    drag_state.set(Some(DragReorderState {
                        source_idx: cur.source_idx,
                        drop_idx: next_drop,
                    }));
                }
            },
            onpointerup: move |evt: PointerEvent| {
                let Some(cur) = drag_state.write().take() else {
                    return;
                };
                if let Some(ref handle) = *container_mounted.read()
                    && let Some(nh) = handle.downcast::<NodeHandle>()
                    && let Some(pid) = BlitzPointerId::from_i32(evt.pointer_id())
                {
                    let _ = nh.release_pointer_capture(pid);
                }
                let final_slot = compute_drop_index(
                    0.0,
                    evt.element_coordinates().y as f32,
                    safe_rh,
                    item_count,
                );
                let target_idx = resolve_reorder_target(cur.source_idx, final_slot, item_count);
                if target_idx != cur.source_idx && cur.source_idx < item_count {
                    props.on_reorder.call((cur.source_idx, target_idx));
                }
            },
            for idx in 0..item_count {
                {
                    let is_source = active_drag.is_some_and(|d| d.source_idx == idx);
                    let row_cls = if is_source {
                        "drag-reorder-row dragging"
                    } else {
                        "drag-reorder-row"
                    };
                    rsx! {
                        div {
                            key: "drag-row-{idx}",
                            class: "{row_cls}",
                            style: "height: {safe_rh:.1}px;",
                            button {
                                class: "drag-reorder-handle",
                                title: "Drag to reorder",
                                onpointerdown: move |evt: PointerEvent| {
                                    evt.stop_propagation();
                                    if let Some(ref handle) = *container_mounted.read()
                                        && let Some(nh) = handle.downcast::<NodeHandle>()
                                        && let Some(pid) = BlitzPointerId::from_i32(evt.pointer_id())
                                    {
                                        let _ = nh.set_pointer_capture(pid);
                                    }
                                    drag_state.set(Some(DragReorderState {
                                        source_idx: idx,
                                        drop_idx: idx,
                                    }));
                                },
                                "⋮⋮"
                            }
                            div { class: "drag-reorder-content",
                                {props.render_row.call(idx)}
                            }
                        }
                    }
                }
            }
            if let Some(drag) = active_drag {
                {
                    let drop_y = (drag.drop_idx as f32) * safe_rh;
                    rsx! {
                        div {
                            class: "drag-reorder-drop-line",
                            style: "top: {drop_y:.1}px;",
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{compute_drop_index, resolve_reorder_target};

    #[test]
    fn compute_drop_index_clamps_and_rounds_across_rows() {
        assert_eq!(compute_drop_index(0.0, 20.0, 24.0, 0), 0);
        assert_eq!(compute_drop_index(100.0, 50.0, 24.0, 5), 0);
        assert_eq!(compute_drop_index(100.0, 105.0, 24.0, 5), 0);
        assert_eq!(compute_drop_index(100.0, 120.0, 24.0, 5), 1);
        assert_eq!(compute_drop_index(100.0, 170.0, 24.0, 5), 3);
        assert_eq!(compute_drop_index(100.0, 999.0, 24.0, 5), 5);
    }

    #[test]
    fn resolve_reorder_target_accounts_for_removed_source_slot() {
        assert_eq!(resolve_reorder_target(1, 1, 5), 1);
        assert_eq!(resolve_reorder_target(1, 2, 5), 1);
        assert_eq!(resolve_reorder_target(1, 4, 5), 3);
        assert_eq!(resolve_reorder_target(3, 0, 5), 0);
        assert_eq!(resolve_reorder_target(0, 5, 5), 4);
    }
}
