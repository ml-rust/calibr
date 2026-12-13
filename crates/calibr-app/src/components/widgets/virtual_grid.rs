//! Windowed multi-column [`VirtualDataGrid`] primitive with inline cell editing.

use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Key as KbKey, NamedKey as KbNamedKey,
};
use dioxus_native::prelude::*;

use crate::components::widgets::virtual_list::compute_virtual_window;
use crate::state::StudioState;

/// Column configuration for [`VirtualDataGrid`].
#[derive(Debug, Clone, PartialEq)]
pub struct GridColumnSpec {
    /// Stable column key.
    pub key: String,
    /// Header display title.
    pub title: String,
    /// Fixed column width in logical CSS pixels.
    pub width_px: f32,
    /// Allows inline editing of cells in this column when `true`.
    pub editable: bool,
    /// Applies monospace right-aligned numeric styling when `true`.
    pub numeric: bool,
}

/// Row payload for [`VirtualDataGrid`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GridRowData {
    /// Stable row identifier.
    pub id: String,
    /// Ordered cell strings matching [`VirtualDataGridProps::columns`].
    pub cells: Vec<String>,
}

/// Inline cell edit commit payload emitted by [`VirtualDataGrid`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GridCellEdit {
    /// Zero-based row index.
    pub row_idx: usize,
    /// Zero-based column index.
    pub col_idx: usize,
    /// Stable row identifier.
    pub row_id: String,
    /// Stable column key.
    pub col_key: String,
    /// Committed cell string value.
    pub value: String,
}

/// Props for [`VirtualDataGrid`].
#[derive(Props, Clone, PartialEq)]
pub struct VirtualDataGridProps {
    /// Stable semantic ID for the data grid container.
    pub id: String,
    /// Ordered column specifications.
    pub columns: Vec<GridColumnSpec>,
    /// Ordered row data.
    pub rows: Vec<GridRowData>,
    /// Fixed row height in logical CSS pixels.
    pub row_height_px: f32,
    /// Scroll viewport height in logical CSS pixels.
    pub viewport_height_px: f32,
    /// Extra rows rendered above and below the visible slice.
    #[props(default = 4)]
    pub overscan: usize,
    /// Callback invoked when an inline cell edit is committed (`Enter`, `Tab`, or blur).
    pub on_cell_edit: EventHandler<GridCellEdit>,
    /// Optional callback invoked with `col.key` when a column header is clicked.
    #[props(default)]
    pub on_header_click: Option<EventHandler<String>>,
    /// Optional highlighted row identifier.
    #[props(default)]
    pub selected_row_id: Option<String>,
    /// Optional callback invoked with `row.id` when a row is clicked.
    #[props(default)]
    pub on_row_click: Option<EventHandler<String>>,
}

/// Computes the next or previous editable `(row_idx, col_idx)` cell coordinate.
#[must_use]
pub fn next_editable_cell(
    columns: &[GridColumnSpec],
    row_count: usize,
    row_idx: usize,
    col_idx: usize,
    reverse: bool,
) -> Option<(usize, usize)> {
    let col_count = columns.len();
    if row_count == 0 || col_count == 0 {
        return None;
    }
    let total = row_count * col_count;
    let cur = (row_idx.min(row_count - 1)) * col_count + col_idx.min(col_count - 1);
    let step: isize = if reverse { -1 } else { 1 };
    for offset in 1..=total {
        let next_linear =
            ((cur as isize) + step * (offset as isize)).rem_euclid(total as isize) as usize;
        let r = next_linear / col_count;
        let c = next_linear % col_count;
        if columns.get(c).is_some_and(|col| col.editable) {
            return Some((r, c));
        }
    }
    None
}

/// Windowed multi-column table with sticky headers, row virtualization, and inline cell editing.
#[component]
pub fn VirtualDataGrid(props: VirtualDataGridProps) -> Element {
    let state_ctx = try_consume_context::<Signal<StudioState>>();
    let mut scroll_sig = use_signal(|| 0.0_f32);
    let mut editing_cell = use_signal(|| None::<(usize, usize, String)>);

    let safe_vh = if props.viewport_height_px.is_finite() && props.viewport_height_px > 0.0 {
        props.viewport_height_px
    } else {
        1.0
    };
    let safe_rh = if props.row_height_px.is_finite() && props.row_height_px > 0.0 {
        props.row_height_px
    } else {
        26.0
    };
    let win = compute_virtual_window(
        *scroll_sig.read(),
        safe_vh,
        safe_rh,
        props.rows.len(),
        props.overscan,
    );

    let row_count = props.rows.len();
    let on_cell_edit = props.on_cell_edit;

    rsx! {
        div {
            id: "{props.id}",
            class: "virtual-grid",
            div { class: "virtual-grid-header",
                for col in &props.columns {
                    {
                        let col_key = col.key.clone();
                        let width_px = col.width_px.max(36.0);
                        let hdr_cls = if col.numeric {
                            "virtual-grid-th numeric"
                        } else {
                            "virtual-grid-th"
                        };
                        rsx! {
                            button {
                                key: "vgrid-hdr-{col.key}",
                                class: "{hdr_cls}",
                                style: "width: {width_px:.1}px;",
                                onclick: move |_| {
                                    if let Some(cb) = props.on_header_click {
                                        cb.call(col_key.clone());
                                    }
                                },
                                "{col.title}"
                            }
                        }
                    }
                }
            }
            div {
                class: "virtual-grid-body",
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
                for row_idx in win.start..win.end {
                    if let Some(row) = props.rows.get(row_idx) {
                        {
                            let row_id_click = row.id.clone();
                            let is_selected = props.selected_row_id.as_deref() == Some(row.id.as_str());
                            let row_cls = if is_selected {
                                "virtual-grid-row selected"
                            } else {
                                "virtual-grid-row"
                            };
                            rsx! {
                                div {
                                    key: "vgrid-row-{row.id}",
                                    class: "{row_cls}",
                                    style: "height: {safe_rh:.1}px;",
                                    onclick: move |_| {
                                        if let Some(cb) = props.on_row_click {
                                            cb.call(row_id_click.clone());
                                        }
                                    },
                                    for (col_idx, col) in props.columns.iter().enumerate() {
                                {
                                    let width_px = col.width_px.max(36.0);
                                    let cell_val = row.cells.get(col_idx).cloned().unwrap_or_default();
                                    let is_editing = editing_cell
                                        .read()
                                        .as_ref()
                                        .is_some_and(|(r, c, _)| *r == row_idx && *c == col_idx);
                                    let cell_cls = if col.numeric {
                                        "virtual-grid-cell numeric mono"
                                    } else {
                                        "virtual-grid-cell"
                                    };
                                    let row_id = row.id.clone();
                                    let col_key = col.key.clone();

                                    rsx! {
                                        div {
                                            key: "vgrid-cell-{row.id}-{col.key}",
                                            class: "{cell_cls}",
                                            style: "width: {width_px:.1}px;",
                                            if is_editing {
                                                {
                                                    let draft = editing_cell
                                                        .read()
                                                        .as_ref()
                                                        .map(|(_, _, v)| v.clone())
                                                        .unwrap_or_else(|| cell_val.clone());
                                                    let row_id_blur = row_id.clone();
                                                    let col_key_blur = col_key.clone();
                                                    let fwd_target = next_editable_cell(
                                                        &props.columns,
                                                        row_count,
                                                        row_idx,
                                                        col_idx,
                                                        false,
                                                    )
                                                    .map(|(nr, nc)| {
                                                        let next_val = props
                                                            .rows
                                                            .get(nr)
                                                            .and_then(|r| r.cells.get(nc))
                                                            .cloned()
                                                            .unwrap_or_default();
                                                        (nr, nc, next_val)
                                                    });
                                                    let rev_target = next_editable_cell(
                                                        &props.columns,
                                                        row_count,
                                                        row_idx,
                                                        col_idx,
                                                        true,
                                                    )
                                                    .map(|(nr, nc)| {
                                                        let next_val = props
                                                            .rows
                                                            .get(nr)
                                                            .and_then(|r| r.cells.get(nc))
                                                            .cloned()
                                                            .unwrap_or_default();
                                                        (nr, nc, next_val)
                                                    });
                                                    rsx! {
                                                        input {
                                                            class: if col.numeric {
                                                                "virtual-grid-input numeric mono"
                                                            } else {
                                                                "virtual-grid-input"
                                                            },
                                                            r#type: "text",
                                                            value: "{draft}",
                                                            onfocus: move |_| {
                                                                if let Some(mut s) = state_ctx {
                                                                    s.write().text_input_focused = true;
                                                                }
                                                            },
                                                            onblur: move |_| {
                                                                if let Some(mut s) = state_ctx {
                                                                    s.write().text_input_focused = false;
                                                                }
                                                                let is_same_cell = editing_cell
                                                                    .read()
                                                                    .as_ref()
                                                                    .is_some_and(|(r, c, _)| {
                                                                        *r == row_idx && *c == col_idx
                                                                    });
                                                                if is_same_cell
                                                                    && let Some((_, _, val)) =
                                                                        editing_cell.write().take()
                                                                {
                                                                    on_cell_edit.call(GridCellEdit {
                                                                        row_idx,
                                                                        col_idx,
                                                                        row_id: row_id_blur.clone(),
                                                                        col_key: col_key_blur.clone(),
                                                                        value: val,
                                                                    });
                                                                }
                                                            },
                                                            oninput: move |evt: FormEvent| {
                                                                let next_val = evt.value();
                                                                editing_cell.set(Some((row_idx, col_idx, next_val)));
                                                            },
                                                            onkeydown: move |evt: KeyboardEvent| {
                                                                match evt.key() {
                                                                    KbKey::Named(KbNamedKey::Enter) => {
                                                                        evt.prevent_default();
                                                                        if let Some((_, _, val)) = editing_cell.write().take() {
                                                                            if let Some(mut s) = state_ctx {
                                                                                s.write().text_input_focused = false;
                                                                            }
                                                                            on_cell_edit.call(GridCellEdit {
                                                                                row_idx,
                                                                                col_idx,
                                                                                row_id: row_id.clone(),
                                                                                col_key: col_key.clone(),
                                                                                value: val,
                                                                            });
                                                                        }
                                                                    }
                                                                    KbKey::Named(KbNamedKey::Escape) => {
                                                                        evt.prevent_default();
                                                                        editing_cell.set(None);
                                                                        if let Some(mut s) = state_ctx {
                                                                            s.write().text_input_focused = false;
                                                                        }
                                                                    }
                                                                    KbKey::Named(KbNamedKey::Tab) => {
                                                                        evt.prevent_default();
                                                                        let reverse = evt.modifiers().shift();
                                                                        if let Some((_, _, val)) = editing_cell.write().take() {
                                                                            on_cell_edit.call(GridCellEdit {
                                                                                row_idx,
                                                                                col_idx,
                                                                                row_id: row_id.clone(),
                                                                                col_key: col_key.clone(),
                                                                                value: val,
                                                                            });
                                                                        }
                                                                        let target = if reverse {
                                                                            rev_target.clone()
                                                                        } else {
                                                                            fwd_target.clone()
                                                                        };
                                                                        if let Some((nr, nc, next_val)) = target {
                                                                            editing_cell.set(Some((nr, nc, next_val)));
                                                                        } else if let Some(mut s) = state_ctx {
                                                                            s.write().text_input_focused = false;
                                                                        }
                                                                    }
                                                                    _ => {}
                                                                }
                                                            },
                                                        }
                                                    }
                                                }
                                            } else if col.editable {
                                                button {
                                                    class: "virtual-grid-cell-btn",
                                                    onclick: move |_| {
                                                        editing_cell.set(Some((
                                                            row_idx,
                                                            col_idx,
                                                            cell_val.clone(),
                                                        )));
                                                    },
                                                    "{cell_val}"
                                                }
                                            } else {
                                                span { class: "virtual-grid-cell-text", "{cell_val}" }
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
                if win.bottom_spacer_px > 0.0 {
                    div {
                        class: "virtual-spacer",
                        style: "height: {win.bottom_spacer_px:.1}px;",
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GridColumnSpec, next_editable_cell};

    #[test]
    fn next_editable_cell_cycles_forward_and_backward_skipping_readonly_columns() {
        let cols = vec![
            GridColumnSpec {
                key: "name".into(),
                title: "Name".into(),
                width_px: 100.0,
                editable: false,
                numeric: false,
            },
            GridColumnSpec {
                key: "expr".into(),
                title: "Expr".into(),
                width_px: 80.0,
                editable: true,
                numeric: true,
            },
            GridColumnSpec {
                key: "unit".into(),
                title: "Unit".into(),
                width_px: 48.0,
                editable: false,
                numeric: false,
            },
        ];

        assert_eq!(next_editable_cell(&cols, 3, 0, 1, false), Some((1, 1)));
        assert_eq!(next_editable_cell(&cols, 3, 2, 1, false), Some((0, 1)));
        assert_eq!(next_editable_cell(&cols, 3, 0, 1, true), Some((2, 1)));
    }
}
