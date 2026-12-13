//! Custom Blitz UI primitives and the top-level shell overlay portal.

pub mod drag_reorder;
pub mod numeric_slider;
pub mod popover_select;
pub mod portal;
pub mod unit_expr_input;
pub mod virtual_grid;
pub mod virtual_list;

pub use drag_reorder::{
    DragReorderState, PointerDragReorder, PointerDragReorderProps, compute_drop_index,
    resolve_reorder_target,
};
pub use numeric_slider::{
    NumericSlider, NumericSliderProps, clamp_and_snap_value, format_slider_value,
    fraction_to_value, value_to_fraction,
};
pub use popover_select::{PopoverDescriptor, PopoverRegistry, PopoverSelect, PopoverSelectProps};
pub use portal::{
    OverlayPortalKind, OverlayPortalState, SelectOption, ShellOverlayPortal, clamp_popover_rect,
    filter_select_options,
};
pub use unit_expr_input::{UnitExprInput, UnitExprInputProps};
pub use virtual_grid::{
    GridCellEdit, GridColumnSpec, GridRowData, VirtualDataGrid, VirtualDataGridProps,
    next_editable_cell,
};
pub use virtual_list::{
    VirtualList, VirtualListProps, VirtualTree, VirtualTreeNode, VirtualTreeProps, VirtualWindow,
    compute_virtual_window,
};
