//! Modular Dioxus Native UI components for Calibr Studio.

pub mod assistant;
pub mod cam_panel;
pub mod design_study_panel;
pub mod ergo_panel;
pub mod icons;
pub mod inspector;
pub mod markdown;
pub mod modals;
pub mod motion_panel;
pub mod print_preflight_panel;
pub mod render_studio_panel;
pub mod root;
pub mod sidebar;
pub mod sim_browser;
pub mod start_hub;
pub mod status_bar;
pub mod tool_strip;
pub mod top_bar;
pub mod viewport;
pub mod widgets;
pub mod workspace_rail;

pub use assistant::{CopilotDrawer, DetachedAssistantProps, DetachedAssistantRoot};
pub use icons::{BrandMark, CadIcon, CadIconSvg};
#[cfg(not(target_arch = "wasm32"))]
pub use root::register_live_action_receiver;
pub use root::{RootApp, StudioRoot, StudioRootProps};
pub use start_hub::StartHub;
pub use widgets::{
    NumericSlider, OverlayPortalState, PointerDragReorder, PopoverSelect, SelectOption,
    ShellOverlayPortal, UnitExprInput, VirtualDataGrid, VirtualList, VirtualTree,
};
