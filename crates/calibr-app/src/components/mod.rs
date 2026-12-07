//! Modular Dioxus Native UI components for Calibr Studio.

pub mod copilot;
pub mod icons;
pub mod inspector;
pub mod root;
pub mod sidebar;
pub mod status_bar;
pub mod tool_strip;
pub mod top_bar;
pub mod viewport;

pub use copilot::CopilotDrawer;
pub use icons::{BrandMark, CadIcon, CadIconSvg};
pub use root::{RootApp, StudioRoot, StudioRootProps};
