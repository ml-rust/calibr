//! Pure-Rust Calibr Studio UI compositor, vector CAD icon system, and headless screenshot suite.

pub mod chrome;
pub mod error;
pub mod font;
pub mod icons;
pub mod scenes;
pub mod state;

pub use chrome::{LayoutMetrics, compute_layout, render_studio_frame};
pub use error::AppError;
pub use font::{FontSet, TextMetrics, TextStyle, measure_text, shared_fonts};
pub use icons::{CadIcon, draw_brand_mark, draw_icon};
pub use scenes::{ShotSpec, all_shots};
pub use state::{
    BodyTreeRow, CommandPaletteItem, CommandPaletteState, FeatureTreeRow, InspectorPanel, ParamRow,
    StudioState, WorkspaceMode, WorldCallout,
};
