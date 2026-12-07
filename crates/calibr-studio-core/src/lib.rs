//! Host-agnostic, `wasm32`-clean parametric CAD studio session core for Calibr.

pub mod error;
pub mod history;
pub mod session;

pub use calibr_ai::{CadCommand, CadCommandMeta, all_command_metadata};
pub use calibr_sketch::Sketch2d;
pub use calibr_view::ShadingMode;
pub use error::StudioCoreError;
pub use history::{CommandHistory, HistoryEntry};
pub use session::StudioCoreSession;
