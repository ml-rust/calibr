//! Host-agnostic, `wasm32`-clean parametric CAD studio session core for Calibr.

pub mod error;
pub mod history;
pub mod samples;
pub mod session;
mod session_draw;
mod session_fea;

pub use calibr_ai::{CadCommand, CadCommandMeta, all_command_metadata};
pub use calibr_sketch::Sketch2d;
pub use calibr_view::{ShadingMode, ThemeMode};
pub use error::StudioCoreError;
pub use history::{CommandHistory, HistoryEntry};
pub use samples::{CURATED_SAMPLES, SampleSummary, StudioSample, curated_samples, find_sample};
pub use session::{SessionParameterSummary, SessionSummary, StudioCoreSession};
pub use session_fea::{FeaTransferSnapshot, WebFeaSummary};
