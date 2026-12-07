//! In-process AXP host runtime, deterministic CAD copilot capabilities,
//! thin LLM meta-tools, and optional loopback HTTP router for Calibr.

#[cfg(not(target_arch = "wasm32"))]
mod engine;
#[cfg(not(target_arch = "wasm32"))]
mod error;
#[cfg(not(target_arch = "wasm32"))]
mod llm;
#[cfg(not(target_arch = "wasm32"))]
mod meta_tools;
#[cfg(not(target_arch = "wasm32"))]
mod provider;
#[cfg(not(target_arch = "wasm32"))]
mod review;
#[cfg(not(target_arch = "wasm32"))]
mod server;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
#[cfg(not(target_arch = "wasm32"))]
mod workflows;

#[cfg(not(target_arch = "wasm32"))]
pub use engine::{
    CadSessionEngine, CommandHistory, CommitOutcome, DryRunPreview, FeaSummary, HistoryEntry,
    STATE_URI_DOCUMENT_HISTORY, STATE_URI_DRAWING_REVIEW, STATE_URI_FEATURES_TIMELINE,
    STATE_URI_PROJECT_SUMMARY, STATE_URI_SELECTION_ACTIVE, STATE_URI_SKETCH_DIAGNOSTICS,
    STATE_URI_SOLVER_STATUS, STATE_URI_TOOLING_REVIEW, STATE_URI_VIEWPORT_CAMERA,
    STATE_URI_WORKSPACE_FILES, SelectionSummary, SolverStatus,
};
#[cfg(not(target_arch = "wasm32"))]
pub use error::CalibrAxpError;
#[cfg(not(target_arch = "wasm32"))]
pub use llm::{
    ChatTurn, ConnectionTestResult, CopilotStreamEvent, LlmChatResponse, LlmConfig,
    LlmProviderPreset, RedactedSecret, test_connection, validate_base_url,
};
#[cfg(not(target_arch = "wasm32"))]
pub use meta_tools::{ArtifactSlice, CalibrAxpHost};
#[cfg(not(target_arch = "wasm32"))]
pub use provider::{CALIBR_CAPABILITY_NAMES, all_calibr_capabilities, build_calibr_provider};
#[cfg(not(target_arch = "wasm32"))]
pub use review::{
    DrawingFinding, DrawingFindingCategory, DrawingFindingSeverity, DrawingReviewReport,
    RebuildIssue, SketchIssue, ToolingReviewReport, TutorDiagnosisReport, audit_hygiene,
    diagnose_model, review_drawing, review_mold_tooling,
};
#[cfg(not(target_arch = "wasm32"))]
pub use server::build_loopback_router;
