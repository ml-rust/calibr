//! In-process AXP host runtime, deterministic CAD copilot capabilities,
//! thin LLM meta-tools, and optional loopback HTTP router for Calibr.

#[cfg(not(target_arch = "wasm32"))]
mod activity;
#[cfg(not(target_arch = "wasm32"))]
mod controller;
#[cfg(not(target_arch = "wasm32"))]
mod engine;
#[cfg(not(target_arch = "wasm32"))]
mod error;
#[cfg(not(target_arch = "wasm32"))]
mod harness;
#[cfg(not(target_arch = "wasm32"))]
mod llm;
#[cfg(not(target_arch = "wasm32"))]
mod meta_tools;
#[cfg(not(target_arch = "wasm32"))]
mod provider;
#[cfg(not(target_arch = "wasm32"))]
mod review;
mod sanitize;
#[cfg(not(target_arch = "wasm32"))]
mod schema;
#[cfg(not(target_arch = "wasm32"))]
mod server;
#[cfg(not(target_arch = "wasm32"))]
mod state_provider;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
#[cfg(not(target_arch = "wasm32"))]
mod trajectory;
#[cfg(not(target_arch = "wasm32"))]
mod workflows;
#[cfg(not(target_arch = "wasm32"))]
mod workflows_optimize;

#[cfg(not(target_arch = "wasm32"))]
pub use activity::{
    ACTIVITY_RING_CAPACITY, ActivityBus, ActivityEvent, ActivityPhase, ActivitySnapshot, ActorKind,
    HOST_PRESENCE_URI, HUMAN_ACTIVE_TTL_MS, HostActor, HostPresence, STATE_URI_STUDIO_ACTIVITY,
    STATE_URI_STUDIO_STATE, STATE_URI_STUDIO_UI_TREE, StudioActivityStateProvider,
    StudioAutomationState, UiElementRect, UiTreeSnapshot, WindowGeometry, now_unix_ms,
};
#[cfg(not(target_arch = "wasm32"))]
pub use controller::{
    LiveActionEnvelope, LiveActionReceiver, LiveStudioController, SketchPointRef, StudioAction,
    StudioActionResult,
};
#[cfg(not(target_arch = "wasm32"))]
pub use engine::{
    ActiveViewSnapshot, CadSessionEngine, CameraCommand, CommandHistory, CommitOutcome,
    DEFAULT_DOC_SNAPSHOT_MAX_BYTES, DEFAULT_UNDO_CAPACITY, DryRunPreview, ExportSummary,
    FeaSummary, HistoryEntry, LiveEngineSync, STATE_URI_DOCUMENT_CST, STATE_URI_DOCUMENT_HISTORY,
    STATE_URI_DRAWING_REVIEW, STATE_URI_FEATURES_TIMELINE, STATE_URI_MODEL_TOPOLOGY,
    STATE_URI_PROJECT_SUMMARY, STATE_URI_SELECTION_ACTIVE, STATE_URI_SIM_STUDY,
    STATE_URI_SKETCH_DIAGNOSTICS, STATE_URI_SOLVER_STATUS, STATE_URI_TOOLING_REVIEW,
    STATE_URI_VIEWPORT_CAMERA, STATE_URI_WORKSPACE_FILES, SelectionSummary, SolverStatus,
};
#[cfg(not(target_arch = "wasm32"))]
pub use error::CalibrAxpError;
#[cfg(not(target_arch = "wasm32"))]
pub use harness::{
    ANALYST_AND_MFG_CAPABILITIES, AssistantHarness, AssistantProfile, CALIBR_ASSISTANT_PROFILE,
    CALIBR_CAD_SKILL, COMPACTION_TARGET_PERCENT, COMPACTION_TRIGGER_PERCENT, CalibrDomain,
    CompactionReport, ContextBudgetStatus, MODELER_CAPABILITIES, NarrativeMemory,
    PERSISTED_SESSION_VERSION, PersistedSession, PersistedTurn, PinnedFacts, SESSION_MAGIC,
    SHARED_TURN_TOOL_BUDGET, SessionMemory, TurnIntent, TurnIo, WORKER_MAX_ROUNDS, WorkerKind,
    build_blackboard_context, capability_to_openai_name, classify_turn_intent,
    delegate_worker_tool_schema, estimate_tokens, load_persisted_session_rkyv,
    openai_to_capability_name, project_capabilities_to_openai_tools, refresh_pinned_facts,
    save_persisted_session_rkyv, select_direct_tools_for_prompt,
};
#[cfg(not(target_arch = "wasm32"))]
pub use llm::{
    ChatTurn, ConnectionTestResult, CopilotStreamEvent, LlmChatResponse, LlmConfig,
    LlmProviderPreset, LlmUsage, RedactedSecret, test_connection, validate_base_url,
};
#[cfg(not(target_arch = "wasm32"))]
pub use meta_tools::{ArtifactSlice, CalibrAxpHost};
#[cfg(not(target_arch = "wasm32"))]
pub use provider::{
    CALIBR_CAPABILITY_NAMES, PathConfinement, all_calibr_capabilities,
    all_calibr_session_capabilities, all_calibr_session_wire_capabilities, build_calibr_provider,
    build_calibr_provider_with_options, build_calibr_provider_with_roots,
    resolve_workspace_input_path, resolve_workspace_output_path,
};
#[cfg(not(target_arch = "wasm32"))]
pub use review::{
    DrawingFinding, DrawingFindingCategory, DrawingFindingSeverity, DrawingReviewReport,
    RebuildIssue, SketchIssue, ToolingReviewReport, TutorDiagnosisReport, audit_hygiene,
    diagnose_model, review_drawing, review_mold_tooling,
};
pub use sanitize::wrap_untrusted_cad_text;
#[cfg(not(target_arch = "wasm32"))]
pub use server::{
    CALIBR_CAD_PROFILE, CALIBR_CAD_PROFILE_VERSION, CALIBR_CAD_SUPPORTED_VERSIONS,
    MAX_AXP_HTTP_BODY_BYTES, build_loopback_policy, build_loopback_policy_with_min_version,
    build_loopback_router,
};
#[cfg(not(target_arch = "wasm32"))]
pub use trajectory::{
    OnboardingTutorialSpec, StepAssertion, StepTransition, TRAJECTORY_SCHEMA_VERSION, Trajectory,
    TrajectoryCamera, TrajectoryStep, TutorialPredicate, TutorialStep, is_tutorial_control_action,
};
#[cfg(not(target_arch = "wasm32"))]
pub use workflows::{
    brep_inertia_kg_m2, compute_cam_for_eval, compute_cfd_for_eval, compute_mbd_for_eval,
    compute_mbd_for_eval_with_joints, compute_toolpath_metrics, mates_to_mbd_joints,
    resolve_solid_material_alias,
};
