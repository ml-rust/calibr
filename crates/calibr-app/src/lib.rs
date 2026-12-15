//! Pure-Rust Dioxus Native desktop workbench and headless screenshot suite for Calibr Studio.

pub mod assembly_diag;
pub mod automation;
pub mod cam;
pub mod components;
pub mod document;
pub mod ergo;
pub mod error;
pub mod motion;
pub mod print_preflight;
pub mod render_studio;
pub mod scenes;
pub mod screenshots;
#[cfg(feature = "video-export")]
pub mod session_recorder;
pub mod settings;
pub mod state;
pub mod studio_renderer;
pub mod study;
pub mod trajectory_compiler;
pub mod vault;
pub mod viewport_bridge;
pub mod viewport_capture;

pub use assembly_diag::{
    CONFLICT_RED_RGBA, OVERCONSTRAINED_AMBER_RGBA, build_assembly_diagnostic_overlays,
    build_assembly_diagnostic_overlays_with_bounds,
};
pub use automation::{
    AutomationServerGuard, CALIBR_LOCAL_APP_NAME, LocalEndpointManifest,
    build_studio_automation_state, compute_ui_tree, default_local_run_dir, is_automation_enabled,
    prune_stale_manifests, start_live_automation_server, start_live_automation_server_in,
    sync_automation_snapshots, ui_semantic_slug,
};
pub use cam::{CamOpEntry, CamOpKind, CamWorkbenchState};
pub use components::register_live_action_receiver;
pub use components::{
    BrandMark, CadIcon, CadIconSvg, CopilotDrawer, DetachedAssistantProps, DetachedAssistantRoot,
    RootApp, StartHub, StudioRoot, StudioRootProps,
};
pub use document::{
    CommandHistory, blank_cst_document, export_file_dialog, export_scene_with_eval_and_meshes,
    has_native_file_dialog, open_file_dialog, save_file_dialog,
};
pub use ergo::{ErgoAnalysisReport, ErgoPanelState};
pub use error::AppError;
pub use motion::{MotionJointCreateSpec, MotionJointEntry, MotionJointKind, MotionWorkbenchState};
pub use print_preflight::PrintPreflightState;
pub use render_studio::{
    RenderJobInput, RenderJobOutput, RenderQualityPreset, RenderStudioSettings, RenderStudioState,
    VIDEO_EXPORT_ENABLED, display_material_from_matlr, encode_rgba8_to_png,
    execute_path_trace_render, execute_path_trace_render_with_progress,
    render_turntable_frame_cameras, resolve_render_material_appearance,
};
pub use scenes::{ShotSpec, all_shots, default_launch_state};
pub use screenshots::{
    RenderedFontAudit, audit_rendered_font_usage, build_bundled_font_ctx,
    inspect_rendered_dom_rects, render_state_png, render_state_rgba8,
};
#[cfg(feature = "video-export")]
pub use session_recorder::{SessionRecordStats, SessionRecorder, SessionRecorderConfig};
pub use state::{
    ActiveGizmoDrag, BodyTreeRow, CommandPaletteItem, CommandPaletteState, ConnectionStatus,
    ContextMenuState, CopilotFeaComparison, CopilotMessage, CopilotPendingPatch,
    CopilotPlaybookKind, CopilotState, CopilotTab, DesignTableModalState, DimHudState,
    DocumentTabSummary, DraftingCommand, FeatureBuilderDragTarget, FeatureTreeRow, FilePromptMode,
    FilePromptState, InitialStudioState, InspectorPanel, LayoutMetrics, MakerShapeKind,
    OnboardingTutorial, OptimizeRunSummary, ParamRow, PointerButtonKind, PointerDragState,
    PopupDragMode, PopupDragState, SidebarDragItem, SimBodyMaterial, SimCollectorTarget,
    SimSetupState, SimStudyKind, SketchSessionState, StartHubSample, StudioState, ToolTraceEntry,
    ViewportLiveData, ViewportLiveSlice, WorkspaceMode, WorkspaceProfile, WorldCallout,
    compute_layout, palette_items_for_profile, start_hub_samples, start_hub_tutorials,
};
pub use studio_renderer::{
    PersistentStudioRenderer, SyntheticPointer, resolve_pointer_from_ui_tree,
};
pub use study::{
    DesignStudyInput, DesignStudyState, StudyMethodKind, execute_design_study,
    extract_study_variables_from_doc, has_configured_fea,
};
pub use trajectory_compiler::{
    CompileTrajectoryOptions, StepReport, TrajectoryReport, TrajectoryVideoMode,
    compile_trajectory, compile_trajectory_file, validate_no_magic_demo_steps,
};
pub use viewport_bridge::{
    CalibrViewportWidget, SharedViewportBridge, ViewportBridgeState, ViewportSnapshot,
    new_shared_bridge, shared_numr_wgpu_client, sync_bridge, sync_bridge_live,
};
pub use viewport_capture::{LiveViewportHost, readback_wgpu_texture_rgba8};
