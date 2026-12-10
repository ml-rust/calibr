//! Pure-Rust Dioxus Native desktop workbench and headless screenshot suite for Calibr Studio.

pub mod assembly_diag;
#[cfg(not(target_arch = "wasm32"))]
pub mod automation;
pub mod components;
pub mod document;
pub mod ergo;
pub mod error;
pub mod print_preflight;
pub mod render_studio;
pub mod scenes;
pub mod screenshots;
pub mod settings;
pub mod state;
pub mod study;
pub mod vault;
pub mod viewport_bridge;

pub use assembly_diag::{
    CONFLICT_RED_RGBA, OVERCONSTRAINED_AMBER_RGBA, build_assembly_diagnostic_overlays,
    build_assembly_diagnostic_overlays_with_bounds,
};
#[cfg(not(target_arch = "wasm32"))]
pub use automation::{
    AutomationManifest, AutomationServerGuard, automation_run_dir, build_studio_automation_state,
    compute_ui_tree, is_automation_enabled, latest_manifest_path, start_automation_server,
    start_automation_server_in, start_live_automation_server, start_live_automation_server_in,
    sync_automation_snapshots, ui_semantic_slug,
};
#[cfg(not(target_arch = "wasm32"))]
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
pub use print_preflight::PrintPreflightState;
pub use render_studio::{
    RenderJobInput, RenderJobOutput, RenderQualityPreset, RenderStudioSettings, RenderStudioState,
    VIDEO_EXPORT_ENABLED, display_material_from_matlr, encode_rgba8_to_png,
    execute_path_trace_render, render_turntable_frame_cameras, resolve_render_material_appearance,
};
pub use scenes::{ShotSpec, all_shots, default_launch_state};
pub use screenshots::{
    RenderedFontAudit, audit_rendered_font_usage, build_bundled_font_ctx,
    inspect_rendered_dom_rects, render_state_png, render_state_rgba8,
};
pub use state::{
    ActiveGizmoDrag, BodyTreeRow, CommandPaletteItem, CommandPaletteState, ConnectionStatus,
    ContextMenuState, CopilotMessage, CopilotPendingPatch, CopilotPlaybookKind, CopilotState,
    CopilotTab, DimHudState, DraftingCommand, FeatureTreeRow, FilePromptMode, FilePromptState,
    InitialStudioState, InspectorPanel, LayoutMetrics, MakerShapeKind, OnboardingTutorial,
    ParamRow, PopupDragMode, PopupDragState, SidebarDragItem, SimSetupState, SimStudyKind,
    StartHubSample, StudioState, ToolTraceEntry, WorkspaceMode, WorkspaceProfile, WorldCallout,
    compute_layout, palette_items_for_profile, start_hub_samples, start_hub_tutorials,
};
pub use study::{
    DesignStudyInput, DesignStudyState, StudyMethodKind, execute_design_study,
    extract_study_variables_from_doc, has_configured_fea,
};
pub use viewport_bridge::{
    CalibrViewportWidget, SharedViewportBridge, ViewportBridgeState, ViewportSnapshot,
    new_shared_bridge, shared_numr_wgpu_client, sync_bridge,
};
