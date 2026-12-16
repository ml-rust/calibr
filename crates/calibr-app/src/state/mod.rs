//! Declarative Studio workbench state driving layout, inspectors, overlays, and 3D scene composition.

mod actions;
mod analysis;
mod assembly;
mod assistant;
mod compute;
mod configs;
mod copilot;
mod copilot_optimize;
mod copilot_types;
mod core;
mod document_io;
mod drafting;
mod evaluate;
mod explode;
mod fea;
mod fea_solve;
mod features;
mod gizmo;
mod history;
mod inspector;
mod mesh_surface;
mod palette;
mod part_types;
mod picking;
mod sheet_metal;
mod sim_types;
mod sketch;
mod start_hub;
mod studio_state;
#[cfg(test)]
mod tests;
mod tool_setup;
mod viewport_live;
mod workspace;

pub(crate) use assembly::{build_hardware_spec, clean_body_display_label, is_identity_se3};
pub use compute::ComputeRevisionStamp;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use compute::{PreparedLiveAction, execute_compute_job};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use copilot::shared_axp_tokio_rt;
pub use copilot_optimize::{
    ClosedLoopOutcome, OptimizeRunSummary, OptimizeSimOverrides, PreparedOptimizeJob,
    execute_design_optimize_job,
};
pub(crate) use copilot_optimize::{build_optimize_goal, optimize_run_summary_to_json};
#[cfg(not(target_arch = "wasm32"))]
pub use copilot_types::PersistentAssistantRuntime;
pub use copilot_types::{
    ConnectionStatus, CopilotFeaComparison, CopilotMessage, CopilotPendingPatch,
    CopilotPlaybookKind, CopilotState, CopilotTab, ToolTraceEntry, format_token_count,
};
pub(crate) use fea::collect_coplanar_extremal_faces;
pub(crate) use fea_solve::face_anchor_and_normal;
#[cfg(test)]
pub(crate) use fea_solve::face_geometry_metrics;
pub(crate) use fea_solve::{
    FeaSolveInput, FeaSolveOutput, SimMeshInput, SimMeshOutput, build_bcs_and_loads_for_candidate,
    effective_fea_target_edge_mm, execute_fea_solve, execute_sim_mesh, extract_face_anchor_for_set,
    extract_face_boundary_box,
};
pub use palette::{default_palette_items, palette_items_for_profile};
pub use part_types::{
    ActiveGizmoDrag, ActiveSketchDrag, ContextMenuState, DimHudState, DraftingCommand,
    ExplodeStepEntry, FeatureBuilderDragTarget, MakerShapeKind, SketchDimEditState,
    explode_axis_from_label, explode_axis_label,
};
pub(crate) use picking::{pixel_pick_tolerance_for, ray_for_pixel_with};
pub use sheet_metal::build_flat_pattern_dxf_string;
pub(crate) use sim_types::MassPropsCache;
pub use sim_types::{
    DesignTableModalState, MaterialCatalogEntry, MaterialLibraryModalState, SimBodyMaterial,
    SimBoltPreloadItem, SimBrowserSelection, SimCollectorTarget, SimContactItem, SimContactMode,
    SimLoadDirection, SimLoadItem, SimLoadKind, SimMeshControlItem, SimPlasticConfig,
    SimSetupState, SimSetupTab, SimSimpConfig, SimStudyKind, SimSupportItem, SimSupportKind,
    SimTargetRegion, SimThermalBcItem, SimThermalBcKind,
};
pub(crate) use sketch::{sketch_constraint_glyph_hits_parts, sketch_dim_callout_hits_parts};
pub use start_hub::{OnboardingTutorial, StartHubSample, start_hub_samples, start_hub_tutorials};
pub use studio_state::StudioState;
pub use tool_setup::{ToolSetupKind, ToolSetupState};
pub use viewport_live::{
    LiveBridgeDelta, LiveGizmoContext, LiveSketchDelta, PendingViewCubeClick, PointerButtonKind,
    PointerDragState, ViewportLiveData, ViewportLiveSlice,
};
pub use workspace::{
    AssemblyComponentRecord, BodyTreeRow, CommandPaletteItem, CommandPaletteState,
    DockResizeTarget, DocumentTabSummary, DrawingSheetConfig, FeatureBuilderKind,
    FeatureBuilderState, FeatureTreeRow, FilePromptMode, FilePromptState, InitialStudioState,
    InspectorPanel, LEFT_DOCK_MAX_PX, LEFT_DOCK_MIN_PX, LEFT_DOCK_WIDTH_PX, LayoutMetrics,
    MIN_VIEWPORT_WIDTH_PX, ParamRow, PartCollectorTarget, PendingCloseAction, PopupDragMode,
    PopupDragState, RIGHT_INSPECTOR_MAX_PX, RIGHT_INSPECTOR_MIN_PX, RIGHT_INSPECTOR_WIDTH_PX,
    STATUS_BAR_HEIGHT_PX, SidebarDragItem, SketchSessionState, TOOL_STRIP_ROW2_PX, TOP_BAR_ROW1_PX,
    WORKSPACE_RAIL_WIDTH_PX, WorkspaceMode, WorkspaceProfile, WorldCallout, compute_layout,
    responsive_dock_widths,
};
pub(crate) use workspace::{DocumentSessionSnapshot, DocumentTabEntry, scale_chrome_px};
