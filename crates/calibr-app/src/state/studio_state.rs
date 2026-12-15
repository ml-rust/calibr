//! The `StudioState` struct and its default construction.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use cadr::brep::{BrepModel, SolidId};
use cadr::mesh::HalfEdgeMesh;
use calibr::assembly::{
    BomKind, BomTable, InstanceId, InterferenceReport, KinematicJoint, MateSpec, Se3,
};
use calibr::features::{PartEvaluation, RegenCacheStats};
use calibr::model::{BodyId, ConfigId, ContentHash, CstDocument, LifecycleState, ModelStore};
use calibr::sketch::{IconCullConfig, Sketch2d, SketchConstraintId, SketchSegmentId};
use calibr::view::{
    CadScene, GizmoHandle, GpuOverlayLine3d, MeasurePrecision, MeasureResult, NavPreset,
    OverlayScene, PickHit, SceneBvh, ThemeMode,
};
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::{ActivityBus, CalibrAxpHost, LiveStudioController};

use super::{
    ActiveGizmoDrag, ActiveSketchDrag, AssemblyComponentRecord, BodyTreeRow, CommandPaletteState,
    ContextMenuState, CopilotState, DesignTableModalState, DimHudState, DockResizeTarget,
    DocumentTabEntry, DrawingSheetConfig, ExplodeStepEntry, FeatureTreeRow, FilePromptState,
    InspectorPanel, LEFT_DOCK_MAX_PX, LEFT_DOCK_MIN_PX, MassPropsCache, MaterialLibraryModalState,
    OnboardingTutorial, ParamRow, PartCollectorTarget, PersistentAssistantRuntime,
    RIGHT_INSPECTOR_MAX_PX, RIGHT_INSPECTOR_MIN_PX, SidebarDragItem, SimCollectorTarget,
    SimSetupState, SketchDimEditState, SketchSessionState, WorkspaceMode, WorkspaceProfile,
    WorldCallout,
};
use crate::components::icons::CadIcon;
use crate::document::{CommandHistory, ImportedFileResult, SessionCacheFileGuard};
use crate::error::AppError;

/// Cached `(sketch_revision, remaining_dof)` for `build_axp_active_view_snapshot`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) type SketchDofCache = Arc<std::sync::Mutex<Option<(u64, Option<usize>)>>>;

/// Complete declarative state required to drive Calibr Studio UI and 3D viewport composition.
#[derive(Debug, Clone)]
pub struct StudioState {
    /// Document filename or title displayed in Row 1.
    pub doc_title: String,
    /// Engineering release lifecycle state (`InWork`, `InReview`, `Released`, `Obsolete`).
    pub lifecycle: LifecycleState,
    /// Available `FamilyTable` configuration names.
    pub configs: Vec<String>,
    /// Active selected configuration name.
    pub active_config: String,
    /// Active resolved `FamilyTable` configuration identifier, if any.
    pub active_config_id: Option<ConfigId>,
    /// Baseline CST document snapshot used for real `calibr::ai::diff_documents` comparisons.
    pub baseline_doc: CstDocument,
    /// Active workspace tab (`Part`, `Sketch`, `Assembly`, `Drawing`, `SheetMetal`, `Sim`, `Inspect`).
    pub workspace: WorkspaceMode,
    /// Active modal contextual sketch session, storing the parent workbench to restore on exit.
    pub sketch_session: Option<SketchSessionState>,
    /// Open document tabs in the center TopBar strip (`session` is `None` for `active_tab_idx`).
    pub(crate) open_tabs: Vec<DocumentTabEntry>,
    /// Zero-based index of the currently active document tab inside `open_tabs`.
    pub active_tab_idx: usize,
    /// Monotonic tab identifier allocator.
    pub(crate) next_tab_id: u64,
    /// Active workflow profile (`Mcad`, `Direct`, `Maker`, `Drafting2d`, `SimCam`, `Viz`).
    pub active_profile: WorkspaceProfile,
    /// Object snap toggle (`F3`) for 2D drafting and sketching.
    pub osnap_enabled: bool,
    /// Orthogonal cursor lock toggle (`F8`) for 2D drafting and sketching.
    pub ortho_enabled: bool,
    /// Current text inside the compact bottom 2D command bar.
    pub drafting_command_input: String,
    /// Ordered history of dispatched 2D drafting commands.
    pub drafting_command_log: Vec<String>,
    /// Paper-space drawing sheet configurations (`Sheet 1`, `Sheet 2`, ...).
    pub paper_sheets: Vec<DrawingSheetConfig>,
    /// Active zero-based index into `paper_sheets`.
    pub active_sheet_index: usize,
    /// Active tab section inside `InspectorPanel::DrawingSetup` (`"Views"`, `"Section"`, `"Dimensions"`, `"Title Block"`).
    pub drawing_setup_tab: String,
    /// Body IDs currently marked with the subtractive Hole role in Maker mode.
    pub hole_bodies: BTreeSet<u64>,
    /// Active tool button highlighted in Row 2.
    pub active_tool: Option<CadIcon>,
    /// UI and viewport color theme (`Dark` or `Light`).
    pub theme: ThemeMode,
    /// Collapses docks and secondary toolbars so canvas occupies `>= 94%` (`Z` toggle).
    pub zen_mode: bool,
    /// Left dock visibility flag (`244 px` when open, `0 px` when closed or zen).
    pub left_dock_open: bool,
    /// User-configured left Browser dock width (`240..=480 px`), or `None` for responsive default.
    pub left_dock_width_px: Option<u32>,
    /// User-configured right Inspector dock width (`300..=520 px`), or `None` for responsive default.
    pub right_inspector_width_px: Option<u32>,
    /// Active pointer-drag dock resize target, if any.
    pub active_dock_resize: Option<DockResizeTarget>,
    /// Contextual right inspector state (`Hidden` when idle = `0 px`).
    pub inspector: InspectorPanel,
    /// `true` after explicitly closing the contextual Body/Sketch inspector until selection or mode changes.
    pub(crate) inspector_dismissed: bool,
    /// Active `Ctrl+K` fuzzy command palette `(query, results)` overlay.
    pub command_palette: Option<CommandPaletteState>,
    /// Active hover tooltip `(icon, title, shortcut, description)` overlay.
    pub tooltip: Option<(CadIcon, String, String, String)>,
    /// Empty startup hub & new-document template modal toggle.
    pub startup_modal: bool,
    /// Suppression cascade warning dialog `(blocked_feature, dependent_features)`.
    pub cascade_dialog: Option<(String, Vec<String>)>,
    /// Blocked feature ID and active dependent IDs paired with `cascade_dialog` for `Suppress Dependents`.
    pub cascade_blocked_feature: Option<(u64, Vec<u64>)>,
    /// Bottom notification pill `(is_error, message)`.
    pub toast: Option<(bool, String)>,
    /// Zero-based index inside `features` after which the orange `RollbackCursor` bar is drawn.
    pub rollback_index: Option<usize>,
    /// Ordered feature rows shown in the Left Dock and bottom timeline.
    pub features: Vec<FeatureTreeRow>,
    /// Solid and open-surface bodies listed in the Left Dock.
    pub bodies: Vec<BodyTreeRow>,
    /// Body IDs currently collapsed in the Left Dock per-body feature tree (empty = all expanded).
    pub collapsed_bodies: BTreeSet<u64>,
    /// Feature IDs currently collapsed in `sidebar.features.tree` (empty = all expanded).
    pub collapsed_features: BTreeSet<u64>,
    /// Active inline feature-rename draft `(feature_id, draft_name)` in `sidebar.features.tree`.
    pub renaming_feature: Option<(u64, String)>,
    /// Feature ID currently hovered in `sidebar.features.tree` for parent/child highlight.
    pub hovered_feature_id: Option<u64>,
    /// Parametric variables listed in the Left Dock.
    pub params: Vec<ParamRow>,
    /// Compact sketch DOF or conflict status string rendered in the status strip.
    pub sketch_dof_label: String,
    /// Active mouse/trackpad viewport navigation binding preset.
    pub nav_preset: NavPreset,
    /// Inverts scroll-wheel zoom direction when `true` (default `false`: scroll up zooms in).
    pub invert_scroll_zoom: bool,
    /// Measured viewport render timing readout rendered in the status strip.
    pub fps_label: String,
    /// Active selection summary rendered on the right of the status strip.
    pub selection_label: String,
    /// Document default display unit (`mm`, `in`, `m`).
    pub unit_label: String,
    /// Complete 3D scene graph, camera, shading mode, section planes, and B-Rep highlights.
    pub scene: CadScene,
    /// Pre-populated custom 2D viewport overlay primitives.
    pub overlay: OverlayScene,
    /// Opens the top-right Shading Mode dropdown list when `true`.
    pub active_mode_pill_open: bool,
    /// Opens the bottom Nav Preset selector popup when `true`.
    pub nav_menu_open: bool,
    /// Semantic ID of a `PopoverSelect` currently forced open via declarative `StudioState`.
    pub open_popover_id: Option<String>,
    /// Logical UI DPI scale factor (`1.0` for 100%, `1.5` for 150%).
    pub dpi_scale: f32,
    /// Optional live `Sketch2d` automatically projected onto `viewport_rect` during compositing.
    pub active_sketch: Option<(Sketch2d, IconCullConfig)>,
    /// Optional 3D measurement probes projected onto `viewport_rect` during compositing.
    pub active_measures: Vec<(MeasureResult, MeasurePrecision)>,
    /// Optional 3D world coordinate where an RGB direct-edit triad gizmo should be projected.
    pub world_triad_anchor: Option<[f64; 3]>,
    /// World-anchored dimension callouts `(world_a, world_b, world_text_pos, label)` projected at render time.
    pub world_callouts: Vec<WorldCallout>,
    /// World-anchored dimension callouts with explicit normalized sRGB RGBA colors.
    pub colored_callouts: Vec<(WorldCallout, [f32; 4])>,
    /// World-space dashed witness/extension line segments `(world_a, world_b, color)`.
    pub witness_lines: Vec<([f64; 3], [f64; 3], [f32; 4])>,
    /// Optional formatted mass/volume/area summary displayed alongside Measure/Inspect views.
    pub mass_summary: Option<String>,
    /// Highlights the top-right ViewCube frame to visualize pointer hover focus.
    pub viewcube_hovered: bool,
    /// Displays calibrated contrast & DPI calibration swatches inside the viewport.
    pub show_contrast_matrix: bool,
    /// Monotonic revision counter bumped on every viewport visual change.
    pub scene_revision: u64,
    /// Monotonic revision counter bumped only when 3D geometry changes (gates `SceneBvh` & mass-props cache).
    pub geometry_revision: u64,
    /// Monotonic revision counter bumped when 2D sketch or overlay geometry changes.
    pub sketch_revision: u64,
    /// Monotonic revision counter bumped only on dock, panel, workspace, tab, zoom, or viewport-size layout changes.
    pub layout_revision: u64,
    /// Last reported physical viewport pixel dimensions `(width, height)`.
    pub viewport_size: (u32, u32),
    /// Real measured duration of the most recent viewport render in milliseconds.
    pub last_render_ms: Option<f64>,
    /// Real `CstDocument` undo/redo patch history, dirty flag, file path, and WAL recovery buffer.
    pub history: CommandHistory,
    /// Session-scoped `redb`-backed [`ModelStore`] used by `evaluate_document_with_store` for cached regen & undo/redo.
    pub cache_store: Option<Arc<ModelStore>>,
    /// Drop guard that deletes the temporary session `.redb` file once the database closes.
    pub(crate) cache_store_guard: Option<Arc<SessionCacheFileGuard>>,
    /// Most recent live parametric B-Rep [`PartEvaluation`] synchronized into `scene`.
    pub last_eval: Option<Arc<PartEvaluation>>,
    /// BLAKE3 digest of the last applied [`PartEvaluation`] (gates scene mesh & BVH rebuilds).
    pub last_eval_digest: Option<ContentHash>,
    /// Real measured parametric rebuild duration in milliseconds from `evaluate_document_with_store`.
    pub last_regen_ms: Option<f64>,
    /// Cache hit/miss statistics recorded by the most recent `evaluate_document_with_store` call.
    pub last_cache_stats: Option<RegenCacheStats>,
    /// Floating viewport numeric/expression HUD (`Tab` between dims, `Enter` commit).
    pub dim_hud: Option<DimHudState>,
    /// Floating viewport right-click context menu state.
    pub context_menu: Option<ContextMenuState>,
    /// Active pure-Rust Open / Save file path prompt dialog.
    pub file_prompt: Option<FilePromptState>,
    /// File path currently hovered over the window during drag-and-drop.
    pub hovered_file: Option<PathBuf>,
    /// Dirty-close confirmation guard modal shown when closing with unsaved edits.
    pub dirty_close_prompt: bool,
    /// Deferred close target (`CloseTab(idx)` or `ExitWindow`) awaiting dirty-close confirmation.
    pub pending_close_action: Option<super::PendingCloseAction>,
    /// Signals the native window event loop to exit cleanly after confirming or discarding edits.
    pub pending_window_exit: bool,
    /// Currently isolated body identifier (all other bodies hidden), if any.
    pub isolated_body: Option<BodyId>,
    /// Captured per-body visibility flags saved before entering isolate mode so un-isolating restores prior hidden states.
    pub pre_isolation_visibility: BTreeMap<BodyId, bool>,
    /// Currently isolated assembly instance identifier mapped to an isolated body, if any.
    pub isolated_instance: Option<InstanceId>,
    /// `true` while a non-blocking background file import task is running.
    pub import_in_progress: bool,
    /// Staged result completed by [`Self::spawn_background_import`].
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::type_complexity)]
    pub(crate) pending_import_result:
        Arc<std::sync::Mutex<Option<(PathBuf, Result<ImportedFileResult, AppError>)>>>,
    /// Editable output filesystem path used by `InspectorPanel::ExportModal`.
    pub export_path: String,
    /// Most recent ray-pick hit stack ordered for `Select Other` scroll cycling.
    pub last_pick_hits: Vec<PickHit>,
    /// Active index into `last_pick_hits` for `Select Other` cycling.
    pub last_pick_index: usize,
    /// Configurable structural FEA setup (element order, material, supports, and loads).
    pub sim_setup: SimSetupState,
    /// Transient modal state for the 2-pane Material Library picker.
    pub material_library_modal: MaterialLibraryModalState,
    /// Transient modal state for the FamilyTable Design Table editor.
    pub design_table_modal: DesignTableModalState,
    /// Active Class B face-selection collector in `InspectorPanel::SimSetup`, if any.
    pub active_sim_collector: Option<SimCollectorTarget>,
    /// Active Class B B-Rep selection collector in `FeatureBuilder` or `ToolSetup`, if any.
    pub active_part_collector: Option<PartCollectorTarget>,
    /// `true` when Sketch mode is waiting for the user to pick a 3D datum plane (`XY`/`XZ`/`YZ`) or planar face.
    pub pending_sketch_plane_pick: bool,
    /// Signed normal offset in millimetres applied when picking a datum plane for a new sketch.
    pub sketch_plane_offset_mm: f64,
    /// Interactive parametric Design Study & Multi-Objective Optimization state.
    pub design_study: crate::study::DesignStudyState,
    /// Interactive Render Studio state (HDRI lighting, lens DOF, materials, progressive path tracing).
    pub render_studio: crate::render_studio::RenderStudioState,
    /// Interactive Ergonomic Analysis state (ANSUR II manikin, arm IK, reach, sightline, RULA/REBA/NIOSH).
    pub ergo: crate::ergo::ErgoPanelState,
    /// Interactive 3D Print Pre-Flight configuration and latest verification report.
    pub print_preflight: crate::print_preflight::PrintPreflightState,
    /// Interactive CNC CAM Workbench state (stock, WCS, tool library, operations, dexel grid, G-code).
    pub cam: crate::cam::CamWorkbenchState,
    /// Interactive Motion / MBD Workbench state (joints/drivers, solver config, trajectory, playback).
    pub motion: crate::motion::MotionWorkbenchState,
    /// Active 3D world-space overlay line segments (sketch, measure, and FEA load/support arrows).
    pub overlay_3d_lines: Vec<GpuOverlayLine3d>,
    /// Extracted Tet4/Tet10 surface boundary triangle edges rendered while pre-solve FEA mesh is active.
    pub sim_mesh_wireframe_lines: Vec<([f32; 3], [f32; 3])>,
    /// Active pickable 3D direct-manipulation gizmo handles rendered in the viewport.
    pub active_gizmo_handles: Vec<GizmoHandle>,
    /// Active interactive 3D gizmo drag session, if a handle is currently being dragged.
    pub active_gizmo_drag: Option<ActiveGizmoDrag>,
    /// First-click 2D anchor point `[u, v]` for interactive canvas sketching.
    pub sketch_draw_anchor: Option<[f64; 2]>,
    /// Live 2D cursor hover coordinate `[u, v]` on the active sketch plane for snap crosshair and rubber-band preview.
    pub sketch_hover_point: Option<[f64; 2]>,
    /// Accumulated freehand stylus/pointer stroke samples `[u, v]` for `fit_scribble_nurbs`.
    pub sketch_scribble_points: Vec<[f64; 2]>,
    /// Active interactive 2D sketch point drag session (`drag_solve`).
    pub active_sketch_drag: Option<ActiveSketchDrag>,
    /// Selected 2D sketch segment IDs in the active sketch.
    pub selected_sketch_segments: BTreeSet<SketchSegmentId>,
    /// Selected 2D sketch constraint ID (for glyph highlight and `Delete` removal).
    pub selected_sketch_constraint: Option<SketchConstraintId>,
    /// Hovered 2D sketch constraint ID (badge or dimension callout).
    pub hovered_sketch_constraint: Option<SketchConstraintId>,
    /// Inline dimension callout editor (`sketch.dim_edit`) popover state.
    pub sketch_dim_edit: Option<SketchDimEditState>,
    /// When `true`, newly drawn sketch segments are marked as construction geometry.
    pub sketch_construction_mode: bool,
    /// Side count (`>= 3`) used by interactive regular Polygon sketching.
    pub sketch_polygon_sides: u32,
    /// End radius in millimetres used by interactive Slot sketching.
    pub sketch_slot_radius_mm: f64,
    /// Undo snapshots for the active 2D sketch session.
    pub sketch_undo_stack: Vec<Sketch2d>,
    /// Redo snapshots for the active 2D sketch session.
    pub sketch_redo_stack: Vec<Sketch2d>,
    /// Editable half-edge triangle meshes keyed by imported mesh [`BodyId`].
    pub mesh_bodies: BTreeMap<BodyId, HalfEdgeMesh>,
    /// Analytic/NURBS B-Rep models converted from imported mesh bodies for STEP/IGES export.
    pub converted_brep_bodies: BTreeMap<BodyId, (BrepModel, Option<SolidId>)>,
    /// Toggleable floating AI-native Assistant state (`Chat`, `Playbooks`, `Settings`, `@mentions`, `dry_run` preview).
    pub copilot: CopilotState,
    /// Persistent in-process `CalibrAxpHost` + `AssistantHarness` runtime shared across turns.
    #[cfg(not(target_arch = "wasm32"))]
    pub assistant_runtime: Arc<tokio::sync::Mutex<Option<PersistentAssistantRuntime>>>,
    /// Shared in-process `CalibrAxpHost` per Studio process (loopback, Assistant, playbooks).
    #[cfg(not(target_arch = "wasm32"))]
    pub axp_host: Option<Arc<CalibrAxpHost>>,
    /// Live viewport bridge shared with [`CalibrViewportWidget`] and [`LiveViewportHost`].
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) viewport_bridge: Option<crate::viewport_bridge::SharedViewportBridge>,
    /// In-process real-time activity bus (exposed over loopback only when `--automation` / `CALIBR_AUTOMATION=1` is active).
    #[cfg(not(target_arch = "wasm32"))]
    pub activity_bus: Arc<ActivityBus>,
    /// Optional live Studio controller handle forwarded to in-process AXP hosts and loopback servers.
    #[cfg(not(target_arch = "wasm32"))]
    pub live_controller: Option<LiveStudioController>,
    /// `true` only when `--automation` or `CALIBR_AUTOMATION=1` is active.
    pub automation_enabled: bool,
    /// Cached desktop window geometry for zero-allocation automation snapshot updates.
    #[cfg(not(target_arch = "wasm32"))]
    pub automation_window_geometry: Arc<std::sync::Mutex<Option<calibr_axp::WindowGeometry>>>,
    /// Measured Blitz DOM client bounding rects `[x, y, w, h]` in logical CSS pixels keyed by
    /// semantic UI element ID (e.g., `"workspace.drawing"`, `"tool.extrude"`).
    #[cfg(not(target_arch = "wasm32"))]
    pub live_dom_rects: Arc<std::sync::Mutex<BTreeMap<String, [f32; 4]>>>,
    /// Cached `(sketch_revision, remaining_dof)` for `build_axp_active_view_snapshot`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) cached_sketch_dof: SketchDofCache,
    /// Active sidebar entity being dragged toward the Assistant chat drop zone, if any.
    pub sidebar_drag_item: Option<SidebarDragItem>,
    /// `true` while any text/URL/key `<input>` has keyboard focus (suppresses single-key CAD shortcuts).
    pub text_input_focused: bool,
    /// Semantic ID of a programmatically focused input control (drives Class A `.focused` ring).
    pub focused_semantic_id: Option<String>,
    /// Full-overlay Start / Home Hub visibility (`false` by default for headless shot parity).
    pub show_start_hub: bool,
    /// Most-recently-used file paths or sample titles displayed in the Start Hub.
    pub recent_files: Vec<String>,
    /// Whether uncommitted WAL crash-recovery edits are available to restore from the Start Hub.
    pub wal_recovery_available: bool,
    /// Active interactive step-by-step CST onboarding tutorial, if any.
    pub active_tutorial: Option<OnboardingTutorial>,
    /// Whether the Assembly exploded view offset transform is active.
    pub exploded_view: bool,
    /// Non-CST assembly components inserted from `.calibr`/`.step` or `calibr_assembly::hardware`.
    pub assembly_components: BTreeMap<BodyId, AssemblyComponentRecord>,
    /// Persistent solved `SE(3)` transforms per assembly body/instance applied across re-eval.
    pub assembly_instance_transforms: BTreeMap<BodyId, Se3>,
    /// Active BOM classification view (`Engineering` vs `Manufacturing`).
    pub assembly_bom_kind: BomKind,
    /// Most recent generated BOM table displayed in `InspectorPanel::AssemblyBom`.
    pub assembly_last_bom: Option<BomTable>,
    /// Most recent interference/clearance report displayed in `InspectorPanel::AssemblyInterference`.
    pub assembly_last_interference: Option<InterferenceReport>,
    /// Active assembly mate specifications tracked for live residual and conflict diagnostics.
    pub assembly_mates: Vec<MateSpec>,
    /// Explicit parent-child kinematic joints tracked for assembly motion driving and URDF export.
    pub assembly_joints: Vec<KinematicJoint>,
    /// Captured initial scene body meshes and baseline transforms before kinematic joint stepping.
    pub(crate) kinematic_base_meshes: BTreeMap<BodyId, (cadr::brep::TessellatedMesh, Se3)>,
    /// Applied per-body world translation offsets `[dx, dy, dz]` when `exploded_view` is active.
    pub exploded_offsets: BTreeMap<BodyId, [f64; 3]>,
    /// Captured assembled vertex positions per body before applying exploded-view offsets (zero float drift).
    pub exploded_base_positions: BTreeMap<BodyId, Vec<[f64; 3]>>,
    /// Ordered Assembly exploded-view extraction steps.
    pub explode_steps: Vec<ExplodeStepEntry>,
    /// Normalized exploded-view factor (`0.0..=1.0`, driving the `0–100%` slider).
    pub explode_factor: f64,
    /// Currently selected exploded-view step identifier in the Inspector list, if any.
    pub explode_selected_step: Option<usize>,
    /// Draft body identifier (`BodyId.0`) in the manual Exploded View step editor.
    pub explode_draft_body_id: Option<u64>,
    /// Draft cardinal axis pill (`"+X"`, `"-X"`, `"+Y"`, `"-Y"`, `"+Z"`, `"-Z"`).
    pub explode_draft_axis: String,
    /// Draft extraction distance in millimetres for the manual Exploded View step editor.
    pub explode_draft_distance_mm: f64,
    /// Raw text buffer for the `Dist (mm)` input in the Exploded View panel.
    pub explode_draft_distance_text: String,
    /// Defined 2D drafting layers for the Drafting2D workspace.
    pub drafting_layers: Vec<String>,
    /// Currently active 2D drafting layer name.
    pub active_layer: String,
    /// Defined reusable 2D drafting blocks.
    pub drafting_blocks: Vec<String>,
    /// Attached external reference (XREF) drawing paths or identifiers.
    pub drafting_xrefs: Vec<String>,
    /// Whether 3D Class-A curvature combs are currently displayed in the viewport.
    pub show_curvature_combs: bool,
    /// Active Studio UI interface size zoom percentage (`90`, `100`, `110`, or `125`).
    pub ui_zoom_percent: u16,
    pub(crate) bvh_cache: Option<(u64, Arc<SceneBvh>)>,
    pub(crate) bvh_build_count: u64,
    pub(crate) mesh_rebuild_count: u64,
    pub(crate) mass_props_cache: Option<MassPropsCache>,
    pub(crate) next_compute_job_id: u64,
}

impl Default for StudioState {
    fn default() -> Self {
        Self {
            doc_title: "untitled.calibr".to_string(),
            lifecycle: LifecycleState::InWork,
            configs: vec![
                "Standard".to_string(),
                "Heavy-Duty".to_string(),
                "Lightweight".to_string(),
            ],
            active_config: "Standard".to_string(),
            active_config_id: Some(ConfigId(1)),
            baseline_doc: crate::document::default_cst_document(),
            workspace: WorkspaceMode::Part,
            sketch_session: None,
            open_tabs: Vec::new(),
            active_tab_idx: 0,
            next_tab_id: 2,
            active_profile: WorkspaceProfile::Mcad,
            osnap_enabled: true,
            ortho_enabled: false,
            drafting_command_input: String::new(),
            drafting_command_log: Vec::new(),
            paper_sheets: vec![
                DrawingSheetConfig::with_name("Sheet 1"),
                DrawingSheetConfig::with_name("Sheet 2"),
            ],
            active_sheet_index: 0,
            drawing_setup_tab: "Views".to_string(),
            hole_bodies: BTreeSet::new(),
            active_tool: None,
            theme: ThemeMode::Dark,
            zen_mode: false,
            left_dock_open: true,
            left_dock_width_px: None,
            right_inspector_width_px: None,
            active_dock_resize: None,
            inspector: InspectorPanel::Hidden,
            inspector_dismissed: false,
            command_palette: None,
            tooltip: None,
            startup_modal: false,
            cascade_dialog: None,
            cascade_blocked_feature: None,
            toast: None,
            rollback_index: None,
            features: Vec::new(),
            bodies: Vec::new(),
            collapsed_bodies: BTreeSet::new(),
            collapsed_features: BTreeSet::new(),
            renaming_feature: None,
            hovered_feature_id: None,
            params: Vec::new(),
            sketch_dof_label: "Manifold Ready".to_string(),
            nav_preset: NavPreset::Calibr,
            invert_scroll_zoom: false,
            fps_label: "-- ms".to_string(),
            selection_label: "0 selected".to_string(),
            unit_label: "mm".to_string(),
            scene: CadScene::new(),
            overlay: OverlayScene::new(),
            active_mode_pill_open: false,
            nav_menu_open: false,
            open_popover_id: None,
            dpi_scale: 1.0,
            active_sketch: None,
            active_measures: Vec::new(),
            world_triad_anchor: None,
            world_callouts: Vec::new(),
            colored_callouts: Vec::new(),
            witness_lines: Vec::new(),
            mass_summary: None,
            viewcube_hovered: false,
            show_contrast_matrix: false,
            scene_revision: 1,
            geometry_revision: 1,
            sketch_revision: 1,
            layout_revision: 1,
            viewport_size: (1196, 798),
            last_render_ms: None,
            history: CommandHistory::default(),
            cache_store: None,
            cache_store_guard: None,
            last_eval: None,
            last_eval_digest: None,
            last_regen_ms: None,
            last_cache_stats: None,
            dim_hud: None,
            context_menu: None,
            file_prompt: None,
            hovered_file: None,
            dirty_close_prompt: false,
            pending_close_action: None,
            pending_window_exit: false,
            isolated_body: None,
            pre_isolation_visibility: BTreeMap::new(),
            isolated_instance: None,
            import_in_progress: false,
            #[cfg(not(target_arch = "wasm32"))]
            pending_import_result: Arc::new(std::sync::Mutex::new(None)),
            export_path: "calibr_export.step".to_string(),
            last_pick_hits: Vec::new(),
            last_pick_index: 0,
            sim_setup: SimSetupState::default(),
            material_library_modal: MaterialLibraryModalState::default(),
            design_table_modal: DesignTableModalState::default(),
            active_sim_collector: None,
            active_part_collector: None,
            pending_sketch_plane_pick: false,
            sketch_plane_offset_mm: 0.0,
            design_study: crate::study::DesignStudyState::default(),
            render_studio: crate::render_studio::RenderStudioState::default(),
            ergo: crate::ergo::ErgoPanelState::default(),
            print_preflight: crate::print_preflight::PrintPreflightState::default(),
            cam: crate::cam::CamWorkbenchState::default(),
            motion: crate::motion::MotionWorkbenchState::default(),
            overlay_3d_lines: Vec::new(),
            sim_mesh_wireframe_lines: Vec::new(),
            active_gizmo_handles: Vec::new(),
            active_gizmo_drag: None,
            sketch_draw_anchor: None,
            sketch_hover_point: None,
            sketch_scribble_points: Vec::new(),
            active_sketch_drag: None,
            selected_sketch_segments: BTreeSet::new(),
            selected_sketch_constraint: None,
            hovered_sketch_constraint: None,
            sketch_dim_edit: None,
            sketch_construction_mode: false,
            sketch_polygon_sides: 6,
            sketch_slot_radius_mm: 4.0,
            sketch_undo_stack: Vec::new(),
            sketch_redo_stack: Vec::new(),
            mesh_bodies: BTreeMap::new(),
            converted_brep_bodies: BTreeMap::new(),
            copilot: CopilotState::default(),
            #[cfg(not(target_arch = "wasm32"))]
            assistant_runtime: Arc::new(tokio::sync::Mutex::new(None)),
            #[cfg(not(target_arch = "wasm32"))]
            axp_host: None,
            #[cfg(not(target_arch = "wasm32"))]
            viewport_bridge: None,
            #[cfg(not(target_arch = "wasm32"))]
            activity_bus: Arc::new(ActivityBus::new()),
            #[cfg(not(target_arch = "wasm32"))]
            live_controller: None,
            automation_enabled: false,
            #[cfg(not(target_arch = "wasm32"))]
            automation_window_geometry: Arc::new(std::sync::Mutex::new(None)),
            #[cfg(not(target_arch = "wasm32"))]
            live_dom_rects: Arc::new(std::sync::Mutex::new(BTreeMap::new())),
            #[cfg(not(target_arch = "wasm32"))]
            cached_sketch_dof: Arc::new(std::sync::Mutex::new(None)),
            sidebar_drag_item: None,
            text_input_focused: false,
            focused_semantic_id: None,
            show_start_hub: false,
            recent_files: Vec::new(),
            wal_recovery_available: false,
            active_tutorial: None,
            exploded_view: false,
            assembly_components: BTreeMap::new(),
            assembly_instance_transforms: BTreeMap::new(),
            assembly_bom_kind: BomKind::Engineering,
            assembly_last_bom: None,
            assembly_last_interference: None,
            assembly_mates: Vec::new(),
            assembly_joints: Vec::new(),
            kinematic_base_meshes: BTreeMap::new(),
            exploded_offsets: BTreeMap::new(),
            exploded_base_positions: BTreeMap::new(),
            explode_steps: Vec::new(),
            explode_factor: 0.0,
            explode_selected_step: None,
            explode_draft_body_id: None,
            explode_draft_axis: "+X".to_string(),
            explode_draft_distance_mm: 40.0,
            explode_draft_distance_text: "40.0".to_string(),
            drafting_layers: vec![
                "0".to_string(),
                "VISIBLE".to_string(),
                "HIDDEN".to_string(),
                "CENTER".to_string(),
                "DIM".to_string(),
            ],
            active_layer: "VISIBLE".to_string(),
            drafting_blocks: Vec::new(),
            drafting_xrefs: Vec::new(),
            show_curvature_combs: false,
            ui_zoom_percent: crate::settings::DEFAULT_UI_ZOOM_PERCENT,
            bvh_cache: None,
            bvh_build_count: 0,
            mesh_rebuild_count: 0,
            mass_props_cache: None,
            next_compute_job_id: 0,
        }
    }
}

impl StudioState {
    /// Creates a clean blank [`StudioState`] with no features, no bodies, no parameters,
    /// an empty `.calibr` document, `"untitled.calibr"` title, and a default isometric camera.
    #[must_use]
    pub fn blank() -> Self {
        let blank_doc = crate::document::blank_cst_document();
        Self {
            doc_title: "untitled.calibr".to_string(),
            configs: vec!["Default".to_string()],
            active_config: "Default".to_string(),
            active_config_id: None,
            baseline_doc: blank_doc.clone(),
            history: CommandHistory::new(blank_doc, crate::document::DEFAULT_UNDO_CAPACITY),
            ..Self::default()
        }
    }

    /// Sets the user-configured left Browser dock width (`240..=480 px`), bumping `layout_revision`.
    pub fn set_left_dock_width(&mut self, width_px: u32) {
        let clamped = width_px.clamp(LEFT_DOCK_MIN_PX, LEFT_DOCK_MAX_PX);
        if self.left_dock_width_px != Some(clamped) {
            self.left_dock_width_px = Some(clamped);
            self.bump_layout_revision();
        }
    }

    /// Sets the user-configured right Inspector dock width (`300..=520 px`), bumping `layout_revision`.
    pub fn set_right_inspector_width(&mut self, width_px: u32) {
        let clamped = width_px.clamp(RIGHT_INSPECTOR_MIN_PX, RIGHT_INSPECTOR_MAX_PX);
        if self.right_inspector_width_px != Some(clamped) {
            self.right_inspector_width_px = Some(clamped);
            self.bump_layout_revision();
        }
    }

    /// Resets a dock's custom width override to `None` (responsive default), bumping `layout_revision`.
    pub fn reset_dock_width(&mut self, target: DockResizeTarget) {
        match target {
            DockResizeTarget::LeftBrowser => self.left_dock_width_px = None,
            DockResizeTarget::RightInspector => self.right_inspector_width_px = None,
        }
        self.bump_layout_revision();
    }
}
