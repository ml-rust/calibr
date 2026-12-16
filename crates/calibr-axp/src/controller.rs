//! Unified live Studio action protocol and async command channel bridging
//! AXP capabilities (`calibr.ui.action`), loopback HTTP/SSE AXP clients,
//! and the interactive desktop GUI without depending on `calibr-app`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use crate::activity::StudioAutomationState;

/// Reference to a 2D sketch point by standalone point ID or segment endpoint/center handle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SketchPointRef {
    /// Owning sketch segment identifier when addressing a segment endpoint or center.
    #[serde(default)]
    pub segment_id: Option<u32>,
    /// Standalone sketch point identifier.
    #[serde(default)]
    pub point_id: Option<u32>,
    /// Segment point handle (`"start"`, `"end"`, or `"center"`).
    #[serde(default)]
    pub handle: Option<String>,
}

/// Exhaustive, serializable Studio GUI and modeling action protocol dispatched
/// over AXP `calibr.ui.action` and desktop UI controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
#[serde(deny_unknown_fields)]
pub enum StudioAction {
    /// Switches the active workbench tab
    /// (`"part"|"surface"|"sketch"|"assembly"|"drawing"|"sheetmetal"|"sim"|"cam"|"motion"|"inspect"|"render"`).
    WorkspaceSet {
        /// Target workspace identifier.
        workspace: String,
    },
    /// Switches the active workflow profile
    /// (`"mcad"|"direct"|"maker"|"drafting2d"|"simcam"|"viz"`).
    ProfileSet {
        /// Target workflow profile identifier.
        profile: String,
    },
    /// Cycles to the next workflow profile in canonical top-bar order.
    ProfileCycle,
    /// Cycles to the next active FamilyTable configuration.
    ConfigCycle,
    /// Invokes a Row 2 context-sensitive toolbar button by its exact label.
    ToolInvoke {
        /// Visible toolbar button label (for example `"Extrude"`, `"Fillet"`, `"Zebra"`).
        label: String,
    },
    /// Enters an interactive 2D sketch draw tool (`"line"|"rect"|"circle"|"arc"|"spline"`).
    SketchEnterTool {
        /// Sketch draw tool identifier.
        tool: String,
    },
    /// Draws a 2D line segment in the active sketch plane between `start` and `end` (mm).
    SketchDrawLine {
        /// Line start point `[u, v]` in sketch plane millimeters.
        start: [f64; 2],
        /// Line end point `[u, v]` in sketch plane millimeters.
        end: [f64; 2],
    },
    /// Draws a closed constrained 2D rectangle between opposite corners `min` and `max` (mm).
    SketchDrawRect {
        /// First corner `[u, v]` in sketch plane millimeters.
        min: [f64; 2],
        /// Opposite corner `[u, v]` in sketch plane millimeters.
        max: [f64; 2],
    },
    /// Draws a 2D circle in the active sketch plane.
    SketchDrawCircle {
        /// Circle center `[u, v]` in sketch plane millimeters.
        center: [f64; 2],
        /// Positive circle radius in millimeters.
        radius: f64,
    },
    /// Draws a 2D circular arc in the active sketch plane.
    SketchDrawArc {
        /// Arc center `[u, v]` in sketch plane millimeters.
        center: [f64; 2],
        /// Positive arc radius in millimeters.
        radius: f64,
        /// Starting angle in radians.
        start_angle: f64,
        /// Signed angular sweep in radians (non-zero).
        sweep_angle: f64,
    },
    /// Cancels an active sketch draw anchor/stroke or exits the active sketch tool.
    SketchCancel,
    /// Opens the interactive right-inspector Feature Builder for `kind`
    /// (`"extrude"|"cut"|"revolve"|"hole"|"fillet"|"chamfer"|"shell"|"draft"`).
    FeatureBuilderOpen {
        /// Target feature builder kind identifier.
        kind: String,
    },
    /// Updates one parameter on the currently open Feature Builder inspector
    /// (`"primary"|"secondary"|"tertiary"|"symmetric"|"through_all"|"edge_mode"`).
    FeatureBuilderSetParam {
        /// Parameter slot key.
        key: String,
        /// New parameter value or expression string.
        value: String,
    },
    /// Evaluates and commits the currently open Feature Builder into the live CST document.
    FeatureBuilderApply,
    /// Closes the currently open Feature Builder without mutating the document.
    FeatureBuilderClose,
    /// Creates a clean blank document initialized for `workspace` and dismisses the Start Hub.
    DocNew {
        /// Target workspace identifier for the new document.
        workspace: String,
    },
    /// Opens a curated Start Hub sample by `sample_id` and evaluates it live.
    DocOpenSample {
        /// Sample identifier (for example `"mounting-bracket"`).
        sample_id: String,
    },
    /// Reverts the most recent undoable document mutation.
    DocUndo,
    /// Reapplies the most recently undone document mutation.
    DocRedo,
    /// Resets the active document to a clean blank state.
    DocReset,
    /// Replaces and evaluates the active document from canonical `.calibr` CST source text.
    DocApplyCst {
        /// Full canonical `.calibr` CST source text.
        cst_source: String,
    },
    /// Updates or inserts a named parametric expression and triggers live regeneration.
    ParamSet {
        /// Parameter identifier.
        name: String,
        /// Parameter expression or value string (for example `"25 mm"`).
        value: String,
    },
    /// Removes an unreferenced named model parameter via `PatchOp::RemoveParam`.
    ParamRemove {
        /// Parameter identifier to remove.
        name: String,
    },
    /// Opens the Design Table modal for viewing and editing FamilyTable configurations.
    DesignTableOpen,
    /// Creates or updates a FamilyTable configuration via `PatchOp::UpsertConfig`.
    DesignTableUpsertConfig {
        /// Configuration display name.
        name: String,
        /// Per-configuration parameter expression overrides.
        #[serde(default)]
        param_overrides: BTreeMap<String, String>,
        /// Optional configuration material designation override.
        #[serde(default)]
        material: Option<String>,
        /// Optional configuration manufacturing part number override.
        #[serde(default)]
        part_number: Option<String>,
        /// When `true`, immediately activates this configuration after upserting.
        #[serde(default)]
        activate: bool,
    },
    /// Snaps the 3D viewport camera to a standard view
    /// (`"front"|"back"|"left"|"right"|"top"|"bottom"|"iso"`).
    ViewStandard {
        /// Standard view preset name.
        view: String,
    },
    /// Fits all visible 3D bodies into the viewport frame.
    ViewFit,
    /// Switches the 3D viewport shading mode.
    ViewShading {
        /// Shading mode identifier (for example `"ShadedWithEdges"`, `"RealisticPbr"`, `"Wireframe"`, `"Zebra"`).
        mode: String,
    },
    /// Toggles the 3D viewport camera between Perspective and Orthographic projection.
    ViewProjectionToggle,
    /// Positions the 3D viewport camera explicitly at `eye` looking toward `target` (mm).
    ViewCamera {
        /// Camera eye position `[x, y, z]` in millimeters.
        eye: [f64; 3],
        /// Camera look-at target `[x, y, z]` in millimeters.
        target: [f64; 3],
    },
    /// Frames and focuses the 3D viewport camera on a specific body by `body_id`.
    ViewFocusBody {
        /// Numeric body identifier to focus.
        body_id: u64,
    },
    /// Inserts a modeling feature (`"extrude"|"hole"|"fillet"`) into the live CST document,
    /// evaluates once, and pushes a single undo entry.
    FeatureInsert {
        /// Feature kind (`"extrude"`, `"hole"`, or `"fillet"`).
        kind: String,
        /// Human-readable feature name.
        name: String,
        /// Optional target body identifier.
        body_id: Option<u64>,
        /// Feature parameter key/value map.
        params: BTreeMap<String, String>,
    },
    /// Assigns a `matlr` solid material preset to a body or the active document.
    MaterialAssign {
        /// Material preset slug or alias.
        preset: String,
        /// Optional target body identifier.
        body_id: Option<u64>,
    },
    /// Opens the full-overlay Start / Home Hub.
    HubOpen,
    /// Dismisses the Start / Home Hub overlay.
    HubDismiss,
    /// Toggles Dark / Light UI and viewport color theme.
    ThemeToggle,
    /// Toggles Zen mode (`>= 94%` viewport area).
    ZenToggle,
    /// Toggles the floating AI Assistant popup.
    CopilotToggle,
    /// Toggles the `Ctrl+K` fuzzy command palette overlay.
    PaletteToggle,
    /// Closes the currently open contextual right inspector panel.
    InspectorClose,
    /// Parses and executes a 2D drafting or 3D command-line string (for example `"LINE 40"`).
    DraftingCommand {
        /// Raw drafting/CLI command string.
        command: String,
    },
    /// Selects a feature row in the Left Sidebar feature tree by `feature_id`.
    SidebarSelectFeature {
        /// Numeric feature identifier.
        feature_id: u64,
    },
    /// Toggles viewport visibility of a body row in the Left Sidebar by `body_id`.
    SidebarToggleBodyVisibility {
        /// Numeric body identifier.
        body_id: u64,
    },
    /// Moves the Left Sidebar feature rollback cursor to `feature_id`, or clears rollback when `None`.
    SidebarSetRollback {
        /// Target rollback feature identifier, or `None` to roll forward to the end.
        feature_id: Option<u64>,
    },
    /// Renames a feature in the Left Sidebar feature tree via `PatchOp::RenameFeature`.
    SidebarRenameFeature {
        /// Target feature identifier.
        feature_id: u64,
        /// New human-readable feature name.
        name: String,
    },
    /// Suppresses or unsuppresses a feature via `PatchOp::SetFeatureSuppressed`.
    SidebarSetFeatureSuppressed {
        /// Target feature identifier.
        feature_id: u64,
        /// Desired suppression state.
        suppressed: bool,
        /// When `true`, also suppress active downstream dependents instead of opening cascade dialog.
        #[serde(default)]
        cascade: bool,
    },
    /// Reorders `feature_id` before `before_feature_id` (or to the end when `None`) via `PatchOp::MoveFeatureBefore`.
    SidebarMoveFeatureBefore {
        /// Feature to move.
        feature_id: u64,
        /// Target feature before which `feature_id` is placed (`None` moves to end).
        before_feature_id: Option<u64>,
    },
    /// Confirms suppressing the blocked feature and its active dependents in the cascade dialog.
    SidebarSuppressBlockedDependents,
    /// Toggles the expanded/collapsed state of a feature row in the Left Sidebar by `feature_id`.
    SidebarToggleFeatureExpanded {
        /// Numeric feature identifier.
        feature_id: u64,
    },
    /// Toggles the expanded/collapsed state of a body row in the Left Sidebar by `body_id`.
    SidebarToggleBodyExpanded {
        /// Numeric body identifier.
        body_id: u64,
    },
    /// Isolates a body in the viewport by `body_id`, or exits isolate mode when `None`.
    SidebarIsolateBody {
        /// Target body identifier to isolate, or `None` to restore visibility.
        body_id: Option<u64>,
    },
    /// Applies a named FamilyTable configuration from the Left Sidebar.
    SidebarApplyConfig {
        /// Configuration name (for example `"Default"` or `"Long"`).
        name: String,
    },
    /// Appends a Maker shape library primitive (`"box"|"cylinder"|"sphere"|"cone"|"torus"|"wedge"|"prism"|"text3d"`).
    SidebarAppendMakerShape {
        /// Primitive shape identifier.
        shape: String,
    },
    /// Toggles the active Maker body between Solid and Hole boolean role.
    SidebarMakerToggleHole,
    /// Groups the current Maker selection via boolean union/difference.
    SidebarMakerGroup,
    /// Aligns the current Maker selection along the active alignment rule.
    SidebarMakerAlign,
    /// Drops the active Maker body onto the `Z = 0` workplane.
    SidebarMakerDropToWorkplane,
    /// Toggles Object Snap (`F3 OSNAP`) in the bottom Status Bar.
    StatusToggleOsnap,
    /// Toggles Orthogonal Lock (`F8 ORTHO`) in the bottom Status Bar.
    StatusToggleOrtho,
    /// Cycles the active 3D viewport navigation preset in the bottom Status Bar.
    StatusCycleNavPreset,
    /// Cycles the Studio UI interface size preset (`90%` -> `100%` -> `110%` -> `125%`).
    StatusCycleUiZoom,
    /// Sets the Studio UI interface size percentage (snapped to `90`, `100`, `110`, or `125`).
    UiZoomSet {
        /// Target interface size percentage (`90`, `100`, `110`, or `125`).
        percent: u16,
    },
    /// Executes a Command Palette item by its command identifier or display label.
    PaletteExecute {
        /// Command palette entry identifier or label.
        label: String,
    },
    /// Appends a new 2D paper-space drawing sheet and activates it.
    PaperSheetAdd,
    /// Selects a 2D paper-space drawing sheet by zero-based `index`.
    PaperSheetSelect {
        /// Zero-based paper sheet index.
        index: usize,
    },
    /// Exports the current scene/document in `format` (`"STEP"|"IGES"|"STL"|"3MF"|"OBJ"|"GLB"|"DXF"|"SVG"`) to `path`.
    ExportExecute {
        /// Export format name (for example `"STEP"`, `"STEP AP242"`, `"STL"`, `"3MF"`).
        format: String,
        /// Output filesystem path.
        path: String,
    },
    /// Starts an interactive onboarding tutorial by `tutorial_id`.
    TutorialStart {
        /// Tutorial identifier from the Start Hub catalog.
        tutorial_id: String,
    },
    /// Advances the active onboarding tutorial to the next step (or completes it).
    TutorialAdvance,
    /// Dismisses the active onboarding tutorial HUD.
    TutorialDismiss,
    /// Executes the active onboarding tutorial step's `Show Me` demonstration action.
    TutorialShowMe,
    /// Switches the active Assistant drawer tab (`"chat"|"playbooks"|"settings"`).
    AssistantSetTab {
        /// Target Assistant tab identifier.
        tab: String,
    },
    /// Runs a deterministic built-in Assistant playbook by slug or title.
    AssistantRunPlaybook {
        /// Playbook slug or display title.
        playbook: String,
    },
    /// Starts a fresh Assistant conversation thread.
    AssistantNewThread,
    /// Approves and commits the staged Assistant `dry_run` pending patch.
    AssistantApprovePendingPatch,
    /// Discards the staged Assistant `dry_run` pending patch.
    AssistantDiscardPendingPatch,
    /// Re-previews the staged Assistant `dry_run` pending patch as a 3D ghost diff.
    AssistantRepreviewPendingPatch,
    /// Applies or commits the active Direct Edit operation (committing an active gizmo drag if present).
    DirectEditApply,
    /// Knits open surface bodies into a watertight solid using an optional healing tolerance in mm.
    SurfaceKnitApply {
        /// Optional healing tolerance in millimeters (defaults to the active inspector tolerance or `0.01`).
        tolerance_mm: Option<f64>,
    },
    /// Thickens open surface bodies into a solid using an optional wall thickness in mm.
    SurfaceThickenApply {
        /// Optional wall thickness in millimeters (defaults to `2.0`).
        thickness_mm: Option<f64>,
    },
    /// Sets the mold tooling pull direction vector and re-runs mold tooling draft analysis.
    MoldSetPullDir {
        /// Pull direction vector `[x, y, z]`.
        dir: [f64; 3],
    },
    /// Sets the minimum mold draft angle in degrees and re-runs mold tooling draft analysis.
    MoldSetMinDraftDeg {
        /// Minimum draft angle in degrees.
        deg: f64,
    },
    /// Auto-generates an exploded assembly view and fits the viewport.
    ExplodeAuto,
    /// Collapses the exploded assembly view back to `0%`.
    ExplodeCollapse,
    /// Sets the exploded assembly view factor in `[0.0, 1.0]`.
    ExplodeSetFactor {
        /// Normalized explode factor in `0.0..=1.0`.
        factor: f64,
    },
    /// Applies a `matlr` material preset by slug to the FEA simulation setup.
    SimApplyMaterial {
        /// Material preset slug (for example `"al_6061_t6"`, `"steel_1045"`, `"ti_6al_4v"`).
        slug: String,
    },
    /// Generates a tetrahedral FEA mesh for the active solid body.
    SimGenerateMesh,
    /// Executes the configured structural FEA study synchronously on the active model.
    SimRunFea,
    /// Refreshes parametric design study variables from the active document.
    DesignStudyRefresh,
    /// Executes the configured parametric design study synchronously and stores the results.
    DesignStudyRun,
    /// Cancels an in-flight asynchronous parametric design study.
    DesignStudyCancel,
    /// Recomputes the ergonomic analysis (RULA/REBA/NIOSH/IK/reach/clearance) and manikin overlay.
    ErgoRecompute,
    /// Sets the ergonomic manikin posture (`"standing"|"seated"`) and recomputes ergonomics.
    ErgoSetPosture {
        /// Target posture mode (`"standing"` or `"seated"`).
        posture: String,
    },
    /// Recomputes 3D print pre-flight checks and updates viewport overlays.
    PrintPreflightRecompute,
    /// Clears 3D print pre-flight highlight overlays from the viewport.
    PrintPreflightClearHighlights,
    /// Sets the Render Studio path-tracing quality preset (`"draft"|"studio"|"production"`).
    RenderStudioSetQuality {
        /// Target quality preset name (`"draft"`, `"studio"`, or `"production"`).
        preset: String,
    },
    /// Executes a deterministic BVH path-trace render using current Render Studio settings.
    RenderStudioRun {
        /// Optional PNG output path to write the rendered image.
        output_path: Option<String>,
    },
    /// Cancels an in-flight asynchronous Render Studio path-trace job.
    RenderStudioCancel,
    /// Saves the active canonical `.calibr` CST document to a workspace-confined path.
    DocSave {
        /// Target `.calibr` file path (confined to workspace root for external controllers).
        path: String,
    },
    /// Opens or imports a supported CAD document or mesh from a workspace-confined path.
    DocOpen {
        /// Source CAD file path (confined to workspace root for external controllers).
        path: String,
    },
    /// Selects a solid or surface body by `body_id`.
    SelectBody {
        /// Target body identifier.
        body_id: u64,
        /// Appends to existing selection when `true`; replaces selection when `false`.
        #[serde(default)]
        append: bool,
    },
    /// Selects a topological B-Rep face by `(body_id, face_index)`.
    SelectFace {
        /// Target body identifier.
        body_id: u64,
        /// Zero-based face slot index from `state://model/topology`.
        face_index: u32,
        /// Appends to existing selection when `true`; replaces selection when `false`.
        #[serde(default)]
        append: bool,
    },
    /// Selects a topological B-Rep edge by `(body_id, edge_index)`.
    SelectEdge {
        /// Target body identifier.
        body_id: u64,
        /// Zero-based edge slot index from `state://model/topology`.
        edge_index: u32,
        /// Appends to existing selection when `true`; replaces selection when `false`.
        #[serde(default)]
        append: bool,
    },
    /// Clears all active body, face, and edge selections.
    ClearSelection,
    /// Assigns the FEA fixed-support boundary condition by explicit face, face-set name, or active selection.
    SimSetFixedSupport {
        /// Optional named face set (for example `"X-min"`, `"Y-min"`, `"Z-min"`, or `"Face 3 (Body 1)"`).
        #[serde(default)]
        face_set: Option<String>,
        /// Optional target body identifier when specifying a face directly.
        #[serde(default)]
        body_id: Option<u64>,
        /// Optional target face index when specifying a face directly.
        #[serde(default)]
        face_index: Option<u32>,
    },
    /// Assigns the FEA structural load vector and target face by explicit face, face-set name, or active selection.
    SimSetLoad {
        /// Optional 3D force vector `[fx, fy, fz]` in Newtons.
        #[serde(default)]
        force_n: Option<[f64; 3]>,
        /// Optional named face set (for example `"X-max"`, `"Y-max"`, `"Z-max"`, or `"Face 4 (Body 1)"`).
        #[serde(default)]
        face_set: Option<String>,
        /// Optional target body identifier when specifying a face directly.
        #[serde(default)]
        body_id: Option<u64>,
        /// Optional target face index when specifying a face directly.
        #[serde(default)]
        face_index: Option<u32>,
    },
    /// Starts or resets an interactive 2D sketch on a standard plane (`"xy"`, `"xz"`, `"yz"`),
    /// `"selected_face"`, or an explicit `(body_id, face_index)` planar face.
    SketchStart {
        /// Optional plane name (`"xy"`, `"xz"`, `"yz"`, or `"selected_face"`).
        #[serde(default)]
        plane: Option<String>,
        /// Optional signed offset in mm along the plane normal (`0.0` when omitted).
        #[serde(default)]
        offset_mm: Option<f64>,
        /// Optional target body identifier when sketching on a planar B-Rep face.
        #[serde(default)]
        body_id: Option<u64>,
        /// Optional target face index when sketching on a planar B-Rep face.
        #[serde(default)]
        face_index: Option<u32>,
    },
    /// Adds a parametric geometric or dimensional constraint to the active 2D sketch and solves.
    SketchAddConstraint {
        /// Constraint kind (`"horizontal"`, `"vertical"`, `"coincident"`, `"tangent"`, `"equal"`, `"distance"`, `"radius"`).
        kind: String,
        /// Primary segment identifier (for `horizontal`, `vertical`, `tangent`, `equal`, `radius`).
        #[serde(default)]
        segment_a: Option<u32>,
        /// Secondary segment identifier (for `tangent`, `equal`).
        #[serde(default)]
        segment_b: Option<u32>,
        /// Primary point reference (for `coincident`, `distance`).
        #[serde(default)]
        point_a: Option<SketchPointRef>,
        /// Secondary point reference (for `coincident`, `distance`).
        #[serde(default)]
        point_b: Option<SketchPointRef>,
        /// Dimensional value in millimeters (for `distance`, `radius`).
        #[serde(default)]
        value_mm: Option<f64>,
    },
    /// Trims a sketch segment at the sub-span closest to `pick` (`[u, v]` mm).
    SketchTrim {
        /// Target segment identifier to trim.
        segment_id: u32,
        /// Pick point `[u, v]` in sketch plane millimeters.
        pick: [f64; 2],
    },
    /// Creates parallel offset copies of `segment_ids` by `distance_mm`.
    SketchOffset {
        /// Segment identifiers to offset.
        segment_ids: Vec<u32>,
        /// Signed offset distance in millimeters.
        distance_mm: f64,
    },
    /// Fillets the corner between two intersecting line segments with `radius_mm`.
    SketchFillet {
        /// First line segment identifier.
        seg_a: u32,
        /// Second line segment identifier.
        seg_b: u32,
        /// Positive fillet radius in millimeters.
        radius_mm: f64,
    },
    /// Applies a 2D planar Boolean (`"union"`, `"cut"`, `"intersect"`) to closed sketch profiles.
    SketchRegionBoolean {
        /// Boolean operation kind (`"union"`, `"cut"`, `"intersect"`).
        op: String,
    },
    /// Finishes (solves and stages profiles) or discards the active 2D sketch and returns to 3D Part mode.
    SketchFinish {
        /// When `true`, discards the active sketch instead of solving and staging profiles.
        #[serde(default)]
        discard: bool,
    },
    /// Inserts a new assembly component body into the active document.
    AssemblyInsert,
    /// Creates and solves an assembly mate between two parts (`coincident`, `concentric`, `distance`, `parallel`, `perpendicular`).
    AssemblyAddMate {
        /// First part name or numeric body ID (defaults to first instance).
        #[serde(default)]
        part_a: Option<String>,
        /// Second part name or numeric body ID (defaults to second instance).
        #[serde(default)]
        part_b: Option<String>,
        /// Mate kind (`"coincident"`, `"concentric"`, `"distance"`, `"parallel"`, `"perpendicular"`).
        #[serde(default)]
        mate_kind: Option<String>,
        /// Optional offset distance in millimeters (for `"distance"` mates).
        #[serde(default)]
        offset_mm: Option<f64>,
    },
    /// Runs exact B-Rep clearance and volumetric interference checks across active assembly bodies.
    AssemblyCheckInterference,
    /// Drives a kinematic assembly joint to `target_value` (`rad` or `m`).
    AssemblyStepJoint {
        /// Kinematic joint identifier.
        joint_id: u64,
        /// Target joint value (`rad` for revolute/continuous, `m` for prismatic).
        target_value: f64,
    },
    /// Rebuilds the live 2D HLR drawing sheet and optionally exports SVG/DXF/PDF.
    DrawingGenerate {
        /// Include a projected section view.
        #[serde(default)]
        include_section: bool,
        /// Include projected dimension annotations (default `true`).
        #[serde(default)]
        include_dims: Option<bool>,
        /// Show engineering title block (default `true`).
        #[serde(default)]
        show_title_block: Option<bool>,
        /// Optional export format (`"svg"`, `"dxf"`, or `"pdf"`).
        #[serde(default)]
        export_format: Option<String>,
        /// Optional confined output file path for export.
        #[serde(default)]
        export_path: Option<String>,
    },
    /// Generates 2.5D roughing and 3-axis parallel finishing CNC toolpaths and Fanuc G-code.
    CamGenerate {
        /// Optional cutter diameter in millimeters (default `6.0`).
        #[serde(default)]
        tool_diameter_mm: Option<f64>,
        /// Optional axial stepdown in millimeters (default `2.0`).
        #[serde(default)]
        stepdown_mm: Option<f64>,
        /// Optional cutting feedrate in mm/min (default `800.0`).
        #[serde(default)]
        feed_mm_min: Option<f64>,
        /// Optional confined `.nc` G-code output file path.
        #[serde(default)]
        output_path: Option<String>,
    },
    /// Runs `cfdr` fluid dynamics analysis (`"pipe"`, `"aero"`, or `"thermal"`) on active model bounds.
    SimRunCfd {
        /// CFD solver mode (`"pipe"`, `"aero"`, or `"thermal"`).
        #[serde(default)]
        mode: Option<String>,
        /// Positive inlet flow velocity in m/s (default `2.0`).
        #[serde(default)]
        inlet_velocity_m_s: Option<f64>,
        /// Fluid preset slug or alias (for example `"water"` or `"air"`).
        #[serde(default)]
        fluid: Option<String>,
    },
    /// Runs `calibr-mbd` rigid-body dynamics simulation on active evaluated bodies.
    SimRunMbd {
        /// Simulation duration in seconds in `(0, 60]` (default `0.5`).
        #[serde(default)]
        duration_s: Option<f64>,
        /// Gravitational acceleration magnitude in m/s^2 (default `9.80665`).
        #[serde(default)]
        gravity_m_s2: Option<f64>,
    },
    /// Opens the FEA Simulation Setup inspector drawer without executing a solve or mesh.
    SimOpenSetup,
    /// Sets the FEA tetrahedral element order (`"tet4"` or `"tet10"`).
    SimSetElementOrder {
        /// Element order slug (`"tet4"` or `"tet10"`).
        order: String,
    },
    /// Sets the FEA study formulation (`"static"`, `"modal"`, `"buckling"`, `"h_adaptive"`, `"orthotropic"`, `"thermo_mech"`, `"thermal"`, `"simp"`, `"contact"`, `"bolt_preload"`, or `"elastoplastic"`).
    SimSetStudyKind {
        /// Study kind slug.
        kind: String,
    },
    /// Sets the FEA post-processing scalar plot mode (`"von_mises"`, `"displacement"`, `"fos"`, `"temperature"`, `"density"`, or `"plastic_strain"`).
    SimSetPlotMode {
        /// Plot mode slug.
        mode: String,
    },
    /// Adds a structural support item (`Fixed`, `Roller`, `Pin`, `PrescribedDisplacement`, `Symmetry`, or `ElasticWinkler`).
    SimAddSupport {
        /// Support formulation slug (`"fixed"`, `"roller"`, `"pin"`, `"prescribed_displacement"`, `"symmetry"`, `"elastic_winkler"`).
        #[serde(default)]
        kind: Option<String>,
        /// Optional named face set (for example `"X-min"`, `"Face 1 (Body 1)"`).
        #[serde(default)]
        face_set: Option<String>,
        /// Optional target body identifier when specifying a face directly.
        #[serde(default)]
        body_id: Option<u64>,
        /// Optional target face index when specifying a face directly.
        #[serde(default)]
        face_index: Option<u32>,
        /// Optional display name for the support item.
        #[serde(default)]
        name: Option<String>,
        /// Optional localized patch kind (`"circular"` or `"rect"`).
        #[serde(default)]
        patch_kind: Option<String>,
        /// Optional patch center `[x, y, z]` in millimeters.
        #[serde(default)]
        center_mm: Option<[f64; 3]>,
        /// Optional circular patch diameter in millimeters (`> 0`).
        #[serde(default)]
        diameter_mm: Option<f64>,
        /// Optional rectangular patch width in millimeters (`> 0`).
        #[serde(default)]
        width_mm: Option<f64>,
        /// Optional rectangular patch height in millimeters (`> 0`).
        #[serde(default)]
        height_mm: Option<f64>,
        /// Optional rectangular patch tangent U vector.
        #[serde(default)]
        tangent_u: Option<[f64; 3]>,
        /// Optional explicit unit normal override for `roller` or `symmetry`.
        #[serde(default)]
        normal: Option<[f64; 3]>,
        /// Optional cylindrical `pin` radial restraint toggle.
        #[serde(default)]
        radial_fixed: Option<bool>,
        /// Optional cylindrical `pin` axial restraint toggle.
        #[serde(default)]
        axial_fixed: Option<bool>,
        /// Optional cylindrical `pin` tangential restraint toggle.
        #[serde(default)]
        tangential_fixed: Option<bool>,
        /// Optional axis origin `[x, y, z]` in millimeters for `pin`.
        #[serde(default)]
        axis_origin_mm: Option<[f64; 3]>,
        /// Optional axis direction vector for `pin`.
        #[serde(default)]
        axis_dir: Option<[f64; 3]>,
        /// Optional restrained axis toggles `[x, y, z]` for `prescribed_displacement`.
        #[serde(default)]
        fix_xyz: Option<[bool; 3]>,
        /// Optional prescribed displacements `[ux, uy, uz]` in millimeters.
        #[serde(default)]
        disp_mm: Option<[f64; 3]>,
        /// Optional normal Winkler foundation stiffness in `N/mm^3`.
        #[serde(default)]
        k_n_n_mm3: Option<f64>,
        /// Optional tangential Winkler foundation stiffness in `N/mm^3`.
        #[serde(default)]
        k_t_n_mm3: Option<f64>,
    },
    /// Removes a structural support item by zero-based `index` or `id` (defaults to active support).
    SimRemoveSupport {
        /// Optional zero-based support index to remove.
        #[serde(default)]
        index: Option<usize>,
        /// Optional support item identifier to remove.
        #[serde(default)]
        id: Option<u64>,
    },
    /// Selects the active structural support item by zero-based `index`.
    SimSelectSupport {
        /// Zero-based index into `sim_setup.supports`.
        index: usize,
    },
    /// Adds a structural load item (`DistributedForce`, `Pressure`, `PointForce`, `Torque`, `Hydrostatic`, `Bearing`, `RemoteForce`, `Gravity`, or `Centrifugal`).
    SimAddLoad {
        /// Load formulation slug (`"distributed_force"`, `"pressure"`, `"point_force"`, `"torque"`, `"hydrostatic"`, `"bearing"`, `"remote_force"`, `"gravity"`, `"centrifugal"`).
        #[serde(default)]
        kind: Option<String>,
        /// Optional named face set (for example `"X-max"`, `"Face 2 (Body 1)"`).
        #[serde(default)]
        face_set: Option<String>,
        /// Optional target body identifier when specifying a face directly.
        #[serde(default)]
        body_id: Option<u64>,
        /// Optional target face index when specifying a face directly.
        #[serde(default)]
        face_index: Option<u32>,
        /// Optional display name for the load item.
        #[serde(default)]
        name: Option<String>,
        /// Optional localized patch kind (`"circular"` or `"rect"`).
        #[serde(default)]
        patch_kind: Option<String>,
        /// Optional patch center `[x, y, z]` in millimeters.
        #[serde(default)]
        center_mm: Option<[f64; 3]>,
        /// Optional circular patch diameter in millimeters (`> 0`).
        #[serde(default)]
        diameter_mm: Option<f64>,
        /// Optional rectangular patch width in millimeters (`> 0`).
        #[serde(default)]
        width_mm: Option<f64>,
        /// Optional rectangular patch height in millimeters (`> 0`).
        #[serde(default)]
        height_mm: Option<f64>,
        /// Optional rectangular patch tangent U vector.
        #[serde(default)]
        tangent_u: Option<[f64; 3]>,
        /// Optional 3D point coordinates `[x, y, z]` in millimeters for `point_force`.
        #[serde(default)]
        point_mm: Option<[f64; 3]>,
        /// Optional force vector `[Fx, Fy, Fz]` in Newtons.
        #[serde(default)]
        force_n: Option<[f64; 3]>,
        /// Optional uniform pressure or hydrostatic reference pressure `p0` in MPa.
        #[serde(default)]
        pressure_mpa: Option<f64>,
        /// Optional rotational torque magnitude in `N·m`.
        #[serde(default)]
        torque_nm: Option<f64>,
        /// Optional reference or pilot point `[x, y, z]` in millimeters.
        #[serde(default)]
        ref_point_mm: Option<[f64; 3]>,
        /// Optional axis direction vector (`torque`, `bearing`, `centrifugal`).
        #[serde(default)]
        axis_dir: Option<[f64; 3]>,
        /// Optional remote moment vector `[Mx, My, Mz]` in `N·m`.
        #[serde(default)]
        moment_nm: Option<[f64; 3]>,
        /// Optional gravity acceleration vector `[gx, gy, gz]` in `m/s^2`.
        #[serde(default)]
        gravity_m_s2: Option<[f64; 3]>,
        /// Optional fluid mass density in `kg/m^3` for `hydrostatic`.
        #[serde(default)]
        fluid_density_kg_m3: Option<f64>,
        /// Optional compressive-only flag for `hydrostatic`.
        #[serde(default)]
        compressive_only: Option<bool>,
        /// Optional bearing radial load direction vector.
        #[serde(default)]
        bearing_load_dir: Option<[f64; 3]>,
        /// Optional bearing resultant force in Newtons.
        #[serde(default)]
        bearing_total_force_n: Option<f64>,
        /// Optional angular velocity `omega` in `rad/s` for `centrifugal`.
        #[serde(default)]
        omega_rad_s: Option<f64>,
        /// Optional angular acceleration `alpha` in `rad/s^2` for `centrifugal`.
        #[serde(default)]
        alpha_rad_s2: Option<f64>,
        /// Optional RBE coupling mode (`"consistent_couple"`, `"rigid_rbe2"`, `"distributing_rbe3"`, `"deformable_rbe3"`).
        #[serde(default)]
        coupling: Option<String>,
    },
    /// Removes a structural load item by zero-based `index` or `id` (defaults to active load).
    SimRemoveLoad {
        /// Optional zero-based load index to remove.
        #[serde(default)]
        index: Option<usize>,
        /// Optional load item identifier to remove.
        #[serde(default)]
        id: Option<u64>,
    },
    /// Selects the active structural load item by zero-based `index`.
    SimSelectLoad {
        /// Zero-based index into `sim_setup.loads`.
        index: usize,
    },
    /// Adds or replaces a local tetrahedral mesh refinement control on a face, patch, or 3D point.
    SimSetMeshControl {
        /// Optional named face set (for example `"X-max"`, `"Face 2 (Body 1)"`).
        #[serde(default)]
        face_set: Option<String>,
        /// Optional target body identifier when specifying a face directly.
        #[serde(default)]
        body_id: Option<u64>,
        /// Optional target face index when specifying a face directly.
        #[serde(default)]
        face_index: Option<u32>,
        /// Optional localized patch kind (`"circular"` or `"rect"`).
        #[serde(default)]
        patch_kind: Option<String>,
        /// Optional patch center `[x, y, z]` in millimeters.
        #[serde(default)]
        center_mm: Option<[f64; 3]>,
        /// Optional circular patch diameter in millimeters (`> 0`).
        #[serde(default)]
        diameter_mm: Option<f64>,
        /// Optional rectangular patch width in millimeters (`> 0`).
        #[serde(default)]
        width_mm: Option<f64>,
        /// Optional rectangular patch height in millimeters (`> 0`).
        #[serde(default)]
        height_mm: Option<f64>,
        /// Optional rectangular patch tangent U vector.
        #[serde(default)]
        tangent_u: Option<[f64; 3]>,
        /// Optional 3D refinement point `[x, y, z]` in millimeters.
        #[serde(default)]
        point_mm: Option<[f64; 3]>,
        /// Target local element edge length in millimeters (`> 0`).
        target_edge_mm: f64,
        /// Optional Lipschitz growth rate (`> 1.0`, default `1.35`).
        #[serde(default)]
        growth_rate: Option<f64>,
        /// Optional explicit spherical refinement radius in millimeters.
        #[serde(default)]
        radius_mm: Option<f64>,
        /// Optional display name for the mesh control.
        #[serde(default)]
        name: Option<String>,
        /// When `true`, clears existing mesh controls before inserting this control.
        #[serde(default)]
        clear: Option<bool>,
    },
    /// Opens the CAM Workbench Setup inspector panel and syncs stock/features from active B-Rep bodies.
    CamOpenSetup,
    /// Runs dexel stock removal simulation, gouge check, and holder collision check on the active CAM program.
    CamSimulateStock,
    /// Sets the CNC G-code post-processor dialect (`"fanuc"|"haas"|"siemens"|"grbl"|"linuxcnc"`) and regenerates G-code.
    CamSetDialect {
        /// Target controller dialect slug.
        dialect: String,
    },
    /// Toggles 3D toolpath backplot and/or dexel stock preview overlays in the CAM viewport.
    CamToggleOverlay {
        /// Optional explicit toolpath backplot visibility.
        #[serde(default)]
        backplot: Option<bool>,
        /// Optional explicit dexel stock preview visibility.
        #[serde(default)]
        stock: Option<bool>,
    },
    /// Opens the Motion / MBD Workbench Setup inspector panel and syncs bodies/mates.
    MotionOpenSetup,
    /// Adds a rigid-body joint/actuator (`"revolute"|"slider"|"spring_damper"`) to the Motion workbench.
    MotionAddJoint {
        /// Optional human-readable joint name.
        #[serde(default)]
        name: Option<String>,
        /// Joint kind (`"revolute"`, `"slider"`, or `"spring_damper"`).
        kind: String,
        /// Optional parent body ID (`None` attaches to inertial ground).
        #[serde(default)]
        parent_body: Option<u64>,
        /// Child body ID driven by this joint.
        child_body: u64,
        /// Optional joint axis direction `[ax, ay, az]` (defaults to `[0, 0, 1]`).
        #[serde(default)]
        axis: Option<[f64; 3]>,
        /// Applied motor torque in `N*m` for `"revolute"` joints.
        #[serde(default)]
        torque_nm: Option<f64>,
        /// Applied axial force in `N` for `"slider"` joints.
        #[serde(default)]
        force_n: Option<f64>,
        /// Spring stiffness in `N/m` for `"spring_damper"` joints.
        #[serde(default)]
        stiffness_n_per_m: Option<f64>,
    },
    /// Runs rigid-body multi-body dynamics simulation in the Motion workbench using exact B-Rep inertia tensors.
    MotionSimulate {
        /// Optional simulation duration in seconds (`(0, 60]`).
        #[serde(default)]
        duration_s: Option<f64>,
        /// Optional integration time step in seconds (`(0, 1]`).
        #[serde(default)]
        time_step_s: Option<f64>,
        /// Optional downward gravitational acceleration magnitude in `m/s^2`.
        #[serde(default)]
        gravity_m_s2: Option<f64>,
    },
    /// Scrubs the Motion simulation timeline to zero-based `step` and updates scene body transforms.
    MotionScrub {
        /// Zero-based trajectory time step index.
        step: usize,
    },
    /// Resets Motion playback to step `0` and restores baseline body transforms without drift.
    MotionReset,
    /// Toggles Motion simulation playback (`playing` state).
    MotionTogglePlay,
    /// Pins or unpins a rigid body to inertial ground in the Motion workbench.
    MotionSetBodyFixed {
        /// Target body identifier (`>= 1`).
        body_id: u64,
        /// Ground lock state (`true` fixes body, `false` frees body).
        fixed: bool,
    },
    /// Updates one parameter field on the open interactive `ToolSetup` inspector panel.
    ToolSetupSetParam {
        /// Parameter key on the active `ToolSetup` panel.
        param: String,
        /// String expression, identifier, option label, or boolean flag to assign.
        value: String,
    },
    /// Executes and closes the open interactive `ToolSetup` inspector panel.
    ToolSetupApply,
    /// Runs closed-loop FP64 CAD-FEA design optimization and stages a non-destructive ghost-diff review card.
    AssistantOptimizeDesign {
        /// Minimum required Factor of Safety (`min_fos >= target`, default `2.5` when no other constraint is set).
        #[serde(default)]
        min_fos: Option<f64>,
        /// Maximum allowable nodal displacement in millimeters (`<= max_disp_mm`).
        #[serde(default)]
        max_disp_mm: Option<f64>,
        /// Maximum allowable solid mass in grams (`<= max_mass_g`).
        #[serde(default)]
        max_mass_g: Option<f64>,
        /// Optional target parameter or feature property name to prioritize.
        #[serde(default)]
        target_param: Option<String>,
        /// Optional maximum evaluation iteration budget (`1..=24`).
        #[serde(default)]
        max_iters: Option<usize>,
        /// Optional material preset slug or alias override applied before solving.
        #[serde(default)]
        material: Option<String>,
        /// Optional scalar load force magnitude in Newtons (negative acts along `-Z`).
        #[serde(default)]
        load_newtons: Option<f64>,
        /// Optional boundary condition fixed face set label (for example `"X-min"` or `"x_min"`).
        #[serde(default)]
        fixed_set: Option<String>,
        /// Optional loaded boundary face set label (for example `"X-max"` or `"x_max"`).
        #[serde(default)]
        load_set: Option<String>,
        /// Optional target tetrahedral element edge length in millimeters (`> 0`).
        #[serde(default)]
        target_edge_mm: Option<f64>,
    },
    /// Clicks a visible DOM element identified by its semantic `target_id` through Blitz/Dioxus pointer events.
    UiClick {
        /// Semantic DOM element identifier (`id`) to click.
        target_id: String,
    },
    /// Focuses a visible text input by `target_id`, clears existing text, types `text`, and optionally presses `Enter`.
    UiType {
        /// Semantic DOM element identifier (`id`) of the target text input or textarea.
        target_id: String,
        /// Text content entered into the focused input.
        text: String,
        /// Presses `Enter` after typing when `Some(true)`.
        #[serde(default)]
        submit: Option<bool>,
    },
    /// Clicks a visible `PopoverSelect` trigger `trigger_id`, waits for `#shell.overlay_portal`, and clicks `option_id`.
    UiSelectOption {
        /// Semantic DOM element identifier (`id`) of the `PopoverSelect` trigger button.
        trigger_id: String,
        /// Semantic DOM element identifier (`id`) of the option inside `#shell.overlay_portal`.
        option_id: String,
    },
    /// Sends a real keyboard `KeyDown` event (for example `"Enter"`, `"Escape"`, `"Tab"`, `"Backspace"`).
    UiKeyPress {
        /// Key identifier (for example `"Enter"`, `"Escape"`, `"Tab"`, `"Backspace"`, or single character).
        key: String,
    },
}

impl StudioAction {
    /// Returns the canonical `snake_case` discriminant name for this action.
    #[must_use]
    pub const fn action_name(&self) -> &'static str {
        match self {
            Self::WorkspaceSet { .. } => "workspace_set",
            Self::ProfileSet { .. } => "profile_set",
            Self::ProfileCycle => "profile_cycle",
            Self::ConfigCycle => "config_cycle",
            Self::ToolInvoke { .. } => "tool_invoke",
            Self::SketchEnterTool { .. } => "sketch_enter_tool",
            Self::SketchDrawLine { .. } => "sketch_draw_line",
            Self::SketchDrawRect { .. } => "sketch_draw_rect",
            Self::SketchDrawCircle { .. } => "sketch_draw_circle",
            Self::SketchDrawArc { .. } => "sketch_draw_arc",
            Self::SketchCancel => "sketch_cancel",
            Self::FeatureBuilderOpen { .. } => "feature_builder_open",
            Self::FeatureBuilderSetParam { .. } => "feature_builder_set_param",
            Self::FeatureBuilderApply => "feature_builder_apply",
            Self::FeatureBuilderClose => "feature_builder_close",
            Self::DocNew { .. } => "doc_new",
            Self::DocOpenSample { .. } => "doc_open_sample",
            Self::DocUndo => "doc_undo",
            Self::DocRedo => "doc_redo",
            Self::DocReset => "doc_reset",
            Self::DocApplyCst { .. } => "doc_apply_cst",
            Self::ParamSet { .. } => "param_set",
            Self::ParamRemove { .. } => "param_remove",
            Self::DesignTableOpen => "design_table_open",
            Self::DesignTableUpsertConfig { .. } => "design_table_upsert_config",
            Self::ViewStandard { .. } => "view_standard",
            Self::ViewFit => "view_fit",
            Self::ViewShading { .. } => "view_shading",
            Self::ViewProjectionToggle => "view_projection_toggle",
            Self::ViewCamera { .. } => "view_camera",
            Self::ViewFocusBody { .. } => "view_focus_body",
            Self::FeatureInsert { .. } => "feature_insert",
            Self::MaterialAssign { .. } => "material_assign",
            Self::HubOpen => "hub_open",
            Self::HubDismiss => "hub_dismiss",
            Self::ThemeToggle => "theme_toggle",
            Self::ZenToggle => "zen_toggle",
            Self::CopilotToggle => "copilot_toggle",
            Self::PaletteToggle => "palette_toggle",
            Self::InspectorClose => "inspector_close",
            Self::DraftingCommand { .. } => "drafting_command",
            Self::SidebarSelectFeature { .. } => "sidebar_select_feature",
            Self::SidebarToggleBodyVisibility { .. } => "sidebar_toggle_body_visibility",
            Self::SidebarSetRollback { .. } => "sidebar_set_rollback",
            Self::SidebarRenameFeature { .. } => "sidebar_rename_feature",
            Self::SidebarSetFeatureSuppressed { .. } => "sidebar_set_feature_suppressed",
            Self::SidebarMoveFeatureBefore { .. } => "sidebar_move_feature_before",
            Self::SidebarSuppressBlockedDependents => "sidebar_suppress_blocked_dependents",
            Self::SidebarToggleFeatureExpanded { .. } => "sidebar_toggle_feature_expanded",
            Self::SidebarToggleBodyExpanded { .. } => "sidebar_toggle_body_expanded",
            Self::SidebarIsolateBody { .. } => "sidebar_isolate_body",
            Self::SidebarApplyConfig { .. } => "sidebar_apply_config",
            Self::SidebarAppendMakerShape { .. } => "sidebar_append_maker_shape",
            Self::SidebarMakerToggleHole => "sidebar_maker_toggle_hole",
            Self::SidebarMakerGroup => "sidebar_maker_group",
            Self::SidebarMakerAlign => "sidebar_maker_align",
            Self::SidebarMakerDropToWorkplane => "sidebar_maker_drop_to_workplane",
            Self::StatusToggleOsnap => "status_toggle_osnap",
            Self::StatusToggleOrtho => "status_toggle_ortho",
            Self::StatusCycleNavPreset => "status_cycle_nav_preset",
            Self::StatusCycleUiZoom => "status_cycle_ui_zoom",
            Self::UiZoomSet { .. } => "ui_zoom_set",
            Self::PaletteExecute { .. } => "palette_execute",
            Self::PaperSheetAdd => "paper_sheet_add",
            Self::PaperSheetSelect { .. } => "paper_sheet_select",
            Self::ExportExecute { .. } => "export_execute",
            Self::TutorialStart { .. } => "tutorial_start",
            Self::TutorialAdvance => "tutorial_advance",
            Self::TutorialDismiss => "tutorial_dismiss",
            Self::TutorialShowMe => "tutorial_show_me",
            Self::AssistantSetTab { .. } => "assistant_set_tab",
            Self::AssistantRunPlaybook { .. } => "assistant_run_playbook",
            Self::AssistantNewThread => "assistant_new_thread",
            Self::AssistantApprovePendingPatch => "assistant_approve_pending_patch",
            Self::AssistantDiscardPendingPatch => "assistant_discard_pending_patch",
            Self::AssistantRepreviewPendingPatch => "assistant_repreview_pending_patch",
            Self::DirectEditApply => "direct_edit_apply",
            Self::SurfaceKnitApply { .. } => "surface_knit_apply",
            Self::SurfaceThickenApply { .. } => "surface_thicken_apply",
            Self::MoldSetPullDir { .. } => "mold_set_pull_dir",
            Self::MoldSetMinDraftDeg { .. } => "mold_set_min_draft_deg",
            Self::ExplodeAuto => "explode_auto",
            Self::ExplodeCollapse => "explode_collapse",
            Self::ExplodeSetFactor { .. } => "explode_set_factor",
            Self::SimApplyMaterial { .. } => "sim_apply_material",
            Self::SimGenerateMesh => "sim_generate_mesh",
            Self::SimRunFea => "sim_run_fea",
            Self::DesignStudyRefresh => "design_study_refresh",
            Self::DesignStudyRun => "design_study_run",
            Self::DesignStudyCancel => "design_study_cancel",
            Self::ErgoRecompute => "ergo_recompute",
            Self::ErgoSetPosture { .. } => "ergo_set_posture",
            Self::PrintPreflightRecompute => "print_preflight_recompute",
            Self::PrintPreflightClearHighlights => "print_preflight_clear_highlights",
            Self::RenderStudioSetQuality { .. } => "render_studio_set_quality",
            Self::RenderStudioRun { .. } => "render_studio_run",
            Self::RenderStudioCancel => "render_studio_cancel",
            Self::DocSave { .. } => "doc_save",
            Self::DocOpen { .. } => "doc_open",
            Self::SelectBody { .. } => "select_body",
            Self::SelectFace { .. } => "select_face",
            Self::SelectEdge { .. } => "select_edge",
            Self::ClearSelection => "clear_selection",
            Self::SimSetFixedSupport { .. } => "sim_set_fixed_support",
            Self::SimSetLoad { .. } => "sim_set_load",
            Self::SketchStart { .. } => "sketch_start",
            Self::SketchAddConstraint { .. } => "sketch_add_constraint",
            Self::SketchTrim { .. } => "sketch_trim",
            Self::SketchOffset { .. } => "sketch_offset",
            Self::SketchFillet { .. } => "sketch_fillet",
            Self::SketchRegionBoolean { .. } => "sketch_region_boolean",
            Self::SketchFinish { .. } => "sketch_finish",
            Self::AssemblyInsert => "assembly_insert",
            Self::AssemblyAddMate { .. } => "assembly_add_mate",
            Self::AssemblyCheckInterference => "assembly_check_interference",
            Self::AssemblyStepJoint { .. } => "assembly_step_joint",
            Self::DrawingGenerate { .. } => "drawing_generate",
            Self::CamGenerate { .. } => "cam_generate",
            Self::SimRunCfd { .. } => "sim_run_cfd",
            Self::SimRunMbd { .. } => "sim_run_mbd",
            Self::SimOpenSetup => "sim_open_setup",
            Self::SimSetElementOrder { .. } => "sim_set_element_order",
            Self::SimSetStudyKind { .. } => "sim_set_study_kind",
            Self::SimSetPlotMode { .. } => "sim_set_plot_mode",
            Self::SimAddSupport { .. } => "sim_add_support",
            Self::SimRemoveSupport { .. } => "sim_remove_support",
            Self::SimSelectSupport { .. } => "sim_select_support",
            Self::SimAddLoad { .. } => "sim_add_load",
            Self::SimRemoveLoad { .. } => "sim_remove_load",
            Self::SimSelectLoad { .. } => "sim_select_load",
            Self::SimSetMeshControl { .. } => "sim_set_mesh_control",
            Self::CamOpenSetup => "cam_open_setup",
            Self::CamSimulateStock => "cam_simulate_stock",
            Self::CamSetDialect { .. } => "cam_set_dialect",
            Self::CamToggleOverlay { .. } => "cam_toggle_overlay",
            Self::MotionOpenSetup => "motion_open_setup",
            Self::MotionAddJoint { .. } => "motion_add_joint",
            Self::MotionSimulate { .. } => "motion_simulate",
            Self::MotionScrub { .. } => "motion_scrub",
            Self::MotionReset => "motion_reset",
            Self::MotionTogglePlay => "motion_toggle_play",
            Self::MotionSetBodyFixed { .. } => "motion_set_body_fixed",
            Self::ToolSetupSetParam { .. } => "tool_setup_set_param",
            Self::ToolSetupApply => "tool_setup_apply",
            Self::AssistantOptimizeDesign { .. } => "assistant_optimize_design",
            Self::UiClick { .. } => "ui_click",
            Self::UiType { .. } => "ui_type",
            Self::UiSelectOption { .. } => "ui_select_option",
            Self::UiKeyPress { .. } => "ui_key_press",
        }
    }
}

/// Structured outcome returned after executing a [`StudioAction`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudioActionResult {
    /// `true` when the action completed successfully.
    pub ok: bool,
    /// Concise human-readable summary of the executed action or failure reason.
    pub summary: String,
    /// Active Studio status toast text after execution, if any.
    pub toast: Option<String>,
    /// Fresh [`StudioAutomationState`] snapshot captured immediately after execution.
    pub state: Option<StudioAutomationState>,
    /// Optional structured JSON payload with action-specific metadata.
    pub data: Value,
}

impl StudioActionResult {
    /// Constructs a failure [`StudioActionResult`] with `ok: false` and null `data`.
    #[must_use]
    pub fn error(summary: impl Into<String>) -> Self {
        Self {
            ok: false,
            summary: summary.into(),
            toast: None,
            state: None,
            data: Value::Null,
        }
    }
}

/// Action request paired with its single-use reply channel for live UI-thread dispatch.
#[derive(Debug)]
pub struct LiveActionEnvelope {
    /// Requested Studio action to execute on the live GUI state.
    pub action: StudioAction,
    /// One-shot reply sender resolved after the GUI finishes mutating and syncing state.
    pub reply_tx: oneshot::Sender<Result<StudioActionResult, String>>,
}

/// Cloneable async sender handle dispatching [`StudioAction`] requests onto the live Studio UI loop.
#[derive(Clone, Debug)]
pub struct LiveStudioController {
    tx: mpsc::UnboundedSender<LiveActionEnvelope>,
}

/// Receiving end consumed by the live Studio UI pump loop to execute incoming [`StudioAction`] requests.
#[derive(Debug)]
pub struct LiveActionReceiver {
    rx: mpsc::UnboundedReceiver<LiveActionEnvelope>,
}

impl LiveStudioController {
    /// Creates a paired `(LiveStudioController, LiveActionReceiver)` unbounded async channel.
    #[must_use]
    pub fn channel() -> (Self, LiveActionReceiver) {
        let (tx, rx) = mpsc::unbounded_channel();
        (Self { tx }, LiveActionReceiver { rx })
    }

    /// Dispatches `action` to the live Studio receiver and awaits its execution result.
    ///
    /// # Errors
    ///
    /// Returns an error string if the live receiver has been dropped, the reply channel
    /// closed unexpectedly, or the action handler reported an error.
    pub async fn dispatch(&self, action: StudioAction) -> Result<StudioActionResult, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(LiveActionEnvelope { action, reply_tx })
            .map_err(|_| "live studio controller receiver is closed".to_owned())?;
        reply_rx
            .await
            .map_err(|_| "live studio action handler dropped reply channel".to_owned())?
    }

    /// Returns `true` when the paired [`LiveActionReceiver`] has been dropped.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

impl LiveActionReceiver {
    /// Awaits the next [`LiveActionEnvelope`] sent by any [`LiveStudioController`] clone,
    /// returning `None` once all controllers have been dropped.
    pub async fn recv(&mut self) -> Option<LiveActionEnvelope> {
        self.rx.recv().await
    }

    /// Attempts to receive the next [`LiveActionEnvelope`] without awaiting.
    ///
    /// # Errors
    ///
    /// Returns [`mpsc::error::TryRecvError`] when the channel is empty or disconnected.
    pub fn try_recv(&mut self) -> Result<LiveActionEnvelope, mpsc::error::TryRecvError> {
        self.rx.try_recv()
    }
}
