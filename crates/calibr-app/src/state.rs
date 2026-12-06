//! Declarative Studio workbench state driving layout, inspectors, overlays, and 3D scene composition.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cadr::brep::FaceId;
use calibr::model::{BodyId, CstDocument, CstPatch, LifecycleState, ModelStore};
use calibr::sketch::{IconCullConfig, Sketch2d};
use calibr::step::StepImportReport;
use calibr::view::{
    CadScene, HoverState, MeasurePrecision, MeasureResult, NavPreset, OverlayScene, PickEntity,
    PickHit, ProjectionMode, SceneBvh, ShadingMode, StandardView, ThemeMode,
};
use serde::{Deserialize, Serialize};

use crate::components::icons::CadIcon;
use crate::document::{
    CommandHistory, ImportedFileResult, compute_scene_mass_props, count_scene_faces,
    default_material_for_index, export_scene_to_disk, import_file_from_disk, upsert_param_patch,
};
use crate::error::AppError;

/// Top-bar Row 1 height in logical pixels.
pub const TOP_BAR_ROW1_PX: u32 = 38;
/// Tool-strip Row 2 height in logical pixels.
pub const TOOL_STRIP_ROW2_PX: u32 = 36;
/// Left sidebar dock width in logical pixels when open.
pub const LEFT_DOCK_WIDTH_PX: u32 = 244;
/// Contextual right inspector dock width in logical pixels when active.
pub const RIGHT_INSPECTOR_WIDTH_PX: u32 = 260;
/// Bottom status strip height in logical pixels when visible.
pub const STATUS_BAR_HEIGHT_PX: u32 = 28;

/// Top-level modeling workspace tabs shown in Row 1 of the Studio top bar.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum WorkspaceMode {
    /// Parametric 3D B-Rep modeling, booleans, patterns, and direct face editing.
    #[default]
    Part,
    /// Planar 2D constraint sketching and profile extraction.
    Sketch,
    /// Multi-part assembly mate constraints and interference checking.
    Assembly,
    /// Associative 2D engineering drawings and GD&T projection views.
    Drawing,
    /// Sheet-metal flanges, bends, and flat-pattern unfolding.
    SheetMetal,
    /// Structural FEA and modal simulation setup and contours.
    Sim,
    /// Diagnostics, multi-plane sections, measurement, and STEP/Diff inspection.
    Inspect,
}

impl WorkspaceMode {
    /// All 7 workspace tabs in canonical top-bar order.
    pub const ALL: [Self; 7] = [
        Self::Part,
        Self::Sketch,
        Self::Assembly,
        Self::Drawing,
        Self::SheetMetal,
        Self::Sim,
        Self::Inspect,
    ];

    /// Short segmented-tab label displayed beside the workspace vector icon.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Part => "Part",
            Self::Sketch => "Sketch",
            Self::Assembly => "Assembly",
            Self::Drawing => "Drawing",
            Self::SheetMetal => "SheetMetal",
            Self::Sim => "Sim",
            Self::Inspect => "Inspect",
        }
    }

    /// Vector icon paired with this workspace mode.
    #[must_use]
    pub const fn icon(self) -> CadIcon {
        match self {
            Self::Part => CadIcon::Part,
            Self::Sketch => CadIcon::Sketch,
            Self::Assembly => CadIcon::Assembly,
            Self::Drawing => CadIcon::Drawing,
            Self::SheetMetal => CadIcon::SheetMetal,
            Self::Sim => CadIcon::Sim,
            Self::Inspect => CadIcon::Inspect,
        }
    }

    /// Maps keyboard shortcut digits `1..=7` to workspace modes.
    #[must_use]
    pub const fn from_digit(digit: u8) -> Option<Self> {
        match digit {
            1 => Some(Self::Part),
            2 => Some(Self::Sketch),
            3 => Some(Self::Assembly),
            4 => Some(Self::Drawing),
            5 => Some(Self::SheetMetal),
            6 => Some(Self::Sim),
            7 => Some(Self::Inspect),
            _ => None,
        }
    }
}

/// Exact computed chrome and viewport layout metrics for a given frame size and [`StudioState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutMetrics {
    /// Full window width in pixels.
    pub width: u32,
    /// Full window height in pixels.
    pub height: u32,
    /// Combined top chrome height in pixels (`<= 76`).
    pub top_bar_px: u32,
    /// Left dock width in pixels (`0` when closed or Zen).
    pub left_dock_px: u32,
    /// Right inspector width in pixels (`0` when idle, `ExportModal`, or Zen).
    pub right_inspector_px: u32,
    /// Bottom status strip height in pixels (`0` in Zen mode).
    pub bottom_bar_px: u32,
    /// Viewport rectangle `[x, y, w, h]` in pixels.
    pub viewport_rect: [u32; 4],
    /// Ratio of viewport canvas area to total window area (`[0.0, 1.0]`).
    pub viewport_area_ratio: f64,
}

/// Computes deterministic CSS-matching [`LayoutMetrics`] for `state` at `width x height`.
#[must_use]
pub fn compute_layout(state: &StudioState, width: u32, height: u32) -> LayoutMetrics {
    let top_bar_px = if state.zen_mode {
        TOP_BAR_ROW1_PX
    } else {
        TOP_BAR_ROW1_PX + TOOL_STRIP_ROW2_PX
    };
    let bottom_bar_px = if state.zen_mode {
        0
    } else {
        STATUS_BAR_HEIGHT_PX
    };
    let left_dock_px = if state.zen_mode || !state.left_dock_open {
        0
    } else {
        LEFT_DOCK_WIDTH_PX
    };
    let right_inspector_px = if state.zen_mode || !state.inspector.is_docked() {
        0
    } else {
        RIGHT_INSPECTOR_WIDTH_PX
    };

    let vp_w = width
        .saturating_sub(left_dock_px)
        .saturating_sub(right_inspector_px)
        .max(1);
    let vp_h = height
        .saturating_sub(top_bar_px)
        .saturating_sub(bottom_bar_px)
        .max(1);
    let total_area = f64::from(width.max(1)) * f64::from(height.max(1));
    let vp_area = f64::from(vp_w) * f64::from(vp_h);

    LayoutMetrics {
        width,
        height,
        top_bar_px,
        left_dock_px,
        right_inspector_px,
        bottom_bar_px,
        viewport_rect: [left_dock_px, top_bar_px, vp_w, vp_h],
        viewport_area_ratio: vp_area / total_area,
    }
}

/// Contextual right inspector panel state (`Hidden` and `ExportModal` consume `0 px` dock width).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum InspectorPanel {
    /// Idle workbench state: right inspector collapsed to `0 px`.
    #[default]
    Hidden,
    /// Active parametric feature editor (`Extrude`, `Revolve`, `Hole`, `Chamfer`, `Config`).
    FeatureEdit {
        /// Inspector card title.
        title: String,
        /// Editable `(parameter_name, expression_or_value)` rows.
        fields: Vec<(String, String)>,
        /// Toggle chips `(label, is_active)` (for example `Symmetric`, `Cut`, `Merge`).
        mode_chips: Vec<(String, bool)>,
    },
    /// Active direct-edit operation panel showing PTN preservation status.
    DirectEdit {
        /// Direct edit panel title.
        title: String,
        /// Operation kind label (`MoveFace`, `OffsetFace`, `DeleteFace`).
        op_name: String,
        /// Formatted translation or offset readout.
        delta_label: String,
        /// Downstream PTN health summary.
        ptn_status: String,
    },
    /// Vendor STEP import and sewing healing diagnostics drawer.
    HealReport(StepImportReport),
    /// Exact CAD measurement probe result drawer.
    Measure(MeasureResult),
    /// Git-diffable `.calibr` CST revision comparison paired with physical property deltas.
    CstDiff {
        /// Original base revision CST lines.
        old_lines: Vec<String>,
        /// Modified target revision CST lines.
        new_lines: Vec<String>,
        /// Signed enclosed volume delta in `mm^3`.
        volume_delta_mm3: f64,
        /// Signed part mass delta in grams (`g`).
        mass_delta_g: f64,
    },
    /// Structured error inspector for PTN resolution, unhealable faces, or parameter cycles.
    ErrorDetail {
        /// Human-readable error title.
        title: String,
        /// Machine error variant code.
        code: String,
        /// Exact error diagnostic message.
        detail: String,
        /// Actionable recovery guidance.
        hint: String,
    },
    /// Local topology verification and undo ring buffer inspector.
    ModelStoreDrawer {
        /// Result of manifold and Euler-Poincare checks (`true` = PASS).
        check_ok: bool,
        /// Summed `(vertices, edges, faces)` counts across active solids.
        vef: (usize, usize, usize),
        /// Summed inner hole loop count `R` across active solids.
        euler_r: usize,
        /// Summed Euler-Poincare characteristic `V - E + F - R`.
        euler_chi: isize,
        /// Number of checked B-Rep solids in the scene.
        solid_count: usize,
        /// Shortened canonical BLAKE3 CST digest.
        digest_short: String,
        /// Maximum capacity of the undo ring buffer.
        undo_capacity: usize,
        /// Recorded undo ring entries in newest-first order.
        undo_entries: Vec<String>,
    },
    /// Centered unified export modal supporting STEP, mesh, and 2D true-arc vector formats.
    ExportModal {
        /// Active selected export target label (`STEP AP242`, `STL`, `3MF`, `OBJ`, `GLB`, `DXF`, `SVG`).
        active_format: String,
        /// Export target unit string (`mm`, `m`, `in`).
        unit: String,
        /// Tessellation detail toggle (`true` = `Fine`, `false` = `Drag`).
        lod_fine: bool,
        /// Tessellated triangle count under the active LOD.
        tri_count: usize,
        /// Exact B-Rep face count across active solids for STEP/2D interchange formats.
        face_count: usize,
        /// Exact or estimated serialized export size in bytes.
        est_bytes: usize,
    },
}

impl InspectorPanel {
    /// Returns `true` when this panel occupies the right docked inspector column (`260 px`).
    #[must_use]
    pub const fn is_docked(&self) -> bool {
        !matches!(self, Self::Hidden | Self::ExportModal { .. })
    }
}

/// Feature tree node row displayed in the Left Dock `FEATURES` section and bottom timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureTreeRow {
    /// Stable numeric feature identifier.
    pub id: u64,
    /// Monochrome/accent vector icon for the feature kind.
    pub icon: CadIcon,
    /// Display name of the feature in the DAG tree.
    pub label: String,
    /// Direct or transitive suppression state.
    pub suppressed: bool,
    /// Excluded past the current rollback cursor position.
    pub rolled_back: bool,
    /// Error badge flag when feature evaluation or PTN resolution failed.
    pub has_error: bool,
    /// Active selection highlight flag in the tree and timeline.
    pub is_selected: bool,
}

/// Solid or open-surface body row displayed in the Left Dock `BODIES` section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BodyTreeRow {
    /// Stable body identifier.
    pub id: u64,
    /// User-visible body label.
    pub label: String,
    /// `true` for open unclosed surface shells, `false` for watertight solids.
    pub is_open_surface: bool,
    /// Viewport visibility toggle.
    pub visible: bool,
    /// Swatch sRGB hex `[r, g, b]` color matching the body's material.
    pub color_hex: [u8; 3],
}

/// Parametric expression row displayed in the Left Dock `PARAMETERS` section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamRow {
    /// Parameter identifier.
    pub name: String,
    /// Raw expression string from `.calibr` CST.
    pub expr: String,
    /// Evaluated formatted scalar/unit value (or error placeholder).
    pub value: String,
    /// Optional inline validation error (`DimensionMismatch`, `ParameterCycle`, etc.).
    pub error: Option<String>,
}

/// One entry `(label, shortcut, icon)` displayed in the `Ctrl+K` command palette.
pub type CommandPaletteItem = (String, String, CadIcon);

/// Active `Ctrl+K` fuzzy command palette `(query, results)` overlay state.
pub type CommandPaletteState = (String, Vec<CommandPaletteItem>);

/// World-anchored dimension callout `(world_a, world_b, world_text_pos, label)` projected at render time.
pub type WorldCallout = ([f64; 3], [f64; 3], [f64; 3], String);

/// Floating viewport numeric/expression HUD state (`Tab` cycles fields, `Enter` commits).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimHudState {
    /// Header title of the active dimension HUD.
    pub title: String,
    /// Ordered `(parameter_name, draft_expression)` pairs.
    pub fields: Vec<(String, String)>,
    /// Index of the currently focused input field.
    pub active_idx: usize,
}

/// Floating right-mouse-button viewport context menu anchor and picked entity metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContextMenuState {
    /// Viewport-local X coordinate in logical pixels.
    pub x: f64,
    /// Viewport-local Y coordinate in logical pixels.
    pub y: f64,
    /// Picked body under the cursor, if any.
    pub body_id: Option<BodyId>,
    /// Picked B-Rep face under the cursor, if any.
    pub face_id: Option<FaceId>,
}

/// Mode for the pure-Rust file open/save path prompt modal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilePromptMode {
    /// Open or import a `.calibr`, `.step`, `.stl`, `.3mf`, `.obj`, `.glb`, or `.dxf` file.
    Open,
    /// Save the active `.calibr` CST document to disk.
    Save,
}

/// Pure-Rust file path prompt dialog state (`Ctrl+O` / `Ctrl+S`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilePromptState {
    /// Whether opening or saving a file.
    pub mode: FilePromptMode,
    /// Editable filesystem path string.
    pub path_input: String,
}

/// Cached physical mass and volume properties for the current `geometry_revision`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MassPropsCache {
    geometry_revision: u64,
    summary: String,
}

/// Reference-counted initial state wrapper implementing `PartialEq` by pointer identity for Dioxus props.
#[derive(Debug, Clone)]
pub struct InitialStudioState(pub Arc<StudioState>);

impl PartialEq for InitialStudioState {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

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
    /// Active workspace tab (`Part`, `Sketch`, `Assembly`, `Drawing`, `SheetMetal`, `Sim`, `Inspect`).
    pub workspace: WorkspaceMode,
    /// Active tool button highlighted in Row 2.
    pub active_tool: Option<CadIcon>,
    /// UI and viewport color theme (`Dark` or `Light`).
    pub theme: ThemeMode,
    /// Collapses docks and secondary toolbars so canvas occupies `>= 94%` (`Z` toggle).
    pub zen_mode: bool,
    /// Left dock visibility flag (`244 px` when open, `0 px` when closed or zen).
    pub left_dock_open: bool,
    /// Contextual right inspector state (`Hidden` when idle = `0 px`).
    pub inspector: InspectorPanel,
    /// Active `Ctrl+K` fuzzy command palette `(query, results)` overlay.
    pub command_palette: Option<CommandPaletteState>,
    /// Active hover tooltip `(icon, title, shortcut, description)` overlay.
    pub tooltip: Option<(CadIcon, String, String, String)>,
    /// Empty startup hub & new-document template modal toggle.
    pub startup_modal: bool,
    /// Suppression cascade warning dialog `(blocked_feature, dependent_features)`.
    pub cascade_dialog: Option<(String, Vec<String>)>,
    /// Bottom notification pill `(is_error, message)`.
    pub toast: Option<(bool, String)>,
    /// Zero-based index inside `features` after which the orange `RollbackCursor` bar is drawn.
    pub rollback_index: Option<usize>,
    /// Ordered feature rows shown in the Left Dock and bottom timeline.
    pub features: Vec<FeatureTreeRow>,
    /// Solid and open-surface bodies listed in the Left Dock.
    pub bodies: Vec<BodyTreeRow>,
    /// Parametric variables listed in the Left Dock.
    pub params: Vec<ParamRow>,
    /// Compact sketch DOF or conflict status string rendered in the status strip.
    pub sketch_dof_label: String,
    /// Active mouse/trackpad viewport navigation binding preset.
    pub nav_preset: NavPreset,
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
    /// Last reported physical viewport pixel dimensions `(width, height)`.
    pub viewport_size: (u32, u32),
    /// Real measured duration of the most recent viewport render in milliseconds.
    pub last_render_ms: Option<f64>,
    /// Real `CstDocument` undo/redo patch history, dirty flag, file path, and WAL recovery buffer.
    pub history: CommandHistory,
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
    /// Currently isolated body identifier (all other bodies hidden), if any.
    pub isolated_body: Option<BodyId>,
    /// Editable output filesystem path used by `InspectorPanel::ExportModal`.
    pub export_path: String,
    /// Most recent ray-pick hit stack ordered for `Select Other` scroll cycling.
    pub last_pick_hits: Vec<PickHit>,
    /// Active index into `last_pick_hits` for `Select Other` cycling.
    pub last_pick_index: usize,
    pub(crate) bvh_cache: Option<(u64, Arc<SceneBvh>)>,
    pub(crate) bvh_build_count: u64,
    pub(crate) mesh_rebuild_count: u64,
    pub(crate) mass_props_cache: Option<MassPropsCache>,
}

impl Default for StudioState {
    fn default() -> Self {
        Self {
            doc_title: "untitled.calibr".to_string(),
            lifecycle: LifecycleState::InWork,
            configs: vec!["Default".to_string()],
            active_config: "Default".to_string(),
            workspace: WorkspaceMode::Part,
            active_tool: None,
            theme: ThemeMode::Dark,
            zen_mode: false,
            left_dock_open: true,
            inspector: InspectorPanel::Hidden,
            command_palette: None,
            tooltip: None,
            startup_modal: false,
            cascade_dialog: None,
            toast: None,
            rollback_index: None,
            features: Vec::new(),
            bodies: Vec::new(),
            params: Vec::new(),
            sketch_dof_label: "Manifold Ready".to_string(),
            nav_preset: NavPreset::Calibr,
            fps_label: "-- ms".to_string(),
            selection_label: "0 selected".to_string(),
            unit_label: "mm".to_string(),
            scene: CadScene::new(),
            overlay: OverlayScene::new(),
            active_mode_pill_open: false,
            nav_menu_open: false,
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
            viewport_size: (1196, 798),
            last_render_ms: None,
            history: CommandHistory::default(),
            dim_hud: None,
            context_menu: None,
            file_prompt: None,
            hovered_file: None,
            dirty_close_prompt: false,
            isolated_body: None,
            export_path: "calibr_export.step".to_string(),
            last_pick_hits: Vec::new(),
            last_pick_index: 0,
            bvh_cache: None,
            bvh_build_count: 0,
            mesh_rebuild_count: 0,
            mass_props_cache: None,
        }
    }
}

impl StudioState {
    /// Bumps the monotonic viewport scene revision so the custom widget repaints.
    pub fn bump_scene_revision(&mut self) {
        self.scene_revision = self.scene_revision.saturating_add(1);
    }

    /// Bumps the geometry revision (invalidating cached `SceneBvh` and mass properties) and scene revision.
    pub fn bump_geometry_revision(&mut self) {
        self.geometry_revision = self.geometry_revision.saturating_add(1);
        self.bvh_cache = None;
        self.mass_props_cache = None;
        self.bump_scene_revision();
    }

    /// Bumps the sketch/overlay revision and scene revision.
    pub fn bump_sketch_revision(&mut self) {
        self.sketch_revision = self.sketch_revision.saturating_add(1);
        self.bump_scene_revision();
    }

    /// Returns the total number of times `SceneBvh` has been rebuilt (diagnostic/test counter).
    #[must_use]
    pub const fn bvh_build_count(&self) -> u64 {
        self.bvh_build_count
    }

    /// Returns the total number of times render meshes have been rebuilt (diagnostic/test counter).
    #[must_use]
    pub const fn mesh_rebuild_count(&self) -> u64 {
        self.mesh_rebuild_count
    }

    /// Returns `true` when unsaved edits exist in the active document history.
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.history.dirty
    }

    /// Updates cached viewport pixel dimensions.
    pub fn set_viewport_size(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.viewport_size = (width, height);
        }
    }

    /// Orbits the active 3D camera by pixel deltas `(dx, dy)` without rebuilding any meshes.
    pub fn orbit_by(&mut self, dx: f64, dy: f64) {
        let scale = 0.008;
        self.scene.camera.orbit(-dx * scale, -dy * scale);
        self.bump_scene_revision();
    }

    /// Pans the active 3D camera by pixel deltas `(dx, dy)`.
    pub fn pan_by(&mut self, dx: f64, dy: f64) {
        let h = f64::from(self.viewport_size.1.max(1));
        self.scene.camera.pan(-dx / h, dy / h);
        self.bump_scene_revision();
    }

    /// Zooms the active 3D camera toward normalized cursor coordinates `(ndc_x, ndc_y)`.
    pub fn zoom_by(&mut self, delta_y: f64, ndc_x: f64, ndc_y: f64) {
        let factor = if delta_y > 0.0 { 1.12 } else { 1.0 / 1.12 };
        self.scene.camera.zoom_toward_cursor(ndc_x, ndc_y, factor);
        self.bump_scene_revision();
    }

    /// Fits all visible bodies into the active viewport without rebuilding meshes.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::View`] if camera fitting fails.
    pub fn fit_all(&mut self) -> Result<(), AppError> {
        let aspect =
            f64::from(self.viewport_size.0.max(1)) / f64::from(self.viewport_size.1.max(1));
        self.scene.fit_all(aspect)?;
        self.bump_scene_revision();
        Ok(())
    }

    /// Snaps the camera to a standard orthogonal or isometric view without rebuilding meshes.
    pub fn snap_view(&mut self, view: StandardView) {
        let bbox = self.scene.bounding_box();
        self.scene.camera.snap_view(view, bbox);
        self.bump_scene_revision();
    }

    /// Toggles between Perspective and Orthographic projection.
    pub fn toggle_projection(&mut self) {
        self.scene.camera.projection = match self.scene.camera.projection {
            ProjectionMode::Perspective => ProjectionMode::Orthographic,
            ProjectionMode::Orthographic => ProjectionMode::Perspective,
        };
        self.bump_scene_revision();
    }

    /// Switches viewport shading mode and closes the shading dropdown.
    pub fn set_shading_mode(&mut self, mode: ShadingMode) {
        self.scene.shading = mode;
        self.active_mode_pill_open = false;
        self.bump_scene_revision();
    }

    /// Toggles Dark / Light theme across UI and 3D viewport.
    pub fn toggle_theme(&mut self) {
        self.theme = match self.theme {
            ThemeMode::Dark => ThemeMode::Light,
            ThemeMode::Light => ThemeMode::Dark,
        };
        self.scene.theme = self.theme;
        self.bump_scene_revision();
    }

    /// Toggles Zen mode (`>= 94%` viewport area).
    pub fn toggle_zen_mode(&mut self) {
        self.zen_mode = !self.zen_mode;
        self.bump_scene_revision();
    }

    /// Switches active workspace mode (`Part`, `Sketch`, `Assembly`, `Drawing`, `SheetMetal`, `Sim`, `Inspect`).
    pub fn set_workspace(&mut self, mode: WorkspaceMode) {
        self.workspace = mode;
        self.active_tool = None;
    }

    /// Toggles the `Ctrl+K` command palette overlay.
    pub fn toggle_command_palette(&mut self) {
        if self.command_palette.is_some() {
            self.command_palette = None;
        } else {
            self.command_palette = Some((String::new(), default_palette_items()));
        }
    }

    /// Dismisses transient overlays (command palette, dropdowns, modals, context menu, HUD).
    pub fn dismiss_overlays(&mut self) {
        self.command_palette = None;
        self.active_mode_pill_open = false;
        self.nav_menu_open = false;
        self.tooltip = None;
        self.cascade_dialog = None;
        self.toast = None;
        self.context_menu = None;
        self.dim_hud = None;
        self.file_prompt = None;
        self.dirty_close_prompt = false;
        if matches!(self.inspector, InspectorPanel::ExportModal { .. }) {
            self.inspector = InspectorPanel::Hidden;
        }
    }

    /// Returns the cached [`SceneBvh`] for the current `geometry_revision`, building it once on miss.
    pub fn cached_bvh(&mut self) -> Arc<SceneBvh> {
        if let Some((rev, ref bvh)) = self.bvh_cache
            && rev == self.geometry_revision
        {
            return Arc::clone(bvh);
        }
        let bvh = Arc::new(SceneBvh::build(&self.scene));
        self.bvh_build_count = self.bvh_build_count.saturating_add(1);
        self.bvh_cache = Some((self.geometry_revision, Arc::clone(&bvh)));
        bvh
    }

    /// Computes world-space picking tolerance corresponding to `px` screen pixels at the camera target.
    #[must_use]
    pub fn pixel_pick_tolerance(&self, px: f64) -> f64 {
        let h = f64::from(self.viewport_size.1.max(1));
        let half_h = 0.5 * h;
        let world_tol = match self.scene.camera.projection {
            ProjectionMode::Perspective => {
                let dx = self.scene.camera.target[0] - self.scene.camera.eye[0];
                let dy = self.scene.camera.target[1] - self.scene.camera.eye[1];
                let dz = self.scene.camera.target[2] - self.scene.camera.eye[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-3);
                dist * (self.scene.camera.fov_y * 0.5).tan() * (px / half_h)
            }
            ProjectionMode::Orthographic => self.scene.camera.ortho_half_height * (px / half_h),
        };
        world_tol.max(1e-4)
    }

    fn ray_for_pixel(&self, px: f64, py: f64) -> ([f64; 3], [f64; 3]) {
        let w = f64::from(self.viewport_size.0.max(1));
        let h = f64::from(self.viewport_size.1.max(1));
        let ndc_x = (px / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (py / h) * 2.0;
        let aspect = w / h;
        self.scene.camera.screen_ray(ndc_x, ndc_y, aspect)
    }

    fn apply_pick_hit(&mut self, hit: PickHit, suffix: Option<(usize, usize)>) {
        self.scene.selection.selected_bodies.clear();
        self.scene.selection.selected_faces.clear();
        self.scene.selection.selected_edges.clear();
        let base = match hit.entity {
            PickEntity::Face(face_id) => {
                self.scene
                    .selection
                    .selected_faces
                    .insert((hit.body_id, face_id));
                format!("Face {} (Body {})", face_id.index(), hit.body_id.0)
            }
            PickEntity::Edge(edge_id) => {
                self.scene
                    .selection
                    .selected_edges
                    .insert((hit.body_id, edge_id));
                format!("Edge {} (Body {})", edge_id.index(), hit.body_id.0)
            }
            PickEntity::Vertex(vertex_id) => {
                self.scene.selection.selected_bodies.insert(hit.body_id);
                format!("Vertex {} (Body {})", vertex_id.index(), hit.body_id.0)
            }
        };
        self.selection_label = match suffix {
            Some((idx, total)) if total > 1 => format!("{base} [{}/{total}]", idx + 1),
            _ => base,
        };
    }

    /// Performs exact cached SAH BVH ray picking at viewport pixel `(px, py)` using screen-space
    /// pixel tolerances and updates selection state and the `Select Other` hit stack.
    pub fn pick_at(&mut self, px: f64, py: f64) {
        let (origin, dir) = self.ray_for_pixel(px, py);
        let edge_tol = self.pixel_pick_tolerance(6.0);
        let vert_tol = self.pixel_pick_tolerance(9.0);
        let bvh = self.cached_bvh();
        let hits = bvh.pick_ray(origin, dir, edge_tol, vert_tol);
        self.last_pick_hits = hits;
        self.last_pick_index = 0;

        if let Some(&hit) = self.last_pick_hits.first() {
            let total = self.last_pick_hits.len();
            self.apply_pick_hit(hit, Some((0, total)));
        } else {
            self.scene.selection.selected_bodies.clear();
            self.scene.selection.selected_faces.clear();
            self.scene.selection.selected_edges.clear();
            self.selection_label = "0 selected".to_string();
        }
        self.bump_scene_revision();
    }

    /// Performs cached SAH BVH hover picking at viewport pixel `(px, py)` and repaints only when hover changes.
    pub fn hover_at(&mut self, px: f64, py: f64) {
        let (origin, dir) = self.ray_for_pixel(px, py);
        let edge_tol = self.pixel_pick_tolerance(6.0);
        let vert_tol = self.pixel_pick_tolerance(9.0);
        let bvh = self.cached_bvh();
        let hits = bvh.pick_ray(origin, dir, edge_tol, vert_tol);

        let next_hover = if let Some(hit) = hits.first() {
            match hit.entity {
                PickEntity::Face(fid) => HoverState {
                    body_id: Some(hit.body_id),
                    face_id: Some(fid),
                    edge_id: None,
                    vertex_id: None,
                },
                PickEntity::Edge(eid) => HoverState {
                    body_id: Some(hit.body_id),
                    face_id: None,
                    edge_id: Some(eid),
                    vertex_id: None,
                },
                PickEntity::Vertex(vid) => HoverState {
                    body_id: Some(hit.body_id),
                    face_id: None,
                    edge_id: None,
                    vertex_id: Some(vid),
                },
            }
        } else {
            HoverState::default()
        };

        if self.scene.hover != next_hover {
            self.scene.hover = next_hover;
            self.bump_scene_revision();
        }
    }

    /// Cycles the active selection through overlapping `Select Other` ray hits (`delta` = `+1` or `-1`).
    pub fn cycle_select_other(&mut self, delta: i32) -> bool {
        let total = self.last_pick_hits.len();
        if total <= 1 {
            return false;
        }
        let step = if delta >= 0 { 1 } else { total - 1 };
        self.last_pick_index = (self.last_pick_index + step) % total;
        if let Some(&hit) = self.last_pick_hits.get(self.last_pick_index) {
            self.apply_pick_hit(hit, Some((self.last_pick_index, total)));
            self.bump_scene_revision();
            return true;
        }
        false
    }

    /// Computes or returns the cached always-on mass-properties & measure status strip label.
    #[must_use]
    pub fn live_mass_props_label(&mut self) -> String {
        if let Some((res, _)) = self.active_measures.last() {
            return format!("Dist: {:.2} mm", res.min_distance_mm);
        }
        if let Some(ref cache) = self.mass_props_cache
            && cache.geometry_revision == self.geometry_revision
        {
            return cache.summary.clone();
        }
        let (vol_cm3, area_cm2, mass_g) = compute_scene_mass_props(&self.scene);
        let summary = if vol_cm3 > 1e-6 {
            format!("Vol {vol_cm3:.2} cm³ · {mass_g:.1} g · {area_cm2:.1} cm²")
        } else {
            "0.00 cm³ · 0.0 g".to_string()
        };
        self.mass_props_cache = Some(MassPropsCache {
            geometry_revision: self.geometry_revision,
            summary: summary.clone(),
        });
        summary
    }

    /// Ensures `self.history.doc` reflects `self.params` when starting from a showcase scene.
    fn ensure_history_seeded(&mut self) {
        if !self.params.is_empty() && self.history.undo_stack.undo_len() == 0 && !self.history.dirty
        {
            let doc_params = self.history.extract_param_rows();
            if doc_params
                .iter()
                .all(|dp| self.params.iter().all(|sp| sp.name != dp.name))
            {
                self.history = CommandHistory::from_params(&self.params);
            }
        }
    }

    /// Applies a real `CstPatch` to `self.history.doc`, syncs UI parameters, and triggers live regen.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if the patch fails validation.
    pub fn apply_cst_patch(
        &mut self,
        patch: CstPatch,
        label: impl Into<String>,
    ) -> Result<(), AppError> {
        self.ensure_history_seeded();
        self.history.apply_patch(patch, label)?;
        self.sync_params_from_history();
        self.bump_geometry_revision();
        Ok(())
    }

    /// Applies an editable parameter expression update via [`CommandHistory`] and triggers live regen.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if the parameter name or expression is invalid.
    pub fn apply_param_edit(&mut self, name: &str, expr: &str) -> Result<(), AppError> {
        let trimmed_name = name.trim();
        let trimmed_expr = expr.trim();
        if trimmed_name.is_empty() || trimmed_expr.is_empty() {
            return Err(AppError::Cli(
                "parameter name and expression must be non-empty".to_string(),
            ));
        }
        let patch = upsert_param_patch(trimmed_name, trimmed_expr);
        self.apply_cst_patch(patch, format!("Set {trimmed_name} = {trimmed_expr}"))?;

        if let InspectorPanel::FeatureEdit { ref mut fields, .. } = self.inspector {
            for (k, v) in fields.iter_mut() {
                if k == trimmed_name {
                    *v = trimmed_expr.to_string();
                }
            }
        }
        self.toast = Some((false, format!("Updated {trimmed_name} = {trimmed_expr}")));
        Ok(())
    }

    /// Executes real [`CommandHistory`] Undo, mutating `CstDocument` and syncing UI state.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if reverting the inverse patch fails.
    pub fn undo(&mut self) -> Result<bool, AppError> {
        match self.history.undo()? {
            Some(label) => {
                self.sync_params_from_history();
                self.bump_geometry_revision();
                self.toast = Some((
                    false,
                    format!(
                        "Undo: {label} ({} left)",
                        self.history.undo_stack.undo_len()
                    ),
                ));
                Ok(true)
            }
            None => {
                self.toast = Some((false, "Nothing to undo".to_string()));
                Ok(false)
            }
        }
    }

    /// Executes real [`CommandHistory`] Redo, re-applying the patch to `CstDocument` and syncing UI state.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if re-applying the forward patch fails.
    pub fn redo(&mut self) -> Result<bool, AppError> {
        match self.history.redo()? {
            Some(label) => {
                self.sync_params_from_history();
                self.bump_geometry_revision();
                self.toast = Some((
                    false,
                    format!(
                        "Redo: {label} ({} left)",
                        self.history.undo_stack.redo_len()
                    ),
                ));
                Ok(true)
            }
            None => {
                self.toast = Some((false, "Nothing to redo".to_string()));
                Ok(false)
            }
        }
    }

    fn sync_params_from_history(&mut self) {
        let extracted = self.history.extract_param_rows();
        if !extracted.is_empty() {
            self.params = extracted;
        }
        if let InspectorPanel::FeatureEdit { ref mut fields, .. } = self.inspector {
            for (k, v) in fields.iter_mut() {
                if let Some(p) = self.params.iter().find(|row| &row.name == k) {
                    *v = p.expr.clone();
                }
            }
        }
    }

    /// Toggles or opens `InspectorPanel::FeatureEdit` (`Ctrl+1` and RMB `Edit Feature`).
    pub fn toggle_feature_inspector(&mut self) {
        if self.inspector.is_docked() {
            self.inspector = InspectorPanel::Hidden;
            return;
        }
        self.open_feature_inspector();
    }

    /// Opens `InspectorPanel::FeatureEdit` populated from the selected feature or document parameters.
    pub fn open_feature_inspector(&mut self) {
        self.ensure_history_seeded();
        let title = self.features.iter().find(|f| f.is_selected).map_or_else(
            || "Edit Parameters".to_string(),
            |f| format!("Edit {}", f.label),
        );
        let fields: Vec<(String, String)> = if !self.params.is_empty() {
            self.params
                .iter()
                .map(|p| (p.name.clone(), p.expr.clone()))
                .collect()
        } else {
            self.history
                .extract_param_rows()
                .into_iter()
                .map(|p| (p.name, p.expr))
                .collect()
        };
        self.inspector = InspectorPanel::FeatureEdit {
            title,
            fields,
            mode_chips: vec![
                ("Symmetric".to_string(), false),
                ("Merge".to_string(), true),
            ],
        };
    }

    /// Opens the floating viewport numeric/expression HUD from active inspector or parameter rows.
    pub fn open_dim_hud(&mut self) {
        let (title, fields) = match &self.inspector {
            InspectorPanel::FeatureEdit { title, fields, .. } if !fields.is_empty() => {
                (title.clone(), fields.clone())
            }
            _ => {
                self.ensure_history_seeded();
                let rows = if !self.params.is_empty() {
                    self.params
                        .iter()
                        .take(4)
                        .map(|p| (p.name.clone(), p.expr.clone()))
                        .collect()
                } else {
                    self.history
                        .extract_param_rows()
                        .into_iter()
                        .take(4)
                        .map(|p| (p.name, p.expr))
                        .collect()
                };
                ("Quick Dimensions".to_string(), rows)
            }
        };
        if !fields.is_empty() {
            self.dim_hud = Some(DimHudState {
                title,
                fields,
                active_idx: 0,
            });
        }
    }

    /// Commits all fields in `self.dim_hud` through [`CommandHistory`] and closes the HUD.
    pub fn commit_dim_hud(&mut self) {
        let Some(hud) = self.dim_hud.take() else {
            return;
        };
        let mut applied = 0_usize;
        for (name, expr) in hud.fields {
            if self.apply_param_edit(&name, &expr).is_ok() {
                applied += 1;
            }
        }
        if applied > 0 {
            self.toast = Some((false, format!("Applied {applied} dimension edits")));
        }
    }

    /// Toggles isolating `body_id` (hiding all other bodies) or restores all bodies if already isolated.
    pub fn toggle_isolate_body(&mut self, body_id: BodyId) {
        if self.isolated_body == Some(body_id) {
            self.isolated_body = None;
            for b in self.scene.bodies.values_mut() {
                b.visible = true;
            }
            for row in &mut self.bodies {
                row.visible = true;
            }
            self.toast = Some((false, "Exited isolate mode".to_string()));
        } else {
            self.isolated_body = Some(body_id);
            for (&bid, b) in &mut self.scene.bodies {
                b.visible = bid == body_id;
            }
            for row in &mut self.bodies {
                row.visible = BodyId(row.id) == body_id;
            }
            self.toast = Some((false, format!("Isolated Body {}", body_id.0)));
        }
        self.bump_geometry_revision();
    }

    /// Opens `InspectorPanel::ExportModal` populated with real scene face/triangle counts.
    pub fn open_export_modal(&mut self) {
        let tri_count: usize = self
            .scene
            .bodies
            .values()
            .filter(|b| b.visible)
            .map(|b| b.mesh.welded_triangles.len())
            .sum();
        let face_count = count_scene_faces(&self.scene);
        self.inspector = InspectorPanel::ExportModal {
            active_format: "STEP AP242".to_string(),
            unit: self.unit_label.clone(),
            lod_fine: true,
            tri_count,
            face_count,
            est_bytes: (tri_count * 50 + face_count * 512).max(2048),
        };
    }

    /// Writes the active export format to `path` on disk and reports exact written bytes.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if serialization or filesystem write fails.
    pub fn export_to_disk(&mut self, path: &Path) -> Result<usize, AppError> {
        let (fmt, unit) = match &self.inspector {
            InspectorPanel::ExportModal {
                active_format,
                unit,
                ..
            } => (active_format.clone(), unit.clone()),
            _ => ("STEP AP242".to_string(), self.unit_label.clone()),
        };
        let bytes = export_scene_to_disk(&self.scene, &fmt, &unit, path)?;
        self.inspector = InspectorPanel::Hidden;
        self.toast = Some((
            false,
            format!("Exported {fmt} ({bytes} B) -> {}", path.display()),
        ));
        Ok(bytes)
    }

    /// Opens or imports a `.calibr`, `.step`, `.stl`, `.3mf`, `.obj`, `.glb`, or `.dxf` file from disk.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if reading or parsing fails.
    pub fn open_file(&mut self, path: &Path) -> Result<(), AppError> {
        let res = import_file_from_disk(path)?;
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("imported")
            .to_string();

        match res {
            ImportedFileResult::CalibrDoc { doc, bodies } => {
                self.history = CommandHistory::new(doc, 128);
                self.history.file_path = Some(path.to_path_buf());
                self.doc_title = file_name.clone();
                self.params = self.history.extract_param_rows();
                if !bodies.is_empty() {
                    self.replace_scene_bodies(bodies)?;
                }
                self.toast = Some((false, format!("Opened {file_name}")));
            }
            ImportedFileResult::Step { report, bodies } => {
                self.doc_title = file_name.clone();
                self.replace_scene_bodies(bodies)?;
                self.inspector = InspectorPanel::HealReport(report);
                self.toast = Some((false, format!("Imported STEP: {file_name}")));
            }
            ImportedFileResult::Meshes(bodies) => {
                self.doc_title = file_name.clone();
                self.replace_scene_bodies(bodies)?;
                self.toast = Some((false, format!("Imported {file_name}")));
            }
        }
        self.file_prompt = None;
        self.hovered_file = None;
        Ok(())
    }

    fn replace_scene_bodies(
        &mut self,
        bodies: Vec<(BodyId, String, cadr::brep::TessellatedMesh)>,
    ) -> Result<(), AppError> {
        self.scene.bodies.clear();
        self.bodies.clear();
        for (idx, (bid, name, mesh)) in bodies.into_iter().enumerate() {
            let mat = default_material_for_index(idx);
            self.scene.add_mesh(bid, name.clone(), mesh, mat, false)?;
            self.bodies.push(BodyTreeRow {
                id: bid.0,
                label: name,
                is_open_surface: false,
                visible: true,
                color_hex: [
                    (mat.base_rgb[0] * 255.0) as u8,
                    (mat.base_rgb[1] * 255.0) as u8,
                    (mat.base_rgb[2] * 255.0) as u8,
                ],
            });
        }
        let _ = self.fit_all();
        self.bump_geometry_revision();
        Ok(())
    }

    /// Saves the canonical `.calibr` CST document to `path`, clearing the dirty flag.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::StdIo`] if writing to disk fails.
    pub fn save_document(&mut self, path: &Path) -> Result<usize, AppError> {
        self.ensure_history_seeded();
        let src = self.history.doc.to_text();
        std::fs::write(path, src.as_bytes())?;
        self.history.mark_saved(Some(path.to_path_buf()));
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            self.doc_title = name.to_string();
        }
        self.file_prompt = None;
        self.dirty_close_prompt = false;
        self.toast = Some((false, format!("Saved {} ({} B)", path.display(), src.len())));
        Ok(src.len())
    }

    /// Checks `store` for uncommitted WAL crash-recovery patches matching the active document.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if reading the WAL fails.
    pub fn check_wal_recovery(&mut self, store: &ModelStore) -> Result<usize, AppError> {
        self.history.check_wal_recovery(store)
    }

    /// Applies all pending WAL crash-recovery patches to the active document.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if applying a recovered patch fails.
    pub fn apply_wal_recovery(&mut self) -> Result<usize, AppError> {
        let n = self.history.apply_wal_recovery()?;
        self.sync_params_from_history();
        self.bump_geometry_revision();
        self.toast = Some((false, format!("Recovered {n} uncommitted WAL edits")));
        Ok(n)
    }

    /// Discards pending WAL crash-recovery patches.
    pub fn discard_wal_recovery(&mut self) {
        self.history.discard_wal_recovery();
        self.toast = Some((false, "Discarded WAL recovery patches".to_string()));
    }

    /// Replaces the active `CstDocument` in `self.history` (used for tests and file loading).
    pub fn set_cst_document(&mut self, doc: CstDocument) {
        self.history = CommandHistory::new(doc, 128);
        self.sync_params_from_history();
        self.bump_geometry_revision();
    }
}

/// Default deterministic command list shown in the `Ctrl+K` command palette.
#[must_use]
pub fn default_palette_items() -> Vec<CommandPaletteItem> {
    vec![
        (
            "Extrude Boss".to_string(),
            "E".to_string(),
            CadIcon::Extrude,
        ),
        (
            "Cut Extrude".to_string(),
            "Shift+E".to_string(),
            CadIcon::CutExtrude,
        ),
        ("Fillet Edges".to_string(), "F".to_string(), CadIcon::Fillet),
        (
            "Chamfer Edges".to_string(),
            "C".to_string(),
            CadIcon::Chamfer,
        ),
        (
            "Measure Distance".to_string(),
            "M".to_string(),
            CadIcon::Measure,
        ),
        (
            "Section Plane".to_string(),
            "X".to_string(),
            CadIcon::Section,
        ),
        ("Toggle Zen Mode".to_string(), "Z".to_string(), CadIcon::Zen),
        (
            "Export STEP / Mesh".to_string(),
            "Ctrl+Shift+E".to_string(),
            CadIcon::Export,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use cadr::brep::{
        BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
        TessellationLod, extrude_profile,
    };
    use calibr::view::DisplayMaterial;

    use super::*;

    fn sample_box_state() -> Result<StudioState, AppError> {
        let mut state = StudioState::default();
        let outer = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [40.0, 0.0],
            },
            ProfileSegment2d::Line {
                start: [40.0, 0.0],
                end: [40.0, 30.0],
            },
            ProfileSegment2d::Line {
                start: [40.0, 30.0],
                end: [0.0, 30.0],
            },
            ProfileSegment2d::Line {
                start: [0.0, 30.0],
                end: [0.0, 0.0],
            },
        ])?;
        let profile = Profile2d::xy(outer, Vec::new())?;
        let mut model = BrepModel::new();
        let (solid, _) = extrude_profile(
            &mut model,
            &profile,
            ExtrudeConfig::new(15.0, false, OriginFeature::new(1, 0)),
        )?;
        state.scene.add_solid(
            BodyId(1),
            "Block",
            &model,
            solid,
            TessellationLod::Fine,
            DisplayMaterial::aluminum(),
        )?;
        state.fit_all()?;
        Ok(state)
    }

    #[test]
    fn orbit_by_performs_zero_mesh_rebuilds() -> Result<(), AppError> {
        let mut state = sample_box_state()?;
        let initial_eye = state.scene.camera.eye;
        let before_mesh = state
            .scene
            .bodies
            .get(&BodyId(1))
            .ok_or_else(|| AppError::Render("missing body".to_string()))?
            .render_mesh
            .clone();

        for _ in 0..10 {
            state.orbit_by(12.0, -5.0);
        }

        assert_ne!(state.scene.camera.eye, initial_eye);
        assert_eq!(state.mesh_rebuild_count(), 0);
        let after_mesh = state
            .scene
            .bodies
            .get(&BodyId(1))
            .ok_or_else(|| AppError::Render("missing body".to_string()))?
            .render_mesh
            .clone();
        assert_eq!(before_mesh, after_mesh);
        Ok(())
    }

    #[test]
    fn cached_bvh_performs_zero_rebuilds_across_repeated_picks() -> Result<(), AppError> {
        let mut state = sample_box_state()?;
        assert_eq!(state.bvh_build_count(), 0);

        state.pick_at(600.0, 400.0);
        assert_eq!(state.bvh_build_count(), 1);

        for i in 0..8 {
            state.hover_at(580.0 + f64::from(i) * 5.0, 390.0 + f64::from(i) * 3.0);
            state.pick_at(580.0 + f64::from(i) * 5.0, 390.0 + f64::from(i) * 3.0);
        }
        assert_eq!(state.bvh_build_count(), 1);

        state.bump_geometry_revision();
        state.pick_at(600.0, 400.0);
        assert_eq!(state.bvh_build_count(), 2);
        Ok(())
    }

    #[test]
    fn undo_redo_mutates_and_restores_cst_document_state() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let initial_src = state.history.doc.to_text();
        assert!(!state.history.can_undo());
        assert!(!state.history.can_redo());

        state.apply_param_edit("width", "120 mm")?;
        let edited_src = state.history.doc.to_text();
        assert_ne!(edited_src, initial_src);
        assert!(edited_src.contains("120 mm"));
        assert!(state.history.can_undo());
        assert!(state.is_dirty());

        assert!(state.undo()?);
        assert_eq!(state.history.doc.to_text(), initial_src);
        assert!(state.history.can_redo());

        assert!(state.redo()?);
        assert_eq!(state.history.doc.to_text(), edited_src);
        Ok(())
    }
}
