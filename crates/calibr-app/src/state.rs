//! Declarative Studio workbench state driving layout, inspectors, overlays, and 3D scene composition.

use std::sync::Arc;

use calibr::model::LifecycleState;
use calibr::sketch::{IconCullConfig, Sketch2d};
use calibr::step::StepImportReport;
use calibr::view::{
    CadScene, MeasurePrecision, MeasureResult, NavPreset, OverlayScene, PickEntity, ProjectionMode,
    SceneBvh, ShadingMode, StandardView, ThemeMode,
};
use serde::{Deserialize, Serialize};

use crate::components::icons::CadIcon;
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
    /// Last reported physical viewport pixel dimensions `(width, height)`.
    pub viewport_size: (u32, u32),
    /// Real measured duration of the most recent viewport render in milliseconds.
    pub last_render_ms: Option<f64>,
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
            viewport_size: (1196, 798),
            last_render_ms: None,
        }
    }
}

impl StudioState {
    /// Bumps the monotonic viewport scene revision so the custom widget repaints.
    pub fn bump_scene_revision(&mut self) {
        self.scene_revision = self.scene_revision.saturating_add(1);
    }

    /// Updates cached viewport pixel dimensions.
    pub fn set_viewport_size(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.viewport_size = (width, height);
        }
    }

    /// Orbits the active 3D camera by pixel deltas `(dx, dy)` and refreshes render meshes.
    pub fn orbit_by(&mut self, dx: f64, dy: f64) {
        let scale = 0.008;
        self.scene.camera.orbit(-dx * scale, -dy * scale);
        self.scene.rebuild_render_meshes(self.scene.camera.eye);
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

    /// Fits all visible bodies into the active viewport.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::View`] if camera fitting fails.
    pub fn fit_all(&mut self) -> Result<(), AppError> {
        let aspect =
            f64::from(self.viewport_size.0.max(1)) / f64::from(self.viewport_size.1.max(1));
        self.scene.fit_all(aspect)?;
        self.scene.rebuild_render_meshes(self.scene.camera.eye);
        self.bump_scene_revision();
        Ok(())
    }

    /// Snaps the camera to a standard orthogonal or isometric view.
    pub fn snap_view(&mut self, view: StandardView) {
        let bbox = self.scene.bounding_box();
        self.scene.camera.snap_view(view, bbox);
        self.scene.rebuild_render_meshes(self.scene.camera.eye);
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

    /// Dismisses transient overlays (command palette, dropdowns, modals, active tool).
    pub fn dismiss_overlays(&mut self) {
        self.command_palette = None;
        self.active_mode_pill_open = false;
        self.nav_menu_open = false;
        self.tooltip = None;
        self.cascade_dialog = None;
        self.toast = None;
        if matches!(self.inspector, InspectorPanel::ExportModal { .. }) {
            self.inspector = InspectorPanel::Hidden;
        }
    }

    /// Performs exact SAH BVH ray picking at viewport pixel `(px, py)` and updates selection state.
    pub fn pick_at(&mut self, px: f64, py: f64) {
        let w = f64::from(self.viewport_size.0.max(1));
        let h = f64::from(self.viewport_size.1.max(1));
        let ndc_x = (px / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (py / h) * 2.0;
        let aspect = w / h;
        let (origin, dir) = self.scene.camera.screen_ray(ndc_x, ndc_y, aspect);
        let bvh = SceneBvh::build(&self.scene);
        self.scene.selection.selected_bodies.clear();
        self.scene.selection.selected_faces.clear();
        self.scene.selection.selected_edges.clear();
        let hits = bvh.pick_ray(origin, dir, 1.5, 2.0);
        if let Some(hit) = hits.first() {
            match hit.entity {
                PickEntity::Face(face_id) => {
                    self.scene
                        .selection
                        .selected_faces
                        .insert((hit.body_id, face_id));
                    self.selection_label = format!("Face {face_id:?} (Body {})", hit.body_id.0);
                }
                PickEntity::Edge(edge_id) => {
                    self.scene
                        .selection
                        .selected_edges
                        .insert((hit.body_id, edge_id));
                    self.selection_label = format!("Edge {edge_id:?} (Body {})", hit.body_id.0);
                }
                PickEntity::Vertex(vertex_id) => {
                    self.scene.selection.selected_bodies.insert(hit.body_id);
                    self.selection_label = format!("Vertex {vertex_id:?} (Body {})", hit.body_id.0);
                }
            }
        } else {
            self.selection_label = "0 selected".to_string();
        }
        self.bump_scene_revision();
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
