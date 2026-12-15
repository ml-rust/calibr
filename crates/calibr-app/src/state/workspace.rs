//! Workspace modes, profiles, layout metrics, inspector panels, and drag/prompt state.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cadr::brep::{BrepModel, EvolutionHistory, SolidId, TessellatedMesh};
use cadr::mesh::HalfEdgeMesh;
use calibr::assembly::{BomKind, BomTable, InterferenceReport, KinematicJoint, MateSpec, Se3};
use calibr::draw::{DrawingSheet, PartMetadata as DrawPartMetadata, ProjectionStandard, SheetSize};
use calibr::features::{KernelSolid, PartEvaluation};
use calibr::model::{BodyId, ConfigId, ContentHash, CstDocument, LifecycleState};
use calibr::sim::MoldToolingReport;
use calibr::sketch::{IconCullConfig, Sketch2d};
use calibr::step::StepImportReport;
use calibr::view::{
    CadScene, DrawingSheetRender, GpuOverlayLine3d, MeasurePrecision, MeasureResult, NavPreset,
};
use serde::{Deserialize, Serialize};

use super::{ExplodeStepEntry, SimCollectorTarget, SimSetupState, StudioState, ToolSetupState};
use crate::components::icons::CadIcon;
use crate::document::CommandHistory;
use crate::settings::PopupGeometry;

/// Top-bar Row 1 height in logical pixels.
pub const TOP_BAR_ROW1_PX: u32 = 48;

/// Tool-strip Row 2 height in logical pixels.
pub const TOOL_STRIP_ROW2_PX: u32 = 64;

/// Left vertical workspace rail width in logical pixels when visible.
pub const WORKSPACE_RAIL_WIDTH_PX: u32 = 64;

/// Left sidebar dock width in logical pixels when open.
pub const LEFT_DOCK_WIDTH_PX: u32 = 320;

/// Contextual right inspector dock width in logical pixels when active.
pub const RIGHT_INSPECTOR_WIDTH_PX: u32 = 384;

/// Bottom status strip height in logical pixels when visible.
pub const STATUS_BAR_HEIGHT_PX: u32 = 28;

/// Conditional lower panel height in logical pixels when expanded.
#[allow(dead_code)]
pub const LOWER_PANEL_HEIGHT_PX: u32 = 168;

/// Viewport width threshold below which competing side docks collapse to a single active dock.
#[allow(dead_code)]
pub const SINGLE_DOCK_BREAKPOINT_PX: u32 = 1024;

/// Minimum user-resized width of the left Browser dock in logical pixels.
pub const LEFT_DOCK_MIN_PX: u32 = 240;

/// Maximum user-resized width of the left Browser dock in logical pixels.
pub const LEFT_DOCK_MAX_PX: u32 = 480;

/// Minimum user-resized width of the right Inspector dock in logical pixels.
pub const RIGHT_INSPECTOR_MIN_PX: u32 = 300;

/// Maximum user-resized width of the right Inspector dock in logical pixels.
pub const RIGHT_INSPECTOR_MAX_PX: u32 = 520;

/// Minimum central viewport width preserved before open docks shrink proportionally.
pub const MIN_VIEWPORT_WIDTH_PX: u32 = 480;

/// Active dock edge being drag-resized by the pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DockResizeTarget {
    /// Left Model/Workbench Browser dock divider.
    LeftBrowser,
    /// Right contextual Inspector dock divider.
    RightInspector,
}

/// Top-level modeling workspace tabs shown in Row 1 of the Studio top bar.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum WorkspaceMode {
    /// Parametric 3D B-Rep modeling, booleans, patterns, and direct face editing.
    #[default]
    Part,
    /// Open NURBS surface modeling, trimming, extending, knitting, and thickening.
    Surface,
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
    /// CNC CAM toolpath generation, dexel stock removal verification, and G-code post-processing.
    Cam,
    /// Multi-body rigid-body dynamics simulation and kinematic motion playback.
    Motion,
    /// Diagnostics, multi-plane sections, measurement, and STEP/Diff inspection.
    Inspect,
    /// Physically based Render Studio with procedural HDRI, lens DOF, and progressive path tracing.
    Render,
}

impl WorkspaceMode {
    /// All 11 workspace variants in legacy compatibility order.
    pub const ALL: [Self; 11] = [
        Self::Part,
        Self::Surface,
        Self::Sketch,
        Self::Assembly,
        Self::Drawing,
        Self::SheetMetal,
        Self::Sim,
        Self::Cam,
        Self::Motion,
        Self::Inspect,
        Self::Render,
    ];

    /// Top-level workbenches exposed in the workspace switcher (`Sketch` is contextual modal).
    pub const SWITCHER: [Self; 10] = [
        Self::Part,
        Self::Surface,
        Self::Assembly,
        Self::Drawing,
        Self::SheetMetal,
        Self::Sim,
        Self::Cam,
        Self::Motion,
        Self::Inspect,
        Self::Render,
    ];

    /// Grouped workbenches displayed in the left vertical `WorkspaceRail`.
    pub const RAIL_GROUPS: [&'static [Self]; 4] = [
        &[Self::Part, Self::Surface, Self::SheetMetal, Self::Assembly],
        &[Self::Sim, Self::Motion, Self::Inspect],
        &[Self::Cam, Self::Drawing],
        &[Self::Render],
    ];

    /// Stable switcher value slug (`"part"`, `"surface"`, `"assembly"`, ...).
    #[must_use]
    pub const fn switcher_slug(self) -> &'static str {
        match self {
            Self::Part => "part",
            Self::Surface => "surface",
            Self::Sketch => "sketch",
            Self::Assembly => "assembly",
            Self::Drawing => "drawing",
            Self::SheetMetal => "sheetmetal",
            Self::Sim => "sim",
            Self::Cam => "cam",
            Self::Motion => "motion",
            Self::Inspect => "inspect",
            Self::Render => "render",
        }
    }

    /// Short segmented-tab label displayed beside the workspace vector icon.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Part => "Part",
            Self::Surface => "Surface",
            Self::Sketch => "Sketch",
            Self::Assembly => "Assembly",
            Self::Drawing => "Drawing",
            Self::SheetMetal => "SheetMetal",
            Self::Sim => "Sim",
            Self::Cam => "CAM",
            Self::Motion => "Motion",
            Self::Inspect => "Inspect",
            Self::Render => "Render",
        }
    }

    /// Compact label displayed beneath each icon in the left vertical `WorkspaceRail`.
    #[must_use]
    pub const fn rail_label(self) -> &'static str {
        match self {
            Self::Part => "Model",
            Self::Surface => "Surface",
            Self::Sketch => "Sketch",
            Self::Assembly => "Assembly",
            Self::Drawing => "Drawing",
            Self::SheetMetal => "Sheet",
            Self::Sim => "Sim",
            Self::Cam => "Mfg",
            Self::Motion => "Motion",
            Self::Inspect => "Inspect",
            Self::Render => "Render",
        }
    }

    /// Vector icon paired with this workspace mode.
    #[must_use]
    pub const fn icon(self) -> CadIcon {
        match self {
            Self::Part => CadIcon::Part,
            Self::Surface => CadIcon::Surface,
            Self::Sketch => CadIcon::Sketch,
            Self::Assembly => CadIcon::Assembly,
            Self::Drawing => CadIcon::Drawing,
            Self::SheetMetal => CadIcon::SheetMetal,
            Self::Sim => CadIcon::Sim,
            Self::Cam => CadIcon::Manufacturing,
            Self::Motion => CadIcon::Motion,
            Self::Inspect => CadIcon::Inspect,
            Self::Render => CadIcon::Render,
        }
    }

    /// Maps keyboard shortcut digits `1..=9` to workspace modes.
    #[must_use]
    pub const fn from_digit(digit: u8) -> Option<Self> {
        match digit {
            1 => Some(Self::Part),
            2 => Some(Self::Surface),
            3 => Some(Self::Sketch),
            4 => Some(Self::Assembly),
            5 => Some(Self::Drawing),
            6 => Some(Self::SheetMetal),
            7 => Some(Self::Sim),
            8 => Some(Self::Inspect),
            9 => Some(Self::Render),
            _ => None,
        }
    }
}

/// High-level workflow profile that filters toolbars, default navigation, and command ranking.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum WorkspaceProfile {
    /// Full parametric mechanical CAD workbench (default).
    #[default]
    Mcad,
    /// Plasticity-style direct solid and face modeling with right-drag navigation and single-key shortcuts.
    Direct,
    /// Direct solid/hole primitive assembly for fast maker modeling.
    Maker,
    /// Planar 2D drafting with command bar, OSNAP, Ortho, and paper-space sheets.
    Drafting2d,
    /// Structural simulation, meshing, fixtures, loads, and CAM preparation.
    SimCam,
    /// Visual inspection, zebra/curvature analysis, sectioning, and presentation.
    Viz,
}

impl WorkspaceProfile {
    /// All 6 workspace profiles in canonical selector order.
    pub const ALL: [Self; 6] = [
        Self::Mcad,
        Self::Direct,
        Self::Maker,
        Self::Drafting2d,
        Self::SimCam,
        Self::Viz,
    ];

    /// Compact display label shown in the top-bar profile selector pill.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Mcad => "MCAD",
            Self::Direct => "Direct",
            Self::Maker => "Maker",
            Self::Drafting2d => "Drafting 2D",
            Self::SimCam => "Sim/CAM",
            Self::Viz => "Viz",
        }
    }

    /// Returns the next profile in cyclic selector order.
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Mcad => Self::Direct,
            Self::Direct => Self::Maker,
            Self::Maker => Self::Drafting2d,
            Self::Drafting2d => Self::SimCam,
            Self::SimCam => Self::Viz,
            Self::Viz => Self::Mcad,
        }
    }

    /// Returns the default viewport [`NavPreset`](calibr::view::NavPreset) paired with this profile.
    #[must_use]
    pub const fn default_nav_preset(self) -> NavPreset {
        match self {
            Self::Mcad => NavPreset::Calibr,
            Self::Direct | Self::Maker => NavPreset::RightDrag,
            Self::Drafting2d => NavPreset::ShiftMiddleOrbit,
            Self::SimCam => NavPreset::ClassicCad,
            Self::Viz => NavPreset::AltLeftOrbit,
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
    /// Combined top chrome height in pixels (`row1 + row2` when ribbon visible).
    pub top_bar_px: u32,
    /// Left chrome width in pixels (`WorkspaceRail` + optional `Sidebar`; `0` in Zen).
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

/// Scales a baseline `100%` logical-pixel chrome dimension by `ui_zoom_percent`.
#[must_use]
pub(crate) fn scale_chrome_px(px: u32, ui_zoom_percent: u16) -> u32 {
    let normalized = crate::settings::normalize_ui_zoom_percent(ui_zoom_percent);
    if normalized == 100 {
        px
    } else {
        ((f64::from(px) * f64::from(normalized)) / 100.0)
            .round()
            .max(1.0) as u32
    }
}

/// Returns `true` when `window_w` is below [`SINGLE_DOCK_BREAKPOINT_PX`] (`< 1024 px`),
/// matching the `@media (max-width: 1023px)` single-dock collapse rule in `layout.css`.
#[must_use]
#[allow(dead_code)]
pub const fn is_single_dock_viewport(window_w: u32) -> bool {
    window_w > 0 && window_w < SINGLE_DOCK_BREAKPOINT_PX
}

/// Returns `(rail_px, browser_px, inspector_px)` matching `layout.css` breakpoints for `window_w`.
#[must_use]
pub const fn responsive_dock_widths(window_w: u32) -> (u32, u32, u32) {
    if window_w >= 1600 {
        (
            WORKSPACE_RAIL_WIDTH_PX,
            LEFT_DOCK_WIDTH_PX,
            RIGHT_INSPECTOR_WIDTH_PX,
        )
    } else if window_w >= 1280 {
        (56, 264, 320)
    } else if window_w >= 1024 {
        (48, 240, 300)
    } else {
        (48, 240, 240)
    }
}

/// Computes deterministic CSS-matching [`LayoutMetrics`] for `state` at `width x height`.
#[must_use]
pub fn compute_layout(state: &StudioState, width: u32, height: u32) -> LayoutMetrics {
    let row1_px = scale_chrome_px(TOP_BAR_ROW1_PX, state.ui_zoom_percent);
    let row2_px = if state.zen_mode || state.workspace == WorkspaceMode::Sim {
        0
    } else {
        scale_chrome_px(TOOL_STRIP_ROW2_PX, state.ui_zoom_percent)
    };
    let top_bar_px = row1_px + row2_px;
    let bottom_bar_px = if state.zen_mode {
        0
    } else {
        scale_chrome_px(STATUS_BAR_HEIGHT_PX, state.ui_zoom_percent)
    };
    let (rail_base_px, browser_base_px, inspector_base_px) = responsive_dock_widths(width);
    let rail_px = if state.zen_mode {
        0
    } else {
        scale_chrome_px(rail_base_px, state.ui_zoom_percent)
    };
    let browser_target_px = state
        .left_dock_width_px
        .unwrap_or(browser_base_px)
        .clamp(LEFT_DOCK_MIN_PX, LEFT_DOCK_MAX_PX);
    let inspector_target_px = state
        .right_inspector_width_px
        .unwrap_or(inspector_base_px)
        .clamp(RIGHT_INSPECTOR_MIN_PX, RIGHT_INSPECTOR_MAX_PX);
    let mut sidebar_px = if state.zen_mode || !state.left_dock_open {
        0
    } else {
        scale_chrome_px(browser_target_px, state.ui_zoom_percent)
    };
    let mut right_inspector_px = if state.zen_mode || !state.has_docked_inspector() {
        0
    } else {
        scale_chrome_px(inspector_target_px, state.ui_zoom_percent)
    };

    if width > 0 {
        let dock_sum = sidebar_px.saturating_add(right_inspector_px);
        let max_dock_sum = width
            .saturating_sub(rail_px)
            .saturating_sub(MIN_VIEWPORT_WIDTH_PX);
        if dock_sum > 0 && dock_sum > max_dock_sum {
            let shrunk_sidebar = ((u64::from(sidebar_px) * u64::from(max_dock_sum))
                + u64::from(dock_sum / 2))
                / u64::from(dock_sum);
            sidebar_px = (shrunk_sidebar as u32).min(max_dock_sum);
            if right_inspector_px > 0 {
                right_inspector_px = max_dock_sum.saturating_sub(sidebar_px);
            }
        }
    }
    let left_dock_px = rail_px + sidebar_px;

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

/// Kind of 3D parametric feature configured inside [`InspectorPanel::FeatureBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FeatureBuilderKind {
    /// Linear boss extrusion from an active sketch profile or starter parametric block.
    Extrude,
    /// Subtractive linear cut extrusion from an active sketch profile or target body pocket.
    Cut,
    /// Parametric solid revolution around an axis.
    Revolve,
    /// Parametric drilled or through-all hole feature.
    Hole,
    /// Rolling-ball edge fillet (`edges = "sharp"` by default).
    Fillet,
    /// Edge chamfer (`edges = "sharp"` by default).
    Chamfer,
    /// Thin-wall solid shelling operation.
    Shell,
    /// Planar side-face draft taper operation.
    Draft,
}

impl FeatureBuilderKind {
    /// Returns the inspector header title for this feature builder kind.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Extrude => "Extrude Boss",
            Self::Cut => "Cut Extrude",
            Self::Revolve => "Revolve",
            Self::Hole => "Hole",
            Self::Fillet => "Fillet",
            Self::Chamfer => "Chamfer",
            Self::Shell => "Shell",
            Self::Draft => "Draft",
        }
    }

    /// Returns the primary toolbar [`CadIcon`] associated with this feature builder kind.
    #[must_use]
    pub const fn icon(self) -> CadIcon {
        match self {
            Self::Extrude => CadIcon::Extrude,
            Self::Cut => CadIcon::CutExtrude,
            Self::Revolve => CadIcon::Revolve,
            Self::Hole => CadIcon::Hole,
            Self::Fillet => CadIcon::Fillet,
            Self::Chamfer => CadIcon::Chamfer,
            Self::Shell => CadIcon::Shell,
            Self::Draft => CadIcon::MoveFace,
        }
    }
}

/// Active Class B B-Rep selection collector in `FeatureBuilder` or `ToolSetup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PartCollectorTarget {
    /// Target planar face (`UpToFace`, `OffsetFromSurface`, `Hole` entry face, `Draft` neutral face).
    BuilderFace,
    /// Multi-face open collector (`Shell` open faces).
    BuilderFaces,
    /// Target B-Rep vertex or 3D entry point (`UpToVertex`, `Hole` entry point).
    BuilderPoint,
    /// Target B-Rep edge(s) (`Fillet`, `Chamfer`).
    BuilderEdges,
    /// Reference edge/cylinder axis in `FeatureBuilder` (`Revolve` axis, `Draft` pull direction).
    BuilderAxis,
    /// Target B-Rep body (`Extrude`/`Cut` merge target, `ToolSetup` source/target body).
    TargetBody,
    /// Primary linear direction or rotation axis picked from a B-Rep edge or cylindrical face.
    ToolAxis,
    /// Secondary linear direction picked from a B-Rep edge or planar face normal.
    ToolAxis2,
    /// Symmetry plane picked from a planar B-Rep face (`Mirror`).
    ToolPlane,
    /// Entry face collector in `ToolSetupKind::Hole` or `SurfaceExtend`/`SurfaceOffset`.
    ToolFace,
    /// Second face collector (e.g. tool surface in `ToolSetupKind::SurfaceTrim`).
    ToolFace2,
    /// Multi-edge collector in `ToolSetup` (`SurfaceLoft`, `SurfaceBoundaryFill`).
    ToolEdges,
    /// Primary single-edge collector in `ToolSetup` (`SurfaceSweep` profile, Sheet Metal flange/hem/jog edge).
    ToolEdge,
    /// Secondary single-edge collector in `ToolSetup` (`SurfaceSweep` rail).
    ToolEdge2,
    /// Secondary body collector in `ToolSetup` (`SurfaceTrim` tool body).
    ToolBody2,
    /// First face/edge/axis collector in `ToolSetupKind::AssemblyMate`.
    MateFrameA,
    /// Second face/edge/axis collector in `ToolSetupKind::AssemblyMate`.
    MateFrameB,
}

/// Non-CST assembly component imported from `.calibr`/`.step` or generated via `calibr_assembly::hardware`.
#[derive(Debug, Clone)]
pub struct AssemblyComponentRecord {
    /// Owning scene/assembly body identifier.
    pub body_id: BodyId,
    /// Component display name.
    pub name: String,
    /// Local-space manifold B-Rep solid.
    pub solid: KernelSolid,
    /// PTN evolution history for face/edge anchor resolution.
    pub history: Vec<EvolutionHistory>,
    /// Engineering part number key used in eBOM / mBOM tables.
    pub part_number: String,
    /// Engineering material designation.
    pub material: String,
    /// Material density in `kg/m^3`.
    pub density_kg_m3: f64,
    /// `true` when this component is standard fastening hardware.
    pub is_fastener: bool,
    /// `true` for purchased COTS hardware; `false` for manufactured parts.
    pub is_buy_cots: bool,
    /// Optional vendor catalog SKU.
    pub vendor_sku: Option<String>,
}

/// Per-sheet 2D engineering drawing configuration backing each tab in `paper_sheets`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrawingSheetConfig {
    /// Sheet tab name (for example `"Sheet 1"`).
    pub name: String,
    /// Physical paper sheet size (`A4`, `A3`, `A2`, `A1`).
    pub size: SheetSize,
    /// Projection convention (`AsmeThirdAngle` or `IsoFirstAngle`).
    pub projection_standard: ProjectionStandard,
    /// Primary drawing scale (`1.0` = `1:1`, `0.5` = `1:2`, `2.0` = `2:1`).
    pub scale: f64,
    /// Includes section view (`SECTION A-A`) with cross-hatching when `true`.
    pub include_section: bool,
    /// Includes associative engineering dimensions when `true`.
    pub include_dims: bool,
    /// Displays the ISO title block when `true`.
    pub show_title_block: bool,
    /// Editable title-block engineering metadata.
    pub title_block: DrawPartMetadata,
    /// Revision code displayed in the title block.
    pub revision: String,
    /// Cached `calibr_draw::DrawingSheet` for vector export (`SVG`, `DXF`, `PDF/A-2b`).
    #[serde(skip)]
    pub resolved_sheet: Option<DrawingSheet>,
    /// Cached viewport render sheet for independent multi-sheet tab switching.
    #[serde(skip)]
    pub cached_render: Option<DrawingSheetRender>,
}

impl DrawingSheetConfig {
    /// Creates a default `DrawingSheetConfig` named `name`.
    #[must_use]
    pub fn with_name(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            size: SheetSize::A3,
            projection_standard: ProjectionStandard::AsmeThirdAngle,
            scale: 1.0,
            include_section: false,
            include_dims: true,
            show_title_block: true,
            title_block: DrawPartMetadata::default(),
            revision: "A".to_string(),
            resolved_sheet: None,
            cached_render: None,
        }
    }

    /// Clears cached resolved vector and viewport sheets after geometry or title-block edits.
    pub fn invalidate_cache(&mut self) {
        self.resolved_sheet = None;
        self.cached_render = None;
    }

    /// Formats the canonical scale ratio label (`1:1`, `1:2`, `2:1`, etc.).
    #[must_use]
    pub fn format_scale_label(scale: f64) -> String {
        if !scale.is_finite() || scale <= 0.0 {
            return "1:1".to_string();
        }
        if (scale - 1.0).abs() < 1e-4 {
            "1:1".to_string()
        } else if scale >= 1.0 {
            if (scale - scale.round()).abs() < 1e-3 {
                format!("{}:1", scale.round() as u32)
            } else {
                format!("{scale:.2}:1")
            }
        } else {
            let inv = 1.0 / scale;
            if (inv - inv.round()).abs() < 1e-3 {
                format!("1:{}", inv.round() as u32)
            } else {
                format!("1:{inv:.2}")
            }
        }
    }

    /// Returns the sheet size label (`"A4"`, `"A3"`, `"A2"`, `"A1"`, `"A0"`, etc.).
    #[must_use]
    pub const fn size_label(&self) -> &'static str {
        match self.size {
            SheetSize::A4 => "A4",
            SheetSize::A3 => "A3",
            SheetSize::A2 => "A2",
            SheetSize::A1 => "A1",
            SheetSize::A0 => "A0",
            SheetSize::AnsiA => "ANSI A",
            SheetSize::AnsiB => "ANSI B",
            SheetSize::AnsiC => "ANSI C",
            SheetSize::AnsiD => "ANSI D",
        }
    }
}

/// Interactive right-inspector state for configuring and applying a new 3D parametric feature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureBuilderState {
    /// Feature family being configured.
    pub kind: FeatureBuilderKind,
    /// Primary numeric/expression input text (depth, radius, distance, diameter, thickness, or angle).
    pub primary_value: String,
    /// Optional secondary numeric/expression input text (starter width, hole depth, chamfer D2, or revolve radius).
    pub secondary_value: String,
    /// Optional tertiary numeric/expression input text (starter length or revolve height).
    pub tertiary_value: String,
    /// Symmetric toggle for `Extrude`/`Cut`/`Revolve` or through-all toggle for `Hole`.
    pub symmetric: bool,
    /// Boolean merge toggle for `Extrude` when an existing solid body is present.
    pub merge: bool,
    /// Edge selection mode for `Fillet`/`Chamfer` (`"sharp"`, `"selected"`, or `"all"`).
    pub edge_mode: String,
    /// Live target summary displayed inside the Feature Builder card.
    pub target_summary: String,
    /// Explicit target body ID chosen via Body collector (`None` uses active body).
    pub target_body_id: Option<u64>,
    /// Termination end condition (`"Blind"`, `"Through All"`, `"Up to Next"`, `"Up to Face"`, `"Up to Vertex"`, `"Offset from Surface"`).
    pub end_condition: String,
    /// Picked B-Rep face anchor or `near:[...]` selector for `UpToFace`, `OffsetFromSurface`, `Hole`, or `Draft` neutral face.
    pub target_face_anchor: Option<String>,
    /// Human-readable label for `target_face_anchor`.
    pub target_face_label: String,
    /// Multi-face collector entries `(selector_str, display_label)` for `Shell` open faces and `Draft` target faces.
    pub target_faces: Vec<(String, String)>,
    /// Picked B-Rep vertex or 3D point `[x, y, z]` in mm for `UpToVertex` or `Hole` entry point.
    pub target_vertex_point: Option<[f64; 3]>,
    /// Human-readable label for `target_vertex_point`.
    pub target_vertex_label: String,
    /// Multi-edge collector entries `(anchor_str, display_label)` for `Fillet`/`Chamfer`.
    pub target_edges: Vec<(String, String)>,
    /// Picked B-Rep edge/cylinder axis `(origin_mm, dir, label)` for `Extrude`/`Revolve`/`Draft` direction.
    pub axis_ref: Option<([f64; 3], [f64; 3], String)>,
    /// `UnitExprInput` text for `OffsetFromSurface` offset in mm.
    pub offset_from_surface_mm: String,
    /// `UnitExprInput` text for `Extrude`/`Cut` draft taper angle in deg.
    pub draft_angle_deg: String,
    /// Thin-wall feature toggle for `Extrude`/`Cut`/`Revolve`.
    pub thin_feature: bool,
    /// `UnitExprInput` text for thin-wall thickness in mm.
    pub thin_wall_mm: String,
    /// Direction 2 extrusion toggle for `Extrude`/`Cut`.
    pub direction2_enabled: bool,
    /// Direction 2 extrusion depth expression in mm.
    pub direction2_distance: String,
    /// Tangent-chain propagation toggle for `Fillet`/`Chamfer`.
    pub tangent_chain: bool,
    /// Chamfer sizing mode (`"Two Distances"` or `"Distance & Angle"`).
    pub chamfer_mode: String,
    /// Chamfer bevel angle in degrees for `"Distance & Angle"` mode.
    pub chamfer_angle_deg: String,
    /// Variable-radius linear law toggle for `Fillet`.
    pub variable_radius_enabled: bool,
    /// End radius expression in mm for variable-radius `Fillet`.
    pub variable_radius_end: String,
    /// Hole Wizard standard (`"Custom"`, `"ISO Metric"`, `"ANSI Unified"`).
    pub hole_standard: String,
    /// Hole Wizard type (`"Simple"`, `"Clearance"`, `"Tapped"`, `"Counterbore"`, `"Countersink"`).
    pub hole_kind: String,
    /// Hole Wizard fastener size (`"M6"`, `"1/4-20"`, etc.).
    pub hole_size: String,
    /// Hole Wizard clearance fit (`"Close"`, `"Normal"`, `"Loose"`).
    pub hole_fit: String,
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
    /// Interactive 3D feature creation builder (`Extrude`, `Cut`, `Revolve`, `Hole`, `Fillet`, `Chamfer`, `Shell`, `Draft`).
    FeatureBuilder(Box<FeatureBuilderState>),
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
    /// Configurable structural FEA setup drawer (material, element order, supports, and loads).
    SimSetup,
    /// Parametric Design Study, DOE, and Multi-Objective Optimization inspector panel.
    DesignStudy,
    /// Open-surface knit-to-solid and thicken inspector showing live free boundary edges.
    SurfaceKnit {
        /// Number of unmatched free boundary edges across open shells.
        free_edges: usize,
        /// Auto-heal sewing tolerance in millimetres.
        tolerance_mm: f64,
        /// Thicken wall thickness in millimetres controlled by user `UnitExprInput`.
        thicken_mm: f64,
        /// Number of open surface bodies currently in the document.
        open_body_count: usize,
    },
    /// Two-half mold tooling visibility, signed draft zones, and parting-line inspector.
    MoldTooling(MoldToolingReport),
    /// Interactive Assembly exploded-view controller (auto-explode, 0–100% slider, ordered steps, manual/gizmo editing).
    ExplodedView,
    /// Interactive Assembly Bill of Materials (`eBOM` / `mBOM`) inspector with `VirtualDataGrid`.
    AssemblyBom,
    /// Interactive Assembly B-Rep interference and clearance violation inspector.
    AssemblyInterference,
    /// Interactive 2D Engineering Drawing sheet, view, and title-block inspector.
    DrawingSetup,
    /// Physically based Render Studio inspector (HDRI environment, camera lens DOF, `matlr` materials, path tracing).
    RenderStudio,
    /// Interactive Ergonomic Analysis inspector (ANSUR II manikin, 7-DOF arm IK, reach, sightline, RULA/REBA/NIOSH).
    Ergonomics,
    /// Interactive 3D Print Pre-Flight inspector (floating parts, disconnected islands, overhangs, open edges, Drop to Build Plate).
    PrintPreflight,
    /// Interactive CNC CAM Workbench setup (Stock/WCS, Tool Library, Operations, Post-Processor).
    CamSetup,
    /// Interactive Motion / MBD Workbench setup (Joints & Drivers, Solver Setup, Playback Timeline).
    MotionSetup,
    /// Pre-execution parameter setup panel opened by multi-parameter toolbar or palette tools.
    ToolSetup(Box<ToolSetupState>),
}

impl InspectorPanel {
    /// Returns `true` when this panel occupies the right docked inspector column (`260 px`).
    #[must_use]
    pub const fn is_docked(&self) -> bool {
        !matches!(self, Self::Hidden | Self::ExportModal { .. })
    }
}

impl StudioState {
    /// Returns the single selected body ID when in `Part` mode without face/edge sub-selections.
    #[must_use]
    pub(crate) fn selected_single_part_body_id(&self) -> Option<u64> {
        if self.workspace != WorkspaceMode::Part || self.in_sketch_session() {
            return None;
        }
        if self.scene.selection.selected_bodies.len() == 1
            && self.scene.selection.selected_faces.is_empty()
            && self.scene.selection.selected_edges.is_empty()
        {
            return self
                .scene
                .selection
                .selected_bodies
                .iter()
                .next()
                .map(|b| b.0);
        }
        None
    }

    /// Computes the active contextual sketch header title (`"Sketch N"` or selected sketch label).
    #[must_use]
    pub(crate) fn active_sketch_title(&self) -> String {
        let mut sketch_count = 0usize;
        let mut selected_sketch_label: Option<String> = None;
        let mut sketch_fids = BTreeSet::new();
        for f in self.history.doc.features() {
            if f.kind == "sketch" {
                sketch_count += 1;
                sketch_fids.insert(f.id.0);
            }
        }
        for feat in &self.features {
            if feat.is_selected && (sketch_fids.contains(&feat.id) || feat.icon == CadIcon::Sketch)
            {
                selected_sketch_label = Some(feat.label.clone());
                break;
            }
        }
        selected_sketch_label.unwrap_or_else(|| format!("Sketch {}", sketch_count + 1))
    }

    #[must_use]
    fn has_no_specialized_inspector(&self) -> bool {
        match &self.inspector {
            InspectorPanel::Hidden => !self.inspector_dismissed,
            InspectorPanel::FeatureEdit {
                fields, mode_chips, ..
            } => {
                fields.is_empty()
                    && mode_chips.is_empty()
                    && !self.features.iter().any(|f| f.is_selected)
            }
            _ => false,
        }
    }

    /// Returns `true` when the contextual v0.2 flat Sketch inspector should render.
    #[must_use]
    pub(crate) fn is_contextual_sketch_inspector_active(&self) -> bool {
        self.has_no_specialized_inspector()
            && self.in_sketch_session()
            && (!self.pending_sketch_plane_pick || self.active_sketch.is_some())
    }

    /// Returns `Some(body_id)` when the contextual v0.2 flat Body inspector should render.
    #[must_use]
    pub(crate) fn is_contextual_body_inspector_active(&self) -> Option<u64> {
        if !self.has_no_specialized_inspector() {
            return None;
        }
        self.selected_single_part_body_id()
    }

    /// Returns `true` when the right inspector column is docked (explicit panel or contextual Body/Sketch).
    #[must_use]
    pub fn has_docked_inspector(&self) -> bool {
        self.inspector.is_docked()
            || self.is_contextual_sketch_inspector_active()
            || self.is_contextual_body_inspector_active().is_some()
    }
}

/// Feature tree node row displayed in the Left Dock `FEATURES` section and bottom timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureTreeRow {
    /// Stable numeric feature identifier.
    pub id: u64,
    /// Owning solid or open-surface body identifier, if this feature belongs to a body.
    pub body_id: Option<u64>,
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

/// Drag interaction mode for the floating Assistant popup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopupDragMode {
    /// Moving the popup via its title bar.
    Move,
    /// Resizing width and height via the bottom-right corner grip.
    ResizeBottomRight,
    /// Resizing width and horizontal anchor via the left edge grip.
    ResizeLeft,
    /// Resizing height via the bottom edge grip.
    ResizeBottom,
}

/// Active pointer drag state for moving or resizing the floating Assistant popup.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PopupDragState {
    /// Active drag or resize edge/corner mode.
    pub mode: PopupDragMode,
    /// Initial pointer X in viewport coordinates.
    pub start_pointer_x: f32,
    /// Initial pointer Y in viewport coordinates.
    pub start_pointer_y: f32,
    /// Popup geometry snapshot at drag start.
    pub start_geom: PopupGeometry,
}

/// Sidebar entity currently being dragged or sent as a reference into Assistant chat.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SidebarDragItem {
    /// Parametric feature row from the Left Dock feature tree.
    Feature {
        /// Display name of the feature.
        name: String,
        /// Stable numeric feature identifier.
        id: u64,
    },
    /// Solid or open-surface body row from the Left Dock bodies list.
    Body {
        /// Display name of the body.
        name: String,
        /// Stable numeric body identifier.
        id: u64,
    },
    /// Parametric variable row from the Left Dock parameter table.
    Parameter {
        /// Parameter identifier.
        name: String,
        /// Formatted parameter value string.
        value: String,
    },
    /// Assembly component or sub-assembly reference.
    Component {
        /// Component display name.
        name: String,
    },
}

fn sanitize_mention_name(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if ch.is_whitespace() {
            if !prev_sep && !out.is_empty() {
                out.push('_');
                prev_sep = true;
            }
        } else {
            out.push(ch);
            prev_sep = false;
        }
    }
    if out.is_empty() {
        "item".to_owned()
    } else {
        out
    }
}

impl SidebarDragItem {
    /// Formats this dragged sidebar item as a canonical `@mention` token for Assistant chat.
    #[must_use]
    pub fn mention_token(&self) -> String {
        match self {
            Self::Feature { name, .. } => format!("@feature:{}", sanitize_mention_name(name)),
            Self::Body { name, .. } => format!("@body:{}", sanitize_mention_name(name)),
            Self::Parameter { name, .. } => format!("@param:{}", sanitize_mention_name(name)),
            Self::Component { name } => format!("@component:{}", sanitize_mention_name(name)),
        }
    }

    /// Returns a concise human-readable label for drag feedback banners.
    #[must_use]
    pub fn display_label(&self) -> String {
        match self {
            Self::Feature { name, .. } => format!("Feature: {name}"),
            Self::Body { name, .. } => format!("Body: {name}"),
            Self::Parameter { name, value } => format!("{name} = {value}"),
            Self::Component { name } => format!("Component: {name}"),
        }
    }
}

/// Mode for the pure-Rust file open/save path prompt modal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilePromptMode {
    /// Open or import a `.calibr`, `.step`, `.stl`, `.3mf`, `.obj`, `.glb`, or `.dxf` file.
    Open,
    /// Save the active `.calibr` CST document to disk.
    Save,
}

/// Deferred close operation awaiting user confirmation in [`StudioState::dirty_close_prompt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingCloseAction {
    /// Close the document tab at the given zero-based index.
    CloseTab(usize),
    /// Exit the desktop application window.
    ExitWindow,
}

/// Pure-Rust file path prompt dialog state (`Ctrl+O` / `Ctrl+S`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilePromptState {
    /// Whether opening or saving a file.
    pub mode: FilePromptMode,
    /// Editable filesystem path string.
    pub path_input: String,
}

/// Modal contextual 2D sketch session tracking the parent workbench to restore on exit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SketchSessionState {
    /// Parent 3D workspace active before entering the modal sketch session.
    pub return_workspace: WorkspaceMode,
}

/// Lightweight read-only summary of one open document tab rendered in the center TopBar strip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentTabSummary {
    /// Stable monotonic tab identifier.
    pub id: u64,
    /// Document title shown on the tab.
    pub title: String,
    /// Whether the document has uncommitted edits.
    pub dirty: bool,
    /// Active workspace inside this document tab.
    pub workspace: WorkspaceMode,
    /// Whether this tab is currently active.
    pub active: bool,
}

/// Full suspended state snapshot for an inactive multi-document tab.
#[derive(Debug, Clone)]
pub(crate) struct DocumentSessionSnapshot {
    pub(crate) doc_title: String,
    pub(crate) lifecycle: LifecycleState,
    pub(crate) configs: Vec<String>,
    pub(crate) active_config: String,
    pub(crate) active_config_id: Option<ConfigId>,
    pub(crate) baseline_doc: CstDocument,
    pub(crate) workspace: WorkspaceMode,
    pub(crate) sketch_session: Option<SketchSessionState>,
    pub(crate) history: CommandHistory,
    pub(crate) last_eval: Option<Arc<PartEvaluation>>,
    pub(crate) last_eval_digest: Option<ContentHash>,
    pub(crate) scene: CadScene,
    pub(crate) active_sketch: Option<(Sketch2d, IconCullConfig)>,
    pub(crate) features: Vec<FeatureTreeRow>,
    pub(crate) rollback_index: Option<usize>,
    pub(crate) bodies: Vec<BodyTreeRow>,
    pub(crate) hole_bodies: BTreeSet<u64>,
    pub(crate) params: Vec<ParamRow>,
    pub(crate) collapsed_bodies: BTreeSet<u64>,
    pub(crate) inspector: InspectorPanel,
    pub(crate) sketch_dof_label: String,
    pub(crate) selection_label: String,
    pub(crate) unit_label: String,
    pub(crate) paper_sheets: Vec<DrawingSheetConfig>,
    pub(crate) active_sheet_index: usize,
    pub(crate) mesh_bodies: BTreeMap<BodyId, HalfEdgeMesh>,
    pub(crate) converted_brep_bodies: BTreeMap<BodyId, (BrepModel, Option<SolidId>)>,
    pub(crate) assembly_components: BTreeMap<BodyId, AssemblyComponentRecord>,
    pub(crate) assembly_instance_transforms: BTreeMap<BodyId, Se3>,
    pub(crate) assembly_bom_kind: BomKind,
    pub(crate) assembly_last_bom: Option<BomTable>,
    pub(crate) assembly_last_interference: Option<InterferenceReport>,
    pub(crate) assembly_mates: Vec<MateSpec>,
    pub(crate) assembly_joints: Vec<KinematicJoint>,
    pub(crate) drawing_setup_tab: String,
    pub(crate) kinematic_base_meshes: BTreeMap<BodyId, (TessellatedMesh, Se3)>,
    pub(crate) exploded_view: bool,
    pub(crate) exploded_offsets: BTreeMap<BodyId, [f64; 3]>,
    pub(crate) exploded_base_positions: BTreeMap<BodyId, Vec<[f64; 3]>>,
    pub(crate) explode_steps: Vec<ExplodeStepEntry>,
    pub(crate) explode_factor: f64,
    pub(crate) explode_selected_step: Option<usize>,
    pub(crate) explode_draft_body_id: Option<u64>,
    pub(crate) explode_draft_axis: String,
    pub(crate) explode_draft_distance_mm: f64,
    pub(crate) explode_draft_distance_text: String,
    pub(crate) sim_setup: SimSetupState,
    pub(crate) material_library_modal: super::MaterialLibraryModalState,
    pub(crate) design_table_modal: super::DesignTableModalState,
    pub(crate) active_sim_collector: Option<SimCollectorTarget>,
    pub(crate) active_part_collector: Option<PartCollectorTarget>,
    pub(crate) collapsed_features: BTreeSet<u64>,
    pub(crate) pending_sketch_plane_pick: bool,
    pub(crate) sketch_plane_offset_mm: f64,
    pub(crate) open_popover_id: Option<String>,
    pub(crate) focused_semantic_id: Option<String>,
    pub(crate) design_study: crate::study::DesignStudyState,
    pub(crate) render_studio: crate::render_studio::RenderStudioState,
    pub(crate) ergo: crate::ergo::ErgoPanelState,
    pub(crate) print_preflight: crate::print_preflight::PrintPreflightState,
    pub(crate) cam: crate::cam::CamWorkbenchState,
    pub(crate) motion: crate::motion::MotionWorkbenchState,
    pub(crate) active_measures: Vec<(MeasureResult, MeasurePrecision)>,
    pub(crate) world_triad_anchor: Option<[f64; 3]>,
    pub(crate) mass_summary: Option<String>,
    pub(crate) drafting_layers: Vec<String>,
    pub(crate) active_layer: String,
    pub(crate) drafting_blocks: Vec<String>,
    pub(crate) drafting_xrefs: Vec<String>,
    pub(crate) overlay_3d_lines: Vec<GpuOverlayLine3d>,
    pub(crate) sim_mesh_wireframe_lines: Vec<([f32; 3], [f32; 3])>,
    pub(crate) world_callouts: Vec<WorldCallout>,
    pub(crate) colored_callouts: Vec<(WorldCallout, [f32; 4])>,
    pub(crate) witness_lines: Vec<([f64; 3], [f64; 3], [f32; 4])>,
}

/// Internal entry in `StudioState::open_tabs` (`session` is `None` for the live active tab).
#[derive(Debug, Clone)]
pub(crate) struct DocumentTabEntry {
    pub(crate) id: u64,
    pub(crate) title: String,
    pub(crate) dirty: bool,
    pub(crate) workspace: WorkspaceMode,
    pub(crate) session: Option<Box<DocumentSessionSnapshot>>,
}

/// Reference-counted initial state wrapper implementing `PartialEq` by pointer identity for Dioxus props.
#[derive(Debug, Clone)]
pub struct InitialStudioState(pub Arc<StudioState>);

impl PartialEq for InitialStudioState {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_layout_scales_chrome_with_ui_zoom_percent() {
        let mut state = StudioState::blank();
        state.ui_zoom_percent = 100;
        let m100 = compute_layout(&state, 1920, 1080);
        assert_eq!(m100.top_bar_px, TOP_BAR_ROW1_PX + TOOL_STRIP_ROW2_PX);
        assert_eq!(
            m100.left_dock_px,
            WORKSPACE_RAIL_WIDTH_PX + LEFT_DOCK_WIDTH_PX
        );
        assert_eq!(m100.bottom_bar_px, STATUS_BAR_HEIGHT_PX);

        state.ui_zoom_percent = 125;
        let m125 = compute_layout(&state, 1920, 1080);
        assert_eq!(m125.top_bar_px, 60 + 80);
        assert_eq!(m125.left_dock_px, 80 + 400);
        assert_eq!(m125.bottom_bar_px, 35);

        state.ui_zoom_percent = 100;
        state.left_dock_open = false;
        let m_closed = compute_layout(&state, 1920, 1080);
        assert_eq!(m_closed.left_dock_px, WORKSPACE_RAIL_WIDTH_PX);

        state.set_workspace(WorkspaceMode::Sim);
        let m_sim = compute_layout(&state, 1920, 1080);
        assert_eq!(m_sim.top_bar_px, TOP_BAR_ROW1_PX);

        state.zen_mode = true;
        let m_zen = compute_layout(&state, 1920, 1080);
        assert_eq!(m_zen.top_bar_px, TOP_BAR_ROW1_PX);
        assert_eq!(m_zen.left_dock_px, 0);
        assert_eq!(m_zen.bottom_bar_px, 0);

        state.zen_mode = false;
        state.left_dock_open = true;
        state.set_workspace(WorkspaceMode::Part);
        state.open_feature_builder(FeatureBuilderKind::Extrude);
        let m_compact = compute_layout(&state, 1440, 900);
        assert_eq!(m_compact.left_dock_px, 56 + 264);
        assert_eq!(m_compact.right_inspector_px, 320);

        let m_narrow = compute_layout(&state, 1024, 768);
        assert_eq!(m_narrow.left_dock_px, 48 + 220);
        assert_eq!(m_narrow.right_inspector_px, 276);
        assert_eq!(m_narrow.viewport_rect[2], MIN_VIEWPORT_WIDTH_PX);

        let m_min = compute_layout(&state, 960, 600);
        assert_eq!(m_min.left_dock_px, 48 + 192);
        assert_eq!(m_min.right_inspector_px, 240);
        assert_eq!(m_min.viewport_rect[2], MIN_VIEWPORT_WIDTH_PX);
    }

    #[test]
    fn dock_resize_clamping_reset_and_compute_layout() {
        let mut state = StudioState::blank();
        assert_eq!(state.left_dock_width_px, None);
        assert_eq!(state.right_inspector_width_px, None);
        assert_eq!(state.active_dock_resize, None);

        state.open_feature_builder(FeatureBuilderKind::Extrude);

        let rev0 = state.layout_revision;
        state.set_left_dock_width(120);
        assert_eq!(state.left_dock_width_px, Some(LEFT_DOCK_MIN_PX));
        assert!(state.layout_revision > rev0);

        let rev1 = state.layout_revision;
        state.set_left_dock_width(720);
        assert_eq!(state.left_dock_width_px, Some(LEFT_DOCK_MAX_PX));
        assert!(state.layout_revision > rev1);

        state.set_left_dock_width(360);
        assert_eq!(state.left_dock_width_px, Some(360));

        let rev2 = state.layout_revision;
        state.set_right_inspector_width(150);
        assert_eq!(state.right_inspector_width_px, Some(RIGHT_INSPECTOR_MIN_PX));
        assert!(state.layout_revision > rev2);

        let rev3 = state.layout_revision;
        state.set_right_inspector_width(900);
        assert_eq!(state.right_inspector_width_px, Some(RIGHT_INSPECTOR_MAX_PX));
        assert!(state.layout_revision > rev3);

        state.set_right_inspector_width(420);
        assert_eq!(state.right_inspector_width_px, Some(420));

        let custom = compute_layout(&state, 1920, 1080);
        assert_eq!(custom.left_dock_px, WORKSPACE_RAIL_WIDTH_PX + 360);
        assert_eq!(custom.right_inspector_px, 420);
        assert_eq!(custom.viewport_rect[2], 1920 - 64 - 360 - 420);

        // Proportional shrink preserves MIN_VIEWPORT_WIDTH_PX when both docks exceed budget.
        state.set_left_dock_width(LEFT_DOCK_MAX_PX);
        state.set_right_inspector_width(RIGHT_INSPECTOR_MAX_PX);
        let constrained = compute_layout(&state, 1280, 720);
        assert_eq!(constrained.left_dock_px, 56 + 357);
        assert_eq!(constrained.right_inspector_px, 387);
        assert_eq!(constrained.viewport_rect[2], MIN_VIEWPORT_WIDTH_PX);

        let rev4 = state.layout_revision;
        state.reset_dock_width(DockResizeTarget::LeftBrowser);
        assert_eq!(state.left_dock_width_px, None);
        assert!(state.layout_revision > rev4);

        let rev5 = state.layout_revision;
        state.reset_dock_width(DockResizeTarget::RightInspector);
        assert_eq!(state.right_inspector_width_px, None);
        assert!(state.layout_revision > rev5);

        let restored = compute_layout(&state, 1920, 1080);
        assert_eq!(
            restored.left_dock_px,
            WORKSPACE_RAIL_WIDTH_PX + LEFT_DOCK_WIDTH_PX
        );
        assert_eq!(restored.right_inspector_px, RIGHT_INSPECTOR_WIDTH_PX);
    }

    #[test]
    fn single_dock_viewport_matches_1024px_breakpoint() {
        assert!(!is_single_dock_viewport(0));
        assert!(is_single_dock_viewport(960));
        assert!(is_single_dock_viewport(1023));
        assert!(!is_single_dock_viewport(1024));
        assert!(!is_single_dock_viewport(1440));
        assert_eq!(LOWER_PANEL_HEIGHT_PX, 168);
    }
}
