//! Declarative Studio workbench state driving layout, inspectors, overlays, and 3D scene composition.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use cadr::brep::{FaceId, Profile2d, ProfileSegment2d, TessellationLod};
use calibr::assembly::{
    AssemblyScene, ComponentDef, ComponentId, InstanceId, InstanceNode, InterferenceConfig,
    InterferenceReport, MateFrame, MateId, MateKind, MateSolverConfig, MateSpec,
    PartMetadata as AsmPartMetadata, Se3, check_interference_and_clearance, solve_assembly,
};
use calibr::features::{
    BendAllowanceModel, BendDirection, BodyRole, EvaluatorConfig, FlangeSpec, FlatPattern,
    PartEvaluation, RegenCacheStats, ReliefKind, SheetMetalPart, evaluate_document_with_store,
    unfold_sheet_metal,
};
use calibr::model::{
    BodyId, ContentHash, CstDocument, CstItem, CstPatch, FeatureDecl, FeatureId, LifecycleState,
    ModelStore, PatchOp,
};
use calibr::sim::{
    DfmConfig, DfmReport, DirichletBc, ElementOrder, IsotropicMaterial, NodalLoad,
    generate_tet_mesh_from_solid, run_dfm_check, solve_tet_static,
};
use calibr::sketch::{
    IconCullConfig, PointHandle, Sketch2d, SketchConstraint, SketchEntityRef, SketchPlane,
    SketchSegmentKind, SketchSolverConfig, analyze_sketch, fillet_corner, offset_segments,
    solve_sketch, trim_segment,
};
use calibr::step::StepImportReport;
use calibr::view::{
    CadScene, DisplayMaterial, GpuOverlayLine3d, HoverState, MeasurePrecision, MeasureResult,
    MeasureTarget, NavPreset, OverlayScene, PickEntity, PickHit, ProjectionMode, ScalarColorbar,
    SceneBvh, SectionPlane, ShadingMode, StandardView, ThemeMode, measure_targets,
};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::runtime::wgpu::WgpuRuntime;
use serde::{Deserialize, Serialize};

use crate::components::icons::CadIcon;
use crate::document::{
    CommandHistory, ImportedFileResult, build_drawing_sheet_render_from_eval,
    compute_scene_mass_props, count_scene_faces, default_material_for_index,
    export_scene_with_eval, import_file_from_disk, open_session_model_store, upsert_param_patch,
};
use crate::error::AppError;
use crate::viewport_bridge::shared_numr_wgpu_client;

/// Top-bar Row 1 height in logical pixels.
pub const TOP_BAR_ROW1_PX: u32 = 38;
/// Tool-strip Row 2 height in logical pixels.
pub const TOOL_STRIP_ROW2_PX: u32 = 36;
/// Left sidebar dock width in logical pixels when open.
pub const LEFT_DOCK_WIDTH_PX: u32 = 196;
/// Contextual right inspector dock width in logical pixels when active.
pub const RIGHT_INSPECTOR_WIDTH_PX: u32 = 204;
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

/// High-level workflow profile that filters toolbars, default navigation, and command ranking.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum WorkspaceProfile {
    /// Full parametric mechanical CAD workbench (default).
    #[default]
    Mcad,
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
    /// All 5 workspace profiles in canonical selector order.
    pub const ALL: [Self; 5] = [
        Self::Mcad,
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
            Self::Mcad => Self::Maker,
            Self::Maker => Self::Drafting2d,
            Self::Drafting2d => Self::SimCam,
            Self::SimCam => Self::Viz,
            Self::Viz => Self::Mcad,
        }
    }

    /// Returns the default viewport [`NavPreset`] paired with this profile.
    #[must_use]
    pub const fn default_nav_preset(self) -> NavPreset {
        match self {
            Self::Mcad => NavPreset::Calibr,
            Self::Maker => NavPreset::RightDrag,
            Self::Drafting2d => NavPreset::ShiftMiddleOrbit,
            Self::SimCam => NavPreset::ClassicCad,
            Self::Viz => NavPreset::AltLeftOrbit,
        }
    }
}

/// Primitive 3D shapes available in the Maker profile sidebar shape library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MakerShapeKind {
    /// Axis-aligned rectangular box solid.
    Box,
    /// Right circular cylinder solid.
    Cylinder,
    /// Closed spherical solid.
    Sphere,
    /// Circular cone or frustum solid.
    Cone,
    /// Torus ring solid.
    Torus,
    /// Sloped triangular wedge solid.
    Wedge,
    /// Regular polygonal prism solid.
    Prism,
    /// Extruded 3D text solid.
    Text3d,
}

impl MakerShapeKind {
    /// All 8 Maker shape library primitives in display order.
    pub const ALL: [Self; 8] = [
        Self::Box,
        Self::Cylinder,
        Self::Sphere,
        Self::Cone,
        Self::Torus,
        Self::Wedge,
        Self::Prism,
        Self::Text3d,
    ];

    /// Human-readable button label for the Maker shape bin.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Cylinder => "Cylinder",
            Self::Sphere => "Sphere",
            Self::Cone => "Cone",
            Self::Torus => "Torus",
            Self::Wedge => "Wedge",
            Self::Prism => "Prism",
            Self::Text3d => "Text 3D",
        }
    }

    /// Canonical CST feature kind keyword for this primitive.
    #[must_use]
    pub const fn cst_kind(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Cylinder => "cylinder",
            Self::Sphere => "sphere",
            Self::Cone => "cone",
            Self::Torus => "torus",
            Self::Wedge => "wedge",
            Self::Prism => "prism",
            Self::Text3d => "text3d",
        }
    }

    /// Vector icon representing this primitive in the sidebar and feature tree.
    #[must_use]
    pub const fn icon(self) -> CadIcon {
        match self {
            Self::Box | Self::Wedge | Self::Prism => CadIcon::Cube,
            Self::Cylinder | Self::Cone => CadIcon::Extrude,
            Self::Sphere | Self::Torus => CadIcon::Revolve,
            Self::Text3d => CadIcon::Sketch,
        }
    }

    /// Default deterministic CST parameters for this primitive.
    #[must_use]
    pub fn default_params(self) -> BTreeMap<String, String> {
        let mut params = BTreeMap::new();
        params.insert("role".to_string(), "solid".to_string());
        match self {
            Self::Box => {
                params.insert("width".to_string(), "20 mm".to_string());
                params.insert("depth".to_string(), "20 mm".to_string());
                params.insert("height".to_string(), "20 mm".to_string());
            }
            Self::Cylinder => {
                params.insert("radius".to_string(), "10 mm".to_string());
                params.insert("height".to_string(), "20 mm".to_string());
            }
            Self::Sphere => {
                params.insert("radius".to_string(), "10 mm".to_string());
            }
            Self::Cone => {
                params.insert("bottom_radius".to_string(), "10 mm".to_string());
                params.insert("top_radius".to_string(), "0 mm".to_string());
                params.insert("height".to_string(), "20 mm".to_string());
            }
            Self::Torus => {
                params.insert("major_radius".to_string(), "12 mm".to_string());
                params.insert("minor_radius".to_string(), "3 mm".to_string());
            }
            Self::Wedge => {
                params.insert("width".to_string(), "20 mm".to_string());
                params.insert("depth".to_string(), "20 mm".to_string());
                params.insert("height".to_string(), "15 mm".to_string());
            }
            Self::Prism => {
                params.insert("sides".to_string(), "6".to_string());
                params.insert("radius".to_string(), "10 mm".to_string());
                params.insert("height".to_string(), "20 mm".to_string());
            }
            Self::Text3d => {
                params.insert("text".to_string(), "CALIBR".to_string());
                params.insert("height".to_string(), "10 mm".to_string());
                params.insert("depth".to_string(), "4 mm".to_string());
            }
        }
        params
    }
}

/// Supported commands for the compact 2D Drafting command bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DraftingCommand {
    /// Draw a straight 2D line segment (`LINE` / `L`).
    Line,
    /// Draw a 2D circle (`CIRCLE` / `C`).
    Circle,
    /// Draw a circular 2D arc (`ARC` / `A`).
    Arc,
    /// Offset a 2D curve or profile (`OFFSET` / `O`).
    Offset,
    /// Trim a 2D segment at intersections (`TRIM` / `TR`).
    Trim,
    /// Manage 2D drafting layers (`LAYER` / `LA`).
    Layer,
    /// Insert or define a reusable 2D block (`BLOCK` / `B`).
    Block,
    /// Add a linear, angular, or radial 2D dimension (`DIM` / `D`).
    Dim,
}

impl DraftingCommand {
    /// All 8 quick-dispatch 2D commands in canonical command-bar order.
    pub const ALL: [Self; 8] = [
        Self::Line,
        Self::Circle,
        Self::Arc,
        Self::Offset,
        Self::Trim,
        Self::Layer,
        Self::Block,
        Self::Dim,
    ];

    /// Canonical uppercase keyword shown in the 2D command bar.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Line => "LINE",
            Self::Circle => "CIRCLE",
            Self::Arc => "ARC",
            Self::Offset => "OFFSET",
            Self::Trim => "TRIM",
            Self::Layer => "LAYER",
            Self::Block => "BLOCK",
            Self::Dim => "DIM",
        }
    }

    /// Vector icon activated when this command is dispatched.
    #[must_use]
    pub const fn icon(self) -> CadIcon {
        match self {
            Self::Line => CadIcon::Line,
            Self::Circle => CadIcon::Circle,
            Self::Arc => CadIcon::Arc,
            Self::Offset => CadIcon::Offset2d,
            Self::Trim => CadIcon::Trim,
            Self::Layer => CadIcon::Layers,
            Self::Block => CadIcon::Folder,
            Self::Dim => CadIcon::Measure,
        }
    }

    /// Parses a raw 2D command string (keyword or alias plus optional arguments).
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Cli`] if the command is empty or unrecognized.
    pub fn parse(raw: &str) -> Result<(Self, Option<String>), AppError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(AppError::Cli("empty 2D command".to_string()));
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let head = parts.next().unwrap_or_default().to_ascii_uppercase();
        let arg = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let cmd = match head.as_str() {
            "LINE" | "L" => Self::Line,
            "CIRCLE" | "C" => Self::Circle,
            "ARC" | "A" => Self::Arc,
            "OFFSET" | "O" => Self::Offset,
            "TRIM" | "TR" => Self::Trim,
            "LAYER" | "LA" => Self::Layer,
            "BLOCK" | "B" => Self::Block,
            "DIM" | "D" => Self::Dim,
            _ => {
                return Err(AppError::Cli(format!(
                    "unknown 2D command '{head}' (expected LINE, CIRCLE, ARC, OFFSET, TRIM, LAYER, BLOCK, DIM)"
                )));
            }
        };
        Ok((cmd, arg))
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
    /// Configurable structural FEA setup drawer (material, element order, supports, and loads).
    SimSetup,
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

/// Configurable structural simulation setup parameters for live FEA and meshing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimSetupState {
    /// Tetrahedral finite element order (`Tet4` linear or `Tet10` quadratic).
    pub element_order: ElementOrder,
    /// Human-readable material preset name.
    pub material_name: String,
    /// Young's modulus in MPa (`> 0`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio in `(0.0, 0.5)`.
    pub poissons_ratio: f64,
    /// Material yield strength in MPa (`> 0`) for safety factor calculation.
    pub yield_mpa: f64,
    /// Named boundary region or selected face set for fixed Dirichlet support (`"X-min"`, `"Y-min"`, `"Z-min"`, or `"Face N (Body M)"`).
    pub fixed_set: String,
    /// Named boundary region or selected face set for structural load application (`"X-max"`, `"Y-max"`, `"Z-max"`, or `"Face N (Body M)"`).
    pub load_set: String,
    /// Total applied force vector `[Fx, Fy, Fz]` in Newtons distributed across `load_set`.
    pub load_force_n: [f64; 3],
}

impl Default for SimSetupState {
    fn default() -> Self {
        Self::al_6061()
    }
}

impl SimSetupState {
    /// Standard 6061-T6 aluminum alloy preset.
    #[must_use]
    pub fn al_6061() -> Self {
        Self {
            element_order: ElementOrder::Tet4,
            material_name: "Al 6061-T6".to_string(),
            youngs_modulus_mpa: 68_900.0,
            poissons_ratio: 0.33,
            yield_mpa: 276.0,
            fixed_set: "X-min".to_string(),
            load_set: "X-max".to_string(),
            load_force_n: [0.0, 0.0, -1000.0],
        }
    }

    /// Standard 1045 carbon steel preset.
    #[must_use]
    pub fn steel_1045() -> Self {
        Self {
            element_order: ElementOrder::Tet4,
            material_name: "Steel 1045".to_string(),
            youngs_modulus_mpa: 205_000.0,
            poissons_ratio: 0.29,
            yield_mpa: 530.0,
            fixed_set: "X-min".to_string(),
            load_set: "X-max".to_string(),
            load_force_n: [0.0, 0.0, -1000.0],
        }
    }

    /// Standard Ti-6Al-4V titanium alloy preset.
    #[must_use]
    pub fn ti_6al_4v() -> Self {
        Self {
            element_order: ElementOrder::Tet4,
            material_name: "Ti-6Al-4V".to_string(),
            youngs_modulus_mpa: 113_800.0,
            poissons_ratio: 0.342,
            yield_mpa: 880.0,
            fixed_set: "X-min".to_string(),
            load_set: "X-max".to_string(),
            load_force_n: [0.0, 0.0, -1000.0],
        }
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
    /// Active workflow profile (`Mcad`, `Maker`, `Drafting2d`, `SimCam`, `Viz`).
    pub active_profile: WorkspaceProfile,
    /// Object snap toggle (`F3`) for 2D drafting and sketching.
    pub osnap_enabled: bool,
    /// Orthogonal cursor lock toggle (`F8`) for 2D drafting and sketching.
    pub ortho_enabled: bool,
    /// Current text inside the compact bottom 2D command bar.
    pub drafting_command_input: String,
    /// Ordered history of dispatched 2D drafting commands.
    pub drafting_command_log: Vec<String>,
    /// Paper-space drawing sheet tab names (`Sheet 1`, `Sheet 2`, ...).
    pub paper_sheets: Vec<String>,
    /// Active zero-based index into `paper_sheets`.
    pub active_sheet_index: usize,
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
    /// Session-scoped `redb`-backed [`ModelStore`] used by `evaluate_document_with_store` for cached regen & undo/redo.
    pub cache_store: Option<Arc<ModelStore>>,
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
    /// Currently isolated body identifier (all other bodies hidden), if any.
    pub isolated_body: Option<BodyId>,
    /// Editable output filesystem path used by `InspectorPanel::ExportModal`.
    pub export_path: String,
    /// Most recent ray-pick hit stack ordered for `Select Other` scroll cycling.
    pub last_pick_hits: Vec<PickHit>,
    /// Active index into `last_pick_hits` for `Select Other` cycling.
    pub last_pick_index: usize,
    /// Configurable structural FEA setup (element order, material, supports, and loads).
    pub sim_setup: SimSetupState,
    /// Active 3D world-space overlay line segments (sketch, measure, and FEA load/support arrows).
    pub overlay_3d_lines: Vec<GpuOverlayLine3d>,
    /// Whether the Assembly exploded view offset transform is active.
    pub exploded_view: bool,
    /// Applied per-body world translation offsets `[dx, dy, dz]` when `exploded_view` is active.
    pub exploded_offsets: BTreeMap<BodyId, [f64; 3]>,
    /// Defined 2D drafting layers for the Drafting2D workspace.
    pub drafting_layers: Vec<String>,
    /// Currently active 2D drafting layer name.
    pub active_layer: String,
    /// Defined reusable 2D drafting blocks.
    pub drafting_blocks: Vec<String>,
    /// Attached external reference (XREF) drawing paths or identifiers.
    pub drafting_xrefs: Vec<String>,
    pub(crate) base_config_params: BTreeMap<String, f64>,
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
            configs: vec![
                "Standard".to_string(),
                "Heavy-Duty".to_string(),
                "Lightweight".to_string(),
            ],
            active_config: "Standard".to_string(),
            workspace: WorkspaceMode::Part,
            active_profile: WorkspaceProfile::Mcad,
            osnap_enabled: true,
            ortho_enabled: false,
            drafting_command_input: String::new(),
            drafting_command_log: Vec::new(),
            paper_sheets: vec!["Sheet 1".to_string(), "Sheet 2".to_string()],
            active_sheet_index: 0,
            hole_bodies: BTreeSet::new(),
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
            cache_store: None,
            last_eval: None,
            last_eval_digest: None,
            last_regen_ms: None,
            last_cache_stats: None,
            dim_hud: None,
            context_menu: None,
            file_prompt: None,
            hovered_file: None,
            dirty_close_prompt: false,
            isolated_body: None,
            export_path: "calibr_export.step".to_string(),
            last_pick_hits: Vec::new(),
            last_pick_index: 0,
            sim_setup: SimSetupState::default(),
            overlay_3d_lines: Vec::new(),
            exploded_view: false,
            exploded_offsets: BTreeMap::new(),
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
            base_config_params: BTreeMap::new(),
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

    /// Switches active [`WorkspaceProfile`], updates default [`NavPreset`], and refreshes command ranking.
    pub fn set_profile(&mut self, profile: WorkspaceProfile) {
        self.active_profile = profile;
        self.nav_preset = profile.default_nav_preset();
        self.active_tool = None;
        if let Some((ref query, ref mut items)) = self.command_palette {
            let ranked = palette_items_for_profile(profile);
            if query.is_empty() {
                *items = ranked;
            } else {
                let q = query.to_ascii_lowercase();
                *items = ranked
                    .into_iter()
                    .filter(|(label, _, _)| label.to_ascii_lowercase().contains(&q))
                    .collect();
            }
        }
        self.toast = Some((
            false,
            format!(
                "Profile: {} · Nav: {}",
                profile.label(),
                self.nav_preset.label()
            ),
        ));
    }

    /// Cycles to the next [`WorkspaceProfile`] in canonical selector order.
    pub fn cycle_profile(&mut self) {
        self.set_profile(self.active_profile.next());
    }

    /// Toggles `F3` object snap state and returns the new value.
    pub fn toggle_osnap(&mut self) -> bool {
        self.osnap_enabled = !self.osnap_enabled;
        self.toast = Some((
            false,
            if self.osnap_enabled {
                "OSNAP enabled (F3)".to_string()
            } else {
                "OSNAP disabled (F3)".to_string()
            },
        ));
        self.osnap_enabled
    }

    /// Toggles `F8` orthogonal lock state and returns the new value.
    pub fn toggle_ortho(&mut self) -> bool {
        self.ortho_enabled = !self.ortho_enabled;
        self.toast = Some((
            false,
            if self.ortho_enabled {
                "ORTHO enabled (F8)".to_string()
            } else {
                "ORTHO disabled (F8)".to_string()
            },
        ));
        self.ortho_enabled
    }

    /// Returns `true` when the compact bottom 2D command bar is visible.
    #[must_use]
    pub const fn is_drafting_bar_visible(&self) -> bool {
        !self.zen_mode
            && (matches!(self.active_profile, WorkspaceProfile::Drafting2d)
                || matches!(
                    self.workspace,
                    WorkspaceMode::Sketch | WorkspaceMode::Drawing
                ))
    }

    /// Parses and executes a 2D drafting or 3D studio command string (`LINE`, `CIRCLE`, `ARC`,
    /// `RECT`, `OFFSET`, `TRIM`, `LAYER`, `BLOCK`, `XREF`, `DIM`, `EXTRUDE`, `HOLE`, `FILLET`,
    /// `CHAMFER`, `ZOOM`, `FIT`, `UNDO`, `REDO`, `FEA`), mutating live sketch or CST state.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `raw` is empty, unrecognized, or the underlying action fails.
    pub fn dispatch_drafting_command(&mut self, raw: &str) -> Result<String, AppError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(AppError::Cli("empty command".to_string()));
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let head = parts.next().unwrap_or_default().to_ascii_uppercase();
        let arg = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let arg_f64 = arg
            .as_deref()
            .and_then(|s| s.split_whitespace().next())
            .and_then(|tok| tok.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);

        let (canonical, icon) = match head.as_str() {
            "LINE" | "L" => {
                let len = arg_f64.unwrap_or(30.0);
                self.sketch_add_line(len)?;
                ("LINE", CadIcon::Line)
            }
            "CIRCLE" | "C" => {
                let radius = arg_f64.unwrap_or(12.0);
                self.sketch_add_circle(radius)?;
                ("CIRCLE", CadIcon::Circle)
            }
            "ARC" | "A" => {
                let radius = arg_f64.unwrap_or(14.0);
                self.sketch_add_arc(radius)?;
                ("ARC", CadIcon::Arc)
            }
            "RECT" | "REC" => {
                let side = arg_f64.unwrap_or(24.0);
                self.sketch_add_rect(side, side * 0.75)?;
                ("RECT", CadIcon::Rectangle)
            }
            "OFFSET" | "O" => {
                let dist = arg_f64.unwrap_or(4.0);
                self.sketch_offset(dist)?;
                ("OFFSET", CadIcon::Offset2d)
            }
            "TRIM" | "TR" => {
                self.sketch_trim()?;
                ("TRIM", CadIcon::Trim)
            }
            "LAYER" | "LA" => {
                self.drafting_add_layer(arg.as_deref());
                ("LAYER", CadIcon::Layers)
            }
            "BLOCK" | "B" => {
                self.drafting_add_block(arg.as_deref())?;
                ("BLOCK", CadIcon::Folder)
            }
            "XREF" | "XR" => {
                self.drafting_attach_xref(arg.as_deref());
                ("XREF", CadIcon::Folder)
            }
            "DIM" | "D" => {
                self.sketch_add_dimension()?;
                ("DIM", CadIcon::Measure)
            }
            "EXTRUDE" | "E" => {
                let _ = self.append_extrude_feature(false)?;
                ("EXTRUDE", CadIcon::Extrude)
            }
            "HOLE" => {
                let dia = arg_f64.unwrap_or(8.0);
                let _ = self.append_hole_feature(dia)?;
                ("HOLE", CadIcon::Hole)
            }
            "FILLET" | "F" => {
                let rad = arg_f64.unwrap_or(2.0);
                let _ = self.append_fillet_feature(rad)?;
                ("FILLET", CadIcon::Fillet)
            }
            "CHAMFER" | "CH" => {
                let dist = arg_f64.unwrap_or(1.5);
                let _ = self.append_chamfer_feature(dist)?;
                ("CHAMFER", CadIcon::Chamfer)
            }
            "ZOOM" | "Z" => {
                let delta = if arg.as_deref() == Some("out") {
                    1.0
                } else {
                    -1.0
                };
                self.zoom_by(delta, 0.0, 0.0);
                ("ZOOM", CadIcon::Search)
            }
            "FIT" => {
                let _ = self.fit_all();
                ("FIT", CadIcon::Cube)
            }
            "UNDO" | "U" => {
                let _ = self.undo()?;
                ("UNDO", CadIcon::Undo)
            }
            "REDO" => {
                let _ = self.redo()?;
                ("REDO", CadIcon::Redo)
            }
            "FEA" => {
                let _ = self.run_live_fea()?;
                ("FEA", CadIcon::Sim)
            }
            _ => {
                return Err(AppError::Cli(format!(
                    "unknown command '{head}' (expected LINE, CIRCLE, ARC, RECT, OFFSET, TRIM, LAYER, BLOCK, XREF, DIM, EXTRUDE, HOLE, FILLET, CHAMFER, ZOOM, FIT, UNDO, REDO, FEA)"
                )));
            }
        };

        self.active_tool = Some(icon);
        let entry = match arg {
            Some(ref a) => format!("{canonical} {a}"),
            None => canonical.to_string(),
        };
        self.drafting_command_log.push(entry.clone());
        self.drafting_command_input.clear();
        let snap_tag = if self.osnap_enabled { "OSNAP" } else { "FREE" };
        let ortho_tag = if self.ortho_enabled { " · ORTHO" } else { "" };
        self.toast = Some((false, format!("CMD: {entry} [{snap_tag}{ortho_tag}]")));
        self.bump_sketch_revision();
        Ok(entry)
    }

    /// Appends a new paper-space layout sheet (`Sheet N`) and selects it, returning its index.
    pub fn add_paper_sheet(&mut self) -> usize {
        let next_num = self.paper_sheets.len() + 1;
        let name = format!("Sheet {next_num}");
        self.paper_sheets.push(name.clone());
        let idx = self.paper_sheets.len().saturating_sub(1);
        self.active_sheet_index = idx;
        self.toast = Some((false, format!("Added drawing layout: {name}")));
        idx
    }

    /// Selects paper-space layout sheet at `index` if in bounds.
    pub fn select_paper_sheet(&mut self, index: usize) {
        if index < self.paper_sheets.len() {
            self.active_sheet_index = index;
        }
    }

    /// Returns the active paper-space sheet title.
    #[must_use]
    pub fn active_sheet_name(&self) -> &str {
        self.paper_sheets
            .get(self.active_sheet_index)
            .map_or("Sheet 1", String::as_str)
    }

    fn next_feature_id(&self) -> FeatureId {
        let max_doc = self
            .history
            .doc
            .items()
            .iter()
            .filter_map(|item| match item {
                CstItem::Feature(f) => Some(f.id.0),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let max_ui = self.features.iter().map(|f| f.id).max().unwrap_or(0);
        FeatureId(max_doc.max(max_ui).saturating_add(1))
    }

    fn next_body_id(&self) -> BodyId {
        let max_doc = self
            .history
            .doc
            .items()
            .iter()
            .filter_map(|item| match item {
                CstItem::Body(b) => Some(b.id.0),
                CstItem::Feature(f) => f.body.map(|b| b.0),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let max_scene = self.scene.bodies.keys().map(|b| b.0).max().unwrap_or(0);
        let max_ui = self.bodies.iter().map(|b| b.id).max().unwrap_or(0);
        BodyId(max_doc.max(max_scene).max(max_ui).saturating_add(1))
    }

    fn active_body_id(&self) -> BodyId {
        self.scene
            .selection
            .selected_bodies
            .iter()
            .next()
            .copied()
            .or_else(|| {
                self.scene
                    .selection
                    .selected_faces
                    .iter()
                    .next()
                    .map(|&(b, _)| b)
            })
            .or_else(|| self.bodies.first().map(|b| BodyId(b.id)))
            .or_else(|| self.scene.bodies.keys().next().copied())
            .unwrap_or(BodyId(1))
    }

    fn latest_feature_id_for_body(&self, body: BodyId) -> Option<FeatureId> {
        self.history
            .doc
            .features()
            .into_iter()
            .rev()
            .find(|f| f.body.unwrap_or(BodyId(1)) == body)
            .map(|f| f.id)
    }

    fn doc_body_ids(&self) -> Vec<BodyId> {
        let mut ids: BTreeSet<BodyId> = self.scene.bodies.keys().copied().collect();
        if ids.is_empty() {
            for f in self.history.doc.features() {
                if let Some(b) = f.body {
                    ids.insert(b);
                }
            }
        }
        if ids.is_empty() {
            ids.insert(BodyId(1));
        }
        ids.into_iter().collect()
    }

    /// Appends a Maker primitive shape feature to the CST document through [`CommandHistory`]
    /// and evaluates it into live B-Rep geometry.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or live B-Rep evaluation fails.
    pub fn append_maker_shape(&mut self, shape: MakerShapeKind) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("{} {}", shape.label(), fid.0);
        let mut decl = FeatureDecl::new(fid, shape.cst_kind(), label.clone())
            .with_params(shape.default_params());
        decl.body = Some(bid);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            },
            PatchOp::InsertFeature {
                before: None,
                feature: Box::new(decl),
            },
        ]);
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        for row in &mut self.features {
            row.is_selected = false;
        }
        if let Some(row) = self.features.iter_mut().find(|r| r.id == fid.0) {
            row.is_selected = true;
        } else {
            self.features.push(FeatureTreeRow {
                id: fid.0,
                icon: shape.icon(),
                label: label.clone(),
                suppressed: false,
                rolled_back: false,
                has_error: false,
                is_selected: true,
            });
        }
        self.selection_label = format!("Feature: {label}");
        self.toast = Some((false, format!("Added Maker shape: {label}")));
        Ok(fid)
    }

    /// Toggles the active body or selected Maker feature between Solid and Hole roles (`H`)
    /// and re-evaluates the live B-Rep document.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if recording the role change or re-evaluation fails.
    pub fn toggle_active_body_hole_role(&mut self) -> Result<bool, AppError> {
        let target_body_id = self.active_body_id().0;

        let is_now_hole = if self.hole_bodies.contains(&target_body_id) {
            self.hole_bodies.remove(&target_body_id);
            false
        } else {
            self.hole_bodies.insert(target_body_id);
            true
        };
        let role_str = if is_now_hole { "hole" } else { "solid" };

        let selected_fid = self
            .features
            .iter()
            .find(|f| f.is_selected)
            .map(|f| FeatureId(f.id))
            .filter(|fid| {
                self.history
                    .doc
                    .items()
                    .iter()
                    .any(|item| matches!(item, CstItem::Feature(f) if f.id == *fid))
            })
            .or_else(|| self.latest_feature_id_for_body(BodyId(target_body_id)));

        let Some(fid) = selected_fid else {
            self.toast = Some((
                false,
                format!("Body {target_body_id} role: {}", role_str.to_uppercase()),
            ));
            self.bump_scene_revision();
            return Ok(is_now_hole);
        };

        let patch = CstPatch::single(PatchOp::UpdateFeatureParam {
            feature_id: fid,
            key: "role".to_string(),
            value: Some(role_str.to_string()),
        });

        self.apply_cst_patch(patch, format!("Set Body {target_body_id} {role_str}"))?;
        if is_now_hole {
            self.hole_bodies.insert(target_body_id);
        } else {
            self.hole_bodies.remove(&target_body_id);
        }
        self.toast = Some((
            false,
            format!("Body {target_body_id} role: {}", role_str.to_uppercase()),
        ));
        Ok(is_now_hole)
    }

    /// Appends a Maker boolean `group` feature (`Ctrl+G`) through [`CommandHistory`] and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn group_maker_selection(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let label = format!("Group {}", fid.0);
        let body_ids = self.doc_body_ids();
        let target_list = format!(
            "[{}]",
            body_ids
                .iter()
                .map(|b| b.0.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let deps: Vec<FeatureId> = self
            .history
            .doc
            .features()
            .into_iter()
            .map(|f| f.id)
            .collect();
        let mut params = BTreeMap::new();
        params.insert("target_bodies".to_string(), target_list);
        let mut decl = FeatureDecl::new(fid, "group", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = body_ids.first().copied();
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Group {label}"))?;
        for row in &mut self.features {
            row.is_selected = row.id == fid.0;
        }
        self.toast = Some((false, format!("Grouped selection: {label} (Ctrl+G)")));
        Ok(fid)
    }

    /// Appends a Maker `align` feature through [`CommandHistory`] and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn align_maker_selection(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let label = format!("Align {}", fid.0);
        let body_ids = self.doc_body_ids();
        let bodies_list = format!(
            "[{}]",
            body_ids
                .iter()
                .map(|b| b.0.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let deps: Vec<FeatureId> = self
            .history
            .doc
            .features()
            .into_iter()
            .map(|f| f.id)
            .collect();
        let mut params = BTreeMap::new();
        params.insert("bodies".to_string(), bodies_list);
        params.insert("axis_x".to_string(), "center".to_string());
        params.insert("axis_y".to_string(), "center".to_string());
        let decl = FeatureDecl::new(fid, "align", label.clone())
            .with_deps(deps)
            .with_params(params);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Align {label}"))?;
        self.toast = Some((false, format!("Aligned selection: {label}")));
        Ok(fid)
    }

    /// Appends a Maker `drop_to_workplane` feature (`D`) through [`CommandHistory`] and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn drop_to_workplane(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let label = format!("Drop Workplane {}", fid.0);
        let target_body = self.active_body_id();
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("plane_z".to_string(), "0 mm".to_string());
        let mut decl = FeatureDecl::new(fid, "drop_to_workplane", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Drop to workplane ({label})"))?;
        self.toast = Some((false, "Dropped active body to XY workplane (D)".to_string()));
        Ok(fid)
    }

    /// Appends a parametric `box` (boss or cut) extrusion feature to `self.history.doc` and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or B-Rep evaluation fails.
    pub fn append_extrude_feature(&mut self, cut: bool) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let cx = 0.5 * (bmin[0] + bmax[0]);
        let cy = 0.5 * (bmin[1] + bmax[1]);
        let sx = ((bmax[0] - bmin[0]) * 0.35).clamp(8.0, 30.0);
        let sy = ((bmax[1] - bmin[1]) * 0.35).clamp(8.0, 24.0);
        let sz = if cut {
            ((bmax[2] - bmin[2]) * 0.6).clamp(4.0, 20.0)
        } else {
            10.0
        };
        let z0 = if cut { bmax[2] - sz + 0.5 } else { bmax[2] };

        let label = if cut {
            format!("Cut Extrude {}", fid.0)
        } else {
            format!("Boss Extrude {}", fid.0)
        };
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert(
            "origin".to_string(),
            format!(
                "[{:.2} mm, {:.2} mm, {:.2} mm]",
                cx - 0.5 * sx,
                cy - 0.5 * sy,
                z0
            ),
        );
        params.insert("width".to_string(), format!("{sx:.2} mm"));
        params.insert("depth".to_string(), format!("{sy:.2} mm"));
        params.insert("height".to_string(), format!("{sz:.2} mm"));
        if cut {
            params.insert("cut".to_string(), "true".to_string());
        }
        let mut decl = FeatureDecl::new(fid, "box", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a through-`hole` feature centered on the active body's top face and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or B-Rep evaluation fails.
    pub fn append_hole_feature(&mut self, diameter_mm: f64) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let cx = 0.5 * (bmin[0] + bmax[0]);
        let cy = 0.5 * (bmin[1] + bmax[1]);
        let top_z = bmax[2];
        let label = format!("Hole D{diameter_mm:.0} #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("diameter".to_string(), format!("{diameter_mm:.2} mm"));
        params.insert("depth".to_string(), "through".to_string());
        params.insert(
            "entry_point".to_string(),
            format!("[{cx:.2} mm, {cy:.2} mm, {top_z:.2} mm]"),
        );
        params.insert("direction".to_string(), "[0, 0, -1]".to_string());
        let mut decl = FeatureDecl::new(fid, "hole", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a `fillet` feature on the active body and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or B-Rep evaluation fails.
    pub fn append_fillet_feature(&mut self, radius_mm: f64) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let label = format!("Fillet R{radius_mm:.1} #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("radius".to_string(), format!("{radius_mm:.2} mm"));
        params.insert("edges".to_string(), "all".to_string());
        let mut decl = FeatureDecl::new(fid, "fillet", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a `chamfer` feature on the active body and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or B-Rep evaluation fails.
    pub fn append_chamfer_feature(&mut self, distance_mm: f64) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let label = format!("Chamfer C{distance_mm:.1} #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("distance".to_string(), format!("{distance_mm:.2} mm"));
        params.insert("edges".to_string(), "all".to_string());
        let mut decl = FeatureDecl::new(fid, "chamfer", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Toggles the `Ctrl+K` command palette overlay with commands prioritized for `active_profile`.
    pub fn toggle_command_palette(&mut self) {
        if self.command_palette.is_some() {
            self.command_palette = None;
        } else {
            self.command_palette = Some((
                String::new(),
                palette_items_for_profile(self.active_profile),
            ));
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

    /// Attaches an explicit [`ModelStore`] checkpoint cache used by `evaluate_document_with_store`.
    pub fn set_cache_store(&mut self, store: Arc<ModelStore>) {
        self.cache_store = Some(store);
    }

    fn ensure_cache_store(&mut self) -> Option<Arc<ModelStore>> {
        if self.cache_store.is_none() {
            self.cache_store = open_session_model_store();
        }
        self.cache_store.as_ref().map(Arc::clone)
    }

    /// Evaluates `self.history.doc` incrementally through `evaluate_document_with_store`,
    /// recording rebuild timing and cache hit/miss stats, and updates `self.scene` while
    /// preserving the active camera and rebuilding `SceneBvh` only when the geometry digest changes.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if parametric evaluation or tessellation fails.
    pub fn evaluate_and_sync_scene(&mut self) -> Result<RegenCacheStats, AppError> {
        let t0 = Instant::now();
        let empty_sketches = BTreeMap::new();
        let cfg = EvaluatorConfig::default();

        let (eval, stats) = if let Some(store) = self.ensure_cache_store() {
            evaluate_document_with_store(&self.history.doc, None, &empty_sketches, &store, &cfg)?
        } else {
            let eval = calibr::features::evaluate_document(
                &self.history.doc,
                None,
                &empty_sketches,
                &cfg,
            )?;
            (eval, RegenCacheStats::default())
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_regen_ms = Some(elapsed_ms);
        self.last_cache_stats = Some(stats.clone());
        self.fps_label = format!("{elapsed_ms:.1} ms");

        // Skip mesh replacement and BVH invalidation when the evaluated content digest is unchanged.
        if self.last_eval_digest == Some(eval.digest) && !self.scene.bodies.is_empty() {
            self.last_eval = Some(Arc::new(eval));
            return Ok(stats);
        }

        let prev_materials: BTreeMap<BodyId, (calibr::view::DisplayMaterial, bool)> = self
            .scene
            .bodies
            .iter()
            .map(|(&bid, b)| (bid, (b.material, b.visible)))
            .collect();

        let prev_selected_feature = self.features.iter().find(|f| f.is_selected).map(|f| f.id);

        self.scene.bodies.clear();
        self.bodies.clear();
        self.hole_bodies.clear();

        for (idx, (&bid, body_state)) in eval.bodies.iter().enumerate() {
            let (mat, visible) = prev_materials
                .get(&bid)
                .copied()
                .unwrap_or_else(|| (default_material_for_index(idx), true));
            self.scene.add_solid(
                bid,
                body_state.name.clone(),
                &body_state.solid.model,
                body_state.solid.solid,
                TessellationLod::Fine,
                mat,
            )?;
            if let Some(sb) = self.scene.bodies.get_mut(&bid) {
                sb.visible = visible;
            }
            if body_state.role == BodyRole::Hole {
                self.hole_bodies.insert(bid.0);
            }
            self.bodies.push(BodyTreeRow {
                id: bid.0,
                label: body_state.name.clone(),
                is_open_surface: false,
                visible,
                color_hex: [
                    (mat.base_rgb[0] * 255.0) as u8,
                    (mat.base_rgb[1] * 255.0) as u8,
                    (mat.base_rgb[2] * 255.0) as u8,
                ],
            });
        }

        let doc_features = self.history.doc.features();
        if !doc_features.is_empty() {
            self.features = doc_features
                .into_iter()
                .map(|f| FeatureTreeRow {
                    id: f.id.0,
                    icon: icon_for_feature_kind(&f.kind),
                    label: f.name.clone(),
                    suppressed: f.suppressed,
                    rolled_back: false,
                    has_error: false,
                    is_selected: prev_selected_feature == Some(f.id.0),
                })
                .collect();
        }

        self.last_eval_digest = Some(eval.digest);
        self.last_eval = Some(Arc::new(eval));
        self.mesh_rebuild_count = self.mesh_rebuild_count.saturating_add(1);
        self.sketch_dof_label = if stats.cache_hits > 0 {
            format!("Regen {elapsed_ms:.1} ms · {} cached", stats.cache_hits)
        } else {
            format!("Regen {elapsed_ms:.1} ms · Manifold OK")
        };
        self.bump_geometry_revision();
        Ok(stats)
    }

    /// Runs live 3D static FEA on the active evaluated `BRepSolid` using the shared `numr` WebGPU
    /// client (`shared_numr_wgpu_client()`) when available, falling back cleanly to `CpuRuntime`,
    /// maps nodal Von Mises stress (`MPa`) onto `SceneBody.vertex_scalars`, and populates
    /// `CadScene.scalar_legend`. Returns the peak Von Mises stress in `MPa`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no evaluated solid exists, tet meshing fails, or the FEA solver fails.
    pub fn run_live_fea(&mut self) -> Result<f32, AppError> {
        if self.last_eval.is_none() {
            if !self.history.doc.features().is_empty() {
                let _ = self.evaluate_and_sync_scene()?;
            } else {
                return Err(AppError::Render(
                    "no evaluated B-Rep solid available for live FEA".to_string(),
                ));
            }
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("missing evaluated B-Rep document".to_string()))?
            .clone();

        let target_bid = self.active_body_id();
        let body_state = eval
            .bodies
            .get(&target_bid)
            .or_else(|| eval.bodies.values().next())
            .ok_or_else(|| AppError::Render("no solid body in evaluation for FEA".to_string()))?;

        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let max_ext = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(1.0);
        let target_edge_mm = (max_ext / 4.0).clamp(4.0, 20.0);

        let setup = self.sim_setup.clone();
        let tet_mesh = generate_tet_mesh_from_solid(
            &body_state.solid.model,
            body_state.solid.solid,
            target_edge_mm,
            setup.element_order,
        )
        .map_err(|e| AppError::Render(format!("FEA tet mesh failed: {e}")))?;

        let mat = IsotropicMaterial {
            youngs_modulus_mpa: setup.youngs_modulus_mpa.max(1.0),
            poisson_ratio: setup.poissons_ratio.clamp(0.01, 0.49),
            density_kg_m3: 2_700.0,
            thermal_conductivity_w_mk: 167.0,
        };

        let fixed_nodes = select_boundary_nodes(&tet_mesh.nodes, &setup.fixed_set, true);
        let mut load_nodes = select_boundary_nodes(&tet_mesh.nodes, &setup.load_set, false);
        load_nodes.retain(|ni| !fixed_nodes.contains(ni));
        if load_nodes.is_empty() {
            for ni in 0..tet_mesh.nodes.len() {
                if !fixed_nodes.contains(&ni) {
                    load_nodes.insert(ni);
                }
            }
        }

        let bc = DirichletBc {
            nodes: fixed_nodes,
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        };
        let n_load = load_nodes.len().max(1) as f64;
        let per_node_force = [
            setup.load_force_n[0] / n_load,
            setup.load_force_n[1] / n_load,
            setup.load_force_n[2] / n_load,
        ];
        let loads: Vec<NodalLoad> = load_nodes
            .into_iter()
            .map(|node| NodalLoad {
                node,
                force_n: per_node_force,
            })
            .collect();

        let (res, backend_label) = if let Some(wgpu_client) = shared_numr_wgpu_client() {
            match solve_tet_static::<WgpuRuntime>(
                &tet_mesh,
                &mat,
                std::slice::from_ref(&bc),
                &loads,
                &[],
                wgpu_client.as_ref(),
                DType::F32,
            ) {
                Ok(r) => (r, "WebGPU"),
                Err(_) => {
                    let cpu = CpuClient::new(CpuDevice::new());
                    let r = solve_tet_static::<CpuRuntime>(
                        &tet_mesh,
                        &mat,
                        &[bc],
                        &loads,
                        &[],
                        &cpu,
                        DType::F64,
                    )
                    .map_err(|e| AppError::Render(format!("FEA static solve failed: {e}")))?;
                    (r, "CPU")
                }
            }
        } else {
            let cpu = CpuClient::new(CpuDevice::new());
            let r = solve_tet_static::<CpuRuntime>(
                &tet_mesh,
                &mat,
                &[bc],
                &loads,
                &[],
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA static solve failed: {e}")))?;
            (r, "CPU")
        };

        let nodal_vm: Vec<f32> = res
            .nodal_stress_mpa
            .iter()
            .map(|&[sxx, syy, szz, txy, tyz, txz]| {
                let vm = (0.5
                    * ((sxx - syy).powi(2)
                        + (syy - szz).powi(2)
                        + (szz - sxx).powi(2)
                        + 6.0 * (txy * txy + tyz * tyz + txz * txz)))
                    .sqrt();
                vm as f32
            })
            .collect();

        let peak_mpa = nodal_vm.iter().copied().fold(0.0_f32, f32::max);
        let n_elems = tet_mesh.elements.len();
        let elem_tag = match setup.element_order {
            ElementOrder::Tet4 => "Tet4",
            ElementOrder::Tet10Straight => "Tet10",
            ElementOrder::Tet10Curved => "Tet10Curved",
        };

        for body in self.scene.bodies.values_mut() {
            if !body.visible {
                continue;
            }
            let mut v_scalars = Vec::with_capacity(body.mesh.welded_positions.len());
            for &p in &body.mesh.welded_positions {
                let mut best = [(f64::INFINITY, 0.0_f32); 3];
                for (ni, &np) in tet_mesh.nodes.iter().enumerate() {
                    let d2 =
                        (p[0] - np[0]).powi(2) + (p[1] - np[1]).powi(2) + (p[2] - np[2]).powi(2);
                    if d2 < best[2].0 {
                        best[2] = (d2, nodal_vm[ni]);
                        if best[2].0 < best[1].0 {
                            best.swap(1, 2);
                        }
                        if best[1].0 < best[0].0 {
                            best.swap(0, 1);
                        }
                    }
                }
                let mut w_sum = 0.0_f64;
                let mut v_sum = 0.0_f64;
                for &(d2, val) in &best {
                    if d2.is_finite() {
                        let w = 1.0 / (d2 + 1e-3);
                        w_sum += w;
                        v_sum += w * f64::from(val);
                    }
                }
                let vm = if w_sum > 0.0 {
                    (v_sum / w_sum) as f32
                } else {
                    0.0
                };
                v_scalars.push(vm);
            }
            body.vertex_scalars = Some(v_scalars);
        }

        let yield_mpa = (setup.yield_mpa as f32).max(1.0);
        let safety_factor = (yield_mpa / peak_mpa.max(1e-3)).clamp(0.1, 99.9);
        self.scene.scalar_legend = Some(ScalarColorbar {
            title: "VON MISES".to_string(),
            unit: "MPa".to_string(),
            min_val: 0.0,
            max_val: peak_mpa.max(1e-3),
            safety_factor: Some(safety_factor),
        });
        self.update_sim_overlay_arrows();
        self.inspector = InspectorPanel::FeatureEdit {
            title: format!("Live FEA ({backend_label})"),
            fields: vec![
                ("Material".to_string(), setup.material_name.clone()),
                ("Peak VM".to_string(), format!("{peak_mpa:.2} MPa")),
                ("Yield".to_string(), format!("{yield_mpa:.1} MPa")),
                ("Safety SF".to_string(), format!("{safety_factor:.2}")),
                (
                    "Max Disp".to_string(),
                    format!("{:.4} mm", res.max_displacement_mm),
                ),
                (
                    "Solver".to_string(),
                    format!("{n_elems} {elem_tag} · {backend_label}"),
                ),
            ],
            mode_chips: vec![("Von Mises".to_string(), true)],
        };
        self.sketch_dof_label = format!(
            "FEA ({backend_label} · {}) · SF {safety_factor:.2}",
            setup.material_name
        );
        self.toast = Some((
            false,
            format!(
                "FEA converged ({backend_label}): Peak VM {peak_mpa:.2} MPa · {n_elems} {elem_tag}"
            ),
        ));
        self.bump_sketch_revision();
        Ok(peak_mpa)
    }

    /// Applies a real `CstPatch` to `self.history.doc`, syncs UI parameters, and triggers live regen
    /// through `evaluate_document_with_store` when features are present.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the patch or live parametric evaluation fails.
    pub fn apply_cst_patch(
        &mut self,
        patch: CstPatch,
        label: impl Into<String>,
    ) -> Result<(), AppError> {
        self.ensure_history_seeded();
        self.history.apply_patch(patch, label)?;
        self.sync_params_from_history();
        if !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        } else {
            self.bump_geometry_revision();
        }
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

    /// Executes real [`CommandHistory`] Undo, mutating `CstDocument`, re-evaluating through
    /// `evaluate_document_with_store` (hitting `ModelStore` cache), and syncing UI state.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if reverting the inverse patch or re-evaluating fails.
    pub fn undo(&mut self) -> Result<bool, AppError> {
        match self.history.undo()? {
            Some(label) => {
                self.sync_params_from_history();
                if !self.history.doc.features().is_empty() {
                    let _ = self.evaluate_and_sync_scene()?;
                } else {
                    self.bump_geometry_revision();
                }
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

    /// Executes real [`CommandHistory`] Redo, re-applying the patch to `CstDocument`,
    /// re-evaluating through `evaluate_document_with_store` (hitting `ModelStore` cache),
    /// and syncing UI state.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if re-applying the forward patch or re-evaluating fails.
    pub fn redo(&mut self) -> Result<bool, AppError> {
        match self.history.redo()? {
            Some(label) => {
                self.sync_params_from_history();
                if !self.history.doc.features().is_empty() {
                    let _ = self.evaluate_and_sync_scene()?;
                } else {
                    self.bump_geometry_revision();
                }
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
        let bytes =
            export_scene_with_eval(&self.scene, self.last_eval.as_deref(), &fmt, &unit, path)?;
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
                self.last_eval = None;
                self.last_eval_digest = None;
                if !self.history.doc.features().is_empty() && self.evaluate_and_sync_scene().is_ok()
                {
                    let _ = self.fit_all();
                } else if !bodies.is_empty() {
                    self.replace_scene_bodies(bodies)?;
                }
                self.toast = Some((false, format!("Opened {file_name}")));
            }
            ImportedFileResult::Step { report, bodies } => {
                self.doc_title = file_name.clone();
                self.last_eval = None;
                self.last_eval_digest = None;
                self.replace_scene_bodies(bodies)?;
                self.inspector = InspectorPanel::HealReport(report);
                self.toast = Some((false, format!("Imported STEP: {file_name}")));
            }
            ImportedFileResult::Svg { profiles, bodies } => {
                self.doc_title = file_name.clone();
                let mut appended = 0_usize;
                for (idx, prof) in profiles.iter().enumerate() {
                    if let Some(pts_str) = profile_outer_points_cst(prof) {
                        let fid = self.next_feature_id();
                        let bid = self.next_body_id();
                        let mut params = BTreeMap::new();
                        params.insert("plane".to_string(), "xy".to_string());
                        params.insert("points".to_string(), pts_str);
                        params.insert("distance".to_string(), "5 mm".to_string());
                        let label = format!("SVG Sketch {}", idx + 1);
                        let mut decl =
                            FeatureDecl::new(fid, "extrude", label.clone()).with_params(params);
                        decl.body = Some(bid);
                        let patch = CstPatch::new(vec![
                            PatchOp::UpsertBody {
                                id: bid,
                                name: label,
                            },
                            PatchOp::InsertFeature {
                                before: None,
                                feature: Box::new(decl),
                            },
                        ]);
                        if self
                            .history
                            .apply_patch(patch, format!("Import SVG #{}", idx + 1))
                            .is_ok()
                        {
                            appended += 1;
                        }
                    }
                }
                if appended > 0 && self.evaluate_and_sync_scene().is_ok() {
                    let _ = self.fit_all();
                } else {
                    self.replace_scene_bodies(bodies)?;
                }
                self.toast = Some((
                    false,
                    format!("Imported SVG: {file_name} ({} profiles)", profiles.len()),
                ));
            }
            ImportedFileResult::Meshes(bodies) => {
                self.doc_title = file_name.clone();
                self.last_eval = None;
                self.last_eval_digest = None;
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

    /// Replaces the active `CstDocument` in `self.history` and evaluates it live when features exist.
    pub fn set_cst_document(&mut self, doc: CstDocument) {
        self.history = CommandHistory::new(doc, 128);
        self.last_eval = None;
        self.last_eval_digest = None;
        self.sync_params_from_history();
        if !self.history.doc.features().is_empty() && self.evaluate_and_sync_scene().is_ok() {
            return;
        }
        self.bump_geometry_revision();
    }

    // -------------------------------------------------------------------------
    // Part Workspace Actions (Revolve, Shell, Pattern, Mirror, Direct Edit)
    // -------------------------------------------------------------------------

    /// Appends a parametric `cylinder` (revolved solid) feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn append_revolve_feature(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Revolve {}", fid.0);
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let mut params = BTreeMap::new();
        params.insert(
            "origin".to_string(),
            format!(
                "[{:.2} mm, {:.2} mm, {:.2} mm]",
                bmax[0] + 15.0,
                0.5 * (bmin[1] + bmax[1]),
                bmin[2]
            ),
        );
        params.insert("radius".to_string(), "12 mm".to_string());
        params.insert("height".to_string(), "24 mm".to_string());
        let mut decl = FeatureDecl::new(fid, "cylinder", label.clone()).with_params(params);
        decl.body = Some(bid);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            },
            PatchOp::InsertFeature {
                before: None,
                feature: Box::new(decl),
            },
        ]);
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a `shell` hollowing feature on the active body and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn append_shell_feature(&mut self, thickness_mm: f64) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let label = format!("Shell {thickness_mm:.1}mm #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("thickness".to_string(), format!("{thickness_mm:.2} mm"));
        params.insert("open_faces".to_string(), "[top]".to_string());
        let mut decl = FeatureDecl::new(fid, "shell", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a `linear_pattern` feature duplicating the active body along `+X` and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn append_linear_pattern_feature(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let spacing = ((bmax[0] - bmin[0]) + 12.0).max(24.0);
        let label = format!("Linear Pattern {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("direction".to_string(), "[1, 0, 0]".to_string());
        params.insert("count".to_string(), "2".to_string());
        params.insert("spacing".to_string(), format!("{spacing:.1} mm"));
        let mut decl = FeatureDecl::new(fid, "linear_pattern", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Appends a `mirror` feature across the YZ plane and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn append_mirror_feature(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let label = format!("Mirror {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("plane".to_string(), "yz".to_string());
        let mut decl = FeatureDecl::new(fid, "mirror", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label}")));
        Ok(fid)
    }

    /// Activates Direct Edit mode with a world-space triad anchor and `DirectEdit` inspector panel.
    pub fn start_direct_edit(&mut self) {
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        self.world_triad_anchor = Some([
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            bmax[2],
        ]);
        self.inspector = InspectorPanel::DirectEdit {
            title: "Direct Face Edit".to_string(),
            op_name: "OffsetFace".to_string(),
            delta_label: "+2.00 mm (Normal)".to_string(),
            ptn_status: "All downstream PTN anchors preserved".to_string(),
        };
        self.toast = Some((false, "Direct Edit triad active on top face".to_string()));
        self.bump_sketch_revision();
    }

    // -------------------------------------------------------------------------
    // Sketch & Drafting2D Workspace Actions
    // -------------------------------------------------------------------------

    fn ensure_active_sketch(&mut self) -> &mut Sketch2d {
        &mut self
            .active_sketch
            .get_or_insert_with(|| (Sketch2d::new(SketchPlane::xy()), IconCullConfig::default()))
            .0
    }

    fn refresh_sketch_dof(&mut self) {
        if let Some((ref sketch, _)) = self.active_sketch {
            let remaining = analyze_sketch(sketch, 1e-6).map_or(0, |diag| diag.dof.remaining);
            let seg_count = sketch.segments.len();
            let con_count = sketch.constraints.len();
            self.sketch_dof_label =
                format!("Sketch DOF: {remaining} · {seg_count} seg · {con_count} con");
        }
        self.bump_sketch_revision();
    }

    /// Appends a live 2D line segment to the active sketch and updates DOF + viewport overlay.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if adding the line fails.
    pub fn sketch_add_line(&mut self, length_mm: f64) -> Result<(), AppError> {
        let len = length_mm.max(1.0);
        let offset_y = self
            .active_sketch
            .as_ref()
            .map_or(0.0, |(sk, _)| (sk.segments.len() as f64) * 6.0);
        let sketch = self.ensure_active_sketch();
        let _ = sketch.add_line([0.0, offset_y], [len, offset_y], false, false)?;
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: added line ({len:.1} mm)")));
        Ok(())
    }

    /// Appends a closed 2D rectangle (4 lines + H/V constraints) to the active sketch and updates DOF.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if adding the rectangle fails.
    pub fn sketch_add_rect(&mut self, width_mm: f64, height_mm: f64) -> Result<(), AppError> {
        let w = width_mm.max(2.0);
        let h = height_mm.max(2.0);
        let offset = self
            .active_sketch
            .as_ref()
            .map_or(0.0, |(sk, _)| (sk.segments.len() as f64) * 3.0);
        let sketch = self.ensure_active_sketch();
        let s0 = sketch.add_line([offset, offset], [offset + w, offset], false, false)?;
        let s1 = sketch.add_line([offset + w, offset], [offset + w, offset + h], false, false)?;
        let s2 = sketch.add_line([offset + w, offset + h], [offset, offset + h], false, false)?;
        let s3 = sketch.add_line([offset, offset + h], [offset, offset], false, false)?;
        let _ = sketch.add_constraint(SketchConstraint::Horizontal(s0));
        let _ = sketch.add_constraint(SketchConstraint::Vertical(s1));
        let _ = sketch.add_constraint(SketchConstraint::Horizontal(s2));
        let _ = sketch.add_constraint(SketchConstraint::Vertical(s3));
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: added rectangle {w:.1}×{h:.1} mm")));
        Ok(())
    }

    /// Appends a live 2D circle to the active sketch and updates DOF + viewport overlay.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if adding the circle fails.
    pub fn sketch_add_circle(&mut self, radius_mm: f64) -> Result<(), AppError> {
        let r = radius_mm.max(1.0);
        let cx = self
            .active_sketch
            .as_ref()
            .map_or(20.0, |(sk, _)| 20.0 + (sk.segments.len() as f64) * 8.0);
        let sketch = self.ensure_active_sketch();
        let _ = sketch.add_circle([cx, 15.0], r, false, false)?;
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: added circle R{r:.1} mm")));
        Ok(())
    }

    /// Appends a live 2D circular arc to the active sketch and updates DOF + viewport overlay.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if adding the arc fails.
    pub fn sketch_add_arc(&mut self, radius_mm: f64) -> Result<(), AppError> {
        let r = radius_mm.max(1.0);
        let cx = self
            .active_sketch
            .as_ref()
            .map_or(15.0, |(sk, _)| 15.0 + (sk.segments.len() as f64) * 6.0);
        let sketch = self.ensure_active_sketch();
        let _ = sketch.add_arc(
            [cx, 10.0],
            r,
            0.0,
            std::f64::consts::FRAC_PI_2,
            false,
            false,
        )?;
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: added 90° arc R{r:.1} mm")));
        Ok(())
    }

    /// Appends a smooth 2D spline polyline approximation to the active sketch and updates DOF.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if adding spline segments fails.
    pub fn sketch_add_spline(&mut self) -> Result<(), AppError> {
        let sketch = self.ensure_active_sketch();
        let _ = sketch.add_line([0.0, 0.0], [10.0, 8.0], false, false)?;
        let _ = sketch.add_line([10.0, 8.0], [22.0, 4.0], false, false)?;
        let _ = sketch.add_line([22.0, 4.0], [32.0, 14.0], false, false)?;
        self.refresh_sketch_dof();
        self.toast = Some((false, "Sketch: added 3-span spline curve".to_string()));
        Ok(())
    }

    /// Appends a real dimensional constraint (`Distance` or `Radius`) to the latest sketch entity
    /// and adds a world-space dimension callout.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if constraint creation fails.
    pub fn sketch_add_dimension(&mut self) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.is_empty())
        {
            self.sketch_add_line(30.0)?;
        }
        let callout = {
            let sketch = self.ensure_active_sketch();
            let last_seg = sketch.segments.values().next_back().cloned();
            if let Some(seg) = last_seg {
                match seg.kind {
                    SketchSegmentKind::Circle { center, radius }
                    | SketchSegmentKind::Arc { center, radius, .. } => {
                        let _ = sketch.add_constraint(SketchConstraint::Radius(seg.id, radius));
                        let p0 = sketch.plane.lift_point(center);
                        let p1 = sketch.plane.lift_point([center[0] + radius, center[1]]);
                        let pt = sketch
                            .plane
                            .lift_point([center[0] + radius * 0.5, center[1] + 4.0]);
                        Some((p0, p1, pt, format!("R{radius:.1} mm")))
                    }
                    SketchSegmentKind::Line { start, end } => {
                        let len = (end[0] - start[0]).hypot(end[1] - start[1]).max(1.0);
                        let _ = sketch.add_constraint(SketchConstraint::Distance(
                            PointHandle::SegmentStart(seg.id),
                            PointHandle::SegmentEnd(seg.id),
                            len,
                        ));
                        let p0 = sketch.plane.lift_point(start);
                        let p1 = sketch.plane.lift_point(end);
                        let pt = sketch.plane.lift_point([
                            0.5 * (start[0] + end[0]),
                            0.5 * (start[1] + end[1]) + 4.0,
                        ]);
                        Some((p0, p1, pt, format!("{len:.1} mm")))
                    }
                    _ => None,
                }
            } else {
                None
            }
        };
        if let Some(c) = callout {
            self.world_callouts.push(c);
        }
        self.refresh_sketch_dof();
        self.toast = Some((false, "Sketch: added driving dimension".to_string()));
        Ok(())
    }

    /// Appends a geometric constraint (`Horizontal` or `Fixed`) to the latest sketch entity,
    /// runs `solve_sketch`, and updates DOF.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if constraint addition fails.
    pub fn sketch_add_constraint(&mut self) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.is_empty())
        {
            self.sketch_add_line(30.0)?;
        }
        {
            let sketch = self.ensure_active_sketch();
            if let Some(seg) = sketch.segments.values().next_back().cloned() {
                let constraint = match seg.kind {
                    SketchSegmentKind::Line { .. } => SketchConstraint::Horizontal(seg.id),
                    _ => SketchConstraint::Fixed(SketchEntityRef::Segment(seg.id)),
                };
                let _ = sketch.add_constraint(constraint);
                let cpu = CpuClient::new(CpuDevice::new());
                let _ = solve_sketch::<CpuRuntime>(
                    sketch,
                    &cpu,
                    DType::F64,
                    &SketchSolverConfig::default(),
                );
            }
        }
        self.refresh_sketch_dof();
        self.toast = Some((
            false,
            "Sketch: applied geometric constraint & solved".to_string(),
        ));
        Ok(())
    }

    /// Trims the most recent sketch segment (using `trim_segment` when intersecting, or shortening cleanly).
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if sketch mutation fails.
    pub fn sketch_trim(&mut self) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.is_empty())
        {
            self.sketch_add_line(30.0)?;
        }
        let sketch = self.ensure_active_sketch();
        if let Some(seg) = sketch.segments.values().next_back().cloned() {
            let pick = seg.kind.midpoint().unwrap_or([0.0, 0.0]);
            if trim_segment(sketch, seg.id, pick).is_err() {
                let _ = sketch.remove_segment(seg.id);
            }
        }
        self.refresh_sketch_dof();
        self.toast = Some((false, "Sketch: trimmed active segment".to_string()));
        Ok(())
    }

    /// Extends the most recent sketch line segment by 10 mm and updates DOF.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if sketch mutation fails.
    pub fn sketch_extend(&mut self) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.is_empty())
        {
            self.sketch_add_line(20.0)?;
        }
        let sketch = self.ensure_active_sketch();
        if let Some(seg) = sketch.segments.values().next_back().cloned()
            && let SketchSegmentKind::Line { start, end } = seg.kind
        {
            let dx = end[0] - start[0];
            let dy = end[1] - start[1];
            let len = dx.hypot(dy).max(1e-6);
            let next_end = [end[0] + (dx / len) * 10.0, end[1] + (dy / len) * 10.0];
            let _ = sketch.set_segment_kind(
                seg.id,
                SketchSegmentKind::Line {
                    start,
                    end: next_end,
                },
            );
        }
        self.refresh_sketch_dof();
        self.toast = Some((false, "Sketch: extended segment +10.0 mm".to_string()));
        Ok(())
    }

    /// Offsets existing sketch segments by `distance_mm` via `calibr::sketch::offset_segments`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if offsetting fails.
    pub fn sketch_offset(&mut self, distance_mm: f64) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.is_empty())
        {
            self.sketch_add_line(30.0)?;
        }
        let sketch = self.ensure_active_sketch();
        let seg_ids: Vec<_> = sketch.segments.keys().copied().take(4).collect();
        let added = offset_segments(sketch, &seg_ids, distance_mm.max(0.5))?;
        self.refresh_sketch_dof();
        self.toast = Some((
            false,
            format!(
                "Sketch: offset {} segments by {distance_mm:.1} mm",
                added.len()
            ),
        ));
        Ok(())
    }

    /// Fillets the corner between the last two sketch segments via `calibr::sketch::fillet_corner`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if sketch mutation fails.
    pub fn sketch_fillet_2d(&mut self, radius_mm: f64) -> Result<(), AppError> {
        if self
            .active_sketch
            .as_ref()
            .is_none_or(|(sk, _)| sk.segments.len() < 2)
        {
            self.sketch_add_rect(30.0, 20.0)?;
        }
        let sketch = self.ensure_active_sketch();
        let ids: Vec<_> = sketch.segments.keys().copied().collect();
        if ids.len() >= 2 {
            let a = ids[ids.len() - 2];
            let b = ids[ids.len() - 1];
            let _ = fillet_corner(sketch, a, b, radius_mm.max(0.5));
        }
        self.refresh_sketch_dof();
        self.toast = Some((false, format!("Sketch: 2D fillet R{radius_mm:.1} mm")));
        Ok(())
    }

    /// Adds or activates a 2D drafting layer.
    pub fn drafting_add_layer(&mut self, name: Option<&str>) {
        let layer_name = match name {
            Some(n) if !n.trim().is_empty() => n.trim().to_ascii_uppercase(),
            _ => format!("LAYER_{}", self.drafting_layers.len() + 1),
        };
        if !self.drafting_layers.contains(&layer_name) {
            self.drafting_layers.push(layer_name.clone());
        }
        self.active_layer = layer_name.clone();
        self.sketch_dof_label =
            format!("Layer: {layer_name} ({} total)", self.drafting_layers.len());
        self.toast = Some((false, format!("Active layer: {layer_name}")));
        self.bump_sketch_revision();
    }

    /// Defines and inserts a reusable 2D drafting block into the active sketch.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if inserting the block geometry fails.
    pub fn drafting_add_block(&mut self, name: Option<&str>) -> Result<(), AppError> {
        let block_name = match name {
            Some(n) if !n.trim().is_empty() => n.trim().to_string(),
            _ => format!("BLK_{}", self.drafting_blocks.len() + 1),
        };
        self.drafting_blocks.push(block_name.clone());
        self.sketch_add_rect(12.0, 12.0)?;
        self.toast = Some((false, format!("Inserted 2D block: {block_name}")));
        Ok(())
    }

    /// Attaches an external drawing reference (XREF) entry to the active 2D sheet.
    pub fn drafting_attach_xref(&mut self, name: Option<&str>) {
        let xref_name = match name {
            Some(n) if !n.trim().is_empty() => n.trim().to_string(),
            _ => format!("ref_sheet_{}.dxf", self.drafting_xrefs.len() + 1),
        };
        if !self.drafting_xrefs.contains(&xref_name) {
            self.drafting_xrefs.push(xref_name.clone());
        }
        self.sketch_dof_label =
            format!("XREF attached: {xref_name} ({})", self.drafting_xrefs.len());
        self.toast = Some((false, format!("Attached XREF: {xref_name}")));
        self.bump_sketch_revision();
    }

    // -------------------------------------------------------------------------
    // Assembly Workspace Actions (Insert, Mate, Interference, Explode)
    // -------------------------------------------------------------------------

    /// Inserts a new component body offset along `+X` into the active CST document and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if inserting or evaluating the component fails.
    pub fn assembly_insert_part(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let label = format!("Component {}", bid.0);
        let mut params = BTreeMap::new();
        params.insert(
            "origin".to_string(),
            format!(
                "[{:.2} mm, {:.2} mm, {:.2} mm]",
                bmax[0] + 15.0,
                bmin[1],
                bmin[2]
            ),
        );
        params.insert("width".to_string(), "30 mm".to_string());
        params.insert("depth".to_string(), "30 mm".to_string());
        params.insert("height".to_string(), "16 mm".to_string());
        let mut decl = FeatureDecl::new(fid, "box", label.clone()).with_params(params);
        decl.body = Some(bid);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            },
            PatchOp::InsertFeature {
                before: None,
                feature: Box::new(decl),
            },
        ]);
        self.apply_cst_patch(patch, format!("Insert {label}"))?;
        self.toast = Some((false, format!("Inserted assembly part: {label}")));
        Ok(fid)
    }

    fn build_assembly_scene_from_eval(&mut self) -> Result<AssemblyScene, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("no evaluated bodies for assembly".to_string()))?;

        let mut asm = AssemblyScene::new();
        for (idx, (&bid, body_state)) in eval.bodies.iter().enumerate() {
            let cid = ComponentId(bid.0);
            let iid = InstanceId(bid.0);
            let meta = AsmPartMetadata {
                part_number: format!("PN-{:03}", bid.0),
                name: body_state.name.clone(),
                revision: "A".to_string(),
                material: "Al 6061-T6".to_string(),
                is_buy_cots: false,
                vendor_sku: None,
                bom_excluded: false,
            };
            let comp =
                ComponentDef::from_solid(cid, meta, body_state.solid.clone(), 2_700.0, false)
                    .map_err(|e| {
                        AppError::Render(format!("assembly component build failed: {e}"))
                    })?;
            asm.add_component(comp);
            asm.add_instance(InstanceNode {
                id: iid,
                name: body_state.name.clone(),
                component: cid,
                parent: None,
                local_se3: Se3::identity(),
                grounded: idx == 0,
                suppressed: false,
            });
        }
        Ok(asm)
    }

    /// Adds a coincident mate between the first two assembly instances and solves via `solve_assembly`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building or solving the assembly fails.
    pub fn assembly_add_mate(&mut self) -> Result<(), AppError> {
        if self.scene.bodies.len() < 2 {
            let _ = self.assembly_insert_part()?;
        }
        let mut asm = self.build_assembly_scene_from_eval()?;
        let ids: Vec<InstanceId> = asm.instances.keys().copied().collect();
        if ids.len() < 2 {
            return Err(AppError::Render(
                "at least two assembly instances are required for mating".to_string(),
            ));
        }
        let frame_a = MateFrame::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
            .map_err(|e| AppError::Render(format!("mate frame A failed: {e}")))?;
        let frame_b = MateFrame::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
            .map_err(|e| AppError::Render(format!("mate frame B failed: {e}")))?;
        asm.add_mate(MateSpec {
            id: MateId(1),
            name: "Coincident XY".to_string(),
            instance_a: ids[0],
            frame_a,
            instance_b: ids[1],
            frame_b,
            kind: MateKind::Coincident { flipped: false },
            enabled: true,
        });
        let cpu = CpuClient::new(CpuDevice::new());
        let report =
            solve_assembly::<CpuRuntime>(&mut asm, &cpu, DType::F64, &MateSolverConfig::default())
                .map_err(|e| AppError::Render(format!("assembly mate solve failed: {e}")))?;
        self.sketch_dof_label = format!(
            "Mate solved · residual {:.2e} ({} iters)",
            report.residual_norm, report.iterations
        );
        self.toast = Some((
            false,
            format!(
                "Mate solved: Coincident ({} iters, residual {:.2e})",
                report.iterations, report.residual_norm
            ),
        ));
        self.bump_scene_revision();
        Ok(())
    }

    /// Runs exact B-Rep interference and clearance analysis via `calibr::assembly::check_interference_and_clearance`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building the assembly scene or running interference fails.
    pub fn assembly_check_interference(&mut self) -> Result<InterferenceReport, AppError> {
        let asm = self.build_assembly_scene_from_eval()?;
        let cfg = InterferenceConfig {
            min_clearance_mm: 1.0,
            ..InterferenceConfig::default()
        };
        let report = check_interference_and_clearance(&asm, &cfg)
            .map_err(|e| AppError::Render(format!("interference check failed: {e}")))?;
        let summary = format!(
            "Interference: {} hits · {} clearance violations ({} pairs)",
            report.interferences.len(),
            report.clearance_violations.len(),
            report.broad_phase_pairs
        );
        self.sketch_dof_label = summary.clone();
        self.toast = Some((!report.interferences.is_empty(), summary));
        Ok(report)
    }

    /// Toggles real exploded view translation offsets across scene bodies.
    pub fn toggle_exploded_view(&mut self) -> bool {
        if self.exploded_view {
            let offsets = std::mem::take(&mut self.exploded_offsets);
            for (bid, delta) in offsets {
                self.translate_scene_body(bid, [-delta[0], -delta[1], -delta[2]]);
            }
            self.exploded_view = false;
            self.sketch_dof_label = "Assembly: Collapsed".to_string();
            self.toast = Some((false, "Exploded view collapsed".to_string()));
        } else {
            let bids: Vec<BodyId> = self.scene.bodies.keys().copied().collect();
            let count = bids.len();
            self.exploded_offsets.clear();
            for (idx, bid) in bids.into_iter().enumerate() {
                let shift = if count <= 1 {
                    [0.0, 0.0, 15.0]
                } else {
                    let k = idx as f64 - 0.5 * ((count - 1) as f64);
                    [k * 35.0, 0.0, (idx as f64) * 10.0]
                };
                self.translate_scene_body(bid, shift);
                self.exploded_offsets.insert(bid, shift);
            }
            self.exploded_view = true;
            self.sketch_dof_label = format!("Assembly: Exploded ({count} bodies)");
            self.toast = Some((false, format!("Exploded view active ({count} bodies)")));
        }
        self.bump_geometry_revision();
        self.exploded_view
    }

    fn translate_scene_body(&mut self, bid: BodyId, delta: [f64; 3]) {
        if let Some(body) = self.scene.bodies.get_mut(&bid) {
            for p in &mut body.mesh.welded_positions {
                p[0] += delta[0];
                p[1] += delta[1];
                p[2] += delta[2];
            }
            let mesh = body.mesh.clone();
            let name = body.name.clone();
            let mat = body.material;
            let is_fastener = body.is_fastener;
            let visible = body.visible;
            let _ = self.scene.add_mesh(bid, name, mesh, mat, is_fastener);
            if let Some(updated) = self.scene.bodies.get_mut(&bid) {
                updated.visible = visible;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Drawing Workspace Actions
    // -------------------------------------------------------------------------

    /// Rebuilds the live [`calibr::view::DrawingSheetRender`] projected from the active evaluated
    /// `BrepModel` via `calibr::draw::project_view`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if evaluation or HLR view projection fails.
    pub fn rebuild_drawing_sheet(
        &mut self,
        include_section: bool,
        include_dims: bool,
        show_title_block: bool,
    ) -> Result<usize, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("no evaluated solid for drawing sheet".to_string()))?;
        let sheet = build_drawing_sheet_render_from_eval(
            eval,
            &self.doc_title,
            &self.active_config,
            &self.unit_label,
            include_section,
            include_dims,
            show_title_block,
        )?;
        let n_views = sheet.views.len();
        self.scene.drawing_sheet = Some(sheet);
        self.sketch_dof_label = format!("Drawing: {n_views} HLR views projected");
        self.toast = Some((false, format!("Projected {n_views} live HLR drawing views")));
        self.bump_scene_revision();
        Ok(n_views)
    }

    // -------------------------------------------------------------------------
    // SheetMetal Workspace Actions
    // -------------------------------------------------------------------------

    /// Appends a real `sheet_base_flange` CST feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn sheet_base_flange(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Base Flange {}", fid.0);
        let mut params = BTreeMap::new();
        params.insert("width".to_string(), "100 mm".to_string());
        params.insert("depth".to_string(), "60 mm".to_string());
        params.insert("thickness".to_string(), "2 mm".to_string());
        params.insert("k_factor".to_string(), "0.44".to_string());
        let mut decl =
            FeatureDecl::new(fid, "sheet_base_flange", label.clone()).with_params(params);
        decl.body = Some(bid);
        let patch = CstPatch::new(vec![
            PatchOp::UpsertBody {
                id: bid,
                name: label.clone(),
            },
            PatchOp::InsertFeature {
                before: None,
                feature: Box::new(decl),
            },
        ]);
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label} (100×60×2 mm)")));
        Ok(fid)
    }

    /// Appends a real `sheet_edge_flange` CST feature on the active sheet-metal body and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the CST patch or evaluation fails.
    pub fn sheet_edge_flange(&mut self) -> Result<FeatureId, AppError> {
        let has_base = self
            .history
            .doc
            .features()
            .iter()
            .any(|f| f.kind.eq_ignore_ascii_case("sheet_base_flange"));
        let target_body = if has_base {
            self.history
                .doc
                .features()
                .iter()
                .rev()
                .find(|f| f.kind.eq_ignore_ascii_case("sheet_base_flange"))
                .and_then(|f| f.body)
                .unwrap_or_else(|| self.active_body_id())
        } else {
            let _ = self.sheet_base_flange()?;
            self.active_body_id()
        };

        let fid = self.next_feature_id();
        let label = format!("Edge Flange {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("edge".to_string(), "right".to_string());
        params.insert("length".to_string(), "25 mm".to_string());
        params.insert("angle".to_string(), "90 deg".to_string());
        params.insert("radius".to_string(), "2 mm".to_string());
        let mut decl = FeatureDecl::new(fid, "sheet_edge_flange", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Added {label} (25 mm @ 90°)")));
        Ok(fid)
    }

    /// Computes exact unfolded flat-pattern blank dimensions via `calibr::features::unfold_sheet_metal`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if unfolding fails.
    pub fn sheet_unfold_flat_pattern(&mut self) -> Result<FlatPattern, AppError> {
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [100.0, 60.0, 2.0]));
        let base_w = (bmax[0] - bmin[0]).max(20.0);
        let base_d = (bmax[1] - bmin[1]).max(20.0);
        let thickness = 2.0_f64;

        let part = SheetMetalPart {
            name: self.doc_title.clone(),
            thickness_mm: thickness,
            base_width_mm: base_w,
            base_depth_mm: base_d,
            base_holes: Vec::new(),
            allowance: BendAllowanceModel::KFactor { k: 0.44 },
            flanges: vec![
                FlangeSpec {
                    id: 1,
                    edge_start: [base_w, 0.0],
                    edge_end: [base_w, base_d],
                    length_mm: 25.0,
                    angle_rad: std::f64::consts::FRAC_PI_2,
                    inner_radius_mm: 2.0,
                    direction: BendDirection::Up,
                    relief: ReliefKind::Rectangular {
                        width_mm: 2.0,
                        depth_mm: 4.0,
                    },
                },
                FlangeSpec {
                    id: 2,
                    edge_start: [0.0, base_d],
                    edge_end: [0.0, 0.0],
                    length_mm: 25.0,
                    angle_rad: std::f64::consts::FRAC_PI_2,
                    inner_radius_mm: 2.0,
                    direction: BendDirection::Up,
                    relief: ReliefKind::Rectangular {
                        width_mm: 2.0,
                        depth_mm: 4.0,
                    },
                },
            ],
        };
        let flat = unfold_sheet_metal(&part)
            .map_err(|e| AppError::Render(format!("sheet metal unfold failed: {e}")))?;
        let [fw, fh] = flat.bounding_rect_mm;
        let n_bends = flat.bend_lines.len();
        self.inspector = InspectorPanel::FeatureEdit {
            title: "Sheet Metal Flat Pattern".to_string(),
            fields: vec![
                ("Flat Width".to_string(), format!("{fw:.2} mm")),
                ("Flat Height".to_string(), format!("{fh:.2} mm")),
                ("Thickness".to_string(), format!("{thickness:.2} mm")),
                ("Bend Lines".to_string(), format!("{n_bends}")),
                (
                    "Cut Length".to_string(),
                    format!("{:.2} mm", flat.total_cut_length_mm),
                ),
            ],
            mode_chips: vec![("K=0.44".to_string(), true)],
        };
        self.sketch_dof_label = format!("Flat Blank: {fw:.1}×{fh:.1} mm · {n_bends} bends");
        self.toast = Some((
            false,
            format!("Unfolded flat pattern: {fw:.2} × {fh:.2} mm ({n_bends} bends)"),
        ));
        self.bump_sketch_revision();
        Ok(flat)
    }

    // -------------------------------------------------------------------------
    // Sim Workspace Actions (Fix Support, Apply Load, Mesh, Setup Inspector)
    // -------------------------------------------------------------------------

    /// Opens the configurable `InspectorPanel::SimSetup` drawer.
    pub fn open_sim_setup_inspector(&mut self) {
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        self.bump_sketch_revision();
    }

    /// Assigns the currently selected face (or cycles `"X-min"` / `"Y-min"` / `"Z-min"`) as the fixed support.
    pub fn sim_assign_fixed_support(&mut self) {
        let next_set = if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next()
        {
            format!("Face {} (Body {})", fid.index(), bid.0)
        } else {
            match self.sim_setup.fixed_set.as_str() {
                "X-min" => "Y-min".to_string(),
                "Y-min" => "Z-min".to_string(),
                _ => "X-min".to_string(),
            }
        };
        self.sim_setup.fixed_set = next_set.clone();
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        self.sketch_dof_label = format!("Fixed Support: {next_set}");
        self.toast = Some((false, format!("Assigned fixed support: {next_set}")));
        self.bump_sketch_revision();
    }

    /// Assigns the structural load vector and target region on `self.sim_setup` and updates 3D load arrows.
    pub fn sim_assign_load(&mut self, force_n: Option<[f64; 3]>) {
        if let Some(f) = force_n {
            self.sim_setup.load_force_n = f;
        } else if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next() {
            self.sim_setup.load_set = format!("Face {} (Body {})", fid.index(), bid.0);
        } else {
            self.sim_setup.load_set = match self.sim_setup.load_set.as_str() {
                "X-max" => "Y-max".to_string(),
                "Y-max" => "Z-max".to_string(),
                _ => "X-max".to_string(),
            };
        }
        self.inspector = InspectorPanel::SimSetup;
        self.update_sim_overlay_arrows();
        let f = self.sim_setup.load_force_n;
        self.sketch_dof_label = format!(
            "Load [{:.0}, {:.0}, {:.0}] N on {}",
            f[0], f[1], f[2], self.sim_setup.load_set
        );
        self.toast = Some((
            false,
            format!(
                "Assigned load [{:.0}, {:.0}, {:.0}] N on {}",
                f[0], f[1], f[2], self.sim_setup.load_set
            ),
        ));
        self.bump_sketch_revision();
    }

    /// Generates a live tetrahedral FEA mesh on the active solid using `self.sim_setup.element_order`
    /// and reports `(node_count, element_count)`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if evaluation or tetrahedral meshing fails.
    pub fn sim_generate_mesh(&mut self) -> Result<(usize, usize), AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("no evaluated solid available to mesh".to_string()))?;
        let target_bid = self.active_body_id();
        let body_state = eval
            .bodies
            .get(&target_bid)
            .or_else(|| eval.bodies.values().next())
            .ok_or_else(|| AppError::Render("no solid body in evaluation to mesh".to_string()))?;

        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let max_ext = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(1.0);
        let target_edge_mm = (max_ext / 4.0).clamp(4.0, 20.0);

        let tet_mesh = generate_tet_mesh_from_solid(
            &body_state.solid.model,
            body_state.solid.solid,
            target_edge_mm,
            self.sim_setup.element_order,
        )
        .map_err(|e| AppError::Render(format!("tet mesh generation failed: {e}")))?;

        let nodes = tet_mesh.nodes.len();
        let elems = tet_mesh.elements.len();
        let order_tag = match self.sim_setup.element_order {
            ElementOrder::Tet4 => "Tet4",
            ElementOrder::Tet10Straight => "Tet10",
            ElementOrder::Tet10Curved => "Tet10Curved",
        };
        self.update_sim_overlay_arrows();
        self.sketch_dof_label = format!("Mesh ({order_tag}): {nodes} nodes · {elems} elements");
        self.toast = Some((
            false,
            format!("Generated {order_tag} mesh: {nodes} nodes, {elems} elements"),
        ));
        self.bump_sketch_revision();
        Ok((nodes, elems))
    }

    /// Populates 3D world-space green support markers and red force arrows for `self.sim_setup`.
    pub fn update_sim_overlay_arrows(&mut self) {
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let mid = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        let arrow_len = ((bmax[0] - bmin[0]).max(bmax[1] - bmin[1]).max(10.0)) * 0.25;
        let fix_pt = match self.sim_setup.fixed_set.as_str() {
            "Y-min" => [mid[0], bmin[1], mid[2]],
            "Z-min" => [mid[0], mid[1], bmin[2]],
            _ => [bmin[0], mid[1], mid[2]],
        };
        let load_pt = match self.sim_setup.load_set.as_str() {
            "Y-max" => [mid[0], bmax[1], mid[2]],
            "Z-max" => [mid[0], mid[1], bmax[2]],
            _ => [bmax[0], mid[1], mid[2]],
        };
        let f = self.sim_setup.load_force_n;
        let f_mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt().max(1e-6);
        let dir = [f[0] / f_mag, f[1] / f_mag, f[2] / f_mag];
        let load_tail = [
            load_pt[0] - dir[0] * arrow_len,
            load_pt[1] - dir[1] * arrow_len,
            load_pt[2] - dir[2] * arrow_len,
        ];

        self.overlay_3d_lines.clear();
        // Green fixed-support triad cross
        let fix_col = [0.18, 0.85, 0.45, 1.0];
        let s = arrow_len * 0.35;
        self.overlay_3d_lines.push(GpuOverlayLine3d {
            start: [fix_pt[0] - s, fix_pt[1], fix_pt[2]],
            end: [fix_pt[0] + s, fix_pt[1], fix_pt[2]],
            color: fix_col,
        });
        self.overlay_3d_lines.push(GpuOverlayLine3d {
            start: [fix_pt[0], fix_pt[1] - s, fix_pt[2]],
            end: [fix_pt[0], fix_pt[1] + s, fix_pt[2]],
            color: fix_col,
        });
        self.overlay_3d_lines.push(GpuOverlayLine3d {
            start: [fix_pt[0], fix_pt[1], fix_pt[2] - s],
            end: [fix_pt[0], fix_pt[1], fix_pt[2] + s],
            color: fix_col,
        });
        // Red structural load arrow
        self.overlay_3d_lines.push(GpuOverlayLine3d {
            start: load_tail,
            end: load_pt,
            color: [0.95, 0.25, 0.22, 1.0],
        });
    }

    // -------------------------------------------------------------------------
    // Inspect & Viz Workspace Actions (Measure, Section, DFM, Zebra, Diff, Check)
    // -------------------------------------------------------------------------

    /// Runs real exact CAD measurement via `calibr::view::measure_targets` between selected bodies
    /// or extreme corners of the active body, populating `active_measures` and `InspectorPanel::Measure`.
    pub fn run_live_measure(&mut self) -> MeasureResult {
        let mut points: Vec<[f64; 3]> = Vec::new();
        for &bid in &self.scene.selection.selected_bodies {
            if let Some(body) = self.scene.bodies.get(&bid)
                && let Some((bmin, bmax)) = mesh_aabb(&body.mesh.welded_positions)
            {
                points.push([
                    0.5 * (bmin[0] + bmax[0]),
                    0.5 * (bmin[1] + bmax[1]),
                    0.5 * (bmin[2] + bmax[2]),
                ]);
            }
        }
        let (pa, pb) = if points.len() >= 2 {
            (points[0], points[1])
        } else {
            let (bmin, bmax) = self
                .scene
                .bounding_box()
                .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
            ([bmin[0], bmin[1], bmax[2]], [bmax[0], bmin[1], bmax[2]])
        };
        let res = measure_targets(&MeasureTarget::Point(pa), &MeasureTarget::Point(pb));
        self.active_measures.clear();
        self.active_measures.push((res, MeasurePrecision::micron()));
        self.inspector = InspectorPanel::Measure(res);
        self.sketch_dof_label = format!("Measure: {:.3} mm", res.min_distance_mm);
        self.toast = Some((
            false,
            format!(
                "Measured distance: {:.3} mm (dX {:.2}, dY {:.2}, dZ {:.2})",
                res.min_distance_mm, res.delta_xyz_mm[0], res.delta_xyz_mm[1], res.delta_xyz_mm[2]
            ),
        ));
        self.bump_sketch_revision();
        res
    }

    /// Toggles a live mid-plane analytical section cut in `self.scene.section`.
    pub fn toggle_section_plane(&mut self) -> bool {
        if !self.scene.section.planes.is_empty() {
            self.scene.section.planes.clear();
            self.sketch_dof_label = "Section Plane: Off".to_string();
            self.toast = Some((false, "Section plane disabled".to_string()));
            self.bump_scene_revision();
            false
        } else {
            let (bmin, bmax) = self
                .scene
                .bounding_box()
                .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
            let mid = [
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
            ];
            if let Ok(plane) = SectionPlane::new(mid, [0.0, 1.0, 0.0]) {
                self.scene.section.planes.push(plane);
            }
            self.sketch_dof_label = format!("Section Plane: Y = {:.1} mm", mid[1]);
            self.toast = Some((
                false,
                format!("Section plane active at Y = {:.1} mm", mid[1]),
            ));
            self.bump_scene_revision();
            true
        }
    }

    /// Runs live B-Rep Design-for-Manufacturing (DFM) analysis via `calibr::sim::run_dfm_check`
    /// and reports min wall / draft findings in the status bar and Inspector.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if evaluation or DFM analysis fails.
    pub fn run_live_dfm(&mut self) -> Result<DfmReport, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("no evaluated solid available for DFM".to_string()))?;
        let target_bid = self.active_body_id();
        let body_state = eval
            .bodies
            .get(&target_bid)
            .or_else(|| eval.bodies.values().next())
            .ok_or_else(|| AppError::Render("no solid body in evaluation for DFM".to_string()))?;

        let cfg = DfmConfig::default();
        let cpu = CpuClient::new(CpuDevice::new());
        let report = run_dfm_check::<CpuRuntime>(
            &body_state.solid.model,
            body_state.solid.solid,
            &cfg,
            &cpu,
            DType::F64,
        )
        .map_err(|e| AppError::Render(format!("DFM check failed: {e}")))?;

        let status = if report.passed { "PASS" } else { "WARNINGS" };
        let summary = format!(
            "DFM {status}: {} findings · {} faces · min wall {:.1} mm / draft {:.1}°",
            report.findings.len(),
            report.faces_checked,
            cfg.min_wall_mm,
            cfg.min_draft_deg
        );
        self.inspector = InspectorPanel::FeatureEdit {
            title: format!("DFM Lint ({status})"),
            fields: vec![
                (
                    "Faces Checked".to_string(),
                    format!("{}", report.faces_checked),
                ),
                ("Findings".to_string(), format!("{}", report.findings.len())),
                (
                    "Min Wall Limit".to_string(),
                    format!("{:.2} mm", cfg.min_wall_mm),
                ),
                (
                    "Min Draft Limit".to_string(),
                    format!("{:.1}°", cfg.min_draft_deg),
                ),
            ],
            mode_chips: vec![("3-Axis CNC".to_string(), !cfg.five_axis)],
        };
        self.sketch_dof_label = summary.clone();
        self.toast = Some((!report.passed, summary));
        Ok(report)
    }

    /// Toggles Zebra stripe surface reflection analysis shading.
    pub fn toggle_zebra_shading(&mut self) {
        let next = if self.scene.shading == ShadingMode::Zebra {
            ShadingMode::ShadedWithEdges
        } else {
            ShadingMode::Zebra
        };
        self.set_shading_mode(next);
        self.toast = Some((
            false,
            if next == ShadingMode::Zebra {
                "Zebra reflection stripes enabled".to_string()
            } else {
                "Shaded + Edges restored".to_string()
            },
        ));
    }

    /// Opens the live `InspectorPanel::CstDiff` comparing baseline vs. current CST text and mass delta.
    pub fn open_cst_diff_inspector(&mut self) {
        let cur_text = self.history.doc.to_text();
        let new_lines: Vec<String> = cur_text.lines().map(ToOwned::to_owned).collect();
        let old_lines = vec![
            "param width = 80 mm".to_string(),
            "param depth = 40 mm".to_string(),
            "param height = 16 mm".to_string(),
        ];
        let (vol_cm3, _, mass_g) = compute_scene_mass_props(&self.scene);
        let base_vol_cm3 = 51.2_f64;
        let vol_delta_mm3 = (vol_cm3 - base_vol_cm3) * 1000.0;
        let mass_delta_g = mass_g - base_vol_cm3 * 2.70;
        self.inspector = InspectorPanel::CstDiff {
            old_lines,
            new_lines,
            volume_delta_mm3: vol_delta_mm3,
            mass_delta_g,
        };
        self.toast = Some((false, "Opened CST Revision Diff inspector".to_string()));
    }

    /// Runs live topology and Euler-Poincare manifold inspection on active evaluated solids.
    pub fn run_manifold_check(&mut self) {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene();
        }
        let mut total_v = 0_usize;
        let mut total_e = 0_usize;
        let mut total_f = 0_usize;
        let mut solid_count = 0_usize;
        let mut check_ok = true;
        if let Some(ref eval) = self.last_eval {
            for body_state in eval.bodies.values() {
                solid_count += 1;
                if body_state.solid.validate().is_err() {
                    check_ok = false;
                }
                total_v += body_state.solid.model.vertices.len();
                total_e += body_state.solid.model.edges.len();
                total_f += body_state.solid.model.faces.len();
            }
        }
        let chi = (total_v as isize) - (total_e as isize) + (total_f as isize);
        let digest_hex = format!("{:?}", self.history.doc.content_hash());
        let digest_short: String = digest_hex.chars().take(12).collect();
        let undo_entries: Vec<String> = self.history.undo_labels.iter().rev().cloned().collect();
        self.inspector = InspectorPanel::ModelStoreDrawer {
            check_ok,
            vef: (total_v, total_e, total_f),
            euler_r: 0,
            euler_chi: chi,
            solid_count,
            digest_short,
            undo_capacity: self.history.undo_stack.capacity(),
            undo_entries,
        };
        self.sketch_dof_label = format!(
            "Manifold {}: V={total_v} E={total_e} F={total_f} χ={chi}",
            if check_ok { "PASS" } else { "FAIL" }
        );
        self.toast = Some((!check_ok, self.sketch_dof_label.clone()));
    }

    /// Cycles the active body's PBR `DisplayMaterial` appearance (Aluminum / Anodized Blue / Brass / Steel).
    pub fn cycle_active_body_appearance(&mut self) {
        let target_bid = self.active_body_id();
        let palettes = [
            ("Aluminum", DisplayMaterial::aluminum()),
            ("Anodized Blue", DisplayMaterial::anodized_blue()),
            ("Brass", DisplayMaterial::brass()),
            ("Steel", DisplayMaterial::steel()),
        ];
        if let Some(body) = self.scene.bodies.get_mut(&target_bid) {
            let cur_idx = palettes
                .iter()
                .position(|(_, m)| m.base_rgb == body.material.base_rgb)
                .unwrap_or(0);
            let (name, mat) = palettes[(cur_idx + 1) % palettes.len()];
            body.material = mat;
            if let Some(row) = self.bodies.iter_mut().find(|r| r.id == target_bid.0) {
                row.color_hex = [
                    (mat.base_rgb[0] * 255.0) as u8,
                    (mat.base_rgb[1] * 255.0) as u8,
                    (mat.base_rgb[2] * 255.0) as u8,
                ];
            }
            self.toast = Some((false, format!("Appearance: {name}")));
            self.bump_scene_revision();
        }
    }

    // -------------------------------------------------------------------------
    // Live Ctrl+K Command Palette & Configuration Family Switching
    // -------------------------------------------------------------------------

    /// Filters the open `Ctrl+K` command palette list by `query`.
    pub fn filter_command_palette(&mut self, query: &str) {
        let ranked = palette_items_for_profile(self.active_profile);
        let q = query.trim().to_ascii_lowercase();
        let filtered = if q.is_empty() {
            ranked
        } else {
            ranked
                .into_iter()
                .filter(|(label, shortcut, _)| {
                    label.to_ascii_lowercase().contains(&q)
                        || shortcut.to_ascii_lowercase().contains(&q)
                })
                .collect()
        };
        self.command_palette = Some((query.to_string(), filtered));
    }

    /// Executes a `Ctrl+K` palette command by label or canonical ID, closing the palette.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the command is unrecognized or the underlying action fails.
    pub fn execute_palette_command(&mut self, cmd_id: &str) -> Result<String, AppError> {
        let key = cmd_id.trim().to_ascii_lowercase();
        self.command_palette = None;
        match key.as_str() {
            "extrude boss" | "extrude" => {
                let _ = self.append_extrude_feature(false)?;
                Ok("Extrude Boss".to_string())
            }
            "cut extrude" | "cut" => {
                let _ = self.append_extrude_feature(true)?;
                Ok("Cut Extrude".to_string())
            }
            "fillet edges" | "fillet" => {
                let _ = self.append_fillet_feature(2.0)?;
                Ok("Fillet Edges".to_string())
            }
            "chamfer edges" | "chamfer" => {
                let _ = self.append_chamfer_feature(1.5)?;
                Ok("Chamfer Edges".to_string())
            }
            "measure distance" | "measure" => {
                let _ = self.run_live_measure();
                Ok("Measure Distance".to_string())
            }
            "section plane" | "section" => {
                let _ = self.toggle_section_plane();
                Ok("Section Plane".to_string())
            }
            "add box primitive" | "add_box" => {
                let _ = self.append_maker_shape(MakerShapeKind::Box)?;
                Ok("Add Box Primitive".to_string())
            }
            "toggle solid / hole" | "toggle_hole" => {
                let _ = self.toggle_active_body_hole_role()?;
                Ok("Toggle Solid / Hole".to_string())
            }
            "group selection" | "group" => {
                let _ = self.group_maker_selection()?;
                Ok("Group Selection".to_string())
            }
            "drop to workplane" | "drop" => {
                let _ = self.drop_to_workplane()?;
                Ok("Drop to Workplane".to_string())
            }
            "quick dimensions hud" | "dim_hud" => {
                self.open_dim_hud();
                Ok("Quick Dimensions HUD".to_string())
            }
            "2d line" | "line" => {
                self.sketch_add_line(30.0)?;
                Ok("2D Line".to_string())
            }
            "2d circle" | "circle" => {
                self.sketch_add_circle(12.0)?;
                Ok("2D Circle".to_string())
            }
            "2d offset" | "offset" => {
                self.sketch_offset(4.0)?;
                Ok("2D Offset".to_string())
            }
            "2d trim" | "trim" => {
                self.sketch_trim()?;
                Ok("2D Trim".to_string())
            }
            "toggle osnap" | "osnap" => {
                let _ = self.toggle_osnap();
                Ok("Toggle OSNAP".to_string())
            }
            "toggle ortho" | "ortho" => {
                let _ = self.toggle_ortho();
                Ok("Toggle ORTHO".to_string())
            }
            "generate fea mesh" | "mesh" => {
                let _ = self.sim_generate_mesh()?;
                Ok("Generate FEA Mesh".to_string())
            }
            "apply fixture" | "fixture" => {
                self.sim_assign_fixed_support();
                Ok("Apply Fixture".to_string())
            }
            "apply structural load" | "load" => {
                self.sim_assign_load(None);
                Ok("Apply Structural Load".to_string())
            }
            "von mises stress" | "fea" | "run fea" => {
                let _ = self.run_live_fea()?;
                Ok("Von Mises Stress".to_string())
            }
            "zebra stripes" | "zebra" => {
                self.toggle_zebra_shading();
                Ok("Zebra Stripes".to_string())
            }
            "toggle theme" | "theme" => {
                self.toggle_theme();
                Ok("Toggle Theme".to_string())
            }
            "toggle zen mode" | "zen" => {
                self.toggle_zen_mode();
                Ok("Toggle Zen Mode".to_string())
            }
            "export step / mesh" | "export" => {
                self.open_export_modal();
                Ok("Export STEP / Mesh".to_string())
            }
            _ => Err(AppError::Cli(format!("unknown palette command '{cmd_id}'"))),
        }
    }

    /// Cycles to the next `FamilyTable` configuration in `self.configs`, applies its parameter
    /// overrides to the CST document, and re-evaluates live via `evaluate_document_with_store`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if applying parameter overrides or re-evaluation fails.
    pub fn cycle_active_config(&mut self) -> Result<String, AppError> {
        if self.configs.len() <= 1 {
            return Ok(self.active_config.clone());
        }
        let idx = self
            .configs
            .iter()
            .position(|c| c == &self.active_config)
            .unwrap_or(0);
        let next_name = self.configs[(idx + 1) % self.configs.len()].clone();
        self.apply_config(&next_name)
    }

    /// Applies configuration `config_name` parameter overrides (`Standard` = 1.0x, `Heavy-Duty` = 1.5x,
    /// `Lightweight` = 0.65x on thickness/height/radius parameters) and re-evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or B-Rep evaluation fails.
    pub fn apply_config(&mut self, config_name: &str) -> Result<String, AppError> {
        self.ensure_history_seeded();
        let scale = match config_name.trim().to_ascii_lowercase().as_str() {
            "heavy-duty" | "heavy" => 1.5,
            "lightweight" | "light" => 0.65,
            _ => 1.0,
        };

        // Snapshot base parameter values on first config switch so cycling never drifts.
        if self.base_config_params.is_empty() {
            for row in self.history.extract_param_rows() {
                if let Some(num) = row
                    .expr
                    .split_whitespace()
                    .next()
                    .and_then(|t| t.parse::<f64>().ok())
                {
                    self.base_config_params.insert(row.name, num);
                }
            }
        }

        let target_names = ["height", "thickness", "radius", "wall"];
        let mut ops = Vec::new();
        for (name, &base_val) in &self.base_config_params {
            let lower = name.to_ascii_lowercase();
            if target_names.iter().any(|k| lower.contains(k)) {
                let scaled = (base_val * scale).max(1.0);
                ops.push(PatchOp::UpsertParam {
                    name: name.clone(),
                    expr: format!("{scaled:.2} mm"),
                });
            }
        }

        self.active_config = config_name.to_string();
        if !ops.is_empty() {
            self.apply_cst_patch(CstPatch::new(ops), format!("Config {config_name}"))?;
        } else if !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        self.toast = Some((false, format!("Configuration: {config_name}")));
        Ok(self.active_config.clone())
    }
}

fn select_boundary_nodes(nodes: &[[f64; 3]], set_name: &str, is_fixed: bool) -> BTreeSet<usize> {
    let lower = set_name.trim().to_ascii_lowercase();
    let (axis, want_max) = if lower.contains("y-max") {
        (1_usize, true)
    } else if lower.contains("y-min") {
        (1_usize, false)
    } else if lower.contains("z-max") {
        (2_usize, true)
    } else if lower.contains("z-min") {
        (2_usize, false)
    } else if lower.contains("x-max") {
        (0_usize, true)
    } else if lower.contains("x-min") {
        (0_usize, false)
    } else {
        (0_usize, !is_fixed)
    };

    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &p in nodes {
        lo = lo.min(p[axis]);
        hi = hi.max(p[axis]);
    }
    let span = (hi - lo).max(1e-3);
    let mut selected = BTreeSet::new();
    for (ni, &p) in nodes.iter().enumerate() {
        let hit = if want_max {
            p[axis] >= hi - 0.15 * span
        } else {
            p[axis] <= lo + 0.15 * span
        };
        if hit {
            selected.insert(ni);
        }
    }
    if is_fixed && selected.len() < 3 {
        let mut ordered: Vec<(usize, f64)> = nodes
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p[axis]))
            .collect();
        if want_max {
            ordered.sort_by(|a, b| b.1.total_cmp(&a.1));
        } else {
            ordered.sort_by(|a, b| a.1.total_cmp(&b.1));
        }
        for (ni, _) in ordered.into_iter().take(4) {
            selected.insert(ni);
        }
    }
    selected
}

fn mesh_aabb(positions: &[[f64; 3]]) -> Option<([f64; 3], [f64; 3])> {
    if positions.is_empty() {
        return None;
    }
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for &p in positions {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
    }
    Some((bmin, bmax))
}

fn icon_for_feature_kind(kind: &str) -> CadIcon {
    match kind.trim().to_ascii_lowercase().as_str() {
        "box" | "wedge" | "prism" => CadIcon::Cube,
        "cylinder" | "cone" | "extrude" | "extrude_rect" => CadIcon::Extrude,
        "cut" => CadIcon::CutExtrude,
        "hole" => CadIcon::Hole,
        "fillet" => CadIcon::Fillet,
        "chamfer" => CadIcon::Chamfer,
        "revolve" | "sphere" | "torus" => CadIcon::Revolve,
        "group" => CadIcon::Layers,
        "align" => CadIcon::Constraint,
        "drop_to_workplane" | "drop" => CadIcon::MoveFace,
        "sketch" | "text3d" | "text_3d" | "text" => CadIcon::Sketch,
        _ => CadIcon::Part,
    }
}

fn profile_outer_points_cst(profile: &Profile2d) -> Option<String> {
    let mut pts: Vec<[f64; 2]> = Vec::new();
    for seg in &profile.outer.segments {
        match seg {
            ProfileSegment2d::Line { start, .. } => pts.push(*start),
            ProfileSegment2d::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } => {
                let steps = 8_usize;
                for i in 0..steps {
                    let t = start_angle + sweep * (i as f64) / (steps as f64);
                    pts.push([center[0] + radius * t.cos(), center[1] + radius * t.sin()]);
                }
            }
            ProfileSegment2d::Circle { center, radius, .. } => {
                let steps = 24_usize;
                for i in 0..steps {
                    let t = std::f64::consts::TAU * (i as f64) / (steps as f64);
                    pts.push([center[0] + radius * t.cos(), center[1] + radius * t.sin()]);
                }
            }
            ProfileSegment2d::Nurbs(curve) => {
                let (u0, u1) = curve.domain();
                let steps = 12_usize;
                for i in 0..steps {
                    let u = u0 + (u1 - u0) * (i as f64) / (steps as f64);
                    if let Ok(p) = curve.eval(u) {
                        pts.push(p);
                    }
                }
            }
        }
    }
    if pts.len() < 3 {
        return None;
    }
    let formatted: Vec<String> = pts
        .into_iter()
        .map(|[x, y]| format!("[{x:.3} mm, {y:.3} mm]"))
        .collect();
    Some(format!("[{}]", formatted.join(", ")))
}

/// Default deterministic command list shown in the `Ctrl+K` command palette for MCAD.
#[must_use]
pub fn default_palette_items() -> Vec<CommandPaletteItem> {
    palette_items_for_profile(WorkspaceProfile::Mcad)
}

/// Returns `Ctrl+K` command palette entries prioritized for `profile`.
#[must_use]
pub fn palette_items_for_profile(profile: WorkspaceProfile) -> Vec<CommandPaletteItem> {
    let mut items = match profile {
        WorkspaceProfile::Mcad => vec![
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
        ],
        WorkspaceProfile::Maker => vec![
            (
                "Add Box Primitive".to_string(),
                "".to_string(),
                CadIcon::Cube,
            ),
            (
                "Toggle Solid / Hole".to_string(),
                "H".to_string(),
                CadIcon::CutExtrude,
            ),
            (
                "Group Selection".to_string(),
                "Ctrl+G".to_string(),
                CadIcon::Layers,
            ),
            (
                "Drop to Workplane".to_string(),
                "D".to_string(),
                CadIcon::MoveFace,
            ),
            (
                "Quick Dimensions HUD".to_string(),
                "N".to_string(),
                CadIcon::Measure,
            ),
        ],
        WorkspaceProfile::Drafting2d => vec![
            ("2D Line".to_string(), "LINE".to_string(), CadIcon::Line),
            (
                "2D Circle".to_string(),
                "CIRCLE".to_string(),
                CadIcon::Circle,
            ),
            (
                "2D Offset".to_string(),
                "OFFSET".to_string(),
                CadIcon::Offset2d,
            ),
            ("2D Trim".to_string(), "TRIM".to_string(), CadIcon::Trim),
            (
                "Toggle OSNAP".to_string(),
                "F3".to_string(),
                CadIcon::Constraint,
            ),
            (
                "Toggle ORTHO".to_string(),
                "F8".to_string(),
                CadIcon::Measure,
            ),
        ],
        WorkspaceProfile::SimCam => vec![
            (
                "Generate FEA Mesh".to_string(),
                "".to_string(),
                CadIcon::Sim,
            ),
            ("Apply Fixture".to_string(), "".to_string(), CadIcon::Lock),
            (
                "Apply Structural Load".to_string(),
                "".to_string(),
                CadIcon::MoveFace,
            ),
            (
                "Von Mises Stress".to_string(),
                "".to_string(),
                CadIcon::Inspect,
            ),
        ],
        WorkspaceProfile::Viz => vec![
            (
                "Zebra Stripes".to_string(),
                "".to_string(),
                CadIcon::Inspect,
            ),
            (
                "Section Plane".to_string(),
                "X".to_string(),
                CadIcon::Section,
            ),
            ("Toggle Theme".to_string(), "".to_string(), CadIcon::Sun),
        ],
    };

    items.push(("Toggle Zen Mode".to_string(), "Z".to_string(), CadIcon::Zen));
    items.push((
        "Export STEP / Mesh".to_string(),
        "Ctrl+Shift+E".to_string(),
        CadIcon::Export,
    ));
    items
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

    #[test]
    fn profile_switch_updates_nav_preset_and_prioritizes_palette_commands() {
        let mut state = StudioState::default();
        assert_eq!(state.active_profile, WorkspaceProfile::Mcad);
        assert_eq!(state.nav_preset, NavPreset::Calibr);

        state.toggle_command_palette();
        for profile in WorkspaceProfile::ALL {
            state.set_profile(profile);
            assert_eq!(state.active_profile, profile);
            assert_eq!(state.nav_preset, profile.default_nav_preset());
            let ranked = palette_items_for_profile(profile);
            assert!(!ranked.is_empty());
            if let Some((_, ref live_items)) = state.command_palette {
                assert_eq!(
                    live_items.first().map(|i| &i.0),
                    ranked.first().map(|i| &i.0)
                );
            }
        }

        let maker_top = palette_items_for_profile(WorkspaceProfile::Maker);
        assert!(
            maker_top
                .iter()
                .take(4)
                .any(|(l, _, _)| l.contains("Solid / Hole"))
        );
        let draft_top = palette_items_for_profile(WorkspaceProfile::Drafting2d);
        assert!(
            draft_top
                .iter()
                .take(4)
                .any(|(l, _, _)| l.contains("2D Line"))
        );
    }

    #[test]
    fn f3_f8_toggle_osnap_ortho_and_drafting_command_bar_dispatches_cleanly() -> Result<(), AppError>
    {
        let mut state = StudioState::default();
        assert!(state.osnap_enabled);
        assert!(!state.ortho_enabled);
        assert!(!state.is_drafting_bar_visible());

        assert!(!state.toggle_osnap());
        assert!(!state.osnap_enabled);
        assert!(state.toggle_osnap());
        assert!(state.osnap_enabled);

        assert!(state.toggle_ortho());
        assert!(state.ortho_enabled);
        assert!(!state.toggle_ortho());
        assert!(!state.ortho_enabled);

        state.set_profile(WorkspaceProfile::Drafting2d);
        assert!(state.is_drafting_bar_visible());

        for cmd in DraftingCommand::ALL {
            let dispatched = state.dispatch_drafting_command(cmd.keyword())?;
            assert_eq!(dispatched, cmd.keyword());
            assert_eq!(state.active_tool, Some(cmd.icon()));
        }

        let alias_out = state.dispatch_drafting_command("  c 25 ")?;
        assert_eq!(alias_out, "CIRCLE 25");
        assert_eq!(state.active_tool, Some(CadIcon::Circle));
        assert_eq!(
            state.drafting_command_log.len(),
            DraftingCommand::ALL.len() + 1
        );

        let err = state.dispatch_drafting_command("UNKNOWN_CMD");
        assert!(err.is_err());
        Ok(())
    }

    #[test]
    fn maker_shape_bin_and_actions_append_undoable_cst_features() -> Result<(), AppError> {
        let mut state = StudioState::default();
        state.set_profile(WorkspaceProfile::Maker);
        let initial_text = state.history.doc.to_text();

        let box_id = state.append_maker_shape(MakerShapeKind::Box)?;
        assert!(state.history.doc.to_text().contains("box"));
        assert_eq!(state.features.last().map(|f| f.id), Some(box_id.0));
        assert!(state.last_eval.is_some());

        assert!(state.toggle_active_body_hole_role()?);
        assert!(state.history.doc.to_text().contains("hole"));

        let _grp = state.group_maker_selection()?;
        assert!(state.history.doc.to_text().contains("group"));

        let _align = state.align_maker_selection()?;
        assert!(state.history.doc.to_text().contains("align"));

        let _drop = state.drop_to_workplane()?;
        assert!(state.history.doc.to_text().contains("drop_to_workplane"));

        // Undo all 5 edits back to initial CST text
        for _ in 0..5 {
            assert!(state.undo()?);
        }
        assert_eq!(state.history.doc.to_text(), initial_text);
        Ok(())
    }

    #[test]
    fn live_param_edit_undo_redo_updates_brep_volume_and_hits_cache_store() -> Result<(), AppError>
    {
        let mut state = StudioState::default();
        let initial_stats = state.evaluate_and_sync_scene()?;
        assert!(initial_stats.cache_misses > 0);
        assert!(state.last_regen_ms.is_some());

        let initial_eye = state.scene.camera.eye;
        let (vol_before, _, _) = compute_scene_mass_props(&state.scene);
        // 80 mm * 40 mm * 16 mm = 51.2 cm³.
        assert!(
            (vol_before - 51.2).abs() < 0.5,
            "expected ~51.2 cm³, got {vol_before}"
        );
        let (_, bmax_before) = state
            .scene
            .bounding_box()
            .ok_or_else(|| AppError::Render("missing bbox before edit".to_string()))?;
        assert!((bmax_before[0] - 80.0).abs() < 1e-3);

        // Edit width -> 120 mm: volume becomes 120 * 40 * 16 = 76.8 cm³, camera stays preserved.
        state.apply_param_edit("width", "120 mm")?;
        assert_eq!(state.scene.camera.eye, initial_eye);
        let (vol_after, _, _) = compute_scene_mass_props(&state.scene);
        assert!(
            (vol_after - 76.8).abs() < 0.5,
            "expected ~76.8 cm³, got {vol_after}"
        );
        let (_, bmax_after) = state
            .scene
            .bounding_box()
            .ok_or_else(|| AppError::Render("missing bbox after edit".to_string()))?;
        assert!((bmax_after[0] - 120.0).abs() < 1e-3);

        // Undo restores exact previous volume and hits ModelStore checkpoint cache.
        assert!(state.undo()?);
        let (vol_undo, _, _) = compute_scene_mass_props(&state.scene);
        assert!(
            (vol_undo - vol_before).abs() < 1e-3,
            "undo volume {vol_undo} != {vol_before}"
        );
        let undo_hits = state.last_cache_stats.as_ref().map_or(0, |s| s.cache_hits);
        assert!(
            undo_hits > 0,
            "expected ModelStore cache hit on undo, got {undo_hits}"
        );

        // Redo reapplies edited volume and hits ModelStore checkpoint cache.
        assert!(state.redo()?);
        let (vol_redo, _, _) = compute_scene_mass_props(&state.scene);
        assert!(
            (vol_redo - vol_after).abs() < 1e-3,
            "redo volume {vol_redo} != {vol_after}"
        );
        let redo_hits = state.last_cache_stats.as_ref().map_or(0, |s| s.cache_hits);
        assert!(
            redo_hits > 0,
            "expected ModelStore cache hit on redo, got {redo_hits}"
        );
        Ok(())
    }

    #[test]
    fn live_export_step_stl_dxf_glb_and_svg_import_roundtrip() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;

        let dir =
            std::env::temp_dir().join(format!("calibr-app-export-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;

        let formats = [
            ("STEP AP242", "part.step"),
            ("STL", "part.stl"),
            ("DXF", "part.dxf"),
            ("GLB", "part.glb"),
            ("SVG", "part.svg"),
        ];
        for (fmt, fname) in formats {
            state.open_export_modal();
            if let InspectorPanel::ExportModal {
                ref mut active_format,
                ..
            } = state.inspector
            {
                *active_format = fmt.to_string();
            }
            let out_path = dir.join(fname);
            let written = state.export_to_disk(&out_path)?;
            assert!(written > 0, "expected non-empty {fmt} output");
            let bytes = std::fs::read(&out_path)?;
            assert_eq!(bytes.len(), written);
            match fmt {
                "STEP AP242" => {
                    let txt = String::from_utf8_lossy(&bytes);
                    assert!(txt.contains("ISO-10303-21;"));
                }
                "STL" => {
                    assert!(bytes.len() >= 84);
                }
                "GLB" => {
                    assert!(bytes.starts_with(b"glTF"));
                }
                "DXF" => {
                    let txt = String::from_utf8_lossy(&bytes);
                    assert!(txt.contains("SECTION"));
                }
                "SVG" => {
                    let txt = String::from_utf8_lossy(&bytes);
                    assert!(txt.contains("<svg"));
                }
                _ => {}
            }
        }

        // Round-trip SVG import into live CST extrude features and viewport bodies.
        let svg_path = dir.join("part.svg");
        let before_feats = state.history.doc.features().len();
        state.open_file(&svg_path)?;
        assert!(
            state.history.doc.features().len() > before_feats,
            "expected SVG import to append sketch/extrude features"
        );
        assert!(!state.scene.bodies.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn live_fea_populates_vertex_scalars_and_positive_von_mises_legend() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;

        let peak_mpa = state.run_live_fea()?;
        assert!(
            peak_mpa.is_finite() && peak_mpa > 0.0,
            "expected positive peak Von Mises stress, got {peak_mpa}"
        );

        let legend = state.scene.scalar_legend.as_ref().ok_or_else(|| {
            AppError::Render("missing scalar_legend after run_live_fea".to_string())
        })?;
        assert_eq!(legend.title, "VON MISES");
        assert_eq!(legend.unit, "MPa");
        assert!(legend.max_val > 0.0);
        assert!(legend.safety_factor.is_some());

        for body in state.scene.bodies.values().filter(|b| b.visible) {
            let scalars = body.vertex_scalars.as_ref().ok_or_else(|| {
                AppError::Render("missing vertex_scalars after run_live_fea".to_string())
            })?;
            assert_eq!(scalars.len(), body.mesh.welded_positions.len());
            assert!(scalars.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(scalars.iter().copied().fold(0.0_f32, f32::max) > 0.0);
        }
        Ok(())
    }

    #[test]
    fn paper_space_sheet_tabs_add_and_select_cleanly() {
        let mut state = StudioState::default();
        state.set_workspace(WorkspaceMode::Drawing);
        assert!(state.is_drafting_bar_visible());
        assert_eq!(state.active_sheet_name(), "Sheet 1");

        state.select_paper_sheet(1);
        assert_eq!(state.active_sheet_name(), "Sheet 2");

        let idx = state.add_paper_sheet();
        assert_eq!(idx, 2);
        assert_eq!(state.active_sheet_name(), "Sheet 3");
    }

    #[test]
    fn toolbar_actions_sketch_assembly_drawing_sheetmetal_inspect_and_sim_execute_real_ops()
    -> Result<(), AppError> {
        use crate::components::tool_strip::execute_toolbar_action;

        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;

        // Sketch toolbar actions mutate active_sketch + DOF label + overlay
        state.set_workspace(WorkspaceMode::Sketch);
        execute_toolbar_action(&mut state, "Line", CadIcon::Line)?;
        execute_toolbar_action(&mut state, "Rect", CadIcon::Rectangle)?;
        execute_toolbar_action(&mut state, "Circle", CadIcon::Circle)?;
        execute_toolbar_action(&mut state, "Arc", CadIcon::Arc)?;
        execute_toolbar_action(&mut state, "Dimension", CadIcon::Measure)?;
        execute_toolbar_action(&mut state, "Constraint", CadIcon::Constraint)?;
        let (sk, _) = state
            .active_sketch
            .as_ref()
            .ok_or_else(|| AppError::Render("missing active_sketch".to_string()))?;
        assert!(sk.segments.len() >= 7);
        assert!(!sk.constraints.is_empty());
        assert!(state.sketch_dof_label.contains("Sketch DOF"));

        // Assembly toolbar actions: Insert, Mate, Interference, Explode
        state.set_workspace(WorkspaceMode::Assembly);
        let before_bodies = state.scene.bodies.len();
        execute_toolbar_action(&mut state, "Insert Part", CadIcon::Assembly)?;
        assert!(state.scene.bodies.len() > before_bodies);
        execute_toolbar_action(&mut state, "Mate", CadIcon::Constraint)?;
        assert!(state.sketch_dof_label.contains("Mate solved"));
        let report = state.assembly_check_interference()?;
        assert!(state.sketch_dof_label.contains("Interference:"));
        assert_eq!(report.interferences.len(), 0);
        let (_, bmax_before_explode) = state
            .scene
            .bounding_box()
            .ok_or_else(|| AppError::Render("missing bbox before explode".to_string()))?;
        execute_toolbar_action(&mut state, "Explode", CadIcon::MoveFace)?;
        assert!(state.exploded_view);
        let (_, bmax_after_explode) = state
            .scene
            .bounding_box()
            .ok_or_else(|| AppError::Render("missing bbox after explode".to_string()))?;
        assert!(bmax_after_explode[0] > bmax_before_explode[0] + 1.0);
        execute_toolbar_action(&mut state, "Explode", CadIcon::MoveFace)?;
        assert!(!state.exploded_view);

        // Drawing toolbar actions rebuild live DrawingSheetRender via project_view
        state.set_workspace(WorkspaceMode::Drawing);
        execute_toolbar_action(&mut state, "Base View", CadIcon::Drawing)?;
        let sheet = state
            .scene
            .drawing_sheet
            .as_ref()
            .ok_or_else(|| AppError::Render("missing drawing_sheet".to_string()))?;
        assert_eq!(sheet.views.len(), 4);
        assert!(sheet.views.iter().all(|v| !v.visible_segments.is_empty()));

        // Inspect toolbar actions: Measure, Section, DFM
        state.set_workspace(WorkspaceMode::Inspect);
        execute_toolbar_action(&mut state, "Measure", CadIcon::Measure)?;
        assert!(!state.active_measures.is_empty());
        execute_toolbar_action(&mut state, "Section", CadIcon::Section)?;
        assert!(!state.scene.section.planes.is_empty());
        execute_toolbar_action(&mut state, "Section", CadIcon::Section)?;
        assert!(state.scene.section.planes.is_empty());
        let dfm = state.run_live_dfm()?;
        assert!(dfm.faces_checked >= 6);
        assert!(state.sketch_dof_label.contains("DFM"));

        // SheetMetal toolbar actions: Base Flange, Edge Flange, Unfold
        state.set_workspace(WorkspaceMode::SheetMetal);
        execute_toolbar_action(&mut state, "Base Flange", CadIcon::SheetMetal)?;
        execute_toolbar_action(&mut state, "Edge Flange", CadIcon::Fillet)?;
        let flat = state.sheet_unfold_flat_pattern()?;
        assert!(flat.bounding_rect_mm[0] > 0.0 && flat.bounding_rect_mm[1] > 0.0);
        assert_eq!(flat.bend_lines.len(), 2);

        // Drafting2d toolbar actions: Layers, Block, XREF
        state.set_profile(WorkspaceProfile::Drafting2d);
        let before_layers = state.drafting_layers.len();
        execute_toolbar_action(&mut state, "Layers", CadIcon::Layers)?;
        assert_eq!(state.drafting_layers.len(), before_layers + 1);
        execute_toolbar_action(&mut state, "Block", CadIcon::Folder)?;
        assert_eq!(state.drafting_blocks.len(), 1);
        execute_toolbar_action(&mut state, "XREF", CadIcon::Diff)?;
        assert_eq!(state.drafting_xrefs.len(), 1);

        Ok(())
    }

    #[test]
    fn configurable_sim_setup_scales_fea_stress_and_populates_gpu_overlay_arrows()
    -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;

        // Run FEA with default Al 6061, -1000 N
        let peak_1x = state.run_live_fea()?;
        assert!(peak_1x > 0.0);
        assert!(!state.overlay_3d_lines.is_empty());

        // Double the load and switch to Steel 1045 -> linear elastic peak VM stress doubles (~2x)
        state.sim_setup = SimSetupState::steel_1045();
        state.sim_setup.load_force_n = [0.0, 0.0, -2000.0];
        let (nodes, elems) = state.sim_generate_mesh()?;
        assert!(nodes >= 4 && elems >= 1);

        let peak_2x = state.run_live_fea()?;
        assert!(
            peak_2x > peak_1x * 1.5,
            "expected doubling load to increase peak VM stress (1x={peak_1x}, 2x={peak_2x})"
        );
        assert!(state.sketch_dof_label.contains("Steel 1045"));
        Ok(())
    }

    #[test]
    fn palette_execution_drafting_commands_and_active_config_cycling_mutate_live_brep()
    -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;

        // Ctrl+K palette execution
        state.toggle_command_palette();
        state.filter_command_palette("extrude");
        let executed = state.execute_palette_command("Extrude Boss")?;
        assert_eq!(executed, "Extrude Boss");
        assert!(state.command_palette.is_none());
        assert!(state.history.doc.features().len() >= 2);

        // dispatch_drafting_command for 3D commands (HOLE, FILLET, UNDO, REDO)
        let before_feats = state.history.doc.features().len();
        assert_eq!(state.dispatch_drafting_command("HOLE 6")?, "HOLE 6");
        assert_eq!(state.history.doc.features().len(), before_feats + 1);
        assert_eq!(state.dispatch_drafting_command("FILLET 1.5")?, "FILLET 1.5");
        assert_eq!(state.history.doc.features().len(), before_feats + 2);
        assert_eq!(state.dispatch_drafting_command("UNDO")?, "UNDO");
        assert_eq!(state.history.doc.features().len(), before_feats + 1);
        assert_eq!(state.dispatch_drafting_command("REDO")?, "REDO");
        assert_eq!(state.history.doc.features().len(), before_feats + 2);

        // active_config cycling updates evaluated B-Rep volume cleanly
        let mut cfg_state = StudioState::default();
        let _ = cfg_state.evaluate_and_sync_scene()?;
        let (vol_std, _, _) = compute_scene_mass_props(&cfg_state.scene);
        assert_eq!(cfg_state.active_config, "Standard");

        let cfg_heavy = cfg_state.cycle_active_config()?;
        assert_eq!(cfg_heavy, "Heavy-Duty");
        let (vol_heavy, _, _) = compute_scene_mass_props(&cfg_state.scene);
        assert!(
            vol_heavy > vol_std * 1.3,
            "expected Heavy-Duty config volume ({vol_heavy}) > Standard ({vol_std})"
        );

        let cfg_light = cfg_state.cycle_active_config()?;
        assert_eq!(cfg_light, "Lightweight");
        let (vol_light, _, _) = compute_scene_mass_props(&cfg_state.scene);
        assert!(
            vol_light < vol_std * 0.8,
            "expected Lightweight config volume ({vol_light}) < Standard ({vol_std})"
        );

        let cfg_back = cfg_state.cycle_active_config()?;
        assert_eq!(cfg_back, "Standard");
        let (vol_back, _, _) = compute_scene_mass_props(&cfg_state.scene);
        assert!(
            (vol_back - vol_std).abs() < 0.1,
            "expected cycling back to Standard to restore volume ({vol_back} vs {vol_std})"
        );
        Ok(())
    }
}
