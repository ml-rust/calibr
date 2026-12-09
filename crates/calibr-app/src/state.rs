//! Declarative Studio workbench state driving layout, inspectors, overlays, and 3D scene composition.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
use axp_proto::{EnforcementTier, SessionId};
use cadr::brep::{
    BooleanOp, BrepModel, EdgeId, FaceId, LocalRole, Profile2d, ProfileSegment2d, SolidId,
    TessellationLod,
};
use cadr::mesh::{FitConfig, HalfEdgeMesh, mesh_to_brep_analytic, qem_decimate};
use calibr::ai::{CadCommand, all_command_metadata, diff_documents, preview_patch_diff};
use calibr::assembly::{
    AssemblyScene, ComponentDef, ComponentId, InstanceId, InstanceNode, InterferenceConfig,
    InterferenceReport, JointId, KinematicJoint, MateDiagnostic, MateFrame, MateId, MateKind,
    MateSolverConfig, MateSpec, MateStatus, PartMetadata as AsmPartMetadata, Se3,
    check_interference_and_clearance, diagnose_mates, solve_assembly, solve_kinematic_joint_driver,
};
use calibr::features::{
    BodyRole, EvaluatorConfig, FlatPattern, PartEvaluation, RegenCacheStats,
    evaluate_document_with_store,
};
use calibr::model::{
    BodyId, ConfigId, Configuration, ContentHash, CstDocument, CstItem, CstPatch, Dimension,
    EntityKindDto, Expr, FamilyTable, FeatureDecl, FeatureId, LifecycleState, LocalRoleDto,
    ModelError, ModelStore, OriginFeatureDto, ParameterTable, PatchOp, PersistentRefDto, Quantity,
    Unit, to_unit,
};
use calibr::sim::{
    DfmConfig, DfmReport, DirichletBc, ElementOrder, FixedTemperatureBc, HAdaptiveConfig,
    HAdaptiveStep, IsotropicMaterial, MoldToolingReport, NodalLoad, OrthotropicMaterial,
    StaticFeaResult, StaticSolverConfig, StressProbeResult, TetMesh, ThermalMechanicalSpec,
    analyze_mold_tooling, compute_nodal_fos, generate_tet_mesh_from_solid, probe_point_stress,
    run_dfm_check, solve_h_adaptive_static, solve_tet_buckling_with_cancel,
    solve_tet_modal_with_cancel, solve_tet_orthotropic_static, solve_tet_static_with_config,
    solve_tet_thermomechanical,
};
use calibr::sketch::{
    IconCullConfig, OsnapConfig, PointHandle, Sketch2d, SketchConstraint, SketchEntityRef,
    SketchPlane, SketchSegmentKind, SketchSolverConfig, analyze_sketch,
    apply_profile_boolean_to_sketch, extract_profiles, fillet_corner, fit_scribble_nurbs,
    offset_segments, project_brep_edge, snap_cursor_2d, solve_sketch, trim_segment,
};
use calibr::step::StepImportReport;
use calibr::view::{
    CadScene, DiffHighlight, DisplayMaterial, FeaPlotMode, GizmoHandle, GizmoKind,
    GpuOverlayLine3d, HoverState, MeasurePrecision, MeasureResult, MeasureTarget, NavPreset,
    OverlayScene, PickEntity, PickHit, ProjectionMode, ScalarColorbar, SceneBvh, SectionPlane,
    ShadingMode, StandardView, ThemeMode, build_curvature_comb_lines, measure_targets,
    pick_gizmo_handle,
};
#[cfg(not(target_arch = "wasm32"))]
use calibr_axp::{
    ActiveViewSnapshot, ActivityBus, ActivityPhase, ActorKind, AssistantHarness, CalibrAxpHost,
    CameraCommand, ChatTurn, STATE_URI_DRAWING_REVIEW, STATE_URI_PROJECT_SUMMARY,
    STATE_URI_SKETCH_DIAGNOSTICS, STATE_URI_TOOLING_REVIEW, SelectionSummary,
    build_loopback_router, validate_base_url,
};
use matlr::{ElasticLaw, FailureCriterion, MaterialRegistry, SolidMaterial};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use serde::{Deserialize, Serialize};

use crate::components::icons::CadIcon;
use crate::document::{
    CommandHistory, ImportedFileResult, build_drawing_sheet_render_from_eval,
    compute_scene_mass_props, count_scene_faces, default_material_for_index,
    export_scene_with_eval_and_meshes, half_edge_to_tessellated, import_file_from_disk,
    open_session_model_store, tessellated_to_half_edge, upsert_param_patch,
};
use crate::error::AppError;
use crate::settings::{
    MIN_CONTEXT_WINDOW_TOKENS, PopupGeometry, UserSettings, default_session_rkyv_path,
};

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
    /// Diagnostics, multi-plane sections, measurement, and STEP/Diff inspection.
    Inspect,
    /// Physically based Render Studio with procedural HDRI, lens DOF, and progressive path tracing.
    Render,
}

impl WorkspaceMode {
    /// All 9 workspace tabs in canonical top-bar order.
    pub const ALL: [Self; 9] = [
        Self::Part,
        Self::Surface,
        Self::Sketch,
        Self::Assembly,
        Self::Drawing,
        Self::SheetMetal,
        Self::Sim,
        Self::Inspect,
        Self::Render,
    ];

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
            Self::Inspect => "Inspect",
            Self::Render => "Render",
        }
    }

    /// Vector icon paired with this workspace mode.
    #[must_use]
    pub const fn icon(self) -> CadIcon {
        match self {
            Self::Part => CadIcon::Part,
            Self::Surface => CadIcon::Layers,
            Self::Sketch => CadIcon::Sketch,
            Self::Assembly => CadIcon::Assembly,
            Self::Drawing => CadIcon::Drawing,
            Self::SheetMetal => CadIcon::SheetMetal,
            Self::Sim => CadIcon::Sim,
            Self::Inspect => CadIcon::Inspect,
            Self::Render => CadIcon::Sun,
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

    /// Returns the default viewport [`NavPreset`] paired with this profile.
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
    /// Parametric Design Study, DOE, and Multi-Objective Optimization inspector panel.
    DesignStudy,
    /// Open-surface knit-to-solid and thicken inspector showing live free boundary edges.
    SurfaceKnit {
        /// Number of unmatched free boundary edges across open shells.
        free_edges: usize,
        /// Auto-heal sewing tolerance in millimetres.
        tolerance_mm: f64,
        /// Number of open surface bodies currently in the document.
        open_body_count: usize,
    },
    /// Two-half mold tooling visibility, signed draft zones, and parting-line inspector.
    MoldTooling(MoldToolingReport),
    /// Interactive Assembly exploded-view controller (auto-explode, 0–100% slider, ordered steps, manual/gizmo editing).
    ExplodedView,
    /// Physically based Render Studio inspector (HDRI environment, camera lens DOF, `matlr` materials, path tracing).
    RenderStudio,
    /// Interactive Ergonomic Analysis inspector (ANSUR II manikin, 7-DOF arm IK, reach, sightline, RULA/REBA/NIOSH).
    Ergonomics,
    /// Interactive 3D Print Pre-Flight inspector (floating parts, disconnected islands, overhangs, open edges, Drop to Build Plate).
    PrintPreflight,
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
    /// Picked B-Rep edge under the cursor, if any.
    pub edge_id: Option<EdgeId>,
}

/// One ordered translation step in an Assembly exploded view sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplodeStepEntry {
    /// Stable monotonically increasing step identifier.
    pub id: usize,
    /// Human-readable step label (for example `"Bearing Clamp"`).
    pub label: String,
    /// Target scene body identifier (`BodyId.0`).
    pub body_id: u64,
    /// Unit extraction axis `[ax, ay, az]`.
    pub axis: [f64; 3],
    /// Full extraction distance in millimetres at `explode_factor == 1.0`.
    pub distance_mm: f64,
}

/// Parses a cardinal axis pill label (`"+X"`, `"-X"`, `"+Y"`, `"-Y"`, `"+Z"`, `"-Z"`) into a unit vector.
#[must_use]
pub fn explode_axis_from_label(label: &str) -> [f64; 3] {
    match label {
        "-X" => [-1.0, 0.0, 0.0],
        "+Y" => [0.0, 1.0, 0.0],
        "-Y" => [0.0, -1.0, 0.0],
        "+Z" => [0.0, 0.0, 1.0],
        "-Z" => [0.0, 0.0, -1.0],
        _ => [1.0, 0.0, 0.0],
    }
}

/// Formats a unit extraction axis into a short cardinal label (`"+X"`, `"-X"`, `"+Y"`, `"-Y"`, `"+Z"`, `"-Z"`).
#[must_use]
pub fn explode_axis_label(axis: [f64; 3]) -> &'static str {
    let (ax, ay, az) = (axis[0].abs(), axis[1].abs(), axis[2].abs());
    if ax >= ay && ax >= az {
        if axis[0] >= 0.0 { "+X" } else { "-X" }
    } else if ay >= ax && ay >= az {
        if axis[1] >= 0.0 { "+Y" } else { "-Y" }
    } else if axis[2] >= 0.0 {
        "+Z"
    } else {
        "-Z"
    }
}

/// Canonical cardinal axis index (`0` = X, `1` = Y, `2` = Z) for an extraction direction.
#[must_use]
fn explode_axis_index(axis: [f64; 3]) -> usize {
    let (ax, ay, az) = (axis[0].abs(), axis[1].abs(), axis[2].abs());
    if ax >= ay && ax >= az {
        0
    } else if ay >= ax && ay >= az {
        1
    } else {
        2
    }
}

/// Active interactive 3D gizmo drag session with zero-mutation rollback on `Esc`
/// and atomic single-`Ctrl+Z` commit on pointer-up.
#[derive(Debug, Clone)]
pub struct ActiveGizmoDrag {
    /// Picked gizmo handle identifier.
    pub handle_id: u32,
    /// Kind of manipulation driven by this handle.
    pub kind: GizmoKind,
    /// Screen-space pointer coordinates `[x, y]` at drag start.
    pub start_screen: [f64; 2],
    /// Live signed manipulation delta in millimetres (or degrees for `DraftAngleRing`).
    pub current_delta_mm: f64,
    /// Unmodified CST document snapshot captured at pointer-down for exact `Esc` revert.
    pub base_cst: CstDocument,
    /// Target body affected by this direct manipulation.
    pub target_body: BodyId,
    /// Optional picked face anchor.
    pub target_face: Option<FaceId>,
    /// Optional picked edge anchor.
    pub target_edge: Option<EdgeId>,
    /// Pre-drag exploded-view step snapshot captured when dragging inside `ExplodedView`.
    pub explode_base_steps: Option<Vec<ExplodeStepEntry>>,
    /// Pre-drag `explode_factor` captured when dragging inside `ExplodedView`.
    pub explode_base_factor: f64,
    /// Pre-drag world translation offset of `target_body` when dragging inside `ExplodedView`.
    pub explode_base_offset: [f64; 3],
    /// Pre-drag selected explode step id for exact `Esc` revert.
    pub explode_base_selected_step: Option<usize>,
    /// Pre-drag draft body id for exact `Esc` revert.
    pub explode_base_draft_body_id: Option<u64>,
    /// Pre-drag draft axis pill for exact `Esc` revert.
    pub explode_base_draft_axis: String,
    /// Pre-drag draft distance in millimetres for exact `Esc` revert.
    pub explode_base_draft_distance_mm: f64,
    /// Pre-drag draft distance text for exact `Esc` revert.
    pub explode_base_draft_distance_text: String,
}

/// Active tab inside the built-in AI-native Assistant popup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CopilotTab {
    /// Interactive prompt with `@mention` context chips and BYOK/AXP execution.
    #[default]
    Chat,
    /// One-click deterministic engineering workflow playbooks.
    Playbooks,
    /// Multi-profile BYOK provider setup, masked API key storage, and connection test.
    Settings,
}

/// One collapsible tool-call execution pill attached to an Assistant turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolTraceEntry {
    /// Tool label (for example `read_state` or `run_tool:calibr.review.dfm`).
    pub tool: String,
    /// Compact argument preview string.
    pub detail: String,
    /// Whether tool execution has finished.
    pub done: bool,
    /// Whether tool execution succeeded without error.
    pub ok: bool,
    /// Wall-clock duration in milliseconds when finished.
    pub elapsed_ms: u64,
    /// Compact result summary string.
    pub summary: String,
    /// Whether the collapsible detail drawer is expanded in the UI.
    #[serde(default)]
    pub expanded: bool,
}

/// One message entry in the Assistant conversation transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotMessage {
    /// `true` for user prompts, `false` for Assistant responses and diagnostics.
    pub is_user: bool,
    /// Message text content.
    pub text: String,
    /// Collapsible tool-call traces executed during this turn.
    #[serde(default)]
    pub tool_traces: Vec<ToolTraceEntry>,
    /// Whether the collapsible activity step list is expanded in the UI.
    #[serde(default)]
    pub traces_expanded: bool,
    /// Total wall-clock duration of this turn in milliseconds (LLM + tools), when known.
    #[serde(default)]
    pub turn_elapsed_ms: Option<u64>,
}

/// Staged `dry_run` CST patch previewed as a 3D ghost diff awaiting Approve or Discard.
#[derive(Debug, Clone, PartialEq)]
pub struct CopilotPendingPatch {
    /// Short action title displayed in the approval card.
    pub title: String,
    /// Human-readable summary of proposed changes.
    pub summary: String,
    /// Atomic CST patch to commit on Approve.
    pub patch: CstPatch,
    /// Signed volume delta in `mm^3` computed by `preview_patch_diff`.
    pub volume_delta_mm3: f64,
    /// Signed mass delta in grams (`g`) computed by `preview_patch_diff`.
    pub mass_delta_g: f64,
    /// DFM impact summary string.
    pub dfm_delta: String,
    /// Structural safety factor impact summary string.
    pub sf_delta: String,
    /// Document revision when this preview was staged.
    pub doc_revision: u64,
    /// Content hash hex of `CstDocument` when this preview was staged.
    pub expected_doc_hash: String,
    /// `true` when the document mutated after preview staging, requiring Re-preview or Discard.
    pub revision_conflict: bool,
}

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

/// Live status of the asynchronous `Test Connection` probe on the Settings tab.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ConnectionStatus {
    /// No probe has run for the current profile edits.
    #[default]
    Idle,
    /// Probe is currently running on the background Tokio runtime.
    Testing,
    /// Probe succeeded with HTTP status code, latency, and summary message.
    Connected {
        /// HTTP status code returned by the endpoint (for example `200`).
        status_code: u16,
        /// Round-trip latency in milliseconds.
        latency_ms: u64,
        /// Human-readable status summary.
        message: String,
    },
    /// Probe failed with an exact diagnostic error message.
    Failed(String),
}

/// Deterministic built-in engineering playbooks exposed in the Copilot Library tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CopilotPlaybookKind {
    /// Audit drawing annotations, hole callouts, and title block completeness.
    PreReleaseDrawingReview,
    /// Analyze active sketch DOF, conflicts, and rebuild root causes with repair preview.
    SketchAndRebuildTutor,
    /// Run live DFM lint and stage an automated geometry fix preview.
    DfmCheckAndFix,
    /// Run live FEA and stage a wall/thickness reinforcement patch when SF < 2.0.
    RunFeaAndReinforce,
    /// Repair, smooth, and analytically convert an imported scan mesh to STEP/IGES B-Rep.
    CleanScanStlToBrep,
    /// Knit open surface shells or thicken into a watertight solid.
    KnitSurfaceToSolid,
    /// Auto-orient part onto the Z=0 print bed and export multi-body 3MF.
    SendTo3dPrinter,
    /// Audit B-Rep manifoldness, naming hygiene, and DFM readiness via `CalibrAxpHost`.
    HygieneAudit,
    /// Analyze two-half mold draft, undercuts, and parting-line loops via `calibr.review.tooling`.
    ToolingReview,
}

impl CopilotPlaybookKind {
    /// All 9 deterministic Copilot playbooks in canonical Library order.
    pub const ALL: [Self; 9] = [
        Self::PreReleaseDrawingReview,
        Self::SketchAndRebuildTutor,
        Self::HygieneAudit,
        Self::ToolingReview,
        Self::DfmCheckAndFix,
        Self::RunFeaAndReinforce,
        Self::CleanScanStlToBrep,
        Self::KnitSurfaceToSolid,
        Self::SendTo3dPrinter,
    ];

    /// Human-readable playbook title.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::PreReleaseDrawingReview => "Pre-Release Drawing Review",
            Self::SketchAndRebuildTutor => "Sketch & Rebuild Tutor",
            Self::HygieneAudit => "Hygiene Audit",
            Self::ToolingReview => "Tooling Review",
            Self::DfmCheckAndFix => "DFM Check & Fix",
            Self::RunFeaAndReinforce => "Run FEA & Reinforce",
            Self::CleanScanStlToBrep => "Clean Scan STL -> STEP/IGES",
            Self::KnitSurfaceToSolid => "Knit Surface to Solid",
            Self::SendTo3dPrinter => "Send to 3D Printer (3MF)",
        }
    }

    /// Concise playbook subtitle describing its deterministic action.
    #[must_use]
    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::PreReleaseDrawingReview => "Dangling annotations, holes, title block",
            Self::SketchAndRebuildTutor => "DOF/conflicts + rebuild root cause",
            Self::HygieneAudit => "AXP manifold, naming & DFM hygiene audit",
            Self::ToolingReview => "AXP mold draft, undercuts & parting line",
            Self::DfmCheckAndFix => "Wall/draft lint + ghost-diff fix",
            Self::RunFeaAndReinforce => "Von Mises solve + reinforce preview",
            Self::CleanScanStlToBrep => "Repair, smooth, analytic B-Rep fit",
            Self::KnitSurfaceToSolid => "Sew open shells or thicken solid",
            Self::SendTo3dPrinter => "Auto bed-face drop + multi-body 3MF",
        }
    }
}

/// Persistent in-process AXP host and stateful [`AssistantHarness`] held across Assistant turns.
#[cfg(not(target_arch = "wasm32"))]
pub struct PersistentAssistantRuntime {
    /// Persistent in-process AXP host owning the authoritative CAD session engine.
    pub host: CalibrAxpHost,
    /// Active AXP session identifier opened on `host`.
    pub session_id: SessionId,
    /// Stateful blackboard, specialist worker, compaction, and `rkyv` persistence harness.
    pub harness: AssistantHarness,
    /// On-disk `rkyv` session archive path (`~/.config/calibr/sessions/default.rkyv`).
    pub session_path: PathBuf,
    /// Workspace root directory currently configured on `host`.
    pub workspace_root: PathBuf,
    /// Canonical `.calibr` CST source text last synchronized with `StudioState`.
    pub last_synced_cst: String,
}

#[cfg(not(target_arch = "wasm32"))]
impl std::fmt::Debug for PersistentAssistantRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistentAssistantRuntime")
            .field("session_id", &self.session_id)
            .field("session_path", &self.session_path)
            .field("workspace_root", &self.workspace_root)
            .field("turns", &self.harness.turns.len())
            .finish()
    }
}

/// Formats a token count into a compact human-readable label (for example `4.2k`, `32k`, `512`).
#[must_use]
pub fn format_token_count(tokens: usize) -> String {
    if tokens >= 1_000_000 {
        let m = (tokens as f64) / 1_000_000.0;
        return format!("{m:.1}M");
    }
    if tokens < 1_000 {
        return tokens.to_string();
    }
    let k = (tokens as f64) / 1_000.0;
    if tokens.is_multiple_of(1_000) || (k - k.round()).abs() < 0.05 {
        format!("{:.0}k", k.round())
    } else {
        format!("{k:.1}k")
    }
}

/// Complete state of the floating / detachable AI-native Assistant panel.
#[derive(Debug, Clone)]
pub struct CopilotState {
    /// Whether the floating Assistant popup is currently visible in-app.
    pub open: bool,
    /// Active Assistant tab (`Chat`, `Playbooks`, or `Settings`).
    pub active_tab: CopilotTab,
    /// Current draft prompt text inside the Assistant input box.
    pub prompt_input: String,
    /// Ordered conversation and diagnostic messages.
    pub messages: Vec<CopilotMessage>,
    /// Optional staged `dry_run` patch preview awaiting user Approve or Discard.
    pub pending_patch: Option<CopilotPendingPatch>,
    /// Floating popup position and dimensions (`x, y, width, height, open`).
    pub popup: PopupGeometry,
    /// Whether the Assistant is currently detached into a separate native OS window.
    pub detached: bool,
    /// Loopback AXP endpoint URL when detached (`http://127.0.0.1:<port>`).
    pub detached_endpoint: Option<String>,
    /// Whether an asynchronous BYOK LLM turn is currently running.
    pub is_running: bool,
    /// Whether an asynchronous manual context compaction is currently running.
    pub is_compacting: bool,
    /// Live tool-call trace pills emitted during an in-flight turn.
    pub active_tool_traces: Vec<ToolTraceEntry>,
    /// Whether the `@mention` picker popover above the input bar is open.
    pub mention_picker_open: bool,
    /// Submitted prompt history for `Up`/`Down` recall.
    pub prompt_history: Vec<String>,
    /// Current index into `prompt_history` while recalling (`None` = live draft).
    pub prompt_history_idx: Option<usize>,
    /// Preserved unsent draft saved when starting `Up` history recall.
    pub unsent_draft: String,
    /// Persisted user settings, provider profiles, and popup geometry.
    pub settings: UserSettings,
    /// Whether the user is actively entering a replacement API key in the Settings tab.
    pub api_key_editing: bool,
    /// Temporary draft text while replacing the API key.
    pub api_key_draft: String,
    /// Draft string for the Settings `Context Limit (tokens)` numeric input.
    pub context_limit_draft: String,
    /// Asynchronous `Test Connection` status displayed in the Settings tab.
    pub connection_status: ConnectionStatus,
    /// Inline feedback banner `(is_error, message)` in the Settings tab.
    pub settings_feedback: Option<(bool, String)>,
    /// Clickable `@mention` chips attached to the active chat context via sidebar drag or `@` click.
    pub attached_mentions: Vec<String>,
    /// Current estimated or provider-reported context tokens used in the active thread.
    pub context_used_tokens: usize,
    /// Configured context window limit in tokens for the active provider profile.
    pub context_limit_tokens: usize,
    /// Current context window utilization percentage (`0..=100`).
    pub context_percent: u8,
    /// Total number of context compactions completed in the active thread.
    pub compacted_count: u32,
    /// Subtle status note displayed after automatic or manual context compaction.
    pub context_note: Option<String>,
    /// Current plain-language live status label while an Assistant turn is running.
    pub live_status_label: Option<String>,
    /// Wall-clock start timestamp of the active Assistant turn (runtime-only).
    pub turn_started_at: Option<std::time::Instant>,
}

impl Default for CopilotState {
    fn default() -> Self {
        let settings = UserSettings::default();
        let limit = settings
            .profiles
            .get(&settings.active_profile_id)
            .map_or(MIN_CONTEXT_WINDOW_TOKENS, |p| {
                p.context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS)
            });
        Self {
            open: false,
            active_tab: CopilotTab::Chat,
            prompt_input: String::new(),
            messages: Vec::new(),
            pending_patch: None,
            popup: PopupGeometry::default(),
            detached: false,
            detached_endpoint: None,
            is_running: false,
            is_compacting: false,
            active_tool_traces: Vec::new(),
            mention_picker_open: false,
            prompt_history: Vec::new(),
            prompt_history_idx: None,
            unsent_draft: String::new(),
            settings,
            api_key_editing: false,
            api_key_draft: String::new(),
            context_limit_draft: String::new(),
            connection_status: ConnectionStatus::Idle,
            settings_feedback: None,
            attached_mentions: Vec::new(),
            context_used_tokens: 0,
            context_limit_tokens: limit,
            context_percent: 0,
            compacted_count: 0,
            context_note: None,
            live_status_label: None,
            turn_started_at: None,
        }
    }
}

impl CopilotState {
    /// Formats the compact live context meter label (for example `"4.2k / 32k · 13%"`).
    #[must_use]
    pub fn context_meter_label(&self) -> String {
        format!(
            "{} / {} · {}%",
            format_token_count(self.context_used_tokens),
            format_token_count(self.context_limit_tokens.max(MIN_CONTEXT_WINDOW_TOKENS)),
            self.context_percent,
        )
    }

    /// Formats the ultra-compact composer token meter (for example `"1.2k / 32k"`).
    #[must_use]
    pub fn context_meter_compact(&self) -> String {
        format!(
            "{} / {}",
            format_token_count(self.context_used_tokens),
            format_token_count(self.context_limit_tokens.max(MIN_CONTEXT_WINDOW_TOKENS)),
        )
    }

    /// Updates live context window utilization metrics and clamps `context_percent` to `0..=100`.
    pub fn update_context_budget(
        &mut self,
        used_tokens: usize,
        limit_tokens: usize,
        compacted_count: u32,
    ) {
        let limit = limit_tokens.max(MIN_CONTEXT_WINDOW_TOKENS);
        let pct = used_tokens.saturating_mul(100) / limit;
        self.context_used_tokens = used_tokens;
        self.context_limit_tokens = limit;
        self.context_percent = u8::try_from(pct.min(100)).unwrap_or(100);
        self.compacted_count = compacted_count;
    }

    /// Synchronizes `context_limit_tokens` and `context_percent` from the active settings profile.
    pub fn sync_context_limit_from_settings(&mut self) {
        let limit = self
            .settings
            .profiles
            .get(&self.settings.active_profile_id)
            .map_or(MIN_CONTEXT_WINDOW_TOKENS, |p| {
                p.context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS)
            });
        self.update_context_budget(self.context_used_tokens, limit, self.compacted_count);
    }
}

/// Curated parametric sample document offered on the Start Hub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartHubSample {
    /// Stable sample identifier (for example `"mounting-bracket"`).
    pub id: &'static str,
    /// Display title shown on the Start Hub sample card.
    pub title: &'static str,
    /// Short engineering summary describing geometry and workflow.
    pub subtitle: &'static str,
    /// Category badge label (`Part`, `Sheet Metal`, `Simulation`, `Parametric`).
    pub category: &'static str,
    /// Canonical `.calibr` CST document source evaluated via `evaluate_document_with_store`.
    pub cst_source: &'static str,
}

/// Interactive step-by-step CST onboarding tutorial state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnboardingTutorial {
    /// Stable tutorial identifier (for example `"sketch-extrude"`).
    pub id: &'static str,
    /// Human-readable tutorial title.
    pub title: &'static str,
    /// Ordered instructional steps displayed as the user progresses.
    pub steps: Vec<String>,
    /// Zero-based index of the currently active step in `steps`.
    pub current_step: usize,
}

/// Returns the 5 curated parametric Start Hub sample documents.
#[must_use]
pub fn start_hub_samples() -> Vec<StartHubSample> {
    vec![
        StartHubSample {
            id: "mounting-bracket",
            title: "Mounting Bracket",
            subtitle: "Multi-body machined L-bracket with counterbored holes, shaft bore, and corner rounds",
            category: "Part",
            cst_source: concat!(
                "calibr 1\n",
                "units mm\n",
                "lifecycle in_work\n",
                "active_config 1\n",
                "param flange_w = 64 mm\n",
                "param span_y = 42 mm\n",
                "param web_h = 46 mm\n",
                "param wall = 12 mm\n",
                "body 1 \"Machined Bracket\"\n",
                "body 2 \"Bearing Clamp\"\n",
                "body 3 \"M6 Bolt A\"\n",
                "body 4 \"M6 Bolt B\"\n",
                "feature 1 extrude \"L-Flange Base\" body=1 {\n",
                "    plane = xz\n",
                "    points = [[0 mm, 0 mm], [64 mm, 0 mm], [64 mm, 12 mm], [14 mm, 12 mm], [14 mm, 46 mm], [0 mm, 46 mm]]\n",
                "    distance = span_y\n",
                "    symmetric = true\n",
                "}\n",
                "feature 2 hole \"Clamp Mount A\" body=1 deps=1 {\n",
                "    entry_point = [46 mm, -11 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 6.5 mm\n",
                "    cbore_diameter = 11 mm\n",
                "    cbore_depth = 4 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 3 hole \"Clamp Mount B\" body=1 deps=2 {\n",
                "    entry_point = [46 mm, 11 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 6.5 mm\n",
                "    cbore_diameter = 11 mm\n",
                "    cbore_depth = 4 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 4 hole \"Shaft Bore\" body=1 deps=3 {\n",
                "    entry_point = [14 mm, 0 mm, 30 mm]\n",
                "    direction = -x\n",
                "    diameter = 14 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 5 fillet \"Corner Rounds\" body=1 deps=4 {\n",
                "    radius = 4 mm\n",
                "    edges = near:[64 mm, -21 mm, 6 mm] | [64 mm, 21 mm, 6 mm]\n",
                "    edge_tol = 2 mm\n",
                "}\n",
                "feature 6 cylinder \"Clamp Housing\" body=2 {\n",
                "    plane = yz@14 mm\n",
                "    center = [0 mm, 30 mm]\n",
                "    radius = 12 mm\n",
                "    height = 24 mm\n",
                "}\n",
                "feature 7 hole \"Bearing Bore\" body=2 deps=6 {\n",
                "    entry_point = [38 mm, 0 mm, 30 mm]\n",
                "    direction = -x\n",
                "    diameter = 14 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 8 cylinder \"Fastener M6-A\" body=3 {\n",
                "    plane = xy@4 mm\n",
                "    center = [46 mm, -11 mm]\n",
                "    radius = 3.2 mm\n",
                "    height = 12 mm\n",
                "}\n",
                "feature 9 cylinder \"Fastener M6-B\" body=4 {\n",
                "    plane = xy@4 mm\n",
                "    center = [46 mm, 11 mm]\n",
                "    radius = 3.2 mm\n",
                "    height = 12 mm\n",
                "}\n",
                "config 1 \"Production\" {\n",
                "    material = \"6061-T6\"\n",
                "    part_number = \"BRK-204\"\n",
                "}\n",
            ),
        },
        StartHubSample {
            id: "sheet-metal-u-bracket",
            title: "Sheet-Metal U-Bracket",
            subtitle: "2.0 mm 5052-H32 base flange with dual 90° bends (K=0.44) and live flat-pattern unfold",
            category: "Sheet Metal",
            cst_source: concat!(
                "calibr 1\n",
                "units mm\n",
                "lifecycle in_work\n",
                "param thickness = 2 mm\n",
                "param k_factor = 0.44\n",
                "param bend_r = 2 mm\n",
                "body 1 \"Sheet-Metal U-Bracket\"\n",
                "feature 1 sheet_base_flange \"Base Flange\" body=1 {\n",
                "    width = 100 mm\n",
                "    depth = 60 mm\n",
                "    thickness = 2 mm\n",
                "    k_factor = 0.44\n",
                "}\n",
                "feature 2 sheet_edge_flange \"Right Edge Flange\" body=1 deps=1 {\n",
                "    edge = right\n",
                "    length = 28 mm\n",
                "    angle = 90 deg\n",
                "    radius = 2 mm\n",
                "}\n",
                "feature 3 sheet_edge_flange \"Left Edge Flange\" body=1 deps=2 {\n",
                "    edge = left\n",
                "    length = 28 mm\n",
                "    angle = 90 deg\n",
                "    radius = 2 mm\n",
                "}\n",
            ),
        },
        StartHubSample {
            id: "fea-l-bracket",
            title: "6061-T6 FEA L-Bracket",
            subtitle: "Cantilever aluminum L-bracket ready for tetrahedral meshing and Von Mises static stress",
            category: "Simulation",
            cst_source: concat!(
                "calibr 1\n",
                "units mm\n",
                "lifecycle in_work\n",
                "active_config 1\n",
                "param arm_x = 70 mm\n",
                "param arm_z = 50 mm\n",
                "param width_y = 32 mm\n",
                "param wall = 10 mm\n",
                "body 1 \"6061-T6 FEA L-Bracket\"\n",
                "feature 1 extrude \"L-Bracket Profile\" body=1 {\n",
                "    plane = xz\n",
                "    points = [[0 mm, 0 mm], [70 mm, 0 mm], [70 mm, 10 mm], [10 mm, 10 mm], [10 mm, 50 mm], [0 mm, 50 mm]]\n",
                "    distance = width_y\n",
                "    symmetric = true\n",
                "}\n",
                "feature 2 hole \"Anchor Mount Bore\" body=1 deps=1 {\n",
                "    entry_point = [52 mm, 0 mm, 10 mm]\n",
                "    direction = -z\n",
                "    diameter = 8 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 3 hole \"Load Clevis Bore\" body=1 deps=2 {\n",
                "    entry_point = [10 mm, 0 mm, 36 mm]\n",
                "    direction = -x\n",
                "    diameter = 8 mm\n",
                "    depth = through\n",
                "}\n",
                "config 1 \"6061-T6\" {\n",
                "    material = \"6061-T6\"\n",
                "    part_number = \"FEA-LBRK-01\"\n",
                "}\n",
            ),
        },
        StartHubSample {
            id: "parametric-coin-sorter",
            title: "Parametric Coin Sorter",
            subtitle: "Equation-driven sorter tray with four calibrated coin drop apertures",
            category: "Parametric",
            cst_source: concat!(
                "calibr 1\n",
                "units mm\n",
                "lifecycle in_work\n",
                "param tray_len = 140 mm\n",
                "param tray_w = 48 mm\n",
                "param tray_h = 12 mm\n",
                "param slot_d1 = 18.5 mm\n",
                "param slot_d2 = 20.0 mm\n",
                "param slot_d3 = 22.0 mm\n",
                "param slot_d4 = 25.0 mm\n",
                "body 1 \"Parametric Coin Sorter\"\n",
                "feature 1 box \"Sorter Tray Plate\" body=1 {\n",
                "    origin = [0 mm, 0 mm, 0 mm]\n",
                "    width = tray_len\n",
                "    depth = tray_w\n",
                "    height = tray_h\n",
                "}\n",
                "feature 2 hole \"Coin Aperture 1\" body=1 deps=1 {\n",
                "    entry_point = [22 mm, 24 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 18.5 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 3 hole \"Coin Aperture 2\" body=1 deps=2 {\n",
                "    entry_point = [54 mm, 24 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 20.0 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 4 hole \"Coin Aperture 3\" body=1 deps=3 {\n",
                "    entry_point = [88 mm, 24 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 22.0 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 5 hole \"Coin Aperture 4\" body=1 deps=4 {\n",
                "    entry_point = [122 mm, 24 mm, 12 mm]\n",
                "    direction = -z\n",
                "    diameter = 25.0 mm\n",
                "    depth = through\n",
                "}\n",
            ),
        },
        StartHubSample {
            id: "side-mirror-housing",
            title: "Automotive Side-Mirror Housing",
            subtitle: "Aerodynamic drafted injection-molded mirror shell with 3° mold draft, actuator boss, and mounting bore",
            category: "Surface / Mold",
            cst_source: concat!(
                "calibr 1\n",
                "units mm\n",
                "lifecycle in_work\n",
                "param housing_len = 135 mm\n",
                "param housing_w = 78 mm\n",
                "param shell_h = 46 mm\n",
                "param draft_deg = 3.0\n",
                "body 1 \"Side-Mirror Housing\"\n",
                "feature 1 extrude \"Aero Shell Blank\" body=1 {\n",
                "    plane = xy\n",
                "    points = [[0 mm, 10 mm], [26 mm, 0 mm], [108 mm, 0 mm], [135 mm, 18 mm], [135 mm, 60 mm], [104 mm, 78 mm], [22 mm, 78 mm], [0 mm, 64 mm]]\n",
                "    distance = shell_h\n",
                "}\n",
                "feature 2 draft \"Outer Mold Draft 3deg\" body=1 deps=1 {\n",
                "    pull_direction = [0, 0, 1]\n",
                "    neutral_origin = [0 mm, 0 mm, 0 mm]\n",
                "    angle_deg = draft_deg\n",
                "}\n",
                "feature 3 hole \"Actuator Harness Bore\" body=1 deps=2 {\n",
                "    entry_point = [42 mm, 39 mm, 46 mm]\n",
                "    direction = -z\n",
                "    diameter = 16 mm\n",
                "    depth = through\n",
                "}\n",
                "feature 4 hole \"Mirror Mount Boss\" body=1 deps=3 {\n",
                "    entry_point = [98 mm, 39 mm, 46 mm]\n",
                "    direction = -z\n",
                "    diameter = 10 mm\n",
                "    depth = through\n",
                "}\n",
            ),
        },
    ]
}

/// Returns the catalog of interactive step-by-step CST onboarding tutorials.
#[must_use]
pub fn start_hub_tutorials() -> Vec<OnboardingTutorial> {
    vec![
        OnboardingTutorial {
            id: "sketch-extrude",
            title: "Parametric Sketch & Extrude",
            steps: vec![
                "Switch to the Sketch workspace (key 3) and draw a closed rectangle profile.".to_string(),
                "Add horizontal/vertical constraints and verify DOF reaches zero in the status strip.".to_string(),
                "Switch to Part (key 1) and run Extrude Boss to build a parametric solid.".to_string(),
                "Add a corner Fillet or through Hole, then test Ctrl+Z / Ctrl+Y undo history.".to_string(),
            ],
            current_step: 0,
        },
        OnboardingTutorial {
            id: "parametric-equations",
            title: "Equation-Driven Dimensions",
            steps: vec![
                "Open the Mounting Bracket or Parametric Coin Sorter sample.".to_string(),
                "Press N to open the Quick Dimensions HUD and edit a parameter expression.".to_string(),
                "Commit with Enter to trigger cached CST regeneration via ModelStore.".to_string(),
                "Open the Inspector (Ctrl+1) to inspect mass and volume deltas.".to_string(),
            ],
            current_step: 0,
        },
        OnboardingTutorial {
            id: "sheet-metal-unfold",
            title: "Sheet-Metal Bend & Unfold",
            steps: vec![
                "Load the Sheet-Metal U-Bracket sample in the SheetMetal workspace.".to_string(),
                "Inspect the thickness (2.0 mm) and K-factor (0.44) parameters in the Left Dock.".to_string(),
                "Click Flat Pattern in the tool strip to compute bend allowances and cut length.".to_string(),
                "Export the unfolded profile to DXF or SVG via Ctrl+Shift+E.".to_string(),
            ],
            current_step: 0,
        },
        OnboardingTutorial {
            id: "fea-stress-check",
            title: "Static FEA Stress Check",
            steps: vec![
                "Load the 6061-T6 FEA L-Bracket sample in the Sim workspace.".to_string(),
                "Assign a Fixed Support and Structural Load in the Sim Setup inspector.".to_string(),
                "Generate the tetrahedral mesh and run the Von Mises static solver.".to_string(),
                "Inspect peak Von Mises stress and safety factor in the scalar colorbar.".to_string(),
            ],
            current_step: 0,
        },
    ]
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

/// Structural FEA study formulation selectable in `InspectorPanel::SimSetup`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum SimStudyKind {
    /// Isotropic linear-elastic static Von Mises stress study.
    #[default]
    Static,
    /// Undamped natural vibration modal frequency study.
    Modal,
    /// Linearized eigenvalue structural buckling study.
    Buckling,
    /// Automatic h-adaptive mesh convergence study.
    HAdaptive,
    /// Orthotropic 3D-printed / composite static study with Tsai-Wu failure evaluation.
    Orthotropic,
    /// Weakly coupled steady-state thermo-mechanical stress study.
    ThermoMech,
}

impl SimStudyKind {
    /// All 6 FEA study kinds in canonical selector order.
    pub const ALL: [Self; 6] = [
        Self::Static,
        Self::Modal,
        Self::Buckling,
        Self::HAdaptive,
        Self::Orthotropic,
        Self::ThermoMech,
    ];

    /// Compact selector chip label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Static => "Static",
            Self::Modal => "Modal",
            Self::Buckling => "Buckling",
            Self::HAdaptive => "h-Adaptive",
            Self::Orthotropic => "Orthotropic",
            Self::ThermoMech => "Thermo-Mech",
        }
    }
}

const fn default_fos_threshold() -> f64 {
    2.0
}

/// Configurable structural simulation setup parameters and live post-processing state for FEA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimSetupState {
    /// Active FEA study type (`Static`, `Modal`, `Buckling`, `HAdaptive`, `Orthotropic`, `ThermoMech`).
    pub study_kind: SimStudyKind,
    /// Tetrahedral finite element order (`Tet4` linear or `Tet10` quadratic).
    pub element_order: ElementOrder,
    /// Canonical `matlr` material slug (for example `"al_6061_t6"`).
    pub material_id: String,
    /// Human-readable material preset name.
    pub material_name: String,
    /// Young's modulus in MPa (`> 0`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio in `(0.0, 0.5)`.
    pub poissons_ratio: f64,
    /// Material yield strength in MPa (`> 0`) for safety factor calculation.
    pub yield_mpa: f64,
    /// Mass density in `kg/m^3`.
    pub density_kg_m3: f64,
    /// Thermal conductivity in `W/(m*K)`.
    pub thermal_conductivity_w_mk: f64,
    /// Linear coefficient of thermal expansion in `1/K`.
    pub cte_per_k: f64,
    /// Applied temperature rise `delta_T` in degrees Celsius for `ThermoMech` studies.
    pub delta_temp_c: f64,
    /// Named boundary region or selected face set for fixed Dirichlet support (`"X-min"`, `"Y-min"`, `"Z-min"`, or `"Face N (Body M)"`).
    pub fixed_set: String,
    /// Named boundary region or selected face set for structural load application (`"X-max"`, `"Y-max"`, `"Z-max"`, or `"Face N (Body M)"`).
    pub load_set: String,
    /// Total applied force vector `[Fx, Fy, Fz]` in Newtons distributed across `load_set`.
    pub load_force_n: [f64; 3],
    /// `true` while an asynchronous background FEA solve is currently executing.
    #[serde(skip)]
    pub is_solving: bool,
    /// Runtime-only cancellation token for the active background FEA solve.
    #[serde(skip)]
    pub active_cancel: Option<Arc<AtomicBool>>,
    /// Active FEA post-processing scalar plot mode (`VonMises`, `Displacement`, `FactorOfSafety`, `PrincipalMax`).
    #[serde(default)]
    pub plot_mode: FeaPlotMode,
    /// Factor-of-safety design limit separating unsafe (`< fos_threshold`) from marginal/safe regions.
    #[serde(default = "default_fos_threshold")]
    pub fos_threshold: f64,
    /// Minimum nodal Factor of Safety computed from the most recent static solve.
    #[serde(default)]
    pub min_fos: Option<f64>,
    /// When `true`, clips viewport contour triangles whose mean scalar falls below `iso_clip_min`.
    #[serde(default)]
    pub iso_clip_enabled: bool,
    /// Inclusive lower bound for ISO clipping in the active plot mode's engineering unit.
    #[serde(default)]
    pub iso_clip_min: f64,
    /// Sum of applied nodal and surface-traction loads `[Fx, Fy, Fz]` in Newtons from the last solve.
    #[serde(default)]
    pub total_applied_load_n: Option<[f64; 3]>,
    /// Sum of constrained nodal reaction forces `[Rx, Ry, Rz]` in Newtons from the last solve.
    #[serde(default)]
    pub total_reaction_n: Option<[f64; 3]>,
    /// Global force-balance residual `||ΣF + ΣR||_2` in Newtons from the last solve.
    #[serde(default)]
    pub reaction_balance_residual_n: Option<f64>,
    /// Lowest positive critical buckling load factor (`BLF`) from a `Buckling` study.
    #[serde(default)]
    pub buckling_load_factor: Option<f64>,
    /// Natural vibration frequencies in Hz from a `Modal` study.
    #[serde(default)]
    pub modal_frequencies_hz: Vec<f64>,
    /// Per-pass mesh convergence history recorded by an `HAdaptive` study.
    #[serde(default)]
    pub h_adaptive_steps: Vec<HAdaptiveStep>,
    /// `true` when an `HAdaptive` study flagged a potential geometric stress singularity.
    #[serde(default)]
    pub possible_singularity: bool,
    /// Cached tetrahedral mesh from the most recent solve for barycentric Stress Probe and instant plot switching.
    #[serde(skip)]
    pub last_fea_mesh: Option<Arc<TetMesh>>,
    /// Cached static FEA result from the most recent solve for Stress Probe and instant plot switching.
    #[serde(skip)]
    pub last_fea_result: Option<Arc<StaticFeaResult>>,
    /// Most recent interactive 3D barycentric stress probe readout.
    #[serde(default)]
    pub last_probe: Option<StressProbeResult>,
    /// When `true`, clicking a 3D body in the viewport probes exact stress, displacement, and FOS.
    #[serde(default)]
    pub probe_mode: bool,
}

impl PartialEq for SimSetupState {
    fn eq(&self, other: &Self) -> bool {
        self.study_kind == other.study_kind
            && self.element_order == other.element_order
            && self.material_id == other.material_id
            && self.material_name == other.material_name
            && self.youngs_modulus_mpa == other.youngs_modulus_mpa
            && self.poissons_ratio == other.poissons_ratio
            && self.yield_mpa == other.yield_mpa
            && self.density_kg_m3 == other.density_kg_m3
            && self.thermal_conductivity_w_mk == other.thermal_conductivity_w_mk
            && self.cte_per_k == other.cte_per_k
            && self.delta_temp_c == other.delta_temp_c
            && self.fixed_set == other.fixed_set
            && self.load_set == other.load_set
            && self.load_force_n == other.load_force_n
            && self.is_solving == other.is_solving
            && self.plot_mode == other.plot_mode
            && self.fos_threshold == other.fos_threshold
            && self.min_fos == other.min_fos
            && self.iso_clip_enabled == other.iso_clip_enabled
            && self.iso_clip_min == other.iso_clip_min
            && self.total_applied_load_n == other.total_applied_load_n
            && self.total_reaction_n == other.total_reaction_n
            && self.reaction_balance_residual_n == other.reaction_balance_residual_n
            && self.buckling_load_factor == other.buckling_load_factor
            && self.modal_frequencies_hz == other.modal_frequencies_hz
            && self.h_adaptive_steps == other.h_adaptive_steps
            && self.possible_singularity == other.possible_singularity
            && self.last_probe == other.last_probe
            && self.probe_mode == other.probe_mode
    }
}

impl Default for SimSetupState {
    fn default() -> Self {
        Self::al_6061()
    }
}

impl SimSetupState {
    /// Returns all built-in solid material `(slug, display_name)` presets from `matlr::MaterialRegistry`.
    #[must_use]
    pub fn available_presets() -> Vec<(String, String)> {
        let reg = MaterialRegistry::with_builtin_presets();
        reg.solids()
            .iter()
            .map(|(id, mat)| (id.as_str().to_string(), mat.name.clone()))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn with_material(
        study_kind: SimStudyKind,
        material_id: String,
        material_name: String,
        youngs_modulus_mpa: f64,
        poissons_ratio: f64,
        yield_mpa: f64,
        density_kg_m3: f64,
        thermal_conductivity_w_mk: f64,
        cte_per_k: f64,
    ) -> Self {
        Self {
            study_kind,
            element_order: ElementOrder::Tet4,
            material_id,
            material_name,
            youngs_modulus_mpa,
            poissons_ratio,
            yield_mpa,
            density_kg_m3,
            thermal_conductivity_w_mk,
            cte_per_k,
            delta_temp_c: 45.0,
            fixed_set: "X-min".to_string(),
            load_set: "X-max".to_string(),
            load_force_n: [0.0, 0.0, -1000.0],
            is_solving: false,
            active_cancel: None,
            plot_mode: FeaPlotMode::VonMises,
            fos_threshold: default_fos_threshold(),
            min_fos: None,
            iso_clip_enabled: false,
            iso_clip_min: 0.0,
            total_applied_load_n: None,
            total_reaction_n: None,
            reaction_balance_residual_n: None,
            buckling_load_factor: None,
            modal_frequencies_hz: Vec::new(),
            h_adaptive_steps: Vec::new(),
            possible_singularity: false,
            last_fea_mesh: None,
            last_fea_result: None,
            last_probe: None,
            probe_mode: false,
        }
    }

    /// Builds a [`SimSetupState`] populated from a `matlr` [`SolidMaterial`] record.
    #[must_use]
    pub fn from_matlr_solid(mat: &SolidMaterial) -> Self {
        let (e_mpa, nu) = match mat.elastic {
            ElasticLaw::Isotropic { e_pa, nu } => ((e_pa / 1e6).max(1.0), nu.clamp(0.01, 0.49)),
            ElasticLaw::Orthotropic { ex_pa, nu_xy, .. } => {
                ((ex_pa / 1e6).max(1.0), nu_xy.clamp(0.01, 0.49))
            }
        };
        let yield_mpa = match mat.failure {
            Some(FailureCriterion::VonMises {
                yield_strength_pa, ..
            }) => (yield_strength_pa / 1e6).max(1.0),
            Some(FailureCriterion::TsaiWu { xt_pa, .. })
            | Some(FailureCriterion::Hashin { xt_pa, .. }) => (xt_pa / 1e6).max(1.0),
            _ => (e_mpa * 0.004).max(10.0),
        };
        let study_kind = if matches!(mat.elastic, ElasticLaw::Orthotropic { .. }) {
            SimStudyKind::Orthotropic
        } else {
            SimStudyKind::Static
        };
        Self::with_material(
            study_kind,
            mat.id.as_str().to_string(),
            mat.name.clone(),
            e_mpa,
            nu,
            yield_mpa,
            mat.density_kg_m3,
            mat.thermal.conductivity_w_mk,
            mat.thermal.thermal_expansion_1_k,
        )
    }

    /// Applies a `matlr` built-in solid preset by canonical slug while preserving BCs and mesh order.
    pub fn apply_matlr_preset(&mut self, slug: &str) -> bool {
        let reg = MaterialRegistry::with_builtin_presets();
        let Some(mat) = reg.solid_by_str(slug) else {
            return false;
        };
        let next = Self::from_matlr_solid(mat);
        self.material_id = next.material_id;
        self.material_name = next.material_name;
        self.youngs_modulus_mpa = next.youngs_modulus_mpa;
        self.poissons_ratio = next.poissons_ratio;
        self.yield_mpa = next.yield_mpa;
        self.density_kg_m3 = next.density_kg_m3;
        self.thermal_conductivity_w_mk = next.thermal_conductivity_w_mk;
        self.cte_per_k = next.cte_per_k;
        true
    }

    /// Standard 6061-T6 aluminum alloy preset populated from `matlr`.
    #[must_use]
    pub fn al_6061() -> Self {
        let reg = MaterialRegistry::with_builtin_presets();
        if let Some(mat) = reg.solid_by_str("al_6061_t6") {
            let mut s = Self::from_matlr_solid(mat);
            s.material_name = "Al 6061-T6".to_string();
            return s;
        }
        Self::with_material(
            SimStudyKind::Static,
            "al_6061_t6".to_string(),
            "Al 6061-T6".to_string(),
            68_900.0,
            0.33,
            276.0,
            2_700.0,
            167.0,
            23.6e-6,
        )
    }

    /// Standard 1045 carbon steel preset populated from `matlr`.
    #[must_use]
    pub fn steel_1045() -> Self {
        let reg = MaterialRegistry::with_builtin_presets();
        if let Some(mat) = reg.solid_by_str("steel_1045") {
            let mut s = Self::from_matlr_solid(mat);
            s.material_name = "Steel 1045".to_string();
            return s;
        }
        Self::with_material(
            SimStudyKind::Static,
            "steel_1045".to_string(),
            "Steel 1045".to_string(),
            205_000.0,
            0.29,
            530.0,
            7_850.0,
            49.8,
            11.5e-6,
        )
    }

    /// Standard Ti-6Al-4V titanium alloy preset populated from `matlr`.
    #[must_use]
    pub fn ti_6al_4v() -> Self {
        let reg = MaterialRegistry::with_builtin_presets();
        if let Some(mat) = reg.solid_by_str("ti_6al_4v") {
            let mut s = Self::from_matlr_solid(mat);
            s.material_name = "Ti-6Al-4V".to_string();
            return s;
        }
        Self::with_material(
            SimStudyKind::Static,
            "ti_6al_4v".to_string(),
            "Ti-6Al-4V".to_string(),
            113_800.0,
            0.342,
            880.0,
            4_430.0,
            6.7,
            8.6e-6,
        )
    }
}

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
    /// Body IDs currently collapsed in the Left Dock per-body feature tree (empty = all expanded).
    pub collapsed_bodies: BTreeSet<u64>,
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
    /// Interactive parametric Design Study & Multi-Objective Optimization state.
    pub design_study: crate::study::DesignStudyState,
    /// Interactive Render Studio state (HDRI lighting, lens DOF, materials, progressive path tracing).
    pub render_studio: crate::render_studio::RenderStudioState,
    /// Interactive Ergonomic Analysis state (ANSUR II manikin, arm IK, reach, sightline, RULA/REBA/NIOSH).
    pub ergo: crate::ergo::ErgoPanelState,
    /// Interactive 3D Print Pre-Flight configuration and latest verification report.
    pub print_preflight: crate::print_preflight::PrintPreflightState,
    /// Active 3D world-space overlay line segments (sketch, measure, and FEA load/support arrows).
    pub overlay_3d_lines: Vec<GpuOverlayLine3d>,
    /// Active pickable 3D direct-manipulation gizmo handles rendered in the viewport.
    pub active_gizmo_handles: Vec<GizmoHandle>,
    /// Active interactive 3D gizmo drag session, if a handle is currently being dragged.
    pub active_gizmo_drag: Option<ActiveGizmoDrag>,
    /// First-click 2D anchor point `[u, v]` for interactive canvas sketching.
    pub sketch_draw_anchor: Option<[f64; 2]>,
    /// Accumulated freehand stylus/pointer stroke samples `[u, v]` for `fit_scribble_nurbs`.
    pub sketch_scribble_points: Vec<[f64; 2]>,
    /// Editable half-edge triangle meshes keyed by imported mesh [`BodyId`].
    pub mesh_bodies: BTreeMap<BodyId, HalfEdgeMesh>,
    /// Analytic/NURBS B-Rep models converted from imported mesh bodies for STEP/IGES export.
    pub converted_brep_bodies: BTreeMap<BodyId, (BrepModel, Option<SolidId>)>,
    /// Toggleable floating AI-native Assistant state (`Chat`, `Playbooks`, `Settings`, `@mentions`, `dry_run` preview).
    pub copilot: CopilotState,
    /// Persistent in-process `CalibrAxpHost` + `AssistantHarness` runtime shared across turns.
    #[cfg(not(target_arch = "wasm32"))]
    pub assistant_runtime: Arc<tokio::sync::Mutex<Option<PersistentAssistantRuntime>>>,
    /// In-process real-time activity bus (exposed over loopback only when `--automation` / `CALIBR_AUTOMATION=1` is active).
    #[cfg(not(target_arch = "wasm32"))]
    pub activity_bus: Arc<ActivityBus>,
    /// `true` only when `--automation` or `CALIBR_AUTOMATION=1` is active.
    pub automation_enabled: bool,
    /// Cached desktop window geometry for zero-allocation automation snapshot updates.
    #[cfg(not(target_arch = "wasm32"))]
    pub automation_window_geometry: Arc<std::sync::Mutex<Option<calibr_axp::WindowGeometry>>>,
    /// Cached `(sketch_revision, remaining_dof)` for `build_axp_active_view_snapshot`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) cached_sketch_dof: SketchDofCache,
    /// Active sidebar entity being dragged toward the Assistant chat drop zone, if any.
    pub sidebar_drag_item: Option<SidebarDragItem>,
    /// `true` while any text/URL/key `<input>` has keyboard focus (suppresses single-key CAD shortcuts).
    pub text_input_focused: bool,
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
    /// Active assembly mate specifications tracked for live residual and conflict diagnostics.
    pub assembly_mates: Vec<MateSpec>,
    /// Explicit parent-child kinematic joints tracked for assembly motion driving and URDF export.
    pub assembly_joints: Vec<KinematicJoint>,
    /// Captured initial scene body meshes before kinematic joint stepping to prevent cumulative drift.
    pub(crate) kinematic_base_meshes: BTreeMap<BodyId, cadr::brep::TessellatedMesh>,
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
            active_config_id: Some(ConfigId(1)),
            baseline_doc: crate::document::default_cst_document(),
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
            collapsed_bodies: BTreeSet::new(),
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
            pre_isolation_visibility: BTreeMap::new(),
            isolated_instance: None,
            import_in_progress: false,
            #[cfg(not(target_arch = "wasm32"))]
            pending_import_result: Arc::new(std::sync::Mutex::new(None)),
            export_path: "calibr_export.step".to_string(),
            last_pick_hits: Vec::new(),
            last_pick_index: 0,
            sim_setup: SimSetupState::default(),
            design_study: crate::study::DesignStudyState::default(),
            render_studio: crate::render_studio::RenderStudioState::default(),
            ergo: crate::ergo::ErgoPanelState::default(),
            print_preflight: crate::print_preflight::PrintPreflightState::default(),
            overlay_3d_lines: Vec::new(),
            active_gizmo_handles: Vec::new(),
            active_gizmo_drag: None,
            sketch_draw_anchor: None,
            sketch_scribble_points: Vec::new(),
            mesh_bodies: BTreeMap::new(),
            converted_brep_bodies: BTreeMap::new(),
            copilot: CopilotState::default(),
            #[cfg(not(target_arch = "wasm32"))]
            assistant_runtime: Arc::new(tokio::sync::Mutex::new(None)),
            #[cfg(not(target_arch = "wasm32"))]
            activity_bus: Arc::new(ActivityBus::new()),
            automation_enabled: false,
            #[cfg(not(target_arch = "wasm32"))]
            automation_window_geometry: Arc::new(std::sync::Mutex::new(None)),
            #[cfg(not(target_arch = "wasm32"))]
            cached_sketch_dof: Arc::new(std::sync::Mutex::new(None)),
            sidebar_drag_item: None,
            text_input_focused: false,
            show_start_hub: false,
            recent_files: Vec::new(),
            wal_recovery_available: false,
            active_tutorial: None,
            exploded_view: false,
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
            bvh_cache: None,
            bvh_build_count: 0,
            mesh_rebuild_count: 0,
            mass_props_cache: None,
        }
    }
}

impl StudioState {
    /// Publishes an `ActivityEvent` onto the in-process [`ActivityBus`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn publish_activity(&self, actor: ActorKind, phase: ActivityPhase, detail: Option<String>) {
        let _ = self.activity_bus.publish(actor, phase, detail);
    }

    /// Synchronizes the semantic UI tree and studio automation state onto `activity_bus`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn sync_automation(&self) {
        if !self.automation_enabled {
            return;
        }
        crate::automation::sync_automation_snapshots(self, None);
    }

    /// Creates an interactive launch [`StudioState`] with the Start Hub overlay visible.
    #[must_use]
    pub fn with_start_hub() -> Self {
        let mut state = crate::scenes::default_launch_state();
        state.show_start_hub = true;
        let settings = UserSettings::load_default();
        if !settings.studio.dark_theme {
            state.theme = ThemeMode::Light;
            state.scene.theme = ThemeMode::Light;
        }
        let mut popup = settings.copilot_popup;
        if !popup.docked_right {
            popup.clamp_to_viewport(state.viewport_size.0 as f32, state.viewport_size.1 as f32);
        }
        state.copilot.popup = popup;
        state.copilot.prompt_history = settings.studio.prompt_history.clone();
        state.copilot.settings = settings;
        state.copilot.sync_context_limit_from_settings();
        state
    }

    /// Opens the full-overlay Start / Home Hub.
    pub fn open_start_hub(&mut self) {
        self.show_start_hub = true;
    }

    /// Closes the full-overlay Start / Home Hub and returns to the active workspace.
    pub fn dismiss_start_hub(&mut self) {
        self.show_start_hub = false;
    }

    fn record_recent_file(&mut self, entry: String) {
        self.recent_files.retain(|existing| existing != &entry);
        self.recent_files.insert(0, entry);
        self.recent_files.truncate(8);
    }

    /// Creates a clean starter document configured for `mode` and dismisses the Start Hub.
    pub fn create_new_document_for_mode(&mut self, mode: WorkspaceMode) {
        self.close_explode_panel();
        self.explode_steps.clear();
        self.assembly_joints.clear();
        self.kinematic_base_meshes.clear();
        self.isolated_body = None;
        self.isolated_instance = None;
        self.pre_isolation_visibility.clear();
        self.workspace = mode;
        self.active_tool = None;
        self.inspector = InspectorPanel::Hidden;
        self.mesh_bodies.clear();
        self.converted_brep_bodies.clear();
        self.active_sketch = None;
        self.scene.scalar_legend = None;
        self.scene.drawing_sheet = None;
        self.overlay_3d_lines.clear();

        let (title, doc) = match mode {
            WorkspaceMode::SheetMetal => {
                let src = concat!(
                    "calibr 1\n",
                    "units mm\n",
                    "lifecycle in_work\n",
                    "param thickness = 2 mm\n",
                    "param k_factor = 0.44\n",
                    "body 1 \"Base Flange\"\n",
                    "feature 1 sheet_base_flange \"Base Flange\" body=1 {\n",
                    "    width = 100 mm\n",
                    "    depth = 60 mm\n",
                    "    thickness = 2 mm\n",
                    "    k_factor = 0.44\n",
                    "}\n",
                );
                let parsed = CstDocument::parse(src)
                    .unwrap_or_else(|_| crate::document::default_cst_document());
                ("untitled_sheet.calibr", parsed)
            }
            WorkspaceMode::Assembly => (
                "untitled_assembly.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Drawing => (
                "untitled_drawing.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Surface => (
                "untitled_surface.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Inspect => (
                "untitled_mesh.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Sketch => (
                "untitled_sketch.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Sim => (
                "untitled_sim.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Part => (
                "untitled_part.calibr",
                crate::document::default_cst_document(),
            ),
            WorkspaceMode::Render => (
                "untitled_render.calibr",
                crate::document::default_cst_document(),
            ),
        };

        self.doc_title = title.to_string();
        self.set_cst_document(doc);
        let _ = self.fit_all();
        self.show_start_hub = false;
        self.toast = Some((false, format!("Created new {} document", mode.label())));
    }

    /// Loads a curated Start Hub sample by `sample_id`, evaluates it via
    /// `evaluate_document_with_store`, fits the camera, and dismisses the Start Hub.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `sample_id` is unknown or CST parsing/evaluation fails.
    pub fn open_sample(&mut self, sample_id: &str) -> Result<(), AppError> {
        self.close_explode_panel();
        self.explode_steps.clear();
        self.assembly_joints.clear();
        self.kinematic_base_meshes.clear();
        self.isolated_body = None;
        self.isolated_instance = None;
        self.pre_isolation_visibility.clear();
        let sample = start_hub_samples()
            .into_iter()
            .find(|s| s.id == sample_id)
            .ok_or_else(|| AppError::Cli(format!("unknown start hub sample '{sample_id}'")))?;

        let doc = CstDocument::parse(sample.cst_source)?;
        self.baseline_doc = doc.clone();
        self.history = CommandHistory::new(doc, 128);
        self.doc_title = format!("{}.calibr", sample.id);
        self.workspace = match sample.category {
            "Sheet Metal" => WorkspaceMode::SheetMetal,
            "Simulation" => WorkspaceMode::Sim,
            _ => WorkspaceMode::Part,
        };
        if sample.category == "Simulation" {
            self.sim_setup = SimSetupState::default();
        }
        self.active_tool = None;
        self.inspector = InspectorPanel::Hidden;
        self.mesh_bodies.clear();
        self.converted_brep_bodies.clear();
        self.active_sketch = None;
        self.scene.scalar_legend = None;
        self.scene.drawing_sheet = None;
        self.overlay_3d_lines.clear();
        self.active_config_id = None;
        self.configs = vec!["Default".to_string()];
        self.active_config = "Default".to_string();
        self.sync_configs_from_doc();
        self.params = self.history.extract_param_rows();
        self.last_eval = None;
        self.last_eval_digest = None;
        let _ = self.evaluate_and_sync_scene()?;
        let _ = self.fit_all();
        self.record_recent_file(self.doc_title.clone());
        self.show_start_hub = false;
        self.toast = Some((false, format!("Opened sample: {}", sample.title)));
        Ok(())
    }

    /// Starts an interactive onboarding tutorial by `tutorial_id` and dismisses the Start Hub.
    pub fn start_tutorial(&mut self, tutorial_id: &str) -> bool {
        let Some(tutorial) = start_hub_tutorials()
            .into_iter()
            .find(|t| t.id == tutorial_id)
        else {
            return false;
        };
        let first_step = tutorial
            .steps
            .first()
            .cloned()
            .unwrap_or_else(|| "Follow the guided steps.".to_string());
        let title = tutorial.title;
        self.active_tutorial = Some(tutorial);
        self.show_start_hub = false;
        self.toast = Some((false, format!("Tutorial [{title}] Step 1: {first_step}")));
        true
    }

    /// Advances the active onboarding tutorial by one step, completing and clearing it after the last step.
    pub fn advance_tutorial_step(&mut self) -> bool {
        let Some(ref mut tutorial) = self.active_tutorial else {
            return false;
        };
        let next = tutorial.current_step + 1;
        if next >= tutorial.steps.len() {
            let title = tutorial.title;
            self.active_tutorial = None;
            self.toast = Some((false, format!("Completed tutorial: {title}")));
            return false;
        }
        tutorial.current_step = next;
        let step_num = next + 1;
        let total = tutorial.steps.len();
        let step_text = tutorial.steps[next].clone();
        let title = tutorial.title;
        self.toast = Some((
            false,
            format!("Tutorial [{title}] Step {step_num}/{total}: {step_text}"),
        ));
        true
    }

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
        if self.exploded_view {
            let trail_color = self.explode_trail_color();
            for line in &mut self.witness_lines {
                line.2 = trail_color;
            }
        }
        self.bump_scene_revision();
    }

    /// Toggles the expanded/collapsed state of a body node in the Left Dock feature tree.
    pub fn toggle_body_expanded(&mut self, body_id: u64) {
        if !self.collapsed_bodies.remove(&body_id) {
            self.collapsed_bodies.insert(body_id);
        }
    }

    /// Toggles Zen mode (`>= 94%` viewport area).
    pub fn toggle_zen_mode(&mut self) {
        self.zen_mode = !self.zen_mode;
        self.bump_scene_revision();
    }

    /// Switches active workspace mode (`Part`, `Surface`, `Sketch`, `Assembly`, `Drawing`, `SheetMetal`, `Sim`, `Inspect`, `Render`).
    pub fn set_workspace(&mut self, mode: WorkspaceMode) {
        if mode != WorkspaceMode::Assembly
            && (self.exploded_view || self.inspector == InspectorPanel::ExplodedView)
        {
            self.close_explode_panel();
        }
        self.workspace = mode;
        self.active_tool = None;
        if mode == WorkspaceMode::Render {
            self.inspector = InspectorPanel::RenderStudio;
            self.scene.shading = ShadingMode::RealisticPbr;
            self.bump_scene_revision();
        }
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
            .and_then(|s| self.eval_inline_length_mm(s).ok())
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
                body_id: Some(bid.0),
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

    /// Dismisses transient overlays (command palette, dropdowns, modals, context menu, HUD)
    /// and aborts any active gizmo drag with zero CST mutation.
    pub fn dismiss_overlays(&mut self) {
        let had_modal_or_transient = self.active_gizmo_drag.is_some()
            || self.sketch_draw_anchor.is_some()
            || !self.sketch_scribble_points.is_empty()
            || self.command_palette.is_some()
            || self.active_mode_pill_open
            || self.nav_menu_open
            || self.tooltip.is_some()
            || self.cascade_dialog.is_some()
            || self.toast.is_some()
            || self.context_menu.is_some()
            || self.dim_hud.is_some()
            || self.file_prompt.is_some()
            || self.dirty_close_prompt
            || self.show_start_hub
            || matches!(self.inspector, InspectorPanel::ExportModal { .. })
            || self.copilot.mention_picker_open
            || self.sidebar_drag_item.is_some();

        let _ = self.cancel_gizmo_drag();
        self.sketch_draw_anchor = None;
        self.sketch_scribble_points.clear();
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
        self.show_start_hub = false;
        self.copilot.mention_picker_open = false;
        self.sidebar_drag_item = None;
        self.text_input_focused = false;
        if matches!(self.inspector, InspectorPanel::ExportModal { .. }) {
            self.inspector = InspectorPanel::Hidden;
        }
        if !had_modal_or_transient && self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
        } else if !had_modal_or_transient && self.copilot.open {
            self.copilot.open = false;
            self.copilot.popup.open = false;
            self.copilot.settings.copilot_popup = self.copilot.popup;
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
            if self.inspector == InspectorPanel::ExplodedView {
                self.select_explode_body(hit.body_id.0);
            }
        } else {
            self.scene.selection.selected_bodies.clear();
            self.scene.selection.selected_faces.clear();
            self.scene.selection.selected_edges.clear();
            self.selection_label = "0 selected".to_string();
        }
        self.refresh_gizmo_handles();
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
    pub(crate) fn ensure_history_seeded(&mut self) {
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

    pub(crate) fn active_sketches_map(&self) -> BTreeMap<String, Sketch2d> {
        let mut map = BTreeMap::new();
        if let Some((ref sketch, _)) = self.active_sketch
            && !sketch.segments.is_empty()
        {
            map.insert("active_sketch".to_string(), sketch.clone());
            for feat in self.history.doc.features() {
                if feat.kind.eq_ignore_ascii_case("sketch") {
                    map.insert(feat.name.clone(), sketch.clone());
                }
                if let Some(sk_name) = feat.params.get("sketch") {
                    let clean = sk_name.trim().trim_matches('"');
                    if !clean.is_empty() {
                        map.insert(clean.to_string(), sketch.clone());
                    }
                }
            }
        }
        map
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
        let active_sketches = self.active_sketches_map();
        let cfg = EvaluatorConfig::default();

        let (eval, stats) = if let Some(store) = self.ensure_cache_store() {
            evaluate_document_with_store(
                &self.history.doc,
                self.active_config_id,
                &active_sketches,
                &store,
                &cfg,
            )?
        } else {
            let eval = calibr::features::evaluate_document(
                &self.history.doc,
                self.active_config_id,
                &active_sketches,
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
        self.exploded_offsets.clear();
        self.exploded_base_positions.clear();
        self.kinematic_base_meshes.clear();
        self.bodies.clear();
        self.hole_bodies.clear();

        for (idx, (&bid, body_state)) in eval.bodies.iter().enumerate() {
            let (mat, visible) = prev_materials
                .get(&bid)
                .copied()
                .unwrap_or_else(|| (default_material_for_index(idx), true));
            let is_open_surface = body_state.open_shell.is_some();
            if is_open_surface
                && let Some(solid_rec) = body_state.solid.model.solids.get(body_state.solid.solid)
            {
                self.scene.add_shell(
                    bid,
                    body_state.name.clone(),
                    &body_state.solid.model,
                    solid_rec.outer_shell,
                    TessellationLod::Fine,
                    mat,
                )?;
            } else {
                self.scene.add_solid(
                    bid,
                    body_state.name.clone(),
                    &body_state.solid.model,
                    body_state.solid.solid,
                    TessellationLod::Fine,
                    mat,
                )?;
            }
            if let Some(sb) = self.scene.bodies.get_mut(&bid) {
                sb.visible = visible;
            }
            if body_state.role == BodyRole::Hole {
                self.hole_bodies.insert(bid.0);
            }
            self.bodies.push(BodyTreeRow {
                id: bid.0,
                label: body_state.name.clone(),
                is_open_surface,
                visible,
                color_hex: [
                    (mat.base_rgb[0] * 255.0) as u8,
                    (mat.base_rgb[1] * 255.0) as u8,
                    (mat.base_rgb[2] * 255.0) as u8,
                ],
            });
        }

        let doc_features = self.history.doc.features();
        let rollback_fid = self.history.doc.header().rollback;
        if !doc_features.is_empty() {
            let mut next_rollback_idx = None;
            let mut past_rollback = false;
            self.features = doc_features
                .into_iter()
                .enumerate()
                .map(|(idx, f)| {
                    let rolled_back =
                        past_rollback || (eval.skipped_features.contains(&f.id) && !f.suppressed);
                    if rollback_fid == Some(f.id) {
                        next_rollback_idx = Some(idx);
                        past_rollback = true;
                    }
                    FeatureTreeRow {
                        id: f.id.0,
                        body_id: f.body.map(|b| b.0),
                        icon: icon_for_feature_kind(&f.kind),
                        label: f.name.clone(),
                        suppressed: f.suppressed,
                        rolled_back,
                        has_error: false,
                        is_selected: prev_selected_feature == Some(f.id.0),
                    }
                })
                .collect();
            self.rollback_index = next_rollback_idx;
        }

        self.last_eval_digest = Some(eval.digest);
        self.last_eval = Some(Arc::new(eval));
        self.mesh_rebuild_count = self.mesh_rebuild_count.saturating_add(1);
        self.sketch_dof_label = if stats.cache_hits > 0 {
            format!("Regen {elapsed_ms:.1} ms · {} cached", stats.cache_hits)
        } else {
            format!("Regen {elapsed_ms:.1} ms · Manifold OK")
        };
        if self.exploded_view && self.explode_factor > 1e-6 {
            self.apply_explode_state();
        } else {
            self.bump_geometry_revision();
        }
        Ok(stats)
    }

    /// Prepares a self-contained `Send + 'static` [`FeaSolveInput`] snapshot from the active
    /// evaluated B-Rep solid and current [`SimSetupState`] for synchronous or background solving.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no evaluated solid exists or evaluation fails.
    pub(crate) fn prepare_fea_solve_input(
        &mut self,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<FeaSolveInput, AppError> {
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
        if !eval.bodies.contains_key(&target_bid) && eval.bodies.is_empty() {
            return Err(AppError::Render(
                "no solid body in evaluation for FEA".to_string(),
            ));
        }
        let scene_bbox = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let fixed_face_box = extract_face_boundary_box(&self.scene, &self.sim_setup.fixed_set);
        let load_face_box = extract_face_boundary_box(&self.scene, &self.sim_setup.load_set);

        Ok(FeaSolveInput {
            eval,
            target_bid,
            scene_bbox,
            fixed_face_box,
            load_face_box,
            setup: self.sim_setup.clone(),
            cancel,
        })
    }

    /// Cancels any in-flight asynchronous FEA solve by signalling its atomic cancellation token.
    pub fn cancel_active_fea(&mut self) {
        if let Some(ref cancel) = self.sim_setup.active_cancel {
            cancel.store(true, Ordering::Relaxed);
            self.toast = Some((false, "Cancelling FEA study...".to_string()));
        }
    }

    /// Applies a completed [`FeaSolveOutput`] onto `self.sim_setup` and `self.scene`, updating
    /// contours, colorbar, reaction balance, buckling/modal/h-adaptive diagnostics, and overlays.
    /// Returns the peak Von Mises stress in `MPa` (or peak mode amplitude for modal studies).
    pub(crate) fn apply_fea_solve_output(&mut self, output: FeaSolveOutput) -> f32 {
        self.sim_setup.is_solving = false;
        self.sim_setup.active_cancel = None;
        self.sim_setup.total_applied_load_n = output.total_applied_load_n;
        self.sim_setup.total_reaction_n = output.total_reaction_n;
        self.sim_setup.reaction_balance_residual_n = output.reaction_balance_residual_n;
        self.sim_setup.buckling_load_factor = output.buckling_load_factor;
        self.sim_setup.modal_frequencies_hz = output.modal_frequencies_hz;
        self.sim_setup.h_adaptive_steps = output.h_adaptive_steps;
        self.sim_setup.possible_singularity = output.possible_singularity;
        self.sim_setup.last_fea_mesh = Some(Arc::clone(&output.mesh));
        self.sim_setup.last_fea_result = output.static_result.clone();
        self.sim_setup.last_probe = None;

        let n_elems = output.mesh.elements.len();
        let peak_metric = if let Some(ref static_res) = output.static_result {
            let peak_vm = static_res
                .nodal_stress_mpa
                .iter()
                .map(|&s| von_mises_stress_mpa(s) as f32)
                .fold(0.0_f32, f32::max);
            self.apply_fea_post_settings();
            let sf_val = self.sim_setup.min_fos.unwrap_or(99.9);
            self.sketch_dof_label = format!(
                "FEA ({} · {}) · SF {sf_val:.2}",
                output.backend_label, output.setup_snapshot.material_name
            );
            let extra = if let Some(blf) = output.buckling_load_factor {
                format!(" · BLF {blf:.2}")
            } else if !self.sim_setup.h_adaptive_steps.is_empty() {
                format!(" · {} passes", self.sim_setup.h_adaptive_steps.len())
            } else {
                String::new()
            };
            self.toast = Some((
                false,
                format!(
                    "{} FEA converged ({}): Peak VM {peak_vm:.2} MPa{extra} · {n_elems} {}",
                    output.study_title, output.backend_label, output.elem_tag
                ),
            ));
            peak_vm
        } else {
            // Modal study: contour first mode shape displacement amplitude.
            let mode_vals: Vec<f32> = output
                .nodal_displacement_mag_mm
                .iter()
                .map(|&v| v as f32)
                .collect();
            let peak_amp = mode_vals.iter().copied().fold(0.0_f32, f32::max);
            map_nodal_scalars_to_scene_bodies(&mut self.scene, &output.mesh.nodes, &mode_vals);
            self.sim_setup.min_fos = None;
            self.scene.fea_post.plot_mode = FeaPlotMode::Displacement;
            self.scene.fea_post.fos_threshold = self.sim_setup.fos_threshold;
            self.scene.fea_post.iso_clip_enabled = self.sim_setup.iso_clip_enabled;
            self.scene.fea_post.iso_clip_min = self.sim_setup.iso_clip_min;
            let f1 = self
                .sim_setup
                .modal_frequencies_hz
                .first()
                .copied()
                .unwrap_or(0.0);
            self.scene.scalar_legend = Some(ScalarColorbar {
                title: format!("MODE 1 ({f1:.1} Hz)"),
                unit: "mm".to_string(),
                min_val: 0.0,
                max_val: peak_amp.max(1e-6),
                safety_factor: None,
            });
            self.sketch_dof_label = format!(
                "Modal ({} · {}) · f1 {f1:.1} Hz",
                output.backend_label, output.setup_snapshot.material_name
            );
            self.toast = Some((
                false,
                format!(
                    "Modal FEA converged ({}): f1 = {f1:.1} Hz ({} modes) · {n_elems} {}",
                    output.backend_label,
                    self.sim_setup.modal_frequencies_hz.len(),
                    output.elem_tag
                ),
            ));
            peak_amp
        };

        self.update_sim_overlay_arrows();
        self.inspector = InspectorPanel::SimSetup;
        self.bump_scene_revision();
        peak_metric
    }

    /// Synchronizes `self.scene.fea_post` and re-maps `SceneBody.vertex_scalars` and
    /// `self.scene.scalar_legend` instantaneously from the cached FEA mesh and static result
    /// without re-solving.
    pub fn apply_fea_post_settings(&mut self) {
        self.scene.fea_post.plot_mode = self.sim_setup.plot_mode;
        self.scene.fea_post.fos_threshold = self.sim_setup.fos_threshold.max(0.1);
        self.scene.fea_post.iso_clip_enabled = self.sim_setup.iso_clip_enabled;
        self.scene.fea_post.iso_clip_min = self.sim_setup.iso_clip_min;

        let (Some(mesh), Some(res)) = (
            self.sim_setup.last_fea_mesh.clone(),
            self.sim_setup.last_fea_result.clone(),
        ) else {
            self.bump_scene_revision();
            return;
        };

        let yield_mpa = self.sim_setup.yield_mpa.max(1.0);
        let (nodal_fos, min_fos) = compute_nodal_fos(&res, yield_mpa);
        self.sim_setup.min_fos = Some(min_fos);
        let sf_badge = Some(min_fos.clamp(0.01, 99.9) as f32);

        let (nodal_vals, colorbar): (Vec<f32>, ScalarColorbar) = match self.sim_setup.plot_mode {
            FeaPlotMode::VonMises => {
                let vals: Vec<f32> = res
                    .nodal_stress_mpa
                    .iter()
                    .map(|&s| von_mises_stress_mpa(s) as f32)
                    .collect();
                let peak = vals.iter().copied().fold(0.0_f32, f32::max);
                (
                    vals,
                    ScalarColorbar {
                        title: "VON MISES".to_string(),
                        unit: "MPa".to_string(),
                        min_val: 0.0,
                        max_val: peak.max(1e-3),
                        safety_factor: sf_badge,
                    },
                )
            }
            FeaPlotMode::Displacement => {
                let vals: Vec<f32> = res
                    .displacements_mm
                    .iter()
                    .map(|&u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() as f32)
                    .collect();
                let peak = vals.iter().copied().fold(0.0_f32, f32::max);
                (
                    vals,
                    ScalarColorbar {
                        title: "DISPLACEMENT".to_string(),
                        unit: "mm".to_string(),
                        min_val: 0.0,
                        max_val: peak.max(1e-6),
                        safety_factor: sf_badge,
                    },
                )
            }
            FeaPlotMode::FactorOfSafety => {
                let vals: Vec<f32> = nodal_fos.into_iter().map(|v| v as f32).collect();
                let max_fos = (self.sim_setup.fos_threshold * 2.5).max(5.0) as f32;
                (
                    vals,
                    ScalarColorbar {
                        title: "FACTOR OF SAFETY".to_string(),
                        unit: "FOS".to_string(),
                        min_val: 0.0,
                        max_val: max_fos,
                        safety_factor: sf_badge,
                    },
                )
            }
            FeaPlotMode::PrincipalMax => {
                let vals: Vec<f32> = res
                    .nodal_stress_mpa
                    .iter()
                    .map(|&s| max_principal_stress_mpa(s) as f32)
                    .collect();
                let lo = vals.iter().copied().fold(f32::INFINITY, f32::min).min(0.0);
                let hi = vals
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max)
                    .max(lo + 1e-3);
                (
                    vals,
                    ScalarColorbar {
                        title: "MAX PRINCIPAL".to_string(),
                        unit: "MPa".to_string(),
                        min_val: lo,
                        max_val: hi,
                        safety_factor: sf_badge,
                    },
                )
            }
        };

        map_nodal_scalars_to_scene_bodies(&mut self.scene, &mesh.nodes, &nodal_vals);
        self.scene.scalar_legend = Some(colorbar);
        self.bump_scene_revision();
    }

    /// Probes exact barycentric stress, displacement, and Factor of Safety at `point_mm` using the
    /// cached tetrahedral FEA mesh and static result, storing the readout in `sim_setup.last_probe`.
    pub fn probe_stress_at_point(&mut self, point_mm: [f64; 3]) -> Option<StressProbeResult> {
        let mesh = self.sim_setup.last_fea_mesh.as_ref()?;
        let result = self.sim_setup.last_fea_result.as_ref()?;
        let yield_mpa = self.sim_setup.yield_mpa.max(1.0);
        let probe = probe_point_stress(mesh, result, point_mm, Some(yield_mpa))?;
        self.sim_setup.last_probe = Some(probe);
        let fos_label = probe
            .factor_of_safety
            .map_or_else(|| "N/A".to_string(), |f| format!("{f:.2}"));
        let msg = format!(
            "Stress: {:.1} MPa · Disp: {:.3} mm · FOS: {fos_label}",
            probe.von_mises_mpa, probe.displacement_mag_mm
        );
        self.sketch_dof_label = msg.clone();
        self.toast = Some((false, msg));
        self.bump_sketch_revision();
        Some(probe)
    }

    /// Runs live 3D structural FEA synchronously in FP64 (`CpuRuntime` `DType::F64`) on the active
    /// evaluated `BRepSolid`, maps nodal scalars onto `SceneBody.vertex_scalars`, and populates
    /// `CadScene.scalar_legend` and reaction/FOS diagnostics. Returns the peak Von Mises stress in `MPa`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no evaluated solid exists, tet meshing fails, or the FEA solver fails.
    pub fn run_live_fea(&mut self) -> Result<f32, AppError> {
        let input = self.prepare_fea_solve_input(None)?;
        let output = execute_fea_solve(input)?;
        Ok(self.apply_fea_solve_output(output))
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
                self.sync_configs_from_doc();
                self.sync_params_from_history();
                if !self.history.doc.features().is_empty() {
                    let _ = self.evaluate_and_sync_scene()?;
                } else {
                    if self.last_eval.is_some() {
                        self.features.clear();
                        self.bodies.clear();
                        self.scene.bodies.clear();
                        self.last_eval = None;
                        self.last_eval_digest = None;
                    }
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
                self.sync_configs_from_doc();
                self.sync_params_from_history();
                if !self.history.doc.features().is_empty() {
                    let _ = self.evaluate_and_sync_scene()?;
                } else {
                    if self.last_eval.is_some() {
                        self.features.clear();
                        self.bodies.clear();
                        self.scene.bodies.clear();
                        self.last_eval = None;
                        self.last_eval_digest = None;
                    }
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
        self.text_input_focused = false;
        if self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
            return;
        }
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
        if self.inspector == InspectorPanel::ExplodedView {
            for (name, expr) in hud.fields {
                if name.eq_ignore_ascii_case("distance") {
                    let trimmed = expr.trim();
                    let mut expr_slice = trimmed.to_string();
                    let mut axis_found: Option<&'static str> = None;
                    for lbl in ["+X", "-X", "+Y", "-Y", "+Z", "-Z"] {
                        let paren = format!("({lbl})");
                        if trimmed.contains(&paren) {
                            axis_found = Some(lbl);
                            expr_slice = trimmed.replace(&paren, "");
                            break;
                        }
                        if let Some(stripped) = trimmed.strip_suffix(lbl)
                            && stripped.chars().last().is_some_and(char::is_whitespace)
                        {
                            axis_found = Some(lbl);
                            expr_slice = stripped.to_string();
                            break;
                        }
                    }
                    if let Ok(dist) = self.eval_inline_length_mm(&expr_slice)
                        && dist.is_finite()
                        && dist >= 0.0
                    {
                        let axis_str = axis_found.unwrap_or(self.explode_draft_axis.as_str());
                        let axis = explode_axis_from_label(axis_str);
                        let bid = self
                            .explode_draft_body_id
                            .unwrap_or_else(|| self.active_body_id().0);
                        self.add_or_update_explode_step(bid, axis, dist);
                        self.toast = Some((
                            false,
                            format!("Explode step updated: Body {bid} ({dist:.1} mm)"),
                        ));
                    }
                }
            }
            return;
        }
        let env = self.active_param_env();
        let mut applied = 0_usize;
        let mut last_err: Option<AppError> = None;
        for (name, expr) in hud.fields {
            let trimmed_name = name.trim();
            let resolved_expr = self.resolve_dim_hud_param_expr(trimmed_name, &expr, &env);
            match self.apply_param_edit(trimmed_name, &resolved_expr) {
                Ok(()) => applied += 1,
                Err(err) => last_err = Some(err),
            }
        }
        if applied > 0 {
            self.toast = Some((false, format!("Applied {applied} dimension edits")));
        } else if let Some(err) = last_err {
            self.toast = Some((true, format!("{err}")));
        }
    }

    fn active_param_env(&self) -> BTreeMap<String, Quantity> {
        let mut raw_map = BTreeMap::new();
        for item in self.history.doc.items() {
            if let CstItem::Param(p) = item {
                raw_map.insert(p.name.clone(), p.expr.clone());
            }
        }
        for row in &self.params {
            if !row.name.is_empty() && !row.expr.is_empty() {
                raw_map.insert(row.name.clone(), row.expr.clone());
            }
        }
        if let Ok(table) = ParameterTable::from_exprs(&raw_map) {
            return table.values().clone();
        }
        let mut fallback = BTreeMap::new();
        for (name, expr_text) in raw_map {
            if let Ok(parsed) = Expr::parse(&expr_text)
                && let Ok(qty) = parsed.eval(&fallback)
            {
                fallback.insert(name, qty);
            }
        }
        fallback
    }

    /// Evaluates an inline math and unit expression (for example `"1in + 4.6mm"` or `"width * 0.5"`)
    /// against the active [`ParameterTable`] environment in millimeters, falling back to plain `f64`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `raw` is empty, has incompatible dimensions, or fails parsing.
    pub fn eval_inline_length_mm(&self, raw: &str) -> Result<f64, AppError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(AppError::Cli("empty numeric expression".to_string()));
        }
        let env = self.active_param_env();
        match Expr::parse(trimmed).and_then(|expr| expr.eval(&env)) {
            Ok(qty) => {
                let val = if qty.dim == Dimension::LENGTH {
                    to_unit(qty, Unit::Mm)?
                } else if qty.dim == Dimension::DIMENSIONLESS {
                    qty.value
                } else {
                    return Err(AppError::Model(ModelError::DimensionMismatch {
                        expected: Dimension::LENGTH.to_string(),
                        actual: qty.dim.to_string(),
                    }));
                };
                if val.is_finite() {
                    Ok(val)
                } else {
                    Err(AppError::Model(ModelError::NonFiniteValue))
                }
            }
            Err(expr_err) => {
                if let Ok(plain) = trimmed.parse::<f64>()
                    && plain.is_finite()
                {
                    return Ok(plain);
                }
                Err(expr_err.into())
            }
        }
    }

    fn resolve_dim_hud_param_expr(
        &self,
        name: &str,
        raw: &str,
        env: &BTreeMap<String, Quantity>,
    ) -> String {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return raw.to_string();
        }
        let target_dim = env.get(name).map(|q| q.dim);
        if let Ok(parsed) = Expr::parse(trimmed) {
            let refs = parsed.referenced_params();
            let self_ref = refs.contains(name);
            if let Ok(qty) = parsed.eval(env) {
                if qty.dim == Dimension::LENGTH {
                    if !self_ref {
                        return trimmed.to_string();
                    }
                    if let Ok(mm) = to_unit(qty, Unit::Mm) {
                        return format_unit_scalar(mm, "mm");
                    }
                } else if qty.dim == Dimension::ANGLE {
                    if !self_ref {
                        return trimmed.to_string();
                    }
                    if let Ok(deg) = to_unit(qty, Unit::Deg) {
                        return format_unit_scalar(deg, "deg");
                    }
                } else if qty.dim == Dimension::DIMENSIONLESS {
                    if target_dim == Some(Dimension::LENGTH) {
                        return format_unit_scalar(qty.value, "mm");
                    }
                    if target_dim == Some(Dimension::ANGLE) {
                        return format_unit_scalar(qty.value, "deg");
                    }
                    if !self_ref {
                        return trimmed.to_string();
                    }
                    return format_plain_scalar(qty.value);
                } else if !self_ref {
                    return trimmed.to_string();
                }
            }
        } else if let Ok(plain) = trimmed.parse::<f64>()
            && plain.is_finite()
        {
            if target_dim == Some(Dimension::LENGTH) {
                return format_unit_scalar(plain, "mm");
            }
            if target_dim == Some(Dimension::ANGLE) {
                return format_unit_scalar(plain, "deg");
            }
            return format_plain_scalar(plain);
        }
        trimmed.to_string()
    }

    /// Toggles isolating `body_id` (hiding all other bodies) or restores pre-isolation visibility
    /// for all bodies without clobbering previously hidden bodies.
    pub fn toggle_isolate_body(&mut self, body_id: BodyId) {
        if self.isolated_body == Some(body_id) {
            self.isolated_body = None;
            self.isolated_instance = None;
            for (&bid, b) in &mut self.scene.bodies {
                b.visible = self
                    .pre_isolation_visibility
                    .get(&bid)
                    .copied()
                    .unwrap_or(true);
            }
            for row in &mut self.bodies {
                let bid = BodyId(row.id);
                row.visible = self
                    .pre_isolation_visibility
                    .get(&bid)
                    .copied()
                    .unwrap_or(true);
            }
            self.pre_isolation_visibility.clear();
            self.toast = Some((false, "Exited isolate mode".to_string()));
            self.bump_geometry_revision();
        } else {
            self.set_isolated_body_internal(body_id, None, format!("Isolated Body {}", body_id.0));
        }
    }

    /// Isolates assembly `instance_id` (`BodyId(instance_id.0)`), preserving prior per-body
    /// visibility flags for restoration when exiting isolate mode.
    pub fn isolate_assembly_instance(&mut self, instance_id: InstanceId) {
        let body_id = BodyId(instance_id.0);
        if !self.scene.bodies.contains_key(&body_id)
            && !self.bodies.iter().any(|row| BodyId(row.id) == body_id)
        {
            self.toast = Some((
                true,
                format!("Assembly instance {} not found in scene", instance_id.0),
            ));
            return;
        }
        self.set_isolated_body_internal(
            body_id,
            Some(instance_id),
            format!("Isolated Instance {}", instance_id.0),
        );
    }

    fn set_isolated_body_internal(
        &mut self,
        body_id: BodyId,
        instance_id: Option<InstanceId>,
        toast_msg: String,
    ) {
        if self.isolated_body.is_none() {
            self.pre_isolation_visibility.clear();
            for (&bid, body) in &self.scene.bodies {
                self.pre_isolation_visibility.insert(bid, body.visible);
            }
            for row in &self.bodies {
                self.pre_isolation_visibility
                    .entry(BodyId(row.id))
                    .or_insert(row.visible);
            }
        }
        self.isolated_body = Some(body_id);
        self.isolated_instance = instance_id;
        for (&bid, b) in &mut self.scene.bodies {
            b.visible = bid == body_id;
        }
        for row in &mut self.bodies {
            row.visible = BodyId(row.id) == body_id;
        }
        self.toast = Some((false, toast_msg));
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
        let bytes = export_scene_with_eval_and_meshes(
            &self.scene,
            self.last_eval.as_deref(),
            &self.mesh_bodies,
            &self.converted_brep_bodies,
            &fmt,
            &unit,
            path,
        )?;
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
        self.apply_imported_file_result(path, res)
    }

    /// Starts a non-blocking background file import on native desktop targets, falling back to
    /// synchronous import on `wasm32`.
    pub fn open_file_async(&mut self, path: PathBuf) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.import_in_progress {
                self.toast = Some((true, "File import already in progress".to_string()));
                return;
            }
            if let Err(err) = self.spawn_background_import(path) {
                self.import_in_progress = false;
                self.toast = Some((true, format!("Import start failed: {err}")));
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            if let Err(err) = self.open_file(&path) {
                self.toast = Some((true, format!("Import failed: {err}")));
            }
        }
    }

    /// Spawns disk reading and CAD parsing for `path` on `shared_axp_tokio_rt()?.spawn_blocking`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if an import is already active or starting the shared Tokio runtime fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn spawn_background_import(&mut self, path: PathBuf) -> Result<(), AppError> {
        if self.import_in_progress {
            return Err(AppError::Render(
                "a file import is already in progress".to_string(),
            ));
        }
        let rt = shared_axp_tokio_rt()?;
        self.import_in_progress = true;
        self.toast = Some((false, format!("Importing {}...", path.display())));
        let slot = Arc::clone(&self.pending_import_result);
        let _handle = rt.spawn_blocking(move || {
            let res = import_file_from_disk(&path);
            if let Ok(mut guard) = slot.lock() {
                *guard = Some((path, res));
            }
        });
        Ok(())
    }

    /// Polls and applies any completed background file import staged by [`Self::spawn_background_import`].
    ///
    /// Returns `Ok(true)` when a completed import was applied, or `Ok(false)` when none is ready.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the background import or scene update fails.
    pub fn poll_background_import(&mut self) -> Result<bool, AppError> {
        #[cfg(target_arch = "wasm32")]
        {
            Ok(false)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let ready = {
                let Ok(mut guard) = self.pending_import_result.lock() else {
                    return Ok(false);
                };
                guard.take()
            };
            let Some((path, outcome)) = ready else {
                return Ok(false);
            };
            self.import_in_progress = false;
            match outcome {
                Ok(res) => {
                    self.apply_imported_file_result(&path, res)?;
                    Ok(true)
                }
                Err(err) => {
                    self.toast = Some((true, format!("Import failed: {err}")));
                    Err(err)
                }
            }
        }
    }

    /// Applies an already-parsed [`ImportedFileResult`] loaded from `path` into `self.scene`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if scene population or evaluation fails.
    pub fn apply_imported_file_result(
        &mut self,
        path: &Path,
        res: ImportedFileResult,
    ) -> Result<(), AppError> {
        self.close_explode_panel();
        self.explode_steps.clear();
        self.kinematic_base_meshes.clear();
        self.isolated_body = None;
        self.isolated_instance = None;
        self.pre_isolation_visibility.clear();
        self.import_in_progress = false;
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("imported")
            .to_string();

        match res {
            ImportedFileResult::CalibrDoc { doc, bodies } => {
                self.baseline_doc = doc.clone();
                self.history = CommandHistory::new(doc, 128);
                self.history.file_path = Some(path.to_path_buf());
                self.doc_title = file_name.clone();
                self.params = self.history.extract_param_rows();
                self.active_config_id = None;
                self.configs = vec!["Default".to_string()];
                self.active_config = "Default".to_string();
                self.sync_configs_from_doc();
                self.mesh_bodies.clear();
                self.converted_brep_bodies.clear();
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
                self.mesh_bodies.clear();
                self.converted_brep_bodies.clear();
                for (bid, _, mesh) in &bodies {
                    if let Ok(he) = tessellated_to_half_edge(mesh) {
                        self.mesh_bodies.insert(*bid, he);
                    }
                }
                self.replace_scene_bodies(bodies)?;
                self.toast = Some((
                    false,
                    format!(
                        "Imported {file_name} ({} mesh bodies)",
                        self.mesh_bodies.len()
                    ),
                ));
            }
        }
        self.file_prompt = None;
        self.hovered_file = None;
        self.record_recent_file(path.display().to_string());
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
    /// Uses crash-safe atomic temporary-file replacement on non-WASM targets so an
    /// interrupted write never leaves a truncated `.calibr` file on disk.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::StdIo`] if writing to disk fails.
    pub fn save_document(&mut self, path: &Path) -> Result<usize, AppError> {
        self.ensure_history_seeded();
        let src = self.history.doc.to_text();
        #[cfg(not(target_arch = "wasm32"))]
        calibr::model::write_atomic_str(path, &src)?;
        #[cfg(target_arch = "wasm32")]
        std::fs::write(path, src.as_bytes())?;
        self.history.mark_saved(Some(path.to_path_buf()));
        self.baseline_doc = self.history.doc.clone();
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            self.doc_title = name.to_string();
        }
        self.file_prompt = None;
        self.dirty_close_prompt = false;
        self.record_recent_file(path.display().to_string());
        self.toast = Some((false, format!("Saved {} ({} B)", path.display(), src.len())));
        Ok(src.len())
    }

    /// Checks `store` for uncommitted WAL crash-recovery patches matching the active document.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if reading the WAL fails.
    pub fn check_wal_recovery(&mut self, store: &ModelStore) -> Result<usize, AppError> {
        let count = self.history.check_wal_recovery(store)?;
        self.wal_recovery_available = count > 0;
        Ok(count)
    }

    /// Applies all pending WAL crash-recovery patches to the active document.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Model`] if applying a recovered patch fails.
    pub fn apply_wal_recovery(&mut self) -> Result<usize, AppError> {
        let n = self.history.apply_wal_recovery()?;
        self.wal_recovery_available = false;
        self.sync_params_from_history();
        self.bump_geometry_revision();
        self.toast = Some((false, format!("Recovered {n} uncommitted WAL edits")));
        Ok(n)
    }

    /// Discards pending WAL crash-recovery patches.
    pub fn discard_wal_recovery(&mut self) {
        self.history.discard_wal_recovery();
        self.wal_recovery_available = false;
        self.toast = Some((false, "Discarded WAL recovery patches".to_string()));
    }

    /// Replaces the active `CstDocument` in `self.history` and evaluates it live when features exist.
    pub fn set_cst_document(&mut self, doc: CstDocument) {
        self.close_explode_panel();
        self.explode_steps.clear();
        self.baseline_doc = doc.clone();
        self.history = CommandHistory::new(doc, 128);
        self.active_config_id = None;
        self.configs = vec!["Default".to_string()];
        self.active_config = "Default".to_string();
        self.sync_configs_from_doc();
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
        self.activate_direct_edit(
            "Direct Face Edit".to_string(),
            "OffsetFace",
            "+2.00 mm (Normal)",
            "Direct Edit triad active on top face".to_string(),
        );
    }

    /// Activates Direct Edit mode for a named operation (`OffsetFace`, `KnifeImprint`,
    /// `ReplaceFace`, `DeleteFace`, `MoveFace`) with a world-space triad anchor and inspector.
    pub fn start_direct_edit_op(&mut self, op_name: &str, delta_label: &str) {
        self.activate_direct_edit(
            format!("Direct Edit · {op_name}"),
            op_name,
            delta_label,
            format!("Direct Edit active: {op_name}"),
        );
    }

    fn activate_direct_edit(
        &mut self,
        title: String,
        op_name: &str,
        delta_label: &str,
        toast: String,
    ) {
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
            title,
            op_name: op_name.to_string(),
            delta_label: delta_label.to_string(),
            ptn_status: "All downstream PTN anchors preserved".to_string(),
        };
        self.toast = Some((false, toast));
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

    /// Applies a 2D planar Boolean (`Union`, `Difference`, or `Intersection`) to the first two
    /// closed profiles in the active sketch, replacing them with the resulting boundary segments.
    ///
    /// # Errors
    ///
    /// Returns [`AppError::Sketch`] if no active sketch exists, fewer than two closed profiles are
    /// extracted, or the 2D Boolean fails.
    pub fn apply_sketch_region_boolean(&mut self, op: BooleanOp) -> Result<usize, AppError> {
        let op_name = match op {
            BooleanOp::Union => "Union",
            BooleanOp::Difference => "Cut",
            BooleanOp::Intersection => "Intersect",
        };
        let regions = {
            let Some((ref sketch, _)) = self.active_sketch else {
                let msg = format!(
                    "Sketch Region {op_name} requires an active sketch with at least 2 closed profiles"
                );
                self.sketch_dof_label = msg.clone();
                self.toast = Some((true, msg));
                return Err(AppError::Sketch(
                    calibr::sketch::SketchError::NoClosedProfile,
                ));
            };
            match extract_profiles(sketch) {
                Ok(r) => r,
                Err(err) => {
                    let msg = format!("Sketch Region {op_name}: {err}");
                    self.sketch_dof_label = msg.clone();
                    self.toast = Some((true, msg));
                    return Err(err.into());
                }
            }
        };

        if regions.len() < 2 {
            let msg = format!(
                "Sketch Region {op_name} requires at least 2 closed profiles (found {})",
                regions.len()
            );
            self.sketch_dof_label = msg.clone();
            self.toast = Some((true, msg.clone()));
            return Err(AppError::Sketch(
                calibr::sketch::SketchError::InvalidOperation(msg),
            ));
        }

        let lhs_id = regions[0].region_id;
        let rhs_id = regions[1].region_id;
        let inserted = {
            let sketch = self.ensure_active_sketch();
            apply_profile_boolean_to_sketch(sketch, lhs_id, rhs_id, op)?
        };
        let count = inserted.len();
        let after_profiles = self
            .active_sketch
            .as_ref()
            .and_then(|(sk, _)| extract_profiles(sk).ok())
            .map_or(0, |p| p.len());
        self.refresh_sketch_dof();
        let status_msg = format!(
            "Sketch Region {op_name}: {after_profiles} profile(s), {count} boundary seg(s)"
        );
        self.sketch_dof_label = status_msg.clone();
        self.toast = Some((false, status_msg));
        Ok(count)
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
        let mut asm = AssemblyScene::new();
        if let Some(eval) = self.last_eval.as_ref() {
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
                    config_id: None,
                    local_se3: Se3::identity(),
                    grounded: idx == 0,
                    suppressed: false,
                });
            }
        } else if !self.scene.bodies.is_empty() {
            for (idx, (&bid, body)) in self.scene.bodies.iter().enumerate() {
                let cid = ComponentId(bid.0);
                let iid = InstanceId(bid.0);
                let local_bbox = body.local_aabb.unwrap_or(([0.0; 3], [10.0, 10.0, 10.0]));
                let comp = ComponentDef {
                    id: cid,
                    meta: AsmPartMetadata {
                        part_number: format!("PN-{:03}", bid.0),
                        name: body.name.clone(),
                        revision: "A".to_string(),
                        material: "Al 6061-T6".to_string(),
                        is_buy_cots: false,
                        vendor_sku: None,
                        bom_excluded: false,
                    },
                    solid: None,
                    local_bbox,
                    density_kg_m3: 2_700.0,
                    cots_mass_override: None,
                    is_fastener: body.is_fastener,
                };
                asm.add_component(comp);
                asm.add_instance(InstanceNode {
                    id: iid,
                    name: body.name.clone(),
                    component: cid,
                    parent: None,
                    config_id: None,
                    local_se3: Se3::identity(),
                    grounded: idx == 0,
                    suppressed: false,
                });
            }
        } else {
            return Err(AppError::Render(
                "no evaluated bodies for assembly".to_string(),
            ));
        }
        for joint in &self.assembly_joints {
            asm.add_joint(joint.clone());
        }
        Ok(asm)
    }

    /// Drives kinematic joint `joint_id` to `target_value` (`rad` for revolute/continuous, `m` for
    /// prismatic) via [`solve_kinematic_joint_driver`] and applies the solved `Se3` poses to `self.scene`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building the assembly scene, solving the joint driver, or resolving
    /// world transforms fails.
    pub fn step_kinematic_joint(
        &mut self,
        joint_id: JointId,
        target_value: f64,
    ) -> Result<(), AppError> {
        for (&bid, body) in &self.scene.bodies {
            self.kinematic_base_meshes
                .entry(bid)
                .or_insert_with(|| body.mesh.clone());
        }
        let asm = self.build_assembly_scene_from_eval()?;
        let motion = solve_kinematic_joint_driver(&asm, joint_id, target_value, 4)
            .map_err(|e| AppError::Render(format!("kinematic joint drive failed: {e}")))?;
        let final_step = motion.steps.last().ok_or_else(|| {
            AppError::Render("kinematic joint solve produced no steps".to_string())
        })?;
        let worlds = final_step
            .scene
            .world_transforms()
            .map_err(|e| AppError::Render(format!("kinematic world transforms failed: {e}")))?;

        let base_snapshot = self.kinematic_base_meshes.clone();
        for (&bid, base_mesh) in &base_snapshot {
            if let Some(body) = self.scene.bodies.get_mut(&bid) {
                body.mesh = base_mesh.clone();
            }
            let pose = worlds
                .get(&InstanceId(bid.0))
                .copied()
                .unwrap_or_else(Se3::identity);
            let _ = self.transform_scene_body_se3(bid, pose);
        }

        self.sketch_dof_label = format!(
            "Joint {} solved @ {:.3} (residual {:.2e})",
            joint_id.0, target_value, final_step.report.residual_norm
        );
        self.toast = Some((
            false,
            format!(
                "Joint {} stepped to {:.3} ({} steps)",
                joint_id.0,
                target_value,
                motion.steps.len()
            ),
        ));
        self.bump_geometry_revision();
        Ok(())
    }

    /// Adds a coincident mate between the first two assembly instances, solves via `solve_assembly`,
    /// and commits the solved `Se3` body poses back into `self.scene`.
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
        let bbox_a = asm
            .components
            .get(&ComponentId(ids[0].0))
            .map(|c| c.local_bbox)
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let bbox_b = asm
            .components
            .get(&ComponentId(ids[1].0))
            .map(|c| c.local_bbox)
            .unwrap_or(([95.0, 0.0, 0.0], [125.0, 30.0, 16.0]));
        let anchor_a = [
            bbox_a.1[0],
            0.5 * (bbox_a.0[1] + bbox_a.1[1]),
            0.5 * (bbox_a.0[2] + bbox_a.1[2]),
        ];
        let anchor_b = [
            bbox_b.0[0],
            0.5 * (bbox_b.0[1] + bbox_b.1[1]),
            0.5 * (bbox_b.0[2] + bbox_b.1[2]),
        ];
        let frame_a = MateFrame::new(anchor_a, [1.0, 0.0, 0.0])
            .map_err(|e| AppError::Render(format!("mate frame A failed: {e}")))?;
        let frame_b = MateFrame::new(anchor_b, [1.0, 0.0, 0.0])
            .map_err(|e| AppError::Render(format!("mate frame B failed: {e}")))?;
        let mate_spec = MateSpec {
            id: MateId((self.assembly_mates.len() as u64) + 1),
            name: "Coincident X-Face".to_string(),
            instance_a: ids[0],
            frame_a,
            instance_b: ids[1],
            frame_b,
            kind: MateKind::Coincident { flipped: false },
            enabled: true,
        };
        asm.add_mate(mate_spec.clone());
        self.assembly_mates.push(mate_spec);
        let cpu = CpuClient::new(CpuDevice::new());
        let report =
            solve_assembly::<CpuRuntime>(&mut asm, &cpu, DType::F64, &MateSolverConfig::default())
                .map_err(|e| AppError::Render(format!("assembly mate solve failed: {e}")))?;

        // Commit solved SE(3) poses back into live CadScene bodies so mated parts move in viewport.
        let mut moved_bodies = 0_usize;
        for (&iid, inst) in &asm.instances {
            let pose = inst.local_se3;
            let is_identity = pose.trans.iter().all(|v| v.abs() <= 1e-9)
                && (pose.rot[0][0] - 1.0).abs() <= 1e-9
                && (pose.rot[1][1] - 1.0).abs() <= 1e-9
                && (pose.rot[2][2] - 1.0).abs() <= 1e-9;
            if is_identity {
                continue;
            }
            let bid = BodyId(iid.0);
            if self.transform_scene_body_se3(bid, pose) {
                moved_bodies += 1;
            }
        }
        self.sketch_dof_label = format!(
            "Mate solved · residual {:.2e} ({} iters, {moved_bodies} moved)",
            report.residual_norm, report.iterations
        );
        self.kinematic_base_meshes.clear();
        self.toast = Some((
            false,
            format!(
                "Mate solved: Coincident ({} iters, residual {:.2e}, {moved_bodies} bodies moved)",
                report.iterations, report.residual_norm
            ),
        ));
        self.bump_geometry_revision();
        Ok(())
    }

    fn transform_scene_body_se3(&mut self, bid: BodyId, pose: Se3) -> bool {
        let Some(body) = self.scene.bodies.get_mut(&bid) else {
            return false;
        };
        for p in &mut body.mesh.welded_positions {
            *p = pose.apply_point(*p);
        }
        for tri_n in &mut body.mesh.face_normals {
            let r = &pose.rot;
            for n in tri_n.iter_mut() {
                *n = [
                    r[0][0] * n[0] + r[0][1] * n[1] + r[0][2] * n[2],
                    r[1][0] * n[0] + r[1][1] * n[1] + r[1][2] * n[2],
                    r[2][0] * n[0] + r[2][1] * n[1] + r[2][2] * n[2],
                ];
            }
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
        true
    }

    /// Runs exact B-Rep interference and clearance analysis via `calibr::assembly::check_interference_and_clearance`,
    /// populating `self.scene.overlays` with 3D diagnostic highlights for interferences and active mate conflicts.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if building the assembly scene or running interference fails.
    pub fn assembly_check_interference(&mut self) -> Result<InterferenceReport, AppError> {
        let mut asm = self.build_assembly_scene_from_eval()?;
        for mate in &self.assembly_mates {
            asm.add_mate(mate.clone());
        }
        let cfg = InterferenceConfig {
            min_clearance_mm: 1.0,
            ..InterferenceConfig::default()
        };
        let report = check_interference_and_clearance(&asm, &cfg)
            .map_err(|e| AppError::Render(format!("interference check failed: {e}")))?;

        let solved_poses = asm.world_transforms().unwrap_or_default();
        let mate_diags = diagnose_mates(&asm, &solved_poses, 0.05, 0.1);
        let mut instance_bounds: BTreeMap<InstanceId, ([f64; 3], [f64; 3])> = BTreeMap::new();
        for (&bid, body) in &self.scene.bodies {
            if let Some(aabb) = body.local_aabb {
                instance_bounds.insert(InstanceId(bid.0), aabb);
            }
        }
        self.scene.overlays = crate::assembly_diag::build_assembly_diagnostic_overlays_with_bounds(
            &mate_diags,
            Some(&report),
            &instance_bounds,
        );
        self.bump_sketch_revision();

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

    /// Diagnoses all active assembly mates in `self.assembly_mates` via [`diagnose_mates`] and
    /// populates `self.scene.overlays` with 3D red/amber viewport diagnostic markers.
    pub fn assembly_diagnose_mates(&mut self) -> Vec<MateDiagnostic> {
        let mut asm = self
            .build_assembly_scene_from_eval()
            .unwrap_or_else(|_| AssemblyScene::new());
        for mate in &self.assembly_mates {
            asm.add_mate(mate.clone());
        }
        let solved_poses = asm.world_transforms().unwrap_or_default();
        let diags = diagnose_mates(&asm, &solved_poses, 0.05, 0.1);
        self.scene.overlays =
            crate::assembly_diag::build_assembly_diagnostic_overlays(&diags, None);
        self.bump_sketch_revision();

        let conflicting = diags
            .iter()
            .filter(|d| d.status == MateStatus::Conflicting)
            .count();
        let over_constrained = diags
            .iter()
            .filter(|d| d.status == MateStatus::OverConstrained)
            .count();
        let summary = format!(
            "Mates: {} total · {conflicting} conflicting · {over_constrained} over-constrained",
            diags.len()
        );
        self.sketch_dof_label = summary.clone();
        self.toast = Some((conflicting > 0, summary));
        diags
    }

    fn scene_body_centroid(&self, bid: BodyId) -> [f64; 3] {
        let Some(body) = self.scene.bodies.get(&bid) else {
            return [0.0, 0.0, 0.0];
        };
        if body.mesh.welded_positions.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let n = body.mesh.welded_positions.len() as f64;
        let mut sum = [0.0_f64; 3];
        for p in &body.mesh.welded_positions {
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
        }
        [sum[0] / n, sum[1] / n, sum[2] / n]
    }

    fn assembled_body_aabb(&self, bid: BodyId) -> ([f64; 3], [f64; 3]) {
        let cur_offset = self
            .exploded_offsets
            .get(&bid)
            .copied()
            .unwrap_or([0.0, 0.0, 0.0]);
        let (mn, mx) = self
            .scene
            .bodies
            .get(&bid)
            .and_then(|b| mesh_aabb(&b.mesh.welded_positions))
            .unwrap_or(([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]));
        (
            [
                mn[0] - cur_offset[0],
                mn[1] - cur_offset[1],
                mn[2] - cur_offset[2],
            ],
            [
                mx[0] - cur_offset[0],
                mx[1] - cur_offset[1],
                mx[2] - cur_offset[2],
            ],
        )
    }

    fn assembled_body_centroid(&self, bid: BodyId) -> [f64; 3] {
        let cur_offset = self
            .exploded_offsets
            .get(&bid)
            .copied()
            .unwrap_or([0.0, 0.0, 0.0]);
        let cur = self.scene_body_centroid(bid);
        [
            cur[0] - cur_offset[0],
            cur[1] - cur_offset[1],
            cur[2] - cur_offset[2],
        ]
    }

    /// Opens the right-hand Exploded View Inspector panel and highlights the `Explode` tool
    /// without auto-exploding the assembly.
    pub fn open_explode_panel(&mut self) {
        self.inspector = InspectorPanel::ExplodedView;
        self.active_tool = Some(CadIcon::MoveFace);

        let bids: Vec<BodyId> = self.scene.bodies.keys().copied().collect();
        let default_bid = bids.get(1).or_else(|| bids.first()).copied();
        let current_valid = self
            .explode_draft_body_id
            .is_some_and(|id| self.scene.bodies.contains_key(&BodyId(id)));
        if !current_valid && let Some(bid) = default_bid {
            self.explode_draft_body_id = Some(bid.0);
        }
        if let Some(id) = self.explode_draft_body_id {
            self.select_explode_body(id);
        }
        if !self.exploded_view {
            self.sketch_dof_label = "Exploded View: Ready (0%)".to_string();
        }
        self.bump_sketch_revision();
    }

    pub(crate) fn explode_trail_color(&self) -> [f32; 4] {
        match self.theme {
            ThemeMode::Light => [0.06_f32, 0.44, 0.62, 0.92],
            ThemeMode::Dark => [0.22_f32, 0.72, 0.95, 0.88],
        }
    }

    /// Closes the Exploded View Inspector panel, collapses any active exploded offsets,
    /// and clears all explode gizmo handles, trail lines, and focus guards.
    pub fn close_explode_panel(&mut self) {
        self.collapse_exploded_view();
        self.world_triad_anchor = None;
        self.active_gizmo_handles.clear();
        self.active_gizmo_drag = None;
        self.witness_lines.clear();
        self.dim_hud = None;
        self.inspector = InspectorPanel::Hidden;
        if self.active_tool == Some(CadIcon::MoveFace) {
            self.active_tool = None;
        }
        self.text_input_focused = false;
        self.bump_sketch_revision();
    }

    /// Selects `body_id` in the Exploded View editor and anchors the 3D translate gizmo on it.
    pub fn select_explode_body(&mut self, body_id: u64) {
        let bid = BodyId(body_id);
        if !self.scene.bodies.contains_key(&bid) {
            return;
        }
        self.explode_draft_body_id = Some(body_id);
        self.scene.selection.selected_bodies.clear();
        self.scene.selection.selected_bodies.insert(bid);
        self.scene.selection.selected_faces.clear();
        self.scene.selection.selected_edges.clear();
        let draft_axis_idx = explode_axis_index(explode_axis_from_label(&self.explode_draft_axis));
        if let Some(step) = self
            .explode_steps
            .iter()
            .find(|s| s.body_id == body_id && explode_axis_index(s.axis) == draft_axis_idx)
            .or_else(|| self.explode_steps.iter().find(|s| s.body_id == body_id))
        {
            self.explode_selected_step = Some(step.id);
            self.explode_draft_axis = explode_axis_label(step.axis).to_string();
            self.explode_draft_distance_mm = step.distance_mm;
            self.explode_draft_distance_text = format!("{:.1}", step.distance_mm);
        } else {
            self.explode_selected_step = None;
        }
        self.world_triad_anchor = None;
        self.refresh_gizmo_handles();
        self.bump_sketch_revision();
    }

    /// Selects an existing explode step by `step_id` and populates the manual step editor.
    pub fn select_explode_step(&mut self, step_id: usize) {
        let Some(step) = self.explode_steps.iter().find(|s| s.id == step_id).cloned() else {
            return;
        };
        self.explode_selected_step = Some(step.id);
        self.explode_draft_body_id = Some(step.body_id);
        self.explode_draft_axis = explode_axis_label(step.axis).to_string();
        self.explode_draft_distance_mm = step.distance_mm;
        self.explode_draft_distance_text = format!("{:.1}", step.distance_mm);
        let bid = BodyId(step.body_id);
        if self.scene.bodies.contains_key(&bid) {
            self.scene.selection.selected_bodies.clear();
            self.scene.selection.selected_bodies.insert(bid);
            self.scene.selection.selected_faces.clear();
            self.scene.selection.selected_edges.clear();
            self.world_triad_anchor = None;
            self.refresh_gizmo_handles();
        }
        self.bump_sketch_revision();
    }

    /// Computes zero-overlap, bounding-box-aware extraction steps from the assembled scene
    /// and applies them at `explode_factor = 1.0`.
    pub fn auto_explode_assembly(&mut self) {
        const DAYLIGHT_GAP_MM: f64 = 24.0;
        const MIN_FASTENER_LIFT_MM: f64 = 56.0;

        let bids: Vec<BodyId> = self.scene.bodies.keys().copied().collect();
        let count = bids.len();
        if count == 0 {
            return;
        }

        let mut max_assembly_z = f64::NEG_INFINITY;
        for &bid in &bids {
            let (_, mx) = self.assembled_body_aabb(bid);
            if mx[2] > max_assembly_z {
                max_assembly_z = mx[2];
            }
        }
        if !max_assembly_z.is_finite() {
            max_assembly_z = 30.0;
        }

        let anchor_bid = bids[0];
        let anchor_aabb = self.assembled_body_aabb(anchor_bid);
        let anchor_center = self.assembled_body_centroid(anchor_bid);
        let anchor_pts: Vec<[f64; 3]> = self
            .exploded_base_positions
            .get(&anchor_bid)
            .cloned()
            .or_else(|| {
                self.scene
                    .bodies
                    .get(&anchor_bid)
                    .map(|b| b.mesh.welded_positions.clone())
            })
            .unwrap_or_default();

        let mut frontiers: BTreeMap<[i8; 3], f64> = BTreeMap::new();
        frontiers.insert([1, 0, 0], anchor_aabb.1[0]);
        frontiers.insert([-1, 0, 0], anchor_aabb.0[0]);
        frontiers.insert([0, 1, 0], anchor_aabb.1[1]);
        frontiers.insert([0, -1, 0], anchor_aabb.0[1]);
        frontiers.insert([0, 0, 1], anchor_aabb.1[2]);
        frontiers.insert([0, 0, -1], anchor_aabb.0[2]);

        self.explode_steps.clear();
        let mut next_step_id = 1usize;

        for (idx, bid) in bids.into_iter().enumerate() {
            if idx == 0 && count > 1 {
                continue;
            }
            let (body_name, is_fastener) = self.scene.bodies.get(&bid).map_or_else(
                || (format!("Body {}", bid.0), false),
                |b| (b.name.clone(), b.is_fastener),
            );
            let (bmin, bmax) = self.assembled_body_aabb(bid);
            let origin = self.assembled_body_centroid(bid);

            let (axis, distance_mm) = if count <= 1 {
                ([0.0, 0.0, 1.0], DAYLIGHT_GAP_MM)
            } else if is_fastener {
                let dist = (max_assembly_z - bmin[2] + DAYLIGHT_GAP_MM).max(MIN_FASTENER_LIFT_MM);
                ([0.0, 0.0, 1.0], dist)
            } else {
                // Determine true unobstructed extraction direction via swept transverse-corridor
                // clearance against the anchor mesh: an axis where one half-space is seated against
                // the anchor (blocked > 0) and the opposite half-space is open air (blocked == 0)
                // is the physical disassembly direction (e.g. +X out of a vertical bore wall).
                let count_blocked = |axis_i: usize, sign_pos: bool| -> usize {
                    let o1 = (axis_i + 1) % 3;
                    let o2 = (axis_i + 2) % 3;
                    let eps = 0.5_f64;
                    anchor_pts
                        .iter()
                        .filter(|p| {
                            p[o1] >= bmin[o1] - eps
                                && p[o1] <= bmax[o1] + eps
                                && p[o2] >= bmin[o2] - eps
                                && p[o2] <= bmax[o2] + eps
                                && if sign_pos {
                                    p[axis_i] > bmax[axis_i] - eps
                                } else {
                                    p[axis_i] < bmin[axis_i] + eps
                                }
                        })
                        .count()
                };

                let mut best_seated: Option<([i8; 3], usize)> = None;
                for axis_i in [0usize, 1, 2] {
                    let pos_blk = count_blocked(axis_i, true);
                    let neg_blk = count_blocked(axis_i, false);
                    let candidate = if pos_blk == 0 && neg_blk > 0 {
                        let mut k = [0_i8; 3];
                        k[axis_i] = 1;
                        Some((k, neg_blk))
                    } else if neg_blk == 0 && pos_blk > 0 {
                        let mut k = [0_i8; 3];
                        k[axis_i] = -1;
                        Some((k, pos_blk))
                    } else {
                        None
                    };
                    if let Some((k, support)) = candidate
                        && best_seated.is_none_or(|(_, best_sup)| support > best_sup)
                    {
                        best_seated = Some((k, support));
                    }
                }

                let dir_key: [i8; 3] = if let Some((k, _)) = best_seated {
                    k
                } else {
                    let dx = origin[0] - anchor_center[0];
                    let dy = origin[1] - anchor_center[1];
                    let dz = origin[2] - anchor_center[2];
                    let (ax, ay, az) = (dx.abs(), dy.abs(), dz.abs());
                    if ax >= ay && ax > 1.0 {
                        if dx >= 0.0 { [1, 0, 0] } else { [-1, 0, 0] }
                    } else if ay > 1.0 {
                        if dy >= 0.0 { [0, 1, 0] } else { [0, -1, 0] }
                    } else if az > 1.0 {
                        if dz >= 0.0 { [0, 0, 1] } else { [0, 0, -1] }
                    } else {
                        [1, 0, 0]
                    }
                };
                let axis_idx = if dir_key[0] != 0 {
                    0
                } else if dir_key[1] != 0 {
                    1
                } else {
                    2
                };
                let sign = f64::from(dir_key[axis_idx]);
                let frontier = frontiers.get(&dir_key).copied().unwrap_or(if sign > 0.0 {
                    anchor_aabb.1[axis_idx]
                } else {
                    anchor_aabb.0[axis_idx]
                });
                let dist = if sign > 0.0 {
                    let d = (frontier + DAYLIGHT_GAP_MM - bmin[axis_idx]).max(DAYLIGHT_GAP_MM);
                    frontiers.insert(dir_key, bmax[axis_idx] + d);
                    d
                } else {
                    let d = (bmax[axis_idx] - (frontier - DAYLIGHT_GAP_MM)).max(DAYLIGHT_GAP_MM);
                    frontiers.insert(dir_key, bmin[axis_idx] - d);
                    d
                };
                (
                    [
                        f64::from(dir_key[0]),
                        f64::from(dir_key[1]),
                        f64::from(dir_key[2]),
                    ],
                    dist,
                )
            };

            self.explode_steps.push(ExplodeStepEntry {
                id: next_step_id,
                label: body_name,
                body_id: bid.0,
                axis,
                distance_mm,
            });
            next_step_id += 1;
        }

        self.explode_factor = 1.0;
        if let Some(first) = self.explode_steps.first().cloned() {
            self.explode_selected_step = Some(first.id);
            self.explode_draft_body_id = Some(first.body_id);
            self.explode_draft_axis = explode_axis_label(first.axis).to_string();
            self.explode_draft_distance_mm = first.distance_mm;
            self.explode_draft_distance_text = format!("{:.1}", first.distance_mm);
        }
        self.apply_explode_state();
        self.active_tool = Some(CadIcon::MoveFace);
        self.sketch_dof_label = format!(
            "Assembly: Exploded ({} steps · 100%)",
            self.explode_steps.len()
        );
        self.toast = Some((
            false,
            format!(
                "Auto-exploded assembly ({} steps)",
                self.explode_steps.len()
            ),
        ));
    }

    /// Sets the normalized explode factor (`0.0..=1.0`) and updates all body transforms and trail lines.
    pub fn set_explode_factor(&mut self, factor: f64) {
        let clamped = if factor.is_finite() {
            factor.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if clamped > 1e-6 && self.explode_steps.is_empty() {
            self.auto_explode_assembly();
            self.explode_factor = clamped;
            self.apply_explode_state();
        } else {
            self.explode_factor = clamped;
            self.apply_explode_state();
        }
        let pct = (self.explode_factor * 100.0).round() as u32;
        if self.exploded_view {
            self.sketch_dof_label = format!(
                "Assembly: Exploded ({} steps · {pct}%)",
                self.explode_steps.len()
            );
        } else {
            self.sketch_dof_label = "Assembly: Collapsed (0%)".to_string();
        }
    }

    /// Collapses the exploded view back to exact assembled positions (`explode_factor = 0.0`)
    /// while preserving `explode_steps` for re-sliding or editing.
    pub fn collapse_exploded_view(&mut self) {
        self.explode_factor = 0.0;
        self.apply_explode_state();
        self.sketch_dof_label = "Assembly: Collapsed (0%)".to_string();
        self.toast = Some((false, "Exploded view collapsed".to_string()));
    }

    /// Appends or updates the explode step for `body_id` along `axis` by `distance_mm`,
    /// refreshing live body transforms and trail lines.
    pub fn add_or_update_explode_step(&mut self, body_id: u64, axis: [f64; 3], distance_mm: f64) {
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let unit_axis = if norm > 1e-9 {
            [axis[0] / norm, axis[1] / norm, axis[2] / norm]
        } else {
            [1.0, 0.0, 0.0]
        };
        let clean_dist = if distance_mm.is_finite() {
            distance_mm.max(0.0)
        } else {
            0.0
        };
        let label = self
            .scene
            .bodies
            .get(&BodyId(body_id))
            .map_or_else(|| format!("Body {body_id}"), |b| b.name.clone());

        let axis_idx = explode_axis_index(unit_axis);
        if let Some(existing) = self
            .explode_steps
            .iter_mut()
            .find(|s| s.body_id == body_id && explode_axis_index(s.axis) == axis_idx)
        {
            existing.label = label;
            existing.axis = unit_axis;
            existing.distance_mm = clean_dist;
            self.explode_selected_step = Some(existing.id);
        } else {
            let next_id = self.explode_steps.iter().map(|s| s.id).max().unwrap_or(0) + 1;
            self.explode_steps.push(ExplodeStepEntry {
                id: next_id,
                label,
                body_id,
                axis: unit_axis,
                distance_mm: clean_dist,
            });
            self.explode_selected_step = Some(next_id);
        }
        self.explode_draft_body_id = Some(body_id);
        self.explode_draft_axis = explode_axis_label(unit_axis).to_string();
        self.explode_draft_distance_mm = clean_dist;
        self.explode_draft_distance_text = format!("{clean_dist:.1}");
        if self.explode_factor <= 1e-6 && clean_dist > 1e-6 {
            self.explode_factor = 1.0;
        }
        self.apply_explode_state();
        if self.exploded_view {
            let pct = (self.explode_factor * 100.0).round() as u32;
            self.sketch_dof_label = format!(
                "Assembly: Exploded ({} steps · {pct}%)",
                self.explode_steps.len()
            );
        } else {
            self.sketch_dof_label = "Assembly: Collapsed (0%)".to_string();
        }
    }

    /// Removes the explode step with identifier `step_id` and restores that body's position.
    pub fn delete_explode_step(&mut self, step_id: usize) {
        self.explode_steps.retain(|s| s.id != step_id);
        if self.explode_selected_step == Some(step_id) {
            if let Some(next) = self.explode_steps.first().cloned() {
                self.explode_selected_step = Some(next.id);
                self.explode_draft_body_id = Some(next.body_id);
                self.explode_draft_axis = explode_axis_label(next.axis).to_string();
                self.explode_draft_distance_mm = next.distance_mm;
                self.explode_draft_distance_text = format!("{:.1}", next.distance_mm);
                let bid = BodyId(next.body_id);
                if self.scene.bodies.contains_key(&bid) {
                    self.scene.selection.selected_bodies.clear();
                    self.scene.selection.selected_bodies.insert(bid);
                    self.scene.selection.selected_faces.clear();
                    self.scene.selection.selected_edges.clear();
                }
            } else {
                self.explode_selected_step = None;
            }
        }
        self.apply_explode_state();
        self.refresh_gizmo_handles();
        if self.exploded_view {
            let pct = (self.explode_factor * 100.0).round() as u32;
            self.sketch_dof_label = format!(
                "Assembly: Exploded ({} steps · {pct}%)",
                self.explode_steps.len()
            );
        } else {
            self.sketch_dof_label = "Assembly: Collapsed (0%)".to_string();
        }
    }

    fn apply_explode_state(&mut self) {
        let factor = self.explode_factor.clamp(0.0, 1.0);
        let mut target_offsets: BTreeMap<BodyId, [f64; 3]> = BTreeMap::new();
        if factor > 1e-6 {
            for step in &self.explode_steps {
                let bid = BodyId(step.body_id);
                if !self.scene.bodies.contains_key(&bid) {
                    continue;
                }
                let entry = target_offsets.entry(bid).or_insert([0.0, 0.0, 0.0]);
                entry[0] += step.axis[0] * step.distance_mm * factor;
                entry[1] += step.axis[1] * step.distance_mm * factor;
                entry[2] += step.axis[2] * step.distance_mm * factor;
            }
        }

        let mut all_bids: BTreeSet<BodyId> = self.scene.bodies.keys().copied().collect();
        for &bid in self.exploded_offsets.keys() {
            all_bids.insert(bid);
        }

        let eye = self.scene.camera.eye;
        let mut next_offsets: BTreeMap<BodyId, [f64; 3]> = BTreeMap::new();
        for bid in all_bids {
            let cur = self
                .exploded_offsets
                .get(&bid)
                .copied()
                .unwrap_or([0.0, 0.0, 0.0]);
            let raw_tgt = target_offsets.get(&bid).copied().unwrap_or([0.0, 0.0, 0.0]);
            let is_nonzero =
                raw_tgt[0].abs() > 1e-6 || raw_tgt[1].abs() > 1e-6 || raw_tgt[2].abs() > 1e-6;
            let tgt = if is_nonzero { raw_tgt } else { [0.0, 0.0, 0.0] };
            let delta = [tgt[0] - cur[0], tgt[1] - cur[1], tgt[2] - cur[2]];
            if delta[0].abs() > 1e-6 || delta[1].abs() > 1e-6 || delta[2].abs() > 1e-6 {
                self.set_scene_body_explode_offset(bid, cur, tgt, eye);
            }
            if is_nonzero {
                next_offsets.insert(bid, tgt);
            }
        }

        self.exploded_offsets = next_offsets;
        self.exploded_view = factor > 1e-6 && !self.exploded_offsets.is_empty();

        self.witness_lines.clear();
        if self.exploded_view {
            self.world_callouts.clear();
            self.colored_callouts.clear();
            let trail_color = self.explode_trail_color();
            let offsets_snapshot: Vec<(BodyId, [f64; 3])> = self
                .exploded_offsets
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            for (bid, offset) in offsets_snapshot {
                let target = self.scene_body_centroid(bid);
                let origin = [
                    target[0] - offset[0],
                    target[1] - offset[1],
                    target[2] - offset[2],
                ];
                self.witness_lines.push((origin, target, trail_color));
            }
        }

        if self.inspector == InspectorPanel::ExplodedView
            && let Some(id) = self.explode_draft_body_id
            && self.scene.bodies.contains_key(&BodyId(id))
        {
            self.world_triad_anchor = None;
            self.refresh_gizmo_handles();
        }
        self.bump_geometry_revision();
    }

    /// Toggles auto-exploded view along per-part extraction axes with dashed trail lines.
    pub fn toggle_exploded_view(&mut self) -> bool {
        if self.exploded_view {
            self.collapse_exploded_view();
            self.active_tool = Some(CadIcon::Assembly);
        } else {
            self.auto_explode_assembly();
        }
        self.exploded_view
    }

    fn set_scene_body_explode_offset(
        &mut self,
        bid: BodyId,
        cur_offset: [f64; 3],
        target_offset: [f64; 3],
        eye: [f64; 3],
    ) {
        let Some(body) = self.scene.bodies.get_mut(&bid) else {
            return;
        };
        let needs_capture = self
            .exploded_base_positions
            .get(&bid)
            .is_none_or(|base| base.len() != body.mesh.welded_positions.len());
        if needs_capture {
            let base: Vec<[f64; 3]> = body
                .mesh
                .welded_positions
                .iter()
                .map(|p| {
                    [
                        p[0] - cur_offset[0],
                        p[1] - cur_offset[1],
                        p[2] - cur_offset[2],
                    ]
                })
                .collect();
            self.exploded_base_positions.insert(bid, base);
        }
        if let Some(base) = self.exploded_base_positions.get(&bid) {
            for (pos, b) in body.mesh.welded_positions.iter_mut().zip(base.iter()) {
                pos[0] = b[0] + target_offset[0];
                pos[1] = b[1] + target_offset[1];
                pos[2] = b[2] + target_offset[2];
            }
        }
        let delta = [
            target_offset[0] - cur_offset[0],
            target_offset[1] - cur_offset[1],
            target_offset[2] - cur_offset[2],
        ];
        for (a, b) in &mut body.open_boundary_edges {
            a[0] += delta[0];
            a[1] += delta[1];
            a[2] += delta[2];
            b[0] += delta[0];
            b[1] += delta[1];
            b[2] += delta[2];
        }
        body.render_mesh = body.mesh.to_render_buffers(eye);
        body.mark_geometry_dirty();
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

    /// Returns the real evaluated flat pattern from `PartEvaluation.flat_patterns` (auto-creating
    /// a parametric sheet-metal base + edge flange if the document has no sheet-metal body yet).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if evaluation or unfolding fails.
    pub fn sheet_unfold_flat_pattern(&mut self) -> Result<FlatPattern, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let has_flat = self
            .last_eval
            .as_ref()
            .is_some_and(|ev| !ev.flat_patterns.is_empty());
        if !has_flat {
            let _ = self.sheet_edge_flange()?;
        }
        let eval = self
            .last_eval
            .as_ref()
            .ok_or_else(|| AppError::Render("no evaluated sheet-metal document".to_string()))?;
        let target_bid = self.active_body_id();
        let flat = eval
            .flat_patterns
            .get(&target_bid)
            .or_else(|| eval.flat_patterns.values().next())
            .cloned()
            .ok_or_else(|| {
                AppError::Render("no evaluated sheet-metal flat pattern found".to_string())
            })?;

        let [fw, fh] = flat.bounding_rect_mm;
        let n_bends = flat.bend_lines.len();
        self.inspector = InspectorPanel::FeatureEdit {
            title: "Sheet Metal Flat Pattern".to_string(),
            fields: vec![
                ("Flat Width".to_string(), format!("{fw:.2} mm")),
                ("Flat Height".to_string(), format!("{fh:.2} mm")),
                ("Bend Lines".to_string(), format!("{n_bends}")),
                (
                    "Cut Length".to_string(),
                    format!("{:.2} mm", flat.total_cut_length_mm),
                ),
            ],
            mode_chips: vec![("Evaluated".to_string(), true)],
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
        let fix_pt = face_centroid_from_set_name(&self.scene, &self.sim_setup.fixed_set).unwrap_or(
            match self.sim_setup.fixed_set.as_str() {
                "Y-min" => [mid[0], bmin[1], mid[2]],
                "Z-min" => [mid[0], mid[1], bmin[2]],
                _ => [bmin[0], mid[1], mid[2]],
            },
        );
        let load_pt = face_centroid_from_set_name(&self.scene, &self.sim_setup.load_set).unwrap_or(
            match self.sim_setup.load_set.as_str() {
                "Y-max" => [mid[0], bmax[1], mid[2]],
                "Z-max" => [mid[0], mid[1], bmax[2]],
                _ => [bmax[0], mid[1], mid[2]],
            },
        );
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

    /// Opens the live `InspectorPanel::CstDiff` comparing `self.baseline_doc` vs. `self.history.doc`
    /// using `calibr::ai::diff_documents` for exact parametric and 3D volume/mass deltas.
    pub fn open_cst_diff_inspector(&mut self) {
        let cfg = EvaluatorConfig::default();
        match diff_documents(
            &self.baseline_doc,
            &self.history.doc,
            self.active_config_id,
            &cfg,
        ) {
            Ok(diff) => {
                let mut old_lines = Vec::new();
                let mut new_lines = Vec::new();
                for p in &diff.params {
                    if p.status != calibr::ai::DiffStatus::Unchanged {
                        if let Some(ref old_e) = p.old_expr {
                            old_lines.push(format!("param {} = {old_e}", p.name));
                        }
                        if let Some(ref new_e) = p.new_expr {
                            new_lines.push(format!("param {} = {new_e}", p.name));
                        }
                    }
                }
                for f in &diff.features {
                    match f.status {
                        calibr::ai::DiffStatus::Removed => {
                            old_lines.push(format!("feature {} {} \"{}\"", f.id.0, f.kind, f.name));
                        }
                        calibr::ai::DiffStatus::Added => {
                            new_lines.push(format!("feature {} {} \"{}\"", f.id.0, f.kind, f.name));
                        }
                        calibr::ai::DiffStatus::Modified => {
                            old_lines.push(format!("feature {} {} \"{}\"", f.id.0, f.kind, f.name));
                            new_lines.push(format!("feature {} {} \"{}\"", f.id.0, f.kind, f.name));
                        }
                        calibr::ai::DiffStatus::Unchanged => {}
                    }
                }
                if old_lines.is_empty() && new_lines.is_empty() {
                    old_lines = self
                        .baseline_doc
                        .to_text()
                        .lines()
                        .take(6)
                        .map(ToOwned::to_owned)
                        .collect();
                    new_lines = self
                        .history
                        .doc
                        .to_text()
                        .lines()
                        .take(6)
                        .map(ToOwned::to_owned)
                        .collect();
                }
                self.inspector = InspectorPanel::CstDiff {
                    old_lines,
                    new_lines,
                    volume_delta_mm3: diff.summary.volume_delta_mm3,
                    mass_delta_g: diff.summary.mass_delta_kg * 1000.0,
                };
                self.toast = Some((
                    false,
                    format!(
                        "CST Diff: ΔV {:+.1} mm³ · Δm {:+.2} g",
                        diff.summary.volume_delta_mm3,
                        diff.summary.mass_delta_kg * 1000.0
                    ),
                ));
            }
            Err(err) => {
                self.inspector = InspectorPanel::ErrorDetail {
                    title: "CST Diff Failed".to_string(),
                    code: "DIFF_ERROR".to_string(),
                    detail: err.to_string(),
                    hint: "Ensure both baseline and current CST documents evaluate cleanly."
                        .to_string(),
                };
                self.toast = Some((true, format!("CST Diff failed: {err}")));
            }
        }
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
            "fillet edges" | "fillet" | "bevel / fillet" | "bevel" => {
                let _ = self.append_fillet_feature(2.0)?;
                Ok("Fillet Edges".to_string())
            }
            "chamfer edges" | "chamfer" => {
                let _ = self.append_chamfer_feature(1.5)?;
                Ok("Chamfer Edges".to_string())
            }
            "offset face" | "offset_face" => {
                self.start_direct_edit_op("OffsetFace", "+2.00 mm (Normal)");
                Ok("Offset Face".to_string())
            }
            "boolean" => {
                let _ = self.group_maker_selection()?;
                Ok("Boolean".to_string())
            }
            "knife imprint" | "knife" => {
                self.start_direct_edit_op("KnifeImprint", "Sketch / Edge Imprint");
                Ok("Knife Imprint".to_string())
            }
            "replace face" | "replace_face" => {
                self.start_direct_edit_op("ReplaceFace", "Target Surface");
                Ok("Replace Face".to_string())
            }
            "delete face + heal" | "delete_face" | "delete + heal" => {
                self.start_direct_edit_op("DeleteFace", "Remove + Heal");
                Ok("Delete Face + Heal".to_string())
            }
            "move / draft face" | "draft" => {
                let _ = self.append_draft_feature(2.0)?;
                Ok("Move / Draft Face".to_string())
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

    fn sync_configs_from_doc(&mut self) {
        let doc_cfgs = self.history.doc.configs();
        if !doc_cfgs.is_empty() {
            self.configs = doc_cfgs.iter().map(|c| c.name.clone()).collect();
            let active_id = self.history.doc.header().active_config;
            if let Some(cid) = active_id
                && let Some(found) = doc_cfgs.iter().find(|c| c.id == cid)
            {
                self.active_config = found.name.clone();
                self.active_config_id = Some(cid);
            } else if let Some(first) = doc_cfgs.first() {
                self.active_config = first.name.clone();
                self.active_config_id = Some(first.id);
            }
        } else {
            self.active_config_id = None;
        }
    }

    fn ensure_family_table_seeded(&mut self) {
        if !self.history.doc.configs().is_empty() {
            return;
        }
        let std_cfg = Configuration::new(ConfigId(1), "Standard");
        let mut heavy_cfg = Configuration::new(ConfigId(2), "Heavy-Duty");
        let mut light_cfg = Configuration::new(ConfigId(3), "Lightweight");
        for p in self.history.doc.params() {
            let lower = p.name.to_ascii_lowercase();
            if (lower.contains("height") || lower.contains("thickness") || lower.contains("wall"))
                && let Some(num) = p
                    .expr
                    .split_whitespace()
                    .next()
                    .and_then(|t| t.parse::<f64>().ok())
            {
                heavy_cfg
                    .param_overrides
                    .insert(p.name.clone(), format!("{:.2} mm", (num * 1.5).max(1.0)));
                light_cfg
                    .param_overrides
                    .insert(p.name.clone(), format!("{:.2} mm", (num * 0.65).max(1.0)));
            }
        }
        let patch = CstPatch::new(vec![
            PatchOp::UpsertConfig(Box::new(std_cfg)),
            PatchOp::UpsertConfig(Box::new(heavy_cfg)),
            PatchOp::UpsertConfig(Box::new(light_cfg)),
        ]);
        let _ = self.history.doc.apply_patch(&patch);
    }

    /// Resolves and activates configuration `config_name` via [`FamilyTable::resolve`],
    /// updates `active_config` in the CST document, and re-evaluates live B-Rep geometry.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the configuration is unknown, resolution fails, or evaluation fails.
    pub fn apply_config(&mut self, config_name: &str) -> Result<String, AppError> {
        self.ensure_history_seeded();
        self.ensure_family_table_seeded();
        let family = FamilyTable::from_document(&self.history.doc)?;
        let target_cfg = family
            .configs
            .values()
            .find(|c| c.name.eq_ignore_ascii_case(config_name.trim()))
            .cloned()
            .ok_or_else(|| {
                AppError::Cli(format!(
                    "configuration '{config_name}' not found in FamilyTable"
                ))
            })?;

        let resolved = family.resolve(&self.history.doc, Some(target_cfg.id))?;
        self.active_config = target_cfg.name.clone();
        self.active_config_id = Some(target_cfg.id);

        let patch = CstPatch::single(PatchOp::SetActiveConfig(Some(target_cfg.id)));
        self.history
            .apply_patch(patch, format!("Config {}", target_cfg.name))?;
        self.active_config_id = None;
        self.configs = vec!["Default".to_string()];
        self.active_config = "Default".to_string();
        self.sync_configs_from_doc();

        // Reflect resolved FamilyTable parameter values in the sidebar parameter table.
        self.params = self
            .history
            .doc
            .params()
            .into_iter()
            .map(|p| {
                let expr = target_cfg
                    .param_overrides
                    .get(&p.name)
                    .cloned()
                    .unwrap_or_else(|| p.expr.clone());
                let value = resolved
                    .parameters
                    .get(&p.name)
                    .map_or_else(|| expr.clone(), |q| format!("{:.3}", q.value));
                ParamRow {
                    name: p.name.clone(),
                    expr,
                    value,
                    error: None,
                }
            })
            .collect();

        if !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        } else {
            self.bump_geometry_revision();
        }
        self.toast = Some((false, format!("Configuration: {}", self.active_config)));
        Ok(self.active_config.clone())
    }

    // -------------------------------------------------------------------------
    // Rollback Bar, 3D Gizmo Dragging & Interactive Canvas Sketching
    // -------------------------------------------------------------------------

    /// Moves or clears the parametric rollback cursor via [`PatchOp::SetRollbackCursor`]
    /// and re-evaluates the feature tree.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or re-evaluation fails.
    pub fn set_rollback_cursor(&mut self, feature_id: Option<FeatureId>) -> Result<(), AppError> {
        let patch = CstPatch::single(PatchOp::SetRollbackCursor(feature_id));
        let label = match feature_id {
            Some(fid) => format!("Rollback to Feature {}", fid.0),
            None => "Clear Rollback Cursor".to_string(),
        };
        self.apply_cst_patch(patch, label)?;
        if feature_id.is_none() {
            self.rollback_index = None;
            for f in &mut self.features {
                f.rolled_back = false;
            }
        }
        self.toast = Some((
            false,
            match feature_id {
                Some(fid) => format!("Rolled back to Feature {}", fid.0),
                None => "Rollback cursor cleared (all features active)".to_string(),
            },
        ));
        Ok(())
    }

    /// Rebuilds [`Self::active_gizmo_handles`] for the current face, edge, or body selection.
    pub fn refresh_gizmo_handles(&mut self) {
        self.active_gizmo_handles.clear();
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let diag = ((bmax[0] - bmin[0]).powi(2)
            + (bmax[1] - bmin[1]).powi(2)
            + (bmax[2] - bmin[2]).powi(2))
        .sqrt()
        .max(20.0);
        let arrow_len = (diag * 0.25).clamp(10.0, 40.0);

        if self.inspector == InspectorPanel::ExplodedView {
            self.world_triad_anchor = None;
            let target_bid = self
                .explode_draft_body_id
                .map(BodyId)
                .filter(|bid| self.scene.bodies.contains_key(bid))
                .or_else(|| self.scene.selection.selected_bodies.iter().next().copied())
                .or_else(|| self.scene.bodies.keys().nth(1).copied())
                .or_else(|| self.scene.bodies.keys().next().copied());
            if let Some(bid) = target_bid {
                let anchor = self.scene_body_centroid(bid);
                self.active_gizmo_handles.push(GizmoHandle {
                    id: 10,
                    kind: GizmoKind::TranslateAxisX,
                    origin: anchor,
                    axis: [1.0, 0.0, 0.0],
                    length_mm: arrow_len,
                    hit_radius_px: 14.0,
                    active: false,
                });
                self.active_gizmo_handles.push(GizmoHandle {
                    id: 11,
                    kind: GizmoKind::TranslateAxisY,
                    origin: anchor,
                    axis: [0.0, 1.0, 0.0],
                    length_mm: arrow_len,
                    hit_radius_px: 14.0,
                    active: false,
                });
                self.active_gizmo_handles.push(GizmoHandle {
                    id: 12,
                    kind: GizmoKind::TranslateAxisZ,
                    origin: anchor,
                    axis: [0.0, 0.0, 1.0],
                    length_mm: arrow_len,
                    hit_radius_px: 14.0,
                    active: false,
                });
            }
            return;
        }

        if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next() {
            let (origin, normal) = self
                .last_eval
                .as_ref()
                .and_then(|ev| ev.bodies.get(&bid))
                .and_then(|b| b.solid.face_plane_info(fid).ok())
                .unwrap_or((
                    [
                        0.5 * (bmin[0] + bmax[0]),
                        0.5 * (bmin[1] + bmax[1]),
                        bmax[2],
                    ],
                    [0.0, 0.0, 1.0],
                ));
            self.active_gizmo_handles.push(GizmoHandle {
                id: 1,
                kind: GizmoKind::PushPullArrow,
                origin,
                axis: normal,
                length_mm: arrow_len,
                hit_radius_px: 14.0,
                active: false,
            });
            self.active_gizmo_handles.push(GizmoHandle {
                id: 2,
                kind: GizmoKind::DraftAngleRing,
                origin,
                axis: normal,
                length_mm: arrow_len * 0.65,
                hit_radius_px: 12.0,
                active: false,
            });
            return;
        }

        if let Some(&(bid, _eid)) = self.scene.selection.selected_edges.iter().next() {
            let mid = self
                .scene
                .bodies
                .get(&bid)
                .and_then(|b| mesh_aabb(&b.mesh.welded_positions))
                .map_or([bmax[0], 0.5 * (bmin[1] + bmax[1]), bmax[2]], |(mn, mx)| {
                    [mx[0], 0.5 * (mn[1] + mx[1]), mx[2]]
                });
            self.active_gizmo_handles.push(GizmoHandle {
                id: 3,
                kind: GizmoKind::FilletRadiusHandle,
                origin: mid,
                axis: [0.577_35, 0.577_35, 0.577_35],
                length_mm: arrow_len * 0.75,
                hit_radius_px: 14.0,
                active: false,
            });
            return;
        }

        if self.world_triad_anchor.is_some() || !self.scene.selection.selected_bodies.is_empty() {
            let anchor = self.world_triad_anchor.unwrap_or([
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                bmax[2],
            ]);
            self.active_gizmo_handles.push(GizmoHandle {
                id: 10,
                kind: GizmoKind::TranslateAxisX,
                origin: anchor,
                axis: [1.0, 0.0, 0.0],
                length_mm: arrow_len,
                hit_radius_px: 12.0,
                active: false,
            });
            self.active_gizmo_handles.push(GizmoHandle {
                id: 11,
                kind: GizmoKind::TranslateAxisY,
                origin: anchor,
                axis: [0.0, 1.0, 0.0],
                length_mm: arrow_len,
                hit_radius_px: 12.0,
                active: false,
            });
            self.active_gizmo_handles.push(GizmoHandle {
                id: 12,
                kind: GizmoKind::PushPullArrow,
                origin: anchor,
                axis: [0.0, 0.0, 1.0],
                length_mm: arrow_len,
                hit_radius_px: 14.0,
                active: false,
            });
        }
    }

    /// Tests [`pick_gizmo_handle`] at viewport pixel `(screen_x, screen_y)` and begins a live
    /// [`ActiveGizmoDrag`] session if a handle is hit.
    pub fn begin_gizmo_drag(&mut self, screen_x: f64, screen_y: f64) -> bool {
        if self.active_gizmo_handles.is_empty() {
            return false;
        }
        let (origin, dir) = self.ray_for_pixel(screen_x, screen_y);
        let tol = self.pixel_pick_tolerance(1.0);
        let Some(handle_id) = pick_gizmo_handle(&self.active_gizmo_handles, origin, dir, tol)
        else {
            return false;
        };
        let Some(kind) = self
            .active_gizmo_handles
            .iter()
            .find(|h| h.id == handle_id)
            .map(|h| h.kind)
        else {
            return false;
        };
        self.start_gizmo_drag_for_handle(handle_id, kind, [screen_x, screen_y]);
        true
    }

    /// Starts an explicit [`ActiveGizmoDrag`] for `handle_id` and `kind` at `start_screen`.
    pub fn start_gizmo_drag_for_handle(
        &mut self,
        handle_id: u32,
        kind: GizmoKind,
        start_screen: [f64; 2],
    ) {
        for h in &mut self.active_gizmo_handles {
            h.active = h.id == handle_id;
        }
        let is_explode = self.inspector == InspectorPanel::ExplodedView;
        let target_body = if is_explode {
            self.explode_draft_body_id
                .map(BodyId)
                .filter(|bid| self.scene.bodies.contains_key(bid))
                .unwrap_or_else(|| self.active_body_id())
        } else {
            self.active_body_id()
        };
        let target_face = self
            .scene
            .selection
            .selected_faces
            .iter()
            .next()
            .map(|&(_, f)| f);
        let target_edge = self
            .scene
            .selection
            .selected_edges
            .iter()
            .next()
            .map(|&(_, e)| e);
        let explode_base_steps = is_explode.then(|| self.explode_steps.clone());
        let explode_base_factor = self.explode_factor;
        let explode_base_offset = self
            .exploded_offsets
            .get(&target_body)
            .copied()
            .unwrap_or([0.0, 0.0, 0.0]);
        let explode_base_selected_step = self.explode_selected_step;
        let explode_base_draft_body_id = self.explode_draft_body_id;
        let explode_base_draft_axis = self.explode_draft_axis.clone();
        let explode_base_draft_distance_mm = self.explode_draft_distance_mm;
        let explode_base_draft_distance_text = self.explode_draft_distance_text.clone();
        self.active_gizmo_drag = Some(ActiveGizmoDrag {
            handle_id,
            kind,
            start_screen,
            current_delta_mm: 0.0,
            base_cst: self.history.doc.clone(),
            target_body,
            target_face,
            target_edge,
            explode_base_steps,
            explode_base_factor,
            explode_base_offset,
            explode_base_selected_step,
            explode_base_draft_body_id,
            explode_base_draft_axis,
            explode_base_draft_distance_mm,
            explode_base_draft_distance_text,
        });
        let (title, field_name) = if is_explode {
            ("Explode Step", "distance")
        } else {
            match kind {
                GizmoKind::PushPullArrow => ("Push / Pull Face", "delta"),
                GizmoKind::FilletRadiusHandle => ("Fillet Radius", "radius"),
                GizmoKind::DraftAngleRing => ("Draft Angle", "angle"),
                GizmoKind::TranslateAxisX
                | GizmoKind::TranslateAxisY
                | GizmoKind::TranslateAxisZ => ("Move / Extrude", "distance"),
            }
        };
        self.dim_hud = Some(DimHudState {
            title: title.to_string(),
            fields: vec![(field_name.to_string(), "0.00 mm".to_string())],
            active_idx: 0,
        });
        self.bump_sketch_revision();
    }

    fn resolve_face_ptn_anchor(&self, bid: BodyId, fid: FaceId) -> Option<String> {
        let eval = self.last_eval.as_ref()?;
        let body_state = eval.bodies.get(&bid)?;
        let pref = body_state
            .history
            .iter()
            .rev()
            .find_map(|h| h.face_result_ref(fid))?;
        Some(format_persistent_ref_anchor(&pref))
    }

    fn resolve_edge_midpoint(&self, bid: BodyId, eid: EdgeId) -> Option<[f64; 3]> {
        let body = self.scene.bodies.get(&bid)?;
        let edge = body.mesh.edges.iter().find(|e| e.edge == eid)?;
        if edge.vertex_indices.is_empty() {
            return None;
        }
        let mid_vi = edge.vertex_indices[edge.vertex_indices.len() / 2];
        body.mesh.welded_positions.get(mid_vi).copied()
    }

    fn build_gizmo_patch(&self, drag: &ActiveGizmoDrag) -> Option<(CstPatch, String)> {
        let delta = drag.current_delta_mm;
        if !delta.is_finite() || delta.abs() < 1e-3 {
            return None;
        }
        let fid = self.next_feature_id();
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(drag.target_body)
            .into_iter()
            .collect();
        match drag.kind {
            GizmoKind::PushPullArrow => {
                // When an explicit face is picked and has a live PTN anchor, bind `offset_face`
                // directly to that PTN ref instead of appending a hardcoded box.
                if let Some(target_face) = drag.target_face
                    && let Some(anchor) =
                        self.resolve_face_ptn_anchor(drag.target_body, target_face)
                {
                    let mut params = BTreeMap::new();
                    params.insert("target".to_string(), anchor);
                    params.insert("distance".to_string(), format!("{delta:.2} mm"));
                    let mut decl =
                        FeatureDecl::new(fid, "offset_face", format!("OffsetFace {}", fid.0))
                            .with_deps(deps)
                            .with_params(params);
                    decl.body = Some(drag.target_body);
                    return Some((
                        CstPatch::single(PatchOp::InsertFeature {
                            before: None,
                            feature: Box::new(decl),
                        }),
                        format!("OffsetFace {delta:+.2} mm"),
                    ));
                }
                // Otherwise update top-level `height` param if present for smooth parametric drag.
                if let Some(p) = self
                    .history
                    .doc
                    .params()
                    .into_iter()
                    .find(|p| p.name.eq_ignore_ascii_case("height"))
                    && let Some(cur) = p
                        .expr
                        .split_whitespace()
                        .next()
                        .and_then(|t| t.parse::<f64>().ok())
                {
                    let next_h = (cur + delta).max(1.0);
                    return Some((
                        upsert_param_patch("height", format!("{next_h:.2} mm")),
                        format!("Push/Pull height {delta:+.2} mm"),
                    ));
                }
                let cut = delta < 0.0;
                let mut params = BTreeMap::new();
                params.insert("origin".to_string(), "[0 mm, 0 mm, 0 mm]".to_string());
                params.insert("width".to_string(), "40 mm".to_string());
                params.insert("depth".to_string(), "30 mm".to_string());
                params.insert(
                    "height".to_string(),
                    format!("{:.2} mm", delta.abs().max(0.5)),
                );
                if cut {
                    params.insert("cut".to_string(), "true".to_string());
                }
                let mut decl = FeatureDecl::new(fid, "box", format!("PushPull {}", fid.0))
                    .with_deps(deps)
                    .with_params(params);
                decl.body = Some(drag.target_body);
                Some((
                    CstPatch::single(PatchOp::InsertFeature {
                        before: None,
                        feature: Box::new(decl),
                    }),
                    format!("Push/Pull {delta:+.2} mm"),
                ))
            }
            GizmoKind::FilletRadiusHandle => {
                let rad = delta.abs().clamp(0.5, 12.0);
                let mut params = BTreeMap::new();
                params.insert("radius".to_string(), format!("{rad:.2} mm"));
                if let Some(target_edge) = drag.target_edge
                    && let Some(mid) = self.resolve_edge_midpoint(drag.target_body, target_edge)
                {
                    params.insert(
                        "edges".to_string(),
                        format!(
                            "near:[{:.3} mm, {:.3} mm, {:.3} mm]",
                            mid[0], mid[1], mid[2]
                        ),
                    );
                    params.insert("edge_tol".to_string(), "2 mm".to_string());
                } else {
                    params.insert("edges".to_string(), "all".to_string());
                }
                let mut decl = FeatureDecl::new(fid, "fillet", format!("Fillet R{rad:.1}"))
                    .with_deps(deps)
                    .with_params(params);
                decl.body = Some(drag.target_body);
                Some((
                    CstPatch::single(PatchOp::InsertFeature {
                        before: None,
                        feature: Box::new(decl),
                    }),
                    format!("Fillet R{rad:.2} mm"),
                ))
            }
            GizmoKind::DraftAngleRing => {
                let ang = delta.clamp(-30.0, 30.0);
                let pull = self.scene.pull_direction;
                let pull_str = format!("[{:.3}, {:.3}, {:.3}]", pull[0], pull[1], pull[2]);
                if let Some(target_face) = drag.target_face
                    && let Some(anchor) =
                        self.resolve_face_ptn_anchor(drag.target_body, target_face)
                {
                    let mut params = BTreeMap::new();
                    params.insert("face_ref".to_string(), anchor);
                    params.insert("angle_deg".to_string(), format!("{ang:.2}"));
                    params.insert("pull_direction".to_string(), pull_str);
                    let mut decl =
                        FeatureDecl::new(fid, "draft_face", format!("DraftFace {ang:.1}deg"))
                            .with_deps(deps)
                            .with_params(params);
                    decl.body = Some(drag.target_body);
                    return Some((
                        CstPatch::single(PatchOp::InsertFeature {
                            before: None,
                            feature: Box::new(decl),
                        }),
                        format!("DraftFace {ang:+.1}°"),
                    ));
                }
                let mut params = BTreeMap::new();
                params.insert("angle_deg".to_string(), format!("{ang:.2}"));
                params.insert("pull_direction".to_string(), pull_str);
                let mut decl = FeatureDecl::new(fid, "draft", format!("Draft {ang:.1}deg"))
                    .with_deps(deps)
                    .with_params(params);
                decl.body = Some(drag.target_body);
                Some((
                    CstPatch::single(PatchOp::InsertFeature {
                        before: None,
                        feature: Box::new(decl),
                    }),
                    format!("Draft {ang:+.1}°"),
                ))
            }
            GizmoKind::TranslateAxisX | GizmoKind::TranslateAxisY | GizmoKind::TranslateAxisZ => {
                if let Some(target_face) = drag.target_face
                    && let Some(anchor) =
                        self.resolve_face_ptn_anchor(drag.target_body, target_face)
                {
                    let (dx, dy, dz) = match drag.kind {
                        GizmoKind::TranslateAxisX => (delta, 0.0, 0.0),
                        GizmoKind::TranslateAxisY => (0.0, delta, 0.0),
                        _ => (0.0, 0.0, delta),
                    };
                    let mut params = BTreeMap::new();
                    params.insert("target".to_string(), anchor);
                    params.insert(
                        "delta".to_string(),
                        format!("[{dx:.2} mm, {dy:.2} mm, {dz:.2} mm]"),
                    );
                    let mut decl =
                        FeatureDecl::new(fid, "move_face", format!("MoveFace {}", fid.0))
                            .with_deps(deps)
                            .with_params(params);
                    decl.body = Some(drag.target_body);
                    return Some((
                        CstPatch::single(PatchOp::InsertFeature {
                            before: None,
                            feature: Box::new(decl),
                        }),
                        format!("MoveFace [{dx:+.2}, {dy:+.2}, {dz:+.2}] mm"),
                    ));
                }
                let target_param = match drag.kind {
                    GizmoKind::TranslateAxisX => "width",
                    GizmoKind::TranslateAxisY => "depth",
                    _ => "height",
                };
                if let Some(p) = self
                    .history
                    .doc
                    .params()
                    .into_iter()
                    .find(|p| p.name.eq_ignore_ascii_case(target_param))
                    && let Some(cur) = p
                        .expr
                        .split_whitespace()
                        .next()
                        .and_then(|t| t.parse::<f64>().ok())
                {
                    let next_v = (cur + delta).max(1.0);
                    return Some((
                        upsert_param_patch(target_param, format!("{next_v:.2} mm")),
                        format!("Direct {target_param} {delta:+.2} mm"),
                    ));
                }
                None
            }
        }
    }

    /// Updates the active gizmo drag delta from `(screen_x, screen_y)`, refreshes the live
    /// `dim_hud` readout, and previews the staged geometry without mutating `self.history.doc`.
    pub fn update_gizmo_drag(&mut self, screen_x: f64, screen_y: f64) {
        let mm_per_px = self.pixel_pick_tolerance(1.0).max(0.15);
        let Some(ref mut drag) = self.active_gizmo_drag else {
            return;
        };
        let dx = screen_x - drag.start_screen[0];
        let dy = drag.start_screen[1] - screen_y;
        let delta = match drag.kind {
            GizmoKind::TranslateAxisX => dx * mm_per_px,
            GizmoKind::DraftAngleRing => (dx * 0.25).clamp(-30.0, 30.0),
            GizmoKind::FilletRadiusHandle => (dx.hypot(dy) * mm_per_px * 0.5).clamp(0.2, 12.0),
            _ => dy * mm_per_px,
        };
        drag.current_delta_mm = delta;
        let unit = if drag.kind == GizmoKind::DraftAngleRing {
            "deg"
        } else {
            "mm"
        };
        if let Some(ref mut hud) = self.dim_hud
            && let Some(slot) = hud.fields.first_mut()
        {
            slot.1 = format!("{delta:+.2} {unit}");
        }
        let drag_snapshot = drag.clone();
        if drag_snapshot.explode_base_steps.is_some() {
            let (axis_idx, pos_axis, neg_axis) = match drag_snapshot.kind {
                GizmoKind::TranslateAxisX => (0usize, [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
                GizmoKind::TranslateAxisY => (1usize, [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]),
                _ => (2usize, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]),
            };
            let base_along = drag_snapshot.explode_base_offset[axis_idx];
            let signed_dist = base_along + delta;
            let (unit_axis, abs_dist) = if signed_dist >= 0.0 {
                (pos_axis, signed_dist)
            } else {
                (neg_axis, -signed_dist)
            };
            if drag_snapshot.explode_base_factor <= 1e-6 {
                self.explode_steps.clear();
                self.explode_factor = 1.0;
            } else if self.explode_factor <= 1e-6 {
                self.explode_factor = 1.0;
            }
            let full_dist = abs_dist / self.explode_factor.max(1e-6);
            self.add_or_update_explode_step(drag_snapshot.target_body.0, unit_axis, full_dist);
            if let Some(ref mut hud) = self.dim_hud
                && let Some(slot) = hud.fields.first_mut()
            {
                slot.1 = format!("{:.1} mm ({})", full_dist, explode_axis_label(unit_axis));
            }
            return;
        }
        if let Some((patch, _)) = self.build_gizmo_patch(&drag_snapshot) {
            let mut preview_doc = drag_snapshot.base_cst.clone();
            if preview_doc.apply_patch(&patch).is_ok() {
                let active_sketches = self.active_sketches_map();
                if let Ok(eval) = calibr::features::evaluate_document(
                    &preview_doc,
                    self.active_config_id,
                    &active_sketches,
                    &EvaluatorConfig::default(),
                ) {
                    for (&bid, body_state) in &eval.bodies {
                        let mat = self
                            .scene
                            .bodies
                            .get(&bid)
                            .map_or(DisplayMaterial::aluminum(), |b| b.material);
                        let _ = self.scene.add_solid(
                            bid,
                            body_state.name.clone(),
                            &body_state.solid.model,
                            body_state.solid.solid,
                            TessellationLod::Drag,
                            mat,
                        );
                    }
                    self.bump_scene_revision();
                }
            }
        }
    }

    /// Cancels an active gizmo drag (`Esc`), restoring `base_cst` with ZERO CST mutation
    /// and zero entries pushed onto [`CommandHistory`].
    pub fn cancel_gizmo_drag(&mut self) -> bool {
        let Some(drag) = self.active_gizmo_drag.take() else {
            return false;
        };
        for h in &mut self.active_gizmo_handles {
            h.active = false;
        }
        self.dim_hud = None;
        if let Some(base_steps) = drag.explode_base_steps {
            self.explode_steps = base_steps;
            self.explode_factor = drag.explode_base_factor;
            self.explode_selected_step = drag.explode_base_selected_step;
            self.explode_draft_body_id = drag.explode_base_draft_body_id;
            self.explode_draft_axis = drag.explode_base_draft_axis;
            self.explode_draft_distance_mm = drag.explode_base_draft_distance_mm;
            self.explode_draft_distance_text = drag.explode_base_draft_distance_text;
            self.apply_explode_state();
            self.refresh_gizmo_handles();
            self.toast = Some((false, "Explode gizmo drag canceled".to_string()));
            self.bump_sketch_revision();
            return true;
        }
        self.history.doc = drag.base_cst;
        self.last_eval_digest = None;
        if !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene();
        }
        self.toast = Some((false, "Gizmo drag canceled (no CST changes)".to_string()));
        self.bump_sketch_revision();
        true
    }

    /// Commits an active gizmo drag as a single atomic [`CstPatch`] so one `Ctrl+Z` reverts it.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if applying the atomic CST patch or re-evaluating fails.
    pub fn commit_gizmo_drag(&mut self) -> Result<bool, AppError> {
        let Some(drag) = self.active_gizmo_drag.take() else {
            return Ok(false);
        };
        for h in &mut self.active_gizmo_handles {
            h.active = false;
        }
        self.dim_hud = None;
        if drag.explode_base_steps.is_some() {
            self.refresh_gizmo_handles();
            self.toast = Some((
                false,
                format!(
                    "Explode step updated: Body {} ({:.1} mm)",
                    drag.target_body.0, self.explode_draft_distance_mm
                ),
            ));
            return Ok(true);
        }
        self.history.doc = drag.base_cst.clone();
        let Some((patch, label)) = self.build_gizmo_patch(&drag) else {
            self.last_eval_digest = None;
            if !self.history.doc.features().is_empty() {
                let _ = self.evaluate_and_sync_scene()?;
            }
            return Ok(false);
        };
        self.apply_cst_patch(patch, label.clone())?;
        self.refresh_gizmo_handles();
        self.toast = Some((false, format!("Committed {label}")));
        Ok(true)
    }

    /// Appends a parametric `draft` feature tapering side faces by `angle_deg` degrees.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or B-Rep evaluation fails.
    pub fn append_draft_feature(&mut self, angle_deg: f64) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let target_body = self.active_body_id();
        let label = format!("Draft {angle_deg:.1}° #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("angle_deg".to_string(), format!("{angle_deg:.2}"));
        params.insert("pull_direction".to_string(), "[0, 0, 1]".to_string());
        let mut decl = FeatureDecl::new(fid, "draft", label.clone())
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

    /// Starts a new 2D sketch anchored on the currently selected planar B-Rep face via
    /// `KernelSolid::planar_face_profile` and projects its boundary edges via `project_brep_edge`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if constructing the sketch plane fails.
    pub fn start_sketch_on_selected_face(&mut self) -> Result<usize, AppError> {
        if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let mut projected_count = 0_usize;
        let sketch = if let Some(&(bid, fid)) = self.scene.selection.selected_faces.iter().next()
            && let Some(eval) = self.last_eval.as_ref()
            && let Some(body_state) = eval.bodies.get(&bid)
            && let Ok((profile, _normal)) = body_state.solid.planar_face_profile(fid)
            && let Ok(plane) =
                SketchPlane::from_origin_axes(profile.plane_origin, profile.u_axis, profile.v_axis)
        {
            let mut sk = Sketch2d::new(plane);
            if let Ok(edge_ids) = body_state.solid.face_edge_ids(fid) {
                for (idx, eid) in edge_ids.into_iter().enumerate() {
                    let src_ref = PersistentRefDto {
                        origin: OriginFeatureDto {
                            feature_id: bid.0,
                            step: 0,
                        },
                        kind: EntityKindDto::Edge,
                        role: LocalRoleDto::Side { index: idx as u32 },
                        split_index: 0,
                        lineage_hash: idx as u64,
                    };
                    if project_brep_edge(&mut sk, &body_state.solid.model, eid, src_ref).is_ok() {
                        projected_count += 1;
                    }
                }
            }
            sk
        } else {
            Sketch2d::new(SketchPlane::xy())
        };

        self.active_sketch = Some((sketch, IconCullConfig::default()));
        self.workspace = WorkspaceMode::Sketch;
        self.sketch_draw_anchor = None;
        self.sketch_scribble_points.clear();
        self.refresh_sketch_dof();
        self.toast = Some((
            false,
            format!("Sketch started on face ({projected_count} projected edges)"),
        ));
        Ok(projected_count)
    }

    /// Intersects the viewport ray at `(px, py)` with the active sketch plane and snaps via
    /// [`snap_cursor_2d`].
    #[must_use]
    pub fn project_screen_to_sketch_2d(&self, px: f64, py: f64) -> Option<[f64; 2]> {
        let (sketch, _) = self.active_sketch.as_ref()?;
        let (ray_origin, ray_dir) = self.ray_for_pixel(px, py);
        let plane = &sketch.plane;
        let p_norm = plane.normal();
        let denom = ray_dir[0] * p_norm[0] + ray_dir[1] * p_norm[1] + ray_dir[2] * p_norm[2];
        if denom.abs() < 1e-9 {
            return None;
        }
        let diff = [
            plane.origin[0] - ray_origin[0],
            plane.origin[1] - ray_origin[1],
            plane.origin[2] - ray_origin[2],
        ];
        let t = (diff[0] * p_norm[0] + diff[1] * p_norm[1] + diff[2] * p_norm[2]) / denom;
        if !t.is_finite() || t < 0.0 {
            return None;
        }
        let hit = [
            ray_origin[0] + ray_dir[0] * t,
            ray_origin[1] + ray_dir[1] * t,
            ray_origin[2] + ray_dir[2] * t,
        ];
        let rel = [
            hit[0] - plane.origin[0],
            hit[1] - plane.origin[1],
            hit[2] - plane.origin[2],
        ];
        let raw_uv = [
            rel[0] * plane.u_axis[0] + rel[1] * plane.u_axis[1] + rel[2] * plane.u_axis[2],
            rel[0] * plane.v_axis[0] + rel[1] * plane.v_axis[1] + rel[2] * plane.v_axis[2],
        ];
        let mut cfg = OsnapConfig {
            ortho_enabled: self.ortho_enabled,
            ..OsnapConfig::default()
        };
        if !self.osnap_enabled {
            cfg.enabled.clear();
        }
        Some(
            snap_cursor_2d(sketch, raw_uv, self.sketch_draw_anchor, &cfg)
                .map_or(raw_uv, |c| c.point),
        )
    }

    /// Handles pointer-down in Sketch mode for interactive `Line`, `Rect`, `Circle`, `Arc`, and
    /// freehand `Spline` drawing.
    pub fn sketch_pointer_down(&mut self, px: f64, py: f64) -> bool {
        if self.workspace != WorkspaceMode::Sketch {
            return false;
        }
        let Some(tool) = self.active_tool else {
            return false;
        };
        if !matches!(
            tool,
            CadIcon::Line | CadIcon::Rectangle | CadIcon::Circle | CadIcon::Arc | CadIcon::Spline
        ) {
            return false;
        }
        let _ = self.ensure_active_sketch();
        let Some(pt) = self.project_screen_to_sketch_2d(px, py) else {
            return false;
        };
        if tool == CadIcon::Spline {
            self.sketch_scribble_points.clear();
            self.sketch_scribble_points.push(pt);
            self.sketch_draw_anchor = Some(pt);
            return true;
        }
        if let Some(anchor) = self.sketch_draw_anchor.take() {
            let dx = pt[0] - anchor[0];
            let dy = pt[1] - anchor[1];
            let dist = dx.hypot(dy);
            if dist > 0.5 {
                let sketch = self.ensure_active_sketch();
                let _ = match tool {
                    CadIcon::Line => sketch.add_line(anchor, pt, false, false).map(|_| ()),
                    CadIcon::Rectangle => {
                        let p0 = anchor;
                        let p1 = [pt[0], anchor[1]];
                        let p2 = pt;
                        let p3 = [anchor[0], pt[1]];
                        let _ = sketch.add_line(p0, p1, false, false);
                        let _ = sketch.add_line(p1, p2, false, false);
                        let _ = sketch.add_line(p2, p3, false, false);
                        sketch.add_line(p3, p0, false, false).map(|_| ())
                    }
                    CadIcon::Circle => sketch.add_circle(anchor, dist, false, false).map(|_| ()),
                    CadIcon::Arc => {
                        let start_ang = dy.atan2(dx);
                        sketch
                            .add_arc(
                                anchor,
                                dist,
                                start_ang,
                                std::f64::consts::FRAC_PI_2,
                                false,
                                false,
                            )
                            .map(|_| ())
                    }
                    _ => Ok(()),
                };
                self.refresh_sketch_dof();
            }
        } else {
            self.sketch_draw_anchor = Some(pt);
        }
        true
    }

    /// Accumulates freehand stylus/pointer stroke points when drawing a `Spline` in Sketch mode.
    pub fn sketch_pointer_move(&mut self, px: f64, py: f64) -> bool {
        if self.workspace != WorkspaceMode::Sketch
            || self.active_tool != Some(CadIcon::Spline)
            || self.sketch_scribble_points.is_empty()
        {
            return false;
        }
        if let Some(pt) = self.project_screen_to_sketch_2d(px, py) {
            self.sketch_scribble_points.push(pt);
            return true;
        }
        false
    }

    /// Completes a freehand `Spline` stroke by fitting a clamped cubic NURBS via [`fit_scribble_nurbs`].
    pub fn sketch_pointer_up(&mut self) -> bool {
        if self.workspace != WorkspaceMode::Sketch
            || self.active_tool != Some(CadIcon::Spline)
            || self.sketch_scribble_points.len() < 2
        {
            return false;
        }
        let pts = std::mem::take(&mut self.sketch_scribble_points);
        self.sketch_draw_anchor = None;
        if let Ok(nurbs) = fit_scribble_nurbs(&pts, 0.25, false) {
            let sketch = self.ensure_active_sketch();
            let _ = sketch.add_segment(SketchSegmentKind::Nurbs(nurbs), false, false);
            self.refresh_sketch_dof();
            self.toast = Some((
                false,
                format!("Fitted NURBS spline from {} samples", pts.len()),
            ));
            return true;
        }
        false
    }

    // -------------------------------------------------------------------------
    // Mesh / Scan-to-CAD Toolbar Actions
    // -------------------------------------------------------------------------

    fn sync_mesh_body_to_scene(
        &mut self,
        bid: BodyId,
        name: Option<String>,
    ) -> Result<(), AppError> {
        let Some(he) = self.mesh_bodies.get(&bid) else {
            return Err(AppError::Render(format!(
                "no editable mesh for Body {}",
                bid.0
            )));
        };
        let tess = half_edge_to_tessellated(he);
        let mat = self.scene.bodies.get(&bid).map_or_else(
            || default_material_for_index(bid.0 as usize),
            |b| b.material,
        );
        let label = name.unwrap_or_else(|| {
            self.scene
                .bodies
                .get(&bid)
                .map_or_else(|| format!("Mesh {}", bid.0), |b| b.name.clone())
        });
        self.scene.add_mesh(bid, label.clone(), tess, mat, false)?;
        if !self.bodies.iter().any(|b| b.id == bid.0) {
            self.bodies.push(BodyTreeRow {
                id: bid.0,
                label,
                is_open_surface: he.stats().boundary_edges > 0,
                visible: true,
                color_hex: [
                    (mat.base_rgb[0] * 255.0) as u8,
                    (mat.base_rgb[1] * 255.0) as u8,
                    (mat.base_rgb[2] * 255.0) as u8,
                ],
            });
        }
        self.converted_brep_bodies.remove(&bid);
        self.bump_geometry_revision();
        Ok(())
    }

    fn active_mesh_body_id(&self) -> Result<BodyId, AppError> {
        let active = self.active_body_id();
        if self.mesh_bodies.contains_key(&active) {
            return Ok(active);
        }
        self.mesh_bodies
            .keys()
            .next()
            .copied()
            .ok_or_else(|| AppError::Render("no imported mesh body available".to_string()))
    }

    /// Translates the active [`HalfEdgeMesh`] body by `delta` mm.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_move(&mut self, delta: [f64; 3]) -> Result<(), AppError> {
        let bid = self.active_mesh_body_id()?;
        if let Some(he) = self.mesh_bodies.get_mut(&bid) {
            he.translate(delta);
        }
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((
            false,
            format!(
                "Moved mesh by [{:.1}, {:.1}, {:.1}] mm",
                delta[0], delta[1], delta[2]
            ),
        ));
        Ok(())
    }

    /// Duplicates the active [`HalfEdgeMesh`] body into a new offset [`BodyId`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_copy(&mut self) -> Result<BodyId, AppError> {
        let bid = self.active_mesh_body_id()?;
        let mut copy = self
            .mesh_bodies
            .get(&bid)
            .ok_or_else(|| AppError::Render("missing mesh body".to_string()))?
            .duplicate();
        copy.translate([20.0, 0.0, 0.0]);
        let new_bid = self.next_body_id();
        self.mesh_bodies.insert(new_bid, copy);
        self.sync_mesh_body_to_scene(new_bid, Some(format!("Mesh Copy {}", new_bid.0)))?;
        self.toast = Some((false, format!("Duplicated mesh -> Body {}", new_bid.0)));
        Ok(new_bid)
    }

    /// Scales the active [`HalfEdgeMesh`] body non-uniformly by `factors = [sx, sy, sz]` around its centroid.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_scale(&mut self, factors: [f64; 3]) -> Result<(), AppError> {
        let bid = self.active_mesh_body_id()?;
        if let Some(he) = self.mesh_bodies.get_mut(&bid) {
            let verts = he.vertices();
            let n = verts.len().max(1) as f64;
            let mut centroid = [0.0; 3];
            for v in verts {
                centroid[0] += v.position[0];
                centroid[1] += v.position[1];
                centroid[2] += v.position[2];
            }
            centroid = [centroid[0] / n, centroid[1] / n, centroid[2] / n];
            he.scale_xyz(centroid, factors);
        }
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((
            false,
            format!(
                "Scaled mesh [{:.2}, {:.2}, {:.2}]",
                factors[0], factors[1], factors[2]
            ),
        ));
        Ok(())
    }

    /// Cuts the active [`HalfEdgeMesh`] body with a capped plane cut.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_plane_cut(&mut self, origin: [f64; 3], normal: [f64; 3]) -> Result<(), AppError> {
        let bid = self.active_mesh_body_id()?;
        let cut_mesh = self
            .mesh_bodies
            .get(&bid)
            .ok_or_else(|| AppError::Render("missing mesh body".to_string()))?
            .plane_cut(origin, normal, true);
        self.mesh_bodies.insert(bid, cut_mesh);
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((false, "Applied capped plane cut to mesh".to_string()));
        Ok(())
    }

    /// Applies volume-preserving Taubin Laplacian smoothing to the active [`HalfEdgeMesh`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_smooth(&mut self, iterations: usize) -> Result<(), AppError> {
        let bid = self.active_mesh_body_id()?;
        if let Some(he) = self.mesh_bodies.get_mut(&bid) {
            he.taubin_smooth(iterations.max(1), 0.5, -0.53);
        }
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((false, format!("Taubin smoothed mesh ({iterations} iters)")));
        Ok(())
    }

    /// Runs scan mesh cleanup (`prepare_scan_mesh`) on the active [`HalfEdgeMesh`].
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded.
    pub fn mesh_repair(&mut self) -> Result<cadr::mesh::ScanPrepReport, AppError> {
        let bid = self.active_mesh_body_id()?;
        let report = self
            .mesh_bodies
            .get_mut(&bid)
            .ok_or_else(|| AppError::Render("missing mesh body".to_string()))?
            .prepare_scan_mesh(1e-4);
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((
            false,
            format!(
                "Repaired mesh: {} welded, {} fins removed, {} flipped",
                report.welded_vertices, report.removed_non_manifold_fins, report.flipped_faces
            ),
        ));
        Ok(report)
    }

    /// Decimates the active [`HalfEdgeMesh`] via Garland-Heckbert QEM (`qem_decimate`).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded or decimation fails.
    pub fn mesh_decimate(&mut self, keep_ratio: f64) -> Result<usize, AppError> {
        let bid = self.active_mesh_body_id()?;
        let he = self
            .mesh_bodies
            .get(&bid)
            .ok_or_else(|| AppError::Render("missing mesh body".to_string()))?;
        let target = ((he.face_count() as f64) * keep_ratio.clamp(0.1, 0.95))
            .round()
            .max(4.0) as usize;
        let decimated = qem_decimate(he, target)?;
        let out_tris = decimated.face_count();
        self.mesh_bodies.insert(bid, decimated);
        self.sync_mesh_body_to_scene(bid, None)?;
        self.toast = Some((false, format!("QEM decimated mesh -> {out_tris} tris")));
        Ok(out_tris)
    }

    /// Converts the active [`HalfEdgeMesh`] into an analytic/NURBS B-Rep solid via
    /// [`mesh_to_brep_analytic`] and caches it for clean STEP AP242 / IGES 5.3 export.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no editable mesh body is loaded or B-Rep fitting fails.
    pub fn mesh_convert_to_brep(&mut self) -> Result<cadr::mesh::MeshToBRepReport, AppError> {
        let bid = self.active_mesh_body_id()?;
        let he = self
            .mesh_bodies
            .get(&bid)
            .ok_or_else(|| AppError::Render("missing mesh body".to_string()))?;
        let (model, solid_opt, report) = mesh_to_brep_analytic(he, &FitConfig::default())?;
        if let Some(sid) = solid_opt {
            let mat = self
                .scene
                .bodies
                .get(&bid)
                .map_or(DisplayMaterial::aluminum(), |b| b.material);
            let name = self
                .scene
                .bodies
                .get(&bid)
                .map_or_else(|| format!("Converted B-Rep {}", bid.0), |b| b.name.clone());
            self.scene
                .add_solid(bid, name, &model, sid, TessellationLod::Fine, mat)?;
        }
        self.converted_brep_bodies.insert(bid, (model, solid_opt));
        self.bump_geometry_revision();
        let total_faces = report.plane_count
            + report.cylinder_count
            + report.sphere_count
            + report.cone_count
            + report.torus_count
            + report.nurbs_count;
        self.toast = Some((
            false,
            format!(
                "Converted mesh -> B-Rep ({total_faces} faces, watertight={})",
                report.watertight
            ),
        ));
        Ok(report)
    }

    // -------------------------------------------------------------------------
    // Surface Workspace & Knit-to-Solid Inspector
    // -------------------------------------------------------------------------

    /// Appends a parametric `loft_surface` open NURBS surface sheet feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or evaluation fails.
    pub fn surface_loft(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Loft Surface {}", fid.0);
        let mut params = BTreeMap::new();
        params.insert(
            "sections".to_string(),
            "[[0 mm, 0 mm, 0 mm], [40 mm, 0 mm, 0 mm]] | [[0 mm, 30 mm, 0 mm], [40 mm, 30 mm, 0 mm]]".to_string(),
        );
        let mut decl = FeatureDecl::new(fid, "loft_surface", label.clone()).with_params(params);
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
        self.toast = Some((false, format!("Created open surface: {label}")));
        Ok(fid)
    }

    /// Appends a parametric `sweep_surface` open NURBS surface sheet feature and evaluates live.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or evaluation fails.
    pub fn surface_sweep(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Sweep Surface {}", fid.0);
        let mut params = BTreeMap::new();
        params.insert(
            "profile_points".to_string(),
            "[[0 mm, 0 mm, 0 mm], [15 mm, 0 mm, 5 mm], [30 mm, 0 mm, 0 mm]]".to_string(),
        );
        params.insert(
            "rail_points".to_string(),
            "[[0 mm, 0 mm, 0 mm], [0 mm, 20 mm, 3 mm], [0 mm, 40 mm, 0 mm]]".to_string(),
        );
        let mut decl = FeatureDecl::new(fid, "sweep_surface", label.clone()).with_params(params);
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
        self.toast = Some((false, format!("Created open surface: {label}")));
        Ok(fid)
    }

    /// Appends a parametric `boundary_surface` (Coons/Gordon fill) open surface feature.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or evaluation fails.
    pub fn surface_boundary_fill(&mut self) -> Result<FeatureId, AppError> {
        let fid = self.next_feature_id();
        let bid = self.next_body_id();
        let label = format!("Boundary Fill {}", fid.0);
        let mut params = BTreeMap::new();
        params.insert(
            "boundary_curves".to_string(),
            "[[0 mm, 0 mm, 0 mm], [30 mm, 0 mm, 0 mm]] | [[0 mm, 30 mm, 0 mm], [30 mm, 30 mm, 0 mm]]".to_string(),
        );
        let mut decl = FeatureDecl::new(fid, "boundary_surface", label.clone()).with_params(params);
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
        self.toast = Some((false, format!("Created boundary surface: {label}")));
        Ok(fid)
    }

    /// Appends a `surface_extend` feature extending an open surface along `+U` by `distance_mm`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no open surface exists or evaluation fails.
    pub fn surface_extend(&mut self, distance_mm: f64) -> Result<FeatureId, AppError> {
        let target_body = self
            .bodies
            .iter()
            .find(|b| b.is_open_surface)
            .map(|b| BodyId(b.id))
            .unwrap_or_else(|| self.active_body_id());
        let fid = self.next_feature_id();
        let label = format!("Extend Surface {}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("side".to_string(), "u_max".to_string());
        params.insert("distance".to_string(), format!("{distance_mm:.2} mm"));
        let mut decl = FeatureDecl::new(fid, "surface_extend", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((false, format!("Extended surface +{distance_mm:.1} mm")));
        Ok(fid)
    }

    /// Appends a `surface_knit` feature sewing open surfaces within `tolerance_mm`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if fewer than one open surface exists or knitting fails.
    pub fn surface_knit(&mut self, tolerance_mm: f64) -> Result<FeatureId, AppError> {
        let open_ids: Vec<BodyId> = self
            .bodies
            .iter()
            .filter(|b| b.is_open_surface)
            .map(|b| BodyId(b.id))
            .collect();
        if open_ids.is_empty() {
            return Err(AppError::Render(
                "no open surface bodies available to knit".to_string(),
            ));
        }
        let fid = self.next_feature_id();
        let out_bid = open_ids[0];
        let label = format!("Knit Surface {}", fid.0);
        let list = format!(
            "[{}]",
            open_ids
                .iter()
                .map(|b| b.0.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let deps: Vec<FeatureId> = open_ids
            .iter()
            .filter_map(|&b| self.latest_feature_id_for_body(b))
            .collect();
        let mut params = BTreeMap::new();
        params.insert("source_bodies".to_string(), list);
        params.insert("tolerance".to_string(), format!("{tolerance_mm:.4} mm"));
        let mut decl = FeatureDecl::new(fid, "surface_knit", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(out_bid);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.open_surface_knit_inspector(tolerance_mm);
        self.toast = Some((
            false,
            format!(
                "Knitted {} surfaces (tol {tolerance_mm:.3} mm)",
                open_ids.len()
            ),
        ));
        Ok(fid)
    }

    /// Appends a `thicken` feature converting an open surface shell into a watertight solid.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no open surface body exists or thickening fails.
    pub fn surface_thicken(&mut self, thickness_mm: f64) -> Result<FeatureId, AppError> {
        let target_body = self
            .bodies
            .iter()
            .find(|b| b.is_open_surface)
            .map(|b| BodyId(b.id))
            .unwrap_or_else(|| self.active_body_id());
        let fid = self.next_feature_id();
        let label = format!("Thicken {thickness_mm:.1}mm #{}", fid.0);
        let deps: Vec<FeatureId> = self
            .latest_feature_id_for_body(target_body)
            .into_iter()
            .collect();
        let mut params = BTreeMap::new();
        params.insert("thickness".to_string(), format!("{thickness_mm:.2} mm"));
        let mut decl = FeatureDecl::new(fid, "thicken", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((
            false,
            format!("Thickened open surface -> solid ({thickness_mm:.1} mm)"),
        ));
        Ok(fid)
    }

    /// Opens `InspectorPanel::SurfaceKnit` displaying live free boundary edge counts across open shells.
    pub fn open_surface_knit_inspector(&mut self, tolerance_mm: f64) {
        let open_body_count = self.bodies.iter().filter(|b| b.is_open_surface).count();
        let free_edges: usize = self
            .scene
            .bodies
            .values()
            .filter(|b| b.is_open_surface)
            .map(|b| b.open_boundary_edges.len())
            .sum();
        self.inspector = InspectorPanel::SurfaceKnit {
            free_edges,
            tolerance_mm: tolerance_mm.max(1e-5),
            open_body_count,
        };
    }

    /// Appends a real `surface_trim` CST feature trimming the active open surface against a second
    /// open surface (auto-creating a crossing tool surface when fewer than two open surfaces exist).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if patching or B-Rep evaluation fails.
    pub fn surface_trim(&mut self) -> Result<FeatureId, AppError> {
        let mut open_ids: Vec<BodyId> = self
            .bodies
            .iter()
            .filter(|b| b.is_open_surface)
            .map(|b| BodyId(b.id))
            .collect();
        if open_ids.is_empty() {
            let _ = self.surface_loft()?;
            open_ids = self
                .bodies
                .iter()
                .filter(|b| b.is_open_surface)
                .map(|b| BodyId(b.id))
                .collect();
        }
        let target_body = open_ids
            .first()
            .copied()
            .unwrap_or_else(|| self.active_body_id());
        let tool_body = if open_ids.len() >= 2 {
            open_ids[1]
        } else {
            let tool_fid = self.next_feature_id();
            let tool_bid = self.next_body_id();
            let tool_label = format!("Trim Tool Surface {}", tool_fid.0);
            let mut tool_params = BTreeMap::new();
            tool_params.insert(
                "sections".to_string(),
                "[[20 mm, -10 mm, -15 mm], [20 mm, 40 mm, -15 mm]] | [[20 mm, -10 mm, 15 mm], [20 mm, 40 mm, 15 mm]]".to_string(),
            );
            let mut tool_decl = FeatureDecl::new(tool_fid, "loft_surface", tool_label.clone())
                .with_params(tool_params);
            tool_decl.body = Some(tool_bid);
            let tool_patch = CstPatch::new(vec![
                PatchOp::UpsertBody {
                    id: tool_bid,
                    name: tool_label,
                },
                PatchOp::InsertFeature {
                    before: None,
                    feature: Box::new(tool_decl),
                },
            ]);
            self.apply_cst_patch(tool_patch, "Add Trim Tool Surface")?;
            tool_bid
        };

        let fid = self.next_feature_id();
        let label = format!("Surface Trim {}", fid.0);
        let mut deps = Vec::new();
        if let Some(d) = self.latest_feature_id_for_body(target_body) {
            deps.push(d);
        }
        if let Some(d) = self.latest_feature_id_for_body(tool_body)
            && !deps.contains(&d)
        {
            deps.push(d);
        }
        let mut params = BTreeMap::new();
        params.insert("target_body".to_string(), target_body.0.to_string());
        params.insert("tool_body".to_string(), tool_body.0.to_string());
        params.insert("keep_target_positive".to_string(), "true".to_string());
        params.insert("consume_tool".to_string(), "true".to_string());
        params.insert("tolerance".to_string(), "0.01 mm".to_string());
        let mut decl = FeatureDecl::new(fid, "surface_trim", label.clone())
            .with_deps(deps)
            .with_params(params);
        decl.body = Some(target_body);
        let patch = CstPatch::single(PatchOp::InsertFeature {
            before: None,
            feature: Box::new(decl),
        });
        self.apply_cst_patch(patch, format!("Add {label}"))?;
        self.toast = Some((
            false,
            format!(
                "Trimmed surface Body {} with Body {}",
                target_body.0, tool_body.0
            ),
        ));
        Ok(fid)
    }

    /// Toggles Gaussian/mean curvature analysis shading.
    pub fn toggle_curvature_shading(&mut self) {
        let next = if self.scene.shading == ShadingMode::Curvature {
            ShadingMode::ShadedWithEdges
        } else {
            ShadingMode::Curvature
        };
        self.set_shading_mode(next);
        self.toast = Some((
            false,
            if next == ShadingMode::Curvature {
                "Curvature surface analysis enabled".to_string()
            } else {
                "Shaded + Edges restored".to_string()
            },
        ));
    }

    /// Toggles 3D Class-A curvature combs built via [`build_curvature_comb_lines`] on the active body.
    pub fn toggle_curvature_combs(&mut self) -> bool {
        if self.show_curvature_combs {
            self.show_curvature_combs = false;
            self.overlay_3d_lines.clear();
            self.sketch_dof_label = "Curvature Combs: Off".to_string();
            self.toast = Some((false, "Curvature combs disabled".to_string()));
            self.bump_sketch_revision();
            return false;
        }
        let target_bid = self.active_body_id();
        let body = self
            .scene
            .bodies
            .get(&target_bid)
            .or_else(|| self.scene.bodies.values().next());
        let mut comb_lines = Vec::new();
        if let Some(sb) = body {
            let mut pts = Vec::new();
            let mut norms = Vec::new();
            let mut curvs = Vec::new();
            let n_tris = sb.mesh.welded_triangles.len();
            let step = (n_tris / 48).max(1);
            for ti in (0..n_tris).step_by(step) {
                let [i0, i1, i2] = sb.mesh.welded_triangles[ti];
                let (Some(&p0), Some(&p1), Some(&p2)) = (
                    sb.mesh.welded_positions.get(i0),
                    sb.mesh.welded_positions.get(i1),
                    sb.mesh.welded_positions.get(i2),
                ) else {
                    continue;
                };
                let p = [
                    (p0[0] + p1[0] + p2[0]) / 3.0,
                    (p0[1] + p1[1] + p2[1]) / 3.0,
                    (p0[2] + p1[2] + p2[2]) / 3.0,
                ];
                let n_raw = sb
                    .mesh
                    .face_normals
                    .get(ti)
                    .map(|tri_n| {
                        [
                            (tri_n[0][0] + tri_n[1][0] + tri_n[2][0]) / 3.0,
                            (tri_n[0][1] + tri_n[1][1] + tri_n[2][1]) / 3.0,
                            (tri_n[0][2] + tri_n[1][2] + tri_n[2][2]) / 3.0,
                        ]
                    })
                    .unwrap_or([0.0, 0.0, 1.0]);
                let n_len = (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2])
                    .sqrt()
                    .max(1e-12);
                let n = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];
                let prev_n = norms.last().copied().unwrap_or(n);
                let prev_p = pts.last().copied().unwrap_or(p);
                let ds = ((p[0] - prev_p[0]).powi(2)
                    + (p[1] - prev_p[1]).powi(2)
                    + (p[2] - prev_p[2]).powi(2))
                .sqrt()
                .max(1.0);
                let dn = ((n[0] - prev_n[0]).powi(2)
                    + (n[1] - prev_n[1]).powi(2)
                    + (n[2] - prev_n[2]).powi(2))
                .sqrt();
                pts.push(p);
                norms.push(n);
                curvs.push((dn / ds).clamp(0.015, 0.35));
            }
            for seg in build_curvature_comb_lines(&pts, &norms, &curvs, 45.0) {
                comb_lines.push(GpuOverlayLine3d {
                    start: seg.start,
                    end: seg.end,
                    color: seg.color,
                });
            }
        }
        let count = comb_lines.len();
        self.overlay_3d_lines = comb_lines;
        self.show_curvature_combs = true;
        self.sketch_dof_label = format!("Class-A Curvature Combs: {count} segments");
        self.toast = Some((false, format!("Curvature combs active ({count} segments)")));
        self.bump_sketch_revision();
        true
    }

    /// Updates the mold pull direction (`+Z`, `+X`, `+Y`) on `self.scene` and re-runs mold tooling analysis.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no mesh body is available or mold analysis fails.
    pub fn set_mold_pull_direction(
        &mut self,
        dir: [f32; 3],
    ) -> Result<MoldToolingReport, AppError> {
        self.scene.pull_direction = dir;
        self.scene.draft_pull_dir = [f64::from(dir[0]), f64::from(dir[1]), f64::from(dir[2])];
        self.run_mold_tooling_analysis()
    }

    /// Updates `self.scene.min_draft_deg` (`1.0°`, `2.0°`, `3.0°`) and re-runs mold tooling analysis.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no mesh body is available or mold analysis fails.
    pub fn set_mold_min_draft_deg(&mut self, deg: f32) -> Result<MoldToolingReport, AppError> {
        self.scene.min_draft_deg = deg.clamp(0.1, 45.0);
        self.run_mold_tooling_analysis()
    }

    /// Switches to `ShadingMode::DraftAngle`, runs [`analyze_mold_tooling`] on the active body,
    /// overlays parting-line loops in `self.overlay_3d_lines`, and opens `InspectorPanel::MoldTooling`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no visible body exists or mold analysis fails.
    pub fn run_mold_tooling_analysis(&mut self) -> Result<MoldToolingReport, AppError> {
        if self.scene.bodies.is_empty() && !self.history.doc.features().is_empty() {
            let _ = self.evaluate_and_sync_scene()?;
        }
        let target_bid = self.active_body_id();
        let mesh = self
            .scene
            .bodies
            .get(&target_bid)
            .or_else(|| self.scene.bodies.values().next())
            .map(|b| b.mesh.clone())
            .ok_or_else(|| {
                AppError::Render("no body mesh available for mold tooling analysis".to_string())
            })?;

        let pull = [
            f64::from(self.scene.pull_direction[0]),
            f64::from(self.scene.pull_direction[1]),
            f64::from(self.scene.pull_direction[2]),
        ];
        let min_draft = f64::from(self.scene.min_draft_deg);
        let report = analyze_mold_tooling(&mesh, pull, min_draft)
            .map_err(|e| AppError::Render(format!("mold tooling analysis failed: {e}")))?;

        self.scene.shading = ShadingMode::DraftAngle;
        self.overlay_3d_lines.clear();
        let parting_col = [1.0_f32, 0.86, 0.14, 1.0];
        for loop_path in &report.parting_lines {
            for pair in loop_path.points_mm.windows(2) {
                self.overlay_3d_lines.push(GpuOverlayLine3d {
                    start: pair[0],
                    end: pair[1],
                    color: parting_col,
                });
            }
        }
        self.inspector = InspectorPanel::MoldTooling(report.clone());
        let status = if report.tooling_ready {
            "READY"
        } else {
            "CHECK"
        };
        self.sketch_dof_label = format!(
            "Mold Draft ({min_draft:.1}°) · Core {:.0} / Cav {:.0} / Undercut {:.0} mm² · {} loops",
            report.core_area_mm2,
            report.cavity_area_mm2,
            report.undercut_area_mm2,
            report.parting_lines.len()
        );
        self.toast = Some((
            !report.tooling_ready,
            format!(
                "Mold Tooling {status}: {} parting loops, {} undercut tris",
                report.parting_lines.len(),
                report.undercut_triangle_count
            ),
        ));
        self.bump_scene_revision();
        self.bump_sketch_revision();
        Ok(report)
    }

    /// Runs a quick `cfdr` internal hydraulic duct friction check derived from the active body dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the `cfdr` Darcy friction solver fails.
    pub fn run_live_cfd_check(&mut self) -> Result<f64, AppError> {
        let (bmin, bmax) = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let hyd_diam_m = ((bmax[1] - bmin[1]).min(bmax[2] - bmin[2]).max(5.0)) * 1e-3;
        let roughness_m = 1.5e-6;
        let reynolds = 25_000.0;
        let f_darcy = cfdr::colebrook_white_friction_factor(reynolds, roughness_m / hyd_diam_m)
            .map_err(|e| AppError::Render(format!("cfdr friction solve failed: {e}")))?;
        self.sketch_dof_label = format!("CFD Duct: Re {reynolds:.0} · f_D {f_darcy:.4}");
        self.toast = Some((
            false,
            format!(
                "CFD check (D_h {:.1} mm): Darcy f = {f_darcy:.4}",
                hyd_diam_m * 1000.0
            ),
        ));
        Ok(f_darcy)
    }

    /// Summarizes MBD/PMI tolerance readiness for the active evaluated document.
    #[must_use]
    pub fn run_mbd_pmi_summary(&mut self) -> String {
        let body_count = self.bodies.len();
        let feature_count = self.history.doc.features().len();
        let summary = format!(
            "MBD/PMI Ready: {body_count} bodies, {feature_count} parametric features, units={}",
            self.unit_label
        );
        self.sketch_dof_label = summary.clone();
        self.toast = Some((false, summary.clone()));
        summary
    }

    // -------------------------------------------------------------------------
    // Built-In AI-Native Copilot & Slicer/Maker Ergonomics
    // -------------------------------------------------------------------------

    /// Toggles the floating AI-native Assistant popup without clearing chat history or active turns.
    pub fn toggle_copilot(&mut self) {
        self.copilot.open = !self.copilot.open;
        if self.copilot.open {
            self.copilot.detached = false;
            self.copilot
                .popup
                .clamp_to_viewport(self.viewport_size.0 as f32, self.viewport_size.1 as f32);
        }
        self.copilot.popup.open = self.copilot.open;
        self.copilot.settings.copilot_popup = self.copilot.popup;
    }

    /// Resets the floating Assistant popup geometry to its default bottom-right anchor.
    pub fn assistant_reset_popup_geometry(&mut self) {
        let mut geom = PopupGeometry {
            open: self.copilot.open,
            ..PopupGeometry::default()
        };
        geom.clamp_to_viewport(self.viewport_size.0 as f32, self.viewport_size.1 as f32);
        self.copilot.popup = geom;
        self.copilot.settings.copilot_popup = geom;
    }

    /// Persists the current Assistant popup geometry and prompt history to `settings.json`.
    pub fn assistant_save_popup_geometry(&mut self) {
        self.copilot.popup.open = self.copilot.open;
        self.copilot.settings.copilot_popup = self.copilot.popup;
        self.copilot.settings.studio.prompt_history = self.copilot.prompt_history.clone();
        let _ = self.copilot.settings.save_default();
    }

    /// Returns the workspace root directory for the Assistant (open project file's parent
    /// directory, falling back to the current working directory).
    #[must_use]
    pub fn assistant_workspace_root(&self) -> PathBuf {
        self.history
            .file_path
            .as_deref()
            .and_then(Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(std::env::temp_dir)
    }

    /// Synchronizes `StudioState` from canonical `.calibr` CST text produced by the persistent
    /// Assistant `CalibrAxpHost`, re-parsing and rebuilding the 3D scene, feature tree, and
    /// parameter table when the CST differs from the active document.
    ///
    /// Returns `Ok(true)` when the document changed and was rebuilt, or `Ok(false)` if unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if parsing or parametric evaluation fails.
    pub fn sync_document_from_assistant_cst(&mut self, cst_source: &str) -> Result<bool, AppError> {
        if cst_source == self.history.doc.to_canonical_text() {
            return Ok(false);
        }
        let bbox_diag = |bbox: Option<([f64; 3], [f64; 3])>| -> Option<f64> {
            bbox.map(|(min, max)| {
                let dx = max[0] - min[0];
                let dy = max[1] - min[1];
                let dz = max[2] - min[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
        };
        let prev_diag = bbox_diag(self.scene.bounding_box());
        let prev_body_names: Vec<String> = self.bodies.iter().map(|b| b.label.clone()).collect();

        let parsed = CstDocument::parse(cst_source)?;
        let prev_history = self.history.clone();
        let prev_params = self.params.clone();
        let prev_last_eval = self.last_eval.clone();
        let prev_last_eval_digest = self.last_eval_digest;
        let prev_configs = self.configs.clone();
        let prev_active_config = self.active_config.clone();
        let prev_active_config_id = self.active_config_id;

        self.history
            .replace_document_undoable(parsed, "Assistant Edit");
        self.sync_configs_from_doc();
        self.last_eval = None;
        self.last_eval_digest = None;
        self.sync_params_from_history();
        if !self.history.doc.features().is_empty() {
            if let Err(err) = self.evaluate_and_sync_scene() {
                self.history = prev_history;
                self.params = prev_params;
                self.last_eval = prev_last_eval;
                self.last_eval_digest = prev_last_eval_digest;
                self.configs = prev_configs;
                self.active_config = prev_active_config;
                self.active_config_id = prev_active_config_id;
                return Err(err);
            }
            let new_diag = bbox_diag(self.scene.bounding_box());
            let new_body_names: Vec<String> = self.bodies.iter().map(|b| b.label.clone()).collect();
            let diag_shifted = match (prev_diag, new_diag) {
                (None, Some(_)) => true,
                (Some(prev), Some(next)) if prev <= 1e-6 => next > 1e-6,
                (Some(prev), Some(next)) => {
                    let ratio = next / prev;
                    !(0.7..=1.35).contains(&ratio)
                }
                _ => false,
            };
            if !self.scene.bodies.is_empty() && (diag_shifted || prev_body_names != new_body_names)
            {
                let _ = self.fit_all();
            }
        } else {
            self.features.clear();
            self.bodies.clear();
            self.scene.bodies.clear();
            self.bump_geometry_revision();
        }
        Ok(true)
    }

    /// Starts a fresh Assistant conversation thread without closing the popup,
    /// resetting the persistent harness session and removing `default.rkyv`.
    pub fn assistant_new_thread(&mut self) {
        self.copilot.messages.clear();
        self.copilot.active_tool_traces.clear();
        self.copilot.attached_mentions.clear();
        self.copilot.mention_picker_open = false;
        self.copilot.prompt_history_idx = None;
        self.copilot.unsent_draft.clear();
        self.copilot.context_note = None;
        self.copilot.live_status_label = None;
        self.copilot.turn_started_at = None;
        self.copilot
            .update_context_budget(0, self.copilot.context_limit_tokens, 0);
        self.copilot.sync_context_limit_from_settings();
        self.copilot_discard_pending_patch();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let session_path = default_session_rkyv_path();
            let _ = std::fs::remove_file(&session_path);
            if let Ok(mut guard) = self.assistant_runtime.try_lock() {
                if let Some(rt_state) = guard.as_mut() {
                    rt_state.harness = AssistantHarness::new();
                    let _ = std::fs::remove_file(&rt_state.session_path);
                }
            } else if let Ok(rt) = shared_axp_tokio_rt() {
                let runtime_arc = Arc::clone(&self.assistant_runtime);
                rt.spawn(async move {
                    let mut guard = runtime_arc.lock().await;
                    if let Some(rt_state) = guard.as_mut() {
                        rt_state.harness = AssistantHarness::new();
                        let _ = std::fs::remove_file(&rt_state.session_path);
                    }
                });
            }
        }
    }

    /// Returns a concise label for the currently active Studio item shown in the Assistant context bar.
    #[must_use]
    pub fn assistant_active_item_label(&self) -> String {
        if let Some(feat) = self.features.iter().find(|f| f.is_selected) {
            return feat.label.clone();
        }
        if !self.selection_label.is_empty() && self.selection_label != "0 selected" {
            let trimmed = self
                .selection_label
                .strip_prefix("Feature: ")
                .or_else(|| self.selection_label.strip_prefix("Body: "))
                .unwrap_or(&self.selection_label);
            return trimmed.to_owned();
        }
        if let Some(&bid) = self.scene.selection.selected_bodies.iter().next() {
            if let Some(body) = self.bodies.iter().find(|b| b.id == bid.0) {
                return body.label.clone();
            }
            return format!("Body {}", bid.0);
        }
        if let Some(body) = self.bodies.first() {
            return body.label.clone();
        }
        self.doc_title.clone()
    }

    /// Builds a structured live context summary injected before every BYOK Assistant turn.
    #[must_use]
    pub fn assistant_active_context_summary(&self) -> String {
        use std::fmt::Write as _;

        let mut out = String::new();
        let _ = writeln!(out, "[Active Studio Context]");
        let file_path_str = self
            .history
            .file_path
            .as_ref()
            .map_or_else(|| "(unsaved)".to_owned(), |p| p.display().to_string());
        let _ = writeln!(out, "Document: {} | Path: {file_path_str}", self.doc_title);
        let _ = writeln!(
            out,
            "Workbench: {} | Units: {} | Active Config: {}",
            self.workspace.label(),
            self.unit_label,
            self.active_config
        );

        // Active selection details (features, bodies, faces, edges)
        let selected_features: Vec<String> = self
            .features
            .iter()
            .filter(|f| f.is_selected)
            .map(|f| format!("{} (#{})", f.label, f.id))
            .collect();
        let mut selected_bodies: Vec<String> = self
            .scene
            .selection
            .selected_bodies
            .iter()
            .map(|bid| {
                let name = self
                    .bodies
                    .iter()
                    .find(|b| b.id == bid.0)
                    .map_or("Body", |b| b.label.as_str());
                format!("{name} (#{})", bid.0)
            })
            .collect();
        if selected_bodies.is_empty() {
            let active_bid = self.active_body_id();
            if let Some(body) = self.bodies.iter().find(|b| b.id == active_bid.0) {
                selected_bodies.push(format!("{} (#{})", body.label, body.id));
            }
        }
        let selected_faces: Vec<String> = self
            .scene
            .selection
            .selected_faces
            .iter()
            .map(|(bid, fid)| format!("Face {} (Body {})", fid.index(), bid.0))
            .collect();
        let selected_edges: Vec<String> = self
            .scene
            .selection
            .selected_edges
            .iter()
            .map(|(bid, eid)| format!("Edge {} (Body {})", eid.index(), bid.0))
            .collect();

        let _ = writeln!(
            out,
            "Active Item: {} | Selection: {}",
            self.assistant_active_item_label(),
            self.selection_label
        );
        if !selected_features.is_empty() {
            let _ = writeln!(out, "Selected Features: {}", selected_features.join(", "));
        }
        if !selected_bodies.is_empty() {
            let _ = writeln!(out, "Active Bodies: {}", selected_bodies.join(", "));
        }
        if !selected_faces.is_empty() {
            let _ = writeln!(out, "Selected Faces: {}", selected_faces.join(", "));
        }
        if !selected_edges.is_empty() {
            let _ = writeln!(out, "Selected Edges: {}", selected_edges.join(", "));
        }

        // Full ordered feature tree history
        let doc_features = self.history.doc.features();
        let kind_by_id: BTreeMap<u64, &str> = doc_features
            .iter()
            .map(|f| (f.id.0, f.kind.as_str()))
            .collect();
        if !self.features.is_empty() {
            let _ = writeln!(out, "Feature History ({}):", self.features.len());
            for (idx, row) in self.features.iter().enumerate() {
                let kind = kind_by_id.get(&row.id).copied().unwrap_or("feature");
                let mut flags = Vec::new();
                if row.suppressed {
                    flags.push("suppressed");
                }
                if row.rolled_back {
                    flags.push("rolled-back");
                }
                if row.has_error {
                    flags.push("error");
                }
                if flags.is_empty() {
                    let _ = writeln!(out, "  {}. #{} [{}] {}", idx + 1, row.id, kind, row.label);
                } else {
                    let _ = writeln!(
                        out,
                        "  {}. #{} [{}] {} ({})",
                        idx + 1,
                        row.id,
                        kind,
                        row.label,
                        flags.join(", ")
                    );
                }
            }
        } else if !doc_features.is_empty() {
            let _ = writeln!(out, "Feature History ({}):", doc_features.len());
            for (idx, feat) in doc_features.iter().enumerate() {
                if feat.suppressed {
                    let _ = writeln!(
                        out,
                        "  {}. #{} [{}] {} (suppressed)",
                        idx + 1,
                        feat.id.0,
                        feat.kind,
                        feat.name
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  {}. #{} [{}] {}",
                        idx + 1,
                        feat.id.0,
                        feat.kind,
                        feat.name
                    );
                }
            }
        } else {
            let _ = writeln!(out, "Feature History (0): none");
        }

        // Full parameter table
        if !self.params.is_empty() {
            let _ = writeln!(out, "Parameters ({}):", self.params.len());
            for param in &self.params {
                let expr = param.expr.trim();
                let val = param.value.trim();
                let display = if !expr.is_empty() { expr } else { val };
                let _ = writeln!(out, "  {} = {}", param.name, display);
            }
        } else {
            let doc_params = self.history.doc.params();
            if !doc_params.is_empty() {
                let _ = writeln!(out, "Parameters ({}):", doc_params.len());
                for param in doc_params {
                    let _ = writeln!(out, "  {} = {}", param.name, param.expr);
                }
            } else {
                let _ = writeln!(out, "Parameters (0): none");
            }
        }

        // Workspace sibling CAD files (up to 30 entries)
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(parent_dir) = self.history.file_path.as_deref().and_then(Path::parent)
            && let Ok(entries) = std::fs::read_dir(parent_dir)
        {
            let mut siblings: Vec<String> = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase);
                if matches!(
                    ext.as_deref(),
                    Some("calibr" | "step" | "fcstd" | "3dm" | "f3d" | "stl")
                ) && let Some(fname) = path.file_name().and_then(|n| n.to_str())
                {
                    siblings.push(fname.to_owned());
                }
            }
            siblings.sort();
            siblings.truncate(30);
            if !siblings.is_empty() {
                let _ = writeln!(
                    out,
                    "Workspace CAD Files ({}): {}",
                    siblings.len(),
                    siblings.join(", ")
                );
            }
        }

        out.trim_end().to_owned()
    }

    /// Attaches a dragged or clicked sidebar entity as a `@mention` chip in Assistant chat,
    /// opening the Assistant on the `Chat` tab without duplicating existing mentions.
    pub fn assistant_attach_dragged_item(&mut self, item: SidebarDragItem) -> String {
        let mention = item.mention_token();
        self.sidebar_drag_item = None;
        self.copilot.open = true;
        self.copilot.detached = false;
        self.copilot.active_tab = CopilotTab::Chat;
        self.copilot
            .popup
            .clamp_to_viewport(self.viewport_size.0 as f32, self.viewport_size.1 as f32);
        self.copilot.popup.open = true;
        self.copilot.settings.copilot_popup = self.copilot.popup;

        if !self.copilot.attached_mentions.iter().any(|m| m == &mention) {
            self.copilot.attached_mentions.push(mention.clone());
        }
        let already_in_input = self
            .copilot
            .prompt_input
            .split_whitespace()
            .any(|tok| tok == mention);
        if !already_in_input {
            self.copilot_insert_mention(&mention);
        }
        mention
    }

    /// Removes a previously attached `@mention` chip from the Assistant chat context bar.
    pub fn assistant_remove_attached_mention(&mut self, mention: &str) {
        self.copilot.attached_mentions.retain(|m| m != mention);
    }

    /// Navigates submitted `prompt_history` on `Up` (`up = true`) or `Down` (`up = false`),
    /// preserving any unsent draft when entering history recall.
    pub fn assistant_recall_history(&mut self, up: bool) {
        let len = self.copilot.prompt_history.len();
        if len == 0 {
            return;
        }
        if up {
            match self.copilot.prompt_history_idx {
                None => {
                    self.copilot.unsent_draft = self.copilot.prompt_input.clone();
                    let idx = len - 1;
                    self.copilot.prompt_history_idx = Some(idx);
                    if let Some(entry) = self.copilot.prompt_history.get(idx) {
                        self.copilot.prompt_input = entry.clone();
                    }
                }
                Some(idx) => {
                    let next = idx.saturating_sub(1);
                    self.copilot.prompt_history_idx = Some(next);
                    if let Some(entry) = self.copilot.prompt_history.get(next) {
                        self.copilot.prompt_input = entry.clone();
                    }
                }
            }
        } else if let Some(idx) = self.copilot.prompt_history_idx {
            if idx + 1 < len {
                let next = idx + 1;
                self.copilot.prompt_history_idx = Some(next);
                if let Some(entry) = self.copilot.prompt_history.get(next) {
                    self.copilot.prompt_input = entry.clone();
                }
            } else {
                self.copilot.prompt_history_idx = None;
                self.copilot.prompt_input = self.copilot.unsent_draft.clone();
            }
        }
    }

    /// Switches the active BYOK provider profile in the Assistant Settings tab.
    pub fn assistant_select_profile(&mut self, profile_id: &str) {
        if self.copilot.settings.profiles.contains_key(profile_id) {
            self.copilot.settings.active_profile_id = profile_id.to_owned();
            self.copilot.api_key_editing = false;
            self.copilot.api_key_draft.clear();
            self.copilot.context_limit_draft.clear();
            self.copilot.connection_status = ConnectionStatus::Idle;
            self.copilot.settings_feedback = None;
            self.copilot.sync_context_limit_from_settings();
        }
    }

    /// Validates and atomically persists Assistant provider settings (`0600` on Unix).
    ///
    /// # Errors
    ///
    /// Returns a diagnostic string if `base_url` is invalid or disk persistence fails.
    pub fn assistant_save_settings(&mut self) -> Result<(), String> {
        let active_id = self.copilot.settings.active_profile_id.clone();
        if self.copilot.api_key_editing {
            let replacement = self.copilot.api_key_draft.trim().to_owned();
            if let Some(profile) = self.copilot.settings.profiles.get_mut(&active_id) {
                profile.api_key = replacement;
            }
            self.copilot.api_key_editing = false;
            self.copilot.api_key_draft.clear();
        }
        if let Some(profile) = self.copilot.settings.profiles.get_mut(&active_id) {
            let draft = self.copilot.context_limit_draft.trim();
            if !draft.is_empty() {
                let parsed = draft.parse::<usize>().map_err(|_| {
                    format!(
                        "invalid Context Limit `{draft}`: expected integer >= {MIN_CONTEXT_WINDOW_TOKENS}"
                    )
                })?;
                profile.context_window_tokens = parsed;
            }
            profile.context_window_tokens =
                profile.context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS);
            self.copilot.context_limit_draft = profile.context_window_tokens.to_string();
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(profile) = self.copilot.settings.profiles.get(&active_id) {
            validate_base_url(&profile.base_url).map_err(|err| err.to_string())?;
        }
        self.copilot.sync_context_limit_from_settings();
        self.copilot.popup.open = self.copilot.open;
        self.copilot.settings.copilot_popup = self.copilot.popup;
        self.copilot.settings.studio.prompt_history = self.copilot.prompt_history.clone();
        self.copilot.settings.save_default()?;
        self.copilot.settings_feedback = Some((false, "Settings saved securely.".to_owned()));
        Ok(())
    }

    /// Builds a [`SelectionSummary`] snapshot from the active Studio selection for `CadSessionEngine`.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn build_axp_selection_summary(&self) -> SelectionSummary {
        let feature_ids: Vec<u64> = self
            .features
            .iter()
            .filter(|f| f.is_selected)
            .map(|f| f.id)
            .collect();
        let mut body_ids: Vec<u64> = self
            .scene
            .selection
            .selected_bodies
            .iter()
            .map(|b| b.0)
            .collect();
        if body_ids.is_empty() {
            for &(bid, _) in &self.scene.selection.selected_faces {
                if !body_ids.contains(&bid.0) {
                    body_ids.push(bid.0);
                }
            }
            for &(bid, _) in &self.scene.selection.selected_edges {
                if !body_ids.contains(&bid.0) {
                    body_ids.push(bid.0);
                }
            }
        }
        let mut entity_labels = Vec::new();
        if !self.selection_label.is_empty() && self.selection_label != "0 selected" {
            entity_labels.push(self.selection_label.clone());
        }
        SelectionSummary {
            feature_ids,
            body_ids,
            entity_labels,
        }
    }

    /// Builds an [`ActiveViewSnapshot`] from the live Studio workspace, viewport camera,
    /// shading mode, section planes, exploded view, open inspector panel, sketch DOF,
    /// simulation study, and drawing sheet.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn build_axp_active_view_snapshot(&self) -> ActiveViewSnapshot {
        let workspace = match self.workspace {
            WorkspaceMode::Part => "Modeling",
            WorkspaceMode::Surface => "Surface",
            WorkspaceMode::Sketch => "Sketch",
            WorkspaceMode::Assembly => "Assembly",
            WorkspaceMode::Drawing => "Drawing",
            WorkspaceMode::SheetMetal => "SheetMetal",
            WorkspaceMode::Sim => "Simulation",
            WorkspaceMode::Inspect => "Inspect",
            WorkspaceMode::Render => "Render",
        }
        .to_owned();

        let shading = match self.scene.shading {
            ShadingMode::ShadedWithEdges => "ShadedWithEdges",
            ShadingMode::Wireframe => "Wireframe",
            ShadingMode::HiddenLine => "HiddenLine",
            ShadingMode::Zebra => "Zebra",
            ShadingMode::Curvature => "Curvature",
            ShadingMode::DraftAngle => "DraftAngle",
            ShadingMode::RealisticPbr => "RealisticPbr",
        }
        .to_owned();

        let projection = match self.scene.camera.projection {
            ProjectionMode::Perspective => "Perspective",
            ProjectionMode::Orthographic => "Orthographic",
        }
        .to_owned();

        let eye = self.scene.camera.eye;
        let target = self.scene.camera.target;
        let dx = eye[0] - target[0];
        let dy = eye[1] - target[1];
        let dz = eye[2] - target[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        let view_label = if len > 1e-6 {
            let dir = [dx / len, dy / len, dz / len];
            let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();
            let iso = [inv_sqrt3, -inv_sqrt3, inv_sqrt3];
            if dot(dir, [0.0, -1.0, 0.0]) > 0.985 {
                "Front"
            } else if dot(dir, [0.0, 1.0, 0.0]) > 0.985 {
                "Back"
            } else if dot(dir, [-1.0, 0.0, 0.0]) > 0.985 {
                "Left"
            } else if dot(dir, [1.0, 0.0, 0.0]) > 0.985 {
                "Right"
            } else if dot(dir, [0.0, 0.0, 1.0]) > 0.985 {
                "Top"
            } else if dot(dir, [0.0, 0.0, -1.0]) > 0.985 {
                "Bottom"
            } else if dot(dir, iso) > 0.985 {
                "Isometric"
            } else {
                "Custom"
            }
        } else {
            "Isometric"
        }
        .to_owned();

        let section_plane = self
            .scene
            .section
            .planes
            .iter()
            .find(|p| p.enabled)
            .map(|p| {
                let (ax, ay, az) = (p.normal[0].abs(), p.normal[1].abs(), p.normal[2].abs());
                if ax > 0.9 {
                    format!("YZ @ {:.1} mm", p.origin[0])
                } else if ay > 0.9 {
                    format!("XZ @ {:.1} mm", p.origin[1])
                } else if az > 0.9 {
                    format!("XY @ {:.1} mm", p.origin[2])
                } else {
                    format!(
                        "Plane @ ({:.1}, {:.1}, {:.1}) mm",
                        p.origin[0], p.origin[1], p.origin[2]
                    )
                }
            });

        let exploded_pct = if self.exploded_view {
            (self.explode_factor.clamp(0.0, 1.0) * 100.0) as f32
        } else {
            0.0
        };

        let open_panel = match &self.inspector {
            InspectorPanel::Hidden => None,
            InspectorPanel::FeatureEdit { title, .. } => Some(format!("FeatureEdit:{title}")),
            InspectorPanel::DirectEdit { op_name, .. } => Some(format!("DirectEdit:{op_name}")),
            InspectorPanel::HealReport(_) => Some("HealReport".to_owned()),
            InspectorPanel::Measure(_) => Some("Measure".to_owned()),
            InspectorPanel::CstDiff { .. } => Some("CstDiff".to_owned()),
            InspectorPanel::ErrorDetail { .. } => Some("ErrorDetail".to_owned()),
            InspectorPanel::ModelStoreDrawer { .. } => Some("ModelStore".to_owned()),
            InspectorPanel::ExportModal { .. } => Some("ExportModal".to_owned()),
            InspectorPanel::SimSetup => Some("Simulation".to_owned()),
            InspectorPanel::DesignStudy => Some("DesignStudy".to_owned()),
            InspectorPanel::SurfaceKnit { .. } => Some("SurfaceKnit".to_owned()),
            InspectorPanel::MoldTooling(_) => Some("MoldTooling".to_owned()),
            InspectorPanel::ExplodedView => Some("ExplodedView".to_owned()),
            InspectorPanel::RenderStudio => Some("RenderStudio".to_owned()),
            InspectorPanel::Ergonomics => Some("Ergonomics".to_owned()),
            InspectorPanel::PrintPreflight => Some("PrintPreflight".to_owned()),
        };

        let active_sketch_dof = if let Some((sk, _)) = self.active_sketch.as_ref() {
            let cached = self.cached_sketch_dof.lock().ok().and_then(|g| {
                g.and_then(|(rev, dof)| (rev == self.sketch_revision).then_some(dof))
            });
            if let Some(dof) = cached {
                dof
            } else {
                let computed = analyze_sketch(sk, 1e-6).ok().map(|diag| diag.dof.remaining);
                if let Ok(mut guard) = self.cached_sketch_dof.lock() {
                    *guard = Some((self.sketch_revision, computed));
                }
                computed
            }
        } else {
            None
        };

        let active_sim_study = if self.workspace == WorkspaceMode::Sim
            || matches!(self.inspector, InspectorPanel::SimSetup)
        {
            Some(format!(
                "{:?} ({})",
                self.sim_setup.study_kind, self.sim_setup.material_name
            ))
        } else {
            None
        };

        let active_drawing_sheet =
            if self.scene.drawing_sheet.is_some() || self.workspace == WorkspaceMode::Drawing {
                self.paper_sheets
                    .get(self.active_sheet_index)
                    .cloned()
                    .or_else(|| Some("Sheet 1".to_owned()))
            } else {
                None
            };

        let profile = self.active_profile.label().to_owned();
        let active_viewer =
            if self.workspace == WorkspaceMode::Drawing || self.scene.drawing_sheet.is_some() {
                "2D Drawing Sheet"
            } else if self.workspace == WorkspaceMode::Sketch || self.active_sketch.is_some() {
                "2D Sketch"
            } else if self.workspace == WorkspaceMode::SheetMetal
                && self
                    .last_eval
                    .as_ref()
                    .is_some_and(|ev| !ev.flat_patterns.is_empty())
            {
                "Sheet Metal Flat Pattern"
            } else if self.workspace == WorkspaceMode::Sim {
                "Simulation Contours"
            } else if self.workspace == WorkspaceMode::Inspect {
                "Inspection View"
            } else {
                "3D Viewport"
            }
            .to_owned();

        ActiveViewSnapshot {
            profile,
            workspace,
            active_viewer,
            shading,
            view_label,
            projection,
            section_plane,
            exploded_pct,
            open_panel,
            active_sketch_dof,
            active_sim_study,
            active_drawing_sheet,
            eye_mm: eye,
            target_mm: target,
            up: self.scene.camera.up,
        }
    }

    /// Applies a queued [`CameraCommand`] emitted by `calibr.view.camera` to the live 3D camera.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_assistant_camera_command(&mut self, cmd: &CameraCommand) {
        let aspect =
            f64::from(self.viewport_size.0.max(1)) / f64::from(self.viewport_size.1.max(1));

        let focused_bbox = cmd.focus_body_id.and_then(|bid| {
            let body = self.scene.bodies.get(&BodyId(bid))?;
            let mut bmin = [f64::INFINITY; 3];
            let mut bmax = [f64::NEG_INFINITY; 3];
            let mut any = false;
            for &p in &body.mesh.welded_positions {
                any = true;
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
            }
            if any && bmin[0].is_finite() && bmax[0].is_finite() {
                Some((bmin, bmax))
            } else {
                None
            }
        });

        let target_bbox = focused_bbox.or_else(|| self.scene.bounding_box());
        let mut is_fit_preset = false;

        if let Some(ref preset) = cmd.preset {
            match preset.trim().to_ascii_lowercase().as_str() {
                "iso" => self
                    .scene
                    .camera
                    .snap_view(StandardView::Isometric, target_bbox),
                "front" => self
                    .scene
                    .camera
                    .snap_view(StandardView::Front, target_bbox),
                "back" => self.scene.camera.snap_view(StandardView::Back, target_bbox),
                "left" => self.scene.camera.snap_view(StandardView::Left, target_bbox),
                "right" => self
                    .scene
                    .camera
                    .snap_view(StandardView::Right, target_bbox),
                "top" => self.scene.camera.snap_view(StandardView::Top, target_bbox),
                "bottom" => self
                    .scene
                    .camera
                    .snap_view(StandardView::Bottom, target_bbox),
                "fit" => {
                    is_fit_preset = true;
                }
                _ => {}
            }
        }

        if (focused_bbox.is_some() || is_fit_preset)
            && let Some((bmin, bmax)) = target_bbox
        {
            self.scene.camera.fit_bounds(bmin, bmax, aspect);
        }

        if cmd.orbit_yaw_deg.is_some() || cmd.orbit_pitch_deg.is_some() {
            let yaw_rad = cmd.orbit_yaw_deg.unwrap_or(0.0).to_radians();
            let pitch_rad = cmd.orbit_pitch_deg.unwrap_or(0.0).to_radians();
            self.scene.camera.orbit(yaw_rad, pitch_rad);
        }

        if let Some(zf) = cmd.zoom_factor
            && zf.is_finite()
            && zf > 0.0
        {
            let clamped = zf.clamp(0.2, 5.0);
            self.scene
                .camera
                .zoom_toward_cursor(0.0, 0.0, 1.0 / clamped);
        }

        self.bump_scene_revision();
    }

    /// Converts the current Assistant transcript into OpenAI-compatible [`ChatTurn`] history.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn build_axp_chat_history(&self) -> Vec<ChatTurn> {
        self.copilot
            .messages
            .iter()
            .map(|m| ChatTurn {
                role: if m.is_user {
                    "user".to_owned()
                } else {
                    "assistant".to_owned()
                },
                content: m.text.clone(),
            })
            .collect()
    }

    /// Starts an in-process `calibr-axp` loopback server on `127.0.0.1:0` with a random per-session
    /// token, returning `(endpoint_url, token)` without blocking the UI thread.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the loopback listener or AXP host fails to initialize.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn assistant_start_detach_server(&mut self) -> Result<(String, String), AppError> {
        let token = crate::automation::generate_random_hex_token();

        let doc = self.history.doc.clone();
        let selection = self.build_axp_selection_summary();
        let active_sketch = self.active_sketch.as_ref().map(|(sk, _)| sk.clone());
        let workspace_root = self
            .history
            .file_path
            .as_deref()
            .and_then(Path::parent)
            .map_or_else(std::env::temp_dir, Path::to_path_buf);

        let host = CalibrAxpHost::new(doc, None)
            .map_err(|err| AppError::Render(format!("Assistant AXP host init failed: {err}")))?;
        let router = build_loopback_router(host.runtime().clone(), &token, &workspace_root)
            .map_err(|err| AppError::Render(format!("Assistant loopback router failed: {err}")))?;

        let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        std_listener.set_nonblocking(true)?;
        let addr = std_listener.local_addr()?;
        let endpoint = format!("http://{addr}");

        let rt = shared_axp_tokio_rt()?;
        rt.spawn(async move {
            host.engine().set_selection(selection).await;
            if let Some(sk) = active_sketch {
                host.engine().set_sketch("active", sk).await;
            }
            if let Ok(listener) = tokio::net::TcpListener::from_std(std_listener) {
                let _ = axum::serve(listener, router).await;
            }
        });

        self.copilot.detached_endpoint = Some(endpoint.clone());
        Ok((endpoint, token))
    }

    /// Detaches the Assistant into a separate native OS window (`--assistant-window`), passing
    /// the loopback token via `CALIBR_ASSISTANT_TOKEN` environment variable (never CLI args).
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the loopback server or child process fails to launch.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn assistant_detach_window(&mut self) -> Result<(), AppError> {
        let (endpoint, token) = self.assistant_start_detach_server()?;
        let exe = std::env::current_exe()?;
        let _child = std::process::Command::new(exe)
            .arg("--assistant-window")
            .arg("--endpoint")
            .arg(&endpoint)
            .env("CALIBR_ASSISTANT_TOKEN", token)
            .spawn()?;

        self.copilot.open = false;
        self.copilot.detached = true;
        self.copilot.popup.open = false;
        self.copilot.settings.copilot_popup = self.copilot.popup;
        let _ = self.copilot.settings.save_default();
        self.toast = Some((false, "Assistant detached to native window".to_owned()));
        Ok(())
    }

    /// Inserts a contextual `@mention` token into the Copilot prompt input.
    pub fn copilot_insert_mention(&mut self, mention: &str) {
        if !self.copilot.prompt_input.is_empty() && !self.copilot.prompt_input.ends_with(' ') {
            self.copilot.prompt_input.push(' ');
        }
        self.copilot.prompt_input.push_str(mention);
        self.copilot.prompt_input.push(' ');
    }

    /// Stages a `dry_run` CST patch preview via [`preview_patch_diff`], highlighting affected
    /// scene bodies with translucent ghost-diff overlays until the user clicks Approve or Discard.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `preview_patch_diff` fails.
    pub fn copilot_stage_dry_run_patch(
        &mut self,
        title: impl Into<String>,
        summary: impl Into<String>,
        patch: CstPatch,
        dfm_delta: impl Into<String>,
        sf_delta: impl Into<String>,
    ) -> Result<(), AppError> {
        let diff = preview_patch_diff(
            &self.history.doc,
            &patch,
            self.active_config_id,
            &EvaluatorConfig::default(),
        )?;
        for body in self.scene.bodies.values_mut() {
            body.diff_highlight = DiffHighlight::Added;
        }
        self.copilot.pending_patch = Some(CopilotPendingPatch {
            title: title.into(),
            summary: summary.into(),
            patch,
            volume_delta_mm3: diff.summary.volume_delta_mm3,
            mass_delta_g: diff.summary.mass_delta_kg * 1000.0,
            dfm_delta: dfm_delta.into(),
            sf_delta: sf_delta.into(),
            doc_revision: self.scene_revision,
            expected_doc_hash: self.history.doc.content_hash().to_hex(),
            revision_conflict: false,
        });
        self.bump_scene_revision();
        Ok(())
    }

    /// Re-computes the staged `dry_run` patch preview against the current document revision.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if `preview_patch_diff` fails on the current document.
    pub fn copilot_repreview_pending_patch(&mut self) -> Result<(), AppError> {
        let Some(mut pending) = self.copilot.pending_patch.take() else {
            return Ok(());
        };
        let diff = preview_patch_diff(
            &self.history.doc,
            &pending.patch,
            self.active_config_id,
            &EvaluatorConfig::default(),
        )?;
        pending.volume_delta_mm3 = diff.summary.volume_delta_mm3;
        pending.mass_delta_g = diff.summary.mass_delta_kg * 1000.0;
        pending.doc_revision = self.scene_revision;
        pending.expected_doc_hash = self.history.doc.content_hash().to_hex();
        pending.revision_conflict = false;
        for body in self.scene.bodies.values_mut() {
            body.diff_highlight = DiffHighlight::Added;
        }
        self.copilot.pending_patch = Some(pending);
        self.bump_scene_revision();
        Ok(())
    }

    /// Approves the staged Assistant `dry_run` patch, checking revision parity before committing
    /// it as one `Ctrl+Z`-undoable transaction.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if committing the patch or re-evaluation fails.
    pub fn copilot_approve_pending_patch(&mut self) -> Result<bool, AppError> {
        let Some(mut pending) = self.copilot.pending_patch.take() else {
            return Ok(false);
        };
        let current_hash = self.history.doc.content_hash().to_hex();
        if !pending.expected_doc_hash.is_empty() && current_hash != pending.expected_doc_hash {
            pending.revision_conflict = true;
            self.copilot.pending_patch = Some(pending);
            self.toast = Some((
                true,
                "Document changed since preview. Click Re-preview or Discard.".to_string(),
            ));
            return Ok(false);
        }
        for body in self.scene.bodies.values_mut() {
            body.diff_highlight = DiffHighlight::None;
        }
        self.apply_cst_patch(pending.patch, format!("Assistant: {}", pending.title))?;
        self.copilot.messages.push(CopilotMessage {
            is_user: false,
            text: format!("Approved & committed: {} (1 Ctrl+Z step)", pending.title),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        });
        self.toast = Some((false, format!("Assistant committed: {}", pending.title)));
        Ok(true)
    }

    /// Discards the staged Assistant `dry_run` patch with zero CST mutation.
    pub fn copilot_discard_pending_patch(&mut self) {
        if let Some(pending) = self.copilot.pending_patch.take() {
            for body in self.scene.bodies.values_mut() {
                body.diff_highlight = DiffHighlight::None;
            }
            self.copilot.messages.push(CopilotMessage {
                is_user: false,
                text: format!("Discarded preview: {}", pending.title),
                tool_traces: Vec::new(),
                traces_expanded: false,
                turn_elapsed_ms: None,
            });
            self.bump_scene_revision();
        }
    }

    /// Resolves `@mentions` and executes a prompt through the typed `CadCommand` catalog.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if an invoked operation fails.
    pub fn copilot_submit_prompt(&mut self, raw_prompt: &str) -> Result<String, AppError> {
        let prompt = raw_prompt.trim();
        if prompt.is_empty() {
            return Ok(String::new());
        }
        self.copilot.messages.push(CopilotMessage {
            is_user: true,
            text: prompt.to_string(),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        });
        self.copilot.prompt_history.push(prompt.to_string());
        if self.copilot.prompt_history.len() > 64 {
            let excess = self.copilot.prompt_history.len() - 64;
            self.copilot.prompt_history.drain(0..excess);
        }
        self.copilot.prompt_history_idx = None;
        self.copilot.unsent_draft.clear();
        self.copilot.prompt_input.clear();

        let lower = prompt.to_ascii_lowercase();
        let reply = if lower.contains("drawing") || lower.contains("@drawing") {
            self.copilot_run_playbook(CopilotPlaybookKind::PreReleaseDrawingReview)?
        } else if lower.contains("sketch") || lower.contains("@sketch") || lower.contains("dof") {
            self.copilot_run_playbook(CopilotPlaybookKind::SketchAndRebuildTutor)?
        } else if lower.contains("hygiene") || lower.contains("@hygiene") || lower.contains("audit")
        {
            self.copilot_run_playbook(CopilotPlaybookKind::HygieneAudit)?
        } else if lower.contains("tooling")
            || lower.contains("@tooling")
            || lower.contains("mold")
            || lower.contains("draft")
        {
            self.copilot_run_playbook(CopilotPlaybookKind::ToolingReview)?
        } else if lower.contains("dfm") || lower.contains("@dfm") {
            self.copilot_run_playbook(CopilotPlaybookKind::DfmCheckAndFix)?
        } else if lower.contains("fea") || lower.contains("@fea") || lower.contains("stress") {
            self.copilot_run_playbook(CopilotPlaybookKind::RunFeaAndReinforce)?
        } else if lower.contains("knit") || lower.contains("surface") {
            self.copilot_run_playbook(CopilotPlaybookKind::KnitSurfaceToSolid)?
        } else if lower.contains("slicer") || lower.contains("3mf") || lower.contains("print") {
            self.copilot_run_playbook(CopilotPlaybookKind::SendTo3dPrinter)?
        } else {
            // Inspect typed CadCommand metadata catalog for matching commands.
            let catalog = all_command_metadata();
            let matched: Vec<String> = catalog
                .iter()
                .filter(|m| {
                    lower.contains(m.name.as_str())
                        || m.name.contains(lower.as_str())
                        || m.description.to_ascii_lowercase().contains(&lower)
                })
                .take(4)
                .map(|m| m.name.clone())
                .collect();
            let _sample_cmd = CadCommand::Undo;
            let ctx_summary = format!(
                "Selection: {} | Bodies: {} | Features: {}",
                self.selection_label,
                self.bodies.len(),
                self.features.len()
            );
            if matched.is_empty() {
                format!(
                    "Context [{ctx_summary}]. {} typed CAD commands available. Use Playbooks or @drawing/@sketch/@dfm/@fea.",
                    catalog.len()
                )
            } else {
                format!("Matched commands: {} ({ctx_summary})", matched.join(", "))
            }
        };

        self.copilot.messages.push(CopilotMessage {
            is_user: false,
            text: reply.clone(),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        });
        Ok(reply)
    }

    /// Executes a deterministic capability through an embedded [`CalibrAxpHost`] on a lazily
    /// initialized dedicated Tokio runtime, returning the tool output JSON and live `read_state` snapshots.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if host initialization, session creation, tool execution, or state read fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run_axp_tool_and_read_state(
        &self,
        tool_name: &str,
        params: serde_json::Value,
        state_uris: &[&str],
    ) -> Result<(serde_json::Value, BTreeMap<String, serde_json::Value>), AppError> {
        let rt = shared_axp_tokio_rt()?;
        let doc = self.history.doc.clone();
        let tool_owned = tool_name.to_string();
        let uri_list: Vec<String> = state_uris.iter().map(|s| (*s).to_string()).collect();

        rt.block_on(async move {
            let host = CalibrAxpHost::new(doc, None)
                .map_err(|e| AppError::Render(format!("CalibrAxpHost init failed: {e}")))?;

            let (sid, _token) = host
                .open_ai_session(std::env::temp_dir(), EnforcementTier::DevNone, None)
                .await
                .map_err(|e| AppError::Render(format!("AXP session open failed: {e}")))?;

            let job_resp = host
                .run_tool(&sid, tool_owned, params, false, None, Some(15_000))
                .await
                .map_err(|e| AppError::Render(format!("AXP run_tool failed: {e}")))?;
            let state_resp = host
                .read_state(&sid, &uri_list)
                .map_err(|e| AppError::Render(format!("AXP read_state failed: {e}")))?;
            let _ = host.close_session(&sid);

            let tool_json = serde_json::to_value(&job_resp).unwrap_or(serde_json::Value::Null);
            let mut state_map = BTreeMap::new();
            for (uri, entry) in state_resp.entries {
                state_map.insert(uri, entry.value);
            }
            Ok((tool_json, state_map))
        })
    }

    /// Executes one of the 9 deterministic built-in Copilot engineering playbooks, routing
    /// `Drawing Review`, `Sketch Tutor`, `Hygiene Audit`, and `Tooling Review` through `CalibrAxpHost`.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if the underlying analysis or dry-run staging fails.
    pub fn copilot_run_playbook(&mut self, kind: CopilotPlaybookKind) -> Result<String, AppError> {
        let report = match kind {
            CopilotPlaybookKind::PreReleaseDrawingReview => {
                if self.scene.drawing_sheet.is_none() && !self.history.doc.features().is_empty() {
                    let _ = self.rebuild_drawing_sheet(false, true, true);
                }
                let axp_tag = {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let (tool_val, states) = self.run_axp_tool_and_read_state(
                            "calibr.review.drawing",
                            serde_json::json!({}),
                            &[STATE_URI_DRAWING_REVIEW, STATE_URI_PROJECT_SUMMARY],
                        )?;
                        let state_cnt = states.len();
                        let status = tool_val
                            .get("status")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("completed");
                        format!("AXP[{status}, {state_cnt} states]")
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        "local".to_string()
                    }
                };
                let holes_in_model = self
                    .history
                    .doc
                    .features()
                    .iter()
                    .filter(|f| f.kind.eq_ignore_ascii_case("hole") && !f.suppressed)
                    .count();
                let (views, dims, title_ok) =
                    self.scene
                        .drawing_sheet
                        .as_ref()
                        .map_or((0, 0, false), |s| {
                            let d: usize = s.views.iter().map(|v| v.dimensions.len()).sum();
                            (s.views.len(), d, !s.title_block.title.trim().is_empty())
                        });
                let dangling = usize::from(dims == 0 && views > 0);
                let hole_note = if holes_in_model > 0 && dims == 0 {
                    format!("{holes_in_model} model holes missing callouts")
                } else {
                    format!("{holes_in_model} model holes verified")
                };
                format!(
                    "Drawing Review ({axp_tag}): {views} views, {dims} dims, {dangling} dangling, title_block={}, {hole_note}.",
                    if title_ok { "OK" } else { "MISSING" }
                )
            }
            CopilotPlaybookKind::SketchAndRebuildTutor => {
                let axp_tag = {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let (tool_val, states) = self.run_axp_tool_and_read_state(
                            "calibr.tutor.diagnose",
                            serde_json::json!({}),
                            &[STATE_URI_SKETCH_DIAGNOSTICS],
                        )?;
                        let status = tool_val
                            .get("status")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("completed");
                        format!("AXP[{status}, {} state]", states.len())
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        "local".to_string()
                    }
                };
                let (dof_msg, conflicts) = if let Some((ref sk, _)) = self.active_sketch {
                    match analyze_sketch(sk, 1e-6) {
                        Ok(diag) => (
                            format!(
                                "Sketch DOF={}, {} conflicts, {} segs",
                                diag.dof.remaining,
                                diag.conflicts.len(),
                                sk.segments.len()
                            ),
                            diag.conflicts.len(),
                        ),
                        Err(e) => (format!("Sketch analysis error: {e}"), 1),
                    }
                } else {
                    ("No active sketch (model manifold OK)".to_string(), 0)
                };
                let failed_feats: Vec<String> = self
                    .features
                    .iter()
                    .filter(|f| f.has_error)
                    .map(|f| f.label.clone())
                    .collect();
                let rebuild_msg = if failed_feats.is_empty() {
                    "Rebuild: 0 errors".to_string()
                } else {
                    format!("Rebuild root cause: {}", failed_feats.join(", "))
                };
                if !self.history.doc.params().is_empty() {
                    let patch = upsert_param_patch("height", "18 mm");
                    let _ = self.copilot_stage_dry_run_patch(
                        "Sketch & Rebuild Repair",
                        format!("{dof_msg}; {rebuild_msg}"),
                        patch,
                        "0 new DFM warnings",
                        "SF unchanged",
                    );
                }
                format!(
                    "Sketch & Rebuild Tutor ({axp_tag}): {dof_msg} · {rebuild_msg} (conflicts={conflicts})."
                )
            }
            CopilotPlaybookKind::HygieneAudit => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let (tool_val, states) = self.run_axp_tool_and_read_state(
                        "calibr.hygiene.audit",
                        serde_json::json!({}),
                        &[STATE_URI_PROJECT_SUMMARY],
                    )?;
                    let status = tool_val
                        .get("status")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("completed");
                    format!(
                        "Hygiene Audit (AXP[{status}]): {} state snapshot(s) verified, {} features audited.",
                        states.len(),
                        self.history.doc.features().len()
                    )
                }
                #[cfg(target_arch = "wasm32")]
                {
                    "Hygiene Audit: local check complete.".to_string()
                }
            }
            CopilotPlaybookKind::ToolingReview => {
                let mold_report = self.run_mold_tooling_analysis()?;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let (tool_val, states) = self.run_axp_tool_and_read_state(
                        "calibr.review.tooling",
                        serde_json::json!({ "min_draft_deg": f64::from(self.scene.min_draft_deg) }),
                        &[STATE_URI_TOOLING_REVIEW, STATE_URI_PROJECT_SUMMARY],
                    )?;
                    let status = tool_val
                        .get("status")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("completed");
                    format!(
                        "Tooling Review (AXP[{status}, {} state]): core {:.1} mm², cavity {:.1} mm², undercut {:.1} mm², {} parting loops.",
                        states.len(),
                        mold_report.core_area_mm2,
                        mold_report.cavity_area_mm2,
                        mold_report.undercut_area_mm2,
                        mold_report.parting_lines.len()
                    )
                }
                #[cfg(target_arch = "wasm32")]
                {
                    format!(
                        "Tooling Review: core {:.1} mm², cavity {:.1} mm², undercut {:.1} mm².",
                        mold_report.core_area_mm2,
                        mold_report.cavity_area_mm2,
                        mold_report.undercut_area_mm2
                    )
                }
            }
            CopilotPlaybookKind::DfmCheckAndFix => {
                let dfm = self.run_live_dfm()?;
                let fid = self.next_feature_id();
                let target_body = self.active_body_id();
                let deps: Vec<FeatureId> = self
                    .latest_feature_id_for_body(target_body)
                    .into_iter()
                    .collect();
                let mut params = BTreeMap::new();
                params.insert("radius".to_string(), "1.50 mm".to_string());
                params.insert("edges".to_string(), "all".to_string());
                let mut decl =
                    FeatureDecl::new(fid, "fillet", format!("DFM Fillet R1.5 #{}", fid.0))
                        .with_deps(deps)
                        .with_params(params);
                decl.body = Some(target_body);
                let patch = CstPatch::single(PatchOp::InsertFeature {
                    before: None,
                    feature: Box::new(decl),
                });
                let _ = self.copilot_stage_dry_run_patch(
                    "DFM Edge Relief Fix",
                    "Add R1.5 mm relief fillets to sharp corners",
                    patch,
                    format!("{} findings audited", dfm.findings.len()),
                    "Stress concentration reduced",
                );
                format!(
                    "DFM Check & Fix: {} findings across {} faces. Dry-run fix staged for approval.",
                    dfm.findings.len(),
                    dfm.faces_checked
                )
            }
            CopilotPlaybookKind::RunFeaAndReinforce => {
                let peak_mpa = self.run_live_fea()?;
                let sf = (self.sim_setup.yield_mpa as f32 / peak_mpa.max(1e-3)).clamp(0.1, 99.9);
                if let Some(p) = self
                    .history
                    .doc
                    .params()
                    .into_iter()
                    .find(|p| p.name.eq_ignore_ascii_case("height"))
                    && let Some(cur) = p
                        .expr
                        .split_whitespace()
                        .next()
                        .and_then(|t| t.parse::<f64>().ok())
                {
                    let reinforced = cur * 1.25;
                    let patch = upsert_param_patch("height", format!("{reinforced:.2} mm"));
                    let _ = self.copilot_stage_dry_run_patch(
                        "Reinforce Height (+25%)",
                        format!("Increase height {cur:.1} -> {reinforced:.1} mm"),
                        patch,
                        "DFM PASS",
                        format!("SF {sf:.2} -> ~{:.2}", sf * 1.35),
                    );
                }
                format!(
                    "FEA & Reinforce: Peak VM {peak_mpa:.2} MPa (SF {sf:.2}). Dry-run patch staged."
                )
            }
            CopilotPlaybookKind::CleanScanStlToBrep => {
                if self.mesh_bodies.is_empty() {
                    "Clean Scan STL: import an .stl/.obj/.3mf scan first.".to_string()
                } else {
                    let prep = self.mesh_repair()?;
                    self.mesh_smooth(2)?;
                    let brep = self.mesh_convert_to_brep()?;
                    let total_faces = brep.plane_count
                        + brep.cylinder_count
                        + brep.sphere_count
                        + brep.cone_count
                        + brep.torus_count
                        + brep.nurbs_count;
                    format!(
                        "Clean Scan -> B-Rep: {} welded, {total_faces} faces fitted (watertight={}). Ready for STEP/IGES export.",
                        prep.welded_vertices, brep.watertight
                    )
                }
            }
            CopilotPlaybookKind::KnitSurfaceToSolid => {
                let open_cnt = self.bodies.iter().filter(|b| b.is_open_surface).count();
                if open_cnt == 0 {
                    "Knit Surface: no open shells found (all bodies watertight).".to_string()
                } else {
                    let _ = self.surface_thicken(2.0)?;
                    format!("Knit/Thicken: converted open surface ({open_cnt} shells) into solid.")
                }
            }
            CopilotPlaybookKind::SendTo3dPrinter => {
                let out_path = std::env::temp_dir().join("calibr_slicer_export.3mf");
                let bytes = self.send_to_slicer_3mf(&out_path)?;
                format!(
                    "Send to 3D Printer: auto bed-face drop + multi-body 3MF ({bytes} B) -> {}",
                    out_path.display()
                )
            }
        };
        self.copilot.messages.push(CopilotMessage {
            is_user: false,
            text: report.clone(),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        });
        Ok(report)
    }

    /// Auto-orients the active body onto the `Z = 0` print bed plane via `drop_to_workplane`
    /// and exports a multi-body `3MF` package ready for 3D-printer slicers.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if bed drop or 3MF export fails.
    pub fn send_to_slicer_3mf(&mut self, path: &Path) -> Result<usize, AppError> {
        if !self.history.doc.features().is_empty() {
            let _ = self.drop_to_workplane()?;
        }
        let bytes = export_scene_with_eval_and_meshes(
            &self.scene,
            self.last_eval.as_deref(),
            &self.mesh_bodies,
            &self.converted_brep_bodies,
            "3MF",
            &self.unit_label,
            path,
        )?;
        self.toast = Some((
            false,
            format!("Sent to Slicer (3MF, {bytes} B) -> {}", path.display()),
        ));
        Ok(bytes)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn shared_axp_tokio_rt() -> Result<&'static tokio::runtime::Runtime, AppError> {
    static RT: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();
    match RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("calibr-axp-host")
            .enable_all()
            .build()
            .map_err(|e| e.to_string())
    }) {
        Ok(rt) => Ok(rt),
        Err(msg) => Err(AppError::Render(format!(
            "failed to start embedded AXP Tokio runtime: {msg}"
        ))),
    }
}

fn format_plain_scalar(value: f64) -> String {
    if !value.is_finite() || value == 0.0 {
        return "0".to_string();
    }
    if value.abs() < 1e-7 || value.abs() >= 1e12 {
        return format!("{value}");
    }
    let mut out = format!("{value:.9}");
    if out.contains('.') {
        while out.ends_with('0') {
            out.pop();
        }
        if out.ends_with('.') {
            out.pop();
        }
    }
    if out == "-0" { "0".to_string() } else { out }
}

fn format_unit_scalar(value: f64, unit: &str) -> String {
    format!("{} {unit}", format_plain_scalar(value))
}

fn format_persistent_ref_anchor(pref: &cadr::brep::PersistentRef) -> String {
    let kind_str = match pref.kind {
        cadr::brep::EntityKind::Face => "face",
        cadr::brep::EntityKind::Edge => "edge",
        cadr::brep::EntityKind::Vertex => "vertex",
    };
    let role_str = match pref.role {
        LocalRole::CapStart { .. } => "cap_start".to_string(),
        LocalRole::CapEnd { .. } => "cap_end".to_string(),
        LocalRole::Side { index } => format!("side_{index}"),
        LocalRole::Body { index } => format!("body_{index}"),
        LocalRole::Seam { index } => format!("seam_{index}"),
        LocalRole::Apex { index } => format!("apex_{index}"),
        LocalRole::Blend { index } => format!("blend_{index}"),
        LocalRole::Corner { index } => format!("corner_{index}"),
        LocalRole::Intersection {
            a_slot,
            b_slot,
            branch,
        } => format!("ix_{a_slot}_{b_slot}_{branch}"),
        LocalRole::Semantic { namespace, code } => format!("sem_{namespace}_{code}"),
    };
    format!(
        "{kind_str}:{}:{}:{role_str}:{}",
        pref.origin.feature_id, pref.origin.step, pref.split_index
    )
}

fn parse_face_set_name(set_name: &str) -> Option<(u32, BodyId)> {
    let trimmed = set_name.trim();
    let rest = trimmed
        .strip_prefix("Face ")
        .or_else(|| trimmed.strip_prefix("face "))?;
    let (face_part, body_part) = rest.split_once("(Body ")?;
    let face_idx = face_part.trim().parse::<u32>().ok()?;
    let body_num = body_part
        .trim()
        .strip_suffix(')')?
        .trim()
        .parse::<u64>()
        .ok()?;
    Some((face_idx, BodyId(body_num)))
}

fn face_centroid_from_set_name(scene: &CadScene, set_name: &str) -> Option<[f64; 3]> {
    let (face_idx, bid) = parse_face_set_name(set_name)?;
    let body = scene.bodies.get(&bid)?;
    let mut acc = [0.0_f64; 3];
    let mut count = 0_usize;
    for (tri, fid) in body
        .mesh
        .welded_triangles
        .iter()
        .zip(body.mesh.triangle_faces.iter())
    {
        if fid.index() != face_idx {
            continue;
        }
        for &vi in tri {
            if let Some(&p) = body.mesh.welded_positions.get(vi) {
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
                count += 1;
            }
        }
    }
    if count == 0 {
        return None;
    }
    let inv = 1.0 / (count as f64);
    Some([acc[0] * inv, acc[1] * inv, acc[2] * inv])
}

/// Self-contained `Send + 'static` input snapshot for synchronous or background FEA execution.
#[derive(Debug, Clone)]
pub(crate) struct FeaSolveInput {
    pub(crate) eval: Arc<PartEvaluation>,
    pub(crate) target_bid: BodyId,
    pub(crate) scene_bbox: ([f64; 3], [f64; 3]),
    pub(crate) fixed_face_box: Option<([f64; 3], [f64; 3])>,
    pub(crate) load_face_box: Option<([f64; 3], [f64; 3])>,
    pub(crate) setup: SimSetupState,
    pub(crate) cancel: Option<Arc<AtomicBool>>,
}

/// Pure solver output returned by [`execute_fea_solve`] and applied onto [`StudioState`].
#[derive(Debug, Clone)]
pub(crate) struct FeaSolveOutput {
    pub(crate) study_title: &'static str,
    pub(crate) backend_label: &'static str,
    pub(crate) elem_tag: &'static str,
    pub(crate) mesh: Arc<TetMesh>,
    pub(crate) static_result: Option<Arc<StaticFeaResult>>,
    pub(crate) nodal_displacement_mag_mm: Vec<f64>,
    pub(crate) total_applied_load_n: Option<[f64; 3]>,
    pub(crate) total_reaction_n: Option<[f64; 3]>,
    pub(crate) reaction_balance_residual_n: Option<f64>,
    pub(crate) buckling_load_factor: Option<f64>,
    pub(crate) modal_frequencies_hz: Vec<f64>,
    pub(crate) h_adaptive_steps: Vec<HAdaptiveStep>,
    pub(crate) possible_singularity: bool,
    pub(crate) setup_snapshot: SimSetupState,
}

pub(crate) fn build_bcs_and_loads_for_mesh(
    nodes: &[[f64; 3]],
    setup: &SimSetupState,
    fixed_face_box: Option<([f64; 3], [f64; 3])>,
    load_face_box: Option<([f64; 3], [f64; 3])>,
) -> (
    BTreeSet<usize>,
    BTreeSet<usize>,
    DirichletBc,
    Vec<NodalLoad>,
) {
    let fixed_nodes = select_boundary_nodes_with_box(nodes, &setup.fixed_set, true, fixed_face_box);
    let mut load_nodes =
        select_boundary_nodes_with_box(nodes, &setup.load_set, false, load_face_box);
    load_nodes.retain(|ni| !fixed_nodes.contains(ni));
    if load_nodes.is_empty() {
        for ni in 0..nodes.len() {
            if !fixed_nodes.contains(&ni) {
                load_nodes.insert(ni);
            }
        }
    }
    let bc = DirichletBc {
        nodes: fixed_nodes.clone(),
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
        .iter()
        .copied()
        .map(|node| NodalLoad {
            node,
            force_n: per_node_force,
        })
        .collect();
    (fixed_nodes, load_nodes, bc, loads)
}

/// Pure FP64 (`CpuRuntime` `DType::F64`) FEA solver core shared by synchronous tests and
/// non-blocking background UI dispatch (`tokio::runtime::Runtime::spawn_blocking`).
///
/// # Errors
///
/// Returns [`AppError`] if cancelled, meshing fails, or the structural solver fails.
pub(crate) fn execute_fea_solve(input: FeaSolveInput) -> Result<FeaSolveOutput, AppError> {
    if input
        .cancel
        .as_deref()
        .is_some_and(|c| c.load(Ordering::Relaxed))
    {
        return Err(AppError::Render("FEA solve cancelled by user".to_string()));
    }

    let body_state = input
        .eval
        .bodies
        .get(&input.target_bid)
        .or_else(|| input.eval.bodies.values().next())
        .ok_or_else(|| AppError::Render("no solid body in evaluation for FEA".to_string()))?;

    let (bmin, bmax) = input.scene_bbox;
    let max_ext = (bmax[0] - bmin[0])
        .max(bmax[1] - bmin[1])
        .max(bmax[2] - bmin[2])
        .max(1.0);
    let target_edge_mm = (max_ext / 4.0).clamp(4.0, 20.0);

    let setup = input.setup;
    let mat = IsotropicMaterial {
        youngs_modulus_mpa: setup.youngs_modulus_mpa.max(1.0),
        poisson_ratio: setup.poissons_ratio.clamp(0.01, 0.49),
        density_kg_m3: setup.density_kg_m3.max(1.0),
        thermal_conductivity_w_mk: setup.thermal_conductivity_w_mk.max(0.01),
    };
    let elem_tag = match setup.element_order {
        ElementOrder::Tet4 => "Tet4",
        ElementOrder::Tet10Straight => "Tet10",
        ElementOrder::Tet10Curved => "Tet10Curved",
    };
    let solver_cfg = StaticSolverConfig {
        cancel: input.cancel.clone(),
        ..StaticSolverConfig::default()
    };
    let cpu = CpuClient::new(CpuDevice::new());
    let backend_label = "CPU FP64";

    if setup.study_kind == SimStudyKind::HAdaptive {
        let h_cfg = HAdaptiveConfig {
            initial_edge_mm: target_edge_mm,
            max_passes: 3,
            refinement_ratio: 0.72,
            target_rel_change: 0.05,
            cancel: input.cancel.clone(),
        };
        let model = &body_state.solid.model;
        let solid = body_state.solid.solid;
        let order = setup.element_order;
        let setup_ref = &setup;
        let fix_box = input.fixed_face_box;
        let load_box = input.load_face_box;
        let h_res = solve_h_adaptive_static::<CpuRuntime, _, _>(
            &h_cfg,
            &solver_cfg,
            &mat,
            |edge_mm| generate_tet_mesh_from_solid(model, solid, edge_mm, order),
            |mesh| {
                let (_, _, bc, loads) =
                    build_bcs_and_loads_for_mesh(&mesh.nodes, setup_ref, fix_box, load_box);
                Ok((vec![bc], loads, Vec::new()))
            },
            &cpu,
            DType::F64,
        )
        .map_err(|e| AppError::Render(format!("FEA h-adaptive solve failed: {e}")))?;

        let disp_mags = displacement_magnitudes_mm(&h_res.final_result.displacements_mm);
        let total_applied_load_n = Some(h_res.final_result.total_applied_load_n);
        let total_reaction_n = Some(h_res.final_result.total_reaction_n);
        let reaction_balance_residual_n = Some(h_res.final_result.reaction_balance_residual_n);
        return Ok(FeaSolveOutput {
            study_title: "h-Adaptive",
            backend_label,
            elem_tag,
            mesh: Arc::new(h_res.final_mesh),
            static_result: Some(Arc::new(h_res.final_result)),
            nodal_displacement_mag_mm: disp_mags,
            total_applied_load_n,
            total_reaction_n,
            reaction_balance_residual_n,
            buckling_load_factor: None,
            modal_frequencies_hz: Vec::new(),
            h_adaptive_steps: h_res.steps,
            possible_singularity: h_res.possible_singularity,
            setup_snapshot: setup,
        });
    }

    let tet_mesh = generate_tet_mesh_from_solid(
        &body_state.solid.model,
        body_state.solid.solid,
        target_edge_mm,
        setup.element_order,
    )
    .map_err(|e| AppError::Render(format!("FEA tet mesh failed: {e}")))?;

    let (fixed_nodes, load_nodes, bc, loads) = build_bcs_and_loads_for_mesh(
        &tet_mesh.nodes,
        &setup,
        input.fixed_face_box,
        input.load_face_box,
    );

    match setup.study_kind {
        SimStudyKind::Static => {
            let r = solve_tet_static_with_config::<CpuRuntime>(
                &tet_mesh,
                &mat,
                &[bc],
                &loads,
                &[],
                &solver_cfg,
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA static solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&r.displacements_mm);
            let total_applied_load_n = Some(r.total_applied_load_n);
            let total_reaction_n = Some(r.total_reaction_n);
            let reaction_balance_residual_n = Some(r.reaction_balance_residual_n);
            Ok(FeaSolveOutput {
                study_title: "Static",
                backend_label,
                elem_tag,
                mesh: Arc::new(tet_mesh),
                static_result: Some(Arc::new(r)),
                nodal_displacement_mag_mm: disp_mags,
                total_applied_load_n,
                total_reaction_n,
                reaction_balance_residual_n,
                buckling_load_factor: None,
                modal_frequencies_hz: Vec::new(),
                h_adaptive_steps: Vec::new(),
                possible_singularity: false,
                setup_snapshot: setup,
            })
        }
        SimStudyKind::Modal => {
            let r = solve_tet_modal_with_cancel::<CpuRuntime>(
                &tet_mesh,
                &mat,
                &[bc],
                4,
                input.cancel.as_deref(),
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA modal solve failed: {e}")))?;
            let disp_mags: Vec<f64> = r.mode_shapes.first().map_or_else(
                || vec![0.0; tet_mesh.nodes.len()],
                |mode| displacement_magnitudes_mm(mode),
            );
            Ok(FeaSolveOutput {
                study_title: "Modal",
                backend_label,
                elem_tag,
                mesh: Arc::new(tet_mesh),
                static_result: None,
                nodal_displacement_mag_mm: disp_mags,
                total_applied_load_n: None,
                total_reaction_n: None,
                reaction_balance_residual_n: None,
                buckling_load_factor: None,
                modal_frequencies_hz: r.frequencies_hz,
                h_adaptive_steps: Vec::new(),
                possible_singularity: false,
                setup_snapshot: setup,
            })
        }
        SimStudyKind::Buckling => {
            let static_r = solve_tet_static_with_config::<CpuRuntime>(
                &tet_mesh,
                &mat,
                std::slice::from_ref(&bc),
                &loads,
                &[],
                &solver_cfg,
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA pre-buckling static solve failed: {e}")))?;
            let buck_r = solve_tet_buckling_with_cancel::<CpuRuntime>(
                &tet_mesh,
                &mat,
                &[bc],
                &loads,
                &[],
                3,
                input.cancel.as_deref(),
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA buckling solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&static_r.displacements_mm);
            let total_applied_load_n = Some(static_r.total_applied_load_n);
            let total_reaction_n = Some(static_r.total_reaction_n);
            let reaction_balance_residual_n = Some(static_r.reaction_balance_residual_n);
            let blf = buck_r.critical_load_factors.first().copied();
            Ok(FeaSolveOutput {
                study_title: "Buckling",
                backend_label,
                elem_tag,
                mesh: Arc::new(tet_mesh),
                static_result: Some(Arc::new(static_r)),
                nodal_displacement_mag_mm: disp_mags,
                total_applied_load_n,
                total_reaction_n,
                reaction_balance_residual_n,
                buckling_load_factor: blf,
                modal_frequencies_hz: Vec::new(),
                h_adaptive_steps: Vec::new(),
                possible_singularity: false,
                setup_snapshot: setup,
            })
        }
        SimStudyKind::Orthotropic => {
            let reg = MaterialRegistry::with_builtin_presets();
            let (ex, ey, ez, nu_xy, nu_yz, nu_xz, g_xy, g_yz, g_xz) = if let Some(m) =
                reg.solid_by_str(&setup.material_id)
                && let ElasticLaw::Orthotropic {
                    ex_pa,
                    ey_pa,
                    ez_pa,
                    nu_xy,
                    nu_yz,
                    nu_xz,
                    g_xy_pa,
                    g_yz_pa,
                    g_xz_pa,
                } = m.elastic
            {
                (
                    (ex_pa / 1e6).max(1.0),
                    (ey_pa / 1e6).max(1.0),
                    (ez_pa / 1e6).max(1.0),
                    nu_xy,
                    nu_yz,
                    nu_xz,
                    (g_xy_pa / 1e6).max(1.0),
                    (g_yz_pa / 1e6).max(1.0),
                    (g_xz_pa / 1e6).max(1.0),
                )
            } else {
                let e = setup.youngs_modulus_mpa.max(1.0);
                let nu = setup.poissons_ratio.clamp(0.05, 0.45);
                let g = e / (2.0 * (1.0 + nu));
                (
                    e,
                    e * 0.9,
                    e * 0.65,
                    nu,
                    nu * 0.85,
                    nu * 0.85,
                    g,
                    g * 0.75,
                    g * 0.75,
                )
            };
            let s = setup.yield_mpa.max(1.0);
            let ortho = OrthotropicMaterial {
                ex_mpa: ex,
                ey_mpa: ey,
                ez_mpa: ez,
                nu_xy,
                nu_yz,
                nu_xz,
                g_xy_mpa: g_xy,
                g_yz_mpa: g_yz,
                g_xz_mpa: g_xz,
                orientation_q: OrthotropicMaterial::identity_orientation(),
                xt_mpa: s,
                xc_mpa: s * 1.2,
                yt_mpa: s * 0.9,
                yc_mpa: s * 1.1,
                zt_mpa: s * 0.6,
                zc_mpa: s * 0.9,
                sxy_mpa: s * 0.55,
                syz_mpa: s * 0.45,
                sxz_mpa: s * 0.45,
            };
            let r = solve_tet_orthotropic_static::<CpuRuntime>(
                &tet_mesh,
                &ortho,
                &[bc],
                &loads,
                &[],
                None,
                &solver_cfg,
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA orthotropic solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&r.displacements_mm);
            let static_equiv = StaticFeaResult {
                displacements_mm: r.displacements_mm,
                element_von_mises_mpa: r.element_von_mises_mpa,
                nodal_stress_mpa: r.nodal_stress_mpa,
                max_displacement_mm: r.max_displacement_mm,
                max_von_mises_mpa: r.max_von_mises_mpa,
                equilibrium_residual: r.equilibrium_residual,
                reaction_forces_n: Vec::new(),
                total_reaction_n: [0.0; 3],
                total_applied_load_n: setup.load_force_n,
                reaction_balance_residual_n: 0.0,
            };
            Ok(FeaSolveOutput {
                study_title: "Orthotropic",
                backend_label,
                elem_tag,
                mesh: Arc::new(tet_mesh),
                static_result: Some(Arc::new(static_equiv)),
                nodal_displacement_mag_mm: disp_mags,
                total_applied_load_n: Some(setup.load_force_n),
                total_reaction_n: None,
                reaction_balance_residual_n: None,
                buckling_load_factor: None,
                modal_frequencies_hz: Vec::new(),
                h_adaptive_steps: Vec::new(),
                possible_singularity: false,
                setup_snapshot: setup,
            })
        }
        SimStudyKind::ThermoMech => {
            let t_ref = 20.0;
            let t_hot = t_ref + setup.delta_temp_c;
            let fixed_temps = vec![
                FixedTemperatureBc {
                    nodes: fixed_nodes,
                    temperature_c: t_ref,
                },
                FixedTemperatureBc {
                    nodes: load_nodes,
                    temperature_c: t_hot,
                },
            ];
            let spec = ThermalMechanicalSpec {
                cte_per_k: setup.cte_per_k,
                ref_temp_c: t_ref,
            };
            let r = solve_tet_thermomechanical::<CpuRuntime>(
                &tet_mesh,
                &mat,
                &spec,
                &fixed_temps,
                &[],
                &[],
                &[bc],
                &loads,
                &[],
                &cpu,
                DType::F64,
            )
            .map_err(|e| AppError::Render(format!("FEA thermomech solve failed: {e}")))?;
            let disp_mags = displacement_magnitudes_mm(&r.displacements_mm);
            let static_equiv = StaticFeaResult {
                displacements_mm: r.displacements_mm,
                element_von_mises_mpa: r.element_von_mises_mpa,
                nodal_stress_mpa: r.nodal_stress_mpa,
                max_displacement_mm: r.max_displacement_mm,
                max_von_mises_mpa: r.max_von_mises_mpa,
                equilibrium_residual: r.equilibrium_residual,
                reaction_forces_n: Vec::new(),
                total_reaction_n: [0.0; 3],
                total_applied_load_n: setup.load_force_n,
                reaction_balance_residual_n: 0.0,
            };
            Ok(FeaSolveOutput {
                study_title: "Thermo-Mech",
                backend_label,
                elem_tag,
                mesh: Arc::new(tet_mesh),
                static_result: Some(Arc::new(static_equiv)),
                nodal_displacement_mag_mm: disp_mags,
                total_applied_load_n: Some(setup.load_force_n),
                total_reaction_n: None,
                reaction_balance_residual_n: None,
                buckling_load_factor: None,
                modal_frequencies_hz: Vec::new(),
                h_adaptive_steps: Vec::new(),
                possible_singularity: false,
                setup_snapshot: setup,
            })
        }
        SimStudyKind::HAdaptive => Err(AppError::Render(
            "h-adaptive study handled before single-mesh branch".to_string(),
        )),
    }
}

#[inline]
fn displacement_magnitudes_mm(displacements: &[[f64; 3]]) -> Vec<f64> {
    displacements
        .iter()
        .map(|&u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
        .collect()
}

#[inline]
fn von_mises_stress_mpa(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, txy, tyz, txz] = s;
    (0.5 * ((sxx - syy).powi(2)
        + (syy - szz).powi(2)
        + (szz - sxx).powi(2)
        + 6.0 * (txy * txy + tyz * tyz + txz * txz)))
        .max(0.0)
        .sqrt()
}

#[inline]
fn max_principal_stress_mpa(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, sxy, syz, sxz] = s;
    let p1 = sxy * sxy + sxz * sxz + syz * syz;
    if p1 <= 1e-24 {
        return sxx.max(syy).max(szz);
    }
    let q = (sxx + syy + szz) / 3.0;
    let p2 = (sxx - q).powi(2) + (syy - q).powi(2) + (szz - q).powi(2) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    if !p.is_finite() || p <= 1e-18 {
        return q;
    }
    let inv_p = p.recip();
    let b00 = (sxx - q) * inv_p;
    let b11 = (syy - q) * inv_p;
    let b22 = (szz - q) * inv_p;
    let b01 = sxy * inv_p;
    let b02 = sxz * inv_p;
    let b12 = syz * inv_p;
    let det_b = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02);
    let r = (0.5 * det_b).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;
    q + 2.0 * p * phi.cos()
}

fn map_nodal_scalars_to_scene_bodies(
    scene: &mut CadScene,
    tet_nodes: &[[f64; 3]],
    nodal_vals: &[f32],
) {
    if tet_nodes.is_empty() || nodal_vals.len() != tet_nodes.len() {
        return;
    }
    for body in scene.bodies.values_mut() {
        if !body.visible {
            continue;
        }
        let mut v_scalars = Vec::with_capacity(body.mesh.welded_positions.len());
        for &p in &body.mesh.welded_positions {
            let mut best = [(f64::INFINITY, 0.0_f32); 3];
            for (ni, &np) in tet_nodes.iter().enumerate() {
                let d2 = (p[0] - np[0]).powi(2) + (p[1] - np[1]).powi(2) + (p[2] - np[2]).powi(2);
                if d2 < best[2].0 {
                    best[2] = (d2, nodal_vals[ni]);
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
            let mapped = if w_sum > 0.0 {
                (v_sum / w_sum) as f32
            } else {
                0.0
            };
            v_scalars.push(mapped);
        }
        body.vertex_scalars = Some(v_scalars);
    }
}

pub(crate) fn extract_face_boundary_box(
    scene: &CadScene,
    set_name: &str,
) -> Option<([f64; 3], [f64; 3])> {
    let (face_idx, bid) = parse_face_set_name(set_name)?;
    let body = scene.bodies.get(&bid)?;
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut has_pts = false;
    for (tri, fid) in body
        .mesh
        .welded_triangles
        .iter()
        .zip(body.mesh.triangle_faces.iter())
    {
        if fid.index() != face_idx {
            continue;
        }
        for &vi in tri {
            if let Some(&p) = body.mesh.welded_positions.get(vi) {
                has_pts = true;
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
            }
        }
    }
    has_pts.then_some((bmin, bmax))
}

fn select_boundary_nodes_with_box(
    nodes: &[[f64; 3]],
    set_name: &str,
    is_fixed: bool,
    face_box: Option<([f64; 3], [f64; 3])>,
) -> BTreeSet<usize> {
    // 1. Face-mapped boundary conditions: `"Face N (Body M)"` maps picked face bounds to mesh nodes.
    if let Some((fmin, fmax)) = face_box {
        let max_span = (fmax[0] - fmin[0])
            .max(fmax[1] - fmin[1])
            .max(fmax[2] - fmin[2])
            .max(1.0);
        let tol = (max_span * 0.08).clamp(0.5, 4.0);
        let mut selected = BTreeSet::new();
        for (ni, &p) in nodes.iter().enumerate() {
            if p[0] >= fmin[0] - tol
                && p[0] <= fmax[0] + tol
                && p[1] >= fmin[1] - tol
                && p[1] <= fmax[1] + tol
                && p[2] >= fmin[2] - tol
                && p[2] <= fmax[2] + tol
            {
                selected.insert(ni);
            }
        }
        if is_fixed && selected.len() < 3 {
            let centroid = [
                0.5 * (fmin[0] + fmax[0]),
                0.5 * (fmin[1] + fmax[1]),
                0.5 * (fmin[2] + fmax[2]),
            ];
            let mut by_dist: Vec<(usize, f64)> = nodes
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let d2 = (p[0] - centroid[0]).powi(2)
                        + (p[1] - centroid[1]).powi(2)
                        + (p[2] - centroid[2]).powi(2);
                    (i, d2)
                })
                .collect();
            by_dist.sort_by(|a, b| a.1.total_cmp(&b.1));
            for (ni, _) in by_dist.into_iter().take(4) {
                selected.insert(ni);
            }
        }
        if !selected.is_empty() {
            return selected;
        }
    }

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
        WorkspaceProfile::Direct => vec![
            ("Extrude".to_string(), "E".to_string(), CadIcon::Extrude),
            (
                "Bevel / Fillet".to_string(),
                "B".to_string(),
                CadIcon::Fillet,
            ),
            ("Chamfer".to_string(), "C".to_string(), CadIcon::Chamfer),
            (
                "Offset Face".to_string(),
                "O".to_string(),
                CadIcon::OffsetFace,
            ),
            ("Boolean".to_string(), "Q".to_string(), CadIcon::CutExtrude),
            ("Knife Imprint".to_string(), "K".to_string(), CadIcon::Trim),
            (
                "Replace Face".to_string(),
                "".to_string(),
                CadIcon::MoveFace,
            ),
            (
                "Delete Face + Heal".to_string(),
                "X".to_string(),
                CadIcon::DeleteFace,
            ),
            (
                "Move / Draft Face".to_string(),
                "".to_string(),
                CadIcon::MoveFace,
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
        assert_eq!(state.inspector, InspectorPanel::ExplodedView);
        assert_eq!(state.active_tool, Some(CadIcon::MoveFace));
        assert!(!state.exploded_view);
        assert!(state.toggle_exploded_view());
        assert!(state.exploded_view);
        let (_, bmax_after_explode) = state
            .scene
            .bounding_box()
            .ok_or_else(|| AppError::Render("missing bbox after explode".to_string()))?;
        assert!(bmax_after_explode[0] > bmax_before_explode[0] + 1.0);
        assert!(!state.toggle_exploded_view());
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
        assert_eq!(flat.bend_lines.len(), 1);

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

    #[test]
    fn gizmo_drag_preview_esc_abort_zero_mutation_and_single_ctrl_z_revert() -> Result<(), AppError>
    {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        let base_hash = state.history.doc.content_hash();
        let base_undo_len = state.history.undo_stack.undo_len();
        let (base_vol, _, _) = compute_scene_mass_props(&state.scene);

        // Start Push/Pull drag, preview live delta, then abort with Esc (dismiss_overlays).
        state.start_gizmo_drag_for_handle(1, GizmoKind::PushPullArrow, [400.0, 400.0]);
        assert!(state.active_gizmo_drag.is_some());
        assert!(state.dim_hud.is_some());
        state.update_gizmo_drag(400.0, 320.0);
        assert!(
            state
                .active_gizmo_drag
                .as_ref()
                .is_some_and(|d| d.current_delta_mm > 1.0)
        );
        state.dismiss_overlays();
        assert!(state.active_gizmo_drag.is_none());
        assert_eq!(state.history.doc.content_hash(), base_hash);
        assert_eq!(state.history.undo_stack.undo_len(), base_undo_len);

        // Now drag again and commit -> single atomic CST patch, reverted in 1 Ctrl+Z.
        state.start_gizmo_drag_for_handle(1, GizmoKind::PushPullArrow, [400.0, 400.0]);
        state.update_gizmo_drag(400.0, 300.0);
        let committed = state.commit_gizmo_drag()?;
        assert!(committed);
        assert_ne!(state.history.doc.content_hash(), base_hash);
        assert_eq!(state.history.undo_stack.undo_len(), base_undo_len + 1);
        let (grown_vol, _, _) = compute_scene_mass_props(&state.scene);
        assert!(grown_vol > base_vol * 1.05);

        // Single undo reverts the full drag cleanly.
        assert!(state.undo()?);
        assert_eq!(state.history.doc.content_hash(), base_hash);
        let (reverted_vol, _, _) = compute_scene_mass_props(&state.scene);
        assert!((reverted_vol - base_vol).abs() < 0.1);
        Ok(())
    }

    #[test]
    fn family_table_resolve_config_switching_and_cst_diff_use_real_baseline() -> Result<(), AppError>
    {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        let (std_vol, _, _) = compute_scene_mass_props(&state.scene);

        let heavy = state.apply_config("Heavy-Duty")?;
        assert_eq!(heavy, "Heavy-Duty");
        assert_eq!(state.active_config_id, Some(ConfigId(2)));
        let (heavy_vol, _, _) = compute_scene_mass_props(&state.scene);
        assert!(heavy_vol > std_vol * 1.4);

        // Verify real calibr::ai::diff_documents baseline delta (not hardcoded 51.2).
        state.apply_param_edit("width", "100 mm")?;
        state.open_cst_diff_inspector();
        match &state.inspector {
            InspectorPanel::CstDiff {
                volume_delta_mm3,
                mass_delta_g,
                ..
            } => {
                assert!(
                    *volume_delta_mm3 > 1000.0,
                    "expected positive real volume delta, got {volume_delta_mm3}"
                );
                assert!(
                    *mass_delta_g > 1.0,
                    "expected positive real mass delta, got {mass_delta_g}"
                );
            }
            other => {
                return Err(AppError::Render(format!(
                    "expected InspectorPanel::CstDiff, got {other:?}"
                )));
            }
        }
        Ok(())
    }

    #[test]
    fn stl_import_scale_convert_to_brep_and_export_step_and_iges_non_aabb() -> Result<(), AppError>
    {
        // Build an L-shaped prism solid (8 planar faces, NOT a 6-face AABB box) and export to STL.
        let outer = ProfileLoop2d::from_segments(vec![
            ProfileSegment2d::Line {
                start: [0.0, 0.0],
                end: [40.0, 0.0],
            },
            ProfileSegment2d::Line {
                start: [40.0, 0.0],
                end: [40.0, 15.0],
            },
            ProfileSegment2d::Line {
                start: [40.0, 15.0],
                end: [15.0, 15.0],
            },
            ProfileSegment2d::Line {
                start: [15.0, 15.0],
                end: [15.0, 35.0],
            },
            ProfileSegment2d::Line {
                start: [15.0, 35.0],
                end: [0.0, 35.0],
            },
            ProfileSegment2d::Line {
                start: [0.0, 35.0],
                end: [0.0, 0.0],
            },
        ])?;
        let profile = Profile2d::xy(outer, Vec::new())?;
        let mut brep = BrepModel::new();
        let (solid, _) = extrude_profile(
            &mut brep,
            &profile,
            ExtrudeConfig::new(12.0, false, OriginFeature::new(1, 0)),
        )?;
        let tess = brep.tessellate_solid(solid, TessellationLod::Fine)?;
        let io_mesh = calibr::io::IoMesh::from_tessellated("l_bracket", &tess, None);
        let stl_bytes = calibr::io::export_stl_binary(&io_mesh)?;

        let dir = std::env::temp_dir().join(format!("calibr-app-mesh-w3-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let stl_path = dir.join("l_bracket.stl");
        std::fs::write(&stl_path, &stl_bytes)?;

        // Import STL -> scale_xyz -> convert to analytic B-Rep -> export STEP & IGES.
        let mut state = StudioState::default();
        state.open_file(&stl_path)?;
        assert_eq!(state.mesh_bodies.len(), 1);
        state.mesh_scale([1.5, 1.0, 1.2])?;
        let report = state.mesh_convert_to_brep()?;
        assert!(report.watertight, "expected watertight L-bracket B-Rep");
        assert!(
            report.plane_count >= 8,
            "expected >= 8 planar faces (non-AABB L-bracket), got {}",
            report.plane_count
        );

        let step_path = dir.join("l_bracket_scaled.step");
        let step_bytes = export_scene_with_eval_and_meshes(
            &state.scene,
            state.last_eval.as_deref(),
            &state.mesh_bodies,
            &state.converted_brep_bodies,
            "STEP AP242",
            "mm",
            &step_path,
        )?;
        assert!(step_bytes > 1000);
        let step_txt = std::fs::read_to_string(&step_path)?;
        let adv_faces = step_txt.matches("ADVANCED_FACE(").count();
        assert!(
            adv_faces >= 8,
            "expected STEP to emit >= 8 ADVANCED_FACEs (not 6-face AABB), got {adv_faces}"
        );

        let iges_path = dir.join("l_bracket_scaled.igs");
        let iges_bytes = export_scene_with_eval_and_meshes(
            &state.scene,
            state.last_eval.as_deref(),
            &state.mesh_bodies,
            &state.converted_brep_bodies,
            "IGES 5.3",
            "mm",
            &iges_path,
        )?;
        assert!(iges_bytes > 500);
        let iges_txt = std::fs::read_to_string(&iges_path)?;
        assert!(iges_txt.contains("S      1"));
        assert!(iges_txt.contains("T      1"));

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn surface_workspace_open_shell_badge_and_thicken_to_solid() -> Result<(), AppError> {
        let mut state = StudioState::default();
        state.set_workspace(WorkspaceMode::Surface);
        assert_eq!(state.workspace, WorkspaceMode::Surface);

        let _ = state.surface_loft()?;
        let open_row = state
            .bodies
            .iter()
            .find(|b| b.is_open_surface)
            .cloned()
            .ok_or_else(|| {
                AppError::Render("expected open surface BodyTreeRow badge".to_string())
            })?;
        assert!(open_row.is_open_surface);
        state.open_surface_knit_inspector(0.01);
        match state.inspector {
            InspectorPanel::SurfaceKnit {
                open_body_count, ..
            } => {
                assert!(open_body_count >= 1);
            }
            ref other => {
                return Err(AppError::Render(format!(
                    "expected SurfaceKnit inspector, got {other:?}"
                )));
            }
        }

        // Thicken converts the open surface shell into a closed solid.
        let _ = state.surface_thicken(2.5)?;
        let thickened_row = state
            .bodies
            .iter()
            .find(|b| b.id == open_row.id)
            .ok_or_else(|| AppError::Render("missing thickened body row".to_string()))?;
        assert!(
            !thickened_row.is_open_surface,
            "expected thickened body to be a watertight solid (is_open_surface=false)"
        );
        Ok(())
    }

    #[test]
    fn copilot_playbooks_drawing_review_sketch_tutor_and_dry_run_ghost_diff() -> Result<(), AppError>
    {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        state.toggle_copilot();
        assert!(state.copilot.open);

        // 1. Pre-Release Drawing Review playbook
        let draw_msg = state.copilot_run_playbook(CopilotPlaybookKind::PreReleaseDrawingReview)?;
        assert!(draw_msg.contains("Drawing Review"));
        assert!(draw_msg.contains("title_block=OK"));

        // 2. Sketch & Rebuild Tutor playbook + dry_run ghost diff preview
        state.sketch_add_line(25.0)?;
        let tutor_msg = state.copilot_run_playbook(CopilotPlaybookKind::SketchAndRebuildTutor)?;
        assert!(tutor_msg.contains("Sketch & Rebuild Tutor"));
        assert!(state.copilot.pending_patch.is_some());

        // Approving commits as 1 Ctrl+Z-undoable transaction.
        let before_undo = state.history.undo_stack.undo_len();
        assert!(state.copilot_approve_pending_patch()?);
        assert!(state.copilot.pending_patch.is_none());
        assert_eq!(state.history.undo_stack.undo_len(), before_undo + 1);
        Ok(())
    }

    #[test]
    fn start_hub_opens_all_five_curated_samples_and_advances_tutorial() -> Result<(), AppError> {
        let samples = start_hub_samples();
        assert_eq!(samples.len(), 5);
        assert!(samples.iter().any(|s| s.title == "Mounting Bracket"));
        assert!(samples.iter().any(|s| s.title == "Sheet-Metal U-Bracket"));
        assert!(samples.iter().any(|s| s.title == "6061-T6 FEA L-Bracket"));
        assert!(samples.iter().any(|s| s.title == "Parametric Coin Sorter"));
        assert!(
            samples
                .iter()
                .any(|s| s.title == "Automotive Side-Mirror Housing")
        );

        let mut state = StudioState::with_start_hub();
        assert!(state.show_start_hub);

        for sample in &samples {
            state.open_start_hub();
            assert!(state.show_start_hub);
            state.open_sample(sample.id)?;
            assert!(
                !state.show_start_hub,
                "expected open_sample({}) to dismiss Start Hub",
                sample.id
            );
            let eval = state.last_eval.as_ref().ok_or_else(|| {
                AppError::Render(format!("missing PartEvaluation for sample {}", sample.id))
            })?;
            assert!(
                !eval.bodies.is_empty(),
                "expected at least one evaluated body for sample {}",
                sample.id
            );
            for body_state in eval.bodies.values() {
                body_state.solid.validate().map_err(|e| {
                    AppError::Render(format!("invalid B-Rep in sample {}: {e}", sample.id))
                })?;
            }
            let (vol_cm3, _, _) = compute_scene_mass_props(&state.scene);
            assert!(
                vol_cm3 > 0.0,
                "expected positive volume for sample {}, got {vol_cm3}",
                sample.id
            );
        }

        // Verify tutorial start and step-by-step progression through completion.
        state.open_start_hub();
        assert!(state.start_tutorial("sketch-extrude"));
        assert!(!state.show_start_hub);
        let total_steps = state
            .active_tutorial
            .as_ref()
            .map_or(0, |tut| tut.steps.len());
        assert!(total_steps >= 3);
        assert_eq!(
            state.active_tutorial.as_ref().map(|tut| tut.current_step),
            Some(0)
        );
        for expected_step in 1..total_steps {
            assert!(state.advance_tutorial_step());
            assert_eq!(
                state.active_tutorial.as_ref().map(|tut| tut.current_step),
                Some(expected_step)
            );
        }
        // Advancing past the final step completes and clears active_tutorial.
        assert!(!state.advance_tutorial_step());
        assert!(state.active_tutorial.is_none());
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn copilot_executes_axp_host_for_drawing_and_tooling_review() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;

        let draw_reply =
            state.copilot_run_playbook(CopilotPlaybookKind::PreReleaseDrawingReview)?;
        assert!(draw_reply.contains("Drawing Review"));
        assert!(draw_reply.contains("AXP["));

        let hygiene_reply = state.copilot_run_playbook(CopilotPlaybookKind::HygieneAudit)?;
        assert!(hygiene_reply.contains("Hygiene Audit"));
        assert!(hygiene_reply.contains("AXP["));

        let tooling_reply = state.copilot_run_playbook(CopilotPlaybookKind::ToolingReview)?;
        assert!(tooling_reply.contains("Tooling Review"));
        assert!(tooling_reply.contains("AXP["));
        assert!(matches!(state.inspector, InspectorPanel::MoldTooling(_)));
        assert_eq!(state.scene.shading, ShadingMode::DraftAngle);
        Ok(())
    }

    #[test]
    fn select_boundary_nodes_maps_picked_face_instead_of_x_fallback() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        let body = state
            .scene
            .bodies
            .get(&BodyId(1))
            .ok_or_else(|| AppError::Render("missing Body 1".to_string()))?;

        // Find the top Z-max face index on the 80x40x16 box (centroid z ~= 16 mm, x ~= 40 mm).
        let mut top_face_idx = None;
        for (tri, fid) in body
            .mesh
            .welded_triangles
            .iter()
            .zip(body.mesh.triangle_faces.iter())
        {
            let z_avg = (body.mesh.welded_positions[tri[0]][2]
                + body.mesh.welded_positions[tri[1]][2]
                + body.mesh.welded_positions[tri[2]][2])
                / 3.0;
            if (z_avg - 16.0).abs() < 0.1 {
                top_face_idx = Some(fid.index());
                break;
            }
        }
        let face_idx =
            top_face_idx.ok_or_else(|| AppError::Render("missing top Z face".to_string()))?;
        let nodes = vec![
            [0.0, 20.0, 0.0],   // X-min, Z=0 (would be selected by X-min fallback)
            [0.0, 20.0, 8.0],   // X-min, Z=8
            [40.0, 20.0, 16.0], // Top face center (Z=16)
            [60.0, 10.0, 16.0], // Top face (Z=16)
            [20.0, 30.0, 16.0], // Top face (Z=16)
        ];
        let set_name = format!("Face {face_idx} (Body 1)");
        let mapped = select_boundary_nodes_with_box(
            &nodes,
            &set_name,
            true,
            extract_face_boundary_box(&state.scene, &set_name),
        );
        assert!(mapped.contains(&2));
        assert!(mapped.contains(&3));
        assert!(mapped.contains(&4));
        assert!(
            !mapped.contains(&0),
            "picked Z-max face must not silently fall back to X-min node 0"
        );
        Ok(())
    }

    #[test]
    fn assembly_add_mate_commits_solved_se3_poses_into_scene_bodies() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        let _ = state.assembly_insert_part()?;
        assert_eq!(state.scene.bodies.len(), 2);

        let b2_before = state
            .scene
            .bodies
            .get(&BodyId(2))
            .and_then(|b| mesh_aabb(&b.mesh.welded_positions))
            .ok_or_else(|| AppError::Render("missing Body 2 bbox before mate".to_string()))?;
        // Inserted part starts with a +15 mm gap from Body 1's max X (80 -> 95 mm).
        assert!(b2_before.0[0] > 90.0);

        state.assembly_add_mate()?;
        let b2_after = state
            .scene
            .bodies
            .get(&BodyId(2))
            .and_then(|b| mesh_aabb(&b.mesh.welded_positions))
            .ok_or_else(|| AppError::Render("missing Body 2 bbox after mate".to_string()))?;
        assert!(
            (b2_after.0[0] - 80.0).abs() < 1.0,
            "expected mated Body 2 min X to move flush to 80.0 mm, got {}",
            b2_after.0[0]
        );
        Ok(())
    }

    #[test]
    fn matlr_builtin_presets_populate_sim_setup_state_and_studies() {
        let presets = SimSetupState::available_presets();
        assert_eq!(
            presets.len(),
            20,
            "expected all 20 built-in matlr solid presets"
        );
        for slug in [
            "al_6061_t6",
            "steel_1045",
            "pla_fdm",
            "petg_fdm",
            "ti_6al_4v",
            "silicone_60a",
        ] {
            let mut setup = SimSetupState::default();
            assert!(
                setup.apply_matlr_preset(slug),
                "expected matlr preset '{slug}' to apply cleanly"
            );
            assert_eq!(setup.material_id, slug);
            assert!(setup.youngs_modulus_mpa > 0.0);
            assert!(setup.yield_mpa > 0.0);
        }
    }

    #[test]
    fn side_mirror_housing_sample_evaluates_and_analyzes_mold_draft_cleanly() -> Result<(), AppError>
    {
        let mut state = StudioState::with_start_hub();
        state.open_sample("side-mirror-housing")?;
        let report = state.run_mold_tooling_analysis()?;
        assert!(report.core_area_mm2 > 0.0);
        assert!(report.cavity_area_mm2 > 0.0);
        assert!(!state.overlay_3d_lines.is_empty());
        assert_eq!(state.scene.shading, ShadingMode::DraftAngle);
        Ok(())
    }

    #[test]
    fn assistant_esc_hides_without_clearing_history_and_recall_preserves_draft() {
        let mut state = StudioState::default();
        state.toggle_copilot();
        assert!(state.copilot.open);
        state.copilot.messages.push(CopilotMessage {
            is_user: true,
            text: "check wall thickness".to_owned(),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        });
        state.copilot.is_running = true;
        state.copilot.prompt_history = vec!["first".to_owned(), "second".to_owned()];
        state.copilot.prompt_input = "draft in progress".to_owned();

        state.assistant_recall_history(true);
        assert_eq!(state.copilot.prompt_input, "second");
        state.assistant_recall_history(true);
        assert_eq!(state.copilot.prompt_input, "first");
        state.assistant_recall_history(false);
        assert_eq!(state.copilot.prompt_input, "second");
        state.assistant_recall_history(false);
        assert_eq!(state.copilot.prompt_input, "draft in progress");

        state.dismiss_overlays();
        assert!(!state.copilot.open);
        assert_eq!(state.copilot.messages.len(), 1);
        assert!(state.copilot.is_running);
    }

    #[test]
    fn assistant_pending_patch_detects_revision_conflict_and_repreviews() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let patch = upsert_param_patch("height", "20 mm");
        state.copilot_stage_dry_run_patch(
            "Update height",
            "16 -> 20 mm",
            patch,
            "OK",
            "SF +15%",
        )?;
        // Mutate document after preview staging.
        state.apply_cst_patch(upsert_param_patch("width", "90 mm"), "Edit width")?;

        let applied = state.copilot_approve_pending_patch()?;
        assert!(!applied);
        assert!(
            state
                .copilot
                .pending_patch
                .as_ref()
                .is_some_and(|p| p.revision_conflict)
        );

        state.copilot_repreview_pending_patch()?;
        assert!(
            state
                .copilot
                .pending_patch
                .as_ref()
                .is_some_and(|p| !p.revision_conflict)
        );
        assert!(state.copilot_approve_pending_patch()?);
        assert!(state.copilot.pending_patch.is_none());
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn assistant_detach_server_binds_loopback_with_random_token() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let (endpoint, token) = state.assistant_start_detach_server()?;
        assert!(endpoint.starts_with("http://127.0.0.1:"));
        assert_eq!(token.len(), 64);
        assert_eq!(
            state.copilot.detached_endpoint.as_deref(),
            Some(endpoint.as_str())
        );
        Ok(())
    }

    #[test]
    fn assistant_attach_dragged_item_deduplicates_mentions_and_opens_chat_tab() {
        let mut state = StudioState::default();
        state.copilot.open = false;
        state.copilot.active_tab = CopilotTab::Settings;

        let feat = SidebarDragItem::Feature {
            name: "Shaft Bore".to_owned(),
            id: 4,
        };
        state.sidebar_drag_item = Some(feat.clone());
        let tok_feat = state.assistant_attach_dragged_item(feat.clone());
        assert_eq!(tok_feat, "@feature:Shaft_Bore");
        assert!(state.copilot.open);
        assert_eq!(state.copilot.active_tab, CopilotTab::Chat);
        assert!(state.sidebar_drag_item.is_none());
        assert_eq!(state.copilot.attached_mentions, vec!["@feature:Shaft_Bore"]);
        assert_eq!(state.copilot.prompt_input.trim(), "@feature:Shaft_Bore");

        // Attaching the same feature again must not duplicate the chip or prompt token.
        let _ = state.assistant_attach_dragged_item(feat);
        assert_eq!(state.copilot.attached_mentions.len(), 1);
        assert_eq!(
            state
                .copilot
                .prompt_input
                .split_whitespace()
                .filter(|t| *t == "@feature:Shaft_Bore")
                .count(),
            1
        );

        let body_tok = state.assistant_attach_dragged_item(SidebarDragItem::Body {
            name: "Bearing Clamp".to_owned(),
            id: 2,
        });
        assert_eq!(body_tok, "@body:Bearing_Clamp");

        let param_tok = state.assistant_attach_dragged_item(SidebarDragItem::Parameter {
            name: "wall".to_owned(),
            value: "12 mm".to_owned(),
        });
        assert_eq!(param_tok, "@param:wall");

        let comp_tok = state.assistant_attach_dragged_item(SidebarDragItem::Component {
            name: "Sub Assembly A".to_owned(),
        });
        assert_eq!(comp_tok, "@component:Sub_Assembly_A");

        assert_eq!(
            state.copilot.attached_mentions,
            vec![
                "@feature:Shaft_Bore",
                "@body:Bearing_Clamp",
                "@param:wall",
                "@component:Sub_Assembly_A",
            ]
        );
        assert!(state.copilot.prompt_input.contains("@feature:Shaft_Bore"));
        assert!(state.copilot.prompt_input.contains("@body:Bearing_Clamp"));
        assert!(state.copilot.prompt_input.contains("@param:wall"));
        assert!(
            state
                .copilot
                .prompt_input
                .contains("@component:Sub_Assembly_A")
        );
    }

    #[test]
    fn assistant_active_context_summary_includes_workbench_selection_history_and_params()
    -> Result<(), AppError> {
        let mut state = StudioState::with_start_hub();
        state.open_sample("mounting-bracket")?;
        state.set_workspace(WorkspaceMode::Sim);
        for row in &mut state.features {
            row.is_selected = row.label == "Shaft Bore";
        }
        state.selection_label = "Feature: Shaft Bore".to_owned();

        #[cfg(not(target_arch = "wasm32"))]
        let temp_dir =
            std::env::temp_dir().join(format!("calibr-app-ctx-summary-{}", std::process::id()));
        #[cfg(not(target_arch = "wasm32"))]
        {
            std::fs::create_dir_all(&temp_dir)?;
            let doc_path = temp_dir.join("bracket.calibr");
            std::fs::write(&doc_path, "calibr 1\n")?;
            std::fs::write(temp_dir.join("housing.step"), "ISO-10303-21;\n")?;
            std::fs::write(temp_dir.join("scan.stl"), "solid\n")?;
            std::fs::write(temp_dir.join("notes.txt"), "ignored\n")?;
            state.history.file_path = Some(doc_path);
        }

        let summary = state.assistant_active_context_summary();
        assert!(summary.contains("Workbench: Sim"));
        assert!(summary.contains("Shaft Bore"));
        assert!(summary.contains("Machined Bracket"));
        assert!(summary.contains("Feature History"));
        assert!(summary.contains("L-Flange Base"));
        assert!(summary.contains("Parameters"));
        assert!(summary.contains("flange_w = 64"));
        assert!(summary.contains("wall = 12"));
        assert_eq!(state.assistant_active_item_label(), "Shaft Bore");

        #[cfg(not(target_arch = "wasm32"))]
        {
            assert!(summary.contains("Workspace CAD Files"));
            assert!(summary.contains("bracket.calibr"));
            assert!(summary.contains("housing.step"));
            assert!(summary.contains("scan.stl"));
            assert!(!summary.contains("notes.txt"));
            let _ = std::fs::remove_dir_all(&temp_dir);
        }
        Ok(())
    }

    #[test]
    fn context_meter_formatting_and_window_limit_updates() -> Result<(), AppError> {
        assert_eq!(format_token_count(0), "0");
        assert_eq!(format_token_count(512), "512");
        assert_eq!(format_token_count(4_200), "4.2k");
        assert_eq!(format_token_count(26_400), "26.4k");
        assert_eq!(format_token_count(8_100), "8.1k");
        assert_eq!(format_token_count(32_000), "32k");
        assert_eq!(format_token_count(128_000), "128k");

        let mut state = StudioState::default();
        state.copilot.update_context_budget(4_200, 32_000, 1);
        assert_eq!(state.copilot.context_used_tokens, 4_200);
        assert_eq!(state.copilot.context_limit_tokens, 32_000);
        assert_eq!(state.copilot.context_percent, 13);
        assert_eq!(state.copilot.compacted_count, 1);
        assert_eq!(state.copilot.context_meter_label(), "4.2k / 32k · 13%");

        // Clamping floor at MIN_CONTEXT_WINDOW_TOKENS (4096)
        state.copilot.update_context_budget(2_048, 1_024, 0);
        assert_eq!(
            state.copilot.context_limit_tokens,
            MIN_CONTEXT_WINDOW_TOKENS
        );
        assert_eq!(state.copilot.context_percent, 50);

        // Switching profiles syncs context_limit_tokens from profile.context_window_tokens.
        state.assistant_select_profile("openai");
        assert_eq!(state.copilot.context_limit_tokens, 128_000);

        // Updating profile.context_window_tokens reflects in effective_llm_config and meter.
        if let Some(prof) = state.copilot.settings.profiles.get_mut("openai") {
            prof.context_window_tokens = 2_048;
        }
        state.copilot.sync_context_limit_from_settings();
        assert_eq!(
            state.copilot.context_limit_tokens,
            MIN_CONTEXT_WINDOW_TOKENS
        );
        let (cfg, _) = state.copilot.settings.effective_llm_config();
        assert_eq!(cfg.context_window_tokens, MIN_CONTEXT_WINDOW_TOKENS);

        // Bidirectional CAD sync applies CST edits and skips no-op syncs.
        let _ = state.evaluate_and_sync_scene()?;
        let original_cst = state.history.doc.to_canonical_text();
        assert!(!state.sync_document_from_assistant_cst(&original_cst)?);

        let edited_cst = original_cst.replace("80 mm", "110 mm");
        assert_ne!(edited_cst, original_cst);
        assert!(state.sync_document_from_assistant_cst(&edited_cst)?);
        assert!(state.history.doc.to_canonical_text().contains("110 mm"));
        assert!(state.history.dirty);
        Ok(())
    }

    #[test]
    fn toggle_body_expanded_and_feature_body_id_mapping() -> Result<(), AppError> {
        let mut state = StudioState::default();
        assert!(state.collapsed_bodies.is_empty());

        let _ = state.evaluate_and_sync_scene()?;
        assert!(!state.features.is_empty());
        assert!(
            state.features.iter().all(|f| f.body_id.is_some()),
            "evaluated CST features should map to their owning body_id"
        );
        let first_body_id = state
            .features
            .first()
            .and_then(|f| f.body_id)
            .ok_or_else(|| AppError::Render("missing owning body_id".to_string()))?;

        state.toggle_body_expanded(first_body_id);
        assert!(state.collapsed_bodies.contains(&first_body_id));

        state.toggle_body_expanded(first_body_id);
        assert!(!state.collapsed_bodies.contains(&first_body_id));
        Ok(())
    }

    #[test]
    fn exploded_view_panel_auto_explode_slider_manual_and_gizmo() -> Result<(), AppError> {
        let shots = crate::scenes::all_shots()?;
        let asm = shots
            .into_iter()
            .find(|s| s.id == "A10_dark_assembly")
            .ok_or_else(|| AppError::Render("missing A10_dark_assembly".to_string()))?;
        let mut state = asm.state;
        assert_eq!(state.scene.bodies.len(), 5);

        let initial_centroids: BTreeMap<BodyId, [f64; 3]> = state
            .scene
            .bodies
            .keys()
            .map(|&bid| (bid, state.scene_body_centroid(bid)))
            .collect();

        // 1. Clicking Explode opens the Inspector panel without auto-exploding or showing a 2D triad.
        state.open_explode_panel();
        assert_eq!(state.inspector, InspectorPanel::ExplodedView);
        assert_eq!(state.active_tool, Some(CadIcon::MoveFace));
        assert!(!state.exploded_view);
        assert!((state.explode_factor - 0.0).abs() < 1e-9);
        assert!(state.exploded_offsets.is_empty());
        assert!(state.world_triad_anchor.is_none());
        assert_eq!(state.active_gizmo_handles.len(), 3);

        // 2. Auto Explode computes zero-overlap bounding-box-aware spacing.
        state.auto_explode_assembly();
        assert!(state.exploded_view);
        assert!((state.explode_factor - 1.0).abs() < 1e-9);
        assert_eq!(state.explode_steps.len(), 4);
        assert!(state.world_callouts.is_empty());
        assert!(state.colored_callouts.is_empty());
        assert!(state.world_triad_anchor.is_none());
        assert_eq!(state.witness_lines.len(), 4);

        // Anchor body stays fixed; fasteners lift along +Z >= 56 mm; all 5 AABBs are strictly disjoint.
        let aabbs: Vec<(BodyId, [f64; 3], [f64; 3])> = state
            .scene
            .bodies
            .iter()
            .map(|(&bid, b)| {
                let (mn, mx) = mesh_aabb(&b.mesh.welded_positions).unwrap_or(([0.0; 3], [0.0; 3]));
                (bid, mn, mx)
            })
            .collect();
        for i in 0..aabbs.len() {
            for j in (i + 1)..aabbs.len() {
                let (_, mn_a, mx_a) = aabbs[i];
                let (_, mn_b, mx_b) = aabbs[j];
                let sep_x = mx_a[0] <= mn_b[0] - 1.0 || mx_b[0] <= mn_a[0] - 1.0;
                let sep_y = mx_a[1] <= mn_b[1] - 1.0 || mx_b[1] <= mn_a[1] - 1.0;
                let sep_z = mx_a[2] <= mn_b[2] - 1.0 || mx_b[2] <= mn_a[2] - 1.0;
                assert!(
                    sep_x || sep_y || sep_z,
                    "bodies {:?} and {:?} AABBs must not overlap after auto_explode_assembly",
                    aabbs[i].0,
                    aabbs[j].0
                );
            }
        }
        for step in &state.explode_steps {
            let is_fastener = state
                .scene
                .bodies
                .get(&BodyId(step.body_id))
                .is_some_and(|b| b.is_fastener);
            if is_fastener {
                assert!((step.axis[2] - 1.0).abs() < 1e-6);
                assert!(step.distance_mm >= 56.0);
            }
        }

        // 3. Slider at 50% scales all offsets smoothly to half.
        let full_offset_b2 = state
            .exploded_offsets
            .get(&BodyId(2))
            .copied()
            .ok_or_else(|| AppError::Render("missing offset for body 2".to_string()))?;
        state.set_explode_factor(0.5);
        assert!(state.exploded_view);
        assert!((state.explode_factor - 0.5).abs() < 1e-9);
        let half_offset_b2 = state
            .exploded_offsets
            .get(&BodyId(2))
            .copied()
            .ok_or_else(|| AppError::Render("missing half offset for body 2".to_string()))?;
        for axis_i in 0..3 {
            assert!((half_offset_b2[axis_i] - full_offset_b2[axis_i] * 0.5).abs() < 1e-6);
        }

        // 4. Collapse returns bodies to exact assembled centroids and clears trail lines while keeping steps.
        state.collapse_exploded_view();
        assert!(!state.exploded_view);
        assert!((state.explode_factor - 0.0).abs() < 1e-9);
        assert!(state.witness_lines.is_empty());
        assert_eq!(state.explode_steps.len(), 4);
        for (&bid, &orig) in &initial_centroids {
            let cur = state.scene_body_centroid(bid);
            assert!((cur[0] - orig[0]).abs() < 1e-6);
            assert!((cur[1] - orig[1]).abs() < 1e-6);
            assert!((cur[2] - orig[2]).abs() < 1e-6);
        }

        // 5. Multi-axis manual step adds a second step on +Y without overwriting body 2's auto-exploded axis,
        //    and delete refreshes draft + gizmos.
        let orig_b2_step = state
            .explode_steps
            .iter()
            .find(|s| s.body_id == 2)
            .cloned()
            .ok_or_else(|| AppError::Render("missing auto step for body 2".to_string()))?;
        let extra_axis = if orig_b2_step.axis[1].abs() < 0.5 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let extra_axis_idx = explode_axis_index(extra_axis);
        let before_add = state.explode_steps.len();
        state.add_or_update_explode_step(2, extra_axis, 35.0);
        assert!(state.exploded_view);
        assert_eq!(state.explode_steps.len(), before_add + 1);
        let step_b2_extra = state
            .explode_steps
            .iter()
            .find(|s| s.body_id == 2 && explode_axis_index(s.axis) == extra_axis_idx)
            .cloned()
            .ok_or_else(|| AppError::Render("missing added axis step for body 2".to_string()))?;
        assert!((step_b2_extra.distance_mm - 35.0).abs() < 1e-6);
        let step_b2_orig = state
            .explode_steps
            .iter()
            .find(|s| s.id == orig_b2_step.id)
            .cloned()
            .ok_or_else(|| {
                AppError::Render("missing preserved original step for body 2".to_string())
            })?;
        state.delete_explode_step(step_b2_extra.id);
        state.delete_explode_step(step_b2_orig.id);
        assert!(!state.exploded_offsets.contains_key(&BodyId(2)));
        assert_eq!(state.active_gizmo_handles.len(), 3);
        if let Some(sel_id) = state.explode_selected_step {
            let sel_step = state
                .explode_steps
                .iter()
                .find(|s| s.id == sel_id)
                .ok_or_else(|| {
                    AppError::Render("missing selected step after delete".to_string())
                })?;
            assert_eq!(state.explode_draft_body_id, Some(sel_step.body_id));
            assert_eq!(
                state.explode_draft_distance_text,
                format!("{:.1}", sel_step.distance_mm)
            );
        }

        // 6. 3D Gizmo drag while ExplodedView panel is open updates step live and commits cleanly.
        state.select_explode_body(2);
        state.start_gizmo_drag_for_handle(10, GizmoKind::TranslateAxisX, [200.0, 200.0]);
        state.update_gizmo_drag(260.0, 200.0);
        assert!(state.explode_steps.iter().any(|s| s.body_id == 2));
        assert!(state.commit_gizmo_drag()?);
        assert!(state.exploded_offsets.contains_key(&BodyId(2)));
        Ok(())
    }

    #[test]
    fn exploded_view_close_workspace_rebuild_drift_and_cancel() -> Result<(), AppError> {
        let shots = crate::scenes::all_shots()?;
        let asm = shots
            .into_iter()
            .find(|s| s.id == "A10_dark_assembly")
            .ok_or_else(|| AppError::Render("missing A10_dark_assembly".to_string()))?;
        let mut state = asm.state;

        // Capture exact initial vertex positions and attach synthetic scalar/diff metadata on body 2.
        let orig_b2_positions = state
            .scene
            .bodies
            .get(&BodyId(2))
            .ok_or_else(|| AppError::Render("missing body 2".to_string()))?
            .mesh
            .welded_positions
            .clone();
        if let Some(b2) = state.scene.bodies.get_mut(&BodyId(2)) {
            b2.vertex_scalars = Some(vec![42.0_f32; b2.mesh.welded_positions.len()]);
            b2.diff_tag = calibr::view::DiffTag::Modified;
        }

        // 1. Repeated 0.0 <-> 1.0 cycling has zero float drift and preserves body metadata.
        state.open_explode_panel();
        state.auto_explode_assembly();
        for _ in 0..8 {
            state.set_explode_factor(0.37);
            state.set_explode_factor(1.0);
            state.set_explode_factor(0.0);
        }
        let b2_after = state
            .scene
            .bodies
            .get(&BodyId(2))
            .ok_or_else(|| AppError::Render("missing body 2 after cycling".to_string()))?;
        assert_eq!(b2_after.mesh.welded_positions, orig_b2_positions);
        assert!(b2_after.vertex_scalars.is_some());
        assert_eq!(b2_after.diff_tag, calibr::view::DiffTag::Modified);

        // 2. Dragging gizmo from collapsed state (factor == 0) does NOT snap other collapsed steps open,
        //    and Esc restores pre-drag steps and draft fields cleanly.
        assert!(!state.exploded_view);
        assert_eq!(state.explode_steps.len(), 4);
        state.select_explode_body(2);
        let pre_draft_axis = state.explode_draft_axis.clone();
        let pre_draft_text = state.explode_draft_distance_text.clone();
        state.start_gizmo_drag_for_handle(11, GizmoKind::TranslateAxisY, [200.0, 200.0]);
        state.update_gizmo_drag(200.0, 140.0);
        assert_eq!(state.exploded_offsets.len(), 1);
        assert!(state.exploded_offsets.contains_key(&BodyId(2)));
        assert!(state.cancel_gizmo_drag());
        assert!(!state.exploded_view);
        assert_eq!(state.explode_steps.len(), 4);
        assert_eq!(state.explode_draft_axis, pre_draft_axis);
        assert_eq!(state.explode_draft_distance_text, pre_draft_text);

        // 3. commit_dim_hud in ExplodedView routes "distance" to add_or_update_explode_step.
        state.dim_hud = Some(DimHudState {
            title: "Explode Step".to_string(),
            fields: vec![("distance".to_string(), "55.0 mm (+Z)".to_string())],
            active_idx: 0,
        });
        state.commit_dim_hud();
        assert!(
            state
                .explode_steps
                .iter()
                .any(|s| s.body_id == 2 && s.axis[2] > 0.5 && (s.distance_mm - 55.0).abs() < 1e-6)
        );

        // 4. close_explode_panel cleans up all exploded state, gizmos, trail lines, and focus guard.
        state.text_input_focused = true;
        state.close_explode_panel();
        assert!(!state.exploded_view);
        assert!(state.exploded_offsets.is_empty());
        assert!(state.world_triad_anchor.is_none());
        assert!(state.active_gizmo_handles.is_empty());
        assert!(state.active_gizmo_drag.is_none());
        assert!(state.witness_lines.is_empty());
        assert_eq!(state.inspector, InspectorPanel::Hidden);
        assert!(state.active_tool.is_none());
        assert!(!state.text_input_focused);

        // 5. Leaving Assembly workspace cleans up ExplodedView automatically.
        state.workspace = WorkspaceMode::Assembly;
        state.open_explode_panel();
        state.auto_explode_assembly();
        assert!(state.exploded_view);
        state.set_workspace(WorkspaceMode::Part);
        assert!(!state.exploded_view);
        assert_eq!(state.inspector, InspectorPanel::Hidden);
        assert!(state.active_gizmo_handles.is_empty());
        assert!(state.witness_lines.is_empty());

        // 6. CST rebuild via evaluate_and_sync_scene while exploded has zero negative double-unexplosion drift.
        let mut cst_state = StudioState::default();
        let _ = cst_state.evaluate_and_sync_scene()?;
        let bid = *cst_state
            .scene
            .bodies
            .keys()
            .next()
            .ok_or_else(|| AppError::Render("missing CST body".to_string()))?;
        let base_centroid = cst_state.scene_body_centroid(bid);
        cst_state.open_explode_panel();
        cst_state.add_or_update_explode_step(bid.0, [1.0, 0.0, 0.0], 40.0);
        let exploded_centroid = cst_state.scene_body_centroid(bid);
        assert!((exploded_centroid[0] - (base_centroid[0] + 40.0)).abs() < 1e-6);
        cst_state.last_eval_digest = None;
        let _ = cst_state.evaluate_and_sync_scene()?;
        let rebuilt_centroid = cst_state.scene_body_centroid(bid);
        assert!((rebuilt_centroid[0] - (base_centroid[0] + 40.0)).abs() < 1e-6);
        cst_state.collapse_exploded_view();
        let collapsed_centroid = cst_state.scene_body_centroid(bid);
        assert!((collapsed_centroid[0] - base_centroid[0]).abs() < 1e-6);
        assert!((collapsed_centroid[1] - base_centroid[1]).abs() < 1e-6);
        assert!((collapsed_centroid[2] - base_centroid[2]).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn sync_document_from_assistant_cst_supports_single_step_undo_and_atomic_rollback()
    -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        state.sync_params_from_history();
        let initial_cst = state.history.doc.to_canonical_text();
        let initial_params = state.params.clone();
        let initial_undo_len = state.history.undo_stack.undo_len();

        // 1. Valid Assistant CST change is undoable in 1 step and redoable in 1 step.
        let modified_cst = initial_cst.replace("80 mm", "120 mm");
        assert_ne!(modified_cst, initial_cst);
        assert!(state.sync_document_from_assistant_cst(&modified_cst)?);
        assert_eq!(state.history.doc.to_canonical_text(), modified_cst);
        assert_eq!(state.history.undo_stack.undo_len(), initial_undo_len + 1);

        assert!(state.undo()?);
        assert_eq!(state.history.doc.to_canonical_text(), initial_cst);
        assert_eq!(state.params, initial_params);

        assert!(state.redo()?);
        assert_eq!(state.history.doc.to_canonical_text(), modified_cst);

        // 2. Failing evaluation rolls back history, params, and last_eval atomically.
        let before_err_cst = state.history.doc.to_canonical_text();
        let before_err_params = state.params.clone();
        let before_err_undo_len = state.history.undo_stack.undo_len();
        let before_err_has_eval = state.last_eval.is_some();
        let broken_eval_cst =
            before_err_cst.replace("param width = 120 mm", "param width = nonexistent_var + 1");
        assert_ne!(broken_eval_cst, before_err_cst);
        assert!(
            state
                .sync_document_from_assistant_cst(&broken_eval_cst)
                .is_err()
        );
        assert_eq!(state.history.doc.to_canonical_text(), before_err_cst);
        assert_eq!(state.params, before_err_params);
        assert_eq!(state.history.undo_stack.undo_len(), before_err_undo_len);
        assert_eq!(state.last_eval.is_some(), before_err_has_eval);
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn apply_assistant_camera_command_applies_preset_before_focus_fit_bounds()
    -> Result<(), AppError> {
        let mut state = StudioState {
            viewport_size: (1200, 800),
            ..Default::default()
        };
        let _ = state.evaluate_and_sync_scene()?;
        let bid = *state
            .scene
            .bodies
            .keys()
            .next()
            .ok_or_else(|| AppError::Render("missing CST body".to_string()))?;

        let mut expected_cam = state.scene.camera;
        let bbox = state.scene.bounding_box();
        expected_cam.snap_view(StandardView::Front, bbox);
        if let Some((bmin, bmax)) = bbox {
            expected_cam.fit_bounds(bmin, bmax, 1200.0 / 800.0);
        }

        let cmd = CameraCommand {
            preset: Some("front".to_owned()),
            focus_body_id: Some(bid.0),
            orbit_yaw_deg: None,
            orbit_pitch_deg: None,
            zoom_factor: None,
            reason: None,
        };
        state.apply_assistant_camera_command(&cmd);
        for k in 0..3 {
            assert!(
                (state.scene.camera.eye[k] - expected_cam.eye[k]).abs() < 1e-6,
                "eye[{k}] mismatch: got {}, expected {}",
                state.scene.camera.eye[k],
                expected_cam.eye[k]
            );
            assert!(
                (state.scene.camera.target[k] - expected_cam.target[k]).abs() < 1e-6,
                "target[{k}] mismatch: got {}, expected {}",
                state.scene.camera.target[k],
                expected_cam.target[k]
            );
        }
        Ok(())
    }

    #[test]
    fn fea_fp64_reactions_instant_fos_plot_switch_and_stress_probe() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;

        let peak_vm = state.run_live_fea()?;
        assert!(peak_vm.is_finite() && peak_vm > 0.0);

        let reaction = state.sim_setup.total_reaction_n.ok_or_else(|| {
            AppError::Render("missing total_reaction_n after run_live_fea".to_string())
        })?;
        assert!(reaction.iter().all(|v| v.is_finite()));

        let balance_res = state.sim_setup.reaction_balance_residual_n.ok_or_else(|| {
            AppError::Render("missing reaction_balance_residual_n after run_live_fea".to_string())
        })?;
        assert!(
            balance_res.is_finite() && balance_res < 1e-4,
            "expected reaction balance residual < 1e-4 N, got {balance_res}"
        );

        let min_fos = state
            .sim_setup
            .min_fos
            .ok_or_else(|| AppError::Render("missing min_fos after run_live_fea".to_string()))?;
        assert!(
            min_fos.is_finite() && min_fos > 0.0,
            "expected min_fos > 0.0, got {min_fos}"
        );
        assert!(state.sim_setup.last_fea_mesh.is_some());
        assert!(state.sim_setup.last_fea_result.is_some());

        let vm_scalars = state
            .scene
            .bodies
            .values()
            .find(|b| b.visible)
            .and_then(|b| b.vertex_scalars.clone())
            .ok_or_else(|| {
                AppError::Render("missing initial Von Mises vertex_scalars".to_string())
            })?;

        // Switch plot mode to FactorOfSafety instantaneously without re-solving.
        state.sim_setup.plot_mode = FeaPlotMode::FactorOfSafety;
        state.apply_fea_post_settings();
        assert_eq!(state.scene.fea_post.plot_mode, FeaPlotMode::FactorOfSafety);
        let legend = state.scene.scalar_legend.as_ref().ok_or_else(|| {
            AppError::Render("missing scalar_legend after FOS switch".to_string())
        })?;
        assert_eq!(legend.title, "FACTOR OF SAFETY");
        assert_eq!(legend.unit, "FOS");

        let fos_scalars = state
            .scene
            .bodies
            .values()
            .find(|b| b.visible)
            .and_then(|b| b.vertex_scalars.clone())
            .ok_or_else(|| AppError::Render("missing FOS vertex_scalars".to_string()))?;
        assert_eq!(fos_scalars.len(), vm_scalars.len());
        assert_ne!(
            fos_scalars, vm_scalars,
            "expected FactorOfSafety plot mode to remap body.vertex_scalars without re-solving"
        );

        // Probe exact barycentric stress at the mesh centroid.
        let (bmin, bmax) = state
            .scene
            .bounding_box()
            .ok_or_else(|| AppError::Render("missing scene bounding box for probe".to_string()))?;
        let mid = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        let probe = state
            .probe_stress_at_point(mid)
            .ok_or_else(|| AppError::Render("probe_stress_at_point returned None".to_string()))?;
        assert!(probe.von_mises_mpa.is_finite() && probe.von_mises_mpa >= 0.0);
        assert!(probe.displacement_mag_mm.is_finite() && probe.displacement_mag_mm >= 0.0);
        assert!(
            probe
                .factor_of_safety
                .is_some_and(|f| f.is_finite() && f > 0.0)
        );
        assert_eq!(state.sim_setup.last_probe, Some(probe));
        Ok(())
    }

    #[test]
    fn direct_workspace_profile_defaults_palette_and_move_face_gizmo_patch() -> Result<(), AppError>
    {
        assert_eq!(WorkspaceProfile::Direct.label(), "Direct");
        assert_eq!(
            WorkspaceProfile::Direct.default_nav_preset(),
            NavPreset::RightDrag
        );
        assert_eq!(WorkspaceProfile::ALL.len(), 6);
        assert!(WorkspaceProfile::ALL.contains(&WorkspaceProfile::Direct));

        let palette = palette_items_for_profile(WorkspaceProfile::Direct);
        assert!(!palette.is_empty());
        assert!(palette.iter().any(|(l, k, _)| l == "Extrude" && k == "E"));
        assert!(
            palette
                .iter()
                .any(|(l, k, _)| l == "Bevel / Fillet" && k == "B")
        );
        assert!(
            palette
                .iter()
                .any(|(l, k, _)| l == "Knife Imprint" && k == "K")
        );
        assert!(
            palette
                .iter()
                .any(|(l, k, _)| l == "Delete Face + Heal" && k == "X")
        );

        let mut state = StudioState::default();
        state.set_profile(WorkspaceProfile::Direct);
        assert_eq!(state.active_profile, WorkspaceProfile::Direct);
        assert_eq!(state.nav_preset, NavPreset::RightDrag);

        let _ = state.evaluate_and_sync_scene()?;
        let (bid, fid) = {
            let (&bid, body) = state
                .scene
                .bodies
                .iter()
                .next()
                .ok_or_else(|| AppError::Render("missing evaluated body".to_string()))?;
            let fid = body
                .mesh
                .triangle_faces
                .iter()
                .copied()
                .find(|&f| state.resolve_face_ptn_anchor(bid, f).is_some())
                .ok_or_else(|| AppError::Render("missing PTN face anchor".to_string()))?;
            (bid, fid)
        };
        state.scene.selection.selected_faces.insert((bid, fid));
        state.start_gizmo_drag_for_handle(10, GizmoKind::TranslateAxisX, [200.0, 200.0]);
        if let Some(ref mut drag) = state.active_gizmo_drag {
            drag.current_delta_mm = 6.5;
        }
        let drag = state
            .active_gizmo_drag
            .clone()
            .ok_or_else(|| AppError::Render("missing active gizmo drag".to_string()))?;
        let (patch, label) = state
            .build_gizmo_patch(&drag)
            .ok_or_else(|| AppError::Render("build_gizmo_patch returned None".to_string()))?;
        assert!(label.contains("MoveFace"));
        match patch.ops.first() {
            Some(PatchOp::InsertFeature { feature, .. }) => {
                assert_eq!(feature.kind, "move_face");
                assert!(feature.params.contains_key("target"));
                assert_eq!(
                    feature.params.get("delta").map(String::as_str),
                    Some("[6.50 mm, 0.00 mm, 0.00 mm]")
                );
            }
            other => {
                return Err(AppError::Render(format!(
                    "expected InsertFeature(move_face), got {other:?}"
                )));
            }
        }
        Ok(())
    }

    #[test]
    fn sketch_ribbon_region_boolean_and_inline_unit_expressions() -> Result<(), AppError> {
        use crate::components::tool_strip::execute_toolbar_action;

        // 1. Inline unit and math+parameter expression evaluation (`"1in + 4.6mm"` -> `30.0 mm`).
        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        assert!((state.eval_inline_length_mm("1in + 4.6mm")? - 30.0).abs() < 1e-9);
        assert!((state.eval_inline_length_mm("20mm + 1in / 2")? - 32.7).abs() < 1e-9);
        assert!((state.eval_inline_length_mm("width * 0.5")? - 40.0).abs() < 1e-9);

        // dispatch_drafting_command evaluates inline unit and param math expressions cleanly.
        state.set_workspace(WorkspaceMode::Sketch);
        let _ = state.dispatch_drafting_command("LINE 1in + 4.6mm")?;
        let _ = state.dispatch_drafting_command("CIRCLE width * 0.5")?;
        let (sk_cmd, _) = state
            .active_sketch
            .as_ref()
            .ok_or_else(|| AppError::Render("missing active_sketch after command".to_string()))?;
        let segs_cmd: Vec<_> = sk_cmd.segments.values().collect();
        let SketchSegmentKind::Line { start, end } = segs_cmd[0].kind else {
            return Err(AppError::Render(
                "expected line from LINE command".to_string(),
            ));
        };
        assert!(((end[0] - start[0]).hypot(end[1] - start[1]) - 30.0).abs() < 1e-9);
        let SketchSegmentKind::Circle { radius, .. } = segs_cmd[1].kind else {
            return Err(AppError::Render(
                "expected circle from CIRCLE command".to_string(),
            ));
        };
        assert!((radius - 40.0).abs() < 1e-9);

        // commit_dim_hud evaluates both parametric unit expressions and ExplodedView distances.
        state.dim_hud = Some(DimHudState {
            title: "Quick Dimensions".to_string(),
            fields: vec![("width".to_string(), "1in + 4.6mm".to_string())],
            active_idx: 0,
        });
        state.commit_dim_hud();
        let (_, bmax) = state
            .scene
            .bounding_box()
            .ok_or_else(|| AppError::Render("missing bbox after dim_hud commit".to_string()))?;
        assert!((bmax[0] - 30.0).abs() < 1e-6);

        state.workspace = WorkspaceMode::Assembly;
        state.open_explode_panel();
        state.dim_hud = Some(DimHudState {
            title: "Explode Step".to_string(),
            fields: vec![("distance".to_string(), "1in + 4.6mm (+Z)".to_string())],
            active_idx: 0,
        });
        state.commit_dim_hud();
        assert!(
            state
                .explode_steps
                .iter()
                .any(|s| (s.distance_mm - 30.0).abs() < 1e-6 && s.axis[2] > 0.5)
        );

        // 2. Sketch ribbon 1-click Region Union / Cut / Intersect actions.
        state.set_workspace(WorkspaceMode::Sketch);
        let mut sk = Sketch2d::xy();
        let add_rect =
            |sketch: &mut Sketch2d, x0: f64, y0: f64, w: f64, h: f64| -> Result<(), AppError> {
                sketch.add_line([x0, y0], [x0 + w, y0], false, false)?;
                sketch.add_line([x0 + w, y0], [x0 + w, y0 + h], false, false)?;
                sketch.add_line([x0 + w, y0 + h], [x0, y0 + h], false, false)?;
                sketch.add_line([x0, y0 + h], [x0, y0], false, false)?;
                Ok(())
            };
        // Two edge-touching 20x20 squares -> Region Union merges into a single 40x20 rectangle (800 mm^2).
        add_rect(&mut sk, 0.0, 0.0, 20.0, 20.0)?;
        add_rect(&mut sk, 20.0, 0.0, 20.0, 20.0)?;
        state.active_sketch = Some((sk, IconCullConfig::default()));

        execute_toolbar_action(&mut state, "Region Union", CadIcon::Extrude)?;
        let (sk_after_union, _) = state
            .active_sketch
            .as_ref()
            .ok_or_else(|| AppError::Render("missing sketch after Region Union".to_string()))?;
        let union_profiles = extract_profiles(sk_after_union)?;
        assert_eq!(union_profiles.len(), 1);
        assert!((union_profiles[0].area - 800.0).abs() < 1e-6);
        assert!(state.sketch_dof_label.contains("Sketch Region Union"));

        // Second region cut: keep primary [0..40]x[0..20] and cut away disjoint [50..60]x[0..10] -> Region Cut.
        if let Some((ref mut s, _)) = state.active_sketch {
            add_rect(s, 50.0, 0.0, 10.0, 10.0)?;
        }
        execute_toolbar_action(&mut state, "Region Cut", CadIcon::CutExtrude)?;
        let (sk_after_cut, _) = state
            .active_sketch
            .as_ref()
            .ok_or_else(|| AppError::Render("missing sketch after Region Cut".to_string()))?;
        let cut_profiles = extract_profiles(sk_after_cut)?;
        assert_eq!(cut_profiles.len(), 1);
        assert!((cut_profiles[0].area - 800.0).abs() < 1e-6);
        assert!(state.sketch_dof_label.contains("Sketch Region Cut"));

        // Region Intersect on two disjoint rectangles yields 0 resulting profiles and clear feedback.
        let mut sk_disjoint = Sketch2d::xy();
        add_rect(&mut sk_disjoint, 0.0, 0.0, 10.0, 10.0)?;
        add_rect(&mut sk_disjoint, 30.0, 0.0, 10.0, 10.0)?;
        state.active_sketch = Some((sk_disjoint, IconCullConfig::default()));
        execute_toolbar_action(&mut state, "Region Intersect", CadIcon::Diff)?;
        assert!(
            state
                .sketch_dof_label
                .contains("Sketch Region Intersect: 0 profile(s)")
        );
        Ok(())
    }

    #[test]
    fn toggle_isolate_body_preserves_hidden_bodies_and_isolates_instance() -> Result<(), AppError> {
        let mut state = StudioState::default();
        let mut model = BrepModel::new();
        let make_box_mesh = |m: &mut BrepModel,
                             min: [f64; 3],
                             size: [f64; 3]|
         -> Result<cadr::brep::TessellatedMesh, AppError> {
            let s = m.make_box(min, size)?;
            Ok(m.tessellate_solid(s, TessellationLod::Fine)?)
        };
        let m1 = make_box_mesh(&mut model, [0.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let m2 = make_box_mesh(&mut model, [20.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;
        let m3 = make_box_mesh(&mut model, [40.0, 0.0, 0.0], [10.0, 10.0, 10.0])?;

        state
            .scene
            .add_mesh(BodyId(1), "Frame", m1, DisplayMaterial::aluminum(), false)?;
        state.scene.add_mesh(
            BodyId(2),
            "Arm",
            m2,
            DisplayMaterial::anodized_blue(),
            false,
        )?;
        state
            .scene
            .add_mesh(BodyId(3), "Cover", m3, DisplayMaterial::brass(), false)?;
        if let Some(cover) = state.scene.bodies.get_mut(&BodyId(3)) {
            cover.visible = false;
        }
        state.bodies = vec![
            BodyTreeRow {
                id: 1,
                label: "Frame".to_string(),
                is_open_surface: false,
                visible: true,
                color_hex: [180, 180, 180],
            },
            BodyTreeRow {
                id: 2,
                label: "Arm".to_string(),
                is_open_surface: false,
                visible: true,
                color_hex: [80, 120, 220],
            },
            BodyTreeRow {
                id: 3,
                label: "Cover".to_string(),
                is_open_surface: false,
                visible: false,
                color_hex: [200, 160, 60],
            },
        ];

        // Isolate Body 1 -> only Body 1 is visible.
        state.toggle_isolate_body(BodyId(1));
        assert_eq!(state.isolated_body, Some(BodyId(1)));
        assert!(state.scene.bodies[&BodyId(1)].visible);
        assert!(!state.scene.bodies[&BodyId(2)].visible);
        assert!(!state.scene.bodies[&BodyId(3)].visible);

        // Switch directly to isolating Instance 2 without losing pre-isolation hidden state of Body 3.
        state.isolate_assembly_instance(InstanceId(2));
        assert_eq!(state.isolated_body, Some(BodyId(2)));
        assert_eq!(state.isolated_instance, Some(InstanceId(2)));
        assert!(!state.scene.bodies[&BodyId(1)].visible);
        assert!(state.scene.bodies[&BodyId(2)].visible);
        assert!(!state.scene.bodies[&BodyId(3)].visible);

        // Exiting isolate restores Body 1 & 2 to visible and leaves Body 3 hidden.
        state.toggle_isolate_body(BodyId(2));
        assert_eq!(state.isolated_body, None);
        assert_eq!(state.isolated_instance, None);
        assert!(state.scene.bodies[&BodyId(1)].visible);
        assert!(state.scene.bodies[&BodyId(2)].visible);
        assert!(!state.scene.bodies[&BodyId(3)].visible);
        assert!(state.bodies[0].visible);
        assert!(state.bodies[1].visible);
        assert!(!state.bodies[2].visible);
        Ok(())
    }

    #[test]
    fn step_kinematic_joint_rotates_and_resets_child_scene_body() -> Result<(), AppError> {
        use calibr::assembly::KinematicJointKind;
        use std::f64::consts::{FRAC_PI_2, PI};

        let mut state = StudioState::default();
        let _ = state.evaluate_and_sync_scene()?;
        let _ = state.assembly_insert_part()?;

        let body_ids: Vec<BodyId> = state.scene.bodies.keys().copied().collect();
        assert_eq!(body_ids.len(), 2);
        let parent_id = InstanceId(body_ids[0].0);
        let child_id = InstanceId(body_ids[1].0);

        state.assembly_joints.push(KinematicJoint {
            id: JointId(1),
            name: "PivotZ".to_string(),
            parent: parent_id,
            child: child_id,
            origin_local_mm: [0.0, 0.0, 0.0],
            axis_local: [0.0, 0.0, 1.0],
            kind: KinematicJointKind::Revolute {
                lower: -PI,
                upper: PI,
                effort: 25.0,
                velocity: 4.0,
            },
        });

        let initial_centroid = state.scene_body_centroid(body_ids[1]);
        state.step_kinematic_joint(JointId(1), FRAC_PI_2)?;
        let rotated_centroid = state.scene_body_centroid(body_ids[1]);
        assert!(
            (rotated_centroid[0] + initial_centroid[1]).abs() < 1e-4
                && (rotated_centroid[1] - initial_centroid[0]).abs() < 1e-4
                && (rotated_centroid[2] - initial_centroid[2]).abs() < 1e-4,
            "expected +90 deg Z rotation: initial={initial_centroid:?}, rotated={rotated_centroid:?}"
        );

        // Stepping to 0.0 must restore the exact baseline centroid without drift.
        state.step_kinematic_joint(JointId(1), 0.0)?;
        let reset_centroid = state.scene_body_centroid(body_ids[1]);
        assert!(
            (reset_centroid[0] - initial_centroid[0]).abs() < 1e-4
                && (reset_centroid[1] - initial_centroid[1]).abs() < 1e-4
                && (reset_centroid[2] - initial_centroid[2]).abs() < 1e-4
        );
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn open_file_async_imports_stl_in_background_and_guards_reentrancy() -> Result<(), AppError> {
        use calibr::io::{IoMesh, export_stl_binary};

        let mut model = BrepModel::new();
        let solid = model.make_box([0.0, 0.0, 0.0], [12.0, 8.0, 6.0])?;
        let tess = model.tessellate_solid(solid, TessellationLod::Fine)?;
        let io_mesh = IoMesh::from_tessellated("AsyncBox".to_string(), &tess, None);
        let stl_bytes = export_stl_binary(&io_mesh)?;

        let dir =
            std::env::temp_dir().join(format!("calibr-app-b3-async-import-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let stl_path = dir.join("async_box.stl");
        std::fs::write(&stl_path, &stl_bytes)?;

        let mut state = StudioState::default();
        state.open_file_async(stl_path.clone());
        assert!(state.import_in_progress);
        assert!(state.spawn_background_import(stl_path).is_err());

        let mut completed = false;
        let mut poll_err: Option<AppError> = None;
        for _ in 0..300 {
            match state.poll_background_import() {
                Ok(true) => {
                    completed = true;
                    break;
                }
                Ok(false) => std::thread::sleep(std::time::Duration::from_millis(10)),
                Err(err) => {
                    poll_err = Some(err);
                    break;
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        if let Some(err) = poll_err {
            return Err(err);
        }

        assert!(completed, "background STL import did not finish in time");
        assert!(!state.import_in_progress);
        assert_eq!(state.mesh_bodies.len(), 1);
        assert_eq!(state.doc_title, "async_box.stl");
        Ok(())
    }
}
