//! Interactive pre-execution `ToolSetup` state, defaults, and Apply dispatch for multi-parameter tools.

use std::collections::BTreeSet;

use calibr::model::{BodyId, Dimension, Unit};
use serde::{Deserialize, Serialize};

use super::actions::parse_bool_flag;
use super::{InspectorPanel, StudioState};
use crate::error::AppError;

/// Tool category configured inside [`InspectorPanel::ToolSetup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ToolSetupKind {
    /// Linear body/feature pattern (`count`, `spacing`, `axis`, optional Direction 2).
    LinearPattern,
    /// Circular body/feature pattern (`count`, `angle`, `axis`).
    CircularPattern,
    /// Planar mirror (`plane` or picked B-Rep face).
    Mirror,
    /// ISO/ANSI Hole Wizard (`standard`, `size`, `fit`, `kind`, entry face/point).
    Hole,
    /// Multi-body boolean / Maker group (`Union`, `Cut`, `Intersect`).
    Boolean,
    /// Maker box primitive (`width`, `depth`, `height`).
    AddBox,
    /// 2D sketch corner fillet (`radius`).
    SketchFillet,
    /// 2D sketch chain offset (`distance`).
    SketchOffset,
    /// 2D sketch trim confirmation.
    SketchTrim,
    /// 2D sketch extend confirmation.
    SketchExtend,
    /// 2D sketch geometric constraint application.
    SketchConstraint,
    /// Open NURBS loft surface creation.
    SurfaceLoft,
    /// Open NURBS sweep surface creation.
    SurfaceSweep,
    /// Coons/Gordon boundary fill open surface creation.
    SurfaceBoundaryFill,
    /// Surface thicken to watertight solid (`thickness`).
    SurfaceThicken,
    /// Surface trim with cutting tool surface.
    SurfaceTrim,
    /// Surface UV boundary extension (`distance`).
    SurfaceExtend,
    /// Surface or solid face offset (`distance`).
    SurfaceOffset,
    /// Mesh rigid translation (`dx`, `dy`, `dz`).
    MeshMove,
    /// Mesh duplicate body confirmation.
    MeshCopy,
    /// Mesh uniform scale (`factor`).
    MeshScale,
    /// Mesh capped plane cut (`offset`, `axis`).
    MeshPlaneCut,
    /// Volume-preserving Taubin smoothing (`iterations`).
    MeshSmooth,
    /// Scan mesh weld/non-manifold repair.
    MeshRepair,
    /// QEM mesh decimation (`keep_ratio`).
    MeshDecimate,
    /// Analytic/NURBS B-Rep conversion from mesh.
    MeshConvertToBrep,
    /// Assembly component insertion.
    AssemblyInsert,
    /// Assembly mate solver (`Coincident`, `Concentric`, `Parallel`).
    AssemblyMate,
    /// Sheet-metal base flange (`width`, `depth`, `thickness`, `BendAllowanceModel`).
    SheetBaseFlange,
    /// Sheet-metal edge flange (`edge`, `length`, `angle`, `radius`, `direction`, `relief`).
    SheetEdgeFlange,
    /// Sheet-metal 180-degree hem (`edge`, `length`, `radius`, `direction`, `kind`, `gap`).
    SheetHem,
    /// Sheet-metal stepped offset bend-pair jog (`edge`, `offset`, `run`, `angle`, `radius`, `direction`).
    SheetJog,
    /// Sheet-metal contour flange (`sketch`/`points`, `width`, `thickness`, `radius`, `BendAllowanceModel`).
    SheetContourFlange,
    /// Sheet-metal flat-pattern unfold, 3D bend-line overlay, and DXF export.
    SheetUnfold,
}

impl ToolSetupKind {
    /// Human-readable inspector header title.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::LinearPattern => "Linear Pattern",
            Self::CircularPattern => "Circular Pattern",
            Self::Mirror => "Mirror Body",
            Self::Hole => "Hole Wizard",
            Self::Boolean => "Boolean Operation",
            Self::AddBox => "Box Primitive",
            Self::SketchFillet => "2D Fillet",
            Self::SketchOffset => "2D Offset",
            Self::SketchTrim => "2D Trim",
            Self::SketchExtend => "2D Extend",
            Self::SketchConstraint => "Sketch Constraint",
            Self::SurfaceLoft => "Loft Surface",
            Self::SurfaceSweep => "Sweep Surface",
            Self::SurfaceBoundaryFill => "Boundary Fill",
            Self::SurfaceThicken => "Thicken Surface",
            Self::SurfaceTrim => "Trim Surface",
            Self::SurfaceExtend => "Extend Surface",
            Self::SurfaceOffset => "Offset Surface",
            Self::MeshMove => "Move Mesh",
            Self::MeshCopy => "Copy Mesh",
            Self::MeshScale => "Scale Mesh",
            Self::MeshPlaneCut => "Plane Cut Mesh",
            Self::MeshSmooth => "Smooth Mesh",
            Self::MeshRepair => "Repair Scan Mesh",
            Self::MeshDecimate => "Decimate Mesh",
            Self::MeshConvertToBrep => "Convert Mesh to B-Rep",
            Self::AssemblyInsert => "Insert Assembly Component",
            Self::AssemblyMate => "Add Assembly Mate",
            Self::SheetBaseFlange => "Base Flange",
            Self::SheetEdgeFlange => "Edge Flange",
            Self::SheetHem => "Sheet Hem",
            Self::SheetJog => "Sheet Jog",
            Self::SheetContourFlange => "Contour Flange",
            Self::SheetUnfold => "Unfold Flat Pattern",
        }
    }
}

/// Interactive configuration payload for [`InspectorPanel::ToolSetup`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSetupState {
    /// Active tool operation kind.
    pub kind: ToolSetupKind,
    /// Live target context readout.
    pub target_summary: String,
    /// Primary expression or scalar value.
    pub primary_value: String,
    /// Secondary expression or scalar value.
    pub secondary_value: String,
    /// Tertiary expression or scalar value.
    pub tertiary_value: String,
    /// Active discrete mode option (`"Union"`, `"right"`, `"Coincident"`, etc.).
    pub mode: String,
    /// Active axis/plane option (`"X"`, `"Y"`, `"Z"`, `"YZ"`, etc.).
    pub axis: String,
    /// Last validation or execution error shown inline.
    pub error: Option<String>,
    /// Selected source/target body ID (`None` uses active body).
    pub source_body_id: Option<u64>,
    /// Display label for `source_body_id` collector chip.
    pub source_body_label: String,
    /// Optional feature IDs `(id, label)` to pattern/mirror at feature level.
    pub source_feature_ids: Vec<(u64, String)>,
    /// Picked B-Rep axis/direction `(origin_mm, dir, label)` for Dir 1 / Circular axis.
    pub axis_ref: Option<([f64; 3], [f64; 3], String)>,
    /// Picked B-Rep axis/direction `(origin_mm, dir, label)` for Dir 2.
    pub axis2_ref: Option<([f64; 3], [f64; 3], String)>,
    /// Picked B-Rep symmetry plane `(origin_mm, normal, label)` for Mirror.
    pub plane_ref: Option<([f64; 3], [f64; 3], String)>,
    /// Direction 2 enabled flag for `LinearPattern`.
    pub dir2_enabled: bool,
    /// Direction 2 instance count for `LinearPattern`.
    pub dir2_count: String,
    /// Direction 2 spacing in mm for `LinearPattern`.
    pub dir2_spacing: String,
    /// Direction 2 preset axis (`"X"`, `"Y"`, `"Z"`).
    pub dir2_axis: String,
    /// Comma-separated skipped instance indices (`"1"` or `"1:0, 2:1"`).
    pub skip_instances: String,
    /// Circular pattern equal-spacing flag (`true` divides total angle by `count`).
    pub equal_spacing: bool,
    /// Mirror keep-original toggle.
    pub keep_original: bool,
    /// Mirror merge-across-seam toggle.
    pub merge: bool,
    /// Picked entry face PTN anchor for `ToolSetupKind::Hole`.
    pub face_anchor: Option<String>,
    /// Display label for `face_anchor` chip.
    pub face_label: String,
    /// Picked 3D entry point for `ToolSetupKind::Hole`.
    pub point_mm: Option<[f64; 3]>,
    /// Display label for `point_mm` chip.
    pub point_label: String,
    /// Hole standard (`"ISO Metric"`, `"ANSI Unified"`, `"Custom"`).
    pub hole_standard: String,
    /// Hole kind (`"Clearance"`, `"Tapped"`, `"Counterbore"`, `"Countersink"`, `"Simple"`).
    pub hole_kind: String,
    /// Hole fastener size (`"M6"`, `"1/4-20"`, etc.).
    pub hole_size: String,
    /// Hole fit class (`"Close"`, `"Normal"`, `"Loose"`).
    pub hole_fit: String,
    /// Assembly insert hardware family (`"ISO 4762 SHCS"`, `"ASME B18.3 SHCS"`, etc.).
    pub assembly_insert_kind: String,
    /// Assembly fastener nominal size (`"M3"`..`"M16"` or `"#6-32"`..`"1/2-13"`).
    pub assembly_fastener_size: String,
    /// Assembly fastener length expression (`"20 mm"` or `"0.75 in"`).
    pub assembly_fastener_length: String,
    /// Optional `.calibr` / `.step` component path for `AssemblyInsert` (`"Part File"` mode).
    pub assembly_file_path: String,
    /// First mated body ID for `AssemblyMate`.
    pub mate_body_a: Option<u64>,
    /// Persistent PTN anchor string for `AssemblyMate` Entity A.
    pub mate_anchor_a: Option<String>,
    /// Display chip label for `AssemblyMate` Entity A.
    pub mate_label_a: String,
    /// Resolved local `(origin, axis)` frame for `AssemblyMate` Entity A.
    pub mate_frame_a: Option<([f64; 3], [f64; 3])>,
    /// Second mated body ID for `AssemblyMate`.
    pub mate_body_b: Option<u64>,
    /// Persistent PTN anchor string for `AssemblyMate` Entity B.
    pub mate_anchor_b: Option<String>,
    /// Display chip label for `AssemblyMate` Entity B.
    pub mate_label_b: String,
    /// Resolved local `(origin, axis)` frame for `AssemblyMate` Entity B.
    pub mate_frame_b: Option<([f64; 3], [f64; 3])>,
    /// Mate orientation flip toggle (`Coincident`, `Concentric`, `Distance`).
    pub mate_flipped: bool,
    /// Secondary scalar expression for transmission/cam/screw mates (`ratio`, `pitch`, etc.).
    pub mate_secondary_value: String,
    /// Live assembly DOF readout string displayed in `AssemblyMate`.
    pub mate_dof_summary: String,
    /// Picked multi-edge collector entries `(body_id, anchor, label)` for `SurfaceLoft` / `SurfaceBoundaryFill`.
    pub surface_edges: Vec<(u64, String, String)>,
    /// Selected sketch names for `SurfaceLoft` / `SurfaceSweep` / `SurfaceBoundaryFill`.
    pub surface_sketches: Vec<String>,
    /// Primary picked edge `(body_id, anchor, label, midpoint)` for `SurfaceSweep` / `SheetEdgeFlange` / `SheetHem` / `SheetJog`.
    pub tool_edge: Option<(u64, String, String, [f64; 3])>,
    /// Secondary picked edge `(body_id, anchor, label)` for `SurfaceSweep` rail.
    pub tool_edge2: Option<(u64, String, String)>,
    /// Second body ID for `SurfaceTrim` tool surface.
    pub tool_body2_id: Option<u64>,
    /// Picked second face PTN anchor for `SurfaceTrim`.
    pub face2_anchor: Option<String>,
    /// Display label for `face2_anchor` chip.
    pub face2_label: String,
    /// Surface boundary continuity order (`"G0"`, `"G1"`, `"G2"`).
    pub surface_continuity: String,
    /// Symmetric flag for `SurfaceThicken`.
    pub symmetric: bool,
    /// Keep target positive side flag for `SurfaceTrim`.
    pub trim_keep_target_positive: bool,
    /// Keep tool positive side flag for `SurfaceTrim`.
    pub trim_keep_tool_positive: bool,
    /// Append trimmed tool faces into target body for `SurfaceTrim`.
    pub trim_keep_tool: bool,
    /// Consume tool body after `SurfaceTrim`.
    pub trim_consume_tool: bool,
    /// Sheet-metal `BendAllowanceModel` label (`"K-Factor"`, `"DIN 6935"`, `"Bend Table (V-Die)"`).
    pub sheet_allowance_model: String,
    /// Sheet-metal K-factor expression (`"0.44"`).
    pub sheet_k_factor: String,
    /// Sheet-metal bend fold direction (`"Up"`, `"Down"`).
    pub sheet_direction: String,
    /// Sheet-metal corner relief kind (`"Tear"`, `"Mitered"`, `"RoundCorner"`, `"Obround"`, `"Rectangular"`).
    pub sheet_relief: String,
    /// Sheet-metal hem profile kind (`"Closed"`, `"Teardrop"`).
    pub sheet_hem_kind: String,
    /// Sheet-metal jog bend angle expression (`"45 deg"`).
    pub sheet_jog_angle: String,
    /// Selected sketch name for `SheetContourFlange`.
    pub sheet_sketch: String,
    /// Toggle 3D bend-line overlay on `SheetUnfold`.
    pub show_bend_lines: bool,
}

impl ToolSetupState {
    fn with_part_defaults(mut self) -> Self {
        self.source_body_id = None;
        self.source_body_label = String::new();
        self.source_feature_ids = Vec::new();
        self.axis_ref = None;
        self.axis2_ref = None;
        self.plane_ref = None;
        self.dir2_enabled = false;
        self.dir2_count = "2".to_string();
        self.dir2_spacing = "40 mm".to_string();
        self.dir2_axis = "Y".to_string();
        self.skip_instances = String::new();
        self.equal_spacing = true;
        self.keep_original = true;
        self.merge = true;
        self.face_anchor = None;
        self.face_label = String::new();
        self.point_mm = None;
        self.point_label = String::new();
        self.hole_standard = "ISO Metric".to_string();
        self.hole_kind = "Clearance".to_string();
        self.hole_size = "M6".to_string();
        self.hole_fit = "Normal".to_string();
        self.assembly_insert_kind = "ISO 4762 SHCS".to_string();
        self.assembly_fastener_size = "M8".to_string();
        self.assembly_fastener_length = "20 mm".to_string();
        self.assembly_file_path = String::new();
        self.mate_body_a = None;
        self.mate_anchor_a = None;
        self.mate_label_a = String::new();
        self.mate_frame_a = None;
        self.mate_body_b = None;
        self.mate_anchor_b = None;
        self.mate_label_b = String::new();
        self.mate_frame_b = None;
        self.mate_flipped = false;
        self.mate_secondary_value = "1.0".to_string();
        self.mate_dof_summary = "Ready (solve for live DOF)".to_string();
        self.surface_edges = Vec::new();
        self.surface_sketches = Vec::new();
        self.tool_edge = None;
        self.tool_edge2 = None;
        self.tool_body2_id = None;
        self.face2_anchor = None;
        self.face2_label = String::new();
        self.surface_continuity = "G2".to_string();
        self.symmetric = false;
        self.trim_keep_target_positive = true;
        self.trim_keep_tool_positive = true;
        self.trim_keep_tool = false;
        self.trim_consume_tool = true;
        self.sheet_allowance_model = "K-Factor".to_string();
        self.sheet_k_factor = "0.44".to_string();
        self.sheet_direction = "Up".to_string();
        self.sheet_relief = "Tear".to_string();
        self.sheet_hem_kind = "Closed".to_string();
        self.sheet_jog_angle = "45 deg".to_string();
        self.sheet_sketch = String::new();
        self.show_bend_lines = true;
        self
    }

    /// Builds default parameters and target summary for `kind`.
    #[must_use]
    pub fn defaults_for(kind: ToolSetupKind, target_summary: String) -> Self {
        let base = match kind {
            ToolSetupKind::LinearPattern => Self {
                kind,
                target_summary,
                primary_value: "2".to_string(),
                secondary_value: "40 mm".to_string(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: "X".to_string(),
                error: None,
                source_body_id: None,
                source_body_label: String::new(),
                source_feature_ids: Vec::new(),
                axis_ref: None,
                axis2_ref: None,
                plane_ref: None,
                dir2_enabled: false,
                dir2_count: "2".to_string(),
                dir2_spacing: "40 mm".to_string(),
                dir2_axis: "Y".to_string(),
                skip_instances: String::new(),
                equal_spacing: true,
                keep_original: true,
                merge: true,
                face_anchor: None,
                face_label: String::new(),
                point_mm: None,
                point_label: String::new(),
                hole_standard: "ISO Metric".to_string(),
                hole_kind: "Clearance".to_string(),
                hole_size: "M6".to_string(),
                hole_fit: "Normal".to_string(),
                assembly_insert_kind: "ISO 4762 SHCS".to_string(),
                assembly_fastener_size: "M8".to_string(),
                assembly_fastener_length: "20 mm".to_string(),
                assembly_file_path: String::new(),
                mate_body_a: None,
                mate_anchor_a: None,
                mate_label_a: String::new(),
                mate_frame_a: None,
                mate_body_b: None,
                mate_anchor_b: None,
                mate_label_b: String::new(),
                mate_frame_b: None,
                mate_flipped: false,
                mate_secondary_value: "1.0".to_string(),
                mate_dof_summary: "Ready (solve for live DOF)".to_string(),
                surface_edges: Vec::new(),
                surface_sketches: Vec::new(),
                tool_edge: None,
                tool_edge2: None,
                tool_body2_id: None,
                face2_anchor: None,
                face2_label: String::new(),
                surface_continuity: "G2".to_string(),
                symmetric: false,
                trim_keep_target_positive: true,
                trim_keep_tool_positive: true,
                trim_keep_tool: false,
                trim_consume_tool: true,
                sheet_allowance_model: "K-Factor".to_string(),
                sheet_k_factor: "0.44".to_string(),
                sheet_direction: "Up".to_string(),
                sheet_relief: "Tear".to_string(),
                sheet_hem_kind: "Closed".to_string(),
                sheet_jog_angle: "45 deg".to_string(),
                sheet_sketch: String::new(),
                show_bend_lines: true,
            },
            ToolSetupKind::CircularPattern => Self {
                kind,
                target_summary,
                primary_value: "4".to_string(),
                secondary_value: "360 deg".to_string(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: "Z".to_string(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::Hole => Self {
                kind,
                target_summary,
                primary_value: "6.6 mm".to_string(),
                secondary_value: "through".to_string(),
                tertiary_value: String::new(),
                mode: "Normal".to_string(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::Mirror => Self {
                kind,
                target_summary,
                primary_value: String::new(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: "YZ".to_string(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::Boolean => Self {
                kind,
                target_summary,
                primary_value: String::new(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: "Union".to_string(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::AddBox => Self {
                kind,
                target_summary,
                primary_value: "40 mm".to_string(),
                secondary_value: "30 mm".to_string(),
                tertiary_value: "20 mm".to_string(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SketchFillet => Self {
                kind,
                target_summary,
                primary_value: "3 mm".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SketchOffset => Self {
                kind,
                target_summary,
                primary_value: "4 mm".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SurfaceThicken => Self {
                kind,
                target_summary,
                primary_value: "2 mm".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SurfaceExtend => Self {
                kind,
                target_summary,
                primary_value: "10 mm".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: "u_max".to_string(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SurfaceOffset => Self {
                kind,
                target_summary,
                primary_value: "2 mm".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SurfaceBoundaryFill => Self {
                kind,
                target_summary,
                primary_value: "0.01 mm".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SurfaceTrim => Self {
                kind,
                target_summary,
                primary_value: "0.01 mm".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::MeshMove => Self {
                kind,
                target_summary,
                primary_value: "10 mm".to_string(),
                secondary_value: "0 mm".to_string(),
                tertiary_value: "0 mm".to_string(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::MeshScale => Self {
                kind,
                target_summary,
                primary_value: "1.1".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::MeshPlaneCut => Self {
                kind,
                target_summary,
                primary_value: "0 mm".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: "Z".to_string(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::MeshSmooth => Self {
                kind,
                target_summary,
                primary_value: "3".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::MeshDecimate => Self {
                kind,
                target_summary,
                primary_value: "0.5".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::AssemblyInsert => Self {
                kind,
                target_summary,
                primary_value: "20 mm".to_string(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: "ISO/ANSI Fastener".to_string(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::AssemblyMate => Self {
                kind,
                target_summary,
                primary_value: "0 mm".to_string(),
                secondary_value: "1.0".to_string(),
                tertiary_value: String::new(),
                mode: "Coincident".to_string(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SheetBaseFlange => Self {
                kind,
                target_summary,
                primary_value: "100 mm".to_string(),
                secondary_value: "60 mm".to_string(),
                tertiary_value: "2 mm".to_string(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SheetEdgeFlange => Self {
                kind,
                target_summary,
                primary_value: "25 mm".to_string(),
                secondary_value: "90 deg".to_string(),
                tertiary_value: "2 mm".to_string(),
                mode: "right".to_string(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SheetHem => Self {
                kind,
                target_summary,
                primary_value: "12 mm".to_string(),
                secondary_value: "0.5 mm".to_string(),
                tertiary_value: "0.5 mm".to_string(),
                mode: "right".to_string(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SheetJog => Self {
                kind,
                target_summary,
                primary_value: "10 mm".to_string(),
                secondary_value: "20 mm".to_string(),
                tertiary_value: "2 mm".to_string(),
                mode: "right".to_string(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SheetContourFlange => Self {
                kind,
                target_summary,
                primary_value: "40 mm".to_string(),
                secondary_value: "2 mm".to_string(),
                tertiary_value: "2 mm".to_string(),
                mode: String::new(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SketchConstraint => Self {
                kind,
                target_summary,
                primary_value: String::new(),
                secondary_value: String::new(),
                tertiary_value: String::new(),
                mode: "Horizontal".to_string(),
                axis: String::new(),
                error: None,
                ..Self::empty_shell(kind, String::new())
            },
            ToolSetupKind::SketchTrim
            | ToolSetupKind::SketchExtend
            | ToolSetupKind::SurfaceLoft
            | ToolSetupKind::SurfaceSweep
            | ToolSetupKind::MeshCopy
            | ToolSetupKind::MeshRepair
            | ToolSetupKind::MeshConvertToBrep
            | ToolSetupKind::SheetUnfold => Self::empty_shell(kind, target_summary),
        };
        Self {
            target_summary: base.target_summary.clone(),
            ..base.with_part_defaults()
        }
    }

    fn empty_shell(kind: ToolSetupKind, target_summary: String) -> Self {
        Self {
            kind,
            target_summary,
            primary_value: String::new(),
            secondary_value: String::new(),
            tertiary_value: String::new(),
            mode: String::new(),
            axis: String::new(),
            error: None,
            source_body_id: None,
            source_body_label: String::new(),
            source_feature_ids: Vec::new(),
            axis_ref: None,
            axis2_ref: None,
            plane_ref: None,
            dir2_enabled: false,
            dir2_count: "2".to_string(),
            dir2_spacing: "40 mm".to_string(),
            dir2_axis: "Y".to_string(),
            skip_instances: String::new(),
            equal_spacing: true,
            keep_original: true,
            merge: true,
            face_anchor: None,
            face_label: String::new(),
            point_mm: None,
            point_label: String::new(),
            hole_standard: "ISO Metric".to_string(),
            hole_kind: "Clearance".to_string(),
            hole_size: "M6".to_string(),
            hole_fit: "Normal".to_string(),
            assembly_insert_kind: "ISO 4762 SHCS".to_string(),
            assembly_fastener_size: "M8".to_string(),
            assembly_fastener_length: "20 mm".to_string(),
            assembly_file_path: String::new(),
            mate_body_a: None,
            mate_anchor_a: None,
            mate_label_a: String::new(),
            mate_frame_a: None,
            mate_body_b: None,
            mate_anchor_b: None,
            mate_label_b: String::new(),
            mate_frame_b: None,
            mate_flipped: false,
            mate_secondary_value: "1.0".to_string(),
            mate_dof_summary: "Ready (solve for live DOF)".to_string(),
            surface_edges: Vec::new(),
            surface_sketches: Vec::new(),
            tool_edge: None,
            tool_edge2: None,
            tool_body2_id: None,
            face2_anchor: None,
            face2_label: String::new(),
            surface_continuity: "G2".to_string(),
            symmetric: false,
            trim_keep_target_positive: true,
            trim_keep_tool_positive: true,
            trim_keep_tool: false,
            trim_consume_tool: true,
            sheet_allowance_model: "K-Factor".to_string(),
            sheet_k_factor: "0.44".to_string(),
            sheet_direction: "Up".to_string(),
            sheet_relief: "Tear".to_string(),
            sheet_hem_kind: "Closed".to_string(),
            sheet_jog_angle: "45 deg".to_string(),
            sheet_sketch: String::new(),
            show_bend_lines: true,
        }
    }
}

impl StudioState {
    /// Opens [`InspectorPanel::ToolSetup`] pre-populated for `kind` without mutating document geometry.
    pub fn open_tool_setup(&mut self, kind: ToolSetupKind) {
        self.text_input_focused = false;
        if self.exploded_view || self.inspector == InspectorPanel::ExplodedView {
            self.close_explode_panel();
        }
        let target_body = self.active_body_id();
        let active_body_count = self.bodies.len();
        let open_surface_count = self.bodies.iter().filter(|b| b.is_open_surface).count();
        let mesh_count = self.mesh_bodies.len();
        let sketch_segs = self
            .active_sketch
            .as_ref()
            .map_or(0, |(sk, _)| sk.segments.len());

        let target_summary = match kind {
            ToolSetupKind::LinearPattern
            | ToolSetupKind::CircularPattern
            | ToolSetupKind::Mirror
            | ToolSetupKind::Hole => {
                format!(
                    "Target Body {} ({active_body_count} body/bodies)",
                    target_body.0
                )
            }
            ToolSetupKind::Boolean => {
                format!("Bodies available: {active_body_count}")
            }
            ToolSetupKind::AddBox => {
                format!("New solid body ({active_body_count} existing)")
            }
            ToolSetupKind::SketchFillet
            | ToolSetupKind::SketchOffset
            | ToolSetupKind::SketchTrim
            | ToolSetupKind::SketchExtend => {
                format!("Active sketch: {sketch_segs} segments")
            }
            ToolSetupKind::SketchConstraint => {
                format!(
                    "Selected segments: {} ({sketch_segs} total)",
                    self.selected_sketch_segments.len()
                )
            }
            ToolSetupKind::SurfaceLoft
            | ToolSetupKind::SurfaceSweep
            | ToolSetupKind::SurfaceBoundaryFill => {
                format!("Open NURBS surfaces: {open_surface_count}")
            }
            ToolSetupKind::SurfaceThicken
            | ToolSetupKind::SurfaceTrim
            | ToolSetupKind::SurfaceExtend
            | ToolSetupKind::SurfaceOffset => {
                if open_surface_count > 0 {
                    format!("{open_surface_count} open surface body(s)")
                } else {
                    format!("Target Body {} ({active_body_count} bodies)", target_body.0)
                }
            }
            ToolSetupKind::MeshMove
            | ToolSetupKind::MeshCopy
            | ToolSetupKind::MeshScale
            | ToolSetupKind::MeshPlaneCut
            | ToolSetupKind::MeshSmooth
            | ToolSetupKind::MeshRepair
            | ToolSetupKind::MeshDecimate
            | ToolSetupKind::MeshConvertToBrep => {
                format!("Loaded scan meshes: {mesh_count}")
            }
            ToolSetupKind::AssemblyInsert | ToolSetupKind::AssemblyMate => {
                format!("Assembly bodies: {active_body_count}")
            }
            ToolSetupKind::SheetBaseFlange | ToolSetupKind::SheetContourFlange => {
                format!("New sheet-metal base ({active_body_count} bodies)")
            }
            ToolSetupKind::SheetEdgeFlange
            | ToolSetupKind::SheetHem
            | ToolSetupKind::SheetJog
            | ToolSetupKind::SheetUnfold => {
                format!("Sheet body {} ({active_body_count} bodies)", target_body.0)
            }
        };

        let mut setup = ToolSetupState::defaults_for(kind, target_summary);
        if matches!(
            kind,
            ToolSetupKind::LinearPattern
                | ToolSetupKind::CircularPattern
                | ToolSetupKind::Mirror
                | ToolSetupKind::Hole
                | ToolSetupKind::SurfaceExtend
                | ToolSetupKind::SurfaceThicken
                | ToolSetupKind::SurfaceOffset
                | ToolSetupKind::SheetEdgeFlange
                | ToolSetupKind::SheetHem
                | ToolSetupKind::SheetJog
                | ToolSetupKind::SheetUnfold
        ) && active_body_count > 0
        {
            let preferred_bid = if matches!(
                kind,
                ToolSetupKind::SurfaceExtend | ToolSetupKind::SurfaceThicken
            ) {
                self.bodies
                    .iter()
                    .find(|b| b.is_open_surface)
                    .map(|b| BodyId(b.id))
                    .unwrap_or(target_body)
            } else {
                target_body
            };
            setup.source_body_id = Some(preferred_bid.0);
            setup.source_body_label = format!("Body {}", preferred_bid.0);
        }
        if kind == ToolSetupKind::SurfaceTrim {
            let open_ids: Vec<u64> = self
                .bodies
                .iter()
                .filter(|b| b.is_open_surface)
                .map(|b| b.id)
                .collect();
            if let Some(&first_open) = open_ids.first() {
                setup.source_body_id = Some(first_open);
                setup.source_body_label = format!("Body {first_open}");
            }
            if let Some(&second_open) = open_ids.get(1) {
                setup.tool_body2_id = Some(second_open);
            }
        }
        if kind == ToolSetupKind::SheetContourFlange
            && let Some(first_sk) = self
                .history
                .doc
                .features()
                .iter()
                .rev()
                .find(|f| f.kind.eq_ignore_ascii_case("sketch"))
        {
            setup.sheet_sketch = first_sk.name.clone();
        }
        if kind == ToolSetupKind::LinearPattern {
            let (bmin, bmax) = self
                .scene
                .bounding_box()
                .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
            let spacing = ((bmax[0] - bmin[0]) + 12.0).max(24.0);
            setup.secondary_value = format!("{spacing:.1} mm");
        }
        if kind == ToolSetupKind::AssemblyMate {
            setup.mate_dof_summary = if self.assembly_mates.is_empty() {
                format!(
                    "{} bodies · {} mates active",
                    active_body_count,
                    self.assembly_mates.len()
                )
            } else {
                self.sketch_dof_label.clone()
            };
        }
        self.active_part_collector = None;
        self.inspector = InspectorPanel::ToolSetup(Box::new(setup));
        self.toast = Some((
            false,
            format!("{}: configure and click Apply", kind.title()),
        ));
    }

    /// Updates one parameter on the active [`InspectorPanel::ToolSetup`] configuration without
    /// mutating document geometry until [`StudioState::apply_tool_setup`] executes.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no `ToolSetup` inspector is open, `param` is unknown, or `value` is invalid.
    pub fn set_tool_setup_param(&mut self, param: &str, value: &str) -> Result<(), AppError> {
        let kind = match self.inspector {
            InspectorPanel::ToolSetup(ref setup) => setup.kind,
            _ => return Err(AppError::Cli("no tool setup panel is active".to_owned())),
        };
        let key = param.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        let trimmed = value.trim();

        let resolved_body = match (kind, key.as_str()) {
            (ToolSetupKind::AssemblyMate, "part_a" | "entity_a" | "body_a")
            | (ToolSetupKind::AssemblyMate, "part_b" | "entity_b" | "body_b")
            | (_, "source_body" | "target_body" | "body_id") => {
                if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
                    Some(None)
                } else {
                    Some(Some(self.resolve_tool_body_ref(trimmed)?))
                }
            }
            _ => None,
        };

        let InspectorPanel::ToolSetup(ref mut setup) = self.inspector else {
            return Err(AppError::Cli("no tool setup panel is active".to_owned()));
        };

        match kind {
            ToolSetupKind::AssemblyInsert => match key.as_str() {
                "source" | "insert_source" => {
                    setup.mode = canonical_insert_source(trimmed)?;
                }
                "hw_kind" | "hardware_kind" | "catalog" | "assembly_insert_kind" => {
                    if trimmed.is_empty() {
                        return Err(AppError::Cli("hw_kind must not be empty".to_owned()));
                    }
                    let next_kind = canonical_hardware_kind(trimmed);
                    let next_asme = next_kind.starts_with("ASME");
                    let was_asme = setup.assembly_insert_kind.starts_with("ASME");
                    setup.assembly_insert_kind = next_kind;
                    if next_asme && !was_asme {
                        setup.assembly_fastener_size = "1/4-20".to_string();
                        setup.assembly_fastener_length = "0.75 in".to_string();
                    } else if !next_asme && was_asme {
                        setup.assembly_fastener_size = "M8".to_string();
                        setup.assembly_fastener_length = "20 mm".to_string();
                    }
                }
                "hw_size" | "size" | "fastener_size" | "assembly_fastener_size" => {
                    if trimmed.is_empty() {
                        return Err(AppError::Cli("hw_size must not be empty".to_owned()));
                    }
                    setup.assembly_fastener_size = trimmed.to_owned();
                }
                "fastener_length" | "length" | "hw_len" | "assembly_fastener_length" => {
                    if trimmed.is_empty() {
                        return Err(AppError::Cli(
                            "fastener_length must not be empty".to_owned(),
                        ));
                    }
                    setup.assembly_fastener_length = trimmed.to_owned();
                }
                "file_path" | "part_file" | "assembly_file_path" => {
                    setup.assembly_file_path = trimmed.to_owned();
                }
                "mode" => {
                    setup.mode = canonical_insert_source(trimmed)?;
                }
                _ => {
                    return Err(AppError::Cli(format!(
                        "unknown AssemblyInsert ToolSetup parameter '{param}'"
                    )));
                }
            },
            ToolSetupKind::AssemblyMate => match key.as_str() {
                "mate_kind" | "kind" | "mode" => {
                    let next_kind = canonical_mate_kind(trimmed)?;
                    if !setup.mode.eq_ignore_ascii_case(&next_kind) {
                        match next_kind.to_ascii_lowercase().as_str() {
                            "angle" => setup.primary_value = "45 deg".to_string(),
                            "gear" => setup.primary_value = "2.0".to_string(),
                            "distance" | "slot" | "cam" | "width" | "rackandpinion" | "screw" => {
                                setup.primary_value = "10 mm".to_string();
                            }
                            _ => setup.primary_value = "0 mm".to_string(),
                        }
                    }
                    setup.mode = next_kind;
                }
                "part_a" | "entity_a" | "body_a" => {
                    match resolved_body.unwrap_or(None) {
                        Some((bid, label)) => {
                            setup.mate_body_a = Some(bid);
                            setup.mate_label_a = label;
                        }
                        None => {
                            setup.mate_body_a = None;
                            setup.mate_label_a.clear();
                        }
                    }
                    setup.mate_anchor_a = None;
                    setup.mate_frame_a = None;
                }
                "part_b" | "entity_b" | "body_b" => {
                    match resolved_body.unwrap_or(None) {
                        Some((bid, label)) => {
                            setup.mate_body_b = Some(bid);
                            setup.mate_label_b = label;
                        }
                        None => {
                            setup.mate_body_b = None;
                            setup.mate_label_b.clear();
                        }
                    }
                    setup.mate_anchor_b = None;
                    setup.mate_frame_b = None;
                }
                "flipped" | "flip" | "mate_flipped" => {
                    setup.mate_flipped = parse_bool_flag(trimmed)?;
                }
                "value" | "offset" | "offset_mm" | "primary" | "primary_value" => {
                    setup.primary_value = trimmed.to_owned();
                }
                "secondary" | "secondary_value" => {
                    setup.mate_secondary_value = trimmed.to_owned();
                }
                _ => {
                    return Err(AppError::Cli(format!(
                        "unknown AssemblyMate ToolSetup parameter '{param}'"
                    )));
                }
            },
            _ => match key.as_str() {
                "primary" | "primary_value" => setup.primary_value = value.to_owned(),
                "secondary" | "secondary_value" => setup.secondary_value = value.to_owned(),
                "tertiary" | "tertiary_value" => setup.tertiary_value = value.to_owned(),
                "mode" => setup.mode = value.to_owned(),
                "axis" => setup.axis = value.to_owned(),
                "source_body" | "target_body" | "body_id" => match resolved_body.unwrap_or(None) {
                    Some((bid, label)) => {
                        setup.source_body_id = Some(bid);
                        setup.source_body_label = label;
                    }
                    None => {
                        setup.source_body_id = None;
                        setup.source_body_label.clear();
                    }
                },
                "dir2_enabled" => setup.dir2_enabled = parse_bool_flag(trimmed)?,
                "dir2_count" => setup.dir2_count = value.to_owned(),
                "dir2_spacing" => setup.dir2_spacing = value.to_owned(),
                "dir2_axis" => setup.dir2_axis = value.to_owned(),
                "skip_instances" => setup.skip_instances = value.to_owned(),
                "equal_spacing" => setup.equal_spacing = parse_bool_flag(trimmed)?,
                "keep_original" => setup.keep_original = parse_bool_flag(trimmed)?,
                "merge" => setup.merge = parse_bool_flag(trimmed)?,
                "symmetric" => setup.symmetric = parse_bool_flag(trimmed)?,
                "hole_standard" => setup.hole_standard = value.to_owned(),
                "hole_kind" => setup.hole_kind = value.to_owned(),
                "hole_size" => setup.hole_size = value.to_owned(),
                "hole_fit" => setup.hole_fit = value.to_owned(),
                "surface_continuity" => setup.surface_continuity = value.to_owned(),
                "sheet_allowance_model" => setup.sheet_allowance_model = value.to_owned(),
                "sheet_k_factor" => setup.sheet_k_factor = value.to_owned(),
                "sheet_direction" => setup.sheet_direction = value.to_owned(),
                "sheet_relief" => setup.sheet_relief = value.to_owned(),
                "sheet_hem_kind" => setup.sheet_hem_kind = value.to_owned(),
                "sheet_jog_angle" => setup.sheet_jog_angle = value.to_owned(),
                "sheet_sketch" => setup.sheet_sketch = value.to_owned(),
                "show_bend_lines" => setup.show_bend_lines = parse_bool_flag(trimmed)?,
                _ => {
                    return Err(AppError::Cli(format!(
                        "unknown ToolSetup parameter '{param}' for {}",
                        kind.title()
                    )));
                }
            },
        }
        setup.error = None;
        self.bump_sketch_revision();
        Ok(())
    }

    fn resolve_tool_body_ref(&self, raw: &str) -> Result<(u64, String), AppError> {
        let trimmed = raw.trim();
        let norm = trimmed.to_ascii_lowercase();
        let stripped_body = norm
            .strip_prefix("body ")
            .or_else(|| norm.strip_prefix('#'))
            .unwrap_or(&norm)
            .trim();
        if let Ok(num_id) = stripped_body.parse::<u64>() {
            let label = self
                .assembly_components
                .get(&BodyId(num_id))
                .map(|c| c.name.clone())
                .or_else(|| {
                    self.scene
                        .bodies
                        .get(&BodyId(num_id))
                        .map(|b| b.name.clone())
                })
                .or_else(|| {
                    self.bodies
                        .iter()
                        .find(|b| b.id == num_id)
                        .map(|b| b.label.clone())
                });
            if let Some(lbl) = label {
                return Ok((num_id, lbl));
            }
        }
        for (&bid, rec) in &self.assembly_components {
            if rec.name.to_ascii_lowercase() == norm || rec.part_number.to_ascii_lowercase() == norm
            {
                return Ok((bid.0, rec.name.clone()));
            }
        }
        for row in &self.bodies {
            if row.label.to_ascii_lowercase() == norm {
                return Ok((row.id, row.label.clone()));
            }
        }
        for (&bid, sb) in &self.scene.bodies {
            if sb.name.to_ascii_lowercase() == norm {
                return Ok((bid.0, sb.name.clone()));
            }
        }
        Err(AppError::Cli(format!(
            "unknown body/component reference '{raw}'"
        )))
    }

    /// Executes the active [`InspectorPanel::ToolSetup`] configuration via CST patches or tool ops.
    ///
    /// # Errors
    ///
    /// Returns [`AppError`] if no `ToolSetup` inspector is open, expressions are invalid, or the tool fails.
    pub fn apply_tool_setup(&mut self) -> Result<(), AppError> {
        let InspectorPanel::ToolSetup(setup) = self.inspector.clone() else {
            return Err(AppError::Cli("no tool setup panel is active".to_owned()));
        };

        let result = self.execute_tool_setup(&setup);
        match result {
            Ok(()) => {
                self.active_part_collector = None;
                self.inspector = InspectorPanel::Hidden;
                Ok(())
            }
            Err(err) => {
                if let InspectorPanel::ToolSetup(ref mut active) = self.inspector {
                    active.error = Some(err.to_string());
                }
                self.toast = Some((true, format!("{err}")));
                Err(err)
            }
        }
    }

    /// Cancels [`InspectorPanel::ToolSetup`] without modifying document geometry.
    pub fn cancel_tool_setup(&mut self) {
        if matches!(self.inspector, InspectorPanel::ToolSetup(_)) {
            self.active_part_collector = None;
            self.inspector = InspectorPanel::Hidden;
            self.text_input_focused = false;
        }
    }

    fn execute_tool_setup(&mut self, setup: &ToolSetupState) -> Result<(), AppError> {
        match setup.kind {
            ToolSetupKind::LinearPattern => {
                let count_val = self.eval_inline_expr(
                    &setup.primary_value,
                    Some(Dimension::DIMENSIONLESS),
                    Unit::Dimensionless,
                )?;
                let count = count_val.round().clamp(2.0, 64.0) as usize;
                let spacing_mm = self.eval_inline_length_mm(&setup.secondary_value)?.max(0.1);
                let dir = if let Some((_, d, _)) = &setup.axis_ref {
                    *d
                } else {
                    match setup.axis.trim().to_ascii_uppercase().as_str() {
                        "Y" => [0.0, 1.0, 0.0],
                        "Z" => [0.0, 0.0, 1.0],
                        _ => [1.0, 0.0, 0.0],
                    }
                };
                let dir2 = if setup.dir2_enabled {
                    let c2 = self
                        .eval_inline_expr(
                            &setup.dir2_count,
                            Some(Dimension::DIMENSIONLESS),
                            Unit::Dimensionless,
                        )?
                        .round()
                        .clamp(1.0, 64.0) as usize;
                    let s2 = self.eval_inline_length_mm(&setup.dir2_spacing)?.max(0.1);
                    let d2 = if let Some((_, d, _)) = &setup.axis2_ref {
                        *d
                    } else {
                        match setup.dir2_axis.trim().to_ascii_uppercase().as_str() {
                            "X" => [1.0, 0.0, 0.0],
                            "Z" => [0.0, 0.0, 1.0],
                            _ => [0.0, 1.0, 0.0],
                        }
                    };
                    Some((c2, s2, d2))
                } else {
                    None
                };
                let src_fids: Vec<u64> =
                    setup.source_feature_ids.iter().map(|(id, _)| *id).collect();
                let _ = self.append_linear_pattern_feature_full(
                    setup.source_body_id.map(BodyId),
                    count,
                    spacing_mm,
                    dir,
                    dir2,
                    &setup.skip_instances,
                    &src_fids,
                )?;
            }
            ToolSetupKind::CircularPattern => {
                let count_val = self.eval_inline_expr(
                    &setup.primary_value,
                    Some(Dimension::DIMENSIONLESS),
                    Unit::Dimensionless,
                )?;
                let count = count_val.round().clamp(2.0, 64.0) as usize;
                let angle_raw = setup.secondary_value.trim().replace('°', " deg");
                let angle_deg = self
                    .eval_inline_expr(&angle_raw, Some(Dimension::ANGLE), Unit::Deg)?
                    .clamp(-360.0, 360.0);
                let step_angle_deg = if setup.equal_spacing {
                    if (angle_deg.abs() - 360.0).abs() <= 1e-6 {
                        angle_deg / (count as f64)
                    } else {
                        angle_deg / ((count - 1) as f64)
                    }
                } else {
                    angle_deg
                };
                let (axis_origin, axis_dir) = if let Some((orig, dir, _)) = &setup.axis_ref {
                    (*orig, *dir)
                } else {
                    let dir = match setup.axis.trim().to_ascii_uppercase().as_str() {
                        "X" => [1.0, 0.0, 0.0],
                        "Y" => [0.0, 1.0, 0.0],
                        _ => [0.0, 0.0, 1.0],
                    };
                    ([0.0, 0.0, 0.0], dir)
                };
                let src_fids: Vec<u64> =
                    setup.source_feature_ids.iter().map(|(id, _)| *id).collect();
                let _ = self.append_circular_pattern_feature_with(
                    setup.source_body_id.map(BodyId),
                    count,
                    angle_deg,
                    Some(step_angle_deg),
                    axis_origin,
                    axis_dir,
                    &setup.skip_instances,
                    &src_fids,
                )?;
            }
            ToolSetupKind::Mirror => {
                let src_fids: Vec<u64> =
                    setup.source_feature_ids.iter().map(|(id, _)| *id).collect();
                if let Some((orig, norm, _)) = &setup.plane_ref {
                    let _ = self.append_mirror_feature_with(
                        setup.source_body_id.map(BodyId),
                        Some((*orig, *norm)),
                        "yz",
                        setup.keep_original,
                        setup.merge,
                        &src_fids,
                    )?;
                } else {
                    let plane = match setup.axis.trim().to_ascii_lowercase().as_str() {
                        "xy" => "xy",
                        "xz" => "xz",
                        _ => "yz",
                    };
                    let _ = self.append_mirror_feature_with(
                        setup.source_body_id.map(BodyId),
                        None,
                        plane,
                        setup.keep_original,
                        setup.merge,
                        &src_fids,
                    )?;
                }
            }
            ToolSetupKind::Hole => {
                let diameter_mm = self.eval_inline_length_mm(&setup.primary_value)?.max(0.2);
                let depth_str = if setup.secondary_value.trim().is_empty()
                    || setup.secondary_value.trim().eq_ignore_ascii_case("through")
                {
                    None
                } else {
                    Some(self.eval_inline_length_mm(&setup.secondary_value)?.max(0.2))
                };
                let _ = self.append_standard_hole_feature(
                    setup.source_body_id.map(BodyId),
                    setup.face_anchor.as_deref(),
                    setup.point_mm,
                    &setup.hole_standard,
                    &setup.hole_kind,
                    &setup.hole_size,
                    &setup.hole_fit,
                    diameter_mm,
                    depth_str,
                )?;
            }
            ToolSetupKind::Boolean => {
                let op = match setup.mode.trim().to_ascii_lowercase().as_str() {
                    "" | "union" | "add" | "fuse" => "union",
                    "cut" | "difference" | "diff" | "subtract" => "cut",
                    "intersect" | "intersection" | "common" => "intersect",
                    other => {
                        return Err(AppError::Cli(format!("unsupported boolean mode `{other}`")));
                    }
                };
                let bodies = self.available_boolean_body_ids();
                if bodies.len() >= 2 {
                    let (target_body, tool_body) = self.resolve_boolean_body_pair(&bodies);
                    let _ = self.append_boolean_feature(op, target_body, tool_body)?;
                } else if op == "union" {
                    let _ = self.group_maker_selection()?;
                } else {
                    return Err(AppError::Cli(format!(
                        "Boolean `{}` requires at least 2 bodies (found {})",
                        setup.mode.trim(),
                        bodies.len()
                    )));
                }
            }
            ToolSetupKind::AddBox => {
                let w = self.eval_inline_length_mm(&setup.primary_value)?.max(0.5);
                let d = self.eval_inline_length_mm(&setup.secondary_value)?.max(0.5);
                let h = self.eval_inline_length_mm(&setup.tertiary_value)?.max(0.5);
                let _ = self.append_maker_box_with(w, d, h)?;
            }
            ToolSetupKind::SketchFillet => {
                let r = self.eval_inline_length_mm(&setup.primary_value)?.max(0.1);
                self.sketch_fillet_2d(r)?;
            }
            ToolSetupKind::SketchOffset => {
                let dist = self.eval_inline_length_mm(&setup.primary_value)?;
                self.sketch_offset(dist)?;
            }
            ToolSetupKind::SketchTrim => {
                self.sketch_trim()?;
            }
            ToolSetupKind::SketchExtend => {
                self.sketch_extend()?;
            }
            ToolSetupKind::SketchConstraint => {
                let _ = self.apply_constraint_to_selected_segments(&setup.mode)?;
            }
            ToolSetupKind::SurfaceLoft => {
                let edges: Vec<(u64, String)> = setup
                    .surface_edges
                    .iter()
                    .map(|(bid, a, _)| (*bid, a.clone()))
                    .collect();
                let _ = self.surface_loft_from_refs(
                    &edges,
                    &setup.surface_sketches,
                    &setup.surface_continuity,
                )?;
            }
            ToolSetupKind::SurfaceSweep => {
                let profile_edge = setup
                    .tool_edge
                    .as_ref()
                    .map(|(bid, a, _, _)| (*bid, a.as_str()));
                let rail_edge = setup
                    .tool_edge2
                    .as_ref()
                    .map(|(bid, a, _)| (*bid, a.as_str()));
                let p_sk = setup.surface_sketches.first().map(String::as_str);
                let r_sk = setup.surface_sketches.get(1).map(String::as_str);
                let _ = self.surface_sweep_from_refs(
                    profile_edge,
                    p_sk,
                    rail_edge,
                    r_sk,
                    None,
                    &setup.surface_continuity,
                )?;
            }
            ToolSetupKind::SurfaceBoundaryFill => {
                let edges: Vec<(u64, String)> = setup
                    .surface_edges
                    .iter()
                    .map(|(bid, a, _)| (*bid, a.clone()))
                    .collect();
                let tol = if setup.primary_value.trim().is_empty() {
                    0.01
                } else {
                    self.eval_inline_length_mm(&setup.primary_value)?.max(1e-4)
                };
                let _ = self.surface_boundary_fill_from_refs(
                    setup.source_body_id.map(BodyId),
                    &edges,
                    &setup.surface_sketches,
                    &setup.surface_continuity,
                    tol,
                )?;
            }
            ToolSetupKind::SurfaceThicken => {
                let thickness = self.eval_inline_length_mm(&setup.primary_value)?.max(0.05);
                let _ = self.surface_thicken_with(
                    setup.source_body_id.map(BodyId),
                    thickness,
                    setup.symmetric,
                )?;
            }
            ToolSetupKind::SurfaceTrim => {
                let target_body = setup.source_body_id.map(BodyId).ok_or_else(|| {
                    AppError::Cli("select a Target surface body for Trim".to_owned())
                })?;
                let tool_body = setup.tool_body2_id.map(BodyId).ok_or_else(|| {
                    AppError::Cli("select a Tool surface body for Trim".to_owned())
                })?;
                let tol = if setup.primary_value.trim().is_empty() {
                    0.01
                } else {
                    self.eval_inline_length_mm(&setup.primary_value)?.max(1e-5)
                };
                let _ = self.surface_trim_bodies(
                    target_body,
                    tool_body,
                    setup.trim_keep_target_positive,
                    setup.trim_keep_tool_positive,
                    setup.trim_keep_tool,
                    setup.trim_consume_tool,
                    tol,
                )?;
            }
            ToolSetupKind::SurfaceExtend => {
                let dist = self.eval_inline_length_mm(&setup.primary_value)?.max(0.1);
                let side = if setup.mode.trim().is_empty() {
                    "u_max"
                } else {
                    setup.mode.trim()
                };
                let _ = self.surface_extend_with(
                    setup.source_body_id.map(BodyId),
                    setup.face_anchor.as_deref(),
                    side,
                    dist,
                )?;
            }
            ToolSetupKind::SurfaceOffset => {
                let offset_mm = self.eval_inline_length_mm(&setup.primary_value)?;
                let _ = self.surface_offset_with(
                    setup.source_body_id.map(BodyId),
                    setup.face_anchor.as_deref(),
                    offset_mm,
                )?;
            }
            ToolSetupKind::MeshMove => {
                let dx = self.eval_inline_length_mm(&setup.primary_value)?;
                let dy = self.eval_inline_length_mm(&setup.secondary_value)?;
                let dz = self.eval_inline_length_mm(&setup.tertiary_value)?;
                self.mesh_move([dx, dy, dz])?;
            }
            ToolSetupKind::MeshCopy => {
                let _ = self.mesh_copy()?;
            }
            ToolSetupKind::MeshScale => {
                let factor = self
                    .eval_inline_expr(
                        &setup.primary_value,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    )?
                    .clamp(0.01, 100.0);
                self.mesh_scale([factor, factor, factor])?;
            }
            ToolSetupKind::MeshPlaneCut => {
                let offset = self.eval_inline_length_mm(&setup.primary_value)?;
                let (origin, normal) = match setup.axis.trim().to_ascii_uppercase().as_str() {
                    "X" => ([offset, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    "Y" => ([0.0, offset, 0.0], [0.0, 1.0, 0.0]),
                    _ => ([0.0, 0.0, offset], [0.0, 0.0, 1.0]),
                };
                self.mesh_plane_cut(origin, normal)?;
            }
            ToolSetupKind::MeshSmooth => {
                let iters = self
                    .eval_inline_expr(
                        &setup.primary_value,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    )?
                    .round()
                    .clamp(1.0, 20.0) as usize;
                self.mesh_smooth(iters)?;
            }
            ToolSetupKind::MeshRepair => {
                let _ = self.mesh_repair()?;
            }
            ToolSetupKind::MeshDecimate => {
                let ratio = self
                    .eval_inline_expr(
                        &setup.primary_value,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    )?
                    .clamp(0.1, 0.95);
                let _ = self.mesh_decimate(ratio)?;
            }
            ToolSetupKind::MeshConvertToBrep => {
                let _ = self.mesh_convert_to_brep()?;
            }
            ToolSetupKind::AssemblyInsert => {
                if setup.mode.eq_ignore_ascii_case("Part File") {
                    let raw = setup.assembly_file_path.trim();
                    if raw.is_empty() {
                        return Err(AppError::Cli(
                            "select a .calibr or .step part file path to insert".to_string(),
                        ));
                    }
                    let _ = self.assembly_insert_file(std::path::Path::new(raw))?;
                } else {
                    let len_raw = setup.assembly_fastener_length.trim();
                    let length_mm = if len_raw.is_empty() {
                        20.0
                    } else {
                        self.eval_inline_length_mm(len_raw)?.max(2.0)
                    };
                    let _ = self.insert_hardware_fastener(
                        &setup.assembly_insert_kind,
                        &setup.assembly_fastener_size,
                        length_mm,
                    )?;
                }
            }
            ToolSetupKind::AssemblyMate => {
                let _ = self.assembly_add_mate_from_setup(setup)?;
            }
            ToolSetupKind::SheetBaseFlange => {
                let w = self.eval_inline_length_mm(&setup.primary_value)?.max(1.0);
                let d = self.eval_inline_length_mm(&setup.secondary_value)?.max(1.0);
                let t = self.eval_inline_length_mm(&setup.tertiary_value)?.max(0.2);
                let k_factor = self
                    .eval_inline_expr(
                        &setup.sheet_k_factor,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    )?
                    .clamp(0.0, 1.0);
                let _ = self.sheet_base_flange_with_model(
                    w,
                    d,
                    t,
                    &setup.sheet_allowance_model,
                    k_factor,
                )?;
            }
            ToolSetupKind::SheetEdgeFlange => {
                let len = self.eval_inline_length_mm(&setup.primary_value)?.max(1.0);
                let angle_raw = setup.secondary_value.trim().replace('°', " deg");
                let angle = self
                    .eval_inline_expr(&angle_raw, Some(Dimension::ANGLE), Unit::Deg)?
                    .clamp(1.0, 179.0);
                let rad = self.eval_inline_length_mm(&setup.tertiary_value)?.max(0.1);
                let edge = if let Some((bid, _, _, mid_pt)) = &setup.tool_edge {
                    self.resolve_sheet_edge_from_point(BodyId(*bid), *mid_pt)
                } else if setup.mode.trim().is_empty() {
                    "right"
                } else {
                    setup.mode.trim()
                };
                let _ = self.sheet_edge_flange_full(
                    setup.source_body_id.map(BodyId),
                    edge,
                    len,
                    angle,
                    rad,
                    &setup.sheet_direction,
                    &setup.sheet_relief,
                )?;
            }
            ToolSetupKind::SheetHem => {
                let len = self.eval_inline_length_mm(&setup.primary_value)?.max(1.0);
                let rad = self.eval_inline_length_mm(&setup.secondary_value)?.max(0.0);
                let gap = self.eval_inline_length_mm(&setup.tertiary_value)?.max(0.1);
                let edge = if let Some((bid, _, _, mid_pt)) = &setup.tool_edge {
                    self.resolve_sheet_edge_from_point(BodyId(*bid), *mid_pt)
                } else if setup.mode.trim().is_empty() {
                    "right"
                } else {
                    setup.mode.trim()
                };
                let _ = self.sheet_hem_with(
                    setup.source_body_id.map(BodyId),
                    edge,
                    len,
                    rad,
                    &setup.sheet_direction,
                    &setup.sheet_hem_kind,
                    gap,
                )?;
            }
            ToolSetupKind::SheetJog => {
                let offset_mm = self.eval_inline_length_mm(&setup.primary_value)?.max(0.5);
                let run_mm = self.eval_inline_length_mm(&setup.secondary_value)?.max(1.0);
                let rad = self.eval_inline_length_mm(&setup.tertiary_value)?.max(0.1);
                let angle_raw = setup.sheet_jog_angle.trim().replace('°', " deg");
                let angle_deg = self
                    .eval_inline_expr(&angle_raw, Some(Dimension::ANGLE), Unit::Deg)?
                    .clamp(5.0, 90.0);
                let edge = if let Some((bid, _, _, mid_pt)) = &setup.tool_edge {
                    self.resolve_sheet_edge_from_point(BodyId(*bid), *mid_pt)
                } else if setup.mode.trim().is_empty() {
                    "right"
                } else {
                    setup.mode.trim()
                };
                let _ = self.sheet_jog_with(
                    setup.source_body_id.map(BodyId),
                    edge,
                    offset_mm,
                    run_mm,
                    angle_deg,
                    rad,
                    &setup.sheet_direction,
                )?;
            }
            ToolSetupKind::SheetContourFlange => {
                let width_mm = self.eval_inline_length_mm(&setup.primary_value)?.max(1.0);
                let thickness_mm = self.eval_inline_length_mm(&setup.secondary_value)?.max(0.2);
                let rad_mm = self.eval_inline_length_mm(&setup.tertiary_value)?.max(0.0);
                let k_factor = self
                    .eval_inline_expr(
                        &setup.sheet_k_factor,
                        Some(Dimension::DIMENSIONLESS),
                        Unit::Dimensionless,
                    )?
                    .clamp(0.0, 1.0);
                let sketch = setup.sheet_sketch.trim();
                if sketch.is_empty() {
                    return Err(AppError::Cli(
                        "select a 2D sketch profile for Contour Flange".to_owned(),
                    ));
                }
                let _ = self.sheet_contour_flange_with(
                    sketch,
                    width_mm,
                    thickness_mm,
                    rad_mm,
                    &setup.sheet_allowance_model,
                    k_factor,
                )?;
            }
            ToolSetupKind::SheetUnfold => {
                let _ = self.sheet_unfold_flat_pattern_with(
                    setup.source_body_id.map(BodyId),
                    setup.show_bend_lines,
                )?;
            }
        }
        Ok(())
    }

    fn available_boolean_body_ids(&self) -> Vec<BodyId> {
        if !self.scene.bodies.is_empty() {
            return self.scene.bodies.keys().copied().collect();
        }
        if !self.bodies.is_empty() {
            return self.bodies.iter().map(|b| BodyId(b.id)).collect();
        }
        self.history
            .doc
            .features()
            .into_iter()
            .filter_map(|f| f.body)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    fn resolve_boolean_body_pair(&self, bodies: &[BodyId]) -> (BodyId, BodyId) {
        let selected: Vec<BodyId> = self
            .scene
            .selection
            .selected_bodies
            .iter()
            .copied()
            .filter(|id| bodies.contains(id))
            .collect();
        if selected.len() >= 2 {
            return (selected[0], selected[1]);
        }
        if let Some(&target) = selected.first()
            && let Some(tool) = bodies.iter().rev().copied().find(|&b| b != target)
        {
            return (target, tool);
        }
        let len = bodies.len();
        (bodies[len - 2], bodies[len - 1])
    }
}

fn canonical_insert_source(raw: &str) -> Result<String, AppError> {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' ', '/'], "_")
        .as_str()
    {
        "" | "fastener" | "iso_ansi_fastener" | "hardware" | "iso" | "ansi" => {
            Ok("ISO/ANSI Fastener".to_owned())
        }
        "part" | "part_file" | "file" | "step" | "calibr" => Ok("Part File".to_owned()),
        _ => Err(AppError::Cli(format!(
            "unknown AssemblyInsert source '{raw}'; expected 'ISO/ANSI Fastener' or 'Part File'"
        ))),
    }
}

fn canonical_hardware_kind(raw: &str) -> String {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .as_str()
    {
        "iso_4762_shcs" | "iso_4762" | "iso4762" => "ISO 4762 SHCS".to_owned(),
        "asme_b18.3_shcs" | "asme_b18.3" | "asme_shcs" => "ASME B18.3 SHCS".to_owned(),
        "asme_b18.2.1_hex_bolt" | "hex_bolt" => "ASME B18.2.1 Hex Bolt".to_owned(),
        "asme_b18.2.2_hex_nut" | "hex_nut" => "ASME B18.2.2 Hex Nut".to_owned(),
        "asme_b18.21.1_washer" | "washer" => "ASME B18.21.1 Washer".to_owned(),
        "din_7991_countersunk" | "din_7991" | "countersunk" => "DIN 7991 Countersunk".to_owned(),
        _ => raw.trim().to_owned(),
    }
}

fn canonical_mate_kind(raw: &str) -> Result<String, AppError> {
    let norm = raw.trim().to_ascii_lowercase().replace([' ', '_', '-'], "");
    let label = match norm.as_str() {
        "coincident" => "Coincident",
        "concentric" => "Concentric",
        "parallel" => "Parallel",
        "perpendicular" => "Perpendicular",
        "distance" => "Distance",
        "angle" => "Angle",
        "revolute" => "Revolute",
        "slider" | "prismatic" => "Slider",
        "cylindrical" => "Cylindrical",
        "ball" | "spherical" => "Ball",
        "gear" => "Gear",
        "rackandpinion" => "RackAndPinion",
        "slot" => "Slot",
        "cam" => "Cam",
        "screw" => "Screw",
        "width" => "Width",
        "symmetric" => "Symmetric",
        _ => {
            return Err(AppError::Cli(format!("unsupported mate_kind '{raw}'")));
        }
    };
    Ok(label.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::compute_scene_mass_props;
    use calibr::model::CstDocument;

    fn two_overlapping_boxes_state() -> Result<StudioState, AppError> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Target Block\"\n",
            "body 2 \"Tool Block\"\n",
            "feature 1 box \"Base Box\" body=1 {\n",
            "    origin = [0 mm, 0 mm, 0 mm]\n",
            "    width = 40 mm\n",
            "    depth = 30 mm\n",
            "    height = 20 mm\n",
            "}\n",
            "feature 2 box \"Tool Box\" body=2 {\n",
            "    origin = [20 mm, 5 mm, 2 mm]\n",
            "    width = 30 mm\n",
            "    depth = 20 mm\n",
            "    height = 16 mm\n",
            "}\n",
        );
        let mut state = StudioState::blank();
        state.history.doc = CstDocument::parse(src)?;
        let _ = state.evaluate_and_sync_scene()?;
        Ok(state)
    }

    #[test]
    fn tool_setup_boolean_dispatches_union_cut_and_intersect_cst_features() -> Result<(), AppError>
    {
        for (mode_label, expected_op, expected_vol_cm3) in [
            ("Union", "union", 24.0 + 9.6 - 6.4),
            ("Cut", "cut", 24.0 - 6.4),
            ("Intersect", "intersect", 6.4),
        ] {
            let mut state = two_overlapping_boxes_state()?;
            assert_eq!(state.bodies.len(), 2);

            state.open_tool_setup(ToolSetupKind::Boolean);
            if let InspectorPanel::ToolSetup(ref mut setup) = state.inspector {
                setup.mode = mode_label.to_string();
            }
            state.apply_tool_setup()?;

            assert_eq!(state.inspector, InspectorPanel::Hidden);
            assert_eq!(
                state.bodies.len(),
                1,
                "boolean {mode_label} should consume tool body"
            );

            let features = state.history.doc.features();
            let last = features
                .last()
                .ok_or_else(|| AppError::Cli("missing boolean feature".to_owned()))?;
            assert_eq!(last.kind, "boolean");
            assert_eq!(last.params.get("op").map(String::as_str), Some(expected_op));
            assert_eq!(last.params.get("target").map(String::as_str), Some("1"));
            assert_eq!(last.params.get("tool").map(String::as_str), Some("2"));

            let (vol_cm3, _, _) = compute_scene_mass_props(&state.scene);
            assert!(
                (vol_cm3 - expected_vol_cm3).abs() < 0.25,
                "mode={mode_label}: expected volume ~{expected_vol_cm3:.2} cm^3, got {vol_cm3:.2}"
            );
        }

        // Single-body fallback: Union emits Maker group, Cut/Intersect return explicit error.
        let mut single = StudioState::default();
        let _ = single.evaluate_and_sync_scene()?;
        assert_eq!(single.bodies.len(), 1);

        for bad_mode in ["Cut", "Intersect"] {
            single.open_tool_setup(ToolSetupKind::Boolean);
            if let InspectorPanel::ToolSetup(ref mut setup) = single.inspector {
                setup.mode = bad_mode.to_string();
            }
            let Err(err) = single.apply_tool_setup() else {
                return Err(AppError::Cli(format!(
                    "{bad_mode} with <2 bodies must return AppError"
                )));
            };
            assert!(
                err.to_string().contains("at least 2 bodies"),
                "unexpected error for {bad_mode}: {err}"
            );
        }

        single.open_tool_setup(ToolSetupKind::Boolean);
        single.apply_tool_setup()?;
        assert_eq!(
            single
                .history
                .doc
                .features()
                .last()
                .map(|f| f.kind.as_str()),
            Some("group")
        );
        Ok(())
    }
}
