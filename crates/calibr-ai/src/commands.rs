//! Unified typed CAD command bus, metadata catalog, hygiene report, and viewport host abstraction
//! shared across Studio, CLI, and AXP interfaces.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::diff::ModelDiff;
use crate::error::AiError;

/// Unified typed CAD command covering document, sketch, solid, surface, sheet-metal, mesh,
/// assembly, simulation, CAM, and diagnostic operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum CadCommand {
    /// Set or update a named top-level parametric expression.
    SetParameter {
        /// Parameter identifier.
        name: String,
        /// Parametric expression string (for example `"42 mm"`).
        value: String,
    },
    /// Activate a named family-table configuration.
    ApplyFamilyConfig {
        /// Target configuration name.
        config_name: String,
    },
    /// Roll back feature evaluation to a specific feature identifier.
    RollbackTo {
        /// Target feature identifier to roll back to.
        feature_id: u64,
    },
    /// Revert the most recent committed edit.
    Undo,
    /// Reapply the last reverted edit from history.
    Redo,

    /// Start a new 2D sketch anchored to a topological face reference.
    StartSketchOnFace {
        /// Persistent topological anchor identifying the planar face.
        face_anchor: String,
    },
    /// Add a 2D line segment to the active sketch.
    SketchAddLine {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Add a 2D rectangle to the active sketch.
    SketchAddRect {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Add a 2D circle to the active sketch.
    SketchAddCircle {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Add a 2D circular arc to the active sketch.
    SketchAddArc {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Add a 2D spline curve to the active sketch.
    SketchAddSpline {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Add a driving or driven dimensional constraint to the active sketch.
    SketchAddDimension {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Add a geometric relation constraint to the active sketch.
    SketchAddConstraint {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },

    /// Create a linear solid extrusion from a sketch profile.
    Extrude {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Create a revolved solid from a sketch profile and axis.
    Revolve {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Create a drilled, counterbored, or countersunk hole feature.
    Hole {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Round selected solid edges with a fillet radius.
    Fillet {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Bevel selected solid edges with a chamfer distance or angle.
    Chamfer {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Hollow a solid body to a specified wall thickness.
    Shell {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Apply a taper draft angle to selected solid faces.
    Draft {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Offset selected solid faces along their local surface normals.
    OffsetFace {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Translate or rotate selected solid faces directly.
    MoveFace {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Delete selected faces and heal adjacent solid topology.
    DeleteFace {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },

    /// Construct a lofted surface across ordered section curves.
    LoftSurface {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Construct a swept surface along a guide path.
    SweepSurface {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Construct a boundary surface bounded by edge loops.
    BoundarySurface {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Trim a surface body using cutting curves or surfaces.
    SurfaceTrim {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Extend open edges of a surface body by a distance.
    SurfaceExtend {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Sew adjacent surface patches into a unified sheet or solid body.
    SurfaceKnit {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Offset a surface body into a closed solid of uniform thickness.
    Thicken {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },

    /// Create a sheet-metal base flange from a closed sketch profile.
    BaseFlange {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Add a bent edge flange to an existing sheet-metal body.
    EdgeFlange {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Unfold a sheet-metal body into its flat pattern representation.
    UnfoldFlatPattern {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },

    /// Apply a rigid or affine transform to a triangle mesh body.
    MeshTransform {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Apply smoothing iterations to a triangle mesh body.
    MeshSmooth {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Reduce triangle count of a mesh body while preserving shape.
    MeshDecimate {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Slice a triangle mesh body with a cutting plane.
    MeshPlaneCut {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Convert a scanned or faceted mesh into analytic B-Rep surfaces.
    MeshConvertToBrep {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },

    /// Add a kinematic or rigid mate constraint between assembly occurrences.
    AddMate {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Detect volumetric clashes and clearance violations in an assembly.
    CheckInterference {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Run a finite-element structural or modal simulation study.
    RunFea {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Run design-for-manufacturability checks on the active model.
    RunDfm {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Generate CNC toolpaths and G-code for the active model.
    GenerateCam {
        /// Named command parameters.
        params: BTreeMap<String, Value>,
    },
    /// Export the active model or drawing to an interchange file format.
    ExportFile {
        /// Target file format identifier (for example `"step"`, `"stl"`, `"3mf"`).
        format: String,
        /// Destination filesystem path.
        path: String,
    },
    /// Run a topology, cross-reference, naming, and DFM hygiene audit.
    AuditHygiene,
    /// Capture a rendered viewport snapshot at the requested pixel resolution.
    CaptureScreenshot {
        /// Output image width in pixels.
        width: u32,
        /// Output image height in pixels.
        height: u32,
    },
}

impl CadCommand {
    /// Returns the canonical snake_case command name matching [`CadCommandMeta::name`].
    pub fn command_name(&self) -> &'static str {
        match self {
            Self::SetParameter { .. } => "set_parameter",
            Self::ApplyFamilyConfig { .. } => "apply_family_config",
            Self::RollbackTo { .. } => "rollback_to",
            Self::Undo => "undo",
            Self::Redo => "redo",
            Self::StartSketchOnFace { .. } => "start_sketch_on_face",
            Self::SketchAddLine { .. } => "sketch_add_line",
            Self::SketchAddRect { .. } => "sketch_add_rect",
            Self::SketchAddCircle { .. } => "sketch_add_circle",
            Self::SketchAddArc { .. } => "sketch_add_arc",
            Self::SketchAddSpline { .. } => "sketch_add_spline",
            Self::SketchAddDimension { .. } => "sketch_add_dimension",
            Self::SketchAddConstraint { .. } => "sketch_add_constraint",
            Self::Extrude { .. } => "extrude",
            Self::Revolve { .. } => "revolve",
            Self::Hole { .. } => "hole",
            Self::Fillet { .. } => "fillet",
            Self::Chamfer { .. } => "chamfer",
            Self::Shell { .. } => "shell",
            Self::Draft { .. } => "draft",
            Self::OffsetFace { .. } => "offset_face",
            Self::MoveFace { .. } => "move_face",
            Self::DeleteFace { .. } => "delete_face",
            Self::LoftSurface { .. } => "loft_surface",
            Self::SweepSurface { .. } => "sweep_surface",
            Self::BoundarySurface { .. } => "boundary_surface",
            Self::SurfaceTrim { .. } => "surface_trim",
            Self::SurfaceExtend { .. } => "surface_extend",
            Self::SurfaceKnit { .. } => "surface_knit",
            Self::Thicken { .. } => "thicken",
            Self::BaseFlange { .. } => "base_flange",
            Self::EdgeFlange { .. } => "edge_flange",
            Self::UnfoldFlatPattern { .. } => "unfold_flat_pattern",
            Self::MeshTransform { .. } => "mesh_transform",
            Self::MeshSmooth { .. } => "mesh_smooth",
            Self::MeshDecimate { .. } => "mesh_decimate",
            Self::MeshPlaneCut { .. } => "mesh_plane_cut",
            Self::MeshConvertToBrep { .. } => "mesh_convert_to_brep",
            Self::AddMate { .. } => "add_mate",
            Self::CheckInterference { .. } => "check_interference",
            Self::RunFea { .. } => "run_fea",
            Self::RunDfm { .. } => "run_dfm",
            Self::GenerateCam { .. } => "generate_cam",
            Self::ExportFile { .. } => "export_file",
            Self::AuditHygiene => "audit_hygiene",
            Self::CaptureScreenshot { .. } => "capture_screenshot",
        }
    }

    /// Returns the functional namespace for this command.
    pub fn namespace(&self) -> &'static str {
        match self {
            Self::SetParameter { .. }
            | Self::ApplyFamilyConfig { .. }
            | Self::RollbackTo { .. }
            | Self::Undo
            | Self::Redo => "document",
            Self::StartSketchOnFace { .. }
            | Self::SketchAddLine { .. }
            | Self::SketchAddRect { .. }
            | Self::SketchAddCircle { .. }
            | Self::SketchAddArc { .. }
            | Self::SketchAddSpline { .. }
            | Self::SketchAddDimension { .. }
            | Self::SketchAddConstraint { .. } => "sketch",
            Self::Extrude { .. }
            | Self::Revolve { .. }
            | Self::Hole { .. }
            | Self::Fillet { .. }
            | Self::Chamfer { .. }
            | Self::Shell { .. }
            | Self::Draft { .. }
            | Self::OffsetFace { .. }
            | Self::MoveFace { .. }
            | Self::DeleteFace { .. } => "solid",
            Self::LoftSurface { .. }
            | Self::SweepSurface { .. }
            | Self::BoundarySurface { .. }
            | Self::SurfaceTrim { .. }
            | Self::SurfaceExtend { .. }
            | Self::SurfaceKnit { .. }
            | Self::Thicken { .. } => "surface",
            Self::BaseFlange { .. } | Self::EdgeFlange { .. } | Self::UnfoldFlatPattern { .. } => {
                "sheet_metal"
            }
            Self::MeshTransform { .. }
            | Self::MeshSmooth { .. }
            | Self::MeshDecimate { .. }
            | Self::MeshPlaneCut { .. }
            | Self::MeshConvertToBrep { .. } => "mesh",
            Self::AddMate { .. } | Self::CheckInterference { .. } => "assembly",
            Self::RunFea { .. } | Self::RunDfm { .. } => "simulation",
            Self::GenerateCam { .. } => "cam",
            Self::ExportFile { .. } => "io",
            Self::AuditHygiene => "hygiene",
            Self::CaptureScreenshot { .. } => "viewport",
        }
    }
}

/// Static descriptor for a [`CadCommand`] used by AXP registries, CLI help, and schema checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CadCommandMeta {
    /// Canonical command identifier (no whitespace or colons).
    pub name: String,
    /// Single-line description (`10..=120` UTF-8 bytes, never echoing `name`).
    pub description: String,
    /// Functional namespace grouping related commands.
    pub namespace: String,
    /// Whether the command leaves document state unchanged.
    pub read_only: bool,
    /// Whether the command removes geometry, history, or files irreversibly.
    pub destructive: bool,
    /// Whether repeating the command with identical inputs yields the same state.
    pub idempotent: bool,
    /// Whether executing the command requires explicit caller or user approval.
    pub requires_approval: bool,
    /// JSON Schema describing command input fields.
    pub input_schema: Value,
    /// JSON Schema describing the command result payload.
    pub output_schema: Value,
}

/// Result returned by [`CadCommandExecutor::execute`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CadCommandResult {
    /// Document revision after execution (unchanged on `dry_run` or read-only commands).
    pub revision: u64,
    /// Optional token identifying the undoable history entry.
    pub undo_token: Option<String>,
    /// Concise human-readable summary of the command outcome.
    pub summary: String,
    /// Whether the command ran in preview-only mode without mutating state.
    pub dry_run: bool,
    /// Optional semantic and volumetric diff produced by the command.
    pub diff: Option<ModelDiff>,
    /// Structured command-specific JSON output payload.
    pub payload: Value,
    /// Non-fatal diagnostics or notices emitted during execution.
    pub warnings: Vec<String>,
}

/// Model topology, cross-reference, naming, and manufacturability hygiene report.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CadHygieneReport {
    /// Count of B-Rep edges shared by more than two faces.
    pub non_manifold_edges: usize,
    /// Count of B-Rep boundary edges belonging to only one face.
    pub open_boundary_edges: usize,
    /// List of unresolved external part, drawing, or assembly references.
    pub broken_xrefs: Vec<String>,
    /// List of design-for-manufacturability warning messages.
    pub dfm_warnings: Vec<String>,
    /// Count of features still using auto-generated or empty names.
    pub unnamed_features: usize,
}

/// Viewport host abstraction decoupled from concrete rendering backends.
pub trait ViewportHost: Send + Sync {
    /// Casts a world-space pick ray from `origin` along `dir` and returns hit metadata if any.
    fn pick_ray(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<Value>;

    /// Returns a JSON snapshot of the active camera pose and projection parameters.
    fn camera_snapshot(&self) -> Value;

    /// Captures the current viewport as PNG-encoded bytes at `width` by `height` pixels.
    fn capture_png(&self, width: u32, height: u32) -> Result<Vec<u8>, String>;

    /// Captures PNG-encoded bytes at `width` by `height` pixels in `mode` (`"viewport"` or `"studio"`).
    fn capture_png_with_mode(
        &self,
        width: u32,
        height: u32,
        mode: &str,
    ) -> Result<Vec<u8>, String> {
        match mode {
            "viewport" => self.capture_png(width, height),
            "studio" => Err("studio mode capture is unavailable on this viewport host".to_string()),
            other => Err(format!(
                "unsupported screenshot mode `{other}`; expected \"viewport\" or \"studio\""
            )),
        }
    }
}

/// Default no-GPU [`ViewportHost`] implementation for headless CLI, batch, and WASM environments.
#[derive(Debug, Default, Clone, Copy)]
pub struct HeadlessViewportHost;

impl ViewportHost for HeadlessViewportHost {
    fn pick_ray(&self, _origin: [f64; 3], _dir: [f64; 3]) -> Option<Value> {
        None
    }

    fn camera_snapshot(&self) -> Value {
        json!({
            "headless": true,
            "eye": [0.0, 0.0, 100.0],
            "target": [0.0, 0.0, 0.0],
            "up": [0.0, 1.0, 0.0]
        })
    }

    fn capture_png(&self, _width: u32, _height: u32) -> Result<Vec<u8>, String> {
        Err("headless viewport cannot capture PNG".to_string())
    }
}

/// Stateful executor for [`CadCommand`] instances with dry-run and optimistic concurrency support.
pub trait CadCommandExecutor {
    /// Executes `cmd` against the active model state.
    ///
    /// When `expected_revision` is `Some(rev)` and does not match the current revision,
    /// implementations must return [`AiError::RevisionConflict`].
    fn execute(
        &mut self,
        cmd: CadCommand,
        dry_run: bool,
        expected_revision: Option<u64>,
    ) -> Result<CadCommandResult, AiError>;
}

struct MetaSpec {
    name: &'static str,
    description: &'static str,
    namespace: &'static str,
    read_only: bool,
    destructive: bool,
    idempotent: bool,
    requires_approval: bool,
}

fn params_input_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "params": {
                "type": "object",
                "additionalProperties": true
            }
        },
        "required": ["params"],
        "additionalProperties": false
    })
}

fn empty_input_schema() -> Value {
    json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    })
}

fn standard_output_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "revision": { "type": "integer", "minimum": 0 },
            "undo_token": { "type": ["string", "null"] },
            "summary": { "type": "string" },
            "dry_run": { "type": "boolean" },
            "payload": {},
            "warnings": { "type": "array", "items": { "type": "string" } }
        },
        "required": ["revision", "summary", "dry_run", "payload", "warnings"]
    })
}

fn build_meta(spec: MetaSpec, input_schema: Value) -> CadCommandMeta {
    CadCommandMeta {
        name: spec.name.to_string(),
        description: spec.description.to_string(),
        namespace: spec.namespace.to_string(),
        read_only: spec.read_only,
        destructive: spec.destructive,
        idempotent: spec.idempotent,
        requires_approval: spec.requires_approval,
        input_schema,
        output_schema: standard_output_schema(),
    }
}

/// Returns static metadata for every [`CadCommand`] variant in deterministic order.
pub fn all_command_metadata() -> Vec<CadCommandMeta> {
    let params_schema = params_input_schema();
    let empty_schema = empty_input_schema();

    vec![
        // Document / Config
        build_meta(
            MetaSpec {
                name: "set_parameter",
                description: "Update a named model variable with a dimensional expression.",
                namespace: "document",
                read_only: false,
                destructive: false,
                idempotent: true,
                requires_approval: false,
            },
            json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "value": { "type": "string" }
                },
                "required": ["name", "value"],
                "additionalProperties": false
            }),
        ),
        build_meta(
            MetaSpec {
                name: "apply_family_config",
                description: "Activate a named configuration row from the model family table.",
                namespace: "document",
                read_only: false,
                destructive: false,
                idempotent: true,
                requires_approval: false,
            },
            json!({
                "type": "object",
                "properties": {
                    "config_name": { "type": "string" }
                },
                "required": ["config_name"],
                "additionalProperties": false
            }),
        ),
        build_meta(
            MetaSpec {
                name: "rollback_to",
                description: "Move the feature tree history marker back to a target node.",
                namespace: "document",
                read_only: false,
                destructive: true,
                idempotent: true,
                requires_approval: true,
            },
            json!({
                "type": "object",
                "properties": {
                    "feature_id": { "type": "integer", "minimum": 0 }
                },
                "required": ["feature_id"],
                "additionalProperties": false
            }),
        ),
        build_meta(
            MetaSpec {
                name: "undo",
                description: "Revert the most recent committed model edit.",
                namespace: "document",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            empty_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "redo",
                description: "Reapply the last reverted model edit from history.",
                namespace: "document",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            empty_schema.clone(),
        ),
        // Sketch
        build_meta(
            MetaSpec {
                name: "start_sketch_on_face",
                description: "Open a 2D drawing plane anchored to a selected planar face.",
                namespace: "sketch",
                read_only: false,
                destructive: false,
                idempotent: true,
                requires_approval: false,
            },
            json!({
                "type": "object",
                "properties": {
                    "face_anchor": { "type": "string" }
                },
                "required": ["face_anchor"],
                "additionalProperties": false
            }),
        ),
        build_meta(
            MetaSpec {
                name: "sketch_add_line",
                description: "Insert a straight 2D line segment into the active drawing plane.",
                namespace: "sketch",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "sketch_add_rect",
                description: "Insert a 2D rectangle defined by corners or center dimensions.",
                namespace: "sketch",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "sketch_add_circle",
                description: "Insert a 2D circle from a center point and radius.",
                namespace: "sketch",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "sketch_add_arc",
                description: "Insert a 2D circular arc through control points or angles.",
                namespace: "sketch",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "sketch_add_spline",
                description: "Insert a smooth 2D spline curve through fit or control points.",
                namespace: "sketch",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "sketch_add_dimension",
                description: "Bind a length, radius, or angle measurement to 2D entities.",
                namespace: "sketch",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "sketch_add_constraint",
                description: "Apply a geometric relation such as tangent, parallel, or fixed.",
                namespace: "sketch",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        // Solid / DirectEdit
        build_meta(
            MetaSpec {
                name: "extrude",
                description: "Project a 2D profile along a linear vector to form a solid.",
                namespace: "solid",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "revolve",
                description: "Sweep a 2D profile around an axis to form a rotational solid.",
                namespace: "solid",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "hole",
                description: "Cut a cylindrical, counterbored, or countersunk bore into a face.",
                namespace: "solid",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "fillet",
                description: "Round sharp edges on a solid body with a specified radius.",
                namespace: "solid",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "chamfer",
                description: "Bevel sharp edges on a solid body by distance or angle.",
                namespace: "solid",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "shell",
                description: "Hollow a solid body by removing open faces to a wall thickness.",
                namespace: "solid",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "draft",
                description: "Taper solid faces relative to a pull direction for molding.",
                namespace: "solid",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "offset_face",
                description: "Shift selected solid faces along their local surface normals.",
                namespace: "solid",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "move_face",
                description: "Translate or rotate selected solid faces while healing neighbors.",
                namespace: "solid",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "delete_face",
                description: "Remove selected faces from a body and patch the resulting gap.",
                namespace: "solid",
                read_only: false,
                destructive: true,
                idempotent: false,
                requires_approval: true,
            },
            params_schema.clone(),
        ),
        // Surface
        build_meta(
            MetaSpec {
                name: "loft_surface",
                description: "Interpolate a smooth sheet body across ordered section profiles.",
                namespace: "surface",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "sweep_surface",
                description: "Generate a sheet body by moving a profile curve along a path.",
                namespace: "surface",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "boundary_surface",
                description: "Fill a closed curve network with a curvature-continuous patch.",
                namespace: "surface",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "surface_trim",
                description: "Cut away unwanted regions of a sheet body using a boundary tool.",
                namespace: "surface",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "surface_extend",
                description: "Lengthen open boundary edges of a sheet body by a distance.",
                namespace: "surface",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "surface_knit",
                description: "Stitch adjacent sheet patches into one manifold shell or solid.",
                namespace: "surface",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "thicken",
                description: "Offset a sheet body into a closed solid of uniform wall depth.",
                namespace: "surface",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        // Sheet Metal
        build_meta(
            MetaSpec {
                name: "base_flange",
                description: "Create an initial sheet-metal tab with gauge thickness and bends.",
                namespace: "sheet_metal",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "edge_flange",
                description: "Bend a new wall along a linear sheet-metal boundary edge.",
                namespace: "sheet_metal",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "unfold_flat_pattern",
                description: "Compute the flattened blank layout and bend lines for a part.",
                namespace: "sheet_metal",
                read_only: false,
                destructive: false,
                idempotent: true,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        // Mesh / Scan
        build_meta(
            MetaSpec {
                name: "mesh_transform",
                description: "Translate, rotate, or scale a faceted triangle body in 3D space.",
                namespace: "mesh",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "mesh_smooth",
                description: "Relax noisy vertices on a scanned triangle body to reduce jitter.",
                namespace: "mesh",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "mesh_decimate",
                description: "Reduce triangle count on a faceted body while keeping silhouette.",
                namespace: "mesh",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "mesh_plane_cut",
                description: "Slice a faceted triangle body along a plane and cap the opening.",
                namespace: "mesh",
                read_only: false,
                destructive: true,
                idempotent: false,
                requires_approval: true,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "mesh_convert_to_brep",
                description: "Fit analytic planes, cylinders, and surfaces onto a faceted body.",
                namespace: "mesh",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        // Assembly / Drawing / Sim / CAM
        build_meta(
            MetaSpec {
                name: "add_mate",
                description: "Constrain relative degrees of freedom between two assembly parts.",
                namespace: "assembly",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "check_interference",
                description: "Inspect an assembly for overlapping solids and clearance faults.",
                namespace: "assembly",
                read_only: true,
                destructive: false,
                idempotent: true,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "run_fea",
                description: "Solve static stress, displacement, or modal finite-element loads.",
                namespace: "simulation",
                read_only: true,
                destructive: false,
                idempotent: true,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "run_dfm",
                description: "Evaluate thin walls, undercuts, and machining radii on a part.",
                namespace: "simulation",
                read_only: true,
                destructive: false,
                idempotent: true,
                requires_approval: false,
            },
            params_schema.clone(),
        ),
        build_meta(
            MetaSpec {
                name: "generate_cam",
                description: "Compute CNC milling or turning toolpaths and G-code output.",
                namespace: "cam",
                read_only: false,
                destructive: false,
                idempotent: false,
                requires_approval: true,
            },
            params_schema,
        ),
        build_meta(
            MetaSpec {
                name: "export_file",
                description: "Write the active model or drawing to disk in a chosen CAD format.",
                namespace: "io",
                read_only: false,
                destructive: false,
                idempotent: true,
                requires_approval: true,
            },
            json!({
                "type": "object",
                "properties": {
                    "format": { "type": "string" },
                    "path": { "type": "string" }
                },
                "required": ["format", "path"],
                "additionalProperties": false
            }),
        ),
        build_meta(
            MetaSpec {
                name: "audit_hygiene",
                description: "Scan the model for non-manifold edges, broken links, and naming.",
                namespace: "hygiene",
                read_only: true,
                destructive: false,
                idempotent: true,
                requires_approval: false,
            },
            empty_schema,
        ),
        build_meta(
            MetaSpec {
                name: "capture_screenshot",
                description: "Render the active 3D viewport to a PNG image at given pixel size.",
                namespace: "viewport",
                read_only: true,
                destructive: false,
                idempotent: true,
                requires_approval: false,
            },
            json!({
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "minimum": 1 },
                    "height": { "type": "integer", "minimum": 1 }
                },
                "required": ["width", "height"],
                "additionalProperties": false
            }),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use serde_json::{Value, json};

    use super::{
        CadCommand, CadCommandExecutor, CadCommandResult, CadHygieneReport, HeadlessViewportHost,
        ViewportHost, all_command_metadata,
    };
    use crate::error::AiError;

    struct DummyExecutor {
        revision: u64,
    }

    impl CadCommandExecutor for DummyExecutor {
        fn execute(
            &mut self,
            cmd: CadCommand,
            dry_run: bool,
            expected_revision: Option<u64>,
        ) -> Result<CadCommandResult, AiError> {
            if let Some(expected) = expected_revision
                && expected != self.revision
            {
                return Err(AiError::RevisionConflict {
                    expected,
                    actual: self.revision,
                });
            }
            if !dry_run {
                self.revision += 1;
            }
            Ok(CadCommandResult {
                revision: self.revision,
                undo_token: (!dry_run).then(|| format!("rev-{}", self.revision)),
                summary: format!("executed {}", cmd.command_name()),
                dry_run,
                diff: None,
                payload: json!({ "namespace": cmd.namespace() }),
                warnings: Vec::new(),
            })
        }
    }

    #[test]
    fn all_command_metadata_passes_axp_description_quality_invariants() {
        let catalog = all_command_metadata();
        assert_eq!(catalog.len(), 46);

        let mut names = BTreeSet::new();
        for meta in &catalog {
            assert!(!meta.name.is_empty(), "command name must not be empty");
            assert!(
                !meta.name.contains(':') && !meta.name.chars().any(char::is_whitespace),
                "command name '{}' must not contain ':' or whitespace",
                meta.name
            );
            assert!(
                names.insert(meta.name.clone()),
                "duplicate command name '{}'",
                meta.name
            );
            assert!(
                (10..=120).contains(&meta.description.len()),
                "command '{}' description length {} outside 10..=120",
                meta.name,
                meta.description.len()
            );
            assert!(
                !meta.description.contains('\n') && !meta.description.contains('\r'),
                "command '{}' description must be single-line",
                meta.name
            );
            assert!(
                !meta
                    .description
                    .to_lowercase()
                    .contains(&meta.name.to_lowercase()),
                "command '{}' description '{}' must not echo name",
                meta.name,
                meta.description
            );
        }
    }

    #[test]
    fn cad_command_json_roundtrip_and_revision_conflict_error()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut extrude_params = BTreeMap::new();
        extrude_params.insert("distance_mm".to_string(), Value::from(25.0));
        extrude_params.insert("sketch".to_string(), Value::from("BaseProfile"));

        let samples = vec![
            CadCommand::SetParameter {
                name: "width".to_string(),
                value: "40 mm".to_string(),
            },
            CadCommand::ApplyFamilyConfig {
                config_name: "M8".to_string(),
            },
            CadCommand::RollbackTo { feature_id: 3 },
            CadCommand::Undo,
            CadCommand::Redo,
            CadCommand::StartSketchOnFace {
                face_anchor: "body1:face0".to_string(),
            },
            CadCommand::Extrude {
                params: extrude_params,
            },
            CadCommand::ExportFile {
                format: "step".to_string(),
                path: "out.step".to_string(),
            },
            CadCommand::AuditHygiene,
            CadCommand::CaptureScreenshot {
                width: 1280,
                height: 720,
            },
        ];

        let meta_names: BTreeSet<String> =
            all_command_metadata().into_iter().map(|m| m.name).collect();

        for cmd in &samples {
            assert!(meta_names.contains(cmd.command_name()));
            let encoded = serde_json::to_string(cmd)?;
            let decoded: CadCommand = serde_json::from_str(&encoded)?;
            assert_eq!(&decoded, cmd);
        }

        let mut exec = DummyExecutor { revision: 4 };
        let preview = exec.execute(CadCommand::AuditHygiene, true, Some(4))?;
        assert_eq!(preview.revision, 4);
        assert!(preview.dry_run);
        assert_eq!(preview.undo_token, None);

        let committed = exec.execute(
            CadCommand::SetParameter {
                name: "h".to_string(),
                value: "12 mm".to_string(),
            },
            false,
            Some(4),
        )?;
        assert_eq!(committed.revision, 5);
        assert_eq!(committed.undo_token.as_deref(), Some("rev-5"));

        let conflict = exec.execute(CadCommand::Undo, false, Some(4));
        assert!(matches!(
            conflict,
            Err(AiError::RevisionConflict {
                expected: 4,
                actual: 5
            })
        ));

        let hygiene = CadHygieneReport::default();
        let hygiene_json = serde_json::to_string(&hygiene)?;
        let hygiene_roundtrip: CadHygieneReport = serde_json::from_str(&hygiene_json)?;
        assert_eq!(hygiene_roundtrip, hygiene);

        let host = HeadlessViewportHost;
        assert!(host.pick_ray([0.0, 0.0, 10.0], [0.0, 0.0, -1.0]).is_none());
        assert_eq!(host.camera_snapshot()["headless"], Value::Bool(true));
        assert!(host.capture_png(640, 480).is_err());
        assert!(host.capture_png_with_mode(640, 480, "viewport").is_err());
        assert!(host.capture_png_with_mode(640, 480, "studio").is_err());
        let bad_mode = host.capture_png_with_mode(640, 480, "invalid");
        assert!(bad_mode.is_err());
        assert!(
            bad_mode
                .err()
                .is_some_and(|msg| msg.contains("unsupported screenshot mode"))
        );

        Ok(())
    }
}
