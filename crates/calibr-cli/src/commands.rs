//! Command definitions, JSON projections, and handlers for the `calibr` CLI.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use cadr::brep::{BrepModel, EdgeId, ShellId, SolidId, TessellationLod, VertexId};
use cadr::mesh::{FitConfig, HalfEdgeMesh, MeshError, mesh_to_brep_analytic, qem_decimate};
use calibr::features::rayon::ThreadPoolBuilder;
use calibr::features::{EvaluatorConfig, PartEvaluation, evaluate_document};
use calibr::io::{
    IgesConfig, IoColorRgba, IoMesh, IoUnit, ThreeDmDocument, ThreeMfConfig, export_3mf,
    export_glb, export_iges, export_obj, export_stl_binary, f3d_to_brep, fcstd_to_brep,
    import_3dm_bytes, import_3mf, import_f3d_bytes, import_fcstd_bytes, import_glb, import_iges,
    import_obj, import_stl,
};
use calibr::model::{ConfigId, CstDocument, FamilyTable, FeatureId, Unit};
use calibr::step::{
    StepBody, StepBodyKind, StepError, StepExportConfig, StepImportConfig, StepImportReport,
    StepLengthUnit, StepPlacement, StepProtocol, StepRgb, export_step, import_step,
};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use thiserror::Error;

use crate::engineering::{
    CliBackend, CliBoundaryAxis, CliBuildAxis, CliDrawingStandard, CliFeaStudy, CliLoadDir,
    CliPreconditioner, cmd_axp, cmd_dfm, cmd_draw, cmd_fea, cmd_mcp,
};
use crate::manufacturing::{CliAccelKind, CliPostDialect, cmd_accel, cmd_cam};
use crate::physics::{CliCfdMode, CliMbdPreset, CliMbdSolver, cmd_cfd, cmd_mbd};

/// Top-level command-line interface for headless Calibr parametric CAD operations.
#[derive(Debug, Parser)]
#[command(
    name = "calibr",
    version,
    about = "Headless CLI for parametric CAD regeneration, conversion, healing, mass properties, diffs, and checks"
)]
pub struct Cli {
    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Command,
}

/// Supported CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Create a starter parametric `.calibr` CST document.
    New {
        /// Destination file path for the generated `.calibr` document.
        path: PathBuf,
        /// Display unit (`mm`, `in`, or `m`).
        #[arg(long, value_enum, default_value_t = CliUnit::Mm)]
        units: CliUnit,
        /// Part or primary body name.
        #[arg(long, default_value = "Mounting Block")]
        name: String,
    },
    /// Regenerate B-Rep solids for a `.calibr` document and report topology and digest.
    Regen {
        /// Source `.calibr` document path.
        path: PathBuf,
        /// Optional configuration ID overriding `active_config`.
        #[arg(long)]
        config: Option<u64>,
        /// Optional worker thread count for deterministic parallel evaluation.
        #[arg(long)]
        threads: Option<usize>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Compute exact per-body and combined mass properties for a `.calibr` document.
    Mass {
        /// Source `.calibr` document path.
        path: PathBuf,
        /// Optional configuration ID overriding `active_config`.
        #[arg(long)]
        config: Option<u64>,
        /// Uniform material density in kg/m^3 (defaults to 7850.0 steel).
        #[arg(long)]
        density: Option<f64>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Compare parameters, active features, body masses, and digests between two `.calibr` files.
    Diff {
        /// Baseline `.calibr` document path.
        old_path: PathBuf,
        /// Updated `.calibr` document path.
        new_path: PathBuf,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Validate syntax, parameter DAG, feature acyclicity, full regen, manifold topology, and volume.
    Check {
        /// Source `.calibr` document path.
        path: PathBuf,
        /// Optional configuration ID overriding `active_config`.
        #[arg(long)]
        config: Option<u64>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Convert between `.calibr`, STEP (`.step`/`.stp`), IGES (`.igs`/`.iges`), `.FCStd`, `.3dm`,
    /// `.f3d`/`.f3z`, and mesh formats (`.stl`/`.obj`/`.glb`/`.3mf`).
    Convert {
        /// Source file path (`.calibr`, `.step`, `.stp`, `.igs`, `.iges`, `.fcstd`, `.3dm`, `.f3d`, `.f3z`, `.stl`, `.obj`, `.glb`, or `.3mf`).
        input: PathBuf,
        /// Destination file path (`.calibr`, `.step`, `.stp`, `.igs`, `.iges`, `.stl`, `.obj`, `.glb`, or `.3mf`).
        output: PathBuf,
        /// Optional configuration ID overriding `active_config` for `.calibr` inputs.
        #[arg(long)]
        config: Option<u64>,
        /// Tessellation level of detail (`drag` or `fine`) when meshing B-Rep solids.
        #[arg(long, value_enum, default_value_t = CliLod::Fine)]
        lod: CliLod,
        /// Optional QEM decimation triangle retention ratio in `(0.0, 1.0]` for mesh-to-CAD inputs.
        #[arg(long)]
        decimate_ratio: Option<f64>,
        /// Optional uniform linear scale factor (`> 0`) applied to mesh inputs before conversion.
        #[arg(long)]
        scale: Option<f64>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Import a STEP file with tolerant healing, re-export AP242 STEP, and report repairs.
    Heal {
        /// Source STEP file path (`.step` or `.stp`).
        input: PathBuf,
        /// Destination healed STEP AP242 file path.
        output: PathBuf,
        /// Maximum sewing gap tolerance in millimetres (defaults to `0.05`).
        #[arg(long)]
        tol: Option<f64>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Generate a 3-view orthographic + isometric shop drawing sheet (`.svg`, `.dxf`, or `.pdf`).
    Draw {
        /// Source `.calibr` document path.
        input: PathBuf,
        /// Destination drawing file path (`.svg`, `.dxf`, or `.pdf`).
        #[arg(short, long)]
        output: PathBuf,
        /// Projection standard (`iso` first-angle or `asme` third-angle).
        #[arg(long, value_enum, default_value_t = CliDrawingStandard::Iso)]
        standard: CliDrawingStandard,
        /// Primary view scale factor (defaults to `1.0`).
        #[arg(long)]
        scale: Option<f64>,
        /// Optional title-block drawing title override.
        #[arg(long)]
        title: Option<String>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Run live Design-for-Manufacturing (DFM) checks on a `.calibr` document.
    Dfm {
        /// Source `.calibr` document path.
        input: PathBuf,
        /// Minimum allowed wall thickness in millimetres.
        #[arg(long)]
        min_wall: Option<f64>,
        /// Minimum required wall draft angle in degrees.
        #[arg(long)]
        min_draft_deg: Option<f64>,
        /// Maximum allowed pocket or hole aspect ratio (L/D).
        #[arg(long)]
        max_aspect: Option<f64>,
        /// Compute runtime backend (`cpu`, `wgpu`, or `cuda`).
        #[arg(long, value_enum, default_value_t = CliBackend::Cpu)]
        backend: CliBackend,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Mesh the primary solid and run Tet10 FEA on a `.calibr` document.
    Fea {
        /// Source `.calibr` document path.
        input: PathBuf,
        /// FEA study kind (`static`, `modal`, `thermal`, `elastoplastic`, `contact`, `hyperelastic`, `orthotropic`, or `thermomech`).
        #[arg(long, value_enum, default_value_t = CliFeaStudy::Static)]
        study: CliFeaStudy,
        /// Sparse CG preconditioner (`jacobi`, `chebyshev`, or `amg`).
        #[arg(long, value_enum, default_value_t = CliPreconditioner::Jacobi)]
        preconditioner: CliPreconditioner,
        /// Material preset ID from `matlr` (e.g. `al_6061_t6`, `steel_1045`, `pla_fdm`, `silicone_60a`) or legacy alias (`steel`, `aluminum`, `titanium`).
        #[arg(long, default_value = "steel")]
        material: String,
        /// Total applied load magnitude in Newtons on the opposing face.
        #[arg(long, default_value_t = 1000.0)]
        load_n: f64,
        /// Maximum target tetrahedral edge length in millimetres.
        #[arg(long)]
        max_edge_mm: Option<f64>,
        /// Temperature differential in degrees Celsius for `--study thermomech`.
        #[arg(long, default_value_t = 50.0, allow_hyphen_values = true)]
        delta_t: f64,
        /// Additive build / material Z-axis orientation (`x`, `y`, or `z`) for `--study orthotropic`.
        #[arg(long, value_enum, default_value_t = CliBuildAxis::Z)]
        build_axis: CliBuildAxis,
        /// Compute runtime backend (`cpu`, `wgpu`, or `cuda`).
        #[arg(long, value_enum, default_value_t = CliBackend::Cpu)]
        backend: CliBackend,
        /// Boundary plane to fix (`x-min`, `x-max`, `y-min`, `y-max`, `z-min`, or `z-max`).
        #[arg(long, value_enum)]
        fix_axis: Option<CliBoundaryAxis>,
        /// Boundary plane to load (`x-min`, `x-max`, `y-min`, `y-max`, `z-min`, or `z-max`).
        #[arg(long, value_enum)]
        load_axis: Option<CliBoundaryAxis>,
        /// Load force direction (`x`, `y`, `z`, `-x`, `-y`, or `-z`).
        #[arg(long, value_enum, allow_hyphen_values = true)]
        load_dir: Option<CliLoadDir>,
        /// Optional output path for MSH 4.1 mesh export.
        #[arg(long)]
        export_msh: Option<PathBuf>,
        /// Optional output path for structural `.inp` solver deck export.
        #[arg(long)]
        export_inp: Option<PathBuf>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Run the loopback AXP HTTP JSON-RPC + SSE host server backed by `calibr-axp`.
    Axp {
        /// Optional `.calibr` document path loaded into the AXP host session.
        #[arg(long)]
        file: Option<PathBuf>,
        /// Loopback bind address (e.g. `127.0.0.1:7777`).
        #[arg(long, default_value = "127.0.0.1:7777")]
        bind: String,
        /// Bearer bootstrap token for authenticating AXP HTTP requests.
        #[arg(long)]
        token: String,
    },
    /// Run the local MCP JSON-RPC 2.0 server over stdio or execute a single request.
    Mcp {
        /// Optional `.calibr` document path loaded into the MCP server.
        #[arg(long)]
        doc: Option<PathBuf>,
        /// Run newline-delimited JSON-RPC 2.0 over stdin/stdout until EOF (default when `--call` is omitted).
        #[arg(long)]
        stdio: bool,
        /// Execute a single JSON-RPC 2.0 request payload and exit.
        #[arg(long)]
        call: Option<String>,
    },
    /// Run rigid-body multi-body contact dynamics (`pgs` or `ipc` solver).
    Mbd {
        /// Preset contact dynamics scene (`coin-sorter`).
        #[arg(long, value_enum, default_value_t = CliMbdPreset::CoinSorter)]
        preset: CliMbdPreset,
        /// Contact solver backend (`pgs` or `ipc`).
        #[arg(long, value_enum, default_value_t = CliMbdSolver::Pgs)]
        solver: CliMbdSolver,
        /// Number of coins to simulate for `coin-sorter`.
        #[arg(long, default_value_t = 9)]
        coins: usize,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Run continuum fluid dynamics analyses (`pipe`, `wing`, or `lbm`) via `cfdr`.
    Cfd {
        /// CFD analysis mode (`pipe`, `wing`, or `lbm`).
        #[command(subcommand)]
        mode: CliCfdMode,
    },
    /// Generate 2.5D or 3+2 indexed CAM toolpaths, run dexel gouge verification, and emit G-code.
    Cam {
        /// Source `.calibr` document path.
        input: PathBuf,
        /// Destination G-code output file path (`.nc`).
        #[arg(short, long)]
        output: PathBuf,
        /// Post-processor controller dialect (`fanuc`, `haas`, `siemens`, `grbl`, or `linuxcnc`).
        #[arg(long, value_enum, default_value_t = CliPostDialect::Fanuc)]
        dialect: CliPostDialect,
        /// Flat endmill cutting diameter in millimeters (defaults to `6.0`).
        #[arg(long, default_value_t = 6.0)]
        tool_dia: f64,
        /// Enable 3+2 indexed workplane post-processing (`G68.2`/`CYCLE800`).
        #[arg(long)]
        indexed: bool,
        /// Indexed workplane rotary A-axis tilt in degrees.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        tilt_a: f64,
        /// Indexed workplane rotary B-axis tilt in degrees.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        tilt_b: f64,
        /// Indexed workplane rotary C-axis index in degrees.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        tilt_c: f64,
        /// Compute runtime backend (`cpu`, `wgpu`, or `cuda`).
        #[arg(long, value_enum, default_value_t = CliBackend::Cpu)]
        backend: CliBackend,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Run a deterministic textbook mechanical design accelerator calculator.
    Accel {
        /// Calculator kind (`gear`, `bolt`, `bearing`, or `spring`).
        #[arg(value_enum)]
        kind: CliAccelKind,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
}

/// Supported tessellation level-of-detail flags for `calibr convert`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliLod {
    /// Coarse interactive tessellation preset.
    Drag,
    /// High-precision engineering tessellation preset.
    Fine,
}

impl CliLod {
    const fn to_tessellation_lod(self) -> TessellationLod {
        match self {
            Self::Drag => TessellationLod::Drag,
            Self::Fine => TessellationLod::Fine,
        }
    }
}

/// Supported unit flags for `calibr new`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliUnit {
    /// Millimeters.
    Mm,
    /// International inches.
    In,
    /// Meters.
    M,
}

impl CliUnit {
    const fn to_model_unit(self) -> Unit {
        match self {
            Self::Mm => Unit::Mm,
            Self::In => Unit::In,
            Self::M => Unit::M,
        }
    }
}

/// Errors returned by CLI subcommands.
#[derive(Debug, Error)]
pub enum CliError {
    /// File system read or write failure.
    #[error("I/O error on `{path}`: {source}")]
    Io {
        /// Target file path.
        path: String,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Invalid CLI flag or value.
    #[error("invalid argument: {0}")]
    InvalidArgs(String),
    /// CST parsing, expression, DAG, or configuration failure.
    #[error("model error: {0}")]
    Model(#[from] calibr::model::ModelError),
    /// 3D feature evaluation or PTN resolution failure.
    #[error("feature error: {0}")]
    Feature(#[from] calibr::features::FeatureError),
    /// Thread pool initialization failure.
    #[error("thread pool error: {0}")]
    ThreadPool(String),
    /// JSON serialization failure.
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    /// Document validation check failed.
    #[error("check failed: {0}")]
    CheckFailed(String),
    /// STEP import or export failure.
    #[error("STEP error: {0}")]
    Step(#[from] StepError),
    /// Mesh interchange import or export failure.
    #[error("interchange error: {0}")]
    Interchange(#[from] calibr::io::IoError),
    /// Half-edge mesh preparation, decimation, or scan-to-CAD conversion failure.
    #[error("mesh error: {0}")]
    Mesh(#[from] MeshError),
    /// 2D drawing projection or export failure.
    #[error("drawing error: {0}")]
    Draw(#[from] calibr::draw::DrawError),
    /// DFM, meshing, or FEA simulation failure.
    #[error("simulation error: {0}")]
    Sim(#[from] calibr::sim::SimError),
    /// MCP or AI tooling failure.
    #[error("AI/MCP error: {0}")]
    Ai(#[from] calibr::ai::AiError),
    /// CNC CAM toolpath, dexel simulation, or post-processor failure.
    #[error("CAM error: {0}")]
    Cam(#[from] calibr::cam::CamError),
    /// Mechanical design accelerator validation or calculation failure.
    #[error("design accelerator error: {0}")]
    Accel(#[from] calibr::accel::AccelError),
    /// In-process AXP host or loopback router failure.
    #[error("AXP error: {0}")]
    Axp(#[from] calibr_axp::CalibrAxpError),
    /// Rigid-body multi-body contact dynamics failure.
    #[error("MBD error: {0}")]
    Mbd(#[from] calibr::mbd::MbdError),
    /// Continuum fluid dynamics solver failure.
    #[error("CFD error: {0}")]
    Cfd(#[from] cfdr::CfdError),
}

/// Per-body summary emitted by `calibr regen`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegenBodySummary {
    /// Body identifier.
    pub id: u64,
    /// Human-readable body name.
    pub name: String,
    /// Distinct vertex count.
    pub vertices: usize,
    /// Distinct edge count.
    pub edges: usize,
    /// Distinct face count.
    pub faces: usize,
    /// Enclosed volume in mm^3.
    pub volume_mm3: f64,
}

/// JSON report emitted by `calibr regen`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegenReport {
    /// Path evaluated.
    pub path: String,
    /// Canonical CST document hash.
    pub doc_hash: String,
    /// Active configuration identifier used, if any.
    pub active_config: Option<u64>,
    /// BLAKE3 evaluation digest.
    pub digest: String,
    /// Inactive (suppressed or rolled-back) feature IDs.
    pub skipped_features: Vec<u64>,
    /// Evaluated solid body summaries.
    pub bodies: Vec<RegenBodySummary>,
}

/// Mass property projection used by `calibr mass`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MassPropsSummary {
    /// Enclosed volume in mm^3.
    pub volume_mm3: f64,
    /// Boundary surface area in mm^2.
    pub surface_area_mm2: f64,
    /// Total mass in kg.
    pub mass_kg: f64,
    /// Material density in kg/mm^3.
    pub density_kg_mm3: f64,
    /// Center of mass `[cx, cy, cz]` in mm.
    pub centroid_mm: [f64; 3],
    /// Principal moments of inertia `[I1, I2, I3]` about centroid.
    pub principal_moments: [f64; 3],
    /// Minimum bounding box corner `[min_x, min_y, min_z]` in mm.
    pub bbox_min_mm: [f64; 3],
    /// Maximum bounding box corner `[max_x, max_y, max_z]` in mm.
    pub bbox_max_mm: [f64; 3],
}

/// Per-body mass report entry emitted by `calibr mass`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BodyMassReport {
    /// Body identifier.
    pub id: u64,
    /// Body name.
    pub name: String,
    /// Exact mass properties for this body.
    pub properties: MassPropsSummary,
}

/// JSON report emitted by `calibr mass`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MassReport {
    /// Path evaluated.
    pub path: String,
    /// Active configuration identifier used, if any.
    pub active_config: Option<u64>,
    /// Density in kg/m^3.
    pub density_kg_m3: f64,
    /// Per-body mass properties in deterministic body order.
    pub bodies: Vec<BodyMassReport>,
    /// Parallel-axis combined mass properties across all bodies.
    pub combined: Option<MassPropsSummary>,
}

/// Parameter comparison row emitted by `calibr diff`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ParamDelta {
    /// Parameter name.
    pub name: String,
    /// Change kind (`added`, `removed`, or `changed`).
    pub status: String,
    /// Previous SI value (`None` if added).
    pub old_si: Option<f64>,
    /// New SI value (`None` if removed).
    pub new_si: Option<f64>,
}

/// Body mass comparison row emitted by `calibr diff`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BodyMassDelta {
    /// Body identifier.
    pub id: u64,
    /// Body name.
    pub name: String,
    /// Change kind (`added`, `removed`, `changed`, or `unchanged`).
    pub status: String,
    /// Previous volume in mm^3.
    pub old_volume_mm3: Option<f64>,
    /// New volume in mm^3.
    pub new_volume_mm3: Option<f64>,
    /// Previous mass in kg.
    pub old_mass_kg: Option<f64>,
    /// New mass in kg.
    pub new_mass_kg: Option<f64>,
}

/// JSON report emitted by `calibr diff`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DiffReport {
    /// Old document hash.
    pub old_doc_hash: String,
    /// New document hash.
    pub new_doc_hash: String,
    /// Old evaluation digest.
    pub old_digest: String,
    /// New evaluation digest.
    pub new_digest: String,
    /// Whether the final evaluated geometry digest changed.
    pub geometry_changed: bool,
    /// Differing resolved parameters.
    pub parameter_deltas: Vec<ParamDelta>,
    /// Features added in the new document.
    pub added_features: Vec<u64>,
    /// Features removed in the new document.
    pub removed_features: Vec<u64>,
    /// Per-body mass comparisons.
    pub body_deltas: Vec<BodyMassDelta>,
}

/// JSON report emitted by `calibr check`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CheckReport {
    /// Path checked.
    pub path: String,
    /// True when parse, DAG, regen, manifold/Euler, and volume checks all succeed.
    pub passed: bool,
    /// Canonical CST document hash.
    pub doc_hash: String,
    /// Active configuration identifier checked, if any.
    pub active_config: Option<u64>,
    /// Number of active evaluated features.
    pub active_features: usize,
    /// Number of skipped features.
    pub skipped_features: usize,
    /// Validated bodies with topology and volume counts.
    pub bodies: Vec<RegenBodySummary>,
    /// BLAKE3 evaluation digest.
    pub digest: String,
}

/// JSON report emitted by `calibr convert`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConvertReport {
    /// Source file path.
    pub input: String,
    /// Destination file path.
    pub output: String,
    /// Target format identifier (`calibr`, `step`, `iges`, `stl`, `obj`, `glb`, or `3mf`).
    pub format: String,
    /// Number of exported bodies or mesh objects.
    pub bodies: usize,
    /// Total triangle count written (0 for exact B-Rep STEP exports).
    pub triangles: usize,
    /// Total bytes written to `output`.
    pub bytes_written: usize,
}

/// JSON report emitted by `calibr heal`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HealReport {
    /// Source STEP file path.
    pub input: String,
    /// Destination healed STEP AP242 file path.
    pub output: String,
    /// Maximum sewing tolerance in millimetres used during healing.
    pub tolerance_mm: f64,
    /// Total bytes written to `output`.
    pub bytes_written: usize,
    /// STEP import and healing statistics.
    #[serde(flatten)]
    pub report: StepImportReport,
}

/// Dispatches a parsed [`Cli`] command and returns rendered stdout text.
pub fn dispatch(cli: Cli) -> Result<String, CliError> {
    match cli.command {
        Command::New { path, units, name } => cmd_new(&path, units, &name),
        Command::Regen {
            path,
            config,
            threads,
            json,
        } => cmd_regen(&path, config, threads, json),
        Command::Mass {
            path,
            config,
            density,
            json,
        } => cmd_mass(&path, config, density, json),
        Command::Diff {
            old_path,
            new_path,
            json,
        } => cmd_diff(&old_path, &new_path, json),
        Command::Check { path, config, json } => cmd_check(&path, config, json),
        Command::Convert {
            input,
            output,
            config,
            lod,
            decimate_ratio,
            scale,
            json,
        } => cmd_convert(&input, &output, config, lod, decimate_ratio, scale, json),
        Command::Heal {
            input,
            output,
            tol,
            json,
        } => cmd_heal(&input, &output, tol, json),
        Command::Draw {
            input,
            output,
            standard,
            scale,
            title,
            json,
        } => cmd_draw(&input, &output, standard, scale, title.as_deref(), json),
        Command::Dfm {
            input,
            min_wall,
            min_draft_deg,
            max_aspect,
            backend,
            json,
        } => cmd_dfm(&input, min_wall, min_draft_deg, max_aspect, backend, json),
        Command::Fea {
            input,
            study,
            preconditioner,
            material,
            load_n,
            max_edge_mm,
            delta_t,
            build_axis,
            backend,
            fix_axis,
            load_axis,
            load_dir,
            export_msh,
            export_inp,
            json,
        } => cmd_fea(
            &input,
            study,
            preconditioner,
            &material,
            load_n,
            max_edge_mm,
            delta_t,
            build_axis,
            backend,
            fix_axis,
            load_axis,
            load_dir,
            export_msh.as_deref(),
            export_inp.as_deref(),
            json,
        ),
        Command::Axp { file, bind, token } => cmd_axp(file.as_deref(), &bind, &token),
        Command::Mcp { doc, stdio, call } => cmd_mcp(doc.as_deref(), stdio, call.as_deref()),
        Command::Mbd {
            preset,
            solver,
            coins,
            json,
        } => cmd_mbd(preset, solver, coins, json),
        Command::Cfd { mode } => cmd_cfd(mode),
        Command::Cam {
            input,
            output,
            dialect,
            tool_dia,
            indexed,
            tilt_a,
            tilt_b,
            tilt_c,
            backend,
            json,
        } => cmd_cam(
            &input, &output, dialect, tool_dia, indexed, tilt_a, tilt_b, tilt_c, backend, json,
        ),
        Command::Accel { kind, json } => cmd_accel(kind, json),
    }
}

/// Creates a valid starter `.calibr` CST document at `path`.
pub fn cmd_new(path: &Path, units: CliUnit, name: &str) -> Result<String, CliError> {
    let trimmed_name = name.trim();
    if trimmed_name.is_empty() {
        return Err(CliError::InvalidArgs(
            "part name must not be empty".to_string(),
        ));
    }
    let clean_name = trimmed_name.replace('"', "'");
    let model_unit = units.to_model_unit();
    let (w, d, h, bore) = match units {
        CliUnit::Mm => ("80 mm", "40 mm", "12 mm", "10 mm"),
        CliUnit::In => ("3 in", "1.5 in", "0.5 in", "0.375 in"),
        CliUnit::M => ("0.08 m", "0.04 m", "0.012 m", "0.01 m"),
    };

    let content = format!(
        concat!(
            "calibr 1\n",
            "units {unit}\n",
            "lifecycle in_work\n",
            "active_config 1\n",
            "param width = {w}\n",
            "param depth = {d}\n",
            "param height = {h}\n",
            "param hole_diameter = {bore}\n",
            "body 1 \"{name}\"\n",
            "feature 1 box \"Base Block\" body=1 {{\n",
            "    width = width\n",
            "    depth = depth\n",
            "    height = height\n",
            "}}\n",
            "feature 2 hole \"Mounting Bore\" body=1 deps=1 {{\n",
            "    on_face = face:1:0:cap_end:0\n",
            "    diameter = hole_diameter\n",
            "}}\n",
            "config 1 \"Default\" {{\n",
            "    suppress 2 = false\n",
            "}}\n",
            "config 2 \"Blank\" {{\n",
            "    suppress 2 = true\n",
            "}}\n"
        ),
        unit = model_unit,
        w = w,
        d = d,
        h = h,
        bore = bore,
        name = clean_name
    );

    // Ensure generated template parses cleanly before writing.
    let _ = CstDocument::parse(&content)?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| CliError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    fs::write(path, content).map_err(|source| CliError::Io {
        path: path.display().to_string(),
        source,
    })?;

    Ok(format!(
        "created {} (units: {model_unit}, body: \"{clean_name}\")\n",
        path.display()
    ))
}

/// Regenerates the document at `path` and returns formatted summary or JSON.
pub fn cmd_regen(
    path: &Path,
    config: Option<u64>,
    threads: Option<usize>,
    json: bool,
) -> Result<String, CliError> {
    let doc = read_and_parse(path)?;
    let mut cfg = EvaluatorConfig::default();
    if threads == Some(1) {
        cfg.parallel = false;
    }
    let eval = evaluate_with_threads(&doc, config.map(ConfigId), &cfg, threads)?;
    let report = build_regen_report(path, &eval);

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let mut out = format!(
        "regen {}: digest={}, bodies={}, skipped={}\n",
        report.path,
        report.digest,
        report.bodies.len(),
        report.skipped_features.len()
    );
    for b in &report.bodies {
        out.push_str(&format!(
            "  body {} \"{}\": V={} E={} F={} vol={:.6} mm^3\n",
            b.id, b.name, b.vertices, b.edges, b.faces, b.volume_mm3
        ));
    }
    Ok(out)
}

/// Evaluates the document at `path` and formats exact per-body and combined mass properties.
pub fn cmd_mass(
    path: &Path,
    config: Option<u64>,
    density: Option<f64>,
    json: bool,
) -> Result<String, CliError> {
    let doc = read_and_parse(path)?;
    let mut cfg = EvaluatorConfig::default();
    if let Some(d) = density {
        if !d.is_finite() || d <= 0.0 {
            return Err(CliError::InvalidArgs(format!(
                "density must be finite and positive, got {d}"
            )));
        }
        cfg.density_kg_m3 = d;
    }
    let eval = evaluate_document(&doc, config.map(ConfigId), &BTreeMap::new(), &cfg)?;
    macro_rules! summarize_mass {
        ($m:expr) => {{
            let m = $m;
            MassPropsSummary {
                volume_mm3: m.volume,
                surface_area_mm2: m.surface_area,
                mass_kg: m.mass,
                density_kg_mm3: m.density,
                centroid_mm: m.centroid,
                principal_moments: m.principal_moments,
                bbox_min_mm: m.bounding_box.0,
                bbox_max_mm: m.bounding_box.1,
            }
        }};
    }
    let report = MassReport {
        path: path.display().to_string(),
        active_config: eval.active_config.map(|c| c.0),
        density_kg_m3: cfg.density_kg_m3,
        bodies: eval
            .bodies
            .values()
            .map(|b| BodyMassReport {
                id: b.id.0,
                name: b.name.clone(),
                properties: summarize_mass!(&b.mass),
            })
            .collect(),
        combined: eval.combined_mass.as_ref().map(|m| summarize_mass!(m)),
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let mut out = format!(
        "mass {} (density={:.2} kg/m^3):\n",
        report.path, report.density_kg_m3
    );
    for b in &report.bodies {
        let p = &b.properties;
        out.push_str(&format!(
            "  body {} \"{}\": vol={:.6} mm^3, area={:.6} mm^2, mass={:.6} kg, centroid=[{:.4}, {:.4}, {:.4}] mm\n",
            b.id,
            b.name,
            p.volume_mm3,
            p.surface_area_mm2,
            p.mass_kg,
            p.centroid_mm[0],
            p.centroid_mm[1],
            p.centroid_mm[2]
        ));
    }
    if let Some(c) = &report.combined {
        out.push_str(&format!(
            "  combined: vol={:.6} mm^3, area={:.6} mm^2, mass={:.6} kg, bbox=[{:.3},{:.3},{:.3}]..[{:.3},{:.3},{:.3}] mm\n",
            c.volume_mm3,
            c.surface_area_mm2,
            c.mass_kg,
            c.bbox_min_mm[0],
            c.bbox_min_mm[1],
            c.bbox_min_mm[2],
            c.bbox_max_mm[0],
            c.bbox_max_mm[1],
            c.bbox_max_mm[2]
        ));
    }
    Ok(out)
}

/// Compares two `.calibr` documents structurally and geometrically.
pub fn cmd_diff(old_path: &Path, new_path: &Path, json: bool) -> Result<String, CliError> {
    let old_doc = read_and_parse(old_path)?;
    let new_doc = read_and_parse(new_path)?;
    let old_state = FamilyTable::from_document(&old_doc)?.resolve(&old_doc, None)?;
    let new_state = FamilyTable::from_document(&new_doc)?.resolve(&new_doc, None)?;

    let cfg = EvaluatorConfig::default();
    let old_eval = evaluate_document(&old_doc, None, &BTreeMap::new(), &cfg)?;
    let new_eval = evaluate_document(&new_doc, None, &BTreeMap::new(), &cfg)?;

    let mut all_param_names = BTreeSet::new();
    all_param_names.extend(old_state.parameters.values().keys().cloned());
    all_param_names.extend(new_state.parameters.values().keys().cloned());

    let mut parameter_deltas = Vec::new();
    for name in all_param_names {
        let ov = old_state.parameters.get(&name).map(|q| q.value);
        let nv = new_state.parameters.get(&name).map(|q| q.value);
        match (ov, nv) {
            (None, Some(n)) => parameter_deltas.push(ParamDelta {
                name,
                status: "added".to_string(),
                old_si: None,
                new_si: Some(n),
            }),
            (Some(o), None) => parameter_deltas.push(ParamDelta {
                name,
                status: "removed".to_string(),
                old_si: Some(o),
                new_si: None,
            }),
            (Some(o), Some(n)) if (o - n).abs() > 1e-12 => parameter_deltas.push(ParamDelta {
                name,
                status: "changed".to_string(),
                old_si: Some(o),
                new_si: Some(n),
            }),
            _ => {}
        }
    }

    let old_fids: BTreeSet<FeatureId> = old_doc.features().into_iter().map(|f| f.id).collect();
    let new_fids: BTreeSet<FeatureId> = new_doc.features().into_iter().map(|f| f.id).collect();
    let added_features: Vec<u64> = new_fids.difference(&old_fids).map(|id| id.0).collect();
    let removed_features: Vec<u64> = old_fids.difference(&new_fids).map(|id| id.0).collect();

    let mut all_bids = BTreeSet::new();
    all_bids.extend(old_eval.bodies.keys().copied());
    all_bids.extend(new_eval.bodies.keys().copied());

    let mut body_deltas = Vec::new();
    for bid in all_bids {
        match (old_eval.bodies.get(&bid), new_eval.bodies.get(&bid)) {
            (None, Some(nb)) => body_deltas.push(BodyMassDelta {
                id: bid.0,
                name: nb.name.clone(),
                status: "added".to_string(),
                old_volume_mm3: None,
                new_volume_mm3: Some(nb.mass.volume),
                old_mass_kg: None,
                new_mass_kg: Some(nb.mass.mass),
            }),
            (Some(ob), None) => body_deltas.push(BodyMassDelta {
                id: bid.0,
                name: ob.name.clone(),
                status: "removed".to_string(),
                old_volume_mm3: Some(ob.mass.volume),
                new_volume_mm3: None,
                old_mass_kg: Some(ob.mass.mass),
                new_mass_kg: None,
            }),
            (Some(ob), Some(nb)) => {
                let dv = (nb.mass.volume - ob.mass.volume).abs();
                let changed = dv > 1e-9 || ob.mass.centroid != nb.mass.centroid;
                body_deltas.push(BodyMassDelta {
                    id: bid.0,
                    name: nb.name.clone(),
                    status: if changed {
                        "changed".to_string()
                    } else {
                        "unchanged".to_string()
                    },
                    old_volume_mm3: Some(ob.mass.volume),
                    new_volume_mm3: Some(nb.mass.volume),
                    old_mass_kg: Some(ob.mass.mass),
                    new_mass_kg: Some(nb.mass.mass),
                });
            }
            (None, None) => {}
        }
    }

    let report = DiffReport {
        old_doc_hash: old_eval.doc_hash.to_hex(),
        new_doc_hash: new_eval.doc_hash.to_hex(),
        old_digest: old_eval.digest.to_hex(),
        new_digest: new_eval.digest.to_hex(),
        geometry_changed: old_eval.digest != new_eval.digest,
        parameter_deltas,
        added_features,
        removed_features,
        body_deltas,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let mut out = format!(
        "diff {} -> {}: geometry_changed={}\n",
        old_path.display(),
        new_path.display(),
        report.geometry_changed
    );
    out.push_str(&format!(
        "  digest: {} -> {}\n",
        report.old_digest, report.new_digest
    ));
    for pd in &report.parameter_deltas {
        out.push_str(&format!(
            "  param {} [{}]: {:?} -> {:?} (SI)\n",
            pd.name, pd.status, pd.old_si, pd.new_si
        ));
    }
    for bd in &report.body_deltas {
        out.push_str(&format!(
            "  body {} \"{}\" [{}]: vol {:?} -> {:?} mm^3\n",
            bd.id, bd.name, bd.status, bd.old_volume_mm3, bd.new_volume_mm3
        ));
    }
    Ok(out)
}

/// Performs syntax, DAG, parameter, regeneration, manifold/Euler, and volume checks on `path`.
pub fn cmd_check(path: &Path, config: Option<u64>, json: bool) -> Result<String, CliError> {
    let doc = read_and_parse(path)?;
    let cfg_id = config.map(ConfigId);
    let resolved = FamilyTable::from_document(&doc)?.resolve(&doc, cfg_id)?;
    let eval_cfg = EvaluatorConfig {
        validate_topology: true,
        ..EvaluatorConfig::default()
    };
    let eval = evaluate_document(&doc, cfg_id, &BTreeMap::new(), &eval_cfg)?;

    if eval.bodies.is_empty() {
        return Err(CliError::CheckFailed(
            "document produced zero evaluated solid bodies".to_string(),
        ));
    }
    for (&bid, body) in &eval.bodies {
        body.solid.validate()?;
        if !body.mass.volume.is_finite() || body.mass.volume <= 0.0 {
            return Err(CliError::CheckFailed(format!(
                "body {bid} has non-positive volume {}",
                body.mass.volume
            )));
        }
    }

    let regen = build_regen_report(path, &eval);
    let report = CheckReport {
        path: path.display().to_string(),
        passed: true,
        doc_hash: regen.doc_hash,
        active_config: regen.active_config,
        active_features: resolved.plan.active_order.len(),
        skipped_features: eval.skipped_features.len(),
        bodies: regen.bodies,
        digest: regen.digest,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    Ok(format!(
        "check OK: {} (bodies={}, active_features={}, digest={})\n",
        report.path,
        report.bodies.len(),
        report.active_features,
        report.digest
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConvertFormat {
    Calibr,
    Step,
    Iges,
    Fcstd,
    ThreeDm,
    F3d,
    Stl,
    Obj,
    Glb,
    ThreeMf,
}

impl ConvertFormat {
    fn from_path(path: &Path) -> Result<Self, CliError> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .ok_or_else(|| {
                CliError::InvalidArgs(format!(
                    "file `{}` has no recognized extension",
                    path.display()
                ))
            })?;
        match ext.as_str() {
            "calibr" => Ok(Self::Calibr),
            "step" | "stp" => Ok(Self::Step),
            "igs" | "iges" => Ok(Self::Iges),
            "fcstd" => Ok(Self::Fcstd),
            "3dm" => Ok(Self::ThreeDm),
            "f3d" | "f3z" => Ok(Self::F3d),
            "stl" => Ok(Self::Stl),
            "obj" => Ok(Self::Obj),
            "glb" => Ok(Self::Glb),
            "3mf" => Ok(Self::ThreeMf),
            other => Err(CliError::InvalidArgs(format!(
                "unsupported format `.{other}` on `{}`",
                path.display()
            ))),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Calibr => "calibr",
            Self::Step => "step",
            Self::Iges => "iges",
            Self::Fcstd => "fcstd",
            Self::ThreeDm => "3dm",
            Self::F3d => "f3d",
            Self::Stl => "stl",
            Self::Obj => "obj",
            Self::Glb => "glb",
            Self::ThreeMf => "3mf",
        }
    }

    const fn is_mesh(self) -> bool {
        matches!(self, Self::Stl | Self::Obj | Self::Glb | Self::ThreeMf)
    }

    const fn is_cad(self) -> bool {
        matches!(self, Self::Step | Self::Iges)
    }
}

/// Converts between `.calibr`, STEP (`.step`/`.stp`), IGES (`.igs`/`.iges`), `.FCStd`, `.3dm`,
/// `.f3d`/`.f3z`, and mesh formats (`.stl`/`.obj`/`.glb`/`.3mf`), including scan-to-CAD
/// reconstruction.
pub fn cmd_convert(
    input: &Path,
    output: &Path,
    config: Option<u64>,
    lod: CliLod,
    decimate_ratio: Option<f64>,
    scale: Option<f64>,
    json: bool,
) -> Result<String, CliError> {
    let in_fmt = ConvertFormat::from_path(input)?;
    let out_fmt = ConvertFormat::from_path(output)?;

    if let Some(ratio) = decimate_ratio
        && (!ratio.is_finite() || ratio <= 0.0 || ratio > 1.0)
    {
        return Err(CliError::InvalidArgs(format!(
            "decimate-ratio must be finite and in (0.0, 1.0], got {ratio}"
        )));
    }
    if let Some(s) = scale
        && (!s.is_finite() || s <= 0.0)
    {
        return Err(CliError::InvalidArgs(format!(
            "scale must be finite and positive, got {s}"
        )));
    }

    let allowed = match in_fmt {
        ConvertFormat::Calibr | ConvertFormat::Step | ConvertFormat::Iges => {
            out_fmt.is_cad() || out_fmt.is_mesh()
        }
        ConvertFormat::Fcstd | ConvertFormat::ThreeDm | ConvertFormat::F3d => {
            out_fmt == ConvertFormat::Calibr || out_fmt.is_cad() || out_fmt.is_mesh()
        }
        ConvertFormat::Stl | ConvertFormat::Obj | ConvertFormat::Glb | ConvertFormat::ThreeMf => {
            out_fmt.is_mesh() || out_fmt.is_cad()
        }
    };
    if !allowed {
        return Err(CliError::InvalidArgs(format!(
            "conversion from {} to {} is not supported",
            in_fmt.as_str(),
            out_fmt.as_str()
        )));
    }

    let (bodies, triangles, bytes_written) = match in_fmt {
        ConvertFormat::Calibr => {
            let doc = read_and_parse(input)?;
            let eval_cfg = EvaluatorConfig::default();
            let eval = evaluate_document(&doc, config.map(ConfigId), &BTreeMap::new(), &eval_cfg)?;
            if eval.bodies.is_empty() {
                return Err(CliError::CheckFailed(
                    "document produced zero evaluated solid bodies".to_string(),
                ));
            }
            if out_fmt == ConvertFormat::Step {
                let step_text = export_evaluation_to_step(&eval, &stem_or_default(output))?;
                let written = write_output_bytes(output, step_text.as_bytes())?;
                (eval.bodies.len(), 0, written)
            } else if out_fmt == ConvertFormat::Iges {
                let iges_text = export_evaluation_to_iges(&eval, &stem_or_default(output))?;
                let written = write_output_bytes(output, iges_text.as_bytes())?;
                (eval.bodies.len(), 0, written)
            } else {
                let mut meshes = Vec::with_capacity(eval.bodies.len());
                let tess_lod = lod.to_tessellation_lod();
                for body in eval.bodies.values() {
                    meshes.push(IoMesh::from_solid(
                        &body.name,
                        &body.solid.model,
                        body.solid.solid,
                        tess_lod,
                        None,
                    )?);
                }
                export_meshes(&meshes, output, out_fmt)?
            }
        }
        ConvertFormat::Step => {
            let raw = read_text(input)?;
            let step_doc = import_step(&raw, &StepImportConfig::default())?;
            if step_doc.bodies.is_empty() {
                return Err(CliError::CheckFailed(
                    "STEP input produced zero bodies".to_string(),
                ));
            }
            if out_fmt == ConvertFormat::Step {
                let export_cfg = StepExportConfig {
                    name: stem_or_default(output),
                    ..StepExportConfig::default()
                };
                let step_text = export_step(&step_doc.model, &step_doc.bodies, &export_cfg)?;
                let written = write_output_bytes(output, step_text.as_bytes())?;
                (step_doc.bodies.len(), 0, written)
            } else if out_fmt == ConvertFormat::Iges {
                let iges_cfg = IgesConfig {
                    product_name: stem_or_default(output),
                    ..IgesConfig::default()
                };
                let iges_text = export_iges(&step_doc.model, &iges_cfg)?;
                let written = write_output_bytes(output, iges_text.as_bytes())?;
                (step_doc.bodies.len(), 0, written)
            } else {
                let tess_lod = lod.to_tessellation_lod();
                let mut meshes = Vec::with_capacity(step_doc.bodies.len());
                for body in &step_doc.bodies {
                    let solid_id = match body.kind {
                        StepBodyKind::ClosedSolid(sid) => sid,
                        StepBodyKind::OpenSurface(_) => {
                            return Err(CliError::InvalidArgs(format!(
                                "body '{}' is an open surface and cannot be tessellated as a closed solid; run `calibr heal` first",
                                body.name
                            )));
                        }
                    };
                    let color = body.color.map(step_rgb_to_rgba);
                    let mut mesh =
                        IoMesh::from_solid(&body.name, &step_doc.model, solid_id, tess_lod, color)?;
                    if !body.placement.is_identity(1e-12) {
                        apply_placement_to_mesh(&mut mesh, &body.placement);
                    }
                    meshes.push(mesh);
                }
                export_meshes(&meshes, output, out_fmt)?
            }
        }
        ConvertFormat::Iges => {
            let raw = read_text(input)?;
            let iges_report = import_iges(&raw)?;
            let total_bodies = iges_report.solids.len() + iges_report.open_shells.len();
            if total_bodies == 0 {
                return Err(CliError::CheckFailed(
                    "IGES input produced zero solids or open shells".to_string(),
                ));
            }
            if out_fmt == ConvertFormat::Iges {
                let iges_cfg = IgesConfig {
                    product_name: stem_or_default(output),
                    ..IgesConfig::default()
                };
                let iges_text = export_iges(&iges_report.model, &iges_cfg)?;
                let written = write_output_bytes(output, iges_text.as_bytes())?;
                (total_bodies, 0, written)
            } else if out_fmt == ConvertFormat::Step {
                let mut step_bodies = Vec::with_capacity(total_bodies);
                for (idx, &sid) in iges_report.solids.iter().enumerate() {
                    step_bodies.push(StepBody {
                        name: format!("Solid_{}", idx + 1),
                        kind: StepBodyKind::ClosedSolid(sid),
                        color: None,
                        face_colors: BTreeMap::new(),
                        placement: StepPlacement::identity(),
                    });
                }
                for (idx, &sh_id) in iges_report.open_shells.iter().enumerate() {
                    step_bodies.push(StepBody {
                        name: format!("Shell_{}", idx + 1),
                        kind: StepBodyKind::OpenSurface(sh_id),
                        color: None,
                        face_colors: BTreeMap::new(),
                        placement: StepPlacement::identity(),
                    });
                }
                let export_cfg = StepExportConfig {
                    protocol: StepProtocol::Ap242,
                    unit: StepLengthUnit::Millimetre,
                    name: stem_or_default(output),
                    ..StepExportConfig::default()
                };
                let step_text = export_step(&iges_report.model, &step_bodies, &export_cfg)?;
                let written = write_output_bytes(output, step_text.as_bytes())?;
                (total_bodies, 0, written)
            } else {
                if iges_report.solids.is_empty() {
                    return Err(CliError::InvalidArgs(
                        "IGES input contains only open surfaces and no closed solids to tessellate"
                            .to_string(),
                    ));
                }
                let tess_lod = lod.to_tessellation_lod();
                let mut meshes = Vec::with_capacity(iges_report.solids.len());
                for (idx, &sid) in iges_report.solids.iter().enumerate() {
                    meshes.push(IoMesh::from_solid(
                        format!("Solid_{}", idx + 1),
                        &iges_report.model,
                        sid,
                        tess_lod,
                        None,
                    )?);
                }
                export_meshes(&meshes, output, out_fmt)?
            }
        }
        ConvertFormat::Fcstd => {
            let bytes = read_bytes(input)?;
            let fcstd_doc = import_fcstd_bytes(&bytes)?;
            if out_fmt == ConvertFormat::Calibr {
                let cst = fcstd_doc.to_calibr_cst();
                let written = write_output_bytes(output, cst.as_bytes())?;
                (1, 0, written)
            } else {
                let (model, solids) = fcstd_to_brep(&fcstd_doc)?;
                if solids.is_empty() {
                    return Err(CliError::CheckFailed(
                        ".FCStd input produced zero B-Rep solids".to_string(),
                    ));
                }
                export_brep_solids(&model, &solids, output, out_fmt, lod)?
            }
        }
        ConvertFormat::ThreeDm => {
            let bytes = read_bytes(input)?;
            let three_dm_doc = import_3dm_bytes(&bytes)?;
            if out_fmt == ConvertFormat::Calibr {
                let cst = three_dm_to_calibr_cst(&three_dm_doc, &stem_or_default(output))?;
                let written = write_output_bytes(output, cst.as_bytes())?;
                (1, 0, written)
            } else {
                let mut meshes = three_dm_to_meshes(&three_dm_doc)?;
                if out_fmt.is_cad() {
                    convert_meshes_to_cad(&meshes, output, out_fmt, decimate_ratio, scale)?
                } else {
                    if let Some(s) = scale
                        && (s - 1.0).abs() > 1e-12
                    {
                        for mesh in &mut meshes {
                            for p in &mut mesh.positions {
                                p[0] *= s;
                                p[1] *= s;
                                p[2] *= s;
                            }
                        }
                    }
                    export_meshes(&meshes, output, out_fmt)?
                }
            }
        }
        ConvertFormat::F3d => {
            let bytes = read_bytes(input)?;
            let f3d_doc = import_f3d_bytes(&bytes)?;
            if out_fmt == ConvertFormat::Calibr {
                let cst = f3d_doc.to_calibr_cst();
                let written = write_output_bytes(output, cst.as_bytes())?;
                (1, 0, written)
            } else {
                let (model, solids) = f3d_to_brep(&f3d_doc, Some(&bytes))?;
                if solids.is_empty() {
                    return Err(CliError::CheckFailed(
                        ".f3d/.f3z input produced zero B-Rep solids".to_string(),
                    ));
                }
                export_brep_solids(&model, &solids, output, out_fmt, lod)?
            }
        }
        ConvertFormat::Stl | ConvertFormat::Obj | ConvertFormat::Glb | ConvertFormat::ThreeMf => {
            let mut meshes = import_meshes(input, in_fmt)?;
            if meshes.is_empty() {
                return Err(CliError::CheckFailed(
                    "mesh input produced zero meshes".to_string(),
                ));
            }
            if out_fmt.is_cad() {
                convert_meshes_to_cad(&meshes, output, out_fmt, decimate_ratio, scale)?
            } else {
                if let Some(s) = scale
                    && (s - 1.0).abs() > 1e-12
                {
                    for mesh in &mut meshes {
                        for p in &mut mesh.positions {
                            p[0] *= s;
                            p[1] *= s;
                            p[2] *= s;
                        }
                    }
                }
                export_meshes(&meshes, output, out_fmt)?
            }
        }
    };

    let report = ConvertReport {
        input: input.display().to_string(),
        output: output.display().to_string(),
        format: out_fmt.as_str().to_string(),
        bodies,
        triangles,
        bytes_written,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    Ok(format!(
        "converted {} -> {} (format={}, bodies={}, triangles={}, bytes_written={})\n",
        report.input,
        report.output,
        report.format,
        report.bodies,
        report.triangles,
        report.bytes_written
    ))
}

/// Imports a STEP file with tolerant healing, re-exports AP242 STEP to `output`, and reports repairs.
pub fn cmd_heal(
    input: &Path,
    output: &Path,
    tol: Option<f64>,
    json: bool,
) -> Result<String, CliError> {
    let sew_max_tolerance_mm = match tol {
        Some(t) => {
            if !t.is_finite() || t <= 0.0 {
                return Err(CliError::InvalidArgs(format!(
                    "tolerance must be finite and positive, got {t}"
                )));
            }
            t
        }
        None => StepImportConfig::default().sew_max_tolerance_mm,
    };

    let raw = read_text(input)?;
    let import_cfg = StepImportConfig {
        heal: true,
        sew_max_tolerance_mm,
        ..StepImportConfig::default()
    };
    let step_doc = import_step(&raw, &import_cfg)?;
    if step_doc.bodies.is_empty() {
        return Err(CliError::CheckFailed(
            "STEP input produced zero bodies".to_string(),
        ));
    }

    let export_cfg = StepExportConfig {
        protocol: StepProtocol::Ap242,
        unit: StepLengthUnit::Millimetre,
        name: stem_or_default(output),
        ..StepExportConfig::default()
    };
    let healed_step = export_step(&step_doc.model, &step_doc.bodies, &export_cfg)?;
    let bytes_written = write_output_bytes(output, healed_step.as_bytes())?;

    let report = HealReport {
        input: input.display().to_string(),
        output: output.display().to_string(),
        tolerance_mm: sew_max_tolerance_mm,
        bytes_written,
        report: step_doc.report,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let r = &report.report;
    let mut out = format!(
        "heal {} -> {} (tol={:.6} mm, bytes_written={}):\n",
        report.input, report.output, report.tolerance_mm, report.bytes_written
    );
    out.push_str(&format!(
        "  closed_solids={}, open_surfaces={}, merged_vertices={}, merged_edges={}, split_edges={}, flipped_faces={}, removed_slivers={}, repaired_pcurves={}\n",
        r.closed_solids,
        r.open_surfaces,
        r.merged_vertices,
        r.merged_edges,
        r.split_edges,
        r.flipped_faces,
        r.removed_slivers,
        r.repaired_pcurves,
    ));
    for warning in &r.warnings {
        out.push_str(&format!("  warning: {warning}\n"));
    }
    Ok(out)
}

fn export_evaluation_to_step(eval: &PartEvaluation, name: &str) -> Result<String, CliError> {
    let export_cfg = StepExportConfig {
        protocol: StepProtocol::Ap242,
        unit: StepLengthUnit::Millimetre,
        name: name.to_string(),
        ..StepExportConfig::default()
    };

    if eval.bodies.len() == 1
        && let Some(body) = eval.bodies.values().next()
    {
        let step_body = StepBody {
            name: body.name.clone(),
            kind: StepBodyKind::ClosedSolid(body.solid.solid),
            color: None,
            face_colors: BTreeMap::new(),
            placement: StepPlacement::identity(),
        };
        return Ok(export_step(&body.solid.model, &[step_body], &export_cfg)?);
    }

    let mut combined = BrepModel::new();
    let mut step_bodies = Vec::with_capacity(eval.bodies.len());
    for body in eval.bodies.values() {
        let new_solid = copy_solid_into_model(&body.solid.model, body.solid.solid, &mut combined)?;
        step_bodies.push(StepBody {
            name: body.name.clone(),
            kind: StepBodyKind::ClosedSolid(new_solid),
            color: None,
            face_colors: BTreeMap::new(),
            placement: StepPlacement::identity(),
        });
    }
    Ok(export_step(&combined, &step_bodies, &export_cfg)?)
}

fn export_evaluation_to_iges(eval: &PartEvaluation, name: &str) -> Result<String, CliError> {
    let iges_cfg = IgesConfig {
        product_name: name.to_string(),
        ..IgesConfig::default()
    };

    if eval.bodies.len() == 1
        && let Some(body) = eval.bodies.values().next()
    {
        return Ok(export_iges(&body.solid.model, &iges_cfg)?);
    }

    let mut combined = BrepModel::new();
    for body in eval.bodies.values() {
        let _ = copy_solid_into_model(&body.solid.model, body.solid.solid, &mut combined)?;
    }
    Ok(export_iges(&combined, &iges_cfg)?)
}

fn convert_meshes_to_cad(
    meshes: &[IoMesh],
    output: &Path,
    out_fmt: ConvertFormat,
    decimate_ratio: Option<f64>,
    scale: Option<f64>,
) -> Result<(usize, usize, usize), CliError> {
    let mut combined = BrepModel::new();
    let mut step_bodies = Vec::with_capacity(meshes.len());
    let fit_cfg = FitConfig::default();

    for (idx, mesh) in meshes.iter().enumerate() {
        let mut he = HalfEdgeMesh::from_indexed_triangles(&mesh.positions, &mesh.triangles)?;
        let _prep = he.prepare_scan_mesh(1e-4);
        if let Some(s) = scale
            && (s - 1.0).abs() > 1e-12
        {
            he.scale_xyz([0.0, 0.0, 0.0], [s, s, s]);
        }
        if let Some(ratio) = decimate_ratio
            && ratio < 1.0
        {
            let target_tris = ((he.face_count() as f64) * ratio).round().max(4.0) as usize;
            he = qem_decimate(&he, target_tris)?;
        }

        let (brep_model, solid_opt, _fit_report) = mesh_to_brep_analytic(&he, &fit_cfg)?;
        let body_name = if mesh.name.trim().is_empty() {
            format!("ScanBody_{}", idx + 1)
        } else {
            mesh.name.clone()
        };

        if let Some(sid) = solid_opt {
            let copied_sid = copy_solid_into_model(&brep_model, sid, &mut combined)?;
            step_bodies.push(StepBody {
                name: body_name,
                kind: StepBodyKind::ClosedSolid(copied_sid),
                color: None,
                face_colors: BTreeMap::new(),
                placement: StepPlacement::identity(),
            });
        } else {
            let shells: Vec<ShellId> = brep_model.shells.iter().map(|(id, _)| id).collect();
            for sh_id in shells {
                let (tmp_solid, dst_shell) = combined.create_solid_shell();
                combined.solids.remove(tmp_solid);
                let mut v_map = BTreeMap::new();
                let mut e_map = BTreeMap::new();
                copy_shell_faces(
                    &brep_model,
                    sh_id,
                    dst_shell,
                    &mut combined,
                    &mut v_map,
                    &mut e_map,
                )?;
                step_bodies.push(StepBody {
                    name: body_name.clone(),
                    kind: StepBodyKind::OpenSurface(dst_shell),
                    color: None,
                    face_colors: BTreeMap::new(),
                    placement: StepPlacement::identity(),
                });
            }
        }
    }

    if step_bodies.is_empty() {
        return Err(CliError::CheckFailed(
            "scan-to-CAD reconstruction produced zero B-Rep bodies".to_string(),
        ));
    }

    let text = match out_fmt {
        ConvertFormat::Step => {
            let export_cfg = StepExportConfig {
                protocol: StepProtocol::Ap242,
                unit: StepLengthUnit::Millimetre,
                name: stem_or_default(output),
                ..StepExportConfig::default()
            };
            export_step(&combined, &step_bodies, &export_cfg)?
        }
        ConvertFormat::Iges => {
            let iges_cfg = IgesConfig {
                product_name: stem_or_default(output),
                ..IgesConfig::default()
            };
            export_iges(&combined, &iges_cfg)?
        }
        _ => {
            return Err(CliError::InvalidArgs(format!(
                "{} is not a CAD B-Rep format",
                out_fmt.as_str()
            )));
        }
    };

    let bytes_written = write_output_bytes(output, text.as_bytes())?;
    Ok((step_bodies.len(), 0, bytes_written))
}

pub(crate) fn copy_solid_into_model(
    src: &BrepModel,
    solid_id: SolidId,
    dst: &mut BrepModel,
) -> Result<SolidId, StepError> {
    let solid = src
        .solids
        .get(solid_id)
        .ok_or_else(|| StepError::Export(format!("missing solid {solid_id:?}")))?;

    let mut v_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    let mut e_map: BTreeMap<EdgeId, EdgeId> = BTreeMap::new();

    let (new_solid, new_outer_shell) = dst.create_solid_shell();
    copy_shell_faces(
        src,
        solid.outer_shell,
        new_outer_shell,
        dst,
        &mut v_map,
        &mut e_map,
    )?;

    for &void_sh in &solid.inner_shells {
        let new_void_shell = dst.add_void_shell(new_solid)?;
        copy_shell_faces(src, void_sh, new_void_shell, dst, &mut v_map, &mut e_map)?;
    }

    Ok(new_solid)
}

fn copy_shell_faces(
    src: &BrepModel,
    src_shell_id: cadr::brep::ShellId,
    dst_shell_id: cadr::brep::ShellId,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<VertexId, VertexId>,
    e_map: &mut BTreeMap<EdgeId, EdgeId>,
) -> Result<(), StepError> {
    let shell = src
        .shells
        .get(src_shell_id)
        .ok_or_else(|| StepError::Export(format!("missing shell {src_shell_id:?}")))?;

    for &fid in &shell.faces {
        let face = src
            .faces
            .get(fid)
            .ok_or_else(|| StepError::Export(format!("missing face {fid:?}")))?;
        let outer_ces = copy_loop_coedges(src, face.outer_loop, dst, v_map, e_map)?;
        let mut inner_loops = Vec::with_capacity(face.inner_loops.len());
        for &in_lid in &face.inner_loops {
            inner_loops.push(copy_loop_coedges(src, in_lid, dst, v_map, e_map)?);
        }
        let new_fid = dst.add_face_with_loops(
            dst_shell_id,
            face.surface.clone(),
            face.sense,
            &outer_ces,
            &inner_loops,
        )?;
        if let Some(new_face) = dst.faces.get_mut(new_fid) {
            new_face.exact_plane = face.exact_plane.clone();
        }
    }
    Ok(())
}

fn copy_loop_coedges(
    src: &BrepModel,
    loop_id: cadr::brep::LoopId,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<VertexId, VertexId>,
    e_map: &mut BTreeMap<EdgeId, EdgeId>,
) -> Result<Vec<(EdgeId, bool, Option<cadr::brep::Curve2d>)>, StepError> {
    let ces = src.loop_coedges(loop_id)?;
    let mut out = Vec::with_capacity(ces.len());
    for ce_id in ces {
        let ce = src
            .coedges
            .get(ce_id)
            .ok_or_else(|| StepError::Export(format!("missing coedge {ce_id:?}")))?;
        let new_eid = if let Some(&eid) = e_map.get(&ce.edge) {
            eid
        } else {
            let edge = src
                .edges
                .get(ce.edge)
                .ok_or_else(|| StepError::Export(format!("missing edge {:?}", ce.edge)))?;
            let new_start = copy_vertex(src, edge.start, dst, v_map)?;
            let new_end = copy_vertex(src, edge.end, dst, v_map)?;
            let eid = dst.add_edge(new_start, new_end, edge.curve.clone(), edge.t_range);
            e_map.insert(ce.edge, eid);
            eid
        };
        out.push((new_eid, ce.sense, ce.pcurve.clone()));
    }
    Ok(out)
}

fn copy_vertex(
    src: &BrepModel,
    vid: VertexId,
    dst: &mut BrepModel,
    v_map: &mut BTreeMap<VertexId, VertexId>,
) -> Result<VertexId, StepError> {
    if let Some(&new_vid) = v_map.get(&vid) {
        return Ok(new_vid);
    }
    let v = src
        .vertices
        .get(vid)
        .ok_or_else(|| StepError::Export(format!("missing vertex {vid:?}")))?;
    let new_vid = dst.vertices.insert(v.clone());
    v_map.insert(vid, new_vid);
    Ok(new_vid)
}

fn import_meshes(input: &Path, fmt: ConvertFormat) -> Result<Vec<IoMesh>, CliError> {
    match fmt {
        ConvertFormat::Stl => {
            let bytes = read_bytes(input)?;
            Ok(vec![import_stl(&bytes)?])
        }
        ConvertFormat::Obj => {
            let text = read_text(input)?;
            Ok(import_obj(&text)?)
        }
        ConvertFormat::Glb => {
            let bytes = read_bytes(input)?;
            Ok(import_glb(&bytes)?)
        }
        ConvertFormat::ThreeMf => {
            let bytes = read_bytes(input)?;
            let (unit, mut meshes) = import_3mf(&bytes)?;
            let scale = unit.conversion_factor(IoUnit::Millimetre);
            if (scale - 1.0).abs() > 1e-12 {
                for mesh in &mut meshes {
                    for p in &mut mesh.positions {
                        p[0] *= scale;
                        p[1] *= scale;
                        p[2] *= scale;
                    }
                }
            }
            Ok(meshes)
        }
        ConvertFormat::Calibr
        | ConvertFormat::Step
        | ConvertFormat::Iges
        | ConvertFormat::Fcstd
        | ConvertFormat::ThreeDm
        | ConvertFormat::F3d => Err(CliError::InvalidArgs(format!(
            "{} is not a mesh format",
            fmt.as_str()
        ))),
    }
}

fn export_brep_solids(
    model: &BrepModel,
    solids: &[SolidId],
    output: &Path,
    out_fmt: ConvertFormat,
    lod: CliLod,
) -> Result<(usize, usize, usize), CliError> {
    if out_fmt == ConvertFormat::Step {
        let mut step_bodies = Vec::with_capacity(solids.len());
        for (idx, &sid) in solids.iter().enumerate() {
            step_bodies.push(StepBody {
                name: format!("Solid_{}", idx + 1),
                kind: StepBodyKind::ClosedSolid(sid),
                color: None,
                face_colors: BTreeMap::new(),
                placement: StepPlacement::identity(),
            });
        }
        let export_cfg = StepExportConfig {
            protocol: StepProtocol::Ap242,
            unit: StepLengthUnit::Millimetre,
            name: stem_or_default(output),
            ..StepExportConfig::default()
        };
        let step_text = export_step(model, &step_bodies, &export_cfg)?;
        let written = write_output_bytes(output, step_text.as_bytes())?;
        Ok((solids.len(), 0, written))
    } else if out_fmt == ConvertFormat::Iges {
        let iges_cfg = IgesConfig {
            product_name: stem_or_default(output),
            ..IgesConfig::default()
        };
        let iges_text = export_iges(model, &iges_cfg)?;
        let written = write_output_bytes(output, iges_text.as_bytes())?;
        Ok((solids.len(), 0, written))
    } else {
        let tess_lod = lod.to_tessellation_lod();
        let mut meshes = Vec::with_capacity(solids.len());
        for (idx, &sid) in solids.iter().enumerate() {
            meshes.push(IoMesh::from_solid(
                format!("Solid_{}", idx + 1),
                model,
                sid,
                tess_lod,
                None,
            )?);
        }
        export_meshes(&meshes, output, out_fmt)
    }
}

fn three_dm_to_meshes(doc: &ThreeDmDocument) -> Result<Vec<IoMesh>, CliError> {
    let mut meshes = Vec::with_capacity(doc.meshes.len());
    for (idx, mesh) in doc.meshes.iter().enumerate() {
        if mesh.welded_positions.is_empty() || mesh.welded_triangles.is_empty() {
            continue;
        }
        meshes.push(IoMesh {
            name: format!("Mesh_{}", idx + 1),
            positions: mesh.welded_positions.clone(),
            normals: None,
            uvs: Vec::new(),
            triangles: mesh.welded_triangles.clone(),
            triangle_faces: Vec::new(),
            color: None,
            material: None,
            foreign_metadata: None,
        });
    }

    if meshes.is_empty() {
        const GRID_STEPS: usize = 16;
        for (idx, surf) in doc.surfaces.iter().enumerate() {
            let (u0, u1) = surf.domain_u();
            let (v0, v1) = surf.domain_v();
            let nu = GRID_STEPS + 1;
            let nv = GRID_STEPS + 1;
            let mut positions = Vec::with_capacity(nu * nv);
            for iu in 0..nu {
                let u = u0 + (u1 - u0) * (iu as f64) / (GRID_STEPS as f64);
                for iv in 0..nv {
                    let v = v0 + (v1 - v0) * (iv as f64) / (GRID_STEPS as f64);
                    let pt = surf.eval(u, v).map_err(|err| {
                        CliError::CheckFailed(format!(".3dm surface eval: {err}"))
                    })?;
                    positions.push(pt);
                }
            }
            let mut triangles = Vec::with_capacity(GRID_STEPS * GRID_STEPS * 2);
            for iu in 0..GRID_STEPS {
                for iv in 0..GRID_STEPS {
                    let a = iu * nv + iv;
                    let b = (iu + 1) * nv + iv;
                    let c = (iu + 1) * nv + (iv + 1);
                    let d = iu * nv + (iv + 1);
                    triangles.push([a, b, c]);
                    triangles.push([a, c, d]);
                }
            }
            meshes.push(IoMesh {
                name: format!("Surface_{}", idx + 1),
                positions,
                normals: None,
                uvs: Vec::new(),
                triangles,
                triangle_faces: Vec::new(),
                color: None,
                material: None,
                foreign_metadata: None,
            });
        }
    }

    if meshes.is_empty() {
        return Err(CliError::CheckFailed(
            ".3dm input produced zero meshes or surfaces".to_string(),
        ));
    }
    Ok(meshes)
}

fn three_dm_to_calibr_cst(doc: &ThreeDmDocument, body_name: &str) -> Result<String, CliError> {
    let mut bboxes: Vec<(String, [f64; 3], [f64; 3])> = Vec::new();
    for (idx, mesh) in doc.meshes.iter().enumerate() {
        if let Some((min, max)) = points_bbox(&mesh.welded_positions) {
            bboxes.push((format!("Mesh_{}", idx + 1), min, max));
        }
    }
    if bboxes.is_empty() {
        for (idx, surf) in doc.surfaces.iter().enumerate() {
            let (u0, u1) = surf.domain_u();
            let (v0, v1) = surf.domain_v();
            let mut pts = Vec::with_capacity(25);
            for iu in 0..=4 {
                let u = u0 + (u1 - u0) * (iu as f64) / 4.0;
                for iv in 0..=4 {
                    let v = v0 + (v1 - v0) * (iv as f64) / 4.0;
                    if let Ok(p) = surf.eval(u, v) {
                        pts.push(p);
                    }
                }
            }
            if let Some((min, max)) = points_bbox(&pts) {
                bboxes.push((format!("Surface_{}", idx + 1), min, max));
            }
        }
    }
    if bboxes.is_empty() {
        for (idx, curve) in doc.curves.iter().enumerate() {
            let (t0, t1) = curve.domain();
            let mut pts = Vec::with_capacity(9);
            for it in 0..=8 {
                let t = t0 + (t1 - t0) * (it as f64) / 8.0;
                if let Ok(p) = curve.eval(t) {
                    pts.push(p);
                }
            }
            if let Some((min, max)) = points_bbox(&pts) {
                bboxes.push((format!("Curve_{}", idx + 1), min, max));
            }
        }
    }

    if bboxes.is_empty() {
        return Err(CliError::CheckFailed(
            ".3dm input produced zero geometry objects".to_string(),
        ));
    }

    let clean_body = body_name.trim().replace('"', "'");
    let clean_body = if clean_body.is_empty() {
        "Imported".to_string()
    } else {
        clean_body
    };
    let mut out = String::with_capacity(256 + bboxes.len() * 128);
    out.push_str("calibr 1\nunits mm\nlifecycle in_work\n\n");
    out.push_str(&format!("body 1 \"{clean_body}\"\n\n"));

    for (idx, (label, min, max)) in bboxes.iter().enumerate() {
        let dx = (max[0] - min[0]).max(1e-3);
        let dy = (max[1] - min[1]).max(1e-3);
        let dz = (max[2] - min[2]).max(1e-3);
        out.push_str(&format!(
            "feature {} box \"{}\" body=1 {{\n    width = {:.6} mm\n    depth = {:.6} mm\n    height = {:.6} mm\n}}\n",
            idx + 1,
            label,
            dx,
            dy,
            dz
        ));
    }
    Ok(out)
}

fn points_bbox(pts: &[[f64; 3]]) -> Option<([f64; 3], [f64; 3])> {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        any = true;
        for axis in 0..3 {
            min[axis] = min[axis].min(p[axis]);
            max[axis] = max[axis].max(p[axis]);
        }
    }
    if any { Some((min, max)) } else { None }
}

fn export_meshes(
    meshes: &[IoMesh],
    output: &Path,
    fmt: ConvertFormat,
) -> Result<(usize, usize, usize), CliError> {
    let bodies = meshes.len();
    let triangles: usize = meshes.iter().map(|m| m.triangles.len()).sum();
    let bytes = match fmt {
        ConvertFormat::Stl => {
            if let [single] = meshes {
                export_stl_binary(single)?
            } else {
                let merged = merge_io_meshes(meshes)?;
                export_stl_binary(&merged)?
            }
        }
        ConvertFormat::Obj => export_obj(meshes)?.into_bytes(),
        ConvertFormat::Glb => export_glb(meshes)?,
        ConvertFormat::ThreeMf => {
            let cfg = ThreeMfConfig {
                title: stem_or_default(output),
                ..ThreeMfConfig::default()
            };
            export_3mf(meshes, &cfg)?
        }
        ConvertFormat::Calibr
        | ConvertFormat::Step
        | ConvertFormat::Iges
        | ConvertFormat::Fcstd
        | ConvertFormat::ThreeDm
        | ConvertFormat::F3d => {
            return Err(CliError::InvalidArgs(format!(
                "{} is not a mesh format",
                fmt.as_str()
            )));
        }
    };
    let bytes_written = write_output_bytes(output, &bytes)?;
    Ok((bodies, triangles, bytes_written))
}

fn merge_io_meshes(meshes: &[IoMesh]) -> Result<IoMesh, CliError> {
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    let all_have_normals = meshes.iter().all(|m| m.normals.is_some());
    let mut normals = if all_have_normals {
        Some(Vec::new())
    } else {
        None
    };

    for mesh in meshes {
        let base = positions.len();
        positions.extend_from_slice(&mesh.positions);
        if let (Some(dst_n), Some(src_n)) = (&mut normals, &mesh.normals) {
            dst_n.extend_from_slice(src_n);
        }
        for &[a, b, c] in &mesh.triangles {
            let na = base.checked_add(a).ok_or_else(|| {
                CliError::InvalidArgs("merged mesh vertex index overflow".to_string())
            })?;
            let nb = base.checked_add(b).ok_or_else(|| {
                CliError::InvalidArgs("merged mesh vertex index overflow".to_string())
            })?;
            let nc = base.checked_add(c).ok_or_else(|| {
                CliError::InvalidArgs("merged mesh vertex index overflow".to_string())
            })?;
            triangles.push([na, nb, nc]);
        }
    }

    let name = meshes
        .first()
        .map(|m| m.name.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "combined".to_string());

    Ok(IoMesh {
        name,
        positions,
        normals,
        uvs: Vec::new(),
        triangles,
        triangle_faces: Vec::new(),
        color: None,
        material: None,
        foreign_metadata: None,
    })
}

fn apply_placement_to_mesh(mesh: &mut IoMesh, placement: &StepPlacement) {
    for p in &mut mesh.positions {
        *p = placement.apply_point(*p);
    }
    if let Some(normals) = &mut mesh.normals {
        for n in normals {
            let d = placement.apply_dir(*n);
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            *n = if len > 1e-15 && len.is_finite() {
                [d[0] / len, d[1] / len, d[2] / len]
            } else {
                [0.0, 0.0, 1.0]
            };
        }
    }
}

fn step_rgb_to_rgba(rgb: StepRgb) -> IoColorRgba {
    IoColorRgba::rgb(rgb.r as f32, rgb.g as f32, rgb.b as f32)
}

pub(crate) fn stem_or_default(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("calibr_model")
        .to_string()
}

fn read_text(path: &Path) -> Result<String, CliError> {
    fs::read_to_string(path).map_err(|source| CliError::Io {
        path: path.display().to_string(),
        source,
    })
}

fn read_bytes(path: &Path) -> Result<Vec<u8>, CliError> {
    fs::read(path).map_err(|source| CliError::Io {
        path: path.display().to_string(),
        source,
    })
}

pub(crate) fn write_output_bytes(path: &Path, bytes: &[u8]) -> Result<usize, CliError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| CliError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    fs::write(path, bytes).map_err(|source| CliError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(bytes.len())
}

pub(crate) fn read_and_parse(path: &Path) -> Result<CstDocument, CliError> {
    let raw = fs::read_to_string(path).map_err(|source| CliError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(CstDocument::parse(&raw)?)
}

fn evaluate_with_threads(
    doc: &CstDocument,
    config_id: Option<ConfigId>,
    cfg: &EvaluatorConfig,
    threads: Option<usize>,
) -> Result<PartEvaluation, CliError> {
    match threads {
        Some(0) => Err(CliError::InvalidArgs(
            "thread count must be at least 1".to_string(),
        )),
        Some(n) => {
            let pool = ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|err| CliError::ThreadPool(err.to_string()))?;
            let empty_sketches = BTreeMap::new();
            Ok(pool.install(|| evaluate_document(doc, config_id, &empty_sketches, cfg))?)
        }
        None => Ok(evaluate_document(doc, config_id, &BTreeMap::new(), cfg)?),
    }
}

fn build_regen_report(path: &Path, eval: &PartEvaluation) -> RegenReport {
    let bodies = eval
        .bodies
        .values()
        .map(|b| {
            let (v, e, f) = b.solid.topology_counts();
            RegenBodySummary {
                id: b.id.0,
                name: b.name.clone(),
                vertices: v,
                edges: e,
                faces: f,
                volume_mm3: b.mass.volume,
            }
        })
        .collect();

    RegenReport {
        path: path.display().to_string(),
        doc_hash: eval.doc_hash.to_hex(),
        active_config: eval.active_config.map(|c| c.0),
        digest: eval.digest.to_hex(),
        skipped_features: eval.skipped_features.iter().map(|f| f.0).collect(),
        bodies,
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> Result<TempDirGuard, CliError> {
        let dir =
            std::env::temp_dir().join(format!("calibr_cli_test_{}_{}", tag, std::process::id()));
        fs::create_dir_all(&dir).map_err(|source| CliError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        Ok(TempDirGuard(dir))
    }

    #[test]
    fn cli_new_regen_mass_diff_and_check_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("e2e")?;
        let part_a = guard.0.join("block_a.calibr");
        let part_b = guard.0.join("block_b.calibr");

        let new_msg = cmd_new(&part_a, CliUnit::Mm, "Mounting Block")?;
        assert!(new_msg.contains("Mounting Block"));
        assert!(part_a.exists());

        let regen_1 = cmd_regen(&part_a, None, Some(1), true)?;
        let regen_4 = cmd_regen(&part_a, None, Some(4), true)?;
        assert_eq!(regen_1, regen_4);
        let parsed_regen: serde_json::Value = serde_json::from_str(&regen_1)?;
        let v_a = parsed_regen["bodies"][0]["volume_mm3"]
            .as_f64()
            .ok_or("missing volume_mm3")?;
        let expected_v = 80.0 * 40.0 * 12.0 - PI * 25.0 * 12.0;
        assert!((v_a - expected_v).abs() < 1e-4);

        let mass_json = cmd_mass(&part_a, Some(2), Some(2700.0), true)?;
        let parsed_mass: serde_json::Value = serde_json::from_str(&mass_json)?;
        let vol_blank = parsed_mass["combined"]["volume_mm3"]
            .as_f64()
            .ok_or("missing combined volume_mm3")?;
        assert!((vol_blank - 80.0 * 40.0 * 12.0).abs() < 1e-6);

        let src_a = fs::read_to_string(&part_a)?;
        let src_b = src_a.replace("param width = 80 mm", "param width = 100 mm");
        fs::write(&part_b, src_b)?;

        let diff_json = cmd_diff(&part_a, &part_b, true)?;
        let parsed_diff: serde_json::Value = serde_json::from_str(&diff_json)?;
        assert_eq!(parsed_diff["geometry_changed"], serde_json::json!(true));

        let check_msg = cmd_check(&part_b, None, true)?;
        let parsed_check: serde_json::Value = serde_json::from_str(&check_msg)?;
        assert_eq!(parsed_check["passed"], serde_json::json!(true));
        Ok(())
    }

    #[test]
    fn cli_new_and_convert_roundtrip_end_to_end() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("convert_e2e")?;
        let calibr_path = guard.0.join("block.calibr");
        let step_path = guard.0.join("block.step");
        let glb_path = guard.0.join("block.glb");
        let stl_path = guard.0.join("block.stl");
        let threemf_path = guard.0.join("block.3mf");
        let obj_path = guard.0.join("block.obj");
        let stl_from_obj_path = guard.0.join("block_from_obj.stl");

        cmd_new(&calibr_path, CliUnit::Mm, "Mounting Block")?;

        let cli_convert = Cli::try_parse_from([
            "calibr",
            "convert",
            &calibr_path.display().to_string(),
            &step_path.display().to_string(),
            "--json",
        ])?;
        let step_json = dispatch(cli_convert)?;
        let parsed_step: serde_json::Value = serde_json::from_str(&step_json)?;
        assert_eq!(parsed_step["format"], serde_json::json!("step"));
        assert_eq!(parsed_step["bodies"], serde_json::json!(1));
        assert_eq!(parsed_step["triangles"], serde_json::json!(0));
        assert!(step_path.exists());

        let glb_json = cmd_convert(&step_path, &glb_path, None, CliLod::Fine, None, None, true)?;
        let parsed_glb: serde_json::Value = serde_json::from_str(&glb_json)?;
        assert_eq!(parsed_glb["format"], serde_json::json!("glb"));
        assert_eq!(parsed_glb["bodies"], serde_json::json!(1));
        let glb_tris = parsed_glb["triangles"]
            .as_u64()
            .ok_or("missing glb triangles")? as usize;
        assert!(glb_tris > 0);
        assert!(glb_path.exists());

        let stl_json = cmd_convert(&glb_path, &stl_path, None, CliLod::Fine, None, None, true)?;
        let parsed_stl: serde_json::Value = serde_json::from_str(&stl_json)?;
        assert_eq!(parsed_stl["format"], serde_json::json!("stl"));
        assert_eq!(parsed_stl["bodies"], serde_json::json!(1));
        assert_eq!(parsed_stl["triangles"], serde_json::json!(glb_tris));
        assert_eq!(
            parsed_stl["bytes_written"],
            serde_json::json!(84 + glb_tris * 50)
        );
        assert!(stl_path.exists());

        let threemf_json = cmd_convert(
            &stl_path,
            &threemf_path,
            None,
            CliLod::Fine,
            None,
            None,
            true,
        )?;
        let parsed_threemf: serde_json::Value = serde_json::from_str(&threemf_json)?;
        assert_eq!(parsed_threemf["format"], serde_json::json!("3mf"));
        assert_eq!(parsed_threemf["bodies"], serde_json::json!(1));
        assert_eq!(parsed_threemf["triangles"], serde_json::json!(glb_tris));
        assert!(threemf_path.exists());

        let threemf_bytes = fs::read(&threemf_path)?;
        let (unit, meshes) = import_3mf(&threemf_bytes)?;
        assert_eq!(unit, IoUnit::Millimetre);
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].triangles.len(), glb_tris);
        let expected_v = 80.0 * 40.0 * 12.0 - PI * 25.0 * 12.0;
        assert!((meshes[0].signed_volume() - expected_v).abs() < 200.0);

        let obj_msg = cmd_convert(
            &threemf_path,
            &obj_path,
            None,
            CliLod::Drag,
            None,
            None,
            false,
        )?;
        assert!(obj_msg.contains("format=obj"));
        assert!(obj_path.exists());

        let stl_from_obj_json = cmd_convert(
            &obj_path,
            &stl_from_obj_path,
            None,
            CliLod::Fine,
            None,
            None,
            true,
        )?;
        let parsed_obj_stl: serde_json::Value = serde_json::from_str(&stl_from_obj_json)?;
        assert_eq!(parsed_obj_stl["triangles"], serde_json::json!(glb_tris));
        Ok(())
    }

    #[test]
    fn cli_convert_stl_to_step_and_iges_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("scan_to_cad_iges")?;
        let stl_path = guard.0.join("cylinder.stl");
        let step_path = guard.0.join("cylinder.step");
        let iges_path = guard.0.join("cylinder.igs");
        let step_from_iges_path = guard.0.join("cylinder_from_iges.step");

        // Build a closed manifold binary STL cylinder (radius = 10 mm, height = 20 mm).
        let n_seg = 24usize;
        let radius = 10.0_f64;
        let height = 20.0_f64;
        let mut positions = Vec::with_capacity(2 * n_seg + 2);
        positions.push([0.0, 0.0, 0.0]);
        positions.push([0.0, 0.0, height]);
        for k in 0..n_seg {
            let theta = 2.0 * PI * (k as f64) / (n_seg as f64);
            positions.push([radius * theta.cos(), radius * theta.sin(), 0.0]);
        }
        for k in 0..n_seg {
            let theta = 2.0 * PI * (k as f64) / (n_seg as f64);
            positions.push([radius * theta.cos(), radius * theta.sin(), height]);
        }
        let mut triangles = Vec::with_capacity(4 * n_seg);
        for k in 0..n_seg {
            let next = (k + 1) % n_seg;
            let b0 = 2 + k;
            let b1 = 2 + next;
            let t0 = 2 + n_seg + k;
            let t1 = 2 + n_seg + next;
            // Bottom cap (outward normal -Z).
            triangles.push([0, b1, b0]);
            // Top cap (outward normal +Z).
            triangles.push([1, t0, t1]);
            // Cylindrical side wall.
            triangles.push([b0, b1, t1]);
            triangles.push([b0, t1, t0]);
        }
        let cyl_mesh = IoMesh {
            name: "ScannedCylinder".to_string(),
            positions,
            normals: None,
            uvs: Vec::new(),
            triangles,
            triangle_faces: Vec::new(),
            color: None,
            material: None,
            foreign_metadata: None,
        };
        let stl_bytes = export_stl_binary(&cyl_mesh)?;
        fs::write(&stl_path, stl_bytes)?;

        // Convert STL -> STEP via scan-to-CAD pipeline.
        let step_json = cmd_convert(&stl_path, &step_path, None, CliLod::Fine, None, None, true)?;
        let parsed_step: serde_json::Value = serde_json::from_str(&step_json)?;
        assert_eq!(parsed_step["format"], serde_json::json!("step"));
        assert!(parsed_step["bytes_written"].as_u64().unwrap_or(0) > 100);
        let step_text = fs::read_to_string(&step_path)?;
        assert!(step_text.contains("ISO-10303-21;"));
        assert!(step_text.contains("END-ISO-10303-21;"));

        // Convert STL -> IGES 5.3 via scan-to-CAD pipeline.
        let iges_json = cmd_convert(&stl_path, &iges_path, None, CliLod::Fine, None, None, true)?;
        let parsed_iges: serde_json::Value = serde_json::from_str(&iges_json)?;
        assert_eq!(parsed_iges["format"], serde_json::json!("iges"));
        assert!(parsed_iges["bytes_written"].as_u64().unwrap_or(0) > 100);
        let iges_text = fs::read_to_string(&iges_path)?;
        assert!(
            iges_text
                .lines()
                .any(|l| l.len() == 80 && l.as_bytes()[72] == b'G')
        );
        assert!(
            iges_text
                .lines()
                .any(|l| l.len() == 80 && l.as_bytes()[72] == b'T')
        );

        // Convert IGES -> STEP roundtrip.
        let roundtrip_json = cmd_convert(
            &iges_path,
            &step_from_iges_path,
            None,
            CliLod::Fine,
            None,
            None,
            true,
        )?;
        let parsed_rt: serde_json::Value = serde_json::from_str(&roundtrip_json)?;
        assert_eq!(parsed_rt["format"], serde_json::json!("step"));
        assert!(parsed_rt["bytes_written"].as_u64().unwrap_or(0) > 100);
        Ok(())
    }

    fn add_disconnected_quad_face(
        model: &mut BrepModel,
        shell: cadr::brep::ShellId,
        corners: [[f64; 3]; 4],
        outward_normal: [f64; 3],
    ) -> Result<cadr::brep::FaceId, Box<dyn std::error::Error>> {
        let vids = [
            model.add_vertex(corners[0])?,
            model.add_vertex(corners[1])?,
            model.add_vertex(corners[2])?,
            model.add_vertex(corners[3])?,
        ];
        let mut coedges = Vec::with_capacity(4);
        for i in 0..4 {
            let next = (i + 1) % 4;
            let p0 = corners[i];
            let p1 = corners[next];
            let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let eid = model.add_edge(
                vids[i],
                vids[next],
                cadr::brep::Curve::line(p0, d)?,
                (0.0, len),
            );
            coedges.push((eid, true, None));
        }
        let u_hint = [
            corners[1][0] - corners[0][0],
            corners[1][1] - corners[0][1],
            corners[1][2] - corners[0][2],
        ];
        let surf = cadr::brep::Surface::plane_with_u(corners[0], outward_normal, u_hint)?;
        Ok(model.add_face_with_loops(shell, surf, true, &coedges, &[])?)
    }

    #[test]
    fn cli_heal_gapped_step_produces_watertight_solid() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("heal_e2e")?;
        let gapped_path = guard.0.join("gapped.step");
        let healed_path = guard.0.join("healed.step");

        let mut model = BrepModel::new();
        let (tmp_solid, open_shell) = model.create_solid_shell();
        model.solids.remove(tmp_solid);

        // Five exact faces of a [0, 10]^3 box, each with independent vertices and edges.
        add_disconnected_quad_face(
            &mut model,
            open_shell,
            [
                [0.0, 0.0, 10.0],
                [10.0, 0.0, 10.0],
                [10.0, 10.0, 10.0],
                [0.0, 10.0, 10.0],
            ],
            [0.0, 0.0, 1.0],
        )?;
        add_disconnected_quad_face(
            &mut model,
            open_shell,
            [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [10.0, 0.0, 10.0],
                [0.0, 0.0, 10.0],
            ],
            [0.0, -1.0, 0.0],
        )?;
        add_disconnected_quad_face(
            &mut model,
            open_shell,
            [
                [10.0, 10.0, 0.0],
                [0.0, 10.0, 0.0],
                [0.0, 10.0, 10.0],
                [10.0, 10.0, 10.0],
            ],
            [0.0, 1.0, 0.0],
        )?;
        add_disconnected_quad_face(
            &mut model,
            open_shell,
            [
                [0.0, 10.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 10.0],
                [0.0, 10.0, 10.0],
            ],
            [-1.0, 0.0, 0.0],
        )?;
        add_disconnected_quad_face(
            &mut model,
            open_shell,
            [
                [10.0, 0.0, 0.0],
                [10.0, 10.0, 0.0],
                [10.0, 10.0, 10.0],
                [10.0, 0.0, 10.0],
            ],
            [1.0, 0.0, 0.0],
        )?;
        // Bottom face inset by 0.01 mm in X/Y (~0.01414 mm corner gap, within 0.05 mm sewing tol).
        add_disconnected_quad_face(
            &mut model,
            open_shell,
            [
                [0.01, 0.01, 0.0],
                [0.01, 9.99, 0.0],
                [9.99, 9.99, 0.0],
                [9.99, 0.01, 0.0],
            ],
            [0.0, 0.0, -1.0],
        )?;

        let gapped_body = StepBody {
            name: "gapped_box".to_string(),
            kind: StepBodyKind::OpenSurface(open_shell),
            color: None,
            face_colors: BTreeMap::new(),
            placement: StepPlacement::identity(),
        };
        let gapped_step = export_step(&model, &[gapped_body], &StepExportConfig::default())?;
        assert!(gapped_step.contains("OPEN_SHELL"));
        assert!(!gapped_step.contains("MANIFOLD_SOLID_BREP"));
        fs::write(&gapped_path, gapped_step)?;

        let cli_heal = Cli::try_parse_from([
            "calibr",
            "heal",
            &gapped_path.display().to_string(),
            &healed_path.display().to_string(),
            "--tol",
            "0.05",
            "--json",
        ])?;
        let heal_json = dispatch(cli_heal)?;
        let parsed_heal: serde_json::Value = serde_json::from_str(&heal_json)?;
        assert_eq!(parsed_heal["closed_solids"], serde_json::json!(1));
        assert_eq!(parsed_heal["open_surfaces"], serde_json::json!(0));
        assert_eq!(parsed_heal["merged_vertices"], serde_json::json!(16));
        assert_eq!(parsed_heal["merged_edges"], serde_json::json!(12));

        let healed_text = fs::read_to_string(&healed_path)?;
        assert!(healed_text.contains("MANIFOLD_SOLID_BREP"));
        assert!(healed_text.contains("CLOSED_SHELL"));
        assert!(healed_text.contains("ap242_managed_model_based_3d_engineering_mim_lf"));

        let reimported = import_step(&healed_text, &StepImportConfig::default())?;
        assert_eq!(reimported.report.closed_solids, 1);
        assert_eq!(reimported.report.open_surfaces, 0);
        assert_eq!(reimported.report.merged_vertices, 0);
        assert_eq!(reimported.report.merged_edges, 0);
        let StepBodyKind::ClosedSolid(solid_id) = reimported.bodies[0].kind else {
            return Err("expected closed solid after healing".into());
        };
        let topo = reimported.model.check_manifold_and_euler(solid_id)?;
        assert_eq!(topo.vertices, 8);
        assert_eq!(topo.edges, 12);
        assert_eq!(topo.faces, 6);
        assert!((topo.volume - 1000.0).abs() < 1e-4);
        Ok(())
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for &(name, data) in entries {
            let offset = out.len() as u32;
            let crc = crc32_ieee(data);
            let len = data.len() as u32;
            let name_bytes = name.as_bytes();
            let name_len = name_bytes.len() as u16;

            // Local file header (method 0 = stored).
            out.extend_from_slice(&0x0403_4B50_u32.to_le_bytes());
            out.extend_from_slice(&20_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(data);

            // Central directory header.
            central.extend_from_slice(&0x0201_4B50_u32.to_le_bytes());
            central.extend_from_slice(&20_u16.to_le_bytes());
            central.extend_from_slice(&20_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&len.to_le_bytes());
            central.extend_from_slice(&len.to_le_bytes());
            central.extend_from_slice(&name_len.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u16.to_le_bytes());
            central.extend_from_slice(&0_u32.to_le_bytes());
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name_bytes);
        }

        let cd_offset = out.len() as u32;
        let cd_size = central.len() as u32;
        let count = entries.len() as u16;
        out.extend_from_slice(&central);

        // End of central directory record.
        out.extend_from_slice(&0x0605_4B50_u32.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out
    }

    #[test]
    fn convert_format_detects_fcstd_3dm_f3d_and_f3z() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            ConvertFormat::from_path(Path::new("part.FCStd"))?,
            ConvertFormat::Fcstd
        );
        assert_eq!(
            ConvertFormat::from_path(Path::new("part.fcstd"))?,
            ConvertFormat::Fcstd
        );
        assert_eq!(
            ConvertFormat::from_path(Path::new("surface.3dm"))?,
            ConvertFormat::ThreeDm
        );
        assert_eq!(
            ConvertFormat::from_path(Path::new("design.f3d"))?,
            ConvertFormat::F3d
        );
        assert_eq!(
            ConvertFormat::from_path(Path::new("assembly.f3z"))?,
            ConvertFormat::F3d
        );
        Ok(())
    }

    #[test]
    fn cli_convert_fcstd_to_calibr_step_and_stl() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("fcstd_convert")?;
        let fcstd_path = guard.0.join("plate.FCStd");
        let calibr_path = guard.0.join("plate.calibr");
        let step_path = guard.0.join("plate.step");
        let stl_path = guard.0.join("plate.stl");

        let document_xml = r#"<?xml version="1.0" encoding="utf-8"?>
<Document SchemaVersion="4" ProgramVersion="1.0.0" FileVersion="1">
  <Objects Count="2">
    <Object type="App::VarSet" name="VarSet" id="1"/>
    <Object type="Part::Box" name="Box" id="2"/>
  </Objects>
  <ObjectData Count="2">
    <Object name="VarSet">
      <Properties Count="1">
        <Property name="PlateLength" type="App::PropertyLength">
          <Float value="40.0"/>
        </Property>
      </Properties>
    </Object>
    <Object name="Box">
      <Properties Count="5">
        <Property name="Label" type="App::PropertyString">
          <String value="BasePlate"/>
        </Property>
        <Property name="Length" type="App::PropertyLength">
          <Float value="40.0"/>
        </Property>
        <Property name="Width" type="App::PropertyLength">
          <Float value="30.0"/>
        </Property>
        <Property name="Height" type="App::PropertyLength">
          <Float value="10.0"/>
        </Property>
        <Property name="Placement" type="App::PropertyPlacement">
          <PropertyPlacement Px="0" Py="0" Pz="0" Q0="0" Q1="0" Q2="0" Q3="1"/>
        </Property>
      </Properties>
    </Object>
  </ObjectData>
</Document>
"#;
        let zip_bytes = build_stored_zip(&[("Document.xml", document_xml.as_bytes())]);
        fs::write(&fcstd_path, zip_bytes)?;

        // .FCStd -> .calibr
        let cst_json = cmd_convert(
            &fcstd_path,
            &calibr_path,
            None,
            CliLod::Fine,
            None,
            None,
            true,
        )?;
        let parsed_cst_report: serde_json::Value = serde_json::from_str(&cst_json)?;
        assert_eq!(parsed_cst_report["format"], serde_json::json!("calibr"));
        assert_eq!(parsed_cst_report["bodies"], serde_json::json!(1));
        let cst_text = fs::read_to_string(&calibr_path)?;
        let parsed_cst = CstDocument::parse(&cst_text)?;
        assert_eq!(parsed_cst.params().len(), 1);
        assert_eq!(parsed_cst.features().len(), 1);

        // .FCStd -> .step
        let step_json = cmd_convert(
            &fcstd_path,
            &step_path,
            None,
            CliLod::Fine,
            None,
            None,
            true,
        )?;
        let parsed_step: serde_json::Value = serde_json::from_str(&step_json)?;
        assert_eq!(parsed_step["format"], serde_json::json!("step"));
        assert_eq!(parsed_step["bodies"], serde_json::json!(1));
        let step_text = fs::read_to_string(&step_path)?;
        assert!(step_text.contains("ISO-10303-21;"));
        let reimported = import_step(&step_text, &StepImportConfig::default())?;
        assert_eq!(reimported.report.closed_solids, 1);

        // .FCStd -> .stl
        let stl_json = cmd_convert(&fcstd_path, &stl_path, None, CliLod::Fine, None, None, true)?;
        let parsed_stl: serde_json::Value = serde_json::from_str(&stl_json)?;
        assert_eq!(parsed_stl["format"], serde_json::json!("stl"));
        assert_eq!(parsed_stl["bodies"], serde_json::json!(1));
        let tris = parsed_stl["triangles"]
            .as_u64()
            .ok_or("missing stl triangles")?;
        assert!(tris > 0);
        let stl_mesh = import_stl(&fs::read(&stl_path)?)?;
        assert_eq!(stl_mesh.triangles.len() as u64, tris);
        Ok(())
    }

    #[test]
    fn cli_convert_3dm_to_calibr_step_and_stl() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("three_dm_convert")?;
        let dm_path = guard.0.join("box.3dm");
        let calibr_path = guard.0.join("box.calibr");
        let step_path = guard.0.join("box.step");
        let stl_path = guard.0.join("box.stl");

        let positions = vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
            [10.0, 0.0, 10.0],
            [10.0, 10.0, 10.0],
            [0.0, 10.0, 10.0],
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        let box_mesh = cadr::brep::TessellatedMesh {
            welded_positions: positions,
            welded_triangles: triangles,
            face_normals: vec![[[0.0, 0.0, 1.0]; 3]; 12],
            triangle_faces: Vec::new(),
            edges: Vec::new(),
            vertices: BTreeMap::new(),
        };
        let layer = calibr::io::ThreeDmLayer {
            index: 0,
            name: "Primary".to_string(),
            color_rgba: [200, 200, 200, 255],
            visible: true,
            locked: false,
        };
        let dm_bytes =
            calibr::io::write_minimal_3dm_v7_test_bytes(&[layer], &[], &[], &[box_mesh])?;
        fs::write(&dm_path, dm_bytes)?;

        // .3dm -> .calibr
        let cst_json = cmd_convert(&dm_path, &calibr_path, None, CliLod::Fine, None, None, true)?;
        let parsed_cst_report: serde_json::Value = serde_json::from_str(&cst_json)?;
        assert_eq!(parsed_cst_report["format"], serde_json::json!("calibr"));
        assert_eq!(parsed_cst_report["bodies"], serde_json::json!(1));
        let cst_text = fs::read_to_string(&calibr_path)?;
        let parsed_cst = CstDocument::parse(&cst_text)?;
        assert_eq!(parsed_cst.features().len(), 1);

        // .3dm -> .step
        let step_json = cmd_convert(&dm_path, &step_path, None, CliLod::Fine, None, None, true)?;
        let parsed_step: serde_json::Value = serde_json::from_str(&step_json)?;
        assert_eq!(parsed_step["format"], serde_json::json!("step"));
        assert_eq!(parsed_step["bodies"], serde_json::json!(1));
        let step_text = fs::read_to_string(&step_path)?;
        assert!(step_text.contains("ISO-10303-21;"));

        // .3dm -> .stl
        let stl_json = cmd_convert(&dm_path, &stl_path, None, CliLod::Fine, None, None, true)?;
        let parsed_stl: serde_json::Value = serde_json::from_str(&stl_json)?;
        assert_eq!(parsed_stl["format"], serde_json::json!("stl"));
        assert_eq!(parsed_stl["bodies"], serde_json::json!(1));
        assert_eq!(parsed_stl["triangles"], serde_json::json!(12));
        let stl_mesh = import_stl(&fs::read(&stl_path)?)?;
        assert_eq!(stl_mesh.triangles.len(), 12);
        Ok(())
    }

    #[test]
    fn cli_convert_f3d_and_f3z_to_calibr_step_and_stl() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("f3d_convert")?;
        let f3d_path = guard.0.join("block.f3d");
        let f3z_path = guard.0.join("assembly.f3z");
        let calibr_path = guard.0.join("block.calibr");
        let step_path = guard.0.join("block.step");
        let stl_path = guard.0.join("assembly.stl");

        let manifest_dat = "DesignName=MountingPlate\nUnits=mm\nVersion=1.0\n";
        let design_xml = r#"<?xml version="1.0" encoding="utf-8"?>
<Design name="MountingPlate" units="mm">
  <Parameters>
    <Parameter name="width" value="60" unit="mm"/>
    <Parameter name="depth" value="40" unit="mm"/>
    <Parameter name="height" value="15" unit="mm"/>
  </Parameters>
  <Timeline>
    <Feature name="BaseBlock" kind="Box" width="width" depth="depth" height="height"/>
  </Timeline>
</Design>
"#;
        let f3d_bytes = build_stored_zip(&[
            ("Manifest.dat", manifest_dat.as_bytes()),
            ("Design.xml", design_xml.as_bytes()),
        ]);
        fs::write(&f3d_path, &f3d_bytes)?;

        let f3z_bytes = build_stored_zip(&[
            ("Manifest.dat", b"DesignName=PlateAssembly\nUnits=mm\n"),
            ("SubParts/MountingPlate.f3d", &f3d_bytes),
        ]);
        fs::write(&f3z_path, &f3z_bytes)?;

        // .f3d -> .calibr
        let cst_json = cmd_convert(
            &f3d_path,
            &calibr_path,
            None,
            CliLod::Fine,
            None,
            None,
            true,
        )?;
        let parsed_cst_report: serde_json::Value = serde_json::from_str(&cst_json)?;
        assert_eq!(parsed_cst_report["format"], serde_json::json!("calibr"));
        assert_eq!(parsed_cst_report["bodies"], serde_json::json!(1));
        let cst_text = fs::read_to_string(&calibr_path)?;
        let parsed_cst = CstDocument::parse(&cst_text)?;
        assert_eq!(parsed_cst.params().len(), 3);
        assert_eq!(parsed_cst.features().len(), 1);

        // .f3d -> .step
        let step_json = cmd_convert(&f3d_path, &step_path, None, CliLod::Fine, None, None, true)?;
        let parsed_step: serde_json::Value = serde_json::from_str(&step_json)?;
        assert_eq!(parsed_step["format"], serde_json::json!("step"));
        assert_eq!(parsed_step["bodies"], serde_json::json!(1));
        let step_text = fs::read_to_string(&step_path)?;
        assert!(step_text.contains("ISO-10303-21;"));
        let reimported = import_step(&step_text, &StepImportConfig::default())?;
        assert_eq!(reimported.report.closed_solids, 1);

        // .f3z -> .stl
        let stl_json = cmd_convert(&f3z_path, &stl_path, None, CliLod::Fine, None, None, true)?;
        let parsed_stl: serde_json::Value = serde_json::from_str(&stl_json)?;
        assert_eq!(parsed_stl["format"], serde_json::json!("stl"));
        assert_eq!(parsed_stl["bodies"], serde_json::json!(1));
        let tris = parsed_stl["triangles"]
            .as_u64()
            .ok_or("missing stl triangles")?;
        assert!(tris > 0);
        let stl_mesh = import_stl(&fs::read(&stl_path)?)?;
        assert_eq!(stl_mesh.triangles.len() as u64, tris);
        Ok(())
    }
}
