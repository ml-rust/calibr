//! Drawing generation, DFM linting, linear static FEA, and MCP server CLI handlers.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::path::Path;

use cadr::brep::{BrepModel, SolidId};
use cadr::hlr::HlrConfig;
use calibr::ai::McpServer;
use calibr::draw::{
    DrawingSheet, HlrFilter, OrthoDirection, PartMetadata, ProjectionStandard, SheetSize, ViewSpec,
    export_sheet_dxf, export_sheet_pdfa2b, export_sheet_svg, project_view,
    recommended_ortho_origin_mm,
};
use calibr::features::{EvaluatorConfig, evaluate_document};
use calibr::model::CstDocument;
use calibr::sim::{
    ContactPlane, DfmConfig, DfmFindingKind, DfmReport, DirichletBc, ElementOrder,
    FixedTemperatureBc, HyperelasticModel, IsotropicMaterial, NodalLoad, NonlinearPlasticMaterial,
    NonlinearSolverConfig, OrthotropicMaterial, SparsePreconditioner, StaticSolverConfig, TetMesh,
    ThermalMechanicalSpec, evaluate_hyperelastic, export_gmsh_msh41, export_inp,
    generate_tet_mesh_from_solid, run_dfm_check, solve_tet_contact,
    solve_tet_elastoplastic_nonlinear, solve_tet_modal, solve_tet_orthotropic_static,
    solve_tet_static_with_config, solve_tet_thermal, solve_tet_thermomechanical,
};
use calibr_axp::{CalibrAxpHost, build_loopback_router};
use clap::ValueEnum;
use matlr::{ElasticLaw, FailureCriterion, HyperelasticLaw, MaterialRegistry, PlasticLaw};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use serde::Serialize;

use crate::commands::{
    CliError, copy_solid_into_model, read_and_parse, stem_or_default, write_output_bytes,
};

const DEFAULT_MCP_DOCUMENT: &str = concat!(
    "calibr 1\n",
    "units mm\n",
    "lifecycle in_work\n",
    "active_config 1\n",
    "param width = 80 mm\n",
    "param depth = 40 mm\n",
    "param height = 12 mm\n",
    "body 1 \"Default Block\"\n",
    "feature 1 box \"Base Block\" body=1 {\n",
    "    width = width\n",
    "    depth = depth\n",
    "    height = height\n",
    "}\n",
    "config 1 \"Default\" {\n",
    "}\n",
);

/// Supported drafting projection standards for `calibr draw`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliDrawingStandard {
    /// ISO first-angle projection.
    Iso,
    /// ASME third-angle projection.
    Asme,
}

impl CliDrawingStandard {
    const fn to_projection_standard(self) -> ProjectionStandard {
        match self {
            Self::Iso => ProjectionStandard::IsoFirstAngle,
            Self::Asme => ProjectionStandard::AsmeThirdAngle,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Iso => "iso",
            Self::Asme => "asme",
        }
    }

    const fn default_sheet_size(self) -> SheetSize {
        match self {
            Self::Iso => SheetSize::A3,
            Self::Asme => SheetSize::AnsiB,
        }
    }
}

/// Additive build / material Z-axis orientation selector for orthotropic `calibr fea`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliBuildAxis {
    /// Material interlayer build axis aligned with global `+X`.
    X,
    /// Material interlayer build axis aligned with global `+Y`.
    Y,
    /// Material interlayer build axis aligned with global `+Z`.
    Z,
}

impl CliBuildAxis {
    const fn orientation_matrix(self) -> [[f64; 3]; 3] {
        match self {
            Self::X => [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
            Self::Y => [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
            Self::Z => OrthotropicMaterial::identity_orientation(),
        }
    }
}

struct ResolvedFeaMaterial {
    name: String,
    isotropic: IsotropicMaterial,
    yield_strength_mpa: f64,
    cte_per_k: f64,
    orthotropic: OrthotropicMaterial,
    hyperelastic: HyperelasticModel,
}

fn resolve_fea_material(material_id: &str, build_axis: CliBuildAxis) -> ResolvedFeaMaterial {
    let normalized = material_id.trim().to_ascii_lowercase();
    let orientation_q = build_axis.orientation_matrix();
    let registry = MaterialRegistry::with_builtin_presets();

    if let Some(solid) = registry.solid_by_str(&normalized) {
        let isotropic = match solid.elastic {
            ElasticLaw::Isotropic { e_pa, nu } => IsotropicMaterial {
                youngs_modulus_mpa: e_pa * 1e-6,
                poisson_ratio: nu,
                density_kg_m3: solid.density_kg_m3,
                thermal_conductivity_w_mk: solid.thermal.conductivity_w_mk,
            },
            ElasticLaw::Orthotropic {
                ex_pa,
                ey_pa,
                ez_pa,
                nu_xy,
                nu_yz,
                nu_xz,
                ..
            } => IsotropicMaterial {
                youngs_modulus_mpa: ((ex_pa + ey_pa + ez_pa) / 3.0) * 1e-6,
                poisson_ratio: ((nu_xy + nu_yz + nu_xz) / 3.0).clamp(0.05, 0.45),
                density_kg_m3: solid.density_kg_m3,
                thermal_conductivity_w_mk: solid.thermal.conductivity_w_mk,
            },
        };

        let yield_strength_mpa = match &solid.failure {
            Some(FailureCriterion::VonMises {
                yield_strength_pa, ..
            }) => yield_strength_pa * 1e-6,
            Some(FailureCriterion::TsaiWu {
                xt_pa,
                yt_pa,
                zt_pa,
                ..
            }) => xt_pa.min(*yt_pa).min(*zt_pa) * 1e-6,
            Some(FailureCriterion::Hashin { xt_pa, yt_pa, .. }) => xt_pa.min(*yt_pa) * 1e-6,
            Some(FailureCriterion::FatigueSN {
                endurance_limit_pa, ..
            }) => endurance_limit_pa * 1e-6,
            None => match &solid.plastic {
                Some(
                    PlasticLaw::J2VoceChaboche {
                        yield_stress_pa, ..
                    }
                    | PlasticLaw::Hill48 {
                        yield_stress_pa, ..
                    },
                ) => yield_stress_pa * 1e-6,
                _ => 250.0,
            },
        };

        let orthotropic = build_orthotropic_from_solid(solid, yield_strength_mpa, orientation_q);

        let hyperelastic = match &solid.hyperelastic {
            Some(HyperelasticLaw::NeoHookean {
                mu_pa,
                bulk_modulus_pa,
            }) => HyperelasticModel::NeoHookean {
                mu_mpa: mu_pa * 1e-6,
                kappa_mpa: bulk_modulus_pa * 1e-6,
            },
            Some(HyperelasticLaw::MooneyRivlin {
                c10_pa,
                c01_pa,
                bulk_modulus_pa,
            }) => HyperelasticModel::MooneyRivlin {
                c10_mpa: c10_pa * 1e-6,
                c01_mpa: c01_pa * 1e-6,
                kappa_mpa: bulk_modulus_pa * 1e-6,
            },
            Some(HyperelasticLaw::Ogden {
                terms,
                bulk_modulus_pa,
            }) => HyperelasticModel::Ogden {
                terms: terms.iter().map(|t| (t.mu_pa * 1e-6, t.alpha)).collect(),
                kappa_mpa: bulk_modulus_pa * 1e-6,
            },
            None => neo_hookean_from_isotropic(&isotropic),
        };

        return ResolvedFeaMaterial {
            name: solid.id.as_str().to_string(),
            isotropic,
            yield_strength_mpa,
            cte_per_k: solid.thermal.thermal_expansion_1_k,
            orthotropic,
            hyperelastic,
        };
    }

    let (name, isotropic, yield_strength_mpa, cte_per_k) = match normalized.as_str() {
        "aluminum" => (
            "aluminum".to_string(),
            IsotropicMaterial {
                youngs_modulus_mpa: 68_900.0,
                poisson_ratio: 0.33,
                density_kg_m3: 2700.0,
                thermal_conductivity_w_mk: 167.0,
            },
            276.0,
            23.1e-6,
        ),
        "titanium" => (
            "titanium".to_string(),
            IsotropicMaterial {
                youngs_modulus_mpa: 113_800.0,
                poisson_ratio: 0.342,
                density_kg_m3: 4430.0,
                thermal_conductivity_w_mk: 6.7,
            },
            880.0,
            8.6e-6,
        ),
        _ => (
            "steel".to_string(),
            IsotropicMaterial::steel(),
            250.0,
            12.0e-6,
        ),
    };

    let orthotropic = orthotropic_from_isotropic(&isotropic, yield_strength_mpa, orientation_q);
    let hyperelastic = neo_hookean_from_isotropic(&isotropic);
    ResolvedFeaMaterial {
        name,
        isotropic,
        yield_strength_mpa,
        cte_per_k,
        orthotropic,
        hyperelastic,
    }
}

fn neo_hookean_from_isotropic(mat: &IsotropicMaterial) -> HyperelasticModel {
    let mu_mpa = mat.youngs_modulus_mpa / (2.0 * (1.0 + mat.poisson_ratio));
    let kappa_mpa = mat.youngs_modulus_mpa / (3.0 * (1.0 - 2.0 * mat.poisson_ratio));
    HyperelasticModel::NeoHookean { mu_mpa, kappa_mpa }
}

fn orthotropic_from_isotropic(
    mat: &IsotropicMaterial,
    yield_mpa: f64,
    orientation_q: [[f64; 3]; 3],
) -> OrthotropicMaterial {
    let e = mat.youngs_modulus_mpa;
    let nu = mat.poisson_ratio;
    let g = e / (2.0 * (1.0 + nu));
    let s = yield_mpa / 3.0_f64.sqrt();
    OrthotropicMaterial {
        ex_mpa: e,
        ey_mpa: e,
        ez_mpa: e,
        nu_xy: nu,
        nu_yz: nu,
        nu_xz: nu,
        g_xy_mpa: g,
        g_yz_mpa: g,
        g_xz_mpa: g,
        orientation_q,
        xt_mpa: yield_mpa,
        xc_mpa: yield_mpa,
        yt_mpa: yield_mpa,
        yc_mpa: yield_mpa,
        zt_mpa: yield_mpa,
        zc_mpa: yield_mpa,
        sxy_mpa: s,
        syz_mpa: s,
        sxz_mpa: s,
    }
}

fn build_orthotropic_from_solid(
    solid: &matlr::SolidMaterial,
    yield_mpa: f64,
    orientation_q: [[f64; 3]; 3],
) -> OrthotropicMaterial {
    let (ex_mpa, ey_mpa, ez_mpa, nu_xy, nu_yz, nu_xz, g_xy_mpa, g_yz_mpa, g_xz_mpa) =
        match solid.elastic {
            ElasticLaw::Orthotropic {
                ex_pa,
                ey_pa,
                ez_pa,
                nu_xy,
                nu_yz,
                nu_xz,
                g_xy_pa,
                g_yz_pa,
                g_xz_pa,
            } => (
                ex_pa * 1e-6,
                ey_pa * 1e-6,
                ez_pa * 1e-6,
                nu_xy,
                nu_yz,
                nu_xz,
                g_xy_pa * 1e-6,
                g_yz_pa * 1e-6,
                g_xz_pa * 1e-6,
            ),
            ElasticLaw::Isotropic { e_pa, nu } => {
                let e = e_pa * 1e-6;
                let g = e / (2.0 * (1.0 + nu));
                (e, e, e, nu, nu, nu, g, g, g)
            }
        };

    let (xt_mpa, xc_mpa, yt_mpa, yc_mpa, zt_mpa, zc_mpa, sxy_mpa, syz_mpa, sxz_mpa) =
        match &solid.failure {
            Some(FailureCriterion::TsaiWu {
                xt_pa,
                xc_pa,
                yt_pa,
                yc_pa,
                zt_pa,
                zc_pa,
                s_xy_pa,
                s_yz_pa,
                s_xz_pa,
            }) => (
                xt_pa * 1e-6,
                xc_pa * 1e-6,
                yt_pa * 1e-6,
                yc_pa * 1e-6,
                zt_pa * 1e-6,
                zc_pa * 1e-6,
                s_xy_pa * 1e-6,
                s_yz_pa * 1e-6,
                s_xz_pa * 1e-6,
            ),
            _ => {
                let s = yield_mpa / 3.0_f64.sqrt();
                (
                    yield_mpa, yield_mpa, yield_mpa, yield_mpa, yield_mpa, yield_mpa, s, s, s,
                )
            }
        };

    OrthotropicMaterial {
        ex_mpa,
        ey_mpa,
        ez_mpa,
        nu_xy,
        nu_yz,
        nu_xz,
        g_xy_mpa,
        g_yz_mpa,
        g_xz_mpa,
        orientation_q,
        xt_mpa,
        xc_mpa,
        yt_mpa,
        yc_mpa,
        zt_mpa,
        zc_mpa,
        sxy_mpa,
        syz_mpa,
        sxz_mpa,
    }
}

/// Supported compute runtime backends for `calibr fea` and `calibr dfm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliBackend {
    /// CPU runtime backend.
    Cpu,
    /// WebGPU runtime backend (requires `--features wgpu`).
    Wgpu,
    /// CUDA runtime backend (requires `--features cuda`).
    Cuda,
}

impl CliBackend {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Wgpu => "wgpu",
            Self::Cuda => "cuda",
        }
    }

    pub(crate) fn validate_available(self) -> Result<(), CliError> {
        match self {
            Self::Cpu => Ok(()),
            Self::Wgpu => {
                #[cfg(feature = "wgpu")]
                {
                    Ok(())
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    Err(CliError::InvalidArgs(
                        "backend `wgpu` is not enabled in this build; rebuild with `--features wgpu` or use `--backend cpu`"
                            .to_string(),
                    ))
                }
            }
            Self::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    Ok(())
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Err(CliError::InvalidArgs(
                        "backend `cuda` is not enabled in this build; rebuild with `--features cuda` or use `--backend cpu`"
                            .to_string(),
                    ))
                }
            }
        }
    }
}

/// Supported FEA study types for `calibr fea`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliFeaStudy {
    /// Linear static structural elasticity.
    Static,
    /// Undamped natural vibration modal analysis.
    Modal,
    /// Steady-state isotropic thermal conduction.
    Thermal,
    /// Incremental J2 von Mises elastoplasticity.
    Elastoplastic,
    /// Frictionless penalty contact against a rigid support plane.
    Contact,
    /// Large-strain decoupled hyperelastic constitutive evaluation.
    Hyperelastic,
    /// 3D orthotropic static elasticity with Bond rotation and Tsai-Wu failure index.
    Orthotropic,
    /// Coupled steady-state thermo-mechanical FEA with thermal eigenstrain loads.
    Thermomech,
}

impl CliFeaStudy {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Modal => "modal",
            Self::Thermal => "thermal",
            Self::Elastoplastic => "elastoplastic",
            Self::Contact => "contact",
            Self::Hyperelastic => "hyperelastic",
            Self::Orthotropic => "orthotropic",
            Self::Thermomech => "thermomech",
        }
    }
}

/// Supported sparse CG preconditioners for `calibr fea`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliPreconditioner {
    /// Diagonal Jacobi inverse scaling.
    Jacobi,
    /// Polynomial Chebyshev preconditioner.
    Chebyshev,
    /// Algebraic multigrid (AMG) preconditioner.
    Amg,
}

impl CliPreconditioner {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Jacobi => "jacobi",
            Self::Chebyshev => "chebyshev",
            Self::Amg => "amg",
        }
    }

    const fn to_sparse_preconditioner(self) -> SparsePreconditioner {
        match self {
            Self::Jacobi => SparsePreconditioner::Jacobi,
            Self::Chebyshev => SparsePreconditioner::Chebyshev,
            Self::Amg => SparsePreconditioner::Amg,
        }
    }
}

/// Axis-aligned bounding-box boundary plane selector for `calibr fea`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliBoundaryAxis {
    /// Minimum-X boundary plane.
    #[value(name = "x-min")]
    XMin,
    /// Maximum-X boundary plane.
    #[value(name = "x-max")]
    XMax,
    /// Minimum-Y boundary plane.
    #[value(name = "y-min")]
    YMin,
    /// Maximum-Y boundary plane.
    #[value(name = "y-max")]
    YMax,
    /// Minimum-Z boundary plane.
    #[value(name = "z-min")]
    ZMin,
    /// Maximum-Z boundary plane.
    #[value(name = "z-max")]
    ZMax,
}

impl CliBoundaryAxis {
    const fn set_name(self) -> &'static str {
        match self {
            Self::XMin => "x_min",
            Self::XMax => "x_max",
            Self::YMin => "y_min",
            Self::YMax => "y_max",
            Self::ZMin => "z_min",
            Self::ZMax => "z_max",
        }
    }

    const fn axis_index(self) -> usize {
        match self {
            Self::XMin | Self::XMax => 0,
            Self::YMin | Self::YMax => 1,
            Self::ZMin | Self::ZMax => 2,
        }
    }

    const fn is_max(self) -> bool {
        matches!(self, Self::XMax | Self::YMax | Self::ZMax)
    }

    const fn opposite(self) -> Self {
        match self {
            Self::XMin => Self::XMax,
            Self::XMax => Self::XMin,
            Self::YMin => Self::YMax,
            Self::YMax => Self::YMin,
            Self::ZMin => Self::ZMax,
            Self::ZMax => Self::ZMin,
        }
    }

    const fn default_inward_load_dir(self) -> [f64; 3] {
        match self {
            Self::XMin => [1.0, 0.0, 0.0],
            Self::XMax => [-1.0, 0.0, 0.0],
            Self::YMin => [0.0, 1.0, 0.0],
            Self::YMax => [0.0, -1.0, 0.0],
            Self::ZMin => [0.0, 0.0, 1.0],
            Self::ZMax => [0.0, 0.0, -1.0],
        }
    }
}

/// Cardinal load force direction vector for `calibr fea`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliLoadDir {
    /// Positive X axis `[1, 0, 0]`.
    #[value(name = "x")]
    PosX,
    /// Positive Y axis `[0, 1, 0]`.
    #[value(name = "y")]
    PosY,
    /// Positive Z axis `[0, 0, 1]`.
    #[value(name = "z")]
    PosZ,
    /// Negative X axis `[-1, 0, 0]`.
    #[value(name = "-x")]
    NegX,
    /// Negative Y axis `[0, -1, 0]`.
    #[value(name = "-y")]
    NegY,
    /// Negative Z axis `[0, 0, -1]`.
    #[value(name = "-z")]
    NegZ,
}

impl CliLoadDir {
    const fn unit_vector(self) -> [f64; 3] {
        match self {
            Self::PosX => [1.0, 0.0, 0.0],
            Self::PosY => [0.0, 1.0, 0.0],
            Self::PosZ => [0.0, 0.0, 1.0],
            Self::NegX => [-1.0, 0.0, 0.0],
            Self::NegY => [0.0, -1.0, 0.0],
            Self::NegZ => [0.0, 0.0, -1.0],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrawOutputFormat {
    Svg,
    Dxf,
    Pdf,
}

impl DrawOutputFormat {
    fn from_path(path: &Path) -> Result<Self, CliError> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .ok_or_else(|| {
                CliError::InvalidArgs(format!(
                    "drawing output `{}` has no recognized extension (expected .svg, .dxf, or .pdf)",
                    path.display()
                ))
            })?;
        match ext.as_str() {
            "svg" => Ok(Self::Svg),
            "dxf" => Ok(Self::Dxf),
            "pdf" => Ok(Self::Pdf),
            other => Err(CliError::InvalidArgs(format!(
                "unsupported drawing format `.{other}` on `{}` (expected .svg, .dxf, or .pdf)",
                path.display()
            ))),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Svg => "svg",
            Self::Dxf => "dxf",
            Self::Pdf => "pdf",
        }
    }
}

/// Per-view summary emitted by `calibr draw`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DrawViewSummary {
    /// View identifier on the sheet.
    pub id: u32,
    /// Human-readable view name.
    pub name: String,
    /// Number of projected 2D vector curves in this view.
    pub curves: usize,
}

/// JSON report emitted by `calibr draw`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DrawReport {
    /// Source `.calibr` document path.
    pub input: String,
    /// Destination drawing output path.
    pub output: String,
    /// Output format identifier (`svg`, `dxf`, or `pdf`).
    pub format: String,
    /// Drafting projection standard (`iso` or `asme`).
    pub standard: String,
    /// Physical sheet size label.
    pub sheet_size: String,
    /// View scale factor.
    pub scale: f64,
    /// Title-block drawing title.
    pub title: String,
    /// Per-view curve summaries.
    pub views: Vec<DrawViewSummary>,
    /// Total 2D curves across all projected views.
    pub total_curves: usize,
    /// Number of associative dimensions on the sheet.
    pub dimensions: usize,
    /// Total bytes written to `output`.
    pub bytes_written: usize,
}

/// Single DFM finding projection emitted by `calibr dfm`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DfmFindingSummary {
    /// Violation category identifier.
    pub kind: String,
    /// Offending B-Rep face identifier string.
    pub face: String,
    /// Measured geometric metric.
    pub measured: f64,
    /// Configured limit threshold.
    pub limit: f64,
    /// Actionable diagnostic message.
    pub message: String,
}

/// Per-body DFM report entry emitted by `calibr dfm`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DfmBodyReport {
    /// Body identifier.
    pub id: u64,
    /// Body name.
    pub name: String,
    /// `true` when zero manufacturability findings were triggered on this body.
    pub passed: bool,
    /// Total B-Rep faces inspected.
    pub faces_checked: usize,
    /// Detected manufacturability findings.
    pub findings: Vec<DfmFindingSummary>,
}

/// JSON report emitted by `calibr dfm`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DfmReportSummary {
    /// Source `.calibr` document path.
    pub input: String,
    /// Active compute backend (`cpu`, `wgpu`, or `cuda`).
    pub backend: String,
    /// `true` when every evaluated body passed all DFM checks.
    pub passed: bool,
    /// Active DFM limits used for inspection.
    pub config: DfmConfig,
    /// Total B-Rep faces checked across all bodies.
    pub total_faces_checked: usize,
    /// Total DFM findings across all bodies.
    pub total_findings: usize,
    /// Finding counts grouped deterministically by category name.
    pub counts_by_kind: BTreeMap<String, usize>,
    /// Per-body DFM reports.
    pub bodies: Vec<DfmBodyReport>,
}

/// JSON report emitted by `calibr fea`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FeaReport {
    /// Source `.calibr` document path.
    pub input: String,
    /// Active compute backend (`cpu`, `wgpu`, or `cuda`).
    pub backend: String,
    /// FEA study kind (`static`, `modal`, `thermal`, `elastoplastic`, or `contact`).
    pub study: String,
    /// Sparse CG preconditioner (`jacobi`, `chebyshev`, or `amg`).
    pub preconditioner: String,
    /// Evaluated primary body identifier.
    pub body_id: u64,
    /// Evaluated primary body name.
    pub body_name: String,
    /// Selected material preset name.
    pub material: String,
    /// Reference yield strength in MPa used for factor of safety.
    pub yield_strength_mpa: f64,
    /// Total applied load magnitude in Newtons.
    pub load_n: f64,
    /// Target maximum tetrahedral edge length in millimetres.
    pub max_edge_mm: f64,
    /// Element order identifier.
    pub element_order: String,
    /// Total mesh nodes.
    pub node_count: usize,
    /// Total tetrahedral elements.
    pub element_count: usize,
    /// Fixed support face name (`z_min` or `x_min`).
    pub fixed_face: String,
    /// Loaded opposing face name (`z_max` or `x_max`).
    pub loaded_face: String,
    /// Maximum nodal displacement magnitude in millimetres.
    pub max_displacement_mm: f64,
    /// Maximum element von Mises stress in MPa.
    pub max_von_mises_mpa: f64,
    /// Yield factor of safety (`yield_strength_mpa / max_von_mises_mpa`, `None` if zero stress).
    pub factor_of_safety: Option<f64>,
    /// Global free-DOF equilibrium residual norm `||K_ff u_f - rhs||_2`.
    pub equilibrium_residual: f64,
    /// Natural frequencies in Hz when `--study modal` is selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modal_frequencies_hz: Option<Vec<f64>>,
    /// Minimum steady-state temperature in degrees Celsius when `--study thermal` is selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_temp_c: Option<f64>,
    /// Maximum steady-state temperature in degrees Celsius when `--study thermal` is selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_temp_c: Option<f64>,
    /// Maximum equivalent plastic strain when `--study elastoplastic` is selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_equivalent_plastic_strain: Option<f64>,
    /// Count of active contact nodes when `--study contact` is selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_contact_nodes: Option<usize>,
    /// Total normal contact reaction force in Newtons when `--study contact` is selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_contact_reaction_n: Option<f64>,
    /// Convergence flag for nonlinear studies (`elastoplastic` or `contact`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub converged: Option<bool>,
    /// Maximum Tsai-Wu failure index when `--study orthotropic` is selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tsai_wu_index: Option<f64>,
    /// Hyperelastic strain energy density in MPa when `--study hyperelastic` is selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strain_energy_mpa: Option<f64>,
    /// Deformation gradient volume ratio `J = det(F)` when `--study hyperelastic` is selected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hyperelastic_jacobian: Option<f64>,
    /// Optional exported MSH 4.1 file path.
    pub exported_msh: Option<String>,
    /// Optional exported `.inp` deck file path.
    pub exported_inp: Option<String>,
}

/// Evaluates `input`, builds a 3-view orthographic + isometric shop drawing sheet, and exports
/// SVG, true-arc DXF, or PDF/A-2b according to the `output` file extension.
pub fn cmd_draw(
    input: &Path,
    output: &Path,
    standard: CliDrawingStandard,
    scale: Option<f64>,
    title: Option<&str>,
    json: bool,
) -> Result<String, CliError> {
    let out_fmt = DrawOutputFormat::from_path(output)?;
    let view_scale = match scale {
        Some(s) => {
            if !s.is_finite() || s <= 0.0 {
                return Err(CliError::InvalidArgs(format!(
                    "drawing scale must be finite and positive, got {s}"
                )));
            }
            s
        }
        None => 1.0,
    };

    let doc = read_and_parse(input)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    if eval.bodies.is_empty() {
        return Err(CliError::CheckFailed(
            "document produced zero evaluated solid bodies".to_string(),
        ));
    }

    let (owned_model, owned_solids);
    let (model_ref, solids_slice): (&BrepModel, &[SolidId]) = if eval.bodies.len() == 1
        && let Some(body) = eval.bodies.values().next()
    {
        owned_solids = vec![body.solid.solid];
        (&body.solid.model, &owned_solids)
    } else {
        let mut combined = BrepModel::new();
        let mut sids = Vec::with_capacity(eval.bodies.len());
        for body in eval.bodies.values() {
            sids.push(copy_solid_into_model(
                &body.solid.model,
                body.solid.solid,
                &mut combined,
            )?);
        }
        owned_model = combined;
        owned_solids = sids;
        (&owned_model, &owned_solids)
    };

    let proj_std = standard.to_projection_standard();
    let sheet_size = standard.default_sheet_size();
    let [sheet_w, sheet_h] = sheet_size.dimensions_mm();

    let resolved_title = title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            eval.bodies
                .values()
                .next()
                .map(|b| b.name.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| stem_or_default(input))
        });

    let scale_label = format_scale_label(view_scale);
    let metadata = PartMetadata {
        title: resolved_title.clone(),
        scale_label,
        units_label: doc.header().units.to_string().to_ascii_uppercase(),
        ..PartMetadata::default()
    };

    let filter = HlrFilter::default();
    let hlr_cfg = HlrConfig::default();

    let front_origin = match proj_std {
        ProjectionStandard::IsoFirstAngle => [sheet_w * 0.48, sheet_h * 0.62],
        ProjectionStandard::AsmeThirdAngle => [sheet_w * 0.28, sheet_h * 0.36],
    };

    let front = project_view(
        1,
        "Front",
        model_ref,
        solids_slice,
        ViewSpec::Orthographic {
            dir: OrthoDirection::Front,
            standard: proj_std,
        },
        &filter,
        front_origin,
        view_scale,
        &hlr_cfg,
    )?;

    let mut top = project_view(
        2,
        "Top",
        model_ref,
        solids_slice,
        ViewSpec::Orthographic {
            dir: OrthoDirection::Top,
            standard: proj_std,
        },
        &filter,
        [0.0, 0.0],
        view_scale,
        &hlr_cfg,
    )?;
    top.origin_sheet_mm =
        recommended_ortho_origin_mm(&front, top.bounds_2d, OrthoDirection::Top, proj_std, 24.0);

    let mut right = project_view(
        3,
        "Right",
        model_ref,
        solids_slice,
        ViewSpec::Orthographic {
            dir: OrthoDirection::Right,
            standard: proj_std,
        },
        &filter,
        [0.0, 0.0],
        view_scale,
        &hlr_cfg,
    )?;
    right.origin_sheet_mm = recommended_ortho_origin_mm(
        &front,
        right.bounds_2d,
        OrthoDirection::Right,
        proj_std,
        24.0,
    );

    let iso_origin = [right.origin_sheet_mm[0], top.origin_sheet_mm[1]];
    let iso = project_view(
        4,
        "Isometric",
        model_ref,
        solids_slice,
        ViewSpec::Isometric,
        &filter,
        iso_origin,
        view_scale,
        &hlr_cfg,
    )?;

    let mut sheet = DrawingSheet::new(sheet_size, proj_std, metadata);
    sheet.add_view(front);
    sheet.add_view(top);
    sheet.add_view(right);
    sheet.add_view(iso);

    let bytes = match out_fmt {
        DrawOutputFormat::Svg => export_sheet_svg(&sheet)?.into_bytes(),
        DrawOutputFormat::Dxf => export_sheet_dxf(&sheet)?.into_bytes(),
        DrawOutputFormat::Pdf => export_sheet_pdfa2b(&sheet)?,
    };
    let bytes_written = write_output_bytes(output, &bytes)?;

    let views: Vec<DrawViewSummary> = sheet
        .views
        .iter()
        .map(|v| DrawViewSummary {
            id: v.id,
            name: v.name.clone(),
            curves: v.curves.len(),
        })
        .collect();
    let total_curves: usize = views.iter().map(|v| v.curves).sum();
    let dimensions = sheet.dimensions.len();

    let report = DrawReport {
        input: input.display().to_string(),
        output: output.display().to_string(),
        format: out_fmt.as_str().to_string(),
        standard: standard.as_str().to_string(),
        sheet_size: sheet_size.label().to_string(),
        scale: view_scale,
        title: resolved_title,
        views,
        total_curves,
        dimensions,
        bytes_written,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let mut out = format!(
        "draw {} -> {} (format={}, standard={}, sheet={}, scale={:.3}, views={}, curves={}, dimensions={}, bytes={})\n",
        report.input,
        report.output,
        report.format,
        report.standard,
        report.sheet_size,
        report.scale,
        report.views.len(),
        report.total_curves,
        report.dimensions,
        report.bytes_written,
    );
    for v in &report.views {
        out.push_str(&format!(
            "  view {} \"{}\": curves={}\n",
            v.id, v.name, v.curves
        ));
    }
    Ok(out)
}

/// Evaluates `input` and runs live DFM manufacturability checks on every evaluated solid body.
pub fn cmd_dfm(
    input: &Path,
    min_wall: Option<f64>,
    min_draft_deg: Option<f64>,
    max_aspect: Option<f64>,
    backend: CliBackend,
    json: bool,
) -> Result<String, CliError> {
    backend.validate_available()?;
    let mut cfg = DfmConfig::default();
    if let Some(v) = min_wall {
        if !v.is_finite() || v <= 0.0 {
            return Err(CliError::InvalidArgs(format!(
                "min-wall must be finite and positive, got {v}"
            )));
        }
        cfg.min_wall_mm = v;
    }
    if let Some(v) = min_draft_deg {
        if !v.is_finite() || v < 0.0 {
            return Err(CliError::InvalidArgs(format!(
                "min-draft-deg must be finite and non-negative, got {v}"
            )));
        }
        cfg.min_draft_deg = v;
    }
    if let Some(v) = max_aspect {
        if !v.is_finite() || v <= 0.0 {
            return Err(CliError::InvalidArgs(format!(
                "max-aspect must be finite and positive, got {v}"
            )));
        }
        cfg.max_pocket_ld_ratio = v;
    }

    let doc = read_and_parse(input)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    if eval.bodies.is_empty() {
        return Err(CliError::CheckFailed(
            "document produced zero evaluated solid bodies".to_string(),
        ));
    }

    let mut bodies = Vec::with_capacity(eval.bodies.len());
    let mut counts_by_kind: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_faces_checked = 0usize;
    let mut total_findings = 0usize;
    let mut all_passed = true;

    for body in eval.bodies.values() {
        let rep = run_dfm_on_backend(backend, &body.solid.model, body.solid.solid, &cfg)?;
        all_passed &= rep.passed;
        total_faces_checked += rep.faces_checked;
        total_findings += rep.findings.len();

        let findings: Vec<DfmFindingSummary> = rep
            .findings
            .into_iter()
            .map(|f| {
                let kind = dfm_kind_str(f.kind).to_string();
                *counts_by_kind.entry(kind.clone()).or_insert(0) += 1;
                DfmFindingSummary {
                    kind,
                    face: format!("{:?}", f.face),
                    measured: f.measured,
                    limit: f.limit,
                    message: f.message,
                }
            })
            .collect();

        bodies.push(DfmBodyReport {
            id: body.id.0,
            name: body.name.clone(),
            passed: rep.passed,
            faces_checked: rep.faces_checked,
            findings,
        });
    }

    let report = DfmReportSummary {
        input: input.display().to_string(),
        backend: backend.as_str().to_string(),
        passed: all_passed,
        config: cfg,
        total_faces_checked,
        total_findings,
        counts_by_kind,
        bodies,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let status = if report.passed { "PASS" } else { "FAIL" };
    let mut out = format!(
        "dfm {} [{}]: bodies={}, faces_checked={}, findings={}\n",
        report.input,
        status,
        report.bodies.len(),
        report.total_faces_checked,
        report.total_findings,
    );
    for b in &report.bodies {
        let b_status = if b.passed { "PASS" } else { "FAIL" };
        out.push_str(&format!(
            "  body {} \"{}\" [{}]: faces={}, findings={}\n",
            b.id,
            b.name,
            b_status,
            b.faces_checked,
            b.findings.len()
        ));
        for f in &b.findings {
            out.push_str(&format!(
                "    [{}] {}: measured={:.4}, limit={:.4} -- {}\n",
                f.kind, f.face, f.measured, f.limit, f.message
            ));
        }
    }
    Ok(out)
}

/// Evaluates `input`, meshes the primary solid into `Tet10`, runs the requested FEA study,
/// optionally exports `.msh` and/or `.inp` files, and returns a summary or JSON report.
#[allow(clippy::too_many_arguments)]
pub fn cmd_fea(
    input: &Path,
    study: CliFeaStudy,
    preconditioner: CliPreconditioner,
    material: &str,
    load_n: f64,
    max_edge_mm: Option<f64>,
    delta_t: f64,
    build_axis: CliBuildAxis,
    backend: CliBackend,
    fix_axis: Option<CliBoundaryAxis>,
    load_axis: Option<CliBoundaryAxis>,
    load_dir_flag: Option<CliLoadDir>,
    export_msh: Option<&Path>,
    export_inp_path: Option<&Path>,
    json: bool,
) -> Result<String, CliError> {
    backend.validate_available()?;
    if !load_n.is_finite() || load_n <= 0.0 {
        return Err(CliError::InvalidArgs(format!(
            "load-n must be finite and positive, got {load_n}"
        )));
    }
    if !delta_t.is_finite() {
        return Err(CliError::InvalidArgs(format!(
            "delta-t must be finite, got {delta_t}"
        )));
    }
    if let Some(edge) = max_edge_mm
        && (!edge.is_finite() || edge <= 0.0)
    {
        return Err(CliError::InvalidArgs(format!(
            "max-edge-mm must be finite and positive, got {edge}"
        )));
    }

    let doc = read_and_parse(input)?;
    let eval = evaluate_document(&doc, None, &BTreeMap::new(), &EvaluatorConfig::default())?;
    let body = eval.bodies.values().next().ok_or_else(|| {
        CliError::CheckFailed("document produced zero evaluated solid bodies".to_string())
    })?;

    let (bmin, bmax) = body.mass.bounding_box;
    let dx = (bmax[0] - bmin[0]).abs();
    let dy = (bmax[1] - bmin[1]).abs();
    let dz = (bmax[2] - bmin[2]).abs();
    let diag = (dx * dx + dy * dy + dz * dz).sqrt();
    let target_edge = max_edge_mm.unwrap_or_else(|| (diag / 4.0).clamp(2.0, 40.0));

    let mut mesh = generate_tet_mesh_from_solid(
        &body.solid.model,
        body.solid.solid,
        target_edge,
        ElementOrder::Tet10Straight,
    )?;

    let (fixed_name, loaded_name, fixed_nodes, load_nodes, load_dir) =
        select_boundary_node_sets(&mesh.nodes, fix_axis, load_axis, load_dir_flag)?;
    mesh.named_sets
        .insert(fixed_name.to_string(), fixed_nodes.clone());
    mesh.named_sets
        .insert(loaded_name.to_string(), load_nodes.clone());

    let resolved_mat = resolve_fea_material(material, build_axis);
    let mat = resolved_mat.isotropic;
    let yield_mpa = resolved_mat.yield_strength_mpa;
    let bcs = vec![DirichletBc {
        nodes: fixed_nodes.clone(),
        fix_xyz: [true, true, true],
        prescribed_mm: [0.0, 0.0, 0.0],
    }];

    let per_node_n = load_n / (load_nodes.len() as f64);
    let loads: Vec<NodalLoad> = load_nodes
        .iter()
        .copied()
        .map(|node| NodalLoad {
            node,
            force_n: [
                load_dir[0] * per_node_n,
                load_dir[1] * per_node_n,
                load_dir[2] * per_node_n,
            ],
        })
        .collect();

    let exported_msh = if let Some(msh_path) = export_msh {
        let msh_text = export_gmsh_msh41(&mesh)?;
        let _ = write_output_bytes(msh_path, msh_text.as_bytes())?;
        Some(msh_path.display().to_string())
    } else {
        None
    };

    let exported_inp = if let Some(inp_path) = export_inp_path {
        let inp_text = export_inp(&mesh, &mat, &bcs)?;
        let _ = write_output_bytes(inp_path, inp_text.as_bytes())?;
        Some(inp_path.display().to_string())
    } else {
        None
    };

    let outcome = solve_fea_study_on_backend(
        backend,
        study,
        preconditioner.to_sparse_preconditioner(),
        &mesh,
        &resolved_mat,
        delta_t,
        load_n,
        [dx, dy, dz],
        &bcs,
        &fixed_nodes,
        &load_nodes,
        fixed_name,
        load_dir,
        &loads,
    )?;

    let factor_of_safety = if outcome.max_von_mises_mpa > 1e-12 {
        Some(yield_mpa / outcome.max_von_mises_mpa)
    } else {
        None
    };

    let report = FeaReport {
        input: input.display().to_string(),
        backend: backend.as_str().to_string(),
        study: study.as_str().to_string(),
        preconditioner: preconditioner.as_str().to_string(),
        body_id: body.id.0,
        body_name: body.name.clone(),
        material: resolved_mat.name,
        yield_strength_mpa: yield_mpa,
        load_n,
        max_edge_mm: target_edge,
        element_order: "tet10".to_string(),
        node_count: mesh.nodes.len(),
        element_count: mesh.elements.len(),
        fixed_face: fixed_name.to_string(),
        loaded_face: loaded_name.to_string(),
        max_displacement_mm: outcome.max_displacement_mm,
        max_von_mises_mpa: outcome.max_von_mises_mpa,
        factor_of_safety,
        equilibrium_residual: outcome.equilibrium_residual,
        modal_frequencies_hz: outcome.modal_frequencies_hz,
        min_temp_c: outcome.min_temp_c,
        max_temp_c: outcome.max_temp_c,
        max_equivalent_plastic_strain: outcome.max_equivalent_plastic_strain,
        active_contact_nodes: outcome.active_contact_nodes,
        total_contact_reaction_n: outcome.total_contact_reaction_n,
        converged: outcome.converged,
        max_tsai_wu_index: outcome.max_tsai_wu_index,
        strain_energy_mpa: outcome.strain_energy_mpa,
        hyperelastic_jacobian: outcome.hyperelastic_jacobian,
        exported_msh,
        exported_inp,
    };

    if json {
        return Ok(format!("{}\n", serde_json::to_string_pretty(&report)?));
    }

    let fos_str = match report.factor_of_safety {
        Some(fos) => format!("{fos:.3}"),
        None => "inf".to_string(),
    };
    let mut out = format!(
        "fea {} (study={}, preconditioner={}, body {} \"{}\", material={}, load={:.2} N, nodes={}, tets={}):\n",
        report.input,
        report.study,
        report.preconditioner,
        report.body_id,
        report.body_name,
        report.material,
        report.load_n,
        report.node_count,
        report.element_count,
    );
    out.push_str(&format!(
        "  bc: fixed={}, loaded={}\n",
        report.fixed_face, report.loaded_face
    ));
    match study {
        CliFeaStudy::Modal => {
            if let Some(freqs) = &report.modal_frequencies_hz {
                let labels: Vec<String> = freqs.iter().map(|f| format!("{f:.2} Hz")).collect();
                out.push_str(&format!("  modal_frequencies=[{}]\n", labels.join(", ")));
            }
        }
        CliFeaStudy::Thermal => {
            if let (Some(tmin), Some(tmax)) = (report.min_temp_c, report.max_temp_c) {
                out.push_str(&format!(
                    "  temperature: min={tmin:.2} C, max={tmax:.2} C\n"
                ));
            }
        }
        CliFeaStudy::Static
        | CliFeaStudy::Elastoplastic
        | CliFeaStudy::Contact
        | CliFeaStudy::Hyperelastic
        | CliFeaStudy::Orthotropic
        | CliFeaStudy::Thermomech => {
            out.push_str(&format!(
                "  max_displacement={:.6} mm, max_von_mises={:.4} MPa, factor_of_safety={}, equilibrium_residual={:.3e}\n",
                report.max_displacement_mm,
                report.max_von_mises_mpa,
                fos_str,
                report.equilibrium_residual,
            ));
            if let Some(eps_p) = report.max_equivalent_plastic_strain {
                out.push_str(&format!(
                    "  max_equivalent_plastic_strain={eps_p:.6}, converged={}\n",
                    report.converged.unwrap_or(false)
                ));
            }
            if let (Some(active), Some(rxn)) =
                (report.active_contact_nodes, report.total_contact_reaction_n)
            {
                out.push_str(&format!(
                    "  contact: active_nodes={active}, total_reaction={rxn:.2} N, converged={}\n",
                    report.converged.unwrap_or(false)
                ));
            }
            if let Some(tw) = report.max_tsai_wu_index {
                out.push_str(&format!("  max_tsai_wu_index={tw:.6}\n"));
            }
            if let (Some(psi), Some(jac)) = (report.strain_energy_mpa, report.hyperelastic_jacobian)
            {
                out.push_str(&format!(
                    "  hyperelastic: strain_energy={psi:.6} MPa, jacobian={jac:.6}\n"
                ));
            }
            if let (Some(tmin), Some(tmax)) = (report.min_temp_c, report.max_temp_c) {
                out.push_str(&format!(
                    "  temperature: min={tmin:.2} C, max={tmax:.2} C\n"
                ));
            }
        }
    }
    if let Some(msh) = &report.exported_msh {
        out.push_str(&format!("  exported_msh={msh}\n"));
    }
    if let Some(inp) = &report.exported_inp {
        out.push_str(&format!("  exported_inp={inp}\n"));
    }
    Ok(out)
}

/// Builds an in-process [`CalibrAxpHost`] and its loopback [`axum::Router`] for `file` and `token`.
pub fn build_axp_host_and_router(
    file: Option<&Path>,
    token: &str,
) -> Result<(CalibrAxpHost, axum::Router), CliError> {
    if token.trim().is_empty() {
        return Err(CliError::InvalidArgs(
            "AXP bootstrap token must not be empty".to_string(),
        ));
    }
    let doc = match file {
        Some(path) => read_and_parse(path)?,
        None => CstDocument::parse(DEFAULT_MCP_DOCUMENT)?,
    };
    let workspace_root = match file.and_then(Path::parent) {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => std::env::current_dir().map_err(|source| CliError::Io {
            path: ".".to_string(),
            source,
        })?,
    };
    let host = CalibrAxpHost::new(doc, None)?;
    let router = build_loopback_router(host.runtime().clone(), token, &workspace_root)?;
    Ok((host, router))
}

/// Starts the loopback AXP HTTP JSON-RPC + SSE host server bound to `bind` with bearer `token`.
pub fn cmd_axp(file: Option<&Path>, bind: &str, token: &str) -> Result<String, CliError> {
    let addr: SocketAddr = bind.parse().map_err(|err| {
        CliError::InvalidArgs(format!("invalid AXP bind address `{bind}`: {err}"))
    })?;
    if !addr.ip().is_loopback() {
        return Err(CliError::InvalidArgs(format!(
            "AXP server must bind to a loopback address (127.0.0.1 or ::1), got `{bind}`"
        )));
    }
    let (_host, router) = build_axp_host_and_router(file, token)?;
    let rt = tokio::runtime::Runtime::new().map_err(|source| CliError::Io {
        path: "tokio-runtime".to_string(),
        source,
    })?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .map_err(|source| CliError::Io {
                path: addr.to_string(),
                source,
            })?;
        axum::serve(listener, router)
            .await
            .map_err(|source| CliError::Io {
                path: addr.to_string(),
                source,
            })
    })?;
    Ok(String::new())
}

/// Runs the `calibr` MCP JSON-RPC 2.0 server either for a single `--call <json>` request or
/// over newline-delimited stdin/stdout (`--stdio`, default when `--call` is omitted).
pub fn cmd_mcp(
    doc_path: Option<&Path>,
    _stdio: bool,
    call: Option<&str>,
) -> Result<String, CliError> {
    let doc = match doc_path {
        Some(path) => read_and_parse(path)?,
        None => CstDocument::parse(DEFAULT_MCP_DOCUMENT)?,
    };
    let mut server = McpServer::with_default_config(doc);

    if let Some(req_json) = call {
        let resp = server.handle_json_rpc(req_json);
        return Ok(format!("{resp}\n"));
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out_lock = stdout.lock();
    run_mcp_stdio(&mut server, stdin.lock(), &mut out_lock)?;
    Ok(String::new())
}

/// Processes newline-delimited JSON-RPC 2.0 requests from `reader` and writes responses to `writer`.
pub fn run_mcp_stdio<R: BufRead, W: Write>(
    server: &mut McpServer,
    reader: R,
    writer: &mut W,
) -> Result<(), CliError> {
    for line_res in reader.lines() {
        let line = line_res.map_err(|source| CliError::Io {
            path: "<stdin>".to_string(),
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = server.handle_json_rpc(trimmed);
        writeln!(writer, "{resp}").map_err(|source| CliError::Io {
            path: "<stdout>".to_string(),
            source,
        })?;
        writer.flush().map_err(|source| CliError::Io {
            path: "<stdout>".to_string(),
            source,
        })?;
    }
    Ok(())
}

fn run_dfm_on_backend(
    backend: CliBackend,
    model: &BrepModel,
    solid: SolidId,
    cfg: &DfmConfig,
) -> Result<DfmReport, CliError> {
    match backend {
        CliBackend::Cpu => {
            let device = CpuDevice::new();
            let client = CpuRuntime::default_client(&device);
            Ok(run_dfm_check::<CpuRuntime>(
                model,
                solid,
                cfg,
                &client,
                DType::F64,
            )?)
        }
        CliBackend::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                use numr::runtime::wgpu::{WgpuDevice, WgpuRuntime};
                let device = WgpuDevice::new(0);
                let client = WgpuRuntime::default_client(&device);
                Ok(run_dfm_check::<WgpuRuntime>(
                    model,
                    solid,
                    cfg,
                    &client,
                    DType::F32,
                )?)
            }
            #[cfg(not(feature = "wgpu"))]
            {
                let _ = (model, solid, cfg);
                Err(CliError::InvalidArgs(
                    "backend `wgpu` is not enabled in this build; rebuild with `--features wgpu` or use `--backend cpu`"
                        .to_string(),
                ))
            }
        }
        CliBackend::Cuda => {
            #[cfg(feature = "cuda")]
            {
                use numr::runtime::cuda::{CudaDevice, CudaRuntime};
                let device = CudaDevice::new(0);
                let client = CudaRuntime::default_client(&device);
                Ok(run_dfm_check::<CudaRuntime>(
                    model,
                    solid,
                    cfg,
                    &client,
                    DType::F64,
                )?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (model, solid, cfg);
                Err(CliError::InvalidArgs(
                    "backend `cuda` is not enabled in this build; rebuild with `--features cuda` or use `--backend cpu`"
                        .to_string(),
                ))
            }
        }
    }
}

#[derive(Default)]
struct FeaStudyOutcome {
    max_displacement_mm: f64,
    max_von_mises_mpa: f64,
    equilibrium_residual: f64,
    modal_frequencies_hz: Option<Vec<f64>>,
    min_temp_c: Option<f64>,
    max_temp_c: Option<f64>,
    max_equivalent_plastic_strain: Option<f64>,
    active_contact_nodes: Option<usize>,
    total_contact_reaction_n: Option<f64>,
    converged: Option<bool>,
    max_tsai_wu_index: Option<f64>,
    strain_energy_mpa: Option<f64>,
    hyperelastic_jacobian: Option<f64>,
}

fn voigt_von_mises_mpa(s: [f64; 6]) -> f64 {
    let [sxx, syy, szz, sxy, syz, sxz] = s;
    let d1 = sxx - syy;
    let d2 = syy - szz;
    let d3 = szz - sxx;
    (0.5 * (d1 * d1 + d2 * d2 + d3 * d3 + 6.0 * (sxy * sxy + syz * syz + sxz * sxz))).sqrt()
}

#[allow(clippy::too_many_arguments)]
fn solve_fea_study_with_runtime<R>(
    study: CliFeaStudy,
    preconditioner: SparsePreconditioner,
    mesh: &TetMesh,
    resolved_mat: &ResolvedFeaMaterial,
    delta_t: f64,
    load_n: f64,
    bbox_spans_mm: [f64; 3],
    bcs: &[DirichletBc],
    fixed_nodes: &BTreeSet<usize>,
    load_nodes: &BTreeSet<usize>,
    fixed_face: &str,
    load_dir: [f64; 3],
    loads: &[NodalLoad],
    client: &R::Client,
    dtype: DType,
) -> Result<FeaStudyOutcome, CliError>
where
    R: Runtime<DType = DType>,
    R::Client: numr::ops::TensorOps<R>
        + numr::ops::ScalarOps<R>
        + numr::algorithm::linalg::LinearAlgebraAlgorithms<R>
        + numr::algorithm::iterative::IterativeSolvers<R>,
{
    let mat = &resolved_mat.isotropic;
    let yield_mpa = resolved_mat.yield_strength_mpa;
    match study {
        CliFeaStudy::Static => {
            let cfg = StaticSolverConfig {
                preconditioner,
                ..StaticSolverConfig::default()
            };
            let sol =
                solve_tet_static_with_config::<R>(mesh, mat, bcs, loads, &[], &cfg, client, dtype)?;
            Ok(FeaStudyOutcome {
                max_displacement_mm: sol.max_displacement_mm,
                max_von_mises_mpa: sol.max_von_mises_mpa,
                equilibrium_residual: sol.equilibrium_residual,
                ..FeaStudyOutcome::default()
            })
        }
        CliFeaStudy::Modal => {
            let sol = solve_tet_modal::<R>(mesh, mat, bcs, 4, client, dtype)?;
            Ok(FeaStudyOutcome {
                modal_frequencies_hz: Some(sol.frequencies_hz),
                ..FeaStudyOutcome::default()
            })
        }
        CliFeaStudy::Thermal => {
            let fixed_temps = vec![
                FixedTemperatureBc {
                    nodes: fixed_nodes.clone(),
                    temperature_c: 20.0,
                },
                FixedTemperatureBc {
                    nodes: load_nodes.clone(),
                    temperature_c: 100.0,
                },
            ];
            let sol = solve_tet_thermal::<R>(mesh, mat, &fixed_temps, &[], client, dtype)?;
            Ok(FeaStudyOutcome {
                min_temp_c: Some(sol.min_temp_c),
                max_temp_c: Some(sol.max_temp_c),
                ..FeaStudyOutcome::default()
            })
        }
        CliFeaStudy::Elastoplastic => {
            let plastic_mat = NonlinearPlasticMaterial {
                elastic: *mat,
                yield_stress_mpa: yield_mpa,
                hardening_modulus_mpa: 0.1 * mat.youngs_modulus_mpa,
            };
            let cfg = NonlinearSolverConfig {
                load_steps: 4,
                max_newton_iterations: 15,
                tolerance: 1e-8,
                preconditioner,
            };
            let sol = solve_tet_elastoplastic_nonlinear::<R>(
                mesh,
                &plastic_mat,
                bcs,
                loads,
                &[],
                &cfg,
                client,
                dtype,
            )?;
            let last_res = sol.load_step_residuals.last().copied().unwrap_or(0.0);
            Ok(FeaStudyOutcome {
                max_displacement_mm: sol.max_displacement_mm,
                max_von_mises_mpa: sol.max_von_mises_mpa,
                equilibrium_residual: last_res,
                max_equivalent_plastic_strain: Some(sol.max_equivalent_plastic_strain),
                converged: Some(sol.converged),
                ..FeaStudyOutcome::default()
            })
        }
        CliFeaStudy::Contact => {
            let (contact_bcs, contact_plane) =
                build_contact_setup(mesh, fixed_nodes, fixed_face, load_dir);
            let cfg = NonlinearSolverConfig {
                load_steps: 1,
                max_newton_iterations: 20,
                tolerance: 1e-8,
                preconditioner,
            };
            let sol = solve_tet_contact::<R>(
                mesh,
                mat,
                &contact_bcs,
                loads,
                &[],
                &[contact_plane],
                &cfg,
                client,
                dtype,
            )?;
            Ok(FeaStudyOutcome {
                max_displacement_mm: sol.max_displacement_mm,
                max_von_mises_mpa: sol.max_von_mises_mpa,
                equilibrium_residual: sol.equilibrium_residual,
                active_contact_nodes: Some(sol.active_contact_nodes.len()),
                total_contact_reaction_n: Some(sol.total_contact_reaction_n),
                converged: Some(sol.converged),
                ..FeaStudyOutcome::default()
            })
        }
        CliFeaStudy::Hyperelastic => {
            let [dx, dy, dz] = bbox_spans_mm;
            let axis = if load_dir[0].abs() > 0.5 {
                0
            } else if load_dir[1].abs() > 0.5 {
                1
            } else {
                2
            };
            let (span_mm, area_mm2) = match axis {
                0 => (dx.max(1.0), (dy * dz).max(1.0)),
                1 => (dy.max(1.0), (dx * dz).max(1.0)),
                _ => (dz.max(1.0), (dx * dy).max(1.0)),
            };
            let sigma_nom_mpa = load_n / area_mm2;
            let mu_est = (mat.youngs_modulus_mpa / (2.0 * (1.0 + mat.poisson_ratio))).max(0.1);
            let stretch = (1.0 + sigma_nom_mpa / (3.0 * mu_est)).clamp(1.02, 2.5);
            let transverse = stretch.powf(-0.5);
            let mut f = [[0.0_f64; 3]; 3];
            for (d, row) in f.iter_mut().enumerate() {
                row[d] = if d == axis { stretch } else { transverse };
            }
            let resp = evaluate_hyperelastic(&resolved_mat.hyperelastic, &f)?;
            let vm = voigt_von_mises_mpa(resp.cauchy_stress_mpa);
            Ok(FeaStudyOutcome {
                max_displacement_mm: (stretch - 1.0).abs() * span_mm,
                max_von_mises_mpa: vm,
                equilibrium_residual: 0.0,
                converged: Some(true),
                strain_energy_mpa: Some(resp.strain_energy_mpa),
                hyperelastic_jacobian: Some(resp.jacobian),
                ..FeaStudyOutcome::default()
            })
        }
        CliFeaStudy::Orthotropic => {
            let cfg = StaticSolverConfig {
                preconditioner,
                ..StaticSolverConfig::default()
            };
            let sol = solve_tet_orthotropic_static::<R>(
                mesh,
                &resolved_mat.orthotropic,
                bcs,
                loads,
                &[],
                None,
                &cfg,
                client,
                dtype,
            )?;
            Ok(FeaStudyOutcome {
                max_displacement_mm: sol.max_displacement_mm,
                max_von_mises_mpa: sol.max_von_mises_mpa,
                equilibrium_residual: sol.equilibrium_residual,
                max_tsai_wu_index: Some(sol.max_tsai_wu_index),
                ..FeaStudyOutcome::default()
            })
        }
        CliFeaStudy::Thermomech => {
            let ref_temp_c = 20.0;
            let fixed_temps = vec![
                FixedTemperatureBc {
                    nodes: fixed_nodes.clone(),
                    temperature_c: ref_temp_c,
                },
                FixedTemperatureBc {
                    nodes: load_nodes.clone(),
                    temperature_c: ref_temp_c + delta_t,
                },
            ];
            let spec = ThermalMechanicalSpec {
                cte_per_k: resolved_mat.cte_per_k,
                ref_temp_c,
            };
            let sol = solve_tet_thermomechanical::<R>(
                mesh,
                mat,
                &spec,
                &fixed_temps,
                &[],
                &[],
                bcs,
                loads,
                &[],
                client,
                dtype,
            )?;
            Ok(FeaStudyOutcome {
                max_displacement_mm: sol.max_displacement_mm,
                max_von_mises_mpa: sol.max_von_mises_mpa,
                equilibrium_residual: sol.equilibrium_residual,
                min_temp_c: Some(sol.min_temp_c),
                max_temp_c: Some(sol.max_temp_c),
                ..FeaStudyOutcome::default()
            })
        }
    }
}

fn build_contact_setup(
    mesh: &TetMesh,
    fixed_nodes: &BTreeSet<usize>,
    fixed_face: &str,
    load_dir: [f64; 3],
) -> (Vec<DirichletBc>, ContactPlane) {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for &p in &mesh.nodes {
        for d in 0..3 {
            bmin[d] = bmin[d].min(p[d]);
            bmax[d] = bmax[d].max(p[d]);
        }
    }
    let (axis_idx, inward_normal, origin_mm) = match fixed_face {
        "x_min" => (0usize, [1.0, 0.0, 0.0], [bmin[0], 0.0, 0.0]),
        "x_max" => (0usize, [-1.0, 0.0, 0.0], [bmax[0], 0.0, 0.0]),
        "y_min" => (1usize, [0.0, 1.0, 0.0], [0.0, bmin[1], 0.0]),
        "y_max" => (1usize, [0.0, -1.0, 0.0], [0.0, bmax[1], 0.0]),
        "z_max" => (2usize, [0.0, 0.0, -1.0], [0.0, 0.0, bmax[2]]),
        _ => (2usize, [0.0, 0.0, 1.0], [0.0, 0.0, bmin[2]]),
    };
    let dot = load_dir[0] * inward_normal[0]
        + load_dir[1] * inward_normal[1]
        + load_dir[2] * inward_normal[2];
    let penalty_stiffness_n_per_mm = 1.0e5;
    if dot < -0.5 {
        let mut fix_xyz = [true, true, true];
        fix_xyz[axis_idx] = false;
        let bcs = vec![DirichletBc {
            nodes: fixed_nodes.clone(),
            fix_xyz,
            prescribed_mm: [0.0, 0.0, 0.0],
        }];
        let plane = ContactPlane {
            origin_mm,
            normal: inward_normal,
            penalty_stiffness_n_per_mm,
        };
        (bcs, plane)
    } else {
        let bcs = vec![DirichletBc {
            nodes: fixed_nodes.clone(),
            fix_xyz: [true, true, true],
            prescribed_mm: [0.0, 0.0, 0.0],
        }];
        let plane_normal = [-load_dir[0], -load_dir[1], -load_dir[2]];
        let plane_origin = [
            if load_dir[0] > 0.5 { bmax[0] } else { bmin[0] },
            if load_dir[1] > 0.5 { bmax[1] } else { bmin[1] },
            if load_dir[2] > 0.5 { bmax[2] } else { bmin[2] },
        ];
        let plane = ContactPlane {
            origin_mm: plane_origin,
            normal: plane_normal,
            penalty_stiffness_n_per_mm,
        };
        (bcs, plane)
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_fea_study_on_backend(
    backend: CliBackend,
    study: CliFeaStudy,
    preconditioner: SparsePreconditioner,
    mesh: &TetMesh,
    resolved_mat: &ResolvedFeaMaterial,
    delta_t: f64,
    load_n: f64,
    bbox_spans_mm: [f64; 3],
    bcs: &[DirichletBc],
    fixed_nodes: &BTreeSet<usize>,
    load_nodes: &BTreeSet<usize>,
    fixed_face: &str,
    load_dir: [f64; 3],
    loads: &[NodalLoad],
) -> Result<FeaStudyOutcome, CliError> {
    match backend {
        CliBackend::Cpu => {
            let device = CpuDevice::new();
            let client = CpuRuntime::default_client(&device);
            solve_fea_study_with_runtime::<CpuRuntime>(
                study,
                preconditioner,
                mesh,
                resolved_mat,
                delta_t,
                load_n,
                bbox_spans_mm,
                bcs,
                fixed_nodes,
                load_nodes,
                fixed_face,
                load_dir,
                loads,
                &client,
                DType::F64,
            )
        }
        CliBackend::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                use numr::runtime::wgpu::{WgpuDevice, WgpuRuntime};
                let device = WgpuDevice::new(0);
                let client = WgpuRuntime::default_client(&device);
                solve_fea_study_with_runtime::<WgpuRuntime>(
                    study,
                    preconditioner,
                    mesh,
                    resolved_mat,
                    delta_t,
                    load_n,
                    bbox_spans_mm,
                    bcs,
                    fixed_nodes,
                    load_nodes,
                    fixed_face,
                    load_dir,
                    loads,
                    &client,
                    DType::F32,
                )
            }
            #[cfg(not(feature = "wgpu"))]
            {
                let _ = (
                    study,
                    preconditioner,
                    mesh,
                    resolved_mat,
                    delta_t,
                    load_n,
                    bbox_spans_mm,
                    bcs,
                    fixed_nodes,
                    load_nodes,
                    fixed_face,
                    load_dir,
                    loads,
                );
                Err(CliError::InvalidArgs(
                    "backend `wgpu` is not enabled in this build; rebuild with `--features wgpu` or use `--backend cpu`"
                        .to_string(),
                ))
            }
        }
        CliBackend::Cuda => {
            #[cfg(feature = "cuda")]
            {
                use numr::runtime::cuda::{CudaDevice, CudaRuntime};
                let device = CudaDevice::new(0);
                let client = CudaRuntime::default_client(&device);
                solve_fea_study_with_runtime::<CudaRuntime>(
                    study,
                    preconditioner,
                    mesh,
                    resolved_mat,
                    delta_t,
                    load_n,
                    bbox_spans_mm,
                    bcs,
                    fixed_nodes,
                    load_nodes,
                    fixed_face,
                    load_dir,
                    loads,
                    &client,
                    DType::F64,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (
                    study,
                    preconditioner,
                    mesh,
                    resolved_mat,
                    delta_t,
                    load_n,
                    bbox_spans_mm,
                    bcs,
                    fixed_nodes,
                    load_nodes,
                    fixed_face,
                    load_dir,
                    loads,
                );
                Err(CliError::InvalidArgs(
                    "backend `cuda` is not enabled in this build; rebuild with `--features cuda` or use `--backend cpu`"
                        .to_string(),
                ))
            }
        }
    }
}

fn dfm_kind_str(kind: DfmFindingKind) -> &'static str {
    match kind {
        DfmFindingKind::SmallInternalRadius => "small_internal_radius",
        DfmFindingKind::DeepPocketLd => "deep_pocket_ld",
        DfmFindingKind::ThinWall => "thin_wall",
        DfmFindingKind::InsufficientDraft => "insufficient_draft",
        DfmFindingKind::UndercutToolAccess => "undercut_tool_access",
    }
}

fn format_scale_label(scale: f64) -> String {
    if (scale - 1.0).abs() < 1e-9 {
        "1:1".to_string()
    } else if scale > 1.0 {
        format!("{scale:.2}:1")
    } else {
        format!("1:{:.2}", scale.recip())
    }
}

type BoundarySelection = (
    &'static str,
    &'static str,
    BTreeSet<usize>,
    BTreeSet<usize>,
    [f64; 3],
);

fn select_nodes_on_axis_plane(
    nodes: &[[f64; 3]],
    bmin: [f64; 3],
    bmax: [f64; 3],
    axis: CliBoundaryAxis,
) -> BTreeSet<usize> {
    let d = axis.axis_index();
    let span = (bmax[d] - bmin[d]).abs();
    let tol = (span * 1e-4).max(1e-4);
    let target = if axis.is_max() { bmax[d] } else { bmin[d] };
    let mut selected = BTreeSet::new();
    for (idx, p) in nodes.iter().enumerate() {
        if (p[d] - target).abs() <= tol {
            selected.insert(idx);
        }
    }
    selected
}

fn select_boundary_node_sets(
    nodes: &[[f64; 3]],
    fix_axis: Option<CliBoundaryAxis>,
    load_axis: Option<CliBoundaryAxis>,
    load_dir_flag: Option<CliLoadDir>,
) -> Result<BoundarySelection, CliError> {
    if nodes.is_empty() {
        return Err(CliError::CheckFailed(
            "generated tetrahedral mesh contains zero nodes".to_string(),
        ));
    }

    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for &p in nodes {
        for d in 0..3 {
            bmin[d] = bmin[d].min(p[d]);
            bmax[d] = bmax[d].max(p[d]);
        }
    }

    if fix_axis.is_some() || load_axis.is_some() {
        let resolved_fix = fix_axis
            .or_else(|| load_axis.map(CliBoundaryAxis::opposite))
            .unwrap_or(CliBoundaryAxis::ZMin);
        let resolved_load = load_axis.unwrap_or_else(|| resolved_fix.opposite());
        if resolved_fix == resolved_load {
            return Err(CliError::InvalidArgs(format!(
                "fix-axis and load-axis must be distinct, got `{}` for both",
                resolved_fix.set_name()
            )));
        }
        let fixed_nodes = select_nodes_on_axis_plane(nodes, bmin, bmax, resolved_fix);
        let load_nodes = select_nodes_on_axis_plane(nodes, bmin, bmax, resolved_load);
        if fixed_nodes.len() < 3 {
            return Err(CliError::CheckFailed(format!(
                "boundary plane `{}` has fewer than 3 nodes ({})",
                resolved_fix.set_name(),
                fixed_nodes.len()
            )));
        }
        if load_nodes.is_empty() {
            return Err(CliError::CheckFailed(format!(
                "boundary plane `{}` matched zero nodes",
                resolved_load.set_name()
            )));
        }
        if !fixed_nodes.is_disjoint(&load_nodes) {
            return Err(CliError::InvalidArgs(format!(
                "boundary planes `{}` and `{}` share nodes; choose disjoint faces",
                resolved_fix.set_name(),
                resolved_load.set_name()
            )));
        }
        let dir = load_dir_flag
            .map(CliLoadDir::unit_vector)
            .unwrap_or_else(|| resolved_load.default_inward_load_dir());
        return Ok((
            resolved_fix.set_name(),
            resolved_load.set_name(),
            fixed_nodes,
            load_nodes,
            dir,
        ));
    }

    let z_min = select_nodes_on_axis_plane(nodes, bmin, bmax, CliBoundaryAxis::ZMin);
    let z_max = select_nodes_on_axis_plane(nodes, bmin, bmax, CliBoundaryAxis::ZMax);
    if z_min.len() >= 3 && !z_max.is_empty() && z_min.is_disjoint(&z_max) {
        let dir = load_dir_flag
            .map(CliLoadDir::unit_vector)
            .unwrap_or([0.0, 0.0, -1.0]);
        return Ok(("z_min", "z_max", z_min, z_max, dir));
    }

    let x_min = select_nodes_on_axis_plane(nodes, bmin, bmax, CliBoundaryAxis::XMin);
    let x_max = select_nodes_on_axis_plane(nodes, bmin, bmax, CliBoundaryAxis::XMax);
    if x_min.len() >= 3 && !x_max.is_empty() && x_min.is_disjoint(&x_max) {
        let dir = load_dir_flag
            .map(CliLoadDir::unit_vector)
            .unwrap_or([-1.0, 0.0, 0.0]);
        return Ok(("x_min", "x_max", x_min, x_max, dir));
    }

    Err(CliError::CheckFailed(
        "could not identify disjoint minimum-Z/maximum-Z or minimum-X/maximum-X boundary node sets"
            .to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Cursor;
    use std::path::PathBuf;

    use clap::Parser;

    use super::*;
    use crate::commands::{Cli, CliUnit, cmd_new, dispatch};

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> Result<TempDirGuard, CliError> {
        let dir =
            std::env::temp_dir().join(format!("calibr_cli_eng_{}_{}", tag, std::process::id()));
        fs::create_dir_all(&dir).map_err(|source| CliError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        Ok(TempDirGuard(dir))
    }

    #[test]
    fn cli_draw_exports_svg_dxf_and_pdfa2b() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("draw")?;
        let part_path = guard.0.join("bracket.calibr");
        let svg_path = guard.0.join("bracket.svg");
        let dxf_path = guard.0.join("bracket.dxf");
        let pdf_path = guard.0.join("bracket.pdf");

        cmd_new(&part_path, CliUnit::Mm, "Mounting Bracket")?;

        let svg_cli = Cli::try_parse_from([
            "calibr",
            "draw",
            &part_path.display().to_string(),
            "--output",
            &svg_path.display().to_string(),
            "--standard",
            "iso",
            "--scale",
            "1.0",
            "--title",
            "MOUNTING BRACKET",
            "--json",
        ])?;
        let svg_json = dispatch(svg_cli)?;
        let parsed_svg: serde_json::Value = serde_json::from_str(&svg_json)?;
        assert_eq!(parsed_svg["format"], serde_json::json!("svg"));
        assert_eq!(parsed_svg["standard"], serde_json::json!("iso"));
        assert_eq!(parsed_svg["title"], serde_json::json!("MOUNTING BRACKET"));
        assert_eq!(parsed_svg["views"].as_array().map(Vec::len), Some(4));
        assert!(parsed_svg["total_curves"].as_u64().unwrap_or(0) > 0);
        let svg_text = fs::read_to_string(&svg_path)?;
        assert!(svg_text.contains("<svg "));
        assert!(svg_text.contains("VISIBLE"));

        let dxf_cli = Cli::try_parse_from([
            "calibr",
            "draw",
            &part_path.display().to_string(),
            "--output",
            &dxf_path.display().to_string(),
            "--standard",
            "asme",
            "--json",
        ])?;
        let dxf_json = dispatch(dxf_cli)?;
        let parsed_dxf: serde_json::Value = serde_json::from_str(&dxf_json)?;
        assert_eq!(parsed_dxf["format"], serde_json::json!("dxf"));
        assert_eq!(parsed_dxf["standard"], serde_json::json!("asme"));
        let dxf_text = fs::read_to_string(&dxf_path)?;
        assert!(dxf_text.contains("AC1015"));
        assert!(dxf_text.contains("ENTITIES"));

        let pdf_cli = Cli::try_parse_from([
            "calibr",
            "draw",
            &part_path.display().to_string(),
            "--output",
            &pdf_path.display().to_string(),
            "--json",
        ])?;
        let pdf_json = dispatch(pdf_cli)?;
        let parsed_pdf: serde_json::Value = serde_json::from_str(&pdf_json)?;
        assert_eq!(parsed_pdf["format"], serde_json::json!("pdf"));
        let pdf_bytes = fs::read(&pdf_path)?;
        assert!(pdf_bytes.starts_with(b"%PDF-1.7"));
        assert!(pdf_bytes.len() > 256);
        Ok(())
    }

    #[test]
    fn cli_dfm_reports_json_diagnostics() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("dfm")?;
        let part_path = guard.0.join("block.calibr");
        cmd_new(&part_path, CliUnit::Mm, "Mounting Block")?;

        let dfm_cli = Cli::try_parse_from([
            "calibr",
            "dfm",
            &part_path.display().to_string(),
            "--min-wall",
            "1.5",
            "--min-draft-deg",
            "0.0",
            "--max-aspect",
            "4.0",
            "--json",
        ])?;
        let dfm_json = dispatch(dfm_cli)?;
        let parsed: serde_json::Value = serde_json::from_str(&dfm_json)?;
        assert!(parsed["total_faces_checked"].as_u64().unwrap_or(0) > 0);
        assert_eq!(parsed["bodies"].as_array().map(Vec::len), Some(1));
        assert!(parsed["passed"].is_boolean());
        assert!(parsed["counts_by_kind"].is_object());
        Ok(())
    }

    #[test]
    fn cli_fea_solves_tet10_and_exports_msh_and_inp() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("fea")?;
        let part_path = guard.0.join("block_fea.calibr");
        let msh_path = guard.0.join("block_fea.msh");
        let inp_path = guard.0.join("block_fea.inp");

        // Use a clean parametric block so meshing and Tet10 solve run quickly in CI.
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "active_config 1\n",
            "param width = 40 mm\n",
            "param depth = 20 mm\n",
            "param height = 10 mm\n",
            "body 1 \"Test Block\"\n",
            "feature 1 box \"Base Block\" body=1 {\n",
            "    width = width\n",
            "    depth = depth\n",
            "    height = height\n",
            "}\n",
            "config 1 \"Default\" {\n",
            "}\n",
        );
        fs::write(&part_path, src)?;

        let fea_cli = Cli::try_parse_from([
            "calibr",
            "fea",
            &part_path.display().to_string(),
            "--material",
            "aluminum",
            "--load-n",
            "500.0",
            "--max-edge-mm",
            "15.0",
            "--export-msh",
            &msh_path.display().to_string(),
            "--export-inp",
            &inp_path.display().to_string(),
            "--json",
        ])?;
        let fea_json = dispatch(fea_cli)?;
        let parsed: serde_json::Value = serde_json::from_str(&fea_json)?;
        assert_eq!(parsed["material"], serde_json::json!("aluminum"));
        assert_eq!(parsed["element_order"], serde_json::json!("tet10"));
        assert!(parsed["node_count"].as_u64().unwrap_or(0) >= 10);
        assert!(parsed["element_count"].as_u64().unwrap_or(0) >= 1);
        let max_disp = parsed["max_displacement_mm"]
            .as_f64()
            .ok_or("missing max_displacement_mm")?;
        let max_vm = parsed["max_von_mises_mpa"]
            .as_f64()
            .ok_or("missing max_von_mises_mpa")?;
        let fos = parsed["factor_of_safety"]
            .as_f64()
            .ok_or("missing factor_of_safety")?;
        let res = parsed["equilibrium_residual"]
            .as_f64()
            .ok_or("missing equilibrium_residual")?;
        assert!(max_disp > 0.0 && max_disp.is_finite());
        assert!(max_vm > 0.0 && max_vm.is_finite());
        assert!(fos > 0.0 && fos.is_finite());
        assert!(res < 1e-5);

        let msh_text = fs::read_to_string(&msh_path)?;
        assert!(msh_text.contains("$MeshFormat"));
        assert!(msh_text.contains("4.1 0 8"));
        assert!(msh_text.contains("$Elements"));

        let inp_text = fs::read_to_string(&inp_path)?;
        assert!(inp_text.contains("*NODE"));
        assert!(inp_text.contains("C3D10"));
        assert!(inp_text.contains("*BOUNDARY"));
        Ok(())
    }

    #[test]
    fn cli_mcp_call_initialize_list_and_tool_call() -> Result<(), Box<dyn std::error::Error>> {
        let init_cli = Cli::try_parse_from([
            "calibr",
            "mcp",
            "--call",
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        ])?;
        let init_out = dispatch(init_cli)?;
        let init_val: serde_json::Value = serde_json::from_str(&init_out)?;
        assert_eq!(init_val["jsonrpc"], serde_json::json!("2.0"));
        assert_eq!(init_val["id"], serde_json::json!(1));
        assert_eq!(
            init_val["result"]["serverInfo"]["name"],
            serde_json::json!("calibr-mcp")
        );

        let list_cli = Cli::try_parse_from([
            "calibr",
            "mcp",
            "--call",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
        ])?;
        let list_out = dispatch(list_cli)?;
        let list_val: serde_json::Value = serde_json::from_str(&list_out)?;
        let tools = list_val["result"]["tools"]
            .as_array()
            .ok_or("missing tools array")?;
        assert!(tools.len() >= 5);

        let call_cli = Cli::try_parse_from([
            "calibr",
            "mcp",
            "--call",
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"compute_mass","arguments":{}}}"#,
        ])?;
        let call_out = dispatch(call_cli)?;
        let call_val: serde_json::Value = serde_json::from_str(&call_out)?;
        assert_eq!(call_val["result"]["isError"], serde_json::json!(false));
        let vol = call_val["result"]["structuredContent"]["combined_mass"]["volume_mm3"]
            .as_f64()
            .ok_or("missing combined_mass.volume_mm3")?;
        assert!((vol - 80.0 * 40.0 * 12.0).abs() < 1e-4);

        // Verify newline-delimited stdio loop handles multiple requests until EOF.
        let doc = CstDocument::parse(DEFAULT_MCP_DOCUMENT)?;
        let mut server = McpServer::with_default_config(doc);
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"initialize\",\"params\":{}}\n",
            "\n",
            "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{\"name\":\"inspect_document\",\"arguments\":{}}}\n",
        );
        let mut out_buf = Vec::new();
        run_mcp_stdio(&mut server, Cursor::new(input.as_bytes()), &mut out_buf)?;
        let out_str = String::from_utf8(out_buf)?;
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(lines.len(), 2);
        let r1: serde_json::Value = serde_json::from_str(lines[0])?;
        let r2: serde_json::Value = serde_json::from_str(lines[1])?;
        assert_eq!(r1["id"], serde_json::json!(10));
        assert_eq!(r2["id"], serde_json::json!(11));
        assert_eq!(r2["result"]["isError"], serde_json::json!(false));
        Ok(())
    }

    #[test]
    fn cli_fea_flexible_bc_and_backend_validation() -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("fea_bc")?;
        let part_path = guard.0.join("cantilever.calibr");
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "active_config 1\n",
            "param width = 60 mm\n",
            "param depth = 12 mm\n",
            "param height = 10 mm\n",
            "body 1 \"Cantilever\"\n",
            "feature 1 box \"Beam\" body=1 {\n",
            "    width = width\n",
            "    depth = depth\n",
            "    height = height\n",
            "}\n",
            "config 1 \"Default\" {\n",
            "}\n",
        );
        fs::write(&part_path, src)?;

        let fea_cli = Cli::try_parse_from([
            "calibr",
            "fea",
            &part_path.display().to_string(),
            "--material",
            "steel",
            "--load-n",
            "100.0",
            "--max-edge-mm",
            "15.0",
            "--backend",
            "cpu",
            "--fix-axis",
            "x-min",
            "--load-axis",
            "x-max",
            "--load-dir",
            "-z",
            "--json",
        ])?;
        let fea_json = dispatch(fea_cli)?;
        let parsed: serde_json::Value = serde_json::from_str(&fea_json)?;
        assert_eq!(parsed["backend"], serde_json::json!("cpu"));
        assert_eq!(parsed["fixed_face"], serde_json::json!("x_min"));
        assert_eq!(parsed["loaded_face"], serde_json::json!("x_max"));
        let max_disp = parsed["max_displacement_mm"]
            .as_f64()
            .ok_or("missing max_displacement_mm")?;
        let res = parsed["equilibrium_residual"]
            .as_f64()
            .ok_or("missing equilibrium_residual")?;
        assert!(max_disp > 0.0 && max_disp.is_finite());
        assert!(res < 1e-5);

        // Verify disabled GPU backends return actionable errors on both `fea` and `dfm`.
        #[cfg(not(feature = "wgpu"))]
        {
            let wgpu_fea = Cli::try_parse_from([
                "calibr",
                "fea",
                &part_path.display().to_string(),
                "--backend",
                "wgpu",
            ])?;
            let err = dispatch(wgpu_fea).err().ok_or("expected wgpu fea error")?;
            assert!(err.to_string().contains("--features wgpu"));

            let wgpu_dfm = Cli::try_parse_from([
                "calibr",
                "dfm",
                &part_path.display().to_string(),
                "--backend",
                "wgpu",
            ])?;
            let err_dfm = dispatch(wgpu_dfm).err().ok_or("expected wgpu dfm error")?;
            assert!(err_dfm.to_string().contains("--features wgpu"));
        }

        #[cfg(not(feature = "cuda"))]
        {
            let cuda_fea = Cli::try_parse_from([
                "calibr",
                "fea",
                &part_path.display().to_string(),
                "--backend",
                "cuda",
            ])?;
            let err = dispatch(cuda_fea).err().ok_or("expected cuda fea error")?;
            assert!(err.to_string().contains("--features cuda"));
        }

        Ok(())
    }

    #[test]
    fn cli_fea_supports_all_studies_and_preconditioners() -> Result<(), Box<dyn std::error::Error>>
    {
        let guard = make_temp_dir("fea_studies")?;
        let part_path = guard.0.join("study_block.calibr");
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "active_config 1\n",
            "param width = 20 mm\n",
            "param depth = 20 mm\n",
            "param height = 10 mm\n",
            "body 1 \"Study Block\"\n",
            "feature 1 box \"Base\" body=1 {\n",
            "    width = width\n",
            "    depth = depth\n",
            "    height = height\n",
            "}\n",
            "config 1 \"Default\" {\n",
            "}\n",
        );
        fs::write(&part_path, src)?;

        for precond in ["jacobi", "chebyshev", "amg"] {
            let cli = Cli::try_parse_from([
                "calibr",
                "fea",
                &part_path.display().to_string(),
                "--study",
                "static",
                "--preconditioner",
                precond,
                "--max-edge-mm",
                "15.0",
                "--json",
            ])?;
            let out = dispatch(cli)?;
            let val: serde_json::Value = serde_json::from_str(&out)?;
            assert_eq!(val["study"], serde_json::json!("static"));
            assert_eq!(val["preconditioner"], serde_json::json!(precond));
            assert!(val["max_displacement_mm"].as_f64().unwrap_or(0.0) > 0.0);
        }

        let modal_cli = Cli::try_parse_from([
            "calibr",
            "fea",
            &part_path.display().to_string(),
            "--study",
            "modal",
            "--max-edge-mm",
            "15.0",
            "--json",
        ])?;
        let modal_val: serde_json::Value = serde_json::from_str(&dispatch(modal_cli)?)?;
        assert_eq!(modal_val["study"], serde_json::json!("modal"));
        let freqs = modal_val["modal_frequencies_hz"]
            .as_array()
            .ok_or("missing modal_frequencies_hz")?;
        assert!(!freqs.is_empty());
        assert!(freqs[0].as_f64().unwrap_or(0.0) > 0.0);

        let thermal_cli = Cli::try_parse_from([
            "calibr",
            "fea",
            &part_path.display().to_string(),
            "--study",
            "thermal",
            "--max-edge-mm",
            "15.0",
            "--json",
        ])?;
        let thermal_val: serde_json::Value = serde_json::from_str(&dispatch(thermal_cli)?)?;
        assert_eq!(thermal_val["study"], serde_json::json!("thermal"));
        assert!((thermal_val["min_temp_c"].as_f64().unwrap_or(0.0) - 20.0).abs() < 1e-6);
        assert!((thermal_val["max_temp_c"].as_f64().unwrap_or(0.0) - 100.0).abs() < 1e-6);

        let ep_cli = Cli::try_parse_from([
            "calibr",
            "fea",
            &part_path.display().to_string(),
            "--study",
            "elastoplastic",
            "--preconditioner",
            "jacobi",
            "--max-edge-mm",
            "15.0",
            "--json",
        ])?;
        let ep_val: serde_json::Value = serde_json::from_str(&dispatch(ep_cli)?)?;
        assert_eq!(ep_val["study"], serde_json::json!("elastoplastic"));
        assert_eq!(ep_val["converged"], serde_json::json!(true));
        assert!(ep_val["max_displacement_mm"].as_f64().unwrap_or(0.0) > 0.0);

        let contact_cli = Cli::try_parse_from([
            "calibr",
            "fea",
            &part_path.display().to_string(),
            "--study",
            "contact",
            "--preconditioner",
            "jacobi",
            "--max-edge-mm",
            "15.0",
            "--json",
        ])?;
        let contact_val: serde_json::Value = serde_json::from_str(&dispatch(contact_cli)?)?;
        assert_eq!(contact_val["study"], serde_json::json!("contact"));
        assert_eq!(contact_val["converged"], serde_json::json!(true));
        assert!(contact_val["active_contact_nodes"].as_u64().unwrap_or(0) > 0);
        assert!(
            contact_val["total_contact_reaction_n"]
                .as_f64()
                .unwrap_or(0.0)
                > 0.0
        );

        Ok(())
    }

    #[test]
    fn cli_fea_matlr_orthotropic_and_thermomech_studies_pass()
    -> Result<(), Box<dyn std::error::Error>> {
        let guard = make_temp_dir("fea_matlr")?;
        let part_path = guard.0.join("matlr_block.calibr");
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "active_config 1\n",
            "param width = 20 mm\n",
            "param depth = 20 mm\n",
            "param height = 10 mm\n",
            "body 1 \"Matlr Block\"\n",
            "feature 1 box \"Base\" body=1 {\n",
            "    width = width\n",
            "    depth = depth\n",
            "    height = height\n",
            "}\n",
            "config 1 \"Default\" {\n",
            "}\n",
        );
        fs::write(&part_path, src)?;

        // 1. matlr preset lookup (al_6061_t6) in static study
        let al_cli = Cli::try_parse_from([
            "calibr",
            "fea",
            &part_path.display().to_string(),
            "--study",
            "static",
            "--material",
            "al_6061_t6",
            "--max-edge-mm",
            "15.0",
            "--json",
        ])?;
        let al_val: serde_json::Value = serde_json::from_str(&dispatch(al_cli)?)?;
        assert_eq!(al_val["material"], serde_json::json!("al_6061_t6"));
        assert!(al_val["max_displacement_mm"].as_f64().unwrap_or(0.0) > 0.0);

        // 2. Orthotropic study with 3D-printed filament preset (pla_fdm) and build axis
        let ortho_cli = Cli::try_parse_from([
            "calibr",
            "fea",
            &part_path.display().to_string(),
            "--study",
            "orthotropic",
            "--material",
            "pla_fdm",
            "--build-axis",
            "x",
            "--load-n",
            "200.0",
            "--max-edge-mm",
            "15.0",
            "--json",
        ])?;
        let ortho_val: serde_json::Value = serde_json::from_str(&dispatch(ortho_cli)?)?;
        assert_eq!(ortho_val["study"], serde_json::json!("orthotropic"));
        assert_eq!(ortho_val["material"], serde_json::json!("pla_fdm"));
        assert!(ortho_val["max_displacement_mm"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(ortho_val["max_tsai_wu_index"].as_f64().unwrap_or(0.0) > 0.0);

        // 3. Coupled thermo-mechanical study with steel_1045 and --delta-t
        let tm_cli = Cli::try_parse_from([
            "calibr",
            "fea",
            &part_path.display().to_string(),
            "--study",
            "thermomech",
            "--material",
            "steel_1045",
            "--delta-t",
            "80.0",
            "--load-n",
            "100.0",
            "--max-edge-mm",
            "15.0",
            "--json",
        ])?;
        let tm_val: serde_json::Value = serde_json::from_str(&dispatch(tm_cli)?)?;
        assert_eq!(tm_val["study"], serde_json::json!("thermomech"));
        assert_eq!(tm_val["material"], serde_json::json!("steel_1045"));
        assert!((tm_val["min_temp_c"].as_f64().unwrap_or(0.0) - 20.0).abs() < 1e-6);
        assert!((tm_val["max_temp_c"].as_f64().unwrap_or(0.0) - 100.0).abs() < 1e-6);
        assert!(tm_val["max_displacement_mm"].as_f64().unwrap_or(0.0) > 0.0);

        // 4. Hyperelastic study with elastomer preset (silicone_60a)
        let hyper_cli = Cli::try_parse_from([
            "calibr",
            "fea",
            &part_path.display().to_string(),
            "--study",
            "hyperelastic",
            "--material",
            "silicone_60a",
            "--load-n",
            "50.0",
            "--max-edge-mm",
            "15.0",
            "--json",
        ])?;
        let hyper_val: serde_json::Value = serde_json::from_str(&dispatch(hyper_cli)?)?;
        assert_eq!(hyper_val["study"], serde_json::json!("hyperelastic"));
        assert_eq!(hyper_val["material"], serde_json::json!("silicone_60a"));
        assert!(hyper_val["strain_energy_mpa"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(hyper_val["hyperelastic_jacobian"].as_f64().unwrap_or(0.0) > 0.0);

        // 5. AXP host & loopback router wiring
        let (_host, _router) = build_axp_host_and_router(Some(&part_path), "test-bootstrap-token")?;
        let axp_cli = Cli::try_parse_from([
            "calibr",
            "axp",
            "--file",
            &part_path.display().to_string(),
            "--bind",
            "127.0.0.1:7777",
            "--token",
            "test-bootstrap-token",
        ])?;
        assert!(matches!(
            axp_cli.command,
            crate::commands::Command::Axp { .. }
        ));

        Ok(())
    }
}
