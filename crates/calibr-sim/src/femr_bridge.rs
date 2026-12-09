//! Conversions between Calibr's engineering units (`mm`, `MPa`, `N`, `degC`) and the SI `femr`
//! tetrahedral FEA kernel (`m`, `Pa`, `N`, `K`): meshes, materials, supports, loads, solver
//! settings, cancellation, errors, and results.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use femr::FemrError;
use femr::core::{
    FixedTemperature, SolidMaterial, SolidNodalLoad, SolidSupport,
    SurfaceHeatFlux as FemrSurfaceHeatFlux, SurfaceTraction as FemrSurfaceTraction, TetElements,
    TetMesh as FemrTetMesh,
};
use femr::solver::{
    SolveOptions, SparseCsrMatrix, SparsePreconditioner as FemrSparsePreconditioner,
    TetModalSolution, TetStaticConfig, TetStaticSolution, TetStructuralProblem, TetThermalSolution,
};
use numr::dtype::DType;
use numr::runtime::Runtime;

use crate::error::{CsrMatrix, SimError, check_cancelled, check_float_dtype};
use crate::fea::{
    DirichletBc, FixedTemperatureBc, IsotropicMaterial, ModalFeaResult, NodalLoad,
    SparsePreconditioner, StaticFeaResult, StaticSolverConfig, SurfaceHeatFlux, SurfaceTraction,
    ThermalFeaResult, check_geometric_rigid_body_modes,
};
use crate::mesher::{ElementOrder, TetMesh};

/// Millimeters to meters.
pub(crate) const MM_TO_M: f64 = 1e-3;
/// Meters to millimeters.
pub(crate) const M_TO_MM: f64 = 1e3;
/// Megapascals (`N/mm^2`) to pascals (`N/m^2`).
pub(crate) const MPA_TO_PA: f64 = 1e6;
/// Pascals (`N/m^2`) to megapascals (`N/mm^2`).
const PA_TO_MPA: f64 = 1e-6;
/// Stiffness `N/m` to `N/mm`.
const N_PER_M_TO_N_PER_MM: f64 = 1e-3;
/// Offset from degrees Celsius to kelvin.
const CELSIUS_TO_KELVIN: f64 = 273.15;
/// Kilograms per tonne; Calibr's millimeter system measures mass in tonnes (`N*s^2/mm`).
const KG_PER_TONNE: f64 = 1e3;

/// Maps a `femr` error onto the matching [`SimError`] variant.
pub(crate) fn sim_error(err: FemrError) -> SimError {
    match err {
        FemrError::InvalidParameter(msg) => SimError::InvalidParameter(msg),
        FemrError::DegenerateGeometry(msg) => SimError::MeshQuality(msg),
        FemrError::Cancelled => SimError::Cancelled,
        FemrError::SolverFailure(msg) => SimError::Solver(msg),
        other => SimError::Femr(other),
    }
}

/// Converts a point in millimeters to meters.
pub(crate) fn point_m(p_mm: [f64; 3]) -> [f64; 3] {
    p_mm.map(|v| v * MM_TO_M)
}

/// Converts a Calibr mesh (millimeters) to a `femr` mesh (meters).
///
/// Rejects empty meshes, element arity that does not match the order, out-of-range node indices,
/// and non-finite coordinates with [`SimError::MeshQuality`]. Element quality is checked by `femr`.
pub(crate) fn femr_mesh(mesh: &TetMesh) -> Result<FemrTetMesh, SimError> {
    if mesh.nodes.is_empty() || mesh.elements.is_empty() {
        return Err(SimError::MeshQuality(
            "mesh contains zero nodes or elements".to_string(),
        ));
    }
    if let Some(ni) = mesh
        .nodes
        .iter()
        .position(|p| !p.iter().all(|v| v.is_finite()))
    {
        return Err(SimError::MeshQuality(format!(
            "node {ni} has non-finite coordinates"
        )));
    }
    let elements = match mesh.order {
        ElementOrder::Tet4 => TetElements::Tet4(element_array::<4>(mesh)?),
        ElementOrder::Tet10Straight | ElementOrder::Tet10Curved => {
            TetElements::Tet10(element_array::<10>(mesh)?)
        }
    };
    Ok(FemrTetMesh {
        nodes: mesh.nodes.iter().map(|&p| point_m(p)).collect(),
        elements,
    })
}

fn element_array<const N: usize>(mesh: &TetMesh) -> Result<Vec<[usize; N]>, SimError> {
    let n_nodes = mesh.nodes.len();
    mesh.elements
        .iter()
        .enumerate()
        .map(|(ei, elem)| {
            <[usize; N]>::try_from(elem.as_slice())
                .ok()
                .filter(|e| e.iter().all(|&n| n < n_nodes))
                .ok_or_else(|| {
                    SimError::MeshQuality(format!(
                        "element {ei} has invalid arity ({} vs {N}) or out-of-range node index",
                        elem.len()
                    ))
                })
        })
        .collect()
}

/// Converts only the nodal coordinates of `mesh` to meters, for `femr` load builders that read
/// node positions and no connectivity.
pub(crate) fn femr_node_cloud(mesh: &TetMesh) -> FemrTetMesh {
    FemrTetMesh {
        nodes: mesh.nodes.iter().map(|&p| point_m(p)).collect(),
        elements: TetElements::Tet4(Vec::new()),
    }
}

/// Converts an isotropic material (`MPa`, `kg/m^3`, `W/(m*K)`) to SI.
pub(crate) fn femr_material(material: &IsotropicMaterial) -> SolidMaterial {
    SolidMaterial {
        elastic_modulus_pa: material.youngs_modulus_mpa * MPA_TO_PA,
        poisson_ratio: material.poisson_ratio,
        density_kg_m3: material.density_kg_m3,
        thermal_conductivity_w_mk: material.thermal_conductivity_w_mk,
    }
}

/// Converts displacement boundary conditions (`mm`) to `femr` supports (`m`).
pub(crate) fn femr_supports(bcs: &[DirichletBc]) -> Vec<SolidSupport> {
    bcs.iter()
        .map(|bc| SolidSupport {
            nodes: bc.nodes.clone(),
            fixed: bc.fix_xyz,
            prescribed_m: point_m(bc.prescribed_mm),
        })
        .collect()
}

/// Converts nodal forces (`N`, unchanged) to `femr` loads.
pub(crate) fn femr_nodal_loads(loads: &[NodalLoad]) -> Vec<SolidNodalLoad> {
    loads
        .iter()
        .map(|l| SolidNodalLoad {
            node: l.node,
            force_n: l.force_n,
        })
        .collect()
}

/// Converts `femr` nodal forces (`N`, unchanged) back to Calibr loads.
pub(crate) fn calibr_nodal_loads(loads: Vec<SolidNodalLoad>) -> Vec<NodalLoad> {
    loads
        .into_iter()
        .map(|l| NodalLoad {
            node: l.node,
            force_n: l.force_n,
        })
        .collect()
}

/// Converts surface tractions (`MPa`) to `femr` tractions (`Pa`).
pub(crate) fn femr_tractions(tractions: &[SurfaceTraction]) -> Vec<FemrSurfaceTraction> {
    tractions
        .iter()
        .map(|t| FemrSurfaceTraction {
            triangles: t.triangles.clone(),
            traction_pa: t.traction_mpa.map(|v| v * MPA_TO_PA),
        })
        .collect()
}

/// Converts prescribed temperatures (`degC`) to `femr` fixed temperatures (`K`).
pub(crate) fn femr_fixed_temperatures(fixed: &[FixedTemperatureBc]) -> Vec<FixedTemperature> {
    fixed
        .iter()
        .map(|bc| FixedTemperature {
            nodes: bc.nodes.clone(),
            temperature_k: bc.temperature_c + CELSIUS_TO_KELVIN,
        })
        .collect()
}

/// Converts surface heat fluxes; both sides use `W/m^2`, so values pass through unchanged.
pub(crate) fn femr_heat_fluxes(fluxes: &[SurfaceHeatFlux]) -> Vec<FemrSurfaceHeatFlux> {
    fluxes
        .iter()
        .map(|q| FemrSurfaceHeatFlux {
            triangles: q.triangles.clone(),
            flux_w_m2: q.flux_w_m2,
        })
        .collect()
}

const fn femr_preconditioner(p: SparsePreconditioner) -> FemrSparsePreconditioner {
    match p {
        SparsePreconditioner::Jacobi => FemrSparsePreconditioner::Jacobi,
        SparsePreconditioner::Ic0 => FemrSparsePreconditioner::Ic0,
        SparsePreconditioner::Chebyshev => FemrSparsePreconditioner::Chebyshev,
        SparsePreconditioner::Amg => FemrSparsePreconditioner::Amg,
    }
}

/// Converts the static solver settings; the cancellation flag goes to [`SolveOptions`].
pub(crate) fn femr_static_config(config: &StaticSolverConfig, dtype: DType) -> TetStaticConfig {
    TetStaticConfig {
        dtype,
        preconditioner: femr_preconditioner(config.preconditioner),
        tolerance: config.tolerance,
        max_iterations: config.max_iterations,
    }
}

/// Builds `femr` solve options sharing the caller's cancellation flag.
pub(crate) fn solve_options(cancel: Option<&Arc<AtomicBool>>) -> SolveOptions {
    SolveOptions {
        cancel: cancel.cloned(),
    }
}

/// Converted inputs of a tetrahedral structural study.
pub(crate) struct FemrStructural {
    mesh: FemrTetMesh,
    material: SolidMaterial,
    supports: Vec<SolidSupport>,
    loads: Vec<SolidNodalLoad>,
    tractions: Vec<FemrSurfaceTraction>,
}

impl FemrStructural {
    /// Checks cancellation, `dtype`, mesh topology, and rigid-body restraint (an under-constrained
    /// model is [`SimError::Solver`]), then converts the study to SI.
    pub(crate) fn prepare<R: Runtime<DType = DType>>(
        mesh: &TetMesh,
        material: &IsotropicMaterial,
        bcs: &[DirichletBc],
        loads: &[NodalLoad],
        tractions: &[SurfaceTraction],
        cancel: Option<&AtomicBool>,
        dtype: DType,
    ) -> Result<Self, SimError> {
        check_cancelled(cancel)?;
        check_float_dtype::<R>(dtype)?;
        let femr_mesh = femr_mesh(mesh)?;
        check_geometric_rigid_body_modes(mesh, bcs)?;
        Ok(Self {
            mesh: femr_mesh,
            material: femr_material(material),
            supports: femr_supports(bcs),
            loads: femr_nodal_loads(loads),
            tractions: femr_tractions(tractions),
        })
    }

    /// Single-material `femr` problem over the converted inputs.
    pub(crate) fn problem(&self) -> TetStructuralProblem<'_> {
        TetStructuralProblem::new(&self.mesh, &self.material, &self.supports)
            .with_loads(&self.loads, &self.tractions)
    }
}

/// Converts a `femr` static solution (`m`, `Pa`, `N`) to millimeters and megapascals.
pub(crate) fn static_result(sol: TetStaticSolution) -> StaticFeaResult {
    let to_mpa = |s: [f64; 6]| s.map(|v| v * PA_TO_MPA);
    StaticFeaResult {
        displacements_mm: sol
            .displacements_m
            .into_iter()
            .map(|d| d.map(|v| v * M_TO_MM))
            .collect(),
        element_von_mises_mpa: sol
            .element_von_mises_pa
            .into_iter()
            .map(|v| v * PA_TO_MPA)
            .collect(),
        nodal_stress_mpa: sol.nodal_stress_pa.into_iter().map(to_mpa).collect(),
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        equilibrium_residual: sol.equilibrium_residual,
        reaction_forces_n: sol.reaction_forces_n,
        total_reaction_n: sol.total_reaction_n,
        total_applied_load_n: sol.total_applied_load_n,
        reaction_balance_residual_n: sol.reaction_balance_residual,
    }
}

/// Converts `femr` modes (displacements in meters, normalized to `phi^T M phi = 1` with `M` in
/// kilograms) to Calibr's modes (displacements in millimeters, `M` in tonnes). The combined length
/// and mass renormalization is one factor of `sqrt(1000)` per shape.
pub(crate) fn modal_result(sol: TetModalSolution) -> ModalFeaResult {
    let scale = KG_PER_TONNE.sqrt();
    ModalFeaResult {
        frequencies_hz: sol.frequencies_hz,
        mode_shapes: sol
            .mode_shapes
            .into_iter()
            .map(|shape| shape.into_iter().map(|d| d.map(|v| v * scale)).collect())
            .collect(),
    }
}

/// Converts a `femr` temperature field (`K`) to degrees Celsius.
pub(crate) fn thermal_result(sol: TetThermalSolution) -> ThermalFeaResult {
    ThermalFeaResult {
        temperatures_c: sol
            .temperatures_k
            .into_iter()
            .map(|t| t - CELSIUS_TO_KELVIN)
            .collect(),
        min_temp_c: sol.min_temperature_k - CELSIUS_TO_KELVIN,
        max_temp_c: sol.max_temperature_k - CELSIUS_TO_KELVIN,
    }
}

/// Converts a `femr` stiffness matrix (`N/m`) to a Calibr CSR matrix (`N/mm`).
pub(crate) fn csr_n_per_mm(k: SparseCsrMatrix) -> CsrMatrix {
    CsrMatrix {
        n_rows: k.nrows,
        n_cols: k.ncols,
        row_ptr: k.row_ptrs,
        col_idx: k.col_indices,
        values: k
            .values
            .into_iter()
            .map(|v| v * N_PER_M_TO_N_PER_MM)
            .collect(),
    }
}
