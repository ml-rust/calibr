//! Conversions between Calibr's engineering units (`mm`, `MPa`, `N`, `degC`) and the SI `femr`
//! tetrahedral FEA kernel (`m`, `Pa`, `N`, `K`): meshes, materials, supports, loads, solver
//! settings, cancellation, errors, and results.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use femr::FemrError;
use femr::core::{
    FixedTemperature, SolidMaterial, SolidNodalLoad, SolidSupport, SurfaceConvection,
    SurfaceHeatFlux as FemrSurfaceHeatFlux, SurfaceTraction as FemrSurfaceTraction, TetElements,
    TetMesh as FemrTetMesh,
};
use femr::material::{
    FatigueSpec as FemrFatigueSpec, J2Plasticity, MaterialError, MaterialOrientation, Matrix6,
    OrthotropicMaterial as FemrOrthotropicMaterial, TsaiWuStrengths,
};
use femr::solver::{
    LineSearch, NewtonConfig, PlaneContactConfig, PlaneContactSolution, RigidContactPlane,
    SolveOptions, SparseCsrMatrix, SparsePreconditioner as FemrSparsePreconditioner,
    StaticLinearSolver, TetElastoplasticSolution, TetModalSolution, TetOrthotropicSolution,
    TetStaticConfig, TetStaticSolution, TetStructuralProblem, TetThermalSolution,
    TetThermoelasticSolution,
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
use crate::nonlinear::{
    ContactPlane, ContactResult, ElastoPlasticResult, NonlinearSolverConfig, PlasticMaterial,
};
use crate::orthotropic::{FatigueSpec, OrthotropicFeaResult, OrthotropicMaterial};
use crate::thermomech::{ConvectionBc, ThermoMechanicalResult};

/// Millimeters to meters.
pub(crate) const MM_TO_M: f64 = 1e-3;
/// Meters to millimeters.
pub(crate) const M_TO_MM: f64 = 1e3;
/// Megapascals (`N/mm^2`) to pascals (`N/m^2`).
pub(crate) const MPA_TO_PA: f64 = 1e6;
/// Pascals (`N/m^2`) to megapascals (`N/mm^2`).
pub(crate) const PA_TO_MPA: f64 = 1e-6;
/// Stiffness `N/m` to `N/mm`.
const N_PER_M_TO_N_PER_MM: f64 = 1e-3;
/// Stiffness `N/mm` to `N/m`.
const N_PER_MM_TO_N_PER_M: f64 = 1e3;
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

/// Maps a `femr` material-point error onto [`SimError`]: invalid or inadmissible inputs become
/// [`SimError::InvalidParameter`], and wrapped kernel errors go through [`sim_error`].
pub(crate) fn material_error(err: MaterialError) -> SimError {
    match err {
        MaterialError::InvalidParameter(msg) => SimError::InvalidParameter(msg),
        MaterialError::Core(inner) => sim_error(inner),
        other => SimError::InvalidParameter(other.to_string()),
    }
}

/// Converts a temperature in degrees Celsius to kelvin.
pub(crate) fn kelvin(t_c: f64) -> f64 {
    t_c + CELSIUS_TO_KELVIN
}

/// Converts displacements in meters to millimeters.
fn displacements_mm(d_m: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
    d_m.into_iter().map(|d| d.map(|v| v * M_TO_MM)).collect()
}

/// Converts scalar stresses in pascals to megapascals.
fn values_mpa(v_pa: Vec<f64>) -> Vec<f64> {
    v_pa.into_iter().map(|v| v * PA_TO_MPA).collect()
}

/// Converts Voigt stresses in pascals to megapascals.
fn stresses_mpa(s_pa: Vec<[f64; 6]>) -> Vec<[f64; 6]> {
    s_pa.into_iter().map(|s| s.map(|v| v * PA_TO_MPA)).collect()
}

/// Converts a 6x6 Voigt stiffness in pascals to megapascals.
pub(crate) fn stiffness_mpa(d_pa: &Matrix6) -> [[f64; 6]; 6] {
    d_pa.map(|row| row.map(|v| v * PA_TO_MPA))
}

/// Converts a Voigt stress `[xx, yy, zz, xy, yz, xz]` in megapascals to pascals.
pub(crate) fn voigt_pa(s_mpa: [f64; 6]) -> [f64; 6] {
    s_mpa.map(|v| v * MPA_TO_PA)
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

/// Collects the element connectivity of `mesh` as fixed-size `N`-node arrays, rejecting any
/// element whose arity differs from `N` or that references a node outside the mesh.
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
            temperature_k: kelvin(bc.temperature_c),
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

/// Converts convective boundaries; film coefficients stay in `W/(m^2*K)`, ambient temperatures
/// go from degrees Celsius to kelvin.
pub(crate) fn femr_convections(convections: &[ConvectionBc]) -> Vec<SurfaceConvection> {
    convections
        .iter()
        .map(|c| SurfaceConvection {
            triangles: c.triangles.clone(),
            film_coefficient_w_m2k: c.h_w_m2k,
            ambient_temperature_k: kelvin(c.t_ambient_c),
        })
        .collect()
}

/// Orthotropic material converted to SI: material-axis elasticity (`Pa`), orientation, and
/// Tsai-Wu strengths (`Pa`).
pub(crate) struct FemrOrthotropic {
    /// Material-axis elastic constants.
    pub(crate) material: FemrOrthotropicMaterial,
    /// Rotation from material to global axes.
    pub(crate) orientation: MaterialOrientation,
    /// Tsai-Wu strengths.
    pub(crate) strengths: TsaiWuStrengths,
}

/// Validates and converts an orthotropic material (`MPa`) to SI. Fails with
/// [`SimError::InvalidParameter`] on non-positive moduli or strengths, a compliance that is not
/// positive definite, or an orientation that is not a proper rotation.
pub(crate) fn femr_orthotropic(m: &OrthotropicMaterial) -> Result<FemrOrthotropic, SimError> {
    let pa = |v: f64| v * MPA_TO_PA;
    let material = FemrOrthotropicMaterial::new(
        [pa(m.ex_mpa), pa(m.ey_mpa), pa(m.ez_mpa)],
        [pa(m.g_xy_mpa), pa(m.g_yz_mpa), pa(m.g_xz_mpa)],
        [m.nu_xy, m.nu_yz, m.nu_xz],
        0.0,
    )
    .map_err(material_error)?;
    let orientation = MaterialOrientation::new(m.orientation_q).map_err(material_error)?;
    let strengths = TsaiWuStrengths {
        xt_pa: pa(m.xt_mpa),
        xc_pa: pa(m.xc_mpa),
        yt_pa: pa(m.yt_mpa),
        yc_pa: pa(m.yc_mpa),
        zt_pa: pa(m.zt_mpa),
        zc_pa: pa(m.zc_mpa),
        s_xy_pa: pa(m.sxy_mpa),
        s_yz_pa: pa(m.syz_mpa),
        s_xz_pa: pa(m.sxz_mpa),
    };
    strengths.validate().map_err(material_error)?;
    Ok(FemrOrthotropic {
        material,
        orientation,
        strengths,
    })
}

/// Converts an S-N and Goodman fatigue specification from `MPa` to `Pa`.
pub(crate) fn femr_fatigue(spec: &FatigueSpec) -> FemrFatigueSpec {
    FemrFatigueSpec {
        ultimate_tensile_pa: spec.ultimate_tensile_mpa * MPA_TO_PA,
        endurance_limit_pa: spec.endurance_limit_mpa * MPA_TO_PA,
        basquin_exponent: spec.basquin_exponent,
        endurance_cycles: spec.endurance_cycles,
        target_cycles: spec.target_cycles,
        stress_ratio_r: spec.stress_ratio_r,
    }
}

/// Converts a J2 plastic material (`MPa`) to a validated `femr` model (`Pa`).
pub(crate) fn femr_j2(material: &PlasticMaterial) -> Result<J2Plasticity, SimError> {
    J2Plasticity::new(
        material.elastic.youngs_modulus_mpa * MPA_TO_PA,
        material.elastic.poisson_ratio,
        material.yield_stress_mpa * MPA_TO_PA,
        material.hardening_modulus_mpa * MPA_TO_PA,
    )
    .map_err(material_error)
}

/// Converts a rigid contact plane (`mm`, `N/mm`) to SI (`m`, `N/m`); the normal is unchanged.
pub(crate) fn femr_contact_plane(plane: &ContactPlane) -> RigidContactPlane {
    RigidContactPlane {
        origin_m: point_m(plane.origin_mm),
        normal: plane.normal,
        penalty_stiffness_n_per_m: plane.penalty_stiffness_n_per_mm * N_PER_MM_TO_N_PER_M,
    }
}

/// Maps Calibr's sparse preconditioner choice onto the `femr` equivalent.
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
        linear_solver: StaticLinearSolver::Preconditioned,
    }
}

/// Converts the nonlinear settings to the `femr` Newton driver configuration (full Newton steps).
/// The residual tolerance is relative and the residual is in newtons on both sides.
pub(crate) fn newton_config(config: &NonlinearSolverConfig, dtype: DType) -> NewtonConfig {
    NewtonConfig {
        load_steps: config.load_steps,
        max_iterations: config.max_newton_iterations,
        tolerance: config.tolerance,
        preconditioner: femr_preconditioner(config.preconditioner),
        line_search: LineSearch::None,
        dtype,
    }
}

/// Converts the nonlinear settings to the single-step plane contact configuration;
/// `load_steps` does not apply.
pub(crate) fn plane_contact_config(
    config: &NonlinearSolverConfig,
    dtype: DType,
) -> PlaneContactConfig {
    PlaneContactConfig {
        max_iterations: config.max_newton_iterations,
        tolerance: config.tolerance,
        preconditioner: femr_preconditioner(config.preconditioner),
        dtype,
    }
}

/// Builds `femr` solve options sharing the caller's cancellation flag.
pub(crate) fn solve_options(cancel: Option<&Arc<AtomicBool>>) -> SolveOptions {
    SolveOptions {
        cancel: cancel.cloned(),
    }
}

/// Converted mesh, supports, and loads of a tetrahedral structural study, for any `femr`
/// material model.
pub(crate) struct FemrBoundary {
    mesh: FemrTetMesh,
    supports: Vec<SolidSupport>,
    loads: Vec<SolidNodalLoad>,
    tractions: Vec<FemrSurfaceTraction>,
}

impl FemrBoundary {
    /// Checks cancellation, `dtype`, and mesh topology, then converts the study to SI without a
    /// rigid-body restraint check (contact planes may carry rigid-body motion).
    pub(crate) fn convert<R: Runtime<DType = DType>>(
        mesh: &TetMesh,
        bcs: &[DirichletBc],
        loads: &[NodalLoad],
        tractions: &[SurfaceTraction],
        cancel: Option<&AtomicBool>,
        dtype: DType,
    ) -> Result<Self, SimError> {
        check_cancelled(cancel)?;
        check_float_dtype::<R>(dtype)?;
        Ok(Self {
            mesh: femr_mesh(mesh)?,
            supports: femr_supports(bcs),
            loads: femr_nodal_loads(loads),
            tractions: femr_tractions(tractions),
        })
    }

    /// As [`Self::convert`], and rejects supports that leave a rigid-body mode free with
    /// [`SimError::Solver`].
    pub(crate) fn prepare<R: Runtime<DType = DType>>(
        mesh: &TetMesh,
        bcs: &[DirichletBc],
        loads: &[NodalLoad],
        tractions: &[SurfaceTraction],
        cancel: Option<&AtomicBool>,
        dtype: DType,
    ) -> Result<Self, SimError> {
        let boundary = Self::convert::<R>(mesh, bcs, loads, tractions, cancel, dtype)?;
        check_geometric_rigid_body_modes(mesh, bcs)?;
        Ok(boundary)
    }

    /// Converted mesh (meters).
    pub(crate) const fn mesh(&self) -> &FemrTetMesh {
        &self.mesh
    }

    /// Single-material `femr` problem with `material` over the converted inputs.
    pub(crate) fn problem<'a, M>(&'a self, material: &'a M) -> TetStructuralProblem<'a, M> {
        TetStructuralProblem::new(&self.mesh, material, &self.supports)
            .with_loads(&self.loads, &self.tractions)
    }
}

/// Converted inputs of an isotropic tetrahedral structural study.
pub(crate) struct FemrStructural {
    boundary: FemrBoundary,
    material: SolidMaterial,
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
        Ok(Self {
            boundary: FemrBoundary::prepare::<R>(mesh, bcs, loads, tractions, cancel, dtype)?,
            material: femr_material(material),
        })
    }

    /// Single-material `femr` problem over the converted inputs.
    pub(crate) fn problem(&self) -> TetStructuralProblem<'_> {
        self.boundary.problem(&self.material)
    }
}

/// Converts a `femr` static solution (`m`, `Pa`, `N`) to millimeters and megapascals.
pub(crate) fn static_result(sol: TetStaticSolution) -> StaticFeaResult {
    StaticFeaResult {
        displacements_mm: displacements_mm(sol.displacements_m),
        element_von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        nodal_stress_mpa: stresses_mpa(sol.nodal_stress_pa),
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

/// Converts a `femr` orthotropic solution (`m`, `Pa`, `N`) to millimeters and megapascals; Tsai-Wu
/// indices and fatigue safety factors are dimensionless.
pub(crate) fn orthotropic_result(sol: TetOrthotropicSolution) -> OrthotropicFeaResult {
    OrthotropicFeaResult {
        displacements_mm: displacements_mm(sol.displacements_m),
        element_von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        element_tsai_wu_index: sol.element_tsai_wu_index.unwrap_or_default(),
        element_fatigue_safety_factor: sol.element_fatigue_safety_factor,
        nodal_stress_mpa: stresses_mpa(sol.nodal_stress_pa),
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        max_tsai_wu_index: sol.max_tsai_wu_index.unwrap_or_default(),
        min_fatigue_safety_factor: sol.min_fatigue_safety_factor,
        equilibrium_residual: sol.equilibrium_residual,
    }
}

/// Combines a `femr` temperature field (`K`) and thermoelastic solution (`m`, `Pa`, `N`) into a
/// thermo-mechanical result in degrees Celsius, millimeters, and megapascals.
pub(crate) fn thermomechanical_result(
    thermal: TetThermalSolution,
    sol: TetThermoelasticSolution,
) -> ThermoMechanicalResult {
    let temps = thermal_result(thermal);
    ThermoMechanicalResult {
        temperatures_c: temps.temperatures_c,
        min_temp_c: temps.min_temp_c,
        max_temp_c: temps.max_temp_c,
        displacements_mm: displacements_mm(sol.displacements_m),
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        element_thermal_strain: sol.element_thermal_strain,
        element_mechanical_stress_mpa: stresses_mpa(sol.element_stress_pa),
        element_von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        nodal_stress_mpa: stresses_mpa(sol.nodal_stress_pa),
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        equilibrium_residual: sol.equilibrium_residual,
    }
}

/// Converts a `femr` J2 elastoplastic solution (`m`, `Pa`, `N`) to millimeters and megapascals.
pub(crate) fn elastoplastic_result(sol: TetElastoplasticSolution) -> ElastoPlasticResult {
    ElastoPlasticResult {
        displacements_mm: displacements_mm(sol.displacements_m),
        von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        equivalent_plastic_strain: sol.element_equivalent_plastic_strain,
        max_equivalent_plastic_strain: sol.max_equivalent_plastic_strain,
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        load_step_residuals: sol.load_step_residuals,
        converged: sol.converged,
    }
}

/// Converts a `femr` plane contact solution (`m`, `Pa`, `N`) to millimeters and megapascals.
pub(crate) fn contact_result(sol: PlaneContactSolution) -> ContactResult {
    ContactResult {
        displacements_mm: displacements_mm(sol.displacements_m),
        von_mises_mpa: values_mpa(sol.element_von_mises_pa),
        max_displacement_mm: sol.max_displacement_m * M_TO_MM,
        max_von_mises_mpa: sol.max_von_mises_pa * PA_TO_MPA,
        active_contact_nodes: sol.active_contact_nodes,
        max_penetration_mm: sol.max_penetration_m * M_TO_MM,
        total_contact_reaction_n: sol.total_contact_reaction_n,
        equilibrium_residual: sol.equilibrium_residual,
        iterations: sol.iterations,
        converged: sol.converged,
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
