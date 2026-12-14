//! Tet4/Tet10 static, modal, thermal, and buckling solvers and the partitioned CG solve.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cadr::brep::BrepModel;
use femr::solver::{
    SolveOptions, SparseCsrMatrix, TetMaterials, TetThermalProblem, assemble_tet_all_load_vector,
    assemble_tet_stiffness_csr, assemble_tet_winkler_stiffness_csr, check_tet_constraints,
    recover_tet_stresses,
};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use super::assembly::von_mises_stress;
use super::bc::{build_global_to_free_map, partition_structural_dofs};
use super::types::{
    BatchStudyResult, BucklingFeaResult, DirichletBc, FixedTemperatureBc, IsotropicMaterial,
    LoadCaseSpec, LoadCombinationKind, LoadCombinationSpec, LoadSpec, ModalFeaResult, NodalLoad,
    StaticFeaResult, StaticSolverConfig, StaticStudyResult, SupportSpec, SurfaceHeatFlux,
    SurfaceTraction, ThermalFeaResult, TieConstraint,
};
use crate::error::{
    CsrMatrix, SimError, add3, check_cancelled, check_float_dtype, cross3, norm3,
    solve_spd_csr_multi_rhs_numr, solve_spd_csr_numr,
};
use crate::femr_bridge::{
    self, FemrBoundary, FemrStructural, FemrStudyInputs, M_TO_MM, MM_TO_M, PA_TO_MPA, sim_error,
};
use crate::mesher::{AnalysisImprintMap, TetMesh};
use crate::thermomech::ConvectionBc;

/// Solves 3D linear static elasticity on a `Tet4` or `Tet10` mesh using `numr::Runtime`
/// with the default [`StaticSolverConfig`] (`SparsePreconditioner::Jacobi`).
pub fn solve_tet_static<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    client: &R::Client,
    dtype: DType,
) -> Result<StaticFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let config = StaticSolverConfig::default();
    solve_tet_static_with_config::<R>(
        mesh, material, bcs, loads, tractions, &config, client, dtype,
    )
}

/// Solves 3D linear static elasticity on a `Tet4` or `Tet10` mesh with the `femr` kernel and
/// `numr` preconditioned conjugate gradient configured by [`StaticSolverConfig`].
///
/// Coordinates and displacements are in millimeters, tractions and stresses in MPa, forces in
/// newtons. Supports that leave a rigid-body mode free return [`SimError::Solver`].
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_static_with_config<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    config: &StaticSolverConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<StaticFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let input = FemrStructural::prepare::<R>(
        mesh,
        material,
        bcs,
        loads,
        tractions,
        config.cancel.as_deref(),
        dtype,
    )?;
    let sol = femr::solver::solve_tet_static::<R>(
        client,
        &input.problem(),
        &femr_bridge::femr_static_config(config, dtype),
        &femr_bridge::solve_options(config.cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::static_result(sol))
}

/// Solves 3D linear static elasticity on a `Tet4` or `Tet10` mesh with per-element isotropic
/// materials (`materials[element_material_ids[e]]`).
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_static_multimaterial<R>(
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: &[usize],
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    config: &StaticSolverConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<StaticFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let boundary =
        FemrBoundary::prepare::<R>(mesh, bcs, loads, tractions, config.cancel.as_deref(), dtype)?;
    let solids = femr_bridge::femr_materials(materials);
    for mat in &solids {
        mat.validate().map_err(sim_error)?;
    }
    let problem = boundary.problem_with_materials(&solids, Some(element_material_ids))?;
    let sol = femr::solver::solve_tet_static::<R>(
        client,
        &problem,
        &femr_bridge::femr_static_config(config, dtype),
        &femr_bridge::solve_options(config.cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::static_result(sol))
}

/// Solves undamped structural natural frequencies (Hz) and mass-normalized mode shapes with the
/// `femr` kernel: dense Cholesky reduction for small systems and shift-invert sparse generalized
/// Lanczos (`numr::IterativeSolvers::sparse_eig_generalized_symmetric`) otherwise.
pub fn solve_tet_modal<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    num_modes: usize,
    client: &R::Client,
    dtype: DType,
) -> Result<ModalFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_tet_modal_with_cancel::<R>(mesh, material, bcs, num_modes, None, client, dtype)
}

/// Solves undamped structural natural frequencies (Hz) and mass-normalized mode shapes with an
/// optional shared cancellation flag. The solver polls the flag at its checkpoints (matrix assembly
/// and eigensolver setup); once another thread sets it, the solve returns [`SimError::Cancelled`].
pub fn solve_tet_modal_with_cancel<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    num_modes: usize,
    cancel: Option<Arc<AtomicBool>>,
    client: &R::Client,
    dtype: DType,
) -> Result<ModalFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let input =
        FemrStructural::prepare::<R>(mesh, material, bcs, &[], &[], cancel.as_deref(), dtype)?;
    let sol = femr::solver::solve_tet_modal::<R>(
        client,
        &input.problem(),
        num_modes,
        dtype,
        &femr_bridge::solve_options(cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::modal_result(sol))
}

/// Solves undamped structural natural frequencies (Hz) and mode shapes with per-element isotropic
/// materials (`materials[element_material_ids[e]]`).
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_modal_multimaterial<R>(
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: &[usize],
    bcs: &[DirichletBc],
    num_modes: usize,
    cancel: Option<Arc<AtomicBool>>,
    client: &R::Client,
    dtype: DType,
) -> Result<ModalFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let boundary = FemrBoundary::prepare::<R>(mesh, bcs, &[], &[], cancel.as_deref(), dtype)?;
    let solids = femr_bridge::femr_materials(materials);
    for mat in &solids {
        mat.validate().map_err(sim_error)?;
    }
    let problem = boundary.problem_with_materials(&solids, Some(element_material_ids))?;
    let sol = femr::solver::solve_tet_modal::<R>(
        client,
        &problem,
        num_modes,
        dtype,
        &femr_bridge::solve_options(cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::modal_result(sol))
}

/// Solves steady-state isotropic heat conduction `K_th T = Q` on a `Tet4` or `Tet10` mesh with
/// prescribed temperatures (degrees Celsius) and surface heat fluxes (`W/m^2`).
pub fn solve_tet_thermal<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    fixed_temps: &[FixedTemperatureBc],
    heat_fluxes: &[SurfaceHeatFlux],
    client: &R::Client,
    dtype: DType,
) -> Result<ThermalFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_tet_thermal_with_convections::<R>(
        mesh,
        material,
        fixed_temps,
        heat_fluxes,
        &[],
        client,
        dtype,
    )
}

/// Solves steady-state isotropic heat conduction on a `Tet4` or `Tet10` mesh with prescribed
/// temperatures (`degC`), surface heat fluxes (`W/m^2`), and Robin surface convection
/// boundaries (`h` in `W/(m^2*K)`, `T_ambient` in `degC`).
pub fn solve_tet_thermal_with_convections<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    fixed_temps: &[FixedTemperatureBc],
    heat_fluxes: &[SurfaceHeatFlux],
    convections: &[ConvectionBc],
    client: &R::Client,
    dtype: DType,
) -> Result<ThermalFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    let femr_mesh = femr_bridge::femr_mesh(mesh)?;
    let femr_material = femr_bridge::femr_material(material);
    let fixed = femr_bridge::femr_fixed_temperatures(fixed_temps);
    let fluxes = femr_bridge::femr_heat_fluxes(heat_fluxes);
    let films = femr_bridge::femr_convections(convections);
    let problem = TetThermalProblem::new(&femr_mesh, &femr_material, &fixed)
        .with_heat_fluxes(&fluxes)
        .with_convections(&films);
    let sol = femr::solver::solve_tet_thermal::<R>(client, &problem, dtype, &SolveOptions::new())
        .map_err(sim_error)?;
    Ok(femr_bridge::thermal_result(sol))
}

/// Solves steady-state isotropic heat conduction on a `Tet4` or `Tet10` mesh with per-element
/// isotropic materials (`materials[element_material_ids[e]]`).
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_thermal_multimaterial<R>(
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: &[usize],
    fixed_temps: &[FixedTemperatureBc],
    heat_fluxes: &[SurfaceHeatFlux],
    convections: &[ConvectionBc],
    client: &R::Client,
    dtype: DType,
) -> Result<ThermalFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    check_float_dtype::<R>(dtype)?;
    if materials.is_empty() {
        return Err(SimError::InvalidParameter(
            "materials slice must be non-empty".to_string(),
        ));
    }
    let femr_mesh = femr_bridge::femr_mesh(mesh)?;
    let femr_materials = femr_bridge::femr_materials(materials);
    for mat in &femr_materials {
        mat.validate().map_err(sim_error)?;
    }
    let fixed = femr_bridge::femr_fixed_temperatures(fixed_temps);
    let fluxes = femr_bridge::femr_heat_fluxes(heat_fluxes);
    let films = femr_bridge::femr_convections(convections);
    let problem = TetThermalProblem::new(&femr_mesh, &femr_materials[0], &fixed)
        .with_materials(TetMaterials::PerElement {
            materials: &femr_materials,
            element_material: element_material_ids,
        })
        .with_heat_fluxes(&fluxes)
        .with_convections(&films);
    let sol = femr::solver::solve_tet_thermal::<R>(client, &problem, dtype, &SolveOptions::new())
        .map_err(sim_error)?;
    Ok(femr_bridge::thermal_result(sol))
}

/// Solves linearized structural buckling `(K + lambda K_g) phi = 0` under reference loads with the
/// `femr` kernel: dense Cholesky reduction for small systems and shift-invert sparse generalized
/// Lanczos otherwise.
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_buckling<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    num_modes: usize,
    client: &R::Client,
    dtype: DType,
) -> Result<BucklingFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_tet_buckling_with_cancel::<R>(
        mesh, material, bcs, loads, tractions, num_modes, None, client, dtype,
    )
}

/// Solves linearized structural buckling `(K + lambda K_g) phi = 0` with an optional shared
/// cancellation flag. The solver polls the flag at its checkpoints (assembly, pre-buckling static
/// solve, and shift estimation); once another thread sets it, the solve returns
/// [`SimError::Cancelled`].
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_buckling_with_cancel<R>(
    mesh: &TetMesh,
    material: &IsotropicMaterial,
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    num_modes: usize,
    cancel: Option<Arc<AtomicBool>>,
    client: &R::Client,
    dtype: DType,
) -> Result<BucklingFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let input = FemrStructural::prepare::<R>(
        mesh,
        material,
        bcs,
        loads,
        tractions,
        cancel.as_deref(),
        dtype,
    )?;
    let sol = femr::solver::solve_tet_buckling::<R>(
        client,
        &input.problem(),
        num_modes,
        dtype,
        &femr_bridge::solve_options(cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(BucklingFeaResult {
        critical_load_factors: sol.load_factors,
    })
}

/// Solves linearized structural buckling with per-element isotropic materials
/// (`materials[element_material_ids[e]]`).
#[allow(clippy::too_many_arguments)]
pub fn solve_tet_buckling_multimaterial<R>(
    mesh: &TetMesh,
    materials: &[IsotropicMaterial],
    element_material_ids: &[usize],
    bcs: &[DirichletBc],
    loads: &[NodalLoad],
    tractions: &[SurfaceTraction],
    num_modes: usize,
    cancel: Option<Arc<AtomicBool>>,
    client: &R::Client,
    dtype: DType,
) -> Result<BucklingFeaResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let boundary =
        FemrBoundary::prepare::<R>(mesh, bcs, loads, tractions, cancel.as_deref(), dtype)?;
    let solids = femr_bridge::femr_materials(materials);
    for mat in &solids {
        mat.validate().map_err(sim_error)?;
    }
    let problem = boundary.problem_with_materials(&solids, Some(element_material_ids))?;
    let sol = femr::solver::solve_tet_buckling::<R>(
        client,
        &problem,
        num_modes,
        dtype,
        &femr_bridge::solve_options(cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(BucklingFeaResult {
        critical_load_factors: sol.load_factors,
    })
}

/// Solves a rich 3D linear static structural study with [`SupportSpec`] (`Fixed`, `Roller`, `Pin`,
/// `PrescribedDisplacement`, `Symmetry`, `ElasticWinkler`) and [`LoadSpec`] (`Force`, `Pressure`,
/// `Hydrostatic`, `Bearing`, `Torque`, `RemoteForce`, `Gravity`, `Centrifugal`) through `femr`.
#[allow(clippy::too_many_arguments)]
pub fn solve_static_study<R>(
    mesh: &TetMesh,
    imprint: Option<&AnalysisImprintMap>,
    model: Option<&BrepModel>,
    material: &IsotropicMaterial,
    supports: &[SupportSpec],
    loads: &[LoadSpec],
    config: &StaticSolverConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<StaticStudyResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let inputs = FemrStudyInputs::prepare::<R>(
        mesh,
        imprint,
        model,
        material,
        supports,
        loads,
        config.cancel.as_deref(),
        dtype,
    )?;
    let sol = femr::solver::solve_static_solid::<R>(
        client,
        &inputs.problem(),
        &femr_bridge::femr_static_study_config(config, dtype),
        &femr_bridge::solve_options(config.cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::static_study_result(sol))
}

/// Solves a rich 3D linear static structural study with per-element isotropic materials
/// (`materials[element_material_ids[e]]`) and optional surface [`TieConstraint`] equations.
#[allow(clippy::too_many_arguments)]
pub fn solve_static_study_multimaterial<R>(
    mesh: &TetMesh,
    imprint: Option<&AnalysisImprintMap>,
    model: Option<&BrepModel>,
    materials: &[IsotropicMaterial],
    element_material_ids: &[usize],
    tie_constraints: &[TieConstraint],
    supports: &[SupportSpec],
    loads: &[LoadSpec],
    config: &StaticSolverConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<StaticStudyResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let inputs = FemrStudyInputs::prepare_multimaterial::<R>(
        mesh,
        imprint,
        model,
        materials,
        element_material_ids,
        tie_constraints,
        supports,
        loads,
        config.cancel.as_deref(),
        dtype,
    )?;
    let sol = femr::solver::solve_static_solid::<R>(
        client,
        &inputs.problem(),
        &femr_bridge::femr_static_study_config(config, dtype),
        &femr_bridge::solve_options(config.cancel.as_ref()),
    )
    .map_err(sim_error)?;
    Ok(femr_bridge::static_study_result(sol))
}

fn femr_csr_to_calibr(k: SparseCsrMatrix) -> CsrMatrix {
    CsrMatrix {
        n_rows: k.nrows,
        n_cols: k.ncols,
        row_ptr: k.row_ptrs,
        col_idx: k.col_indices,
        values: k.values,
    }
}

type FemrSupportMaps = (Vec<[bool; 3]>, Vec<[f64; 3]>);

fn collect_femr_support_maps(
    n_nodes: usize,
    supports: &[femr::core::SolidSupport],
) -> Result<FemrSupportMaps, SimError> {
    let mut fixed = vec![[false; 3]; n_nodes];
    let mut values = vec![[0.0_f64; 3]; n_nodes];
    for bc in supports {
        for &n in &bc.nodes {
            if n >= n_nodes {
                return Err(SimError::InvalidParameter(format!(
                    "support references node {n} >= {n_nodes}"
                )));
            }
            for d in 0..3 {
                if bc.fixed[d] {
                    fixed[n][d] = true;
                    values[n][d] = bc.prescribed_m[d];
                }
            }
        }
    }
    Ok((fixed, values))
}

#[allow(clippy::too_many_arguments)]
fn solve_shared_stiffness_batch<R>(
    client: &R::Client,
    cases: &[(&LoadCaseSpec, FemrStudyInputs)],
    config: &StaticSolverConfig,
    dtype: DType,
) -> Result<Vec<(u64, StaticStudyResult)>, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    let (_, first) = &cases[0];
    let cancel = config.cancel.as_deref();
    check_tet_constraints(
        &first.mesh,
        &first.supports,
        &first.local_supports,
        &first.winkler_supports,
        &first.mpcs,
        &first.pilots,
    )
    .map_err(sim_error)?;

    let k_solid =
        assemble_tet_stiffness_csr(&first.mesh, first.tet_materials()).map_err(sim_error)?;
    let k_winkler_opt = if first.winkler_supports.is_empty() {
        None
    } else {
        Some(
            assemble_tet_winkler_stiffness_csr(&first.mesh, &first.winkler_supports)
                .map_err(sim_error)?,
        )
    };
    let k_eff_femr = match &k_winkler_opt {
        Some(kw) => k_solid.add(kw).map_err(sim_error)?,
        None => k_solid,
    };
    let k_eff = femr_csr_to_calibr(k_eff_femr);

    let n_nodes = first.mesh.nodes.len();
    let n_dof = n_nodes * 3;
    let (fixed_mask, prescribed_m) = collect_femr_support_maps(n_nodes, &first.supports)?;
    let (free, cons, u_c) = partition_structural_dofs(&fixed_mask, &prescribed_m);
    let nf = free.len();
    let g2f = build_global_to_free_map(n_dof, &free);
    let k_ff = k_eff.extract_principal_submatrix(&free, &g2f);

    let mut f_globals = Vec::with_capacity(cases.len());
    let mut rhs_list = Vec::with_capacity(cases.len());
    let mut full_u_template = vec![0.0_f64; n_dof];
    for (&g, &val) in cons.iter().zip(u_c.iter()) {
        full_u_template[g] = val;
    }
    let has_nonzero_uc = !cons.is_empty() && u_c.iter().any(|&v| v != 0.0);

    for (_, inp) in cases {
        let f_global = assemble_tet_all_load_vector(
            &inp.mesh,
            &inp.nodal_loads,
            &inp.tractions,
            &inp.traction_fields,
        )
        .map_err(sim_error)?;
        let mut rhs: Vec<f64> = free.iter().map(|&g| f_global[g]).collect();
        if has_nonzero_uc {
            k_eff.subtract_constrained_rhs(&free, &full_u_template, &mut rhs);
        }
        f_globals.push(f_global);
        rhs_list.push(rhs);
    }

    let u_f_list = if nf == 0 {
        vec![Vec::new(); cases.len()]
    } else {
        solve_spd_csr_multi_rhs_numr::<R>(client, &k_ff, &rhs_list, dtype, cancel)?
    };

    let mut out = Vec::with_capacity(cases.len());
    let mut ku_ff = vec![0.0_f64; nf];
    let mut ku_full = vec![0.0_f64; n_dof];

    for ((&(case_spec, _), f_global), (rhs, u_f)) in cases
        .iter()
        .zip(f_globals.iter())
        .zip(rhs_list.iter().zip(u_f_list))
    {
        let mut full_u = full_u_template.clone();
        for (&g, &val) in free.iter().zip(u_f.iter()) {
            full_u[g] = val;
        }
        let eq_res = if nf == 0 {
            0.0
        } else {
            k_ff.matvec(&u_f, &mut ku_ff)?;
            ku_ff
                .iter()
                .zip(rhs.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
        };

        k_eff.matvec(&full_u, &mut ku_full)?;
        let mut reaction_forces_n = vec![[0.0_f64; 3]; n_nodes];
        for &g in &cons {
            let ni = g / 3;
            let d = g % 3;
            reaction_forces_n[ni][d] = ku_full[g] - f_global[g];
        }
        if let Some(kw) = &k_winkler_opt {
            let kw_u = kw.spmv(&full_u).map_err(sim_error)?;
            for (ni, r_slot) in reaction_forces_n.iter_mut().enumerate() {
                r_slot[0] -= kw_u[3 * ni];
                r_slot[1] -= kw_u[3 * ni + 1];
                r_slot[2] -= kw_u[3 * ni + 2];
            }
        }

        let mut total_applied_load_n = [0.0_f64; 3];
        let mut total_reaction_n = [0.0_f64; 3];
        let mut net_applied_moment_nm = [0.0_f64; 3];
        let mut net_reaction_moment_nm = [0.0_f64; 3];
        let mut displacements_mm = Vec::with_capacity(n_nodes);
        let mut max_disp_mm = 0.0_f64;

        for (ni, (&pos_m, &r_node)) in first
            .mesh
            .nodes
            .iter()
            .zip(reaction_forces_n.iter())
            .enumerate()
        {
            let f_node = [f_global[3 * ni], f_global[3 * ni + 1], f_global[3 * ni + 2]];
            total_applied_load_n = add3(total_applied_load_n, f_node);
            total_reaction_n = add3(total_reaction_n, r_node);
            net_applied_moment_nm = add3(net_applied_moment_nm, cross3(pos_m, f_node));
            net_reaction_moment_nm = add3(net_reaction_moment_nm, cross3(pos_m, r_node));

            let disp_mm = [
                full_u[3 * ni] * M_TO_MM,
                full_u[3 * ni + 1] * M_TO_MM,
                full_u[3 * ni + 2] * M_TO_MM,
            ];
            max_disp_mm = max_disp_mm.max(norm3(disp_mm));
            displacements_mm.push(disp_mm);
        }

        let stress =
            recover_tet_stresses(&first.mesh, first.tet_materials(), &full_u).map_err(sim_error)?;
        let element_von_mises_mpa: Vec<f64> = stress
            .element_von_mises_pa
            .into_iter()
            .map(|v| v * PA_TO_MPA)
            .collect();
        let max_von_mises_mpa = element_von_mises_mpa
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        let nodal_stress_mpa: Vec<[f64; 6]> = stress
            .nodal_stress_pa
            .into_iter()
            .map(|s| s.map(|v| v * PA_TO_MPA))
            .collect();

        let reaction_balance_residual_n = norm3(add3(total_applied_load_n, total_reaction_n));
        let moment_balance_residual_nm = norm3(add3(net_applied_moment_nm, net_reaction_moment_nm));

        out.push((
            case_spec.id,
            StaticStudyResult {
                static_result: StaticFeaResult {
                    displacements_mm,
                    element_von_mises_mpa,
                    nodal_stress_mpa,
                    max_displacement_mm: max_disp_mm,
                    max_von_mises_mpa,
                    equilibrium_residual: eq_res,
                    reaction_forces_n,
                    total_reaction_n,
                    total_applied_load_n,
                    reaction_balance_residual_n,
                },
                pilot_displacements_mm_rad: Vec::new(),
                pilot_reactions_n_nm: Vec::new(),
                net_applied_moment_nm,
                net_reaction_moment_nm,
                moment_balance_residual_nm,
                mpc_max_residual: 0.0,
            },
        ));
    }

    Ok(out)
}

/// Solves a multi-load-case study and evaluates factored [`LoadCombinationSpec`]s.
///
/// Load cases sharing identical active supports (without local-frame rotations or MPCs) reuse a
/// single assembled stiffness matrix and factorization across all right-hand sides.
#[allow(clippy::too_many_arguments)]
pub fn solve_load_cases_and_combinations<R>(
    mesh: &TetMesh,
    imprint: Option<&AnalysisImprintMap>,
    model: Option<&BrepModel>,
    material: &IsotropicMaterial,
    supports: &[SupportSpec],
    load_cases: &[LoadCaseSpec],
    combinations: &[LoadCombinationSpec],
    config: &StaticSolverConfig,
    client: &R::Client,
    dtype: DType,
) -> Result<BatchStudyResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    if load_cases.is_empty() {
        return Err(SimError::InvalidParameter(
            "solve_load_cases_and_combinations requires at least one LoadCaseSpec".to_string(),
        ));
    }

    let mut by_support_key: BTreeMap<Vec<usize>, Vec<(&LoadCaseSpec, FemrStudyInputs)>> =
        BTreeMap::new();
    for lc in load_cases {
        let active_indices: Vec<usize> = match &lc.support_indices {
            Some(indices) => {
                for &idx in indices {
                    if idx >= supports.len() {
                        return Err(SimError::InvalidParameter(format!(
                            "load case {} references support index {idx} >= {}",
                            lc.id,
                            supports.len()
                        )));
                    }
                }
                indices.clone()
            }
            None => (0..supports.len()).collect(),
        };
        let active_supports: Vec<SupportSpec> = active_indices
            .iter()
            .map(|&i| supports[i].clone())
            .collect();
        let inputs = FemrStudyInputs::prepare::<R>(
            mesh,
            imprint,
            model,
            material,
            &active_supports,
            &lc.loads,
            config.cancel.as_deref(),
            dtype,
        )?;
        by_support_key
            .entry(active_indices)
            .or_default()
            .push((lc, inputs));
    }

    let mut case_results: BTreeMap<u64, StaticStudyResult> = BTreeMap::new();
    for (_, group) in by_support_key {
        let can_share_stiffness = group.len() >= 2
            && group
                .iter()
                .all(|(_, inp)| inp.local_supports.is_empty() && inp.mpcs.is_empty());
        if can_share_stiffness {
            for (cid, res) in solve_shared_stiffness_batch::<R>(client, &group, config, dtype)? {
                if case_results.insert(cid, res).is_some() {
                    return Err(SimError::InvalidParameter(format!(
                        "duplicate LoadCaseSpec id {cid}"
                    )));
                }
            }
        } else {
            for (lc, inp) in group {
                let sol = femr::solver::solve_static_solid::<R>(
                    client,
                    &inp.problem(),
                    &femr_bridge::femr_static_study_config(config, dtype),
                    &femr_bridge::solve_options(config.cancel.as_ref()),
                )
                .map_err(sim_error)?;
                if case_results
                    .insert(lc.id, femr_bridge::static_study_result(sol))
                    .is_some()
                {
                    return Err(SimError::InvalidParameter(format!(
                        "duplicate LoadCaseSpec id {}",
                        lc.id
                    )));
                }
            }
        }
    }

    let femr_mesh = femr_bridge::femr_mesh(mesh)?;
    let femr_mat = femr_bridge::femr_material(material);
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elements.len();

    let mut combination_results: BTreeMap<u64, StaticFeaResult> = BTreeMap::new();
    for comb in combinations {
        if comb.terms.is_empty() {
            return Err(SimError::InvalidParameter(format!(
                "LoadCombinationSpec {} must contain at least one term",
                comb.id
            )));
        }
        for &(cid, factor) in &comb.terms {
            if !factor.is_finite() {
                return Err(SimError::InvalidParameter(format!(
                    "LoadCombinationSpec {} contains non-finite scale factor",
                    comb.id
                )));
            }
            if !case_results.contains_key(&cid) {
                return Err(SimError::InvalidParameter(format!(
                    "LoadCombinationSpec {} references unknown load case id {cid}",
                    comb.id
                )));
            }
        }

        let combined = match comb.kind {
            LoadCombinationKind::LinearSum => {
                let mut displacements_mm = vec![[0.0_f64; 3]; n_nodes];
                let mut reaction_forces_n = vec![[0.0_f64; 3]; n_nodes];
                let mut total_reaction_n = [0.0_f64; 3];
                let mut total_applied_load_n = [0.0_f64; 3];
                let mut eq_res = 0.0_f64;

                for &(cid, alpha) in &comb.terms {
                    let c = &case_results[&cid].static_result;
                    for (dst, src) in displacements_mm.iter_mut().zip(c.displacements_mm.iter()) {
                        for d in 0..3 {
                            dst[d] += alpha * src[d];
                        }
                    }
                    for (dst, src) in reaction_forces_n.iter_mut().zip(c.reaction_forces_n.iter()) {
                        for d in 0..3 {
                            dst[d] += alpha * src[d];
                        }
                    }
                    for d in 0..3 {
                        total_reaction_n[d] += alpha * c.total_reaction_n[d];
                        total_applied_load_n[d] += alpha * c.total_applied_load_n[d];
                    }
                    eq_res += alpha.abs() * c.equilibrium_residual;
                }

                let mut u_comb_m = Vec::with_capacity(n_nodes * 3);
                let mut max_displacement_mm = 0.0_f64;
                for &d_mm in &displacements_mm {
                    max_displacement_mm = max_displacement_mm.max(norm3(d_mm));
                    u_comb_m.push(d_mm[0] * MM_TO_M);
                    u_comb_m.push(d_mm[1] * MM_TO_M);
                    u_comb_m.push(d_mm[2] * MM_TO_M);
                }

                // Recover combined Cauchy stress tensor first, then evaluate Von Mises.
                let stress =
                    recover_tet_stresses(&femr_mesh, TetMaterials::Uniform(&femr_mat), &u_comb_m)
                        .map_err(sim_error)?;
                let element_von_mises_mpa: Vec<f64> = stress
                    .element_von_mises_pa
                    .into_iter()
                    .map(|v| v * PA_TO_MPA)
                    .collect();
                let max_von_mises_mpa = element_von_mises_mpa
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);
                let nodal_stress_mpa: Vec<[f64; 6]> = stress
                    .nodal_stress_pa
                    .into_iter()
                    .map(|s| s.map(|v| v * PA_TO_MPA))
                    .collect();
                let reaction_balance_residual_n =
                    norm3(add3(total_applied_load_n, total_reaction_n));

                StaticFeaResult {
                    displacements_mm,
                    element_von_mises_mpa,
                    nodal_stress_mpa,
                    max_displacement_mm,
                    max_von_mises_mpa,
                    equilibrium_residual: eq_res,
                    reaction_forces_n,
                    total_reaction_n,
                    total_applied_load_n,
                    reaction_balance_residual_n,
                }
            }
            LoadCombinationKind::EnvelopeMaxAbs => {
                let mut displacements_mm = vec![[0.0_f64; 3]; n_nodes];
                let mut nodal_stress_mpa = vec![[0.0_f64; 6]; n_nodes];
                let mut element_von_mises_mpa = vec![0.0_f64; n_elems];
                let mut reaction_forces_n = vec![[0.0_f64; 3]; n_nodes];

                for &(cid, alpha) in &comb.terms {
                    let c = &case_results[&cid].static_result;
                    for ni in 0..n_nodes {
                        let d_scaled = [
                            alpha * c.displacements_mm[ni][0],
                            alpha * c.displacements_mm[ni][1],
                            alpha * c.displacements_mm[ni][2],
                        ];
                        if norm3(d_scaled) > norm3(displacements_mm[ni]) {
                            displacements_mm[ni] = d_scaled;
                        }
                        let s_scaled = c.nodal_stress_mpa[ni].map(|v| alpha * v);
                        if von_mises_stress(s_scaled) > von_mises_stress(nodal_stress_mpa[ni]) {
                            nodal_stress_mpa[ni] = s_scaled;
                        }
                        let r_scaled = [
                            alpha * c.reaction_forces_n[ni][0],
                            alpha * c.reaction_forces_n[ni][1],
                            alpha * c.reaction_forces_n[ni][2],
                        ];
                        if norm3(r_scaled) > norm3(reaction_forces_n[ni]) {
                            reaction_forces_n[ni] = r_scaled;
                        }
                    }
                    for ei in 0..n_elems {
                        let vm = (alpha * c.element_von_mises_mpa[ei]).abs();
                        if vm > element_von_mises_mpa[ei] {
                            element_von_mises_mpa[ei] = vm;
                        }
                    }
                }
                let max_displacement_mm = displacements_mm
                    .iter()
                    .map(|&d| norm3(d))
                    .fold(0.0_f64, f64::max);
                let max_von_mises_mpa = element_von_mises_mpa
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);

                StaticFeaResult {
                    displacements_mm,
                    element_von_mises_mpa,
                    nodal_stress_mpa,
                    max_displacement_mm,
                    max_von_mises_mpa,
                    equilibrium_residual: 0.0,
                    reaction_forces_n,
                    total_reaction_n: [0.0; 3],
                    total_applied_load_n: [0.0; 3],
                    reaction_balance_residual_n: 0.0,
                }
            }
            LoadCombinationKind::Srss => {
                let mut disp_sq = vec![[0.0_f64; 3]; n_nodes];
                let mut stress_sq = vec![[0.0_f64; 6]; n_nodes];
                let mut vm_sq = vec![0.0_f64; n_elems];
                let mut react_sq = vec![[0.0_f64; 3]; n_nodes];
                let mut total_r_sq = [0.0_f64; 3];
                let mut total_f_sq = [0.0_f64; 3];

                for &(cid, alpha) in &comb.terms {
                    let c = &case_results[&cid].static_result;
                    for ni in 0..n_nodes {
                        for d in 0..3 {
                            let vd = alpha * c.displacements_mm[ni][d];
                            disp_sq[ni][d] += vd * vd;
                            let vr = alpha * c.reaction_forces_n[ni][d];
                            react_sq[ni][d] += vr * vr;
                        }
                        for k in 0..6 {
                            let vs = alpha * c.nodal_stress_mpa[ni][k];
                            stress_sq[ni][k] += vs * vs;
                        }
                    }
                    for ei in 0..n_elems {
                        let vvm = alpha * c.element_von_mises_mpa[ei];
                        vm_sq[ei] += vvm * vvm;
                    }
                    for d in 0..3 {
                        let tr = alpha * c.total_reaction_n[d];
                        total_r_sq[d] += tr * tr;
                        let tf = alpha * c.total_applied_load_n[d];
                        total_f_sq[d] += tf * tf;
                    }
                }

                let displacements_mm: Vec<[f64; 3]> =
                    disp_sq.into_iter().map(|v| v.map(f64::sqrt)).collect();
                let nodal_stress_mpa: Vec<[f64; 6]> =
                    stress_sq.into_iter().map(|v| v.map(f64::sqrt)).collect();
                let element_von_mises_mpa: Vec<f64> = vm_sq.into_iter().map(f64::sqrt).collect();
                let reaction_forces_n: Vec<[f64; 3]> =
                    react_sq.into_iter().map(|v| v.map(f64::sqrt)).collect();
                let max_displacement_mm = displacements_mm
                    .iter()
                    .map(|&d| norm3(d))
                    .fold(0.0_f64, f64::max);
                let max_von_mises_mpa = element_von_mises_mpa
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);

                StaticFeaResult {
                    displacements_mm,
                    element_von_mises_mpa,
                    nodal_stress_mpa,
                    max_displacement_mm,
                    max_von_mises_mpa,
                    equilibrium_residual: 0.0,
                    reaction_forces_n,
                    total_reaction_n: total_r_sq.map(f64::sqrt),
                    total_applied_load_n: total_f_sq.map(f64::sqrt),
                    reaction_balance_residual_n: 0.0,
                }
            }
        };

        if combination_results.insert(comb.id, combined).is_some() {
            return Err(SimError::InvalidParameter(format!(
                "duplicate LoadCombinationSpec id {}",
                comb.id
            )));
        }
    }

    Ok(BatchStudyResult {
        case_results,
        combination_results,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_partitioned_with<F>(
    k_global: &CsrMatrix,
    f_global: &[f64],
    free: &[usize],
    cons: &[usize],
    u_c: &[f64],
    n_dof: usize,
    cancel: Option<&AtomicBool>,
    solve_reduced: F,
) -> Result<(Vec<f64>, f64), SimError>
where
    F: FnOnce(&CsrMatrix, &[f64]) -> Result<Vec<f64>, SimError>,
{
    check_cancelled(cancel)?;
    let nf = free.len();
    let mut full_u = vec![0.0_f64; n_dof];
    for (&g, &val) in cons.iter().zip(u_c.iter()) {
        full_u[g] = val;
    }
    if nf == 0 {
        return Ok((full_u, 0.0));
    }

    let global_to_free = build_global_to_free_map(n_dof, free);
    let k_ff = k_global.extract_principal_submatrix(free, &global_to_free);
    let mut rhs: Vec<f64> = free.iter().map(|&g| f_global[g]).collect();

    if !cons.is_empty() && u_c.iter().any(|&v| v != 0.0) {
        k_global.subtract_constrained_rhs(free, &full_u, &mut rhs);
    }

    let u_f = solve_reduced(&k_ff, &rhs)?;
    for (&g, &val) in free.iter().zip(u_f.iter()) {
        full_u[g] = val;
    }

    let mut ku = vec![0.0_f64; nf];
    k_ff.matvec(&u_f, &mut ku)?;
    let res_sq: f64 = ku
        .iter()
        .zip(rhs.iter())
        .map(|(&kui, &rhsi)| (kui - rhsi) * (kui - rhsi))
        .sum();

    Ok((full_u, res_sq.sqrt()))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_partitioned_static<R>(
    client: &R::Client,
    k_global: &CsrMatrix,
    f_global: &[f64],
    free: &[usize],
    cons: &[usize],
    u_c: &[f64],
    n_dof: usize,
    dtype: DType,
) -> Result<(Vec<f64>, f64), SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
{
    solve_partitioned_with(
        k_global,
        f_global,
        free,
        cons,
        u_c,
        n_dof,
        None,
        |k_ff, rhs| solve_spd_csr_numr::<R>(client, k_ff, rhs, dtype),
    )
}
