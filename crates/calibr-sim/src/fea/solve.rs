//! Tet4/Tet10 static, modal, thermal, and buckling solvers and the partitioned CG solve.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use femr::solver::{SolveOptions, TetThermalProblem};
use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use super::bc::build_global_to_free_map;
use super::types::{
    BucklingFeaResult, DirichletBc, FixedTemperatureBc, IsotropicMaterial, ModalFeaResult,
    NodalLoad, StaticFeaResult, StaticSolverConfig, SurfaceHeatFlux, SurfaceTraction,
    ThermalFeaResult,
};
use crate::error::{CsrMatrix, SimError, check_cancelled, check_float_dtype, solve_spd_csr_numr};
use crate::femr_bridge::{self, FemrStructural, sim_error};
use crate::mesher::TetMesh;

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
    check_float_dtype::<R>(dtype)?;
    let femr_mesh = femr_bridge::femr_mesh(mesh)?;
    let femr_material = femr_bridge::femr_material(material);
    let fixed = femr_bridge::femr_fixed_temperatures(fixed_temps);
    let fluxes = femr_bridge::femr_heat_fluxes(heat_fluxes);
    let problem =
        TetThermalProblem::new(&femr_mesh, &femr_material, &fixed).with_heat_fluxes(&fluxes);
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
