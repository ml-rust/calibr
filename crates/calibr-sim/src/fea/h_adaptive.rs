//! h-adaptive static refinement driver.

use numr::algorithm::iterative::IterativeSolvers;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use super::solve::solve_tet_static_with_config;
use super::types::{
    DirichletBc, HAdaptiveConfig, HAdaptiveResult, HAdaptiveStep, IsotropicMaterial, NodalLoad,
    StaticFeaResult, StaticSolverConfig, SurfaceTraction,
};
use crate::error::{SimError, check_cancelled};
use crate::mesher::TetMesh;

/// Runs an h-adaptive mesh convergence study over `2..=config.max_passes` progressively refined
/// meshes (`edge_mm *= config.refinement_ratio`), stopping early when relative peak Von Mises
/// stress change falls within `config.target_rel_change` and flagging potential stress
/// singularities when peak stress increases monotonically by more than 15% on the final pass.
#[allow(clippy::too_many_arguments)]
pub fn solve_h_adaptive_static<R, FM, FB>(
    config: &HAdaptiveConfig,
    solver_config: &StaticSolverConfig,
    material: &IsotropicMaterial,
    mut build_mesh: FM,
    mut build_bcs_and_loads: FB,
    client: &R::Client,
    dtype: DType,
) -> Result<HAdaptiveResult, SimError>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + IterativeSolvers<R>,
    FM: FnMut(f64) -> Result<TetMesh, SimError>,
    FB: FnMut(
        &TetMesh,
    ) -> Result<(Vec<DirichletBc>, Vec<NodalLoad>, Vec<SurfaceTraction>), SimError>,
{
    if !config.initial_edge_mm.is_finite() || config.initial_edge_mm <= 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "HAdaptiveConfig initial_edge_mm must be finite and > 0, got {}",
            config.initial_edge_mm
        )));
    }
    if config.max_passes < 2 {
        return Err(SimError::InvalidParameter(format!(
            "HAdaptiveConfig max_passes must be >= 2, got {}",
            config.max_passes
        )));
    }
    if !config.refinement_ratio.is_finite()
        || config.refinement_ratio <= 0.0
        || config.refinement_ratio >= 1.0
    {
        return Err(SimError::InvalidParameter(format!(
            "HAdaptiveConfig refinement_ratio must lie in (0, 1), got {}",
            config.refinement_ratio
        )));
    }
    if !config.target_rel_change.is_finite() || config.target_rel_change <= 0.0 {
        return Err(SimError::InvalidParameter(format!(
            "HAdaptiveConfig target_rel_change must be finite and > 0, got {}",
            config.target_rel_change
        )));
    }

    let cancel_arc = config
        .cancel
        .clone()
        .or_else(|| solver_config.cancel.clone());
    let cancel_ref = cancel_arc.as_deref();
    let pass_solver_cfg = StaticSolverConfig {
        preconditioner: solver_config.preconditioner,
        tolerance: solver_config.tolerance,
        max_iterations: solver_config.max_iterations,
        cancel: cancel_arc.clone(),
    };

    let mut steps = Vec::with_capacity(config.max_passes);
    let mut converged = false;
    let mut edge_mm = config.initial_edge_mm;
    let mut last_mesh: Option<TetMesh> = None;
    let mut last_result: Option<StaticFeaResult> = None;

    for pass in 0..config.max_passes {
        check_cancelled(cancel_ref)?;
        let mesh = build_mesh(edge_mm)?;
        check_cancelled(cancel_ref)?;
        let (bcs, loads, tractions) = build_bcs_and_loads(&mesh)?;
        check_cancelled(cancel_ref)?;

        let res = solve_tet_static_with_config::<R>(
            &mesh,
            material,
            &bcs,
            &loads,
            &tractions,
            &pass_solver_cfg,
            client,
            dtype,
        )?;

        let rel_stress_change = steps.last().map(|prev: &HAdaptiveStep| {
            let diff = (res.max_von_mises_mpa - prev.max_von_mises_mpa).abs();
            let denom = prev.max_von_mises_mpa.abs();
            if denom <= 1e-12 && diff <= 1e-12 {
                0.0
            } else {
                diff / denom.max(1e-12)
            }
        });

        steps.push(HAdaptiveStep {
            pass,
            edge_mm,
            dof_count: mesh.nodes.len() * 3,
            element_count: mesh.elements.len(),
            max_von_mises_mpa: res.max_von_mises_mpa,
            max_displacement_mm: res.max_displacement_mm,
            rel_stress_change,
        });

        last_mesh = Some(mesh);
        last_result = Some(res);

        if let Some(rel) = rel_stress_change
            && rel <= config.target_rel_change
        {
            converged = true;
            break;
        }

        edge_mm *= config.refinement_ratio;
    }

    let possible_singularity = if !converged && steps.len() >= 2 {
        let monotonic_increase = steps
            .windows(2)
            .all(|w| w[1].max_von_mises_mpa > w[0].max_von_mises_mpa);
        let prev = steps[steps.len() - 2].max_von_mises_mpa;
        let last = steps[steps.len() - 1].max_von_mises_mpa;
        let final_rel_increase = (last - prev) / prev.abs().max(1e-12);
        monotonic_increase && final_rel_increase > 0.15
    } else {
        false
    };

    let (Some(final_mesh), Some(final_result)) = (last_mesh, last_result) else {
        return Err(SimError::Solver(
            "h-adaptive loop completed without producing a solution".to_string(),
        ));
    };

    Ok(HAdaptiveResult {
        steps,
        converged,
        possible_singularity,
        final_mesh,
        final_result,
    })
}
