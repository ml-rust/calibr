//! Calibr-to-`femr` solver settings and cancellation options.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use femr::solver::{
    BoltPreloadConfig, FcmConfig as FemrFcmConfig, LineSearch, MassFormulation, NewtonConfig,
    PairContactConfig, PlaneContactConfig, SolveOptions, SolverConfig,
    SparsePreconditioner as FemrSparsePreconditioner, StaticLinearSolver, TetStaticConfig,
};
use numr::dtype::DType;

use super::inputs::MM_TO_M;
use crate::fcm::FcmConfig;
use crate::fea::{SparsePreconditioner, StaticSolverConfig};
use crate::multiphysics::{ContactSolverConfig, ElastoplasticConfig};
use crate::nonlinear::NonlinearSolverConfig;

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

/// Converts the static solver settings for extended study solves (`StaticLinearSolver::Auto`).
pub(crate) fn femr_static_study_config(
    config: &StaticSolverConfig,
    dtype: DType,
) -> TetStaticConfig {
    TetStaticConfig {
        dtype,
        preconditioner: femr_preconditioner(config.preconditioner),
        tolerance: config.tolerance,
        max_iterations: config.max_iterations,
        linear_solver: StaticLinearSolver::Auto,
    }
}

/// Converts the finite cell grid settings; `dtype` sets the precision of the linear solve.
pub(crate) fn fcm_config(config: &FcmConfig, dtype: DType) -> FemrFcmConfig {
    FemrFcmConfig {
        nx: config.nx,
        ny: config.ny,
        nz: config.nz,
        alpha_void: config.alpha_void,
        subcell_depth: config.subcell_depth,
        dtype,
    }
}

/// Static settings for the `femr` beam and shell solver. `femr` picks the linear solver from the
/// total nodal DOF count `6 * n_nodes`: a dense direct solve up to
/// [`femr::solver::SPARSE_DOF_THRESHOLD`], IC(0)-preconditioned CG above it. The mass formulation
/// is unused by a static solve.
pub(crate) const fn frame_solver_config(dtype: DType) -> SolverConfig {
    SolverConfig {
        dtype,
        mass_formulation: MassFormulation::Consistent,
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

/// Converts the augmented-Lagrangian contact settings: `gap_tol_mm` goes to meters, while the
/// iteration cap and the relative force tolerance are unchanged.
pub(crate) fn pair_contact_config(config: &ContactSolverConfig, dtype: DType) -> PairContactConfig {
    PairContactConfig {
        max_iterations: config.max_iterations,
        gap_tolerance_m: config.gap_tol_mm * MM_TO_M,
        force_tolerance: config.force_tol,
        dtype,
    }
}

/// Converts the augmented-Lagrangian contact settings for both steps of a bolt preload solve.
pub(crate) fn bolt_preload_config(config: &ContactSolverConfig, dtype: DType) -> BoltPreloadConfig {
    BoltPreloadConfig {
        contact: pair_contact_config(config, dtype),
    }
}

/// Converts the incremental elasto-plastic settings to the `femr` Newton driver configuration
/// (full Newton steps, Jacobi-preconditioned tangent solves). The residual tolerance is relative
/// and the residual is in newtons on both sides.
pub(crate) fn elastoplastic_newton_config(
    config: &ElastoplasticConfig,
    dtype: DType,
) -> NewtonConfig {
    newton_config(
        &NonlinearSolverConfig {
            load_steps: config.num_load_steps,
            max_newton_iterations: config.max_nr_iterations,
            tolerance: config.tol,
            preconditioner: SparsePreconditioner::Jacobi,
        },
        dtype,
    )
}

/// Builds `femr` solve options sharing the caller's cancellation flag.
pub(crate) fn solve_options(cancel: Option<&Arc<AtomicBool>>) -> SolveOptions {
    SolveOptions {
        cancel: cancel.cloned(),
    }
}
