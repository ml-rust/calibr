//! Generic `numr`-backed geometric constraint solver and soft-weighted interactive drag solver.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::TAU;

use cadr::constraints::{
    ChiralityGuard2, Circle2, Constraint, ConstraintError, ConstraintStatus, ConstraintSystem,
    EntityId, Line2, Point2, PointRef2, SolveOptions, decompose_bipartite,
};
use cadr::predicates::{Orientation, orient2d};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{BinaryOps, MatmulOps, ScalarOps, TensorOps, UtilityOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use serde::{Deserialize, Serialize};

use crate::constraints::{CompiledSketchSystem, SketchConstraint};
use crate::diagnostics::{SketchDiagnostics, analyze_sketch};
use crate::error::SketchError;
use crate::geometry::{DEGEN_LEN_TOL, RecomputeMode, Sketch2d, SketchSegmentKind, dist2};
use crate::ids::{PointHandle, SketchEntityRef, SketchSegmentId};

const MAX_DAMPING: f64 = 1e16;
const MIN_DAMPING: f64 = 1e-15;
const MAX_FLIP_HALVINGS: usize = 20;

/// Configuration parameters for [`solve_sketch`] and [`drag_solve`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SketchSolverConfig {
    /// Maximum Levenberg-Marquardt iterations per cluster or drag pass.
    pub max_iterations: usize,
    /// Residual L2 norm threshold terminating solver iterations early.
    pub residual_tol: f64,
    /// Step L2 norm threshold terminating solver iterations early.
    pub step_tol: f64,
    /// Initial Levenberg-Marquardt damping factor (`lambda`).
    pub initial_damping: f64,
    /// Weight applied to soft stay anchors `stay_weight * (x - x_prev)` during drag solving.
    pub stay_weight: f64,
    /// Weight applied to cursor drag targets `drag_weight * (p(x) - target_xy)` during drag solving.
    pub drag_weight: f64,
    /// When `true`, step-halving prevents arc sweep sign flips and orientation inversions.
    pub prevent_flips: bool,
}

impl Default for SketchSolverConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            residual_tol: 1e-10,
            step_tol: 1e-12,
            initial_damping: 1e-3,
            stay_weight: 1e-3,
            drag_weight: 0.5,
            prevent_flips: true,
        }
    }
}

/// Interactive cursor target pulling a [`PointHandle`] toward `target_xy`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DragTarget {
    /// Target point handle to pull.
    pub handle: PointHandle,
    /// Desired `[u, v]` position in sketch coordinates.
    pub target_xy: [f64; 2],
}

/// Summary report returned after solving or deferring a [`Sketch2d`].
#[derive(Debug, Clone, PartialEq)]
pub struct SketchSolveReport {
    /// Final geometric constraint status.
    pub status: ConstraintStatus,
    /// Euclidean norm (`||r||_2`) of hard constraint residuals.
    pub residual_norm: f64,
    /// Total Levenberg-Marquardt iterations executed.
    pub iterations: usize,
    /// Structural Dulmage-Mendelsohn diagnostics and conflict entries.
    pub diagnostics: SketchDiagnostics,
    /// `true` when solving was skipped under [`RecomputeMode::DeferredOnExit`].
    pub deferred: bool,
}

/// Solves `sketch` when `recompute_mode` is [`RecomputeMode::Immediate`], or returns
/// `deferred: true` without mutating geometry under [`RecomputeMode::DeferredOnExit`].
pub fn solve_if_immediate<R: Runtime<DType = DType>>(
    sketch: &mut Sketch2d,
    client: &R::Client,
    dtype: DType,
    cfg: &SketchSolverConfig,
) -> Result<SketchSolveReport, SketchError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    validate_dtype_and_config::<R>(dtype, cfg)?;
    if sketch.recompute_mode() == RecomputeMode::DeferredOnExit {
        let consistency_tol = effective_consistency_tol(cfg, dtype);
        let compiled = CompiledSketchSystem::compile(sketch)?;
        let residuals = compiled.eval_residuals(&compiled.vars);
        let residual_norm = l2_norm(&residuals);
        let diagnostics = analyze_sketch(sketch, consistency_tol)?;
        let status = if !residual_norm.is_finite() || residual_norm > consistency_tol {
            ConstraintStatus::Inconsistent
        } else if diagnostics.dof.over_constrained > 0 {
            ConstraintStatus::OverConstrained {
                redundant: diagnostics.dof.over_constrained,
            }
        } else if diagnostics.dof.remaining > 0 {
            ConstraintStatus::UnderConstrained {
                dof: diagnostics.dof.remaining,
            }
        } else {
            ConstraintStatus::WellConstrained
        };
        return Ok(SketchSolveReport {
            status,
            residual_norm,
            iterations: 0,
            diagnostics,
            deferred: true,
        });
    }
    solve_sketch::<R>(sketch, client, dtype, cfg)
}

/// Forces a solve on exit from sketch edit mode and clears the dirty flag.
#[inline]
pub fn commit_exit<R: Runtime<DType = DType>>(
    sketch: &mut Sketch2d,
    client: &R::Client,
    dtype: DType,
    cfg: &SketchSolverConfig,
) -> Result<SketchSolveReport, SketchError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    solve_sketch::<R>(sketch, client, dtype, cfg)
}

/// Solves all enabled constraints in `sketch` on `client` in floating-point `dtype` (`F64` or `F32`)
/// and clears the sketch dirty flag.
pub fn solve_sketch<R: Runtime<DType = DType>>(
    sketch: &mut Sketch2d,
    client: &R::Client,
    dtype: DType,
    cfg: &SketchSolverConfig,
) -> Result<SketchSolveReport, SketchError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    validate_dtype_and_config::<R>(dtype, cfg)?;
    let consistency_tol = effective_consistency_tol(cfg, dtype);
    let mut compiled = CompiledSketchSystem::compile(sketch)?;

    if compiled.can_delegate_to_cadr(sketch) {
        let (status, residual_norm, iterations) =
            solve_via_cadr::<R>(sketch, client, dtype, cfg, consistency_tol)?;
        sketch.update_driven_constraint_values()?;
        sketch.clear_dirty();
        let diagnostics = analyze_sketch(sketch, consistency_tol)?;
        return Ok(SketchSolveReport {
            status,
            residual_norm,
            iterations,
            diagnostics,
            deferred: false,
        });
    }

    let m = compiled.num_equations();
    let n = compiled.num_vars();
    let guard = if cfg.prevent_flips {
        Some(OrientationGuard::capture(sketch, &compiled)?)
    } else {
        None
    };

    if n == 0 {
        let r_all = compiled.eval_residuals(&compiled.vars);
        let residual_norm = l2_norm(&r_all);
        let status = classify_status(m, 0, 0, residual_norm, consistency_tol);
        sketch.update_driven_constraint_values()?;
        sketch.clear_dirty();
        let diagnostics = analyze_sketch(sketch, consistency_tol)?;
        return Ok(SketchSolveReport {
            status,
            residual_norm,
            iterations: 0,
            diagnostics,
            deferred: false,
        });
    }

    if m == 0 {
        sketch.update_driven_constraint_values()?;
        sketch.clear_dirty();
        let diagnostics = analyze_sketch(sketch, consistency_tol)?;
        return Ok(SketchSolveReport {
            status: ConstraintStatus::UnderConstrained { dof: n },
            residual_norm: 0.0,
            iterations: 0,
            diagnostics,
            deferred: false,
        });
    }

    let dm = decompose_bipartite(m, n, &compiled.eq_vars);
    let mut total_iterations = 0usize;

    if !dm.over_equations.is_empty() && !dm.over_vars.is_empty() {
        total_iterations += solve_hard_lm_block::<R>(
            client,
            sketch,
            &mut compiled,
            &LmSubproblem {
                eq_indices: &dm.over_equations,
                var_indices: &dm.over_vars,
                use_direct_solve: false,
            },
            dtype,
            cfg,
            guard.as_ref(),
        )?;
    }
    for cluster in &dm.well_clusters {
        if !cluster.equations.is_empty() && !cluster.vars.is_empty() {
            total_iterations += solve_hard_lm_block::<R>(
                client,
                sketch,
                &mut compiled,
                &LmSubproblem {
                    eq_indices: &cluster.equations,
                    var_indices: &cluster.vars,
                    use_direct_solve: true,
                },
                dtype,
                cfg,
                guard.as_ref(),
            )?;
        }
    }
    if !dm.under_equations.is_empty() && !dm.under_vars.is_empty() {
        total_iterations += solve_hard_lm_block::<R>(
            client,
            sketch,
            &mut compiled,
            &LmSubproblem {
                eq_indices: &dm.under_equations,
                var_indices: &dm.under_vars,
                use_direct_solve: false,
            },
            dtype,
            cfg,
            guard.as_ref(),
        )?;
    }

    let (status, residual_norm) =
        evaluate_global_status::<R>(client, &compiled, dtype, consistency_tol)?;
    compiled.writeback(sketch)?;
    sketch.update_driven_constraint_values()?;
    sketch.clear_dirty();
    let diagnostics = analyze_sketch(sketch, consistency_tol)?;

    Ok(SketchSolveReport {
        status,
        residual_norm,
        iterations: total_iterations,
        diagnostics,
        deferred: false,
    })
}

/// Interactive soft-weighted Levenberg-Marquardt drag solver combining hard constraints
/// (`weight = 1.0`), cursor drag targets (`weight = cfg.drag_weight`), and soft stay anchors
/// (`weight = cfg.stay_weight * (x - x_prev)`), guarded against entity/arc inversions.
pub fn drag_solve<R: Runtime<DType = DType>>(
    sketch: &mut Sketch2d,
    drag: &[DragTarget],
    client: &R::Client,
    dtype: DType,
    cfg: &SketchSolverConfig,
) -> Result<SketchSolveReport, SketchError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    validate_dtype_and_config::<R>(dtype, cfg)?;
    for target in drag {
        if !target.target_xy[0].is_finite() || !target.target_xy[1].is_finite() {
            return Err(SketchError::DegenerateGeometry(
                "drag target coordinates must be finite".to_string(),
            ));
        }
        let _ = sketch.resolve_point_handle(target.handle)?;
    }

    let consistency_tol = effective_consistency_tol(cfg, dtype);
    let mut compiled = CompiledSketchSystem::compile(sketch)?;
    let m_hard = compiled.num_equations();
    let n = compiled.num_vars();

    if n == 0 {
        let r_all = compiled.eval_residuals(&compiled.vars);
        let residual_norm = l2_norm(&r_all);
        let status = classify_status(m_hard, 0, 0, residual_norm, consistency_tol);
        sketch.update_driven_constraint_values()?;
        sketch.clear_dirty();
        let diagnostics = analyze_sketch(sketch, consistency_tol)?;
        return Ok(SketchSolveReport {
            status,
            residual_norm,
            iterations: 0,
            diagnostics,
            deferred: false,
        });
    }

    let mut guard = if cfg.prevent_flips {
        Some(OrientationGuard::capture(sketch, &compiled)?)
    } else {
        None
    };

    let x_prev = compiled.vars.clone();
    let all_eqs: Vec<usize> = (0..m_hard).collect();
    let all_vars: Vec<usize> = (0..n).collect();
    let m_total = m_hard + 2 * drag.len() + n;

    let mut total_iterations = 0usize;
    let mut lambda = cfg.initial_damping;
    let mut nu = 2.0_f64;
    let mut vars_trial = vec![0.0_f64; n];
    let mut row_x = Vec::new();
    let mut row_y = Vec::new();
    let (effective_res_tol, effective_step_tol) = effective_step_tolerances(cfg, dtype);
    let drag_ctx = DragEvalContext {
        x_prev: &x_prev,
        drag,
        cfg,
        all_eqs: &all_eqs,
        all_vars: &all_vars,
    };

    if !drag.is_empty() {
        for _ in 0..cfg.max_iterations {
            let (r_aug, j_aug) = eval_drag_augmented(
                sketch,
                &compiled,
                &compiled.vars,
                &drag_ctx,
                &mut row_x,
                &mut row_y,
            )?;
            let r_norm = l2_norm(&r_aug);
            if !r_norm.is_finite() {
                return Err(SketchError::Inconsistent(
                    "non-finite residual during drag solve".to_string(),
                ));
            }
            if r_norm <= effective_res_tol {
                break;
            }

            let sys = LmLinearSystem {
                j_flat: &j_aug,
                r_vec: &r_aug,
                rows: m_total,
                cols: n,
            };
            let (delta, _jtr) = solve_lm_linear_step::<R>(client, &sys, lambda, dtype, false)?;
            total_iterations += 1;

            if !delta.iter().all(|v| v.is_finite()) {
                lambda *= nu;
                nu *= 2.0;
                if lambda > MAX_DAMPING {
                    break;
                }
                continue;
            }
            if l2_norm(&delta) <= effective_step_tol {
                break;
            }

            let mut vars = compiled.vars.clone();
            let mut guard_ctx = StepGuardContext {
                sketch,
                compiled: &compiled,
                guard: guard.as_mut(),
            };
            let accepted = apply_guarded_step(
                &mut guard_ctx,
                &mut vars,
                &delta,
                &mut vars_trial,
                |trial| {
                    let (r_t, _) = eval_drag_augmented(
                        sketch, &compiled, trial, &drag_ctx, &mut row_x, &mut row_y,
                    )?;
                    Ok(l2_norm(&r_t))
                },
                r_norm,
            )?;
            compiled.vars = vars;

            if let Some(full_step) = accepted {
                if full_step {
                    lambda = (lambda * 0.5).max(MIN_DAMPING);
                }
                nu = 2.0;
            } else {
                lambda *= nu;
                nu *= 2.0;
                if lambda > MAX_DAMPING {
                    break;
                }
            }
        }
    }

    // Polish hard constraints back onto the exact constraint manifold if needed.
    if m_hard > 0 {
        let r_hard = compiled.eval_residuals(&compiled.vars);
        if l2_norm(&r_hard) > effective_res_tol {
            total_iterations += solve_hard_lm_block::<R>(
                client,
                sketch,
                &mut compiled,
                &LmSubproblem {
                    eq_indices: &all_eqs,
                    var_indices: &all_vars,
                    use_direct_solve: false,
                },
                dtype,
                cfg,
                guard.as_ref(),
            )?;
        }
    }

    let (status, residual_norm) =
        evaluate_global_status::<R>(client, &compiled, dtype, consistency_tol)?;
    compiled.writeback(sketch)?;
    sketch.update_driven_constraint_values()?;
    sketch.clear_dirty();
    let diagnostics = analyze_sketch(sketch, consistency_tol)?;

    Ok(SketchSolveReport {
        status,
        residual_norm,
        iterations: total_iterations,
        diagnostics,
        deferred: false,
    })
}

struct DragEvalContext<'a> {
    x_prev: &'a [f64],
    drag: &'a [DragTarget],
    cfg: &'a SketchSolverConfig,
    all_eqs: &'a [usize],
    all_vars: &'a [usize],
}

struct LmSubproblem<'a> {
    eq_indices: &'a [usize],
    var_indices: &'a [usize],
    use_direct_solve: bool,
}

struct StepGuardContext<'a> {
    sketch: &'a Sketch2d,
    compiled: &'a CompiledSketchSystem,
    guard: Option<&'a mut OrientationGuard>,
}

struct LmLinearSystem<'a> {
    j_flat: &'a [f64],
    r_vec: &'a [f64],
    rows: usize,
    cols: usize,
}

fn eval_drag_augmented(
    sketch: &Sketch2d,
    compiled: &CompiledSketchSystem,
    vars: &[f64],
    ctx: &DragEvalContext<'_>,
    row_x: &mut Vec<(usize, f64)>,
    row_y: &mut Vec<(usize, f64)>,
) -> Result<(Vec<f64>, Vec<f64>), SketchError> {
    let n = vars.len();
    let m_hard = ctx.all_eqs.len();
    let m_total = m_hard + 2 * ctx.drag.len() + n;
    let (r_hard, j_hard) = compiled.eval_residual_and_jacobian(vars, ctx.all_eqs, ctx.all_vars);

    let mut r_aug = Vec::with_capacity(m_total);
    r_aug.extend_from_slice(&r_hard);

    let mut j_aug = vec![0.0_f64; m_total * n];
    j_aug[..(m_hard * n)].copy_from_slice(&j_hard);

    let mut row_cursor = m_hard;
    for target in ctx.drag {
        let pos = compiled.eval_handle_and_grad(sketch, target.handle, vars, row_x, row_y)?;
        r_aug.push(ctx.cfg.drag_weight * (pos[0] - target.target_xy[0]));
        let off_x = row_cursor * n;
        for &(col, coeff) in row_x.iter() {
            j_aug[off_x + col] += ctx.cfg.drag_weight * coeff;
        }
        row_cursor += 1;

        r_aug.push(ctx.cfg.drag_weight * (pos[1] - target.target_xy[1]));
        let off_y = row_cursor * n;
        for &(col, coeff) in row_y.iter() {
            j_aug[off_y + col] += ctx.cfg.drag_weight * coeff;
        }
        row_cursor += 1;
    }

    for i in 0..n {
        r_aug.push(ctx.cfg.stay_weight * (vars[i] - ctx.x_prev[i]));
        j_aug[(row_cursor + i) * n + i] = ctx.cfg.stay_weight;
    }

    Ok((r_aug, j_aug))
}

fn solve_hard_lm_block<R: Runtime<DType = DType>>(
    client: &R::Client,
    sketch: &Sketch2d,
    compiled: &mut CompiledSketchSystem,
    sub: &LmSubproblem<'_>,
    dtype: DType,
    cfg: &SketchSolverConfig,
    guard: Option<&OrientationGuard>,
) -> Result<usize, SketchError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let m_sub = sub.eq_indices.len();
    let n_sub = sub.var_indices.len();
    let total_vars = compiled.vars.len();
    let mut vars_trial = vec![0.0_f64; total_vars];
    let mut lambda = cfg.initial_damping;
    let mut nu = 2.0_f64;
    let mut iterations = 0usize;

    let (effective_res_tol, effective_step_tol) = effective_step_tolerances(cfg, dtype);
    let mut local_guard = guard.cloned();

    for _ in 0..cfg.max_iterations {
        let (r_sub, j_sub) =
            compiled.eval_residual_and_jacobian(&compiled.vars, sub.eq_indices, sub.var_indices);
        let r_norm = l2_norm(&r_sub);
        if !r_norm.is_finite() {
            return Err(SketchError::Inconsistent(
                "non-finite residual during constraint solve".to_string(),
            ));
        }
        if r_norm <= effective_res_tol {
            break;
        }

        let sys = LmLinearSystem {
            j_flat: &j_sub,
            r_vec: &r_sub,
            rows: m_sub,
            cols: n_sub,
        };
        let (delta_sub, jtr_host) =
            solve_lm_linear_step::<R>(client, &sys, lambda, dtype, sub.use_direct_solve)?;
        iterations += 1;

        if !delta_sub.iter().all(|v| v.is_finite()) {
            lambda *= nu;
            nu *= 2.0;
            if lambda > MAX_DAMPING {
                break;
            }
            continue;
        }
        if l2_norm(&delta_sub) <= effective_step_tol {
            break;
        }

        let mut delta_full = vec![0.0_f64; total_vars];
        for (&global_col, &d) in sub.var_indices.iter().zip(&delta_sub) {
            delta_full[global_col] = d;
        }

        let mut accepted = false;
        let mut alpha = 1.0_f64;
        let max_halvings = if local_guard.is_some() {
            MAX_FLIP_HALVINGS
        } else {
            0
        };

        for _ in 0..=max_halvings {
            vars_trial.copy_from_slice(&compiled.vars);
            let mut valid_domain = true;
            for &global_col in sub.var_indices {
                let next_val = vars_trial[global_col] + alpha * delta_full[global_col];
                if !is_valid_var_value(compiled, global_col, next_val) {
                    valid_domain = false;
                    break;
                }
                vars_trial[global_col] = next_val;
            }
            if !valid_domain {
                alpha *= 0.5;
                continue;
            }
            if let Some(g) = local_guard.as_ref()
                && !g.is_step_valid(sketch, compiled, &vars_trial)?
            {
                alpha *= 0.5;
                continue;
            }

            let (r_trial, _) =
                compiled.eval_residual_and_jacobian(&vars_trial, sub.eq_indices, sub.var_indices);
            let r_trial_norm = l2_norm(&r_trial);
            let actual_red = 0.5 * (r_norm * r_norm - r_trial_norm * r_trial_norm);
            let pred_red = 0.5
                * delta_sub
                    .iter()
                    .zip(&jtr_host)
                    .map(|(&d, &g)| {
                        let ad = alpha * d;
                        ad * (lambda * ad - g)
                    })
                    .sum::<f64>();
            let rho = if !r_trial_norm.is_finite() {
                -1.0
            } else if pred_red > 0.0 {
                actual_red / pred_red
            } else if actual_red > 0.0 {
                1.0
            } else {
                -1.0
            };

            if rho > 0.0 {
                compiled.vars.copy_from_slice(&vars_trial);
                if let Some(g) = local_guard.as_mut() {
                    g.update_prev_dirs(sketch, compiled, &compiled.vars)?;
                }
                if (alpha - 1.0).abs() < 1e-12 {
                    let t = 2.0 * rho - 1.0;
                    let factor = (1.0 - t * t * t).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(MIN_DAMPING);
                }
                accepted = true;
                break;
            }
            alpha *= 0.5;
            if max_halvings == 0 {
                break;
            }
        }

        if accepted {
            nu = 2.0;
        } else {
            lambda *= nu;
            nu *= 2.0;
            if lambda > MAX_DAMPING {
                break;
            }
        }
    }

    Ok(iterations)
}

fn apply_guarded_step(
    ctx: &mut StepGuardContext<'_>,
    vars: &mut [f64],
    delta: &[f64],
    vars_trial: &mut [f64],
    mut eval_trial_norm: impl FnMut(&[f64]) -> Result<f64, SketchError>,
    prev_norm: f64,
) -> Result<Option<bool>, SketchError> {
    let mut alpha = 1.0_f64;
    let max_halvings = if ctx.guard.is_some() {
        MAX_FLIP_HALVINGS
    } else {
        8
    };
    for _ in 0..=max_halvings {
        let mut valid_domain = true;
        for i in 0..vars.len() {
            let next_val = vars[i] + alpha * delta[i];
            if !is_valid_var_value(ctx.compiled, i, next_val) {
                valid_domain = false;
                break;
            }
            vars_trial[i] = next_val;
        }
        if !valid_domain {
            alpha *= 0.5;
            continue;
        }
        if let Some(g) = ctx.guard.as_deref()
            && !g.is_step_valid(ctx.sketch, ctx.compiled, vars_trial)?
        {
            alpha *= 0.5;
            continue;
        }
        let trial_norm = eval_trial_norm(vars_trial)?;
        if trial_norm.is_finite() && trial_norm < prev_norm {
            vars.copy_from_slice(vars_trial);
            if let Some(g) = ctx.guard.as_deref_mut() {
                g.update_prev_dirs(ctx.sketch, ctx.compiled, vars)?;
            }
            return Ok(Some((alpha - 1.0).abs() < 1e-12));
        }
        alpha *= 0.5;
    }
    Ok(None)
}

fn solve_lm_linear_step<R: Runtime<DType = DType>>(
    client: &R::Client,
    sys: &LmLinearSystem<'_>,
    lambda: f64,
    dtype: DType,
    use_direct_solve: bool,
) -> Result<(Vec<f64>, Vec<f64>), SketchError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let device = client.device();
    let j_tensor = upload_float_tensor::<R>(sys.j_flat, &[sys.rows, sys.cols], dtype, device)?;
    let r_tensor = upload_float_tensor::<R>(sys.r_vec, &[sys.rows, 1], dtype, device)?;
    let jt = j_tensor.transpose(0, 1)?.contiguous()?;
    let jtj = client.matmul(&jt, &j_tensor)?;
    let jtr = client.matmul(&jt, &r_tensor)?;
    let neg_jtr = client.mul_scalar(&jtr, -1.0)?;
    let eye = client.eye(sys.cols, None, dtype)?;
    let damping = client.mul_scalar(&eye, lambda)?;
    let a_damped = client.add(&jtj, &damping)?;

    let delta_tensor = if use_direct_solve {
        match LinearAlgebraAlgorithms::solve(client, &a_damped, &neg_jtr) {
            Ok(sol) => sol,
            Err(_) => {
                LinearAlgebraAlgorithms::lstsq_rcond(client, &a_damped, &neg_jtr, None)?.solution
            }
        }
    } else {
        LinearAlgebraAlgorithms::lstsq_rcond(client, &a_damped, &neg_jtr, None)?.solution
    };

    let delta = download_float_vec(&delta_tensor, dtype)?;
    let jtr_host = download_float_vec(&jtr, dtype)?;
    Ok((delta, jtr_host))
}

fn evaluate_global_status<R: Runtime<DType = DType>>(
    client: &R::Client,
    compiled: &CompiledSketchSystem,
    dtype: DType,
    consistency_tol: f64,
) -> Result<(ConstraintStatus, f64), SketchError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let m = compiled.num_equations();
    let n = compiled.num_vars();
    let all_eqs: Vec<usize> = (0..m).collect();
    let all_vars: Vec<usize> = (0..n).collect();
    let (r_all, j_all) = compiled.eval_residual_and_jacobian(&compiled.vars, &all_eqs, &all_vars);
    let residual_norm = l2_norm(&r_all);

    if m == 0 || n == 0 {
        let status = classify_status(m, n, 0, residual_norm, consistency_tol);
        return Ok((status, residual_norm));
    }

    let j_tensor = upload_float_tensor::<R>(&j_all, &[m, n], dtype, client.device())?;
    let svd = LinearAlgebraAlgorithms::svd_decompose(client, &j_tensor)?;
    let s_vals = download_float_vec(&svd.s, dtype)?;
    let s_max = s_vals.iter().copied().fold(0.0_f64, f64::max);
    let eps = if dtype == DType::F32 { 1e-5 } else { 1e-10 };
    let tol = (m.max(n) as f64) * eps * s_max;
    let rank = s_vals.iter().filter(|&&s| s.is_finite() && s > tol).count();
    let status = classify_status(m, n, rank, residual_norm, consistency_tol);
    Ok((status, residual_norm))
}

fn solve_via_cadr<R: Runtime<DType = DType>>(
    sketch: &mut Sketch2d,
    client: &R::Client,
    dtype: DType,
    cfg: &SketchSolverConfig,
    consistency_tol: f64,
) -> Result<(ConstraintStatus, f64, usize), SketchError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let mut sys = ConstraintSystem::new();
    let mut pt_map = BTreeMap::new();
    let mut line_map = BTreeMap::new();
    let mut circle_map = BTreeMap::new();

    for (&pid, pt) in &sketch.points {
        let id = sys.add_point2(Point2 {
            x: pt.xy[0],
            y: pt.xy[1],
            fixed: pt.fixed,
        })?;
        pt_map.insert(pid, id);
    }

    for (&sid, seg) in &sketch.segments {
        match seg.kind {
            SketchSegmentKind::Line { start, end } => {
                let id = sys.add_line2(Line2 {
                    p1: start,
                    p2: end,
                    fixed: seg.fixed,
                })?;
                line_map.insert(sid, id);
            }
            SketchSegmentKind::Circle { center, radius } => {
                let id = sys.add_circle2(Circle2 {
                    center,
                    radius,
                    fixed: seg.fixed,
                })?;
                circle_map.insert(sid, id);
            }
            SketchSegmentKind::Arc { .. }
            | SketchSegmentKind::Nurbs(_)
            | SketchSegmentKind::Ellipse { .. }
            | SketchSegmentKind::Slot { .. }
            | SketchSegmentKind::Polygon { .. } => {
                return Err(SketchError::InvalidOperation(
                    "direct cadr delegation requires line/circle/point entities only".to_string(),
                ));
            }
        }
    }

    let map_handle = |h: PointHandle| -> Result<PointRef2, SketchError> {
        match h {
            PointHandle::Point(pid) => pt_map
                .get(&pid)
                .copied()
                .map(PointRef2::Point)
                .ok_or_else(|| SketchError::UnknownEntity(format!("{pid}"))),
            PointHandle::SegmentStart(sid) => line_map
                .get(&sid)
                .copied()
                .map(PointRef2::LineStart)
                .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}"))),
            PointHandle::SegmentEnd(sid) => line_map
                .get(&sid)
                .copied()
                .map(PointRef2::LineEnd)
                .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}"))),
            PointHandle::SegmentCenter(sid) => circle_map
                .get(&sid)
                .copied()
                .map(PointRef2::CircleCenter)
                .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}"))),
        }
    };

    for entry in sketch.constraints.values() {
        if !entry.enabled || entry.driven {
            continue;
        }
        let c = match entry.constraint {
            SketchConstraint::Fixed(SketchEntityRef::Point(pid)) => {
                let id = pt_map
                    .get(&pid)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{pid}")))?;
                Constraint::Fixed(EntityId::Point2(id))
            }
            SketchConstraint::Fixed(SketchEntityRef::Segment(sid)) => {
                if let Some(&lid) = line_map.get(&sid) {
                    Constraint::Fixed(EntityId::Line2(lid))
                } else if let Some(&cid) = circle_map.get(&sid) {
                    Constraint::Fixed(EntityId::Circle2(cid))
                } else {
                    return Err(SketchError::UnknownEntity(format!("{sid}")));
                }
            }
            SketchConstraint::Coincident(a, b) => {
                Constraint::Coincident(map_handle(a)?, map_handle(b)?)
            }
            SketchConstraint::Distance(a, b, d) => {
                Constraint::Distance(map_handle(a)?, map_handle(b)?, d)
            }
            SketchConstraint::Horizontal(sid) => {
                let lid = line_map
                    .get(&sid)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
                Constraint::Horizontal(lid)
            }
            SketchConstraint::Vertical(sid) => {
                let lid = line_map
                    .get(&sid)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
                Constraint::Vertical(lid)
            }
            SketchConstraint::Parallel(a, b) => {
                let l1 = line_map
                    .get(&a)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{a}")))?;
                let l2 = line_map
                    .get(&b)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{b}")))?;
                Constraint::Parallel(l1, l2)
            }
            SketchConstraint::Perpendicular(a, b) => {
                let l1 = line_map
                    .get(&a)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{a}")))?;
                let l2 = line_map
                    .get(&b)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{b}")))?;
                Constraint::Perpendicular(l1, l2)
            }
            SketchConstraint::Angle(a, b, theta) => {
                let l1 = line_map
                    .get(&a)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{a}")))?;
                let l2 = line_map
                    .get(&b)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{b}")))?;
                Constraint::Angle(l1, l2, theta)
            }
            SketchConstraint::PointOnLine(h, sid) => {
                let lid = line_map
                    .get(&sid)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
                Constraint::PointOnLine(map_handle(h)?, lid)
            }
            SketchConstraint::PointOnCircle(h, sid) => {
                let cid = circle_map
                    .get(&sid)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{sid}")))?;
                Constraint::PointOnCircle(map_handle(h)?, cid)
            }
            SketchConstraint::Tangent(a, b) => {
                if let (Some(&lid), Some(&cid)) = (line_map.get(&a), circle_map.get(&b)) {
                    Constraint::TangentLineCircle(lid, cid)
                } else if let (Some(&cid), Some(&lid)) = (circle_map.get(&a), line_map.get(&b)) {
                    Constraint::TangentLineCircle(lid, cid)
                } else {
                    return Err(SketchError::InvalidOperation(
                        "direct cadr delegation only supports line-circle tangent".to_string(),
                    ));
                }
            }
            SketchConstraint::EqualLength(a, b) => {
                let l1 = line_map
                    .get(&a)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{a}")))?;
                let l2 = line_map
                    .get(&b)
                    .copied()
                    .ok_or_else(|| SketchError::UnknownEntity(format!("{b}")))?;
                Constraint::EqualLength(l1, l2)
            }
            _ => {
                return Err(SketchError::InvalidOperation(
                    "constraint requires unified sketch solver".to_string(),
                ));
            }
        };
        sys.add_constraint(c)?;
    }

    if cfg.prevent_flips {
        register_cadr_chirality_guards(sketch, &mut sys, &map_handle)?;
    }

    let opts = SolveOptions {
        max_iterations: cfg.max_iterations,
        residual_tol: cfg.residual_tol,
        step_tol: cfg.step_tol,
        consistency_tol,
        initial_damping: cfg.initial_damping,
        rank_tol: None,
    };
    let result = sys.solve::<R>(client, dtype, &opts)?;

    for (pid, cid) in pt_map {
        let solved = sys.point2(cid)?;
        if let Some(pt) = sketch.points.get_mut(&pid)
            && !pt.fixed
        {
            pt.xy = [solved.x, solved.y];
        }
    }
    for (sid, lid) in line_map {
        let solved = sys.line2(lid)?;
        if let Some(seg) = sketch.segments.get_mut(&sid)
            && !seg.fixed
        {
            seg.kind = SketchSegmentKind::Line {
                start: solved.p1,
                end: solved.p2,
            };
        }
    }
    for (sid, cid) in circle_map {
        let solved = sys.circle2(cid)?;
        if let Some(seg) = sketch.segments.get_mut(&sid)
            && !seg.fixed
        {
            seg.kind = SketchSegmentKind::Circle {
                center: solved.center,
                radius: solved.radius,
            };
        }
    }

    Ok((result.status, result.residual_norm, result.iterations))
}

struct HandleUnionFind {
    parent: Vec<usize>,
    rep_handle: Vec<PointHandle>,
    idx_by_handle: BTreeMap<PointHandle, usize>,
}

impl HandleUnionFind {
    fn new() -> Self {
        Self {
            parent: Vec::new(),
            rep_handle: Vec::new(),
            idx_by_handle: BTreeMap::new(),
        }
    }

    fn intern(&mut self, handle: PointHandle) -> usize {
        if let Some(&idx) = self.idx_by_handle.get(&handle) {
            return idx;
        }
        let idx = self.parent.len();
        self.parent.push(idx);
        self.rep_handle.push(handle);
        self.idx_by_handle.insert(handle, idx);
        idx
    }

    fn find(&mut self, mut x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        while self.parent[x] != root {
            let next = self.parent[x];
            self.parent[x] = root;
            x = next;
        }
        root
    }

    fn union(&mut self, a: PointHandle, b: PointHandle) {
        let ia = self.intern(a);
        let ib = self.intern(b);
        let ra = self.find(ia);
        let rb = self.find(ib);
        if ra == rb {
            return;
        }
        if self.rep_handle[ra] <= self.rep_handle[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[ra] = rb;
        }
    }
}

fn find_shortest_cycle_through_edge(
    adj: &BTreeMap<usize, Vec<(usize, usize)>>,
    edge_idx: usize,
    start_u: usize,
    target_v: usize,
) -> Option<Vec<usize>> {
    const MAX_CYCLE_VERTICES: usize = 64;
    let mut visited = BTreeSet::new();
    let mut parent: BTreeMap<usize, usize> = BTreeMap::new();
    let mut depth: BTreeMap<usize, usize> = BTreeMap::new();
    let mut queue = VecDeque::new();

    visited.insert(target_v);
    depth.insert(target_v, 1);
    queue.push_back(target_v);

    let mut found = false;
    while let Some(cur) = queue.pop_front() {
        let cur_depth = depth.get(&cur).copied().unwrap_or(1);
        if cur_depth >= MAX_CYCLE_VERTICES {
            continue;
        }
        let Some(neighbors) = adj.get(&cur) else {
            continue;
        };
        for &(nxt, e_id) in neighbors {
            if e_id == edge_idx {
                continue;
            }
            if !visited.insert(nxt) {
                continue;
            }
            parent.insert(nxt, cur);
            depth.insert(nxt, cur_depth + 1);
            if nxt == start_u {
                found = true;
                break;
            }
            queue.push_back(nxt);
        }
        if found {
            break;
        }
    }

    if !found {
        return None;
    }

    let mut cycle = vec![start_u];
    let mut cur = start_u;
    while let Some(&prev) = parent.get(&cur) {
        cycle.push(prev);
        cur = prev;
        if cur == target_v {
            break;
        }
    }
    if cur != target_v || cycle.len() < 3 {
        return None;
    }
    Some(cycle)
}

fn canonicalize_cycle(cycle: Vec<usize>) -> Vec<usize> {
    let n = cycle.len();
    if n == 0 {
        return cycle;
    }
    let mut min_pos = 0_usize;
    for i in 1..n {
        if cycle[i] < cycle[min_pos] {
            min_pos = i;
        }
    }
    let fwd_next = cycle[(min_pos + 1) % n];
    let rev_next = cycle[(min_pos + n - 1) % n];
    let mut out = Vec::with_capacity(n);
    if fwd_next <= rev_next {
        for offset in 0..n {
            out.push(cycle[(min_pos + offset) % n]);
        }
    } else {
        for offset in 0..n {
            out.push(cycle[(min_pos + n - offset) % n]);
        }
    }
    out
}

fn register_triangle_guard_variants<F>(
    sketch: &Sketch2d,
    sys: &mut ConstraintSystem,
    map_handle: &F,
    seen_tris: &mut BTreeSet<[PointHandle; 3]>,
    handles_a: &[PointHandle],
    handles_b: &[PointHandle],
    handles_c: &[PointHandle],
) -> Result<(), SketchError>
where
    F: Fn(PointHandle) -> Result<PointRef2, SketchError>,
{
    let (Some(&a0), Some(&b0), Some(&c0)) =
        (handles_a.first(), handles_b.first(), handles_c.first())
    else {
        return Ok(());
    };

    let mut try_add =
        |ha: PointHandle, hb: PointHandle, hc: PointHandle| -> Result<(), SketchError> {
            if ha == hb || hb == hc || ha == hc {
                return Ok(());
            }
            let mut key = [ha, hb, hc];
            key.sort();
            if !seen_tris.insert(key) {
                return Ok(());
            }
            let pa = sketch.resolve_point_handle(ha)?;
            let pb = sketch.resolve_point_handle(hb)?;
            let pc = sketch.resolve_point_handle(hc)?;
            let double_area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
            if double_area.is_finite() && double_area.abs() > 1e-12 {
                sys.add_chirality_guard2(ChiralityGuard2::Triangle {
                    a: map_handle(ha)?,
                    b: map_handle(hb)?,
                    c: map_handle(hc)?,
                    min_double_area: 0.0,
                })?;
            }
            Ok(())
        };

    try_add(a0, b0, c0)?;
    for &ha in handles_a.iter().skip(1) {
        try_add(ha, b0, c0)?;
    }
    for &hb in handles_b.iter().skip(1) {
        try_add(a0, hb, c0)?;
    }
    for &hc in handles_c.iter().skip(1) {
        try_add(a0, b0, hc)?;
    }
    Ok(())
}

fn register_cadr_chirality_guards<F>(
    sketch: &Sketch2d,
    sys: &mut ConstraintSystem,
    map_handle: &F,
) -> Result<(), SketchError>
where
    F: Fn(PointHandle) -> Result<PointRef2, SketchError>,
{
    let mut uf = HandleUnionFind::new();
    for (&sid, seg) in &sketch.segments {
        match seg.kind {
            SketchSegmentKind::Line { .. } => {
                uf.intern(PointHandle::SegmentStart(sid));
                uf.intern(PointHandle::SegmentEnd(sid));
            }
            SketchSegmentKind::Circle { .. } => {
                uf.intern(PointHandle::SegmentCenter(sid));
            }
            _ => {}
        }
    }
    for &pid in sketch.points.keys() {
        uf.intern(PointHandle::Point(pid));
    }

    let mut fixed_handles: BTreeSet<PointHandle> = BTreeSet::new();
    for (&pid, pt) in &sketch.points {
        if pt.fixed {
            fixed_handles.insert(PointHandle::Point(pid));
        }
    }
    for (&sid, seg) in &sketch.segments {
        if seg.fixed {
            fixed_handles.insert(PointHandle::SegmentStart(sid));
            fixed_handles.insert(PointHandle::SegmentEnd(sid));
            fixed_handles.insert(PointHandle::SegmentCenter(sid));
        }
    }

    for entry in sketch.constraints.values() {
        if !entry.enabled || entry.driven {
            continue;
        }
        match entry.constraint {
            SketchConstraint::Coincident(a, b) => {
                uf.union(a, b);
            }
            SketchConstraint::Fixed(SketchEntityRef::Point(pid)) => {
                fixed_handles.insert(PointHandle::Point(pid));
            }
            SketchConstraint::Fixed(SketchEntityRef::Segment(sid)) => {
                fixed_handles.insert(PointHandle::SegmentStart(sid));
                fixed_handles.insert(PointHandle::SegmentEnd(sid));
                fixed_handles.insert(PointHandle::SegmentCenter(sid));
            }
            _ => {}
        }
    }

    let mut handles_by_root: BTreeMap<usize, Vec<PointHandle>> = BTreeMap::new();
    let total_handles = uf.parent.len();
    for idx in 0..total_handles {
        let handle = uf.rep_handle[idx];
        let root = uf.find(idx);
        handles_by_root.entry(root).or_default().push(handle);
    }
    for handles in handles_by_root.values_mut() {
        handles.sort_by(|&a, &b| {
            let a_fixed = fixed_handles.contains(&a);
            let b_fixed = fixed_handles.contains(&b);
            b_fixed.cmp(&a_fixed).then_with(|| a.cmp(&b))
        });
        handles.dedup();
        handles.truncate(4);
    }

    let mut dist_by_root: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for entry in sketch.constraints.values() {
        if !entry.enabled || entry.driven {
            continue;
        }
        if let SketchConstraint::Distance(a, b, d) = entry.constraint
            && d.is_finite()
            && d > DEGEN_LEN_TOL
        {
            let ia = uf.intern(a);
            let ra = uf.find(ia);
            let ib = uf.intern(b);
            let rb = uf.find(ib);
            if ra != rb {
                dist_by_root.entry(ra).or_default().insert(rb);
                dist_by_root.entry(rb).or_default().insert(ra);
            }
        }
    }

    let mut seen_tris: BTreeSet<[PointHandle; 3]> = BTreeSet::new();
    for (&rp, neighbors) in &dist_by_root {
        if neighbors.len() < 2 {
            continue;
        }
        let n_vec: Vec<usize> = neighbors.iter().copied().collect();
        let Some(hp_list) = handles_by_root.get(&rp) else {
            continue;
        };
        for i in 0..n_vec.len() {
            for j in (i + 1)..n_vec.len() {
                let ra = n_vec[i];
                let rb = n_vec[j];
                if ra == rp || rb == rp || ra == rb {
                    continue;
                }
                if let (Some(ha_list), Some(hb_list)) =
                    (handles_by_root.get(&ra), handles_by_root.get(&rb))
                {
                    register_triangle_guard_variants(
                        sketch,
                        sys,
                        map_handle,
                        &mut seen_tris,
                        ha_list,
                        hb_list,
                        hp_list,
                    )?;
                }
            }
        }
    }

    // Also guard closed polygonal line loops formed across Coincident vertices.
    let mut line_edges: Vec<(usize, usize)> = Vec::new();
    let mut adj: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    let mut seen_edge_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (&sid, seg) in &sketch.segments {
        if matches!(seg.kind, SketchSegmentKind::Line { .. }) {
            let iu = uf.intern(PointHandle::SegmentStart(sid));
            let cu = uf.find(iu);
            let iv = uf.intern(PointHandle::SegmentEnd(sid));
            let cv = uf.find(iv);
            if cu == cv {
                continue;
            }
            let pair = if cu < cv { (cu, cv) } else { (cv, cu) };
            if seen_edge_pairs.insert(pair) {
                let eid = line_edges.len();
                line_edges.push(pair);
                adj.entry(pair.0).or_default().push((pair.1, eid));
                adj.entry(pair.1).or_default().push((pair.0, eid));
            }
        }
    }

    let mut seen_cycles: BTreeSet<Vec<usize>> = BTreeSet::new();
    for (eid, &(u, v)) in line_edges.iter().enumerate() {
        let Some(raw_cycle) = find_shortest_cycle_through_edge(&adj, eid, u, v) else {
            continue;
        };
        let canon = canonicalize_cycle(raw_cycle);
        if !seen_cycles.insert(canon.clone()) {
            continue;
        }
        if canon.len() == 3 {
            if let (Some(h0), Some(h1), Some(h2)) = (
                handles_by_root.get(&canon[0]),
                handles_by_root.get(&canon[1]),
                handles_by_root.get(&canon[2]),
            ) {
                register_triangle_guard_variants(
                    sketch,
                    sys,
                    map_handle,
                    &mut seen_tris,
                    h0,
                    h1,
                    h2,
                )?;
            }
        } else if canon.len() >= 4 {
            let handles: Vec<PointHandle> = canon
                .iter()
                .filter_map(|&root| handles_by_root.get(&root).and_then(|v| v.first().copied()))
                .collect();
            if handles.len() != canon.len() {
                continue;
            }
            let mut pts = Vec::with_capacity(handles.len());
            for &h in &handles {
                pts.push(sketch.resolve_point_handle(h)?);
            }
            let p0 = pts[0];
            let n = pts.len();
            let mut double_area = 0.0_f64;
            for i in 0..n {
                let cur = pts[i];
                let next = pts[(i + 1) % n];
                double_area +=
                    (cur[0] - p0[0]) * (next[1] - p0[1]) - (cur[1] - p0[1]) * (next[0] - p0[0]);
            }
            let area = 0.5 * double_area;
            if area.is_finite() && area.abs() > 1e-12 {
                let mut vertices = Vec::with_capacity(handles.len());
                for h in handles {
                    vertices.push(map_handle(h)?);
                }
                sys.add_chirality_guard2(ChiralityGuard2::PolygonLoop {
                    vertices,
                    min_area: 0.0,
                })?;
            }
        }
    }

    Ok(())
}

#[derive(Debug, Clone)]
struct OrientationGuard {
    arc_guards: Vec<(SketchSegmentId, f64, Orientation)>,
    prev_line_dirs: BTreeMap<SketchSegmentId, [f64; 2]>,
    hv_line_dirs: Vec<(SketchSegmentId, [f64; 2])>,
    angle_pairs: Vec<(SketchSegmentId, SketchSegmentId, Orientation)>,
    sym_sides: Vec<(
        PointHandle,
        PointHandle,
        SketchSegmentId,
        Orientation,
        Orientation,
    )>,
    tri_sides: Vec<(PointHandle, PointHandle, PointHandle, Orientation)>,
}

impl OrientationGuard {
    fn capture(sketch: &Sketch2d, compiled: &CompiledSketchSystem) -> Result<Self, SketchError> {
        let mut arc_guards = Vec::new();
        let mut prev_line_dirs = BTreeMap::new();
        let mut hv_segments = BTreeSet::new();
        let mut angle_pairs_raw = Vec::new();
        let mut sym_raw = Vec::new();
        let mut dist_by_handle: BTreeMap<PointHandle, BTreeSet<PointHandle>> = BTreeMap::new();

        for entry in sketch.constraints.values() {
            if !entry.enabled || entry.driven {
                continue;
            }
            match entry.constraint {
                SketchConstraint::Horizontal(sid) | SketchConstraint::Vertical(sid) => {
                    hv_segments.insert(sid);
                }
                SketchConstraint::Perpendicular(a, b) | SketchConstraint::Angle(a, b, _) => {
                    angle_pairs_raw.push((a, b));
                }
                SketchConstraint::Symmetric(h1, h2, axis) => {
                    sym_raw.push((h1, h2, axis));
                }
                SketchConstraint::Distance(a, b, _) => {
                    dist_by_handle.entry(a).or_default().insert(b);
                    dist_by_handle.entry(b).or_default().insert(a);
                }
                _ => {}
            }
        }

        for (&sid, seg) in &sketch.segments {
            match seg.kind {
                SketchSegmentKind::Arc {
                    center,
                    radius,
                    start_angle,
                    sweep,
                } => {
                    let p0 = eval_arc_pt(center, radius, start_angle);
                    let pm = eval_arc_pt(center, radius, start_angle + 0.5 * sweep);
                    let p1 = eval_arc_pt(center, radius, start_angle + sweep);
                    let ori = orient2d(p0, pm, p1)?;
                    arc_guards.push((sid, sweep.signum(), ori));
                }
                SketchSegmentKind::Line { start, end } => {
                    prev_line_dirs.insert(sid, [end[0] - start[0], end[1] - start[1]]);
                }
                _ => {}
            }
        }

        let mut hv_line_dirs = Vec::new();
        for sid in hv_segments {
            if let Some(&d) = prev_line_dirs.get(&sid) {
                hv_line_dirs.push((sid, d));
            }
        }

        let mut angle_pairs = Vec::new();
        for (a, b) in angle_pairs_raw {
            if let (Some(&da), Some(&db)) = (prev_line_dirs.get(&a), prev_line_dirs.get(&b)) {
                let ori = orient2d([0.0, 0.0], da, db)?;
                if ori != Orientation::Zero {
                    angle_pairs.push((a, b, ori));
                }
            }
        }

        let mut sym_sides = Vec::new();
        let mut rx = Vec::new();
        let mut ry = Vec::new();
        for (h1, h2, axis) in sym_raw {
            if let Ok(SketchSegmentKind::Line { start, end }) =
                sketch.get_segment(axis).map(|s| &s.kind)
            {
                let p1 =
                    compiled.eval_handle_and_grad(sketch, h1, &compiled.vars, &mut rx, &mut ry)?;
                let p2 =
                    compiled.eval_handle_and_grad(sketch, h2, &compiled.vars, &mut rx, &mut ry)?;
                let o1 = orient2d(*start, *end, p1)?;
                let o2 = orient2d(*start, *end, p2)?;
                sym_sides.push((h1, h2, axis, o1, o2));
            }
        }

        let mut tri_sides = Vec::new();
        for (&hp, neighbors) in &dist_by_handle {
            if neighbors.len() >= 2 {
                let n_vec: Vec<PointHandle> = neighbors.iter().copied().collect();
                let pp =
                    compiled.eval_handle_and_grad(sketch, hp, &compiled.vars, &mut rx, &mut ry)?;
                let pa = compiled.eval_handle_and_grad(
                    sketch,
                    n_vec[0],
                    &compiled.vars,
                    &mut rx,
                    &mut ry,
                )?;
                let pb = compiled.eval_handle_and_grad(
                    sketch,
                    n_vec[1],
                    &compiled.vars,
                    &mut rx,
                    &mut ry,
                )?;
                let ori = orient2d(pa, pb, pp)?;
                if ori != Orientation::Zero {
                    tri_sides.push((n_vec[0], n_vec[1], hp, ori));
                }
            }
        }

        Ok(Self {
            arc_guards,
            prev_line_dirs,
            hv_line_dirs,
            angle_pairs,
            sym_sides,
            tri_sides,
        })
    }

    fn is_step_valid(
        &self,
        sketch: &Sketch2d,
        compiled: &CompiledSketchSystem,
        trial_vars: &[f64],
    ) -> Result<bool, SketchError> {
        let mut tmp_sketch = sketch.clone();
        let mut tmp_compiled = compiled.clone();
        tmp_compiled.vars.copy_from_slice(trial_vars);
        if tmp_compiled.writeback(&mut tmp_sketch).is_err() {
            return Ok(false);
        }

        for &(sid, init_sign, init_ori) in &self.arc_guards {
            let seg = tmp_sketch.get_segment(sid)?;
            if let SketchSegmentKind::Arc {
                center,
                radius,
                start_angle,
                sweep,
            } = seg.kind
            {
                if sweep * init_sign <= 0.0 || sweep.abs() > TAU + 1e-12 {
                    return Ok(false);
                }
                if init_ori != Orientation::Zero {
                    let p0 = eval_arc_pt(center, radius, start_angle);
                    let pm = eval_arc_pt(center, radius, start_angle + 0.5 * sweep);
                    let p1 = eval_arc_pt(center, radius, start_angle + sweep);
                    if orient2d(p0, pm, p1)? != init_ori {
                        return Ok(false);
                    }
                }
            }
        }

        for (&sid, &prev_d) in &self.prev_line_dirs {
            let seg = tmp_sketch.get_segment(sid)?;
            if let SketchSegmentKind::Line { start, end } = seg.kind {
                let d = [end[0] - start[0], end[1] - start[1]];
                if dist2(start, end) <= DEGEN_LEN_TOL {
                    return Ok(false);
                }
                if d[0] * prev_d[0] + d[1] * prev_d[1] <= 0.0 {
                    return Ok(false);
                }
            }
        }

        for &(sid, init_d) in &self.hv_line_dirs {
            if let SketchSegmentKind::Line { start, end } = tmp_sketch.get_segment(sid)?.kind {
                let d = [end[0] - start[0], end[1] - start[1]];
                if d[0] * init_d[0] + d[1] * init_d[1] <= 0.0 {
                    return Ok(false);
                }
            }
        }

        for &(a, b, init_ori) in &self.angle_pairs {
            if let (
                SketchSegmentKind::Line { start: a0, end: a1 },
                SketchSegmentKind::Line { start: b0, end: b1 },
            ) = (
                &tmp_sketch.get_segment(a)?.kind,
                &tmp_sketch.get_segment(b)?.kind,
            ) {
                let da = [a1[0] - a0[0], a1[1] - a0[1]];
                let db = [b1[0] - b0[0], b1[1] - b0[1]];
                if orient2d([0.0, 0.0], da, db)? != init_ori {
                    return Ok(false);
                }
            }
        }

        for &(h1, h2, axis, o1, o2) in &self.sym_sides {
            if let SketchSegmentKind::Line { start, end } = tmp_sketch.get_segment(axis)?.kind {
                let p1 = tmp_sketch.resolve_point_handle(h1)?;
                let p2 = tmp_sketch.resolve_point_handle(h2)?;
                if o1 != Orientation::Zero && orient2d(start, end, p1)? != o1 {
                    return Ok(false);
                }
                if o2 != Orientation::Zero && orient2d(start, end, p2)? != o2 {
                    return Ok(false);
                }
            }
        }

        for &(ha, hb, hp, init_ori) in &self.tri_sides {
            let pa = tmp_sketch.resolve_point_handle(ha)?;
            let pb = tmp_sketch.resolve_point_handle(hb)?;
            let pp = tmp_sketch.resolve_point_handle(hp)?;
            if orient2d(pa, pb, pp)? != init_ori {
                return Ok(false);
            }
        }

        Ok(true)
    }

    fn update_prev_dirs(
        &mut self,
        sketch: &Sketch2d,
        compiled: &CompiledSketchSystem,
        accepted_vars: &[f64],
    ) -> Result<(), SketchError> {
        let mut tmp_sketch = sketch.clone();
        let mut tmp_compiled = compiled.clone();
        tmp_compiled.vars.copy_from_slice(accepted_vars);
        tmp_compiled.writeback(&mut tmp_sketch)?;
        for (sid, dir) in &mut self.prev_line_dirs {
            if let SketchSegmentKind::Line { start, end } = tmp_sketch.get_segment(*sid)?.kind {
                *dir = [end[0] - start[0], end[1] - start[1]];
            }
        }
        Ok(())
    }
}

#[inline]
fn eval_arc_pt(center: [f64; 2], radius: f64, angle: f64) -> [f64; 2] {
    let (s, c) = angle.sin_cos();
    [center[0] + radius * c, center[1] + radius * s]
}

fn validate_dtype_and_config<R: Runtime<DType = DType>>(
    dtype: DType,
    cfg: &SketchSolverConfig,
) -> Result<(), SketchError> {
    if !matches!(dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(dtype) {
        return Err(SketchError::Constraint(ConstraintError::UnsupportedDType(
            dtype,
        )));
    }
    if !cfg.residual_tol.is_finite() || cfg.residual_tol < 0.0 {
        return Err(SketchError::InvalidOperation(
            "residual_tol must be finite and non-negative".to_string(),
        ));
    }
    if !cfg.step_tol.is_finite() || cfg.step_tol < 0.0 {
        return Err(SketchError::InvalidOperation(
            "step_tol must be finite and non-negative".to_string(),
        ));
    }
    if !cfg.initial_damping.is_finite() || cfg.initial_damping <= 0.0 {
        return Err(SketchError::InvalidOperation(
            "initial_damping must be finite and positive".to_string(),
        ));
    }
    if !cfg.stay_weight.is_finite() || cfg.stay_weight < 0.0 {
        return Err(SketchError::InvalidOperation(
            "stay_weight must be finite and non-negative".to_string(),
        ));
    }
    if !cfg.drag_weight.is_finite() || cfg.drag_weight < 0.0 {
        return Err(SketchError::InvalidOperation(
            "drag_weight must be finite and non-negative".to_string(),
        ));
    }
    Ok(())
}

#[inline]
fn effective_step_tolerances(cfg: &SketchSolverConfig, dtype: DType) -> (f64, f64) {
    let res_tol = cfg
        .residual_tol
        .max(if dtype == DType::F32 { 1e-8 } else { 0.0 });
    let step_tol = cfg
        .step_tol
        .max(if dtype == DType::F32 { 1e-9 } else { 0.0 });
    (res_tol, step_tol)
}

#[inline]
fn is_valid_var_value(compiled: &CompiledSketchSystem, col: usize, val: f64) -> bool {
    val.is_finite()
        && (!compiled.is_radius_var[col] || val > DEGEN_LEN_TOL)
        && (!compiled.is_sweep_var[col] || (val.abs() > DEGEN_LEN_TOL && val.abs() <= TAU + 1e-12))
}

#[inline]
fn effective_consistency_tol(cfg: &SketchSolverConfig, dtype: DType) -> f64 {
    let floor = if dtype == DType::F32 { 1e-4 } else { 1e-7 };
    cfg.residual_tol.max(floor)
}

#[inline]
fn l2_norm(vals: &[f64]) -> f64 {
    vals.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

fn classify_status(
    m: usize,
    n: usize,
    rank: usize,
    residual_norm: f64,
    consistency_tol: f64,
) -> ConstraintStatus {
    if !residual_norm.is_finite() || residual_norm > consistency_tol {
        return ConstraintStatus::Inconsistent;
    }
    let redundant = m.saturating_sub(rank);
    let dof = n.saturating_sub(rank);
    if redundant > 0 {
        ConstraintStatus::OverConstrained { redundant }
    } else if dof > 0 {
        ConstraintStatus::UnderConstrained { dof }
    } else {
        ConstraintStatus::WellConstrained
    }
}

fn upload_float_tensor<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>, SketchError> {
    match dtype {
        DType::F64 => Ok(Tensor::<R>::from_slice(data, shape, device)?),
        DType::F32 => {
            let f32_data: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Ok(Tensor::<R>::from_slice(&f32_data, shape, device)?)
        }
        _ => Err(SketchError::Constraint(ConstraintError::UnsupportedDType(
            dtype,
        ))),
    }
}

fn download_float_vec<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
    dtype: DType,
) -> Result<Vec<f64>, SketchError> {
    let contig = tensor.contiguous()?;
    match dtype {
        DType::F64 => Ok(contig.try_to_vec::<f64>()?),
        DType::F32 => {
            let vals = contig.try_to_vec::<f32>()?;
            Ok(vals.into_iter().map(f64::from).collect())
        }
        _ => Err(SketchError::Constraint(ConstraintError::UnsupportedDType(
            dtype,
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use cadr::constraints::{ConstraintError, ConstraintStatus};
    use cadr::predicates::{Orientation, orient2d};
    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    use super::{
        DragTarget, SketchSolverConfig, commit_exit, drag_solve, solve_if_immediate, solve_sketch,
    };
    use crate::constraints::SketchConstraint;
    use crate::error::SketchError;
    use crate::geometry::{RecomputeMode, Sketch2d, SketchSegmentKind, dist2};
    use crate::ids::{PointHandle, SketchEntityRef};

    fn cpu_client() -> CpuClient {
        let device = CpuDevice::new();
        CpuRuntime::default_client(&device)
    }

    fn build_rect_circle_sym_sketch() -> Result<
        (
            Sketch2d,
            crate::ids::SketchSegmentId,
            crate::ids::SketchSegmentId,
            crate::ids::SketchPointId,
            crate::ids::SketchPointId,
        ),
        SketchError,
    > {
        let mut sk = Sketch2d::xy();
        let p0 = sk.add_point([0.0, 0.0], true, false)?;
        let axis = sk.add_line([5.0, -1.0], [5.0, 10.0], true, true)?;

        let l_bot = sk.add_line([0.1, -0.2], [9.6, 0.3], false, false)?;
        let l_right = sk.add_line([9.6, 0.3], [9.8, 5.7], false, false)?;
        let l_top = sk.add_line([9.8, 5.7], [0.2, 5.9], false, false)?;
        let l_left = sk.add_line([0.2, 5.9], [0.1, -0.2], false, false)?;

        sk.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentStart(l_bot),
            PointHandle::Point(p0),
        ))?;
        sk.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentEnd(l_bot),
            PointHandle::SegmentStart(l_right),
        ))?;
        sk.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentEnd(l_right),
            PointHandle::SegmentStart(l_top),
        ))?;
        sk.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentEnd(l_top),
            PointHandle::SegmentStart(l_left),
        ))?;
        sk.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentEnd(l_left),
            PointHandle::SegmentStart(l_bot),
        ))?;
        sk.add_constraint(SketchConstraint::Horizontal(l_bot))?;
        sk.add_constraint(SketchConstraint::Vertical(l_right))?;
        sk.add_constraint(SketchConstraint::Horizontal(l_top))?;
        sk.add_constraint(SketchConstraint::Vertical(l_left))?;
        sk.add_constraint(SketchConstraint::Distance(
            PointHandle::SegmentStart(l_bot),
            PointHandle::SegmentEnd(l_bot),
            10.0,
        ))?;
        sk.add_constraint(SketchConstraint::Distance(
            PointHandle::SegmentStart(l_right),
            PointHandle::SegmentEnd(l_right),
            6.0,
        ))?;

        let circle = sk.add_circle([4.7, 1.9], 1.2, false, false)?;
        sk.add_constraint(SketchConstraint::Tangent(l_bot, circle))?;
        sk.add_constraint(SketchConstraint::Radius(circle, 1.5))?;
        sk.add_constraint(SketchConstraint::PointOnLine(
            PointHandle::SegmentCenter(circle),
            axis,
        ))?;

        let mid_pt = sk.add_point([4.4, 0.5], false, false)?;
        sk.add_constraint(SketchConstraint::Midpoint(
            PointHandle::Point(mid_pt),
            l_bot,
        ))?;

        let sym_pt = sk.add_point([0.4, 5.5], false, false)?;
        sk.add_constraint(SketchConstraint::Symmetric(
            PointHandle::Point(sym_pt),
            PointHandle::SegmentStart(l_top),
            axis,
        ))?;

        Ok((sk, l_top, circle, mid_pt, sym_pt))
    }

    #[test]
    fn solve_rect_circle_tangent_midpoint_symmetric_f64_and_f32()
    -> Result<(), Box<dyn std::error::Error>> {
        let client = cpu_client();
        let cfg = SketchSolverConfig::default();

        for (dtype, tol) in [(DType::F64, 1e-8), (DType::F32, 1e-3)] {
            let (mut sk, l_top, circle, mid_pt, sym_pt) = build_rect_circle_sym_sketch()?;
            let rep = solve_sketch::<CpuRuntime>(&mut sk, &client, dtype, &cfg)?;
            assert_eq!(rep.status, ConstraintStatus::WellConstrained);
            assert!(!rep.deferred);
            assert!(!sk.is_dirty());
            assert_eq!(rep.diagnostics.dof.remaining, 0);

            let top_start = sk.resolve_point_handle(PointHandle::SegmentStart(l_top))?;
            assert!(dist2(top_start, [10.0, 6.0]) < tol);

            let c_seg = sk.get_segment(circle)?;
            let SketchSegmentKind::Circle { center, radius } = c_seg.kind else {
                return Err("expected circle segment".into());
            };
            assert!(dist2(center, [5.0, 1.5]) < tol);
            assert!((radius - 1.5).abs() < tol);

            assert!(dist2(sk.get_point(mid_pt)?.xy, [5.0, 0.0]) < tol);
            assert!(dist2(sk.get_point(sym_pt)?.xy, [0.0, 6.0]) < tol);
        }

        let (mut sk_bad, _, _, _, _) = build_rect_circle_sym_sketch()?;
        let err = solve_sketch::<CpuRuntime>(&mut sk_bad, &client, DType::I32, &cfg);
        assert!(matches!(
            err,
            Err(SketchError::Constraint(ConstraintError::UnsupportedDType(
                DType::I32
            )))
        ));
        Ok(())
    }

    #[test]
    fn solve_via_cadr_delegation_f64_and_f32() -> Result<(), Box<dyn std::error::Error>> {
        let client = cpu_client();
        let cfg = SketchSolverConfig::default();

        for (dtype, tol) in [(DType::F64, 1e-9), (DType::F32, 1e-4)] {
            let mut sk = Sketch2d::xy();
            let p0 = sk.add_point([0.0, 0.0], true, false)?;
            let p1 = sk.add_point([6.0, 0.0], true, false)?;
            let p2 = sk.add_point([2.2, 3.1], false, false)?;
            sk.add_constraint(SketchConstraint::Distance(
                PointHandle::Point(p0),
                PointHandle::Point(p2),
                5.0,
            ))?;
            sk.add_constraint(SketchConstraint::Distance(
                PointHandle::Point(p1),
                PointHandle::Point(p2),
                5.0,
            ))?;

            let rep = solve_sketch::<CpuRuntime>(&mut sk, &client, dtype, &cfg)?;
            assert_eq!(rep.status, ConstraintStatus::WellConstrained);
            assert!(dist2(sk.get_point(p2)?.xy, [3.0, 4.0]) < tol);
        }
        Ok(())
    }

    #[test]
    fn drag_solve_tracks_cursor_without_arc_flip() -> Result<(), Box<dyn std::error::Error>> {
        let client = cpu_client();
        let cfg = SketchSolverConfig {
            max_iterations: 80,
            prevent_flips: true,
            ..SketchSolverConfig::default()
        };

        let mut sk = Sketch2d::xy();
        let p0 = sk.add_point([0.0, 0.0], true, false)?;
        let arc = sk.add_arc([0.0, 0.0], 5.0, 0.0, FRAC_PI_2, false, false)?;
        sk.add_constraint(SketchConstraint::Fixed(SketchEntityRef::Point(p0)))?;
        sk.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentCenter(arc),
            PointHandle::Point(p0),
        ))?;
        sk.add_constraint(SketchConstraint::Radius(arc, 5.0))?;
        let anchor_pt = sk.add_point([5.0, 0.0], true, false)?;
        sk.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentStart(arc),
            PointHandle::Point(anchor_pt),
        ))?;

        let init_start = sk.resolve_point_handle(PointHandle::SegmentStart(arc))?;
        let init_mid = sk.get_segment(arc)?.kind.midpoint()?;
        let init_end = sk.resolve_point_handle(PointHandle::SegmentEnd(arc))?;
        let init_ori = orient2d(init_start, init_mid, init_end)?;
        assert_eq!(init_ori, Orientation::Positive);

        // Large drag step pulling arc end into the second quadrant (should not flip sweep < 0).
        let target_ang = 0.75 * PI;
        let target_xy = [5.0 * target_ang.cos(), 5.0 * target_ang.sin()];
        let rep = drag_solve::<CpuRuntime>(
            &mut sk,
            &[DragTarget {
                handle: PointHandle::SegmentEnd(arc),
                target_xy,
            }],
            &client,
            DType::F64,
            &cfg,
        )?;
        assert!(rep.residual_norm < 1e-8);

        let SketchSegmentKind::Arc {
            center,
            radius,
            start_angle: _,
            sweep,
        } = sk.get_segment(arc)?.kind
        else {
            return Err("expected arc segment".into());
        };
        assert!(sweep > 0.0);
        assert!((radius - 5.0).abs() < 1e-8);
        assert!(dist2(center, [0.0, 0.0]) < 1e-8);

        let final_start = sk.resolve_point_handle(PointHandle::SegmentStart(arc))?;
        let final_mid = sk.get_segment(arc)?.kind.midpoint()?;
        let final_end = sk.resolve_point_handle(PointHandle::SegmentEnd(arc))?;
        assert_eq!(orient2d(final_start, final_mid, final_end)?, init_ori);
        assert!(dist2(final_end, target_xy) < 1e-3);
        Ok(())
    }

    #[test]
    fn deferred_recompute_skips_until_commit_exit() -> Result<(), Box<dyn std::error::Error>> {
        let client = cpu_client();
        let cfg = SketchSolverConfig::default();

        let mut sk = Sketch2d::xy();
        sk.set_recompute_mode(RecomputeMode::DeferredOnExit);
        let p0 = sk.add_point([0.0, 0.0], true, false)?;
        let p1 = sk.add_point([1.0, 2.0], false, false)?;
        sk.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(p0),
            PointHandle::Point(p1),
            5.0,
        ))?;

        let deferred_rep = solve_if_immediate::<CpuRuntime>(&mut sk, &client, DType::F64, &cfg)?;
        assert!(deferred_rep.deferred);
        assert!(sk.is_dirty());
        assert!(dist2(sk.get_point(p1)?.xy, [1.0, 2.0]) < 1e-12);

        let commit_rep = commit_exit::<CpuRuntime>(&mut sk, &client, DType::F64, &cfg)?;
        assert!(!commit_rep.deferred);
        assert!(!sk.is_dirty());
        assert!(commit_rep.residual_norm < 1e-9);
        assert!((dist2([0.0, 0.0], sk.get_point(p1)?.xy) - 5.0).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn solve_nurbs_tangent_line_f64_and_f32() -> Result<(), Box<dyn std::error::Error>> {
        use cadr::nurbs::NurbsCurve2d;

        let client = cpu_client();
        let cfg = SketchSolverConfig::default();

        for dtype in [DType::F64, DType::F32] {
            let mut sk = Sketch2d::xy();
            let line = sk.add_line([0.0, 0.0], [4.0, 3.0], true, false)?;
            let nc = NurbsCurve2d::from_cartesian_weights(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                &[[4.2, 2.7], [5.8, 5.9], [8.5, 5.5], [10.0, 2.0]],
                &[1.0, 1.0, 1.0, 1.0],
            )?;
            let nurbs = sk.add_nurbs(nc, false, false)?;

            sk.add_constraint(SketchConstraint::Coincident(
                PointHandle::SegmentEnd(line),
                PointHandle::SegmentStart(nurbs),
            ))?;
            sk.add_constraint(SketchConstraint::Tangent(line, nurbs))?;

            let rep = solve_sketch::<CpuRuntime>(&mut sk, &client, dtype, &cfg)?;
            assert!(
                rep.residual_norm < 1e-7,
                "dtype={dtype:?} residual_norm={} >= 1e-7",
                rep.residual_norm
            );

            let start = sk.get_segment(nurbs)?.kind.start_point()?;
            assert!(dist2(start, [4.0, 3.0]) < 1e-7);

            let t_line = sk.get_segment(line)?.kind.unit_tangent(1.0)?;
            let t_nurbs = sk.get_segment(nurbs)?.kind.unit_tangent(0.0)?;
            let cross = (t_line[0] * t_nurbs[1] - t_line[1] * t_nurbs[0]).abs();
            assert!(
                cross < 1e-7,
                "dtype={dtype:?} tangent cross={cross} >= 1e-7"
            );
        }
        Ok(())
    }

    #[test]
    fn solve_nurbs_equal_length_line_and_arc_f64_and_f32() -> Result<(), Box<dyn std::error::Error>>
    {
        use cadr::nurbs::NurbsCurve2d;

        let client = cpu_client();
        let cfg = SketchSolverConfig::default();

        for dtype in [DType::F64, DType::F32] {
            // 1. Cubic NURBS equal length to fixed line of length 10.0.
            let mut sk_line = Sketch2d::xy();
            let line = sk_line.add_line([0.0, 0.0], [10.0, 0.0], true, false)?;
            let nc_line = NurbsCurve2d::from_cartesian_weights(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                &[[0.0, 2.0], [2.5, 5.2], [5.5, 4.8], [8.0, 2.0]],
                &[1.0, 1.0, 1.0, 1.0],
            )?;
            let nurbs_l = sk_line.add_nurbs(nc_line, false, false)?;
            sk_line.add_constraint(SketchConstraint::EqualLength(nurbs_l, line))?;

            let rep_l = solve_sketch::<CpuRuntime>(&mut sk_line, &client, dtype, &cfg)?;
            assert!(
                rep_l.residual_norm < 1e-7,
                "line equal-length dtype={dtype:?} residual_norm={} >= 1e-7",
                rep_l.residual_norm
            );
            let len_l = sk_line.get_segment(nurbs_l)?.kind.length()?;
            assert!(
                (len_l - 10.0).abs() < 1e-7,
                "line equal-length dtype={dtype:?} len={len_l}"
            );

            // 2. Cubic NURBS equal length to fixed circular arc of radius 4.0, sweep PI/2 (L = 2*PI).
            let mut sk_arc = Sketch2d::xy();
            let arc = sk_arc.add_arc([0.0, 0.0], 4.0, 0.0, FRAC_PI_2, true, false)?;
            let nc_arc = NurbsCurve2d::from_cartesian_weights(
                3,
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                &[[0.0, 0.0], [2.0, 3.0], [4.5, 2.5], [6.5, 0.5]],
                &[1.0, 1.1, 0.9, 1.0],
            )?;
            let nurbs_a = sk_arc.add_nurbs(nc_arc, false, false)?;
            sk_arc.add_constraint(SketchConstraint::EqualLength(nurbs_a, arc))?;

            let rep_a = solve_sketch::<CpuRuntime>(&mut sk_arc, &client, dtype, &cfg)?;
            assert!(
                rep_a.residual_norm < 1e-7,
                "arc equal-length dtype={dtype:?} residual_norm={} >= 1e-7",
                rep_a.residual_norm
            );
            let expected_arc_len = 2.0 * PI;
            let len_a = sk_arc.get_segment(nurbs_a)?.kind.length()?;
            assert!(
                (len_a - expected_arc_len).abs() < 1e-7,
                "arc equal-length dtype={dtype:?} len={len_a} expected={expected_arc_len}"
            );
        }
        Ok(())
    }

    #[test]
    fn solve_via_cadr_preserves_triangle_chirality_under_aggressive_drag()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::constraints::CompiledSketchSystem;

        let client = cpu_client();

        let build_dragged_point_triangle = || -> Result<
            (
                Sketch2d,
                crate::ids::SketchPointId,
                crate::ids::SketchPointId,
                crate::ids::SketchPointId,
            ),
            SketchError,
        > {
            let mut sk = Sketch2d::xy();
            let p0 = sk.add_point([0.0, 0.0], true, false)?;
            let p1 = sk.add_point([10.0, 0.0], true, false)?;
            let p2 = sk.add_point([5.0, 3.0], false, false)?;
            let drag_target = sk.add_point([3.6, -6.0], true, false)?;
            sk.add_constraint(SketchConstraint::Distance(
                PointHandle::Point(p0),
                PointHandle::Point(p2),
                6.0,
            ))?;
            sk.add_constraint(SketchConstraint::Distance(
                PointHandle::Point(p1),
                PointHandle::Point(p2),
                8.0,
            ))?;
            sk.add_constraint(SketchConstraint::Distance(
                PointHandle::Point(p2),
                PointHandle::Point(drag_target),
                0.0,
            ))?;
            Ok((sk, p0, p1, p2))
        };

        let (mut sk_unguarded, _, _, p2_u) = build_dragged_point_triangle()?;
        assert!(CompiledSketchSystem::compile(&sk_unguarded)?.can_delegate_to_cadr(&sk_unguarded));
        let unguarded_cfg = SketchSolverConfig {
            prevent_flips: false,
            ..SketchSolverConfig::default()
        };
        let _ = solve_sketch::<CpuRuntime>(&mut sk_unguarded, &client, DType::F64, &unguarded_cfg)?;
        assert!(
            sk_unguarded.get_point(p2_u)?.xy[1] < 0.0,
            "expected unguarded aggressive drag to flip across baseline"
        );

        // Guarded solve_via_cadr must preserve initial CCW orientation branch.
        let (mut sk_guarded, p0, p1, p2) = build_dragged_point_triangle()?;
        let guarded_cfg = SketchSolverConfig::default();
        assert!(guarded_cfg.prevent_flips);
        let _ = solve_sketch::<CpuRuntime>(&mut sk_guarded, &client, DType::F64, &guarded_cfg)?;
        let a = sk_guarded.get_point(p0)?.xy;
        let b = sk_guarded.get_point(p1)?.xy;
        let c = sk_guarded.get_point(p2)?.xy;
        assert!(
            c[1] > 0.0,
            "expected guarded vertex to stay above y = 0, got {}",
            c[1]
        );
        assert_eq!(orient2d(a, b, c)?, Orientation::Positive);

        // Coincident-connected Line triangle also preserves CCW orientation via solve_via_cadr.
        let mut sk_lines = Sketch2d::xy();
        let l0 = sk_lines.add_line([0.0, 0.0], [10.0, 0.0], true, false)?;
        let l1 = sk_lines.add_line([10.0, 0.0], [5.0, 3.0], false, false)?;
        let l2 = sk_lines.add_line([5.0, 3.0], [0.0, 0.0], false, false)?;
        let drag_line_target = sk_lines.add_point([3.6, -6.0], true, false)?;
        sk_lines.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentEnd(l0),
            PointHandle::SegmentStart(l1),
        ))?;
        sk_lines.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentEnd(l1),
            PointHandle::SegmentStart(l2),
        ))?;
        sk_lines.add_constraint(SketchConstraint::Coincident(
            PointHandle::SegmentEnd(l2),
            PointHandle::SegmentStart(l0),
        ))?;
        sk_lines.add_constraint(SketchConstraint::Distance(
            PointHandle::SegmentStart(l1),
            PointHandle::SegmentEnd(l1),
            8.0,
        ))?;
        sk_lines.add_constraint(SketchConstraint::Distance(
            PointHandle::SegmentStart(l2),
            PointHandle::SegmentEnd(l2),
            6.0,
        ))?;
        sk_lines.add_constraint(SketchConstraint::Distance(
            PointHandle::SegmentEnd(l1),
            PointHandle::Point(drag_line_target),
            0.0,
        ))?;
        assert!(CompiledSketchSystem::compile(&sk_lines)?.can_delegate_to_cadr(&sk_lines));
        let _ = solve_sketch::<CpuRuntime>(&mut sk_lines, &client, DType::F64, &guarded_cfg)?;
        let apex = sk_lines.resolve_point_handle(PointHandle::SegmentEnd(l1))?;
        assert!(apex[1] > 0.0);
        assert_eq!(
            orient2d([0.0, 0.0], [10.0, 0.0], apex)?,
            Orientation::Positive
        );

        // Near-baseline valid triangle converges to exact positive solution [3.6, 4.8].
        let mut sk_well = Sketch2d::xy();
        let wa = sk_well.add_point([0.0, 0.0], true, false)?;
        let wb = sk_well.add_point([10.0, 0.0], true, false)?;
        let wc = sk_well.add_point([3.6, 0.2], false, false)?;
        sk_well.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(wa),
            PointHandle::Point(wc),
            6.0,
        ))?;
        sk_well.add_constraint(SketchConstraint::Distance(
            PointHandle::Point(wb),
            PointHandle::Point(wc),
            8.0,
        ))?;
        let rep = solve_sketch::<CpuRuntime>(&mut sk_well, &client, DType::F64, &guarded_cfg)?;
        assert_eq!(rep.status, ConstraintStatus::WellConstrained);
        assert!(dist2(sk_well.get_point(wc)?.xy, [3.6, 4.8]) < 1e-9);
        Ok(())
    }

    #[test]
    fn driven_constraint_skipped_by_solver_and_updates_measured_value() -> Result<(), SketchError> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let mut sk = Sketch2d::xy();
        let p0 = sk.add_point([0.0, 0.0], true, false)?;
        let p1 = sk.add_point([3.0, 4.0], false, false)?;
        sk.add_constraint(SketchConstraint::HorizontalDistance(
            PointHandle::Point(p0),
            PointHandle::Point(p1),
            6.0,
        ))?;
        let driven_vy = sk.add_constraint_with_meta(
            SketchConstraint::VerticalDistance(
                PointHandle::Point(p0),
                PointHandle::Point(p1),
                99.0,
            ),
            true,
            None,
        )?;
        let driven_dist = sk.add_constraint_with_meta(
            SketchConstraint::Distance(PointHandle::Point(p0), PointHandle::Point(p1), 1.0),
            true,
            Some("diag".to_owned()),
        )?;

        let rep = solve_sketch::<CpuRuntime>(
            &mut sk,
            &client,
            DType::F64,
            &SketchSolverConfig::default(),
        )?;
        assert_eq!(rep.status, ConstraintStatus::UnderConstrained { dof: 1 });
        assert!(rep.residual_norm < 1e-8);
        let p1_xy = sk.get_point(p1)?.xy;
        assert!((p1_xy[0] - 6.0).abs() < 1e-8);
        // Driven vertical constraint must not pull Y away from 4.0.
        assert!((p1_xy[1] - 4.0).abs() < 1e-8);

        if let SketchConstraint::VerticalDistance(_, _, v) =
            sk.get_constraint(driven_vy)?.constraint
        {
            assert!((v - 4.0).abs() < 1e-8, "measured VerticalDistance={v}");
        } else {
            return Err(SketchError::InvalidOperation(
                "expected VerticalDistance".to_owned(),
            ));
        }
        if let SketchConstraint::Distance(_, _, d) = sk.get_constraint(driven_dist)?.constraint {
            assert!(
                (d - 6.0_f64.hypot(4.0)).abs() < 1e-8,
                "measured Distance={d}"
            );
        } else {
            return Err(SketchError::InvalidOperation(
                "expected Distance".to_owned(),
            ));
        }

        // Switching to driving must enforce the target VerticalDistance.
        sk.set_constraint_driven(driven_vy, false)?;
        sk.set_constraint_value(driven_vy, 8.0)?;
        let rep2 = solve_sketch::<CpuRuntime>(
            &mut sk,
            &client,
            DType::F64,
            &SketchSolverConfig::default(),
        )?;
        assert_eq!(rep2.status, ConstraintStatus::WellConstrained);
        assert!(rep2.residual_norm < 1e-8);
        assert!((sk.get_point(p1)?.xy[1] - 8.0).abs() < 1e-8);
        if let SketchConstraint::Distance(_, _, d2) = sk.get_constraint(driven_dist)?.constraint {
            assert!(
                (d2 - 10.0).abs() < 1e-8,
                "expected 6-8-10 hypotenuse, got {d2}"
            );
        }
        Ok(())
    }

    #[test]
    fn horizontal_vertical_distance_and_diameter_solve_accurately() -> Result<(), SketchError> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let mut sk = Sketch2d::xy();
        let origin = sk.add_point([1.0, 2.0], true, false)?;
        let corner = sk.add_point([4.0, 5.0], false, false)?;
        let circ = sk.add_circle([0.0, 0.0], 2.0, false, false)?;
        let slot = sk.add_slot([0.0, 0.0], [5.0, 0.0], 1.0, false, false)?;
        let poly = sk.add_polygon([2.0, 2.0], 2.0, 6, 0.0, false, false)?;

        sk.add_constraint(SketchConstraint::HorizontalDistance(
            PointHandle::Point(origin),
            PointHandle::Point(corner),
            7.5,
        ))?;
        sk.add_constraint(SketchConstraint::VerticalDistance(
            PointHandle::Point(origin),
            PointHandle::Point(corner),
            4.25,
        ))?;
        sk.add_constraint(SketchConstraint::Diameter(circ, 10.0))?;
        sk.add_constraint(SketchConstraint::Diameter(slot, 3.0))?;
        sk.add_constraint(SketchConstraint::Diameter(poly, 8.0))?;

        let rep = solve_sketch::<CpuRuntime>(
            &mut sk,
            &client,
            DType::F64,
            &SketchSolverConfig::default(),
        )?;
        assert!(rep.residual_norm < 1e-8);
        let c_xy = sk.get_point(corner)?.xy;
        assert!((c_xy[0] - 8.5).abs() < 1e-8);
        assert!((c_xy[1] - 6.25).abs() < 1e-8);
        if let SketchSegmentKind::Circle { radius, .. } = sk.get_segment(circ)?.kind {
            assert!((radius - 5.0).abs() < 1e-8);
        }
        if let SketchSegmentKind::Slot { radius, .. } = sk.get_segment(slot)?.kind {
            assert!((radius - 1.5).abs() < 1e-8);
        }
        if let SketchSegmentKind::Polygon { radius, .. } = sk.get_segment(poly)?.kind {
            assert!((radius - 4.0).abs() < 1e-8);
        }
        Ok(())
    }
}
