//! Parametric design study runner dispatching Latin Hypercube DOE, NSGA-II, and SLSQP.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use solvr::optimize::{
    Bounds, ConstrainedOptions, Constraint, ConstraintType, EvalStatus, LatinHypercubeOptions,
    MultiObjEval, Nsga2Options, SlsqpAlgorithms, latin_hypercube, nsga2,
};

use crate::evaluator::{StudyEvaluator, fill_slice_key};
use crate::spec::{
    CandidateMetrics, CandidateStatus, DesignCandidate, StudyError, StudyGoal, StudyMethod,
    StudyResult, StudySpec,
};

/// Default seed used for the initial Latin Hypercube warm-start in [`StudyMethod::Slsqp`].
const SLSQP_WARM_START_SEED: u64 = 42;

/// Executes a parametric design study or optimization run according to `spec`.
///
/// Validates `spec`, dispatches to Latin Hypercube Sampling, NSGA-II, or SLSQP, records all unique
/// evaluated candidates with deterministic Pareto ranks and crowding distances, and checks
/// `cancel` cooperatively between evaluations.
pub fn run_study<E: StudyEvaluator>(
    spec: &StudySpec,
    evaluator: &mut E,
    cancel: Option<&AtomicBool>,
) -> Result<StudyResult, StudyError> {
    check_cancelled(cancel)?;
    spec.validate()?;

    let lower: Vec<f64> = spec.variables.iter().map(|v| v.lower).collect();
    let upper: Vec<f64> = spec.variables.iter().map(|v| v.upper).collect();

    let mut tracker = StudyTracker::new(spec, evaluator);

    match spec.method {
        StudyMethod::LatinHypercube { n_samples, seed } => {
            let options = LatinHypercubeOptions {
                n_samples,
                seed,
                centered: false,
                maximin_iters: 50,
            };
            let samples = latin_hypercube(&lower, &upper, &options)
                .map_err(|e| StudyError::Optimizer(e.to_string()))?;

            for sample in &samples {
                check_cancelled(cancel)?;
                let _ = tracker.evaluate_slice(sample);
            }
        }
        StudyMethod::Nsga2 {
            pop_size,
            generations,
            seed,
        } => {
            let options = Nsga2Options {
                pop_size,
                generations,
                seed,
                ..Nsga2Options::default()
            };
            let mut cancelled = false;

            let nsga_res = nsga2(
                |x| {
                    if is_cancelled(cancel) {
                        cancelled = true;
                        return EvalStatus::InfeasibleDomain;
                    }
                    let Some(metrics) = tracker.evaluate_slice(x) else {
                        return EvalStatus::InfeasibleDomain;
                    };
                    let objectives: Vec<f64> = spec
                        .objectives
                        .iter()
                        .map(|goal| goal.signed_value(&metrics))
                        .collect();
                    let constraint_violation = spec.total_constraint_violation(&metrics);
                    EvalStatus::Feasible(MultiObjEval {
                        objectives,
                        constraint_violation,
                    })
                },
                &lower,
                &upper,
                &options,
            );

            if cancelled || is_cancelled(cancel) {
                return Err(StudyError::Cancelled);
            }
            nsga_res.map_err(|e| StudyError::Optimizer(e.to_string()))?;
        }
        StudyMethod::Slsqp { max_iter } => {
            run_slsqp(spec, &mut tracker, &lower, &upper, max_iter, cancel)?;
        }
    }

    Ok(tracker.into_result())
}

/// Runs LHS warm-start followed by bounded SLSQP on `CpuClient` (`DType::F64`).
fn run_slsqp<E: StudyEvaluator>(
    spec: &StudySpec,
    tracker: &mut StudyTracker<'_, E>,
    lower: &[f64],
    upper: &[f64],
    max_iter: usize,
    cancel: Option<&AtomicBool>,
) -> Result<(), StudyError> {
    let dim = lower.len();
    let warm_samples = (2 * dim).max(4);
    let lhs_opts = LatinHypercubeOptions {
        n_samples: warm_samples,
        seed: SLSQP_WARM_START_SEED,
        centered: false,
        maximin_iters: 25,
    };
    let warm_pts = latin_hypercube(lower, upper, &lhs_opts)
        .map_err(|e| StudyError::Optimizer(e.to_string()))?;

    let mut best_feasible_start: Option<(f64, Vec<f64>)> = None;
    let mut best_infeasible_start: Option<(f64, Vec<f64>)> = None;

    for pt in &warm_pts {
        check_cancelled(cancel)?;
        if let Some(metrics) = tracker.evaluate_slice(pt) {
            let cv = spec.total_constraint_violation(&metrics);
            let obj = spec.objectives[0].signed_value(&metrics);
            if cv <= 0.0 {
                let replace = best_feasible_start
                    .as_ref()
                    .is_none_or(|(prev_obj, _)| obj < *prev_obj);
                if replace {
                    best_feasible_start = Some((obj, pt.clone()));
                }
            } else {
                let replace = best_infeasible_start
                    .as_ref()
                    .is_none_or(|(prev_cv, _)| cv < *prev_cv);
                if replace {
                    best_infeasible_start = Some((cv, pt.clone()));
                }
            }
        }
    }

    let x0_vec = best_feasible_start
        .map(|(_, x)| x)
        .or_else(|| best_infeasible_start.map(|(_, x)| x))
        .unwrap_or_else(|| {
            lower
                .iter()
                .zip(upper.iter())
                .map(|(&lo, &hi)| 0.5 * (lo + hi))
                .collect()
        });

    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());

    // Normalize design variables to [0, 1]^dim and scale objective/constraints to O(1)
    // so mixed-unit CAD/FEA metrics (kg, MPa, mm) are well-conditioned for SLSQP.
    let spans: Vec<f64> = lower
        .iter()
        .zip(upper.iter())
        .map(|(&lo, &hi)| (hi - lo).max(1e-12))
        .collect();
    let u0_vec: Vec<f64> = x0_vec
        .iter()
        .zip(lower.iter().zip(spans.iter()))
        .map(|(&v, (&lo, &span))| ((v - lo) / span).clamp(0.0, 1.0))
        .collect();
    let u_lower = vec![0.0_f64; dim];
    let u_upper = vec![1.0_f64; dim];

    let Some(&objective_goal) = spec.objectives.first() else {
        return Err(StudyError::InvalidSpec(
            "study must define at least one objective".to_string(),
        ));
    };
    let obj_scale = tracker
        .evaluate_slice(&x0_vec)
        .map(|m| objective_goal.signed_value(&m).abs())
        .filter(|v| v.is_finite() && *v > 1e-9)
        .unwrap_or(1.0);
    let constraint_scales: Vec<f64> = spec
        .constraints
        .iter()
        .map(|c| c.bound.limit().abs().max(1.0))
        .collect();

    let x0_tensor = Tensor::<CpuRuntime>::from_slice(&u0_vec, &[dim], &device)
        .map_err(|e| StudyError::Optimizer(e.to_string()))?;
    let lower_tensor = Tensor::<CpuRuntime>::from_slice(&u_lower, &[dim], &device)
        .map_err(|e| StudyError::Optimizer(e.to_string()))?;
    let upper_tensor = Tensor::<CpuRuntime>::from_slice(&u_upper, &[dim], &device)
        .map_err(|e| StudyError::Optimizer(e.to_string()))?;

    let bounds = Bounds {
        lower: Some(lower_tensor),
        upper: Some(upper_tensor),
    };
    let options = ConstrainedOptions {
        max_iter,
        tol: 1e-6,
        eps: 1e-6,
        constraint_tol: 1e-6,
    };

    let shared_tracker = RefCell::new(tracker);
    let cancelled = Cell::new(false);

    let denormalize = |u_vec: &[f64]| -> Vec<f64> {
        u_vec
            .iter()
            .zip(lower.iter().zip(upper.iter()).zip(spans.iter()))
            .map(|(&u, ((&lo, &hi), &span))| (lo + u.clamp(0.0, 1.0) * span).clamp(lo, hi))
            .collect()
    };

    let ineq_fun = |u_t: &Tensor<CpuRuntime>| -> numr::error::Result<Tensor<CpuRuntime>> {
        if is_cancelled(cancel) {
            cancelled.set(true);
            return Err(numr::error::Error::Msg("study cancelled".to_string()));
        }
        let u_vec = u_t.try_to_vec::<f64>()?;
        if u_vec.len() != dim || u_vec.iter().any(|v| !v.is_finite()) {
            return Err(numr::error::Error::Msg(
                "non-finite or mismatched SLSQP iterate".to_string(),
            ));
        }
        let x_vec = denormalize(&u_vec);
        let metrics_opt = shared_tracker.borrow_mut().evaluate_slice(&x_vec);
        let margins: Vec<f64> = match metrics_opt {
            Some(metrics) => spec
                .constraints
                .iter()
                .zip(constraint_scales.iter())
                .map(|(c, &s)| c.slsqp_margin(&metrics) / s)
                .collect(),
            None => vec![-1e6; spec.constraints.len()],
        };
        Tensor::<CpuRuntime>::from_slice(&margins, &[margins.len()], &device)
    };

    let constraints = if spec.constraints.is_empty() {
        Vec::new()
    } else {
        vec![Constraint {
            kind: ConstraintType::Inequality,
            fun: &ineq_fun,
            jac: None,
        }]
    };

    let slsqp_result = client.slsqp(
        |u_t: &Tensor<CpuRuntime>| -> numr::error::Result<f64> {
            if is_cancelled(cancel) {
                cancelled.set(true);
                return Err(numr::error::Error::Msg("study cancelled".to_string()));
            }
            let u_vec = u_t.try_to_vec::<f64>()?;
            if u_vec.len() != dim || u_vec.iter().any(|v| !v.is_finite()) {
                return Err(numr::error::Error::Msg(
                    "non-finite or mismatched SLSQP iterate".to_string(),
                ));
            }
            let x_vec = denormalize(&u_vec);
            match shared_tracker.borrow_mut().evaluate_slice(&x_vec) {
                Some(metrics) => Ok(objective_goal.signed_value(&metrics) / obj_scale),
                None => Err(numr::error::Error::Msg(
                    "infeasible geometry encountered during SLSQP step".to_string(),
                )),
            }
        },
        &x0_tensor,
        &constraints,
        &bounds,
        &options,
    );

    if cancelled.get() || is_cancelled(cancel) {
        return Err(StudyError::Cancelled);
    }

    match slsqp_result {
        Ok(res) => {
            let final_u = res
                .x
                .try_to_vec::<f64>()
                .map_err(|e| StudyError::Optimizer(e.to_string()))?;
            if final_u.len() == dim && final_u.iter().all(|v| v.is_finite()) {
                let clamped = denormalize(&final_u);
                let _ = shared_tracker.borrow_mut().evaluate_slice(&clamped);
            }
            Ok(())
        }
        Err(err) => {
            let has_valid = shared_tracker
                .borrow()
                .candidates
                .iter()
                .any(|c| c.metrics.is_some());
            if has_valid {
                Ok(())
            } else {
                Err(StudyError::Optimizer(err.to_string()))
            }
        }
    }
}

/// Memoizing candidate recorder shared across study execution methods.
struct StudyTracker<'a, E: StudyEvaluator> {
    spec: &'a StudySpec,
    evaluator: &'a mut E,
    cache: BTreeMap<Vec<u64>, usize>,
    scratch_key: Vec<u64>,
    candidates: Vec<DesignCandidate>,
    infeasible_geometry_count: usize,
    total_evaluations: usize,
}

impl<'a, E: StudyEvaluator> StudyTracker<'a, E> {
    fn new(spec: &'a StudySpec, evaluator: &'a mut E) -> Self {
        Self {
            spec,
            evaluator,
            cache: BTreeMap::new(),
            scratch_key: Vec::with_capacity(spec.variables.len()),
            candidates: Vec::new(),
            infeasible_geometry_count: 0,
            total_evaluations: 0,
        }
    }

    fn evaluate_slice(&mut self, values: &[f64]) -> Option<CandidateMetrics> {
        fill_slice_key(&mut self.scratch_key, values);
        if let Some(&idx) = self.cache.get(self.scratch_key.as_slice()) {
            return self.candidates.get(idx).and_then(|c| c.metrics);
        }

        let mut params = BTreeMap::new();
        for (var, &val) in self.spec.variables.iter().zip(values.iter()) {
            params.insert(var.name.clone(), val);
        }

        self.total_evaluations += 1;
        let eval_res = self.evaluator.evaluate(&params);
        let id = self.candidates.len();

        let (metrics, status) = match eval_res {
            Ok(m) if m.is_finite() => {
                let total_violation = self.spec.total_constraint_violation(&m);
                let status = if total_violation <= 0.0 {
                    CandidateStatus::Feasible
                } else {
                    CandidateStatus::ConstraintViolated { total_violation }
                };
                (Some(m), status)
            }
            Ok(_) => {
                self.infeasible_geometry_count += 1;
                (
                    None,
                    CandidateStatus::InfeasibleGeometry {
                        reason: "evaluator returned non-finite metrics".to_string(),
                    },
                )
            }
            Err(reason) => {
                self.infeasible_geometry_count += 1;
                (None, CandidateStatus::InfeasibleGeometry { reason })
            }
        };

        self.candidates.push(DesignCandidate {
            id,
            params,
            metrics,
            status,
            pareto_rank: None,
            crowding_distance: None,
        });
        self.cache.insert(self.scratch_key.clone(), id);
        metrics
    }

    fn into_result(mut self) -> StudyResult {
        assign_pareto_ranks_and_crowding(&mut self.candidates, self.spec);

        let mut pareto_front: Vec<DesignCandidate> = self
            .candidates
            .iter()
            .filter(|c| matches!(c.status, CandidateStatus::Feasible) && c.pareto_rank == Some(0))
            .cloned()
            .collect();

        if let Some(first_goal) = self.spec.objectives.first().copied() {
            pareto_front.sort_by(|a, b| compare_candidates_by_goal(a, b, first_goal));
        }

        let best_feasible = self
            .spec
            .objectives
            .first()
            .copied()
            .and_then(|first_goal| {
                self.candidates
                    .iter()
                    .filter(|c| matches!(c.status, CandidateStatus::Feasible))
                    .min_by(|a, b| compare_candidates_by_goal(a, b, first_goal))
                    .cloned()
            });

        StudyResult {
            candidates: self.candidates,
            pareto_front,
            best_feasible,
            infeasible_geometry_count: self.infeasible_geometry_count,
            total_evaluations: self.total_evaluations,
            cancelled: false,
        }
    }
}

#[inline]
fn candidate_goal_value(candidate: &DesignCandidate, goal: StudyGoal) -> f64 {
    candidate
        .metrics
        .map_or(f64::INFINITY, |m| goal.signed_value(&m))
}

#[inline]
fn compare_candidates_by_goal(
    a: &DesignCandidate,
    b: &DesignCandidate,
    goal: StudyGoal,
) -> std::cmp::Ordering {
    candidate_goal_value(a, goal)
        .total_cmp(&candidate_goal_value(b, goal))
        .then_with(|| a.id.cmp(&b.id))
}

/// Constrained domination predicate (Deb et al., 2002) with non-fatal geometry infeasibility.
fn candidate_dominates(a: &DesignCandidate, b: &DesignCandidate, spec: &StudySpec) -> bool {
    match (&a.status, &b.status) {
        (CandidateStatus::InfeasibleGeometry { .. }, _) => false,
        (_, CandidateStatus::InfeasibleGeometry { .. }) => true,
        (CandidateStatus::Feasible, CandidateStatus::ConstraintViolated { .. }) => true,
        (CandidateStatus::ConstraintViolated { .. }, CandidateStatus::Feasible) => false,
        (
            CandidateStatus::ConstraintViolated {
                total_violation: va,
            },
            CandidateStatus::ConstraintViolated {
                total_violation: vb,
            },
        ) => va < vb,
        (CandidateStatus::Feasible, CandidateStatus::Feasible) => {
            let (Some(ma), Some(mb)) = (a.metrics, b.metrics) else {
                return false;
            };
            let mut strictly_better = false;
            for &goal in &spec.objectives {
                let fa = goal.signed_value(&ma);
                let fb = goal.signed_value(&mb);
                if fa > fb {
                    return false;
                }
                if fa < fb {
                    strictly_better = true;
                }
            }
            strictly_better
        }
    }
}

/// Assigns fast non-dominated sorting ranks and NSGA-II crowding distances to all candidates.
fn assign_pareto_ranks_and_crowding(candidates: &mut [DesignCandidate], spec: &StudySpec) {
    let n = candidates.len();
    if n == 0 {
        return;
    }

    let mut domination_count = vec![0usize; n];
    let mut dominated_sets = vec![Vec::<usize>::new(); n];
    let mut fronts: Vec<Vec<usize>> = Vec::new();
    let mut first_front = Vec::new();

    for p in 0..n {
        for q in (p + 1)..n {
            if candidate_dominates(&candidates[p], &candidates[q], spec) {
                dominated_sets[p].push(q);
                domination_count[q] += 1;
            } else if candidate_dominates(&candidates[q], &candidates[p], spec) {
                dominated_sets[q].push(p);
                domination_count[p] += 1;
            }
        }
        if domination_count[p] == 0 {
            candidates[p].pareto_rank = Some(0);
            first_front.push(p);
        }
    }

    if first_front.is_empty() {
        return;
    }
    fronts.push(first_front);

    let mut rank = 0usize;
    while rank < fronts.len() {
        let mut next_front = Vec::new();
        for &p in &fronts[rank] {
            for &q in &dominated_sets[p] {
                domination_count[q] = domination_count[q].saturating_sub(1);
                if domination_count[q] == 0 {
                    candidates[q].pareto_rank = Some(rank + 1);
                    next_front.push(q);
                }
            }
        }
        rank += 1;
        if !next_front.is_empty() {
            fronts.push(next_front);
        }
    }

    let mut order = Vec::new();
    for front in &fronts {
        let len = front.len();
        for &idx in front {
            candidates[idx].crowding_distance = Some(0.0);
        }
        if len <= 2 {
            for &idx in front {
                candidates[idx].crowding_distance = Some(f64::INFINITY);
            }
            continue;
        }
        for &goal in &spec.objectives {
            order.clear();
            order.extend_from_slice(front);
            order.sort_by(|&a, &b| {
                candidate_goal_value(&candidates[a], goal)
                    .total_cmp(&candidate_goal_value(&candidates[b], goal))
                    .then_with(|| a.cmp(&b))
            });

            let first_idx = order[0];
            let last_idx = order[len - 1];
            candidates[first_idx].crowding_distance = Some(f64::INFINITY);
            candidates[last_idx].crowding_distance = Some(f64::INFINITY);

            let f_min = candidate_goal_value(&candidates[first_idx], goal);
            let f_max = candidate_goal_value(&candidates[last_idx], goal);
            let range = f_max - f_min;
            if !range.is_finite() || range <= 0.0 {
                continue;
            }

            for triple in order.windows(3) {
                let prev_f = candidate_goal_value(&candidates[triple[0]], goal);
                let next_f = candidate_goal_value(&candidates[triple[2]], goal);
                if prev_f.is_finite() && next_f.is_finite() {
                    let cur = candidates[triple[1]].crowding_distance.unwrap_or(0.0);
                    candidates[triple[1]].crowding_distance = Some(cur + (next_f - prev_f) / range);
                }
            }
        }
    }
}

#[inline]
fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

#[inline]
fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), StudyError> {
    if is_cancelled(cancel) {
        return Err(StudyError::Cancelled);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use calibr_features::EvaluatorConfig;
    use calibr_model::CstDocument;

    use super::*;
    use crate::evaluator::{CadFeaEvaluator, apply_candidate_to_document};
    use crate::spec::{ConstraintBound, StudyConstraint, StudyGoal, StudyMetric, StudyVariable};

    const BEAM_LENGTH_MM: f64 = 100.0;
    const TIP_LOAD_N: f64 = 500.0;
    const STEEL_E_MPA: f64 = 210_000.0;
    const STEEL_DENSITY_KG_M3: f64 = 7850.0;
    const STEEL_YIELD_MPA: f64 = 250.0;

    /// Analytical Euler-Bernoulli cantilever beam evaluator with optional 20% deterministic
    /// injected `InfeasibleGeometry` failures.
    struct AnalyticalCantileverEvaluator {
        inject_infeasible_20pct: bool,
        call_count: usize,
    }

    impl AnalyticalCantileverEvaluator {
        fn new(inject_infeasible_20pct: bool) -> Self {
            Self {
                inject_infeasible_20pct,
                call_count: 0,
            }
        }

        fn deterministic_fail_bucket(b: f64, h: f64) -> u64 {
            // SplitMix64 mix of quantized millimeter coordinates (0.05 mm buckets)
            let bx = (b * 20.0).round() as u64;
            let hy = (h * 20.0).round() as u64;
            let mut z = bx
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(hy.wrapping_mul(0xbf58_476d_1ce4_e5b9));
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) % 5
        }
    }

    impl StudyEvaluator for AnalyticalCantileverEvaluator {
        fn evaluate(&mut self, params: &BTreeMap<String, f64>) -> Result<CandidateMetrics, String> {
            self.call_count += 1;
            let Some(&b) = params.get("width") else {
                return Err("missing parameter 'width'".to_string());
            };
            let Some(&h) = params.get("height") else {
                return Err("missing parameter 'height'".to_string());
            };
            if b <= 0.0 || h <= 0.0 {
                return Err("non-positive beam cross-section".to_string());
            }

            if self.inject_infeasible_20pct && Self::deterministic_fail_bucket(b, h) == 0 {
                return Err("injected deterministic geometry failure (20% rate)".to_string());
            }

            let l = BEAM_LENGTH_MM;
            let volume_mm3 = b * h * l;
            let surface_area_mm2 = 2.0 * (b * h + b * l + h * l);
            let mass_kg = volume_mm3 * STEEL_DENSITY_KG_M3 * 1e-9;

            // I = b * h^3 / 12
            let i_mm4 = b * h * h * h / 12.0;
            // sigma_max = (F * L) * (h / 2) / I = 6 * F * L / (b * h^2)
            let max_von_mises_mpa = 6.0 * TIP_LOAD_N * l / (b * h * h);
            // delta_max = F * L^3 / (3 * E * I)
            let max_displacement_mm = TIP_LOAD_N * l * l * l / (3.0 * STEEL_E_MPA * i_mm4);
            let min_fos = (STEEL_YIELD_MPA / max_von_mises_mpa).min(99.9);

            Ok(CandidateMetrics {
                mass_kg,
                max_von_mises_mpa,
                max_displacement_mm,
                min_fos,
                volume_mm3,
                surface_area_mm2,
            })
        }
    }

    fn cantilever_variables() -> Vec<StudyVariable> {
        vec![
            StudyVariable {
                name: "width".to_string(),
                lower: 5.0,
                upper: 25.0,
                unit: "mm".to_string(),
            },
            StudyVariable {
                name: "height".to_string(),
                lower: 8.0,
                upper: 30.0,
                unit: "mm".to_string(),
            },
        ]
    }

    fn cantilever_constraints() -> Vec<StudyConstraint> {
        vec![
            StudyConstraint {
                metric: StudyMetric::MinFactorOfSafety,
                bound: ConstraintBound::GreaterOrEqual(2.0),
            },
            StudyConstraint {
                metric: StudyMetric::MaxDisplacementMm,
                bound: ConstraintBound::LessOrEqual(0.5),
            },
        ]
    }

    #[test]
    fn cantilever_nsga2_single_and_bi_objective_with_20pct_infeasible_geometry()
    -> Result<(), Box<dyn std::error::Error>> {
        // Analytical minimum mass at b* = 5 mm, h* = sqrt(480) = 21.9089023 mm:
        let analytical_opt_mass_kg =
            5.0 * 480.0_f64.sqrt() * BEAM_LENGTH_MM * STEEL_DENSITY_KG_M3 * 1e-9;

        // 1) Single-objective Minimize(MassKg) with 20% injected geometry failures
        let single_spec = StudySpec {
            name: "Cantilever Min Mass NSGA-II".to_string(),
            variables: cantilever_variables(),
            objectives: vec![StudyGoal::Minimize(StudyMetric::MassKg)],
            constraints: cantilever_constraints(),
            method: StudyMethod::Nsga2 {
                pop_size: 40,
                generations: 40,
                seed: 7,
            },
            yield_strength_mpa: STEEL_YIELD_MPA,
            density_kg_m3: STEEL_DENSITY_KG_M3,
        };
        let mut single_eval = AnalyticalCantileverEvaluator::new(true);
        let single_res = run_study(&single_spec, &mut single_eval, None)?;

        assert!(!single_res.cancelled);
        assert!(single_res.infeasible_geometry_count > 0);
        assert!(!single_res.pareto_front.is_empty());

        let Some(best) = single_res.best_feasible else {
            return Err("expected feasible NSGA-II solution".into());
        };
        let Some(best_m) = best.metrics else {
            return Err("expected metrics on best feasible solution".into());
        };
        assert!(best_m.min_fos >= 2.0 - 1e-9);
        assert!(best_m.max_displacement_mm <= 0.5 + 1e-9);
        assert!(
            (best_m.mass_kg - analytical_opt_mass_kg).abs() / analytical_opt_mass_kg < 0.05,
            "NSGA-II mass {} kg too far from analytical optimum {} kg",
            best_m.mass_kg,
            analytical_opt_mass_kg
        );

        // 2) Bi-objective (Minimize(MassKg), Minimize(MaxDisplacementMm)) with 20% injected failures
        let bi_spec = StudySpec {
            name: "Cantilever Bi-Objective NSGA-II".to_string(),
            variables: cantilever_variables(),
            objectives: vec![
                StudyGoal::Minimize(StudyMetric::MassKg),
                StudyGoal::Minimize(StudyMetric::MaxDisplacementMm),
            ],
            constraints: cantilever_constraints(),
            method: StudyMethod::Nsga2 {
                pop_size: 48,
                generations: 45,
                seed: 19,
            },
            yield_strength_mpa: STEEL_YIELD_MPA,
            density_kg_m3: STEEL_DENSITY_KG_M3,
        };
        let mut bi_eval = AnalyticalCantileverEvaluator::new(true);
        let bi_res = run_study(&bi_spec, &mut bi_eval, None)?;

        assert!(bi_res.infeasible_geometry_count > 0);
        assert!(bi_res.pareto_front.len() >= 5);

        for cand in &bi_res.pareto_front {
            assert_eq!(cand.status, CandidateStatus::Feasible);
            assert_eq!(cand.pareto_rank, Some(0));
            let Some(m) = cand.metrics else {
                return Err("Pareto candidate missing metrics".into());
            };
            assert!(m.min_fos >= 2.0 - 1e-9);
            assert!(m.max_displacement_mm <= 0.5 + 1e-9);
        }

        // Front is sorted ascending by MassKg, so MaxDisplacementMm must be non-increasing.
        for pair in bi_res.pareto_front.windows(2) {
            let (Some(m0), Some(m1)) = (pair[0].metrics, pair[1].metrics) else {
                return Err("Pareto candidate missing metrics".into());
            };
            assert!(m0.mass_kg <= m1.mass_kg + 1e-12);
            assert!(m0.max_displacement_mm >= m1.max_displacement_mm - 1e-12);
        }

        let Some(first_front_m) = bi_res.pareto_front.first().and_then(|c| c.metrics) else {
            return Err("empty Pareto front".into());
        };
        assert!(
            (first_front_m.mass_kg - analytical_opt_mass_kg).abs() / analytical_opt_mass_kg < 0.05
        );

        Ok(())
    }

    #[test]
    fn cantilever_slsqp_converges_to_minimum_mass_feasible_design()
    -> Result<(), Box<dyn std::error::Error>> {
        let analytical_b = 5.0;
        let analytical_h = 480.0_f64.sqrt();
        let analytical_opt_mass_kg =
            analytical_b * analytical_h * BEAM_LENGTH_MM * STEEL_DENSITY_KG_M3 * 1e-9;

        let spec = StudySpec {
            name: "Cantilever Min Mass SLSQP".to_string(),
            variables: cantilever_variables(),
            objectives: vec![StudyGoal::Minimize(StudyMetric::MassKg)],
            constraints: cantilever_constraints(),
            method: StudyMethod::Slsqp { max_iter: 60 },
            yield_strength_mpa: STEEL_YIELD_MPA,
            density_kg_m3: STEEL_DENSITY_KG_M3,
        };
        let mut eval = AnalyticalCantileverEvaluator::new(false);
        let res = run_study(&spec, &mut eval, None)?;

        assert!(!res.cancelled);
        assert_eq!(res.infeasible_geometry_count, 0);

        let Some(best) = res.best_feasible else {
            return Err("expected feasible SLSQP solution".into());
        };
        let Some(m) = best.metrics else {
            return Err("expected metrics on SLSQP solution".into());
        };
        let Some(&b) = best.params.get("width") else {
            return Err("missing width".into());
        };
        let Some(&h) = best.params.get("height") else {
            return Err("missing height".into());
        };

        assert!((5.0 - 1e-6..=25.0 + 1e-6).contains(&b));
        assert!((8.0 - 1e-6..=30.0 + 1e-6).contains(&h));
        assert!(m.min_fos >= 2.0 - 1e-4, "min_fos = {}", m.min_fos);
        assert!(
            m.max_displacement_mm <= 0.5 + 1e-4,
            "disp = {}",
            m.max_displacement_mm
        );
        assert!(
            (m.mass_kg - analytical_opt_mass_kg).abs() / analytical_opt_mass_kg < 0.02,
            "SLSQP mass {} kg vs analytical {} kg (b={b}, h={h})",
            m.mass_kg,
            analytical_opt_mass_kg
        );

        Ok(())
    }

    #[test]
    fn latin_hypercube_samples_and_ranks_pareto_front() -> Result<(), Box<dyn std::error::Error>> {
        let spec = StudySpec {
            name: "Cantilever LHS DOE".to_string(),
            variables: cantilever_variables(),
            objectives: vec![
                StudyGoal::Minimize(StudyMetric::MassKg),
                StudyGoal::Minimize(StudyMetric::MaxDisplacementMm),
            ],
            constraints: cantilever_constraints(),
            method: StudyMethod::LatinHypercube {
                n_samples: 24,
                seed: 123,
            },
            yield_strength_mpa: STEEL_YIELD_MPA,
            density_kg_m3: STEEL_DENSITY_KG_M3,
        };
        let mut eval = AnalyticalCantileverEvaluator::new(false);
        let res = run_study(&spec, &mut eval, None)?;

        assert_eq!(res.total_evaluations, 24);
        assert_eq!(res.candidates.len(), 24);
        assert!(!res.pareto_front.is_empty());
        assert!(res.best_feasible.is_some());
        Ok(())
    }

    #[test]
    fn cancellation_stops_study_cleanly() {
        let cancel = Arc::new(AtomicBool::new(true));

        for method in [
            StudyMethod::LatinHypercube {
                n_samples: 10,
                seed: 1,
            },
            StudyMethod::Nsga2 {
                pop_size: 8,
                generations: 5,
                seed: 1,
            },
            StudyMethod::Slsqp { max_iter: 10 },
        ] {
            let spec = StudySpec {
                name: "Cancelled Study".to_string(),
                variables: cantilever_variables(),
                objectives: vec![StudyGoal::Minimize(StudyMetric::MassKg)],
                constraints: cantilever_constraints(),
                method,
                yield_strength_mpa: STEEL_YIELD_MPA,
                density_kg_m3: STEEL_DENSITY_KG_M3,
            };
            let mut eval = AnalyticalCantileverEvaluator::new(false);
            let res = run_study(&spec, &mut eval, Some(cancel.as_ref()));
            assert!(matches!(res, Err(StudyError::Cancelled)));
            assert_eq!(eval.call_count, 0);
        }
    }

    #[test]
    fn memoization_cache_and_apply_candidate_patch_work() -> Result<(), Box<dyn std::error::Error>>
    {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param width = 10 mm\n",
            "param height = 20 mm\n",
            "body 1 \"Beam\"\n",
        );
        let mut doc = CstDocument::parse(src)?;
        let sketches = BTreeMap::new();
        let vars = cantilever_variables();

        let mut cad_eval = CadFeaEvaluator::new(&doc, &sketches, &vars, EvaluatorConfig::default());
        let mut p = BTreeMap::new();
        p.insert("width".to_string(), 12.5);
        p.insert("height".to_string(), 22.0);

        let first = cad_eval.evaluate(&p);
        let second = cad_eval.evaluate(&p);
        assert_eq!(first, second);
        assert_eq!(cad_eval.cache_misses(), 1);
        assert_eq!(cad_eval.cache_hits(), 1);
        assert_eq!(cad_eval.cache_len(), 1);
        drop(cad_eval);

        let winning_candidate = DesignCandidate {
            id: 0,
            params: p,
            metrics: None,
            status: CandidateStatus::Feasible,
            pareto_rank: Some(0),
            crowding_distance: Some(f64::INFINITY),
        };

        let patch = apply_candidate_to_document(&doc, &vars, &winning_candidate)?;
        assert_eq!(patch.ops.len(), 2);

        let inverse = doc.apply_patch(&patch)?;
        let text = doc.to_text();
        assert!(text.contains("param width = 12.5 mm"));
        assert!(text.contains("param height = 22 mm"));

        // Verify patch is cleanly invertible
        let _ = doc.apply_patch(&inverse)?;
        assert!(doc.to_text().contains("param width = 10 mm"));
        assert!(doc.to_text().contains("param height = 20 mm"));

        Ok(())
    }
}
