//! Deterministic closed-loop CAD + FP64 FEA structural design optimization.
//!
//! Pairs real B-Rep regeneration and tetrahedral FP64 static finite-element solves
//! via [`CadFeaEvaluator`] with physics-guided warm-starting and bracketed
//! log-secant/bisection refinement to synthesize a minimal-mass valid [`CstPatch`].

use std::collections::BTreeMap;

use calibr_ai::{FeaMetricSnapshot, OptimizeGoal, OptimizeIteration, OptimizeOutcome};
use calibr_features::EvaluatorConfig;
use calibr_model::{
    ConfigId, CstDocument, CstPatch, Dimension, FeatureId, ParameterTable, PatchOp, Unit,
    parse_unit, to_unit,
};
use calibr_sketch::Sketch2d;

use crate::evaluator::{CadFeaEvaluator, FeaEvalConfig, StudyEvaluator};
use crate::spec::{CandidateMetrics, StudyVariable};

/// Maximum ratio of `target_fos` allowed for early feasibility-band convergence.
const FOS_BAND_UPPER_FACTOR: f64 = 1.10;

/// Relative bracket convergence tolerance `(x_hi - x_lo) / x_hi <= 0.02`.
const BRACKET_REL_TOL: f64 = 0.02;

/// Maximum upper expansion factor used only when a sole target variable needs > 3x growth.
const SOLE_VAR_EXTENSION_FACTOR: f64 = 5.0;

/// Configuration driving [`run_closed_loop_optimize`].
pub struct ClosedLoopConfig<'a> {
    /// Parametric B-Rep document evaluation settings.
    pub eval_config: EvaluatorConfig,
    /// Optional active FamilyTable configuration identifier.
    pub config_id: Option<ConfigId>,
    /// Linear static FP64 FEA solver, material, mesh, and BC configuration.
    pub fea_config: FeaEvalConfig<'a>,
}

/// Backing target modified by a [`DiscoveredDesignVar`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DesignVariableKind {
    /// Named top-level CST parameter (`param <name> = <expr>`).
    DocParam {
        /// Top-level parameter identifier.
        name: String,
    },
    /// Key inside a CAD feature declaration block (`feature <id> ... { <key> = <val> }`).
    FeatureParam {
        /// Target feature identifier.
        feature_id: FeatureId,
        /// Feature parameter key (e.g. `"distance"`).
        key: String,
    },
}

/// Discovered continuous sizing variable with initial value, units, and box bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveredDesignVar {
    /// Backing parameter or feature property target.
    pub kind: DesignVariableKind,
    /// Human-readable variable name reported in optimization traces.
    pub display_name: String,
    /// Internal variable identifier used inside [`CadFeaEvaluator`].
    eval_name: String,
    /// Baseline numeric magnitude expressed in [`Self::unit`].
    pub initial: f64,
    /// Inclusive lower bound (`0.5 * initial`).
    pub lower: f64,
    /// Inclusive upper bound (`3.0 * initial`).
    pub upper: f64,
    /// Unit keyword (for example `"mm"` or `""`).
    pub unit: String,
}

impl DiscoveredDesignVar {
    fn to_study_variable(&self) -> StudyVariable {
        StudyVariable {
            name: self.eval_name.clone(),
            lower: self.lower,
            upper: self.upper,
            unit: self.unit.clone(),
        }
    }

    fn to_patch_op(&self, value: f64) -> PatchOp {
        let expr = format_var_expr(value, &self.unit);
        match &self.kind {
            DesignVariableKind::DocParam { name } => PatchOp::UpsertParam {
                name: name.clone(),
                expr,
            },
            DesignVariableKind::FeatureParam { feature_id, key } => PatchOp::UpdateFeatureParam {
                feature_id: *feature_id,
                key: key.clone(),
                value: Some(expr),
            },
        }
    }
}

/// Discovers ordered sizing design variables from `doc` respecting `target_params`.
///
/// Prioritizes explicit structural sizing names (`height`, `thickness`, `wall`,
/// `rib_height`, `rib_thickness`, `width`, `radius`, `depth`) from `doc.params()`
/// and falls back to unsuppressed `Extrude`/`Pad`/`Box` feature dimensions via
/// [`PatchOp::UpdateFeatureParam`] when no sizing parameter exists in `doc.params()`.
///
/// # Errors
///
/// Returns an actionable message if explicit `target_params` match nothing or if
/// no positive finite sizing variable can be extracted from `doc`.
pub fn discover_design_variables(
    doc: &CstDocument,
    target_params: &[String],
) -> Result<Vec<DiscoveredDesignVar>, String> {
    let doc_params = doc.params();
    let raw_params: BTreeMap<String, String> = doc_params
        .iter()
        .map(|p| (p.name.clone(), p.expr.clone()))
        .collect();
    let table = ParameterTable::from_exprs_with_unit(&raw_params, doc.header().units).ok();

    let mut parsed_doc_params: Vec<(usize, String, f64, String)> = Vec::new();
    for (idx, p) in doc_params.iter().enumerate() {
        let resolved = table
            .as_ref()
            .and_then(|tbl| tbl.get(&p.name))
            .and_then(|qty| quantity_to_value_and_unit(qty, &p.expr, doc.header().units))
            .or_else(|| parse_numeric_literal(&p.expr));
        let Some((val, unit)) = resolved else {
            continue;
        };
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        parsed_doc_params.push((idx, p.name.clone(), val, unit));
    }

    if !target_params.is_empty() {
        let mut selected = Vec::new();
        for requested in target_params {
            let req_trim = requested.trim();
            if req_trim.is_empty() {
                continue;
            }
            if let Some((_, name, val, unit)) = parsed_doc_params
                .iter()
                .find(|(_, name, _, _)| name.eq_ignore_ascii_case(req_trim))
            {
                if !selected
                    .iter()
                    .any(|v: &DiscoveredDesignVar| v.display_name == *name)
                {
                    selected.push(make_doc_param_var(name.clone(), *val, unit.clone()));
                }
                continue;
            }
            if let Some(feat_var) =
                discover_feature_fallback_vars(doc, table.as_ref(), Some(req_trim))
                    .into_iter()
                    .next()
            {
                selected.push(feat_var);
            }
        }
        if selected.is_empty() {
            return Err(format!(
                "no positive finite design parameter matched target(s): {}",
                target_params.join(", ")
            ));
        }
        return Ok(selected);
    }

    let mut ranked_doc_params: Vec<(u8, usize, String, f64, String)> = parsed_doc_params
        .into_iter()
        .filter_map(|(idx, name, val, unit)| {
            sizing_param_priority(&name).map(|rank| (rank, idx, name, val, unit))
        })
        .collect();
    ranked_doc_params.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    if !ranked_doc_params.is_empty() {
        return Ok(ranked_doc_params
            .into_iter()
            .map(|(_, _, name, val, unit)| make_doc_param_var(name, val, unit))
            .collect());
    }

    let feature_vars = discover_feature_fallback_vars(doc, table.as_ref(), None);
    if !feature_vars.is_empty() {
        return Ok(feature_vars);
    }

    Err(
        "no sizing parameters (`height`, `thickness`, `wall`, `width`, `radius`) or editable Extrude/Pad/Box features found in document"
            .to_owned(),
    )
}

fn make_doc_param_var(name: String, val: f64, unit: String) -> DiscoveredDesignVar {
    let (lower, upper) = default_opt_bounds(val);
    DiscoveredDesignVar {
        kind: DesignVariableKind::DocParam { name: name.clone() },
        display_name: name.clone(),
        eval_name: name,
        initial: val,
        lower,
        upper,
        unit,
    }
}

fn discover_feature_fallback_vars(
    doc: &CstDocument,
    table: Option<&ParameterTable>,
    requested_key: Option<&str>,
) -> Vec<DiscoveredDesignVar> {
    let preferred_extrude_keys = ["distance", "depth", "thickness", "height"];
    let preferred_box_keys = ["height", "thickness", "depth", "width"];
    let mut out = Vec::new();
    let mut seq = 0usize;

    for decl in doc.features() {
        if decl.suppressed {
            continue;
        }
        let kind_lower = decl.kind.trim().to_ascii_lowercase();
        let candidate_keys: &[&str] = match kind_lower.as_str() {
            "extrude" | "pad" | "extrude_rect" => &preferred_extrude_keys,
            "box" => &preferred_box_keys,
            _ => continue,
        };
        for &key in candidate_keys {
            if let Some(req) = requested_key
                && !key.eq_ignore_ascii_case(req)
            {
                continue;
            }
            let Some(raw) = decl.params.get(key) else {
                continue;
            };
            let cleaned = raw.trim().trim_matches('"');
            let resolved = table
                .and_then(|tbl| tbl.eval_expr(cleaned).ok())
                .and_then(|qty| quantity_to_value_and_unit(qty, cleaned, doc.header().units))
                .or_else(|| parse_numeric_literal(cleaned));
            let Some((val, unit)) = resolved else {
                continue;
            };
            if !val.is_finite() || val <= 0.0 {
                continue;
            }
            let (lower, upper) = default_opt_bounds(val);
            let syn_name = unique_synthetic_param_name(doc, seq);
            seq += 1;
            out.push(DiscoveredDesignVar {
                kind: DesignVariableKind::FeatureParam {
                    feature_id: decl.id,
                    key: key.to_owned(),
                },
                display_name: format!("{} ({})", decl.name, key),
                eval_name: syn_name,
                initial: val,
                lower,
                upper,
                unit,
            });
            break;
        }
    }
    out
}

fn unique_synthetic_param_name(doc: &CstDocument, seq: usize) -> String {
    let mut idx = seq;
    loop {
        let candidate = if idx == 0 {
            "__calibr_opt_dim".to_owned()
        } else {
            format!("__calibr_opt_dim_{idx}")
        };
        if !doc.params().iter().any(|p| p.name == candidate) {
            return candidate;
        }
        idx += 1;
    }
}

fn default_opt_bounds(v0: f64) -> (f64, f64) {
    let lower = (0.5 * v0).max(1e-3);
    let upper = (3.0 * v0).max(lower + 1e-3);
    (lower, upper)
}

fn sizing_param_priority(name: &str) -> Option<u8> {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "height" => Some(0),
        "thickness" => Some(1),
        "wall" => Some(2),
        "wall_thickness" => Some(3),
        "rib_height" => Some(4),
        "rib_thickness" => Some(5),
        "flange_t" => Some(6),
        "flange_h" => Some(7),
        "width" => Some(8),
        "radius" => Some(9),
        "depth" => Some(10),
        "h" => Some(11),
        "t" => Some(12),
        "w" => Some(13),
        "r" => Some(14),
        _ => {
            if lower.contains("length")
                || lower.contains("span")
                || lower.contains("angle")
                || lower.contains("deg")
                || lower.contains("count")
            {
                return None;
            }
            if [
                "thick", "wall", "rib", "height", "flange", "width", "radius",
            ]
            .iter()
            .any(|kw| lower.contains(kw))
            {
                Some(20)
            } else {
                None
            }
        }
    }
}

/// Runs deterministic closed-loop CAD + FP64 FEA optimization on `doc`.
///
/// Every evaluation regenerates exact B-Rep geometry, builds a conforming tetrahedral
/// mesh, and solves linear elasticity in FP64 (`DType::F64`) via [`CadFeaEvaluator`].
/// Neither `doc` nor its owning state is mutated; the winning edit is returned inside
/// [`OptimizeOutcome::patch`] after validation against a cloned copy of `doc`.
///
/// # Errors
///
/// Returns an error string when `goal` is invalid, no design variable can be found,
/// baseline CAD/FEA evaluation fails, or patch validation fails.
pub fn run_closed_loop_optimize(
    doc: &CstDocument,
    sketches: &BTreeMap<String, Sketch2d>,
    goal: &OptimizeGoal,
    config: ClosedLoopConfig<'_>,
) -> Result<OptimizeOutcome, String> {
    goal.validate()?;
    let vars = discover_design_variables(doc, &goal.target_params)?;
    let primary = &vars[0];
    let max_iters = goal.clamped_iterations();

    let (working_doc, study_vars) = prepare_working_doc(doc, &vars)?;
    let mut evaluator =
        CadFeaEvaluator::new(&working_doc, sketches, &study_vars, config.eval_config)
            .with_config_id(config.config_id)
            .with_fea(config.fea_config);

    let baseline_metrics = evaluate_snapshot(&mut evaluator, &BTreeMap::new())?;
    let baseline_check = goal.check(&baseline_metrics);
    let mut history = vec![OptimizeIteration {
        iteration: 0,
        param_name: primary.display_name.clone(),
        param_value: primary.initial,
        metrics: baseline_metrics,
        feasible: baseline_check.feasible,
    }];

    if baseline_check.feasible {
        return Ok(OptimizeOutcome {
            converged: true,
            already_satisfied: true,
            iterations: 0,
            before: baseline_metrics,
            after: baseline_metrics,
            patch: None,
            history,
            target_param: Some(primary.display_name.clone()),
            param_before: Some(primary.initial),
            param_after: Some(primary.initial),
            param_unit: primary.unit.clone(),
        });
    }

    let mut evals_used = 0usize;
    let mut best_feasible_assign: Option<(BTreeMap<String, f64>, FeaMetricSnapshot)> = None;
    let mut current_assign: BTreeMap<String, f64> = vars
        .iter()
        .map(|v| (v.eval_name.clone(), v.initial))
        .collect();

    // Case 1: only mass constraint failed while stiffness/strength already satisfy goal -> shrink sizing.
    if baseline_check.fos_ok && baseline_check.disp_ok && !baseline_check.mass_ok {
        let mut x_feasible: Option<(f64, FeaMetricSnapshot)> = None;
        let mut x_too_heavy = (primary.initial, baseline_metrics);
        let max_mass = goal.max_mass_g.unwrap_or(baseline_metrics.mass_g);
        let ratio = (max_mass / baseline_metrics.mass_g.max(1e-6)).clamp(0.5, 0.95);
        let mut trial = snap_design_val(
            safe_clamp(
                primary.initial * ratio * 0.95,
                primary.lower,
                primary.initial * 0.98,
            ),
            primary.initial,
        );

        while evals_used < max_iters {
            evals_used += 1;
            current_assign.insert(primary.eval_name.clone(), trial);
            if let Ok(m) = evaluate_snapshot(&mut evaluator, &current_assign) {
                let chk = goal.check(&m);
                history.push(OptimizeIteration {
                    iteration: evals_used,
                    param_name: primary.display_name.clone(),
                    param_value: trial,
                    metrics: m,
                    feasible: chk.feasible,
                });
                if chk.feasible {
                    x_feasible = Some((trial, m));
                    best_feasible_assign = Some((current_assign.clone(), m));
                    if m.mass_g >= max_mass * 0.90
                        || (x_too_heavy.0 - trial).abs() / x_too_heavy.0.max(1e-9)
                            <= BRACKET_REL_TOL
                    {
                        break;
                    }
                } else if !chk.fos_ok || !chk.disp_ok {
                    // Shrinking went too far; raise toward heavy boundary.
                    let upper_x = x_feasible.as_ref().map_or(x_too_heavy.0, |(x, _)| *x);
                    let next = snap_design_val(0.5 * (trial + upper_x), primary.initial);
                    if (next - trial).abs() <= 1e-6 {
                        break;
                    }
                    trial = next;
                    continue;
                } else {
                    x_too_heavy = (trial, m);
                }
            }

            if let Some((xf, _)) = x_feasible {
                let next = snap_design_val(0.5 * (xf + x_too_heavy.0), primary.initial);
                if (x_too_heavy.0 - xf) / x_too_heavy.0.max(1e-9) <= BRACKET_REL_TOL
                    || (next - trial).abs() <= 1e-6
                {
                    break;
                }
                trial = next;
            } else {
                let next = snap_design_val((trial * 0.85).max(primary.lower), primary.initial);
                if (next - trial).abs() <= 1e-6 {
                    break;
                }
                trial = next;
            }
        }

        return finalize_outcome(
            doc,
            &vars,
            goal,
            baseline_metrics,
            evals_used,
            history,
            best_feasible_assign,
        );
    }

    // Case 2: strength (min_fos) and/or stiffness (max_disp_mm) violated -> increase primary sizing var.
    let mut hi_limit = primary.upper;
    let mut x_lo = (primary.initial, baseline_metrics);
    let mut x_hi: Option<(f64, FeaMetricSnapshot)> = None;
    let mut prev_val = primary.initial;
    let mut prev_metrics = baseline_metrics;

    let first_mult = compute_warm_start_multiplier(goal, &prev_metrics);
    let mut trial = snap_design_val((prev_val * first_mult).min(hi_limit), primary.initial);
    if trial <= primary.initial + 1e-6 {
        trial = snap_design_val((primary.initial * 1.15).min(hi_limit), primary.initial);
    }

    while evals_used < max_iters {
        evals_used += 1;
        current_assign.insert(primary.eval_name.clone(), trial);
        let eval_res = evaluate_snapshot(&mut evaluator, &current_assign);
        match eval_res {
            Err(_) => {
                // Non-fatal CAD regeneration or mesh error: bisect back toward last known feasible/valid point.
                let fallback = x_lo.0;
                let next = snap_design_val(0.5 * (fallback + trial), primary.initial);
                if (next - trial).abs() <= 1e-6 {
                    break;
                }
                hi_limit = trial;
                trial = next;
                continue;
            }
            Ok(metrics) => {
                let chk = goal.check(&metrics);
                history.push(OptimizeIteration {
                    iteration: evals_used,
                    param_name: primary.display_name.clone(),
                    param_value: trial,
                    metrics,
                    feasible: chk.feasible,
                });

                if chk.feasible {
                    x_hi = Some((trial, metrics));
                    best_feasible_assign = Some((current_assign.clone(), metrics));
                    if should_stop_bracket(goal, x_lo.0, trial, &metrics) {
                        break;
                    }
                    let next = choose_interior_trial(goal, x_lo, (trial, metrics), primary.initial);
                    if (next - trial).abs() <= 1e-6 {
                        break;
                    }
                    trial = next;
                } else if chk.fos_ok && chk.disp_ok && !chk.mass_ok {
                    // Overshot into mass violation: shrink upper limit toward x_lo.
                    hi_limit = trial;
                    let next = if let Some((xh, _)) = x_hi {
                        snap_design_val(0.5 * (x_lo.0 + xh), primary.initial)
                    } else {
                        snap_design_val(0.5 * (x_lo.0 + trial), primary.initial)
                    };
                    if (next - trial).abs() <= 1e-6 {
                        break;
                    }
                    trial = next;
                } else {
                    if trial > x_lo.0 {
                        x_lo = (trial, metrics);
                    }
                    prev_val = trial;
                    prev_metrics = metrics;

                    if let Some((xh, mh)) = x_hi {
                        if should_stop_bracket(goal, x_lo.0, xh, &mh) {
                            break;
                        }
                        let next = choose_interior_trial(goal, x_lo, (xh, mh), primary.initial);
                        if (next - trial).abs() <= 1e-6 {
                            break;
                        }
                        trial = next;
                    } else if trial >= hi_limit - 1e-6 {
                        if vars.len() >= 2 {
                            // Step 4: primary variable hit upper bound while secondary sizing variable exists.
                            break;
                        }
                        // Single-variable fallback: if strictly improving and within budget, extend cap up to 5x.
                        let extended_cap = snap_design_val(
                            primary.initial * SOLE_VAR_EXTENSION_FACTOR,
                            primary.initial,
                        );
                        if hi_limit < extended_cap - 1e-6
                            && metrics.min_fos > baseline_metrics.min_fos
                            && chk.mass_ok
                        {
                            hi_limit = extended_cap;
                            let step_mult = compute_warm_start_multiplier(goal, &metrics);
                            let next =
                                snap_design_val((trial * step_mult).min(hi_limit), primary.initial);
                            if next <= trial + 1e-6 {
                                break;
                            }
                            trial = next;
                        } else {
                            break;
                        }
                    } else {
                        let step_mult = compute_warm_start_multiplier(goal, &metrics);
                        let candidate =
                            snap_design_val((trial * step_mult).min(hi_limit), primary.initial);
                        trial = if candidate <= prev_val + 1e-6 {
                            hi_limit
                        } else {
                            candidate
                        };
                    }
                }
            }
        }
    }

    // Step 4: If still infeasible and secondary sizing variable exists, hold primary at upper and step secondary.
    if best_feasible_assign.is_none() && vars.len() >= 2 && evals_used < max_iters {
        let secondary = &vars[1];
        current_assign.insert(primary.eval_name.clone(), primary.upper);
        let mut sec_lo = (secondary.initial, prev_metrics);
        let mut sec_hi: Option<(f64, FeaMetricSnapshot)> = None;
        let sec_mult = compute_secondary_multiplier(goal, &prev_metrics);
        let mut sec_trial = snap_design_val(
            (secondary.initial * sec_mult).min(secondary.upper),
            secondary.initial,
        );

        while evals_used < max_iters {
            evals_used += 1;
            current_assign.insert(secondary.eval_name.clone(), sec_trial);
            let Ok(metrics) = evaluate_snapshot(&mut evaluator, &current_assign) else {
                break;
            };
            let chk = goal.check(&metrics);
            history.push(OptimizeIteration {
                iteration: evals_used,
                param_name: secondary.display_name.clone(),
                param_value: sec_trial,
                metrics,
                feasible: chk.feasible,
            });
            if chk.feasible {
                sec_hi = Some((sec_trial, metrics));
                best_feasible_assign = Some((current_assign.clone(), metrics));
                if should_stop_bracket(goal, sec_lo.0, sec_trial, &metrics) {
                    break;
                }
                let next =
                    choose_interior_trial(goal, sec_lo, (sec_trial, metrics), secondary.initial);
                if (next - sec_trial).abs() <= 1e-6 {
                    break;
                }
                sec_trial = next;
            } else {
                if sec_trial > sec_lo.0 {
                    sec_lo = (sec_trial, metrics);
                }
                if let Some((xh, mh)) = sec_hi {
                    if should_stop_bracket(goal, sec_lo.0, xh, &mh) {
                        break;
                    }
                    let next = choose_interior_trial(goal, sec_lo, (xh, mh), secondary.initial);
                    if (next - sec_trial).abs() <= 1e-6 {
                        break;
                    }
                    sec_trial = next;
                } else if sec_trial >= secondary.upper - 1e-6 {
                    break;
                } else {
                    let next_mult = compute_secondary_multiplier(goal, &metrics);
                    let candidate = snap_design_val(
                        (sec_trial * next_mult).min(secondary.upper),
                        secondary.initial,
                    );
                    sec_trial = if candidate <= sec_trial + 1e-6 {
                        secondary.upper
                    } else {
                        candidate
                    };
                }
            }
        }
    }

    finalize_outcome(
        doc,
        &vars,
        goal,
        baseline_metrics,
        evals_used,
        history,
        best_feasible_assign,
    )
}

fn prepare_working_doc(
    doc: &CstDocument,
    vars: &[DiscoveredDesignVar],
) -> Result<(CstDocument, Vec<StudyVariable>), String> {
    let mut working = doc.clone();
    let mut ops = Vec::new();
    let mut study_vars = Vec::with_capacity(vars.len());
    for var in vars {
        study_vars.push(var.to_study_variable());
        if let DesignVariableKind::FeatureParam { feature_id, key } = &var.kind {
            ops.push(PatchOp::UpsertParam {
                name: var.eval_name.clone(),
                expr: format_var_expr(var.initial, &var.unit),
            });
            ops.push(PatchOp::UpdateFeatureParam {
                feature_id: *feature_id,
                key: key.clone(),
                value: Some(var.eval_name.clone()),
            });
        }
    }
    if !ops.is_empty() {
        working
            .apply_patch(&CstPatch::new(ops))
            .map_err(|e| format!("failed to prepare optimization staging document: {e}"))?;
    }
    Ok((working, study_vars))
}

fn evaluate_snapshot(
    evaluator: &mut CadFeaEvaluator<'_>,
    params: &BTreeMap<String, f64>,
) -> Result<FeaMetricSnapshot, String> {
    let snap = snapshot_from_candidate(&evaluator.evaluate(params)?);
    if !snap.is_finite() {
        return Err("CAD/FEA evaluation returned non-finite metrics".to_owned());
    }
    Ok(snap)
}

fn snapshot_from_candidate(m: &CandidateMetrics) -> FeaMetricSnapshot {
    FeaMetricSnapshot {
        min_fos: m.min_fos,
        peak_vm_mpa: m.max_von_mises_mpa,
        max_disp_mm: m.max_displacement_mm,
        mass_g: m.mass_kg * 1000.0,
        volume_mm3: m.volume_mm3,
    }
}

fn constraint_deficit_ratio(goal: &OptimizeGoal, cur: &FeaMetricSnapshot) -> f64 {
    let fos_ratio = goal
        .min_fos
        .map_or(1.0, |target| target / cur.min_fos.max(1e-4));
    let disp_ratio = goal
        .max_disp_mm
        .map_or(1.0, |limit| cur.max_disp_mm / limit.max(1e-6));
    fos_ratio.max(disp_ratio)
}

fn compute_warm_start_multiplier(goal: &OptimizeGoal, cur: &FeaMetricSnapshot) -> f64 {
    constraint_deficit_ratio(goal, cur)
        .max(1.0)
        .sqrt()
        .clamp(1.05, 2.5)
}

fn compute_secondary_multiplier(goal: &OptimizeGoal, cur: &FeaMetricSnapshot) -> f64 {
    constraint_deficit_ratio(goal, cur).clamp(1.10, 2.5)
}

fn should_stop_bracket(
    goal: &OptimizeGoal,
    x_lo: f64,
    x_hi: f64,
    m_hi: &FeaMetricSnapshot,
) -> bool {
    if (x_hi - x_lo) / x_hi.max(1e-9) <= BRACKET_REL_TOL {
        return true;
    }
    if let Some(target_fos) = goal.min_fos
        && m_hi.min_fos >= target_fos
        && m_hi.min_fos <= target_fos * FOS_BAND_UPPER_FACTOR
        && goal.check(m_hi).feasible
    {
        return true;
    }
    false
}

fn choose_interior_trial(
    goal: &OptimizeGoal,
    x_lo: (f64, FeaMetricSnapshot),
    x_hi: (f64, FeaMetricSnapshot),
    reference_v0: f64,
) -> f64 {
    let (lo, m_lo) = x_lo;
    let (hi, m_hi) = x_hi;
    if hi <= lo + 1e-9 || lo <= 0.0 {
        return snap_design_val(0.5 * (lo + hi), reference_v0);
    }

    // Log-secant interpolation using target FOS or displacement when bracketed monotonically.
    let t_secant = if let Some(target_fos) = goal.min_fos
        && m_lo.min_fos > 1e-6
        && m_hi.min_fos > m_lo.min_fos + 1e-6
        && target_fos > m_lo.min_fos
        && target_fos < m_hi.min_fos
    {
        Some((target_fos.ln() - m_lo.min_fos.ln()) / (m_hi.min_fos.ln() - m_lo.min_fos.ln()))
    } else if let Some(max_disp) = goal.max_disp_mm
        && m_hi.max_disp_mm > 1e-9
        && m_lo.max_disp_mm > m_hi.max_disp_mm + 1e-9
        && max_disp < m_lo.max_disp_mm
        && max_disp > m_hi.max_disp_mm
    {
        Some(
            (m_lo.max_disp_mm.ln() - max_disp.ln())
                / (m_lo.max_disp_mm.ln() - m_hi.max_disp_mm.ln()),
        )
    } else {
        None
    };

    let raw = match t_secant {
        Some(t) if t.is_finite() => {
            let clamped = t.clamp(0.20, 0.80);
            (lo.ln() + clamped * (hi.ln() - lo.ln())).exp()
        }
        _ => 0.5 * (lo + hi),
    };
    let snapped = snap_design_val(safe_clamp(raw, lo + 1e-4, hi - 1e-4), reference_v0);
    if snapped > lo + 1e-6 && snapped < hi - 1e-6 {
        snapped
    } else {
        0.5 * (lo + hi)
    }
}

fn goal_violation_score(goal: &OptimizeGoal, m: &FeaMetricSnapshot) -> f64 {
    let mut score = 0.0;
    if let Some(target) = goal.min_fos
        && m.min_fos < target
    {
        score += (target - m.min_fos) / target.max(1e-6);
    }
    if let Some(limit) = goal.max_disp_mm
        && m.max_disp_mm > limit
    {
        score += (m.max_disp_mm - limit) / limit.max(1e-6);
    }
    if let Some(limit) = goal.max_mass_g
        && m.mass_g > limit
    {
        score += (m.mass_g - limit) / limit.max(1e-6);
    }
    score
}

fn safe_clamp(val: f64, lo: f64, hi: f64) -> f64 {
    if !lo.is_finite() || !hi.is_finite() {
        0.0
    } else if !val.is_finite() || hi <= lo {
        0.5 * (lo + hi)
    } else {
        val.clamp(lo, hi)
    }
}

fn finalize_outcome(
    doc: &CstDocument,
    vars: &[DiscoveredDesignVar],
    goal: &OptimizeGoal,
    before: FeaMetricSnapshot,
    iterations: usize,
    history: Vec<OptimizeIteration>,
    best_feasible: Option<(BTreeMap<String, f64>, FeaMetricSnapshot)>,
) -> Result<OptimizeOutcome, String> {
    let primary = &vars[0];
    let Some((best_assign, after)) = best_feasible else {
        let best_infeasible = history.iter().skip(1).min_by(|a, b| {
            goal_violation_score(goal, &a.metrics)
                .total_cmp(&goal_violation_score(goal, &b.metrics))
        });
        let after = best_infeasible.map_or(before, |it| it.metrics);
        let param_after = best_infeasible.map(|it| it.param_value);
        return Ok(OptimizeOutcome {
            converged: false,
            already_satisfied: false,
            iterations,
            before,
            after,
            patch: None,
            history,
            target_param: Some(primary.display_name.clone()),
            param_before: Some(primary.initial),
            param_after,
            param_unit: primary.unit.clone(),
        });
    };

    let mut ops = Vec::new();
    for var in vars {
        if let Some(&val) = best_assign.get(&var.eval_name)
            && (val - var.initial).abs() > 1e-6
        {
            ops.push(var.to_patch_op(val));
        }
    }
    if ops.is_empty() {
        return Ok(OptimizeOutcome {
            converged: true,
            already_satisfied: true,
            iterations,
            before,
            after,
            patch: None,
            history,
            target_param: Some(primary.display_name.clone()),
            param_before: Some(primary.initial),
            param_after: Some(primary.initial),
            param_unit: primary.unit.clone(),
        });
    }

    let patch = CstPatch::new(ops);
    let mut validation_doc = doc.clone();
    validation_doc
        .apply_patch(&patch)
        .map_err(|e| format!("failed to validate synthesized optimization patch: {e}"))?;

    let param_after = best_assign.get(&primary.eval_name).copied();
    Ok(OptimizeOutcome {
        converged: true,
        already_satisfied: false,
        iterations,
        before,
        after,
        patch: Some(patch),
        history,
        target_param: Some(primary.display_name.clone()),
        param_before: Some(primary.initial),
        param_after,
        param_unit: primary.unit.clone(),
    })
}

fn snap_design_val(val: f64, reference_v0: f64) -> f64 {
    let scale = if reference_v0.abs() < 1.0 { 1e4 } else { 1e3 };
    let rounded = (val * scale).round() / scale;
    if rounded.is_finite() && rounded > 0.0 {
        rounded
    } else {
        val
    }
}

fn format_var_expr(value: f64, unit: &str) -> String {
    let mut num = format!("{value:.4}");
    if num.contains('.') {
        while num.ends_with('0') {
            num.pop();
        }
        if num.ends_with('.') {
            num.pop();
        }
    }
    let trimmed = unit.trim();
    if trimmed.is_empty() {
        num
    } else {
        format!("{num} {trimmed}")
    }
}

fn quantity_to_value_and_unit(
    qty: calibr_model::Quantity,
    raw_expr: &str,
    doc_unit: Unit,
) -> Option<(f64, String)> {
    if !qty.value.is_finite() {
        return None;
    }
    if let Some(last_tok) = raw_expr.split_whitespace().last()
        && let Ok(unit) = parse_unit(last_tok)
        && unit != Unit::Dimensionless
        && let Ok(converted) = to_unit(qty, unit)
        && converted.is_finite()
    {
        return Some((converted, unit.as_str().to_owned()));
    }
    if qty.dim == Dimension::DIMENSIONLESS {
        return Some((qty.value, String::new()));
    }
    if qty.dim == Dimension::LENGTH {
        let target_unit = if doc_unit.dimension() == Dimension::LENGTH {
            doc_unit
        } else {
            Unit::Mm
        };
        let converted = to_unit(qty, target_unit).ok()?;
        return converted
            .is_finite()
            .then_some((converted, target_unit.as_str().to_owned()));
    }
    None
}

fn parse_numeric_literal(expr: &str) -> Option<(f64, String)> {
    let mut parts = expr.split_whitespace();
    let num = parts.next()?.parse::<f64>().ok()?;
    if !num.is_finite() {
        return None;
    }
    let unit = match parts.next() {
        None => String::new(),
        Some(tok) if parts.next().is_none() => match parse_unit(tok) {
            Ok(Unit::Dimensionless) => String::new(),
            Ok(u) => u.as_str().to_owned(),
            Err(_) => return None,
        },
        Some(_) => return None,
    };
    Some((num, unit))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use calibr_sim::{DirichletBc, ElementOrder, IsotropicMaterial, NodalLoad, StaticSolverConfig};

    use super::*;

    fn cantilever_steel_load_builder() -> Box<crate::evaluator::FeaLoadBuilder<'static>> {
        Box::new(|_body, mesh| {
            let mut x_min = f64::INFINITY;
            let mut x_max = f64::NEG_INFINITY;
            for p in &mesh.nodes {
                x_min = x_min.min(p[0]);
                x_max = x_max.max(p[0]);
            }
            let tol = ((x_max - x_min) * 1e-3).max(1e-3);
            let mut fixed_nodes = BTreeSet::new();
            let mut load_nodes = Vec::new();
            for (idx, p) in mesh.nodes.iter().enumerate() {
                if (p[0] - x_min).abs() <= tol {
                    fixed_nodes.insert(idx);
                } else if (p[0] - x_max).abs() <= tol {
                    load_nodes.push(idx);
                }
            }
            let bcs = vec![DirichletBc {
                nodes: fixed_nodes,
                fix_xyz: [true, true, true],
                prescribed_mm: [0.0, 0.0, 0.0],
            }];
            let per_node = -2000.0 / (load_nodes.len().max(1) as f64);
            let loads = load_nodes
                .into_iter()
                .map(|node| NodalLoad {
                    node,
                    force_n: [0.0, 0.0, per_node],
                })
                .collect();
            Ok((bcs, loads, Vec::new()))
        })
    }

    #[test]
    fn closed_loop_cantilever_converges_from_underspec_to_min_fos_2_5() -> Result<(), String> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "param length = 100 mm\n",
            "param width = 10 mm\n",
            "param height = 10 mm\n",
            "body 1 \"Cantilever\"\n",
            "feature 1 box \"Beam\" body=1 {\n",
            "    dx = length\n",
            "    dy = width\n",
            "    dz = height\n",
            "}\n",
        );
        let doc = CstDocument::parse(src).map_err(|e| e.to_string())?;
        let sketches = BTreeMap::new();
        let goal = OptimizeGoal {
            min_fos: Some(2.5),
            max_disp_mm: None,
            max_mass_g: None,
            target_params: vec!["height".to_owned()],
            max_iterations: 10,
        };
        let cfg = ClosedLoopConfig {
            eval_config: EvaluatorConfig {
                density_kg_m3: 7_850.0,
                ..EvaluatorConfig::default()
            },
            config_id: None,
            fea_config: FeaEvalConfig {
                material: IsotropicMaterial::steel(),
                target_edge_mm: 5.0,
                element_order: ElementOrder::Tet4,
                yield_strength_mpa: 530.0,
                solver_config: StaticSolverConfig::default(),
                build_bcs_and_loads: cantilever_steel_load_builder(),
            },
        };

        let outcome = run_closed_loop_optimize(&doc, &sketches, &goal, cfg)?;
        assert!(outcome.converged);
        assert!(!outcome.already_satisfied);
        assert!(
            outcome.before.min_fos < 2.0,
            "before FOS={}",
            outcome.before.min_fos
        );
        assert!(
            outcome.after.min_fos >= 2.5,
            "after FOS={}",
            outcome.after.min_fos
        );
        assert!(outcome.after.peak_vm_mpa < outcome.before.peak_vm_mpa);
        assert!(outcome.iterations >= 1 && outcome.iterations <= 10);

        let patch = outcome
            .patch
            .ok_or_else(|| "expected non-empty winning patch".to_owned())?;
        let mut applied = doc.clone();
        applied.apply_patch(&patch).map_err(|e| e.to_string())?;
        assert!(outcome.param_after > outcome.param_before);
        Ok(())
    }

    #[test]
    fn closed_loop_falls_back_to_extrude_feature_param_when_no_sizing_param() -> Result<(), String>
    {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "body 1 \"Plate\"\n",
            "feature 1 extrude_rect \"Base\" body=1 {\n",
            "    plane = \"xy\"\n",
            "    width = 100 mm\n",
            "    height = 10 mm\n",
            "    distance = 10 mm\n",
            "}\n",
        );
        let doc = CstDocument::parse(src).map_err(|e| e.to_string())?;
        let discovered = discover_design_variables(&doc, &[])?;
        assert_eq!(discovered.len(), 1);
        assert!(matches!(
            discovered[0].kind,
            DesignVariableKind::FeatureParam {
                feature_id: FeatureId(1),
                ref key,
            } if key == "distance"
        ));

        let sketches = BTreeMap::new();
        let goal = OptimizeGoal {
            min_fos: Some(2.5),
            max_disp_mm: None,
            max_mass_g: None,
            target_params: Vec::new(),
            max_iterations: 10,
        };
        let cfg = ClosedLoopConfig {
            eval_config: EvaluatorConfig {
                density_kg_m3: 7_850.0,
                ..EvaluatorConfig::default()
            },
            config_id: None,
            fea_config: FeaEvalConfig {
                material: IsotropicMaterial::steel(),
                target_edge_mm: 5.0,
                element_order: ElementOrder::Tet4,
                yield_strength_mpa: 530.0,
                solver_config: StaticSolverConfig::default(),
                build_bcs_and_loads: cantilever_steel_load_builder(),
            },
        };
        let outcome = run_closed_loop_optimize(&doc, &sketches, &goal, cfg)?;
        assert!(outcome.converged);
        assert!(outcome.before.min_fos < 2.0);
        assert!(outcome.after.min_fos >= 2.5);
        let patch = outcome
            .patch
            .ok_or_else(|| "expected UpdateFeatureParam patch".to_owned())?;
        assert!(matches!(
            patch.ops.as_slice(),
            [PatchOp::UpdateFeatureParam { key, .. }] if key == "distance"
        ));
        Ok(())
    }
}
