//! Parametric Design Study state, document variable seeding, background runner, and candidate application.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use calibr::features::EvaluatorConfig;
use calibr::model::{
    ConfigId, CstDocument, CstItem, Dimension, EntityAnchor, ParameterTable, Quantity, Unit,
    parse_unit, to_unit,
};
use calibr::sim::{IsotropicMaterial, StaticSolverConfig};
use calibr::sketch::Sketch2d;
use calibr_study::{
    CadFeaEvaluator, ConstraintBound, FeaEvalConfig, StudyConstraint, StudyGoal, StudyMethod,
    StudyMetric, StudyResult, StudySpec, StudyVariable, apply_candidate_to_document, run_study,
};
use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::state::{
    ComputeRevisionStamp, InspectorPanel, SimSetupState, StudioState,
    build_bcs_and_loads_for_candidate, extract_face_anchor_for_set, extract_face_boundary_box,
};

/// Default deterministic PRNG seed for LHS and NSGA-II design studies.
const DEFAULT_STUDY_SEED: u64 = 42;

/// Search or sampling strategy selectable in the Design Study inspector.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum StudyMethodKind {
    /// Maximin Latin Hypercube Design of Experiments sampling.
    #[default]
    LatinHypercube,
    /// Constrained multi-objective NSGA-II Pareto frontier search.
    Nsga2,
    /// Single-objective bounded SLSQP gradient-based local optimization.
    Slsqp,
}

impl StudyMethodKind {
    /// All selectable study methods in canonical UI order.
    pub const ALL: [Self; 3] = [Self::LatinHypercube, Self::Nsga2, Self::Slsqp];

    /// Compact selector chip label displayed in the Design Study inspector.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LatinHypercube => "LHS DOE",
            Self::Nsga2 => "NSGA-II Pareto",
            Self::Slsqp => "SLSQP Local",
        }
    }
}

/// Interactive state for the Design Study & Multi-Objective Optimization inspector panel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesignStudyState {
    /// Continuous design variables and box bounds seeded from numeric `.calibr` parameters.
    pub variables: Vec<StudyVariable>,
    /// Active sampling or optimization algorithm.
    pub method: StudyMethodKind,
    /// Sample count (LHS), population size (NSGA-II), or max iterations (SLSQP).
    pub sample_count: usize,
    /// Number of evolutionary generations used by [`StudyMethodKind::Nsga2`].
    pub generations: usize,
    /// Primary optimization objective.
    pub primary_goal: StudyGoal,
    /// Optional secondary objective for Pareto trade-offs (omitted when running `Slsqp`).
    pub secondary_goal: Option<StudyGoal>,
    /// Optional minimum Factor of Safety inequality constraint (`min_fos >= limit`).
    pub min_fos_constraint: Option<f64>,
    /// Optional maximum displacement inequality constraint (`max_disp_mm <= limit`).
    pub max_disp_constraint_mm: Option<f64>,
    /// When `true` and [`SimSetupState`] has valid BCs/loads, runs coupled static FEA per candidate.
    pub include_fea: bool,
    /// `true` while an asynchronous background design study is currently executing.
    #[serde(skip)]
    pub running: bool,
    /// Cooperative cancellation token for the active background design study.
    #[serde(skip)]
    pub cancel_token: Option<Arc<AtomicBool>>,
    /// Runtime-only job identifier of the currently active background design study.
    #[serde(skip)]
    pub active_job_id: u64,
    /// Informational status message displayed in the inspector.
    pub status: Option<String>,
    /// Diagnostic error message from the most recent failed or cancelled study.
    pub error: Option<String>,
    /// Completed [`StudyResult`] from the most recent design study run.
    pub result: Option<StudyResult>,
}

impl PartialEq for DesignStudyState {
    fn eq(&self, other: &Self) -> bool {
        self.variables == other.variables
            && self.method == other.method
            && self.sample_count == other.sample_count
            && self.generations == other.generations
            && self.primary_goal == other.primary_goal
            && self.secondary_goal == other.secondary_goal
            && self.min_fos_constraint == other.min_fos_constraint
            && self.max_disp_constraint_mm == other.max_disp_constraint_mm
            && self.include_fea == other.include_fea
            && self.running == other.running
            && self.status == other.status
            && self.error == other.error
            && self.result == other.result
    }
}

impl Default for DesignStudyState {
    fn default() -> Self {
        Self {
            variables: Vec::new(),
            method: StudyMethodKind::LatinHypercube,
            sample_count: 16,
            generations: 20,
            primary_goal: StudyGoal::Minimize(StudyMetric::MassKg),
            secondary_goal: Some(StudyGoal::Minimize(StudyMetric::MaxDisplacementMm)),
            min_fos_constraint: Some(2.0),
            max_disp_constraint_mm: Some(0.5),
            include_fea: true,
            running: false,
            cancel_token: None,
            active_job_id: 0,
            status: None,
            error: None,
            result: None,
        }
    }
}

/// Self-contained `Send + 'static` input snapshot for synchronous or background design study execution.
#[derive(Debug, Clone)]
pub struct DesignStudyInput {
    /// Validated parametric study specification.
    pub spec: StudySpec,
    /// Cloned `.calibr` CST document evaluated per candidate.
    pub doc: CstDocument,
    /// Active configuration identifier, if any.
    pub config_id: Option<ConfigId>,
    /// Sketch map passed to parametric feature-tree evaluation.
    pub sketches: BTreeMap<String, Sketch2d>,
    /// Optional static FEA configuration snapshot (`None` runs geometry-only mass/volume/area mode).
    pub sim_setup: Option<SimSetupState>,
    /// Baseline scene bounding box used to compute tetrahedral mesh target edge length.
    pub scene_bbox: ([f64; 3], [f64; 3]),
    /// Persistent topological reference for `sim_setup.fixed_set` when resolved from a CAD face.
    pub fixed_face_anchor: Option<EntityAnchor>,
    /// Persistent topological reference for `sim_setup.load_set` when resolved from a CAD face.
    pub load_face_anchor: Option<EntityAnchor>,
    /// Optional picked-face AABB fallback for `sim_setup.fixed_set` when no persistent ref exists.
    pub fixed_face_box: Option<([f64; 3], [f64; 3])>,
    /// Optional picked-face AABB fallback for `sim_setup.load_set` when no persistent ref exists.
    pub load_face_box: Option<([f64; 3], [f64; 3])>,
    /// Optional cooperative cancellation token checked between evaluations and inside FEA.
    pub cancel: Option<Arc<AtomicBool>>,
}

/// Returns `true` when `setup` defines non-empty fixed/load sets and a non-zero applied force.
#[must_use]
pub fn has_configured_fea(setup: &SimSetupState) -> bool {
    let [fx, fy, fz] = setup.load_force_n;
    let force_sq = fx * fx + fy * fy + fz * fz;
    !setup.fixed_set.trim().is_empty()
        && !setup.load_set.trim().is_empty()
        && force_sq.is_finite()
        && force_sq > 1e-12
}

/// Executes a parametric design study synchronously on the current (or background worker) thread.
///
/// Uses [`CadFeaEvaluator`] with cooperative cancellation and optional static FEA coupled from
/// [`DesignStudyInput::sim_setup`].
///
/// # Errors
///
/// Returns an error string if the study is cancelled, `spec` fails validation, or the optimizer fails.
pub fn execute_design_study(input: DesignStudyInput) -> Result<StudyResult, String> {
    if input
        .cancel
        .as_deref()
        .is_some_and(|c| c.load(Ordering::Relaxed))
    {
        return Err("design study cancelled".to_string());
    }

    let eval_config = EvaluatorConfig {
        density_kg_m3: input.spec.density_kg_m3,
        ..EvaluatorConfig::default()
    };

    let mut evaluator = CadFeaEvaluator::new(
        &input.doc,
        &input.sketches,
        &input.spec.variables,
        eval_config,
    )
    .with_config_id(input.config_id);

    if let Some(setup) = input.sim_setup
        && has_configured_fea(&setup)
    {
        let (bmin, bmax) = input.scene_bbox;
        let max_ext = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(1.0);
        let target_edge_mm = (max_ext / 4.0).clamp(4.0, 20.0);

        let material = IsotropicMaterial {
            youngs_modulus_mpa: setup.youngs_modulus_mpa.max(1.0),
            poisson_ratio: setup.poissons_ratio.clamp(0.01, 0.49),
            density_kg_m3: setup.density_kg_m3.max(1.0),
            thermal_conductivity_w_mk: setup.thermal_conductivity_w_mk.max(0.01),
        };
        let element_order = setup.element_order;
        let yield_strength_mpa = setup.yield_mpa.max(1.0);
        let solver_config = StaticSolverConfig {
            cancel: input.cancel.clone(),
            ..StaticSolverConfig::default()
        };
        let fixed_anchor = input.fixed_face_anchor.clone();
        let load_anchor = input.load_face_anchor.clone();
        let fixed_box = input.fixed_face_box;
        let load_box = input.load_face_box;

        let fea_cfg = FeaEvalConfig {
            material,
            target_edge_mm,
            element_order,
            yield_strength_mpa,
            solver_config,
            build_bcs_and_loads: Box::new(move |body, mesh| {
                build_bcs_and_loads_for_candidate(
                    body,
                    mesh,
                    &setup,
                    fixed_anchor.as_ref(),
                    load_anchor.as_ref(),
                    fixed_box,
                    load_box,
                )
            }),
        };
        evaluator = evaluator.with_fea(fea_cfg);
    }

    run_study(&input.spec, &mut evaluator, input.cancel.as_deref()).map_err(|e| e.to_string())
}

/// Extracts numeric `.calibr` `param` declarations from `doc` with default `[0.7*v, 1.3*v]` bounds.
#[must_use]
pub fn extract_study_variables_from_doc(doc: &CstDocument) -> Vec<StudyVariable> {
    let mut raw_map = BTreeMap::new();
    for item in doc.items() {
        if let CstItem::Param(p) = item {
            raw_map.insert(p.name.clone(), p.expr.clone());
        }
    }
    if raw_map.is_empty() {
        return Vec::new();
    }

    let table = ParameterTable::from_exprs(&raw_map).ok();
    let mut variables = Vec::new();
    for item in doc.items() {
        let CstItem::Param(p) = item else {
            continue;
        };
        let resolved = table
            .as_ref()
            .and_then(|tbl| tbl.get(&p.name))
            .and_then(|qty| quantity_to_display_value_and_unit(qty, &p.expr))
            .or_else(|| parse_numeric_literal_expr(&p.expr));

        let Some((val, unit)) = resolved else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let (lower, upper) = default_bounds_for_value(val);
        variables.push(StudyVariable {
            name: p.name.clone(),
            lower,
            upper,
            unit,
        });
    }
    variables
}

fn quantity_to_display_value_and_unit(qty: Quantity, raw_expr: &str) -> Option<(f64, String)> {
    if !qty.value.is_finite() {
        return None;
    }
    if let Some(last_tok) = raw_expr.split_whitespace().last()
        && let Ok(unit) = parse_unit(last_tok)
        && unit != Unit::Dimensionless
        && let Ok(converted) = to_unit(qty, unit)
        && converted.is_finite()
    {
        return Some((converted, unit.as_str().to_string()));
    }

    if qty.dim == Dimension::DIMENSIONLESS {
        return Some((qty.value, String::new()));
    }
    if qty.dim == Dimension::LENGTH {
        let mm = to_unit(qty, Unit::Mm).ok()?;
        return mm.is_finite().then_some((mm, "mm".to_string()));
    }
    if qty.dim == Dimension::ANGLE {
        let deg = to_unit(qty, Unit::Deg).ok()?;
        return deg.is_finite().then_some((deg, "deg".to_string()));
    }
    if qty.dim == Dimension::MASS {
        let kg = to_unit(qty, Unit::Kg).ok()?;
        return kg.is_finite().then_some((kg, "kg".to_string()));
    }
    None
}

fn parse_numeric_literal_expr(expr: &str) -> Option<(f64, String)> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed.split_whitespace();
    let num_str = parts.next()?;
    let val = num_str.parse::<f64>().ok()?;
    if !val.is_finite() {
        return None;
    }
    let unit = match parts.next() {
        None => String::new(),
        Some(tok) if parts.next().is_none() => match parse_unit(tok) {
            Ok(Unit::Dimensionless) => String::new(),
            Ok(u) => u.as_str().to_string(),
            Err(_) => return None,
        },
        Some(_) => return None,
    };
    Some((val, unit))
}

fn default_bounds_for_value(val: f64) -> (f64, f64) {
    let (raw_lo, raw_hi) = if val > 0.0 {
        ((val * 0.7).max(1e-6), val * 1.3)
    } else if val < 0.0 {
        (val * 1.3, val * 0.7)
    } else {
        (-1.0, 1.0)
    };
    let rounded_lo = (raw_lo * 1e4).round() / 1e4;
    let rounded_hi = (raw_hi * 1e4).round() / 1e4;
    if rounded_lo < rounded_hi && rounded_lo.is_finite() && rounded_hi.is_finite() {
        (rounded_lo, rounded_hi)
    } else {
        (raw_lo, raw_hi)
    }
}

impl StudioState {
    /// Seeds design study variables if empty and opens [`InspectorPanel::DesignStudy`].
    pub fn open_design_study(&mut self) {
        self.seed_design_study_variables();
        self.inspector = InspectorPanel::DesignStudy;
        self.bump_scene_revision();
    }

    /// Parses numeric `ParamDecl` entries from the active CST document, populating
    /// `self.design_study.variables` with `[0.7*val, 1.3*val]` bounds when currently empty.
    pub fn seed_design_study_variables(&mut self) {
        self.ensure_history_seeded();
        if !self.design_study.variables.is_empty() {
            return;
        }
        self.design_study.variables = extract_study_variables_from_doc(&self.history.doc);
    }

    /// Re-seeds `self.design_study.variables` directly from the current CST document.
    pub fn refresh_design_study_variables(&mut self) {
        self.ensure_history_seeded();
        if !self.design_study.running {
            self.design_study.cancel_token = None;
        }
        self.design_study.variables = extract_study_variables_from_doc(&self.history.doc);
        self.design_study.error = None;
        self.design_study.status = Some(format!(
            "Loaded {} parameter(s) from document",
            self.design_study.variables.len()
        ));
    }

    /// Builds and validates a [`StudySpec`] from `self.design_study` and `self.sim_setup`.
    ///
    /// # Errors
    ///
    /// Returns an error string if variables, bounds, objectives, constraints, or method settings
    /// fail [`StudySpec::validate`].
    pub fn build_design_study_spec(&self) -> Result<StudySpec, String> {
        let mut objectives = vec![self.design_study.primary_goal];
        if self.design_study.method != StudyMethodKind::Slsqp
            && let Some(sec) = self.design_study.secondary_goal
            && sec != self.design_study.primary_goal
        {
            objectives.push(sec);
        }

        let mut constraints = Vec::new();
        if let Some(min_fos) = self.design_study.min_fos_constraint {
            constraints.push(StudyConstraint {
                metric: StudyMetric::MinFactorOfSafety,
                bound: ConstraintBound::GreaterOrEqual(min_fos),
            });
        }
        if let Some(max_disp) = self.design_study.max_disp_constraint_mm {
            constraints.push(StudyConstraint {
                metric: StudyMetric::MaxDisplacementMm,
                bound: ConstraintBound::LessOrEqual(max_disp),
            });
        }

        let method = match self.design_study.method {
            StudyMethodKind::LatinHypercube => StudyMethod::LatinHypercube {
                n_samples: self.design_study.sample_count.max(1),
                seed: DEFAULT_STUDY_SEED,
            },
            StudyMethodKind::Nsga2 => StudyMethod::Nsga2 {
                pop_size: self.design_study.sample_count.max(4),
                generations: self.design_study.generations.max(1),
                seed: DEFAULT_STUDY_SEED,
            },
            StudyMethodKind::Slsqp => StudyMethod::Slsqp {
                max_iter: self.design_study.sample_count.max(1),
            },
        };

        let spec = StudySpec {
            name: format!("{} Design Study", self.doc_title),
            variables: self.design_study.variables.clone(),
            objectives,
            constraints,
            method,
            yield_strength_mpa: self.sim_setup.yield_mpa.max(1.0),
            density_kg_m3: self.sim_setup.density_kg_m3.max(1.0),
        };
        spec.validate().map_err(|e| e.to_string())?;
        Ok(spec)
    }

    /// Prepares a `Send + 'static` [`DesignStudyInput`] snapshot for synchronous or async execution.
    ///
    /// # Errors
    ///
    /// Returns an error string if the study specification fails validation.
    pub fn prepare_design_study_input_stamped(
        &mut self,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<(DesignStudyInput, ComputeRevisionStamp), String> {
        let cancel_requested = self
            .design_study
            .cancel_token
            .as_deref()
            .is_some_and(|c| c.load(Ordering::Relaxed));
        if self.design_study.running && !cancel_requested {
            return Err("a design study is already running".to_string());
        }
        self.ensure_history_seeded();
        if self.design_study.variables.is_empty() {
            self.seed_design_study_variables();
        }
        let spec = self.build_design_study_spec()?;

        let sketches = self.active_sketches_map();

        let sim_setup = if self.design_study.include_fea && has_configured_fea(&self.sim_setup) {
            if self.last_eval.is_none() && !self.history.doc.features().is_empty() {
                let _ = self.evaluate_and_sync_scene();
            }
            Some(self.sim_setup.clone())
        } else {
            None
        };
        let scene_bbox = self
            .scene
            .bounding_box()
            .unwrap_or(([0.0, 0.0, 0.0], [80.0, 40.0, 16.0]));
        let fixed_face_anchor =
            extract_face_anchor_for_set(self.last_eval.as_deref(), &self.sim_setup.fixed_set);
        let load_face_anchor =
            extract_face_anchor_for_set(self.last_eval.as_deref(), &self.sim_setup.load_set);
        let fixed_face_box = if fixed_face_anchor.is_none() {
            extract_face_boundary_box(&self.scene, &self.sim_setup.fixed_set)
        } else {
            None
        };
        let load_face_box = if load_face_anchor.is_none() {
            extract_face_boundary_box(&self.scene, &self.sim_setup.load_set)
        } else {
            None
        };

        let stamp = self.next_compute_stamp();
        let method_label = self.design_study.method.label();
        let mode_tag = if sim_setup.is_some() {
            "CAD+FEA"
        } else {
            "Geometry"
        };
        let msg = format!("Running {method_label} ({mode_tag})...");
        self.design_study.running = true;
        self.design_study.active_job_id = stamp.job_id;
        self.design_study.cancel_token = cancel.clone();
        self.design_study.error = None;
        self.design_study.status = Some(msg.clone());
        self.toast = Some((false, msg));

        Ok((
            DesignStudyInput {
                spec,
                doc: self.history.doc.clone(),
                config_id: self.active_config_id,
                sketches,
                sim_setup,
                scene_bbox,
                fixed_face_anchor,
                load_face_anchor,
                fixed_face_box,
                load_face_box,
                cancel,
            },
            stamp,
        ))
    }

    /// Prepares a `Send + 'static` [`DesignStudyInput`] snapshot for synchronous or async execution.
    ///
    /// # Errors
    ///
    /// Returns an error string if a study is already running or the specification fails validation.
    pub fn prepare_design_study_input(
        &mut self,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<DesignStudyInput, String> {
        self.prepare_design_study_input_stamped(cancel)
            .map(|(input, _)| input)
    }

    /// Signals cooperative cancellation for an in-flight asynchronous design study.
    pub fn cancel_design_study(&mut self) {
        if let Some(ref token) = self.design_study.cancel_token {
            token.store(true, Ordering::Relaxed);
            self.design_study.status = Some("Cancelling design study...".to_string());
            self.toast = Some((false, "Cancelling design study...".to_string()));
        }
    }

    /// Stores a completed [`StudyResult`] on `self.design_study` and updates status feedback.
    pub fn apply_design_study_result(&mut self, result: StudyResult) {
        let total = result.total_evaluations;
        let pareto = result.pareto_front.len();
        let infeasible = result.infeasible_geometry_count;
        self.design_study.running = false;
        self.design_study.cancel_token = None;
        self.design_study.error = None;
        let msg =
            format!("Study complete: {total} evals · {pareto} Pareto · {infeasible} infeasible");
        self.design_study.status = Some(msg.clone());
        self.design_study.result = Some(result);
        self.toast = Some((false, msg));
        self.inspector = InspectorPanel::DesignStudy;
        self.bump_scene_revision();
    }

    /// Commits a completed [`StudyResult`] only if `stamp` still owns `design_study.active_job_id`
    /// and `(geometry_revision, doc_hash)` have not changed (`scene_revision` changes stay valid).
    ///
    /// # Errors
    ///
    /// Currently infallible; returns `Result<bool, AppError>` for uniform compute-commit handling.
    pub fn try_apply_design_study_result(
        &mut self,
        result: StudyResult,
        stamp: ComputeRevisionStamp,
    ) -> Result<bool, AppError> {
        if self.design_study.active_job_id != stamp.job_id {
            return Ok(false);
        }
        if !self.is_compute_stamp_current(stamp) {
            let msg = "Discarded stale design study result (document changed)".to_string();
            self.design_study.running = false;
            self.design_study.cancel_token = None;
            self.design_study.status = Some(msg.clone());
            self.toast = Some((false, msg));
            return Ok(false);
        }
        self.apply_design_study_result(result);
        Ok(true)
    }

    /// Clears active study busy/cancel state and records `err` only if `stamp.job_id` still owns
    /// `design_study.active_job_id`.
    pub fn fail_design_study_if_active(&mut self, stamp: ComputeRevisionStamp, err: &str) -> bool {
        if self.design_study.active_job_id != stamp.job_id {
            return false;
        }
        self.design_study.running = false;
        self.design_study.cancel_token = None;
        self.design_study.status = None;
        self.design_study.error = Some(err.to_string());
        self.toast = Some((true, err.to_string()));
        true
    }

    /// Applies the selected candidate from `self.design_study.result` to `self.history.doc`
    /// as a single atomic, undoable [`calibr::model::CstPatch`] and re-evaluates the model.
    ///
    /// # Errors
    ///
    /// Returns an error string if no study result exists, `candidate_id` is not found,
    /// patch construction fails, or parametric regeneration fails.
    pub fn apply_study_candidate(&mut self, candidate_id: usize) -> Result<(), String> {
        let candidate = {
            let result = self
                .design_study
                .result
                .as_ref()
                .ok_or_else(|| "no design study result available".to_string())?;
            result
                .candidates
                .iter()
                .chain(result.pareto_front.iter())
                .find(|c| c.id == candidate_id)
                .cloned()
                .ok_or_else(|| format!("design candidate #{candidate_id} not found"))?
        };

        let variables = self.design_study.variables.clone();
        self.ensure_history_seeded();
        let patch = apply_candidate_to_document(&self.history.doc, &variables, &candidate)
            .map_err(|e| e.to_string())?;

        self.apply_cst_patch(patch, format!("Design Study: Candidate #{candidate_id}"))
            .map_err(|e| e.to_string())?;

        let msg = format!("Applied Candidate #{candidate_id} (1 Ctrl+Z step)");
        self.design_study.status = Some(msg.clone());
        self.design_study.error = None;
        self.toast = Some((false, msg));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use calibr_study::{
        CandidateMetrics, CandidateStatus, DesignCandidate, StudyGoal, StudyMethod, StudyMetric,
        StudyResult,
    };

    use super::StudyMethodKind;
    use crate::state::StudioState;

    #[test]
    fn seed_design_study_variables_extracts_numeric_params_with_valid_bounds() {
        let mut state = StudioState::default();
        assert!(state.design_study.variables.is_empty());

        state.seed_design_study_variables();
        assert!(
            state.design_study.variables.len() >= 3,
            "default CST document must seed width, depth, height"
        );

        let width = state
            .design_study
            .variables
            .iter()
            .find(|v| v.name == "width");
        assert!(width.is_some(), "expected 'width' parameter");
        if let Some(w) = width {
            assert_eq!(w.unit, "mm");
            assert!(w.lower < w.upper);
            assert!((w.lower - 56.0).abs() < 1e-3);
            assert!((w.upper - 104.0).abs() < 1e-3);
        }

        for var in &state.design_study.variables {
            assert!(var.lower.is_finite() && var.upper.is_finite());
            assert!(var.lower < var.upper);
        }
    }

    #[test]
    fn build_design_study_spec_produces_valid_specs_for_all_methods() {
        let mut state = StudioState::default();
        state.seed_design_study_variables();

        for method in StudyMethodKind::ALL {
            state.design_study.method = method;
            let spec = state.build_design_study_spec();
            assert!(spec.is_ok(), "method {method:?} should produce valid spec");
            if let Ok(spec) = spec {
                assert!(spec.validate().is_ok());
                match method {
                    StudyMethodKind::LatinHypercube => {
                        assert!(matches!(spec.method, StudyMethod::LatinHypercube { .. }));
                        assert_eq!(spec.objectives.len(), 2);
                    }
                    StudyMethodKind::Nsga2 => {
                        assert!(matches!(spec.method, StudyMethod::Nsga2 { .. }));
                        assert_eq!(spec.objectives.len(), 2);
                    }
                    StudyMethodKind::Slsqp => {
                        assert!(matches!(spec.method, StudyMethod::Slsqp { .. }));
                        assert_eq!(
                            spec.objectives,
                            vec![StudyGoal::Minimize(StudyMetric::MassKg)]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn apply_study_candidate_updates_document_via_undoable_cst_patch() {
        let mut state = StudioState::default();
        state.seed_design_study_variables();

        let mut params = BTreeMap::new();
        params.insert("width".to_string(), 72.5);
        params.insert("depth".to_string(), 36.0);
        params.insert("height".to_string(), 14.0);
        // Ensure every seeded variable has a value in the synthetic candidate.
        for var in &state.design_study.variables {
            params
                .entry(var.name.clone())
                .or_insert_with(|| 0.5 * (var.lower + var.upper));
        }

        let candidate = DesignCandidate {
            id: 7,
            params,
            metrics: Some(CandidateMetrics {
                mass_kg: 0.098,
                max_von_mises_mpa: 42.0,
                max_displacement_mm: 0.12,
                min_fos: 6.57,
                volume_mm3: 36_540.0,
                surface_area_mm2: 8_266.0,
            }),
            status: CandidateStatus::Feasible,
            pareto_rank: Some(0),
            crowding_distance: Some(f64::INFINITY),
        };

        state.design_study.result = Some(StudyResult {
            candidates: vec![candidate.clone()],
            pareto_front: vec![candidate.clone()],
            best_feasible: Some(candidate),
            infeasible_geometry_count: 0,
            total_evaluations: 1,
            cancelled: false,
        });

        let before_src = state.history.doc.to_text();
        let apply_res = state.apply_study_candidate(7);
        assert!(
            apply_res.is_ok(),
            "apply_study_candidate failed: {apply_res:?}"
        );

        let after_src = state.history.doc.to_text();
        assert_ne!(before_src, after_src);
        assert!(after_src.contains("72.5 mm"));
        assert!(state.history.can_undo());

        let undo_res = state.undo();
        assert!(undo_res.is_ok());
        assert_eq!(state.history.doc.to_text(), before_src);
    }

    #[test]
    fn design_study_persistent_face_anchor_tracks_moving_face_across_dimension_changes()
    -> Result<(), String> {
        use super::{execute_design_study, extract_face_anchor_for_set};
        use crate::state::face_geometry_metrics;

        let mut state = StudioState::default();
        let _ = state
            .evaluate_and_sync_scene()
            .map_err(|e| format!("eval failed: {e}"))?;

        let (fixed_lbl, load_lbl) = {
            let eval = state
                .last_eval
                .as_ref()
                .ok_or_else(|| "missing last_eval".to_string())?;
            let body = eval
                .bodies
                .values()
                .next()
                .ok_or_else(|| "missing body".to_string())?;
            let mut x_min_face = None;
            let mut x_max_face = None;
            for fid in body.solid.face_ids() {
                let label = format!("Face {} (Body {})", fid.index(), body.id.0);
                if let Some(geom) = face_geometry_metrics(&state.scene, &label) {
                    if geom.normal[0] < -0.9 {
                        x_min_face = Some(label);
                    } else if geom.normal[0] > 0.9 {
                        x_max_face = Some(label);
                    }
                }
            }
            let fixed_lbl = x_min_face.ok_or_else(|| "missing X-min face".to_string())?;
            let load_lbl = x_max_face.ok_or_else(|| "missing X-max face".to_string())?;
            (fixed_lbl, load_lbl)
        };

        state
            .sim_set_fixed_support(Some(&fixed_lbl), None)
            .map_err(|e| format!("{e}"))?;
        state
            .sim_set_load(Some([0.0, 0.0, -1000.0]), Some(&load_lbl), None)
            .map_err(|e| format!("{e}"))?;

        state.seed_design_study_variables();
        state.design_study.variables.retain(|v| v.name == "width");
        if let Some(w) = state.design_study.variables.first_mut() {
            w.lower = 60.0;
            w.upper = 140.0;
        }
        state.design_study.method = StudyMethodKind::LatinHypercube;
        state.design_study.sample_count = 3;
        state.design_study.include_fea = true;

        let input = state.prepare_design_study_input(None)?;
        assert!(
            input.fixed_face_anchor.is_some(),
            "fixed_face_anchor must be extracted from baseline B-Rep"
        );
        assert!(
            input.load_face_anchor.is_some(),
            "load_face_anchor must be extracted from baseline B-Rep"
        );
        assert!(
            input.fixed_face_box.is_none() && input.load_face_box.is_none(),
            "static face boxes must not be used when persistent anchors exist"
        );
        assert!(extract_face_anchor_for_set(state.last_eval.as_deref(), &load_lbl).is_some());

        let result = execute_design_study(input)?;
        assert_eq!(result.total_evaluations, 3);
        assert_eq!(result.infeasible_geometry_count, 0);
        assert!(
            result
                .candidates
                .iter()
                .all(|c| c.metrics.is_some_and(|m| m.max_displacement_mm > 0.0)),
            "all candidates with varied width must resolve persistent BC faces and solve FEA"
        );
        Ok(())
    }
}
