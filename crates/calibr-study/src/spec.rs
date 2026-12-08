//! Public domain types, validation, and error definitions for parametric design studies.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Continuous design variable mapped to a `.calibr` `param <name> = <val><unit>` declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudyVariable {
    /// Parameter name in the target [`calibr_model::CstDocument`].
    pub name: String,
    /// Lower bound in [`Self::unit`].
    pub lower: f64,
    /// Upper bound in [`Self::unit`].
    pub upper: f64,
    /// Engineering unit suffix appended when formatting the parameter expression (e.g. `"mm"`).
    pub unit: String,
}

/// Scalar engineering metric extracted from CAD mass properties and static FEA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StudyMetric {
    /// Total solid mass in kilograms.
    MassKg,
    /// Peak element Von Mises equivalent stress in megapascals.
    MaxVonMisesMpa,
    /// Peak Euclidean nodal displacement magnitude in millimeters.
    MaxDisplacementMm,
    /// Minimum nodal Factor of Safety (`yield_strength_mpa / sigma_vm`).
    MinFactorOfSafety,
    /// Total solid volume in cubic millimeters.
    VolumeMm3,
    /// Total solid surface area in square millimeters.
    SurfaceAreaMm2,
}

/// Optimization direction applied to a [`StudyMetric`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StudyGoal {
    /// Minimize the target metric.
    Minimize(StudyMetric),
    /// Maximize the target metric.
    Maximize(StudyMetric),
}

impl StudyGoal {
    /// Returns the underlying [`StudyMetric`] targeted by this goal.
    #[must_use]
    pub const fn metric(self) -> StudyMetric {
        match self {
            Self::Minimize(m) | Self::Maximize(m) => m,
        }
    }

    /// Evaluates this goal as a minimization scalar (`value` for `Minimize`, `-value` for `Maximize`).
    #[must_use]
    pub fn signed_value(self, metrics: &CandidateMetrics) -> f64 {
        let value = metrics.get(self.metric());
        match self {
            Self::Minimize(_) => value,
            Self::Maximize(_) => -value,
        }
    }
}

/// Inequality bound on a [`StudyMetric`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ConstraintBound {
    /// Metric must satisfy `value <= limit`.
    LessOrEqual(f64),
    /// Metric must satisfy `value >= limit`.
    GreaterOrEqual(f64),
}

impl ConstraintBound {
    /// Returns the scalar threshold value of this bound.
    #[must_use]
    pub(crate) const fn limit(self) -> f64 {
        match self {
            Self::LessOrEqual(v) | Self::GreaterOrEqual(v) => v,
        }
    }
}

/// Design constraint enforcing a [`ConstraintBound`] on a [`StudyMetric`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StudyConstraint {
    /// Constrained engineering metric.
    pub metric: StudyMetric,
    /// Feasible inequality bound.
    pub bound: ConstraintBound,
}

impl StudyConstraint {
    /// Returns non-negative constraint violation (`0.0` when satisfied, `> 0.0` when violated).
    #[must_use]
    pub fn violation(&self, metrics: &CandidateMetrics) -> f64 {
        let value = metrics.get(self.metric);
        let limit = self.bound.limit();
        if value.is_nan() || limit.is_nan() {
            return f64::INFINITY;
        }
        match self.bound {
            ConstraintBound::LessOrEqual(limit) => (value - limit).max(0.0),
            ConstraintBound::GreaterOrEqual(limit) => (limit - value).max(0.0),
        }
    }

    /// Returns signed inequality margin (`>= 0.0` when feasible, `< 0.0` when violated)
    /// matching SLSQP `ConstraintType::Inequality` conventions.
    #[must_use]
    pub fn slsqp_margin(&self, metrics: &CandidateMetrics) -> f64 {
        let value = metrics.get(self.metric);
        match self.bound {
            ConstraintBound::LessOrEqual(limit) => limit - value,
            ConstraintBound::GreaterOrEqual(limit) => value - limit,
        }
    }
}

/// Search or sampling algorithm used to explore the parametric design space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StudyMethod {
    /// Maximin Latin Hypercube Design of Experiments sampling.
    LatinHypercube {
        /// Number of stratified design samples (`>= 1`).
        n_samples: usize,
        /// Deterministic PRNG seed.
        seed: u64,
    },
    /// Constrained multi-objective Non-dominated Sorting Genetic Algorithm II (NSGA-II).
    Nsga2 {
        /// Population size per generation (`>= 4`).
        pop_size: usize,
        /// Number of evolutionary generations.
        generations: usize,
        /// Deterministic PRNG seed.
        seed: u64,
    },
    /// Single-objective Sequential Least Squares Programming (SLSQP) with LHS warm-start.
    Slsqp {
        /// Maximum SQP iterations (`>= 1`).
        max_iter: usize,
    },
}

/// Complete specification of a parametric design study or optimization run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudySpec {
    /// Human-readable study name.
    pub name: String,
    /// Continuous design variables and box bounds.
    pub variables: Vec<StudyVariable>,
    /// One or more optimization objectives (`Slsqp` requires exactly one).
    pub objectives: Vec<StudyGoal>,
    /// Inequality constraints enforced on feasible candidates.
    pub constraints: Vec<StudyConstraint>,
    /// Search or sampling strategy.
    pub method: StudyMethod,
    /// Material yield strength in megapascals used for Factor of Safety evaluation.
    pub yield_strength_mpa: f64,
    /// Material mass density in `kg/m^3` used for CAD mass evaluation.
    pub density_kg_m3: f64,
}

impl StudySpec {
    /// Validates variables, bounds, objectives, constraints, material properties, and method options.
    pub fn validate(&self) -> Result<(), StudyError> {
        if self.variables.is_empty() {
            return Err(StudyError::InvalidSpec(
                "study must define at least one design variable".to_string(),
            ));
        }

        let mut seen_names = BTreeSet::new();
        for var in &self.variables {
            if var.name.trim().is_empty() {
                return Err(StudyError::InvalidSpec(
                    "variable name must be non-empty".to_string(),
                ));
            }
            if !seen_names.insert(var.name.as_str()) {
                return Err(StudyError::InvalidSpec(format!(
                    "duplicate variable name '{}'",
                    var.name
                )));
            }
            if !var.lower.is_finite() || !var.upper.is_finite() {
                return Err(StudyError::InvalidSpec(format!(
                    "variable '{}' bounds must be finite, got [{}, {}]",
                    var.name, var.lower, var.upper
                )));
            }
            if var.lower >= var.upper {
                return Err(StudyError::InvalidSpec(format!(
                    "variable '{}' requires lower < upper, got [{}, {}]",
                    var.name, var.lower, var.upper
                )));
            }
        }

        if self.objectives.is_empty() {
            return Err(StudyError::InvalidSpec(
                "study must define at least one objective".to_string(),
            ));
        }

        for constraint in &self.constraints {
            let limit = constraint.bound.limit();
            if !limit.is_finite() {
                return Err(StudyError::InvalidSpec(format!(
                    "constraint bound on {:?} must be finite, got {limit}",
                    constraint.metric
                )));
            }
        }

        if !self.yield_strength_mpa.is_finite() || self.yield_strength_mpa <= 0.0 {
            return Err(StudyError::InvalidSpec(format!(
                "yield_strength_mpa must be finite and positive, got {}",
                self.yield_strength_mpa
            )));
        }
        if !self.density_kg_m3.is_finite() || self.density_kg_m3 <= 0.0 {
            return Err(StudyError::InvalidSpec(format!(
                "density_kg_m3 must be finite and positive, got {}",
                self.density_kg_m3
            )));
        }

        match self.method {
            StudyMethod::LatinHypercube { n_samples, .. } => {
                if n_samples == 0 {
                    return Err(StudyError::InvalidSpec(
                        "LatinHypercube requires n_samples >= 1".to_string(),
                    ));
                }
            }
            StudyMethod::Nsga2 { pop_size, .. } => {
                if pop_size < 4 {
                    return Err(StudyError::InvalidSpec(format!(
                        "Nsga2 requires pop_size >= 4, got {pop_size}"
                    )));
                }
            }
            StudyMethod::Slsqp { max_iter } => {
                if self.objectives.len() != 1 {
                    return Err(StudyError::InvalidSpec(format!(
                        "Slsqp requires exactly 1 objective, got {}",
                        self.objectives.len()
                    )));
                }
                if max_iter == 0 {
                    return Err(StudyError::InvalidSpec(
                        "Slsqp requires max_iter >= 1".to_string(),
                    ));
                }
            }
        }

        Ok(())
    }

    /// Computes the total non-negative constraint violation for `metrics`.
    #[must_use]
    pub fn total_constraint_violation(&self, metrics: &CandidateMetrics) -> f64 {
        self.constraints.iter().map(|c| c.violation(metrics)).sum()
    }
}

/// Scalar engineering metrics evaluated for a single design candidate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CandidateMetrics {
    /// Total solid mass in kilograms.
    pub mass_kg: f64,
    /// Peak element Von Mises stress in megapascals.
    pub max_von_mises_mpa: f64,
    /// Peak Euclidean nodal displacement magnitude in millimeters.
    pub max_displacement_mm: f64,
    /// Minimum nodal Factor of Safety.
    pub min_fos: f64,
    /// Total solid volume in cubic millimeters.
    pub volume_mm3: f64,
    /// Total solid surface area in square millimeters.
    pub surface_area_mm2: f64,
}

impl CandidateMetrics {
    /// Returns the scalar value corresponding to `metric`.
    #[must_use]
    pub const fn get(&self, metric: StudyMetric) -> f64 {
        match metric {
            StudyMetric::MassKg => self.mass_kg,
            StudyMetric::MaxVonMisesMpa => self.max_von_mises_mpa,
            StudyMetric::MaxDisplacementMm => self.max_displacement_mm,
            StudyMetric::MinFactorOfSafety => self.min_fos,
            StudyMetric::VolumeMm3 => self.volume_mm3,
            StudyMetric::SurfaceAreaMm2 => self.surface_area_mm2,
        }
    }

    /// Returns `true` when every recorded metric field is finite.
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        self.mass_kg.is_finite()
            && self.max_von_mises_mpa.is_finite()
            && self.max_displacement_mm.is_finite()
            && self.min_fos.is_finite()
            && self.volume_mm3.is_finite()
            && self.surface_area_mm2.is_finite()
    }
}

/// Feasibility classification of an evaluated [`DesignCandidate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CandidateStatus {
    /// Geometry regenerated, simulation succeeded, and all constraints were satisfied.
    Feasible,
    /// Geometry and simulation succeeded, but one or more constraints were violated.
    ConstraintViolated {
        /// Sum of positive constraint violations across all [`StudySpec::constraints`].
        total_violation: f64,
    },
    /// CAD regeneration, meshing, or FEA failed for this parameter combination.
    InfeasibleGeometry {
        /// Diagnostic message describing why the candidate could not be evaluated.
        reason: String,
    },
}

/// Single evaluated design point recorded during a study.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignCandidate {
    /// Zero-based deterministic candidate identifier in evaluation order.
    pub id: usize,
    /// Parameter values keyed deterministically by variable name.
    pub params: BTreeMap<String, f64>,
    /// Evaluated metrics when the candidate geometry was valid.
    pub metrics: Option<CandidateMetrics>,
    /// Feasibility status of this candidate.
    pub status: CandidateStatus,
    /// Non-dominated Pareto rank (`Some(0)` is the non-dominated front).
    pub pareto_rank: Option<usize>,
    /// NSGA-II crowding distance within [`Self::pareto_rank`].
    pub crowding_distance: Option<f64>,
}

/// Aggregate output returned by [`crate::runner::run_study`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudyResult {
    /// All unique design candidates evaluated during the study.
    pub candidates: Vec<DesignCandidate>,
    /// Rank-0 feasible non-dominated Pareto front sorted deterministically by objective 0.
    pub pareto_front: Vec<DesignCandidate>,
    /// Feasible candidate minimizing objective 0, if any feasible design was found.
    pub best_feasible: Option<DesignCandidate>,
    /// Number of unique candidates that failed with [`CandidateStatus::InfeasibleGeometry`].
    pub infeasible_geometry_count: usize,
    /// Total number of uncached evaluator invocations executed.
    pub total_evaluations: usize,
    /// `true` when execution stopped early due to a cancellation request.
    pub cancelled: bool,
}

/// Errors returned by parametric design study validation, evaluation, and optimization.
#[derive(Debug, Error)]
pub enum StudyError {
    /// Study was cancelled via its cooperative cancellation token.
    #[error("design study cancelled")]
    Cancelled,
    /// Study specification failed validation.
    #[error("invalid study specification: {0}")]
    InvalidSpec(String),
    /// Underlying optimization or sampling algorithm failed.
    #[error("optimizer error: {0}")]
    Optimizer(String),
    /// Parametric CST document or patch application failed.
    #[error("model error: {0}")]
    Model(String),
    /// Parametric feature-tree evaluation failed.
    #[error("feature evaluation error: {0}")]
    Feature(String),
    /// Meshing or finite-element simulation failed.
    #[error("simulation error: {0}")]
    Sim(String),
}
