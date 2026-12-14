//! Parametric Design Studies, Design of Experiments, and Multi-Objective Optimization for Calibr.
//!
//! Built on [`solvr::optimize`], [`calibr_model`], [`calibr_features`], and [`calibr_sim`], this
//! crate explores parametric `.calibr` design spaces via Latin Hypercube Sampling, constrained
//! NSGA-II, and bounded SLSQP while handling CAD regeneration or meshing failures non-fatally.

pub mod evaluator;
pub mod runner;
pub mod spec;

pub use evaluator::{
    CadFeaEvaluator, FeaEvalConfig, FeaLoadBuilder, StudyEvaluator, apply_candidate_to_document,
    collect_face_nodes_and_tris_on_mesh, resolve_face_anchor_on_body,
};
pub use runner::run_study;
pub use spec::{
    CandidateMetrics, CandidateStatus, ConstraintBound, DesignCandidate, StudyConstraint,
    StudyError, StudyGoal, StudyMethod, StudyMetric, StudyResult, StudySpec, StudyVariable,
};
