//! Parametric feature-tree evaluation engine with configuration resolution and deterministic parallelism.

mod eval;
mod features;
mod operations;
mod patterns;
mod types;

pub use eval::{
    evaluate_document, evaluate_document_with_ops, evaluate_document_with_ops_and_store,
    evaluate_document_with_store,
};
pub use types::{
    BodyState, DatumAxis, DatumPlane, DatumPoint, EvaluatorConfig, PartEvaluation, RegenCacheStats,
    TappedHoleMetadata,
};

pub(crate) use types::{EvalOutput, UpdatedBody};

#[cfg(test)]
use std::collections::BTreeMap;
#[cfg(test)]
use std::f64::consts::FRAC_PI_2;

#[cfg(test)]
use calibr_model::{BodyId, ConfigId, CstDocument, FeatureId, ModelStore};
#[cfg(test)]
use calibr_sketch::Sketch2d;

#[cfg(test)]
use crate::spec::{BodyRole, FeatureOp, FeatureTargetBody, ProfileSource, SketchPlaneSpec};

#[cfg(test)]
#[path = "../evaluator_tests.rs"]
mod tests;
