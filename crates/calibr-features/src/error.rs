//! Error types for parametric 3D feature evaluation, kernel operations, and PTN resolution.

use cadr::brep::BrepError;
use calibr_model::{BodyId, FeatureId, ModelError};
use calibr_sketch::SketchError;
use thiserror::Error;

/// Errors returned by 3D feature evaluation, direct edits, and kernel boundaries.
#[derive(Debug, Error)]
pub enum FeatureError {
    /// Feature input parameter is missing, invalid, or out of geometric bounds.
    #[error("invalid feature parameter: {0}")]
    InvalidParameter(String),

    /// Parametric model, expression, DAG, or configuration error.
    #[error("model error: {0}")]
    Model(#[from] ModelError),

    /// 2D sketch or profile extraction error.
    #[error("sketch error: {0}")]
    Sketch(#[from] SketchError),

    /// Underlying geometry kernel error.
    #[error("kernel error: {0}")]
    Kernel(#[from] BrepError),

    /// Referenced body identifier does not exist in the evaluated model.
    #[error("missing body {0}")]
    MissingBody(BodyId),

    /// Referenced feature identifier does not exist in the feature DAG.
    #[error("missing feature {0}")]
    MissingFeature(FeatureId),

    /// Referenced named sketch was not provided for evaluation.
    #[error("missing sketch `{0}`")]
    MissingSketch(String),

    /// Persistent topological naming anchor could not resolve to a live entity.
    #[error("unresolved PTN anchor in feature {feature}: {reason}")]
    PtnUnresolved {
        /// Feature identifier whose PTN anchor failed to resolve.
        feature: FeatureId,
        /// Exact resolution failure detail without silent fallback.
        reason: String,
    },

    /// Requested feature operation or geometry variant is unsupported.
    #[error("unsupported feature: {0}")]
    UnsupportedFeature(String),

    /// Operation produced non-manifold, open, or empty topology.
    #[error("non-manifold topology: {0}")]
    NonManifold(String),
}
