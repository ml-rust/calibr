//! Error types for 2D parametric sketching, solving, projection, and profile extraction.

use thiserror::Error;

/// Errors returned by 2D sketch construction, solving, projection, and profile extraction.
#[derive(Debug, Error)]
pub enum SketchError {
    /// Underlying geometric constraint solver error.
    #[error("constraint solver error: {0}")]
    Constraint(#[from] cadr::constraints::ConstraintError),

    /// Exact geometric predicate error.
    #[error("predicate error: {0}")]
    Predicate(#[from] cadr::predicates::PredicateError),

    /// Underlying B-Rep geometry or topology error.
    #[error("B-Rep kernel error: {0}")]
    Brep(#[from] cadr::brep::BrepError),

    /// Parametric model or persistent naming error.
    #[error("model error: {0}")]
    Model(#[from] calibr_model::ModelError),

    /// Tensor backend or linear algebra execution error.
    #[error("tensor backend error: {0}")]
    Numr(#[from] numr::error::Error),

    /// Referenced sketch entity or constraint identifier does not exist.
    #[error("unknown sketch entity: {0}")]
    UnknownEntity(String),

    /// Sketch contains redundant or conflicting constraints.
    #[error("over-constrained sketch: {0}")]
    OverConstrained(String),

    /// Sketch constraints cannot be satisfied simultaneously.
    #[error("inconsistent sketch constraints: {0}")]
    Inconsistent(String),

    /// No closed non-degenerate profile loop exists in the sketch.
    #[error("no closed profile found")]
    NoClosedProfile,

    /// Sketch geometry or input parameter is degenerate or non-finite.
    #[error("degenerate geometry: {0}")]
    DegenerateGeometry(String),

    /// Associative projection of a 3D B-Rep edge onto the sketch plane failed.
    #[error("projection failed: {0}")]
    ProjectionFailed(String),

    /// Requested sketch edit or constraint configuration is invalid.
    #[error("invalid sketch operation: {0}")]
    InvalidOperation(String),
}
