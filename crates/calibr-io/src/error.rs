//! Error types returned during mesh, 2D vector, and robotics interchange operations.

use thiserror::Error;

/// Errors returned by CAD mesh, 2D vector, and URDF interchange routines.
#[derive(Debug, Error)]
pub enum IoError {
    /// Underlying STEP codec error.
    #[error("STEP error: {0}")]
    Step(#[from] calibr_step::StepError),
    /// Underlying B-Rep kernel geometry or topology error.
    #[error("B-Rep geometry error: {0}")]
    Geometry(#[from] cadr::brep::BrepError),
    /// Underlying NURBS curve or surface error.
    #[error("NURBS error: {0}")]
    Nurbs(#[from] cadr::nurbs::NurbsError),
    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Invalid caller input, configuration, or mesh invariant violation.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Lexical or syntactic error while parsing an interchange payload.
    #[error("{format} parse error: {message}")]
    Parse {
        /// Format identifier where parsing failed.
        format: String,
        /// Human-readable diagnostic message.
        message: String,
    },
    /// Unsupported file format or extension.
    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),
    /// Parser allocation or structural limit exceeded (OOM or decompression-bomb guard).
    #[error("allocation limit exceeded in {context}: requested {requested}, limit {limit}")]
    AllocationLimitExceeded {
        /// Parser or format context where the limit was exceeded.
        context: String,
        /// Requested item count, byte count, or nesting depth.
        requested: usize,
        /// Maximum permitted limit.
        limit: usize,
    },
}
