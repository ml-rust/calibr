//! Error types returned during STEP parsing, decoding, healing, and export.

use thiserror::Error;

/// Errors returned during STEP parsing, decoding, healing, or export.
#[derive(Debug, Error)]
pub enum StepError {
    /// Lexical or syntactic error in an ISO 10303-21 Part-21 stream.
    #[error("STEP parse error at line {line}: {message}")]
    Parse {
        /// 1-based line number where the syntax error occurred.
        line: usize,
        /// Human-readable diagnostic message.
        message: String,
    },
    /// Parenthesis nesting depth exceeded the parser security limit.
    #[error("STEP nesting limit exceeded ({0})")]
    NestingLimitExceeded(usize),
    /// Entity reference graph contains a cycle involving `#id`.
    #[error("STEP cyclic entity reference at #{0}")]
    CyclicReference(u64),
    /// STEP entity instance `#id` has missing, out-of-range, or invalid attributes.
    #[error("invalid STEP entity #{id}: {message}")]
    InvalidEntity {
        /// Entity instance identifier (`#id`).
        id: u64,
        /// Description of the invalid entity or attribute.
        message: String,
    },
    /// Unsupported STEP application protocol, schema, or entity construct.
    #[error("unsupported STEP entity or construct: {0}")]
    Unsupported(String),
    /// Underlying B-Rep kernel geometry or topology error.
    #[error("B-Rep geometry error: {0}")]
    Geometry(#[from] cadr::brep::BrepError),
    /// Underlying NURBS curve or surface construction error.
    #[error("NURBS error: {0}")]
    Nurbs(#[from] cadr::nurbs::NurbsError),
    /// Vendor geometry healing pipeline failure.
    #[error("STEP healing error: {0}")]
    Healing(String),
    /// STEP export failure.
    #[error("STEP export error: {0}")]
    Export(String),
}
