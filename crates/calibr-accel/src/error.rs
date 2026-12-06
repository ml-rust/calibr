//! Error types for conditional rules evaluation and mechanical design accelerators.

use thiserror::Error;

/// Error returned by the conditional rules engine or engineering design accelerators.
#[derive(Debug, Error)]
pub enum AccelError {
    /// Invalid physical or geometric input parameter.
    #[error("invalid engineering input for {field}: {reason}")]
    InvalidInput {
        /// Parameter or field name.
        field: &'static str,
        /// Reason validation failed.
        reason: String,
    },

    /// Undefined parameter referenced during rule evaluation.
    #[error("unknown rule parameter: {0}")]
    UnknownParameter(String),

    /// Undefined feature referenced during rule evaluation.
    #[error("unknown rule feature id: {0}")]
    UnknownFeature(u64),

    /// Arithmetic domain error (division by zero, negative sqrt, non-finite result).
    #[error("rule arithmetic error: {0}")]
    Arithmetic(String),

    /// Sandboxed rule evaluation exceeded its deterministic step budget.
    #[error("rule evaluation exceeded maximum step budget ({0})")]
    StepLimitExceeded(usize),

    /// Parametric document or patch error from `calibr-model`.
    #[error("model error: {0}")]
    Model(#[from] calibr_model::ModelError),

    /// B-Rep solid generation error from `cadr`.
    #[error("B-Rep kernel error: {0}")]
    Brep(#[from] cadr::brep::BrepError),
}
