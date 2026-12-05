//! Pure-Rust STEP AP214/AP242 (ISO 10303-21) reader, writer, and vendor
//! geometry healing pipeline for Calibr.

use thiserror::Error;

/// Errors returned during STEP parsing, healing, or export.
#[derive(Debug, Error)]
pub enum StepError {
    /// Syntax error in an ISO 10303-21 Part 21 stream.
    #[error("invalid STEP syntax: {0}")]
    Parse(String),
    /// Unsupported STEP schema or entity type.
    #[error("unsupported STEP entity: {0}")]
    Unsupported(String),
}

/// Supported STEP application protocol targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepProtocol {
    /// ISO 10303-214 automotive mechanical design.
    Ap214,
    /// ISO 10303-242 managed model-based 3D engineering (with PMI).
    Ap242,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_protocol_variants_are_distinct() {
        assert_ne!(StepProtocol::Ap214, StepProtocol::Ap242);
    }
}
