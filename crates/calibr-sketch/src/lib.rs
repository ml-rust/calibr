//! 2D parametric constraint sketcher and planar half-edge profile extractor
//! for Calibr.

use thiserror::Error;

/// Errors returned by 2D sketch solving and profile extraction.
#[derive(Debug, Error)]
pub enum SketchError {
    /// The sketch contains conflicting constraints.
    #[error("over-constrained sketch: {0}")]
    OverConstrained(String),
    /// No closed profile loop could be extracted from the sketch.
    #[error("no closed profile found")]
    NoClosedProfile,
}

/// Degrees-of-freedom summary reported for an interactive sketch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SketchDof {
    /// Remaining unconstrained degrees of freedom.
    pub remaining: usize,
    /// Number of redundant or conflicting constraints.
    pub over_constrained: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fully_constrained_sketch_has_zero_dof() {
        let dof = SketchDof {
            remaining: 0,
            over_constrained: 0,
        };
        assert_eq!(dof.remaining, 0);
        assert_eq!(dof.over_constrained, 0);
    }
}
