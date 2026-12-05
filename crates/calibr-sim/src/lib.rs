//! Watertight Tet4/Tet10 meshing, [`femr`] FEA bridge, live GPU DFM linter,
//! and Monte Carlo tolerance stack-up for Calibr.

use thiserror::Error;

/// Errors returned during meshing, FEA solving, or DFM checks.
#[derive(Debug, Error)]
pub enum SimError {
    /// Input solid is not watertight for volume meshing.
    #[error("non-watertight solid: {0}")]
    NonWatertight(String),
    /// Solver failed to converge or encountered a singular stiffness matrix.
    #[error("solver error: {0}")]
    Solver(String),
}

/// Supported finite-element study types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudyKind {
    /// Linear static structural stress and displacement.
    LinearStatic,
    /// Undamped natural frequency modal analysis.
    Modal,
    /// Linear eigenvalue buckling analysis.
    Buckling,
    /// Steady-state thermal conduction.
    Thermal,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn study_kind_variants_are_distinct() {
        assert_ne!(StudyKind::LinearStatic, StudyKind::Modal);
    }
}
