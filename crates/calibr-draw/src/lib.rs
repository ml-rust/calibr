//! Associative 2D manufacturing drawings, hole tables, cosmetic threads,
//! ISO 286 fits, GD&T/MBD, and PDF/A-2b + DXF export for Calibr.

use thiserror::Error;

/// Errors returned during 2D drawing projection and export.
#[derive(Debug, Error)]
pub enum DrawError {
    /// Drawing view projection failed.
    #[error("projection error: {0}")]
    Projection(String),
    /// Referenced topology anchor no longer resolves.
    #[error("dangling annotation reference: {0}")]
    DanglingRef(String),
}

/// Drafting projection standard for orthographic drawing views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionStandard {
    /// ISO first-angle projection.
    IsoFirstAngle,
    /// ASME third-angle projection.
    AsmeThirdAngle,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_standards_are_distinct() {
        assert_ne!(
            ProjectionStandard::IsoFirstAngle,
            ProjectionStandard::AsmeThirdAngle
        );
    }
}
