//! Multi-body 3D feature modeling, direct-edit delta operations, and V-die
//! sheet metal for Calibr.

use thiserror::Error;

/// Errors returned by 3D feature evaluation.
#[derive(Debug, Error)]
pub enum FeatureError {
    /// Feature input parameter is out of valid geometric bounds.
    #[error("invalid feature parameter: {0}")]
    InvalidParameter(String),
    /// Underlying geometry kernel error.
    #[error("kernel error: {0}")]
    Kernel(String),
}

/// Non-destructive direct-edit operation layered on native or imported solids.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DirectEditOp {
    /// Offset selected faces along their outward normals.
    OffsetFace {
        /// Signed offset distance in millimeters.
        distance_mm: f64,
    },
    /// Remove selected faces and heal the surrounding boundary.
    DeleteFace,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_edit_op_preserves_distance() {
        let op = DirectEditOp::OffsetFace { distance_mm: 1.5 };
        assert_eq!(op, DirectEditOp::OffsetFace { distance_mm: 1.5 });
    }
}
