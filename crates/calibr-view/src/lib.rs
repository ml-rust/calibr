//! 120 Hz CAD viewport controller, CAD shading modes, SAH BVH sub-element
//! picking, and generic 3D diff overlays for Calibr.

use thiserror::Error;

/// Errors returned by viewport rendering and picking routines.
#[derive(Debug, Error)]
pub enum ViewError {
    /// Camera parameters are degenerate (e.g., coincident eye and target).
    #[error("invalid camera state: {0}")]
    InvalidCamera(String),
}

/// Visual shading modes supported by the CAD viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadingMode {
    /// Shaded faces with sharp analytic silhouette edges.
    ShadedWithEdges,
    /// Wireframe edges only.
    Wireframe,
    /// Hidden-line removed technical view.
    HiddenLine,
    /// Zebra stripe surface continuity inspection.
    Zebra,
    /// Gaussian and mean curvature colormap.
    Curvature,
    /// Draft angle analysis relative to pull direction.
    DraftAngle,
}

/// Generic diff classification tag for 3D visual diff rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffTag {
    /// Geometry unchanged between revisions.
    Unchanged,
    /// Geometry added in the target revision.
    Added,
    /// Geometry removed from the base revision.
    Removed,
    /// Geometry modified between revisions.
    Modified,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shading_modes_and_diff_tags_are_distinct() {
        assert_ne!(ShadingMode::ShadedWithEdges, ShadingMode::Zebra);
        assert_ne!(DiffTag::Added, DiffTag::Removed);
    }
}
