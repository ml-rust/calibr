//! Error types for associative 2D drawing projection, tolerancing, and export.

use thiserror::Error;

/// Errors returned during 2D drawing projection, PTN resolution, tolerancing, and export.
#[derive(Debug, Error)]
pub enum DrawError {
    /// Error propagated from analytic hidden-line removal or section slicing.
    #[error("HLR error: {0}")]
    Hlr(#[from] cadr::hlr::HlrError),
    /// Error propagated from B-Rep topology or geometry operations.
    #[error("B-Rep error: {0}")]
    Brep(#[from] cadr::brep::BrepError),
    /// Error propagated from parametric model or PTN resolution.
    #[error("model error: {0}")]
    Model(#[from] calibr_model::ModelError),
    /// Referenced topological anchor is deleted, missing history, or geometrically incompatible.
    #[error("dangling drawing anchor: {0}")]
    DanglingAnchor(String),
    /// Associative dimension geometry, inputs, or evaluation failed.
    #[error("invalid dimension: {0}")]
    InvalidDimension(String),
    /// ISO 286 tolerance grade, fit class, or nominal size lookup failed.
    #[error("ISO 286 lookup error: {0}")]
    Iso286Lookup(String),
    /// Geometric dimensioning and tolerancing frame failed semantic validation.
    #[error("invalid GD&T specification: {0}")]
    InvalidGdt(String),
    /// Vector export (`SVG`, `DXF`, or `PDF/A-2b`) failed.
    #[error("export error: {0}")]
    Export(String),
    /// External reference (XREF) disk loading or resolution failed.
    #[error("XREF error: {0}")]
    Xref(#[from] crate::xref::XrefError),
}

#[cfg(test)]
mod tests {
    use super::DrawError;

    #[test]
    fn draw_error_formats_expected_variants() {
        let err = DrawError::DanglingAnchor("face deleted".to_string());
        assert_eq!(err.to_string(), "dangling drawing anchor: face deleted");

        let iso = DrawError::Iso286Lookup("unsupported grade IT12".to_string());
        assert_eq!(
            iso.to_string(),
            "ISO 286 lookup error: unsupported grade IT12"
        );
    }
}
