//! Mesh (STL, 3MF, OBJ, glTF) and 2D vector (true-arc DXF, SVG) interchange
//! for Calibr.

use thiserror::Error;

/// Errors returned by CAD mesh and vector interchange routines.
#[derive(Debug, Error)]
pub enum IoError {
    /// Underlying STEP codec error.
    #[error(transparent)]
    Step(#[from] calibr_step::StepError),
    /// Unsupported file format or extension.
    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),
}

/// Interchange formats supported by Calibr.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    /// ISO 10303-21 STEP B-Rep.
    Step,
    /// Binary STL triangle mesh.
    Stl,
    /// 3MF manufacturing package.
    ThreeMf,
    /// glTF 2.0 binary scene.
    Glb,
    /// True-arc ASCII DXF.
    Dxf,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_format_variants_exist() {
        assert_ne!(ExportFormat::Step, ExportFormat::Dxf);
    }
}
