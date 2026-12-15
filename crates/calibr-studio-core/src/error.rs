//! Error types for the host-agnostic Calibr studio session core.

use cadr::brep::BrepError;
use calibr_draw::DrawError;
use calibr_features::FeatureError;
use calibr_io::IoError;
use calibr_model::ModelError;
use calibr_sim::SimError;
use calibr_step::StepError;
use calibr_view::ViewError;
use thiserror::Error;

/// Unified error returned by [`crate::StudioCoreSession`] and [`crate::CommandHistory`].
#[derive(Debug, Error)]
pub enum StudioCoreError {
    /// CST parsing, validation, or patch application error.
    #[error("model error: {0}")]
    Model(#[from] ModelError),
    /// Parametric feature evaluation error.
    #[error("feature evaluation error: {0}")]
    Feature(#[from] FeatureError),
    /// Viewport scene or software rasterization error.
    #[error("viewport error: {0}")]
    View(#[from] ViewError),
    /// STEP AP214/AP242 serialization error.
    #[error("STEP export error: {0}")]
    Step(#[from] StepError),
    /// IGES or mesh interchange serialization error.
    #[error("interchange I/O error: {0}")]
    Io(#[from] IoError),
    /// B-Rep kernel topology or tessellation error.
    #[error("B-Rep kernel error: {0}")]
    Brep(#[from] BrepError),
    /// Tetrahedral meshing or FEA solver error.
    #[error("simulation error: {0}")]
    Sim(#[from] SimError),
    /// 2D drawing projection error.
    #[error("drawing error: {0}")]
    Draw(#[from] DrawError),
    /// Invalid caller input (for example an empty parameter name or unsupported shading mode).
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Operation requires at least one visible or evaluated body.
    #[error("scene has no exportable geometry")]
    EmptyScene,
}
