//! Error types returned by CAD viewport camera, picking, section, and rendering operations.

use thiserror::Error;

/// Errors returned by viewport setup, geometry conversion, sectioning, and image export.
#[derive(Debug, Error)]
pub enum ViewError {
    /// Geometry kernel or B-Rep tessellation error.
    #[error("geometry kernel error: {0}")]
    Geometry(#[from] cadr::brep::BrepError),
    /// Camera parameters are invalid or degenerate (e.g., coincident eye and target).
    #[error("invalid camera state: {0}")]
    InvalidCamera(String),
    /// Section plane normal or origin is non-finite or zero-length.
    #[error("invalid section plane: {0}")]
    InvalidSectionPlane(String),
    /// Viewport dimensions or supersampling configuration are invalid.
    #[error("invalid viewport dimensions: {0}x{1}")]
    InvalidViewport(u32, u32),
    /// PNG encoding failed.
    #[error("PNG encode error: {0}")]
    PngEncode(String),
    /// Operation requires at least one visible body in the scene.
    #[error("scene has no visible geometry")]
    EmptyScene,
    /// GPU shader or pipeline initialization failed.
    #[error("GPU pipeline error: {0}")]
    Gpu(String),
}
