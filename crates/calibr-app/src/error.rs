//! Error types for Calibr Studio UI composition, font rasterization, and screenshot export.

use thiserror::Error;

/// Unified error type returned by Studio compositing, scene setup, and headless export.
#[derive(Debug, Error)]
pub enum AppError {
    /// 3D viewport camera, picking, section, or software rasterization error.
    #[error("viewport error: {0}")]
    View(#[from] calibr::view::ViewError),

    /// Parametric CST document, DAG, configuration, or store error.
    #[error("model error: {0}")]
    Model(#[from] calibr::model::ModelError),

    /// Parametric 3D feature evaluation or PTN error.
    #[error("feature error: {0}")]
    Feature(#[from] calibr::features::FeatureError),

    /// 2D parametric sketch constraint or profile error.
    #[error("sketch error: {0}")]
    Sketch(#[from] calibr::sketch::SketchError),

    /// ISO 10303-21 STEP import, healing, or export error.
    #[error("STEP error: {0}")]
    Step(#[from] calibr::step::StepError),

    /// Interchange mesh or vector export error.
    #[error("interchange I/O error: {0}")]
    Io(#[from] calibr::io::IoError),

    /// Underlying `cadr` B-Rep kernel error.
    #[error("B-Rep kernel error: {0}")]
    Brep(#[from] cadr::brep::BrepError),

    /// Underlying `cadr` NURBS curve or surface error.
    #[error("NURBS error: {0}")]
    Nurbs(#[from] cadr::nurbs::NurbsError),

    /// Underlying `cadr` half-edge mesh processing or B-Rep conversion error.
    #[error("mesh error: {0}")]
    Mesh(#[from] cadr::mesh::MeshError),

    /// Parametric AI command, diff, or diagnostic error.
    #[error("AI error: {0}")]
    Ai(#[from] calibr::ai::AiError),

    /// End-to-end engineering benchmark error.
    #[error("benchmark error: {0}")]
    Bench(#[from] calibr_bench::BenchError),

    /// Filesystem read or write error.
    #[error("filesystem I/O error: {0}")]
    StdIo(#[from] std::io::Error),

    /// Manifest JSON serialization or formatting error.
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    /// Font loading or glyph rasterization error.
    #[error("font error: {0}")]
    Font(String),

    /// 2D UI pixmap or compositing error.
    #[error("UI render error: {0}")]
    Render(String),

    /// Command-line invocation or argument error.
    #[error("CLI error: {0}")]
    Cli(String),
}
