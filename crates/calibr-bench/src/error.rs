//! Typed error hierarchy for `calibr-bench` workflows and assertions.

use cadr::brep::BrepError;
use cadr::hlr::HlrError;
use calibr::assembly::AssemblyError;
use calibr::cam::CamError;
use calibr::draw::DrawError;
use calibr::features::FeatureError;
use calibr::model::ModelError;
use calibr::sim::SimError;
use calibr::sketch::SketchError;
use calibr::view::ViewError;
use thiserror::Error;

/// Unified error returned by benchmark execution, verification, and serialization.
#[derive(Debug, Error)]
pub enum BenchError {
    /// Parametric feature or kernel modeling error.
    #[error("feature evaluation error: {0}")]
    Feature(#[from] FeatureError),

    /// Parametric CST document, IR, or patch error.
    #[error("model error: {0}")]
    Model(#[from] ModelError),

    /// Planar 2D sketch or profile extraction error.
    #[error("sketch error: {0}")]
    Sketch(#[from] SketchError),

    /// Direct B-Rep geometry or topology error.
    #[error("B-Rep error: {0}")]
    Brep(#[from] BrepError),

    /// Hidden-line removal or 2D section-plane projection error.
    #[error("HLR projection error: {0}")]
    Hlr(#[from] HlrError),

    /// Assembly mate solving, interference, BOM, or hardware error.
    #[error("assembly error: {0}")]
    Assembly(#[from] AssemblyError),

    /// 2D engineering drawing projection, annotation, or export error.
    #[error("drawing error: {0}")]
    Draw(#[from] DrawError),

    /// Meshing or structural/modal/contact FEA error.
    #[error("simulation error: {0}")]
    Sim(#[from] SimError),

    /// CAM toolpath generation, dexel gouge, collision, or G-code error.
    #[error("CAM error: {0}")]
    Cam(#[from] CamError),

    /// Viewport scene, camera, section, or rendering error.
    #[error("viewport error: {0}")]
    View(#[from] ViewError),

    /// Filesystem I/O error writing benchmark reports or CAD/CAM outputs.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization error when emitting `benchmark-report.json`.
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    /// Hard quantitative engineering or benchmark gate failure.
    #[error("benchmark assertion failed: {0}")]
    AssertionFailed(String),

    /// Unknown benchmark project slug.
    #[error("unknown benchmark project: `{0}`")]
    UnknownProject(String),

    /// Contextual failure identifying the failing body or feature stage alongside its root error.
    #[error("{context}: {source}")]
    Context {
        /// Operation, body, or feature stage label.
        context: String,
        /// Underlying failure returned by `calibr` or `cadr`.
        #[source]
        source: Box<Self>,
    },
}
