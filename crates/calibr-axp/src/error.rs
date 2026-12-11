//! Error types for the in-process Calibr AXP host crate.

use thiserror::Error;

/// Errors returned by [`crate::CadSessionEngine`], [`crate::CalibrAxpHost`], and
/// [`crate::build_loopback_router`].
#[derive(Debug, Error)]
pub enum CalibrAxpError {
    /// Underlying AXP runtime or registry error.
    #[error("AXP runtime error: {0}")]
    Axp(#[from] axp_core::Error),

    /// Parametric CST, patch, expression, or lifecycle error.
    #[error("model error: {0}")]
    Model(#[from] calibr::model::ModelError),

    /// Feature evaluation or B-Rep kernel error.
    #[error("feature error: {0}")]
    Feature(#[from] calibr::features::FeatureError),

    /// AI command or 3D diff error.
    #[error("AI diff error: {0}")]
    Ai(#[from] calibr::ai::AiError),

    /// 2D sketch solver or diagnostic error.
    #[error("sketch error: {0}")]
    Sketch(#[from] calibr::sketch::SketchError),

    /// Simulation, meshing, or DFM error.
    #[error("simulation error: {0}")]
    Sim(#[from] calibr::sim::SimError),

    /// Mesh or interchange I/O error.
    #[error("interchange I/O error: {0}")]
    Io(#[from] calibr::io::IoError),

    /// STEP interchange error.
    #[error("STEP export error: {0}")]
    Step(#[from] calibr::step::StepError),

    /// Assembly mate or interference solver error.
    #[error("assembly error: {0}")]
    Assembly(#[from] calibr::assembly::AssemblyError),

    /// Fluid dynamics or aerodynamics CFD solver error.
    #[error("CFD error: {0}")]
    Cfd(#[from] cfdr::CfdError),

    /// Multi-body rigid dynamics simulation error.
    #[error("MBD error: {0}")]
    Mbd(#[from] calibr::mbd::MbdError),

    /// 2D engineering drawing projection or export error.
    #[error("drawing error: {0}")]
    Draw(#[from] calibr::draw::DrawError),

    /// CNC CAM toolpath or G-code post-processing error.
    #[error("CAM error: {0}")]
    Cam(#[from] calibr::cam::CamError),

    /// Optimistic concurrency check failed because document revision changed.
    #[error("revision conflict: expected {expected}, actual {actual}")]
    RevisionConflict {
        /// Revision expected by the caller.
        expected: u64,
        /// Current authoritative revision on the session engine.
        actual: u64,
    },

    /// Requested artifact or byte slice could not be retrieved.
    #[error("artifact not found or invalid byte range: {0}")]
    ArtifactNotFound(String),

    /// Invalid capability input parameter or unsupported option.
    #[error("invalid parameter: {0}")]
    InvalidInput(String),

    /// Undo or redo stack was empty.
    #[error("history stack empty: {0}")]
    HistoryEmpty(String),

    /// Viewport host error during screenshot capture.
    #[error("viewport error: {0}")]
    Viewport(String),

    /// Export path or filesystem I/O error.
    #[error("filesystem error: {0}")]
    Filesystem(String),

    /// Blocking compute task failed or panicked.
    #[error("blocking task join error: {0}")]
    TaskJoin(String),

    /// Operation was cooperatively cancelled before completion.
    #[error("operation cancelled")]
    Cancelled,

    /// BYOK LLM transport, protocol, or agent-loop error.
    #[error("LLM error: {0}")]
    Llm(String),

    /// Error propagated from the shared `axp-studio` runtime.
    #[error(transparent)]
    Studio(axp_studio::Error),
}

impl CalibrAxpError {
    /// Converts this error into an [`axp_core::Error`] suitable for in-process capability handlers.
    pub fn into_axp_error(self) -> axp_core::Error {
        match self {
            Self::Axp(err) => err,
            Self::Studio(err) => err.into_axp_error(),
            Self::RevisionConflict { expected, actual } => axp_core::Error::RevisionConflict {
                expected: format!("rev-{expected}"),
                current: Some(format!("rev-{actual}")),
            },
            Self::Cancelled => axp_core::Error::JobCancelled,
            Self::InvalidInput(reason) => axp_core::Error::InvalidParams { reason },
            other => axp_core::Error::JobSpawn {
                reason: other.to_string(),
            },
        }
    }
}

impl From<axp_studio::Error> for CalibrAxpError {
    fn from(err: axp_studio::Error) -> Self {
        match err {
            axp_studio::Error::Axp(inner) => Self::Axp(inner),
            axp_studio::Error::InvalidInput(msg) => Self::InvalidInput(msg),
            axp_studio::Error::ArtifactNotFound(msg) => Self::ArtifactNotFound(msg),
            axp_studio::Error::Filesystem(msg) => Self::Filesystem(msg),
            axp_studio::Error::Cancelled => Self::Cancelled,
            axp_studio::Error::Llm(msg) => Self::Llm(msg),
            other => Self::Studio(other),
        }
    }
}
