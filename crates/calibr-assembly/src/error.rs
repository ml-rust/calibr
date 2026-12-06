//! Error types returned by assembly construction, mating, hardware generation, BOM rollup, and export.

use thiserror::Error;

/// Errors returned by assembly scene operations, mate solving, interference analysis, BOM generation, and export.
#[derive(Debug, Error)]
pub enum AssemblyError {
    /// Assembly mates are mutually inconsistent or reference conflicting grounded fixtures.
    #[error("conflicting assembly mates: {0}")]
    MateConflict(String),

    /// Referenced component instance does not exist in the assembly scene.
    #[error("unknown instance id: {0}")]
    UnknownInstance(u64),

    /// Referenced component definition does not exist in the assembly scene.
    #[error("unknown component id: {0}")]
    UnknownComponent(u64),

    /// Instance or kinematic parent chain contains a cycle.
    #[error("cyclic assembly hierarchy involving instance ids: {0:?}")]
    CyclicHierarchy(Vec<u64>),

    /// Supplied geometric, mass, mate, or solver parameter is invalid.
    #[error("invalid assembly parameter: {0}")]
    InvalidParameter(String),

    /// Persistent topological naming anchor failed to resolve on the target solid.
    #[error("unresolved anchor: {0}")]
    UnresolvedAnchor(String),

    /// Parametric model or topological naming resolution failed.
    #[error("model error: {0}")]
    Model(#[from] calibr_model::ModelError),

    /// Feature kernel operation failed.
    #[error("feature kernel error: {0}")]
    Kernel(#[from] calibr_features::FeatureError),

    /// B-Rep modeling or Boolean intersection failed.
    #[error("B-Rep kernel error: {0}")]
    Brep(#[from] cadr::brep::BrepError),

    /// Mesh or interchange export failed.
    #[error("interchange I/O error: {0}")]
    Io(#[from] calibr_io::IoError),

    /// Tensor linear algebra execution failed on the active compute backend.
    #[error("tensor runtime error: {0}")]
    Numr(#[from] numr::error::Error),

    /// Requested tensor floating-point dtype is unsupported by the assembly mate solver or backend.
    #[error("unsupported solver dtype: {0}")]
    UnsupportedDType(numr::dtype::DType),

    /// Iterative `SE(3)` mate solver failed to reach residual tolerance.
    #[error(
        "mate solver did not converge (residual_norm={residual_norm:.3e}, iterations={iterations})"
    )]
    NonConverged {
        /// Final residual L2 norm across active equations.
        residual_norm: f64,
        /// Total solver iterations executed before stopping.
        iterations: usize,
    },

    /// Bill-of-materials generation or validation failed.
    #[error("BOM error: {0}")]
    BomError(String),
}
