//! Error types for MCP tool routing, LSP language intelligence, 3D diffing, and IDF 3.0 ECAD sync.

use thiserror::Error;

/// Errors returned by AI tool execution, LSP protocol handling, 3D model diffing, and IDF 3.0 interchange.
#[derive(Debug, Error)]
pub enum AiError {
    /// Requested MCP tool name is not registered.
    #[error("unknown MCP tool: {0}")]
    UnknownTool(String),

    /// Tool payload or helper argument failed validation.
    #[error("invalid tool input: {0}")]
    InvalidInput(String),

    /// Parametric CST, expression, DAG, lifecycle, or patch error.
    #[error("model error: {0}")]
    Model(#[from] calibr_model::ModelError),

    /// 3D feature evaluation or B-Rep kernel error.
    #[error("feature error: {0}")]
    Feature(#[from] calibr_features::FeatureError),

    /// Malformed or unsupported JSON-RPC 2.0 MCP message.
    #[error("JSON-RPC protocol error: {0}")]
    JsonRpc(String),

    /// Malformed or unsupported LSP protocol payload.
    #[error("LSP protocol error: {0}")]
    LspProtocol(String),

    /// Invalid IDF 3.0 ECAD `.emn` or `.emp` input or compilation error.
    #[error("IDF 3.0 error: {0}")]
    Idf(String),

    /// Optimistic concurrency check failed because document revision changed.
    #[error("revision conflict: expected {expected}, actual {actual}")]
    RevisionConflict {
        /// Revision expected by the caller.
        expected: u64,
        /// Current document revision on the executor.
        actual: u64,
    },
}
