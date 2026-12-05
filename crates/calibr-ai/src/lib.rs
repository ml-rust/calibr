//! Local/BYOK MCP tool router, LSP server, and dry-run CST diff review for
//! Calibr.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by MCP tool execution or dry-run diff review.
#[derive(Debug, Error)]
pub enum AiError {
    /// Requested MCP tool name is unknown.
    #[error("unknown MCP tool: {0}")]
    UnknownTool(String),
    /// Tool payload failed schema validation.
    #[error("invalid tool input: {0}")]
    InvalidInput(String),
}

/// Summary of a proposed CST patch before committing to a document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffSummary {
    /// Number of features added by the proposal.
    pub added_features: usize,
    /// Number of features modified by the proposal.
    pub modified_features: usize,
    /// Signed volume delta in cubic millimeters.
    pub volume_delta_mm3: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_diff_summary_has_zero_delta() {
        let diff = DiffSummary {
            added_features: 0,
            modified_features: 0,
            volume_delta_mm3: 0.0,
        };
        assert_eq!(diff.added_features, 0);
        assert_eq!(diff.volume_delta_mm3, 0.0);
    }
}
