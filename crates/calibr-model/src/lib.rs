//! Canonical parametric CST IR, multi-body/configuration feature DAG, and
//! persistent topological naming for Calibr.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by parametric model and DAG operations.
#[derive(Debug, Error)]
pub enum ModelError {
    /// A referenced feature node does not exist in the document DAG.
    #[error("unknown feature id: {0}")]
    UnknownFeature(u64),
    /// A cyclic dependency was detected between feature nodes.
    #[error("dependency cycle detected at feature id: {0}")]
    DependencyCycle(u64),
}

/// Stable identifier for a feature node inside a Calibr document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FeatureId(pub u64);

/// Release lifecycle state for a part or assembly document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LifecycleState {
    /// Active engineering edit state.
    InWork,
    /// Frozen pending ECO review.
    InReview,
    /// Released for manufacturing.
    Released,
    /// Superseded by a newer revision.
    Obsolete,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_id_ordering_is_deterministic() {
        assert!(FeatureId(1) < FeatureId(2));
        assert_eq!(LifecycleState::InWork, LifecycleState::InWork);
    }
}
