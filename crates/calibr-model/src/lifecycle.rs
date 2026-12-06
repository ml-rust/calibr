//! Engineering release lifecycle states and ECO transition validation.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::ModelError;

/// Release lifecycle state for a part or assembly document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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

impl LifecycleState {
    /// Returns `true` when design mutations are permitted in this lifecycle state.
    #[inline]
    pub const fn is_editable(self) -> bool {
        matches!(self, Self::InWork)
    }

    /// Returns `true` when transitioning from `self` to `next` is allowed by ECO rules.
    #[inline]
    pub const fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::InWork, Self::InReview)
                | (Self::InReview, Self::InWork)
                | (Self::InReview, Self::Released)
                | (Self::Released, Self::Obsolete)
        )
    }

    /// Validates and executes a lifecycle transition from `self` to `next`.
    pub fn transition_to(self, next: Self) -> Result<Self, ModelError> {
        if self.can_transition_to(next) {
            Ok(next)
        } else {
            Err(ModelError::InvalidLifecycleTransition {
                from: self,
                to: next,
            })
        }
    }

    /// Returns the canonical CST keyword for this lifecycle state.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InWork => "in_work",
            Self::InReview => "in_review",
            Self::Released => "released",
            Self::Obsolete => "obsolete",
        }
    }

    /// Parses a lifecycle state keyword (`in_work`, `in_review`, `released`, `obsolete`).
    pub fn parse_str(input: &str) -> Result<Self, ModelError> {
        match input.trim().to_ascii_lowercase().as_str() {
            "in_work" => Ok(Self::InWork),
            "in_review" => Ok(Self::InReview),
            "released" => Ok(Self::Released),
            "obsolete" => Ok(Self::Obsolete),
            _ => Err(ModelError::InvalidLifecycleState(input.trim().to_string())),
        }
    }
}

impl fmt::Display for LifecycleState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LifecycleState {
    type Err = ModelError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_transitions_enforce_eco_rules() -> Result<(), Box<dyn std::error::Error>> {
        assert!(LifecycleState::InWork.is_editable());
        assert!(!LifecycleState::InReview.is_editable());
        assert!(!LifecycleState::Released.is_editable());
        assert!(!LifecycleState::Obsolete.is_editable());

        let review = LifecycleState::InWork.transition_to(LifecycleState::InReview)?;
        assert_eq!(review, LifecycleState::InReview);

        let back = review.transition_to(LifecycleState::InWork)?;
        assert_eq!(back, LifecycleState::InWork);

        let released = review.transition_to(LifecycleState::Released)?;
        assert_eq!(released, LifecycleState::Released);
        assert!(released.transition_to(LifecycleState::InWork).is_err());

        let obsolete = released.transition_to(LifecycleState::Obsolete)?;
        assert_eq!(obsolete, LifecycleState::Obsolete);
        assert!(obsolete.transition_to(LifecycleState::InWork).is_err());

        assert!(
            LifecycleState::InWork
                .transition_to(LifecycleState::Released)
                .is_err()
        );
        assert_eq!(
            LifecycleState::parse_str("in_review")?,
            LifecycleState::InReview
        );
        assert!(LifecycleState::parse_str("draft").is_err());
        Ok(())
    }
}
