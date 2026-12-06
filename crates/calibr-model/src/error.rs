//! Error types for parametric model representation, evaluation, PTN, and cache operations.

use std::fmt;

use cadr::brep::BrepError;
use thiserror::Error;

use crate::ids::{BodyId, ConfigId, FeatureId};
use crate::lifecycle::LifecycleState;

fn format_feature_cycle(cycle: &[FeatureId]) -> String {
    cycle
        .iter()
        .map(|id| id.0.to_string())
        .collect::<Vec<_>>()
        .join(" -> ")
}

fn format_param_cycle(cycle: &[String]) -> String {
    cycle.join(" -> ")
}

fn format_feature_list(ids: &[FeatureId]) -> String {
    ids.iter()
        .map(|id| id.0.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Errors returned by parametric CST, expression, DAG, configuration, PTN, and store operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ModelError {
    /// Referenced feature identifier does not exist in the model.
    #[error("unknown feature id: {0}")]
    UnknownFeature(FeatureId),

    /// Referenced solid/surface body identifier does not exist in the model.
    #[error("unknown body id: {0}")]
    UnknownBody(BodyId),

    /// Referenced configuration identifier does not exist in the family table.
    #[error("unknown configuration id: {0}")]
    UnknownConfig(ConfigId),

    /// Referenced parameter name does not exist in the parameter table.
    #[error("unknown parameter: {0}")]
    UnknownParameter(String),

    /// Cyclic dependency was detected between feature nodes.
    #[error("feature dependency cycle: {}", format_feature_cycle(.0))]
    DependencyCycle(Vec<FeatureId>),

    /// Cyclic dependency was detected between parametric expressions.
    #[error("parameter dependency cycle: {}", format_param_cycle(.0))]
    ParameterCycle(Vec<String>),

    /// Expression failed lexical or syntactic parsing.
    #[error("expression syntax error in `{expr}`: {message}")]
    ExprSyntax {
        /// Original expression text.
        expr: String,
        /// Syntax error detail.
        message: String,
    },

    /// Expression failed evaluation.
    #[error("expression evaluation error in `{expr}`: {message}")]
    ExprEval {
        /// Original expression text.
        expr: String,
        /// Evaluation failure detail.
        message: String,
    },

    /// Physical dimensions of operands or units are incompatible.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected dimension or unit description.
        expected: String,
        /// Actual dimension or unit description.
        actual: String,
    },

    /// Division by zero during unit or expression arithmetic.
    #[error("division by zero")]
    DivisionByZero,

    /// Arithmetic produced a non-finite floating-point value (`NaN` or infinity).
    #[error("non-finite numeric value")]
    NonFiniteValue,

    /// Unrecognized physical unit literal or header unit name.
    #[error("invalid unit: {0}")]
    InvalidUnit(String),

    /// Malformed hexadecimal or byte representation for a [`crate::ids::ContentHash`].
    #[error("invalid content hash: {0}")]
    InvalidContentHash(String),

    /// Syntax or structural error while parsing a CST document.
    #[error("CST parse error at line {line}: {message}")]
    CstParse {
        /// 1-based source line number.
        line: usize,
        /// Parse error description.
        message: String,
    },

    /// Atomic CST patch validation failed; the target document was left unmodified.
    #[error("CST patch error: {0}")]
    PatchError(String),

    /// Rollback cursor targets a feature that does not exist or is invalid for the plan.
    #[error("invalid rollback cursor feature id: {0}")]
    InvalidRollbackCursor(FeatureId),

    /// Document lifecycle state forbids mutating design intent.
    #[error("lifecycle state `{state}` does not allow mutation: {action}")]
    LifecycleImmutable {
        /// Current lifecycle state blocking the edit.
        state: LifecycleState,
        /// Attempted mutation description.
        action: String,
    },

    /// Requested lifecycle state transition is not permitted by release rules.
    #[error("invalid lifecycle transition from `{from}` to `{to}`")]
    InvalidLifecycleTransition {
        /// Current lifecycle state.
        from: LifecycleState,
        /// Target lifecycle state.
        to: LifecycleState,
    },

    /// Unrecognized lifecycle state token.
    #[error("invalid lifecycle state: {0}")]
    InvalidLifecycleState(String),

    /// Suppressing a feature without cascade would leave active downstream dependents.
    #[error("cannot suppress feature {feature}: active dependents [{}]", format_feature_list(.dependents))]
    FeatureHasActiveDependents {
        /// Feature requested for suppression.
        feature: FeatureId,
        /// Active downstream features that depend on `feature`.
        dependents: Vec<FeatureId>,
    },

    /// Unsuppressing a feature without cascade is blocked by a suppressed upstream dependency.
    #[error("cannot unsuppress feature {feature}: dependency {dependency} is suppressed")]
    SuppressedDependency {
        /// Feature requested for unsuppression.
        feature: FeatureId,
        /// Upstream dependency that remains suppressed.
        dependency: FeatureId,
    },

    /// Active feature depends on a feature excluded by the rollback cursor.
    #[error("active feature {feature} depends on inactive feature {dependency}")]
    InactiveDependency {
        /// Active downstream feature.
        feature: FeatureId,
        /// Inactive upstream dependency.
        dependency: FeatureId,
    },

    /// Persistent topological naming anchor conversion or resolution failed.
    #[error("PTN error: {0}")]
    PtnError(String),

    /// Underlying `cadr::brep` kernel operation returned an error.
    #[error("geometry kernel error: {0}")]
    Kernel(#[from] BrepError),

    /// Local embedded `redb` cache error.
    #[cfg(feature = "store")]
    #[error("store error: {0}")]
    Store(String),

    /// `rkyv` serialization, deserialization, or bytecheck validation error.
    #[cfg(feature = "store")]
    #[error("archive error: {0}")]
    Archive(String),

    /// Write-ahead log operation or recovery error.
    #[cfg(feature = "store")]
    #[error("WAL error: {0}")]
    Wal(String),
}

impl ModelError {
    /// Formats a slice of feature IDs for error reporting.
    pub fn format_cycle(ids: &[FeatureId]) -> String {
        format_feature_cycle(ids)
    }
}

/// Formatting helper wrapper when displaying an optional error message context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorContext(pub &'static str);

impl fmt::Display for ErrorContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
