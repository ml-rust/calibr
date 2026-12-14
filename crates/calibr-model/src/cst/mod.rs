//! Lossless Git-diffable Concrete Syntax Tree (CST) IR for parametric Calibr documents.

mod document;
mod parse;
mod types;

pub use document::CstDocument;
pub use types::{
    BodyDecl, ComponentDecl, ConfigDecl, CstItem, DocumentHeader, ExternalLinkDecl, FeatureDecl,
    HeaderDirective, HeaderLine, MateDecl, ModelStateDecl, ParamDecl, RawSpan, Trivia, TriviaKind,
};

#[cfg(test)]
use crate::ids::{ConfigId, FeatureId};
#[cfg(test)]
use crate::lifecycle::LifecycleState;
#[cfg(test)]
use crate::units::Unit;

#[cfg(test)]
mod tests;
