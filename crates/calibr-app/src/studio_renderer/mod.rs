//! Persistent single-document Studio UI + viewport renderer for fast video and interactive capture.

mod digests;
mod pointer;
mod renderer;
#[cfg(test)]
mod tests;

pub use pointer::{SyntheticPointer, resolve_pointer_from_ui_tree};
pub use renderer::PersistentStudioRenderer;
