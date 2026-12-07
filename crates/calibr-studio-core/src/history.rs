//! Pure in-memory bounded undo/redo command history over invertible [`CstPatch`] transactions.

use calibr_model::{CstDocument, CstPatch};

use crate::error::StudioCoreError;

const DEFAULT_HISTORY_CAPACITY: usize = 128;

/// One invertible edit transaction recorded in [`CommandHistory`].
#[derive(Debug, Clone, PartialEq)]
pub struct HistoryEntry {
    /// Inverse patch that restores the pre-edit document state.
    pub undo: CstPatch,
    /// Forward patch that re-applies the edit.
    pub redo: CstPatch,
    /// Human-readable transaction label.
    pub label: String,
}

/// Host-agnostic in-memory [`CstDocument`] undo/redo patch stack.
#[derive(Debug, Clone)]
pub struct CommandHistory {
    doc: CstDocument,
    undo_entries: Vec<HistoryEntry>,
    redo_entries: Vec<HistoryEntry>,
    capacity: usize,
}

impl CommandHistory {
    /// Creates a new [`CommandHistory`] wrapping `doc` with default capacity (`128`).
    #[must_use]
    pub fn new(doc: CstDocument) -> Self {
        Self::with_capacity(doc, DEFAULT_HISTORY_CAPACITY)
    }

    /// Creates a new [`CommandHistory`] wrapping `doc` with bounded `capacity`.
    #[must_use]
    pub fn with_capacity(doc: CstDocument, capacity: usize) -> Self {
        Self {
            doc,
            undo_entries: Vec::new(),
            redo_entries: Vec::new(),
            capacity,
        }
    }

    /// Returns a shared reference to the live [`CstDocument`].
    #[must_use]
    pub fn doc(&self) -> &CstDocument {
        &self.doc
    }

    /// Returns the number of available undo steps.
    #[must_use]
    pub fn undo_len(&self) -> usize {
        self.undo_entries.len()
    }

    /// Returns the number of available redo steps.
    #[must_use]
    pub fn redo_len(&self) -> usize {
        self.redo_entries.len()
    }

    /// Returns `true` when at least one undo entry is available.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_entries.is_empty()
    }

    /// Returns `true` when at least one redo entry is available.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_entries.is_empty()
    }

    /// Applies `patch` atomically to the document and records its inverse on the undo stack.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError::Model`] if `patch` fails validation or lifecycle checks.
    pub fn apply_patch(
        &mut self,
        patch: CstPatch,
        label: impl Into<String>,
    ) -> Result<bool, StudioCoreError> {
        if patch.is_empty() {
            return Ok(false);
        }
        let inverse = self.doc.apply_patch(&patch)?;
        self.redo_entries.clear();
        if self.capacity > 0 {
            if self.undo_entries.len() >= self.capacity {
                self.undo_entries.remove(0);
            }
            self.undo_entries.push(HistoryEntry {
                undo: inverse,
                redo: patch,
                label: label.into(),
            });
        }
        Ok(true)
    }

    /// Reverts the most recent edit and returns its label when an entry was undone.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError::Model`] if applying the inverse patch fails.
    pub fn undo(&mut self) -> Result<Option<String>, StudioCoreError> {
        let Some(entry) = self.undo_entries.pop() else {
            return Ok(None);
        };
        let _ = self.doc.apply_patch(&entry.undo)?;
        let label = entry.label.clone();
        self.redo_entries.push(entry);
        Ok(Some(label))
    }

    /// Re-applies the most recently undone edit and returns its label when an entry was redone.
    ///
    /// # Errors
    ///
    /// Returns [`StudioCoreError::Model`] if applying the forward patch fails.
    pub fn redo(&mut self) -> Result<Option<String>, StudioCoreError> {
        let Some(entry) = self.redo_entries.pop() else {
            return Ok(None);
        };
        let _ = self.doc.apply_patch(&entry.redo)?;
        let label = entry.label.clone();
        self.undo_entries.push(entry);
        Ok(Some(label))
    }
}
